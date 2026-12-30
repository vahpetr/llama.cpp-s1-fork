/* deepseek41 -- DeepSeek-V4.1 (GGUF `general.architecture: deepseek41`, the layout llama.cpp's
 * converter writes): `hc` hyper-connection residual streams over latent attention layers that
 * attend a sliding window of raw keys plus, past the first layers, a two-level sparse top-k of
 * compressed keys; sqrt(softplus)-routed MoE with one shared expert; Engram n-gram lookups written
 * into the streams at a few layers. Every dimension comes from the checkpoint's metadata, so the
 * same graph serves the released model and any reduced one.
 *
 * The numerics follow the official inference/model.py (DeepSeek's release): the window keys, the
 * compressed keys and the index keys are quantised and dequantised exactly where the reference
 * does it (quant_roundtrip), so the bf16 caches hold the reference's values.
 *
 * Per layer, in issue order:
 *   engram (at ple layers)   token_map -> ngram_ids -> embed_lookup -> cast to the card -> gemm ->
 *                            stream_gate_add (every layer's ngram_ids issued before the first
 *                            block, see step())
 *   attention connection     mhc_mix (this layer's gates) ; mhc_collapse (the previous gates)
 *   attention                q path, window key into the window cache, the compressor at a
 *                            kv-source layer (qsa_work / softmax_pool, or one entry a token at
 *                            ratio 1), the indexer at an index-source layer, attn_sparse_sink,
 *                            the inverse rotation, the grouped output projection ; mhc_post
 *   ffn connection           mhc_mix ; mhc_collapse ; MoeQ (norm, router, experts) ; mhc_post
 * then mhc_collapse with the last gates, the final norm and the head.
 *
 * The checkpoint's DSpark drafter (mtp.0 .. mtp.{n-1}, when the container carries its stages as
 * blk.{n_layer}.. with `nextn_predict_layers`) runs on the block-drafter protocol: see struct Dsp.
 * Retired dense formats are refused by name, the drafter's
 * included; `num-speculative-tokens: 0` serves the model without the drafter. */
#include <arch/rad_block_moe_q.h>
#include <arch/rad_block_hc.h>
#include "rad_deepseek41_chat.h"
#include <rad_expert_split.h>
#include <rad_kv_fp8.h>
#include <rad_spechub.h>

#include "ds41_walk_geom.h"
#include "ds41_vision.h"
#include <arch/rad_block_vit.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace deepseek41 {
using namespace rad::arch;

/* RAD_ARCH_TRY that names the call that failed: a refused declaration otherwise surfaces only as
 * the plugin's return code. */
#define DS_TRY(e)                                                                                \
    do {                                                                                         \
        const int rc_ = (e);                                                                     \
        if (rc_ < 0) {                                                                           \
            fprintf(stderr, "radiance: deepseek41: %s refused (%d)\n", #e, rc_);                  \
            return rc_;                                                                          \
        }                                                                                        \
    } while (0)

/* ------------------------------------------------------------------ the configuration */
struct Cfg {
    int64_t n_layer = 0, n_embd = 0, n_head = 0, head_dim = 0, rope = 0, q_lora = 0;
    int64_t o_groups = 0, o_rank = 0, window = 0;
    int64_t n_expert = 0, top_k = 0, n_ff = 0, n_shared = 0;
    double  route_scale = 1.0, swiglu_limit = 0.0;
    int     norm_topk = 1;
    int64_t ih = 0, idim = 0, itopk = 0, cand = -1, cand_blocks = 0, cand_block = 0;
    int64_t hc = 0, hc_iters = 0;
    double  hc_eps = 0, eps = 0;
    double  theta = 0, comp_theta = 0, yarn_factor = 0, yarn_low = 0, yarn_high = 0;
    std::vector<int64_t> ratio, kv_src, idx_src, ple;
    int64_t ngram = 0, ple_heads = 0, ple_dim = 0, ple_rows = 0, pad = 0;
    int64_t n_vocab = 0;
    /* derived, per layer */
    std::vector<int> src_of, idx_of;
    bool is_src(int l) const { for (int64_t s : kv_src) if (s == l) return true; return false; }
    bool is_idx(int l) const { for (int64_t s : idx_src) if (s == l) return true; return false; }
    int  ple_index(int l) const {
        for (size_t i = 0; i < ple.size(); ++i) if (ple[i] == l) return (int)i;
        return -1;
    }
};

/* Causal encoder-decoder (CED) prefill split shape gate: the last KV source sits at half the
 * depth, with no compressing layer (ratio > 1) and no Engram layer at or past the cut. The
 * decoder half then writes only window keys and reads global KV from the encoder half. */
static bool ced_shape_gate(const Cfg& c, int* cut_out) {
    int64_t cut = -1;
    for (int64_t s : c.kv_src) cut = std::max(cut, s);
    bool ok = cut > 0 && cut * 2 == c.n_layer && (size_t)cut < c.ratio.size() &&
              c.ratio[(size_t)cut] <= 1;
    for (int64_t l = cut; ok && l < c.n_layer; ++l)
        ok = (size_t)l < c.ratio.size() && c.ratio[(size_t)l] <= 1;
    for (int64_t p : c.ple) ok = ok && p < cut;
    if (cut_out) *cut_out = (int)cut;
    return ok;
}

static std::string key(const char* k) { return std::string("deepseek41.") + k; }
/* DeepSeek's release states the same values in its config.json (text_config's keys, which the
 * core also reads bare). Each deepseek41.* key read here and the release's name for it; a key the
 * release does not state (the Engram's bucket sizes, derived from its primes) has none. */
static const char* release_key(const char* k) {
    static const struct { const char* gguf; const char* hf; } t[] = {
        { "rope.dimension_count", "qk_rope_head_dim" },
        { "attention.q_lora_rank", "q_lora_rank" },
        { "attention.output_group_count", "o_groups" },
        { "attention.output_lora_rank", "o_lora_rank" },
        { "attention.sliding_window", "sliding_window" },
        { "expert_feed_forward_length", "moe_intermediate_size" },
        { "expert_weights_scale", "routed_scaling_factor" },
        { "expert_weights_norm", "norm_topk_prob" },
        { "swiglu_clamp_exp", "swiglu_limit" },
        { "attention.indexer.head_count", "index_n_heads" },
        { "attention.indexer.key_length", "index_head_dim" },
        { "attention.indexer.top_k", "index_topk" },
        { "attention.indexer.candidate_source_layer", "candidate_source_layer_id" },
        { "attention.indexer.candidate_top_k_blocks", "candidate_topk_blocks" },
        { "attention.indexer.candidate_block_size", "candidate_block_size" },
        { "hyper_connection.count", "hc_mult" },
        { "hyper_connection.sinkhorn_iterations", "hc_sinkhorn_iters" },
        { "hyper_connection.epsilon", "hc_eps" },
        { "attention.compress_rope_freq_base", "compress_rope_theta" },
        { "attention.compress_ratios", "compress_ratios" },
        { "attention.kv_source_layers", "kv_source_layer_ids" },
        { "attention.indexer.source_layers", "index_source_layer_ids" },
        { "ple.layers", "engram_layer_ids" },
        { "ple.ngram_size", "engram_max_ngram_size" },
        { "ple.heads_per_ngram", "engram_n_heads" },
        { "embedding_length_per_layer_input", "engram_head_dim" },
        { "engram.pad_token_id", "engram_pad_token_id" },
        { "nextn_predict_layers", "num_nextn_predict_layers" },
        { "dspark.block_size", "dspark_block_size" },
        { "dspark.noise_token_id", "dspark_noise_token_id" },
        { "dspark.target_layers", "dspark_target_layer_ids" },
        { "dspark.markov_rank", "dspark_markov_rank" },
        { "dspark.expert_count", "dspark_n_routed_experts" },
        { "dspark.expert_used_count", "dspark_num_experts_per_tok" } };
    for (const auto& e : t)
        if (std::strcmp(e.gguf, k) == 0) return e.hf;
    return nullptr;
}
/* deepseek41.<k>, else the release's spelling of it, else the bare key; null when none is there.
 *
 * The bare key matters for a merged container: its free-form metadata is handed over unprefixed, so a
 * checkpoint that does carry the drafter answered nothing to the two lookups above and the arch dropped
 * it silently (`dspark.block_size` read as 0 means "no drafter"). */
static const char* gs(const RadModelMeta* m, const char* k) {
    const char* s = rad_meta_gets(m, key(k).c_str(), nullptr);
    if (!s)
        if (const char* r = release_key(k)) s = rad_meta_gets(m, r, nullptr);
    if (!s) s = rad_meta_gets(m, k, nullptr);
    return s;
}
static int64_t gi(const RadModelMeta* m, const char* k, int64_t d) {
    const char* s = gs(m, k);
    return s && *s ? std::strtoll(s, nullptr, 10) : d;
}
static double gf(const RadModelMeta* m, const char* k, double d) {
    const char* s = gs(m, k);
    return s && *s ? std::strtod(s, nullptr) : d;
}
/* Whether the checkpoint is DeepSeek's release (config.json, inference/model.py's tensor names)
 * rather than a GGUF in llama.cpp's names: it states no deepseek41.block_count. */
static bool is_release(const RadModelMeta* m) {
    return rad_meta_gets(m, key("block_count").c_str(), nullptr) == nullptr &&
           rad_meta_gets(m, "num_hidden_layers", nullptr) != nullptr;
}
/* An integer array spelled out, comma-separated (core/format/checkpoint.cpp, meta_from_gguf) or
 * space-separated (a config.json array). */
static std::vector<int64_t> int_list(const char* s) {
    std::vector<int64_t> v;
    if (!s || !*s || *s == '[') return v;
    while (*s) {
        char* e = nullptr;
        v.push_back(std::strtoll(s, &e, 10));
        if (e == s) return {};
        s = *e == ',' ? e + 1 : e;
    }
    return v;
}
static std::vector<int64_t> gl(const RadModelMeta* m, const char* k) { return int_list(gs(m, k)); }

static int read_cfg(Cfg& c, const RadModelMeta* m) {
    c.n_layer = m->n_layers;
    c.n_embd = m->n_embd;
    c.n_head = m->n_head;
    c.head_dim = m->head_dim;
    c.n_vocab = m->n_vocab;
    c.rope = gi(m, "rope.dimension_count", 0);
    c.q_lora = gi(m, "attention.q_lora_rank", 0);
    c.o_groups = gi(m, "attention.output_group_count", 0);
    c.o_rank = gi(m, "attention.output_lora_rank", 0);
    c.window = gi(m, "attention.sliding_window", 0);
    c.n_expert = m->n_expert;
    c.top_k = m->n_expert_used;
    c.n_ff = gi(m, "expert_feed_forward_length", 0);
    c.n_shared = m->n_expert_shared;
    c.route_scale = gf(m, "expert_weights_scale", 1.0);
    c.norm_topk = (int)gi(m, "expert_weights_norm", 1);
    {
        /* One clamp for every layer and arm; a per-layer schedule is refused. */
        const char* s = gs(m, "swiglu_clamp_exp");
        c.swiglu_limit = s && *s && *s != '[' ? std::atof(s) : 10.0;
    }
    c.ih = gi(m, "attention.indexer.head_count", 0);
    c.idim = gi(m, "attention.indexer.key_length", 0);
    c.itopk = gi(m, "attention.indexer.top_k", 0);
    c.cand = gi(m, "attention.indexer.candidate_source_layer", -1);
    c.cand_blocks = gi(m, "attention.indexer.candidate_top_k_blocks", 0);
    c.cand_block = gi(m, "attention.indexer.candidate_block_size", 0);
    c.hc = gi(m, "hyper_connection.count", 0);
    c.hc_iters = gi(m, "hyper_connection.sinkhorn_iterations", 0);
    c.hc_eps = gf(m, "hyper_connection.epsilon", 0.0);
    c.eps = m->rms_eps;
    c.theta = m->rope_theta;
    c.comp_theta = gf(m, "attention.compress_rope_freq_base", 0.0);
    c.ratio = gl(m, "attention.compress_ratios");
    c.kv_src = gl(m, "attention.kv_source_layers");
    c.idx_src = gl(m, "attention.indexer.source_layers");
    c.ple = gl(m, "ple.layers");
    c.ngram = gi(m, "ple.ngram_size", 0);
    c.ple_heads = (c.ngram - 1) * gi(m, "ple.heads_per_ngram", 0);
    c.ple_dim = gi(m, "embedding_length_per_layer_input", 0);
    c.pad = gi(m, "engram.pad_token_id", -1);
    for (int64_t v : gl(m, "ple.head_vocab_sizes")) c.ple_rows += v;
    /* The release states each Engram table's rows; their sum is the joined table's. */
    if (!c.ple_rows)
        for (int64_t v : int_list(rad_meta_gets(m, "engram_num_embeddings", nullptr))) c.ple_rows += v;
    /* The compressed layers' rotary: YaRN with the bounds the reference derives from the
     * training length (model.py, precompute_freqs_cis). */
    c.yarn_factor = rad_meta_getf(m, "rope_scaling.factor", 0.0);
    const double orig = rad_meta_getf(m, "rope_scaling.original_max_position_embeddings", 0.0);
    const double bf = rad_meta_getf(m, "rope_scaling.beta_fast", 32.0);
    const double bs = rad_meta_getf(m, "rope_scaling.beta_slow", 1.0);
    if (c.yarn_factor > 1.0 && orig > 0 && c.comp_theta > 0 && c.rope > 0) {
        auto corr = [&](double r) {
            return (double)c.rope * std::log(orig / (r * 2.0 * M_PI)) / (2.0 * std::log(c.comp_theta));
        };
        c.yarn_low = std::max(std::floor(corr(bf)), 0.0);
        c.yarn_high = std::min(std::ceil(corr(bs)), (double)c.rope - 1);
    }

    const struct { const char* what; int64_t v; } need[] = {
        { "block_count", c.n_layer }, { "embedding_length", c.n_embd },
        { "attention.head_count", c.n_head }, { "attention.key_length", c.head_dim },
        { "rope.dimension_count", c.rope }, { "attention.q_lora_rank", c.q_lora },
        { "attention.output_group_count", c.o_groups }, { "attention.output_lora_rank", c.o_rank },
        { "attention.sliding_window", c.window }, { "expert_count", c.n_expert },
        { "expert_used_count", c.top_k }, { "expert_feed_forward_length", c.n_ff },
        { "hyper_connection.count", c.hc }, { "hyper_connection.sinkhorn_iterations", c.hc_iters },
        { "attention.indexer.head_count", c.ih }, { "attention.indexer.key_length", c.idim },
        { "attention.indexer.top_k", c.itopk } };
    for (const auto& n : need)
        if (n.v <= 0) {
            fprintf(stderr, "radiance: deepseek41: the checkpoint has no deepseek41.%s\n", n.what);
            return RAD_E_UNSUPPORTED;
        }
    /* The kv and index sources may be absent where no layer compresses (a model cut to its first
     * layers); a compressing layer without one is refused below. */
    if ((int64_t)c.ratio.size() < c.n_layer) {
        fprintf(stderr, "radiance: deepseek41: compress_ratios has %zu values for %lld layers\n",
                c.ratio.size(), (long long)c.n_layer);
        return RAD_E_UNSUPPORTED;
    }
    if (c.n_shared != 1 || c.head_dim % 2 || c.rope > c.head_dim || c.rope > c.idim ||
        (c.n_head * c.head_dim) % c.o_groups || c.n_expert % 2 || c.hc > 8) {
        fprintf(stderr, "radiance: deepseek41: unsupported geometry (shared experts %lld, head_dim "
                        "%lld, rope %lld, groups %lld, experts %lld, hc %lld)\n",
                (long long)c.n_shared, (long long)c.head_dim, (long long)c.rope,
                (long long)c.o_groups, (long long)c.n_expert, (long long)c.hc);
        return RAD_E_UNSUPPORTED;
    }
    /* Each compressing layer reads the latest kv source and index source at or below it; their
     * ratios must agree. */
    c.src_of.assign((size_t)c.n_layer, -1);
    c.idx_of.assign((size_t)c.n_layer, -1);
    int s = -1, x = -1;
    for (int l = 0; l < c.n_layer; ++l) {
        if (c.is_src(l)) s = l;
        if (c.is_idx(l)) x = l;
        const int64_t r = c.ratio[(size_t)l];
        if (r <= 0) continue;
        if (s < 0 || x < 0 || c.ratio[(size_t)s] != r || c.ratio[(size_t)x] != r ||
            c.head_dim % (2 * r) || c.idim % (2 * r)) {
            fprintf(stderr, "radiance: deepseek41: layer %d (ratio %lld) has no kv or index source "
                            "of its ratio\n", l, (long long)r);
            return RAD_E_UNSUPPORTED;
        }
        c.src_of[(size_t)l] = s;
        c.idx_of[(size_t)l] = x;
    }
    if (!c.ple.empty() && (c.ngram < 2 || c.ple_heads <= 0 || c.ple_dim <= 0 || c.pad < 0 ||
                           c.ple_rows <= 0)) {
        fprintf(stderr, "radiance: deepseek41: the Engram layout is incomplete\n");
        return RAD_E_UNSUPPORTED;
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ the model */
struct Layer {
    std::vector<int32_t> expert_order;
    int l = 0;
    int64_t r = 0;            /* compress ratio, 0 for window only */
    bool src = false, idx = false;
    /* weights */
    rad_weight hc_a_fn = 0, hc_a_scale = 0, hc_a_base = 0, hc_f_fn = 0, hc_f_scale = 0,
               hc_f_base = 0;
    rad_weight attn_norm = 0, wq_a = 0, q_norm = 0, wq_b = 0, wkv = 0, kv_norm = 0, sinks = 0,
               wo_b = 0;
    std::vector<rad_weight> wo_a;
    rad_weight comp_w = 0, comp_norm = 0, ik_w = 0, ik_norm = 0, iq_w = 0, iproj = 0;
    rad_weight e_mult = 0, e_vsz = 0, e_off = 0, e_kv = 0, e_gate = 0;
    /* ops, in issue order */
    rad_op e_ids = 0, e_emb = 0, e_copy = 0, e_gemm = 0, e_gate_op = 0, e_back = 0;
    /* Over several ranks, a one-token step's GEMM over this rank's block of the weight's rows and
     * the all_gather that lays the blocks out in ekv (Model::e_cols). */
    rad_weight e_kv_rows = 0;
    rad_op e_gemm1 = 0, e_gath = 0;
    /* This Engram layer's row ids [T, heads]: one buffer a layer, since step() writes every
     * layer's ids before the first block runs (see there). */
    rad_buf ids = 0;
    rad_op mix_a = 0, col_a = 0, norm_a = 0;
    rad_op q_a = 0, q_an = 0, q_b = 0, q_rope = 0, qb_f = 0;
    bool reuse_qa = false, reuse_kv = false, reuse_qb = false, reuse_context = false;
    rad_op kv_g = 0, kv_n = 0, kv_rope = 0, kv_q = 0, kv_st = 0;
    rad_op c_gemm = 0, c_work = 0, c_pool = 0, c_norm = 0, c_tab = 0;
    rad_op k_gemm = 0, k_norm = 0, k_rope = 0, k_q = 0, k_st = 0;
    rad_op l_rope = 0, l_q = 0, l_st = 0, c_tail = 0;
    rad_op i_join = 0, i_pad = 0;
    rad_op i_q = 0, i_rope = 0, i_qq = 0, i_w = 0, i_score = 0, i_cand = 0, i_topk = 0;
    /* index_score over run p of a step's rows (row_part p); i_runs[0] is i_score. */
    std::vector<rad_op> i_runs;
    rad_op attn = 0, o_rope = 0, o_q = 0, o_b = 0, post_a = 0, attn_fill = 0, ar_attn = 0;
    std::vector<rad_op> o_a, o_a_copy;
    /* The fused chains (fused()), each 0 where its chain above is declared instead: kv_n + kv_rope
     * + kv_q, k_norm + k_rope + k_q, o_rope + o_q, l_rope + l_q, i_rope + i_qq, col_a + norm_a,
     * col_f + norm_f. */
    rad_op kv_f = 0, k_f = 0, o_f = 0, l_f = 0, i_f = 0, cn_a = 0, cn_f = 0;
    /* mhc_post into the next sublayer's collapse + norm (post_collapse_norm()): pcn_f = post_a +
     * col_f + norm_f, issued for post_a; pcn_a = the previous layer's post_f + this layer's col_a +
     * norm_a, issued for that post_f (so before this layer's Engram-free tap and mix_a). */
    rad_op pcn_f = 0, pcn_a = 0;
    /* The four-rank fused form of pcn_a (ar_post_collapse_norm). Zero where the world is not
     * four (or three, opted in: ar_pcn_world). Declared beside pcn_a; the step takes it only
     * while the row count is inside its cap. */
    rad_op ar_pcn_a = 0;
    /* The same form for pcn_f at three ranks, opted in: the attention's all-reduce with it. */
    rad_op ar_pcn_f = 0;
    rad_weight ffn_norm = 0;
    rad_op mix_f = 0, col_f = 0, norm_f = 0, post_f = 0;
    MoeQ moe{};
    /* A DSpark target layer: the hc mean of its input streams (after its Engram) into column slice
     * `tap_col` of the drafter's source rows. */
    rad_op tap = 0;
    int tap_col = -1;
    /* A DSpark stage's context pass: its window key from the projected trunk rows. */
    rad_op d_kv = 0, d_kvn = 0, d_kvrope = 0, d_kvq = 0, d_kvst = 0, d_kv_f = 0;
    /* A GLP control vector at the fold site (core/cvec.cpp, read_glp), declared where the loaded
     * vector steers: cv_fold projects the mean of the streams post_f leaves (direction l),
     * cv_attn the summed attention output (direction l + 1, GLP's companion writer), and cv_cn
     * redoes the collapse + norm the previous layer's fused post wrote from the unprojected
     * streams. */
    rad_op cv_fold = 0, cv_cn = 0;
    const float* cv_dir = nullptr;
    HcProject cv_attn{};
};

/* The DSpark block drafter (the checkpoint's mtp.0 .. mtp.{n-1}; official inference/model.py DSparkBlock,
 * forward_spec), on the engine's block-drafter protocol (docs/PLUGIN.md, RAD_DRAFT_BLOCK):
 *
 *   trunk step    each target layer's input streams (after its Engram) collapse to their hc mean
 *                 (mhc_contract) into one column slice of `src` [T, n_taps * D]: model.py's main_hiddens.
 *   context pass  one row per trunk row: main_x = main_norm(main_proj(src)); per stage the window key
 *                 kv_norm(wkv(main_x)), rotated at the row's position, fp8 round trip, into the stage's
 *                 layer of the drafter's window cache. The stages' blocks never run over the context
 *                 (DSparkBlock.forward at start_pos 0 only seeds the cache, and each decode step writes the
 *                 committed token's key from its main_x).
 *   query pass    `block` rows a sequence, [anchor, noise x (block - 1)] at the anchor's position on: the
 *                 trunk's embedding into hc copies, identity pre gates, then each stage a full V4 block
 *                 (hc mix, window-only latent attention, MoE) whose attention reads the last `window`
 *                 context keys before the anchor plus all `block` keys of its own rows, non-causal
 *                 (get_dspark_topk_idxs): attn_sparse_sink over the drafter's cache with window
 *                 `window + block` and every row placed at its block's last position (iota + add over
 *                 the positions), while rope uses each row's own. The head: hc collapse with the last
 *                 stage's ffn gates, the stage's norm, the trunk's lm_head; the Markov bias
 *                 W2 . W1[prev] walked greedily over the head's top `cand` (dflash_select, as
 *                 arch/ernie55/rad_block_ernie_dspark.h) into the proposal buffer. Every row predicts the token
 *                 after it (forward_head: logits[i] + bias(output_ids[i]) -> output_ids[i + 1]), so the
 *                 block is the depth.
 *   not applied   the confidence head (adaptive block length; it changes no proposal), and, by default,
 *                 the bias from outside the head's top `cand` (the walk's only approximation, acceptance
 *                 only); dspark-walk walks the whole vocabulary instead (below). */
struct Dsp {
    rad_buf oa_group = 0, head_bf16 = 0;
    rad_op head_cast = 0;
    bool on = false;
    int base = 0, n_stage = 0;            /* stages at absolute layers base .. base + n_stage - 1 */
    int64_t block = 0, noise = -1, rank = 0, n_expert = 0, top_k = 0, cand = 0, Q = 0;
    int64_t ne_rank = 0, ne_base = 0;     /* this rank's routed experts [ne_base, ne_base + ne_rank) */
    std::vector<int64_t> taps;            /* target layers, ascending (main_hiddens' order) */
    rad_kvgroup kv = 0;
    int64_t kv_bs = 0;
    /* the trunk's taps and the context pass, max_tok rows */
    rad_buf src = 0, c = 0, cn = 0, ckv = 0, ckvn = 0;
    /* the query pass, Q rows */
    rad_buf x = 0, xn = 0, h0 = 0, h1 = 0, pre_a = 0, pre_f = 0, post = 0, comb = 0;
    rad_buf qr = 0, qrn = 0, q = 0, kv_ = 0, kvn = 0, o = 0, oa = 0, attn_out = 0, poff = 0, apos = 0;
    rad_buf fin = 0, rows = 0, logits = 0, cand_ = 0, unary = 0, pairs = 0, gath = 0, tokens = 0;
    ActQ act{};
    MoeQ::Wire mw{};
    rad_weight fc = 0, main_norm = 0, norm = 0, mk1 = 0, mk2 = 0;
    rad_op c_tab = 0, c_fc = 0, c_norm = 0, sizing = 0;
    rad_op ffn_q = 0;   /* quant_act_fp8: d.act.x -> d.act.q/s for MXFP4 DSpark experts */
    rad_op embed = 0, embed_ar = 0, expand = 0, pre0 = 0, pre1 = 0, q_tab = 0, poff_op = 0, apos_op = 0;
    rad_op contract = 0, fnorm = 0, cn_fin = 0, gather = 0, head = 0, topk = 0, pgather = 0, merge = 0, select = 0;
    /* The coupled block walk uses the engine's existing per-sequence draw and per-round
     * verification state. A greedy request keeps the tokens written by select. */
    rad_buf draws = 0, state = 0;
    rad_op propose = 0;
    double q_temp = 0.6;
    /* The full-vocabulary walk (dspark-walk; dsp_walk_form). world > 1: a
     * dspark_walk_step a step (wstep[0 .. block - 1], at `wform`) + the last merge (wstep[block]); the
     * keys a step [block * wseqs, 4] f32 (a u64 in a 16-byte slot, ds41_walk_geom.h) zeroed by wfill and
     * gathered by wag into wgath [block * wseqs, world * 4]. world 1: dflash_markov_greedy_f32 (wmarkov)
     * with its tile scratch. All zero: the walk over the head's top `cand`. */
    int64_t wseqs = 0;
    int wform = 0;
    rad_buf wkeys = 0, wgath = 0, wts = 0, wtt = 0;
    rad_op wfill = 0, wag = 0, wmarkov = 0;
    std::vector<rad_op> wstep;
    std::vector<Layer> st;
};

/* A dense linear's quantiser and the code and scale planes consumed by its GEMM. */
struct IqrQOp {
    rad_op op = 0;
    rad_buf codes = 0, scales = 0;
    bool rotated = false;
};

/* The step's trims (Model::trim), neither of which changes a byte of the output: each layer's
 * router writes its own row of the routing table, and the shared arm's ones plane is filled once a
 * step instead of once a layer. Declare applies step_trims; a test sets 0 for the untrimmed program. */
enum { kTrimRouteTable = 2, kTrimOnes = 4 };
static int step_trims = kTrimRouteTable | kTrimOnes;

struct Model {
    bool ar_pcn6 = false;
    bool custom_split = false;
    std::vector<int32_t> trunk_order;
    Names nm{};
    Geom g{};
    Cfg c{};
    std::vector<Layer> layers;
    int64_t work = 0, cmax = 0;
    /* --calib-layers, hi exclusive. Both 0: the tap is off. */
    int calib_lo = 0, calib_hi = 0;
    /* The indexer scores a step's rows in runs of at most `irows` rows into one [irows, cmax] score
     * plane (index_runs()), at most `iparts` runs a step; `kwords` is index_candidates' keep, a bit
     * a block of the candidate layer's width, i32 words a row (0: the model has no candidates). */
    int64_t irows = 0, iparts = 0, kwords = 0;
    /* The attention world (geometry()): attention ranks [0, aw), this rank's index `ar` in it and
     * its `gr` output groups; `zero` for an attention-zero rank. */
    int aw = 1, ar = 0;
    int64_t gr = 0;
    bool zero = false;
    /* This rank's columns [sh_lo, sh_hi) of the shared expert when its width does not split
     * evenly into whole blocks (shared_slice); 0, 0 is the even split. */
    int64_t sh_lo = 0, sh_hi = 0;
    /* This rank's routed experts [ne_base, ne_base + ne_rank) of the model's numbering (rad_expert_split). */
    int64_t ne_rank = 0, ne_base = 0;
    /* buffers */
    rad_buf h0 = 0, h1 = 0, xcol = 0, xn = 0, pre_a = 0, pre_f = 0, post = 0, comb = 0;
    rad_buf qr = 0, qrn = 0, q = 0, kv = 0, kvn = 0, o = 0, oa = 0, attn_out = 0;
    rad_buf kvs = 0, stage = 0, page = 0, bpos = 0, nc = 0, pooled = 0, lat = 0, latn = 0,
            ik = 0, ikn = 0;
    rad_buf sel_part = 0;
    int64_t sel_rows = 0;   /* index_sel's rows: a step's, and the gather's padding */
    rad_buf iq = 0, iw = 0, score = 0, keep = 0, sel = 0, cs_a = 0, cs_b = 0;
    rad_buf ctok = 0, emb = 0, embd = 0, ekv = 0, ekv_part = 0;
    rad_buf final_hidden = 0, logit_input = 0, logits = 0;
    ActQ act{};
    MoeQ::Wire mw{};
    /* KV groups */
    rad_kvgroup win = 0, tok = 0;
    std::map<int64_t, rad_kvgroup> comp, index, tail;
    /* --kv-cache-dtype fp8: the compressed latent and index-key entries as block-scaled E4M3
     * (rad_kv_fp8.h; kv_fmt()), the very values the bf16 cache holds. 0 keeps them bf16. */
    int lat_kvf = 0, idx_kvf = 0;
    /* The GGUF type of each linear weight the model ships in llama.cpp's blocks (lw()). */
    std::map<rad_weight, const char*> wty;
    /* IQR dense weights: lw()'s code view is `w`, its scale view `wsc`; `wdt` is the GEMM's dtype
     * (`i8a8h`, or an asymmetric rotated form) and `wrb` a trellis's rows per int8 scale. */
    std::map<rad_weight, rad_weight>   wsc;
    std::map<rad_weight, const char*>  wdt;
    std::map<rad_weight, int64_t>      wrb, wgroup;
    std::map<std::pair<int64_t, int64_t>, std::pair<rad_buf, rad_buf>> dense_pairs;
    /* The vision tower (config's vision_config): its encoder pass writes `vis.out` rows, which the
     * processor stages into the image-span token rows. Declared at TP1, replicated, like every
     * 0.9 GiB tower. */
    Ds41Vision vis;
    /* The quantiser each dense GEMM waits for (linear()). */
    std::map<rad_op, IqrQOp>           qops;
    bool fuse_qb = true, dedup_q = true;
    rad_buf iqr_q8 = 0, iqr_s8 = 0;   /* [max_tok, widest K] i8; [max_tok, widest K / 128] f32 */
    int64_t win_bs = 0;
    /* model-wide weights and ops */
    rad_weight token = 0, head = 0, final_gain = 0, tmap = 0, ple_table = 0;
    /* The Engram table stored as affine planes (a GGUF's IQ4_NL, the 1214 release's E4M3): views
     * gathered in place by embed_lookup_planes, `ple_group` values a scale; 0 for a plain bf16
     * table. */
    rad_weight ple_codes = 0, ple_scale = 0, ple_tab = 0;
    int64_t ple_group = 0;
    rad_op embed = 0, expand = 0, pre0 = 0, pre1 = 0, rope_a = 0, rope_b_step = 0, tok_map = 0;
    /* The encoder rows overwrite the token lookup before its reduction (MediaRows). */
    MediaRows mrows{};
    rad_op contract = 0, fnorm = 0, gather = 0, head_op = 0, embed_ar = 0;
    rad_buf oa_group = 0, head_bf16 = 0;
    rad_op head_cast = 0;
    rad_op cn_fin = 0;   /* contract + fnorm fused (fused()), or 0 */
    rad_op pcn_fin = 0;  /* the last post_f + contract + fnorm fused, or 0 */
    /* The loaded control vector (RadBuildCtx::cvec) and its rows' switch, or null and 0. */
    const RadControlVector* cvec = nullptr;
    rad_buf cv_on = 0;
    Dsp dsp{};
    /* The checkpoint is DeepSeek's release (is_release): the name map reads its tensors by
     * inference/model.py's names (ckpt_name), `n_stage` DSpark stages (mtp.*) after the trunk. */
    bool release = false;
    /* Images are served (the engine found the tower's weights, mm-max-patches > 0), so the routers
     * need the image-span corrections (bias_vl / exp_probs_b_vl). A container converted without
     * the tower keeps vision_config in its metadata but carries neither, and serves text. */
    bool vl = false;
    int n_stage = 0;
    /* Over several ranks a one-token step row-shards each Engram projection (buffers()): a rank
     * computes its block of the (hc + 1) * D output columns, e_n of them, from its own block of the
     * weight's rows into ekv_part, and a row-interleaved all_gather lays the blocks out as ekv's
     * row. Every block is e_cols wide; where the ranks do not split the width into whole 16-byte
     * words (three ranks), e_cols rounds up to 16 columns, the last rank computes the e_n < e_cols
     * columns left, and ekv's rows end in world * e_cols - (hc + 1) * D columns nothing reads.
     * Wider steps run the replicated projection. 0 at one rank. */
    int64_t e_cols = 0, e_n = 0;
    /* The trims declare applies (kTrim*, from step_trims). */
    int trim = 0;
    /* Causal encoder-decoder prefill split: the last KV source (n_layer / 2), -1 when the
     * checkpoint shape does not admit the split. When `ced` is true, single-sequence prefills
     * wider than two decoder bands run the encoder half over all rows and the decoder half over
     * the trailing band staged at [0, ced_tail). */
    int ced_cut = -1;
    bool ced = false;
    rad_op ced_h_in = 0, ced_p_in = 0, ced_h_out = 0;
    rad_buf ced_cu = 0, ced_used = 0;
    /* One immutable pinned {0, rows, rows} triplet per distinct band row count so queued H2D
     * copies never observe overwritten host memory across steps. */
    std::map<int64_t, int32_t*> ced_bounds_h;
    ~Model() {
        for (auto& e : ced_bounds_h)
            if (e.second) rad_dev_free(e.second, RAD_MEM_HOST_PINNED);
    }
    /* kTrimOnes: the shared arm's ones plane filled once a step, not once a layer. */
    rad_op shared_one = 0;
};
static std::unique_ptr<Model> models[MAX_RANKS];
/* A sizing declare's model (RadBuildCtx::shape_probe): the core declares again at smaller step sizes
 * to lend the activation arena above them to the expert slab, and the step keeps reading the real
 * declare's model, so a sizing declare writes here (one per thread: the core runs the levels and
 * ranks in parallel). */
static thread_local std::unique_ptr<Model> probe_model;
/* The model whose name map is being declared (declare() on this thread). */
static thread_local Model* naming = nullptr;

/* The checkpoint tensor a declared weight is read from. The declared names are llama.cpp's GGUF
 * names (`blk.N.attn_q_a.weight`, the drafter's stages as blk.{n_layer + s}), which a GGUF ships as
 * they are. DeepSeek's release ships the same tensors under inference/model.py's names, and
 * llama.cpp's converter (conversion/deepseek41.py, DeepseekV4Model._map_dsv4_tensor_name) only
 * renames them: no permutation, split or transpose. So this is a table of renames; the joins and
 * products the converter makes (the experts' stacks, the Engram tables, the Engram gate) are maps
 * of their own at their call sites. A name the table does not know is returned unchanged. */
static const char* ckpt_name(const char* declared) {
    Model* m = naming;
    if (!m || !m->release) return declared;
    static const struct { const char* gguf; const char* rel; } layer_t[] = {
        { "attn_norm.weight", "attn_norm.weight" },
        { "ffn_norm.weight", "ffn_norm.weight" },
        { "hc_attn_fn.weight", "hc_attn_fn" }, { "hc_attn_base.weight", "hc_attn_base" },
        { "hc_attn_scale.weight", "hc_attn_scale" }, { "hc_ffn_fn.weight", "hc_ffn_fn" },
        { "hc_ffn_base.weight", "hc_ffn_base" }, { "hc_ffn_scale.weight", "hc_ffn_scale" },
        { "attn_sinks.weight", "attn.attn_sink" },
        { "attn_q_a.weight", "attn.wq_a.weight" },
        { "attn_q_a_norm.weight", "attn.q_norm.weight" },
        { "attn_q_b.weight", "attn.wq_b.weight" },
        { "attn_kv.weight", "attn.wkv.weight" },
        { "attn_kv_a_norm.weight", "attn.kv_norm.weight" },
        { "attn_output_a.weight", "attn.wo_a.weight" },
        { "attn_output_b.weight", "attn.wo_b.weight" },
        { "attn_compressor_kv.weight", "attn.compressor.wkv.weight" },
        { "attn_compressor_gate.weight", "attn.compressor.wgate.weight" },
        { "attn_compressor_norm.weight", "attn.compressor.norm.weight" },
        { "indexer.attn_k.weight", "attn.indexer.wk.weight" },
        { "indexer.k_norm.weight", "attn.indexer.k_norm.weight" },
        { "indexer.attn_q_b.weight", "attn.indexer.wq_b.weight" },
        { "indexer.proj.weight", "attn.indexer.weights_proj.weight" },
        { "ffn_gate_inp.weight", "ffn.gate.weight" },
        { "exp_probs_b.bias", "ffn.gate.bias" },
        { "exp_probs_b_vl.bias", "ffn.gate.bias_vl" },
        { "ffn_gate_shexp.weight", "ffn.shared_experts.w1.weight" },
        { "ffn_up_shexp.weight", "ffn.shared_experts.w3.weight" },
        { "ffn_down_shexp.weight", "ffn.shared_experts.w2.weight" },
        { "engram_kv.weight", "engram.wkv.weight" } };
    const int last = m->n_stage - 1;
    const std::string d = declared;
    if (d == "token_embd.weight") return "embed.weight";
    if (d == "output.weight") return "head.weight";
    if (d == "output_norm.weight") return "norm.weight";
    if (d == "deepseek41.engram.token_map") return "engram.token_map";
    if (d == "dspark.fc.weight") return "mtp.0.main_proj.weight";
    if (d == "dspark.enc.output_norm.weight") return "mtp.0.main_norm.weight";
    if (d == "dspark.output_norm.weight") return m->nm.ckpt("mtp.%d.norm.weight", last);
    if (d == "dspark.markov_w1.weight") return m->nm.ckpt("mtp.%d.markov_head.embed.weight", last);
    if (d == "dspark.markov_w2.weight") return m->nm.ckpt("mtp.%d.markov_head.head.weight", last);
    int l = -1, at = 0;
    if (std::sscanf(declared, "blk.%d.%n", &l, &at) != 1 || at <= 0) return declared;
    const char* suffix = declared + at;
    for (const auto& e : layer_t)
        if (std::strcmp(e.gguf, suffix) == 0)
            return l < m->c.n_layer ? m->nm.ckpt("layers.%d.%s", l, e.rel)
                                    : m->nm.ckpt("mtp.%d.%s", l - (int)m->c.n_layer, e.rel);
    return declared;
}

/* Set while a tailed source (ratio > 1) declares the compressor's per-row ops
 * (pool, norm, angles, the index key's and the latent's norm/rope/round trip and stores): their
 * declared row range is pinned at m.work, so each keeps the kernel that m.work selects while step()
 * issues them over ceil(T / ratio) + sequences rows, the most work items qsa_work can fill. A row's
 * bytes then don't depend on how many rows run. The index key GEMM is declared unpinned and issued
 * over the same rows: a bf16 GEMM's rows are byte-identical to one another (one WMMA per 16 K in
 * ascending order into each of the split's slices, the slices summed in order from zero) and its
 * split count comes from N and K, not from the rows, so its rows keep their bytes too. */
static thread_local bool t_pin_rows = false;
static int64_t m_lo(int64_t rows) { return t_pin_rows ? rows : 1; }
struct PinRows {
    explicit PinRows(bool on) { t_pin_rows = on; }
    ~PinRows() { t_pin_rows = false; }
    PinRows(const PinRows&) = delete;
    PinRows& operator=(const PinRows&) = delete;
};

static rad_op op(RadBuilder* b, const char* name, std::vector<RadParam> ps,
                 std::vector<rad_weight> ws, std::initializer_list<rad_buf> rd,
                 std::initializer_list<rad_buf> wr) {
    const rad_op h = rad_decl_op(b, name, ps.data(), (int)ps.size(),
                                 ws.empty() ? nullptr : ws.data(), (int)ws.size());
    return rw(b, h, rd, wr);
}
static rad_weight wt(RadBuilder* b, const char* name, uint32_t dt,
                     std::initializer_list<int64_t> shape, RadWeightGroup grp,
                     int access = RAD_ACCESS_PER_TOKEN) {
    if (map_copy(b, name, ckpt_name(name)) != RAD_OK) return 0;
    return decl_w(b, name, dt, shape, access, RAD_SHARD_NONE, grp);
}
/* A weight split over the ranks: this rank's [lo, hi) of its split dimension (rows for
 * RAD_SHARD_ROW, columns for RAD_SHARD_COL), declared at `shape`, which must already be that
 * extent. An explicit span because the attention world can be smaller than the world. */
static rad_weight wts(RadBuilder* b, const Geom& g, const char* name, uint32_t dt,
                      std::initializer_list<int64_t> shape, RadWeightGroup grp, int shard, int64_t lo,
                      int64_t hi, int access = RAD_ACCESS_PER_TOKEN) {
    if (map_copy(b, name, ckpt_name(name)) != RAD_OK) return 0;
    const rad_weight w = decl_w(b, name, dt, shape, access, g.world > 1 ? shard : RAD_SHARD_NONE, grp);
    if (!w) {
        fprintf(stderr, "radiance: deepseek41: weight %s refused\n", name);
        return 0;
    }
    if (g.world > 1 && rad_weight_shard_span(b, w, lo, hi) != RAD_OK) {
        fprintf(stderr, "radiance: deepseek41: %s's span [%lld, %lld) refused\n", name, (long long)lo,
                (long long)hi);
        return 0;
    }
    return w;
}
/* A linear's weight, [n, k] at this rank's extents: llama.cpp's blocks when the model ships it
 * so (a GGUF weight, imported as its type's planes; rad_ggml.h), declared at the codes' dtype and
 * read by gemm_nt_ggml, else bf16. A block's values run along k, so k and a column span must cut
 * whole blocks. With `shard` and a world above one, this rank holds [lo, hi) of the split
 * dimension. With `src`, the weight is a second view of the one declared as `src` and is read from
 * that weight's entry in the model, so it needs no entry or name map of its own. */
static rad_weight lw(RadBuilder* b, Model& m, const char* name, int64_t n, int64_t k,
                     RadWeightGroup grp, int shard = RAD_SHARD_NONE, int64_t lo = 0, int64_t hi = 0,
                     bool mapped = false, int access = RAD_ACCESS_PER_TOKEN,
                     const char* src = nullptr) {
    if (!mapped && !src && map_copy(b, name, ckpt_name(name)) != RAD_OK) return 0;
    RadEncoding e{};
    int64_t blk = 0;
    const bool known = weight_enc(b, src ? src : name, &e);
    /* Block fp8 and MXFP4 have no GEMM in this build: such a weight is refused by name rather than
     * declared at a dtype it is not stored at. */
    if (const char* gone = known ? linear_retired(e) : nullptr) {
        linear_refuse_retired(name, gone);
        return 0;
    }
    const char* ty = known ? ggml_type_of(e, &blk) : nullptr;
    const bool split = m.g.world > 1 && shard != RAD_SHARD_NONE;
    const W8hForm form = known ? linear_w8h_form(e) : W8hForm::None;
    const bool w8 = known && linear_is_w8(e);
    const bool wnh = known && linear_is_wnh(e);
    /* A rotated or int8 narrow weight: lw()'s codes are a view of the stored planes, its scale
     * plane a second view; the GEMM decodes them where it reads them (libr4d's IQR rows). */
    if (form != W8hForm::None || w8 || wnh) {
        const bool trellis = form == W8hForm::Trellis;
        const RadEncPlane* tpl = trellis ? rad_enc_plane(&e, "trellis") : nullptr;
        const int64_t wb = trellis && tpl ? tpl->block[1] : 0;
        const int64_t group = linear_w8h_group(e);
        if ((n % 16) || (k % (trellis ? 256 : group))) {
            fprintf(stderr, "radiance: deepseek41: %s is an IQR weight; a dense IQR GEMM takes rows in "
                            "16s and K in whole 256s, this rank reads %lldx%lld\n",
                    name, (long long)n, (long long)k);
            return 0;
        }
        if (split && shard == RAD_SHARD_COL && (lo % group || hi % group)) {
            fprintf(stderr, "radiance: deepseek41: %s is an IQR weight, and this rank's column slice "
                            "[%lld, %lld) cuts a %lld-column scale group\n",
                    name, (long long)lo, (long long)hi, (long long)group);
            return 0;
        }
        const char* cv = form == W8hForm::Zero    ? "codes,zero"
                       : form == W8hForm::Table ? "codes,table"
                       : form == W8hForm::Grid  ? "codes,grid"
                       : form == W8hForm::Trellis
                             ? (linear_w8h_mad(e) ? "codes,trellis,trellis.mad" : "codes,trellis")
                       : wnh                    ? "codes,zero"
                                                : "codes";
        std::string base(name);
        const bool suffix = base.size() > 7 && base.compare(base.size() - 7, 7, ".weight") == 0;
        if (suffix) base.resize(base.size() - 7);
        const char* sn = m.nm.f("%s.scale", base.c_str());
        const bool rowf = form != W8hForm::None && linear_w8h_rowf(e);
        const bool iq8r = linear_is_iq8r(e);
        const bool two = iq8r || (form != W8hForm::None && linear_w8h_scale2(e));
        const char* sv = wnh ? "scale,zero" : rowf ? "scale,scale.col" : two ? "scale,scale.1" : "scale";
        const uint32_t sdt = wnh ? (uint32_t)RAD_F16 : rowf ? (uint32_t)RAD_F32
                           : two ? (uint32_t)(iq8r ? RAD_U8 : RAD_F8E4M3) : (uint32_t)RAD_BF16;
        const bool logical = wnh || rowf || two;
        const rad_weight w = decl_view(b, name, src, cv, e.plane[0].dtype, { n, k }, access,
                                       split ? shard : RAD_SHARD_NONE, grp);
        const rad_weight ws = decl_view(b, sn, src ? src : name, sv, sdt,
                                        { n, logical ? k : k / RAD_SCALE_GROUP }, access,
                                        split ? shard : RAD_SHARD_NONE, grp);
        if (!w || !ws) {
            fprintf(stderr, "radiance: deepseek41: IQR weight %s refused\n", name);
            return 0;
        }
        if (split && (rad_weight_shard_span(b, w, lo, hi) != RAD_OK ||
                      rad_weight_shard_span(b, ws, logical || shard == RAD_SHARD_ROW ? lo : lo / RAD_SCALE_GROUP,
                                            logical || shard == RAD_SHARD_ROW ? hi : hi / RAD_SCALE_GROUP) != RAD_OK)) {
            fprintf(stderr, "radiance: deepseek41: %s's IQR span [%lld, %lld) refused\n",
                    name, (long long)lo, (long long)hi);
            return 0;
        }
        m.wsc[w] = ws;
        m.wdt[w] = wnh ? (e.plane[0].dtype == RAD_U5 ? "w5a8i8" : "w4a8i8_asym")
                       : form != W8hForm::None ? "i8a8h" : "i8a8";
        m.wrb[w] = wb;
        m.wgroup[w] = group;
        return w;
    }
    const bool split_ggml = split;
    if (ty && (k % blk || (split_ggml && shard == RAD_SHARD_COL && (lo % blk || hi % blk)))) {
        fprintf(stderr, "radiance: deepseek41: %s is GGUF %s, whose blocks cover %lld of K; this rank "
                        "reads %lld columns%s\n", name, ty, (long long)blk, (long long)k,
                split_ggml && shard == RAD_SHARD_COL ? " of a slice" : "");
        return 0;
    }
    const rad_weight w = decl_view(b, name, src, nullptr, ty ? ggml_codes_dtype(e) : (uint32_t)RAD_BF16,
                                   { n, k }, access, split_ggml ? shard : RAD_SHARD_NONE, grp);
    if (!w) {
        fprintf(stderr, "radiance: deepseek41: weight %s refused\n", name);
        return 0;
    }
    if (split_ggml && rad_weight_shard_span(b, w, lo, hi) != RAD_OK) {
        fprintf(stderr, "radiance: deepseek41: %s's span [%lld, %lld) refused\n", name, (long long)lo,
                (long long)hi);
        return 0;
    }
    if (ty) m.wty[w] = ty;
    return w;
}
/* y = x . w^T over lw()'s weight: for a GGUF block it is gemm_nt_ggml, for an IQR view gemm_nt_q
 * at the weight's code dtype over a rotated int8 activation pair, otherwise gemm_nt at bf16. */
static rad_op linear(RadBuilder* b, Model& m, int64_t rows, rad_weight w, int64_t n,
                     int64_t k, rad_buf x, rad_buf y) {
    if (!w || !x || !y) return 0;
    const auto s = m.wsc.find(w);
    if (s != m.wsc.end()) {
        const char* qdt = m.wdt.at(w);
        const bool rot = std::strcmp(qdt, "i8a8") != 0;
        const int64_t group = m.wgroup.at(w);
        /* The activation width can exceed the trunk's (Engram and DSpark context).
         * A 256-column IQ8R scale also needs a different pitch from a 128-column scale.
         * Share only exact-shaped, dense pairs across these sequential GEMMs. */
        auto& pair = m.dense_pairs[{ k, group }];
        if (!pair.first) {
            const auto& g = m.g;
            const int64_t height = std::max({ g.max_tok + g.max_seqs, g.max_logit_rows, m.dsp.Q });
            pair.first = decl_b(b, m.nm.f("dense_i8_%lld_%lld", (long long)k, (long long)group),
                                RAD_I8, { height, k });
            pair.second = decl_b(b, m.nm.f("dense_scale_%lld_%lld", (long long)k, (long long)group),
                                 RAD_F32, { height, k / group });
        }
        if (!pair.first || !pair.second) return 0;
        const rad_op qop = decl_quant_act(b, rot ? "had_quant_act_i8g" : "quant_act_i8g", rows,
                                          k, (int)group, x, pair.first, pair.second);
        if (!qop) return 0;
        std::vector<RadParam> ps = { RAD_RANGE("M", 1, rows), RAD_INT("N", n), RAD_INT("K", k),
                                     RAD_INT("group", group), RAD_STR("dtype", qdt) };
        const int64_t wrb = m.wrb.at(w);
        if (wrb > 1) ps.push_back(RAD_INT("w_rb", wrb));
        std::vector<rad_weight> wts = { w, s->second };
        const rad_op h = op(b, "gemm_nt_q", ps, wts, { pair.first, pair.second }, { y });
        if (h) m.qops[h] = IqrQOp{ qop, pair.first, pair.second, rot };
        return h;
    }
    const auto t = m.wty.find(w);
    if (t != m.wty.end())
        return op(b, "gemm_nt_ggml",
                  { RAD_RANGE("M", 1, rows), RAD_INT("N", n), RAD_INT("K", k), RAD_STR("type", t->second),
                    RAD_STR("dtype", m.g.dtype) },
                  { w }, { x }, { y });
    return op(b, "gemm_nt",
              { RAD_RANGE("M", 1, rows), RAD_INT("N", n), RAD_INT("K", k), RAD_STR("dtype", m.g.dtype) },
              { w }, { x }, { y });
}
/* Quantised GEMMs take both activation planes and both weight planes. */
static void lin_issue(RadCtx* x, Model& m, rad_op h, int64_t rows, RadOperand a, rad_weight w,
                      RadOperand y, bool reuse = false) {
    const auto q = m.qops.find(h);
    if (q != m.qops.end()) {
        const auto& p = q->second;
        if (!reuse) RAD_ISSUE_N(x, p.op, rows, a, brows(p.codes, rows), brows(p.scales, rows));
        RAD_ISSUE_N(x, h, rows, brows(p.codes, rows), brows(p.scales, rows), RAD_W(w),
                    RAD_W(m.wsc.at(w)), y, RAD_NONE, RAD_NONE);
        return;
    }
    RAD_ISSUE_N(x, h, rows, a, RAD_W(w), y);
}

/* A quantised head uses gemm_nt_q, whose output is BF16. The sampler and DSpark's
 * selector both consume FP32 logits at the local vocabulary width. */
static rad_op logits_head(RadBuilder* b, Model& m, int64_t rows, rad_buf input, rad_buf output,
                          const char* scratch, rad_buf& temp, rad_op& cast) {
    const int64_t n = m.g.n_vocab, k = m.c.n_embd;
    if (m.wsc.count(m.head)) {
        temp = decl_b(b, m.nm.f("%s", scratch), RAD_BF16, { rows, n });
        const rad_op gemm = linear(b, m, rows, m.head, n, k, input, temp);
        if (!gemm) return 0;
        cast = cast_op(b, rows, n, "bf16", "f32", temp, output);
        return cast ? gemm : 0;
    }
    const auto ht = m.wty.find(m.head);
    if (ht != m.wty.end())
        return op(b, "logits_gemm_ggml",
                  { RAD_RANGE("M", 1, rows), RAD_INT("n_vocab", n), RAD_INT("n_embd", k),
                    RAD_STR("type", ht->second), RAD_STR("dtype", "bf16") },
                  { m.head }, { input }, { output });
    return op(b, "logits_gemm",
              { RAD_RANGE("M", 1, rows), RAD_INT("n_vocab", n), RAD_INT("n_embd", k), RAD_STR("dtype", "bf16") },
              { m.head }, { input }, { output });
}

static void issue_head(RadCtx* x, Model& m, rad_op gemm, int64_t rows, rad_buf input, rad_buf output,
                       rad_buf temp, rad_op cast) {
    lin_issue(x, m, gemm, rows, brows(input, rows), m.head, brows(cast ? temp : output, rows));
    if (cast) RAD_ISSUE_N(x, cast, rows, brows(temp, rows), brows(output, rows));
}

/* gemm_nt_q reads pitched activation rows through its quantiser, but its output
 * must be dense (r4d_quant_args.h). Copy each such group into the strided result. */
static int output_group(RadBuilder* b, Model& m, Layer& L, int64_t rows, int64_t width,
                        rad_weight w, rad_buf input, rad_buf output, rad_buf& temp, const char* name) {
    const bool pack = m.gr > 1 && m.wsc.count(w);
    if (pack && !temp) temp = decl_b(b, m.nm.f("%s", name), RAD_BF16, { rows, m.c.o_rank });
    const rad_op gemm = linear(b, m, rows, w, m.c.o_rank, width, input, pack ? temp : output);
    if (!gemm) return RAD_E_INVAL;
    const rad_op copy = pack ? cast_op(b, rows, m.c.o_rank, "bf16", "bf16", temp, output) : 0;
    if (pack && !copy) return RAD_E_INVAL;
    L.o_a.push_back(gemm);
    L.o_a_copy.push_back(copy);
    return RAD_OK;
}

static void issue_output_groups(RadCtx* x, Model& m, const Layer& L, int64_t rows, int64_t width,
                                rad_buf input, rad_buf output, rad_buf temp) {
    for (size_t j = 0; j < L.o_a.size(); ++j) {
        const auto y = bcol(output, j * m.c.o_rank, m.c.o_rank, rows);
        lin_issue(x, m, L.o_a[j], rows, bcol(input, j * width, width, rows), L.wo_a[j],
                  L.o_a_copy[j] ? brows(temp, rows) : y);
        if (L.o_a_copy[j]) RAD_ISSUE_N(x, L.o_a_copy[j], rows, brows(temp, rows), y);
    }
}

static rad_op rmsnorm(RadBuilder* b, const Model& m, int64_t rows, rad_weight w, int64_t n,
                      rad_buf x, rad_buf y) {
    return op(b, "rmsnorm",
              { RAD_RANGE("M", m_lo(rows), rows), RAD_INT("n", n), RAD_F64("eps", m.c.eps),
                RAD_STR("dtype", "bf16") },
              { w }, { x }, { y });
}
static rad_op rope_rows(RadBuilder* b, const Model& m, int64_t rows, int64_t heads, int64_t hd,
                        int inverse, rad_buf x, rad_buf cs, rad_buf pos = 0) {
    const rad_op h = op(b, "ds41_rope_rows",
              { RAD_RANGE("M", m_lo(rows), rows), RAD_INT("n_head", heads), RAD_INT("head_dim", hd),
                RAD_INT("rot", m.c.rope), RAD_INT("off", hd - m.c.rope), RAD_STR("mode", "gptj"),
                RAD_INT("inverse", inverse), RAD_STR("dtype", "bf16") },
              {}, { x, cs }, { x });
    if (h && pos) rad_op_reads(b, h, &pos, 1);
    return h;
}
static rad_op roundtrip(RadBuilder* b, int64_t rows, int64_t n, int64_t block, const char* fmt,
                        const char* scale, rad_buf x) {
    return op(b, "quant_roundtrip",
              { RAD_RANGE("M", m_lo(rows), rows), RAD_INT("n", n), RAD_INT("block", block),
                RAD_STR("format", fmt), RAD_STR("scale", scale), RAD_STR("dtype", "bf16") },
              {}, { x }, { x });
}
static rad_op entry_store(RadBuilder* b, int64_t rows, int64_t n, int64_t bs, rad_buf x,
                          rad_buf page, const char* format) {
    std::vector<RadParam> ps = { RAD_RANGE("M", m_lo(rows), rows), RAD_INT("n", n), RAD_INT("block_size", bs),
                                 RAD_STR("dtype", "bf16") };
    if (format) ps.push_back(RAD_STR("format", format));
    return op(b, "entry_store", ps, {}, { x, page }, {});
}

/* ---- fused chains (docs/OPS.md rmsnorm_rope_roundtrip, rope_rows_roundtrip,
 * mhc_collapse_rmsnorm): one launch for a chain of two or three dependent ops on the same rows,
 * the same bytes as the chain (a kernel library's `replaces`). A decode step pays a fixed cost per
 * dependent launch, so this is most of what the small ops cost there. They are device-only (libr4d
 * declares them; libref has no row): each declares the fused op only where a loaded library
 * declares and serves it, and returns 0 otherwise, and the caller then declares the chain. */
static rad_op fused(RadBuilder* b, const char* name, std::vector<RadParam> ps,
                    std::vector<rad_weight> ws, std::initializer_list<rad_buf> rd,
                    std::initializer_list<rad_buf> wr, rad_buf pos = 0) {
    if (!rad_op_declared(b, name)) return 0;
    const rad_op h = rad_decl_op(b, name, ps.data(), (int)ps.size(),
                                 ws.empty() ? nullptr : ws.data(), (int)ws.size());
    if (!h || !rad_op_resolved(b, h)) return 0;
    /* `positions` from a work buffer (the compressor tail's comp_bpos) is a read like any other */
    if (pos) rad_op_reads(b, h, &pos, 1);
    return rw(b, h, rd, wr);
}
/* The fused norm writes both outputs of the unfused chain. The indexer can
 * still read the unrotated, rounded BF16 query while Q-B reads the codes. */
static rad_op query_norm_pair(RadBuilder* b, const Model& m, const Layer& L, int64_t rows,
                              rad_buf input, rad_buf output) {
    const auto q = m.qops.find(L.q_b);
    if (!m.fuse_qb || q == m.qops.end() || !q->second.rotated) return 0;
    const auto& p = q->second;
    return fused(b, "rmsnorm_had_quant_i8g",
                 { RAD_RANGE("M", 1, rows), RAD_INT("n", m.c.q_lora), RAD_F64("eps", m.c.eps),
                   RAD_INT("group", m.wgroup.at(L.wq_b)), RAD_STR("dtype", "bf16"), RAD_F64("wadd", 0.0) },
                 { L.q_norm }, { input }, { p.codes, p.scales, output });
}

static void issue_query_norm(RadCtx* x, const Model& m, const Layer& L, int64_t rows,
                             rad_buf input, rad_buf output) {
    if (L.qb_f) {
        const auto& p = m.qops.at(L.q_b);
        RAD_ISSUE_N(x, L.qb_f, rows, brows(input, rows), RAD_NONE, RAD_W(L.q_norm),
                    brows(p.codes, rows), brows(p.scales, rows), brows(output, rows));
    } else
        RAD_ISSUE_N(x, L.q_an, rows, brows(input, rows), RAD_W(L.q_norm), brows(output, rows));
}

static void plan_query_pairs(Model& m) {
    if (!m.fuse_qb && !m.dedup_q) return;
    /* Only consecutive consumers of the same input share a pair. Pair identity
     * checks K and scale group. Plain and Hadamard-rotated inputs never mix. */
    const auto share = [&](rad_op a, rad_op b) {
        if (!m.dedup_q) return false;
        const auto x = m.qops.find(a), y = m.qops.find(b);
        return x != m.qops.end() && y != m.qops.end() && x->second.codes == y->second.codes &&
               x->second.scales == y->second.scales && x->second.rotated == y->second.rotated;
    };
    for (auto& L : m.layers) {
        /* The compressor, Q-A and KV consume xn. The index projection issues
         * between query norm and Q-B, so its quantiser may overwrite the pair. */
        L.reuse_qa = L.src && share(L.c_gemm, L.q_a);
        L.reuse_kv = share(L.q_a, L.kv_g);
        if (L.i_score && m.qops.count(L.i_q)) {
            L.qb_f = 0;
            L.reuse_qb = share(L.i_q, L.q_b);
        }
    }
    rad_op previous = 0;
    for (auto& L : m.dsp.st) {
        /* Unlike the trunk, DSpark issues Q-B between Q-A and KV. All context
         * projections read a single, unchanged set of normalized tap rows. */
        const auto qb = m.qops.find(L.q_b);
        L.reuse_kv = share(L.q_a, L.kv_g) &&
                     (qb == m.qops.end() || m.qops.at(L.q_a).codes != qb->second.codes);
        L.reuse_context = share(previous, L.d_kv);
        previous = L.d_kv;
    }
}

/* rmsnorm (x, w -> y) then rope_rows and roundtrip over y, as one op: one head of n columns. */
static rad_op norm_rope_rt(RadBuilder* b, const Model& m, int64_t rows, rad_weight w, int64_t n,
                           int64_t block, const char* fmt, const char* scale, rad_buf x, rad_buf y,
                           rad_buf cs, rad_buf pos = 0) {
    return fused(b, "rmsnorm_rope_roundtrip",
                 { RAD_RANGE("M", m_lo(rows), rows), RAD_INT("n", n), RAD_F64("eps", m.c.eps),
                   RAD_INT("n_head", 1), RAD_INT("head_dim", n), RAD_INT("rot", m.c.rope),
                   RAD_INT("off", n - m.c.rope), RAD_STR("mode", "gptj"), RAD_INT("inverse", 0),
                   RAD_INT("block", block), RAD_STR("format", fmt), RAD_STR("scale", scale),
                   RAD_STR("dtype", "bf16") },
                 { w }, { x, cs }, { y }, pos);
}
/* rope_rows then roundtrip over all heads * hd columns of x, in place, as one op. */
static rad_op rope_rt(RadBuilder* b, const Model& m, int64_t rows, int64_t heads, int64_t hd,
                      int inverse, int64_t block, const char* fmt, const char* scale, rad_buf x,
                      rad_buf cs, rad_buf pos = 0) {
    return fused(b, "rope_rows_roundtrip",
                 { RAD_RANGE("M", m_lo(rows), rows), RAD_INT("n_head", heads), RAD_INT("head_dim", hd),
                   RAD_INT("rot", m.c.rope), RAD_INT("off", hd - m.c.rope), RAD_STR("mode", "gptj"),
                   RAD_INT("inverse", inverse), RAD_INT("block", block), RAD_STR("format", fmt),
                   RAD_STR("scale", scale), RAD_STR("dtype", "bf16") },
                 {}, { x, cs }, { x }, pos);
}
/* mhc_collapse (h, pre -> x) then rmsnorm (x, w -> y), as one op. */
static rad_op collapse_norm(RadBuilder* b, const Model& m, int64_t rows, rad_weight w, rad_buf h,
                            rad_buf pre, rad_buf x, rad_buf y) {
    return fused(b, "mhc_collapse_rmsnorm",
                 { RAD_RANGE("M", 1, rows), RAD_INT("n", m.c.n_embd), RAD_INT("hc", m.c.hc),
                   RAD_F64("eps", m.c.eps), RAD_STR("dtype", "bf16") },
                 { w }, { h, pre }, { x, y });
}
/* mhc_post (in, h, post, comb -> out), mhc_collapse (out, pre -> x), rmsnorm (x, w -> y), as one
 * op. */
static rad_op post_collapse_norm(RadBuilder* b, const Model& m, int64_t rows, rad_weight w,
                                 rad_buf in, rad_buf h, rad_buf out, rad_buf pre, rad_buf x,
                                 rad_buf y) {
    return fused(b, "mhc_post_collapse_rmsnorm",
                 { RAD_RANGE("M", 1, rows), RAD_INT("n", m.c.n_embd), RAD_INT("hc", m.c.hc),
                   RAD_F64("eps", m.c.eps), RAD_STR("dtype", "bf16") },
                 { w }, { in, h, m.post, m.comb, pre }, { out, x, y });
}

/* Row cap of libr4d's ar_mhc_post_collapse_rmsnorm. Declaration and the row the MoE block hands
 * off share this bound, so a prefill wider than it keeps the separate all-reduce. */
static constexpr int64_t kArPcnMaxRows = 32;

/* The worlds the fused form below runs at: four, and three on the exact wire (the three-rank row
 * has no lossy form, and its fold is the three-rank all_reduce's). A test clears ar_pcn3 for the
 * separate all-reduce at three ranks. */
static bool ar_pcn3 = true;
static bool ar_pcn_world(const Model& m) {
    return m.ar_pcn6 || m.g.world == 4 || (m.g.world == 3 && ar_pcn3 && m.g.wire_exact);
}

/* Four-rank all_reduce fused into mhc_post_collapse_rmsnorm (`in` is read and written): wire 0
 * is the exact sum, wire 6 the tiered int8 one. Zero where the world is not ar_pcn_world's, or the
 * shape is outside the kernel's. The plain post_collapse_norm stays declared beside it and is what
 * runs when this one is not taken. */
static rad_op ar_post_collapse_norm(RadBuilder* b, const Model& m, int64_t rows, int wire,
                                    rad_weight w, rad_buf in, rad_buf h, rad_buf post, rad_buf comb,
                                    rad_buf out, rad_buf pre, rad_buf x, rad_buf y) {
    if (!ar_pcn_world(m) || rows < 1 || m.c.n_embd < 16 || m.c.n_embd > 16384 ||
        (m.c.n_embd % 16) != 0 || m.c.hc < 2 || m.c.hc > 8)
        return 0;
    if (wire == 6 && (m.g.world != 4 || m.g.wire_exact || m.c.n_embd < 128 ||
                      (m.c.n_embd % 32) != 0))
        return 0;
    if (wire == 0 && ar_wide_write_rows(m.g) < 1) return 0;
    const int64_t ar_rows = std::min<int64_t>(rows, kArPcnMaxRows);
    if (ar_rows < 1) return 0;
    return fused(b, "ar_mhc_post_collapse_rmsnorm",
                 { RAD_RANGE("M", 1, ar_rows), RAD_INT("n", m.c.n_embd), RAD_INT("hc", m.c.hc),
                   RAD_F64("eps", m.c.eps), RAD_INT("world_size", m.g.world),
                   RAD_STR("dtype", "bf16"), RAD_INT("wire", wire) },
                 { w }, { in, h, post, comb, pre }, { out, in, x, y });
}

/* The shared expert is split by width, and a rank's K slice of its down projection must fall on
 * the encoding's block boundary along K: 256 columns for the GGUF k- and i-quant superblocks, 128 for
 * block fp8, 32 for legacy GGUF, 1 for bf16. A slice on a 256-column boundary is on every
 * one's. The even split is kept wherever each rank's share is whole 256-column blocks (and wherever
 * the width is no whole number of them, where the encoding decides at declare); otherwise
 * the width splits by whole blocks, the first nb % world ranks one block more. DeepSeek-V4.1-Flash's
 * 2304 columns are nine blocks: three ranks take three each, and four ranks 768/512/512/512 where
 * the even 576 would cut a superblock. Each rank computes its gate/up columns and K slice of down,
 * and the all-reduce sums the partials (MoeQ::Config::shared_lo). */
static constexpr int64_t kSharedBlock = 256;

static void shared_slice(int64_t n_ff, int world, int rank, int64_t* lo, int64_t* hi) {
    *lo = *hi = 0;
    if (world <= 1 || n_ff % kSharedBlock) return;
    if (n_ff % world == 0 && (n_ff / world) % kSharedBlock == 0) return;
    const int64_t nb = n_ff / kSharedBlock, base = nb / world, extra = nb % world;
    const int64_t b0 = rank * base + std::min<int64_t>(rank, extra);
    *lo = b0 * kSharedBlock;
    *hi = (b0 + base + (rank < extra ? 1 : 0)) * kSharedBlock;
}

static int geometry(Model& m, const RadBuildCtx* ctx) {
    auto& g = m.g;
    const auto& c = m.c;
    g.n_layer = c.n_layer;
    g.n_embd = c.n_embd;
    g.head_dim = c.head_dim;
    const int world = ctx->world_size ? ctx->world_size : 1;
    g.world = world;
    g.rank = ctx->rank;
    /* The attention world: the largest d <= world that divides both the output groups and the
     * heads; the ranks past it are attention-zero (Geom::attn_world). There is one latent KV head,
     * so geom_from's KV-head rule does not apply: three ranks attend on two, four on four. */
    int aw = 1;
    for (int d = world; d >= 1; --d)
        if (c.o_groups % d == 0 && c.n_head % d == 0) {
            aw = d;
            break;
        }
    g.attn_world = aw;
    g.attn_zero = ctx->rank >= aw;
    g.attn_rank = g.attn_zero ? aw - 1 : ctx->rank;
    m.aw = aw;
    m.ar = g.attn_rank;
    m.zero = g.attn_zero;
    m.gr = c.o_groups / aw;
    g.n_head_all = c.n_head;
    g.n_head = c.n_head / aw;
    g.n_head_kv = g.n_head_kv_all = 1;
    /* Routed experts are expert-parallel: each rank holds n_expert / world whole experts, an even
     * count (the grouped GEMM takes two parity tables), and the router stays replicated. Whole
     * experts are what the bf16 and quantised expert paths both serve, at any world (an expert's
     * width split into whole quant blocks holds at three ranks but not at four). The shared expert
     * is split by width. */
    int64_t sh_lo = 0, sh_hi = 0;
    shared_slice(c.n_ff, world, ctx->rank, &sh_lo, &sh_hi);
    /* The routed experts a rank holds: n_expert / world each, or the expert-split list
     * (RadBuildCtx::expert_split, rad_expert_split.h). Even counts: the grouped GEMM takes two
     * tables by parity. */
    bool split_given = false;
    if (!rad_expert_split(c.n_expert, world, ctx->rank, 2, ctx->expert_split, &m.ne_rank, &m.ne_base,
                          &split_given)) {
        if (split_given)
            fprintf(stderr, "radiance: deepseek41: expert-split %s does not split %lld experts over "
                            "%d ranks (one even count a rank, comma-separated, summing to the model's)\n",
                    ctx->expert_split, (long long)c.n_expert, world);
        else
            fprintf(stderr, "radiance: deepseek41: %lld experts do not split over %d ranks (an even count of "
                            "whole experts each)\n", (long long)c.n_expert, world);
        return RAD_E_UNSUPPORTED;
    }
    if (sh_hi == 0 && c.n_ff % world) {
        fprintf(stderr, "radiance: deepseek41: the shared expert's width %lld does not split over %d ranks\n",
                (long long)c.n_ff, world);
        return RAD_E_UNSUPPORTED;
    }
    m.custom_split = split_given;
    const char* rates = std::getenv("RADIANCE_DS41_EXPERT_RATES");
    const char* order = std::getenv("RADIANCE_DS41_EXPERT_ORDER");
    if ((!rates || !std::strcmp(rates, "1")) && order && *order) {
        // The 1214 cook emits a little-endian int32 matrix, one permutation
        // per trunk layer. Validate it in full before declaring any experts.
        if (c.n_layer != 40 || c.n_expert != 384 || split_given)
            return RAD_E_UNSUPPORTED;
        struct FileCloser { void operator()(FILE* fp) const { if (fp) std::fclose(fp); } };
        std::unique_ptr<FILE, FileCloser> file(std::fopen(order, "rb"));
        if (!file) return RAD_E_IO;
        uint8_t row[384 * 4];
        for (int l = 0; l < 40; ++l) {
            if (std::fread(row, 1, sizeof row, file.get()) != sizeof row) return RAD_E_IO;
            bool seen[384]{};
            for (int i = 0; i < 384; ++i) {
                const uint8_t* q = row + 4 * i;
                const int id = q[0] + 256 * q[1];
                if (q[2] || q[3] || id >= 384 || seen[id]) return RAD_E_FORMAT;
                seen[id] = true;
                m.trunk_order.push_back(id);
            }
        }
        if (std::fgetc(file.get()) != EOF || std::ferror(file.get())) return RAD_E_FORMAT;
    }
    g.n_ff_all = c.n_ff;
    /* This rank's width of the shared expert (its buffers and the MoE block's n_ff_shared). */
    g.n_ff = sh_hi ? sh_hi - sh_lo : c.n_ff / world;
    m.sh_lo = sh_lo;
    m.sh_hi = sh_hi;
    g.n_vocab_all = c.n_vocab;
    g.n_vocab = shard_extent(c.n_vocab, world, ctx->rank);
    g.vocab_off = shard_begin(c.n_vocab, world, ctx->rank);
    g.max_tok = ctx->max_tok;
    g.max_ctx = ctx->max_ctx;
    g.max_seqs = ctx->max_seqs;
    g.max_spec = ctx->max_spec;
    g.max_logit_rows = std::min<int64_t>(g.max_tok, g.max_seqs * (g.max_spec + 1));
    if (ctx->max_out_rows > g.max_logit_rows) g.max_logit_rows = ctx->max_out_rows;
    g.eps = (float)c.eps;
    g.theta = (float)c.theta;
    g.dtype = "bf16";
    g.act_dtype = RAD_BF16;
    g.w_bf16 = true;
    /* The all-reduce wire is exact unless --tp-wire wht6 asks for the lossy one (libr4d has the
     * tiered-int8 two-shot at three and four ranks and the rotated 6-bit at two, for bf16 messages
     * from --tp-wire-min-kb up, which here are the prefill chunks'). A world or a message libr4d has
     * no lossy row for stops the start by name. */
    g.wire_exact = ctx->tp_wire_lossy ? 0 : 1;
    m.ar_pcn6 = g.world == 6 && g.wire_exact;
    g.wire_min_bytes = ctx->tp_wire_min_bytes;
    return g.max_tok < 1 || g.max_ctx < 1 || g.max_seqs < 1 ? RAD_E_INVAL : RAD_OK;
}

/* index_candidates' keep words a row (docs/OPS.md): a bit a block of `block` positions. */
static int64_t keep_words(int64_t width, int64_t block) {
    return block < 1 || width < 1 ? 0 : ((width + block - 1) / block + 31) / 32;
}

/* The indexer's score plane is a row's score of every compressed position, [rows, cmax] f32 with
 * cmax = max_ctx / (the smallest ratio) + 1: at ratio 1, 8192-row chunks and 256k of context a
 * whole step's plane would be 8 GiB, and the candidates' mask (live from the candidate layer to the
 * last that reads it) as much again. So a step is scored in runs of rows into one plane of at most
 * kScorePlane bytes (but never fewer than kScoreRunMin rows), each run selected from before the next
 * overwrites it, and the mask is a bit a block (index_candidates).
 *
 * A step of T rows takes n = ceil(T / irows) runs of R = ceil(T / n) rows. Rows are independent,
 * so every run is the unsplit op's rows bit for bit, provided each run is scored by the kernel the
 * whole step would have taken: kernels pick their form by the pass height (libr4d's index_score
 * runs WMMA above 48 rows, a different dot order from the decode form's), and a run of a split
 * step is over irows / 2 >= 128 rows, as tall as any form's threshold. A step of at most irows
 * rows is one run, the unsplit op. */
static constexpr int64_t kScorePlane = 256ll << 20;
static constexpr int64_t kScoreRunMin = 256;
static void index_runs(Model& m) {
    const auto& g = m.g;
    const auto& c = m.c;
    m.irows = std::min(g.max_tok, std::max(kScoreRunMin, kScorePlane / (4 * m.cmax)));
    m.iparts = (g.max_tok + m.irows - 1) / m.irows;
    m.kwords = 0;
    if (c.cand >= 0 && c.cand < c.n_layer && c.cand_block > 0 && c.ratio[(size_t)c.cand] > 0)
        m.kwords = keep_words(g.max_ctx / c.ratio[(size_t)c.cand] + 1, c.cand_block);
}

/* The split of a step's index scoring over the attention ranks, in one gather of at most 1024 rows a
 * rank: `runs` runs of `R` rows each, so that rank k's rows start at k * runs * R. Zero where the
 * step is taller than that, or so small that every rank scoring all of it costs less than the
 * gather. The work is rows times the index positions a row reaches, on every rank alike, so a
 * decode step over a long context is split too.
 *
 * Rows are independent, so a rank's rows are the unsplit step's bit for bit provided the same kernel
 * scores them (index_runs above): a step past the decode heights keeps its runs past them. */
static constexpr int64_t kSplitMinWork = 100000;
static constexpr int64_t kIndexDecodeRows = 48;   /* libr4d's kWmRows */
static void rank_split(const Model& m, int64_t rows, int64_t live, int64_t* runs, int64_t* R,
                       int64_t sel_avail = -1) {
    *runs = *R = 0;
    const int64_t avail = sel_avail >= 0 ? sel_avail : m.sel_rows;
    if (rows < 2 || rows > m.aw * 1024 || rows * live < kSplitMinWork) return;
    const int64_t k = (rows + m.aw * m.irows - 1) / (m.aw * m.irows);
    int64_t h = (rows + m.aw * k - 1) / (m.aw * k);
    if (rows > kIndexDecodeRows) h = std::max(h, std::min(m.irows, kIndexDecodeRows + 1));
    if (m.aw * k > m.iparts || k * h > 1024 || k * h * m.g.world > avail) return;
    *runs = k;
    *R = h;
}

/* Whether the Engram projection is row-sharded over several ranks (Model::e_cols); a test clears it
 * for the replicated projection. */
static bool engram_split = true;

/* IQR routed experts (a computed trellis or int8 codes, libr4d's IQR grouped GEMM) read the routed
 * arm's activations as rotated int8 at one scale a 128 of K (MoeQ::a8): the gated product's pair
 * (`eff`) and a rotated copy of the block input for gate_up (`hr`), as glm5next declares them. A bf16
 * or GGUF expert reads the bf16 planes and gets neither. Declared once, by the first layer whose
 * probe (MoeQ::probe, which maps the experts) finds IQR or int8 experts. */
/* Those pairs at `rows` tokens: the model's Geom says bf16 linears
 * (Geom::w_bf16), so these are declared through a copy that does not. */
static int moe_iqr_pairs(RadBuilder* b, Model& m, MoeQ::Wire& mw, const char* pfx, int64_t rows,
                         int64_t top_k) {
    Geom gq = m.g;
    gq.w_bf16 = false;
    char n[64];
    std::snprintf(n, sizeof n, "%sexpert_ff", pfx);
    DS_TRY(mw.eff.declare_qs(b, m.nm, gq, n, m.c.n_ff, rows * top_k, true, false, RAD_SCALE_GROUP));
    mw.eff.q8_fed = mw.eff.q8_rot = true;
    std::snprintf(n, sizeof n, "%snormalized_rot", pfx);
    DS_TRY(mw.hr.declare_qs(b, m.nm, gq, n, m.c.n_embd, rows, true, false, RAD_SCALE_GROUP));
    mw.hr.q8_fed = mw.hr.q8_rot = true;
    return RAD_OK;
}
/* An IQR trunk's shared expert: its down projection reads `shared_ff` as an int8 pair, which the
 * linear quantises from the bf16 plane itself (not fed). The model's Geom says bf16 linears, so the
 * pair is declared through a copy that does not. Any IQR dense linear declared so far (m.wsc, the
 * attention ahead of the FFN) says the trunk is IQR. */
static int shared_iqr_pair(RadBuilder* b, Model& m, MoeQ::Wire& mw, const char* pfx, int64_t rows) {
    if (m.wsc.empty() || m.g.n_ff <= 0) return RAD_OK;
    Geom gq = m.g;
    gq.w_bf16 = false;
    char n[64];
    /* The shared gate_up's input: the trunk's is the shared iqr_q8 pair (buffers()); the drafter's
     * normed activation has none until here. */
    if (!mw.h.q8 && mw.h.x) {
        std::snprintf(n, sizeof n, "%sffn_normed", pfx);
        DS_TRY(mw.h.declare_qs(b, m.nm, gq, n, m.c.n_embd, rows, true, false, RAD_SCALE_GROUP));
    }
    if (!mw.sff.q8 && mw.sff.x) {
        std::snprintf(n, sizeof n, "%sshared_ff", pfx);
        DS_TRY(mw.sff.declare_qs(b, m.nm, gq, n, m.g.n_ff, rows, true, false, RAD_SCALE_GROUP));
    }
    return RAD_OK;
}

static int buffers(RadBuilder* b, Model& m) {
    auto& g = m.g;
    auto& nm = m.nm;
    const auto& c = m.c;
    const int64_t T = g.max_tok, D = c.n_embd, W = m.work;
    const int64_t HN = c.hc * D, HD = g.n_head * c.head_dim;
    auto bf = [&](const char* n, std::initializer_list<int64_t> s) {
        return decl_b(b, nm.f("%s", n), RAD_BF16, s);
    };
    m.h0 = bf("streams", { T, HN });
    m.h1 = bf("streams_next", { T, HN });
    m.xcol = bf("collapsed", { T, D });
    m.xn = bf("normed", { T, D });
    m.pre_a = decl_b(b, nm.f("pre_attn"), RAD_F32, { T, c.hc });
    m.pre_f = decl_b(b, nm.f("pre_ffn"), RAD_F32, { T, c.hc });
    m.post = decl_b(b, nm.f("post"), RAD_F32, { T, c.hc });
    m.comb = decl_b(b, nm.f("comb"), RAD_F32, { T, c.hc * c.hc });
    m.qr = bf("q_lora", { T, c.q_lora });
    m.qrn = bf("q_lora_normed", { T, c.q_lora });
    m.q = bf("q", { T, HD });
    m.kv = bf("window_kv", { T, c.head_dim });
    m.kvn = bf("window_kv_normed", { T, c.head_dim });
    m.o = bf("attn_o", { T, HD });
    m.oa = bf("attn_o_lora", { T, m.gr * c.o_rank });
    m.attn_out = bf("attn_out", { T, D });
    m.kvs = decl_b(b, nm.f("comp_kv_score"), RAD_F32, { T, 2 * c.head_dim });
    m.stage = decl_b(b, nm.f("comp_stage"), RAD_F32, { 2 * W, 2 * c.head_dim });
    m.page = decl_b(b, nm.f("comp_page"), RAD_I32, { W });
    m.bpos = decl_b(b, nm.f("comp_bpos"), RAD_I32, { W });
    m.nc = decl_b(b, nm.f("comp_nc"), RAD_I32, { g.max_seqs });
    const int64_t LR = std::max(T, W);
    m.pooled = bf("comp_pooled", { LR, c.head_dim });
    m.lat = bf("comp_latent", { LR, c.head_dim });
    m.latn = bf("comp_latent_normed", { LR, c.head_dim });
    m.ik = bf("index_k", { LR, c.idim });
    m.ikn = bf("index_k_normed", { LR, c.idim });
    m.iq = bf("index_q", { T, c.ih * c.idim });
    m.iw = bf("index_w", { T, c.ih });
    m.score = decl_b(b, nm.f("index_score"), RAD_F32, { m.irows, m.cmax });
    if (m.kwords > 0) m.keep = decl_b(b, nm.f("index_keep"), RAD_I32, { T, m.kwords });
    /* A gather moves up to 2 MiB per rank. Its first aw shards hold the selected
     * indices in token order. Any further shards are padding from ranks without
     * attention. A second gather can overwrite that padding. */
    int64_t extra = 0;
    if (g.wire_exact && m.aw >= 2 && m.aw <= g.world && c.itopk == 512) {
        const int64_t part = std::min<int64_t>(1024, (T + m.aw - 1) / m.aw);
        m.sel_part = decl_b(b, nm.f("index_sel_part"), RAD_I32, { part, c.itopk });
        if (!m.sel_part) return RAD_E_INVAL;
        extra = (g.world - m.aw) * part;
    }
    m.sel_rows = T + extra;
    m.sel = decl_b(b, nm.f("index_sel"), RAD_I32, { m.sel_rows, c.itopk });
    /* Attention-zero ranks never read either table, including in DSpark. */
    if (!m.zero) {
        m.cs_a = decl_b(b, nm.f("rope_window"), RAD_F32, { g.max_ctx, c.rope }, RAD_BUF_PERSIST);
        m.cs_b = decl_b(b, nm.f("rope_compressed"), RAD_F32, { g.max_ctx, c.rope }, RAD_BUF_PERSIST);
    }
    if (!c.ple.empty()) {
        m.ctok = decl_b(b, nm.f("engram_tokens"), RAD_I32, { T });
        /* The gathered rows are host domain, as rad_block_ple.h's: a host gather (the table on the
         * disk or RAM tier) whose operands are all host-arena buffers joins on the last device op
         * that touched the host arena, where a device-domain operand drains the stream
         * (core/runtime/issue.cpp). A cast copies them onto the card for the GEMM, which reads
         * each row band once per column block. */
        m.emb = decl_b(b, nm.f("engram_rows"), RAD_BF16, { T, c.ple_heads * c.ple_dim },
                       RAD_BUF_TRANSIENT, RAD_DOMAIN_HOST);
        m.embd = bf("engram_rows_dev", { T, c.ple_heads * c.ple_dim });
        /* Each column is the same dot product on the same kernel (the GGML forms sum a column over K
         * alone, whatever the row count), and the gather moves bytes, so every value is the
         * replicated projection's. The gather interleaves the same count of whole 16-byte words
         * from each rank; rounded up, the blocks are in 16s, as a dense IQR GEMM takes rows.
         * Only a one-token step splits: there the GEMM is bound by the weight's bytes, and reading a
         * block of its rows saves more than gathering one row costs. A wider step reuses each weight
         * row across its rows while the gather grows with them (split at every step, an 8K-token
         * prefill over three ranks ran 2% slower), so it keeps the replicated weight, and each rank
         * holds its block of rows besides: 1 / world of the weight more. */
        const int64_t E = (c.hc + 1) * D, R = m.g.world;
        m.e_cols = m.e_n = 0;
        if (engram_split && R > 1) {
            const int64_t cols = E % R == 0 && (E / R * 2) % 16 == 0 ? E / R : ((E + R - 1) / R + 15) / 16 * 16;
            if (E - (R - 1) * cols > 0) {
                m.e_cols = cols;
                m.e_n = std::min(cols, E - m.g.rank * cols);
            }
        }
        m.ekv = bf("engram_kv", { T, m.e_cols ? R * m.e_cols : E });
        if (m.e_cols) m.ekv_part = bf("engram_kv_part", { 1, m.e_cols });
    }
    /* The routed FFN's wires (rad_block_moe_q.h), bf16 throughout. */
    /* bf16 linears: each ActQ carries only its activation (`x`); the plugin norms the FFN input
     * itself (MoeQ's external-input form) and the block leaves its delta in `act.x`. */
    m.act.x = bf("ffn_normed", { T, D });
    /* The shared expert's input pair is independent of the dense projections' pairs. */
    const int64_t QK = D;
    m.iqr_q8 = decl_b(b, nm.f("iqr_q8"), RAD_I8, { T, QK });
    m.iqr_s8 = decl_b(b, nm.f("iqr_s8"), RAD_F32, { T, scale_groups(QK) });
    /* The shared expert's input is the same normed activation; its own quantiser writes the pair. */
    m.act.q8 = m.iqr_q8;
    m.act.s8 = m.iqr_s8;
    auto& mw = m.mw;
    mw.x = m.xcol;
    mw.h = m.act;
    mw.logits = decl_b(b, nm.f("router_logits"), RAD_F32, { T, c.n_expert });
    mw.ids = decl_b(b, nm.f("expert_ids"), RAD_I32, { T, c.top_k });
    mw.ew = decl_b(b, nm.f("expert_weights"), RAD_F32, { T, c.top_k });
    mw.eoff = decl_b(b, nm.f("expert_offsets"), RAD_I32, { c.n_expert + 1 });
    if ((m.trim & kTrimRouteTable) && !m.dsp.on) {
        /* The model's routing table (rad_route_table): each layer's router writes its own row at
         * the model's expert count, so its report copies nothing. Not with the drafter, whose
         * stages report as layers past the trunk from a wire of their own. */
        mw.ecnt = decl_b(b, nm.f("expert_counts"), RAD_I32, { c.n_layer, c.n_expert },
                         RAD_BUF_PERSIST);
        DS_TRY(rad_route_table(b, mw.ecnt));
        mw.ecnt_pitch = c.n_expert;
    } else {
        /* Persistent, not transient: the routing counts are what the file stager reads at each routed
         * layer's first expert op (Ctx::route_counts_device), and a transient buffer moves with the
         * arena level and shares its bytes by liveness (no declared op reads it after the experts), so
         * the core refuses it and the stager reads every routed layer's file-tier experts whole on
         * every step -- on DeepSeek-V4.1 IQ3_XXS at tp 2 the whole 48.7 GiB a rank on disk per decode
         * step instead of the experts the step routes. One buffer every layer's router rewrites, read
         * at each layer's trigger in stream order, as glm5next shares its own. */
        mw.ecnt = decl_b(b, nm.f("expert_counts"), RAD_I32, { c.n_expert }, RAD_BUF_PERSIST);
    }
    mw.sorted = decl_b(b, nm.f("expert_sorted"), RAD_I32, { T * c.top_k });
    mw.egu = bf("expert_gate_up", { T * c.top_k, 2 * c.n_ff });
    mw.eff.x = bf("expert_ff", { T * c.top_k, c.n_ff });
    mw.edn = bf("expert_down", { T * c.top_k, D });
    /* the shared expert: this rank's width; none where its slice is empty (shared_slice) */
    if (g.n_ff > 0) {
        mw.sgu = bf("shared_gate_up", { T, 2 * g.n_ff });
        mw.sff.x = bf("shared_ff", { T, g.n_ff });
    }
    mw.sout = bf("shared_out", { T, D });
    mw.sgate = bf("shared_one", { T, 1 });
    m.final_hidden = decl_b(b, nm.f("final_hidden"), RAD_BF16, { T, D }, RAD_BUF_PERSIST);
    /* CED band staging: same-dtype cast copies move the trailing band to [0, ced_tail) before the
     * decoder pass and move its final hidden rows back to [R0, R0 + ced_tail). The band's
     * {0, ced_tail} cu_seqlens and window `used` are persist buffers written via async H2D copies
     * so arena liveness cannot alias transient activations over them. */
    if (m.ced && m.ced_cut > 0) {
        const auto cpop = [&](rad_buf h, int64_t n, const char* dt) {
            return op(b, "cast",
                      { RAD_RANGE("M", 1, T), RAD_INT("n", n), RAD_STR("from", dt), RAD_STR("to", dt) },
                      {}, { h }, { h });
        };
        m.ced_h_in = cpop(m.h0, HN, "bf16");
        m.ced_p_in = cpop(m.pre_f, c.hc, "f32");
        m.ced_h_out = cpop(m.final_hidden, D, "bf16");
        m.ced_cu = decl_b(b, nm.f("ced_cu"), RAD_I32, { 2 }, RAD_BUF_PERSIST);
        m.ced_used = decl_b(b, nm.f("ced_used"), RAD_I32, { g.max_seqs }, RAD_BUF_PERSIST);
        if (!m.ced_h_in || !m.ced_p_in || !m.ced_h_out || !m.ced_cu || !m.ced_used) return RAD_E_INVAL;
    }
    m.logit_input = bf("logit_input", { g.max_logit_rows, D });
    m.logits = decl_b(b, nm.f("logits"), RAD_F32, { g.max_logit_rows, g.n_vocab });
    return rad_declare_logits(b, m.logits);
}

/* The caches. The window holds the whole rotated latent per slot (K then V halves); a compressed or
 * index group holds one entry a block of `ratio` slots (entry_store fixes the block size); the
 * compressor's tail is a per-sequence ring of r + max_spec f32 rows. Declared identically on every
 * rank (an attention-zero rank zeroes them). */
static rad_kvgroup win_group(RadBuilder* b, Model& m) {
    RadKVGroupDecl d{};
    d.kind = RAD_KV_WINDOW;
    d.dtype = RAD_BF16;
    d.window = m.c.window + m.g.max_spec;
    d.n_head_kv = 1;
    d.head_dim = m.c.head_dim / 2;
    return rad_decl_kv_group(b, m.nm.f("kv_window"), &d);
}
static rad_kvgroup tail_group(RadBuilder* b, Model& m, int64_t r) {
    RadKVGroupDecl d{};
    d.kind = RAD_KV_LINEAR;
    d.dtype = RAD_F32;
    d.n_head_kv = 1;
    d.state_dim[0] = r + m.g.max_spec;
    d.state_dim[1] = 2 * m.c.head_dim;
    return rad_decl_kv_group(b, m.nm.f("kv_comp_tail_r%lld", (long long)r), &d);
}
/* An entry format `kvf` (rad_kv_fp8.h) for a group of n values one entry a block of r slots: kvf
 * when its bytes fill the r slots' K and V halves evenly, else 0 (bf16). */
static int kv_fmt(int kvf, int64_t n, int64_t r) {
    if (kvf <= 0 || r < 1) return 0;
    const int64_t e = rad_kvf_bytes(kvf, n);
    return e % (2 * r) == 0 ? kvf : 0;
}
static const char* kv_fmt_name(int kvf) {
    return kvf == RAD_KVF_E4M3_E4M3_16 ? "e4m3_e4m3_16" : (kvf == RAD_KVF_E4M3_UE8M0_32 ? "e4m3_ue8m0_32" : nullptr);
}
/* A compressed or index group: bf16 rows of n values, or (kvf) E4M3 rows of the entry's bytes. */
static rad_kvgroup full_group(RadBuilder* b, Model& m, const char* fmt, int64_t n, int64_t r, int kvf) {
    RadKVGroupDecl d{};
    d.kind = RAD_KV_FULL;
    d.dtype = kvf ? RAD_F8E4M3 : RAD_BF16;
    d.n_head_kv = 1;
    d.head_dim = (kvf ? rad_kvf_bytes(kvf, n) : n) / r / 2;
    return rad_decl_kv_group(b, m.nm.f(fmt, (long long)r), &d);
}

/* The routed FFN's checkpoint tensors at (absolute) layer `l`: a GGUF's stacks (ffn_gate_exps,
 * ffn_up_exps, ffn_down_exps, each [n_expert, ...]), or the release's experts one by one
 * (`<layer>.ffn.experts.<e>.w1/w3/w2`, gate/up/down as model.py's Expert names them). */
static void moe_names(Model& m, int l, MoeQ::Src* s) {
    auto& nm = m.nm;
    s->router = ckpt_name(nm.f("blk.%d.ffn_gate_inp.weight", l));
    s->router_bias = ckpt_name(nm.f("blk.%d.exp_probs_b.bias", l));
    s->router_bias_vl = !m.vl ? nullptr
        : m.release ? (l < m.c.n_layer ? nm.ckpt("layers.%d.ffn.gate.bias_vl", l)
                                       : nm.ckpt("mtp.%d.ffn.gate.bias_vl", l - (int)m.c.n_layer))
                    : ckpt_name(nm.f("blk.%d.exp_probs_b_vl.bias", l));
    s->shared_mlp_gate = ckpt_name(nm.f("blk.%d.ffn_gate_shexp.weight", l));
    s->shared_mlp_up = ckpt_name(nm.f("blk.%d.ffn_up_shexp.weight", l));
    s->shared_mlp_down = ckpt_name(nm.f("blk.%d.ffn_down_shexp.weight", l));
    if (m.release) {
        s->experts = l < m.c.n_layer ? nm.ckpt("layers.%d.ffn.experts", l)
                                     : nm.ckpt("mtp.%d.ffn.experts", l - (int)m.c.n_layer);
        s->expert_gate = "w1";
        s->expert_up = "w3";
        s->expert_down = "w2";
        return;
    }
    s->experts_gate = nm.f("blk.%d.ffn_gate_exps.weight", l);
    s->experts_up = nm.f("blk.%d.ffn_up_exps.weight", l);
    s->experts_down = nm.f("blk.%d.ffn_down_exps.weight", l);
}

/* ------------------------------------------------------------------ one layer */
// The router is replicated. Build the same label permutation on every rank,
// then hand just the local interval to the expert loader. Equal splits can
// deal each rate evenly. With uneven splits, preserve rank ownership.
static int expert_labels(RadBuilder* b, Names& nm, int l, Layer& L, MoeQ::Config& cfg,
                         int world, bool draft) {
    std::vector<int> rate;
    const int64_t n = cfg.n_expert_all;
    DS_TRY(MoeQ::rate_groups(b, nm, l, n, &rate));
    if (*std::max_element(rate.begin(), rate.end()) == 0) return RAD_OK;
    auto& ids = L.expert_order;
    ids.resize(n);
    for (int64_t i = 0; i < n; ++i) ids[i] = (int32_t)i;
    std::map<int, std::vector<int32_t>> groups;
    for (auto id : ids) groups[rate[id]].push_back(id);
    bool deal = !draft && n % world == 0;
    for (const auto& group : groups)
        if (group.second.size() % (2 * world)) deal = false;
    if (deal) {
        auto dst = ids.begin();
        for (int rank = 0; rank < world; ++rank)
            for (const auto& group : groups) {
                const auto len = group.second.size() / world;
                const auto first = group.second.begin() + rank * len;
                dst = std::copy_n(first, len, dst);
            }
    } else {
        for (int rank = 0; rank < world; ++rank) {
            int64_t len = 0, off = 0;
            if (!rad_expert_split(n, world, rank, 2, nullptr, &len, &off, nullptr))
                return RAD_E_INVAL;
            std::stable_sort(ids.begin() + off, ids.begin() + off + len,
                             [&](int32_t i, int32_t j) { return rate[i] < rate[j]; });
        }
    }
    cfg.expert_ids = ids.data() + cfg.expert_base;
    cfg.probed_expert = cfg.expert_ids[0];
    return RAD_OK;
}

// DeepSeek's residual stream is BF16. A quantised expert needs its
// own activation pair, even when all the surrounding linears use BF16.
static int declare_experts(RadBuilder* b, Model& m, Layer& L, int l, MoeQ::Src& src,
                           MoeQ::Wire& w, bool draft) {
    auto& cfg = src.cfg;
    auto& nm = m.nm;
    const auto& g = m.g;
    const char* opt = std::getenv("RADIANCE_DS41_EXPERT_RATES");
    // Inspect checkpoint metadata before choosing a producer. Trunk and draft
    // may have different encodings. Probe the same checkpoint ID on every rank.
    bool enabled = opt && !std::strcmp(opt, "1");
    if (!opt && !cfg.calib && (draft || !m.custom_split)) {
        RadEncoding enc{};
        if (weight_enc(b, nm.f("blk.%d.ffn_gate_up_exps.0.weight", l), &enc)) {
            const auto* codes = rad_enc_plane(&enc, "codes");
            enabled = rad_enc_is(&enc, "trellis") ||
                      (rad_enc_is(&enc, "affine") && codes &&
                       (codes->dtype == RAD_FP4E2M1 || codes->dtype == RAD_I8));
        }
        if (!draft && !m.trunk_order.empty()) enabled = true;
    }
    cfg.allow_mxfp4 = 1;
    if (enabled) {
        if (!draft && m.custom_split) return RAD_E_UNSUPPORTED;
        if (cfg.calib) return RAD_E_UNSUPPORTED;
        if (!draft && !m.trunk_order.empty()) {
            const auto first = m.trunk_order.begin() + l * cfg.n_expert_all;
            L.expert_order.assign(first, first + cfg.n_expert_all);
            cfg.expert_ids = L.expert_order.data() + cfg.expert_base;
            cfg.probed_expert = cfg.expert_ids[0];
        } else {
            DS_TRY(expert_labels(b, nm, l, L, cfg, g.world, draft));
        }
    }
    DS_TRY(MoeQ::probe(b, nm, l, src, &cfg));
    if (enabled) {
        Geom gx = g;
        gx.w_bf16 = false;
        const char* tag = draft ? "dspark_moe" : "moe";
        const int64_t rows = cfg.rows;
        const bool i8 = cfg.expert_iqr || cfg.expert_i8;
        if (i8 || cfg.expert_mx) {
            ActQ& input = i8 ? w.hr : w.h;
            if (cfg.expert_mx) {
                input.group = w.eff.group = RAD_MX_GROUP;
                input.ue8m0 = w.eff.ue8m0 = true;
            }
            cfg.quantize_expert_input = 1;
            if (!(i8 ? input.q8 : input.q)) {
                DS_TRY(input.declare_qs(b, nm, gx, nm.f("%s_input", tag), g.n_embd,
                                        rows, i8, !i8));
                DS_TRY(w.eff.declare_qs(b, nm, gx, nm.f("%s_ff", tag), cfg.n_ff_exp,
                                        rows * cfg.top_k, i8, !i8));
            }
            input.q8_fed = input.q8_rot = w.eff.q8_fed = w.eff.q8_rot = i8;
        }
        if (g.n_ff > 0) {
            DS_TRY(L.moe.sh_gate_up.probe(b, nm, g, nm.f("blk.%d.ffn_gate_up_shexp", l),
                                          {src.shared_mlp_gate, src.shared_mlp_up}));
            DS_TRY(L.moe.sh_down.probe(b, nm, g, nm.f("blk.%d.ffn_down_shexp", l),
                                       {src.shared_mlp_down}));
            auto shared = [&](ActQ& input, int64_t width, const char* part, const LinearQ& linear) {
                if (!linear.probed_i8) return int(RAD_OK);
                const auto block = linear.probed_g8;
                if (!block || width % block) return int(RAD_E_DTYPE);
                if (input.q8) return int(input.g8 == block ? RAD_OK : RAD_E_DTYPE);
                return input.declare_qs(b, nm, gx, nm.f("%s_%s", tag, part), width,
                                        rows, true, false, block);
            };
            DS_TRY(shared(w.h, g.n_embd, "shared_in", L.moe.sh_gate_up));
            DS_TRY(shared(w.sff, g.n_ff, "shared_ff", L.moe.sh_down));
        }
        DS_TRY(shared_iqr_pair(b, m, w, draft ? "dspark_" : "", rows));
    } else {
        DS_TRY(shared_iqr_pair(b, m, w, draft ? "dspark_" : "", cfg.rows));
        if (draft && cfg.expert_mx && !m.dsp.ffn_q) {
            auto& d = m.dsp;
            const int64_t Q = d.Q, D = m.c.n_embd;
            d.act.group = RAD_MX_GROUP;
            d.act.ue8m0 = true;
            d.act.q = decl_b(b, nm.f("dspark_ffn.q"), RAD_F8E4M3, { Q, D }, RAD_BUF_TRANSIENT);
            d.act.s = decl_b(b, nm.f("dspark_ffn.s"), RAD_F32,
                             { Q, (D + RAD_MX_GROUP - 1) / RAD_MX_GROUP }, RAD_BUF_TRANSIENT);
            if (!d.act.q || !d.act.s) return RAD_E_INVAL;
            w.h.group = d.act.group;
            w.h.ue8m0 = true;
            w.h.q = d.act.q;
            w.h.s = d.act.s;
            w.eff.group = RAD_MX_GROUP;
            w.eff.ue8m0 = true;
            w.eff.q = decl_b(b, nm.f("dspark_expert_ff.q"), RAD_F8E4M3, { Q * d.top_k, m.c.n_ff },
                             RAD_BUF_TRANSIENT);
            w.eff.s = decl_b(b, nm.f("dspark_expert_ff.s"), RAD_F32,
                             { Q * d.top_k, (m.c.n_ff + RAD_MX_GROUP - 1) / RAD_MX_GROUP },
                             RAD_BUF_TRANSIENT);
            if (!w.eff.q || !w.eff.s) return RAD_E_INVAL;
            d.ffn_q = op(b, "quant_act_fp8",
                         { RAD_RANGE("M", 1, Q), RAD_INT("n", D), RAD_INT("group", RAD_MX_GROUP),
                           RAD_STR("dtype", g.dtype), RAD_INT("ue8m0", 1) },
                         {}, { d.act.x }, { d.act.q, d.act.s });
            if (!d.ffn_q) return RAD_E_UNSUPPORTED;
        }
        if ((cfg.expert_iqr || cfg.expert_i8) && !w.eff.q8)
            DS_TRY(moe_iqr_pairs(b, m, w, draft ? "dspark_" : "", cfg.rows, cfg.top_k));
    }
    DS_TRY(L.moe.declare(b, nm, g, l, w, src, false, false));
    if (!L.expert_order.empty()) {
        const auto& r = L.moe.glm_router;
        for (rad_weight weight : {r.projection, r.correction, r.correction_vl_w})
            if (weight)
                DS_TRY(rad_weight_row_order(b, weight, L.expert_order.data(), cfg.n_expert_all));
    }
    return RAD_OK;
}

static int layer(RadBuilder* b, Model& m, Layer& L, int l) {
    auto& g = m.g;
    auto& nm = m.nm;
    const auto& c = m.c;
    const int64_t T = g.max_tok, D = c.n_embd, HD = g.n_head * c.head_dim, W = m.work;
    const int64_t hd = c.head_dim, mix = c.hc * (c.hc + 2);
    const auto grp = grp_layer(l);
    L.l = l;
    L.r = c.ratio[(size_t)l];
    L.src = c.is_src(l);
    L.idx = c.is_idx(l);
    auto w = [&](const char* fmt, uint32_t dt, std::initializer_list<int64_t> shape) {
        return wt(b, nm.f(fmt, l), dt, shape, grp);
    };

    /* ---- Engram, on the streams in front of the block */
    const int pi = c.ple_index(l);
    if (pi >= 0) {
        const int64_t H = c.ple_heads;
        /* The hash constants: GGUF metadata arrays (llama.cpp's converter computes them), or the
         * release's, which the core derives from its config.json and tokenizer as
         * inference/engram.py does at load (core/format/engram.h). One layout either way. */
        const char* tab = m.release ? "engram." : "deepseek41.ple.";
        /* The GGUF carries these three as flattened arrays (one row a bucket a layer); the
         * release lays one layer's values in the row at its own index, so the piece is one row
         * (the declared weight's own shape), not the ngram/heads of rows the GGUF packs. */
        const int mult0 = m.release ? (int)pi : (int)(pi * c.ngram);
        const int64_t multn = m.release ? 1 : c.ngram;
        const int head0 = m.release ? (int)pi : (int)(pi * H);
        const int64_t headn = m.release ? 1 : H;
        DS_TRY(map_rows(b, nm.f("blk.%d.engram_mult", l),
                        { { nm.ckpt("%slayer_multipliers", tab), mult0, multn } }));
        DS_TRY(map_rows(b, nm.f("blk.%d.engram_vsz", l),
                        { { nm.ckpt("%shead_vocab_sizes", tab), head0, headn } }));
        DS_TRY(map_rows(b, nm.f("blk.%d.engram_off", l),
                        { { nm.ckpt("%shead_offsets", tab), head0, headn } }));
        L.e_mult = decl_w(b, nm.f("blk.%d.engram_mult", l), RAD_I64, { c.ngram },
                          RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp);
        L.e_vsz = decl_w(b, nm.f("blk.%d.engram_vsz", l), RAD_I64, { H }, RAD_ACCESS_PER_TOKEN,
                         RAD_SHARD_NONE, grp);
        L.e_off = decl_w(b, nm.f("blk.%d.engram_off", l), RAD_I64, { H }, RAD_ACCESS_PER_TOKEN,
                         RAD_SHARD_NONE, grp);
        L.e_kv = lw(b, m, nm.f("blk.%d.engram_kv.weight", l), (c.hc + 1) * D, H * c.ple_dim, grp);
        if (m.e_cols) {
            /* The same weight again, as this rank's block of rows (Model::e_cols). */
            const int64_t lo = m.g.rank * m.e_cols;
            L.e_kv_rows = lw(b, m, nm.f("blk.%d.engram_kv_rows.weight", l), m.e_n, H * c.ple_dim, grp,
                             RAD_SHARD_ROW, lo, lo + m.e_n, false, RAD_ACCESS_PER_TOKEN,
                             nm.f("blk.%d.engram_kv.weight", l));
            if (!L.e_kv_rows) return RAD_E_INVAL;
        }
        if (m.release) {
            /* The release ships the gate as two factors, k_weight and q_weight, that the model only
             * multiplies (model.py Engram): one gain, as llama.cpp's converter folds it. */
            const char* gn = nm.f("blk.%d.engram_gate.weight", l);
            DS_TRY(map_mul(b, gn, nm.ckpt("layers.%d.engram.q_weight", l),
                           nm.ckpt("layers.%d.engram.k_weight", l)));
            L.e_gate = decl_w(b, gn, RAD_F32, { c.hc * D }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp);
        } else {
            L.e_gate = w("blk.%d.engram_gate.weight", RAD_F32, { c.hc * D });
        }
        if (!m.tok) {
            RadKVGroupDecl d{};
            d.kind = RAD_KV_CONV;
            d.dtype = RAD_I32;
            d.conv_width = c.ngram;
            d.n_head_kv = 1;
            d.head_dim = 1;
            m.tok = rad_decl_kv_group(b, nm.f("kv_engram_tokens"), &d);
            if (!m.tok) return RAD_E_INVAL;
        }
        DS_TRY(rad_bind_layer_kv(b, l, m.tok));
        /* Host domain, like the rows (see m.emb), and persistent rather than liveness-shared:
         * liveness runs over the declared op order, and step() writes these ids before the first
         * block, far ahead of this layer's gather. */
        L.ids = decl_b(b, nm.f("blk.%d.engram_ids", l), RAD_I32, { T, H }, RAD_BUF_PERSIST,
                       RAD_DOMAIN_HOST);
        L.e_ids = op(b, "ngram_ids",
                     { RAD_RANGE("M", 1, T), RAD_INT("heads", H), RAD_INT("ngram", c.ngram),
                       RAD_INT("eos", c.pad) },
                     { L.e_mult, L.e_vsz, L.e_off }, { m.ctok }, { L.ids });
        if (m.ple_group > 0 && m.ple_tab)
            L.e_emb = op(b, "embed_lookup_planes",
                         { RAD_RANGE("M", 1, T * H), RAD_INT("n_embd", c.ple_dim),
                           RAD_INT("n_vocab", c.ple_rows), RAD_INT("group", m.ple_group),
                           RAD_STR("dtype", "bf16") },
                         { m.ple_codes, m.ple_scale, m.ple_tab }, { L.ids }, { m.emb });
        else if (m.ple_group > 0)
            L.e_emb = op(b, "embed_lookup_planes",
                         { RAD_RANGE("M", 1, T * H), RAD_INT("n_embd", c.ple_dim),
                           RAD_INT("n_vocab", c.ple_rows), RAD_INT("group", m.ple_group),
                           RAD_STR("dtype", "bf16") },
                         { m.ple_codes, m.ple_scale }, { L.ids }, { m.emb });
        else
            L.e_emb = op(b, "embed_lookup",
                         { RAD_RANGE("M", 1, T * H), RAD_INT("n_embd", c.ple_dim),
                           RAD_INT("n_vocab", c.ple_rows), RAD_STR("dtype", "bf16") },
                         { m.ple_table }, { L.ids }, { m.emb });
        L.e_copy = op(b, "cast",
                      { RAD_RANGE("M", 1, T), RAD_INT("n", H * c.ple_dim), RAD_STR("from", "bf16"),
                        RAD_STR("to", "bf16") },
                      {}, { m.emb }, { m.embd });
        L.e_gemm = linear(b, m, T, L.e_kv, (c.hc + 1) * D, H * c.ple_dim, m.embd, m.ekv);
        if (m.e_cols) {
            L.e_gemm1 = linear(b, m, 1, L.e_kv_rows, m.e_n, H * c.ple_dim, m.embd, m.ekv_part);
            L.e_gath = op(b, "all_gather",
                          { RAD_INT("world_size", m.g.world), RAD_RANGE("numel", m.e_cols, m.e_cols),
                            RAD_STR("dtype", "bf16"), RAD_INT("row", m.e_cols) },
                          {}, { m.ekv_part }, { m.ekv });
            if (!L.e_gemm1 || !L.e_gath) return RAD_E_INVAL;
        }
        L.e_gate_op = op(b, "stream_gate_add",
                         { RAD_RANGE("M", 1, T), RAD_INT("n", D), RAD_INT("hc", c.hc),
                           RAD_F64("eps", c.eps), RAD_F64("gate_eps", 1e-6),
                           RAD_STR("dtype", "bf16") },
                         { L.e_gate }, { m.h0, m.ekv }, { m.h1 });
        /* The block reads the streams from h0: the gated streams go back there. */
        L.e_back = op(b, "cast",
                      { RAD_RANGE("M", 1, T), RAD_INT("n", c.hc * D), RAD_STR("from", "bf16"),
                        RAD_STR("to", "bf16") },
                      {}, { m.h1 }, { m.h0 });
    }

    /* ---- a DSpark target: the attention input's hc mean (model.py main_hiddens), after the Engram */
    if (m.dsp.on && !m.zero)   /* the context pass is an attention rank's */
        for (size_t j = 0; j < m.dsp.taps.size(); ++j)
            if (m.dsp.taps[j] == l) {
                L.tap_col = (int)j;
                L.tap = op(b, "mhc_contract",
                           { RAD_RANGE("M", 1, T), RAD_INT("n", D), RAD_INT("hc", c.hc), RAD_STR("dtype", "bf16") },
                           {}, { m.h0 }, { m.dsp.src });
                if (!L.tap) return RAD_E_INVAL;
            }

    /* ---- the attention connection */
    L.hc_a_fn = w("blk.%d.hc_attn_fn.weight", RAD_F32, { mix, c.hc * D });
    L.hc_a_scale = w("blk.%d.hc_attn_scale.weight", RAD_F32, { 3 });
    L.hc_a_base = w("blk.%d.hc_attn_base.weight", RAD_F32, { mix });
    const std::vector<RadParam> mixp = { RAD_RANGE("M", 1, T), RAD_INT("n", D), RAD_INT("hc", c.hc),
                                         RAD_INT("iterations", c.hc_iters), RAD_F64("eps", c.eps),
                                         RAD_F64("hc_eps", c.hc_eps), RAD_STR("dtype", "bf16") };
    const std::vector<RadParam> hcp = { RAD_RANGE("M", 1, T), RAD_INT("n", D), RAD_INT("hc", c.hc),
                                        RAD_STR("dtype", "bf16") };
    L.mix_a = op(b, "mhc_mix", mixp, { L.hc_a_fn, L.hc_a_scale, L.hc_a_base }, { m.h0 },
                 { m.pre_a, m.post, m.comb });
    if (!m.zero) {
        L.attn_norm = w("blk.%d.attn_norm.weight", RAD_F32, { D });
        /* The previous layer's post_f writes h0 straight into this collapse unless an Engram
         * block (above) rewrites h0 between them. */
        if (l > 0 && !L.e_ids)
            L.pcn_a = post_collapse_norm(b, m, T, L.attn_norm, m.act.x, m.h1, m.h0, m.pre_f,
                                         m.xcol, m.xn);
        if (l > 0 && !L.e_ids && ar_pcn_world(m))
            L.ar_pcn_a = ar_post_collapse_norm(b, m, T, 0, L.attn_norm, m.act.x, m.h1, m.post,
                                               m.comb, m.h0, m.pre_f, m.xcol, m.xn);
        /* At the CED cut layer, the decoder pass re-enters from staged tail rows and needs an
         * unfused collapse+norm to rebuild xn even when the encoder pass uses pcn_a. */
        if (!L.pcn_a || (m.ced && l == m.ced_cut))
            L.cn_a = collapse_norm(b, m, T, L.attn_norm, m.h0, m.pre_f, m.xcol, m.xn);
        /* pcn_a collapses the streams before the previous layer's fold projects them; a steered
         * step collapses them again after it. */
        if (L.pcn_a && m.cv_on && HcProject::layer_active(m.cvec, l - 1) &&
            !(L.cv_cn = collapse_norm(b, m, T, L.attn_norm, m.h0, m.pre_f, m.xcol, m.xn))) {
            fprintf(stderr, "radiance: deepseek41: no mhc_collapse_rmsnorm beside the fused "
                            "post -- this rank cannot serve the control vector\n");
            return RAD_E_UNSUPPORTED;
        }
    } else if (l > 0 && !L.e_ids && ar_pcn_world(m)) {
        /* The fused form is a collective: every rank launches that kernel or none does. Every
         * attention-zero rank declares it too, with the attention norm's gain it otherwise
         * never loads; nothing on this rank reads the xn it writes, and its collapse stands in
         * for col_a on the steps that take it (col_a stays for the wider ones). */
        L.attn_norm = w("blk.%d.attn_norm.weight", RAD_F32, { D });
        L.ar_pcn_a = ar_post_collapse_norm(b, m, T, 0, L.attn_norm, m.act.x, m.h1, m.post, m.comb,
                                           m.h0, m.pre_f, m.xcol, m.xn);
    }
    if (!L.cn_a && (!L.pcn_a || (m.ced && l == m.ced_cut)))
        L.col_a = op(b, "mhc_collapse", hcp, {}, { m.h0, m.pre_f }, { m.xcol });
    /* The candidate-producing layer joins the split only where every later layer splits the
     * same rows: a rank then reads just the mask rows it wrote (rank_split). */
    const bool distribute = m.sel_part && L.idx;
    const auto join_index = [&]() {
        /* The gather copies opaque 32-bit words using the f32 transport. */
        L.i_join = op(b, "all_gather",
                      { RAD_INT("world_size", g.world), RAD_RANGE("numel", 512, 1024 * 512),
                        RAD_STR("dtype", "f32") }, {}, { m.sel_part }, { m.sel });
        return L.i_join != 0;
    };
    if (m.zero) {
        if (distribute) {
            L.i_pad = op(b, "fill", { RAD_RANGE("M", 1, 1024), RAD_INT("n", c.itopk),
                                      RAD_STR("dtype", "i32"), RAD_F64("value", 0.0) },
                         {}, {}, { m.sel_part });
            if (!L.i_pad || !join_index()) return RAD_E_INVAL;
        }
        /* Attention-zero (Geom::attn_world): no heads on this rank. Its caches are declared and
         * bound as on an attention rank, the weightless stores that fix their block sizes declared
         * but never issued, then zeroed (rad_kv_group_zero); the block's output is a fill of zeros
         * the all-reduce adds. */
        if (!m.win && !(m.win = win_group(b, m))) return RAD_E_INVAL;
        L.kv_st = op(b, "kv_store",
                     { RAD_RANGE("M", 1, T), RAD_INT("head_dim", hd / 2), RAD_INT("n_head_kv", 1),
                       RAD_INT("block_size", 16), RAD_STR("kv_dtype", "bf16") },
                     {}, { m.kvn }, {});
        if (!m.win_bs && (m.win_bs = rad_kv_block_size(b, m.win)) < 1) return RAD_E_INVAL;
        DS_TRY(rad_bind_layer_kv(b, l, m.win));
        DS_TRY(rad_kv_group_zero(b, m.win));
        const int64_t r = L.r;
        if (L.src) {
            const int64_t rows = r > 1 ? W : T;
            PinRows pin(r > 1);
            if (r > 1) {
                if (!m.tail.count(r) && !(m.tail[r] = tail_group(b, m, r))) return RAD_E_INVAL;
                /* Per-sequence state is kept on every rank (only paged groups zero): this rank's
                 * copy of the ring is small and never written. */
                DS_TRY(rad_bind_layer_kv(b, l, m.tail[r]));
            }
            const int ikf = kv_fmt(m.idx_kvf, c.idim, r), lkf = kv_fmt(m.lat_kvf, hd, r);
            if (!m.index.count(r) && !(m.index[r] = full_group(b, m, "kv_index_r%lld", c.idim, r, ikf))) return RAD_E_INVAL;
            L.k_st = entry_store(b, rows, c.idim, r, m.ikn, m.page, kv_fmt_name(ikf));
            if (rad_kv_block_size(b, m.index[r]) != r) return RAD_E_INVAL;
            DS_TRY(rad_bind_layer_kv(b, l, m.index[r]));
            DS_TRY(rad_kv_group_zero(b, m.index[r]));
            if (!m.comp.count(r) && !(m.comp[r] = full_group(b, m, "kv_compressed_r%lld", hd, r, lkf))) return RAD_E_INVAL;
            L.l_st = entry_store(b, rows, hd, r, m.lat, m.page, kv_fmt_name(lkf));
            if (rad_kv_block_size(b, m.comp[r]) != r) return RAD_E_INVAL;
            DS_TRY(rad_bind_layer_kv(b, l, m.comp[r]));
            DS_TRY(rad_kv_group_zero(b, m.comp[r]));
        }
        L.attn_fill = op(b, "fill", { RAD_RANGE("M", 1, T), RAD_INT("n", D), RAD_STR("dtype", "bf16"),
                                      RAD_F64("value", 0.0) },
                         {}, {}, { m.attn_out });
    } else {
        if (!L.cn_a && (!L.pcn_a || (m.ced && l == m.ced_cut)))
            L.norm_a = rmsnorm(b, m, T, L.attn_norm, D, m.xcol, m.xn);

        /* ---- attention: the query, the window key */
        L.wq_a = lw(b, m, nm.f("blk.%d.attn_q_a.weight", l), c.q_lora, D, grp);
        L.q_norm = w("blk.%d.attn_q_a_norm.weight", RAD_F32, { c.q_lora });
        L.wq_b = lw(b, m, nm.f("blk.%d.attn_q_b.weight", l), HD, c.q_lora, grp, RAD_SHARD_ROW,
                    m.ar * HD, (m.ar + 1) * HD);
        L.q_a = linear(b, m, T, L.wq_a, c.q_lora, D, m.xn, m.qr);
        L.q_an = rmsnorm(b, m, T, L.q_norm, c.q_lora, m.qr, m.qrn);
        L.q_b = linear(b, m, T, L.wq_b, HD, c.q_lora, m.qrn, m.q);
        L.qb_f = query_norm_pair(b, m, L, T, m.qr, m.qrn);
        const rad_buf cs = L.r > 0 ? m.cs_b : m.cs_a;
        L.q_rope = rope_rows(b, m, T, g.n_head, hd, 0, m.q, cs);
        L.wkv = lw(b, m, nm.f("blk.%d.attn_kv.weight", l), hd, D, grp);
        L.kv_norm = w("blk.%d.attn_kv_a_norm.weight", RAD_F32, { hd });
        L.kv_g = linear(b, m, T, L.wkv, hd, D, m.xn, m.kv);
        L.kv_f = norm_rope_rt(b, m, T, L.kv_norm, hd, 32, "fp8_e4m3", "ue8m0", m.kv, m.kvn, cs);
        if (!L.kv_f) {
            L.kv_n = rmsnorm(b, m, T, L.kv_norm, hd, m.kv, m.kvn);
            L.kv_rope = rope_rows(b, m, T, 1, hd, 0, m.kvn, cs);
            L.kv_q = roundtrip(b, T, hd, 32, "fp8_e4m3", "ue8m0", m.kvn);
        }
        if (!m.win && !(m.win = win_group(b, m))) return RAD_E_INVAL;
        L.kv_st = op(b, "kv_store",
                     { RAD_RANGE("M", 1, T), RAD_INT("head_dim", hd / 2), RAD_INT("n_head_kv", 1),
                       RAD_INT("block_size", 16), RAD_STR("kv_dtype", "bf16") },
                     {}, { m.kvn }, {});
        if (!m.win_bs) {
            m.win_bs = rad_kv_block_size(b, m.win);
            if (m.win_bs < 1) return RAD_E_INVAL;
        }
        DS_TRY(rad_bind_layer_kv(b, l, m.win));

        /* ---- the compressor and the index keys, at a kv source */
        const int64_t r = L.r;
        if (L.src) {
            const int64_t rows = r > 1 ? W : T;
            PinRows pin(r > 1);
            L.comp_norm = w("blk.%d.attn_compressor_norm.weight", RAD_F32, { hd });
            if (r > 1) {
                const char* cn = nm.f("blk.%d.attn_compressor_kvg.weight", l);
                DS_TRY(map_concat(b, cn, { ckpt_name(nm.f("blk.%d.attn_compressor_kv.weight", l)),
                                           ckpt_name(nm.f("blk.%d.attn_compressor_gate.weight", l)) }));
                /* Held as the container's bf16, not a widened f32 copy: the kernel widens each
                 * value where it loaded an f32 before and runs the same sums at the same tile, so
                 * the scores do not change, and the weight is half the bytes to read. */
                L.comp_w = decl_w(b, cn, RAD_BF16, { 2 * hd, D }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                                  grp);
                L.c_gemm = op(b, "gemm_nt_f32",
                              { RAD_RANGE("M", 1, T), RAD_INT("N", 2 * hd), RAD_INT("K", D),
                                RAD_STR("dtype", "bf16"), RAD_STR("w_dtype", "bf16") },
                              { L.comp_w }, { m.xn }, { m.kvs });
                if (!m.tail.count(r) && !(m.tail[r] = tail_group(b, m, r))) return RAD_E_INVAL;
                DS_TRY(rad_bind_layer_kv(b, l, m.tail[r]));
                L.c_work = op(b, "qsa_work",
                              { RAD_RANGE("M", 1, T), RAD_INT("n", 2 * hd), RAD_INT("ratio", r),
                                RAD_INT("ring", r + g.max_spec), RAD_INT("seqs", g.max_seqs),
                                RAD_INT("work", W), RAD_STR("dtype", "f32") },
                              {}, { m.kvs }, { m.stage, m.page, m.bpos, m.nc });
                L.c_pool = op(b, "softmax_pool",
                              { RAD_RANGE("M", m_lo(W), W), RAD_INT("n", hd), RAD_INT("ratio", r),
                                RAD_STR("dtype", "bf16") },
                              {}, { m.stage, m.page }, { m.pooled });
                L.c_norm = rmsnorm(b, m, W, L.comp_norm, hd, m.pooled, m.lat);
            } else {
                L.comp_w = lw(b, m, nm.f("blk.%d.attn_compressor_kv.weight", l), hd, D, grp);
                L.c_gemm = linear(b, m, T, L.comp_w, hd, D, m.xn, m.pooled);
                L.c_norm = rmsnorm(b, m, T, L.comp_norm, hd, m.pooled, m.lat);
            }
            /* The compressed rows' angles, at each entry's first-token position. */
            L.c_tab = op(b, "rope_table",
                         { RAD_RANGE("M", m_lo(rows), rows), RAD_INT("rot", c.rope), RAD_F64("theta", c.comp_theta),
                           RAD_F64("scale", 1.0), RAD_STR("dtype", "f32"),
                           RAD_F64("yarn_factor", c.yarn_factor > 1.0 ? c.yarn_factor : 0.0),
                           RAD_F64("yarn_low", c.yarn_low), RAD_F64("yarn_high", c.yarn_high),
                           RAD_F64("yarn_magnitude", 1.0) },
                         {}, { m.bpos }, { m.cs_b });
            /* Index keys from the unrotated latent, then the latent itself rotated and quantised. */
            L.ik_w = lw(b, m, nm.f("blk.%d.indexer.attn_k.weight", l), c.idim, hd, grp);
            L.ik_norm = w("blk.%d.indexer.k_norm.weight", RAD_F32, { c.idim });
            t_pin_rows = false;
            L.k_gemm = linear(b, m, rows, L.ik_w, c.idim, hd, m.lat, m.ik);
            t_pin_rows = r > 1;
            L.k_f = norm_rope_rt(b, m, rows, L.ik_norm, c.idim, 32, "fp4_e2m1", "ue8m0", m.ik, m.ikn,
                                 m.cs_b, m.bpos);
            if (!L.k_f) {
                L.k_norm = rmsnorm(b, m, rows, L.ik_norm, c.idim, m.ik, m.ikn);
                L.k_rope = rope_rows(b, m, rows, 1, c.idim, 0, m.ikn, m.cs_b, m.bpos);
                L.k_q = roundtrip(b, rows, c.idim, 32, "fp4_e2m1", "ue8m0", m.ikn);
            }
            const int ikf = kv_fmt(m.idx_kvf, c.idim, r), lkf = kv_fmt(m.lat_kvf, hd, r);
            if (!m.index.count(r) && !(m.index[r] = full_group(b, m, "kv_index_r%lld", c.idim, r, ikf))) return RAD_E_INVAL;
            L.k_st = entry_store(b, rows, c.idim, r, m.ikn, m.page, kv_fmt_name(ikf));
            if (rad_kv_block_size(b, m.index[r]) != r) return RAD_E_INVAL;
            DS_TRY(rad_bind_layer_kv(b, l, m.index[r]));
            L.l_f = rope_rt(b, m, rows, 1, hd, 0, 16, "fp4_e2m1", "e4m3", m.lat, m.cs_b, m.bpos);
            if (!L.l_f) {
                L.l_rope = rope_rows(b, m, rows, 1, hd, 0, m.lat, m.cs_b, m.bpos);
                L.l_q = roundtrip(b, rows, hd, 16, "fp4_e2m1", "e4m3", m.lat);
            }
            if (!m.comp.count(r) && !(m.comp[r] = full_group(b, m, "kv_compressed_r%lld", hd, r, lkf))) return RAD_E_INVAL;
            L.l_st = entry_store(b, rows, hd, r, m.lat, m.page, kv_fmt_name(lkf));
            if (rad_kv_block_size(b, m.comp[r]) != r) return RAD_E_INVAL;
            DS_TRY(rad_bind_layer_kv(b, l, m.comp[r]));
            if (r > 1)
                L.c_tail = op(b, "qsa_tail_store",
                              { RAD_RANGE("M", 1, T), RAD_INT("n", 2 * hd), RAD_INT("ratio", r),
                                RAD_INT("ring", r + g.max_spec), RAD_INT("seqs", g.max_seqs),
                                RAD_STR("dtype", "f32") },
                              {}, { m.kvs }, {});
        }

        /* ---- the indexer, at an index source */
        if (L.idx && r > 0) {
            L.iq_w = lw(b, m, nm.f("blk.%d.indexer.attn_q_b.weight", l), c.ih * c.idim, c.q_lora, grp);
            L.iproj = lw(b, m, nm.f("blk.%d.indexer.proj.weight", l), c.ih, D, grp);
            L.i_q = linear(b, m, T, L.iq_w, c.ih * c.idim, c.q_lora, m.qrn, m.iq);
            L.i_f = rope_rt(b, m, T, c.ih, c.idim, 0, 32, "fp4_e2m1", "ue8m0", m.iq, m.cs_b);
            if (!L.i_f) {
                L.i_rope = rope_rows(b, m, T, c.ih, c.idim, 0, m.iq, m.cs_b);
                L.i_qq = roundtrip(b, T, c.ih * c.idim, 32, "fp4_e2m1", "ue8m0", m.iq);
            }
            L.i_w = linear(b, m, T, L.iproj, c.ih, D, m.xn, m.iw);
            const int64_t width = g.max_ctx / r + 1, IR = m.irows;
            /* One index_score a run of rows (index_runs()): run p scores step rows [p R, p R + R)
             * into the score plane's first R rows. */
            const char* ikf = kv_fmt_name(kv_fmt(m.idx_kvf, c.idim, r));
            for (int64_t p = 0; p < m.iparts; ++p) {
                std::vector<RadParam> ps = { RAD_RANGE("M", 1, IR), RAD_INT("heads", c.ih), RAD_INT("dim", c.idim),
                                             RAD_INT("ratio", r), RAD_INT("width", width),
                                             RAD_F64("wscale", 1.0 / std::sqrt((double)c.idim * (double)c.ih)),
                                             RAD_STR("dtype", "bf16"), RAD_INT("row_part", p) };
                if (ikf) ps.push_back(RAD_STR("key_format", ikf));
                /* Under a candidate layer only the kept blocks are scored: index_topk takes no
                 * other position, and they are at most cand_blocks however long the context. */
                const bool kept = m.keep && c.cand >= 0 && c.cand < l;
                if (kept) ps.push_back(RAD_INT("block", c.cand_block));
                const rad_op h = op(b, "index_score", ps, {},
                                    kept ? std::initializer_list<rad_buf>{ m.iq, m.iw, m.keep }
                                         : std::initializer_list<rad_buf>{ m.iq, m.iw }, { m.score });
                if (!h) return RAD_E_INVAL;
                L.i_runs.push_back(h);
            }
            L.i_score = L.i_runs[0];
            if (l == c.cand) {
                if (!m.keep) return RAD_E_INVAL;
                L.i_cand = op(b, "index_candidates",
                              { RAD_RANGE("M", 1, IR), RAD_INT("width", width),
                                RAD_INT("block", c.cand_block), RAD_INT("topk_blocks", c.cand_blocks),
                                RAD_INT("ratio", r) },
                              {}, { m.score }, { m.keep });
                if (!L.i_cand) return RAD_E_INVAL;
            }
            const bool uses = c.cand >= 0 && c.cand < l;
            if (uses && (!m.keep || c.ratio[(size_t)c.cand] != r)) {
                fprintf(stderr, "radiance: deepseek41: layer %d reads the candidate layer's blocks at "
                                "another ratio (%lld) or there are none\n", l, (long long)r);
                return RAD_E_UNSUPPORTED;
            }
            std::vector<RadParam> tp = { RAD_RANGE("M", 1, IR), RAD_INT("width", width),
                                         RAD_INT("topk", c.itopk), RAD_INT("ratio", r) };
            if (uses) tp.push_back(RAD_INT("block", c.cand_block));
            L.i_topk = op(b, "index_topk", tp, {},
                          uses ? std::initializer_list<rad_buf>{ m.score, m.keep }
                               : std::initializer_list<rad_buf>{ m.score },
                          distribute ? std::initializer_list<rad_buf>{ m.sel, m.sel_part }
                                     : std::initializer_list<rad_buf>{ m.sel });
            if (!L.i_topk || (distribute && !join_index())) return RAD_E_INVAL;
        }

        /* ---- the sparse attention and the output projection */
        L.sinks = wts(b, g, nm.f("blk.%d.attn_sinks.weight", l), RAD_F32, { g.n_head }, grp, RAD_SHARD_ROW,
                      m.ar * g.n_head, (m.ar + 1) * g.n_head);
        std::vector<RadParam> aps = { RAD_RANGE("M", 1, T), RAD_INT("heads", g.n_head), RAD_INT("dim", hd),
                                      RAD_INT("window", c.window), RAD_INT("ratio", r),
                                      RAD_INT("topk", r > 0 ? c.itopk : 0),
                                      RAD_F64("scale", 1.0 / std::sqrt((double)hd)), RAD_STR("dtype", "bf16") };
        if (const char* lkf = r > 0 ? kv_fmt_name(kv_fmt(m.lat_kvf, hd, r)) : nullptr)
            aps.push_back(RAD_STR("latent_format", lkf));
        L.attn = op(b, "attn_sparse_sink", aps,
                    { L.sinks },
                    r > 0 ? std::initializer_list<rad_buf>{ m.q, m.sel }
                          : std::initializer_list<rad_buf>{ m.q },
                    { m.o });
        L.o_f = rope_rt(b, m, T, g.n_head, hd, 1, 32, "fp8_e4m3", "ue8m0", m.o, cs);
        if (!L.o_f) {
            L.o_rope = rope_rows(b, m, T, g.n_head, hd, 1, m.o, cs);
            L.o_q = roundtrip(b, T, HD, 32, "fp8_e4m3", "ue8m0", m.o);
        }
        /* This rank's output groups, each a block of the block-diagonal wo_a. */
        const int64_t gd = HD / m.gr;
        for (int j = 0; j < m.gr; ++j) {
            const int gi_ = (int)(m.ar * m.gr + j);
            const char* n = nm.f("blk.%d.attn_output_a.g%d.weight", l, gi_);
            DS_TRY(map_rows(b, n, { { ckpt_name(nm.f("blk.%d.attn_output_a.weight", l)), (int)(gi_ * c.o_rank),
                                            c.o_rank } }));
            L.wo_a.push_back(lw(b, m, n, c.o_rank, gd, grp, RAD_SHARD_NONE, 0, 0, true));
            if (!L.wo_a.back()) return RAD_E_INVAL;
            DS_TRY(output_group(b, m, L, T, gd, L.wo_a.back(), m.o, m.oa, m.oa_group, "oa_group"));
        }
        const int64_t ok = m.gr * c.o_rank;
        L.wo_b = lw(b, m, nm.f("blk.%d.attn_output_b.weight", l), D, ok, grp, RAD_SHARD_COL,
                    m.ar * ok, (m.ar + 1) * ok);
        L.o_b = linear(b, m, T, L.wo_b, D, ok, m.oa, m.attn_out);
    }
    /* The heads' partial outputs (zeros on an attention-zero rank) summed over every rank. */
    if (g.world > 1)
        L.ar_attn = op(b, "all_reduce",
                       { RAD_INT("world_size", g.world), RAD_RANGE("numel", D, T * D),
                         RAD_STR("dtype", "bf16"), RAD_INT("exact", g.wire_exact),
                         RAD_INT("min_bytes", g.wire_min_bytes) },
                       {}, { m.attn_out }, { m.attn_out });
    /* GLP's companion writer: the attention output, summed over the ranks, along direction l + 1,
     * the row the reference readers arm on layer l's writer and so the one GLP files are calibrated
     * with. Every rank projects the same sum, so no collective is added and the ranks' streams stay
     * equal. */
    if (m.cv_on)
        DS_TRY(L.cv_attn.declare(b, nm.f("blk.%d.cv_attn", l), g, l + 1, m.cvec, m.cv_on,
                                 m.attn_out, 1));
    L.post_a = op(b, "mhc_post", hcp, {}, { m.attn_out, m.h0, m.post, m.comb }, { m.h1 });

    /* ---- the ffn connection and the MoE */
    L.hc_f_fn = w("blk.%d.hc_ffn_fn.weight", RAD_F32, { mix, c.hc * D });
    L.hc_f_scale = w("blk.%d.hc_ffn_scale.weight", RAD_F32, { 3 });
    L.hc_f_base = w("blk.%d.hc_ffn_base.weight", RAD_F32, { mix });
    L.mix_f = op(b, "mhc_mix", mixp, { L.hc_f_fn, L.hc_f_scale, L.hc_f_base }, { m.h1 },
                 { m.pre_f, m.post, m.comb });
    L.ffn_norm = w("blk.%d.ffn_norm.weight", RAD_F32, { D });
    L.pcn_f = post_collapse_norm(b, m, T, L.ffn_norm, m.attn_out, m.h0, m.h1, m.pre_a, m.xcol,
                                 m.act.x);
    /* Three ranks, opted in (ar_pcn_world), the attention's all-reduce goes into it as the MoE's
     * goes into ar_pcn_a. Every rank declares pcn_f, so every rank declares this collective.
     * Not at four ranks, whose program stays the stock one. */
    if (L.pcn_f && L.ar_attn && (g.world == 3 || m.ar_pcn6))
        L.ar_pcn_f = ar_post_collapse_norm(b, m, T, 0, L.ffn_norm, m.attn_out, m.h0, m.post,
                                           m.comb, m.h1, m.pre_a, m.xcol, m.act.x);
    if (!L.pcn_f) L.cn_f = collapse_norm(b, m, T, L.ffn_norm, m.h1, m.pre_a, m.xcol, m.act.x);
    if (!L.pcn_f && !L.cn_f) {
        L.col_f = op(b, "mhc_collapse", hcp, {}, { m.h1, m.pre_a }, { m.xcol });
        L.norm_f = rmsnorm(b, m, T, L.ffn_norm, D, m.xcol, m.act.x);
    }
    MoeQ::Src s;
    s.norm = nullptr;
    moe_names(m, l, &s);
    s.cfg.n_expert_all = c.n_expert;
    s.cfg.n_expert = m.ne_rank;
    s.cfg.expert_base = m.ne_base;
    s.cfg.probed_expert = s.cfg.expert_base;
    s.cfg.top_k = c.top_k;
    s.cfg.n_ff_exp = c.n_ff;
    s.cfg.n_ff_shared = g.n_ff;
    s.cfg.shared_lo = m.sh_lo;
    s.cfg.shared_hi = m.sh_hi;
    s.cfg.rows = T;
    s.cfg.norm_topk = c.norm_topk;
    s.cfg.sigmoid_router = 1;
    s.cfg.router_score = "sqrtsoftplus";
    s.cfg.route_scale = c.route_scale;
    s.cfg.swiglu_limit = c.swiglu_limit;
    s.cfg.shared_ungated = 1;
    s.cfg.shared_one_external = m.shared_one != 0;
    s.cfg.calib = (m.calib_hi > m.calib_lo && l >= m.calib_lo && l < m.calib_hi) ? 1 : 0;
    DS_TRY(declare_experts(b, m, L, l, s, m.mw, false));
    L.post_f = op(b, "mhc_post", hcp, {}, { m.act.x, m.h1, m.post, m.comb }, { m.h0 });
    /* GLP's fold site: the streams post_f leaves, before the next layer's Engram and collapse
     * read them. direction.l steers the fold that takes layer l's FFN write. */
    if (m.cv_on && HcProject::layer_active(m.cvec, l)) {
        L.cv_dir = m.cvec->dir + (size_t)l * (size_t)D;
        L.cv_fold = op(b, "hc_project_mean",
                       { RAD_RANGE("M", 1, T), RAD_INT("n", D), RAD_INT("hc", c.hc),
                         RAD_F64("scale", (double)m.cvec->scales[(size_t)l]), RAD_STR("dtype", "bf16") },
                       {}, { m.h0, m.cv_on }, { m.h0 });
        if (!L.cv_fold) {
            fprintf(stderr, "radiance: deepseek41: hc_project_mean resolves to no kernel -- this "
                            "rank cannot serve the control vector\n");
            return RAD_E_UNSUPPORTED;
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ the DSpark drafter (Dsp) */
/* Whether this checkpoint and deployment get the drafter (m.dsp.on); an error only for a serve the
 * drafter cannot run as asked. The checkpoint states it by `nextn_predict_layers` (the stages ship as
 * blk.{n_layer}.. ) beside DeepSeek-V4.1-Flash-1017's `dspark.*` keys; the published UD GGUFs carry the
 * keys but no stages, and get no drafter. The official checkpoint's own stages (mtp.*, fp8 / MXFP4) reach a
 * GGUF trunk as one more split shard in these names, re-spelled value for value (BF16 linears, Q8_0
 * experts) by an external tool, so they arrive here as any GGUF weight does. MXFP4 routed experts are detected
 * from the checkpoint. Unsupported dense formats are refused by name, with
 * `num-speculative-tokens: 0` as the way to serve the model without them. */
static int dsp_config(RadBuilder* b, Model& m, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    auto& d = m.dsp;
    const auto& c = m.c;
    const auto& g = m.g;
    const int64_t ns = gi(meta, "nextn_predict_layers", 0), blk = gi(meta, "dspark.block_size", 0);
    if (blk <= 0) return RAD_OK;
    if (ns <= 0) {
        rad_note(b, "the checkpoint names a DSpark drafter (dspark.block_size %lld) but carries none of its "
                    "stages (no nextn_predict_layers): no drafter", (long long)blk);
        return RAD_OK;
    }
    if (!rad_ctx_draft_head(ctx)) return RAD_OK;   /* no speculation, or prompt lookup alone */
    if (ctx->max_spec != blk) {
        fprintf(stderr, "radiance: deepseek41: the DSpark drafter proposes a whole block of %lld tokens "
                        "(dspark.block_size, the length it was trained at) and this serve asks for %d; run "
                        "--num-speculative-tokens %lld (or auto)\n", (long long)blk, ctx->max_spec, (long long)blk);
        return RAD_E_UNSUPPORTED;
    }
    d.n_expert = gi(meta, "dspark.expert_count", c.n_expert);
    d.top_k = gi(meta, "dspark.expert_used_count", c.top_k);
    d.rank = gi(meta, "dspark.markov_rank", 0);
    d.noise = gi(meta, "dspark.noise_token_id", -1);
    d.cand = gi(meta, "dspark.markov_top_k", 16);
    if (const char* value = std::getenv("RADIANCE_DS41_DSPARK_CAND")) {
        char* end = nullptr;
        const long n = std::strtol(value, &end, 10);
        /* Each candidate occupies eight bytes in a gather of 16-byte units. */
        if (end == value || *end || n < 1 || n > 32 || (g.world > 1 && n % 2)) {
            rad_note(b, "RADIANCE_DS41_DSPARK_CAND must be 1..32, even on multiple ranks");
            return RAD_E_INVAL;
        }
        d.cand = n;
    }
    if (ctx->draft_coupling) {
        if (ctx->dspark_walk) {
            rad_note(b, "DSpark coupling requires the candidate walk. Disable dspark-walk.");
            return RAD_E_UNSUPPORTED;
        }
        if (const char* value = std::getenv("RADIANCE_DS41_COUPLE_QTEMP")) {
            char* end = nullptr;
            const double temp = std::strtod(value, &end);
            if (end == value || *end || !(temp >= 1e-6 && temp <= 1e6)) {
                rad_note(b, "RADIANCE_DS41_COUPLE_QTEMP must be a finite value in [1e-6, 1e6]");
                return RAD_E_INVAL;
            }
            d.q_temp = temp;
        }
    }
    d.taps = gl(meta, "dspark.target_layers");
    std::sort(d.taps.begin(), d.taps.end());
    bool ok = !d.taps.empty() && d.noise >= 0 && d.noise < c.n_vocab && d.rank > 0 && d.rank % 32 == 0 &&
              d.rank <= 512 && d.cand >= 1 && d.cand <= 32 && d.n_expert > 0 && d.top_k > 0 &&
              d.top_k <= d.n_expert;
    for (int64_t t : d.taps) ok = ok && t >= 0 && t < c.n_layer;
    if (!ok) {
        fprintf(stderr, "radiance: deepseek41: the dspark.* configuration does not describe a drafter this "
                        "plugin runs (target layers %zu, noise id %lld, markov rank %lld (a multiple of 32 up "
                        "to 512), candidates %lld (1..32), experts %lld top-%lld)\n",
                d.taps.size(), (long long)d.noise, (long long)d.rank, (long long)d.cand,
                (long long)d.n_expert, (long long)d.top_k);
        return RAD_E_UNSUPPORTED;
    }
    /* Experts are expert-parallel as in the trunk, an even count of whole experts a rank (the grouped GEMM
     * takes two parity tables), but not necessarily the same count: DeepSeek-V4.1-Flash-1017's 128 over
     * three ranks are 44 / 42 / 42 (the even floor of the share each, then two more to the first ranks
     * until all are placed). The router is replicated, so routing needs no agreement on the split. */
    {
        const int64_t per = (d.n_expert / g.world) & ~(int64_t)1;
        int64_t rem = d.n_expert - per * g.world, base = 0;
        for (int r = 0; r <= g.rank; ++r) {
            const int64_t n = per + (rem >= 2 ? 2 : 0);
            rem -= rem >= 2 ? 2 : 0;
            if (r == g.rank) {
                d.ne_rank = n;
                d.ne_base = base;
            }
            base += n;
        }
    }
    if (d.n_expert % 2 || d.ne_rank < 2) {
        fprintf(stderr, "radiance: deepseek41: the DSpark drafter's %lld experts do not split over %d ranks "
                        "(an even count of whole experts each); serving without it\n",
                (long long)d.n_expert, g.world);
        rad_note(b, "DSpark drafter NOT declared: %lld experts over %d ranks", (long long)d.n_expert, g.world);
        d.taps.clear();
        return RAD_OK;
    }
    if (d.ne_rank * g.world != d.n_expert)
        rad_note(b, "DSpark drafter experts split unevenly: rank %d holds %lld of %lld from %lld", g.rank,
                 (long long)d.ne_rank, (long long)d.n_expert, (long long)d.ne_base);
    d.block = blk;
    d.base = (int)c.n_layer;
    d.n_stage = (int)ns;
    d.Q = std::min<int64_t>(g.max_seqs * blk, g.max_tok);
    d.on = d.Q >= blk;
    return RAD_OK;
}

/* One stage's weights (blk.{base + s}.*, the trunk's suffixes) and its context-pass key ops. */
static int dsp_stage_weights(RadBuilder* b, Model& m, Layer& L, int s) {
    auto& g = m.g;
    auto& nm = m.nm;
    const auto& c = m.c;
    const int l = m.dsp.base + s;
    const int64_t D = c.n_embd, HD = g.n_head * c.head_dim, hd = c.head_dim, mix = c.hc * (c.hc + 2);
    const auto grp = grp_layer(l);
    L.l = l;
    L.r = 0;
    auto w = [&](const char* fmt, uint32_t dt, std::initializer_list<int64_t> shape) {
        return wt(b, nm.f(fmt, l), dt, shape, grp);
    };
    L.hc_a_fn = w("blk.%d.hc_attn_fn.weight", RAD_F32, { mix, c.hc * D });
    L.hc_a_scale = w("blk.%d.hc_attn_scale.weight", RAD_F32, { 3 });
    L.hc_a_base = w("blk.%d.hc_attn_base.weight", RAD_F32, { mix });
    L.hc_f_fn = w("blk.%d.hc_ffn_fn.weight", RAD_F32, { mix, c.hc * D });
    L.hc_f_scale = w("blk.%d.hc_ffn_scale.weight", RAD_F32, { 3 });
    L.hc_f_base = w("blk.%d.hc_ffn_base.weight", RAD_F32, { mix });
    L.ffn_norm = w("blk.%d.ffn_norm.weight", RAD_F32, { D });
    if (!L.hc_a_fn || !L.hc_a_scale || !L.hc_a_base || !L.hc_f_fn || !L.hc_f_scale || !L.hc_f_base || !L.ffn_norm)
        return RAD_E_INVAL;
    if (m.zero) return RAD_OK;
    L.attn_norm = w("blk.%d.attn_norm.weight", RAD_F32, { D });
    L.wq_a = lw(b, m, nm.f("blk.%d.attn_q_a.weight", l), c.q_lora, D, grp);
    L.q_norm = w("blk.%d.attn_q_a_norm.weight", RAD_F32, { c.q_lora });
    L.wq_b = lw(b, m, nm.f("blk.%d.attn_q_b.weight", l), HD, c.q_lora, grp, RAD_SHARD_ROW, m.ar * HD,
                (m.ar + 1) * HD);
    L.wkv = lw(b, m, nm.f("blk.%d.attn_kv.weight", l), hd, D, grp);
    L.kv_norm = w("blk.%d.attn_kv_a_norm.weight", RAD_F32, { hd });
    L.sinks = wts(b, g, nm.f("blk.%d.attn_sinks.weight", l), RAD_F32, { g.n_head }, grp, RAD_SHARD_ROW,
                  m.ar * g.n_head, (m.ar + 1) * g.n_head);
    const int64_t gd = HD / m.gr;
    for (int j = 0; j < m.gr; ++j) {
        const int gi_ = (int)(m.ar * m.gr + j);
        const char* n = nm.f("blk.%d.attn_output_a.g%d.weight", l, gi_);
        DS_TRY(map_rows(b, n, { { ckpt_name(nm.f("blk.%d.attn_output_a.weight", l)), (int)(gi_ * c.o_rank), c.o_rank } }));
        L.wo_a.push_back(lw(b, m, n, c.o_rank, gd, grp, RAD_SHARD_NONE, 0, 0, true));
        if (!L.wo_a.back()) return RAD_E_INVAL;
    }
    const int64_t ok = m.gr * c.o_rank;
    L.wo_b = lw(b, m, nm.f("blk.%d.attn_output_b.weight", l), D, ok, grp, RAD_SHARD_COL, m.ar * ok,
                (m.ar + 1) * ok);
    return L.attn_norm && L.wq_a && L.q_norm && L.wq_b && L.wkv && L.kv_norm && L.sinks && L.wo_b ? RAD_OK
                                                                                                  : RAD_E_INVAL;
}

/* One stage's query-pass block: Layer::layer()'s window-only path over the drafter's rows, its
 * attention over the drafter's cache. */
static int dsp_stage_ops(RadBuilder* b, Model& m, Layer& L) {
    auto& g = m.g;
    const auto& c = m.c;
    auto& d = m.dsp;
    const int l = L.l;
    const int64_t Q = d.Q, D = c.n_embd, HD = g.n_head * c.head_dim, hd = c.head_dim;
    const std::vector<RadParam> mixp = { RAD_RANGE("M", 1, Q), RAD_INT("n", D), RAD_INT("hc", c.hc),
                                         RAD_INT("iterations", c.hc_iters), RAD_F64("eps", c.eps),
                                         RAD_F64("hc_eps", c.hc_eps), RAD_STR("dtype", "bf16") };
    const std::vector<RadParam> hcp = { RAD_RANGE("M", 1, Q), RAD_INT("n", D), RAD_INT("hc", c.hc),
                                        RAD_STR("dtype", "bf16") };
    L.mix_a = op(b, "mhc_mix", mixp, { L.hc_a_fn, L.hc_a_scale, L.hc_a_base }, { d.h0 }, { d.pre_a, d.post, d.comb });
    if (!m.zero) L.cn_a = collapse_norm(b, m, Q, L.attn_norm, d.h0, d.pre_f, d.x, d.xn);
    if (!L.cn_a) L.col_a = op(b, "mhc_collapse", hcp, {}, { d.h0, d.pre_f }, { d.x });
    if (m.zero) {
        L.attn_fill = op(b, "fill", { RAD_RANGE("M", 1, Q), RAD_INT("n", D), RAD_STR("dtype", "bf16"),
                                      RAD_F64("value", 0.0) },
                         {}, {}, { d.attn_out });
    } else {
        if (!L.cn_a) L.norm_a = rmsnorm(b, m, Q, L.attn_norm, D, d.x, d.xn);
        L.q_a = linear(b, m, Q, L.wq_a, c.q_lora, D, d.xn, d.qr);
        L.q_an = rmsnorm(b, m, Q, L.q_norm, c.q_lora, d.qr, d.qrn);
        L.q_b = linear(b, m, Q, L.wq_b, HD, c.q_lora, d.qrn, d.q);
        L.qb_f = query_norm_pair(b, m, L, Q, d.qr, d.qrn);
        L.q_rope = rope_rows(b, m, Q, g.n_head, hd, 0, d.q, m.cs_a);
        L.kv_g = linear(b, m, Q, L.wkv, hd, D, d.xn, d.kv_);
        L.kv_f = norm_rope_rt(b, m, Q, L.kv_norm, hd, 32, "fp8_e4m3", "ue8m0", d.kv_, d.kvn, m.cs_a);
        if (!L.kv_f) {
            L.kv_n = rmsnorm(b, m, Q, L.kv_norm, hd, d.kv_, d.kvn);
            L.kv_rope = rope_rows(b, m, Q, 1, hd, 0, d.kvn, m.cs_a);
            L.kv_q = roundtrip(b, Q, hd, 32, "fp8_e4m3", "ue8m0", d.kvn);
        }
        L.kv_st = op(b, "kv_store",
                     { RAD_RANGE("M", 1, Q), RAD_INT("head_dim", hd / 2), RAD_INT("n_head_kv", 1),
                       RAD_INT("block_size", d.kv_bs), RAD_STR("kv_dtype", "bf16") },
                     {}, { d.kvn }, {});
        /* The window of `c.window` context keys before the anchor plus the block's own `block` keys,
         * for every row: each row is placed at its block's last position (apos). */
        L.attn = op(b, "attn_sparse_sink",
                    { RAD_RANGE("M", 1, Q), RAD_INT("heads", g.n_head), RAD_INT("dim", hd),
                      RAD_INT("window", c.window + d.block), RAD_INT("ratio", 0), RAD_INT("topk", 0),
                      RAD_F64("scale", 1.0 / std::sqrt((double)hd)), RAD_STR("dtype", "bf16") },
                    { L.sinks }, { d.q, d.apos }, { d.o });
        L.o_f = rope_rt(b, m, Q, g.n_head, hd, 1, 32, "fp8_e4m3", "ue8m0", d.o, m.cs_a);
        if (!L.o_f) {
            L.o_rope = rope_rows(b, m, Q, g.n_head, hd, 1, d.o, m.cs_a);
            L.o_q = roundtrip(b, Q, HD, 32, "fp8_e4m3", "ue8m0", d.o);
        }
        const int64_t gd = HD / m.gr;
        for (const auto w : L.wo_a)
            DS_TRY(output_group(b, m, L, Q, gd, w, d.o, d.oa, d.oa_group, "dspark_oa_group"));
        L.o_b = linear(b, m, Q, L.wo_b, D, m.gr * c.o_rank, d.oa, d.attn_out);
        if ((!L.cn_a && !L.norm_a) || !L.q_a || !L.q_an || !L.q_b || !L.q_rope || !L.kv_g ||
            (!L.kv_f && (!L.kv_n || !L.kv_rope)) || !L.kv_st || !L.attn || (!L.o_f && !L.o_rope) || !L.o_b)
            return RAD_E_INVAL;
    }
    if (g.world > 1)
        L.ar_attn = op(b, "all_reduce",
                       { RAD_INT("world_size", g.world), RAD_RANGE("numel", D, Q * D), RAD_STR("dtype", "bf16"),
                         RAD_INT("exact", g.wire_exact), RAD_INT("min_bytes", g.wire_min_bytes) },
                       {}, { d.attn_out }, { d.attn_out });
    /* DSpark has its own streams and gates, including on attention-zero ranks. The post
     * consumes the attention gates before mix_f can overwrite them. */
    L.pcn_f = fused(b, "mhc_post_collapse_rmsnorm",
                    { RAD_RANGE("M", 1, Q), RAD_INT("n", D), RAD_INT("hc", c.hc),
                      RAD_F64("eps", c.eps), RAD_STR("dtype", "bf16") },
                    { L.ffn_norm }, { d.attn_out, d.h0, d.post, d.comb, d.pre_a }, { d.h1, d.x, d.act.x });
    if (!L.pcn_f) L.post_a = op(b, "mhc_post", hcp, {}, { d.attn_out, d.h0, d.post, d.comb }, { d.h1 });
    L.mix_f = op(b, "mhc_mix", mixp, { L.hc_f_fn, L.hc_f_scale, L.hc_f_base }, { d.h1 }, { d.pre_f, d.post, d.comb });
    if (!L.pcn_f) L.cn_f = collapse_norm(b, m, Q, L.ffn_norm, d.h1, d.pre_a, d.x, d.act.x);
    if (!L.pcn_f && !L.cn_f) {
        L.col_f = op(b, "mhc_collapse", hcp, {}, { d.h1, d.pre_a }, { d.x });
        L.norm_f = rmsnorm(b, m, Q, L.ffn_norm, D, d.x, d.act.x);
    }
    MoeQ::Src s;
    s.norm = nullptr;
    moe_names(m, l, &s);
    s.cfg.n_expert_all = d.n_expert;
    s.cfg.n_expert = d.ne_rank;
    s.cfg.expert_base = d.ne_base;
    s.cfg.probed_expert = s.cfg.expert_base;
    s.cfg.top_k = d.top_k;
    s.cfg.n_ff_exp = c.n_ff;
    s.cfg.n_ff_shared = g.n_ff;
    s.cfg.shared_lo = m.sh_lo;
    s.cfg.shared_hi = m.sh_hi;
    s.cfg.rows = Q;
    s.cfg.norm_topk = c.norm_topk;
    s.cfg.sigmoid_router = 1;
    s.cfg.router_score = "sqrtsoftplus";
    s.cfg.route_scale = c.route_scale;
    s.cfg.swiglu_limit = c.swiglu_limit;
    s.cfg.shared_ungated = 1;
    DS_TRY(declare_experts(b, m, L, l, s, d.mw, true));
    L.post_f = op(b, "mhc_post", hcp, {}, { d.act.x, d.h1, d.post, d.comb }, { d.h0 });
    if (!L.mix_a || (!L.cn_a && !L.col_a) || !L.mix_f || !L.post_f ||
        (!L.pcn_f && (!L.post_a || (!L.cn_f && (!L.col_f || !L.norm_f)))))
        return RAD_E_INVAL;
    return RAD_OK;
}

/* Everything of the drafter past the trunk's head (declaration order is the buffer planner's
 * liveness: the drafter's passes run after the whole trunk step, as arch/llama_fp8 declares its own). */
/* The DSpark Markov walk over the whole vocabulary (libr4d dspark_walk_step, r4d_ds41_walk.hip), as the
 * reference implementation walks, in place of the re-rank of the head's top `cand` (RadBuildCtx::dspark_walk,
 * the `dspark-walk` setting). The kernel's form 0: a thread reads its succ row. The drafter only proposes and the
 * trunk verifies, so the greedy text does not depend on it; returns -1 for the re-rank, else the kernel form. */
static int dsp_walk_form(const RadBuildCtx* ctx) { return ctx->dspark_walk ? 0 : -1; }

static int dsp_declare(RadBuilder* b, Model& m, const RadBuildCtx* ctx) {
    auto& g = m.g;
    auto& nm = m.nm;
    const auto& c = m.c;
    auto& d = m.dsp;
    const int64_t T = g.max_tok, Q = d.Q, D = c.n_embd, HD = g.n_head * c.head_dim, hd = c.head_dim;
    const int64_t R = d.cand;
    auto bf = [&](const char* n, std::initializer_list<int64_t> s) { return decl_b(b, nm.f("%s", n), RAD_BF16, s); };

    /* ---- buffers: the context pass (a trunk step's rows), the query pass (Q rows), the head */
    d.c = bf("dspark_main", { T, D });
    d.cn = bf("dspark_main_normed", { T, D });
    d.ckv = bf("dspark_ctx_kv", { T, hd });
    d.ckvn = bf("dspark_ctx_kv_normed", { T, hd });
    d.x = bf("dspark_collapsed", { Q, D });
    d.xn = bf("dspark_normed", { Q, D });
    d.h0 = bf("dspark_streams", { Q, c.hc * D });
    d.h1 = bf("dspark_streams_next", { Q, c.hc * D });
    d.pre_a = decl_b(b, nm.f("dspark_pre_attn"), RAD_F32, { Q, c.hc });
    d.pre_f = decl_b(b, nm.f("dspark_pre_ffn"), RAD_F32, { Q, c.hc });
    d.post = decl_b(b, nm.f("dspark_post"), RAD_F32, { Q, c.hc });
    d.comb = decl_b(b, nm.f("dspark_comb"), RAD_F32, { Q, c.hc * c.hc });
    d.qr = bf("dspark_q_lora", { Q, c.q_lora });
    d.qrn = bf("dspark_q_lora_normed", { Q, c.q_lora });
    d.q = bf("dspark_q", { Q, HD });
    d.kv_ = bf("dspark_kv", { Q, hd });
    d.kvn = bf("dspark_kv_normed", { Q, hd });
    d.o = bf("dspark_attn_o", { Q, HD });
    d.oa = bf("dspark_attn_o_lora", { Q, m.gr * c.o_rank });
    d.attn_out = bf("dspark_attn_out", { Q, D });
    d.poff = decl_b(b, nm.f("dspark_pos_offset"), RAD_I32, { Q, 1 });
    d.apos = decl_b(b, nm.f("dspark_attn_pos"), RAD_I32, { Q, 1 });
    d.act.x = bf("dspark_ffn_normed", { Q, D });
    auto& mw = d.mw;
    mw.x = d.x;
    mw.h = d.act;
    mw.logits = decl_b(b, nm.f("dspark_router_logits"), RAD_F32, { Q, d.n_expert });
    mw.ids = decl_b(b, nm.f("dspark_expert_ids"), RAD_I32, { Q, d.top_k });
    mw.ew = decl_b(b, nm.f("dspark_expert_weights"), RAD_F32, { Q, d.top_k });
    mw.eoff = decl_b(b, nm.f("dspark_expert_offsets"), RAD_I32, { d.n_expert + 1 });
    /* Persistent for the same reason as the trunk's (expert_counts above). */
    mw.ecnt = decl_b(b, nm.f("dspark_expert_counts"), RAD_I32, { d.n_expert }, RAD_BUF_PERSIST);
    mw.sorted = decl_b(b, nm.f("dspark_expert_sorted"), RAD_I32, { Q * d.top_k });
    mw.egu = bf("dspark_expert_gate_up", { Q * d.top_k, 2 * c.n_ff });
    mw.eff.x = bf("dspark_expert_ff", { Q * d.top_k, c.n_ff });
    mw.edn = bf("dspark_expert_down", { Q * d.top_k, D });
    if (g.n_ff > 0) {
        mw.sgu = bf("dspark_shared_gate_up", { Q, 2 * g.n_ff });
        mw.sff.x = bf("dspark_shared_ff", { Q, g.n_ff });
    }
    mw.sout = bf("dspark_shared_out", { Q, D });
    mw.sgate = bf("dspark_shared_one", { Q, 1 });
    d.fin = bf("dspark_final", { Q, D });
    d.rows = bf("dspark_head_in", { Q, D });
    d.logits = decl_b(b, nm.f("dspark_logits"), RAD_F32, { Q, g.n_vocab });
    d.cand_ = decl_b(b, nm.f("dspark_cand"), RAD_I32, { Q, R });
    d.unary = decl_b(b, nm.f("dspark_unary"), RAD_F32, { Q, R });
    if (g.world > 1) {
        d.pairs = decl_b(b, nm.f("dspark_pairs"), RAD_F32, { Q, R, 2 });
        d.gath = decl_b(b, nm.f("dspark_pairs_all"), RAD_F32, { Q, (int64_t)g.world * R, 2 });
    }
    /* The proposal buffer (RadDrafterDecl::proposal), `block` tokens a sequence. */
    d.tokens = decl_b(b, nm.f("dspark_tokens"), RAD_I32, { g.max_seqs, d.block });
    if (!d.c || !d.cn || !d.ckv || !d.ckvn || !d.x || !d.h0 || !d.logits || !d.tokens) return RAD_E_INVAL;

    /* ---- weights */
    d.st.resize((size_t)d.n_stage);
    for (int s = 0; s < d.n_stage; ++s) DS_TRY(dsp_stage_weights(b, m, d.st[(size_t)s], s));
    const int64_t nt = (int64_t)d.taps.size();
    /* The context pass runs on the attention ranks only (an attention-zero rank keeps no keys). */
    if (!m.zero) {
        d.fc = lw(b, m, nm.f("dspark.fc.weight"), D, nt * D, grp_model());
        d.main_norm = wt(b, nm.f("dspark.enc.output_norm.weight"), RAD_F32, { D }, grp_model());
        if (!d.fc || !d.main_norm) return RAD_E_INVAL;
    }
    d.norm = wt(b, nm.f("dspark.output_norm.weight"), RAD_F32, { D }, grp_model());
    /* The Markov head's tables, [vocab, rank] each and replicated: the walk gathers rows by global id. */
    d.mk1 = wt(b, nm.f("dspark.markov_w1.weight"), RAD_BF16, { c.n_vocab, d.rank }, grp_model(), RAD_ACCESS_VOCAB);
    d.mk2 = wt(b, nm.f("dspark.markov_w2.weight"), RAD_BF16, { c.n_vocab, d.rank }, grp_model(), RAD_ACCESS_VOCAB);
    if (!d.norm || !d.mk1 || !d.mk2) return RAD_E_INVAL;

    /* ---- the context pass, and the drafter's window cache: the context keys of every committed
     * position plus, past them, the block keys a query pass writes (the next context pass overwrites
     * them). Declared right before the first store, whose block_size fixes the group's. */
    RadKVGroupDecl kd{};
    kd.kind = RAD_KV_WINDOW;
    kd.dtype = RAD_BF16;
    kd.window = c.window + d.block + g.max_spec;
    kd.n_head_kv = 1;
    kd.head_dim = hd / 2;
    const std::vector<RadParam> stp = { RAD_RANGE("M", 1, T), RAD_INT("head_dim", hd / 2), RAD_INT("n_head_kv", 1),
                                        RAD_INT("block_size", 16), RAD_STR("kv_dtype", "bf16") };
    if (m.zero) {
        if (!(d.kv = rad_decl_kv_group(b, nm.f("kv_dspark"), &kd))) return RAD_E_INVAL;
        d.sizing = op(b, "kv_store", stp, {}, { d.ckvn }, {});   /* fixes the block size; never issued */
    } else {
        d.c_tab = op(b, "rope_table",
                     { RAD_RANGE("M", 1, T), RAD_INT("rot", c.rope), RAD_F64("theta", c.theta),
                       RAD_F64("scale", 1.0), RAD_STR("dtype", "f32") },
                     {}, {}, { m.cs_a });
        d.c_fc = linear(b, m, T, d.fc, D, nt * D, d.src, d.c);
        d.c_norm = rmsnorm(b, m, T, d.main_norm, D, d.c, d.cn);
        for (auto& L : d.st) {
            L.d_kv = linear(b, m, T, L.wkv, hd, D, d.cn, d.ckv);
            /* Context uses trunk rows, query uses block rows. Resolve the two shapes independently. */
            L.d_kv_f = norm_rope_rt(b, m, T, L.kv_norm, hd, 32, "fp8_e4m3", "ue8m0", d.ckv, d.ckvn, m.cs_a);
            if (!L.d_kv_f) {
                L.d_kvn = rmsnorm(b, m, T, L.kv_norm, hd, d.ckv, d.ckvn);
                L.d_kvrope = rope_rows(b, m, T, 1, hd, 0, d.ckvn, m.cs_a);
                L.d_kvq = roundtrip(b, T, hd, 32, "fp8_e4m3", "ue8m0", d.ckvn);
            }
            if (!d.kv && !(d.kv = rad_decl_kv_group(b, nm.f("kv_dspark"), &kd))) return RAD_E_INVAL;
            L.d_kvst = op(b, "kv_store", stp, {}, { d.ckvn }, {});
            if (!L.d_kv || (!L.d_kv_f && (!L.d_kvn || !L.d_kvrope)) || !L.d_kvst) return RAD_E_INVAL;
        }
        if (!d.c_tab || !d.c_fc || !d.c_norm) return RAD_E_INVAL;
    }
    d.kv_bs = rad_kv_block_size(b, d.kv);
    if (d.kv_bs < 1) return RAD_E_INVAL;
    for (const auto& L : d.st) DS_TRY(rad_bind_layer_kv(b, L.l, d.kv));
    if (m.zero) DS_TRY(rad_kv_group_zero(b, d.kv));
    else if (m.aw == g.world && g.world > 1) DS_TRY(rad_kv_group_replicated(b, d.kv));

    /* ---- the query pass: [anchor, noise ...] embedded by the trunk's table into hc copies */
    const auto tt = m.wty.find(m.token);
    if (tt != m.wty.end())
        d.embed = op(b, "embed_lookup_ggml",
                     { RAD_RANGE("M", 1, Q), RAD_INT("n_embd", D), RAD_INT("n_vocab", g.n_vocab),
                       RAD_STR("type", tt->second), RAD_STR("dtype", "bf16"), RAD_INT("vocab_offset", g.vocab_off) },
                     { m.token }, {}, { d.x });
    else
        d.embed = op(b, "embed_lookup",
                     { RAD_RANGE("M", 1, Q), RAD_INT("n_embd", D), RAD_INT("n_vocab", g.n_vocab),
                       RAD_STR("dtype", "bf16"), RAD_INT("vocab_offset", g.vocab_off) },
                     { m.token }, {}, { d.x });
    if (g.world > 1)
        d.embed_ar = op(b, "all_reduce",
                        { RAD_INT("world_size", g.world), RAD_RANGE("numel", D, Q * D), RAD_STR("dtype", "bf16"),
                          RAD_INT("exact", 1) },
                        {}, { d.x }, { d.x });
    d.expand = op(b, "cast", { RAD_RANGE("M", 1, Q), RAD_INT("n", D), RAD_STR("from", "bf16"), RAD_STR("to", "bf16") },
                  {}, { d.x }, { d.h0 });
    d.pre0 = op(b, "fill", { RAD_RANGE("M", 1, Q), RAD_INT("n", c.hc), RAD_STR("dtype", "f32"), RAD_F64("value", 0.0) },
                {}, {}, { d.pre_f });
    d.pre1 = op(b, "fill", { RAD_RANGE("M", 1, Q), RAD_INT("n", 1), RAD_STR("dtype", "f32"), RAD_F64("value", 1.0) },
                {}, {}, { d.pre_f });
    if (!m.zero) {
        d.q_tab = op(b, "rope_table",
                     { RAD_RANGE("M", 1, Q), RAD_INT("rot", c.rope), RAD_F64("theta", c.theta), RAD_F64("scale", 1.0),
                       RAD_STR("dtype", "f32") },
                     {}, {}, { m.cs_a });
    }
    /* apos = position + (block - 1 - row % block): each row at its block's last position. */
    d.poff_op = op(b, "iota", { RAD_RANGE("M", 1, Q), RAD_INT("start", d.block - 1), RAD_INT("step", -1),
                                RAD_INT("period", d.block) },
                   {}, {}, { d.poff });
    d.apos_op = op(b, "add", { RAD_RANGE("M", 1, Q), RAD_INT("n", 1), RAD_STR("dtype", "i32") }, {}, { d.poff },
                   { d.apos });
    if (!d.embed || !d.expand || !d.pre0 || !d.pre1 || (!m.zero && !d.q_tab) || !d.poff_op || !d.apos_op) return RAD_E_INVAL;
    for (auto& L : d.st) DS_TRY(dsp_stage_ops(b, m, L));

    /* ---- the head: the last stage's ffn gates collapse the streams, its norm, the trunk's lm_head */
    d.cn_fin = collapse_norm(b, m, Q, d.norm, d.h0, d.pre_f, d.x, d.fin);
    if (!d.cn_fin) {
        d.contract = op(b, "mhc_collapse",
                        { RAD_RANGE("M", 1, Q), RAD_INT("n", D), RAD_INT("hc", c.hc), RAD_STR("dtype", "bf16") },
                        {}, { d.h0, d.pre_f }, { d.x });
        d.fnorm = rmsnorm(b, m, Q, d.norm, D, d.x, d.fin);
    }
    d.gather = op(b, "gather_rows", { RAD_RANGE("M", 1, Q), RAD_INT("n", D), RAD_STR("dtype", "bf16") }, {},
                  { d.fin }, { d.rows });
    d.head = logits_head(b, m, Q, d.rows, d.logits, "dspark_head_bf16", d.head_bf16, d.head_cast);
    /* The candidates: this rank's top-R of its vocabulary shard, merged to the global top-R across
     * ranks (ties to the lower id, as an unsharded top-R). */
    if (g.world > 1) {
        d.topk = op(b, "row_topk", { RAD_RANGE("M", 1, Q), RAD_INT("N", g.n_vocab), RAD_INT("R", R),
                                     RAD_INT("vocab_off", g.vocab_off), RAD_STR("dtype", "f32") },
                    {}, { d.logits }, { d.cand_, d.unary, d.pairs });
        d.pgather = op(b, "all_gather", { RAD_INT("world_size", g.world), RAD_INT("numel", Q * R * 2),
                                          RAD_STR("dtype", "f32"), RAD_INT("row", R * 2) },
                       {}, { d.pairs }, { d.gath });
        d.merge = op(b, "row_topk_merge", { RAD_RANGE("M", 1, Q), RAD_INT("R", R), RAD_INT("world_size", g.world),
                                            RAD_STR("dtype", "f32") },
                     {}, { d.gath }, { d.cand_, d.unary });
        if (!d.pgather || !d.merge) return RAD_E_INVAL;
    } else {
        d.topk = op(b, "row_topk", { RAD_RANGE("M", 1, Q), RAD_INT("N", g.n_vocab), RAD_INT("R", R), RAD_STR("dtype", "f32") },
                    {}, { d.logits }, { d.cand_, d.unary });
    }
    /* The Markov walk: logits[i] + W2 . W1[prev(i)], prev(0) the anchor, greedily (dflash_select with no
     * hidden projection is exactly that bigram over the candidates). */
    d.select = op(b, "dflash_select",
                  { RAD_RANGE("M", 1, g.max_seqs), RAD_INT("steps", d.block), RAD_INT("top_k", R),
                    RAD_INT("rank", d.rank), RAD_INT("n_vocab", c.n_vocab), RAD_INT("anchor_stride", d.block),
                    RAD_STR("dtype", "bf16") },
                  { d.mk1, d.mk2 }, { d.cand_, d.unary }, { d.tokens });
    if ((!d.cn_fin && (!d.contract || !d.fnorm)) || !d.gather || !d.head || !d.topk || !d.select)
        return RAD_E_INVAL;
    if (ctx->draft_coupling) {
        /* One state per predicted token, including the anchor's prediction. DSpark
         * predicts block tokens, whereas a conventional masked block predicts block - 1. */
        if (d.block > RAD_MTP_COUPLE_MAX_ROUNDS || R > RAD_DFLASH_COUPLE_MAX_K ||
            d.rank > RAD_DFLASH_COUPLE_MAX_R || d.rank % RAD_DFLASH_EDGE_PARTS ||
            !rad_op_declared(b, "dflash_couple_propose")) return RAD_E_UNSUPPORTED;
        d.draws = decl_b(b, nm.f("mtp_couple_draws"), RAD_U32,
                         { g.max_seqs, RAD_MTP_COUPLE_DRAW_WORDS }, RAD_BUF_PERSIST);
        d.state = decl_b(b, nm.f("mtp_couple_state"), RAD_U32,
                         { d.block, g.max_seqs, RAD_MTP_COUPLE_STATE_WORDS }, RAD_BUF_PERSIST);
        if (!d.draws || !d.state) return RAD_E_INVAL;
        d.propose = op(b, "dflash_couple_propose",
                       { RAD_RANGE("M", 1, g.max_seqs), RAD_INT("steps", d.block), RAD_INT("top_k", R),
                         RAD_INT("rank", d.rank), RAD_INT("n_vocab", c.n_vocab), RAD_INT("anchor_stride", d.block),
                         RAD_INT("max_rounds", d.block), RAD_F64("q_temp", d.q_temp) },
                       { d.mk1, d.mk2 }, { d.cand_, d.unary, d.draws, d.tokens }, { d.tokens, d.state });
        if (!d.propose || !rad_op_resolved(b, d.propose)) return RAD_E_UNSUPPORTED;
        rad_note(b, "DSpark coupled walk over %lld candidates, draft temperature %g. "
                    "Sampling preserves the target distribution but can change fixed-seed tokens.",
                 (long long)R, d.q_temp);
    }
    /* The full-vocabulary walk beside it, under dspark-walk (dsp_walk_form). Every
     * rank scores its own vocabulary shard (the head's logits are vocab-sharded) and the ranks agree on each
     * step's token through one all_gather of a u64 key (in a 16-byte slot) a sequence: the score's ordered bits
     * and the id's complement, ties to the lower id, so every rank derives the same token from the same gathered
     * bytes. A step costs a shard scan and a gather; the last merge writes the last token. One rank: the
     * reference op dflash_markov_greedy_f32 over the whole vocabulary. Declared after the top-K walk, so the
     * planner keeps the logits live to the last step. Where no loaded kernel serves it, nothing is issued and
     * the top-K walk runs. */
    if (const int wform = dsp_walk_form(ctx); wform >= 0) {
        d.wseqs = Q / d.block;
        d.wform = wform;
        const int64_t KR = ds41walk::plane_rows(d.block, d.wseqs);
        bool wok = d.wseqs >= 1;
        if (wok && g.world > 1 && !rad_op_declared(b, "dspark_walk_step")) {
            wok = false;   /* no loaded kernel plugin declares it (libr4d does) */
        } else if (wok && g.world > 1) {
            /* 16-byte key slots (ds41_walk_geom.h): the card's all-gather moves whole 16-byte words a row. */
            d.wkeys = decl_b(b, nm.f("dspark_walk_keys"), RAD_F32, { KR, ds41walk::keys_cols() });
            d.wgath = decl_b(b, nm.f("dspark_walk_keys_all"), RAD_F32, { KR, ds41walk::gath_cols(g.world) });
            d.wfill = op(b, "fill", { RAD_RANGE("M", 1, KR), RAD_INT("n", ds41walk::keys_cols()), RAD_STR("dtype", "f32"),
                                      RAD_F64("value", 0.0) },
                         {}, {}, { d.wkeys });
            d.wag = op(b, "all_gather", { RAD_INT("world_size", g.world), RAD_INT("numel", ds41walk::gather_numel(d.wseqs)),
                                          RAD_STR("dtype", "f32"), RAD_INT("row", ds41walk::gather_row()) },
                       {}, { d.wkeys }, { d.wgath });
            for (int64_t l = 0; l <= d.block; ++l) {
                const rad_op w = op(b, "dspark_walk_step",
                                    { RAD_RANGE("M", 1, d.wseqs), RAD_INT("step", l), RAD_INT("steps", d.block),
                                      RAD_INT("rank", d.rank), RAD_INT("n_vocab", c.n_vocab), RAD_INT("N", g.n_vocab),
                                      RAD_INT("vocab_off", g.vocab_off), RAD_INT("world", g.world),
                                      RAD_INT("anchor_stride", d.block), RAD_STR("dtype", "f32"),
                                      RAD_INT("form", wform) },
                                    { d.mk1, d.mk2 }, { d.logits, d.wgath, d.wkeys }, { d.wkeys, d.tokens });
                wok = wok && w && rad_op_resolved(b, w);   /* declared, and a kernel serves it on this device */
                d.wstep.push_back(w);
            }
            wok = wok && d.wkeys && d.wgath && d.wfill && d.wag && rad_op_resolved(b, d.wfill) &&
                  rad_op_resolved(b, d.wag);
        } else if (wok) {
            const int64_t tiles = (c.n_vocab + 63) / 64;
            d.wts = decl_b(b, nm.f("dspark_walk_tile_scores"), RAD_F32, { d.wseqs, tiles });
            d.wtt = decl_b(b, nm.f("dspark_walk_tile_tokens"), RAD_I32, { d.wseqs, tiles });
            d.wmarkov = op(b, "dflash_markov_greedy_f32",
                           { RAD_RANGE("M", 1, d.wseqs), RAD_INT("steps", d.block), RAD_INT("rank", d.rank),
                             RAD_INT("n_vocab", c.n_vocab), RAD_INT("anchor_stride", d.block), RAD_STR("dtype", "bf16") },
                           { d.mk1, d.mk2 }, { d.logits }, { d.wts, d.wtt, d.tokens });
            wok = d.wts && d.wtt && d.wmarkov && rad_op_resolved(b, d.wmarkov);
        }
        if (wok) {
            rad_note(b, "DSpark: the full-vocabulary Markov walk (%s, form %d), %lld sequences a pass",
                     d.wfill ? "a dspark_walk_step a step on the rank's shard + an all_gather of the keys"
                             : "dflash_markov_greedy_f32", wform, (long long)d.wseqs);
            if (ctx->rank == 0)
                fprintf(stderr, "radiance: deepseek41: DSpark: the full-vocabulary Markov walk (%s over %d "
                                "rank(s), form %d, %lld sequences a pass; dspark-walk)\n",
                        d.wfill ? "dspark_walk_step a step + all_gather" : "dflash_markov_greedy_f32", g.world, wform,
                        (long long)d.wseqs);
        } else {
            /* Anything declared stays unissued: the top-K walk runs. */
            d.wfill = d.wag = d.wmarkov = 0;
            d.wstep.clear();
            rad_note(b, "DSpark full-vocabulary walk not declared: no kernel serves %s; the top-%lld walk only",
                     g.world > 1 ? "dspark_walk_step" : "dflash_markov_greedy_f32", (long long)R);
            if (ctx->rank == 0)
                fprintf(stderr, "radiance: deepseek41: dspark-walk is on but no loaded kernel serves %s: "
                                "the walk stays the head's top %lld\n",
                        g.world > 1 ? "dspark_walk_step" : "dflash_markov_greedy_f32", (long long)R);
        }
    }

    RadDrafterDecl drf{};
    drf.name = "dspark";
    drf.kind = RAD_DRAFT_BLOCK;
    drf.depth = ctx->max_spec;
    drf.block = d.block;
    drf.proposal = d.tokens;
    drf.proposal_pitch = d.block;
    /* The query block's first row reads back `window` keys before itself. */
    drf.window = c.window + 1;
    drf.mask_token = (int32_t)d.noise;
    DS_TRY(rad_declare_drafter(b, &drf));
    rad_note(b, "DSpark drafter: %d stages at absolute layers %d..%d (window-only V4 blocks, %lld experts top-%lld), "
                "taps before %zu trunk layer(s), one pass over [anchor, noise %lld x %lld] proposes %lld tokens; "
                "attention over %lld context keys + the block's own; Markov rank %lld walked over the head's top %lld; "
                "the confidence head is not applied",
             d.n_stage, d.base, d.base + d.n_stage - 1, (long long)d.n_expert, (long long)d.top_k, d.taps.size(),
             (long long)d.noise, (long long)(d.block - 1), (long long)d.block, (long long)c.window,
             (long long)d.rank, (long long)R);
    return RAD_OK;
}

/* ------------------------------------------------------------------ declare */
static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx || ctx->is_draft || ctx->rank < 0 || ctx->rank >= MAX_RANKS)
        return RAD_E_INVAL;
    /* fp8: the compressed latent and index-key entries as block-scaled E4M3 (rad_kv_fp8.h). Each
     * holds quant_roundtrip's values (e2m1 codes x an E4M3 scale a 16; x a power of two a 32), which
     * E4M3 codes and a scale byte a block hold exactly, so the attention reads the bf16 cache's
     * bits. The window, the compressor's tail, the Engram and the drafter stay as they are. */
    if (ctx->kv_dtype && ctx->kv_dtype != RAD_BF16 && ctx->kv_dtype != RAD_F8E4M3) {
        fprintf(stderr, "radiance: deepseek41: --kv-cache-dtype %s; its caches hold bf16, or with "
                        "fp8 the compressed latent and index keys as exact E4M3 entries\n",
                rad_dtype_name(ctx->kv_dtype));
        return RAD_E_UNSUPPORTED;
    }
    /* A sizing declare (shape_probe) runs after the real one and leaves it in place; see
     * probe_model. */
    const Model* real = ctx->shape_probe ? models[ctx->rank].get() : nullptr;
    if (ctx->shape_probe && !real) return RAD_E_STATE;
    auto& slot = ctx->shape_probe ? probe_model : models[ctx->rank];
    slot = std::make_unique<Model>();
    auto& m = *slot;
    if (ctx->kv_dtype == RAD_F8E4M3) {
        m.lat_kvf = RAD_KVF_E4M3_E4M3_16;
        m.idx_kvf = RAD_KVF_E4M3_UE8M0_32;
    }
    m.nm = Names(ctx->scope);
    auto& nm = m.nm;
    DS_TRY(read_cfg(m.c, meta));
    m.trim = step_trims;
    m.release = is_release(meta);
    m.vl = ctx->max_enc_patches > 0 && Ds41Vision::present(meta);
    m.n_stage = (int)gi(meta, "nextn_predict_layers", 0);
    naming = &m;
    DS_TRY(geometry(m, ctx));
    DS_TRY(dsp_config(b, m, meta, ctx));
    const auto& c = m.c;
    auto& g = m.g;
    int64_t rmin = 0;
    for (int l = 0; l < c.n_layer; ++l)
        if (c.ratio[(size_t)l] > 0 && (rmin == 0 || c.ratio[(size_t)l] < rmin)) rmin = c.ratio[(size_t)l];
    m.work = g.max_tok + g.max_seqs;
    /* What a sizing declare keeps at the real declare's height, because the step issues it there
     * whatever the step's rows (every other activation is addressed by the step's own rows, T):
     * - the compressor's work rows (comp_stage, comp_page, comp_bpos and the compressed rows after
     *   them: comp_pooled, comp_latent, index_k ...), issued at m.work at a tailed source;
     * - the DSpark drafter's query-pass planes, Q rows (block rows a drafting sequence), and the
     *   walk's planes sized from Q. A query pass runs at the level that holds its rows, and the core
     *   lends nothing below max_seqs * (1 + depth) rows, so these are the real ones at every level
     *   anyway; kept explicit so a level never declares them shorter. The context pass's rows
     *   (dspark_src, dspark_main, dspark_ctx_kv) are the trunk step's rows and follow T like the
     *   trunk's: the trunk step writes dspark_src and its context pass reads it at the same level. */
    if (real) {
        m.work = real->work;
        if (m.dsp.on && real->dsp.on) m.dsp.Q = real->dsp.Q;
    }
    m.cmax = g.max_ctx / std::max<int64_t>(rmin, 1) + 1;
    index_runs(m);
    /* Keep the real number of index_score ops so every level declares the same
     * graph. index_runs already caps the plane at min(max_tok, real->irows):
     * no run can score more rows than the step has. */
    if (real) m.iparts = real->iparts;
    {
        int cut = -1;
        const bool ok = ced_shape_gate(m.c, &cut);
        m.ced_cut = ok ? cut : -1;
        /* Every rank must participate in attention so collective order and payloads match. */
        m.ced = m.ced_cut > 0 && m.aw == m.g.world;
    }
    DS_TRY(buffers(b, m));
    m.cvec = ctx->cvec;
    m.cv_on = HcProject::declare_mask(b, nm.f("projection_on"), g, m.cvec);
    /* The fold and the writer sit in the trunk only. The DSpark drafter's stages would draft from
     * unfolded streams (GLP's reference reader folds them too), so the two are not served together;
     * `num-speculative-tokens: 0` serves the vector. */
    if (m.cv_on && m.dsp.on) {
        fprintf(stderr, "radiance: deepseek41: a GLP control vector is not served beside the DSpark "
                        "drafter, whose stages it does not fold; set num-speculative-tokens: 0\n");
        return RAD_E_UNSUPPORTED;
    }
    /* The drafter's source rows, one hc-mean row a target layer, written by the trunk step. */
    if (m.dsp.on && !m.zero &&
        !(m.dsp.src = decl_b(b, nm.f("dspark_src"), RAD_BF16, { g.max_tok, (int64_t)m.dsp.taps.size() * c.n_embd })))
        return RAD_E_INVAL;

    const int64_t T = g.max_tok, D = c.n_embd;
    /* The vocabulary is split over the ranks (shard_extent): the lookup gives zeros outside this
     * rank's rows and an all-reduce completes it; the head's logits stay sharded for the sampler. */
    const int64_t v0 = g.vocab_off, v1 = g.vocab_off + g.n_vocab;
    m.token = lw(b, m, nm.f("token_embd.weight"), g.n_vocab, D, grp_model(), RAD_SHARD_ROW, v0, v1,
                 false, RAD_ACCESS_VOCAB);
    m.head = lw(b, m, nm.f("output.weight"), g.n_vocab, D, grp_model(), RAD_SHARD_ROW, v0, v1, false,
                RAD_ACCESS_VOCAB);
    if (!m.token || !m.head) return RAD_E_INVAL;
    m.final_gain = wt(b, nm.f("output_norm.weight"), RAD_F32, { D }, grp_model());
    /* A GGUF's table in llama.cpp's blocks is gathered from them (embed_lookup_ggml). */
    const auto tt = m.wty.find(m.token);
    if (tt != m.wty.end())
        m.embed = op(b, "embed_lookup_ggml",
                     { RAD_RANGE("M", 1, T), RAD_INT("n_embd", D), RAD_INT("n_vocab", g.n_vocab),
                       RAD_STR("type", tt->second), RAD_STR("dtype", "bf16"),
                       RAD_INT("vocab_offset", g.vocab_off) },
                     { m.token }, {}, { m.xcol });
    else
        m.embed = op(b, "embed_lookup",
                     { RAD_RANGE("M", 1, T), RAD_INT("n_embd", D), RAD_INT("n_vocab", g.n_vocab),
                       RAD_STR("dtype", "bf16"), RAD_INT("vocab_offset", g.vocab_off) },
                     { m.token }, {}, { m.xcol });
    /* The encoder's rows overwrite the lookup before its reduction, so the all-reduce counts
     * each image row once (rank 0 holds them, the others zeros). */
    if (m.vl) RAD_ARCH_TRY(m.mrows.declare(b, T, D, m.xcol));
    if (g.world > 1)
        m.embed_ar = op(b, "all_reduce",
                        { RAD_INT("world_size", g.world), RAD_RANGE("numel", D, T * D),
                          RAD_STR("dtype", "bf16"), RAD_INT("exact", 1) },
                        {}, { m.xcol }, { m.xcol });
    m.expand = op(b, "cast",
                  { RAD_RANGE("M", 1, T), RAD_INT("n", D), RAD_STR("from", "bf16"),
                    RAD_STR("to", "bf16") },
                  {}, { m.xcol }, { m.h0 });
    /* Layer 0's attention collapses with one-hot gates: stream 0. */
    m.pre0 = op(b, "fill", { RAD_RANGE("M", 1, T), RAD_INT("n", c.hc), RAD_STR("dtype", "f32"),
                             RAD_F64("value", 0.0) },
                {}, {}, { m.pre_f });
    m.pre1 = op(b, "fill", { RAD_RANGE("M", 1, T), RAD_INT("n", 1), RAD_STR("dtype", "f32"),
                             RAD_F64("value", 1.0) },
                {}, {}, { m.pre_f });
    /* Every layer's shared arm reads the same ones plane and nothing else writes it, so one
     * fill serves the step (MoeQ::Config::shared_one_external). A rank without shared width has
     * no arm. */
    if ((m.trim & kTrimOnes) && g.n_ff > 0)
        m.shared_one = op(b, "fill", { RAD_RANGE("M", 1, T), RAD_INT("n", 1),
                                       RAD_STR("dtype", g.dtype), RAD_F64("value", 1.0) },
                          {}, {}, { m.mw.sgate });
    if (!m.zero) {
        m.rope_a = op(b, "rope_table",
                      { RAD_RANGE("M", 1, T), RAD_INT("rot", c.rope), RAD_F64("theta", c.theta),
                        RAD_F64("scale", 1.0), RAD_STR("dtype", "f32") },
                      {}, {}, { m.cs_a });
        m.rope_b_step = op(b, "rope_table",
                           { RAD_RANGE("M", 1, T), RAD_INT("rot", c.rope), RAD_F64("theta", c.comp_theta),
                             RAD_F64("scale", 1.0), RAD_STR("dtype", "f32"),
                             RAD_F64("yarn_factor", c.yarn_factor > 1.0 ? c.yarn_factor : 0.0),
                             RAD_F64("yarn_low", c.yarn_low), RAD_F64("yarn_high", c.yarn_high),
                             RAD_F64("yarn_magnitude", 1.0) },
                           {}, {}, { m.cs_b });
    }
    if (!c.ple.empty()) {
        m.tmap = wt(b, "deepseek41.engram.token_map", RAD_I32, { c.n_vocab }, grp_model());
        /* Bf16, or a single-level affine encoding (codes, a scale per group, an optional
         * codebook: a GGUF's IQ4_NL, Q8_0, Q4_0, or the 1214 release's E4M3 codes with an e8m0
         * scale per 32) read in place from its stored planes, since the table (103 GiB in
         * DeepSeek-V4.1-Flash-1017) is too large to relayout or copy; it stays on whatever tier
         * holds the container's bytes. */
        const char* tn = nm.f("per_layer_token_embd.weight");
        if (m.release) {
            /* Every Engram layer's table, joined in layer order (the GGUF's one table). */
            for (size_t i = 0; i < c.ple.size(); i += 8) {
                std::vector<const char*> parts;
                for (size_t k = i; k < c.ple.size() && k < i + 8; ++k)
                    parts.push_back(nm.ckpt("layers.%lld.engram.embed.weight", (long long)c.ple[k]));
                RadNameMap mp = map_base(tn, RAD_MAP_CONCAT);
                for (const char* p : parts) mp.src[mp.n_src++] = p;
                DS_TRY(rad_decl_name_map(b, &mp));
            }
        } else {
            DS_TRY(map_copy(b, tn, tn));
        }
        RadEncoding te{};
        const bool known = weight_enc(b, tn, &te);
        if (!known || (rad_enc_is(&te, "plain") && te.n_planes == 1)) {
            m.ple_table = decl_w(b, tn, RAD_BF16, { c.ple_rows, c.ple_dim }, RAD_ACCESS_VOCAB,
                                 RAD_SHARD_NONE, grp_model());
            if (!m.ple_table) return RAD_E_INVAL;
        } else {
            const RadEncPlane* cp = rad_enc_plane(&te, "codes");
            const RadEncPlane* sp = rad_enc_plane(&te, "scale");
            const RadEncPlane* tp = rad_enc_plane(&te, "table");
            const int64_t G = sp ? sp->block[1] : 0;
            if (!rad_enc_is(&te, "affine") || te.transform[0] || !cp || !sp || cp->block[0] != 1 ||
                cp->block[1] != 1 || sp->block[0] != 1 || G <= 0 || c.ple_dim % G ||
                te.n_planes != 2 + (tp ? 1 : 0)) {
                char en[256];
                rad_enc_format(&te, en, sizeof en);
                fprintf(stderr, "radiance: deepseek41: the Engram table is %s; it is read as bf16 or "
                                "as codes with one scale per group of a row and an optional "
                                "codebook\n", en);
                return RAD_E_DTYPE;
            }
            m.ple_group = G;
            m.ple_codes = decl_view(b, tn, nullptr, "codes", cp->dtype, { c.ple_rows, c.ple_dim },
                                    RAD_ACCESS_VOCAB, RAD_SHARD_NONE, grp_model());
            m.ple_scale = decl_view(b, nm.f("per_layer_token_embd.scale"), tn, "scale", sp->dtype,
                                    { c.ple_rows, c.ple_dim / G }, RAD_ACCESS_VOCAB, RAD_SHARD_NONE,
                                    grp_model());
            if (tp)
                m.ple_tab = decl_view(b, nm.f("per_layer_token_embd.table"), tn, "table", tp->dtype,
                                      { tp->extent[0], tp->extent[1] }, RAD_ACCESS_PER_TOKEN,
                                      RAD_SHARD_NONE, grp_model());
            if (!m.ple_codes || !m.ple_scale || (tp && !m.ple_tab)) return RAD_E_INVAL;
        }
        m.tok_map = op(b, "token_map", { RAD_RANGE("M", 1, T), RAD_INT("n_vocab", c.n_vocab) },
                       { m.tmap }, {}, { m.ctok });
    }
    m.layers.resize((size_t)c.n_layer);
    if (ctx->calib_dir && ctx->calib_dir[0]) {
        m.calib_lo = ctx->calib_layer_lo;
        m.calib_hi = ctx->calib_layer_hi > ctx->calib_layer_lo ? ctx->calib_layer_hi : (int)c.n_layer;
    }
    for (int l = 0; l < c.n_layer; ++l) DS_TRY(layer(b, m, m.layers[(size_t)l], l));
    /* A layer whose next consumer declared the fused form can hand it the sum. The MoE block
     * skips its own all-reduce only while the step is inside that form's row cap, so a wide
     * prefill still reduces on its own and the plain post_collapse_norm runs. */
    if (ar_pcn_world(m)) {
        for (size_t i = 0; i + 1 < m.layers.size(); ++i) {
            if (!m.layers[i + 1].ar_pcn_a) continue;
            m.layers[i].moe.ar_out = true;
            m.layers[i].moe.ar_out_rows = kArPcnMaxRows;
        }
    }
    m.pcn_fin = post_collapse_norm(b, m, T, m.final_gain, m.act.x, m.h1, m.h0, m.pre_f, m.xcol,
                                   m.final_hidden);
    /* A steered step collapses the last fold's streams again, as cv_cn does (pcn_fin read them
     * before it). */
    const bool fin_redo = m.cv_on && HcProject::layer_active(m.cvec, c.n_layer - 1);
    if (!m.pcn_fin || fin_redo)
        m.cn_fin = collapse_norm(b, m, T, m.final_gain, m.h0, m.pre_f, m.xcol, m.final_hidden);
    if ((!m.pcn_fin || fin_redo) && !m.cn_fin) {
        m.contract = op(b, "mhc_collapse",
                        { RAD_RANGE("M", 1, T), RAD_INT("n", D), RAD_INT("hc", c.hc), RAD_STR("dtype", "bf16") },
                        {}, { m.h0, m.pre_f }, { m.xcol });
        m.fnorm = rmsnorm(b, m, T, m.final_gain, D, m.xcol, m.final_hidden);
    }
    m.gather = op(b, "gather_rows",
                  { RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n", D), RAD_STR("dtype", "bf16") },
                  {}, { m.final_hidden }, { m.logit_input });
    m.head_op = logits_head(b, m, g.max_logit_rows, m.logit_input, m.logits, "head_bf16", m.head_bf16, m.head_cast);
    if (!m.head_op) return RAD_E_INVAL;
    /* When every rank runs attention (no attention-zero ranks), every paged KV group holds
     * identical n_head_kv=1 rows across all ranks; mark them replicated so the host tier keeps one
     * copy per slot instead of world copies. */
    if (m.aw == g.world && g.world > 1) {
        if (m.win) DS_TRY(rad_kv_group_replicated(b, m.win));
        for (const auto& kv : m.comp)
            if (kv.second) DS_TRY(rad_kv_group_replicated(b, kv.second));
        for (const auto& kv : m.index)
            if (kv.second) DS_TRY(rad_kv_group_replicated(b, kv.second));
    }
    /* The drafter after everything the trunk step issues (llama_fp8's rule: declaration order is
     * liveness, and its passes run behind the step). */
    if (m.dsp.on) DS_TRY(dsp_declare(b, m, ctx));
    plan_query_pairs(m);
    /* The vision tower last: its blocks are separate movement units after every language and
     * DSpark draft layer. */
    DS_TRY(m.vis.declare(b, meta, ctx, nm, c.n_embd,
                         (int)c.n_layer + (m.dsp.on ? m.dsp.n_stage : 0)));
    rad_note(b, "DeepSeek-V4.1: %lld layers, hc %lld, window %lld, %zu kv sources, %zu index "
                "sources, %lld experts top-%lld, Engram at %zu layers",
             (long long)c.n_layer, (long long)c.hc, (long long)c.window, c.kv_src.size(),
             c.idx_src.size(), (long long)c.n_expert, (long long)c.top_k, c.ple.size());
    if (m.lat_kvf)
        rad_note(b, "KV cache fp8: the compressed latent (E4M3, an E4M3 scale a 16) and the index keys "
                    "(E4M3, a power-of-two scale a 32) as exact entries; the window and the compressor's "
                    "tail stay bf16 / f32");
    if (g.world > 1 && m.ne_rank * g.world != c.n_expert)
        rad_note(b, "routed experts split unevenly (expert-split): rank %d holds %lld of %lld a layer, from %lld",
                 g.rank, (long long)m.ne_rank, (long long)c.n_expert, (long long)m.ne_base);
    return RAD_OK;
}

/* ------------------------------------------------------------------ step */
/* The drafter's context pass (draft_pass < 0): the trunk step's rows, in order. */
static void dsp_context(RadCtx* x, Model& m, const RadBatch* batch) {
    const auto& d = m.dsp;
    const auto& g = m.g;
    const int64_t T = batch->n_tok, hd = m.c.head_dim;
    if (T <= 0 || m.zero) return;   /* an attention-zero rank keeps no keys (its cache is zeroed) */
    const auto* kb = kv_batch(batch, d.kv);
    if (!kb || !kb->slot_mapping) {
        rad_step_fail(x, "deepseek41: the DSpark cache has no slots on a context pass");
        return;
    }
    const RadOperand pos = praw(batch->positions, RAD_I32, T);
    RAD_ISSUE_N(x, d.c_tab, T, pos, brows(m.cs_a, g.max_ctx));
    lin_issue(x, m, d.c_fc, T, brows(d.src, T), d.fc, brows(d.c, T));
    RAD_ISSUE_N(x, d.c_norm, T, brows(d.c, T), RAD_W(d.main_norm), brows(d.cn, T));
    for (const auto& L : d.st) {
        lin_issue(x, m, L.d_kv, T, brows(d.cn, T), L.wkv, brows(d.ckv, T), L.reuse_context);
        if (L.d_kv_f)
            RAD_ISSUE_N(x, L.d_kv_f, T, brows(d.ckv, T), RAD_W(L.kv_norm), brows(d.ckvn, T),
                        brows(m.cs_a, g.max_ctx), pos);
        else {
            RAD_ISSUE_N(x, L.d_kvn, T, brows(d.ckv, T), RAD_W(L.kv_norm), brows(d.ckvn, T));
            RAD_ISSUE_N(x, L.d_kvrope, T, brows(d.ckvn, T), brows(m.cs_a, g.max_ctx), pos);
            if (L.d_kvq) RAD_ISSUE_N(x, L.d_kvq, T, brows(d.ckvn, T));
        }
        RAD_ISSUE_N(x, L.d_kvst, T, bcol(d.ckvn, 0, hd / 2, T), bcol(d.ckvn, hd / 2, hd / 2, T),
                    praw(kb->slot_mapping, RAD_I32, T), kv_cache(d.kv, L.l));
    }
}

/* The drafter's query pass (draft_pass > 0): `block` rows a drafting sequence, the anchor first. */
static void dsp_query(RadCtx* x, Model& m, const RadBatch* batch) {
    const auto& d = m.dsp;
    const auto& c = m.c;
    const auto& g = m.g;
    const int64_t T = batch->n_tok, S = batch->n_seq, D = c.n_embd;
    const int64_t HD = g.n_head * c.head_dim, hd = c.head_dim;
    if (T <= 0 || S <= 0) return;
    if (T != S * d.block || T > d.Q) {
        rad_step_fail(x, "deepseek41: a DSpark query pass staged at a block this drafter has no ops for");
        return;
    }
    if (d.propose && (batch->n_out != T || !batch->seq_ids)) {
        rad_step_fail(x, "deepseek41: coupled DSpark needs a whole block and a sequence ID per drafting row");
        return;
    }
    const RadOperand pos = praw(batch->positions, RAD_I32, T);
    const RadOperand cu = praw(batch->cu_seqlens, RAD_I32, S + 1);
    const auto* kb = kv_batch(batch, d.kv);
    if (!m.zero && (!kb || !kb->slot_mapping || !kb->block_table || !kb->seqused)) {
        rad_step_fail(x, "deepseek41: the DSpark cache has no block table on a query pass");
        return;
    }

    RAD_ISSUE_N(x, d.embed, T, praw(batch->token_ids, RAD_I32, T), RAD_W(m.token), brows(d.x, T));
    if (d.embed_ar) RAD_ISSUE_N(x, d.embed_ar, T * D, brows(d.x, T), RAD_NONE);
    for (int64_t i = 0; i < c.hc; ++i) RAD_ISSUE_N(x, d.expand, T, brows(d.x, T), bcol(d.h0, i * D, D, T));
    RAD_ISSUE_N(x, d.pre0, T, brows(d.pre_f, T));
    RAD_ISSUE_N(x, d.pre1, T, bcol(d.pre_f, 0, 1, T));
    if (!m.zero) RAD_ISSUE_N(x, d.q_tab, T, pos, brows(m.cs_a, g.max_ctx));
    RAD_ISSUE_N(x, d.poff_op, T, brows(d.poff, T));
    RAD_ISSUE_N(x, d.apos_op, T, pos, brows(d.poff, T), brows(d.apos, T));

    for (const auto& L : d.st) {
        RAD_ISSUE_N(x, L.mix_a, T, brows(d.h0, T), RAD_W(L.hc_a_fn), RAD_W(L.hc_a_scale), RAD_W(L.hc_a_base),
                    brows(d.pre_a, T), brows(d.post, T), brows(d.comb, T));
        if (L.cn_a)
            RAD_ISSUE_N(x, L.cn_a, T, brows(d.h0, T), brows(d.pre_f, T), brows(d.x, T),
                        RAD_W(L.attn_norm), brows(d.xn, T));
        else
            RAD_ISSUE_N(x, L.col_a, T, brows(d.h0, T), brows(d.pre_f, T), brows(d.x, T));
        if (m.zero) {
            RAD_ISSUE_N(x, L.attn_fill, T, brows(d.attn_out, T));
        } else {
            if (!L.cn_a) RAD_ISSUE_N(x, L.norm_a, T, brows(d.x, T), RAD_W(L.attn_norm), brows(d.xn, T));
            lin_issue(x, m, L.q_a, T, brows(d.xn, T), L.wq_a, brows(d.qr, T));
            issue_query_norm(x, m, L, T, d.qr, d.qrn);
            lin_issue(x, m, L.q_b, T, brows(d.qrn, T), L.wq_b, brows(d.q, T), L.qb_f != 0);
            RAD_ISSUE_N(x, L.q_rope, T, brows(d.q, T), brows(m.cs_a, g.max_ctx), pos);
            lin_issue(x, m, L.kv_g, T, brows(d.xn, T), L.wkv, brows(d.kv_, T), L.reuse_kv);
            if (L.kv_f)
                RAD_ISSUE_N(x, L.kv_f, T, brows(d.kv_, T), RAD_W(L.kv_norm), brows(d.kvn, T),
                            brows(m.cs_a, g.max_ctx), pos);
            else {
                RAD_ISSUE_N(x, L.kv_n, T, brows(d.kv_, T), RAD_W(L.kv_norm), brows(d.kvn, T));
                RAD_ISSUE_N(x, L.kv_rope, T, brows(d.kvn, T), brows(m.cs_a, g.max_ctx), pos);
                if (L.kv_q) RAD_ISSUE_N(x, L.kv_q, T, brows(d.kvn, T));
            }
            /* The block's keys past the committed end; the next context pass overwrites them. */
            RAD_ISSUE_N(x, L.kv_st, T, bcol(d.kvn, 0, hd / 2, T), bcol(d.kvn, hd / 2, hd / 2, T),
                        praw(kb->slot_mapping, RAD_I32, T), kv_cache(d.kv, L.l));
            RAD_ISSUE_N(x, L.attn, T, brows(d.q, T), kv_cache(d.kv, L.l),
                        praw2(kb->block_table, RAD_I32, S, kb->block_table_pitch), praw(kb->seqused, RAD_I32, S),
                        RAD_NONE, RAD_NONE, RAD_NONE, brows(d.apos, T), cu, RAD_W(L.sinks), brows(d.o, T));
            if (L.o_f)
                RAD_ISSUE_N(x, L.o_f, T, brows(d.o, T), brows(m.cs_a, g.max_ctx), pos);
            else {
                RAD_ISSUE_N(x, L.o_rope, T, brows(d.o, T), brows(m.cs_a, g.max_ctx), pos);
                if (L.o_q) RAD_ISSUE_N(x, L.o_q, T, brows(d.o, T));
            }
            const int64_t gd = HD / m.gr;
            issue_output_groups(x, m, L, T, gd, d.o, d.oa, d.oa_group);
            lin_issue(x, m, L.o_b, T, brows(d.oa, T), L.wo_b, brows(d.attn_out, T));
        }
        if (L.ar_attn) RAD_ISSUE_N(x, L.ar_attn, T * D, brows(d.attn_out, T), RAD_NONE);
        if (L.pcn_f) {
            RAD_ISSUE_N(x, L.pcn_f, T, brows(d.attn_out, T), brows(d.h0, T), brows(d.post, T),
                        brows(d.comb, T), brows(d.h1, T), brows(d.pre_a, T), brows(d.x, T),
                        RAD_W(L.ffn_norm), brows(d.act.x, T));
            if (d.ffn_q) RAD_ISSUE_N(x, d.ffn_q, T, brows(d.act.x, T), brows(d.act.q, T), brows(d.act.s, T));
            /* As in the trunk, mix_f reads only the residual stream and can overlap the
             * routed gate/up. Its gates must be ready for post_f. */
            struct Mix { const Dsp& d; const Layer& layer; int64_t rows; } args{d, L, T};
            MoeQ::Beside beside{};
            beside.arg = &args;
            beside.fn = [](RadCtx* ctx, void* arg) {
                const auto& p = *static_cast<const Mix*>(arg);
                const auto& l = p.layer;
                RAD_ISSUE_N(ctx, l.mix_f, p.rows, brows(p.d.h1, p.rows), RAD_W(l.hc_f_fn),
                            RAD_W(l.hc_f_scale), RAD_W(l.hc_f_base), brows(p.d.pre_f, p.rows),
                            brows(p.d.post, p.rows), brows(p.d.comb, p.rows));
            };
            L.moe.step(x, batch, beside);
        } else {
            RAD_ISSUE_N(x, L.post_a, T, brows(d.attn_out, T), brows(d.h0, T), brows(d.post, T), brows(d.comb, T),
                        brows(d.h1, T));
            RAD_ISSUE_N(x, L.mix_f, T, brows(d.h1, T), RAD_W(L.hc_f_fn), RAD_W(L.hc_f_scale), RAD_W(L.hc_f_base),
                        brows(d.pre_f, T), brows(d.post, T), brows(d.comb, T));
            if (L.cn_f)
                RAD_ISSUE_N(x, L.cn_f, T, brows(d.h1, T), brows(d.pre_a, T), brows(d.x, T),
                            RAD_W(L.ffn_norm), brows(d.act.x, T));
            else {
                RAD_ISSUE_N(x, L.col_f, T, brows(d.h1, T), brows(d.pre_a, T), brows(d.x, T));
                RAD_ISSUE_N(x, L.norm_f, T, brows(d.x, T), RAD_W(L.ffn_norm), brows(d.act.x, T));
            }
            if (d.ffn_q) RAD_ISSUE_N(x, d.ffn_q, T, brows(d.act.x, T), brows(d.act.q, T), brows(d.act.s, T));
            L.moe.step(x, batch);
        }
        RAD_ISSUE_N(x, L.post_f, T, brows(d.act.x, T), brows(d.h1, T), brows(d.post, T), brows(d.comb, T),
                    brows(d.h0, T));
    }

    if (d.cn_fin)
        RAD_ISSUE_N(x, d.cn_fin, T, brows(d.h0, T), brows(d.pre_f, T), brows(d.x, T),
                    RAD_W(d.norm), brows(d.fin, T));
    else {
        RAD_ISSUE_N(x, d.contract, T, brows(d.h0, T), brows(d.pre_f, T), brows(d.x, T));
        RAD_ISSUE_N(x, d.fnorm, T, brows(d.x, T), RAD_W(d.norm), brows(d.fin, T));
    }
    const int64_t N = batch->n_out;
    if (N <= 0) return;
    RAD_ISSUE_N(x, d.gather, N, brows(d.fin, T), praw(batch->out_ids, RAD_I32, N), brows(d.rows, N));
    issue_head(x, m, d.head, N, d.rows, d.logits, d.head_bf16, d.head_cast);
    /* The full-vocabulary walk when declared (dspark-walk) and the pass is whole blocks
     * of at most wseqs sequences; otherwise the top-K walk below. */
    if ((!d.wstep.empty() || d.wmarkov) && N == S * d.block && S <= d.wseqs) {
        const RadOperand anchor = praw(batch->token_ids, RAD_I32, T);
        if (d.wmarkov) {
            RAD_ISSUE_N(x, d.wmarkov, S, brows(d.logits, N), anchor, RAD_W(d.mk1), RAD_W(d.mk2), brows(d.wts, S),
                        brows(d.wtt, S), brows(d.tokens, S));
            return;
        }
        const int64_t WS = d.wseqs, KC = ds41walk::keys_cols(), GW = ds41walk::gath_cols(g.world);
        const int64_t KR = ds41walk::plane_rows(d.block, WS);
        RAD_ISSUE_N(x, d.wfill, KR, brows(d.wkeys, KR));
        for (int64_t l = 0; l < d.block; ++l) {
            const int64_t r0 = ds41walk::step_row(l, WS);
            RAD_ISSUE_N(x, d.wstep[(size_t)l], S, brows(d.logits, N), anchor,
                        l ? brow_slice(d.wgath, ds41walk::step_row(l - 1, WS), S, GW) : RAD_NONE, RAD_W(d.mk1),
                        RAD_W(d.mk2), brow_slice(d.wkeys, r0, S, KC), brows(d.tokens, S));
            RAD_ISSUE(x, d.wag, brow_slice(d.wkeys, r0, S, KC), brow_slice(d.wgath, r0, S, GW));
        }
        RAD_ISSUE_N(x, d.wstep[(size_t)d.block], S, brows(d.logits, N), anchor,
                    brow_slice(d.wgath, ds41walk::step_row(d.block - 1, WS), S, GW), RAD_W(d.mk1), RAD_W(d.mk2),
                    RAD_NONE, brows(d.tokens, S));
        return;
    }
    if (d.merge) {
        RAD_ISSUE_N(x, d.topk, N, brows(d.logits, N), brows(d.cand_, N), brows(d.unary, N), brows(d.pairs, N));
        RAD_ISSUE(x, d.pgather, brows(d.pairs, N), brows(d.gath, N));
        RAD_ISSUE_N(x, d.merge, N, brows(d.gath, N), brows(d.cand_, N), brows(d.unary, N));
    } else {
        RAD_ISSUE_N(x, d.topk, N, brows(d.logits, N), brows(d.cand_, N), brows(d.unary, N), RAD_NONE);
    }
    RAD_ISSUE_N(x, d.select, S, brows(d.cand_, N), brows(d.unary, N), RAD_NONE, praw(batch->token_ids, RAD_I32, T),
                RAD_W(d.mk1), RAD_W(d.mk2), brows(d.tokens, S));
    if (d.propose)
        RAD_ISSUE_N(x, d.propose, S, brows(d.cand_, N), brows(d.unary, N), RAD_NONE,
                    praw(batch->token_ids, RAD_I32, T), RAD_W(d.mk1), RAD_W(d.mk2),
                    praw(batch->seq_ids, RAD_I32, S), brows(d.draws, S), brows(d.tokens, S), RAD_B(d.state));
}

/* The ffn connection's mix, issued by the MoE block behind its routed gate_up (MoeQ::Beside). */
struct MixBeside {
    const Layer* L;
    const Model* m;
    int64_t T;
};
static void mix_f_beside(RadCtx* x, void* a) {
    const MixBeside& p = *(const MixBeside*)a;
    const Layer& L = *p.L;
    const Model& m = *p.m;
    const int64_t T = p.T;
    RAD_ISSUE_N(x, L.mix_f, T, brows(m.h1, T), RAD_W(L.hc_f_fn), RAD_W(L.hc_f_scale),
                RAD_W(L.hc_f_base), brows(m.pre_f, T), brows(m.post, T), brows(m.comb, T));
}

/* CED band depth and block-aligned first row. Each decoder layer reaches one sliding window back,
 * so exact continuation requires `(n_layers - cut) * window + max_spec` rows rounded up to a
 * whole window block boundary at R0c. */
struct CedBandGeom {
    int64_t band_rows = 0, R0c = 0, ced_tail = 0;
};

static CedBandGeom ced_band_geom(int64_t n_tok, int64_t n_layers, int64_t cut, int64_t window,
                                 int64_t max_spec, int64_t bs_w) {
    CedBandGeom b;
    const int64_t spec = max_spec > 0 ? max_spec : 0;
    b.band_rows = std::max<int64_t>(window + spec, (n_layers - cut) * window + spec);
    const int64_t bs = bs_w > 1 ? bs_w : 16;
    b.R0c = n_tok > b.band_rows ? ((n_tok - b.band_rows) / bs) * bs : 0;
    b.ced_tail = n_tok - b.R0c;
    return b;
}

/* Validate and compute the window block-table shift for the CED decoder band. The window table is
 * rebased at the sequence's first held block, so the band's first row sits `used - ced_tail`
 * positions into the row. Refuse the split when the host mirror is absent, the span is not
 * block-aligned, or the shifted table would exceed `block_table_pitch`. */
static bool ced_wskip(const RadKVGroupBatch* wb, int64_t n_tok, int64_t ced_tail, int64_t bs_w,
                      int64_t* wskip_out) {
    if (wskip_out) *wskip_out = 0;
    if (!wb || !wb->block_table || !wb->seqused_h || bs_w <= 0) return false;
    const int64_t used = (int64_t)wb->seqused_h[0];
    if (used < n_tok || used < ced_tail) return false;
    const int64_t span = used - ced_tail;
    if (span < 0 || span % bs_w != 0) return false;
    const int64_t wskip = span / bs_w;
    const int64_t blocks = (ced_tail + bs_w - 1) / bs_w;
    if (wskip < 0 || blocks < 0) return false;
    if (wb->block_table_pitch < 0 || wskip + blocks > wb->block_table_pitch) return false;
    if (wskip_out) *wskip_out = wskip;
    return true;
}

/* DSpark taps above the cut are written only over the decoder band; ensure the band covers the
 * drafter's trailing context window so no unread tap slot is read by the drafter. */
static bool ced_taps_safe(const Dsp& d, int ced_cut, int64_t ced_tail, int64_t window) {
    if (!d.on) return true;
    bool above = false;
    for (int64_t t : d.taps) above = above || t > ced_cut;
    return !above || ced_tail >= window;
}

/* Exact gate deciding whether a step runs the two-pass CED prefill split. Shared between step()
 * and pass_key(): a split step writes its band bounds via async H2D copies outside the op graph
 * and must run live (pass_key == 0). Requiring single-sequence pure prefill with `n_out <= 1` and
 * `!score_only` ensures any sampled row is the sequence's final token (`T - 1 >= R0`). Requiring
 * `R0c >= ced_tail` keeps the in-place staging copies `[R0, R0 + ced_tail) -> [0, ced_tail)`
 * disjoint. */
static bool ced_split_gate(const Model& m, const RadBatch* batch, const RadKVGroupBatch* wb,
                           CedBandGeom* geom_out, int64_t* wskip_out) {
    const auto& c = m.c;
    const auto& g = m.g;
    const int64_t T = batch ? batch->n_tok : 0;
    const int64_t n_issue = (int64_t)m.layers.size();
    const int64_t bs_w = m.win_bs > 1 ? m.win_bs : 16;
    const CedBandGeom bg = ced_band_geom(T, n_issue, m.ced_cut, c.window, g.max_spec, bs_w);
    if (geom_out) *geom_out = bg;
    if (wskip_out) *wskip_out = 0;
    if (!batch) return false;
    int64_t wskip = 0;
    const bool ok = m.ced && m.ced_cut > 0 && m.aw == g.world && !m.zero &&
                    batch->draft_pass == 0 && !batch->enc &&
                    batch->phase == RAD_PHASE_PREFILL &&
                    batch->n_seq_decode == 0 && batch->n_seq == 1 && batch->n_spec <= 0 &&
                    !batch->n_bidi && !batch->score_only && !batch->n_checkpoints &&
                    !batch->control_vector && batch->n_out <= 1 &&
                    bg.R0c >= bg.band_rows && bg.R0c >= bg.ced_tail &&
                    wb && wb->slot_mapping &&
                    ced_wskip(wb, T, bg.ced_tail, bs_w, &wskip) &&
                    ced_taps_safe(m.dsp, m.ced_cut, bg.ced_tail,
                                  c.window + m.dsp.block + (g.max_spec > 0 ? g.max_spec : 0));
    if (ok && wskip_out) *wskip_out = wskip;
    return ok;
}

/* Upload the decoder band's {0, rows} cu_seqlens and window `used` on the step stream from an
 * immutable pinned host triplet cached per distinct row count. */
static const int32_t* ced_bounds(RadCtx* x, Model& m, int64_t rows) {
    if (!m.ced_cu || !m.ced_used) return nullptr;
    int32_t* h = nullptr;
    const auto it = m.ced_bounds_h.find(rows);
    if (it != m.ced_bounds_h.end()) {
        h = it->second;
    } else {
        h = (int32_t*)rad_dev_alloc(4 * (int64_t)sizeof(int32_t), RAD_MEM_HOST_PINNED);
        if (!h) {
            std::fprintf(stderr, "radiance: deepseek41: no pinned host memory for the CED band's "
                                 "window bounds (rows=%lld)\n", (long long)rows);
            return nullptr;
        }
        h[0] = 0;
        h[1] = (int32_t)rows;
        h[2] = (int32_t)rows;
        m.ced_bounds_h.emplace(rows, h);
    }
    int32_t* d = (int32_t*)rad_buf_ptr(x, m.ced_cu);
    int32_t* u = (int32_t*)rad_buf_ptr(x, m.ced_used);
    if (!d || !u ||
        rad_memcpy_async(d, h, 2 * (int64_t)sizeof(int32_t), rad_stream(x)) != RAD_OK ||
        rad_memcpy_async(u, h + 2, (int64_t)sizeof(int32_t), rad_stream(x)) != RAD_OK)
        return nullptr;
    return d;
}

static void step(RadCtx* x, const RadBatch* batch) {
    auto& m = *models[rad_rank(x)];
    /* A drafter pass: the sign gives the kind (rad_runtime.h); zero is a trunk step. */
    if (batch->draft_pass != 0) {
        if (!m.dsp.on) {
            rad_step_fail(x, "deepseek41: a drafter pass and no DSpark drafter is declared (the checkpoint "
                             "carries none, or declare ran at max_spec 0)");
            return;
        }
        if (batch->draft_pass > 0) dsp_query(x, m, batch);
        else dsp_context(x, m, batch);
        return;
    }
    /* An encoder pass: one image's patches through the tower, no text tokens and no KV. */
    if (batch->enc) {
        if (!m.vis.on) {
            rad_step_fail(x, "deepseek41: an encoder pass and no vision tower is declared (the "
                             "container carries no vision_config, or declare ran at max_enc_patches 0)");
            return;
        }
        m.vis.step(x, batch);
        return;
    }
    const auto& c = m.c;
    const auto& g = m.g;
    const int64_t T_full = batch->n_tok, S = batch->n_seq, D = c.n_embd;
    const int64_t HD = g.n_head * c.head_dim, hd = c.head_dim;
    const RadOperand pos_full = praw(batch->positions, RAD_I32, T_full);
    const RadOperand cu_full = praw(batch->cu_seqlens, RAD_I32, S + 1);
    const auto* wb = kv_batch(batch, m.win);
    /* Some row takes the control vector: the steered ops are issued, and the rows whose switch is
     * 0 come through them unchanged. Otherwise the step is the one without a vector. */
    const bool steer = m.cv_on && (batch->control_vector & 1);
    bool fin_redo = false;
    if (!wb || !wb->block_table || !wb->slot_mapping) {
        rad_step_fail(x, "deepseek41: the window group has no block table");
        return;
    }
    const RadOperand wbt_full = praw2(wb->block_table, RAD_I32, S, wb->block_table_pitch);
    /* The window group's table is rebased at the sequence's first held block; its seqused counts
     * from there, and attn_sparse_sink recovers the base from it (docs/OPS.md). */
    const RadOperand wused_full = praw(wb->seqused, RAD_I32, S);

    RAD_ISSUE_N(x, m.embed, T_full, praw(batch->token_ids, RAD_I32, T_full), RAD_W(m.token),
                brows(m.xcol, T_full));
    m.mrows.step(x, batch, m.xcol, T_full);
    if (m.embed_ar) RAD_ISSUE_N(x, m.embed_ar, T_full * D, brows(m.xcol, T_full), RAD_NONE);
    for (int64_t i = 0; i < c.hc; ++i)
        RAD_ISSUE_N(x, m.expand, T_full, brows(m.xcol, T_full), bcol(m.h0, i * D, D, T_full));
    RAD_ISSUE_N(x, m.pre0, T_full, brows(m.pre_f, T_full));
    RAD_ISSUE_N(x, m.pre1, T_full, bcol(m.pre_f, 0, 1, T_full));
    if (m.shared_one) RAD_ISSUE_N(x, m.shared_one, T_full, brows(m.mw.sgate, T_full));
    if (!m.zero) {
        RAD_ISSUE_N(x, m.rope_a, T_full, pos_full, brows(m.cs_a, g.max_ctx));
        RAD_ISSUE_N(x, m.rope_b_step, T_full, pos_full, brows(m.cs_b, g.max_ctx));
    }
    if (m.tok_map)
        RAD_ISSUE_N(x, m.tok_map, T_full, praw(batch->token_ids, RAD_I32, T_full), RAD_W(m.tmap),
                    brows(m.ctok, T_full));

    /* The Engram's row ids are a function of the batch's tokens alone (token_map, each Engram
     * layer's token history), never of an activation, so every Engram layer's ngram_ids is issued
     * here, before the first block, each into its own host buffer (rad_block_ple.h's ids() does
     * the same). A host-site gather (the table on the disk or RAM tier) joins on the last device
     * op that touched the host arena: these few ops, or the previous Engram layer's copy of its
     * rows. It then reads its rows while the device runs the blocks the host has already issued;
     * ngram_ids issued at its own layer (or device-domain rows) would make the device drain before
     * every gather and idle through it. */
    for (auto& L : m.layers) {
        if (!L.e_ids) continue;
        const int l = L.l;
        const auto* tk = kv_batch(batch, m.tok);
        const int32_t* tk_idx = tk ? tk->state_index : nullptr;
        int64_t Dn = 0, DT = 0;
        batch_split(batch, &Dn, &DT);
        const int64_t P = S - Dn;
        if (Dn > 0)
            RAD_ISSUE_N(x, L.e_ids, DT, brows(m.ctok, DT), kv_cache(m.tok, l),
                        praw(batch->cu_seqlens, RAD_I32, Dn + 1), RAD_W(L.e_mult),
                        RAD_W(L.e_vsz), RAD_W(L.e_off), praw(tk_idx, RAD_I32, Dn),
                        praw(batch->ctx_lens, RAD_I32, Dn),
                        praw(batch->num_accepted, RAD_I32, Dn), brows(L.ids, DT), RAD_NONE);
        if (P > 0)
            RAD_ISSUE_N(x, L.e_ids, T_full, brows(m.ctok, T_full), kv_cache(m.tok, l),
                        praw(batch->cu_seqlens + Dn, RAD_I32, P + 1), RAD_W(L.e_mult),
                        RAD_W(L.e_vsz), RAD_W(L.e_off),
                        praw(tk_idx ? tk_idx + Dn : nullptr, RAD_I32, P),
                        praw(batch->ctx_lens + Dn, RAD_I32, P), RAD_NONE, brows(L.ids, T_full),
                        RAD_NONE);
    }

    /* Causal encoder-decoder prefill split: when ced_split_gate admits the batch, pass 0 runs the
     * encoder layers (0..ced_cut - 1) and the cut layer's KV-producing duty over all T_full rows,
     * then pass 1 stages the trailing band [R0, R0 + ced_tail) to [0, ced_tail) and runs the cut
     * and decoder layers (ced_cut..n_layer - 1) over that band only. Non-CED steps run one pass
     * over all layers at T_full. */
    const int64_t n_issue = (int64_t)m.layers.size();
    CedBandGeom bg{};
    int64_t wskip_ced = 0;
    const bool ced = ced_split_gate(m, batch, wb, &bg, &wskip_ced);
    const int64_t R0 = ced ? bg.R0c : 0;
    const int64_t ced_tail = ced ? bg.ced_tail : T_full;
    const int32_t* ced_cu = nullptr;
    if (ced) {
        ced_cu = ced_bounds(x, m, ced_tail);
        if (!ced_cu) {
            rad_step_fail(x, "deepseek41: the CED band's window bounds could not be put on the card "
                             "(no pinned host memory, or the copy failed)");
            return;
        }
    }

    for (int pass = 0, np = ced ? 2 : 1; pass < np; ++pass) {
        const bool band = ced && pass == 1;
        const int64_t T = band ? ced_tail : T_full;
        const int64_t Rb = band ? R0 : 0;
        const RadOperand pos = band ? praw(batch->positions + R0, RAD_I32, T) : pos_full;
        const RadOperand cu = band ? praw(ced_cu, RAD_I32, 2) : cu_full;
        const RadOperand wslot = praw(wb->slot_mapping + Rb, RAD_I32, T);
        const RadOperand wbt = band
            ? praw2(wb->block_table + wskip_ced, RAD_I32, S, wb->block_table_pitch - wskip_ced)
            : wbt_full;
        const RadOperand wused = band
            ? praw((const int32_t*)rad_buf_ptr(x, m.ced_used), RAD_I32, S)
            : wused_full;
        if (band) {
            RAD_ISSUE_N(x, m.ced_h_in, T, brow_slice(m.h0, R0, T, c.hc * D), brows(m.h0, T));
            RAD_ISSUE_N(x, m.ced_p_in, T, brow_slice(m.pre_f, R0, T, c.hc), brows(m.pre_f, T));
        }
        const int64_t li_begin = band ? (int64_t)m.ced_cut : 0;
        const int64_t li_end = band ? n_issue : (ced ? (int64_t)m.ced_cut + 1 : n_issue);
        for (int64_t li = li_begin; li < li_end; ++li) {
            Layer& L = m.layers[(size_t)li];
            const int l = L.l;
            const int64_t r = L.r;
            /* At the CED cut layer: pass 0 runs only the KV/compressor/indexer producers over all
             * rows; pass 1 skips re-writing those compressed/index entries and runs attention and
             * MoE over the staged band. */
            const bool kvonly = ced && !band && l == m.ced_cut;
            const bool srcw = L.src && !band;
            const bool idxw = band && L.src;
            if (L.e_ids) {
                const int64_t H = c.ple_heads;
                /* T rows of operands; the gather's band is T * H, one table row per head per token,
                 * read through the ids and rows as flat (rad_block_ple.h does the same). */
                if (m.ple_group > 0)
                    RAD_ISSUE_N(x, L.e_emb, T * H, brows(L.ids, T), RAD_W(m.ple_codes), RAD_W(m.ple_scale),
                                m.ple_tab ? RAD_W(m.ple_tab) : RAD_NONE, brows(m.emb, T));
                else
                    RAD_ISSUE_N(x, L.e_emb, T * H, brows(L.ids, T), RAD_W(m.ple_table), brows(m.emb, T));
                RAD_ISSUE_N(x, L.e_copy, T, brows(m.emb, T), brows(m.embd, T));
                if (L.e_gath && T == 1) {
                    lin_issue(x, m, L.e_gemm1, 1, brows(m.embd, 1), L.e_kv_rows,
                              m.e_n < m.e_cols ? bcol(m.ekv_part, 0, m.e_n, 1) : brows(m.ekv_part, 1));
                    RAD_ISSUE_N(x, L.e_gath, m.e_cols, brows(m.ekv_part, 1), brows(m.ekv, 1));
                } else {
                    lin_issue(x, m, L.e_gemm, T, brows(m.embd, T), L.e_kv,
                              m.e_cols ? bcol(m.ekv, 0, (c.hc + 1) * D, T) : brows(m.ekv, T));
                }
                /* Image-span rows shut the Engram gate (model.py: engram_mask = ~image_mask). */
                if (batch->vl_mask)
                    RAD_ISSUE_N(x, L.e_gate_op, T, brows(m.h0, T), bcol(m.ekv, 0, c.hc * D, T),
                                bcol(m.ekv, c.hc * D, D, T), RAD_W(L.e_gate), brows(m.h1, T),
                                praw(batch->vl_mask, RAD_I32, T));
                else
                    RAD_ISSUE_N(x, L.e_gate_op, T, brows(m.h0, T), bcol(m.ekv, 0, c.hc * D, T),
                                bcol(m.ekv, c.hc * D, D, T), RAD_W(L.e_gate), brows(m.h1, T));
                RAD_ISSUE_N(x, L.e_back, T, brows(m.h1, T), brows(m.h0, T));
            }
            if (L.tap && !(band && l == m.ced_cut))
                RAD_ISSUE_N(x, L.tap, T, brows(m.h0, T),
                            band ? bcol_at(m.dsp.src, R0, (int64_t)m.dsp.taps.size() * D,
                                           L.tap_col * D, D, T)
                                 : bcol(m.dsp.src, L.tap_col * D, D, T));
            /* Issue order of the connections' mixes (Ctx::haz_mark: a recorded pass leaves a dispatch
             * unordered when it touches nothing in flight). Each connection's collapse reads the gates
             * the previous connection's mix wrote, never what its own mix writes, and nothing reads a
             * mix's output before the next mhc_post. So, same kernels on the same operands:
             * - the collapse goes first. Where it is its own op (no fused mhc_post before it: the
             *   first layer, after an Engram block, the attention-zero rank) the mix's second launch,
             *   ordered anyway, is then the barrier the norm needs;
             * - on an attention rank the attention mix goes between the output projection's groups
             *   and attn_output_b, where its launches overlap those GEMVs instead of running nearly
             *   alone at the layer's start; on the attention-zero rank it follows the collapse. */
            const bool late = !m.zero;
            const auto mix_a = [&] {
                RAD_ISSUE_N(x, L.mix_a, T, brows(m.h0, T), RAD_W(L.hc_a_fn), RAD_W(L.hc_a_scale),
                            RAD_W(L.hc_a_base), brows(m.pre_a, T), brows(m.post, T), brows(m.comb, T));
            };
            const bool need_col_a = !L.pcn_a || (band && l == m.ced_cut);
            const auto col_a = [&] {
                if (L.cn_a && need_col_a)
                    RAD_ISSUE_N(x, L.cn_a, T, brows(m.h0, T), brows(m.pre_f, T), brows(m.xcol, T),
                                RAD_W(L.attn_norm), brows(m.xn, T));
                /* 0 under pcn_a: issued for the previous post_f. The attention-zero rank's fused
                 * form (three ranks, opted in) has collapsed already on the steps that took it. */
                else if (L.col_a && need_col_a && !(m.zero && L.ar_pcn_a && T <= kArPcnMaxRows))
                    RAD_ISSUE_N(x, L.col_a, T, brows(m.h0, T), brows(m.pre_f, T), brows(m.xcol, T));
            };
            /* A step of one gather, at any height and phase: rank k scores and selects runs
             * [k rk, (k + 1) rk) of rR rows, the last ones short or empty (rank_split). */
            int64_t rk = 0, rR = 0;
            if (L.i_join && !idxw && r > 0 && !(ced && l == c.cand && c.cand <= m.ced_cut) &&
                !batch->n_bidi && !batch->n_mm_rows &&
                !batch->lora_slot && !batch->control_vector && !batch->vl_mask)
                rank_split(m, T, std::min<int64_t>(g.max_ctx / r + 1, ((int64_t)batch->max_ctx_len +
                           batch->max_q_len) / r + 1), &rk, &rR, m.sel_rows - Rb);
            /* A taller step: split whole existing score runs only. Every rank makes the same
             * decision, including the ranks with no attention. Keep the original
             * run height, row_part and absolute position and candidate offsets. */
            const int64_t runs = L.idx ? (T + m.irows - 1) / m.irows : 1;
            const int64_t passes = (T + m.aw * 1024 - 1) / (m.aw * 1024);
            const bool split = !rk && L.i_join && !idxw && l != c.cand && T > m.aw * 1024 &&
                               batch->phase == RAD_PHASE_PREFILL && S == 1 &&
                               T >= 2048 && T <= 8192 && T % runs == 0 &&
                               runs % (passes * m.aw) == 0 && !batch->n_bidi && !batch->n_mm_rows &&
                               !batch->lora_slot && !batch->control_vector && !batch->vl_mask;
            const int64_t part = split ? T / (passes * m.aw) : rk * rR;
            const auto gather = [&](int64_t start) {
                RAD_ISSUE_N(x, L.i_join, part * c.itopk, brows(m.sel_part, part),
                            brow_slice(m.sel, Rb + start, part * g.world, c.itopk));
            };
            col_a();
            if (!late && !kvonly) mix_a();
            if (m.zero) {
                if (part) {
                    RAD_ISSUE_N(x, L.i_pad, part, brows(m.sel_part, part));
                    for (int64_t i = 0; i < (rk ? 1 : passes); ++i) gather(i * part * m.aw);
                }
                if (!kvonly) RAD_ISSUE_N(x, L.attn_fill, T, brows(m.attn_out, T));
            } else {
                if (L.norm_a && need_col_a)
                    RAD_ISSUE_N(x, L.norm_a, T, brows(m.xcol, T), RAD_W(L.attn_norm), brows(m.xn, T));
                const rad_buf cs = r > 0 ? m.cs_b : m.cs_a;
                /* The compressor (at a kv source) and the indexer (at an index source) read xn and qrn
                 * as the query and key chains do, and their only order with them is the compressed
                 * angles: c_tab rewrites cs_b after the query and the window key read it, and at a
                 * source the index query's rope reads it after. Each of their ops goes between the
                 * query/key pairs at the first point its inputs are issued, so a recorded pass overlaps
                 * three or four chains instead of running the compressor and the indexer alone after
                 * the window key. Same kernels on the same operands. */
                const bool ctail = srcw && r > 1;
                int64_t rows = T, tpitch = 1;
                RadOperand page = RAD_NONE, bpos = pos;
                const auto* cb = srcw ? kv_batch(batch, m.comp[r]) : nullptr;
                const auto* tb = ctail ? kv_batch(batch, m.tail[r]) : nullptr;
                if (srcw) {
                    const auto* ib = kv_batch(batch, m.index[r]);
                    if (!cb || !ib || !cb->block_table || !ib->block_table) {
                        rad_step_fail(x, "deepseek41: a compressed group has no block table");
                        return;
                    }
                    page = praw(cb->slot_mapping, RAD_I32, T);
                    if (ctail) {
                        if (!tb || !tb->state_index) {
                            rad_step_fail(x, "deepseek41: the compressor tail has no state slots");
                            return;
                        }
                        tpitch = tb->state_index_pitch > 0 ? tb->state_index_pitch : 1;
                        rows = std::min<int64_t>(m.work, (T + r - 1) / r + S);   /* the most work items */
                        page = brows(m.page, rows);
                        bpos = brows(m.bpos, rows);
                    }
                }
                /* The query and key chains share only xn. Issued alternately, each op's predecessor
                 * is in the other chain, so a recorded pass can leave it unordered behind it (the
                 * tape's hazard check) and the two chains' dispatches overlap; one after the other,
                 * every op but kv_g waits for the one before. Same kernels on the same operands. */
                const auto q_a = [&] { lin_issue(x, m, L.q_a, T, brows(m.xn, T), L.wq_a, brows(m.qr, T), L.reuse_qa); };
                const auto q_an = [&] { issue_query_norm(x, m, L, T, m.qr, m.qrn); };
                const auto q_b = [&] {
                    if (!kvonly) lin_issue(x, m, L.q_b, T, brows(m.qrn, T), L.wq_b, brows(m.q, T), L.qb_f || L.reuse_qb);
                };
                const auto q_rope = [&] {
                    if (!kvonly) RAD_ISSUE_N(x, L.q_rope, T, brows(m.q, T), brows(cs, g.max_ctx), pos);
                };
                const auto kv_g = [&] { lin_issue(x, m, L.kv_g, T, brows(m.xn, T), L.wkv, brows(m.kv, T), L.reuse_kv); };
                /* The window key's norm, rope and round trip: one op (kv_f) where declared, else
                 * kv_n here and kv_rope / kv_q at the next two points. */
                const auto kv_n = [&] {
                    if (L.kv_f)
                        RAD_ISSUE_N(x, L.kv_f, T, brows(m.kv, T), RAD_W(L.kv_norm), brows(m.kvn, T),
                                    brows(cs, g.max_ctx), pos);
                    else
                        RAD_ISSUE_N(x, L.kv_n, T, brows(m.kv, T), RAD_W(L.kv_norm), brows(m.kvn, T));
                };
                const auto kv_rope = [&] {
                    if (!L.kv_f) RAD_ISSUE_N(x, L.kv_rope, T, brows(m.kvn, T), brows(cs, g.max_ctx), pos);
                };
                const auto kv_q = [&] {
                    if (L.kv_q) RAD_ISSUE_N(x, L.kv_q, T, brows(m.kvn, T));
                };
                const auto kv_st = [&] {
                    RAD_ISSUE_N(x, L.kv_st, T, bcol(m.kvn, 0, hd / 2, T), bcol(m.kvn, hd / 2, hd / 2, T),
                                wslot, kv_cache(m.win, l));
                };
                const auto c_gemm = [&] {
                    if (srcw)
                        lin_issue(x, m, L.c_gemm, T, brows(m.xn, T), L.comp_w, brows(ctail ? m.kvs : m.pooled, T));
                };
                const auto c_work = [&] {
                    if (ctail)
                        RAD_ISSUE_N(x, L.c_work, T, brows(m.kvs, T), pos, cu, kv_cache(m.tail[r], l),
                                    praw2(tb->state_index, RAD_I32, S, tpitch),
                                    praw2(cb->block_table, RAD_I32, S, cb->block_table_pitch), RAD_NONE,
                                    brows(m.stage, rows * r), brows(m.page, rows), brows(m.bpos, rows),
                                    brows(m.nc, S));
                };
                const auto c_pool = [&] {
                    if (ctail)
                        RAD_ISSUE_N(x, L.c_pool, rows, brows(m.stage, rows * r), brows(m.pooled, rows),
                                    brows(m.page, rows));
                };
                const auto c_norm = [&] {
                    if (srcw)
                        RAD_ISSUE_N(x, L.c_norm, rows, brows(m.pooled, rows), RAD_W(L.comp_norm),
                                    brows(m.lat, rows));
                };
                const auto c_tab = [&] {
                    if (srcw) RAD_ISSUE_N(x, L.c_tab, rows, bpos, brows(m.cs_b, g.max_ctx));
                };
                const auto k_gemm = [&] {
                    if (srcw) lin_issue(x, m, L.k_gemm, rows, brows(m.lat, rows), L.ik_w, brows(m.ik, rows));
                };
                /* The index key's norm, rope and round trip (k_f where declared); the latent's rope and
                 * round trip (l_f where declared); the index query's (i_f where declared). Each part
                 * function issues the fused op at the chain's first point and nothing at the others. */
                const auto k_norm = [&] {
                    if (!srcw) return;
                    if (L.k_f)
                        RAD_ISSUE_N(x, L.k_f, rows, brows(m.ik, rows), RAD_W(L.ik_norm), brows(m.ikn, rows),
                                    brows(m.cs_b, g.max_ctx), bpos);
                    else
                        RAD_ISSUE_N(x, L.k_norm, rows, brows(m.ik, rows), RAD_W(L.ik_norm), brows(m.ikn, rows));
                };
                const auto k_rope = [&] {
                    if (srcw && !L.k_f) RAD_ISSUE_N(x, L.k_rope, rows, brows(m.ikn, rows), brows(m.cs_b, g.max_ctx), bpos);
                };
                const auto k_q = [&] {
                    if (srcw && L.k_q) RAD_ISSUE_N(x, L.k_q, rows, brows(m.ikn, rows));
                };
                const auto k_st = [&] {
                    if (srcw) RAD_ISSUE_N(x, L.k_st, rows, brows(m.ikn, rows), page, kv_cache(m.index[r], l));
                };
                const auto l_rope = [&] {
                    if (!srcw) return;
                    if (L.l_f)
                        RAD_ISSUE_N(x, L.l_f, rows, brows(m.lat, rows), brows(m.cs_b, g.max_ctx), bpos);
                    else
                        RAD_ISSUE_N(x, L.l_rope, rows, brows(m.lat, rows), brows(m.cs_b, g.max_ctx), bpos);
                };
                const auto l_q = [&] {
                    if (srcw && L.l_q) RAD_ISSUE_N(x, L.l_q, rows, brows(m.lat, rows));
                };
                const auto l_st = [&] {
                    if (srcw) RAD_ISSUE_N(x, L.l_st, rows, brows(m.lat, rows), page, kv_cache(m.comp[r], l));
                };
                const auto c_tail = [&] {
                    if (ctail && L.c_tail)
                        RAD_ISSUE_N(x, L.c_tail, T, brows(m.kvs, T), pos, cu, kv_cache(m.tail[r], l),
                                    praw2(tb->state_index, RAD_I32, S, tpitch));
                };
                const auto i_q = [&] {
                    if (L.i_score && !idxw) lin_issue(x, m, L.i_q, T, brows(m.qrn, T), L.iq_w, brows(m.iq, T));
                };
                const auto i_rope = [&] {
                    if (!L.i_score || idxw) return;
                    if (L.i_f)
                        RAD_ISSUE_N(x, L.i_f, T, brows(m.iq, T), brows(m.cs_b, g.max_ctx), pos);
                    else
                        RAD_ISSUE_N(x, L.i_rope, T, brows(m.iq, T), brows(m.cs_b, g.max_ctx), pos);
                };
                const auto i_qq = [&] {
                    if (L.i_score && L.i_qq && !idxw) RAD_ISSUE_N(x, L.i_qq, T, brows(m.iq, T));
                };
                const auto i_w = [&] {
                    if (L.i_score && !idxw) lin_issue(x, m, L.i_w, T, brows(m.xn, T), L.iproj, brows(m.iw, T));
                };
                const auto i_score = [&] {   /* the scores, the candidates and the selection */
                    if (!L.i_score || idxw) return;
                    const int src = c.src_of[(size_t)l];
                    const auto* ib = kv_batch(batch, m.index[r]);
                    const int64_t live = std::min<int64_t>(
                        g.max_ctx / r + 1, ((int64_t)batch->max_ctx_len + batch->max_q_len) / r + 1);
                    const int64_t kw = keep_words(live, c.cand_block);
                    const bool uses = c.cand >= 0 && c.cand < l;
                    /* Run by run (index_runs()): score R rows into the plane, then select from them
                     * before the next run overwrites it. Rows are independent, so each row's score,
                     * candidates and selection are the whole step's. */
                    const int64_t R = rk ? rR : (T + runs - 1) / runs;
                    const auto score = [&](int64_t p, rad_buf out, int64_t base) {
                        const int64_t r0 = p * R, rows = std::min(R, T - r0);
                        const RadOperand prow = praw(batch->positions + Rb + r0, RAD_I32, rows);
                        RAD_ISSUE_N(x, L.i_runs[(size_t)p], R, brows(m.iq, T), brows(m.iw, T),
                                    kv_cache(m.index[r], src),
                                    praw2(ib->block_table, RAD_I32, S, ib->block_table_pitch), pos, cu,
                                    bcol(m.score, 0, live, R),
                                    uses ? bcol_at(m.keep, Rb + r0, m.kwords, 0, kw, rows) : RAD_NONE);
                        if (L.i_cand)
                            RAD_ISSUE_N(x, L.i_cand, rows, bcol(m.score, 0, live, rows), prow,
                                        bcol_at(m.keep, Rb + r0, m.kwords, 0, kw, rows));
                        RAD_ISSUE_N(x, L.i_topk, rows, bcol(m.score, 0, live, rows),
                                    uses ? bcol_at(m.keep, Rb + r0, m.kwords, 0, kw, rows) : RAD_NONE, prow,
                                    brow_slice(out, (out == m.sel ? Rb : 0) + r0 - base, rows, c.itopk));
                    };
                    if (rk) {
                        const int64_t p0 = g.rank * rk;
                        for (int64_t p = p0; p < p0 + rk && p * R < T; ++p) score(p, m.sel_part, p0 * R);
                        gather(0);
                        return;
                    }
                    if (!split) {
                        for (int64_t p = 0; p * R < T; ++p) score(p, m.sel, 0);
                        return;
                    }
                    for (int64_t i = 0; i < passes; ++i) {
                        const int64_t start = i * part * m.aw, base = start + g.rank * part;
                        for (int64_t p = base / R; p < (base + part) / R; ++p)
                            score(p, m.sel_part, base);
                        gather(start);
                    }
                };

                /* The fused window-key op (kv_f) is one workgroup that outlasts q_an several times
                 * over. Beside q_an it would hold up q_b, which is ordered behind q_an and so waits for
                 * every dispatch in flight; issued after q_b it joins q_b's dispatches and runs under
                 * that GEMV instead. The unfused key norm stays beside q_an, which it does not outlast. */
                c_gemm();
                q_a(); kv_g();
                i_w(); c_work();
                q_an();
                if (!L.kv_f) kv_n();
                i_q(); c_pool();
                q_b();
                if (L.kv_f) kv_n();
                kv_rope();
                if (!srcw) i_rope();   /* at a source it reads the angles c_tab rewrites */
                c_tail(); c_norm();
                q_rope(); kv_q();
                if (!srcw) i_qq();
                k_gemm(); c_tab();
                kv_st();
                k_norm();
                if (srcw) i_rope();
                l_rope(); k_rope();
                if (srcw) i_qq();
                l_q(); k_q(); l_st(); k_st(); i_score();

                if (!kvonly) {
                    if (r > 0) {
                        const int src = c.src_of[(size_t)l];
                        const auto* cb = kv_batch(batch, m.comp[r]);
                        RAD_ISSUE_N(x, L.attn, T, brows(m.q, T), kv_cache(m.win, l), wbt, wused,
                                    kv_cache(m.comp[r], src),
                                    praw2(cb->block_table, RAD_I32, S, cb->block_table_pitch),
                                    brow_slice(m.sel, Rb, T, c.itopk),
                                    pos, cu, RAD_W(L.sinks), brows(m.o, T));
                    } else {
                        RAD_ISSUE_N(x, L.attn, T, brows(m.q, T), kv_cache(m.win, l), wbt, wused, RAD_NONE,
                                    RAD_NONE, RAD_NONE, pos, cu, RAD_W(L.sinks), brows(m.o, T));
                    }
                    if (L.o_f) {
                        RAD_ISSUE_N(x, L.o_f, T, brows(m.o, T), brows(cs, g.max_ctx), pos);
                    } else {
                        RAD_ISSUE_N(x, L.o_rope, T, brows(m.o, T), brows(cs, g.max_ctx), pos);
                        if (L.o_q) RAD_ISSUE_N(x, L.o_q, T, brows(m.o, T));
                    }
                    const int64_t gd = HD / m.gr;
                    issue_output_groups(x, m, L, T, gd, m.o, m.oa, m.oa_group);
                    if (late) mix_a();
                    lin_issue(x, m, L.o_b, T, brows(m.oa, T), L.wo_b, brows(m.attn_out, T));
                }
            }
            if (kvonly) continue;

            /* A wider step keeps the separate all-reduce, on every rank alike (kArPcnMaxRows), and so
             * does a steered one: the companion writer projects the sum before the post reads it. */
            const bool cv_w = steer && L.cv_attn.op;
            const bool ar_f = L.ar_pcn_f && T <= kArPcnMaxRows && !cv_w;
            if (L.ar_attn && !ar_f) RAD_ISSUE_N(x, L.ar_attn, T * D, brows(m.attn_out, T), RAD_NONE);
            if (cv_w) L.cv_attn.step(x, batch, 0, T);
            if (ar_f)
                RAD_ISSUE_N(x, L.ar_pcn_f, T, brows(m.attn_out, T), brows(m.h0, T), brows(m.post, T),
                            brows(m.comb, T), brows(m.h1, T), brows(m.pre_a, T), brows(m.xcol, T),
                            RAD_W(L.ffn_norm), brows(m.act.x, T));
            else if (L.pcn_f)   /* post_a, col_f and norm_f in one */
                RAD_ISSUE_N(x, L.pcn_f, T, brows(m.attn_out, T), brows(m.h0, T), brows(m.post, T),
                            brows(m.comb, T), brows(m.h1, T), brows(m.pre_a, T), brows(m.xcol, T),
                            RAD_W(L.ffn_norm), brows(m.act.x, T));
            else
                RAD_ISSUE_N(x, L.post_a, T, brows(m.attn_out, T), brows(m.h0, T), brows(m.post, T),
                            brows(m.comb, T), brows(m.h1, T));

            /* The ffn connection's mix is likewise needed first by the next mhc_post, so the MoE block
             * issues it (MoeQ::Beside) behind its routed and shared gate_up, where a recorded pass
             * overlaps it with those GEMMs instead of with the collapse and the norm (or, under the
             * fused post, with nothing). It reads h1 and writes what post_a (fused or not) has read. */
            const auto col_f = [&] {
                if (L.pcn_f) {
                } else if (L.cn_f) {
                    RAD_ISSUE_N(x, L.cn_f, T, brows(m.h1, T), brows(m.pre_a, T), brows(m.xcol, T),
                                RAD_W(L.ffn_norm), brows(m.act.x, T));
                } else {
                    RAD_ISSUE_N(x, L.col_f, T, brows(m.h1, T), brows(m.pre_a, T), brows(m.xcol, T));
                    RAD_ISSUE_N(x, L.norm_f, T, brows(m.xcol, T), RAD_W(L.ffn_norm), brows(m.act.x, T));
                }
            };
            col_f();
            MixBeside mb{ &L, &m, T };
            MoeQ::Beside bs;
            bs.fn = mix_f_beside;
            bs.arg = &mb;
            if (band) {
                L.moe.vl_mask_ = batch->vl_mask ? batch->vl_mask + R0 : nullptr;
                L.moe.step_rows(x, T, &bs);
            } else {
                L.moe.step(x, batch, bs);
            }
            /* post_f, or post_f with the next collapse + norm (the next layer's pcn_a, or pcn_fin). */
            const Layer* nx = L.l + 1 < c.n_layer ? &m.layers[(size_t)L.l + 1] : nullptr;
            /* The fused form only while the step fits its cap. A wider step keeps the plain op,
             * and the MoE block has not skipped its all-reduce (ar_out_rows uses the same row bound). */
            if (nx && nx->ar_pcn_a && T <= kArPcnMaxRows)
                RAD_ISSUE_N(x, nx->ar_pcn_a, T, brows(m.act.x, T), brows(m.h1, T), brows(m.post, T),
                            brows(m.comb, T), brows(m.h0, T), brows(m.pre_f, T), brows(m.xcol, T),
                            RAD_W(nx->attn_norm), brows(m.xn, T));
            else if (nx && nx->pcn_a)
                RAD_ISSUE_N(x, nx->pcn_a, T, brows(m.act.x, T), brows(m.h1, T), brows(m.post, T),
                            brows(m.comb, T), brows(m.h0, T), brows(m.pre_f, T), brows(m.xcol, T),
                            RAD_W(nx->attn_norm), brows(m.xn, T));
            else if (!nx && m.pcn_fin)
                RAD_ISSUE_N(x, m.pcn_fin, T, brows(m.act.x, T), brows(m.h1, T), brows(m.post, T),
                            brows(m.comb, T), brows(m.h0, T), brows(m.pre_f, T), brows(m.xcol, T),
                            RAD_W(m.final_gain), brows(m.final_hidden, T));
            else
                RAD_ISSUE_N(x, L.post_f, T, brows(m.act.x, T), brows(m.h1, T), brows(m.post, T),
                            brows(m.comb, T), brows(m.h0, T));
            /* GLP's fold site, then the collapse + norm again where a fused post already read the
             * streams (the attention-zero rank's fused form stands in for its col_a). */
            if (steer && L.cv_fold) {
                RAD_ISSUE_N(x, L.cv_fold, T, brows(m.h0, T), praw(L.cv_dir, RAD_F32, D),
                            praw((const int32_t*)rad_buf_ptr(x, m.cv_on), RAD_I32, T));
                if (!nx) {
                    fin_redo = m.pcn_fin != 0;
                } else if (nx->cv_cn) {
                    RAD_ISSUE_N(x, nx->cv_cn, T, brows(m.h0, T), brows(m.pre_f, T), brows(m.xcol, T),
                                RAD_W(nx->attn_norm), brows(m.xn, T));
                } else if (m.zero && nx->ar_pcn_a && T <= kArPcnMaxRows) {
                    RAD_ISSUE_N(x, nx->col_a, T, brows(m.h0, T), brows(m.pre_f, T), brows(m.xcol, T));
                }
            }
        }
    }

    const int64_t Tf = ced ? ced_tail : T_full;
    if (m.pcn_fin && !fin_redo) {
    } else if (m.cn_fin) {
        RAD_ISSUE_N(x, m.cn_fin, Tf, brows(m.h0, Tf), brows(m.pre_f, Tf), brows(m.xcol, Tf),
                    RAD_W(m.final_gain), brows(m.final_hidden, Tf));
    } else {
        RAD_ISSUE_N(x, m.contract, Tf, brows(m.h0, Tf), brows(m.pre_f, Tf), brows(m.xcol, Tf));
        RAD_ISSUE_N(x, m.fnorm, Tf, brows(m.xcol, Tf), RAD_W(m.final_gain), brows(m.final_hidden, Tf));
    }
    if (ced)
        RAD_ISSUE_N(x, m.ced_h_out, ced_tail, brows(m.final_hidden, ced_tail),
                    brow_slice(m.final_hidden, R0, ced_tail, D));
    if (batch->n_out > 0) {
        RAD_ISSUE_N(x, m.gather, batch->n_out, brows(m.final_hidden, T_full),
                    praw(batch->out_ids, RAD_I32, batch->n_out), brows(m.logit_input, batch->n_out));
        issue_head(x, m, m.head_op, batch->n_out, m.logit_input, m.logits, m.head_bf16, m.head_cast);
    }
}

/* A pass taking the CED split uploads its band bounds outside the op graph via ced_bounds(), so
 * it must run live (key 0); every other pass keeps its recorded tape (key 1). */
static uint64_t pass_key(RadCtx* c, const RadBatch* batch, const int32_t*) {
    if (!c || !batch) return 0;
    const int rank = rad_rank(c);
    if (rank < 0 || rank >= MAX_RANKS || !models[rank]) return 0;
    const Model& m = *models[rank];
    if (!m.ced) return 1;
    const RadKVGroupBatch* wb = kv_batch(batch, m.win);
    return ced_split_gate(m, batch, wb, nullptr, nullptr) ? 0 : 1;
}

static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    /* --kv-cache-dtype fp8: the compressed latent and index keys as exact E4M3 entries (declare) */
    out->kv_fp8_ok = 1;
    /* A DSpark drafter proposes the block it was trained at, every row predicting (block = depth). */
    const int64_t ns = gi(meta, "nextn_predict_layers", 0), blk = gi(meta, "dspark.block_size", 0);
    if (ns > 0 && blk > 0) {
        out->draft_depth = (int)blk;
        out->draft_depth_fixed = 1;
    }
    /* The tower downsamples 3x3 patches into one row, so a media pass stages whole rows: the
     * engine and rad-convert trim --mm-max-patches to a multiple of merge*merge (9). */
    const int64_t vd = rad_meta_geti(meta, "vision_config.downsample_ratio", 0);
    if (vd > 1 && vd <= 8) out->enc_merge = (int)(vd * vd);
    /* declare() honours shape_probe (probe_model): the core sizes the activation arena again at
     * smaller steps and lends the rest to the expert slab while steps are that small. */
    out->shape_probe_ok = 1;
    /* Chained launches: the decode step's kernels have chained forms. libr4d chains the rows only
     * this plugin issues, and the ones it shares with other plugins at RADIANCE_DS41_CHAIN=1
     * (rad_kernel_chain). */
    out->chain_pays = RAD_CHAIN_ALWAYS;
    /* A control vector in GLP's form for this model, at its fold site with the companion writer:
     * the fold and the writer read RadBuildCtx::cvec (declare). */
    out->control_vector_ok = 1;
    out->control_vector_glp = "dsv41";
    return RAD_OK;
}

/* DSML tool calls with typed argument tags, which the template analysis cannot state. */
static const RadChatFormat* chat_format(const RadModelMeta*) { return rad::arch::deepseek41_chat_format(); }
}  // namespace deepseek41

#ifndef RAD_ARCH_NO_EXPORTS
RAD_ARCH_PROBE(deepseek41)
RAD_ARCH_CHAT_FORMAT(deepseek41)
RAD_ARCH_PLUGIN(deepseek41, "deepseek41", "", "0.1.0",
                "DeepSeek-V4.1: hyper-connection streams, window + sparse compressed latent "
                "attention, sqrt(softplus) MoE, Engram")
extern "C" uint64_t rad_arch_pass_key(RadCtx* c, const RadBatch* batch,
                                      const int32_t* used_max_h) {
    return deepseek41::pass_key(c, batch, used_max_h);
}
#endif
