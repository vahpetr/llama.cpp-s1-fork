/* hyv4flash -- Tencent Hy4-flash (`model_type: hy_v4_flash`, HYV4FlashForConditionalGeneration)
 * from its bf16 checkpoint: the text trunk's serving graph at 1, 2 or 4 ranks, and the weight
 * manifest and checkpoint name map rad-convert needs. docs/ARCHITECTURES.md describes the model and its traps.
 *
 *   42 layers over four hyper-connection streams (iHC: a read gate and a write gate a block, no
 *     mixing matrix), hidden 3072, vocab 120832, embedding and lm_head separate
 *   attention: gated MLA (q_lora 1024, kv_lora 512, a shared 64-wide rotary key, a sigmoid gate
 *     of the value width on every head, a learned sink a head, a sandwich norm behind o_proj);
 *     12 sparse layers of 32 heads behind a compressed indexer (16 heads of 128 over keys pooled
 *     four tokens a group) and 30 sliding-window layers of 64 heads (window 512)
 *   feed-forward: layer 0 dense (13824), 41 latent MoE layers: the router and the shared expert
 *     read the hidden state, 512 routed experts at top-16 run in a 1536-wide latent
 *     (routed_expert_down_proj in front, routed_expert_up_proj behind), a sandwich norm closes
 *   Engram: before layers 1, 11, 21 and 31 a hashed bigram/trigram lookup (16 heads of 96 over a
 *     165M-row table a layer, 63.4B parameters in all) gated per stream
 *   DFly2: a 5-layer drafter over the sparse layers' cache and selection
 *   vision: a 27-layer ViT (1152 wide, patch 16) and a two-convolution projector with a newline
 *     row closing each merged row (hyv4flash_vision.h); the trunk then rotates at M-RoPE positions
 *
 * ============================== THE GRAPH ==============================
 *
 * A step: the token embedding copied into every stream; per layer the Engram add in front of
 * layers 1, 11, 21 and 31 (hyv4flash_engram.h), the attention connection (ihc_pre, attn_norm),
 * the attention (hyv4flash_attn.h, the sparse layers' indexer hyv4flash_indexer.h), ihc_post, the
 * feed-forward connection, the feed-forward (hyv4flash_moe.h), ihc_post; at the end the head's
 * collapse (ihc_pre over hc_head), the final norm and the lm_head into the declared logits.
 *
 * Served: one, two or four ranks (whole heads a rank, the dense and shared widths
 * split, whole experts a rank, the lm_head by vocabulary, two exact all-reduces a layer, the rest
 * replicated; split_ranks, Ffn::place), the text trunk, bf16 or quantised: the routed
 * experts as MoeQ reads them (the w4nl64 / w5nl64 / w6nl64 codebooks on the rotated E4M3 arm,
 * rotated int8 and the IQR trellis on the rotated int8 arm, clamped in every layer; a slice of every
 * expert a rank at two and four ranks), the trunk linears bf16 or int8 (Lin: rotated or not, IQ8R,
 * the IQR trellis such as u5), the lm_head bf16 or int8, the Engram table bf16 or E4M3 rows. Refused
 * by name: other worlds, a trunk linear in another form, a quantised embedding, kv_b,
 * Engram projection or f32 parameter. Pictures and video through the tower
 * (hyv4flash_vision.h; the trunk then rotates at M-RoPE positions, `imrope_gptj`). DFly2 is
 * served at one, two or four ranks (split as the sparse layers) as a block drafter (hyv4flash_dfly.h)
 * when the deployment speculates
 * (--num-speculative-tokens 1..5; the probe states no depth, so speculation stays off unless
 * asked for); elsewhere it is declared as the checkpoint holds it, and says why it is not
 * served.
 *
 * The caches: the sliding layers' latent rows in a window group (block 16), the sparse
 * layers' in a full group of block 4 (a page is one indexer group, so the indexer's table is the
 * attention's), the indexer's pooled keys (block 4, one rotated key a page) and its raw-key tail
 * (a linear state of ratio + speculation rows), and each Engram layer's token history (a CONV
 * state of ngram - 1 ids).
 *
 * The geometry is read from the checkpoint's config and nothing is assumed about its size, so
 * the convert test and the parity harness run on a model of a few kilobytes. */
#include "hyv4flash_common.h"
#include "hyv4flash_attn.h"
#include "hyv4flash_indexer.h"
#include "hyv4flash_moe.h"
#include "hyv4flash_engram.h"
#include "hyv4flash_calib.h"
#include "hyv4flash_vision.h"
#include "hyv4flash_dfly.h"
#include <arch/rad_block_hc.h>   // HcProject; hyv4flash_common.h imports rad::arch

#include "chat.h"

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace hyv4flash {

/* Rows the control-vector derivation tap holds. Every collection prompt is under this many
 * tokens (the chat template included), and the probe reads the same count back. */
constexpr int64_t kCvecTapRows = 192;

struct Layer {
    bool sliding = false;
    int engram = -1;      /* index into Model::engrams, -1 for none */
    Hyper hc_attn{}, hc_ffn{};
    rad_weight attn_gain = 0, ffn_gain = 0;
    rad_op op_attn_norm = 0, op_ffn_norm = 0;
    Attn attn{};
    Indexer ix{};
    Ffn ffn{};
    Tap t_stream_in{}, t_attn_x{}, t_attn_post{}, t_mid{}, t_ffn_x{}, t_ffn_post{}, t_ffn_in{},
        t_resid{};
    /* The iHC junctions: attention -> feed-forward, and the feed-forward -> the next
     * layer's attention (or the head; tail 0 when an Engram opens the next layer). */
    Junction j_mid{}, j_end{};
    /* Control-vector projection of the wide stream, after this layer's final write. */
    HcProject proj{};
    /* The same stream a projection would read, for deriving a vector offline
     * (RADIANCE_HY4_TAPS=1 + RADIANCE_DUMP_BUF=dbg.cvec.<l>:<rows>). Off, not declared. */
    Tap t_cvec{};
};

struct Model {
    Names nm{};
    Shape s{};
    Geom g{};
    int64_t n_weights = 0;
    Trunk tr{};
    AttnWire aw_sparse{}, aw_sliding{};
    /* the prefill sequences' bounds rebased to 0, once a step (op_rebase, issued before the
     * layers and declared there too: declaration order is liveness), read by both wires. */
    rad_buf cu_prefill = 0;
    rad_op op_rebase = 0;
    IndexWire iw{};
    MoeWire mw{};
    EngramWire ew{};
    rad_buf x0 = 0, dense_gu = 0, dense_ff = 0, dense_out = 0, final_hidden = 0, logit_input = 0,
            logits = 0;
    rad_kvgroup kv_sparse = 0, kv_sliding = 0, kv_index = 0, kv_tail = 0, kv_engram = 0;
    rad_weight token = 0, head = 0, final_gain = 0;
    rad_op embed = 0, op_stream = 0, op_norm = 0, op_gather = 0, op_head = 0;
    bool stream_hc_enter = false;
    Hyper hc_head{};
    std::vector<Layer> layers;
    std::vector<Engram> engrams;
    /* Every Engram layer in ascending order (EngramWire::all), backed by `engrams`. */
    std::vector<Engram*> eg_all;
    Tap t_embed{}, t_hc_head{}, t_final{};
    bool force_absorbed = false;
    Calib calib{};   /* --calib-dir: the trunk's Hessians (hyv4flash_calib.h) */
    Codes codes{};   /* the int8 trunk linears' code pair (hyv4flash_common.h, Lin) */
    Vision vision{}; /* the tower, served on encoder passes (hyv4flash_vision.h) */
    /* A media step's encoder rows, every rank's: the core hands rank 0 the rows and the others
     * zeros (RadBatch::mm_rows), and the embedding here is replicated, so the rows are summed
     * over the ranks (exactly: one non-zero term) before they replace the lookup's. */
    rad_buf mm_rows = 0;
    rad_buf proj_on = 0;         /* [T] int32: row switch / CAST phase mask */
    rad_buf tgate_row_gates = 0; /* [T, K] f32: CAST per-token gate alphas (0 when unused) */
    int64_t proj_rank = 1; /* direction GROUPS per layer declared from ctx->cvec (clamped) */
    rad_op op_mm_scatter = 0, op_mm_copy = 0, op_mm_reduce = 0;
    rad_buf tail_meta = 0;
    rad_op pack_h = 0, pack_post = 0, unpack_hidden = 0;
    Dfly df{};       /* DFly2, the block drafter (hyv4flash_dfly.h) */
    int arm = kArmBf16;   /* the routed arms' activation codes (Ffn::arm) */
};
static std::unique_ptr<Model> models[MAX_SLOTS];
/* Where a sizing declare goes (RadBuildCtx::shape_probe): the engine declares again at smaller step
 * sizes to size the activation arena's levels, lends the memory above a level to the expert slab
 * while steps stay that small, and arms the prefill stager above the largest level. Such a declare
 * must leave the state step() reads alone, so it fills this model instead (nemotronh's and
 * glm5next's probe_model); the engine runs one per (level, rank) in parallel threads. The friend's
 * plugin measured the loan at 10.6 -> 24 tok/s decode on the real model at TP2 (tiered experts). */
static thread_local std::unique_ptr<Model> probe_model;

/* ------------------------------------------------------------------ the config */
static int64_t top(const RadModelMeta* m, const char* key, int64_t dflt) {
    return rad_meta_geti(m, key, dflt);
}
static int64_t txt(const RadModelMeta* m, const char* key, int64_t dflt) {
    return meta_text_geti(m, key, dflt);
}
/* The sliding layers' value where the config states one (`swa_<key>`), else the sparse layers'. */
static int64_t swa(const RadModelMeta* m, const char* key, int64_t sparse) {
    char k[96];
    std::snprintf(k, sizeof k, "swa_%s", key);
    return txt(m, k, sparse);
}

static int read_shape(Shape& s, const RadModelMeta* m) {
    s.n_layer = m->n_layers;
    s.n_embd = m->n_embd;
    s.n_vocab = m->n_vocab;
    s.hc = txt(m, "hc_mult", 0);
    s.q_lora = txt(m, "q_lora_rank", 0);
    s.kv_lora = txt(m, "kv_lora_rank", 0);
    s.sparse.heads = txt(m, "num_attention_heads", 0);
    s.sparse.qk_nope = txt(m, "qk_nope_head_dim", 0);
    s.sparse.qk_rope = txt(m, "qk_rope_head_dim", 0);
    s.sparse.v = txt(m, "v_head_dim", 0);
    s.sliding.heads = swa(m, "num_attention_heads", s.sparse.heads);
    s.sliding.qk_nope = swa(m, "qk_nope_head_dim", s.sparse.qk_nope);
    s.sliding.qk_rope = swa(m, "qk_rope_head_dim", s.sparse.qk_rope);
    s.sliding.v = swa(m, "v_head_dim", s.sparse.v);
    s.n_ff = txt(m, "intermediate_size", 0);
    s.n_expert = m->n_expert;
    s.n_ff_exp = txt(m, "moe_intermediate_size", 0);
    s.latent = txt(m, "routed_expert_hidden_size", 0);
    s.n_ff_shared = s.n_ff_exp * txt(m, "n_shared_experts", 0);
    s.ix_heads = txt(m, "index_n_heads", 0);
    s.ix_dim = txt(m, "index_head_dim", 0);
    s.ix_pool = txt(m, "compressed_indexer_compress_ratio", 0);
    s.ix_group_topk = txt(m, "compressed_indexer_group_topk", 0);
    s.dense_limit = s.ix_group_topk * s.ix_pool;
    s.top_k = txt(m, "num_experts_per_tok", m->n_expert_used);
    s.route_scale = meta_text_getf(m, "routed_scaling_factor", 1.0);
    s.swiglu_limit = meta_text_getf(m, "swiglu_limit", 0.0);
    s.norm_topk = txt(m, "norm_topk_prob", 1) != 0;
    s.eps = m->rms_eps;
    s.hc_eps = meta_text_getf(m, "hc_eps", 1e-6);
    s.hc_mag = meta_text_getf(m, "hc_magnitude", 2.0);
    /* The two layer kinds' rotary bases (HF keys them by layer type; the release config spells
     * the sparse kind `deepseek_sparse_attention`, the port `indexed_attention`). */
    s.theta_sliding = meta_text_getf(m, "rope_parameters.sliding_attention.rope_theta", 1e4);
    s.theta_sparse = meta_text_getf(
        m, "rope_parameters.deepseek_sparse_attention.rope_theta",
        meta_text_getf(m, "rope_parameters.indexed_attention.rope_theta", 1e7));
    /* A sliding row sees `sliding_window` keys, its own included (HF's sliding mask;
     * `window_size` [511, 0] says the same as 511 before it). */
    s.window = txt(m, "sliding_window", 0);
    s.engram_pad = txt(m, "engram_pad_id", -1);
    s.engram_fp8 = txt(m, "engram_fp8_embedding", 0) != 0;
    s.engram_map = txt(m, "engram_lookup_table_size", s.n_vocab);
    s.image_token = top(m, "image_token_id", -1);
    s.video_token = top(m, "video_token_id", -1);

    if (s.n_layer < 1 || s.n_embd < 1 || s.n_vocab < 1 || s.hc < 1 || s.q_lora < 1 ||
        s.kv_lora < 1 || s.sparse.heads < 1 || s.sparse.qk_nope < 1 || s.sparse.qk_rope < 1 ||
        s.sparse.v < 1 || s.sliding.heads < 1 || s.n_ff < 1)
        return refuse("the config lacks one of hidden_size, num_hidden_layers, vocab_size, "
                      "hc_mult, q_lora_rank, kv_lora_rank, num_attention_heads, "
                      "qk_nope_head_dim, qk_rope_head_dim, v_head_dim or intermediate_size");
    /* The graph this plugin maps: MLA with the head-wise gate, sinks and sandwich norms, iHC,
     * and the compressed indexer on the sparse layers. A checkpoint without one of them has
     * other tensors, and mapping it by these names would leave them out without an error. */
    const struct { const char* key; int64_t want; } flags[] = {
        { "use_mla", 1 }, { "gated_mla", 1 }, { "learnable_sink", 1 }, { "sandwich_norm", 1 },
        { "enable_ihc", 1 }, { "use_dsa", 1 }, { "use_compressed_indexer", 1 },
        { "attention_bias", 0 }, { "moe_router_use_sigmoid", 1 },
        { "moe_router_enable_expert_bias", 1 },
    };
    for (const auto& f : flags)
        if (txt(m, f.key, -1) != f.want) {
            fprintf(stderr, "radiance: hyv4flash: the config's %s is %lld; this plugin maps the "
                            "Hy4-flash graph, where it is %lld\n",
                    f.key, (long long)txt(m, f.key, -1), (long long)f.want);
            return RAD_E_UNSUPPORTED;
        }

    RAD_ARCH_TRY(parse_layer_kinds("hyv4flash", meta_text_gets(m, "layer_types", ""),
                                   { "sliding_attention" }, "deepseek_sparse_attention",
                                   &s.is_sliding));
    RAD_ARCH_TRY(parse_layer_kinds("hyv4flash", meta_text_gets(m, "mlp_layer_types", ""),
                                   { "sparse" }, "dense", &s.is_moe));
    if ((int64_t)s.is_sliding.size() != s.n_layer || (int64_t)s.is_moe.size() != s.n_layer)
        return refuse("layer_types and mlp_layer_types must name every layer");
    bool any_sparse = false, any_moe = false;
    for (int64_t l = 0; l < s.n_layer; ++l) {
        any_sparse = any_sparse || !s.is_sliding[(size_t)l];
        any_moe = any_moe || s.is_moe[(size_t)l];
    }
    if (any_sparse && (s.ix_heads < 1 || s.ix_dim < 1 || s.ix_pool < 1 || s.ix_group_topk < 2))
        return refuse("the config has sparse layers and lacks index_n_heads, index_head_dim, "
                      "compressed_indexer_compress_ratio or compressed_indexer_group_topk");
    bool any_sliding = false;
    for (int64_t l = 0; l < s.n_layer; ++l) any_sliding = any_sliding || s.is_sliding[(size_t)l];
    if (any_sliding && s.window < 1) return refuse("the config has sliding layers and no sliding_window");
    if (any_moe && (s.n_expert < 1 || s.n_ff_exp < 1 || s.latent < 1 || s.n_ff_shared < 1))
        return refuse("the config has MoE layers and lacks n_routed_experts, "
                      "moe_intermediate_size, routed_expert_hidden_size or n_shared_experts");

    /* Engram. `engram_layer_ids` are one above the layer the memory sits in front of (the
     * reference builds layer l's from id l + 1), and each id's head moduli are a config row:
     * (max_ngram - 1) orders of n_head_per_ngram primes, whose sum is that layer's table. */
    s.engram_ngram = txt(m, "engram_max_ngram_size", 0);
    const int64_t per = txt(m, "engram_n_head_per_ngram", 0);
    const int64_t embed = txt(m, "engram_n_embed_per_ngram", 0);
    int ids[64];
    const int n_ids = parse_layer_ids(meta_text_gets(m, "engram_layer_ids", ""), s.n_layer + 1,
                                      ids, 64);
    if (n_ids > 0) {
        if (s.engram_ngram < 2 || per < 1 || embed < per || embed % per != 0)
            return refuse("the config has engram_layer_ids and lacks engram_max_ngram_size, "
                          "engram_n_head_per_ngram or an engram_n_embed_per_ngram they divide");
        s.engram_heads = (s.engram_ngram - 1) * per;
        s.engram_head_dim = embed / per;
    }
    for (int i = 0; i < n_ids; ++i) {
        if (ids[i] < 1) return refuse("engram_layer_ids names layer id 0, which has no layer");
        char key[96];
        std::snprintf(key, sizeof key, "engram_layer_head_vocab_sizes.%d", ids[i]);
        int64_t rows = 0, heads = 0;
        for_each_token(meta_text_gets(m, key, ""), [&](const char* t, size_t) {
            rows += std::strtoll(t, nullptr, 10);
            ++heads;
            return true;
        });
        if (heads != s.engram_heads || rows < 1) {
            fprintf(stderr, "radiance: hyv4flash: %s names %lld head moduli; an Engram layer has "
                            "%lld\n", key, (long long)heads, (long long)s.engram_heads);
            return RAD_E_UNSUPPORTED;
        }
        s.engram_layers.push_back(ids[i] - 1);
        s.engram_rows.push_back(rows);
    }

    s.dfly_layers = top(m, "dfly_num_hidden_layers", 0);
    s.v_layers = top(m, "vision_config.num_hidden_layers", 0);
    s.v_embd = top(m, "vision_config.hidden_size", 0);
    s.v_ff = top(m, "vision_config.intermediate_size", 0);
    s.v_patch = top(m, "vision_config.patch_size", 0);
    s.v_chan = top(m, "vision_config.num_channels", 3);
    s.v_merge = top(m, "vision_config.spatial_merge_size", 0);
    s.v_pos = top(m, "vision_config.max_vit_seq_len", 0) + 1;
    s.v_heads = top(m, "vision_config.num_attention_heads", 0);
    /* HF reads `layer_norm_eps` through attribute_map as `rms_norm_eps`: one eps for the blocks'
     * LayerNorms and the merger's RMSNorm. */
    s.v_eps = rad_meta_getf(m, "vision_config.rms_norm_eps",
                            rad_meta_getf(m, "vision_config.layer_norm_eps", 1e-5));
    /* The position grid's side: max_image_size / patch (HF's position_edge), else the table's own
     * (max_vit_seq_len = side^2, a class row on top). */
    s.v_side = s.v_patch > 0 ? top(m, "vision_config.max_image_size", 0) / s.v_patch : 0;
    if (s.v_side <= 0 && s.v_pos > 1) {
        const int64_t r = (int64_t)std::llround(std::sqrt((double)(s.v_pos - 1)));
        if (r * r == s.v_pos - 1) s.v_side = r;
    }
    s.mrope_sliding = meta_text_gets(m, "rope_parameters.sliding_attention.mrope_section", "");
    s.mrope_sparse = meta_text_gets(
        m, "rope_parameters.deepseek_sparse_attention.mrope_section",
        meta_text_gets(m, "rope_parameters.indexed_attention.mrope_section", ""));
    return RAD_OK;
}

/* ------------------------------------------------------------------ declaring one weight */
/* The manifest's declarations, for what this build declares as the checkpoint holds it (DFly2,
 * whose ops then read these handles, and the tower):
 * every weight at the encoding it is stored in, so rad-convert writes the
 * whole release. The served graph's weights are declared by the blocks that read them. */
struct Decl {
    RadBuilder* b;
    Model&      m;
    int         layer;   /* the movement group; -1 for a model-level weight */
    int         access;
    /* Where a single-plane weight's handle is recorded, by declared name (the drafter's ops read
     * them); null records nothing. */
    std::map<std::string, rad_weight>* rec = nullptr;
    /* The ranks a RAD_SHARD_ROW / RAD_SHARD_COL weight splits over (the drafter at TP,
     * ). At one rank every weight is declared whole and unsharded, as the
     * container holds it. */
    int world = 1;
    /* A drafter linear stored quantised in a form the trunk's `Lin` reads is not declared here: the
     * drafter's own declare takes it over (hyv4flash_dfly.h proj), sliced at TP. Until the drafter
     * is known to be served, the planes are kept to declare as views after all (`defer`). */
    std::vector<std::function<int()>>* defer = nullptr;

    /* The checkpoint's extents of `name` where the model behind the builder has it, else the
     * config's (`dflt`): a builder with no model (a test's) answers nothing. */
    int64_t extent(const char* name, int dim, int64_t dflt) const {
        RadEncoding e{};
        int64_t shape[RAD_MAX_RANK] = {};
        uint32_t rank = 0;
        if (rad_weight_encoding(b, name, &e, shape, &rank) != RAD_OK || (uint32_t)dim >= rank)
            return dflt;
        return shape[dim];
    }
    /* A matrix: bf16 as the checkpoint ships it, or whatever a recipe made of it. */
    int mat(const char* name, const std::vector<int64_t>& shape, int shard = RAD_SHARD_NONE,
            const std::vector<int64_t>& parts = {}) {
        return put(name, RAD_BF16, shape, grp_layer(layer), 0, shard, parts);
    }
    /* A drafter linear: bf16 as `mat`, or (quantised and read by Lin) left to the drafter. */
    int linear(const char* name, const std::vector<int64_t>& shape, int shard = RAD_SHARD_NONE,
               const std::vector<int64_t>& parts = {}) {
        RadEncoding e{};
        if (defer && m.df.served && weight_enc(b, name, &e) && e.n_planes > 1) {
            if (Dfly::lin_reads(e)) {
                ++m.df.n_quant;
                Decl self = *this;
                defer->push_back([self, name, shape, shard, parts]() mutable {
                    return self.mat(name, shape, shard, parts);
                });
                return RAD_OK;
            }
            char en[256];
            rad_enc_format(&e, en, sizeof en);
            m.df.why_buf = std::string("'") + name + "' is " + en +
                           ", which a draft linear does not read (bf16, int8 i8*bf16[1x128] "
                           "optionally /fwht128, IQ8R, or a form the rotated int8 GEMM decodes)";
            m.df.refuse(m.df.why_buf.c_str());
        }
        return mat(name, shape, shard, parts);
    }
    /* A gain, a bias a norm adds, a hyper-connection table: f32, widened from bf16 at load where
     * the checkpoint has it so (the norms and the HC arithmetic run in f32). */
    int f32(const char* name, const std::vector<int64_t>& shape, int shard = RAD_SHARD_NONE) {
        return put(name, RAD_F32, shape, grp_layer(layer), 0, shard);
    }
    /* One stored weight, at the encoding the model behind the builder holds it in.
     *
     * A plain weight is one declaration, at `want` where that is the stored float or an exact
     * widening of it, else at the stored dtype. A quantised weight is several planes (codes, a
     * scale or two, a codebook, a zero point), and only a kernel's layout can join planes into one
     * operand; with no op to name that kernel, each plane is declared as its own view, at its own
     * dtype and extents, the codes under the weight's name and the others as `<stem>.<role>`
     * (`blk.3.ffn_down_exps.7.scale` beside `.weight`, the spelling rad_block_moe_q.h uses).
     * Every view takes the weight's movement group. The block that will serve the weight declares
     * the views its ops take; these only keep the manifest whole.
     *
     * `shape` is the stored (whole) extent. A plain weight declared RAD_SHARD_ROW or _COL at more
     * than one rank takes this rank's share of dim 0 or dim 1 (and of each stacked row part);
     * a quantised one stays whole and unsharded: only the views of a declined drafter's weights come
     * through here; a served drafter's quantised linears are declared by its Lin, sliced (`linear`). */
    int put(const char* name, uint32_t want, const std::vector<int64_t>& shape,
            RadWeightGroup g, int optional = 0, int shard = RAD_SHARD_NONE,
            const std::vector<int64_t>& parts = {}) {
        if (world <= 1) shard = RAD_SHARD_NONE;
        ++m.n_weights;
        RadEncoding e{};
        const bool known = weight_enc(b, name, &e) && e.n_planes > 0;
        if (!known || e.n_planes == 1) {
            uint32_t dt = want;
            if (known) {
                const uint32_t have = e.plane[0].dtype;
                const bool widens = want == RAD_F32 && (have == RAD_BF16 || have == RAD_F16);
                if (!widens) dt = have;
            }
            std::vector<int64_t> dims(shape), rp(parts);
            if (shard == RAD_SHARD_ROW) {
                dims[0] /= world;
                for (int64_t& r : rp) r /= world;
            } else if (shard == RAD_SHARD_COL && dims.size() > 1) {
                dims[1] /= world;
            }
            if (shard != RAD_SHARD_ROW) rp.clear();   /* parts only say how rows split */
            RadWeightDecl wd = weight_decl(dt, {}, access, shard, g, rp.data(), (int)rp.size());
            wd.rank = (uint32_t)dims.size();
            for (size_t i = 0; i < dims.size(); ++i) wd.shape[i] = dims[i];
            wd.optional = optional;
            const rad_weight h = rad_decl_weight(b, name, &wd);
            if (h && rec) (*rec)[name] = h;
            return h ? RAD_OK : RAD_E_INVAL;
        }
        int64_t rows = 1, cols = 1;
        std::vector<int64_t> dims(shape);
        rad_enc_view((uint32_t)dims.size(), dims.data(), &rows, &cols);
        std::string stem(name);
        if (stem.size() > 7 && stem.compare(stem.size() - 7, 7, ".weight") == 0)
            stem.resize(stem.size() - 7);
        for (int k = 0; k < e.n_planes; ++k) {
            const RadEncPlane& pl = e.plane[k];
            int64_t pr = 0, pc = 0;
            rad_enc_plane_dims(&pl, rows, cols, &pr, &pc);
            /* Built from the declared name, so a view carries the scope its weight does. */
            const char* view = k == 0 ? name : m.nm.ckpt("%s.%s", stem.c_str(), pl.role);
            RadWeightDecl d = weight_decl(pl.dtype, { pr, pc }, access, RAD_SHARD_NONE, g, nullptr, 0);
            d.optional = optional;
            d.source = name;
            d.planes = pl.role;
            if (!rad_decl_weight(b, view, &d)) return RAD_E_INVAL;
        }
        return RAD_OK;
    }
};

/* ------------------------------------------------------------------ the drafter's manifest */
/* The drafter's gated MLA, declared as the checkpoint holds it. `scope` is
 * "dfly.blk.<l>", `ap` the checkpoint's `...self_attn`. */
static int attention(Decl& d, Names& nm, const Shape& s, const AttnGeom& a, const char* scope,
                     const char* ap, int* has_post = nullptr) {
    RadBuilder* b = d.b;
    auto n = [&](const char* leaf) { return nm.f("%s.%s", scope, leaf); };
    const char* q_a = n("attn_q_a.weight");
    const char* q_an = n("attn_q_a_norm.weight");
    const char* q_b = n("attn_q_b.weight");
    const char* kv_a = n("attn_kv_a.weight");
    const char* kv_an = n("attn_kv_a_norm.weight");
    const char* kv_b = n("attn_kv_b.weight");
    const char* gate = n("attn_gate.weight");
    const char* out = n("attn_output.weight");
    const char* post = n("attn_post_norm.weight");
    const char* sinks = n("attn_sinks.weight");
    RAD_ARCH_TRY(map_copy(b, q_a, nm.ckpt("%s.q_a_proj.weight", ap)));
    RAD_ARCH_TRY(map_copy(b, q_an, nm.ckpt("%s.q_a_layernorm.weight", ap)));
    RAD_ARCH_TRY(map_copy(b, q_b, nm.ckpt("%s.q_b_proj.weight", ap)));
    /* kv_a's rows are the latent (kv_lora) then the shared rotary key (qk_rope): one projection,
     * split by the reader, as the checkpoint keeps it (`kv_a_proj_with_mqa`). */
    RAD_ARCH_TRY(map_copy(b, kv_a, nm.ckpt("%s.kv_a_proj_with_mqa.weight", ap)));
    RAD_ARCH_TRY(map_copy(b, kv_an, nm.ckpt("%s.kv_a_layernorm.weight", ap)));
    /* kv_b's rows are a head's key (qk_nope) then its value (v), head after head. */
    RAD_ARCH_TRY(map_copy(b, kv_b, nm.ckpt("%s.kv_b_proj.weight", ap)));
    RAD_ARCH_TRY(map_copy(b, gate, nm.ckpt("%s.linear_gate.weight", ap)));
    RAD_ARCH_TRY(map_copy(b, out, nm.ckpt("%s.o_proj.weight", ap)));
    RAD_ARCH_TRY(map_copy(b, post, nm.ckpt("%s.post_proj_norm.weight", ap)));
    RAD_ARCH_TRY(map_copy(b, sinks, nm.ckpt("%s.learnable_sink_param", ap)));
    RAD_ARCH_TRY(d.linear(q_a, { s.q_lora, s.n_embd }));
    RAD_ARCH_TRY(d.f32(q_an, { s.q_lora }));
    /* Whole heads a rank at TP (as the trunk's sparse layers): q_b, kv_b and the gate by rows, the
     * sinks by entry, the output projection by columns; the rest replicated. */
    RAD_ARCH_TRY(d.linear(q_b, { a.q_width(), s.q_lora }, RAD_SHARD_ROW));
    RAD_ARCH_TRY(d.linear(kv_a, { s.kv_lora + a.qk_rope, s.n_embd }));
    RAD_ARCH_TRY(d.f32(kv_an, { s.kv_lora }));
    RAD_ARCH_TRY(d.mat(kv_b, { a.kv_width(), s.kv_lora }, RAD_SHARD_ROW));
    RAD_ARCH_TRY(d.linear(gate, { a.v_width(), s.n_embd }, RAD_SHARD_ROW));
    RAD_ARCH_TRY(d.linear(out, { s.n_embd, a.v_width() }, RAD_SHARD_COL));
    /* post_proj_norm is optional in vLLM's draft (present iff the checkpoint has it): a model
     * that has q_a and lacks it is declared without; a builder with no model declares it. */
    {
        RadEncoding e{};
        const bool model = weight_enc(b, q_a, &e);
        const bool post_on = !model || weight_enc(b, post, &e);
        if (has_post) *has_post = post_on;
        if (post_on) RAD_ARCH_TRY(d.f32(post, { s.n_embd }));
    }
    RAD_ARCH_TRY(d.f32(sinks, { a.heads }, RAD_SHARD_ROW));
    return RAD_OK;
}

/* A gated MLP: gate and up fused, gate rows first, as every block of the tree reads them.
 * `scope` is the declared stem, `mp` the checkpoint's prefix; `shexp` names the shared expert.
 * A width of 0 is read from the checkpoint's down projection, `ff_dflt` where no model answers. */
static int mlp(Decl& d, Names& nm, const Shape& s, const char* scope, const char* mp, int64_t ff,
               bool shexp, int64_t ff_dflt = 0) {
    RadBuilder* b = d.b;
    const char* gu = nm.f(shexp ? "%s.ffn_gate_up_shexp.weight" : "%s.ffn_gate_up.weight", scope);
    const char* dn = nm.f(shexp ? "%s.ffn_down_shexp.weight" : "%s.ffn_down.weight", scope);
    RAD_ARCH_TRY(map_concat(b, gu, { nm.ckpt("%s.gate_proj.weight", mp),
                                     nm.ckpt("%s.up_proj.weight", mp) }));
    RAD_ARCH_TRY(map_copy(b, dn, nm.ckpt("%s.down_proj.weight", mp)));
    if (ff <= 0) ff = d.extent(dn, 1, ff_dflt);
    /* At TP each rank a share of the width: gate_up's rows of each half, down's columns. A width
     * that does not divide is declared whole (drafter() then declines the drafter). */
    const int shard = d.world > 1 && ff % d.world == 0 ? 1 : 0;
    RAD_ARCH_TRY(d.linear(gu, { 2 * ff, s.n_embd }, shard ? RAD_SHARD_ROW : RAD_SHARD_NONE, { ff, ff }));
    RAD_ARCH_TRY(d.linear(dn, { s.n_embd, ff }, shard ? RAD_SHARD_COL : RAD_SHARD_NONE));
    return RAD_OK;
}

/* DFly2, the release's block drafter (`model.dfly_layers`): `dfly_num_hidden_layers` layers of
 * the sparse layers' attention geometry over the target's cache and selection, each with a dense
 * MLP and no hyper-connection, between a fusion of the target's hidden state with the token
 * embedding (`mtp_fusion`), a hidden-state correction and a confidence head. The transformers
 * port ignores these tensors and their forward is in the serving engines, so this declares them
 * as the checkpoint holds them, fused nowhere but an MLP's gate and up. Its groups follow the
 * trunk's layers. */
static int drafter(RadBuilder* b, Model& m) {
    Names& nm = m.nm;
    const Shape& s = m.s;
    const char* dp = "model.dfly_layers";
    /* Served, the drafter's weights are read every step; declared only, maybe never. The access
     * class is a placement hint and not part of the container (hyv4flash_convert_test). */
    const int access = m.df.served ? RAD_ACCESS_PER_TOKEN : RAD_ACCESS_RARE;
    m.df.post.clear();
    m.df.w.clear();
    m.df.n_quant = 0;
    auto& defer = m.df.defer;
    defer.clear();
    for (int64_t i = 0; i < s.dfly_layers; ++i) {
        const int grp = (int)(s.n_layer + i);
        Decl d{ b, m, grp, access, &m.df.w, s.world, &defer };
        const char* pre = nm.ckpt("%s.%lld", dp, (long long)i);
        const char* scope = nm.f("dfly.blk.%lld", (long long)i);
        const char* an = nm.f("%s.attn_norm.weight", scope);
        const char* fnorm = nm.f("%s.ffn_norm.weight", scope);
        RAD_ARCH_TRY(map_copy(b, an, nm.ckpt("%s.input_layernorm.weight", pre)));
        RAD_ARCH_TRY(map_copy(b, fnorm, nm.ckpt("%s.post_attention_layernorm.weight", pre)));
        RAD_ARCH_TRY(d.f32(an, { s.n_embd }));
        int post_on = 1;
        RAD_ARCH_TRY(attention(d, nm, s, s.sparse, scope, nm.ckpt("%s.self_attn", pre), &post_on));
        m.df.post.push_back(post_on);
        RAD_ARCH_TRY(d.f32(fnorm, { s.n_embd }));
        /* Use dfly_intermediate_size when stated, else read from the checkpoint down projection
         * (9216, three times the hidden size, in the release). */
        const int64_t ff_dflt = m.df.ff_cfg > 0 ? m.df.ff_cfg : 3 * s.n_embd;
        RAD_ARCH_TRY(mlp(d, nm, s, scope, nm.ckpt("%s.mlp", pre), 0, false, ff_dflt));
        const int64_t ff = d.extent(nm.f("%s.ffn_down.weight", scope), 1, ff_dflt);
        if (i == 0) m.df.ff = ff;
        if (ff != m.df.ff || ff % s.world)
            m.df.refuse(ff != m.df.ff ? "the draft layers' MLP widths differ"
                                      : "the draft MLP's width does not split evenly over the ranks");
    }
    Decl d{ b, m, (int)(s.n_layer + s.dfly_layers), access, &m.df.w, 1, &defer };
    const int64_t E = s.n_embd;
    /* The correction's linears split over the ranks as the drafter's own declare reads them
     * (hyv4flash_dfly.h): gate and up by rows, down by columns, logit_correction.out_proj by
     * vocabulary rows. A plain weight takes this rank's share here, which the drafter's bf16
     * gemm_nt reads directly; a quantised one stays whole and the drafter's Lin slices its views. */
    Decl ds{ b, m, (int)(s.n_layer + s.dfly_layers), access, &m.df.w, s.world, &defer };
    struct Entry {
        const char* name;
        const char* src;
        bool gain;
        int64_t rows, cols;
        bool linear;
        int shard;
    };
    std::vector<Entry> one = {
        { "dfly.fusion.weight", "mtp_fusion.eh_proj.weight", false, E, 2 * E, true, RAD_SHARD_NONE },
        { "dfly.fusion_embed_norm.weight", "mtp_fusion.enorm.weight", true, E, 0, false, RAD_SHARD_NONE },
        { "dfly.fusion_hidden_norm.weight", "mtp_fusion.hnorm.weight", true, E, 0, false, RAD_SHARD_NONE },
        { "dfly.fusion_gate", "mtp_fusion.gate", true, E, 0, false, RAD_SHARD_NONE },
    };
    if (m.df.fuse012) {
        one.push_back({ "dfly.fusion_gate1", "mtp_fusion.gate1", true, E, 0, false, RAD_SHARD_NONE });
        one.push_back({ "dfly.fusion_gate2", "mtp_fusion.gate2", true, E, 0, false, RAD_SHARD_NONE });
    }
    if (m.df.enable_hc) {
        const int64_t hc_ff = m.df.hc_ff > 0 ? m.df.hc_ff : E;
        const bool hc_split = s.world > 1 && hc_ff % s.world == 0;
        const int hc_row = hc_split ? RAD_SHARD_ROW : RAD_SHARD_NONE;
        const int hc_col = hc_split ? RAD_SHARD_COL : RAD_SHARD_NONE;
        one.push_back({ "dfly.correct_embed_norm.weight", "hidden_correction.embed_norm.weight", true, E, 0, false, RAD_SHARD_NONE });
        one.push_back({ "dfly.correct_hidden_norm.weight", "hidden_correction.hidden_norm.weight", true, E, 0, false, RAD_SHARD_NONE });
        one.push_back({ "dfly.correct_gate.weight", "hidden_correction.gate_proj.weight", false, hc_ff, 2 * E, true, hc_row });
        one.push_back({ "dfly.correct_up.weight", "hidden_correction.up_proj.weight", false, hc_ff, 2 * E, true, hc_row });
        one.push_back({ "dfly.correct_down.weight", "hidden_correction.down_proj.weight", false, E, hc_ff, true, hc_col });
    }
    if (m.df.enable_lc) {
        const int64_t lc_ff = m.df.lc_ff > 0 ? m.df.lc_ff : E;
        const int64_t lc_rank = m.df.lc_rank > 0 ? m.df.lc_rank : 128;
        const bool lc_split = s.world > 1 && lc_ff % s.world == 0;
        const int lc_row = lc_split ? RAD_SHARD_ROW : RAD_SHARD_NONE;
        const int lc_col = lc_split ? RAD_SHARD_COL : RAD_SHARD_NONE;
        const int lc_vocab_row = s.world > 1 ? RAD_SHARD_ROW : RAD_SHARD_NONE;
        one.push_back({ "dfly.logit_correct_embed_norm.weight", "logit_correction.embed_norm.weight", true, E, 0, false, RAD_SHARD_NONE });
        one.push_back({ "dfly.logit_correct_hidden_norm.weight", "logit_correction.hidden_norm.weight", true, E, 0, false, RAD_SHARD_NONE });
        one.push_back({ "dfly.logit_correct_gate.weight", "logit_correction.gate_proj.weight", false, lc_ff, 2 * E, true, lc_row });
        one.push_back({ "dfly.logit_correct_up.weight", "logit_correction.up_proj.weight", false, lc_ff, 2 * E, true, lc_row });
        one.push_back({ "dfly.logit_correct_down.weight", "logit_correction.down_proj.weight", false, lc_rank, lc_ff, true, lc_col });
        one.push_back({ "dfly.logit_correct_out.weight", "logit_correction.out_proj.weight", false, s.n_vocab, lc_rank, true, lc_vocab_row });
        if (m.df.own_head)
            one.push_back({ "dfly.output.weight", "lm_head.weight", false, s.n_vocab, E, true, lc_vocab_row });
        if (m.df.lc_slots > 0)
            one.push_back({ "dfly.logit_correct_slot_scale", "logit_correction.slot_scale", true, m.df.lc_slots, 0, false, RAD_SHARD_NONE });
    }
    one.push_back({ "dfly.output_norm.weight", "final_norm.weight", true, E, 0, false, RAD_SHARD_NONE });
    if (m.df.enable_conf) {
        const int64_t conf_in = E + (m.df.enable_lc && m.df.conf_with_lc ? m.df.lc_rank : 0);
        one.push_back({ "dfly.confidence.weight", "confidence_head.proj.weight", false, 1, conf_in, false, RAD_SHARD_NONE });
        one.push_back({ "dfly.confidence.bias", "confidence_head.proj.bias", true, 1, 0, false, RAD_SHARD_NONE });
    }
    for (const auto& w : one) {
        const char* name = nm.f("%s", w.name);
        RAD_ARCH_TRY(map_copy(b, name, nm.ckpt("%s.%s", dp, w.src)));
        Decl& dd = w.shard == RAD_SHARD_NONE ? d : ds;
        if (w.gain) RAD_ARCH_TRY(dd.f32(name, { w.rows }));
        else RAD_ARCH_TRY(w.linear ? dd.linear(name, { w.rows, w.cols }, w.shard)
                                   : dd.mat(name, { w.rows, w.cols }, w.shard));
    }
    /* A draft-owned embedding (vLLM loads `dfly_layers.embed_tokens` where the checkpoint has
     * one, else shares the target's). Declared only where the model has it. */
    {
        const char* name = nm.f("dfly.token_embd.weight");
        RAD_ARCH_TRY(map_copy(b, name, nm.ckpt("%s.embed_tokens.weight", dp)));
        RadEncoding e{};
        m.df.own_embed = weight_enc(b, name, &e);
        if (m.df.own_embed) RAD_ARCH_TRY(d.mat(name, { s.n_vocab, s.n_embd }));
    }
    /* A linear left to the drafter's own declare while it looked served: if it is not after all,
     * keep the planes as views, so the manifest stays whole. */
    if (!m.df.served) {
        for (auto& f : defer) RAD_ARCH_TRY(f());
        defer.clear();
    }
    return RAD_OK;
}

/* "25 29 .." -> "25/25, 29/29": each draft layer's cache layer / selection layer. */
static std::string dfly_layers_str(const Dfly& d) {
    std::string r;
    for (size_t i = 0; i < d.kv.size() && i < d.idx.size(); ++i)
        r += (i ? ", " : "") + std::to_string(d.kv[i]) + "/" + std::to_string(d.idx[i]);
    return r;
}

/* ------------------------------------------------------------------ declare */
/* The KV groups, each declared right before the first op that claims its block size (the first
 * op after a group that carries `block_size` binds it, rad_builder.cpp find_kv_consumer). */
static rad_kvgroup latent_group(RadBuilder* b, Names& nm, bool sliding, int64_t window,
                                int64_t row, bool i8 = false, int64_t L = 0, int64_t R = 0) {
    RadKVGroupDecl d{};
    d.kind = sliding ? RAD_KV_WINDOW : RAD_KV_FULL;
    d.dtype = RAD_BF16;
    /* the int8 latent row, [L codes | L/128 f32 scales | R bf16], declared as a RAD_I8
     * group at the honest head_dim with its own row, so the pool, the host tier, the checkpoint
     * slot and the loan size from rad_kv_layer_bytes. The sliding group stays bf16. */
    if (i8 && !sliding) {
        d.dtype = RAD_I8;
        d.state_dim[0] = L + 4 * (L / 128) + 2 * R;
    }
    d.window = sliding ? window : 0;
    d.n_head_kv = 1;
    d.head_dim = row / 2;
    return rad_decl_kv_group(b, nm.f(sliding ? "kv_latent_sliding" : "kv_latent_sparse"), &d);
}

static int buffers(RadBuilder* b, Model& m) {
    auto& s = m.s;
    auto& g = m.g;
    auto& nm = m.nm;
    const int64_t T = g.max_tok, E = s.n_embd;
    auto bf = [&](const char* n, std::initializer_list<int64_t> shape) {
        return decl_b(b, nm.f("%s", n), RAD_BF16, shape);
    };
    m.tr.h = bf("streams", { T, s.hc * E });
    m.tr.x = bf("hc_x", { T, E });
    m.tr.post = decl_b(b, nm.f("hc_post"), RAD_F32, { T, s.hc });
    m.tr.xn = bf("block_in", { T, E });
    m.tr.y = bf("block_out", { T, E });
    m.x0 = bf("embed", { T, E });
    /* the drafter's query pass reads this plane's anchor rows written by an earlier trunk
     * step, so it persists only when the drafter is served; without a drafter every reader
     * (head, taps, unpack, calibration) reads it inside its own step. */
    m.final_hidden = decl_b(b, nm.f("final_hidden"), RAD_BF16, { T, E },
                            m.df.served ? RAD_BUF_PERSIST : RAD_BUF_TRANSIENT);
    m.logit_input = bf("logit_input", { g.max_logit_rows, E });
    m.logits = decl_b(b, nm.f("logits"), RAD_F32, { g.max_logit_rows, g.n_vocab });
    if (!m.tr.h || !m.tr.x || !m.tr.post || !m.tr.xn || !m.tr.y || !m.x0 || !m.final_hidden ||
        !m.logit_input || !m.logits)
        return RAD_E_INVAL;
    RAD_ARCH_TRY(rad_declare_logits(b, m.logits));
    bool any_sparse = false, any_sliding = false, any_moe = false, any_dense = false;
    for (int64_t l = 0; l < s.n_layer; ++l) {
        (s.is_sliding[(size_t)l] ? any_sliding : any_sparse) = true;
        (s.is_moe[(size_t)l] ? any_moe : any_dense) = true;
    }
    m.cu_prefill = decl_b(b, nm.f("cu_prefill"), RAD_I32, { g.max_seqs + 1 });
    if (!m.cu_prefill) return RAD_E_INVAL;
    if (any_sparse)
        RAD_ARCH_TRY(m.aw_sparse.declare(b, nm, s, s.sparse_r, T, m.cu_prefill, "sparse"));
    if (any_sliding)
        RAD_ARCH_TRY(m.aw_sliding.declare(b, nm, s, s.sliding_r, T, m.cu_prefill, "sliding"));
    if (any_sparse) RAD_ARCH_TRY(m.iw.declare(b, nm, s, g));
    if (any_moe) RAD_ARCH_TRY(m.mw.declare(b, nm, s, g, m.arm));
    if (any_dense) {
        m.dense_gu = bf("dense_gate_up", { T, 2 * s.n_ff_r });
        /* the product plane is declared nowhere here. Where the gate writes the codes
         * itself (GatedMlp::gfuse) no op writes or reads a bf16 product, and a plane in the model's
         * wire is arena held for the whole program; GatedMlp::declare declares it into `dense_ff`
         * once, for every layer, the first time a layer takes the unfused pair. The shared expert's
         * plane of a MoE layer (`m.mw.sff`) works the same way and gets its slot passed the same
         * way -- both are the model's, because a plane in a wire is charged for the whole program. */
        m.dense_out = bf("dense_out", { T, E });
        if (!m.dense_gu || !m.dense_out) return RAD_E_INVAL;
    }
    m.ew.all = &m.eg_all;
    if (!s.engram_layers.empty()) RAD_ARCH_TRY(m.ew.declare(b, nm, s, g));
    return RAD_OK;
}

static int trunk_layer(RadBuilder* b, Model& m, int l, MoeQ::Src* msrc,
                       const RadControlVector* cvec) {
    Names& nm = m.nm;
    const Shape& s = m.s;
    const Geom& g = m.g;
    const int64_t T = g.max_tok, E = s.n_embd;
    Layer& lay = m.layers[(size_t)l];
    lay.sliding = s.is_sliding[(size_t)l] != 0;
    const auto grp = grp_layer(l);
    const char* pre = nm.ckpt("model.layers.%d", l);
    const char* ap = nm.ckpt("%s.self_attn", pre);

    for (size_t i = 0; i < s.engram_layers.size(); ++i)
        if (s.engram_layers[i] == l) {
            lay.engram = (int)i;
            Engram& eg = m.engrams[i];
            RAD_ARCH_TRY(eg.declare(b, nm, s, g, l, s.engram_rows[i], m.ew, m.tr.h, m.kv_engram));
        }
    RAD_ARCH_TRY(lay.t_stream_in.declare(b, nm, T, "stream_in", l, RAD_BF16, s.hc * E, m.tr.h));

    RAD_ARCH_TRY(lay.hc_attn.declare(b, nm, s, T, nm.f("blk.%d.hc_attn", l),
                                     nm.ckpt("%s.hc_attn_layer.hc_pre.hc_fn", pre),
                                     nm.ckpt("%s.hc_attn_layer.hc_pre.hc_base", pre),
                                     nm.ckpt("%s.hc_attn_layer.hc_pre.hc_scale", pre), grp, false,
                                     m.tr.h, m.tr.x, m.tr.post));
    RAD_ARCH_TRY(lay.t_attn_x.declare(b, nm, T, "attn_hc_x", l, RAD_BF16, E, m.tr.x));
    RAD_ARCH_TRY(lay.t_attn_post.declare(b, nm, T, "attn_hc_post", l, RAD_F32, s.hc, m.tr.post));
    lay.attn_gain = decl_f32(b, nm.f("blk.%d.attn_norm.weight", l),
                             nm.ckpt("%s.input_layernorm.weight", pre), { E }, grp);
    if (!lay.attn_gain) return RAD_E_INVAL;
    lay.op_attn_norm = decl_rmsnorm(b, T, E, s.eps, lay.attn_gain, m.tr.x, m.tr.xn);
    HY4_NEED(lay.op_attn_norm, "rmsnorm");
    /* on an Engram layer, fuse engram_gate -> hc_attn.pre -> attn_norm [-> rotated int8 codes]. */
    if (lay.engram >= 0) {
        Engram& eg = m.engrams[(size_t)lay.engram];
        const bool calib_on = m.calib.on() || calib_dir() != nullptr;
        const Codes::Pair* ep = nullptr;
        if (Engram::can_attn_fuse(b, s, T, calib_on) && E % 128 == 0) {
            const CodeForm f = lay.attn.premap_in(b, nm, s, l, ap);
            Codes* cs = codes_of(b);
            if (cs && f.i8 && f.rot && f.g8 == RAD_SCALE_GROUP) ep = cs->get(E, f.g8, "junc_attn_in");
        }
        RAD_ARCH_TRY(eg.declare_attn_fuse(b, lay.hc_attn, lay.attn_gain, m.tr.xn, m.tr.post, ep,
                                          calib_on));
    }
    /* The previous layer's junction into this connection (one with an Engram in front of it,
     * or a steered layer whose projection modifies `m.tr.h` between `j_end` and the next layer,
     * declared its tail 0 form behind the previous layer). */
    if (l > 0 && lay.engram < 0 && !m.layers[(size_t)l - 1].j_end &&
        !m.layers[(size_t)l - 1].proj.steered()) {
        Layer& pv = m.layers[(size_t)l - 1];
        const Codes::Pair* jp = nullptr;
        if (E % 128 == 0) {
            const CodeForm f = lay.attn.premap_in(b, nm, s, l, ap);
            Codes* cs = codes_of(b);
            if (cs && f.i8 && f.rot && f.g8 == RAD_SCALE_GROUP) jp = cs->get(E, f.g8, "junc_attn_in");
        }
        RAD_ARCH_TRY(pv.j_end.declare(b, s, g, T, m.tr, pv.ffn.junction_a(), pv.ffn.junction_b(),
                                      pv.ffn.post_gain, &lay.hc_attn, lay.attn_gain, m.tr.xn,
                                      pv.ffn.op_join, pv.ffn.op_ar, jp));
    }

    /* The layer's latent group, declared before its first store; a sparse layer's indexer
     * groups before the first pool. */
    rad_kvgroup& kv = lay.sliding ? m.kv_sliding : m.kv_sparse;
    const bool first_kv = !kv;
    const AttnGeom& a = s.local(lay.sliding);
    if (!kv) kv = latent_group(b, nm, lay.sliding, s.window, s.kv_lora + a.qk_rope, s.kv_i8,
                               s.kv_lora, a.qk_rope);
    if (!kv) return RAD_E_INVAL;
    const int64_t block = lay.sliding ? (int64_t)RAD_KV_BLOCK : s.ix_pool;
    const bool entered_j = (l > 0 && lay.engram < 0 && (bool)m.layers[(size_t)l - 1].j_end &&
                            m.layers[(size_t)l - 1].j_end.tail);
    const bool entered_eg =
        (lay.engram >= 0 && (bool)m.engrams[(size_t)lay.engram].op_gate_ihc_attn);
    const ActQ* in_codes =
        entered_j ? m.layers[(size_t)l - 1].j_end.codes_if()
                  : (entered_eg ? m.engrams[(size_t)lay.engram].attn_codes_if() : nullptr);
    RAD_ARCH_TRY(lay.attn.declare(b, nm, s, g, l, lay.sliding,
                                  lay.sliding ? m.aw_sliding : m.aw_sparse, m.tr.xn, m.tr.y, kv,
                                  block, ap, first_kv, in_codes));
    if (!lay.sliding) {
        if (!m.kv_tail) {
            RadKVGroupDecl d{};
            d.kind = RAD_KV_LINEAR;
            d.dtype = RAD_BF16;
            d.n_head_kv = 1;
            d.state_dim[0] = m.iw.ring;
            d.state_dim[1] = s.ix_dim;
            m.kv_tail = rad_decl_kv_group(b, nm.f("kv_index_tail"), &d);
            if (!m.kv_tail) return RAD_E_INVAL;
        }
        const bool first_ix = !m.kv_index;
        if (!m.kv_index) {
            /* One pooled key of ix_dim a page of four token slots: four rows of ix_dim / 4,
             * K and V halves of ix_dim / 8 each. */
            RadKVGroupDecl d{};
            d.kind = RAD_KV_FULL;
            d.dtype = RAD_BF16;
            d.n_head_kv = 1;
            d.head_dim = s.ix_dim / 8;
            if (s.ix_fp8) {
                /* dsa_pool's packed page: 128 E4M3 (or int8) codes and the f32 scale, four rows of
                 * 34 bytes (GLM's kv_dsa_index). */
                d.dtype = RAD_U8;
                d.head_dim = 17;
            }
            m.kv_index = rad_decl_kv_group(b, nm.f("kv_index_keys"), &d);
            if (!m.kv_index) return RAD_E_INVAL;
            /* The scorer reads every group of the history every step: resident. */
            RAD_ARCH_TRY(rad_kv_group_dense_read(b, m.kv_index));
        }
        RAD_ARCH_TRY(lay.ix.declare(b, nm, s, g, l, m.iw, m.tr.xn, lay.attn.w.qa, m.kv_index,
                                    m.kv_tail, kv, ap, first_ix));
        RAD_ARCH_TRY(m.df.declare_snap(b, nm, s, g, l, m.iw));
    }
    RAD_ARCH_TRY(lay.attn.declare_core(b, nm, ap, lay.sliding ? 0 : m.iw.sel,
                                       lay.sliding ? 0 : m.iw.len, lay.sliding ? 0 : m.iw.nsel));
    if (l + 1 == s.n_layer) {
        m.pack_h = decl_copy(b, T, s.hc * E, RAD_BF16, m.tr.h, m.tr.h);
        m.pack_post = decl_copy(b, T, s.hc, RAD_F32, m.tr.post, m.tr.post);
        HY4_NEED(m.pack_h && m.pack_post, "cast (last layer streams and post)");
    }
    RAD_ARCH_TRY(lay.hc_attn.declare_post(b, s, T, m.tr.h, m.tr.post, m.tr.y));
    RAD_ARCH_TRY(lay.t_mid.declare(b, nm, T, "resid_mid", l, RAD_BF16, s.hc * E, m.tr.h));

    RAD_ARCH_TRY(lay.hc_ffn.declare(b, nm, s, T, nm.f("blk.%d.hc_ffn", l),
                                    nm.ckpt("%s.hc_mlp_layer.hc_pre.hc_fn", pre),
                                    nm.ckpt("%s.hc_mlp_layer.hc_pre.hc_base", pre),
                                    nm.ckpt("%s.hc_mlp_layer.hc_pre.hc_scale", pre), grp, false,
                                    m.tr.h, m.tr.x, m.tr.post));
    RAD_ARCH_TRY(lay.t_ffn_x.declare(b, nm, T, "ffn_hc_x", l, RAD_BF16, E, m.tr.x));
    RAD_ARCH_TRY(lay.t_ffn_post.declare(b, nm, T, "ffn_hc_post", l, RAD_F32, s.hc, m.tr.post));
    lay.ffn_gain = decl_f32(b, nm.f("blk.%d.ffn_norm.weight", l),
                            nm.ckpt("%s.post_attention_layernorm.weight", pre), { E }, grp);
    if (!lay.ffn_gain) return RAD_E_INVAL;
    lay.op_ffn_norm = decl_rmsnorm(b, T, E, s.eps, lay.ffn_gain, m.tr.x, m.tr.xn);
    HY4_NEED(lay.op_ffn_norm, "rmsnorm");
    const Codes::Pair* jq = nullptr;
    if (E % 128 == 0) {
        const CodeForm f = lay.ffn.premap_in(b, nm, s, l);
        Codes* cs = codes_of(b);
        if (cs && f.i8 && f.rot && f.g8 == RAD_SCALE_GROUP) jq = cs->get(E, f.g8, "junc_ffn_in");
    }
    RAD_ARCH_TRY(lay.j_mid.declare(b, s, g, T, m.tr, lay.attn.w.o, 0, lay.attn.post_gain,
                                   &lay.hc_ffn, lay.ffn_gain, m.tr.xn, 0, lay.attn.op_ar, jq));
    RAD_ARCH_TRY(lay.t_ffn_in.declare(b, nm, T, "ffn_in_norm", l, RAD_BF16, E, m.tr.xn));
    RAD_ARCH_TRY(lay.ffn.declare(b, nm, s, g, l, m.tr.xn, m.tr.y, m.mw, m.dense_gu, &m.dense_ff,
                                 m.dense_out, msrc, lay.j_mid.codes_if(), &m.mw.sff));
    RAD_ARCH_TRY(lay.hc_ffn.declare_post(b, s, T, m.tr.h, m.tr.post, m.tr.y));
    /* An Engram opens the next layer, or a control-vector projection steers this layer's residual
     * streams before the next layer / final head reads them: the junction stops behind the write
     * (tail 0) so `lay.proj` runs on `m.tr.h` before the consumer reads it. */
    bool need_tail0 = m.proj_on != 0 &&
                      (HcProject::layer_active(cvec, l) ||
                       (cvec && cvec->mode == RAD_CVEC_MODE_CAST && HcCastAdd::eligible(g, l, cvec)));
    for (int e : s.engram_layers)
        if (e == l + 1) need_tail0 = true;
    if (need_tail0)
        RAD_ARCH_TRY(lay.j_end.declare(b, s, g, T, m.tr, lay.ffn.junction_a(),
                                       lay.ffn.junction_b(), lay.ffn.post_gain, nullptr, 0, 0,
                                       lay.ffn.op_join, lay.ffn.op_ar, nullptr));
    /* The projection reads the streams after this layer's final write, so it is declared after
     * j_end / hc_ffn.declare_post and before the next reader, t_resid. */
    RAD_ARCH_TRY(lay.proj.declare(b, nm.f("blk.%lld.proj", (long long) l),
                                  g, l, cvec, m.proj_on, m.tr.h, s.hc, 0, m.tgate_row_gates));
    /* The stream the projection reads, for deriving a vector from real prompts. Gated by
     * RADIANCE_HY4_CVEC_TAPS, not RADIANCE_HY4_TAPS: the full tap set costs a ~12.4 GiB arena. */
    /* Gate the declare itself, not Tap::declare's `force`: `force` is checked only when taps are
     * off, so passing cvec_taps_on() there declared the cvec buffer under plain
     * RADIANCE_HY4_TAPS=1 as well, adding ~225 MB to an arena that already does not fit. */
    if (cvec_taps_on())
        RAD_ARCH_TRY(lay.t_cvec.declare(b, nm, kCvecTapRows, "cvec", l, RAD_BF16, s.hc * E,
                                        m.tr.h, true));
    RAD_ARCH_TRY(lay.t_resid.declare(b, nm, T, "resid", l, RAD_BF16, s.hc * E, m.tr.h));
    RAD_ARCH_TRY(m.calib.layer(b, g, s, l, m.tr.xn, lay.attn, !lay.sliding, lay.ffn,
                               lay.engram >= 0 ? &m.engrams[(size_t)lay.engram] : nullptr));
    return RAD_OK;
}

/* This rank's share of the model (Shape's comment): whole heads a rank on both
 * attention kinds, the dense MLP's and the shared expert's widths evenly. 1, 2 or 4 ranks. The
 * routed experts' placement follows their format (Ffn::place). */
static int split_ranks(Shape& s, int world, int rank) {
    s.world = world;
    s.rank = rank;
    if (world != 1 && world != 2 && world != 4) {
        fprintf(stderr, "radiance: hyv4flash: --tp %d; the head and width splits are built for 1, "
                        "2 or 4 ranks\n", world);
        return RAD_E_UNSUPPORTED;
    }
    s.sparse_r = s.sparse;
    s.sliding_r = s.sliding;
    s.n_ff_r = s.n_ff;
    s.n_ff_shared_r = s.n_ff_shared;
    s.n_expert_r = s.n_expert;
    s.n_ff_exp_r = s.n_ff_exp;
    bool any_sparse = false, any_sliding = false, any_moe = false, any_dense = false;
    for (int64_t l = 0; l < s.n_layer; ++l) {
        (s.is_sliding[(size_t)l] ? any_sliding : any_sparse) = true;
        (s.is_moe[(size_t)l] ? any_moe : any_dense) = true;
    }
    const struct { bool on; const char* what; int64_t n; } parts[] = {
        { any_sparse, "the sparse layers' attention heads", s.sparse.heads },
        { any_sliding, "the sliding layers' attention heads", s.sliding.heads },
        { any_dense, "the dense MLP's intermediate_size", s.n_ff },
        { any_moe, "the shared expert's width", s.n_ff_shared },
        { true, "the vocabulary (lm_head)", s.n_vocab },
    };
    for (const auto& p : parts)
        if (p.on && p.n % world) {
            fprintf(stderr, "radiance: hyv4flash: %s (%lld) do not split evenly over %d ranks\n",
                    p.what, (long long)p.n, world);
            return RAD_E_UNSUPPORTED;
        }
    s.sparse_r.heads = s.sparse.heads / world;
    s.sliding_r.heads = s.sliding.heads / world;
    s.n_ff_r = s.n_ff / world;
    s.n_ff_shared_r = s.n_ff_shared / world;
    return RAD_OK;
}

/* The prefill_tail derivation's layout (abi/rad_runtime.h, RadBatch::prefill_tail_h; written by
 * core/sched/derive.cpp, d_prefill_tail): [rows, decode_rows, cu[S+1], prefill_cu[P+1],
 * original_row[m], position[m], three rotary planes of m when the step carries rope_pos (an
 * encoder is declared), ckpt_cu[3] when it carries ckpt_cut]. The reader in step() and the
 * capacity declare() gives the buffer both take their offsets from here. */
struct TailLayout {
    int64_t cu, pf_cu, ids, pos, rope, ckpt, end;
    TailLayout(int64_t S, int64_t P, int64_t m, bool rope_planes)
        : cu(2), pf_cu(cu + S + 1), ids(pf_cu + P + 1), pos(ids + m), rope(pos + m),
          ckpt(rope + (rope_planes ? 3 * m : 0)), end(ckpt + 3) {}
};

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx || ctx->is_draft || ctx->rank < 0 || ctx->rank >= MAX_RANKS ||
        rad_build_slot(ctx) < 0 || rad_build_slot(ctx) >= MAX_SLOTS)
        return RAD_E_INVAL;
    if (ctx->kv_dtype != RAD_DT_INVALID && ctx->kv_dtype != RAD_BF16 && ctx->kv_dtype != RAD_I8)
        return refuse("the latent cache is int8 or bf16; run with --kv-cache-dtype i8 or bf16");
    const bool sizing = ctx->shape_probe != 0;
    /* A calibration run records into host squares and files from its declare's sites; a sizing
     * declare of it would pin those again. Its levels are dropped (the engine notes it and lends
     * nothing): a calibration run is not served for speed. */
    if (sizing && ctx->calib_dir && *ctx->calib_dir) return RAD_E_UNSUPPORTED;
    auto& slot = sizing ? probe_model : models[rad_build_slot(ctx)];
    slot = std::make_unique<Model>();
    Model& m = *slot;
    m.nm = Names(ctx->scope);
    Names& nm = m.nm;
    Shape& s = m.s;
    Geom& g = m.g;
    if (!sizing) RAD_ARCH_TRY(map_cli_to_env(ctx));   /* before the first block reads RADIANCE_CALIB_* */
    RAD_ARCH_TRY(read_shape(s, meta));
    s.kv_i8 = ctx->kv_dtype == RAD_I8;   /* the sparse latent group's row form */
    RAD_ARCH_TRY(split_ranks(s, ctx->world_size ? ctx->world_size : 1, ctx->rank));
    s.calib_lo = ctx->calib_layer_lo;
    s.calib_hi = ctx->calib_layer_hi;
    RAD_ARCH_TRY(geom_from(g, meta, ctx, "bf16", RAD_BF16));
    m.df.configure(b, meta, s, ctx);   /* before the trunk: the snapshots follow its indexers */
    /* The producers write bf16 planes only: a bf16 trunk linear reads them, an int8 one quantises
     * its input itself into the rank's code pair (Lin), declared at the first one. */
    g.w_bf16 = true;
    m.codes.b = b;
    m.codes.nm = &nm;
    m.codes.rows = g.max_tok;
    const CodesScope codes_scope(&m.codes);
    {
        const char* e = std::getenv("RADIANCE_HY4_PREFILL");
        m.force_absorbed = e && !std::strcmp(e, "absorbed");
        /* The indexer's numerics: HF's (the default) or vLLM's FWHT + FP8 (hyv4flash_indexer.h). */
        const char* ix = std::getenv("RADIANCE_HY4_INDEXER");
        if (ix && *ix && std::strcmp(ix, "exact") && std::strcmp(ix, "fp8") &&
            std::strcmp(ix, "int8"))
            return refuse("RADIANCE_HY4_INDEXER is 'exact' (the default), 'fp8' or 'int8'");
        s.ix_i8 = ix && !std::strcmp(ix, "int8");
        s.ix_fp8 = s.ix_i8 || (ix && !std::strcmp(ix, "fp8"));   /* the packed-page wiring */
        if (s.ix_fp8 && s.ix_dim != 128)
            return refuse("RADIANCE_HY4_INDEXER=fp8/int8 needs an indexer head of 128 (the packed page)");
    }

    /* The token embedding and the head. The release ships its own lm_head (`tie_word_embeddings`
     * false); a tied fine-tune reads the embedding. The reference runs the head in f32: the
     * logits are f32 accumulations over the bf16 rows. */
    const char* token = nm.f("token_embd.weight");
    const char* headn = nm.f("output.weight");
    RAD_ARCH_TRY(map_copy(b, token, "model.embed_tokens.weight"));
    RAD_ARCH_TRY(map_copy_alt(b, headn, "lm_head.weight", "model.embed_tokens.weight"));
    if (!is_plain_bf16(b, token))
        return refuse("the token embedding is read by embed_lookup as plain bf16; convert it "
                      "without a recipe rule");
    /* The head is bf16 or what a recipe made of it: declared over all its planes at the codes'
     * dtype, read by the `logits_gemm` whose layout takes that encoding (int8 codes with a bf16
     * scale per [1 x 128], qwen4exp_fp8's head). */
    {
        RadEncoding e{};
        if (weight_enc(b, headn, &e) && !is_plain_bf16(b, headn) && !linear_is_w8(e)) {
            char en[256];
            rad_enc_format(&e, en, sizeof en);
            fprintf(stderr, "radiance: hyv4flash: the lm_head is %s; it is served bf16 or int8 "
                            "(i8*bf16[1x128], unrotated)\n", en);
            return RAD_E_DTYPE;
        }
    }
    /* The embedding is replicated (no reduction behind the lookup); the head is split by
     * vocabulary, each rank's logits [rows, n_vocab / world] (Geom::n_vocab, vocab_off). */
    m.token = decl_w(b, token, RAD_BF16, { s.n_vocab, s.n_embd }, RAD_ACCESS_VOCAB, RAD_SHARD_NONE,
                     grp_model());
    m.head = decl_w(b, headn, weight_codes_dtype(b, headn, RAD_BF16), { g.n_vocab, s.n_embd },
                    RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());
    m.final_gain = decl_f32(b, nm.f("output_norm.weight"), "model.norm.weight", { s.n_embd },
                            grp_model());
    if (!m.token || !m.head || !m.final_gain) return RAD_E_INVAL;
    m.n_weights += 3;

    /* The routed arms' format, before any buffer (MoeQ::probe maps each probed expert). */
    std::vector<MoeQ::Src> msrc((size_t)s.n_layer);
    bool any_quant = false, calib = false;
    for (int l = 0; l < (int)s.n_layer; ++l)
        if (s.is_moe[(size_t)l]) {
            RAD_ARCH_TRY(Ffn::probe(b, nm, s, l, &msrc[(size_t)l]));
            const int arm = Ffn::arm(msrc[(size_t)l]);
            any_quant = any_quant || arm != kArmBf16;
            m.arm = std::max(m.arm, arm);   /* one int8 layer makes the arm int8 */
            calib = calib || msrc[(size_t)l].cfg.calib;
        }
    /* bf16 experts and a calibration run whole a rank, quantised ones a slice of every expert's
     * width (Ffn::place); the probe read layer l's first expert this rank maps either way. */
    RAD_ARCH_TRY(Ffn::place(s, calib || !any_quant));
    for (int l = 0; l < (int)s.n_layer; ++l)
        if (s.is_moe[(size_t)l]) Ffn::apply(s, msrc[(size_t)l].cfg);

    /* Pictures: the tower is served wherever the checkpoint has one and the caller left room for
     * a pass (--mm-max-patches; rad-convert declares it too, so the container carries it). The
     * trunk then rotates at the step's three-component positions (PLAN D6), which only a program
     * declaring an encoder is handed. */
    const bool vit_weights = s.v_layers > 0 && s.v_embd > 0 && s.v_patch > 0 &&
                             s.v_merge > 0 && ctx->max_enc_patches > 0;
    /* Served when the config states what the tower and the 3-D positions need; otherwise the
     * weights alone are declared (a converted container still carries them), and why is noted. */
    const char* why_not = !vit_weights ? nullptr
        : (s.mrope_sliding.empty() || s.mrope_sparse.empty()) ? "no mrope_section for both layer kinds"
        : s.v_heads <= 0 ? "no vision_config.num_attention_heads"
        : (s.image_token < 0 || s.video_token < 0) ? "no image_token_id / video_token_id"
        : nullptr;
    const bool vit = vit_weights && !why_not;
    s.mrope = vit;
    RAD_ARCH_TRY(buffers(b, m));
    m.proj_on = HcProject::declare_mask(b, nm.f("projection_on"), g, ctx->cvec);
    m.tgate_row_gates = HcProject::declare_row_gates(b, nm.f("tgate_row_gates"), g, ctx->cvec);
    const int64_t T = g.max_tok, E = s.n_embd;
    m.embed = mk(b, "embed_lookup",
                 { RAD_RANGE("M", 1, T), RAD_INT("n_embd", E), RAD_INT("n_vocab", s.n_vocab),
                   RAD_STR("dtype", "bf16") },
                 { m.token }, {}, { m.x0 });
    if (vit) {
        /* The encoder's rows replace their placeholders' lookups (spec §11). */
        m.mm_rows = decl_b(b, nm.f("mm_rows"), RAD_BF16, { T, E });
        if (!m.mm_rows) return RAD_E_INVAL;
        /* The core's rows (a raw operand) into a buffer the reduction may write. */
        m.op_mm_copy = mk(b, "cast",
                          { RAD_RANGE("M", 1, T), RAD_INT("n", E), RAD_STR("from", "bf16"),
                            RAD_STR("to", "bf16") },
                          {}, {}, { m.mm_rows });
        int arc = RAD_OK;
        m.op_mm_reduce = decl_all_reduce(b, g, E, m.mm_rows, &arc);
        RAD_ARCH_TRY(arc);
        m.op_mm_scatter = mk(b, "scatter_rows",
                             { RAD_RANGE("M", 1, T), RAD_INT("n", E), RAD_STR("dtype", "bf16") },
                             {}, { m.mm_rows, m.x0 }, { m.x0 });
        HY4_NEED(m.op_mm_copy && m.op_mm_scatter, "the media rows' cast and scatter_rows");
    }
    HY4_NEED(m.embed, "embed_lookup");
    m.stream_hc_enter = (s.hc >= 2 && s.hc <= 8 && rad_op_declared(b, "hc_enter"));
    if (m.stream_hc_enter) {
        m.op_stream = mk(b, "hc_enter",
                         { RAD_RANGE("M", 1, T), RAD_INT("n", E), RAD_INT("hc", s.hc),
                           RAD_STR("dtype", "bf16") },
                         {}, { m.x0 }, { m.tr.h });
        HY4_NEED(m.op_stream, "hc_enter");
    } else {
        m.op_stream = decl_copy(b, T, E, RAD_BF16, m.x0, m.tr.h);
        HY4_NEED(m.op_stream, "cast");
    }
    /* One rebase a step for every layer's prefill attention, declared where step() issues it. */
    m.op_rebase = mk(b, "sub_i32", { RAD_RANGE("M", 1, g.max_seqs + 1) }, {}, {}, { m.cu_prefill });
    HY4_NEED(m.op_rebase, "sub_i32");
    RAD_ARCH_TRY(m.t_embed.declare(b, nm, T, "embed", -1, RAD_BF16, E, m.x0));

    if (!s.engram_layers.empty()) {
        /* one CONV state for all four Engram layers -- the last ngram - 1 token ids, i32, the
         * same for each of them, since they hash the same tokens. The first Engram layer binds it
         * and the last one's engram_ids advances it once a step; the group has one bound layer, so
         * a checkpoint or a rollback copies one window per sequence, not four. */
        RadKVGroupDecl d{};
        d.kind = RAD_KV_CONV;
        d.dtype = RAD_I32;
        d.conv_width = s.engram_ngram;
        d.n_head_kv = 1;
        d.head_dim = 1;
        m.kv_engram = rad_decl_kv_group(b, nm.f("kv_engram_tokens"), &d);
        if (!m.kv_engram) return RAD_E_INVAL;
        if (s.engram_pad < 0) return refuse("the config has Engram layers and no engram_pad_id");
    }
    RAD_ARCH_TRY(m.calib.begin(b, nm, g, ctx, s, m.mw.lat.x));
    m.engrams.resize(s.engram_layers.size());
    m.layers.resize((size_t)s.n_layer);
    for (int l = 0; l < (int)s.n_layer; ++l)
        RAD_ARCH_TRY(trunk_layer(b, m, l, &msrc[(size_t)l], ctx->cvec));

    /* The head: the streams' collapse, the final norm, the lm_head over the sampled rows. */
    RAD_ARCH_TRY(m.hc_head.declare(b, nm, s, T, nm.f("hc_head"), "model.hc_head.hc_head_fn",
                                   "model.hc_head.hc_head_base", "model.hc_head.hc_head_scale",
                                   grp_model(), true, m.tr.h, m.tr.x, 0));
    RAD_ARCH_TRY(m.t_hc_head.declare(b, nm, T, "hc_head_out", -1, RAD_BF16, E, m.tr.x));
    m.op_norm = decl_rmsnorm(b, T, E, s.eps, m.final_gain, m.tr.x, m.final_hidden);
    if (m.op_norm && !m.layers.empty() && !m.layers.back().j_end && !m.layers.back().proj.steered()) {
        Layer& lt = m.layers.back();
        RAD_ARCH_TRY(lt.j_end.declare(b, s, g, T, m.tr, lt.ffn.junction_a(), lt.ffn.junction_b(),
                                      lt.ffn.post_gain, &m.hc_head, m.final_gain, m.final_hidden,
                                      lt.ffn.op_join, lt.ffn.op_ar, nullptr));
    }
    RAD_ARCH_TRY(m.t_final.declare(b, nm, T, "final_hidden", -1, RAD_BF16, E, m.final_hidden));
    m.unpack_hidden = decl_copy(b, T, E, RAD_BF16, m.final_hidden, m.final_hidden);
    HY4_NEED(m.unpack_hidden, "cast (last layer hidden)");
    m.op_gather = mk(b, "gather_rows",
                     { RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n", E),
                       RAD_STR("dtype", "bf16") },
                     {}, { m.final_hidden }, { m.logit_input });
    /* the direct head reads `final_hidden` in place of the gather; the declared read keeps
     * it live at this op now that a step-lifetime plane may be transient. */
    m.op_head = mk(b, "logits_gemm",
                   { RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n_vocab", g.n_vocab),
                     RAD_INT("n_embd", E), RAD_STR("dtype", "bf16") },
                   { m.head }, { m.logit_input, m.final_hidden }, { m.logits });
    HY4_NEED(m.op_norm && m.op_gather && m.op_head, "rmsnorm / gather_rows / logits_gemm");
    RAD_ARCH_TRY(m.calib.output(b, g, s, m.final_hidden));

    /* Every rank computes the whole latent rows (kv_a, its norm and rope are replicated; only the
     * heads split) and pools the whole indexer keys, so the host tier keeps each paged group once
     * a slot. The sliding window's latent is the same rows. The indexer's raw-key tail
     * (LINEAR) and the Engram history (CONV) travel in the checkpoint store and stay per rank. */
    if (m.kv_sparse) RAD_ARCH_TRY(rad_kv_group_replicated(b, m.kv_sparse));
    if (m.kv_sliding) RAD_ARCH_TRY(rad_kv_group_replicated(b, m.kv_sliding));
    if (m.kv_index) RAD_ARCH_TRY(rad_kv_group_replicated(b, m.kv_index));

    /* A container carries what the model can serve, so the drafter and the tower are declared
     * wherever the checkpoint has them and the caller left room (rad-convert's --max-spec 0
     * leaves the drafter out). Neither is served by this build. */
    const bool dfly = s.dfly_layers > 0 && rad_ctx_draft_head(ctx);
    if (dfly) RAD_ARCH_TRY(drafter(b, m));
    if (dfly && m.df.served)
        RAD_ARCH_TRY(m.df.declare(b, nm, s, g, m.token, m.head, m.final_hidden, m.kv_sparse, m.iw));
    if (dfly && !m.df.served) {
        /* Declined after the manifest (its declare found a handle it could not read): the linears
         * left to it are declared as their planes' views after all. */
        for (auto& f : m.df.defer) RAD_ARCH_TRY(f());
        m.df.defer.clear();
    }
    if (dfly && !m.df.served && ctx->rank == 0 && !sizing)
        fprintf(stderr, "radiance: hyv4flash: %s is declared and not served: %s; speculation "
                        "falls back to prompt lookup\n", m.df.variant_name(), m.df.why.c_str());
    if (vit_weights) {
        RAD_ARCH_TRY(m.vision.declare(b, nm, s, ctx, (int)(s.n_layer + s.dfly_layers + 1), vit));
        if (why_not) rad_note(b, "the vision tower is declared and not served: %s", why_not);
    }

    if (!taps_on() && !m.calib.on()) {
        RadBufDecl d{};
        d.dtype = RAD_I32;
        d.rank = 1;
        /* The largest tail: no decode sequence (P = max_seqs), every logit row kept, a
         * checkpoint cut. The derivation writes rotary planes when the step carries rope_pos,
         * which the core hands only a program that declares an encoder (batch.cpp, mm_on_); the
         * tower declares one only when served (hyv4flash_vision.h: `if (!serve) return`), so
         * s.mrope (served) covers every step whose tail has the planes. */
        d.shape[0] = TailLayout(g.max_seqs, g.max_seqs, g.max_logit_rows, s.mrope).end;
        d.kind = RAD_BUF_DERIVED;
        d.domain = RAD_DOMAIN_DEVICE;
        d.derive = m.df.served ? "prefill_tail_anchors" : "prefill_tail";
        m.tail_meta = rad_decl_buffer(b, nm.f("prefill_tail"), &d);
        if (!m.tail_meta) return RAD_E_INVAL;
    }
    int64_t n_sparse = 0, n_moe = 0;
    for (int64_t l = 0; l < s.n_layer; ++l) {
        n_sparse += !s.is_sliding[(size_t)l];
        n_moe += s.is_moe[(size_t)l] != 0;
    }
    rad_note(b,
             "Hy4-flash (hyv4flash): %lld layers over %lld streams, %lld sparse + %lld sliding "
             "MLA (window %lld, dense to %lld keys), %lld latent MoE of %lld experts top-%lld, "
             "%zu Engram tables (eps %g), %s %s, vision %s; TP%d (rank %d: %lld/%lld sparse "
             "and %lld/%lld sliding heads, experts %s), bf16%s",
             (long long)s.n_layer, (long long)s.hc, (long long)n_sparse,
             (long long)(s.n_layer - n_sparse), (long long)s.window, (long long)s.dense_limit,
             (long long)n_moe, (long long)s.n_expert, (long long)s.top_k, s.engram_layers.size(),
             s.engram_layers.empty() ? 0.0 : engram_eps(),
             m.df.variant_name(),
             !dfly         ? "left out"
             : m.df.served ? nm.f("served (depth %lld, block %lld, %lld layer(s) over trunk layers "
                                  "%s, %s, %s)",
                                  (long long)m.df.depth, (long long)m.df.block,
                                  (long long)m.df.layers, dfly_layers_str(m.df).c_str(),
                                  m.df.coupled
                                      ? "coupled proposals (x~Q, Q the T1 softmax of each chain "
                                        "step's top 8, mtp_couple_propose a step)"
                                      : "greedy proposals",
                                  m.df.n_quant ? nm.f("%d of its linears quantised", m.df.n_quant)
                                               : "bf16 linears")
                           : "declared (not served)",
             vit ? "served" : vit_weights ? "declared (not served)" : "left out",
             s.world, s.rank, (long long)s.sparse_r.heads, (long long)s.sparse.heads,
             (long long)s.sliding_r.heads, (long long)s.sliding.heads,
             s.world == 1 ? "all" : s.experts_whole ? "whole per rank" : "sliced per rank",
             taps_on() ? ", debug taps" : "");
    return RAD_OK;
}

/* ------------------------------------------------------------------ step */
static StepPlan plan(const Model& m, const RadBatch* batch) {
    StepPlan p;
    p.T = batch->n_tok;
    p.S = batch->n_seq;
    batch_split(batch, &p.D, &p.DT);
    p.P = p.S - p.D;
    /* The longest context after the step, from the host mirrors. */
    int64_t ctx_max = (int64_t)batch->max_ctx_len + batch->max_q_len;
    int64_t zeros = 0;
    if (batch->positions_h) {
        ctx_max = 0;
        for (int64_t t = 0; t < p.T; ++t) {
            ctx_max = std::max<int64_t>(ctx_max, (int64_t)batch->positions_h[t] + 1);
            if (t >= p.DT && batch->positions_h[t] == 0) ++zeros;
        }
    }
    p.select = m.s.dense_limit > 0 && ctx_max > m.s.dense_limit;
    /* Every prefill sequence of the step starts at position 0 (one row at 0 each): its keys are
     * this step's rows, which the non-absorbed path reads. */
    p.nonabs = !m.force_absorbed && batch->positions_h && p.P > 0 && zeros == p.P;
    /* The indexer's live block columns: the reach the batch bounds on the host. */
    const int64_t r = m.s.ix_pool > 0 ? m.s.ix_pool : 4;
    int64_t live = ((int64_t)batch->max_ctx_len + p.T + batch->n_spec + r) / r + 1;
    if (live > m.iw.blocks) live = m.iw.blocks;
    if (m.kv_index)
        if (const auto* ib = kv_batch(batch, m.kv_index))
            if (live > ib->block_table_pitch) live = ib->block_table_pitch;
    p.live = live < 1 ? 1 : live;
    return p;
}

/* a step whose every row is an output row. The scheduler appends out_ids per entry from that
 * entry's own rows only, so n_out == T forces every entry to contribute all of its rows, in entry
 * order = 0..T-1. With no prefill entries (D == S, DT == T) this is a plain decode/verify step and
 * the gather before the head is an identity copy; the head can read final_hidden directly. */
static bool head_reads_all_rows(const RadBatch* batch, const StepPlan& p) {
    return batch->n_out == p.T && p.D == p.S && p.DT == p.T;
}

/* The compact pass reads its rows [0, DT) as the batch's decode rows: paged() hands them the
 * batch's block table, seqused and decode bounds, and the stable instance. The derivation keeps
 * every decode row (d_prefill_tail); a tail whose kept rows do not start with exactly those runs
 * the full pass instead. The kept rows ascend, so the last decode row in place means all are. */
static bool tail_keeps_decode(const int32_t* meta, const TailLayout& tl, int64_t DT) {
    if (DT == 0) return true;
    return meta[0] >= DT && meta[1] == DT && meta[tl.ids + DT - 1] == DT - 1;
}

/* In-place row moves issue disjoint slices: kernels copy in parallel within a launch.
 * Pack low to high, expand high to low, including when two spans overlap each other. */
static void move_rows(RadCtx* c, rad_op op, rad_buf buf, int64_t width, int64_t src,
                      int64_t dst, int64_t n) {
    if (src == dst) return;
    const int64_t gap = std::abs(dst - src);
    for (int64_t done = 0; done < n;) {
        const int64_t count = std::min(n - done, gap);
        const int64_t at = dst < src ? done : n - done - count;
        RAD_ISSUE_N(c, op, count, brow_slice(buf, src + at, count, width),
                    brow_slice(buf, dst + at, count, width));
        done += count;
    }
}

static void step(RadCtx* c, const RadBatch* batch) {
    Model& m = *models[rad_slot(c)];
    const auto& s = m.s;
    const int64_t T = batch->n_tok, E = s.n_embd;
    /* DFly2's passes: the context pass has nothing to do (the drafter keeps no cache; what it
     * reads the trunk step left in final_hidden and the selection snapshots), the query pass
     * drafts. */
    if (batch->draft_pass) {
        if (!m.df.served) {
            rad_step_fail(c, "hyv4flash: a drafter pass, and DFly2 is not served");
            return;
        }
        if (batch->draft_pass > 0) m.df.query(c, batch);
        return;
    }
    if (batch->enc) {
        m.vision.step(c, batch);
        return;
    }
    if (batch->gen) {
        rad_step_fail(c, "hyv4flash serves the text trunk, its tower and DFly2; generator passes "
                         "are not built");
        return;
    }
    const int64_t nmm = batch->n_mm_rows;
    if (nmm > 0 && (!m.op_mm_scatter || nmm > T)) {
        rad_step_fail(c, "hyv4flash: this step carries media rows and the program declares no "
                         "tower to take them");
        return;
    }
    const StepPlan p = plan(m, batch);
    RAD_ISSUE_N(c, m.embed, T, praw(batch->token_ids, RAD_I32, T), RAD_W(m.token), brows(m.x0, T));
    if (nmm > 0) {
        /* Rank 0 holds the rows, the others zeros: the exact sum gives every rank the rows. */
        RAD_ISSUE_N(c, m.op_mm_copy, nmm, praw2(batch->mm_embd, RAD_BF16, nmm, E),
                    brows(m.mm_rows, nmm));
        issue_all_reduce(c, m.op_mm_reduce, m.mm_rows, nmm, E);
        RAD_ISSUE_N(c, m.op_mm_scatter, nmm, brows(m.mm_rows, nmm),
                    praw(batch->mm_rows, RAD_I32, nmm), brows(m.x0, T));
    }
    m.t_embed.step(c, brows(m.x0, T), T);
    if (m.stream_hc_enter) {
        RAD_ISSUE_N(c, m.op_stream, T, brows(m.x0, T), brows(m.tr.h, T));
    } else {
        for (int64_t j = 0; j < s.hc; ++j)
            RAD_ISSUE_N(c, m.op_stream, T, brows(m.x0, T), bcol(m.tr.h, j * E, E, T));
    }

    /* the prefill sequences' bounds rebased to 0, once for every layer (both geometries'
     * absorbed prefill instance and the non-absorbed attention read m.cu_prefill). */
    if (p.P > 0 && p.T > p.DT) {
        const int32_t* cu = batch->cu_seqlens + p.D;
        RAD_ISSUE_N(c, m.op_rebase, p.P + 1, praw(cu, RAD_I32, p.P + 1), praw(cu, RAD_I32, 1),
                    brows(m.cu_prefill, p.P + 1));
    }

    /* A junction runs the chain from a block's reduction to the next block's input norm
     * in one launch; the taps behind it read what the chain would have left. */
    RadBatch compact{};
    const RadBatch* queries = batch;
    QueryRows rows{nullptr, T};
    bool entered = false;   /* the previous junction ran this layer's connection and input norm */
    for (size_t i = 0; i < m.layers.size(); ++i) {
        const Layer& l = m.layers[i];
        bool entered_layer = entered;
        if (l.engram >= 0) {
            const Engram& eg = m.engrams[(size_t)l.engram];
            if (!eg.step(c, batch)) return;
            if (eg.op_gate_ihc_attn) entered_layer = true;
            m.calib.after_engram(c, (int)i, T);
        }
        l.t_stream_in.step(c, brows(m.tr.h, T), T);
        if (!entered_layer) l.hc_attn.pre(c, m.tr.h, m.tr.x, m.tr.post, T);
        l.t_attn_x.step(c, brows(m.tr.x, T), T);
        l.t_attn_post.step(c, brows(m.tr.post, T), T);
        if (!entered_layer)
            RAD_ISSUE_N(c, l.op_attn_norm, T, brows(m.tr.x, T), RAD_W(l.attn_gain), brows(m.tr.xn, T));
        StepPlan lp = p;
        const int32_t* meta = nullptr;
        const TailLayout tl(p.S, p.P, meta ? meta[0] : 0, batch->rope_pos != nullptr);
        if (i + 1 == m.layers.size() && m.tail_meta && meta && p.P && meta[0] < T &&
            tail_keeps_decode(meta, tl, p.DT)) {
            lp.T = meta[0];
            rows.n = lp.T;
            if (rows.n) {
                lp.DT = meta[1];
                const auto* device = static_cast<const int32_t*>(rad_buf_ptr(c, m.tail_meta));
                rows.ids = meta + tl.ids;
                rows.pf_cu = device + tl.pf_cu;
                compact = *batch;
                compact.n_tok = lp.T;
                compact.n_tok_decode = lp.DT;
                compact.cu_seqlens = device + tl.cu;
                compact.positions = device + tl.pos;
                compact.positions_h = meta + tl.pos;
                /* An interior checkpoint is a single sequence. The retained queries are a
                 * suffix. Only a cut inside that suffix can split its MoE pass. */
                if (batch->ckpt_cut) {
                    const int cut = meta[tl.ckpt + 1];
                    compact.ckpt_cut = cut > 0 && cut < lp.T ? cut : 0;
                    compact.ckpt_cu = compact.ckpt_cut ? device + tl.ckpt : nullptr;
                }
                compact.rope_pos = batch->rope_pos ? device + tl.rope : nullptr;
                queries = &compact;
            }
        }
        const bool jm = (bool)l.j_mid;
        const bool je = (bool)l.j_end;
        if (!l.attn.front(c, batch, queries, rows, lp)) return;
        m.calib.after_front(c, (int)i, l.attn, T);
        if (!l.sliding && !lp.select && l.attn.ring_bound(c, batch)) lp.select = true;
        const auto* kb0 = l.sliding ? nullptr : kv_batch(batch, l.attn.kv);
        const bool direct = !l.sliding && lp.select && !rows.ids && !(kb0 && kb0->stream) &&
                            m.df.snaps((int)i);
        SelOut so{};
        if (direct) so = m.df.snap_out((int)i);
        if (!l.sliding && !l.ix.step(c, batch, lp, queries, rows, direct ? &so : nullptr)) return;
        if (!rows.n) {
            const auto* kb = kv_batch(batch, l.attn.kv);
            if (kb && kb->stream) kv_stage_next(c, l.attn.kv, l.attn.layer);
            m.calib.after_step(c, T, /*tap_head=*/false);
            return;
        }
        if (!l.sliding) m.df.snap_step(c, (int)i, m.iw, lp.select, rows, direct);
        l.attn.core(c, batch, lp, direct ? so.sel : m.iw.sel, m.iw.len,
                    direct ? so.nsel : m.iw.nsel, jm, queries, rows,
                    direct ? so.first : 0, direct ? so.first : 0);
        if (rows.ids)
            rows.spans([&](int64_t src, int64_t dst, int64_t n) {
                move_rows(c, m.pack_h, m.tr.h, s.hc * E, src, dst, n);
                move_rows(c, m.pack_post, m.tr.post, s.hc, src, dst, n);
            });
        if (jm) {
            l.j_mid.step(c, rows.n);
            l.attn.tail_taps(c, rows.n);
        }
        m.calib.after_attn(c, (int)i, rows.n);
        if (!jm) l.hc_attn.post_add(c, m.tr.y, m.tr.post, m.tr.h, rows.n);
        l.t_mid.step(c, brows(m.tr.h, rows.n), rows.n);

        if (!jm) l.hc_ffn.pre(c, m.tr.h, m.tr.x, m.tr.post, rows.n);
        l.t_ffn_x.step(c, brows(m.tr.x, rows.n), rows.n);
        l.t_ffn_post.step(c, brows(m.tr.post, rows.n), rows.n);
        if (!jm)
            RAD_ISSUE_N(c, l.op_ffn_norm, rows.n, brows(m.tr.x, rows.n), RAD_W(l.ffn_gain), brows(m.tr.xn, rows.n));
        l.t_ffn_in.step(c, brows(m.tr.xn, rows.n), rows.n);
        m.calib.after_ffn_norm(c, (int)i, rows.n);
        if (!l.ffn.step(c, queries, je)) return;
        if (je) {
            l.j_end.step(c, rows.n);
            l.ffn.tail_taps(c, rows.n);
        }
        m.calib.after_ffn(c, (int)i, rows.n);
        if (!je) l.hc_ffn.post_add(c, m.tr.y, m.tr.post, m.tr.h, rows.n);
        l.proj.step(c, batch, 0, rows.n);
        l.t_cvec.step(c, brows(m.tr.h, rows.n), rows.n);
        l.t_resid.step(c, brows(m.tr.h, rows.n), rows.n);
        entered = je && l.j_end.tail;
    }
    if (!entered) m.hc_head.pre(c, m.tr.h, m.tr.x, 0, rows.n);
    m.t_hc_head.step(c, brows(m.tr.x, rows.n), rows.n);
    if (!entered)
        RAD_ISSUE_N(c, m.op_norm, rows.n, brows(m.tr.x, rows.n), RAD_W(m.final_gain), brows(m.final_hidden, rows.n));
    m.t_final.step(c, brows(m.final_hidden, rows.n), rows.n);
    if (rows.ids) {
        /* The sampler and the next draft pass both address the original trunk rows. */
        for (int64_t end = rows.n; end > 0;) {
            int64_t start = end - 1;
            while (start && rows.ids[start - 1] + 1 == rows.ids[start]) --start;
            move_rows(c, m.unpack_hidden, m.final_hidden, E, start, rows.ids[start], end - start);
            end = start;
        }
    }
    if (batch->n_out > 0) {
        if (head_reads_all_rows(batch, p)) {
            /* every row outputs, so out_ids is 0..T-1 and the gather would copy
             * final_hidden onto itself; the head reads final_hidden directly. */
            RAD_ISSUE_N(c, m.op_head, batch->n_out, brows(m.final_hidden, T), RAD_W(m.head),
                        brows(m.logits, batch->n_out));
        } else {
            RAD_ISSUE_N(c, m.op_gather, batch->n_out, brows(m.final_hidden, T),
                        praw(batch->out_ids, RAD_I32, batch->n_out),
                        brows(m.logit_input, batch->n_out));
            RAD_ISSUE_N(c, m.op_head, batch->n_out, brows(m.logit_input, batch->n_out), RAD_W(m.head),
                        brows(m.logits, batch->n_out));
        }
    }
    m.calib.after_step(c, T);
}

/* Chained launches, with a drafter and without: the decode step is launch-bound and the rows that
 * have a chained form (GEMM, norm, rope, kv_store, add, silu_mul, MoE, gather) chain; the others
 * keep their barrier. Bit-identical: the same kernels launched with the barrier bit.
 * The sparse latent group can stream (--kv-resident): the attention declares the streamed store
 * and the resolve (hyv4flash_attn.h).
 *
 * No draft depth: DFly2 serves 1 to 5 and DFly2.1 serves 2 to 7 (hyv4flash_dfly.h), but what a
 * draft pass costs against a verify row is not measured, so `--num-speculative-tokens auto` keeps
 * speculation off and a deployment asks for the depth it wants.
 *
 * With DFly in the container the depth is fixed in the sense the core reads it for
 * `--draft-suffix`: a suffix chain is cut to num-speculative-tokens rather than widening the
 * window past the drafter's block, which DFly would decline. With no depth stated, `auto` and
 * rad-convert are unaffected. */
static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    out->draft_depth_fixed = top(meta, "dfly_num_hidden_layers", 0) > 0 ? 1 : 0;
    out->chain_pays = RAD_CHAIN_ALWAYS;
    out->kv_stream_ok = 1;
    /* The gated streams are projected after every block's write (HcProject). */
    out->control_vector_ok = 1;
    /* declare() honours RadBuildCtx::shape_probe (probe_model above): the core sizes the arena's
     * levels, lends their tops to the expert slab and arms the prefill stager. */
    out->shape_probe_ok = 1;
    return RAD_OK;
}

/* The recording key's own part. The core keys a pass by shapes and the context bound it
 * rounds; what this step issues also depends on exact positions: whether any row is past the dense
 * limit (a selecting step issues the query side and qsa_select on the sparse layers, plan().select)
 * and whether the prefill sequences start at 0 (plan().nonabs). Without this, a verify of 6 rows at
 * context 2042 and one at 2043 share a key, and the second one is refused as issued differently
 * from its recording (or, between audits, replays the dense pass on a selecting step). */
static uint64_t pass_key(RadCtx* c, const RadBatch* batch, const int32_t*) {
    if (!c || !batch) return 0;
    /* Prefill and mixed passes split their KV by the live context, which no key here carries:
     * unrecorded, as they were without this callback. */
    /* A DFly2 pass issues the same ops whatever the context (the table carries the trunk's
     * dense-or-selecting choice on the card); the context pass issues none. */
    if (batch->draft_pass) return batch->draft_pass > 0 ? 9u : 17u;
    if (batch->phase != RAD_PHASE_DECODE) return 0;
    const StepPlan p = plan(*models[rad_slot(c)], batch);
    /* The gather-or-direct head choice changes what the step issues; the key separates it. */
    return 1u | (p.select ? 2u : 0u) | (p.nonabs ? 4u : 0u) |
           (head_reads_all_rows(batch, p) ? 8u : 0u);
}
} // namespace hyv4flash

#ifndef RAD_ARCH_NO_EXPORTS
/* The model's state is indexed by slot (rad_build_slot). */
RAD_ARCH_PROBE(hyv4flash)
RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN(hyv4flash, "hyv4flash", "", "0.2.0",
                "Tencent Hy4-flash: the text trunk at 1, 2 or 4 ranks, pictures and video through its "
                "tower, the weight manifest and checkpoint name map")
RAD_ARCH_CHAT_FORMAT(hyv4flash)
extern "C" uint64_t rad_arch_pass_key(RadCtx* c, const RadBatch* batch, const int32_t* used_max_h) {
    return hyv4flash::pass_key(c, batch, used_max_h);
}
#endif
