/* mistrallarge5 -- Mistral Large 5: NemoChonk-Nano-95B-A7B-Preview (Mistral consolidated release:
 * params.json, consolidated-*.safetensors), the language model, text only. NemoChonk-Flash uses
 * the same architecture with other variant keys (read_shape refuses the ones not written yet).
 *
 * The math is specified in nemochonk-ref/spec/ (skeleton.md for everything in this file; gdp.md,
 * attention.md and moe.md for the three blocks it calls). vLLM's mistral_large5 is the reference
 * implementation (skeleton.md §0).
 *
 * ============================== THE SCHEDULE ==============================
 *
 * `hybrid_layer_pattern` has one character a SUBLAYER (72): `M` a GDP linear-attention mixer, `*` a
 * sparse-attention (SDSA) mixer, `-` a dense FFN, `E` a shortcut MoE. A BLOCK is a mixer and the
 * FFN symbol right after it, if any (skeleton.md §2.1): 40 blocks, 4 `M-`, 8 `M`, 8 `*E`, 20 `ME`.
 * Checkpoint names use the sublayer index: a mixer's tensors sit under its own index, a dense
 * FFN's under the `-` index, and every MoE tensor of a `*E`/`ME` block under the MIXER's index
 * (the `E` index holds no tensors; skeleton.md §2.2,).
 *
 * ============================== THE WIDE RESIDUAL ==============================
 *
 * Three streams in one [T, 3 x 3072] row (rad_block_wide_resid.h). The embedding enters every
 * stream; each block (skeleton.md §3.5):
 *
 *   M / *     x = norm(read(S))  ->  mixer  ->  write(S)
 *   M-        then  x = norm(read(S))  ->  dense FFN  ->  write(S)
 *   ME / *E   x_mix = norm(read(S)), x_route = norm(shortcut_read(S)), both of the block input;
 *             mixer -> write(S); x_ffn = norm(read(S));
 *             U = routed(x_route) + shared(x_ffn)  ->  write(S)
 *
 * At one rank a shortcut block issues its routed arm's first half (down projection, router,
 * scatter and the CPU tail's post, all over x_route) between the two reads and the mixer, and the
 * rest after the ffn read: the CPU tail's experts run beside the mixer (docs/CPU-TAIL.md). Only the
 * issue order moves; the ops and their arithmetic are the same.
 *
 * and the final read, the model norm and the untied head close it (skeleton.md §3.6, fp32 logits
 * from bf16 operands). Every read and norm runs redundantly on every rank: the branch outputs are
 * all-reduced by their blocks, so the streams stay identical with no collective of their own.
 *
 * ============================== WHAT IS HERE AND WHAT IS NOT ==============================
 *
 * This file: the schedule, the metadata contract and its refusals, the wide residual's wiring, the
 * embedding, the head, and the checkpoint name map for all of them. The blocks are the GDP mixer
 * (rad_block_gdp.h, GdpQ), the sparse attention (rad_block_sdsa.h, Sdsa), the shortcut latent MoE
 * (rad_block_latent_moe.h, NemoChonkMoe) and the replicated clamped-relu^2 FFN (NemoChonkDense).
 * The MTP head (`mtp_*`, `mtp_layers.0.*`; mtp_vision_io.md §1) is a serial drafter
 * (rad_block_ml5_mtp.h, Ml5Mtp) around one more Sdsa and NemoChonkMoe at layer index n_sub (72),
 * declared when the deployment speculates (rad_ctx_draft_head) and by rad-convert, which declares
 * at max_spec 4 and so keeps the head's tensors. Speculation runs the GDP trunk's verify in the
 * anchor form (rad_block_gdp.h). The Pixtral tower (`vision_encoder.*`, `pre_mm_projector_norm`,
 * `patch_merger`, `vision_language_adapter`; rad_block_vision.h, PixtralNative) is declared when the
 * deployment
 * gives the encoder a pass (RadBuildCtx::max_enc_patches) and the checkpoint carries it: its rows
 * replace the [IMG] placeholders' embeddings before the embedding's reduce (mtp_vision_io.md §2.5;
 * [IMG_BREAK]/[IMG_END] keep their text embeddings). The MTP head scatters the same rows into its
 * own embedding (ImageRows).
 *
 * ============================== THE METADATA CONTRACT ==============================
 *
 * There is no params.json reader in the core (), so the container's metadata
 * comes from a synthetic config.json: HF-style keys for RadModelMeta's typed fields
 * (num_hidden_layers 72 = the pattern's length, hidden_size, num_attention_heads 16,
 * num_key_value_heads 1, head_dim 256, intermediate_size 12288 (the dense FFN), vocab_size,
 * rms_norm_eps 1e-5, rope_theta) and params.json's own blocks, flattened by dotted path under
 * their params.json names: `hybrid_layer_pattern`, `gdp.*`, `dsa.*`, `moe.*`,
 * `residual.wide_residual.*`, `ffn_type`, `squared_relu_tanh_clamp_scale`, `tied_embeddings`,
 * `softmax_tanh_gating`, ... (read_shape lists every one it reads). The arch id comes from the
 * checkpoint reader (core/format/checkpoint.cpp): `mistrallarge5` for both the params.json form and
 * an HF config whose architectures name MistralLarge5ForCausalLM. Booleans flatten to 1/0 and JSON
 * nulls are absent (core/format/checkpoint.cpp). */
#include <arch/rad_linear.h>

#include "rad_block_wide_resid.h"
#include "rad_block_gdp.h"
#include "rad_block_sdsa.h"
#include <arch/rad_expert_order.h>
#include "rad_block_latent_moe.h"
#include "chat.h"
#include "rad_block_vision.h"
#include "rad_block_ml5_mtp.h"
#include <arch/rad_block_dflash2.h>

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

namespace mistrallarge5 {
using namespace rad::arch;

/* The release's MTP depth (params.json mtp.n_layers = 1): its one layer, mtp_layers.0, owns weight
 * group and layer index n_sub; anything grouped after the trunk starts past it. */
constexpr int kMtpLayers = 1;

/* One block of the schedule: its mixer, its FFN, and the sublayer indices the checkpoint uses. */
struct Block {
    char mixer = 'M';   /* 'M' GDP, '*' SDSA */
    char ffn = 0;       /* 0 none, '-' dense, 'E' shortcut MoE */
    int  mix = 0;       /* the mixer's sublayer index: its tensors, its KV binding */
    int  ffn_at = -1;   /* the sublayer whose index names the FFN's tensors */
};

/* The released geometry this graph is written for; a checkpoint that differs is refused by name. */
struct Shape {
    int64_t n_embd = 0, n_sub = 0, ff_dense = 0;
    double  clamp = 0.0;
    std::string pattern;
    std::vector<Block> blocks;
    WideResid::Config wr{};
    GdpQ::Config      gdp{};          /* the checkpoint's heads (n_head = n_head_all); a rank splits */
    NemoChonkFfnShape moe{};          /* base routed and shared geometry (dense_ff = the `-` width) */
    /* Optional per-layer routed expert width overrides (`moe.expert_hidden_dim_per_layer.<L>`),
     * keyed by sublayer index (or n_sub for the MTP layer). shared_ff stays at base moe.shared_ff. */
    std::unordered_map<int64_t, int64_t> expert_ff_by_layer;
    int64_t moe_ff_at(int l) const {
        auto it = expert_ff_by_layer.find(l);
        return it != expert_ff_by_layer.end() ? it->second : moe.expert_ff;
    }
    NemoChonkFfnShape moe_shape_for(int l) const {
        NemoChonkFfnShape ls = moe;
        ls.expert_ff = moe_ff_at(l);
        return ls;
    }
    int n_gdp = 0, n_sdsa = 0, n_dense = 0, n_moe = 0;
    int n_mtp = 0;                    /* mtp.n_layers: 1 when the checkpoint carries the head */
    int64_t idx_heads = Sdsa::kIdxHeads; /* dsa.n_heads: 4 on Nano, 8 on Flash */
    bool mtp_shortcut_moe = false;    /* mtp.shortcut_moe: true on Nano, false/absent on Flash */
    /* dsa.fp8_kv_cache: the trunk's core cache is the 528-byte FP8 row in the checkpoint's own
     * serving. mtp.dsa.fp8_kv_cache 0: the MTP head keeps bf16 even when trunk uses fp8. */
    bool fp8_kv = false, mtp_kv_bf16 = false;
};

static const char* gets(const RadModelMeta* m, const char* k) { return rad_meta_gets(m, k, ""); }
static bool has(const RadModelMeta* m, const char* k) { return rad_meta_gets(m, k, nullptr); }
static bool is(const RadModelMeta* m, const char* k, const char* v) {
    return !std::strcmp(gets(m, k), v);
}
/* Any key under `k.`: the checkpoint reader (core/format/checkpoint.cpp flatten_json) turns a
 * JSON object into its dotted children and never stores the bare key, so a setting Mistral gives
 * as an object (yarn, llama_4_scaling, kv_sharing -- vllm-fork transformers_utils/configs/
 * mistral.py) is visible only through them. A JSON null is not stored at all. */
static bool has_child(const RadModelMeta* m, const char* k) {
    const size_t n = std::strlen(k);
    for (int i = 0; i < m->n_kv; ++i) {
        const char* key = m->kv_key[i];
        if (key && !std::strncmp(key, k, n) && key[n] == '.') return true;
    }
    return false;
}
/* A flag or optional setting that must be off: absent (JSON null), empty, 0 or false, and not an
 * object with any child set (an object-valued setting such as yarn is on whatever it holds). */
static bool off(const RadModelMeta* m, const char* k) {
    if (has_child(m, k)) return false;
    const char* v = rad_meta_gets(m, k, nullptr);
    return !v || !*v || !std::strcmp(v, "0") || !std::strcmp(v, "false") ||
           !std::strcmp(v, "False") || !std::strcmp(v, "None") || !std::strcmp(v, "null");
}

/* The pattern into blocks (vLLM's layer_pattern.py:19-52): a mixer opens a block, an FFN symbol
 * attaches to the mixer right before it. */
static bool parse_pattern(const std::string& p, std::vector<Block>& out) {
    out.clear();
    for (size_t i = 0; i < p.size(); ++i) {
        const char c = p[i];
        if (c == 'M' || c == '*') {
            Block bl;
            bl.mixer = c;
            bl.mix = (int)i;
            out.push_back(bl);
        } else if (c == '-' || c == 'E') {
            if (out.empty() || out.back().ffn || out.back().mix != (int)i - 1) return false;
            out.back().ffn = c;
            /* The MoE's tensors are stored under the mixer's index (moe.shortcut_moe_pos1). */
            out.back().ffn_at = c == 'E' ? out.back().mix : (int)i;
        } else {
            return false;
        }
    }
    return !out.empty();
}

static int read_shape(const RadModelMeta* meta, Shape& s) {
    s.n_embd = meta->n_embd;
    s.pattern = gets(meta, "hybrid_layer_pattern");
    s.n_sub = (int64_t)s.pattern.size();
    const bool pattern_ok = parse_pattern(s.pattern, s.blocks);
    for (const Block& bl : s.blocks) {
        s.n_gdp += bl.mixer == 'M';
        s.n_sdsa += bl.mixer == '*';
        s.n_dense += bl.ffn == '-';
        s.n_moe += bl.ffn == 'E';
    }
    s.ff_dense = meta->n_ff;
    s.clamp = rad_meta_getf(meta, "squared_relu_tanh_clamp_scale", 0.0);

    s.n_mtp = (int)rad_meta_geti(meta, "mtp.n_layers", 0);
    s.mtp_shortcut_moe = !off(meta, "mtp.shortcut_moe");
    s.idx_heads = rad_meta_geti(meta, "dsa.n_heads", Sdsa::kIdxHeads);
    s.fp8_kv = rad_meta_geti(meta, "dsa.fp8_kv_cache", 0) != 0;
    s.mtp_kv_bf16 = has(meta, "mtp.dsa.fp8_kv_cache") &&
                    rad_meta_geti(meta, "mtp.dsa.fp8_kv_cache", 0) == 0;
    s.wr.streams = rad_meta_geti(meta, "residual.wide_residual.num_residuals", 0);
    s.wr.max_forget = rad_meta_getf(meta, "residual.wide_residual.retention.max_forget", -1.0);

    s.gdp.n_head_all = rad_meta_geti(meta, "gdp.n_qk_heads", 0);
    s.gdp.n_head = s.gdp.n_head_all;
    s.gdp.head_k = rad_meta_geti(meta, "gdp.qk_head_dim", 0);
    s.gdp.head_v = rad_meta_geti(meta, "gdp.v_head_dim", 0);
    s.gdp.conv_width = rad_meta_geti(meta, "gdp.conv_kernel_size", 0);
    s.gdp.householder = rad_meta_geti(meta, "gdp.num_householder", 0);
    s.gdp.norm_eps = meta->rms_eps;
    s.gdp.lower_bound = has(meta, "gdp.decay.lower_bound")
        ? rad_meta_getf(meta, "gdp.decay.lower_bound", 1.0)
        : -INFINITY;

    s.moe.embd = s.n_embd;
    s.moe.dense_ff = s.ff_dense;
    s.moe.experts = rad_meta_geti(meta, "moe.num_experts", 0);
    s.moe.top_k = rad_meta_geti(meta, "moe.num_experts_per_tok", 0);
    s.moe.latent = rad_meta_geti(meta, "moe.expert_latent_dim", 0);
    s.moe.expert_ff = rad_meta_geti(meta, "moe.expert_hidden_dim", 0);
    s.moe.shared_ff = s.moe.expert_ff * rad_meta_geti(meta, "moe.num_shared_experts", 0);
    s.moe.route_scale = rad_meta_getf(meta, "moe.routed_scale", 0.0);
    s.moe.clamp = s.clamp;
    s.moe.eps = meta->rms_eps;
    s.moe.router_bias_logit = is(meta, "moe.router_bias_space", "logit");

    /* Optional per-layer routed expert widths (`moe.expert_hidden_dim_per_layer.<L>`). Uniform
     * containers omit these keys and inherit `moe.expert_hidden_dim` on every layer. */
    {
        static const char* const kPfx = "moe.expert_hidden_dim_per_layer.";
        const size_t pn = std::strlen(kPfx);
        for (int i = 0; i < meta->n_kv; ++i) {
            const char* key = meta->kv_key[i];
            if (!key || std::strncmp(key, kPfx, pn) != 0) continue;
            const char* sfx = key + pn;
            char* ke = nullptr;
            const long long lay = std::strtoll(sfx, &ke, 10);
            if (!*sfx || !ke || *ke || lay < 0) {
                fprintf(stderr, "radiance: mistrallarge5: invalid per-layer expert width key '%s'\n",
                        key);
                return RAD_E_UNSUPPORTED;
            }
            const char* vs = rad_meta_gets(meta, key, "");
            char* ve = nullptr;
            const long long w = std::strtoll(vs, &ve, 10);
            if (!*vs || !ve || *ve || w <= 0 || w % 128 != 0) {
                fprintf(stderr, "radiance: mistrallarge5: %s is '%s'; expected a positive "
                                "multiple of 128\n", key, vs);
                return RAD_E_UNSUPPORTED;
            }
            bool valid_lay = (s.n_mtp > 0 && lay == s.n_sub);
            for (const Block& bl : s.blocks)
                if (bl.ffn == 'E' && bl.ffn_at == lay) valid_lay = true;
            if (!valid_lay) {
                fprintf(stderr, "radiance: mistrallarge5: %s targets sublayer %lld, which is not "
                                "a MoE layer\n", key, lay);
                return RAD_E_UNSUPPORTED;
            }
            s.expert_ff_by_layer[lay] = (int64_t)w;
        }
    }

    /* dsa.sharing: one entry a sublayer, `full` exactly at the `*` sublayers (each SDSA layer has
     * its own indexer, skeleton.md §2.3). Absent is the same reading. */
    bool sharing_ok = true;
    {
        int64_t i = 0;
        for_each_token(gets(meta, "dsa.sharing"), [&](const char* t, size_t n) {
            const bool star = i < s.n_sub && s.pattern[(size_t)i] == '*';
            sharing_ok = sharing_ok && token_is(t, n, star ? "full" : "off");
            ++i;
            return true;
        });
        sharing_ok = sharing_ok && (i == 0 || i == s.n_sub);
    }
    /* The variant keys Flash differs from Nano by. A lower bound on the decay is a Flash key;
     * a non-finite or positive one is refused by name. */
    if (s.n_gdp && has(meta, "gdp.decay.lower_bound") &&
        (!std::isfinite(s.gdp.lower_bound) || s.gdp.lower_bound > 0.0)) {
        fprintf(stderr, "radiance: mistrallarge5: gdp.decay.lower_bound is '%s'; expected null or "
                        "a finite non-positive bound (e.g. -20.0)\n",
                gets(meta, "gdp.decay.lower_bound"));
        return RAD_E_UNSUPPORTED;
    }
    if (s.n_moe && has(meta, "moe.router_bias_space") &&
        !is(meta, "moe.router_bias_space", "score") &&
        !is(meta, "moe.router_bias_space", "logit")) {
        fprintf(stderr, "radiance: mistrallarge5: moe.router_bias_space is '%s'; expected 'score' "
                        "or 'logit'\n",
                gets(meta, "moe.router_bias_space"));
        return RAD_E_UNSUPPORTED;
    }
    const bool any_sdsa = s.n_sdsa > 0, any_moe = s.n_moe > 0;
    const struct {
        const char* what;
        bool ok;
    } need[] = {
        { "a hybrid_layer_pattern of M, *, - and E, each - or E right after a mixer",
          pattern_ok },
        { "num_hidden_layers equal to the pattern's sublayer count",
          pattern_ok && meta->n_layers == s.n_sub },
        { "megatron layer naming", !has(meta, "layer_naming_convention") ||
                                       is(meta, "layer_naming_convention", "megatron") },
        { "a wide residual of 1 to 8 streams with max_forget in [0, 1]",
          WideResid::config_ok(s.wr) },
        { "replicated embeddings into the streams (wide_embedding false)",
          off(meta, "residual.wide_residual.wide_embedding") },
        { "no residual discount", off(meta, "residual.residual_discount") },
        { "a residual stream in the activation dtype (residual_in_fp32 false)",
          off(meta, "residual_in_fp32") },
        { "untied embeddings", off(meta, "tied_embeddings") && off(meta, "tie_word_embeddings") },
        { "no logit soft-cap (softmax_tanh_gating null)", off(meta, "softmax_tanh_gating") },
        { "no llama-4 attention scaling, YaRN, ssmax scaling or KV sharing",
          off(meta, "llama_4_scaling") && off(meta, "yarn") && off(meta, "ssmax_scaling") &&
              off(meta, "kv_sharing") && off(meta, "lerope") },
        { "no q LoRA (the SDSA core is plain MQA)", off(meta, "q_lora_rank") },
        { "squared_relu FFNs with a positive tanh clamp scale",
          is(meta, "ffn_type", "squared_relu") && s.clamp > 0 && std::isfinite(s.clamp) },
        { "a dense FFN width (intermediate_size) of whole 128-column blocks",
          s.n_dense == 0 || (s.ff_dense > 0 && s.ff_dense % RAD_SCALE_GROUP == 0) },
        { "GDP heads: qk and v head counts, dims, a conv width and Householder steps",
          s.n_gdp == 0 || (s.gdp.n_head_all > 0 &&
                           rad_meta_geti(meta, "gdp.n_v_heads", 0) == s.gdp.n_head_all &&
                           s.gdp.head_k > 0 && s.gdp.head_v > 0 && s.gdp.conv_width > 1 &&
                           s.gdp.householder >= 1) },
        { "a mamba2 output gate and softplus decay",
          s.n_gdp == 0 || (is(meta, "gdp.output_gate", "mamba2") &&
                           is(meta, "gdp.decay.activation", "softplus")) },
        { "NoPE sparse attention (dsa.rope_head_dim 0, nope)",
          !any_sdsa || (rad_meta_geti(meta, "dsa.rope_head_dim", -1) == 0 &&
                        (!has(meta, "nope") || is(meta, "nope", "nope"))) },
        { "an indexer of 1..64 heads x 128 with a top-2048 selection and a 1e-6 norm eps",
          !any_sdsa || (rad_meta_geti(meta, "dsa.n_heads", 0) == s.idx_heads &&
                        s.idx_heads >= 1 && s.idx_heads <= 64 &&
                        rad_meta_geti(meta, "dsa.head_dim", 0) == Sdsa::kIdxDim &&
                        rad_meta_geti(meta, "dsa.topk", 0) == Sdsa::kTopk &&
                        rad_meta_getf(meta, "dsa.norm_eps", 0.0) == Sdsa::kIdxEps &&
                        off(meta, "dsa.ssmax_scaling")) },
        { "dsa.sharing full exactly at the sparse-attention sublayers", sharing_ok },
        { "NORMALIZED_SIGMOID routing with a score- or logit-space load-balancing bias",
          !any_moe || (is(meta, "moe.renorm_strategy", "NORMALIZED_SIGMOID") &&
                       (is(meta, "moe.router_bias_space", "score") ||
                        is(meta, "moe.router_bias_space", "logit")) &&
                       !off(meta, "moe.use_load_balancing_bias")) },
        { "ungrouped routing every layer", !any_moe ||
              (rad_meta_geti(meta, "moe.num_expert_groups", 1) == 1 &&
               rad_meta_geti(meta, "moe.num_expert_groups_per_tok", 1) == 1 &&
               rad_meta_geti(meta, "moe.route_every_n", 1) == 1) },
        { "routed experts (at most 512) with a top-k, a latent with its RMSNorm, one shared "
          "expert and a positive routed scale",
          !any_moe || (s.moe.experts > 0 && s.moe.experts <= 512 && s.moe.top_k > 0 &&
                       s.moe.top_k <= s.moe.experts && s.moe.latent > 0 &&
                       !off(meta, "moe.expert_latent_rms_norm") && s.moe.expert_ff > 0 &&
                       rad_meta_geti(meta, "moe.num_shared_experts", 0) == 1 &&
                       s.moe.route_scale > 0) },
        { "the shortcut MoE in position 1 (moe.shortcut_moe_pos1)",
          !any_moe || !off(meta, "moe.shortcut_moe_pos1") },
    };
    for (const auto& n : need)
        if (!n.ok) {
            fprintf(stderr, "radiance: mistrallarge5: this plugin serves %s, and the checkpoint "
                            "differs\n", n.what);
            return RAD_E_UNSUPPORTED;
        }
    return RAD_OK;
}

/* The MTP head this plugin serves (mtp_vision_io.md §1.1): one layer, megatron input norms, a
 * NoPE sparse-attention mixer with its own indexer at the trunk's geometry, and a shortcut MoE at
 * the trunk's MoE geometry (the draft config inherits every other key from the text config). A
 * missing `mtp.*` key reads as the release's value; a stated different one is refused by name. */
static int check_mtp(const RadModelMeta* m, const Shape& s) {
    auto str_is = [&](const char* k, const char* v) { return !has(m, k) || is(m, k, v); };
    auto int_is = [&](const char* k, int64_t v) { return !has(m, k) || rad_meta_geti(m, k, v) == v; };
    auto on = [&](const char* k) { return !has(m, k) || !off(m, k); };
    auto bool_ok = [&](const char* k) {
        return !has(m, k) || off(m, k) || is(m, k, "1") || is(m, k, "true") || is(m, k, "True");
    };
    const struct {
        const char* what;
        bool ok;
    } need[] = {
        { "one MTP layer (mtp.n_layers 1)", rad_meta_geti(m, "mtp.n_layers", 0) == 1 },
        { "megatron input norms (mtp.norm_strategy)", str_is("mtp.norm_strategy", "megatron") },
        { "an MoE layer (mtp.is_moe, optional mtp.shortcut_moe)",
          on("mtp.is_moe") && bool_ok("mtp.shortcut_moe") },
        { "NoPE attention (mtp.nope)", str_is("mtp.nope", "nope") &&
                                           int_is("mtp.dsa.rope_head_dim", 0) },
        { "an indexer at the trunk's heads x 128, top-2048, norm eps 1e-6, unshared",
          int_is("mtp.dsa.n_heads", s.idx_heads) && int_is("mtp.dsa.head_dim", Sdsa::kIdxDim) &&
              int_is("mtp.dsa.topk", Sdsa::kTopk) &&
              (!has(m, "mtp.dsa.norm_eps") ||
               rad_meta_getf(m, "mtp.dsa.norm_eps", 0.0) == Sdsa::kIdxEps) &&
              !has(m, "mtp.dsa.sharing") && !has_child(m, "mtp.dsa.sharing") &&
              off(m, "mtp.dsa.ssmax_scaling") },
        { "a sequential MTP head (no mtp.dspark, no ragged attention)",
          off(m, "mtp.dspark") && off(m, "mtp.ragged_attention") },
    };
    for (const auto& n : need)
        if (!n.ok) {
            fprintf(stderr, "radiance: mistrallarge5: the MTP head served is %s, and the "
                            "checkpoint's differs\n", n.what);
            return RAD_E_UNSUPPORTED;
        }
    return RAD_OK;
}

/* One all-reduce of [rows, n_embd] in place, or 0 at one rank. */
static rad_op reduce(RadBuilder* b, const Geom& g, rad_buf x, bool exact = false) {
    if (g.world <= 1) return 0;
    return rw(b, RAD_OP(b, "all_reduce",
                        RAD_PARAMS(RAD_INT("world_size", g.world),
                                   RAD_RANGE("numel", g.n_embd, g.max_tok * g.n_embd),
                                   RAD_STR("dtype", g.dtype),
                                   RAD_INT("exact", exact ? 1 : g.wire_exact),
                                   RAD_INT("min_bytes", g.wire_min_bytes)),
                        RAD_NOWEIGHTS),
              { x }, { x });
}

/* A block's declared pieces, in issue order. */
struct Layer {
    Block          bl{};
    WideRead       mix_read{}, route_read{}, ffn_read{};
    WideWrite      mix_write{}, ffn_write{};
    WideJunction   mix_junc{}, ffn_junc{};
    GdpQ           gdp{};
    Sdsa           sdsa{};
    NemoChonkDense dense{};
    NemoChonkMoe   moe{};
    NemoChonkFfnShape    moe_shape{};
    NemoChonkMoe::Config moe_cfg{};
    MoeQ::Src            probed_moe{};
    bool                 has_probed_moe = false;
    int64_t              local_eff_w = 0;
};

struct Model {
    struct ExpertWire {
        rad_buf egu = 0;
        ActQ    eff{};
    };
    Names nm{};
    Geom  g{};
    Shape s{};
    std::vector<Layer> layers;
    /* This rank's GDP geometry (whole heads), and the per-model state and conv groups. */
    GdpQ::Config gdp_cfg{};
    rad_kvgroup  gdp_state = 0, gdp_conv = 0;
    GdpQ::Wire   gdp_wire{};
    Sdsa::Wire   sdsa_wire{};
    Sdsa::Caches sdsa_caches{};
    Sdsa::Config sdsa_cfg{};
    NemoChonkDense::Wire dense_wire{};
    NemoChonkMoe::Config moe_cfg{};
    NemoChonkMoe::Wire   moe_wire{};
    NemoChonkFfnShape    moe_shape{};
    std::map<int64_t, ExpertWire> moe_exp_wires; /* keyed by local expert width (exact stride) */
    /* An int8 trunk (i8 codes, a scale per 128 or IQ8R's 256 of K), from the first dense FFN's w2;
     * a bf16 trunk sets Geom::w_bf16 instead. */
    bool    trunk_i8 = false;
    bool    dual_lane = false;
    /* One rank: every shortcut block issues its routed arm's first half before its mixer
     * (NemoChonkMoe::step_route), declared in that order. */
    bool    headstart = false;
    int64_t trunk_g8 = RAD_SCALE_GROUP;
    rad_buf embd = 0, S = 0, rd = 0, y = 0, final_hidden = 0, logit_input = 0, logits = 0;
    ActQ    act{}, route{};
    rad_weight token = 0, head = 0;
    rad_op  embed = 0, embed_ar = 0, gather = 0, head_op = 0;
    /* The vision tower and the scatter of its rows into the embedding (0 when not declared). */
    PixtralNative vision{};
    ImageRows     inject{};
    WideEnter        enter{};
    const WideWrite* tail_write = nullptr;
    WideReadout      readout{};
    bool    gdp_o_i8 = false;
    int64_t gdp_o_g8 = RAD_SCALE_GROUP;
    MoeQ::Src probed_moe0{};
    int       probed_moe0_at = -1;
    MoeQ::Src probed_mtp_moe{};
    bool      have_probed_mtp_moe = false;
    NemoChonkFfnShape    mtp_moe_shape{};
    NemoChonkMoe::Config mtp_moe_cfg{};
    /* Per MoE layer (by Block::ffn_at), its expert labels where it holds more than one rate and the
     * ranks own whole experts (moe_order); empty otherwise. */
    std::vector<std::vector<int32_t>> moe_order;
    NemoChonkMoe::Wire   mtp_moe_wire{};
    bool                 own_mtp_moe_wire = false;
    int64_t              mtp_local_eff_w = 0;
    const char*          calib_out_dir = nullptr;
    int64_t              calib_layer_lo = 0, calib_layer_hi = 0, calib_tokens = 0;
    /* The draft head and its layer (index n_sub), declared only when the deployment speculates. */
    bool         want_mtp = false, have_mtp = false, mtp_calib = false;
    /* The draft-vocab option: this rank's share of the shortlist the MTP head drafts over
     * (read_draft_vocab), ascending; empty for the whole vocabulary. */
    std::vector<int32_t> draft_vocab;
    Ml5Mtp       mtp{};
    Sdsa         mtp_sdsa{};
    Sdsa::Config mtp_sdsa_cfg{};
    Sdsa::Caches mtp_caches{};   /* its own core group when its row differs from the trunk's */
    NemoChonkMoe mtp_moe{};
    /* Optional DFlash2 block-diffusion drafter (preferred over MTP when draft.architectures names DFlash2). */
    bool          want_df = false, have_df = false;
    Dflash2       df{};
    Dflash2::Wire dfw{};
    rad_kvgroup   kv_draft = 0;
    enum { MAX_TAPS = 8 };
    int     n_taps = 0;
    int     tap_block[MAX_TAPS] = {};
    rad_buf b_dfsrc = 0;
    rad_op  op_tap_copy = 0, op_tap_final_copy = 0;
};

static bool dflash2_named(const RadModelMeta* meta) {
    const char* da = rad_meta_gets(meta, "draft.architectures", "");
    return da && std::strstr(da, "DFlash2");
}

/* A container may hold both drafters. The `drafter` option picks the one a serve runs: auto and
 * dflash2 take DFlash2 when the container names it, mtp leaves it unread and runs the release's
 * head. `rad-convert --both-drafters` passes `both-drafters=1` via meta->options so both are
 * declared and written; a serve never declares two. */
static bool dflash2_wanted(const RadModelMeta* meta) {
    if (!dflash2_named(meta)) return false;
    return std::strcmp(rad_param_gets(meta->options, meta->n_options, "drafter", "auto"), "mtp") != 0;
}
static bool both_drafters(const RadModelMeta* meta) {
    return rad_param_geti(meta->options, meta->n_options, "both-drafters", 0) != 0;
}

static bool dflash2_taps_valid(const RadModelMeta* meta, int64_t n_blocks, int* out, int max_taps,
                               int* n_out) {
    const char* ids = rad_meta_gets(meta, "draft.dflash_config.target_layer_ids", nullptr);
    if (!ids || !*ids) return false;
    int named = 0;
    for_each_token(ids, [&](const char*, size_t) {
        ++named;
        return true;
    });
    if (named <= 0 || named > max_taps) return false;
    const int kept = parse_layer_ids(ids, n_blocks, out, max_taps);
    if (kept != named) return false;
    if (n_out) *n_out = kept;
    return true;
}

/* Declared before the trunk layer loop so the buffer planner extends dflash_src's lifetime
 * across the entire trunk step up to the drafter's context pass. Exact `block_readout` taps
 * match TensorFold's DFlash2 training contract: each interior tapped block uses the next block's
 * already-computed wide-residual read + RMSNorm (`m.act.x`), and the final block uses the trunk's
 * final readout + output_norm (`m.final_hidden`). */
static int declare_dflash2_taps(RadBuilder* b, const RadModelMeta* meta, Model& m) {
    const auto& g = m.g;
    const auto& s = m.s;
    const char* ids = rad_meta_gets(meta, "draft.dflash_config.target_layer_ids", nullptr);
    if (!dflash2_taps_valid(meta, (int64_t)s.blocks.size(), m.tap_block, Model::MAX_TAPS, &m.n_taps)) {
        fprintf(stderr, "radiance: mistrallarge5: DFlash2 target_layer_ids '%s' must name 1..%d valid blocks in 0..%zu\n",
                ids ? ids : "", Model::MAX_TAPS, s.blocks.size() - 1);
        return RAD_E_INVAL;
    }
    m.b_dfsrc = decl_b(b, m.nm.f("dflash_src"), RAD_BF16, { g.max_tok, (int64_t)m.n_taps * g.n_embd });
    if (!m.b_dfsrc) return RAD_E_INVAL;
    auto decl_copy = [&](rad_buf src) {
        return rw(b, RAD_OP(b, "pool_rows",
                            RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                       RAD_INT("k", 1), RAD_STR("dtype", "bf16")),
                            RAD_NOWEIGHTS),
                  { src }, { m.b_dfsrc });
    };
    m.op_tap_copy = decl_copy(m.act.x);
    m.op_tap_final_copy = decl_copy(m.final_hidden);
    if (!m.op_tap_copy || !m.op_tap_final_copy) return RAD_E_INVAL;
    return RAD_OK;
}

static int declare_dflash2(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx, Model& m) {
    const auto& g = m.g;
    const auto& s = m.s;

    Dflash2MetaOpts o{};
    o.tag            = "NemoChonk-DFlash2";
    o.log_prefix     = "radiance: mistrallarge5";
    o.ck_head        = nullptr;
    o.base_layer     = (int)s.n_sub + kMtpLayers +
                       (int)rad_meta_geti(meta, "vision_encoder.num_hidden_layers", 0);
    o.n_taps         = m.n_taps;
    o.src_buf        = m.b_dfsrc;
    o.tok_embd       = m.token;
    o.head_w         = 0;
    o.kv_repl_ok     = true;
    o.probe_i8       = true;
    o.allow_mixed_kv = true;
    {
        const char* re = std::getenv("RADIANCE_DF2_REPL");
        o.repl_layers = (g.world > 1) && !(re && re[0] == '0' && !re[1]);
    }
    o.on_wire = [](RadBuilder*, const Geom&, int64_t, int64_t, Dflash2& df, Dflash2::Wire&, void* p) -> int {
        df.w_thead = *(const rad_weight*)p;
        return RAD_OK;
    };
    o.on_wire_ctx = &m.head;
    RAD_ARCH_TRY(declare_dflash2_from_meta(b, m.nm, meta, ctx, g, o, &m.df, &m.dfw, &m.kv_draft));
    m.have_df = true;
    return RAD_OK;
}
static std::unique_ptr<Model> models[MAX_SLOTS];
static thread_local std::unique_ptr<Model> probe_model;

/* The trunk's format, read off the first dense FFN's w2 (its probe makes the name map, so the
 * block's declare does not probe it again): plain bf16 (the release as stored) or int8 (the IQ8R
 * recipe). Anything else is refused: the release's MXFP8 pairs are not served (), and block fp8 has no recipe here. */
static int probe_trunk(RadBuilder* b, Model& m, const RadModelMeta* meta, const RadBuildCtx* ctx,
                       int world) {
    bool found_dense = false;
    for (Layer& lay : m.layers) {
        if (lay.bl.ffn != '-') continue;
        const int j = lay.bl.ffn_at;
        const char* dn = m.nm.f("blk.%d.ffn_down", j);
        RAD_ARCH_TRY(lay.dense.mlp.down.probe(b, m.nm, m.g, dn,
                                              { m.nm.ckpt("layers.%d.ffn.ffn.w2.weight", j) }));
        RadEncoding e{};
        const bool known = weight_enc(b, m.nm.f("%s.weight", dn), &e);
        const bool plain = known && rad_enc_is(&e, "plain") && e.n_planes == 1 &&
                           e.plane[0].dtype == RAD_BF16;
        m.trunk_i8 = lay.dense.mlp.down.probed_i8;
        m.trunk_g8 = lay.dense.mlp.down.probed_g8;
        m.g.w_bf16 = plain;
        if (!plain && !m.trunk_i8) {
            fprintf(stderr, "radiance: mistrallarge5: the trunk linears are served as plain bf16 "
                            "(the release as stored) or int8 (the IQ8R recipe); '%s' is neither\n",
                    m.nm.ckpt("layers.%d.ffn.ffn.w2.weight", j));
            return RAD_E_UNSUPPORTED;
        }
        found_dense = true;
        break;
    }
    if (!found_dense) m.g.w_bf16 = true;
    m.gdp_o_i8 = m.trunk_i8;
    m.gdp_o_g8 = m.trunk_g8;
    for (Layer& lay : m.layers) {
        if (lay.bl.mixer != 'M') continue;
        const int i = lay.bl.mix;
        RAD_ARCH_TRY(lay.gdp.out.probe(
            b, m.nm, m.g, m.nm.f("blk.%d.gdp_out", i),
            { m.nm.ckpt("layers.%d.attention.wo.weight", i) }));
        m.gdp_o_i8 = lay.gdp.out.probed_i8;
        m.gdp_o_g8 = lay.gdp.out.probed_g8;
        break;
    }
    const char* exp_split_opt =
        rad_param_gets(meta->options, meta->n_options, "expert-split", "experts");
    const bool want_width_split = !std::strcmp(exp_split_opt, "width");
    auto width_ok_for = [&](int64_t w) {
        return NemoChonkMoe::can_split_width(w, world, RAD_SCALE_GROUP) ||
               NemoChonkMoe::can_split_width(w, world, 512);
    };
    bool can_width_split = world > 1 && !ctx->expert_file_tier;
    int64_t bad_width = 0;
    int bad_layer = -1;
    if (can_width_split) {
        for (const Layer& lay : m.layers) {
            if (lay.bl.ffn != 'E') continue;
            const int64_t lw = m.s.moe_ff_at(lay.bl.ffn_at);
            if (!width_ok_for(lw)) {
                can_width_split = false;
                bad_width = lw;
                bad_layer = lay.bl.ffn_at;
                break;
            }
        }
        if (can_width_split && m.want_mtp) {
            const int ml = (int)m.s.n_sub;
            const int64_t mw = m.s.moe_ff_at(ml);
            if (!width_ok_for(mw)) {
                can_width_split = false;
                bad_width = mw;
                bad_layer = ml;
            }
        }
    }
    bool use_width_split = can_width_split && want_width_split;
    if (want_width_split && !can_width_split && world > 1) {
        fprintf(stderr, "radiance: mistrallarge5: -o expert-split=width cannot split %lld-wide "
                        "experts (layer %d) across %d ranks under this configuration\n",
                (long long)(bad_layer >= 0 ? bad_width : m.s.moe.expert_ff), bad_layer, world);
        return RAD_E_UNSUPPORTED;
    }
    if (use_width_split && (m.s.n_moe || m.want_mtp)) {
        m.moe_cfg.n_expert = m.s.moe.experts;
        m.moe_cfg.expert_base = 0;
        m.moe_cfg.width_split = true;
    }
    bool probed_first_moe = false;
    auto probe_moe_layer = [&](int j, const char* pre, Names& lnm, NemoChonkFfnShape& ls,
                               NemoChonkMoe::Config& lc, MoeQ::Src& out_ms, bool& has_out,
                               int64_t& out_eff_w, bool first, bool* split_failed) -> int {
        *split_failed = false;
        ls = m.s.moe_shape_for(j);
        lc = m.moe_cfg;
        if (m.calib_out_dir && j >= m.calib_layer_lo && j < m.calib_layer_hi) {
            lc.calib = true;
            lc.calib_dir = m.calib_out_dir;
            lc.calib_tokens = m.calib_tokens;
        }
        RAD_ARCH_TRY(NemoChonkMoe::probe(b, lnm, m.g, j, ls, lc, pre, &out_ms));
        has_out = true;
        if (first) {
            m.probed_moe0 = out_ms;
            m.probed_moe0_at = j;
            m.moe_cfg.expert_a8 = out_ms.cfg.expert_iqr || out_ms.cfg.expert_i8;
            lc.expert_a8 = m.moe_cfg.expert_a8;
        }
        if (lc.width_split) {
            const int64_t unit = NemoChonkMoe::probed_width_unit(b, lnm, j, ls, out_ms.cfg);
            const int ws_rc =
                NemoChonkMoe::configure_width_split(m.g, ls, unit, &lc, &out_ms.cfg);
            if (ws_rc != RAD_OK) {
                *split_failed = true;
                return ws_rc;
            }
        }
        out_eff_w = NemoChonkMoe::local_expert_ff(m.g, ls, lc);
        return RAD_OK;
    };
    for (Layer& lay : m.layers) {
        if (lay.bl.ffn != 'E') continue;
        const int j = lay.bl.ffn_at;
        const char* pre = m.nm.ckpt("layers.%d", j);
        if (!probed_first_moe) {
            RAD_ARCH_TRY(lay.moe.fc2.probe(
                b, m.nm, m.g, m.nm.f("blk.%d.ffn_latent_out", j),
                { m.nm.ckpt("%s.routed_expert_up_proj.weight", pre) }));
            RAD_ARCH_TRY(lay.moe.shared.down.probe(
                b, m.nm, m.g, m.nm.f("blk.%d.ffn_down_shexp", j),
                { m.nm.ckpt("%s.shared_experts.w2.weight", pre) }));
            m.moe_cfg.ln_probed = true;
            m.moe_cfg.ln_i8 = lay.moe.fc2.probed_i8;
            m.moe_cfg.ln_g8 = lay.moe.fc2.probed_g8;
            m.moe_cfg.sff_probed = true;
            m.moe_cfg.sff_i8 = lay.moe.shared.down.probed_i8;
            m.moe_cfg.sff_g8 = lay.moe.shared.down.probed_g8;
        }
        bool split_failed = false;
        const int rc = probe_moe_layer(j, pre, m.nm, lay.moe_shape, lay.moe_cfg, lay.probed_moe,
                                       lay.has_probed_moe, lay.local_eff_w, !probed_first_moe,
                                       &split_failed);
        if (rc != RAD_OK) return rc;
        probed_first_moe = true;
    }
    if (m.want_mtp) {
        const int ml = (int)m.s.n_sub;
        m.mtp.scope(ctx->scope);
        Names& mnm = m.mtp.nm;
        RadEncoding me{};
        const char* ep0 = mnm.f("blk.%d.ffn_gate_up_exps.0.weight", ml);
        const char* mpre = Ml5Mtp::kPre;
        m.mtp_moe_shape = m.s.moe_shape_for(ml);
        m.mtp_moe_cfg = m.moe_cfg;
        if (weight_enc(b, ep0, &me) || !probed_first_moe) {
            bool split_failed = false;
            const int rc = probe_moe_layer(ml, mpre, mnm, m.mtp_moe_shape, m.mtp_moe_cfg,
                                           m.probed_mtp_moe, m.have_probed_mtp_moe,
                                           m.mtp_local_eff_w, !probed_first_moe, &split_failed);
            if (rc != RAD_OK) return rc;
        } else {
            m.mtp_local_eff_w = NemoChonkMoe::local_expert_ff(m.g, m.mtp_moe_shape, m.mtp_moe_cfg);
            if (m.mtp_moe_cfg.width_split) {
                const int64_t unit = (m.mtp_moe_shape.expert_ff % 512 == 0) ? 512 : 128;
                const int ws_rc =
                    NemoChonkMoe::configure_width_split(m.g, m.mtp_moe_shape, unit, &m.mtp_moe_cfg);
                if (ws_rc != RAD_OK) return ws_rc;
                m.mtp_local_eff_w =
                    NemoChonkMoe::local_expert_ff(m.g, m.mtp_moe_shape, m.mtp_moe_cfg);
            }
        }
    }
    return RAD_OK;
}

/* A layer whose experts are stored at several rates (code widths, or widths left after dropping dead
 * units) needs each rate in one run of a rank's labels; one that has a single rate keeps the
 * checkpoint's numbering. One rank owns every expert and MoeQ relabels the layer itself; a width
 * split gives every rank a slice of each. */
static int moe_order(RadBuilder* b, Model& m, int world) {
    m.moe_order.clear();
    if (world < 2 || !m.s.n_moe || m.moe_cfg.width_split || m.calib_out_dir) return RAD_OK;
    const int64_t ne = m.s.moe.experts;
    std::vector<int64_t> base((size_t)world), count((size_t)world);
    for (int r = 0; r < world; ++r) {
        NemoChonkMoe::Config c;
        RAD_ARCH_TRY(NemoChonkMoe::expert_window(m.s.moe, world, r, &c));
        base[(size_t)r] = c.expert_base;
        count[(size_t)r] = c.n_expert;
    }
    std::vector<float> share((size_t)ne);
    for (const Layer& lay : m.layers) {
        if (lay.bl.ffn != 'E') continue;
        const int j = lay.bl.ffn_at;
        std::vector<int> rate;
        RAD_ARCH_TRY(MoeQ::rate_groups(b, m.nm, j, ne, &rate));
        if (*std::max_element(rate.begin(), rate.end()) == 0) continue;
        const int st = rad_expert_profile(b, j, share.data(), ne);
        if (st < 0 && st != RAD_E_NOTFOUND) return st;
        if (m.moe_order.size() <= (size_t)j) m.moe_order.resize((size_t)j + 1);
        if (!expert_order_by_rate(rate, st < 0 ? nullptr : share.data(), base, count,
                                  &m.moe_order[(size_t)j]))
            return RAD_E_INVAL;
    }
    return RAD_OK;
}

/* The two per-model state groups of the GDP mixers: the recurrent state (f32, whole heads a rank,
 * [head_v, head_k] per head) and the causal conv window (bf16, this rank's conv channels). */
static int declare_gdp_groups(RadBuilder* b, Model& m) {
    RadKVGroupDecl st{};
    st.kind = RAD_KV_LINEAR;
    st.dtype = RAD_F32;
    st.n_head_kv = m.gdp_cfg.n_head;
    st.state_dim[0] = m.gdp_cfg.head_v;
    st.state_dim[1] = m.gdp_cfg.head_k;
    m.gdp_state = rad_decl_kv_group(b, m.nm.f("kv_gdp_state"), &st);
    RadKVGroupDecl cv{};
    cv.kind = RAD_KV_CONV;
    cv.dtype = RAD_BF16;
    cv.n_head_kv = 1;
    cv.head_dim = m.gdp_cfg.conv_dim();
    cv.conv_width = m.gdp_cfg.conv_width;
    m.gdp_conv = rad_decl_kv_group(b, m.nm.f("kv_gdp_conv"), &cv);
    return m.gdp_state && m.gdp_conv ? RAD_OK : RAD_E_INVAL;
}

static int buffers(RadBuilder* b, Model& m) {
    auto& g = m.g;
    auto& s = m.s;
    auto& nm = m.nm;
    const int64_t T = g.max_tok, E = g.n_embd;
    auto bf = [&](const char* n, std::initializer_list<int64_t> shape) {
        return decl_b(b, nm.f("%s", n), RAD_BF16, shape);
    };
    m.embd = bf("embed", { T, E });
    m.S = bf("wres", { T, s.wr.streams * E });
    m.rd = bf("wres_read", { T, E });
    m.y = bf("branch", { T, E });
    m.act.x = bf("normed", { T, E });
    RAD_ARCH_TRY(m.act.declare_pair(b, nm, g, "normed", E, 0, m.trunk_i8, m.trunk_g8,
                                    "rmsnorm_had_quant_i8g"));
    const bool need_moe = s.n_moe || m.want_mtp, need_sdsa = s.n_sdsa || m.want_mtp;
    const bool need_route = s.n_moe || (m.want_mtp && s.mtp_shortcut_moe);
    if (need_route) {
        m.route.x = bf("route_normed", { T, E });
        RAD_ARCH_TRY(m.route.declare_pair(b, nm, g, "route_normed", E, 0, m.trunk_i8, m.trunk_g8,
                                          "rmsnorm_had_quant_i8g"));
    }
    m.final_hidden = decl_b(b, nm.f("final_hidden"), RAD_BF16, { T, E }, RAD_BUF_PERSIST);
    m.logit_input = bf("logit_input", { g.max_logit_rows, E });
    m.logits = decl_b(b, nm.f("logits"), RAD_F32, { g.max_logit_rows, g.n_vocab });
    RAD_ARCH_TRY(rad_declare_logits(b, m.logits));
    if (!m.embd || !m.S || !m.rd || !m.y || !m.act.x || !m.final_hidden || !m.logit_input ||
        !m.logits || (need_route && !m.route.x))
        return RAD_E_INVAL;

    /* The blocks' scratch, shared by every layer of a kind (each declare binds the layer's own
     * weights). The mixers and the FFNs read the normed input (act) and write the branch (y). */
    if (s.n_gdp) {
        m.gdp_wire.h = m.act;
        m.gdp_wire.out = m.y;
        const bool gdp_o_i8 = m.gdp_o_i8 && (m.gdp_cfg.v_dim() % m.gdp_o_g8 == 0);
        RAD_ARCH_TRY(GdpQ::buffers(b, nm, g, m.gdp_cfg, &m.gdp_wire, gdp_o_i8, m.gdp_o_g8));
    }
    if (need_sdsa) {
        m.sdsa_wire.in = m.act;
        m.sdsa_wire.out = m.y;
        RAD_ARCH_TRY(Sdsa::declare_wire(b, nm, g, &m.sdsa_wire, s.idx_heads));
    }
    if (s.n_dense) {
        m.dense_wire.in = m.act;
        m.dense_wire.out = m.y;
        RAD_ARCH_TRY(NemoChonkDense::declare_wire(b, nm, g, m.moe_shape, &m.dense_wire));
    }
    if (need_moe) {
        m.moe_wire.shortcut = need_route ? m.route : m.act;
        m.moe_wire.in = m.act;
        m.moe_wire.out = m.y;
        const int64_t route_layers = m.s.n_sub + (m.want_mtp ? 1 : 0);
        /* The wire is shared by calibrated and uncalibrated layers; MXFP4 calibration taps
         * (calib_bf16) read eff.x, so allocate it whenever a calibration pass can run. */
        NemoChonkMoe::Config wcfg = m.moe_cfg;
        if (m.calib_out_dir) wcfg.calib = true;
        RAD_ARCH_TRY(NemoChonkMoe::declare_wire(b, nm, g, m.moe_shape, wcfg, &m.moe_wire,
                                                route_layers, /*with_expert_wire=*/false));
        /* One egu/eff scratch pair per unique local expert width so `brows()` keeps the exact
         * trailing row stride for every layer (Radiance's arena aliases them automatically). */
        std::set<int64_t> uniq_eff_w;
        for (const Layer& lay : m.layers)
            if (lay.bl.ffn == 'E') uniq_eff_w.insert(lay.local_eff_w);
        if (m.want_mtp) uniq_eff_w.insert(m.mtp_local_eff_w);
        if (uniq_eff_w.empty())
            uniq_eff_w.insert(NemoChonkMoe::local_expert_ff(g, m.moe_shape, wcfg));
        const bool multi_w = uniq_eff_w.size() > 1;
        m.moe_exp_wires.clear();
        for (int64_t ew : uniq_eff_w) {
            char tag[32] = {};
            if (multi_w) std::snprintf(tag, sizeof tag, ".w%lld", (long long)ew);
            MoeQ::Wire tmp = m.moe_wire.moe;
            RAD_ARCH_TRY(NemoChonkMoe::declare_expert_wire(b, nm, g, m.moe_shape, wcfg, ew,
                                                           multi_w ? tag : nullptr, &tmp));
            m.moe_exp_wires[ew] = Model::ExpertWire{ tmp.egu, tmp.eff };
        }
        const auto& first = m.moe_exp_wires.begin()->second;
        m.moe_wire.moe.egu = first.egu;
        m.moe_wire.moe.eff = first.eff;
    }
    if (m.own_mtp_moe_wire) {
        m.mtp_moe_wire.shortcut = s.mtp_shortcut_moe ? m.route : m.act;
        m.mtp_moe_wire.in = m.act;
        m.mtp_moe_wire.out = m.y;
        RAD_ARCH_TRY(NemoChonkMoe::declare_wire(b, m.mtp.nm, g, m.mtp_moe_shape, m.mtp_moe_cfg,
                                                &m.mtp_moe_wire));
    }
    return RAD_OK;
}

/* A connection's checkpoint names (skeleton.md §7.2): `layers.<i>.<conn>.reader.read_logit`,
 * `.writer.write_logit`, `.writer.discount.retention_logit`. */
static WideRead::Src read_src(Names& nm, int i, const char* conn, const char* norm) {
    WideRead::Src r;
    r.logit = nm.ckpt("layers.%d.%s.reader.read_logit", i, conn);
    r.gain = nm.ckpt("layers.%d.%s.weight", i, norm);
    return r;
}
static WideWrite::Src write_src(Names& nm, int i, const char* conn) {
    WideWrite::Src w;
    w.write_logit = nm.ckpt("layers.%d.%s.writer.write_logit", i, conn);
    w.retention_logit = nm.ckpt("layers.%d.%s.writer.discount.retention_logit", i, conn);
    return w;
}

/* The MTP head (rad_block_ml5_mtp.h) around its SDSA and shortcut-MoE layer at index n_sub: the
 * same blocks as the trunk's, over the same scratch, binding the same core and index cache groups
 * at its own layer, its weights under `mtp_layers.0` and its declared names under the `mtp` scope.
 * Declared after the trunk's head, in the order draft_pass issues it. */
/* The draft-vocabulary shortlist (--draft-vocab): read the ranked global head rows,
 * keep this rank's share of the first draft-vocab-rows unique in-range ids, sorted ascending: about
 * rows / world rows of the head a rank where the vocab-split head reads n_vocab / world. */
static int read_draft_vocab(const RadModelMeta* meta, const Geom& g, int rank, int world,
                            std::vector<int32_t>* out) {
    out->clear();
    const char* path = rad_param_gets(meta->options, meta->n_options, "draft-vocab", "");
    if (!path || !*path) return RAD_OK;
    const int64_t want = rad_param_geti(meta->options, meta->n_options, "draft-vocab-rows", 49152);
    std::ifstream f(path);
    if (!f) {
        fprintf(stderr, "radiance: mistrallarge5: draft-vocab '%s' cannot be read\n", path);
        return RAD_E_INVAL;
    }
    std::vector<int32_t> ranked;
    std::vector<uint8_t> seen((size_t)g.n_vocab_all, 0);
    for (long long id; (int64_t)ranked.size() < want && f >> id;)
        if (id >= 0 && id < g.n_vocab_all && !seen[(size_t)id]) {
            seen[(size_t)id] = 1;
            ranked.push_back((int32_t)id);
        }
    /* Whole rows a rank: every rank's table and head the same height. */
    const size_t n = ranked.size() / (size_t)world * (size_t)world;
    if (n < (size_t)world) {
        fprintf(stderr, "radiance: mistrallarge5: draft-vocab '%s' holds fewer than %d usable ids\n",
                path, world);
        return RAD_E_INVAL;
    }
    for (size_t i = (size_t)rank; i < n; i += (size_t)world) out->push_back(ranked[i]);
    std::sort(out->begin(), out->end());
    return RAD_OK;
}

static int declare_mtp(RadBuilder* b, Model& m, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    auto& g = m.g;
    const int l = (int)m.s.n_sub;
    Ml5Mtp::Wire w;
    w.images = m.vision.on;
    w.final_hidden = m.final_hidden;
    w.logits = m.logits;
    w.branch = m.y;
    w.token = m.token;
    w.head = m.head;
    w.act = m.act;
    w.shortcut_moe = m.s.mtp_shortcut_moe;
    w.calib = m.mtp_calib;
    w.coupled = !m.mtp_calib && ctx->draft_coupling != 0;
    w.weights_only = m.want_df;
    w.route = w.shortcut_moe ? m.route : ActQ{};
    if (w.coupled && !m.draft_vocab.empty()) {
        RadEncoding de{};
        const char* own = m.nm.f("mtp.output.weight");
        w.head_src = weight_enc(b, own, &de) ? own : m.nm.f("output.weight");
        w.vocab = m.draft_vocab;
    }
    const bool sl = w.coupled && !w.vocab.empty();
    const char* q2_opt = rad_param_gets(meta->options, meta->n_options, "mtp-draft-head-q2", "on");
    const bool q2_off = std::strcmp(q2_opt, "off") == 0 ||
                        (std::strcmp(q2_opt, "auto") == 0 && g.world > 1 && !vocab_head_sharded(g));
    if (q2_off && w.coupled && !sl) {
        fprintf(stderr, "radiance: mistrallarge5: --draft-coupling on requires the 2-bit MTP "
                        "draft head (incompatible with mtp-draft-head-q2=%s)\n", q2_opt);
        return RAD_E_UNSUPPORTED;
    }
    const bool sh = sl ? (g.world > 1) : vocab_head_sharded(g);
    const bool use_q2 = sl ||
        (!q2_off && mtp_draft_head_q2(b, Ml5Mtp::head_name(m.mtp.nm), m.nm.ckpt("output.weight")));
    if (use_q2) {
        const int64_t dmpad = ((g.max_logit_rows + 15) / 16) * 16;
        const int64_t hrows = sl ? (int64_t)w.vocab.size() : (sh ? g.n_vocab : g.n_vocab_all);
        w.dq   = decl_b(b, m.nm.f("mtp_dq"),   RAD_I8,   { g.max_logit_rows, g.n_embd });
        w.ds   = decl_b(b, m.nm.f("mtp_ds"),   RAD_F32,  { g.max_logit_rows, 1 });
        w.dsum = decl_b(b, m.nm.f("mtp_dsum"), RAD_F32,  { g.n_embd / DraftHeadQ2::W2_GROUP, dmpad });
        w.dlog = decl_b(b, m.nm.f("mtp_dlog"), RAD_BF16, { g.max_logit_rows, hrows });
        w.didx = decl_b(b, m.nm.f("mtp_didx"), RAD_I32,  { g.max_logit_rows, Ml5Mtp::kDraftTopR });
        w.dval = decl_b(b, m.nm.f("mtp_dval"), RAD_F32,  { g.max_logit_rows, Ml5Mtp::kDraftTopR });
        if (!w.dq || !w.ds || !w.dsum || !w.dlog || !w.didx || !w.dval) return RAD_E_INVAL;
        if (sh) {
            w.dpair = decl_b(b, m.nm.f("mtp_dpair"), RAD_F32,
                             { g.max_logit_rows, Ml5Mtp::kDraftTopR, 2 });
            w.dgath = decl_b(b, m.nm.f("mtp_dgath"), RAD_F32,
                             { g.max_logit_rows, (int64_t)g.world * Ml5Mtp::kDraftTopR, 2 });
            if (!w.dpair || !w.dgath) return RAD_E_INVAL;
        }
        if (w.coupled) {
            /* Engine binds these by exact suffix "mtp_couple_draws" / "mtp_couple_state". */
            w.couple_draws = decl_b(b, m.nm.f("mtp_couple_draws"), RAD_U32,
                                    { g.max_seqs, RAD_MTP_COUPLE_DRAW_WORDS }, RAD_BUF_PERSIST);
            w.couple_state = decl_b(b, m.nm.f("mtp_couple_state"), RAD_U32,
                                    { g.max_spec, g.max_seqs, RAD_MTP_COUPLE_STATE_WORDS },
                                    RAD_BUF_PERSIST);
            if (!w.couple_draws || !w.couple_state) return RAD_E_INVAL;
        }
    } else if (w.coupled) {
        fprintf(stderr, "radiance: mistrallarge5: --draft-coupling on requires mtp.draft_head.weight "
                        "(U2) in the container\n");
        return RAD_E_UNSUPPORTED;
    }
    RAD_ARCH_TRY(m.mtp.declare_inputs(b, g, w, l));

    /* A cache group holds one row format: when the MTP head keeps bf16 beside an fp8 trunk, it
     * gets its own core group while continuing to share the FP8 indexer cache group. */
    Sdsa::Caches* hc = &m.sdsa_caches;
    if (m.mtp_sdsa_cfg.fp8_kv != m.sdsa_cfg.fp8_kv) {
        m.mtp_caches = Sdsa::Caches{};
        m.mtp_caches.index = m.sdsa_caches.index;
        hc = &m.mtp_caches;
    }
    const bool fuse_sdsa_ar =
        !m.mtp_calib && w.shortcut_moe && Ml5Mtp::can_fuse_sdsa_ar(b, g, w.act);
    m.mtp_sdsa_cfg.reduce_out = !fuse_sdsa_ar;
    m.mtp_sdsa_cfg.prune_history = !m.mtp_calib && w.shortcut_moe && g.max_seqs > 1;
    /* The head's routed arm reads x0 only, so one rank issues its first half, through the CPU
     * tail's post, ahead of the head's attention, as the trunk's shortcut blocks do around their
     * mixer (Model::headstart). The MoE stays declared behind the attention: its wires are the
     * trunk's, live from the trunk's first shortcut block to here, so none shares bytes with the
     * attention's. A head with wires of its own has no such span and keeps the declared order. */
    if (g.world == 1 && w.shortcut_moe && !m.mtp_calib && !m.own_mtp_moe_wire && m.s.n_moe > 0)
        RAD_ARCH_TRY(m.mtp.declare_route(b));
    RAD_ARCH_TRY(m.mtp_sdsa.declare(b, m.mtp.nm, g, l, m.sdsa_wire,
                                    m.mtp.nm.ckpt("%s.attention", Ml5Mtp::kPre), hc,
                                    m.mtp_sdsa_cfg));
    RAD_ARCH_TRY(m.mtp.declare_join(b, fuse_sdsa_ar));
    /* The head sums routed + shared itself (one stream, no wide write to do it). At TP2 on the
     * exact wire with ar_rmsnorm available, leave the TP-sharded routed + shared reduction to
     * Ml5Mtp::step_head so combine + ar_rmsnorm replaces add + all_reduce + add_rmsnorm; when
     * fc2 is not column-sharded, NemoChonkMoe keeps its own shared reduction and combine. */
    const bool can_ar_head = g.world == 2 && g.wire_exact && (g.n_embd & 7) == 0 &&
                             rad_op_declared(b, "ar_rmsnorm") != 0;
    NemoChonkMoe::Config mc = m.mtp_moe_cfg;
    mc.combine = true;
    mc.own_reduce = !can_ar_head;
    NemoChonkMoe::Wire mw = m.own_mtp_moe_wire ? m.mtp_moe_wire : m.moe_wire;
    if (!m.own_mtp_moe_wire) {
        const auto ewit = m.moe_exp_wires.find(m.mtp_local_eff_w);
        if (ewit == m.moe_exp_wires.end()) return RAD_E_INVAL;
        mw.moe.egu = ewit->second.egu;
        mw.moe.eff = ewit->second.eff;
    }
    if (!w.shortcut_moe) mw.shortcut = m.act;
    RAD_ARCH_TRY(m.mtp_moe.declare(b, m.mtp.nm, g, l, m.mtp_moe_shape, mc, mw,
                                   Ml5Mtp::kPre,
                                   m.have_probed_mtp_moe ? &m.probed_mtp_moe : nullptr));
    RAD_ARCH_TRY(m.mtp.declare_head(b, m.mtp_moe.needs_reduce(),
                                    m.mtp_moe.combined_out() ? 0 : mw.sout));
    m.have_mtp = true;
    return RAD_OK;
}
static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx || ctx->is_draft || ctx->rank < 0 || ctx->rank >= MAX_RANKS ||
        rad_build_slot(ctx) < 0 || rad_build_slot(ctx) >= MAX_SLOTS)
        return RAD_E_INVAL;
    const int world = ctx->world_size ? ctx->world_size : 1;
    auto& slot = ctx->shape_probe ? probe_model : models[rad_build_slot(ctx)];
    slot = std::make_unique<Model>();
    auto& m = *slot;
    auto& g = m.g;
    auto& s = m.s;
    m.nm = Names(ctx->scope);
    auto& nm = m.nm;
    RAD_ARCH_TRY(read_shape(meta, s));
    if (world != 1 && world != 2 && world != 4 && world != 8) {
        fprintf(stderr, "radiance: mistrallarge5: --tp %d; the head splits are built for 1, 2, 4 or 8 "
                        "ranks\n", world);
        return RAD_E_UNSUPPORTED;
    }
    if (s.n_gdp && s.gdp.n_head_all % world) {
        fprintf(stderr, "radiance: mistrallarge5: %lld GDP heads do not split over %d ranks\n",
                (long long)s.gdp.n_head_all, world);
        return RAD_E_UNSUPPORTED;
    }
    /* Calibration output: the MTP layer joins the calibrated tail when its index sits
     * inside the requested range, and RAD_DRAFT_HISTORY carries the full trunk history through
     * the head instead of drafting. */
    const char* cdir = (ctx->calib_dir && *ctx->calib_dir) ? ctx->calib_dir : calib_dir();
    if (ctx->shape_probe && cdir) return RAD_E_UNSUPPORTED;
    m.calib_out_dir = cdir;
    m.calib_tokens = ctx->calib_tokens > 0 ? ctx->calib_tokens : 0;
    m.calib_layer_lo = ctx->calib_layer_hi > 0 ? ctx->calib_layer_lo : 0;
    m.calib_layer_hi = ctx->calib_layer_hi > 0 ? ctx->calib_layer_hi : s.n_sub;
    const bool want_mtp_calib = cdir && ctx->max_spec == 0 && ctx->calib_tokens > 0 &&
                                s.n_mtp > 0 && s.n_sub >= m.calib_layer_lo &&
                                s.n_sub < m.calib_layer_hi;
    m.mtp_calib = want_mtp_calib;
    if (rad_ctx_draft_head(ctx) != 0) {
        const char* dr = rad_param_gets(meta->options, meta->n_options, "drafter", "auto");
        if (std::strcmp(dr, "dflash2") == 0 && !dflash2_named(meta)) {
            fprintf(stderr, "radiance: mistrallarge5: drafter=dflash2 requested but the container "
                            "carries no DFlash2 drafter\n");
            return RAD_E_UNSUPPORTED;
        }
    }
    if (rad_ctx_draft_head(ctx) != 0 && dflash2_wanted(meta)) {
        m.want_df = true;
        m.want_mtp = want_mtp_calib || (both_drafters(meta) && s.n_mtp > 0);
    } else {
        m.want_mtp = rad_ctx_draft_head(ctx) != 0 || want_mtp_calib;
    }
    if (m.want_mtp) {
        if (s.n_mtp == 0) {
            fprintf(stderr, "radiance: mistrallarge5: --num-speculative-tokens %d and the checkpoint "
                            "carries no MTP head (mtp.n_layers); serve with 0\n", ctx->max_spec);
            return RAD_E_UNSUPPORTED;
        }
        RAD_ARCH_TRY(check_mtp(meta, s));
    }
    RAD_ARCH_TRY(geom_from(g, meta, ctx, "bf16", RAD_BF16));
    if (m.want_mtp && !m.mtp_calib)
        RAD_ARCH_TRY(read_draft_vocab(meta, g, ctx->rank, world, &m.draft_vocab));
    /* geom_from checked the SDSA core's heads (n_head / world, the one KV head replicated). */

    m.gdp_cfg = s.gdp;
    m.gdp_cfg.n_head = s.gdp.n_head_all / world;
    m.moe_shape = s.moe;
    const uint32_t kv_dt = rad_kv_cache_dtype(ctx, RAD_BF16);
    if (kv_dt != RAD_BF16 && kv_dt != RAD_F8E4M3) {
        fprintf(stderr, "radiance: mistrallarge5: kv-cache-dtype '%s' is not supported; use bf16 or fp8\n",
                rad_dtype_name(kv_dt));
        return RAD_E_UNSUPPORTED;
    }
    g.kv_dtype = kv_dt == RAD_F8E4M3 ? "fp8_e4m3" : "bf16";
    m.sdsa_cfg.fp8_kv = Sdsa::fp8_kv_default(g);
    m.sdsa_cfg.idx_heads = s.idx_heads;
    m.mtp_sdsa_cfg = m.sdsa_cfg;
    m.mtp_sdsa_cfg.idx_heads = rad_meta_geti(meta, "mtp.dsa.n_heads", s.idx_heads);
    /* mtp-kv-fp8 decides whether the head follows the trunk's FP8 core. The container says the head
     * was served with BF16 (mtp.dsa.fp8_kv_cache 0) and auto keeps that; on overrides it, because
     * the trunk's coupled traversal verifies every draft against its own FP8 cache, so a draft's
     * FP8 KV cannot change an output and the head may as well share kv_sdsa_core (one row format
     * per group) instead of spending a second, unstreamed BF16 one. With a BF16 trunk on changes
     * nothing: the head already inherits BF16. */
    const char* mtp_kv_opt =
        rad_param_gets(meta->options, meta->n_options, "mtp-kv-fp8", "auto");
    if (!std::strcmp(mtp_kv_opt, "off"))
        m.mtp_sdsa_cfg.fp8_kv = false;
    else if (s.mtp_kv_bf16 && std::strcmp(mtp_kv_opt, "on") != 0)
        m.mtp_sdsa_cfg.fp8_kv = false;
    /* The streamed core group's free-ring ceiling (Geom::kv_stream_layers, core/kvstream/plan.h's
     * kv_resolve_declare): the layers bound to the core the engine will choose. A bf16 core is
     * wider than the 528-byte FP8 core, so MTP joins the trunk count only when it shares it; when
     * the trunk is FP8 and the head forces BF16, that head's separate group is the wider one. */
    if (g.kv_resident > 0) {
        if (m.want_mtp && m.sdsa_cfg.fp8_kv && !m.mtp_sdsa_cfg.fp8_kv)
            g.kv_stream_layers = 1;
        else
            g.kv_stream_layers = s.n_sdsa + (m.want_mtp && m.mtp_sdsa_cfg.fp8_kv ==
                                                               m.sdsa_cfg.fp8_kv ? 1 : 0);
    }
    if (s.fp8_kv && !m.sdsa_cfg.fp8_kv && ctx->rank == 0 && !ctx->shape_probe)
        fprintf(stderr, "radiance: mistrallarge5: checkpoint specifies dsa.fp8_kv_cache=1; "
                        "serving with --kv-cache-dtype bf16 (pass --kv-cache-dtype fp8 for the "
                        "528-byte native cache)\n");
    if (s.n_moe || m.want_mtp) {
        RAD_ARCH_TRY(NemoChonkMoe::expert_window(s.moe, world, ctx->rank, &m.moe_cfg,
                                                 ctx->expert_split));
        if (world > 1 && m.moe_cfg.n_expert * world != s.moe.experts)
            rad_note(b, "routed experts split unevenly (expert-split): rank %d holds %lld of %lld "
                        "a layer, from %lld", ctx->rank, (long long)m.moe_cfg.n_expert,
                     (long long)s.moe.experts, (long long)m.moe_cfg.expert_base);
    }
    /* The routed and shared updates are summed in the wide write (§4.5), not in the MoE. */
    m.moe_cfg.combine = false;

    m.layers.resize(s.blocks.size());
    for (size_t k = 0; k < s.blocks.size(); ++k) m.layers[k].bl = s.blocks[k];
    RAD_ARCH_TRY(probe_trunk(b, m, meta, ctx, world));
    RAD_ARCH_TRY(moe_order(b, m, world));
    /* A container converted before the head was declared (or with --max-spec 0) has none of its
     * tensors. Only a serve reads a container (rad-convert reads the checkpoint, which has them),
     * so this is a speculative serve: refused by name rather than left to the missing weight.
     * Asked through mtp_linear's name map, which the head's declare reuses. */
    if (m.want_mtp) {
        RAD_ARCH_TRY(m.mtp.map_eh(b));
        RadEncoding e{};
        if (!weight_enc(b, m.mtp.nm.f("eh_proj.weight"), &e)) {
            fprintf(stderr, "radiance: mistrallarge5: --num-speculative-tokens %d and the container "
                            "has no MTP head (mtp_linear, mtp_layers.0.*: converted with --max-spec "
                            "0, or before the head was declared); serve with 0\n", ctx->max_spec);
            return RAD_E_UNSUPPORTED;
        }
        const int ml = (int)s.n_sub;
        m.mtp_moe_cfg.combine = true;
        m.mtp_moe_cfg.own_reduce = true;
        char mtp_lat_out[64], mtp_sh_dn[64];
        std::snprintf(mtp_lat_out, sizeof mtp_lat_out, "blk.%d.ffn_latent_out", ml);
        std::snprintf(mtp_sh_dn,   sizeof mtp_sh_dn,   "blk.%d.ffn_down_shexp", ml);
        RAD_ARCH_TRY(m.mtp_moe.fc2.probe(
            b, m.mtp.nm, m.g, NemoChonkMoe::resolve_stem(b, m.mtp.nm, mtp_lat_out),
            { m.mtp.nm.ckpt("%s.routed_expert_up_proj.weight", Ml5Mtp::kPre) }));
        RAD_ARCH_TRY(m.mtp_moe.shared.down.probe(
            b, m.mtp.nm, m.g, NemoChonkMoe::resolve_stem(b, m.mtp.nm, mtp_sh_dn),
            { m.mtp.nm.ckpt("%s.shared_experts.w2.weight", Ml5Mtp::kPre) }));
        m.mtp_moe_cfg.ln_probed = true;
        m.mtp_moe_cfg.ln_i8 = m.mtp_moe.fc2.probed_i8;
        m.mtp_moe_cfg.ln_g8 = m.mtp_moe.fc2.probed_g8;
        m.mtp_moe_cfg.sff_probed = true;
        m.mtp_moe_cfg.sff_i8 = m.mtp_moe.shared.down.probed_i8;
        m.mtp_moe_cfg.sff_g8 = m.mtp_moe.shared.down.probed_g8;
        if (m.calib_out_dir && ml >= m.calib_layer_lo && ml < m.calib_layer_hi) {
            m.mtp_moe_cfg.calib = true;
            m.mtp_moe_cfg.calib_dir = m.calib_out_dir;
            m.mtp_moe_cfg.calib_tokens = m.calib_tokens;
        }
        if (!m.have_probed_mtp_moe) {
            RAD_ARCH_TRY(NemoChonkMoe::probe(b, m.mtp.nm, m.g, ml, m.mtp_moe_shape, m.mtp_moe_cfg,
                                             Ml5Mtp::kPre, &m.probed_mtp_moe));
            m.have_probed_mtp_moe = true;
        }
        m.mtp_moe_cfg.expert_a8 = m.probed_mtp_moe.cfg.expert_iqr || m.probed_mtp_moe.cfg.expert_i8;
        if (s.n_moe == 0) {
            m.moe_cfg = m.mtp_moe_cfg;
        } else if (m.mtp_moe_cfg.expert_a8 != m.moe_cfg.expert_a8 ||
                   m.mtp_moe_cfg.sff_i8 != m.moe_cfg.sff_i8 ||
                   (m.mtp_moe_cfg.sff_i8 && m.mtp_moe_cfg.sff_g8 != m.moe_cfg.sff_g8) ||
                   m.mtp_moe_cfg.ln_i8 != m.moe_cfg.ln_i8 ||
                   (m.mtp_moe_cfg.ln_i8 && m.mtp_moe_cfg.ln_g8 != m.moe_cfg.ln_g8)) {
            m.own_mtp_moe_wire = true;
        }
    }
    /* The int8 trunk's activations are quantised per the trunk's scale group (declare_trunk). */
    g.i8_group = m.trunk_i8 ? m.trunk_g8 : 0;
    if (m.trunk_i8 && s.n_dense && s.ff_dense % m.trunk_g8) {
        fprintf(stderr, "radiance: mistrallarge5: the int8 trunk keeps a scale per %lld columns, "
                        "which does not divide the %lld-wide dense FFN\n",
                (long long)m.trunk_g8, (long long)s.ff_dense);
        return RAD_E_UNSUPPORTED;
    }
    if (m.trunk_i8 && (s.n_moe || m.want_mtp) &&
        (s.moe.latent % m.trunk_g8 || s.moe.shared_ff % m.trunk_g8)) {
        fprintf(stderr, "radiance: mistrallarge5: the int8 trunk keeps a scale per %lld columns, "
                        "which does not divide latent %lld or shared FFN %lld\n",
                (long long)m.trunk_g8, (long long)s.moe.latent, (long long)s.moe.shared_ff);
        return RAD_E_UNSUPPORTED;
    }
    RAD_ARCH_TRY(buffers(b, m));
    if (s.n_gdp) RAD_ARCH_TRY(declare_gdp_groups(b, m));

    /* The embedding, vocab-split with an exact reduce (each token's row comes from one rank), then
     * copied into every stream (skeleton.md §3.2: no scaling, no per-stream embedding). */
    RAD_ARCH_TRY(map_copy(b, nm.f("token_embd.weight"), nm.ckpt("tok_embeddings.weight")));
    RAD_ARCH_TRY(map_copy(b, nm.f("output.weight"), nm.ckpt("output.weight")));
    m.token = decl_w(b, nm.f("token_embd.weight"), RAD_BF16, { g.n_vocab, g.n_embd },
                     RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());
    /* bf16 as the release stores it, or the int8 grid (a bf16 scale per row per 128 of K) where a
     * recipe quantised it (nemochonk-nano-iq8r-head.recipe): logits_gemm reads either, and the MTP
     * draft reads this same head (declare_mtp), so both use one encoding. */
    m.head = decl_w(b, nm.f("output.weight"),
                    weight_codes_dtype(b, nm.f("output.weight"), RAD_BF16),
                    { g.n_vocab, g.n_embd }, RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());
    if (!m.token || !m.head) return RAD_E_INVAL;
    if (g.world > 1 && g.n_vocab_all % g.world) {
        RAD_ARCH_TRY(rad_weight_shard_span(b, m.token, g.vocab_off, g.vocab_off + g.n_vocab));
        RAD_ARCH_TRY(rad_weight_shard_span(b, m.head, g.vocab_off, g.vocab_off + g.n_vocab));
    }
    m.embed = rw(b,
                 RAD_OP(b, "embed_lookup",
                        RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n_embd", g.n_embd),
                                   RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", "bf16"),
                                   RAD_INT("vocab_offset", g.vocab_off)),
                        RAD_WEIGHTS(m.token)),
                 {}, { m.embd });
    /* Images: the tower's rows replace their [IMG] placeholders' embeddings before the exact
     * reduce (rank 0 carries them, the others zeros, as nemotronh's MediaRows). Its weight groups
     * follow the sublayers' and the MTP layer's: layer group n_sub belongs to the MTP head
     * (mtp_layers.0, declared at layer index n_sub), so the tower starts at n_sub + 1 whether or
     * not the deployment speculates, as hyv4flash puts its ViT after the draft layers. */
    RAD_ARCH_TRY(m.vision.declare(b, meta, ctx, nm, g.n_embd, (int)s.n_sub + kMtpLayers));
    if (m.vision.on) RAD_ARCH_TRY(m.inject.declare(b, g.max_tok, g.n_embd, m.embd));
    m.embed_ar = reduce(b, g, m.embd, true);
    if (!m.embed || (g.world > 1 && !m.embed_ar)) return RAD_E_INVAL;
    RAD_ARCH_TRY(m.enter.declare(b, g, s.wr, m.embd, m.S));
    if (m.want_df) RAD_ARCH_TRY(declare_dflash2_taps(b, meta, m));

    /* The blocks, each declared in the order step() issues it (the buffer plan reads liveness
     * from declaration order). At TP2 on the exact wire, ar_wres_write fuses every trunk sublayer's
     * all-reduce (and MoE's local routed + shared combine) into the wide-residual write. On shortcut
     * MoE blocks, the trunk loop runs inside a lane-1 window so collectives (ffn_junc and latent
     * ar_gather_ln / ar_ln) overlap with independent routed and shared compute on lane 0. */
    const bool fuse_ar_wres = WideWrite::can_fuse_ar(b, g, s.wr);
    Sdsa::Config trunk_sdsa_cfg = m.sdsa_cfg;
    trunk_sdsa_cfg.reduce_out = !fuse_ar_wres;
    const bool lane1_win = g.world > 1 && s.n_moe > 0;
    /* At one rank a shortcut block's routed arm, through MoeQ, is declared between its reads and
     * its mixer, as step() issues its first half there; the mixer, its write and the ffn read are
     * declared inside the MoE's declare (`between`), before the latent norm. MoeQ declares its ops
     * as one unit, so its second half (GEMMs, gather) is declared ahead of the mixer that step()
     * issues before it: every buffer it touches is the model-wide MoE wire, live from the first
     * shortcut block's MoE to the last one's, so none shares bytes with what the mixer, its write
     * or the ffn read write in between. That takes two shortcut blocks: a lone one's wire ends with
     * its gather, and the mixer declared behind it may get the same bytes. The expert planes are one
     * a local expert width (moe_exp_wires), so with several widths a plane need not live that long.
     * No headstart in either case.
     *
     * The shared expert then goes in front of the routed GEMMs (NemoChonkMoe::shared_first). Its
     * wires live from the first shortcut block's shared expert to the last one's, a span that
     * overlaps the routed arm's by the same two blocks, so the two share no bytes either. */
    char last_sc_mix = 0;
    for (const Layer& lay : m.layers) if (lay.bl.ffn == 'E') last_sc_mix = lay.bl.mixer;
    const bool last_mix_ok =
        last_sc_mix == 'M' ? s.n_gdp >= 2 : (last_sc_mix == '*' ? s.n_sdsa >= 2 : false);
    m.headstart = g.world == 1 && m.moe_exp_wires.size() == 1 && s.n_moe >= 2 && last_mix_ok;
    if (lane1_win) RAD_ARCH_TRY(rad_lane1_window_begin(b));
    WideWrite* pending = nullptr;
    bool lane1_gather_inv = false;
    bool lane1_gather_sorted = false;
    for (Layer& lay : m.layers) {
        const Block& bl = lay.bl;
        const int i = bl.mix;
        RAD_ARCH_TRY(lay.mix_read.declare_weights(
            b, nm, g, s.wr, i, nm.f("blk.%d.attn_read", i),
            read_src(nm, i, "attention_connection", "attention_norm"), m.S, m.rd, m.act));
        WideRead* route_rd = nullptr;
        if (bl.ffn == 'E') {
            WideRead::Src rs;
            rs.logit = nm.ckpt("layers.%d.shortcut_moe_reader.read_logit", i);
            rs.gain = nm.ckpt("layers.%d.shortcut_moe_pre_norm.weight", i);
            RAD_ARCH_TRY(lay.route_read.declare_weights(
                b, nm, g, s.wr, i, nm.f("blk.%d.route_read", i), rs, m.S, m.rd, m.route));
            route_rd = &lay.route_read;
        }
        RAD_ARCH_TRY(lay.mix_junc.declare(b, g, s.wr, pending, &lay.mix_read, route_rd));
        pending = nullptr;

        const char* pre = nm.ckpt("layers.%d.attention", i);
        const int j = bl.ffn_at;
        /* The mixer and its write, then the FFN's read (the junction declares the write's ops). */
        auto mixer_and_ffn_read = [&]() -> int {
            if (bl.mixer == 'M') {
                lay.gdp.own_reduce = !fuse_ar_wres;
                RAD_ARCH_TRY(lay.gdp.declare(b, nm, g, m.gdp_cfg, i, m.gdp_state, m.gdp_conv,
                                             m.gdp_wire, GdpQ::Src::from(nm, pre)));
            } else {
                RAD_ARCH_TRY(lay.sdsa.declare(b, nm, g, i, m.sdsa_wire, pre, &m.sdsa_caches,
                                              trunk_sdsa_cfg));
            }
            RAD_ARCH_TRY(lay.mix_write.declare_weights(
                b, nm, g, s.wr, i, nm.f("blk.%d.attn_write", i),
                write_src(nm, i, "attention_connection"), m.y, 0, m.S, fuse_ar_wres));
            pending = &lay.mix_write;
            if (!bl.ffn) return RAD_OK;
            RAD_ARCH_TRY(lay.ffn_read.declare_weights(
                b, nm, g, s.wr, j, nm.f("blk.%d.ffn_read", j),
                read_src(nm, j, "ffn_connection", "ffn_norm"), m.S, m.rd, m.act));
            RAD_ARCH_TRY(lay.ffn_junc.declare(b, g, s.wr, pending, &lay.ffn_read, nullptr,
                                              bl.ffn == 'E' && lane1_win && fuse_ar_wres));
            pending = nullptr;
            return RAD_OK;
        };
        const bool headstart = m.headstart && bl.ffn == 'E';
        if (!headstart) RAD_ARCH_TRY(mixer_and_ffn_read());
        if (!bl.ffn) continue;

        rad_buf u2 = 0;
        bool ffn_reduce = false;
        if (bl.ffn == '-') {
            lay.dense.own_reduce = !fuse_ar_wres;
            RAD_ARCH_TRY(lay.dense.declare(b, nm, g, j, m.moe_shape, m.dense_wire,
                                           nm.ckpt("layers.%d", j)));
            ffn_reduce = lay.dense.needs_reduce();
        } else {
            NemoChonkMoe::Config lc = lay.moe_cfg;
            lc.own_reduce = !fuse_ar_wres;
            lc.overlap_lane = lane1_win && fuse_ar_wres;
            if ((size_t)j < m.moe_order.size() && !m.moe_order[(size_t)j].empty())
                lc.expert_order = m.moe_order[(size_t)j].data();
            if (m.calib_out_dir && j >= m.calib_layer_lo && j < m.calib_layer_hi) {
                lc.calib = true;
                lc.calib_dir = m.calib_out_dir;
                lc.calib_tokens = m.calib_tokens;
            }
            NemoChonkMoe::Wire mw = m.moe_wire;
            const auto ewit = m.moe_exp_wires.find(lay.local_eff_w);
            if (ewit == m.moe_exp_wires.end()) return RAD_E_INVAL;
            mw.moe.egu = ewit->second.egu;
            mw.moe.eff = ewit->second.eff;
            RAD_ARCH_TRY(lay.moe.declare(b, nm, g, j, lay.moe_shape, lc, mw,
                                         nm.ckpt("layers.%d", j),
                                         lay.has_probed_moe ? &lay.probed_moe : nullptr,
                                         headstart ? std::function<int()>(mixer_and_ffn_read)
                                                   : std::function<int()>(),
                                         headstart ? i : -1));
            lay.moe.shared_first = headstart;
            u2 = lay.moe.combined_out() ? 0 : m.moe_wire.sout;
            ffn_reduce = lay.moe.needs_reduce();
            if (lane1_win && lay.ffn_junc.op_arw && lay.moe.can_overlap()) {
                m.dual_lane = true;
                if (lay.moe.op_ar_gather_ln) {
                    if (lay.moe.moe.scatter_inv) lane1_gather_inv = true;
                    else                         lane1_gather_sorted = true;
                }
            }
        }
        RAD_ARCH_TRY(lay.ffn_write.declare_weights(
            b, nm, g, s.wr, j, nm.f("blk.%d.ffn_write", j),
            write_src(nm, j, "ffn_connection"), m.y, u2, m.S, ffn_reduce));
        pending = &lay.ffn_write;
    }
    if (lane1_win) RAD_ARCH_TRY(rad_lane1_window_end(b));
    if (m.dual_lane) {
        const rad_buf cbufs[] = {
            m.S, m.y, m.act.x, m.act.cq(), m.act.cs(),
            m.moe_wire.moe.edn, m.moe_wire.moe.ew,
            lane1_gather_inv ? m.moe_wire.moe.inv : (rad_buf)0,
            lane1_gather_sorted ? m.moe_wire.moe.sorted : (rad_buf)0,
            m.moe_wire.lat.x,
            m.moe_wire.ln.x, m.moe_wire.ln.cq(), m.moe_wire.ln.cs(),
        };
        for (rad_buf cb : cbufs)
            if (cb) RAD_ARCH_TRY(rad_buf_concurrent(b, cb));
    }
    if (pending) {
        RAD_ARCH_TRY(pending->declare_ops(b, g));
        m.tail_write = pending;
    }

    /* The next-layer expert prefetch: each routed layer predicts the next one's experts from its
     * own router input (MoeQ::xp_next; the core runs it only where experts sit in a pinned pool). */
    {
        MoeQ* prev = nullptr;
        for (Layer& lay : m.layers) {
            if (lay.bl.ffn != 'E') continue;
            if (prev) prev->xp_next = &lay.moe.moe;
            prev = &lay.moe.moe;
        }
    }

    /* The final read port, the model norm and the untied head; fp32 logits from bf16 operands
     * (skeleton.md §3.6: the reference's torch.mm with out_dtype float32). */
    RAD_ARCH_TRY(m.readout.declare(b, nm, g, s.wr, nm.ckpt("wide_residual_readout.read_logit"),
                                   nm.ckpt("norm.weight"), m.S, m.rd, m.final_hidden));
    m.gather = rw(b,
                  RAD_OP(b, "gather_rows",
                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n", g.n_embd),
                                    RAD_STR("dtype", "bf16")),
                         RAD_NOWEIGHTS),
                  { m.final_hidden }, { m.logit_input });
    m.head_op = rw(b,
                   RAD_OP(b, "logits_gemm",
                          RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                     RAD_INT("n_vocab", g.n_vocab), RAD_INT("n_embd", g.n_embd),
                                     RAD_STR("dtype", "bf16")),
                          RAD_WEIGHTS(m.head)),
                   { m.logit_input }, { m.logits });
    if (!m.gather || !m.head_op) return RAD_E_INVAL;
    if (m.want_df) RAD_ARCH_TRY(declare_dflash2(b, meta, ctx, m));
    if (m.want_mtp && (!m.want_df || both_drafters(meta))) RAD_ARCH_TRY(declare_mtp(b, m, meta, ctx));
    rad_note(b,
             "NemoChonk-Nano (mistrallarge5): TP%d, %zu blocks over %lld sublayers: %d GDP, %d "
             "sparse attention, %d dense FFN, %d shortcut MoE (%zu pruned override(s), %zu local "
             "expert width scratch pair(s)); a %lld-stream wide residual; %s trunk; MTP draft head "
             "%s; Pixtral tower %s",
             world, s.blocks.size(), (long long)s.n_sub, s.n_gdp, s.n_sdsa, s.n_dense, s.n_moe,
             s.expert_ff_by_layer.size(), m.moe_exp_wires.size(), (long long)s.wr.streams,
             g.w_bf16 ? "bf16" : "int8", m.have_mtp ? "enabled" : "disabled",
             m.vision.on ? "on" : "off");
    return RAD_OK;
}

/* One draft pass (RadBatch::draft_pass): a history pass (< 0) over every row of the trunk step,
 * its MoE and head at the proposal rows, or round r > 1 at one row a sequence. */
static void draft_pass(RadCtx* c, Model& m, const RadBatch* batch) {
    if (m.have_df) {
        if (batch->draft_pass < 0) m.df.context(c, batch);
        else m.df.step(c, batch);
        return;
    }
    if (!m.have_mtp || batch->draft_pass == 1) {
        rad_step_fail(c, "mistrallarge5: no MTP draft head is declared, or a draft round 1 pass "
                         "(the history pass carries round 1)");
        return;
    }
    if (!m.mtp.images.ok(batch, batch->n_tok)) {
        rad_step_fail(c, "mistrallarge5: image rows need a declared vision tower and row data");
        return;
    }
    m.mtp.step_inputs(c, batch);
    /* A history pass with no proposal row fills the draft caches and ends there (calibration
     * runs every row through the layer for its tap instead). */
    if (!m.mtp.w.calib && batch->draft_pass < 0 && batch->n_draft_out <= 0) {
        m.mtp_sdsa.step_kv_only(c, batch);
        return;
    }
    const int64_t L = Ml5Mtp::head_rows(batch, m.mtp.w.calib);
    const bool headstart = m.mtp.headstart;
    if (headstart) {
        m.mtp.step_route(c, batch);
        m.mtp_moe.step_route_rows(c, L);
    }
    if (!m.mtp.w.calib && batch->draft_pass < 0 && batch->n_draft_out == 1 &&
        batch->n_seq == 1 && batch->n_tok > 1) {
        m.mtp_sdsa.step_history_tail1(c, batch);
        m.mtp.step_join_pruned(c, batch);
    } else if (!m.mtp.w.calib && m.mtp_sdsa.can_prune_history(batch)) {
        m.mtp_sdsa.step_history_pruned(c, batch);
        m.mtp.step_join_pruned(c, batch);
    } else {
        m.mtp_sdsa.step(c, batch);
        m.mtp.step_join(c, batch);
    }
    if (headstart) m.mtp_moe.step_experts_rows(c, L);
    else           m.mtp_moe.step_rows(c, L);
    m.mtp.step_head(c, batch);
}

static void step(RadCtx* c, const RadBatch* batch) {
    auto& m = *models[rad_slot(c)];
    const int64_t T = batch->n_tok, E = m.g.n_embd;
    if (batch->enc) {
        if (!m.vision.on) {
            rad_step_fail(c, "mistrallarge5: an encoder pass, and no vision tower is declared");
            return;
        }
        /* PixtralNative is replicated with no collectives, and core/engine_mm.cpp only reads back
         * rank 0 (`ranks_[0]`). Skip redundant peer passes so --vision-tower-placement ram reads
         * the pinned tower over PCIe once instead of per rank. */
        if (m.g.rank == 0) m.vision.step(c, batch);
        return;
    }
    if (m.have_mtp) m.mtp.upload_vocab(c);
    if (batch->draft_pass) {
        draft_pass(c, m, batch);
        return;
    }
    if (!m.inject.ok(batch, T)) {
        rad_step_fail(c, "mistrallarge5: image rows need a declared vision tower and row data");
        return;
    }
    RAD_ISSUE_N(c, m.embed, T, praw(batch->token_ids, RAD_I32, T), RAD_W(m.token),
                brows(m.embd, T));
    m.inject.step(c, batch, T, E);
    if (m.embed_ar) RAD_ISSUE_N(c, m.embed_ar, T * E, brows(m.embd, T), RAD_NONE);
    m.enter.step(c, m.embd, m.S, T);
    for (size_t bi = 0; bi < m.layers.size(); ++bi) {
        const Layer& l = m.layers[bi];
        /* Both reads of a shortcut block see the block input (skeleton.md §3.5). */
        l.mix_junc.step(c, T);
        if (m.have_df && bi > 0) {
            for (int ti = 0; ti < m.n_taps; ++ti)
                if (m.tap_block[ti] == (int)(bi - 1))
                    RAD_ISSUE_N(c, m.op_tap_copy, T, brows(m.act.x, T),
                                bcol(m.b_dfsrc, (int64_t)ti * E, E, T));
        }
        /* The routed arm's first half reads only the route read just written, so it goes in ahead
         * of the mixer, and with the CPU tail on, the post's experts run on the CPU while the card
         * runs the mixer (declare(): the mixer is declared inside the MoE's, in this order). */
        const bool headstart = m.headstart && l.bl.ffn == 'E';
        if (headstart) l.moe.step_route(c, batch);
        if (l.bl.mixer == 'M') l.gdp.step(c, batch);
        else                   l.sdsa.step(c, batch);
        if (!l.bl.ffn) continue;
        if (headstart) {
            l.ffn_junc.step(c, T);
            l.moe.step_experts(c, batch);
            continue;
        }
        if (l.bl.ffn == 'E' && m.dual_lane && l.ffn_junc.op_arw && l.moe.can_overlap()) {
            /* Overlap #1: mixer wide-residual all-reduce/read (lane 1) beside routed MoE
             * compute over m.route (lane 0). Acyclic cross-join orders m.act into shared and
             * routed outputs into the latent collective, then Overlap #2 runs the latent
             * collective (lane 1) beside the shared expert (lane 0) before fc2. */
            rad_lane_join(c, 0, 1);
            rad_lane(c, 1);
            l.ffn_junc.step(c, T);
            rad_lane(c, 0);
            l.moe.step_routed_compute(c, batch, T);
            rad_lane_join(c, 1, 0);
            rad_lane_join(c, 0, 1);
            rad_lane(c, 1);
            l.moe.step_routed_ar_norm(c, T);
            rad_lane(c, 0);
            l.moe.step_shared(c, T);
            rad_lane_join(c, 1, 0);
            l.moe.step_routed_finish(c, T);
            continue;
        }
        l.ffn_junc.step(c, T);
        if (l.bl.ffn == '-') l.dense.step(c, batch);
        else                 l.moe.step(c, batch);
    }
    if (m.tail_write) m.tail_write->step(c, T);
    m.readout.step(c, T);
    if (m.have_df) {
        for (int ti = 0; ti < m.n_taps; ++ti)
            if (m.tap_block[ti] == (int)(m.layers.size() - 1))
                RAD_ISSUE_N(c, m.op_tap_final_copy, T, brows(m.final_hidden, T),
                            bcol(m.b_dfsrc, (int64_t)ti * E, E, T));
    }
    if (batch->n_out > 0) {
        RAD_ISSUE_N(c, m.gather, batch->n_out, brows(m.final_hidden, T),
                    praw(batch->out_ids, RAD_I32, batch->n_out),
                    brows(m.logit_input, batch->n_out));
        RAD_ISSUE_N(c, m.head_op, batch->n_out, brows(m.logit_input, batch->n_out), RAD_W(m.head),
                    brows(m.logits, batch->n_out));
    }
}

static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    /* Every declare is the same graph at any max_tok. The vision tower's rows per output row (the
     * 2 x 2 merge), so an encoder pass bound is whole merged rows. A checkpoint with the MTP head
     * (mtp.n_layers 1) reports its draft depth (mtp.depth, 3 in the release), so `auto` resolves to
     * it; a serial head runs at any depth, so it is not fixed. Without the head, `auto` is 0. */
    out->shape_probe_ok = 1;
    out->kv_fp8_ok = 1;
    out->ar_slots_bounded = 1;
    if (dflash2_wanted(meta)) {
        Shape s{};
        int taps[Model::MAX_TAPS] = {};
        if (read_shape(meta, s) != RAD_OK ||
            dflash2_taps_valid(meta, (int64_t)s.blocks.size(), taps, Model::MAX_TAPS, nullptr)) {
            out->draft_depth = (int)rad_meta_geti(meta, "draft.dflash_config.block_size", 16) - 1;
            out->draft_depth_fixed = 1;
        }
    } else if (rad_meta_geti(meta, "mtp.n_layers", 0) == 1) {
        const int64_t hk = rad_meta_geti(meta, "gdp.qk_head_dim", 128);
        const int64_t hv = rad_meta_geti(meta, "gdp.v_head_dim", 64);
        const int64_t hh = rad_meta_geti(meta, "gdp.num_householder", 3);
        const int64_t tmax = (hk > 0 && hv > 0 && hh > 0) ? rad_gdp_anchor_tmax(hk, hv, hh) : 8;
        out->draft_depth = (int)std::min<int64_t>(
            rad_meta_geti(meta, "mtp.depth", Ml5Mtp::kDepth), std::max<int64_t>(1, tmax - 1));
        out->draft_depth_fixed = 0;
    }
    /* The SDSA core group streams from host RAM when --kv-resident carves a ring, in both its
     * supported cache formats. The indexer group stays resident, so the streamed rows resolve only
     * for the core. */
    out->kv_stream_ok = 1;
    /* Chained launches (RadArchProbe::chain_pays): the IQ8R decode's narrow GEMM, its activation
     * quantisers and fused norms have chained forms in libr4d. On 2 R9700 TP2 the greedy decode
     * went 74.2 -> 80.4 tok/s with no drafter and 110.4 -> 116.1 with the MTP head (greedy text
     * identical), so they are on with or without one. */
    out->chain_pays = RAD_CHAIN_ALWAYS;
    if (PixtralNative::present(meta)) {
        if (rad_meta_geti(meta, "vision_encoder.spatial_merge_size", 0) != 2)
            return RAD_E_UNSUPPORTED;
        out->enc_merge = 4;
    }
    return RAD_OK;
}
}  // namespace mistrallarge5

#ifndef RAD_ARCH_NO_EXPORTS
RAD_ARCH_PROBE(mistrallarge5)
static const char* const kMtpDraftHeadQ2[] = { "auto", "on", "off" };
static const char* const kExpertSplit[] = { "experts", "width" };
static const char* const kMtpKvFp8[] = { "auto", "on", "off" };
static const char* const kDrafter[] = { "auto", "dflash2", "mtp" };
static const RadOptionSpec kOptions[] = {
    { "mtp-draft-head-q2", RAD_OPT_ENUM, "on", kMtpDraftHeadQ2, 3,
      "2-bit MTP draft head: on uses it when present, auto skips it when unreranked "
      "(world > 1 without vocab sharding), off always uses lm_head" },
    { "draft-vocab", RAD_OPT_STRING, "", nullptr, 0,
      "a file of token ids, most frequent first: the MTP head drafts over its first "
      "draft-vocab-rows (coupled drafting; the output is unchanged)" },
    { "draft-vocab-rows", RAD_OPT_INT, "49152", nullptr, 0,
      "how many of draft-vocab's ids the MTP head drafts over, split evenly over the ranks" },
    { "expert-split", RAD_OPT_ENUM, "experts", kExpertSplit, 2,
      "TP expert sharding: experts keeps whole experts per rank (default, best prefill), "
      "width slices every expert across ranks (faster Flash decode)" },
    { "mtp-kv-fp8", RAD_OPT_ENUM, "auto", kMtpKvFp8, 3,
      "FP8 KV cache for the MTP draft head when the trunk uses --kv-cache-dtype fp8: auto follows "
      "the container (a BF16 head in its own core KV group when mtp.dsa.fp8_kv_cache is 0), on "
      "forces FP8 (the head shares kv_sdsa_core; the trunk verifies every draft, so outputs are "
      "unchanged; same as auto with a BF16 trunk), off forces BF16" },
    { "drafter", RAD_OPT_ENUM, "auto", kDrafter, 3,
      "which drafter a container holding both runs: auto and dflash2 take DFlash2, mtp the "
      "release's MTP head" },
};
extern "C" int rad_plugin_option_count(void) { return 6; }
extern "C" const RadOptionSpec* rad_plugin_option_at(int i) {
    return i >= 0 && i < 6 ? &kOptions[i] : nullptr;
}
/* Every per-instance state above is indexed by slot (rad_build_slot / rad_slot). */
RAD_ARCH_MULTI_INSTANCE()
/* The reply grammar: [THINK] reasoning and [TOOL_CALLS] calls (chat.h). */
RAD_ARCH_CHAT_FORMAT(mistrallarge5)
/* The release's bf16 trunk as stored (descriptor ""), and the IQ8R recipe's int8 trunk
 * (descriptor w8a8_fwht128, docs/ARCHITECTURES.md). */
RAD_ARCH_PLUGIN_CLAIMS(mistrallarge5, "0.1.0",
                       "Mistral Large 5 (NemoChonk-Nano): GDP linear attention, DSA sparse MQA, "
                       "shortcut latent MoE, 3-stream wide residual",
                       { "mistrallarge5", "", 0, 0 }, { "mistrallarge5", "w8a8_fwht128", 0, 0 })
#endif
