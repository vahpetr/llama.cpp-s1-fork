/* rad_block_moe_q.h -- the routed feed-forward block over quantised experts.
 *
 *   rmsnorm -> quant_act_fp8 -> router gemm -> router_topk -> moe_scatter
 *                            -> gate_up moe_gemm_q -> silu_mul + quant -> down moe_gemm_q
 *                            -> moe_gather
 *                            -> [shared expert: gate_up -> silu_mul + quant -> down -> gate]
 *                            -> add -> [all_reduce] -> residual add
 *
 * rad_block_mlp_q.h with the feed-forward routed; that header covers the gate/up fusion, the
 * fused norm/residual/collective and the bf16 activations. This one covers what routing changes.
 *
 * ============================== THE SHARED EXPERT ==============================
 *
 * Qwen3.5-MoE runs a dense expert beside the routed ones on every token, gated by a one-output
 * projection: `y = routed(x) + sigmoid(shared_gate(x)) * shared(x)` (`mlp.shared_expert.*` and
 * `mlp.shared_expert_gate.weight`). `moe_gather` applies the gate to the scalar and multiplies as
 * it sums the routed slots (docs/OPS.md's `scale_rows` says why `mul` cannot). A family without
 * one passes `Src::shared` null and the arm, buffers included, is not declared.
 *
 * ============================== ROW SLICING ==============================
 *
 * The expert intermediates are `top_k` times as tall as the step: at an 8192-token chunk and
 * top_k 8 the down projection's input is 65536 rows, 256 MiB at n_embd 2048. So the block runs in
 * passes of at most `Config::rows` tokens and declares those buffers at that height. Routing is
 * per pass (`expert_offset` and `sorted_tok` describe one pass), which is exact because a token's
 * routing depends only on that token.
 *
 * The default is 2048, the prefill chunk: core/sched/geometry.cpp clamps the chunk to the
 * linear-state checkpoint interval (2048 on this family), so the shipped configuration is one
 * pass. Slicing serves deployments with a larger chunk.
 *
 * ============================== EXPERT WEIGHT RUNS ==============================
 *
 * `moe_gemm_q` takes weights as tables (RAD_OPD_WTAB): a run of consecutively declared handles,
 * `RAD_WTAB(first, n)`. Each projection's experts are two tables by parity, because all entries of
 * a table share one geometry and a rank holding an uneven slice of each expert has two (see
 * Config::ff_lo). So the arrays are declared in separate loops (gate_up codes, gate_up scales,
 * down codes, down scales, each cohort then each class), never grouped per expert, which would give
 * strided runs the operand cannot express. When four ranks split every expert there are four classes
 * by number mod 4 (`moe_gemm_q_mod4`, Config::ff_lo4), declared the same way class by class.
 *
 * A projection's codes run and scale run are two views of one stored weight
 * (RadWeightDecl::source). Each expert holds two logical weights, gate_up and down, and is its own
 * movement unit (`grp_expert_slot`, slots 0 and 1) with RAD_ACCESS_CONDITIONAL, so the placement
 * planner can tier experts and the heat engine can promote hot ones.
 *
 * ============================== RATES: ONE LAYER, TWO WIDTHS ==============================
 *
 * A table's entries are one width a kernel, so a layer whose experts are stored at two of them is
 * two tables and two GEMMs -- a cohort per width (declare() groups them by what a declaration takes
 * from an encoding: format_of's number and the views it implies, so an IQR expert at three bits is
 * not served with one at four, and a layer may differ in width and in which of one family's forms it
 * uses, not in the activations it reads). The routing counts are one array for the layer, so a
 * cohort is served by a window of it, and a window must be contiguous: the layer's labels are
 * ordered cohort by cohort and its router is read in that order (rad_weight_row_order), which is
 * what a rank's hot-first expert split already does; the sort's places are labels, so the sort is
 * unchanged. One GEMM pair a cohort over `brow_slice(expert_offset, base, len + 1, 1)` is how the
 * few experts kept bf16 are served today (`prot`, `op_pgu`), and one activation path serves them
 * all: the intermediates are as wide as the widest class, and each cohort writes its own rows.
 * A rate-permuted layer takes no calibration tap and no rank-level expert order or slice; a router
 * the architecture declares itself must be read in the layer's order, which is said by name at
 * declare until the architecture passes one (ErnieMoe deals its rates first at any world, so its
 * layers always have one).
 */
#ifndef RAD_BLOCK_MOE_Q_H
#define RAD_BLOCK_MOE_Q_H

#include "rad_linear.h"
#include "rad_block_glm_router.h"
#include "rad_device.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace rad {
namespace arch {

/* Most routing slots the sort serves in one workgroup, bounding `router_topk_scatter` (libr4d's
 * `kScatterSmall`). Fixed here so every rank decides identically at declare whether the op
 * exists. */
static const int64_t kMoeSortRows = 1024;

/* The skinny bf16 GEMM's decode band, within which the fused router op reproduces that GEMM's
 * arithmetic; above it the router uses the tiled kernel and the unfused pair. */
static const int64_t kMoeRouterFusedRows = 64;

/* ---- RADIANCE_DEBUG_ROUTING: prints token 0's routing weights once per layer.
 *
 * The core's histogram (core/runtime/ctx.cpp) shows which experts were chosen and dbg_resid shows
 * each arm's magnitude; neither shows the weights, so a top-k that sums to 0.4 instead of 1 would
 * go unnoticed. Synchronises the stream. Off unless set: a layer number, or negative for all.
 * `f32`: the weights are f32 rather than bf16 (the sigmoid router). */
inline void moe_debug_weights(RadCtx* c_, int layer, int64_t top_k, rad_buf ids, rad_buf ew,
                              bool f32 = false) {
    static const char* dbg = std::getenv("RADIANCE_DEBUG_ROUTING");
    if (!dbg || !ids || !ew) return;
    static const int want = (int)std::strtol(dbg, nullptr, 10);
    if ((want >= 0 && layer != want) || !dbg_first(layer, "moe")) return;

    void* pi = rad_buf_ptr(c_, ids);
    void* pw = rad_buf_ptr(c_, ew);
    if (!pi || !pw) return;
    RadStream s = rad_stream(c_);
    std::vector<int32_t>  vi((size_t)top_k);
    std::vector<uint16_t> vw((size_t)top_k);
    std::vector<float> vf((size_t)top_k);
    rad_memcpy_async(vi.data(), pi, top_k * 4, s);
    rad_memcpy_async(f32?(void*)vf.data():(void*)vw.data(), pw, top_k * (f32?4:2), s);
    rad_stream_sync(s);

    std::string line;
    double sum = 0.0;
    for (int64_t r = 0; r < top_k; ++r) {
        const uint32_t u = (uint32_t)vw[(size_t)r] << 16;
        float f;
        std::memcpy(&f, &u, 4);
        if (f32) f = vf[(size_t)r];
        sum += f;
        char b[48];
        std::snprintf(b, sizeof b, "%s%d:%.4f", r ? " " : "", vi[(size_t)r], f);
        line += b;
    }
    std::fprintf(stderr, "D moe layer %d token 0 top_k = %s  (sum %.4f)\n",
                 layer, line.c_str(), sum);
}

/* Most experts a layer protects on one rank (MoeQ::prot): libr4d's sort takes at most eight in
 * its `protect` list. */
constexpr int64_t kMaxProtected = 8;

struct MoeQ {
    struct Config {
        /* Routed experts this rank owns. Equal to `n_expert_all` unless experts are split across
         * ranks, which only a calibration run does (a Hessian spans an expert's whole K); otherwise
         * each rank holds a slice of every expert (see ff_lo). */
        int64_t n_expert     = 0;
        /* The model's expert count: the router's width and what top_k picks from. 0 means
         * n_expert.
         *
         * The router stays replicated under expert parallelism: every rank scores every expert from
         * the same residual stream and picks the same top_k, so ranks agree on routing without a
         * collective. Each sorts only the slots in its own range and the end-of-block all-reduce
         * sums the partials. */
        int64_t n_expert_all = 0;
        /* This rank's first expert id in the model's numbering. moe_scatter subtracts it so the
         * offsets, counts and weight table are local. */
        int64_t expert_base  = 0;
        /* The model's expert behind each of this rank's n_expert, when the router numbers its
         * experts otherwise than the checkpoint does (a plugin that relabels experts and permutes
         * its router to match, rad_weight_row_order): local expert e is router label
         * expert_base + e and checkpoint expert expert_ids[e]. Null: expert_base + e for both. It
         * names the weights only; the scatter, offsets and counts stay in router labels. */
        const int32_t* expert_ids = nullptr;
        /* The whole layer's labels, for an architecture that leaves the router to this block: label
         * j is checkpoint expert expert_order[j], over all n_expert_all (rad_expert_order.h). The
         * block takes this rank's window of it as `expert_ids` and reads its own router in the same
         * order. Null: the checkpoint's numbering. Excludes `expert_ids`, `ext_router` and `calib`,
         * and must outlive declare(). */
        const int32_t* expert_order = nullptr;
        int64_t top_k        = 0;
        int64_t n_ff_exp     = 0;   /* one expert's intermediate width, per rank */
        /* This rank's slice of each routed expert when the width does not halve into whole fp8
         * scale blocks: expert e's intermediate columns [ff_lo[e % 2], ff_hi[e % 2]) in model
         * numbering, by parity. hi 0 is the even split (or none). `n_ff_exp` is then the wider
         * slice, the width of the buffers between the two grouped GEMMs.
         *
         * This family's expert is 640 columns (five 128-blocks), so two ranks split each expert
         * three blocks and two. Alternating by parity balances the ranks on average; the imbalance
         * is a fifth of an expert per unit of even/odd difference, versus whole experts under
         * expert parallelism, which the all-reduce turns into waiting (about 1 ms a step at one
         * sequence).
         *
         * Each rank computes its gate/up rows and its K slice of down for every routed expert; the
         * routing weight scales each partial and the all-reduce sums them. Rounding differs (two
         * partial sums), so this is checked by agreement, not bytes. */
        int64_t ff_lo[2] = { 0, 0 }, ff_hi[2] = { 0, 0 };
        /* Or by number mod 4 when four ranks split each expert: expert e's columns
         * [ff_lo4[e % 4], ff_hi4[e % 4]), served by `moe_gemm_q_mod4`, taking precedence over the
         * parity slices. hi 0 offers none.
         *
         * By parity at four ranks, two ranks would carry three blocks of every even/odd pair and
         * two would carry two. With four classes each rank takes two blocks of one class and one of
         * each other: five per four experts. Any expert count works; with 510 quantised experts
         * (two kept bf16) the first two classes hold one more (the first tables of a table op take
         * the remainder). `n_ff_exp` is the widest slice; "e" is the expert's place in the sort. */
        /* Five blocks rotate over six ranks by sorted regular expert and layer.
         * Protected BF16 experts retain their independently sliced trailing arm. */
        bool cyclic6 = false;
        int64_t ff_lo4[4] = { 0, 0, 0, 0 }, ff_hi4[4] = { 0, 0, 0, 0 };
        int64_t n_ff_shared  = 0;   /* the shared expert's, per rank; 0 = no shared expert */
        /* The shared arm's slice on this rank when its width does not halve into whole fp8 scale
         * blocks: columns [shared_lo, shared_hi) in model numbering, `n_ff_shared` its width. hi 0
         * is the even split (or none at world 1); an empty slice declares no arm on this rank.
         *
         * The 640-column shared expert is split three blocks and two rather than run on one rank,
         * which would leave the other waiting at the all-reduce (about 20 us a layer at one
         * sequence). Each rank computes its gate/up columns and K slice of down, scales the partial
         * by the replicated per-token gate, and the all-reduce sums them:
         * `sgate * (down_0 + down_1)`. Checked by agreement, not bytes.
         *
         * The arm runs behind the routed stages on the same queue (see pass()), filling compute
         * units a routed GEMM's tail leaves idle. */
        int64_t shared_lo = 0, shared_hi = 0;
        int     norm_topk    = 1;   /* renormalise the kept routing weights to sum to one */
        /* GLM routing (GlmRouter): sigmoid scores with a correction bias, top-k, `route_scale` on
         * the kept weights, which are then f32 in `ew`. */
        int     sigmoid_router = 0;
        /* With `sigmoid_router`: the score function by name instead of the sigmoid
         * (GlmRouter::Config::score, router_scored_topk); null keeps the sigmoid. */
        const char* router_score = nullptr;
        /* With `sigmoid_router`: the selection, the scatter and an ungated shared arm's gate fill in
         * one launch (`router_sigmoid_topk_scatter`) wherever the pass fits the sort's one
         * workgroup; the separate ops otherwise. Byte-identical either way. */
        int     router_fuse = 0;
        /* Block-fp8 experts whose scale plane is f32 (format 9, dtype fp8a8f32). */
        int     expert_f32_scale = 0;
        double  route_scale = 1.0;
        /* With `sigmoid_router`: group-limited selection over `n_group` groups, `topk_group` kept
         * (router_sigmoid_group_topk; Ling-3.0). 1 is GLM's single group. The fused selection and
         * sort is single-group, so a grouped router runs the separate pair. */
        int64_t n_group = 1, topk_group = 1;
        /* Clamp of the SwiGLU product (swiglu_clamped); 0 is none. */
        double  swiglu_limit = 0.0;
        /* GPT-OSS SwiGLU gain (swiglu_oss: (up + 1) * gate * sigmoid(alpha * gate)); 0 is none. */
        double  swiglu_alpha = 0.0;
        /* The shared arm's clamp where it differs from the routed one (Ling-3.0 clamps its shared
         * expert at 5 or 7 and its routed ones at 4, in different layers); negative: the routed
         * arm's. */
        double  shared_swiglu_limit = -1.0;
        /* Clip after the SiLU (`swiglu_step`) rather than before it (`swiglu_clamped`), for both
         * arms. */
        int     swiglu_step = 0;
        /* With `swiglu_limit`: the clamped product and its quantiser as one launch
         * (GateQuant::fuse_clamped), for the routed and the shared arm. */
        int     swiglu_quant = 0;
        /* A shared arm without its sigmoid gate: the gate plane is filled with 1. */
        int     shared_ungated = 0;
        /* The caller may fill the ungated arm's ones plane once for the whole step, rather than
         * each layer/pass filling the same plane again. */
        int     shared_one_external = 0;
        /* Add the already-rounded routed and shared BF16 outputs in FP32, then round to BF16.
         * At TP1 the ungated gather preserves both roundings; TP>1 reduces each arm separately
         * before combining, so its gather cannot fold the shared output. */
        int     shared_fp32_combine = 0;
        /* Experts without a gate (Nemotron-H): one projection up (`up_proj`), relu(x)^2, and down,
         * so the first GEMM is n_ff_exp wide rather than 2 * n_ff_exp and the quantiser between
         * the GEMMs squares rather than gates (GateQuant's "relu2"). The routed arm only: such a
         * family's shared expert is the caller's. */
        int     ungated = 0;
        /* With `ungated`: Mistral's tanh-clamped relu^2 instead of the plain one,
         * max(c tanh(x / c), 0)^2 at c = relu2_limit (NemoChonk's squared_relu_tanh_clamp_scale,
         * 16; GateQuant's "relu2" with a limit, op `relu2_clamped`). 0 is unclamped. */
        double  relu2_limit = 0.0;
        /* With `relu2_limit`: round the clamp to bf16 before squaring, as the routed experts'
         * reference does (per the reference MoE); 0 squares in f32 and rounds once. */
        int     relu2_round = 1;
        /* The situ product's caps (GateQuant's situ_beta/situ_linear_beta) when the model's
         * differ from the defaults: 0 leaves the defaults in place. */
        double  situ_gate_cap = 0.0, situ_up_cap = 0.0;
        /* The shared arm's capped SiTU, independent of `situ`: its down is a plain linear that
         * reads the bf16 plane (`silu_only`) or quantises it for itself even when the routed
         * experts are quantised -- the routed arm's fused epilogue has no quantised situ form
         * and serves with the caps dropped. */
        int     shared_situ = 0;
        /* The router's input width when it is not the experts' (Nemotron-H's latent experts: the
         * router scores the full hidden state, the experts read a narrower projection of it, and
         * this block's Geom is the experts'). 0 means n_embd. With it the router reads
         * Wire::route. The sigmoid router only. */
        int64_t router_k = 0;
        /* The caller reduces the block's delta across ranks, because it applies more linear work
         * to it first (Nemotron-H's latent up-projection); no all-reduce is declared. */
        int     no_reduce = 0;
        /* Optional placement-group layer for dense router weights when the router is declared
         * ahead of the mixer (NemoChonk headstart) so LayerStager sees non-interleaving spans;
         * negative uses the block's own layer `l`. */
        int     route_layer = -1;
        /* 4-bit experts (`i4*bf16[1x128]`) rather than E4M3 (`fp8_e4m3*bf16[128x128]`); for
         * Qwen3.8-Flash-Next this decides whether the model fits two cards (see the `moe_gemm_w4a8`
         * registry row). It is the stored encoding: probe() reads it from the first expert's
         * encoding (container, checkpoint or rad-convert recipe) and declare() refuses an expert
         * whose encoding differs.
         *
         * A packed 4-bit row is K/2 bytes, so a width shard must fall on a scale group; declare()
         * checks this per rank. */
        int     expert_w4    = 0;
        /* OCP E2M1 codes with E8M0 scales per 32 of K; kept canonical for host-tier reads. */
        int     expert_mx    = 0;
        /* Rotated: a 128-wide Walsh-Hadamard along K baked into the stored expert weight and the
         * activation meeting it (the encoding's `fwht128` transform, dtype `w4a8h`; only with
         * `expert_w4`).
         *
         * Runtime cost: the rotation rides in the quantiser's registers. The down projection's
         * input comes from this block's own gated quantiser, which simply becomes the rotated one.
         * The gate_up input is the normed activation, which the shared expert also reads and which
         * must stay unrotated, so it costs a second (q, scale) pair and one `had_quant_act_fp8`
         * launch per layer.
         *
         * Alone, rotation is worse for round-to-nearest (2x for RTN int4 on the 27B; group-128
         * absmax already handles range). It is the basis GPTQ's error feedback quantises in. */
        int     expert_rot   = 0;
        /* Codebook: the rotated codes index a sixteen-entry `table` plane (libquant's
         * `table=w4nl`, non-uniform levels) instead of -8..7 (dtype `w4nla8h`). Only with
         * `expert_rot`. The codes view selects the table beside the codes so the kernel's relayout
         * can check it. */
        int     expert_nl    = 0;
        /* Scales per 64 of K: one E4M3 byte under a fixed 2^-13 (dtype `w4nl64a8h`, libr4d's
         * kW4G64Scale), the same bytes as one bf16 per 128. Only with `expert_nl`. The scale views
         * select the fixed second level, which the relayout checks against the kernel's constant.
         * The value is scale groups per 128 of K: 2 for 64, 4 for 32 (`w4nl32a8h`). */
        int     expert_g64   = 0;
        /* 5-bit codes: libquant's 32-level `table=w5nl` at w4nl64a8h's scales (dtype
         * `w5nl64a8h`), sign in the high bit. Only with `expert_g64` 2. This is the probed
         * layer's; the 64-group codebook forms may differ by layer and projection, and declare()
         * resolves each layer's (MoeQ::fmt). */
        int     expert_w5    = 0;
        int     expert_w6    = 0; /* six-bit codebook, E4M3 scale per 64 */
        /* Int8 experts (`i8*bf16[1x128]/fwht128`): codes -127..127 with a bf16 scale per (row, 128
         * of K), each 128 of K rotated as `expert_rot` describes, read against int8 activations
         * (dtype `i8a8h`). The eight-bit expert of an int8 model, where block fp8 is that of an
         * E4M3 one. Set with `expert_rot`. */
        int     expert_i8    = 0;
        /* Experts as IQR weights: the rotated computed trellis (libquant's tcq_code=mad) under one
         * f32 scale a row, two to six bits a code, each expert decoded where the grouped GEMM
         * reads it against the rotated int8 activations (dtype `i8a8h`, libr4d's moe_gemm_iqr).
         * Set with `expert_rot`. */
        int     expert_iqr   = 0;
        /* Plain bf16 experts (no quantising recipe). Both GEMMs are `moe_gemm` over one table of
         * whole experts with `silu_mul` between, and the shared arm follows the trunk
         * (Geom::w_bf16). Not sliced by parity: each expert is served whole on its rank, which
         * also keeps it one container run for the file tier. */
        int     expert_bf16  = 0;
        /* llama.cpp's blocks (a GGUF's experts, imported as their type's planes; rad_ggml.h): whole
         * experts like bf16, read by `moe_gemm_ggml` against the bf16 activation. The type is each
         * layer's and projection's own (declare reads it), since a release mixes them. */
        int     expert_ggml  = 0;
        /* The layer and global expert whose gate_up probe() read the format from (and so mapped);
         * declare() maps the rest. Layer -1: none. */
        int64_t probed_layer = -1;
        int64_t probed_expert = 0;
        /* Experts from `probed_expert` on that probe() mapped: it skips experts a quantised layer
         * keeps bf16 (see `prot`) to reach the first in the layer's format. */
        int64_t probed_count = 1;
        /* The GPTQ calibration tap (rad_arch.h). On, the block declares an f32 [K, K] PERSIST
         * accumulator and a `gram_accum` for each expert projection, runs until
         * RADIANCE_CALIB_TOKENS tokens, writes them to RADIANCE_CALIB_DIR and switches off.
         *
         * A separate run, not a serving mode: the accumulators are 1.34 GB over 48 layers at this
         * model's widths and the dump synchronises the stream. rad-convert reads the files.
         *
         * It taps the quantiser's output, the operand the expert GEMM contracts; under
         * `expert_rot` that is rotated, the same basis the packer quantises in. */
        int     calib        = 0;
        /* Where the tap writes and after how many tokens: the plugin's --calib-dir and the
         * --calib-corpus token count (RadBuildCtx::calib_dir, calib_tokens). Empty and 0 fall
         * back to RADIANCE_CALIB_DIR and RADIANCE_CALIB_TOKENS (calib_dir(), calib_target()). */
        std::string calib_out;
        long long   calib_rows_target = 0;
        const char* calib_out_dir() const {
            return calib_out.empty() ? calib_dir() : calib_out.c_str();
        }
        long long   calib_rows_goal() const {
            return calib_rows_target > 0 ? calib_rows_target : calib_target();
        }
        int64_t rows         = 0;   /* tokens per pass; 0 means the whole step */
        /* The caller routes (ERNIE-5.5's split-feature router, rad_block_ernie_moe.h): it writes
         * Wire::ids (i32) and Wire::ew (f32) for the whole step before step(), and this block
         * declares no router, no selection and none of their fused forms; the scatter starts the
         * routed arm. Not with `sigmoid_router`. */
        int     ext_router   = 0;
        /* SiTU experts (ERNIE-5.5's SituAndMul, beta 4 and linear_beta 25): situ_mul then
         * quant_act_fp8 between the GEMMs (GateQuant's "situ"), for the routed arm and a shared
         * one. Unclamped and gated. */
        int     situ         = 0;
        /* Serve OCP MXFP4 experts as stored rather than refusing them by name (ERNIE-5.5's W4A8
         * QAT routed experts). Set by the plugin before probe(). */
        int     allow_mxfp4  = 0;
        // A BF16 residual stream can feed quantised experts without an upstream quantiser.
        int     quantize_expert_input = 0;
        /* Optional external calibration tap run after down and before gather. */
        struct CalibExpHook {
            void (*fn)(RadCtx*, void*, int, int64_t, int64_t, const MoeQ&) = nullptr;
            void* arg = nullptr;
        };
        CalibExpHook calib_exp_hook{};
    };

    /* Only the four planes with one row per (token, slot) are a pass tall; everything else has one
     * row per token, is sized at max_tok and sliced by the pass offset. This is required, not an
     * optimisation: LinearQ and GateQuant slice input and output with the same `r0`, so a
     * pass-tall shared-expert output would be overrun on the second pass. */
    struct Wire {
        rad_buf x       = 0;   /* [max_tok, n_embd]  the residual stream */
        ActQ  h{};           /* [max_tok, n_embd]  normed input, then the block's delta */
        /* The router's input when Config::router_k is set; `h` otherwise. */
        rad_buf route   = 0;   /* [max_tok, router_k]  bf16 */
        /* Rotated codes of the same input (only `q` and `s`; `x` is `h`'s). Declared only with
         * `expert_rot`: the routed gate_up reads them, the shared expert reads `h`'s. */
        ActQ  hr{};          /* [max_tok, n_embd]  q + scale only */
        /* the routing, one row per token */
        rad_buf logits  = 0;   /* [max_tok, n_expert_all] bf16, the model's expert count */
        rad_buf ids     = 0;   /* [max_tok, top_k]      i32 */
        rad_buf ew      = 0;   /* [max_tok, top_k]      F32 for sigmoid_router, BF16 otherwise */
        rad_buf eoff    = 0;   /* [n_expert + 1]        i32 */
        rad_buf ecnt    = 0;   /* [n_expert]            i32 */
        /* Above 0, `ecnt` is the model's routing table (rad_route_table), [layers, ecnt_pitch],
         * and this block's counts are its row `layer`: the report then costs no copy and every
         * layer keeps its own counts. 0: `ecnt` is one row, which the layers sharing the wire
         * overwrite in turn. */
        int64_t ecnt_pitch = 0;
        /* the expert planes, one row per (token, slot), a pass tall */
        rad_buf sorted  = 0;   /* [rows * top_k]               i32, pass-relative slot indices */
        /* Each slot's row in `sorted`, -1 when dropped; with it the sort writes the gather's slot
         * table (moe_scatter_inv, moe_gather_inv). Optional. */
        rad_buf inv     = 0;   /* [rows * top_k]               i32 */
        rad_buf egu     = 0;   /* [rows * top_k, 2 * n_ff_exp] bf16 */
        ActQ  eff{};         /* [rows * top_k, n_ff_exp] */
        rad_buf edn     = 0;   /* [rows * top_k, n_embd]       bf16, in sorted order */
        /* back in token order, and the shared expert, one row per token */
        rad_buf moe     = 0;   /* [max_tok, n_embd]           bf16; separate routed output if needed */
        rad_buf sgu     = 0;   /* [max_tok, 2 * n_ff_shared]  bf16 */
        ActQ  sff{};         /* [max_tok, n_ff_shared] */
        rad_buf sout    = 0;   /* [max_tok, n_embd]           bf16 */
        rad_buf sgate   = 0;   /* [max_tok, 1]                bf16 */
    };

    /* Checkpoint names. `experts` is a prefix ("....mlp.experts") from which per-expert names are
     * built; `shared` likewise for the dense expert, null when the family has none (then
     * `shared_gate` must be null too).
     *
     * The config travels here, not as a declare() argument, so declare() has the same signature
     * as MlpQ's and MtpBlockQ can be a template over both. */
    struct Src {
        Config      cfg{};
        const char* norm        = nullptr;
        const char* router      = nullptr;   /* mlp.gate.weight, [n_expert, n_embd] bf16 */
        const char* router_linear_bias = nullptr; /* optional linear bias added to router GEMM */
        const char* router_bias = nullptr;   /* GLM noaux_tc correction bias */
        /* DeepSeek-V4.1's image-span correction (layers.*.ffn.gate.bias_vl): selects experts on
         * rows whose RadBatch::vl_mask is 1 instead of `router_bias`. Null: the text bias only. */
        const char* router_bias_vl = nullptr;
        const char* experts     = nullptr;   /* prefix; ".<e>.{gate,up,down}_proj.weight" */
        /* The per-expert tensors' names under `experts` (".<e>.<name>.weight"): Hugging Face's
         * spelling unless a family ships its own (DeepSeek's release: w1, w3, w2). */
        const char* expert_gate = "gate_proj";
        const char* expert_up   = "up_proj";
        const char* expert_down = "down_proj";
        /* Ungated experts stored one by one whose intermediate width is not whole 128-column scale
         * blocks (Nemotron-3-Nano and Cascade-3: 1856): the width they are served at, each
         * `up_proj` zero-padded in rows and each `down_proj` in columns up to it (RAD_MAP_PAD).
         * Exact, since relu(0)^2 = 0 and zero columns of down add nothing; Config::n_ff_exp is
         * then this width. 0: as stored. */
        int64_t     expert_pad  = 0;
        const char* shared      = nullptr;   /* prefix; ".{gate,up,down}_proj.weight" */
        /* Stacked checkpoints (recent releases) store all experts in two tensors:
         * `mlp.experts.gate_up_proj` [n_expert, 2*n_ff, n_embd] and `mlp.experts.down_proj`
         * [n_expert, n_embd, n_ff]. Set these instead of `experts`; each expert maps to a dim-0
         * slice (rad_arch.h: map_slice; core/format/checkpoint.cpp takes it as a view, with a
         * block-fp8 checkpoint's stacked `_scale_inv` at the same index). The stacked gate_up is
         * already fused gate rows first, as this block wants. */
        const char* experts_gate_up = nullptr;
        const char* experts_down    = nullptr;
        /* Optional per-expert biases `[n_expert_all, 2*n_ff]` and `[n_expert_all, n_embd]`. */
        const char* experts_gate_up_bias = nullptr;
        const char* experts_down_bias    = nullptr;
        /* Some GGUF writers retain gate and up as separate stacked tensors. These three fields
         * describe that layout; each expert's gate/up slices are fused at conversion. */
        const char* experts_gate = nullptr;
        const char* experts_up   = nullptr;
        const char* shared_mlp_gate = nullptr;
        const char* shared_mlp_up   = nullptr;
        const char* shared_mlp_down = nullptr;
        const char* shared_gate = nullptr;   /* mlp.shared_expert_gate.weight, [1, n_embd] */
    };

    Geom   g{};
    Config c{};
    Wire   w{};
    /* RadBatch::vl_mask for the pass step() is issuing (mutable: a step assigns it before pass(),
     * the unmasked select runs when it is null). */
    mutable const int32_t* vl_mask_ = nullptr;
    int    layer = 0;

    /* Local expert e's number in the checkpoint (Config::expert_ids). */
    long long gid(int64_t e) const {
        return c.expert_ids ? (long long)c.expert_ids[e] : (long long)(c.expert_base + e);
    }

    rad_weight w_norm = 0, w_router = 0, w_router_bias = 0, w_sgate = 0;
    rad_weight w_gu_bias = 0, w_dn_bias = 0;
    rad_op     op_gu_bias = 0, op_dn_bias = 0;
    GlmRouter glm_router{};
    /* The input was normed and quantised by the caller; this block declares no norm. */
    bool       ext_in = false;
    /* The weight runs. Only the first handle and the count reach an issue (RAD_WTAB); the rest are
     * kept so a declaration failure can name its expert. */
    std::vector<rad_weight> w_gu, w_gus, w_dn, w_dns;

    NormQuant nq_h{};
    GateQuant gq_exp{}, gq_sh{};
    /* The shared arm's gate_up and its quantiser as one launch (decl_gated_fold_iqr), and the rows
     * it serves; 0 where the pair runs. */
    rad_op     op_sh_gated = 0;
    int64_t    sh_gated_rows = 0;
    /* Whether the routed gate_up is a trellis weight (moe_gemm_iqr), and the routed rows from
     * which the shared arm's first stage then runs beside the router instead (pass()). */
    bool       gu_trellis = false;
    static constexpr int64_t kSharedFirstRows = 100;
    /* The steps, by their rows [lo, hi], whose shared down projection is issued in front of the
     * routed down GEMM instead of behind it (pass()); hi 0, the default, keeps it behind on
     * every step. */
    int64_t    sh_down_first_lo = 0, sh_down_first_hi = 0;
    LinearQ    sh_gate_up{}, sh_down{};
    rad_op op_router = 0, op_topk = 0, op_scatter = 0;
    /* `op_scatter` is moe_scatter_inv and `op_gather` moe_gather_inv: the sort writes `w.inv` and
     * the gather reads it (Wire::inv). */
    bool   scatter_inv = false, gather_inv = false;
    /* `router_topk_scatter`, if it resolves: topk and scatter in one launch. The pair is declared
     * either way, since the fused form is bounded by the sort's single workgroup and a prefill
     * chunk exceeds it. */
    rad_op  op_topk_scatter = 0;
    int64_t topk_scatter_rows = 0;
    /* `router_gemm_topk_scatter`, if it resolves: the router GEMM fused in front, up to
     * `router_fused_rows` tokens, plus the shared expert's gate (`op_sgate`) when
     * `router_fused_gate`. Otherwise, or for larger passes, the separate ops run. */
    rad_op  op_router_fused = 0;
    int64_t router_fused_rows = 0;
    bool    router_fused_gate = false;
    /* `router_sigmoid[_group]_topk_scatter` (Config::router_fuse), up to `sigmoid_scatter_rows`
     * tokens, writing the shared gate's fill too when `sigmoid_scatter_gate`. */
    rad_op  op_sigmoid_scatter = 0;
    int64_t sigmoid_scatter_rows = 0;
    bool    sigmoid_scatter_gate = false;
    /* `router_sigmoid_gemm_topk_scatter` (Config::router_fuse with a BF16 router weight and no
     * shared gate fill), up to `sigmoid_gemm_scatter_rows` tokens (at most 64): fuses the BF16
     * router GEMM, sigmoid top-k and stable counting sort into one launch. */
    rad_op  op_sigmoid_gemm_scatter = 0;
    int64_t sigmoid_gemm_scatter_rows = 0;
    /* The rotated re-quantisation of the block input, declared only when `expert_rot` is set and
     * the caller does not already write `w.hr`. */
    rad_op op_hq = 0;
    /* The caller's read writes the rotated pair (HyperConn::Config::rotate), so this block declares
     * no quantiser for it. Set before declare. */
    bool   hr_in = false;
    rad_op op_gu = 0, op_gu_gated = 0, op_gu_relu2_fp8 = 0, op_dn = 0, op_gather = 0;
    /* The routed arm's activations are int8: rotated codes with an f32 scale per (row, group),
     * which the grouped GEMMs meet with the iu8 WMMA (the `a8i8` and `i8a8h` dtypes). The
     * architecture asks for it by feeding `Wire::eff` int8 (ActQ::q8_fed with q8_rot); int8
     * experts take nothing else, and the rotated four-bit forms take either. Resolved by
     * declare(). */
    bool    a8 = false;
    /* The codes gate_up reads and the K one of their scales covers: `h`'s own pair where the
     * trunk feeds rotated int8 (at its group, 128 or IQ8R's 256), else `hr`'s. */
    rad_buf gin_q = 0, gin_s = 0;
    int64_t gin_g = RAD_SCALE_GROUP;
    /* Protected experts: local experts a quantised layer keeps bf16, the few whose output dwarfs
     * the rest (docs/MOE-W4.md). The scatter sorts them last (`protect`, `prot_list`), the
     * quantised GEMMs serve the other `n_reg`, and a bf16 grouped GEMM pair serves these over the
     * trailing offsets: gate_up into `b_pgu`, the gate into `pff`, down into the `edn` rows the
     * quantised down left zero. */
    std::vector<int64_t>    prot;
    const char*             prot_list = nullptr;
    /* Next-layer expert prefetch (rad_expert_prefetch). `xp_next` is the next routed layer, which
     * this one predicts for from its router input; the architecture links them after declare.
     * `xp` describes this layer to its predecessor: its router and, per model expert, the four
     * handles its table entries hold and its place in the routing counts. Quantised experts only;
     * a layer without a description gets no prediction. */
    const MoeQ*           xp_next = nullptr;
    RadPrefetchNext         xp{};
    std::vector<rad_weight> xp_parts;
    std::vector<int32_t>    xp_count_at;
    int64_t                 n_reg = 0;
    /* How many weight-table classes the quantised GEMMs take: 2 by parity (`moe_gemm_q`), or 4 by
     * number mod 4 (`moe_gemm_q_mod4`, Config::ff_lo4). */
    int                     ncls = 2;
    /* The family's exemplar per projection (format_of's numbers), resolved by declare(): the
     * probed layer's, except that among the forms reading one input (declare()'s `family`: the
     * codebook forms at E4M3 scales, or under an int8 routed arm every form with an int8 row) each
     * projection of each layer takes its own experts'. What each cohort is served as is in
     * `cohorts[]`; this is what decides which forms a layer may hold at all. */
    int                     fmt[2] = { 0, 0 };
    /* The exemplar's encoding, per projection: llama.cpp's blocks take their codes' dtype from it,
     * and a trellis's code width is the views' dtype (for a cohort, its own `s[i].enc`). */
    RadEncoding             fenc[2]{};
    std::vector<rad_weight> w_pgu, w_pdn;
    rad_buf                 b_pgu = 0;
    ActQ                  pff{};
    GateQuant            gq_prot{};
    rad_op                  op_pgu = 0, op_pdn = 0;
    /* The gather folds in the shared arm when there is one, reading `sout` and `sgate` and writing
     * the block's delta straight into `h.x`; `w.moe` is then unused. */
    bool   gfold = false;
    /* The following write performs the gather up to this many tokens, per wire (HyperConn's
     * gather_rows / gather_rows6, set by the architecture after that write is declared; 0 where
     * not). Where gather_taken() agrees, the block leaves its routed rows unsummed. */
    int64_t gather_out_rows = 0;
    int64_t gather_out_rows6 = 0;
    /* The calibration tap's accumulators and ops; zero unless `Config::calib`. `calib_rows` and
     * `calib_done` are mutable because `pass` is const. The count is per block, so every block
     * reaches its target on the same pass. */
    rad_buf b_gram_gu = 0, b_gram_dn = 0;
    rad_op  op_gram_gu = 0, op_gram_dn = 0;
    /* The domain the tap sums in, recorded in its files (calib_write): the rotation width when the
     * GEMMs read rotated codes, else 0. */
    uint32_t gram_domain = 0;
    /* Files are named after the weight they will pack, minus the expert index. That is the whole
     * protocol with the GPTQ quantiser: the recipe gives the directory (`calib=`), rad-convert the
     * weight's logical name, and libquant strips `.<e>.weight` to find the file. */
    const char* gram_gu_stem = nullptr;
    const char* gram_dn_stem = nullptr;
    mutable long long calib_rows = 0;
    mutable bool      calib_done = false;
    /* Per-expert down-projection Hessians (rad_arch.h: CalibExperts), beside the pooled one: a
     * layer-sized scratch of `ne` [n_ff_exp, n_ff_exp] squares, a `gram_accum` into each over that
     * expert's rows, summed on the host. */
    rad_buf b_gram_dne = 0;
    rad_op  op_gram_dne = 0;
    mutable CalibExperts calib_dne;
    mutable bool         calib_dne_failed = false;
    void calib_experts_pass(RadCtx* c_, const std::vector<int32_t>& off) const;
    /* The pass's expert offsets, read once for every consumer (the per-expert Gram, the row samples);
     * false, with a message, when they do not read or do not describe `slots` sorted rows. */
    bool calib_read_offsets(RadCtx* c_, int64_t slots, std::vector<int32_t>* off) const;
    /* Set when the offsets failed: the row samples stop (their files would be of rows the Grams never saw). */
    mutable bool calib_rows_failed = false;
    /* RADIANCE_CALIB_ROWS (rad_calib_rows.h): row samples of the same inputs. The pooled gate_up input
     * (a pass's token rows) and the pooled down input (its sorted rows), and per routed expert both
     * inputs it reads: its down input (the rows its Gram sums) and its gate_up input (the tokens
     * routed to it), `calib_rows_expert_cap()` rows each. A shared expert reads the pooled gate_up
     * input's tokens; it has no Gram of its own and so no sample. Files: `rows.r<rank>.<stem>.bin`,
     * per expert `rows.r<rank>.<stem>.<expert>.bin`, the Gram files' names. */
    mutable CalibRows rows_gu, rows_dn;
    mutable std::vector<CalibRows> rows_e_gu, rows_e_dn;
    void calib_rows_pass(RadCtx* c_, int64_t r0, int64_t rows, int64_t live) const;
    void calib_rows_experts(RadCtx* c_, const std::vector<int32_t>& off, int64_t r0) const;
    bool calib_rows_write(const char* dir, int rank) const;
    rad_op op_sgate = 0;
    rad_op op_combine = 0; /* BF16 inputs, FP32 addition, one BF16 rounding */
    rad_op op_moe_ar = 0, op_shared_ar = 0;
    rad_op op_ar = 0, op_add = 0;
    bool   ar_out = false;
    /* Which wires the consumer of this block's all-reduce takes. Set before declare; see
     * AttnGatedQ::ar_out_take. */
    int    ar_out_take = kArOutNorm;
    /* When positive with `ar_out`, this row cap completely governs whether the consumer takes
     * this block's all-reduce (T <= ar_out_rows), overriding ar_taken() (deepseek41's fused
     * post-collapse norm at TP3/TP4); 0: defer to ar_taken(). */
    int64_t ar_out_rows = 0;
    /* Reads the stored expert format from layer `l`'s first expert's gate_up encoding into `cfg`
     * (expert_w4, expert_rot, ...). That name map is declared here and skipped by declare(). Called
     * before any layer is declared, because the architecture sizes the rotated activation and
     * tells the preceding connection to write it. An unknown encoding (no model behind the
     * builder) means block fp8. */
    static int probe(RadBuilder* b, Names& nm, int l, const Src& src, Config* cfg);
    /* The format `e` names: 0 block fp8, 1 four-bit, 2 four-bit rotated, 3 plain bf16, 4 the
     * rotated w4nl codebook, 5 and 6 that codebook at E4M3 scales per 64 and 32 of K, 7 its
     * five-bit form per 64, 8 OCP MXFP4, 9 block fp8 at f32 scales, 10 rotated int8, 11 the rotated
     * computed trellis under one f32 scale a row (an IQR weight an expert), 12 the codebook's
     * six-bit form per 64, 13 llama.cpp's blocks of any GGUF type moe_gemm_ggml reads; RAD_E_DTYPE
     * otherwise. */
    static int format_of(const RadEncoding& e);
    struct MoeFmtSpec {
        const char* served;
        const char* served8;
        uint32_t    cdt;
        const char* cplanes;
        uint32_t    sdt;
        int64_t     sgk;
        const char* splanes;
        uint8_t     w4, rot, i8, iqr, nl, g64, w5, w6, bf16, ggml, mx, f32_scale;
        uint8_t     fam_fp8, fam_i8;
        const char* label() const { return served ? served : served8; }
    };
    static constexpr MoeFmtSpec kMoeFmts[14] = {
        { "fp8a8",     nullptr,       RAD_F8E4M3, "codes",                     RAD_BF16,   RAD_SCALE_GROUP, "scale",         0,0,0,0,0,0,0,0,0,0,0,0, 0,0 },
        { "w4a8",      nullptr,       RAD_I4,     "codes",                     RAD_BF16,   RAD_SCALE_GROUP, "scale",         1,0,0,0,0,0,0,0,0,0,0,0, 0,0 },
        { "w4a8h",     "w4a8i8h",     RAD_I4,     "codes",                     RAD_BF16,   RAD_SCALE_GROUP, "scale",         1,1,0,0,0,0,0,0,0,0,0,0, 0,1 },
        { "bf16",      nullptr,       RAD_BF16,   "codes",                     RAD_BF16,   RAD_SCALE_GROUP, "scale",         0,0,0,0,0,0,0,0,1,0,0,0, 0,0 },
        { "w4nla8h",   nullptr,       RAD_U4,     "codes,table",               RAD_BF16,   RAD_SCALE_GROUP, "scale",         1,1,0,0,1,0,0,0,0,0,0,0, 0,0 },
        { "w4nl64a8h", "w4nl64a8i8h", RAD_U4,     "codes,table",               RAD_F8E4M3, 1,               "scale,scale.1", 1,1,0,0,1,2,0,0,0,0,0,0, 1,1 },
        { "w4nl32a8h", "w4nl32a8i8h", RAD_U4,     "codes,table",               RAD_F8E4M3, 1,               "scale,scale.1", 1,1,0,0,1,4,0,0,0,0,0,0, 1,1 },
        { "w5nl64a8h", nullptr,       RAD_U5,     "codes,table",               RAD_F8E4M3, 1,               "scale,scale.1", 1,1,0,0,1,2,1,0,0,0,0,0, 1,0 },
        { "mxfp4a8",   nullptr,       RAD_FP4E2M1,"codes",                     RAD_E8M0,   RAD_MX_GROUP,    "scale",         0,0,0,0,0,0,0,0,0,0,1,0, 0,0 },
        { "fp8a8f32",  nullptr,       RAD_F8E4M3, "codes",                     RAD_F32,    RAD_SCALE_GROUP, "scale",         0,0,0,0,0,0,0,0,0,0,0,1, 0,0 },
        { nullptr,     "i8a8h",       RAD_I8,     "codes",                     RAD_BF16,   RAD_SCALE_GROUP, "scale",         0,1,1,0,0,0,0,0,0,0,0,0, 0,1 },
        { nullptr,     "i8a8h",       0,          "codes,trellis,trellis.mad", RAD_F32,    1,               "scale,scale.col",0,1,0,1,0,0,0,0,0,0,0,0, 0,1 },
        { "w6nl64a8h", nullptr,       RAD_U6,     "codes,table",               RAD_F8E4M3, 1,               "scale,scale.1", 1,1,0,0,1,2,0,1,0,0,0,0, 1,0 },
        { "ggml",      nullptr,       RAD_F8E4M3, "codes",                     RAD_BF16,   RAD_SCALE_GROUP, "scale",         0,0,0,0,0,0,0,0,0,1,0,0, 0,0 },
    };
    static int fmt_from_config(const Config& cfg) {
        for (int i = 13; i >= 0; --i) {
            const MoeFmtSpec& s = kMoeFmts[i];
            if (cfg.expert_w4 == s.w4 && cfg.expert_rot == s.rot && cfg.expert_i8 == s.i8 &&
                cfg.expert_iqr == s.iqr && cfg.expert_nl == s.nl && cfg.expert_g64 == s.g64 &&
                cfg.expert_w5 == s.w5 && cfg.expert_w6 == s.w6 && cfg.expert_bf16 == s.bf16 &&
                cfg.expert_ggml == s.ggml && cfg.expert_mx == s.mx &&
                cfg.expert_f32_scale == s.f32_scale)
                return i;
        }
        return 0;
    }
    /* The rates as an architecture that owns its router's order must see them: per model expert,
     * whether a projection is served alike another -- the format and the views its encoding
     * implies, the code width among them. (*group)[e] is the index of that expert's group in
     * order of first appearance over the model's numbering; a layer that serves alike yields one
     * group, so an order built on it is unchanged. Composed with heat, this is what keeps each
     * rate in one run of labels (arch/ernie55's ep_order): the block proves the runs are
     * contiguous at declare, and refuses the order by name if they are not. */
    static int rate_groups(RadBuilder* b, Names& nm, int l, int64_t n_expert_all,
                           std::vector<int>* group);
    /* A format's views: the codes view's dtype and planes (a codebook's table is selected with its
     * codes so the relayout sees it), and the scale view's -- bf16 per (row, 128 of K) or per
     * 128x128 tile for E4M3, or for the 64-group forms E4M3 per (row, 64 of K) selected with the
     * fixed second level; f32 per 128x128 tile (format 9) or E8M0 per (row, 32 of K) for MXFP4.
     * `sgk` is the K one declared scale column covers: a view of two planes is a view of the logical
     * weight, like the codes view (rad_builder.cpp), declared at the weight's extents and sliced in
     * its columns, with the stored [rows, K/64] plane left to the layout hook.
     *
     * A declaration takes nothing from an encoding but these fields and the format number, so they
     * are the whole cohort test of the RATES block above: a trellis's code width is in `cdt`, so
     * a layer of experts at two rates is two cohorts. */
    struct EFmt { uint32_t cdt; const char* cplanes; uint32_t sdt; int64_t sgk;
                  const char* splanes; };
    static EFmt efmt_of(int f, const RadEncoding& fe);
    /* Per projection, what serves one expert: format_of's number, the views that follow from it,
     * and the encoding to name it in a refusal. The cohort test is same_serve over these. */
    struct Serve {
        int         f = 0;
        int64_t     ff = 0;   /* full unsharded expert intermediate width (0 = layer default) */
        EFmt        ef{ 0, nullptr, 0, 0, nullptr };
        RadEncoding enc{};
    };
    /* The formats whose experts may each have a width of their own (Serve::ff): MXFP4, and the
     * trellis, whose width is a whole number of its runs. */
    static bool has_own_width(int f) { return f == 8 || f == 11; }
    static bool same_serve(const Serve& a, const Serve& b) {
        const auto seq = [](const char* x, const char* y) {
            return x == y || (x && y && !std::strcmp(x, y));
        };
        return a.f == b.f && a.ff == b.ff && a.ef.cdt == b.ef.cdt && a.ef.sdt == b.ef.sdt &&
               a.ef.sgk == b.ef.sgk && seq(a.ef.cplanes, b.ef.cplanes) &&
               seq(a.ef.splanes, b.ef.splanes);
    }
    /* Assign an expert to the first cohort whose two projections serve it identically, minting a
     * new exemplar pair when none matches: the cohorts come out in order of first appearance.
     * `ex_*` hold one exemplar Serve a cohort; both callers (declare() over the layer's own
     * encodings, rate_groups() over what the sources answer) differ only in where the Serves
     * come from. */
    static size_t cohort_of(std::vector<Serve>& ex_gu, std::vector<Serve>& ex_dn, const Serve& gu,
                            const Serve& dn) {
        size_t g = 0;
        while (g < ex_gu.size() && !(same_serve(ex_gu[g], gu) && same_serve(ex_dn[g], dn))) ++g;
        if (g == ex_gu.size()) { ex_gu.push_back(gu); ex_dn.push_back(dn); }
        return g;
    }
    /* One rate cohort: the experts of a layer served by one grouped GEMM a projection. `base` and
     * `len` are its window in the routing counts (the labels are ordered so a cohort is one run,
     * declare()), and `op` its gate_up and down. */
    struct Cohort {
        int64_t base = 0, len = 0;
        int64_t w_local = 0;  /* per-rank intermediate width when cohort is narrower than layer max */
        /* A narrower trellis cohort's columns of the expert activation and of its scales (0: all
         * of them): the buffers are as wide as the widest cohort, and moe_gemm_iqr takes the
         * operand's width for its own, with the buffer's as the pitch. The columns past it hold
         * whatever was there, and only this cohort's down GEMM reads these rows. */
        int64_t view = 0, view_s = 0;
        Serve   s[2]{};
        rad_op  op[2] = { 0, 0 };                             /* gate_up, down */
        rad_op  op_gu_relu2_fp8 = 0;
    };
    /* Most cohorts a layer serves (MoeQ::cohorts): one GEMM pair a cohort, and a layer's experts
     * differ by a code width or by which of one family's forms they use, so a handful covers every
     * recipe. Past this the container is not describing rates. */
    static constexpr int64_t kMaxCohorts = 8;
    std::vector<Cohort> cohorts;
    /* The labels this layer's experts take when their rates are not one run: place -> the
     * checkpoint's expert. Empty when the layer keeps the checkpoint's numbering (the usual case),
     * which is also what Config::expert_ids points at when set. */
    std::vector<int32_t> label_ids;
    /* Per projection (gate_up, down), the GGUF type and its block along K of this layer's experts
     * under expert_ggml. */
    const char* ggml_ty[2] = { nullptr, nullptr };
    int64_t     ggml_blk[2] = { 0, 0 };
    /* The CPU tail (rad_cpu_tail_post, core/runtime/cputail.h): this layer's experts are int8
     * rotated at i8a8h for both projections (or IQR-V4 trellis + w4nl64, or MXFP4), two parity
     * classes, none protected; its class widths and the four handles (gate_up codes and scales,
     * down codes and scales) per place. */
    bool        ct_ok = false;
    int         ct_fmt = -1;          /* RAD_CPU_TAIL_FMT_* of the layer, -1 none */
    int64_t     ct_wq[2] = { 0, 0 };
    std::vector<rad_weight> ct_parts;
    /* Both bf16 and GGUF-block experts read the bf16 activation, whole on their rank. */
    bool act_bf16() const { return c.expert_bf16 || c.expert_ggml; }
    bool calib_bf16() const { return act_bf16() || c.expert_mx != 0; }

    int  declare(RadBuilder* b, Names& nm, const Geom& geom, int l,
                 const Wire& wire, const Src& src, bool fold = false, bool add_out = true,
                 int ar_in = kArNone, bool ar_out_ = false);
    void step(RadCtx* c, const RadBatch* batch, bool ext_scatter = false) const;
    /* A checkpoint inside the step (RadBatch::ckpt_cut): its token on the card, for the routed
     * GEMMs' `split` operand, while step() issues a step that is one pass; null otherwise. Each
     * expert's rows before the checkpoint are then a run of their own, as a step ending there
     * gives them (moe_gemm_iqr's packed map), so they take the same paths. */
    mutable const int32_t* split_tok = nullptr;
    /* Opt-in: work the caller issues inside the block, behind the first pass's routed gate_up and
     * the shared arm's gate_up, so a recorded pass can overlap it with those GEMMs
     * (Ctx::haz_mark). It must touch nothing the block reads or writes. Without it (every other
     * caller) the block issues only its own work, in its usual order. */
    struct Beside {
        void (*fn)(RadCtx*, void*) = nullptr;
        void* arg = nullptr;
    };
    void step(RadCtx* c, const RadBatch* batch, const Beside& beside) const;
    /* The block over the first `T` rows of its buffers, for passes that need fewer rows than the
     * batch (the MTP head's history pass reads its output only at drafting rows). */
    void step_rows(RadCtx* c, int64_t T, const Beside* beside = nullptr,
                   bool ext_scatter = false) const;
    /* One pass of at most `c.rows` tokens. `own_ar` false: the caller issues the pass's
     * all-reduce itself (issue_ar), as GdnQ::step describes. */
    void pass(RadCtx* c, int64_t T, int64_t r0, int64_t rows, bool own_ar = true,
              const Beside* beside = nullptr, bool ext_scatter = false) const;
    /* step() in two halves, for a caller that issues other work between them: step_route issues
     * the pass up to and including the CPU tail's post (the input's norm, the next layer's
     * prediction, the router and the scatter, the input's quantiser and the prefetch's table
     * step), step_experts the routed GEMMs, the tail's merge, the gather and the routing report.
     * The two back to back issue what step() does. The work between must touch nothing the block
     * reads or writes, and the caller declares it where the plan keeps the block's buffers apart
     * from it. One pass over the whole step: a step taller than `c.rows` fails. */
    void step_route(RadCtx* c, const RadBatch* batch) const;
    void step_experts(RadCtx* c, const RadBatch* batch) const;
    /* The same two halves over the first `T` rows, for a caller without a batch of its own (as
     * step_rows is to step()). */
    void step_route_rows(RadCtx* c, int64_t T) const;
    void step_experts_rows(RadCtx* c, int64_t T) const;
    /* pass()'s two halves; pass_route returns whether the CPU tail took this pass's experts. Both
     * read the pass's form off its height. */
    struct PassForm {
        bool    rfused = false, sgfused = false, sfused = false, sh_first = false, split_on = false;
        int     first_local = 0;
        int64_t n_local = 0;
    };
    PassForm pass_form(int64_t T, int64_t r0, int64_t rows) const;
    bool pass_route(RadCtx* c, int64_t T, int64_t r0, int64_t rows, bool ext_scatter) const;
    void pass_experts(RadCtx* c, int64_t T, int64_t r0, int64_t rows, bool own_ar,
                      const Beside* beside, bool ct_posted) const;
    /* What step_route's post said, for step_experts. */
    mutable bool split_posted_ = false;
    /* The heat engine's handoff, after a step's last pass (step() says what it reports). */
    void route_report(RadCtx* c) const;
    bool issues_ar(int64_t T, int64_t /*rows*/) const {
        if (ar_out && ar_out_rows > 0) return op_ar && T > ar_out_rows;
        return op_ar && !ar_taken(g, T, ar_out, ar_out_take);
    }
    /* `beside` false: the collective runs on its own (a pass that owns it), so it takes the
     * size-chosen block count and not the overlap cap, which only pays beside other work. */
    void issue_ar(RadCtx* c, int64_t r0, int64_t rows, bool beside = true) const {
        RAD_ISSUE_N(c, beside && op_ar_ov ? op_ar_ov : op_ar, rows * g.n_embd,
                    brow_slice(w.h.x, r0, rows, g.n_embd), RAD_NONE);
    }
    /* Set before declare: the `overlap` issue_ar's collective is declared at, 0 for none. */
    int    ar_overlap = 0;
    rad_op op_ar_ov = 0;
    void shared_up(RadCtx* c, int64_t T, int64_t r0, int64_t rows, bool gate_done = false) const;
};

inline int MoeQ::format_of(const RadEncoding& e) {
    if (linear_is_mxfp4(e)) return 8;
    if (ggml_type_of(e)) return 13;
    if (rad_enc_is(&e, "plain") && e.n_planes == 1 && e.plane[0].dtype == RAD_BF16) return 3;
    /* The computed trellis under one f32 scale a row, rotated (IQR-V4's feed-forward form). */
    if (rad_enc_is(&e, "trellis"))
        return std::strcmp(e.transform, "fwht128") == 0 && linear_w8h_mad(e) &&
               linear_w8h_rowf(e) ? 11 : RAD_E_DTYPE;
    if (!rad_enc_is(&e, "affine")) return RAD_E_DTYPE;
    const RadEncPlane* sc = rad_enc_plane(&e, "scale");
    /* The codebook at E4M3 scales per 64 or 32 of K under one fixed f32 (w4nl64a8h, w4nl32a8h),
     * and its five- and six-bit forms per 64 (w5nl64a8h, w6nl64a8h). */
    if (e.n_planes == 4 && sc && sc->dtype == RAD_F8E4M3) {
        const RadEncPlane* s2 = rad_enc_plane(&e, "scale.1");
        const RadEncPlane* t  = rad_enc_plane(&e, "table");
        if (!(s2 && s2->dtype == RAD_F32 && s2->block[0] == 0 && s2->block[1] == 0 && t &&
              t->kind == RAD_PLANE_TABLE && t->dtype == RAD_F32 && t->extent[0] == 1 &&
              sc->block[0] == 1 && std::strcmp(e.transform, "fwht128") == 0))
            return RAD_E_DTYPE;
        if (t->extent[1] == 16 && e.plane[0].dtype == RAD_U4 &&
            (sc->block[1] == RAD_SCALE_GROUP / 2 || sc->block[1] == RAD_SCALE_GROUP / 4))
            return sc->block[1] == RAD_SCALE_GROUP / 2 ? 5 : 6;
        if (t->extent[1] == 32 && e.plane[0].dtype == RAD_U5 && sc->block[1] == RAD_SCALE_GROUP / 2)
            return 7;
        if (t->extent[1] == 64 && e.plane[0].dtype == RAD_U6 && sc->block[1] == RAD_SCALE_GROUP / 2)
            return 12;
        return RAD_E_DTYPE;
    }
    if (!sc) return RAD_E_DTYPE;
    if (e.n_planes == 2 && e.plane[0].dtype == RAD_F8E4M3 && sc->dtype == RAD_F32 &&
        !e.transform[0] && sc->block[0] == 128 && sc->block[1] == 128)
        return 9;
    if (sc->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (e.n_planes == 3) {
        const RadEncPlane* t = rad_enc_plane(&e, "table");
        if (t && t->kind == RAD_PLANE_TABLE && t->dtype == RAD_F32 && t->extent[0] == 1 &&
            t->extent[1] == 16 && e.plane[0].dtype == RAD_U4 && sc->block[0] == 1 &&
            sc->block[1] == RAD_SCALE_GROUP && std::strcmp(e.transform, "fwht128") == 0)
            return 4;
        return RAD_E_DTYPE;
    }
    if (e.n_planes != 2) return RAD_E_DTYPE;
    if (e.plane[0].dtype == RAD_F8E4M3 && !e.transform[0] && sc->block[0] == RAD_SCALE_GROUP &&
        sc->block[1] == RAD_SCALE_GROUP)
        return 0;
    if (e.plane[0].dtype == RAD_I4 && sc->block[0] == 1 && sc->block[1] == RAD_SCALE_GROUP) {
        if (!e.transform[0]) return 1;
        if (std::strcmp(e.transform, "fwht128") == 0) return 2;
    }
    if (e.plane[0].dtype == RAD_I8 && sc->block[0] == 1 && sc->block[1] == RAD_SCALE_GROUP &&
        std::strcmp(e.transform, "fwht128") == 0)
        return 10;
    return RAD_E_DTYPE;
}

/* See MoeQ::EFmt. A trellis declares its codes at the width they are stored at, which is what makes
 * two experts of one layer need two GEMMs when their widths differ; every other form states its own
 * views, so two experts of one format are always served together. */
inline MoeQ::EFmt MoeQ::efmt_of(int f, const RadEncoding& fe) {
    /* The table's own views; a trellis declares no code dtype (its width is per-weight) and takes
     * the stored one. One source of truth: kMoeFmts is what fmt_from_config reads, so a hand-listed
     * second copy of these fields here can only drift from it. */
    const MoeFmtSpec& s = kMoeFmts[f];
    return { s.cdt ? s.cdt : fe.plane[0].dtype, s.cplanes, s.sdt, s.sgk, s.splanes };
}

inline int MoeQ::rate_groups(RadBuilder* b, Names& nm, int l, int64_t n, std::vector<int>* group) {
    if (!b || !group || n <= 0) return RAD_E_INVAL;
    group->assign((size_t)n, 0);
    std::vector<Serve> ex_gu, ex_dn;
    for (int64_t e = 0; e < n; ++e) {
        Serve s[2]{};
        for (int i = 0; i < 2; ++i) {
            RadEncoding enc{};
            const bool known = weight_enc(b, nm.f("blk.%d.ffn_%s_exps.%lld.weight", l,
                                                  i ? "down" : "gate_up", (long long)e), &enc);
            /* A builder with no model behind it reads no encoding: every expert takes the
             * default table, so all serve alike -- one group, the order the caller had. */
            const int f = known ? format_of(enc) : 0;
            s[i].f   = f < 0 ? 0 : f;
            s[i].ef  = efmt_of(f < 0 ? 0 : f, enc);
            s[i].enc = enc;
        }
        /* Experts of one form and two widths are two rates: declare() gives each its own GEMM. */
        if (s[0].f == s[1].f && has_own_width(s[0].f)) {
            int64_t  sh[RAD_MAX_RANK]{};
            uint32_t rk = 0;
            RadEncoding enc{};
            if (rad_weight_encoding(b, nm.f("blk.%d.ffn_gate_up_exps.%lld.weight", l, (long long)e),
                                    &enc, sh, &rk) == RAD_OK && rk == 2)
                s[0].ff = s[1].ff = sh[0];
        }
        (*group)[(size_t)e] = (int)cohort_of(ex_gu, ex_dn, s[0], s[1]);
    }
    return RAD_OK;
}

/* Fills `src` with whether the checkpoint stores a layer's experts stacked
 * (`<prefix>.gate_up_proj`, `<prefix>.down_proj`; recent releases) or one by one
 * (`<prefix>.<e>.{gate,up,down}_proj`; e.g. AutoRound exports), by probing a name mapped to the
 * per-expert form's first expert. Defaults to stacked: a container is read by declared name, the
 * same under both maps. `tag` keeps different callers' probe names apart. */
inline int moe_expert_sources(RadBuilder* b, Names& nm, const char* tag, const char* prefix,
                              MoeQ::Src* src) {
    const char* gu = nm.ckpt("%s.gate_up_proj", prefix);
    const char* probe = nm.f("probe.%s.%s.0", tag, prefix);
    RadEncoding e{};
    RAD_ARCH_TRY(map_concat(b, probe, { nm.ckpt("%s.0.gate_proj.weight", prefix),
                                        nm.ckpt("%s.0.up_proj.weight", prefix) }));
    if (weight_enc(b, probe, &e)) {
        src->experts = nm.ckpt("%s", prefix);
        src->experts_gate_up = src->experts_down = nullptr;
    } else {
        src->experts = nullptr;
        src->experts_gate_up = gu;
        src->experts_down    = nm.ckpt("%s.down_proj", prefix);
    }
    return RAD_OK;
}

/* The gate_up and down name maps of one expert: a dim-0 slice of the stacked tensors, or the
 * checkpoint's per-expert gate and up joined along rows. `gate_up` false maps down alone. */
inline int moe_map_gate_up(RadBuilder* b, Names& nm, const MoeQ::Src& src, const char* guw,
                           long long ge, bool ungated = false) {
    if (src.experts_gate_up) return map_slice(b, guw, src.experts_gate_up, (int)ge);
    if (src.experts_gate && src.experts_up)
        return map_slice_concat(b, guw, {src.experts_gate, src.experts_up}, (int)ge);
    /* Ungated experts (Nemotron-H) have no gate_proj: the first GEMM is up_proj alone, its rows
     * zero-padded to Src::expert_pad when that is set. */
    if (ungated) {
        const char* up = nm.ckpt("%s.%lld.%s.weight", src.experts, ge, src.expert_up);
        return src.expert_pad > 0 ? map_pad(b, guw, up, 0, src.expert_pad) : map_copy(b, guw, up);
    }
    return map_concat(b, guw, {nm.ckpt("%s.%lld.%s.weight", src.experts, ge, src.expert_gate),
                                nm.ckpt("%s.%lld.%s.weight", src.experts, ge, src.expert_up)});
}

inline int moe_map_expert(RadBuilder* b, Names& nm, const MoeQ::Src& src, const char* guw,
                          const char* dnw, long long ge, bool gate_up) {
    if (gate_up) RAD_ARCH_TRY(moe_map_gate_up(b, nm, src, guw, ge, src.cfg.ungated));
    if (src.experts_gate_up || src.experts_gate)
        return map_slice(b, dnw, src.experts_down, (int)ge);
    const char* down = nm.ckpt("%s.%lld.%s.weight", src.experts, ge, src.expert_down);
    return src.expert_pad > 0 ? map_pad(b, dnw, down, 1, src.expert_pad) : map_copy(b, dnw, down);
}

inline int MoeQ::probe(RadBuilder* b, Names& nm, int l, const Src& src, Config* cfg) {
    if (!cfg || (!src.experts && !src.experts_gate_up && !src.experts_gate)) return RAD_E_INVAL;
    const bool split_stack = src.experts_gate || src.experts_up;
    if ((src.experts_gate_up && split_stack) ||
        (split_stack && (!src.experts_gate || !src.experts_up || !src.experts_down ||
                         src.experts)) ||
        (src.experts_gate_up && (!src.experts_down || src.experts))) return RAD_E_INVAL;
    /* The pad (Src::expert_pad) maps ungated experts stored one by one; the converter refuses a
     * pad narrower than the stored expert (RAD_MAP_PAD). */
    if (src.expert_pad < 0 || (src.expert_pad > 0 && (!cfg->ungated || !src.experts))) {
        fprintf(stderr, "radiance: layer %d: an expert pad (%lld columns) is for ungated experts "
                        "stored one by one\n", l, (long long)src.expert_pad);
        return RAD_E_INVAL;
    }
    /* The caller names the expert in model numbering (the first this rank owns under expert
     * parallelism); declare() skips the ones mapped here.
     *
     * A bf16 expert does not settle the format: a quantised layer keeps up to kMaxProtected
     * experts bf16, so the probe reads on to the first expert in another format, and only a longer
     * run of bf16 ones means the model is bf16. */
    const long long g0 = (long long)cfg->probed_expert;
    const long long all = cfg->n_expert_all > 0 ? (long long)cfg->n_expert_all
                                                : (long long)cfg->n_expert;
    const long long gn = all > g0 ? all : g0 + 1;
    cfg->probed_layer = l;
    int f = 0;
    for (long long ge = g0; ge < gn && ge <= g0 + kMaxProtected; ++ge) {
        const char* guw = nm.f("blk.%d.ffn_gate_up_exps.%lld.weight", l, ge);
        RAD_ARCH_TRY(moe_map_gate_up(b, nm, src, guw, ge, cfg->ungated));
        cfg->probed_count = ge - g0 + 1;
        RadEncoding e{};
        f = 0;
        const bool known = weight_enc(b, guw, &e);
        if (known && (f = format_of(e)) < 0) {
            char en[256];
            rad_enc_format(&e, en, sizeof en);
            fprintf(stderr, "radiance: '%s' is %s, and the routed experts are served as block fp8 "
                            "(fp8_e4m3*bf16[128x128]), four-bit (i4*bf16[1x128], optionally "
                            "/fwht128; or u4 codes into a 16-entry f32 table, /fwht128) or plain "
                            "bf16; or the codebook at E4M3 scales a 64 or 32 of K under a fixed "
                            "f32, or its 32-entry five-bit form at a 64, or OCP MXFP4 "
                            "(fp4_e2m1*e8m0[1x32]), or rotated int8 (i8*bf16[1x128]/fwht128), or "
                            "the rotated computed trellis under one f32 scale a row, or a GGUF's "
                            "llama.cpp blocks. Convert it with a recipe that "
                            "makes one of them.\n",
                    guw, en);
            return RAD_E_DTYPE;
        }
        if (known && (f == 0 || f == 9 || (f == 8 && !cfg->allow_mxfp4)))
            return linear_refuse_retired(guw, f == 8 ? "MXFP4" : "block fp8");
        if (f != 3) break;
    }
    const MoeFmtSpec& fs = kMoeFmts[f];
    cfg->expert_w4        = fs.w4;
    cfg->expert_rot       = fs.rot;
    cfg->expert_i8        = fs.i8;
    cfg->expert_iqr       = fs.iqr;
    cfg->expert_nl        = fs.nl;
    cfg->expert_g64       = fs.g64;
    cfg->expert_w5        = fs.w5;
    cfg->expert_w6        = fs.w6;
    cfg->expert_bf16      = fs.bf16;
    cfg->expert_ggml      = fs.ggml;
    cfg->expert_mx        = fs.mx;
    cfg->expert_f32_scale = fs.f32_scale;
    return RAD_OK;
}

inline int MoeQ::declare(RadBuilder* b, Names& nm, const Geom& geom, int l,
                           const Wire& wire, const Src& src, bool fold, bool add_out,
                           int ar_in, bool ar_out_) {
    g = geom; c = src.cfg; w = wire; layer = l;
    ar_out = ar_out_;
    if (!w.h.cq() && !w.h.cs() && ar_out && ar_out_take == kArOutNorm) ar_out_take = kArOutExact;
    if (c.router_score && *c.router_score && std::strcmp(c.router_score, "sigmoid_logit") != 0)
        c.router_fuse = 0;
    const double sh_limit = c.shared_swiglu_limit < 0 ? c.swiglu_limit : c.shared_swiglu_limit;
    /* 0 means not expert-parallel: this rank owns every expert. */
    if (c.n_expert_all <= 0) c.n_expert_all = c.n_expert;
    if (c.n_expert <= 0 || c.top_k <= 0 || c.top_k > c.n_expert_all || c.n_ff_exp <= 0)
        return RAD_E_INVAL;
    /* The expert slice must lie inside the model, or tokens routed past it are silently dropped. */
    if (c.expert_base < 0 || c.expert_base + c.n_expert > c.n_expert_all) return RAD_E_INVAL;
    if (c.expert_order) {
        if (c.expert_ids || c.ext_router || c.calib || (c.sigmoid_router && c.n_group > 1)) {
            fprintf(stderr, "radiance: layer %d: an expert order for the block's own router needs an "
                            "ungrouped selection and no calibration tap\n", l);
            return RAD_E_INVAL;
        }
        c.expert_ids = c.expert_order + c.expert_base;
    }
    if (c.rows <= 0) c.rows = g.max_tok;
    /* A rank whose slice of the shared arm is empty (see Config) declares no arm, and the
     * all-reduce carries the others' share. */
    const bool split_shared = src.shared_mlp_gate || src.shared_mlp_up || src.shared_mlp_down;
    if (split_shared && (!src.shared_mlp_gate || !src.shared_mlp_up || !src.shared_mlp_down ||
                         src.shared)) return RAD_E_INVAL;
    const bool shared = c.n_ff_shared > 0 && (src.shared || src.shared_mlp_gate);
    if (shared && c.shared_ungated && src.shared_gate) return RAD_E_INVAL;
    if (c.shared_one_external && (!shared || !c.shared_ungated || !w.sgate))
        return RAD_E_INVAL;
    if (c.shared_fp32_combine && (!shared || !w.moe || std::strcmp(g.dtype, "bf16"))) {
        fprintf(stderr, "radiance: layer %d requests an FP32 shared/routed combine without its "
                        "BF16 shared arm and routed output\n", l);
        return RAD_E_INVAL;
    }
    /* The first GEMM's rows per intermediate column (gate and up, or up alone) and the activation
     * between the GEMMs. */
    const int64_t gu = c.ungated ? 1 : 2;
    const char* const gact = c.ungated ? "relu2" : c.situ ? "situ" : "silu";
    /* The limit GateQuant takes: SwiGLU's clamp, or for ungated experts the relu^2 tanh clamp. */
    const double act_limit = c.ungated ? c.relu2_limit : c.swiglu_limit;
    if (c.situ && (c.ungated || c.swiglu_limit > 0 || sh_limit > 0)) {
        fprintf(stderr, "radiance: SiTU experts are gated and unclamped\n");
        return RAD_E_INVAL;
    }
    if (c.ext_router && (c.sigmoid_router || !w.ids || !w.ew)) {
        fprintf(stderr, "radiance: a routed feed-forward routed by its caller reads Wire::ids and "
                        "Wire::ew and declares no router of its own\n");
        return RAD_E_INVAL;
    }
    if (c.ungated && (shared || src.experts_gate_up || src.experts_gate ||
                      c.swiglu_limit > 0 || c.swiglu_step || c.swiglu_alpha > 0)) {
        fprintf(stderr, "radiance: ungated experts are served one by one (`up_proj`), without a "
                        "SwiGLU clamp (relu2_limit is theirs) and without a shared arm in this "
                        "block\n");
        return RAD_E_INVAL;
    }
    if (!std::isfinite(c.relu2_limit) || c.relu2_limit < 0 ||
        (c.relu2_limit > 0 && !c.ungated)) {
        fprintf(stderr, "radiance: layer %d: a relu^2 clamp is for ungated experts and finite\n", l);
        return RAD_E_INVAL;
    }
    if (c.router_k && (!c.sigmoid_router || !w.route)) {
        fprintf(stderr, "radiance: a router over another input than the experts' is the sigmoid "
                        "router reading Wire::route\n");
        return RAD_E_INVAL;
    }
    /* Whether `w.sgate` is excluded from buffer sharing; set with the shared arm and required by
     * the fused router's gate write (see there). */
    bool sgate_concurrent = false;

    /* `src.norm == nullptr`: the architecture prepares the input (rad_block_hc.h's `hc_read`), so
     * `wire.h` is already normed and quantised and no norm weight is declared. `ar_in` is then
     * refused, since the fused all-reduce lives inside the norm. See rad_block_attn_gated_q.h. */
    ext_in = (src.norm == nullptr);
    if (ext_in) {
        if (!w.h.x || (!g.w_bf16 && (!w.h.cq() || !w.h.cs())) || ar_in != kArNone)
            return RAD_E_INVAL;
    } else {
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ffn_norm.weight", l), src.norm));
        w_norm = decl_w(b, nm.f("blk.%d.ffn_norm.weight", l), RAD_F32, {g.n_embd},
                        RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
    }

    /* ---- The experts' name maps (one per logical weight, gate_up and down; scale views have
     * none; the probed experts' gate_up is already mapped), and from their encodings the experts
     * this layer protects. One table takes one encoding, but a quantised layer may keep a few
     * whole experts bf16: those whose output dwarfs the rest, where the same relative rounding
     * error is large in absolute terms (docs/MOE-W4.md). They are sorted last and served by their
     * own bf16 GEMM pair, so they must be known before the sort is declared. */
    const int64_t ne = c.n_expert;
    for (int64_t e = 0; e < ne; ++e) {
        const long long ge = gid(e);   /* the checkpoint's numbering */
        const bool probed = c.probed_layer == l && ge >= (long long)c.probed_expert &&
                            ge < (long long)(c.probed_expert + c.probed_count);
        RAD_ARCH_TRY(moe_map_expert(b, nm, src, nm.f("blk.%d.ffn_gate_up_exps.%lld.weight", l, ge),
                                    nm.f("blk.%d.ffn_down_exps.%lld.weight", l, ge), ge, !probed));
    }
    /* The routed arm's activations (see `a8`), known before the layer's formats are resolved:
     * which forms may share a model depends on the codes they read. */
    a8 = w.eff.q8_fed && !act_bf16();
    prot.clear();
    cohorts.clear();
    label_ids.clear();
    if (c.expert_order) label_ids.assign(c.expert_order, c.expert_order + c.n_expert_all);
    /* Per expert, what serves it, projection by projection; the loop that fills these, and the
     * layer's own format rules, is the block below. */
    std::vector<Serve> srv_gu((size_t)ne), srv_dn((size_t)ne);
    ggml_ty[0] = ggml_ty[1] = nullptr;
    ggml_blk[0] = ggml_blk[1] = 0;
    {
        const int want = fmt_from_config(c);
        auto fmt_of = [&](int64_t e, RadEncoding (&enc)[2], int (&fe)[2], const char* (&nmv)[2]) {
            const long long ge = gid(e);
            nmv[0] = nm.f("blk.%d.ffn_gate_up_exps.%lld.weight", l, ge);
            nmv[1] = nm.f("blk.%d.ffn_down_exps.%lld.weight", l, ge);
            for (int i = 0; i < 2; ++i) {
                fe[i] = want;
                if (weight_enc(b, nmv[i], &enc[i])) fe[i] = format_of(enc[i]);
            }
        };
        const bool a8f = a8;
        auto family = [a8f](int f) {
            /* format_of() answers a negative status for an encoding this table does not know;
             * such a format belongs to no family. */
            if (f < 0 || f >= (int)(sizeof kMoeFmts / sizeof *kMoeFmts)) return false;
            return a8f ? kMoeFmts[f].fam_i8 != 0 : kMoeFmts[f].fam_fp8 != 0;
        };
        fmt[0] = fmt[1] = want;
        fenc[0] = fenc[1] = RadEncoding{};
        for (int64_t e = 0; e < ne; ++e) {
            RadEncoding enc[2]{};
            int fe[2];
            const char* nmv[2];
            fmt_of(e, enc, fe, nmv);
            if (fe[0] == 3 && fe[1] == 3) continue;
            for (int i = 0; i < 2; ++i) {
                /* A trellis gate_up reads rotated int8, but the down projection can use the
                 * W5NL or W6NL E4M3 kernel: its gated intermediate is quantised independently
                 * below. */
                const bool mixed_codebook_down = a8f && want == 11 && i == 1 &&
                                                     (fe[i] == 7 || fe[i] == 12);
                if (family(want) && (family(fe[i]) || mixed_codebook_down)) fmt[i] = fe[i];
                fenc[i] = enc[i];
            }
            break;
        }
        /* Whether a projection of an expert is served in this layer at all: of the family the
         * layer's first expert chose (which is what decides the activations it reads), or the
         * codebook down of a trellis gate_up, or the family's exemplar itself when the exemplar is
         * not a family (a layer of one form, where only that form is served). */
        auto serves = [&](int i, int f) {
            /* A codebook down of a trellis gate_up: W5NL and W6NL serve the same kernel, so
             * either exemplar admits the other. Checked first, because the exemplar itself is
             * not a family (fam_i8/fam_fp8 are 0 for both), and the fall-through below would
             * demand an exact match. */
            if (a8f && want == 11 && i == 1 && (fmt[1] == 7 || fmt[1] == 12))
                return f == 7 || f == 12;
            if (!family(fmt[i])) return f == fmt[i];
            if (f == fmt[i] || family(f)) return true;
            return a8f && want == 11 && i == 1 && (f == 7 || f == 12);
        };
        /* Fill the per-expert Serves (see the type). The loop keeps the layer's per-op rules:
         * GGUF's type and EXL3-V3's rate belong to the op, not the table entry, so one layer
         * holds one of each however the tables are cut. */
        for (int64_t e = 0; e < ne; ++e) {
            RadEncoding enc[2]{};
            int fe[2];
            const char* names[2];
            fmt_of(e, enc, fe, names);
            int64_t eff_full = 0;
            if (fe[0] == fe[1] && has_own_width(fe[0])) {
                int64_t sh0[8]{}, sh1[8]{};
                uint32_t rk0 = 0, rk1 = 0;
                RadEncoding e0{}, e1{};
                if (rad_weight_encoding(b, names[0], &e0, sh0, &rk0) == RAD_OK && rk0 == 2 &&
                    rad_weight_encoding(b, names[1], &e1, sh1, &rk1) == RAD_OK && rk1 == 2 &&
                    sh0[0] > 0 && (sh0[0] % gu) == 0) {
                    const int64_t cand = sh0[0] / gu;
                    if (sh1[1] == cand || sh1[1] * 2 == cand) {
                        const int64_t full_def = g.n_ff_all > 0 ? g.n_ff_all : c.n_ff_exp;
                        if (cand != full_def) eff_full = cand;
                    }
                }
            }
            for (int i = 0; i < 2; ++i) {
                Serve& s = (i ? srv_dn : srv_gu)[(size_t)e];   /* what serves it: see Serve */
                s.f = fe[i];
                s.ff = eff_full;
                s.enc = enc[i];
                s.ef = efmt_of(fe[i] >= 0 ? fe[i] : want, enc[i]);
            }
            /* One GGUF type per projection across the layer's experts: the first expert's sets it,
             * every other must match (a table of experts takes one type). */
            if (want == 13 && fe[0] == 13 && fe[1] == 13) {
                for (int i = 0; i < 2; ++i) {
                    int64_t blk = 0;
                    const char* t = ggml_type_of(enc[i], &blk);
                    if (!ggml_ty[i]) {
                        ggml_ty[i] = t;
                        ggml_blk[i] = blk;
                    } else if (!t || std::strcmp(t, ggml_ty[i]) != 0) {
                        fprintf(stderr, "radiance: '%s' is GGUF %s and the layer's first expert %s; "
                                        "one table of experts takes one type\n", names[i],
                                t ? t : "?", ggml_ty[i]);
                        return RAD_E_DTYPE;
                    }
                }
                continue;
            }
            /* A whole expert kept bf16 is served beside quantised ones, not beside llama.cpp's
             * blocks: those are one table of whole experts already. */
            if (want != 3 && want != 13 && fe[0] == 3 && fe[1] == 3) {
                prot.push_back(e); continue;
            }
            for (int i = 0; i < 2; ++i) {
                if (serves(i, fe[i])) continue;
                char en[256];
                rad_enc_format(&enc[i], en, sizeof en);
                fprintf(stderr, "radiance: '%s' is %s, and this layer's experts read %s: that form "
                                "has no row against those activations. A layer's experts may differ "
                                "in code width and in which of one family's forms they use, not in "
                                "the arm they read; only a whole expert kept plain bf16 is served "
                                "beside any of them.\n", names[i], en,
                        a8f ? "the rotated int8 pair" : "E4M3 codes");
                return RAD_E_DTYPE;
            }
        }
    }
    n_reg = ne - (int64_t)prot.size();
    /* The cohorts: experts served by one grouped GEMM a projection, in the order their first expert
     * appears. One cohort, every model shipped, is this layer as it was: one GEMM a projection over
     * all of it, the labels the checkpoint's numbering. Two means the bits were spent unevenly on
     * purpose, and each cohort is a run of labels and a GEMM. */
    std::vector<std::vector<int64_t>> groups;
    std::vector<Serve> ex_gu, ex_dn;
    for (int64_t e = 0; e < ne; ++e) {
        if (std::find(prot.begin(), prot.end(), e) != prot.end()) continue;
        const size_t g = cohort_of(ex_gu, ex_dn, srv_gu[(size_t)e], srv_dn[(size_t)e]);
        if (g == groups.size()) groups.emplace_back();   /* a cohort, in order of first appearance */
        groups[g].push_back(e);
    }
    if (groups.size() > (size_t)kMaxCohorts) {
        fprintf(stderr, "radiance: layer %d's %lld experts are served as %zu forms; one layer holds "
                        "%lld, and a GEMM pair a form is %zu launches a pass.\n",
                l, (long long)ne, groups.size(), (long long)kMaxCohorts, groups.size() * 2);
        return RAD_E_DTYPE;
    }
    /* The labels, when a layer holds more than one cohort: each cohort takes a run of labels, so its
     * experts are one contiguous window of the routing counts and one GEMM a projection serves them.
     * The sort's places *are* labels, so it is unchanged; the router is read in label order
     * (rad_weight_row_order), the same machinery a rank's hot-first expert split uses (arch/ernie55's
     * ep_order). Protected experts take the labels after the quantised ones, in the order `protect`
     * lists them, which is where the sort puts them anyway. */
    std::vector<int64_t> at((size_t)ne);   /* the local expert at each place */
    for (int64_t e = 0; e < ne; ++e) at[(size_t)e] = e;
    /* How the cohorts are named in the note: "12x <enc> + 4x <enc>", in order of appearance. */
    const auto cohort_list = [&]() {
        std::string lst;
        for (size_t g = 0; g < groups.size(); ++g) {
            char en[256];
            rad_enc_format(&ex_gu[g].enc, en, sizeof en);
            lst += (g ? " + " : "") + std::to_string(groups[g].size()) + "x " + en;
        }
        return lst;
    };
    if (groups.size() > 1) {
        if (c.expert_ids) {
            /* The architecture owns this layer's labels: Config::expert_ids came with the order it
             * reads its own router in (arch/ernie55's hot-first split), so the block does not
             * relabel -- it proves the order is one this layer can be served by. A rate must be a
             * single run of labels: the runs cover the places in order and are built by first
             * appearance, so contiguity is the whole proof. Protected experts belong after every
             * quantised label, which an order owned elsewhere has not promised to do. */
            if (!prot.empty()) {
                fprintf(stderr, "radiance: layer %d keeps experts plain bf16 among %zu rates under "
                                "an order its architecture owns; the protected experts would have to "
                                "be the last labels, and only the block's own relabel puts them "
                                "there\n", l, groups.size());
                return RAD_E_UNSUPPORTED;
            }
            if (c.calib) {
                fprintf(stderr, "radiance: calibrate the bf16 container: layer %d of this one keeps "
                                "its experts at %zu rates, and the tap names its files by expert "
                                "while the counts are numbered by the architecture's order\n",
                        l, groups.size());
                return RAD_E_INVAL;
            }
            for (const std::vector<int64_t>& g : groups)
                if (g.back() - g.front() + 1 != (int64_t)g.size()) {
                    std::string who;
                    for (size_t j = 0; j < g.size() && j < 12; ++j)
                        who += (who.empty() ? "" : ",") + std::to_string(gid(g[j]));
                    if (g.size() > 12) who += ",...";
                    fprintf(stderr, "radiance: layer %d's experts are at %zu rates and the order its "
                                    "architecture gives them does not keep one rate in a single run "
                                    "of labels (the experts left apart: %s)\n", l, groups.size(),
                            who.c_str());
                    return RAD_E_UNSUPPORTED;
                }
            rad_note(b, "layer %d serves its experts as %zu grouped GEMMs a projection over the "
                        "order its architecture gives them: %s", l, groups.size(),
                        cohort_list().c_str());
        } else {
        if (c.n_expert != c.n_expert_all) {
            fprintf(stderr, "radiance: layer %d's experts are at %zu rates and this rank holds a "
                            "slice of the model's experts without an order to put each rate in one "
                            "run of labels: the architecture would have to relabel the layer "
                            "(Config::expert_ids)\n", l, groups.size());
            return RAD_E_UNSUPPORTED;
        } else
        if (act_bf16()) {
            /* The whole-expert arm (`moe_gemm`, `moe_gemm_ggml`) takes one table a
             * projection in the checkpoint's order, at one codes' dtype: it declares its entries by
             * name without going through the places, so a relabelled layer is not its to serve. The
             * rules above already keep such a layer to one form; this is the same thing said here,
             * where it would otherwise be assumed. */
            fprintf(stderr, "radiance: layer %d's experts are at %zu rates; %s experts are one table "
                            "a projection, in the checkpoint's order and at one type.\n", l,
                    groups.size(), c.expert_ggml ? "GGUF-block" : "plain bf16");
            return RAD_E_UNSUPPORTED;
        }
        /* The sigmoid router (GlmRouter, declared below by this block) reads its projection and
         * corrections in label order like the plain one; a group-limited selection (n_group > 1)
         * would see its groups cut across, so that stays refused. */
        if (c.ext_router || (c.sigmoid_router && c.n_group > 1)) {
            /* Not the block's to relabel: without Config::expert_ids the architecture reads its
             * own router in the checkpoint's numbering, and a mixed layer needs both routers and
             * the counts in one order. ErnieMoe passes the order; these must do the same. */
            fprintf(stderr, "radiance: layer %d's experts are at %zu rates, which needs its router "
                            "read in that order; this layer's router is declared by the "
                            "architecture (%s), which would have to reorder it.\n",
                    l, groups.size(), c.sigmoid_router ? "the sigmoid router" : "an external one");
            return RAD_E_UNSUPPORTED;
        }
        if (c.calib) {
            fprintf(stderr, "radiance: calibrate the bf16 container: layer %d of this one keeps its "
                            "experts at %zu rates, and the tap names its files by expert while the "
                            "counts would be numbered by rate\n", l, groups.size());
            return RAD_E_INVAL;
        }
        const std::vector<Serve> was_gu(srv_gu), was_dn(srv_dn);
        int64_t t = 0;
        for (const std::vector<int64_t>& g : groups)
            for (const int64_t e : g) at[(size_t)(t++)] = e;
        const int64_t prot_base = t;   /* where the protected tail begins in place order */
        for (const int64_t e : prot) at[(size_t)(t++)] = e;
        /* Past here the layer is numbered by place; the experts' names follow through gid(), and
         * `protect` names the protected labels, which are this tail, in this order. */
        prot.clear();
        for (int64_t p = prot_base; p < ne; ++p) prot.push_back(p);
        label_ids.resize((size_t)ne);
        for (int64_t p = 0; p < ne; ++p) label_ids[(size_t)p] = (int32_t)gid(at[(size_t)p]);
        c.expert_ids = label_ids.data();
        for (int64_t p = 0; p < ne; ++p) {
            srv_gu[(size_t)p] = was_gu[(size_t)at[(size_t)p]];
            srv_dn[(size_t)p] = was_dn[(size_t)at[(size_t)p]];
        }
        rad_note(b, "layer %d serves its experts as %zu grouped GEMMs a projection and reads its "
                    "router in that order: %s", l, groups.size(), cohort_list().c_str());
        }
    }
    cohorts.clear();
    for (int64_t base = 0, p = 0; p < (int64_t)groups.size(); ++p) {
        Cohort co;
        co.base = base;
        co.len  = (int64_t)groups[(size_t)p].size();
        co.s[0] = ex_gu[(size_t)p];
        co.s[1] = ex_dn[(size_t)p];
        base += co.len;
        cohorts.push_back(co);
    }
    if (!prot.empty()) {
        if ((int64_t)prot.size() > kMaxProtected) {
            fprintf(stderr, "radiance: layer %d keeps %zu experts plain bf16 on this rank; the sort "
                            "places at most %lld last\n", l, prot.size(), (long long)kMaxProtected);
            return RAD_E_INVAL;
        }
        /* The quantised GEMM takes two equal tables by parity; with four classes
         * (Config::ff_lo4), four tables with the first n_reg % 4 one longer, so any count works.
         * A rank owning whole experts takes four whole-width classes when its count is odd (see
         * `ncls` below). */
        const bool whole = c.n_expert != c.n_expert_all && !(c.ff_hi[0] > 0);
        if (!(c.ff_hi4[0] > 0) && !whole && n_reg % 2) {
            fprintf(stderr, "radiance: layer %d keeps %zu experts plain bf16 on this rank, which "
                            "leaves %lld quantised; they come in pairs on a rank so the rest split "
                            "into two equal tables by parity\n", l, prot.size(), (long long)n_reg);
            return RAD_E_INVAL;
        }
        /* The tap's per-expert files are named by expert, but this sort numbers by place. */
        if (c.calib) {
            fprintf(stderr, "radiance: calibrate the bf16 container: layer %d of this one keeps "
                            "experts plain bf16 and sorts them out of order\n", l);
            return RAD_E_INVAL;
        }
        std::string lst;
        for (int64_t e : prot) lst += (lst.empty() ? "" : ",") + std::to_string(e);
        prot_list = nm.ckpt("%s", lst.c_str());
    }

    /* The router is replicated (see Config::n_expert_all): every rank computes the same routing
     * from the full residual stream, so `sorted_tok` and `expert_offset` agree across ranks
     * without a collective. The sigmoid router (GlmRouter) declares its own projection. */
    if (!c.sigmoid_router && !c.ext_router) {
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ffn_gate_inp.weight", l), src.router));
    w_router = decl_w(b, nm.f("blk.%d.ffn_gate_inp.weight", l), RAD_BF16,
                      {c.n_expert_all, g.n_embd},
                      RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
    if (src.router_linear_bias) {
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ffn_gate_inp.bias", l), src.router_linear_bias));
        w_router_bias = decl_w(b, nm.f("blk.%d.ffn_gate_inp.bias", l), RAD_BF16,
                               {c.n_expert_all},
                               RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
        if (!w_router_bias) return RAD_E_INVAL;
    }
    /* A layer whose experts are relabelled reads its router in that order: declared row j is the
     * checkpoint's row label_ids[j], so label j scores exactly the expert behind it. The loader
     * copies the rows, so the router is never served from the container in place -- it is a
     * resident weight either way, and this is what a rank's hot-first expert split does too. */
    if (w_router && !label_ids.empty()) {
        if ((int64_t)label_ids.size() != c.n_expert_all) return RAD_E_INVAL;
        for (const int32_t id : label_ids)
            if (id < 0 || id >= (int32_t)c.n_expert_all) return RAD_E_INVAL;
        RAD_ARCH_TRY(rad_weight_row_order(b, w_router, label_ids.data(), c.n_expert_all));
        /* The bias scores the same rows as the router: one per expert, in the checkpoint's
         * order. Left in place it would credit every logit the neighbour's expert. */
        if (w_router_bias)
            RAD_ARCH_TRY(rad_weight_row_order(b, w_router_bias, label_ids.data(),
                                              c.n_expert_all));
    }
    }

    if (!ext_in)
        RAD_ARCH_TRY(nq_h.declare(b, g, w_norm, fold ? w.h.x : w.x, w.h, g.n_embd,
                                  fold ? w.x : 0, 0, ar_in));

    if (c.sigmoid_router) {
        GlmRouter::Config rc;
        rc.experts = c.n_expert_all;
        rc.top_k = c.top_k;
        rc.rows = c.rows;
        rc.norm = c.norm_topk;
        rc.route_scale = c.route_scale;
        rc.score = c.router_score;
        rc.groups = c.n_group;
        rc.topk_groups = c.topk_group;
        rc.vl = src.router_bias_vl != nullptr ? 1 : 0;
        const GlmRouter::Wire wire{ c.router_k ? w.route : w.h.x, w.logits, w.ids, w.ew };
        const GlmRouter::Src rs{ src.router, src.router_bias, src.router_bias_vl };
        Geom rg = g;
        if (c.router_k) rg.n_embd = c.router_k;
        /* GlmRouter::declare scopes `name` via nm.f("%s.weight", name), so pass an unscoped stem
         * to get canonical single-scoped `mtp.blk.<l>.glm_router.*` on v2.11.0+ containers, while
         * falling back to the legacy doubled-scope name (`mtp.mtp.blk.<l>.glm_router.*`) when only
         * that encoding exists in an older container. */
        const char* rstem = nm.ckpt("blk.%d.glm_router", l);
        {
            RadEncoding re{};
            if (!weight_enc(b, nm.f("%s.weight", rstem), &re)) {
                const char* legacy = nm.f("blk.%d.glm_router", l);
                if (std::strcmp(legacy, rstem) != 0 && weight_enc(b, nm.f("%s.weight", legacy), &re))
                    rstem = legacy;
            }
        }
        RAD_ARCH_TRY(glm_router.declare(b, nm, rg, c.route_layer >= 0 ? c.route_layer : l,
                                        rstem, rc, wire, rs));
        w_router = glm_router.projection;
        if (!label_ids.empty()) {
            if ((int64_t)label_ids.size() != c.n_expert_all) return RAD_E_INVAL;
            for (const rad_weight rw_ : { glm_router.projection, glm_router.correction,
                                          glm_router.correction_vl_w })
                if (rw_) RAD_ARCH_TRY(rad_weight_row_order(b, rw_, label_ids.data(), c.n_expert_all));
        }
        op_router = glm_router.op_project;
        op_topk = glm_router.op_select;
    } else if (!c.ext_router) {
    op_router = w_router_bias
        ? rw(b, RAD_OP(b, "gemm_nt_bias",
                       RAD_PARAMS(RAD_RANGE("M", 1, c.rows), RAD_INT("N", c.n_expert_all),
                                  RAD_INT("K", g.n_embd), RAD_STR("dtype", g.dtype)),
                       RAD_WEIGHTS(w_router, w_router_bias)),
             {w.h.x}, {w.logits})
        : rw(b, RAD_OP(b, "gemm_nt",
                       RAD_PARAMS(RAD_RANGE("M", 1, c.rows), RAD_INT("N", c.n_expert_all),
                                  RAD_INT("K", g.n_embd), RAD_STR("dtype", g.dtype)),
                       RAD_WEIGHTS(w_router)),
             {w.h.x}, {w.logits});
    op_topk = rw(b, RAD_OP(b, "router_topk",
                    RAD_PARAMS(RAD_RANGE("M", 1, c.rows), RAD_INT("n_expert", c.n_expert_all),
                               RAD_INT("top_k", c.top_k), RAD_INT("norm", c.norm_topk),
                               RAD_STR("dtype", g.dtype)),
                    RAD_NOWEIGHTS),
                {w.logits}, {w.ids, w.ew});
    }
    /* Protected experts are sorted last (`protect`); layers without them declare no protect
     * list, so it is the last parameter and cut off. */
    const int n_prot = prot_list ? 1 : 0;
    {
        const RadParam ps[] = { RAD_RANGE("M", 1, c.rows), RAD_INT("n_expert", c.n_expert),
                                RAD_INT("top_k", c.top_k), RAD_INT("expert_base", c.expert_base),
                                RAD_STR("protect", prot_list) };
        /* With `w.inv` the sort also writes the gather's slot table. It writes everything
         * moe_scatter does, so a moe_gather_inv that does not resolve leaves moe_gather to serve. */
        if (w.inv && rad_op_declared(b, "moe_scatter_inv") && rad_op_declared(b, "moe_gather_inv"))
            op_scatter = rw(b, rad_decl_op(b, "moe_scatter_inv", ps, 4 + n_prot, RAD_NOWEIGHTS),
                            {w.ids}, {w.sorted, w.eoff, w.ecnt, w.inv});
        scatter_inv = op_scatter != 0;
        if (!op_scatter)
            op_scatter = rw(b, rad_decl_op(b, "moe_scatter", ps, 4 + n_prot, RAD_NOWEIGHTS),
                            {w.ids}, {w.sorted, w.eoff, w.ecnt});
    }

    /* topk and scatter in one launch. At decode each is a single 256-thread workgroup ranking
     * about a kilobyte, so each is a dispatch with almost no work, and the sort reads only what
     * the selection writes.
     *
     * Bounded by the sort's single-workgroup form: `moe_scatter` is one launch at
     * M*top_k <= 1024 and three above (for a stable sort without atomics), and only the first is
     * fusible. That covers decode (eight sequences at depth 3 and top_k 10 is 320); prefill
     * chunks exceed it. The pair is declared either way, so the graph and buffer plan do not
     * depend on it. The sigmoid router selects in its own op and takes no fused pair. */
    topk_scatter_rows = (int64_t)c.rows * c.top_k <= kMoeSortRows ? c.rows
                                                                   : kMoeSortRows / c.top_k;
    if (c.sigmoid_router || c.ext_router || scatter_inv) topk_scatter_rows = 0;
    /* Asked for only where a loaded library declares it: a CPU-only engine would refuse the
     * declare, and the two separate ops serve without it. */
    if (topk_scatter_rows > 0 && rad_op_declared(b, "router_topk_scatter")) {
        const RadParam ps[] = { RAD_RANGE("M", 1, topk_scatter_rows),
                                RAD_INT("n_expert", c.n_expert_all), RAD_INT("n_local", c.n_expert),
                                RAD_INT("top_k", c.top_k), RAD_INT("norm", c.norm_topk),
                                RAD_STR("dtype", g.dtype), RAD_INT("expert_base", c.expert_base),
                                RAD_STR("protect", prot_list) };
        op_topk_scatter = rw(b, rad_decl_op(b, "router_topk_scatter", ps, 7 + n_prot,
                                            RAD_NOWEIGHTS),
                             {w.logits}, {w.ids, w.ew, w.sorted, w.eoff, w.ecnt});
    }

    /* Exactly one of a per-expert prefix, fused stacked gate_up, or separate stacked gate/up. */
    const bool split_stack = src.experts_gate || src.experts_up;
    const bool stacked = src.experts_gate_up || split_stack;
    if ((src.experts_gate_up && split_stack) ||
        (split_stack && (!src.experts_gate || !src.experts_up)) ||
        stacked != (src.experts_down != nullptr) || (stacked == (src.experts != nullptr))) {
        fprintf(stderr, "radiance: a routed feed-forward needs a per-expert prefix or complete "
                        "stacked expert tensors; prefix %s, gate_up %s, gate %s, up %s, down %s\n",
                src.experts ? "yes" : "no", src.experts_gate_up ? "yes" : "no",
                src.experts_gate ? "yes" : "no", src.experts_up ? "yes" : "no",
                src.experts_down ? "yes" : "no");
        return RAD_E_INVAL;
    }

    /* ---- the expert weights, as runs: gate_up codes, gate_up scales, down codes, down scales,
     * each per cohort and per class (entry j / ncls of class j % ncls). A weight table is a run of
     * consecutive handles (see the header), so these loops must not be merged. */
    /* The quantised experts by place in the sort (protected ones excluded). Each is declared in
     * its place's slot, so routing counts written in place order credit the right unit. Where the
     * layer relabels its experts, the places are already the labels and the protected ones the
     * tail, so this is the identity there. */
    std::vector<int64_t> reg;
    reg.reserve((size_t)n_reg);
    /* Place order. `at` is the identity exactly when `label_ids` is empty, so both cases are `p`:
     * the experts themselves, minus the protected ones, and `gid()` reads the labels by place
     * where a relabel happened (declare() set Config::expert_ids to them). */
    for (int64_t p = 0; p < ne; ++p) {
        if (std::find(prot.begin(), prot.end(), p) != prot.end()) continue;
        reg.push_back(p);
    }
    w_gu.resize((size_t)ne); w_gus.resize((size_t)ne);
    w_dn.resize((size_t)ne); w_dns.resize((size_t)ne);
    /* Each class's width on this rank: the Config's slice when split unevenly, else `n_ff_exp`.
     * The buffers between the GEMMs take the widest. Four classes when Config::ff_lo4 is set, else
     * the parity classes. */
    const bool split = c.cyclic6 || c.ff_hi[0] > 0 || c.ff_hi4[0] > 0;
    ncls = c.cyclic6 ? 1 : c.ff_hi4[0] > 0 ? 4 : 2;
    const int skip_mod6 = c.cyclic6 ? (g.rank - l % 6 + 7) % 6 : -1;
    auto local_expert = [&](int64_t s) { return !c.cyclic6 || s % 6 != skip_mod6; };
    if (c.cyclic6 && (!a8 || c.expert_bf16 || c.expert_mx)) {
        fprintf(stderr, "radiance: cyclic TP6 requires rotated int8-activation experts\n");
        return RAD_E_UNSUPPORTED;
    }
    /* A rank owning whole experts (more ranks than an expert has blocks) holds an odd count of
     * one rate when the layer keeps an unpaired expert of its range plain bf16. Parity tables
     * would then differ by one, so that layer takes four classes, each the whole width
     * (`moe_gemm_q_mod4` with no slicing): four tables, the first n % 4 one longer. */
    if (!split && !c.expert_mx && !act_bf16() && c.n_expert != c.n_expert_all)
        for (const Cohort& co : cohorts)
            if (co.len % 2) ncls = 4;
    if (c.expert_mx && ncls == 4) {
        fprintf(stderr, "radiance: MXFP4 experts use two parity tables; use equal TP width slices\n");
        return RAD_E_UNSUPPORTED;
    }
    if (ncls == 4 && n_reg < 4) {
        fprintf(stderr, "radiance: layer %d serves %lld quantised experts on this rank; four "
                        "classes need at least one each\n", l, (long long)n_reg);
        return RAD_E_INVAL;
    }
    /* Each table a GEMM takes holds one class of one cohort, and the two parity tables are equal,
     * so each cohort is a count the classes divide. Four classes take any count of four or more.
     * The parity rule is the quantised GEMM's shape; a bf16-activation layer serves its experts
     * whole through the bf16 grouped pair and owes no parity (act_bf16(), as above). */
    for (const Cohort& co : cohorts) {
        if (!act_bf16() && ncls == 2 && co.len % 2) {
            std::string who;
            for (int64_t j = 0; j < co.len && j < 12; ++j)
                who += (who.empty() ? "" : ",") + std::to_string(gid(co.base + j));
            if (co.len > 12) who += ",...";
            fprintf(stderr, "radiance: layer %d serves %lld experts of one rate on this rank "
                            "(%s); the grouped GEMM takes them as two equal tables by parity, so the "
                            "count must be even (or run it with four classes, ff_lo4)\n",
                    l, (long long)co.len, who.c_str());
            return RAD_E_INVAL;
        }
        if (ncls == 4 && co.len < 4) {
            fprintf(stderr, "radiance: layer %d serves %lld experts of one rate on this rank; four "
                            "classes need at least one each\n", l, (long long)co.len);
            return RAD_E_INVAL;
        }
    }
    int64_t qlo[4] = { 0, 0, 0, 0 }, qhi[4] = { 0, 0, 0, 0 };
    int64_t wq[4] = { c.n_ff_exp, c.n_ff_exp, c.n_ff_exp, c.n_ff_exp };
    if (split && !c.cyclic6)
        for (int q = 0; q < ncls; ++q) {
            qlo[q] = ncls == 4 ? c.ff_lo4[q] : c.ff_lo[q];
            qhi[q] = ncls == 4 ? c.ff_hi4[q] : c.ff_hi[q];
            wq[q]  = qhi[q] - qlo[q];
        }
    if (split && !c.cyclic6) {
        int64_t widest = 0;
        bool    bad = false;
        for (int q = 0; q < ncls; ++q) {
            bad = bad || wq[q] <= 0;
            widest = wq[q] > widest ? wq[q] : widest;
        }
        if (bad || c.n_ff_exp != widest) {
            fprintf(stderr, "radiance: the routed experts' %d class slices, the first [%lld, %lld) "
                            "and [%lld, %lld), do not describe a width of %lld\n", ncls,
                    (long long)qlo[0], (long long)qhi[0], (long long)qlo[1], (long long)qhi[1],
                    (long long)c.n_ff_exp);
            return RAD_E_INVAL;
        }
    }
    ct_wq[0] = wq[0];
    ct_wq[1] = wq[1];
    const bool width_tp = split || (g.world > 1 && c.n_expert == c.n_expert_all);
    for (Cohort& co : cohorts) {
        if (co.s[0].ff > 0) {
            if (width_tp && (co.s[0].ff % g.world)) return RAD_E_SHAPE;
            const int64_t wl = width_tp ? co.s[0].ff / g.world : co.s[0].ff;
            if (wl <= 0 || wl > c.n_ff_exp || (wl % RAD_SCALE_GROUP)) {
                fprintf(stderr, "radiance: layer %d cohort width %lld (local %lld) invalid "
                                "(max %lld, must divide by %d)\n",
                        l, (long long)co.s[0].ff, (long long)wl, (long long)c.n_ff_exp,
                        RAD_SCALE_GROUP);
                return RAD_E_SHAPE;
            }
            co.w_local = wl;
        }
    }
    /* The grouped GEMM reads a quantised expert in whole scale blocks, so a quantised width that is
     * not a multiple of the group is refused by name. A plain bf16 expert reads no quantised scale grid
     * (as the calibration tap below already exempts it), so any width is legal. */
    if (!act_bf16())
        for (int q = 0; q < ncls; ++q)
            if (wq[q] % RAD_SCALE_GROUP || g.n_embd % RAD_SCALE_GROUP ||
                (split && qlo[q] % RAD_SCALE_GROUP)) {
                fprintf(stderr, "radiance: an expert is %lldx%lld per rank, which is not a whole number "
                                "of %dx%d scale blocks\n",
                        (long long)wq[q], (long long)g.n_embd, RAD_SCALE_GROUP, RAD_SCALE_GROUP);
                return RAD_E_INVAL;
            }
    /* A format's views are in MoeQ::EFmt, resolved per expert above: what a cohort's declarations
     * take from an encoding is its own `s[i].ef`. */
    /* Under expert parallelism each owned expert is whole, so its weights are not sharded;
     * RAD_SHARD_ROW would make the loader slice it again (and refuse). */
    const bool ep = c.n_expert != c.n_expert_all;
    if (ep && split) {
        fprintf(stderr, "radiance: a rank either owns whole experts or a slice of every one; this "
                        "configuration asks for both\n");
        return RAD_E_INVAL;
    }
    /* A packed 4-bit row (K/2 bytes, eight codes per dword) shards along K only on 128-groups,
     * which the check above requires; row shards are whole rows. The 128-wide rotation lies within
     * a group, so neither cuts it.
     *
     * Rotation exists only for the 4-bit plane (the fp8 layout hook has no rotated form), and the
     * codebook only with rotation; other combinations are refused. */
    if ((c.expert_rot && !c.expert_w4 && !c.expert_i8 && !c.expert_iqr) ||
        (c.expert_nl && !c.expert_rot) || ((c.expert_i8 || c.expert_iqr) && !c.expert_rot)) {
        fprintf(stderr, "radiance: rotated experts (expert_rot) require the 4-bit or the int8 "
                        "expert format, and a codebook (expert_nl) or int8 experts the rotated "
                        "one; there is no rotated E4M3 expert plane, no unrotated codebook and no "
                        "unrotated int8 expert\n");
        return RAD_E_INVAL;
    }
    /* ---- The routed arm's activations (see `a8`). One arm, one quantiser: every cohort reads the
     * same codes, so a cohort that reads int8 asks for int8 for all of them, and the gated
     * intermediate's form (the int8 pair or the rotated E4M3 codes of a codebook down) is the
     * layer's, not a rate's. */
    bool down_codebook_fp8 = false;
    for (size_t ci = 0; ci < cohorts.size(); ++ci) {
        const int f0 = cohorts[ci].s[0].f, f1 = cohorts[ci].s[1].f;
        const bool dcf = a8 && f0 == 11 && (f1 == 7 || f1 == 12);
        if (ci && dcf != down_codebook_fp8) {
            fprintf(stderr, "radiance: layer %d's experts read the gated product two ways, an int8 "
                            "pair and the rotated E4M3 codes: one quantiser writes it between the "
                            "GEMMs, so that choice is the layer's, not a rate's.\n", l);
            return RAD_E_UNSUPPORTED;
        }
        if (!ci) down_codebook_fp8 = dcf;   /* the first cohort's answer is the layer's */
        const bool want8 = f0 == 10 || f0 == 11 || f1 == 10 || f1 == 11;
        if ((c.expert_i8 || c.expert_iqr || want8) && !a8) {
            fprintf(stderr, "radiance: layer %d's experts read int8 activations (int8, or an IQR "
                            "weight); the architecture declared the routed arm's codes E4M3\n", l);
            return RAD_E_UNSUPPORTED;
        }
    }
    /* The sparse6 table indexes one global expert order, not separate format windows. */
    if (c.cyclic6 && (cohorts.size() != 1 || n_reg < 2)) {
        fprintf(stderr, "radiance: cyclic TP6 needs one quantised expert cohort per layer\n");
        return RAD_E_UNSUPPORTED;
    }
    if (c.cyclic6 && down_codebook_fp8) {
        fprintf(stderr, "radiance: layer %d: cyclic TP6 experts have no W5NL/W6NL E4M3 down "
                        "kernel; use int8-activation down experts\n", l);
        return RAD_E_UNSUPPORTED;
    }
    if (a8) {
        const bool pair = w.eff.q8 && w.eff.s8 && w.eff.q8_rot && w.eff.g8 == RAD_SCALE_GROUP;
        /* A clamped layer: GateQuant clamps into the bf16 plane, then quantises it into the
         * rotated codes. A codebook (W5NL, W6NL) down projection reads rotated E4M3, which no
         * clamp writes, so it is served unclamped only. */
        const bool clamp_codebook = down_codebook_fp8 && c.swiglu_limit > 0;
        for (const Cohort& co : cohorts) {
            const int f0 = co.s[0].f, f1 = co.s[1].f;
            const bool down_supported =
                down_codebook_fp8 ? (w.eff.q && w.eff.s && kMoeFmts[f1].served)
                                  : kMoeFmts[f1].served8 != nullptr;
            if (!pair || !c.expert_rot || !kMoeFmts[f0].served8 || !down_supported || c.calib ||
                clamp_codebook) {
                fprintf(stderr, "radiance: layer %d: int8 activations meet rotated experts (int8, "
                                "four-bit, or the codebook at E4M3 scales a 64 or 32 of K) through "
                                "rotated codes at one scale a 128 of K, outside calibration; these "
                                "are %s / %s%s%s\n", l,
                        kMoeFmts[f0].label(),
                        kMoeFmts[f1].label(),
                        pair ? "" : ", and the gated product's int8 pair is not that",
                        clamp_codebook ? ", and a W5NL or W6NL down projection is served unclamped only"
                                       : "");
                return RAD_E_UNSUPPORTED;
            }
        }
    }
    const int  sh_row = ep ? RAD_SHARD_NONE : RAD_SHARD_ROW;
    const int  sh_col = ep ? RAD_SHARD_NONE : RAD_SHARD_COL;
    const int  n_parts = ep ? 0 : (int)gu;
    /* The scale grid: one per 128x128 tile for E4M3, one per row per 128 of K for 4-bit (per 32
     * for MXFP4). `sdiv` is how many weight rows or columns one scale covers along the split
     * dimension. */
    const bool rowscale = c.expert_w4 || c.expert_mx || c.expert_i8 || c.expert_iqr;
    const int64_t sdiv = rowscale ? 1 : RAD_SCALE_GROUP;
    /* The dtype string per projection selects the grouped GEMM; its layout hook then accepts the
     * experts' encoding or the kernel is not a candidate. Per cohort, since this is where two rates
     * become two GEMMs. */
    gu_trellis = !cohorts.empty();
    for (const Cohort& co : cohorts)
        if (co.s[0].f != 11) gu_trellis = false;   /* pass() runs the shared arm beside that GEMM */
    auto edtype_of = [&](const Cohort& co, int i) {
        const int f = co.s[i].f;
        return (i == 0 ? a8 : (a8 && !down_codebook_fp8)) ? kMoeFmts[f].served8
                                                          : kMoeFmts[f].served;
    };
    /* Formats served by the CPU tail: int8 rotated (fmt 10/10), IQR-V4 trellis gate_up (fmt 11)
     * over w4nl64 codebook down (fmt 5), and MXFP4 (fmt 8/8). One format a layer: every cohort
     * must be the same pair. */
    ct_fmt = -1;
    bool ct_mixed = false;
    int ct_trellis_cdt = -1;
    for (const Cohort& co : cohorts) {
        const int f = (co.s[0].f == 10 && co.s[1].f == 10) ? RAD_CPU_TAIL_FMT_INT8_GATED
                    : (co.s[0].f == 11 && co.s[1].f == 5)  ? RAD_CPU_TAIL_FMT_TRELLIS_GATED
                    : (co.s[0].f == 8 && co.s[1].f == 8)   ? RAD_CPU_TAIL_FMT_MXFP4_RELU2 : -2;
        if (ct_fmt != -1 && ct_fmt != f) ct_mixed = true;
        if (f == RAD_CPU_TAIL_FMT_TRELLIS_GATED) {
            const int cdt = (int)co.s[0].ef.cdt;
            if (ct_trellis_cdt != -1 && ct_trellis_cdt != cdt) ct_mixed = true;
            ct_trellis_cdt = cdt;
        }
        ct_fmt = ct_fmt == -1 ? f : ct_fmt == f ? f : -2;
    }
    if (ct_mixed) ct_fmt = -2;
    /* The MXFP4 form (NemoChonk's routed experts) takes the card's own E4M3 / E8M0 activation, not
     * an int8 one; its remaining conditions are with the others below, where the activation is
     * known. */
    ct_ok = (a8 || ct_fmt == RAD_CPU_TAIL_FMT_MXFP4_RELU2) && ct_fmt >= 0;
    /* This class's slice of each expert: gate and up rows [lo, hi), down columns [lo, hi), scale
     * planes the same in their own units. */
    auto span = [&](rad_weight h, int q, int64_t unit, int64_t s, int64_t co_w = 0) -> int {
        if (!split || !h) return RAD_OK;
        if (co_w > 0) {
            const int64_t lo = g.rank * co_w;
            return rad_weight_shard_span(b, h, lo / unit, (lo + co_w) / unit);
        }
        if (c.cyclic6) {
            const int64_t block = (g.rank - (s + l) % 6 + 6) % 6;
            if (block >= 5) return RAD_E_INVAL;
            return rad_weight_shard_span(b, h, block * RAD_SCALE_GROUP / unit,
                                         (block + 1) * RAD_SCALE_GROUP / unit);
        }
        return rad_weight_shard_span(b, h, qlo[q] / unit, qhi[q] / unit);
    };
    const bool rot = c.expert_rot != 0;
    if (act_bf16()) {
        /* ---- Plain bf16 experts: one table per projection of whole experts in expert order
         * (`moe_gemm`, expert e at entry e), so the two loops must not be merged. Each expert is
         * its own movement unit, and its container bytes are what the kernel reads, so the file
         * tier can serve it directly.
         *
         * GGUF-block experts (expert_ggml) take the same tables declared at their codes' dtype and
         * logical extents, every plane selected, and `moe_gemm_ggml` with the projection's type:
         * the kernel's layout hook packs the planes into llama.cpp's blocks at load. A block's
         * values run along K, so both projections' K must be whole blocks. */
        const bool gg = c.expert_ggml != 0;
        if (split || rot || c.expert_w4) {
            fprintf(stderr, "radiance: %s experts are whole on their rank (expert parallel, or "
                            "one rank) and unrotated; this configuration %s\n",
                    gg ? "GGUF-block" : "bf16",
                    split ? "slices every expert" : "rotates or packs them");
            return RAD_E_INVAL;
        }
        uint32_t edt[2] = { RAD_BF16, RAD_BF16 };
        if (gg) {
            const int64_t kk[2] = { g.n_embd, c.n_ff_exp };
            for (int i = 0; i < 2; ++i) {
                if (!ggml_ty[i] || ggml_blk[i] <= 0 || kk[i] % ggml_blk[i]) {
                    fprintf(stderr, "radiance: layer %d's %s experts are GGUF %s, whose blocks cover "
                                    "%lld of K, and K is %lld\n", l, i ? "down" : "gate_up",
                            ggml_ty[i] ? ggml_ty[i] : "?", (long long)ggml_blk[i], (long long)kk[i]);
                    return RAD_E_SHAPE;
                }
                edt[i] = ggml_codes_dtype(fenc[i]);
            }
        }
        for (int64_t e = 0; e < ne; ++e) {
            const int64_t parts[2] = { c.n_ff_exp, c.n_ff_exp };   /* gate, up (up alone: one) */
            w_gu[(size_t)e] = decl_w_n(b, nm.f("blk.%d.ffn_gate_up_exps.%lld.weight", l,
                                               gid(e)),
                                       edt[0], {gu * c.n_ff_exp, g.n_embd}, RAD_ACCESS_CONDITIONAL,
                                       sh_row, grp_expert_slot(l, (int)e, 0), 0, parts, n_parts);
            if (!w_gu[(size_t)e]) return RAD_E_INVAL;
        }
        for (int64_t e = 0; e < ne; ++e) {
            w_dn[(size_t)e] = decl_w(b, nm.f("blk.%d.ffn_down_exps.%lld.weight", l,
                                             gid(e)),
                                     edt[1], {g.n_embd, c.n_ff_exp}, RAD_ACCESS_CONDITIONAL,
                                     sh_col, grp_expert_slot(l, (int)e, 1));
            if (!w_dn[(size_t)e]) return RAD_E_INVAL;
        }
        /* Row orders as for the quantised GEMMs (see `a_order` below): gate_up gathers token rows,
         * down reads sorted rows. */
        auto grouped = [&](int i, int64_t N, int64_t K, const char* order, rad_weight* tab) {
            if (!gg)
                return rad_decl_op(b, "moe_gemm",
                                   RAD_PARAMS(RAD_RANGE("M", 1, c.rows), RAD_INT("N", N),
                                              RAD_INT("K", K), RAD_INT("n_expert", ne),
                                              RAD_INT("top_k", c.top_k), RAD_STR("a_order", order),
                                              RAD_STR("dtype", "bf16")),
                                   tab, (int)ne);
            return rad_decl_op(b, "moe_gemm_ggml",
                               RAD_PARAMS(RAD_RANGE("M", 1, c.rows), RAD_INT("N", N),
                                          RAD_INT("K", K), RAD_INT("n_expert", ne),
                                          RAD_INT("top_k", c.top_k), RAD_STR("a_order", order),
                                          RAD_STR("type", ggml_ty[i]), RAD_STR("dtype", "bf16")),
                               tab, (int)ne);
        };
        op_gu = rw(b, grouped(0, gu * c.n_ff_exp, g.n_embd, "token", w_gu.data()),
                   {w.h.x, w.sorted, w.eoff}, {w.egu});
        /* silu(gate) * up into the bf16 plane the down GEMM reads, regardless of the trunk's format
         * (rad_linear.h: GateQuant). */
        Geom gx = g;
        gx.w_bf16 = true;
        if (c.situ_gate_cap > 0) gq_exp.situ_beta = c.situ_gate_cap;
        if (c.situ_up_cap > 0) gq_exp.situ_linear_beta = c.situ_up_cap;
        gq_exp.relu2_round = c.relu2_round != 0;
        RAD_ARCH_TRY(gq_exp.declare(b, gx, w.egu, w.eff, c.n_ff_exp, gact, c.rows * c.top_k,
                                    true, false, act_limit, c.swiglu_step != 0,
                                    c.swiglu_alpha));
        op_dn = rw(b, grouped(1, g.n_embd, c.n_ff_exp, "sorted", w_dn.data()),
                   {w.eff.x, w.sorted, w.eoff}, {w.edn});
        if (!op_gu || !op_dn) return RAD_E_INVAL;
    } else {
    /* ---- the runs: each cohort's experts, in its own window of the routing counts, and within it
     * by class (entry j / ncls of class j % ncls). Declared cohort by cohort, class by class, so a
     * (cohort, class) run is consecutive handles -- RAD_WTAB(first, count) with `first` at the
     * cohort's place base + class. These loops must not be merged. */
    for (const Cohort& co : cohorts)
        for (int q = 0; q < ncls; ++q)
            for (int64_t j = q; j < co.len; j += ncls) {
                const int64_t s = co.base + j;
                if (!local_expert(s)) continue;
                const int64_t e = reg[(size_t)s];
                const int64_t ew = co.w_local > 0 ? co.w_local : wq[q];
                const int64_t parts[2] = { ew, ew };
                rad_weight& h = w_gu[(size_t)s];
                h = decl_view(b, nm.f("blk.%d.ffn_gate_up_exps.%lld.weight", l,
                                      gid(e)),
                              nullptr, co.s[0].ef.cplanes, co.s[0].ef.cdt, {gu * ew, g.n_embd},
                              RAD_ACCESS_CONDITIONAL, sh_row, grp_expert_slot(l, (int)s, 0),
                              parts, n_parts);
                if (!h) return RAD_E_INVAL;
                RAD_ARCH_TRY(span(h, q, 1, s, co.w_local));
            }
    for (const Cohort& co : cohorts)
        for (int q = 0; q < ncls; ++q)
            for (int64_t j = q; j < co.len; j += ncls) {
                const int64_t s = co.base + j;
                if (!local_expert(s)) continue;
                const int64_t e = reg[(size_t)s];
                const EFmt& ef = co.s[0].ef;
                const int64_t ew = co.w_local > 0 ? co.w_local : wq[q];
                const int64_t parts[2] = { ew / sdiv, ew / sdiv };
                rad_weight& h = w_gus[(size_t)s];
                h = decl_view(b, nm.f("blk.%d.ffn_gate_up_exps.%lld.scale", l,
                                      gid(e)),
                              nm.f("blk.%d.ffn_gate_up_exps.%lld.weight", l,
                                   gid(e)),
                              ef.splanes, ef.sdt,
                              {rowscale ? gu * ew : scale_groups(gu * ew),
                               rowscale ? g.n_embd / ef.sgk : scale_groups(g.n_embd)},
                              RAD_ACCESS_CONDITIONAL, sh_row, grp_expert_slot(l, (int)s, 0),
                              parts, n_parts);
                if (!h) return RAD_E_INVAL;
                RAD_ARCH_TRY(span(h, q, sdiv, s, co.w_local));
            }
    for (const Cohort& co : cohorts)
        for (int q = 0; q < ncls; ++q)
            for (int64_t j = q; j < co.len; j += ncls) {
                const int64_t s = co.base + j;
                if (!local_expert(s)) continue;
                const int64_t e = reg[(size_t)s];
                const EFmt& ef = co.s[1].ef;
                const int64_t ew = co.w_local > 0 ? co.w_local : wq[q];
                rad_weight& h = w_dn[(size_t)s];
                h = decl_view(b, nm.f("blk.%d.ffn_down_exps.%lld.weight", l,
                                      gid(e)),
                              nullptr, ef.cplanes, ef.cdt, {g.n_embd, ew},
                              RAD_ACCESS_CONDITIONAL, sh_col, grp_expert_slot(l, (int)s, 1));
                if (!h) return RAD_E_INVAL;
                RAD_ARCH_TRY(span(h, q, 1, s, co.w_local));
            }
    for (const Cohort& co : cohorts)
        for (int q = 0; q < ncls; ++q)
            for (int64_t j = q; j < co.len; j += ncls) {
                const int64_t s = co.base + j;
                if (!local_expert(s)) continue;
                const int64_t e = reg[(size_t)s];
                const EFmt& ef = co.s[1].ef;
                const int64_t ew = co.w_local > 0 ? co.w_local : wq[q];
                rad_weight& h = w_dns[(size_t)s];
                h = decl_view(b, nm.f("blk.%d.ffn_down_exps.%lld.scale", l,
                                      gid(e)),
                              nm.f("blk.%d.ffn_down_exps.%lld.weight", l,
                                   gid(e)),
                              ef.splanes, ef.sdt,
                              {rowscale ? g.n_embd : scale_groups(g.n_embd), ew / ef.sgk},
                              RAD_ACCESS_CONDITIONAL, sh_col, grp_expert_slot(l, (int)s, 1));
                if (!h) return RAD_E_INVAL;
                RAD_ARCH_TRY(span(h, q, ef.sgk, s, co.w_local));
            }

    /* ---- the two grouped GEMMs. `M` is a pass's token count, not the sorted row count: kernels
     * read the row count from `y`, and the scratch hook and operand descriptions size from `M`.
     *
     * `a_order` differs between them. gate_up reads the normed input, one row per token, so sorted
     * row i gathers `a[sorted_tok[i] / top_k]`. down reads the gated quantiser's output, already
     * one row per (token, slot) in sorted order, so row i is row i. Gathering there too would give
     * every slot the first slot's intermediate (at decode, all top_k experts read slot 0), and a
     * reference that made the same mistake would agree; the parameter states which order is
     * meant. */
    /* The routed arm's rotated copy of the input. Not in place: the shared expert also reads
     * `w.h.q` with an unrotated weight (see Config::expert_rot). Declared just before its one
     * consumer so graph and issue order agree. */
    gin_q = w.h.q;
    gin_s = w.h.s;
    gin_g = w.h.group;
    if (a8 && w.h.q8_fed && w.h.q8_rot) {
        /* The trunk's own rotated int8 codes, at its group: no second quantiser. */
        gin_q = w.h.q8;
        gin_s = w.h.s8;
        gin_g = w.h.g8;
    } else if (rot) {
        if (a8 ? !(w.hr.q8 && w.hr.s8 && w.hr.q8_fed && w.hr.q8_rot) : !(w.hr.q && w.hr.s)) {
            fprintf(stderr, "radiance: rotated experts need the `hr` (q, scale) pair on the wire%s; "
                            "the architecture declares the buffers\n",
                    a8 ? ", int8 and fed" : "");
            return RAD_E_INVAL;
        }
        gin_q = w.hr.cq();
        gin_s = w.hr.cs();
        gin_g = w.hr.cg();
        if (!hr_in) {
            op_hq = rw(b, RAD_OP(b, a8 ? "had_quant_act_i8g" : "had_quant_act_fp8",
                          RAD_PARAMS(RAD_RANGE("M", 1, c.rows), RAD_INT("n", g.n_embd),
                                     RAD_INT("group", gin_g), RAD_STR("dtype", g.dtype)),
                          RAD_NOWEIGHTS),
                      {w.h.x}, {gin_q, gin_s});
            if (!op_hq) return RAD_E_UNSUPPORTED;
        }
    }
    if (!gin_q || !gin_s || g.n_embd % gin_g) return RAD_E_INVAL;
    if (c.quantize_expert_input && c.expert_mx) {
        if (rot || a8 || !w.h.ue8m0) return RAD_E_INVAL;
        op_hq = decl_trunk_quant(b, c.rows, g.n_embd, w.h);
        if (!op_hq) return RAD_E_UNSUPPORTED;
    }
    /* An E4M3 activation at another group than 128 (MXFP8's 32) is read by the MXFP4 GEMM alone,
     * which takes `a_group` 32 (libr4d's moe_gemm_mxfp4a8); the down projection's input likewise. */
    const int64_t dn_g = (a8 && !down_codebook_fp8) ? (int64_t)RAD_SCALE_GROUP : w.eff.group;
    for (const Cohort& co : cohorts) {
        if ((!a8 && gin_g != RAD_SCALE_GROUP && co.s[0].f != 8) ||
            (dn_g != RAD_SCALE_GROUP && co.s[1].f != 8) ||
            (c.calib && !calib_bf16() && (gin_g != RAD_SCALE_GROUP || dn_g != RAD_SCALE_GROUP))) {
            fprintf(stderr, "radiance: layer %d's routed activations are quantised at one scale a "
                            "%lld (gate_up) and %lld (down) of K, which only MXFP4 experts read, "
                            "outside calibration\n", l, (long long)gin_g, (long long)dn_g);
            return RAD_E_UNSUPPORTED;
        }
    }
    /* A cohort's table operands, in the order its op names them: class 0's codes then scales, then
     * class 1's (`w`, `w_scale`, `w_odd`, `w_odd_scale`), or at four classes classes 0 to 3. */
    auto tables = [&](const Cohort& co, const std::vector<rad_weight>& wc,
                      const std::vector<rad_weight>& ws) {
        std::vector<rad_weight> tab;
        tab.reserve((size_t)co.len * 2);
        for (int q = 0; q < ncls; ++q) {
            for (int64_t j = q; j < co.len; j += ncls)
                if (local_expert(co.base + j)) tab.push_back(wc[(size_t)(co.base + j)]);
            for (int64_t j = q; j < co.len; j += ncls)
                if (local_expert(co.base + j)) tab.push_back(ws[(size_t)(co.base + j)]);
        }
        return tab;
    };
    /* When the engine is deterministic, ask the IQR kernel for the one-token accumulation at
     * every decode length (moe_iqr_launch's dot_wide). Absent, the fast forms stay, and a schema
     * dump (which is not an engine) declares the op it always has. An `optional` probe returns
     * RAD_NULL_HANDLE, leaving no miss, when no device kernel takes the encoding or backend. */
    auto decl_q = [&](const char* op, const RadParam* p, int n,
                      const std::vector<rad_weight>& tab, bool optional = false,
                      bool no_zero_tail = false) {
        std::vector<RadParam> ps(p, p + n);
        if (rad_deterministic_on()) ps.push_back(RAD_INT("dot_wide", 1));
        if (no_zero_tail) ps.push_back(RAD_INT("no_zero_tail", 1));
        return optional
            ? rad_decl_op_optional(b, op, ps.data(), (int)ps.size(), tab.data(), (int)tab.size())
            : rad_decl_op(b, op, ps.data(), (int)ps.size(), tab.data(), (int)tab.size());
    };
    /* Under expert parallelism, dropped peer-expert rows [eoff[n_expert], T) are never read by
     * moe_gather / ar_gather_* (negative indices are skipped) or by relu2_clamped_quant_fp8 when
     * active_rows caps it at eoff[n_expert]. Skipping the MXFP4 tail zero-fill avoids writing
     * those unused rows. */
    const bool ep_no_tail = c.n_expert < c.n_expert_all && cohorts.size() == 1 && prot.empty() &&
                            !c.calib && !c.calib_exp_hook.fn && ncls == 2 && !c.cyclic6;
    const bool gq_skips_tail =
        ep_no_tail && c.ungated && act_limit > 0 && !rot && !w.eff.q8_fed && w.eff.ue8m0 &&
        w.eff.cg() == 32 && (c.n_ff_exp & 31) == 0 && !gq_exp.silu_only &&
        rad_op_declared(b, "relu2_clamped_quant_fp8");
    /* One GEMM a projection a cohort, over that cohort's window of the routing counts: `n_expert` is
     * the window's length and the issue passes its slice of `w.eoff` (as the protected experts' pair
     * does). With one cohort this is the layer as it was, one launch a projection over all of it. */
    for (Cohort& co : cohorts) {
        /* The gate_up output is two parts (gate, up) of the widest class's width. A narrower class
         * fills each part's leading columns and zeros the rest, so the gated quantiser reads one
         * layout and the zeros past the width are never read by that class's down projection. */
        const std::vector<rad_weight> tab = tables(co, w_gu, w_gus);
        const char* const dtype = edtype_of(co, 0);
        if (!dtype) {
            char en[256];
            rad_enc_format(&co.s[0].enc, en, sizeof en);
            fprintf(stderr, "radiance: layer %d's %s gate_up experts have no row against this "
                            "layer's activations\n", l, en);
            return RAD_E_UNSUPPORTED;
        }
        /* `a_group` is stated to the int8 rows alone: last, and cut off otherwise, so an E4M3
         * graph is the one it was. */
        const RadParam p4[] = { RAD_RANGE("M", 1, c.rows), RAD_INT("N", gu * wq[0]),
                                RAD_INT("K", g.n_embd), RAD_INT("n_expert", co.len),
                                RAD_INT("top_k", c.top_k), RAD_INT("group", RAD_SCALE_GROUP),
                                RAD_STR("a_order", "token"), RAD_STR("dtype", dtype),
                                RAD_INT("N_1", gu * wq[1]), RAD_INT("K_1", g.n_embd),
                                RAD_INT("N_2", gu * wq[2]), RAD_INT("K_2", g.n_embd),
                                RAD_INT("N_3", gu * wq[3]), RAD_INT("K_3", g.n_embd),
                                RAD_INT("parts", gu), RAD_INT("a_group", gin_g) };
        const int64_t w0 = co.w_local > 0 ? co.w_local : wq[0];
        const int64_t w1 = co.w_local > 0 ? co.w_local : wq[1];
        const bool is_last_co = (&co == &cohorts.back());
        const RadParam p2[] = { RAD_RANGE("M", 1, c.rows), RAD_INT("N", gu * w0),
                                RAD_INT("K", g.n_embd), RAD_INT("n_expert", co.len),
                                RAD_INT("top_k", c.top_k), RAD_INT("group", RAD_SCALE_GROUP),
                                RAD_STR("a_order", "token"), RAD_STR("dtype", dtype),
                                RAD_INT("N_odd", gu * w1), RAD_INT("K_odd", g.n_embd),
                                RAD_INT("parts", gu), RAD_INT("a_group", gin_g) };
        const int cut = a8 || gin_g != RAD_SCALE_GROUP ? 0 : 1;
        rad_op h = c.cyclic6
            ? rad_decl_op(b, "moe_gemm_q_sparse6",
                RAD_PARAMS(RAD_RANGE("M", 1, c.rows), RAD_INT("N", gu * w0),
                           RAD_INT("K", g.n_embd), RAD_INT("n_expert", n_reg),
                           RAD_INT("top_k", c.top_k), RAD_INT("group", RAD_SCALE_GROUP),
                           RAD_STR("a_order", "token"), RAD_STR("dtype", dtype),
                           RAD_INT("parts", gu), RAD_INT("a_group", gin_g),
                           RAD_INT("skip_mod6", skip_mod6)), tab.data(), (int)tab.size())
            : ncls == 4
            ? decl_q("moe_gemm_q_mod4", p4, (int)(sizeof p4 / sizeof *p4) - cut, tab)
            : decl_q("moe_gemm_q", p2, (int)(sizeof p2 / sizeof *p2) - cut, tab, false,
                     (gq_skips_tail || !is_last_co) && co.s[0].f == 8);
        co.op[0] = rw(b, h, {gin_q, gin_s, w.sorted, w.eoff}, {w.egu});
    }
    op_gu = cohorts.empty() ? 0 : cohorts[0].op[0];
    /* The down projection's input can be rotated in place: `w.eff` is read only by the down GEMM,
     * which takes the codes alone (no bf16 product is written), so the gated quantiser resolves to
     * the rotated op at no extra launch. */
    gq_exp.fuse_clamped = c.swiglu_quant != 0;
    /* Gate_up and down are separate GEMMs. A trellis gate uses int8 input while a codebook (W5NL,
     * W6NL) down reads rotated E4M3: select the latter pair only for the gated intermediate. */
    ActQ down_eff = w.eff;
    if (down_codebook_fp8) down_eff.q8_fed = down_eff.q8_rot = false;
    if (c.situ_gate_cap > 0) gq_exp.situ_beta = c.situ_gate_cap;
    if (c.situ_up_cap > 0) gq_exp.situ_linear_beta = c.situ_up_cap;
    Geom gx = g;
    gx.w_bf16 = false;
    gq_exp.relu2_round = c.relu2_round != 0;
    if (c.n_expert < c.n_expert_all) {
        gq_exp.active_rows_buf = w.eoff;
        gq_exp.active_rows_off = c.n_expert;
    }
    RAD_ARCH_TRY(gq_exp.declare(b, gx, w.egu, down_eff, c.n_ff_exp, gact, c.rows * c.top_k,
                                c.calib && calib_bf16(), rot && (!a8 || down_codebook_fp8),
                                act_limit, c.swiglu_step != 0, c.swiglu_alpha));
    if (gq_skips_tail && cohorts[0].s[0].f == 8 && !gq_exp.clamped_fp8) return RAD_E_STATE;
    /* Fused routed gate_up + SiLU + FWHT-128 + int8 quantisation (moe_gemm_q_gated) when a single
     * two-class i8a8h cohort has no bias, no clamps, no protected experts, and 128-aligned width.
     * Eliminates the intermediate bf16 plane write/read and the gated_had_quant_i8g launch; unfused
     * op_gu + gq_exp stay declared for fallback (CPU tail, ckpt_cut split, or non-supporting lib).
     * The kernel reads plain rotated int8 only (fmt 10: codes + a bf16 scale a group): the IQR
     * trellis form (fmt 11) also says "i8a8h" but no layout hook of the fused op reads it, and
     * rad_op_declared() only knows that a library registers the op, so the encoding is tested here. */
    if (cohorts.size() == 1 && cohorts[0].len >= 2 && cohorts[0].s[0].f == 10 && ncls == 2 &&
        !c.cyclic6 && prot.empty() && gu == 2 &&
        !src.experts_gate_up_bias && !down_codebook_fp8 && a8 && rot && dn_g == RAD_SCALE_GROUP &&
        (wq[0] % RAD_SCALE_GROUP) == 0 && (wq[1] % RAD_SCALE_GROUP) == 0 &&
        !std::strcmp(gact, "silu") && c.swiglu_limit == 0.0 && c.swiglu_step == 0 &&
        c.swiglu_alpha == 0.0 && c.situ_gate_cap == 0.0 && c.situ_up_cap == 0.0 &&
        !c.calib && rad_op_declared(b, "moe_gemm_q_gated")) {
        const Cohort& co = cohorts[0];
        const char* const dtype = edtype_of(co, 0);
        if (dtype && !std::strcmp(dtype, "i8a8h")) {
            const std::vector<rad_weight> tab = tables(co, w_gu, w_gus);
            const RadParam pg[] = { RAD_RANGE("M", 1, c.rows), RAD_INT("N", gu * wq[0]),
                                    RAD_INT("K", g.n_embd), RAD_INT("n_expert", co.len),
                                    RAD_INT("top_k", c.top_k), RAD_INT("group", RAD_SCALE_GROUP),
                                    RAD_STR("a_order", "token"), RAD_STR("dtype", dtype),
                                    RAD_INT("N_odd", gu * wq[1]), RAD_INT("K_odd", g.n_embd),
                                    RAD_INT("parts", gu), RAD_INT("a_group", gin_g) };
            rad_op hg = decl_q("moe_gemm_q_gated", pg, (int)(sizeof pg / sizeof *pg), tab, true);
            if (hg) op_gu_gated = rw(b, hg, {gin_q, gin_s, w.sorted, w.eoff},
                                     {down_eff.cq(), down_eff.cs()});
        }
    }
    /* Fused routed MXFP4 w1 + clamped relu^2 + per-32 UE8M0 FP8 quantisation (moe_gemm_q_relu2_fp8)
     * when a single two-class MXFP4 cohort is ungated with no bias, no protected experts, and
     * 32-aligned width. Eliminates the intermediate bf16 plane and relu2_clamped_quant_fp8 launch
     * across both decode and prefill; unfused op_gu + gq_exp stay declared for fallback. */
    if (!cohorts.empty() && ncls == 2 &&
        !c.cyclic6 && prot.empty() && gu == 1 && !src.experts_gate_up_bias && !a8 && !rot &&
        down_eff.q && down_eff.s && !down_eff.q8_fed && down_eff.group == 32 && down_eff.ue8m0 &&
        !gq_exp.silu_only && (wq[0] % 32) == 0 && (wq[1] % 32) == 0 &&
        (g.n_embd % RAD_SCALE_GROUP) == 0 && !std::strcmp(gact, "relu2") && act_limit > 0.0 &&
        c.swiglu_limit == 0.0 && c.swiglu_step == 0 && c.swiglu_alpha == 0.0 &&
        c.situ_gate_cap == 0.0 && c.situ_up_cap == 0.0 && !c.calib && !c.calib_exp_hook.fn &&
        rad_op_declared(b, "moe_gemm_q_relu2_fp8")) {
        bool all_r2 = true;
        for (Cohort& co : cohorts) {
            if (co.len < 2 || co.s[0].f != 8) { all_r2 = false; break; }
            const char* const dtype = edtype_of(co, 0);
            if (!dtype || std::strcmp(dtype, "mxfp4a8") != 0) { all_r2 = false; break; }
            const int64_t w0 = co.w_local > 0 ? co.w_local : wq[0];
            const int64_t w1 = co.w_local > 0 ? co.w_local : wq[1];
            const bool is_last_co = (&co == &cohorts.back());
            const std::vector<rad_weight> tab = tables(co, w_gu, w_gus);
            const RadParam pr[] = { RAD_RANGE("M", 1, c.rows), RAD_INT("N", w0),
                                    RAD_INT("K", g.n_embd), RAD_INT("n_expert", co.len),
                                    RAD_INT("top_k", c.top_k), RAD_INT("group", RAD_SCALE_GROUP),
                                    RAD_STR("a_order", "token"), RAD_STR("dtype", dtype),
                                    RAD_INT("N_odd", w1), RAD_INT("K_odd", g.n_embd),
                                    RAD_INT("parts", 1), RAD_INT("a_group", gin_g),
                                    RAD_F64("limit", act_limit),
                                    RAD_INT("round", c.relu2_round ? 1 : 0),
                                    RAD_INT("out_group", 32), RAD_INT("ue8m0", 1) };
            rad_op hr = decl_q("moe_gemm_q_relu2_fp8", pr, (int)(sizeof pr / sizeof *pr), tab,
                               true, ep_no_tail || !is_last_co);
            if (hr) {
                co.op_gu_relu2_fp8 = rw(b, hr, {gin_q, gin_s, w.sorted, w.eoff},
                                        {down_eff.cq(), down_eff.cs()});
            }
            if (!co.op_gu_relu2_fp8) all_r2 = false;
        }
        if (all_r2) op_gu_relu2_fp8 = cohorts[0].op_gu_relu2_fp8;
    }
    for (Cohort& co : cohorts) {
        const std::vector<rad_weight> tab = tables(co, w_dn, w_dns);
        const char* const dtype = edtype_of(co, 1);
        if (!dtype) {
            char en[256];
            rad_enc_format(&co.s[1].enc, en, sizeof en);
            fprintf(stderr, "radiance: layer %d's %s down experts have no row against the gated "
                            "product this layer writes\n", l, en);
            return RAD_E_UNSUPPORTED;
        }
        const RadParam p4[] = { RAD_RANGE("M", 1, c.rows), RAD_INT("N", g.n_embd),
                                RAD_INT("K", wq[0]), RAD_INT("n_expert", co.len),
                                RAD_INT("top_k", c.top_k), RAD_INT("group", RAD_SCALE_GROUP),
                                RAD_STR("a_order", "sorted"), RAD_STR("dtype", dtype),
                                RAD_INT("N_1", g.n_embd), RAD_INT("K_1", wq[1]),
                                RAD_INT("N_2", g.n_embd), RAD_INT("K_2", wq[2]),
                                RAD_INT("N_3", g.n_embd), RAD_INT("K_3", wq[3]),
                                RAD_INT("parts", 1), RAD_INT("a_group", dn_g) };
        const int64_t w0 = co.w_local > 0 ? co.w_local : wq[0];
        const int64_t w1 = co.w_local > 0 ? co.w_local : wq[1];
        const bool is_last_co = (&co == &cohorts.back());
        const RadParam p2[] = { RAD_RANGE("M", 1, c.rows), RAD_INT("N", g.n_embd),
                                RAD_INT("K", w0), RAD_INT("n_expert", co.len),
                                RAD_INT("top_k", c.top_k), RAD_INT("group", RAD_SCALE_GROUP),
                                RAD_STR("a_order", "sorted"), RAD_STR("dtype", dtype),
                                RAD_INT("N_odd", g.n_embd), RAD_INT("K_odd", w1),
                                RAD_INT("parts", 1), RAD_INT("a_group", dn_g) };
        const int cut = (a8 && !down_codebook_fp8) || dn_g != RAD_SCALE_GROUP ? 0 : 1;
        rad_op h = c.cyclic6
            ? rad_decl_op(b, "moe_gemm_q_sparse6",
                RAD_PARAMS(RAD_RANGE("M", 1, c.rows), RAD_INT("N", g.n_embd),
                           RAD_INT("K", w0), RAD_INT("n_expert", n_reg),
                           RAD_INT("top_k", c.top_k), RAD_INT("group", RAD_SCALE_GROUP),
                           RAD_STR("a_order", "sorted"), RAD_STR("dtype", dtype),
                           RAD_INT("parts", 1), RAD_INT("a_group", dn_g),
                           RAD_INT("skip_mod6", skip_mod6)), tab.data(), (int)tab.size())
            : ncls == 4
            ? decl_q("moe_gemm_q_mod4", p4, (int)(sizeof p4 / sizeof *p4) - cut, tab)
            : decl_q("moe_gemm_q", p2, (int)(sizeof p2 / sizeof *p2) - cut, tab, false,
                     (ep_no_tail || !is_last_co) && co.s[1].f == 8);
        co.op[1] = rw(b, h, {down_eff.cq(), down_eff.cs(), w.sorted, w.eoff}, {w.edn});
        if (co.s[1].f == 11 && w0 < c.n_ff_exp && co.w_local > 0) {
            if (gu != 1) {
                fprintf(stderr, "radiance: layer %d: gated trellis experts of two widths have no "
                                "activation layout\n", l);
                return RAD_E_UNSUPPORTED;
            }
            co.view = w0;
            co.view_s = w0 / dn_g;
        }
    }
    op_dn = cohorts.empty() ? 0 : cohorts[0].op[1];
    /* ---- The protected experts' own GEMM pair. Their weights belong to the layer group, not to
     * expert slots: each container expert unit has a fixed size and these are four times larger, so
     * they are static and resident with the router. One run per projection, a table of
     * `prot.size()`; the GEMMs take the trailing offsets, the rows the quantised down GEMM left
     * zero.
     *
     * When every rank holds a slice of every expert, it holds a slice of these too. A bf16 expert
     * has no scale blocks, so the slice is even where possible (rank r takes intermediate units
     * [r*w, (r+1)*w)), and the all-reduce sums the partials as for the other experts. */
    if (!prot.empty()) {
        const int64_t np = (int64_t)prot.size();
        int64_t wp = c.n_ff_exp;
        const int pparts = !ep && g.world > 1 ? (int)gu : 0;
        /* This rank's range within one plain expert, in model numbering; `phi` 0 is the even split,
         * which the loader divides itself. */
        int64_t plo = 0, phi = 0;
        if (split) {
            /* The expert's whole width: `n_ff_all` (the max of `ff_hi` is the whole width only at
             * two ranks). A plain expert has no scale blocks, so the unit is the GEMM's 64-wide
             * output tile. */
            const int64_t full = g.n_ff_all > 0 ? g.n_ff_all
                                                : (c.ff_hi[0] > c.ff_hi[1] ? c.ff_hi[0]
                                                                          : c.ff_hi[1]);
            /* One slice per rank, possibly uneven in whole 64-wide tiles: 640 columns are ten
             * tiles, which four ranks take as 3, 3, 2, 2 (lower ranks take the extra). Each tile
             * has one owner and the all-reduce sums the partials. An evenly divisible width uses
             * the plain even split with no span. */
            if (full % g.world == 0 && (full / g.world) % 64 == 0) {
                wp = full / g.world;
            } else if (full % 64 || full / 64 < g.world) {
                fprintf(stderr, "radiance: layer %d's plain experts are %lld wide, which %d ranks "
                                "cannot share in 64-wide tiles\n", l, (long long)full, g.world);
                return RAD_E_INVAL;
            } else {
                const int64_t nt = full / 64, base = nt / g.world, extra = nt % g.world;
                const int64_t t0 = (int64_t)g.rank * base + std::min<int64_t>(g.rank, extra);
                const int64_t t1 = t0 + base + ((int64_t)g.rank < extra ? 1 : 0);
                plo = t0 * 64;
                phi = t1 * 64;
                wp  = phi - plo;
            }
        }
        w_pgu.assign((size_t)np, 0);
        w_pdn.assign((size_t)np, 0);
        for (int64_t j = 0; j < np; ++j) {
            const int64_t parts[2] = { wp, wp };
            w_pgu[(size_t)j] = decl_w_n(b, nm.f("blk.%d.ffn_gate_up_exps.%lld.weight", l,
                                                gid(prot[(size_t)j])),
                                        RAD_BF16, {gu * wp, g.n_embd}, RAD_ACCESS_PER_TOKEN,
                                        sh_row, grp_layer(l), 0, parts, pparts);
            if (!w_pgu[(size_t)j]) return RAD_E_INVAL;
            if (phi > 0) RAD_ARCH_TRY(rad_weight_shard_span(b, w_pgu[(size_t)j], plo, phi));
        }
        for (int64_t j = 0; j < np; ++j) {
            w_pdn[(size_t)j] = decl_w(b, nm.f("blk.%d.ffn_down_exps.%lld.weight", l,
                                              gid(prot[(size_t)j])),
                                      RAD_BF16, {g.n_embd, wp}, RAD_ACCESS_PER_TOKEN, sh_col,
                                      grp_layer(l));
            if (!w_pdn[(size_t)j]) return RAD_E_INVAL;
            if (phi > 0) RAD_ARCH_TRY(rad_weight_shard_span(b, w_pdn[(size_t)j], plo, phi));
        }
        /* The gate_up and gate outputs, bf16, one sorted row each; regular experts' rows are
         * unused. */
        b_pgu = decl_b(b, nm.f("blk.%d.moe_prot_gu", l), RAD_BF16, {c.rows * c.top_k, gu * wp});
        pff.x = decl_b(b, nm.f("blk.%d.moe_prot_ff", l), RAD_BF16, {c.rows * c.top_k, wp});
        if (!b_pgu || !pff.x) return RAD_E_INVAL;
        op_pgu = rw(b, rad_decl_op(b, "moe_gemm",
                           RAD_PARAMS(RAD_RANGE("M", 1, c.rows), RAD_INT("N", gu * wp),
                                      RAD_INT("K", g.n_embd), RAD_INT("n_expert", np),
                                      RAD_INT("top_k", c.top_k), RAD_STR("a_order", "token"),
                                      RAD_STR("dtype", "bf16")),
                           w_pgu.data(), (int)np),
                    {w.h.x, w.sorted, w.eoff}, {b_pgu});
        Geom gx = g;
        gx.w_bf16 = true;
        if (c.situ_gate_cap > 0) gq_prot.situ_beta = c.situ_gate_cap;
        if (c.situ_up_cap > 0) gq_prot.situ_linear_beta = c.situ_up_cap;
        gq_prot.relu2_round = c.relu2_round != 0;
        RAD_ARCH_TRY(gq_prot.declare(b, gx, b_pgu, pff, wp, gact, c.rows * c.top_k, true,
                                     false, act_limit, c.swiglu_step != 0, c.swiglu_alpha));
        op_pdn = rw(b, rad_decl_op(b, "moe_gemm",
                           RAD_PARAMS(RAD_RANGE("M", 1, c.rows), RAD_INT("N", g.n_embd),
                                      RAD_INT("K", wp), RAD_INT("n_expert", np),
                                      RAD_INT("top_k", c.top_k), RAD_STR("a_order", "sorted"),
                                      RAD_STR("dtype", "bf16")),
                           w_pdn.data(), (int)np),
                    {pff.x, w.sorted, w.eoff}, {w.edn});
        if (!op_pgu || !op_pdn) return RAD_E_INVAL;
    }
    }
    /* ---- the calibration tap, declared after the routed arm. Its PERSIST buffers would not be
     * aliased anyway, but declaration order is the buffer plan, so keep it last. */
    if (c.calib) {
        /* A rank holding a slice of each expert sees a slice of K, and the packer needs the full
         * Hessian, so calibration runs without expert slicing. */
        if (split) {
            fprintf(stderr, "radiance: calibration runs at one rank; this rank holds a slice of "
                            "every expert's width, and its Hessians would be of the slice\n");
            return RAD_E_INVAL;
        }
        if (!c.calib_out_dir()) {
            fprintf(stderr, "radiance: calibration is configured but neither --calib-dir nor "
                            "RADIANCE_CALIB_DIR is set; there is nowhere to write the Hessians\n");
            return RAD_E_INVAL;
        }
        /* Both K must be multiples of 128 (as `expert_rot` also requires). gram_accum needs only a
         * multiple of four, but 128 keeps each 64-wide output tile inside one scale group. */
        if (!act_bf16() && ((g.n_embd % RAD_SCALE_GROUP) || (c.n_ff_exp % RAD_SCALE_GROUP)))
            return RAD_E_SHAPE;
        gram_gu_stem = nm.f("blk.%d.ffn_gate_up_exps", l);
        gram_dn_stem = nm.f("blk.%d.ffn_down_exps", l);
        b_gram_gu = decl_b(b, nm.f("blk.%d.gram_gu", l), RAD_F32, {g.n_embd, g.n_embd},
                           RAD_BUF_PERSIST);
        b_gram_dn = decl_b(b, nm.f("blk.%d.gram_dn", l), RAD_F32, {c.n_ff_exp, c.n_ff_exp},
                           RAD_BUF_PERSIST);
        /* bf16 experts read the model's activation and the tap sums that; quantised ones read
         * codes, rotated when the plane is; the files record which. */
        gram_domain = rot ? (uint32_t)RAD_SCALE_GROUP : 0u;
        if (calib_bf16()) {
            op_gram_gu = rw(b, RAD_OP(b, "gram_accum",
                               RAD_PARAMS(RAD_RANGE("M", 1, c.rows), RAD_INT("n", g.n_embd),
                                          RAD_INT("group", RAD_SCALE_GROUP), RAD_STR("dtype", "bf16")),
                               RAD_NOWEIGHTS),
                           {w.h.x, b_gram_gu}, {b_gram_gu});
            op_gram_dn = rw(b, RAD_OP(b, "gram_accum",
                               RAD_PARAMS(RAD_RANGE("M", 1, c.rows * c.top_k),
                                          RAD_INT("n", c.n_ff_exp),
                                          RAD_INT("group", RAD_SCALE_GROUP),
                                          RAD_STR("dtype", "bf16")),
                               RAD_NOWEIGHTS),
                           {w.eff.x, b_gram_dn}, {b_gram_dn});
        } else {
        op_gram_gu = rw(b, RAD_OP(b, "gram_accum",
                           RAD_PARAMS(RAD_RANGE("M", 1, c.rows), RAD_INT("n", g.n_embd),
                                      RAD_INT("group", RAD_SCALE_GROUP), RAD_STR("dtype", "fp8a8")),
                           RAD_NOWEIGHTS),
                       {gin_q, gin_s, b_gram_gu}, {b_gram_gu});
        /* The down tap's M is the sorted height `rows * top_k` (one row per (token, slot)).
         * gate_up's is the token height: every token goes to exactly top_k experts, so the gathered
         * distribution is the token distribution scaled by top_k, and H is used only up to scale. */
        op_gram_dn = rw(b, RAD_OP(b, "gram_accum",
                           RAD_PARAMS(RAD_RANGE("M", 1, c.rows * c.top_k),
                                      RAD_INT("n", c.n_ff_exp),
                                      RAD_INT("group", RAD_SCALE_GROUP), RAD_STR("dtype", "fp8a8")),
                           RAD_NOWEIGHTS),
                       {w.eff.q, w.eff.s, b_gram_dn}, {b_gram_dn});
        }
        /* One launch per expert over its run of sorted rows, into its square of the scratch.
         * Transient: it is copied to the host before the next op is issued. Skip when the
         * per-expert scratch exceeds 4 GiB a rank (e.g. 7168-wide Flash experts = 24.5 GiB/rank,
         * 3.8 TB disk), unless RADIANCE_CALIB_EXPERTS=1 explicitly asks for it. */
        const char* ce_env = std::getenv("RADIANCE_CALIB_EXPERTS");
        const bool want_dne = ce_env ? std::atoi(ce_env) != 0
                                     : (c.n_expert * c.n_ff_exp * c.n_ff_exp * 4LL <= (4LL << 30));
        if (want_dne) {
            b_gram_dne = decl_b(b, nm.f("blk.%d.gram_dn_experts", l), RAD_F32,
                                {c.n_expert * c.n_ff_exp, c.n_ff_exp});
            if (calib_bf16())
                op_gram_dne = rw(b, RAD_OP(b, "gram_accum",
                                    RAD_PARAMS(RAD_RANGE("M", 1, c.rows * c.top_k),
                                               RAD_INT("n", c.n_ff_exp),
                                               RAD_INT("group", RAD_SCALE_GROUP),
                                               RAD_STR("dtype", "bf16")),
                                    RAD_NOWEIGHTS),
                                 {w.eff.x, b_gram_dne}, {b_gram_dne});
            else
                op_gram_dne = rw(b, RAD_OP(b, "gram_accum",
                                    RAD_PARAMS(RAD_RANGE("M", 1, c.rows * c.top_k),
                                               RAD_INT("n", c.n_ff_exp),
                                               RAD_INT("group", RAD_SCALE_GROUP),
                                               RAD_STR("dtype", "fp8a8")),
                                    RAD_NOWEIGHTS),
                                 {w.eff.q, w.eff.s, b_gram_dne}, {b_gram_dne});
            if (!b_gram_dne || !op_gram_dne) return RAD_E_INVAL;
        }
    }

    /* The gather rounds the routed sum to BF16 before adding the rounded shared product.
     * At TP1 a unity gate therefore preserves HYV3's FP32 combine exactly. TP>1 must first
     * reduce each arm independently, and cannot combine them inside the local gather. */
    const bool separate_fp32_combine = shared && c.shared_fp32_combine &&
                                       (g.world > 1 || !c.shared_ungated);
    gfold = shared && !separate_fp32_combine;
    for (int form = scatter_inv ? 0 : 1; form < 2 && !op_gather; ++form) {
        rad_buf grd[5] = { w.edn, w.ew, form ? w.sorted : w.inv, w.sout, w.sgate };
        rad_buf gwr[1] = { separate_fp32_combine ? w.moe : w.h.x };
        op_gather = form
            ? RAD_OP(b, "moe_gather",
                     RAD_PARAMS(RAD_RANGE("M", 1, c.rows), RAD_INT("n", g.n_embd),
                                RAD_INT("top_k", c.top_k), RAD_STR("dtype", g.dtype),
                                RAD_STR("act", gfold && !c.shared_ungated ? "sigmoid" : "none")),
                     RAD_NOWEIGHTS)
            : RAD_OP_OPT(b, "moe_gather_inv",
                         RAD_PARAMS(RAD_RANGE("M", 1, c.rows), RAD_INT("n", g.n_embd),
                                    RAD_INT("top_k", c.top_k), RAD_STR("dtype", g.dtype),
                                    RAD_STR("act", gfold && !c.shared_ungated ? "sigmoid" : "none")),
                         RAD_NOWEIGHTS);
        if (!op_gather) continue;
        gather_inv = !form;
        rad_op_reads (b, op_gather, grd, gfold ? 5 : 3);
        rad_op_writes(b, op_gather, gwr, 1);
    }
    if (!op_gather) return RAD_E_INVAL;

    /* ---- the shared expert. Ordinary dense linears over the same normed input. */
    if (shared) {
        /* The shared arm runs concurrently with the routed GEMMs, so its buffers are excluded from
         * sharing (rad_buf_concurrent). Otherwise the linear order would allow `sgu` over `egu`,
         * two streams writing the same bytes. Costs a few MiB of arena. */
        RAD_ARCH_TRY(rad_buf_concurrent(b, w.sgu));
        /* Probe the down projection first: what it reads (codes, or the bf16 plane for a plain
         * weight) decides what the gate writes. */
        const char* down_base = nm.f("blk.%d.ffn_down_shexp", l);
        const char* shared_down = src.shared_mlp_down
                                      ? src.shared_mlp_down
                                      : nm.ckpt("%s.down_proj.weight", src.shared);
        const char* shared_gate = src.shared_mlp_gate
                                      ? src.shared_mlp_gate
                                      : nm.ckpt("%s.gate_proj.weight", src.shared);
        const char* shared_up = src.shared_mlp_up
                                    ? src.shared_mlp_up
                                    : nm.ckpt("%s.up_proj.weight", src.shared);
        /* An architecture that sized the gate's code pair from this weight has probed it. */
        /* mlp.shared_expert.down_proj is a LoRA module kind, carried on its own i8a8h GEMM (see
         * the gated attention block). */
        if (!sh_down.mapped) RAD_ARCH_TRY(sh_down.probe(b, nm, g, down_base, { shared_down }));
        /* The code pair the gate writes, E4M3 or int8 (ActQ::q8_fed); an int8 down projection
         * that quantises for itself also writes the int8 pair on this lane. */
        if (w.sff.cq()) {
            RAD_ARCH_TRY(rad_buf_concurrent(b, w.sff.cq()));
            RAD_ARCH_TRY(rad_buf_concurrent(b, w.sff.cs()));
        }
        if (w.sff.q8 && !w.sff.q8_fed && sh_down.probed_i8) {
            RAD_ARCH_TRY(rad_buf_concurrent(b, w.sff.q8));
            RAD_ARCH_TRY(rad_buf_concurrent(b, w.sff.s8));
        }
        if (!w.sff.q || sh_limit>0 || (sh_down.reads_x && !(w.sff.q8_fed && sh_down.probed_i8)))
            RAD_ARCH_TRY(rad_buf_concurrent(b, w.sff.x));
        RAD_ARCH_TRY(rad_buf_concurrent(b, w.sout));
        RAD_ARCH_TRY(rad_buf_concurrent(b, w.sgate));
        sgate_concurrent = true;
        /* gate/up rows and down columns of this rank's slice (even, or Config's uneven split); the
         * gate/up row parts stay, as a property of the stacked checkpoint tensor. */
        RAD_ARCH_TRY(sh_gate_up.declare(b, nm, g, nm.f("blk.%d.ffn_gate_up_shexp", l),
                                        2 * c.n_ff_shared, g.n_embd, RAD_SHARD_ROW, grp_layer(l),
                                        { shared_gate, shared_up },
                                        w.h, w.sgu, c.rows,
                                        { c.n_ff_shared, c.n_ff_shared },
                                        c.shared_lo, c.shared_hi));
        /* An int8 down projection fed the int8 pair reads no bf16 plane, so none is written. */
        gq_sh.fuse_clamped = c.swiglu_quant != 0;
        /* The shared arm's product (`shared_situ`): the capped SiTU is the bf16 plane
         * alone, so an int8 pair fed by something else has no codes the product would write. */
        const char* const sact = (c.situ || c.shared_situ) ? "situ" : "silu";
        if (c.shared_situ && w.sff.q8_fed) {
            fprintf(stderr, "radiance: layer %d's shared expert asks the capped SiTU, whose "
                            "product is the bf16 plane, but its int8 pair is fed by something "
                            "else\n",
                    l);
            return RAD_E_INVAL;
        }
        gq_sh.silu_only = c.shared_situ;
        if ((c.situ || c.shared_situ) && c.situ_gate_cap > 0) gq_sh.situ_beta = c.situ_gate_cap;
        if ((c.situ || c.shared_situ) && c.situ_up_cap > 0) gq_sh.situ_linear_beta = c.situ_up_cap;
        RAD_ARCH_TRY(gq_sh.declare(b, g, w.sgu, w.sff, c.n_ff_shared, sact, c.rows,
                                   sh_down.reads_x && !(w.sff.q8_fed && sh_down.probed_i8),
                                   false, sh_limit, c.swiglu_step != 0));
        /* An IQR gate_up between the rotated int8 trunk's fed pairs folds SwiGLU and the rotating
         * quantiser into its epilogue, to 16 rows: one launch a layer less than the pair, which
         * stays declared for longer steps, other encodings and a clamped product. */
        if (sh_limit <= 0 && !c.situ && sh_gate_up.iqr && w.h.q8_fed && w.h.q8_rot &&
            w.h.g8 == RAD_SCALE_GROUP && w.sff.q8_fed && w.sff.q8_rot &&
            w.sff.g8 == RAD_SCALE_GROUP)
            op_sh_gated = decl_gated_fold_iqr(
                b, c.rows, sh_gate_up.N, sh_gate_up.K, sh_gate_up.w, sh_gate_up.ws,
                { w.h.q8, w.h.s8 },
                gq_sh.want_x ? std::initializer_list<rad_buf>{ w.sff.q8, w.sff.s8, w.sff.x }
                             : std::initializer_list<rad_buf>{ w.sff.q8, w.sff.s8 },
                &sh_gated_rows);
        else if (sh_limit <= 0 && !c.situ && sh_gate_up.i8 && sh_gate_up.i8_rot &&
                 !sh_gate_up.iqr && !sh_gate_up.w4 &&
                 sh_gate_up.ws && w.h.q8_fed && w.h.q8_rot && w.h.g8 == RAD_SCALE_GROUP &&
                 w.sff.q8_fed && w.sff.q8_rot && w.sff.g8 == RAD_SCALE_GROUP)
            op_sh_gated = decl_gated_fold_i8(
                b, c.rows, sh_gate_up.N, sh_gate_up.K, sh_gate_up.w, sh_gate_up.ws,
                { w.h.q8, w.h.s8 },
                gq_sh.want_x ? std::initializer_list<rad_buf>{ w.sff.q8, w.sff.s8, w.sff.x }
                             : std::initializer_list<rad_buf>{ w.sff.q8, w.sff.s8 },
                &sh_gated_rows);
        RAD_ARCH_TRY(sh_down.declare(b, nm, g, down_base,
                                     g.n_embd, c.n_ff_shared, RAD_SHARD_COL, grp_layer(l),
                                     { shared_down },
                                     w.sff, w.sout, c.rows, {},
                                     c.shared_lo, c.shared_hi));
        /* The shared gate, replicated like the router so every rank computes the same gate. One
         * output column: the skinny GEMM kernel clamps its N tile rather than masking, so N = 1 is
         * legal. An ungated arm (shared_ungated) fills the gate with 1 instead. */
        if (c.shared_ungated) {
            op_sgate = rw(b, RAD_OP(b, "fill",
                             RAD_PARAMS(RAD_RANGE("M", 1, c.rows), RAD_INT("n", 1),
                                        RAD_STR("dtype", g.dtype), RAD_F64("value", 1.0)),
                             RAD_NOWEIGHTS),
                         {}, {w.sgate});
        } else {
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ffn_gate_shexp.weight", l), src.shared_gate));
        w_sgate = decl_w(b, nm.f("blk.%d.ffn_gate_shexp.weight", l), RAD_BF16, {1, g.n_embd},
                         RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
        op_sgate = rw(b, RAD_OP(b, "gemm_nt",
                         RAD_PARAMS(RAD_RANGE("M", 1, c.rows), RAD_INT("N", 1),
                                    RAD_INT("K", g.n_embd), RAD_STR("dtype", g.dtype)),
                         RAD_WEIGHTS(w_sgate)),
                     {w.h.x}, {w.sgate});
        }
    }

    if (separate_fp32_combine) {
        /* BF16 add widens both inputs to FP32, adds, then rounds once to BF16: the same bytes as
         * cast + cast + F32 add + cast. The routed gather's BF16 rounding and the separate TP
         * reductions stay; a local gather cannot fold those reductions. */
        op_combine = rw(b, RAD_OP(b, "add",
                           RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                      RAD_STR("dtype", "bf16")),
                           RAD_NOWEIGHTS),
                       {w.moe, w.sout}, {w.h.x});
        if (!op_combine) return RAD_E_INVAL;
    }

    /* ---- The router GEMM and `router_topk_scatter` as one op, plus the shared gate when the
     * layer has one; up to the pair's row bound and the skinny GEMM's decode band. Unresolved, the
     * separate ops run. Declared here, after the gate weight, because it names both weights;
     * declaring late only lengthens its buffers' planned lifetimes, since each is also declared by
     * the op it replaces.
     *
     * Exception: it writes `w.sgate` before `op_sgate`'s declared index, so the planner could lend
     * those bytes to a buffer live in between. That is safe only because the shared arm excluded
     * `w.sgate` from sharing (rad_buf_concurrent); otherwise the fused gate is refused.
     *
     * The parameter list, weights and write set are conditional, so each is an array cut to
     * length. */
    auto decl_exp_bias = [&](const char* ckpt, const char* name, int64_t width, rad_buf buf,
                             rad_weight* out_w, rad_op* out_op) -> int {
        if (!ckpt) return RAD_OK;
        if (split || !prot.empty() || !label_ids.empty() || c.expert_ids) {
            fprintf(stderr, "radiance: layer %d: per-expert biases require unsplit, unprotected, "
                            "unrelabelled experts\n", l);
            return RAD_E_UNSUPPORTED;
        }
        RAD_ARCH_TRY(map_copy(b, name, ckpt));
        *out_w = decl_w(b, name, RAD_BF16, {c.n_expert, width}, RAD_ACCESS_PER_TOKEN,
                        c.n_expert < c.n_expert_all ? RAD_SHARD_ROW : RAD_SHARD_NONE, grp_layer(l));
        if (!*out_w) return RAD_E_INVAL;
        *out_op = rw(b, RAD_OP(b, "moe_bias_add",
                               RAD_PARAMS(RAD_RANGE("M", 1, c.rows), RAD_INT("N", width),
                                          RAD_INT("n_expert", ne), RAD_INT("top_k", c.top_k),
                                          RAD_STR("dtype", "bf16")),
                               RAD_WEIGHTS(*out_w)),
                     {buf, w.eoff}, {buf});
        return *out_op ? RAD_OK : RAD_E_INVAL;
    };
    RAD_ARCH_TRY(decl_exp_bias(src.experts_gate_up_bias, nm.f("blk.%d.ffn_gate_up_exps.bias", l),
                               gu * c.n_ff_exp, w.egu, &w_gu_bias, &op_gu_bias));
    RAD_ARCH_TRY(decl_exp_bias(src.experts_down_bias, nm.f("blk.%d.ffn_down_exps.bias", l),
                               g.n_embd, w.edn, &w_dn_bias, &op_dn_bias));

    if (op_topk_scatter && !w_router_bias && !c.shared_ungated && rad_op_declared(b, "router_gemm_topk_scatter")) {
        router_fused_rows = topk_scatter_rows < kMoeRouterFusedRows ? topk_scatter_rows
                                                                    : kMoeRouterFusedRows;
        const bool gate = op_sgate != 0;
        if (gate && !sgate_concurrent) {
            fprintf(stderr, "radiance: layer %d: the fused router writes the shared gate ahead of "
                            "its declared writer, which needs `sgate` out of the sharing pool, "
                            "and it is not\n", l);
            return RAD_E_STATE;
        }
        const RadParam fp[] = {
            RAD_RANGE("M", 1, router_fused_rows), RAD_INT("K", g.n_embd),
            RAD_INT("n_expert", c.n_expert_all), RAD_INT("n_local", c.n_expert),
            RAD_INT("top_k", c.top_k), RAD_INT("norm", c.norm_topk),
            RAD_STR("dtype", g.dtype), RAD_INT("expert_base", c.expert_base),
            RAD_STR("protect", prot_list),
        };
        const int n_fp = (int)(sizeof(fp) / sizeof(fp[0])) - (prot_list ? 0 : 1);
        const rad_weight fw[2] = { w_router, w_sgate };
        op_router_fused = rad_decl_op_optional(b, "router_gemm_topk_scatter", fp, n_fp, fw, gate ? 2 : 1);
        if (op_router_fused) {
            const rad_buf rd[1] = { w.h.x };
            const rad_buf wr[7] = { w.logits, w.ids, w.ew, w.sorted, w.eoff, w.ecnt, w.sgate };
            rad_op_reads (b, op_router_fused, rd, 1);
            rad_op_writes(b, op_router_fused, wr, gate ? 7 : 6);
        }
        router_fused_gate = op_router_fused && gate;
    }

    /* GLM's selection and the sort as one op, plus the ungated shared arm's gate fill. Declared
     * here for the reason the fused router above is: it writes `w.sgate` ahead of `op_sgate`'s
     * declared index, which is safe only with `sgate` out of the sharing pool. Its other outputs
     * and its input are also declared by the ops it replaces, so their planned lifetimes cover it.
     * Undeclared or unresolved, the separate ops serve. */
    const bool router_logit_bias =
        c.router_score && std::strcmp(c.router_score, "sigmoid_logit") == 0;
    if (c.sigmoid_router && c.router_fuse &&
        (!c.router_score || !*c.router_score || (router_logit_bias && c.n_group <= 1))) {
        const bool grouped = c.n_group > 1;
        const char* const op_name = grouped ? "router_sigmoid_group_topk_scatter"
                                            : "router_sigmoid_topk_scatter";
        if (!rad_op_declared(b, op_name)) {
            static std::atomic<bool> told[2]{};
            if (!told[grouped ? 1 : 0].exchange(true, std::memory_order_relaxed))
                rad_note(b, "no loaded library declares %s; the selection and the sort stay "
                            "separate launches", op_name);
        } else {
            sigmoid_scatter_rows = (int64_t)c.rows * c.top_k <= kMoeSortRows
                                       ? c.rows : kMoeSortRows / c.top_k;
            const bool gate = op_sgate != 0 && c.shared_ungated && !c.shared_fp32_combine;
            if (gate && !sgate_concurrent) {
                fprintf(stderr, "radiance: layer %d: the fused selection writes the shared gate "
                                "ahead of its declared writer, which needs `sgate` out of the "
                                "sharing pool, and it is not\n", l);
                return RAD_E_STATE;
            }
            RadParam sp[12];
            int n_sp = 0;
            sp[n_sp++] = RAD_RANGE("M", 1, sigmoid_scatter_rows);
            sp[n_sp++] = RAD_INT("n_expert", c.n_expert_all);
            sp[n_sp++] = RAD_INT("n_local", c.n_expert);
            sp[n_sp++] = RAD_INT("top_k", c.top_k);
            if (grouped) {
                sp[n_sp++] = RAD_INT("n_group", c.n_group);
                sp[n_sp++] = RAD_INT("topk_group", c.topk_group);
            }
            sp[n_sp++] = RAD_INT("norm", c.norm_topk);
            sp[n_sp++] = RAD_F64("route_scale", c.route_scale);
            sp[n_sp++] = RAD_STR("dtype", "f32");
            sp[n_sp++] = RAD_INT("expert_base", c.expert_base);
            if (prot_list) sp[n_sp++] = RAD_STR("protect", prot_list);
            if (router_logit_bias) sp[n_sp++] = RAD_INT("logit_bias", 1);
            op_sigmoid_scatter = rad_decl_op_optional(b, op_name, sp, n_sp, &glm_router.correction, 1);
            if (op_sigmoid_scatter) {
                const rad_buf rd[1] = { w.logits };
                rad_buf wr[7] = { w.ids, w.ew, w.sorted, w.eoff, w.ecnt };
                int n_wr = 5;
                if (gate) wr[n_wr++] = w.sgate;
                if (scatter_inv) wr[n_wr++] = w.inv;
                rad_op_reads (b, op_sigmoid_scatter, rd, 1);
                rad_op_writes(b, op_sigmoid_scatter, wr, n_wr);
            }
            sigmoid_scatter_gate = op_sigmoid_scatter && gate;
        }
    }

    if (op_sigmoid_scatter && !sigmoid_scatter_gate && glm_router.w_bf16 &&
        (!c.router_score || !*c.router_score || router_logit_bias) &&
        c.n_group <= 1 && !glm_router.masked() && (glm_router.g.n_embd % 16 == 0) &&
        rad_op_declared(b, "router_sigmoid_gemm_topk_scatter")) {
        /* Fused BF16 router GEMM + sigmoid top-k + scatter across the decode band (M <= 64):
         * each workgroup reuses one loaded weight tile across all 16-row activation tiles and the
         * last arriving block runs the sigmoid ranking and stable counting sort in LDS. */
        const int64_t cap = kMoeRouterFusedRows < 64 ? kMoeRouterFusedRows : 64;
        sigmoid_gemm_scatter_rows = sigmoid_scatter_rows < cap ? sigmoid_scatter_rows : cap;
        if (sigmoid_gemm_scatter_rows > 0) {
            RadParam sgp[11];
            int n_sgp = 0;
            sgp[n_sgp++] = RAD_RANGE("M", 1, sigmoid_gemm_scatter_rows);
            sgp[n_sgp++] = RAD_INT("K", glm_router.g.n_embd);
            sgp[n_sgp++] = RAD_INT("n_expert", c.n_expert_all);
            sgp[n_sgp++] = RAD_INT("n_local", c.n_expert);
            sgp[n_sgp++] = RAD_INT("top_k", c.top_k);
            sgp[n_sgp++] = RAD_INT("norm", c.norm_topk);
            sgp[n_sgp++] = RAD_F64("route_scale", c.route_scale);
            sgp[n_sgp++] = RAD_STR("dtype", "bf16");
            sgp[n_sgp++] = RAD_INT("expert_base", c.expert_base);
            if (prot_list) sgp[n_sgp++] = RAD_STR("protect", prot_list);
            if (router_logit_bias) sgp[n_sgp++] = RAD_INT("logit_bias", 1);
            const rad_weight sgw[2] = { glm_router.projection, glm_router.correction };
            /* Optional: rad_op_declared also says yes for libref's row, and a card without the
             * fused kernel (gfx11) runs the pair. */
            op_sigmoid_gemm_scatter = rad_decl_op_optional(b, "router_sigmoid_gemm_topk_scatter", sgp,
                                                           n_sgp, sgw, 2);
            if (op_sigmoid_gemm_scatter) {
                const rad_buf rd[1] = { glm_router.w.input };
                rad_buf wr[7] = { w.logits, w.ids, w.ew, w.sorted, w.eoff, w.ecnt };
                int n_wr = 6;
                if (scatter_inv) wr[n_wr++] = w.inv;
                rad_op_reads (b, op_sigmoid_gemm_scatter, rd, 1);
                rad_op_writes(b, op_sigmoid_gemm_scatter, wr, n_wr);
            } else {
                sigmoid_gemm_scatter_rows = 0;
            }
        }
    }

    if (g.world > 1 && !c.no_reduce) {
        const auto all_reduce = [&](const char* dtype, rad_buf buffer) {
            return decl_all_reduce(b, g, buffer, g.n_embd, g.max_tok, dtype);
        };
        if (separate_fp32_combine) {
            /* Each arm is a tensor-parallel partial. Reduce the BF16 arm outputs independently,
             * then perform HYV3's shared+routed addition in F32 before the final BF16 cast. */
            op_moe_ar = all_reduce(g.dtype, w.moe);
            op_shared_ar = all_reduce(g.dtype, w.sout);
        } else {
            op_ar = all_reduce(g.dtype, w.h.x);
        }
    }
    /* The same collective for a caller that runs it beside other work (issue_ar, a pipelined
     * prefill): at `overlap` 1 it gets the rows that hold fewer CUs while waiting on the link. */
    if (g.world > 1 && !c.no_reduce && ar_overlap > 0)
        op_ar_ov = decl_all_reduce_overlap(b, g, w.h.x, ar_overlap);

    if (add_out)
        op_add = rw(b, RAD_OP(b, "add",
                        RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                   RAD_STR("dtype", g.dtype)),
                        RAD_NOWEIGHTS),
                    {w.x, w.h.x}, {w.x});

    /* The CPU tail's view of the layer, by place. Its post permutes `sorted`, so a gather that
     * reads the scatter's inverse is served by the post rewriting that table too (RadCpuTail::inv):
     * whenever the sort writes one, because a block may gather by it on its own (LatentMoe's fused
     * gather). */
    /* A rank that holds whole experts of its own (n_expert < n_expert_all) has the slots of the
     * other ranks' experts missing from its sort, and the post kernel takes a pass only when every
     * routed slot is there, so such a layer would post for nothing and lose its fused gate_up op. */
    const bool ct_whole = c.n_expert < c.n_expert_all;
    /* Variable-width pruned cohorts carry per-cohort widths that differ from the parity class
     * widths ct_wq[0..1], so keep pruned layers on the card. */
    bool ct_var_width = false;
    for (const Cohort& co : cohorts)
        if (co.w_local > 0 && (co.w_local != ct_wq[0] || co.w_local != ct_wq[1]))
            ct_var_width = true;
    /* The int8 and trellis forms' CPU kernels, and the card's recompute of the int8 one, compute
     * the plain silu(gate) * up between the projections. A clamped product (swiglu_limit), SiTU's
     * or an ungated arm's is another function, so its layer stays on the card. `swiglu_step` names
     * only the place of a clamp and changes nothing without one. */
    const bool ct_plain = !std::strcmp(gact, "silu") && c.swiglu_limit == 0.0 && c.swiglu_alpha == 0.0;
    {
        const bool mx = ct_fmt == RAD_CPU_TAIL_FMT_MXFP4_RELU2;
        char why[320];
        why[0] = 0;
        int why_no = 0, n_chk = 0;        /* the reason's number, its bit in `told`; 0: it can post */
        auto chk = [&](bool ok, const char* fmt_s, long long v0 = 0, long long v1 = 0) {
            ++n_chk;
            if (why_no || ok) return;
            why_no = n_chk;
            std::snprintf(why, sizeof why, fmt_s, v0, v1);
        };
        chk(!cohorts.empty(), "the layer has no expert cohort%.0lld%.0lld");
        chk(!ct_mixed, "the layer's expert cohorts have different formats, the tail serves one a layer%.0lld%.0lld");
        chk(!ct_var_width, "the layer's expert cohorts have pruned variable widths, which stay on the card%.0lld%.0lld");
        chk(ct_fmt >= 0, "the experts' formats (gate_up %lld, down %lld) are not a pair the tail serves (int8 10/10, trellis 11/5, MXFP4 8/8)",
            cohorts.empty() ? -1 : (long long)cohorts[0].s[0].f, cohorts.empty() ? -1 : (long long)cohorts[0].s[1].f);
        chk(a8 || mx, "the routed arm's activations are not int8 codes (a8 %lld)%.0lld", (long long)a8);
        chk(ncls == 2, "the layer has %lld parity classes, the tail serves two%.0lld", (long long)ncls);
        chk(prot.empty(), "the layer has %lld protected (bf16) experts%.0lld", (long long)prot.size());
        chk(!act_bf16(), "the experts read bf16 activations%.0lld%.0lld");
        chk(!gu_trellis || ct_fmt == RAD_CPU_TAIL_FMT_TRELLIS_GATED, "the gate_up is a trellis form of another pair%.0lld%.0lld");
        chk(!ct_whole, "this rank holds %lld of the layer's %lld experts whole, and the tail needs every routed slot on the rank (experts split by width)", (long long)c.n_expert, (long long)c.n_expert_all);
        chk(n_reg > 0, "the layer has %lld quantised experts%.0lld", (long long)n_reg);
        chk(!op_gu_bias && !op_dn_bias, "the experts have biases (gate_up %lld, down %lld)", (long long)(op_gu_bias != 0), (long long)(op_dn_bias != 0));
        chk(mx || ct_plain, "");
        if (why_no == n_chk && !why[0])
            std::snprintf(why, sizeof why, "the experts' product is '%s' with limit %g, and the CPU computes the plain silu(gate) * up only", gact, act_limit);
        chk(ct_wq[0] % RAD_SCALE_GROUP == 0 && ct_wq[1] % RAD_SCALE_GROUP == 0, "class widths %lld and %lld are not multiples of the scale group", (long long)ct_wq[0], (long long)ct_wq[1]);
        if (mx) {
            chk(cohorts.size() == 1, "MXFP4: %lld expert cohorts, the tail serves one%.0lld", (long long)cohorts.size());
            chk(gu == 1 && c.ungated, "MXFP4: the layer is gated (gu %lld, ungated %lld), the tail serves the ungated relu^2", (long long)gu, (long long)c.ungated);
            chk(!rot, "MXFP4: the experts are rotated%.0lld%.0lld");
            chk(!w.eff.q8_fed && w.eff.ue8m0, "MXFP4: the activation is not per-32 E4M3 under ue8m0 scales (q8_fed %lld, ue8m0 %lld)", (long long)w.eff.q8_fed, (long long)w.eff.ue8m0);
            chk(gin_g == 32, "MXFP4: the activation scale group is %lld, not 32%.0lld", (long long)gin_g);
            chk(act_limit == 16.0 && c.relu2_round, "MXFP4: relu^2 limit %lld (the tail serves 16) or an unrounded clamp (round %lld)", (long long)act_limit, (long long)c.relu2_round);
            chk(!std::strcmp(gact, "relu2") && c.swiglu_limit == 0.0 && c.swiglu_step == 0 && c.situ_gate_cap == 0.0 && c.situ_up_cap == 0.0,
                "MXFP4: another activation than the plain clamped relu^2 (%.0lld%.0lld)");
            chk(g.n_embd % 32 == 0, "MXFP4: n_embd %lld is not a multiple of 32%.0lld", (long long)g.n_embd);
        }
        static std::atomic<unsigned> told{0};
        const char* env = std::getenv("RADIANCE_CPU_TAIL");
        if (env && *env && *env != '0') {
            const unsigned bit = 1u << (why_no < 31 ? why_no : 31);
            if (!(told.fetch_or(bit) & bit)) {
                if (why_no)
                    std::fprintf(stderr, "radiance: cpu tail: layer %d stays on the card: %s (said once a process and reason)\n", (int)l, why);
                else
                    std::fprintf(stderr, "radiance: cpu tail: layer %d can post (format %d, %lld experts here)\n", (int)l, (int)ct_fmt, (long long)n_reg);
            }
        }
    }
    ct_ok = ct_ok && !c.calib && !c.calib_exp_hook.fn && !ct_whole && !ct_var_width && ncls == 2 &&
            prot.empty() && !act_bf16() &&
            (!gu_trellis || ct_fmt == RAD_CPU_TAIL_FMT_TRELLIS_GATED) && n_reg > 0 &&
            !op_gu_bias && !op_dn_bias && (ct_plain || ct_fmt == RAD_CPU_TAIL_FMT_MXFP4_RELU2) &&
            ct_wq[0] % RAD_SCALE_GROUP == 0 && ct_wq[1] % RAD_SCALE_GROUP == 0;
    /* What the CPU's MXFP4 chain assumes of the layer (cputail_mxfp4.h): one cohort, ungated relu^2
     * with limit 16 and the bf16-rounded clamp, no rotation, a per-32 E4M3 activation under E8M0
     * scales. A layer that differs stays on the card. */
    if (ct_ok && ct_fmt == RAD_CPU_TAIL_FMT_MXFP4_RELU2)
        ct_ok = cohorts.size() == 1 && gu == 1 && c.ungated && !a8 && !rot && !w.eff.q8_fed &&
                w.eff.ue8m0 && gin_g == 32 && act_limit == 16.0 && c.relu2_round &&
                !std::strcmp(gact, "relu2") && c.swiglu_limit == 0.0 && c.swiglu_step == 0 &&
                c.situ_gate_cap == 0.0 && c.situ_up_cap == 0.0 && g.n_embd % 32 == 0;
    if (ct_ok) {
        ct_parts.assign((size_t)(n_reg * 4), 0);
        for (int64_t s = 0; s < n_reg; ++s) {
            ct_parts[(size_t)(s * 4 + 0)] = w_gu[(size_t)s];
            ct_parts[(size_t)(s * 4 + 1)] = w_gus[(size_t)s];
            ct_parts[(size_t)(s * 4 + 2)] = w_dn[(size_t)s];
            ct_parts[(size_t)(s * 4 + 3)] = w_dns[(size_t)s];
        }
    }
    /* The layer as the prefetch sees it, indexed by what the router ranks: the router's label. That
     * is the model's expert number, unless the layer relabels its experts by rate (declare()), in
     * which case the router's rows are read in that order and label == place + expert_base. */
    /* A plain sigmoid router (no named score, no groups, GlmRouter's projection in bf16 or f32 and
     * its correction) is ranked by the prefetch as it selects: sigmoid + correction. */
    const bool xp_sig = c.sigmoid_router && !c.router_score && c.n_group <= 1 && glm_router.projection &&
                        !glm_router.correction_vl_w;
    if ((!c.sigmoid_router || xp_sig) && !c.ext_router && !act_bf16() && c.n_expert_all > 0 && n_reg > 0) {
        const int64_t na = c.n_expert_all;
        xp_parts.assign((size_t)(na * 4), 0);
        xp_count_at.assign((size_t)na, -1);
        for (int64_t s = 0; s < n_reg; ++s) {
            const int64_t e = label_ids.empty() ? c.expert_base + reg[(size_t)s]
                                                : c.expert_base + s;   /* the router's row, not the
                                                                          checkpoint's number */
            if (e < 0 || e >= na) continue;
            xp_parts[(size_t)(e * 4 + 0)] = w_gu[(size_t)s];
            xp_parts[(size_t)(e * 4 + 1)] = w_gus[(size_t)s];
            xp_parts[(size_t)(e * 4 + 2)] = w_dn[(size_t)s];
            xp_parts[(size_t)(e * 4 + 3)] = w_dns[(size_t)s];
            xp_count_at[(size_t)e] = (int32_t)s;
        }
        xp.layer = layer;
        xp.router = w_router;
        xp.sigmoid = xp_sig ? 1 : 0;
        xp.router_f32 = xp_sig && !glm_router.w_bf16 ? 1 : 0;
        xp.score_bias = xp_sig ? glm_router.correction : 0;
        xp.n_expert = na;
        xp.top_k = c.top_k;
        xp.n_parts = 4;
        xp.parts = xp_parts.data();
        xp.count_at = xp_count_at.data();
    }
    return RAD_OK;
}

/* The shared arm's first stage: its one-column gate and its gate_up over the normed input. Its
 * buffers are step-tall, so the pass offset applies as in an MlpQ slice. */
inline void MoeQ::shared_up(RadCtx* c_, int64_t T, int64_t r0, int64_t rows,
                              bool gate_done) const {
    /* `gate_done`: the fused router already wrote this pass's gate. A separate FP32 combine
     * reads no ones plane. An ungated folded gather does, unless the caller prepared the whole
     * step's ones plane once (shared_one_external). */
    if (!gate_done && c.shared_ungated) {
        if (gfold && !c.shared_one_external)
            RAD_ISSUE_N(c_, op_sgate, rows, brow_slice(w.sgate, r0, rows, 1));
    } else if (!gate_done) {
        RAD_ISSUE_N(c_, op_sgate, rows, brow_slice(w.h.x, r0, rows, g.n_embd), RAD_W(w_sgate),
                    brow_slice(w.sgate, r0, rows, 1));
    }
    if (op_sh_gated && rows <= sh_gated_rows)
        RAD_ISSUE_N(c_, op_sh_gated, rows, brow_slice(w.h.cq(), r0, rows, g.n_embd),
                    brow_slice(w.h.cs(), r0, rows, g.n_embd / RAD_SCALE_GROUP), RAD_W(sh_gate_up.w),
                    RAD_W(sh_gate_up.ws), brow_slice(w.sff.cq(), r0, rows, c.n_ff_shared),
                    brow_slice(w.sff.cs(), r0, rows, c.n_ff_shared / RAD_SCALE_GROUP),
                    gq_sh.want_x ? brow_slice(w.sff.x, r0, rows, c.n_ff_shared) : RAD_NONE);
    else
        sh_gate_up.step(c_, w.h, w.sgu, T, r0, rows);
}

/* One pass of at most `c.rows` tokens. Every op is per row (norm and quantiser within a row,
 * router and top-k per row, per-sorted-row GEMM accumulation, the gather per token), so a pass
 * computes exactly its rows.
 *
 * The expert buffers are addressed from zero, not `r0`: they are a pass tall and `sorted_tok` is
 * pass-relative. Only step-tall operands (residual stream, normed input) carry the offset. */
inline void MoeQ::pass(RadCtx* c_, int64_t T, int64_t r0, int64_t rows, bool own_ar,
                          const Beside* beside, bool ext_scatter) const {
    const bool ct_posted = pass_route(c_, T, r0, rows, ext_scatter);
    pass_experts(c_, T, r0, rows, own_ar, beside, ct_posted);
}

/* What a pass's height decides, the same for both halves of pass(). */
inline MoeQ::PassForm MoeQ::pass_form(int64_t T, int64_t r0, int64_t rows) const {
    PassForm f;
    /* The fused router when it resolved and the pass fits: router, topk + scatter and (with
     * `router_fused_gate`) the shared gate in one launch. Otherwise the separate ops. */
    f.rfused = op_router_fused && rows <= router_fused_rows;
    f.sgfused = !vl_mask_ && op_sigmoid_gemm_scatter && rows <= sigmoid_gemm_scatter_rows;
    f.sfused = !vl_mask_ && !f.sgfused && op_sigmoid_scatter && rows <= sigmoid_scatter_rows;
    /* Behind a trellis gate_up from kSharedFirstRows routed rows, the shared arm's first stage is
     * issued in front of the routed GEMMs (pass_route's comment says why). */
    f.sh_first = op_sgate != 0 && gu_trellis && rows * c.top_k >= kSharedFirstRows;
    /* The routed GEMMs' `split` (split_tok), on a pass that is the whole step. */
    const int skip6 = c.cyclic6 ? (g.rank - layer % 6 + 7) % 6 : -1;
    f.first_local = skip6 == 0 ? 1 : 0;
    f.n_local = c.cyclic6 ? n_reg - (n_reg + 5 - skip6) / 6 : n_reg;
    f.split_on = split_tok && r0 == 0 && rows == T;
    return f;
}

/* pass()'s first half: the input's norm, the next layer's prediction, the router and the scatter,
 * the input's quantiser, the prefetch's table step and the CPU tail's post. */
inline bool MoeQ::pass_route(RadCtx* c_, int64_t T, int64_t r0, int64_t rows,
                             bool ext_scatter) const {
    /* `ne` is this rank's expert count, `ne_all` the model's: logits and top-k are model-wide,
     * everything after the scatter is this rank's slice. */
    const int64_t ne = c.n_expert, ne_all = c.n_expert_all, k = c.top_k;
    const PassForm f = pass_form(T, r0, rows);

    if (!ext_in) nq_h.step(c_, T, r0, rows);

    /* The shared arm is interleaved with the routed arm on the same queue. It reads the same
     * input and writes nothing the routed arm touches before the gather, so each of its stages
     * (gate + gate_up, quantiser, down) is issued right behind the matching routed stage (its
     * first stage behind the router instead where `sh_first` below says so). A recorded pass
     * leaves each such pair unordered (Ctx::haz_mark), so they overlap without a second queue's
     * fork/join cost. The arm's buffers are excluded from sharing (see declare), so
     * issuing them ahead of their declared position is safe. */

    /* The routed arm. */
    /* Predict the next routed layer's experts from this router's input, on the compute stream
     * (rad_expert_prefetch). A failure only loses the prediction. */
    if (xp_next && xp_next->xp.n_parts > 0)
        (void)rad_expert_prefetch(c_, &xp_next->xp, c.router_k ? w.route : w.h.x, r0, rows,
                                  c.router_k ? c.router_k : g.n_embd);
    /* Bind the block's own ecnt buffer, never the core's raw routing row: a raw-pointer operand
     * does not survive the step tape's replay (the decode path re-issues ops from the tape), so
     * the histogram the kernel writes there never lands, and a consumer reading the reported
     * counts -- the file stager, at the layer's trigger -- sees zeros and skips every expert's
     * weights. The declared buffer is stable across record and replay, and route_report hands
     * the same buffer on, so the stager's stream-ordered read sees this pass's counts. With a
     * routing table (Wire::ecnt_pitch) the buffer is the core's rows too, and this is the
     * layer's. */
    const RadOperand ecnt = w.ecnt_pitch > 0 ? brow_slice(w.ecnt, layer, 1, w.ecnt_pitch)
                                             : brows(w.ecnt, ne);
    /* The fused router when it resolved and the pass fits (pass_form). */
    const bool rfused = f.rfused, sgfused = f.sgfused, sfused = f.sfused;
    if (sgfused) {
        RAD_ISSUE_N(c_, op_sigmoid_gemm_scatter, rows,
                    brow_slice(glm_router.w.input, r0, rows, glm_router.g.n_embd),
                    RAD_W(glm_router.projection), RAD_W(glm_router.correction),
                    brow_slice(w.logits, r0, rows, ne_all),
                    brow_slice(w.ids, r0, rows, k), brow_slice(w.ew, r0, rows, k),
                    brows(w.sorted, rows * k), brows(w.eoff, ne + 1), ecnt,
                    scatter_inv ? brows(w.inv, rows * k) : RAD_NONE);
    } else if (sfused) {
        glm_router.project(c_, r0, rows, r0);
        RAD_ISSUE_N(c_, op_sigmoid_scatter, rows, brow_slice(w.logits, r0, rows, ne_all),
                    RAD_W(glm_router.correction), brow_slice(w.ids, r0, rows, k),
                    brow_slice(w.ew, r0, rows, k), brows(w.sorted, rows * k),
                    brows(w.eoff, ne + 1), ecnt,
                    sigmoid_scatter_gate ? brow_slice(w.sgate, r0, rows, 1) : RAD_NONE,
                    scatter_inv ? brows(w.inv, rows * k) : RAD_NONE);
    } else if (c.sigmoid_router) {
        if (glm_router.masked() && vl_mask_)
            glm_router.step_masked(c_, r0, rows, r0, praw(vl_mask_ + r0, RAD_I32, rows));
        else
            glm_router.step(c_, r0, rows, r0);
    } else if (c.ext_router) {
        /* the caller wrote ids and ew for the whole step */
    } else if (rfused)
        RAD_ISSUE_N(c_, op_router_fused, rows, brow_slice(w.h.x, r0, rows, g.n_embd),
                    RAD_W(w_router), router_fused_gate ? RAD_W(w_sgate) : RAD_NONE,
                    brow_slice(w.logits, r0, rows, ne_all),
                    brow_slice(w.ids, r0, rows, k), brow_slice(w.ew, r0, rows, k),
                    brows(w.sorted, rows * k), brows(w.eoff, ne + 1), ecnt,
                    router_fused_gate ? brow_slice(w.sgate, r0, rows, 1) : RAD_NONE);
    else if (w_router_bias)
        RAD_ISSUE_N(c_, op_router, rows, brow_slice(w.h.x, r0, rows, g.n_embd), RAD_W(w_router),
                    RAD_W(w_router_bias), RAD_NONE, brow_slice(w.logits, r0, rows, ne_all));
    else
        RAD_ISSUE_N(c_, op_router, rows, brow_slice(w.h.x, r0, rows, g.n_embd), RAD_W(w_router),
                    brow_slice(w.logits, r0, rows, ne_all));
    /* topk + scatter fused, or the pair. In the fused op `w.ids` is an output. */
    if (rfused || sfused || sgfused) {
        /* the fused router wrote all five */
    } else if (c.ext_router && ext_scatter) {
        /* the caller already wrote ids, ew, sorted, eoff and ecnt */
    } else if (op_topk_scatter && rows <= topk_scatter_rows) {
        RAD_ISSUE_N(c_, op_topk_scatter, rows, brow_slice(w.logits, r0, rows, ne_all),
                    brow_slice(w.ids, r0, rows, k), brow_slice(w.ew, r0, rows, k),
                    brows(w.sorted, rows * k), brows(w.eoff, ne + 1), ecnt);
    } else {
        if (!c.sigmoid_router && !c.ext_router)
        RAD_ISSUE_N(c_, op_topk, rows, brow_slice(w.logits, r0, rows, ne_all),
                    brow_slice(w.ids, r0, rows, k), brow_slice(w.ew, r0, rows, k));
        if (scatter_inv)
            RAD_ISSUE_N(c_, op_scatter, rows, brow_slice(w.ids, r0, rows, k),
                        brows(w.sorted, rows * k), brows(w.eoff, ne + 1), ecnt,
                        brows(w.inv, rows * k));
        else
            RAD_ISSUE_N(c_, op_scatter, rows, brow_slice(w.ids, r0, rows, k),
                        brows(w.sorted, rows * k), brows(w.eoff, ne + 1), ecnt);
    }

    /* The rotated quantisation of the input, when the experts are rotated and the caller did not
     * write it. Unrotated, the GEMM reads `h`'s pair. */
    if (op_hq)
        RAD_ISSUE_N(c_, op_hq, rows, brow_slice(w.h.x, r0, rows, g.n_embd),
                    brow_slice(gin_q, r0, rows, g.n_embd),
                    brow_slice(gin_s, r0, rows, g.n_embd / gin_g));

    /* Behind a trellis gate_up from kSharedFirstRows routed rows, the shared arm's first stage is
     * issued here, so it overlaps the router and the routed gate_up runs alone: that GEMM is
     * compute-bound at such heights, and running both concurrently delays completion compared to
     * running them sequentially. Below that threshold, the arm fits inside the routed GEMM's time
     * and stays beside it. */
    if (f.sh_first)
        shared_up(c_, T, r0, rows,
                  (rfused && router_fused_gate) || (sfused && sigmoid_scatter_gate));
    /* Apply the previous layer's prefetch prediction: substitute the copied experts into the
     * tables. */
    (void)rad_expert_prefetch_step(c_, layer);
    /* The CPU tail: host-pool experts leave the GEMMs' runs and are computed on the CPU. */
    bool ct_posted = false;
    if (ct_ok && !(rows <= 16 && rows * k <= 256 && !op_pgu && rad_cpu_tail_on(c_))) {
        static std::atomic<unsigned> told_issue{0};
        const char* env = std::getenv("RADIANCE_CPU_TAIL");
        const unsigned r = rows > 16 ? 1u : rows * k > 256 ? 2u : op_pgu ? 4u : 8u;
        if (env && *env && *env != '0' && !(told_issue.fetch_or(r) & r))
            std::fprintf(stderr, "radiance: cpu tail: layer %d step not posted: %s (rows %d, top_k %d; said once a process and reason)\n", (int)layer,
                         r == 1u ? "more than 16 rows" : r == 2u ? "rows x top_k above 256" : r == 4u ? "protected experts in this step" : "the tail is not on for this context",
                         (int)rows, (int)k);
    }
    if (ct_ok && rows <= 16 && rows * k <= 256 && !op_pgu && rad_cpu_tail_on(c_)) {
        RadCpuTail d{};
        d.layer = layer;
        d.r0 = r0; d.rows = rows; d.top_k = k; d.n_reg = n_reg;
        d.n_embd = g.n_embd; d.a_group = gin_g;
        d.wq[0] = ct_wq[0]; d.wq[1] = ct_wq[1]; d.wmax = c.n_ff_exp;
        d.parts = ct_parts.data();
        d.format = ct_fmt;
        d.sorted = w.sorted; d.inv = scatter_inv ? w.inv : 0; d.eoff = w.eoff; d.aq = gin_q; d.as = gin_s;
        const int pct = rad_cpu_tail_post(c_, &d);
        if (pct < 0) {
            rad_step_fail(c_, "cpu tail post failed");
            return false;
        }
        ct_posted = pct > 0;
    }
    return ct_posted;
}

/* pass()'s second half: the routed GEMMs, the CPU tail's merge, the gather and the reductions.
 * `ct_posted`: pass_route's post took this pass's host-pool experts. */
inline void MoeQ::pass_experts(RadCtx* c_, int64_t T, int64_t r0, int64_t rows, bool own_ar,
                               const Beside* beside, bool ct_posted) const {
    const int64_t ne = c.n_expert, k = c.top_k;
    const bool shared = op_sgate != 0;
    const PassForm f = pass_form(T, r0, rows);
    const bool rfused = f.rfused, sfused = f.sfused, sh_first = f.sh_first, split_on = f.split_on;
    const int first_local = f.first_local;
    const int64_t n_local = f.n_local;
    const bool rot = c.expert_rot != 0;
    const RadOperand sp = split_on ? praw(split_tok, RAD_I32, 1) : RAD_NONE;
    /* The grouped GEMMs: each table operand is the first handle of its run plus its length; the
     * run layouts are declare()'s, and the cohort launch helper below reads them. */
    /* One grouped GEMM a projection a cohort, over that cohort's window of the routing counts:
     * `eoff` sliced at its base, as the protected experts' pair does, and its own class runs --
     * the handles of a (cohort, class) run are consecutive, so class q's first entry is the place
     * at the cohort's base + q. One cohort is the single launch this layer always made. The list
     * is built for the class count this step serves and no more: a table handle is read only for
     * classes that exist, so a cohort ending near the table's end reads no handle past it. */
    auto issue_cohorts = [&](int which, const std::vector<rad_weight>& wt,
                             const std::vector<rad_weight>& ws, const RadOperand& in_q,
                             const RadOperand& in_s, const RadOperand& out) {
        for (const Cohort& co : cohorts) {
            const int64_t b = co.base;
            const int64_t nq[4] = { (co.len + ncls - 1) / ncls, (co.len + ncls - 2) / ncls,
                                    (co.len + ncls - 3) / ncls, (co.len + ncls - 4) / ncls };
            const RadOperand coff = brow_slice(w.eoff, b, co.len + 1, 1);
            /* `split` only where set, so every other step's operand list carries none. */
            RadOperand o[16];
            size_t n = 0;
            o[n++] = in_q, o[n++] = in_s;
            if (which == 1) o[0].cols = co.view, o[1].cols = co.view_s;
            for (int q = 0; q < (ncls == 4 ? 4 : 2); ++q) {
                if (q == 1) o[n++] = brows(w.sorted, rows * k), o[n++] = coff;
                o[n++] = RAD_WTAB(wt[(size_t)(b + q)], nq[q]);
                o[n++] = RAD_WTAB(ws[(size_t)(b + q)], nq[q]);
            }
            o[n++] = out;
            if (which == 0) o[n - 1].cols = co.view;
            if (split_on) o[n++] = sp;
            rad_issue(c_, co.op[which], o, (int)n, rows);
        }
    };
    const bool use_gu_gated = op_gu_gated && !ct_posted && !split_on && !op_gu_bias;
    const bool use_gu_relu2_fp8 = !use_gu_gated && op_gu_relu2_fp8 && !ct_posted && !split_on &&
                                  !op_gu_bias;
    const bool use_gu_fused = use_gu_gated || use_gu_relu2_fp8;
    if (act_bf16())
        RAD_ISSUE_N(c_, op_gu, rows, brow_slice(w.h.x, r0, rows, g.n_embd),
                    RAD_WTAB(w_gu[0], ne), brows(w.sorted, rows * k), brows(w.eoff, ne + 1),
                    brows(w.egu, rows * k));
    else if (c.cyclic6) {
        /* `split` only where set, as below; the sparse6 tables hold this rank's experts only. */
        const RadOperand o_[] = {
            brow_slice(gin_q, r0, rows, g.n_embd),
            brow_slice(gin_s, r0, rows, g.n_embd / gin_g),
            RAD_WTAB(w_gu[first_local], n_local), RAD_WTAB(w_gus[first_local], n_local),
            brows(w.sorted, rows * k), brows(w.eoff, n_reg + 1), brows(w.egu, rows * k), sp };
        rad_issue(c_, op_gu, o_, (int)(sizeof o_ / sizeof *o_) - (split_on ? 0 : 1), rows);
    } else if (use_gu_fused) {
        for (const Cohort& co : cohorts) {
            const int64_t b = co.base;
            const int64_t n0 = (co.len + 1) / 2, n1 = co.len / 2;
            const RadOperand coff = brow_slice(w.eoff, b, co.len + 1, 1);
            const RadOperand o_[] = {
                brow_slice(gin_q, r0, rows, g.n_embd),
                brow_slice(gin_s, r0, rows, g.n_embd / gin_g),
                RAD_WTAB(w_gu[(size_t)(b + 0)], n0), RAD_WTAB(w_gus[(size_t)(b + 0)], n0),
                brows(w.sorted, rows * k), coff,
                RAD_WTAB(w_gu[(size_t)(b + 1)], n1), RAD_WTAB(w_gus[(size_t)(b + 1)], n1),
                brows(gq_exp.a.cq(), rows * k), brows(gq_exp.a.cs(), rows * k) };
            rad_issue(c_, use_gu_gated ? op_gu_gated : co.op_gu_relu2_fp8, o_,
                      (int)(sizeof o_ / sizeof *o_), rows);
            if (use_gu_gated) break;
        }
    } else
        issue_cohorts(0, w_gu, w_gus, brow_slice(gin_q, r0, rows, g.n_embd),
                      brow_slice(gin_s, r0, rows, g.n_embd / gin_g), brows(w.egu, rows * k));
    if (op_gu_bias)
        RAD_ISSUE_N(c_, op_gu_bias, rows, brows(w.egu, rows * k), RAD_W(w_gu_bias),
                    brows(w.eoff, ne + 1));
    if (shared && !sh_first)
        shared_up(c_, T, r0, rows,
                  (rfused && router_fused_gate) || (sfused && sigmoid_scatter_gate));
    if (beside && beside->fn && r0 == 0) beside->fn(c_, beside->arg);
    if (!use_gu_fused) gq_exp.step(c_, w.egu, rows * k, 0, rows * k);
    if (shared && !(op_sh_gated && rows <= sh_gated_rows)) gq_sh.step(c_, w.sgu, T, r0, rows);
    /* The shared arm's down projection in front of the routed down GEMM on a step of
     * [sh_down_first_lo, sh_down_first_hi] rows. Behind it (below) the two still run together,
     * but the card launches the arm only once every block of the routed GEMM is on it; at a
     * verify step's forty routed rows that is a few microseconds before that GEMM ends, and the
     * gather then waits for the arm. In front, the arm is the ordered launch behind the two
     * quantisers and the routed GEMM starts beside it (it reads nothing the arm writes): the same
     * start for the routed GEMM, and the arm is done long before it. At one row the routed GEMM
     * is a quarter of the blocks, the arm behind it is launched in time, and in front it only
     * delays that GEMM's launch (+0.38% a step), hence the lower bound. The arm's buffers are
     * excluded from sharing (declare), so the order is free. Qwen3.8-Flash-Next at tp 2 with
     * coupling, chain 1 / 2 / 3 (two / three / four rows): -0.28% / -0.21% / -0.25% a step. */
    const bool sh_dn_first = shared && T >= sh_down_first_lo && T <= sh_down_first_hi;
    if (sh_dn_first) sh_down.step(c_, w.sff, w.sout, T, r0, rows);
    if (act_bf16())
        RAD_ISSUE_N(c_, op_dn, rows, brows(w.eff.x, rows * k), RAD_WTAB(w_dn[0], ne),
                    brows(w.sorted, rows * k), brows(w.eoff, ne + 1), brows(w.edn, rows * k));
    else if (c.cyclic6) {
        const RadOperand o_[] = {
            brows(gq_exp.a.cq(), rows * k), brows(gq_exp.a.cs(), rows * k),
            RAD_WTAB(w_dn[first_local], n_local), RAD_WTAB(w_dns[first_local], n_local),
            brows(w.sorted, rows * k), brows(w.eoff, n_reg + 1), brows(w.edn, rows * k), sp };
        rad_issue(c_, op_dn, o_, (int)(sizeof o_ / sizeof *o_) - (split_on ? 0 : 1), rows);
    }
    else
        /* As gate_up: their rows are disjoint and issued in order, so each writes its own and
         * zeroes what no cohort routed. */
        issue_cohorts(1, w_dn, w_dns, brows(gq_exp.a.cq(), rows * k),
                      brows(gq_exp.a.cs(), rows * k), brows(w.edn, rows * k));
    /* The post took the CPU's rows out of the GEMMs above: without the merge they are missing. */
    if (ct_posted && rad_cpu_tail_merge(c_, w.edn, g.n_embd) < 0)
        rad_step_fail(c_, "the CPU tail's merge could not be issued behind its post");
    if (op_dn_bias)
        RAD_ISSUE_N(c_, op_dn_bias, rows, brows(w.edn, rows * k), RAD_W(w_dn_bias),
                    brows(w.eoff, ne + 1));
    /* This layer's streamed experts are consumed; the next layer's copies may start. */
    (void)rad_expert_prefetch_mark(c_);
    /* The protected experts, over the trailing offsets: the quantised down GEMM zeroed their
     * sorted rows as past its live count, and this down GEMM writes them afterwards (ordered by
     * the shared `edn`). */
    if (op_pgu) {
        const int64_t np = (int64_t)prot.size();
        const RadOperand poff = brow_slice(w.eoff, n_reg, np + 1, 1);
        RAD_ISSUE_N(c_, op_pgu, rows, brow_slice(w.h.x, r0, rows, g.n_embd),
                    RAD_WTAB(w_pgu[0], np), brows(w.sorted, rows * k), poff,
                    brows(b_pgu, rows * k));
        gq_prot.step(c_, b_pgu, rows * k, 0, rows * k);
        RAD_ISSUE_N(c_, op_pdn, rows, brows(pff.x, rows * k), RAD_WTAB(w_pdn[0], np),
                    brows(w.sorted, rows * k), poff, brows(w.edn, rows * k));
    }
    if (shared && !sh_dn_first) sh_down.step(c_, w.sff, w.sout, T, r0, rows);
    /* The calibration tap reads the GEMMs' operands and writes nothing they touch, so it does not
     * change the model's output. */
    if (op_gram_gu && !calib_done) {
        if (calib_rows == 0) {
            /* The accumulators are arena memory, so zero them first. */
            rad_memset_async(rad_buf_ptr(c_, b_gram_gu), 0,
                             g.n_embd * g.n_embd * 4, rad_stream(c_));
            rad_memset_async(rad_buf_ptr(c_, b_gram_dn), 0,
                             c.n_ff_exp * c.n_ff_exp * 4, rad_stream(c_));
        }
        if (calib_bf16()) {
            RAD_ISSUE_N(c_, op_gram_gu, rows, brow_slice(w.h.x, r0, rows, g.n_embd), RAD_NONE,
                        brows(b_gram_gu, g.n_embd));
            RAD_ISSUE_N(c_, op_gram_dn, rows * k, brows(w.eff.x, rows * k), RAD_NONE,
                        brows(b_gram_dn, c.n_ff_exp));
        } else {
        RAD_ISSUE_N(c_, op_gram_gu, rows,
                    brow_slice(rot ? w.hr.q : w.h.q, r0, rows, g.n_embd),
                    brow_slice(rot ? w.hr.s : w.h.s, r0, rows,
                               g.n_embd / RAD_SCALE_GROUP),
                    brows(b_gram_gu, g.n_embd));
        RAD_ISSUE_N(c_, op_gram_dn, rows * k,
                    brows(w.eff.q, rows * k), brows(w.eff.s, rows * k),
                    brows(b_gram_dn, c.n_ff_exp));
        }
        {
            const bool rows_on = calib_rows_cap() > 0 && !calib_rows_failed;
            const bool dne_on = op_gram_dne && !calib_dne_failed;
            std::vector<int32_t> off;
            const bool off_ok = (!rows_on && !dne_on) || calib_read_offsets(c_, rows * k, &off);
            if (rows_on) {
                if (off_ok) {
                    calib_rows_pass(c_, r0, rows, off[(size_t)c.n_expert]);
                    if (calib_rows_expert_cap() > 0) calib_rows_experts(c_, off, r0);
                } else {
                    calib_rows_failed = true;
                }
            }
            if (dne_on) {
                if (off_ok) calib_experts_pass(c_, off);
                else calib_dne_failed = true;
            }
        }
        calib_rows += rows;
        if (calib_rows >= c.calib_rows_goal()) {
            const char* dir = c.calib_out_dir();
            const bool a = calib_write_to(c_, b_gram_gu, g.n_embd, calib_rows, gram_gu_stem,
                                          gram_domain, dir);
            const bool bb = calib_write_to(c_, b_gram_dn, c.n_ff_exp, calib_rows * k,
                                           gram_dn_stem, gram_domain, dir);
            const bool ce = !op_gram_dne ||
                            (!calib_dne_failed &&
                             calib_dne.write(dir, gram_dn_stem, c.expert_base, gram_domain,
                                             rad_rank(c_)));
            /* Written: the host sums are done with (a layer's can be gigabytes). */
            calib_dne.acc = {};
            calib_dne.rows = {};
            if (calib_rows_cap() > 0 && !calib_rows_write(dir, rad_rank(c_)))
                std::fprintf(stderr, "radiance: layer %d's calibration rows were not all written\n", layer);
            calib_done = true;
            if (layer == 0)
                std::fprintf(stderr, "radiance: calibration wrote layer Hessians after %lld "
                                     "tokens to %s%s\n", calib_rows, dir,
                             (a && bb && ce) ? "" : ", with errors");
        }
    }

    if (c.calib_exp_hook.fn)
        c.calib_exp_hook.fn(c_, c.calib_exp_hook.arg, layer, r0, rows, *this);

    /* The gather last, since with the fold it reads the shared arm (`sout`, `sgate`); it writes
     * the block's delta into `h.x`. */
    if (op_combine || !gather_taken(g, T, gather_out_rows, gather_out_rows6))
        RAD_ISSUE_N(c_, op_gather, rows, brows(w.edn, rows * k), brow_slice(w.ew, r0, rows, k),
                    brows(gather_inv ? w.inv : w.sorted, rows * k),
                    gfold ? brow_slice(w.sout, r0, rows, g.n_embd) : RAD_NONE,
                    gfold ? brow_slice(w.sgate, r0, rows, 1) : RAD_NONE,
                    brow_slice(op_combine ? w.moe : w.h.x, r0, rows, g.n_embd));
    if (op_moe_ar)
        RAD_ISSUE_N(c_, op_moe_ar, rows * g.n_embd,
                    brow_slice(w.moe, r0, rows, g.n_embd), RAD_NONE);
    if (op_shared_ar)
        RAD_ISSUE_N(c_, op_shared_ar, rows * g.n_embd,
                    brow_slice(w.sout, r0, rows, g.n_embd), RAD_NONE);
    if (op_combine)
        RAD_ISSUE_N(c_, op_combine, rows, brow_slice(w.moe, r0, rows, g.n_embd),
                    brow_slice(w.sout, r0, rows, g.n_embd),
                    brow_slice(w.h.x, r0, rows, g.n_embd));

    /* A write that takes the all-reduce does it once for the whole step, deciding on T, so this
     * pass must ask with T, not its own rows. */
    if (own_ar && issues_ar(T, rows)) issue_ar(c_, r0, rows, false);
    if (op_add)
        RAD_ISSUE_N(c_, op_add, rows, brow_slice(w.x, r0, rows, g.n_embd),
                    brow_slice(w.h.x, r0, rows, g.n_embd),
                    brow_slice(w.x, r0, rows, g.n_embd));
}

/* One pass of the per-expert tap. The scatter's expert offsets are copied back first (they decide
 * the launches); then the scratch is zeroed, each expert's run of the `slots` sorted rows is summed
 * into its square, and the scratch is copied back and added on the host. Both syncs are on the
 * block's stream with nothing issued after the tap, so the transient scratch never overlaps a live
 * buffer's use. */
inline bool MoeQ::calib_read_offsets(RadCtx* c_, int64_t slots, std::vector<int32_t>* off) const {
    const int64_t ne = c.n_expert;
    const RadStream s = rad_stream(c_);
    off->assign((size_t)(ne + 1), 0);
    if (rad_memcpy_async(off->data(), rad_buf_ptr(c_, w.eoff), (ne + 1) * 4, s) < 0 || rad_stream_sync(s) < 0) {
        std::fprintf(stderr, "radiance: layer %d's expert offsets could not be read; the per-expert "
                             "calibration and the row samples stop\n", layer);
        return false;
    }
    if ((*off)[0] != 0 || (*off)[(size_t)ne] < 0 || (*off)[(size_t)ne] > slots) {
        std::fprintf(stderr, "radiance: layer %d's expert offsets end at %d of %lld sorted rows; "
                             "the per-expert calibration and the row samples stop\n",
                     layer, (*off)[(size_t)ne], (long long)slots);
        return false;
    }
    return true;
}

inline void MoeQ::calib_experts_pass(RadCtx* c_, const std::vector<int32_t>& off) const {
    const int64_t ne = c.n_expert, K = c.n_ff_exp;
    const RadStream s = rad_stream(c_);
    if (calib_dne.ne == 0) calib_dne.init(ne, K);

    const int64_t bytes = ne * K * K * 4;
    float* staging = calib_staging(c_, bytes);
    if (!staging) { calib_dne_failed = true; return; }
    void* scratch = rad_buf_ptr(c_, b_gram_dne);
    rad_memset_async(scratch, 0, bytes, s);
    for (int64_t e = 0; e < ne; ++e) {
        const int64_t r0 = off[(size_t)e], n = off[(size_t)e + 1] - r0;
        if (n <= 0) continue;
        if (calib_bf16())
            RAD_ISSUE_N(c_, op_gram_dne, n, brow_slice(w.eff.x, r0, n, K), RAD_NONE,
                        brow_slice(b_gram_dne, e * K, K, K));
        else
            RAD_ISSUE_N(c_, op_gram_dne, n, brow_slice(w.eff.q, r0, n, K),
                        brow_slice(w.eff.s, r0, n, K / RAD_SCALE_GROUP),
                        brow_slice(b_gram_dne, e * K, K, K));
        calib_dne.rows[(size_t)e] += n;
    }
    rad_memcpy_async(staging, scratch, bytes, s);
    rad_stream_sync(s);
    calib_dne.add(staging);
}

/* The pooled taps' rows: the pass's `rows` tokens' gate_up input (the quantised codes the experts read
 * when they are not bf16) and its sorted down-input rows, the operands of the Gram taps. `live` is
 * `eoff[n_expert]`, the slots routed to this rank's own experts: under expert parallelism (each rank
 * holds whole experts) about a world-th of `rows * top_k`, the rest of the plane being zeros or stale
 * values, so a reservoir over all of it would hold mostly empty rows (the pooled Gram, which sums
 * them, is unaffected). */
inline void MoeQ::calib_rows_pass(RadCtx* c_, int64_t r0, int64_t rows, int64_t live) const {
    const int64_t E = g.n_embd, K = c.n_ff_exp;
    if (calib_bf16()) {
        rows_gu.offer_bf16(c_, w.h.x, r0, rows, E, E);
        rows_dn.offer_bf16(c_, w.eff.x, 0, live, K, K);
    } else {
        const ActQ& hq = c.expert_rot ? w.hr : w.h;
        rows_gu.offer_q8(c_, hq.q, hq.s, rows, E, RAD_SCALE_GROUP, RowCodes::FP8E4M3, r0);
        rows_dn.offer_q8(c_, w.eff.q, w.eff.s, live, K, RAD_SCALE_GROUP, RowCodes::FP8E4M3, 0);
    }
}

/* Each routed expert's rows of this pass, from the offsets the Gram tap has already read: the sorted
 * down-input rows [off[e], off[e + 1]) and the gate_up input of the tokens they came from (sorted row i
 * gathers token `sorted[i] / top_k` of the pass). One wait for every expert. */
inline void MoeQ::calib_rows_experts(RadCtx* c_, const std::vector<int32_t>& off, int64_t r0) const {
    const int64_t ne = c.n_expert, k = c.top_k, E = g.n_embd, K = c.n_ff_exp, slots = off[(size_t)ne];
    if ((int64_t)rows_e_dn.size() != ne) {
        rows_e_dn.assign((size_t)ne, CalibRows{});
        rows_e_gu.assign((size_t)ne, CalibRows{});
        for (CalibRows& r : rows_e_dn) r.cap = calib_rows_expert_cap();
        for (CalibRows& r : rows_e_gu) r.cap = calib_rows_expert_cap();
    }
    if (slots <= 0) return;
    const RadStream s = rad_stream(c_);
    std::vector<int32_t> tok((size_t)slots);
    if (rad_memcpy_async(tok.data(), rad_buf_ptr(c_, w.sorted), slots * 4, s) < 0 || rad_stream_sync(s) < 0) {
        std::fprintf(stderr, "radiance: layer %d: reading the sorted rows failed; the per-expert row samples stop\n", layer);
        for (CalibRows& r : rows_e_dn) r.failed = true;
        for (CalibRows& r : rows_e_gu) r.failed = true;
        return;
    }
    const bool bf16 = calib_bf16();
    const uint8_t* hx = bf16 ? static_cast<const uint8_t*>(rad_buf_ptr(c_, w.h.x)) : nullptr;
    const uint8_t* ex = bf16 ? static_cast<const uint8_t*>(rad_buf_ptr(c_, w.eff.x)) : nullptr;
    const ActQ& hq = c.expert_rot ? w.hr : w.h;
    const int8_t* hqq = bf16 ? nullptr : static_cast<const int8_t*>(rad_buf_ptr(c_, hq.q));
    const uint8_t* hqs = bf16 ? nullptr : static_cast<const uint8_t*>(rad_buf_ptr(c_, hq.s));
    const int8_t* eq = bf16 ? nullptr : static_cast<const int8_t*>(rad_buf_ptr(c_, w.eff.q));
    const uint8_t* es = bf16 ? nullptr : static_cast<const uint8_t*>(rad_buf_ptr(c_, w.eff.s));
    RowStager st(c_);
    std::vector<int64_t> src;
    const bool down = calib_rows_expert_down();
    for (int64_t e = 0; e < ne; ++e) {
        const int64_t first = off[(size_t)e], n = off[(size_t)e + 1] - first;
        if (n <= 0) continue;
        src.resize((size_t)n);
        for (int64_t j = 0; j < n; ++j) src[(size_t)j] = r0 + tok[(size_t)(first + j)] / k;
        if (bf16) {
            if (down) st.bf16(rows_e_dn[(size_t)e], ex, first, n, K, K);
            st.bf16(rows_e_gu[(size_t)e], hx, 0, n, E, E, src.data());
        } else {
            if (down) st.q8(rows_e_dn[(size_t)e], eq, es, first, n, K, RAD_SCALE_GROUP, RowCodes::FP8E4M3);
            st.q8(rows_e_gu[(size_t)e], hqq, hqs, 0, n, E, RAD_SCALE_GROUP, RowCodes::FP8E4M3, src.data());
        }
    }
    st.flush();
}

/* The row files, next to the Grams' (calib_write_to, CalibExperts::write): the sample is released once written. */
inline bool MoeQ::calib_rows_write(const char* dir, int rank) const {
    /* After a failure the samples are of passes the Grams saw differently: no files. */
    bool ok = !calib_rows_failed;
    if (ok) {
        ok = rows_gu.write(dir, gram_gu_stem, rank, gram_domain);
        ok = rows_dn.write(dir, gram_dn_stem, rank, gram_domain) && ok;
        for (size_t e = 0; e < rows_e_dn.size(); ++e) {
            char what[256];
            std::snprintf(what, sizeof what, "%s.%lld", gram_dn_stem, (long long)(c.expert_base + (int64_t)e));
            if (calib_rows_expert_down()) ok = rows_e_dn[e].write(dir, what, rank, gram_domain) && ok;
            std::snprintf(what, sizeof what, "%s.%lld", gram_gu_stem, (long long)(c.expert_base + (int64_t)e));
            ok = rows_e_gu[e].write(dir, what, rank, gram_domain) && ok;
        }
    }
    rows_gu = CalibRows{};
    rows_dn = CalibRows{};
    rows_e_gu.clear();
    rows_e_dn.clear();
    return ok;
}

inline void MoeQ::step(RadCtx* c_, const RadBatch* batch, bool ext_scatter) const {
    vl_mask_ = batch->vl_mask;
    const int64_t T = batch->n_tok, ck = batch->ckpt_cut;
    const bool cut = ck > 0 && ck < T && batch->ckpt_cu;
    if (cut && T > c.rows) {
        /* A checkpoint inside a step wider than a pass: the passes start again at the checkpoint
         * (as HyperConn::read_pieces does), so the rows before it are passed as a chunk ending
         * there passes them, and the rows after it as the next chunk would. */
        for (int64_t a = 0; a < T; a = ck > a ? ck : T) {
            const int64_t b = ck > a ? ck : T;
            for (int64_t r0 = a; r0 < b; r0 += c.rows)
                pass(c_, T, r0, b - r0 < c.rows ? b - r0 : c.rows, true, nullptr, ext_scatter);
        }
        route_report(c_);
        return;
    }
    /* One pass over the whole step: `split` gives the rows before the checkpoint runs of their
     * own (split_tok). */
    split_tok = cut ? batch->ckpt_cu + 1 : nullptr;
    step_rows(c_, T, nullptr, ext_scatter);
    split_tok = nullptr;
}

inline void MoeQ::step(RadCtx* c_, const RadBatch* batch, const Beside& beside) const {
    vl_mask_ = batch->vl_mask;
    step_rows(c_, batch->n_tok, &beside);
}

/* step() as one pass (T <= c.rows), cut in two at the CPU tail's post; split_tok and the post's
 * answer carry over to step_experts. */
inline void MoeQ::step_route(RadCtx* c_, const RadBatch* batch) const {
    vl_mask_ = batch->vl_mask;
    const int64_t T = batch->n_tok, ck = batch->ckpt_cut;
    split_tok = ck > 0 && ck < T && batch->ckpt_cu ? batch->ckpt_cu + 1 : nullptr;
    step_route_rows(c_, T);
}
inline void MoeQ::step_route_rows(RadCtx* c_, int64_t T) const {
    split_posted_ = false;
    if (T > c.rows) {
        char why[160];
        std::snprintf(why, sizeof why, "moe layer %d: a split step of %lld rows is wider than "
                      "the block's pass of %lld", layer, (long long)T, (long long)c.rows);
        rad_step_fail(c_, why);
        split_tok = nullptr;
        return;
    }
    split_posted_ = pass_route(c_, T, 0, T, false);
}

inline void MoeQ::step_experts(RadCtx* c_, const RadBatch* batch) const {
    step_experts_rows(c_, batch->n_tok);
}
inline void MoeQ::step_experts_rows(RadCtx* c_, int64_t T) const {
    if (T > c.rows) return;   /* step_route failed the step */
    pass_experts(c_, T, 0, T, true, nullptr, split_posted_);
    split_tok = nullptr;
    split_posted_ = false;
    route_report(c_);
}

inline void MoeQ::step_rows(RadCtx* c_, int64_t T, const Beside* beside, bool ext_scatter) const {
    for (int64_t r0 = 0; r0 < T; r0 += c.rows) {
        const int64_t n = (T - r0 < c.rows) ? (T - r0) : c.rows;
        pass(c_, T, r0, n, true, beside, ext_scatter);
    }
    route_report(c_);
}

inline void MoeQ::route_report(RadCtx* c_) const {
    /* ---- Hand the routing to the heat engine. `rad_route_report` copies the histogram back
     * asynchronously and the engine consumes it next step, so the compute stream is not blocked
     * (spec §5.5). Without it, expert-tiered placement has nothing to promote on.
     *
     * It reports the last pass, which is the whole step by default (`c.rows` is the prefill
     * chunk). With more passes it is a sample, adequate for a popularity estimate.
     *
     * `expert_w` stays null: RadRouting declares it `const float*` but these weights are bf16
     * (f32 under the sigmoid router). Nothing in the core reads it (the heat engine uses
     * `expert_count`). */
    /* The router kernel writes the block's own ecnt buffer (w.ecnt) every pass, so report THAT
     * pointer: a consumer reading it stream-ordered (the file stager's trigger runs after this
     * layer's router on the same stream) sees this pass's counts. Reporting rad_route_counts'
     * row instead names a buffer the router never writes; the pointer then equals the report's
     * destination row, the copy here is skipped, and the row stays zero -- which the file stager
     * read as "no expert routed" and skipped every layer's weights (NaN logits, empty text).
     * Copying w.ecnt into the row (the pointers now differ) also feeds the heat engine real
     * histograms instead of the zeros it saw before. With a routing table (Wire::ecnt_pitch) the
     * router did write the core's row, as a declared operand, and the report copies nothing. */
    moe_debug_weights(c_, layer, c.top_k, w.ids, w.ew, c.sigmoid_router != 0 || c.ext_router != 0);
    RadRouting r{};
    r.expert_ids    = (const int32_t*)rad_buf_ptr(c_, w.ids);
    r.expert_w      = nullptr;
    r.expert_count  = (const int32_t*)rad_buf_ptr(c_, w.ecnt) + (int64_t)layer * w.ecnt_pitch;
    r.sorted_tok    = (const int32_t*)rad_buf_ptr(c_, w.sorted);
    r.expert_offset = (const int32_t*)rad_buf_ptr(c_, w.eoff);
    r.top_k         = c.top_k;
    r.n_expert      = c.n_expert;
    rad_route_report(c_, layer, &r);
}

}  /* namespace arch */
}  /* namespace rad */

#endif /* RAD_BLOCK_MOE_Q_H */
