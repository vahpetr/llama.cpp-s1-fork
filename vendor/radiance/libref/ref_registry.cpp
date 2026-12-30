/* ref_registry.cpp -- libref's op schemas and kernel rows.
 *
 * The schemas are the authoritative copy of the conventional op vocabulary; docs/OPS.md is their
 * prose form (spec §17). The core never learns op names, but ref can only implement ops it knows,
 * so an architecture plugin using only these ops is guaranteed a fallback and an oracle. Adding an
 * op means a row here plus a host implementation; no core file changes.
 *
 * The first plugin in hierarchy order to declare an op fixes its schema, and ref sits last, so a
 * faster plugin's schema wins and ref's must agree. Arguments are positional, so disagreeing
 * schemas would silently give the same call different meanings (spec §2.3). Operand orders follow
 * docs/OPS.md; deviations are marked in the deviating row's doc string.
 *
 * The kernel rows are deliberately unconstrained: every extent is read off the operands, and ref
 * must match anything. The exception is kv_store, which must be told the paged block size and so
 * carries `block_size >= 1`; that admits every value and refuses only a query that omits the key
 * (an absent key fails a constraint, rad_util.cpp's constraint_holds). attn_paged carries the same
 * constraint, but there `block_size` is RAD_DERIVED, so it is skipped during matching and ref reads
 * the block size off the cache tensor.
 *
 * spec §7.2 has the block manager read the KV block size from the resolved attention kernel's
 * constraints. libr4d answers `block_size == 16`; ref answers "any", so a core resolving attention
 * to ref alone must pick, and 16 is the value the project is built around.
 *
 * Everything is domain HOST at priority 0; a device-side reference would be a separate row.
 */
#include "ref_common.h"
#include "rad_op_schemas.h"
#include "ref_ops.h"
#include "rad_host_planes.h"
#include "rad_abi_layout.h"

static const RadConstraint cPagedBlock[] = { RAD_CGE("block_size", 1) };

/* ================================================================== the kernel table */
/* One row per op. `shape` is the same on every row, since ref refuses no geometry; --debug-graph
 * prints it beside the warning that an op fell through to ref. */
#define SHAPE_ANY "any: every extent is read off the operands, strides included"

/* The operand-description hook (`RadKernelInfo::opd_shape`, rad_abi.h) is pasted from the launch
 * name as `fn ## _shape` (see ref_ops.h), so a row without one fails to link. The implementations
 * are in libref/ref_shapes.cpp.
 *
 * Every launch first passes ref_check_dtypes (below), so an operand libref cannot read or store
 * is refused rather than read as zeros.
 *
 * No tunables on any row: the oracle has one implementation per op, so its answer never depends on
 * a variant. The three nulls are tunables, n_tunables and tune_valid. */
static bool ref_readable(uint32_t dt) {
    switch (dt) {
        case RAD_F32: case RAD_F16: case RAD_BF16: case RAD_F8E4M3: case RAD_F8E5M2:
        case RAD_I8: case RAD_U8: case RAD_BOOL: case RAD_I16: case RAD_U16: case RAD_I32:
        case RAD_U32: case RAD_I64: case RAD_I4: case RAD_I2: case RAD_FP4E2M1: case RAD_E8M0:
        case RAD_I4R: case RAD_I6R:   /* the rotated caches' rows: bytes, read through abi/rad_kv_i4r.h */
            return true;
        default:
            return false;
    }
}
static bool ref_storable(uint32_t dt) {
    switch (dt) {
        case RAD_F32: case RAD_F16: case RAD_BF16: case RAD_F8E4M3: case RAD_F8E5M2:
        case RAD_I8: case RAD_U8: case RAD_BOOL: case RAD_I16: case RAD_U16: case RAD_I32:
        case RAD_U32: case RAD_I64: case RAD_I4: case RAD_I2: case RAD_FP4E2M1:
        case RAD_I4R: case RAD_I6R:
            return true;
        default:
            return false;
    }
}

/* A weight operand stored in the joined form of abi/rad_planes.h, or a table whose first entry is:
 * its dtype is the first plane's, and the kernel reads each plane by the dtype its entry names. */
static bool ref_joined_weight(const RadTensor& t, int role) {
    if (role != RAD_OPD_WEIGHT && role != RAD_OPD_WTAB) return false;
    const void* p = t.data;
    if (role == RAD_OPD_WTAB && t.rank >= 1 && t.stride[0] == 0)
        p = t.shape[0] > 0 ? ((void* const*)t.data)[0] : nullptr;
    return rad_planes_header(p) != nullptr;
}

/* RAD_E_DTYPE for a present operand whose dtype ref_common.h's ld_dt cannot read (an input) or
 * st_dt cannot store (an output): those return zero and drop the store, which would make a call
 * on an unsupported format return RAD_OK with a wrong answer. A joined weight is left to its
 * kernel, which refuses the planes it does not compute. */
static int ref_check_dtypes(const char* op, const RadArgs* a) {
    if (!a) return RAD_E_INVAL;
    const RadOpSchema* sc = rad_op_schema_find(op);
    if (!sc) return RAD_E_NOKERNEL;
    const int n = a->n_t < sc->n_operands ? a->n_t : sc->n_operands;
    for (int i = 0; i < n; ++i) {
        const RadTensor& t = a->t[i];
        if (!t.data) continue;
        const int role = sc->operands[i].role;
        if (role != RAD_OPD_OUT && !ref_readable(t.dtype) && !ref_joined_weight(t, role))
            return RAD_E_DTYPE;
        if ((role == RAD_OPD_OUT || role == RAD_OPD_INOUT) && !ref_storable(t.dtype))
            return RAD_E_DTYPE;
    }
    return RAD_OK;
}

#define ROW(nm, opname, fam, what, dts, cons, ncons, init, fini, fn, scr)                        \
    { nm, opname, fam, what, SHAPE_ANY, dts, RAD_DOMAIN_HOST, 0,                                 \
      cons, ncons, nullptr, 0, nullptr, init, fini,                                              \
      [](const RadArgs* a, RadStream s) -> int {                                                 \
          const int rc = ref_check_dtypes(opname, a);                                            \
          return rc < 0 ? rc : fn(a, s);                                                         \
      },                                                                                         \
      scr, nullptr, nullptr, fn##_shape }

#define SIMPLE(nm, opname, fam, what, dts, fn)                                                   \
    ROW(nm, opname, fam, what, dts, nullptr, 0, nullptr, nullptr, fn, nullptr)

/* SIMPLE with RadKernelInfo::capabilities set. */
#define SIMPLE_CAPS(nm, opname, fam, what, dts, fn, caps)                                        \
    { nm, opname, fam, what, SHAPE_ANY, dts, RAD_DOMAIN_HOST, 0,                                 \
      nullptr, 0, nullptr, 0, nullptr, nullptr, nullptr,                                         \
      [](const RadArgs* a, RadStream s) -> int {                                                 \
          const int rc = ref_check_dtypes(opname, a);                                            \
          return rc < 0 ? rc : fn(a, s);                                                         \
      },                                                                                         \
      nullptr, nullptr, nullptr, fn##_shape, nullptr, nullptr, caps }

/* A grouped GEMM row with the codebook experts' layout hooks (abi/rad_host_planes.h). */
#define ROW_CB(nm, opname, fam, what, dts, fn)                                                   \
    { nm, opname, fam, what, SHAPE_ANY, dts, RAD_DOMAIN_HOST, 0,                                 \
      nullptr, 0, nullptr, 0, nullptr, nullptr, nullptr,                                         \
      [](const RadArgs* a, RadStream s) -> int {                                                 \
          const int rc = ref_check_dtypes(opname, a);                                            \
          return rc < 0 ? rc : fn(a, s);                                                         \
      },                                                                                         \
      nullptr, rad_host_planes::host_moe_cb_layout<true>,                                        \
      rad_host_planes::host_moe_cb_relayout<true>, fn##_shape,                                   \
      rad_host_planes::host_moe_cb_unrelayout<true> }

/* gemm_nt_q's zero-point grids read their codes as `b`: u2, u4 or u5, which ld_dt does not read
 * and every other op refuses. The grid's own path reads them (ref_gemm.cpp: gemm_zp), so they pass
 * the check there and only there. */
static int ref_check_gemm_q(const char* op, const RadArgs* a) {
    const rad_host_planes::ZpGrid* zg =
        a ? rad_host_planes::zp_grid(rad_param_gets(a->p, a->n_p, "dtype", nullptr)) : nullptr;
    if (!zg || a->n_t < 3 || !a->t[2].data || a->t[2].dtype != zg->codes)
        return ref_check_dtypes(op, a);
    RadArgs b = *a;
    RadTensor t[16];
    if (a->n_t > 16) return RAD_E_INVAL;
    for (int i = 0; i < a->n_t; ++i) t[i] = a->t[i];
    t[2].data = nullptr;
    b.t = t;
    return ref_check_dtypes(op, &b);
}

/* A row whose weight operands may be joined over several planes (abi/rad_host_planes.h): its
 * layout hooks, and the dtype check its launch passes first. */
#define ROWL(nm, opname, fam, what, dts, check, fn, lay)                                          \
    { nm, opname, fam, what, SHAPE_ANY, dts, RAD_DOMAIN_HOST, 0,                                 \
      nullptr, 0, nullptr, 0, nullptr, nullptr, nullptr,                                         \
      [](const RadArgs* a, RadStream s) -> int {                                                 \
          const int rc = check(opname, a);                                                       \
          return rc < 0 ? rc : fn(a, s);                                                         \
      },                                                                                         \
      nullptr, lay, rad_host_planes::host_relayout_planes<lay>, fn##_shape,                      \
      rad_host_planes::host_unrelayout_planes<lay> }

/* gemm_nt_q's row: the hooks above with dtype m2xfp4 answered first (ref_m2xfp4.cpp). */
int ref_gemm_nt_q_m2(const RadArgs*, RadStream);
REF_SHAPE_FN(ref_gemm_nt_q_m2);
int ref_layout_gemm_q_m2(const RadParam*, int, int, const RadEncoding*, const int*,
                         const RadTensor*, int, RadLayout*);
int ref_relayout_gemm_q_m2(const RadParam*, int, int, const RadEncoding*, const int*,
                           const RadTensor*, int, void*, int64_t);
int ref_unrelayout_gemm_q_m2(const RadParam*, int, int, const RadEncoding*, const int*,
                             const void*, int64_t, const RadTensor*, int);
#define ROWL_GQ(nm, opname, fam, what, dts, check, fn, lay, rel, unrel)                           \
    { nm, opname, fam, what, SHAPE_ANY, dts, RAD_DOMAIN_HOST, 0,                                 \
      nullptr, 0, nullptr, 0, nullptr, nullptr, nullptr,                                         \
      [](const RadArgs* a, RadStream s) -> int {                                                 \
          const int rc = check(opname, a);                                                       \
          return rc < 0 ? rc : fn(a, s);                                                         \
      },                                                                                         \
      nullptr, lay, rel, fn##_shape, unrel }
/* A row whose kernel checks its own operands' dtypes (codes the generic reader does not read, such
 * as u4) and reads its weights as stored: no layout hooks, so a table on the file tier is read in
 * place. */
#define ROW_OWN(nm, opname, fam, what, dts, fn)                                                  \
    { nm, opname, fam, what, SHAPE_ANY, dts, RAD_DOMAIN_HOST, 0,                                 \
      nullptr, 0, nullptr, 0, nullptr, nullptr, nullptr, fn,                                     \
      nullptr, nullptr, nullptr, fn##_shape, nullptr }

#define DT_FLOAT "bf16 f16 f32 fp8_e4m3 fp8_e5m2 i8 i32, chosen per operand from its own dtype"
#define DT_ANY   "any dtype rad_types.h names, per operand"
#define DT_FLOAT_CB \
    DT_FLOAT "; or u4 / u5 / u6 codes into an f32 table, joined (w4nl* / w5nl* / w6nl*)"

#ifdef REF_HAVE_GGML
extern "C" int ref_ggml_layout(const RadParam*, int, int, const RadEncoding*, const int*,
                               const RadTensor*, int, RadLayout*);
extern "C" int ref_ggml_relayout(const RadParam*, int, int, const RadEncoding*, const int*,
                                 const RadTensor*, int, void*, int64_t);
extern "C" int ref_ggml_unrelayout(const RadParam*, int, int, const RadEncoding*, const int*,
                                   const void*, int64_t, const RadTensor*, int);
/* A GEMM over llama.cpp's native blocks (ref_ggml.cpp): the hooks relayout the type's planes into
 * its blocks, and the kernel checks its own operands (the weight is u8 blocks or a float logical
 * form, which the generic dtype check does not describe). */
#define ROW_GGML(nm, opname, fam, what, dts, fn)                                                 \
    { nm, opname, fam, what, SHAPE_ANY, dts, RAD_DOMAIN_HOST, 0,                                 \
      nullptr, 0, nullptr, 0, nullptr, nullptr, nullptr, fn,                                     \
      nullptr, ref_ggml_layout, ref_ggml_relayout, fn##_shape, ref_ggml_unrelayout }
#endif

static const RadKernelInfo kKernels[] = {
SIMPLE("ref_flow_unipc_step", "flow_unipc_step", "elem",
       "flow-prediction UniPC BH2 corrector and predictor", DT_FLOAT, ref_flow_unipc_step),

SIMPLE("ref_timestep_embed_f64", "timestep_embed_f64", "elem", "FP64 sinusoidal timestep embedding",
       "f32", ref_timestep_embed_f64),

SIMPLE("ref_wan_vae_frame_cu", "wan_vae_frame_cu", "elem",
       "Wan VAE per-frame attention offsets.", "i32", ref_wan_vae_frame_cu),
SIMPLE("ref_wan_vae_history", "wan_vae_history", "elem", "Wan VAE causal history", "bf16",
       ref_wan_vae_history),
SIMPLE("ref_wan_vae_expand", "wan_vae_expand", "elem", "Wan VAE temporal shuffle and shortcut",
       "bf16", ref_wan_vae_expand),

SIMPLE("ref_wan_unpatch", "wan_unpatch", "elem", "Wan patch velocity to voxel velocity", "bf16/f32",
       ref_wan_unpatch),

SIMPLE("ref_wan_mod_norm", "wan_mod_norm", "norm", "Wan's timestep-modulated layer normalization",
       "f32 input, f32 or bf16 output", ref_wan_mod_norm),
SIMPLE("ref_wan_gated_add", "wan_gated_add", "elem", "Wan's FP32 residual update",
       "f32 state and bf16 update", ref_wan_gated_add),

SIMPLE("ref_wan_rope_table", "wan_rope_table", "elem", "Wan rotary coefficients", "f32",
       ref_wan_rope_table),
SIMPLE("ref_wan_rope", "wan_rope", "elem", "Wan rotary on queries and keys", "bf16/f32",
       ref_wan_rope),
SIMPLE("ref_attn_dense_ref", "attn_dense_ref", "attn", "dense attention with reference key bias",
       DT_FLOAT, ref_attn_dense_ref),

SIMPLE("ref_rmsnorm", "rmsnorm", "norm", "root-mean-square norm with a gain", DT_FLOAT,
       ref_rmsnorm),
SIMPLE("ref_rmsnorm_p", "rmsnorm_p", "norm", "weightless RMS norm (no gain, plain x/rms)", DT_FLOAT,
       ref_rmsnorm_p),
SIMPLE("ref_rmsnorm_add", "rmsnorm_add", "norm", "residual add then RMS norm", DT_FLOAT,
       ref_rmsnorm_add),
SIMPLE("ref_hc_enter", "hc_enter", "norm", "gated residual entry: hc copies of x", DT_FLOAT,
       ref_hc_enter),
SIMPLE("ref_mhc_pre", "mhc_pre", "norm", "manifold residual gates and Sinkhorn mixing", DT_FLOAT,
       ref_mhc_pre),
SIMPLE("ref_mhc_pre_partial", "mhc_pre_partial", "norm", "manifold residual projection partials",
       DT_FLOAT,
       ref_mhc_pre_partial),
SIMPLE("ref_mhc_pre_finish", "mhc_pre_finish", "norm",
       "manifold residual gates from projection partials", DT_FLOAT,
       ref_mhc_pre_finish),
SIMPLE("ref_mhc_post", "mhc_post", "norm", "manifold residual source-to-destination update",
       DT_FLOAT,
       ref_mhc_post),
SIMPLE("ref_mhc_contract", "mhc_contract", "norm", "mean of manifold residual streams", DT_FLOAT,
       ref_mhc_contract),
SIMPLE("ref_mhc_mix", "mhc_mix", "norm",
       "manifold residual gates and Sinkhorn mixing, pre gates out", DT_FLOAT,
       ref_mhc_mix),
SIMPLE("ref_mhc_collapse", "mhc_collapse", "norm",
       "manifold residual streams collapsed by given gates", DT_FLOAT,
       ref_mhc_collapse),
SIMPLE("ref_mhc_head", "mhc_head", "norm", "learned mHC contraction of manifold residual streams",
       DT_FLOAT, ref_mhc_head),
SIMPLE("ref_kda_update", "kda_update", "gdn",
       "bounded per-channel delta recurrence and candidate rollback", DT_FLOAT,
       ref_kda_update),
SIMPLE("ref_ssd_update", "ssd_update", "gdn",
       "Mamba-2 scalar-decay recurrence and candidate rollback", DT_FLOAT,
       ref_ssd_update),
SIMPLE("ref_gdp_update", "gdp_update", "gdn",
       "gated DeltaProduct, n Householder steps a token, and candidate rollback", DT_FLOAT,
       ref_gdp_update),
SIMPLE("ref_gdp_chunk", "gdp_chunk", "gdn",
       "gated DeltaProduct prefill in the chunked WY form", DT_FLOAT,
       ref_gdp_chunk),
ROWL("ref_hc_read", "hc_read", "norm",
     "gated residual read: grouped norm, low-rank gate, stream mix",
     DT_FLOAT ", or mixing matrices of E4M3 / int8 codes with a scale plane, joined",
     ref_check_dtypes, ref_hc_read, rad_host_planes::host_layout_hc),
ROWL("ref_mtp_enter", "mtp_enter", "norm",
     "MTP head entry: two norms, a per-sub-stream fc and a broadcast fc",
     DT_FLOAT ", or fc matrices of E4M3 / int8 codes with a scale plane, joined",
     ref_check_dtypes, ref_mtp_enter, rad_host_planes::host_layout_mtp),
SIMPLE("ref_hc_write", "hc_write", "norm", "gated residual write: h[s] += inj[s] * y",
       DT_FLOAT, ref_hc_write),
ROWL("ref_hc_write_read", "hc_write_read", "norm",
     "the previous connection's write, then the gated residual read: hc_write and hc_read in order",
     DT_FLOAT ", or mixing matrices of E4M3 / int8 codes with a scale plane, joined",
     ref_check_dtypes, ref_hc_write_read, rad_host_planes::host_layout_hc),
SIMPLE_CAPS("ref_hc_project", "hc_project", "norm",
            "control vector: project (on > 0) or add (on < 0) over hc streams",
            DT_FLOAT, ref_hc_project,
            RAD_KERNEL_CAP_CVEC_ROW_OFFSET | RAD_KERNEL_CAP_CVEC_ADD),
SIMPLE("ref_hc_cast_route", "hc_cast_route", "norm",
       "sequence-latched CAST activation router with optional OOD abstention",
       DT_FLOAT, ref_hc_cast_route),
SIMPLE("ref_hc_cast_add", "hc_cast_add", "norm",
       "sequence-latched CAST expert steering",
       DT_FLOAT, ref_hc_cast_add),
SIMPLE("ref_hc_token_gate_eval", "hc_token_gate_eval", "norm",
       "per-token multi-gate cosine soft-ramp evaluator",
       DT_FLOAT, ref_hc_token_gate_eval),
SIMPLE("ref_hc_token_gate_pid", "hc_token_gate_pid", "norm",
       "rollback-exact rolling-window leaky-PID controller over row_gates",
       DT_ANY, ref_hc_token_gate_pid),
SIMPLE("ref_hc_token_gate_add", "hc_token_gate_add", "norm",
       "per-token multi-gate steering over hc streams",
       DT_FLOAT, ref_hc_token_gate_add),
SIMPLE("ref_hc_cast_tgate_add", "hc_cast_tgate_add", "norm",
       "fused CAST sequence-latched and per-token multi-gate steering",
       DT_FLOAT, ref_hc_cast_tgate_add),
SIMPLE("ref_layernorm", "layernorm", "norm", "layer norm with gain and bias", DT_FLOAT,
       ref_layernorm),
SIMPLE("ref_grid_embed", "grid_embed", "elem",
       "bilinear resample of a learned position grid, added in", DT_FLOAT, ref_grid_embed),
SIMPLE("ref_grid_embed_pad", "grid_embed_pad", "elem",
       "half-pixel bilinear resample of a position grid, zero-padded taps, added in", DT_FLOAT,
       ref_grid_embed_pad),
SIMPLE("ref_window_order", "window_order", "elem",
       "the window-attention permutation of one pass, from its coordinates", DT_ANY,
       ref_window_order),
SIMPLE("ref_grid_embed_aa", "grid_embed_aa", "elem",
       "antialiased half-pixel bilinear resample of a position grid, added in", DT_FLOAT,
       ref_grid_embed_aa),
SIMPLE("ref_grid_embed_cpe", "grid_embed_cpe", "elem",
       "half-pixel bilinear resample of a position grid onto a square, cropped, added in", DT_FLOAT,
       ref_grid_embed_cpe),
SIMPLE("ref_grid_embed_hw", "grid_embed_hw", "elem",
       "half-pixel bilinear resample of a position grid onto the grid's own height and width, "
       "added in", DT_FLOAT, ref_grid_embed_hw),
SIMPLE("ref_posemb_resample", "posemb_resample", "elem",
       "bilinear resample of a position table to a T_h x T_w grid, as a table", DT_FLOAT,
       ref_posemb_resample),
SIMPLE("ref_situ_mul", "situ_mul", "elem", "SiTU gated product over a fused gate_up", DT_FLOAT,
       ref_situ_mul),
SIMPLE("ref_raon_mhc_route", "raon_mhc_route", "norm",
       "Raon_mHC selector: RMS-scaled GEMM, gates, Helmert chart mixing", DT_FLOAT,
       ref_raon_mhc_route),
SIMPLE("ref_raon_mhc_agg", "raon_mhc_agg", "norm",
       "Raon_mHC block input: gate-weighted sum of the residual streams", DT_FLOAT,
       ref_raon_mhc_agg),
SIMPLE("ref_raon_mhc_mix", "raon_mhc_mix", "norm",
       "Raon_mHC write-back: chart mixing plus branch injection into every stream", DT_FLOAT,
       ref_raon_mhc_mix),
SIMPLE("ref_wres_read", "wres_read", "norm",
       "NemoChonk wide residual read port: sigmoid(read_logit)-weighted sum of the streams",
       DT_FLOAT, ref_wres_read),
SIMPLE("ref_wres_write", "wres_write", "norm",
       "NemoChonk wide residual write port: retention-discounted streams plus the gained branch",
       DT_FLOAT, ref_wres_write),
SIMPLE("ref_attn_res_mix", "attn_res_mix", "norm",
       "block attention residuals: a depth softmax over rms-normed states", DT_ANY,
       ref_attn_res_mix),
SIMPLE("ref_lili_cand", "lili_cand", "draft", "LiLiCorr candidates and their features",
       DT_FLOAT, ref_lili_cand),
SIMPLE("ref_lili_attn", "lili_attn", "draft", "LiLiCorr lattice attention with slot biases",
       DT_FLOAT, ref_lili_attn),
SIMPLE("ref_lili_factor", "lili_factor", "draft", "LiLiCorr factor input [h | a | h * a]",
       DT_FLOAT, ref_lili_factor),
SIMPLE("ref_lili_walk", "lili_walk", "draft", "LiLiCorr edge scores and greedy walk", DT_FLOAT,
       ref_lili_walk),
SIMPLE("ref_add", "add", "elem", "elementwise sum", DT_FLOAT, ref_add),
SIMPLE("ref_mul", "mul", "elem", "elementwise product", DT_FLOAT, ref_mul),
SIMPLE("ref_mla_attn", "mla_attn", "attn", "absorbed latent MQA attention", DT_FLOAT,
       ref_mla_attn),
SIMPLE("ref_dsa_score", "dsa_score", "attn", "weighted FP8 index scoring", DT_FLOAT,
       ref_dsa_score),
SIMPLE("ref_dsa_pool", "dsa_pool", "attn", "learned compressed FP8 index keys", DT_FLOAT,
       ref_dsa_pool),
SIMPLE("ref_dsa_query", "dsa_query", "attn", "normalized FP8 index queries", DT_FLOAT,
       ref_dsa_query),
SIMPLE("ref_gemm_nt_f32", "gemm_nt_f32", "gemm", "F32 routing projection", DT_FLOAT,
       ref_gemm_nt_f32),
SIMPLE("ref_mla_attn_paged", "mla_attn_paged", "attn",
       "dense paged latent attention with a rotary part",
       DT_FLOAT, ref_mla_attn_paged),
SIMPLE("ref_vha_postmix", "vha_postmix", "attn", "low-rank value-head post-attention mix",
       DT_FLOAT, ref_vha_postmix),
SIMPLE("ref_vha_postmix_partial", "vha_postmix_partial", "attn",
       "head-range half of the value-head mix, f32 partial",
       DT_FLOAT, ref_vha_postmix_partial),
SIMPLE("ref_vha_postmix_finish", "vha_postmix_finish", "attn",
       "applies the world's sum of the value-head mix partials",
       DT_FLOAT, ref_vha_postmix_finish),
SIMPLE("ref_hca_compress", "hca_compress", "attn", "HCA KV block compressor",
       DT_FLOAT, ref_hca_compress),
SIMPLE("ref_hca_attn", "hca_attn", "attn", "HCA causal latent MQA over compressed blocks and raw window",
       DT_FLOAT, ref_hca_attn),
SIMPLE("ref_swiglu_step", "swiglu_step", "elem", "SwiGLU clipped after the SiLU", DT_FLOAT,
       ref_swiglu_step),
SIMPLE("ref_swiglu_oss", "swiglu_oss", "elem", "GPT-OSS clamped SwiGLU with alpha and up+1",
       DT_FLOAT, ref_swiglu_oss),
SIMPLE("ref_moe_bias_add", "moe_bias_add", "moe", "per-expert bias add on expert-sorted rows",
       DT_FLOAT, ref_moe_bias_add),
SIMPLE("ref_mla_project", "mla_project", "attn", "absorbed MLA projections", DT_FLOAT,
       ref_mla_project),
SIMPLE("ref_dsa_index_store", "dsa_index_store", "attn",
       "scatter FP8 indexer keys and F32 scales into paged U8 cache", DT_ANY,
       ref_dsa_index_store),
SIMPLE("ref_dsa_token_score", "dsa_token_score", "attn",
       "multi-head FP8 causal remote indexer scoring", DT_ANY,
       ref_dsa_token_score),
SIMPLE("ref_dsa_token_select", "dsa_token_select", "attn",
       "deterministic top-topk remote token selection union window", DT_ANY,
       ref_dsa_token_select),
SIMPLE("ref_mla_attn_sparse", "mla_attn_sparse", "attn",
       "sparse causal absorbed MLA attention over physical KV slots", DT_FLOAT,
       ref_mla_attn_sparse),
SIMPLE("ref_dsa_quant", "dsa_quant", "attn",
       "power-of-two E4M3 rows with no transform (NemoChonk's indexer q and k)", DT_ANY,
       ref_dsa_quant),
SIMPLE("ref_kv_store_fp8ds", "kv_store_fp8ds", "attn",
       "one K/V head into the FP8 row with per-128 power-of-two scales", DT_ANY,
       ref_kv_store_fp8ds),
SIMPLE("ref_mqa_attn_sparse", "mqa_attn_sparse", "attn",
       "sparse MQA over per-row token slots, distinct K and V, no positions", DT_FLOAT,
       ref_mqa_attn_sparse),
SIMPLE("ref_swiglu_clamped", "swiglu_clamped", "elem", "asymmetrically clipped SwiGLU", DT_FLOAT,
       ref_swiglu_clamped),
SIMPLE("ref_silu_mul", "silu_mul", "elem", "silu-gated product over a fused gate_up", DT_FLOAT,
        ref_silu_mul),
SIMPLE("ref_act_mul", "act_mul", "elem", "act(a) * b over two operands", DT_FLOAT, ref_act_mul),
SIMPLE("ref_mul_weight", "mul_weight", "elem", "x * a scalar or one-row weight", DT_FLOAT,
       ref_mul_weight),
SIMPLE("ref_table_add", "table_add", "elem", "a row plus each of L table rows", DT_FLOAT,
       ref_table_add),
SIMPLE("ref_mix_rows", "mix_rows", "elem", "a weighted sum of k consecutive rows", DT_FLOAT,
       ref_mix_rows),
SIMPLE("ref_chan_stats", "chan_stats", "elem", "per-channel statistics held as weights",
       DT_FLOAT, ref_chan_stats),
SIMPLE("ref_seg_mean_bf16_sum", "seg_mean_bf16_sum", "elem", "BF16 sum/division mean pooling",
       "bf16 in and out; f32 sum, BF16 sum and quotient", ref_seg_mean_bf16_sum),
SIMPLE("ref_seg_mean", "seg_mean", "elem", "mean of each cu_seqlens segment's rows", DT_FLOAT,
       ref_seg_mean),
SIMPLE("ref_seg_softmax_pool", "seg_softmax_pool", "elem",
       "each cu_seqlens segment's rows summed with the softmax of their scores", DT_FLOAT,
       ref_seg_softmax_pool),
SIMPLE("ref_pool_rows", "pool_rows", "elem", "mean of every k consecutive rows, then a multiplier",
       DT_FLOAT, ref_pool_rows),
SIMPLE("ref_pool_cols", "pool_cols", "elem", "mean of every k consecutive columns, then a "
       "multiplier", DT_FLOAT, ref_pool_cols),
SIMPLE("ref_point_fourier", "point_fourier", "elem", "a point's sines and cosines at octaves",
       DT_FLOAT, ref_point_fourier),
SIMPLE("ref_relu", "relu", "elem", "max(x, 0)", DT_FLOAT, ref_relu),
SIMPLE("ref_relu2_clamped", "relu2_clamped", "elem", "max(limit tanh(x / limit), 0)^2",
       DT_FLOAT, ref_relu2_clamped),
SIMPLE("ref_clamp", "clamp", "elem", "x clamped to two weight scalars", DT_FLOAT, ref_clamp),
SIMPLE("ref_conv2d", "conv2d", "elem", "segment-wise 2-D convolution, channels innermost",
       DT_FLOAT, ref_conv2d),
SIMPLE("ref_conv2d_unfold", "conv2d_unfold", "elem",
       "a convolution's receptive fields as rows, for a GEMM against its weight", DT_FLOAT,
       ref_conv2d_unfold),
SIMPLE("ref_conv1d_dw", "conv1d_dw", "elem", "segment-wise causal depthwise convolution",
       DT_FLOAT, ref_conv1d_dw),
SIMPLE("ref_subframe_expand", "subframe_expand", "elem",
       "every subframe of an encoder row carrying the row plus its own learned embedding",
       DT_FLOAT, ref_subframe_expand),
SIMPLE("ref_rel_sinusoid", "rel_sinusoid", "elem", "sinusoidal relative-position table", DT_FLOAT,
       ref_rel_sinusoid),
SIMPLE("ref_seg_sinusoid", "seg_sinusoid", "elem",
       "sinusoidal absolute positions, restarting every `period` rows of a segment", DT_FLOAT,
       ref_seg_sinusoid),
SIMPLE("ref_attn_local_rel", "attn_local_rel", "attn",
       "local attention with a relative-position term and a softcap", DT_FLOAT,
       ref_attn_local_rel),
SIMPLE("ref_gelu", "gelu", "elem", "exact erf gelu", DT_FLOAT, ref_gelu),
SIMPLE("ref_silu", "silu", "elem", "silu", DT_FLOAT, ref_silu),
SIMPLE("ref_sigmoid", "sigmoid", "elem", "logistic sigmoid", DT_FLOAT, ref_sigmoid),
SIMPLE("ref_fill", "fill", "elem", "constant fill", DT_FLOAT, ref_fill),
SIMPLE("ref_gelu_mul", "gelu_mul", "elem",
       "tanh-gelu-gated product over a fused gate_up (gemma's gelu_pytorch_tanh)", DT_FLOAT,
       ref_gelu_mul),
SIMPLE("ref_logit_softcap", "logit_softcap", "elem", "final-logit softcap: cap * tanh(x / cap)",
       DT_FLOAT, ref_logit_softcap),
SIMPLE("ref_multimax", "multimax", "elem", "ERNIE-5.5 piecewise polynomial logit activation",
       DT_FLOAT, ref_multimax),
SIMPLE("ref_scale", "scale", "elem", "per-tensor scalar scale: y = x * s (s a [1] weight)",
       DT_FLOAT, ref_scale),
SIMPLE("ref_ngram_ids", "ngram_ids", "vocab", "hashed n-gram row ids for PLE", DT_ANY,
       ref_ngram_ids),
SIMPLE("ref_ple_gate", "ple_gate", "norm", "PLE gate: three grouped norms, a dot, a signed sqrt",
       DT_FLOAT, ref_ple_gate),
SIMPLE("ref_ple_conv", "ple_conv", "norm", "PLE's dilated depthwise conv, silu and residual add",
       DT_FLOAT, ref_ple_conv),
SIMPLE("ref_ple_conv_bias", "ple_conv_bias", "norm",
       "ple_conv with a per-channel bias inside the silu (Mamba-2's conv1d)", DT_FLOAT,
       ref_ple_conv_bias),
SIMPLE("ref_causal_conv1d", "causal_conv1d", "conv", "depthwise causal conv, no activation",
       DT_FLOAT, ref_causal_conv1d),
SIMPLE("ref_sconv_res", "sconv_res", "conv",
       "depthwise causal conv with its residual and optional input-dependent taps", DT_FLOAT,
       ref_sconv_res),
SIMPLE("ref_gather_rows", "gather_rows", "elem", "y[i,:] = x[idx[i],:]", DT_ANY, ref_gather_rows),
SIMPLE("ref_scatter_rows", "scatter_rows", "elem", "x[idx[i],:] = v[i,:]", DT_ANY,
       ref_scatter_rows),
SIMPLE("ref_cast", "cast", "elem", "dtype conversion", DT_ANY, ref_cast),
SIMPLE("ref_softmax", "softmax", "elem", "row-wise softmax", DT_FLOAT, ref_softmax),

SIMPLE("ref_quant_act_i8", "quant_act_i8", "quant",
       "symmetric int8 activation quantiser, one scale a row, codes in the WMMA step order",
       "float in, i8 out, f32 scale", ref_quant_act_i8),
SIMPLE("ref_quant_act_i8g", "quant_act_i8g", "quant",
       "symmetric int8 activation quantiser, one scale per group, row-major",
       "float in, i8 out, f32 scale", ref_quant_act_i8g),
SIMPLE("ref_quant_act_fp8", "quant_act_fp8", "quant", "symmetric block-scaled E4M3 quantiser",
       "float in, fp8_e4m3 out, f32 scale", ref_quant_act_fp8),
SIMPLE("ref_quant_cols_fp8", "quant_cols_fp8", "quant", "E4M3 with one scale per column",
       "float in, fp8_e4m3 out, f32 scale", ref_quant_cols_fp8),
/* The fused fp8 forms, so a host-backend run can start on an fp8 model (see ref_quant.cpp). */
SIMPLE("ref_rmsnorm_quant_fp8", "rmsnorm_quant_fp8", "quant",
       "RMS norm, optional residual add, and the E4M3 quantiser in one pass",
       "bf16 in, fp8_e4m3 out, f32 scale", ref_rmsnorm_quant_fp8),
SIMPLE("ref_gated_quant_fp8", "gated_quant_fp8", "quant",
       "act(gate) * up over a packed [M, 2n] plane, then the E4M3 quantiser",
       "bf16 in, fp8_e4m3 out, f32 scale", ref_gated_quant_fp8),
SIMPLE("ref_relu2_clamped_quant_fp8", "relu2_clamped_quant_fp8", "quant",
       "max(limit tanh(x / limit), 0)^2, then the E4M3 quantiser",
       "bf16 in, fp8_e4m3 out, f32 scale", ref_relu2_clamped_quant_fp8),
SIMPLE("ref_relu2_clamped_had_quant_i8g", "relu2_clamped_had_quant_i8g", "quant",
       "max(limit tanh(x / limit), 0)^2, then FWHT128 and per-group int8 quantiser",
       "bf16 in, int8 out, f32 scale", ref_relu2_clamped_had_quant_i8g),
SIMPLE("ref_wres_read_had_quant_i8g", "wres_read_had_quant_i8g", "quant",
       "wide-residual read, RMSNorm, FWHT128, and per-group int8 quantiser",
       "bf16 streams in, int8 out, f32 scale", ref_wres_read_had_quant_i8g),
SIMPLE("ref_gdp_gate_norm_had_quant_i8g", "gdp_gate_norm_had_quant_i8g", "quant",
       "GDP silu(z)*o, per-head RMSNorm, gain, FWHT128, and per-group int8 quantiser",
       "bf16 z/o in, int8 out, f32 scale", ref_gdp_gate_norm_had_quant_i8g),
SIMPLE("ref_gemm_nt_q_gated", "gemm_nt_q_gated", "gemm",
       "gemm_nt_q over a gate_up plane with the gated quantiser in the epilogue",
       "fp8_e4m3 operands and codes out, or i8a8h: i8 operands, rotated i8 codes out; f32 scale",
       ref_gemm_nt_q_gated),
SIMPLE("ref_gemm_nt_q_quant_fp8", "gemm_nt_q_quant_fp8", "gemm",
       "gemm_nt_q with per-group E4M3 activation quantisation in the epilogue",
       "i8 / fp8_e4m3 operands, fp8_e4m3 out, f32 scale", ref_gemm_nt_q_quant_fp8),
SIMPLE("ref_gemm_nt_q_relu2_had_i8g", "gemm_nt_q_relu2_had_i8g", "gemm",
       "gemm_nt_q with clamped relu^2, FWHT128 and per-group int8 quantisation in the epilogue",
       "i8 operands, int8 out, f32 scale", ref_gemm_nt_q_relu2_had_i8g),
SIMPLE("ref_dflash_select", "dflash_select", "draft",
       "DFlash2's greedy walk over the candidate lattice",
       "i32 candidates, bf16 codebooks, i32 tokens out", ref_dflash_select),
SIMPLE("ref_dflash_markov_greedy", "dflash_markov_greedy", "draft",
       "DSpark's full-vocabulary greedy Markov walk",
       "bf16 logits and codebooks, f32/i32 tile winners, i32 tokens out",
       ref_dflash_markov_greedy),
SIMPLE("ref_dflash_markov_greedy_f32", "dflash_markov_greedy_f32", "draft",
       "Full-vocabulary greedy Markov walk with F32 base logits",
       "f32 logits, bf16 codebooks, f32/i32 tile winners, i32 tokens out",
       ref_dflash_markov_greedy_f32),
SIMPLE("ref_dflash_tree", "dflash_tree", "draft",
       "DFlash2's candidate lattice grown best-first into a tree",
       "i32 candidates, bf16 codebooks, i32 tokens and parents out", ref_dflash_tree),
SIMPLE("ref_had_quant_act_i8g", "had_quant_act_i8g", "quant",
       "width-`group` Hadamard (128-wide rotations where `group` is wider), then the symmetric "
       "int8 quantiser, one scale per group",
       "float in, i8 out, f32 scale per group; n a multiple of group",
       ref_had_quant_act_i8g),
SIMPLE("ref_gram_accum", "gram_accum", "quant",
       "h += x^T x over a dequantised E4M3 activation, or a plain bf16 one -- the Gram matrix "
       "GPTQ calibrates on",
       "fp8_e4m3 plus an f32 scale per group, or bf16 with no scale, in; an f32 [n][n] "
       "accumulator READ and added to",
       ref_gram_accum),
SIMPLE("ref_had_quant_act_i8", "had_quant_act_i8", "quant",
       "Walsh-Hadamard rotation then symmetric int8", "float in, i8 out, f32 scale",
       ref_had_quant_act_i8),
SIMPLE("ref_had_rotate", "had_rotate", "quant",
       "the orthonormal Walsh-Hadamard rotation of prism-ml's basis, the signs before it (or "
       "after it, inverse)", "float in and out, i8 or float signs, f32 inside", ref_had_rotate),
SIMPLE("ref_rmsnorm_had_quant_i8", "rmsnorm_had_quant_i8", "quant",
       "RMS norm, rotation and int8 in one pass", "float in, i8 out, f32 scale",
       ref_rmsnorm_had_quant_i8),
SIMPLE("ref_gated_had_quant_i8", "gated_had_quant_i8", "quant",
       "gated product, rotation and int8 in one pass", "float in, i8 out, f32 scale",
       ref_gated_had_quant_i8),
SIMPLE("ref_dequant", "dequant", "quant", "group-scaled dequantisation", DT_ANY, ref_dequant),
SIMPLE("ref_dequant_w4", "dequant_w4", "quant", "packed int4 weight to row-major bf16", DT_ANY,
       ref_dequant_w4),

SIMPLE("ref_gemm_nt", "gemm_nt", "gemm", "C = A B^T, f32 accumulate", DT_FLOAT, ref_gemm_nt),
SIMPLE("ref_gemm_nt_multi", "gemm_nt_multi", "gemm",
       "up to three C = A B^T at one input, f32 accumulate", DT_FLOAT, ref_gemm_nt_multi),
SIMPLE("ref_gemm_nt_bias", "gemm_nt_bias", "gemm", "C = A B^T + bias", DT_FLOAT,
       ref_gemm_nt_bias),
ROWL_GQ("ref_gemm_nt_q", "gemm_nt_q", "gemm", "C = A B^T with group-scaled quantised operands",
     "i8 / fp8 / float A; w4, w2, mxfp4, m2xfp4, i8 or float B; u2 / u4 / u5 codes with an f16 "
     "scale and integer zero per group, joined; packed i8a8h trellis; f32 accumulate",
     ref_check_gemm_q, ref_gemm_nt_q_m2, ref_layout_gemm_q_m2, ref_relayout_gemm_q_m2,
     ref_unrelayout_gemm_q_m2),
SIMPLE("ref_gemm_nt_q_bias", "gemm_nt_q_bias", "gemm", "quantised C = A B^T + bias",
       "i8 / fp8 / float A; w4, w2, mxfp4, i8 or float B; f32 accumulate", ref_gemm_nt_q_bias),
SIMPLE("ref_lora_shrink", "lora_shrink", "gemm", "t = x A[slot]^T per row, base rows untouched",
       "bf16 / f16 / f32 a, or fp8_e4m3 / fp8_e5m2 / i8 a with its f32 scale stream; bf16 lora_a; "
       "i32 slot; f32 t", ref_lora_shrink),
SIMPLE("ref_lora_expand", "lora_expand", "gemm",
       "y += scale * (t B[slot]^T) per row, base rows untouched",
       "f32 t and scale; bf16 lora_b; i32 slot; bf16 / f16 / f32 y", ref_lora_expand),
SIMPLE("ref_lora_expand_mm", "lora_expand_mm", "gemm",
       "y += scale * (bf16(t) B[slot]^T) per row, base rows untouched",
       "f32 t and scale; bf16 lora_b; i32 slot; bf16 / f16 / f32 y", ref_lora_expand_mm),

ROW("ref_attn_paged", "attn_paged", "attn",
    "paged causal / sliding-window attention, any query length",
    "any q and out dtype; bf16 or fp8 kv cache with optional per-(seq,head) descales",
    cPagedBlock, (int)(sizeof(cPagedBlock) / sizeof(cPagedBlock[0])),
    nullptr, nullptr, ref_attn_paged, nullptr),
ROW("ref_attn_paged_anchor_window", "attn_paged_anchor_window", "attn",
    "paged attention with an exact shared anchor-aligned sliding window",
    "any q and out dtype; bf16 or fp8 kv cache with optional per-(seq,head) descales",
    cPagedBlock, (int)(sizeof(cPagedBlock) / sizeof(cPagedBlock[0])),
    nullptr, nullptr, ref_attn_paged_anchor_window, nullptr),
ROW("ref_attn_paged_tree", "attn_paged_tree", "attn",
    "paged causal / sliding-window attention with a tree verify block (spec_parent)",
    "any q and out dtype; bf16 or fp8 kv cache with optional per-(seq,head) descales; i32 parents",
    cPagedBlock, (int)(sizeof(cPagedBlock) / sizeof(cPagedBlock[0])),
    nullptr, nullptr, ref_attn_paged_tree, nullptr),
ROW("ref_attn_paged_sink", "attn_paged_sink", "attn",
    "paged causal / sliding-window attention with a sink logit a head, any query length",
    "any q and out dtype; bf16 or fp8 kv cache with optional per-(seq,head) descales; f32 sinks",
    cPagedBlock, (int)(sizeof(cPagedBlock) / sizeof(cPagedBlock[0])),
    nullptr, nullptr, ref_attn_paged_sink, nullptr),
ROW("ref_attn_paged_rel", "attn_paged_rel", "attn",
    "paged causal / sliding-window attention with a relative-position bias and a "
    "sink logit per row",
    "any q and out dtype; bf16, f32 or int8 kv cache with optional per-(seq,head) descales; f32 "
    "rel_proj, r and sinks at any float dtype",
    cPagedBlock, (int)(sizeof(cPagedBlock) / sizeof(cPagedBlock[0])),
    nullptr, nullptr, ref_attn_paged_rel, nullptr),
SIMPLE("ref_attn_dense", "attn_dense", "attn", "dense varlen attention over cu_seqlens", DT_FLOAT,
       ref_attn_dense),
SIMPLE("ref_attn_umt5", "attn_umt5", "attn", "UMT5 signed relative-position attention",
       "bf16, h64", ref_attn_umt5),
SIMPLE("ref_attn_cross", "attn_cross", "attn",
       "dense varlen attention, keys bounded apart from the queries (cu_k)", DT_FLOAT,
       ref_attn_cross),
SIMPLE("ref_attn_na3d", "attn_na3d", "attn", "3-D neighborhood attention over a volume", DT_FLOAT,
       ref_attn_na3d),
SIMPLE("ref_attn_block_select", "attn_block_select", "attn",
       "FlashVSR's key blocks a query block keeps, one threshold a head", "f32 blocks, u8 mask",
       ref_attn_block_select),
SIMPLE("ref_attn_block_sparse", "attn_block_sparse", "attn",
       "attention over the key blocks a mask keeps", DT_FLOAT, ref_attn_block_sparse),
SIMPLE("ref_sam_attn", "sam_attn", "attn",
       "SAM tower attention: windowed tiles with decomposed relative position", DT_FLOAT,
       ref_sam_attn),
ROW("ref_kv_store", "kv_store", "attn", "scatter k and v into the paged cache", DT_ANY,
    cPagedBlock, (int)(sizeof(cPagedBlock) / sizeof(cPagedBlock[0])),
    nullptr, nullptr, ref_kv_store, nullptr),
SIMPLE("ref_rmsnorm_kv_store", "rmsnorm_kv_store", "attn",
       "rmsnorm into y, then kv_store of y's halves",
       "bf16 x/y and f32 gain; bf16, fp8-e4m3/e5m2 or int8 cache", ref_rmsnorm_kv_store),
ROW("ref_kv_store_streamed", "kv_store_streamed", "attn",
    "scatter k and v into the host mirror always and into the resident ring slot", DT_ANY,
    nullptr, 0, nullptr, nullptr, ref_kv_store_streamed, nullptr),
SIMPLE("ref_rope", "rope", "attn", "rotary embedding in place", DT_FLOAT, ref_rope),
SIMPLE("ref_embed_attn", "embed_attn", "attn", "BF16 materialized encoder attention",
       "bf16/f32, i32 cu", ref_embed_attn),
SIMPLE("ref_ministral_rope", "ministral_rope", "attn", "Ministral BF16 rotary",
       "bf16/f32 inout, i32 positions", ref_ministral_rope),
SIMPLE("ref_pixtral_rope", "pixtral_rope", "attn", "Pixtral interleaved axial rotary",
       "bf16/f32 inout, i32 coordinates", ref_pixtral_rope),
SIMPLE("ref_pixtral_merge", "pixtral_merge", "vision", "channel-major patch merger packing",
       "bf16/f32, i32 coordinates", ref_pixtral_merge),
SIMPLE("ref_ds41_pack3x3", "ds41_pack3x3", "vision", "3x3 zero-padded raster patch packing",
       "bf16/f32, i32 coordinates", ref_ds41_pack3x3),
SIMPLE("ref_ds41_span_rows", "ds41_span_rows", "vision",
       "learned span rows into the typed-row table", "bf16 weights and table", ref_ds41_span_rows),
SIMPLE("ref_ds41_vit_rope2d", "ds41_vit_rope2d", "attn",
       "DeepSeek-V4.1 tower shared-ladder 2-D rotary", "bf16/f32 inout, i32 coordinates",
       ref_ds41_vit_rope2d),
SIMPLE("ref_position_scale", "position_scale", "attn", "Ministral position-dependent query scale",
       "bf16/f32 inout, i32 positions", ref_position_scale),
SIMPLE("ref_qk_norm_rope", "qk_norm_rope", "attn", "per-head QK norm then rotary embedding",
       DT_FLOAT, ref_qk_norm_rope),

SIMPLE("ref_scale_rows", "scale_rows", "elem", "one scalar per row, broadcast across the row",
       DT_FLOAT, ref_scale_rows),
SIMPLE("ref_l2_clip", "l2_clip", "elem",
       "per-group L2 clip with an optional scale and a position tau",
       DT_FLOAT, ref_l2_clip),
SIMPLE("ref_router_sigmoid_group_topk", "router_sigmoid_group_topk", "moe",
       "group-limited sigmoid correction-bias routing", DT_FLOAT, ref_router_sigmoid_group_topk),
SIMPLE("ref_router_sigmoid_topk", "router_sigmoid_topk", "moe", "sigmoid correction-bias routing",
       DT_FLOAT,
       ref_router_sigmoid_topk),
SIMPLE("ref_router_scored_topk", "router_scored_topk", "moe",
       "correction-bias routing over named scores", DT_FLOAT,
       ref_router_scored_topk),
SIMPLE("ref_router_scored_topk_vl", "router_scored_topk_vl", "moe",
       "correction-bias routing with a second bias for image-span rows", DT_FLOAT,
       ref_router_scored_topk_vl),
SIMPLE("ref_router_ernie_topk", "router_ernie_topk", "moe",
       "ERNIE-5.5 dual-sigmoid split-feature routing", DT_FLOAT, ref_router_ernie_topk),
SIMPLE("ref_router_topk", "router_topk", "moe", "softmax then exact top-k routing", DT_FLOAT,
       ref_router_topk),
SIMPLE("ref_moe_scatter", "moe_scatter", "moe", "stable counting sort of routing slots by expert",
       "i32 indices", ref_moe_scatter),
SIMPLE("ref_router_topk_scatter", "router_topk_scatter", "moe",
       "the selection and the sort in one op, run as exactly the pair", DT_FLOAT,
       ref_router_topk_scatter),
SIMPLE("ref_router_gemm_topk_scatter", "router_gemm_topk_scatter", "moe",
       "the router GEMM, the selection and the sort in one op, run as exactly the launches",
       DT_FLOAT, ref_router_gemm_topk_scatter),
SIMPLE("ref_router_sigmoid_gemm_topk_scatter", "router_sigmoid_gemm_topk_scatter", "moe",
       "the bf16 router GEMM, sigmoid selection and stable counting sort in one op",
       DT_FLOAT, ref_router_sigmoid_gemm_topk_scatter),
SIMPLE("ref_moe_gemm", "moe_gemm", "moe", "grouped GEMM over the expert-sorted rows", DT_FLOAT,
       ref_moe_gemm),
ROW_CB("ref_moe_gemm_q", "moe_gemm_q", "moe",
       "grouped GEMM over the expert-sorted rows, quantised operands", DT_FLOAT_CB,
       ref_moe_gemm_q),
ROW_CB("ref_moe_gemm_q_mod4", "moe_gemm_q_mod4", "moe",
       "grouped GEMM over the expert-sorted rows, quantised operands, four classes by number mod 4",
       DT_FLOAT_CB, ref_moe_gemm_q_mod4),
ROW_CB("ref_moe_gemm_q_relu2_fp8", "moe_gemm_q_relu2_fp8", "moe",
       "moe_gemm_q with clamped relu^2 and per-group E4M3 activation quantisation in the epilogue",
       DT_FLOAT_CB, ref_moe_gemm_q_relu2_fp8),
ROW_CB("ref_moe_gemm_q_sparse6", "moe_gemm_q_sparse6", "moe",
       "cyclic TP6 grouped GEMM with compact tables and zero absent expert runs",
       DT_FLOAT_CB, ref_moe_gemm_q_sparse6),
SIMPLE("ref_moe_gather", "moe_gather", "moe", "weighted scatter back to token order", DT_FLOAT,
       ref_moe_gather),
SIMPLE("ref_rope_table", "rope_table", "attn", "cos/sin at each position's own row", DT_FLOAT,
       ref_rope_table),
SIMPLE("ref_attn_dense_rope", "attn_dense_rope", "attn",
       "ds41_rope_rows on copies of q and k, then bidirectional attn_dense", DT_FLOAT,
       ref_attn_dense_rope),
SIMPLE("ref_ds41_rope_rows", "ds41_rope_rows", "attn",
       "rope from a cos/sin plane over a window of each head", DT_FLOAT, ref_rope_rows),
SIMPLE("ref_quant_roundtrip", "quant_roundtrip", "quant",
       "block-scaled fp8/fp4 quantise-dequantise in place", DT_FLOAT, ref_quant_roundtrip),
SIMPLE("ref_softmax_pool", "softmax_pool", "attn", "channel-wise softmax pooling of ratio rows",
       DT_FLOAT, ref_softmax_pool),
SIMPLE("ref_token_map", "token_map", "embed", "ids through an id table", DT_ANY, ref_token_map),
SIMPLE("ref_stream_gate_add", "stream_gate_add", "norm",
       "normalized-dot gated write into hc streams", DT_FLOAT, ref_stream_gate_add),
SIMPLE("ref_entry_store", "entry_store", "attn", "one entry a block into a paged cache", DT_FLOAT,
       ref_entry_store),
SIMPLE("ref_index_score", "index_score", "attn",
       "indexer relu-gated head scores over a paged index cache", DT_FLOAT, ref_index_score),
SIMPLE("ref_index_candidates", "index_candidates", "attn", "two-level top-k: kept candidate blocks",
       DT_ANY, ref_index_candidates),
SIMPLE("ref_index_topk", "index_topk", "attn", "top-k passed positions in position order", DT_ANY,
       ref_index_topk),
SIMPLE("ref_attn_sparse_sink", "attn_sparse_sink", "attn",
       "window plus selected compressed latent attention with sinks", DT_FLOAT,
       ref_attn_sparse_sink),
SIMPLE("ref_qsa_block_key", "qsa_block_key", "attn",
       "QSA compressed key: pooled, normed and rotated at the block's position", DT_FLOAT,
       ref_qsa_block_key),
SIMPLE("ref_qsa_score", "qsa_score", "attn",
       "QSA block scores: per-head relu dots summed over the heads", DT_FLOAT, ref_qsa_score),
SIMPLE("ref_qsa_select", "qsa_select", "attn",
       "QSA selection: the top-k blocks as a page-id table, partial page last",
       "f32 scores, i32 tables", ref_qsa_select),
SIMPLE("ref_qsa_tail_store", "qsa_tail_store", "attn",
       "QSA tail: the raw keys of open blocks into a per-sequence ring", DT_FLOAT,
       ref_qsa_tail_store),
SIMPLE("ref_qsa_work", "qsa_work", "attn",
       "QSA work list: completing blocks' keys, pages and positions", DT_FLOAT, ref_qsa_work),
SIMPLE("ref_kv_resolve", "kv_resolve", "attn",
       "streamed KV residency map: selected block ids become ring slots, misses copied in",
       "i32 maps, u8 block planes", ref_kv_resolve),
SIMPLE("ref_dflash_conv", "dflash_conv", "draft",
       "DFlash2 grouped dynamic depthwise convolution", DT_FLOAT, ref_dflash_conv),
SIMPLE("ref_row_topk", "row_topk", "moe", "exact per-row top-R", DT_FLOAT, ref_row_topk),
SIMPLE("ref_row_topk_merge", "row_topk_merge", "moe",
       "the global top-R of the gathered per-rank candidate sets", DT_FLOAT, ref_row_topk_merge),
SIMPLE("ref_pair_argmax", "pair_argmax", "moe",
       "the global top-1 of a row of gathered (id, value) pairs, one id a row", DT_FLOAT,
       ref_pair_argmax),
ROWL("ref_logit_rerank", "logit_rerank", "moe",
     "R candidates a row rescored exactly against the full-precision head",
     DT_FLOAT ", or a head of E4M3 / int8 codes with a scale plane, joined",
     ref_check_dtypes, ref_logit_rerank, rad_host_planes::host_layout_head),

SIMPLE("ref_gdn_conv_prep", "gdn_conv_prep", "gdn",
       "gdn prefill preamble: conv, split, l2 norm, gate cumsum, beta", DT_FLOAT,
       ref_gdn_conv_prep),
SIMPLE("ref_gdn_conv_update", "gdn_conv_update", "gdn",
       "gdn decode conv over the rolling speculative window", DT_FLOAT, ref_gdn_conv_update),
SIMPLE("ref_gdn_kkt_solve", "gdn_kkt_solve", "gdn", "gdn chunk preamble: the triangular inverse",
       DT_FLOAT, ref_gdn_kkt_solve),
SIMPLE("ref_gdn_chunk_scan", "gdn_chunk_scan", "gdn", "gdn chunked scan", DT_FLOAT,
       ref_gdn_chunk_scan),
SIMPLE("ref_gdn_recurrent_update", "gdn_recurrent_update", "gdn",
       "gdn decode recurrence against the paged state cache, per-candidate or anchor state",
       DT_FLOAT, ref_gdn_recurrent_update),
SIMPLE("ref_gdn_conv_recurrent_update", "gdn_conv_recurrent_update", "gdn",
       "gdn_conv_update then gdn_recurrent_update, composed from those two references", DT_FLOAT,
       ref_gdn_conv_recurrent_update),
SIMPLE("ref_gdn_conv_update_tree", "gdn_conv_update_tree", "gdn",
       "gdn decode conv over a tree verify's rows (spec_parent)", DT_FLOAT,
       ref_gdn_conv_update_tree),
SIMPLE("ref_gdn_recurrent_update_tree", "gdn_recurrent_update_tree", "gdn",
       "gdn decode recurrence over a tree verify's rows (spec_parent), per-candidate or anchor "
       "state", DT_FLOAT, ref_gdn_recurrent_update_tree),
SIMPLE("ref_gdn_conv_recurrent_update_tree", "gdn_conv_recurrent_update_tree", "gdn",
       "gdn_conv_update_tree then gdn_recurrent_update_tree, composed from those two references",
       DT_FLOAT, ref_gdn_conv_recurrent_update_tree),
SIMPLE("ref_gdn_gated_rmsnorm", "gdn_gated_rmsnorm", "gdn", "gated RMS norm over a head", DT_FLOAT,
       ref_gdn_gated_rmsnorm),
SIMPLE("ref_rda_v_scale", "rda_v_scale", "rda",
       "RDA erase/write fold: v * exp(logsigmoid(beta + delta) - logsigmoid(beta))",
       DT_FLOAT, ref_rda_v_scale),

ROW("ref_all_reduce", "all_reduce", "ar", "sum across ranks, f32, ascending rank order", DT_FLOAT,
    nullptr, 0, ref_collective_init, ref_collective_fini, ref_all_reduce, ref_all_reduce_scratch),
ROW("ref_all_gather", "all_gather", "ar", "gather every rank's shard", DT_FLOAT,
    nullptr, 0, ref_collective_init, ref_collective_fini, ref_all_gather, nullptr),

ROWL("ref_embed_lookup", "embed_lookup", "vocab", "embedding gather",
     DT_FLOAT ", or a table of E4M3 / int8 codes with a scale plane, joined",
     ref_check_dtypes, ref_embed_lookup, rad_host_planes::host_layout_embed),
SIMPLE("ref_embed_lookup_q", "embed_lookup_q", "vocab", "embedding gather, one scale for the table",
       DT_ANY, ref_embed_lookup_q),
ROW_OWN("ref_embed_lookup_planes", "embed_lookup_planes", "vocab",
        "embedding gather from a table's affine planes in place",
        "i8 u8 i4 u4 fp8_e4m3 codes, any float scale and table, per operand", ref_embed_lookup_planes),
ROWL("ref_logits_gemm", "logits_gemm", "vocab", "the lm_head projection",
     DT_FLOAT ", or a head of E4M3 / int8 codes with a scale plane, joined",
     ref_check_dtypes, ref_logits_gemm, rad_host_planes::host_layout_head),

SIMPLE("ref_sample_penalties", "sample_penalties", "sample",
       "repetition, frequency and presence penalties", DT_FLOAT, ref_sample_penalties),
SIMPLE("ref_sample_temp", "sample_temp", "sample", "per-request temperature", DT_FLOAT,
       ref_sample_temp),
SIMPLE("ref_sample_topk", "sample_topk", "sample", "exact top-k candidate set", DT_FLOAT,
       ref_sample_topk),
SIMPLE("ref_sample_topp", "sample_topp", "sample", "nucleus narrowing in place", DT_FLOAT,
       ref_sample_topp),
SIMPLE("ref_sample_minp", "sample_minp", "sample", "min-p narrowing in place", DT_FLOAT,
       ref_sample_minp),
SIMPLE("ref_sample_mask", "sample_mask", "sample", "grammar bitmask application", DT_FLOAT,
       ref_sample_mask),
SIMPLE("ref_sample_logit_bias", "sample_logit_bias", "sample", "per-row single-token logit bias",
       DT_FLOAT, ref_sample_logit_bias),
SIMPLE("ref_sample_pick", "sample_pick", "sample", "seeded inverse-CDF draw", DT_FLOAT,
       ref_sample_pick),
SIMPLE("ref_sample_argmax", "sample_argmax", "sample", "greedy pick", DT_FLOAT, ref_sample_argmax),
SIMPLE("ref_sample_logprobs", "sample_logprobs", "sample", "the raw distribution's summary",
       DT_FLOAT, ref_sample_logprobs),
SIMPLE("ref_sample_dry", "sample_dry", "sample", "DRY repetition-suffix penalty", DT_FLOAT,
       ref_sample_dry),
SIMPLE("ref_sample_ngram_ban", "sample_ngram_ban", "sample",
       "windowed no-repeat-ngram ban", DT_FLOAT, ref_sample_ngram_ban),
SIMPLE("ref_sample_typical", "sample_typical", "sample", "locally typical narrowing in place",
       DT_FLOAT, ref_sample_typical),
SIMPLE("ref_sample_xtc", "sample_xtc", "sample", "exclude-top-choices narrowing in place",
       DT_FLOAT, ref_sample_xtc),
SIMPLE("ref_sample_merge_topk", "sample_merge_topk", "sample",
       "vocab-parallel candidate merge", DT_FLOAT, ref_sample_merge_topk),
SIMPLE("ref_ln_mod", "ln_mod", "norm", "gainless layer norm times (1 + a sequence's scale row)",
       DT_FLOAT, ref_ln_mod),
SIMPLE("ref_gate_add", "gate_add", "elem", "x += act(gate row) * y, act tanh or none", DT_FLOAT,
       ref_gate_add),
SIMPLE("ref_timestep_embed", "timestep_embed", "elem", "sinusoidal timestep embedding",
       DT_FLOAT, ref_timestep_embed),
SIMPLE("ref_gather_rows2", "gather_rows2", "elem", "rows from two sources by a signed index",
       DT_ANY, ref_gather_rows2),
SIMPLE("ref_lane_gather", "lane_gather", "elem", "each entry's rows out of its lane", DT_ANY,
       ref_lane_gather),
SIMPLE("ref_lane_store", "lane_store", "elem", "one source's rows into several lanes", DT_ANY,
       ref_lane_store),
SIMPLE("ref_randn_lanes", "randn_lanes", "elem", "a lane's rows from its seed's normal stream",
       DT_FLOAT, ref_randn_lanes),
SIMPLE("ref_flow_euler", "flow_euler", "elem", "a flow-matching Euler step with guidance",
       DT_FLOAT, ref_flow_euler),
SIMPLE("ref_flow_sampler", "flow_sampler", "elem",
       "a flow-matching sampler step: Euler, Euler ancestral or er_sde", DT_FLOAT,
       ref_flow_sampler),
SIMPLE("ref_kd_input", "kd_input", "elem", "a k-diffusion sampler's model input", DT_FLOAT,
       ref_kd_input),
SIMPLE("ref_kd_step", "kd_step", "elem", "a k-diffusion sampler step with guidance", DT_FLOAT,
       ref_kd_step),
SIMPLE("ref_chan_affine", "chan_affine", "elem", "a per-channel affine from parameter lists",
       DT_FLOAT, ref_chan_affine),
SIMPLE("ref_conv2d_nhwc", "conv2d_nhwc", "elem", "an image convolution, channels innermost",
       DT_FLOAT, ref_conv2d_nhwc),
SIMPLE("ref_im2col_nhwc", "im2col_nhwc", "elem", "a convolution's receptive fields as rows",
       DT_FLOAT, ref_im2col_nhwc),
SIMPLE("ref_max_pool_nhwc", "max_pool_nhwc", "elem", "an image's k x k window maxima, ceil mode",
       DT_FLOAT, ref_max_pool_nhwc),
SIMPLE("ref_l2norm_chan", "l2norm_chan", "norm", "unit-L2 channel norm, scaled, optional silu",
       DT_FLOAT, ref_l2norm_chan),
SIMPLE("ref_d2s_add", "d2s_add", "elem", "an upsampling shortcut added in", DT_FLOAT,
       ref_d2s_add),
SIMPLE("ref_s2d_avg_add", "s2d_avg_add", "elem", "a downsampling shortcut added in", DT_FLOAT,
       ref_s2d_avg_add),
SIMPLE("ref_to_rgba8", "to_rgba8", "elem", "decoded pixels to bytes", DT_FLOAT, ref_to_rgba8),
SIMPLE("ref_gelu_umt5", "gelu_umt5", "elem", "Wan UMT5 tanh GELU", "bf16", ref_gelu_umt5),
SIMPLE("ref_gelu_tanh", "gelu_tanh", "elem", "tanh gelu", DT_FLOAT, ref_gelu_tanh),
SIMPLE("ref_gelu_quick", "gelu_quick", "elem", "quick gelu", DT_FLOAT, ref_gelu_quick),
SIMPLE("ref_add_scaled", "add_scaled", "elem", "a + alpha b", DT_FLOAT, ref_add_scaled),
SIMPLE("ref_pixel_unshuffle", "pixel_unshuffle", "elem", "space to depth, torch's order",
       DT_FLOAT, ref_pixel_unshuffle),
SIMPLE("ref_pixel_shuffle", "pixel_shuffle", "elem", "depth to space, torch's order, + residual",
       DT_FLOAT, ref_pixel_shuffle),
SIMPLE("ref_wavelet_blur", "wavelet_blur", "conv", "a dilated binomial blur of each frame, edges replicated",
       DT_FLOAT, ref_wavelet_blur),
SIMPLE("ref_conv2d_dw", "conv2d_dw", "conv", "depthwise 2-D convolution over row-held pixels, "
       "act, gate", DT_FLOAT, ref_conv2d_dw),
SIMPLE("ref_attn_swin", "attn_swin", "attn", "shifted-window attention with a position-bias table",
       DT_FLOAT, ref_attn_swin),
SIMPLE("ref_attn_xca_map", "attn_xca_map", "attn", "channel attention's normalised softmax map",
       DT_FLOAT, ref_attn_xca_map),
SIMPLE("ref_attn_xca_apply", "attn_xca_apply", "attn", "channel attention's map applied",
       DT_FLOAT, ref_attn_xca_apply),
SIMPLE("ref_gate_mix", "gate_mix", "elem", "a gc[col] + b gr[row]", DT_FLOAT, ref_gate_mix),
SIMPLE("ref_scatter_add_rows", "scatter_add_rows", "elem", "x[idx[i]] += v[i]", DT_FLOAT,
       ref_scatter_add_rows),
SIMPLE("ref_attn_prefix_self", "attn_prefix_self", "attn",
       "attention over a paged prefix and the step's own rows", DT_FLOAT, ref_attn_prefix_self),
SIMPLE("ref_rms_mod", "rms_mod", "norm",
       "gated residual, RMS norm with a gain times (1 + scale row) plus a shift row", DT_FLOAT,
       ref_rms_mod),
SIMPLE("ref_rms_mod_had_quant_i8g", "rms_mod_had_quant_i8g", "norm",
       "rms_mod then 128-wide Hadamard rotation and grouped int8 quantisation", DT_FLOAT,
       ref_rms_mod_had_quant_i8g),
SIMPLE("ref_flow_x0_step", "flow_x0_step", "elem", "a sampler step toward the clean estimate",
       DT_FLOAT, ref_flow_x0_step),
SIMPLE("ref_flow_res_multistep", "flow_res_multistep", "elem",
       "a second-order sampler step on the clean estimate", DT_FLOAT, ref_flow_res_multistep),
SIMPLE("ref_patch_unfold", "patch_unfold", "elem", "patch rows to denormalised voxel rows",
       DT_FLOAT, ref_patch_unfold),
SIMPLE("ref_vtile_gather", "vtile_gather", "elem", "a video decoder's tiles out of the latent",
       DT_FLOAT, ref_vtile_gather),
SIMPLE("ref_vtile_stitch", "vtile_stitch", "elem",
       "decoded tiles blended into frames, the chunk overlap, bytes out", DT_FLOAT,
       ref_vtile_stitch),
SIMPLE("ref_vtile_plan", "vtile_plan", "elem", "the tiled encoder's per-tile geometry table",
       DT_ANY, ref_vtile_plan),
SIMPLE("ref_vtile_crop", "vtile_crop", "elem", "a frame's pixel plane cut into encode tiles",
       DT_FLOAT, ref_vtile_crop),
SIMPLE("ref_vtile_join", "vtile_join", "elem",
       "per-tile encoder moments blended into the latent canvas", DT_FLOAT, ref_vtile_join),
SIMPLE("ref_grid_pos3", "grid_pos3", "elem", "a video decoder's rotary positions over its tiles",
       DT_FLOAT, ref_grid_pos3),
SIMPLE("ref_sol_gather", "sol_gather", "elem", "a Sol block's voxel rows with its global tokens",
       DT_FLOAT, ref_sol_gather),
SIMPLE("ref_sol_pos3", "sol_pos3", "elem", "a Sol block's window-local rotary positions",
       DT_FLOAT, ref_sol_pos3),
SIMPLE("ref_sol_cu", "sol_cu", "elem", "a Sol block's single attention segment",
       DT_ANY, ref_sol_cu),
SIMPLE("ref_sol_stitch", "sol_stitch", "elem",
       "a Sol block's decoded rows unpatchified, first 3 frames trimmed, bytes out", DT_FLOAT,
       ref_sol_stitch),
SIMPLE("ref_sol_perm", "sol_perm", "elem", "a Sol block's tokens into window-major order",
       DT_FLOAT, ref_sol_perm),
SIMPLE("ref_sol_unperm", "sol_unperm", "elem", "window-major token rows back to (t, h, w) order",
       DT_FLOAT, ref_sol_unperm),
SIMPLE("ref_sol_wcu", "sol_wcu", "elem", "a Sol block's window attention segment boundaries",
       DT_ANY, ref_sol_wcu),
SIMPLE("ref_sol_qkv_perm", "sol_qkv_perm", "elem",
       "a fused qkv row from per-head [q|k|v] triples to global thirds [q;k;v]", DT_ANY,
       ref_sol_qkv_perm),
SIMPLE("ref_vsa_select", "vsa_select", "attn",
       "video sparse attention's top-k tiles by pooled score, and the coarse branch",
       "float q, k, v and coarse; i32 segs, geom and sel", ref_vsa_select),
SIMPLE("ref_attn_vsa", "attn_vsa", "attn",
       "block-sparse attention over the prefix and selected video tiles, the gated coarse term",
       "float q, k, v, coarse, gate and out; i32 segs, geom and sel", ref_attn_vsa),
SIMPLE("ref_conv3d_ndhwc", "conv3d_ndhwc", "conv",
       "a 3-D convolution over voxel rows, channels innermost", DT_FLOAT, ref_conv3d_ndhwc),
SIMPLE("ref_seg_groupnorm", "seg_groupnorm", "norm",
       "one group over the whole segment, the masked rows out of its statistics",
       DT_FLOAT, ref_seg_groupnorm),
SIMPLE("ref_group_norm", "group_norm", "norm",
       "a group norm over all rows, optionally modulated, then an activation", DT_FLOAT,
       ref_group_norm),
SIMPLE("ref_tconv_dw", "tconv_dw", "conv", "a depthwise convolution along a volume's frames",
       DT_FLOAT, ref_tconv_dw),
SIMPLE("ref_resize_bilinear", "resize_bilinear", "elem",
       "each frame of a volume resized bilinearly", DT_FLOAT, ref_resize_bilinear),
SIMPLE("ref_patch_fold", "patch_fold", "elem", "voxel rows to normalised patch rows", DT_FLOAT,
       ref_patch_fold),
SIMPLE("ref_flow_renoise", "flow_renoise", "elem", "a clean latent re-noised to a sigma", DT_FLOAT,
       ref_flow_renoise),
SIMPLE("ref_cond_aug", "cond_aug", "elem", "condition rows blended with fresh noise at a fixed aug",
       DT_FLOAT, ref_cond_aug),
SIMPLE("ref_rope_split", "rope_split", "elem", "LTX-2's split rotary over coordinates", DT_FLOAT,
       ref_rope_split),
SIMPLE("ref_head_gate", "head_gate", "elem", "each head times 2 sigmoid of its logit", DT_FLOAT,
       ref_head_gate),
SIMPLE("ref_ltx_guide", "ltx_guide", "elem", "LTX-2's guided sampler step", DT_FLOAT,
       ref_ltx_guide),
SIMPLE("ref_pixel_norm", "pixel_norm", "norm", "an RMS norm as bf16 tensors compute it", DT_FLOAT,
       ref_pixel_norm),
SIMPLE("ref_d2s3d", "d2s3d", "elem", "depth to space over voxel rows", DT_FLOAT, ref_d2s3d),
SIMPLE("ref_s2d3d", "s2d3d", "elem", "space to depth over voxel rows", DT_FLOAT, ref_s2d3d),
SIMPLE("ref_pix_patch", "pix_patch", "elem", "an image to patch rows", DT_FLOAT, ref_pix_patch),
SIMPLE("ref_vol_index", "vol_index", "elem", "a volume's voxel coordinates", DT_ANY, ref_vol_index),
SIMPLE("ref_tile_grid", "tile_grid", "elem", "a tiled decode's boxes", DT_ANY, ref_tile_grid),
SIMPLE("ref_tile_crop", "tile_crop", "elem", "a tile out of a volume", DT_FLOAT, ref_tile_crop),
SIMPLE("ref_tile_stitch", "tile_stitch", "elem", "decoded tiles blended to RGB bytes", DT_FLOAT,
       ref_tile_stitch),
SIMPLE("ref_stft_logmel", "stft_logmel", "elem", "a causal log-mel spectrogram", DT_FLOAT,
       ref_stft_logmel),
SIMPLE("ref_bwe_up", "bwe_up", "elem", "a sinc-resampled waveform plus a residual, clamped",
       DT_FLOAT, ref_bwe_up),
SIMPLE("ref_conv1d", "conv1d", "conv", "a 1-D convolution over sequences, channels innermost",
       DT_FLOAT, ref_conv1d),
SIMPLE("ref_conv_t1d", "conv_t1d", "conv", "a transposed 1-D convolution growing each sequence",
       DT_FLOAT, ref_conv_t1d),
SIMPLE("ref_snake", "snake", "elem", "the snake activation", DT_FLOAT, ref_snake),
SIMPLE("ref_snake_aa", "snake_aa", "elem", "the alias-free SnakeBeta: upsample, snake, downsample",
       DT_FLOAT, ref_snake_aa),
SIMPLE("ref_cfg_topk_sample", "cfg_topk_sample", "sample", "a guided top-k pick a lane",
       DT_FLOAT, ref_cfg_topk_sample),
SIMPLE("ref_rvq_embed", "rvq_embed", "elem", "a frame's embedding from its residual codes",
       DT_FLOAT, ref_rvq_embed),
SIMPLE("ref_vq_encode", "vq_encode", "elem",
        "a residual quantiser's step: the nearest code by cosine", DT_FLOAT, ref_vq_encode),
SIMPLE("ref_vq_euclidean", "vq_euclidean", "elem", "Euclidean residual quantiser", DT_FLOAT,
       ref_vq_euclidean),
SIMPLE("ref_elu", "elu", "elem", "ELU, alpha 1", DT_FLOAT, ref_elu),
SIMPLE("ref_frame_mix_store", "frame_mix_store", "elem", "a frame's conditioning row into its lane",
       DT_FLOAT, ref_frame_mix_store),
SIMPLE("ref_end_status", "end_status", "elem", "a frame's status from its first pick", DT_ANY,
       ref_end_status),
SIMPLE("ref_stop_status", "stop_status", "elem", "a frame's status from a two-way stop head",
       DT_ANY, ref_stop_status),
SIMPLE("ref_spec_polar", "spec_polar", "elem", "a spectrum from log-magnitude and phase rows",
       DT_FLOAT, ref_spec_polar),
SIMPLE("ref_irfft", "irfft", "elem", "an inverse real DFT a row, windowed (f64 sums)", DT_ANY,
       ref_irfft),
SIMPLE("ref_istft_ola", "istft_ola", "elem", "an inverse STFT's overlap-add and window envelope",
       DT_ANY, ref_istft_ola),
SIMPLE("ref_kaldi_fbank", "kaldi_fbank", "elem", "Kaldi log-mel filterbank frames from a folded basis",
       DT_FLOAT, ref_kaldi_fbank),
SIMPLE("ref_gauss_sample", "gauss_sample", "elem", "a diagonal Gaussian's sample, softplus std",
       DT_FLOAT, ref_gauss_sample),
SIMPLE("ref_stats_pool", "stats_pool", "elem", "statistics pooling: each segment's mean and std",
       DT_FLOAT, ref_stats_pool),
SIMPLE("ref_ras_pick", "ras_pick", "elem", "a repetition-aware choice between two draws a lane",
       DT_ANY, ref_ras_pick),
SIMPLE("ref_frame_store", "frame_store", "elem", "a frame's codes into its lane's history", DT_ANY,
       ref_frame_store),
SIMPLE("ref_resample_nearest", "resample_nearest", "elem", "rows resampled nearest-neighbour",
       DT_ANY, ref_resample_nearest),
SIMPLE("ref_fourier_embed", "fourier_embed", "elem", "random Fourier features of a time",
       DT_FLOAT, ref_fourier_embed),
SIMPLE("ref_win_input", "win_input", "elem", "a denoiser's input from the window states",
       DT_FLOAT, ref_win_input),
SIMPLE("ref_win_prep", "win_prep", "elem", "a window step's noise and overlap", DT_FLOAT,
       ref_win_prep),
SIMPLE("ref_win_finish", "win_finish", "elem", "a window's end and the overlap it hands on",
       DT_FLOAT, ref_win_finish),
SIMPLE("ref_chan_split", "chan_split", "elem", "channel groups to sequences", DT_ANY,
       ref_chan_split),
SIMPLE("ref_interleave2", "interleave2", "elem", "two streams interleaved", DT_ANY,
       ref_interleave2),
SIMPLE("ref_iota", "iota", "elem", "an arithmetic index sequence", DT_ANY, ref_iota),
SIMPLE("ref_cu_repeat", "cu_repeat", "elem", "bounds of equal sequences", DT_ANY, ref_cu_repeat),
SIMPLE("ref_int_affine", "int_affine", "elem", "integers derived from device geometry", DT_ANY,
       ref_int_affine),
SIMPLE("ref_sub_i32", "sub_i32", "elem", "a device int32 vector less a device scalar", DT_ANY,
       ref_sub_i32),
#ifdef REF_HAVE_GGML
ROW_GGML("ref_gemm_nt_ggml", "gemm_nt_ggml", "gemm", "llama.cpp native-block linear", DT_FLOAT,
         ref_gemm_nt_ggml),
ROW_GGML("ref_moe_gemm_ggml", "moe_gemm_ggml", "moe",
         "grouped GEMM over llama.cpp native-block experts", DT_FLOAT, ref_moe_gemm_ggml),
ROW_GGML("ref_logits_gemm_ggml", "logits_gemm_ggml", "vocab",
         "lm_head over llama.cpp native blocks", DT_FLOAT, ref_logits_gemm_ggml),
ROW_GGML("ref_embed_lookup_ggml", "embed_lookup_ggml", "vocab",
         "embedding gather from llama.cpp native blocks", DT_FLOAT, ref_embed_lookup_ggml),
#endif
/* The row-form names (see the schema table): each the base op's reference row. */
SIMPLE("ref_rmsnorm_rows", "rmsnorm_rows", "norm", "rmsnorm under its row-form name", DT_FLOAT,
       ref_rmsnorm),
SIMPLE("ref_rope_rows", "rope_rows", "attn", "rope under its row-form name", DT_FLOAT, ref_rope),

    /* Hy4Flash ops */
    SIMPLE("ref_attn_kv_sink", "attn_kv_sink", "attn", "prefix attention with a window and a sink",
       DT_FLOAT, ref_attn_kv_sink),
    SIMPLE("ref_dfly_sel", "dfly_sel", "attn",
       "DFly2 draft table: the source row's recalled pages, then the block's own pages",
       "i32 tables", ref_dfly_sel),
    SIMPLE("ref_dsa_query_i8", "dsa_query_i8", "attn", "normalized int8 index queries", DT_FLOAT,
       ref_dsa_query_i8),
    SIMPLE("ref_engram_gate", "engram_gate", "norm", "Engram gate and stream add", DT_FLOAT,
       ref_engram_gate),
    SIMPLE("ref_engram_gate_ihc_attn", "engram_gate_ihc_attn", "norm",
       "Engram gate, ihc_pre, rmsnorm and optional quant", DT_FLOAT, ref_engram_gate_ihc_attn),
    SIMPLE("ref_engram_ids", "engram_ids", "vocab", "Engram hash ids and mask", DT_ANY, ref_engram_ids),
    SIMPLE("ref_engram_ids_multi", "engram_ids_multi", "vocab", "Coalesced Engram hash ids and mask",
       DT_ANY, ref_engram_ids_multi),
    SIMPLE("ref_engram_norm", "engram_norm", "norm", "Engram per-head rms norm", DT_FLOAT,
       ref_engram_norm),
    SIMPLE("ref_gate_mul", "gate_mul", "elem", "a * sigmoid(g) with one rounding", DT_FLOAT,
       ref_gate_mul),
    SIMPLE("ref_grid_embed_sf", "grid_embed_sf", "elem",
       "half-pixel bilinear resample of a position grid at a stated scale factor, added in",
       DT_FLOAT, ref_grid_embed_sf),
    SIMPLE("ref_idx_pool_gated", "idx_pool_gated", "attn", "compressed indexer group key: gated pool, norm, rotary",
       DT_FLOAT, ref_idx_pool_gated),
    SIMPLE("ref_idx_pool_gated_fp8", "idx_pool_gated_fp8", "attn",
       "compressed indexer group key in f32, Hadamard and E4M3 (the FP8 indexer)", DT_FLOAT,
       ref_idx_pool_gated_fp8),
    SIMPLE("ref_idx_pool_gated_i8", "idx_pool_gated_i8", "attn",
       "compressed indexer group key in f32, Hadamard and int8 (the INT8 indexer)", DT_FLOAT,
       ref_idx_pool_gated_i8),
    SIMPLE("ref_idx_score", "idx_score", "attn", "compressed indexer group scores", DT_FLOAT,
       ref_idx_score),
    SIMPLE("ref_ihc_post", "ihc_post", "norm", "independent hyper-connection write into the streams",
       DT_FLOAT, ref_ihc_post),
    SIMPLE("ref_ihc_pre", "ihc_pre", "norm", "independent hyper-connection read (no Sinkhorn)", DT_FLOAT,
       ref_ihc_pre),
    SIMPLE("ref_mla_attn_paged_sink", "mla_attn_paged_sink", "attn",
       "paged latent attention with a window and a sink", DT_FLOAT, ref_mla_attn_paged_sink),
    SIMPLE("ref_mla_attn_sel_sink", "mla_attn_sel_sink", "attn",
       "selected-page latent attention with a rotary part and a sink", DT_FLOAT,
       ref_mla_attn_sel_sink),
    SIMPLE("ref_mla_expand_gate", "mla_expand_gate", "attn", "the expansion then gate_mul, the pair itself",
       DT_FLOAT, ref_mla_expand_gate),
    SIMPLE("ref_mla_expand_gate_had_quant_i8g", "mla_expand_gate_had_quant_i8g", "attn",
       "the expansion, gate_mul and the rotated int8 quantiser, the chain itself",
       "bf16 in, i8 out, f32 scale, bf16 out_bf16", ref_mla_expand_gate_had_quant_i8g),
    SIMPLE("ref_mla_kv_split", "mla_kv_split", "attn", "kv_b output split into k and v heads", DT_FLOAT,
       ref_mla_kv_split),
    SIMPLE("ref_mla_project_kv", "mla_project_kv", "attn", "absorbed MLA projections, K and V widths apart",
       DT_FLOAT, ref_mla_project_kv),
    SIMPLE("ref_rmsnorm_ihc_junction", "rmsnorm_ihc_junction", "norm",
       "the iHC junction: [add,] rmsnorm, ihc_post, [ihc_pre, rmsnorm], libref's ops in sequence",
       DT_FLOAT, ref_rmsnorm_ihc_junction),
    SIMPLE("ref_swiglu_clamped_had_quant_i8g", "swiglu_clamped_had_quant_i8g", "quant",
       "swiglu_clamped, then the rotated int8 quantiser, the pair itself",
       "bf16 in, i8 out, f32 scale, bf16 out_bf16", ref_swiglu_clamped_had_quant_i8g),
    SIMPLE("ref_fsq_tanh_round", "fsq_tanh_round", "elem",
       "finite scalar quantisation round(tanh(x) * scale) / scale", DT_FLOAT, ref_fsq_tanh_round),
    SIMPLE("ref_cfg_zero_euler", "cfg_zero_euler", "elem",
       "CFG-Zero* flow-matching Euler step per lane", DT_FLOAT, ref_cfg_zero_euler),
};

/* ================================================================== plugin exports */
static const RadPluginInfo kInfo = {
    RAD_PLUGIN_KERNEL,
    "libref",
    "0.1.0",
    "every op in the conventional vocabulary, naively and generically: the fallback that makes an "
    "unsupported model run at reduced speed instead of not at all, and the oracle rad-kbench runs "
    "the resolved kernels against (spec.md §17)",
    "host"
};

extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) { return &kInfo; }
/* Declares this plugin the reference through the ABI (RadPluginReferenceFn); the engine knows no
 * library by name. */
extern "C" int rad_plugin_reference(void) { return 1; }

static const RadKernelSchemaSubset& plugin_schemas(void) {
    static const RadKernelSchemaSubset sub =
        rad_build_kernel_schema_subset(kKernels, (int)(sizeof(kKernels) / sizeof(kKernels[0])));
    return sub;
}
extern "C" int rad_kernel_schema_count(void) {
    return plugin_schemas().count;
}
extern "C" const RadOpSchema* rad_kernel_schema_at(int i) {
    const RadKernelSchemaSubset& sub = plugin_schemas();
    if (i < 0 || i >= sub.count) return nullptr;
    return sub.items[i];
}
extern "C" int rad_kernel_count(void) {
    return (int)(sizeof(kKernels) / sizeof(kKernels[0]));
}
extern "C" const RadKernelInfo* rad_kernel_at(int i) {
    if (i < 0 || i >= rad_kernel_count()) return nullptr;
    return &kKernels[i];
}
/* The rows that join the other ranks (ref_collective.cpp), via RadKernelCollectiveFn; covers the
 * all-gather as well as the all-reduce. */
extern "C" int rad_kernel_collective(int i) {
    const RadKernelInfo* k = rad_kernel_at(i);
    return k && k->init == ref_collective_init;
}
