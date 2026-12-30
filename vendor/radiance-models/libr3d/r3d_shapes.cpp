/* r3d_shapes.cpp -- the extent and content domain of each operand of an op at a geometry.
 *
 * libr3d's side of the `RadShapeFn` hook. The component that reads an operand knows its extent,
 * and a row that exists only here is invisible to the hand-written table in `tools/`. Correctness
 * checks, benchmarks and the coverage census size these rows through this hook.
 *
 * The shim is the authority for every extent: each `r3d_rad_*` entry point unpacks `RadArgs.t[i]`
 * into extents and pitches, and a change to a shim's contract must be mirrored here.
 *
 * Content matters as much as size. A token id gathers a codebook row, a KV slot indexes
 * n_blocks * block_size positions, a block-table entry indexes n_blocks. Drawn from the wrong
 * range, such an operand tests out-of-range handling instead of arithmetic, and colliding scatter
 * indices are a race. `RAD_FILL_INDEX` with an explicit `idx_max` states each range, and
 * `RAD_OPD_F_IDX_UNIQUE` marks scatters that need distinct destinations.
 *
 * ============================================================ rows with no description
 *
 * A decline is a real answer: the caller skips and counts the case, where an invented extent
 * yields a meaningless pass.
 *
 *   gemm_nt_q at a quantised `a` whose scale plane the row does not name
 *       Does not arise here (libr4d declines it): both quantised rows state their activation
 *       dtype in `dtype`, so `a` is bf16 against fp8 (fp8a16) or i8 against i8 (i8a8).
 *
 *   rope at a multi-component mode
 *       mrope, imrope and axial take one position per component, component-major, with the count
 *       from `sections`. libr3d's kernel implements neox and gptj only and its row's constraints
 *       say so, so a geometry with `sections` set is never routed here.
 *
 * No tuned axis is read: this plugin's axes (split counts, wave counts, the streaming mode) change
 * how a kernel walks its operands, not their extents. An axis that did would be read from `p`,
 * where the core appends the chosen point.
 *
 * Pure host code (no r3d.h, no HIP), like r3d_rows.cpp, so it compiles without ROCm.
 */

#include <cstdint>
#include <cstring>

#include "r3d_plugin.h"
#include "../kernelcommon/rad_gpu_shapes.h"
#include "rad_kv_fp8.h"

namespace {

using rad_gpu_shapes::opd;
using rad_gpu_shapes::opd_idx;
using rad_gpu_shapes::opd_none;
using rad_gpu_shapes::pick;

/* Restricts the fill to (0, 1); `RAD_FILL_SIGMOID` is the ABI's only such draw. A scale drawn from
 * a normal is negative half the time, and a negative descale inverts a whole quantised block. */
RadOpdDesc in_unit(RadOpdDesc d) { d.fill = RAD_FILL_SIGMOID; return d; }

#define R3D_PICK(list) RAD_SHAPE_PICK(list)

/* ==================================================================== parameters
 *
 * `M` and the other ranged parameters read as the band's bound, not one step's row count: buffers
 * must hold the whole band the kernel was selected for.
 *
 * Not r3d_pgeti_or(), which reads RAD_P_INT only; this hook can see ranges still open, and
 * rad_param_getdim reads a RAD_P_RANGE as its high bound.
 */
int64_t gi(const RadParam* p, int n_p, const char* k, int64_t dflt) {
    return rad_param_getdim(p, n_p, k, dflt);
}

const char* gs(const RadParam* p, int n_p, const char* k) {
    return rad_param_gets(p, n_p, k, nullptr);
}

/* The activation dtype, from `dtype` or `q_dtype`; bf16 when the geometry names none. A
 * quantisation-scheme string ("fp8a16", "w8a16") is not a dtype and lands on bf16, which is what
 * the quantised rows mean by it: the scheme picks the weight's dtype. */
uint32_t act_dt(const RadParam* p, int n_p) {
    const char* s = gs(p, n_p, "dtype");
    if (!s) s = gs(p, n_p, "q_dtype");
    const uint32_t dt = rad_dtype_parse(s);
    return dt == (uint32_t)RAD_DT_INVALID ? (uint32_t)RAD_BF16 : dt;
}

/* The scale-stream group count, matching the quantisers' launches: `group` <= 0 or wider than the
 * row is one scale per row, otherwise ceil(n / group). */
int64_t scale_groups(int64_t n, int64_t group) {
    int64_t g = group;
    if (g <= 0 || g > n) g = n;
    return g > 0 ? (n + g - 1) / g : 0;
}

/* ==================================================================== elementwise and norms
 *  r3d_model_bf16.hip
 */

}  /* namespace */

extern "C" {

/* y = x * rsqrt(mean(x^2) + eps) * (w + wadd) * mult. The gain is described at full width; the
 * form with no gain is a hand case, since a null optional operand is not a fill domain. */
int r3d_shape_rmsnorm(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const RadOpdDesc list[] = { opd(D, M, n), opd(D, n), opd(D, M, n) };   /* x, w, y */
    R3D_PICK(list);
}

/* The gated residual's enter (hc identical copies of x) and its write (h[s] += inj[s] * y). */
int r3d_shape_hc_enter(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), hc = gi(p, n_p, "hc", 0);
    const uint32_t D = act_dt(p, n_p);
    const RadOpdDesc list[] = { opd(D, M, n), opd(D, M, hc * n) };
    R3D_PICK(list);
}

int r3d_shape_hc_write(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), hc = gi(p, n_p, "hc", 0);
    const uint32_t D = act_dt(p, n_p);
    /* `inj` is a gain in (0, 2), twice a sigmoid, so it is drawn in (0, 1) rather than as a
     * normal: the op's gains are small and data-dependent. */
    const RadOpdDesc list[] = { opd(D, M, n), in_unit(opd(D, M, hc)), opd(D, M, hc * n) };
    R3D_PICK(list);
}

/* hc_project's three: the bf16 stream (in place), the layer's unit f32 direction, and the int32
 * per-row switch. The switch is an index domain: 0 or 1. */
int r3d_shape_hc_project(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), hc = gi(p, n_p, "hc", 0);
    const int64_t vsep = gi(p, n_p, "vsep", 0);
    const uint32_t D = act_dt(p, n_p);
    const RadOpdDesc list[] = {
        opd(D, M, hc * n),                                  /* h, in place */
        vsep != 0 ? opd((uint32_t) RAD_F32, hc, n)
                  : opd((uint32_t) RAD_F32, n),             /* v */
        opd_idx(M, 1, 1, 0),                                /* on: 0 or 1 */
    };
    R3D_PICK(list);
}

/* The QSA block score. The block-key store's height is the KV pool's page count, which the
 * runtime decides, so `blocks` gives the widest a table entry can address: a bound, not the plan.
 * Table entries are page ids. */
int r3d_shape_qsa_score(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M  = gi(p, n_p, "M", 0);
    const int64_t n  = gi(p, n_p, "n", 0);
    const int64_t h  = gi(p, n_p, "heads", 0);
    const int64_t nb = gi(p, n_p, "blocks", 0);
    const int64_t s  = gi(p, n_p, "seqs", 1);
    if (n <= 0 || h <= 0 || nb <= 0 || s <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    const RadOpdDesc list[] = {
        opd(D, M, h * n),
        opd(D, nb, n),                 /* the store, bounded by the blocks one query can address */
        /* Page ids, which must index the store: the ABI default (the previous operand) fits. */
        opd_idx(s, nb, 0),
        opd_idx(s + 1, 1, M + 1, -1, RAD_OPD_F_IDX_CU),
        opd_idx(s, 1, nb + 1),         /* complete blocks per sequence, at most nb */
        opd((uint32_t)RAD_F32, M, nb),
        opd_none(),                    /* optional causal positions */
    };
    R3D_PICK(list);
}

/* hc_read's eleven operands (kernelcommon/rad_gpu_shapes.h's shape_hc_read): `inject` defaults on
 * and `group` off; with `group` the fp8 twin of the block input and its scales, and with `rotate`
 * as well the rotated twin. */
int r3d_shape_hc_read(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M  = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), hc = gi(p, n_p, "hc", 0);
    const int64_t lr = gi(p, n_p, "lowrank", 0);
    const int64_t inject = gi(p, n_p, "inject", 1);
    const int64_t group  = gi(p, n_p, "group", 0);
    const int64_t rotate = gi(p, n_p, "rotate", 0);
    const uint32_t D = act_dt(p, n_p);
    const int64_t HN = hc * n;
    const RadOpdDesc list[] = {
        opd(D, M, HN),
        opd((uint32_t)RAD_F32, HN),
        opd(D, lr, HN),
        opd(D, HN, lr),
        inject ? opd(D, hc, HN) : opd_none(),
        opd(D, M, n),
        inject ? opd(D, M, hc) : opd_none(),
        group > 0 ? opd((uint32_t)RAD_F8E4M3, M, n) : opd_none(),
        group > 0 ? opd((uint32_t)RAD_F32, M, n / (group > 0 ? group : 1)) : opd_none(),
        group > 0 && rotate ? opd((uint32_t)RAD_F8E4M3, M, n) : opd_none(),
        group > 0 && rotate ? opd((uint32_t)RAD_F32, M, n / group) : opd_none(),
    };
    R3D_PICK(list);
}

/* hc_write_read (rad_gpu_shapes.h's shape_hc_write_read): hc_read's eleven operands, h and x in-out,
 * and the previous write's gains, drawn in (0, 1) as an inject output is. */
int r3d_shape_hc_write_read(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    if (operand == 11) {
        const int64_t M = gi(p, n_p, "M", 0), hc = gi(p, n_p, "hc", 0);
        if (M <= 0 || hc <= 0) return RAD_E_UNSUPPORTED;
        const RadOpdDesc list[] = { in_unit(opd(act_dt(p, n_p), M, hc)) };
        return pick(out, 0, list, 1);
    }
    return r3d_shape_hc_read(p, n_p, operand, out);
}

/* The MTP head's entry (rad_gpu_shapes.h's shape_mtp_enter): both gains f32, the two square fc
 * matrices in the activation dtype. */
int r3d_shape_mtp_enter(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), hc = gi(p, n_p, "hc", 0);
    const uint32_t D = act_dt(p, n_p);
    const RadOpdDesc list[] = { opd(D, M, hc * n), opd(D, M, n),
                                opd((uint32_t)RAD_F32, hc * n), opd((uint32_t)RAD_F32, n),
                                opd(D, n, n), opd(D, n, n), opd(D, M, hc * n) };
    R3D_PICK(list);
}
/* The two-pass form. `b` is optional and passed: the biased form covers strictly more code. */
int r3d_shape_layernorm(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const RadOpdDesc list[] = { opd(D, M, n), opd(D, n), opd(D, n), opd(D, M, n) };  /* x,w,b,y */
    R3D_PICK(list);
}

/* add / mul share a schema and a description. `b` is described at full extent; the row-broadcast
 * form is not, since a tool that sizes by shape alone cannot tell it from a shape bug. */
static int binary_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const RadOpdDesc list[] = { opd(D, M, n), opd(D, M, n), opd(D, M, n) };   /* a, b, y */
    return pick(out, operand, list, 3);
}

int r3d_shape_add(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    return binary_shape(p, n_p, operand, out);
}
int r3d_shape_mul(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    return binary_shape(p, n_p, operand, out);
}

/* mul_weight: y = x * w, `w` one element with `scalar`, else one row of n (a per-channel gain). The
 * weight's dtype is the activation's, as libref describes it. */
int r3d_shape_mul_weight(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const int64_t wn = gi(p, n_p, "scalar", 0) ? 1 : n;
    const RadOpdDesc list[] = { opd(D, M, n), opd(D, 1, wn), opd(D, M, n) };  /* x, w, y */
    R3D_PICK(list);
}

/* x -> y, one dtype to another. Operand dtypes come from `from` and `to`; an unparseable spelling
 * falls back to f32, the widest it could mean. */
int r3d_shape_cast(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    uint32_t from = rad_dtype_parse(gs(p, n_p, "from"));
    uint32_t to   = rad_dtype_parse(gs(p, n_p, "to"));
    if (from == (uint32_t)RAD_DT_INVALID) from = (uint32_t)RAD_F32;
    if (to   == (uint32_t)RAD_DT_INVALID) to   = (uint32_t)RAD_F32;
    const RadOpdDesc list[] = { opd(from, M, n), opd(to, M, n) };       /* x, y */
    R3D_PICK(list);
}

/* The unary activations and softmax: x and y at the same extent. */
static int unary_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const RadOpdDesc list[] = { opd(D, M, n), opd(D, M, n) };           /* x, y */
    return pick(out, operand, list, 2);
}

int r3d_shape_sigmoid(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    return unary_shape(p, n_p, operand, out);
}
int r3d_shape_softmax(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    return unary_shape(p, n_p, operand, out);
}

/* NemoChonk's wide residual (r3d_nemochonk_elem_bf16.hip), as libref describes it (ref_shapes.cpp):
 * the streams [M, streams n] and one logit a stream for each of the port's weights. */
int r3d_shape_wres_read(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), s = gi(p, n_p, "streams", 3);
    if (M <= 0 || n <= 0 || s <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    const RadOpdDesc list[] = { opd(D, M, s * n), opd((uint32_t)RAD_F32, s), opd(D, M, n) };
    R3D_PICK(list);
}
int r3d_shape_wres_write(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), s = gi(p, n_p, "streams", 3);
    if (M <= 0 || n <= 0 || s <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    const RadOpdDesc list[] = { opd(D, M, n), opd(D, M, n), opd((uint32_t)RAD_F32, s),
                                opd((uint32_t)RAD_F32, s), opd(D, M, s * n) };
    R3D_PICK(list);
}

/* y = x * s with `s` a single broadcast element. */
int r3d_shape_scale(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const RadOpdDesc list[] = { opd(D, M, n), opd(D, 1), opd(D, M, n) };   /* x, s, y */
    R3D_PICK(list);
}

/* y = value. The only operand is the output. */
int r3d_shape_fill(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const RadOpdDesc list[] = { opd(D, M, n) };
    R3D_PICK(list);
}

/* ==================================================================== the model's odds and ends
 *  r3d_model_bf16.hip
 */

/* The cu_seqlens of n equal sequences: a one-element device length, drawn bounded so the row loop
 * hands the kernel a length that indexes a real sequence. */
int r3d_shape_cu_repeat(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0);
    if (M <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = { opd_idx(1, 1000), opd((uint32_t)RAD_I32, M) };  /* len, y */
    R3D_PICK(list);
}

/* In-place rotary over a fused qkv row: n_head q heads, then n_head_kv each of k and v. Positions
 * are drawn over the row count; positions contiguous from an arbitrary start are a hand case,
 * since no fill domain spells them. */
int r3d_shape_rope(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M   = gi(p, n_p, "M", 0);
    const int64_t hd  = gi(p, n_p, "head_dim", 0);
    const int64_t nh  = gi(p, n_p, "n_head", 0);
    const int64_t nkv = gi(p, n_p, "n_head_kv", nh);
    if (M <= 0 || hd <= 0 || nh <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = {
        opd((uint32_t)RAD_BF16, M, (nh + 2 * nkv) * hd),   /* qkv, INOUT */
        opd_idx(M, 0)                                     /* positions */
    };
    R3D_PICK(list);
}

/* The same row at mode axial: positions are [2, M] component-major (the vision tower's row and column),
 * each drawn below M. */
int r3d_shape_rope_axial(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M   = gi(p, n_p, "M", 0);
    const int64_t hd  = gi(p, n_p, "head_dim", 0);
    const int64_t nh  = gi(p, n_p, "n_head", 0);
    const int64_t nkv = gi(p, n_p, "n_head_kv", nh);
    if (M <= 0 || hd <= 0 || nh <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = {
        opd((uint32_t)RAD_BF16, M, (nh + 2 * nkv) * hd),   /* qkv, INOUT */
        opd_idx(2, 0, -1, 0, M)                            /* positions [2, M] */
    };
    R3D_PICK(list);
}

/* attn_dense at head_dim 72 (the vision tower): q, k, v [M, 1, hd], cu_seqlens [0, M], out [M, 1, hd]. The
 * head count is not a parameter (the kernel reads it off q); one head is the smallest geometry. */
int r3d_shape_attn_vit(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), hd = gi(p, n_p, "head_dim", 0);
    if (M <= 0 || hd <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    const RadOpdDesc list[] = { opd(D, M, 1, hd), opd(D, M, 1, hd), opd(D, M, 1, hd),
                                opd_idx(2, M, -1, (uint32_t)RAD_OPD_F_IDX_CU), opd(D, M, 1, hd) };
    R3D_PICK(list);
}

/* The cos/sin table a fused prologue reads: each position writes its own row of a [max_ctx, rot]
 * plane. Only the rows `positions` names are written, so the table's row count bounds the draw. */
int r3d_shape_rope_table(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M   = gi(p, n_p, "M", 0);
    const int64_t rot = gi(p, n_p, "rot", 0);
    if (M <= 0 || rot < 2 || (rot & 1)) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    const RadOpdDesc list[] = {
        opd_idx(M, M),          /* positions: explicit bound, it is the first operand */
        opd(D, M, rot)          /* cos_sin: cos in the first half, sin in the second */
    };
    R3D_PICK(list);
}

/* qk_norm_rope_gate: the [q|gate] projection (absent at n_head 0, the K-only form), k, the
 * [rows, rot] cos/sin plane (a position is a lookup into it, so its row count bounds the draw),
 * positions, the q and k gains (f32), and the three outputs. `gate_out` is left absent. */
int r3d_shape_qk_norm_rope_gate(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M   = gi(p, n_p, "M", 0);
    const int64_t hd  = gi(p, n_p, "head_dim", 0);
    const int64_t nq  = gi(p, n_p, "n_head", 0);
    const int64_t nkv = gi(p, n_p, "n_head_kv", 0);
    const int64_t rot = gi(p, n_p, "rot", 0);
    if (M <= 0 || hd <= 0 || nq < 0 || nkv <= 0 || rot < 2) return RAD_E_UNSUPPORTED;
    const uint32_t Q  = (uint32_t)RAD_BF16;
    const uint32_t CS = gi(p, n_p, "cs_f32", 0) ? (uint32_t)RAD_F32 : (uint32_t)RAD_BF16;
    const RadOpdDesc list[] = {
        nq ? opd(Q, M, nq * 2 * hd) : opd_none(),                /* q_gate */
        opd(Q, M, nkv * hd),                                     /* k */
        opd(CS, M, rot),                                         /* cos_sin */
        opd_idx(M, M),                                           /* positions */
        nq ? opd((uint32_t)RAD_F32, hd) : opd_none(),            /* q_w */
        opd((uint32_t)RAD_F32, hd),                              /* k_w */
        nq ? opd(Q, M, nq * hd) : opd_none(),                    /* q_out */
        opd(Q, M, nkv * hd),                                     /* k_out */
        opd_none()                                               /* gate_out */
    };
    R3D_PICK(list);
}

/* qk_norm_rope_gate_kv_store: the prologue's nine operands (r3d_shape_qk_norm_rope_gate), then
 * kv_store's `v`, `slot_mapping` (distinct slots, two blocks of slack so it is not a dense prefix)
 * and the int8 cache [n_blocks, kv_heads, block_size, 2 * head_dim + 4] or, at kv_dtype bf16, the
 * bf16 cache [n_blocks, kv_heads, block_size, 2 * head_dim]. */
int r3d_shape_qk_norm_rope_gate_kv_store(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    if (operand < 9) return r3d_shape_qk_norm_rope_gate(p, n_p, operand, out);
    const int64_t M   = gi(p, n_p, "M", 0);
    const int64_t hd  = gi(p, n_p, "head_dim", 0);
    const int64_t kvh = gi(p, n_p, "n_head_kv", 0);
    const int64_t bs  = gi(p, n_p, "block_size", 0);
    if (M <= 0 || hd <= 0 || kvh <= 0 || bs <= 0) return RAD_E_UNSUPPORTED;
    const int64_t nb = (M + bs - 1) / bs + 2;
    const bool bf = rad_dtype_parse(gs(p, n_p, "kv_dtype")) == (uint32_t)RAD_BF16;
    const RadOpdDesc list[] = {
        opd_none(), opd_none(), opd_none(), opd_none(), opd_none(), opd_none(), opd_none(),
        opd_none(), opd_none(),
        opd((uint32_t)RAD_BF16, M, kvh, hd),                         /* v */
        opd_idx(M, nb * bs, -1, RAD_OPD_F_IDX_UNIQUE),               /* slot_mapping */
        opd(bf ? (uint32_t)RAD_BF16 : (uint32_t)RAD_I8, nb, kvh, bs, bf ? 2 * hd : 2 * hd + 4) /* kv_cache, INOUT */
    };
    R3D_PICK(list);
}

/* K and V into a paged cache. Two blocks of slack over the tokens, so the slot mapping is not a
 * dense prefix. Only the cache takes `kv_dtype`; k and v are always bf16. */
int r3d_shape_kv_store(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M   = gi(p, n_p, "M", 0);
    const int64_t hd  = gi(p, n_p, "head_dim", 0);
    const int64_t kvh = gi(p, n_p, "n_head_kv", 0);
    const int64_t bs  = gi(p, n_p, "block_size", 0);
    if (M <= 0 || hd <= 0 || kvh <= 0 || bs <= 0) return RAD_E_UNSUPPORTED;
    const int64_t nb = (M + bs - 1) / bs + 2;
    const uint32_t kv = rad_dtype_parse(gs(p, n_p, "kv_dtype"));
    const uint32_t KV = kv == (uint32_t)RAD_DT_INVALID ? (uint32_t)RAD_BF16 : kv;
    /* The int8 cache stores K, V and two f16 scales in one row (abi/rad_builder.h,
     * rad_kv_row_elems): its last extent is 2 * head_dim + 4 bytes. */
    const int64_t row = 2 * hd + (KV == (uint32_t)RAD_I8 ? 4 : 0);
    const RadOpdDesc list[] = {
        opd((uint32_t)RAD_BF16, M, kvh, hd),                        /* k */
        opd((uint32_t)RAD_BF16, M, kvh, hd),                        /* v */
        opd_idx(M, nb * bs, -1, RAD_OPD_F_IDX_UNIQUE),              /* slot_mapping */
        opd(KV, nb, kvh, bs, row)                                   /* kv_cache, INOUT */
    };
    R3D_PICK(list);
}

/* x[r] = wte[ids[r] - vocab_offset]. Ids are global, so the draw's bound is `vocab_offset + n_vocab`:
 * under a shard the draw crosses the slice boundary and exercises the zero-row path. */
int r3d_shape_embed_lookup(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M  = gi(p, n_p, "M", 0);
    const int64_t ne = gi(p, n_p, "n_embd", 0);
    const int64_t nv = gi(p, n_p, "n_vocab", 0);
    const int64_t vo = gi(p, n_p, "vocab_offset", 0);
    if (M <= 0 || ne <= 0 || nv <= 0 || vo < 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    const RadOpdDesc list[] = {
        opd_idx(M, vo + nv),        /* tokens */
        opd(D, nv, ne),             /* wte */
        opd(D, M, ne)               /* x */
    };
    R3D_PICK(list);
}

/* The source is 4x the gathered height so the gather is not the identity; `idx` draws over those
 * 4M rows. */
int r3d_shape_gather_rows(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const RadOpdDesc list[] = { opd(D, 4 * M, n), opd_idx(M, 0), opd(D, M, n) };  /* x, idx, y */
    R3D_PICK(list);
}

/* The destination is 4x the scattered height, since onto exactly M rows a kernel ignoring `idx`
 * could pass; unnamed rows must come back unchanged. Indices are distinct, as a shared destination
 * is a race. */
int r3d_shape_scatter_rows(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const RadOpdDesc list[] = {
        opd(D, M, n), opd_idx(M, 4 * M, -1, RAD_OPD_F_IDX_UNIQUE), opd(D, 4 * M, n)
    };                                                                /* v, idx, x (INOUT) */
    R3D_PICK(list);
}

/* ================================================================== quantisation
 *  r3d_quant_fp8.hip
 */

/* Codes row-major at [M, n], one f32 scale per (row, `group` of n). `dtype` names the input; the
 * output's dtype is in the op name. */
int r3d_shape_quant_act_fp8(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const int64_t ng = scale_groups(n, gi(p, n_p, "group", 0));
    const RadOpdDesc list[] = {
        opd(D, M, n), opd((uint32_t)RAD_F8E4M3, M, n), opd((uint32_t)RAD_F32, M, ng)
    };                                                                /* x, q, scale */
    R3D_PICK(list);
}

/* scale_rows: x [M, n], one scalar a row -- [M] or [M, 1], the extent is the row count either
 * way -- an optional [M, n] add, and y [M, n]. Mirrors the shared description (kernelcommon's
 * shape_scale_rows), hand-written here like its neighbours. */
int r3d_shape_scale_rows(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    if (M <= 0 || n <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    const RadOpdDesc list[] = { opd(D, M, n), opd(D, M), opd(D, M, n), opd(D, M, n) };
    R3D_PICK(list);                                                  /* x, s, add, y */
}

/* The per-group int8 the i8a8 GEMM reads: the fp8 quantiser's extents with int8 codes. */
/* The Hadamard-rotated int8: the same three planes as quant_act_i8 (x, q, scale), no row sums. */

/* The GELU-gated product quantiser: gate_up [M, 2n], q [M, n] i8, scale [M], out_bf16 [M, n]. */

/* The prefill-overlap length trim: seqused [max_seqs], tail [trim] (extent carries the count),
 * out [max_seqs]. */

/* The QSA tail: k [M, n], pos [M], cu [seqs+1], state [seqs, 1, ring, n] (inout), sidx [seqs]. */

/* The gated Hadamard int8: a [M, n], b [M, n] (optional, fused gate_up when absent), q [M, n] i8,
 * scale [M]. */

/* The rotated fp8: x [M, n], q [M, n] E4M3, scale [M, n/group]. */
int r3d_shape_had_quant_act_fp8(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const int64_t ng = scale_groups(n, gi(p, n_p, "group", 0));
    const RadOpdDesc list[] = { opd(D, M, n), opd((uint32_t)RAD_F8E4M3, M, n),
                                opd((uint32_t)RAD_F32, M, ng) };
    R3D_PICK(list);
}

/* The gated rotated fp8: gate_up [M, 2n], q [M, n] E4M3, scale [M, n/group], out_bf16 [M, n]. */
int r3d_shape_gated_had_quant_fp8(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const int64_t ng = scale_groups(n, gi(p, n_p, "group", 0));
    const RadOpdDesc list[] = { opd(D, M, 2 * n), opd((uint32_t)RAD_F8E4M3, M, n),
                                opd((uint32_t)RAD_F32, M, ng), opd(D, M, n) };
    R3D_PICK(list);
}

/* gate_quant_fp8 (libhalo/halo_fused_quant_fp8.hip's gate section): the shared kernelcommon description
 * (rad_gpu_shapes.h's shape_gate_quant_fp8, non-r4d branch) hand-written here, as the other quant
 * hooks of this file are -- r3d_shapes.cpp includes the header without RAD_SHAPES_PFX, so only
 * the common branch exports. Operands: [0] gate [1] x [2] q [3] scale [4] out_bf16?. */
int r3d_shape_gate_quant_fp8(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0);
    const int64_t n = gi(p, n_p, "n", 0);
    const int64_t g = gi(p, n_p, "group", R3D_FP8_BLOCK);
    const uint32_t D = act_dt(p, n_p);
    /* 128, or IQ8R's 256 for the rotated form (r3dh_args.h's R3DH_I8_GROUP_WIDE). */
    if (g != R3D_FP8_BLOCK && g != 256) return RAD_E_UNSUPPORTED;
    const int64_t xg = gi(p, n_p, "x_groups", 1);
    if (xg < 1 || n % xg != 0 || (xg > 1 && (n / xg) % g != 0)) return RAD_E_UNSUPPORTED;
    /* A row is a (token, head) pair: `M` is tokens * n_head and `n` is head_dim, so the gate is a
     * fixed stride inside the [q|gate] projection and the scale plane lands where the out
     * projection reads it. In the engine the gate is a column slice; described flat. With
     * x_groups > 1, x holds x_groups stacked [M, n/x_groups] planes from parallel group GEMMs. */
    const RadOpdDesc l[] = {
        opd(D, M, n),
        opd(D, xg * M, n / xg),
        opd((uint32_t)RAD_F8E4M3, M, n),
        opd((uint32_t)RAD_F32, M, (n + g - 1) / g),
        opd(D, M, n),
    };
    R3D_PICK(l);
}

/* The column fp8: x [M, n], y [M, n] E4M3, scale [n] (one per column). */
int r3d_shape_quant_cols_fp8(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const RadOpdDesc list[] = { opd(D, M, n), opd((uint32_t)RAD_F8E4M3, M, n),
                                opd((uint32_t)RAD_F32, n, 1) };
    R3D_PICK(list);
}

/* The rotated grouped int8: x [M, n], q [M, n] i8 (row-major), scale [M, n/group]. */
int r3d_shape_had_quant_act_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const int64_t ng = scale_groups(n, gi(p, n_p, "group", 0));
    const RadOpdDesc list[] = { opd(D, M, n), opd((uint32_t)RAD_I8, M, n),
                                opd((uint32_t)RAD_F32, M, ng) };
    R3D_PICK(list);
}

/* The gated rotated grouped int8: gate_up [M, 2n], q [M, n] i8 (row-major), scale [M, n/group]. */
int r3d_shape_gated_had_quant_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const int64_t ng = scale_groups(n, gi(p, n_p, "group", 0));
    const RadOpdDesc list[] = { opd(D, M, 2 * n), opd((uint32_t)RAD_I8, M, n),
                                opd((uint32_t)RAD_F32, M, ng), opd(D, M, n) };
    R3D_PICK(list);
}

/* act(gate) * x + rotated grouped int8: gate [M, n], x [M, n], q [M, n] i8 (row-major),
 * scale [M, n/group], out_bf16 [M, n] (optional). */
int r3d_shape_gate_had_quant_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const int64_t ng = scale_groups(n, gi(p, n_p, "group", 0));
    const RadOpdDesc list[] = { opd(D, M, n), opd(D, M, n), opd((uint32_t)RAD_I8, M, n),
                                opd((uint32_t)RAD_F32, M, ng), opd(D, M, n) };
    R3D_PICK(list);
}

/* The RMS norm + rotated grouped int8: x [M, n], residual [M, n] (optional), w [n],
 * q [M, n] i8 (row-major), scale [M, n/group], out_bf16 [M, n] (optional). */
int r3d_shape_rmsnorm_had_quant_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const int64_t ng = scale_groups(n, gi(p, n_p, "group", 0));
    const RadOpdDesc list[] = { opd(D, M, n), opd(D, M, n), opd((uint32_t)RAD_F32, n),
                                opd((uint32_t)RAD_I8, M, n), opd((uint32_t)RAD_F32, M, ng),
                                opd(D, M, n) };
    R3D_PICK(list);
}

/* norm_add_norm_route_i8g: a [M, n], w_a [n] f32, x [M, n] (in and out), w_y [n], y [M, n], w_r [n], r [M, n],
 * w_e [n], q [M, n] i8, qs [M, n/group] f32. */
int r3d_shape_norm_add_norm_route(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p), F = (uint32_t)RAD_F32;
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const int64_t ng = scale_groups(n, gi(p, n_p, "group", 0));
    const RadOpdDesc list[] = { opd(D, M, n), opd(F, n), opd(D, M, n), opd(F, n), opd(D, M, n),
                                opd(F, n), opd(D, M, n), opd(F, n), opd((uint32_t)RAD_I8, M, n),
                                opd(F, M, ng) };
    R3D_PICK(list);
}

/* join_add_scale: d [M, n], w_d [n] f32, r [M, n], w_r [n], w_j [n], x [M, n] (in and out), s bf16 [1],
 * and the optional pair w_n [n] f32, y [M, n]; the description passes both. */
int r3d_shape_join_add_scale(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p), F = (uint32_t)RAD_F32;
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const RadOpdDesc list[] = { opd(D, M, n), opd(F, n), opd(D, M, n), opd(F, n), opd(F, n),
                                opd(D, M, n), opd((uint32_t)RAD_BF16, 1), opd(F, n), opd(D, M, n) };
    R3D_PICK(list);
}

/* The RMS norm + per-row int8: x [M, n], residual [M, n] (optional), w [n], q [M, n] i8,
 * scale [M], out_bf16 [M, n] (optional), w_post [n] (optional), scalar [1] (optional). */
int r3d_shape_rmsnorm_quant_i8(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const RadOpdDesc list[] = { opd(D, M, n), opd(D, M, n), opd(D, n, 1), opd((uint32_t)RAD_I8, M, n),
                                opd((uint32_t)RAD_F32, M, 1), opd(D, M, n), opd(D, n, 1),
                                opd(D, 1, 1) };
    R3D_PICK(list);
}

int r3d_shape_quant_act_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const int64_t ng = scale_groups(n, gi(p, n_p, "group", 0));
    const RadOpdDesc list[] = {
        opd(D, M, n), opd((uint32_t)RAD_I8, M, n), opd((uint32_t)RAD_F32, M, ng)
    };                                                                /* x, q, scale */
    R3D_PICK(list);
}

/* The gated form: gate_up is [M, 2n] with the gate first, and what is quantised is
 * act(gate) * up over n columns. */
int r3d_shape_gated_quant_fp8(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const int64_t ng = scale_groups(n, gi(p, n_p, "group", 0));
    const RadOpdDesc list[] = {
        opd(D, M, 2 * n),
        opd((uint32_t)RAD_F8E4M3, M, n),
        opd((uint32_t)RAD_F32, M, ng),
        opd((uint32_t)RAD_BF16, M, n)
    };                                                       /* gate_up, q, scale, out_bf16 */
    R3D_PICK(list);
}

/* y = code * scale. `dtype` names the code: E4M3 or E5M2 (checkpoint fp8) or i8. The scale is
 * drawn in (0, 1), see in_unit(). */
int r3d_shape_dequant(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const int64_t g = gi(p, n_p, "group", 0);
    const uint32_t qd = rad_dtype_parse(gs(p, n_p, "dtype"));
    const uint32_t Q  = qd == (uint32_t)RAD_DT_INVALID ? (uint32_t)RAD_I8 : qd;
    const RadOpdDesc list[] = {
        opd(Q, M, n), in_unit(opd((uint32_t)RAD_F32, M, scale_groups(n, g))),
        opd((uint32_t)RAD_BF16, M, n)
    };                                                                /* q, scale, y */
    R3D_PICK(list);
}

/* ================================================================== gemm
 *  r3d_gemm_bf16_nt_m16.hip, r3d_gemm_bf16_nt_tiled.hip, r3d_gemm_fp8a16_nt_m1.hip
 */

/* y[M,N] = a[M,K] @ b[N,K]^T. Both operands are k-contiguous (the "nt" in the name). */
int r3d_shape_gemm_nt(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), N = gi(p, n_p, "N", 0), K = gi(p, n_p, "K", 0);
    const RadOpdDesc list[] = { opd(D, M, K), opd(D, N, K), opd(D, M, N) };   /* a, b, y */
    R3D_PICK(list);
}
/* y[M,N] = a[M,K] @ b[N,K]^T with an F32 weight and output: the router's logits and the index
 * gates, the row's own dtype. */
int r3d_shape_gemm_nt_f32(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), N = gi(p, n_p, "N", 0), K = gi(p, n_p, "K", 0);
    const RadOpdDesc list[] = { opd((uint32_t)RAD_BF16, M, K), opd((uint32_t)RAD_F32, N, K),
                                opd((uint32_t)RAD_F32, M, N) };   /* a, b, y */
    R3D_PICK(list);
}

/* y[M,N] = res + act(a[M,K] @ b[N,K]^T + bias[N]): the schema's five operands, `res` present
 * (the kernel reads it; an absent one is the ABI's null data) and `bias` at bf16 or f32. */
int r3d_shape_gemm_nt_bias(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), N = gi(p, n_p, "N", 0), K = gi(p, n_p, "K", 0);
    const uint32_t D = act_dt(p, n_p);
    const RadOpdDesc list[] = { opd(D, M, K), opd(D, N, K), opd(D, N), opd(D, M, N),
                                opd(D, M, N) };   /* a, b, bias, res, y */
    R3D_PICK(list);
}


/* The vocabulary projection, transcribed from ref_logits_gemm_shape: x [M, n_embd] and the head
 * [n_vocab, n_embd] in the activation's dtype, logits in f32 because every sampler stage reads
 * f32 (a prefill band's plane is 1.07 GB at M=2048). Unlike the reference row, which also places
 * the head (`ref_layout_head`), this row reads the head where it is stored, so it declares only a
 * shape hook. */
int r3d_shape_logits_gemm_bf16(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), nv = gi(p, n_p, "n_vocab", 0), ne = gi(p, n_p, "n_embd", 0);
    if (M <= 0 || nv <= 0 || ne <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    const RadOpdDesc list[] = { opd(D, M, ne), opd(D, nv, ne), opd(RAD_F32, M, nv) };
    R3D_PICK(list);                              /* x, lm_head, logits */
}

/* The quantised GEMM. `dtype` names the scheme, which fixes which operands are coded:
 *
 *   fp8a16   a bf16, b the checkpoint's E4M3 [N][K], b_scale one f32 per 128x128 block (the
 *            container's `weight_scale_inv`, whose dtype the container states: f32 at fp8a8f32,
 *            bf16 as DeepSeek's own scales are).
 *   fp8a8    a E4M3 against a_scale, one f32 per (row, `group` of K): quant_act_fp8's output, so
 *            the two rows state the same group.
 *   i8a8     i8 codes on both axes with an f32 scale per (row, `group`).
 *
 * `b_scale` is block-major [ceil(N/pb), ceil(K/pb)] for fp8 and row-major [N, ceil(K/group)] for
 * i8, as each checkpoint stores it. */
int r3d_shape_gemm_nt_q(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), N = gi(p, n_p, "N", 0), K = gi(p, n_p, "K", 0);
    if (M <= 0 || N <= 0 || K <= 0) return RAD_E_UNSUPPORTED;
    int64_t group = gi(p, n_p, "group", 0);
    if (group <= 0) group = R3D_FP8_BLOCK;      /* the block every block-scaled checkpoint uses */
    const int64_t kb = (K + group - 1) / group, nb = (N + group - 1) / group;
    const char* q = gs(p, n_p, "dtype");
    const bool i8a8 = q && !std::strcmp(q, "i8a8");
    const bool a8   = q && (!std::strcmp(q, "fp8a8") || i8a8);

    RadOpdDesc list[R3D_GEMM_Q_NOPERAND];
    list[0] = opd(i8a8 ? (uint32_t)RAD_I8 : (a8 ? (uint32_t)RAD_F8E4M3 : (uint32_t)RAD_BF16),
                  M, K);                                              /* a */
    list[1] = a8 ? in_unit(opd((uint32_t)RAD_F32, M, kb)) : opd_none();   /* a_scale */
    list[2] = opd(i8a8 ? (uint32_t)RAD_I8 : (uint32_t)RAD_F8E4M3, N, K);  /* b */
    list[3] = in_unit(opd((uint32_t)RAD_F32, i8a8 ? N : nb, kb));         /* b_scale */
    list[4] = opd((uint32_t)RAD_BF16, M, N);                             /* y */
    list[5] = opd_none();                                                /* a_sum */
    list[6] = opd_none();                                                /* b_ref */
    return pick(out, operand, list, R3D_GEMM_Q_NOPERAND);
}

/* The int8 trunk grid (i8a8, i8a8h), as libref describes it: quant_act_i8g's (or its rotated
 * twin's) row-major codes with an f32 scale per (row, `group` of K), against int8 codes [N, K]
 * with a bf16 scale per (row, `group` of K). No zero point, so both sums are absent. */

/* The OCP-MXFP4 grid, as libref describes it: an e2m1 weight [N, K], two a byte, with one e8m0
 * exponent per 32 of K ([N, K/32]); `b_ref` is the same exponent plane, accepted and ignored. The
 * activation is the fp8a8 row's: E4M3 against one f32 per (row, 128 of K), drawn in (0, 1). Both
 * zero-point operands are absent since the scale is symmetric. */
int r3d_shape_gemm_nt_q_mxfp4a8(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), N = gi(p, n_p, "N", 0), K = gi(p, n_p, "K", 0);
    if (M <= 0 || N <= 0 || K <= 0) return RAD_E_UNSUPPORTED;
    if (K % 128) return RAD_E_UNSUPPORTED;   /* the activation's scale group and the 32-block */
    const char* q = gs(p, n_p, "dtype");
    if (!q || std::strcmp(q, "mxfp4a8") != 0) return RAD_E_UNSUPPORTED;
    const int64_t kb = K / 128;
    RadOpdDesc list[R3D_GEMM_Q_NOPERAND];
    list[0] = opd((uint32_t)RAD_F8E4M3, M, K);                          /* a */
    RadOpdDesc as = opd((uint32_t)RAD_F32, M, kb);                      /* a_scale */
    as.fill = RAD_FILL_SIGMOID;                                         /* a quantiser's (0, 1) */
    list[1] = as;
    list[2] = opd((uint32_t)RAD_FP4E2M1, N, K);                         /* b: e2m1, two a byte */
    /* The e8m0 scale is filled with 127, the factor 2^0. A normal draw of the u8 grid reaches
     * exponents near 227 (2^100) and overflows the output's finiteness check; 127 is where real
     * checkpoints cluster and is not a reserved value. */
    RadOpdDesc e8 = opd((uint32_t)RAD_E8M0, N, K / 32);                 /* b_scale: e8m0 */
    e8.fill = RAD_FILL_INDEX;
    e8.idx_const = 127;
    list[3] = e8;
    list[4] = opd((uint32_t)RAD_BF16, M, N);                            /* y */
    list[5] = opd_none();                                               /* a_sum */
    list[6] = e8;                                                       /* b_ref: the e8 plane */
    return pick(out, operand, list, R3D_GEMM_Q_NOPERAND);
}

/* The symmetric int4 / int8 weight grids, as libref describes them: int8 activations in the step
 * order against signed codes (I4 two a byte, or I8) with one f16 scale per (row, 128 of K) and one
 * f32 activation scale per row, drawn in (0, 1). No zero point and no a_sum: the dequant is code
 * times scale. */
static int shape_inta8(const RadParam* p, int n_p, int operand, RadOpdDesc* out, const char* q,
                       uint32_t bdt)
{
    const int64_t M = gi(p, n_p, "M", 0), N = gi(p, n_p, "N", 0), K = gi(p, n_p, "K", 0);
    if (M <= 0 || N <= 0 || K <= 0) return RAD_E_UNSUPPORTED;
    if (K % 128) return RAD_E_UNSUPPORTED;   /* the weight's scale group */
    const char* d = gs(p, n_p, "dtype");
    if (!d || std::strcmp(d, q) != 0) return RAD_E_UNSUPPORTED;
    const int64_t kb = K / 128;
    RadOpdDesc list[R3D_GEMM_Q_NOPERAND];
    list[0] = opd((uint32_t)RAD_I8, M, K);                            /* a, step order */
    RadOpdDesc as = opd((uint32_t)RAD_F32, M, 1);                     /* a_scale, per row */
    as.fill = RAD_FILL_SIGMOID;
    list[1] = as;
    list[2] = opd(bdt, N, K);                                         /* b: the signed codes */
    list[3] = opd((uint32_t)RAD_F16, N, kb);                          /* b_scale */
    list[4] = opd((uint32_t)RAD_BF16, M, N);                          /* y */
    list[5] = opd_none();                                             /* a_sum */
    list[6] = opd_none();                                             /* b_ref */
    return pick(out, operand, list, R3D_GEMM_Q_NOPERAND);
}

int r3d_shape_gemm_nt_q_w4a8(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    return shape_inta8(p, n_p, operand, out, "w4a8", (uint32_t)RAD_I4);
}

int r3d_shape_gemm_nt_q_w8a8(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    return shape_inta8(p, n_p, operand, out, "w8a8", (uint32_t)RAD_I8);
}

/* The int8 trunk grid (i8a8, i8a8h), as libref describes it: quant_act_i8g's (or its rotated
 * twin's) row-major codes with an f32 scale per (row, `group` of K), against int8 codes [N, K]
 * with a bf16 scale per (row, `group` of K). No zero point, so both sums are absent. */
int r3d_shape_gemm_nt_q_i8a8(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), N = gi(p, n_p, "N", 0), K = gi(p, n_p, "K", 0);
    if (M <= 0 || N <= 0 || K <= 0) return RAD_E_UNSUPPORTED;
    int64_t group = gi(p, n_p, "group", 0);
    if (group <= 0) group = R3D_W8_GROUP;
    if (K % group) return RAD_E_UNSUPPORTED;
    const int64_t kb = K / group;
    RadOpdDesc list[R3D_GEMM_Q_NOPERAND];
    list[0] = opd((uint32_t)RAD_I8, M, K);                               /* a */
    list[1] = in_unit(opd((uint32_t)RAD_F32, M, kb));                    /* a_scale */
    list[2] = opd((uint32_t)RAD_I8, N, K);                               /* b */
    list[3] = in_unit(opd((uint32_t)RAD_BF16, N, kb));                   /* b_scale */
    list[4] = opd((uint32_t)RAD_BF16, M, N);                             /* y */
    list[5] = opd_none();                                                /* a_sum */
    list[6] = opd_none();                                                /* b_ref */
    return pick(out, operand, list, R3D_GEMM_Q_NOPERAND);
}

}  /* extern "C" */


/* ==================================================================== r3d_sample_f32.hip, r3d_attn_paged_h128.hip
 *
 * The vocabulary and the sampler. The schemas in r3d_rows.cpp are transcribed from libref, and
 * every extent, dtype, fill domain and flag below is libref's: a description that differs is a
 * case kbench skips with a one-line notice.
 *
 * The sampler's `params` operand is one plane with fill domain `RAD_FILL_SAMPLE_PARAMS`: the ABI's
 * `RadSampleParams`, 96 bytes (24 f32 words) a row. `fill_chunk` and `idx_max` place the history
 * window and the mask-row count inside it, so the draw yields a window that fits and a `mask_row`
 * that is a row of the bitmask plane (or -1, an unconstrained row).
 */

/* The sampler's parameter plane: [M, 24] f32, one RadSampleParams a row. */
RadOpdDesc opd_params(int64_t M, int64_t hist, int64_t mask_rows) {
    RadOpdDesc d = opd((uint32_t)RAD_F32, M, 24);
    d.fill       = (uint32_t)RAD_FILL_SAMPLE_PARAMS;
    d.fill_chunk = hist;
    d.idx_max    = mask_rows;
    return d;
}

/* libref's widths: a plausible deployment history window, and a candidate width narrower than the
 * vocabulary but wide enough for the narrowing stages. */
enum { kHist = 64, kCand = 64 };

/* Reads M and n_vocab, the extents every vocabulary-width stage opens with. */
int sample_vocab(const RadParam* p, int n_p, int64_t* M, int64_t* nv) {
    *M  = gi(p, n_p, "M", 0);
    *nv = gi(p, n_p, "n_vocab", 0);
    return (*M > 0 && *nv > 0) ? RAD_OK : RAD_E_UNSUPPORTED;
}

/* silu(gate) * up over one fused projection: the operand is [M, 2n] and the output [M, n]. */
int r3d_shape_silu_mul(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const RadOpdDesc list[] = { opd(D, M, 2 * n), opd(D, M, n) };   /* gate_up (gate first), y */
    R3D_PICK(list);
}

/* The fused add + norm + quantiser. `residual` is INOUT and holds the bf16 sum the variance reads,
 * so it has x's shape. The optional `out_bf16` is the value the codes were taken over, for tests. */
int r3d_shape_rmsnorm_quant_fp8(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const int64_t ng = scale_groups(n, gi(p, n_p, "group", 0));
    const RadOpdDesc list[] = { opd(D, M, n), opd(D, M, n), opd(D, n),
                                opd((uint32_t)RAD_F8E4M3, M, n), opd((uint32_t)RAD_F32, M, ng),
                                opd((uint32_t)RAD_BF16, M, n) };
    R3D_PICK(list);                          /* x, residual, w, q, scale, out_bf16 */
}

/* Paged attention over one sequence. A context equal to the query length exercises no deep paging,
 * KV split or window, so `ctx` wins when given and is never below the query. `q_len` is the ranged
 * parameter; decode and prefill chunks are different kernels (docs/OPS.md). */
int r3d_shape_attn_paged(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M   = gi(p, n_p, "q_len", 0);
    const int64_t hd  = gi(p, n_p, "head_dim", 0);
    const int64_t bs  = gi(p, n_p, "block_size", 16);
    const int64_t gqa = gi(p, n_p, "gqa", 1);
    const int64_t nh  = gi(p, n_p, "n_head", gqa);
    if (M <= 0 || hd <= 0 || bs <= 0 || gqa <= 0 || nh <= 0 || nh % gqa) return RAD_E_UNSUPPORTED;
    const int64_t kvh = nh / gqa;
    const int64_t S   = 1;
    /* `ctx` as the reference spells it, not the band's `max_ctx`; absent, the context is the
     * query chunk. */
    int64_t ctx = gi(p, n_p, "ctx", 0);
    if (ctx < M) ctx = M;
    const int64_t max_blocks = (ctx + bs - 1) / bs;

    const uint32_t Q  = act_dt(p, n_p);
    const uint32_t kv = rad_dtype_parse(gs(p, n_p, "kv_dtype"));
    const uint32_t KV = kv == (uint32_t)RAD_DT_INVALID ? Q : kv;

    const RadOpdDesc list[] = {
        opd(Q,  S * M, nh, hd),                                 /* q */
        /* an int8 cache's row is 2 * head_dim + 4 (K codes, V codes, an f16 scale each), as
         * r3d_shape_attn_paged_i8 declares it; a rotated i4r / i6r cache's row is rad_kvr_row_bytes'
         * (abi/rad_kv_i4r.h): head_dim + 4 and 1.5 head_dim + 4 -- K's and V's codes packed, the
         * two f16 scales at the end (the gate_quant rows over those caches reach this hook through
         * their delegation of operands 0..7) */
        opd(KV, max_blocks, kvh, bs,
            kv == (uint32_t)RAD_I8  ? 2 * hd + 4
          : kv == (uint32_t)RAD_I4R ? hd + 4
          : kv == (uint32_t)RAD_I6R ? hd * 3 / 2 + 4 : 2 * hd), /* kv_cache */
        opd_idx(S, max_blocks, -1, 0, max_blocks),              /* block_table: indexes blocks,
                                                                   may repeat -- a page table */
        opd_idx(S, 0, ctx),                                     /* seqused: a constant, not a draw */
        opd_none(),                                             /* k_descale: no per-(seq,head) */
        opd_none(),                                             /* v_descale */
        opd_none(),                                             /* cu_seqlens: the rectangular
                                                                   reading at one sequence */
        opd(Q,  S * M, nh, hd)                                  /* out */
    };
    R3D_PICK(list);
}
/* attn_paged over the int8 cache (r3d_attn_decode_h256.hip): r3d_shape_attn_paged's eight operands,
 * but the cache is int8 and a token's row is 2 * head_dim + 4 bytes (K codes, V codes, an f16 scale
 * each); no descales. */
int r3d_shape_attn_paged_i8(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M   = gi(p, n_p, "q_len", 0);
    const int64_t hd  = gi(p, n_p, "head_dim", 0);
    const int64_t bs  = gi(p, n_p, "block_size", 16);
    const int64_t gqa = gi(p, n_p, "gqa", 1);
    const int64_t nh  = gi(p, n_p, "n_head", gqa);
    if (M <= 0 || hd <= 0 || bs <= 0 || gqa <= 0 || nh <= 0 || nh % gqa) return RAD_E_UNSUPPORTED;
    const int64_t kvh = nh / gqa;
    const int64_t S   = 1;
    int64_t ctx = gi(p, n_p, "ctx", 0);
    if (ctx < M) ctx = M;
    const int64_t max_blocks = (ctx + bs - 1) / bs;
    const uint32_t Q = act_dt(p, n_p);

    const RadOpdDesc list[] = {
        opd(Q,  S * M, nh, hd),                                 /* q */
        opd((uint32_t)RAD_I8, max_blocks, kvh, bs, 2 * hd + 4), /* kv_cache */
        opd_idx(S, max_blocks, -1, 0, max_blocks),              /* block_table */
        opd_idx(S, 0, ctx),                                     /* seqused */
        opd_none(),                                             /* k_descale */
        opd_none(),                                             /* v_descale */
        opd_none(),                                             /* cu_seqlens */
        opd(Q,  S * M, nh, hd)                                  /* out */
    };
    R3D_PICK(list);
}
/* attn_paged_qrow_tree (r3dh_attn_window.hip's TREE instances): r3d_shape_attn_paged's eight
 * operands plus the parents, one int32 a row, each an ordinary causal one (-2): a drawn plane would
 * name parents that are not a tree. */
int r3d_shape_attn_paged_tree(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M   = gi(p, n_p, "q_len", 0);
    const int64_t hd  = gi(p, n_p, "head_dim", 0);
    const int64_t bs  = gi(p, n_p, "block_size", 16);
    const int64_t gqa = gi(p, n_p, "gqa", 1);
    const int64_t nh  = gi(p, n_p, "n_head", gqa);
    if (M <= 0 || hd <= 0 || bs <= 0 || gqa <= 0 || nh <= 0 || nh % gqa) return RAD_E_UNSUPPORTED;
    const int64_t kvh = nh / gqa;
    const int64_t S   = 1;
    int64_t ctx = gi(p, n_p, "ctx", 0);
    if (ctx < M) ctx = M;
    const int64_t max_blocks = (ctx + bs - 1) / bs;

    const uint32_t Q  = act_dt(p, n_p);
    const uint32_t kv = rad_dtype_parse(gs(p, n_p, "kv_dtype"));
    const uint32_t KV = kv == (uint32_t)RAD_DT_INVALID ? Q : kv;

    const RadOpdDesc list[] = {
        opd(Q,  S * M, nh, hd),                                 /* q */
        opd(KV, max_blocks, kvh, bs, 2 * hd),                   /* kv_cache */
        opd_idx(S, max_blocks, -1, 0, max_blocks),              /* block_table */
        opd_idx(S, 0, ctx),                                     /* seqused */
        opd_none(),                                             /* k_descale */
        opd_none(),                                             /* v_descale */
        opd_none(),                                             /* cu_seqlens */
        opd(Q,  S * M, nh, hd),                                 /* out */
        opd_idx(S * M, M - 1, -2)                               /* spec_parent: -2 a causal row,
                                                                   else a parent's index */
    };
    R3D_PICK(list);
}
/* attn_paged_qrow_tree over the int8 cache: r3d_shape_attn_paged_i8's eight operands plus the
 * parents, as r3d_shape_attn_paged_tree. */
int r3d_shape_attn_paged_i8_tree(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M   = gi(p, n_p, "q_len", 0);
    const int64_t hd  = gi(p, n_p, "head_dim", 0);
    const int64_t bs  = gi(p, n_p, "block_size", 16);
    const int64_t gqa = gi(p, n_p, "gqa", 1);
    const int64_t nh  = gi(p, n_p, "n_head", gqa);
    if (M <= 0 || hd <= 0 || bs <= 0 || gqa <= 0 || nh <= 0 || nh % gqa) return RAD_E_UNSUPPORTED;
    const int64_t kvh = nh / gqa;
    const int64_t S   = 1;
    int64_t ctx = gi(p, n_p, "ctx", 0);
    if (ctx < M) ctx = M;
    const int64_t max_blocks = (ctx + bs - 1) / bs;
    const uint32_t Q = act_dt(p, n_p);

    const RadOpdDesc list[] = {
        opd(Q,  S * M, nh, hd),                                 /* q */
        opd((uint32_t)RAD_I8, max_blocks, kvh, bs, 2 * hd + 4), /* kv_cache */
        opd_idx(S, max_blocks, -1, 0, max_blocks),              /* block_table */
        opd_idx(S, 0, ctx),                                     /* seqused */
        opd_none(),                                             /* k_descale */
        opd_none(),                                             /* v_descale */
        opd_none(),                                             /* cu_seqlens */
        opd(Q,  S * M, nh, hd),                                 /* out */
        opd_idx(S * M, M - 1, -2)                               /* spec_parent */
    };
    R3D_PICK(list);
}


/* attn_paged_rel (Inkling 2's attention, r3dh_attn_rel.hip): attn_paged's operands, then r
 * [q_len, n_head, d_rel] at q's dtype, rel_proj [d_rel, extent] f32 and sinks [q_len, n_head] f32,
 * then out. (libr4d's and libhalo's, as shared, in this file's own helpers.) */
int r3d_shape_attn_paged_rel(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    if (operand < 7) {
        const uint32_t kv = rad_dtype_parse(gs(p, n_p, "kv_dtype"));
        return kv == (uint32_t)RAD_I8 ? r3d_shape_attn_paged_i8(p, n_p, operand, out)
                                      : r3d_shape_attn_paged(p, n_p, operand, out);
    }
    if (operand == 10) return r3d_shape_attn_paged(p, n_p, 7, out);
    const int64_t q_len = gi(p, n_p, "q_len", 0);
    const int64_t nh    = gi(p, n_p, "n_head", 0);
    const int64_t dr    = gi(p, n_p, "d_rel", 0);
    const int64_t ext   = gi(p, n_p, "extent", 0);
    if (q_len <= 0 || nh <= 0 || dr <= 0 || ext <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t Q = act_dt(p, n_p);
    const RadOpdDesc list[] = {
        opd_none(), opd_none(), opd_none(), opd_none(), opd_none(), opd_none(), opd_none(),
        opd(Q, q_len, nh, dr),
        opd((uint32_t)RAD_F32, dr, ext),
        opd((uint32_t)RAD_F32, q_len, nh)
    };
    R3D_PICK(list);
}

/* attn_paged_sink (libhalo's windowed kernels with the sink folded in): attn_paged's operands with
 * the sink logits -- one f32 per query head, which the kernel reads at [kv_head * gqa + g] --
 * before the output. Operands 0..6 are attn_paged's, at the cache's own row width; 8 is the
 * output at q's dtype. (libr4d's and libhalo's, as shared, in this file's own helpers.) */
int r3d_shape_attn_paged_sink(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    if (operand < 7) {
        const uint32_t kv = rad_dtype_parse(gs(p, n_p, "kv_dtype"));
        return kv == (uint32_t)RAD_I8 ? r3d_shape_attn_paged_i8(p, n_p, operand, out)
                                      : r3d_shape_attn_paged(p, n_p, operand, out);
    }
    if (operand == 8) return r3d_shape_attn_paged(p, n_p, 7, out);
    const int64_t nh = gi(p, n_p, "n_head", 0);
    if (nh <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = {
        opd_none(), opd_none(), opd_none(), opd_none(), opd_none(), opd_none(), opd_none(),
        opd((uint32_t)RAD_F32, nh)
    };
    R3D_PICK(list);
}
/* attn_paged_gate_had_quant (r3d_attn_decode_h256.hip's ghq entries): r3d_shape_attn_paged_i8's
 * eight operands, then the gate and the quantiser's two outputs over the same (token, head) rows. */
int r3d_shape_attn_paged_ghq_i8(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M   = gi(p, n_p, "q_len", 0);
    const int64_t hd  = gi(p, n_p, "head_dim", 0);
    const int64_t bs  = gi(p, n_p, "block_size", 16);
    const int64_t gqa = gi(p, n_p, "gqa", 1);
    const int64_t nh  = gi(p, n_p, "n_head", gqa);
    if (M <= 0 || hd <= 0 || bs <= 0 || gqa <= 0 || nh <= 0 || nh % gqa) return RAD_E_UNSUPPORTED;
    const int64_t kvh = nh / gqa;
    const int64_t S   = 1;
    int64_t ctx = gi(p, n_p, "ctx", 0);
    if (ctx < M) ctx = M;
    const int64_t max_blocks = (ctx + bs - 1) / bs;
    const int64_t ng = scale_groups(hd, gi(p, n_p, "group", 128));
    const uint32_t Q = act_dt(p, n_p);

    const RadOpdDesc list[] = {
        opd(Q,  S * M, nh, hd),                                 /* q */
        opd((uint32_t)RAD_I8, max_blocks, kvh, bs, 2 * hd + 4), /* kv_cache */
        opd_idx(S, max_blocks, -1, 0, max_blocks),              /* block_table */
        opd_idx(S, 0, ctx),                                     /* seqused */
        opd_none(),                                             /* k_descale */
        opd_none(),                                             /* v_descale */
        opd_none(),                                             /* cu_seqlens */
        opd(Q,  S * M, nh, hd),                                 /* out */
        opd(Q,  S * M, nh, hd),                                 /* gate */
        opd((uint32_t)RAD_I8, S * M, nh, hd),                   /* q8 */
        opd((uint32_t)RAD_F32, S * M, nh, ng)                   /* q8_scale */
    };
    R3D_PICK(list);
}
/* The same over a bf16 cache (the gqa 8 page-4 bf16kv ghq entry; #860 adds the same for gqa 12;
 * the gqa 6 and 4 page-4 bf16kv ghq entries take it too): a token's row is 2 * head_dim elements
 * in the activation dtype, as r3d_shape_attn_paged_tree's. */
int r3d_shape_attn_paged_ghq_bf16(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M   = gi(p, n_p, "q_len", 0);
    const int64_t hd  = gi(p, n_p, "head_dim", 0);
    const int64_t bs  = gi(p, n_p, "block_size", 16);
    const int64_t gqa = gi(p, n_p, "gqa", 1);
    const int64_t nh  = gi(p, n_p, "n_head", gqa);
    if (M <= 0 || hd <= 0 || bs <= 0 || gqa <= 0 || nh <= 0 || nh % gqa) return RAD_E_UNSUPPORTED;
    const int64_t kvh = nh / gqa;
    const int64_t S   = 1;
    int64_t ctx = gi(p, n_p, "ctx", 0);
    if (ctx < M) ctx = M;
    const int64_t max_blocks = (ctx + bs - 1) / bs;
    const int64_t ng = scale_groups(hd, gi(p, n_p, "group", 128));
    const uint32_t Q = act_dt(p, n_p);

    const RadOpdDesc list[] = {
        opd(Q,  S * M, nh, hd),                                 /* q */
        opd(Q,  max_blocks, kvh, bs, 2 * hd),                   /* kv_cache */
        opd_idx(S, max_blocks, -1, 0, max_blocks),              /* block_table */
        opd_idx(S, 0, ctx),                                     /* seqused */
        opd_none(),                                             /* k_descale */
        opd_none(),                                             /* v_descale */
        opd_none(),                                             /* cu_seqlens */
        opd(Q,  S * M, nh, hd),                                 /* out */
        opd(Q,  S * M, nh, hd),                                 /* gate */
        opd((uint32_t)RAD_I8, S * M, nh, hd),                   /* q8 */
        opd((uint32_t)RAD_F32, S * M, nh, ng)                   /* q8_scale */
    };
    R3D_PICK(list);
}
/* attn_paged_gate_quant -- attn_paged's operands, then gate_quant_fp8's gate, codes and scales,
 * flat as gate_quant_fp8 describes them: one row per (token, head) pair, `head_dim` columns. The
 * shared kernelcommon description (rad_gpu_shapes.h's shape_attn_paged_gate_quant) over libr3d's
 * attn_paged operands 0..7 and this plugin's group symbol; the codes are E4M3, the gate_quant
 * domain (the int8-coded form is gate_had_quant's, described by the ghq hooks above). */
int r3d_shape_attn_paged_gate_quant(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    if (operand < 8) return r3d_shape_attn_paged(p, n_p, operand, out);
    const int64_t q_len = gi(p, n_p, "q_len", 0);
    const int64_t hd    = gi(p, n_p, "head_dim", 0);
    const int64_t nh    = gi(p, n_p, "n_head", 0);
    const int64_t g     = gi(p, n_p, "group", R3D_FP8_BLOCK);
    if (q_len <= 0 || hd <= 0 || nh <= 0 || g != R3D_FP8_BLOCK) return RAD_E_UNSUPPORTED;
    const uint32_t Q = act_dt(p, n_p);
    const int64_t  M = q_len * nh;
    const RadOpdDesc list[] = {
        opd_none(), opd_none(), opd_none(), opd_none(), opd_none(), opd_none(), opd_none(),
        opd_none(),
        opd(Q, M, hd),                                          /* gate */
        opd((uint32_t)RAD_F8E4M3, M, hd),                       /* q8 */
        opd((uint32_t)RAD_F32, M, scale_groups(hd, g))          /* q8_scale */
    };
    R3D_PICK(list);
}
/* The absorbed MLA projection (r3d_mla_project.hip): a[M, heads, head_dim|latent] against the
 * shared [heads, 2*head_dim, latent] weight, absorb or expand. */
int r3d_shape_mla_project(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), h = gi(p, n_p, "heads", 0), d = gi(p, n_p, "head_dim", 0),
                  l = gi(p, n_p, "latent_dim", 0);
    const char* mode = gs(p, n_p, "mode");
    const bool absorb = mode && !std::strcmp(mode, "absorb"),
               expand = mode && !std::strcmp(mode, "expand");
    if (!absorb && !expand) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = { opd((uint32_t)RAD_BF16, M, h, absorb ? d : l),
                                opd((uint32_t)RAD_BF16, h * 2 * d, l),
                                opd((uint32_t)RAD_BF16, M, h, absorb ? l : d) };
    R3D_PICK(list);
}

/* The paged latent attention (r3d_mla_attn_paged.hip): the cache row is the latent then the
 * rotated key part; `block_table` draws its page indices, `seqused` the context so far, and
 * `cu_seqlens` the [0, M+1] cumulative form. */
int r3d_shape_mla_attn_paged(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), h = gi(p, n_p, "heads", 0), L = gi(p, n_p, "latent_dim", 0),
                  R = gi(p, n_p, "rope_dim", 0), bs = gi(p, n_p, "block_size", 0);
    if (M <= 0 || h <= 0 || L <= 0 || R <= 0 || bs <= 0) return RAD_E_UNSUPPORTED;
    int64_t ctx = gi(p, n_p, "ctx", 0);
    if (ctx < M) ctx = M;
    const int64_t blocks = (ctx + bs - 1) / bs;
    const RadOpdDesc list[] = { opd((uint32_t)RAD_BF16, M, h, L),
                                opd((uint32_t)RAD_BF16, M, h, R),
                                opd((uint32_t)RAD_BF16, blocks, 1, bs, L + R),
                                opd_idx(1, blocks, -1, 0, blocks),
                                opd_idx(1, 0, ctx),
                                opd_idx(2, M + 1, -1, (uint32_t)RAD_OPD_F_IDX_CU),
                                opd_none(),
                                opd((uint32_t)RAD_BF16, M, h, L) };
    R3D_PICK(list);
}


/* Exact per-row top-R. `pairs` packs an int32 id's bits in the first slot beside its value, in an
 * f32 plane. */
int r3d_shape_row_topk(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), N = gi(p, n_p, "N", 0), R = gi(p, n_p, "R", 0);
    if (M <= 0 || N <= 0 || R <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    const RadOpdDesc list[] = {
        opd(D, M, N), opd((uint32_t)RAD_I32, M, R), opd((uint32_t)RAD_F32, M, R),
        opd((uint32_t)RAD_F32, M, R, 2), opd_none()
    };                                                          /* x, idx, val, pairs, ids */
    R3D_PICK(list);
}
/* Group-limited sigmoid routing: the group form of router_sigmoid_topk. The geometry's bounds are
 * the shim's: `n_expert` 1..512, `n_group` 1..32 dividing the experts by at least two,
 * `topk_group` a group count, `top_k` inside the kept groups' experts. f32 operands, as the row's
 * constraints; `ids` is drawn over `n_expert`. (libr4d's r4d_shape_router_sigmoid_group_topk.) */
int r3d_shape_router_sigmoid_group_topk(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), ne = gi(p, n_p, "n_expert", 0), k = gi(p, n_p, "top_k", 0);
    const int64_t ng = gi(p, n_p, "n_group", 0), kg = gi(p, n_p, "topk_group", 0);
    if (ne <= 0 || ne > 512 || k <= 0 || ng <= 0 || ng > 32 || ne % ng || ne / ng < 2 || kg <= 0 ||
        kg > ng || k > kg * (ne / ng))
        return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    const RadOpdDesc list[] = { opd(D, M, ne), opd((uint32_t)RAD_F32, ne),
                                opd_idx(M, ne, -1, 0, k), opd(D, M, k) };
    R3D_PICK(list);
}


int r3d_shape_sample_argmax(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    int64_t M = 0, nv = 0;
    if (sample_vocab(p, n_p, &M, &nv) < 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = {
        opd((uint32_t)RAD_F32, M, nv), opd_params(M, 0, 0), opd((uint32_t)RAD_I32, M)
    };                                                          /* logits, params, token */
    R3D_PICK(list);
}

int r3d_shape_sample_temp(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    int64_t M = 0, nv = 0;
    if (sample_vocab(p, n_p, &M, &nv) < 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = { opd((uint32_t)RAD_F32, M, nv), opd_params(M, 0, 0) };
    R3D_PICK(list);                                             /* logits INOUT, params */
}

/* The gated MLP band, slot for slot from libref's shape hook: n = N/2, the weight's scales per
 * (ceil(N/group), ceil(K/group)) in bf16 (the container's `weight_scale_inv`), the output's codes
 * per (M, n) and its scales per (M, ceil(n/group)). The checks mirror the kernel's: fp8a8 only,
 * group a power of two in [32, 256] no wider than n, and K a whole number of groups, so the hook
 * never describes a shape the kernel refuses. */
int r3d_shape_gemm_nt_q_gated(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M     = gi(p, n_p, "M", 0);
    const int64_t N     = gi(p, n_p, "N", 0);
    const int64_t K     = gi(p, n_p, "K", 0);
    const int64_t group = gi(p, n_p, "group", 0);
    const char* q = gs(p, n_p, "dtype");
    if (!q || std::strcmp(q, "fp8a8") != 0) return RAD_E_UNSUPPORTED;
    const int64_t n = N / 2;
    if (M <= 0 || M > 64 || N <= 1 || (N & 1) || K <= 0 || n <= 0) return RAD_E_UNSUPPORTED;
    if (group != 32 && group != 64 && group != 128 && group != 256) return RAD_E_UNSUPPORTED;
    if (group > n || (K % group)) return RAD_E_UNSUPPORTED;
    const int64_t kb = (K + group - 1) / group, nb = (N + group - 1) / group;
    const int64_t ng = (n + group - 1) / group;
    const RadOpdDesc list[] = {
        opd((uint32_t)RAD_F8E4M3, M, K),            /* a */
        opd((uint32_t)RAD_F32, M, kb),              /* a_scale */
        opd((uint32_t)RAD_F8E4M3, N, K),            /* b: gate rows [0,n), up rows [n,N) */
        opd((uint32_t)RAD_BF16, nb, kb),            /* b_scale: the container's form */
        opd((uint32_t)RAD_F8E4M3, M, n),            /* q */
        opd((uint32_t)RAD_F32, M, ng),              /* scale */
        opd((uint32_t)RAD_BF16, M, n),              /* out_bf16, optional */
    };
    R3D_PICK(list);
}

int r3d_shape_sample_mask(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    int64_t M = 0, nv = 0;
    if (sample_vocab(p, n_p, &M, &nv) < 0) return RAD_E_UNSUPPORTED;
    /* mask_rows is M: one bitmask row a sequence is the widest the plane gets, and an
     * unconstrained row shares it with mask_row -1. A set bit is an allowed token. */
    const RadOpdDesc list[] = { opd((uint32_t)RAD_F32, M, nv), opd_params(M, 0, M),
                                opd((uint32_t)RAD_I32, M, (nv + 31) / 32) };
    R3D_PICK(list);
}

int r3d_shape_sample_logprobs(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    int64_t M = 0, nv = 0;
    if (sample_vocab(p, n_p, &M, &nv) < 0) return RAD_E_UNSUPPORTED;
    const int64_t k = gi(p, n_p, "k", 0);
    if (k <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = { opd((uint32_t)RAD_F32, M, nv), opd_params(M, 0, 0),
                                opd((uint32_t)RAD_F32, M, 2 + 2 * k) };
    R3D_PICK(list);                                   /* logits, params, stats [M, 2+2k] */
}

int r3d_shape_sample_topk(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    int64_t M = 0, nv = 0;
    if (sample_vocab(p, n_p, &M, &nv) < 0) return RAD_E_UNSUPPORTED;
    const int64_t nc = nv < (int64_t)kCand ? nv : (int64_t)kCand;
    const RadOpdDesc list[] = {
        opd((uint32_t)RAD_F32, M, nv), opd_params(M, 0, 0),
        opd((uint32_t)RAD_I32, M, nc), opd((uint32_t)RAD_F32, M, nc),
        opd((uint32_t)RAD_I32, M, 2 * nc)
    };                            /* logits, params, cand_idx, cand_val (logits, not probs), pairs */
    R3D_PICK(list);
}

/* The four narrowing stages (top-p, min-p, typical, XTC), in place over the candidate set. The set
 * is drawn, not sorted: the ABI has no descending fill domain, and top-p is a prefix rule in
 * candidate order, which applies to any order. */
int r3d_shape_narrow(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M  = gi(p, n_p, "M", 0);
    const int64_t nc = gi(p, n_p, "n_cand", 0);
    if (M <= 0 || nc <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = { opd_idx(M, nc, -1, 0, nc), opd((uint32_t)RAD_F32, M, nc),
                                opd_params(M, 0, 0) };
    R3D_PICK(list);                          /* cand_idx INOUT, cand_val INOUT, params */
}

int r3d_shape_sample_pick(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M  = gi(p, n_p, "M", 0);
    const int64_t nc = gi(p, n_p, "n_cand", 0);
    if (M <= 0 || nc <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = { opd_idx(M, nc, -1, 0, nc), opd((uint32_t)RAD_F32, M, nc),
                                opd_params(M, 0, 0), opd((uint32_t)RAD_I32, M) };
    R3D_PICK(list);                          /* cand_idx, cand_val, params (seed and pos), token */
}

/* Penalties and DRY: logits, params with a history window, and the history of token ids. DRY's
 * breaker plane marks about half its positions, so the exemption runs as well as the penalty. */
int r3d_shape_sample_penalties(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    int64_t M = 0, nv = 0;
    if (sample_vocab(p, n_p, &M, &nv) < 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = {
        opd((uint32_t)RAD_F32, M, nv), opd_params(M, kHist, 0),
        opd_idx(M, nv, -1, RAD_OPD_F_IDX_HISTORY, kHist)
    };
    R3D_PICK(list);
}

int r3d_shape_sample_dry(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    int64_t M = 0, nv = 0;
    if (sample_vocab(p, n_p, &M, &nv) < 0) return RAD_E_UNSUPPORTED;
    RadOpdDesc brk = opd_idx(M, 2, -1, 0, kHist);
    brk.dtype = (uint32_t)RAD_U8;
    const RadOpdDesc list[] = {
        opd((uint32_t)RAD_F32, M, nv), opd_params(M, kHist, 0),
        opd_idx(M, nv, -1, RAD_OPD_F_IDX_HISTORY, kHist), brk
    };
    R3D_PICK(list);
}

/* The windowed n-gram ban adds a {n, window} pair a row and an optional exemption bitmask. */

/* The four narrowing stages share one description; the op names the predicate. */
int r3d_shape_sample_topp(const RadParam* p, int n_p, int o, RadOpdDesc* out) {
    return r3d_shape_narrow(p, n_p, o, out);
}
int r3d_shape_sample_minp(const RadParam* p, int n_p, int o, RadOpdDesc* out) {
    return r3d_shape_narrow(p, n_p, o, out);
}
int r3d_shape_sample_typical(const RadParam* p, int n_p, int o, RadOpdDesc* out) {
    return r3d_shape_narrow(p, n_p, o, out);
}
int r3d_shape_sample_xtc(const RadParam* p, int n_p, int o, RadOpdDesc* out) {
    return r3d_shape_narrow(p, n_p, o, out);
}

/* ==================================================================== r3d_inkling.hip
 *
 * Inkling 2's drafter-side fusions, ported from libr4d: the same descriptions as libr4d's
 * (kernelcommon/rad_gpu_shapes.h's r4d block, transcribed here because libhalo also includes that
 * header and its gate must not move). M and the others read as the band's bound, as everywhere.
 */

extern "C" {

int r3d_shape_loop_ctl(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), rank = gi(p, n_p, "rank", 0);
    if (M <= 0 || n <= 0 || rank <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t dt = act_dt(p, n_p);
    const RadOpdDesc l[] = {
        opd(dt, M, n),          /* x */
        opd(dt, M, n),          /* msg */
        opd(dt, rank, 2 * n),   /* w_down */
        opd(dt, n, rank),       /* w_gain */
        opd(dt, n, rank),       /* w_forget */
        opd(dt, M, n),          /* y */
    };
    R3D_PICK(l);
}

int r3d_shape_loop_ctl_blend(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    if (M <= 0 || n <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t dt = act_dt(p, n_p);
    const RadOpdDesc l[] = {
        opd(dt, M, n),          /* x */
        opd(dt, M, n),          /* msg */
        opd(dt, M, n),          /* gp */
        opd(dt, M, n),          /* fp */
        opd(dt, M, n),          /* y */
    };
    R3D_PICK(l);
}

int r3d_shape_plane_copy(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    if (M <= 0 || n <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t dt = act_dt(p, n_p);
    const RadOpdDesc l[] = {
        opd(dt, M, n),          /* src */
        opd(dt, M, n),          /* ref */
        opd(dt, M, n),          /* dst */
    };
    R3D_PICK(l);
}

int r3d_shape_kv_clip_norm_store(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M   = gi(p, n_p, "M", 0);
    const int64_t HD  = gi(p, n_p, "head_dim", 0);
    const int64_t KVH = gi(p, n_p, "n_head_kv", 0);
    const int64_t BS  = gi(p, n_p, "block_size", 0);
    if (M <= 0 || HD <= 0 || KVH <= 0 || BS <= 0) return RAD_E_UNSUPPORTED;
    bool is_i8 = false;
    for (int i = 0; i < n_p; ++i)
        if (std::strcmp(p[i].key, "kv_dtype") == 0 && p[i].kind == RAD_P_STR && p[i].sval)
            is_i8 = std::strcmp(p[i].sval, "i8") == 0;
    const int64_t kv_cols = is_i8 ? (2 * HD + 4) : (2 * HD);
    const uint32_t kv_dt  = is_i8 ? (uint32_t)RAD_I8 : (uint32_t)RAD_BF16;
    const RadOpdDesc l[] = {
        opd((uint32_t)RAD_BF16, M, KVH * HD),   /* k */
        opd((uint32_t)RAD_BF16, M, KVH * HD),   /* v */
        opd((uint32_t)RAD_I32, M),              /* slot_mapping */
        opd(kv_dt, 4, KVH, BS, kv_cols),        /* kv_cache */
    };
    R3D_PICK(l);
}

int r3d_shape_qr_l2_clip(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M  = gi(p, n_p, "M", 0);
    const int64_t nq = gi(p, n_p, "nq", 0);
    const int64_t nr = gi(p, n_p, "nr", 0);
    if (M <= 0 || nq <= 0 || nr <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t dt = act_dt(p, n_p);
    const RadOpdDesc l[] = {
        opd(dt, M, nq),             /* xq */
        opd(dt, nq),                /* wq */
        opd(dt, M, nr),             /* xr */
        opd(dt, nr),                /* wr */
        opd(dt, M, nq),             /* yq */
        opd(dt, M, nr),             /* yr */
        opd((uint32_t)RAD_I32, M),  /* positions */
    };
    R3D_PICK(l);
}

}  /* extern "C" */

/* ==================================================================== r3d_mla.hip
 *
 * mla_attn's operand description, as libr4d's (kernelcommon/rad_gpu_shapes.h's r4d block,
 * transcribed here because libhalo includes that header too and its gate must not move): the
 * cache is the query's dtype unless `kv_dtype` names another. The i4r/i6r rotated-cache branches
 * are libr4d's too; no r3d row declares them, and a geometry that does is declined.
 */

extern "C" {

int r3d_shape_mla_attn(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), D = gi(p, n_p, "latent_dim", 0),
                  H = gi(p, n_p, "heads", 0);
    const int64_t B = gi(p, n_p, "blocks", 0), bs = gi(p, n_p, "block_size", 0);
    const int64_t pages = std::max((int64_t)2, B * M);
    const uint32_t dt = act_dt(p, n_p);
    const char* kvs = gs(p, n_p, "kv_dtype");
    uint32_t kv = dt;
    if (kvs) {
        const uint32_t k = rad_dtype_parse(kvs);
        kv = k == (uint32_t)RAD_DT_INVALID ? (uint32_t)RAD_BF16 : k;
    }
    if (kv == (uint32_t)RAD_I4R) return RAD_E_UNSUPPORTED;
    int64_t row = D + (kv == (uint32_t)RAD_I8 ? 4 : 0);
    if (kv == (uint32_t)RAD_I6R) {
        if ((D & 1) || !rad_kv_i4r_hd_ok(D / 2)) return RAD_E_UNSUPPORTED;
        row = rad_kvr_row_bytes(D / 2, 6);
    }
    /* libr3d's opd_idx is (d0, idx_max, konst, flags, d1): the page table [M, B] draws in
     * [0, pages), the length [M] fills with the whole capacity, as libref describes them. */
    const RadOpdDesc l[] = { opd(dt, M, H, D), opd(kv, pages, 1, bs, row),
                             opd_idx(M, pages, -1, 0, B), opd_idx(M, 0, B * bs, 0, 0),
                             opd(dt, M, H, D) };
    R3D_PICK(l);
}

/* The decompressed chain's expand, gate and pack ops (libr4d's r4d_shapes.cpp, transcribed to
 * libr3d's opd_idx order (d0, idx_max, konst, flags, d1)). */
extern "C" int r3d_shape_mla_expand_paged(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), h = gi(p, n_p, "heads", 0), L = gi(p, n_p, "latent_dim", 0),
                  R = gi(p, n_p, "rope_dim", 0), bs = gi(p, n_p, "block_size", 0),
                  off = gi(p, n_p, "offset", 0), ns = gi(p, n_p, "n_seq", 1);
    if (M <= 0 || h <= 0 || L <= 0 || R <= 0 || bs <= 0 || off < 0 || ns <= 0)
        return RAD_E_UNSUPPORTED;
    const int64_t blocks = (off + M + bs - 1) / bs;
    const int64_t pages = ns * ((M + bs - 1) / bs);
    const RadOpdDesc l[] = { opd((uint32_t)RAD_BF16, blocks, 1, bs, L + R),
                             opd_idx(ns, blocks, -1, 0, blocks),
                             opd_idx(ns, 0, off + M, 0, 0),
                             opd((uint32_t)RAD_BF16, h * 256, L),
                             opd((uint32_t)RAD_BF16, pages, h, bs, 512),
                             opd_idx(2, 0, off + M, 0, 0),
                             opd_idx(ns, 0, M, 0, 0) };
    R3D_PICK(l);
}
extern "C" int r3d_shape_mla_gate_slice(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), h = gi(p, n_p, "heads", 0), d = gi(p, n_p, "in_dim", 0);
    if (M <= 0 || h <= 0 || d <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[] = { opd((uint32_t)RAD_BF16, M, h, d), opd_none(),
                             opd((uint32_t)RAD_BF16, M, h, 128) };
    R3D_PICK(l);
}
extern "C" int r3d_shape_mla_q_pack(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), h = gi(p, n_p, "heads", 0);
    if (M <= 0 || h <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[] = { opd((uint32_t)RAD_BF16, M, h * 128),
                             opd((uint32_t)RAD_BF16, M, h * 64),
                             opd((uint32_t)RAD_BF16, M, h * 256) };
    R3D_PICK(l);
}
extern "C" int r3d_shape_mla_expand_rows(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), h = gi(p, n_p, "heads", 0), L = gi(p, n_p, "latent_dim", 0),
                  R = gi(p, n_p, "rope_dim", 0), bs = gi(p, n_p, "block_size", 16),
                  ns = gi(p, n_p, "n_seq", 1);
    if (M <= 0 || h <= 0 || L <= 0 || R <= 0 || bs <= 0 || ns <= 0) return RAD_E_UNSUPPORTED;
    const int64_t pages = ns * ((M + bs - 1) / bs);
    const RadOpdDesc l[] = { opd((uint32_t)RAD_BF16, M, L + R),
                             opd((uint32_t)RAD_BF16, h * 256, L),
                             opd_idx(ns + 1, M, -1, RAD_OPD_F_IDX_CU, 0),
                             opd((uint32_t)RAD_BF16, pages, h, bs, 512),
                             opd_idx(ns, pages, -1, 0, pages) };
    R3D_PICK(l);
}

/* The Lightning Indexer and sparse MLA hooks (libr4d's rad_gpu_shapes.h R4D block, transcribed
 * to libr3d's opd_idx order (d0, idx_max, konst, flags, d1)). */
extern "C" int r3d_shape_dsa_score(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), H = gi(p, n_p, "heads", 0);
    const int64_t B = gi(p, n_p, "blocks", 0), S = gi(p, n_p, "seqs", 0), pages = S * B;
    if (M < 1 || n < 1 || H < 1 || B < 1 || S < 1) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[] = { opd((uint32_t)RAD_F8E4M3, M, H, n),
                             opd((uint32_t)RAD_F32, M, H),
                             opd((uint32_t)RAD_F32, M, H),
                             opd((uint32_t)RAD_F8E4M3, pages, n),
                             opd((uint32_t)RAD_F32, pages),
                             opd_idx(S, pages, -1, 0, B),
                             opd_idx(S + 1, M, -1, RAD_OPD_F_IDX_CU, 0),
                             opd_idx(S, 0, B, 0, 0),
                             opd((uint32_t)RAD_F32, M, B),
                             opd_none() };
    R3D_PICK(l);
}
extern "C" int r3d_shape_dsa_index_store(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), bs = gi(p, n_p, "block_size", 0);
    if (M < 1 || n < 4 || (n % 4) != 0 || bs < 1) return RAD_E_UNSUPPORTED;
    const int64_t pages = (M + bs - 1) / bs + 2;
    const RadOpdDesc l[] = {
        opd((uint32_t)RAD_F8E4M3, M, n),
        opd((uint32_t)RAD_F32, M),
        opd_idx(M, pages * bs, -1, RAD_OPD_F_IDX_UNIQUE, 0),
        opd((uint32_t)RAD_U8, pages, 1, bs, n + 4),
        /* the fused BF16 mode's norm_w, norm_b, gate_in and gate_out */
        opd_none(), opd_none(), opd_none(), opd_none(),
    };
    R3D_PICK(l);
}
extern "C" int r3d_shape_dsa_token_score(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), H = gi(p, n_p, "heads", 0);
    const int64_t win = gi(p, n_p, "window", 0), bs = gi(p, n_p, "block_size", 0),
                  S = gi(p, n_p, "seqs", 0);
    if (M < 1 || n < 4 || (n % 4) != 0 || H < 1 || H > 64 || win < 0 || bs < 1 || S < 1)
        return RAD_E_UNSUPPORTED;
    const int64_t ctx = std::max<int64_t>(M, win + bs + 16);
    const int64_t blocks = (ctx + bs - 1) / bs, cols = blocks * bs,
                  pages = std::max<int64_t>(1, S * blocks);
    const RadOpdDesc l[] = {
        opd((uint32_t)RAD_F8E4M3, M, H, n),
        in_unit(opd((uint32_t)RAD_F32, M, H)),
        opd((uint32_t)RAD_F32, M, H),
        opd((uint32_t)RAD_U8, pages, 1, bs, n + 4),
        opd_idx(S, pages, -1, 0, blocks),
        opd_idx(M, cols, -1, 0, 0),
        opd_idx(S + 1, M, -1, RAD_OPD_F_IDX_CU, 0),
        opd((uint32_t)RAD_F32, M, cols),
        opd_none(),
    };
    R3D_PICK(l);
}
extern "C" int r3d_shape_dsa_token_select(const RadParam* p, int n_p, int operand,
                                          RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), topk = gi(p, n_p, "topk", 0);
    const int64_t win = gi(p, n_p, "window", 0), bs = gi(p, n_p, "block_size", 0),
                  S = gi(p, n_p, "seqs", 0);
    if (M < 1 || topk < 1 || win < 0 || bs < 1 || S < 1) return RAD_E_UNSUPPORTED;
    const int64_t ctx = std::max<int64_t>(M, topk + win + bs);
    const int64_t blocks = (ctx + bs - 1) / bs, cols = blocks * bs,
                  pages = std::max<int64_t>(1, S * blocks);
    const RadOpdDesc l[] = {
        opd((uint32_t)RAD_F32, M, cols),
        opd_idx(S, pages, -1, 0, blocks),
        opd_idx(M, cols, -1, 0, 0),
        opd_idx(S + 1, M, -1, RAD_OPD_F_IDX_CU, 0),
        opd((uint32_t)RAD_I32, M, topk + win),
        opd((uint32_t)RAD_I32, M),
    };
    R3D_PICK(l);
}
extern "C" int r3d_shape_mla_attn_sparse(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t DT = act_dt(p, n_p);
    const char* kv_s  = gs(p, n_p, "kv_dtype");
    uint32_t KV = DT;
    if (kv_s && *kv_s) {
        const uint32_t k = rad_dtype_parse(kv_s);
        if (k != (uint32_t)RAD_DT_INVALID) KV = k;
    }
    const int64_t M = gi(p, n_p, "M", 0), h = gi(p, n_p, "heads", 0), L = gi(p, n_p, "latent_dim", 0),
                  R = gi(p, n_p, "rope_dim", 0), bs = gi(p, n_p, "block_size", 0);
    if (KV == (uint32_t)RAD_DT_INVALID || M < 1 || h < 1 || L < 1 || R < 0 || bs < 1 ||
        (KV == (uint32_t)RAD_I8 && (L + R) % 2 != 0))
        return RAD_E_UNSUPPORTED;
    const int64_t max_sel = std::max<int64_t>(16, bs * 2);
    const int64_t pages = std::max<int64_t>(2, (max_sel + bs - 1) / bs + 1);
    const RadOpdDesc l[] = {
        opd(DT, M, h, L),
        R > 0 ? opd(DT, M, h, R) : opd_none(),
        opd(KV, pages, 1, bs, L + R + (KV == (uint32_t)RAD_I8 ? 4 : 0)),
        opd_idx(M, pages * bs, -1, 0, max_sel),
        opd_idx(M, 0, max_sel, 0, 0),
        opd((uint32_t)RAD_F32, h),
        opd(DT, M, h, L),
    };
    R3D_PICK(l);
}

/* The DSpark walk (libr4d's r4d_ds41_walk_shapes.inc, transcribed to libr3d's opd_idx order).
 * Random keys are legal input: a key decodes to some id, and an id outside [0, n_vocab)
 * contributes zeros. */
extern "C" int r3d_shape_dspark_walk_step(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), steps = gi(p, n_p, "steps", 0), R = gi(p, n_p, "rank", 0);
    const int64_t V = gi(p, n_p, "n_vocab", 0), N = gi(p, n_p, "N", 0), voff = gi(p, n_p, "vocab_off", 0);
    const int64_t world = gi(p, n_p, "world", 0), astr = gi(p, n_p, "anchor_stride", 1);
    const int64_t succ_sharded = gi(p, n_p, "succ_sharded", 0);
    if (M <= 0 || steps <= 0 || R <= 0 || V <= 0 || N <= 0 || voff < 0 || voff + N > V || world <= 0 || astr < 1)
        return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[] = {
        opd((uint32_t)RAD_F32, M * steps, N),           /* logits, this rank's shard */
        opd_idx((M - 1) * astr + 1, V, -1, 0, 0),       /* anchor */
        opd((uint32_t)RAD_F32, M, 4 * world),           /* prev, gathered key slots */
        opd((uint32_t)RAD_BF16, V, R),                  /* pred */
        opd((uint32_t)RAD_BF16, succ_sharded ? N : V, R), /* succ */
        opd((uint32_t)RAD_F32, M, 4),                   /* keys, one slot a sequence */
        opd_idx(M, V, -1, 0, steps),                    /* tokens */
        opd((uint32_t)RAD_F32, 4),                      /* mm_r, optional multimax boundaries */
        opd((uint32_t)RAD_F32, 4),                      /* mm_t, optional multimax coefficients */
    };
    R3D_PICK(l);
}

/* ---- DeepSeek-V4.1's elem ops (libr4d's r4d_ds41_elem_shapes.inc, transcribed to libr3d's
 * opd_idx order: (d0, idx_max, konst, flags, d1)). Each is libref's ref_<op>_shape operand for
 * operand, extents, dtypes and index ranges, with the same declines. ---- */

extern "C" int r3d_shape_token_map(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), nv = gi(p, n_p, "n_vocab", 0);
    if (M <= 0 || nv < 1) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[] = {
        opd_idx(M, nv, -1, 0, 0),          /* ids */
        opd_idx(nv, nv, -1, 0, 0),         /* table */
        opd((uint32_t)RAD_I32, M),         /* mapped */
    };
    R3D_PICK(l);
}

extern "C" int r3d_shape_rope_rows(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), nh = gi(p, n_p, "n_head", 0), hd = gi(p, n_p, "head_dim", 0);
    const int64_t rot = gi(p, n_p, "rot", 0), off = gi(p, n_p, "off", -1);
    if (M <= 0 || nh < 1 || rot < 2 || (rot & 1) || off < 0 || off + rot > hd)
        return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    const RadOpdDesc l[] = {
        opd(D, M, nh * hd),                /* x, rotated in place */
        opd((uint32_t)RAD_F32, M, rot),    /* cos_sin: a rope_table plane of M rows */
        opd_idx(M, M, -1, 0, 0),           /* positions */
    };
    R3D_PICK(l);
}

extern "C" int r3d_shape_softmax_pool(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), ratio = gi(p, n_p, "ratio", 0);
    if (M <= 0 || n < 1 || ratio < 1 || ratio > 64) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[] = {
        opd((uint32_t)RAD_F32, M * ratio, 2 * n),  /* stage: values then scores */
        opd(act_dt(p, n_p), M, n),                 /* out */
        opd_idx(M, M, -1, 0, 0),                   /* page, optional: negative skips the entry */
    };
    R3D_PICK(l);
}

extern "C" int r3d_shape_entry_store(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), bs = gi(p, n_p, "block_size", 0);
    if (M <= 0 || n < 1 || bs < 1 || n % bs) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    /* format: an E4M3 entry is its rad_kv_fp8.h bytes */
    const int f = rad_kvf_parse(gs(p, n_p, "format"));
    const int64_t ne = f > 0 ? rad_kvf_bytes(f, n) : n;
    if (f < 0 || ne < 1 || ne % bs) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[] = {
        opd(D, M, n),                                            /* x */
        opd_idx(M, M, -1, RAD_OPD_F_IDX_UNIQUE, 0),              /* page: distinct blocks */
        opd(f > 0 ? (uint32_t)RAD_F8E4M3 : D, M, 1, bs, ne / bs), /* cache */
    };
    R3D_PICK(l);
}

/* The planes as a host tool draws them: i8 codes (no table), a scale per `group` of a row. */
extern "C" int r3d_shape_embed_lookup_planes(const RadParam* p, int n_p, int operand,
                                             RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0);
    const int64_t ne = gi(p, n_p, "n_embd", 0), nv = gi(p, n_p, "n_vocab", 0);
    const int64_t G = gi(p, n_p, "group", 0), vo = gi(p, n_p, "vocab_offset", 0);
    if (M <= 0 || ne <= 0 || nv <= 0 || G <= 0 || ne % G || vo < 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    const RadOpdDesc l[] = {
        opd_idx(M, vo + nv, -1, 0, 0),  /* tokens */
        opd((uint32_t)RAD_I8, nv, ne),  /* codes */
        opd(D, nv, ne / G),             /* scale */
        opd_none(),                     /* table: optional */
        opd(D, M, ne),                  /* x */
    };
    R3D_PICK(l);
}

/* ---- ds41_vit_rope2d / ds41_pack3x3 (the tower's own geometry) ---- */

extern "C" int r3d_shape_ds41_vit_rope2d(const RadParam* p, int n_p, int operand,
                                         RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), hd = gi(p, n_p, "head_dim", 0), nh = gi(p, n_p, "n_head", 0);
    if (M <= 0 || hd <= 0 || (hd % 4) || nh < 1) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    const RadOpdDesc l[] = {
        opd(D, M, 3 * nh * hd),        /* qkv, rotated in place */
        opd_idx(2, 80, -1, 0, M),      /* coord: row and column of each patch */
    };
    R3D_PICK(l);
}

extern "C" int r3d_shape_ds41_pack3x3(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), m = gi(p, n_p, "merge", 3);
    if (M <= 0 || n <= 0 || m < 2 || m > 8) return RAD_E_UNSUPPORTED;
    /* No M % merge^2 test. The band is resolved at its upper bound, and issue re-runs this
     * function at the real M: a grid of h*w patches is not a multiple of merge^2, and the
     * kernel pads. The output row count comes from the coordinates, which a shape probe does
     * not have, so the description only has to admit the input. */
    const uint32_t D = act_dt(p, n_p);
    const RadOpdDesc l[] = {
        opd(D, M, n),                    /* h: M patches of n */
        opd_idx(4, 80, -1, 0, M),        /* coord: origin, grid height, grid width */
        opd(D, M, m * m * n),            /* packed: at most one row a patch */
    };
    R3D_PICK(l);
}

extern "C" int r3d_shape_ds41_span_rows(const RadParam* p, int n_p, int operand,
                                        RadOpdDesc* out) {
    const int64_t n = gi(p, n_p, "n", 0);
    if (n < 1 || n > 16384) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    const RadOpdDesc l[] = { opd(D, n), opd(D, n), opd(D, n), opd(D, 4, n) };
    R3D_PICK(l);
}

/* ---- The mHC family (libr4d's r4d_ds41_elem_shapes.inc, worker H's ledger). ---- */

extern "C" int r3d_shape_mhc_mix(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), hc = gi(p, n_p, "hc", 0);
    if (M <= 0 || n <= 0 || hc < 2 || hc > 8) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    const RadOpdDesc l[] = {
        opd(D, M, hc * n),                              /* h */
        opd((uint32_t)RAD_F32, hc * (hc + 2), hc * n),  /* fn */
        opd((uint32_t)RAD_F32, 3),                      /* scale */
        opd((uint32_t)RAD_F32, hc * (hc + 2)),          /* base */
        opd((uint32_t)RAD_F32, M, hc),                  /* pre */
        opd((uint32_t)RAD_F32, M, hc),                  /* post */
        opd((uint32_t)RAD_F32, M, hc * hc),             /* comb */
    };
    R3D_PICK(l);
}

extern "C" int r3d_shape_mhc_collapse(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), hc = gi(p, n_p, "hc", 0);
    if (M <= 0 || n <= 0 || hc < 2 || hc > 8) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    const RadOpdDesc l[] = { opd(D, M, hc * n), opd((uint32_t)RAD_F32, M, hc), opd(D, M, n) };
    R3D_PICK(l);
}

extern "C" int r3d_shape_mhc_collapse_rmsnorm(const RadParam* p, int n_p, int operand,
                                              RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), hc = gi(p, n_p, "hc", 0);
    if (M <= 0 || n <= 0 || hc < 2 || hc > 8) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    const RadOpdDesc l[] = {
        opd(D, M, hc * n),                 /* h */
        opd((uint32_t)RAD_F32, M, hc),     /* pre */
        opd(D, M, n),                      /* x */
        opd((uint32_t)RAD_F32, n),         /* w */
        opd(D, M, n),                      /* y */
    };
    R3D_PICK(l);
}

extern "C" int r3d_shape_mhc_post_collapse_rmsnorm(const RadParam* p, int n_p, int operand,
                                                   RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), hc = gi(p, n_p, "hc", 0);
    if (M <= 0 || n <= 0 || hc < 2 || hc > 8) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    const RadOpdDesc l[] = {
        opd(D, M, n),                      /* x */
        opd(D, M, hc * n),                 /* h */
        opd((uint32_t)RAD_F32, M, hc),     /* post */
        opd((uint32_t)RAD_F32, M, hc * hc), /* comb */
        opd(D, M, hc * n),                 /* out */
        opd((uint32_t)RAD_F32, M, hc),     /* pre */
        opd(D, M, n),                      /* xc */
        opd((uint32_t)RAD_F32, n),         /* w */
        opd(D, M, n),                      /* y */
    };
    R3D_PICK(l);
}

/* ---- DeepSeek-V4.1's sparse indexer (libr4d's r4d_ds41_sparse_shapes.inc, worker H's ledger;
 * transcribed to libr3d's opd_idx order). Each is libref's description operand for operand: one
 * sequence, window blocks of 4 slots covering every position a row may hold, one compressed or
 * index entry a block. ---- */

/* index_candidates' keep words a row: a bit a block of `block` positions over `width`. */
static int64_t keep_words(int64_t width, int64_t block) {
    return block < 1 || width < 1 ? 0 : ((width + block - 1) / block + 31) / 32;
}

extern "C" int r3d_shape_attn_sparse_sink(const RadParam* p, int n_p, int operand,
                                          RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), H = gi(p, n_p, "heads", 0), Dm = gi(p, n_p, "dim", 0);
    const int64_t win = gi(p, n_p, "window", 0), ratio = gi(p, n_p, "ratio", 0);
    const int64_t topk = gi(p, n_p, "topk", 0);
    if (M <= 0 || H < 1 || Dm < 2 || win < 1 || ratio < 0 ||
        (ratio > 0 && (topk < 1 || Dm % ratio)))
        return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    const int64_t bs = 4, nb = (M + bs - 1) / bs + 1, ncb = M + 1;
    const bool comp = ratio > 0;
    const int lf = rad_kvf_parse(gs(p, n_p, "latent_format"));
    const int64_t cslots = lf > 0 ? rad_kvf_bytes(lf, Dm) : Dm;
    if (lf < 0 || cslots < 1 || (comp && cslots % ratio)) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[] = {
        opd(D, M, H * Dm),                                  /* q */
        opd(D, nb, 1, bs, Dm),                              /* window cache */
        opd_idx(1, nb, -1, 0, nb),                          /* window block table */
        opd_idx(1, M + 1),                                  /* window tokens held from the table's start */
        comp ? opd(lf > 0 ? (uint32_t)RAD_F8E4M3 : D, ncb, 1, ratio, cslots / ratio)
             : opd_none(),                                  /* compressed cache: an entry a block */
        comp ? opd_idx(1, ncb, -1, 0, ncb) : opd_none(),    /* compressed block table */
        comp ? opd_idx(M, ncb, -1, 0, topk) : opd_none(),   /* selected compressed positions */
        opd_idx(M, M),                                      /* positions */
        opd_idx(2, M, -1, (uint32_t)RAD_OPD_F_IDX_CU),      /* cu_seqlens */
        opd((uint32_t)RAD_F32, H),                          /* sinks */
        opd(D, M, H * Dm),                                  /* out */
    };
    R3D_PICK(l);
}

extern "C" int r3d_shape_index_score(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), H = gi(p, n_p, "heads", 0), Dm = gi(p, n_p, "dim", 0);
    const int64_t ratio = gi(p, n_p, "ratio", 0), C = gi(p, n_p, "width", 0);
    if (M <= 0 || H < 1 || Dm < 1 || ratio < 1 || Dm % ratio || C < 1) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    const int64_t ncb = C + 1;
    /* key_format: an E4M3 entry is its rad_kv_fp8.h bytes */
    const int kf = rad_kvf_parse(gs(p, n_p, "key_format"));
    const int64_t kslots = kf > 0 ? rad_kvf_bytes(kf, Dm) : Dm;
    if (kf < 0 || kslots < 1 || kslots % ratio) return RAD_E_UNSUPPORTED;
    /* A run (row_part p) scores rows [p M, p M + M) of a step that holds them. */
    const int64_t part = gi(p, n_p, "row_part", -1), Mq = part > 0 ? (part + 1) * M : M;
    const RadOpdDesc l[] = {
        opd(D, Mq, H * Dm),                                 /* q */
        opd(D, Mq, H),                                      /* head weights */
        opd(kf > 0 ? (uint32_t)RAD_F8E4M3 : D, ncb, 1, ratio, kslots / ratio),  /* index cache: an entry a block */
        opd_idx(1, ncb, -1, 0, ncb),                        /* block table */
        opd_idx(Mq, Mq, -1, 0, 0),                          /* positions */
        opd_idx(2, Mq, -1, (uint32_t)RAD_OPD_F_IDX_CU, 0),  /* cu_seqlens */
        opd((uint32_t)RAD_F32, M, C),                       /* score */
        /* keep, optional: with `block`, index_candidates' bits */
        gi(p, n_p, "block", 0) > 0
            ? opd_idx(M, 0x7fffffff, -1, 0, keep_words(C, gi(p, n_p, "block", 0))) : opd_none(),
    };
    R3D_PICK(l);
}

extern "C" int r3d_shape_index_candidates(const RadParam* p, int n_p, int operand,
                                          RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), C = gi(p, n_p, "width", 0), block = gi(p, n_p, "block", 0);
    if (M <= 0 || C < 1 || block < 1 || gi(p, n_p, "topk_blocks", 0) < 1 || gi(p, n_p, "ratio", 0) < 1)
        return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[] = {
        opd((uint32_t)RAD_F32, M, C),                       /* score */
        opd_idx(M, M, -1, 0, 0),                            /* positions */
        opd((uint32_t)RAD_I32, M, keep_words(C, block)),    /* keep: a bit a block */
    };
    R3D_PICK(l);
}

extern "C" int r3d_shape_index_topk(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), C = gi(p, n_p, "width", 0), k = gi(p, n_p, "topk", 0);
    const int64_t block = gi(p, n_p, "block", 0);
    if (M <= 0 || C < 1 || k < 1 || gi(p, n_p, "ratio", 0) < 1) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[] = {
        opd((uint32_t)RAD_F32, M, C),                       /* score */
        /* keep, optional: with `block`, index_candidates' bits (any word is a valid mask) */
        block > 0 ? opd_idx(M, 0x7fffffff, -1, 0, keep_words(C, block)) : opd_none(),
        opd_idx(M, M, -1, 0, 0),                            /* positions */
        opd((uint32_t)RAD_I32, M, k),                       /* sel */
    };
    R3D_PICK(l);
}

}  /* extern "C" */
/* ==================================================================== DeepSeek-V4.1's elem ops
 *
 * Worker G-tail's ledger (libr4d's r4d_ds41_elem_shapes.inc), r3d_ds41_elem_g.hip's rows. Each is
 * libref's ref_<op>_shape (libref/ref_shapes.cpp) operand for operand, extents, dtypes and index
 * ranges, with the same declines, since rad-kbench fills both kernels from one description. Batch
 * D1: stream_gate_add; D2/D3 add the roundtrip and router descriptions. */

int r3d_shape_vha_postmix(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M     = gi(p, n_p, "M", 0);
    const int64_t heads = gi(p, n_p, "heads", 0);
    const int64_t hd    = gi(p, n_p, "head_dim", 0);
    const int64_t rk    = gi(p, n_p, "rank", 0);
    const uint32_t D    = act_dt(p, n_p);
    if (M <= 0 || heads <= 0 || hd <= 0 || rk <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[] = {
        opd(D, M, heads, hd),
        opd(D, heads, rk),
        opd(D, heads, rk),
        opd(D, M, heads, hd),
    };
    R3D_PICK(l);
}

int r3d_shape_vha_postmix_partial(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M     = gi(p, n_p, "M", 0);
    const int64_t heads = gi(p, n_p, "heads", 0);
    const int64_t hd    = gi(p, n_p, "head_dim", 0);
    const int64_t rk    = gi(p, n_p, "rank", 0);
    const uint32_t D    = act_dt(p, n_p);
    if (M <= 0 || heads <= 0 || hd <= 0 || rk <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[] = {
        opd(D, M, heads, hd),
        opd(D, heads, rk),
        opd((uint32_t)RAD_F32, M, rk, hd),
    };
    R3D_PICK(l);
}

int r3d_shape_vha_postmix_finish(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M     = gi(p, n_p, "M", 0);
    const int64_t heads = gi(p, n_p, "heads", 0);
    const int64_t hd    = gi(p, n_p, "head_dim", 0);
    const int64_t rk    = gi(p, n_p, "rank", 0);
    const uint32_t D    = act_dt(p, n_p);
    if (M <= 0 || heads <= 0 || hd <= 0 || rk <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[] = {
        opd(D, M, heads, hd),
        opd(D, heads, rk),
        opd((uint32_t)RAD_F32, M, rk, hd),
        opd(D, M, heads, hd),
    };
    R3D_PICK(l);
}

int r3d_shape_hca_compress(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M     = gi(p, n_p, "M", 0);
    const int64_t n     = gi(p, n_p, "n", 0);
    const int64_t ratio = gi(p, n_p, "ratio", 0);
    const int64_t bs    = gi(p, n_p, "block_size", ratio);
    const int64_t rot   = gi(p, n_p, "rotary_dim", 0);
    const int64_t roff  = gi(p, n_p, "rotary_offset", 0);
    const uint32_t D    = act_dt(p, n_p);
    if (M <= 0 || n <= 0 || ratio <= 0 || bs != ratio) return RAD_E_UNSUPPORTED;
    if (rot < 0 || (rot & 1) || roff < 0 || roff + rot > n) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[] = {
        opd(D, M * ratio, 2 * n),
        opd((uint32_t)RAD_F32, ratio, n),
        opd((uint32_t)RAD_F32, n),
        opd_none(),
        opd_idx(M, 0, M * ratio),
        opd(D, M, n),
    };
    R3D_PICK(l);
}

int r3d_shape_hca_attn(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M     = gi(p, n_p, "M", 0);
    const int64_t heads = gi(p, n_p, "heads", 0);
    const int64_t D     = gi(p, n_p, "latent_dim", 0);
    const int64_t ratio = gi(p, n_p, "ratio", 0);
    const int64_t win   = gi(p, n_p, "window", 0);
    const int64_t bs    = gi(p, n_p, "block_size", 0);
    const uint32_t DT   = act_dt(p, n_p);
    if (M <= 0 || heads <= 0 || D <= 0 || ratio < 0 || win <= 0 || bs <= 0)
        return RAD_E_UNSUPPORTED;
    const int64_t ctx         = M > ratio + bs ? M : ratio + bs;
    const int64_t comp_blocks = ratio > 0 ? (ctx / ratio > 1 ? ctx / ratio : 1) : 1;
    const int64_t raw_blocks  = (ctx + bs - 1) / bs;
    /* ratio 0 has no compressed entries and passes neither comp operand. */
    const RadOpdDesc l[] = {
        opd(DT, M, heads, D),
        ratio > 0 ? opd(DT, comp_blocks, D) : opd_none(),
        ratio > 0 ? opd_idx(1, comp_blocks, comp_blocks) : opd_none(),
        opd(DT, raw_blocks, 1, bs, D),
        opd_idx(1, raw_blocks, raw_blocks),
        opd_none(),                              /* raw_used: absent, an absolute table */
        opd_idx(M, 0, ctx),
        opd_idx(2, 0, M, -1, RAD_OPD_F_IDX_CU),
        opd((uint32_t)RAD_F32, heads),
        opd(DT, M, heads, D),
    };
    R3D_PICK(l);
}

int r3d_shape_stream_gate_add(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), hc = gi(p, n_p, "hc", 0);
    if (M <= 0 || n < 1 || hc < 1 || hc > 16) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    const RadOpdDesc l[] = {
        opd(D, M, hc * n),                 /* h */
        opd(D, M, hc * n),                 /* k */
        opd(D, M, n),                      /* v */
        opd((uint32_t)RAD_F32, hc * n),    /* w */
        opd(D, M, hc * n),                 /* out */
        opd((uint32_t)RAD_I32, M),         /* mask: 1 shuts the gate on that row */
    };
    R3D_PICK(l);
}

/* quant_roundtrip: one operand, the row it quantises and dequantises in place (r4d verbatim). */
int r3d_shape_quant_roundtrip(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), block = gi(p, n_p, "block", 0);
    if (M <= 0 || n < 1 || block < 1 || n % block) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[] = { opd(act_dt(p, n_p), M, n) };
    R3D_PICK(l);
}

/* rope_rows_roundtrip: x in place, the cos_sin table, the positions (r4d verbatim; the r3d
 * opd_idx spelling of r4d's opd_idx(M, 0, M) is (d0, idx_max, konst, flags, d1)). */
int r3d_shape_rope_rows_roundtrip(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), nh = gi(p, n_p, "n_head", 0), hd = gi(p, n_p, "head_dim", 0);
    const int64_t rot = gi(p, n_p, "rot", 0), off = gi(p, n_p, "off", -1), block = gi(p, n_p, "block", 0);
    if (M <= 0 || nh < 1 || rot < 2 || (rot & 1) || off < 0 || off + rot > hd || block < 1 ||
        (nh * hd) % block)
        return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    const RadOpdDesc l[] = {
        opd(D, M, nh * hd),                /* x, in place */
        opd((uint32_t)RAD_F32, M, rot),    /* cos_sin */
        opd_idx(M, M, -1, 0, 0),           /* positions */
    };
    R3D_PICK(l);
}

/* DeepSeek-V4.1's router rows, batch D3 (r4d verbatim; r4d's opd_idx(M, k, ne) -- rank 2 [M][k],
 * indices in [0, ne) -- is the r3d spelling opd_idx(M, ne, -1, 0, k)). */
int r3d_shape_router_scored_topk(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), ne = gi(p, n_p, "n_expert", 0), k = gi(p, n_p, "top_k", 0);
    if (M < 1 || ne < 1 || ne > 512 || k < 1 || k > ne) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    const RadOpdDesc l[] = { opd(D, M, ne), opd((uint32_t)RAD_F32, ne), opd_idx(M, ne, -1, 0, k),
                             opd(D, M, k) };
    R3D_PICK(l);
}

int r3d_shape_router_scored_topk_vl(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), ne = gi(p, n_p, "n_expert", 0), k = gi(p, n_p, "top_k", 0);
    if (M < 1 || ne < 1 || ne > 512 || k < 1 || k > ne) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    const RadOpdDesc l[] = { opd(D, M, ne), opd((uint32_t)RAD_F32, ne), opd((uint32_t)RAD_F32, ne),
                             opd((uint32_t)RAD_I32, M), opd_idx(M, ne, -1, 0, k), opd(D, M, k) };
    R3D_PICK(l);
}

/* ==================================================================== wave 2 (worker F)
 *
 * The Inkling 2 residuals and the ERNIE-5.5 HCA/VHA rows' hooks, ported from
 * kernelcommon/rad_gpu_shapes.h's r4d instantiations: the same operand lists, read through this
 * file's gi/act_dt helpers (rad_gpu_shapes.h exports pi/dt_act only to its prefixed includes).
 */

int r3d_shape_attn_res_mix3(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M  = gi(p, n_p, "M", 0);
    const int64_t n  = gi(p, n_p, "n", 0);
    const int64_t nS = gi(p, n_p, "n_state", 0);
    if (M <= 0 || n <= 0 || nS < 0) return RAD_E_UNSUPPORTED;
    const uint32_t dt = act_dt(p, n_p);
    const RadOpdDesc l[] = {
        opd(dt, nS > 0 ? nS : 1, M, n), /* states */
        opd(dt, M, n),                   /* cur */
        opd((uint32_t)RAD_F32, n),       /* q0 */
        opd((uint32_t)RAD_F32, n),       /* q1 */
        opd((uint32_t)RAD_F32, n),       /* q2 */
        opd(dt, M, n),                   /* y0 */
        opd(dt, M, n),                   /* y1 */
        opd(dt, M, n),                   /* y2 */
        opd((uint32_t)RAD_F32, n),       /* w0 */
        opd((uint32_t)RAD_F32, n),       /* w1 */
        opd((uint32_t)RAD_F32, n),       /* w2 */
    };
    R3D_PICK(l);
}

int r3d_shape_attn_res_mix4(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M  = gi(p, n_p, "M", 0);
    const int64_t n  = gi(p, n_p, "n", 0);
    const int64_t nS = gi(p, n_p, "n_state", 0);
    if (M <= 0 || n <= 0 || nS < 0) return RAD_E_UNSUPPORTED;
    const uint32_t dt = act_dt(p, n_p);
    const RadOpdDesc l[] = {
        opd(dt, nS > 0 ? nS : 1, M, n), /* states */
        opd(dt, M, n),                   /* cur */
        opd((uint32_t)RAD_F32, n),       /* q0 */
        opd((uint32_t)RAD_F32, n),       /* q1 */
        opd((uint32_t)RAD_F32, n),       /* q2 */
        opd((uint32_t)RAD_F32, n),       /* q3 */
        opd(dt, M, n),                   /* y0 */
        opd(dt, M, n),                   /* y1 */
        opd(dt, M, n),                   /* y2 */
        opd(dt, M, n),                   /* y3 */
    };
    R3D_PICK(l);
}

/* z o gain | q scale out_bf16 (r3d_gdp.hip). */
extern "C" int r3d_shape_gdp_gate_norm_had_quant_i8g(const RadParam* p, int n_p, int operand,
                                                     RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), g = gi(p, n_p, "group", 128);
    if (M < 1 || n < 1 || g < 1 || n % g) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[] = { opd((uint32_t)RAD_BF16, M, n), opd((uint32_t)RAD_BF16, M, n),
                             opd((uint32_t)RAD_F32, n), opd((uint32_t)RAD_I8, M, n),
                             opd((uint32_t)RAD_F32, M, n / g), opd((uint32_t)RAD_BF16, M, n) };
    R3D_PICK(l);
}

/* x | q scale out_bf16 active_rows (r3d_nemochonk_elem_bf16.hip). */
extern "C" int r3d_shape_relu2_clamped_quant_fp8(const RadParam* p, int n_p, int operand,
                                                 RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), g = gi(p, n_p, "group", 32);
    if (M < 1 || n < 1 || g < 1) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[] = { opd((uint32_t)RAD_BF16, M, n), opd((uint32_t)RAD_F8E4M3, M, n),
                             opd((uint32_t)RAD_F32, M, (n + g - 1) / g), opd((uint32_t)RAD_BF16, M, n),
                             opd((uint32_t)RAD_I32, 1) };
    R3D_PICK(l);
}

/* x | q scale out_bf16, and s r w | q scale out_bf16 (r3d_nemochonk_elem_bf16.hip). */
extern "C" int r3d_shape_relu2_clamped_had_quant_i8g(const RadParam* p, int n_p, int operand,
                                                     RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), g = gi(p, n_p, "group", 128);
    if (M < 1 || n < 1 || g < 1 || n % g) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[] = { opd((uint32_t)RAD_BF16, M, n), opd((uint32_t)RAD_I8, M, n),
                             opd((uint32_t)RAD_F32, M, n / g), opd((uint32_t)RAD_BF16, M, n) };
    R3D_PICK(l);
}
extern "C" int r3d_shape_wres_read_had_quant_i8g(const RadParam* p, int n_p, int operand,
                                                 RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), s = gi(p, n_p, "streams", 0),
                  g = gi(p, n_p, "group", 128);
    if (M < 1 || n < 1 || s < 1 || g < 1 || n % g) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[] = { opd((uint32_t)RAD_BF16, M, s * n), opd((uint32_t)RAD_F32, s),
                             opd((uint32_t)RAD_F32, n), opd((uint32_t)RAD_I8, M, n),
                             opd((uint32_t)RAD_F32, M, n / g), opd((uint32_t)RAD_BF16, M, n) };
    R3D_PICK(l);
}
