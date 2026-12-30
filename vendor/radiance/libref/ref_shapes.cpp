#include "rad_unipc_math.h"
#include "rad_wan_dit.h"
#include "rad_wan_vae.h"
/* ref_shapes.cpp -- how big is operand i of this op at this geometry, and what may legally be in
 * it. libref's implementation of `RadKernelInfo::opd_shape` (rad_abi.h), for every op this
 * plugin registers.
 *
 * ============================== Why this lives here ==============================
 *
 * A tool that calls an op cold (a correctness check, a benchmark) must size its buffers, and a
 * schema names operands and roles but not extents. A hand-written table in `tools/` (opshapes.h)
 * could only describe ops its author knew and could not be extended without patching the engine.
 * The component that reads an operand knows its extent; this file answers for the whole
 * conventional vocabulary, so any op in docs/OPS.md is describable even when the kernel under test
 * is not.
 *
 * ============================== One function per row, named after the launch ==============
 *
 * `RadShapeFn` gets only the resolved parameters and an operand index, not the op name. So every
 * entry point `ref_X` has a `ref_X_shape`, which ref_registry.cpp's ROW() macro pastes as
 * `fn ## _shape`; a new op without a description fails to link.
 *
 * ============================== The count is checked ==============================
 *
 * A description must emit exactly as many operands as the schema declares; that catches a
 * description that drifted from its schema (which would otherwise leave the op silently skipped).
 * The hook is called per operand, so each function fills a local array with the whole list and
 * hands out the requested entry, and `Opd::finish` compares the length with
 * `RadOpSchema::n_operands` from this plugin's schema table. A mismatch returns RAD_E_SHAPE, a bug
 * here or in the schema; RAD_E_UNSUPPORTED means the geometry lacks what the op needs, which a
 * caller skips and counts.
 *
 * ============================== What is in an operand ==============================
 *
 * The fill domain matters as much as the extent (see rad_abi.h):
 *
 *   * A gated-delta-net `g` is an intra-chunk cumulative sum of log-decays: non-increasing and
 *     never positive. The scan's e^{g_i - g_j}, j <= i, is <= 1 only because g is monotone; normal
 *     draws overflow the oracle to 2e38.
 *   * `beta` is a sigmoid output in (0, 1). `A` is a chunk's triangular inverse, zero above the
 *     diagonal within a chunk; a dense random A exposes a convention (whether the upper part is
 *     read) that never matters on real data.
 *   * An index operand's range is part of its meaning: a KV slot indexes n_blocks * block_size
 *     positions and a block-table entry n_blocks, neither being any operand's dim 0. Drawing from
 *     the wrong range tests out-of-range handling instead.
 *   * A scatter destination must be unique: two tokens on one slot are a race that ref (OpenMP over
 *     tokens) and a device kernel resolve differently. Read-side indices (gather rows, block-table
 *     entries) may repeat.
 *   * `seqused` is a constant, not a draw: a context shorter than the query makes causal attention
 *     read a nonexistent prefix.
 *   * A sampler's `params` rows are requests: a stage gated by a flag, a history window or a mask
 *     row does work only where those integer fields are what a request sets. Its token history
 *     must repeat itself, or DRY never finds a repeat to penalise.
 *   * An optional operand deliberately not passed still needs an entry for the count check; a null
 *     RadTensor.data marks absence, as in the ABI.
 *
 * ============================== What this file may use ==============================
 *
 * A kernel plugin links only rad_abi (libref/CMakeLists.txt), so core symbols outside headers
 * (e.g. RAD_DEBUG) are unreachable. Header-only ABI helpers are available: `rad_dtype_parse` and
 * `rad_dtype_bytes` (rad_types.h) and `rad_param_*` (rad_plugin.h). Use the ABI's version first;
 * `gi` below is the one local variant, and says why.
 *
 * `rad_kernel_schema_count` / `rad_kernel_schema_at` are this plugin's own exports
 * (ref_registry.cpp), so the count check adds no coupling.
 */
#include "ref_ops.h"
#include "rad_umt5_attention.h"

/* rad_param_find / rad_param_getdim / rad_param_gets / rad_dtype_parse. */
#include "rad_builder.h"   /* rad_kv_row_elems */
#include "rad_kv_fp8.h"
#include "rad_kv_i4r.h"
#include "rad_plugin.h"
#include "rad_runtime.h"   /* RAD_VGEOM_N */
#include "rad_sample.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <initializer_list>

namespace {

/* ================================================================== parameters
 * Not ref_common.h's p_int(), which takes a RadArgs; this hook gets a bare RadParam list before
 * anything is allocated. rad_param_getdim gives the same int-or-range reading (an uncollapsed range
 * describes the band's upper bound, the extent the arena is sized for).
 *
 * The one local leniency: a string spelling of an integer is accepted, so the oracle checks rather
 * than skips such a geometry. libr4d's shape hooks deliberately refuse it, since its launches read
 * RAD_P_INT only; the difference is intended. */
static int64_t gi(const RadParam* p, int n_p, const char* k, int64_t dflt) {
    const RadParam* q = rad_param_find(p, n_p, k);
    if (q && q->kind == RAD_P_STR && q->sval) return (int64_t)std::strtoll(q->sval, nullptr, 10);
    return (int64_t)rad_param_getdim(p, n_p, k, (long long)dflt);
}

static const char* gs(const RadParam* p, int n_p, const char* k) {
    return rad_param_gets(p, n_p, k, nullptr);
}

/* ================================================================== dtype names
 * The ABI's parser, so a dtype added to the ABI is understood here too. */
static uint32_t dt_parse(const char* n) { return rad_dtype_parse(n); }

/* The activation dtype: `dtype`, else attention's `q_dtype` / `kv_dtype`, else bf16. Some ops
 * (e.g. `rope`) carry no dtype parameter, and an f32 fallback would make a bf16-only kernel fail on
 * dtype. A quantisation-scheme string ("w4a8", "fp8a8") also lands on bf16. */
static uint32_t act_dt(const RadParam* p, int n_p) {
    const char* s = gs(p, n_p, "dtype");
    if (!s) s = gs(p, n_p, "q_dtype");
    if (!s) s = gs(p, n_p, "kv_dtype");
    const uint32_t dt = dt_parse(s);
    return dt == (uint32_t)RAD_DT_INVALID ? (uint32_t)RAD_BF16 : dt;
}

/* ================================================================== the operand list
 * Each function builds the whole list and hands out the requested entry, so the count can be
 * checked against the schema (see the header). */
enum { REF_MAX_OPD = 24 };   /* the widest schema here is gdn_conv_prep's sixteen */

struct Opd {
    RadOpdDesc v[REF_MAX_OPD];
    int        n = 0;
    bool       over = false;
    RadOpdDesc sink{};       /* somewhere for an overflowing push to land; `over` is the answer */

    RadOpdDesc* push() {
        if (n >= REF_MAX_OPD) { over = true; return &sink; }
        RadOpdDesc& d = v[n++];
        std::memset(&d, 0, sizeof d);
        d.fill = (uint32_t)RAD_FILL_NORMAL;
        /* -1 is the ABI's "draw"; set explicitly because a zeroed field means "the constant 0". */
        d.idx_const = -1;
        return &d;
    }

    static void shape(RadOpdDesc* d, uint32_t dt, std::initializer_list<int64_t> s) {
        d->dtype = dt;
        d->rank  = 0;
        for (int64_t e : s) {
            if (d->rank >= (uint32_t)RAD_MAX_RANK) break;
            d->shape[d->rank++] = e;
        }
    }

    /* An ordinary float operand: standard normals. */
    Opd& t(uint32_t dt, std::initializer_list<int64_t> s) { shape(push(), dt, s); return *this; }
    Opd& t_n(uint32_t dt, std::initializer_list<int64_t> s, int count) {
        for (int i = 0; i < count; ++i) t(dt, s);
        return *this;
    }
    Opd& f32(std::initializer_list<int64_t> s)  { return t((uint32_t)RAD_F32, s); }
    Opd& bf16(std::initializer_list<int64_t> s) { return t((uint32_t)RAD_BF16, s); }
    Opd& i32(std::initializer_list<int64_t> s)  { return t((uint32_t)RAD_I32, s); }
    Opd& i8(std::initializer_list<int64_t> s)   { return t((uint32_t)RAD_I8, s); }
    Opd& u8(std::initializer_list<int64_t> s)   { return t((uint32_t)RAD_U8, s); }
    Opd& fp8(std::initializer_list<int64_t> s)  { return t((uint32_t)RAD_F8E4M3, s); }

    /* A float operand whose domain is narrower than a normal draw (a sigmoid gate, a monotone
     * log-decay cumsum, a chunk-triangular factor). `chunk` is the reset width. */
    Opd& t_fill(uint32_t dt, std::initializer_list<int64_t> s, uint32_t fill, int64_t chunk) {
        RadOpdDesc* d = push();
        shape(d, dt, s);
        d->fill = fill;
        d->fill_chunk = chunk;
        return *this;
    }
    Opd& sig(std::initializer_list<int64_t> s, int count = 1) {
        for (int i = 0; i < count; ++i)
            t_fill((uint32_t)RAD_F32, s, (uint32_t)RAD_FILL_SIGMOID, 0);
        return *this;
    }

    /* An index operand of dtype `dt`. `max` is the exclusive upper bound of the draw; 0 means the
     * previous operand's leading extent. `konst` >= 0 makes every element that value. A dtype
     * other than i32 is for weights whose values are sizes or offsets (those are i64 in every
     * container and plugins refuse any other dtype) and for a byte plane of marks. */
    Opd& t_idx_dt(uint32_t dt, std::initializer_list<int64_t> s, int64_t max, int64_t konst,
                  uint32_t flags) {
        RadOpdDesc* d = push();
        shape(d, dt, s);
        d->fill      = (uint32_t)RAD_FILL_INDEX;
        d->idx_max   = max;
        d->idx_const = konst;
        d->flags     = flags;
        return *this;
    }
    Opd& t_idx(std::initializer_list<int64_t> s, int64_t max, int64_t konst, uint32_t flags) {
        return t_idx_dt((uint32_t)RAD_I32, s, max, konst, flags);
    }
    Opd& idx(std::initializer_list<int64_t> s, int64_t max) { return t_idx(s, max, -1, 0); }
    Opd& idx_u(std::initializer_list<int64_t> s, int64_t max) {
        return t_idx(s, max, -1, (uint32_t)RAD_OPD_F_IDX_UNIQUE);
    }
    Opd& idx_c(std::initializer_list<int64_t> s, int64_t konst) { return t_idx(s, 0, konst, 0); }
    Opd& cu(int64_t S) { return t_idx({ S + 1 }, 0, -1, (uint32_t)RAD_OPD_F_IDX_CU); }

    /* An optional operand this description deliberately does not pass. */
    Opd& skip(int count = 1) {
        for (int i = 0; i < count; ++i) push()->flags = (uint32_t)RAD_OPD_F_ABSENT;
        return *this;
    }

    int finish(const char* op, int operand, RadOpdDesc* out) const;
};

/* The operand count this plugin's schema declares for `op`, or -1 if the op is not ours. */
static int schema_operands(const char* op) {
    const int n = rad_kernel_schema_count();
    for (int i = 0; i < n; ++i) {
        const RadOpSchema* s = rad_kernel_schema_at(i);
        if (s && s->op && std::strcmp(s->op, op) == 0) return s->n_operands;
    }
    return -1;
}

int Opd::finish(const char* op, int operand, RadOpdDesc* out) const {
    if (over) return RAD_E_SHAPE;
    const int want = schema_operands(op);
    /* Description and schema disagree: a bug in one of them. */
    if (want != n) return RAD_E_SHAPE;
    if (operand < 0 || operand >= n || !out) return RAD_E_SHAPE;
    /* A non-positive extent means the geometry lacks a parameter this description needs: a
     * decline (the caller skips and counts), not a bug. */
    for (int i = 0; i < n; ++i) {
        if (v[i].flags & RAD_OPD_F_ABSENT) continue;
        if (v[i].rank == 0) return RAD_E_UNSUPPORTED;
        for (uint32_t d = 0; d < v[i].rank; ++d)
            if (v[i].shape[d] <= 0) return RAD_E_UNSUPPORTED;
    }
    *out = v[operand];
    return RAD_OK;
}

/* ================================================================== shared readings */

/* The scale-stream group count shared by `quant_act_i8g`, `quant_act_fp8` and `dequant`, matching
 * their launches (ref_quant.cpp): group <= 0 or wider than the row is one scale per row, otherwise
 * ceil(n / group). Not the `had_*` reading, where `group` is the rotation width and the scale is
 * per row. */
static int64_t scale_groups(int64_t n, int64_t group) {
    int64_t g = group;
    if (g <= 0 || g > n) g = n;
    return g > 0 ? (n + g - 1) / g : 0;
}

/* Standard 2D family shapes: unary [M,n]->[M,n], binary [M,n],[M,n]->[M,n], gated [M,2n]->[M,n],
 * and group-scaled activation quantisation [M,n] -> q_dt[M,n], f32[M, scale_groups(n, group)]. */
static int unary_shape(const RadParam* p, int n_p, int operand, const char* op, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    return Opd().t(D, { M, n }).t(D, { M, n }).finish(op, operand, out);
}

static int binary_shape(const RadParam* p, int n_p, int operand, const char* op, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    return Opd().t(D, { M, n }).t(D, { M, n }).t(D, { M, n }).finish(op, operand, out);
}

static int gated_mul_shape(const RadParam* p, int n_p, int operand, const char* op, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    return Opd().t(D, { M, 2 * n }).t(D, { M, n }).finish(op, operand, out);
}

static int quant_act_g_shape(const RadParam* p, int n_p, int operand, const char* op,
                             uint32_t q_dt, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const int64_t ng = scale_groups(n, gi(p, n_p, "group", 0));
    return Opd().t(D, { M, n }).t(q_dt, { M, n }).f32({ M, ng }).finish(op, operand, out);
}

#define SHAPE_FN(name) \
    int ref_##name##_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
#define SHAPE_ALIAS(op, target) \
    SHAPE_FN(op) { return ref_##target##_shape(p, n_p, operand, out); }
#define DEF_UNARY(op)     SHAPE_FN(op) { return unary_shape(p, n_p, operand, #op, out); }
#define DEF_BINARY(op)    SHAPE_FN(op) { return binary_shape(p, n_p, operand, #op, out); }
#define DEF_GATED_MUL(op) SHAPE_FN(op) { return gated_mul_shape(p, n_p, operand, #op, out); }
#define DEF_UNSUP(op)     int ref_##op##_shape(const RadParam*, int, int, RadOpdDesc*) { return RAD_E_UNSUPPORTED; }
#define G(k)              gi(p, n_p, k, 0)
#define GD(k, d)          gi(p, n_p, k, d)

/* The gated-delta-net head counts. No gdn op has them as parameters (kernels read them off the
 * operands), so the family declines unless the caller passes `n_head_k` / `n_head_v`, taken from
 * the container's `linear_num_key_heads` / `linear_num_value_heads`. */
static bool gdn_heads(const RadParam* p, int n_p, int64_t* Hk, int64_t* Hv) {
    *Hk = G("n_head_k");
    *Hv = G("n_head_v");
    return *Hk > 0 && *Hv > 0;
}

/* Sequences in the described batch: 1 by default; a caller may pass `n_seq` for a ragged batch,
 * which the gdn and attention descriptions follow. */
static int64_t n_seq_of(const RadParam* p, int n_p) {
    const int64_t s = GD("n_seq", 1);
    return s > 0 ? s : 1;
}

/* The sampler's per-row parameter plane, one RadSampleParams per sampled position
 * (abi/rad_sample.h): a byte blob viewed through a 32-bit dtype; this plugin and libr4d accept u32,
 * i32 or f32.
 *
 * Drawn with RAD_FILL_SAMPLE_PARAMS: each row is a request's settings, its flags agreeing with its
 * fields, its history window inside the history plane and its `mask_row` a row of the bitmask
 * plane, which the description passes as the fill's `fill_chunk` and `idx_max`. Row 0 switches
 * every stage on, so a one-row case does work in each; every other row switches each stage on or
 * leaves it at its identity at random, and a minority is greedy (rad_abi.h has the law). The
 * history repeats itself (RAD_OPD_F_IDX_HISTORY), so the frequency penalty counts tokens more than
 * once and DRY finds repeated suffixes to penalise.
 *
 * Described as f32: a tool that does not know the law draws normals, under which the float fields
 * land in plausible ranges and the narrowing stages still work on some rows. A word-typed normal
 * draw would make them denormals or NaN and `1 / temp` infinite.
 *
 * Word-typed operands here are i32, never u32: opshapes.cpp's rad_widen has no RAD_U32 case, so a
 * u32 operand would compare as zeroes and pass vacuously. */
static int64_t sample_params_words() {
    return (int64_t)(sizeof(RadSampleParams) / 4);   /* 96 bytes, 24 words */
}

}  /* namespace */

/* ================================================================== elementwise and norms */

SHAPE_FN(rmsnorm) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = G("M"), n = G("n");
    return Opd().t(D, { M, n }).t(D, { n }).t(D, { M, n }).finish("rmsnorm", operand, out);
}

DEF_UNARY(rmsnorm_p)

SHAPE_FN(rmsnorm_add) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = G("M"), n = G("n");
    return Opd().t(D, { M, n }).t(D, { M, n }).t(D, { n }).t(D, { M, n }).t(D, { M, n })
        .finish("rmsnorm_add", operand, out);
}

/* The gated residual. `inject` and `group` default on (every trunk connection); 0 describes the
 * final mixer or a bf16-consumer read (see the schema in ref_registry.cpp). */
SHAPE_FN(hc_read) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M  = G("M"), n = G("n"), hc = G("hc"), lr = G("lowrank"), hn = hc * n;
    const int64_t inject = GD("inject", 1), group  = G("group"), rotate = G("rotate");
    Opd o;
    o.t(D, { M, hn });                          /* h */
    /* The gain is f32 in the container, not the activation dtype. */
    o.f32({ hn }).t(D, { lr, hn }).t(D, { hn, lr });
    if (inject) o.t(D, { hc, hn }); else o.skip();   /* inject_w */
    o.t(D, { M, n });                           /* x */
    if (inject) o.t(D, { M, hc }); else o.skip();    /* inj */
    if (group > 0) {
        o.fp8({ M, n }).f32({ M, scale_groups(n, group) });
    } else o.skip(2);
    if (group > 0 && rotate) {
        o.fp8({ M, n }).f32({ M, scale_groups(n, group) });
    } else o.skip(2);
    return o.finish("hc_read", operand, out);
}

/* hc_read's eleven operands and the previous write's gains, drawn in (0, 1) as a gate output is. */
SHAPE_FN(hc_write_read) {
    if (operand == 11) {
        const int64_t M = G("M"), hc = G("hc");
        return Opd().skip(11).t_fill(act_dt(p, n_p), { M, hc }, (uint32_t)RAD_FILL_SIGMOID, 0)
            .finish("hc_write_read", operand, out);
    }
    return ref_hc_read_shape(p, n_p, operand, out);
}

SHAPE_FN(hc_enter) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M  = G("M"), n = G("n"), hc = G("hc");
    return Opd().t(D, { M, n }).t(D, { M, hc * n }).finish("hc_enter", operand, out);
}

SHAPE_FN(kda_update) {
    const char* form = gs(p, n_p, "state_form");
    // Replay records and aliased engine index columns require a hand-built fixture.
    if (form && !std::strcmp(form,"anchor")) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = G("M"), H = G("heads"), K = G("head_k"), V = G("head_v");
    if (M < 1 || H < 1 || K < 1 || K > 128 || V < 1 || V > 128) return RAD_E_UNSUPPORTED;
    const char* mode = gs(p, n_p, "mode");
    const int64_t history = mode && !std::strcmp(mode, "verify") ? M : 1;
    const uint32_t S = G("state_fp16") ? (uint32_t)RAD_F16 : (uint32_t)RAD_F32;
    Opd o;
    o.t(D, {M, H, K}); o.t(D, {M, H, K}); o.t(D, {M, H, V});
    o.t(D, {M, H, K}); o.t(D, {M, H});
    o.f32({H}); o.f32({H * K});
    o.t(S, {history + 1, H, V, K}).idx_u({1, history}, history + 1)
     .t_idx({2}, M, -1, (uint32_t)RAD_OPD_F_IDX_CU);
    o.idx_c({1}, 1); o.idx_c({1}, 1);
    return o.t(D, {M, H, V}).finish("kda_update", operand, out);
}

SHAPE_FN(ssd_update) {
    const char* form = gs(p, n_p, "state_form");
    if (form && !std::strcmp(form, "anchor")) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = G("M"), H = G("heads"), P = G("head_dim"), N = G("d_state"), G = G("groups");
    if (M < 1 || H < 1 || P < 1 || N < 1 || G < 1 || H % G) return RAD_E_UNSUPPORTED;
    const char* mode = gs(p, n_p, "mode");
    const int64_t history = mode && !std::strcmp(mode, "verify") ? M : 1;
    Opd o;
    o.t(D, {M, H, P}); o.t(D, {M, G, N}); o.t(D, {M, G, N}); o.t(D, {M, H});
    o.f32({H}); o.f32({H}); o.f32({H});
    o.f32({history + 1, H, P, N}).idx_u({1, history}, history + 1)
     .t_idx({2}, M, -1, (uint32_t)RAD_OPD_F_IDX_CU);
    o.idx_c({1}, 1); o.idx_c({1}, 1);
    return o.t(D, {M, H, P}).finish("ssd_update", operand, out);
}

/* The gated DeltaProduct (ref_gdp.cpp): drawn q/k/v/a/b, one sequence of M tokens; gdp_update's
 * verify keeps a candidate state a token, so its state_idx row is M wide. The anchor form (verify
 * with state_form "anchor") names its anchor in columns 0..2 and its factor block in 3..5 of a
 * six-column row, the core's two copies. */
static int gdp_shape(const RadParam* p, int n_p, int operand, bool update, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = G("M"), H = G("heads"), K = G("head_k"), V = G("head_v"),
                  n = G("householder");
    if (M < 1 || H < 1 || K < 1 || K > 128 || V < 1 || V > 128 || n < 1 || n > 4)
        return RAD_E_UNSUPPORTED;
    const char* mode = gs(p, n_p, "mode");
    const char* form = gs(p, n_p, "state_form");
    const bool verify = update && mode && !std::strcmp(mode, "verify");
    const bool anchor = verify && form && !std::strcmp(form, "anchor");
    const int64_t history = verify ? M : 1;
    const int64_t width = anchor ? 6 : history;
    Opd o;
    o.t(D, {M, H, K}); o.t(D, {M, H, n, K}); o.t(D, {M, H, n, V});
    o.t(D, {M, H}); o.t(D, {M, H, n});
    o.f32({H}); o.f32({H});
    o.f32({history + 1, H, V, K}).idx_u({1, width}, history + 1)
     .t_idx({2}, M, -1, (uint32_t)RAD_OPD_F_IDX_CU);
    if (update) o.idx_c({1}, 1);
    o.idx_c({1}, 1);
    o.t(D, {M, H, V});
    if (update) o.skip(9); /* optional fused conv_w, conv_state, conv_idx, in_x, ab_w, z_gate, o_norm_w, o_q, o_scale */
    return o.finish(update ? "gdp_update" : "gdp_chunk", operand, out);
}
SHAPE_FN(gdp_update) { return gdp_shape(p, n_p, operand, true, out); }
SHAPE_FN(gdp_chunk) { return gdp_shape(p, n_p, operand, false, out); }

static int64_t mhc_part_stride(int64_t hc) { return (hc * (hc + 2) + 1 + 3) / 4 * 4; }
static bool mhc_geom(const RadParam* p, int n_p, int64_t* M, int64_t* n, int64_t* hc) {
    *M = G("M"); *n = G("n"); *hc = G("hc");
    return *M > 0 && *n > 0 && *hc >= 2 && *hc <= 8;
}

SHAPE_FN(mhc_pre) {
    int64_t M, n, hc;
    if (!mhc_geom(p, n_p, &M, &n, &hc)) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    return Opd().t(D, {M, hc * n}).f32({hc * (hc + 2), hc * n}).f32({3}).f32({hc * (hc + 2)})
        .t(D, {M, n}).f32({M, hc}).f32({M, hc * hc}).finish("mhc_pre", operand, out);
}

SHAPE_FN(mhc_pre_partial) {
    int64_t M, n, hc;
    const int64_t chunk = G("chunk"), chunks = G("chunks");
    if (!mhc_geom(p, n_p, &M, &n, &hc) || chunk <= 0 || (hc * n) % chunk || chunks <= 0)
        return RAD_E_UNSUPPORTED;
    return Opd().t(act_dt(p, n_p), {M, hc * n}).f32({hc * (hc + 2), hc * n})
        .f32({M, chunks * mhc_part_stride(hc)}).finish("mhc_pre_partial", operand, out);
}

SHAPE_FN(mhc_pre_finish) {
    int64_t M, n, hc;
    const int64_t chunk = G("chunk");
    if (!mhc_geom(p, n_p, &M, &n, &hc) || chunk <= 0 || (hc * n) % chunk)
        return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    return Opd().f32({M, hc * n / chunk * mhc_part_stride(hc)}).t(D, {M, hc * n}).f32({3})
        .f32({hc * (hc + 2)}).t(D, {M, n}).f32({M, hc}).f32({M, hc * hc})
        .finish("mhc_pre_finish", operand, out);
}

SHAPE_FN(mhc_post) {
    int64_t M, n, hc;
    if (!mhc_geom(p, n_p, &M, &n, &hc)) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    return Opd().t(D, {M, n}).t(D, {M, hc * n}).f32({M, hc}).f32({M, hc * hc}).t(D, {M, hc * n})
        .finish("mhc_post", operand, out);
}

SHAPE_FN(mhc_contract) {
    int64_t M, n, hc;
    if (!mhc_geom(p, n_p, &M, &n, &hc)) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    return Opd().t(D, {M, hc * n}).t(D, {M, n}).finish("mhc_contract", operand, out);
}

SHAPE_FN(mhc_mix) {
    int64_t M, n, hc;
    if (!mhc_geom(p, n_p, &M, &n, &hc)) return RAD_E_UNSUPPORTED;
    return Opd().t(act_dt(p, n_p), {M, hc * n}).f32({hc * (hc + 2), hc * n}).f32({3})
        .f32({hc * (hc + 2)}).f32({M, hc}).f32({M, hc}).f32({M, hc * hc})
        .finish("mhc_mix", operand, out);
}

SHAPE_FN(mhc_collapse) {
    int64_t M, n, hc;
    if (!mhc_geom(p, n_p, &M, &n, &hc)) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    return Opd().t(D, {M, hc * n}).f32({M, hc}).t(D, {M, n}).finish("mhc_collapse", operand, out);
}

SHAPE_FN(mhc_head) {
    int64_t M, n, hc;
    if (!mhc_geom(p, n_p, &M, &n, &hc)) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    return Opd().t(D, {M, hc * n}).f32({hc, hc * n}).f32({hc}).f32({hc}).t(D, {M, n})
        .finish("mhc_head", operand, out);
}

SHAPE_FN(hc_write) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M  = G("M"), n = G("n"), hc = G("hc");
    return Opd().t(D, { M, n }).t(D, { M, hc }).t(D, { M, hc * n })
        .finish("hc_write", operand, out);
}

SHAPE_FN(hc_project) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M  = G("M"), n = G("n"), hc = G("hc"), vsep = GD("vsep", 0);
    Opd o;
    o.t(D, { M, hc * n });
    if (vsep != 0) o.f32({ hc, n });
    else           o.f32({ n });
    return o.i32({ M }).finish("hc_project", operand, out);
}

SHAPE_FN(hc_cast_route) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = G("M"), n = G("n"), hc = G("hc");
    const int64_t nr = G("n_routes"), ms = G("max_slots"), ood_rank = GD("ood_rank", 0);
    Opd o;
    o.t(D, { M, hc * n });
    o.f32({ (1 + nr) * hc * n + nr });
    o.t_idx({ M }, 1, 0, 0);
    o.t_idx({ ms }, nr, -1, 0);
    if (ood_rank > 0) o.f32({ ood_rank, hc * n });
    else o.skip();
    o.skip();
    o.skip();
    return o.finish("hc_cast_route", operand, out);
}

SHAPE_FN(hc_cast_add) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = G("M"), n = G("n"), hc = G("hc");
    const int64_t nr = G("n_routes"), ne = G("n_experts"), ms = G("max_slots");
    Opd o;
    o.t(D, { M, hc * n });
    o.f32({ ne * hc, n });
    o.t_idx({ M }, 1, 0, 0);
    o.t_idx({ ms }, nr, -1, 0);
    o.t_idx({ nr * 3 }, ne, -1, 0);
    o.skip();
    return o.finish("hc_cast_add", operand, out);
}

SHAPE_FN(hc_token_gate_eval) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = G("M"), n = G("n"), hc = G("hc"), ng = G("n_gates");
    Opd o;
    o.t(D, { M, hc * n });
    o.f32({ 2 * ng * hc * n });
    o.f32({ ng, 5 });
    o.t_idx({ M }, 1, 0, 0);
    o.f32({ M, ng });
    return o.finish("hc_token_gate_eval", operand, out);
}

SHAPE_FN(hc_token_gate_pid) {
    const int64_t M = G("M"), ng = G("n_gates"), ms = G("max_slots"), ph = GD("pid_hist", 65);
    Opd o;
    o.f32({ M, ng });
    o.f32({ ng, 5 });
    o.f32({ ng, 5 });
    o.t_idx({ M }, 1, 0, 0);
    o.t_idx({ 2 }, M, -1, (uint32_t) RAD_OPD_F_IDX_CU);
    o.t_idx({ 1 }, ph, 1, 0);
    o.f32({ ms, ng, ph, 2 });
    return o.finish("hc_token_gate_pid", operand, out);
}

SHAPE_FN(hc_token_gate_add) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = G("M"), n = G("n"), hc = G("hc"), ng = G("n_gates");
    Opd o;
    o.t(D, { M, hc * n });
    o.f32({ ng * hc, n });
    o.f32({ M, ng });
    o.skip();
    return o.finish("hc_token_gate_add", operand, out);
}

SHAPE_FN(hc_cast_tgate_add) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = G("M"), n = G("n"), hc = G("hc");
    const int64_t nr = G("n_routes"), ne = G("n_experts"), ms = G("max_slots"), ng = G("n_gates");
    Opd o;
    o.t(D, { M, hc * n });
    o.f32({ ne * hc, n });
    o.t_idx({ M }, 1, 0, 0);
    o.t_idx({ ms }, nr, -1, 0);
    o.t_idx({ nr * 3 }, ne, -1, 0);
    o.f32({ ng * hc, n });
    o.f32({ M, ng });
    o.skip();
    o.skip();
    return o.finish("hc_cast_tgate_add", operand, out);
}

SHAPE_FN(raon_mhc_route) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = G("M"), n = G("n"), s = GD("streams", 4), hn = s * n, sel = 2 * s + (s - 1) * (s - 1);
    return Opd().t(D, { M, hn }).t(D, { sel, hn }).f32({ 4 }).f32({ sel })
        .f32({ M, s }).f32({ M, s }).f32({ M, s, s }).finish("raon_mhc_route", operand, out);
}

SHAPE_FN(raon_mhc_agg) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = G("M"), n = G("n"), s = GD("streams", 4);
    return Opd().t(D, { M, s * n }).f32({ M, s }).t(D, { M, n }).finish("raon_mhc_agg", operand, out);
}

/* NemoChonk's wide residual: the streams [M, streams*n], one logit per stream for each of the
 * port's weights. */
SHAPE_FN(wres_read) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = G("M"), n = G("n"), s = GD("streams", 3);
    return Opd().t(D, { M, s * n }).f32({ s }).t(D, { M, n }).finish("wres_read", operand, out);
}

SHAPE_FN(wres_write) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = G("M"), n = G("n"), s = GD("streams", 3);
    return Opd().t(D, { M, n }).t(D, { M, n }).f32({ s }).f32({ s }).t(D, { M, s * n })
        .finish("wres_write", operand, out);
}

SHAPE_FN(raon_mhc_mix) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = G("M"), n = G("n"), s = GD("streams", 4);
    return Opd().t(D, { M, s * n }).t(D, { M, n }).f32({ M, s }).f32({ M, s, s })
        .t(D, { M, s * n }).finish("raon_mhc_mix", operand, out);
}

SHAPE_FN(mtp_enter) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M  = G("M"), n = G("n"), hc = G("hc");
    Opd o;
    o.t(D, { M, hc * n }).t(D, { M, n });
    /* Both gains are f32 in the container, as hc_read's. */
    o.f32({ hc * n }).f32({ n }).t(D, { n, n }).t(D, { n, n }).t(D, { M, hc * n });
    return o.finish("mtp_enter", operand, out);
}

SHAPE_FN(grid_embed) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = G("M"), n = G("n"), side = G("side");
    if (M <= 0 || n <= 0 || side <= 0) return RAD_E_UNSUPPORTED;
    Opd o;
    o.t(D, { M, n }).t(D, { side * side, n });
    /* row, column, height, width, drawn over the table's side so some rows exercise the clamped
     * taps. */
    return o.idx({ 4, M }, side).finish("grid_embed", operand, out);
}

/* grid_embed_aa and grid_embed_pad share grid_embed's operands and coordinate drawing. */
SHAPE_ALIAS(grid_embed_aa, grid_embed)
SHAPE_ALIAS(grid_embed_pad, grid_embed)

/* posemb_resample: the source table [S_h * S_w, n] and the grid's table [T_h * T_w, n]. A grid or
 * source the op cannot resample is refused here, as its launch refuses it. */
SHAPE_FN(posemb_resample) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t Sh = G("S_h"), Sw = G("S_w"), Th = G("T_h"), Tw = G("T_w"), n = G("n");
    if (Sh <= 0 || Sw <= 0 || Th < 1 || Tw < 1 || n <= 0) return RAD_E_SHAPE;
    return Opd().t(D, { Sh * Sw, n }).t(D, { Th * Tw, n }).finish("posemb_resample", operand, out);
}

/* window_order declines: its `crd` rows, segment grids and `cu` boundaries must describe whole
 * raster grids, and an index draw cannot; avx_check_hand.cpp and the unit tests build them. */
DEF_UNSUP(window_order)

/* grid_embed's operands plus the prefix rows; coordinates drawn over the table's side. */
SHAPE_FN(grid_embed_cpe) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = G("M"), n = G("n"), side = G("side"), npre = G("n_prefix");
    if (M <= 0 || n <= 0 || side <= 0) return RAD_E_UNSUPPORTED;
    return Opd().t(D, { M, n }).t(D, { side * side, n }).idx({ 4, M }, side)
        .t(D, { npre > 0 ? npre : 1, n }).finish("grid_embed_cpe", operand, out);
}

/* grid_embed_hw: grid_embed_cpe's operands; only the resample's targets differ. */
SHAPE_ALIAS(grid_embed_hw, grid_embed_cpe)

/* attn_res_mix: the planes of `states` are the first n_state of a [max_blocks, max_tok, n] buffer,
 * drawn dense here; a hand case builds the pitched form. */
SHAPE_FN(attn_res_mix) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = G("M"), n = G("n"), nS = G("n_state"), nQ = G("n_query");
    if (M <= 0 || n <= 0 || nS < 0 || nQ <= 0) return RAD_E_UNSUPPORTED;
    Opd o;
    if (nS > 0) o.t(D, { nS, M, n });              /* states */
    else        o.skip();
    o.t(D, { M, n }).t(D, { M, n }).f32({ nQ, n }).f32({ nQ, n }).t(D, { nQ, M, n });
    return o.finish("attn_res_mix", operand, out);
}

/* LiLiCorr's ops. lili_cand declines: its stats rows (sample_logprobs' sorted pairs and positive
 * sums) are no draw; avx_check_hand.cpp builds them. The others draw freely. */
DEF_UNSUP(lili_cand)

SHAPE_FN(lili_attn) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = G("M"), S = G("steps"), k = G("k"), nh = G("n_head"), hd = G("head_dim");
    if (M <= 0 || S <= 0 || k <= 0 || nh <= 0 || hd <= 0) return RAD_E_UNSUPPORTED;
    const int64_t rows = (M + S * k - 1) / (S * k) * (S * k);   /* whole lattices */
    return Opd().t(D, { rows, 3 * nh * hd }).f32({ nh, 2 * S + 1 })
        .f32({ nh }).t(D, { rows, nh * hd }).finish("lili_attn", operand, out);
}

SHAPE_FN(vha_postmix) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = G("M"), heads = G("heads"), hd = G("head_dim"), rk = G("rank");
    if (M <= 0 || heads <= 0 || hd <= 0 || rk <= 0) return RAD_E_UNSUPPORTED;
    return Opd().t(D, { M, heads, hd }).t(D, { heads, rk }).t(D, { heads, rk })
        .t(D, { M, heads, hd }).finish("vha_postmix", operand, out);
}

/* The head-range pair's operands. `part` is f32 at every activation dtype; see ref_hca.cpp. */
SHAPE_FN(vha_postmix_partial) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = G("M"), heads = G("heads"), hd = G("head_dim"), rk = G("rank");
    if (M <= 0 || heads <= 0 || hd <= 0 || rk <= 0) return RAD_E_UNSUPPORTED;
    return Opd().t(D, { M, heads, hd }).t(D, { heads, rk }).f32({ M, rk, hd })
        .finish("vha_postmix_partial", operand, out);
}

SHAPE_FN(vha_postmix_finish) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = G("M"), heads = G("heads"), hd = G("head_dim"), rk = G("rank");
    if (M <= 0 || heads <= 0 || hd <= 0 || rk <= 0) return RAD_E_UNSUPPORTED;
    return Opd().t(D, { M, heads, hd }).t(D, { heads, rk }).f32({ M, rk, hd })
        .t(D, { M, heads, hd }).finish("vha_postmix_finish", operand, out);
}

SHAPE_FN(hca_compress) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = G("M"), n = G("n"), ratio = G("ratio"), bs = GD("block_size", ratio);
    const int64_t rot = G("rotary_dim"), roff = G("rotary_offset");
    if (M <= 0 || n <= 0 || ratio <= 0 || bs != ratio) return RAD_E_UNSUPPORTED;
    if (rot < 0 || (rot & 1) || roff < 0 || roff + rot > n) return RAD_E_UNSUPPORTED;
    return Opd().t(D, { M * ratio, 2 * n }).f32({ ratio, n }).f32({ n })
        .skip().idx({ M }, M * ratio).t(D, { M, n }).finish("hca_compress", operand, out);
}

SHAPE_FN(hca_attn) {
    const uint32_t DT = act_dt(p, n_p);
    const int64_t M = G("M"), heads = G("heads"), D = G("latent_dim"), ratio = G("ratio");
    const int64_t win = G("window"), bs = G("block_size");
    if (M <= 0 || heads <= 0 || D <= 0 || ratio < 0 || win <= 0 || bs <= 0)
        return RAD_E_UNSUPPORTED;
    const int64_t ctx = std::max<int64_t>(M, ratio + bs);
    const int64_t comp_blocks = ratio > 0 ? std::max<int64_t>(1, ctx / ratio) : 0;
    const int64_t raw_blocks  = (ctx + bs - 1) / bs;
    Opd o;
    o.t(DT, { M, heads, D });
    if (ratio > 0) {
        o.t(DT, { comp_blocks, D }).idx({ 1, comp_blocks }, comp_blocks);
    } else o.skip(2);
    o.t(DT, { raw_blocks, 1, bs, D }).idx({ 1, raw_blocks }, raw_blocks).skip();
    o.idx({ M }, ctx).t_idx({ 2 }, M, -1, (uint32_t)RAD_OPD_F_IDX_CU)
     .f32({ heads }).t(DT, { M, heads, D });
    return o.finish("hca_attn", operand, out);
}

SHAPE_FN(lili_factor) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = G("M"), L = G("L"), n = G("n");
    if (M <= 0 || L <= 0 || n <= 0) return RAD_E_UNSUPPORTED;
    const int64_t rows = (M + L - 1) / L * L;
    return Opd().t(D, { rows, n }).t(D, { rows / L, n }).t(D, { rows, 3 * n })
        .finish("lili_factor", operand, out);
}

SHAPE_FN(lili_walk) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = G("M"), S = G("steps"), k = G("k"), n = G("n");
    if (M <= 0 || S <= 0 || k <= 0 || n <= 0) return RAD_E_UNSUPPORTED;
    return Opd().t(D, { M * S * k, 2 * n }).t(D, { M, n }).idx({ M * S, k }, 1000)
        .i32({ M, S }).f32({ M, S, k, k }).finish("lili_walk", operand, out);
}

SHAPE_FN(layernorm) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = G("M"), n = G("n");
    Opd o;
    o.t(D, { M, n }).t(D, { n });
    /* `b` is optional but passed: the biased form covers strictly more code. */
    return o.t(D, { n }).t(D, { M, n }).finish("layernorm", operand, out);
}

/* add / mul share a schema and a description. `b` is described at full extent; the row-broadcast
 * form is not described, since its buffers cannot be told from a shape bug. */
DEF_BINARY(add)
DEF_BINARY(mul)

SHAPE_FN(mul_weight) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = G("M"), n = G("n");
    Opd o;
    o.t(D, { M, n });          /* x */
    if (G("scalar")) o.t(D, { 1 });   /* w -- the scalar form */
    else                          o.t(D, { n });   /* w -- one row */
    return o.t(D, { M, n }).finish("mul_weight", operand, out);
}

DEF_BINARY(act_mul)

SHAPE_FN(position_scale) {
    const int64_t M = G("M"), n = G("n");
    if (M <= 0 || n <= 0) return RAD_E_UNSUPPORTED;
    return Opd().t(act_dt(p, n_p), {M, n}).idx({M}, 32768).finish("position_scale", operand, out);
}

SHAPE_FN(embed_attn) {
    const int64_t M = G("M"), D = G("head_dim"), G = GD("gqa", 1), S = n_seq_of(p, n_p);
    return Opd().t(act_dt(p, n_p), {M, G * D}).t(act_dt(p, n_p), {M, D}).t(act_dt(p, n_p), {M, D})
        .cu(S).t(act_dt(p, n_p), {M, G * D}).finish("embed_attn", operand, out);
}

SHAPE_FN(ministral_rope) {
    const int64_t M = G("M"), D = G("head_dim"), H = G("n_head"), K = G("n_head_kv");
    return Opd().t(act_dt(p, n_p), {M, (H + 2 * K) * D}).idx({M}, 32768)
        .finish("ministral_rope", operand, out);
}

SHAPE_FN(pixtral_rope) {
    const int64_t M = G("M"), D = G("head_dim"), H = G("n_head");
    if (M <= 0 || D <= 0 || D % 4 || H <= 0) return RAD_E_UNSUPPORTED;
    return Opd().t(act_dt(p, n_p), {M, 3 * H * D}).idx({2, M}, 80)
        .finish("pixtral_rope", operand, out);
}

/* The coordinates describe complete raster grids. Random independent indices cannot make
 * a legal fixture: callers provide the grid and its patch data together. */
DEF_UNSUP(pixtral_merge)

SHAPE_FN(seg_mean) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = G("M"), n = G("n");
    if (M <= 0 || n <= 0) return RAD_E_UNSUPPORTED;
    const int64_t S = n_seq_of(p, n_p);
    return Opd().t(D, { M, n }).cu(S).t(D, { S, n }).finish("seg_mean", operand, out);
}

/* [S, 2n]: each segment's mean and std. */
SHAPE_FN(stats_pool) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = G("M"), n = G("n");
    if (M <= 0 || n <= 0) return RAD_E_UNSUPPORTED;
    const int64_t S = n_seq_of(p, n_p);
    return Opd().t(D, { M, n }).cu(S).t(D, { S, 2 * n }).finish("stats_pool", operand, out);
}

/* The samples M frames read, the folded basis and the mel matrix (f32), y at the dtype. */
SHAPE_FN(kaldi_fbank) {
    const int64_t M = G("M"), fr = G("frame"), sh = G("shift"), K = G("bins"), nm = G("n_mel");
    if (M <= 0 || fr <= 0 || sh <= 0 || K <= 0 || nm <= 0) return RAD_E_UNSUPPORTED;
    return Opd().f32({ (M - 1) * sh + fr }).f32({ 2 * K, fr }).f32({ nm, K })
        .t(act_dt(p, n_p), { M, nm }).finish("kaldi_fbank", operand, out);
}

/* [M, 2n] mean | scale, a seed's two words, y [M, n]. */
SHAPE_FN(gauss_sample) {
    const int64_t M = G("M"), n = G("n");
    if (M <= 0 || n <= 0 || GD("stream", 0) < 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    return Opd().t(D, { M, 2 * n }).idx({ 2 }, (int64_t)1 << 30).t(D, { M, n })
        .finish("gauss_sample", operand, out);
}

SHAPE_FN(seg_softmax_pool) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = G("M"), n = G("n");
    if (M <= 0 || n <= 0) return RAD_E_UNSUPPORTED;
    const int64_t S = n_seq_of(p, n_p);
    return Opd().t(D, { M }).t(D, { M, n }).cu(S).t(D, { S, n })
        .finish("seg_softmax_pool", operand, out);
}

SHAPE_FN(seg_mean_bf16_sum) {
    if (act_dt(p, n_p) != RAD_BF16)
        return RAD_E_UNSUPPORTED;
    return ref_seg_mean_shape(p, n_p, operand, out);
}

SHAPE_FN(pool_rows) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t n = G("n"), k = G("k");
    /* A band's bound need not be whole windows, but issued rows always are; round down. */
    int64_t M = G("M");
    if (k > 0) M -= M % k;
    if (M <= 0 || n <= 0 || k <= 0) return RAD_E_UNSUPPORTED;
    return Opd().t(D, { M, n }).t(D, { M / k, n }).finish("pool_rows", operand, out);
}

SHAPE_FN(pool_cols) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t n = G("n"), k = G("k"), M = G("M");
    if (M <= 0 || n <= 0 || k <= 0 || n % k) return RAD_E_UNSUPPORTED;
    return Opd().t(D, { M, n }).t(D, { M, n / k }).finish("pool_cols", operand, out);
}

SHAPE_FN(point_fourier) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = G("M"), n = G("n"), F = G("freqs");
    if (M <= 0 || n <= 0 || F <= 0 || F > 30) return RAD_E_UNSUPPORTED;
    return Opd().f32({ M, n }).t(D, { M, n * (2 * F + 1) }).finish("point_fourier", operand, out);
}

DEF_UNARY(relu)
DEF_UNARY(relu2_clamped)

SHAPE_FN(relu2_clamped_quant_fp8) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = G("M"), n = G("n"), ng = scale_groups(n, G("group"));
    return Opd().t(D, { M, n }).fp8({ M, n }).f32({ M, ng }).bf16({ M, n }).skip()
        .finish("relu2_clamped_quant_fp8", operand, out);
}

SHAPE_FN(relu2_clamped_had_quant_i8g) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = G("M"), n = G("n"), ng = scale_groups(n, G("group"));
    return Opd().t(D, { M, n }).i8({ M, n }).f32({ M, ng }).bf16({ M, n })
        .finish("relu2_clamped_had_quant_i8g", operand, out);
}

SHAPE_FN(wres_read_had_quant_i8g) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = G("M"), n = G("n"), ns = G("streams"), ng = scale_groups(n, G("group"));
    return Opd().t(D, { M, ns * n }).f32({ ns }).f32({ n }).i8({ M, n }).f32({ M, ng })
        .bf16({ M, n }).finish("wres_read_had_quant_i8g", operand, out);
}

SHAPE_FN(gdp_gate_norm_had_quant_i8g) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = G("M"), n = G("n"), ng = scale_groups(n, G("group"));
    return Opd().t(D, { M, n }).t(D, { M, n }).f32({ n }).i8({ M, n }).f32({ M, ng })
        .bf16({ M, n }).finish("gdp_gate_norm_had_quant_i8g", operand, out);
}

SHAPE_FN(clamp) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = G("M"), n = G("n");
    return Opd().t(D, { M, n }).t(D, { 1 }).t(D, { 1 }).t(D, { M, n })
        .finish("clamp", operand, out);
}

/* The audio tower's segmented ops are described as one segment. `cu_seqlens` counts in units
 * `cu_div` times finer than the operand's rows (a subsampled layer reads the pass's frame
 * boundaries), so the rows are M / cu_div; a band that does not divide (into whole output rows, for
 * a strided convolution) is declined. */
static bool conv2d_geom(const RadParam* p, int n_p, int64_t* T, int64_t* W, int64_t* cin,
                        int64_t* kh, int64_t* kw, int64_t* To, int64_t* Wo, int64_t* vst) {
    const int64_t M = G("M"), st = GD("stride", 1), pad = G("pad"), cdiv = GD("cu_div", 1);
    *W = G("width"); *cin = G("cin"); *kh = G("kh"); *kw = G("kw"); *vst = GD("valid_stride", 1);
    if (M <= 0 || *W <= 0 || st <= 0 || cdiv <= 0 || *vst <= 0 || M % (cdiv * st)) return false;
    *T = M / cdiv;
    *To = (*T + 2 * pad - *kh) / st + 1;
    const int64_t sw = GD("stride_w", st);   /* conv2d's own width stride; conv2d_unfold has none */
    if (sw <= 0) return false;
    *Wo = (*W + 2 * pad - *kw) / sw + 1;
    return true;
}

SHAPE_FN(conv2d) {
    int64_t T, W, cin, kh, kw, To, Wo, vst;
    if (!conv2d_geom(p, n_p, &T, &W, &cin, &kh, &kw, &To, &Wo, &vst)) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    const int64_t cout = G("cout"), grp = GD("groups", 1);
    if (grp <= 0 || cin % grp) return RAD_E_UNSUPPORTED;
    Opd o;
    o.t(D, { T, W * cin });                                   /* x */
    if (G("t_last")) o.t(D, { cout, cin / grp, kw, kh });     /* w, time last */
    else             o.t(D, { cout, cin / grp, kh, kw });     /* w */
    return o.cu(1).idx({ T * vst }, 2).t(D, { To, Wo * cout }).t(D, { cout })
        .finish("conv2d", operand, out);
}

SHAPE_FN(conv2d_unfold) {
    int64_t T, W, cin, kh, kw, To, Wo, vst;
    if (!conv2d_geom(p, n_p, &T, &W, &cin, &kh, &kw, &To, &Wo, &vst)) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    return Opd().t(D, { T, W * cin }).cu(1).idx({ T * vst }, 2).t(D, { To * Wo, cin * kh * kw })
        .finish("conv2d_unfold", operand, out);
}

SHAPE_FN(conv1d_dw) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = G("M"), C = G("n"), K = G("k"), cdiv = GD("cu_div", 1), dil = GD("dil", 1);
    if (M <= 0 || cdiv <= 0 || dil <= 0 || M % cdiv) return RAD_E_UNSUPPORTED;
    Opd o;
    o.t(D, { M / cdiv, C }).t(D, { C, 1, K }).cu(1).t(D, { M / cdiv, C });
    return o.skip().finish("conv1d_dw", operand, out);
}

SHAPE_FN(rel_sinusoid) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = G("M"), n = G("n");
    return Opd().t(D, { M, n }).finish("rel_sinusoid", operand, out);
}

SHAPE_FN(seg_sinusoid) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = G("M"), n = G("n");
    if (GD("cu_div", 1) != 1) return RAD_E_UNSUPPORTED;
    return Opd().cu(1).t(D, { M, n }).finish("seg_sinusoid", operand, out);
}

SHAPE_FN(attn_local_rel) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = G("M"), hd = G("head_dim"), H = G("n_head"), L = G("left");
    const int64_t cdiv = GD("cu_div", 1);
    if (M <= 0 || cdiv <= 0 || M % cdiv || L < 0) return RAD_E_UNSUPPORTED;
    const int64_t T = M / cdiv;
    return Opd().t(D, { T, H * hd }).t(D, { T, H * hd }).t(D, { T, H * hd })
        .t(D, { L + 1, H * hd }).t(D, { hd }).cu(1)
        .t(D, { T, H * hd }).finish("attn_local_rel", operand, out);
}

SHAPE_ALIAS(swiglu_clamped, silu_mul)
static int router_bias_topk_shape(const RadParam* p, int n_p, int operand, const char* op,
                                  bool grouped, RadOpdDesc* out) {
    const int64_t M = G("M"), ne = G("n_expert"), k = G("top_k");
    if (M < 1 || ne < 1 || ne > 512 || k < 1 || k > ne) return RAD_E_UNSUPPORTED;
    if (grouped) {
        const int64_t ng = G("n_group"), kg = G("topk_group");
        if (ng < 1 || ne % ng || ne / ng < 2 || kg < 1 || kg > ng || k > kg * (ne / ng))
            return RAD_E_UNSUPPORTED;
    }
    const uint32_t D = act_dt(p, n_p);
    return Opd().t(D, { M, ne }).f32({ ne }).idx({ M, k }, ne).t(D, { M, k })
        .finish(op, operand, out);
}
SHAPE_FN(router_sigmoid_topk) {
    return router_bias_topk_shape(p, n_p, operand, "router_sigmoid_topk", false, out);
}
SHAPE_FN(router_ernie_topk) {
    const int64_t M = G("M"), ne = G("n_expert"), k = G("top_k");
    if (M < 1 || ne < 1 || ne > 512 || k < 1 || k > ne) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    return Opd().t(D, { M, 2 * ne }).f32({ ne }).f32({ ne })
        .idx({ M, k }, ne).t(D, { M, k }).finish("router_ernie_topk", operand, out);
}
SHAPE_ALIAS(swiglu_step, silu_mul)
SHAPE_ALIAS(swiglu_oss, silu_mul)
SHAPE_FN(moe_bias_add) {
    const int64_t M = gi(p, n_p, "M", 0), N = gi(p, n_p, "N", 0),
                  ne = gi(p, n_p, "n_expert", 0), k = gi(p, n_p, "top_k", 0);
    if (M < 1 || N < 1 || ne < 1 || k < 1) return RAD_E_UNSUPPORTED;
    return Opd().t(act_dt(p, n_p), { M * k, N }).f32({ ne, N })
        .t_idx({ ne + 1 }, M * k + 1, -1, (uint32_t)RAD_OPD_F_IDX_PREFIX)
        .finish("moe_bias_add", operand, out);
}
SHAPE_FN(router_sigmoid_group_topk) {
    return router_bias_topk_shape(p, n_p, operand, "router_sigmoid_group_topk", true, out);
}
SHAPE_ALIAS(router_scored_topk, router_sigmoid_topk)
SHAPE_FN(mla_project) {
    const int64_t M = G("M"), h = G("heads"), d = G("head_dim"), l = G("latent_dim");
    const char* mode = gs(p, n_p, "mode");
    const bool absorb = mode && !std::strcmp(mode, "absorb"),
               expand = mode && !std::strcmp(mode, "expand");
    const int64_t ws = GD("w_stride", 2 * d), wo = GD("w_offset", expand ? d : 0);
    if (M < 1 || h < 1 || d < 1 || l < 1 || ws < d || wo < 0 || wo + d > ws ||
        (!absorb && !expand))
        return RAD_E_UNSUPPORTED;
    return Opd().bf16({ M, h, absorb ? d : l }).bf16({ h * ws, l })
        .bf16({ M, h, absorb ? l : d }).finish("mla_project", operand, out);
}
SHAPE_FN(dsa_index_store) {
    const int64_t M = G("M"), n = G("n"), bs = G("block_size");
    if (M < 1 || n < 4 || (n % 4) != 0 || bs < 1) return RAD_E_UNSUPPORTED;
    const int64_t pages = (M + bs - 1) / bs + 2;
    return Opd().fp8({ M, n }).f32({ M }).idx_u({ M }, pages * bs)
        .u8({ pages, 1, bs, n + 4 }).skip(4).finish("dsa_index_store", operand, out);
}
SHAPE_FN(dsa_token_score) {
    const int64_t M = G("M"), n = G("n"), H = G("heads");
    const int64_t win = G("window"), bs = G("block_size"), S = G("seqs");
    if (M < 1 || n < 4 || (n % 4) != 0 || H < 1 || H > 64 || win < 0 || bs < 1 || S < 1)
        return RAD_E_UNSUPPORTED;
    const int64_t ctx = std::max<int64_t>(M, win + bs + 16);
    const int64_t blocks = (ctx + bs - 1) / bs, cols = blocks * bs,
                  pages = std::max<int64_t>(1, S * blocks);
    Opd o;
    o.fp8({ M, H, n }).sig({ M, H })
     .f32({ M, H }).u8({ pages, 1, bs, n + 4 }).idx({ S, blocks }, pages)
     .idx({ M }, cols).t_idx({ S + 1 }, M, -1, (uint32_t)RAD_OPD_F_IDX_CU).f32({ M, cols });
    return o.skip().finish("dsa_token_score", operand, out);
}
SHAPE_FN(dsa_token_select) {
    const int64_t M = G("M"), topk = G("topk");
    const int64_t win = G("window"), bs = G("block_size"), S = G("seqs");
    if (M < 1 || topk < 1 || win < 0 || bs < 1 || S < 1) return RAD_E_UNSUPPORTED;
    const int64_t ctx = std::max<int64_t>(M, topk + win + bs);
    const int64_t blocks = (ctx + bs - 1) / bs, cols = blocks * bs,
                  pages = std::max<int64_t>(1, S * blocks);
    return Opd().f32({ M, cols }).idx({ S, blocks }, pages)
        .idx({ M }, cols).t_idx({ S + 1 }, M, -1, (uint32_t)RAD_OPD_F_IDX_CU)
        .i32({ M, topk + win }).i32({ M }).finish("dsa_token_select", operand, out);
}
SHAPE_FN(mla_attn_sparse) {
    const uint32_t DT = act_dt(p, n_p);
    const char* kv_s  = gs(p, n_p, "kv_dtype");
    const uint32_t KV = (kv_s && *kv_s) ? dt_parse(kv_s) : DT;
    const int64_t M = G("M"), h = G("heads"),
                  L = G("latent_dim"), R = G("rope_dim"),
                  bs = G("block_size");
    if (KV == (uint32_t)RAD_DT_INVALID || M < 1 || h < 1 || L < 1 || R < 0 || bs < 1 ||
        (KV == (uint32_t)RAD_I8 && (L + R) % 2 != 0))
        return RAD_E_UNSUPPORTED;
    const int64_t max_sel = std::max<int64_t>(16, bs * 2);
    const int64_t pages = std::max<int64_t>(2, (max_sel + bs - 1) / bs + 1);
    Opd o;
    o.t(DT, { M, h, L });
    if (R > 0) o.t(DT, { M, h, R });
    else o.skip();
    o.t(KV, { pages, 1, bs, L + R + (KV == (uint32_t)RAD_I8 ? 4 : 0) }).idx({ M, max_sel }, pages * bs)
     .idx_c({ M }, max_sel).f32({ h }).t(DT, { M, h, L });
    return o.finish("mla_attn_sparse", operand, out);
}
/* NemoChonk's sparse attention (ref_sdsa.cpp). dsa_quant's rows are one head of the indexer. */
SHAPE_FN(dsa_quant) {
    const int64_t M = G("M"), n = G("n");
    if (M < 1 || n < 1 || n > 4096) return RAD_E_UNSUPPORTED;
    return Opd().bf16({ M, n }).fp8({ M, n }).f32({ M, 1 }).finish("dsa_quant", operand, out);
}
/* The drawn slots are unique and in range: the cache is INOUT, so two rows to one slot would make
 * the result depend on the order of the writes. */
SHAPE_FN(kv_store_fp8ds) {
    const uint32_t DT = act_dt(p, n_p);
    const int64_t M = G("M"), D = G("head_dim"), bs = G("block_size");
    if (M < 1 || D < 128 || D % 128 || bs < 1) return RAD_E_UNSUPPORTED;
    const int64_t pages = (M + bs - 1) / bs + 2;
    return Opd().t(DT, { M, D }).t(DT, { M, D }).idx_u({ M }, pages * bs)
        .u8({ pages, 1, bs, 2 * D + 8 * D / 128 }).finish("kv_store_fp8ds", operand, out);
}
/* A drawn U8 cache would hold arbitrary scale bits, so only the wide caches are described; the
 * FP8 row is checked by hand (tests/ref_test.cpp, libavx/avx_check_hand.cpp). */
SHAPE_FN(mqa_attn_sparse) {
    const uint32_t DT = act_dt(p, n_p);
    const char* kv_s  = gs(p, n_p, "kv_dtype");
    if (kv_s && !std::strcmp(kv_s, "fp8_ds")) return RAD_E_UNSUPPORTED;
    const uint32_t KV = (kv_s && *kv_s) ? dt_parse(kv_s) : DT;
    const int64_t M = G("M"), h = G("heads"), D = G("head_dim"), bs = G("block_size");
    if (KV == (uint32_t)RAD_DT_INVALID || M < 1 || h < 1 || D < 1 || bs < 1)
        return RAD_E_UNSUPPORTED;
    const int64_t max_sel = std::max<int64_t>(16, bs * 2);
    const int64_t pages = std::max<int64_t>(2, (max_sel + bs - 1) / bs + 1);
    return Opd().t(DT, { M, h, D }).t(KV, { pages, 1, bs, 2 * D })
        .idx({ M, max_sel }, pages * bs).idx_c({ M }, max_sel).t(DT, { M, h, D })
        .skip(2).finish("mqa_attn_sparse", operand, out);
}
SHAPE_FN(dsa_query) {
    const int64_t M = G("M"), n = G("n");
    if (M < 1 || n < 1 || n > 256 || (n & (n - 1))) return RAD_E_UNSUPPORTED;
    return Opd().bf16({ M, n }).fp8({ M, n }).f32({ M, 1 }).finish("dsa_query", operand, out);
}
SHAPE_FN(dsa_pool) {
    const int64_t M = G("M"), n = G("n"), ratio = G("ratio");
    if (M < 1 || n < 1 || n > 256 || (n & (n - 1)) || ratio < 2 || ratio > 16)
        return RAD_E_UNSUPPORTED;
    Opd o;
    o.bf16({ M * ratio, 2 * n }).f32({ ratio, n }).fp8({ M, n }).f32({ M, 1 });
    return o.skip(2).finish("dsa_pool", operand, out);
}
SHAPE_FN(dsa_score) {
    const int64_t M = G("M"), n = G("n"), H = G("heads");
    const int64_t B = G("blocks"), S = G("seqs"), pages = S * B;
    if (M < 1 || n < 1 || H < 1 || H > 64 || B < 1 || S < 1 || S > M) return RAD_E_UNSUPPORTED;
    Opd o;
    o.fp8({ M, H, n }).sig({ M, H }).f32({ M, H }).fp8({ pages, n })
     .sig({ pages }).idx({ S, B }, pages)
     .t_idx({ S + 1 }, M, -1, RAD_OPD_F_IDX_CU).idx_c({ S }, B).f32({ M, B });
    return o.skip().finish("dsa_score", operand, out);
}
SHAPE_FN(mla_attn) {
    const int64_t M = G("M"), D = G("latent_dim"), H = G("heads");
    const int64_t B = G("blocks"), bs = G("block_size"), pages = std::max((int64_t)2, B * M);
    if (M < 1 || D < 1 || D > 2048 || H < 1 || B < 1 || bs < 1) return RAD_E_UNSUPPORTED;
    const uint32_t dtype = act_dt(p, n_p);
    /* An i8 latent has D codes followed by the two halves' f16 scales (four bytes). */
    const char* kvs = gs(p, n_p, "kv_dtype");
    const uint32_t kv = kvs && dt_parse(kvs) != (uint32_t)RAD_DT_INVALID ? dt_parse(kvs) : dtype;
    const int bits = rad_kvr_bits(kv);
    if (bits && (D % 2 || !rad_kv_i4r_hd_ok(D / 2))) return RAD_E_UNSUPPORTED;
    if (kv == (uint32_t)RAD_I8 && D % 2) return RAD_E_UNSUPPORTED;
    const int64_t row = bits ? (D / 2) * bits / 4 + 4 : D + (kv == (uint32_t)RAD_I8 ? 4 : 0);
    return Opd().t(dtype, { M, H, D }).t(kv, { pages, 1, bs, row })
        .idx({ M, B }, pages).idx_c({ M }, B * bs).t(dtype, { M, H, D })
        .finish("mla_attn", operand, out);
}
/* One sequence whose context is its query (a prefill chunk), as attn_paged describes itself; a
 * harness passes `ctx` for a deeper history. */
SHAPE_FN(mla_attn_paged) {
    const int64_t M = G("M"), L = G("latent_dim"),
                  R = G("rope_dim"), H = G("heads"),
                  bs = G("block_size");
    if (M < 1 || L < 1 || L > 2048 || R < 1 || H < 1 || bs < 1) return RAD_E_UNSUPPORTED;
    int64_t ctx = G("ctx");
    if (ctx < M) ctx = M;
    const int64_t blocks = (ctx + bs - 1) / bs;
    const uint32_t dtype = act_dt(p, n_p);
    Opd o;
    o.t(dtype, { M, H, L }).t(dtype, { M, H, R }).t(dtype, { blocks, 1, bs, L + R })
     .idx({ 1, blocks }, blocks).idx_c({ 1 }, ctx).t_idx({ 2 }, M, -1, (uint32_t)RAD_OPD_F_IDX_CU);
    return o.skip().t(dtype, { M, H, L }).finish("mla_attn_paged", operand, out);
}
DEF_GATED_MUL(silu_mul)
DEF_GATED_MUL(situ_mul)
DEF_GATED_MUL(gelu_mul)
DEF_UNARY(gelu)
DEF_UNARY(silu)
DEF_UNARY(sigmoid)

SHAPE_ALIAS(fill, rel_sinusoid)

DEF_UNARY(logit_softcap)
SHAPE_FN(multimax) {
    const int64_t M = G("M"), n = G("n");
    if (M <= 0 || n <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    return Opd().t(D, { M, n }).f32({ 4 }).f32({ 4 })
        .t(D, { M, n }).finish("multimax", operand, out);
}
SHAPE_FN(scale) {
    const int64_t M = G("M"), n = G("n");
    if (M <= 0 || n <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    return Opd().t(D, { M, n }).t(D, { 1 }).t(D, { M, n }).finish("scale", operand, out);
}
DEF_UNARY(softmax)

SHAPE_FN(gather_rows) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = G("M"), n = G("n");
    Opd o;
    /* The source is 4x the gathered height so the gather is not the identity (which would pass
     * while broken); `idx` draws over those 4M rows. */
    return o.t(D, { 4 * M, n }).idx({ M }, 0).t(D, { M, n }).finish("gather_rows", operand, out);
}


/* scatter_rows. The destination is 4x the scattered height: onto exactly M rows a scatter is a
 * permutation, which a kernel ignoring `idx` could pass. Unnamed rows must come back unchanged. */
SHAPE_FN(scatter_rows) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = G("M"), n = G("n");
    return Opd().t(D, { M, n }).idx_u({ M }, 4 * M).t(D, { 4 * M, n })
        .finish("scatter_rows", operand, out);
}
/* PLE's gate. `v` is the one narrow operand (n wide against hc*n): a single value row gated
 * differently into each of the hc streams. */
SHAPE_FN(ple_gate) {
    const uint32_t D  = act_dt(p, n_p);
    const int64_t M   = G("M"), n = G("n"), hc = G("hc"), hn  = hc * n;
    Opd o;
    o.t(D, { M, hn }).t(D, { M, hn }).t(D, { M, n });
    /* The three gains are f32 in the container, as hc_read's. */
    o.f32({ hn }).f32({ hn }).f32({ hn }).t(D, { M, hn }).t(D, { M, hn });
    return o.finish("ple_gate", operand, out);
}

/* PLE's dilated convolution, causal_conv1d, and sconv_res: described as a decode step with
 * `num_accepted` present (warm, read at the deepest offset M, one sequence). */
static int ple_conv_shape(const RadParam* p, int n_p, int operand, const char* op,
                          bool dilated, int mid_kind, bool has_bias, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = G("M"), n = G("n"), wid = G("width");
    const int64_t dil = dilated ? GD("dilation", 1) : 1;
    const int64_t heads = mid_kind == 2 ? G("heads") : 0;
    if (M <= 0 || n <= 0 || wid <= 0 || dil <= 0 || heads < 0) return RAD_E_UNSUPPORTED;
    const int64_t S = 1, depth = std::max<int64_t>(1, (wid - 1) * dil - 1 + M);
    Opd o;
    o.t(D, { M, n }).t(D, { n, wid }).t(D, { S, n, depth }).cu(S);
    if (mid_kind == 1) o.t(D, { M, n });
    else if (mid_kind == 2) o.t(D, { M, (heads > 0 ? heads : 1) * wid });
    o.idx_u({ S }, S).idx_c({ S }, 1).idx_c({ S }, M);
    if (has_bias) o.t(D, { n });
    return o.t(D, { M, n }).finish(op, operand, out);
}

SHAPE_FN(ple_conv) { return ple_conv_shape(p, n_p, operand, "ple_conv", true, 1, false, out); }
SHAPE_FN(ple_conv_bias) {
    return ple_conv_shape(p, n_p, operand, "ple_conv_bias", true, 1, true, out);
}
SHAPE_FN(causal_conv1d) {
    return ple_conv_shape(p, n_p, operand, "causal_conv1d", false, 0, false, out);
}
SHAPE_FN(sconv_res) { return ple_conv_shape(p, n_p, operand, "sconv_res", false, 2, false, out); }

/* PLE's n-gram ids. The three i64 weights are not index-like: `mult` is ~10^13, `vocab_sizes` a
 * prime near 2*10^7 and `offsets` its prefix sum. Index-range draws would give a modulo by a small
 * number, landing every id in the first rows of the table.
 *
 * `tok` and `state` are unbounded index operands (a token id is bounded by the vocabulary, which
 * this op never sees); drawing over the whole i32 range also exercises the wrapping multiply. */
SHAPE_FN(ngram_ids) {
    const int64_t M     = G("M"), heads = G("heads"), ngram = G("ngram"), eos   = G("eos");
    const int64_t ctx   = ngram > 0 ? ngram - 1 : 0;
    /* One sequence, a decode step as for ple_conv: `num_accepted` present, a warm window read at
     * the deepest offset, and a state `ctx - 1 + M` deep for the shifted window. */
    const int64_t S = 1, depth = ctx - 1 + M;
    Opd o;
    o.idx({ M }, 0).idx({ S, depth }, 0).cu(S).t((uint32_t)RAD_I64, { ngram });
    /* Not normal draws: the launch refuses `v <= 0 || off[h] < 0`, which a normal cast to i64
     * fails on most heads, and the refusal would look like an unserved geometry.
     *
     * The vocabulary size is a constant eos + 1 (positive, and the vocabulary must contain eos).
     * The offsets are drawn non-negative over [0, heads); they give the heads of one n-gram block,
     * which share `mixed`, different answers. */
    o.t_idx_dt((uint32_t)RAD_I64, { heads }, 0, eos + 1, 0)
     .t_idx_dt((uint32_t)RAD_I64, { heads }, 0, -1, 0).idx_u({ S }, S).idx_c({ S }, 1)
     .idx_c({ S }, M).i32({ M, heads });
    return o.skip().finish("ngram_ids", operand, out);
}

SHAPE_FN(cast) {
    const int64_t M = G("M"), n = G("n");
    /* Operand dtypes come from `from` and `to`; an unparseable spelling falls back to f32, the
     * widest it could mean. */
    uint32_t from = dt_parse(gs(p, n_p, "from"));
    uint32_t to   = dt_parse(gs(p, n_p, "to"));
    if (from == (uint32_t)RAD_DT_INVALID) from = (uint32_t)RAD_F32;
    if (to   == (uint32_t)RAD_DT_INVALID) to   = (uint32_t)RAD_F32;
    return Opd().t(from, { M, n }).t(to,   { M, n }).finish("cast", operand, out);
}

/* ================================================================== quantisation and rotation */

/* `asum` is described whenever `group` divides n, so a case checks the row sums as well. */
SHAPE_FN(quant_act_i8) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = G("M"), n = G("n"), g = G("group");
    Opd o;
    o.t(D, { M, n }).i8({ M, n }).f32({ M, 1 });
    if (g > 0 && n % g == 0)
        o.f32({ n / g, (M + 15) / 16 * 16 });   /* asum, group-major */
    else
        o.skip();
    return o.finish("quant_act_i8", operand, out);
}

SHAPE_FN(quant_act_i8g) { return quant_act_g_shape(p, n_p, operand, "quant_act_i8g", (uint32_t)RAD_I8, out); }

SHAPE_FN(quant_act_fp8) { return quant_act_g_shape(p, n_p, operand, "quant_act_fp8", (uint32_t)RAD_F8E4M3, out); }

SHAPE_FN(quant_cols_fp8) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = G("M"), n = G("n");
    return Opd().t(D, { M, n }).fp8({ M, n }).f32({ n }).finish("quant_cols_fp8", operand, out);
}

/* `n` is K on both axes of the accumulator: h is [n, n], not [M, n]. */
SHAPE_FN(gram_accum) {
    const int64_t M = G("M"), n = G("n");
    const char* dt = gs(p, n_p, "dtype");
    Opd o;
    if (dt && std::strcmp(dt, "bf16") == 0) {
        o.bf16({ M, n }).skip();
    } else {
        const int64_t ng = scale_groups(n, G("group"));
        o.fp8({ M, n }).f32({ M, ng });
    }
    return o.f32({ n, n }).finish("gram_accum", operand, out);
}

/* quant_act_i8g's extents: the rotation changes the values, not the shapes. */
SHAPE_FN(had_quant_act_i8g) { return quant_act_g_shape(p, n_p, operand, "had_quant_act_i8g", (uint32_t)RAD_I8, out); }

/* The int8 rotated forms: `group` is the Walsh-Hadamard rotation width (libr4d's `had`) and the
 * scale is one per row, carrying the 1/sqrt(group) normalisation (ref_quant.cpp). Describing it as
 * [M, n/group] would leave the tail of every scale buffer unwritten by both sides, comparing two
 * zero fills. */

SHAPE_FN(had_quant_act_i8) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = G("M"), n = G("n");
    return Opd().t(D, { M, n }).i8({ M, n }).f32({ M, 1 }).finish("had_quant_act_i8", operand, out);
}

SHAPE_FN(had_rotate) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = G("M"), n = G("n"), blk = G("block");
    if (M <= 0 || n <= 0 || blk < 2 || (blk & (blk - 1)) || n % blk) return RAD_E_UNSUPPORTED;
    return Opd().t(D, { M, n }).i8({ 1, n }).t(D, { M, n }).finish("had_rotate", operand, out);
}

SHAPE_FN(rmsnorm_had_quant_i8) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = G("M"), n = G("n");
    Opd o;
    o.t(D, { M, n });                       /* x */
    /* `residual` passed, so the fused_add_rms_norm rounding (the norm reads the narrowed sum
     * written back through the INOUT operand) is exercised. */
    o.t(D, { M, n }).t(D, { n }).i8({ M, n }).f32({ M, 1 });
    /* `out_bf16` (post-norm, pre-rotation) is written by both plugins when present, so
     * described. */
    return o.t(D, { M, n }).finish("rmsnorm_had_quant_i8", operand, out);
}

SHAPE_FN(gated_had_quant_i8) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = G("M"), n = G("n");
    Opd o;
    /* The packed form the MLP issues: `b` absent, `a` [M, 2n] with the gate first. */
    return o.t(D, { M, 2 * n }).skip().i8({ M, n }).f32({ M, 1 })
        .finish("gated_had_quant_i8", operand, out);
}

SHAPE_FN(dequant) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = G("M"), n = G("n"), ng = scale_groups(n, G("group"));
    return Opd().i8({ M, n }).f32({ M, ng }).t(D, { M, n }).finish("dequant", operand, out);
}

SHAPE_FN(dequant_w4) {
    const int64_t N = G("N"), K = G("K"), group = GD("group", 128);
    if (N < 1 || K < 1 || N % 16 || K % 64 || group < 1 || K % group) return RAD_E_UNSUPPORTED;
    return Opd().t(RAD_I4,  { N * K }).f32({ N * K / group }).bf16({ N, K })
        .finish("dequant_w4", operand, out);
}

/* ================================================================== gemm */

SHAPE_FN(gemm_nt_f32) {
    const int64_t M = G("M"), N = G("N"), K = G("K");
    if (M < 1 || N < 1 || K < 1) return RAD_E_UNSUPPORTED;
    const char* wd = gs(p, n_p, "w_dtype");
    uint32_t wdt = RAD_F32;
    if (wd) {
        if (!std::strcmp(wd, "bf16")) wdt = RAD_BF16;
        else if (std::strcmp(wd, "f32")) return RAD_E_UNSUPPORTED;
    }
    return Opd().bf16({ M, K }).t(wdt, { N, K }).f32({ M, N }).finish("gemm_nt_f32", operand, out);
}
SHAPE_FN(gemm_nt) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = G("M"), N = G("N"), K = G("K");
    return Opd().t(D, { M, K }).t(D, { N, K }).t(D, { M, N }).finish("gemm_nt", operand, out);
}

SHAPE_FN(gemm_nt_multi) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = G("M"), K = G("K"), N0 = G("N0"), N1 = G("N1"), N2 = G("N2");
    if (M < 1 || K < 1 || N0 < 1) return RAD_E_UNSUPPORTED;
    const int n = N1 < 1 ? 1 : N2 < 1 ? 2 : 3;
    const int64_t S[3] = { G("src0"), G("src1"), G("src2") };
    Opd o;
    o.t(D, { M, K }).t(D, { N0, K });
    if (n > 1) o.t(D, { N1, K }); else o.skip();
    if (n > 2) o.t(D, { N2, K }); else o.skip();
    o.t(D, { M, N0 });
    if (n > 1) o.t(D, { M, N1 }); else o.skip();
    if (n > 2) o.t(D, { M, N2 }); else o.skip();
    bool second = false;
    for (int i = 0; i < n; ++i) second = second || S[i] == 1;
    if (second) o.t(D, { M, K }); else o.skip();
    return o.finish("gemm_nt_multi", operand, out);
}

SHAPE_FN(gemm_nt_bias) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = G("M"), N = G("N"), K = G("K");
    Opd o;
    o.t(D, { M, K }).t(D, { N, K }).t(D, { N });
    /* `res` is optional but passed, to cover the residual epilogue. */
    return o.t(D, { M, N }).t(D, { M, N }).finish("gemm_nt_bias", operand, out);
}

/* Block-scaled fp8, the symmetric int4 and int8 weights against quant_act_i8's activation, the
 * int8 trunk (`i8a8`) and OCP-MXFP4 (`mxfp4a8`). The zero-point grids (`w2a8`, `w4a8_asym`,
 * `w4a16_asym`, `w5a16`, `w4a8i8_asym`, `w5a8i8`) read their scale and zero joined in one operand
 * (ref_planes.h), which a description cannot state; they and any other format are declined rather
 * than guessed.
 *
 * The fp8 grid is stated by the checkpoint: E4M3 [N][K] against a bf16 [ceil(N/128)][ceil(K/128)]
 * plane, `group` carrying the 128. w4a8 and w8a8 are the affine encoding's two planes, codes and
 * an f16 scale per (row, `group` of K), against int8 codes in the step order with one f32 scale a
 * row. `a_sum` (asymmetric grids) is absent, and so is `b_ref` except at mxfp4a8. Activation
 * scales are drawn in (0, 1): a quantiser's are never negative, and an MXFP4 kernel treats a
 * block whose scale is not positive as empty (docs/OPS.md). */
static int gemm_q_shape(const RadParam* p, int n_p, int operand, bool bias, RadOpdDesc* out) {
    const int64_t M = G("M"), N = G("N"), K = G("K"), group = G("group");
    const char* q = gs(p, n_p, "dtype");
    auto is = [&](const char* s) { return q && std::strcmp(q, s) == 0; };
    const bool f32s = is("fp8a8f32");
    const bool a8 = is("fp8a8") || f32s, a16 = is("fp8a16"), w4 = is("w4a8"), w8 = is("w8a8");
    /* i8a8h is i8a8's operands; its rotation is in the values. */
    const bool i8 = is("i8a8") || is("i8a8h"), mx = is("mxfp4a8");
    if ((!a8 && !a16 && !w4 && !w8 && !i8 && !mx) || N <= 0 || K <= 0 || group <= 0)
        return RAD_E_UNSUPPORTED;
    /* Neither has a bias form in any architecture. */
    if (bias && (i8 || mx)) return RAD_E_UNSUPPORTED;
    /* The bias form requires `a_scale`, so the fp8a16 reading (bf16 activation, no scale) cannot
     * be expressed there. */
    if (bias && a16) return RAD_E_UNSUPPORTED;

    const int64_t kb = (K + group - 1) / group;
    const int64_t nb = (N + group - 1) / group;
    Opd o;
    if (i8 || mx) {
        /* i8a8: quant_act_i8g's row-major codes and f32 scale per (row, `group` of K) against int8
         * codes with a bf16 scale per (row, `group` of K). mxfp4a8: quant_act_fp8's pair at 128
         * against e2m1 codes with an E8M0 exponent per (row, `group` = 32 of K); `b_ref` is the
         * same exponent plane, which an mxfp4 kernel reduces to a per-row reference at load. */
        const int64_t akb = mx ? (K + 127) / 128 : kb;
        o.t((uint32_t)(mx ? RAD_F8E4M3 : RAD_I8), { M, K }).sig({ M, akb })
         .t((uint32_t)(mx ? RAD_FP4E2M1 : RAD_I8), { N, K })
         .t((uint32_t)(mx ? RAD_E8M0 : RAD_BF16), { N, kb }).bf16({ M, N });
        o.skip();                                                      /* a_sum */
        if (mx) o.t((uint32_t)RAD_E8M0, { N, kb });                    /* b_ref */
        else    o.skip();
        return o.finish("gemm_nt_q", operand, out);
    }
    if (w4 || w8) {
        o.i8({ M, K }).sig({ M, 1 })
         .t((uint32_t)(w4 ? RAD_I4 : RAD_I8), { N, K }).t((uint32_t)RAD_F16, { N, kb });
    } else {
        if (a8) {
            o.fp8({ M, K }).sig({ M, kb });
        } else {
            o.bf16({ M, K }).skip();
        }
        o.fp8({ N, K });        /* b -- the checkpoint's own bytes */
        /* b_scale -- weight_scale_inv, per 128x128; f32 at fp8a8f32 */
        o.t(f32s ? (uint32_t)RAD_F32 : (uint32_t)RAD_BF16, { nb, kb });
    }
    if (bias) {
        return o.bf16({ N }).bf16({ M, N }).finish("gemm_nt_q_bias", operand, out);
    }
    return o.bf16({ M, N }).skip(2).finish("gemm_nt_q", operand, out);
}

SHAPE_FN(gemm_nt_q) { return gemm_q_shape(p, n_p, operand, false, out); }
SHAPE_FN(gemm_nt_q_bias) { return gemm_q_shape(p, n_p, operand, true, out); }

/* Runtime LoRA. `slot` is drawn in [0, S], S itself being a base row one past the pool, so a cold
 * draw covers the rows neither op may touch as well as the adapter rows. A draw never yields -1,
 * the other spelling of a base row, which is a hand case (tests/lora_ops_test.cpp, ref_test). A
 * single row is drawn in [0, S): a one-row call whose row drew S would write nothing, which
 * rad-avx-check refuses as vacuous. The scale stream exists only beside a coded activation; a float
 * `a` is read as it stands, as gemm_nt_q's fp8a16 form reads it. `group` defaults to 128, the
 * block every block-scaled checkpoint and quantiser here uses, when the geometry states none. */
SHAPE_FN(lora_shrink) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = G("M"), K = G("K"), R = G("R"), S = G("S");
    int64_t group = G("group");
    const bool coded = D == (uint32_t)RAD_F8E4M3 || D == (uint32_t)RAD_F8E5M2 ||
                       D == (uint32_t)RAD_I8;
    if (coded && group <= 0) group = 128;
    Opd o;
    o.t(D, { M, K });                                           /* a */
    if (coded) o.f32({ M, (K + group - 1) / group });   /* a_scale */
    else o.skip();                                              /* a_scale */
    o.idx({ M }, M > 1 ? S + 1 : S).bf16({ S, R, K }).f32({ M, R }).skip();
    return o.finish("lora_shrink", operand, out);
}

SHAPE_FN(lora_expand) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = G("M"), N = G("N"), R = G("R"), S = G("S");
    return Opd().f32({ M, R }).idx({ M }, M > 1 ? S + 1 : S)
        .bf16({ S, N, R }).f32({ S, N }).t(D, { M, N }).finish("lora_expand", operand, out);
}

SHAPE_ALIAS(lora_expand_mm, lora_expand)

/* ================================================================== attention
 *
 * The paged layout (ref_ops.h):
 *
 *     kv_cache[num_blocks, kv_heads, block_size, 2 * head_dim]   K first, V second in a slot
 *
 * The block count and context length are this description's choice; any cache large enough for
 * the indices will do. */

static int ref_attn_paged_shape_impl(const RadParam* p, int n_p, int operand, RadOpdDesc* out,
                                     const char* op_name) {
    /* `q_len` is the ranged parameter, a query length (one row at decode, thousands in a prefill
     * chunk; different kernels, docs/OPS.md). */
    const int64_t M   = G("q_len"), hd  = G("head_dim"), bs  = GD("block_size", 16);
    const int64_t gqa = GD("gqa", 1), nh  = GD("n_head", gqa);
    if (M <= 0 || hd <= 0 || bs <= 0 || gqa <= 0 || nh <= 0 || nh % gqa) return RAD_E_UNSUPPORTED;
    const int64_t kvh = nh / gqa;

    /* Context depth, not the query length. By default one sequence whose context is exactly its
     * query (a prefill chunk's case), which never exercises deep paging, KV splits or sliding
     * windows. A harness sweeping depth passes `ctx` (no op declares it; kernels read the context
     * from `seqused`). It is at least the query length, or causal attention would read a
     * nonexistent prefix. */
    const int64_t S = 1;
    int64_t ctx = G("ctx");
    if (ctx < M) ctx = M;
    const int64_t max_blocks = (ctx + bs - 1) / bs;

    /* `q_dtype` and `kv_dtype` are read separately: the engine issues int8 caches beside bf16
     * queries. The int8 cache is its codes and then each row's two f16 scales, 2 * hd + 4 bytes,
     * and RAD_FILL_KV_SCALES makes those scales real ones; drawn as codes they would be arbitrary
     * bit patterns. The rotated int4 / int6 caches are not described yet: their codes are packed
     * planes no drawer writes (the hand cases build one). */
    const uint32_t Q  = act_dt(p, n_p);
    const uint32_t kv = dt_parse(gs(p, n_p, "kv_dtype"));
    const uint32_t KV = kv == (uint32_t)RAD_DT_INVALID ? Q : kv;
    if (KV == (uint32_t)RAD_I4R || KV == (uint32_t)RAD_I6R) return RAD_E_UNSUPPORTED;

    Opd o;
    o.t(Q,  { S * M, nh, hd });
    if (KV == (uint32_t)RAD_I8)
        o.t_fill(KV, { max_blocks, kvh, bs, 2 * hd + 4 }, (uint32_t)RAD_FILL_KV_SCALES, 0);
    else
        o.t(KV, { max_blocks, kvh, bs, 2 * hd });
    o.idx({ S, max_blocks }, max_blocks);
    /* A constant, not a draw (see the file header). */
    o.idx_c({ S }, ctx).skip(2);
    /* `cu_seqlens` absent: the rectangular reading, the only one at one sequence. Present, it
     * would have to agree with a tool's `M` rather than this description's. */
    return o.skip().t(Q,  { S * M, nh, hd }).finish(op_name, operand, out);
}

SHAPE_FN(attn_paged) { return ref_attn_paged_shape_impl(p, n_p, operand, out, "attn_paged"); }
SHAPE_ALIAS(attn_paged_anchor_window, attn_paged)

/* attn_paged's operands and its tree's parents, each row an ordinary causal one (-2): a drawn
 * plane would name parents that are not a tree. */
SHAPE_FN(attn_paged_tree) {
    if (operand < 8) return ref_attn_paged_shape(p, n_p, operand, out);
    const int64_t M = G("q_len");
    if (M <= 0) return RAD_E_UNSUPPORTED;
    Opd o;
    for (int i = 0; i < 8; ++i) o.skip();
    return o.idx_c({ M }, -2).finish("attn_paged_tree", operand, out);
}

/* attn_paged's operands with the sinks before `out`: a learned logit a query head. */
SHAPE_FN(attn_paged_sink) {
    if (operand < 7) return ref_attn_paged_shape(p, n_p, operand, out);
    if (operand == 8) return ref_attn_paged_shape(p, n_p, 7, out);
    if (operand != 7 || !out) return RAD_E_SHAPE;
    const int64_t nh = GD("n_head", GD("gqa", 1));
    return Opd().skip(7).f32({ nh }).skip().finish("attn_paged_sink", operand, out);
}

/* attn_paged's operands, then r [M, n_head, d_rel] at q's dtype, rel_proj [d_rel, extent] f32 and
 * sinks [M, n_head] f32 (one per query row and head), then out. A single sequence, as
 * attn_paged. */
SHAPE_FN(attn_paged_rel) {
    if (operand < 7) return ref_attn_paged_shape(p, n_p, operand, out);
    if (operand == 10) return ref_attn_paged_shape(p, n_p, 7, out);
    if (operand > 9 || !out) return RAD_E_SHAPE;
    const int64_t M = G("q_len"), nh = GD("n_head", GD("gqa", 1));
    const int64_t dr = G("d_rel"), ext = G("extent");
    if (M <= 0 || nh <= 0 || dr <= 0 || ext <= 0) return RAD_E_UNSUPPORTED;
    RadOpdDesc qd;
    const int rc = ref_attn_paged_shape(p, n_p, 0, &qd);
    if (rc != RAD_OK) return rc;
    return Opd().skip(7).t(qd.dtype, { M, nh, dr }).f32({ dr, ext }).f32({ M, nh }).skip()
        .finish("attn_paged_rel", operand, out);
}

static int attn_dense_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out,
                            bool reference) {
    const int64_t M   = G("M"), hd  = G("head_dim"), gqa = GD("gqa", 1);
    if (M <= 0 || hd <= 0 || gqa <= 0) return RAD_E_UNSUPPORTED;
    /* A segment read in units finer than the rows has no [0, ..., T] description. */
    if (GD("cu_div", 1) != 1) return RAD_E_UNSUPPORTED;
    /* The head count is not in the schema (`gqa` is a ratio; the count is read off `q`), so this
     * picks `gqa` query heads over one KV head, the smallest geometry exercising the grouping. */
    const int64_t nh = gqa, kvh = 1;
    const uint32_t D = act_dt(p, n_p);
    const int64_t msl = GD("max_seqlen", 0);
    int64_t S = n_seq_of(p, n_p);
    if (msl > 0) S = std::max<int64_t>(S, (M + msl - 1) / msl);

    Opd o;
    o.t(D, { M, nh, hd }).t(D, { M, kvh, hd }).t(D, { M, kvh, hd });
    /* [0, ..., T], the batch's shape, not a draw. */
    o.cu(S).t(D, { M, nh, hd });
    if (reference) {
        o.cu(3 * S ).f32({S});
    }
    return o.finish(reference ? "attn_dense_ref" : "attn_dense", operand, out);
}

SHAPE_FN(attn_dense) { return attn_dense_shape(p, n_p, operand, out, false); }

SHAPE_FN(attn_dense_ref) { return attn_dense_shape(p, n_p, operand, out, true); }

/* q, k, v [M, n_head head_dim], the cos | sin plane [M, rot] with positions drawn from [0, M),
 * [0, ..., T] in segments of at most max_seqlen rows, out. */
SHAPE_FN(attn_dense_rope) {
    const int64_t M = G("M"), nh = G("n_head"), hd = G("head_dim"), rot = G("rot");
    const int64_t msl = G("max_seqlen");
    if (M <= 0 || nh < 1 || hd < 2 || rot < 2 || (rot & 1) || rot > hd || msl < 1)
        return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    const int64_t S = std::max<int64_t>(n_seq_of(p, n_p), (M + msl - 1) / msl);
    return Opd().t(D, { M, nh * hd }).t(D, { M, nh * hd }).t(D, { M, nh * hd }).f32({ M, rot })
        .idx({ M }, M).cu(S).t(D, { M, nh * hd }).finish("attn_dense_rope", operand, out);
}

SHAPE_FN(attn_cross) {
    const int64_t M   = G("M"), hd  = G("head_dim"), gqa = GD("gqa", 1);
    if (M <= 0 || hd <= 0 || gqa <= 0) return RAD_E_UNSUPPORTED;
    const int64_t nh = gqa, kvh = 1;
    const uint32_t D = act_dt(p, n_p);
    const int64_t msl = GD("max_seqlen", 0);
    int64_t S = n_seq_of(p, n_p);
    if (msl > 0) S = std::max<int64_t>(S, (M + msl - 1) / msl);

    /* As many key rows as query rows, each side bounded by its own [0, ..., T]. */
    return Opd().t(D, { M, nh, hd }).t(D, { M, kvh, hd }).t(D, { M, kvh, hd }).cu(S).cu(S)
        .t(D, { M, nh, hd }).finish("attn_cross", operand, out);
}

SHAPE_FN(table_add) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = G("M"), n = G("n"), L = G("L");
    if (M <= 0 || n <= 0 || L <= 0) return RAD_E_UNSUPPORTED;
    return Opd().t(D, { M, n }).t(D, { L, n }).t(D, { M, L * n }).finish("table_add", operand, out);
}

SHAPE_FN(mix_rows) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = G("M"), n = G("n"), k = G("k");
    if (M <= 0 || n <= 0 || k <= 0) return RAD_E_UNSUPPORTED;
    return Opd().t(D, { M * k, n }).t(D, { k }).t(D, { M, n }).finish("mix_rows", operand, out);
}

SHAPE_FN(chan_stats) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = G("M"), n = G("n");
    if (M <= 0 || n <= 0) return RAD_E_UNSUPPORTED;
    return Opd().t(D, { M, n }).t(D, { n }).t_fill(D, { n }, (uint32_t)RAD_FILL_SIGMOID, 0)
        .t(D, { M, n }).finish("chan_stats", operand, out);
}

/* The SAM tower's attention (ref_sam_attn.cpp): a row of `n_head * head_dim`, one raster
 * grid_h x grid_w segment a cu entry, and the two rel_pos tables. Their length follows the contract
 * in arch/common/rad_block_sam.h: 2*maxdist-1 rows with maxdist the window, or the longer grid axis
 * for a global layer (which is the length a resampled table needs; the op resamples along dim 0
 * either way). */
SHAPE_FN(sam_attn) {
    const int64_t M   = G("M"), hd  = G("head_dim"), nh  = G("n_head"), gh  = G("grid_h");
    const int64_t gw  = G("grid_w"), win = G("window");
    if (M <= 0 || hd <= 0 || nh <= 0 || gh <= 0 || gw <= 0 || win < 0) return RAD_E_UNSUPPORTED;
    /* A shape hook answers "describe this geometry", so an unbuildable one spells E_UNSUPPORTED
     * (the harness convention); the kernels' own launch checks report E_SHAPE for the same
     * inputs. */
    const int64_t W = nh * hd, S = n_seq_of(p, n_p), maxd = win > 0 ? win : (gh > gw ? gh : gw);
    const int64_t tab  = 2 * maxd - 1;
    const uint32_t D = act_dt(p, n_p);

    Opd o;
    o.t(D, { M, W }).t(D, { M, W }).t(D, { M, W });
    /* [0, ..., M], the batch's shape, not a draw. */
    return o.cu(S).t(D, { M, W }).t(D, { tab, hd }).t(D, { tab, hd })
        .finish("sam_attn", operand, out);
}

SHAPE_FN(kv_store) {
    const int64_t M   = G("M"), hd  = G("head_dim"), kvh = G("n_head_kv"), bs  = G("block_size");
    if (M <= 0 || hd <= 0 || kvh <= 0 || bs <= 0) return RAD_E_UNSUPPORTED;
    /* Two blocks of slack so the slot mapping is not a dense prefix and the block index matters. */
    const int64_t nb = (M + bs - 1) / bs + 2;
    /* Only the cache takes `kv_dtype`: k and v are bf16 activations whatever the cache stores
     * (act_dt would fall back on kv_dtype and describe an int8 k). */
    const uint32_t D  = (uint32_t)RAD_BF16;
    const uint32_t kv = dt_parse(gs(p, n_p, "kv_dtype"));
    const uint32_t KV = kv == (uint32_t)RAD_DT_INVALID ? D : kv;

    Opd o;
    o.t(D, { M, kvh, hd }).t(D, { M, kvh, hd });
    /* A scatter destination: distinct (see the file header), over the whole cache in slots. */
    o.idx_u({ M }, nb * bs).t(KV, { nb, kvh, bs, rad_kv_row_elems(KV, hd) });
    return o.finish("kv_store", operand, out);
}

SHAPE_FN(rmsnorm_kv_store) {
    const int64_t M = G("M"), n = G("n"), hd = G("head_dim"), kvh = G("n_head_kv"), bs = G("block_size");
    if (M <= 0 || n <= 0 || hd <= 0 || n != 2 * hd * kvh || kvh <= 0 || bs <= 0)
        return RAD_E_UNSUPPORTED;
    const int64_t nb = (M + bs - 1) / bs + 2;
    const uint32_t D = (uint32_t)RAD_BF16;
    const uint32_t kv = dt_parse(gs(p, n_p, "kv_dtype"));
    const uint32_t KV = kv == (uint32_t)RAD_DT_INVALID ? D : kv;
    return Opd().t(D, { M, n }).f32({ n }).t(D, { M, n })
        .idx_u({ M }, nb * bs).t(KV, { nb, kvh, bs, rad_kv_row_elems(KV, hd) })
        .finish("rmsnorm_kv_store", operand, out);
}

/* The streamed store: kv_store's geometry plus the mirror (one block a row at the ring's pitch)
 * and the residency map. The described call touches one block, resident in slot 0: the draw
 * cannot express an injective map, and two blocks drawing one slot would race on a ring byte.
 * Partly resident maps and mirror-only writes are built by hand in tests/ref_test.cpp and in
 * libavx's hand cases. `M <= block_size` keeps every token on its own position of that block. */
SHAPE_FN(kv_store_streamed) {
    const int64_t M   = G("M"), hd  = G("head_dim"), kvh = G("n_head_kv"), bs  = G("block_size");
    if (M <= 0 || hd <= 0 || kvh <= 0 || bs <= 0 || M > bs) return RAD_E_UNSUPPORTED;
    const char* kv_s = gs(p, n_p, "kv_dtype");
    if (kv_s && !std::strcmp(kv_s, "fp8_ds")) {
        if (kvh != 1 || hd < 128 || hd % 128 != 0) return RAD_E_UNSUPPORTED;
        const int64_t rowe = 2 * hd + 4 * (2 * hd / 128);
        return Opd().bf16({ M, 1, hd }).bf16({ M, 1, hd })
            .idx_u({ M }, bs).u8({ 1, 1, bs, rowe }).idx({ 1 }, 1).u8({ 1, bs * rowe })
            .idx({ 1 }, 1).finish("kv_store_streamed", operand, out);
    }
    const uint32_t kv = dt_parse(kv_s);
    const uint32_t KV = kv == (uint32_t)RAD_DT_INVALID ? (uint32_t)RAD_I8 : kv;
    const int64_t rowe = rad_kv_row_elems(KV, hd);
    const int64_t row = rad_dtype_bytes(KV, kvh * bs * rowe);

    return Opd().bf16({ M, kvh, hd }).bf16({ M, kvh, hd })
        .idx_u({ M }, bs).t(KV, { 1, kvh, bs, rowe }).idx({ 1 }, 1).u8({ 1, row }).idx({ 1 }, 1)
        .finish("kv_store_streamed", operand, out);
}

SHAPE_FN(rope) {
    const int64_t M   = G("M"), hd  = G("head_dim"), nh  = G("n_head"), nkv = GD("n_head_kv", nh);
    if (M <= 0 || hd <= 0 || nh <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);   /* no `dtype` on this op: bf16, see act_dt */
    Opd o;
    /* The fused row: n_head q heads, then n_head_kv each of k and v, head_dim wide. */
    o.t(D, { M, (nh + 2 * nkv) * hd });              /* qkv, INOUT */
    /* A multi-component mode with sections takes one position per component, component-major:
     * the section count, or three for imrope. */
    const char* mode = gs(p, n_p, "mode");
    if (!mode) mode = "neox";
    const char* sec  = gs(p, n_p, "sections");
    int64_t nc = 0;
    for (const char* q = sec; q && *q; ) {
        char* e = nullptr;
        (void)std::strtoll(q, &e, 10);
        if (e == q) break;
        ++nc;
        q = e;
    }
    const bool multi = nc > 0 && (!std::strcmp(mode, "mrope") || !std::strcmp(mode, "imrope") ||
                                  !std::strcmp(mode, "axial"));
    if (multi) o.idx({ !std::strcmp(mode, "imrope") ? 3 : nc, M }, M);
    else       o.idx({ M }, 0);             /* positions */
    return o.finish("rope", operand, out);
}

SHAPE_FN(qk_norm_rope) {
    const int64_t M   = G("M"), hd  = G("head_dim"), nh  = G("n_head"), nkv = GD("n_head_kv", nh);
    if (M <= 0 || hd <= 0 || nh <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    Opd o;
    /* The contiguous fused [q|k|v] row, as for `rope`. (libr4d's `qk_norm_rope_gate` reads an
     * interleaved q/gate view that parameters cannot describe; opshapes.h declines it.) */
    o.t(D, { M, (nh + 2 * nkv) * hd });              /* qkv, INOUT */
    /* `blocks` takes positions [C, M], component-major, C one past the largest `comps` entry (the
     * section count without `comps`); `axial` one component a section. Without a rotation
     * (`rotary_dim` 0) the positions are not passed. */
    const char* mode = gs(p, n_p, "mode");
    const bool blocks = mode && !std::strcmp(mode, "blocks");
    const bool axial = mode && !std::strcmp(mode, "axial");
    if (GD("rotary_dim", hd) == 0) {
        o.skip();                                    /* positions */
    } else if (blocks || axial) {
        int64_t nc = 0;
        for (const char* q = gs(p, n_p, "sections"); q && *q; ) {
            char* e = nullptr;
            (void)std::strtoll(q, &e, 10);
            if (e == q) break;
            ++nc;
            q = e;
        }
        if (const char* cs = blocks ? gs(p, n_p, "comps") : nullptr) {
            int64_t mx = -1;
            for (const char* q = cs; *q; ) {
                char* e = nullptr;
                const long long x = std::strtoll(q, &e, 10);
                if (e == q) break;
                mx = x > mx ? x : mx;
                q = e;
            }
            nc = mx + 1;
        }
        if (nc <= 0) return RAD_E_UNSUPPORTED;
        o.idx({ nc, M }, M);                /* positions */
    } else {
        o.idx({ M }, 0);                    /* positions */
    }
    return o.t(D, { hd }).t(D, { hd }).finish("qk_norm_rope", operand, out);
}

SHAPE_FN(rope_table) {
    const int64_t M   = G("M"), rot = G("rot");
    if (M <= 0 || rot < 2 || (rot & 1)) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    Opd o;
    /* Each position writes its own row of a [max_ctx, rot] plane and max_ctx is not a parameter,
     * so the table is M rows with positions drawn from [0, M). The bound must be explicit:
     * `positions` is the first operand, so the default (previous operand's extent) does not
     * apply. */
    return o.idx({ M }, M).t(D, { M, rot }).finish("rope_table", operand, out);
}

SHAPE_FN(rope_rows) {
    const int64_t M = G("M"), nh = G("n_head"), hd = G("head_dim");
    const int64_t rot = G("rot"), off = GD("off", -1);
    if (M <= 0 || nh < 1 || rot < 2 || (rot & 1) || off < 0 || off + rot > hd)
        return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    return Opd().t(D, { M, nh * hd }).f32({ M, rot }).idx({ M }, M)
        .finish("ds41_rope_rows", operand, out);
}

SHAPE_FN(quant_roundtrip) {
    const int64_t M = G("M"), n = G("n"), block = G("block");
    if (M <= 0 || n < 1 || block < 1 || n % block) return RAD_E_UNSUPPORTED;
    return Opd().t(act_dt(p, n_p), { M, n }).finish("quant_roundtrip", operand, out);
}

SHAPE_FN(softmax_pool) {
    const int64_t M = G("M"), n = G("n"), ratio = G("ratio");
    if (M <= 0 || n < 1 || ratio < 1 || ratio > 64) return RAD_E_UNSUPPORTED;
    return Opd().f32({ M * ratio, 2 * n }).t(act_dt(p, n_p), { M, n })
        .idx({ M }, M).finish("softmax_pool", operand, out);
}

SHAPE_FN(attn_sparse_sink) {
    const int64_t M = G("M"), H = G("heads"), Dm = G("dim"), win = G("window"), ratio = G("ratio");
    const int64_t topk = G("topk");
    if (M <= 0 || H < 1 || Dm < 2 || win < 1 || ratio < 0 ||
        (ratio > 0 && (topk < 1 || Dm % ratio)))
        return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    /* latent_format: an E4M3 entry is its rad_kv_fp8.h bytes */
    const RadParam* lfp = rad_param_find(p, n_p, "latent_format");
    const int lf = rad_kvf_parse(lfp && lfp->kind == RAD_P_STR ? lfp->sval : nullptr);
    const int64_t cslots = lf > 0 ? rad_kvf_bytes(lf, Dm) : Dm;
    if (lf < 0 || cslots < 1 || (ratio > 0 && cslots % ratio)) return RAD_E_UNSUPPORTED;
    /* One sequence; window blocks of 4 slots covering every position a row may hold. */
    const int64_t bs = 4, nb = (M + bs - 1) / bs + 1, ncb = M + 1;
    Opd o;
    o.t(D, { M, H * Dm }).t(D, { nb, 1, bs, Dm }).idx({ 1, nb }, nb).idx({ 1 }, M + 1);
    if (ratio > 0) {
        o.t(lf > 0 ? (uint32_t)RAD_F8E4M3 : D,
            { ncb, 1, ratio, cslots / ratio });  /* compressed cache: an entry a block */
        o.idx({ 1, ncb }, ncb).idx({ M, topk }, ncb);
    } else {
        o.skip(); o.skip(); o.skip();
    }
    o.idx({ M }, M).t_idx({ 2 }, M, -1, (uint32_t)RAD_OPD_F_IDX_CU).f32({ H }).t(D, { M, H * Dm });
    return o.finish("attn_sparse_sink", operand, out);
}

SHAPE_FN(index_score) {
    const int64_t M = G("M"), H = G("heads"), Dm = G("dim"), ratio = G("ratio"), C = G("width");
    if (M <= 0 || H < 1 || Dm < 1 || ratio < 1 || Dm % ratio || C < 1) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    const int64_t ncb = C + 1;
    /* key_format: an E4M3 entry is its rad_kv_fp8.h bytes */
    const RadParam* kfp = rad_param_find(p, n_p, "key_format");
    const int kf = rad_kvf_parse(kfp && kfp->kind == RAD_P_STR ? kfp->sval : nullptr);
    const int64_t kslots = kf > 0 ? rad_kvf_bytes(kf, Dm) : Dm;
    if (kf < 0 || kslots < 1 || kslots % ratio) return RAD_E_UNSUPPORTED;
    /* A run (row_part p) scores rows [p M, p M + M) of a step that holds them. */
    const int64_t part = G("row_part"), Mq = part > 0 ? (part + 1) * M : M;
    Opd o;
    o.t(D, { Mq, H * Dm }).t(D, { Mq, H });
    o.t(kf > 0 ? (uint32_t)RAD_F8E4M3 : D,
        { ncb, 1, ratio, kslots / ratio });  /* index cache: an entry a block */
    o.idx({ 1, ncb }, ncb).idx({ Mq }, Mq)
     .t_idx({ 2 }, Mq, -1, (uint32_t)RAD_OPD_F_IDX_CU).f32({ M, C });
    if (G("block") > 0) o.idx({ M, ref_keep_words(C, G("block")) }, 0x7fffffff);
    else o.skip();
    return o.finish("index_score", operand, out);
}

SHAPE_FN(index_candidates) {
    const int64_t M = G("M"), C = G("width"), block = G("block");
    if (M <= 0 || C < 1 || block < 1 || G("topk_blocks") < 1 ||
        G("ratio") < 1)
        return RAD_E_UNSUPPORTED;
    return Opd().f32({ M, C }).idx({ M }, M).i32({ M, ref_keep_words(C, block) })
        .finish("index_candidates", operand, out);
}

SHAPE_FN(index_topk) {
    const int64_t M = G("M"), C = G("width"), k = G("topk"), block = G("block");
    if (M <= 0 || C < 1 || k < 1 || G("ratio") < 1) return RAD_E_UNSUPPORTED;
    Opd o;
    o.f32({ M, C });                   /* score */
    /* keep, optional: with `block`, index_candidates' bits (any word is a valid mask) */
    if (block > 0) o.idx({ M, ref_keep_words(C, block) }, 0x7fffffff);
    else o.skip();
    return o.idx({ M }, M).i32({ M, k }).finish("index_topk", operand, out);
}

SHAPE_FN(entry_store) {
    const int64_t M = G("M"), n = G("n"), bs = G("block_size");
    if (M <= 0 || n < 1 || bs < 1 || n % bs) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    /* format: an E4M3 entry is its rad_kv_fp8.h bytes */
    const RadParam* fp = rad_param_find(p, n_p, "format");
    const int f = rad_kvf_parse(fp && fp->kind == RAD_P_STR ? fp->sval : nullptr);
    const int64_t ne = f > 0 ? rad_kvf_bytes(f, n) : n;
    if (f < 0 || ne < 1 || ne % bs) return RAD_E_UNSUPPORTED;
    return Opd().t(D, { M, n }).idx_u({ M }, M)
        .t(f > 0 ? (uint32_t)RAD_F8E4M3 : D, { M, 1, bs, ne / bs })
        .finish("entry_store", operand, out);
}

#ifdef REF_HAVE_GGML
extern "C" int64_t ref_ggml_block(const char* type);
static int64_t ggml_blk_of(const RadParam* p, int n_p) {
    const RadParam* t = rad_param_find(p, n_p, "type");
    return ref_ggml_block(t && t->kind == RAD_P_STR ? t->sval : nullptr);
}
SHAPE_FN(gemm_nt_ggml) {
    const int64_t blk = ggml_blk_of(p, n_p), M = G("M"), N = G("N"), K = G("K");
    if (blk <= 0 || M <= 0 || N <= 0 || K <= 0 || K % blk) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    return Opd().t(D, { M, K }).f32({ N, K }).t(D, { M, N }).finish("gemm_nt_ggml", operand, out);
}
#endif

SHAPE_FN(token_map) {
    const int64_t M = G("M"), nv = G("n_vocab");
    if (M <= 0 || nv < 1) return RAD_E_UNSUPPORTED;
    return Opd().idx({ M }, nv).idx({ nv }, nv).i32({ M }).finish("token_map", operand, out);
}

SHAPE_FN(stream_gate_add) {
    const int64_t M = G("M"), n = G("n"), hc = G("hc");
    if (M <= 0 || n < 1 || hc < 1 || hc > 16) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    return Opd().t(D, { M, hc * n }).t(D, { M, hc * n }).t(D, { M, n })
        .f32({ hc * n }).t(D, { M, hc * n }).i32({ M }).finish("stream_gate_add", operand, out);
}

SHAPE_FN(qsa_block_key) {
    const int64_t M = G("M"), n = G("n"), r = G("ratio");
    if (M <= 0 || n <= 0 || r <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    Opd o;
    o.t(D, { M * r, n }).f32({ n });
    /* page: absent, so the write is contiguous; a drawn page list could repeat and race. */
    return o.skip().idx({ M }, M * r).t(D, { M, n }).finish("qsa_block_key", operand, out);
}

/* The indexer's other four ops. The fill laws have no per-sequence position run, so the
 * descriptions pick batches whose answers are defined and race-free on every implementation:
 * `cu` splits the M rows evenly over S sequences; the tail store gives every row a sequence and a
 * distinct slot of its own (two rows of one sequence could share a ring row); the work list puts
 * every row of a sequence at position ratio - 1, so each sequence completes block 0 from one key
 * of the batch and ratio - 1 of the tail. */
static int64_t qsa_seqs(const RadParam* p, int n_p, int64_t M) {
    const int64_t s = GD("seqs", 1);
    return std::max<int64_t>(1, std::min(s, M));
}

SHAPE_FN(qsa_score) {
    const int64_t M = G("M"), n = G("n"), heads = G("heads"), blocks = G("blocks");
    if (M <= 0 || n <= 0 || heads <= 0 || blocks <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    const int64_t S = qsa_seqs(p, n_p, M), pages = S * blocks;
    return Opd().t(D, { M, heads * n }).t(D, { pages, n }).idx({ S, blocks }, pages).cu(S)
        .idx({ S }, blocks + 1).f32({ M, blocks }).skip().finish("qsa_score", operand, out);
}

SHAPE_FN(qsa_select) {
    const int64_t M = G("M"), blocks = G("blocks"), topk = G("topk"), ratio = G("ratio");
    if (M <= 0 || blocks <= 0 || topk <= 0 || ratio <= 0) return RAD_E_UNSUPPORTED;
    const int64_t S = qsa_seqs(p, n_p, M);
    return Opd().f32({ M, blocks }).idx({ S, blocks }, S * blocks)
        .idx({ S }, blocks + 1).idx({ M }, (blocks + 1) * ratio).cu(S)
        .i32({ M, topk + 1 }).i32({ M }).i32({ M }).finish("qsa_select", operand, out);
}

SHAPE_FN(qsa_tail_store) {
    const int64_t M = G("M"), n = G("n"), ratio = G("ratio"), ring = GD("ring", ratio);
    if (M <= 0 || n <= 0 || ratio <= 0 || ring < ratio) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    return Opd().t(D, { M, n }).idx({ M }, 1 << 16).cu(M).t(D, { M, 1, ring, n }).idx_u({ M, 1 }, M)
        .finish("qsa_tail_store", operand, out);
}

SHAPE_FN(qsa_work) {
    const int64_t M = G("M"), n = G("n"), ratio = G("ratio"), ring = GD("ring", ratio);
    const int64_t work = G("work");
    if (M <= 0 || n <= 0 || ratio <= 0 || ring < ratio || work <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    const int64_t S = std::min(qsa_seqs(p, n_p, M), work);
    Opd o;
    o.t(D, { M, n }).idx_c({ M }, ratio - 1).cu(S).t(D, { S, 1, ring, n })
     .idx({ S, 1 }, S).idx({ S, 2 }, 1 << 16);
    o.skip();                                                     /* rope */
    o.t(D, { work * ratio, n }).i32({ work }).i32({ work }).i32({ S });
    return o.finish("qsa_work", operand, out);
}

/* The residency map and the two byte planes. `sel` is block ids, -1 past `nsel`. A described map
 * can only be all-resident (no draw expresses -1), so a tool's cold call exercises the epoch, the
 * rewrite and the bookkeeping, never a miss, eviction or copy; those cases are built by hand in
 * tests/ref_test.cpp and in libavx's hand cases. */
SHAPE_FN(kv_resolve) {
    const int64_t M = G("M"), blocks = G("blocks"), slots = G("slots"), pitch = G("sel_pitch");
    const int64_t bbytes = G("block_bytes");
    if (M <= 0 || blocks <= 0 || slots <= 0 || pitch <= 0 || bbytes <= 0) return RAD_E_UNSUPPORTED;
    return Opd().idx({ M, pitch }, blocks).idx({ M }, pitch + 1)
        .idx({ blocks }, slots).idx({ slots }, blocks)
        .t_idx({ slots, 2 }, 2, 0, 0).t_idx({ 16 }, 2, 0, 0)
        .u8({ blocks, bbytes }).u8({ slots, bbytes }).finish("kv_resolve", operand, out);
}

/* `delta` is described as the whole [T, 2 * taps * NG] coefficient projection, of which the op
 * reads the first taps * NG columns at the row pitch: the form the architecture issues, and the
 * pitch libr4d requires. */
SHAPE_FN(dflash_conv) {
    const int64_t T = G("T"), H = G("hidden_size"), taps = G("taps"), NG = G("NG");
    if (T <= 0 || H <= 0 || taps <= 0 || NG <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    return Opd().t(D, { T, H }).t(D, { T, 2 * taps * NG }).t(D, { taps, H }).t(D, { T, H })
        .finish("dflash_conv", operand, out);
}

/* ================================================================== mixture of experts */

SHAPE_FN(scale_rows) {
    const int64_t M = G("M"), n = G("n");
    if (M <= 0 || n <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    Opd o;
    o.t(D, { M, n }).t(D, { M });
    o.t(D, { M, n });                                /* add -- optional, described to exercise the
                                                      * fused form */
    return o.t(D, { M, n }).finish("scale_rows", operand, out);
}

SHAPE_FN(l2_clip) {
    const int64_t M = G("M"), n = G("n");
    if (M <= 0 || n <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    return Opd().t(D, { M, n }).t(D, { n }).i32({ M }).t(D, { M, n })
        .finish("l2_clip", operand, out);
}

SHAPE_FN(router_topk) {
    const int64_t M  = G("M"), ne = G("n_expert"), k  = G("top_k");
    if (M <= 0 || ne <= 0 || k <= 0 || k > ne) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    return Opd().t(D, { M, ne }).i32({ M, k }).t(D, { M, k }).finish("router_topk", operand, out);
}

SHAPE_FN(moe_scatter) {
    const int64_t M  = G("M"), ne = G("n_expert"), k  = G("top_k");
    if (M <= 0 || ne <= 0 || k <= 0) return RAD_E_UNSUPPORTED;
    Opd o;
    /* Expert ids draw over [0, n_expert), exercising the sort rather than the dropping of
     * out-of-range slots. */
    o.idx({ M, k }, ne).i32({ M * k }).i32({ ne + 1 }).i32({ ne });
    return o.finish("moe_scatter", operand, out);
}

/* The two shape lists concatenated, with `expert_ids` named ONCE as an output -- it is what the
 * selection writes and what the sort reads. The sort's three outputs are sized by THIS RANK'S
 * SLICE (`n_local`, absent means the slice is the router), exactly as in libr4d's shape. */
SHAPE_FN(router_topk_scatter) {
    const int64_t M  = G("M"), ne = G("n_expert"), k  = G("top_k"), nl = GD("n_local", ne);
    if (M <= 0 || ne <= 0 || k <= 0 || k > ne || nl <= 0 || nl > ne) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    return Opd().t(D, { M, ne }).i32({ M, k }).t(D, { M, k }).i32({ M * k }).i32({ nl + 1 })
        .i32({ nl }).finish("router_topk_scatter", operand, out);
}

/* The router GEMM's list, the pair's list, and -- with the gate present -- the gate's one-column
 * list, with `logits` named once as the GEMM's output. `gate_b`/`gate` come together or not: the
 * operand count carries it, as in libr4d's shape. */
SHAPE_FN(router_gemm_topk_scatter) {
    const int64_t M  = G("M"), K  = G("K"), ne = G("n_expert"), k  = G("top_k");
    const int64_t nl = GD("n_local", ne);
    if (M <= 0 || K <= 0 || ne <= 0 || k <= 0 || k > ne || nl <= 0 || nl > ne)
        return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    return Opd().t(D, { M, K }).t(D, { ne, K }).t(D, { 1, K }).t(D, { M, ne })
        .i32({ M, k }).t(D, { M, k }).i32({ M * k }).i32({ nl + 1 }).i32({ nl }).t(D, { M, 1 })
        .finish("router_gemm_topk_scatter", operand, out);
}

SHAPE_FN(router_sigmoid_gemm_topk_scatter) {
    const int64_t M  = G("M"), K  = G("K"), ne = G("n_expert"), k  = G("top_k");
    const int64_t nl = GD("n_local", ne);
    if (M <= 0 || K <= 0 || ne <= 0 || k <= 0 || k > ne || nl <= 0 || nl > ne)
        return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    return Opd().t(D, { M, K }).t(D, { ne, K }).f32({ ne }).f32({ M, ne })
        .i32({ M, k }).f32({ M, k }).i32({ M * k }).i32({ nl + 1 }).i32({ nl }).i32({ M * k })
        .finish("router_sigmoid_gemm_topk_scatter", operand, out);
}

/* `a_order` decides the activation's row count: one per token, or one per (token, slot) already
 * in the scatter's order. A described case that got this wrong would build the operand at the
 * extent the WRONG reading wants, and the fault it names would go unseen. */
static inline bool sorted_a_order(const RadParam* p, int n_p) {
    const char* s = gs(p, n_p, "a_order");
    return s && std::strcmp(s, "sorted") == 0;
}

SHAPE_FN(moe_gemm) {
    const int64_t M  = G("M"), N  = G("N"), K = G("K"), ne = G("n_expert"), k  = G("top_k");
    if (M <= 0 || N <= 0 || K <= 0 || ne <= 0 || k <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    Opd o;
    const int64_t AR = sorted_a_order(p, n_p) ? M * k : M;
    o.t(D, { AR, K }).t(D, { ne, N, K });
    /* A valid routing, as moe_scatter produces it: `sorted_tok` a permutation of [0, M*top_k) and
     * `expert_offset` a non-decreasing prefix array from 0 to M*top_k. A random offset array is a
     * malformed histogram that implementations searching it differently (binary against linear)
     * may read differently without either being wrong. */
    o.idx_u({ M * k }, M * k)
     .t_idx({ ne + 1 }, M * k + 1, -1, (uint32_t)RAD_OPD_F_IDX_PREFIX).t(D, { M * k, N });
    return o.finish("moe_gemm", operand, out);
}

#ifdef REF_HAVE_GGML
/* moe_gemm's operands with each expert's weight in gemm_nt_ggml's logical form. */
SHAPE_FN(moe_gemm_ggml) {
    const int64_t blk = ggml_blk_of(p, n_p), M = G("M");
    const int64_t N  = G("N"), K = G("K"), ne = G("n_expert"), k  = G("top_k");
    if (blk <= 0 || M <= 0 || N <= 0 || K <= 0 || K % blk || ne <= 0 || k <= 0)
        return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    Opd o;
    const int64_t AR = sorted_a_order(p, n_p) ? M * k : M;
    o.t(D, { AR, K }).f32({ ne, N, K }).idx_u({ M * k }, M * k)
     .t_idx({ ne + 1 }, M * k + 1, -1, (uint32_t)RAD_OPD_F_IDX_PREFIX).t(D, { M * k, N });
    return o.finish("moe_gemm_ggml", operand, out);
}

/* logits_gemm's and embed_lookup's operands with the table in gemm_nt_ggml's logical form. */
SHAPE_FN(logits_gemm_ggml) {
    const int64_t blk = ggml_blk_of(p, n_p), M  = G("M"), nv = G("n_vocab"), ne = G("n_embd");
    if (blk <= 0 || M <= 0 || nv <= 0 || ne <= 0 || ne % blk) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    return Opd().t(D, { M, ne }).f32({ nv, ne }).f32({ M, nv })
        .finish("logits_gemm_ggml", operand, out);
}
SHAPE_FN(embed_lookup_ggml) {
    const int64_t blk = ggml_blk_of(p, n_p), M  = G("M"), ne = G("n_embd"), nv = G("n_vocab");
    const int64_t vo = G("vocab_offset");
    if (blk <= 0 || M <= 0 || ne <= 0 || nv <= 0 || vo < 0 || ne % blk) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    return Opd().idx({ M }, vo + nv).f32({ nv, ne }).t(D, { M, ne })
        .finish("embed_lookup_ggml", operand, out);
}
#endif

/* The weight scale grid `dtype` names, as weight rows and K elements per scale. Block-fp8 experts
 * (fp8a8) carry the checkpoint's one scale per 128x128 tile (`group` = 128). The 4-bit formats
 * (docs/MOE-W4.md) carry one per row per K group: all of `group` for w4a8, w4a8h and w4nla8h, half
 * for w4nl64a8h, w5nl64a8h and w6nl64a8h, a quarter for w4nl32a8h. The `a8i8` names are the
 * four-bit formats against an int8 activation and `i8a8` / `i8a8h` int8 experts against one, a
 * scale per row per `group`. These are the served format names (the architecture's MoE block,
 * kServed and kServed8). Any other dtype returns { 0, 0 } and the description declines rather
 * than guess a grid.
 *
 * The grid matters beyond extents: re-laid weights are inverted into the tensor described here
 * before the oracle reads them (core/runtime/oracle.cpp), so the wrong grid leaves the scales
 * nothing to invert into. The arithmetic (ref_gemm.h) derives the group from the extents. */
struct MoeScaleGrid { int64_t rows, k; };
static MoeScaleGrid moe_scale_grid(const RadParam* p, int n_p, int64_t g) {
    const char* d = gs(p, n_p, "dtype");
    auto is = [&](const char* s) { return d && std::strcmp(d, s) == 0; };
    if (is("fp8a8") || is("fp8a8f32")) return { g, g };
    if (is("mxfp4a8")) return { 1, 32 };
    if (is("w4a8") || is("w4a8h") || is("w4nla8h")) return { 1, g };
    if (is("w4nl64a8h") || is("w5nl64a8h") || is("w6nl64a8h")) return { 1, g / 2 };
    if (is("w4nl32a8h")) return { 1, g / 4 };
    if (is("i8a8") || is("i8a8h") || is("w4a8i8") || is("w4a8i8h")) return { 1, g };
    if (is("w4nl64a8i8h")) return { 1, g / 2 };
    if (is("w4nl32a8i8h")) return { 1, g / 4 };
    return { 0, 0 };
}
/* The operands' code dtypes `dtype` names: an int8 activation for the `a8i8` and `i8a8` names and
 * int8 experts for the latter, E4M3 otherwise. A four-bit expert is described at the E4M3 its
 * logical values are exact in, whichever activation it meets. */
struct MoeCodes { uint32_t a, w; };
static MoeCodes moe_codes(const RadParam* p, int n_p) {
    const char* d = gs(p, n_p, "dtype");
    auto is = [&](const char* s) { return d && std::strcmp(d, s) == 0; };
    const bool w8 = is("i8a8") || is("i8a8h");
    const bool a8 = w8 || is("w4a8i8") || is("w4a8i8h") || is("w4nl64a8i8h") || is("w4nl32a8i8h");
    return { a8 ? (uint32_t)RAD_I8 : (uint32_t)RAD_F8E4M3,
             w8 ? (uint32_t)RAD_I8 : (uint32_t)RAD_F8E4M3 };
}

/* The quantised arm: the same planes plus two scale streams, the activation's per row per K group
 * and the weight's one plane per expert on the grid above ([ceil(N/g), ceil(K/g)] for block fp8).
 * `w` is described stacked [ne, N, K], since a fixture cannot hold a pointer table; expert_entry()
 * reads both forms. */
static int moe_gemm_q_classes(const RadParam* p, int n_p, int operand, const char* op,
                              int ncls, const int64_t* Nc, const int64_t* Kc, RadOpdDesc* out) {
    const int64_t M = G("M"), ne = G("n_expert"), k = G("top_k");
    int64_t g = G("group");
    if (M <= 0 || ne <= 0 || k <= 0) return RAD_E_UNSUPPORTED;
    int64_t N = 0, K = 0;
    for (int q = 0; q < ncls; ++q) {
        if (Nc[q] <= 0 || Kc[q] <= 0) return RAD_E_UNSUPPORTED;
        if (Nc[q] > N) N = Nc[q];
        if (Kc[q] > K) K = Kc[q];
    }
    if (g <= 0) g = K;
    const MoeScaleGrid sg = moe_scale_grid(p, n_p, g);
    if (sg.rows <= 0 || sg.k <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    const int64_t AR = sorted_a_order(p, n_p) ? M * k : M;
    const char* kind = gs(p, n_p, "dtype");
    const bool mx = kind && !std::strcmp(kind, "mxfp4a8");
    const uint32_t SD = (ncls == 2 && kind && !std::strcmp(kind, "fp8a8f32")) ? (uint32_t)RAD_F32 : D;
    const MoeCodes cd = moe_codes(p, n_p);
    const int64_t ag = GD("a_group", g) > 0 ? GD("a_group", g) : g;
    Opd o;
    auto cls = [&](int q) {
        const int64_t nq = (ne + ncls - 1 - q) / ncls;
        o.t(mx ? (uint32_t)RAD_FP4E2M1 : cd.w, { nq, Nc[q], Kc[q] });
        if (mx) o.t_idx_dt(RAD_U8, { nq, Nc[q], (Kc[q] + 31) / 32 }, 0, 127, 0);
        else    o.t(SD, { nq, (Nc[q] + sg.rows - 1) / sg.rows, (Kc[q] + sg.k - 1) / sg.k });
    };
    o.t(cd.a, { AR, K }).f32({ AR, (K + ag - 1) / ag });
    cls(0);
    o.idx_u({ M * k }, M * k).t_idx({ ne + 1 }, M * k + 1, -1, (uint32_t)RAD_OPD_F_IDX_PREFIX);
    for (int q = 1; q < ncls; ++q) cls(q);
    return o.t(D, { M * k, N }).skip().finish(op, operand, out);
}

SHAPE_FN(moe_gemm_q) {
    if (const char* dk = gs(p, n_p, "dtype")) {
        if (!std::strcmp(dk, "w4a8")) return ref_moe_gemm_w4a8_shape(p, n_p, operand, out);
        if (!std::strcmp(dk, "w4a4")) return ref_moe_gemm_w4a4_shape(p, n_p, operand, out);
    }
    const int64_t N0 = G("N"), K0 = G("K");
    const int64_t Nc[2] = { N0, GD("N_odd", N0) }, Kc[2] = { K0, GD("K_odd", K0) };
    return moe_gemm_q_classes(p, n_p, operand, "moe_gemm_q", 2, Nc, Kc, out);
}

int ref_moe_gemm_q_sparse6_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M  = gi(p, n_p, "M", 0);
    const int64_t N0 = gi(p, n_p, "N", 0), K0 = gi(p, n_p, "K", 0);
    const int64_t ne = gi(p, n_p, "n_expert", 0);
    const int64_t k  = gi(p, n_p, "top_k", 0);
    int64_t g = gi(p, n_p, "group", 0);
    if (M <= 0 || N0 <= 0 || K0 <= 0 || ne <= 0 || k <= 0)
        return RAD_E_UNSUPPORTED;
    /* A single compact table holds the local regular experts. Global routing
     * offsets still include each absent run, whose output must be zero. */
    const int64_t N = N0, K = K0;
    const int64_t skip = gi(p, n_p, "skip_mod6", -1);
    if (skip < 0 || skip > 5) return RAD_E_UNSUPPORTED;
    const int64_t ne0 = ne - (ne + 5 - skip) / 6;
    if (g <= 0) g = K;
    const MoeScaleGrid sg = moe_scale_grid(p, n_p, g);
    if (sg.rows <= 0 || sg.k <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    Opd o;
    const int64_t AR = sorted_a_order(p, n_p) ? M * k : M;
    const char* kind = gs(p, n_p, "dtype");
    const bool mx = kind && !std::strcmp(kind, "mxfp4a8");
    const auto SD = kind && !std::strcmp(kind, "fp8a8f32") ? (uint32_t)RAD_F32 : D;
    const MoeCodes cd = moe_codes(p, n_p);
    /* The K one activation scale covers: `a_group` where stated, else `group`. */
    const int64_t ag = gi(p, n_p, "a_group", g) > 0 ? gi(p, n_p, "a_group", g) : g;
    o.t(cd.a, { AR, K });                             /* a -- E4M3 or int8 codes, see `a_order` */
    o.t((uint32_t)RAD_F32, { AR, (K + ag - 1) / ag }); /* a_scale */
    /* w -- the local experts; mxfp4a8 carries e2m1 codes with an E8M0 byte per (row, 32 of K) */
    o.t(mx ? (uint32_t)RAD_FP4E2M1 : cd.w, { ne0, N0, K0 });
    if (mx) o.t_idx_dt(RAD_U8, { ne0, N0, (K0 + 31) / 32 }, 0, 127, 0);    /* w_scale */
    else    o.t(SD, { ne0, (N0 + sg.rows - 1) / sg.rows, (K0 + sg.k - 1) / sg.k });
    o.t_idx({ M * k }, M * k, -1, (uint32_t)RAD_OPD_F_IDX_UNIQUE);   /* sorted_tok */
    o.t_idx({ ne + 1 }, M * k + 1, -1, (uint32_t)RAD_OPD_F_IDX_PREFIX);   /* expert_offset */
    o.t(D, { M * k, N });                             /* y -- in sorted order */
    o.skip();                                         /* split -- optional */
    return o.finish("moe_gemm_q_sparse6", operand, out);
}

SHAPE_FN(moe_gemm_q_mod4) {
    const int64_t N0 = G("N"), K0 = G("K");
    const int64_t Nc[4] = { N0, GD("N_1", N0), GD("N_2", N0), GD("N_3", N0) };
    const int64_t Kc[4] = { K0, GD("K_1", K0), GD("K_2", K0), GD("K_3", K0) };
    return moe_gemm_q_classes(p, n_p, operand, "moe_gemm_q_mod4", 4, Nc, Kc, out);
}

SHAPE_FN(moe_gemm_q_relu2_fp8) {
    const int64_t M = G("M"), ne = G("n_expert"), k = G("top_k");
    const int64_t N0 = G("N"), K0 = G("K");
    const int64_t N1 = GD("N_odd", N0), K1 = GD("K_odd", K0);
    int64_t g = G("group");
    if (M <= 0 || ne <= 0 || k <= 0 || N0 <= 0 || K0 <= 0 || N1 <= 0 || K1 <= 0)
        return RAD_E_UNSUPPORTED;
    const int64_t N = N0 > N1 ? N0 : N1;
    const int64_t K = K0 > K1 ? K0 : K1;
    if (g <= 0) g = K;
    const int64_t og = GD("out_group", 32);
    if (og <= 0) return RAD_E_UNSUPPORTED;
    const int64_t ng = scale_groups(N, og);
    const MoeScaleGrid sg = moe_scale_grid(p, n_p, g);
    if (sg.rows <= 0 || sg.k <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    const int64_t AR = sorted_a_order(p, n_p) ? M * k : M;
    const char* kind = gs(p, n_p, "dtype");
    const bool mx = kind && !std::strcmp(kind, "mxfp4a8");
    const uint32_t SD = (kind && !std::strcmp(kind, "fp8a8f32")) ? (uint32_t)RAD_F32 : D;
    const MoeCodes cd = moe_codes(p, n_p);
    const int64_t ag = GD("a_group", g) > 0 ? GD("a_group", g) : g;
    const int64_t Nc[2] = { N0, N1 }, Kc[2] = { K0, K1 };
    Opd o;
    auto cls = [&](int q) {
        const int64_t nq = (ne + 1 - q) / 2;
        o.t(mx ? (uint32_t)RAD_FP4E2M1 : cd.w, { nq, Nc[q], Kc[q] });
        if (mx) o.t_idx_dt(RAD_U8, { nq, Nc[q], (Kc[q] + 31) / 32 }, 0, 127, 0);
        else    o.t(SD, { nq, (Nc[q] + sg.rows - 1) / sg.rows, (Kc[q] + sg.k - 1) / sg.k });
    };
    o.t(cd.a, { AR, K }).f32({ AR, (K + ag - 1) / ag });
    cls(0);
    o.idx_u({ M * k }, M * k).t_idx({ ne + 1 }, M * k + 1, -1, (uint32_t)RAD_OPD_F_IDX_PREFIX);
    cls(1);
    return o.fp8({ M * k, N }).f32({ M * k, ng }).skip()
        .finish("moe_gemm_q_relu2_fp8", operand, out);
}

static int moe_gemm_w4_shape(const RadParam* p, int n_p, int operand, uint32_t a_dt,
                             RadOpdDesc* out) {
    const int64_t M = G("M"), N0 = G("N"), K0 = G("K"), N1 = GD("N_odd", N0), K1 = GD("K_odd", K0);
    const int64_t ne = G("n_expert"), k = G("top_k");
    if (M <= 0 || N0 <= 0 || K0 <= 0 || N1 <= 0 || K1 <= 0 || K0 % 128 || K1 % 128 ||
        ne <= 0 || k <= 0)
        return RAD_E_UNSUPPORTED;
    const int64_t N = N0 > N1 ? N0 : N1, K = K0 > K1 ? K0 : K1;
    const int64_t ne0 = (ne + 1) / 2, ne1 = ne / 2;
    const int64_t AR = sorted_a_order(p, n_p) ? M * k : M;
    return Opd().t(a_dt, { AR, K }).f32({ AR, K / 128 })
        .t((uint32_t)RAD_I4, { ne0, N0, K0 }).bf16({ ne0, N0, K0 / 128 }).idx_u({ M * k }, M * k)
        .t_idx({ ne + 1 }, M * k + 1, -1, (uint32_t)RAD_OPD_F_IDX_PREFIX)
        .t((uint32_t)RAD_I4, { ne1, N1, K1 }).bf16({ ne1, N1, K1 / 128 })
        .bf16({ M * k, N }).skip().finish("moe_gemm_q", operand, out);
}
SHAPE_FN(moe_gemm_w4a8) { return moe_gemm_w4_shape(p, n_p, operand, (uint32_t)RAD_I8, out); }
SHAPE_FN(moe_gemm_w4a4) { return moe_gemm_w4_shape(p, n_p, operand, (uint32_t)RAD_I4, out); }

SHAPE_FN(moe_gather) {
    const int64_t M = G("M"), n = G("n"), k = G("top_k");
    if (M <= 0 || n <= 0 || k <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    Opd o;
    o.t(D, { M * k, n }).t(D, { M, k });
    /* Distinct although read-side: gather rebuilds the inverse permutation, so a repeat would let
     * two rows claim one (token, slot) with an implementation-defined winner. A full permutation of
     * [0, M*top_k), as moe_scatter produces. */
    o.idx_u({ M * k }, M * k).t(D, { M, n }).t(D, { M }).t(D, { M, n });
    return o.finish("moe_gather", operand, out);
}

SHAPE_FN(row_topk) {
    const int64_t M = G("M"), N = G("N"), R = G("R");
    if (M <= 0 || N <= 0 || R <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    Opd o;
    o.t(D, { M, N }).i32({ M, R }).f32({ M, R });
    /* `pairs`, an output, is described to check the packing: an int32 id's bits in the first float
     * slot beside its value, id -1 for an unfilled slot. It must be f32 to hold the value. */
    /* `ids` is described absent: the plain top-R, which every implementation serves. */
    return o.f32({ M, R, 2 }).skip().finish("row_topk", operand, out);
}

SHAPE_FN(row_topk_merge) {
    const int64_t M = G("M"), R = G("R"), W = GD("world_size", 1);
    if (M <= 0 || R <= 0 || W <= 0) return RAD_E_UNSUPPORTED;
    Opd o;
    /* A fillable packed pair plane (unlike sample_merge_topk's): as f32 normals the value lanes are
     * proper floats, and the id lanes are float bit patterns read as int32, negative ones
     * dropped as pads and positive ones legal ids that are only compared and copied. No ties
     * occur. */
    o.f32({ M, W * R, 2 }).i32({ M, R }).f32({ M, R });
    return o.finish("row_topk_merge", operand, out);
}

/* The same pair plane, fillable for the same reason as row_topk_merge's. */
SHAPE_FN(pair_argmax) {
    const int64_t M = G("M"), n = G("n");
    if (M <= 0 || n <= 0) return RAD_E_UNSUPPORTED;
    return Opd().f32({ M, n, 2 }).i32({ M }).f32({ M }).finish("pair_argmax", operand, out);
}



/* The head is described in f32: an E4M3 code times its bf16 block scale needs more mantissa than
 * bf16 has, and a reference reading rounded weights reorders candidates whose exact scores are
 * close. At a full vocabulary that puts a case over rad-kbench's default --max-bytes, so it is
 * checked only where the budget is raised; r4d_selftest checks the kernels over their stored head
 * either way. Candidate ids are distinct, as row_topk's are: a repeated id is one entry of the
 * kernel's top-R chain but two of a plain sort.
 *
 * The op oracle needs the description too: it un-relays the device weight through
 * RadUnrelayoutFn and dequantises it into this logical form, giving the reference exactly what the
 * kernel saw. ref_logits_gemm_shape describes the same weight. */
SHAPE_FN(logit_rerank) {
    const int64_t M  = G("M"), R = G("R"), nv = G("n_vocab"), ne = G("n_embd"), vo = G("vocab_off");
    if (M <= 0 || R <= 0 || nv <= 0 || ne <= 0 || vo < 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    Opd o;
    o.t(D, { M, ne }).f32({ nv, ne });
    /* Candidate ids are global, drawn over [0, vo + nv); those below this rank's slice become pads
     * (-1). */
    o.idx_u({ M, R }, vo + nv).idx({ M, R }, vo + nv).f32({ M, R });
    /* f32 [M, R, 2], as row_topk's. */
    return o.f32({ M, R, 2 }).finish("logit_rerank", operand, out);
}
/* ================================================================== the fp8 fusions
 *
 * The unfused pair's operands minus the bf16 intermediate, which `out_bf16` restores (the codes are
 * taken over its value).
 */
SHAPE_FN(rmsnorm_quant_fp8) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = G("M"), n = G("n"), ng = scale_groups(n, G("group"));
    return Opd().t(D, { M, n }).t(D, { M, n }).t(D, { n }).fp8({ M, n })
        .f32({ M, ng }).bf16({ M, n }).finish("rmsnorm_quant_fp8", operand, out);
}

SHAPE_FN(gated_quant_fp8) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = G("M"), n = G("n"), ng = scale_groups(n, G("group"));
    return Opd().t(D, { M, 2 * n }).fp8({ M, n }).f32({ M, ng }).bf16({ M, n })
        .finish("gated_quant_fp8", operand, out);
}

/* `N` is the weight's rows, twice the fused width: the quantised output is [M, N/2]. */
SHAPE_FN(gemm_nt_q_gated) {
    const int64_t M = G("M"), N = G("N"), K = G("K"), group = G("group");
    const char* q = gs(p, n_p, "dtype");
    const bool a8 = q && std::strcmp(q, "fp8a8") == 0;
    const bool i8 = q && std::strcmp(q, "i8a8h") == 0;
    if ((!a8 && !i8) || N <= 0 || K <= 0 || group <= 0 || (N & 1)) return RAD_E_UNSUPPORTED;
    const int64_t n  = N / 2;
    const int64_t kb = (K + group - 1) / group;
    const int64_t nb = (N + group - 1) / group;
    const int64_t ng = scale_groups(n, group);
    if (i8) {
        if ((group != 128 && group != 256) || n % group != 0) return RAD_E_UNSUPPORTED;
        return Opd().i8({ M, K }).f32({ M, kb }).i8({ N, K }).bf16({ N, kb })
            .i8({ M, n }).f32({ M, ng }).bf16({ M, n }).finish("gemm_nt_q_gated", operand, out);
    }
    return Opd().fp8({ M, K }).f32({ M, kb }).fp8({ N, K }).bf16({ nb, kb })
        .fp8({ M, n }).f32({ M, ng }).bf16({ M, n }).finish("gemm_nt_q_gated", operand, out);
}

SHAPE_FN(gemm_nt_q_quant_fp8) {
    const int64_t M = G("M"), N = G("N"), K = G("K"), group = G("group"),
                  out_group = G("out_group");
    const char* q = gs(p, n_p, "dtype");
    const bool i8 = q && (std::strcmp(q, "i8a8") == 0 || std::strcmp(q, "i8a8h") == 0);
    const bool a8 = q && std::strcmp(q, "fp8a8") == 0;
    if ((!i8 && !a8) || N <= 0 || K <= 0 || group <= 0 || out_group <= 0)
        return RAD_E_UNSUPPORTED;
    const int64_t kb = (K + group - 1) / group;
    const int64_t ng = scale_groups(N, out_group);
    Opd o;
    if (i8) {
        o.i8({ M, K }).sig({ M, kb }).i8({ N, K }).bf16({ N, kb });
    } else {
        const int64_t nb = (N + group - 1) / group;
        o.fp8({ M, K }).sig({ M, kb }).fp8({ N, K }).bf16({ nb, kb });
    }
    return o.fp8({ M, N }).f32({ M, ng }).bf16({ M, N })
        .finish("gemm_nt_q_quant_fp8", operand, out);
}

SHAPE_FN(gemm_nt_q_relu2_had_i8g) {
    const int64_t M = G("M"), N = G("N"), K = G("K"), group = G("group");
    const char* q = gs(p, n_p, "dtype");
    const bool i8 = q && (std::strcmp(q, "i8a8") == 0 || std::strcmp(q, "i8a8h") == 0);
    if (!i8 || N <= 0 || K <= 0 || (group != 128 && group != 256) || (N % group) != 0)
        return RAD_E_UNSUPPORTED;
    const int64_t kb = (K + group - 1) / group;
    const int64_t ng = N / group;
    return Opd().i8({ M, K }).sig({ M, kb }).i8({ N, K }).bf16({ N, kb })
        .i8({ M, N }).f32({ M, ng }).bf16({ M, N })
        .finish("gemm_nt_q_relu2_had_i8g", operand, out);
}

/* DFlash2's candidate walk (`dflash_select`, `dflash_tree`). */
static int dflash_cand_shape(const RadParam* p, int n_p, int operand, const char* op, bool tree,
                             RadOpdDesc* out) {
    const int64_t M = G("M"), steps = G("steps"), K = G("top_k"), R = G("rank");
    const int64_t nv = G("n_vocab"), astr = GD("anchor_stride", 1);
    const int64_t N = tree ? GD("nodes", steps) : steps;
    if (M <= 0 || steps <= 0 || K <= 0 || R <= 0 || nv <= 0 || astr <= 0 || N <= 0)
        return RAD_E_UNSUPPORTED;
    const int64_t rows = M * steps;
    Opd o;
    o.idx({ rows, K }, nv).f32({ rows, K }).bf16({ rows, R }).idx({ M * astr }, nv)
     .bf16({ nv, R }).bf16({ nv, R }).idx({ M, N }, nv);
    if (tree) o.idx({ M, N }, N + 1);
    return o.finish(op, operand, out);
}

SHAPE_FN(dflash_select) {
    return dflash_cand_shape(p, n_p, operand, "dflash_select", false, out);
}

/* The full-vocabulary DSpark Markov walk. Its tile planes hold one exact local max per 64 ids. */
static int ref_markov_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out,
                            uint32_t logits_dtype, const char* op) {
    const int64_t M = G("M"), steps = G("steps"), R = G("rank"), nv = G("n_vocab");
    const int64_t astr = GD("anchor_stride", 1);
    if (M <= 0 || steps <= 0 || R <= 0 || nv <= 0 || astr <= 0)
        return RAD_E_UNSUPPORTED;
    const int64_t rows = M * steps;
    const int64_t tiles = (nv + 63) / 64;
    return Opd().t(logits_dtype, { rows, nv }).idx({ M * astr }, nv).bf16({ nv, R }).bf16({ nv, R })
        .f32({ M, tiles }).idx({ M, tiles }, nv).idx({ M, steps }, nv).finish(op, operand, out);
}

SHAPE_FN(dflash_markov_greedy) {
    return ref_markov_shape(p, n_p, operand, out, RAD_BF16, "dflash_markov_greedy");
}
SHAPE_FN(dflash_markov_greedy_f32) {
    return ref_markov_shape(p, n_p, operand, out, RAD_F32, "dflash_markov_greedy_f32");
}

/* dflash_select's operands, then `nodes` tokens and parents a sequence. */
SHAPE_FN(dflash_tree) { return dflash_cand_shape(p, n_p, operand, "dflash_tree", true, out); }

/* ================================================================== gated delta net
 *
 * The layouts are libref/ref_gdn.cpp's:
 *
 *     q, k     [T, Hk, head_k]         v, o  [T, Hv, head_v]
 *     g, beta  [T, Hv]  fp32           A     [T, Hv, chunk]
 *     h0, ht   [N, Hv, head_v, head_k] fp32  cu    [N+1]
 *     conv w   [conv_dim, conv_width]        conv_state [n_slots, conv_dim, state_len]
 *
 * with conv_dim = 2 * Hk * head_k + Hv * head_v. The family declines unless the caller supplies
 * the head counts (see gdn_heads). */

namespace {
/* What the gdn descriptions share, resolved once; gdn_geom returns false to decline. */
struct GdnGeom {
    int64_t Hk, Hv, hk, hv, chunk, width, conv_dim, S, M;
    uint32_t D;
};

static bool gdn_geom(const RadParam* p, int n_p, const char* mkey, GdnGeom* g) {
    if (!gdn_heads(p, n_p, &g->Hk, &g->Hv)) return false;
    g->hk = G("head_k");
    g->hv = GD("head_v", g->hk);
    g->chunk = GD("chunk", 64);
    g->width = GD("conv_width", 4);
    g->M = gi(p, n_p, mkey, 0);
    g->S = n_seq_of(p, n_p);
    g->D = act_dt(p, n_p);
    if (g->hk <= 0 || g->hv <= 0 || g->chunk <= 0 || g->width <= 1 || g->M <= 0) return false;
    g->conv_dim = 2 * g->Hk * g->hk + g->Hv * g->hv;
    return true;
}

/* The recurrence's state, state_idx and num_accepted, by `state_form` (docs/OPS.md).
 *
 * per_candidate: a slot per candidate token, a [S, M] table of distinct slots, and every token
 * accepted.
 *
 * anchor: the kernels read six columns a sequence (the anchor's three, then the factor block's
 * three), so the table is at least six wide, every entry a distinct slot. The state is drawn
 * whole, so the factor block holds random factors and a random stamp; every implementation reads
 * a block the same way (each 32-row group of V from its own copy of k, g and beta, the anchor
 * column from the rounded stamp), so that is a defined input. One accepted token is replayed: with
 * random k the replay scales the state by about |k|^2, which one token keeps finite. A step
 * longer than the factor block holds is refused by the op, so it is not described. */
bool gdn_state(const RadParam* p, int n_p, const GdnGeom& g, Opd& o) {
    const char* form = gs(p, n_p, "state_form");
    if (form && std::strcmp(form, "anchor") == 0) {
        const int64_t groups = (g.hv + 31) / 32, fstr = groups * g.hk + g.hv + 2 * groups;
        const int64_t tmax = std::min<int64_t>(16, (g.hv * g.hk - 1) / fstr);
        if (tmax < 1 || g.M > tmax) return false;
        const int64_t cols = std::max<int64_t>(g.M, 6), slots = g.S * cols;
        o.f32({ slots, g.Hv, g.hv, g.hk }).idx_u({ g.S, cols }, slots).idx_c({ g.S }, 1);
        return true;
    }
    if (form && std::strcmp(form, "per_candidate") != 0) return false;
    const int64_t T = g.S * g.M;
    /* One state slot per candidate token (ref_ops.h's rollback contract). */
    o.f32({ T, g.Hv, g.hv, g.hk }).idx_u({ g.S, g.M }, T).idx_c({ g.S }, 1);
    return true;
}

}  /* namespace */

SHAPE_FN(gdn_conv_prep) {
    GdnGeom g;
    if (!gdn_geom(p, n_p, "M", &g)) return RAD_E_UNSUPPORTED;
    Opd o;
    /* T tokens over S sequences, one conv-state slot each, `state_len` conv_width - 1 (the
     * manager's conv_width - 1 + n_spec with no speculation). */
    o.t(g.D, { g.M, g.conv_dim }).t(g.D, { g.conv_dim, g.width }).skip();
    o.f32({ g.Hv }).f32({ g.Hv }).t(g.D, { g.S, g.conv_dim, g.width - 1 }).cu(g.S );
    /* `a` and `b_gate` passed: the separate-projection path every current caller takes. */
    o.t(g.D, { g.M, g.Hv }).t(g.D, { g.M, g.Hv }).idx_u({ g.S }, g.S);
    /* A cold prefill, stated explicitly: ref reads a null `has_init` as warm, libr4d as cold. */
    o.idx_c({ g.S }, 0).t(g.D, { g.M, g.Hk, g.hk })
     .t_fill(g.D, { g.M, g.Hk, g.hk }, (uint32_t)RAD_FILL_UNIT_ROW, 0).t(g.D, { g.M, g.Hv, g.hv });
    /* g and beta are outputs, but their domains are stated: they are the inputs of gdn_kkt_solve
     * and gdn_chunk_scan. */
    o.t_fill((uint32_t)RAD_F32, { g.M, g.Hv }, (uint32_t)RAD_FILL_GATE_CUMSUM, g.chunk)
     .sig({ g.M, g.Hv });
    return o.finish("gdn_conv_prep", operand, out);
}

SHAPE_FN(gdn_conv_update) {
    GdnGeom g;
    if (!gdn_geom(p, n_p, "q_len", &g)) return RAD_E_UNSUPPORTED;
    /* Decode: `M` is q_len, one row per candidate token, and the window is conv_width - 2 + q_len
     * deep (ref_ops.h's rollback contract). */
    const int64_t sl = g.width - 2 + g.M;
    Opd o;
    o.t(g.D, { g.S * g.M, g.conv_dim }).t(g.D, { g.conv_dim, g.width }).skip()
     .t(g.D, { g.S, g.conv_dim, sl }).idx({ g.S, g.M }, g.S);
    /* num_accepted is 1-based; all ones is the non-speculative decode. A draw could move the read
     * offset outside the window. */
    o.idx_c({ g.S }, 1).cu(g.S ).t(g.D, { g.S * g.M, g.Hk, g.hk }).t(g.D, { g.S * g.M, g.Hk, g.hk })
     .t(g.D, { g.S * g.M, g.Hv, g.hv });
    return o.finish("gdn_conv_update", operand, out);
}

/* The `_tree` forms: the chain op's operands, then the parents, each row an ordinary causal one
 * (-2), as attn_paged_tree's: a drawn plane would name parents that are not a tree. `skip` is the
 * chain op's operand count, its optional outputs included. */
static int gdn_tree_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out, int skip,
                          const char* name) {
    GdnGeom g;
    if (!gdn_geom(p, n_p, "q_len", &g)) return RAD_E_UNSUPPORTED;
    Opd o;
    for (int i = 0; i < skip; ++i) o.skip();
    return o.idx_c({ g.S * g.M }, -2).finish(name, operand, out);
}

SHAPE_FN(gdn_conv_update_tree) {
    if (operand < 10) return ref_gdn_conv_update_shape(p, n_p, operand, out);
    return gdn_tree_shape(p, n_p, operand, out, 10, "gdn_conv_update_tree");
}

SHAPE_FN(gdn_kkt_solve) {
    GdnGeom g;
    if (!gdn_geom(p, n_p, "M", &g)) return RAD_E_UNSUPPORTED;
    Opd o;
    o.t_fill(g.D, { g.M, g.Hk, g.hk }, (uint32_t)RAD_FILL_UNIT_ROW, 0).sig({ g.M, g.Hv });
    /* Non-increasing, never positive, reset at each chunk boundary (see the file header). */
    o.t_fill((uint32_t)RAD_F32, { g.M, g.Hv }, (uint32_t)RAD_FILL_GATE_CUMSUM, g.chunk).cu(g.S )
     .t_fill(g.D, { g.M, g.Hv, g.chunk }, (uint32_t)RAD_FILL_TRI_LOWER, g.chunk);
    return o.finish("gdn_kkt_solve", operand, out);
}

SHAPE_FN(gdn_chunk_scan) {
    GdnGeom g;
    if (!gdn_geom(p, n_p, "M", &g)) return RAD_E_UNSUPPORTED;
    Opd o;
    o.t(g.D, { g.M, g.Hk, g.hk }).t_fill(g.D, { g.M, g.Hk, g.hk }, (uint32_t)RAD_FILL_UNIT_ROW, 0)
     .t(g.D, { g.M, g.Hv, g.hv });
    /* Zero above the diagonal within a chunk, as kkt_solve produces (see the file header). */
    o.t_fill(g.D, { g.M, g.Hv, g.chunk }, (uint32_t)RAD_FILL_TRI_LOWER, g.chunk)
     .t_fill((uint32_t)RAD_F32, { g.M, g.Hv }, (uint32_t)RAD_FILL_GATE_CUMSUM, g.chunk)
     .sig({ g.M, g.Hv }).f32({ g.S, g.Hv, g.hv, g.hk }).cu(g.S ).t(g.D, { g.M, g.Hv, g.hv })
     .f32({ g.S, g.Hv, g.hv, g.hk }).idx_u({ g.S }, g.S);
    return o.finish("gdn_chunk_scan", operand, out);
}

static int gdn_recurrent_tail(const RadParam* p, int n_p, const GdnGeom& g, Opd& o,
                              const char* op, int operand, RadOpdDesc* out) {
    const int64_t T = g.S * g.M;
    o.t(g.D, { T, g.Hv }).t(g.D, { T, g.Hv }).f32({ g.Hv }).f32({ g.Hv });
    if (!gdn_state(p, n_p, g, o)) return RAD_E_UNSUPPORTED;  /* state, state_idx, num_accepted */
    return o.cu(g.S).t(g.D, { T, g.Hv, g.hv }).f32({ g.hv }).t(g.D, { T, g.Hv, g.hv }).skip(2)
        .finish(op, operand, out);
}

SHAPE_FN(gdn_recurrent_update) {
    GdnGeom g;
    if (!gdn_geom(p, n_p, "q_len", &g)) return RAD_E_UNSUPPORTED;
    const int64_t T = g.S * g.M;
    Opd o;
    o.t(g.D, { T, g.Hk, g.hk }).t(g.D, { T, g.Hk, g.hk }).t(g.D, { T, g.Hv, g.hv });
    return gdn_recurrent_tail(p, n_p, g, o, "gdn_recurrent_update", operand, out);
}

SHAPE_FN(gdn_conv_recurrent_update) {
    GdnGeom g;
    if (!gdn_geom(p, n_p, "q_len", &g)) return RAD_E_UNSUPPORTED;
    const int64_t T = g.S * g.M, sl = g.width - 2 + g.M;
    Opd o;
    o.t(g.D, { T, g.conv_dim }).t(g.D, { g.conv_dim, g.width }).skip()
     .t(g.D, { g.S, g.conv_dim, sl }).idx_u({ g.S }, g.S);
    return gdn_recurrent_tail(p, n_p, g, o, "gdn_conv_recurrent_update", operand, out);
}

SHAPE_FN(gdn_recurrent_update_tree) {
    if (operand < 16) return ref_gdn_recurrent_update_shape(p, n_p, operand, out);
    return gdn_tree_shape(p, n_p, operand, out, 16, "gdn_recurrent_update_tree");
}

SHAPE_FN(gdn_conv_recurrent_update_tree) {
    if (operand < 18) return ref_gdn_conv_recurrent_update_shape(p, n_p, operand, out);
    return gdn_tree_shape(p, n_p, operand, out, 18, "gdn_conv_recurrent_update_tree");
}

SHAPE_FN(gdn_gated_rmsnorm) {
    /* One row per (token, head): `M` is tokens x heads and `channels` is head_v, so no head count
     * is needed. */
    const int64_t M  = G("M"), ch = G("channels");
    if (M <= 0 || ch <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    return Opd().t(D, { M, ch }).t(D, { M, ch }).f32({ ch }).t(D, { M, ch })
        .finish("gdn_gated_rmsnorm", operand, out);
}

SHAPE_FN(rda_v_scale) {
    const int64_t M = G("M"), H = G("heads"), D = G("head_v");
    if (M <= 0 || H <= 0 || D <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t Dt = act_dt(p, n_p);
    return Opd().t(Dt, { M, H * D }).f32({ M, H }).f32({ M, H }).t(Dt, { M, H * D })
        .finish("rda_v_scale", operand, out);
}

/* ================================================================== collectives */

SHAPE_FN(all_reduce) {
    const int64_t numel = G("numel");
    if (numel <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    Opd o;
    o.t(D, { numel });                               /* x, INOUT */
    /* `y`, the optional separate destination, is passed: libr4d's two-shot rows are not safe in
     * place and need it (see ref_all_reduce). */
    return o.t(D, { numel }).finish("all_reduce", operand, out);
}

SHAPE_FN(all_gather) {
    const int64_t numel = G("numel"), W = GD("world_size", 1);
    if (numel <= 0 || W <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    return Opd().t(D, { numel }).t(D, { numel * W }).finish("all_gather", operand, out);
}

/* ================================================================== vocabulary edges */

SHAPE_FN(embed_lookup) {
    const int64_t M  = G("M"), ne = G("n_embd"), nv = G("n_vocab"), vo = G("vocab_offset");
    if (M <= 0 || ne <= 0 || nv <= 0 || vo < 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    Opd o;
    /* The range is explicit since `tokens` is operand 0. Ids are global, so the bound is
     * `vocab_offset + nv`: under a shard the draw crosses the slice boundary and exercises the
     * zero-row path. */
    return o.idx({ M }, vo + nv).t(D, { nv, ne }).t(D, { M, ne })
        .finish("embed_lookup", operand, out);
}

/* The quantised gather: the table is E4M3 and the output the activation dtype (`dtype` names the
 * combination, e.g. "w8a16"). `scale` is one element; a normal draw is fine, since the op only
 * multiplies by it. */
SHAPE_FN(embed_lookup_q) {
    const int64_t M  = G("M"), ne = G("n_embd"), nv = G("n_vocab"), vo = G("vocab_offset");
    if (M <= 0 || ne <= 0 || nv <= 0 || vo < 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    return Opd().idx({ M }, vo + nv).fp8({ nv, ne }).t(D, { 1 }).t(D, { M, ne })
        .skip().finish("embed_lookup_q", operand, out);
}

/* The planes as a host tool draws them: i8 codes (no table), a scale per `group` of a row. */
SHAPE_FN(embed_lookup_planes) {
    const int64_t M  = G("M"), ne = G("n_embd"), nv = G("n_vocab");
    const int64_t G  = G("group"), vo = G("vocab_offset");
    if (M <= 0 || ne <= 0 || nv <= 0 || G <= 0 || ne % G || vo < 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    return Opd().idx({ M }, vo + nv).i8({ nv, ne }).t(D, { nv, ne / G })
        .skip().t(D, { M, ne }).finish("embed_lookup_planes", operand, out);
}

SHAPE_FN(logits_gemm) {
    const int64_t M  = G("M"), nv = G("n_vocab"), ne = G("n_embd");
    if (M <= 0 || nv <= 0 || ne <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    Opd o;
    o.t(D, { M, ne }).t(D, { nv, ne });
    /* f32 logits, as every sampler stage reads them. */
    return o.f32({ M, nv }).finish("logits_gemm", operand, out);
}

/* ================================================================== sampling
 *
 * Per-row scalars arrive in the `params` operand (see sample_params_words() for its draw). The
 * other operands:
 *
 *   logits     f32 [M, n_vocab]     cand_idx  i32 [M, n_cand]    token   i32 [M]
 *   history    i32 [M, max_hist]    cand_val  f32 [M, n_cand]    bitmask i32 [M, ceil(nv/32)]
 *   breakers   u8  [M, max_hist]
 *
 * libr4d's shim requires exactly these dtypes (libr4d/r4d_sample_stages_f32.hip). Word-typed
 * operands are i32, never u32 (see sample_params_words()). */

/* The history window width: the deployment sizes the history plane, so this picks a plausible
 * 64. */
enum { REF_SAMPLE_HIST = 64 };
/* The candidate width for `sample_topk`, which reads it off the operand (its parameters carry only
 * `n_vocab`): narrower than the vocabulary, wide enough for the narrowing stages. */
enum { REF_SAMPLE_CAND = 64 };

static int sample_vocab(const RadParam* p, int n_p, int64_t* M, int64_t* nv) {
    *M  = G("M");
    *nv = G("n_vocab");
    return (*M > 0 && *nv > 0) ? RAD_OK : RAD_E_UNSUPPORTED;
}

/* The `params` plane, drawn as requests (see sample_params_words()). The law places each row's
 * history window inside a plane `hist` wide and its `mask_row` among `mask_rows` bitmask rows; 0
 * for an op without that plane. */
static void sample_params(Opd& o, int64_t M, int64_t hist, int64_t mask_rows) {
    RadOpdDesc* d = o.push();
    Opd::shape(d, (uint32_t)RAD_F32, { M, sample_params_words() });
    d->fill       = (uint32_t)RAD_FILL_SAMPLE_PARAMS;
    d->fill_chunk = hist;
    d->idx_max    = mask_rows;
}

/* Shared logits + params preamble for vocab-domain sampler ops (optional history plane). */
static int sample_vocab_opd(const RadParam* p, int n_p, int64_t hist, int64_t mask_rows,
                            int64_t* M_out, int64_t* nv_out, Opd& o) {
    if (sample_vocab(p, n_p, M_out, nv_out) < 0) return RAD_E_UNSUPPORTED;
    o.f32({ *M_out, *nv_out });
    sample_params(o, *M_out, hist, mask_rows ? *M_out : 0);
    if (hist) o.t_idx({ *M_out, hist }, *nv_out, -1, (uint32_t)RAD_OPD_F_IDX_HISTORY);
    return RAD_OK;
}

/* sample_penalties and sample_dry share logits, params and history. The history is real token ids
 * in [0, n_vocab) that repeat as text does (RAD_OPD_F_IDX_HISTORY). DRY's optional breaker plane is
 * passed with about half its positions marked, so the exemption runs as well as the penalty. */
static int penalty_shape(const RadParam* p, int n_p, int operand, const char* op,
                         bool breakers, RadOpdDesc* out) {
    int64_t M = 0, nv = 0;
    Opd o;
    if (sample_vocab_opd(p, n_p, REF_SAMPLE_HIST, 0, &M, &nv, o) < 0) return RAD_E_UNSUPPORTED;
    if (breakers)                                                   /* breakers, optional */
        o.t_idx_dt((uint32_t)RAD_U8, { M, (int64_t)REF_SAMPLE_HIST }, 2, -1, 0);
    return o.finish(op, operand, out);
}

SHAPE_FN(sample_penalties) {
    return penalty_shape(p, n_p, operand, "sample_penalties", false, out);
}
SHAPE_FN(sample_dry) { return penalty_shape(p, n_p, operand, "sample_dry", true, out); }

/* The n-gram ban reads the same history the two penalty stages do and writes the logits in place,
 * plus `ngram` ({n-gram length, window} i32 pair per row) and optional `whitelist` bitmask. */
SHAPE_FN(sample_ngram_ban) {
    int64_t M = 0, nv = 0;
    Opd o;
    if (sample_vocab_opd(p, n_p, REF_SAMPLE_HIST, 0, &M, &nv, o) < 0) return RAD_E_UNSUPPORTED;
    return o.idx({ M, 2 }, 64).i32({ M, (nv + 31) / 32 }).finish("sample_ngram_ban", operand, out);
}

SHAPE_FN(sample_temp) {
    int64_t M = 0, nv = 0;
    Opd o;
    if (sample_vocab_opd(p, n_p, 0, 0, &M, &nv, o) < 0) return RAD_E_UNSUPPORTED;
    return o.finish("sample_temp", operand, out);
}

SHAPE_FN(sample_mask) {
    int64_t M = 0, nv = 0;
    Opd o;
    if (sample_vocab_opd(p, n_p, 0, 1, &M, &nv, o) < 0) return RAD_E_UNSUPPORTED;
    return o.i32({ M, (nv + 31) / 32 }).finish("sample_mask", operand, out);
}

SHAPE_FN(sample_logit_bias) {
    const int64_t M = gi(p, n_p, "M", 0), nv = gi(p, n_p, "n_vocab", 0);
    if (M <= 0 || nv <= 0) return RAD_E_UNSUPPORTED;
    return Opd().f32({ M, nv }).idx({ M }, nv).sig({ M }).finish("sample_logit_bias", operand, out);
}

SHAPE_FN(sample_argmax) {
    int64_t M = 0, nv = 0;
    Opd o;
    if (sample_vocab_opd(p, n_p, 0, 0, &M, &nv, o) < 0) return RAD_E_UNSUPPORTED;
    return o.i32({ M }).finish("sample_argmax", operand, out);
}

SHAPE_FN(sample_logprobs) {
    int64_t M = 0, nv = 0;
    const int64_t k = G("k");
    Opd o;
    if (k <= 0 || sample_vocab_opd(p, n_p, 0, 0, &M, &nv, o) < 0) return RAD_E_UNSUPPORTED;
    return o.f32({ M, 2 + 2 * k }).finish("sample_logprobs", operand, out);
}

SHAPE_FN(sample_topk) {
    int64_t M = 0, nv = 0;
    Opd o;
    if (sample_vocab_opd(p, n_p, 0, 0, &M, &nv, o) < 0) return RAD_E_UNSUPPORTED;
    const int64_t nc = nv < (int64_t)REF_SAMPLE_CAND ? nv : (int64_t)REF_SAMPLE_CAND;
    return o.i32({ M, nc }).f32({ M, nc }).i32({ M, 2 * nc }).finish("sample_topk", operand, out);
}

/* The four narrowing stages and sample_pick share (cand_idx, cand_val, params). */
static int cand_shape(const RadParam* p, int n_p, int operand, const char* op, bool with_tok,
                      RadOpdDesc* out) {
    const int64_t M = G("M"), nc = G("n_cand");
    if (M <= 0 || nc <= 0) return RAD_E_UNSUPPORTED;
    Opd o;
    o.idx({ M, nc }, nc).f32({ M, nc });
    sample_params(o, M, 0, 0);
    if (with_tok) o.i32({ M });
    return o.finish(op, operand, out);
}

SHAPE_FN(sample_topp)    { return cand_shape(p, n_p, operand, "sample_topp", false, out); }
SHAPE_FN(sample_minp)    { return cand_shape(p, n_p, operand, "sample_minp", false, out); }
SHAPE_FN(sample_typical) { return cand_shape(p, n_p, operand, "sample_typical", false, out); }
SHAPE_FN(sample_xtc)     { return cand_shape(p, n_p, operand, "sample_xtc", false, out); }
SHAPE_FN(sample_pick)    { return cand_shape(p, n_p, operand, "sample_pick", true, out); }

/* sample_merge_topk is declined: `gathered` packs (u32 id, f32 logit) by bit pattern and
 * `world_size` is not a parameter. */
DEF_UNSUP(sample_merge_topk)

/* ================================================================== image generation (ref_gen.cpp)
 *
 * Lane ops are described over REF_LANES lanes and image ops at a chosen picture shape (below);
 * gather_rows2 declines. */
SHAPE_FN(ln_mod) {
    const int64_t M = G("M"), n = G("n");
    const uint32_t D = act_dt(p, n_p);
    return Opd().t(D, { M, n }).t(D, { 1, n }).cu(1).t(D, { M, n }).finish("ln_mod", operand, out);
}
/* rms_mod's branch and gate are passed when `gated`, and absent otherwise. */
SHAPE_FN(rms_mod) {
    const int64_t M = G("M"), n = G("n");
    const uint32_t D = act_dt(p, n_p);
    Opd o;
    if (G("gated")) {
        o.t(D, { M, n }).t(D, { 1, n });
    } else o.skip(2);
    o.t(D, { 1, 2 * n });                                     /* s: [shift | scale] */
    /* A LayerNorm without a gain passes none, and no norm takes none. */
    const char* nk = gs(p, n_p, "norm");
    if (nk && (std::strcmp(nk, "layer") == 0 || std::strcmp(nk, "none") == 0)) o.skip();  /* w */
    else                                     o.t(D, { n });  /* w */
    return o.cu(1).t(D, { M, n }).t(D, { M, n }).skip().finish("rms_mod", operand, out);
}
SHAPE_FN(rms_mod_had_quant_i8g) {
    const int64_t M = G("M"), n = G("n"), grp = G("group");
    if (M <= 0 || n <= 0 || grp <= 0 || (grp & (grp - 1)) || n % grp) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    Opd o;
    if (G("gated")) {
        o.t(D, { M, n }).t(D, { 1, n });
    } else o.skip(2);
    o.t(D, { 1, 2 * n });                                     /* s: [shift | scale] */
    const char* nk = gs(p, n_p, "norm");
    if (nk && (std::strcmp(nk, "layer") == 0 || std::strcmp(nk, "none") == 0)) o.skip();  /* w */
    else                                     o.t(D, { n });  /* w */
    return o.cu(1).t(D, { M, n }).t((uint32_t)RAD_I8, { M, n })
        .t((uint32_t)RAD_F32, { M, scale_groups(n, grp) }).t(D, { M, n }).skip()
        .finish("rms_mod_had_quant_i8g", operand, out);
}
/* The sampler's three scalars in (0, 1), the state f32. */
SHAPE_FN(flow_x0_step) {
    const int64_t M = G("M"), n = G("n");
    return Opd().t(act_dt(p, n_p), { M, n }).sig({ 1 }, 3).f32({ M, n })
        .finish("flow_x0_step", operand, out);
}
SHAPE_FN(flow_res_multistep) {
    const int64_t M = G("M"), n = G("n");
    return Opd().t(act_dt(p, n_p), { M, n }).f32({ M, n }).sig({ 1 }, 5).f32({ M, n })
        .finish("flow_res_multistep", operand, out);
}
SHAPE_ALIAS(gate_add, ln_mod)
SHAPE_FN(timestep_embed) {
    const int64_t M = G("M"), n = G("n"), G = G("curve");
    Opd o;
    o.sig({ M }).t(act_dt(p, n_p), { M, n });
    if (G > 0) o.f32({ G, n }); else o.skip();        /* table */
    return o.finish("timestep_embed", operand, out);
}
/* a signed index: half its draw would have to be negative */
DEF_UNSUP(gather_rows2)
/* ---- the per-lane ops. A lane is one image's slot of a state buffer, `stride` rows apart; each
 * entry reads or writes its own lane. Four lanes leaves some untouched, so a write into the wrong
 * lane shows up. Entries are as many as M needs at `stride` rows each, split by cu_seqlens. */
enum { REF_LANES = 4 };
static int64_t lane_entries(const RadParam* p, int n_p, int64_t M, int64_t stride) {
    const int64_t s = n_seq_of(p, n_p), need = (M + stride - 1) / stride;
    return std::min<int64_t>(std::max(s, need), REF_LANES);
}

SHAPE_FN(lane_gather) {
    const int64_t M = G("M"), n = G("n"), st = G("stride");
    if (M <= 0 || n <= 0 || st <= 0) return RAD_E_UNSUPPORTED;
    const int64_t S = lane_entries(p, n_p, M, st);
    if (M > S * st) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    return Opd().t(D, { REF_LANES * st, n }).idx({ S }, REF_LANES).cu(S).t(D, { M, n })
        .finish("lane_gather", operand, out);
}

SHAPE_FN(lane_store) {
    const int64_t M = G("M"), n = G("n"), st = G("stride");
    if (M <= 0 || n <= 0 || st <= 0 || M > st) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    Opd o;
    o.t(D, { M, n });                                         /* src */
    /* Distinct, two of the four: one image stored to the lanes of its guided pair. */
    return o.idx_u({ 2 }, REF_LANES).t(D, { REF_LANES * st, n }).finish("lane_store", operand, out);
}

SHAPE_FN(randn_lanes) {
    const int64_t M = G("M"), n = G("n"), st = G("stride");
    if (M <= 0 || n <= 0 || st <= 0) return RAD_E_UNSUPPORTED;
    const int64_t S = lane_entries(p, n_p, M, st);
    if (M > S * st) return RAD_E_UNSUPPORTED;
    Opd o;
    /* Flags drawn over six bits, so only some entries are first steps, some from a
     * picture. */
    o.idx({ S }, 64).idx({ 2 * S }, (int64_t)1 << 30);
    /* Distinct: two first steps in one lane would be a race between their seeds. */
    o.idx_u({ S }, REF_LANES).cu(S).bf16({ REF_LANES * st, n });
    o.f32({ S }).bf16({ REF_LANES * st, n });
    return o.finish("randn_lanes", operand, out);
}

static bool lane_pair_geom(const RadParam* p, int n_p, int64_t* M, int64_t* n, int64_t* st,
                           int64_t* S) {
    *M = G("M"); *n = G("n"); *st = G("stride");
    if (*M <= 0 || *n <= 0 || *st <= 0) return false;
    *S = (*M % 2 == 0 && *M / 2 <= *st) ? 2 : 1;
    return *M <= *S * *st;
}

SHAPE_FN(flow_euler) {
    int64_t M, n, st, S;
    const int64_t renorm = GD("renorm", 0);
    if (!lane_pair_geom(p, n_p, &M, &n, &st, &S) || (renorm != 0 && renorm != 1))
        return RAD_E_UNSUPPORTED;
    return Opd().bf16({ M, n }).f32({ S }).f32({ S }).f32({ S }).idx({ S }, S)
        .idx_u({ S }, REF_LANES).idx({ S }, 8).idx({ 2 * S }, (int64_t)1 << 30).cu(S)
        .bf16({ REF_LANES * st, n }).f32({ REF_LANES * st }).bf16({ REF_LANES * st, n })
        .bf16({ REF_LANES * st, n }).finish("flow_euler", operand, out);
}

/* flow_sampler over flow_euler's entries, plus what er_sde adds: the two sigmas back it reads
 * (sigma_prev, sigma_prev2), the per-entry sampler id and step, and the f32 history -- the lane's
 * last clean estimate and its first derivative, twice the state's rows. state and preview take the
 * activation dtype (bf16 or f32); hist is f32. */
SHAPE_FN(flow_sampler) {
    int64_t M, n, st, S;
    if (!lane_pair_geom(p, n_p, &M, &n, &st, &S)) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    return Opd().t(D, { M, n })
        .f32({ S }).f32({ S }).f32({ S }).f32({ S }).f32({ S })
        .idx({ S }, S).idx_u({ S }, REF_LANES).idx({ S }, 8)
        .idx({ 2 * S }, (int64_t)1 << 30).idx({ S }, 4).idx({ S }, 64)
        .cu(S)
        .t(D, { REF_LANES * st, n }).f32({ 2 * REF_LANES * st, n })
        .t(D, { REF_LANES * st, n })
        .bf16({ REF_LANES * st, n }).f32({ REF_LANES * st })
        .finish("flow_sampler", operand, out);
}

/* The k-diffusion sampler's two ops over flow_euler's entries: two equal-length entries where M
 * allows, the lanes f32, sigmas drawn in (0, 1) so every logarithm and root is of a positive
 * value. Flags draw only the first step (bit 1): the preview needs its optional operand and
 * neither op repaints; the hand-written cases take the rest. */
SHAPE_FN(kd_input) {
    int64_t M, n, st, S;
    if (!lane_pair_geom(p, n_p, &M, &n, &st, &S)) return RAD_E_UNSUPPORTED;
    return Opd().sig({ S }).idx({ S }, S).idx_u({ S }, REF_LANES).idx({ S }, 2)
        .idx({ 2 * S }, (int64_t)1 << 30).cu(S).f32({ REF_LANES * st, n })
        .t(act_dt(p, n_p), { M, n }).finish("kd_input", operand, out);
}

SHAPE_FN(kd_step) {
    int64_t M, n, st, S;
    if (!lane_pair_geom(p, n_p, &M, &n, &st, &S)) return RAD_E_UNSUPPORTED;
    return Opd().t(act_dt(p, n_p), { M, n }).sig({ S }, 3).f32({ S }).idx({ S }, S)
        .idx_u({ S }, REF_LANES).idx({ S }, 2).idx({ 2 * S }, (int64_t)1 << 30)
        .idx({ S }, 3).idx({ S }, 64).cu(S).t_n((uint32_t)RAD_F32, { REF_LANES * st, n }, 3)
        .finish("kd_step", operand, out);
}

/* ---- an image decoder's convolutions and shortcuts. Sizes are read off the operands and M counts
 * output pixels, so this picks eight columns where M allows (a row with both edges and an interior)
 * and the input that produces that output; otherwise it declines. */
static int64_t cols_for(int64_t M, int64_t mult) {
    for (int64_t w = 8; w >= 1; w /= 2)
        if (w % mult == 0 && M % w == 0 && (M / w) % mult == 0) return w;
    return 0;
}

static bool nhwc_geom(const RadParam* p, int n_p, int64_t* cin, int64_t* k, int64_t* Ho,
                      int64_t* Wo, int64_t* Hi, int64_t* Wi) {
    const int64_t M = G("M"), stride = GD("stride", 1), up = GD("up", 1), dil = GD("dil", 1);
    *cin = G("cin"); *k = G("k");
    const char* pad = gs(p, n_p, "pad");
    if (M <= 0 || *cin <= 0 || *k <= 0 || stride <= 0 || up <= 0 || dil <= 0) return false;
    const int64_t ke = dil * (*k - 1) + 1;
    const int64_t pads = (pad && !std::strcmp(pad, "down")) ? 1 : 2 * dil * (*k / 2);
    *Wo = cols_for(M, 1);
    *Ho = *Wo ? M / *Wo : 0;
    if (!*Wo) return false;
    const int64_t Hv = (*Ho - 1) * stride + ke - pads, Wv = (*Wo - 1) * stride + ke - pads;
    if (Hv <= 0 || Wv <= 0 || Hv % up || Wv % up ||
        (Hv + pads - ke) / stride + 1 != *Ho || (Wv + pads - ke) / stride + 1 != *Wo)
        return false;
    *Hi = Hv / up; *Wi = Wv / up;
    return true;
}

SHAPE_FN(conv2d_nhwc) {
    int64_t cin, k, Ho, Wo, Hi, Wi;
    const int64_t cout = G("cout");
    if (cout <= 0 || !nhwc_geom(p, n_p, &cin, &k, &Ho, &Wo, &Hi, &Wi)) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    return Opd().t(D, { Hi, Wi * cin }).t(D, { cout, cin, k, k }).t(D, { cout })
        .t(D, { Ho, Wo * cout }).finish("conv2d_nhwc", operand, out);
}

/* conv2d_nhwc's geometry with the receptive fields as y's rows: M output pixels of cin k k
 * values. */
SHAPE_FN(im2col_nhwc) {
    int64_t cin, k, Ho, Wo, Hi, Wi;
    if (!nhwc_geom(p, n_p, &cin, &k, &Ho, &Wo, &Hi, &Wi)) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    return Opd().t(D, { Hi, Wi * cin }).t(D, { Ho * Wo, cin * k * k })
        .finish("im2col_nhwc", operand, out);
}

/* M output pixels, eight a row where M allows, from the input whose ceil-mode windows give them. */
SHAPE_FN(max_pool_nhwc) {
    const int64_t M = G("M"), cin = G("cin"), k = G("k"), st = G("stride");
    if (M <= 0 || cin <= 0 || k <= 0 || st <= 0) return RAD_E_UNSUPPORTED;
    const int64_t Wo = cols_for(M, 1), Ho = Wo ? M / Wo : 0;
    if (!Wo) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    return Opd().t(D, { (Ho - 1) * st + k, ((Wo - 1) * st + k) * cin }).t(D, { M, cin })
        .finish("max_pool_nhwc", operand, out);
}

SHAPE_FN(d2s_add) {
    const int64_t M = G("M"), cin = G("cin"), cout = G("cout");
    if (M <= 0 || cin <= 0 || cout <= 0) return RAD_E_UNSUPPORTED;
    const int64_t Wo = cols_for(M, 2);
    if (!Wo) return RAD_E_UNSUPPORTED;
    const int64_t Ho = M / Wo;
    const uint32_t D = act_dt(p, n_p);
    return Opd().t(D, { Ho / 2, (Wo / 2) * cin }).t(D, { Ho, Wo * cout })
        .finish("d2s_add", operand, out);
}

SHAPE_FN(s2d_avg_add) {
    const int64_t M = G("M"), cin = G("cin"), cout = G("cout");
    if (M <= 0 || cin <= 0 || cout <= 0) return RAD_E_UNSUPPORTED;
    const int64_t Wo = cols_for(M, 1), Ho = Wo ? M / Wo : 0;
    if (!Wo) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    return Opd().t(D, { 2 * Ho, 2 * Wo * cin }).t(D, { Ho, Wo * cout })
        .finish("s2d_avg_add", operand, out);
}

/* ---- attention over a paged prefix and the step's own rows. The prefix is `ctx` deep, else 37
 * (two whole blocks and part of a third at block size 16), exercising the block walk and the
 * partial block. */
SHAPE_FN(attn_prefix_self) {
    const int64_t M   = G("q_len"), hd  = G("head_dim"), bs  = GD("block_size", 16);
    const int64_t gqa = GD("gqa", 1), nh  = GD("n_head", gqa);
    if (M <= 0 || hd <= 0 || bs <= 0 || gqa <= 0 || nh <= 0 || nh % gqa) return RAD_E_UNSUPPORTED;
    const int64_t kvh = nh / gqa, S = n_seq_of(p, n_p);
    int64_t P = G("ctx");
    if (P <= 0) P = 37;
    const int64_t max_blocks = (P + bs - 1) / bs;
    const uint32_t Q  = act_dt(p, n_p);
    const uint32_t kv = dt_parse(gs(p, n_p, "kv_dtype"));
    const uint32_t KV = kv == (uint32_t)RAD_DT_INVALID ? Q : kv;
    /* `max_ctx` 0 declares the prefix-free form: no cache, block table or prefix lengths. */
    const bool pre = GD("max_ctx", -1) != 0;
    const char* pv = gs(p, n_p, "pv");
    const bool pv8 = pv && !std::strcmp(pv, "fp8");
    if (pv8 && pre) return RAD_E_UNSUPPORTED;
    Opd o;
    o.t(Q,  { M, nh, hd }).t(Q,  { M, kvh, hd }).t(pv8 ? (uint32_t)RAD_F8E4M3 : Q, { M, kvh, hd });
    if (pre) {
        o.t(KV, { S * max_blocks, kvh, bs, 2 * hd })
         .idx({ S, max_blocks }, S * max_blocks).idx_c({ S }, P);
    } else o.skip(3);
    o.cu(S).skip(2);
    const char* qk = gs(p, n_p, "qk");
    if (qk && !std::strcmp(qk, "i8")) {
        o.i8({ M, kvh, hd }).f32({ M, kvh });
    } else o.skip(2);
    o.t(Q,  { M, nh, hd });                                   /* out */
    if (pv8) o.f32({ kvh * hd });            /* v_scale: one a column */
    else     o.skip();
    return o.finish("attn_prefix_self", operand, out);
}

DEF_UNARY(chan_affine)
SHAPE_ALIAS(l2norm_chan, rmsnorm)
SHAPE_FN(to_rgba8) {
    const int64_t M = G("M"), n = G("n");
    return Opd().t(act_dt(p, n_p), { M, n }).u8({ M, n }).finish("to_rgba8", operand, out);
}
DEF_UNARY(gelu_tanh)
DEF_UNARY(gelu_quick)
SHAPE_ALIAS(scatter_add_rows, scatter_rows)
DEF_BINARY(add_scaled)
/* M counts output pixels: eight columns where M allows, and the input that unshuffles to them. */
SHAPE_FN(pixel_unshuffle) {
    const int64_t M = G("M"), C = G("C"), r = G("r");
    if (M <= 0 || C <= 0 || r <= 0) return RAD_E_UNSUPPORTED;
    const int64_t Wo = cols_for(M, 1), Ho = Wo ? M / Wo : 0;
    if (!Wo) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    Opd o;
    o.t(D, { Ho * r, Wo * r * C });                           /* x */
    o.t(D, { Ho, Wo * C * r * r });                           /* y */
    return o.finish("pixel_unshuffle", operand, out);
}
/* M counts input pixels: eight columns where M allows; the residual drawn too. */
SHAPE_FN(pixel_shuffle) {
    const int64_t M = G("M"), C = G("C"), r = G("r");
    if (M <= 0 || C <= 0 || r <= 0) return RAD_E_UNSUPPORTED;
    const int64_t W = cols_for(M, 1), H = W ? M / W : 0;
    if (!W) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    Opd o;
    o.t(D, { H, W * C * r * r });                             /* x */
    o.t(D, { H, W * C });                                     /* res */
    o.t(D, { H * r, W * r * C });                             /* y */
    return o.finish("pixel_shuffle", operand, out);
}
/* An image of `width` columns held as rows; M its pixels. */
SHAPE_FN(conv2d_dw) {
    const int64_t M = G("M"), n = G("n"), k = GD("k", 3), width = G("width");
    if (M <= 0 || n <= 0 || k <= 0 || width <= 0 || M % width) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    Opd o;
    o.t(D, { M, n });                                         /* x */
    o.t(D, { n, k * k });                                     /* w */
    o.t(D, { n });                                            /* b */
    o.t(D, { M, n });                                         /* g */
    o.t(D, { M, n });                                         /* y */
    return o.finish("conv2d_dw", operand, out);
}
SHAPE_FN(attn_swin) {
    const int64_t M = G("M"), hd = G("head_dim"), nh = G("n_head"), width = G("width");
    const int64_t wh = G("win_h"), ww = G("win_w");
    if (M <= 0 || hd <= 0 || nh <= 0 || width <= 0 || wh <= 0 || ww <= 0 || M % width ||
        (M / width) % wh || width % ww)
        return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    Opd o;
    o.t(D, { M, nh * hd });                                   /* q */
    o.t(D, { M, nh * hd });                                   /* k */
    o.t(D, { M, nh * hd });                                   /* v */
    o.t((uint32_t)RAD_F32, { (2 * wh - 1) * (2 * ww - 1), nh });  /* bias */
    o.t(D, { M, nh * hd });                                   /* out */
    return o.finish("attn_swin", operand, out);
}
SHAPE_FN(attn_xca_map) {
    const int64_t M = G("M"), hd = G("head_dim"), nh = G("n_head");
    if (M <= 0 || hd <= 0 || nh <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    Opd o;
    o.t(D, { M, nh * hd });                                   /* q */
    o.t(D, { M, nh * hd });                                   /* k */
    o.t((uint32_t)RAD_F32, { nh });                           /* temp */
    o.t((uint32_t)RAD_F32, { nh * hd, hd });                  /* A */
    return o.finish("attn_xca_map", operand, out);
}
SHAPE_FN(attn_xca_apply) {
    const int64_t M = G("M"), hd = G("head_dim"), nh = G("n_head");
    if (M <= 0 || hd <= 0 || nh <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    Opd o;
    o.t_fill((uint32_t)RAD_F32, { nh * hd, hd }, (uint32_t)RAD_FILL_SIGMOID, 0);  /* A */
    o.t(D, { M, nh * hd });                                   /* v */
    o.t(D, { M, nh * hd });                                   /* out */
    return o.finish("attn_xca_apply", operand, out);
}
SHAPE_FN(gate_mix) {
    const int64_t M = G("M"), n = G("n");
    if (M <= 0 || n <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    Opd o;
    o.t(D, { M, n });                                         /* a */
    o.t_fill(D, { 1, n }, (uint32_t)RAD_FILL_SIGMOID, 0);     /* gc */
    o.t(D, { M, n });                                         /* b */
    o.t_fill(D, { M, 1 }, (uint32_t)RAD_FILL_SIGMOID, 0);     /* gr */
    o.t(D, { M, n });                                         /* y */
    return o.finish("gate_mix", operand, out);
}

/* ================================================================== video generation
 *
 * The request's geometry is a device operand, and a description can only draw an index operand
 * as one value throughout, so every axis of `geom` is one extent c: a c x c x c grid (and, for
 * vtile_stitch, a chunk that is its video's first and last). The ranged M is the output's rows;
 * an M below what the grid writes declines, and rows past it are left as drawn. */

/* The tiles split_tiles (ref_video.cpp) lays over `len` latent units, 0 where none fit. */
static int64_t tile_count(int64_t len, int64_t tile, int64_t overlap) {
    if (len <= 0 || tile <= 0 || overlap < 0 || overlap >= tile) return 0;
    if (tile >= len) return len == tile ? 1 : 0;
    int64_t nt = (len + tile - 1) / tile;
    while (tile * nt - overlap * (nt - 1) - len < 0) ++nt;
    return nt;
}

/* The encoder's split (ref_video.cpp split_tiles_axis) over one axis: the tile count and the
 * tiles' extent sum along it, a lone tile short of `tile` if the axis is. -1 where the split
 * refuses. The drawn encode planes are `axis_len` long, so the shape fns can size the tile
 * operands exactly. */
static int64_t axis_split(int64_t len, int64_t tile, int64_t overlap, int64_t* ext) {
    if (len <= 0 || tile <= 0 || overlap < 0 || overlap >= tile) return -1;
    if (tile >= len) {
        *ext = len;
        return 1;
    }
    const int64_t nt = tile_count(len, tile, overlap);
    /* The extents telescope: sum of the tiles = len + sum of the overlaps = `tile` nt. */
    *ext = tile * nt;
    return nt;
}

/* A 2 x 2 x 2 grid of patches. */
SHAPE_FN(patch_unfold) {
    const int64_t M = G("M"), C = G("C"), pt = G("pt"), ph = G("ph"), pw = G("pw");
    const int64_t c = 2, vol = pt * ph * pw;
    if (C <= 0 || pt <= 0 || ph <= 0 || pw <= 0 || M < c * c * c * vol) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    return Opd().t(D, { c * c * c, C * vol }).idx_c({ 3 }, c).t(D, { M, C })
        .finish("patch_unfold", operand, out);
}

/* A latent of `frames` frames, as tall and as wide as it is long. */
SHAPE_FN(vtile_gather) {
    const int64_t M = G("M"), n = G("n"), tile = G("tile"), ov = G("overlap"), c = G("frames");
    const int64_t period = G("period"), n_reg = G("n_reg"), nt = tile_count(c, tile, ov);
    if (n <= 0 || nt <= 0 || n_reg < 0 || period < c * tile * tile + n_reg ||
        M < nt * nt * period)
        return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    return Opd().t(D, { c * c * c, n }).t(D, { n_reg > 0 ? n_reg : 1, n }).idx_c({ 3 }, c)
        .t(D, { M, n }).finish("vtile_gather", operand, out);
}

/* The smallest grid the chunk's frames and the tile fit. */
SHAPE_FN(vtile_stitch) {
    const int64_t M = G("M"), tile = G("tile"), ov = G("overlap"), S = G("scale");
    const int64_t pt = G("pt"), skip = G("skip"), keep = G("keep"), blend = G("blend");
    const int64_t period = G("period");
    if (tile <= 0 || S <= 0 || pt <= 0 || skip < 0 || keep <= 0 || blend < 0 || blend > keep)
        return RAD_E_UNSUPPORTED;
    const int64_t c = std::max(tile, (2 * skip + keep + blend + pt - 1) / pt);
    const int64_t nt = tile_count(c, tile, ov), npx = c * S * c * S;
    if (nt <= 0 || period < c * tile * tile || M < (keep + blend) * npx) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    return Opd().t(D, { nt * nt * period, 3 * pt * S * S }).idx_c({ 5 }, c)
        .t(D, { blend > 0 ? blend * npx : 1, 3 }).u8({ M, 3 }).finish("vtile_stitch", operand, out);
}

SHAPE_FN(grid_pos3) {
    const int64_t M = G("M");
    if (M <= 0) return RAD_E_UNSUPPORTED;
    return Opd().f32({ 3, M }).finish("grid_pos3", operand, out);
}

SHAPE_FN(sol_gather) {
    const int64_t M = G("M"), n = G("n");
    if (n <= 0 || M < 6) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    return Opd().t(D, { 1, n }).t(D, { 4, n }).idx_c({ 3 }, 1).t(D, { M, n })
        .finish("sol_gather", operand, out);
}

SHAPE_FN(sol_pos3) {
    const int64_t M = G("M"), win = G("win");
    if (M <= 0 || win <= 0) return RAD_E_UNSUPPORTED;
    return Opd().idx_c({ 3 }, 1).f32({ 3, M }).finish("sol_pos3", operand, out);
}

SHAPE_FN(sol_cu) {
    const int64_t M = G("M");
    if (M < 2) return RAD_E_UNSUPPORTED;
    return Opd().idx_c({ 3 }, 1).i32({ M }).finish("sol_cu", operand, out);
}

SHAPE_FN(sol_perm) {
    const int64_t M = G("M"), n = G("n"), win = G("win");
    const bool globals = gi(p, n_p, "globals", 0) != 0;
    if (n <= 0 || win <= 0 || M < (globals ? 6 : 1)) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    return Opd().t(D, { M + 5, n }).idx_c({ 3 }, 1).t(D, { M, n }).finish("sol_perm", operand, out);
}

SHAPE_FN(sol_unperm) {
    const int64_t M = G("M"), n = G("n"), win = G("win");
    const bool globals = gi(p, n_p, "globals", 0) != 0;
    if (n <= 0 || win <= 0 || M < 1) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    return Opd().t(D, { M + (globals ? 5 : 0), n }).idx_c({ 3 }, 1).t(D, { M, n })
        .finish("sol_unperm", operand, out);
}

SHAPE_FN(sol_wcu) {
    const int64_t M = G("M"), win = G("win");
    if (M < 2 || win <= 0) return RAD_E_UNSUPPORTED;
    return Opd().idx_c({ 3 }, 1).i32({ M }).finish("sol_wcu", operand, out);
}

SHAPE_FN(sol_qkv_perm) {
    const int64_t M = G("M"), hd = G("head_dim"), nh = G("n_head");
    if (hd <= 0 || nh <= 0 || M < 1) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    return Opd().t(D, { M, 3 * nh * hd }).t(D, { M, 3 * nh * hd })
        .finish("sol_qkv_perm", operand, out);
}

SHAPE_FN(sol_stitch) {
    const int64_t M = G("M"), S = G("scale"), pt = G("pt");
    if (S <= 0 || pt < 4 || M < (pt - 3) * S * S) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    return Opd().t(D, { 6, 3 * pt * S * S }).idx_c({ 3 }, 1).u8({ M, 3 })
        .finish("sol_stitch", operand, out);
}

/* ---- the latent upscaler. A volume is c x c x c voxels, c the largest whose cube M holds (the
 * ranged M is the output's rows), so a 3 x 3 x 3 volume and up has an interior voxel. Every geom
 * entry being c, resize_bilinear's description is the identity resize; its hand cases resize. */
static int64_t cube_side(int64_t M) {
    int64_t c = 0;
    while ((c + 1) * (c + 1) * (c + 1) <= M) ++c;
    return c;
}

/* M counts pixels: a cube of side c, c frames of c x c at dilation c. */
SHAPE_FN(wavelet_blur) {
    const int64_t M = G("M"), n = G("n"), c = cube_side(M);
    if (c <= 0 || n <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    return Opd().t(D, { c * c * c, n }).idx_c({ 4 }, c).t(D, { c * c * c, n })
        .finish("wavelet_blur", operand, out);
}
SHAPE_FN(conv3d_ndhwc) {
    const int64_t M = G("M"), cin = G("cin"), cout = G("cout");
    const int64_t k = G("k"), kt = G("kt"), c = cube_side(M);
    if (c <= 0 || cin <= 0 || cout <= 0 || k <= 0 || kt <= 0 || !(k & 1) || !(kt & 1))
        return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    return Opd().t(D, { c * c * c, cin }).t(D, { cout, cin, kt, k, k }).t(D, { cout })
        .idx_c({ 3 }, c).t(D, { M, cout }).t(D, { M, cout }).finish("conv3d_ndhwc", operand, out);
}

/* The modulated form; `stats` at the size the op requires. */
SHAPE_FN(group_norm) {
    const int64_t M = G("M"), n = G("n"), G = G("groups");
    if (M <= 0 || n <= 0 || G <= 0 || n % G) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    return Opd().t(D, { M, n }).t(D, { n }).t(D, { n }).t(D, { 2 * n })
        .f32({ G * (2 + 3 * 1024) }).t(D, { M, n }).finish("group_norm", operand, out);
}

SHAPE_FN(seg_groupnorm) {
    const int64_t M = G("M"), n = G("n");
    if (M <= 0 || n <= 0) return RAD_E_UNSUPPORTED;
    const int64_t S = n_seq_of(p, n_p);
    const uint32_t D = act_dt(p, n_p);
    return Opd().t(D, { M, n }).t(D, { n }).t(D, { n }).cu(S).t(D, { M }).t(D, { M, n })
        .finish("seg_groupnorm", operand, out);
}

SHAPE_FN(subframe_expand) {
    const int64_t M = G("M"), n = G("n"), mult = G("mult");
    if (M <= 0 || n <= 0 || mult <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    return Opd().t(D, { M, n }).t(D, { mult, n }).t(D, { M * mult, n })
        .finish("subframe_expand", operand, out);
}

SHAPE_FN(tconv_dw) {
    const int64_t M = G("M"), n = G("n"), k = G("k"), c = cube_side(M);
    if (c <= 0 || n <= 0 || k <= 0 || !(k & 1)) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    return Opd().t(D, { c * c * c, n }).t(D, { n, 1, k, 1, 1 }).t(D, { n }).idx_c({ 3 }, c)
        .t(D, { M, n }).finish("tconv_dw", operand, out);
}

SHAPE_FN(resize_bilinear) {
    const int64_t M = G("M"), n = G("n"), c = cube_side(M);
    if (c <= 0 || n <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    return Opd().t(D, { c * c * c, n }).idx_c({ 5 }, c).t(D, { M, n })
        .finish("resize_bilinear", operand, out);
}

/* patch_unfold's 2 x 2 x 2 grid of patches, folded. */
SHAPE_FN(patch_fold) {
    const int64_t M = G("M"), C = G("C"), pt = G("pt"), ph = G("ph"), pw = G("pw");
    const int64_t c = 2, vol = pt * ph * pw;
    if (C <= 0 || pt <= 0 || ph <= 0 || pw <= 0 || M < c * c * c) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    return Opd().t(D, { c * c * c * vol, C }).idx_c({ 3 }, c)
        .f32({ M, C * vol }).finish("patch_fold", operand, out);
}

/* sigma in (0, 1); the latent f32. */
SHAPE_FN(flow_renoise) {
    const int64_t M = G("M"), n = G("n");
    if (M <= 0 || n <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t F = (uint32_t)RAD_F32;
    return Opd().t_fill(F, { 1 }, (uint32_t)RAD_FILL_SIGMOID, 0)
        .idx({ 2 }, (int64_t)1 << 30).t(F, { M, n }).finish("flow_renoise", operand, out);
}

/* aug in [0, 1); the condition rows f32. */
SHAPE_FN(cond_aug) {
    const int64_t M = G("M"), n = G("n");
    const double aug = rad_param_getf(p, n_p, "aug", -1.0);
    if (M <= 0 || n <= 0 || !(aug >= 0.0 && aug < 1.0)) return RAD_E_UNSUPPORTED;
    return Opd().idx({ 2 }, (int64_t)1 << 30).f32({ M, n }).finish("cond_aug", operand, out);
}

/* ---- the tiled encoder. The drawn frame is 20 latent units a side; with the sweep's tile of
 * 16 and overlap of 4 the split lays 2 x 2 full tiles over it, so the crops, the plan's level
 * triples and the blends all draw non-trivial. The kernels size by the geom; these only draw a
 * plane that one gives them. */
SHAPE_FN(vtile_plan) {
    const int64_t M = G("M"), tile = G("tile"), ov = G("overlap"), ratio = G("ratio");
    int64_t e = 0;
    const int64_t nt = axis_split(20, tile, ov, &e);
    if (M <= 0 || nt < 0 || ratio <= 0) return RAD_E_UNSUPPORTED;
    return Opd().idx_c({ 3 }, 20 * ratio).i32({ M, 22 }).finish("vtile_plan", operand, out);
}

SHAPE_FN(vtile_crop) {
    const int64_t M = G("M"), tile = G("tile"), ov = G("overlap"), ratio = G("ratio");
    int64_t e = 0;
    const int64_t nt = axis_split(20, tile, ov, &e);
    if (M <= 0 || nt < 0 || ratio <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    return Opd().t(D, { 20 * ratio * (20 * ratio), 3 }).idx_c({ 3 }, 20 * ratio)
        .t(D, { M, 3 }).finish("vtile_crop", operand, out);
}

SHAPE_FN(vtile_join) {
    const int64_t M = G("M"), tile = G("tile"), ov = G("overlap"), n = G("n");
    int64_t e = 0;
    const int64_t nt = axis_split(20, tile, ov, &e);
    if (M <= 0 || nt < 0 || n <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    return Opd().t(D, { e * e, n }).idx_c({ 3 }, 20).t(D, { M, n })
        .finish("vtile_join", operand, out);
}

/* ================================================================== video sparse attention
 *
 * The tiles come from the values of `segs` and `geom`, which a description draws only as
 * cumulative lengths and as one value c in every entry. So the grid is a cube of c frames and
 * c / patch rows and columns, c the smallest that gives every axis an edge box (more than one box,
 * the last short), and `segs` cuts M into M / (F Hp Wp) segments of the grid's rows each, the last
 * the video; an M not a multiple of the grid declines. `n_head` (default 2) and `dtype` (default
 * bf16) are the description's, as is `coarse`: 0 leaves the optional operands out.
 *
 * attn_vsa's `sel` is drawn as one value, the first video tile, which is a selection only at
 * k = 1; any other sparsity declines (the hand-built cases build selections,
 * libavx/avx_check_hand.cpp). */
namespace {

struct VsaGeo {
    int64_t M, hd, nh, c, n_seg, P, V, N, k;
    uint32_t D;
    bool coarse;
};

/* An axis of `len` units over boxes of `t` has more than one box, the last short; a box of one
 * unit needs only a second unit. */
bool vsa_edge(int64_t len, int64_t t) { return t > 1 ? len > t && len % t != 0 : len > 1; }

int vsa_geo(const RadParam* p, int n_p, VsaGeo* g) {
    g->M = G("M");
    g->hd = G("head_dim");
    g->nh = GD("n_head", 2);
    const int64_t tt = G("tile_t"), th = G("tile_h"), tw = G("tile_w"), patch = G("patch");
    const double sparsity = rad_param_getf(p, n_p, "sparsity", -1.0);
    if (g->M <= 0 || g->hd <= 0 || g->nh <= 0 || tt <= 0 || th <= 0 || tw <= 0 || patch <= 0 ||
        !(sparsity >= 0.0 && sparsity < 1.0))
        return RAD_E_UNSUPPORTED;
    int64_t c = 1;
    while (c <= 4096 && !(vsa_edge(c, tt) && vsa_edge(c / patch, th) && vsa_edge(c / patch, tw)))
        ++c;
    const int64_t hp = c / patch, rows = c * hp * hp, TT = tt * th * tw;
    if (c > 4096 || g->M % rows != 0) return RAD_E_UNSUPPORTED;
    g->c = c;
    g->n_seg = g->M / rows;
    g->P = (g->n_seg - 1) * ((rows + TT - 1) / TT);
    g->V = ((c + tt - 1) / tt) * ((hp + th - 1) / th) * ((hp + tw - 1) / tw);
    g->N = g->P + g->V;
    const double keep = (1.0 - sparsity) * (double)g->V;
    g->k = std::max<int64_t>(1, std::min<int64_t>((int64_t)std::ceil(keep), g->V));
    g->D = act_dt(p, n_p);
    g->coarse = GD("coarse", 1) != 0;
    return RAD_OK;
}

}  /* namespace */

SHAPE_FN(vsa_select) {
    VsaGeo g{};
    if (vsa_geo(p, n_p, &g) != RAD_OK) return RAD_E_UNSUPPORTED;
    Opd o;
    o.t(g.D, { g.M, g.nh, g.hd }).t(g.D, { g.M, g.nh, g.hd });
    if (g.coarse) o.t(g.D, { g.M, g.nh, g.hd }); else o.skip();    /* v */
    o.cu(g.n_seg ).idx_c({ RAD_VGEOM_N }, g.c);
    /* A tile row and a slot past the selection's, which nothing writes. */
    o.i32({ g.nh, g.N + 1, g.k + 1 });            /* sel */
    if (g.coarse) o.t(g.D, { g.nh, g.N + 1, g.hd }); else o.skip();   /* coarse */
    return o.finish("vsa_select", operand, out);
}

SHAPE_FN(attn_vsa) {
    VsaGeo g{};
    if (vsa_geo(p, n_p, &g) != RAD_OK || g.k != 1) return RAD_E_UNSUPPORTED;
    const char* pv = gs(p, n_p, "pv");
    const bool pv8 = pv && !std::strcmp(pv, "fp8");
    Opd o;
    o.t(g.D, { g.M, g.nh, g.hd }).t(g.D, { g.M, g.nh, g.hd })
     .t(pv8 ? (uint32_t)RAD_F8E4M3 : g.D, { g.M, g.nh, g.hd })
     .cu(g.n_seg ).idx_c({ RAD_VGEOM_N }, g.c).t_idx({ g.nh, g.N, 1 }, g.N, g.P, 0);
    if (g.coarse) {
        o.t(g.D, { g.nh, g.N, g.hd }).t(g.D, { g.M, g.nh, g.hd });
    } else o.skip(2);
    o.t(g.D, { g.M, g.nh, g.hd });                                 /* out */
    const char* qk = gs(p, n_p, "qk");
    if (qk && !std::strcmp(qk, "i8")) {
        o.i8({ g.M, g.nh, g.hd }).f32({ g.M, g.nh });
    } else o.skip(2);
    if (pv8) o.f32({ g.nh * g.hd });              /* v_scale: one a column */
    else     o.skip();
    return o.finish("attn_vsa", operand, out);
}

/* ================================================================== audio generation
 * Sequenced ops (the convolutions) are described over two sequences where M allows; lane ops over
 * REF_LANES lanes, as the image generator's are. */
static int64_t two_seqs(int64_t M) { return M >= 4 ? 2 : 1; }

/* `M` is the input rows; with `stride` > 1 (bf16, one sequence, explicit `pad`) the output is
 * PyTorch's strided length, `M` being the rows of the one sequence `cu_seqlens` must cover. */
SHAPE_FN(conv1d) {
    const int64_t M = G("M"), cin = G("cin"), cout = G("cout"), k = G("k"), causal = G("causal");
    const int64_t st = GD("stride", 1), pp = GD("pad", -1), dil = GD("dil", 1);
    const bool padded = pp >= 0;             /* the zero-padded form (explicit `pad`), any stride */
    if (M <= 0 || cin <= 0 || cout <= 0 || k <= 0 || (!causal && st <= 1 && (k & 1) == 0) ||
        st < 1 || (pp >= 0 && causal) ||
        (st > 1 && pp < 0 && (!causal || dil * (k - 1) + 1 < st || M % st)) ||
        (!padded && GD("cu_div", 1) != 1))
        return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    if (padded && D != (uint32_t)RAD_BF16) return RAD_E_UNSUPPORTED;
    /* A strided convolution is described over one sequence: two would each need a whole number
     * of strides. The padded form takes two segments at a stride of one -- which is what an audio
     * processor cutting a clip into two does -- and one at any other stride, because there the
     * segments' output rows do not tile. Bounds in coarser units (cu_div) are not drawn; ref_test
     * checks them. */
    const int64_t S = (padded && st == 1) ? two_seqs(M) : (st > 1 ? 1 : two_seqs(M));
    if (padded && M + 2 * pp < dil * (k - 1) + 1) return RAD_E_UNSUPPORTED;
    const int64_t O = padded ? (M + 2 * pp - dil * (k - 1) - 1) / st + 1 : M / st;
    if (O <= 0) return RAD_E_UNSUPPORTED;
    return Opd().t(D, { M, cin }).t(D, { cout, cin, k }).cu(S).t(D, { O, cout }).t(D, { O, cout })
        .t(D, { cout }).finish("conv1d", operand, out);
}

SHAPE_FN(conv_t1d) {
    const int64_t M = G("M"), cin = G("cin"), cout = G("cout"), s = G("stride"), k = GD("k", 2 * s);
    const int64_t pad = GD("pad", -1);
    if (M <= 0 || cin <= 0 || cout <= 0 || s <= 0 || k < s || (pad < 0 && ((k - s) & 1)))
        return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    return Opd().t(D, { M, cin }).t(D, { cin, cout, k }).t(D, { cout })
        .cu(two_seqs(M) ).t(D, { M * s, cout }).finish("conv_t1d", operand, out);
}

SHAPE_FN(snake) {
    const int64_t M = G("M"), n = G("n");
    const uint32_t D = act_dt(p, n_p);
    Opd o;
    o.t(D, { M, n });                                                     /* x */
    /* alpha in (0, 1): a trained alpha is positive, and 1 / alpha near zero is no test. */
    return o.sig({ n }).t(D, { M, n }).skip().finish("snake", operand, out);
}

SHAPE_FN(snake_aa) {
    const int64_t M = G("M"), n = G("n"), R = G("ratio"), k = G("k");
    if (M <= 0 || n <= 0 || R <= 0 || k < R) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p), F = (uint32_t)RAD_F32;
    return Opd().t(D, { M, n }).t_fill(F, { n }, (uint32_t)RAD_FILL_SIGMOID, 0)
        .t_fill(F, { n }, (uint32_t)RAD_FILL_SIGMOID, 0).t(F, { 1, 1, k }).t(F, { 1, 1, k })
        .cu(two_seqs(M) ).t(D, { M, n }).finish("snake_aa", operand, out);
}

SHAPE_FN(cfg_topk_sample) {
    const int64_t M = G("M"), V = G("n_vocab"), rep = GD("rep", 1);
    if (M <= 0 || V <= 0 || rep < 1 || M % rep) return RAD_E_UNSUPPORTED;
    const int64_t n = M / rep;
    Opd o;
    o.f32({ M, V }).idx({ 2 * n }, (int64_t)1 << 30).idx({ n }, 9000).idx({ M }, V);
    return o.skip(3).finish("cfg_topk_sample", operand, out);
}

SHAPE_FN(rvq_embed) {
    const int64_t M = G("M"), D = G("n_embd"), K = G("n_codes"), voc = G("vocab"), off0 = G("off0");
    if (M <= 0 || D <= 0 || K < 1 || voc <= 0 || off0 < 0) return RAD_E_UNSUPPORTED;
    const uint32_t B = (uint32_t)RAD_BF16;
    return Opd().idx({ K, M }, voc).t(B, { off0 + voc, D })
        .t(B, { (K > 1 ? K - 1 : 1) * voc, D }).t(act_dt(p, n_p), { M, D })
        .finish("rvq_embed", operand, out);
}

SHAPE_FN(vq_encode) {
    const int64_t M = G("M"), n = G("n"), dim = G("dim"), bins = G("bins");
    if (M <= 0 || n <= 0 || dim <= 0 || bins <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t F = (uint32_t)RAD_F32;
    return Opd().t(act_dt(p, n_p), { M, n }).t(F, { dim, n }).t(F, { dim }).t(F, { bins, dim })
        .t(F, { n, dim }).t(F, { n }).idx({ M }, bins).finish("vq_encode", operand, out);
}

SHAPE_FN(frame_mix_store) {
    const int64_t M = G("M"), D = G("n_embd"), L = G("L"), st = G("stride");
    if (M <= 0 || D <= 0 || L <= 0 || st <= 0 || M > REF_LANES) return RAD_E_UNSUPPORTED;
    const uint32_t A = act_dt(p, n_p);
    return Opd().t(A, { L * 2 * M, D }).f32({ L }).sig({ 1 })
        .idx_u({ M }, REF_LANES).idx({ M }, st + 1)
        .idx({ REF_LANES }, 8).t(A, { REF_LANES * st, D }).finish("frame_mix_store", operand, out);
}

SHAPE_FN(end_status) {
    const int64_t M = G("M"), rep = GD("rep", 1), end = G("end");
    if (M <= 0 || rep < 1 || M > REF_LANES) return RAD_E_UNSUPPORTED;
    Opd o;
    /* Ids over [0, 2 end): about half the lanes end. */
    o.idx({ rep * M }, end > 0 ? 2 * end : 2).idx_u({ M }, REF_LANES).idx({ REF_LANES }, 8);
    return o.finish("end_status", operand, out);
}

SHAPE_FN(stop_status) {
    const int64_t M = G("M");
    if (M <= 0 || M > REF_LANES) return RAD_E_UNSUPPORTED;
    Opd o;
    /* Frames over [0, 8) cross min_frame; positions over [0, 2 cap) cross the cap. */
    const int64_t cap = GD("cap", 0);
    o.t(act_dt(p, n_p), { M, 2 }).idx_u({ M }, REF_LANES).idx({ M }, 8)
        .idx({ M }, cap > 0 ? 2 * cap : 8).idx({ REF_LANES }, 2).idx({ REF_LANES }, 8);
    return o.finish("stop_status", operand, out);
}

/* x [M, 2n] at the dtype, y f32. */
SHAPE_FN(spec_polar) {
    const int64_t M = G("M"), n = G("n");
    if (M <= 0 || n <= 0) return RAD_E_UNSUPPORTED;
    return Opd().t(act_dt(p, n_p), { M, 2 * n }).f32({ M, 2 * n })
        .finish("spec_polar", operand, out);
}

/* x [M, 2 (n_fft/2 + 1)], the window [n_fft], y [M, n_fft]. */
SHAPE_FN(irfft) {
    const int64_t M = G("M"), N = G("n_fft");
    if (M <= 0 || N < 2 || (N & 1)) return RAD_E_UNSUPPORTED;
    return Opd().f32({ M, N + 2 }).f32({ N }).f32({ M, N }).finish("irfft", operand, out);
}

/* The rows that cover samples [lead, lead + M), and one more. */
SHAPE_FN(istft_ola) {
    const int64_t M = G("M"), nf = G("n_fft"), hop = G("hop"), lead = G("lead");
    if (M <= 0 || nf <= 0 || hop <= 0 || hop > nf || lead < 0) return RAD_E_UNSUPPORTED;
    const int64_t R = (lead + M + hop - 1) / hop + 1;
    return Opd().f32({ R, nf }).f32({ nf }).f32({ M }).finish("istft_ola", operand, out);
}

SHAPE_FN(ras_pick) {
    const int64_t M = G("M"), rep = GD("rep", 1), W = G("win"), hi = G("hi");
    if (M <= 0 || rep < 1 || W <= 0 || hi <= 0 || M > REF_LANES) return RAD_E_UNSUPPORTED;
    Opd o;
    /* Picks over a small band so the windows repeat them often enough to exercise the redraw. */
    const int64_t band = std::min<int64_t>(hi + 2, 12);
    o.idx({ rep * M }, band).idx({ rep * M }, band).idx_u({ M }, REF_LANES)
     .idx({ REF_LANES * W }, band).idx({ rep * M }, band);
    return o.finish("ras_pick", operand, out);
}

SHAPE_FN(frame_store) {
    const int64_t M = G("M"), K = G("n_codes"), st = G("stride"), rep = GD("rep", 1);
    if (M <= 0 || K <= 0 || st <= 0 || rep < 1 || M > REF_LANES) return RAD_E_UNSUPPORTED;
    return Opd().idx({ K, rep * M }, 2048).idx_u({ M }, REF_LANES).idx({ M }, st)
        .idx({ REF_LANES }, 8).idx({ REF_LANES * K, st }, 2048).finish("frame_store", operand, out);
}

SHAPE_FN(resample_nearest) {
    const int64_t M = G("M"), n = G("n");
    if (M <= 0 || n <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    return Opd().t(D, { M / 3 + 1, n }).t(D, { M, n }).finish("resample_nearest", operand, out);
}

DEF_UNARY(elu)

SHAPE_FN(vq_euclidean) {
    const int64_t M = G("M"), n = G("n"), bins = G("bins");
    if (M <= 0 || n <= 0 || bins <= 0) return RAD_E_UNSUPPORTED;
    return Opd().t(act_dt(p, n_p), {M, n}).t(act_dt(p, n_p), {bins, n}).idx({M}, bins)
        .finish("vq_euclidean", operand, out);
}

SHAPE_FN(fourier_embed) {
    const int64_t M = G("M"), n = G("n");
    if (M <= 0 || n <= 0 || (n & 1)) return RAD_E_UNSUPPORTED;
    return Opd().sig({ M }).f32({ n / 2 }).t(act_dt(p, n_p), { M, n })
        .finish("fourier_embed", operand, out);
}

SHAPE_FN(win_input) {
    const int64_t M = G("M"), C = G("n_lat"), Z = G("n_zero"), Dc = G("n_cond"), st = G("stride");
    if (M <= 0 || C <= 0 || Z < 0 || Dc <= 0 || st <= 0) return RAD_E_UNSUPPORTED;
    const int64_t S = lane_entries(p, n_p, M, st);
    if (M > S * st) return RAD_E_UNSUPPORTED;
    const uint32_t A = act_dt(p, n_p);
    return Opd().t(A, { REF_LANES * st, C }).t(A, { REF_LANES * st, Dc }).cu(S)
        .idx({ S }, REF_LANES).idx({ S }, S).t(A, { M, C + Z + Dc })
        .finish("win_input", operand, out);
}

SHAPE_FN(win_prep) {
    const int64_t M = G("M"), n = G("n"), st = G("stride"), ov = G("ov");
    if (M <= 0 || n <= 0 || st <= 0 || ov <= 0 || ov > st) return RAD_E_UNSUPPORTED;
    const int64_t S = lane_entries(p, n_p, M, st);
    if (M > S * st) return RAD_E_UNSUPPORTED;
    const uint32_t B = (uint32_t)RAD_BF16;
    Opd o;
    o.idx({ S }, 32).sig({ S }).idx({ 2 * S }, (int64_t)1 << 30).idx({ S }, 64);
    /* Distinct: two entries moving one lane would race. */
    o.idx_u({ S }, REF_LANES).idx({ S }, S).cu(S)
     .t(B, { REF_LANES * ov, n }).t(B, { REF_LANES * ov, n }).t(B, { REF_LANES * st, n });
    return o.finish("win_prep", operand, out);
}

SHAPE_FN(win_finish) {
    const int64_t M = G("M"), n = G("n"), Dc = G("n_cond"), st = G("stride"), ov = G("ov");
    if (M <= 0 || n <= 0 || Dc <= 0 || st <= 0 || ov <= 0 || ov > st) return RAD_E_UNSUPPORTED;
    const int64_t S = lane_entries(p, n_p, M, st);
    if (M > S * st) return RAD_E_UNSUPPORTED;
    const uint32_t B = (uint32_t)RAD_BF16;
    return Opd().idx({ S }, 32).idx({ S }, S).idx_u({ S }, REF_LANES).cu(S)
        .t(B, { REF_LANES * st, Dc }).t(B, { REF_LANES * st, n }).t(B, { REF_LANES * ov, n })
        .t(B, { REF_LANES * ov, Dc }).finish("win_finish", operand, out);
}

SHAPE_FN(chan_split) {
    const int64_t M = G("M"), n = G("n"), P = G("parts");
    if (M <= 0 || n <= 0 || P <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    return Opd().t(D, { M, P * n }).t(D, { P * M, n }).finish("chan_split", operand, out);
}

SHAPE_FN(interleave2) {
    const int64_t M = G("M");
    if (M <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    return Opd().t(D, { M }).t(D, { M }).f32({ M, 2 }).finish("interleave2", operand, out);
}

SHAPE_FN(iota) {
    const int64_t M = G("M");
    if (M <= 0) return RAD_E_UNSUPPORTED;
    return Opd().idx({ M }, 1).finish("iota", operand, out);
}

SHAPE_FN(cu_repeat) {
    const int64_t M = G("M");
    if (M <= 0) return RAD_E_UNSUPPORTED;
    return Opd().idx({ 1 }, 1000).idx({ M }, 1).finish("cu_repeat", operand, out);
}

SHAPE_FN(int_affine) {
    const int64_t M = G("M");
    if (M <= 0) return RAD_E_UNSUPPORTED;
    return Opd().idx({ 16 }, 1000).idx({ M }, 1).finish("int_affine", operand, out);
}

SHAPE_FN(sub_i32) {
    const int64_t M = G("M");
    if (M <= 0) return RAD_E_UNSUPPORTED;
    return Opd().idx({ M }, 100000).idx({ 1 }, 1000).idx({ M }, 1).finish("sub_i32", operand, out);
}

/* ================================================================== LTX-2 (ref_ltx.cpp) */
SHAPE_FN(rope_split) {
    const int64_t M = G("M"), nh = G("n_head"), hd = G("head_dim"), nd = G("n_dims");
    if (M <= 0 || nh <= 0 || hd <= 0 || nd <= 0) return RAD_E_UNSUPPORTED;
    return Opd().t(act_dt(p, n_p), { M, nh * hd }).f32({ nd, M })
        .finish("rope_split", operand, out);
}

SHAPE_FN(head_gate) {
    const int64_t M = G("M"), nh = G("n_head"), hd = G("head_dim");
    if (M <= 0 || nh <= 0 || hd <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    return Opd().t(D, { M, nh }).t(D, { M, nh * hd }).finish("head_gate", operand, out);
}

/* The four guidance passes bound, scales and sigmas in (0, 1): every term taken. */
SHAPE_FN(ltx_guide) {
    const int64_t M = G("M"), n = G("n");
    if (M <= 0 || n <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p), F = (uint32_t)RAD_F32;
    Opd o;
    for (int i = 0; i < 4; ++i) o.t(D, { M, n });              /* vc, vu, vs, vm */
    o.t_fill(F, { 4 }, (uint32_t)RAD_FILL_SIGMOID, 0)
     .t_fill(F, { 2 }, (uint32_t)RAD_FILL_SIGMOID, 0).t(F, { kLtxGuideStats }).t(F, { M, n });
    return o.finish("ltx_guide", operand, out);
}

/* The rest of LTX-2's: its VAE's norm, resampling and patches, its vocoder's spectrogram and
 * resampler. A volume op's `geom` is the cube of side cube_side(M), M its input's rows. */
SHAPE_FN(pixel_norm) {
    const int64_t M = G("M"), n = G("n"), L = GD("ileave", 1);
    if (M <= 0 || n <= 0 || L <= 0 || M % L) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    return Opd().t(D, { M, n }).t(D, { M / L, n * L }).finish("pixel_norm", operand, out);
}

SHAPE_FN(d2s3d) {
    const int64_t M = G("M"), C = G("C"), c = cube_side(M);
    const int64_t st = GD("st", 1), sh = GD("sh", 1), sw = GD("sw", 1);
    if (c <= 0 || C <= 0 || st <= 0 || sh <= 0 || sw <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    return Opd().t(D, { c * c * c, C * st * sh * sw }).idx_c({ 3 }, c)
        .t(D, { (c * st - st + 1) * c * sh * c * sw, C }).finish("d2s3d", operand, out);
}

SHAPE_FN(s2d3d) {
    const int64_t M = G("M"), C = G("C"), c = cube_side(M);
    const int64_t st = GD("st", 1), sh = GD("sh", 1), sw = GD("sw", 1);
    const int64_t tpre = G("tpre"), g = GD("group", 1);
    const char* mode = gs(p, n_p, "mode");
    const bool mean = mode && !std::strcmp(mode, "mean");
    const int64_t P = C * st * sh * sw;
    if (c <= 0 || C <= 0 || st <= 0 || sh <= 0 || sw <= 0 || tpre < 0 || g <= 0 ||
        (c + tpre) % st || c % sh || c % sw || (mean && P % g))
        return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    return Opd().t(D, { c * c * c, C }).idx_c({ 3 }, c)
        .t(D, { ((c + tpre) / st) * (c / sh) * (c / sw), mean ? P / g : P })
        .finish("s2d3d", operand, out);
}

SHAPE_FN(pix_patch) {
    const int64_t M = G("M"), pp = G("p"), C = G("C");
    const int64_t w = cols_for(M, 1), h = w ? M / w : 0;
    if (!w || pp <= 0 || C <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    return Opd().t(D, { h * pp, w * pp * C }).t(D, { h, w * C * pp * pp })
        .finish("pix_patch", operand, out);
}

/* attn_na3d over a c x c x c volume, two heads. */
SHAPE_FN(attn_na3d) {
    const int64_t M = G("M"), hd = G("head_dim"), c = cube_side(M);
    if (c <= 0 || hd <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    const int64_t V = c * c * c;
    return Opd().t(D, { V, 2 * hd }).t(D, { V, 2 * hd }).t(D, { V, 2 * hd }).idx_c({ 3 }, c)
        .t(D, { V, 2 * hd }).finish("attn_na3d", operand, out);
}

/* FlashVSR's selection of M pooled query blocks against as many key blocks. */
SHAPE_FN(attn_block_select) {
    const int64_t M = G("M"), H = G("heads"), hd = G("head_dim");
    return Opd().f32({ M, H * hd }).f32({ M, H * hd }).f32({ H * M, M }).u8({ H * M, M }).skip()
        .finish("attn_block_select", operand, out);
}

/* attn_block_sparse over M rows of queries and keys, the mask drawn per block. */
SHAPE_FN(attn_block_sparse) {
    const int64_t M = G("M"), H = G("heads"), hd = G("head_dim"), blk = G("block");
    if (blk <= 0 || M % blk) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    const int64_t n = M / blk;
    return Opd().t(D, { M, H * hd }).t(D, { M, H * hd }).t(D, { M, H * hd })
        .t_idx_dt((uint32_t)RAD_U8, { H * n, n }, 2, -1, 0).t(D, { M, H * hd })
        .finish("attn_block_sparse", operand, out);
}

SHAPE_FN(vol_index) {
    const int64_t M = G("M"), c = cube_side(M);
    if (c <= 0) return RAD_E_UNSUPPORTED;
    return Opd().idx_c({ 3 }, c).idx({ 3, c * c * c }, 1).finish("vol_index", operand, out);
}

/* The tiled decode's ops: a c x c x c volume (every geom entry c), tiles and boxes inside it. */
SHAPE_FN(tile_grid) {
    const int64_t M = G("M"), stride = G("stride");
    int64_t k = 0;
    while ((k + 1) * (k + 1) <= M) ++k;
    if (k <= 0 || stride <= 0) return RAD_E_UNSUPPORTED;
    return Opd().idx_c({ 3 }, k * stride).idx({ M, 8 }, 1).finish("tile_grid", operand, out);
}

SHAPE_FN(tile_crop) {
    const int64_t M = G("M"), C = G("C");
    int64_t k = 0;
    while ((k + 1) * (k + 1) * (k + 1) <= M) ++k;
    if (k <= 0 || C <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    return Opd().t(D, { 8 * k * k * k, C }).idx_c({ 3 }, 2 * k).idx_c({ 6 }, k)
        .t(D, { k * k * k, C }).finish("tile_crop", operand, out);
}

SHAPE_FN(tile_stitch) {
    const int64_t M = G("M"), tile = G("tile"), stride = G("stride"), sc = G("scale");
    const int64_t pp = G("p"), C = G("C");
    if (tile <= 0 || stride <= 0 || stride > tile || sc <= 0 || pp <= 0 || C <= 0)
        return RAD_E_UNSUPPORTED;
    int64_t c = 0;
    while ((c + 1) * (c + 1) * sc * pp <= M) ++c;
    if (c <= 0) return RAD_E_UNSUPPORTED;
    int64_t span = 0;                                          /* the tiles' rows along an axis */
    for (int64_t s0 = 0; s0 < c; s0 += stride) span += std::min(tile, c - s0);
    return Opd().t(act_dt(p, n_p), { c * sc * sc * span * span, C * pp * pp })
        .idx_c({ 3 }, c).idx_c({ 1 }, 0).u8({ c * c * sc * pp, c * sc * pp * C })
        .finish("tile_stitch", operand, out);
}

SHAPE_FN(stft_logmel) {
    const int64_t M = G("M"), hop = G("hop"), nfft = G("nfft");
    const int64_t nm = G("n_mel"), ch = G("ch"), F = nfft / 2 + 1;
    if (M <= 0 || hop <= 0 || nfft < hop || nm <= 0 || ch <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    return Opd().t(D, { M * hop, ch }).t(D, { 2 * F, 1, nfft }).t(D, { nm, F })
        .t(D, { M, ch * nm }).finish("stft_logmel", operand, out);
}

SHAPE_FN(bwe_up) {
    const int64_t M = G("M"), r = G("ratio"), ch = G("ch");
    if (M <= 0 || r <= 0 || ch <= 0 || M % r) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    return Opd().t(D, { M / r, ch }).t(D, { M, ch }).t(D, { M, ch }).finish("bwe_up", operand, out);
}

SHAPE_FN(attn_umt5) {
    const int64_t m = G("M"), heads = G("heads");
    if (heads < 1 || heads > 128 || m < 1 || m > INT32_MAX) return RAD_E_SHAPE;
    const int64_t width = heads * rad_umt5::head_width;
    // Use as few balanced sequences as the per-sequence limit allows.
    const int64_t segments = (m + rad_umt5::max_tokens - 1) / rad_umt5::max_tokens;
    return Opd().bf16({ m, width }).bf16({ m, width }).bf16({ m, width })
        .t_idx({ segments + 1 }, m, -1, RAD_OPD_F_IDX_CU).bf16({ rad_umt5::buckets, heads })
        .bf16({ m, width }).finish("attn_umt5", operand, out);
}

SHAPE_FN(gelu_umt5) {
    const int64_t rows = G("M"), width = G("n");
    if (act_dt(p, n_p) != RAD_BF16) return RAD_E_DTYPE;
    return Opd().bf16({rows, width}).bf16({rows, width}).finish("gelu_umt5", operand, out);
}

SHAPE_FN(wan_rope_table) {
    const int64_t bound = G("M");
    if (bound < 2 || bound > (1ll << 30)) return RAD_E_UNSUPPORTED;
    const int64_t side = std::min<int64_t>(cube_side(bound / 2), 512);
    const int64_t rows = 2 * side * side * side;
    return Opd().idx_c({3}, 2 * side).f32({rows, rad_wan_dit::head_width})
        .finish("wan_rope_table", operand, out);
}

SHAPE_FN(wan_rope) {
    const int64_t rows = G("M"), heads = G("heads");
    if (rows < 1 || rows > INT32_MAX || heads < 1 || heads > 128) return RAD_E_SHAPE;
    const int64_t width = heads * rad_wan_dit::head_width;
    const uint32_t dtype = act_dt(p, n_p);
    if (dtype != RAD_BF16 && dtype != RAD_F32) return RAD_E_DTYPE;
    return Opd().t(dtype, {rows, width}).t(dtype, {rows, width})
        .f32({rows, rad_wan_dit::head_width}).finish("wan_rope", operand, out);
}

SHAPE_FN(wan_mod_norm) {
    const int64_t rows = G("M"), width = G("n");
    const bool head = G("group") == -1;
    if (rows < 1 || rows > INT32_MAX || width < 1 || width > 4096) return RAD_E_SHAPE;
    const uint32_t dtype = act_dt(p, n_p);
    if (dtype != RAD_BF16 && dtype != RAD_F32) return RAD_E_DTYPE;
    Opd o;
    o.f32({rows, width}).f32({1, head ? width : 6 * width}).f32({1, head ? 2 : 6, width});
    return o.skip().t(dtype, {rows, width}).finish("wan_mod_norm", operand, out);
}

SHAPE_FN(wan_gated_add) {
    const int64_t rows = G("M"), width = G("n");
    if (rows < 1 || rows > INT32_MAX || width < 1 || width > 4096) return RAD_E_SHAPE;
    const bool gated = GD("gate", -1) != -1;
    Opd o;
    o.f32({rows, width}).bf16({rows, width});
    if (gated) {
        o.f32({1, 6 * width}).f32({1, 6, width});
    } else o.skip(2);
    return o.skip().finish("wan_gated_add", operand, out);
}

SHAPE_FN(wan_unpatch) {
    const int64_t bound = G("M"), channels = G("n");
    if (bound < 2 || bound > (1ll << 30)) return RAD_E_UNSUPPORTED;
    const int64_t side = std::min<int64_t>(cube_side(bound / 2), 512);
    const int64_t patches = 2 * side * side * side;
    if (channels < 1 || channels > 1024) return RAD_E_SHAPE;
    const uint32_t dtype = act_dt(p, n_p);
    if (dtype != RAD_F32 && dtype != RAD_BF16) return RAD_E_DTYPE;
    return Opd().t(dtype, {patches, 4 * channels}).idx_c({3}, 2 * side)
        .f32({4 * patches, channels}).finish("wan_unpatch", operand, out);
}

SHAPE_FN(wan_vae_frame_cu) {
    const int64_t offsets = G("M");
    if (offsets < 2 || offsets > 9) return RAD_E_SHAPE;
    return Opd().idx_c({3}, offsets - 1).i32({offsets}).finish("wan_vae_frame_cu", operand, out);
}

SHAPE_FN(wan_vae_history) {
    const int64_t rows = G("M");
    const bool temporal = G("temporal") != 0;
    if (rows < 1 || rows > INT32_MAX) return RAD_E_SHAPE;
    constexpr int64_t channels = 8;
    const int64_t cached = rows % 2 == 0 ? 4 : 2;
    return Opd().bf16({rows, channels}).bf16({cached, channels})
        .bf16({temporal ? rows : rows + cached, temporal ? 3 * channels : channels})
        .finish("wan_vae_history", operand, out);
}

SHAPE_FN(wan_vae_expand) {
    const int64_t bound = G("M");
    if (bound < 1 || bound > (1ll << 30)) return RAD_E_SHAPE;
    const int64_t side = cube_side(bound), cin = G("cin"), cout = G("cout");
    const int64_t st = GD("st", 1), s = GD("s", 1), drop = G("drop");
    if (cin < 1 || cin > 4096 || cout < 1 || cout > 4096 || st < 1 || st > 2 ||
        s < 1 || s > 2 || drop < 0 || drop >= st) return RAD_E_SHAPE;
    return Opd().bf16({side * side * side, cin}).idx_c({3}, side)
        .bf16({(side * st - drop) * side * side * s * s, cout})
        .finish("wan_vae_expand", operand, out);
}

SHAPE_FN(timestep_embed_f64) {
    const int64_t rows = G("M"), width = G("n");
    if (act_dt(p, n_p) != RAD_F32) return RAD_E_DTYPE;
    if (rows < 1 || rows > INT32_MAX || width < 2 || width > INT32_MAX || (width & 1))
        return RAD_E_SHAPE;
    return Opd().f32({rows}).f32({rows, width}).finish("timestep_embed_f64", operand, out);
}

SHAPE_FN(flow_unipc_step) {
    const int64_t M = G("M"), n = G("n");
    if (M <= 0 || n <= 0 || n > INT32_MAX / 3) return RAD_E_SHAPE;
    Opd o;
    o.t(act_dt(p, n_p), { M, n }).sig({ rad_unipc::COUNT }).f32({ M, 3 * n }).f32({ M, n });
    return o.skip(2).finish("flow_unipc_step", operand, out);
}

/* ---- DeepSeek V4.1's tower ops (ref_pixtral.cpp, ref_glm.cpp) ---- */

SHAPE_ALIAS(ds41_vit_rope2d, pixtral_rope)

SHAPE_FN(ds41_pack3x3) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = G("M"), n = G("n"), m = GD("merge", 3);
    if (M <= 0 || n <= 0 || m < 2 || m > 8) return RAD_E_UNSUPPORTED;
    return Opd().t(D, { M, n }).idx({4, M}, 80).t(D, { M, m * m * n })
        .finish("ds41_pack3x3", operand, out);
}

SHAPE_FN(ds41_span_rows) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t n = G("n");
    if (n <= 0) return RAD_E_UNSUPPORTED;
    return Opd().t(D, { n }).t(D, { n }).t(D, { n }).t(D, { 4, n })
        .finish("ds41_span_rows", operand, out);
}

SHAPE_FN(router_scored_topk_vl) {
    const int64_t M = G("M"), ne = G("n_expert"), k = G("top_k");
    if (M < 1 || ne < 1 || ne > 512 || k < 1 || k > ne) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    return Opd().t(D, { M, ne }).f32({ ne }).f32({ ne }).i32({ M })
        .idx({ M, k }, ne).t(D, { M, k }).finish("router_scored_topk_vl", operand, out);
}

/* ================================================================== Hy4Flash op shapes */

int ref_attn_kv_sink_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), N = gi(p, n_p, "N", 0), h = gi(p, n_p, "heads", 0),
                  d = gi(p, n_p, "head_dim", 0);
    if (M < 1 || h < 1 || d < 1 || N < M) return RAD_E_UNSUPPORTED;
    Opd o;
    o.t(D, { M, h, d });
    o.t(D, { N, h, d });
    o.t(D, { N, h, d });
    o.t_idx({ 2 }, M, -1, (uint32_t)RAD_OPD_F_IDX_CU);
    o.t_idx({ 2 }, N, -1, (uint32_t)RAD_OPD_F_IDX_CU);
    o.t((uint32_t)RAD_F32, { h });
    o.t(D, { M, h, d });
    return o.finish("attn_kv_sink", operand, out);
}

int ref_dfly_sel_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), blocks = gi(p, n_p, "blocks", 0);
    const int64_t bin = gi(p, n_p, "blocks_in", 0), ratio = gi(p, n_p, "ratio", 0);
    if (M <= 0 || blocks <= 0 || bin <= 0 || ratio <= 0 || blocks < bin + 2) return RAD_E_UNSUPPORTED;
    const int64_t S = qsa_seqs(p, n_p, M), pitch = blocks;
    Opd o;
    o.t_idx({ M, bin }, S * pitch, -1, 0);                       /* sel -- page ids, by trunk row */
    o.t_idx({ M }, bin + 1, -1, 0);                              /* nsel -- 0 .. blocks_in */
    o.t_idx({ S }, M, -1, 0);                                    /* src -- trunk rows */
    o.t_idx({ S, pitch }, S * pitch, -1, 0);                     /* bt -- page ids */
    /* pos: below 2 * ratio, so a drawn table never needs more than blocks_in + 1 entries and stays
     * inside `blocks` whatever the other draws (the description's rows are not a real block). */
    o.t_idx({ M }, 2 * ratio, -1, 0);                            /* pos */
    o.t_idx({ S + 1 }, 0, -1, (uint32_t)RAD_OPD_F_IDX_CU);       /* cu */
    o.t((uint32_t)RAD_I32, { M, blocks });                       /* out */
    o.t((uint32_t)RAD_I32, { M });                               /* len */
    o.t((uint32_t)RAD_I32, { M });                               /* count */
    return o.finish("dfly_sel", operand, out);
}

int ref_dsa_query_i8_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    if (M < 1 || n < 1 || n > 256 || (n & (n - 1))) return RAD_E_UNSUPPORTED;
    Opd o;
    o.t(RAD_BF16, { M, n });
    o.t(RAD_I8, { M, n });
    o.t(RAD_F32, { M, 1 });
    return o.finish("dsa_query_i8", operand, out);
}

int ref_engram_gate_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), hc = gi(p, n_p, "hc", 0);
    if (M < 1 || n < 1 || hc < 1) return RAD_E_UNSUPPORTED;
    Opd o;
    o.t(D, { M, hc * n });                            /* key */
    o.t(D, { M, n });                                 /* val */
    o.t_idx({ M }, 0, 1, 0);                          /* mask: every row live */
    o.t(D, { hc * n });                               /* w_key */
    o.t(D, { hc * n });                               /* w_query */
    o.t(D, { n });                                    /* w_val */
    o.t(D, { hc * n });                               /* w_branch */
    o.t(D, { M, hc * n });                            /* h, INOUT */
    return o.finish("engram_gate", operand, out);
}

int ref_engram_gate_ihc_attn_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p), F = (uint32_t)RAD_F32;
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), hc = gi(p, n_p, "hc", 0),
                  rows = gi(p, n_p, "rows", 0), group = gi(p, n_p, "group", 0);
    if (M < 1 || n < 1 || hc < 1 || (rows != hc && rows != 2 * hc)) return RAD_E_UNSUPPORTED;
    if (group != 0 && (group != 128 || (n % 128) != 0)) return RAD_E_UNSUPPORTED;
    const bool post = rows == 2 * hc;
    const bool codes = group == 128;
    Opd o;
    o.t(D, { M, hc * n });                            /* key */
    o.t(D, { M, n });                                 /* val */
    o.t_idx({ M }, 0, 1, 0);                          /* mask */
    o.t(D, { hc * n });                               /* w_key */
    o.t(D, { hc * n });                               /* w_query */
    o.t(D, { n });                                    /* w_val */
    o.t(D, { hc * n });                               /* w_branch */
    o.t(D, { M, hc * n });                            /* h, INOUT */
    o.t(F, { rows, hc * n });                         /* fn */
    o.t(F, { post ? 2 : 1 });                         /* scale */
    o.t(F, { rows });                                 /* base */
    o.t(F, { n });                                    /* w_next */
    o.t(D, { M, n });                                 /* xn */
    if (post) o.t(F, { M, hc }); else o.skip();       /* post */
    o.t(D, { M, n });                                 /* x */
    if (codes) {
        o.t((uint32_t)RAD_I8, { M, n });              /* xq */
        o.t(F, { M, n / 128 });                       /* xs */
    } else {
        o.skip();
        o.skip();
    }
    return o.finish("engram_gate_ihc_attn", operand, out);
}

int ref_engram_ids_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), heads = gi(p, n_p, "heads", 0),
                  ngram = gi(p, n_p, "ngram", 0), msize = gi(p, n_p, "map_size", 0);
    const int64_t ctx = ngram > 0 ? ngram - 1 : 0;
    if (M < 1 || heads < 1 || ngram < 2 || ngram > 8 || heads % (ngram - 1) || msize < 1)
        return RAD_E_UNSUPPORTED;
    const int64_t S = 1, depth = ctx - 1 + M;
    Opd o;
    o.t_idx({ M }, msize, -1, 0);                                    /* tok */
    o.t_idx({ S, depth }, msize, -1, 0);                             /* state, INOUT */
    o.t_idx({ S + 1 }, M, -1, (uint32_t)RAD_OPD_F_IDX_CU);           /* cu */
    o.t_idx({ M }, 0, 1 << 20, 0);                                   /* pos: a document's offset */
    o.t_idx({ msize }, 1000, -1, 0);                                 /* token_map */
    o.t_idx_dt((uint32_t)RAD_I64, { ngram }, 0, 1000003, 0);         /* mult */
    o.t_idx_dt((uint32_t)RAD_I64, { heads }, 0, 997, 0);             /* vocab_sizes */
    o.t_idx_dt((uint32_t)RAD_I64, { heads }, 0, -1, 0);              /* offsets */
    o.t_idx({ S }, 0, M, 0);                                         /* num_accepted */
    o.skip();                                                        /* cache_idx */
    o.t((uint32_t)RAD_I32, { M, heads });                            /* ids */
    o.t((uint32_t)RAD_I32, { M });                                   /* mask */
    o.skip();                                                        /* ahead_ids */
    return o.finish("engram_ids", operand, out);
}

int ref_engram_ids_multi_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), heads = gi(p, n_p, "heads", 0),
                  ngram = gi(p, n_p, "ngram", 0), msize = gi(p, n_p, "map_size", 0),
                  n_layers = gi(p, n_p, "n_layers", 0);
    const int64_t ctx = ngram > 0 ? ngram - 1 : 0;
    if (M < 1 || heads < 1 || ngram < 2 || ngram > 8 || heads % (ngram - 1) || msize < 1 ||
        n_layers < 1)
        return RAD_E_UNSUPPORTED;
    const int64_t S = 1, depth = ctx - 1 + M;
    Opd o;
    o.t_idx({ M }, msize, -1, 0);                                    /* tok */
    o.t_idx({ S, depth }, msize, -1, 0);                             /* state, INOUT */
    o.t_idx({ S + 1 }, M, -1, (uint32_t)RAD_OPD_F_IDX_CU);           /* cu */
    o.t_idx({ M }, 0, 1 << 20, 0);                                   /* pos */
    o.t_idx({ n_layers, msize }, 1000, -1, 0);                       /* token_map (WTAB stacked) */
    o.t_idx_dt((uint32_t)RAD_I64, { n_layers, ngram }, 0, 1000003, 0); /* mult (WTAB stacked) */
    o.t_idx_dt((uint32_t)RAD_I64, { n_layers, heads }, 0, 997, 0);   /* vocab_sizes (WTAB stacked) */
    o.t_idx_dt((uint32_t)RAD_I64, { n_layers, heads }, 0, -1, 0);    /* offsets (WTAB stacked) */
    o.t_idx({ S }, 0, M, 0);                                         /* num_accepted */
    o.skip();                                                        /* cache_idx */
    o.t((uint32_t)RAD_I32, { n_layers * M, heads });                 /* ids */
    o.t((uint32_t)RAD_I32, { M });                                   /* mask */
    o.skip();                                                        /* ahead_ids */
    return o.finish("engram_ids_multi", operand, out);
}

int ref_engram_norm_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), H = gi(p, n_p, "heads", 0), n = gi(p, n_p, "n", 0);
    if (M < 1 || H < 1 || n < 1) return RAD_E_UNSUPPORTED;
    Opd o;
    o.t(D, { M, H * n });
    o.t(D, { H * n });
    o.t(D, { M, H * n });
    return o.finish("engram_norm", operand, out);
}

int ref_gate_mul_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    if (M < 1 || n < 1) return RAD_E_UNSUPPORTED;
    Opd o;
    o.t(D, { M, n });
    o.t(D, { M, n });
    o.t(D, { M, n });
    return o.finish("gate_mul", operand, out);
}

int ref_grid_embed_sf_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), side = gi(p, n_p, "side", 0);
    if (M <= 0 || n <= 0 || side <= 0) return RAD_E_UNSUPPORTED;
    Opd o;
    o.t(D, { M, n });              /* x, INOUT */
    o.t(D, { side * side, n });    /* table */
    o.t_idx({ 4, M }, side, -1, 0);
    return o.finish("grid_embed_sf", operand, out);
}

int ref_idx_pool_gated_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), ratio = gi(p, n_p, "ratio", 0),
                  rd = gi(p, n_p, "rotary_dim", 0);
    const char* mode = gs(p, n_p, "mode");
    const bool imrope = mode && !std::strcmp(mode, "imrope_gptj");
    if (M < 1 || n < 1 || ratio < 1 || ratio > 16 || rd < 2 || rd > n || (rd & 1) ||
        (!imrope && !(mode && !std::strcmp(mode, "gptj"))))
        return RAD_E_UNSUPPORTED;
    if (imrope && !gs(p, n_p, "sections")) return RAD_E_UNSUPPORTED;
    Opd o;
    o.t(D, { M * ratio, n });                         /* k */
    o.t((uint32_t)RAD_F32, { n, n });                 /* wv */
    o.t((uint32_t)RAD_F32, { n, n });                 /* wg */
    o.t((uint32_t)RAD_F32, { ratio, n });             /* ape */
    o.t((uint32_t)RAD_F32, { n });                    /* gain */
    if (imrope) o.t_idx({ M, 3 }, 4096, -1, 0);       /* pos: [W, 3], qsa_work's bpos */
    else o.t_idx({ M }, 4096, -1, 0);
    o.skip();                                         /* page */
    o.skip();                                         /* cache */
    o.t(D, { M, n });                                 /* out */
    return o.finish("idx_pool_gated", operand, out);
}

int ref_idx_pool_gated_fp8_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), ratio = gi(p, n_p, "ratio", 0),
                  rd = gi(p, n_p, "rotary_dim", 0);
    const char* mode = gs(p, n_p, "mode");
    const bool imrope = mode && !std::strcmp(mode, "imrope_gptj");
    if (M < 1 || n < 1 || n > 256 || (n & (n - 1)) || ratio < 1 || ratio > 16 || rd < 2 ||
        rd > n || (rd & 1) || (!imrope && !(mode && !std::strcmp(mode, "gptj"))))
        return RAD_E_UNSUPPORTED;
    if (imrope && !gs(p, n_p, "sections")) return RAD_E_UNSUPPORTED;
    Opd o;
    o.t(D, { M * ratio, n });                         /* k */
    o.t((uint32_t)RAD_F32, { n, n });                 /* wv */
    o.t((uint32_t)RAD_F32, { n, n });                 /* wg */
    o.t((uint32_t)RAD_F32, { ratio, n });             /* ape */
    o.t((uint32_t)RAD_F32, { n });                    /* gain */
    if (imrope) o.t_idx({ M, 3 }, 4096, -1, 0);       /* pos: [W, 3], qsa_work's bpos */
    else o.t_idx({ M }, 4096, -1, 0);
    o.skip();                                         /* page */
    o.skip();                                         /* cache */
    o.t((uint32_t)RAD_F8E4M3, { M, n });              /* q */
    o.t((uint32_t)RAD_F32, { M, 1 });                 /* scale */
    return o.finish("idx_pool_gated_fp8", operand, out);
}

int ref_idx_pool_gated_i8_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), ratio = gi(p, n_p, "ratio", 0),
                  rd = gi(p, n_p, "rotary_dim", 0);
    const char* mode = gs(p, n_p, "mode");
    const bool imrope = mode && !std::strcmp(mode, "imrope_gptj");
    if (M < 1 || n < 1 || n > 256 || (n & (n - 1)) || ratio < 1 || ratio > 16 || rd < 2 ||
        rd > n || (rd & 1) || (!imrope && !(mode && !std::strcmp(mode, "gptj"))))
        return RAD_E_UNSUPPORTED;
    if (imrope && !gs(p, n_p, "sections")) return RAD_E_UNSUPPORTED;
    Opd o;
    o.t(D, { M * ratio, n });
    o.t((uint32_t)RAD_F32, { n, n });
    o.t((uint32_t)RAD_F32, { n, n });
    o.t((uint32_t)RAD_F32, { ratio, n });
    o.t((uint32_t)RAD_F32, { n });
    if (imrope) o.t_idx({ M, 3 }, 4096, -1, 0);
    else o.t_idx({ M }, 4096, -1, 0);
    o.skip();                                         /* page */
    o.skip();                                         /* cache */
    o.t((uint32_t)RAD_I8, { M, n });                  /* q */
    o.t((uint32_t)RAD_F32, { M, 1 });                 /* scale */
    return o.finish("idx_pool_gated_i8", operand, out);
}

int ref_idx_score_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), H = gi(p, n_p, "heads", 0);
    const int64_t B = gi(p, n_p, "blocks", 0), S = gi(p, n_p, "seqs", 0), pages = S * B;
    if (M < 1 || n < 4 || n % 4 || H < 1 || B < 1 || S < 1 || S > M) return RAD_E_UNSUPPORTED;
    Opd o;
    o.t(D, { M, H, n });                              /* q */
    o.t(D, { M, H });                                 /* gate */
    o.t(D, { pages, 1, 4, n / 4 });                   /* k */
    o.t_idx({ S, B }, pages, -1, 0);                  /* bt */
    o.t_idx({ S + 1 }, M, -1, (uint32_t)RAD_OPD_F_IDX_CU);
    o.t_idx({ S }, 0, B, 0);                          /* nc */
    o.t((uint32_t)RAD_F32, { M, B });                 /* score */
    return o.finish("idx_score", operand, out);
}

int ref_ihc_post_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), hc = gi(p, n_p, "hc", 0);
    if (M <= 0 || n <= 0 || hc < 1 || hc > 16) return RAD_E_UNSUPPORTED;
    Opd o;
    o.t(D, { M, n });                                 /* y */
    o.t((uint32_t)RAD_F32, { M, hc });                /* post */
    o.t(D, { M, hc * n });                            /* h, INOUT */
    return o.finish("ihc_post", operand, out);
}

int ref_ihc_pre_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), hc = gi(p, n_p, "hc", 0),
                  rows = gi(p, n_p, "rows", 0);
    if (M <= 0 || n <= 0 || hc < 1 || hc > 16 || (rows != 2 * hc && rows != hc))
        return RAD_E_UNSUPPORTED;
    const bool post = rows == 2 * hc;
    Opd o;
    o.t(D, { M, hc * n });                            /* h */
    o.t((uint32_t)RAD_F32, { rows, hc * n });         /* fn */
    o.t((uint32_t)RAD_F32, { post ? 2 : 1 });         /* scale */
    o.t((uint32_t)RAD_F32, { rows });                 /* base */
    o.t(D, { M, n });                                 /* x */
    if (post) o.t((uint32_t)RAD_F32, { M, hc });      /* post */
    else o.skip();
    return o.finish("ihc_pre", operand, out);
}

int ref_mla_attn_paged_sink_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), L = gi(p, n_p, "latent_dim", 0),
                  R = gi(p, n_p, "rope_dim", 0), H = gi(p, n_p, "heads", 0),
                  bs = gi(p, n_p, "block_size", 0);
    if (M < 1 || L < 1 || L > 2048 || R < 1 || H < 1 || bs < 1) return RAD_E_UNSUPPORTED;
    int64_t ctx = gi(p, n_p, "ctx", 0);
    if (ctx < M) ctx = M;
    const int64_t blocks = (ctx + bs - 1) / bs;
    const uint32_t dtype = act_dt(p, n_p);
    /* The cache is the query's dtype unless `kv_dtype` names another (the int8 latent row,
     * whose row is bytes). */
    uint32_t kvdt = dt_parse(gs(p, n_p, "kv_dtype"));
    if (kvdt == (uint32_t)RAD_DT_INVALID) kvdt = dtype;
    const int64_t kvrow = kvdt == (uint32_t)RAD_I8 ? (L + 4 * (L / 128) + 2 * R) : L + R;
    Opd o;
    o.t(dtype, { M, H, L });
    o.t(dtype, { M, H, R });
    o.t(kvdt, { blocks, 1, bs, kvrow });
    o.t_idx({ 1, blocks }, blocks, -1, 0);
    o.t_idx({ 1 }, 0, ctx, 0);
    o.t_idx({ 2 }, M, -1, (uint32_t)RAD_OPD_F_IDX_CU);
    o.t((uint32_t)RAD_F32, { H });                    /* sinks */
    o.t(dtype, { M, H, L });
    /* The folded rotary's positions (optional): this description is the geometry without them, so
     * q_rope arrives rotated. */
    o.skip();
    return o.finish("mla_attn_paged_sink", operand, out);
}

int ref_mla_attn_sel_sink_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), L = gi(p, n_p, "latent_dim", 0),
                  R = gi(p, n_p, "rope_dim", 0), H = gi(p, n_p, "heads", 0);
    const int64_t B = gi(p, n_p, "blocks", 0), bs = gi(p, n_p, "block_size", 0),
                  pages = std::max((int64_t)2, B * M);
    if (M < 1 || L < 1 || L > 2048 || R < 1 || H < 1 || B < 1 || bs < 1) return RAD_E_UNSUPPORTED;
    const uint32_t dtype = act_dt(p, n_p);
    /* kv_dtype as the paged sink's. */
    uint32_t kvdt = dt_parse(gs(p, n_p, "kv_dtype"));
    if (kvdt == (uint32_t)RAD_DT_INVALID) kvdt = dtype;
    const int64_t kvrow = kvdt == (uint32_t)RAD_I8 ? (L + 4 * (L / 128) + 2 * R) : L + R;
    Opd o;
    o.t(dtype, { M, H, L });
    o.t(dtype, { M, H, R });
    o.t(kvdt, { pages, 1, bs, kvrow });
    o.t_idx({ M, B }, pages, -1, 0);
    o.t_idx({ M }, 0, B * bs, 0);
    o.t((uint32_t)RAD_F32, { H });
    o.t(dtype, { M, H, L });
    o.skip();                                         /* the folded rotary's positions */
    return o.finish("mla_attn_sel_sink", operand, out);
}

int ref_mla_expand_gate_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), h = gi(p, n_p, "heads", 0), kd = gi(p, n_p, "k_dim", 0),
                  vd = gi(p, n_p, "v_dim", 0), l = gi(p, n_p, "latent_dim", 0);
    if (M < 1 || h < 1 || kd < 1 || vd < 1 || l < 1) return RAD_E_UNSUPPORTED;
    Opd o;
    o.t(RAD_BF16, { M, h, l });             /* x */
    o.t(RAD_BF16, { h * (kd + vd), l });    /* w */
    o.t(RAD_BF16, { M, h * vd });           /* g */
    o.t(RAD_BF16, { M, h, vd });            /* y */
    return o.finish("mla_expand_gate", operand, out);
}

int ref_mla_expand_gate_had_quant_i8g_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), h = gi(p, n_p, "heads", 0), kd = gi(p, n_p, "k_dim", 0),
                  vd = gi(p, n_p, "v_dim", 0), l = gi(p, n_p, "latent_dim", 0);
    const int64_t ng = scale_groups(h * vd, gi(p, n_p, "group", 0));
    if (M < 1 || h < 1 || kd < 1 || vd < 1 || l < 1) return RAD_E_UNSUPPORTED;
    Opd o;
    o.t(RAD_BF16, { M, h, l });             /* x */
    o.t(RAD_BF16, { h * (kd + vd), l });    /* w */
    o.t(RAD_BF16, { M, h * vd });           /* g */
    o.t((uint32_t)RAD_I8, { M, h * vd });   /* q */
    o.t((uint32_t)RAD_F32, { M, ng });      /* scale (amax / 127) */
    o.t(RAD_BF16, { M, h * vd });           /* out_bf16 */
    return o.finish("mla_expand_gate_had_quant_i8g", operand, out);
}

int ref_mla_kv_split_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), h = gi(p, n_p, "heads", 0), kd = gi(p, n_p, "k_dim", 0),
                  vd = gi(p, n_p, "v_dim", 0), r = gi(p, n_p, "rope_dim", 0);
    if (M < 1 || h < 1 || kd < 1 || vd < 1 || r < 1) return RAD_E_UNSUPPORTED;
    Opd o;
    o.t(D, { M, h * (kd + vd) });
    o.t(D, { M, r });
    o.t(D, { M, h, kd + r });
    o.t(D, { M, h, vd });
    return o.finish("mla_kv_split", operand, out);
}

int ref_mla_project_kv_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), h = gi(p, n_p, "heads", 0), kd = gi(p, n_p, "k_dim", 0),
                  vd = gi(p, n_p, "v_dim", 0), l = gi(p, n_p, "latent_dim", 0);
    const char* mode = gs(p, n_p, "mode");
    const bool absorb = mode && !std::strcmp(mode, "absorb"),
               expand = mode && !std::strcmp(mode, "expand");
    if (M < 1 || h < 1 || kd < 1 || vd < 1 || l < 1 || (!absorb && !expand)) return RAD_E_UNSUPPORTED;
    Opd o;
    o.t(RAD_BF16, { M, h, absorb ? kd : l });
    o.t(RAD_BF16, { h * (kd + vd), l });
    o.t(RAD_BF16, { M, h, absorb ? l : vd });
    return o.finish("mla_project_kv", operand, out);
}

int ref_rmsnorm_ihc_junction_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p), F = (uint32_t)RAD_F32;
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), hc = gi(p, n_p, "hc", 0),
                  rows = gi(p, n_p, "rows", 0), tail = gi(p, n_p, "tail", 1);
    if (M <= 0 || n <= 0 || hc < 1 || hc > 16 || (tail && rows != 2 * hc && rows != hc))
        return RAD_E_UNSUPPORTED;
    const bool post = rows == 2 * hc;
    Opd o;
    o.t(D, { M, n });                                 /* a, INOUT */
    o.t(D, { M, n });                                 /* b */
    o.t(F, { n });                                    /* w_post */
    o.t(F, { M, hc });                                /* post, INOUT */
    o.t(D, { M, hc * n });                            /* h, INOUT */
    if (tail) {
        o.t(F, { rows, hc * n });                     /* fn */
        o.t(F, { post ? 2 : 1 });                     /* scale */
        o.t(F, { rows });                             /* base */
        o.t(F, { n });                                /* w_next */
        o.t(D, { M, n });                             /* xn */
    } else {
        for (int i = 0; i < 5; ++i) o.skip();
    }
    o.t(D, { M, n });                                 /* y */
    if (tail) o.t(D, { M, n });                       /* x */
    else o.skip();
    if (tail && gi(p, n_p, "group", 0) == 128) {      /* the next norm's codes */
        o.t((uint32_t)RAD_I8, { M, n });              /* xq */
        o.t((uint32_t)RAD_F32, { M, n / 128 });       /* xs */    } else {
        o.skip();
        o.skip();
    }
    return o.finish("rmsnorm_ihc_junction", operand, out);
}

int ref_swiglu_clamped_had_quant_i8g_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const int64_t ng = scale_groups(n, gi(p, n_p, "group", 0));
    if (M < 1 || n < 1) return RAD_E_UNSUPPORTED;
    Opd o;
    o.t(D, { M, 2 * n });                   /* gate_up, gate half first */
    o.t((uint32_t)RAD_I8, { M, n });        /* q */
    o.t((uint32_t)RAD_F32, { M, ng });      /* scale (amax / 127) */
    o.t((uint32_t)RAD_BF16, { M, n });      /* out_bf16 -- what the codes were taken over */
    return o.finish("swiglu_clamped_had_quant_i8g", operand, out);
}

SHAPE_FN(fsq_tanh_round) {
    const int64_t M = G("M"), n = G("n");
    if (M < 1 || n < 1) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    return Opd().t(D, { M, n }).t(D, { M, n }).finish("fsq_tanh_round", operand, out);
}

SHAPE_FN(cfg_zero_euler) {
    const int64_t M = G("M"), n = G("n");
    if (M < 1 || n < 1) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p), F = (uint32_t)RAD_F32;
    return Opd().t(D, { M, n }).t(D, { 2 * M, n }).t(F, { M }).t(F, { 1 }).t(D, { M, n })
        .finish("cfg_zero_euler", operand, out);
}
