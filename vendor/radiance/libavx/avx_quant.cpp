/* avx_quant.cpp -- the quantisers, the rotation, and the Gram accumulator.
 *
 * Walsh-Hadamard, bit-identical to libref. The rotation is butterflies at strides 1, 2, 4, ... g/2,
 * pairing i with i + h where (i & h) == 0. The stride matrices commute in exact arithmetic but not
 * in f32, so libref's ascending order is kept: each butterfly is the same add and subtract on the
 * same two floats, the rotated block is bit-identical, and the rotated-int8 family holds at the
 * quantiser tolerance (1e-6). Only the lane mapping is vectorised (avx_had.h):
 *
 *   h >= VF_N   the pair (i, i+h) is two whole vectors: one add, one sub, two stores.
 *   h <  VF_N   the partner is a swizzle within one vector (adjacent lanes, lane pairs, 128-bit
 *               lanes, 256-bit halves), results selected by a lane mask. Four such strides at
 *               AVX-512, three at AVX2; left scalar they would dominate at g = 128.
 *
 * The rotation runs once per row. libref rotates each block twice (once for amax, once for the
 * codes) because it has no row-sized scratch; here the row is rotated into scratch once.
 *
 * `group` has three meanings (docs/OPS.md); reading the wrong one gives plausible numbers:
 *
 *   quant_act_i8                           one scale per row; `group` is the width of the code
 *                                          sums `asum` holds.
 *   quant_act_i8g, quant_act_fp8, dequant  contiguous elements sharing one scale; `scale` is
 *   and the fp8 fusions                    [M, ceil(n/group)].
 *   had_* int8 forms                       the rotation width; one scale per row, carrying
 *                                          1/sqrt(group).
 *   had_* fp8 forms                        both, with no normalisation: <Hw, Ha> = g <w, a>, and
 *                                          the whole g is folded into the stored weight scale at
 *                                          convert, where dividing a bf16 by a power of two is
 *                                          exact. Splitting it as int8 does would round
 *                                          amax/7/sqrt(g) into bf16 (~0.2% error per group).
 */
#include "avx_vec.h"
#include "avx_common.h"

using namespace avx;

#include "avx_had.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

/* Codes are stored with out_row; for RAD_I8 that is the vectorised clamp + cvtps/packs path
 * (avx_vec.h), bit-exact with libref's nearbyintf-and-clamp. */

/* Scale [k0, k1) of `v` into `dst` (may alias `v`). */
static inline void scale_copy(const float* v, float* dst, int64_t k0, int64_t k1, float s) {
    const vf vs = vf_set1(s);
    int64_t i = k0;
    for (; i + VF_N <= k1; i += VF_N) vf_storeu(dst + i, vf_mul(vf_loadu(v + i), vs));
    for (; i < k1; ++i) dst[i] = v[i] * s;
}

static inline void scale_row(float* v, int64_t n, float s) { scale_copy(v, v, 0, n, s); }

/* The rotated per-row int8 forms store their codes in the card's step order (libref's
 * i8_step_pos): byte c of each sixteen holds column c with bits 2 and 3 swapped, so the two middle
 * quarters of every step trade places. Permuting the values before the encode is the same
 * permutation of the codes (each code depends only on its own value and the row's scale, and the
 * amax is order-free), so the stored bytes are libref's. */
static inline void i8_step_perm(float* v, int64_t n) {
    for (int64_t k = 0; k < n; k += 16)
        for (int64_t j = 0; j < 4; ++j) std::swap(v[k + 4 + j], v[k + 8 + j]);
}

/* Rotate, step-permute, scale by amax/127, and emit int8 codes + per-row scale. */
static inline void had_emit_i8(float* buf, int64_t n, int64_t g, float norm,
                               const RadTensor* q, const RadTensor* s, int64_t r,
                               bool dense_i8 = false) {
    fwht_row(buf, n, g);
    i8_step_perm(buf, n);
    const float amax = row_amax(buf, n);
    float inv = (amax > 0.0f && std::isfinite(amax)) ? 127.0f / amax : 0.0f;
    if (!std::isfinite(inv)) inv = 0.0f;
    if (dense_i8) {
        cvt_scaled_f32_to_i8(buf, inv, (int8_t*)byte_at(q->data, q->dtype, rowoff(q, r, n)), n);
    } else {
        scale_row(buf, n, inv);
        out_row(q, rowoff(q, r, n), n, buf);
    }
    stt(s, r * laststride(s), amax / 127.0f * norm);
}

/* Gain with `wadd` folded in, widened once per launch (as in avx_norm.cpp). */
static float* widen_gain(const RadTensor* w, int64_t n, float wadd) {
    float* gain = (float*)scratch_raw((size_t)n * sizeof(float));
    const int64_t ws = laststride(w);
    if (ws == 1) row_to_f32(w->dtype, w->data, gain, n);
    else for (int64_t i = 0; i < n; ++i) gain[i] = ldt(w, i * ws);
    if (wadd != 0.0f) for (int64_t i = 0; i < n; ++i) gain[i] += wadd;
    return gain;
}

/* Optional residual add + RMSNorm into `buf`, using caller's `src` and `tmp` scratch.
 * `ss_pre_narrow`: take variance from the unrounded sum (rmsnorm_had_quant_i8) vs narrowed sum
 * (rmsnorm_quant_fp8). */
static inline void rmsnorm_row(const RadTensor* x, const RadTensor* res, const float* gain,
                               int64_t r, int64_t n, float eps, bool ss_pre_narrow,
                               float* src, float* buf, float* tmp) {
    float ss = 0.0f;
    if (res) {
        const float* xv = in_row(x, rowoff(x, r, n), n, src);
        const float* rv = in_row(res, rowoff(res, r, n), n, tmp);
        for (int64_t i = 0; i < n; ++i) buf[i] = xv[i] + rv[i];
        out_row(res, rowoff(res, r, n), n, buf);
        if (ss_pre_narrow) ss = row_sumsq(buf, n);
        if (res->dtype != RAD_F32) {
            row_from_f32(res->dtype, buf, tmp, n);
            row_to_f32(res->dtype, tmp, buf, n);
        }
        std::memcpy(src, buf, (size_t)n * sizeof(float));
        if (!ss_pre_narrow) ss = row_sumsq(src, n);
    } else {
        const float* xv = in_row(x, rowoff(x, r, n), n, src);
        if (xv != src) std::memcpy(src, xv, (size_t)n * sizeof(float));
        ss = row_sumsq(src, n);
    }
    const float sc = 1.0f / std::sqrt(ss / (float)n + eps);
    const vf vsc = vf_set1(sc);
    int64_t i = 0;
    for (; i + VF_N <= n; i += VF_N)
        vf_storeu(buf + i, vf_mul(vf_mul(vf_loadu(src + i), vsc), vf_loadu(gain + i)));
    for (; i < n; ++i) buf[i] = src[i] * sc * gain[i];
}

/* ------------------------------------------------------------------ quant_act_i8 */
/* libref's arithmetic (ref_quant.cpp): one scale per row, max(amax, 1e-8) / 127, codes rounded to
 * nearest even and stored in the step order, the middle two dwords of every 16-byte step
 * exchanged. `asum` gets the per-`group` code sums, group-major [n/group][ceil(M/16)*16], taken
 * from the row-major codes before the exchange. */
AVX_KERNEL(quant_act_i8) {
    if (!rad_args_have(a, 3)) return RAD_E_INVAL;
    const RadTensor *x = &a->t[0], *q = &a->t[1], *s = &a->t[2];
    const RadTensor* as = rad_arg_in(a, 3);
    const int64_t n = p_int(a, "n", 0);
    if (n <= 0 || n % 16) return RAD_E_SHAPE;
    if (q->dtype != RAD_I8) return RAD_E_DTYPE;
    if (!dense_row(q)) return RAD_E_STRIDE;
    const int64_t rows = numel(x) / n;
    if (rows <= 0 || numel(q) < rows * n || numel(s) < rows) return RAD_E_SHAPE;
    const int64_t g = as ? p_int(a, "group", 0) : 0;
    const int64_t mpad = (rows + 15) / 16 * 16;
    if (as && (g <= 0 || n % g || numel(as) < n / g * mpad)) return RAD_E_SHAPE;

    AVX_PARALLEL_FOR_IF(rows * n >= AVX_PAR_MIN)
    for (int64_t r = 0; r < rows; ++r) {
        float* buf = scratch_f32((size_t)n);
        const float* v = in_row(x, rowoff(x, r, n), n, buf);
        int8_t* qb = (int8_t*)byte_at(q->data, q->dtype, rowoff(q, r, n));
        const float scale = std::max(row_amax(v, n), 1e-8f) / 127.0f;
        cvt_scaled_f32_to_i8(v, 1.0f / scale, qb, n);
        stt(s, rowoff(s, r, 1), scale);
        for (int64_t gi = 0; as && gi < n / g; ++gi) {
            int64_t sum = 0;
            for (int64_t i = gi * g; i < (gi + 1) * g; ++i) sum += qb[i];
            stt(as, offlin(as, gi * mpad + r), (float)sum);
        }
        for (int64_t k = 0; k < n; k += 16) {
            uint32_t d1, d2;
            std::memcpy(&d1, qb + k + 4, 4);
            std::memcpy(&d2, qb + k + 8, 4);
            std::memcpy(qb + k + 4, &d2, 4);
            std::memcpy(qb + k + 8, &d1, 4);
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ quant_act_i8g */
/* libr4d's quant_act_i8g: per `group` contiguous elements a scale amax * (1/127) (1 for an
 * all-zero group), codes x * (1/scale) rounded to nearest even, row-major. */
AVX_KERNEL(quant_act_i8g) {
    if (!rad_args_have(a, 3)) return RAD_E_INVAL;
    const RadTensor *x = &a->t[0], *q = &a->t[1], *s = &a->t[2];
    const int64_t n = p_int(a, "n", 0);
    if (n <= 0) return RAD_E_SHAPE;
    const int64_t rows = numel(x) / n;
    if (rows <= 0 || numel(q) < rows * n) return RAD_E_SHAPE;

    int64_t g = p_int(a, "group", 0);
    if (g <= 0 || g > n) g = n;
    const int64_t ngrp = (n + g - 1) / g;
    if (numel(s) < rows * ngrp) return RAD_E_SHAPE;

    const bool dense_i8 = q->dtype == RAD_I8 && dense_row(q);
    AVX_PARALLEL_FOR_IF(rows * n >= AVX_PAR_MIN)
    for (int64_t r = 0; r < rows; ++r) {
        float* buf = scratch_f32((size_t)n);
        const float* v = in_row(x, rowoff(x, r, n), n, buf);
        int8_t* qb = dense_i8 ? (int8_t*)byte_at(q->data, q->dtype, rowoff(q, r, n)) : nullptr;
        float* w = dense_i8 ? nullptr : scratch_f32_b((size_t)n);
        for (int64_t gi = 0; gi < ngrp; ++gi) {
            const int64_t k0 = gi * g, k1 = (k0 + g < n) ? k0 + g : n;
            const float amax = row_amax(v + k0, k1 - k0);
            float sc = amax > 0.0f ? amax * (1.0f / 127.0f) : 1.0f;
            float inv = (sc > 0.0f && std::isfinite(sc)) ? 1.0f / sc : 0.0f;
            if (!std::isfinite(inv)) { sc = 1.0f; inv = 0.0f; }
            if (dense_i8) cvt_scaled_f32_to_i8(v + k0, inv, qb + k0, k1 - k0);
            else          scale_copy(v, w, k0, k1, inv);
            stt(s, rowoff(s, r, ngrp) + gi * laststride(s), sc);
        }
        if (!dense_i8) out_row(q, rowoff(q, r, n), n, w);
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ had_quant_act_i8 */
/* Rotation at width `group`, then symmetric int8 with one scale per row carrying the
 * 1/sqrt(group); amax is over the whole rotated row. */
AVX_KERNEL(had_quant_act_i8) {
    if (!rad_args_have(a, 3)) return RAD_E_INVAL;
    const RadTensor *x = &a->t[0], *q = &a->t[1], *s = &a->t[2];
    const int64_t n = p_int(a, "n", 0);
    const int64_t g = p_int(a, "group", 0);
    if (n <= 0 || !pow2(g) || n % g != 0) return RAD_E_SHAPE;
    if (g > AVX_HAD_MAX) return RAD_E_UNSUPPORTED;
    if (n % 16) return RAD_E_SHAPE;                 /* whole steps, as libref */
    const int64_t rows = numel(x) / n;
    if (rows <= 0 || numel(q) < rows * n || numel(s) < rows) return RAD_E_SHAPE;
    const float norm = 1.0f / std::sqrt((float)g);

    const bool dense_i8 = q->dtype == RAD_I8 && dense_row(q);
    AVX_PARALLEL_FOR_IF(rows * n >= AVX_PAR_MIN)
    for (int64_t r = 0; r < rows; ++r) {
        float* buf = scratch_f32((size_t)n);
        /* in_row may return the operand itself for dense f32; copy before the in-place rotation
         * so the input is not modified. */
        const float* v = in_row(x, rowoff(x, r, n), n, buf);
        if (v != buf) std::memcpy(buf, v, (size_t)n * sizeof(float));
        had_emit_i8(buf, n, g, norm, q, s, r, dense_i8);
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ had_rotate */
/* prism-ml's Walsh-Hadamard basis (libref/ref_quant.cpp ref_had_rotate):
 * forward, each value times its column's sign, the butterflies, one multiply by the f32
 * 1/sqrt(block); inverse, the butterflies and the multiply, then the signs. The butterflies are
 * fwht's, libref's in libref's order, and each product is the one libref forms, so the bits are
 * libref's. The row is read whole into scratch before it is written, so y may be x. */
AVX_KERNEL(had_rotate) {
    const RadTensor *x = rad_arg_in(a, 0), *sg = rad_arg_in(a, 1), *y = rad_arg_in(a, 2);
    if (!x || !y) return RAD_E_INVAL;
    const int64_t n = p_int(a, "n", 0), blk = p_int(a, "block", 0);
    const int64_t inv = p_int(a, "inverse", 0);
    if (n <= 0 || blk < 2 || !pow2(blk) || n % blk) return RAD_E_SHAPE;
    if (blk > AVX_HAD_MAX) return RAD_E_UNSUPPORTED;
    if (inv != 0 && inv != 1) return RAD_E_INVAL;
    const int64_t rows = rows_of(y, n);
    if (rows <= 0 || rows_of(x, n) < rows) return RAD_E_SHAPE;
    if (sg && (numel(sg) != n || rows_pitch(sg, n) < 0)) return RAD_E_SHAPE;
    /* A row of n over trailing axes at its leading axis's pitch, as ref_had_rotate reads it. */
    const int64_t xp = rows_pitch(x, n), yp = rows_pitch(y, n);
    if (xp < 0 || yp < 0) return RAD_E_STRIDE;
    std::vector<float> sv;
    if (sg) {
        sv.resize((size_t)n);
        const float* s = in_row(sg, 0, n, sv.data());
        if (s != sv.data()) std::memcpy(sv.data(), s, (size_t)n * sizeof(float));
    }
    const float scale = (float)(1.0 / std::sqrt((double)blk));

    AVX_PARALLEL_FOR_IF(rows * n >= AVX_PAR_MIN)
    for (int64_t r = 0; r < rows; ++r) {
        float* buf = scratch_f32((size_t)n);
        const float* v = in_row(x, xp ? r * xp : rowoff(x, r, n), n, buf);
        if (v != buf) std::memcpy(buf, v, (size_t)n * sizeof(float));
        if (sg && !inv)
            for (int64_t c = 0; c < n; ++c) buf[c] = buf[c] * sv[(size_t)c];
        fwht_row(buf, n, blk);
        scale_row(buf, n, scale);
        if (sg && inv)
            for (int64_t c = 0; c < n; ++c) buf[c] = buf[c] * sv[(size_t)c];
        out_row(y, yp ? r * yp : rowoff(y, r, n), n, buf);
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ rmsnorm_had_quant_i8 */
/* Fused rmsnorm + Hadamard + quant_act_i8, the w4a8 counterpart of a plain rmsnorm.
 *
 * With `residual` (the fused_add_rms_norm form) the sum is written back into `residual` (INOUT;
 * the next layer's shortcut reads it). As in libref, the variance comes from the f32 sum and the
 * rotation reads the sum narrowed to the residual's dtype.
 *
 * `out_bf16` receives the post-norm, pre-rotation row for a layer that also has a bf16 consumer. */
AVX_KERNEL(rmsnorm_had_quant_i8) {
    if (!a || !a->t || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor *x = &a->t[0], *w = &a->t[2], *q = &a->t[3], *s = &a->t[4];
    const RadTensor* res = rad_arg_in(a, 1);
    const RadTensor* ob  = rad_arg_in(a, 5);
    if (!x->data || !w->data || !q->data || !s->data) return RAD_E_INVAL;
    const int64_t n = p_int(a, "n", w->rank ? w->shape[w->rank - 1] : 0);
    const int64_t g = p_int(a, "group", 0);
    const float eps = p_f32(a, "eps", 1e-6f);
    const float wadd = p_f32(a, "wadd", 0.0f);
    if (n <= 0 || !pow2(g) || n % g != 0) return RAD_E_SHAPE;
    if (g > AVX_HAD_MAX) return RAD_E_UNSUPPORTED;
    if (n % 16) return RAD_E_SHAPE;                 /* whole steps, as libref */
    const int64_t rows = numel(x) / n;
    if (rows <= 0 || numel(q) < rows * n || numel(s) < rows || numel(w) < n) return RAD_E_SHAPE;
    if (res && numel(res) < rows * n) return RAD_E_SHAPE;
    if (ob && numel(ob) < rows * n) return RAD_E_SHAPE;
    const float norm = 1.0f / std::sqrt((float)g);

    float* gain = widen_gain(w, n, wadd);

    const size_t tmp_n = (size_t)n * (res && rad_dtype_bits(res->dtype) > 32 ? 2u : 1u);
    AVX_PARALLEL_FOR_IF(rows * n >= AVX_PAR_MIN)
    for (int64_t r = 0; r < rows; ++r) {
        float* src = scratch_f32((size_t)n);
        float* buf = scratch_f32_b((size_t)n);
        float* tmp = scratch_f32_c(tmp_n);
        rmsnorm_row(x, res, gain, r, n, eps, true, src, buf, tmp);
        if (ob) out_row(ob, rowoff(ob, r, n), n, buf);   /* post-norm, pre-rotation */
        had_emit_i8(buf, n, g, norm, q, s, r);
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ gated_had_quant_i8 */
/* Gated product, then the rotation and the quantiser. `act` selects the w4a8 site: silu(a)*b is
 * down_proj's input, sigmoid(a)*b is o_proj's on a gated-attention layer. `mode` is libr4d's
 * integer spelling of the same choice.
 *
 * With `b` absent, `a` is a packed [M, 2n] gate_up plane, gate first. */
AVX_KERNEL(gated_had_quant_i8) {
    if (!a || !a->t || a->n_t < 4) return RAD_E_INVAL;
    const RadTensor *ga = &a->t[0], *q = &a->t[2], *s = &a->t[3];
    const RadTensor* up = rad_arg_in(a, 1);
    if (!ga->data || !q->data || !s->data) return RAD_E_INVAL;
    const int64_t n = p_int(a, "n", 0);
    const int64_t g = p_int(a, "group", 0);
    static const char* kActs[] = { "silu", "sigmoid", "situ" };
    const int act = p_enum(a, "act", kActs, 3, (int)p_int(a, "mode", 0));
    const float gcap = p_f32(a, "gate_cap", 0.0f), ucap = p_f32(a, "up_cap", 0.0f);
    if (n <= 0 || !pow2(g) || n % g != 0) return RAD_E_SHAPE;
    if (act < 0 || act > 2) return RAD_E_INVAL;
    if (!(gcap >= 0.0f) || !(ucap >= 0.0f) || !std::isfinite(gcap) || !std::isfinite(ucap))
        return RAD_E_INVAL;
    if (g > AVX_HAD_MAX) return RAD_E_UNSUPPORTED;
    if (n % 16) return RAD_E_SHAPE;                 /* whole steps, as libref */
    const int64_t rows = numel(q) / n;
    if (rows <= 0 || numel(s) < rows) return RAD_E_SHAPE;
    if (numel(ga) < rows * (up ? n : 2 * n)) return RAD_E_SHAPE;
    if (up && numel(up) < rows * n) return RAD_E_SHAPE;
    const float norm = 1.0f / std::sqrt((float)g);
    const int64_t gw = up ? n : 2 * n;

    AVX_PARALLEL_FOR_IF(rows * n >= AVX_PAR_MIN)
    for (int64_t r = 0; r < rows; ++r) {
        float* gbuf = scratch_f32((size_t)gw);
        float* ubuf = scratch_f32_b((size_t)n);
        float* out  = scratch_f32_c((size_t)n);
        const float* gv = in_row(ga, rowoff(ga, r, gw), gw, gbuf);
        const float* uv = up ? in_row(up, rowoff(up, r, n), n, ubuf) : gv + n;

        int64_t i = 0;
        /* SiTU runs scalar: its tanh is libm's, not the vector approximation silu uses. */
        if (act != 2)
            for (; i + VF_N <= n; i += VF_N) {
                const vf gt = vf_loadu(gv + i);
                const vf act_v = (act == 1) ? vf_sigmoid(gt) : vf_silu(gt);
                vf_storeu(out + i, vf_mul(act_v, vf_loadu(uv + i)));
            }
        for (; i < n; ++i) {
            const float gt = gv[i];
            if (act == 2) {
                const float ga_ = gcap > 0 ? gcap * sc_tanh(gt / gcap) : gt;
                const float ua_ = ucap > 0 ? ucap * sc_tanh(uv[i] / ucap) : uv[i];
                out[i] = ga_ * (1.0f / (1.0f + sc_exp(-gt))) * ua_;
                continue;
            }
            const float sg = 1.0f / (1.0f + sc_exp(-gt));
            out[i] = (act == 1 ? sg : gt * sg) * uv[i];
        }

        had_emit_i8(out, n, g, norm, q, s, r);
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ dequant_w4 */
/* The packed 4-bit weight back to row-major bf16 [N, K], as libref reads it (ref_quant.cpp): eight
 * nibbles a dword in fragment order [t][kb][lh][r][s], t = n / 16, r = n % 16, kb = k / 64,
 * s = (k % 64) / 16, the k inside a step 4 * lh + {0, 8, 1, 9, 2, 10, 3, 11}[i]; the scale dword at
 * [t][g][r] holds the f16 scale low and -(1024 + zero) high. `twos` reads the nibble as two's
 * complement with no zero point. A table's inverse, run where weights are checked, so scalar. */
AVX_KERNEL(dequant_w4) {
    if (!rad_args_have(a, 3)) return RAD_E_INVAL;
    const RadTensor *wq = &a->t[0], *ws = &a->t[1], *y = &a->t[2];
    if (y->rank < 2) return RAD_E_SHAPE;
    const int64_t N = y->shape[0], K = y->shape[1];
    const int64_t group = p_int(a, "group", 128);
    const int64_t twos  = p_int(a, "twos", 1);
    if (N <= 0 || K <= 0 || N % 16 || K % 64 || group < 1 || K % group) return RAD_E_SHAPE;
    if (!rad_tensor_is_contiguous(wq) || !rad_tensor_is_contiguous(ws)) return RAD_E_STRIDE;
    const int64_t nkb = K / 64, ng = K / group;
    if (rad_dtype_bytes(wq->dtype, numel(wq)) < (N * K / 8) * 4 ||
        rad_dtype_bytes(ws->dtype, numel(ws)) < N * ng * 4)
        return RAD_E_SHAPE;
    static const int kOff[8] = { 0, 8, 1, 9, 2, 10, 3, 11 };
    const uint32_t* Wq = (const uint32_t*)wq->data;
    const uint32_t* Ws = (const uint32_t*)ws->data;
    const int64_t y_s0 = y->stride[0], y_s1 = y->stride[1];

    AVX_PARALLEL_FOR_IF(N * K >= AVX_PAR_MIN)
    for (int64_t idx = 0; idx < N * K / 8; ++idx) {
        const int64_t s  = idx & 3, r = (idx >> 2) & 15, lh = (idx >> 6) & 1;
        const int64_t kb = (idx >> 7) % nkb, t = (idx >> 7) / nkb;
        const int64_t row = t * 16 + r, kbase = kb * 64 + s * 16 + 4 * lh;
        const uint32_t w  = Wq[idx];
        for (int i = 0; i < 8; ++i) {
            const int64_t k = kbase + kOff[i];
            const uint32_t sz = Ws[(size_t)(t * ng + k / group) * 16 + (size_t)r];
            const float sc   = rad_f16_to_f32((uint16_t)(sz & 0xFFFFu));
            const float zero = -rad_f16_to_f32((uint16_t)(sz >> 16)) - 1024.f;
            const int n = (int)((w >> (4 * i)) & 0xF);
            const float q = twos ? (float)((n ^ 8) - 8) : (float)n;
            stt(y, row * y_s0 + k * y_s1, (q - (twos ? 0.f : zero)) * sc);
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ dequant */
/* q * scale, with the scale tensor's extent giving the group count. The inverse of quant_act_i8
 * only; it does not undo a rotation. */
AVX_KERNEL(dequant) {
    if (!rad_args_have(a, 3)) return RAD_E_INVAL;
    const RadTensor *q = &a->t[0], *s = &a->t[1], *y = &a->t[2];
    const int64_t n = p_int(a, "n", 0);
    if (n <= 0) return RAD_E_SHAPE;
    const int64_t rows = numel(y) / n;
    if (rows <= 0 || numel(q) < rows * n) return RAD_E_SHAPE;
    const int64_t ngrp = numel(s) / rows > 0 ? numel(s) / rows : 1;
    int64_t g = p_int(a, "group", 0);
    if (g <= 0) g = (n + ngrp - 1) / ngrp;
    if (numel(s) < rows * ngrp) return RAD_E_SHAPE;

    AVX_PARALLEL_FOR_IF(rows * n >= AVX_PAR_MIN)
    for (int64_t r = 0; r < rows; ++r) {
        float* buf = scratch_f32((size_t)n);
        float* out = scratch_f32_b((size_t)n);
        const float* v = in_row(q, rowoff(q, r, n), n, buf);
        const int64_t sb = rowoff(s, r, ngrp), ss = laststride(s);
        /* Per group, with the scale hoisted (libref divides per element to find it). Same
         * product. */
        for (int64_t gi = 0; gi < ngrp; ++gi) {
            const int64_t k0 = gi * g;
            if (k0 >= n) break;
            const int64_t k1 = (k0 + g < n) ? k0 + g : n;
            scale_copy(v, out, k0, k1, ldt(s, sb + gi * ss));
        }
        /* Elements past the described groups use the last group's scale, as libref clamps
         * (`gi < ngrp ? gi : ngrp - 1`). */
        if (ngrp * g < n) {
            const float sc = ldt(s, sb + (ngrp - 1) * ss);
            for (int64_t i = ngrp * g; i < n; ++i) out[i] = v[i] * sc;
        }
        out_row(y, rowoff(y, r, n), n, out);
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ quant_act_fp8 */
/* Conventions shared with libr4d's kernel:
 *
 *   448        E4M3's largest finite value. scale = amax / 448 is a dequant multiplier, the same
 *              sense as a checkpoint's `weight_scale_inv`, so the GEMM multiplies the two scales.
 *   scale 1    for an all-zero group (amax/448 = 0 has no reciprocal), because the GEMM
 *              multiplies the block scales and 0 would erase the weight's.
 *   the clamp  amax * (1/scale) can land an ulp above 448 after rounding the reciprocal, which
 *              would encode as NaN. */
AVX_KERNEL(quant_act_fp8) {
    if (!rad_args_have(a, 3)) return RAD_E_INVAL;
    const RadTensor *x = &a->t[0], *q = &a->t[1], *s = &a->t[2];
    const int64_t n = p_int(a, "n", 0);
    if (n <= 0) return RAD_E_SHAPE;
    const int64_t rows = numel(x) / n;
    if (rows <= 0 || numel(q) < rows * n) return RAD_E_SHAPE;

    int64_t g = p_int(a, "group", 0);
    if (g <= 0 || g > n) g = n;
    const int64_t ngrp = (n + g - 1) / g;
    if (numel(s) < rows * ngrp) return RAD_E_SHAPE;
    /* `ue8m0` 1: each scale rounded up to a power of two (MXFP8's E8M0 scales). */
    const bool ue8m0 = p_int(a, "ue8m0", 0) != 0;

    AVX_PARALLEL_FOR_IF(rows * n >= AVX_PAR_MIN)
    for (int64_t r = 0; r < rows; ++r) {
        float* buf = scratch_f32((size_t)n);
        float* out = scratch_f32_b((size_t)n);
        const float* v = in_row(x, rowoff(x, r, n), n, buf);
        for (int64_t gi = 0; gi < ngrp; ++gi) {
            const int64_t k0 = gi * g, k1 = (k0 + g < n) ? k0 + g : n;
            float sc;
            fp8_group(v, out, k0, k1, &sc, 448.0f, ue8m0);
            stt(s, rowoff(s, r, ngrp) + gi * laststride(s), sc);
        }
        out_row(q, rowoff(q, r, n), n, out);
    }
    return RAD_OK;
}

/* ------------------------------------------------------------- quant_cols_fp8 */
/* libref's ref_quant_cols_fp8: one scale per column over all rows (amax * (1/448), 1 for an
 * all-zero column), codes clamp(x * (1/scale), +-448) to nearest even. Two passes over the rows,
 * each row's columns at once: the column maxima, then the codes. */
AVX_KERNEL(quant_cols_fp8) {
    if (!rad_args_have(a, 3)) return RAD_E_INVAL;
    const RadTensor *x = &a->t[0], *y = &a->t[1], *s = &a->t[2];
    const int64_t n = p_int(a, "n", 0);
    if (n <= 0) return RAD_E_SHAPE;
    const int64_t rows = numel(x) / n;
    if (rows <= 0 || numel(y) < rows * n || numel(s) < n) return RAD_E_SHAPE;
    std::vector<float> amax((size_t)n, 0.0f), inv((size_t)n);
    {
        float* buf = scratch_f32((size_t)n);
        for (int64_t r = 0; r < rows; ++r) {
            const float* v = in_row(x, rowoff(x, r, n), n, buf);
            for (int64_t c = 0; c < n; ++c)
                amax[(size_t)c] = std::max(amax[(size_t)c], std::fabs(v[c]));
        }
    }
    for (int64_t c = 0; c < n; ++c) {
        float sc = amax[(size_t)c] > 0.0f ? amax[(size_t)c] * (1.0f / 448.0f) : 1.0f;
        float iv = (sc > 0.0f && std::isfinite(sc)) ? 1.0f / sc : 0.0f;
        if (!std::isfinite(iv)) { sc = 1.0f; iv = 0.0f; }
        inv[(size_t)c] = iv;
        stt(s, offlin(s, c), sc);
    }
    AVX_PARALLEL_FOR_IF(rows * n >= AVX_PAR_MIN)
    for (int64_t r = 0; r < rows; ++r) {
        float* buf = scratch_f32((size_t)n);
        float* out = scratch_f32_b((size_t)n);
        const float* v = in_row(x, rowoff(x, r, n), n, buf);
        for (int64_t c = 0; c < n; ++c) {
            const float t = v[c] * inv[(size_t)c];
            out[c] = t > 448.0f ? 448.0f : (t < -448.0f ? -448.0f : t);
        }
        out_row(y, rowoff(y, r, n), n, out);
    }
    return RAD_OK;
}

/* ------------------------------------------------------------- rmsnorm_quant_fp8 */
/* RMS norm, optional residual add, and quant_act_fp8 in one pass.
 *
 * With `residual`, the sum is written back narrowed to that tensor's dtype and the whole norm,
 * variance included, is taken over the narrowed sum: the `add` + `rmsnorm` pair, unlike
 * rmsnorm_add, which takes its variance from the unrounded sum. The normalised row is narrowed to
 * bf16 before the codes are taken (avx_had.h). */
AVX_KERNEL(rmsnorm_quant_fp8) {
    if (!a || !a->t || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor *x = &a->t[0], *w = &a->t[2], *q = &a->t[3], *s = &a->t[4];
    const RadTensor* res = rad_arg_in(a, 1);
    const RadTensor* ob  = rad_arg_in(a, 5);
    if (!x->data || !w->data || !q->data || !s->data) return RAD_E_INVAL;
    const int64_t n = p_int(a, "n", w->rank ? w->shape[w->rank - 1] : 0);
    const float eps = p_f32(a, "eps", 1e-6f);
    const float wadd = p_f32(a, "wadd", 0.0f);
    if (n <= 0) return RAD_E_SHAPE;
    int64_t g = p_int(a, "group", 0);
    if (g <= 0 || g > n) g = n;
    const int64_t ngrp = (n + g - 1) / g;
    const int64_t rows = numel(x) / n;
    if (rows <= 0 || numel(q) < rows * n || numel(s) < rows * ngrp || numel(w) < n)
        return RAD_E_SHAPE;
    if (res && numel(res) < rows * n) return RAD_E_SHAPE;
    if (ob && numel(ob) < rows * n) return RAD_E_SHAPE;

    float* gain = widen_gain(w, n, wadd);

    const size_t tmp_n = (size_t)n * (res && rad_dtype_bits(res->dtype) > 32 ? 2u : 1u);
    AVX_PARALLEL_FOR_IF(rows * n >= AVX_PAR_MIN)
    for (int64_t r = 0; r < rows; ++r) {
        float* src = scratch_f32((size_t)n);
        float* buf = scratch_f32_b((size_t)n);
        float* tmp = scratch_f32_c(tmp_n);
        rmsnorm_row(x, res, gain, r, n, eps, false, src, buf, tmp);
        narrow_bf16(buf, n, tmp);
        fp8_emit(buf, src, n, g, q, s, ob, r);
    }
    return RAD_OK;
}

/* ------------------------------------------------------------- gated_quant_fp8 */
/* act(gate) * up over a packed [M, 2n] gate_up plane (gate first), then quant_act_fp8 over the
 * bf16-narrowed product. `act` is silu or sigmoid (`mode` is libr4d's integer form); default
 * silu. */
AVX_KERNEL(gated_quant_fp8) {
    if (!rad_args_have(a, 3)) return RAD_E_INVAL;
    const RadTensor *gu = &a->t[0], *q = &a->t[1], *s = &a->t[2];
    const RadTensor* ob = rad_arg_in(a, 3);
    const int64_t n = p_int(a, "n", 0);
    static const char* kActs[] = { "silu", "sigmoid", "situ", "gelu_tanh" };
    const int act = p_enum(a, "act", kActs, 4, (int)p_int(a, "mode", 0));
    const float gcap = p_f32(a, "gate_cap", 0.0f), ucap = p_f32(a, "up_cap", 0.0f);
    const bool ue8m0 = q->dtype != RAD_I8 && p_int(a, "ue8m0", 0) != 0;
    if (n <= 0) return RAD_E_SHAPE;
    if (act < 0 || act > 3) return RAD_E_INVAL;
    if (!(gcap >= 0.0f) || !(ucap >= 0.0f) || !std::isfinite(gcap) || !std::isfinite(ucap))
        return RAD_E_INVAL;
    int64_t g = p_int(a, "group", 0);
    if (g <= 0 || g > n) g = n;
    const int64_t ngrp = (n + g - 1) / g;
    const int64_t rows = numel(gu) / (2 * n);
    if (rows <= 0 || numel(q) < rows * n || numel(s) < rows * ngrp) return RAD_E_SHAPE;
    if (ob && numel(ob) < rows * n) return RAD_E_SHAPE;

    AVX_PARALLEL_FOR_IF(rows * n >= AVX_PAR_MIN)
    for (int64_t r = 0; r < rows; ++r) {
        float* gbuf = scratch_f32((size_t)(2 * n));
        float* out  = scratch_f32_b((size_t)n);
        float* tmp  = scratch_f32_c((size_t)n);
        const float* gv = in_row(gu, rowoff(gu, r, 2 * n), 2 * n, gbuf);
        const float* uv = gv + n;
        if (act < 2) {
            gate_bf16(gv, uv, out, n, act, tmp);
        } else if (act == 3) {
            const float k0 = 0.7978845608028654f, k1 = 0.044715f;
            for (int64_t i = 0; i < n; ++i) {
                const float gt = gv[i];
                out[i] = 0.5f * gt * (1.0f + std::tanh(k0 * (gt + k1 * gt * gt * gt))) * uv[i];
            }
            narrow_bf16(out, n, tmp);
        } else {
            for (int64_t i = 0; i < n; ++i) {
                const float gt = gv[i];
                const float ga_ = gcap > 0 ? gcap * sc_tanh(gt / gcap) : gt;
                const float ua_ = ucap > 0 ? ucap * sc_tanh(uv[i] / ucap) : uv[i];
                out[i] = ga_ * (1.0f / (1.0f + sc_exp(-gt))) * ua_;
            }
            narrow_bf16(out, n, tmp);
        }
        fp8_emit(out, tmp, n, g, q, s, ob, r, ue8m0);
    }
    return RAD_OK;
}

/* Shared helper: optional unrotated BF16 store, width-128 Walsh-Hadamard rotation, and per-group
 * symmetric int8 quantisation (amax / 127). Rotates `buf` in place. */
static inline void had_i8g_emit(float* buf, float* codes, int64_t n, int64_t g,
                                const RadTensor* q, const RadTensor* s, const RadTensor* ob,
                                int64_t r) {
    if (ob) out_row(ob, rowoff(ob, r, n), n, buf);
    const int64_t rw = g > 128 ? 128 : g;
    fwht_row(buf, n, rw);
    fp8_emit(buf, codes, n, g, q, s, nullptr, r, false);
}

/* Tanh-clamped squared ReLU narrowed to BF16: max(limit * tanh(x / limit), 0)^2. Scalar libm
 * tanh matches libref's intermediate rounding. */
static inline void relu2_clamped_bf16(const float* xv, float* dst, int64_t n, float limit,
                                      bool round) {
    for (int64_t i = 0; i < n; ++i) {
        float t = limit * sc_tanh(xv[i] / limit);
        if (round) t = rad_bf16_to_f32(rad_f32_to_bf16(t));
        if (!(t >= 0.0f) && !std::isnan(t)) t = 0.0f;
        dst[i] = rad_bf16_to_f32(rad_f32_to_bf16(t * t));
    }
}

/* ------------------------------------------------------------- relu2_clamped_quant_fp8 */
AVX_KERNEL(relu2_clamped_quant_fp8) {
    if (!rad_args_have(a, 3)) return RAD_E_INVAL;
    const RadTensor *x = &a->t[0], *q = &a->t[1], *s = &a->t[2];
    const RadTensor* ob = rad_arg_in(a, 3);
    const RadTensor* ar = rad_arg_in(a, 4);
    const int64_t n = p_int(a, "n", 0);
    const float limit = p_f32(a, "limit", 0.0f);
    const bool round = p_int(a, "round", 0) != 0;
    const bool ue8m0 = q->dtype != RAD_I8 && p_int(a, "ue8m0", 0) != 0;
    if (n <= 0 || !std::isfinite(limit) || !(limit > 0.0f)) return RAD_E_SHAPE;
    int64_t g = p_int(a, "group", 0);
    if (g <= 0 || g > n) g = n;
    const int64_t ngrp = (n + g - 1) / g;
    const int64_t rows = numel(x) / n;
    if (rows <= 0 || numel(q) < rows * n || numel(s) < rows * ngrp) return RAD_E_SHAPE;
    if (ob && numel(ob) < rows * n) return RAD_E_SHAPE;
    int64_t active = rows;
    if (ar) {
        if (ar->dtype != RAD_I32 || numel(ar) < 1) return RAD_E_SHAPE;
        const int64_t v = (int64_t)((const int32_t*)ar->data)[0];
        active = v < 0 ? 0 : (v < rows ? v : rows);
    }

    AVX_PARALLEL_FOR_IF(active * n >= AVX_PAR_MIN)
    for (int64_t r = 0; r < active; ++r) {
        float* xbuf = scratch_f32((size_t)n);
        float* vbuf = scratch_f32_b((size_t)n);
        float* codes = scratch_f32_c((size_t)n);
        const float* xv = in_row(x, rowoff(x, r, n), n, xbuf);
        relu2_clamped_bf16(xv, vbuf, n, limit, round);
        fp8_emit(vbuf, codes, n, g, q, s, ob, r, ue8m0);
    }
    return RAD_OK;
}

/* ----------------------------------------------------------- relu2_clamped_had_quant_i8g */
AVX_KERNEL(relu2_clamped_had_quant_i8g) {
    if (!rad_args_have(a, 3)) return RAD_E_INVAL;
    const RadTensor *x = &a->t[0], *q = &a->t[1], *s = &a->t[2];
    const RadTensor* ob = rad_arg_in(a, 3);
    if (q->dtype != RAD_I8) return RAD_E_DTYPE;
    const int64_t n = p_int(a, "n", 0);
    const float limit = p_f32(a, "limit", 0.0f);
    const bool round = p_int(a, "round", 0) != 0;
    const int64_t g = p_int(a, "group", 128);
    if (n <= 0 || !std::isfinite(limit) || !(limit > 0.0f)) return RAD_E_SHAPE;
    if ((g != 128 && g != 256) || n % g != 0) return RAD_E_SHAPE;
    const int64_t ngrp = n / g;
    const int64_t rows = numel(x) / n;
    if (rows <= 0 || numel(q) < rows * n || numel(s) < rows * ngrp) return RAD_E_SHAPE;
    if (ob && numel(ob) < rows * n) return RAD_E_SHAPE;

    AVX_PARALLEL_FOR_IF(rows * n >= AVX_PAR_MIN)
    for (int64_t r = 0; r < rows; ++r) {
        float* xbuf = scratch_f32((size_t)n);
        float* vbuf = scratch_f32_b((size_t)n);
        float* codes = scratch_f32_c((size_t)n);
        const float* xv = in_row(x, rowoff(x, r, n), n, xbuf);
        relu2_clamped_bf16(xv, vbuf, n, limit, round);
        had_i8g_emit(vbuf, codes, n, g, q, s, ob, r);
    }
    return RAD_OK;
}

/* ----------------------------------------------------------- wres_read_had_quant_i8g */
AVX_KERNEL(wres_read_had_quant_i8g) {
    if (!rad_args_have(a, 5)) return RAD_E_INVAL;
    const RadTensor *st = &a->t[0], *rl = &a->t[1], *w = &a->t[2], *q = &a->t[3], *s = &a->t[4];
    const RadTensor* ob = rad_arg_in(a, 5);
    if (q->dtype != RAD_I8) return RAD_E_DTYPE;
    const int64_t n = p_int(a, "n", 0), ns = p_int(a, "streams", 0), g = p_int(a, "group", 128);
    const float eps = p_f32(a, "eps", 1e-6f), wadd = p_f32(a, "wadd", 0.0f);
    if (n <= 0 || ns < 1 || ns > 8 || (g != 128 && g != 256) || n % g != 0) return RAD_E_SHAPE;
    const int64_t hn = ns * n, ngrp = n / g;
    const int64_t rows = rows_of(q, n);
    if (rows <= 0 || numel(st) < rows * hn || numel(rl) < ns || numel(w) < n ||
        numel(s) < rows * ngrp)
        return RAD_E_SHAPE;
    if (ob && numel(ob) < rows * n) return RAD_E_SHAPE;

    float f[8];
    const int64_t rls = laststride(rl);
    for (int64_t k = 0; k < ns; ++k)
        f[k] = narrow1(st->dtype, 1.0f / (1.0f + sc_exp(-ldt(rl, k * rls))));
    float* gain = widen_gain(w, n, wadd);

    AVX_PARALLEL_FOR_IF(rows * hn >= AVX_PAR_MIN)
    for (int64_t r = 0; r < rows; ++r) {
        float* sbuf = scratch_f32((size_t)hn);
        float* rd = scratch_f32_b((size_t)n);
        float* tmp = scratch_f32_c((size_t)n * (rad_dtype_bits(st->dtype) > 32 ? 2u : 1u));
        const float* srow = in_row(st, rowoff(st, r, hn), hn, sbuf);
        for (int64_t i = 0; i < n; ++i) rd[i] = 0.0f;
        for (int64_t k = 0; k < ns; ++k) {
            const float fk = f[k];
            const float* sk = srow + k * n;
            const vf vfk = vf_set1(fk);
            int64_t i = 0;
            for (; i + VF_N <= n; i += VF_N)
                vf_storeu(rd + i, vf_add(vf_loadu(rd + i), vf_mul(vfk, vf_loadu(sk + i))));
            for (; i < n; ++i) rd[i] = rd[i] + fk * sk[i];
        }
        if (st->dtype != RAD_F32) {
            row_from_f32(st->dtype, rd, tmp, n);
            row_to_f32(st->dtype, tmp, rd, n);
        }
        double ss2 = 0.0;
        for (int64_t i = 0; i < n; ++i) ss2 += (double)rd[i] * (double)rd[i];
        const float rs = 1.0f / std::sqrt((float)(ss2 / (double)n) + eps);
        const vf vrs = vf_set1(rs);
        int64_t i = 0;
        for (; i + VF_N <= n; i += VF_N)
            vf_storeu(rd + i, vf_mul(vf_mul(vf_loadu(rd + i), vrs), vf_loadu(gain + i)));
        for (; i < n; ++i) rd[i] = rd[i] * rs * gain[i];
        narrow_bf16(rd, n, tmp);
        had_i8g_emit(rd, tmp, n, g, q, s, ob, r);
    }
    return RAD_OK;
}

/* ----------------------------------------------------------- gdp_gate_norm_had_quant_i8g */
AVX_KERNEL(gdp_gate_norm_had_quant_i8g) {
    if (!rad_args_have(a, 5)) return RAD_E_INVAL;
    const RadTensor *z = &a->t[0], *o = &a->t[1], *w = &a->t[2], *q = &a->t[3], *s = &a->t[4];
    const RadTensor* ob = rad_arg_in(a, 5);
    if (q->dtype != RAD_I8) return RAD_E_DTYPE;
    const int64_t n = p_int(a, "n", 0), hd = p_int(a, "head_dim", 64), g = p_int(a, "group", 128);
    const float eps = p_f32(a, "eps", 1e-5f);
    if (n <= 0 || hd <= 0 || n % hd != 0 || (g != 128 && g != 256) || n % g != 0)
        return RAD_E_SHAPE;
    const int64_t ngrp = n / g;
    const int64_t rows = rows_of(q, n);
    if (rows <= 0 || numel(z) < rows * n || numel(o) < rows * n || numel(w) < n ||
        numel(s) < rows * ngrp)
        return RAD_E_SHAPE;
    if (ob && numel(ob) < rows * n) return RAD_E_SHAPE;

    float* gain = widen_gain(w, n, 0.0f);

    AVX_PARALLEL_FOR_IF(rows * n >= AVX_PAR_MIN)
    for (int64_t r = 0; r < rows; ++r) {
        float* zbuf = scratch_f32((size_t)n);
        float* obuf = scratch_f32_b((size_t)n);
        float* vbuf = scratch_f32_c((size_t)n);
        const float* zv = in_row(z, rowoff(z, r, n), n, zbuf);
        const float* ov = in_row(o, rowoff(o, r, n), n, obuf);
        int64_t i = 0;
        for (; i + VF_N <= n; i += VF_N)
            vf_storeu(vbuf + i, vf_mul(vf_silu(vf_loadu(zv + i)), vf_loadu(ov + i)));
        for (; i < n; ++i)
            vbuf[i] = (zv[i] * (1.0f / (1.0f + sc_exp(-zv[i])))) * ov[i];

        for (int64_t h0 = 0; h0 < n; h0 += hd) {
            const float ss2 = row_sumsq(vbuf + h0, hd);
            const float rs = 1.0f / std::sqrt(ss2 / (float)hd + eps);
            const vf vrs = vf_set1(rs);
            int64_t j = 0;
            for (; j + VF_N <= hd; j += VF_N) {
                const int64_t k = h0 + j;
                vf_storeu(vbuf + k, vf_mul(vf_mul(vf_loadu(vbuf + k), vrs), vf_loadu(gain + k)));
            }
            for (; j < hd; ++j) {
                const int64_t k = h0 + j;
                vbuf[k] = vbuf[k] * rs * gain[k];
            }
        }
        narrow_bf16(vbuf, n, zbuf);
        had_i8g_emit(vbuf, obuf, n, g, q, s, ob, r);
    }
    return RAD_OK;
}

/* ------------------------------------------------------------- had_quant_act_i8g */
/* Group-scaled int8 quantisation with a Hadamard rotation before the absmax, which shrinks the
 * maximum the grid is scaled by (for the i8a8h weight).
 *
 * Unlike had_quant_act_i8, 1/sqrt(g) is not applied here. <Hw, Ha> = g <w, a>, and the whole g is
 * divided out of the weight scale instead, where dividing a bf16 by a power of two is exact.
 *
 * Its rotation is at most `rot_cap` (128) wide: a wider group (IQ8R's 256) is whole 128-wide
 * rotations under one scale, as libref's. */
static int had_quant_q8(const RadArgs* a, float top, int64_t rot_cap = 0) {
    if (!rad_args_have(a, 3)) return RAD_E_INVAL;
    const RadTensor *x = &a->t[0], *q = &a->t[1], *s = &a->t[2];
    const int64_t n = p_int(a, "n", 0);
    const int64_t g = p_int(a, "group", 0);
    /* n % g != 0 is refused: a block straddling the row end would mix in padding, unlike any
     * rotated weight block. */
    if (n <= 0 || !pow2(g) || n % g != 0) return RAD_E_SHAPE;
    if (g > AVX_HAD_MAX) return RAD_E_UNSUPPORTED;
    const int64_t rows = numel(x) / n;
    const int64_t ngrp = n / g;
    if (rows <= 0 || numel(q) < rows * n) return RAD_E_SHAPE;
    if (numel(s) < rows * ngrp) return RAD_E_SHAPE;

    AVX_PARALLEL_FOR_IF(rows * n >= AVX_PAR_MIN)
    for (int64_t r = 0; r < rows; ++r) {
        float* buf = scratch_f32((size_t)n);
        float* out = scratch_f32_b((size_t)n);
        const float* v = in_row(x, rowoff(x, r, n), n, buf);
        if (v != buf) std::memcpy(buf, v, (size_t)n * sizeof(float));
        fwht_row(buf, n, rot_cap > 0 && g > rot_cap ? rot_cap : g);
        for (int64_t gi = 0; gi < ngrp; ++gi) {
            float sc;
            fp8_group(buf, out, gi * g, gi * g + g, &sc, top);
            stt(s, rowoff(s, r, ngrp) + gi * laststride(s), sc);
        }
        out_row(q, rowoff(q, r, n), n, out);
    }
    return RAD_OK;
}

AVX_KERNEL(had_quant_act_i8g) {
    return had_quant_q8(a, 127.0f, 128);
}

/* ---------------------------------------------------------------- the Gram accumulator
 *
 * h[k1][k2] += sum over rows of x[m][k1] * x[m][k2], where x is the dequantised E4M3 input, or a
 * bf16 input as is when no scale is passed: the second moment GPTQ's error feedback needs, over the
 * operand the expert GEMM contracts.
 *
 * `h` accumulates across launches: the caller zeroes it once and runs a calibration corpus through.
 *
 * Accumulation is f64 here (f32 on the device), as in libref: the result is consumed offline by
 * the packer, and the kbench tolerance covers the gap. The f64 inner reduction stays scalar; only
 * the dequantisation is vectorised, once per row into a scratch plane rather than in the k2
 * loop. */
AVX_KERNEL(gram_accum) {
    /* `a_scale` is optional; without it `a` is read as is (the bf16 form). */
    if (!a || !a->t || a->n_t < 3) return RAD_E_INVAL;
    const RadTensor *x = rad_arg_in(a, 0), *s = rad_arg_in(a, 1), *h = rad_arg_in(a, 2);
    if (!x || !h) return RAD_E_INVAL;
    const int64_t n = p_int(a, "n", 0);
    const int64_t g = s ? p_int(a, "group", 0) : n;
    if (n <= 0 || g <= 0) return RAD_E_SHAPE;
    const int64_t rows = numel(x) / n;
    const int64_t ngrp = (n + g - 1) / g;
    if (rows <= 0 || (s && numel(s) < rows * ngrp)) return RAD_E_SHAPE;
    if (h->rank != 2 || h->shape[0] != n || h->shape[1] != n) return RAD_E_SHAPE;

    float* xs = (float*)scratch_raw((size_t)rows * (size_t)n * sizeof(float) + 64);
    AVX_PARALLEL_FOR_IF(rows * n >= AVX_PAR_MIN)
    for (int64_t r = 0; r < rows; ++r) {
        float* buf = scratch_f32((size_t)n);
        const float* v = in_row(x, rowoff(x, r, n), n, buf);
        float* dst = xs + r * n;
        const int64_t sb = s ? rowoff(s, r, ngrp) : 0, sst = s ? laststride(s) : 0;
        for (int64_t gi = 0; gi < ngrp; ++gi) {
            const int64_t k0 = gi * g, k1 = (k0 + g < n) ? k0 + g : n;
            scale_copy(v, dst, k0, k1, s ? ldt(s, sb + gi * sst) : 1.0f);
        }
    }

    /* The upper triangle, each sum added to both (k1, k2) and (k2, k1): the products commute, so
     * the two sums are the same bits. Rows of the triangle shrink, hence the dynamic schedule.
     * `upper` 1 leaves (k2, k1) as it was. */
    const bool upper = p_int(a, "upper", 0) != 0;
    const int64_t hst = laststride(h);
#ifdef _OPENMP
    AVX_PRAGMA(omp parallel for schedule(dynamic, 8) if(n * n >= 1024 || avx_par_forced())
               num_threads(avx_team_size()))
#endif
    for (int64_t k1 = 0; k1 < n; ++k1) {
        for (int64_t k2 = k1; k2 < n; ++k2) {
            double acc = 0.0;
            for (int64_t r = 0; r < rows; ++r)
                acc += (double)xs[r * n + k1] * (double)xs[r * n + k2];
            const int64_t o12 = rowoff(h, k1, n) + k2 * hst, o21 = rowoff(h, k2, n) + k1 * hst;
            stt(h, o12, (float)((double)ldt(h, o12) + acc));
            if (k2 != k1 && !upper) stt(h, o21, (float)((double)ldt(h, o21) + acc));
        }
    }
    return RAD_OK;
}
