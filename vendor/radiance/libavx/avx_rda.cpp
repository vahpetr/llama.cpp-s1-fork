/* Raon Delta Attention (RDA): the AVX forms of libref/ref_rda.cpp's ops.
 * rda_v_scale's per-head scale is computed by the same double transcendentals libref rounds
 * once to float (avx_common.h: sc_exp, sc_log1p), in the same order and with no contractable
 * pattern, so the two plugins agree to the bit in f32; what the vector lanes take is the
 * elementwise product over the head_v run. */
#include "avx_common.h"
#include "avx_vec.h"

using namespace avx;

namespace {
/* The log-sigmoid in the two-sided stable form (libref/ref_rda.cpp). */
static inline float logsig(float x) {
    return x >= 0.0f ? -sc_log1p(sc_exp(-x)) : x - sc_log1p(sc_exp(x));
}
}

/* rda_v_scale: o = v * exp(logsigmoid(beta + delta) - logsigmoid(beta)). One scalar scale per
 * (row, head); see libref/ref_rda.cpp for the contract. */
AVX_KERNEL(rda_v_scale) {
    if (!rad_args_have(a, 4)) return RAD_E_INVAL;
    const RadTensor *v = &a->t[0], *beta = &a->t[1], *delta = &a->t[2], *o = &a->t[3];
    const int64_t H = p_int(a, "heads", 0), D = p_int(a, "head_v", 0);
    if (H <= 0 || D <= 0) return RAD_E_SHAPE;
    const int64_t W = H * D;
    const int64_t rows = numel(v) / W;
    if (rows <= 0 || numel(o) < rows * W || numel(beta) < rows * H || numel(delta) < rows * H)
        return RAD_E_SHAPE;

    AVX_PARALLEL_FOR_IF(rows * W >= AVX_PAR_MIN)
    for (int64_t r = 0; r < rows; ++r) {
        const int64_t vb = rowoff(v, r, W), bb = rowoff(beta, r, H),
                      db = rowoff(delta, r, H), ob = rowoff(o, r, W);
        const int64_t bs = laststride(beta), ds = laststride(delta);
        float* obuf = scratch_f32((size_t)W);
        float* vbuf = scratch_f32_b((size_t)W);
        const float* xv = in_row(v, vb, W, vbuf);
        for (int64_t h = 0; h < H; ++h) {
            const float b = ldt(beta, bb + h * bs);
            const float d = ldt(delta, db + h * ds);
            const float scale = sc_exp(logsig(b + d) - logsig(b));
            const vf sv = vf_set1(scale);
            const float* src = xv + h * D;
            float* dst = obuf + h * D;
            int64_t i = 0;
            for (; i + VF_N <= D; i += VF_N) vf_storeu(dst + i, vf_mul(vf_loadu(src + i), sv));
            for (; i < D; ++i) dst[i] = src[i] * scale;
        }
        out_row(o, ob, W, obuf);
    }
    return RAD_OK;
}
