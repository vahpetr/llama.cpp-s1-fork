/* avx_wres.cpp -- NemoChonk's wide residual: the read port and the write port with retention.
 *
 * The math and its rounding points are libref's (ref_wres.cpp): the port coefficients are learned
 * per-layer constants, computed once per launch in f32 and rounded to the stream dtype; the read is
 * an f32 sum over the streams with one rounding; the write rounds s_k * gamma_k to the stream dtype,
 * then adds U * beta_k with one more rounding, U the branch output (or the MoE's routed + shared,
 * summed in the branch dtype first).
 *
 * Rows convert once to f32 (in_row) and back once (out_row); the inner loops are plain f32 arrays
 * the compiler vectorises at each level. Both ops are memory-bound: a read moves streams*n in and n
 * out, a write n (or 2n) in and streams*n in and out.
 */
#include "avx_vec.h"
#include "avx_common.h"

using namespace avx;

namespace {
constexpr int64_t kMaxStreams = 8;
inline float sig(float x) { return 1.0f / (1.0f + sc_exp(-x)); }
}  // namespace

/* wres_read: y = sum_k round(sigmoid(r_k)) * s_k, one rounding at the store. */
AVX_KERNEL(wres_read) {
    if (!rad_args_have(a, 3)) return RAD_E_INVAL;
    const RadTensor* s = &a->t[0];
    const RadTensor* r = &a->t[1];
    const RadTensor* y = &a->t[2];
    const int64_t n = p_int(a, "n", 0), ns = p_int(a, "streams", 0);
    if (n <= 0 || ns < 1 || ns > kMaxStreams) return RAD_E_SHAPE;
    const int64_t hn = ns * n;
    const int64_t rows = rows_of(y, n);
    if (rows <= 0 || numel(s) < rows * hn || numel(r) < ns) return RAD_E_SHAPE;

    float f[kMaxStreams];
    const int64_t rs = laststride(r);
    for (int64_t k = 0; k < ns; ++k) f[k] = narrow1(s->dtype, sig(ldt(r, k * rs)));

    AVX_PARALLEL_FOR_IF(rows * hn >= AVX_PAR_MIN)
    for (int64_t m = 0; m < rows; ++m) {
        float* sbuf = scratch_f32((size_t)hn);
        const float* row = in_row(s, rowoff(s, m, hn), hn, sbuf);
        float* yrow = scratch_f32_b((size_t)n);
        for (int64_t i = 0; i < n; ++i) yrow[i] = 0.0f;
        for (int64_t k = 0; k < ns; ++k) {
            const float fk = f[k];
            const float* sk = row + k * n;
            for (int64_t i = 0; i < n; ++i) {
                const float p = fk * sk[i];
                yrow[i] = yrow[i] + p;
            }
        }
        out_row(y, rowoff(y, m, n), n, yrow);
    }
    return RAD_OK;
}

/* wres_write: s_k = round(round(s_k * gamma_k) + U * beta_k), in place. */
AVX_KERNEL(wres_write) {
    if (a->n_t < 5 || !rad_arg_in(a, 0) || !rad_arg_in(a, 2) || !rad_arg_in(a, 3) ||
        !rad_arg_in(a, 4))
        return RAD_E_INVAL;
    const RadTensor* u  = &a->t[0];
    const RadTensor* u2 = rad_arg_in(a, 1);
    const RadTensor* wl = &a->t[2];
    const RadTensor* rl = &a->t[3];
    const RadTensor* s  = &a->t[4];
    const int64_t n = p_int(a, "n", 0), ns = p_int(a, "streams", 0);
    const float mf = p_f32(a, "max_forget", -1.0f);
    if (n <= 0 || ns < 1 || ns > kMaxStreams) return RAD_E_SHAPE;
    if (!(mf >= 0.0f && mf <= 1.0f)) return RAD_E_INVAL;
    const int64_t hn = ns * n;
    const int64_t rows = rows_of(s, hn);
    if (rows <= 0 || numel(u) < rows * n || numel(wl) < ns || numel(rl) < ns) return RAD_E_SHAPE;
    if (u2 && numel(u2) < rows * n) return RAD_E_SHAPE;

    float beta[kMaxStreams], gamma[kMaxStreams];
    const int64_t ws = laststride(wl), qs = laststride(rl);
    for (int64_t k = 0; k < ns; ++k) {
        beta[k] = narrow1(s->dtype, 2.0f * sig(ldt(wl, k * ws)));
        const float f = mf * sig(-ldt(rl, k * qs));
        gamma[k] = narrow1(s->dtype, 1.0f - f);
    }
    const uint32_t sdt = s->dtype, udt = u->dtype;

    AVX_PARALLEL_FOR_IF(rows * hn >= AVX_PAR_MIN)
    for (int64_t m = 0; m < rows; ++m) {
        float* ubuf = scratch_f32_b((size_t)n);
        const float* ur = in_row(u, rowoff(u, m, n), n, ubuf);
        float* uv = scratch_f32_c((size_t)n);
        if (u2) {
            float* vbuf = scratch_f32((size_t)n);
            const float* vr = in_row(u2, rowoff(u2, m, n), n, vbuf);
            for (int64_t i = 0; i < n; ++i) uv[i] = narrow1(udt, ur[i] + vr[i]);
        } else {
            for (int64_t i = 0; i < n; ++i) uv[i] = ur[i];
        }
        /* scratch_f32 is free again once U is formed. */
        float* srow = scratch_f32((size_t)hn);
        const float* sr = in_row(s, rowoff(s, m, hn), hn, srow);
        if (sr != srow)
            for (int64_t i = 0; i < hn; ++i) srow[i] = sr[i];
        for (int64_t k = 0; k < ns; ++k) {
            const float b = beta[k], g = gamma[k];
            float* sk = srow + k * n;
            for (int64_t i = 0; i < n; ++i) {
                const float kept = narrow1(sdt, sk[i] * g);
                const float add = uv[i] * b;
                sk[i] = kept + add;
            }
        }
        out_row(s, rowoff(s, m, hn), hn, srow);
    }
    return RAD_OK;
}
