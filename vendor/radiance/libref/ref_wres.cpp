/* ref_wres.cpp -- NemoChonk's wide residual: the read port and the write port with retention.
 *
 * ============================== What it is ==============================
 *
 * The residual stream is `streams` (3) copies of the hidden state, one streams*n wide row, stream
 * k at columns [k*n, (k+1)*n) -- the packing hc_enter writes and hc_read reads (ref_hc.cpp). Unlike
 * Qwen4-Exp's gated residual or GLM's mHC, every coefficient is a learned constant of the layer,
 * not a function of the row (nemochonk-ref spec/skeleton.md §3):
 *
 *   wres_read   a_k  = round(sigmoid(r_k))                 r: the port's read_logit [streams]
 *               y    = sum_k a_k * S_k                     f32 accumulate, one rounding
 *   wres_write  beta_k  = round(2 * sigmoid(w_k))          w: write_logit [streams]
 *               gamma_k = round(1 - m * sigmoid(-rho_k))   rho: retention_logit, m = max_forget
 *               U       = u, or round(u + u2) with u2      the shortcut MoE's routed + shared
 *               S_k     = round(round(S_k * gamma_k) + U * beta_k)
 *
 * The read factors are independent sigmoids, not a softmax: they are not normalised (spec
 * skeleton.md §3.3). The same U goes into every stream; only beta and gamma differ (§3.4).
 *
 * Rounding follows the reference's torch path (vLLM's mistral_large5 wide_residual.py, which is
 * also what vLLM itself runs on ROCm, skeleton.md §6.1): a, beta and gamma are computed in f32 and
 * rounded to the stream dtype before use; the read is a matmul of those factors over the streams
 * (f32 accumulate, one rounding); the write rounds S_k * gamma_k to the stream dtype and then adds
 * U * beta_k with one more rounding (torch.addcmul's internal rounding is not pinned down by the
 * fork, skeleton.md U6; one f32 product-and-add is the reading taken here); the MoE's two branch
 * outputs are summed in the stream dtype first (wide_residual.py:524-525). The fused CUDA kernel
 * differs from this by one rounding at each of those points.
 *
 * The norm that follows every read is not part of the op: blocks issue `rmsnorm` (or a norm with a
 * quantiser) over `y`, so `y` is rounded once before the norm reads it, as the reference does.
 */
#include "ref_common.h"
#include "ref_ops.h"

using namespace ref;

namespace {

/* The port's coefficients, each rounded through the stream dtype. At most 8 streams. */
constexpr int64_t kMaxStreams = 8;

}  // namespace

/* ------------------------------------------------------------------ wres_read */
int ref_wres_read(const RadArgs* a, RadStream) {
    if (!have(a, 3)) return RAD_E_INVAL;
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
    for (int64_t k = 0; k < ns; ++k) f[k] = round_dt(s->dtype, act_sigmoid(ldt(r, k * rs)));

    REF_PAR_FOR(rows * n)
    for (int64_t m = 0; m < rows; ++m) {
        const int64_t sb = rowoff(s, m, hn), yb = rowoff(y, m, n);
        const int64_t ss = laststride(s), ys = laststride(y);
        for (int64_t i = 0; i < n; ++i) {
            float acc = 0.0f;
            for (int64_t k = 0; k < ns; ++k) {
                const float p = f[k] * ldt(s, sb + (k * n + i) * ss);
                acc = acc + p;
            }
            stt(y, yb + i * ys, acc);
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ wres_write */
int ref_wres_write(const RadArgs* a, RadStream) {
    /* `u2` (operand 1) is optional; the other four are required. */
    if (a->n_t < 5 || !t_in(a, 0) || !t_in(a, 2) || !t_in(a, 3) || !t_in(a, 4))
        return RAD_E_INVAL;
    const RadTensor* u   = &a->t[0];
    const RadTensor* u2  = t_in(a, 1);
    const RadTensor* wl  = &a->t[2];
    const RadTensor* rl  = &a->t[3];
    const RadTensor* s   = &a->t[4];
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
        beta[k] = round_dt(s->dtype, 2.0f * act_sigmoid(ldt(wl, k * ws)));
        const float f = mf * act_sigmoid(-ldt(rl, k * qs));
        gamma[k] = round_dt(s->dtype, 1.0f - f);
    }

    REF_PAR_FOR(rows * hn)
    for (int64_t m = 0; m < rows; ++m) {
        const int64_t ub = rowoff(u, m, n), us = laststride(u);
        const int64_t vb = u2 ? rowoff(u2, m, n) : 0, vs = u2 ? laststride(u2) : 1;
        const int64_t sb = rowoff(s, m, hn), ss = laststride(s);
        for (int64_t i = 0; i < n; ++i) {
            float uv = ldt(u, ub + i * us);
            if (u2) uv = round_dt(u->dtype, uv + ldt(u2, vb + i * vs));
            for (int64_t k = 0; k < ns; ++k) {
                const int64_t o = sb + (k * n + i) * ss;
                const float kept = round_dt(s->dtype, ldt(s, o) * gamma[k]);
                const float add = uv * beta[k];
                stt(s, o, kept + add);
            }
        }
    }
    return RAD_OK;
}
