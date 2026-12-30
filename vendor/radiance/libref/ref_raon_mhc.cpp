/* ref_raon_mhc.cpp -- Raon-1's multi-stream residual (Raon_mHC): selector, chart, and the two
 * stream rewrites.
 *
 * ============================== What it is ==============================
 *
 * The residual stream is `streams` (4) copies of the hidden state, one hn = streams*n wide row
 * (the same packing hc_read uses, ref_hc.cpp). Each block site (attention, MLP) routes through one
 * Raon_mHC:
 *
 *   raon_mhc_route  inv     = rsqrt(mean(flat^2) + eps)      one rsqrt over the whole wide row
 *                 z        = (flat @ [phi_pre|phi_post|phi_z]^T).f32 * inv
 *                                                            the selector GEMM runs in model
 *                                                            dtype and rounds; the RMS scale is
 *                                                            applied AFTER it (training parity)
 *                 h_pre    = sigmoid(a_pre * z[:s] + b_pre)
 *                 h_post   = post_factor * sigmoid(a_post * z[s:2s] + b_post)
 *                 t_z      = a_z * z[2s:] + b_z              (s-1)^2 values, row-major matrix
 *                 E        = Q t_z Q^T                       Q the Helmert basis: orthonormal,
 *                                                            columns sum to zero (static f32)
 *                 rho      = max(0, max(-E/B))               B = (I + 11^T/s)/2, static
 *                 Phi      = B + E/(1+rho)                   the chart point of t_z
 *                 h_res    = (1-sigmoid(eta)) I + sigmoid(eta) Phi
 *   raon_mhc_agg    x       = sum_c h_pre[c] * stream[c]     the block's n-wide input, one rounding
 *   raon_mhc_mix    stream' = h_res @ stream + h_post (*) x  branch written back into every
 *                                                            stream, one rounding to model dtype
 *
 * All coefficients are f32; the chart's constants are exact halves, built per call from `streams`
 * (4 -> tiny). The rounding discipline mirrors the reference: the selector product is rounded to
 * the model dtype before the scale, `x` and `stream'` round once each at their stores, and every
 * coefficient path reads stored values as f32.
 */
#include "ref_common.h"
#include "ref_ops.h"

#include <cmath>
#include <vector>

using namespace ref;

namespace {

/* The Helmert basis Q (s x s-1): column k has k ones, then -k, over sqrt(k(k+1)). f32 exact for
 * the tiny s the model uses. */
struct MhcChart {
    int s;
    std::vector<float> q;    /* s * (s-1), row-major */
    std::vector<float> b;    /* s * s: (I + 11^T/s)/2 */
    explicit MhcChart(int s) : s(s), q((size_t)s * (s - 1), 0.0f), b((size_t)s * s) {
        for (int k = 1; k < s; ++k) {
            for (int i = 0; i < k; ++i) q[(size_t)i * (s - 1) + (k - 1)] = 1.0f;
            q[(size_t)k * (s - 1) + (k - 1)] = -(float)k;
            const float sc = 1.0f / std::sqrt((float)k * (float)(k + 1));
            for (int i = 0; i < s; ++i) q[(size_t)i * (s - 1) + (k - 1)] *= sc;
        }
        const float inv = 1.0f / (float)s;
        for (int i = 0; i < s; ++i)
            for (int j = 0; j < s; ++j)
                b[(size_t)i * s + j] = 0.5f * ((i == j) ? 1.0f + inv : inv);
    }
};

}  // namespace

/* ------------------------------------------------------------------ raon_mhc_route */
int ref_raon_mhc_route(const RadArgs* a, RadStream) {
    if (!have(a, 7)) return RAD_E_INVAL;
    const RadTensor* stream = &a->t[0];
    const RadTensor* fn     = &a->t[1];   /* (sel, streams*n) model dtype: phi_pre|phi_post|phi_z */
    const RadTensor* scale  = &a->t[2];   /* f32 (4): a_pre, a_post, a_z, eta                     */
    const RadTensor* base   = &a->t[3];   /* f32 (sel): b_pre|b_post|b_z                          */
    const RadTensor* h_pre  = &a->t[4];
    const RadTensor* h_post = &a->t[5];
    const RadTensor* h_res  = &a->t[6];

    const int64_t n = p_int(a, "n", 0);
    const int64_t s = p_int(a, "streams", 0);
    const float eps = p_f32(a, "eps", 1e-5f);
    const float pf  = p_f32(a, "post_factor", 2.0f);
    if (n <= 0 || s < 2) return RAD_E_SHAPE;
    const int64_t hn = s * n, nm = s - 1, m = nm * nm, sel = 2 * s + m;
    const int64_t rows = rows_of(stream, hn);
    if (rows <= 0 || numel(fn) < sel * hn || numel(scale) < 4 || numel(base) < sel ||
        numel(h_pre) < rows * s || numel(h_post) < rows * s || numel(h_res) < rows * s * s)
        return RAD_E_SHAPE;

    const float gam = act_sigmoid(ldt(scale, offlin(scale, 3)));
    const float alp = ldt(scale, offlin(scale, 0));
    const float app = ldt(scale, offlin(scale, 1));
    const float az  = ldt(scale, offlin(scale, 2));
    const MhcChart ch((int)s);

    int64_t route_work = REF_PAR_MIN;
    mul3_ok(rows, sel, hn, &route_work);
    REF_PAR_REGION(route_work)
    {
        float* const ws = ws_get((size_t)(sel + s * s + s * nm));
        float* const z  = ws;
        float* const e  = z + sel;
        float* const mq = e + s * s;
        REF_FOR
        for (int64_t r = 0; r < rows; ++r) {
            const int64_t sb = rowoff(stream, r, hn), ss_ = laststride(stream);
            const int64_t hb = rowoff(h_pre, r, s), hps = laststride(h_pre);
            const int64_t pb = rowoff(h_post, r, s), pps = laststride(h_post);
            const int64_t ob = rowoff(h_res, r, s * s), os = laststride(h_res);

            /* ---- RMS scale of the wide row, applied after the selector GEMM. */
            double sq = 0.0;
            for (int64_t i = 0; i < hn; ++i) {
                const float v = ldt(stream, sb + i * ss_);
                sq += (double)v * (double)v;
            }
            const float inv = 1.0f / std::sqrt((float)(sq / (double)hn) + eps);

            /* ---- z: model-dtype GEMM against the fused selector matrix, scaled in f32. */
            for (int64_t k = 0; k < sel; ++k) {
                const int64_t wb = rowoff(fn, k, hn);
                const int64_t ws_ = laststride(fn);
                float acc = 0.0f;
                for (int64_t i = 0; i < hn; ++i)
                    acc += ldt(stream, sb + i * ss_) * ldt(fn, wb + i * ws_);
                z[k] = round_dt(stream->dtype, acc) * inv;
            }

            /* ---- the read/write gates. */
            for (int64_t c = 0; c < s; ++c) {
                stt(h_pre, hb + c * hps,
                    act_sigmoid(alp * z[c] + ldt(base, offlin(base, c))));
                stt(h_post, pb + c * pps,
                    pf * act_sigmoid(app * z[s + c] + ldt(base, offlin(base, s + c))));
            }

            /* ---- t_z -> chart: E = Q t_z Q^T, then the rho correction onto B. */
            for (int64_t i = 0; i < s; ++i)
                for (int64_t b = 0; b < nm; ++b) {
                    float acc = 0.0f;
                    for (int64_t k = 0; k < nm; ++k)
                        acc += ch.q[(size_t)i * nm + k] *
                               (az * z[2 * s + k * nm + b] +
                                ldt(base, offlin(base, 2 * s + k * nm + b)));
                    /* row-major t_z index k*nm+b; accumulate over the matrix' columns b. */
                    mq[i * nm + b] = acc;
                }
            for (int64_t i = 0; i < s; ++i)
                for (int64_t j = 0; j < s; ++j) {
                    float acc = 0.0f;
                    for (int64_t k = 0; k < nm; ++k)
                        acc += mq[i * nm + k] * ch.q[(size_t)j * nm + k];
                    e[i * s + j] = acc;
                }
            float rho = 0.0f;
            for (int64_t k = 0; k < s * s; ++k) {
                const float v = -e[k] / ch.b[(size_t)k];
                if (v > rho) rho = v;
            }
            const float esc = 1.0f / (1.0f + rho);
            for (int64_t i = 0; i < s; ++i)
                for (int64_t j = 0; j < s; ++j) {
                    const float phi = ch.b[(size_t)i * s + j] + esc * e[i * s + j];
                    stt(h_res, ob + ((size_t)i * s + j) * os,
                        (1.0f - gam) * (i == j ? 1.0f : 0.0f) + gam * phi);
                }
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ raon_mhc_agg */
/* The block's input: the h_pre-weighted sum of the streams, read as f32 and stored once in the
 * model dtype (aggregate()'s single rounding). */
int ref_raon_mhc_agg(const RadArgs* a, RadStream) {
    if (!have(a, 3)) return RAD_E_INVAL;
    const RadTensor* stream = &a->t[0];
    const RadTensor* h_pre  = &a->t[1];
    const RadTensor* y      = &a->t[2];
    const int64_t n = p_int(a, "n", 0), s = p_int(a, "streams", 0);
    if (n <= 0 || s < 2) return RAD_E_SHAPE;
    const int64_t hn = s * n;
    const int64_t rows = rows_of(y, n);
    if (rows <= 0 || numel(stream) < rows * hn || numel(h_pre) < rows * s) return RAD_E_SHAPE;

    REF_PAR_FOR(rows * n)
    for (int64_t r = 0; r < rows; ++r) {
        const int64_t sb = rowoff(stream, r, hn), hb = rowoff(h_pre, r, s), yb = rowoff(y, r, n);
        const int64_t ss_ = laststride(stream), hs = laststride(h_pre), ys = laststride(y);
        for (int64_t i = 0; i < n; ++i) {
            float acc = 0.0f;
            for (int64_t c = 0; c < s; ++c)
                acc += ldt(h_pre, hb + c * hs) * ldt(stream, sb + ((size_t)c * n + i) * ss_);
            stt(y, yb + i * ys, acc);
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ raon_mhc_mix */
/* stream' = h_res @ stream + h_post (x) branch: the chart mixing plus the branch write-back, one
 * rounding to the model dtype (mix()'s rule; reads the stored stream as f32). */
int ref_raon_mhc_mix(const RadArgs* a, RadStream) {
    if (!have(a, 5)) return RAD_E_INVAL;
    const RadTensor* stream = &a->t[0];
    const RadTensor* branch = &a->t[1];
    const RadTensor* h_post = &a->t[2];
    const RadTensor* h_res  = &a->t[3];
    const RadTensor* out    = &a->t[4];
    const int64_t n = p_int(a, "n", 0), s = p_int(a, "streams", 0);
    if (n <= 0 || s < 2) return RAD_E_SHAPE;
    const int64_t hn = s * n;
    const int64_t rows = rows_of(out, hn);
    if (rows <= 0 || numel(stream) < rows * hn || numel(branch) < rows * n ||
        numel(h_post) < rows * s || numel(h_res) < rows * s * s)
        return RAD_E_SHAPE;

    REF_PAR_REGION(rows * hn)
    {
        float* const orow = ws_get((size_t)hn);
        REF_FOR
        for (int64_t r = 0; r < rows; ++r) {
            const int64_t sb = rowoff(stream, r, hn), yb = rowoff(branch, r, n);
            const int64_t pb = rowoff(h_post, r, s), rb = rowoff(h_res, r, s * s);
            const int64_t ob = rowoff(out, r, hn);
            const int64_t ss_ = laststride(stream), ys = laststride(branch), ps = laststride(h_post);
            const int64_t rs = laststride(h_res), os = laststride(out);
            for (int64_t i = 0; i < s; ++i) {
                const float gain = ldt(h_post, pb + i * ps);
                for (int64_t k = 0; k < n; ++k) {
                    float acc = gain * ldt(branch, yb + k * ys);
                    for (int64_t j = 0; j < s; ++j)
                        acc += ldt(h_res, rb + ((size_t)i * s + j) * rs) *
                               ldt(stream, sb + ((size_t)j * n + k) * ss_);
                    orow[(size_t)i * n + k] = acc;
                }
            }
            for (int64_t idx = 0; idx < hn; ++idx) stt(out, ob + idx * os, orow[idx]);
        }
    }
    return RAD_OK;
}
