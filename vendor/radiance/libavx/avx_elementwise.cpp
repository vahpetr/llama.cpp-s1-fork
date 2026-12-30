/* avx_elementwise.cpp -- add, mul, activations, gated products, row gather/scatter, cast, softmax
 * and per-row scaling.
 *
 * These ops are memory-bound: a constant number of touches and a few flops per element.
 *
 *   The dtype switch is per row. `in_row`/`out_row` (avx_support.cpp) convert a whole row once
 *   (returning the operand's own pointer for f32), instead of libref's per-element ld_dt(), whose
 *   branch blocks vectorisation.
 *
 *   Fused forms round where libref rounds. E.g. `softmax` writes the unnormalised exponentials to
 *   `y`, reads them back through the output dtype and multiplies by 1/sum, so a bf16 result has
 *   two roundings; `rmsnorm_add` does the same with `residual_out`. Staying in f32 would be half an
 *   ulp more accurate and disagree with the oracle and the device kernels. The round trip uses a
 *   hot scratch buffer instead of the output operand.
 *
 * Broadcasting: `mul` broadcasts one row down the rows (a bias's shape); `scale_rows` broadcasts
 * one column across them (a per-token gate). They are separate ops because the two readings are
 * ambiguous when rows == n, and a wrong guess gives plausible numbers.
 */
#include "avx_vec.h"
#include "avx_common.h"

#include <algorithm>
#include <cmath>

using namespace avx;

/* Round a row through an operand's storage dtype and back, as an unfused store-and-reload would.
 * A no-op for f32. */
static inline void roundtrip(uint32_t dt, float* v, int64_t n, void* tmp) {
    if (dt == RAD_F32) return;
    row_from_f32(dt, v, tmp, n);
    row_to_f32(dt, tmp, v, n);
}

/* ------------------------------------------------------------------ add / mul */
/* y = a op b over the output's extent. A one-row `b` is broadcast down the rows; nothing else
 * broadcasts, so a shape bug fails instead of producing plausible numbers. `add`'s `div` divides
 * the sum rounded through y's dtype, as libref rounds it. */
template <bool MUL>
static int elementwise2(const RadArgs* a) {
    if (!rad_args_have(a, 3)) return RAD_E_INVAL;
    const RadTensor *A = &a->t[0], *B = &a->t[1], *Y = &a->t[2];
    const int64_t n = p_int(a, "n", numel(Y));
    const float div = MUL ? 1.0f : p_f32(a, "div", 1.0f);
    if (!(div != 0.0f) || !std::isfinite(div)) return RAD_E_INVAL;
    if (n <= 0) return RAD_E_SHAPE;
    const int64_t rows = rows_of(Y, n);
    if (rows <= 0 || numel(A) < rows * n) return RAD_E_SHAPE;
    const bool bcast = numel(B) == n && rows > 1;
    if (!bcast && numel(B) < rows * n) return RAD_E_SHAPE;

    const size_t rt_n = (size_t)n * (rad_dtype_bits(Y->dtype) > 32 ? 2u : 1u);
    AVX_PARALLEL_FOR_IF(rows * n >= AVX_PAR_MIN)
    for (int64_t r = 0; r < rows; ++r) {
        float* sa = scratch_f32(div != 1.0f ? rt_n : (size_t)n);
        float* sb = scratch_f32_b((size_t)n);
        float* sy = scratch_f32_c((size_t)n);
        const float* x = in_row(A, rowoff(A, r, n), n, sa);
        const float* y = in_row(B, bcast ? 0 : rowoff(B, r, n), n, sb);
        int64_t i = 0;
        for (; i + VF_N <= n; i += VF_N) {
            vf u = vf_loadu(x + i), v = vf_loadu(y + i);
            vf_storeu(sy + i, MUL ? vf_mul(u, v) : vf_add(u, v));
        }
        for (; i < n; ++i) sy[i] = MUL ? x[i] * y[i] : x[i] + y[i];
        if (div != 1.0f) {
            /* sa is free once x is read: the sum's narrowing goes through it. */
            roundtrip(Y->dtype, sy, n, sa);
            const vf vd = vf_set1(div);
            for (i = 0; i + VF_N <= n; i += VF_N) vf_storeu(sy + i, vf_div(vf_loadu(sy + i), vd));
            for (; i < n; ++i) sy[i] /= div;
        }
        out_row(Y, rowoff(Y, r, n), n, sy);
    }
    return RAD_OK;
}

AVX_KERNEL(add) { return elementwise2<false>(a); }
AVX_KERNEL(mul) { return elementwise2<true>(a); }

/* y = x * w, `w` a weight of one element or one row (libref's mul_weight). */
AVX_KERNEL(mul_weight) {
    if (!rad_args_have(a, 3)) return RAD_E_INVAL;
    const RadTensor *X = &a->t[0], *W = &a->t[1], *Y = &a->t[2];
    const int64_t n = p_int(a, "n", numel(Y));
    if (n <= 0) return RAD_E_SHAPE;
    const int64_t rows = rows_of(Y, n);
    if (rows <= 0 || numel(X) < rows * n) return RAD_E_SHAPE;
    const bool scalar = numel(W) == 1;
    if (!scalar && numel(W) != n) return RAD_E_SHAPE;
    /* Widened once; the same row applies to every row of x. */
    float* wrow = (float*)scratch_raw((size_t)n * sizeof(float) + 64);
    if (scalar) { const float v = ldt(W, 0); for (int64_t i = 0; i < n; ++i) wrow[i] = v; }
    else for (int64_t i = 0; i < n; ++i) wrow[i] = ldt(W, i * laststride(W));

    AVX_PARALLEL_FOR_IF(rows * n >= AVX_PAR_MIN)
    for (int64_t r = 0; r < rows; ++r) {
        float* sa = scratch_f32((size_t)n);
        float* sy = scratch_f32_c((size_t)n);
        const float* x = in_row(X, rowoff(X, r, n), n, sa);
        int64_t i = 0;
        for (; i + VF_N <= n; i += VF_N)
            vf_storeu(sy + i, vf_mul(vf_loadu(x + i), vf_loadu(wrow + i)));
        for (; i < n; ++i) sy[i] = x[i] * wrow[i];
        out_row(Y, rowoff(Y, r, n), n, sy);
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ situ_mul */
/* SiTU over a fused gate_up, the contract of libref's ref_situ_mul. The tanh is libm's, not a
 * vector approximation: near zero a polynomial or sigmoid-based tanh loses the relative precision
 * the gate's small values need once they are scaled by the cap. */
AVX_KERNEL(situ_mul) {
    if (a->n_t < 2 || !a->t[0].data || !a->t[1].data) return RAD_E_INVAL;
    const RadTensor *gu = &a->t[0], *y = &a->t[1];
    const int64_t n = p_int(a, "n", numel(y));
    const float gcap = p_f32(a, "gate_cap", 0.0f), ucap = p_f32(a, "up_cap", 0.0f);
    if (n <= 0) return RAD_E_SHAPE;
    if (!(gcap >= 0.0f) || !(ucap >= 0.0f) || !std::isfinite(gcap) || !std::isfinite(ucap))
        return RAD_E_INVAL;
    const int64_t rows = rows_of(y, n);
    if (rows <= 0 || numel(gu) < rows * 2 * n) return RAD_E_SHAPE;

    AVX_PARALLEL_FOR_IF(rows * n >= AVX_PAR_MIN)
    for (int64_t r = 0; r < rows; ++r) {
        const int64_t gb = rowoff(gu, r, 2 * n), yb = rowoff(y, r, n);
        const int64_t gs = laststride(gu), ys = laststride(y);
        for (int64_t i = 0; i < n; ++i) {
            const float g = ldt(gu, gb + i * gs), u = ldt(gu, gb + (n + i) * gs);
            const float sg = 1.0f / (1.0f + std::exp(-g));
            const float ga = gcap > 0 ? gcap * std::tanh(g / gcap) : g;
            const float ua = ucap > 0 ? ucap * std::tanh(u / ucap) : u;
            stt(y, yb + i * ys, ga * sg * ua);
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ relu2_clamped */
/* Mistral's tanh-clamped squared ReLU, the contract of libref's ref_relu2_clamped (`round` 1
 * rounds the clamp to y's dtype before squaring). Scalar libm tanh, as situ_mul: the op is not hot
 * on the host and a vector tanh would not reproduce libref's rounding of t. */
AVX_KERNEL(relu2_clamped) {
    if (a->n_t < 2 || !a->t[0].data || !a->t[1].data) return RAD_E_INVAL;
    const RadTensor *x = &a->t[0], *y = &a->t[1];
    const int64_t n = p_int(a, "n", numel(y));
    const float limit = p_f32(a, "limit", 0.0f);
    const bool rnd = p_int(a, "round", 0) != 0;
    if (n <= 0 || !std::isfinite(limit) || !(limit > 0.0f)) return RAD_E_SHAPE;
    const int64_t rows = rows_of(y, n);
    if (rows <= 0 || numel(x) < rows * n) return RAD_E_SHAPE;

    AVX_PARALLEL_FOR_IF(rows * n >= AVX_PAR_MIN)
    for (int64_t r = 0; r < rows; ++r) {
        const int64_t xb = rowoff(x, r, n), yb = rowoff(y, r, n);
        const int64_t xs = laststride(x), ys = laststride(y);
        for (int64_t i = 0; i < n; ++i) {
            float t = limit * std::tanh(ldt(x, xb + i * xs) / limit);
            if (rnd) t = narrow1(y->dtype, t);
            if (!(t >= 0.0f) && !std::isnan(t)) t = 0.0f;
            stt(y, yb + i * ys, t * t);
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ act_mul */
/* y = act(a) * b. As in libref, the activation is rounded to y's dtype before the product,
 * because the unfused pair stores it.
 *
 * silu and gelu_tanh are vectorised on vf_exp: in an encoder's gated FFN this op runs on every
 * token of every layer, and scalar libm made it about 9% of an EmbeddingGemma 2 step. gelu_tanh
 * keeps torch's structure,
 *
 *     0.5 g (1 + tanh z),   z = sqrt(2/pi) (g + 0.044715 g^3),   tanh z = (1 - e^(-2z)) / (1 + e^(-2z))
 *
 * rather than the algebraically equal g / (1 + e^(-2z)), which differs by an ulp or two and after
 * bf16 rounding measurably moves embeddings away from transformers'. vf_exp saturates, so the
 * large-|g| limits come out as g and 0. erf has no vector form here, so gelu stays scalar. */
static inline float round1(uint32_t dt, float v) {
    if (dt == RAD_F32) return v;
    uint64_t t = 0;
    row_from_f32(dt, &v, &t, 1);
    float r;
    row_to_f32(dt, &t, &r, 1);
    return r;
}

static inline float act_of(int act, float g, uint32_t dt) {
    if (act == 0) return g / (1.0f + sc_exp(-g));
    if (act == 1) return 0.5f * g * (1.0f + sc_erf(g * 0.70710678118654752f));
    if (act == 3) return 1.0f / (1.0f + sc_exp(-g));
    if (act == 5) return g > 0.0f ? g : 0.0f;
    if (act == 4)   // quick_gelu: sigmoid of the 1.702*g the unfused mul would have stored
        return 1.0f / (1.0f + sc_exp(-round1(dt, g * round1(RAD_BF16, 1.702f))));
    const float k0 = 0.7978845608028654f, k1 = 0.044715f;
    return 0.5f * g * (1.0f + sc_tanh(k0 * (g + k1 * g * g * g)));
}

/* sy[0..n) = act(g[0..n)) for silu (0) and gelu_tanh (2); level 0 and tails use the scalar form. */
static inline void act_row(int act, const float* g, float* sy, int64_t n, uint32_t dt) {
    int64_t i = 0;
#if AVX_LEVEL > 0
    const vf one = vf_set1(1.0f);
    if (act == 0) {
        for (; i + VF_N <= n; i += VF_N) {
            const vf x = vf_loadu(g + i);
            vf_storeu(sy + i, vf_div(x, vf_add(one, vf_exp(vf_sub(vf_zero(), x)))));
        }
    } else if (act == 2) {
        const vf m2k0 = vf_set1(-2.0f * 0.7978845608028654f), k1 = vf_set1(0.044715f);
        const vf half = vf_set1(0.5f);
        for (; i + VF_N <= n; i += VF_N) {
            const vf x = vf_loadu(g + i);
            const vf inner = vf_fma(vf_mul(k1, x), vf_mul(x, x), x);     /* g + k1 g^3 */
            const vf e = vf_exp(vf_mul(m2k0, inner));                     /* e^(-2z) */
            const vf t = vf_div(vf_sub(one, e), vf_add(one, e));           /* tanh z */
            vf_storeu(sy + i, vf_mul(vf_mul(half, x), vf_add(one, t)));
        }
    }
#endif
    for (; i < n; ++i) sy[i] = act_of(act, g[i], dt);
}

AVX_KERNEL(act_mul) {
    if (!rad_args_have(a, 3)) return RAD_E_INVAL;
    const RadTensor *A = &a->t[0], *B = &a->t[1], *Y = &a->t[2];
    const int64_t n = p_int(a, "n", numel(Y));
    if (n <= 0) return RAD_E_SHAPE;
    const int64_t rows = rows_of(Y, n);
    if (rows <= 0 || numel(A) < rows * n || numel(B) < rows * n) return RAD_E_SHAPE;
    static const char* kActs[] = { "silu", "gelu", "gelu_tanh", "sigmoid", "quick_gelu", "relu" };
    const int act = p_enum(a, "act", kActs, 6, -1);
    if (act < 0) return RAD_E_INVAL;

    const size_t rt_n = (size_t)n * (rad_dtype_bits(Y->dtype) > 32 ? 2u : 1u);
    AVX_PARALLEL_FOR_IF(rows * n >= AVX_PAR_MIN)
    for (int64_t r = 0; r < rows; ++r) {
        float* sa = scratch_f32(rt_n);
        float* sb = scratch_f32_b((size_t)n);
        float* sy = scratch_f32_c((size_t)n);
        const float* g = in_row(A, rowoff(A, r, n), n, sa);
        const float* u = in_row(B, rowoff(B, r, n), n, sb);
        act_row(act, g, sy, n, Y->dtype);
        /* sa is free once the activation is taken (g is sa or the tensor); sb may hold u, which
         * is still needed. */
        roundtrip(Y->dtype, sy, n, sa);
        for (int64_t i = 0; i < n; ++i) sy[i] *= u[i];
        out_row(Y, rowoff(Y, r, n), n, sy);
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ relu / clamp */
/* y = max(x, 0), and y = min(max(x, lo), hi) with lo and hi one-element weights (a clipped
 * linear's range). Row-wise at each operand's own pitch, as in libref. */
template <typename RowFn>
static int row_unary(const RadTensor* X, const RadTensor* Y, int64_t n, RowFn&& fn) {
    if (n <= 0) return RAD_E_SHAPE;
    const int64_t rows = rows_of(Y, n);
    if (rows <= 0 || numel(X) < rows * n) return RAD_E_SHAPE;
    AVX_PARALLEL_FOR_IF(rows * n >= AVX_PAR_MIN)
    for (int64_t r = 0; r < rows; ++r) {
        float* sx = scratch_f32((size_t)n);
        float* sy = scratch_f32_b((size_t)n);
        const float* v = in_row(X, rowoff(X, r, n), n, sx);
        fn(v, sy, n);
        out_row(Y, rowoff(Y, r, n), n, sy);
    }
    return RAD_OK;
}

AVX_KERNEL(relu) {
    if (!rad_args_have(a, 2)) return RAD_E_INVAL;
    const RadTensor *X = &a->t[0], *Y = &a->t[1];
    return row_unary(X, Y, p_int(a, "n", numel(Y)), [](const float* v, float* sy, int64_t n) {
        int64_t i = 0;
        for (; i + VF_N <= n; i += VF_N) vf_storeu(sy + i, vf_max(vf_loadu(v + i), vf_zero()));
        for (; i < n; ++i) sy[i] = v[i] > 0.0f ? v[i] : 0.0f;
    });
}

AVX_KERNEL(clamp) {
    if (!rad_args_have(a, 4)) return RAD_E_INVAL;
    const RadTensor *X = &a->t[0], *L = &a->t[1], *H = &a->t[2], *Y = &a->t[3];
    if (numel(L) < 1 || numel(H) < 1) return RAD_E_SHAPE;
    const float lo = ldt(L, 0), hi = ldt(H, 0);
    return row_unary(X, Y, p_int(a, "n", numel(Y)), [lo, hi](const float* v, float* sy, int64_t n) {
        for (int64_t i = 0; i < n; ++i) {
            float t = v[i] < lo ? lo : v[i];
            sy[i] = t > hi ? hi : t;
        }
    });
}

/* ------------------------------------------------------------------ conv2d */
/* libref's segment-wise convolution over (time, width), channels innermost. The weight is
 * transposed once per launch from PyTorch's [cout, cin, kh, kw] (or [cout, cin, kw, kh] with
 * t_last) to [kh][kw][cin][cout], so the inner loop is a vector FMA over cout rather than a dot
 * product over cin. Same sum in a different order plus the optional bias, one rounding; then
 * `act` and a second rounding, as libref does. */
AVX_KERNEL(conv2d) {
    if (!a || a->n_t < 5 || !a->t[0].data || !a->t[1].data || !a->t[2].data || !a->t[4].data)
        return RAD_E_INVAL;
    const RadTensor *X = &a->t[0], *Wt = &a->t[1], *cu = &a->t[2], *Y = &a->t[4];
    const RadTensor* V = a->t[3].data ? &a->t[3] : nullptr;
    const RadTensor* B = a->n_t > 5 && a->t[5].data ? &a->t[5] : nullptr;
    const bool tlast = p_int(a, "t_last", 0) != 0;
    const char* act = p_str(a, "act", "none");
    const bool gelu = !std::strcmp(act, "gelu");
    if (!gelu && std::strcmp(act, "none")) return RAD_E_UNSUPPORTED;
    const int64_t W = p_int(a, "width", 0), cin = p_int(a, "cin", 0), cout = p_int(a, "cout", 0);
    const int64_t kh = p_int(a, "kh", 0), kw = p_int(a, "kw", 0);
    const int64_t st = p_int(a, "stride", 1), pad = p_int(a, "pad", 0);
    const int64_t sw = p_int(a, "stride_w", st);
    const int64_t cdiv = p_int(a, "cu_div", 1), vst = p_int(a, "valid_stride", 1);
    const int64_t groups = p_int(a, "groups", 1);
    if (W <= 0 || cin <= 0 || cout <= 0 || kh <= 0 || kw <= 0 || st <= 0 || sw <= 0 || pad < 0 ||
        cdiv <= 0 || vst <= 0 || groups <= 0 || cin % groups || cout % groups)
        return RAD_E_SHAPE;
    /* As libref's: the output channels [g cout / groups, (g + 1) cout / groups) meet the input
     * channels [g cin / groups, (g + 1) cin / groups) of their own group. */
    const int64_t cpg = cin / groups, cpo = cout / groups;
    const int64_t Wo = (W + 2 * pad - kw) / sw + 1;
    if (Wo <= 0 || numel(Wt) < cout * cpg * kh * kw) return RAD_E_SHAPE;
    if (B && numel(B) < cout) return RAD_E_SHAPE;
    const int64_t S = numel(cu) - 1;
    if (S <= 0) return RAD_E_SHAPE;
    const int64_t rin = W * cin, rout = Wo * cout;
    const int64_t Min = rows_of(X, rin), Mout = rows_of(Y, rout);
    if (Min <= 0 || Mout <= 0 || ldi(cu, offlin(cu, S)) <= ldi(cu, offlin(cu, 0)))
        return RAD_E_SHAPE;                         /* zero rows is not a call (docs/OPS.md) */

    float* wt = (float*)scratch_raw((size_t)(kh * kw * cin * cout + cout) * sizeof(float) + 64);
    float* bias = wt + kh * kw * cin * cout;
    for (int64_t co = 0; co < cout; ++co) bias[co] = B ? ldt(B, offlin(B, co)) : 0.0f;
    const int64_t ws = laststride(Wt);
    for (int64_t co = 0; co < cout; ++co)
        for (int64_t gci = 0; gci < cpg; ++gci)
            for (int64_t i = 0; i < kh; ++i)
                for (int64_t j = 0; j < kw; ++j)
                    wt[((i * kw + j) * cpg + gci) * cout + co] =
                        ldt(Wt, (tlast ? ((co * cpg + gci) * kw + j) * kh + i
                                       : ((co * cpg + gci) * kh + i) * kw + j) * ws);

    for (int64_t s = 0; s < S; ++s) {
        const int64_t c0 = ldi(cu, offlin(cu, s)), c1 = ldi(cu, offlin(cu, s + 1));
        if (c0 % cdiv || c1 % cdiv || (c0 / cdiv) % st || c1 < c0) return RAD_E_SHAPE;
        const int64_t t0 = c0 / cdiv, T = c1 / cdiv - t0;
        if (T <= 0) continue;
        const int64_t To = (T + 2 * pad - kh) / st + 1, o0 = t0 / st;
        if (To <= 0) continue;
        if (t0 + T > Min || o0 + To > Mout) return RAD_E_SHAPE;
        if (V && numel(V) < (t0 + T - 1) * vst + 1) return RAD_E_SHAPE;

        AVX_PARALLEL_FOR_IF(To * rout * cpg * kh * kw >= AVX_PAR_MIN)
        for (int64_t to = 0; to < To; ++to) {
            float* acc = scratch_f32((size_t)rout);
            float* sx = scratch_f32_b((size_t)rin);
            for (int64_t e = 0; e < rout; ++e) acc[e] = 0.0f;
            /* One group at a time: the vector FMA runs over a group's own output channels, which
             * are the only ones that group's input channels feed. With one group that is every
             * channel, as before. */
            for (int64_t gp = 0; gp < groups; ++gp) {
                const int64_t co0 = gp * cpo, ci0 = gp * cpg;
                for (int64_t i = 0; i < kh; ++i) {
                const int64_t ti = to * st - pad + i;
                if (ti < 0 || ti >= T) continue;
                const int64_t tg = t0 + ti;
                if (V && ldi(V, offlin(V, tg * vst)) == 0) continue;
                const float* xr = in_row(X, rowoff(X, tg, rin), rin, sx);
                for (int64_t wo = 0; wo < Wo; ++wo) {
                    float* ar = acc + wo * cout + co0;
                    for (int64_t j = 0; j < kw; ++j) {
                        const int64_t wi = wo * sw - pad + j;
                        if (wi < 0 || wi >= W) continue;
                        const float* xv = xr + wi * cin + ci0;
                        const float* wb = wt + (i * kw + j) * cpg * cout + co0;
                        for (int64_t ci = 0; ci < cpg; ++ci) {
                            const vf b = vf_set1(xv[ci]);
                            const float* wr = wb + ci * cout;
                            int64_t c = 0;
                            for (; c + VF_N <= cpo; c += VF_N)
                                vf_storeu(ar + c,
                                          vf_fma(b, vf_loadu(wr + c), vf_loadu(ar + c)));
                            for (; c < cpo; ++c) ar[c] += xv[ci] * wr[c];
                        }

                        }
                    }
                }
            }
            if (B)
                for (int64_t wo = 0; wo < Wo; ++wo)
                    for (int64_t co = 0; co < cout; ++co) acc[wo * cout + co] += bias[co];
            out_row(Y, rowoff(Y, o0 + to, rout), rout, acc);
            if (gelu) {
                /* The biased sum as y's dtype holds it, then the activation of the rounded
                 * value. */
                const float* yr = in_row(Y, rowoff(Y, o0 + to, rout), rout, acc);
                for (int64_t e = 0; e < rout; ++e) acc[e] = act_of(1, yr[e], RAD_F32);
                out_row(Y, rowoff(Y, o0 + to, rout), rout, acc);
            }
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ subframe_expand */
/* libref's: every one of an encoder row's `mult` subframes carrying the row's projection and its
 * own learned embedding, the f32 sum rounded once. */
AVX_KERNEL(subframe_expand) {
    if (!rad_args_have(a, 3)) return RAD_E_INVAL;
    const RadTensor *X = &a->t[0], *W = &a->t[1], *Y = &a->t[2];
    const int64_t n = p_int(a, "n", 0), mult = p_int(a, "mult", 0);
    if (n <= 0 || mult <= 0 || numel(W) < mult * n) return RAD_E_SHAPE;
    const int64_t xr = rows_of(X, n), yr = rows_of(Y, n);
    if (xr <= 0 || yr <= 0) return RAD_E_SHAPE;
    const int64_t xs = laststride(X), ws = laststride(W), ys = laststride(Y);
    const int64_t ni = std::min<int64_t>(xr, (yr + mult - 1) / mult);
    AVX_PARALLEL_FOR_IF(ni * mult * n >= AVX_PAR_MIN)
    for (int64_t i = 0; i < ni; ++i) {
        const int64_t xb = rowoff(X, i, n);
        for (int64_t j = 0; j < mult && i * mult + j < yr; ++j) {
            const int64_t yb = rowoff(Y, i * mult + j, n);
            for (int64_t c = 0; c < n; ++c)
                stt(Y, yb + c * ys, ldt(X, xb + c * xs)
                                   + ldt(W, rowoff(W, j, n) + c * ws));
        }
    }
    /* The schema says the rows past x's are zero, so a caller reading one gets zero from every
     * backend rather than whatever the buffer happened to hold. */
    if (ni * mult < yr) {
        AVX_PARALLEL_FOR_IF((yr - ni * mult) * n >= AVX_PAR_MIN)
        for (int64_t r = ni * mult; r < yr; ++r) {
            const int64_t yb = rowoff(Y, r, n);
            for (int64_t c = 0; c < n; ++c) stt(Y, yb + c * ys, 0.0f);
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ conv2d_unfold */
/* libref's receptive fields as rows, a copy: each input row is widened once and the taps are
 * gathered from it. */
AVX_KERNEL(conv2d_unfold) {
    if (!a || a->n_t < 4 || !a->t[0].data || !a->t[1].data || !a->t[3].data) return RAD_E_INVAL;
    const RadTensor *X = &a->t[0], *cu = &a->t[1], *Y = &a->t[3];
    const RadTensor* V = a->t[2].data ? &a->t[2] : nullptr;
    const int64_t W = p_int(a, "width", 0), cin = p_int(a, "cin", 0);
    const int64_t kh = p_int(a, "kh", 0), kw = p_int(a, "kw", 0);
    const int64_t st = p_int(a, "stride", 1), pad = p_int(a, "pad", 0);
    const int64_t cdiv = p_int(a, "cu_div", 1), vst = p_int(a, "valid_stride", 1);
    const bool tlast = p_int(a, "t_last", 0) != 0;
    if (W <= 0 || cin <= 0 || kh <= 0 || kw <= 0 || st <= 0 || pad < 0 || cdiv <= 0 || vst <= 0)
        return RAD_E_SHAPE;
    const int64_t Wo = (W + 2 * pad - kw) / st + 1, K = cin * kh * kw;
    const int64_t S = numel(cu) - 1;
    if (Wo <= 0 || S <= 0) return RAD_E_SHAPE;
    const int64_t rin = W * cin, Min = rows_of(X, rin), Mout = rows_of(Y, K);
    if (Min <= 0 || Mout <= 0 || ldi(cu, offlin(cu, S)) <= ldi(cu, offlin(cu, 0)))
        return RAD_E_SHAPE;                         /* zero rows is not a call (docs/OPS.md) */

    for (int64_t s = 0; s < S; ++s) {
        const int64_t c0 = ldi(cu, offlin(cu, s)), c1 = ldi(cu, offlin(cu, s + 1));
        if (c0 % cdiv || c1 % cdiv || (c0 / cdiv) % st || c1 < c0) return RAD_E_SHAPE;
        const int64_t t0 = c0 / cdiv, T = c1 / cdiv - t0;
        if (T <= 0) continue;
        const int64_t To = (T + 2 * pad - kh) / st + 1, o0 = t0 / st;
        if (To <= 0) continue;
        if (t0 + T > Min || (o0 + To) * Wo > Mout) return RAD_E_SHAPE;
        if (V && numel(V) < (t0 + T - 1) * vst + 1) return RAD_E_SHAPE;

        AVX_PARALLEL_FOR_IF(To * Wo * K >= AVX_PAR_MIN)
        for (int64_t to = 0; to < To; ++to) {
            float* row = scratch_f32((size_t)K);
            float* sx = scratch_f32_b((size_t)(kh * rin));
            const float** xr = (const float**)scratch_raw((size_t)kh * sizeof(const float*));
            for (int64_t i = 0; i < kh; ++i) {
                const int64_t ti = to * st - pad + i, tg = t0 + ti;
                const bool ok = ti >= 0 && ti < T && !(V && ldi(V, offlin(V, tg * vst)) == 0);
                xr[i] = ok ? in_row(X, rowoff(X, tg, rin), rin, sx + i * rin) : nullptr;
            }
            for (int64_t wo = 0; wo < Wo; ++wo) {
                for (int64_t i = 0; i < kh; ++i)
                    for (int64_t j = 0; j < kw; ++j) {
                        const int64_t wi = wo * st - pad + j;
                        const float* xv = xr[i] && wi >= 0 && wi < W ? xr[i] + wi * cin : nullptr;
                        for (int64_t ci = 0; ci < cin; ++ci) {
                            const int64_t k = tlast ? (ci * kw + j) * kh + i
                                : (ci * kh + i) * kw + j;
                            row[k] = xv ? xv[ci] : 0.0f;
                        }
                    }
                out_row(Y, rowoff(Y, (o0 + to) * Wo + wo, K), K, row);
            }
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ conv1d_dw */
/* libref's causal depthwise convolution over time, plus the optional bias. The weight is
 * transposed to [k][C] once per launch so each tap is a vector FMA over the row. */
AVX_KERNEL(conv1d_dw) {
    if (!rad_args_have(a, 4)) return RAD_E_INVAL;
    const RadTensor *X = &a->t[0], *Wt = &a->t[1], *cu = &a->t[2], *Y = &a->t[3];
    const RadTensor* B = rad_arg_in(a, 4);
    const int64_t C = p_int(a, "n", 0), K = p_int(a, "k", 0), cdiv = p_int(a, "cu_div", 1);
    const int64_t dil = p_int(a, "dil", 1);
    const int64_t causal = p_int(a, "causal", 1), pad = p_int(a, "pad", K - 1);
    if (C <= 0 || K <= 0 || cdiv <= 0 || dil <= 0 || numel(Wt) < C * K || (B && numel(B) < C))
        return RAD_E_SHAPE;
    if (!causal && (!(K & 1) || pad != (K - 1) / 2)) return RAD_E_SHAPE;
    const int64_t S = numel(cu) - 1;
    if (S <= 0) return RAD_E_SHAPE;
    const int64_t Mx = rows_of(X, C), My = rows_of(Y, C);
    if (Mx <= 0 || My <= 0 || ldi(cu, offlin(cu, S)) <= ldi(cu, offlin(cu, 0)))
        return RAD_E_SHAPE;                         /* zero rows is not a call (docs/OPS.md) */

    /* The taps tap-major, then the bias (zeros when unbound), once a launch. */
    float* wt = (float*)scratch_raw((size_t)((K + 1) * C) * sizeof(float) + 64);
    float* bias = wt + K * C;
    for (int64_t c = 0; c < C; ++c)
        for (int64_t j = 0; j < K; ++j) wt[j * C + c] = ldt(Wt, (c * K + j) * laststride(Wt));
    for (int64_t c = 0; c < C; ++c) bias[c] = B ? ldt(B, c) : 0.0f;

    for (int64_t s = 0; s < S; ++s) {
        const int64_t c0 = ldi(cu, offlin(cu, s)), c1 = ldi(cu, offlin(cu, s + 1));
        if (c0 % cdiv || c1 % cdiv || c1 < c0) return RAD_E_SHAPE;
        const int64_t t0 = c0 / cdiv, t1 = c1 / cdiv;
        if (t1 > Mx || t1 > My) return RAD_E_SHAPE;

        AVX_PARALLEL_FOR_IF((t1 - t0) * C * K >= AVX_PAR_MIN)
        for (int64_t t = t0; t < t1; ++t) {
            float* acc = scratch_f32((size_t)C);
            float* sx = scratch_f32_b((size_t)C);
            for (int64_t c = 0; c < C; ++c) acc[c] = 0.0f;
            for (int64_t j = 0; j < K; ++j) {
                const int64_t tt = causal ? t - (K - 1 - j) * dil : t - (pad - j) * dil;
                if (tt < t0 || tt >= t1) continue;
                const float* xr = in_row(X, rowoff(X, tt, C), C, sx);
                const float* wr = wt + j * C;
                int64_t c = 0;
                for (; c + VF_N <= C; c += VF_N)
                    vf_storeu(acc + c, vf_fma(vf_loadu(xr + c), vf_loadu(wr + c), vf_loadu(acc + c)));
                for (; c < C; ++c) acc[c] += xr[c] * wr[c];
            }
            if (B)
                for (int64_t c = 0; c < C; ++c) acc[c] += bias[c];
            out_row(Y, rowoff(Y, t, C), C, acc);
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ rel_sinusoid / seg_sinusoid */
static inline void fill_sinusoid_row(float* sy, int64_t h, int64_t pos, float inc) {
    for (int64_t i = 0; i < h; ++i) {
        const float inv = sc_exp((float)i * -inc);
        const float ang = (float)pos * inv;
        sy[i] = sc_sin(ang);
        sy[h + i] = sc_cos(ang);
    }
}

/* libref's table, with the same f32 steps and libm calls. */
AVX_KERNEL(rel_sinusoid) {
    if (!rad_args_have(a, 1)) return RAD_E_INVAL;
    const RadTensor* Y = &a->t[0];
    const int64_t n = p_int(a, "n", 0);
    if (n <= 0 || n % 2) return RAD_E_SHAPE;
    const int64_t rows = rows_of(Y, n);
    if (rows <= 0) return RAD_E_SHAPE;
    const int64_t h = n / 2;
    const double mt = (double)p_f32(a, "max_timescale", 10000.0f);
    if (!(mt > 0.0) || !std::isfinite(mt)) return RAD_E_INVAL;
    const float inc = (float)(std::log(mt / 1.0) / (double)(h - 1 > 1 ? h - 1 : 1));

    AVX_PARALLEL_FOR_IF(rows * n >= AVX_PAR_MIN)
    for (int64_t d = 0; d < rows; ++d) {
        float* sy = scratch_f32((size_t)n);
        fill_sinusoid_row(sy, h, d, inc);
        out_row(Y, rowoff(Y, d, n), n, sy);
    }
    return RAD_OK;
}

/* libref's per-segment table, to the operation: position (r - start) mod period. */
AVX_KERNEL(seg_sinusoid) {
    if (!rad_args_have(a, 2)) return RAD_E_INVAL;
    const RadTensor *cu = &a->t[0], *Y = &a->t[1];
    const int64_t n = p_int(a, "n", 0), period = p_int(a, "period", 0),
        cdiv = p_int(a, "cu_div", 1);
    if (n <= 0 || n % 2 || period <= 0 || cdiv <= 0) return RAD_E_SHAPE;
    const int64_t rows = rows_of(Y, n), S = numel(cu) - 1;
    if (rows <= 0 || S <= 0 || ldi(cu, offlin(cu, S)) <= ldi(cu, offlin(cu, 0)))
        return RAD_E_SHAPE;                         /* zero rows is not a call (docs/OPS.md) */
    const int64_t h = n / 2;
    const double mt = (double)p_f32(a, "max_timescale", 10000.0f);
    if (!(mt > 0.0) || !std::isfinite(mt)) return RAD_E_INVAL;
    const float inc = (float)(std::log(mt / 1.0) / (double)(h - 1 > 1 ? h - 1 : 1));

    for (int64_t s = 0; s < S; ++s) {
        const int64_t c0 = ldi(cu, offlin(cu, s)), c1 = ldi(cu, offlin(cu, s + 1));
        if (c0 < 0 || c0 % cdiv || c1 % cdiv || c1 < c0 || c1 / cdiv > rows) return RAD_E_SHAPE;
    }
    for (int64_t s = 0; s < S; ++s) {
        const int64_t c0 = ldi(cu, offlin(cu, s)), c1 = ldi(cu, offlin(cu, s + 1));
        const int64_t r0 = c0 / cdiv, r1 = c1 / cdiv;
        AVX_PARALLEL_FOR_IF((r1 - r0) * n >= AVX_PAR_MIN)
        for (int64_t r = r0; r < r1; ++r) {
            float* sy = scratch_f32((size_t)n);
            fill_sinusoid_row(sy, h, (r - r0) % period, inc);
            out_row(Y, rowoff(Y, r, n), n, sy);
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ seg_mean */
/* One output row per cu_seqlens segment: the mean of its rows, summed in double and rounded once,
 * as in libref. */
AVX_KERNEL(seg_mean) {
    if (!rad_args_have(a, 3)) return RAD_E_INVAL;
    const RadTensor *X = &a->t[0], *cu = &a->t[1], *Y = &a->t[2];
    const int64_t n = p_int(a, "n", 0);
    const int64_t S = numel(cu) - 1;
    if (n <= 0 || S <= 0 || numel(Y) < S * n) return RAD_E_SHAPE;
    const int64_t total = ldi(cu, offlin(cu, S));
    if (total <= 0 || numel(X) < total * n) return RAD_E_SHAPE;   /* zero rows is not a call */
    for (int64_t s = 0; s < S; ++s) {
        const int64_t b0 = ldi(cu, offlin(cu, s)), b1 = ldi(cu, offlin(cu, s + 1));
        if (b0 < 0 || b1 < b0 || b1 > total) return RAD_E_SHAPE;
    }

    AVX_PARALLEL_FOR_IF(S >= 2)
    for (int64_t s = 0; s < S; ++s) {
        const int64_t b0 = ldi(cu, offlin(cu, s)), b1 = ldi(cu, offlin(cu, s + 1));
        double* acc = (double*)scratch_raw((size_t)n * sizeof(double) + 64);
        float* sx = scratch_f32_b((size_t)n);
        float* sy = scratch_f32_c((size_t)n);
        for (int64_t i = 0; i < n; ++i) acc[i] = 0.0;
        for (int64_t r = b0; r < b1; ++r) {
            const float* x = in_row(X, rowoff(X, r, n), n, sx);
            for (int64_t i = 0; i < n; ++i) acc[i] += x[i];
        }
        const double inv = b1 > b0 ? 1.0 / (double)(b1 - b0) : 0.0;
        for (int64_t i = 0; i < n; ++i) sy[i] = b1 > b0 ? (float)(acc[i] * inv) : 0.0f;
        out_row(Y, rowoff(Y, s, n), n, sy);
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ seg_softmax_pool */
/* One output row per cu_seqlens segment: its rows summed with the softmax of their scores as
 * weights, the softmax in f32 with the maximum subtracted, the sum in f32, rounded once, as in
 * libref. A segment is a question's few options, so the scores are read plainly. */
AVX_KERNEL(seg_softmax_pool) {
    if (!rad_args_have(a, 4)) return RAD_E_INVAL;
    const RadTensor *Sc = &a->t[0], *V = &a->t[1], *cu = &a->t[2], *Y = &a->t[3];
    const int64_t n = p_int(a, "n", 0);
    const int64_t S = numel(cu) - 1;
    if (n <= 0 || S <= 0 || numel(Y) < S * n) return RAD_E_SHAPE;
    const int64_t total = ldi(cu, offlin(cu, S));
    if (total <= 0 || numel(V) < total * n || numel(Sc) < total) return RAD_E_SHAPE;
    for (int64_t s = 0; s < S; ++s) {
        const int64_t b0 = ldi(cu, offlin(cu, s)), b1 = ldi(cu, offlin(cu, s + 1));
        if (b0 < 0 || b1 < b0 || b1 > total) return RAD_E_SHAPE;
    }

    AVX_PARALLEL_FOR_IF(S >= 2)
    for (int64_t s = 0; s < S; ++s) {
        const int64_t b0 = ldi(cu, offlin(cu, s)), b1 = ldi(cu, offlin(cu, s + 1));
        float* acc = scratch_f32_b((size_t)n);
        float* sy = scratch_f32_c((size_t)n);
        if (b1 <= b0) {
            std::memset(sy, 0, (size_t)n * sizeof(float));
            out_row(Y, rowoff(Y, s, n), n, sy);
            continue;
        }
        float one = 0.0f;
        float m = -INFINITY, z = 0.0f;
        for (int64_t r = b0; r < b1; ++r) {
            const float sc = in_row(Sc, rowoff(Sc, r, 1), 1, &one)[0];
            if (std::isnan(sc) || sc > m) m = sc;
        }
        auto wt = [m](float sc) -> float {
            if (std::isnan(m)) return m;
            if (m == -INFINITY) return 0.0f;
            if (std::isinf(m)) return sc == m ? 1.0f : 0.0f;
            return sc_exp(sc - m);
        };
        for (int64_t r = b0; r < b1; ++r)
            z += wt(in_row(Sc, rowoff(Sc, r, 1), 1, &one)[0]);
        for (int64_t i = 0; i < n; ++i) acc[i] = 0.0f;
        const float inv_z = (z == 0.0f) ? 0.0f : 1.0f / z;
        for (int64_t r = b0; r < b1; ++r) {
            const float w = wt(in_row(Sc, rowoff(Sc, r, 1), 1, &one)[0]) * inv_z;
            const float* x = in_row(V, rowoff(V, r, n), n, sy);
            for (int64_t i = 0; i < n; ++i) acc[i] += w * x[i];
        }
        out_row(Y, rowoff(Y, s, n), n, acc);
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ pool_rows */
/* As libref: the mean of each k consecutive rows, summed in f32 and rounded to y's dtype, then the
 * multiplier and a second rounding (the unfused pair). Parallel over output rows. */
AVX_KERNEL(pool_rows) {
    if (!rad_args_have(a, 2)) return RAD_E_INVAL;
    const RadTensor *X = &a->t[0], *Y = &a->t[1];
    const int64_t n = p_int(a, "n", 0), k = p_int(a, "k", 0);
    const float mult = p_f32(a, "mult", 1.0f);
    if (n <= 0 || k <= 0) return RAD_E_SHAPE;
    const int64_t rows_in = rows_of(X, n);
    if (rows_in <= 0 || rows_in % k) return RAD_E_SHAPE;
    const int64_t rows = rows_in / k;
    if (numel(Y) < rows * n) return RAD_E_SHAPE;
    const float inv = 1.0f / (float)k;

    AVX_PARALLEL_FOR_IF(rows * n * k >= AVX_PAR_MIN)
    for (int64_t r = 0; r < rows; ++r) {
        float* acc = scratch_f32((size_t)n);
        float* sx = scratch_f32_b((size_t)n * (rad_dtype_bits(Y->dtype) > 32 ? 2u : 1u));
        for (int64_t i = 0; i < n; ++i) acc[i] = 0.0f;
        for (int64_t j = 0; j < k; ++j) {
            const float* v = in_row(X, rowoff(X, r * k + j, n), n, sx);
            for (int64_t i = 0; i < n; ++i) acc[i] += v[i];
        }
        for (int64_t i = 0; i < n; ++i) acc[i] *= inv;
        roundtrip(Y->dtype, acc, n, sx);
        for (int64_t i = 0; i < n; ++i) acc[i] *= mult;
        out_row(Y, rowoff(Y, r, n), n, acc);
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ pool_cols */
/* As libref: the mean of every k consecutive columns of each row, summed in f32 and rounded to
 * y's dtype, then the multiplier and a second rounding (the unfused pair). pool_rows' dual.
 * Parallel over rows. */
AVX_KERNEL(pool_cols) {
    if (!rad_args_have(a, 2)) return RAD_E_INVAL;
    const RadTensor *X = &a->t[0], *Y = &a->t[1];
    const int64_t n = p_int(a, "n", 0), k = p_int(a, "k", 0);
    const float mult = p_f32(a, "mult", 1.0f);
    if (n <= 0 || k <= 0 || n % k) return RAD_E_SHAPE;
    const int64_t M = rows_of(X, n), nw = n / k;
    if (M <= 0 || numel(Y) < M * nw) return RAD_E_SHAPE;
    const float inv = 1.0f / (float)k;

    AVX_PARALLEL_FOR_IF(M * nw * k >= AVX_PAR_MIN)
    for (int64_t r = 0; r < M; ++r) {
        float* acc = scratch_f32((size_t)nw);
        float* sx = scratch_f32_b(std::max<size_t>((size_t)n, (size_t)nw * (rad_dtype_bits(Y->dtype) > 32 ? 2u : 1u)));
        const float* v = in_row(X, rowoff(X, r, n), n, sx);
        for (int64_t c = 0; c < nw; ++c) {
            float s = 0.0f;
            for (int64_t j = 0; j < k; ++j) s += v[c * k + j];
            acc[c] = s * inv;
        }
        roundtrip(Y->dtype, acc, nw, sx);
        for (int64_t c = 0; c < nw; ++c) acc[c] *= mult;
        out_row(Y, rowoff(Y, r, nw), nw, acc);
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ point_fourier */
/* As libref: [x | sin(x_i 2^j) | cos(x_i 2^j)] (times pi with `pi` 1), the products, sines and
 * cosines f32 and rounded once into y. Parallel over rows. */
AVX_KERNEL(point_fourier) {
    if (!rad_args_have(a, 2)) return RAD_E_INVAL;
    const RadTensor *X = &a->t[0], *Y = &a->t[1];
    const int64_t n = p_int(a, "n", 0), F = p_int(a, "freqs", 0);
    const bool pi = p_int(a, "pi", 0) != 0;
    if (n <= 0 || F <= 0 || F > 30) return RAD_E_SHAPE;
    const int64_t w = n * (2 * F + 1);
    const int64_t M = rows_of(X, n);
    if (M <= 0 || numel(Y) < M * w) return RAD_E_SHAPE;
    float f[30];
    for (int64_t j = 0; j < F; ++j)
        f[j] = pi ? (float)std::ldexp(3.14159265358979323846, (int)j) : std::ldexp(1.0f, (int)j);

    AVX_PARALLEL_FOR_IF(M * w >= AVX_PAR_MIN)
    for (int64_t r = 0; r < M; ++r) {
        float* acc = scratch_f32((size_t)w);
        float* sx = scratch_f32_b((size_t)n);
        const float* v = in_row(X, rowoff(X, r, n), n, sx);
        for (int64_t i = 0; i < n; ++i) {
            acc[i] = v[i];
            for (int64_t j = 0; j < F; ++j) {
                const float t = v[i] * f[j];
                acc[n + i * F + j] = std::sin(t);
                acc[n + n * F + i * F + j] = std::cos(t);
            }
        }
        out_row(Y, rowoff(Y, r, w), w, acc);
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ position_scale */
/* Ministral 3's query multiplier is rounded before multiplication, as in libref. */
AVX_KERNEL(position_scale) {
    if (!rad_args_have(a, 2)) return RAD_E_INVAL;
    const RadTensor *x = &a->t[0], *pos = &a->t[1];
    // M in the resolved geometry is a capacity band; issued views carry the active rows.
    const int64_t M = x->rank == 2 ? x->shape[0] : 0;
    const int64_t n = p_int(a, "n", 0), orig = p_int(a, "original", 0);
    const float beta = p_f32(a, "beta", -1);
    if (M <= 0 || M > p_int(a, "M", 0) || n <= 0 || orig <= 0 || !std::isfinite(beta) || beta < 0 ||
        x->rank != 2 || x->shape[0] < M || x->shape[1] != n || pos->rank != 1 || numel(pos) < M)
        return RAD_E_SHAPE;
    if (pos->dtype != RAD_I32 || (x->dtype != RAD_BF16 && x->dtype != RAD_F32)) return RAD_E_DTYPE;
    for (int64_t r = 0; r < M; ++r)
        if (ldi(pos, offlin(pos, r)) < 0) return RAD_E_INVAL;
    AVX_PARALLEL_FOR_IF(M * n >= AVX_PAR_MIN)
    for (int64_t r = 0; r < M; ++r) {
        const int64_t p = ldi(pos, offlin(pos, r));
        const float scale = narrow1(x->dtype, 1.0f + beta * std::log(1.0f + (float)(p / orig)));
        for (int64_t j = 0; j < n; ++j) {
            const int64_t at = rowoff(x, r, n) + j * laststride(x);
            stt(x, at, ldt(x, at) * scale);
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ scale_rows */
/* y[m, i] = x[m, i] * act(s[m]), plus add[m, i] when the optional residual is passed.
 *
 * The activation applies to the per-row scalar, as a gate does (Qwen3.5-MoE scales its shared
 * expert by sigmoid(shared_expert_gate(x))).
 *
 * With a residual, the product is narrowed to y's dtype before the add, as libref (and a fused
 * kernel) does by storing the product and reading it back. Done here in a scratch buffer. */
AVX_KERNEL(scale_rows) {
    /* `add` (operand 2) is optional; the other three are required. */
    if (a->n_t < 4 || !rad_arg_in(a, 0) || !rad_arg_in(a, 1) || !rad_arg_in(a, 3))
        return RAD_E_INVAL;
    const RadTensor *x = &a->t[0], *sc = &a->t[1], *y = &a->t[3];
    const RadTensor* ad = rad_arg_in(a, 2);
    const int64_t n = p_int(a, "n", numel(y));
    if (n <= 0) return RAD_E_SHAPE;
    const int64_t rows = rows_of(y, n);
    if (rows <= 0 || numel(x) < rows * n || numel(sc) < rows) return RAD_E_SHAPE;
    if (ad && numel(ad) < rows * n) return RAD_E_SHAPE;
    const char* act = p_str(a, "act", "none");
    const bool sig = act && !std::strcmp(act, "sigmoid");
    const bool soft = act && !std::strcmp(act, "softplus");
    if (act && !sig && !soft && std::strcmp(act, "none")) return RAD_E_INVAL;

    const int64_t ss = laststride(sc);
    const size_t tmpb = (size_t)n * 8 + 64;
    AVX_PARALLEL_FOR_IF(rows * n >= AVX_PAR_MIN)
    for (int64_t r = 0; r < rows; ++r) {
        const float v0 = ldt(sc, r * ss);
        /* One value per row, so use libm as the oracle does, not the vector polynomial. */
        const float v = sig ? 1.0f / (1.0f + sc_exp(-v0))
                      : soft ? (v0 > 20.0f ? v0 : std::log1p(std::exp(v0))) : v0;
        float* sx = scratch_f32((size_t)n);
        float* sy = scratch_f32_b((size_t)n);
        const float* xr = in_row(x, rowoff(x, r, n), n, sx);
        const vf vv = vf_set1(v);
        int64_t i = 0;
        for (; i + VF_N <= n; i += VF_N) vf_storeu(sy + i, vf_mul(vf_loadu(xr + i), vv));
        for (; i < n; ++i) sy[i] = xr[i] * v;
        if (ad) {
            void* tp = scratch_raw(tmpb);
            roundtrip(y->dtype, sy, n, tp);
            float* sa = scratch_f32_c((size_t)n);
            const float* av = in_row(ad, rowoff(ad, r, n), n, sa);
            i = 0;
            for (; i + VF_N <= n; i += VF_N)
                vf_storeu(sy + i, vf_add(vf_loadu(sy + i), vf_loadu(av + i)));
            for (; i < n; ++i) sy[i] += av[i];
        }
        out_row(y, rowoff(y, r, n), n, sy);
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ silu_mul / gelu_mul */
/* y[.., i] = act(gate_up[.., i]) * gate_up[.., n + i], gate first as rad-convert fuses gate and up.
 * A bf16 silu_mul output uses vf_silu_fast (avx_vec.h); f32 keeps the exact path. */
template <typename RowFn>
static int gated_mul_rows(const RadArgs* a, RowFn&& fn) {
    if (!rad_args_have(a, 2)) return RAD_E_INVAL;
    const RadTensor *gu = &a->t[0], *y = &a->t[1];
    const int64_t n = p_int(a, "n", numel(y));
    if (n <= 0) return RAD_E_SHAPE;
    const int64_t rows = rows_of(y, n);
    if (rows <= 0 || numel(gu) < rows * 2 * n) return RAD_E_SHAPE;

    AVX_PARALLEL_FOR_IF(rows * n >= AVX_PAR_MIN)
    for (int64_t r = 0; r < rows; ++r) {
        /* One in_row over the whole 2n row: the halves are adjacent, and one conversion saves a
         * call and keeps the prefetcher on one stream. */
        float* s = scratch_f32((size_t)(2 * n));
        float* sy = scratch_f32_b((size_t)n);
        const float* g = in_row(gu, rowoff(gu, r, 2 * n), 2 * n, s);
        fn(g, g + n, sy, n, y->dtype);
        out_row(y, rowoff(y, r, n), n, sy);
    }
    return RAD_OK;
}

AVX_KERNEL(silu_mul) {
    return gated_mul_rows(a, [](const float* g, const float* u, float* sy, int64_t n, uint32_t dt) {
        int64_t i = 0;
#if AVX_LEVEL >= 2
        if (dt == RAD_BF16) {
            for (; i + VF_N <= n; i += VF_N)
                vf_storeu(sy + i, vf_mul(vf_silu_fast(vf_loadu(g + i)), vf_loadu(u + i)));
        } else
#else
        (void)dt;
#endif
        {
            for (; i + VF_N <= n; i += VF_N)
                vf_storeu(sy + i, vf_mul(vf_silu(vf_loadu(g + i)), vf_loadu(u + i)));
        }
        for (; i < n; ++i) {
            const float gi = g[i];
            sy[i] = (gi / (1.0f + sc_exp(-gi))) * u[i];
        }
    });
}

AVX_KERNEL(gelu_mul) {
    return gated_mul_rows(a, [](const float* g, const float* u, float* sy, int64_t n, uint32_t) {
        for (int64_t i = 0; i < n; ++i) {
            const float x = g[i];
            const float t = sc_tanh(0.7978845608028654f * (x + 0.044715f * x * x * x));
            sy[i] = 0.5f * x * (1.0f + t) * u[i];
        }
    });
}

/* ------------------------------------------------------------------ gelu / silu / sigmoid
 *
 * Whole-tensor elementwise ops run in fixed L1-sized tiles when contiguous, or elementwise through
 * `offlin` when strided. */
template <int64_t TILE, typename ScalarFn, typename TileFn>
static void run_tiled(const RadTensor* x, const RadTensor* y, int64_t nel,
                      ScalarFn&& scalar_fn, TileFn&& tile_fn) {
    if (!dense_row(x) || !dense_row(y) || !rad_tensor_is_contiguous(x) ||
        !rad_tensor_is_contiguous(y)) {
        AVX_PARALLEL_FOR_IF(nel >= AVX_PAR_MIN)
        for (int64_t i = 0; i < nel; ++i) stt(y, offlin(y, i), scalar_fn(ldt(x, offlin(x, i))));
        return;
    }
    const int64_t ntile = (nel + TILE - 1) / TILE;
    AVX_PARALLEL_FOR_IF(nel >= AVX_PAR_MIN)
    for (int64_t t = 0; t < ntile; ++t) {
        const int64_t off = t * TILE;
        const int64_t m = (nel - off) < TILE ? (nel - off) : TILE;
        float* s  = scratch_f32((size_t)TILE);
        float* so = scratch_f32_b((size_t)TILE);
        const float* v = in_row(x, off, m, s);
        tile_fn(v, so, m);
        out_row(y, off, m, so);
    }
}

enum { UN_GELU = 0, UN_SILU = 1, UN_SIGMOID = 2 };

template <int WHICH>
static int unary(const RadArgs* a) {
    if (!rad_args_have(a, 2)) return RAD_E_INVAL;
    const RadTensor *x = &a->t[0], *y = &a->t[1];
    const int64_t nel = numel(y);
    if (nel <= 0 || numel(x) < nel) return RAD_E_SHAPE;
    auto scalar = [](float u) {
        if (WHICH == UN_GELU) return 0.5f * u * (1.0f + sc_erf(u * 0.70710678118654752f));
        if (WHICH == UN_SILU) return u / (1.0f + sc_exp(-u));
        return 1.0f / (1.0f + sc_exp(-u));
    };
    run_tiled<4096>(x, y, nel, scalar, [&](const float* v, float* so, int64_t m) {
        int64_t i = 0;
        if (WHICH != UN_GELU) {
            for (; i + VF_N <= m; i += VF_N) {
                vf u = vf_loadu(v + i);
                vf_storeu(so + i, WHICH == UN_SILU ? vf_silu(u) : vf_sigmoid(u));
            }
        }
        for (; i < m; ++i) so[i] = scalar(v[i]);
    });
    return RAD_OK;
}

AVX_KERNEL(gelu)    { return unary<UN_GELU>(a); }
AVX_KERNEL(silu)    { return unary<UN_SILU>(a); }
AVX_KERNEL(sigmoid) { return unary<UN_SIGMOID>(a); }

/* ------------------------------------------------------------------ fill */
/* y = value over [M, n] at y's own row pitch, rounded once by the store. */
AVX_KERNEL(fill) {
    if (!rad_args_have(a, 1)) return RAD_E_INVAL;
    const RadTensor* y = &a->t[0];
    const int64_t n = p_int(a, "n", y->rank >= 1 ? y->shape[y->rank - 1] : 0);
    if (n <= 0) return RAD_E_SHAPE;
    const int64_t M = rows_of(y, n);
    if (M <= 0) return RAD_E_SHAPE;
    const float v = p_f32(a, "value", 0.0f);
    AVX_PARALLEL_FOR_IF(M * n >= AVX_PAR_MIN)
    for (int64_t r = 0; r < M; ++r) {
        const int64_t yb = rowoff(y, r, n), ys = laststride(y);
        for (int64_t i = 0; i < n; ++i) stt(y, yb + i * ys, v);
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ logit_softcap */
/* y = cap * tanh(x / cap). The vector path uses tanh(z) = 2*sigmoid(2z) - 1 on vf_sigmoid; the
 * scalar tail uses libm's tanhf, as libref does. */
AVX_KERNEL(logit_softcap) {
    if (!rad_args_have(a, 2)) return RAD_E_INVAL;
    const RadTensor *x = &a->t[0], *y = &a->t[1];
    const int64_t nel = numel(y);
    if (nel <= 0 || numel(x) < nel) return RAD_E_SHAPE;
    const float cap = p_f32(a, "cap", 30.0f);
    if (!std::isfinite(cap) || !(cap > 0.0f)) return RAD_E_INVAL;

    run_tiled<4096>(x, y, nel,
        [cap](float v) { return cap * sc_tanh(v / cap); },
        [cap](const float* v, float* so, int64_t m) {
            int64_t i = 0;
#if AVX_LEVEL > 0
            const vf inv_cap = vf_set1(1.0f / cap);
            const vf vcap = vf_set1(cap);
            const vf one = vf_set1(1.0f), m2 = vf_set1(-2.0f);
            const vf thr = vf_set1(0.25f);
            const vf c3 = vf_set1(-1.0f / 3.0f), c5 = vf_set1(2.0f / 15.0f),
                     c7 = vf_set1(-17.0f / 315.0f);
#if AVX_LEVEL == 3
            const __m512i sign_bits = _mm512_set1_epi32((int)0x80000000u);
#else
            const vf sign_mask = _mm256_castsi256_ps(_mm256_set1_epi32((int)0x80000000u));
#endif
            for (; i + VF_N <= m; i += VF_N) {
                const vf z = vf_mul(vf_loadu(v + i), inv_cap);
                const vf az = vf_abs(z);
                const vf z2 = vf_mul(z, z);
                const vf t_poly = vf_mul(z, vf_fma(z2, vf_fma(z2, vf_fma(z2, c7, c5), c3), one));
                const vf e = vf_exp(vf_mul(m2, az));
                const vf t_pos = vf_div(vf_sub(one, e), vf_add(one, e));
#if AVX_LEVEL == 3
                const __m512 t_exp = _mm512_castsi512_ps(_mm512_xor_epi32(
                    _mm512_castps_si512(t_pos), _mm512_and_epi32(_mm512_castps_si512(z), sign_bits)));
                const __mmask16 small = _mm512_cmp_ps_mask(az, thr, _CMP_LT_OQ);
                const vf th = _mm512_mask_blend_ps(small, t_exp, t_poly);
#else
                const vf t_exp = _mm256_xor_ps(t_pos, _mm256_and_ps(z, sign_mask));
                const vf small = _mm256_cmp_ps(az, thr, _CMP_LT_OQ);
                const vf th = _mm256_blendv_ps(t_exp, t_poly, small);
#endif
                vf_storeu(so + i, vf_mul(vcap, th));
            }
#endif
            for (; i < m; ++i) so[i] = cap * sc_tanh(v[i] / cap);
        });
    return RAD_OK;
}

/* ------------------------------------------------------------------ scale */
/* y = x * s, with s a [1] weight broadcast over every element. */
AVX_KERNEL(scale) {
    if (!rad_args_have(a, 3)) return RAD_E_INVAL;
    const RadTensor *x = &a->t[0], *s = &a->t[1], *y = &a->t[2];
    const int64_t nel = numel(y);
    if (nel <= 0 || numel(x) < nel || numel(s) < 1) return RAD_E_SHAPE;
    const float sv = ldt(s, 0);

    run_tiled<4096>(x, y, nel,
        [sv](float v) { return v * sv; },
        [sv](const float* v, float* so, int64_t m) {
            const vf sc = vf_set1(sv);
            int64_t i = 0;
            for (; i + VF_N <= m; i += VF_N) vf_storeu(so + i, vf_mul(vf_loadu(v + i), sc));
            for (; i < m; ++i) so[i] = v[i] * sv;
        });
    return RAD_OK;
}

/* ------------------------------------------------------------------ gather_rows / scatter_rows */
/* gather: y[i, :] = x[idx[i], :] (negative index writes zeros).
 * scatter: x[idx[i], :] = v[i, :] (negative index skips; distinct indices by contract). */
static int gather_scatter_rows(const RadArgs* a, bool scatter) {
    if (!rad_args_have(a, 3)) return RAD_E_INVAL;
    const RadTensor *src = &a->t[0], *idx = &a->t[1], *dst = &a->t[2];
    const RadTensor *ref = scatter ? src : dst, *tab = scatter ? dst : src;
    const int64_t n = p_int(a, "n", ref->rank >= 1 ? ref->shape[ref->rank - 1] : 0);
    if (n <= 0) return RAD_E_SHAPE;
    const int64_t M = rows_of(ref, n), tab_rows = rows_of(tab, n);
    if (M <= 0 || tab_rows <= 0 || numel(idx) < M) return RAD_E_SHAPE;

    for (int64_t m = 0; m < M; ++m)
        if (ldi(idx, offlin(idx, m)) >= tab_rows) return RAD_E_INVAL;

    /* Matching whole-byte dtypes copy rows bytewise; a sub-byte row can start mid-byte. */
    const bool same = src->dtype == dst->dtype && dense_row(src) && dense_row(dst) &&
                      rad_dtype_bits(src->dtype) % 8 == 0;
    const size_t rowb = same ? (size_t)((rad_dtype_bits(src->dtype) * n) / 8) : 0;

    auto step = [&](int64_t m) {
        const int64_t r = ldi(idx, offlin(idx, m));
        if (r < 0) {
            if (!scatter) {
                const int64_t yb = rowoff(dst, m, n), ys = laststride(dst);
                if (same) std::memset((void*)byte_at(dst->data, dst->dtype, yb), 0, rowb);
                else for (int64_t i = 0; i < n; ++i) stt(dst, yb + i * ys, 0.0f);
            }
            return;
        }
        const int64_t sb = rowoff(src, scatter ? m : r, n);
        const int64_t db = rowoff(dst, scatter ? r : m, n);
        if (same) {
            std::memcpy((void*)byte_at(dst->data, dst->dtype, db),
                        byte_at(src->data, src->dtype, sb), rowb);
        } else {
            float* s = scratch_f32((size_t)n);
            out_row(dst, db, n, in_row(src, sb, n, s));
        }
    };
    if (scatter) {
        for (int64_t m = 0; m < M; ++m) step(m);
    } else {
        AVX_PARALLEL_FOR_IF(M * n >= AVX_PAR_MIN)
        for (int64_t m = 0; m < M; ++m) step(m);
    }
    return RAD_OK;
}

AVX_KERNEL(gather_rows)  { return gather_scatter_rows(a, false); }
AVX_KERNEL(scatter_rows) { return gather_scatter_rows(a, true); }

/* ------------------------------------------------------------------ cast */
/* Reads the tensors' own dtypes. `from`/`to` exist in the schema for the selector; a mismatch with
 * the tensors is a caller bug (as in libref).
 *
 * Integer-to-integer casts take an integer path, so token ids and block indices above 2^24 are not
 * rounded through f32. */
AVX_KERNEL(cast) {
    if (!rad_args_have(a, 2)) return RAD_E_INVAL;
    const RadTensor *x = &a->t[0], *y = &a->t[1];
    const int64_t nel = numel(y);
    if (nel <= 0 || numel(x) < nel) return RAD_E_SHAPE;

    const bool int_pair = (x->dtype == RAD_I32 || x->dtype == RAD_I64 || x->dtype == RAD_U32 ||
                           x->dtype == RAD_I16) &&
                          (y->dtype == RAD_I32 || y->dtype == RAD_I64 || y->dtype == RAD_U32 ||
                           y->dtype == RAD_I16);
    if (int_pair || !rad_tensor_is_contiguous(x) || !rad_tensor_is_contiguous(y)) {
        AVX_PARALLEL_FOR_IF(nel >= AVX_PAR_MIN)
        for (int64_t i = 0; i < nel; ++i) {
            if (int_pair) st_int_dt(y->dtype, y->data, offlin(y, i),
                                    ld_int_dt(x->dtype, x->data, offlin(x, i)));
            else          stt(y, offlin(y, i), ldt(x, offlin(x, i)));
        }
        return RAD_OK;
    }

    const int64_t TILE = 8192;
    const int64_t ntile = (nel + TILE - 1) / TILE;
    AVX_PARALLEL_FOR_IF(nel >= AVX_PAR_MIN)
    for (int64_t t = 0; t < ntile; ++t) {
        const int64_t off = t * TILE;
        const int64_t m = (nel - off) < TILE ? (nel - off) : TILE;
        float* s = scratch_f32((size_t)TILE);
        out_row(y, off, m, in_row(x, off, m, s));
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ softmax */
/* Max-subtracted softmax in f32 over the last n elements of a row. The max subtraction is needed
 * (a 60-nat logit range overflows) and every kernel this is checked against does it.
 *
 * As in libref, the exponentials are rounded through y's dtype before the 1/sum multiply, so a
 * bf16 output has two roundings; done here in a scratch buffer instead of through `y`. */
AVX_KERNEL(softmax) {
    if (!rad_args_have(a, 2)) return RAD_E_INVAL;
    const RadTensor *x = &a->t[0], *y = &a->t[1];
    const int64_t n = p_int(a, "n", numel(y));
    if (n <= 0) return RAD_E_SHAPE;
    const int64_t rows = rows_of(y, n);
    if (rows <= 0 || numel(x) < rows * n) return RAD_E_SHAPE;

    AVX_PARALLEL_FOR_IF(rows * n >= AVX_PAR_MIN)
    for (int64_t r = 0; r < rows; ++r) {
        float* s  = scratch_f32((size_t)n);
        float* e  = scratch_f32_b((size_t)n);
        const float* v = in_row(x, rowoff(x, r, n), n, s);
        const float mx = row_max(v, n);

        if (mx == -INFINITY) {
            bool has_nan = false;
            for (int64_t i = 0; i < n; ++i)
                if (std::isnan(v[i])) { has_nan = true; break; }
            if (has_nan) {
                for (int64_t i = 0; i < n; ++i) e[i] = NAN;
            } else {
                std::memset(e, 0, (size_t)n * sizeof(float));
            }
            out_row(y, rowoff(y, r, n), n, e);
            continue;
        }
        if (std::isinf(mx)) {
            float sum = 0.0f;
            for (int64_t i = 0; i < n; ++i) {
                e[i] = std::isnan(v[i]) ? v[i] : (v[i] == mx ? 1.0f : 0.0f);
                sum += e[i];
            }
            const float inv_s = sum == 0.0f ? 0.0f : 1.0f / sum;
            for (int64_t i = 0; i < n; ++i) e[i] *= inv_s;
            out_row(y, rowoff(y, r, n), n, e);
            continue;
        }
        const vf vmx = vf_set1(mx);
        vf acc = vf_zero();
        int64_t i = 0;
        for (; i + VF_N <= n; i += VF_N) {
            vf t = vf_exp(vf_sub(vf_loadu(v + i), vmx));
            vf_storeu(e + i, t);
            acc = vf_add(acc, t);
        }
        float sum = vf_hsum(acc);
        for (; i < n; ++i) { e[i] = sc_exp(v[i] - mx); sum += e[i]; }

        const float inv_s = sum == 0.0f ? 0.0f : 1.0f / sum;
        const vf inv = vf_set1(inv_s);
        i = 0;
        for (; i + VF_N <= n; i += VF_N) vf_storeu(e + i, vf_mul(vf_loadu(e + i), inv));
        for (; i < n; ++i) e[i] *= inv_s;
        out_row(y, rowoff(y, r, n), n, e);
    }
    return RAD_OK;
}
