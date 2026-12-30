/* avx_norm.cpp -- rmsnorm, rmsnorm_add, layernorm and the vision position-table adds.
 *
 * Each norm is a reduction followed by a scale, so two passes over the row. The row is converted
 * to f32 scratch once and both passes read the scratch (libref converts per element, three times
 * per element in rmsnorm_add).
 *
 * The reduction is `row_sumsq` (avx_support.cpp), a four-accumulator vector tree. It does not sum
 * in libref's ascending-index order, which is why the bf16 tolerance for a norm is 4e-3, not 0.
 *
 * Rounding contracts:
 *   `wadd` is GemmaRMSNorm's `1 +`, added in f32 after the weight is widened, never to the stored
 *   bf16 gain (Qwen3.5, Qwen3-Next and Gemma store a zero-centred gain; `1 + w` in bf16 loses 0.3%
 *   per channel). libr4d's fused norms do the same.
 *
 *   `rmsnorm_add` takes the variance from the unrounded f32 sum but multiplies the sum after it is
 *   narrowed into residual_out, as vLLM's fused_add_rms_norm does. Keeping f32 throughout would
 *   disagree with every fused kernel this is checked against.
 */
#include "avx_vec.h"
#include "avx_common.h"

#include <vector>

using namespace avx;

/* Widen the gain once per launch, not once per row, into a caller buffer built before the
 * parallel region and shared by all threads. `wadd` is folded in here, once per gain element. */
static void widen_gain(const RadTensor* w, int64_t n, float wadd, float* out) {
    const int64_t ws = laststride(w);
    if (ws == 1) {
        row_to_f32(w->dtype, w->data, out, n);
    } else {
        for (int64_t i = 0; i < n; ++i) out[i] = ldt(w, i * ws);
    }
    if (wadd != 0.0f) {
        const vf va = vf_set1(wadd);
        int64_t i = 0;
        for (; i + VF_N <= n; i += VF_N) vf_storeu(out + i, vf_add(vf_loadu(out + i), va));
        for (; i < n; ++i) out[i] += wadd;
    }
}

/* ------------------------------------------------------------------ rmsnorm / rmsnorm_p */
static int rms_rows(const RadTensor* x, const RadTensor* w, const RadTensor* y, int64_t n,
                    float eps, float wadd, float mult) {
    if (n <= 0) return RAD_E_SHAPE;
    const int64_t rows = rows_of(x, n);
    if (rows <= 0 || numel(y) < rows * n || (w && numel(w) < n)) return RAD_E_SHAPE;

    float* gain = nullptr;
    if (w || mult != 1.0f) {
        gain = (float*)scratch_raw((size_t)n * sizeof(float));
        if (w) widen_gain(w, n, wadd, gain);
        else   for (int64_t i = 0; i < n; ++i) gain[i] = 1.0f;
        if (mult != 1.0f)
            for (int64_t i = 0; i < n; ++i) gain[i] *= mult;
    }

    AVX_PARALLEL_FOR_IF(rows * n >= AVX_PAR_MIN)
    for (int64_t r = 0; r < rows; ++r) {
        float* sx = scratch_f32((size_t)n);
        float* sy = scratch_f32_b((size_t)n);
        const float* v = in_row(x, rowoff(x, r, n), n, sx);
        const float ss = row_sumsq(v, n);
        const float s = 1.0f / std::sqrt(ss / (float)n + eps);
        const vf vs = vf_set1(s);
        int64_t i = 0;
        if (gain) {
            for (; i + VF_N <= n; i += VF_N)
                vf_storeu(sy + i, vf_mul(vf_mul(vf_loadu(v + i), vs), vf_loadu(gain + i)));
            for (; i < n; ++i) sy[i] = v[i] * s * gain[i];
        } else {
            for (; i + VF_N <= n; i += VF_N)
                vf_storeu(sy + i, vf_mul(vf_loadu(v + i), vs));
            for (; i < n; ++i) sy[i] = v[i] * s;
        }
        out_row(y, rowoff(y, r, n), n, sy);
    }
    return RAD_OK;
}

AVX_KERNEL(rmsnorm) {
    if (!a || !a->t || a->n_t < 3 || !a->t[0].data || !a->t[2].data) return RAD_E_INVAL;
    const RadTensor* w = a->t[1].data ? &a->t[1] : nullptr;
    const float wadd = p_f32(a, "wadd", 0.0f);
    if (!w && wadd != 0.0f) return RAD_E_INVAL;
    return rms_rows(&a->t[0], w, &a->t[2], p_int(a, "n", w && w->rank ? w->shape[w->rank - 1] : 0),
                    p_f32(a, "eps", 1e-6f), wadd, p_f32(a, "mult", 1.0f));
}

AVX_KERNEL(rmsnorm_p) {
    if (!rad_args_have(a, 2)) return RAD_E_INVAL;
    return rms_rows(&a->t[0], nullptr, &a->t[1], p_int(a, "n", 0),
                    p_f32(a, "eps", 1e-6f), 0.0f, 1.0f);
}

/* ------------------------------------------------------------------ rmsnorm_add */
/* residual_out = x + residual;  y = rmsnorm(residual_out) * (w + wadd), with the variance from the
 * unrounded sum and the multiply from the narrowed one. */
AVX_KERNEL(rmsnorm_add) {
    if (!rad_args_have(a, 5)) return RAD_E_INVAL;
    const RadTensor *x = &a->t[0], *res = &a->t[1], *w = &a->t[2], *y = &a->t[3], *ro = &a->t[4];
    const int64_t n = p_int(a, "n", w->rank ? w->shape[w->rank - 1] : 0);
    const float eps  = p_f32(a, "eps", 1e-6f);
    const float wadd = p_f32(a, "wadd", 0.0f);
    if (n <= 0) return RAD_E_SHAPE;
    const int64_t rows = rows_of(x, n);
    if (rows <= 0 || numel(y) < rows * n || numel(ro) < rows * n ||
        numel(res) < rows * n || numel(w) < n) return RAD_E_SHAPE;

    float* gain = (float*)scratch_raw((size_t)n * sizeof(float));
    widen_gain(w, n, wadd, gain);
    const uint32_t ro_dt = ro->dtype;
    const size_t sr_n = (size_t)n * (rad_dtype_bits(ro_dt) > 32 ? 2u : 1u);

    AVX_PARALLEL_FOR_IF(rows * n >= AVX_PAR_MIN)
    for (int64_t r = 0; r < rows; ++r) {
        float* sx = scratch_f32((size_t)n);
        float* sr = scratch_f32_b(sr_n);
        float* sm = scratch_f32_c((size_t)n);
        const float* xv = in_row(x,   rowoff(x, r, n),   n, sx);
        const float* rv = in_row(res, rowoff(res, r, n), n, sr);

        vf acc0 = vf_zero(), acc1 = vf_zero();
        int64_t i = 0;
        for (; i + 2 * VF_N <= n; i += 2 * VF_N) {
            vf s0 = vf_add(vf_loadu(xv + i), vf_loadu(rv + i));
            vf s1 = vf_add(vf_loadu(xv + i + VF_N), vf_loadu(rv + i + VF_N));
            vf_storeu(sm + i, s0);
            vf_storeu(sm + i + VF_N, s1);
            acc0 = vf_fma(s0, s0, acc0);
            acc1 = vf_fma(s1, s1, acc1);
        }
        float ss = vf_hsum(vf_add(acc0, acc1));
        for (; i < n; ++i) { float v = xv[i] + rv[i]; sm[i] = v; ss += v * v; }

        /* The residual is written from the unrounded sum... */
        out_row(ro, rowoff(ro, r, n), n, sm);
        const float s = 1.0f / std::sqrt(ss / (float)n + eps);

        /* ...and narrowed for the multiply by a round trip through `sr`, rather than re-reading
         * the operand. `sr` is the only free buffer: `gain` lives in the launching thread's
         * scratch_raw arena, and another scratch_raw call inside the parallel region could
         * reallocate it under the other threads. `sr` is sized for `ro_dt` (8n bytes for 64-bit
         * dtypes, 4n otherwise), and `rv` (possibly `sr`) is dead once the sum is formed. */
        if (ro_dt != RAD_F32) {
            row_from_f32(ro_dt, sm, sr, n);
            row_to_f32(ro_dt, sr, sm, n);
        }

        const vf vs = vf_set1(s);
        i = 0;
        for (; i + VF_N <= n; i += VF_N)
            vf_storeu(sm + i, vf_mul(vf_mul(vf_loadu(sm + i), vs), vf_loadu(gain + i)));
        for (; i < n; ++i) sm[i] = sm[i] * s * gain[i];
        out_row(y, rowoff(y, r, n), n, sm);
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ layernorm */
/* y = (x - mean) * rsqrt(var + eps) * w + b, with the biased variance (divide by n). `b` is
 * optional: a model without a bias passes a null operand. */
AVX_KERNEL(layernorm) {
    if (!a || !a->t || a->n_t < 4 || !a->t[0].data || !a->t[1].data || !a->t[3].data)
        return RAD_E_INVAL;
    const RadTensor *x = &a->t[0], *w = &a->t[1], *y = &a->t[3];
    const RadTensor* b = rad_arg_in(a, 2);
    const int64_t n = p_int(a, "n", w->rank ? w->shape[w->rank - 1] : 0);
    const float eps = p_f32(a, "eps", 1e-5f);
    if (n <= 0) return RAD_E_SHAPE;
    const int64_t rows = rows_of(x, n);
    if (rows <= 0 || numel(y) < rows * n || numel(w) < n) return RAD_E_SHAPE;
    if (b && numel(b) < n) return RAD_E_SHAPE;

    /* Gain and bias are widened once, into one allocation: a second scratch_raw call may
     * reallocate and invalidate the first pointer. */
    float* gb = (float*)scratch_raw((size_t)(2 * n) * sizeof(float));
    float* gain = gb;
    float* bias = gb + n;
    widen_gain(w, n, 0.0f, gain);
    if (b) widen_gain(b, n, 0.0f, bias);
    const bool has_b = b != nullptr;

    AVX_PARALLEL_FOR_IF(rows * n >= AVX_PAR_MIN)
    for (int64_t r = 0; r < rows; ++r) {
        float* sx = scratch_f32((size_t)n);
        float* sy = scratch_f32_b((size_t)n);
        const float* v = in_row(x, rowoff(x, r, n), n, sx);

        /* Two passes (mean, then squared deviations), as in libref. The one-pass E[x^2] - E[x]^2
         * cancels catastrophically when the mean is large relative to the spread, as in a
         * post-attention residual; the extra pass reads a row already in L1. */
        const float mean = row_sum(v, n) / (float)n;
        const vf vm = vf_set1(mean);
        vf acc = vf_zero();
        int64_t i = 0;
        for (; i + VF_N <= n; i += VF_N) {
            vf d = vf_sub(vf_loadu(v + i), vm);
            acc = vf_fma(d, d, acc);
        }
        float ss = vf_hsum(acc);
        for (; i < n; ++i) { float d = v[i] - mean; ss += d * d; }

        const float s = 1.0f / std::sqrt(ss / (float)n + eps);
        const vf vs = vf_set1(s);
        i = 0;
        for (; i + VF_N <= n; i += VF_N) {
            vf t = vf_mul(vf_mul(vf_sub(vf_loadu(v + i), vm), vs), vf_loadu(gain + i));
            if (has_b) t = vf_add(t, vf_loadu(bias + i));
            vf_storeu(sy + i, t);
        }
        for (; i < n; ++i) {
            float t = (v[i] - mean) * s * gain[i];
            if (has_b) t += bias[i];
            sy[i] = t;
        }
        out_row(y, rowoff(y, r, n), n, sy);
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ grid_embed */
/* `v` rounded to an activation dtype (f32, bf16 or f16), as the position term is stored. */
static inline float round_act(uint32_t dt, float v) {
    if (dt == RAD_BF16) return rad_bf16_to_f32(rad_f32_to_bf16(v));
    if (dt == RAD_F16)  return rad_f16_to_f32(rad_f32_to_f16(v));
    return v;
}

struct GridEmbedCtx {
    const RadTensor *x, *tab, *crd;
    int64_t n, side, rows, cs, ms, ts;
};

static int grid_embed_init(const RadArgs* a, GridEmbedCtx* c) {
    if (!rad_args_have(a, 3)) return RAD_E_INVAL;
    c->x = &a->t[0];
    c->tab = &a->t[1];
    c->crd = &a->t[2];
    c->n = p_int(a, "n", c->tab->rank ? c->tab->shape[c->tab->rank - 1] : 0);
    c->side = p_int(a, "side", 0);
    if (c->n <= 0 || c->side <= 0 || numel(c->tab) < c->side * c->side * c->n) return RAD_E_SHAPE;
    c->rows = rows_of(c->x, c->n);
    if (c->rows <= 0 || c->crd->rank != 2 || c->crd->shape[0] < 4 || c->crd->shape[1] < c->rows)
        return RAD_E_SHAPE;
    c->cs = c->crd->stride[0];
    c->ms = c->crd->stride[1];
    c->ts = laststride(c->tab);
    return RAD_OK;
}

static inline void grid_load_crd(const GridEmbedCtx& c, int64_t r, int64_t g[4]) {
    for (int k = 0; k < 4; ++k) g[k] = ldi(c.crd, k * c.cs + r * c.ms);
}

/* Adds a learned side x side position table, resampled bilinearly to each row's grid.
 * `pad == false`: corners aligned, edge taps clamped (grid_embed).
 * `pad == true`: half-pixel-centre resample with padding_mode="zeros" (grid_embed_pad).
 * Matches libref operation for operation: four taps summed in f32 in the same order, rounded to
 * x's dtype, then added and rounded again. */
static int grid_embed_2x2(const RadArgs* a, bool pad) {
    GridEmbedCtx c;
    if (int rc = grid_embed_init(a, &c)) return rc;

    AVX_PARALLEL_FOR_IF(c.rows * c.n >= AVX_PAR_MIN)
    for (int64_t r = 0; r < c.rows; ++r) {
        int64_t g[4], th[2], tw[2];
        float wh[2], ww[2];
        grid_load_crd(c, r, g);
        auto axis = [&](int64_t idx, int64_t size, int64_t* t, float* w) {
            float src;
            if (pad) {
                if (size < 1) size = 1;
                src = (float)c.side / (float)size * ((float)idx + 0.5f) - 0.5f;
            } else {
                src = (float)idx * (float)(c.side - 1) / (float)(size - 1 > 1 ? size - 1 : 1);
            }
            const float fl = std::floor(src);
            for (int k = 0; k < 2; ++k) {
                const int64_t raw = (int64_t)fl + k;
                t[k] = raw < 0 ? 0 : (raw > c.side - 1 ? c.side - 1 : raw);
                const float d = std::fabs(src - fl - (float)k);
                const float u = 1.0f - d > 0.0f ? 1.0f - d : 0.0f;
                w[k] = (!pad || (raw >= 0 && raw <= c.side - 1)) ? u : 0.0f;
            }
        };
        axis(g[0], g[2], th, wh);
        axis(g[1], g[3], tw, ww);
        const int64_t xb = rowoff(c.x, r, c.n), xs = laststride(c.x);
        for (int64_t i = 0; i < c.n; ++i) {
            float acc = 0.0f;
            for (int ki = 0; ki < 2; ++ki)
                for (int kj = 0; kj < 2; ++kj)
                    acc += ldt(c.tab, rowoff(c.tab, th[ki] * c.side + tw[kj], c.n) + i * c.ts) *
                           (wh[ki] * ww[kj]);
            const float pe = round_act(c.x->dtype, acc);
            stt(c.x, xb + i * xs, ldt(c.x, xb + i * xs) + pe);
        }
    }
    return RAD_OK;
}

AVX_KERNEL(grid_embed) { return grid_embed_2x2(a, false); }

AVX_KERNEL(grid_embed_pad) { return grid_embed_2x2(a, true); }

/* ------------------------------------------------------------------ window_order */
/* The window-attention permutation of one pass from the coordinate planes alone (libref's
 * window_order operation). One thread does the whole pass: the slot of each patch follows from
 * its window's base, computed as a prefix over windows, so the work is two linear walks over P --
 * nothing to vectorise, and off the step path. */
AVX_KERNEL(window_order) {
    if (!a || !a->t || a->n_t < 6) return RAD_E_INVAL;
    const RadTensor* crd = &a->t[0];
    const RadTensor* cu = a->t[1].data ? &a->t[1] : nullptr;
    RadTensor *idx = const_cast<RadTensor*>(&a->t[2]), *inv = const_cast<RadTensor*>(&a->t[3]),
              *pos = const_cast<RadTensor*>(&a->t[4]), *cuw = const_cast<RadTensor*>(&a->t[5]);
    if (!crd->data || !idx->data || !inv->data || !pos->data || !cuw->data) return RAD_E_INVAL;
    const int64_t capacity = p_int(a, "M", 0);
    const int64_t win = p_int(a, "window", 0);
    if (capacity <= 0 || crd->rank != 2 || crd->shape[0] < 4 || crd->shape[1] <= 0)
        return RAD_E_SHAPE;
    // The encoder narrows the pass and exposes only n_windows + 1 boundaries.
    const int64_t M = std::min<int64_t>(capacity, crd->shape[1]);
    const int64_t limit = std::min<int64_t>(numel(cuw), M + 1);
    const int64_t P = crd->shape[1];
    const int64_t cu_len = cu ? numel(cu) : 2;
    // A [2, patches] view retains the encoder arena's full plane pitch.
    // RoPE reads the second component at that pitch, including on short passes.
    const int64_t pitch = pos->rank == 2 ? pos->stride[0] : P;
    if (pos->rank == 2) {
        if (pos->shape[0] < 2 || pos->shape[1] < P || pos->stride[1] != 1 || pitch < P)
            return RAD_E_SHAPE;
    } else if (pos->rank != 1 || pos->stride[0] != 1 || numel(pos) < 2 * P) {
        return RAD_E_SHAPE;
    }
    if ((cu && cu_len < 2) || numel(idx) < P || numel(inv) < P || numel(pos) < 2 * P ||
        limit < 2)
        return RAD_E_SHAPE;
    const int64_t cs = crd->stride[0], ms = crd->stride[1];
    auto gx = [&](int c, int64_t p) { return ldi(crd, (int64_t)c * cs + p * ms); };
    auto cu_val = [&](int64_t i) -> int64_t {
        return cu ? ldi(cu, offlin(cu, i)) : (i == 0 ? 0 : M);
    };
    auto sti_lin = [](const RadTensor* t, int64_t i, int64_t v) {
        st_int_dt(t->dtype, t->data, offlin(t, i), v);
    };
    auto sti_pos = [](const RadTensor* t, int64_t i, int64_t v) {
        st_int_dt(t->dtype, t->data, i, v);
    };
    if (idx->dtype != RAD_I32 || inv->dtype != RAD_I32 || pos->dtype != RAD_I32 ||
        cuw->dtype != RAD_I32)
        return RAD_E_DTYPE;

    auto identity = [&]() {
        for (int64_t p = 0; p < P; ++p) {
            sti_lin(idx, p, p);
            sti_lin(inv, p, p);
            if (p < M) {
                sti_pos(pos, p, gx(1, p) + 1);
                sti_pos(pos, pitch + p, gx(0, p) + 1);
            } else {
                sti_pos(pos, p, 1);
                sti_pos(pos, pitch + p, 1);
            }
        }
        int64_t last = 0;
        const int64_t k = cu_len < M + 1 ? cu_len : M + 1;
        for (int64_t i = 0; i < k; ++i) {
            last = cu_val(i);
            sti_lin(cuw, i, last);
        }
        for (int64_t i = k; i < limit; ++i) sti_lin(cuw, i, last);
    };
    if (win <= 0) {
        if (limit < std::min<int64_t>(cu_len, M + 1)) return RAD_E_SHAPE;
        identity();
        return RAD_OK;
    }

    std::vector<int64_t> seg((size_t)M, -1), seg_nw, seg_gh, seg_gw, seg_first_win;
    std::vector<int64_t> wbase((size_t)M);
    int64_t nwin = 0, slot = 0;
    const int64_t S = cu_len - 1;
    for (int64_t s = 0; s < S; ++s) {
        const int64_t start = cu_val(s);
        if (start >= M) break;
        int64_t end = cu_val(s + 1);
        if (start < 0 || end < start) return RAD_E_SHAPE;
        if (end > M) end = M;
        if (start == end) continue;
        const int64_t gh = gx(2, start);
        const int64_t gw = gx(3, start);
        if (gh <= 0 || gw <= 0) return RAD_E_SHAPE;
        const int64_t nh = (gh + win - 1) / win, nw = (gw + win - 1) / win;
        const int64_t sid = (int64_t)seg_first_win.size();
        seg_first_win.push_back(nwin);
        seg_nw.push_back(nw);
        seg_gh.push_back(gh);
        seg_gw.push_back(gw);
        for (int64_t p = start; p < end; ++p) seg[(size_t)p] = sid;
        for (int64_t wr = 0; wr < nh; ++wr)
            for (int64_t wc = 0; wc < nw; ++wc) {
                if (nwin + 1 >= limit) return RAD_E_SHAPE;
                const int64_t rows_in = std::min(win, gh - wr * win);
                const int64_t cols_in = std::min(win, gw - wc * win);
                wbase[(size_t)nwin] = slot;
                ++nwin;
                slot += rows_in * cols_in;
            }
    }
    std::vector<int64_t> at_of((size_t)M, -1);
    for (int64_t p = 0; p < M; ++p) {
        const int64_t sid = seg[(size_t)p];
        if (sid < 0) return RAD_E_SHAPE;
        const int64_t r = gx(0, p), c = gx(1, p), gw = gx(3, p);
        if (r < 0 || r >= seg_gh[(size_t)sid] || c < 0 || c >= seg_gw[(size_t)sid] || gw <= 0)
            return RAD_E_SHAPE;
        const int64_t wr = r / win, wc = c / win;
        const int64_t cols_in = std::min(win, gw - wc * win);
        const int64_t wid = seg_first_win[(size_t)sid] + wr * seg_nw[(size_t)sid] + wc;
        if (wid < 0 || wid >= nwin || cols_in <= 0) return RAD_E_SHAPE;
        const int64_t at = wbase[(size_t)wid] + (r - wr * win) * cols_in + (c - wc * win);
        if (at < 0 || at >= M) return RAD_E_SHAPE;
        at_of[(size_t)p] = at;
    }

    for (int64_t w = 0; w < nwin; ++w) sti_lin(cuw, w, wbase[(size_t)w]);
    sti_lin(cuw, nwin, slot);
    for (int64_t i = nwin + 1; i < limit; ++i) sti_lin(cuw, i, slot);
    for (int64_t p = 0; p < P; ++p) {
        if (p >= M) {
            sti_lin(idx, p, p);
            sti_lin(inv, p, p);
            sti_pos(pos, p, 1);
            sti_pos(pos, pitch + p, 1);
            continue;
        }
        const int64_t at = at_of[(size_t)p];
        const int64_t r = gx(0, p), c = gx(1, p);
        sti_lin(idx, at, p);
        sti_lin(inv, p, at);
        sti_pos(pos, at, c + 1);
        sti_pos(pos, pitch + at, r + 1);
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ grid_embed_aa */
/* Adds the table resampled as torch's F.interpolate(bilinear, align_corners=False,
 * antialias=True) does (SigLIP2's position embedding); matches libref's grid_embed_aa. Per axis: a
 * triangle filter on half-pixel centres, widened by the scale when shrinking, with the in-table
 * taps normalised. Rows are summed first in f32 and rounded once before the add. Out-of-grid
 * coordinates are clamped. */
static void aa_taps(int64_t at, int64_t size, int64_t side, float* w, int64_t* lo, int64_t* cnt) {
    if (size < 1) size = 1;
    at = at < 0 ? 0 : (at >= size ? size - 1 : at);
    const float scale = (float)side / (float)size;
    const float support = scale > 1.0f ? scale : 1.0f, inv = 1.0f / support;
    const float center = scale * ((float)at + 0.5f);
    int64_t a = (int64_t)(center - support + 0.5f), b = (int64_t)(center + support + 0.5f);
    if (a < 0) a = 0;
    if (b > side) b = side;
    float total = 0.0f;
    for (int64_t j = a; j < b; ++j) {
        const float d = std::fabs(((float)j - center + 0.5f) * inv);
        w[j - a] = d < 1.0f ? 1.0f - d : 0.0f;
        total += w[j - a];
    }
    for (int64_t j = a; j < b; ++j) w[j - a] = total != 0.0f ? w[j - a] / total : 0.0f;
    *lo = a;
    *cnt = b > a ? b - a : 0;
}

AVX_KERNEL(grid_embed_aa) {
    GridEmbedCtx c;
    if (int rc = grid_embed_init(a, &c)) return rc;

    AVX_PARALLEL_FOR_IF(c.rows * c.n >= AVX_PAR_MIN)
    for (int64_t r = 0; r < c.rows; ++r) {
        int64_t g[4];
        grid_load_crd(c, r, g);
        float* wh = scratch_f32((size_t)(2 * c.side));
        float* ww = wh + c.side;
        int64_t h0 = 0, nh = 0, w0 = 0, nw = 0;
        aa_taps(g[0], g[2], c.side, wh, &h0, &nh);
        aa_taps(g[1], g[3], c.side, ww, &w0, &nw);
        const int64_t xb = rowoff(c.x, r, c.n), xs = laststride(c.x);
        for (int64_t i = 0; i < c.n; ++i) {
            float acc = 0.0f;
            for (int64_t y = 0; y < nh; ++y) {
                float row = 0.0f;
                for (int64_t k = 0; k < nw; ++k)
                    row += ldt(c.tab, rowoff(c.tab, (h0 + y) * c.side + w0 + k, c.n) + i * c.ts) *
                           ww[k];
                acc += row * wh[y];
            }
            const float pe = round_act(c.x->dtype, acc);
            stt(c.x, xb + i * xs, ldt(c.x, xb + i * xs) + pe);
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ grid_embed_cpe */
/* Adds the table resampled as torch's F.interpolate(bilinear, align_corners=False) does without
 * antialias, onto a square of the grid's larger side and cropped to the grid (RADIO's cropped
 * position embedding); matches libref's grid_embed_cpe operation for operation. */
static void cpe_taps(int64_t at, int64_t d, int64_t side, int64_t t[2], float w[2]) {
    if (d < 1) d = 1;
    at = at < 0 ? 0 : (at >= d ? d - 1 : at);
    float src = (float)side / (float)d * ((float)at + 0.5f) - 0.5f;
    if (src < 0.0f) src = 0.0f;
    int64_t i0 = (int64_t)src;
    if (i0 > side - 1) i0 = side - 1;
    t[0] = i0;
    t[1] = i0 < side - 1 ? i0 + 1 : i0;
    w[1] = src - (float)i0;
    w[0] = 1.0f - w[1];
}

/* grid_embed_cpe and grid_embed_hw differ only in each axis's target: the square of the grid's
 * larger side (cropped), or the grid's own height and width. */
static int grid_embed_bilinear(const RadArgs* a, bool square) {
    GridEmbedCtx c;
    if (int rc = grid_embed_init(a, &c)) return rc;

    /* The prefix rows, when n_prefix names some; without it the operand is not read. */
    const int64_t npre = p_int(a, "n_prefix", 0);
    const RadTensor* pre = npre > 0 && a->n_t > 3 && a->t[3].data ? &a->t[3] : nullptr;
    if (npre > 0 && (!pre || numel(pre) < npre * c.n)) return RAD_E_SHAPE;

    AVX_PARALLEL_FOR_IF(c.rows * c.n >= AVX_PAR_MIN)
    for (int64_t r = 0; r < c.rows; ++r) {
        int64_t g[4];
        grid_load_crd(c, r, g);
        const int64_t xb = rowoff(c.x, r, c.n), xs = laststride(c.x);
        if (g[0] < 0) {
            /* A row ahead of its segment's patches: the learned row its column names. */
            const int64_t k = g[1] < 0 ? 0 : (g[1] >= npre ? npre - 1 : g[1]);
            for (int64_t i = 0; npre > 0 && i < c.n; ++i) {
                const float pe = round_act(c.x->dtype,
                                           ldt(pre, rowoff(pre, k, c.n) + i * laststride(pre)));
                stt(c.x, xb + i * xs, ldt(c.x, xb + i * xs) + pe);
            }
            continue;
        }
        const int64_t d = g[2] > g[3] ? g[2] : g[3];
        int64_t th[2], tw[2];
        float wh[2], ww[2];
        cpe_taps(g[0], square ? d : g[2], c.side, th, wh);
        cpe_taps(g[1], square ? d : g[3], c.side, tw, ww);
        auto at = [&](int64_t y, int64_t col, int64_t i) {
            return ldt(c.tab, rowoff(c.tab, y * c.side + col, c.n) + i * c.ts);
        };
        for (int64_t i = 0; i < c.n; ++i) {
            const float r0 = ww[0] * at(th[0], tw[0], i) + ww[1] * at(th[0], tw[1], i);
            const float r1 = ww[0] * at(th[1], tw[0], i) + ww[1] * at(th[1], tw[1], i);
            const float pe = round_act(c.x->dtype, wh[0] * r0 + wh[1] * r1);
            stt(c.x, xb + i * xs, ldt(c.x, xb + i * xs) + pe);
        }
    }
    return RAD_OK;
}

AVX_KERNEL(grid_embed_cpe) { return grid_embed_bilinear(a, true); }

/* grid_embed_hw: each axis onto the grid's own extent (Inkling 2's position embedding). */
AVX_KERNEL(grid_embed_hw) { return grid_embed_bilinear(a, false); }

/* ------------------------------------------------------------------ grid_embed_sf */
static void sf_taps(int64_t at, int64_t size, int64_t side, double offset, int64_t t[2],
                    float w[2]) {
    if (size < 1) size = 1;
    at = at < 0 ? 0 : (at >= size ? size - 1 : at);
    const float inv = size == side ? 1.0f : (float)(1.0 / (((double)size + offset) / (double)side));
    float src = inv * ((float)at + 0.5f) - 0.5f;
    if (src < 0.0f) src = 0.0f;
    int64_t i0 = (int64_t)src;
    if (i0 > side - 1) i0 = side - 1;
    t[0] = i0;
    t[1] = i0 < side - 1 ? i0 + 1 : i0;
    float l = src - (float)i0;
    l = l < 0.0f ? 0.0f : (l > 1.0f ? 1.0f : l);
    w[1] = l;
    w[0] = 1.0f - l;
}

AVX_KERNEL(grid_embed_sf) {
    GridEmbedCtx c;
    if (int rc = grid_embed_init(a, &c)) return rc;
    const RadParam* po = p_find(a, "offset");
    const double offset = !po ? 0.0 : po->kind == RAD_P_F64 ? po->dval
                        : po->kind == RAD_P_INT ? (double)po->ival
                        : (po->kind == RAD_P_STR && po->sval) ? std::strtod(po->sval, nullptr)
                        : 0.0;
    if (!std::isfinite(offset) || offset <= -1.0) return RAD_E_INVAL;

    AVX_PARALLEL_FOR_IF(c.rows * c.n >= AVX_PAR_MIN)
    for (int64_t r = 0; r < c.rows; ++r) {
        int64_t g[4];
        grid_load_crd(c, r, g);
        int64_t th[2], tw[2];
        float wh[2], ww[2];
        sf_taps(g[0], g[2], c.side, offset, th, wh);
        sf_taps(g[1], g[3], c.side, offset, tw, ww);
        const int64_t xb = rowoff(c.x, r, c.n), xs = laststride(c.x);
        auto at = [&](int64_t y, int64_t col, int64_t i) {
            return ldt(c.tab, rowoff(c.tab, y * c.side + col, c.n) + i * c.ts);
        };
        for (int64_t i = 0; i < c.n; ++i) {
            const float r0 = ww[0] * at(th[0], tw[0], i) + ww[1] * at(th[0], tw[1], i);
            const float r1 = ww[0] * at(th[1], tw[0], i) + ww[1] * at(th[1], tw[1], i);
            const float pe = round_act(c.x->dtype, wh[0] * r0 + wh[1] * r1);
            stt(c.x, xb + i * xs, ldt(c.x, xb + i * xs) + pe);
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ posemb_resample */
/* The table resampled to a T_h x T_w grid as its own table (libref's posemb_resample), operation
 * for operation: per axis the coordinate S * (i + 0.5) / T - 0.5 clamped into [0, S - 1], taps
 * floor and the next clamped at S - 1, the four products summed in f32 in libref's order and
 * stored once. Scalar, one output row per grid cell, as the other resamples are. */
static void posemb_taps_avx(int64_t i, int64_t S, int64_t T, int64_t* lo, int64_t* hi,
                            float* frac) {
    const float c = (float)S * ((float)i + 0.5f) / (float)T - 0.5f;
    const float cc = c < 0.0f ? 0.0f : (c > (float)(S - 1) ? (float)(S - 1) : c);
    const int64_t f = (int64_t)std::floor(cc);
    *lo = f;
    *hi = f + 1 < S ? f + 1 : S - 1;
    *frac = cc - (float)f;
}

AVX_KERNEL(posemb_resample) {
    if (!rad_args_have(a, 2)) return RAD_E_INVAL;
    const RadTensor *tab = &a->t[0], *y = &a->t[1];
    const int64_t Sh = p_int(a, "S_h", 0), Sw = p_int(a, "S_w", 0);
    const int64_t Th = p_int(a, "T_h", 0), Tw = p_int(a, "T_w", 0);
    const int64_t n = p_int(a, "n", 0);
    if (Sh <= 0 || Sw <= 0 || Th < 1 || Tw < 1 || n <= 0) return RAD_E_SHAPE;
    if (tab->rank != 2 || tab->shape[0] != Sh * Sw || tab->shape[1] != n) return RAD_E_SHAPE;
    if (numel(y) < Th * Tw * n) return RAD_E_SHAPE;
    const int64_t ts = laststride(tab), ys = laststride(y), rows = Th * Tw;

    AVX_PARALLEL_FOR_IF(rows * n >= AVX_PAR_MIN)
    for (int64_t r = 0; r < rows; ++r) {
        int64_t h[2], w[2];
        float fh, fw;
        posemb_taps_avx(r / Tw, Sh, Th, &h[0], &h[1], &fh);
        posemb_taps_avx(r % Tw, Sw, Tw, &w[0], &w[1], &fw);
        const float wh[2] = { 1.0f - fh, fh }, ww[2] = { 1.0f - fw, fw };
        const int64_t yb = rowoff(y, r, n);
        for (int64_t i = 0; i < n; ++i) {
            float acc = 0.0f;
            for (int p = 0; p < 2; ++p)
                for (int q = 0; q < 2; ++q)
                    acc += ldt(tab, rowoff(tab, h[p] * Sw + w[q], n) + i * ts) * (wh[p] * ww[q]);
            stt(y, yb + i * ys, acc);
        }
    }
    return RAD_OK;
}

/* l2_clip: libref's ref_l2_clip. The group norm is taken in double, as libref takes it, before any
 * element of the group is stored, and each element is read before it is written, so y may alias
 * x. */
AVX_KERNEL(l2_clip) {
    if (!a || !a->t || a->n_t < 4 || !a->t[0].data || !a->t[3].data) return RAD_E_INVAL;
    const RadTensor *x = &a->t[0], *y = &a->t[3];
    const RadTensor* w = a->t[1].data ? &a->t[1] : nullptr;
    const RadTensor* pos = a->t[2].data ? &a->t[2] : nullptr;
    const int64_t n = p_int(a, "n", 0), g = p_int(a, "group", n);
    if (n <= 0 || g <= 0 || n % g != 0) return RAD_E_SHAPE;
    const float thr = p_f32(a, "threshold", 0.0f);
    const float flr = p_f32(a, "floor", 1.0f), alpha = p_f32(a, "alpha", 0.0f);
    if (!(thr > 0.0f) || !(flr > 0.0f)) return RAD_E_INVAL;
    const int64_t rows = rows_of(y, n);
    if (rows <= 0 || numel(x) < rows * n || numel(y) < rows * n) return RAD_E_SHAPE;
    if (w && numel(w) < n) return RAD_E_SHAPE;
    if (pos && numel(pos) < rows) return RAD_E_SHAPE;

    const int64_t xs = laststride(x), ys = laststride(y), ws = w ? laststride(w) : 0;
    AVX_PARALLEL_FOR_IF(rows * n >= AVX_PAR_MIN)
    for (int64_t r = 0; r < rows; ++r) {
        float tau = 1.0f;
        if (pos) {
            const double p = (double)ldi(pos, offlin(pos, r));
            tau = 1.0f + alpha * (float)std::log(std::fmax(1.0, (p + 1.0) / (double)flr));
        }
        const int64_t xb = rowoff(x, r, n), yb = rowoff(y, r, n);
        for (int64_t g0 = 0; g0 < n; g0 += g) {
            double ss = 0.0;
            for (int64_t i = g0; i < g0 + g; ++i) {
                const double v = (double)ldt(x, xb + i * xs) * (w ? (double)ldt(w, i * ws) : 1.0);
                ss += v * v;
            }
            const double f = std::fmin(1.0, (double)thr / (std::sqrt(ss) + 1e-6));
            for (int64_t i = g0; i < g0 + g; ++i) {
                const float v = ldt(x, xb + i * xs) * (w ? ldt(w, i * ws) : 1.0f);
                stt(y, yb + i * ys, (float)(v * f) * tau);
            }
        }
    }
    return RAD_OK;
}
