/* avx_hc.cpp -- the gated residual pair (hc_read / hc_write) and the MTP head's entry.
 *
 * Gated residual: Qwen4-Exp's replacement for pre-norm + residual add. The residual stream is `hc`
 * times the model width (hidden 2560 at hc 4 is a 10240-wide stream), entered as hc copies of the
 * embedding and collapsed once at the end. Each block reads a mix of the streams and writes its
 * output back into all of them; both the mix and the per-stream write gain are data-dependent.
 *
 *   hc_read    N       = grouped_rmsnorm(h)              one rsqrt per n-wide stream, one gain of
 *                                                        hc*n over all of them, `1 + w`
 *              g       = sigmoid(W_up @ silu(W_down @ N / hc))
 *              x       = mean_over_streams(g * N)
 *              inj[s]  = 2 * sigmoid(W_inj[s] . N / hc)
 *   hc_write   h[s]   += inj[s] * y
 *
 * Three independent facts any implementation must match (docs/OPS.md); each fails silently:
 *   - The write updates the unnormed `h`, not `N`. Writing into `N` re-normalises the residual at
 *     every connection and diverges within a few layers while still producing fluent text.
 *   - The mix is a mean over the hc dimension, not a sum.
 *   - Each gate argument has its own `/ hc` (before the silu and before the inject sigmoid).
 *
 * Rounding: the reference model's grouped norm returns `.type_as(x)`, so both matrix products and
 * the final multiply read a bf16 `N`. As in libref, N is rounded through h's dtype (per row here,
 * via the row converter); likewise the silu output, the sigmoid gate, and `x` before the optional
 * fp8 quantiser reads it back.
 *
 * hc_read runs as three parallel passes over the mixing matrices' rows, each row decoded in the
 * kernel (E4M3 codes times their scales, or a plain row widened) into the thread's own buffer and
 * met by every token row before the next: `down` [lowrank, hc*n] over its rows, then `up` [hc*n,
 * lowrank] over the n output columns (hc rows each). A decode step reads each matrix once, spread
 * over the team, and no widened copy of either is written. The token rows' norms, gates and mixes
 * live in one scratch_raw block between the passes, since a second scratch_raw call may
 * reallocate the first while workers read it.
 */
#include "avx_vec.h"
#include "avx_common.h"
#include "avx_planes.h"

#include <algorithm>
#include <cmath>
#include <vector>

using namespace avx;

#include "avx_had.h"

/* Row r of a weight plane `cols` wide as f32, addressed as libref does (rowoff / laststride) so
 * strided or rank-3 weights work. A joined plane (codes and a scale, avx_planes.h) decodes; `jr`
 * is its view. */
static void plane_row(const RadTensor* t, const avxp::ScaledRows* jr, int64_t r, int64_t cols,
                      float* dst) {
    if (jr) {
        scaled_row(*jr, r, cols, dst);
        return;
    }
    const int64_t st = laststride(t), b = rowoff(t, r, cols);
    if (st == 1) row_to_f32(t->dtype, byte_at(t->data, t->dtype, b), dst, cols);
    else for (int64_t i = 0; i < cols; ++i) dst[i] = ldt(t, b + i * st);
}


/* Advance `base` by `len` and align up to a 16-float (64-byte) boundary with overflow checks. */
static inline bool pad_ok(int64_t base, int64_t len, int64_t* out) {
    int64_t s = 0, p = 0;
    if (!add2_ok(base, len, &s) || !add2_ok(s, 15, &p)) return false;
    *out = p & ~(int64_t)15;
    return true;
}

/* Sum of squares in f64, unlike avx_norm.cpp's f32, matching libref's split: `rmsnorm` is checked
 * against fast kernels and accumulates in f32, while this norm is an internal step of a fused op.
 * Scalar: one reduction per stream, dominated by the two matrix products. */
static float rsqrt_meansq_f64(const float* v, int64_t n, float eps) {
    double ss = 0.0;
    for (int64_t i = 0; i < n; ++i) ss += (double)v[i] * (double)v[i];
    return 1.0f / std::sqrt((float)(ss / (double)n) + eps);
}

/* ------------------------------------------------------------------ hc_enter */
/* The wide stream's initial value: hc identical copies of the embedding, one launch per step. A
 * separate op because the embedding lookup's output width is n. The streams diverge at the first
 * connection, where each gets its own write gain. */
AVX_KERNEL(hc_enter) {
    if (!rad_args_have(a, 2)) return RAD_E_INVAL;
    const RadTensor* x = &a->t[0];
    const RadTensor* h = &a->t[1];
    const int64_t n = p_int(a, "n", 0);
    const int64_t hc = p_int(a, "hc", 0);
    int64_t hn = 0, total = 0;
    if (n <= 0 || hc <= 1 || !mul2_ok(hc, n, &hn)) return RAD_E_SHAPE;
    const int64_t rows = rows_of(x, n);
    if (rows <= 0 || !mul2_ok(rows, hn, &total) || numel(h) < total) return RAD_E_SHAPE;

    AVX_PARALLEL_FOR_IF(total >= AVX_PAR_MIN)
    for (int64_t r = 0; r < rows; ++r) {
        const int64_t xb = rowoff(x, r, n), hb = rowoff(h, r, hn);
        const int64_t hs = laststride(h);
        float* buf = scratch_f32((size_t)n);
        const float* v = in_row(x, xb, n, buf);
        /* One contiguous stream at a time (libref interleaves streams, writing at stride n). */
        if (hs == 1) for (int64_t c = 0; c < hc; ++c) out_row(h, hb + c * n, n, v);
        else for (int64_t c = 0; c < hc; ++c)
                 for (int64_t i = 0; i < n; ++i) stt(h, hb + (c * n + i) * hs, v[i]);
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ hc_read */
AVX_KERNEL(hc_read) {
    /* Not `rad_args_have(a, 6)`: operand 4 (the inject weight) is optional and absent on the
     * final mixer. Operands 0..3 and 5 are required. */
    if (a->n_t < 6) return RAD_E_INVAL;
    if (!rad_arg_in(a, 0) || !rad_arg_in(a, 1) || !rad_arg_in(a, 2) || !rad_arg_in(a, 3) ||
        !rad_arg_in(a, 5)) return RAD_E_INVAL;
    const RadTensor* h = &a->t[0];
    const RadTensor* w = &a->t[1];
    const RadTensor* down = &a->t[2];
    const RadTensor* up = &a->t[3];
    const RadTensor* injw = rad_arg_in(a, 4);      /* absent on the final mixer */
    const RadTensor* x = &a->t[5];
    const RadTensor* inj = rad_arg_in(a, 6);
    const RadTensor* q = rad_arg_in(a, 7);
    const RadTensor* s = rad_arg_in(a, 8);
    const RadTensor* rq = rad_arg_in(a, 9);     /* rotated form, for a w4a8h consumer */
    const RadTensor* rs = rad_arg_in(a, 10);

    const int64_t n = p_int(a, "n", 0);
    const int64_t hc = p_int(a, "hc", 0);
    const int64_t lr = p_int(a, "lowrank", 0);
    const float eps = p_f32(a, "eps", 1e-6f);
    const float wadd = p_f32(a, "wadd", 0.0f);
    int64_t hn = 0, rn = 0, rhn = 0, lrhn = 0, hclr = 0, rlr = 0;
    if (n <= 0 || hc <= 1 || lr <= 0 || !mul2_ok(hc, n, &hn) ||
        !mul2_ok(lr, hn, &lrhn) || !mul2_ok(hc, lr, &hclr))
        return RAD_E_SHAPE;

    const int64_t rows = rows_of(h, hn);
    if (rows <= 0 || !mul2_ok(rows, n, &rn) || !mul2_ok(rows, hn, &rhn) ||
        !mul2_ok(rows, lr, &rlr) || numel(x) < rn || numel(w) < hn)
        return RAD_E_SHAPE;
    /* Plain mixing matrices, or codes and a scale joined (`mix` e4m3), libref's reading: a plain
     * matrix's dtype is what its gate is narrowed to, a joined one's gates are narrowed to h's. */
    avxp::ScaledRows jd, ju;
    const bool jdown = avxp::is_joined(down), jup = avxp::is_joined(up);
    if (jdown) {
        if (const int st = avxp::scaled_rows(down, lr, hn, &jd); st != RAD_OK) return st;
    } else if (numel(down) < lrhn) {
        return RAD_E_SHAPE;
    }
    if (jup) {
        if (const int st = avxp::scaled_rows(up, hn, lr, &ju); st != RAD_OK) return st;
    } else if (numel(up) < lrhn) {
        return RAD_E_SHAPE;
    }
    const uint32_t ddt = jdown ? h->dtype : down->dtype, udt = jup ? h->dtype : up->dtype;
    int64_t hchn = 0, rhc = 0;
    if (injw) {
        if (!mul2_ok(hc, hn, &hchn) || numel(injw) < hchn) return RAD_E_SHAPE;
        /* An inject weight without an `inj` output (consumed by hc_write) is a caller error. */
        if (!inj || !inj->data || !mul2_ok(rows, hc, &rhc) || numel(inj) < rhc)
            return RAD_E_SHAPE;
    }

    int64_t g = 0, ngrp = 0;
    if (q && q->data) {
        g = p_int(a, "group", 0);
        if (g <= 0 || g > n) g = n;
        ngrp = (n - 1) / g + 1;
        int64_t rngrp = 0;
        if (numel(q) < rn || !s || !s->data || !mul2_ok(rows, ngrp, &rngrp) || numel(s) < rngrp)
            return RAD_E_SHAPE;
    }
    /* The rotated form is had_quant_act_fp8 of the stored `x`, or had_quant_act_i8g into an int8
     * buffer: each scale group is rotated whole, so the group must be a power of two that tiles
     * the row. */
    int64_t rg = 0;
    if (rq && rq->data) {
        rg = p_int(a, "group", 0);
        int64_t rrg = 0;
        if (!pow2(rg) || n % rg != 0 || !rs || !rs->data || numel(rq) < rn ||
            !mul2_ok(rows, n / rg, &rrg) || numel(rs) < rrg)
            return RAD_E_SHAPE;
        if (rg > AVX_HAD_MAX) return RAD_E_UNSUPPORTED;
    }

    /* The gain, the inject rows (hc of them, widened once), and the token rows' norms N [rows][hn],
     * gates D [rows][lr] and mixes X [rows][n], in one scratch_raw block (see header). */
    int64_t o_inj_i = 0, o_N_i = 0, o_D_i = 0, o_X_i = 0, total_i = 0, scratch_bytes = 0;
    if (!pad_ok(0, hn, &o_inj_i) ||
        !pad_ok(o_inj_i, injw ? hchn : 0, &o_N_i) ||
        !pad_ok(o_N_i, rhn, &o_D_i) ||
        !pad_ok(o_D_i, rlr, &o_X_i) ||
        !pad_ok(o_X_i, rn, &total_i) ||
        !add2_ok(total_i, 16, &total_i) ||
        !mul2_ok(total_i, (int64_t)sizeof(float), &scratch_bytes))
        return RAD_E_SHAPE;
    const size_t o_gain = 0;
    const size_t o_inj  = (size_t)o_inj_i;
    const size_t o_N    = (size_t)o_N_i;
    const size_t o_D    = (size_t)o_D_i;
    const size_t o_X    = (size_t)o_X_i;
    float* blk = (float*)scratch_raw((size_t)scratch_bytes);
    float* gain = blk + o_gain;
    float* iw = blk + o_inj;
    float* NP = blk + o_N;
    float* DP = blk + o_D;
    float* XP = blk + o_X;
    {
        const int64_t ws = laststride(w);
        if (ws == 1) row_to_f32(w->dtype, w->data, gain, hn);
        else for (int64_t i = 0; i < hn; ++i) gain[i] = ldt(w, i * ws);
        if (wadd != 0.0f) for (int64_t i = 0; i < hn; ++i) gain[i] += wadd;
    }
    if (injw)
        for (int64_t c = 0; c < hc; ++c) plane_row(injw, nullptr, c, hn, iw + c * hn);
    const avxp::ScaledRows* jdp = jdown ? &jd : nullptr;
    const avxp::ScaledRows* jup_p = jup ? &ju : nullptr;
    const float invhc = 1.0f / (float)hc;

    /* ---- grouped norm: one rsqrt per stream, the full-width gain, then one round trip through
     * h's dtype for the whole wide row. */
    AVX_PARALLEL_FOR_IF(rows >= 2)
    for (int64_t r = 0; r < rows; ++r) {
        float* N = NP + r * hn;
        float* tmp = scratch_f32((size_t)hn);
        const float* hv = in_row(h, rowoff(h, r, hn), hn, tmp);
        for (int64_t c = 0; c < hc; ++c) {
            const float sc = rsqrt_meansq_f64(hv + c * n, n, eps);
            const vf vs = vf_set1(sc);
            int64_t i = 0;
            for (; i + VF_N <= n; i += VF_N)
                vf_storeu(N + c * n + i,
                          vf_mul(vf_mul(vf_loadu(hv + c * n + i), vs), vf_loadu(gain + c * n + i)));
            for (; i < n; ++i) N[c * n + i] = hv[c * n + i] * sc * gain[c * n + i];
        }
        if (h->dtype != RAD_F32) {
            row_from_f32(h->dtype, N, tmp, hn);
            row_to_f32(h->dtype, tmp, N, hn);
        }
    }

    /* ---- the read gate's first product, hc*n -> lowrank, and the silu, one row of `down` at a
     * time against every token row. */
    AVX_PARALLEL_FOR_IF(rows * lr * hn >= 65536)
    for (int64_t j = 0; j < lr; ++j) {
        float* wr = scratch_f32((size_t)hn);
        plane_row(down, jdp, j, hn, wr);
        for (int64_t r = 0; r < rows; ++r) {
            const float t = dotf(NP + r * hn, wr, hn) / (float)hc;
            DP[r * lr + j] = narrow1(ddt, t / (1.0f + sc_exp(-t)));    /* silu */
        }
    }

    /* ---- the second product, lowrank -> hc*n, its sigmoid, and the mix: the mean over the
     * streams. Output column i reads `up` rows c*n + i of every stream c. */
    AVX_PARALLEL_FOR_IF(rows * lr * hn >= 65536)
    for (int64_t i = 0; i < n; ++i) {
        float* ur = scratch_f32((size_t)(hc * lr));
        for (int64_t c = 0; c < hc; ++c) plane_row(up, jup_p, c * n + i, lr, ur + c * lr);
        for (int64_t r = 0; r < rows; ++r) {
            const float* N = NP + r * hn;
            float acc = 0.0f;
            for (int64_t c = 0; c < hc; ++c) {
                const float gv = dotf(DP + r * lr, ur + c * lr, lr);
                acc += narrow1(udt, 1.0f / (1.0f + sc_exp(-gv))) * N[c * n + i];
            }
            XP[r * n + i] = acc * invhc;
        }
    }

    AVX_PARALLEL_FOR_IF(rows >= 2)
    for (int64_t r = 0; r < rows; ++r) {
        float* N = NP + r * hn;
        float* xv = XP + r * n;
        float* tmp = scratch_f32((size_t)hn);
        out_row(x, rowoff(x, r, n), n, xv);

        /* ---- the per-branch write gates. */
        if (injw && inj) {
            const int64_t ib = rowoff(inj, r, hc), is = laststride(inj);
            for (int64_t c = 0; c < hc; ++c) {
                const float acc = dotf(N, iw + c * hn, hn) * invhc;
                stt(inj, ib + c * is, 2.0f / (1.0f + sc_exp(-acc)));
            }
        }

        /* ---- optional code form of x, taken from the stored (narrowed) value rather than the
         * accumulator, as a fused kernel must, so the two agree bit for bit. */
        if (((q && q->data) || rg) && x->dtype != RAD_F32) {
            row_from_f32(x->dtype, xv, tmp, n);
            row_to_f32(x->dtype, tmp, xv, n);
        }
        if (q && q->data) {
            float* qv = N;     /* the row's norm is dead here; its storage takes the codes. */
            for (int64_t gi = 0; gi < ngrp; ++gi) {
                const int64_t k0 = gi * g, k1 = (k0 + g < n) ? k0 + g : n;
                float sc;
                fp8_group(xv, qv, k0, k1, &sc, q->dtype == RAD_I8 ? 127.0f : 448.0f);
                stt(s, rowoff(s, r, ngrp) + gi * laststride(s), sc);
            }
            out_row(q, rowoff(q, r, n), n, qv);
        }

        /* ---- optional rotated form of x, from the same stored values: E4M3 codes, or int8
         * (had_quant_act_i8g's) where the buffer is. */
        if (rg) {
            float* rv = N;     /* N and tmp are dead once the plain codes are stored. */
            float* rc = tmp;
            std::memcpy(rv, xv, (size_t)n * sizeof(float));
            fwht_row(rv, n, rg);
            const int64_t rgrp = n / rg;
            for (int64_t gi = 0; gi < rgrp; ++gi) {
                float sc;
                fp8_group(rv, rc, gi * rg, gi * rg + rg, &sc,
                          rq->dtype == RAD_I8 ? 127.0f : 448.0f);
                stt(rs, rowoff(rs, r, rgrp) + gi * laststride(rs), sc);
            }
            out_row(rq, rowoff(rq, r, n), n, rc);
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ hc_write */
/* h[s] += inj[s] * y for each of the hc streams, in place, on the unnormed stream the paired read
 * received. */
AVX_KERNEL(hc_write) {
    if (!rad_args_have(a, 3)) return RAD_E_INVAL;
    const RadTensor* y = &a->t[0];
    const RadTensor* inj = &a->t[1];
    const RadTensor* h = &a->t[2];

    const int64_t n = p_int(a, "n", 0);
    const int64_t hc = p_int(a, "hc", 0);
    int64_t hn = 0, rhn = 0, rhc = 0;
    if (n <= 0 || hc <= 1 || !mul2_ok(hc, n, &hn)) return RAD_E_SHAPE;
    const int64_t rows = rows_of(y, n);
    if (rows <= 0 || !mul2_ok(rows, hn, &rhn) || !mul2_ok(rows, hc, &rhc) ||
        numel(h) < rhn || numel(inj) < rhc)
        return RAD_E_SHAPE;

    AVX_PARALLEL_FOR_IF(rhn >= AVX_PAR_MIN)
    for (int64_t r = 0; r < rows; ++r) {
        const int64_t yb = rowoff(y, r, n), hb = rowoff(h, r, hn), ib = rowoff(inj, r, hc);
        const int64_t hs = laststride(h), is = laststride(inj);
        float* yv = scratch_f32((size_t)n);
        float* hv = scratch_f32_b((size_t)n);
        const float* yy = in_row(y, yb, n, yv);
        for (int64_t c = 0; c < hc; ++c) {
            const float gain = ldt(inj, ib + c * is);
            if (hs != 1) {
                for (int64_t i = 0; i < n; ++i) {
                    const int64_t j = hb + (c * n + i) * hs;
                    stt(h, j, ldt(h, j) + gain * yy[i]);
                }
                continue;
            }
            const float* cur = in_row(h, hb + c * n, n, hv);
            if (cur != hv) std::memcpy(hv, cur, (size_t)n * sizeof(float));
            const vf vg = vf_set1(gain);
            int64_t i = 0;
            for (; i + VF_N <= n; i += VF_N)
                vf_storeu(hv + i, vf_fma(vg, vf_loadu(yy + i), vf_loadu(hv + i)));
            for (; i < n; ++i) hv[i] += gain * yy[i];
            out_row(h, hb + c * n, n, hv);
        }
    }
    return RAD_OK;
}

AVX_KERNEL(hc_write_read) {
    if (!a || a->n_t < 12 || !rad_arg_in(a, 0) || !rad_arg_in(a, 5) || !rad_arg_in(a, 11))
        return RAD_E_INVAL;
    if (a->t[6].data && a->t[6].data == a->t[11].data) return RAD_E_INVAL;
    RadTensor wt[3] = { a->t[5], a->t[11], a->t[0] };
    RadArgs wa = *a;
    wa.t = wt;
    wa.n_t = 3;
    const int rc = AVX_FN(avx_hc_write)(&wa, stream);
    if (rc != RAD_OK) return rc;
    return AVX_FN(avx_hc_read)(a, stream);
}

/* ------------------------------------------------------------------ hc_project */
/* The control vector's projection (core/cvec.h): h[s] -= scale * (h[s] . v) * v for each of the
 * hc streams of a row whose switch is on. v is f32, the stream may be bf16/f16/f32; a row with a
 * zero switch is skipped without a read, so an unprojected request is byte-identical to one on a
 * deployment with no vector. A nonzero switch also names the row's direction, the n elements at
 * v + (switch - 1): contiguous f32 is read in place, row by row; a v of another form is converted
 * once and takes only the switch 1. */
AVX_KERNEL(hc_project) {
    if (!rad_args_have(a, 3)) return RAD_E_INVAL;
    const RadTensor* h  = &a->t[0];
    const RadTensor* v  = &a->t[1];
    const RadTensor* on = &a->t[2];

    const int64_t n    = p_int(a, "n", 0);
    const int64_t hc   = p_int(a, "hc", 0);
    const int64_t vsep = p_int(a, "vsep", 0);
    const float   sc   = p_f32(a, "scale", 1.0f);
    /* hc 1 is legal: a plain residual stream (inkling2, qwen35, gemma4). */
    int64_t hn = 0, rhn = 0, rhc = 0, vspan = 0;
    if (n <= 0 || hc < 1 || vsep < 0 || !mul2_ok(hc, n, &hn)) return RAD_E_SHAPE;
    if (vsep > 0) {
        if (hc > 1) {
            if (!mul2_ok(hc - 1, vsep, &vspan) || vspan > INT64_MAX - n) return RAD_E_SHAPE;
            vspan += n;
        } else {
            vspan = n;
        }
    } else {
        vspan = n;
    }
    const int64_t v_nel = numel(v);
    if (v_nel < vspan) return RAD_E_SHAPE;
    const int64_t rows = rows_of(h, hn);
    if (rows <= 0 || !mul2_ok(rows, hn, &rhn) || !mul2_ok(rows, hc, &rhc) || numel(on) < rows)
        return RAD_E_SHAPE;
    for (int64_t r = 0; r < rows; ++r) {
        const int64_t sw = ldi(on, offlin(on, r));
        if (sw == INT64_MIN) return RAD_E_SHAPE;
    }

    const int64_t vb = rowoff(v, 0, n);
    const float* table = nullptr;
    if (v->dtype == RAD_F32 && laststride(v) == 1) {
        table = (const float*) v->data + vb;
    } else {
        for (int64_t r = 0; r < rows; ++r) {
            const int64_t sw = ldi(on, offlin(on, r));
            if (vsep != 0 || (sw != 0 && sw != 1 && sw != -1)) return RAD_E_UNSUPPORTED;
        }
        table = in_row(v, vb, n, scratch_f32_c((size_t) n));
    }

    AVX_PARALLEL_FOR_IF(rhn >= AVX_PAR_MIN)
    for (int64_t k = 0; k < rows * hc; ++k) {
        const int64_t r = k / hc, c = k % hc;
        const int64_t sw = ldi(on, offlin(on, r));
        if (sw == 0) continue;
        const int64_t hb = rowoff(h, r, hn), hs = laststride(h);
        const int64_t base = hb + c * n * hs;
        float* hv = scratch_f32((size_t) n);
        const float* row = in_row(h, base, n, hv);
        if (sw < 0) {
            const float* vec = table + (-sw - 1) + c * vsep;   /* additive direction */
            if (hs != 1) {
                for (int64_t i = 0; i < n; ++i)
                    stt(h, base + i * hs, row[i] + sc * vec[i]);
                continue;
            }
            if (row != hv) std::memcpy(hv, row, (size_t) n * sizeof(float));
            const vf vs = vf_set1(sc);
            int64_t i = 0;
            for (; i + VF_N <= n; i += VF_N)
                vf_storeu(hv + i, vf_fma(vs, vf_loadu(vec + i), vf_loadu(hv + i)));
            for (; i < n; ++i) hv[i] += sc * vec[i];
            out_row(h, base, n, hv);
            continue;
        }
        const float* vec = table + (sw - 1) + c * vsep;   /* this row's direction */
        if (hs != 1) {
            float dot = 0.0f;
            for (int64_t i = 0; i < n; ++i) dot += row[i] * vec[i];
            const float g = dot * sc;
            for (int64_t i = 0; i < n; ++i)
                stt(h, base + i * hs, row[i] - g * vec[i]);
            continue;
        }
        if (row != hv) std::memcpy(hv, row, (size_t) n * sizeof(float));
        /* The dot reads the row and the direction; the update then rewrites the same elements, so
         * the direction's own copy is not needed (it is never written). */
        vf acc = vf_zero();
        int64_t i = 0;
        for (; i + VF_N <= n; i += VF_N)
            acc = vf_fma(vf_loadu(hv + i), vf_loadu(vec + i), acc);
        float dot = vf_hsum(acc);
        for (; i < n; ++i) dot += hv[i] * vec[i];
        const vf vg = vf_set1(dot * sc);
        i = 0;
        for (; i + VF_N <= n; i += VF_N)
            vf_storeu(hv + i, vf_sub(vf_loadu(hv + i), vf_mul(vg, vf_loadu(vec + i))));
        for (; i < n; ++i) hv[i] -= (dot * sc) * vec[i];
        out_row(h, base, n, hv);
    }
    return RAD_OK;
}

static void avx_hc_steer_stream(double* hv, const float* vs, int64_t n, double scale,
                                int mode, double target, int is_cos, bool* modified) {
    if (mode == 0) {
        for (int64_t i = 0; i < n; ++i) hv[i] += scale * (double)vs[i];
        *modified = true;
        return;
    }
    double ss_h = 0.0, ss_d = 0.0, dot_hd = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const double hi = hv[i];
        const double di = scale * (double)vs[i];
        ss_h += hi * hi;
        ss_d += di * di;
        dot_hd += hi * di;
    }
    if (ss_h <= 1e-24 || ss_d <= 1e-24) return;
    double frac = 1.0;
    const double L_h = std::sqrt(ss_h);
    if (mode == 3) {
        if (!std::isfinite(ss_h) || !std::isfinite(ss_d) ||
            !std::isfinite(dot_hd) || !std::isfinite(target))
            return;
        const double L_d = std::sqrt(ss_d);
        const double denom = L_h * L_d;
        if (!std::isfinite(L_h) || !std::isfinite(L_d) || !std::isfinite(denom) || denom <= 0.0)
            return;
        const double c = std::max(-1.0, std::min(1.0, dot_hd / denom));
        const double c_raw = (is_cos != 0) ? target : (target / L_h);
        if (!std::isfinite(c) || !std::isfinite(c_raw)) return;
        const double c_star = std::max(-0.999999, std::min(0.999999, c_raw));
        if (c >= c_star) return;
        const double sin_theta = std::sqrt(std::max(0.0, (1.0 - c) * (1.0 + c)));
        if (sin_theta <= 1e-4) return;
        const double theta = std::atan2(sin_theta, c);
        const double sin_star = std::sqrt(std::max(0.0, (1.0 - c_star) * (1.0 + c_star)));
        const double theta_star = std::atan2(sin_star, c_star);
        const double t = std::min(1.0, L_d);
        const double dtheta = t * (theta - theta_star);
        if (dtheta <= 1e-7) return;
        const double theta_p = theta - dtheta;
        const double a = std::sin(theta_p) / sin_theta;
        const double b = (L_h / L_d) * (std::sin(dtheta) / sin_theta);
        if (!std::isfinite(a) || !std::isfinite(b)) return;
        for (int64_t i = 0; i < n; ++i)
            hv[i] = a * hv[i] + b * (scale * (double)vs[i]);
        *modified = true;
        return;
    }
    if (mode == 2) {
        const double L_d = std::sqrt(ss_d);
        const double p = dot_hd / L_d;
        const double t_star = (is_cos != 0) ? (target * L_h) : target;
        frac = std::min(1.0, std::max(0.0, (t_star - p) / L_d));
        if (frac <= 1e-12) return;
    }
    double ss_u = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const double u = hv[i] + frac * (scale * (double)vs[i]);
        ss_u += u * u;
    }
    if (ss_u <= 1e-24) return;
    const double g_scale = L_h / std::sqrt(ss_u);
    for (int64_t i = 0; i < n; ++i)
        hv[i] = (hv[i] + frac * (scale * (double)vs[i])) * g_scale;
    *modified = true;
}

AVX_KERNEL(hc_cast_route) {
    if (!rad_args_have(a, 4)) return RAD_E_INVAL;
    const RadTensor* h           = &a->t[0];
    const RadTensor* rtbl        = &a->t[1];
    const RadTensor* on          = &a->t[2];
    const RadTensor* seq_route   = &a->t[3];
    const RadTensor* ood_basis   = rad_arg_in(a, 4);
    const RadTensor* ood_inv_std = rad_arg_in(a, 5);
    const RadTensor* trace_out   = rad_arg_in(a, 6);
    const int64_t n = p_int(a, "n", 0), hc = p_int(a, "hc", 0);
    const int64_t n_routes = p_int(a, "n_routes", 0), max_slots = p_int(a, "max_slots", 0);
    const float min_margin = p_f32(a, "min_margin", 0.0f);
    const int64_t ood_rank = p_int(a, "ood_rank", 0);
    const double ood_max_dist = (double)p_f32(a, "ood_max_dist", -1.0f);
    const int64_t ood_norm = p_int(a, "ood_norm", 1);
    if (n <= 0 || hc < 1 || n_routes < 1 || n_routes > 16 || max_slots < 1) return RAD_E_SHAPE;
    const int64_t hn = hc * n;
    const int64_t rows = numel(h) / hn;
    if (rows <= 0 || numel(on) < rows || numel(seq_route) < max_slots) return RAD_E_SHAPE;
    if (numel(rtbl) < (1 + n_routes) * hn + n_routes) return RAD_E_SHAPE;
    if (ood_basis && ood_rank > 0 && numel(ood_basis) < ood_rank * hn) return RAD_E_SHAPE;
    if (ood_inv_std && numel(ood_inv_std) < hn) return RAD_E_SHAPE;
    if (trace_out && numel(trace_out) < max_slots * 6) return RAD_E_SHAPE;
    if (rtbl->dtype != RAD_F32 || seq_route->dtype != RAD_I32 ||
        (ood_basis && ood_basis->dtype != RAD_F32) ||
        (ood_inv_std && ood_inv_std->dtype != RAD_F32) ||
        (trace_out && trace_out->dtype != RAD_F32))
        return RAD_E_DTYPE;
    if (!rad_tensor_is_contiguous(rtbl) || !rad_tensor_is_contiguous(seq_route) ||
        (ood_basis && !rad_tensor_is_contiguous(ood_basis)) ||
        (ood_inv_std && !rad_tensor_is_contiguous(ood_inv_std)) ||
        (trace_out && !rad_tensor_is_contiguous(trace_out)))
        return RAD_E_STRIDE;

    const float* rt = (const float*)rtbl->data;
    const float* mu = rt;
    const float* bias = rt + (1 + n_routes) * hn;
    int32_t* sr = (int32_t*)seq_route->data;
    const float* ub = ood_basis ? (const float*)ood_basis->data : nullptr;
    const float* ws = ood_inv_std ? (const float*)ood_inv_std->data : nullptr;
    float* tr = trace_out ? (float*)trace_out->data : nullptr;

    const bool eval_ood = (ood_rank > 0 && ub != nullptr) || (ws != nullptr);
    const bool check_ood = eval_ood && (ood_max_dist > 0.0);

    for (int64_t r = 0; r < rows; ++r) {
        const int64_t flag = ldi(on, offlin(on, r));
        if ((flag & 0xF) != 1) continue;
        const int64_t slot = (flag >> 8) & 0xFFF;
        if (slot < 0 || slot >= max_slots) continue;
        const int64_t hb = rowoff(h, r, hn);
        float* hbuf = scratch_f32((size_t)hn);
        const float* hr = in_row(h, hb, hn, hbuf);
        double ss = 0.0, ss_w = 0.0;
        for (int64_t j = 0; j < hn; ++j) {
            const double d = (double)hr[j] - (double)mu[j];
            ss += d * d;
            if (ws) {
                const double wd = d * (double)ws[j];
                ss_w += wd * wd;
            }
        }
        const double inv = 1.0 / std::sqrt(ss + 1e-12);
        int32_t best = -1;
        double best_s = -INFINITY, second_s = -INFINITY;
        for (int64_t c = 0; c < n_routes; ++c) {
            const float* wc = rt + (1 + c) * hn;
            double acc = 0.0;
            for (int64_t j = 0; j < hn; ++j)
                acc += ((double)hr[j] - (double)mu[j]) * (double)wc[j];
            const double sc = (double)bias[c] + acc * inv;
            if (sc > best_s) { second_s = best_s; best_s = sc; best = (int32_t)c; }
            else if (sc > second_s) { second_s = sc; }
        }
        int abstained = 0;
        const double margin = (n_routes > 1) ? (best_s - second_s) : 0.0;
        if (n_routes > 1 && margin < (double)min_margin) {
            best = -1;
            abstained = 1;
        }
        double ood_dist = 0.0;
        if (eval_ood) {
            const double norm_sq = ws ? ss_w : ss;
            const double s_ood = ood_norm ? (1.0 / std::sqrt(norm_sq + 1e-12)) : 1.0;
            const double z_sq = ood_norm ? (norm_sq * s_ood * s_ood) : norm_sq;
            double proj_sq = 0.0;
            if (ub && ood_rank > 0) {
                for (int64_t k = 0; k < ood_rank; ++k) {
                    const float* uk = ub + k * hn;
                    double acc = 0.0;
                    for (int64_t j = 0; j < hn; ++j) {
                        const double d = (double)hr[j] - (double)mu[j];
                        const double z = (ws ? d * (double)ws[j] : d) * s_ood;
                        acc += z * (double)uk[j];
                    }
                    proj_sq += acc * acc;
                }
            }
            ood_dist = std::sqrt(std::max(0.0, z_sq - proj_sq));
            if (check_ood && ood_dist > ood_max_dist) {
                best = -1;
                abstained = 2;
            }
        }
        sr[slot] = best;
        if (tr) {
            tr[slot * 6 + 0] = (float)best;
            tr[slot * 6 + 1] = (float)best_s;
            tr[slot * 6 + 2] = (n_routes > 1) ? (float)second_s : 0.0f;
            tr[slot * 6 + 3] = (float)margin;
            tr[slot * 6 + 4] = (float)ood_dist;
            tr[slot * 6 + 5] = (float)abstained;
        }
    }
    return RAD_OK;
}

AVX_KERNEL(hc_cast_add) {
    if (!rad_args_have(a, 5)) return RAD_E_INVAL;
    const RadTensor* h         = &a->t[0];
    const RadTensor* v         = &a->t[1];
    const RadTensor* on        = &a->t[2];
    const RadTensor* seq_route = &a->t[3];
    const RadTensor* rmap      = &a->t[4];
    const RadTensor* ecfg_t    = rad_arg_in(a, 5);
    const int64_t n = p_int(a, "n", 0), hc = p_int(a, "hc", 0);
    const int64_t n_routes = p_int(a, "n_routes", 0), n_experts = p_int(a, "n_experts", 0);
    const int64_t max_slots = p_int(a, "max_slots", 0);
    const float sc = p_f32(a, "scale", 1.0f);
    if (n <= 0 || hc < 1 || n_routes < 1 || n_routes > 16 || n_experts < 1 || n_experts > 16 ||
        max_slots < 1)
        return RAD_E_SHAPE;
    const int64_t hn = hc * n;
    const int64_t rows = numel(h) / hn;
    if (rows <= 0 || numel(v) < n_experts * hn || numel(on) < rows ||
        numel(seq_route) < max_slots || numel(rmap) < n_routes * 3)
        return RAD_E_SHAPE;
    if (ecfg_t && numel(ecfg_t) < n_experts * 4) return RAD_E_SHAPE;
    if (v->dtype != RAD_F32 || seq_route->dtype != RAD_I32 || rmap->dtype != RAD_I32 ||
        (ecfg_t && ecfg_t->dtype != RAD_F32))
        return RAD_E_DTYPE;
    if (!rad_tensor_is_contiguous(v) || !rad_tensor_is_contiguous(seq_route) ||
        !rad_tensor_is_contiguous(rmap) || (ecfg_t && !rad_tensor_is_contiguous(ecfg_t)))
        return RAD_E_STRIDE;
    const float* vt = (const float*)v->data;
    const int32_t* sr = (const int32_t*)seq_route->data;
    const int32_t* rm = (const int32_t*)rmap->data;
    const float* ec = ecfg_t ? (const float*)ecfg_t->data : nullptr;
    for (int64_t r = 0; r < rows; ++r) {
        const int64_t flag = ldi(on, offlin(on, r));
        const int64_t phase = flag & 0xF;
        if (phase < 2 || phase > 4) continue;
        const int64_t slot = (flag >> 8) & 0xFFF;
        if (slot < 0 || slot >= max_slots) continue;
        const int32_t route = sr[slot];
        if (route < 0 || route >= n_routes) continue;
        const int32_t expert = rm[route * 3 + (phase - 2)];
        if (expert < 0 || expert >= n_experts) continue;
        int mode = 0, is_cos = 0;
        double target = 0.0;
        if (ec) {
            if (ec[expert * 4 + 3] == 0.0f) continue;
            mode   = (int)ec[expert * 4 + 0];
            target = (double)ec[expert * 4 + 1];
            is_cos = (int)ec[expert * 4 + 2];
        }
        const int64_t hb = rowoff(h, r, hn), hs = laststride(h);
        for (int64_t c = 0; c < hc; ++c) {
            const float* vec = vt + ((int64_t)expert * hc + c) * n;
            const int64_t base = hb + c * n * hs;
            float* hv = scratch_f32((size_t)n);
            const float* row = in_row(h, base, n, hv);
            if (row != hv) std::memcpy(hv, row, (size_t)n * sizeof(float));
            if (mode == 0) {
                const vf vsc = vf_set1(sc);
                int64_t i = 0;
                for (; i + VF_N <= n; i += VF_N)
                    vf_storeu(hv + i, vf_fma(vsc, vf_loadu(vec + i), vf_loadu(hv + i)));
                for (; i < n; ++i) hv[i] += sc * vec[i];
                out_row(h, base, n, hv);
            } else {
                double* hd = (double*)scratch_raw((size_t)n * sizeof(double));
                for (int64_t i = 0; i < n; ++i) hd[i] = (double)hv[i];
                bool modified = false;
                avx_hc_steer_stream(hd, vec, n, (double)sc, mode, target, is_cos, &modified);
                if (modified) {
                    for (int64_t i = 0; i < n; ++i) hv[i] = (float)hd[i];
                    out_row(h, base, n, hv);
                }
            }
        }
    }
    return RAD_OK;
}

AVX_KERNEL(hc_token_gate_eval) {
    if (!rad_args_have(a, 5)) return RAD_E_INVAL;
    const RadTensor* h         = &a->t[0];
    const RadTensor* gtbl      = &a->t[1];
    const RadTensor* gcfg      = &a->t[2];
    const RadTensor* on        = &a->t[3];
    const RadTensor* row_gates = &a->t[4];

    const int64_t n         = p_int(a, "n", 0);
    const int64_t hc        = p_int(a, "hc", 0);
    const int64_t n_gates   = p_int(a, "n_gates", 0);
    const int32_t eval_mask = (int32_t)p_int(a, "eval_mask", -1);
    const int32_t raw_mode  = (int32_t)p_int(a, "raw_mode", 0);
    if (n <= 0 || hc < 1 || n_gates < 1 || n_gates > RAD_CONTROL_VECTOR_MAX_TOKEN_GATES)
        return RAD_E_SHAPE;
    const int64_t hn   = hc * n;
    const int64_t rows = numel(h) / hn;
    if (rows <= 0 || numel(gtbl) < 2 * n_gates * hn || numel(gcfg) < n_gates * 5 ||
        numel(on) < rows || numel(row_gates) < rows * n_gates)
        return RAD_E_SHAPE;
    if (gtbl->dtype != RAD_F32) return RAD_E_DTYPE;
    if (!rad_tensor_is_contiguous(gtbl)) return RAD_E_STRIDE;

    const float* gt    = (const float*) gtbl->data;
    const int64_t rgl  = laststride(row_gates);
    const int64_t cfgl = laststride(gcfg);

    int64_t eval_work = AVX_PAR_MIN;
    mul3_ok(rows, n_gates, hn, &eval_work);
    AVX_PARALLEL_FOR_IF(eval_work >= AVX_PAR_MIN)
    for (int64_t k = 0; k < rows * n_gates; ++k) {
        const int64_t r = k / n_gates, g = k % n_gates;
        if (((eval_mask >> g) & 1) == 0) continue;
        const int64_t rg_off = rowoff(row_gates, r, n_gates) + g * rgl;
        const int64_t flag   = ldi(on, offlin(on, r));
        const int64_t phase  = flag & 0xF;
        const int64_t cb     = rowoff(gcfg, g, 5);
        const float tau_lo   = ldt(gcfg, cb + 0 * cfgl);
        const float tau_hi   = ldt(gcfg, cb + 1 * cfgl);
        const float gscale   = ldt(gcfg, cb + 2 * cfgl);
        const float gsign    = ldt(gcfg, cb + 3 * cfgl);
        const int   pmask    = (int) ldt(gcfg, cb + 4 * cfgl);
        if (phase < 2 || phase > 4) {
            stt(row_gates, rg_off, 0.0f);
            continue;
        }
        if (pmask <= 0 || ((pmask >> (phase - 2)) & 1) == 0) {
            stt(row_gates, rg_off, raw_mode ? -1.0f : 0.0f);
            continue;
        }
        const int64_t hb = rowoff(h, r, hn);
        float* hbuf = scratch_f32((size_t) hn);
        const float* hr = in_row(h, hb, hn, hbuf);
        const float* mu_g = gt + g * hn;
        const float* c_g  = gt + (n_gates + g) * hn;
        double ss = 0.0, dot = 0.0;
        for (int64_t j = 0; j < hn; ++j) {
            const double d = (double) hr[j] - (double) mu_g[j];
            ss  += d * d;
            dot += d * (double) c_g[j];
        }
        const double inv = 1.0 / std::sqrt(ss + 1e-12);
        const double v   = (double) gsign * (dot * inv);
        double e_t = 0.0;
        if (tau_hi > tau_lo) {
            const double t = (v - (double) tau_lo) / ((double) tau_hi - (double) tau_lo);
            e_t = t < 0.0 ? 0.0 : (t > 1.0 ? 1.0 : t);
        } else {
            e_t = (v >= (double) tau_lo) ? 1.0 : 0.0;
        }
        const float out_val = raw_mode ? (float) e_t : (float) (e_t * (double) gscale);
        stt(row_gates, rg_off, out_val);
    }
    return RAD_OK;
}

AVX_KERNEL(hc_token_gate_pid) {
    /* Operand 5 (num_accepted?) is optional; 0..4 and 6 are required. */
    if (!a || a->n_t < 7 || !rad_args_have(a, 5) || !rad_arg_in(a, 6)) return RAD_E_INVAL;
    const RadTensor* row_gates = &a->t[0];
    const RadTensor* pid_cfg   = &a->t[1];
    const RadTensor* gcfg      = &a->t[2];
    const RadTensor* on        = &a->t[3];
    const RadTensor* cu        = &a->t[4];
    const RadTensor* num_acc_t = rad_arg_in(a, 5);
    const RadTensor* pid_state = &a->t[6];

    const int64_t n_gates   = p_int(a, "n_gates", 0);
    const int64_t max_slots = p_int(a, "max_slots", 0);
    const int64_t pid_hist  = p_int(a, "pid_hist", RAD_CONTROL_VECTOR_PID_HIST);
    const int32_t eval_mask = (int32_t)p_int(a, "eval_mask", -1);
    if (n_gates < 1 || n_gates > RAD_CONTROL_VECTOR_MAX_TOKEN_GATES || max_slots < 1 || pid_hist < 1)
        return RAD_E_SHAPE;
    if (row_gates->rank < 1 || cu->rank < 1) return RAD_E_SHAPE;
    const int64_t rows = row_gates->shape[0];
    const int64_t n_seq = cu->shape[0] - 1;
    if (rows <= 0 || n_seq <= 0 || numel(row_gates) < rows * n_gates ||
        numel(pid_cfg) < n_gates * 5 || numel(gcfg) < n_gates * 5 ||
        numel(on) < rows || numel(pid_state) < max_slots * n_gates * pid_hist * 2)
        return RAD_E_SHAPE;
    if (num_acc_t && numel(num_acc_t) < n_seq) return RAD_E_SHAPE;

    if (row_gates->dtype != RAD_F32 || pid_cfg->dtype != RAD_F32 || gcfg->dtype != RAD_F32 ||
        pid_state->dtype != RAD_F32 || on->dtype != RAD_I32 || cu->dtype != RAD_I32 ||
        (num_acc_t && num_acc_t->dtype != RAD_I32))
        return RAD_E_DTYPE;
    if (!rad_tensor_is_contiguous(pid_cfg) || !rad_tensor_is_contiguous(gcfg) ||
        !rad_tensor_is_contiguous(on) || !rad_tensor_is_contiguous(cu) ||
        !rad_tensor_is_contiguous(pid_state) ||
        (num_acc_t && !rad_tensor_is_contiguous(num_acc_t)))
        return RAD_E_STRIDE;

    const float* pcfg  = (const float*)pid_cfg->data;
    const float* gc    = (const float*)gcfg->data;
    const int32_t* onp = (const int32_t*)on->data;
    const int32_t* cup = (const int32_t*)cu->data;
    const int32_t* nap = num_acc_t ? (const int32_t*)num_acc_t->data : nullptr;
    float* rgp         = (float*)row_gates->data;
    float* pst         = (float*)pid_state->data;
    const int64_t rgl  = laststride(row_gates);

    for (int64_t g = 0; g < n_gates; ++g) {
        if (((eval_mask >> g) & 1) == 0) continue;
        const float kp = pcfg[g * 5 + 0], ki = pcfg[g * 5 + 1], kd = pcfg[g * 5 + 2];
        const float gamma = pcfg[g * 5 + 3], i_max = pcfg[g * 5 + 4];
        const float gscale = gc[g * 5 + 2];
        for (int64_t i = 0; i < n_seq; ++i) {
            const int32_t row0 = cup[i], row1 = cup[i + 1];
            if (row0 < 0 || row0 >= row1 || row0 >= rows) continue;
            const int32_t rend = (row1 < rows) ? row1 : (int32_t)rows;
            const int32_t f0 = onp[row0], fl = onp[rend - 1];
            if ((f0 & 0xF) < 2 && (fl & 0xF) < 2) continue;
            const int32_t active_flag = ((f0 & 0xF) >= 2) ? f0 : fl;
            if ((active_flag & 0xF) > 4) continue;
            const int32_t slot = (active_flag >> 8) & 0xFFF;
            if (slot < 0 || slot >= max_slots) continue;

            const int32_t n_acc = nap ? nap[i] : 1;
            int32_t prev_idx = n_acc - 1;
            if (prev_idx < 0) prev_idx = 0;
            if (prev_idx >= pid_hist) prev_idx = (int32_t)pid_hist - 1;
            float* hist = pst + ((slot * n_gates + g) * pid_hist) * 2;
            float I_prev = hist[prev_idx * 2 + 0];
            float e_prev = hist[prev_idx * 2 + 1];
            const int32_t q_len = rend - row0;
            const bool is_prefill_chunk = ((f0 & 0x20) != 0) || ((fl & 0x20) != 0) ||
                                          ((f0 & 0xF) < 2) || (q_len > pid_hist);

            for (int32_t j = 0; j < q_len; ++j) {
                const int32_t r = row0 + j;
                const int32_t flg = onp[r];
                if (flg & 0x10) { I_prev = 0.0f; e_prev = 0.0f; }
                const int32_t ph = flg & 0xF;
                float* cell = rgp + rowoff(row_gates, r, n_gates) + g * rgl;
                const float e_t = *cell;
                if (ph < 2 || ph > 4 || e_t < 0.0f) {
                    *cell = 0.0f;
                    if (!is_prefill_chunk && j < pid_hist) {
                        hist[j * 2 + 0] = I_prev;
                        hist[j * 2 + 1] = e_prev;
                    }
                    continue;
                }
                const float u_t = kp * e_t + ki * I_prev + kd * (e_t - e_prev);
                const float I_next = std::min(std::max(gamma * I_prev + e_t, 0.0f), i_max);
                const float alpha = std::min(std::max(u_t, 0.0f), 1.0f) * gscale;
                *cell = alpha;
                I_prev = I_next;
                e_prev = e_t;
                if (!is_prefill_chunk && j < pid_hist) {
                    hist[j * 2 + 0] = I_next;
                    hist[j * 2 + 1] = e_t;
                }
            }
            if (is_prefill_chunk) {
                hist[0] = I_prev;
                hist[1] = e_prev;
            }
        }
    }
    return RAD_OK;
}

AVX_KERNEL(hc_token_gate_add) {
    if (!rad_args_have(a, 3)) return RAD_E_INVAL;
    const RadTensor* h         = &a->t[0];
    const RadTensor* v         = &a->t[1];
    const RadTensor* row_gates = &a->t[2];
    const RadTensor* gsteer_t  = rad_arg_in(a, 3);

    const int64_t n         = p_int(a, "n", 0);
    const int64_t hc        = p_int(a, "hc", 0);
    const int64_t n_gates   = p_int(a, "n_gates", 0);
    const float   sc        = p_f32(a, "scale", 1.0f);
    const int32_t gate_mask = (int32_t)p_int(a, "gate_mask", -1);
    if (n <= 0 || hc < 1 || n_gates < 1 || n_gates > RAD_CONTROL_VECTOR_MAX_TOKEN_GATES)
        return RAD_E_SHAPE;
    const int64_t hn   = hc * n;
    const int64_t rows = numel(h) / hn;
    if (rows <= 0 || numel(v) < n_gates * hn || numel(row_gates) < rows * n_gates)
        return RAD_E_SHAPE;
    if (gsteer_t && numel(gsteer_t) < n_gates * 4) return RAD_E_SHAPE;
    if (v->dtype != RAD_F32 || (gsteer_t && gsteer_t->dtype != RAD_F32)) return RAD_E_DTYPE;
    if (!rad_tensor_is_contiguous(v) || (gsteer_t && !rad_tensor_is_contiguous(gsteer_t)))
        return RAD_E_STRIDE;

    const float* vt   = (const float*) v->data;
    const float* gs   = gsteer_t ? (const float*) gsteer_t->data : nullptr;
    const int64_t rgl = laststride(row_gates);

    int64_t rhn = AVX_PAR_MIN;
    mul2_ok(rows, hn, &rhn);
    AVX_PARALLEL_FOR_IF(rhn >= AVX_PAR_MIN)
    for (int64_t k = 0; k < rows * hc; ++k) {
        const int64_t r = k / hc, c = k % hc;
        const int64_t rgb = rowoff(row_gates, r, n_gates);
        float alpha[RAD_CONTROL_VECTOR_MAX_TOKEN_GATES];
        bool any = false, all_mode0 = true;
        for (int64_t g = 0; g < n_gates; ++g) {
            const bool active = (((gate_mask >> g) & 1) != 0) && (!gs || gs[g * 4 + 0] != 0.0f);
            const float ag = active ? ldt(row_gates, rgb + g * rgl) : 0.0f;
            alpha[g] = ag;
            if (ag != 0.0f) {
                any = true;
                if (gs && (int)gs[g * 4 + 1] != 0) all_mode0 = false;
            }
        }
        if (!any) continue;
        const int64_t hb = rowoff(h, r, hn), hs = laststride(h);
        if (all_mode0 && hs != 1) {
            for (int64_t i = 0; i < n; ++i) {
                float delta = 0.0f;
                for (int64_t g = 0; g < n_gates; ++g)
                    if (alpha[g] != 0.0f) delta += alpha[g] * vt[((g * hc + c) * n) + i];
                const int64_t j = hb + (c * n + i) * hs;
                stt(h, j, ldt(h, j) + sc * delta);
            }
            continue;
        }
        const int64_t base = hb + c * n * hs;
        float* hv = scratch_f32((size_t) n);
        const float* row = in_row(h, base, n, hv);
        if (row != hv) std::memcpy(hv, row, (size_t) n * sizeof(float));
        if (all_mode0) {
            const vf vsc = vf_set1(sc);
            int64_t i = 0;
            for (; i + VF_N <= n; i += VF_N) {
                vf vdelta = vf_zero();
                for (int64_t g = 0; g < n_gates; ++g) {
                    if (alpha[g] != 0.0f) {
                        const float* vec = vt + ((g * hc + c) * n);
                        vdelta = vf_fma(vf_set1(alpha[g]), vf_loadu(vec + i), vdelta);
                    }
                }
                vf_storeu(hv + i, vf_fma(vsc, vdelta, vf_loadu(hv + i)));
            }
            for (; i < n; ++i) {
                float delta = 0.0f;
                for (int64_t g = 0; g < n_gates; ++g)
                    if (alpha[g] != 0.0f) delta += alpha[g] * vt[((g * hc + c) * n) + i];
                hv[i] += sc * delta;
            }
            out_row(h, base, n, hv);
        } else {
            double* hd = (double*)scratch_raw((size_t)n * sizeof(double));
            for (int64_t i = 0; i < n; ++i) hd[i] = (double)hv[i];
            bool modified = false;
            for (int64_t g = 0; g < n_gates; ++g) {
                if (alpha[g] == 0.0f) continue;
                const int mode = gs ? (int)gs[g * 4 + 1] : 0;
                const double tgt = gs ? (double)gs[g * 4 + 2] : 0.0;
                const int is_cos = gs ? (int)gs[g * 4 + 3] : 0;
                const float* vs = vt + ((g * hc + c) * n);
                avx_hc_steer_stream(hd, vs, n, (double)sc * (double)alpha[g],
                                    mode, tgt, is_cos, &modified);
            }
            if (modified) {
                for (int64_t i = 0; i < n; ++i) hv[i] = (float)hd[i];
                out_row(h, base, n, hv);
            }
        }
    }
    return RAD_OK;
}

AVX_KERNEL(hc_cast_tgate_add) {
    if (!rad_args_have(a, 7)) return RAD_E_INVAL;
    const RadTensor* h         = &a->t[0];
    const RadTensor* v         = &a->t[1];
    const RadTensor* on        = &a->t[2];
    const RadTensor* seq_route = &a->t[3];
    const RadTensor* rmap      = &a->t[4];
    const RadTensor* tv        = &a->t[5];
    const RadTensor* row_gates = &a->t[6];
    const RadTensor* ecfg_t    = rad_arg_in(a, 7);
    const RadTensor* gsteer_t  = rad_arg_in(a, 8);

    const int64_t n = p_int(a, "n", 0), hc = p_int(a, "hc", 0);
    const int64_t n_routes = p_int(a, "n_routes", 0), n_experts = p_int(a, "n_experts", 0);
    const int64_t max_slots = p_int(a, "max_slots", 0), n_gates = p_int(a, "n_gates", 0);
    const float sc = p_f32(a, "scale", 1.0f), tsc = p_f32(a, "tscale", 1.0f);
    const int32_t gate_mask = (int32_t)p_int(a, "gate_mask", -1);
    if (n <= 0 || hc < 1 || n_routes < 1 || n_routes > 16 || n_experts < 1 || n_experts > 16 ||
        max_slots < 1 || n_gates < 1 || n_gates > RAD_CONTROL_VECTOR_MAX_TOKEN_GATES)
        return RAD_E_SHAPE;
    const int64_t hn = hc * n;
    const int64_t rows = numel(h) / hn;
    if (rows <= 0 || numel(v) < n_experts * hn || numel(on) < rows ||
        numel(seq_route) < max_slots || numel(rmap) < n_routes * 3 ||
        numel(tv) < n_gates * hn || numel(row_gates) < rows * n_gates)
        return RAD_E_SHAPE;
    if (ecfg_t && numel(ecfg_t) < n_experts * 4) return RAD_E_SHAPE;
    if (gsteer_t && numel(gsteer_t) < n_gates * 4) return RAD_E_SHAPE;
    if (v->dtype != RAD_F32 || tv->dtype != RAD_F32 || seq_route->dtype != RAD_I32 ||
        rmap->dtype != RAD_I32 || (ecfg_t && ecfg_t->dtype != RAD_F32) ||
        (gsteer_t && gsteer_t->dtype != RAD_F32))
        return RAD_E_DTYPE;
    if (!rad_tensor_is_contiguous(v) || !rad_tensor_is_contiguous(tv) ||
        !rad_tensor_is_contiguous(seq_route) || !rad_tensor_is_contiguous(rmap) ||
        (ecfg_t && !rad_tensor_is_contiguous(ecfg_t)) ||
        (gsteer_t && !rad_tensor_is_contiguous(gsteer_t)))
        return RAD_E_STRIDE;

    const float* vt = (const float*)v->data;
    const int32_t* sr = (const int32_t*)seq_route->data;
    const int32_t* rm = (const int32_t*)rmap->data;
    const float* tvt = (const float*)tv->data;
    const float* ec = ecfg_t ? (const float*)ecfg_t->data : nullptr;
    const float* gs = gsteer_t ? (const float*)gsteer_t->data : nullptr;
    const int64_t rgl = laststride(row_gates);

    int64_t rhn = AVX_PAR_MIN;
    mul2_ok(rows, hn, &rhn);
    AVX_PARALLEL_FOR_IF(rhn >= AVX_PAR_MIN)
    for (int64_t k = 0; k < rows * hc; ++k) {
        const int64_t r = k / hc, c = k % hc;
        int32_t expert = -1;
        if (sc != 0.0f) {
            const int64_t flag = ldi(on, offlin(on, r));
            const int64_t phase = flag & 0xF;
            const int64_t slot = (flag >> 8) & 0xFFF;
            if (phase >= 2 && phase <= 4 && slot >= 0 && slot < max_slots) {
                const int32_t route = sr[slot];
                if (route >= 0 && route < n_routes) {
                    const int32_t cand = rm[route * 3 + (phase - 2)];
                    if (cand >= 0 && cand < n_experts && (!ec || ec[cand * 4 + 3] != 0.0f))
                        expert = cand;
                }
            }
        }
        const int64_t rgb = rowoff(row_gates, r, n_gates);
        float alpha[RAD_CONTROL_VECTOR_MAX_TOKEN_GATES];
        bool any_tg = false;
        if (tsc != 0.0f) {
            for (int64_t g = 0; g < n_gates; ++g) {
                const bool active = (((gate_mask >> g) & 1) != 0) && (!gs || gs[g * 4 + 0] != 0.0f);
                const float ag = active ? ldt(row_gates, rgb + g * rgl) : 0.0f;
                alpha[g] = ag;
                if (ag != 0.0f) any_tg = true;
            }
        }
        if (expert < 0 && !any_tg) continue;
        const int64_t hb = rowoff(h, r, hn), hs = laststride(h);
        float* hv = scratch_f32((size_t)n);
        if (hs == 1) {
            const float* row = in_row(h, hb + c * n, n, hv);
            if (row != hv) std::memcpy(hv, row, (size_t)n * sizeof(float));
        } else {
            for (int64_t i = 0; i < n; ++i) hv[i] = ldt(h, hb + (c * n + i) * hs);
        }
        double* hd = (double*)scratch_raw((size_t)n * sizeof(double));
        for (int64_t i = 0; i < n; ++i) hd[i] = (double)hv[i];
        bool modified = false;
        if (expert >= 0) {
            const int mode = ec ? (int)ec[expert * 4 + 0] : 0;
            const double tgt = ec ? (double)ec[expert * 4 + 1] : 0.0;
            const int is_cos = ec ? (int)ec[expert * 4 + 2] : 0;
            const float* vs = vt + ((int64_t)expert * hc + c) * n;
            avx_hc_steer_stream(hd, vs, n, (double)sc, mode, tgt, is_cos, &modified);
        }
        if (any_tg) {
            for (int64_t g = 0; g < n_gates; ++g) {
                if (alpha[g] == 0.0f) continue;
                const int mode = gs ? (int)gs[g * 4 + 1] : 0;
                const double tgt = gs ? (double)gs[g * 4 + 2] : 0.0;
                const int is_cos = gs ? (int)gs[g * 4 + 3] : 0;
                const float* vs = tvt + ((g * hc + c) * n);
                avx_hc_steer_stream(hd, vs, n, (double)tsc * (double)alpha[g],
                                    mode, tgt, is_cos, &modified);
            }
        }
        if (modified) {
            if (hs == 1) {
                for (int64_t i = 0; i < n; ++i) hv[i] = (float)hd[i];
                out_row(h, hb + c * n, n, hv);
            } else {
                for (int64_t i = 0; i < n; ++i) stt(h, hb + (c * n + i) * hs, (float)hd[i]);
            }
        }
    }
    return RAD_OK;
}

/* ================================================================== mtp_enter
 *
 * Entry of the multi-token-prediction head for a model with an `hc`-wide residual stream.
 *
 * A pre-norm MTP head usually joins the trunk's hidden state and the next token's embedding with
 * one `fc` over their concatenation. Qwen4-Exp's hidden state is the wide stream and the checkpoint
 * has two square matrices: `fc_h` is applied to each of the hc sub-streams, and one n-wide
 * embedding product is added into all of them.
 *
 *     ne[j]     = e[j] * rsqrt(mean(e^2) + eps) * (w_e[j] + wadd)
 *     fe[i]     = sum_j fc_e[i][j] * ne[j]
 *     nh[k][j]  = h[k*n+j] * rs[k] * (w_h[k*n+j] + wadd)
 *     x[k*n+i]  = sum_j fc_h[i][j] * nh[k][j] + fe[i]
 *
 * `ngroup` is not determined by the checkpoint: a [hc*n] gain fits both a grouped norm (hc rsqrts)
 * and a flat one (one rsqrt over the wide row). No per-op oracle distinguishes them (the draft
 * acceptance rate does), so it is a parameter fixed at declare.
 *
 * Run as a GEMM. libref converts `fc_h` and `fc_e` inside the innermost loop, `rows * hc` times.
 * Here the norms are first materialised into panels ([rows*hc, n] hidden, [rows, n] embedding),
 * then each output column i widens row i of `fc_h` and `fc_e` once and contracts it against every
 * panel row. The whole [n, n] weight is never widened (26 MiB per matrix at n = 2560); each weight
 * element is still converted once.
 */
AVX_KERNEL(mtp_enter) {
    if (!rad_args_have(a, 7)) return RAD_E_INVAL;
    const RadTensor* h = &a->t[0];
    const RadTensor* e = &a->t[1];
    const RadTensor* w_h = &a->t[2];
    const RadTensor* w_e = &a->t[3];
    const RadTensor* fc_h = &a->t[4];
    const RadTensor* fc_e = &a->t[5];
    const RadTensor* x = &a->t[6];

    const int64_t n = p_int(a, "n", 0);
    const int64_t hc = p_int(a, "hc", 0);
    const float eps = p_f32(a, "eps", 1e-6f);
    const float wadd = p_f32(a, "wadd", 0.0f);
    const int64_t ngroup = p_int(a, "ngroup", hc);
    int64_t hn = 0, rn = 0, rhn = 0, nn = 0;
    if (n <= 0 || hc <= 1 || !mul2_ok(hc, n, &hn) || !mul2_ok(n, n, &nn)) return RAD_E_SHAPE;
    if (ngroup != 1 && ngroup != hc) return RAD_E_SHAPE;

    const int64_t rows = rows_of(h, hn);
    if (rows <= 0 || !mul2_ok(rows, n, &rn) || !mul2_ok(rows, hn, &rhn) ||
        numel(e) < rn || numel(x) < rhn)
        return RAD_E_SHAPE;
    if (numel(w_h) < hn || numel(w_e) < n) return RAD_E_SHAPE;
    /* Plain fc matrices, or codes and a scale joined (`fc` e4m3), as hc_read's. */
    avxp::ScaledRows jh, je;
    const bool jfh = avxp::is_joined(fc_h), jfe = avxp::is_joined(fc_e);
    if (jfh) {
        if (const int st = avxp::scaled_rows(fc_h, n, n, &jh); st != RAD_OK) return st;
    } else if (numel(fc_h) < nn) {
        return RAD_E_SHAPE;
    }
    if (jfe) {
        if (const int st = avxp::scaled_rows(fc_e, n, n, &je); st != RAD_OK) return st;
    } else if (numel(fc_e) < nn) {
        return RAD_E_SHAPE;
    }

    int64_t o_ge_i = 0, o_nh_i = 0, o_ne_i = 0, total_i = 0, scratch_bytes = 0;
    if (!pad_ok(0, hn, &o_ge_i) ||
        !pad_ok(o_ge_i, n, &o_nh_i) ||
        !pad_ok(o_nh_i, rhn, &o_ne_i) ||
        !pad_ok(o_ne_i, rn, &total_i) ||
        !add2_ok(total_i, 16, &total_i) ||
        !mul2_ok(total_i, (int64_t)sizeof(float), &scratch_bytes))
        return RAD_E_SHAPE;
    const size_t o_gh = 0;
    const size_t o_ge = (size_t)o_ge_i;
    const size_t o_nh = (size_t)o_nh_i;
    const size_t o_ne = (size_t)o_ne_i;
    float* blk = (float*)scratch_raw((size_t)scratch_bytes);
    float* gh = blk + o_gh;
    float* ge = blk + o_ge;
    float* nh = blk + o_nh;     /* [rows * hc, n] */
    float* ne = blk + o_ne;     /* [rows, n] */
    {
        const int64_t whs = laststride(w_h), wes = laststride(w_e);
        if (whs == 1) row_to_f32(w_h->dtype, w_h->data, gh, hn);
        else for (int64_t i = 0; i < hn; ++i) gh[i] = ldt(w_h, i * whs);
        if (wes == 1) row_to_f32(w_e->dtype, w_e->data, ge, n);
        else for (int64_t i = 0; i < n; ++i) ge[i] = ldt(w_e, i * wes);
        if (wadd != 0.0f) {
            for (int64_t i = 0; i < hn; ++i) gh[i] += wadd;
            for (int64_t i = 0; i < n; ++i) ge[i] += wadd;
        }
    }

    /* Phase one: both norms into the panels, rounded to their source tensor's dtype (the
     * reference model's `.type_as(x)`). */
    AVX_PARALLEL_FOR_IF(rows * hn >= AVX_PAR_MIN)
    for (int64_t r = 0; r < rows; ++r) {
        float* buf = scratch_f32((size_t)hn);
        float* tmp = scratch_f32_b((size_t)hn);
        const float* ev = in_row(e, rowoff(e, r, n), n, buf);
        const float rse = rsqrt_meansq_f64(ev, n, eps);
        float* dst_e = ne + r * n;
        for (int64_t i = 0; i < n; ++i) dst_e[i] = ev[i] * rse * ge[i];
        if (e->dtype != RAD_F32) {
            row_from_f32(e->dtype, dst_e, tmp, n);
            row_to_f32(e->dtype, tmp, dst_e, n);
        }

        const float* hv = in_row(h, rowoff(h, r, hn), hn, buf);
        const float flat = (ngroup == 1) ? rsqrt_meansq_f64(hv, hn, eps) : 0.0f;
        float* dst_h = nh + r * hn;
        for (int64_t c = 0; c < hc; ++c) {
            const float sc = (ngroup == 1) ? flat : rsqrt_meansq_f64(hv + c * n, n, eps);
            for (int64_t i = 0; i < n; ++i)
                dst_h[c * n + i] = hv[c * n + i] * sc * gh[c * n + i];
        }
        if (h->dtype != RAD_F32) {
            row_from_f32(h->dtype, dst_h, tmp, hn);
            row_to_f32(h->dtype, tmp, dst_h, hn);
        }
    }

    /* Phase two: one output column at a time, so each weight row is widened once. */
    const int64_t xs = laststride(x);
    AVX_PARALLEL_FOR_IF(rhn >= AVX_PAR_MIN)
    for (int64_t i = 0; i < n; ++i) {
        float* fh = scratch_f32((size_t)n);
        float* fe = scratch_f32_b((size_t)n);
        plane_row(fc_h, jfh ? &jh : nullptr, i, n, fh);
        plane_row(fc_e, jfe ? &je : nullptr, i, n, fe);

        for (int64_t r = 0; r < rows; ++r) {
            const float fev = dotf(fe, ne + r * n, n);
            const int64_t xb = rowoff(x, r, hn);
            for (int64_t c = 0; c < hc; ++c)
                stt(x, xb + (c * n + i) * xs, dotf(fh, nh + r * hn + c * n, n) + fev);
        }
    }
    return RAD_OK;
}

/* ================================================================== raon_mhc
 *
 * Raon-1's multi-stream residual (libref/ref_raon_mhc.cpp): one rsqrt over the whole packed
 * row scales the selector GEMM (rounded to the model dtype before the scale, training
 * parity), the sigmoid gates read the first 2*streams columns, and the Helmert chart over
 * the remaining (streams-1)^2 columns gives the row's mixing matrix.
 *
 * Scalar on purpose: libref's sequential f32 sums are the contract, so every accumulation
 * below keeps libref's order and splits each product and add into its own statement (no
 * contractable pattern), and the transcendentals are sc_exp -- the same double call libref
 * rounds once to float. All three ops agree with libref to the bit, which is what the
 * checker's zero rel_l2 reports.
 */
namespace {

/* libref's act_sigmoid, in libref's order: the double exp rounded once to float. */
inline float sig_raon(float x) { return 1.0f / (1.0f + sc_exp(-x)); }

/* The Helmert chart's constants (ref_raon_mhc.cpp's MhcChart), built in the same float
 * order: column k of q has k ones, then -k, over sqrt(k(k+1)); b is (I + 11^T/s)/2. */
struct RaonChart {
    int s;
    std::vector<float> q;    /* s * (s-1), row-major */
    std::vector<float> b;    /* s * s */
    explicit RaonChart(int s) : s(s), q((size_t)s * (s - 1), 0.0f), b((size_t)s * s) {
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
}

/* raon_mhc_route: the selector GEMM, the gates and the chart point of one packed row.
 * See libref/ref_raon_mhc.cpp for the contract. */
AVX_KERNEL(raon_mhc_route) {
    if (!rad_args_have(a, 7)) return RAD_E_INVAL;
    const RadTensor* stm = &a->t[0];
    const RadTensor* fn     = &a->t[1];
    const RadTensor* scale  = &a->t[2];
    const RadTensor* base   = &a->t[3];
    const RadTensor* h_pre  = &a->t[4];
    const RadTensor* h_post = &a->t[5];
    const RadTensor* h_res  = &a->t[6];

    const int64_t n = p_int(a, "n", 0), s = p_int(a, "streams", 0);
    const float eps = p_f32(a, "eps", 1e-5f);
    const float pf  = p_f32(a, "post_factor", 2.0f);
    if (n <= 0 || s < 2) return RAD_E_SHAPE;
    const int64_t hn = s * n, nm = s - 1, m = nm * nm, sel = 2 * s + m;
    const int64_t rows = rows_of(stm, hn);
    if (rows <= 0 || numel(fn) < sel * hn || numel(scale) < 4 || numel(base) < sel ||
        numel(h_pre) < rows * s || numel(h_post) < rows * s || numel(h_res) < rows * s * s)
        return RAD_E_SHAPE;

    const float gam = sig_raon(ldt(scale, offlin(scale, 3)));
    const float alp = ldt(scale, offlin(scale, 0));
    const float app = ldt(scale, offlin(scale, 1));
    const float az  = ldt(scale, offlin(scale, 2));
    const RaonChart ch((int)s);
    int64_t route_work = AVX_PAR_MIN;
    mul3_ok(rows, sel, hn, &route_work);
    const size_t tmp_floats = (size_t)(sel + 2 * s + m + s * nm + 2 * s * s);

    AVX_PARALLEL_FOR_IF(route_work >= AVX_PAR_MIN)
    for (int64_t r = 0; r < rows; ++r) {
        const int64_t sb = rowoff(stm, r, hn);
        float* sbuf = scratch_f32((size_t)hn);
        const float* row = in_row(stm, sb, hn, sbuf);
        float* fbuf = scratch_f32_b((size_t)hn);
        float* work = scratch_f32_c(tmp_floats);
        float* z    = work;
        float* hp   = z + sel;
        float* ho   = hp + s;
        float* tz   = ho + s;
        float* mq   = tz + m;
        float* e    = mq + s * nm;
        float* hrow = e + s * s;

        /* The RMS scale of the wide row, applied after the selector GEMM. */
        double sq = 0.0;
        for (int64_t i = 0; i < hn; ++i) {
            const double v = row[i];
            sq += v * v;
        }
        const float inv = 1.0f / std::sqrt((float)(sq / (double)hn) + eps);

        /* z: model-dtype GEMM against the fused selector matrix, scaled in f32. */
        for (int64_t k = 0; k < sel; ++k) {
            const float* wrow = in_row(fn, rowoff(fn, k, hn), hn, fbuf);
            float acc = 0.0f;
            for (int64_t i = 0; i < hn; ++i) {
                const float p = row[i] * wrow[i];
                acc = acc + p;
            }
            z[k] = narrow1(stm->dtype, acc) * inv;
        }

        /* The read/write gates. */
        for (int64_t c = 0; c < s; ++c) {
            const float t = alp * z[c];
            const float u = t + ldt(base, offlin(base, c));
            hp[c] = sig_raon(u);
            const float v = app * z[s + c];
            const float w = v + ldt(base, offlin(base, s + c));
            ho[c] = pf * sig_raon(w);
        }
        out_row(h_pre, rowoff(h_pre, r, s), s, hp);
        out_row(h_post, rowoff(h_post, r, s), s, ho);

        /* t_z -> chart: E = Q t_z Q^T, then the rho correction onto B. */
        for (int64_t k = 0; k < nm; ++k)
            for (int64_t b = 0; b < nm; ++b) {
                const float t = az * z[2 * s + k * nm + b];
                tz[k * nm + b] = t + ldt(base, offlin(base, 2 * s + k * nm + b));
            }
        for (int64_t i = 0; i < s; ++i)
            for (int64_t b = 0; b < nm; ++b) {
                float acc = 0.0f;
                for (int64_t k = 0; k < nm; ++k) {
                    const float p = ch.q[(size_t)i * nm + k] * tz[k * nm + b];
                    acc = acc + p;
                }
                mq[i * nm + b] = acc;
            }
        for (int64_t i = 0; i < s; ++i)
            for (int64_t j = 0; j < s; ++j) {
                float acc = 0.0f;
                for (int64_t k = 0; k < nm; ++k) {
                    const float p = mq[i * nm + k] * ch.q[(size_t)j * nm + k];
                    acc = acc + p;
                }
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
                const float t = (1.0f - gam) * (i == j ? 1.0f : 0.0f);
                const float u = gam * phi;
                hrow[i * s + j] = t + u;
            }
        out_row(h_res, rowoff(h_res, r, s * s), s * s, hrow);
    }
    return RAD_OK;
}

/* raon_mhc_agg: x = sum_c h_pre[c] * stream[c], one rounding at the store. */
AVX_KERNEL(raon_mhc_agg) {
    if (!rad_args_have(a, 3)) return RAD_E_INVAL;
    const RadTensor* stm = &a->t[0];
    const RadTensor* h_pre  = &a->t[1];
    const RadTensor* y      = &a->t[2];
    const int64_t n = p_int(a, "n", 0), s = p_int(a, "streams", 0);
    if (n <= 0 || s < 2) return RAD_E_SHAPE;
    const int64_t hn = s * n;
    const int64_t rows = rows_of(y, n);
    if (rows <= 0 || numel(stm) < rows * hn || numel(h_pre) < rows * s) return RAD_E_SHAPE;

    AVX_PARALLEL_FOR_IF(rows * n >= AVX_PAR_MIN)
    for (int64_t r = 0; r < rows; ++r) {
        const int64_t sb = rowoff(stm, r, hn);
        float* sbuf = scratch_f32((size_t)hn);
        const float* row = in_row(stm, sb, hn, sbuf);
        const int64_t hb = rowoff(h_pre, r, s), hs = laststride(h_pre);
        float* yrow = scratch_f32_b((size_t)n);
        for (int64_t i = 0; i < n; ++i) {
            float acc = 0.0f;
            for (int64_t c = 0; c < s; ++c) {
                const float p = ldt(h_pre, hb + c * hs) * row[c * n + i];
                acc = acc + p;
            }
            yrow[i] = acc;
        }
        out_row(y, rowoff(y, r, n), n, yrow);
    }
    return RAD_OK;
}

/* raon_mhc_mix: stream' = h_res @ stream + h_post (*) branch, one rounding at the store. */
AVX_KERNEL(raon_mhc_mix) {
    if (!rad_args_have(a, 5)) return RAD_E_INVAL;
    const RadTensor* stm = &a->t[0];
    const RadTensor* branch = &a->t[1];
    const RadTensor* h_post = &a->t[2];
    const RadTensor* h_res  = &a->t[3];
    const RadTensor* out    = &a->t[4];
    const int64_t n = p_int(a, "n", 0), s = p_int(a, "streams", 0);
    if (n <= 0 || s < 2) return RAD_E_SHAPE;
    const int64_t hn = s * n;
    const int64_t rows = rows_of(out, hn);
    if (rows <= 0 || numel(stm) < rows * hn || numel(branch) < rows * n ||
        numel(h_post) < rows * s || numel(h_res) < rows * s * s)
        return RAD_E_SHAPE;

    AVX_PARALLEL_FOR_IF(rows * hn >= AVX_PAR_MIN)
    for (int64_t r = 0; r < rows; ++r) {
        const int64_t sb = rowoff(stm, r, hn);
        float* sbuf = scratch_f32((size_t)hn);
        const float* row = in_row(stm, sb, hn, sbuf);
        float* bbuf = scratch_f32_b((size_t)n);
        const float* br = in_row(branch, rowoff(branch, r, n), n, bbuf);
        const int64_t pb = rowoff(h_post, r, s), ps = laststride(h_post);
        const int64_t rb = rowoff(h_res, r, s * s), rs = laststride(h_res);
        float* orow = scratch_f32_c((size_t)hn);
        for (int64_t i = 0; i < s; ++i) {
            const float gain = ldt(h_post, pb + i * ps);
            for (int64_t k = 0; k < n; ++k) {
                const float p0 = gain * br[k];
                float acc = p0;
                for (int64_t j = 0; j < s; ++j) {
                    const float p = ldt(h_res, rb + ((size_t)i * s + j) * rs) * row[j * n + k];
                    acc = acc + p;
                }
                orow[i * n + k] = acc;
            }
        }
        out_row(out, rowoff(out, r, hn), hn, orow);
    }
    return RAD_OK;
}
