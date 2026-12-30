/* ref_hc.cpp -- the gated residual, Qwen4-Exp's replacement for a pre-norm and a residual add.
 *
 * ============================== What it is ==============================
 *
 * The residual stream is `hc` times as wide as the model: hidden_size 2560 at hc_count 4 is a
 * 10240-wide stream through every layer, entered as four identical copies of the embedding and
 * collapsed once at the end. Each block reads a 2560 mix of the four and writes its output back
 * into all four; both the read's mix and the write's per-stream gain are data-dependent ("gated"),
 * so this is a pair of ops rather than a norm.
 *
 *   hc_read    N       = grouped_rmsnorm(h)              one rsqrt per 2560 stream, one gain of
 *                                                        10240 over all four, `1 + w`
 *              g       = sigmoid(W_up @ silu(W_down @ N / hc))
 *              x       = mean_over_streams(g * N)        the block's 2560 input
 *              inj[s]  = 2 * sigmoid(W_inj[s] . N / hc)  four scalars in (0, 2)
 *   hc_write   h[s]   += inj[s] * y                      for each stream s
 *
 * The write reads the unnormed `h`, not `N`: upstream computes `hyper_input + injection` with
 * `hyper_input` the read's argument, so the normalisation feeds only the block input and the gates.
 * Writing into `N` would re-normalise the residual at each of the 96 connections and diverge within
 * a few layers while still producing fluent text.
 *
 * The mix is a mean (`.mean(dim=-2)` over hc), and both gate arguments are separately divided by
 * hc (`/ self.hc_count` before the silu and before the inject sigmoid): three independent
 * divisions, all upstream's.
 *
 * ============================== Why the quantiser is in the read ==============================
 *
 * `q` and `s` are optional outputs. Present, the read also emits the fp8 block-scaled `x` the next
 * projection's GEMM wants, keeping the launch count equal to a pre-norm model's (each launch has a
 * fixed cost, and there are 96 connections). Absent, `x` is bf16 and the caller quantises it: the
 * final mixer feeds the bf16 lm_head.
 *
 * Codes are taken from `x` narrowed to its dtype, not from the f32 accumulator, as a fused kernel
 * must (the GDN out-projection quantiser follows the same rule, libref/ref_gdn.cpp).
 *
 * `rq` and `rs` extend this one consumer further: had_quant_act_fp8 of the stored `x`, for expert
 * planes stored with a 128-wide Hadamard.
 */
#include "ref_common.h"
#include "ref_ops.h"
#include "rad_host_planes.h"

#include <algorithm>
#include <cmath>
#include <vector>

using namespace ref;
using namespace rad_host_planes;

/* ------------------------------------------------------------------ hc_enter */
/* The wide stream's initial value: hc identical copies of the embedding. Separate from the
 * embedding lookup, whose output width is n. The streams diverge at the first connection, since
 * each block writes into them with different per-stream gains. */
int ref_hc_enter(const RadArgs* a, RadStream) {
    if (!have(a, 2)) return RAD_E_INVAL;
    const RadTensor* x = &a->t[0];
    const RadTensor* h = &a->t[1];
    const int64_t n  = p_int(a, "n", 0);
    const int64_t hc = p_int(a, "hc", 0);
    int64_t hn = 0, total = 0;
    if (n <= 0 || hc <= 1 || !mul2_ok(hc, n, &hn)) return RAD_E_SHAPE;
    const int64_t rows = rows_of(x, n);
    if (rows <= 0 || !mul2_ok(rows, hn, &total) || numel(h) < total) return RAD_E_SHAPE;
    REF_PAR_FOR(total)
    for (int64_t r = 0; r < rows; ++r) {
        const int64_t xb = rowoff(x, r, n), hb = rowoff(h, r, hn);
        const int64_t xs = laststride(x), hs = laststride(h);
        for (int64_t i = 0; i < n; ++i) {
            const float v = ldt(x, xb + i * xs);
            for (int64_t c = 0; c < hc; ++c) stt(h, hb + (c * n + i) * hs, v);
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ hc_read */
int ref_hc_read(const RadArgs* a, RadStream) {
    /* Not `have(a, 6)`: operand 4, the inject weight, is optional (the final mixer has none).
     * Operands 0..3 and 5 are required. */
    if (a->n_t < 6) return RAD_E_INVAL;
    if (!rad_arg_in(a, 0) || !rad_arg_in(a, 1) || !rad_arg_in(a, 2) || !rad_arg_in(a, 3) ||
        !rad_arg_in(a, 5)) return RAD_E_INVAL;
    const RadTensor* h    = &a->t[0];
    const RadTensor* w    = &a->t[1];
    const RadTensor* down = &a->t[2];
    const RadTensor* up   = &a->t[3];
    const RadTensor* injw = t_in(a, 4);          /* absent on the final mixer */
    const RadTensor* x    = &a->t[5];
    const RadTensor* inj  = rad_arg_in(a, 6);    /* an OUT; same optional test */
    const RadTensor* q    = rad_arg_in(a, 7);
    const RadTensor* s    = rad_arg_in(a, 8);
    const RadTensor* rq   = rad_arg_in(a, 9);    /* the rotated fp8 form, for a w4a8h consumer */
    const RadTensor* rs   = rad_arg_in(a, 10);

    const int64_t n  = p_int(a, "n", 0);
    const int64_t hc = p_int(a, "hc", 0);
    const int64_t lr = p_int(a, "lowrank", 0);
    const float  eps = p_f32(a, "eps", 1e-6f);
    const float wadd = p_f32(a, "wadd", 0.0f);
    int64_t hn = 0, rn = 0, rhn = 0, lrhn = 0, hclr = 0, rlr = 0;
    if (n <= 0 || hc <= 1 || lr <= 0 || !mul2_ok(hc, n, &hn) ||
        !mul2_ok(lr, hn, &lrhn) || !mul2_ok(hc, lr, &hclr))
        return RAD_E_SHAPE;

    const int64_t rows = rows_of(h, hn);
    if (rows <= 0 || !mul2_ok(rows, n, &rn) || !mul2_ok(rows, hn, &rhn) ||
        !mul2_ok(rows, lr, &rlr) || numel(x) < rn || numel(w) < hn)
        return RAD_E_SHAPE;
    /* The mixing matrices are plain, or codes and a scale plane joined (ref_planes.h; `mix`
     * e4m3), read element by element as the core's decoder gives them. A plain matrix's dtype is
     * what the gate it feeds is rounded to; a joined one's gates are rounded to h's. */
    ScaledRows jd, ju;
    const bool jdown = is_joined(down), jup = is_joined(up);
    if (jdown) RAD_REF_TRY(scaled_rows(down, lr, hn, &jd));
    else if (numel(down) < lrhn) return RAD_E_SHAPE;
    if (jup) RAD_REF_TRY(scaled_rows(up, hn, lr, &ju));
    else if (numel(up) < lrhn) return RAD_E_SHAPE;
    const uint32_t ddt = jdown ? h->dtype : down->dtype, udt = jup ? h->dtype : up->dtype;
    int64_t hchn = 0, rhc = 0;
    if (injw) {
        if (!mul2_ok(hc, hn, &hchn) || numel(injw) < hchn) return RAD_E_SHAPE;
        /* An inject weight without an inject output would compute scalars nobody reads; refused. */
        if (!inj || !inj->data || !mul2_ok(rows, hc, &rhc) || numel(inj) < rhc)
            return RAD_E_SHAPE;
    }

    int64_t g = 0;
    int64_t ngrp = 0;
    if (q && q->data) {
        g = p_int(a, "group", 0);
        if (g <= 0 || g > n) g = n;
        ngrp = (n - 1) / g + 1;
        int64_t rngrp = 0;
        if (numel(q) < rn || !s || !s->data || !mul2_ok(rows, ngrp, &rngrp) || numel(s) < rngrp)
            return RAD_E_SHAPE;
    }
    /* The rotated form rotates each scale group whole, so the group must be a power of two that
     * tiles the row; no weight block was rotated across padding. The result is the
     * rotated quantiser's (had_quant_act_i8g's at int8 codes) of the stored `x`. */
    int64_t rg = 0;
    if (rq) {
        rg = p_int(a, "group", 0);
        int64_t rrg = 0;
        if (!pow2(rg) || n % rg != 0 || !rs || numel(rq) < rn ||
            !mul2_ok(rows, n / rg, &rrg) || numel(rs) < rrg)
            return RAD_E_SHAPE;
        if (rg > REF_HAD_MAX) return RAD_E_UNSUPPORTED;
    }

    int64_t par_work = REF_PAR_MIN;
    int64_t f2lr = 0;
    if (mul2_ok(2, lr, &f2lr) && f2lr <= INT64_MAX - hc) {
        if (!mul2_ok(rhn, f2lr + hc, &par_work)) par_work = REF_PAR_MIN;
    }
    REF_PAR_FOR(par_work)
    for (int64_t r = 0; r < rows; ++r) {
        const int64_t hb = rowoff(h, r, hn), xb = rowoff(x, r, n);
        const int64_t hs = laststride(h), xs = laststride(x), ws = laststride(w);

        /* ---- grouped norm: one rsqrt per stream over its n, then the full-width gain. N is
         * rounded to h's dtype: upstream's norm returns `.type_as(x)`, so every product reads it
         * rounded. */
        std::vector<float> N((size_t)hn);
        for (int64_t c = 0; c < hc; ++c) {
            double ss = 0.0;
            for (int64_t i = 0; i < n; ++i) {
                const float v = ldt(h, hb + (c * n + i) * hs);
                ss += (double)v * (double)v;
            }
            const float sc = 1.0f / std::sqrt((float)(ss / (double)n) + eps);
            for (int64_t i = 0; i < n; ++i) {
                const int64_t j = c * n + i;
                N[(size_t)j] = round_dt(h->dtype,
                                        ldt(h, hb + j * hs) * sc * (ldt(w, j * ws) + wadd));
            }
        }

        /* ---- read gate: hc*n -> lowrank -> hc*n, silu between and sigmoid after. */
        std::vector<float> d((size_t)lr);
        for (int64_t j = 0; j < lr; ++j) {
            float acc = 0.0f;
            const int64_t db = jdown ? 0 : rowoff(down, j, hn);
            const int64_t ds = laststride(down);
            for (int64_t i = 0; i < hn; ++i)
                acc += N[(size_t)i] * (jdown ? jd.at(j, i) : ldt(down, db + i * ds));
            d[(size_t)j] = round_dt(ddt, act_silu(acc / (float)hc));
        }

        /* ---- the gated mix, averaged over the streams. */
        for (int64_t i = 0; i < n; ++i) {
            float acc = 0.0f;
            for (int64_t c = 0; c < hc; ++c) {
                const int64_t row = c * n + i;
                const int64_t ub = jup ? 0 : rowoff(up, row, lr);
                const int64_t us = laststride(up);
                float gv = 0.0f;
                for (int64_t j = 0; j < lr; ++j)
                    gv += d[(size_t)j] * (jup ? ju.at(row, j) : ldt(up, ub + j * us));
                acc += round_dt(udt, act_sigmoid(gv)) * N[(size_t)row];
            }
            stt(x, xb + i * xs, acc / (float)hc);
        }

        /* ---- per-stream write gates. */
        if (injw && inj) {
            const int64_t ib = rowoff(inj, r, hc), is = laststride(inj);
            for (int64_t c = 0; c < hc; ++c) {
                float acc = 0.0f;
                const int64_t jb = rowoff(injw, c, hn), js = laststride(injw);
                for (int64_t i = 0; i < hn; ++i) acc += N[(size_t)i] * ldt(injw, jb + i * js);
                stt(inj, ib + c * is, 2.0f * act_sigmoid(acc / (float)hc));
            }
        }

        /* ---- optional fp8 form of x, from the stored values. */
        if (q && q->data) {
            const int64_t qb = rowoff(q, r, n), qs = laststride(q);
            for (int64_t gi = 0; gi < ngrp; ++gi) {
                const int64_t k0 = gi * g, k1 = (k0 + g < n) ? k0 + g : n;
                const float sc = q8_group([&](int64_t i) { return ldt(x, xb + (k0 + i) * xs); },
                                           k1 - k0, q->dtype == RAD_I8 ? 127.0f : 448.0f, q,
                                           qb + k0 * qs, qs);
                stt(s, rowoff(s, r, ngrp) + gi * laststride(s), sc);
            }
        }

        /* ---- optional rotated form of x, from the same stored values: E4M3 codes, or int8
         * (had_quant_act_i8g's) where the buffer is. */
        if (rq) {
            float buf[REF_HAD_MAX];
            const int64_t qb = rowoff(rq, r, n), qs = laststride(rq), rgrp = n / rg;
            for (int64_t gi = 0; gi < rgrp; ++gi) {
                const int64_t k0 = gi * rg;
                for (int64_t i = 0; i < rg; ++i) buf[i] = ldt(x, xb + (k0 + i) * xs);
                fwht(buf, rg);
                const float sc = q8_group([&](int64_t i) { return buf[i]; }, rg,
                                           rq->dtype == RAD_I8 ? 127.0f : 448.0f, rq,
                                           qb + k0 * qs, qs);
                stt(rs, rowoff(rs, r, rgrp) + gi * laststride(rs), sc);
            }
        }
    }
    return RAD_OK;
}

namespace {

void hc_write_rows(const RadTensor* y, const RadTensor* inj, const RadTensor* h,
                   int64_t rows, int64_t n, int64_t hc, int64_t hn, int64_t par_work) {
    REF_PAR_FOR(par_work)
    for (int64_t r = 0; r < rows; ++r) {
        const int64_t yb = rowoff(y, r, n), hb = rowoff(h, r, hn), ib = rowoff(inj, r, hc);
        const int64_t ys = laststride(y), hs = laststride(h), is = laststride(inj);
        for (int64_t c = 0; c < hc; ++c) {
            const float gain = ldt(inj, ib + c * is);
            for (int64_t i = 0; i < n; ++i) {
                const int64_t j = hb + (c * n + i) * hs;
                stt(h, j, ldt(h, j) + gain * ldt(y, yb + i * ys));
            }
        }
    }
}

}  /* namespace */

/* ------------------------------------------------------------------ hc_write */
/* h[s] += inj[s] * y for each of the hc streams, in place on the stream the paired read was given
 * (which the read left unchanged). */
int ref_hc_write(const RadArgs* a, RadStream) {
    if (!have(a, 3)) return RAD_E_INVAL;
    const RadTensor* y   = &a->t[0];
    const RadTensor* inj = &a->t[1];
    const RadTensor* h   = &a->t[2];

    const int64_t n  = p_int(a, "n", 0);
    const int64_t hc = p_int(a, "hc", 0);
    int64_t hn = 0, rhn = 0, rhc = 0;
    if (n <= 0 || hc <= 1 || !mul2_ok(hc, n, &hn)) return RAD_E_SHAPE;

    const int64_t rows = rows_of(y, n);
    if (rows <= 0 || !mul2_ok(rows, hn, &rhn) || !mul2_ok(rows, hc, &rhc) ||
        numel(h) < rhn || numel(inj) < rhc)
        return RAD_E_SHAPE;

    hc_write_rows(y, inj, h, rows, n, hc, hn, rhn);
    return RAD_OK;
}

/* ------------------------------------------------------------------ hc_write_read */
/* The previous connection's write fused in front of this read: h[s] += inj_prev[s] * x (x holding the
 * previous block's output on entry), then hc_read of the updated h. Operand 11 is inj_prev; the rest
 * are hc_read's. The oracle is the unfused pair, in order. */
int ref_hc_write_read(const RadArgs* a, RadStream s) {
    if (a->n_t < 12 || !rad_arg_in(a, 0) || !rad_arg_in(a, 5) || !rad_arg_in(a, 11)) return RAD_E_INVAL;
    const RadTensor* h   = &a->t[0];
    const RadTensor* y   = &a->t[5];
    const RadTensor* inj = &a->t[11];
    if (a->n_t > 6 && a->t[6].data && a->t[6].data == inj->data) return RAD_E_INVAL;

    const int64_t n  = p_int(a, "n", 0);
    const int64_t hc = p_int(a, "hc", 0);
    if (n <= 0 || hc <= 1) return RAD_E_SHAPE;
    const int64_t hn = hc * n;
    const int64_t rows = numel(h) / hn;
    if (rows <= 0 || numel(y) < rows * n || numel(inj) < rows * hc) return RAD_E_SHAPE;

    hc_write_rows(y, inj, h, rows, n, hc, hn, rows * hn);
    return ref_hc_read(a, s);
}

/* ------------------------------------------------------------------ hc_project */
/* The control vector's projection: h[row, s*n + i] -= scale * (h . v) * v, for each of the hc
 * streams s, on the rows whose `on` flag is 1.
 *
 * `v` is one layer's unit direction (the engine normalises the file's rows when it uploads them)
 * and `scale` is the norm the file stored for that layer, so this is exactly llama.cpp's
 * `--cvec-mode project` with its `llama_adapter_cvec` (the package's 02-cvec-projection-mode
 * patch): the dot is taken per hyper-connection stream, as `mul_mat` over a [n, hc, tokens] view
 * gives it, and not on the stream mean.
 *
 * A row whose flag is 0 is not touched: no read, no write, so an unprojected request's activations
 * are the stock model's. (A deployment that merely *has* the table loaded is not bit-identical to
 * one without it -- the table's VRAM moves the expert/KV plan -- but that is placement, not this
 * op.)
 *
 * `on` is an int32 per row (core derive.cpp's `projection_on_rows`); the direction is f32. A
 * nonzero `on` also names the row's direction: the n elements at `v + (on - 1)`, so 1 is `v`
 * itself and, with control-vector slots, each row reads its own slot's block of the table `v`
 * points into (contiguous f32 then). */
int ref_hc_project(const RadArgs* a, RadStream) {
    if (!have(a, 3)) return RAD_E_INVAL;
    const RadTensor* h  = &a->t[0];
    const RadTensor* v  = &a->t[1];
    const RadTensor* on = &a->t[2];

    const int64_t n    = p_int(a, "n", 0);
    const int64_t hc   = p_int(a, "hc", 0);
    const int64_t vsep = p_int(a, "vsep", 0);
    const float   sc   = p_f32(a, "scale", 1.0f);
    int64_t hn = 0, rhn = 0, rhc = 0, vspan = 0;
    if (n <= 0 || hc < 1 || vsep < 0 || !mul2_ok(hc, n, &hn)) return RAD_E_SHAPE;   /* hc 1: a plain residual stream */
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
        const int64_t sw = ld_int(on->dtype, on->data, offlin(on, r));
        if (sw == INT64_MIN) return RAD_E_SHAPE;
    }

    /* Rows are independent: each dot is over one row's own streams. The parallel index is the
     * (row, stream) pair, so one row's hc streams may run on different threads without sharing an
     * accumulator. Positive `sw` projects along `v + (sw - 1) + c * vsep`; negative `sw` adds
     * `scale * d` with `d` at `v + (-sw - 1) + c * vsep`. */
    REF_PAR_FOR(rhn)
    for (int64_t k = 0; k < rows * hc; ++k) {
        const int64_t r = k / hc, c = k % hc;
        const int64_t sw = ld_int(on->dtype, on->data, offlin(on, r));
        if (sw == 0) continue;
        const int64_t hb = rowoff(h, r, hn), hs = laststride(h);
        const int64_t vl = laststride(v);
        if (sw < 0) {
            const int64_t vb = rowoff(v, 0, n) + (-sw - 1) + c * vsep;
            for (int64_t i = 0; i < n; ++i) {
                const int64_t j = hb + (c * n + i) * hs;
                stt(h, j, ldt(h, j) + sc * ldt(v, vb + i * vl));
            }
            continue;
        }
        const int64_t vb = rowoff(v, 0, n) + (sw - 1) + c * vsep;   /* this row's direction */
        double acc = 0.0;
        for (int64_t i = 0; i < n; ++i)
            acc += (double) ldt(h, hb + (c * n + i) * hs) * (double) ldt(v, vb + i * vl);
        const float g = (float) (acc * (double) sc);
        for (int64_t i = 0; i < n; ++i) {
            const int64_t j = hb + (c * n + i) * hs;
            stt(h, j, ldt(h, j) - g * ldt(v, vb + i * vl));
        }
    }
    return RAD_OK;
}

static void hc_steer_stream_f64(double* hv, const float* vs, int64_t n, double scale,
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
        /* Exact scale-invariant geodesic cosine rotation in span(h, v_hat):
         *   theta' = theta - min(1, L_d) * (theta - acos(c*))
         *   h' = a * h + b * d, with a = sin(theta') / sin(theta),
         *   b = (L_h / L_d) * (sin(dtheta) / sin(theta)).
         * Exact norm preservation (||h'|| == ||h||), scale-invariant in ||h||,
         * and avoids 1 - c*c cancellation near +/-1. */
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

int ref_hc_cast_route(const RadArgs* a, RadStream) {
    if (!have(a, 4)) return RAD_E_INVAL;
    const RadTensor* h           = &a->t[0];
    const RadTensor* rtbl        = &a->t[1];
    const RadTensor* on          = &a->t[2];
    const RadTensor* seq_route   = &a->t[3];
    const RadTensor* ood_basis   = t_in(a, 4);
    const RadTensor* ood_inv_std = t_in(a, 5);
    const RadTensor* trace_out   = t_in(a, 6);
    const int64_t n = p_int(a, "n", 0), hc = p_int(a, "hc", 0);
    const int64_t n_routes = p_int(a, "n_routes", 0), max_slots = p_int(a, "max_slots", 0);
    const float min_margin = p_f32(a, "min_margin", 0.0f);
    const int64_t ood_rank = p_int(a, "ood_rank", 0);
    const double ood_max_dist = (double)p_f32(a, "ood_max_dist", -1.0f);
    const int64_t ood_norm = p_int(a, "ood_norm", 1);
    if (n <= 0 || hc < 1 || n_routes < 1 || n_routes > 16 || max_slots < 1) return RAD_E_SHAPE;
    const int64_t hn = hc * n;
    const int64_t rows = rows_of(h, hn);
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
        const int64_t flag = ld_int(on->dtype, on->data, offlin(on, r));
        if ((flag & 0xF) != 1) continue;
        const int64_t slot = (flag >> 8) & 0xFFF;
        if (slot < 0 || slot >= max_slots) continue;
        const int64_t hb = rowoff(h, r, hn), hs = laststride(h);
        double ss = 0.0, ss_w = 0.0;
        for (int64_t j = 0; j < hn; ++j) {
            const double d = (double)ldt(h, hb + j * hs) - (double)mu[j];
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
                acc += ((double)ldt(h, hb + j * hs) - (double)mu[j]) * (double)wc[j];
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
                        const double d = (double)ldt(h, hb + j * hs) - (double)mu[j];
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

int ref_hc_cast_add(const RadArgs* a, RadStream) {
    if (!have(a, 5)) return RAD_E_INVAL;
    const RadTensor* h         = &a->t[0];
    const RadTensor* v         = &a->t[1];
    const RadTensor* on        = &a->t[2];
    const RadTensor* seq_route = &a->t[3];
    const RadTensor* rmap      = &a->t[4];
    const RadTensor* ecfg_t    = t_in(a, 5);
    const int64_t n = p_int(a, "n", 0), hc = p_int(a, "hc", 0);
    const int64_t n_routes = p_int(a, "n_routes", 0), n_experts = p_int(a, "n_experts", 0);
    const int64_t max_slots = p_int(a, "max_slots", 0);
    const float sc = p_f32(a, "scale", 1.0f);
    if (n <= 0 || hc < 1 || n_routes < 1 || n_routes > 16 || n_experts < 1 || n_experts > 16 ||
        max_slots < 1)
        return RAD_E_SHAPE;
    const int64_t hn = hc * n;
    const int64_t rows = rows_of(h, hn);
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
    int64_t rhn = REF_PAR_MIN;
    mul2_ok(rows, hn, &rhn);
    REF_PAR_FOR(rhn)
    for (int64_t r = 0; r < rows; ++r) {
        const int64_t flag = ld_int(on->dtype, on->data, offlin(on, r));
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
        if (mode == 0) {
            for (int64_t c = 0; c < hc; ++c) {
                const float* vs = vt + ((int64_t)expert * hc + c) * n;
                for (int64_t i = 0; i < n; ++i) {
                    const int64_t j = hb + (c * n + i) * hs;
                    stt(h, j, ldt(h, j) + sc * vs[i]);
                }
            }
        } else {
            std::vector<double> hv((size_t)n);
            for (int64_t c = 0; c < hc; ++c) {
                const float* vs = vt + ((int64_t)expert * hc + c) * n;
                for (int64_t i = 0; i < n; ++i)
                    hv[(size_t)i] = (double)ldt(h, hb + (c * n + i) * hs);
                bool modified = false;
                hc_steer_stream_f64(hv.data(), vs, n, (double)sc, mode, target, is_cos, &modified);
                if (modified) {
                    for (int64_t i = 0; i < n; ++i)
                        stt(h, hb + (c * n + i) * hs, (float)hv[(size_t)i]);
                }
            }
        }
    }
    return RAD_OK;
}

int ref_hc_token_gate_eval(const RadArgs* a, RadStream) {
    if (!have(a, 5)) return RAD_E_INVAL;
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
    const int64_t rows = rows_of(h, hn);
    if (rows <= 0 || numel(gtbl) < 2 * n_gates * hn || numel(gcfg) < n_gates * 5 ||
        numel(on) < rows || numel(row_gates) < rows * n_gates)
        return RAD_E_SHAPE;
    if (gtbl->dtype != RAD_F32) return RAD_E_DTYPE;
    if (!rad_tensor_is_contiguous(gtbl)) return RAD_E_STRIDE;

    const float* gt = (const float*) gtbl->data;
    const int64_t rgl = laststride(row_gates);
    const int64_t cfgl = laststride(gcfg);

    int64_t work = REF_PAR_MIN;
    mul3_ok(rows, n_gates, hn, &work);
    REF_PAR_FOR(work)
    for (int64_t k = 0; k < rows * n_gates; ++k) {
        const int64_t r = k / n_gates, g = k % n_gates;
        if (((eval_mask >> g) & 1) == 0) continue;
        const int64_t rg_off = rowoff(row_gates, r, n_gates) + g * rgl;
        const int64_t flag   = ld_int(on->dtype, on->data, offlin(on, r));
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
        const int64_t hb = rowoff(h, r, hn), hs = laststride(h);
        const float* mu_g = gt + g * hn;
        const float* c_g  = gt + (n_gates + g) * hn;
        double ss = 0.0, dot = 0.0;
        for (int64_t j = 0; j < hn; ++j) {
            const double d = (double) ldt(h, hb + j * hs) - (double) mu_g[j];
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

int ref_hc_token_gate_pid(const RadArgs* a, RadStream) {
    /* Operand 5 (num_accepted?) is optional; 0..4 and 6 are required. */
    if (!a || a->n_t < 7 || !have(a, 5) || !t_in(a, 6)) return RAD_E_INVAL;
    const RadTensor* row_gates = &a->t[0];
    const RadTensor* pid_cfg   = &a->t[1];
    const RadTensor* gcfg      = &a->t[2];
    const RadTensor* on        = &a->t[3];
    const RadTensor* cu        = &a->t[4];
    const RadTensor* num_acc_t = t_in(a, 5);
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

int ref_hc_token_gate_add(const RadArgs* a, RadStream) {
    if (!have(a, 3)) return RAD_E_INVAL;
    const RadTensor* h         = &a->t[0];
    const RadTensor* v         = &a->t[1];
    const RadTensor* row_gates = &a->t[2];
    const RadTensor* gsteer_t  = t_in(a, 3);

    const int64_t n         = p_int(a, "n", 0);
    const int64_t hc        = p_int(a, "hc", 0);
    const int64_t n_gates   = p_int(a, "n_gates", 0);
    const float   sc        = p_f32(a, "scale", 1.0f);
    const int32_t gate_mask = (int32_t)p_int(a, "gate_mask", -1);
    if (n <= 0 || hc < 1 || n_gates < 1 || n_gates > RAD_CONTROL_VECTOR_MAX_TOKEN_GATES)
        return RAD_E_SHAPE;
    const int64_t hn   = hc * n;
    const int64_t rows = rows_of(h, hn);
    if (rows <= 0 || numel(v) < n_gates * hn || numel(row_gates) < rows * n_gates)
        return RAD_E_SHAPE;
    if (gsteer_t && numel(gsteer_t) < n_gates * 4) return RAD_E_SHAPE;
    if (v->dtype != RAD_F32 || (gsteer_t && gsteer_t->dtype != RAD_F32)) return RAD_E_DTYPE;
    if (!rad_tensor_is_contiguous(v) || (gsteer_t && !rad_tensor_is_contiguous(gsteer_t)))
        return RAD_E_STRIDE;

    const float* vt = (const float*) v->data;
    const float* gs = gsteer_t ? (const float*) gsteer_t->data : nullptr;
    const int64_t rgl = laststride(row_gates);

    int64_t rhn = REF_PAR_MIN;
    mul2_ok(rows, hn, &rhn);
    REF_PAR_FOR(rhn)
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
        if (all_mode0) {
            for (int64_t i = 0; i < n; ++i) {
                float delta = 0.0f;
                for (int64_t g = 0; g < n_gates; ++g)
                    if (alpha[g] != 0.0f) delta += alpha[g] * vt[((g * hc + c) * n) + i];
                const int64_t j = hb + (c * n + i) * hs;
                stt(h, j, ldt(h, j) + sc * delta);
            }
        } else {
            std::vector<double> hv((size_t)n);
            for (int64_t i = 0; i < n; ++i)
                hv[(size_t)i] = (double)ldt(h, hb + (c * n + i) * hs);
            bool modified = false;
            for (int64_t g = 0; g < n_gates; ++g) {
                if (alpha[g] == 0.0f) continue;
                const int mode = gs ? (int)gs[g * 4 + 1] : 0;
                const double tgt = gs ? (double)gs[g * 4 + 2] : 0.0;
                const int is_cos = gs ? (int)gs[g * 4 + 3] : 0;
                const float* vs = vt + ((g * hc + c) * n);
                hc_steer_stream_f64(hv.data(), vs, n, (double)sc * (double)alpha[g],
                                    mode, tgt, is_cos, &modified);
            }
            if (modified) {
                for (int64_t i = 0; i < n; ++i)
                    stt(h, hb + (c * n + i) * hs, (float)hv[(size_t)i]);
            }
        }
    }
    return RAD_OK;
}

int ref_hc_cast_tgate_add(const RadArgs* a, RadStream) {
    if (!have(a, 7)) return RAD_E_INVAL;
    const RadTensor* h         = &a->t[0];
    const RadTensor* v         = &a->t[1];
    const RadTensor* on        = &a->t[2];
    const RadTensor* seq_route = &a->t[3];
    const RadTensor* rmap      = &a->t[4];
    const RadTensor* tv        = &a->t[5];
    const RadTensor* row_gates = &a->t[6];
    const RadTensor* ecfg_t    = t_in(a, 7);
    const RadTensor* gsteer_t  = t_in(a, 8);

    const int64_t n = p_int(a, "n", 0), hc = p_int(a, "hc", 0);
    const int64_t n_routes = p_int(a, "n_routes", 0), n_experts = p_int(a, "n_experts", 0);
    const int64_t max_slots = p_int(a, "max_slots", 0), n_gates = p_int(a, "n_gates", 0);
    const float sc = p_f32(a, "scale", 1.0f), tsc = p_f32(a, "tscale", 1.0f);
    const int32_t gate_mask = (int32_t)p_int(a, "gate_mask", -1);
    if (n <= 0 || hc < 1 || n_routes < 1 || n_routes > 16 || n_experts < 1 || n_experts > 16 ||
        max_slots < 1 || n_gates < 1 || n_gates > RAD_CONTROL_VECTOR_MAX_TOKEN_GATES)
        return RAD_E_SHAPE;
    const int64_t hn = hc * n;
    const int64_t rows = rows_of(h, hn);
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

    int64_t rhn = REF_PAR_MIN;
    mul2_ok(rows, hn, &rhn);
    REF_PAR_FOR(rhn)
    for (int64_t k = 0; k < rows * hc; ++k) {
        const int64_t r = k / hc, c = k % hc;
        int32_t expert = -1;
        if (sc != 0.0f) {
            const int64_t flag = ld_int(on->dtype, on->data, offlin(on, r));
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
        std::vector<double> hv((size_t)n);
        for (int64_t i = 0; i < n; ++i)
            hv[(size_t)i] = (double)ldt(h, hb + (c * n + i) * hs);
        bool modified = false;
        if (expert >= 0) {
            const int mode = ec ? (int)ec[expert * 4 + 0] : 0;
            const double tgt = ec ? (double)ec[expert * 4 + 1] : 0.0;
            const int is_cos = ec ? (int)ec[expert * 4 + 2] : 0;
            const float* vs = vt + ((int64_t)expert * hc + c) * n;
            hc_steer_stream_f64(hv.data(), vs, n, (double)sc, mode, tgt, is_cos, &modified);
        }
        if (any_tg) {
            for (int64_t g = 0; g < n_gates; ++g) {
                if (alpha[g] == 0.0f) continue;
                const int mode = gs ? (int)gs[g * 4 + 1] : 0;
                const double tgt = gs ? (double)gs[g * 4 + 2] : 0.0;
                const int is_cos = gs ? (int)gs[g * 4 + 3] : 0;
                const float* vs = tvt + ((g * hc + c) * n);
                hc_steer_stream_f64(hv.data(), vs, n, (double)tsc * (double)alpha[g],
                                    mode, tgt, is_cos, &modified);
            }
        }
        if (modified) {
            for (int64_t i = 0; i < n; ++i)
                stt(h, hb + (c * n + i) * hs, (float)hv[(size_t)i]);
        }
    }
    return RAD_OK;
}

/* ================================================================== mtp_enter
 *
 * The multi-token-prediction head's entry for a model whose residual stream is `hc` wide.
 *
 * A pre-norm MTP head (Qwen3.5, Qwen3-Next, DeepSeek-V3) joins the trunk's hidden state and the
 * next token's embedding with one `fc` over their concatenation (the architecture's MTP block:
 * two rmsnorms into one buffer, one gemm_nt). Qwen4-Exp's hidden state is the wide stream and the
 * checkpoint carries two square matrices,
 *
 *     mtp.fc_hidden.weight        [n, n]        mtp.pre_fc_norm_hidden.weight       [hc * n]
 *     mtp.fc_embedding.weight     [n, n]        mtp.pre_fc_norm_embedding.weight    [n]
 *
 * so the hidden half is `fc_h` applied to each of the hc sub-streams (upstream's
 * `.unflatten(-1, (hc_count, hidden_size))` idiom) and the embedding half is one n-wide product
 * added into all of them, the broadcast the trunk enters the stream with (`hidden_states.repeat`).
 *
 *     rs_e      = rsqrt(mean(e^2) + eps)
 *     ne[j]     = e[j] * rs_e * (w_e[j] + wadd)
 *     fe[i]     = sum_j fc_e[i][j] * ne[j]
 *     rs[k]     = rsqrt(mean(h[k*n .. k*n+n)^2) + eps)          -- `ngroup` == hc
 *     nh[k][j]  = h[k*n+j] * rs[k] * (w_h[k*n+j] + wadd)
 *     x[k*n+i]  = sum_j fc_h[i][j] * nh[k][j] + fe[i]
 *
 * One op rather than six because the intermediates are different views of the same bytes and the
 * ABI has no reinterpreting view: `nh` is [M*hc, n] to the GEMM and [M, hc*n] to the norm, while
 * core/runtime/issue.cpp only narrows dim 0 or the last dimension with strides unchanged, so a
 * row-pitch change is inexpressible. It also saves launches in the latency-critical draft round.
 *
 * `ngroup` is the one thing the checkpoint does not say: a [hc * n] gain fits both a grouped norm
 * (hc rsqrts, one per sub-stream, as Qwen4ExpTextGatedResidual does) and a flat one (one rsqrt over
 * the wide row). No per-op oracle can tell them apart; the draft acceptance rate can. `ngroup`
 * makes it a declare-time choice.
 */
int ref_mtp_enter(const RadArgs* a, RadStream) {
    if (!have(a, 7)) return RAD_E_INVAL;
    const RadTensor* h    = &a->t[0];
    const RadTensor* e    = &a->t[1];
    const RadTensor* w_h  = &a->t[2];
    const RadTensor* w_e  = &a->t[3];
    const RadTensor* fc_h = &a->t[4];
    const RadTensor* fc_e = &a->t[5];
    const RadTensor* x    = &a->t[6];

    const int64_t n   = p_int(a, "n", 0);
    const int64_t hc  = p_int(a, "hc", 0);
    const float  eps  = p_f32(a, "eps", 1e-6f);
    const float  wadd = p_f32(a, "wadd", 0.0f);
    int64_t ngroup    = p_int(a, "ngroup", hc);
    int64_t hn = 0, rn = 0, rhn = 0, nn = 0;
    if (n <= 0 || hc <= 1 || !mul2_ok(hc, n, &hn) || !mul2_ok(n, n, &nn)) return RAD_E_SHAPE;
    if (ngroup != 1 && ngroup != hc) return RAD_E_SHAPE;

    const int64_t rows = rows_of(h, hn);
    if (rows <= 0 || !mul2_ok(rows, n, &rn) || !mul2_ok(rows, hn, &rhn) ||
        numel(e) < rn || numel(x) < rhn)
        return RAD_E_SHAPE;
    if (numel(w_h) < hn || numel(w_e) < n) return RAD_E_SHAPE;
    /* The fc matrices are plain, or codes and a scale plane joined (`fc` e4m3), as hc_read's. */
    ScaledRows jh, je;
    const bool jfh = is_joined(fc_h), jfe = is_joined(fc_e);
    if (jfh) RAD_REF_TRY(scaled_rows(fc_h, n, n, &jh));
    else if (numel(fc_h) < nn) return RAD_E_SHAPE;
    if (jfe) RAD_REF_TRY(scaled_rows(fc_e, n, n, &je));
    else if (numel(fc_e) < nn) return RAD_E_SHAPE;

    int64_t par_work = REF_PAR_MIN;
    if (!mul2_ok(rhn, n, &par_work)) par_work = REF_PAR_MIN;
    REF_PAR_FOR(par_work)
    for (int64_t r = 0; r < rows; ++r) {
        const int64_t hb = rowoff(h, r, hn), eb = rowoff(e, r, n), xb = rowoff(x, r, hn);
        const int64_t hs = laststride(h), es = laststride(e), xs = laststride(x);
        const int64_t whs = laststride(w_h), wes = laststride(w_e);

        /* ---- embedding half: one norm and one n-wide product, shared by every stream. */
        double ss = 0.0;
        for (int64_t i = 0; i < n; ++i) {
            const float v = ldt(e, eb + i * es);
            ss += (double)v * (double)v;
        }
        const float rse = 1.0f / std::sqrt((float)(ss / (double)n) + eps);
        std::vector<float> ne((size_t)n);
        for (int64_t i = 0; i < n; ++i)
            ne[(size_t)i] = round_dt(e->dtype,
                                     ldt(e, eb + i * es) * rse * (ldt(w_e, i * wes) + wadd));

        std::vector<float> fe((size_t)n);
        for (int64_t i = 0; i < n; ++i) {
            float acc = 0.0f;
            const int64_t fb = jfe ? 0 : rowoff(fc_e, i, n);
            const int64_t fs = laststride(fc_e);
            for (int64_t j = 0; j < n; ++j)
                acc += ne[(size_t)j] * (jfe ? je.at(i, j) : ldt(fc_e, fb + j * fs));
            fe[(size_t)i] = acc;
        }

        /* ---- hidden half: the norm (grouped, or flat per `ngroup`), then the same square matrix
         * over each stream. */
        float flat = 0.0f;
        if (ngroup == 1) {
            double sw = 0.0;
            for (int64_t j = 0; j < hn; ++j) {
                const float v = ldt(h, hb + j * hs);
                sw += (double)v * (double)v;
            }
            flat = 1.0f / std::sqrt((float)(sw / (double)hn) + eps);
        }

        std::vector<float> nh((size_t)n);
        for (int64_t c = 0; c < hc; ++c) {
            float sc = flat;
            if (ngroup != 1) {
                double sk = 0.0;
                for (int64_t i = 0; i < n; ++i) {
                    const float v = ldt(h, hb + (c * n + i) * hs);
                    sk += (double)v * (double)v;
                }
                sc = 1.0f / std::sqrt((float)(sk / (double)n) + eps);
            }
            for (int64_t i = 0; i < n; ++i) {
                const int64_t j = c * n + i;
                nh[(size_t)i] = round_dt(h->dtype,
                                         ldt(h, hb + j * hs) * sc * (ldt(w_h, j * whs) + wadd));
            }
            for (int64_t i = 0; i < n; ++i) {
                float acc = 0.0f;
                const int64_t fb = jfh ? 0 : rowoff(fc_h, i, n);
                const int64_t fs = laststride(fc_h);
                for (int64_t j = 0; j < n; ++j)
                    acc += nh[(size_t)j] * (jfh ? jh.at(i, j) : ldt(fc_h, fb + j * fs));
                stt(x, xb + (c * n + i) * xs, acc + fe[(size_t)i]);
            }
        }
    }
    return RAD_OK;
}
