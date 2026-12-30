/* avx_gen.cpp -- the image generator's ops (docs/OPS.md, "Image generation") except
 * attn_prefix_self (avx_gen_attn.cpp): the diffusion transformer's adaptive norms and gated
 * residual, the timestep embedding, the per-image latent lanes and the flow-matching sampler, and
 * the image decoder's convolution, channel norm, resampling shortcuts and pixel output; and a video
 * generator's modulated RMS norms and sampler step ("Video generation").
 *
 * Each op rounds where libref/ref_gen.cpp rounds, which is where the upstream bf16 model stores a
 * tensor. Rows are computed in f32 scratch and every such rounding is a pass through the stored
 * dtype (`narrow_row`), so a fused kernel produces the bytes of the unfused chain.
 *
 * Bit-exact with libref, not only within tolerance: randn_lanes, flow_euler and flow_x0_step (a
 * seed gives the same picture on every plugin, and the sampler's state feeds every later step),
 * gate_add, chan_affine, to_rgba8, s2d_avg_add, d2s_add, the lane copies and timestep_embed.
 * Where libref multiplies and then adds in two roundings, `keep` stops the compiler from fusing
 * the pair (this plugin is built with -ffp-contract=fast, libref without contraction). The norms
 * reduce in a different order from libref's and are held to the tolerance table.
 *
 * Per-entry tables (a sequence's modulation row, its tanh gate) are built once per launch before
 * the parallel region, in scratch_raw; the row loops use only scratch_f32 / _b / _c, so the
 * calling thread's table is never reallocated under its readers.
 */
#include "avx_vec.h"
#include "avx_common.h"
#include "rad_philox.h"

#include <algorithm>
#include <vector>

using namespace avx;

#include "avx_had.h"

namespace avx {
inline namespace AVX_SUFFIX {
/* gemm_nt's product over operands assembled by a composite kernel (avx_gemm.cpp). */
int gemm_nt_into(const RadTensor* A, const RadTensor* B, const RadTensor* bias, const RadTensor* Y,
                 int64_t M, int64_t N, int64_t K);
}  /* inline namespace AVX_SUFFIX */
}  /* namespace avx */

namespace {

/* An entry's flags (docs/OPS.md, flow_euler): RadGenBatch's RAD_GEN_F_* values, restated as
 * libref restates them, since a kernel library compiles against rad_abi.h only. */
enum { kFirst = 1, kInpaint = 2, kPreview = 4, kInit = 32 };

/* Entry `i` of a cu_seqlens operand, and the entry owning row `r` (libref's linear scan). */
inline int64_t cu_at(const RadTensor* cu, int64_t i) { return ldi(cu, offlin(cu, i)); }
inline int64_t seq_of(const RadTensor* cu, int64_t n_seq, int64_t r) {
    int64_t s = 0;
    while (s + 1 < n_seq && cu_at(cu, s + 1) <= r) ++s;
    return s;
}

/* v[0, n) rounded through dtype `dt` in place, as a store and reload rounds it. `tmp` holds n
 * floats. */
inline void narrow_row(uint32_t dt, float* v, int64_t n, float* tmp) {
    if (dt == RAD_F32) return;
    row_from_f32(dt, v, tmp, n);
    row_to_f32(dt, tmp, v, n);
}

/* A value the compiler may not fuse into the next add. */
#if AVX_LEVEL == 0
inline vf keep(vf x) { __asm__("" : "+x"(x)); return x; }
#elif AVX_LEVEL == 3
inline vf keep(vf x) { __asm__("" : "+v"(x)); return x; }
inline float keep(float x) { __asm__("" : "+v"(x)); return x; }
#else
inline vf keep(vf x) { __asm__("" : "+x"(x)); return x; }
inline float keep(float x) { __asm__("" : "+x"(x)); return x; }
#endif

/* Sum of (x[i] - mean)^2 with four accumulators: layer norm's second pass. */
inline float dev_sumsq(const float* x, float mean, int64_t n) {
    const vf vm = vf_set1(mean);
    vf a0 = vf_zero(), a1 = vf_zero(), a2 = vf_zero(), a3 = vf_zero();
    int64_t i = 0;
    for (; i + 4 * VF_N <= n; i += 4 * VF_N) {
        const vf d0 = vf_sub(vf_loadu(x + i), vm), d1 = vf_sub(vf_loadu(x + i + VF_N), vm);
        const vf d2 = vf_sub(vf_loadu(x + i + 2 * VF_N), vm);
        const vf d3 = vf_sub(vf_loadu(x + i + 3 * VF_N), vm);
        a0 = vf_fma(d0, d0, a0);
        a1 = vf_fma(d1, d1, a1);
        a2 = vf_fma(d2, d2, a2);
        a3 = vf_fma(d3, d3, a3);
    }
    for (; i + VF_N <= n; i += VF_N) {
        const vf d = vf_sub(vf_loadu(x + i), vm);
        a0 = vf_fma(d, d, a0);
    }
    float s = vf_hsum(vf_add(vf_add(a0, a1), vf_add(a2, a3)));
    for (; i < n; ++i) { const float d = x[i] - mean; s += d * d; }
    return s;
}

/* out = (x - mean) * rs: the normalised row before its rounding, as libref forms it. */
inline void center_scale(const float* x, float mean, float rs, float* out, int64_t n) {
    const vf vm = vf_set1(mean), vr = vf_set1(rs);
    int64_t i = 0;
    for (; i + VF_N <= n; i += VF_N) vf_storeu(out + i, vf_mul(vf_sub(vf_loadu(x + i), vm), vr));
    for (; i < n; ++i) out[i] = (x[i] - mean) * rs;
}

inline void mul_rows(float* v, const float* w, int64_t n) {
    int64_t i = 0;
    for (; i + VF_N <= n; i += VF_N) vf_storeu(v + i, vf_mul(vf_loadu(v + i), vf_loadu(w + i)));
    for (; i < n; ++i) v[i] *= w[i];
}

inline void mul_into(float* out, const float* a, const float* b, int64_t n) {
    int64_t i = 0;
    for (; i + VF_N <= n; i += VF_N) vf_storeu(out + i, vf_mul(vf_loadu(a + i), vf_loadu(b + i)));
    for (; i < n; ++i) out[i] = a[i] * b[i];
}

inline void add_rows(float* v, const float* w, int64_t n) {
    int64_t i = 0;
    for (; i + VF_N <= n; i += VF_N) vf_storeu(v + i, vf_add(vf_loadu(v + i), vf_loadu(w + i)));
    for (; i < n; ++i) v[i] += w[i];
}

/* An entry's modulation row through `f`, rounded to `dt`, for every entry: [n_seq][n] floats in
 * scratch_raw. `s` is [n_seq, >= n] at its own row pitch (a column slice of the shared
 * modulation projection), read as libref reads it. `f` 0 is 1 + s, 1 is tanh(s), the exact libm
 * tanh: a gate is per entry and column, so n_seq * n tanh calls per launch, not one per element.
 * `f` 2 is s itself, unrounded. */
float* entry_rows(const RadTensor* s, int64_t n_seq, int64_t n, uint32_t dt, int f) {
    float* t = (float*)scratch_raw((size_t)(n_seq * n + 16) * sizeof(float));
    const int64_t rs = row_stride(s, n), cs = laststride(s);
    for (int64_t e = 0; e < n_seq; ++e) {
        float* row = t + e * n;
        for (int64_t i = 0; i < n; ++i) {
            const float v = ldt(s, e * rs + i * cs);
            row[i] = f == 2 ? v : narrow1(dt, f ? sc_tanh(v) : 1.0f + v);
        }
    }
    return t;
}

/* A row copied between operands, converted through f32 as libref's element loop is. Whole-byte
 * float rows of one dtype are copied as bytes, which is the same thing for every non-NaN value. */
inline void copy_row(const RadTensor* src, int64_t sb, const RadTensor* dst, int64_t db, int64_t n,
                     float* scr) {
    const uint32_t dt = src->dtype;
    const bool flt = dt == RAD_F32 || dt == RAD_BF16 || dt == RAD_F16 || dt == RAD_F8E4M3 ||
                     dt == RAD_F8E5M2;
    if (flt && dt == dst->dtype && laststride(src) == 1 && laststride(dst) == 1) {
        const size_t w = (size_t)(rad_dtype_bits(dt) / 8);
        std::memcpy((char*)dst->data + (size_t)db * w, (const char*)src->data + (size_t)sb * w,
                    (size_t)n * w);
        return;
    }
    out_row(dst, db, n, in_row(src, sb, n, scr));
}

/* Elements [e0, e0 + cnt) of `seed`'s normal stream into out (abi/rad_philox.h): the same
 * arithmetic as rad_philox_normal, with one Philox block and one log per element pair instead of
 * one each per element. */
void philox_normals(uint64_t seed, uint64_t e0, int64_t cnt, float* out) {
    uint64_t e = e0;
    int64_t i = 0;
    while (i < cnt) {
        const uint64_t g = e >> 2;
        uint32_t c[4] = { (uint32_t)g, (uint32_t)(g >> 32), 0u, 0u };
        rad_philox4x32_10(c, (uint32_t)seed, (uint32_t)(seed >> 32));
        for (int pair = (int)((e & 3u) >> 1); pair < 2 && i < cnt; ++pair) {
            const uint32_t wa = c[pair * 2], wb = c[pair * 2 + 1];
            const float ua = ((float)(wa >> 8) + 0.5f) * (1.0f / 16777216.0f);
            const float ub = ((float)(wb >> 8) + 0.5f) * (1.0f / 16777216.0f);
            const float r = sqrtf(-2.0f * logf(ua));
            const float t = 6.28318530717958647692f * ub;
            if ((e & 1u) == 0) { out[i++] = r * cosf(t); ++e; }
            if (i < cnt) { out[i++] = r * sinf(t); ++e; }
        }
    }
}

inline uint64_t seed_of(const RadTensor* seed, int64_t e) {
    return (uint64_t)(uint32_t)ldi(seed, offlin(seed, 2 * e)) |
           ((uint64_t)(uint32_t)ldi(seed, offlin(seed, 2 * e + 1)) << 32);
}

/* The bf16 values of a space-separated list (libref's parse_list), or with `bf16` false its f32
 * values: up to `cap` into out. */
int64_t parse_list(const char* s, float* out, int64_t cap, bool bf16 = true) {
    int64_t k = 0;
    while (s && *s) {
        char* end = nullptr;
        const double v = std::strtod(s, &end);
        if (end == s) break;
        if (k < cap) out[k] = bf16 ? narrow1(RAD_BF16, (float)v) : (float)v;
        ++k;
        s = end;
    }
    return k;
}

}  /* namespace */

/* ------------------------------------------------------------------ ln_mod */
/* y = bf16( bf16(LN(x)) * bf16(1 + s[seq]) ), the roundings in y's dtype. */
AVX_KERNEL(ln_mod) {
    if (!rad_args_have(a, 4)) return RAD_E_INVAL;
    const RadTensor *X = &a->t[0], *S = &a->t[1], *cu = &a->t[2], *Y = &a->t[3];
    const int64_t n = p_int(a, "n", 0);
    const float eps = p_f32(a, "eps", 1e-6f);
    if (n <= 0) return RAD_E_SHAPE;
    const int64_t rows = rows_of(Y, n), n_seq = numel(cu) - 1;
    if (rows <= 0 || n_seq <= 0 || rows_of(X, n) < rows || rows_of(S, n) < n_seq)
        return RAD_E_SHAPE;
    const float* gain = entry_rows(S, n_seq, n, Y->dtype, 0);

    AVX_PARALLEL_FOR_IF(rows * n >= AVX_PAR_MIN)
    for (int64_t r = 0; r < rows; ++r) {
        float* buf = scratch_f32((size_t)(3 * n + 48));
        float *xs = buf, *d = buf + n + 16, *tmp = d + n + 16;
        const float* xv = in_row(X, rowoff(X, r, n), n, xs);
        const float mean = row_sum(xv, n) / (float)n;
        const float rs = 1.0f / std::sqrt(dev_sumsq(xv, mean, n) / (float)n + eps);
        center_scale(xv, mean, rs, d, n);
        narrow_row(Y->dtype, d, n, tmp);
        mul_rows(d, gain + seq_of(cu, n_seq, r) * n, n);
        out_row(Y, rowoff(Y, r, n), n, d);
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ gate_add */
/* x = bf16( x + bf16( bf16(tanh(g[seq])) * y ) ), the roundings in x's dtype; with `act` none the
 * gate is g itself, unrounded. */
AVX_KERNEL(gate_add) {
    if (!rad_args_have(a, 4)) return RAD_E_INVAL;
    const RadTensor *Yv = &a->t[0], *G = &a->t[1], *cu = &a->t[2], *X = &a->t[3];
    const int64_t n = p_int(a, "n", 0);
    static const char* kActs[] = { "tanh", "none" };
    const int act = p_enum(a, "act", kActs, 2, 0);
    if (act < 0 || act > 1) return RAD_E_INVAL;
    if (n <= 0) return RAD_E_SHAPE;
    const int64_t rows = rows_of(Yv, n), n_seq = numel(cu) - 1;
    if (rows <= 0 || n_seq <= 0 || rows_of(X, n) < rows || rows_of(G, n) < n_seq)
        return RAD_E_SHAPE;
    const float* gate = entry_rows(G, n_seq, n, X->dtype, act ? 2 : 1);

    AVX_PARALLEL_FOR_IF(rows * n >= AVX_PAR_MIN)
    for (int64_t r = 0; r < rows; ++r) {
        float* buf = scratch_f32((size_t)(4 * n + 64));
        float *ys = buf, *xs = buf + n + 16, *p = xs + n + 16, *tmp = p + n + 16;
        const float* yv = in_row(Yv, rowoff(Yv, r, n), n, ys);
        const float* xv = in_row(X, rowoff(X, r, n), n, xs);
        const float* t = gate + seq_of(cu, n_seq, r) * n;
        mul_into(p, t, yv, n);
        narrow_row(X->dtype, p, n, tmp);
        add_rows(p, xv, n);
        out_row(X, rowoff(X, r, n), n, p);
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ rms_mod */
/* Adaptive RMS/Layer/none norm with optional gated residual and shift/scale modulation.
 * Every rounding matches libref's arithmetic; the per-entry modulation rows and gain are built
 * once per launch. */
namespace {

int rms_mod_run(const RadArgs* a, bool had_i8g) {
    if (!a || !a->t || a->n_t < (had_i8g ? 8 : 7)) return RAD_E_INVAL;
    const RadTensor *Yv = rad_arg_in(a, 0), *G = rad_arg_in(a, 1), *S = rad_arg_in(a, 2);
    const RadTensor *W = rad_arg_in(a, 3), *cu = rad_arg_in(a, 4), *X = rad_arg_in(a, 5);
    const RadTensor *Q = had_i8g ? rad_arg_in(a, 6) : nullptr;
    const RadTensor *SC = had_i8g ? rad_arg_in(a, 7) : nullptr;
    const RadTensor* Z = had_i8g ? rad_arg_in(a, 8) : rad_arg_in(a, 6);
    const RadTensor* cm = rad_arg_in(a, had_i8g ? 9 : 7);
    if (!S || !cu || !X || (had_i8g ? (!Q || !SC) : !Z)) return RAD_E_INVAL;
    const int64_t n = p_int(a, "n", 0), grp = had_i8g ? p_int(a, "group", 0) : 1;
    const bool gated = p_int(a, "gated", 0) != 0;
    const float eps = p_f32(a, "eps", 1e-6f);
    const float wadd = p_f32(a, "wadd", 0.0f);
    const bool once = p_int(a, "norm_once", 0) != 0;
    const char* nk = p_str(a, "norm", "rms");
    const bool layer = std::strcmp(nk, "layer") == 0, none = std::strcmp(nk, "none") == 0;
    if ((!layer && !none && std::strcmp(nk, "rms") != 0) || (none && W)) return RAD_E_INVAL;
    if (n <= 0 || grp <= 0 || n % grp || (had_i8g && !pow2(grp)) || (gated && (!Yv || !G)))
        return RAD_E_SHAPE;
    if (had_i8g && Q->dtype != RAD_I8) return RAD_E_DTYPE;
    if (had_i8g && grp > AVX_HAD_MAX) return RAD_E_UNSUPPORTED;
    const int64_t rows = rows_of(had_i8g ? Q : Z, n), n_seq = numel(cu) - 1, ngrp = n / grp;
    if (cm && (cm->dtype != RAD_I32 || numel(cm) < n_seq)) return RAD_E_SHAPE;
    if (rows <= 0 || n_seq <= 0 || rows_of(X, n) < rows || (W && numel(W) < n) ||
        (!cm && numel(S) < n_seq * 2 * n))
        return RAD_E_SHAPE;
    if (gated && (rows_of(Yv, n) < rows || (!cm && numel(G) < n_seq * n))) return RAD_E_SHAPE;
    if (had_i8g && (numel(SC) < rows * ngrp || (Z && rows_of(Z, n) < rows))) return RAD_E_SHAPE;
    if (cm) {
        const int64_t s_rows = rows_of(S, 2 * n), g_rows = gated ? rows_of(G, n) : 0;
        for (int64_t i = 0; i < n_seq; ++i) {
            const int64_t col = ldi(cm, offlin(cm, i));
            if (col < 0 || col >= s_rows || (gated && col >= g_rows)) return RAD_E_SHAPE;
        }
    }
    const uint32_t dt = had_i8g ? (Z ? Z->dtype : X->dtype) : Z->dtype;
    /* The tables from one scratch_raw call, [gain | shift | gate] a sequence and the weight row:
     * a second call may reallocate the first. */
    const int64_t tw = gated ? 3 * n : 2 * n;
    float* tabs = (float*)scratch_raw((size_t)(n_seq * tw + n + 32) * sizeof(float));
    {
        const int64_t s_rs = row_stride(S, 2 * n), s_cs = laststride(S);
        const int64_t g_rs = gated ? row_stride(G, n) : 0, g_cs = gated ? laststride(G) : 0;
        for (int64_t e = 0; e < n_seq; ++e) {
            const int64_t col = cm ? ldi(cm, offlin(cm, e)) : e;  /* the sequence's table row */
            for (int64_t i = 0; i < n; ++i) {
                float* row = tabs + e * tw;
                row[i] = narrow1(dt, 1.0f + ldt(S, col * s_rs + (n + i) * s_cs));
                row[n + i] = ldt(S, col * s_rs + i * s_cs);
                if (gated) row[2 * n + i] = ldt(G, col * g_rs + i * g_cs);
            }
        }
        for (int64_t i = 0; i < n; ++i)
            tabs[n_seq * tw + i] = W ? ldt(W, i * laststride(W)) + wadd : 1.0f;
    }
    const float* wrow = tabs + n_seq * tw;

    AVX_PARALLEL_FOR_IF(rows * n >= AVX_PAR_MIN)
    for (int64_t r = 0; r < rows; ++r) {
        float* buf = scratch_f32((size_t)(5 * n + 80));
        float *xs = buf, *v = buf + n + 16, *o = v + n + 16, *codes = o + n + 16;
        float* tmp = codes + n + 16;
        const float* ent = tabs + seq_of(cu, n_seq, r) * tw;
        const float* xv = in_row(X, rowoff(X, r, n), n, xs);
        if (gated) {
            const float* yv = in_row(Yv, rowoff(Yv, r, n), n, codes);
            mul_into(v, ent + 2 * n, yv, n);
            narrow_row(X->dtype, v, n, tmp);
            add_rows(v, xv, n);
            narrow_row(X->dtype, v, n, tmp);
            out_row(X, rowoff(X, r, n), n, v);
        } else {
            std::memcpy(v, xv, (size_t)n * sizeof(float));
        }
        if (layer) {
            /* Centred first, the mean an f32 sum in ascending order (libref's). */
            float mu = 0.0f;
            for (int64_t k = 0; k < n; ++k) mu += v[k];
            mu /= (float)n;
            for (int64_t k = 0; k < n; ++k) v[k] -= mu;
        }
        /* `none`: no norm, the residual as it is (libref's n2 = x). */
        const float rs = none ? 1.0f : 1.0f / std::sqrt(row_sumsq(v, n) / (float)n + eps);
        const vf vr = vf_set1(rs);
        int64_t i = 0;
        for (; i + VF_N <= n; i += VF_N) vf_storeu(o + i, vf_mul(vf_loadu(v + i), vr));
        for (; i < n; ++i) o[i] = v[i] * rs;
        if (W) {
            if (!once) narrow_row(dt, o, n, tmp);
            mul_rows(o, wrow, n);
        }
        narrow_row(dt, o, n, tmp);
        mul_rows(o, ent, n);
        narrow_row(dt, o, n, tmp);
        add_rows(o, ent + n, n);
        if (!had_i8g) {
            out_row(Z, rowoff(Z, r, n), n, o);
            continue;
        }
        narrow_row(dt, o, n, tmp);
        if (Z) out_row(Z, rowoff(Z, r, n), n, o);
        const int64_t rw = grp > 128 ? 128 : grp;
        fwht_row(o, n, rw);
        fp8_emit(o, codes, n, grp, Q, SC, nullptr, r);
    }
    return RAD_OK;
}

}  /* namespace */

AVX_KERNEL(rms_mod) { return rms_mod_run(a, false); }
AVX_KERNEL(rms_mod_had_quant_i8g) { return rms_mod_run(a, true); }
/* ------------------------------------------------------------------ timestep_embed */
/* y[m] = [cos(t' f_0) .. cos(t' f_{h-1}) | sin(t' f_0) .. sin(t' f_{h-1})] with libref's libm
 * calls: a pass embeds one row per entry, so this is a few thousand transcendentals. With
 * `curve` = G > 0 and a [G, n] f32 `table`, y[m] instead interpolates linearly between the
 * table's two rows around clamp01(max(t[m], clamp_min)) * (G - 1): a checkpoint's timestep
 * embedding precomputed on a grid, in place of the sinusoid and its MLP. */
AVX_KERNEL(timestep_embed) {
    if (!rad_args_have(a, 2)) return RAD_E_INVAL;
    const RadTensor *T = &a->t[0], *Y = &a->t[1];
    const int64_t n = p_int(a, "n", 0);
    const float scale = p_f32(a, "scale", 1000.0f);
    const double mp = p_f32(a, "max_period", 10000.0f);
    const int round = (int)p_int(a, "round", 0);
    const float clamp = p_f32(a, "clamp_min", 0.0f);
    const int64_t grid = p_int(a, "curve", 0);
    if (n <= 0 || grid < 0 || (!grid && (n & 1))) return RAD_E_SHAPE;
    const int64_t rows = rows_of(Y, n);
    if (rows <= 0 || numel(T) < rows) return RAD_E_SHAPE;
    if (grid > 0) {
        const RadTensor* tab = rad_arg_in(a, 2);
        if (!tab) return RAD_E_INVAL;
        if (tab->dtype != (uint32_t)RAD_F32 || numel(tab) < grid * n) return RAD_E_SHAPE;
        float* buf = scratch_f32((size_t)n + 16);
        for (int64_t m = 0; m < rows; ++m) {
            const float tv = std::fmax(ldt(T, offlin(T, m)), clamp);
            const float pos = std::fmin(std::fmax(tv, 0.0f), 1.0f) * (float)(grid - 1);
            float i0f = grid > 1 ? std::floor(pos) : 0.0f;
            if (grid > 1 && i0f > (float)(grid - 2)) i0f = (float)(grid - 2);
            const float fr = grid > 1 ? (pos - i0f) : 0.0f;
            const int64_t i0 = (int64_t)i0f;
            const int64_t i1 = grid > 1 ? i0 + 1 : 0;
            for (int64_t i = 0; i < n; ++i) {
                const float a0 = ldt(tab, offlin(tab, i0 * n + i));
                const float a1 = ldt(tab, offlin(tab, i1 * n + i));
                buf[i] = a0 + keep(fr * (a1 - a0));
            }
            out_row(Y, rowoff(Y, m, n), n, buf);
        }
        return RAD_OK;
    }
    const int64_t h = n / 2;
    const float coef = (float)(-std::log(mp));
    float* buf = scratch_f32((size_t)(2 * n + 16));
    float *f = buf, *row = buf + n;
    for (int64_t i = 0; i < h; ++i) f[i] = sc_exp(coef * (float)i / (float)h);
    for (int64_t m = 0; m < rows; ++m) {
        const float tv = std::fmax(ldt(T, offlin(T, m)), clamp);   /* clamp_min: a floor */
        const float tt = round == 3 ? narrow1(RAD_BF16, scale * narrow1(RAD_BF16, tv))
                       : round == 2 ? scale * narrow1(RAD_BF16, tv)
                       : round ? scale * narrow1(RAD_BF16, narrow1(RAD_BF16, tv * scale) / scale)
                               : scale * tv;
        for (int64_t i = 0; i < h; ++i) {
            const float arg = tt * f[i];
            row[i] = sc_cos(arg);
            row[h + i] = sc_sin(arg);
        }
        out_row(Y, rowoff(Y, m, n), n, row);
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ gather_rows2 */
/* y[i] = idx[i] >= 0 ? a[idx[i]] : b[-1 - idx[i]], zeros past either source. */
AVX_KERNEL(gather_rows2) {
    if (!rad_args_have(a, 4)) return RAD_E_INVAL;
    const RadTensor *A = &a->t[0], *B = &a->t[1], *I = &a->t[2], *Y = &a->t[3];
    const int64_t n = p_int(a, "n", 0);
    if (n <= 0) return RAD_E_SHAPE;
    const int64_t rows = rows_of(Y, n);
    if (rows <= 0 || numel(I) < rows) return RAD_E_SHAPE;
    const int64_t ra = rows_of(A, n), rb = rows_of(B, n);

    AVX_PARALLEL_FOR_IF(rows * n >= AVX_PAR_MIN)
    for (int64_t i = 0; i < rows; ++i) {
        float* scr = scratch_f32((size_t)n + 16);
        const int64_t r = ldi(I, offlin(I, i));
        const RadTensor* src = r >= 0 ? A : B;
        const int64_t row = r >= 0 ? r : -1 - r;
        if (row >= (r >= 0 ? ra : rb)) {
            for (int64_t c = 0; c < n; ++c) scr[c] = 0.0f;
            out_row(Y, rowoff(Y, i, n), n, scr);
            continue;
        }
        copy_row(src, rowoff(src, row, n), Y, rowoff(Y, i, n), n, scr);
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ lane_gather / lane_store */
/* lane_gather: y[cu[e] + k] = src[lane[e] * stride + k]. Every entry is checked before any row is
 * written (libref checks each as it reaches it), and an entry whose rows lie past y's end is
 * refused rather than written past it. */
AVX_KERNEL(lane_gather) {
    if (!rad_args_have(a, 4)) return RAD_E_INVAL;
    const RadTensor *src = &a->t[0], *lane = &a->t[1], *cu = &a->t[2], *Y = &a->t[3];
    const int64_t n = p_int(a, "n", 0), stride = p_int(a, "stride", 0);
    if (n <= 0 || stride <= 0) return RAD_E_SHAPE;
    const int64_t n_seq = numel(cu) - 1, src_rows = rows_of(src, n), y_rows = rows_of(Y, n);
    if (n_seq <= 0 || numel(lane) < n_seq || cu_at(cu, n_seq) <= cu_at(cu, 0)) return RAD_E_SHAPE;
    for (int64_t e = 0; e < n_seq; ++e) {
        const int64_t L = ldi(lane, offlin(lane, e)), b0 = cu_at(cu, e), b1 = cu_at(cu, e + 1);
        if (L < 0 || b1 < b0 || b1 - b0 > stride || (L + 1) * stride > src_rows) return RAD_E_SHAPE;
        if (b1 > b0 && (b0 < 0 || b1 > y_rows)) return RAD_E_SHAPE;
    }
    for (int64_t e = 0; e < n_seq; ++e) {
        const int64_t L = ldi(lane, offlin(lane, e)), b0 = cu_at(cu, e),
            len = cu_at(cu, e + 1) - b0;
        AVX_PARALLEL_FOR_IF(len * n >= AVX_PAR_MIN)
        for (int64_t k = 0; k < len; ++k) {
            float* scr = scratch_f32((size_t)n + 16);
            copy_row(src, rowoff(src, L * stride + k, n), Y, rowoff(Y, b0 + k, n), n, scr);
        }
    }
    return RAD_OK;
}

/* lane_store: every listed lane's rows [0, rows) become src's rows. */
AVX_KERNEL(lane_store) {
    if (!rad_args_have(a, 3)) return RAD_E_INVAL;
    const RadTensor *src = &a->t[0], *lane = &a->t[1], *dst = &a->t[2];
    const int64_t n = p_int(a, "n", 0), stride = p_int(a, "stride", 0);
    if (n <= 0 || stride <= 0) return RAD_E_SHAPE;
    const int64_t rows = rows_of(src, n), dst_rows = rows_of(dst, n), nl = numel(lane);
    if (rows <= 0 || rows > stride) return RAD_E_SHAPE;
    for (int64_t l = 0; l < nl; ++l) {
        const int64_t L = ldi(lane, offlin(lane, l));
        if (L < 0 || (L + 1) * stride > dst_rows) return RAD_E_SHAPE;
    }
    for (int64_t l = 0; l < nl; ++l) {
        const int64_t L = ldi(lane, offlin(lane, l));
        AVX_PARALLEL_FOR_IF(rows * n >= AVX_PAR_MIN)
        for (int64_t k = 0; k < rows; ++k) {
            float* scr = scratch_f32((size_t)n + 16);
            copy_row(src, rowoff(src, k, n), dst, rowoff(dst, L * stride + k, n), n, scr);
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ randn_lanes */
/* An image's first step: its lane's rows [0, cu[e+1] - cu[e]) become the seed's normal stream,
 * element (k, c) the stream's k * n + c, bit for bit libref's; with kInit and `inp_lat`, the lane's
 * rows noised to the entry's sigma, (1 - sigma) src + sigma z. */
AVX_KERNEL(randn_lanes) {
    if (!rad_args_have(a, 5)) return RAD_E_INVAL;
    const RadTensor *fl = &a->t[0], *seed = &a->t[1], *lane = &a->t[2], *cu = &a->t[3];
    const RadTensor* dst = &a->t[4];
    const RadTensor *sg = rad_arg_in(a, 5), *inp = rad_arg_in(a, 6);
    const int64_t n = p_int(a, "n", 0), stride = p_int(a, "stride", 0);
    if (n <= 0 || stride <= 0) return RAD_E_SHAPE;
    const int64_t n_seq = numel(cu) - 1, dst_rows = rows_of(dst, n);
    if (n_seq <= 0 || numel(fl) < n_seq || numel(lane) < n_seq || numel(seed) < 2 * n_seq)
        return RAD_E_SHAPE;
    if (cu_at(cu, n_seq) <= cu_at(cu, 0)) return RAD_E_SHAPE;
    for (int64_t e = 0; e < n_seq; ++e) {
        const int64_t f = ldi(fl, offlin(fl, e));
        if (!(f & kFirst)) continue;
        const int64_t L = ldi(lane, offlin(lane, e)), len = cu_at(cu, e + 1) - cu_at(cu, e);
        if (L < 0 || len > stride || (L + 1) * stride > dst_rows) return RAD_E_SHAPE;
        if ((f & kInit) && inp && (!sg || numel(sg) < n_seq || rows_of(inp, n) < dst_rows))
            return RAD_E_SHAPE;
    }
    for (int64_t e = 0; e < n_seq; ++e) {
        const int64_t f = ldi(fl, offlin(fl, e));
        if (!(f & kFirst)) continue;
        const int64_t L = ldi(lane, offlin(lane, e)), len = cu_at(cu, e + 1) - cu_at(cu, e);
        const uint64_t sd = seed_of(seed, e);
        const bool init = (f & kInit) && inp;
        const float s = init ? ldt(sg, offlin(sg, e)) : 0.0f, one_s = 1.0f - s;
        AVX_PARALLEL_FOR_IF(len * n * 8 >= AVX_PAR_MIN)
        for (int64_t k = 0; k < len; ++k) {
            float* row = scratch_f32(2 * (size_t)n + 32);
            philox_normals(sd, (uint64_t)(k * n), n, row);
            if (init) {
                const float* src = in_row(inp, rowoff(inp, L * stride + k, n), n, row + n + 16);
                for (int64_t c = 0; c < n; ++c) row[c] = keep(one_s * src[c]) + keep(s * row[c]);
            }
            out_row(dst, rowoff(dst, L * stride + k, n), n, row);
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ flow_euler */
/* One Euler step for every entry that moves a lane (pair != -2), libref's roundings in the state's
 * dtype:
 *
 *   v'  = pair >= 0 ? bf16(neg + bf16(cfg * bf16(v - neg))) : v
 *   x'  = bf16(x + bf16(bf16(sigma_next - sigma) * v'))
 *
 * flag 4 writes x - sigma v' to the lane's preview, and flag 2 restores the kept region,
 * x' = bf16(m x' + (1 - m)((1 - sigma_next) src + sigma_next noise)). inp, mask and preview are
 * optional, as in libref: an entry whose flags need one that is absent is refused. Every entry is
 * checked before any lane is written. */
AVX_KERNEL(flow_euler) {
    if (!rad_args_have(a, 9) || !rad_arg_in(a, 11)) return RAD_E_INVAL;
    const RadTensor *V = &a->t[0], *sg = &a->t[1], *sgn = &a->t[2], *cfg = &a->t[3];
    const RadTensor *pair = &a->t[4], *lane = &a->t[5], *fl = &a->t[6], *seed = &a->t[7];
    const RadTensor *cu = &a->t[8], *inp = rad_arg_in(a, 9), *mask = rad_arg_in(a, 10);
    const RadTensor *st = &a->t[11], *pv = rad_arg_in(a, 12);
    const int64_t n = p_int(a, "n", 0), stride = p_int(a, "stride", 0);
    const int64_t renorm = p_int(a, "renorm", 0);
    if (renorm != 0 && renorm != 1) return RAD_E_INVAL;
    if (n <= 0 || stride <= 0) return RAD_E_SHAPE;
    const int64_t n_seq = numel(cu) - 1, st_rows = rows_of(st, n), v_rows = rows_of(V, n);
    if (n_seq <= 0 || cu_at(cu, n_seq) <= cu_at(cu, 0)) return RAD_E_SHAPE;
    for (const RadTensor* t : { sg, sgn, cfg, pair, lane, fl })
        if (numel(t) < n_seq) return RAD_E_SHAPE;
    if (numel(seed) < 2 * n_seq) return RAD_E_SHAPE;
    for (int64_t e = 0; e < n_seq; ++e) {
        const int64_t pr = ldi(pair, offlin(pair, e));
        if (pr == -2) continue;
        const int64_t L = ldi(lane, offlin(lane, e));
        const int64_t b0 = cu_at(cu, e), len = cu_at(cu, e + 1) - b0;
        if (L < 0 || len < 0 || len > stride || (L + 1) * stride > st_rows) return RAD_E_SHAPE;
        if (pr < -2 || pr >= n_seq || (pr >= 0 && cu_at(cu, pr + 1) - cu_at(cu, pr) != len))
            return RAD_E_SHAPE;
        if (len > 0 && (b0 < 0 || b0 + len > v_rows)) return RAD_E_SHAPE;
        if (pr >= 0 && len > 0 && (cu_at(cu, pr) < 0 || cu_at(cu, pr) + len > v_rows))
            return RAD_E_SHAPE;
        const int64_t f = ldi(fl, offlin(fl, e));
        if (f & kInpaint) {
            if (!inp || !mask) return RAD_E_INVAL;
            if (rows_of(inp, n) < (L + 1) * stride || numel(mask) < (L + 1) * stride)
                return RAD_E_SHAPE;
        }
        if (f & kPreview) {
            if (!pv) return RAD_E_INVAL;
            if (rows_of(pv, n) < (L + 1) * stride) return RAD_E_SHAPE;
        }
    }
    const uint32_t dt = st->dtype;
    for (int64_t e = 0; e < n_seq; ++e) {
        const int64_t pr = ldi(pair, offlin(pair, e));
        if (pr == -2) continue;
        const int64_t L = ldi(lane, offlin(lane, e));
        const int64_t b0 = cu_at(cu, e), len = cu_at(cu, e + 1) - b0;
        const int64_t p0 = pr >= 0 ? cu_at(cu, pr) : 0;
        const float s = ldt(sg, offlin(sg, e)), sn = ldt(sgn, offlin(sgn, e));
        const float w = ldt(cfg, offlin(cfg, e));
        const int64_t f = ldi(fl, offlin(fl, e));
        const uint64_t sd = seed_of(seed, e);
        const float dts = narrow1(dt, sn - s);
        const float one_sn = 1.0f - sn;
        AVX_PARALLEL_FOR_IF(len * n * 8 >= AVX_PAR_MIN)
        for (int64_t k = 0; k < len; ++k) {
            float* buf = scratch_f32((size_t)(5 * n + 80));
            float *vv = buf, *xs = vv + n + 16, *u = xs + n + 16, *nz = u + n + 16;
            float* tmp = nz + n + 16;
            const float* vin = in_row(V, rowoff(V, b0 + k, n), n, u);
            std::memcpy(vv, vin, (size_t)n * sizeof(float));
            if (pr >= 0) {
                const float* vn = in_row(V, rowoff(V, p0 + k, n), n, u);
                float nc2 = 0.0f;
                if (renorm) {
                    for (int64_t c = 0; c < n; ++c) nc2 += vv[c] * vv[c];
                }
                int64_t c = 0;
                for (; c + VF_N <= n; c += VF_N)
                    vf_storeu(vv + c, vf_sub(vf_loadu(vv + c), vf_loadu(vn + c)));
                for (; c < n; ++c) vv[c] -= vn[c];
                narrow_row(dt, vv, n, tmp);
                const vf vw = vf_set1(w);
                for (c = 0; c + VF_N <= n; c += VF_N)
                    vf_storeu(vv + c, vf_mul(vw, vf_loadu(vv + c)));
                for (; c < n; ++c) vv[c] *= w;
                narrow_row(dt, vv, n, tmp);
                add_rows(vv, vn, n);
                narrow_row(dt, vv, n, tmp);
                if (renorm) {
                    float nm2 = 0.0f;
                    for (c = 0; c < n; ++c) nm2 += vv[c] * vv[c];
                    const float scale = std::sqrt(nc2) / std::fmax(std::sqrt(nm2), 1e-12f);
                    const vf vsc = vf_set1(scale);
                    for (c = 0; c + VF_N <= n; c += VF_N)
                        vf_storeu(vv + c, vf_mul(vsc, vf_loadu(vv + c)));
                    for (; c < n; ++c) vv[c] *= scale;
                    narrow_row(dt, vv, n, tmp);
                }
            }
            const int64_t sb = rowoff(st, L * stride + k, n);
            const float* x = in_row(st, sb, n, xs);
            if (f & kPreview) {
                const vf vs = vf_set1(s);
                int64_t c = 0;
                for (; c + VF_N <= n; c += VF_N)
                    vf_storeu(tmp + c, vf_sub(vf_loadu(x + c), keep(vf_mul(vs, vf_loadu(vv + c)))));
                for (; c < n; ++c) tmp[c] = x[c] - keep(s * vv[c]);
                out_row(pv, rowoff(pv, L * stride + k, n), n, tmp);
            }
            {
                const vf vd = vf_set1(dts);
                int64_t c = 0;
                for (; c + VF_N <= n; c += VF_N) vf_storeu(u + c, vf_mul(vd, vf_loadu(vv + c)));
                for (; c < n; ++c) u[c] = dts * vv[c];
                narrow_row(dt, u, n, tmp);
                add_rows(u, x, n);
                narrow_row(dt, u, n, tmp);
            }
            if (f & kInpaint) {
                const float m = ldt(mask, offlin(mask, L * stride + k));
                const float one_m = 1.0f - m;
                const float* src = in_row(inp, rowoff(inp, L * stride + k, n), n, xs);
                philox_normals(sd, (uint64_t)(k * n), n, nz);
                const vf v1 = vf_set1(one_sn), v2 = vf_set1(sn), vm = vf_set1(m),
                    v3 = vf_set1(one_m);
                int64_t c = 0;
                for (; c + VF_N <= n; c += VF_N) {
                    const vf kept = vf_add(keep(vf_mul(v1, vf_loadu(src + c))),
                                           keep(vf_mul(v2, vf_loadu(nz + c))));
                    vf_storeu(u + c, vf_add(keep(vf_mul(vm, vf_loadu(u + c))),
                                            keep(vf_mul(v3, kept))));
                }
                for (; c < n; ++c) {
                    const float kept = keep(one_sn * src[c]) + keep(sn * nz[c]);
                    u[c] = keep(m * u[c]) + keep(one_m * kept);
                }
                narrow_row(dt, u, n, tmp);
            }
            out_row(st, sb, n, u);
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ kd_input, kd_step */
/* The k-diffusion sampler over a discrete-time denoiser (libref/ref_gen.cpp): libref's f32 steps
 * bit for bit, element by element, `keep` holding every product to its own rounding before the
 * sum that follows it. The lanes are a few thousand rows of four channels, so a scalar loop costs
 * nothing next to the denoiser. */
namespace {

enum { kSamplerEuler = 0, kSamplerEulerAncestral = 1, kSamplerDpmpp2m = 2 };

struct KdEntry {
    float s = 0, sn = 0, w = 0;
    float cskip = 0, cout = 0;
    float sup = 0, sdown = 0;
    float ratio = 0, em = 0;
    float c1 = 0, c2 = 0;
    bool  second = false;
};

KdEntry kd_entry(float s, float sn, float sp, float w, int64_t sampler, bool first) {
    KdEntry k;
    k.s = s;
    k.sn = sn;
    k.w = w;
    const float s2p = keep(s * s) + 1.0f;
    k.cskip = 1.0f / s2p;
    k.cout = s / std::sqrt(s2p);
    if (sampler == kSamplerEulerAncestral) {
        const float s2 = keep(s * s), sn2 = keep(sn * sn);
        const float up2 = keep(sn2 * (s2 - sn2)) / s2;
        float sup = std::sqrt(up2);
        if (!(sup < sn)) sup = sn;
        const float dn2 = sn2 - keep(sup * sup);
        k.sup = sup;
        k.sdown = std::sqrt(dn2 > 0.0f ? dn2 : 0.0f);
    } else if (sampler == kSamplerDpmpp2m && sn > 0.0f) {
        const float t = -std::log(s), tn = -std::log(sn);
        const float h = tn - t;
        k.ratio = sn / s;
        k.em = std::expm1(-h);
        if (!first) {
            const float hl = t - (-std::log(sp));
            const float r = hl / h;
            k.c2 = 1.0f / keep(2.0f * r);
            k.c1 = 1.0f + k.c2;
            k.second = true;
        }
    }
    return k;
}

inline float kd_denoised(const KdEntry& k, bool v_pred, float x, float o) {
    return v_pred ? keep(x * k.cskip) - keep(o * k.cout) : x - keep(k.s * o);
}

inline float kd_next(const KdEntry& k, int64_t sampler, float x, float D, float hist, float nz) {
    if (sampler == kSamplerEuler) {
        const float d = (x - D) / k.s;
        return x + keep((k.sn - k.s) * d);
    }
    if (sampler == kSamplerEulerAncestral) {
        const float d = (x - D) / k.s;
        float xn = x + keep(d * (k.sdown - k.s));
        if (k.sn > 0.0f) xn = xn + keep(nz * k.sup);
        return xn;
    }
    if (k.sn == 0.0f) return D;
    const float Dd = k.second ? keep(k.c1 * D) - keep(k.c2 * hist) : D;
    return keep(k.ratio * x) - keep(k.em * Dd);
}

}  /* namespace */

/* The model's input per entry that moves a lane: a first step's noise times sqrt(1 + sigma^2)
 * into the lane, then rd(x / sqrt(sigma^2 + 1)) at the entry's rows and its pair's. Every entry is
 * checked before any is written. */
AVX_KERNEL(kd_input) {
    if (!rad_args_have(a, 8)) return RAD_E_INVAL;
    const RadTensor *sg = &a->t[0], *pair = &a->t[1], *lane = &a->t[2], *fl = &a->t[3];
    const RadTensor *seed = &a->t[4], *cu = &a->t[5], *st = &a->t[6], *Y = &a->t[7];
    const int64_t n = p_int(a, "n", 0), stride = p_int(a, "stride", 0);
    if (n <= 0 || stride <= 0) return RAD_E_SHAPE;
    const int64_t n_seq = numel(cu) - 1, st_rows = rows_of(st, n), y_rows = rows_of(Y, n);
    if (n_seq <= 0 || cu_at(cu, n_seq) <= cu_at(cu, 0)) return RAD_E_SHAPE;
    if (numel(sg) < n_seq || numel(pair) < n_seq || numel(lane) < n_seq || numel(fl) < n_seq ||
        numel(seed) < 2 * n_seq)
        return RAD_E_SHAPE;
    for (int64_t e = 0; e < n_seq; ++e) {
        const int64_t pr = ldi(pair, offlin(pair, e));
        if (pr == -2) continue;
        const int64_t L = ldi(lane, offlin(lane, e));
        const int64_t b0 = cu_at(cu, e), len = cu_at(cu, e + 1) - b0;
        if (L < 0 || len > stride || (L + 1) * stride > st_rows || b0 < 0 || b0 + len > y_rows)
            return RAD_E_SHAPE;
        if (pr >= n_seq || (pr >= 0 && (cu_at(cu, pr + 1) - cu_at(cu, pr) != len ||
                                        cu_at(cu, pr) < 0 || cu_at(cu, pr) + len > y_rows)))
            return RAD_E_SHAPE;
        if (ldi(fl, offlin(fl, e)) & kInpaint) return RAD_E_UNSUPPORTED;
    }
    for (int64_t e = 0; e < n_seq; ++e) {
        const int64_t pr = ldi(pair, offlin(pair, e));
        if (pr == -2) continue;
        const int64_t L = ldi(lane, offlin(lane, e));
        const int64_t b0 = cu_at(cu, e), len = cu_at(cu, e + 1) - b0;
        const int64_t p0 = pr >= 0 ? cu_at(cu, pr) : 0;
        const float s = ldt(sg, offlin(sg, e));
        const float init = std::sqrt(1.0f + keep(s * s));
        const float cin = 1.0f / std::sqrt(keep(s * s) + 1.0f);
        const bool first = (ldi(fl, offlin(fl, e)) & kFirst) != 0;
        const uint64_t sd = seed_of(seed, e);
        AVX_PARALLEL_FOR_IF(len * n * 8 >= AVX_PAR_MIN)
        for (int64_t k = 0; k < len; ++k) {
            const int64_t sb = rowoff(st, L * stride + k, n), ss = laststride(st);
            const int64_t yb = rowoff(Y, b0 + k, n), ys = laststride(Y);
            const int64_t pb = pr >= 0 ? rowoff(Y, p0 + k, n) : 0;
            for (int64_t c = 0; c < n; ++c) {
                if (first)
                    stt(st, sb + c * ss, rad_philox_normal(sd, (uint64_t)(k * n + c)) * init);
                const float v = ldt(st, sb + c * ss) * cin;
                stt(Y, yb + c * ys, v);
                if (pr >= 0) stt(Y, pb + c * ys, v);
            }
        }
    }
    return RAD_OK;
}

/* One sampler step per entry that moves a lane, libref's arithmetic (docs/OPS.md, kd_step). */
AVX_KERNEL(kd_step) {
    if (!rad_args_have(a, 14)) return RAD_E_INVAL;
    const RadTensor *O = &a->t[0], *sg = &a->t[1], *sgn = &a->t[2], *sgp = &a->t[3];
    const RadTensor *cfg = &a->t[4], *pair = &a->t[5], *lane = &a->t[6], *fl = &a->t[7];
    const RadTensor *seed = &a->t[8], *smp = &a->t[9], *stp = &a->t[10], *cu = &a->t[11];
    const RadTensor *st = &a->t[12], *hs = &a->t[13], *pv = rad_arg_in(a, 14);
    const int64_t n = p_int(a, "n", 0), stride = p_int(a, "stride", 0);
    const char* pred = p_str(a, "pred", "eps");
    const bool v_pred = pred && !std::strcmp(pred, "v");
    if (!v_pred && (!pred || std::strcmp(pred, "eps"))) return RAD_E_INVAL;
    if (n <= 0 || stride <= 0) return RAD_E_SHAPE;
    const int64_t n_seq = numel(cu) - 1, st_rows = rows_of(st, n), o_rows = rows_of(O, n);
    if (n_seq <= 0 || cu_at(cu, n_seq) <= cu_at(cu, 0)) return RAD_E_SHAPE;
    for (const RadTensor* t : { sg, sgn, sgp, cfg, pair, lane, fl, smp, stp })
        if (numel(t) < n_seq) return RAD_E_SHAPE;
    if (numel(seed) < 2 * n_seq || rows_of(hs, n) < st_rows || (pv && rows_of(pv, n) < st_rows))
        return RAD_E_SHAPE;
    for (int64_t e = 0; e < n_seq; ++e) {
        const int64_t pr = ldi(pair, offlin(pair, e));
        if (pr == -2) continue;
        const int64_t L = ldi(lane, offlin(lane, e));
        const int64_t b0 = cu_at(cu, e), len = cu_at(cu, e + 1) - b0;
        if (L < 0 || len > stride || (L + 1) * stride > st_rows || b0 < 0 || b0 + len > o_rows)
            return RAD_E_SHAPE;
        if (pr >= n_seq || (pr >= 0 && (cu_at(cu, pr + 1) - cu_at(cu, pr) != len ||
                                        cu_at(cu, pr) < 0 || cu_at(cu, pr) + len > o_rows)))
            return RAD_E_SHAPE;
        const int64_t f = ldi(fl, offlin(fl, e)), sm = ldi(smp, offlin(smp, e));
        if ((f & kInpaint) || sm < kSamplerEuler || sm > kSamplerDpmpp2m) return RAD_E_UNSUPPORTED;
        if ((f & kPreview) && !pv) return RAD_E_INVAL;
    }
    for (int64_t e = 0; e < n_seq; ++e) {
        const int64_t pr = ldi(pair, offlin(pair, e));
        if (pr == -2) continue;
        const int64_t L = ldi(lane, offlin(lane, e));
        const int64_t b0 = cu_at(cu, e), len = cu_at(cu, e + 1) - b0;
        const int64_t p0 = pr >= 0 ? cu_at(cu, pr) : 0;
        const int64_t f = ldi(fl, offlin(fl, e)), sm = ldi(smp, offlin(smp, e));
        const uint64_t stream = (uint64_t)(uint32_t)(1 + ldi(stp, offlin(stp, e)));
        const KdEntry K = kd_entry(ldt(sg, offlin(sg, e)), ldt(sgn, offlin(sgn, e)),
                                   ldt(sgp, offlin(sgp, e)), ldt(cfg, offlin(cfg, e)), sm,
                                   (f & kFirst) != 0);
        const uint64_t sd = seed_of(seed, e);
        AVX_PARALLEL_FOR_IF(len * n * 8 >= AVX_PAR_MIN)
        for (int64_t k = 0; k < len; ++k) {
            const int64_t ob = rowoff(O, b0 + k, n), os = laststride(O);
            const int64_t ub = pr >= 0 ? rowoff(O, p0 + k, n) : 0;
            const int64_t sb = rowoff(st, L * stride + k, n), ss = laststride(st);
            const int64_t hb = rowoff(hs, L * stride + k, n), hss = laststride(hs);
            for (int64_t c = 0; c < n; ++c) {
                const float x = ldt(st, sb + c * ss);
                float D = kd_denoised(K, v_pred, x, ldt(O, ob + c * os));
                if (pr >= 0) {
                    const float Du = kd_denoised(K, v_pred, x, ldt(O, ub + c * os));
                    D = Du + keep(K.w * (D - Du));
                }
                if (f & kPreview)
                    stt(pv, rowoff(pv, L * stride + k, n) + c * laststride(pv), D);
                const float nz = sm == kSamplerEulerAncestral && K.sn > 0.0f
                                     ? rad_philox_normal_s(sd, stream, (uint64_t)(k * n + c))
                                         : 0.0f;
                stt(st, sb + c * ss, kd_next(K, sm, x, D, ldt(hs, hb + c * hss), nz));
                stt(hs, hb + c * hss, D);
            }
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ flow_sampler */
/* libref's ref_flow_sampler bit for bit: the same clean-estimate guidance, the same er_sde
 * stages and history, `keep` holding every product to its own rounding before the add or
 * subtract it feeds (this plugin is built with -ffp-contract=fast). The er_sde constants are
 * computed once per entry, sequentially, so every element sees the same f64 sums. */
namespace {

inline float erx_noise_scaler(float x) { return x * (std::exp(std::pow(x, 0.3f)) + 10.0f); }

struct ErxConst {
    float l0, l1, dt, lss, a_t, r_alpha, r, ns_t, s, s_u, lm1, lm2;
    int stage;
};

ErxConst erx_const(float s, float sn, float sp, float spp, int64_t step) {
    ErxConst k{};
    k.l0 = s / (1.0f - s);
    k.l1 = sn / (1.0f - sn);
    k.dt = k.l1 - k.l0;
    k.lss = -k.dt / 200.0f;
    k.a_t = sn / k.l1;
    k.r_alpha = k.a_t / (s / k.l0);
    k.ns_t = erx_noise_scaler(k.l1);
    k.r = k.ns_t / erx_noise_scaler(k.l0);
    double acc_s = 0.0, acc_su = 0.0;
    for (int64_t j = 0; j < 200; ++j) {
        const float lp = k.l1 + keep((float)j * k.lss);
        const float nsp = erx_noise_scaler(lp);
        acc_s += 1.0f / nsp;
        acc_su += (lp - k.l0) / nsp;
    }
    k.s = (float)(acc_s * (double)k.lss);
    k.s_u = (float)(acc_su * (double)k.lss);
    k.stage = step < 2 ? (int)(step + 1) : 3;
    k.lm1 = sp > 0.0f ? sp / (1.0f - sp) : 0.0f;
    k.lm2 = spp > 0.0f ? spp / (1.0f - spp) : 0.0f;
    return k;
}

}  /* namespace */

AVX_KERNEL(flow_sampler) {
    if (!rad_args_have(a, 15)) return RAD_E_INVAL;
    const RadTensor *v = &a->t[0], *sg = &a->t[1], *sgn = &a->t[2], *sgp = &a->t[3];
    const RadTensor *spp = &a->t[4], *cfg = &a->t[5], *pair = &a->t[6], *lane = &a->t[7];
    const RadTensor *fl = &a->t[8], *seed = &a->t[9], *smp = &a->t[10], *stp = &a->t[11];
    const RadTensor *cu = &a->t[12];
    const RadTensor *st = &a->t[13], *hs = &a->t[14];
    const RadTensor *pv = rad_arg_in(a, 15);
    const RadTensor *inp = rad_arg_in(a, 16), *mask = rad_arg_in(a, 17);
    const int64_t n = p_int(a, "n", 0), stride = p_int(a, "stride", 0);
    if (n <= 0 || stride <= 0) return RAD_E_SHAPE;
    const uint32_t dt = st->dtype;
    if (dt != RAD_BF16 && dt != RAD_F32) return RAD_E_DTYPE;
    const bool v_ok = dt == RAD_F32 ? (v->dtype == RAD_F32 || v->dtype == RAD_BF16)
                                    : (v->dtype == RAD_BF16);
    if (!v_ok || hs->dtype != RAD_F32 || (pv && pv->dtype != dt) ||
        (inp && inp->dtype != RAD_BF16) || (mask && mask->dtype != RAD_F32))
        return RAD_E_DTYPE;
    const int64_t n_seq = numel(cu) - 1, st_rows = rows_of(st, n), v_rows = rows_of(v, n);
    if (n_seq <= 0 || cu_at(cu, n_seq) <= cu_at(cu, 0)) return RAD_E_SHAPE;
    for (const RadTensor* t : { sg, sgn, sgp, spp, cfg, pair, lane, fl, smp, stp })
        if (numel(t) < n_seq) return RAD_E_SHAPE;
    if (numel(seed) < 2 * n_seq || rows_of(hs, n) < 2 * st_rows ||
        (pv && rows_of(pv, n) < st_rows) || (inp && rows_of(inp, n) < st_rows) ||
        (mask && numel(mask) < st_rows))
        return RAD_E_SHAPE;
    for (int64_t e = 0; e < n_seq; ++e) {
        const int64_t pr = ldi(pair, offlin(pair, e));
        if (pr == -2) continue;
        const int64_t L = ldi(lane, offlin(lane, e));
        const int64_t b0 = cu_at(cu, e), len = cu_at(cu, e + 1) - b0;
        const int64_t p0 = pr >= 0 ? cu_at(cu, pr) : 0;
        if (L < 0 || len < 0 || len > stride || (L + 1) * stride > st_rows) return RAD_E_SHAPE;
        if (len > 0 && (b0 < 0 || b0 + len > v_rows)) return RAD_E_SHAPE;
        if (pr < -2 || pr >= n_seq ||
            (pr >= 0 && (cu_at(cu, pr + 1) - p0 != len || (len > 0 && (p0 < 0 || p0 + len > v_rows)))))
            return RAD_E_SHAPE;
        const int64_t f = ldi(fl, offlin(fl, e)), sm = ldi(smp, offlin(smp, e));
        if ((f & kInpaint) && (!inp || !mask)) return RAD_E_UNSUPPORTED;
        if (sm != 0 && sm != 1 && sm != 3) return RAD_E_UNSUPPORTED;
        if ((f & kPreview) && !pv) return RAD_E_INVAL;
    }
    for (int64_t e = 0; e < n_seq; ++e) {
        const int64_t pr = ldi(pair, offlin(pair, e));
        if (pr == -2) continue;
        const int64_t L = ldi(lane, offlin(lane, e));
        const int64_t b0 = cu_at(cu, e), len = cu_at(cu, e + 1) - b0;
        const int64_t p0 = pr >= 0 ? cu_at(cu, pr) : 0;
        const float s = ldt(sg, offlin(sg, e)), sn = ldt(sgn, offlin(sgn, e));
        const float w = ldt(cfg, offlin(cfg, e));
        const int64_t f = ldi(fl, offlin(fl, e)), sm = ldi(smp, offlin(smp, e));
        const int64_t stp_i = ldi(stp, offlin(stp, e));
        const uint64_t sd = seed_of(seed, e);
        const uint64_t stream = (uint64_t)(uint32_t)(1 + stp_i);
        const ErxConst K = sm == 3
                               ? erx_const(s, sn, ldt(sgp, offlin(sgp, e)),
                                           ldt(spp, offlin(spp, e)), stp_i)
                               : ErxConst{};
        const float dts = narrow1(dt, sn - s);
        AVX_PARALLEL_FOR_IF(len * n * 8 >= AVX_PAR_MIN)
        for (int64_t k = 0; k < len; ++k) {
            const int64_t vb = rowoff(v, b0 + k, n), vs = laststride(v);
            const int64_t nb = pr >= 0 ? rowoff(v, p0 + k, n) : 0;
            const int64_t sb = rowoff(st, L * stride + k, n), ss = laststride(st);
            const int64_t hb = rowoff(hs, L * stride + k, n), hss = laststride(hs);
            const int64_t hb2 = rowoff(hs, st_rows + L * stride + k, n);
            for (int64_t c = 0; c < n; ++c) {
                const float x = ldt(st, sb + c * ss);
                if (sm == 0) {
                    float vv = ldt(v, vb + c * vs);
                    if (pr >= 0) {
                        const float vn = ldt(v, nb + c * vs);
                        vv = narrow1(dt, vn + narrow1(dt, w * narrow1(dt, vv - vn)));
                    }
                    if (f & kPreview)
                        stt(pv, rowoff(pv, L * stride + k, n) + c * laststride(pv),
                            x - keep(s * vv));
                    float xn = narrow1(dt, x + narrow1(dt, dts * vv));
                    if (f & kInpaint) {
                        const float m = ldt(mask, offlin(mask, L * stride + k));
                        const float src = ldt(inp, rowoff(inp, L * stride + k, n) + c * laststride(inp));
                        const float nz = rad_philox_normal(sd, (uint64_t)(k * n + c));
                        const float kept = keep((1.0f - sn) * src) + keep(sn * nz);
                        xn = narrow1(dt, keep(m * xn) + keep((1.0f - m) * kept));
                    }
                    stt(st, sb + c * ss, xn);
                    continue;
                }
                float D = x - keep(s * ldt(v, vb + c * vs));
                if (pr >= 0) {
                    const float Du = x - keep(s * ldt(v, nb + c * vs));
                    D = Du + keep(w * (D - Du));
                }
                if (f & kPreview)
                    stt(pv, rowoff(pv, L * stride + k, n) + c * laststride(pv), D);
                float xn;
                float Dd = 0.0f;
                bool dd_valid = false;
                if (sn == 0.0f) {
                    xn = D;
                } else if (sm == 1) {
                    const float dr = 1.0f + (sn / s - 1.0f);
                    const float sdown = keep(sn * dr);
                    const float a_ip1 = 1.0f - sn;
                    const float a_down = 1.0f - sdown;
                    const float rc = std::sqrt(sn * sn -
                                               (sdown * sdown) * (a_ip1 * a_ip1) /
                                               (a_down * a_down));
                    const float ratio = sdown / s;
                    const float x1 = keep(ratio * x) + keep((1.0f - ratio) * D);
                    const float nz = rad_philox_normal_s(sd, stream, (uint64_t)(k * n + c));
                    xn = keep((a_ip1 / a_down) * x1) + keep(nz * rc);
                } else {
                    float xk = keep(keep(K.r_alpha * K.r) * x) +
                               keep(keep(K.a_t * (1.0f - K.r)) * D);
                    if (K.stage >= 2) {
                        Dd = (D - ldt(hs, hb + c * hss)) / (K.l0 - K.lm1);
                        dd_valid = true;
                        xk = xk + keep(keep(K.a_t * (K.dt + keep(K.s * K.ns_t))) * Dd);
                        if (K.stage >= 3) {
                            const float Du =
                                (Dd - ldt(hs, hb2 + c * hss)) / ((K.l0 - K.lm2) / 2.0f);
                            xk = xk + keep(keep(K.a_t *
                                                ((K.dt * K.dt) / 2.0f +
                                                 keep(K.s_u * K.ns_t))) *
                                           Du);
                        }
                    }
                    const float nz = rad_philox_normal_s(sd, stream, (uint64_t)(k * n + c));
                    const float q = keep(K.l1 * K.l1) - keep((K.l0 * K.l0) * (K.r * K.r));
                    const float sq = q > 0.0f ? std::sqrt(q) : 0.0f;
                    xn = xk + keep(keep(K.a_t * nz) * sq);
                }
                if (f & kInpaint) {
                    const float m = ldt(mask, offlin(mask, L * stride + k));
                    const float src = ldt(inp, rowoff(inp, L * stride + k, n) + c * laststride(inp));
                    const float nz = rad_philox_normal(sd, (uint64_t)(k * n + c));
                    const float kept = keep((1.0f - sn) * src) + keep(sn * nz);
                    xn = narrow1(dt, keep(m * xn) + keep((1.0f - m) * kept));
                }
                stt(st, sb + c * ss, xn);
                stt(hs, hb + c * hss, D);
                if (dd_valid) stt(hs, hb2 + c * hss, Dd);
            }
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ flow_x0_step */
/* x' = f32(f32(r x) + f32(f32(1 - r) d)) with d = f32(x + f32((1 - t) v)) and
 * r = sigma_next / sigma: libref's f32 steps bit for bit, `keep` holding each product to its own
 * rounding. */
AVX_KERNEL(flow_x0_step) {
    if (!rad_args_have(a, 5)) return RAD_E_INVAL;
    const RadTensor *V = &a->t[0], *T = &a->t[1], *sg = &a->t[2], *sgn = &a->t[3], *X = &a->t[4];
    const int64_t n = p_int(a, "n", 0);
    if (n <= 0) return RAD_E_SHAPE;
    const int64_t rows = rows_of(X, n);
    if (rows <= 0 || rows_of(V, n) < rows || numel(T) < 1 || numel(sg) < 1 || numel(sgn) < 1)
        return RAD_E_SHAPE;
    const float st = 1.0f - ldt(T, offlin(T, 0));
    const float r = ldt(sgn, offlin(sgn, 0)) / ldt(sg, offlin(sg, 0));
    const float omr = 1.0f - r;

    AVX_PARALLEL_FOR_IF(rows * n >= AVX_PAR_MIN)
    for (int64_t k = 0; k < rows; ++k) {
        float* buf = scratch_f32((size_t)(3 * n + 48));
        float *vs = buf, *xs = buf + n + 16, *o = xs + n + 16;
        const float* v = in_row(V, rowoff(V, k, n), n, vs);
        const float* x = in_row(X, rowoff(X, k, n), n, xs);
        const vf vst = vf_set1(st), vr = vf_set1(r), vo = vf_set1(omr);
        int64_t c = 0;
        for (; c + VF_N <= n; c += VF_N) {
            const vf xv = vf_loadu(x + c);
            const vf d = vf_add(xv, keep(vf_mul(vst, vf_loadu(v + c))));
            vf_storeu(o + c, vf_add(keep(vf_mul(vr, xv)), keep(vf_mul(vo, d))));
        }
        for (; c < n; ++c) {
            const float d = x[c] + keep(st * v[c]);
            o[c] = keep(r * x[c]) + keep(omr * d);
        }
        out_row(X, rowoff(X, k, n), n, o);
    }
    return RAD_OK;
}

/* x' = f32(f32(r x) + f32(hb1 d) + f32(hb2 x0)) when order >= 2, else the Euler form
 * f32(f32(r x) + f32((1 - r) d)), with d = f32(x + f32(sigma v)): libref's step bit for bit, `keep`
 * holding each product to its own rounding. x0 is the previous estimate (read here, d written
 * back). */
AVX_KERNEL(flow_res_multistep) {
    if (!rad_args_have(a, 8)) return RAD_E_INVAL;
    const RadTensor *V = &a->t[0], *X0 = &a->t[1], *SG = &a->t[2], *RR = &a->t[3];
    const RadTensor *HB1 = &a->t[4], *HB2 = &a->t[5], *ORD = &a->t[6], *X = &a->t[7];
    const int64_t n = p_int(a, "n", 0);
    if (n <= 0) return RAD_E_SHAPE;
    const int64_t rows = rows_of(X, n);
    if (rows <= 0 || rows_of(V, n) < rows || rows_of(X0, n) < rows || numel(SG) < 1 ||
        numel(RR) < 1 || numel(HB1) < 1 || numel(HB2) < 1 || numel(ORD) < 1)
        return RAD_E_SHAPE;
    const float sg = ldt(SG, offlin(SG, 0));
    const float r = ldt(RR, offlin(RR, 0));
    const float b1 = ldt(HB1, offlin(HB1, 0));
    const float b2 = ldt(HB2, offlin(HB2, 0));
    const bool two = ldt(ORD, offlin(ORD, 0)) >= 1.5f;
    const float omr = 1.0f - r;

    AVX_PARALLEL_FOR_IF(rows * n >= AVX_PAR_MIN)
    for (int64_t k = 0; k < rows; ++k) {
        float* buf = scratch_f32((size_t)(5 * n + 64));
        float *vs = buf, *xs = buf + n + 16, *h0s = xs + n + 16, *o = h0s + n + 16,
            *o0 = o + n + 16;
        const float* v = in_row(V, rowoff(V, k, n), n, vs);
        const float* x = in_row(X, rowoff(X, k, n), n, xs);
        const float* h0 = in_row(X0, rowoff(X0, k, n), n, h0s);
        const vf vsg = vf_set1(sg), vr = vf_set1(r), vb1 = vf_set1(b1), vb2 = vf_set1(b2),
                 vo = vf_set1(omr);
        int64_t c = 0;
        for (; c + VF_N <= n; c += VF_N) {
            const vf xv = vf_loadu(x + c);
            const vf d = vf_add(xv, keep(vf_mul(vsg, vf_loadu(v + c))));
            const vf a = keep(vf_mul(vr, xv));
            vf xo = two ? vf_add(vf_add(a, keep(vf_mul(vb1, d))),
                                 keep(vf_mul(vb2, vf_loadu(h0 + c))))
                        : vf_add(a, keep(vf_mul(vo, d)));
            vf_storeu(o + c, xo);
            vf_storeu(o0 + c, d);
        }
        for (; c < n; ++c) {
            const float d = x[c] + keep(sg * v[c]);
            const float a = keep(r * x[c]);
            o[c] = two ? (a + keep(b1 * d)) + keep(b2 * h0[c]) : a + keep(omr * d);
            o0[c] = d;
        }
        out_row(X, rowoff(X, k, n), n, o);
        out_row(X0, rowoff(X0, k, n), n, o0);
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ chan_affine */
/* A per-channel affine from two lists of n bf16 values: `fma` is bf16(bf16(x * mul) + add), `inv`
 * is bf16(bf16(x - add) / mul), the inner rounding in y's dtype. */
AVX_KERNEL(chan_affine) {
    if (!rad_args_have(a, 2)) return RAD_E_INVAL;
    const RadTensor *X = &a->t[0], *Y = &a->t[1];
    const int64_t n = p_int(a, "n", 0), rnd = p_int(a, "round", 1);
    if (rnd < 0 || rnd > 1) return RAD_E_INVAL;
    if (n <= 0) return RAD_E_SHAPE;
    const char* ms = p_str(a, "mul", ""), *as = p_str(a, "add", "");
    /* Each number takes at least two characters but the last, so this bounds the count. */
    const int64_t cap = (int64_t)((std::strlen(ms) + std::strlen(as)) / 2 + 2);
    float* lists = (float*)scratch_raw((size_t)(2 * cap + 16) * sizeof(float));
    float *mul = lists, *add = lists + cap;
    if (parse_list(ms, mul, cap, rnd) != n || parse_list(as, add, cap, rnd) != n)
        return RAD_E_SHAPE;
    const char* mode = p_str(a, "mode", "fma");
    const bool inv = mode && !std::strcmp(mode, "inv");
    if (!inv && mode && std::strcmp(mode, "fma")) return RAD_E_INVAL;
    const int64_t rows = rows_of(Y, n);
    if (rows <= 0 || rows_of(X, n) < rows) return RAD_E_SHAPE;

    AVX_PARALLEL_FOR_IF(rows * n >= AVX_PAR_MIN)
    for (int64_t r = 0; r < rows; ++r) {
        float* buf = scratch_f32((size_t)(3 * n + 48));
        float *xs = buf, *t = buf + n + 16, *tmp = t + n + 16;
        const float* x = in_row(X, rowoff(X, r, n), n, xs);
        int64_t c = 0;
        if (inv) {
            for (; c + VF_N <= n; c += VF_N)
                vf_storeu(t + c, vf_sub(vf_loadu(x + c), vf_loadu(add + c)));
            for (; c < n; ++c) t[c] = x[c] - add[c];
            if (rnd) narrow_row(Y->dtype, t, n, tmp);
            for (c = 0; c + VF_N <= n; c += VF_N)
                vf_storeu(t + c, vf_div(vf_loadu(t + c), vf_loadu(mul + c)));
            for (; c < n; ++c) t[c] /= mul[c];
        } else if (rnd) {
            for (; c + VF_N <= n; c += VF_N)
                vf_storeu(t + c, vf_mul(vf_loadu(x + c), vf_loadu(mul + c)));
            for (; c < n; ++c) t[c] = x[c] * mul[c];
            narrow_row(Y->dtype, t, n, tmp);
            add_rows(t, add, n);
        } else {
            for (; c + VF_N <= n; c += VF_N)
                vf_storeu(t + c, vf_add(keep(vf_mul(vf_loadu(x + c), vf_loadu(mul + c))),
                                        vf_loadu(add + c)));
            for (; c < n; ++c) t[c] = keep(x[c] * mul[c]) + add[c];
        }
        out_row(Y, rowoff(Y, r, n), n, t);
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ im2col_nhwc */
/* conv2d_nhwc's receptive fields as rows (libref's definition): y [Ho * Wo, cin * k * k], column
 * (ci k + i) k + j of row oy * Wo + ox the input at that tap, 0 in the padding. Each output row is
 * filled tap by tap from the input pixel's channel run; bf16 into bf16 copies the bits. Parallel
 * over output image rows. */
AVX_KERNEL(im2col_nhwc) {
    if (!rad_args_have(a, 2)) return RAD_E_INVAL;
    const RadTensor *X = &a->t[0], *Y = &a->t[1];
    const int64_t cin = p_int(a, "cin", 0), k = p_int(a, "k", 0);
    const int64_t stride = p_int(a, "stride", 1), up = p_int(a, "up", 1), dil = p_int(a, "dil", 1);
    const char* pad = p_str(a, "pad", "same");
    const bool down = pad && !std::strcmp(pad, "down");
    const bool causal = pad && !std::strcmp(pad, "causal");
    if (cin <= 0 || k <= 0 || stride <= 0 || up <= 0 || dil <= 0) return RAD_E_SHAPE;
    if (X->rank != 2 || X->shape[1] % cin) return RAD_E_SHAPE;
    const int64_t Hin = X->shape[0], Win = X->shape[1] / cin, kk = cin * k * k;
    if (Hin <= 0 || Win <= 0) return RAD_E_SHAPE;
    const int64_t Hv = Hin * up, Wv = Win * up, ke = dil * (k - 1) + 1;
    const int64_t pt = down ? 0 : causal ? ke - 1 : dil * (k / 2);
    const int64_t pb = down ? 1 : causal ? 0 : dil * (k / 2);
    const int64_t pl = down ? 0 : dil * (k / 2), pr = down ? 1 : dil * (k / 2);
    const int64_t Ho = (Hv + pt + pb - ke) / stride + 1, Wo = (Wv + pl + pr - ke) / stride + 1;
    if (Ho <= 0 || Wo <= 0 || rows_of(Y, kk) != Ho * Wo) return RAD_E_SHAPE;
    const int64_t xr = X->stride[0], xs = laststride(X), ys = laststride(Y);
    const bool bits = X->dtype == RAD_BF16 && Y->dtype == RAD_BF16;
    AVX_PARALLEL_FOR_IF(Ho * Wo * kk >= AVX_PAR_MIN)
    for (int64_t oy = 0; oy < Ho; ++oy)
        for (int64_t ox = 0; ox < Wo; ++ox) {
            const int64_t yb = rowoff(Y, oy * Wo + ox, kk);
            for (int64_t i = 0; i < k; ++i) {
                const int64_t iy = oy * stride + i * dil - pt;
                for (int64_t j = 0; j < k; ++j) {
                    const int64_t ix = ox * stride + j * dil - pl;
                    const bool in = iy >= 0 && iy < Hv && ix >= 0 && ix < Wv;
                    const int64_t xb = in ? (iy / up) * xr + (ix / up) * cin * xs : 0;
                    const int64_t yt = yb + (i * k + j) * ys;
                    for (int64_t ci = 0; ci < cin; ++ci) {
                        const int64_t yo = yt + ci * k * k * ys;
                        if (bits) {
                            ((uint16_t*)Y->data)[yo] =
                                in ? ((const uint16_t*)X->data)[xb + ci * xs] : (uint16_t)0;
                        } else {
                            stt(Y, yo, in ? ldt(X, xb + ci * xs) : 0.0f);
                        }
                    }
                }
            }
        }
    return RAD_OK;
}

/* ------------------------------------------------------------------ max_pool_nhwc */
/* torch's MaxPool2d(k, stride, ceil_mode=True) with no padding (libref's definition): y [Ho * Wo,
 * cin] the largest value of each k x k window of x [Hin, Win * cin], a window clipped where it
 * overhangs the bottom or right edge. A copy, so exact in any dtype. Parallel over output rows. */
AVX_KERNEL(max_pool_nhwc) {
    if (!rad_args_have(a, 2)) return RAD_E_INVAL;
    const RadTensor *X = &a->t[0], *Y = &a->t[1];
    const int64_t cin = p_int(a, "cin", 0), k = p_int(a, "k", 0), st = p_int(a, "stride", 0);
    if (cin <= 0 || k <= 0 || st <= 0) return RAD_E_SHAPE;
    if (X->rank != 2 || X->shape[1] % cin) return RAD_E_SHAPE;
    const int64_t Hin = X->shape[0], Win = X->shape[1] / cin;
    if (Hin < k || Win < k) return RAD_E_SHAPE;
    const int64_t Ho = (Hin - k + st - 1) / st + 1, Wo = (Win - k + st - 1) / st + 1;
    if (rows_of(Y, cin) != Ho * Wo) return RAD_E_SHAPE;
    const int64_t xr = X->stride[0], xs = laststride(X), ys = laststride(Y);
    AVX_PARALLEL_FOR_IF(Ho * Wo * cin * k * k >= AVX_PAR_MIN)
    for (int64_t oy = 0; oy < Ho; ++oy)
        for (int64_t ox = 0; ox < Wo; ++ox) {
            const int64_t yb = rowoff(Y, oy * Wo + ox, cin);
            const int64_t y1 = std::min(oy * st + k, Hin), x1 = std::min(ox * st + k, Win);
            for (int64_t c = 0; c < cin; ++c) {
                float m = -INFINITY;
                for (int64_t iy = oy * st; iy < y1; ++iy)
                    for (int64_t ix = ox * st; ix < x1; ++ix)
                        m = std::max(m, ldt(X, iy * xr + (ix * cin + c) * xs));
                stt(Y, yb + c * ys, m);
            }
        }
    return RAD_OK;
}

/* ------------------------------------------------------------------ conv2d_nhwc */
/* An image convolution as GEMMs over patch rows. x [Hin, Win * cin] and y [Ho, Wo * cout] are
 * images whose sizes come from the operands, rows at their own pitch and channels contiguous, as
 * libref reads them; w is PyTorch's [cout, cin, k, k] and b [cout].
 *
 * The weight is re-laid once per launch as [cout][kh][kw][cin], so an output pixel's patch row is
 * its k * k input pixels' channel runs back to back: k * k contiguous copies, zeros outside the
 * image, the upsample read as x[y / 2, x / 2]. A band of output rows' patches is one gemm_nt_into
 * call (A the patches, B the weight, the bias added before the one rounding), which takes the bf16
 * outer-product path where the CPU has AVX512_BF16. A 1 x 1 convolution reads x itself as A. A
 * layer narrower than one 48-column panel (the decoder's last, four channels) computes
 * y^T = W A^T into f32 instead, so the parallel axis is the pixels rather than four channels, and
 * adds the bias as it rounds into y.
 *
 * Patch rows stay in x's dtype when it is bf16 (exact copies) and are f32 otherwise; the weight
 * likewise. They live in thread_local vectors that keep their high-water size, so the GEMM's own
 * scratch arenas stay free for it. */
AVX_KERNEL(conv2d_nhwc) {
    if (!rad_args_have(a, 4)) return RAD_E_INVAL;
    const RadTensor *X = &a->t[0], *W = &a->t[1], *B = &a->t[2], *Y = &a->t[3];
    const int64_t cin = p_int(a, "cin", 0), cout = p_int(a, "cout", 0), k = p_int(a, "k", 0);
    const int64_t stride = p_int(a, "stride", 1), up = p_int(a, "up", 1);
    const char* pad = p_str(a, "pad", "same");
    const bool down = pad && !std::strcmp(pad, "down");
    if (cin <= 0 || cout <= 0 || k <= 0 || stride <= 0 || up <= 0) return RAD_E_SHAPE;
    if (X->rank != 2 || Y->rank != 2 || X->shape[1] % cin || Y->shape[1] % cout) return RAD_E_SHAPE;
    const int64_t Hin = X->shape[0], Win = X->shape[1] / cin;
    const int64_t Ho = Y->shape[0], Wo = Y->shape[1] / cout;
    if (Hin <= 0 || Win <= 0 || Ho <= 0 || Wo <= 0) return RAD_E_SHAPE;
    const int64_t Hv = Hin * up, Wv = Win * up;
    /* `causal` pads k - 1 rows above and none below (libref's). */
    const bool causal = pad && !std::strcmp(pad, "causal");
    const int64_t pt = down ? 0 : causal ? k - 1 : k / 2, pb = down ? 1 : causal ? 0 : k / 2;
    const int64_t pl = down ? 0 : k / 2, pr = down ? 1 : k / 2;
    if ((Hv + pt + pb - k) / stride + 1 != Ho || (Wv + pl + pr - k) / stride + 1 != Wo)
        return RAD_E_SHAPE;
    if (numel(W) < cout * cin * k * k || numel(B) < cout) return RAD_E_SHAPE;
    const int64_t xr = X->stride[0], yr = Y->stride[0];
    const int64_t KK = k * k * cin;
    const bool xb = X->dtype == RAD_BF16;
    const uint32_t adt = xb ? (uint32_t)RAD_BF16 : (uint32_t)RAD_F32;
    const size_t ael = xb ? 2 : 4;
    const bool narrow = cout < 48;
    static thread_local std::vector<uint8_t> wbuf, pbuf;
    static thread_local std::vector<float> ybuf, bbuf;

    /* ---- the weight, [cout][kh][kw][cin] */
    const bool wb16 = W->dtype == RAD_BF16;
    const uint32_t wdt = wb16 ? (uint32_t)RAD_BF16 : (uint32_t)RAD_F32;
    const size_t wel = wb16 ? 2 : 4;
    const bool w_as_is = k == 1 && (wb16 || W->dtype == RAD_F32);
    if (!w_as_is) {
        wbuf.resize((size_t)(cout * KK) * wel + 64);
        uint8_t* wp = wbuf.data();
        AVX_PARALLEL_FOR_IF(cout * KK >= AVX_PAR_MIN)
        for (int64_t co = 0; co < cout; ++co)
            for (int64_t ci = 0; ci < cin; ++ci)
                for (int64_t t = 0; t < k * k; ++t) {
                    const int64_t src = (co * cin + ci) * k * k + t, dst = co * KK + t * cin + ci;
                    if (wb16) ((uint16_t*)wp)[dst] = ((const uint16_t*)W->data)[src];
                    else      ((float*)wp)[dst] = ld_elem(W->data, W->dtype, src);
                }
    }
    RadTensor wt{};
    wt.data = w_as_is ? W->data : (void*)wbuf.data();
    wt.dtype = wdt;
    wt.rank = 2;
    wt.shape[0] = cout; wt.shape[1] = KK;
    wt.stride[0] = KK; wt.stride[1] = 1;

    /* ---- bands of whole output rows, or one row a band when y's rows are not back to back */
    const bool y_dense = yr == Wo * cout;
    const bool direct = k == 1 && stride == 1 && up == 1 && !down && xr == Win * cin &&
                        (xb || X->dtype == RAD_F32);
    /* A band's patches: at least 8 Mi elements (thousands of pixels, enough M for the GEMM's
     * tiles to fill the threads) and eight times the weight, so the GEMM's per-call weight pack
     * is amortised, but at most 32 Mi (64 MiB of bf16 the buffer keeps after the call). */
    int64_t band = Ho;
    if (!direct) {
        const int64_t want = std::min<int64_t>((int64_t)1 << 25,
                                               std::max<int64_t>((int64_t)1 << 23, 8 * cout * KK));
        band = std::max<int64_t>(1, want / std::max<int64_t>(1, Wo * KK));
    }
    if (!y_dense) band = 1;
    band = std::min(band, Ho);
    if (!direct) pbuf.resize((size_t)(band * Wo * KK) * ael + 64);
    if (narrow) {
        ybuf.resize((size_t)(band * Wo * cout) + 16);
        bbuf.resize((size_t)cout + 16);
        for (int64_t co = 0; co < cout; ++co) bbuf[(size_t)co] = ldt(B, co);
    }
    char* pp = (char*)pbuf.data();
    float* yp = ybuf.data();
    const float* bp = bbuf.data();
    for (int64_t oy0 = 0; oy0 < Ho; oy0 += band) {
        const int64_t nb = std::min(band, Ho - oy0), P = nb * Wo;
        RadTensor at{};
        at.dtype = adt;
        at.rank = 2;
        at.shape[0] = P; at.shape[1] = KK;
        at.stride[0] = KK; at.stride[1] = 1;
        if (direct) {
            at.data = (char*)X->data + (size_t)(oy0 * xr) * ael;
        } else {
            at.data = pp;
            AVX_PARALLEL_FOR_IF(P * KK >= AVX_PAR_MIN)
            for (int64_t p = 0; p < P; ++p) {
                const int64_t oy = oy0 + p / Wo, ox = p % Wo;
                char* dst = pp + (size_t)(p * KK) * ael;
                for (int64_t kh = 0; kh < k; ++kh) {
                    const int64_t iy = oy * stride + kh - pt;
                    for (int64_t kw = 0; kw < k; ++kw) {
                        const int64_t ix = ox * stride + kw - pl;
                        char* d = dst + (size_t)((kh * k + kw) * cin) * ael;
                        if (iy < 0 || iy >= Hv || ix < 0 || ix >= Wv) {
                            std::memset(d, 0, (size_t)cin * ael);
                            continue;
                        }
                        const int64_t xo = (iy / up) * xr + (ix / up) * cin;
                        if (xb) std::memcpy(d, (const uint16_t*)X->data + xo, (size_t)cin * 2);
                        else    row_to_f32(X->dtype, byte_at(X->data, X->dtype, xo), (float*)d,
                                           cin);
                    }
                }
            }
        }
        RadTensor yt{};
        yt.rank = 2;
        if (narrow) {
            /* y^T [cout, P] = W A^T into f32 pixel-major rows, then the bias and the rounding. */
            yt.data = yp;
            yt.dtype = RAD_F32;
            yt.shape[0] = cout; yt.shape[1] = P;
            yt.stride[0] = 1; yt.stride[1] = cout;
            const int st = gemm_nt_into(&wt, &at, nullptr, &yt, cout, P, KK);
            if (st < 0) return st;
            AVX_PARALLEL_FOR_IF(P * cout >= AVX_PAR_MIN)
            for (int64_t p = 0; p < P; ++p) {
                float* row = yp + p * cout;
                add_rows(row, bp, cout);
                const int64_t yo = (oy0 + p / Wo) * yr + (p % Wo) * cout;
                row_from_f32(Y->dtype, row, (void*)byte_at(Y->data, Y->dtype, yo), cout);
            }
        } else {
            yt.data = (void*)byte_at(Y->data, Y->dtype, oy0 * yr);
            yt.dtype = Y->dtype;
            yt.shape[0] = P; yt.shape[1] = cout;
            yt.stride[0] = cout; yt.stride[1] = 1;
            const int st = gemm_nt_into(&at, &wt, B, &yt, P, cout, KK);
            if (st < 0) return st;
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ l2norm_chan */
/* n1 = bf16(x / max(||x||, 1e-12)), n2 = bf16(n1 * sqrt(n)), y = bf16(n2 * gamma), then `act`
 * none or silu (bf16(y * sigmoid(y))), the roundings in y's dtype. */
AVX_KERNEL(l2norm_chan) {
    if (!rad_args_have(a, 3)) return RAD_E_INVAL;
    const RadTensor *X = &a->t[0], *G = &a->t[1], *Y = &a->t[2];
    const int64_t n = p_int(a, "n", 0);
    if (n <= 0 || numel(G) < n) return RAD_E_SHAPE;
    const char* act = p_str(a, "act", "none");
    const bool silu = act && !std::strcmp(act, "silu");
    if (!silu && act && std::strcmp(act, "none")) return RAD_E_INVAL;
    const int64_t rows = rows_of(Y, n);
    if (rows <= 0 || rows_of(X, n) < rows) return RAD_E_SHAPE;
    const float sq = (float)std::sqrt((double)n);
    const uint32_t dt = Y->dtype;
    const bool round_length = p_int(a, "round_length", 0) != 0;
    /* gamma read at linear offsets, as libref reads its [C, 1, 1(, 1)] weight. */
    float* gam = (float*)scratch_raw((size_t)(n + 16) * sizeof(float));
    for (int64_t c = 0; c < n; ++c) gam[c] = ld_elem(G->data, G->dtype, c);

    AVX_PARALLEL_FOR_IF(rows * n >= AVX_PAR_MIN)
    for (int64_t r = 0; r < rows; ++r) {
        float* buf = scratch_f32((size_t)(3 * n + 48));
        float *xs = buf, *v = buf + n + 16, *tmp = v + n + 16;
        const float* x = in_row(X, rowoff(X, r, n), n, xs);
        const float clamped = std::max(std::sqrt(row_sumsq(x, n)), 1e-12f);
        const float nrm = round_length ? narrow1(dt, clamped) : clamped;
        const vf vn = vf_set1(nrm), vq = vf_set1(sq);
        int64_t c = 0;
        for (; c + VF_N <= n; c += VF_N) vf_storeu(v + c, vf_div(vf_loadu(x + c), vn));
        for (; c < n; ++c) v[c] = x[c] / nrm;
        narrow_row(dt, v, n, tmp);
        for (c = 0; c + VF_N <= n; c += VF_N) vf_storeu(v + c, vf_mul(vf_loadu(v + c), vq));
        for (; c < n; ++c) v[c] *= sq;
        narrow_row(dt, v, n, tmp);
        mul_rows(v, gam, n);
        narrow_row(dt, v, n, tmp);
        if (silu) {
            const vf one = vf_set1(1.0f);
            for (c = 0; c + VF_N <= n; c += VF_N) {
                const vf y = vf_loadu(v + c);
                vf_storeu(v + c, vf_div(y, vf_add(one, vf_exp(vf_sub(vf_zero(), y)))));
            }
            for (; c < n; ++c) v[c] = v[c] / (1.0f + sc_exp(-v[c]));
        }
        out_row(Y, rowoff(Y, r, n), n, v);
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ d2s_add / s2d_avg_add */
/* d2s_add: y [2H, 2W * cout] += x [H, W * cin] repeated and dealt into 2x2 blocks,
 * y[2r+i, 2c+j, o] += x[r, c, (o F + off + 2i + j) / rep] (docs/OPS.md). Output row by output row:
 * the input row and the output row in f32, each output pixel's channels a gather of its input
 * pixel's through a per-(i, j) channel map, which is the identity when cin == cout. */
AVX_KERNEL(d2s_add) {
    if (!rad_args_have(a, 2)) return RAD_E_INVAL;
    const RadTensor *X = &a->t[0], *Y = &a->t[1];
    const int64_t cin = p_int(a, "cin", 0), cout = p_int(a, "cout", 0), ft = p_int(a, "ft", 1);
    if (cin <= 0 || cout <= 0 || (ft != 1 && ft != 2)) return RAD_E_SHAPE;
    if (X->rank != 2 || Y->rank != 2 || X->shape[1] % cin || Y->shape[1] % cout) return RAD_E_SHAPE;
    const int64_t H = X->shape[0], W = X->shape[1] / cin;
    if (H <= 0 || W <= 0) return RAD_E_SHAPE;
    if (Y->shape[0] != 2 * H || Y->shape[1] / cout != 2 * W) return RAD_E_SHAPE;
    const int64_t F = 4 * ft, off = ft == 2 ? 4 : 0;
    if ((cout * F) % cin) return RAD_E_SHAPE;
    const int64_t rep = cout * F / cin;
    const int64_t xr = X->stride[0], yr = Y->stride[0];
    int32_t* map = (int32_t*)scratch_raw((size_t)(4 * cout + 16) * sizeof(int32_t));
    bool ident = true;
    for (int64_t ij = 0; ij < 4; ++ij)
        for (int64_t o = 0; o < cout; ++o) {
            map[ij * cout + o] = (int32_t)((o * F + off + ij) / rep);
            ident = ident && map[ij * cout + o] == o;
        }
    const int64_t xn = W * cin, yn = 2 * W * cout;

    AVX_PARALLEL_FOR_IF(2 * H * yn >= AVX_PAR_MIN)
    for (int64_t oy = 0; oy < 2 * H; ++oy) {
        float* buf = scratch_f32((size_t)(xn + yn + 32));
        float *xs = buf, *ys = buf + xn + 16;
        const float* xrow = in_row(X, (oy / 2) * xr, xn, xs);
        const float* yrow = in_row(Y, oy * yr, yn, ys);
        if (yrow != ys) std::memcpy(ys, yrow, (size_t)yn * sizeof(float));
        const int64_t i = oy & 1;
        for (int64_t ox = 0; ox < 2 * W; ++ox) {
            const float* xp = xrow + (ox / 2) * cin;
            float* yp = ys + ox * cout;
            if (ident) {
                add_rows(yp, xp, cout);
                continue;
            }
            const int32_t* m = map + (2 * i + (ox & 1)) * cout;
            for (int64_t o = 0; o < cout; ++o) yp[o] += xp[m[o]];
        }
        out_row(Y, oy * yr, yn, ys);
    }
    return RAD_OK;
}

/* s2d_avg_add: y [H, W * cout] += the mean of each output channel's gs = cin F / cout dealt
 * values of x [2H, 2W * cin]; a dealt channel (c, t, i, j) is c F + 4t + 2i + j, and with ft 2
 * the frame t = 0 is the zero frame the mean still counts. Each sum runs in libref's order, over
 * the two input rows of an output row widened once. */
AVX_KERNEL(s2d_avg_add) {
    if (!rad_args_have(a, 2)) return RAD_E_INVAL;
    const RadTensor *X = &a->t[0], *Y = &a->t[1];
    const int64_t cin = p_int(a, "cin", 0), cout = p_int(a, "cout", 0), ft = p_int(a, "ft", 1);
    if (cin <= 0 || cout <= 0 || (ft != 1 && ft != 2)) return RAD_E_SHAPE;
    if (X->rank != 2 || Y->rank != 2 || X->shape[1] % cin || Y->shape[1] % cout) return RAD_E_SHAPE;
    const int64_t H = Y->shape[0], W = Y->shape[1] / cout;
    if (H <= 0 || W <= 0) return RAD_E_SHAPE;
    if (X->shape[0] != 2 * H || X->shape[1] / cin != 2 * W) return RAD_E_SHAPE;
    const int64_t F = 4 * ft;
    if ((cin * F) % cout) return RAD_E_SHAPE;
    const int64_t gs = cin * F / cout;
    const int64_t xr = X->stride[0], yr = Y->stride[0];
    const int64_t xn = 2 * W * cin, yn = W * cout;
    /* Each output channel's dealt values, as offsets into the two widened input rows (the second
     * row starts at xn); -1 marks a zero-frame value. */
    int32_t* rel = (int32_t*)scratch_raw((size_t)(cout * gs + 16) * sizeof(int32_t));
    for (int64_t o = 0; o < cout; ++o)
        for (int64_t gg = 0; gg < gs; ++gg) {
            const int64_t g = o * gs + gg;
            const int64_t c = g / F, rem = g % F, t = rem / 4, i = (rem % 4) / 2, j = rem % 2;
            rel[o * gs + gg] = (ft == 2 && t == 0) ? -1 : (int32_t)(i * xn + j * cin + c);
        }
    const float fgs = (float)gs;

    AVX_PARALLEL_FOR_IF(H * yn * gs >= AVX_PAR_MIN)
    for (int64_t oy = 0; oy < H; ++oy) {
        float* buf = scratch_f32((size_t)(2 * xn + 2 * yn + 64));
        float *xs = buf, *ys = buf + 2 * xn + 16, *tmp = ys + yn + 16;
        for (int64_t i = 0; i < 2; ++i) {
            const float* row = in_row(X, (2 * oy + i) * xr, xn, xs + i * xn);
            if (row != xs + i * xn) std::memcpy(xs + i * xn, row, (size_t)xn * sizeof(float));
        }
        for (int64_t ox = 0; ox < W; ++ox) {
            const float* xp = xs + 2 * ox * cin;
            for (int64_t o = 0; o < cout; ++o) {
                const int32_t* rr = rel + o * gs;
                float acc = 0.0f;
                for (int64_t gg = 0; gg < gs; ++gg)
                    if (rr[gg] >= 0) acc += xp[rr[gg]];
                tmp[ox * cout + o] = acc / fgs;
            }
        }
        narrow_row(Y->dtype, tmp, yn, ys);
        const float* yrow = in_row(Y, oy * yr, yn, ys);
        add_rows(tmp, yrow, yn);
        out_row(Y, oy * yr, yn, tmp);
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ to_rgba8 */
/* v = clamp(x, -1, 1), u = clamp(bf16(bf16(v / 2) + 0.5), 0, 1), byte = round-half-even(u * 255),
 * as diffusers' postprocess makes them. A NaN pixel is 0, as libref's conversion leaves it. */
AVX_KERNEL(to_rgba8) {
    if (!rad_args_have(a, 2)) return RAD_E_INVAL;
    const RadTensor *X = &a->t[0], *Y = &a->t[1];
    const int64_t n = p_int(a, "n", 0);
    if (n <= 0) return RAD_E_SHAPE;
    const int64_t rows = rows_of(Y, n);
    if (rows <= 0 || rows_of(X, n) < rows || Y->dtype != RAD_U8) return RAD_E_SHAPE;

    AVX_PARALLEL_FOR_IF(rows * n >= AVX_PAR_MIN)
    for (int64_t r = 0; r < rows; ++r) {
        float* buf = scratch_f32((size_t)(3 * n + 48));
        float *xs = buf, *u = buf + n + 16, *tmp = u + n + 16;
        const float* x = in_row(X, rowoff(X, r, n), n, xs);
        const vf lo = vf_set1(-1.0f), hi = vf_set1(1.0f), half = vf_set1(0.5f);
        int64_t c = 0;
        /* max(x, -1) takes -1 for a NaN lane, which ends at byte 0. */
        for (; c + VF_N <= n; c += VF_N)
            vf_storeu(u + c, vf_mul(vf_min(vf_max(vf_loadu(x + c), lo), hi), half));
        for (; c < n; ++c) {
            float v = x[c];
            v = v < -1.0f ? -1.0f : (v > 1.0f ? 1.0f : v);
            u[c] = v != v ? -0.5f : v * 0.5f;
        }
        narrow_row(RAD_BF16, u, n, tmp);
        for (c = 0; c + VF_N <= n; c += VF_N) vf_storeu(u + c, vf_add(vf_loadu(u + c), half));
        for (; c < n; ++c) u[c] += 0.5f;
        narrow_row(RAD_BF16, u, n, tmp);
        const vf zero = vf_zero(), k255 = vf_set1(255.0f);
        for (c = 0; c + VF_N <= n; c += VF_N)
            vf_storeu(u + c, vf_mul(vf_min(vf_max(vf_loadu(u + c), zero), hi), k255));
        for (; c < n; ++c) {
            const float v = u[c] < 0.0f ? 0.0f : (u[c] > 1.0f ? 1.0f : u[c]);
            u[c] = v * 255.0f;
        }
        const int64_t yb = rowoff(Y, r, n), ys = laststride(Y);
        uint8_t* out = (uint8_t*)Y->data;
        c = 0;
        if (ys == 1) {
#if AVX_LEVEL == 3
            for (; c + 16 <= n; c += 16)
                _mm_storeu_si128((__m128i*)(out + yb + c),
                                 _mm512_cvtepi32_epi8(_mm512_cvtps_epi32(_mm512_loadu_ps(u + c))));
#elif AVX_LEVEL == 2
            for (; c + 8 <= n; c += 8) {
                const __m256i q = _mm256_cvtps_epi32(_mm256_loadu_ps(u + c));
                __m128i p = _mm_packus_epi32(_mm256_castsi256_si128(q),
                                             _mm256_extracti128_si256(q, 1));
                p = _mm_packus_epi16(p, p);
                _mm_storel_epi64((__m128i*)(out + yb + c), p);
            }
#endif
        }
        for (; c < n; ++c) out[yb + c * ys] = (uint8_t)std::nearbyintf(u[c]);
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ gelu_tanh */
/* 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3))), tanh as (1 - e^(-2z)) / (1 + e^(-2z)) on
 * vf_exp, torch's form (avx_elementwise.cpp: act_mul says why that form). */
AVX_KERNEL(gelu_tanh) {
    if (!rad_args_have(a, 2)) return RAD_E_INVAL;
    const RadTensor *X = &a->t[0], *Y = &a->t[1];
    const int64_t n = p_int(a, "n", 0);
    if (n <= 0) return RAD_E_SHAPE;
    const int64_t rows = rows_of(Y, n);
    if (rows <= 0 || rows_of(X, n) < rows) return RAD_E_SHAPE;

    AVX_PARALLEL_FOR_IF(rows * n >= AVX_PAR_MIN)
    for (int64_t r = 0; r < rows; ++r) {
        float* buf = scratch_f32((size_t)(2 * n + 32));
        float *xs = buf, *y = buf + n + 16;
        const float* x = in_row(X, rowoff(X, r, n), n, xs);
        int64_t c = 0;
#if AVX_LEVEL > 0
        const vf one = vf_set1(1.0f), half = vf_set1(0.5f);
        const vf m2k0 = vf_set1(-2.0f * 0.7978845608028654f), k1 = vf_set1(0.044715f);
        for (; c + VF_N <= n; c += VF_N) {
            const vf g = vf_loadu(x + c);
            const vf inner = vf_fma(vf_mul(k1, g), vf_mul(g, g), g);
            const vf e = vf_exp(vf_mul(m2k0, inner));
            const vf t = vf_div(vf_sub(one, e), vf_add(one, e));
            vf_storeu(y + c, vf_mul(vf_mul(half, g), vf_add(one, t)));
        }
#endif
        for (; c < n; ++c) {
            const float g = x[c];
            y[c] = 0.5f * g * (1.0f + sc_tanh(0.7978845608028654f * (g + 0.044715f * g * g * g)));
        }
        out_row(Y, rowoff(Y, r, n), n, y);
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ gelu_quick */
/* CLIP's quick_gelu in libref's three roundings: a = rd(1.702 x), s = rd(sigmoid(a)),
 * y = rd(x s), libm's exp, element by element: a text encoder's feed-forward, small beside its
 * GEMMs. */
AVX_KERNEL(gelu_quick) {
    if (!rad_args_have(a, 2)) return RAD_E_INVAL;
    const RadTensor *X = &a->t[0], *Y = &a->t[1];
    const int64_t n = p_int(a, "n", 0);
    if (n <= 0) return RAD_E_SHAPE;
    const int64_t rows = rows_of(Y, n);
    if (rows <= 0 || rows_of(X, n) < rows) return RAD_E_SHAPE;
    const uint32_t dt = Y->dtype;
    AVX_PARALLEL_FOR_IF(rows * n >= AVX_PAR_MIN)
    for (int64_t r = 0; r < rows; ++r) {
        const int64_t xb = rowoff(X, r, n), xs = laststride(X);
        const int64_t yb = rowoff(Y, r, n), ys = laststride(Y);
        for (int64_t c = 0; c < n; ++c) {
            const float v = ldt(X, xb + c * xs);
            const float t = narrow1(dt, 1.702f * v);
            const float s = narrow1(dt, 1.0f / (1.0f + sc_exp(-t)));
            stt(Y, yb + c * ys, v * s);
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ scatter_add_rows */
/* x[idx[i]] = x[idx[i]] + v[i], rounded to x's dtype; a negative index adds nothing. Every index
 * is checked before the first write. Rows run in parallel only when no destination repeats: a
 * repeated one adds in index order, as libref adds it. */
AVX_KERNEL(scatter_add_rows) {
    if (!rad_args_have(a, 3)) return RAD_E_INVAL;
    const RadTensor *V = &a->t[0], *I = &a->t[1], *X = &a->t[2];
    const int64_t n = p_int(a, "n", 0);
    if (n <= 0) return RAD_E_SHAPE;
    const int64_t M = rows_of(V, n), dst_rows = rows_of(X, n);
    if (M <= 0 || numel(I) < M) return RAD_E_SHAPE;
    for (int64_t m = 0; m < M; ++m)
        if (ldi(I, offlin(I, m)) >= dst_rows) return RAD_E_INVAL;
    uint8_t* seen = (uint8_t*)scratch_raw((size_t)dst_rows + 64);
    std::memset(seen, 0, (size_t)dst_rows);
    bool distinct = true;
    for (int64_t m = 0; m < M && distinct; ++m) {
        const int64_t r = ldi(I, offlin(I, m));
        if (r < 0) continue;
        distinct = !seen[r];
        seen[r] = 1;
    }

    auto add_row = [&](int64_t m) {
        const int64_t r = ldi(I, offlin(I, m));
        if (r < 0) return;
        float* buf = scratch_f32((size_t)(2 * n + 32));
        float *vs = buf, *xs = buf + n + 16;
        const float* v = in_row(V, rowoff(V, m, n), n, vs);
        const float* x = in_row(X, rowoff(X, r, n), n, xs);
        if (x != xs) std::memcpy(xs, x, (size_t)n * sizeof(float));
        add_rows(xs, v, n);
        out_row(X, rowoff(X, r, n), n, xs);
    };
    if (!distinct) {
        for (int64_t m = 0; m < M; ++m) add_row(m);
        return RAD_OK;
    }
    AVX_PARALLEL_FOR_IF(M * n >= AVX_PAR_MIN)
    for (int64_t m = 0; m < M; ++m) add_row(m);
    return RAD_OK;
}

/* ------------------------------------------------------------------ table_add */
/* libref's table_add: y[r, l n + c] = x[r, c] + t[l, c], f32 sum rounded once to y's dtype. */
AVX_KERNEL(table_add) {
    if (!rad_args_have(a, 3)) return RAD_E_INVAL;
    const RadTensor *X = &a->t[0], *T = &a->t[1], *Y = &a->t[2];
    const int64_t n = p_int(a, "n", 0), L = p_int(a, "L", 0);
    if (n <= 0 || L <= 0 || numel(T) < L * n) return RAD_E_SHAPE;
    const int64_t rows = rows_of(Y, L * n);
    if (rows <= 0 || rows_of(X, n) < rows) return RAD_E_SHAPE;
    AVX_PARALLEL_FOR_IF(rows * L * n >= AVX_PAR_MIN)
    for (int64_t r = 0; r < rows; ++r) {
        float* buf = scratch_f32((size_t)(3 * n + 64));
        float *xs = buf, *ts = buf + n + 16, *p = ts + n + 16;
        const float* xv = in_row(X, rowoff(X, r, n), n, xs);
        for (int64_t l = 0; l < L; ++l) {
            const float* tv = in_row(T, l * n * laststride(T), n, ts);
            for (int64_t c = 0; c < n; ++c) p[c] = xv[c] + tv[c];
            out_row(Y, rowoff(Y, r, L * n) + l * n * laststride(Y), n, p);
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ mix_rows */
/* libref's mix_rows: y[r, c] = sum_i w[i] x[r k + i, c], f32 in ascending i, rounded once. */
AVX_KERNEL(mix_rows) {
    if (!rad_args_have(a, 3)) return RAD_E_INVAL;
    const RadTensor *X = &a->t[0], *W = &a->t[1], *Y = &a->t[2];
    const int64_t n = p_int(a, "n", 0), k = p_int(a, "k", 0);
    if (n <= 0 || k <= 0 || numel(W) < k) return RAD_E_SHAPE;
    const int64_t rows = rows_of(Y, n);
    if (rows <= 0 || rows_of(X, n) < rows * k) return RAD_E_SHAPE;
    std::vector<float> w((size_t)k);
    for (int64_t i = 0; i < k; ++i) w[(size_t)i] = ldt(W, i * laststride(W));
    AVX_PARALLEL_FOR_IF(rows * n * k >= AVX_PAR_MIN)
    for (int64_t r = 0; r < rows; ++r) {
        float* buf = scratch_f32((size_t)(2 * n + 64));
        float *xs = buf, *acc = buf + n + 16;
        for (int64_t c = 0; c < n; ++c) acc[c] = 0.0f;
        for (int64_t i = 0; i < k; ++i) {
            const float* xv = in_row(X, rowoff(X, r * k + i, n), n, xs);
            for (int64_t c = 0; c < n; ++c) acc[c] += w[(size_t)i] * xv[c];
        }
        out_row(Y, rowoff(Y, r, n), n, acc);
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ chan_stats */
/* libref's chan_stats: per-channel statistics held as weights, every step rounded as libref. */
AVX_KERNEL(chan_stats) {
    if (!rad_args_have(a, 4)) return RAD_E_INVAL;
    const RadTensor *X = &a->t[0], *Mn = &a->t[1], *Sd = &a->t[2], *Y = &a->t[3];
    const int64_t n = p_int(a, "n", 0);
    const bool var = p_int(a, "var", 0) != 0;
    const float eps = p_f32(a, "eps", 0.0f);
    const char* mode = p_str(a, "mode", "denorm");
    const bool norm = std::strcmp(mode, "norm") == 0;
    if (!norm && std::strcmp(mode, "denorm") != 0) return RAD_E_INVAL;
    if (n <= 0 || numel(Mn) < n || numel(Sd) < n) return RAD_E_SHAPE;
    const int64_t rows = rows_of(Y, n);
    if (rows <= 0 || rows_of(X, n) < rows) return RAD_E_SHAPE;
    const uint32_t dt = Y->dtype;
    std::vector<float> mu((size_t)n), sd((size_t)n);
    for (int64_t c = 0; c < n; ++c) {
        mu[(size_t)c] = narrow1(dt, ldt(Mn, c * laststride(Mn)));
        const float v = ldt(Sd, c * laststride(Sd));
        sd[(size_t)c] = narrow1(dt, var ? std::sqrt(v + eps) : v);
    }
    AVX_PARALLEL_FOR_IF(rows * n >= AVX_PAR_MIN)
    for (int64_t r = 0; r < rows; ++r) {
        float* buf = scratch_f32((size_t)(2 * n + 32));
        float *xs = buf, *o = buf + n + 16;
        const float* xv = in_row(X, rowoff(X, r, n), n, xs);
        for (int64_t c = 0; c < n; ++c)
            o[c] = norm ? narrow1(dt, narrow1(dt, xv[c] - mu[(size_t)c]) / sd[(size_t)c])
                        : narrow1(dt, narrow1(dt, xv[c] * sd[(size_t)c]) + mu[(size_t)c]);
        out_row(Y, rowoff(Y, r, n), n, o);
    }
    return RAD_OK;
}

/* ================================================================== the upscalers' ops
 * arch/esrgan, arch/realplksr and arch/dat: libref's scalar definitions (libref/ref_gen.cpp), the
 * same loops and roundings; image-sized but cheap beside the GEMMs that surround them. */
/* ------------------------------------------------------------------ add_scaled */
/* y = rd(a + alpha b), the product and sum in f32: a residual added at a scale (ESRGAN's dense
 * blocks add theirs at 0.2). y may be a or b. */
AVX_KERNEL(add_scaled) {
    if (!rad_args_have(a, 3)) return RAD_E_INVAL;
    const RadTensor *A = &a->t[0], *B = &a->t[1], *Y = &a->t[2];
    const int64_t n = p_int(a, "n", 0);
    const float alpha = p_f32(a, "alpha", 1.0f);
    if (n <= 0) return RAD_E_SHAPE;
    const int64_t rows = rows_of(Y, n);
    if (rows <= 0 || rows_of(A, n) < rows || rows_of(B, n) < rows) return RAD_E_SHAPE;
    AVX_PARALLEL_FOR_IF(AVX_PAR_MIN <= rows * n)
    for (int64_t r = 0; r < rows; ++r) {
        const int64_t ab = rowoff(A, r, n), as = laststride(A);
        const int64_t bb = rowoff(B, r, n), bs = laststride(B);
        const int64_t yb = rowoff(Y, r, n), ys = laststride(Y);
        for (int64_t c = 0; c < n; ++c)
            stt(Y, yb + c * ys, ldt(A, ab + c * as) + alpha * ldt(B, bb + c * bs));
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ pixel_unshuffle */
/* torch's pixel_unshuffle on an image with its channels innermost: x [H, W * C] (rows at their
 * own pitch), y [H / r, (W / r) * C r r], pixel (oy, ox) channel c r r + i r + j holding
 * x[oy r + i, ox r + j, c]. A copy. H and W must be multiples of r. */
AVX_KERNEL(pixel_unshuffle) {
    if (!rad_args_have(a, 2)) return RAD_E_INVAL;
    const RadTensor *x = &a->t[0], *y = &a->t[1];
    const int64_t C = p_int(a, "C", 0), r = p_int(a, "r", 0);
    if (C <= 0 || r <= 0 || x->rank != 2 || x->shape[1] % C) return RAD_E_SHAPE;
    const int64_t H = x->shape[0], W = x->shape[1] / C;
    if (H <= 0 || W <= 0 || H % r || W % r) return RAD_E_SHAPE;
    const int64_t Ho = H / r, Wo = W / r, Co = C * r * r;
    if (rows_of(y, Wo * Co) != Ho) return RAD_E_SHAPE;
    const int64_t xr = x->stride[0], xs = laststride(x), ys = laststride(y);
    AVX_PARALLEL_FOR_IF(AVX_PAR_MIN <= H * W * C)
    for (int64_t oy = 0; oy < Ho; ++oy) {
        const int64_t yb = rowoff(y, oy, Wo * Co);
        for (int64_t ox = 0; ox < Wo; ++ox)
            for (int64_t c = 0; c < C; ++c)
                for (int64_t i = 0; i < r; ++i)
                    for (int64_t j = 0; j < r; ++j)
                        stt(y, yb + (ox * Co + (c * r + i) * r + j) * ys,
                            ldt(x, (oy * r + i) * xr + ((ox * r + j) * C + c) * xs));
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ pixel_shuffle */
/* torch's pixel_shuffle with channels innermost, with an optional low-resolution residual added at
 * every sub-pixel (a nearest-neighbour upsample of `res`, which is RealPLKSR's repeat_interleave
 * of the input before its shuffle): x [H, W * C r r], res [H, W * C] or none, y [H r, W r * C],
 *
 *   y[oy r + i, ox r + j, c] = rd(x[oy, ox, c r r + i r + j] + res[oy, ox, c])
 *
 * the sum in f32. */
AVX_KERNEL(pixel_shuffle) {
    if (a->n_t < 3 || !a->t[0].data || !a->t[2].data) return RAD_E_INVAL;
    const RadTensor *x = &a->t[0], *res = rad_arg_in(a, 1), *y = &a->t[2];
    const int64_t C = p_int(a, "C", 0), r = p_int(a, "r", 0);
    if (C <= 0 || r <= 0 || x->rank != 2 || x->shape[1] % (C * r * r)) return RAD_E_SHAPE;
    const int64_t H = x->shape[0], W = x->shape[1] / (C * r * r), Ci = C * r * r;
    if (H <= 0 || W <= 0 || rows_of(y, W * r * C) != H * r) return RAD_E_SHAPE;
    if (res && (res->rank != 2 || res->shape[0] < H || res->shape[1] < W * C)) return RAD_E_SHAPE;
    const int64_t xr = x->stride[0], xs = laststride(x), ys = laststride(y);
    const int64_t rr = res ? res->stride[0] : 0, rs = res ? laststride(res) : 0;
    AVX_PARALLEL_FOR_IF(AVX_PAR_MIN <= H * W * Ci)
    for (int64_t oy = 0; oy < H; ++oy)
        for (int64_t i = 0; i < r; ++i) {
            const int64_t yb = rowoff(y, oy * r + i, W * r * C);
            for (int64_t ox = 0; ox < W; ++ox)
                for (int64_t j = 0; j < r; ++j)
                    for (int64_t c = 0; c < C; ++c) {
                        float v = ldt(x, oy * xr + (ox * Ci + c * r * r + i * r + j) * xs);
                        if (res) v += ldt(res, oy * rr + (ox * C + c) * rs);
                        stt(y, yb + ((ox * r + j) * C + c) * ys, v);
                    }
        }
    return RAD_OK;
}
/* ------------------------------------------------------------------ conv2d_dw */
/* A depthwise k x k convolution over an image held as rows: x [M, n] (row r is pixel (r / width,
 * r % width), rows at their own pitch, so a column slice of a wider plane serves), w [n, k k],
 * b [n] or none, zero padding to the same size. `act` none or gelu (exact), then an optional gate:
 *
 *   y[r, c] = rd(g[r, c] * act(b[c] + sum w[c, ky k + kx] x[pixel + (ky - k/2, kx - k/2), c]))
 *
 * in f32 with one rounding (DAT's BatchNorm-folded dwconv + GELU, and its spatial gate). */
AVX_KERNEL(conv2d_dw) {
    if (a->n_t < 5 || !a->t[0].data || !a->t[1].data || !a->t[4].data) return RAD_E_INVAL;
    const RadTensor *x = &a->t[0], *w = &a->t[1], *b = rad_arg_in(a, 2), *g = rad_arg_in(a, 3), *y = &a->t[4];
    const int64_t n = p_int(a, "n", 0), width = p_int(a, "width", 0), k = p_int(a, "k", 3);
    static const char* kActs[] = { "none", "gelu" };
    const int act = p_enum(a, "act", kActs, 2, 0);
    if (n <= 0 || width <= 0 || k <= 0 || k % 2 == 0 || act < 0) return RAD_E_SHAPE;
    const int64_t rows = rows_of(y, n);
    if (rows <= 0 || rows % width || rows_of(x, n) < rows || numel(w) < n * k * k ||
        (b && numel(b) < n) || (g && rows_of(g, n) < rows))
        return RAD_E_SHAPE;
    const int64_t H = rows / width, pad = k / 2;
    const int64_t xs = laststride(x), ys = laststride(y), gs = g ? laststride(g) : 0;
    AVX_PARALLEL_FOR_IF(AVX_PAR_MIN <= rows * n * k * k)
    for (int64_t r = 0; r < rows; ++r) {
        const int64_t py = r / width, px = r % width;
        const int64_t yb = rowoff(y, r, n), gb = g ? rowoff(g, r, n) : 0;
        for (int64_t c = 0; c < n; ++c) {
            float acc = b ? ldt(b, offlin(b, c)) : 0.0f;
            for (int64_t ky = 0; ky < k; ++ky) {
                const int64_t sy = py + ky - pad;
                if (sy < 0 || sy >= H) continue;
                for (int64_t kx = 0; kx < k; ++kx) {
                    const int64_t sx = px + kx - pad;
                    if (sx < 0 || sx >= width) continue;
                    acc += ldt(x, rowoff(x, sy * width + sx, n) + c * xs) *
                           ldt(w, offlin(w, c * k * k + ky * k + kx));
                }
            }
            if (act == 1) acc = 0.5f * acc * (1.0f + sc_erf(acc * 0.70710678118654752f));
            if (g) acc *= ldt(g, gb + c * gs);
            stt(y, yb + c * ys, acc);
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ wavelet_blur */
/* One level of StableSR's wavelet decomposition (SeedVR2's colour fix): frames of H x W pixels
 * held as rows, x [M, n] at its own pitch with geom = (T, H, W, d), each frame blurred alone by
 * the 3 x 3 kernel K = [1 2 1]^T [1 2 1] / 16 at dilation d, its edges replicated:
 *
 *   y[t, i, j, c] = rd(sum K[a][b] x[t, clamp(i + (a - 1) d, 0, H - 1), clamp(j + (b - 1) d, 0, W - 1), c])
 *
 * in f32, row by row, one rounding. */
AVX_KERNEL(wavelet_blur) {
    if (!rad_args_have(a, 3)) return RAD_E_INVAL;
    const RadTensor *x = &a->t[0], *g = &a->t[1], *y = &a->t[2];
    const int64_t n = p_int(a, "n", 0);
    if (n <= 0 || numel(g) < 4) return RAD_E_SHAPE;
    const int64_t T = ldi(g, 0), H = ldi(g, 1), W = ldi(g, 2), d = ldi(g, 3);
    const int64_t rows = rows_of(y, n);
    if (T <= 0 || H <= 0 || W <= 0 || d <= 0 || rows != T * H * W || rows_of(x, n) < rows)
        return RAD_E_SHAPE;
    static const float kTap[3] = { 0.25f, 0.5f, 0.25f };
    const int64_t xs = laststride(x), ys = laststride(y);
    AVX_PARALLEL_FOR_IF(AVX_PAR_MIN <= rows * n * 9)
    for (int64_t r = 0; r < rows; ++r) {
        const int64_t frame = r / (H * W) * (H * W), i = r / W % H, j = r % W;
        const int64_t yb = rowoff(y, r, n);
        for (int64_t c = 0; c < n; ++c) {
            float acc = 0.0f;
            for (int64_t ka = 0; ka < 3; ++ka) {
                const int64_t si = std::clamp(i + (ka - 1) * d, int64_t(0), H - 1);
                for (int64_t kb = 0; kb < 3; ++kb) {
                    const int64_t sj = std::clamp(j + (kb - 1) * d, int64_t(0), W - 1);
                    acc += kTap[ka] * kTap[kb] * ldt(x, rowoff(x, frame + si * W + sj, n) + c * xs);
                }
            }
            stt(y, yb + c * ys, acc);
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ attn_swin */
/* Window self-attention over an image held as rows (DAT's spatial attention, Swin's shifted
 * windows): q, k, v, out [M, n_head head_dim] at their own pitch, pixel (r / width, r % width).
 * The image is rolled by (-shift_h, -shift_w) and cut into win_h x win_w windows; window token
 * i = (yi, xi) attends to every token j of its window with
 *
 *   s_ij = scale q_i . k_j + bias[(yi - yj + win_h - 1)(2 win_w - 1) + xi - xj + win_w - 1, head]
 *          + (-100 when the image is shifted and i, j lie in different regions)
 *
 * where a row y' of the rolled image is region 0 below H - win_h, 1 below H - shift_h, 2 after
 * (columns the same, region = 3 row + column): the masks Swin and DAT build. The result goes back
 * to the token's own pixel. softmax and sums in f32 (double here), one rounding. H and width must
 * be multiples of the window. */
AVX_KERNEL(attn_swin) {
    if (!rad_args_have(a, 5)) return RAD_E_INVAL;
    const RadTensor *q = &a->t[0], *k = &a->t[1], *v = &a->t[2], *bias = &a->t[3], *o = &a->t[4];
    const int64_t hd = p_int(a, "head_dim", 0), nh = p_int(a, "n_head", 0);
    const int64_t width = p_int(a, "width", 0);
    const int64_t wh = p_int(a, "win_h", 0), ww = p_int(a, "win_w", 0);
    const int64_t sh = p_int(a, "shift_h", 0), sw = p_int(a, "shift_w", 0);
    const double scale = p_f32(a, "scale", 1.0f);
    const int64_t C = hd * nh;
    if (hd <= 0 || nh <= 0 || width <= 0 || wh <= 0 || ww <= 0 || sh < 0 || sw < 0 || sh >= wh ||
        sw >= ww)
        return RAD_E_SHAPE;
    const int64_t rows = rows_of(o, C);
    if (rows <= 0 || rows % width) return RAD_E_SHAPE;
    const int64_t H = rows / width;
    if (H % wh || width % ww || rows_of(q, C) < rows || rows_of(k, C) < rows ||
        rows_of(v, C) < rows || numel(bias) < (2 * wh - 1) * (2 * ww - 1) * nh)
        return RAD_E_SHAPE;
    const bool shifted = sh > 0 || sw > 0;
    const int64_t N = wh * ww, nwy = H / wh, nwx = width / ww;
    const int64_t qs = laststride(q), ks = laststride(k), vs = laststride(v), os = laststride(o);
    auto region = [&](int64_t yr, int64_t xr) -> int {
        const int ry = yr < H - wh ? 0 : yr < H - sh ? 1 : 2;
        const int rx = xr < width - ww ? 0 : xr < width - sw ? 1 : 2;
        return ry * 3 + rx;
    };
    AVX_PARALLEL_FOR_IF(AVX_PAR_MIN <= nwy * nwx * nh * N * N * hd)
    for (int64_t wi = 0; wi < nwy * nwx; ++wi) {
        const int64_t wy = wi / nwx, wx = wi % nwx;
        std::vector<int64_t> row(N);
        std::vector<int> reg(N);
        for (int64_t t = 0; t < N; ++t) {
            const int64_t yr = wy * wh + t / ww, xr = wx * ww + t % ww;
            row[t] = ((yr + sh) % H) * width + (xr + sw) % width;
            reg[t] = region(yr, xr);
        }
        std::vector<double> s(N), acc(hd);
        for (int64_t h = 0; h < nh; ++h)
            for (int64_t i = 0; i < N; ++i) {
                const int64_t qb = rowoff(q, row[i], C) + h * hd * qs;
                double mx = -INFINITY;
                for (int64_t j = 0; j < N; ++j) {
                    const int64_t kb = rowoff(k, row[j], C) + h * hd * ks;
                    double d = 0.0;
                    for (int64_t e = 0; e < hd; ++e)
                        d += (double)ldt(q, qb + e * qs) * (double)ldt(k, kb + e * ks);
                    const int64_t dy = i / ww - j / ww + wh - 1, dx = i % ww - j % ww + ww - 1;
                    d = d * scale + ldt(bias, offlin(bias, (dy * (2 * ww - 1) + dx) * nh + h));
                    if (shifted && reg[i] != reg[j]) d += -100.0;
                    s[j] = d;
                    mx = std::max(mx, d);
                }
                double sum = 0.0;
                for (int64_t j = 0; j < N; ++j) {
                    s[j] = (mx == -INFINITY || s[j] == -INFINITY) ? 0.0 : std::exp(s[j] - mx);
                    sum += s[j];
                }
                std::fill(acc.begin(), acc.end(), 0.0);
                for (int64_t j = 0; j < N; ++j) {
                    const int64_t vb = rowoff(v, row[j], C) + h * hd * vs;
                    for (int64_t e = 0; e < hd; ++e) acc[e] += s[j] * (double)ldt(v, vb + e * vs);
                }
                const int64_t ob = rowoff(o, row[i], C) + h * hd * os;
                for (int64_t e = 0; e < hd; ++e)
                    stt(o, ob + e * os, sum > 0.0 ? (float)(acc[e] / sum) : 0.0f);
            }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ attn_xca_map, attn_xca_apply */
/* Cross-covariance (channel) attention, XCiT's and DAT's: each head's channels attend to each
 * other over all M rows. attn_xca_map makes the map: q, k [M, n_head head_dim] at their own pitch,
 * temp [n_head], A f32 [n_head head_dim, head_dim],
 *
 *   A[h, i, :] = softmax_j(temp[h] (sum_r q[r, h d + i] k[r, h d + j]) / (|q_i| |k_j|))
 *
 * with |x_c| = max(sqrt(sum_r x[r, c]^2), 1e-12) (F.normalize over the rows). attn_xca_apply
 * applies it: out[r, h d + i] = rd(sum_j A[h, i, j] v[r, h d + j]). */
AVX_KERNEL(attn_xca_map) {
    if (!rad_args_have(a, 4)) return RAD_E_INVAL;
    const RadTensor *q = &a->t[0], *k = &a->t[1], *temp = &a->t[2], *A = &a->t[3];
    const int64_t hd = p_int(a, "head_dim", 0), nh = p_int(a, "n_head", 0), C = hd * nh;
    if (hd <= 0 || nh <= 0) return RAD_E_SHAPE;
    const int64_t rows = rows_of(q, C);
    if (rows <= 0 || rows_of(k, C) < rows || numel(temp) < nh || numel(A) < C * hd)
        return RAD_E_SHAPE;
    const int64_t qs = laststride(q), ks = laststride(k);
    AVX_PARALLEL_FOR_IF(AVX_PAR_MIN <= C * hd * rows)
    for (int64_t h = 0; h < nh; ++h) {
        std::vector<double> nq(hd, 0.0), nk(hd, 0.0), G((size_t)(hd * hd), 0.0);
        for (int64_t r = 0; r < rows; ++r) {
            const int64_t qb = rowoff(q, r, C) + h * hd * qs, kb = rowoff(k, r, C) + h * hd * ks;
            for (int64_t i = 0; i < hd; ++i) {
                const double qi = ldt(q, qb + i * qs);
                nq[i] += qi * qi;
                for (int64_t j = 0; j < hd; ++j) G[i * hd + j] += qi * (double)ldt(k, kb + j * ks);
            }
            for (int64_t j = 0; j < hd; ++j) {
                const double kj = ldt(k, kb + j * ks);
                nk[j] += kj * kj;
            }
        }
        const double t = ldt(temp, offlin(temp, h));
        for (int64_t i = 0; i < hd; ++i) {
            const double qn = std::max(std::sqrt(nq[i]), 1e-12);
            std::vector<double> s(hd);
            double mx = -INFINITY;
            for (int64_t j = 0; j < hd; ++j) {
                s[j] = t * G[i * hd + j] / (qn * std::max(std::sqrt(nk[j]), 1e-12));
                mx = std::max(mx, s[j]);
            }
            double sum = 0.0;
            for (int64_t j = 0; j < hd; ++j) {
                s[j] = (mx == -INFINITY || s[j] == -INFINITY) ? 0.0 : std::exp(s[j] - mx);
                sum += s[j];
            }
            for (int64_t j = 0; j < hd; ++j)
                stt(A, offlin(A, (h * hd + i) * hd + j), sum > 0.0 ? (float)(s[j] / sum) : 0.0f);
        }
    }
    return RAD_OK;
}

AVX_KERNEL(attn_xca_apply) {
    if (!rad_args_have(a, 3)) return RAD_E_INVAL;
    const RadTensor *A = &a->t[0], *v = &a->t[1], *o = &a->t[2];
    const int64_t hd = p_int(a, "head_dim", 0), nh = p_int(a, "n_head", 0), C = hd * nh;
    if (hd <= 0 || nh <= 0) return RAD_E_SHAPE;
    const int64_t rows = rows_of(o, C);
    if (rows <= 0 || rows_of(v, C) < rows || numel(A) < C * hd) return RAD_E_SHAPE;
    const int64_t vs = laststride(v), os = laststride(o);
    AVX_PARALLEL_FOR_IF(AVX_PAR_MIN <= rows * C * hd)
    for (int64_t r = 0; r < rows; ++r) {
        const int64_t vb = rowoff(v, r, C), ob = rowoff(o, r, C);
        for (int64_t c = 0; c < C; ++c) {
            const int64_t h = c / hd;
            float acc = 0.0f;
            for (int64_t j = 0; j < hd; ++j)
                acc += ldt(A, offlin(A, c * hd + j)) * ldt(v, vb + (h * hd + j) * vs);
            stt(o, ob + c * os, acc);
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ gate_mix */
/* y[r, c] = rd(a[r, c] gc[c] + b[r, c] gr[r]): two planes, one gated per column by the row gc
 * [1, n], the other per row by the column gr [M, 1] (its first column at its own pitch); DAT's
 * adaptive interaction of its attention and convolution branches. f32 inside, one rounding. */
AVX_KERNEL(gate_mix) {
    if (!rad_args_have(a, 5)) return RAD_E_INVAL;
    const RadTensor *A = &a->t[0], *gc = &a->t[1], *B = &a->t[2], *gr = &a->t[3], *y = &a->t[4];
    const int64_t n = p_int(a, "n", 0);
    if (n <= 0) return RAD_E_SHAPE;
    const int64_t rows = rows_of(y, n);
    if (rows <= 0 || rows_of(A, n) < rows || rows_of(B, n) < rows || numel(gc) < n ||
        gr->rank < 1 || gr->shape[0] < rows)
        return RAD_E_SHAPE;
    const int64_t as = laststride(A), bs = laststride(B), ys = laststride(y);
    const int64_t gcs = laststride(gc), grs = gr->stride[0];
    AVX_PARALLEL_FOR_IF(AVX_PAR_MIN <= rows * n)
    for (int64_t r = 0; r < rows; ++r) {
        const int64_t ab = rowoff(A, r, n), bb = rowoff(B, r, n), yb = rowoff(y, r, n);
        const float g = ldt(gr, r * grs);
        for (int64_t c = 0; c < n; ++c)
            stt(y, yb + c * ys, ldt(A, ab + c * as) * ldt(gc, c * gcs) + ldt(B, bb + c * bs) * g);
    }
    return RAD_OK;
}
