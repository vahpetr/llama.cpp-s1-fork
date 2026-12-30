/* avx_block_sparse.cpp -- FlashVSR's block-sparse attention (docs/OPS.md, "Video generation"):
 * attn_block_select's selection over pooled blocks and attn_block_sparse's masked attention.
 *
 * attn_block_select is libref's (libref/ref_block_sparse.cpp) bit for bit, since one block more or
 * less changes what a whole query block sees: a logit's dot runs over the head in libref's order
 * with the vector lanes across key blocks and every product rounded before its add, then the
 * softmax and the per-head threshold are libref's arithmetic step for step, its exp included.
 *
 * attn_block_sparse: a task is one (query block, head). The keys of the blocks its mask row keeps
 * are widened once, then each query row takes its logits as vector dots over the head, the
 * two-pass softmax, and P V. Results differ from libref in the dots' summation order, within the
 * attention tolerance. Each output row is one task's, so they do not depend on the thread count.
 */
#include "avx_vec.h"
#include "avx_common.h"

#include <algorithm>
#include <functional>
#include <vector>

using namespace avx;

namespace {

/* A product the compiler may not fuse into the next add: libref rounds every product before the
 * sum (it is built without contraction, this plugin with -ffp-contract=fast). */
inline vf keep(vf x) {
#if AVX_LEVEL == 3
    __asm__("" : "+v"(x));
#else
    __asm__("" : "+x"(x));
#endif
    return x;
}
#if AVX_LEVEL >= 1
inline float keep(float x) {
#if AVX_LEVEL == 3
    __asm__("" : "+v"(x));
#else
    __asm__("" : "+x"(x));
#endif
    return x;
}
#endif

/* An operand read as [rows, cols] at its row pitch (libref's). */
struct Rows {
    const RadTensor* t = nullptr;
    int64_t rs = 0, cs = 1;
    float at(int64_t r, int64_t c) const { return ldt(t, r * rs + c * cs); }
    int64_t off(int64_t r, int64_t c) const { return r * rs + c * cs; }
};

bool rows_view(const RadTensor* t, int64_t cols, int64_t rows, Rows* v) {
    if (!t || rows_of(t, cols) < rows) return false;
    *v = { t, row_stride(t, cols), laststride(t) };
    return true;
}

}  // namespace

/* ------------------------------------------------------------------ attn_block_select */
AVX_KERNEL(attn_block_select) {
    if (!rad_args_have(a, 4)) return RAD_E_INVAL;
    const RadTensor *q = &a->t[0], *k = &a->t[1], *p = &a->t[2], *mask = &a->t[3];
    const RadTensor* geom = rad_arg_in(a, 4);
    const int64_t heads = p_int(a, "heads", 0), hd = p_int(a, "head_dim", 0);
    int64_t gh = p_int(a, "grid_h", 0), gw = p_int(a, "grid_w", 0);
    const int64_t radius = p_int(a, "radius", -1);
    int64_t topk = p_int(a, "topk", -1);
    if (geom) {
        if (geom->dtype != RAD_I32) return RAD_E_DTYPE;
        if (numel(geom) < 3) return RAD_E_SHAPE;
        gh = ldi(geom, offlin(geom, 0));
        gw = ldi(geom, offlin(geom, 1));
        topk = ldi(geom, offlin(geom, 2));
    }
    if (heads <= 0 || hd <= 0 || gh <= 0 || gw <= 0 || radius < 0 || topk < 0)
        return RAD_E_SHAPE;
    if (p->dtype != RAD_F32 || mask->dtype != RAD_U8) return RAD_E_DTYPE;
    const int64_t width = heads * hd, nq = rows_of(q, width), nk = rows_of(k, width);
    if (nq <= 0 || nk <= 0) return RAD_E_SHAPE;
    Rows Q, K, P, Mk;
    if (!rows_view(q, width, nq, &Q) || !rows_view(k, width, nk, &K) ||
        !rows_view(p, nk, heads * nq, &P) || !rows_view(mask, nk, heads * nq, &Mk))
        return RAD_E_SHAPE;
    const int64_t grid = gh * gw;
    auto near = [&](int64_t i, int64_t j) {
        const int64_t si = i % grid, sj = j % grid;
        return std::abs(si / gw - sj / gw) <= radius && std::abs(si % gw - sj % gw) <= radius;
    };
    uint8_t* const m = (uint8_t*)mask->data;
    float* const pf = (float*)p->data;
    const float root = std::sqrt((float)hd);

    /* The keys transposed, [heads hd][nk], so the lanes run across key blocks. */
    std::vector<float> kt((size_t)(width * nk));
    for (int64_t j = 0; j < nk; ++j)
        for (int64_t c = 0; c < width; ++c) kt[(size_t)(c * nk + j)] = K.at(j, c);

    AVX_PARALLEL_FOR_IF(heads * nq * nk * hd >= AVX_PAR_MIN)
    for (int64_t hi = 0; hi < heads * nq; ++hi) {
        const int64_t h = hi / nq, i = hi % nq;
        float* buf = scratch_f32((size_t)(hd + nk) + 16);
        float* qr = buf;
        float* s = buf + hd;
        for (int64_t d = 0; d < hd; ++d) qr[d] = Q.at(i, h * hd + d);
        const float* kh = kt.data() + h * hd * nk;
        int64_t j = 0;
        for (; j + VF_N <= nk; j += VF_N) {
            vf dot = vf_zero();
            for (int64_t d = 0; d < hd; ++d)
                dot = keep(vf_add(dot, keep(vf_mul(vf_set1(qr[d]), vf_loadu(kh + d * nk + j)))));
            vf_storeu(s + j, vf_div(dot, vf_set1(root)));
        }
        for (; j < nk; ++j) {
            float dot = 0.0f;
            for (int64_t d = 0; d < hd; ++d) dot = keep(dot + keep(qr[d] * kh[d * nk + j]));
            s[j] = dot / root;
        }
        float peak = -INFINITY;
        for (j = 0; j < nk; ++j)
            if (near(i, j)) peak = std::max(peak, s[j]);
        float sum = 0.0f;
        for (j = 0; j < nk; ++j)
            if (near(i, j)) sum += peak > -INFINITY ? sc_exp(s[j] - peak) : 0.0f;
        const float norm = peak + sc_log(sum);
        for (j = 0; j < nk; ++j)
            pf[P.off(hi, j)] = near(i, j) ? (peak > -INFINITY ? sc_exp(s[j] - norm) : 0.0f) : -1.0f;
    }

    auto gt_f = [](float x, float y) {
        const bool nx = std::isnan(x), ny = std::isnan(y);
        if (nx != ny) return !nx;
        return x > y;
    };
    AVX_PARALLEL_FOR_IF(heads * nq * nk >= AVX_PAR_MIN)
    for (int64_t h = 0; h < heads; ++h) {
        float* all = scratch_f32((size_t)(nq * nk));
        int64_t nall = 0;
        for (int64_t i = 0; i < nq; ++i)
            for (int64_t j = 0; j < nk; ++j)
                if (near(i, j)) all[nall++] = pf[P.off(h * nq + i, j)];
        float threshold = -INFINITY;
        if (topk < nall) {
            std::nth_element(all, all + topk, all + nall, gt_f);
            threshold = all[topk];
        }
        for (int64_t i = 0; i < nq; ++i) {
            const int64_t r = h * nq + i;
            int64_t first = -1, kept = 0;
            for (int64_t j = 0; j < nk; ++j) {
                const bool cand = near(i, j), on = cand && pf[P.off(r, j)] > threshold;
                if (cand && first < 0) first = j;
                kept += on;
                m[Mk.off(r, j)] = on;
            }
            if (!kept && first >= 0) m[Mk.off(r, first)] = 1;
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ attn_block_sparse */
AVX_KERNEL(attn_block_sparse) {
    if (!rad_args_have(a, 3) || !rad_arg_in(a, 4)) return RAD_E_INVAL;
    const RadTensor *q = &a->t[0], *k = &a->t[1], *v = &a->t[2], *o = &a->t[4];
    const RadTensor* mask = rad_arg_in(a, 3);
    const int64_t heads = p_int(a, "heads", 0), hd = p_int(a, "head_dim", 0);
    const int64_t block = p_int(a, "block", 0);
    if (heads <= 0 || hd <= 0 || block <= 0) return RAD_E_SHAPE;
    const int64_t width = heads * hd, M = rows_of(o, width), N = rows_of(k, width);
    if (M <= 0 || N <= 0) return RAD_E_SHAPE;
    Rows Q, K, V, O, Mk;
    if (!rows_view(q, width, M, &Q) || !rows_view(k, width, N, &K) ||
        !rows_view(v, width, N, &V) || !rows_view(o, width, M, &O))
        return RAD_E_SHAPE;
    const int64_t nq = M / block, nk = N / block;
    if (mask && mask->dtype != RAD_U8) return RAD_E_DTYPE;
    if (mask && (M % block || N % block || !rows_view(mask, nk, heads * nq, &Mk)))
        return RAD_E_SHAPE;
    const uint8_t* const m = mask ? (const uint8_t*)mask->data : nullptr;
    const float root = std::sqrt((float)hd);
    const int64_t nb = (M + block - 1) / block;

#ifdef _OPENMP
    AVX_PRAGMA(omp parallel for schedule(dynamic, 1) if(M * heads * hd >= AVX_PAR_MIN ||
               avx_par_forced()) num_threads(avx_team_size()))
#endif
    for (int64_t u = 0; u < nb * heads; ++u) {
        const int64_t b = u / heads, h = u % heads;
        /* The keys this query block sees, ascending. */
        static thread_local std::vector<int64_t> keys;
        keys.clear();
        if (m) {
            for (int64_t j = 0; j < nk; ++j)
                if (m[Mk.off(h * nq + b, j)])
                    for (int64_t key = j * block; key < (j + 1) * block; ++key) keys.push_back(key);
        } else {
            for (int64_t key = 0; key < N; ++key) keys.push_back(key);
        }
        const int64_t n = (int64_t)keys.size();
        float* buf = scratch_f32((size_t)(2 * n * hd + 2 * hd + n) + 32);
        float* kw = buf;
        float* vw = kw + n * hd;
        float* qr = vw + n * hd;
        float* e = qr + hd;
        float* acc = e + n;
        for (int64_t s = 0; s < n; ++s)
            for (int64_t d = 0; d < hd; ++d) {
                kw[s * hd + d] = K.at(keys[(size_t)s], h * hd + d);
                vw[s * hd + d] = V.at(keys[(size_t)s], h * hd + d);
            }
        for (int64_t r = b * block; r < std::min(M, (b + 1) * block); ++r) {
            for (int64_t d = 0; d < hd; ++d) qr[d] = Q.at(r, h * hd + d);
            float peak = -INFINITY;
            for (int64_t s = 0; s < n; ++s) {
                e[s] = dotf(qr, kw + s * hd, hd) / root;
                peak = std::max(peak, e[s]);
            }
            float sum = 0.0f;
            for (int64_t s = 0; s < n; ++s) {
                e[s] = peak > -INFINITY ? sc_exp(e[s] - peak) : 0.0f;
                sum += e[s];
            }
            std::memset(acc, 0, (size_t)hd * sizeof(float));
            const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
            for (int64_t s = 0; s < n; ++s) {
                const float w = e[s] * inv;
                const float* vr = vw + s * hd;
                int64_t d = 0;
                for (; d + VF_N <= hd; d += VF_N)
                    vf_storeu(acc + d, vf_fma(vf_set1(w), vf_loadu(vr + d), vf_loadu(acc + d)));
                for (; d < hd; ++d) acc[d] += w * vr[d];
            }
            for (int64_t d = 0; d < hd; ++d) stt(o, O.off(r, h * hd + d), acc[d]);
        }
    }
    return RAD_OK;
}
