/* Nemotron's text/vision rotary, patch merger and materialized BF16 attention.
 * Separate ops preserve existing rotary, attention and merger contracts. */
#include "avx_vec.h"
#include "avx_common.h"

#include "rad_yarn.h"

#include <algorithm>
#include <vector>

using namespace avx;

AVX_KERNEL(pixtral_rope) {
    if (!rad_args_have(a, 2)) return RAD_E_INVAL;
    const RadTensor *x = &a->t[0], *rc = &a->t[1];
    // The issue's row views can be smaller than the resolved M capacity band.
    const int64_t M = x->rank == 2 ? x->shape[0] : 0;
    const int64_t D = p_int(a, "head_dim", 0), H = p_int(a, "n_head", 0);
    const float theta = p_f32(a, "theta", 0);
    if (M <= 0 || M > p_int(a, "M", 0) || D <= 0 || D % 4 || H <= 0 || !(theta > 0) ||
        !std::isfinite(theta) || x->shape[1] != 3 * H * D ||
        rc->rank != 2 || rc->shape[0] != 2 || rc->shape[1] != M)
        return RAD_E_SHAPE;
    if (rc->dtype != RAD_I32 || (x->dtype != RAD_BF16 && x->dtype != RAD_F32)) return RAD_E_DTYPE;
    for (int64_t r = 0; r < 2; ++r)
        for (int64_t p = 0; p < M; ++p)
            if (ldi(rc, r * rc->stride[0] + p * rc->stride[1]) < 0) return RAD_E_INVAL;
    std::vector<float> inv((size_t)(D / 2));
    for (int64_t i = 0; i < D / 2; ++i) {
        const int64_t axis = i / (D / 4), j = i % (D / 4);
        inv[(size_t)i] = 1.0f / sc_pow(theta, (float)(4 * j + 2 * axis) / D);
    }
    AVX_PARALLEL_FOR_IF(M * H * D >= AVX_PAR_MIN)
    for (int64_t p = 0; p < M; ++p) {
        for (int64_t i = 0; i < D / 2; ++i) {
            const int64_t axis = i / (D / 4);
            const float pos = (float)ldi(rc, axis * rc->stride[0] + p * rc->stride[1]);
            const float angle = pos * inv[(size_t)i];
            const float c = narrow1(x->dtype, sc_cos(angle)), s = narrow1(x->dtype, sc_sin(angle));
            for (int64_t h = 0; h < 2 * H; ++h) {
                const int64_t u = rowoff(x, p, 3 * H * D) + (h * D + i) * laststride(x);
                const int64_t v = u + (D / 2) * laststride(x);
                const float a0 = ldt(x, u), b0 = ldt(x, v);
                /* Transformers narrows cos/sin and each product before adding BF16 tensors. */
                stt(x, u, narrow1(x->dtype, a0 * c) - narrow1(x->dtype, b0 * s));
                stt(x, v, narrow1(x->dtype, b0 * c) + narrow1(x->dtype, a0 * s));
            }
        }
    }
    return RAD_OK;
}

AVX_KERNEL(pixtral_merge) {
    if (!rad_args_have(a, 3)) return RAD_E_INVAL;
    const RadTensor *x = &a->t[0], *rc = &a->t[1], *y = &a->t[2];
    const int64_t M = x->rank == 2 ? x->shape[0] : 0;
    const int64_t N = p_int(a, "n", 0), K = p_int(a, "merge", 0);
    if (M <= 0 || M > p_int(a, "M", 0) || N <= 0 || K <= 0 || K > M || M / K < K || M % (K * K) ||
        x->shape[1] != N || rc->rank != 2 ||
        rc->shape[0] != 4 || rc->shape[1] != M || y->rank != 2 || y->shape[0] != M / (K * K) ||
        y->shape[1] != N * K * K)
        return RAD_E_SHAPE;
    if (rc->dtype != RAD_I32 || x->dtype != y->dtype ||
        (x->dtype != RAD_BF16 && x->dtype != RAD_F32))
        return RAD_E_DTYPE;
    const auto coord = [&](int axis, int64_t p) {
        return ldi(rc, axis * rc->stride[0] + p * rc->stride[1]);
    };
    /* Verify full raster grids before any write, including variable image widths. The grid at
     * each image's first patch defines its boundary; no image is merged with the next one. */
    struct Seg { int64_t p, h, w; };
    std::vector<Seg> segs;
    for (int64_t p = 0; p < M;) {
        const int64_t h = coord(2, p), w = coord(3, p);
        if (h <= 0 || w <= 0 || h % K || w % K || h > (M - p) / w) return RAD_E_INVAL;
        for (int64_t j = 0; j < h * w; ++j)
            if (coord(0, p + j) != j / w || coord(1, p + j) != j % w || coord(2, p + j) != h ||
                coord(3, p + j) != w)
                return RAD_E_INVAL;
        segs.push_back({ p, h, w });
        p += h * w;
    }
    const int64_t xs = laststride(x), ys = laststride(y);
    for (const Seg& sg : segs) {
        const int64_t oh = sg.h / K, ow = sg.w / K;
        AVX_PARALLEL_FOR_IF(oh * ow * N * K * K >= AVX_PAR_MIN)
        for (int64_t rc_i = 0; rc_i < oh * ow; ++rc_i) {
            const int64_t r = rc_i / ow, c = rc_i % ow;
            const int64_t dst = sg.p / (K * K) + rc_i;
            const int64_t yb = rowoff(y, dst, N * K * K);
            for (int64_t n = 0; n < N; ++n)
                for (int64_t dy = 0; dy < K; ++dy)
                    for (int64_t dx = 0; dx < K; ++dx) {
                        const int64_t src = sg.p + (r * K + dy) * sg.w + c * K + dx;
                        const int64_t col = (n * K + dy) * K + dx;
                        stt(y, yb + col * ys, ldt(x, rowoff(x, src, N) + n * xs));
                    }
        }
    }
    return RAD_OK;
}

AVX_KERNEL(ministral_rope) {
    if (!rad_args_have(a, 2)) return RAD_E_INVAL;
    const RadTensor *x = &a->t[0], *pos = &a->t[1];
    const int64_t M = x->rank == 2 ? x->shape[0] : 0;
    const int64_t D = p_int(a, "head_dim", 0), H = p_int(a, "n_head", 0),
                  K = p_int(a, "n_head_kv", 0);
    const float theta = p_f32(a, "theta", 0);
    const RadYarn yarn = rad_yarn_args(a);
    if (M <= 0 || M > p_int(a, "M", 0) || D <= 0 || D > 2048 || D % 2 || H <= 0 || H > 1024 ||
        K <= 0 || K > H || H % K || x->shape[1] != (H + 2 * K) * D || pos->rank != 1 ||
        numel(pos) != M || !(theta > 0) || !std::isfinite(theta) || !rad_yarn_valid(yarn))
        return RAD_E_SHAPE;
    if (pos->dtype != RAD_I32 || (x->dtype != RAD_BF16 && x->dtype != RAD_F32)) return RAD_E_DTYPE;
    for (int64_t p = 0; p < M; ++p)
        if (ldi(pos, offlin(pos, p)) < 0) return RAD_E_INVAL;
    float freq[1024];
    for (int64_t i = 0; i < D / 2; ++i)
        freq[i] = yarn.frequency(1.0f / sc_pow(theta, (float)(2 * i) / (float)D), (int)i);
    AVX_PARALLEL_FOR_IF(M * (H + K) * D >= AVX_PAR_MIN)
    for (int64_t p = 0; p < M; ++p) {
        const float position = (float)(ldi(pos, offlin(pos, p)));
        for (int64_t i = 0; i < D / 2; ++i) {
            const float angle = position * freq[i];
            const float c = narrow1(x->dtype, sc_cos(angle) * yarn.magnitude);
            const float s = narrow1(x->dtype, sc_sin(angle) * yarn.magnitude);
            for (int64_t h = 0; h < H + K; ++h) {
                const int64_t u = rowoff(x, p, (H + 2 * K) * D) + (h * D + i) * laststride(x);
                const int64_t v = u + (D / 2) * laststride(x);
                const float a0 = ldt(x, u), b0 = ldt(x, v);
                stt(x, u, narrow1(x->dtype, a0 * c) - narrow1(x->dtype, b0 * s));
                stt(x, v, narrow1(x->dtype, b0 * c) + narrow1(x->dtype, a0 * s));
            }
        }
    }
    return RAD_OK;
}

/* The eager BF16 attention expression materializes QK, scaled logits and probabilities.
 * Keep it separate from attn_dense's existing fused arithmetic. Only whole, noncausal segments
 * are served. Stack storage is bounded by the model's 32768-token limit. */
AVX_KERNEL(embed_attn) {
    if (!rad_args_have(a, 5)) return RAD_E_INVAL;
    const RadTensor *q = &a->t[0], *k = &a->t[1], *v = &a->t[2], *cu = &a->t[3], *out = &a->t[4];
    const int64_t M = q->rank == 2 ? q->shape[0] : 0;
    const int64_t D = p_int(a, "head_dim", 0), G = p_int(a, "gqa", 1);
    if (M <= 0 || M > p_int(a, "M", 0) || D <= 0 || D > 2048 || G <= 0 || q->shape[1] <= 0 ||
        q->shape[1] % D || k->rank != 2 || v->rank != 2 || out->rank != 2 || cu->rank != 1 ||
        numel(cu) < 2 || k->shape[0] != M || v->shape[0] != M || out->shape[0] != M)
        return RAD_E_SHAPE;
    const int64_t H = q->shape[1] / D, S = numel(cu) - 1;
    if (H % G || k->shape[1] != H / G * D || v->shape[1] != H / G * D || out->shape[1] != H * D)
        return RAD_E_SHAPE;
    if (p_int(a, "causal", 0) != 0) return RAD_E_UNSUPPORTED;
    if ((q->dtype != RAD_BF16 && q->dtype != RAD_F32) || k->dtype != q->dtype ||
        v->dtype != q->dtype || out->dtype != q->dtype || cu->dtype != RAD_I32)
        return RAD_E_DTYPE;
    auto boundary = [&](int64_t s) { return ldi(cu, offlin(cu, s)); };
    if (boundary(0) != 0 || boundary(S) != M) return RAD_E_INVAL;
    for (int64_t s = 0; s < S; ++s)
        if (boundary(s) >= boundary(s + 1) || boundary(s + 1) - boundary(s) > 32768)
            return RAD_E_INVAL;
    const float scale = p_f32(a, "scale", 1.0f / std::sqrt((float)D));
    if (!std::isfinite(scale) || !(scale > 0)) return RAD_E_INVAL;
    const int64_t qs = laststride(q), ks = laststride(k), vs = laststride(v), os = laststride(out);
    AVX_PARALLEL_FOR_IF(M * H * D >= AVX_PAR_MIN)
    for (int64_t sh = 0; sh < S * H; ++sh) {
        const int64_t s = sh / H, h = sh % H, kh = h / G;
        const int64_t begin = boundary(s), end = boundary(s + 1);
        const int64_t len = end - begin;
        float* const ws = scratch_f32((size_t)(len + 2 * D + 2 * len * D + 16));
        float* const scores = ws;
        float* const accum = scores + len;
        float* const qf = accum + D;
        float* const kf = qf + D;
        float* const vf_buf = kf + len * D;
        for (int64_t j = 0; j < len; ++j) {
            const int64_t kb = rowoff(k, begin + j, H / G * D) + kh * D * ks;
            const int64_t vb = rowoff(v, begin + j, H / G * D) + kh * D * vs;
            if (ks == 1) row_to_f32(k->dtype, byte_at(k->data, k->dtype, kb), kf + j * D, D);
            else for (int64_t d = 0; d < D; ++d) kf[j * D + d] = ldt(k, kb + d * ks);
            if (vs == 1) row_to_f32(v->dtype, byte_at(v->data, v->dtype, vb), vf_buf + j * D, D);
            else for (int64_t d = 0; d < D; ++d) vf_buf[j * D + d] = ldt(v, vb + d * vs);
        }
        for (int64_t i = begin; i < end; ++i) {
            const int64_t qb = rowoff(q, i, H * D) + h * D * qs;
            const float* qr = in_row(q, qb, D, qf);
            float maximum = -INFINITY;
            for (int64_t j = 0; j < len; ++j) {
                const float dot = dotf(qr, kf + j * D, D);
                const float score = narrow1(q->dtype, narrow1(q->dtype, dot) * scale);
                scores[j] = score;
                maximum = std::max(maximum, score);
            }
            float sum = 0;
            if (maximum > -INFINITY) {
                for (int64_t j = 0; j < len; ++j) {
                    scores[j] = std::exp(scores[j] - maximum);
                    sum += scores[j];
                }
            }
            std::fill_n(accum, D, 0.0f);
            if (sum > 0.0f) {
                for (int64_t j = 0; j < len; ++j) {
                    const float probability = narrow1(q->dtype, scores[j] / sum);
                    const float* vr = vf_buf + j * D;
                    const vf vp = vf_set1(probability);
                    int64_t d = 0;
                    for (; d + VF_N <= D; d += VF_N)
                        vf_storeu(accum + d, vf_fma(vp, vf_loadu(vr + d), vf_loadu(accum + d)));
                    for (; d < D; ++d) accum[d] += probability * vr[d];
                }
            }
            out_row(out, rowoff(out, i, H * D) + h * D * os, D, accum);
        }
    }
    return RAD_OK;
}

/* Native masked mean: the sum is stored in BF16 before dividing, then stored in BF16 again.
 * Keep this separate from seg_mean's one-rounding sentence-embedding contract. */
AVX_KERNEL(seg_mean_bf16_sum) {
    if (!rad_args_have(a, 3))
        return RAD_E_INVAL;
    const RadTensor *x = &a->t[0], *cu = &a->t[1], *y = &a->t[2];
    if (x->dtype != RAD_BF16 || y->dtype != RAD_BF16 || cu->dtype != RAD_I32)
        return RAD_E_DTYPE;
    if (!x->data || !cu->data || !y->data)
        return RAD_E_INVAL;
    const int64_t M = x->rank == 2 ? x->shape[0] : 0, N = p_int(a, "n", 0);
    const int64_t S = cu->rank == 1 && cu->shape[0] > 1 ? cu->shape[0] - 1 : 0;
    const auto matrix = [](const RadTensor& t, int64_t rows, int64_t cols) {
        constexpr int64_t limit = INT64_MAX / 2;
        if (t.rank != 2 || t.shape[0] != rows || t.shape[1] != cols || t.stride[0] <= 0 ||
            t.stride[1] <= 0 || cols - 1 > limit / t.stride[1])
            return false;
        const int64_t columns = (cols - 1) * t.stride[1];
        return t.stride[0] > columns && rows - 1 <= (limit - columns) / t.stride[0];
    };
    if (M <= 0 || M > INT32_MAX || M > p_int(a, "M", 0) || N <= 0 || S <= 0 || S > M ||
        cu->stride[0] <= 0 || cu->stride[0] > (INT64_MAX / 4) / S || !matrix(*x, M, N) ||
        !matrix(*y, S, N))
        return RAD_E_SHAPE;
    const auto at = [&](int64_t s) { return ldi(cu, s * cu->stride[0]); };
    if (at(0) != 0 || at(S) != M)
        return RAD_E_INVAL;
    for (int64_t s = 0; s < S; ++s)
        if (at(s) < 0 || at(s + 1) <= at(s) || at(s + 1) > M)
            return RAD_E_INVAL;
    AVX_PARALLEL_FOR_IF(M * N >= AVX_PAR_MIN)
    for (int64_t s = 0; s < S; ++s) {
        const int64_t r0 = at(s), r1 = at(s + 1);
        const float denom = (float)(r1 - r0);
        float* const buf = scratch_f32((size_t)(2 * N + 16));
        float* const acc = buf;
        float* const row = buf + N;
        std::fill_n(acc, N, 0.0f);
        for (int64_t r = r0; r < r1; ++r) {
            const float* xr = in_row(x, r * x->stride[0], N, row);
            int64_t c = 0;
            for (; c + VF_N <= N; c += VF_N)
                vf_storeu(acc + c, vf_add(vf_loadu(acc + c), vf_loadu(xr + c)));
            for (; c < N; ++c) acc[c] += xr[c];
        }
        for (int64_t c = 0; c < N; ++c) acc[c] = narrow1(RAD_BF16, acc[c]) / denom;
        out_row(y, s * y->stride[0], N, acc);
    }
    return RAD_OK;
}
