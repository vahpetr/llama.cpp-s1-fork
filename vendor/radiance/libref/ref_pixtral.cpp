/* Nemotron's text/vision rotary, patch merger and materialized BF16 attention.
 * Separate ops preserve existing rotary, attention and merger contracts. */
#include "ref_common.h"
#include "ref_ops.h"

#include "rad_yarn.h"

using namespace ref;

int ref_pixtral_rope(const RadArgs* a, RadStream) {
    if (!have(a, 2)) return RAD_E_INVAL;
    const RadTensor *x = &a->t[0], *rc = &a->t[1];
    // The issue's row views can be smaller than the resolved M capacity band.
    const int64_t M = x->rank == 2 ? x->shape[0] : 0;
    const int64_t D = p_int(a, "head_dim", 0), H = p_int(a, "n_head", 0);
    const float theta = p_f32(a, "theta", 0);
    if (M <= 0 || M > p_int(a, "M", 0) || D <= 0 || D % 4 || H <= 0 || !(theta > 0) ||
        !std::isfinite(theta) || x->rank != 2 || x->shape[0] < M || x->shape[1] != 3 * H * D ||
        rc->rank != 2 || rc->shape[0] != 2 || rc->shape[1] != M)
        return RAD_E_SHAPE;
    if (rc->dtype != RAD_I32 || (x->dtype != RAD_BF16 && x->dtype != RAD_F32)) return RAD_E_DTYPE;
    for (int64_t r = 0; r < 2; ++r)
        for (int64_t p = 0; p < M; ++p)
            if (ld_int(rc->dtype, rc->data, r * rc->stride[0] + p * rc->stride[1]) < 0)
                return RAD_E_INVAL;
    std::vector<float> inv((size_t)(D / 2));
    for (int64_t i = 0; i < D / 2; ++i) {
        const int64_t axis = i / (D / 4), j = i % (D / 4);
        inv[(size_t)i] = 1.0f / ref_pow(theta, (float)(4 * j + 2 * axis) / D);
    }
    REF_PAR_FOR(M * H * D)
    for (int64_t p = 0; p < M; ++p) {
        for (int64_t i = 0; i < D / 2; ++i) {
            const int64_t axis = i / (D / 4);
            const float pos =
                (float)ld_int(rc->dtype, rc->data, axis * rc->stride[0] + p * rc->stride[1]);
            const float angle = pos * inv[(size_t)i];
            const float c = round_dt(x->dtype, ref_cos(angle)),
                        s = round_dt(x->dtype, ref_sin(angle));
            for (int64_t h = 0; h < 2 * H; ++h) {
                const int64_t u = rowoff(x, p, 3 * H * D) + (h * D + i) * laststride(x);
                const int64_t v = u + (D / 2) * laststride(x);
                const float a0 = ldt(x, u), b0 = ldt(x, v);
                /* Transformers narrows cos/sin and each product before adding BF16 tensors. */
                stt(x, u, round_dt(x->dtype, a0 * c) - round_dt(x->dtype, b0 * s));
                stt(x, v, round_dt(x->dtype, b0 * c) + round_dt(x->dtype, a0 * s));
            }
        }
    }
    return RAD_OK;
}

int ref_pixtral_merge(const RadArgs* a, RadStream) {
    if (!have(a, 3)) return RAD_E_INVAL;
    const RadTensor *x = &a->t[0], *rc = &a->t[1], *y = &a->t[2];
    const int64_t M = x->rank == 2 ? x->shape[0] : 0;
    const int64_t N = p_int(a, "n", 0), K = p_int(a, "merge", 0);
    if (M <= 0 || M > p_int(a, "M", 0) || N <= 0 || K <= 0 || K > M || M / K < K || M % (K * K) ||
        x->rank != 2 || x->shape[0] != M || x->shape[1] != N || rc->rank != 2 ||
        rc->shape[0] != 4 || rc->shape[1] != M || y->rank != 2 || y->shape[0] != M / (K * K) ||
        y->shape[1] != N * K * K)
        return RAD_E_SHAPE;
    if (rc->dtype != RAD_I32 || x->dtype != y->dtype ||
        (x->dtype != RAD_BF16 && x->dtype != RAD_F32))
        return RAD_E_DTYPE;
    const auto coord = [&](int axis, int64_t p) {
        return ld_int(rc->dtype, rc->data, axis * rc->stride[0] + p * rc->stride[1]);
    };
    /* Verify full raster grids before any write, including variable image widths. The grid at
     * each image's first patch defines its boundary; no image is merged with the next one. */
    for (int64_t p = 0; p < M;) {
        const int64_t h = coord(2, p), w = coord(3, p);
        if (h <= 0 || w <= 0 || h % K || w % K || h > (M - p) / w) return RAD_E_INVAL;
        for (int64_t j = 0; j < h * w; ++j)
            if (coord(0, p + j) != j / w || coord(1, p + j) != j % w || coord(2, p + j) != h ||
                coord(3, p + j) != w)
                return RAD_E_INVAL;
        p += h * w;
    }
    for (int64_t p = 0; p < M;) {
        const int64_t h = coord(2, p), w = coord(3, p);
        for (int64_t r = 0; r < h / K; ++r)
            for (int64_t c = 0; c < w / K; ++c) {
                const int64_t dst = p / (K * K) + r * (w / K) + c;
                for (int64_t n = 0; n < N; ++n)
                    for (int64_t dy = 0; dy < K; ++dy)
                        for (int64_t dx = 0; dx < K; ++dx) {
                            const int64_t src = p + (r * K + dy) * w + c * K + dx;
                            const int64_t col = (n * K + dy) * K + dx;
                            stt(y, rowoff(y, dst, N * K * K) + col * laststride(y),
                                ldt(x, rowoff(x, src, N) + n * laststride(x)));
                        }
            }
        p += h * w;
    }
    return RAD_OK;
}

int ref_ministral_rope(const RadArgs* a, RadStream) {
    if (!have(a, 2)) return RAD_E_INVAL;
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
        if (ld_int(pos->dtype, pos->data, offlin(pos, p)) < 0) return RAD_E_INVAL;
    float freq[1024];
    for (int64_t i = 0; i < D / 2; ++i)
        freq[i] = yarn.frequency(1.0f / std::pow(theta, (float)(2 * i) / (float)D), (int)i);
    REF_PAR_FOR(M * (H + K) * D)
    for (int64_t p = 0; p < M; ++p) {
        const float position = (float)(ld_int(pos->dtype, pos->data, offlin(pos, p)));
        for (int64_t i = 0; i < D / 2; ++i) {
            const float angle = position * freq[i];
            const float c = round_dt(x->dtype, std::cos(angle) * yarn.magnitude);
            const float s = round_dt(x->dtype, std::sin(angle) * yarn.magnitude);
            for (int64_t h = 0; h < H + K; ++h) {
                const int64_t u = rowoff(x, p, (H + 2 * K) * D) + (h * D + i) * laststride(x);
                const int64_t v = u + (D / 2) * laststride(x);
                const float a0 = ldt(x, u), b0 = ldt(x, v);
                stt(x, u, round_dt(x->dtype, a0 * c) - round_dt(x->dtype, b0 * s));
                stt(x, v, round_dt(x->dtype, b0 * c) + round_dt(x->dtype, a0 * s));
            }
        }
    }
    return RAD_OK;
}

/* The eager BF16 attention expression materializes QK, scaled logits and probabilities.
 * Keep it separate from attn_dense's existing fused arithmetic. Only whole, noncausal segments
 * are served. Stack storage is bounded by the model's 32768-token limit. */
int ref_embed_attn(const RadArgs* a, RadStream) {
    if (!have(a, 5)) return RAD_E_INVAL;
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
    auto boundary = [&](int64_t s) { return ld_int(cu->dtype, cu->data, offlin(cu, s)); };
    if (boundary(0) != 0 || boundary(S) != M) return RAD_E_INVAL;
    for (int64_t s = 0; s < S; ++s)
        if (boundary(s) >= boundary(s + 1) || boundary(s + 1) - boundary(s) > 32768)
            return RAD_E_INVAL;
    const float scale = p_f32(a, "scale", 1.0f / std::sqrt((float)D));
    if (!std::isfinite(scale) || !(scale > 0)) return RAD_E_INVAL;
    REF_PAR_REGION(M * H * D)
    {
        REF_FOR
        for (int64_t sh = 0; sh < S * H; ++sh) {
            const int64_t s = sh / H, h = sh % H, kh = h / G;
            const int64_t begin = boundary(s), end = boundary(s + 1);
            const int64_t len = end - begin;
            float* const ws = ws_get((size_t)(len + D));
            float* const scores = ws;
            float* const accum = ws + len;
            for (int64_t i = begin; i < end; ++i) {
                const int64_t qb = rowoff(q, i, H * D) + h * D * laststride(q);
                float maximum = -INFINITY;
                for (int64_t j = begin; j < end; ++j) {
                    const int64_t kb = rowoff(k, j, H / G * D) + kh * D * laststride(k);
                    float dot = 0;
                    for (int64_t d = 0; d < D; ++d)
                        dot += ldt(q, qb + d * laststride(q)) * ldt(k, kb + d * laststride(k));
                    const float score = round_dt(q->dtype, round_dt(q->dtype, dot) * scale);
                    scores[j - begin] = score;
                    maximum = std::max(maximum, score);
                }
                float sum = 0;
                if (maximum > -INFINITY) {
                    for (int64_t j = begin; j < end; ++j) {
                        scores[j - begin] = std::exp(scores[j - begin] - maximum);
                        sum += scores[j - begin];
                    }
                }
                std::fill_n(accum, D, 0.0f);
                if (sum > 0.0f) {
                    for (int64_t j = begin; j < end; ++j) {
                        const float probability = round_dt(q->dtype, scores[j - begin] / sum);
                        const int64_t vb = rowoff(v, j, H / G * D) + kh * D * laststride(v);
                        for (int64_t d = 0; d < D; ++d)
                            accum[d] += probability * ldt(v, vb + d * laststride(v));
                    }
                }
                const int64_t ob = rowoff(out, i, H * D) + h * D * laststride(out);
                for (int64_t d = 0; d < D; ++d)
                    stt(out, ob + d * laststride(out), accum[d]);
            }
        }
    }
    return RAD_OK;
}

/* Native masked mean: the sum is stored in BF16 before dividing, then stored in BF16 again.
 * Keep this separate from seg_mean's one-rounding sentence-embedding contract. */
int ref_seg_mean_bf16_sum(const RadArgs* a, RadStream) {
    if (!have(a, 3))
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
    const auto at = [&](int64_t s) { return ld_int(cu->dtype, cu->data, s * cu->stride[0]); };
    if (at(0) != 0 || at(S) != M)
        return RAD_E_INVAL;
    for (int64_t s = 0; s < S; ++s)
        if (at(s) < 0 || at(s + 1) <= at(s) || at(s + 1) > M)
            return RAD_E_INVAL;
    REF_PAR_FOR(M * N)
    for (int64_t s = 0; s < S; ++s)
        for (int64_t c = 0; c < N; ++c) {
            float sum = 0;
            for (int64_t r = at(s); r < at(s + 1); ++r)
                sum += ldt(x, r * x->stride[0] + c * x->stride[1]);
            stt(y, s * y->stride[0] + c * y->stride[1],
                round_dt(RAD_BF16, sum) / (float)(at(s + 1) - at(s)));
        }
    return RAD_OK;
}

/* ================================================================== DeepSeek V4.1's tower ops */

/* ds41_vit_rope2d: rotate-half on the Q and K halves of a fused qkv [M, 3*H*D]. Both axes ride
 * ONE ladder, theta^(-2j/(D/2)); pixtral_rope interleaves a second ladder for the column, which is
 * a different function of the same position. Half the rotary width tracks the patch row (the first
 * quadrant of the rotary dims) and half the column. The products are f32 and rounded once to the
 * stored dtype, as the reference's apply_rotary does (it rounds only on `.to(dtype)`). */
int ref_ds41_vit_rope2d(const RadArgs* a, RadStream) {
    if (!have(a, 2)) return RAD_E_INVAL;
    const RadTensor *x = &a->t[0], *rc = &a->t[1];
    const int64_t M = x->rank == 2 ? x->shape[0] : 0;
    const int64_t D = p_int(a, "head_dim", 0), H = p_int(a, "n_head", 0);
    const float theta = p_f32(a, "theta", 0);
    if (M <= 0 || M > p_int(a, "M", 0) || D <= 0 || D % 4 || H <= 0 || !(theta > 0) ||
        !std::isfinite(theta) || x->rank != 2 || x->shape[0] < M || x->shape[1] != 3 * H * D ||
        rc->rank != 2 || rc->shape[0] != 2 || rc->shape[1] != M)
        return RAD_E_SHAPE;
    if (rc->dtype != RAD_I32 || (x->dtype != RAD_BF16 && x->dtype != RAD_F32)) return RAD_E_DTYPE;
    const int64_t rot = D / 2, quad = D / 4;
    for (int64_t r = 0; r < 2; ++r)
        for (int64_t p = 0; p < M; ++p)
            if (ld_int(rc->dtype, rc->data, r * rc->stride[0] + p * rc->stride[1]) < 0)
                return RAD_E_INVAL;
    std::vector<float> inv((size_t)quad);
    for (int64_t j = 0; j < quad; ++j) inv[(size_t)j] = 1.0f / ref_pow(theta, (float)(2 * j) / (float)rot);
    REF_PAR_FOR(M * rot)
    for (int64_t p = 0; p < M; ++p)
        for (int64_t i = 0; i < rot; ++i) {
            const int64_t axis = i / quad, j = i % quad;
            const float pos = (float)ld_int(rc->dtype, rc->data,
                                            axis * rc->stride[0] + p * rc->stride[1]);
            const float ang = pos * inv[(size_t)j];
            const float c = ref_cos(ang), s = ref_sin(ang);
            /* q is heads [0, H), k is heads [H, 2H); v is untouched. */
            for (int64_t h = 0; h < 2 * H; ++h) {
                const int64_t u = rowoff(x, p, 3 * H * D) + (h * D + i) * laststride(x);
                const int64_t v = u + rot * laststride(x);
                const float x0 = ldt(x, u), x1 = ldt(x, v);
                stt(x, u, round_dt(x->dtype, x0 * c - x1 * s));
                stt(x, v, round_dt(x->dtype, x1 * c + x0 * s));
            }
        }
    return RAD_OK;
}

/* ds41_pack3x3: the aligner's zero-padded 3x3 unfold. Complete raster grids (row, col, h, w per
 * patch); a segment's grid is padded to a multiple of `merge` with zeros, and each cell of the
 * padded grid becomes one row of merge*merge patch rows in (dy, dx) order, a cell's width whole.
 * Padded cells are zeros -- the reference pads the value plane with zeros before unfold. */
int ref_ds41_pack3x3(const RadArgs* a, RadStream) {
    if (!have(a, 3)) return RAD_E_INVAL;
    const RadTensor *x = &a->t[0], *rc = &a->t[1], *y = &a->t[2];
    const int64_t M = x->rank == 2 ? x->shape[0] : 0;
    const int64_t N = p_int(a, "n", 0), K = p_int(a, "merge", 0);
    if (M <= 0 || M > p_int(a, "M", 0) || N <= 0 || K < 2 || x->rank != 2 || x->shape[0] != M ||
        x->shape[1] != N || rc->rank != 2 || rc->shape[0] != 4 || rc->shape[1] != M ||
        y->rank != 2 || y->shape[1] != N * K * K)
        return RAD_E_SHAPE;
    if (rc->dtype != RAD_I32 || x->dtype != y->dtype ||
        (x->dtype != RAD_BF16 && x->dtype != RAD_F32))
        return RAD_E_DTYPE;
    const auto coord = [&](int axis, int64_t p) {
        return ld_int(rc->dtype, rc->data, axis * rc->stride[0] + p * rc->stride[1]);
    };
    struct Seg { int64_t p, r0, h, w, oh, ow; };
    std::vector<Seg> segs;
    int64_t r0 = 0;
    for (int64_t p = 0; p < M;) {
        const int64_t h = coord(2, p), w = coord(3, p);
        if (h <= 0 || w <= 0 || h > (M - p) / w) return RAD_E_INVAL;
        const int64_t oh = (h + K - 1) / K, ow = (w + K - 1) / K;
        if (oh > (y->shape[0] - r0) / ow) return RAD_E_SHAPE;
        segs.push_back({ p, r0, h, w, oh, ow });
        r0 += oh * ow;
        p += h * w;
    }
    if (r0 != y->shape[0]) return RAD_E_SHAPE;
    for (const Seg& sg : segs) {
        for (int64_t oy = 0; oy < sg.oh; ++oy)
            for (int64_t ox = 0; ox < sg.ow; ++ox) {
                const int64_t r = sg.r0 + oy * sg.ow + ox;
                /* `conv2d_unfold` column order: (channel, kernel row, kernel column), so the
                 * block's row is pixel-major over the K x K patches. */
                for (int64_t j = 0; j < N; ++j)
                    for (int64_t dy = 0; dy < K; ++dy)
                        for (int64_t dx = 0; dx < K; ++dx) {
                            const int64_t yy = oy * K + dy, xx = ox * K + dx;
                            const int64_t dst =
                                rowoff(y, r, N * K * K) + (j * K * K + dy * K + dx) * laststride(y);
                            if (yy < sg.h && xx < sg.w) {
                                const int64_t src = rowoff(x, sg.p + yy * sg.w + xx, N);
                                stt(y, dst, ldt(x, src + j * laststride(x)));
                            } else {
                                stt(y, dst, 0.0f);
                            }
                        }
            }
    }
    return RAD_OK;
}

/* ds41_span_rows: the three learned vectors an image span's typed rows take (start at row 0,
 * newline at row 2, end at row 3; row 1 is the encoder's own rows and left untouched). A copy of
 * each row weight into its slot: no arithmetic, so every byte reaches the table as one bf16 pair
 * (the table is read by the core's span staging, not by a kernel). */
int ref_ds41_span_rows(const RadArgs* a, RadStream) {
    if (!have(a, 4)) return RAD_E_INVAL;
    const RadTensor *s = &a->t[0], *nl = &a->t[1], *e = &a->t[2], *y = &a->t[3];
    const int64_t n = p_int(a, "n", 0);
    if (n <= 0 || rad_tensor_numel(s) < n || rad_tensor_numel(nl) < n ||
        rad_tensor_numel(e) < n || y->rank != 2 || y->shape[0] != 4 || y->shape[1] != n)
        return RAD_E_SHAPE;
    if (y->dtype != RAD_BF16 || s->dtype != y->dtype || nl->dtype != y->dtype ||
        e->dtype != y->dtype)
        return RAD_E_DTYPE;
    const RadTensor* src[3] = { s, nl, e };
    const int64_t row[3] = { 0, 2, 3 };
    for (int k = 0; k < 3; ++k) {
        const int64_t yb = rowoff(y, row[k], n);
        for (int64_t i = 0; i < n; ++i)
            stt(y, yb + i * laststride(y), ldt(src[k], offlin(src[k], i)));
    }
    return RAD_OK;
}
