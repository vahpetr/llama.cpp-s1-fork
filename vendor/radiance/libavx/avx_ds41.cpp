/* DeepSeek-V4.1 vision host kernels. The device path is libr4d; these exist so a host
 * backend and avx_check cover the same ops libref does, with libref's rounding. */
#include "avx_vec.h"
#include "avx_common.h"

#include <algorithm>
#include <cmath>
#include <vector>

using namespace avx;

namespace {
float softplus20(float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); }
enum class Score { Sigmoid, SigmoidLogit, SqrtSoftplus, Softmax };
}

AVX_KERNEL(ds41_vit_rope2d) {
    if (!rad_args_have(a, 2)) return RAD_E_INVAL;
    const RadTensor *x = &a->t[0], *rc = &a->t[1];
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
            if (ldi(rc, r * rc->stride[0] + p * rc->stride[1]) < 0) return RAD_E_INVAL;
    const int64_t rot = D / 2, quad = D / 4;
    std::vector<float> inv((size_t)quad);
    for (int64_t j = 0; j < quad; ++j) inv[(size_t)j] = 1.0f / sc_pow(theta, (float)(2 * j) / (float)rot);
    AVX_PARALLEL_FOR_IF(M * H * D >= AVX_PAR_MIN)
    for (int64_t p = 0; p < M; ++p)
        for (int64_t i = 0; i < rot; ++i) {
            const int64_t axis = i / quad, j = i % quad;
            const float pos = (float)ldi(rc, axis * rc->stride[0] + p * rc->stride[1]);
            const float ang = pos * inv[(size_t)j];
            const float c = sc_cos(ang), s = sc_sin(ang);
            for (int64_t h = 0; h < 2 * H; ++h) {
                const int64_t u = rowoff(x, p, 3 * H * D) + (h * D + i) * laststride(x);
                const int64_t v = u + rot * laststride(x);
                const float x0 = ldt(x, u), x1 = ldt(x, v);
                stt(x, u, narrow1(x->dtype, x0 * c - x1 * s));
                stt(x, v, narrow1(x->dtype, x1 * c + x0 * s));
            }
        }
    return RAD_OK;
}

AVX_KERNEL(ds41_pack3x3) {
    if (!rad_args_have(a, 3)) return RAD_E_INVAL;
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
    struct Seg { int64_t p, r0, h, w, oh, ow; };
    std::vector<Seg> segs;
    int64_t r0 = 0;
    for (int64_t p = 0; p < M;) {
        const int64_t h = ldi(rc, 2 * rc->stride[0] + p * rc->stride[1]);
        const int64_t w = ldi(rc, 3 * rc->stride[0] + p * rc->stride[1]);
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
                for (int64_t j = 0; j < N; ++j)
                    for (int64_t dy = 0; dy < K; ++dy)
                        for (int64_t dx = 0; dx < K; ++dx) {
                            const int64_t yy = oy * K + dy, xx = ox * K + dx;
                            const int64_t dst =
                                rowoff(y, r, N * K * K) + (j * K * K + dy * K + dx) * laststride(y);
                            if (yy < sg.h && xx < sg.w)
                                stt(y, dst, ldt(x, rowoff(x, sg.p + yy * sg.w + xx, N) + j * laststride(x)));
                            else
                                stt(y, dst, 0.0f);
                        }
            }
    }
    return RAD_OK;
}

AVX_KERNEL(ds41_span_rows) {
    if (!rad_args_have(a, 4)) return RAD_E_INVAL;
    const RadTensor *s = &a->t[0], *nl = &a->t[1], *e = &a->t[2], *y = &a->t[3];
    const int64_t n = p_int(a, "n", 0);
    if (n <= 0 || rad_tensor_numel(s) < n || rad_tensor_numel(nl) < n || rad_tensor_numel(e) < n ||
        y->rank != 2 || y->shape[0] != 4 || y->shape[1] != n)
        return RAD_E_SHAPE;
    if (y->dtype != RAD_BF16 || s->dtype != y->dtype || nl->dtype != y->dtype ||
        e->dtype != y->dtype)
        return RAD_E_DTYPE;
    const RadTensor* src[3] = { s, nl, e };
    const int64_t row[3] = { 0, 2, 3 };
    for (int k = 0; k < 3; ++k)
        for (int64_t i = 0; i < n; ++i)
            stt(y, rowoff(y, row[k], n) + i * laststride(y), ldt(src[k], offlin(src[k], i)));
    return RAD_OK;
}

AVX_KERNEL(router_scored_topk_vl) {
    if (!rad_args_have(a, 6)) return RAD_E_INVAL;
    const char* name = p_str(a, "score", "");
    Score score;
    if (!std::strcmp(name, "sigmoid")) score = Score::Sigmoid;
    else if (!std::strcmp(name, "sigmoid_logit")) score = Score::SigmoidLogit;
    else if (!std::strcmp(name, "sqrtsoftplus")) score = Score::SqrtSoftplus;
    else if (!std::strcmp(name, "softmax")) score = Score::Softmax;
    else return RAD_E_UNSUPPORTED;
    const auto &lg = a->t[0], &bias = a->t[1], &vl = a->t[2], &mask = a->t[3], &ids = a->t[4],
               &w = a->t[5];
    const int64_t ne = p_int(a, "n_expert", 0), k = p_int(a, "top_k", 0);
    const float factor = p_f32(a, "route_scale", 0);
    const bool norm = p_int(a, "norm", 0) != 0;
    if (ne < 1 || ne > 512 || k < 1 || k > ne || !std::isfinite(factor) || factor <= 0 ||
        lg.rank != 2 || lg.shape[0] < 1 || lg.shape[1] != ne || bias.rank != 1 ||
        bias.shape[0] != ne || bias.dtype != RAD_F32 || vl.rank != 1 || vl.shape[0] != ne ||
        vl.dtype != RAD_F32 || mask.rank != 1 || mask.shape[0] < lg.shape[0] ||
        mask.dtype != RAD_I32 || ids.dtype != RAD_I32 || ids.rank != 2 || w.rank != 2 ||
        ids.shape[0] != lg.shape[0] || w.shape[0] != lg.shape[0] || ids.shape[1] != k ||
        w.shape[1] != k)
        return RAD_E_SHAPE;
    AVX_PARALLEL_FOR_IF(lg.shape[0] * ne >= AVX_PAR_MIN)
    for (int64_t r = 0; r < lg.shape[0]; ++r) {
        const RadTensor* bsel = ldi(&mask, r * laststride(&mask)) != 0 ? &vl : &bias;
        float raw[512], scores[512], ranked[512], chosen[512];
        int index[512];
        bool used[512] = {};
        float mx = -INFINITY, den = 0;
        for (int64_t e = 0; e < ne; ++e) {
            raw[e] = scores[e] = ldt(&lg, rowoff(&lg, r, ne) + e * laststride(&lg));
            mx = std::max(mx, scores[e]);
        }
        for (int64_t e = 0; e < ne; ++e) {
            if (score == Score::Sigmoid || score == Score::SigmoidLogit)
                scores[e] = 1.0f / (1.0f + sc_exp(-scores[e]));
            else if (score == Score::SqrtSoftplus) scores[e] = std::sqrt(softplus20(scores[e]));
            else if (mx == -INFINITY) scores[e] = 0.0f;
            else if (mx == INFINITY) {
                scores[e] = raw[e] == INFINITY ? 1.0f : 0.0f;
                den += scores[e];
            } else {
                scores[e] = std::exp(scores[e] - mx);
                den += scores[e];
            }
        }
        for (int64_t e = 0; e < ne; ++e) {
            if (score == Score::Softmax) scores[e] = den > 0.0f ? scores[e] / den : 0.0f;
            ranked[e] = (score == Score::SigmoidLogit ? raw[e] : scores[e]) +
                        ldt(bsel, e * laststride(bsel));
        }
        float total = 0;
        for (int64_t j = 0; j < k; ++j) {
            int winner = -1;
            for (int64_t e = 0; e < ne; ++e) {
                if (used[e] || ranked[e] != ranked[e]) continue;
                if (winner < 0 || ranked[e] > ranked[winner]) winner = (int)e;
            }
            if (winner < 0) {
                for (int64_t e = 0; e < ne; ++e)
                    if (!used[e]) { winner = (int)e; break; }
            }
            used[winner] = true;
            index[j] = winner;
            chosen[j] = scores[winner];
            total += chosen[j];
        }
        const float mult = norm ? factor / (total + 1e-20f) : factor;
        for (int64_t j = 0; j < k; ++j) {
            st_int_dt(ids.dtype, ids.data, rowoff(&ids, r, k) + j * laststride(&ids), index[j]);
            stt(&w, rowoff(&w, r, k) + j * laststride(&w), chosen[j] * mult);
        }
    }
    return RAD_OK;
}
