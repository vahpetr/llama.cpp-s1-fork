/* ref_block_sparse.cpp -- FlashVSR's block-sparse attention (docs/OPS.md, "Video generation"):
 * the block selection over pooled query and key blocks, and the attention it masks.
 *
 * A block is `block` consecutive rows (128 for FlashVSR: 2 frames x 8 x 8 tokens of one window).
 * attn_block_select reads the blocks already pooled, one f32 row each, and keeps for every query
 * block the key blocks whose probability under its row's softmax is above one threshold a head,
 * the (topk + 1)-th largest over all of the head's candidates. attn_block_sparse attends each
 * query row over the keys of the blocks its row of the mask keeps.
 *
 * The sums run in index order: over the head's dimensions for a logit, over a row's candidates
 * (ascending key block) for a softmax, over the kept keys (ascending) for an output.
 */
#include "ref_common.h"
#include "ref_ops.h"

#include <algorithm>
#include <functional>
#include <vector>

using namespace ref;

namespace {

/* An operand read as [rows, cols] at its row pitch. */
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

int ref_attn_block_select(const RadArgs* a, RadStream) {
    if (!have(a, 4)) return RAD_E_INVAL;
    const RadTensor *q = &a->t[0], *k = &a->t[1], *p = &a->t[2], *mask = &a->t[3];
    const RadTensor* geom = rad_arg_in(a, 4);
    const int64_t heads = p_int(a, "heads", 0), hd = p_int(a, "head_dim", 0);
    int64_t gh = p_int(a, "grid_h", 0), gw = p_int(a, "grid_w", 0);
    const int64_t radius = p_int(a, "radius", -1);
    int64_t topk = p_int(a, "topk", -1);
    if (geom) {
        if (geom->dtype != RAD_I32) return RAD_E_DTYPE;
        if (rad_tensor_numel(geom) < 3) return RAD_E_SHAPE;
        gh = ld_int(geom->dtype, geom->data, offlin(geom, 0));
        gw = ld_int(geom->dtype, geom->data, offlin(geom, 1));
        topk = ld_int(geom->dtype, geom->data, offlin(geom, 2));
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
    const float root = std::sqrt((float)hd);

    REF_PAR_REGION(heads * nq * nk * hd) {
        float* s = ws_get((size_t)nk);
        REF_FOR_STATIC
        for (int64_t hi = 0; hi < heads * nq; ++hi) {
            const int64_t h = hi / nq, i = hi % nq;
            float peak = -INFINITY;
            for (int64_t j = 0; j < nk; ++j) {
                if (!near(i, j)) { s[j] = -INFINITY; continue; }
                float dot = 0.0f;
                for (int64_t d = 0; d < hd; ++d) dot += Q.at(i, h * hd + d) * K.at(j, h * hd + d);
                s[j] = dot / root;
                peak = std::max(peak, s[j]);
            }
            float sum = 0.0f;
            for (int64_t j = 0; j < nk; ++j)
                if (near(i, j)) sum += peak > -INFINITY ? ref_exp(s[j] - peak) : 0.0f;
            const float norm = peak + ref_log(sum);
            for (int64_t j = 0; j < nk; ++j)
                stt(p, P.off(hi, j),
                    near(i, j) ? (peak > -INFINITY ? ref_exp(s[j] - norm) : 0.0f) : -1.0f);
        }
    }

    auto gt_f = [](float x, float y) {
        const bool nx = std::isnan(x), ny = std::isnan(y);
        if (nx != ny) return !nx;
        return x > y;
    };
    REF_PAR_REGION(heads * nq * nk) {
        float* all = ws_get((size_t)(nq * nk));
        REF_FOR_STATIC
        for (int64_t h = 0; h < heads; ++h) {
            int64_t nall = 0;
            for (int64_t i = 0; i < nq; ++i)
                for (int64_t j = 0; j < nk; ++j)
                    if (near(i, j)) all[nall++] = P.at(h * nq + i, j);
            float threshold = -INFINITY;
            if (topk < nall) {
                std::nth_element(all, all + topk, all + nall, gt_f);
                threshold = all[topk];
            }
            for (int64_t i = 0; i < nq; ++i) {
                const int64_t r = h * nq + i;
                int64_t first = -1, kept = 0;
                for (int64_t j = 0; j < nk; ++j) {
                    const bool cand = near(i, j), on = cand && P.at(r, j) > threshold;
                    if (cand && first < 0) first = j;
                    kept += on;
                    m[Mk.off(r, j)] = on;
                }
                if (!kept && first >= 0) m[Mk.off(r, first)] = 1;
            }
        }
    }
    return RAD_OK;
}

int ref_attn_block_sparse(const RadArgs* a, RadStream) {
    if (!have(a, 3) || !rad_arg_in(a, 4)) return RAD_E_INVAL;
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
    auto kept = [&](int64_t h, int64_t r, int64_t key) {
        return !m || m[Mk.off(h * nq + r / block, key / block)] != 0;
    };
    const float root = std::sqrt((float)hd);

    REF_PAR_REGION(M * heads * N * hd) {
        float* buf = ws_get((size_t)(N + hd));
        float* e = buf;
        float* acc = buf + N;
        REF_FOR_STATIC
        for (int64_t rh = 0; rh < M * heads; ++rh) {
            const int64_t r = rh / heads, h = rh % heads;
            float peak = -INFINITY;
            for (int64_t j = 0; j < N; ++j) {
                if (!kept(h, r, j)) { e[j] = 0.0f; continue; }
                float dot = 0.0f;
                for (int64_t d = 0; d < hd; ++d) dot += Q.at(r, h * hd + d) * K.at(j, h * hd + d);
                e[j] = dot / root;
                peak = std::max(peak, e[j]);
            }
            float sum = 0.0f;
            for (int64_t j = 0; j < N; ++j)
                if (kept(h, r, j)) {
                    e[j] = peak > -INFINITY ? ref_exp(e[j] - peak) : 0.0f;
                    sum += e[j];
                }
            for (int64_t d = 0; d < hd; ++d) acc[d] = 0.0f;
            const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
            for (int64_t j = 0; j < N; ++j) {
                if (!kept(h, r, j)) continue;
                const float w = e[j] * inv;
                for (int64_t d = 0; d < hd; ++d) acc[d] += w * V.at(j, h * hd + d);
            }
            for (int64_t d = 0; d < hd; ++d) stt(o, O.off(r, h * hd + d), acc[d]);
        }
    }
    return RAD_OK;
}
