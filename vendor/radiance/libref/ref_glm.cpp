#include "ref_common.h"
#include "ref_ops.h"
#include <algorithm>
#include <cmath>
#include <cstring>
using namespace ref;

/* Routing and index head gates are F32 projections in GLM, even with BF16 hidden states. */
int ref_gemm_nt_f32(const RadArgs* a, RadStream) {
    if (!have(a, 3)) return RAD_E_INVAL;
    const auto &x = a->t[0], &w = a->t[1], &y = a->t[2];
    const int64_t n = p_int(a, "N", 0), k = p_int(a, "K", 0);
    if (n < 1 || k < 1 || x.rank != 2 || w.rank != 2 || y.rank != 2 || x.shape[0] < 1 ||
        x.shape[1] != k || w.shape[0] != n || w.shape[1] != k || y.shape[0] != x.shape[0] ||
        y.shape[1] != n)
        return RAD_E_SHAPE;
    const char* wd = p_str(a, "w_dtype", "f32");
    uint32_t wdt = RAD_F32;
    if (std::strcmp(wd, "bf16") == 0) wdt = RAD_BF16;
    else if (std::strcmp(wd, "f32") != 0) return RAD_E_DTYPE;
    if (x.dtype != RAD_BF16 || w.dtype != wdt || y.dtype != RAD_F32) return RAD_E_DTYPE;
    if (!x.data || !w.data || !y.data) return RAD_E_INVAL;
    REF_PAR_FOR(x.shape[0] * n * k)
    for (int64_t r = 0; r < x.shape[0]; ++r)
        for (int64_t col = 0; col < n; ++col) {
            float sum = 0;
            for (int64_t j = 0; j < k; ++j)
                sum += ldt(&x, r * x.stride[0] + j * x.stride[1]) *
                       ldt(&w, col * w.stride[0] + j * w.stride[1]);
            stt(&y, r * y.stride[0] + col * y.stride[1], sum);
        }
    return RAD_OK;
}

/* Single-group noaux_tc routing: correction changes selection, never the mixture weights. */
namespace {
enum class Score { Sigmoid, SigmoidLogit, SqrtSoftplus, Softmax };

/* torch.nn.functional.softplus with its default threshold: x itself above 20. */
float softplus(float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); }

bool parse_score(const char* sc, Score* out) {
    if (!std::strcmp(sc, "sigmoid")) *out = Score::Sigmoid;
    else if (!std::strcmp(sc, "sigmoid_logit")) *out = Score::SigmoidLogit;
    else if (!std::strcmp(sc, "sqrtsoftplus")) *out = Score::SqrtSoftplus;
    else if (!std::strcmp(sc, "softmax")) *out = Score::Softmax;
    else return false;
    return true;
}

bool router_io_ok(const RadTensor& lg, const RadTensor& bias, const RadTensor& ids,
                  const RadTensor& weights, int64_t lg_cols, int64_t ne, int64_t k) {
    return lg.rank == 2 && lg.shape[0] >= 1 && lg.shape[1] == lg_cols && bias.rank == 1 &&
           bias.shape[0] == ne && bias.dtype == RAD_F32 && ids.dtype == RAD_I32 &&
           ids.rank == 2 && weights.rank == 2 && ids.shape[0] == lg.shape[0] &&
           weights.shape[0] == lg.shape[0] && ids.shape[1] == k && weights.shape[1] == k &&
           lg.data && bias.data && ids.data && weights.data;
}

bool pick_topk(const float* scores, const float* select, const bool* keep, int64_t ne, int64_t k,
               int* index, float* chosen, float* sum_out) {
    bool used[512] = {};
    float sum = 0;
    for (int64_t j = 0; j < k; ++j) {
        int best = -1;
        for (int64_t e = 0; e < ne; ++e) {
            if ((keep && !keep[e]) || used[e]) continue;
            const float v = select[e];
            if (v != v) continue;
            if (best < 0 || v > select[best]) best = (int)e;
        }
        if (best < 0) {
            for (int64_t e = 0; e < ne; ++e)
                if ((!keep || keep[e]) && !used[e]) { best = (int)e; break; }
        }
        if (best < 0) return false;
        used[best] = true;
        index[j] = best;
        chosen[j] = scores[best];
        sum += chosen[j];
    }
    *sum_out = sum;
    return true;
}

/* The shared body: scores from the logits, the correction bias picks top_k experts (optionally
 * swapped per-row via vl/mask, or restricted to topk_group best groups), the unbiased scores of
 * the picks are the weights, renormalised (+1e-20) when `norm`, times route_scale. */
int router_topk_scored(const RadArgs* a, Score score, bool has_vl = false, bool grouped = false) {
    if (!have(a, has_vl ? 6 : 4)) return RAD_E_INVAL;
    const auto &lg = a->t[0], &bias = a->t[1];
    const RadTensor* vl = has_vl ? &a->t[2] : nullptr;
    const RadTensor* mask = has_vl ? &a->t[3] : nullptr;
    const auto &ids = a->t[has_vl ? 4 : 2], &weights = a->t[has_vl ? 5 : 3];
    const int64_t ne = p_int(a, "n_expert", 0), k = p_int(a, "top_k", 0);
    const int64_t ng = grouped ? p_int(a, "n_group", 0) : 0;
    const int64_t kg = grouped ? p_int(a, "topk_group", 0) : 0;
    const float scale = p_f32(a, "route_scale", 0);
    const bool norm = p_int(a, "norm", 0) != 0;
    if (ne < 1 || ne > 512 || k < 1 || !std::isfinite(scale) || scale <= 0 ||
        (grouped ? (ng < 1 || ne % ng || ne / ng < 2 || kg < 1 || kg > ng || k > kg * (ne / ng))
                 : (k > ne)) ||
        !router_io_ok(lg, bias, ids, weights, ne, ne, k) ||
        (has_vl && (vl->rank != 1 || vl->shape[0] != ne || vl->dtype != RAD_F32 ||
                    mask->rank != 1 || mask->shape[0] < lg.shape[0] || mask->dtype != RAD_I32 ||
                    !vl->data || !mask->data)))
        return RAD_E_SHAPE;
    const int64_t gsz = grouped ? ne / ng : 0;
    for (int64_t r = 0; r < lg.shape[0]; ++r) {
        const RadTensor* bsel =
            (has_vl && ld_int(mask->dtype, mask->data, r * laststride(mask)) != 0) ? vl : &bias;
        float raw[512], scores[512], select[512], chosen[512];
        int index[512];
        float mx = -INFINITY, den = 0;
        for (int64_t e = 0; e < ne; ++e) {
            const float l = ldt(&lg, rowoff(&lg, r, ne) + e * laststride(&lg));
            raw[e] = scores[e] = l;
            mx = std::max(mx, l);
        }
        for (int64_t e = 0; e < ne; ++e) {
            if (score == Score::Sigmoid || score == Score::SigmoidLogit)
                scores[e] = act_sigmoid(scores[e]);
            else if (score == Score::SqrtSoftplus) scores[e] = std::sqrt(softplus(scores[e]));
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
            const float base = score == Score::SigmoidLogit ? raw[e] : scores[e];
            select[e] = base + ldt(bsel, e * laststride(bsel));
        }
        bool keep[512] = {};
        if (grouped) {
            float gscore[512];
            bool gused[512] = {};
            for (int64_t gi = 0; gi < ng; ++gi) {
                float t0 = -INFINITY, t1 = -INFINITY;
                for (int64_t e = gi * gsz; e < (gi + 1) * gsz; ++e) {
                    if (select[e] > t0) { t1 = t0; t0 = select[e]; }
                    else if (select[e] > t1) t1 = select[e];
                }
                gscore[gi] = t0 + t1;
            }
            for (int64_t j = 0; j < kg; ++j) {
                int best = -1;
                for (int64_t gi = 0; gi < ng; ++gi) {
                    if (gused[gi] || gscore[gi] != gscore[gi]) continue;
                    if (best < 0 || gscore[gi] > gscore[best]) best = (int)gi;
                }
                if (best < 0) {
                    for (int64_t gi = 0; gi < ng; ++gi)
                        if (!gused[gi]) { best = (int)gi; break; }
                }
                if (best < 0) return RAD_E_SHAPE;
                gused[best] = true;
                for (int64_t e = best * gsz; e < (best + 1) * gsz; ++e) keep[e] = true;
            }
        }
        float sum = 0;
        if (!pick_topk(scores, select, grouped ? keep : nullptr, ne, k, index, chosen, &sum))
            return RAD_E_SHAPE;
        for (int64_t j = 0; j < k; ++j) {
            st_int(ids.dtype, ids.data, rowoff(&ids, r, k) + j * laststride(&ids), index[j]);
            stt(&weights, rowoff(&weights, r, k) + j * laststride(&weights),
                chosen[j] * (norm ? scale / (sum + 1e-20f) : scale));
        }
    }
    return RAD_OK;
}

int swiglu_clamped_impl(const RadArgs* a, bool post_clamp, bool oss = false) {
    if (!have(a, 2)) return RAD_E_INVAL;
    const auto &gu = a->t[0], &y = a->t[1];
    const int64_t n = p_int(a, "n", 0);
    const float limit = p_f32(a, "limit", 0);
    const float alpha = oss ? p_f32(a, "alpha", 0) : 1.0f;
    if (n < 1 || !std::isfinite(limit) || limit <= 0 || !std::isfinite(alpha) || alpha <= 0 ||
        gu.rank != 2 || y.rank != 2 || !gu.data || !y.data || y.shape[0] < 1 ||
        gu.shape[0] != y.shape[0] || gu.shape[1] != 2 * n || y.shape[1] != n)
        return RAD_E_SHAPE;
    REF_PAR_FOR(y.shape[0] * n)
    for (int64_t r = 0; r < y.shape[0]; ++r)
        for (int64_t i = 0; i < n; ++i) {
            const int64_t b = rowoff(&gu, r, 2 * n), s = laststride(&gu);
            const float raw = ldt(&gu, b + i * s);
            const float u = std::clamp(ldt(&gu, b + (n + i) * s), -limit, limit);
            float g;
            if (oss) {
                const float cg = std::min(raw, limit);
                g = cg / (1.0f + ref_exp(-alpha * cg));
            } else {
                g = post_clamp ? std::min(act_silu(raw), limit) : act_silu(std::min(raw, limit));
            }
            stt(&y, rowoff(&y, r, n) + i * laststride(&y), g * (oss ? u + 1.0f : u));
        }
    return RAD_OK;
}
}

int ref_router_sigmoid_topk(const RadArgs* a, RadStream) {
    return router_topk_scored(a, p_int(a, "logit_bias", 0) ? Score::SigmoidLogit : Score::Sigmoid);
}

/* router_sigmoid_topk with the score function named: "sigmoid", "sqrtsoftplus" (DeepSeek-V4's
 * sqrt(softplus(logit))) or "softmax" (over all n_expert logits). */
int ref_router_scored_topk(const RadArgs* a, RadStream) {
    Score score;
    if (!parse_score(p_str(a, "score", ""), &score)) return RAD_E_UNSUPPORTED;
    return router_topk_scored(a, score);
}

/* ERNIE-5.5 dual-sigmoid split-feature routing with per-expert F32 scaling factors. */
int ref_router_ernie_topk(const RadArgs* a, RadStream) {
    if (!have(a, 5)) return RAD_E_INVAL;
    const auto &lg = a->t[0], &bias = a->t[1], &sc = a->t[2], &ids = a->t[3], &weights = a->t[4];
    const int64_t ne = p_int(a, "n_expert", 0), k = p_int(a, "top_k", 0);
    const bool norm = p_int(a, "norm", 0) != 0;
    if (ne < 1 || ne > 512 || k < 1 || k > ne ||
        !router_io_ok(lg, bias, ids, weights, 2 * ne, ne, k) || sc.rank != 1 ||
        sc.shape[0] != ne || sc.dtype != RAD_F32 || !sc.data)
        return RAD_E_SHAPE;
    for (int64_t r = 0; r < lg.shape[0]; ++r) {
        float scores[512], select[512], chosen[512];
        int index[512];
        const int64_t lb = rowoff(&lg, r, 2 * ne), ls = laststride(&lg);
        for (int64_t e = 0; e < ne; ++e) {
            scores[e] = act_sigmoid(ldt(&lg, lb + e * ls)) + act_sigmoid(ldt(&lg, lb + (ne + e) * ls));
            select[e] = scores[e] + ldt(&bias, e * laststride(&bias));
        }
        float sum = 0;
        if (!pick_topk(scores, select, nullptr, ne, k, index, chosen, &sum)) return RAD_E_SHAPE;
        for (int64_t j = 0; j < k; ++j) {
            const float base = norm ? chosen[j] / (sum + 1e-20f) : chosen[j];
            const float es = ldt(&sc, (int64_t)index[j] * laststride(&sc));
            st_int(ids.dtype, ids.data, rowoff(&ids, r, k) + j * laststride(&ids), index[j]);
            stt(&weights, rowoff(&weights, r, k) + j * laststride(&weights), base * es);
        }
    }
    return RAD_OK;
}

/* Group-limited noaux_tc routing (DeepSeek-V3's, Ling-3.0's): the experts fall into `n_group`
 * equal groups, a group ranks by the sum of its two highest `p + bias`, and selection runs over
 * the experts of the `topk_group` best groups only. Weights as in router_sigmoid_topk. */
int ref_router_sigmoid_group_topk(const RadArgs* a, RadStream) {
    return router_topk_scored(a, Score::Sigmoid, false, true);
}

/* Ling-3.0's clamp: the SiLU is taken first and its value clipped above, the up branch on both
 * sides (vLLM's SwigluStepAndMul). swiglu_clamped clips the gate before the SiLU instead. */
int ref_swiglu_step(const RadArgs* a, RadStream) { return swiglu_clamped_impl(a, true); }

/* GLM clamps the gate only above, but clamps the up branch on both sides. */
int ref_swiglu_clamped(const RadArgs* a, RadStream) { return swiglu_clamped_impl(a, false); }

/* GPT-OSS clamped SwiGLU: (clamp(up, -limit, limit) + 1) * min(gate, limit) * sigmoid(alpha * min(gate, limit)). */
int ref_swiglu_oss(const RadArgs* a, RadStream) { return swiglu_clamped_impl(a, false, true); }

/* Per-expert bias add over expert-sorted MoE rows: for each expert e in [0, n_expert), every row
 * r in [expert_offset[e], expert_offset[e + 1]) adds bias[e, :] in f32 and rounds once to y. */
int ref_moe_bias_add(const RadArgs* a, RadStream) {
    if (!have(a, 3)) return RAD_E_INVAL;
    const auto &y = a->t[0], &bias = a->t[1], &off = a->t[2];
    const int64_t N = p_int(a, "N", 0), ne = p_int(a, "n_expert", 0);
    if (N < 1 || ne < 1 || !y.data || !bias.data || !off.data || y.rank != 2 || bias.rank != 2 ||
        y.shape[0] < 1 || y.shape[1] != N || bias.shape[0] != ne || bias.shape[1] != N ||
        numel(&off) < ne + 1)
        return RAD_E_SHAPE;
    const int64_t rows = y.shape[0];
    int64_t prev = 0;
    for (int64_t e = 0; e <= ne; ++e) {
        const int64_t v = ld_int(off.dtype, off.data, offlin(&off, e));
        if (v < prev || v > rows) return RAD_E_SHAPE;
        prev = v;
    }
    for (int64_t e = 0; e < ne; ++e) {
        const int64_t r0 = ld_int(off.dtype, off.data, offlin(&off, e));
        const int64_t r1 = ld_int(off.dtype, off.data, offlin(&off, e + 1));
        if (r0 >= r1) continue;
        const int64_t bb = rowoff(&bias, e, N), bs = laststride(&bias);
        REF_PAR_FOR((r1 - r0) * N)
        for (int64_t r = r0; r < r1; ++r) {
            const int64_t yb = rowoff(&y, r, N), ys = laststride(&y);
            for (int64_t j = 0; j < N; ++j)
                stt(&y, yb + j * ys, ldt(&y, yb + j * ys) + ldt(&bias, bb + j * bs));
        }
    }
    return RAD_OK;
}

/* router_scored_topk_vl: router_scored_topk with a per-row bias swap. HF's MoE gate swaps its
 * correction bias for `bias_vl` on image-span tokens (image_mask in model.py's MoEGate.forward);
 * the swap changes selection only, the weights stay the unbiased scores. `mask` is i32 [rows]. */
int ref_router_scored_topk_vl(const RadArgs* a, RadStream) {
    if (!have(a, 6)) return RAD_E_INVAL;
    Score score;
    if (!parse_score(p_str(a, "score", ""), &score)) return RAD_E_UNSUPPORTED;
    return router_topk_scored(a, score, true, false);
}
