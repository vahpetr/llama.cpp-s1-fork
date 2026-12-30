/* ref_gdp.cpp -- the gated DeltaProduct: NemoChonk's linear-attention recurrence, `n` Householder
 * steps a token (the release has n = 3), in its recurrent form (gdp_update: decode, verify and a
 * sequential prefill) and its chunked form (gdp_chunk: prefill).
 *
 * ============================== The algorithm ==============================
 *
 * Per token t, per head, with the state S shaped [head_v, head_k] (Mistral's vLLM fork,
 * ML5/gdp.py:122-147; NemoChonk spec gdp.md §4 and the sequential reference in §6):
 *
 *     g    = -exp(A_log) . softplus(a + dt_bias)          (softplus: identity above 20)
 *     S   *= e^g                                          ONCE, before the first step
 *     for j = 0 .. n-1, in order:
 *         k^   = k_j . rsqrt(|k_j|^2 + l2_eps)            beta_j = sigmoid(b_j)
 *         S   += beta_j . (v_j - S k^) k^T                 step j reads step j-1's S
 *     o    = S . (q . rsqrt(|q|^2 + l2_eps) . scale)      ONCE, after the last step
 *
 * Only the first Householder step carries the decay; the others have log-decay 0 (gdp.md §4:
 * ML5/gdp.py:132-140). The query is read once a token, after all n steps. There is no output
 * gate or norm here: NemoChonk's o_norm (gate before the norm, groups of head_v) is three
 * conventional ops behind this one (arch/mistrallarge5/rad_block_gdp.h).
 *
 * The chunked form expands each token into n consecutive steps of a plain gated delta rule --
 * step s = n t + j has key k^_{t,j}, value v_{t,j}, beta_{t,j}, log-decay g_t on j = 0 and 0
 * otherwise, and a query only on j = n-1 -- and runs the WY form of FLA's chunk_gated_delta_rule
 * over `chunk` steps (gdp.md §7). Chunks are counted in steps from the sequence's first step, so a
 * chunk edge can fall inside a token; that is exact. Within a chunk entering with state H0:
 *
 *     G_i  = sum of g over the chunk's steps up to and including i
 *     u_i  = beta_i (v_i - e^{G_i} H0 k^_i) - sum_{j<i} beta_i (k^_i . k^_j) e^{G_i - G_j} u_j
 *     o_i  = e^{G_i} H0 q_i + sum_{j<=i} (q_i . k^_j) e^{G_i - G_j} u_j
 *     H    = e^{G_last} H0 + sum_i e^{G_last - G_i} u_i k^_i^T
 *
 * The second line is (I + A) U = beta (V - e^G K H0^T) solved by forward substitution, which is
 * FLA's T = (I + A)^-1 applied to the right-hand side without forming T. Everything here is fp32
 * (G accumulates in double, so a strongly decaying head's span of thousands of nats loses nothing
 * to cancellation), where FLA rounds k^, T and the chunk states to the input dtype (gdp.md §7);
 * the reference loop is fp32 throughout and this follows it.
 *
 * Invariant, as in ref_gdn.cpp: every decay factor formed is e^{x} with x <= 0. A strongly decaying
 * head (layer 0's head 5 has A_log 7.84 and dt_bias 3.5: g = -8900 a token) underflows to 0, which
 * is the sequential loop's answer too.
 *
 * ============================== The layouts ==============================
 *
 *     q   [T, heads, head_k]              o   [T, heads, head_v]
 *     k   [T, heads, n, head_k]           v   [T, heads, n, head_v]
 *     a   [T, heads]                      b   [T, heads, n]
 *     A_log, dt_bias  [heads]             state [n_slots, heads, head_v, head_k] f32
 *     state_idx [N, width] i32            cu  [N+1] i32 (absolute row offsets)
 *
 * Head-major within a row (gdp.md §2: row r of wk is head r / (n head_k), step (r / head_k) % n),
 * so every token operand may be a rank-2 view [T, width] of a wider row -- the convolution's
 * [q|k|v] output, or a fused [decay|beta] projection -- with its own row stride. Inside a row the
 * elements must be dense at the last stride.
 *
 * The state contract is kda_update's and ssd_update's per-candidate form: `prefill` reads and
 * writes column 0 of state_idx, committing only the sequence's final state; gdp_update's `verify`
 * reads column num_accepted - 1 and writes every candidate token's state to its own column. A
 * negative read slot gives zero output and writes nothing; `has_init` 0 starts from zero.
 */
#include "ref_common.h"
#include "ref_ops.h"
#include "rad_gdp_anchor.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

using namespace ref;

namespace {

enum { GDP_MAX_DIM = 128, GDP_MAX_N = 4 };

/* A token operand read as [T, width]: row stride off dim 0, elements dense at the last stride. */
struct Rows {
    const RadTensor* t = nullptr;
    int64_t rs = 0, es = 1;
    int64_t at(int64_t row, int64_t col) const { return row * rs + col * es; }
};

bool rows_of_width(const RadTensor& t, int64_t T, int64_t width, Rows* out) {
    if (!t.data || t.rank < 1 || t.shape[0] != T) return false;
    int64_t inner = 1;
    for (uint32_t i = 1; i < t.rank; ++i) inner *= t.shape[i];
    if (t.rank == 1) inner = 1;
    if (inner != width) return false;
    const int64_t es = laststride(&t);
    int64_t span = es;
    for (int i = (int)t.rank - 1; i >= 1; --i) {
        if (t.shape[i] != 1 && t.stride[i] != span) return false;
        span *= t.shape[i];
    }
    *out = Rows{ &t, t.rank >= 2 ? t.stride[0] : width * es, es };
    return true;
}

/* What both ops read, checked once. */
struct Gdp {
    int64_t H = 0, K = 0, V = 0, n = 0, T = 0, N = 0, width = 0, slots = 0;
    float scale = 1, eps = 1e-6f, norm_eps = 1e-5f, lower = -INFINITY;
    Rows q, k, v, a, b, o, z_gate, o_q, o_scale;
    const RadTensor *alog = nullptr, *dtb = nullptr, *state = nullptr, *idx = nullptr,
                    *cu = nullptr, *accepted = nullptr, *init = nullptr, *o_norm_w = nullptr;
    const RadTensor *cw = nullptr, *cstate = nullptr, *cidx = nullptr;
    int64_t cw_row = 0, cw_col = 1, cs_slot = 0, cs_ch = 0, cs_t = 1, cslots = 0, cslen = 0;
    const RadTensor *in_x = nullptr, *ab_w = nullptr;
    int64_t K_in = 0, in_x_rs = 0, in_x_cs = 1, ab_w_rs = 0, ab_w_cs = 1;

    int64_t begin(int64_t s) const { return ld_int(cu->dtype, cu->data, s * cu->stride[0]); }
    int64_t end(int64_t s) const { return ld_int(cu->dtype, cu->data, (s + 1) * cu->stride[0]); }
    int64_t slot(int64_t s, int64_t col) const {
        return ld_int(idx->dtype, idx->data, s * idx->stride[0] + col * idx->stride[1]);
    }
    int64_t cslot(int64_t s) const {
        return cidx ? ld_int(cidx->dtype, cidx->data, offlin(cidx, s)) : s;
    }
    int64_t na(int64_t s) const {
        return accepted ? ld_int(accepted->dtype, accepted->data, offlin(accepted, s)) : 1;
    }
    bool warm(int64_t s) const {
        return !init || ld_int(init->dtype, init->data, offlin(init, s)) != 0;
    }
    int64_t soff(int64_t slot, int64_t h, int64_t e, int64_t d) const {
        return slot * state->stride[0] + h * state->stride[1] + e * state->stride[2] +
               d * state->stride[3];
    }
    /* Optional fused [a | b] linear projection: row h for a, rows H + h * n + j for b. */
    float dot_ab(int64_t t, int64_t row) const {
        float acc = 0.0f;
        const int64_t xb = t * in_x_rs, wb = row * ab_w_rs;
        for (int64_t d = 0; d < K_in; ++d)
            acc += ldt(in_x, xb + d * in_x_cs) * ldt(ab_w, wb + d * ab_w_cs);
        return round_dt(in_x->dtype, acc);
    }
    /* The token's log decay (fp32, as ML5/gdp.py:672-681 computes it) and its betas. */
    float decay(int64_t t, int64_t h) const {
        const float av = in_x ? dot_ab(t, h) : ldt(a.t, a.at(t, h));
        const float x = av + ldt(dtb, h * laststride(dtb));
        return std::max(-ref_exp(ldt(alog, h * laststride(alog))) * act_softplus(x, 20.0f), lower);
    }
    float beta(int64_t t, int64_t h, int64_t j) const {
        const float bv = in_x ? dot_ab(t, H + h * n + j) : ldt(b.t, b.at(t, h * n + j));
        return act_sigmoid(bv);
    }
    /* q^ . scale and k^_j, normalised in fp32 with eps inside the root (gdp.md §4). */
    void load_q(int64_t t, int64_t h, float* dst) const {
        float ss = 0;
        for (int64_t d = 0; d < K; ++d) {
            dst[d] = ldt(q.t, q.at(t, h * K + d));
            ss += dst[d] * dst[d];
        }
        const float r = scale / std::sqrt(ss + eps);
        for (int64_t d = 0; d < K; ++d) dst[d] *= r;
    }
    void load_k(int64_t t, int64_t h, int64_t j, float* dst) const {
        float ss = 0;
        for (int64_t d = 0; d < K; ++d) {
            dst[d] = ldt(k.t, k.at(t, (h * n + j) * K + d));
            ss += dst[d] * dst[d];
        }
        const float r = 1.0f / std::sqrt(ss + eps);
        for (int64_t d = 0; d < K; ++d) dst[d] *= r;
    }
    void load_v(int64_t t, int64_t h, int64_t j, float* dst) const {
        for (int64_t e = 0; e < V; ++e) dst[e] = ldt(v.t, v.at(t, (h * n + j) * V + e));
    }
    void norm_vec(const float* src, int64_t len, float mult, float* dst) const {
        float ss = 0;
        for (int64_t d = 0; d < len; ++d) ss += src[d] * src[d];
        const float r = mult / std::sqrt(ss + eps);
        for (int64_t d = 0; d < len; ++d) dst[d] = src[d] * r;
    }
    /* Fused 4-tap causal depthwise conv + SiLU (ref_ple.cpp ple_conv at width 4, dilation 1). */
    void conv_range(int64_t s, int64_t b0, int64_t e0, const Rows& src, int64_t col0, int64_t ch0,
                    int64_t nch, float* dst) const {
        const int64_t sl = cslot(s), slen = e0 - b0;
        const bool wrm = warm(s);
        const int64_t off = accepted ? na(s) - 1 : 0;
        for (int64_t c = 0; c < nch; ++c) {
            const int64_t ch = ch0 + c;
            const int64_t base = sl * cs_slot + ch * cs_ch;
            float h0 = wrm ? ldt(cstate, base + (off + 0) * cs_t) : 0.0f;
            float h1 = wrm ? ldt(cstate, base + (off + 1) * cs_t) : 0.0f;
            float h2 = wrm ? ldt(cstate, base + (off + 2) * cs_t) : 0.0f;
            const float k1 = h1, k2 = h2;
            const float w0 = ldt(cw, ch * cw_row + 0 * cw_col);
            const float w1 = ldt(cw, ch * cw_row + 1 * cw_col);
            const float w2 = ldt(cw, ch * cw_row + 2 * cw_col);
            const float w3 = ldt(cw, ch * cw_row + 3 * cw_col);
            for (int64_t ti = 0; ti < slen; ++ti) {
                const float x3 = ldt(src.t, src.at(b0 + ti, col0 + c));
                const float acc = h0 * w0 + h1 * w1 + h2 * w2 + x3 * w3;
                dst[ti * nch + c] = round_dt(src.t->dtype, act_silu(acc));
                h0 = h1; h1 = h2; h2 = x3;
            }
            if (accepted) {
                stt(cstate, base + 0 * cs_t, k1);
                stt(cstate, base + 1 * cs_t, k2);
                for (int64_t ti = 0; ti < slen && 2 + ti < cslen; ++ti)
                    stt(cstate, base + (2 + ti) * cs_t, ldt(src.t, src.at(b0 + ti, col0 + c)));
            } else {
                stt(cstate, base + 0 * cs_t, h0);
                stt(cstate, base + 1 * cs_t, h1);
                stt(cstate, base + 2 * cs_t, h2);
            }
        }
    }
    void conv_head(int64_t s, int64_t h, int64_t b0, int64_t e0, float* qc, float* kc,
                   float* vc) const {
        const int64_t qd = H * K, kd = H * n * K;
        conv_range(s, b0, e0, q, h * K, h * K, K, qc);
        conv_range(s, b0, e0, k, h * n * K, qd + h * n * K, n * K, kc);
        conv_range(s, b0, e0, v, h * n * V, qd + kd + h * n * V, n * V, vc);
    }
};

/* Operands: q k v a b A_log dt_bias state state_idx cu [num_accepted] [has_init] o. The chunked
 * op has no num_accepted, so its has_init and o sit one earlier: `acc_at` < 0 says so. */
int gdp_parse(const RadArgs* a, int acc_at, bool verify, Gdp* g) {
    const int n_opd = acc_at < 0 ? 12 : 13;
    if (!a || a->n_t < n_opd) return RAD_E_INVAL;
    const RadTensor* in_x = (acc_at >= 0 && a->n_t > 16) ? rad_arg_in(a, 16) : nullptr;
    const RadTensor* ab_w = (acc_at >= 0 && a->n_t > 17) ? rad_arg_in(a, 17) : nullptr;
    if (in_x || ab_w) {
        if (!in_x || !ab_w) return RAD_E_INVAL;
    }
    for (int i = 0; i < 10; ++i) {
        if (in_x && (i == 3 || i == 4)) continue;
        if (!rad_arg_in(a, i)) return RAD_E_INVAL;
    }
    const int init_at = acc_at < 0 ? 10 : 11, out_at = n_opd - 1;
    if (!a->t[out_at].data) return RAD_E_INVAL;
    g->H = p_int(a, "heads", 0);
    g->K = p_int(a, "head_k", 0);
    g->V = p_int(a, "head_v", 0);
    g->n = p_int(a, "householder", 0);
    g->scale = p_f32(a, "scale", 1.0f);
    g->eps = p_f32(a, "l2_eps", 1e-6f);
    g->norm_eps = p_f32(a, "norm_eps", 1e-5f);
    g->lower = p_f32(a, "lower_bound", -INFINITY);
    if (g->H < 1 || g->K < 1 || g->K > GDP_MAX_DIM || g->V < 1 || g->V > GDP_MAX_DIM ||
        g->n < 1 || g->n > GDP_MAX_N || !std::isfinite(g->scale) || !std::isfinite(g->eps) ||
        g->eps <= 0 || std::isnan(g->lower) || g->lower > 0.0f)
        return RAD_E_SHAPE;
    const RadTensor& cu = a->t[9];
    if (cu.rank != 1 || cu.dtype != RAD_I32 || cu.shape[0] < 2) return RAD_E_SHAPE;
    g->T = a->t[0].rank >= 1 ? a->t[0].shape[0] : 0;
    g->N = cu.shape[0] - 1;
    if (g->T < 1) return RAD_E_SHAPE;
    const int64_t H = g->H, K = g->K, V = g->V, n = g->n, T = g->T;
    if (!rows_of_width(a->t[0], T, H * K, &g->q) || !rows_of_width(a->t[1], T, H * n * K, &g->k) ||
        !rows_of_width(a->t[2], T, H * n * V, &g->v) ||
        (!in_x && (!rows_of_width(a->t[3], T, H, &g->a) || !rows_of_width(a->t[4], T, H * n, &g->b))) ||
        !rows_of_width(a->t[out_at], T, H * V, &g->o))
        return RAD_E_SHAPE;
    if (in_x) {
        if (in_x->rank != 2 || in_x->shape[0] != T || in_x->shape[1] < 1) return RAD_E_SHAPE;
        const int64_t K_in = in_x->shape[1];
        if (ab_w->rank != 2 || ab_w->shape[0] != H + H * n || ab_w->shape[1] != K_in)
            return RAD_E_SHAPE;
        g->in_x = in_x;
        g->ab_w = ab_w;
        g->K_in = K_in;
        g->in_x_rs = in_x->stride[0];
        g->in_x_cs = in_x->stride[1];
        g->ab_w_rs = ab_w->stride[0];
        g->ab_w_cs = ab_w->stride[1];
    }
    g->alog = &a->t[5];
    g->dtb = &a->t[6];
    g->state = &a->t[7];
    g->idx = &a->t[8];
    g->cu = &cu;
    g->accepted = acc_at < 0 ? nullptr : rad_arg_in(a, acc_at);
    g->init = rad_arg_in(a, init_at);
    const RadTensor &st = *g->state, &idx = *g->idx;
    if (numel(g->alog) != H || numel(g->dtb) != H) return RAD_E_SHAPE;
    /* The release's state is f32 (ML5/gdp.py:890-902); a narrower cache is not offered. */
    if (st.rank != 4 || st.shape[1] != H || st.shape[2] != V || st.shape[3] != K)
        return RAD_E_SHAPE;
    if (st.dtype != RAD_F32) return RAD_E_UNSUPPORTED;
    if (idx.dtype != RAD_I32 || idx.rank != 2 || idx.shape[0] < g->N || idx.shape[1] < 1 ||
        (g->accepted && (g->accepted->dtype != RAD_I32 || numel(g->accepted) < g->N)) ||
        (g->init && (g->init->dtype != RAD_I32 || numel(g->init) < g->N)))
        return RAD_E_SHAPE;
    g->width = idx.shape[1];
    g->slots = st.shape[0];
    const RadTensor* cw = (acc_at >= 0 && a->n_t > 13) ? rad_arg_in(a, 13) : nullptr;
    const RadTensor* cs = (acc_at >= 0 && a->n_t > 14) ? rad_arg_in(a, 14) : nullptr;
    const RadTensor* cidx = (acc_at >= 0 && a->n_t > 15) ? rad_arg_in(a, 15) : nullptr;
    if (cw || cs || cidx) {
        if (!cw || !cs) return RAD_E_INVAL;
        const int64_t conv_dim = H * K + H * n * K + H * n * V;
        if (cw->rank != 2 || cw->shape[0] < conv_dim || cw->shape[1] != 4) return RAD_E_SHAPE;
        if (cs->rank != 3 || cs->shape[1] < conv_dim || cs->shape[2] < 3) return RAD_E_SHAPE;
        if (cidx && (cidx->dtype != RAD_I32 || numel(cidx) < g->N)) return RAD_E_SHAPE;
        g->cw = cw;
        g->cstate = cs;
        g->cidx = cidx;
        g->cw_row = cw->stride[0];
        g->cw_col = cw->stride[1];
        g->cs_slot = cs->stride[0];
        g->cs_ch = cs->stride[1];
        g->cs_t = cs->stride[2];
        g->cslots = cs->shape[0];
        g->cslen = cs->shape[2];
    }
    const RadTensor* zg = (acc_at >= 0 && a->n_t > 18) ? rad_arg_in(a, 18) : nullptr;
    const RadTensor* gw = (acc_at >= 0 && a->n_t > 19) ? rad_arg_in(a, 19) : nullptr;
    const RadTensor* oq = (acc_at >= 0 && a->n_t > 20) ? rad_arg_in(a, 20) : nullptr;
    const RadTensor* os = (acc_at >= 0 && a->n_t > 21) ? rad_arg_in(a, 21) : nullptr;
    if (zg || gw) {
        if (!zg || !gw) return RAD_E_INVAL;
        if (!std::isfinite(g->norm_eps) || g->norm_eps <= 0) return RAD_E_SHAPE;
        if (!rows_of_width(*zg, T, H * V, &g->z_gate) || numel(gw) != H * V) return RAD_E_SHAPE;
        g->o_norm_w = gw;
    }
    if (oq || os) {
        if (!oq || !os || !g->o_norm_w) return RAD_E_INVAL;
        if (oq->dtype != RAD_I8) return RAD_E_DTYPE;
        if ((H * V) % 128 != 0) return RAD_E_SHAPE;
        if (!rows_of_width(*oq, T, H * V, &g->o_q) ||
            !rows_of_width(*os, T, (H * V) / 128, &g->o_scale))
            return RAD_E_SHAPE;
    }
    /* Every address before any write, so a malformed batch leaves no half-committed state. */
    for (int64_t s = 0; s < g->N; ++s) {
        const int64_t b0 = g->begin(s), e0 = g->end(s), na = g->na(s);
        if (b0 < 0 || e0 < b0 || e0 > T || na < 1 || na > g->width ||
            (verify && e0 - b0 > g->width))
            return RAD_E_SHAPE;
        for (int64_t j = 0; j < g->width; ++j)
            if (g->slot(s, j) >= g->slots) return RAD_E_SHAPE;
        if (g->cw) {
            if (g->cslot(s) >= g->cslots) return RAD_E_SHAPE;
            const int64_t off = g->accepted ? na - 1 : 0;
            if (off < 0 || off + 3 > g->cslen) return RAD_E_SHAPE;
            if (g->accepted && e0 > b0 && 2 + (e0 - b0) > g->cslen) return RAD_E_SHAPE;
        }
    }
    return RAD_OK;
}

void zero_rows(const Gdp& g, int64_t h, int64_t b0, int64_t e0) {
    for (int64_t t = b0; t < e0; ++t)
        for (int64_t e = 0; e < g.V; ++e) stt(g.o.t, g.o.at(t, h * g.V + e), 0.0f);
}

/* Store one head's output row, optionally fusing Mamba-2 gated RMSNorm (ref_gdp_gate_norm_had_quant_i8g). */
void store_o(const Gdp& g, int64_t t, int64_t h, const float* raw) {
    const int64_t V = g.V;
    if (!g.o_norm_w) {
        for (int64_t e = 0; e < V; ++e) stt(g.o.t, g.o.at(t, h * V + e), raw[e]);
        return;
    }
    float u[GDP_MAX_DIM];
    float ss2 = 0.0f;
    for (int64_t e = 0; e < V; ++e) {
        const float ov = round_dt(g.o.t->dtype, raw[e]);
        const float zv = ldt(g.z_gate.t, g.z_gate.at(t, h * V + e));
        const float uv = (zv * act_sigmoid(zv)) * ov;
        u[e] = uv;
        ss2 += uv * uv;
    }
    const float rs = 1.0f / std::sqrt(ss2 / (float)V + g.norm_eps);
    for (int64_t e = 0; e < V; ++e)
        stt(g.o.t, g.o.at(t, h * V + e), u[e] * rs * ldt(g.o_norm_w, offlin(g.o_norm_w, h * V + e)));
}

void quant_o_had_i8g(const Gdp& g) {
    const int64_t zd = g.H * g.V, ngrp = zd / 128;
    bool dense = (g.N > 0 && g.begin(0) == 0 && g.end(g.N - 1) == g.T);
    for (int64_t s = 0; dense && s + 1 < g.N; ++s) dense = (g.end(s) == g.begin(s + 1));
    std::vector<int64_t> rows;
    if (!dense) {
        rows.reserve((size_t)g.T);
        for (int64_t s = 0; s < g.N; ++s)
            for (int64_t t = g.begin(s); t < g.end(s); ++t) rows.push_back(t);
    }
    const int64_t n_rows = dense ? g.T : (int64_t)rows.size();
    const int64_t* rptr = dense ? nullptr : rows.data();
    REF_PAR_FOR(n_rows * zd)
    for (int64_t ri = 0; ri < n_rows; ++ri) {
        const int64_t t = rptr ? rptr[ri] : ri;
        float buf[128];
        for (int64_t gi = 0; gi < ngrp; ++gi) {
            const int64_t c0 = gi * 128;
            for (int64_t i = 0; i < 128; ++i) buf[i] = ldt(g.o.t, g.o.at(t, c0 + i));
            fwht(buf, 128);
            const float sc = q8_group([&](int64_t i) { return buf[i]; }, 128, 127.0f,
                                      g.o_q.t, g.o_q.at(t, c0), g.o_q.es);
            stt(g.o_scale.t, g.o_scale.at(t, gi), sc);
        }
    }
}

/* The anchor form (state_form "anchor"), one (sequence, head). Column 0 names the committed state,
 * the state before this step's tokens; column 3 names the factor block, which holds one record a
 * token: [g | for each step j: k^_j (K), v_j (V), beta_j]. A record is a token's whole update, so
 * the next step replays the first num_accepted records onto the anchor, then runs its own tokens.
 * A fresh slot's records are zero, and a zero record replays as the identity. */
int64_t rec_len(const Gdp& g) { return 1 + g.n * (g.K + g.V + 1); }
int64_t rec_tmax(const Gdp& g) { return rad_gdp_anchor_tmax(g.K, g.V, g.n); }

float rec_get(const Gdp& g, int64_t slot, int64_t h, int64_t p) {
    return ldt(g.state, g.soff(slot, h, p / g.K, p % g.K));
}
void rec_put(const Gdp& g, int64_t slot, int64_t h, int64_t p, float x) {
    stt(g.state, g.soff(slot, h, p / g.K, p % g.K), x);
}

void anchor_head(const Gdp& g, int64_t s, int64_t h) {
    const int64_t K = g.K, V = g.V, n = g.n, R = rec_len(g);
    const int64_t b0 = g.begin(s), e0 = g.end(s);
    const int64_t anc = g.slot(s, 0), fac = g.slot(s, 3);
    if (anc < 0 || fac < 0 || (g.cw && g.cslot(s) < 0)) {
        zero_rows(g, h, b0, e0);
        return;
    }
    const int64_t slen = e0 - b0;
    const int64_t cextra = g.cw ? slen * (K + n * K + n * V) : 0;
    float* S = ws_get((size_t)(V * K + 2 * K + V + cextra));
    float *qn = S + V * K, *kn = qn + K, *vv = kn + K;
    float *qc = g.cw ? vv + V : nullptr;
    float *kc = g.cw ? qc + slen * K : nullptr;
    float *vc = g.cw ? kc + slen * n * K : nullptr;
    if (g.cw) g.conv_head(s, h, b0, e0, qc, kc, vc);
    const bool warm = g.warm(s);
    for (int64_t e = 0; e < V; ++e)
        for (int64_t d = 0; d < K; ++d)
            S[e * K + d] = warm ? ldt(g.state, g.soff(anc, h, e, d)) : 0.0f;
    /* Replay the previous step's accepted records. A cold slot starts from zero and replays nothing. */
    if (warm) {
        for (int64_t i = 0; i < g.na(s); ++i) {
            const int64_t base = i * R;
            const float alpha = ref_exp(rec_get(g, fac, h, base));
            for (int64_t k = 0; k < V * K; ++k) S[k] *= alpha;
            for (int64_t j = 0; j < n; ++j) {
                const int64_t kb = base + 1 + j * (K + V + 1);
                for (int64_t d = 0; d < K; ++d) kn[d] = rec_get(g, fac, h, kb + d);
                for (int64_t e = 0; e < V; ++e) vv[e] = rec_get(g, fac, h, kb + K + e);
                const float bt = rec_get(g, fac, h, kb + K + V);
                for (int64_t e = 0; e < V; ++e) {
                    float* row = S + e * K;
                    float pred = 0;
                    for (int64_t d = 0; d < K; ++d) pred += row[d] * kn[d];
                    const float u = bt * (vv[e] - pred);
                    for (int64_t d = 0; d < K; ++d) row[d] += u * kn[d];
                }
            }
        }
    }
    /* The committed state is the state before this step's first token; the replay is done, so the
     * anchor can be overwritten. */
    for (int64_t e = 0; e < V; ++e)
        for (int64_t d = 0; d < K; ++d) stt(g.state, g.soff(anc, h, e, d), S[e * K + d]);
    for (int64_t t = b0; t < e0; ++t) {
        const int64_t ti = t - b0;
        const int64_t base = ti * R;
        const float decay = g.decay(t, h);
        const float alpha = ref_exp(decay);
        rec_put(g, fac, h, base, decay);
        for (int64_t i = 0; i < V * K; ++i) S[i] *= alpha;
        for (int64_t j = 0; j < n; ++j) {
            if (kc) {
                g.norm_vec(kc + (ti * n + j) * K, K, 1.0f, kn);
                std::memcpy(vv, vc + (ti * n + j) * V, (size_t)V * sizeof(float));
            } else {
                g.load_k(t, h, j, kn);
                g.load_v(t, h, j, vv);
            }
            const float bt = g.beta(t, h, j);
            const int64_t kb = base + 1 + j * (K + V + 1);
            for (int64_t d = 0; d < K; ++d) rec_put(g, fac, h, kb + d, kn[d]);
            for (int64_t e = 0; e < V; ++e) rec_put(g, fac, h, kb + K + e, vv[e]);
            rec_put(g, fac, h, kb + K + V, bt);
            for (int64_t e = 0; e < V; ++e) {
                float* row = S + e * K;
                float pred = 0;
                for (int64_t d = 0; d < K; ++d) pred += row[d] * kn[d];
                const float u = bt * (vv[e] - pred);
                for (int64_t d = 0; d < K; ++d) row[d] += u * kn[d];
            }
        }
        if (qc) g.norm_vec(qc + ti * K, K, g.scale, qn);
        else g.load_q(t, h, qn);
        float raw[GDP_MAX_DIM];
        for (int64_t e = 0; e < V; ++e) {
            const float* row = S + e * K;
            float acc = 0;
            for (int64_t d = 0; d < K; ++d) acc += row[d] * qn[d];
            raw[e] = acc;
        }
        store_o(g, t, h, raw);
    }
}

}  // namespace

int ref_gdp_update(const RadArgs* a, RadStream) {
    const char* mode = p_str(a, "mode", "");
    const bool verify = !std::strcmp(mode, "verify");
    if (!verify && std::strcmp(mode, "prefill")) return RAD_E_INVAL;
    const char* form = p_str(a, "state_form", "per_candidate");
    const bool form_anchor = !std::strcmp(form, "anchor");
    if (!form_anchor && std::strcmp(form, "per_candidate")) return RAD_E_INVAL;
    const bool anchor = verify && form_anchor;
    Gdp g;
    const int rc = gdp_parse(a, 10, verify, &g);
    if (rc != RAD_OK) return rc;
    /* The anchor needs the committed column and the factor column, and every window's records
     * and replay must fit in one factor block. Checked before any write. */
    if (anchor) {
        if (g.width < 4 || rec_tmax(g) < 1) return RAD_E_SHAPE;
        for (int64_t s = 0; s < g.N; ++s) {
            if (g.end(s) - g.begin(s) > rec_tmax(g) || g.na(s) > rec_tmax(g)) return RAD_E_SHAPE;
            const int64_t anc = g.slot(s, 0), fac = g.slot(s, 3);
            if (anc >= 0 && anc == fac) return RAD_E_INVAL;
        }
    }
    const int64_t H = g.H, K = g.K, V = g.V, n = g.n;
    REF_PAR_FOR(g.N * H * V * K * n)
    for (int64_t sh = 0; sh < g.N * H; ++sh) {
        const int64_t s = sh / H, h = sh % H;
        const int64_t b0 = g.begin(s), e0 = g.end(s);
        if (b0 == e0) continue;
        if (anchor) {
            anchor_head(g, s, h);
            continue;
        }
        const int64_t read = g.slot(s, verify ? g.na(s) - 1 : 0);
        if (read < 0 || (g.cw && g.cslot(s) < 0)) {
            zero_rows(g, h, b0, e0);
            continue;
        }
        const int64_t slen = e0 - b0;
        const int64_t cextra = g.cw ? slen * (K + n * K + n * V) : 0;
        float* S = ws_get((size_t)(V * K + 2 * K + V + cextra));
        float *qn = S + V * K, *kn = qn + K, *vv = kn + K;
        float *qc = g.cw ? vv + V : nullptr;
        float *kc = g.cw ? qc + slen * K : nullptr;
        float *vc = g.cw ? kc + slen * n * K : nullptr;
        if (g.cw) g.conv_head(s, h, b0, e0, qc, kc, vc);
        const bool warm = g.warm(s);
        for (int64_t e = 0; e < V; ++e)
            for (int64_t d = 0; d < K; ++d)
                S[e * K + d] = warm ? ldt(g.state, g.soff(read, h, e, d)) : 0.0f;
        for (int64_t t = b0; t < e0; ++t) {
            const int64_t ti = t - b0;
            const float alpha = ref_exp(g.decay(t, h));
            for (int64_t i = 0; i < V * K; ++i) S[i] *= alpha;
            for (int64_t j = 0; j < n; ++j) {
                if (kc) {
                    g.norm_vec(kc + (ti * n + j) * K, K, 1.0f, kn);
                    std::memcpy(vv, vc + (ti * n + j) * V, (size_t)V * sizeof(float));
                } else {
                    g.load_k(t, h, j, kn);
                    g.load_v(t, h, j, vv);
                }
                const float bt = g.beta(t, h, j);
                for (int64_t e = 0; e < V; ++e) {
                    float* row = S + e * K;
                    float pred = 0;
                    for (int64_t d = 0; d < K; ++d) pred += row[d] * kn[d];
                    const float u = bt * (vv[e] - pred);
                    for (int64_t d = 0; d < K; ++d) row[d] += u * kn[d];
                }
            }
            if (qc) g.norm_vec(qc + ti * K, K, g.scale, qn);
            else g.load_q(t, h, qn);
            float raw[GDP_MAX_DIM];
            for (int64_t e = 0; e < V; ++e) {
                const float* row = S + e * K;
                float acc = 0;
                for (int64_t d = 0; d < K; ++d) acc += row[d] * qn[d];
                raw[e] = acc;
            }
            store_o(g, t, h, raw);
            if (verify || t + 1 == e0) {
                const int64_t write = g.slot(s, verify ? t - b0 : 0);
                if (write >= 0)
                    for (int64_t e = 0; e < V; ++e)
                        for (int64_t d = 0; d < K; ++d)
                            stt(g.state, g.soff(write, h, e, d), S[e * K + d]);
            }
        }
    }
    if (g.o_q.t) quant_o_had_i8g(g);
    return RAD_OK;
}

int ref_gdp_chunk(const RadArgs* a, RadStream) {
    Gdp g;
    const int rc = gdp_parse(a, -1, false, &g);
    if (rc != RAD_OK) return rc;
    const int64_t L = p_int(a, "chunk", 64);
    if (L < 1 || L > 1024) return RAD_E_SHAPE;
    const int64_t H = g.H, K = g.K, V = g.V, n = g.n;
    REF_PAR_FOR(g.N * H * V * K * n)
    for (int64_t sh = 0; sh < g.N * H; ++sh) {
        const int64_t s = sh / H, h = sh % H;
        const int64_t b0 = g.begin(s), e0 = g.end(s);
        if (b0 == e0) continue;
        const int64_t slot = g.slot(s, 0);
        if (slot < 0) {
            zero_rows(g, h, b0, e0);
            continue;
        }
        /* One request, carved: the state, the chunk's keys, values (then u), queries (rows only
         * on a token's last step), betas and output scratch; decay cumsum in its own double buf. */
        const size_t want = (size_t)(V * K + L * K + L * V + L * K + L + V);
        float* S = ws_get(want);
        float *Kc = S + V * K, *U = Kc + L * K, *Qc = U + L * V, *B = Qc + L * K, *tmp = B + L;
        static thread_local std::vector<double> g_buf;
        g_buf.resize((size_t)L);
        double* G = g_buf.data();
        const bool warm = g.warm(s);
        for (int64_t e = 0; e < V; ++e)
            for (int64_t d = 0; d < K; ++d)
                S[e * K + d] = warm ? ldt(g.state, g.soff(slot, h, e, d)) : 0.0f;
        const int64_t steps = (e0 - b0) * n;
        for (int64_t c0 = 0; c0 < steps; c0 += L) {
            const int64_t Lc = steps - c0 < L ? steps - c0 : L;
            double acc = 0;
            for (int64_t i = 0; i < Lc; ++i) {
                const int64_t st = c0 + i, t = b0 + st / n, j = st % n;
                if (j == 0) acc += (double)g.decay(t, h);
                G[i] = acc;
                g.load_k(t, h, j, Kc + i * K);
                B[i] = g.beta(t, h, j);
                if (j == n - 1) g.load_q(t, h, Qc + i * K);
                /* The right-hand side beta (v - e^G H0 k^). */
                float* u = U + i * V;
                g.load_v(t, h, j, u);
                const float eg = (float)std::exp(G[i]);
                for (int64_t e = 0; e < V; ++e) {
                    float hk = 0;
                    for (int64_t d = 0; d < K; ++d) hk += S[e * K + d] * Kc[i * K + d];
                    u[e] = B[i] * (u[e] - eg * hk);
                }
                /* Forward substitution against the earlier steps of this chunk. */
                for (int64_t jj = 0; jj < i; ++jj) {
                    float kk = 0;
                    for (int64_t d = 0; d < K; ++d) kk += Kc[i * K + d] * Kc[jj * K + d];
                    const float aij = B[i] * kk * (float)std::exp(G[i] - G[jj]);
                    if (aij == 0.0f) continue;
                    for (int64_t e = 0; e < V; ++e) u[e] -= aij * U[jj * V + e];
                }
            }
            /* Outputs at each token's last step, from the entering state and this chunk's u. */
            for (int64_t i = 0; i < Lc; ++i) {
                const int64_t st = c0 + i, t = b0 + st / n;
                if (st % n != n - 1) continue;
                const float* qi = Qc + i * K;
                const float eg = (float)std::exp(G[i]);
                for (int64_t e = 0; e < V; ++e) {
                    float hq = 0;
                    for (int64_t d = 0; d < K; ++d) hq += S[e * K + d] * qi[d];
                    tmp[e] = eg * hq;
                }
                for (int64_t jj = 0; jj <= i; ++jj) {
                    float qk = 0;
                    for (int64_t d = 0; d < K; ++d) qk += qi[d] * Kc[jj * K + d];
                    const float w = qk * (float)std::exp(G[i] - G[jj]);
                    for (int64_t e = 0; e < V; ++e) tmp[e] += w * U[jj * V + e];
                }
                for (int64_t e = 0; e < V; ++e) stt(g.o.t, g.o.at(t, h * V + e), tmp[e]);
            }
            /* The state the next chunk enters with. */
            const double gl = G[Lc - 1];
            const float el = (float)std::exp(gl);
            for (int64_t i = 0; i < V * K; ++i) S[i] *= el;
            for (int64_t i = 0; i < Lc; ++i) {
                const float w = (float)std::exp(gl - G[i]);
                if (w == 0.0f) continue;
                for (int64_t e = 0; e < V; ++e) {
                    const float ue = w * U[i * V + e];
                    for (int64_t d = 0; d < K; ++d) S[e * K + d] += ue * Kc[i * K + d];
                }
            }
        }
        for (int64_t e = 0; e < V; ++e)
            for (int64_t d = 0; d < K; ++d) stt(g.state, g.soff(slot, h, e, d), S[e * K + d]);
    }
    return RAD_OK;
}
