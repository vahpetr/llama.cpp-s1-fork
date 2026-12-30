/* avx_gdp.cpp -- the gated DeltaProduct (gdp_update, gdp_chunk): libref/ref_gdp.cpp's arithmetic
 * with the head_k reductions and the rank-1 updates in this ISA level's vectors.
 *
 * Both run one (sequence, head) per task, the state [head_v, head_k] in f32 thread scratch. A
 * token widens its q row and its n key and value rows once (in_row: a dense f32 row is read in
 * place). The recurrent form is ref's loop; the chunked form is ref's WY blocking over `chunk`
 * expanded steps with the step Gram matrix formed once a chunk and the forward substitution run
 * as row AXPYs over head_v. Every decay factor is e^{x}, x <= 0 (ref_gdp.cpp). */
#include "avx_vec.h"
#include "avx_common.h"
#include "rad_gdp_anchor.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

using namespace avx;

#include "avx_had.h"

namespace {

enum { GDP_MAX_DIM = 128, GDP_MAX_N = 4 };

struct Rows {
    const RadTensor* t = nullptr;
    int64_t rs = 0, es = 1;
    int64_t at(int64_t row, int64_t col) const { return row * rs + col * es; }
};

bool rows_of_width(const RadTensor& t, int64_t T, int64_t width, Rows* out) {
    if (!t.data || t.rank < 1 || t.shape[0] != T) return false;
    int64_t inner = 1;
    for (uint32_t i = 1; i < t.rank; ++i) inner *= t.shape[i];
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

float softplus20(float x) { return x > 20.0f ? x : (x > 0 ? x + sc_log1p(sc_exp(-x)) : sc_log1p(sc_exp(x))); }

/* x += s * y over n. */
void axpy(float* x, float s, const float* y, int64_t n) {
    const vf vs = vf_set1(s);
    int64_t i = 0;
    for (; i + VF_N <= n; i += VF_N) vf_storeu(x + i, vf_fma(vs, vf_loadu(y + i), vf_loadu(x + i)));
    for (; i < n; ++i) x[i] += s * y[i];
}
void scal(float* x, float s, int64_t n) {
    const vf vs = vf_set1(s);
    int64_t i = 0;
    for (; i + VF_N <= n; i += VF_N) vf_storeu(x + i, vf_mul(vs, vf_loadu(x + i)));
    for (; i < n; ++i) x[i] *= s;
}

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

    int64_t begin(int64_t s) const { return ldi(cu, s * cu->stride[0]); }
    int64_t end(int64_t s) const { return ldi(cu, (s + 1) * cu->stride[0]); }
    int64_t slot(int64_t s, int64_t col) const {
        return ldi(idx, s * idx->stride[0] + col * idx->stride[1]);
    }
    int64_t cslot(int64_t s) const {
        return cidx ? ldi(cidx, offlin(cidx, s)) : s;
    }
    int64_t na(int64_t s) const { return accepted ? ldi(accepted, offlin(accepted, s)) : 1; }
    bool warm(int64_t s) const { return !init || ldi(init, offlin(init, s)) != 0; }
    int64_t soff(int64_t slot, int64_t h) const {
        return slot * state->stride[0] + h * state->stride[1];
    }
    float dot_ab(int64_t t, int64_t row) const {
        float acc = 0.0f;
        const int64_t xb = t * in_x_rs, wb = row * ab_w_rs;
        for (int64_t d = 0; d < K_in; ++d)
            acc += ldt(in_x, xb + d * in_x_cs) * ldt(ab_w, wb + d * ab_w_cs);
        return narrow1(in_x->dtype, acc);
    }
    float decay(int64_t t, int64_t h) const {
        const float av = in_x ? dot_ab(t, h) : ldt(a.t, a.at(t, h));
        const float x = av + ldt(dtb, h * laststride(dtb));
        return std::max(-sc_exp(ldt(alog, h * laststride(alog))) * softplus20(x), lower);
    }
    float beta(int64_t t, int64_t h, int64_t j) const {
        const float x = in_x ? dot_ab(t, H + h * n + j) : ldt(b.t, b.at(t, h * n + j));
        return 1.0f / (1.0f + sc_exp(-x));
    }
    /* Row-normalised copies into dst (q scaled), as libref: eps inside the root. */
    void load_qk(const Rows& r, int64_t t, int64_t col, float mult, float* dst) const {
        const float* src = in_row(r.t, r.at(t, col), K, dst);
        if (src != dst) std::memcpy(dst, src, (size_t)K * sizeof(float));
        const float m = mult / std::sqrt(dotf(dst, dst, K) + eps);
        scal(dst, m, K);
    }
    void load_q(int64_t t, int64_t h, float* dst) const { load_qk(q, t, h * K, scale, dst); }
    void load_k(int64_t t, int64_t h, int64_t j, float* dst) const {
        load_qk(k, t, (h * n + j) * K, 1.0f, dst);
    }
    void load_v(int64_t t, int64_t h, int64_t j, float* dst) const {
        const float* src = in_row(v.t, v.at(t, (h * n + j) * V), V, dst);
        if (src != dst) std::memcpy(dst, src, (size_t)V * sizeof(float));
    }
    void norm_vec(const float* src, int64_t len, float mult, float* dst) const {
        std::memcpy(dst, src, (size_t)len * sizeof(float));
        const float m = mult / std::sqrt(dotf(dst, dst, len) + eps);
        scal(dst, m, len);
    }
    /* Fused 4-tap causal depthwise conv + SiLU (matches libref/ref_gdp.cpp & ref_ple.cpp). */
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
                dst[ti * nch + c] = narrow1(src.t->dtype, acc / (1.0f + sc_exp(-acc)));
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
    void load_state(int64_t slot, int64_t h, bool warm_, float* S) const {
        if (!warm_) {
            std::memset(S, 0, (size_t)(V * K) * sizeof(float));
            return;
        }
        const int64_t base = soff(slot, h);
        for (int64_t e = 0; e < V; ++e) {
            const float* src = in_row(state, base + e * state->stride[2], K, S + e * K);
            if (src != S + e * K) std::memcpy(S + e * K, src, (size_t)K * sizeof(float));
        }
    }
    void store_state(int64_t slot, int64_t h, const float* S) const {
        const int64_t base = soff(slot, h);
        for (int64_t e = 0; e < V; ++e) out_row(state, base + e * state->stride[2], K, S + e * K);
    }
};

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

void store_o(const Gdp& g, int64_t t, int64_t h, const float* raw) {
    const int64_t V = g.V;
    if (!g.o_norm_w) {
        out_row(g.o.t, g.o.at(t, h * V), V, raw);
        return;
    }
    float u[GDP_MAX_DIM];
    float ss2 = 0.0f;
    for (int64_t e = 0; e < V; ++e) {
        const float ov = narrow1(g.o.t->dtype, raw[e]);
        const float zv = ldt(g.z_gate.t, g.z_gate.at(t, h * V + e));
        const float uv = (zv * (1.0f / (1.0f + sc_exp(-zv)))) * ov;
        u[e] = uv;
        ss2 += uv * uv;
    }
    const float rs = 1.0f / std::sqrt(ss2 / (float)V + g.norm_eps);
    for (int64_t e = 0; e < V; ++e) u[e] = u[e] * rs * ldt(g.o_norm_w, offlin(g.o_norm_w, h * V + e));
    out_row(g.o.t, g.o.at(t, h * V), V, u);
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
    AVX_PARALLEL_FOR_IF(n_rows * zd >= AVX_PAR_MIN)
    for (int64_t ri = 0; ri < n_rows; ++ri) {
        const int64_t t = rptr ? rptr[ri] : ri;
        float buf[128], codes[128];
        for (int64_t gi = 0; gi < ngrp; ++gi) {
            const int64_t c0 = gi * 128;
            for (int64_t i = 0; i < 128; ++i) buf[i] = ldt(g.o.t, g.o.at(t, c0 + i));
            fwht(buf, 128);
            float sc = 1.0f;
            fp8_group(buf, codes, 0, 128, &sc, 127.0f, false);
            for (int64_t i = 0; i < 128; ++i) stt(g.o_q.t, g.o_q.at(t, c0 + i), codes[i]);
            stt(g.o_scale.t, g.o_scale.at(t, gi), sc);
        }
    }
}

/* The anchor form (state_form "anchor"): libref/ref_gdp.cpp's, the records in the factor block. */
int64_t rec_len(const Gdp& g) { return 1 + g.n * (g.K + g.V + 1); }
int64_t rec_tmax(const Gdp& g) { return rad_gdp_anchor_tmax(g.K, g.V, g.n); }

int64_t rec_off(const Gdp& g, int64_t slot, int64_t h, int64_t p) {
    return g.soff(slot, h) + (p / g.K) * g.state->stride[2] + (p % g.K) * g.state->stride[3];
}
float rec_get(const Gdp& g, int64_t slot, int64_t h, int64_t p) {
    return ldt(g.state, rec_off(g, slot, h, p));
}
void rec_put(const Gdp& g, int64_t slot, int64_t h, int64_t p, float x) {
    stt(g.state, rec_off(g, slot, h, p), x);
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
    float* S = scratch_f32((size_t)(V * K + 2 * K + 2 * V + cextra));
    float *qn = S + V * K, *kn = qn + K, *vv = kn + K, *ov = vv + V;
    float *qc = g.cw ? ov + V : nullptr;
    float *kc = g.cw ? qc + slen * K : nullptr;
    float *vc = g.cw ? kc + slen * n * K : nullptr;
    if (g.cw) g.conv_head(s, h, b0, e0, qc, kc, vc);
    const bool warm = g.warm(s);
    g.load_state(anc, h, warm, S);
    /* Replay the previous step's accepted records; a cold slot replays nothing. */
    if (warm) {
        for (int64_t i = 0; i < g.na(s); ++i) {
            const int64_t base = i * R;
            scal(S, sc_exp(rec_get(g, fac, h, base)), V * K);
            for (int64_t j = 0; j < n; ++j) {
                const int64_t kb = base + 1 + j * (K + V + 1);
                for (int64_t d = 0; d < K; ++d) kn[d] = rec_get(g, fac, h, kb + d);
                for (int64_t e = 0; e < V; ++e) vv[e] = rec_get(g, fac, h, kb + K + e);
                const float bt = rec_get(g, fac, h, kb + K + V);
                for (int64_t e = 0; e < V; ++e) {
                    float* row = S + e * K;
                    axpy(row, bt * (vv[e] - dotf(row, kn, K)), kn, K);
                }
            }
        }
    }
    /* The committed state, before this step's first token: the replay is done, so the anchor may
     * be overwritten. */
    g.store_state(anc, h, S);
    for (int64_t t = b0; t < e0; ++t) {
        const int64_t ti = t - b0;
        const int64_t base = ti * R;
        const float decay = g.decay(t, h);
        rec_put(g, fac, h, base, decay);
        scal(S, sc_exp(decay), V * K);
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
                axpy(row, bt * (vv[e] - dotf(row, kn, K)), kn, K);
            }
        }
        if (qc) g.norm_vec(qc + ti * K, K, g.scale, qn);
        else g.load_q(t, h, qn);
        for (int64_t e = 0; e < V; ++e) ov[e] = dotf(S + e * K, qn, K);
        store_o(g, t, h, ov);
    }
}

}  // namespace

AVX_KERNEL(gdp_update) {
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
    /* The anchor's committed and factor columns, and every window's records and replay fitting one
     * factor block: checked before any write. */
    if (anchor) {
        if (g.width < 4 || rec_tmax(g) < 1) return RAD_E_SHAPE;
        for (int64_t s = 0; s < g.N; ++s) {
            if (g.end(s) - g.begin(s) > rec_tmax(g) || g.na(s) > rec_tmax(g)) return RAD_E_SHAPE;
            const int64_t anc = g.slot(s, 0), fac = g.slot(s, 3);
            if (anc >= 0 && anc == fac) return RAD_E_INVAL;
        }
    }
    const int64_t H = g.H, K = g.K, V = g.V, n = g.n;
    AVX_PARALLEL_FOR_IF(g.N * H * V * K * n >= AVX_PAR_MIN)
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
        float* S = scratch_f32((size_t)(V * K + 2 * K + 2 * V + cextra));
        float *qn = S + V * K, *kn = qn + K, *vv = kn + K, *ov = vv + V;
        float *qc = g.cw ? ov + V : nullptr;
        float *kc = g.cw ? qc + slen * K : nullptr;
        float *vc = g.cw ? kc + slen * n * K : nullptr;
        if (g.cw) g.conv_head(s, h, b0, e0, qc, kc, vc);
        g.load_state(read, h, g.warm(s), S);
        for (int64_t t = b0; t < e0; ++t) {
            const int64_t ti = t - b0;
            scal(S, sc_exp(g.decay(t, h)), V * K);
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
                    axpy(row, bt * (vv[e] - dotf(row, kn, K)), kn, K);
                }
            }
            if (qc) g.norm_vec(qc + ti * K, K, g.scale, qn);
            else g.load_q(t, h, qn);
            for (int64_t e = 0; e < V; ++e) ov[e] = dotf(S + e * K, qn, K);
            store_o(g, t, h, ov);
            if (verify || t + 1 == e0) {
                const int64_t write = g.slot(s, verify ? t - b0 : 0);
                if (write >= 0) g.store_state(write, h, S);
            }
        }
    }
    if (g.o_q.t) quant_o_had_i8g(g);
    return RAD_OK;
}

AVX_KERNEL(gdp_chunk) {
    Gdp g;
    const int rc = gdp_parse(a, -1, false, &g);
    if (rc != RAD_OK) return rc;
    const int64_t L = p_int(a, "chunk", 64);
    if (L < 1 || L > 1024) return RAD_E_SHAPE;
    const int64_t H = g.H, K = g.K, V = g.V, n = g.n;
    AVX_PARALLEL_FOR_IF(g.N * H * V * K * n >= AVX_PAR_MIN)
    for (int64_t sh = 0; sh < g.N * H; ++sh) {
        const int64_t s = sh / H, h = sh % H;
        const int64_t b0 = g.begin(s), e0 = g.end(s);
        if (b0 == e0) continue;
        const int64_t slot = g.slot(s, 0);
        if (slot < 0) {
            zero_rows(g, h, b0, e0);
            continue;
        }
        /* State, keys, u, queries, betas, the step Gram matrix, decays, a row of output. */
        float* S = scratch_f32((size_t)(V * K + 2 * L * K + L * V + L + L * L + L + V));
        float *Kc = S + V * K, *Qc = Kc + L * K, *U = Qc + L * K, *B = U + L * V,
              *KK = B + L, *EG = KK + L * L, *ov = EG + L;
        /* The decay cumsum in double: a strongly decaying head spans thousands of nats in a
         * chunk, where f32 offsets would lose the differences between neighbours. */
        static thread_local std::vector<double> gd_buf;
        gd_buf.resize((size_t)L);
        double* GD = gd_buf.data();
        g.load_state(slot, h, g.warm(s), S);
        const int64_t steps = (e0 - b0) * n;
        for (int64_t c0 = 0; c0 < steps; c0 += L) {
            const int64_t Lc = steps - c0 < L ? steps - c0 : L;
            /* The chunk's inputs, its decay cumsum and the right-hand side beta (v - e^G H0 k^). */
            double acc = 0;
            for (int64_t i = 0; i < Lc; ++i) {
                const int64_t st = c0 + i, t = b0 + st / n, j = st % n;
                if (j == 0) acc += (double)g.decay(t, h);
                GD[i] = acc;
                EG[i] = (float)std::exp(acc);
                g.load_k(t, h, j, Kc + i * K);
                B[i] = g.beta(t, h, j);
                if (j == n - 1) g.load_q(t, h, Qc + i * K);
                float* u = U + i * V;
                g.load_v(t, h, j, u);
                for (int64_t e = 0; e < V; ++e)
                    u[e] = B[i] * (u[e] - EG[i] * dotf(S + e * K, Kc + i * K, K));
                for (int64_t jj = 0; jj <= i; ++jj) KK[i * L + jj] = dotf(Kc + i * K, Kc + jj * K, K);
            }
            /* (I + A) U = rhs by forward substitution, A_ij = beta_i (k_i . k_j) e^{G_i - G_j}. */
            for (int64_t i = 1; i < Lc; ++i) {
                float* u = U + i * V;
                for (int64_t jj = 0; jj < i; ++jj) {
                    const float aij = B[i] * KK[i * L + jj] * sc_exp((float)(GD[i] - GD[jj]));
                    if (aij != 0.0f) axpy(u, -aij, U + jj * V, V);
                }
            }
            for (int64_t i = 0; i < Lc; ++i) {
                const int64_t st = c0 + i, t = b0 + st / n;
                if (st % n != n - 1) continue;
                const float* qi = Qc + i * K;
                for (int64_t e = 0; e < V; ++e) ov[e] = EG[i] * dotf(S + e * K, qi, K);
                for (int64_t jj = 0; jj <= i; ++jj) {
                    const float w = dotf(qi, Kc + jj * K, K) * sc_exp((float)(GD[i] - GD[jj]));
                    if (w != 0.0f) axpy(ov, w, U + jj * V, V);
                }
                out_row(g.o.t, g.o.at(t, h * V), V, ov);
            }
            const double gl = GD[Lc - 1];
            scal(S, EG[Lc - 1], V * K);
            for (int64_t i = 0; i < Lc; ++i) {
                const float w = sc_exp((float)(gl - GD[i]));
                if (w == 0.0f) continue;
                for (int64_t e = 0; e < V; ++e) axpy(S + e * K, w * U[i * V + e], Kc + i * K, K);
            }
        }
        g.store_state(slot, h, S);
    }
    return RAD_OK;
}
