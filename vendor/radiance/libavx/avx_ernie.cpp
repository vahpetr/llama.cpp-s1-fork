/* avx_ernie.cpp -- ERNIE-5.5's ops, libref's answers (libref/ref_mhc.cpp, ref_glm.cpp,
 * ref_elementwise.cpp, ref_hca.cpp, ref_ernie_dsa.cpp): the same validation, return codes and
 * arithmetic order wherever a result is compared exactly (ids, slots, the routing pick).
 *
 *   mhc_head          the learned contraction of the hc residual streams
 *   multimax          the piecewise polynomial logit activation
 *   router_ernie_topk dual-sigmoid split-feature routing with per-expert scales
 *   vha_postmix       the low-rank value-head mix I + bf16(V U^T)
 *   hca_compress      HCA's block compressor: channel softmax pool, RMSNorm, GPT-J YaRN rotary
 *   hca_attn          HCA's latent MQA over compressed blocks and the raw window, with a sink
 *   dsa_index_store   the token indexer's FP8 keys and F32 scales into the paged U8 cache
 *   dsa_token_score   the indexer's per-head ReLU FP8 scores over the remote range
 *   dsa_token_select  top-topk remote tokens union the window, as physical slots
 *   mla_attn_sparse   absorbed MLA over those slots, optional rotary part and sink
 *
 * Compiled once per ISA level. The attention rows' dot products and accumulations run on this
 * level's vectors; the selections, the routing and the indexer scores keep libref's scalar order,
 * because their ids and -inf pattern are compared exactly. Every parallel region owns whole
 * output rows (avx_common.h), so the threaded rerun reproduces the serial bytes.
 */
#include "avx_vec.h"
#include "avx_common.h"
#include "rad_yarn.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <vector>

using namespace avx;

namespace {

bool is_fdt(uint32_t dt) { return dt == RAD_F32 || dt == RAD_BF16 || dt == RAD_F16; }
bool is_idt(uint32_t dt) { return dt == RAD_I32 || dt == RAD_I64 || dt == RAD_U32; }

bool matrix(const RadTensor& t, int64_t r, int64_t c) {
    return t.data && t.rank == 2 && t.shape[0] == r && t.shape[1] == c;
}

float sigm(float x) { return 1.0f / (1.0f + sc_exp(-x)); }

float vdot(const float* x, const float* y, int64_t n) {
    vf acc = vf_zero();
    int64_t i = 0;
    for (; i + VF_N <= n; i += VF_N) acc = vf_fma(vf_loadu(x + i), vf_loadu(y + i), acc);
    float s = vf_hsum(acc);
    for (; i < n; ++i) s += x[i] * y[i];
    return s;
}

/* acc[0, n) += w * v[0, n) */
void vaxpy(float* acc, float w, const float* v, int64_t n) {
    const vf vw = vf_set1(w);
    int64_t i = 0;
    for (; i + VF_N <= n; i += VF_N)
        vf_storeu(acc + i, vf_fma(vw, vf_loadu(v + i), vf_loadu(acc + i)));
    for (; i < n; ++i) acc[i] += w * v[i];
}

int64_t cu_at(const RadTensor* cu, int64_t i) { return ldi(cu, offlin(cu, i)); }

int64_t seq_of(const RadTensor* cu, int64_t n_seq, int64_t r) {
    int64_t s = 0;
    while (s + 1 < n_seq && cu_at(cu, s + 1) <= r) ++s;
    return s;
}

/* libref's parse_head_mat: [M, heads, dim] or packed [M, heads * dim], unit innermost stride. */
bool parse_head_mat(const RadTensor* t, int64_t M, int64_t heads, int64_t dim, int64_t* rs,
                    int64_t* hs) {
    if (!t || t->shape[0] < M) return false;
    if (t->rank == 3) {
        if (t->shape[1] != heads || t->shape[2] != dim) return false;
        if (t->stride[2] != 1 || t->stride[1] < dim || t->stride[0] < heads * t->stride[1])
            return false;
        *rs = t->stride[0];
        *hs = t->stride[1];
        return true;
    }
    if (t->rank == 2) {
        if (t->shape[1] != heads * dim) return false;
        if (t->stride[1] != 1 || t->stride[0] < heads * dim) return false;
        *rs = t->stride[0];
        *hs = dim;
        return true;
    }
    return false;
}

/* libref's parse_inner_contig: dims [1, rank) contiguous with product `width`. */
bool parse_inner_contig(const RadTensor* t, int64_t min_rows, int64_t width, int64_t* ps) {
    if (!t || t->rank < 2 || t->shape[0] < min_rows) return false;
    int64_t prod = 1, expected = 1;
    for (int d = (int)t->rank - 1; d >= 1; --d) {
        if (t->shape[d] <= 0 || t->stride[d] != expected) return false;
        prod *= t->shape[d];
        expected *= t->shape[d];
    }
    if (prod != width || t->stride[0] < width) return false;
    *ps = t->stride[0];
    return true;
}

/* Elements [off, off + n) of a tensor with unit innermost stride, as f32. */
const float* run_f32(const RadTensor* t, int64_t off, int64_t n, float* scratch) {
    return row_f32_in(t->dtype, byte_at(t->data, t->dtype, off), scratch, n);
}

/* The indexer cache's page layout (libref: dsa_index_store, dsa_token_score). */
bool index_cache_ok(const RadTensor& c, int64_t n, int64_t bs) {
    return c.rank == 4 && c.shape[0] >= 1 && c.shape[1] == 1 && c.shape[2] == bs &&
           c.shape[3] >= n + 4 && c.shape[3] % 4 == 0 && c.stride[3] == 1 &&
           c.stride[2] >= c.shape[3] && c.stride[2] % 4 == 0 && c.stride[0] >= bs * c.stride[2] &&
           c.stride[0] % 4 == 0 && ((uintptr_t)c.data & 3) == 0;
}

/* Smallest power of two >= x (x >= 0, finite) from its IEEE-754 bits. */
inline float dsa_ceil_pow2_bits(float x) {
    if (!(x > 0.0f) || !std::isfinite(x)) return x;
    uint32_t u;
    std::memcpy(&u, &x, 4);
    u = (u + 0x7FFFFFu) & 0x7F800000u;
    float r;
    std::memcpy(&r, &u, 4);
    return r;
}

/* libref's dsa_key_f32: an order-preserving key, 0 for a dead slot or a non-finite score. */
uint32_t dsa_key(float v, int32_t slot) {
    if (slot < 0 || !std::isfinite(v)) return 0u;
    uint32_t bits = 0u;
    if (v != 0.0f) std::memcpy(&bits, &v, 4);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

}  // namespace

/* ------------------------------------------------------------------ mhc_head */
AVX_KERNEL(mhc_head) {
    if (!rad_args_have(a, 5)) return RAD_E_INVAL;
    const int64_t n = p_int(a, "n", 0), hc = p_int(a, "hc", 0);
    const float eps = p_f32(a, "eps", 0), heps = p_f32(a, "hc_eps", 0);
    const bool eps_outside = p_int(a, "eps_outside", 1) != 0;
    if (n <= 0 || hc < 2 || hc > 8 || !std::isfinite(eps) || !std::isfinite(heps) || eps <= 0.0f ||
        heps < 0.0f)
        return RAD_E_SHAPE;
    const auto &h = a->t[0], &fn = a->t[1], &scale = a->t[2], &base = a->t[3], &x = a->t[4];
    if (h.rank != 2 || h.shape[0] < 1) return RAD_E_SHAPE;
    const int64_t rows = h.shape[0], width = hc * n;
    if (!matrix(h, rows, width) || !matrix(fn, hc, width) || fn.dtype != RAD_F32 ||
        scale.rank != 1 || scale.dtype != RAD_F32 || numel(&scale) != hc || base.rank != 1 ||
        base.dtype != RAD_F32 || numel(&base) != hc || !matrix(x, rows, n))
        return RAD_E_SHAPE;
    AVX_PARALLEL_FOR_IF(rows * width * hc >= AVX_PAR_MIN)
    for (int64_t r = 0; r < rows; ++r) {
        float* hv = scratch_f32((size_t)width);
        float* fw = scratch_f32_b((size_t)width);
        float* xo = scratch_f32_c((size_t)n);
        row_to_f32_strided(h.dtype, byte_at(h.data, h.dtype, rowoff(&h, r, width)),
                           laststride(&h), hv, width);
        const float mean = vdot(hv, hv, width) / (float)width;
        const float inv = eps_outside ? 1.0f / (std::sqrt(mean) + eps)
                                      : 1.0f / std::sqrt(mean + eps);
        float p[8];
        for (int64_t j = 0; j < hc; ++j) {
            const int64_t fb = rowoff(&fn, j, width);
            const float* f = (const float*)fn.data + fb;
            if (laststride(&fn) != 1) {
                for (int64_t i = 0; i < width; ++i) fw[i] = ldt(&fn, fb + i * laststride(&fn));
                f = fw;
            }
            p[j] = sigm(vdot(hv, f, width) * inv * ldt(&scale, j * laststride(&scale)) +
                        ldt(&base, j * laststride(&base))) +
                   heps;
        }
        for (int64_t i = 0; i < n; ++i) xo[i] = 0.0f;
        for (int64_t j = 0; j < hc; ++j) vaxpy(xo, p[j], hv + j * n, n);
        for (int64_t i = 0; i < n; ++i) stt(&x, rowoff(&x, r, n) + i * laststride(&x), xo[i]);
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ multimax */
AVX_KERNEL(multimax) {
    if (!rad_args_have(a, 4)) return RAD_E_INVAL;
    const RadTensor *x = &a->t[0], *r = &a->t[1], *t = &a->t[2], *y = &a->t[3];
    if (!x->data || !r->data || !t->data || !y->data) return RAD_E_INVAL;
    if (numel(r) != 4 || numel(t) != 4) return RAD_E_SHAPE;
    const int64_t n = p_int(a, "n", numel(y));
    if (n <= 0) return RAD_E_SHAPE;
    const int64_t rows = rows_of(y, n);
    if (rows <= 0 || numel(x) < rows * n) return RAD_E_SHAPE;
    const float r0 = ldt(r, offlin(r, 0)), r1 = ldt(r, offlin(r, 1));
    const float r2 = ldt(r, offlin(r, 2)), r3 = ldt(r, offlin(r, 3));
    const float t0 = ldt(t, offlin(t, 0)), t1 = ldt(t, offlin(t, 1));
    const float t2 = ldt(t, offlin(t, 2)), t3 = ldt(t, offlin(t, 3));
    /* x and y may alias (in place): each row is read whole before it is written. */
    AVX_PARALLEL_FOR_IF(rows * n >= AVX_PAR_MIN)
    for (int64_t row = 0; row < rows; ++row) {
        float* v = scratch_f32((size_t)n);
        const int64_t xb = rowoff(x, row, n), yb = rowoff(y, row, n);
        row_to_f32_strided(x->dtype, byte_at(x->data, x->dtype, xb), laststride(x), v, n);
        const vf z = vf_zero(), vr0 = vf_set1(r0), vr1 = vf_set1(r1), vr2 = vf_set1(r2),
                 vr3 = vf_set1(r3), vt0 = vf_set1(t0), vt1 = vf_set1(t1), vt2 = vf_set1(t2),
                 vt3 = vf_set1(t3);
        int64_t i = 0;
        for (; i + VF_N <= n; i += VF_N) {
            const vf xv = vf_loadu(v + i);
            const vf d0 = vf_max(z, vf_sub(vr0, xv)), d1 = vf_max(z, vf_sub(xv, vr1));
            const vf d2 = vf_max(z, vf_sub(vr2, xv)), d3 = vf_max(z, vf_sub(xv, vr3));
            /* libref's order: x + t0 d0 + t1 d1 + t2 d2 d2 + t3 d3 d3, each term rounded. */
            vf o = vf_add(xv, vf_mul(vt0, d0));
            o = vf_add(o, vf_mul(vt1, d1));
            o = vf_add(o, vf_mul(vf_mul(vt2, d2), d2));
            o = vf_add(o, vf_mul(vf_mul(vt3, d3), d3));
            vf_storeu(v + i, o);
        }
        for (; i < n; ++i) {
            const float xv = v[i];
            const float d0 = std::max(0.0f, r0 - xv), d1 = std::max(0.0f, xv - r1);
            const float d2 = std::max(0.0f, r2 - xv), d3 = std::max(0.0f, xv - r3);
            v[i] = xv + t0 * d0 + t1 * d1 + t2 * d2 * d2 + t3 * d3 * d3;
        }
        if (dense_row(y)) row_from_f32(y->dtype, v, (void*)byte_at(y->data, y->dtype, yb), n);
        else
            for (int64_t k = 0; k < n; ++k) stt(y, yb + k * laststride(y), v[k]);
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ router_ernie_topk */
AVX_KERNEL(router_ernie_topk) {
    if (!rad_args_have(a, 5)) return RAD_E_INVAL;
    const auto &lg = a->t[0], &bias = a->t[1], &sc = a->t[2], &ids = a->t[3], &w = a->t[4];
    const int64_t ne = p_int(a, "n_expert", 0), k = p_int(a, "top_k", 0);
    const bool norm = p_int(a, "norm", 0) != 0;
    if (ne < 1 || ne > 512 || k < 1 || k > ne || lg.rank != 2 || lg.shape[0] < 1 ||
        lg.shape[1] != 2 * ne || bias.rank != 1 || bias.shape[0] != ne || bias.dtype != RAD_F32 ||
        sc.rank != 1 || sc.shape[0] != ne || sc.dtype != RAD_F32 || ids.dtype != RAD_I32 ||
        ids.rank != 2 || w.rank != 2 || ids.shape[0] != lg.shape[0] ||
        w.shape[0] != lg.shape[0] || ids.shape[1] != k || w.shape[1] != k || !lg.data ||
        !bias.data || !sc.data || !ids.data || !w.data)
        return RAD_E_SHAPE;
    for (int64_t r = 0; r < lg.shape[0]; ++r) {
        float scores[512], select[512], chosen[512];
        int index[512];
        const int64_t lb = rowoff(&lg, r, 2 * ne), ls = laststride(&lg);
        for (int64_t e = 0; e < ne; ++e) {
            scores[e] = sigm(ldt(&lg, lb + e * ls)) + sigm(ldt(&lg, lb + (ne + e) * ls));
            select[e] = scores[e] + ldt(&bias, e * laststride(&bias));
        }
        float sum = 0;
        for (int64_t j = 0; j < k; ++j) {
            int best = -1;
            for (int64_t e = 0; e < ne; ++e)
                if (select[e] > -INFINITY && (best < 0 || select[e] > select[best])) best = (int)e;
            if (best < 0) return RAD_E_SHAPE;
            index[j] = best;
            chosen[j] = scores[best];
            sum += chosen[j];
            select[best] = -INFINITY;
        }
        for (int64_t j = 0; j < k; ++j) {
            const float base = norm ? chosen[j] / (sum + 1e-20f) : chosen[j];
            const float es = ldt(&sc, (int64_t)index[j] * laststride(&sc));
            st_int_dt(ids.dtype, ids.data, rowoff(&ids, r, k) + j * laststride(&ids), index[j]);
            stt(&w, rowoff(&w, r, k) + j * laststride(&w), base * es);
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ vha_postmix */
AVX_KERNEL(vha_postmix) {
    if (!rad_args_have(a, 4)) return RAD_E_INVAL;
    const RadTensor *x = rad_arg_in(a, 0), *u = rad_arg_in(a, 1), *v = rad_arg_in(a, 2),
                    *out = rad_arg_in(a, 3);
    if (x->data == out->data) return RAD_E_INVAL;
    if (!is_fdt(x->dtype) || out->dtype != x->dtype || u->dtype != x->dtype ||
        v->dtype != x->dtype)
        return RAD_E_DTYPE;
    const int64_t M_t = x->rank >= 2 ? x->shape[0] : 0, M_p = p_int(a, "M", M_t),
                  M = std::min(M_t, M_p);
    const int64_t heads = p_int(a, "heads", 0), hd = p_int(a, "head_dim", 0),
                  rk = p_int(a, "rank", 0);
    if (M_t <= 0 || M_p <= 0 || M <= 0) return RAD_E_SHAPE;
    if (heads < 1 || hd < 1 || rk < 1) return RAD_E_SHAPE;
    int64_t x_rs = 0, x_hs = 0, o_rs = 0, o_hs = 0;
    if (!parse_head_mat(x, M, heads, hd, &x_rs, &x_hs)) return RAD_E_SHAPE;
    if (!parse_head_mat(out, M, heads, hd, &o_rs, &o_hs)) return RAD_E_SHAPE;
    if (u->rank != 2 || u->shape[0] != heads || u->shape[1] != rk || u->stride[1] < 1 ||
        u->stride[0] < rk * u->stride[1])
        return RAD_E_SHAPE;
    if (v->rank != 2 || v->shape[0] != heads || v->shape[1] != rk || v->stride[1] < 1 ||
        v->stride[0] < rk * v->stride[1])
        return RAD_E_SHAPE;
    /* The mix matrix, rounded to the activation dtype as libref rounds it. */
    std::vector<float> mix((size_t)(heads * heads));
    for (int64_t i = 0; i < heads; ++i)
        for (int64_t j = 0; j < heads; ++j) {
            float acc = (i == j) ? 1.0f : 0.0f;
            for (int64_t kk = 0; kk < rk; ++kk)
                acc += ldt(v, i * v->stride[0] + kk * v->stride[1]) *
                       ldt(u, j * u->stride[0] + kk * u->stride[1]);
            mix[(size_t)(i * heads + j)] = narrow1(x->dtype, acc);
        }
    AVX_PARALLEL_FOR_IF(M * heads * heads * hd >= AVX_PAR_MIN)
    for (int64_t m = 0; m < M; ++m) {
        float* xv = scratch_f32((size_t)(heads * hd));
        float* acc = scratch_f32_b((size_t)hd);
        for (int64_t j = 0; j < heads; ++j)
            row_to_f32(x->dtype, byte_at(x->data, x->dtype, m * x_rs + j * x_hs), xv + j * hd, hd);
        for (int64_t i = 0; i < heads; ++i) {
            for (int64_t d = 0; d < hd; ++d) acc[d] = 0.0f;
            for (int64_t j = 0; j < heads; ++j) vaxpy(acc, mix[(size_t)(i * heads + j)], xv + j * hd, hd);
            row_from_f32(out->dtype, acc, (void*)byte_at(out->data, out->dtype, m * o_rs + i * o_hs), hd);
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ vha_postmix_partial, vha_postmix_finish
 *
 * The two halves of vha_postmix for a rank holding a range of the heads. The mix is I + V U^T, so
 * head i's row is x_i + sum_k V[i,k] * (sum_j U[j,k] * x_j), and the sum over j runs over heads a
 * rank need not hold. `partial` is that inner sum over the heads this rank holds: rank * head_dim
 * f32 a token, which the world adds and `finish` folds back into the rank's own rows. The pair is
 * not bit-identical to the whole op, which rounds I + V U^T to the activation dtype one head pair
 * at a time and then mixes; these carry the low-rank product in f32 and round once at the end. */
AVX_KERNEL(vha_postmix_partial) {
    if (!rad_args_have(a, 3)) return RAD_E_INVAL;
    const RadTensor *x = rad_arg_in(a, 0), *u = rad_arg_in(a, 1), *part = rad_arg_in(a, 2);
    if (!is_fdt(x->dtype) || u->dtype != x->dtype) return RAD_E_DTYPE;
    if (part->dtype != RAD_F32) return RAD_E_DTYPE;
    const int64_t M_t = x->rank >= 2 ? x->shape[0] : 0, M_p = p_int(a, "M", M_t),
                  M = std::min(M_t, M_p);
    const int64_t heads = p_int(a, "heads", 0), hd = p_int(a, "head_dim", 0),
                  rk = p_int(a, "rank", 0);
    if (M_t <= 0 || M_p <= 0 || M <= 0) return RAD_E_SHAPE;
    if (heads < 1 || hd < 1 || rk < 1) return RAD_E_SHAPE;
    int64_t x_rs = 0, x_hs = 0, p_rs = 0, p_hs = 0;
    if (!parse_head_mat(x, M, heads, hd, &x_rs, &x_hs)) return RAD_E_SHAPE;
    if (!parse_head_mat(part, M, rk, hd, &p_rs, &p_hs)) return RAD_E_SHAPE;
    if (u->rank != 2 || u->shape[0] != heads || u->shape[1] != rk || u->stride[1] < 1 ||
        u->stride[0] < rk * u->stride[1])
        return RAD_E_SHAPE;
    AVX_PARALLEL_FOR_IF(M * rk * heads * hd >= AVX_PAR_MIN)
    for (int64_t m = 0; m < M; ++m) {
        float* pv = scratch_f32((size_t)(rk * hd));
        float* xv = scratch_f32_b((size_t)hd);
        for (int64_t k = 0; k < rk * hd; ++k) pv[k] = 0.0f;
        for (int64_t j = 0; j < heads; ++j) {
            row_to_f32(x->dtype, byte_at(x->data, x->dtype, m * x_rs + j * x_hs), xv, hd);
            for (int64_t k = 0; k < rk; ++k)
                vaxpy(pv + k * hd, ldt(u, j * u->stride[0] + k * u->stride[1]), xv, hd);
        }
        for (int64_t k = 0; k < rk; ++k)
            row_from_f32(part->dtype, pv + k * hd,
                         (void*)byte_at(part->data, part->dtype, m * p_rs + k * p_hs), hd);
    }
    return RAD_OK;
}

AVX_KERNEL(vha_postmix_finish) {
    if (!rad_args_have(a, 4)) return RAD_E_INVAL;
    const RadTensor *x = rad_arg_in(a, 0), *v = rad_arg_in(a, 1), *part = rad_arg_in(a, 2),
                    *out = rad_arg_in(a, 3);
    if (x->data == out->data) return RAD_E_INVAL;
    if (!is_fdt(x->dtype) || v->dtype != x->dtype || out->dtype != x->dtype) return RAD_E_DTYPE;
    if (part->dtype != RAD_F32) return RAD_E_DTYPE;
    const int64_t M_t = x->rank >= 2 ? x->shape[0] : 0, M_p = p_int(a, "M", M_t),
                  M = std::min(M_t, M_p);
    const int64_t heads = p_int(a, "heads", 0), hd = p_int(a, "head_dim", 0),
                  rk = p_int(a, "rank", 0);
    if (M_t <= 0 || M_p <= 0 || M <= 0) return RAD_E_SHAPE;
    if (heads < 1 || hd < 1 || rk < 1) return RAD_E_SHAPE;
    int64_t x_rs = 0, x_hs = 0, o_rs = 0, o_hs = 0, p_rs = 0, p_hs = 0;
    if (!parse_head_mat(x, M, heads, hd, &x_rs, &x_hs)) return RAD_E_SHAPE;
    if (!parse_head_mat(out, M, heads, hd, &o_rs, &o_hs)) return RAD_E_SHAPE;
    if (!parse_head_mat(part, M, rk, hd, &p_rs, &p_hs)) return RAD_E_SHAPE;
    if (v->rank != 2 || v->shape[0] != heads || v->shape[1] != rk || v->stride[1] < 1 ||
        v->stride[0] < rk * v->stride[1])
        return RAD_E_SHAPE;
    AVX_PARALLEL_FOR_IF(M * rk * heads * hd >= AVX_PAR_MIN)
    for (int64_t m = 0; m < M; ++m) {
        float* acc = scratch_f32((size_t)hd);
        for (int64_t i = 0; i < heads; ++i) {
            row_to_f32(x->dtype, byte_at(x->data, x->dtype, m * x_rs + i * x_hs), acc, hd);
            for (int64_t k = 0; k < rk; ++k) {
                const float* pk = (const float*)byte_at(part->data, part->dtype, m * p_rs + k * p_hs);
                vaxpy(acc, ldt(v, i * v->stride[0] + k * v->stride[1]), pk, hd);
            }
            row_from_f32(out->dtype, acc,
                         (void*)byte_at(out->data, out->dtype, m * o_rs + i * o_hs), hd);
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ hca_compress */
AVX_KERNEL(hca_compress) {
    const RadTensor* kg = rad_arg_in(a, 0);
    const RadTensor* ape = rad_arg_in(a, 1);
    const RadTensor* w = rad_arg_in(a, 2);
    const RadTensor* page = rad_arg_in(a, 3);
    const RadTensor* pos = rad_arg_in(a, 4);
    const RadTensor* out = rad_arg_in(a, 5);
    if (!kg || !ape || !w || !pos || !out) return RAD_E_INVAL;
    if (!is_fdt(kg->dtype) || !is_fdt(ape->dtype) || !is_fdt(w->dtype) || out->dtype != kg->dtype)
        return RAD_E_DTYPE;
    if (page && !is_idt(page->dtype)) return RAD_E_DTYPE;
    if (!is_idt(pos->dtype)) return RAD_E_DTYPE;

    const int64_t n = p_int(a, "n", 0), ratio = p_int(a, "ratio", 0);
    const int64_t rot = p_int(a, "rotary_dim", 0), rot_off = p_int(a, "rotary_offset", 0);
    if (n < 1 || ratio < 1 || rot < 0 || (rot & 1) || rot_off < 0 || rot_off + rot > n)
        return RAD_E_SHAPE;
    if (p_int(a, "block_size", ratio) != ratio) return RAD_E_SHAPE;
    const float eps = p_f32(a, "eps", 1e-6f), theta = p_f32(a, "theta", 160000.0f),
                rscale = p_f32(a, "scale", 1.0f);
    if (!std::isfinite(eps) || eps < 0.0f || !std::isfinite(theta) || theta <= 0.0f ||
        !std::isfinite(rscale) || rscale <= 0.0f)
        return RAD_E_INVAL;
    const RadYarn yarn = rad_yarn_args(a);
    if (!rad_yarn_valid(yarn)) return RAD_E_INVAL;
    if (yarn.factor != 0.0f && (rot <= 0 || rscale != 1.0f)) return RAD_E_UNSUPPORTED;

    int64_t out_ps = 0;
    if (!parse_inner_contig(out, 1, n, &out_ps)) return RAD_E_SHAPE;
    const int64_t M_t = page ? numel(page) : out->shape[0], M_p = p_int(a, "M", M_t),
                  M = std::min(M_t, M_p);
    if (M_t <= 0 || M_p <= 0 || M <= 0) return RAD_E_SHAPE;
    if (page && numel(page) < M) return RAD_E_SHAPE;
    if (!page && out->shape[0] < M) return RAD_E_SHAPE;
    if (kg->rank != 2 || kg->shape[0] < M * ratio || kg->shape[1] != 2 * n || kg->stride[1] != 1 ||
        kg->stride[0] < 2 * n)
        return RAD_E_SHAPE;
    if (ape->rank != 2 || ape->shape[0] != ratio || ape->shape[1] != n || ape->stride[1] != 1 ||
        ape->stride[0] < n)
        return RAD_E_SHAPE;
    if (numel(w) < n) return RAD_E_SHAPE;
    if (pos->rank == 2) {
        if (pos->shape[0] < M || pos->shape[1] < 1 || pos->stride[1] != 1) return RAD_E_SHAPE;
    } else if (numel(pos) < M) {
        return RAD_E_SHAPE;
    }

    const int64_t half = rot / 2, kg_rs = kg->stride[0], ape_rs = ape->stride[0];
    const int64_t w_ds = laststride(w), out_pages = out->shape[0];
    std::vector<float> inv_freq((size_t)half);
    for (int64_t i = 0; i < half; ++i)
        inv_freq[(size_t)i] =
            yarn.frequency(1.0f / sc_pow(theta, (float)(2 * i) / (float)rot), (int)i);
    /* The pool's gate plane, ape and the gain widened once; every block reads them whole. */
    std::vector<float> apev((size_t)(ratio * n)), wv((size_t)n);
    for (int64_t j = 0; j < ratio; ++j)
        row_to_f32(ape->dtype, byte_at(ape->data, ape->dtype, j * ape_rs), &apev[(size_t)(j * n)], n);
    for (int64_t c = 0; c < n; ++c) wv[(size_t)c] = ldt(w, c * w_ds);

    AVX_PARALLEL_FOR_IF(M * n * ratio >= AVX_PAR_MIN)
    for (int64_t b = 0; b < M; ++b) {
        const int64_t orow = page ? ldi(page, offlin(page, b)) : b;
        if (orow < 0 || orow >= out_pages) continue;
        /* kv[j] then gate[j] for the block's `ratio` rows, f32. */
        float* rows = scratch_f32((size_t)(ratio * 2 * n));
        float* buf = scratch_f32_b((size_t)n);
        float* mx = scratch_f32_c((size_t)(3 * n));
        float* num = mx + n;
        float* den = num + n;
        for (int64_t j = 0; j < ratio; ++j) {
            float* rj = rows + j * 2 * n;
            row_to_f32(kg->dtype, byte_at(kg->data, kg->dtype, (b * ratio + j) * kg_rs), rj, 2 * n);
            const float* aj = &apev[(size_t)(j * n)];
            for (int64_t c = 0; c < n; ++c) rj[n + c] += aj[c];
        }
        for (int64_t c = 0; c < n; ++c) {
            mx[c] = -std::numeric_limits<float>::infinity();
            num[c] = den[c] = 0.0f;
        }
        for (int64_t j = 0; j < ratio; ++j) {
            const float* g = rows + j * 2 * n + n;
            for (int64_t c = 0; c < n; ++c) mx[c] = g[c] > mx[c] ? g[c] : mx[c];
        }
        for (int64_t j = 0; j < ratio; ++j) {
            const float* kv = rows + j * 2 * n;
            const float* g = kv + n;
            for (int64_t c = 0; c < n; ++c) {
                const float ew = sc_exp(g[c] - mx[c]);
                den[c] += ew;
                num[c] += ew * kv[c];
            }
        }
        double ss = 0.0;
        for (int64_t c = 0; c < n; ++c) {
            const float pv = narrow1(kg->dtype, num[c] / den[c]);
            buf[c] = pv;
            ss += (double)pv * (double)pv;
        }
        const float inv_rms = 1.0f / std::sqrt((float)(ss / (double)n) + eps);
        for (int64_t c = 0; c < n; ++c) buf[c] = narrow1(out->dtype, buf[c] * inv_rms * wv[(size_t)c]);
        const int64_t pv = pos->rank == 2 ? ldi(pos, b * pos->stride[0]) : ldi(pos, offlin(pos, b));
        const float p = (float)pv / rscale;
        for (int64_t i = 0; i < half; ++i) {
            const float ang = p * inv_freq[(size_t)i];
            const float cs = sc_cos(ang) * yarn.magnitude, sn = sc_sin(ang) * yarn.magnitude;
            const float x0 = buf[rot_off + 2 * i], x1 = buf[rot_off + 2 * i + 1];
            buf[rot_off + 2 * i] = x0 * cs - x1 * sn;
            buf[rot_off + 2 * i + 1] = x0 * sn + x1 * cs;
        }
        row_from_f32(out->dtype, buf, (void*)byte_at(out->data, out->dtype, orow * out_ps), n);
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ hca_attn
 * `raw_used` (optional): the raw window group's seqused; sequence s's raw table then starts at
 * first = positions[cu[s]] + (cu[s+1] - cu[s]) - raw_used[s] (libref's ref_hca_attn). `anchor` 1:
 * a sequence's rows share its first row's window and see up to its last row; `ratio` 0: no
 * compressed entries, `comp_kv` and `comp_bt` then optional. */
AVX_KERNEL(hca_attn) {
    if (!a || !a->t || a->n_t < 10) return RAD_E_INVAL;
    const RadTensor* q = rad_arg_in(a, 0);
    const RadTensor* comp_kv = rad_arg_in(a, 1);
    const RadTensor* comp_bt = rad_arg_in(a, 2);
    const RadTensor* raw_kv = rad_arg_in(a, 3);
    const RadTensor* raw_bt = rad_arg_in(a, 4);
    const RadTensor* raw_used = rad_arg_in(a, 5);
    const RadTensor* positions = rad_arg_in(a, 6);
    const RadTensor* cu = rad_arg_in(a, 7);
    const RadTensor* sinks = rad_arg_in(a, 8);
    const RadTensor* out = rad_arg_in(a, 9);
    const int64_t ratio = p_int(a, "ratio", 0), anchor = p_int(a, "anchor", 0);
    const bool comp = ratio > 0;
    if (!q || !raw_kv || !raw_bt || !positions || !cu || !sinks || !out) return RAD_E_INVAL;
    if (comp && (!comp_kv || !comp_bt)) return RAD_E_INVAL;
    if (!is_fdt(q->dtype) || (comp && comp_kv->dtype != q->dtype) || raw_kv->dtype != q->dtype ||
        out->dtype != q->dtype || !is_fdt(sinks->dtype))
        return RAD_E_DTYPE;
    if ((comp && !is_idt(comp_bt->dtype)) || !is_idt(raw_bt->dtype) || !is_idt(positions->dtype) ||
        !is_idt(cu->dtype) || (raw_used && !is_idt(raw_used->dtype)))
        return RAD_E_DTYPE;

    const int64_t M_t = q->rank >= 2 ? q->shape[0] : 0, M_p = p_int(a, "M", M_t),
                  M = std::min(M_t, M_p), heads = p_int(a, "heads", 0),
                  D = p_int(a, "latent_dim", 0), win = p_int(a, "window", 0),
                  bs = p_int(a, "block_size", 0);
    const float scale = p_f32(a, "scale", 0.0f);
    if (M_t < 1 || M_p < 1 || M < 1) return RAD_E_SHAPE;
    if (heads < 1 || D < 1 || ratio < 0 || win < 1 || bs < 1) return RAD_E_SHAPE;
    if (anchor != 0 && anchor != 1) return RAD_E_INVAL;
    if (!std::isfinite(scale) || scale <= 0.0f) return RAD_E_INVAL;

    int64_t q_rs = 0, q_hs = 0, o_rs = 0, o_hs = 0;
    if (!parse_head_mat(q, M, heads, D, &q_rs, &q_hs)) return RAD_E_SHAPE;
    if (!parse_head_mat(out, M, heads, D, &o_rs, &o_hs)) return RAD_E_SHAPE;
    int64_t comp_ps = 0;
    if (comp && !parse_inner_contig(comp_kv, 1, D, &comp_ps)) return RAD_E_SHAPE;
    const int64_t comp_pages = comp ? comp_kv->shape[0] : 0;
    if (raw_kv->rank != 4 || raw_kv->shape[0] < 1 || raw_kv->shape[1] != 1 ||
        raw_kv->shape[2] != bs || raw_kv->shape[3] < D || raw_kv->stride[3] != 1 ||
        raw_kv->stride[2] < D || raw_kv->stride[0] < bs * raw_kv->stride[2])
        return RAD_E_SHAPE;
    const int64_t raw_pages = raw_kv->shape[0], raw_ps = raw_kv->stride[0],
                  raw_ts = raw_kv->stride[2];
    if (cu->rank != 1 || numel(cu) < 2) return RAD_E_SHAPE;
    const int64_t seqs = numel(cu) - 1;
    for (int64_t s = 0; s < seqs; ++s)
        if (cu_at(cu, s) > cu_at(cu, s + 1)) return RAD_E_SHAPE;
    if (cu_at(cu, 0) != 0 || cu_at(cu, seqs) < M) return RAD_E_SHAPE;
    if (comp && (comp_bt->rank != 2 || comp_bt->shape[0] < seqs || comp_bt->shape[1] < 1 ||
                 comp_bt->stride[1] < 1 ||
                 comp_bt->stride[0] < comp_bt->shape[1] * comp_bt->stride[1]))
        return RAD_E_SHAPE;
    if (raw_bt->rank != 2 || raw_bt->shape[0] < seqs || raw_bt->shape[1] < 1 ||
        raw_bt->stride[1] < 1 || raw_bt->stride[0] < raw_bt->shape[1] * raw_bt->stride[1])
        return RAD_E_SHAPE;
    const int64_t comp_blocks = comp ? comp_bt->shape[1] : 0,
                  cbt_rs = comp ? comp_bt->stride[0] : 0, cbt_cs = comp ? comp_bt->stride[1] : 0;
    const int64_t raw_blocks = raw_bt->shape[1], rbt_rs = raw_bt->stride[0],
                  rbt_cs = raw_bt->stride[1];
    if (positions->rank != 1 || numel(positions) < M) return RAD_E_SHAPE;
    if (numel(sinks) < heads) return RAD_E_SHAPE;
    if (raw_used && (raw_used->rank != 1 || numel(raw_used) < seqs)) return RAD_E_SHAPE;
    const int64_t sink_ds = laststride(sinks);

    std::vector<int64_t> raw_first((size_t)seqs, 0);
    if (raw_used)
        for (int64_t s = 0; s < seqs; ++s) {
            const int64_t t0 = cu_at(cu, s), t1 = cu_at(cu, s + 1);
            if (t1 <= t0 || t0 >= M) continue;
            const int64_t p0 = ldi(positions, offlin(positions, t0));
            raw_first[(size_t)s] = p0 + (t1 - t0) - ldi(raw_used, offlin(raw_used, s));
        }

    AVX_PARALLEL_FOR_IF(M * heads * D >= AVX_PAR_MIN / 64)
    for (int64_t rh = 0; rh < M * heads; ++rh) {
        const int64_t r = rh / heads, h = rh % heads;
        const int64_t s = seq_of(cu, seqs, r);
        const int64_t obase = r * o_rs + h * o_hs;
        float* qv = scratch_f32((size_t)(3 * D));
        float* kv = qv + D;
        float* acc = kv + D;
        for (int64_t d = 0; d < D; ++d) acc[d] = 0.0f;
        if (s < 0) {
            row_from_f32(out->dtype, acc, (void*)byte_at(out->data, out->dtype, obase), D);
            continue;
        }
        /* The lower bound's position (a block's anchor) and the upper bound's. */
        const int64_t pos = ldi(positions, offlin(positions, anchor ? cu_at(cu, s) : r));
        const int64_t end = anchor ? ldi(positions, offlin(positions, std::min<int64_t>(
                                                                    cu_at(cu, s + 1), M) - 1))
                                   : pos;
        const int64_t first = raw_first[(size_t)s];
        const int64_t n_c = pos >= 0 && comp ? std::min<int64_t>((pos + 1) / ratio, comp_blocks)
                                             : 0;
        const int64_t w_lo = pos >= 0 ? std::max<int64_t>({ 0, pos - win + 1, first }) : 0;
        const int64_t w_hi = pos >= 0 ? std::min<int64_t>(end + 1, first + raw_blocks * bs) : 0;
        row_to_f32(q->dtype, byte_at(q->data, q->dtype, r * q_rs + h * q_hs), qv, D);

        /* Visible keys: compressed blocks first, then the raw window (libref's order). */
        static thread_local std::vector<int64_t> off;
        static thread_local std::vector<float> scores;
        static thread_local std::vector<uint8_t> is_raw;
        off.clear();
        scores.clear();
        is_raw.clear();
        const size_t cap = (size_t)(n_c + std::max<int64_t>(0, w_hi - w_lo));
        if (off.capacity() < cap) {
            off.reserve(cap);
            scores.reserve(cap);
            is_raw.reserve(cap);
        }
        float mx = -std::numeric_limits<float>::infinity();
        for (int64_t j = 0; j < n_c; ++j) {
            const int64_t p = ldi(comp_bt, s * cbt_rs + j * cbt_cs);
            if (p < 0 || p >= comp_pages) continue;
            const int64_t kb = p * comp_ps;
            const float sc = vdot(qv, run_f32(comp_kv, kb, D, kv), D) * scale;
            if (std::isnan(sc) || sc > mx) mx = sc;
            off.push_back(kb);
            scores.push_back(sc);
            is_raw.push_back(0);
        }
        for (int64_t t = w_lo; t < w_hi; ++t) {
            const int64_t j = t - first;
            const int64_t p = ldi(raw_bt, s * rbt_rs + (j / bs) * rbt_cs);
            if (p < 0 || p >= raw_pages) continue;
            const int64_t kb = p * raw_ps + (j % bs) * raw_ts;
            const float sc = vdot(qv, run_f32(raw_kv, kb, D, kv), D) * scale;
            if (std::isnan(sc) || sc > mx) mx = sc;
            off.push_back(kb);
            scores.push_back(sc);
            is_raw.push_back(1);
        }
        if (off.empty()) {
            row_from_f32(out->dtype, acc, (void*)byte_at(out->data, out->dtype, obase), D);
            continue;
        }
        const float sk = ldt(sinks, h * sink_ds);
        if (std::isnan(sk) || sk > mx) mx = sk;
        auto weight_of = [mx](float x) -> float {
            if (std::isnan(mx)) return mx;
            if (mx == -INFINITY) return 0.0f;
            if (std::isinf(mx)) return x == mx ? 1.0f : 0.0f;
            return sc_exp(x - mx);
        };
        float den = weight_of(sk);
        for (size_t k = 0; k < off.size(); ++k) {
            const float wgt = weight_of(scores[k]);
            den += wgt;
            vaxpy(acc, wgt, run_f32(is_raw[k] ? raw_kv : comp_kv, off[k], D, kv), D);
        }
        const float inv_den = (den == 0.0f) ? 0.0f : 1.0f / den;
        const vf vi = vf_set1(inv_den);
        int64_t d = 0;
        for (; d + VF_N <= D; d += VF_N) vf_storeu(acc + d, vf_mul(vf_loadu(acc + d), vi));
        for (; d < D; ++d) acc[d] *= inv_den;
        row_from_f32(out->dtype, acc, (void*)byte_at(out->data, out->dtype, obase), D);
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ dsa_index_store */
AVX_KERNEL(dsa_index_store) {
    const RadTensor *k = rad_arg_in(a, 0), *ks = rad_arg_in(a, 1), *sm = rad_arg_in(a, 2),
                    *cache = rad_arg_in(a, 3), *nw = rad_arg_in(a, 4), *nb = rad_arg_in(a, 5),
                    *gin = rad_arg_in(a, 6), *gout = rad_arg_in(a, 7);
    if (!k || !sm || !cache) return RAD_E_INVAL;
    if (sm->dtype != RAD_I32 || cache->dtype != RAD_U8) return RAD_E_DTYPE;

    const bool fused = k->dtype == RAD_BF16;
    if (!fused && k->dtype != RAD_F8E4M3) return RAD_E_DTYPE;
    if (!fused) {
        if (!ks || nw || nb || gin || gout) return RAD_E_INVAL;
        if (ks->dtype != RAD_F32) return RAD_E_DTYPE;
    } else {
        if (ks || !nw || ((gin != nullptr) != (gout != nullptr))) return RAD_E_INVAL;
        if (nw->dtype != RAD_F32 || (nb && nb->dtype != RAD_F32)) return RAD_E_DTYPE;
        if (gin && (gin->dtype != RAD_BF16 || gout->dtype != RAD_F32)) return RAD_E_DTYPE;
    }

    const int64_t M_t = sm->rank >= 1 ? sm->shape[0] : 0, M_p = p_int(a, "M", M_t),
                  M = std::min(M_t, M_p), n = p_int(a, "n", 0),
                  bs = p_int(a, "block_size", 0);
    if (M_t < 1 || M_p < 1 || M < 1 || n < 4 || n % 4 != 0 || bs < 1) return RAD_E_SHAPE;
    if (sm->rank != 1 || sm->shape[0] < M || sm->stride[0] < 1) return RAD_E_SHAPE;
    if (!index_cache_ok(*cache, n, bs)) return RAD_E_SHAPE;
    const int64_t pages = cache->shape[0], cp = cache->stride[0], ct = cache->stride[2];

    if (!fused) {
        if (k->rank != 2 || k->shape[0] < M || k->shape[1] != n || k->stride[1] != 1 ||
            k->stride[0] < n)
            return RAD_E_SHAPE;
        if (ks->rank == 1) {
            if (ks->shape[0] < M || ks->stride[0] < 1) return RAD_E_SHAPE;
        } else if (ks->rank == 2) {
            if (ks->shape[0] < M || ks->shape[1] != 1 || ks->stride[0] < 1) return RAD_E_SHAPE;
        } else {
            return RAD_E_SHAPE;
        }
        /* Serial, as libref: two rows naming one slot must leave the later one. */
        for (int64_t m = 0; m < M; ++m) {
            const int64_t slot = ((const int32_t*)sm->data)[m * sm->stride[0]];
            if (slot < 0 || slot >= pages * bs) continue;
            uint8_t* dst = (uint8_t*)cache->data + (slot / bs) * cp + (slot % bs) * ct;
            std::memcpy(dst, (const uint8_t*)k->data + m * k->stride[0], (size_t)n);
            const float sc = ((const float*)ks->data)[m * ks->stride[0]];
            std::memcpy(dst + n, &sc, 4);
        }
        return RAD_OK;
    }

    const float eps = p_f32(a, "eps", 1e-6f);
    if (!std::isfinite(eps) || eps < 0.0f) return RAD_E_SHAPE;
    if (k->rank != 2 || k->shape[0] < M || k->shape[1] < n || k->stride[1] != 1 ||
        k->stride[0] < k->shape[1])
        return RAD_E_SHAPE;
    if (nw->rank != 1 || nw->shape[0] < n || nw->stride[0] != 1) return RAD_E_SHAPE;
    if (nb && (nb->rank != 1 || nb->shape[0] < n || nb->stride[0] != 1)) return RAD_E_SHAPE;
    int64_t gate_cols = 0;
    if (gin) {
        if (gin->rank != 2 || gout->rank != 2 || gin->shape[0] < M || gout->shape[0] < M ||
            gin->shape[1] < 1 || gout->shape[1] != gin->shape[1] || gin->stride[1] != 1 ||
            gin->stride[0] < gin->shape[1] || gout->stride[1] != 1 ||
            gout->stride[0] < gout->shape[1])
            return RAD_E_SHAPE;
        gate_cols = gin->shape[1];
    }

    const float* nwp = (const float*)nw->data;
    const float* nbp = nb ? (const float*)nb->data : nullptr;
    float* row = scratch_f32((size_t)n);

    /* Serial, keeping libref's scalar order for exact FP8 codes/scales and duplicate-slot order. */
    for (int64_t m = 0; m < M; ++m) {
        if (gin) {
            const uint16_t* gp = (const uint16_t*)gin->data + m * gin->stride[0];
            float* op = (float*)gout->data + m * gout->stride[0];
            for (int64_t j = 0; j < gate_cols; ++j) op[j] = rad_bf16_to_f32(gp[j]);
        }

        const int64_t slot = ((const int32_t*)sm->data)[m * sm->stride[0]];
        if (slot < 0 || slot >= pages * bs) continue;

        const uint16_t* xp = (const uint16_t*)k->data + m * k->stride[0];
        float sum = 0.0f;
        for (int64_t i = 0; i < n; ++i) sum += rad_bf16_to_f32(xp[i]);
        const float mean = sum / (float)n;
        float ss = 0.0f;
        for (int64_t i = 0; i < n; ++i) {
            const float d = rad_bf16_to_f32(xp[i]) - mean;
            ss += d * d;
        }
        const float inv_std = 1.0f / std::sqrt(ss / (float)n + eps);

        float amax = 0.0f;
        for (int64_t i = 0; i < n; ++i) {
            float v = (rad_bf16_to_f32(xp[i]) - mean) * inv_std * nwp[i];
            if (nbp) v += nbp[i];
            const float y = rad_bf16_to_f32(rad_f32_to_bf16(v));
            row[i] = y;
            amax = std::max(amax, std::fabs(y));
        }

        const float sc = dsa_ceil_pow2_bits(amax / 448.0f);
        const float inv = (sc > 0.0f && std::isfinite(sc)) ? 1.0f / sc : 0.0f;
        uint8_t* dst = (uint8_t*)cache->data + (slot / bs) * cp + (slot % bs) * ct;
        for (int64_t i = 0; i < n; ++i) {
            const float qv = row[i] * inv;
            dst[i] = rad_f32_to_fp8e4m3(std::isnan(qv) ? qv : std::clamp(qv, -448.0f, 448.0f));
        }
        std::memcpy(dst + n, &sc, 4);
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ dsa_token_score */
AVX_KERNEL(dsa_token_score) {
    if (!rad_args_have(a, 8)) return RAD_E_INVAL;
    RadTensor q = a->t[0], qs = a->t[1];
    const RadTensor &gate = a->t[2], &cache = a->t[3], &bt = a->t[4], &pos = a->t[5],
                    &cu = a->t[6], &out = a->t[7];
    const RadTensor* cu_part = rad_arg_in(a, 8);
    const int64_t n = p_int(a, "n", 0), h = p_int(a, "heads", 0), win = p_int(a, "window", -1),
                  bs = p_int(a, "block_size", 0), seqs_p = p_int(a, "seqs", 0),
                  part = p_int(a, "row_part", -1),
                  M_t = out.rank == 2 ? out.shape[0]
                                      : (out.rank == 1 && gate.rank >= 1 ? gate.shape[0] : 0),
                  M_b = p_int(a, "M", M_t), M = std::min(M_t, M_b);
    /* A [M*h, n] query with [M*h, 1] scales reads as [M, h, n] and [M, h]. */
    if (h > 0 && q.rank == 2 && qs.rank == 2 && qs.shape[1] == 1 && gate.rank == 2 &&
        q.shape[0] == gate.shape[0] * h && qs.shape[0] == q.shape[0]) {
        q.rank = 3;
        q.shape[0] = gate.shape[0];
        q.shape[2] = q.shape[1];
        q.shape[1] = h;
        q.stride[2] = q.stride[1];
        q.stride[1] = q.stride[0];
        q.stride[0] *= h;
        qs.shape[0] = gate.shape[0];
        qs.shape[1] = h;
        qs.stride[1] = qs.stride[0];
        qs.stride[0] *= h;
    }
    if (M_t < 1 || M_b < 1 || M < 1 || n < 4 || n % 4 != 0 || h < 1 || h > 64 || win < 0 ||
        bs < 1 || seqs_p < 1)
        return RAD_E_SHAPE;
    if (q.dtype != RAD_F8E4M3 || qs.dtype != RAD_F32 || gate.dtype != RAD_F32 ||
        cache.dtype != RAD_U8 || bt.dtype != RAD_I32 || pos.dtype != RAD_I32 ||
        cu.dtype != RAD_I32 || out.dtype != RAD_F32)
        return RAD_E_DTYPE;
    if (cu_part && part < 0) return RAD_E_INVAL;
    if (cu_part && cu_part->dtype != RAD_I32) return RAD_E_DTYPE;
    const int64_t rows = M, row0 = part > 0 ? part * rows : 0;
    if (bt.rank != 2 || bt.shape[0] < 1 || bt.shape[1] < 1 || bt.stride[1] < 1 ||
        bt.stride[0] < bt.shape[1] * bt.stride[1])
        return RAD_E_SHAPE;
    int64_t out_cols = 0, out_stride = 0;
    if (out.rank == 2) {
        if (out.shape[0] < rows || out.shape[1] < 1 || out.stride[1] != 1 ||
            out.stride[0] < out.shape[1] || out.shape[1] > bt.shape[1] * bs)
            return RAD_E_SHAPE;
        out_cols = out.shape[1];
        out_stride = out.stride[0];
    } else if (out.rank == 1) {
        const int64_t live_cols = bt.shape[1] * bs;
        if (live_cols < 1 || out.stride[0] != 1 || out.shape[0] < rows * live_cols)
            return RAD_E_SHAPE;
        out_cols = live_cols;
        out_stride = live_cols;
    } else {
        return RAD_E_SHAPE;
    }
    if (q.rank != 3 || q.shape[0] < row0 + rows || q.shape[1] != h || q.shape[2] != n ||
        q.stride[2] != 1 || q.stride[1] < n || q.stride[0] < h * q.stride[1])
        return RAD_E_SHAPE;
    if (qs.rank != 2 || qs.shape[0] < row0 + rows || qs.shape[1] != h || qs.stride[1] < 1 ||
        qs.stride[0] < h * qs.stride[1])
        return RAD_E_SHAPE;
    if (gate.rank != 2 || gate.shape[0] < row0 + rows || gate.shape[1] != h ||
        gate.stride[1] < 1 || gate.stride[0] < h * gate.stride[1])
        return RAD_E_SHAPE;
    if (pos.rank != 1 || pos.shape[0] < row0 + rows || pos.stride[0] < 1) return RAD_E_SHAPE;
    if (!index_cache_ok(cache, n, bs)) return RAD_E_SHAPE;
    if (cu.rank != 1 || cu.shape[0] != bt.shape[0] + 1 || cu.stride[0] < 1) return RAD_E_SHAPE;
    if (cu_part &&
        (cu_part->rank != 1 || cu_part->shape[0] != cu.shape[0] || cu_part->stride[0] < 1))
        return RAD_E_SHAPE;
    if (cu_part)
        for (int64_t s = 0; s < cu.shape[0]; ++s)
            ((int32_t*)cu_part->data)[s * cu_part->stride[0]] =
                (int32_t)(((const int32_t*)cu.data)[s * cu.stride[0]] - row0);

    const int64_t seqs = bt.shape[0], pages = cache.shape[0], cols = out_cols;
    const float norm = 1.0f / std::sqrt((float)(h * n));
    const int32_t* cuv = (const int32_t*)cu.data;
    AVX_PARALLEL_FOR_IF(rows * cols * h * n >= AVX_PAR_MIN * 16)
    for (int64_t o = 0; o < rows; ++o) {
        const int64_t r = row0 + o;
        float* orow = (float*)out.data + o * out_stride;
        int64_t seq = -1;
        for (int64_t s = 0; s < seqs; ++s)
            if (r >= cuv[s * cu.stride[0]] && r < cuv[(s + 1) * cu.stride[0]]) {
                seq = s;
                break;
            }
        const int64_t p = seq >= 0 ? ((const int32_t*)pos.data)[r * pos.stride[0]] : -1;
        const int64_t remote_end = (seq >= 0 && p >= 0) ? std::max<int64_t>(0, p - win + 1) : 0;
        /* The row's queries and head scales decoded once per head. */
        float* qf = scratch_f32((size_t)(h * n + n + 2 * h));
        float* kf = qf + h * n;
        float* qsv_h = kf + n;
        float* gv_h = qsv_h + h;
        if (remote_end > 0)
            for (int64_t head = 0; head < h; ++head) {
                row_to_f32(RAD_F8E4M3, (const uint8_t*)q.data + r * q.stride[0] + head * q.stride[1],
                           qf + head * n, n);
                qsv_h[head] = ((const float*)qs.data)[r * qs.stride[0] + head * qs.stride[1]];
                gv_h[head] = ((const float*)gate.data)[r * gate.stride[0] + head * gate.stride[1]];
            }
        for (int64_t t = 0; t < cols; ++t) {
            if (seq < 0 || t >= remote_end) { orow[t] = -INFINITY; continue; }
            const int64_t pg = ((const int32_t*)bt.data)[seq * bt.stride[0] + (t / bs) * bt.stride[1]];
            if (pg < 0 || pg >= pages) { orow[t] = -INFINITY; continue; }
            const uint8_t* kp =
                (const uint8_t*)cache.data + pg * cache.stride[0] + (t % bs) * cache.stride[2];
            float k_sc = 0.0f;
            std::memcpy(&k_sc, kp + n, 4);
            row_to_f32(RAD_F8E4M3, kp, kf, n);
            float sum = 0.0f;
            for (int64_t head = 0; head < h; ++head) {
                const float dot = dotf(qf + head * n, kf, n);
                sum += std::max(dot, 0.0f) * qsv_h[head] * gv_h[head];
            }
            orow[t] = sum * k_sc * norm;
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ dsa_token_select */
AVX_KERNEL(dsa_token_select) {
    if (!a || !a->t || a->n_t < 6) return RAD_E_INVAL;
    const RadTensor* scores = rad_arg_in(a, 0);
    const RadTensor* bt = rad_arg_in(a, 1);
    const RadTensor* pos = rad_arg_in(a, 2);
    const RadTensor* cu = rad_arg_in(a, 3);
    const RadTensor* slots = rad_arg_in(a, 4);
    const RadTensor* len = rad_arg_in(a, 5);
    if (!bt || !pos || !cu || !slots || !len) return RAD_E_INVAL;
    if ((scores && scores->dtype != RAD_F32) || bt->dtype != RAD_I32 || pos->dtype != RAD_I32 ||
        cu->dtype != RAD_I32 || slots->dtype != RAD_I32 || len->dtype != RAD_I32)
        return RAD_E_DTYPE;
    const int64_t M_t = pos->rank >= 1 ? pos->shape[0] : 0, M_p = p_int(a, "M", M_t),
                  M = std::min(M_t, M_p), topk = p_int(a, "topk", 0),
                  win = p_int(a, "window", -1), bs = p_int(a, "block_size", 0),
                  seqs_p = p_int(a, "seqs", 0);
    if (M_t < 1 || M_p < 1 || M < 1 || topk < 1 || win < 0 || bs < 1 || seqs_p < 1)
        return RAD_E_SHAPE;
    if (bt->rank != 2 || bt->shape[0] < 1 || bt->shape[1] < 1 || bt->stride[1] < 1 ||
        bt->stride[0] < bt->shape[1] * bt->stride[1])
        return RAD_E_SHAPE;
    if (cu->rank != 1 || cu->shape[0] != bt->shape[0] + 1 || cu->stride[0] < 1) return RAD_E_SHAPE;
    if (pos->rank != 1 || pos->shape[0] < M || pos->stride[0] < 1) return RAD_E_SHAPE;
    if (slots->rank != 2 || slots->shape[0] < M || slots->shape[1] < topk + win ||
        slots->stride[1] != 1 || slots->stride[0] < topk + win)
        return RAD_E_SHAPE;
    if (len->rank != 1 || len->shape[0] < M || len->stride[0] < 1) return RAD_E_SHAPE;
    const int64_t seqs = bt->shape[0], max_tok = bt->shape[1] * bs;
    int64_t sc_cols = max_tok, sc_ld = 0;
    if (scores) {
        if (scores->rank == 2) {
            if (scores->shape[0] < M || scores->shape[1] < 1 || scores->stride[1] != 1 ||
                scores->stride[0] < scores->shape[1])
                return RAD_E_SHAPE;
            sc_cols = scores->shape[1];
            sc_ld = scores->stride[0];
        } else if (scores->rank == 1) {
            if (max_tok < 1 || scores->stride[0] != 1 || scores->shape[0] < M * max_tok)
                return RAD_E_SHAPE;
            sc_cols = max_tok;
            sc_ld = max_tok;
        } else {
            return RAD_E_SHAPE;
        }
    }
    const int32_t* cuv = (const int32_t*)cu->data;
    const int32_t* btv = (const int32_t*)bt->data;
    struct Cand {
        uint32_t key;
        int32_t slot;
    };
    AVX_PARALLEL_FOR_IF(M * std::max<int64_t>(topk + win, sc_cols) >= AVX_PAR_MIN / 4)
    for (int64_t m = 0; m < M; ++m) {
        int64_t seq = -1;
        for (int64_t s = 0; s < seqs; ++s)
            if (m >= cuv[s * cu->stride[0]] && m < cuv[(s + 1) * cu->stride[0]]) {
                seq = s;
                break;
            }
        int32_t* dst = (int32_t*)slots->data + m * slots->stride[0];
        int32_t* lenp = (int32_t*)len->data + m * len->stride[0];
        const int64_t p = seq >= 0 ? ((const int32_t*)pos->data)[m * pos->stride[0]] : -1;
        if (seq < 0 || p < 0) {
            for (int64_t i = 0; i < topk + win; ++i) dst[i] = -1;
            *lenp = 0;
            continue;
        }
        const int64_t win_lo = std::max<int64_t>(0, p - win + 1);
        const int64_t win_hi = std::min<int64_t>(p + 1, max_tok);
        const int64_t s_cols = scores ? std::min<int64_t>(sc_cols, max_tok) : max_tok;
        const int64_t rem_end = std::min<int64_t>(win_lo, s_cols);
        auto slot_of = [&](int64_t t) -> int32_t {
            const int64_t pg = btv[seq * bt->stride[0] + (t / bs) * bt->stride[1]];
            return pg >= 0 ? (int32_t)(pg * bs + (t % bs)) : -1;
        };
        std::vector<Cand> live;
        if (rem_end > 0) {
            live.reserve((size_t)rem_end);
            const float* srow = scores ? (const float*)scores->data + m * sc_ld : nullptr;
            for (int64_t t = 0; t < rem_end; ++t) {
                const int32_t sl = slot_of(t);
                const uint32_t key = dsa_key(srow ? srow[t] : 0.0f, sl);
                if (key != 0u) live.push_back({ key, sl });
            }
        }
        int64_t out_n = 0;
        if ((int64_t)live.size() <= topk) {
            for (const Cand& c : live) dst[out_n++] = c.slot;
        } else {
            /* The topk-th largest key; every key above it, then the ties in token order. */
            std::vector<uint32_t> keys;
            keys.reserve(live.size());
            for (const Cand& c : live) keys.push_back(c.key);
            std::nth_element(keys.begin(), keys.begin() + (topk - 1), keys.end(),
                             std::greater<uint32_t>());
            const uint32_t thr = keys[(size_t)(topk - 1)];
            for (const Cand& c : live)
                if (c.key > thr) dst[out_n++] = c.slot;
            for (const Cand& c : live) {
                if (out_n >= topk) break;
                if (c.key == thr) dst[out_n++] = c.slot;
            }
        }
        for (int64_t t = win_lo; t < win_hi; ++t) {
            const int32_t sl = slot_of(t);
            if (sl >= 0) dst[out_n++] = sl;
        }
        for (int64_t i = out_n; i < topk + win; ++i) dst[i] = -1;
        *lenp = (int32_t)out_n;
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ mla_attn_sparse */
AVX_KERNEL(mla_attn_sparse) {
    if (!a || !a->t || a->n_t < 7) return RAD_E_INVAL;
    const RadTensor* q = rad_arg_in(a, 0);
    const RadTensor* qr = rad_arg_in(a, 1);
    const RadTensor* kv = rad_arg_in(a, 2);
    const RadTensor* slots = rad_arg_in(a, 3);
    const RadTensor* len = rad_arg_in(a, 4);
    const RadTensor* sinks = rad_arg_in(a, 5);
    const RadTensor* out = rad_arg_in(a, 6);
    if (!q || !kv || !slots || !len || !out) return RAD_E_INVAL;
    const int64_t M_t = q->rank >= 2 ? q->shape[0] : 0, M_p = p_int(a, "M", M_t),
                  M = std::min(M_t, M_p), heads = p_int(a, "heads", 0),
                  L = p_int(a, "latent_dim", 0), R = p_int(a, "rope_dim", 0),
                  bs = p_int(a, "block_size", 0);
    const float scale = p_f32(a, "scale", 0.0f);
    const char* kvd = p_str(a, "kv_dtype", nullptr);
    if (R > 0 && !qr) return RAD_E_INVAL;
    if (!is_fdt(q->dtype) || out->dtype != q->dtype || (qr && R > 0 && qr->dtype != q->dtype))
        return RAD_E_DTYPE;
    if (sinks && !is_fdt(sinks->dtype)) return RAD_E_DTYPE;
    if (slots->dtype != RAD_I32 || len->dtype != RAD_I32) return RAD_E_DTYPE;
    if (kvd && *kvd) {
        if (!std::strcmp(kvd, "fp8_e4m3")) {
            if (kv->dtype != RAD_F8E4M3) return RAD_E_DTYPE;
        } else if (!std::strcmp(kvd, "i8")) {
            if (kv->dtype != RAD_I8) return RAD_E_DTYPE;
        } else if (!std::strcmp(kvd, "bf16")) {
            if (kv->dtype != RAD_BF16) return RAD_E_DTYPE;
        } else if (!std::strcmp(kvd, "f32") || !std::strcmp(kvd, "fp32")) {
            if (kv->dtype != RAD_F32) return RAD_E_DTYPE;
        } else if (!std::strcmp(kvd, "f16") || !std::strcmp(kvd, "fp16")) {
            if (kv->dtype != RAD_F16) return RAD_E_DTYPE;
        } else {
            return RAD_E_DTYPE;
        }
    } else if (kv->dtype != q->dtype) {
        return RAD_E_DTYPE;
    }
    if (M_t < 1 || M_p < 1 || M < 1 || heads < 1 || L < 1 || R < 0 || bs < 1) return RAD_E_SHAPE;
    if (!std::isfinite(scale) || scale <= 0.0f) return RAD_E_INVAL;
    int64_t q_rs = 0, q_hs = 0, qr_rs = 0, qr_hs = 0, o_rs = 0, o_hs = 0;
    if (!parse_head_mat(q, M, heads, L, &q_rs, &q_hs)) return RAD_E_SHAPE;
    if (R > 0 && !parse_head_mat(qr, M, heads, R, &qr_rs, &qr_hs)) return RAD_E_SHAPE;
    if (!parse_head_mat(out, M, heads, L, &o_rs, &o_hs)) return RAD_E_SHAPE;
    /* The int8 cache is kv_store_i8's row with head_dim (L + R) / 2: the token's L + R codes in
     * order, then one f16 scale for each half (abi/rad_builder.h). */
    const bool    i8  = kv->dtype == RAD_I8;
    const int64_t hd  = (L + R) / 2;
    const int64_t row = i8 ? 2 * hd + 4 : L + R;
    if (i8 && ((L + R) % 2 != 0 || kv->rank != 4 || kv->shape[3] < row)) return RAD_E_SHAPE;
    if (kv->rank != 4 || kv->shape[0] < 1 || kv->shape[1] != 1 || kv->shape[2] != bs ||
        kv->shape[3] < row || kv->stride[3] != 1 || kv->stride[2] < row ||
        kv->stride[0] < bs * kv->stride[2])
        return RAD_E_SHAPE;
    if (slots->rank != 2 || slots->shape[0] < M || slots->shape[1] < 1 || slots->stride[1] < 1 ||
        slots->stride[0] < slots->shape[1] * slots->stride[1])
        return RAD_E_SHAPE;
    if (len->rank != 1 || len->shape[0] < M || len->stride[0] < 1) return RAD_E_SHAPE;
    if (sinks && numel(sinks) < heads) return RAD_E_SHAPE;
    const int64_t max_slots = kv->shape[0] * bs, max_sel = slots->shape[1];
    const int64_t kv_ps = kv->stride[0], kv_ts = kv->stride[2];
    const int64_t sk_ds = sinks ? laststride(sinks) : 0;
    const int64_t W = L + R;
    /* A key's first n elements as f32: decoded into `buf` for an int8 cache, else run_f32. */
    auto key_f32 = [&](int64_t kb, int64_t n, float* buf) -> const float* {
        if (!i8) return run_f32(kv, kb, n, buf);
        const uint8_t* rp = (const uint8_t*)kv->data + kb;
        uint16_t s0, s1;
        std::memcpy(&s0, rp + 2 * hd, sizeof s0);
        std::memcpy(&s1, rp + 2 * hd + 2, sizeof s1);
        const float f0 = rad_f16_to_f32(s0), f1 = rad_f16_to_f32(s1);
        cvt_i8_to_f32((const int8_t*)rp, buf, n);
        const int64_t n0 = n < hd ? n : hd;
        const vf vf0 = vf_set1(f0), vf1 = vf_set1(f1);
        int64_t c = 0;
        for (; c + VF_N <= n0; c += VF_N) vf_storeu(buf + c, vf_mul(vf_loadu(buf + c), vf0));
        for (; c < n0; ++c) buf[c] *= f0;
        for (; c + VF_N <= n; c += VF_N) vf_storeu(buf + c, vf_mul(vf_loadu(buf + c), vf1));
        for (; c < n; ++c) buf[c] *= f1;
        return buf;
    };

    AVX_PARALLEL_FOR_IF(M * heads * L >= AVX_PAR_MIN / 64)
    for (int64_t rh = 0; rh < M * heads; ++rh) {
        const int64_t r = rh / heads, h = rh % heads;
        const int64_t obase = r * o_rs + h * o_hs;
        const int64_t live = std::clamp<int64_t>(
            ((const int32_t*)len->data)[r * len->stride[0]], 0, max_sel);
        float* qv = scratch_f32((size_t)(2 * W + L));
        float* kr = qv + W;
        float* acc = kr + W;
        for (int64_t c = 0; c < L; ++c) acc[c] = 0.0f;
        row_to_f32(q->dtype, byte_at(q->data, q->dtype, r * q_rs + h * q_hs), qv, L);
        if (R > 0) row_to_f32(qr->dtype, byte_at(qr->data, qr->dtype, r * qr_rs + h * qr_hs), qv + L, R);
        static thread_local std::vector<int64_t> off;
        static thread_local std::vector<float> scores;
        off.clear();
        scores.clear();
        float mx = -std::numeric_limits<float>::infinity();
        for (int64_t k = 0; k < live; ++k) {
            const int64_t sl =
                ((const int32_t*)slots->data)[r * slots->stride[0] + k * slots->stride[1]];
            if (sl < 0 || sl >= max_slots) continue;
            const int64_t kb = (sl / bs) * kv_ps + (sl % bs) * kv_ts;
            const float* kf = key_f32(kb, W, kr);
            float dot = dotf(qv, kf, L);
            if (R > 0) dot += dotf(qv + L, kf + L, R);
            const float sc = dot * scale;
            if (sc > mx) mx = sc;
            off.push_back(kb);
            scores.push_back(sc);
        }
        if (off.empty()) {
            row_from_f32(out->dtype, acc, (void*)byte_at(out->data, out->dtype, obase), L);
            continue;
        }
        float den = 0.0f;
        if (sinks) {
            const float sk = ldt(sinks, h * sk_ds);
            if (sk > mx) mx = sk;
            den = mx > -INFINITY ? sc_exp(sk - mx) : 0.0f;
        }
        for (size_t i = 0; i < off.size(); ++i) {
            const float wgt = mx > -INFINITY ? sc_exp(scores[i] - mx) : 0.0f;
            den += wgt;
            vaxpy(acc, wgt, key_f32(off[i], L, kr), L);
        }
        const float inv = den > 0.0f ? 1.0f / den : 0.0f;
        for (int64_t c = 0; c < L; ++c) acc[c] *= inv;
        row_from_f32(out->dtype, acc, (void*)byte_at(out->data, out->dtype, obase), L);
    }
    return RAD_OK;
}
