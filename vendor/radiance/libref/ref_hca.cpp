/* ref_hca.cpp -- ERNIE-5.5 Hierarchical Context Attention (HCA) & Value-Head Attention (VHA):
 *   - vha_postmix: low-rank per-head post-attention mix (I + bf16(V @ U^T))
 *   - hca_compress: per-block channel softmax pooling + RMSNorm + GPT-J YaRN RoPE
 *   - hca_attn: causal latent MQA over compressed blocks union raw sliding window + denominator sink;
 *     `anchor` 1 is a block drafter's form (every row of a sequence sees its first row's window and
 *     the whole block), `ratio` 0 a window with no compressed entries
 */
#include "ref_common.h"
#include "rad_yarn.h"
#include "ref_ops.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

using namespace ref;

namespace {

static bool is_fdt(uint32_t dt) {
    return dt == (uint32_t)RAD_F32 || dt == (uint32_t)RAD_BF16 || dt == (uint32_t)RAD_F16;
}

static bool is_idt(uint32_t dt) {
    return dt == (uint32_t)RAD_I32 || dt == (uint32_t)RAD_I64 || dt == (uint32_t)RAD_U32;
}

/* Parse a token-by-head matrix `[M, heads, dim]` or packed `[M, heads * dim]` into row/head
 * element strides. Returns false on rank, extent, or stride violation. */
static bool parse_head_mat(const RadTensor* t, int64_t M, int64_t heads, int64_t dim,
                           int64_t* rs, int64_t* hs) {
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

/* Verify that dims [1..rank-1] are contiguous and multiply to `width`. Returns page/row stride
 * along axis 0 via `*ps`. */
static bool parse_inner_contig(const RadTensor* t, int64_t min_rows, int64_t width,
                               int64_t* ps) {
    if (!t || t->rank < 2 || t->shape[0] < min_rows) return false;
    int64_t prod = 1;
    int64_t expected_stride = 1;
    for (int d = (int)t->rank - 1; d >= 1; --d) {
        if (t->shape[d] <= 0 || t->stride[d] != expected_stride) return false;
        prod *= t->shape[d];
        expected_stride *= t->shape[d];
    }
    if (prod != width || t->stride[0] < width) return false;
    *ps = t->stride[0];
    return true;
}

} /* namespace */

int ref_vha_postmix(const RadArgs* a, RadStream) {
    if (!have(a, 4)) return RAD_E_INVAL;
    const RadTensor *x = t_in(a, 0), *u = t_in(a, 1), *v = t_in(a, 2), *out = t_in(a, 3);
    if (x->data == out->data) return RAD_E_INVAL;
    if (!is_fdt(x->dtype) || out->dtype != x->dtype || u->dtype != x->dtype ||
        v->dtype != x->dtype)
        return RAD_E_DTYPE;

    const int64_t M_t   = x->rank >= 2 ? x->shape[0] : 0;
    const int64_t M_b   = p_int(a, "M", M_t);
    const int64_t M_p   = std::min(M_t, M_b);
    const int64_t heads = p_int(a, "heads", 0);
    const int64_t hd    = p_int(a, "head_dim", 0);
    const int64_t rk    = p_int(a, "rank", 0);
    if (M_t <= 0 || M_b <= 0 || M_p <= 0) return RAD_E_SHAPE;
    if (heads < 1 || hd < 1 || rk < 1) return RAD_E_SHAPE;

    int64_t x_rs = 0, x_hs = 0, o_rs = 0, o_hs = 0;
    if (!parse_head_mat(x, M_p, heads, hd, &x_rs, &x_hs)) return RAD_E_SHAPE;
    if (!parse_head_mat(out, M_p, heads, hd, &o_rs, &o_hs)) return RAD_E_SHAPE;

    if (u->rank != 2 || u->shape[0] != heads || u->shape[1] != rk || u->stride[1] < 1 ||
        u->stride[0] < rk * u->stride[1])
        return RAD_E_SHAPE;
    if (v->rank != 2 || v->shape[0] != heads || v->shape[1] != rk || v->stride[1] < 1 ||
        v->stride[0] < rk * v->stride[1])
        return RAD_E_SHAPE;

    const int64_t u_rs = u->stride[0], u_ds = u->stride[1];
    const int64_t v_rs = v->stride[0], v_ds = v->stride[1];
    const uint32_t dt = x->dtype;

    std::vector<float> mix((size_t)(heads * heads));
    for (int64_t i = 0; i < heads; ++i) {
        for (int64_t j = 0; j < heads; ++j) {
            float acc = (i == j) ? 1.0f : 0.0f;
            for (int64_t k = 0; k < rk; ++k)
                acc += ldt(v, i * v_rs + k * v_ds) * ldt(u, j * u_rs + k * u_ds);
            mix[(size_t)(i * heads + j)] = round_dt(dt, acc);
        }
    }

    const int64_t total = M_p * heads * hd;
    REF_PAR_FOR(total * heads)
    for (int64_t idx = 0; idx < total; ++idx) {
        const int64_t m = idx / (heads * hd);
        const int64_t rem = idx % (heads * hd);
        const int64_t i = rem / hd;
        const int64_t d = rem % hd;
        const float* mrow = &mix[(size_t)(i * heads)];
        const int64_t xb = m * x_rs + d;
        float acc = 0.0f;
        for (int64_t j = 0; j < heads; ++j)
            acc += mrow[j] * ldt(x, xb + j * x_hs);
        stt(out, m * o_rs + i * o_hs + d, acc);
    }
    return RAD_OK;
}

/* The two halves of ref_vha_postmix, for the attention ranks to divide the heads: `partial` is
 * sum_j U[j,k] x[m,j,:] over the heads this rank holds, in f32 because the world sums those parts,
 * and `finish` folds the sum back into the rank's own rows. The pair is not bit-identical to the
 * whole op, which rounds I + V U^T one head pair at a time; see the note in libavx/avx_ernie.cpp. */
int ref_vha_postmix_partial(const RadArgs* a, RadStream) {
    if (!have(a, 3)) return RAD_E_INVAL;
    const RadTensor *x = t_in(a, 0), *u = t_in(a, 1), *part = t_in(a, 2);
    if (!is_fdt(x->dtype) || u->dtype != x->dtype) return RAD_E_DTYPE;
    if (part->dtype != (uint32_t)RAD_F32) return RAD_E_DTYPE;
    const int64_t M_t = x->rank >= 2 ? x->shape[0] : 0, M_b = p_int(a, "M", M_t);
    const int64_t M_p = std::min(M_t, M_b);
    const int64_t heads = p_int(a, "heads", 0), hd = p_int(a, "head_dim", 0),
                  rk = p_int(a, "rank", 0);
    if (M_t <= 0 || M_b <= 0 || M_p <= 0) return RAD_E_SHAPE;
    if (heads < 1 || hd < 1 || rk < 1) return RAD_E_SHAPE;
    int64_t x_rs = 0, x_hs = 0, p_rs = 0, p_hs = 0;
    if (!parse_head_mat(x, M_p, heads, hd, &x_rs, &x_hs)) return RAD_E_SHAPE;
    if (!parse_head_mat(part, M_p, rk, hd, &p_rs, &p_hs)) return RAD_E_SHAPE;
    if (u->rank != 2 || u->shape[0] != heads || u->shape[1] != rk || u->stride[1] < 1 ||
        u->stride[0] < rk * u->stride[1])
        return RAD_E_SHAPE;
    const int64_t total = M_p * rk * hd;
    REF_PAR_FOR(total * heads)
    for (int64_t idx = 0; idx < total; ++idx) {
        const int64_t m = idx / (rk * hd), rem = idx % (rk * hd);
        const int64_t k = rem / hd, d = rem % hd;
        float acc = 0.0f;
        for (int64_t j = 0; j < heads; ++j)
            acc += ldt(u, j * u->stride[0] + k * u->stride[1]) * ldt(x, m * x_rs + j * x_hs + d);
        stt(part, m * p_rs + k * p_hs + d, acc);
    }
    return RAD_OK;
}

int ref_vha_postmix_finish(const RadArgs* a, RadStream) {
    if (!have(a, 4)) return RAD_E_INVAL;
    const RadTensor *x = t_in(a, 0), *v = t_in(a, 1), *part = t_in(a, 2), *out = t_in(a, 3);
    if (x->data == out->data) return RAD_E_INVAL;
    if (!is_fdt(x->dtype) || v->dtype != x->dtype || out->dtype != x->dtype) return RAD_E_DTYPE;
    if (part->dtype != (uint32_t)RAD_F32) return RAD_E_DTYPE;
    const int64_t M_t = x->rank >= 2 ? x->shape[0] : 0, M_b = p_int(a, "M", M_t);
    const int64_t M_p = std::min(M_t, M_b);
    const int64_t heads = p_int(a, "heads", 0), hd = p_int(a, "head_dim", 0),
                  rk = p_int(a, "rank", 0);
    if (M_t <= 0 || M_b <= 0 || M_p <= 0) return RAD_E_SHAPE;
    if (heads < 1 || hd < 1 || rk < 1) return RAD_E_SHAPE;
    int64_t x_rs = 0, x_hs = 0, o_rs = 0, o_hs = 0, p_rs = 0, p_hs = 0;
    if (!parse_head_mat(x, M_p, heads, hd, &x_rs, &x_hs)) return RAD_E_SHAPE;
    if (!parse_head_mat(out, M_p, heads, hd, &o_rs, &o_hs)) return RAD_E_SHAPE;
    if (!parse_head_mat(part, M_p, rk, hd, &p_rs, &p_hs)) return RAD_E_SHAPE;
    if (v->rank != 2 || v->shape[0] != heads || v->shape[1] != rk || v->stride[1] < 1 ||
        v->stride[0] < rk * v->stride[1])
        return RAD_E_SHAPE;
    const int64_t v_rs = v->stride[0], v_ds = v->stride[1];
    const int64_t total = M_p * heads * hd;
    REF_PAR_FOR(total * rk)
    for (int64_t idx = 0; idx < total; ++idx) {
        const int64_t m = idx / (heads * hd), rem = idx % (heads * hd);
        const int64_t i = rem / hd, d = rem % hd;
        float acc = ldt(x, m * x_rs + i * x_hs + d);
        for (int64_t k = 0; k < rk; ++k)
            acc += ldt(v, i * v_rs + k * v_ds) * ldt(part, m * p_rs + k * p_hs + d);
        stt(out, m * o_rs + i * o_hs + d, acc);
    }
    return RAD_OK;
}

int ref_hca_compress(const RadArgs* a, RadStream) {
    const RadTensor* kg   = t_in(a, 0);
    const RadTensor* ape  = t_in(a, 1);
    const RadTensor* w    = t_in(a, 2);
    const RadTensor* page = t_in(a, 3);
    const RadTensor* pos  = t_in(a, 4);
    const RadTensor* out  = t_in(a, 5);
    if (!kg || !ape || !w || !pos || !out) return RAD_E_INVAL;
    if (!is_fdt(kg->dtype) || !is_fdt(ape->dtype) || !is_fdt(w->dtype) ||
        out->dtype != kg->dtype)
        return RAD_E_DTYPE;
    if (page && !is_idt(page->dtype)) return RAD_E_DTYPE;
    if (!is_idt(pos->dtype)) return RAD_E_DTYPE;

    const int64_t n       = p_int(a, "n", 0);
    const int64_t ratio   = p_int(a, "ratio", 0);
    const int64_t rot     = p_int(a, "rotary_dim", 0);
    const int64_t rot_off = p_int(a, "rotary_offset", 0);
    if (n < 1 || ratio < 1 || rot < 0 || (rot & 1) || rot_off < 0 || rot_off + rot > n)
        return RAD_E_SHAPE;
    if (p_int(a, "block_size", ratio) != ratio) return RAD_E_SHAPE;

    const float eps    = p_f32(a, "eps", 1e-6f);
    const float theta  = p_f32(a, "theta", 160000.0f);
    const float rscale = p_f32(a, "scale", 1.0f);
    if (!std::isfinite(eps) || eps < 0.0f || !std::isfinite(theta) || theta <= 0.0f ||
        !std::isfinite(rscale) || rscale <= 0.0f)
        return RAD_E_INVAL;

    const RadYarn yarn = rad_yarn_args(a);
    if (!rad_yarn_valid(yarn)) return RAD_E_INVAL;
    if (yarn.factor != 0.0f && (rot <= 0 || rscale != 1.0f)) return RAD_E_UNSUPPORTED;

    int64_t out_ps = 0;
    if (!parse_inner_contig(out, 1, n, &out_ps)) return RAD_E_SHAPE;
    const int64_t M_t = page ? numel(page) : out->shape[0];
    const int64_t M_b = p_int(a, "M", M_t);
    const int64_t M   = std::min(M_t, M_b);
    if (M_t <= 0 || M_b <= 0 || M <= 0) return RAD_E_SHAPE;
    if (page && numel(page) < M) return RAD_E_SHAPE;
    if (!page && out->shape[0] < M) return RAD_E_SHAPE;

    if (kg->rank != 2 || kg->shape[0] < M * ratio || kg->shape[1] != 2 * n ||
        kg->stride[1] != 1 || kg->stride[0] < 2 * n)
        return RAD_E_SHAPE;
    if (ape->rank != 2 || ape->shape[0] != ratio || ape->shape[1] != n ||
        ape->stride[1] != 1 || ape->stride[0] < n)
        return RAD_E_SHAPE;
    if (numel(w) < n) return RAD_E_SHAPE;
    if (pos->rank == 2) {
        if (pos->shape[0] < M || pos->shape[1] < 1 || pos->stride[1] != 1) return RAD_E_SHAPE;
    } else if (numel(pos) < M) {
        return RAD_E_SHAPE;
    }

    const int64_t half   = rot / 2;
    const int64_t kg_rs  = kg->stride[0];
    const int64_t ape_rs = ape->stride[0];
    const int64_t w_ds   = laststride(w);
    const int64_t out_pages = out->shape[0];

    std::vector<float> inv_freq((size_t)half);
    for (int64_t i = 0; i < half; ++i) {
        const float base = 1.0f / ref_pow(theta, (float)(2 * i) / (float)rot);
        inv_freq[(size_t)i] = yarn.frequency(base, (int)i);
    }

    REF_PAR_FOR(M * n * ratio)
    for (int64_t b = 0; b < M; ++b) {
        const int64_t orow = page ? ld_int(page->dtype, page->data, offlin(page, b)) : b;
        if (orow < 0 || orow >= out_pages) continue;

        std::vector<float> buf((size_t)n);
        double ss = 0.0;
        for (int64_t c = 0; c < n; ++c) {
            float mx = -std::numeric_limits<float>::infinity();
            for (int64_t j = 0; j < ratio; ++j) {
                const float g = ldt(kg, (b * ratio + j) * kg_rs + n + c) +
                                ldt(ape, j * ape_rs + c);
                if (g > mx) mx = g;
            }
            float num = 0.0f, den = 0.0f;
            for (int64_t j = 0; j < ratio; ++j) {
                const float g = ldt(kg, (b * ratio + j) * kg_rs + n + c) +
                                ldt(ape, j * ape_rs + c);
                const float ew = ref_exp(g - mx);
                den += ew;
                num += ew * ldt(kg, (b * ratio + j) * kg_rs + c);
            }
            const float pv = round_dt(kg->dtype, num / den);
            buf[(size_t)c] = pv;
            ss += (double)pv * (double)pv;
        }

        const float inv_rms = 1.0f / std::sqrt((float)(ss / (double)n) + eps);
        for (int64_t c = 0; c < n; ++c)
            buf[(size_t)c] = round_dt(out->dtype, buf[(size_t)c] * inv_rms * ldt(w, c * w_ds));

        const int64_t pv = (pos->rank == 2)
                               ? ld_int(pos->dtype, pos->data, b * pos->stride[0])
                               : ld_int(pos->dtype, pos->data, offlin(pos, b));
        const float p = (float)pv / rscale;
        for (int64_t i = 0; i < half; ++i) {
            const float ang = p * inv_freq[(size_t)i];
            const float cs  = ref_cos(ang) * yarn.magnitude;
            const float sn  = ref_sin(ang) * yarn.magnitude;
            const float x0  = buf[(size_t)(rot_off + 2 * i)];
            const float x1  = buf[(size_t)(rot_off + 2 * i + 1)];
            buf[(size_t)(rot_off + 2 * i)]     = x0 * cs - x1 * sn;
            buf[(size_t)(rot_off + 2 * i + 1)] = x0 * sn + x1 * cs;
        }

        const int64_t obase = orow * out_ps;
        for (int64_t c = 0; c < n; ++c)
            stt(out, obase + c, buf[(size_t)c]);
    }
    return RAD_OK;
}

/* `raw_used` (optional, the raw window group's seqused) says where the raw table starts: a
 * RAD_KV_WINDOW group's table is rebased at its first held block, and seqused counts the tokens
 * from there to the step's end (core/sched/batch.cpp), so sequence s's table starts at
 *     first = positions[cu[s]] + (cu[s+1] - cu[s]) - raw_used[s]
 * and raw token t sits at column (t - first) / block_size. Without it the table starts at 0.
 *
 * `anchor` (optional, 0 or 1): with 1 every row of sequence s sees the same keys, bounded by its
 * first row's position a (the anchor) below and its last row's position e above: the compressed
 * blocks j < (a + 1) / ratio and the raw tokens t with a - window < t <= e. A DSpark block reads
 * the window behind its anchor and the whole block, non-causal. `ratio` 0 has no compressed
 * entries, and then `comp_kv` and `comp_bt` (1, 2) may be absent. */
int ref_hca_attn(const RadArgs* a, RadStream) {
    if (!a || !a->t || a->n_t < 10) return RAD_E_INVAL;   /* raw_used (5) may be absent */
    const RadTensor* q         = t_in(a, 0);
    const RadTensor* comp_kv   = t_in(a, 1);
    const RadTensor* comp_bt   = t_in(a, 2);
    const RadTensor* raw_kv    = t_in(a, 3);
    const RadTensor* raw_bt    = t_in(a, 4);
    const RadTensor* raw_used  = t_in(a, 5);
    const RadTensor* positions = t_in(a, 6);
    const RadTensor* cu        = t_in(a, 7);
    const RadTensor* sinks     = t_in(a, 8);
    const RadTensor* out       = t_in(a, 9);
    const int64_t ratio = p_int(a, "ratio", 0);
    const int64_t anchor = p_int(a, "anchor", 0);
    if (!q || !raw_kv || !raw_bt || !positions || !cu || !sinks || !out) return RAD_E_INVAL;
    if (ratio > 0 && (!comp_kv || !comp_bt)) return RAD_E_INVAL;
    const bool comp = ratio > 0;

    if (!is_fdt(q->dtype) || (comp && comp_kv->dtype != q->dtype) || raw_kv->dtype != q->dtype ||
        out->dtype != q->dtype || !is_fdt(sinks->dtype))
        return RAD_E_DTYPE;
    if ((comp && !is_idt(comp_bt->dtype)) || !is_idt(raw_bt->dtype) ||
        !is_idt(positions->dtype) || !is_idt(cu->dtype) ||
        (raw_used && !is_idt(raw_used->dtype)))
        return RAD_E_DTYPE;

    const int64_t M_t   = q->rank >= 2 ? q->shape[0] : 0;
    const int64_t M_b   = p_int(a, "M", M_t);
    const int64_t M     = std::min(M_t, M_b);
    const int64_t heads = p_int(a, "heads", 0);
    const int64_t D     = p_int(a, "latent_dim", 0);
    const int64_t win   = p_int(a, "window", 0);
    const int64_t bs    = p_int(a, "block_size", 0);
    const float   scale = p_f32(a, "scale", 0.0f);
    if (M_t < 1 || M_b < 1 || M < 1) return RAD_E_SHAPE;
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
        raw_kv->shape[2] != bs || raw_kv->shape[3] < D ||
        raw_kv->stride[3] != 1 || raw_kv->stride[2] < D ||
        raw_kv->stride[0] < bs * raw_kv->stride[2])
        return RAD_E_SHAPE;
    const int64_t raw_pages = raw_kv->shape[0];
    const int64_t raw_ps    = raw_kv->stride[0];
    const int64_t raw_ts    = raw_kv->stride[2];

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
    const int64_t comp_blocks = comp ? comp_bt->shape[1] : 0;
    const int64_t cbt_rs = comp ? comp_bt->stride[0] : 0, cbt_cs = comp ? comp_bt->stride[1] : 0;
    const int64_t raw_blocks  = raw_bt->shape[1],  rbt_rs = raw_bt->stride[0],  rbt_cs = raw_bt->stride[1];

    if (positions->rank != 1 || numel(positions) < M) return RAD_E_SHAPE;
    if (numel(sinks) < heads) return RAD_E_SHAPE;
    if (raw_used && (raw_used->rank != 1 || numel(raw_used) < seqs)) return RAD_E_SHAPE;
    const int64_t sink_ds = laststride(sinks);

    /* Each sequence's first raw table position (0 without raw_used). */
    std::vector<int64_t> raw_first((size_t)seqs, 0);
    if (raw_used)
        for (int64_t s = 0; s < seqs; ++s) {
            const int64_t t0 = cu_at(cu, s), t1 = cu_at(cu, s + 1);
            if (t1 <= t0 || t0 >= M) continue;
            const int64_t p0 = ld_int(positions->dtype, positions->data, offlin(positions, t0));
            raw_first[(size_t)s] =
                p0 + (t1 - t0) - ld_int(raw_used->dtype, raw_used->data, offlin(raw_used, s));
        }

    REF_PAR_FOR(M * heads * D * 64)
    for (int64_t rh = 0; rh < M * heads; ++rh) {
        const int64_t r = rh / heads;
        const int64_t h = rh % heads;
        const int64_t obase = r * o_rs + h * o_hs;
        if (r < cu_at(cu, 0) || r >= cu_at(cu, seqs)) {
            for (int64_t d = 0; d < D; ++d) stt(out, obase + d, 0.0f);
            continue;
        }
        const int64_t s = seq_of(cu, seqs, r);

        auto pos_at = [&](int64_t row) {
            return ld_int(positions->dtype, positions->data, offlin(positions, row));
        };
        /* The lower bound's position (the anchor in block form) and the upper one's. */
        const int64_t pos   = anchor ? pos_at(cu_at(cu, s)) : pos_at(r);
        const int64_t end   = anchor ? pos_at(std::min<int64_t>(cu_at(cu, s + 1), M) - 1) : pos;
        const int64_t first = raw_first[(size_t)s];
        const int64_t n_c   = pos >= 0 && comp ? std::min<int64_t>((pos + 1) / ratio, comp_blocks) : 0;
        const int64_t w_lo  = pos >= 0 ? std::max<int64_t>({ 0, pos - win + 1, first }) : 0;
        const int64_t w_hi  = pos >= 0 ? std::min<int64_t>(end + 1, first + raw_blocks * bs) : 0;
        const int64_t qbase = r * q_rs + h * q_hs;

        std::vector<float> qv((size_t)D);
        for (int64_t d = 0; d < D; ++d) qv[(size_t)d] = ldt(q, qbase + d);

        std::vector<int64_t> kv_off;
        std::vector<float>   scores;
        kv_off.reserve((size_t)(n_c + std::max<int64_t>(0, w_hi - w_lo)));
        scores.reserve(kv_off.capacity());

        float mx = -std::numeric_limits<float>::infinity();
        for (int64_t j = 0; j < n_c; ++j) {
            const int64_t p = ld_int(comp_bt->dtype, comp_bt->data, s * cbt_rs + j * cbt_cs);
            if (p < 0 || p >= comp_pages) continue;
            const int64_t kb = p * comp_ps;
            float dot = 0.0f;
            for (int64_t d = 0; d < D; ++d) dot += qv[(size_t)d] * ldt(comp_kv, kb + d);
            const float sc = dot * scale;
            if (std::isnan(sc) || sc > mx) mx = sc;
            kv_off.push_back(kb);
            scores.push_back(sc);
        }
        const size_t n_comp_vis = kv_off.size();

        for (int64_t t = w_lo; t < w_hi; ++t) {
            const int64_t j = t - first;
            const int64_t p = ld_int(raw_bt->dtype, raw_bt->data, s * rbt_rs + (j / bs) * rbt_cs);
            if (p < 0 || p >= raw_pages) continue;
            const int64_t kb = p * raw_ps + (j % bs) * raw_ts;
            float dot = 0.0f;
            for (int64_t d = 0; d < D; ++d) dot += qv[(size_t)d] * ldt(raw_kv, kb + d);
            const float sc = dot * scale;
            if (std::isnan(sc) || sc > mx) mx = sc;
            kv_off.push_back(kb);
            scores.push_back(sc);
        }

        if (kv_off.empty()) {
            for (int64_t d = 0; d < D; ++d) stt(out, obase + d, 0.0f);
            continue;
        }

        const float sk = ldt(sinks, h * sink_ds);
        if (std::isnan(sk) || sk > mx) mx = sk;
        auto weight_of = [mx](float x) -> float {
            if (std::isnan(mx)) return mx;
            if (mx == -INFINITY) return 0.0f;
            if (std::isinf(mx)) return x == mx ? 1.0f : 0.0f;
            return ref_exp(x - mx);
        };
        float den = weight_of(sk);
        std::vector<float> acc((size_t)D, 0.0f);
        for (size_t k = 0; k < n_comp_vis; ++k) {
            const float w = weight_of(scores[k]);
            den += w;
            const int64_t kb = kv_off[k];
            for (int64_t d = 0; d < D; ++d) acc[(size_t)d] += w * ldt(comp_kv, kb + d);
        }
        for (size_t k = n_comp_vis; k < kv_off.size(); ++k) {
            const float w = weight_of(scores[k]);
            den += w;
            const int64_t kb = kv_off[k];
            for (int64_t d = 0; d < D; ++d) acc[(size_t)d] += w * ldt(raw_kv, kb + d);
        }
        const float inv_den = (den == 0.0f) ? 0.0f : 1.0f / den;
        for (int64_t d = 0; d < D; ++d)
            stt(out, obase + d, acc[(size_t)d] * inv_den);
    }
    return RAD_OK;
}
