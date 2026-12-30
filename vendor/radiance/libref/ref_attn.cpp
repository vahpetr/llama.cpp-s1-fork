/* ref_attn.cpp -- paged attention, dense attention, the KV write, and the two rotary forms.
 *
 * These ops are the easiest to get subtly wrong, so they favour legibility: the mask is an explicit
 * predicate per key, the softmax is two plain passes with the max subtracted, and nothing is fused.
 *
 * ============================== The paged layout ==============================
 *
 *     kv_cache[num_blocks, kv_heads, block_size, 2 * head_dim]      K then V inside a slot
 *
 * The layout every kernel must match (ref_ops.h; libr4d's `R4DArgs::kv`). A flat slot index s is
 * block = s / block_size, offset = s % block_size; `block_table[seq, i]` holds the block id of the
 * sequence's i-th block and `slot_mapping[token]` the flat slot a token's KV goes to.
 *
 * ============================== The mask ==============================
 *
 * `seqused[s]` is the sequence's total key count including this step's query tokens, so query row
 * i of a q_len-row step sits at absolute position seqused[s] - q_len + i. One kernel thus serves
 * decode (q_len 1), speculative verify (q_len <= 64) and prefill chunks (q_len in the thousands).
 *
 *   causal = 1   key j is visible when j <= pos
 *   causal = 0   key j is visible when j <  seqused[s]
 *   window > 0   causal: additionally pos - j < window; non-causal: |pos - j| < window, which is
 *                the two-sided reading libr4d's h128 kernel documents.
 */
#include "ref_common.h"
#include "rad_yarn.h"
#include "ref_ops.h"
#include "rad_umt5_attention.h"
#include "rad_kv_i4r.h"

#include <algorithm>
#include <cstring>
#include <vector>

using namespace ref;

namespace {

/* The largest head this reference accumulates in one stack frame. The widest in use is an image
 * VAE's single-head mid-block attention at 1152 (Qwen-Image 2.1); above 2048 the op returns
 * RAD_E_UNSUPPORTED instead of overflowing the frame. */
enum { REF_HD_MAX = 2048 };

struct KVView {
    const RadTensor* t;
    int64_t sb, sh, so, sd;   /* strides: block, kv head, slot offset, element */
    int64_t head_dim;
};

static inline KVView kv_view(const RadTensor* c, int64_t head_dim, int64_t block_size,
                             int64_t kv_heads) {
    KVView v{};
    v.t = c;
    v.head_dim = head_dim;
    if (c->rank == 4) {
        v.sb = c->stride[0]; v.sh = c->stride[1]; v.so = c->stride[2]; v.sd = c->stride[3];
    } else {
        v.sd = 1;
        v.so = 2 * head_dim;
        v.sh = block_size * v.so;
        v.sb = kv_heads * v.sh;
    }
    return v;
}

/* Cache element loaders with the dtype resolved once per launch: the same floats as ldt, and the
 * per-element switch out of the inner loops. */
template <uint32_t DT> struct KvFix {
    float operator()(const void* p, int64_t i) const { return Cvt<DT>::ld(p, i); }
};
struct KvDyn  {
    uint32_t dt;
    float operator()(const void* p, int64_t i) const { return ld_dt(dt, p, i); }
};

/* The int8 cache (abi/rad_builder.h): a token's row in a head is head_dim K codes, head_dim V
 * codes and the two f16 scales, K's then V's. `row` is the row's byte offset in the cache; `half`
 * 0 reads K's scale, 1 V's. A value is its code times its scale. */
static inline float kv_i8_scale(const void* cache, int64_t row, int64_t head_dim, int half) {
    uint16_t h;
    std::memcpy(&h, (const uint8_t*)cache + row + 2 * head_dim + 2 * half, sizeof h);
    return f16_to_f32(h);
}

/* One head's K or V into its row of the int8 cache: the scale is the head's absmax / 127 rounded
 * to f16 (clamped at 515 so 127 times it stays an f16), the codes round(x / scale) against the
 * rounded scale, clamped to +-127. An all-zero head stores scale 0 and codes 0. */
static inline void kv_i8_put(void* cache, int64_t row, int64_t head_dim, int half,
                             const RadTensor* x, int64_t xb, int64_t x_ds) {
    float am = 0.0f;
    for (int64_t d = 0; d < head_dim; ++d) am = std::fmax(am, std::fabs(ldt(x, xb + d * x_ds)));
    const uint16_t h = f32_to_f16(std::fmin(am / 127.0f, 515.0f));
    const float sc = f16_to_f32(h);
    int8_t* const c = (int8_t*)cache + row + half * head_dim;
    for (int64_t d = 0; d < head_dim; ++d) {
        const float r = sc > 0.0f ? std::nearbyint(ldt(x, xb + d * x_ds) / sc) : 0.0f;
        c[d] = std::isnan(r) ? (int8_t)0 : (int8_t)std::fmin(std::fmax(r, -127.0f), 127.0f);
    }
    std::memcpy((uint8_t*)cache + row + 2 * head_dim + 2 * half, &h, sizeof h);
}

/* The rotated int4 / int6 caches (abi/rad_kv_i4r.h, `bits` 4 or 6): one head's K (half 0) or V
 * (half 1), read from `x` in the model's basis, rotated and quantised into its row
 * (rad_kvr_row_bytes at byte `row`). */
static inline void kv_i4r_put(void* cache, int64_t row, int64_t head_dim, int bits, int half,
                              const RadTensor* x, int64_t xb, int64_t x_ds) {
    float v[RAD_KV_I4R_MAX_HD];
    for (int64_t d = 0; d < head_dim; ++d) v[d] = ldt(x, xb + d * x_ds);
    rad_kvr_put((uint8_t*)cache + row, (int)head_dim, bits, half, v);
}
/* An i4r / i6r cache operand: dense rows of rad_kvr_row_bytes at a width the format defines. */
static inline bool kv_i4r_shape(const RadTensor* kv, int64_t head_dim, int bits) {
    return kv->rank == 4 && kv->shape[3] == rad_kvr_row_bytes(head_dim, bits) &&
           kv->stride[3] == 1 && rad_kv_i4r_hd_ok(head_dim);
}

struct HeadStrides {
    int64_t rs, hs, ds;
};

static inline HeadStrides head_strides(const RadTensor* t, int64_t n_heads, int64_t head_dim) {
    const int64_t ds = t->rank >= 2 ? t->stride[t->rank - 1] : 1;
    const int64_t hs = t->rank >= 3 ? t->stride[t->rank - 2] : head_dim * ds;
    return { row_stride(t, n_heads * head_dim), hs, ds };
}

static inline void seq_of_tok(const RadTensor* cus, int64_t n_seq, int64_t q_len, int64_t tok,
                              int64_t* s, int64_t* qlen, int64_t* i) {
    if (cus) {
        *s = seq_of(cus, n_seq, tok);
        *qlen = cu_at(cus, *s + 1) - cu_at(cus, *s);
        *i = tok - cu_at(cus, *s);
    } else {
        *s = tok / q_len;
        *qlen = q_len;
        *i = tok - *s * q_len;
    }
}

static inline void attn_store_zero(const RadTensor* o, int64_t ob, int64_t o_ds, int64_t head_dim) {
    for (int64_t d = 0; d < head_dim; ++d) stt(o, ob + d * o_ds, 0.0f);
}

static inline void attn_store_norm(const RadTensor* o, int64_t ob, int64_t o_ds, const float* acc,
                                   int64_t head_dim, float sum) {
    const float inv = (sum == 0.0f) ? 0.0f : 1.0f / sum;
    for (int64_t d = 0; d < head_dim; ++d) stt(o, ob + d * o_ds, acc[d] * inv);
}

template <class Kl, class KeyAt, class MulOf>
static inline void paged_v_accum_store(const RadTensor* kv, const KVView& kvv, Kl kl, KeyAt key_at,
                                       MulOf mul_of, const float* sc, int64_t jend, float mx,
                                       bool has_sink, float sink_val, int64_t head_dim,
                                       const RadTensor* o, int64_t ob, int64_t o_ds) {
    float acc[REF_HD_MAX];
    for (int64_t d = 0; d < head_dim; ++d) acc[d] = 0.0f;
    float sum = 0.0f;
    for (int64_t j = 0; j < jend; ++j) {
        const int64_t kb = key_at(j);
        if (kb < 0) continue;
        const float w = ref_exp(sc[j] - mx);
        sum += w;
        const int64_t vb = kb + head_dim * kvv.sd;
        const float vm = mul_of(kb, 1);
        for (int64_t d = 0; d < head_dim; ++d)
            acc[d] += w * (kl(kv->data, vb + d * kvv.sd) * vm);
    }
    if (has_sink) sum += ref_exp(sink_val - mx);
    attn_store_norm(o, ob, o_ds, acc, head_dim, sum);
}

template <class ScoreFn>
static inline void attn_dense_row(const RadTensor* v, const RadTensor* o, const HeadStrides& ks,
                                  const HeadStrides& vs, const HeadStrides& os, int64_t ob,
                                  int64_t kh, int64_t jbeg, int64_t jend, int64_t head_dim,
                                  ScoreFn score_of) {
    float mx = -INFINITY;
    for (int64_t j = jbeg; j < jend; ++j) {
        const float sj = score_of(j, j * ks.rs + kh * ks.hs);
        if (sj > mx) mx = sj;
    }
    if (mx == -INFINITY) {
        attn_store_zero(o, ob, os.ds, head_dim);
        return;
    }
    float acc[REF_HD_MAX];
    for (int64_t d = 0; d < head_dim; ++d) acc[d] = 0.0f;
    float sum = 0.0f;
    for (int64_t j = jbeg; j < jend; ++j) {
        const int64_t kb = j * ks.rs + kh * ks.hs, vb = j * vs.rs + kh * vs.hs;
        const float w = ref_exp(score_of(j, kb) - mx);
        sum += w;
        for (int64_t d = 0; d < head_dim; ++d) acc[d] += w * ldt(v, vb + d * vs.ds);
    }
    attn_store_norm(o, ob, os.ds, acc, head_dim, sum);
}

static inline void kv_put_head(const RadTensor* dst, const KVView& v, int64_t cb,
                               const RadTensor* k, int64_t kx, int64_t k_ds,
                               const RadTensor* v_in, int64_t vx, int64_t v_ds,
                               int64_t head_dim, int rbits, bool i8, float ks, float vs) {
    if (rbits) {
        kv_i4r_put(dst->data, cb, head_dim, rbits, 0, k, kx, k_ds);
        kv_i4r_put(dst->data, cb, head_dim, rbits, 1, v_in, vx, v_ds);
    } else if (i8) {
        kv_i8_put(dst->data, cb, head_dim, 0, k, kx, k_ds);
        kv_i8_put(dst->data, cb, head_dim, 1, v_in, vx, v_ds);
    } else {
        for (int64_t d = 0; d < head_dim; ++d) {
            stt(dst, cb + d * v.sd, ldt(k, kx + d * k_ds) * ks);
            stt(dst, cb + (head_dim + d) * v.sd, ldt(v_in, vx + d * v_ds) * vs);
        }
    }
}

/* Rotated int8 latent row (rope_dim > 0): [L int8 codes][L/128 f32 scales][R bf16 rope],
 * matching libgeneric/gen_model_kv_rope.hip's kv_row_i8_store. */
static inline void kv_row_i8_put(uint8_t* dst, const RadTensor* k, int64_t kx, int64_t k_ds,
                                 const RadTensor* v, int64_t vx, int64_t v_ds,
                                 int64_t head_dim, int64_t L, int64_t R) {
    constexpr int64_t kBlk = 128;
    auto col_f = [&](int64_t c) -> float {
        return c < head_dim ? ldt(k, kx + c * k_ds) : ldt(v, vx + (c - head_dim) * v_ds);
    };
    uint8_t* codes = dst;
    uint8_t* scales = dst + L;
    uint8_t* rope = dst + L + 4 * (L / kBlk);
    for (int64_t b = 0; b < L / kBlk; ++b) {
        float x[kBlk];
        for (int64_t i = 0; i < kBlk; ++i) x[i] = col_f(b * kBlk + i);
        fwht(x, kBlk);
        float m = 0.0f;
        for (int64_t i = 0; i < kBlk; ++i) m = std::fmax(m, std::fabs(x[i]));
        const float qsc = m * (1.0f / 127.0f);
        const float inv = (m > 0.0f && std::isfinite(m) && qsc > 0.0f) ? (1.0f / qsc) : 0.0f;
        const bool live = std::isfinite(inv) && inv > 0.0f;
        const float sc = live ? qsc * kRowRotScale : 1.0f;
        std::memcpy(scales + 4 * b, &sc, 4);
        for (int64_t i = 0; i < kBlk; ++i) {
            const float qv = live ? x[i] * inv : 0.0f;
            const int q = (live && !std::isnan(qv))
                              ? (int)std::rintf(std::fminf(std::fmaxf(qv, -127.0f), 127.0f))
                              : 0;
            codes[b * kBlk + i] = (uint8_t)(int8_t)q;
        }
    }
    for (int64_t i = 0; i < R; ++i) {
        const uint16_t bf = rad_f32_to_bf16(col_f(L + i));
        std::memcpy(rope + 2 * i, &bf, 2);
    }
}

}  /* namespace */

/* ------------------------------------------------------------------ attn_paged */
/* attn_paged, and attn_paged_sink with `sinks` (one logit a query head, beside the keys in the
 * softmax's denominator and nowhere else): out at operand `oi`. */
/* attn_paged_tree's ninth operand, `spec_parent` (RadBatch::spec_parent, rad_drafter_tree), is
 * read here too: a row whose entry is -2 is an ordinary causal row; any other row is a node of its
 * sequence's verify block, whose entry is its parent's row within the sequence's rows (-1 for the
 * root, the block's first row). Inside the block such a row sees itself and its ancestors only,
 * and its window is measured from the block's first position plus its depth -- the position its
 * token has if its path is committed -- rather than from its row. */
static int attn_paged_impl(const RadArgs* a, const RadTensor* sinks, int oi,
                           bool shared_anchor_window) {
    if (!a || !a->t || a->n_t < oi + 1) return RAD_E_INVAL;
    const RadTensor *q = &a->t[0], *kv = &a->t[1], *bt = &a->t[2], *su = &a->t[3], *o = &a->t[oi];
    const RadTensor* kdes = t_in(a, 4);
    const RadTensor* vdes = t_in(a, 5);
    const RadTensor* cus  = t_in(a, 6);
    /* The tree operand sits where attn_paged_sink keeps its output; a sinked call has none. */
    const RadTensor* tpar = !sinks && a->n_t > 8 ? t_in(a, 8) : nullptr;
    if (!q->data || !kv->data || !bt->data || !su->data || !o->data) return RAD_E_INVAL;
    if (sinks && !sinks->data) return RAD_E_INVAL;

    const int64_t head_dim   = p_int(a, "head_dim", q->rank >= 3 ? q->shape[q->rank - 1] : 0);
    const int64_t gqa        = p_int(a, "gqa", 1);
    /* `block_size` is RAD_DERIVED here (docs/OPS.md), so a call resolved to ref's row may arrive
     * without it. Read it off the cache tensor, and cross-check below when the caller names one. */
    const int64_t block_size = p_int(a, "block_size", kv->rank == 4 ? kv->shape[2] : 0);
    const int     causal     = (int)p_int(a, "causal", 1);
    const int64_t window     = p_int(a, "window", 0);
    if (head_dim <= 0 || gqa <= 0 || block_size <= 0 ||
        (shared_anchor_window && window <= 0)) return RAD_E_SHAPE;
    if (head_dim > REF_HD_MAX) return RAD_E_UNSUPPORTED;
    /* A cache whose rows carry their own scales (int8, the rotated int4 / int6) is named by
     * `kv_dtype` and read at its own row width; a tensor of another dtype under that name is not
     * the cache the caller declared, and read as one it answers a different question. */
    const uint32_t kv_named = rad_dtype_parse(p_str(a, "kv_dtype", nullptr));
    if ((kv_named == (uint32_t)RAD_I8 || kv_named == (uint32_t)RAD_I4R ||
         kv_named == (uint32_t)RAD_I6R) && kv->dtype != kv_named)
        return RAD_E_DTYPE;

    const int64_t kv_heads = kv->rank == 4 ? kv->shape[1] : 0;
    if (kv_heads <= 0) return RAD_E_SHAPE;
    const int64_t q_heads = gqa * kv_heads;
    /* gqa and the cache's head count fix the query head count; a rank-3 query that disagrees would
     * stride through the wrong rows. */
    if (q->rank >= 3 && q->shape[q->rank - 2] != q_heads) return RAD_E_SHAPE;
    if (sinks && numel(sinks) != q_heads) return RAD_E_SHAPE;
    const int64_t n_seq   = numel(su);
    const int64_t rows    = numel(q) / (q_heads * head_dim);
    if (n_seq <= 0 || rows <= 0) return RAD_E_SHAPE;
    /* Ragged batches. cu_seqlens is optional; absent, every sequence has the same query length.
     * Present, it is [n_seq + 1] with cu[0] == 0 and cu[n_seq] == rows, and sequence s owns query
     * rows [cu[s], cu[s+1]). Serving mixes a prefill chunk with decode rows in one step, so ragged
     * is the ordinary case. */
    if (!cus && rows % n_seq != 0) return RAD_E_SHAPE;
    if (cus) {
        if (numel(cus) != n_seq + 1) return RAD_E_SHAPE;
        for (int64_t s = 0; s < n_seq; ++s) {
            const int64_t b0 = cu_at(cus, s), b1 = cu_at(cus, s + 1);
            if (b0 < 0 || b1 < b0 || b1 > rows) return RAD_E_SHAPE;
        }
    }
    const int64_t q_len = cus ? 0 : rows / n_seq;
    if (tpar) {
        if (numel(tpar) < rows) return RAD_E_SHAPE;
        for (int64_t s = 0; s < n_seq; ++s) {
            const int64_t b0 = cus ? cu_at(cus, s) : s * q_len;
            const int64_t b1 = cus ? cu_at(cus, s + 1) : b0 + q_len;
            for (int64_t i = 64; b0 + i < b1; ++i)
                if (ld_int(tpar->dtype, tpar->data, offlin(tpar, b0 + i)) != -2)
                    return RAD_E_UNSUPPORTED;
        }
    }
    if (numel(o) < rows * q_heads * head_dim) return RAD_E_SHAPE;
    if (kv->rank == 4 && kv->shape[2] != block_size) return RAD_E_SHAPE;
    /* The rotated int4 / int6 caches: dense rows of rad_kvr_row_bytes, each key's scales in its own
     * row, no descales; the query is rotated once and the output un-rotated once
     * (abi/rad_kv_i4r.h). */
    const int rbits = rad_kvr_bits(kv->dtype);
    const bool i4r = rbits != 0;
    if (i4r && !kv_i4r_shape(kv, head_dim, rbits)) return RAD_E_SHAPE;
    if (!i4r && kv->rank == 4 && kv->shape[3] < 2 * head_dim) return RAD_E_SHAPE;
    /* The int8 cache: dense rows of 2 * head_dim + 4 bytes, each key's scales in its own row, and
     * no descales. */
    const bool i8 = kv->dtype == RAD_I8;
    if (i8 && (kv->rank != 4 || kv->shape[3] != 2 * head_dim + 4 || kv->stride[3] != 1))
        return RAD_E_SHAPE;

    const int64_t max_blocks = bt->rank >= 2 ? bt->shape[bt->rank - 1] : numel(bt) / n_seq;
    if (bt->rank >= 2 && bt->shape[0] < n_seq) return RAD_E_SHAPE;
    const int64_t bt_rs = bt->rank >= 2 ? bt->stride[bt->rank - 2] : max_blocks;
    const int64_t bt_cs = bt->rank >= 2 ? bt->stride[bt->rank - 1] : 1;
    const int64_t n_blocks = kv->rank == 4 ? kv->shape[0] : 0;
    const KVView kvv = kv_view(kv, head_dim, block_size, kv_heads);

    /* Row strides of q and out read as [rows, q_heads, head_dim], at whatever rank they arrived. */
    const HeadStrides qs = head_strides(q, q_heads, head_dim);
    const HeadStrides os = head_strides(o, q_heads, head_dim);

    const float scale = p_f32(a, "scale", 1.0f / std::sqrt((float)head_dim));
    const int64_t total = rows * q_heads;
    const int64_t jcap = max_blocks * block_size;

    /* Every (query row, head) is one output row, computed as below in a fixed order: per visible
     * key, dot = sum over d of q[d] * (k[d] * k_descale), score = dot * scale; then the max over
     * the scores in key order; then sum and acc[d] accumulate exp(score - max) and exp(...) *
     * (v[d] * v_descale) in key order. At the int8 cache k[d] and v[d] are codes and the key's
     * own K and V scales stand where the descales do. The query row is widened once, each score
     * is kept for the second pass instead of recomputed, and four keys' dot chains run side by
     * side; none of that changes a value. */
    REF_PAR_REGION(total * head_dim * 64)
    {
        float* const sc = ws_get((size_t)std::max<int64_t>(jcap, 1));
        REF_FOR_DYN
        for (int64_t idx = 0; idx < total; ++idx) {
            auto unit = [&](auto kl) {
                const int64_t h   = idx % q_heads;
                const int64_t tok = idx / q_heads;          /* the dense query row */
                /* The owning sequence and the row's index within its query. */
                int64_t s = 0, qlen = 0, i = 0;
                seq_of_tok(cus, n_seq, q_len, tok, &s, &qlen, &i);
                if (qlen <= 0 || i < 0 || i >= qlen) return;
                const int64_t kh = h / gqa;

                const int64_t ctx = ld_int(su->dtype, su->data, offlin(su, s));
                const int64_t pos = ctx - qlen + i;
                const int64_t qb  = tok * qs.rs + h * qs.hs;
                const int64_t ob  = tok * os.rs + h * os.hs;

                /* A tree row: its ancestors inside the block (a bit per row) and its depth. */
                const int64_t base = ctx - qlen;
                bool tree = false;
                uint64_t tmask = 0;
                int64_t tdep = 0;
                if (tpar) {
                    const int64_t first = tok - i;
                    int64_t pj = ld_int(tpar->dtype, tpar->data, offlin(tpar, tok));
                    if (pj != -2 && i < 64) {
                        tree  = true;
                        tmask = 1ull << i;
                        for (int64_t at = i; pj >= 0 && pj < at; ) {
                            tmask |= 1ull << pj;
                            ++tdep;
                            at = pj;
                            pj = ld_int(tpar->dtype, tpar->data, offlin(tpar, first + pj));
                        }
                    }
                }
                const int64_t wpos = tree ? base + tdep : pos;

                const float kds = i8 ? 1.0f : kdes ? ldt(kdes, s * kv_heads + kh) : 1.0f;
                const float vds = i8 ? 1.0f : vdes ? ldt(vdes, s * kv_heads + kh) : 1.0f;
                /* A key's K (half 0) or V (half 1) multiplier. */
                auto mul_of = [&](int64_t kb, int half) -> float {
                    return i8 ? kv_i8_scale(kv->data, kb, head_dim, half) : half ? vds : kds;
                };

                /* Keys past the block table's width are never read. */
                const int64_t jend = std::min(ctx, jcap);
                /* Key j's slot in the cache, or -1 when the mask hides it or its block is
                 * unmapped. */
                auto key_at = [&](int64_t j) -> int64_t {
                    const int64_t mask_pos = shared_anchor_window ? base : pos;
                    if (causal && j > mask_pos) return -1;
                    if (tree && j >= base && !((tmask >> (j - base)) & 1)) return -1;
                    if (window > 0) {
                        const int64_t d = (shared_anchor_window ? base : wpos) - j;
                        if (shared_anchor_window) {
                            if (d >= window) return -1;
                        } else if (causal ? (d >= window) : (d >= window || d <= -window)) {
                            return -1;
                        }
                    }
                    const int64_t blk =
                        ld_int(bt->dtype, bt->data, s * bt_rs + (j / block_size) * bt_cs);
                    return (blk < 0 || (n_blocks > 0 && blk >= n_blocks))
                               ? -1
                               : blk * kvv.sb + kh * kvv.sh + (j % block_size) * kvv.so;
                };

                float qf[REF_HD_MAX];
                for (int64_t d = 0; d < head_dim; ++d) qf[d] = ldt(q, qb + d * qs.ds);

                /* The rotated int4 cache: the query rotated once, each key's K and V read as their
                 * levels in the rotated basis, the same two passes, the output un-rotated once. */
                if (i4r) {
                    const int n = (int)head_dim;
                    const uint8_t* const cb = (const uint8_t*)kv->data;
                    const int rm = rad_kv_i4r_rot_mask();   /* the ablation switch */
                    if (rm & RAD_KV_I4R_ROT_K) rad_kv_i4r_fwd(qf, n);
                    float mx4 = -INFINITY;
                    for (int64_t j = 0; j < jend; ++j) {
                        const int64_t kb = key_at(j);
                        if (kb < 0) continue;
                        const uint8_t* row = cb + kb;
                        const float ks = rad_kvr_scale(row, n, rbits, 0);
                        float dot = 0.0f;
                        for (int d = 0; d < n; ++d)
                            dot += qf[d] * rad_kvr_level(rad_kvr_code(row, n, rbits, 0, d), ks);
                        const float sj = dot * scale;
                        sc[j] = sj;
                        if (sj > mx4) mx4 = sj;
                    }
                    if (mx4 == -INFINITY) {
                        attn_store_zero(o, ob, os.ds, head_dim);
                        return;
                    }
                    const float sk4 = sinks ? ldt(sinks, h) : -INFINITY;
                    if (sinks && sk4 > mx4) mx4 = sk4;
                    float acc4[RAD_KV_I4R_MAX_HD];
                    for (int d = 0; d < n; ++d) acc4[d] = 0.0f;
                    float sum4 = 0.0f;
                    for (int64_t j = 0; j < jend; ++j) {
                        const int64_t kb = key_at(j);
                        if (kb < 0) continue;
                        const float w = ref_exp(sc[j] - mx4);
                        sum4 += w;
                        const uint8_t* row = cb + kb;
                        const float vs = rad_kvr_scale(row, n, rbits, 1);
                        for (int d = 0; d < n; ++d)
                            acc4[d] += w * rad_kvr_level(rad_kvr_code(row, n, rbits, 1, d), vs);
                    }
                    if (sinks) sum4 += ref_exp(sk4 - mx4);
                    const float inv4 = sum4 > 0.0f ? 1.0f / sum4 : 0.0f;
                    for (int d = 0; d < n; ++d) acc4[d] = acc4[d] * inv4;
                    if (rm & RAD_KV_I4R_ROT_V) rad_kv_i4r_inv(acc4, n);
                    for (int d = 0; d < n; ++d) stt(o, ob + d * os.ds, acc4[d]);
                    return;
                }

                /* Pass one: every visible key's score, four keys at a time, and the maximum. */
                float mx = -INFINITY;
                for (int64_t j0 = 0; j0 < jend; j0 += 4) {
                    int64_t kb[4];
                    float dot[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                    float km[4]  = { kds, kds, kds, kds };
                    const int nk = (int)std::min<int64_t>(4, jend - j0);
                    for (int u = 0; u < 4; ++u) kb[u] = u < nk ? key_at(j0 + u) : -1;
                    if (i8)
                        for (int u = 0; u < nk; ++u) if (kb[u] >= 0) km[u] = mul_of(kb[u], 0);
                    if (kb[0] >= 0 && kb[1] >= 0 && kb[2] >= 0 && kb[3] >= 0) {
                        for (int64_t d = 0; d < head_dim; ++d) {
                            const float qd = qf[d];
                            dot[0] += qd * (kl(kv->data, kb[0] + d * kvv.sd) * km[0]);
                            dot[1] += qd * (kl(kv->data, kb[1] + d * kvv.sd) * km[1]);
                            dot[2] += qd * (kl(kv->data, kb[2] + d * kvv.sd) * km[2]);
                            dot[3] += qd * (kl(kv->data, kb[3] + d * kvv.sd) * km[3]);
                        }
                    } else {
                        for (int u = 0; u < nk; ++u) {
                            if (kb[u] < 0) continue;
                            for (int64_t d = 0; d < head_dim; ++d)
                                dot[u] += qf[d] * (kl(kv->data, kb[u] + d * kvv.sd) * km[u]);
                        }
                    }
                    for (int u = 0; u < nk; ++u) {
                        if (kb[u] < 0) continue;
                        const float sj = dot[u] * scale;
                        sc[j0 + u] = sj;
                        if (sj > mx) mx = sj;
                    }
                }

                /* No visible key (an empty sliding window) gives a zero row, not NaN, matching
                 * every kernel in the project. */
                if (mx == -INFINITY) {
                    attn_store_zero(o, ob, os.ds, head_dim);
                    return;
                }

                /* A sink is one more logit in the softmax with no value: the maximum takes it,
                 * the sum adds it last, and the output stays the keys' weighted values. */
                const float sk = sinks ? ldt(sinks, h) : -INFINITY;
                if (sinks && sk > mx) mx = sk;

                /* Pass two: exponentiate and accumulate in ascending key order. */
                paged_v_accum_store(kv, kvv, kl, key_at, mul_of, sc, jend, mx, sinks != nullptr,
                                    sk, head_dim, o, ob, os.ds);
            };
            switch (kv->dtype) {
                case RAD_F32:    unit(KvFix<RAD_F32>{}); break;
                case RAD_BF16:   unit(KvFix<RAD_BF16>{}); break;
                case RAD_I8:     unit(KvFix<RAD_I8>{}); break;
                default:         unit(KvDyn{ kv->dtype }); break;
            }
        }
    }
    return RAD_OK;
}

int ref_attn_paged(const RadArgs* a, RadStream) { return attn_paged_impl(a, nullptr, 7, false); }

int ref_attn_paged_anchor_window(const RadArgs* a, RadStream) {
    if (!a || a->n_t < 8) return RAD_E_INVAL;
    if (a->n_t > 8 && t_in(a, 8)) return RAD_E_UNSUPPORTED;
    return attn_paged_impl(a, nullptr, 7, true);
}

int ref_attn_paged_sink(const RadArgs* a, RadStream) {
    if (a->n_t < 9 || !a->t[7].data) return RAD_E_INVAL;
    return attn_paged_impl(a, &a->t[7], 8, false);
}

/* ------------------------------------------------------------------ attn_paged_rel */
/* Inkling 2's attention: attn_paged with a relative-position bias on the scores and one sink logit
 * per query row and head. Operands: attn_paged's (q, kv_cache, block_table, seqused, the optional
 * descales and cu_seqlens), then r [M, n_head, d_rel], rel_proj [d_rel, extent] and sinks
 * [M, n_head], then out.
 *
 *   d      = pos_i - pos_j, the distance of key j from query row i (pos as attn_paged numbers them)
 *   bias   = sum_c r[i,h,c] * rel_proj[c, d]   for 0 <= d < extent, else 0
 *   logit  = scale * (q . k) + bias            the bias is not scaled
 *   out    = sum_j exp(logit_j) v_j / (exp(sink) + sum_j exp(logit_j))
 *
 * Visibility is attn_paged's; a row with no visible key is zero, sink or not. The bias is a
 * function of the distance alone, so libr4d computes it in its kernel rather than from a
 * [M, n_head, extent] table; a non-causal key ahead of its row (d < 0) takes no bias. */
namespace {
enum { REF_DREL_MAX = 256 };
}

int ref_attn_paged_rel(const RadArgs* a, RadStream) {
    if (a->n_t < 11) return RAD_E_INVAL;
    const RadTensor *q = &a->t[0], *kv = &a->t[1], *bt = &a->t[2], *su = &a->t[3];
    const RadTensor *rr = &a->t[7], *rp = &a->t[8], *sk = &a->t[9], *o = &a->t[10];
    const RadTensor* kdes = t_in(a, 4);
    const RadTensor* vdes = t_in(a, 5);
    const RadTensor* cus  = t_in(a, 6);
    if (!q->data || !kv->data || !bt->data || !su->data || !rr->data || !rp->data || !sk->data ||
        !o->data) return RAD_E_INVAL;

    const int64_t head_dim   = p_int(a, "head_dim", q->rank >= 3 ? q->shape[q->rank - 1] : 0);
    const int64_t gqa        = p_int(a, "gqa", 1);
    const int64_t block_size = p_int(a, "block_size", kv->rank == 4 ? kv->shape[2] : 0);
    const int     causal     = (int)p_int(a, "causal", 1);
    const int64_t window     = p_int(a, "window", 0);
    const int64_t d_rel      = p_int(a, "d_rel", 0);
    const int64_t extent     = p_int(a, "extent", 0);
    if (head_dim <= 0 || gqa <= 0 || block_size <= 0 || window < 0 || d_rel <= 0 || extent <= 0)
        return RAD_E_SHAPE;
    if (head_dim > REF_HD_MAX || d_rel > REF_DREL_MAX) return RAD_E_UNSUPPORTED;

    const int64_t kv_heads = kv->rank == 4 ? kv->shape[1] : 0;
    if (kv_heads <= 0) return RAD_E_SHAPE;
    const int64_t q_heads = gqa * kv_heads;
    if (q->rank >= 3 && q->shape[q->rank - 2] != q_heads) return RAD_E_SHAPE;
    const int64_t n_seq = numel(su);
    const int64_t rows  = numel(q) / (q_heads * head_dim);
    if (n_seq <= 0 || rows <= 0) return RAD_E_SHAPE;
    if (!cus && rows % n_seq != 0) return RAD_E_SHAPE;
    if (cus) {
        if (numel(cus) != n_seq + 1) return RAD_E_SHAPE;
        for (int64_t s = 0; s < n_seq; ++s) {
            const int64_t b0 = cu_at(cus, s), b1 = cu_at(cus, s + 1);
            if (b0 < 0 || b1 < b0 || b1 > rows) return RAD_E_SHAPE;
        }
    }
    const int64_t q_len = cus ? 0 : rows / n_seq;
    if (numel(o) < rows * q_heads * head_dim) return RAD_E_SHAPE;
    /* The bias operands: r at attn_paged's q pitch, rel_proj a [d_rel, extent] matrix, sinks one
     * per row and head with a row pitch of their own. */
    if (numel(rr) < rows * q_heads * d_rel || rr->rank < 2) return RAD_E_SHAPE;
    if (rp->rank != 2 || rp->shape[0] != d_rel || rp->shape[1] != extent) return RAD_E_SHAPE;
    if (sk->rank < 2 || numel(sk) < rows * q_heads) return RAD_E_SHAPE;
    if (kv->rank == 4 && kv->shape[2] != block_size) return RAD_E_SHAPE;
    if (kv->rank == 4 && kv->shape[3] < 2 * head_dim) return RAD_E_SHAPE;
    const bool i8 = kv->dtype == RAD_I8;
    if (i8 && (kv->rank != 4 || kv->shape[3] != 2 * head_dim + 4 || kv->stride[3] != 1))
        return RAD_E_SHAPE;

    const int64_t max_blocks = bt->rank >= 2 ? bt->shape[bt->rank - 1] : numel(bt) / n_seq;
    if (bt->rank >= 2 && bt->shape[0] < n_seq) return RAD_E_SHAPE;
    const int64_t bt_rs = bt->rank >= 2 ? bt->stride[bt->rank - 2] : max_blocks;
    const int64_t bt_cs = bt->rank >= 2 ? bt->stride[bt->rank - 1] : 1;
    const int64_t n_blocks = kv->rank == 4 ? kv->shape[0] : 0;
    const KVView kvv = kv_view(kv, head_dim, block_size, kv_heads);

    const HeadStrides qs = head_strides(q, q_heads, head_dim);
    const HeadStrides os = head_strides(o, q_heads, head_dim);
    /* r reads as [rows, q_heads, d_rel] at its own pitch: a column slice of a wider row is fine. */
    const HeadStrides rs = head_strides(rr, q_heads, d_rel);
    const int64_t s_hs = sk->stride[sk->rank - 1];
    const int64_t s_rs = row_stride(sk, q_heads);
    const int64_t rp_c = rp->stride[0], rp_d = rp->stride[1];

    const float scale = p_f32(a, "scale", 1.0f / std::sqrt((float)head_dim));
    const int64_t total = rows * q_heads;
    const int64_t jcap  = max_blocks * block_size;

    REF_PAR_REGION(total * head_dim * 64)
    {
        float* const sc = ws_get((size_t)std::max<int64_t>(jcap, 1));
        REF_FOR_DYN
        for (int64_t idx = 0; idx < total; ++idx) {
            const int64_t h   = idx % q_heads;
            const int64_t tok = idx / q_heads;
            int64_t s = 0, qlen = 0, i = 0;
            seq_of_tok(cus, n_seq, q_len, tok, &s, &qlen, &i);
            if (qlen <= 0 || i < 0 || i >= qlen) continue;
            const int64_t kh = h / gqa;
            const int64_t ctx = ld_int(su->dtype, su->data, offlin(su, s));
            const int64_t pos = ctx - qlen + i;
            const int64_t qb = tok * qs.rs + h * qs.hs;
            const int64_t ob = tok * os.rs + h * os.hs;
            const int64_t rb = tok * rs.rs + h * rs.hs;

            const float kds = i8 ? 1.0f : kdes ? ldt(kdes, s * kv_heads + kh) : 1.0f;
            const float vds = i8 ? 1.0f : vdes ? ldt(vdes, s * kv_heads + kh) : 1.0f;
            auto mul_of = [&](int64_t kb, int half) -> float {
                return i8 ? kv_i8_scale(kv->data, kb, head_dim, half) : half ? vds : kds;
            };
            /* Key j's slot, or -1 when the mask hides it or its block is unmapped. */
            auto key_at = [&](int64_t j) -> int64_t {
                if (causal ? j > pos : j >= ctx) return -1;
                if (window > 0) {
                    const int64_t d = pos - j;
                    if (causal ? d >= window : (d >= window || d <= -window)) return -1;
                }
                const int64_t blk = ld_int(bt->dtype, bt->data,
                                           s * bt_rs + (j / block_size) * bt_cs);
                return (blk < 0 || (n_blocks > 0 && blk >= n_blocks))
                           ? -1
                           : blk * kvv.sb + kh * kvv.sh + (j % block_size) * kvv.so;
            };

            float qf[REF_HD_MAX];
            for (int64_t d = 0; d < head_dim; ++d) qf[d] = ldt(q, qb + d * qs.ds);
            float rv[REF_DREL_MAX];
            for (int64_t c = 0; c < d_rel; ++c) rv[c] = ldt(rr, rb + c * rs.ds);

            /* Pass one: each visible key's logit, and the maximum with the sink. */
            const int64_t jend = std::min(jcap, ctx);
            float mx = -INFINITY;
            for (int64_t j = 0; j < jend; ++j) {
                const int64_t kb = key_at(j);
                if (kb < 0) continue;
                float dot = 0.0f;
                const float km = mul_of(kb, 0);
                for (int64_t d = 0; d < head_dim; ++d)
                    dot += qf[d] * (ld_dt(kv->dtype, kv->data, kb + d * kvv.sd) * km);
                float bias = 0.0f;
                const int64_t dist = pos - j;
                if (dist >= 0 && dist < extent)
                    for (int64_t c = 0; c < d_rel; ++c)
                        bias += rv[c] * ldt(rp, c * rp_c + dist * rp_d);
                sc[j] = dot * scale + bias;
                if (sc[j] > mx) mx = sc[j];
            }
            /* No visible key: a zero row, the sink or not. */
            if (mx == -INFINITY) {
                attn_store_zero(o, ob, os.ds, head_dim);
                continue;
            }
            const float sv = ldt(sk, tok * s_rs + h * s_hs);
            if (sv > mx) mx = sv;

            /* Pass two: the weights and the values, in ascending key order. */
            paged_v_accum_store(kv, kvv, KvDyn{ kv->dtype }, key_at, mul_of, sc, jend, mx, true,
                                sv, head_dim, o, ob, os.ds);
        }
    }
    return RAD_OK;
}

/* attn_paged with its tree operand present: ref_attn_paged reads it (see there). Refused without
 * one, and for a non-causal layer, whose two-sided window has no tree reading here. */
int ref_attn_paged_tree(const RadArgs* a, RadStream s) {
    if (a->n_t < 9 || !t_in(a, 8)) return RAD_E_INVAL;
    if (p_int(a, "causal", 1) != 1) return RAD_E_UNSUPPORTED;
    return ref_attn_paged(a, s);
}

/* ------------------------------------------------------------------ attn_dense */
/* For the vision tower: unpaged, unquantised, `cu_seqlens` bounding one image (or attention window)
 * per entry so a whole batch is one launch. Causal is a parameter so a dense decoder-only prefill
 * can use the same kernel. */
static int attn_dense(const RadArgs* a, bool reference_bias) {
    if (!have(a, 5)) return RAD_E_INVAL;
    const RadTensor *q = &a->t[0], *k = &a->t[1], *v = &a->t[2], *cu = &a->t[3], *o = &a->t[4];

    const int64_t head_dim = p_int(a, "head_dim", q->rank >= 3 ? q->shape[q->rank - 1] : 0);
    const int64_t gqa      = p_int(a, "gqa", 1);
    const int     causal   = (int)p_int(a, "causal", 0);
    /* `window` follows attn_paged's rule over a segment's own positions: causal, key j is visible
     * to query i when i - j < window; non-causal, when |i - j| < window. 0 is no window. `block`
     * cuts a segment into blocks of that many rows from its start, each attending only within
     * itself (a chunked encoder's windows). `cu_div` reads cu_seqlens in units of that many rows:
     * a segment is rows [cu[s] / cu_div, cu[s+1] / cu_div). */
    const int64_t window   = p_int(a, "window", 0);
    /* Non-causal only: the window's right side, key j visible when j - i < window_right; 0 is
     * `window`'s. A sliding encoder layer that sees `l` keys behind and `r` ahead is window l + 1,
     * window_right r + 1. */
    const int64_t wright   = p_int(a, "window_right", 0);
    const int64_t block    = p_int(a, "block", 0);
    const int64_t cdiv     = p_int(a, "cu_div", 1);
    if (head_dim <= 0 || gqa <= 0 || window < 0 || block < 0 || cdiv <= 0 || wright < 0 ||
        (wright > 0 && (causal || window == 0)))
        return RAD_E_SHAPE;
    if (head_dim > REF_HD_MAX) return RAD_E_UNSUPPORTED;

    /* [tokens, heads, head_dim], or [tokens, heads * head_dim] as a column slice of a fused
     * projection with the projection's row pitch. */
    const int64_t q_heads = q->rank >= 3 ? q->shape[q->rank - 2]
                          : (q->rank == 2 ? q->shape[1] / head_dim : 1);
    const int64_t kv_heads = q_heads / gqa;
    if (kv_heads <= 0 || q_heads % gqa != 0) return RAD_E_SHAPE;
    const int64_t n_seq = numel(cu) - 1;
    if (n_seq <= 0) return RAD_E_SHAPE;
    const RadTensor* modes = reference_bias && have(a, 7) ? &a->t[5] : nullptr;
    const RadTensor* biases = modes ? &a->t[6] : nullptr;
    if (reference_bias && (!modes || modes->dtype != RAD_I32 || modes->rank != 1 ||
                           numel(modes) != 3 * n_seq + 1 || !biases->data ||
                           biases->dtype != RAD_F32 || biases->rank != 1 ||
                           numel(biases) != n_seq || causal || cdiv != 1))
        return RAD_E_SHAPE;
    const int64_t total_q = numel(q) / (q_heads * head_dim);
    if (total_q <= 0 || cu_at(cu, n_seq) <= cu_at(cu, 0)) return RAD_E_SHAPE;   /* zero rows */
    if (numel(o) < total_q * q_heads * head_dim) return RAD_E_SHAPE;
    if (numel(k) < total_q * kv_heads * head_dim) return RAD_E_SHAPE;
    if (numel(v) < total_q * kv_heads * head_dim) return RAD_E_SHAPE;

    if (reference_bias) {
        for (int64_t segment = 0; segment < n_seq; ++segment) {
            const int64_t begin = cu_at(cu, segment), end = cu_at(cu, segment + 1);
            const int64_t first = cu_at(modes, 3 * segment + 1);
            const int64_t last = cu_at(modes, 3 * segment + 2);
            const float bias = ldt(biases, segment * biases->stride[0]);
            if (begin < 0 || begin >= end || end > total_q || first < begin ||
                first > last || last > end ||
                (bias != -INFINITY && (!std::isfinite(bias) || std::fabs(bias) > 16.0f)))
                return RAD_E_SHAPE;
        }
    }

    const HeadStrides qs = head_strides(q, q_heads, head_dim);
    const HeadStrides ks = head_strides(k, kv_heads, head_dim);
    const HeadStrides vs = head_strides(v, kv_heads, head_dim);
    const HeadStrides os = head_strides(o, q_heads, head_dim);

    const float scale = p_f32(a, "scale", 1.0f / std::sqrt((float)head_dim));

    REF_PAR_FOR(total_q * q_heads * head_dim * 64)
    for (int64_t sh = 0; sh < n_seq * q_heads; ++sh) {
        const int64_t s = sh / q_heads, h = sh % q_heads, kh = h / gqa;
        const int64_t b0 = cu_at(cu, s) / cdiv;
        const int64_t b1 = cu_at(cu, s + 1) / cdiv;
        const float bias = biases ? ldt(biases, s * biases->stride[0]) : 0.0f;
        const bool isolate = bias == -INFINITY;
        const int64_t ref_begin = modes ? cu_at(modes, 3 * s + 1) : b1;
        const int64_t ref_end = modes ? cu_at(modes, 3 * s + 2) : b1;
        for (int64_t i = b0; i < b1; ++i) {
            const auto score_bias = [&](int64_t j) {
                return !isolate && i >= ref_end && j >= ref_begin && j < ref_end ? bias : 0.0f;
            };
            const int64_t qb = i * qs.rs + h * qs.hs, ob = i * os.rs + h * os.hs;
            int64_t jbeg = b0, jend = causal ? (i + 1) : b1;
            if (window > 0) {
                jbeg = std::max<int64_t>(b0, i - window + 1);
                if (!causal) jend = std::min<int64_t>(b1, i + (wright > 0 ? wright : window));
            }
            if (block > 0) {
                const int64_t blk = b0 + (i - b0) / block * block;
                jbeg = std::max<int64_t>(jbeg, blk);
                jend = std::min<int64_t>(jend, blk + block);
            }
            if (isolate && i >= ref_begin && i < ref_end) {
                jbeg = ref_begin;
                jend = ref_end;
            }
            attn_dense_row(v, o, ks, vs, os, ob, kh, jbeg, jend, head_dim,
                           [&](int64_t j, int64_t kb) {
                               float dot = 0.0f;
                               for (int64_t d = 0; d < head_dim; ++d)
                                   dot += ldt(q, qb + d * qs.ds) * ldt(k, kb + d * ks.ds);
                               return dot * scale + score_bias(j);
                           });
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ attn_cross */
/* attn_dense with each entry's keys a run of their own: entry `s`'s queries are rows
 * [cu[s], cu[s+1]) of `q` and its keys and values rows [cu_k[s], cu_k[s+1]) of `k` and `v`. With
 * `causal` a query sees key j of its run when j <= its own index in its entry, both counted from
 * the start: a video's rows reading its prompt (cross attention), or a padded prompt's rows of
 * which the padding sees only the prompt. A query that sees no key is zero. */
int ref_attn_dense(const RadArgs* a, RadStream) {
    return attn_dense(a, false);
}

int ref_attn_dense_ref(const RadArgs* a, RadStream) {
    return attn_dense(a, true);
}

/* ------------------------------------------------------------------ attn_dense_rope */
/* ds41_rope_rows (off 0, forward) over copies of q and k, then attn_dense bidirectional at gqa 1:
 * the definition, so the two ops it fuses answer for it. */
int ref_attn_dense_rope(const RadArgs* a, RadStream) {
    if (!have(a, 7)) return RAD_E_INVAL;
    const RadTensor &q = a->t[0], &k = a->t[1];
    const int64_t nh = p_int(a, "n_head", 0), hd = p_int(a, "head_dim", 0);
    const int64_t msl = p_int(a, "max_seqlen", 0);
    if (nh < 1 || hd < 1 || msl < 1 || q.rank != 2 || k.rank != 2 || q.dtype != k.dtype ||
        q.shape[1] != nh * hd || k.shape[1] != nh * hd || k.shape[0] < q.shape[0] ||
        q.stride[1] != 1 || k.stride[1] != 1 || q.shape[0] < 1)
        return RAD_E_SHAPE;
    const int64_t M = q.shape[0], w = nh * hd, row = rad_dtype_bytes(q.dtype, w);
    if (row <= 0) return RAD_E_DTYPE;
    std::vector<uint8_t> buf((size_t)(2 * M * row));
    RadTensor qr = q, kr = k;
    qr.data = buf.data();
    kr.data = buf.data() + M * row;
    kr.shape[0] = M;
    qr.stride[0] = kr.stride[0] = w;
    for (int64_t m = 0; m < M; ++m) {
        std::memcpy((uint8_t*)qr.data + m * row,
                    (const uint8_t*)q.data + rad_dtype_bytes(q.dtype, m * q.stride[0]), (size_t)row);
        std::memcpy((uint8_t*)kr.data + m * row,
                    (const uint8_t*)k.data + rad_dtype_bytes(k.dtype, m * k.stride[0]), (size_t)row);
    }
    const char* dt = p_str(a, "dtype", "bf16");
    const RadParam rp[] = { RAD_INT("M", M), RAD_INT("n_head", nh), RAD_INT("head_dim", hd),
                            RAD_INT("rot", p_int(a, "rot", 0)), RAD_INT("off", 0),
                            RAD_STR("mode", p_str(a, "mode", "")), RAD_INT("inverse", 0),
                            RAD_STR("dtype", dt) };
    for (const RadTensor* x : { &qr, &kr }) {
        const RadTensor rt[] = { *x, a->t[3], a->t[4] };
        RadArgs ra{};
        ra.t = rt;
        ra.n_t = 3;
        ra.p = rp;
        ra.n_p = (int)(sizeof rp / sizeof rp[0]);
        const int rc = ref_rope_rows(&ra, nullptr);
        if (rc != RAD_OK) return rc;
    }
    const RadParam ap[] = { RAD_INT("M", M), RAD_INT("head_dim", hd), RAD_INT("gqa", 1),
                            RAD_INT("causal", 0), RAD_STR("dtype", dt),
                            RAD_F64("scale", p_f32(a, "scale", 1.0f / std::sqrt((float)hd))),
                            RAD_INT("max_seqlen", msl) };
    const RadTensor at[] = { qr, kr, a->t[2], a->t[5], a->t[6] };
    RadArgs aa{};
    aa.t = at;
    aa.n_t = 5;
    aa.p = ap;
    aa.n_p = (int)(sizeof ap / sizeof ap[0]);
    return attn_dense(&aa, false);
}


int ref_attn_cross(const RadArgs* a, RadStream) {
    if (!have(a, 6)) return RAD_E_INVAL;
    const RadTensor *q = &a->t[0], *k = &a->t[1], *v = &a->t[2], *cu = &a->t[3], *cuk = &a->t[4];
    const RadTensor *o = &a->t[5];
    const int64_t head_dim = p_int(a, "head_dim", q->rank >= 3 ? q->shape[q->rank - 1] : 0);
    const int64_t gqa      = p_int(a, "gqa", 1);
    const int     causal   = (int)p_int(a, "causal", 0);
    if (head_dim <= 0 || gqa <= 0) return RAD_E_SHAPE;
    if (head_dim > REF_HD_MAX) return RAD_E_UNSUPPORTED;
    const int64_t q_heads = q->rank >= 3 ? q->shape[q->rank - 2]
                          : (q->rank == 2 ? q->shape[1] / head_dim : 1);
    const int64_t kv_heads = q_heads / gqa;
    if (kv_heads <= 0 || q_heads % gqa != 0) return RAD_E_SHAPE;
    const int64_t n_seq = numel(cu) - 1;
    if (n_seq <= 0 || numel(cuk) < n_seq + 1) return RAD_E_SHAPE;
    const int64_t total_q = numel(q) / (q_heads * head_dim);
    const int64_t total_k = numel(k) / (kv_heads * head_dim);
    if (total_q <= 0 || cu_at(cu, n_seq) <= cu_at(cu, 0)) return RAD_E_SHAPE;   /* zero rows */
    if (numel(o) < total_q * q_heads * head_dim) return RAD_E_SHAPE;
    for (int64_t s = 0; s < n_seq; ++s)
        if (cu_at(cu, s + 1) < cu_at(cu, s) || cu_at(cuk, s + 1) < cu_at(cuk, s) ||
            cu_at(cu, s + 1) > total_q || cu_at(cuk, s + 1) > total_k)
            return RAD_E_SHAPE;

    const HeadStrides qs = head_strides(q, q_heads, head_dim);
    const HeadStrides ks = head_strides(k, kv_heads, head_dim);
    const HeadStrides vs = head_strides(v, kv_heads, head_dim);
    const HeadStrides os = head_strides(o, q_heads, head_dim);
    const float scale = p_f32(a, "scale", 1.0f / std::sqrt((float)head_dim));

    REF_PAR_FOR(total_q * q_heads * head_dim * 64)
    for (int64_t sh = 0; sh < n_seq * q_heads; ++sh) {
        const int64_t s = sh / q_heads, h = sh % q_heads, kh = h / gqa;
        const int64_t b0 = cu_at(cu, s), b1 = cu_at(cu, s + 1);
        const int64_t k0 = cu_at(cuk, s), k1 = cu_at(cuk, s + 1);
        for (int64_t i = b0; i < b1; ++i) {
            const int64_t qb = i * qs.rs + h * qs.hs, ob = i * os.rs + h * os.hs;
            const int64_t jend = causal ? std::min<int64_t>(k1, k0 + (i - b0) + 1) : k1;
            attn_dense_row(v, o, ks, vs, os, ob, kh, k0, jend, head_dim,
                           [&](int64_t, int64_t kb) {
                               float dot = 0.0f;
                               for (int64_t d = 0; d < head_dim; ++d)
                                   dot += ldt(q, qb + d * qs.ds) * ldt(k, kb + d * ks.ds);
                               return dot * scale;
                           });
        }
    }
    return RAD_OK;
}

/* attn_na3d: 3-D neighborhood attention, NATTEN's na3d (LTX-2.5's diffusion decoder). The rows of
 * q, k, v and out are the voxels of the volume geom = (T, H, W), i32 on the device, (t, i, j)
 * row-major. A query attends the keys of a window `kt` x `kh` x `kw` (each extent at most its
 * axis) centred on it and shifted inward at the border: along an axis of L and window n the
 * window starts at clamp(c - n / 2, 0, L - n). Per head, in f32: each score the dot over d
 * ascending times `scale` (default 1 / sqrt(head_dim)), the window's keys in raster order, the
 * softmax as attn_cross takes it (the maximum, then the exponentials' sum), the output rounded to
 * its dtype. Rows past T H W are not written. */
int ref_attn_na3d(const RadArgs* a, RadStream) {
    if (!have(a, 5)) return RAD_E_INVAL;
    const RadTensor *q = &a->t[0], *k = &a->t[1], *v = &a->t[2], *G = &a->t[3], *o = &a->t[4];
    const int64_t head_dim = p_int(a, "head_dim", 0);
    const int64_t kt = p_int(a, "kt", 0), kh = p_int(a, "kh", 0), kw = p_int(a, "kw", 0);
    if (head_dim <= 0 || kt <= 0 || kh <= 0 || kw <= 0 || numel(G) < 3 || q->rank != 2)
        return RAD_E_SHAPE;
    if (head_dim > REF_HD_MAX) return RAD_E_UNSUPPORTED;
    const int64_t heads = q->shape[1] / head_dim;
    const int64_t T = cu_at(G, 0), H = cu_at(G, 1), W = cu_at(G, 2);
    if (heads <= 0 || q->shape[1] % head_dim || T <= 0 || H <= 0 || W <= 0) return RAD_E_SHAPE;
    if (H > INT64_MAX / W) return RAD_E_SHAPE;
    const int64_t hw = H * W;
    if (T > INT64_MAX / hw) return RAD_E_SHAPE;
    const int64_t N = T * hw;
    if (N <= 0 || N > q->shape[0] || N > INT64_MAX / (heads * head_dim)) return RAD_E_SHAPE;
    const int64_t need = N * heads * head_dim;
    if (numel(k) < need || numel(v) < need || numel(o) < need)
        return RAD_E_SHAPE;
    const int64_t nt = std::min(kt, T), nh = std::min(kh, H), nw = std::min(kw, W);
    const HeadStrides qs = head_strides(q, heads, head_dim);
    const HeadStrides ks = head_strides(k, heads, head_dim);
    const HeadStrides vs = head_strides(v, heads, head_dim);
    const HeadStrides os = head_strides(o, heads, head_dim);
    const float scale = p_f32(a, "scale", 1.0f / std::sqrt((float)head_dim));
    auto start = [](int64_t c, int64_t n, int64_t L) {
        return std::min(std::max<int64_t>(c - n / 2, 0), L - n);
    };
    REF_PAR_FOR(N * heads * nt * nh * nw * head_dim)
    for (int64_t rh = 0; rh < N * heads; ++rh) {
        const int64_t r = rh / heads, h = rh % heads;
        const int64_t t = r / (H * W), i = (r / W) % H, j = r % W;
        const int64_t t0 = start(t, nt, T), i0 = start(i, nh, H), j0 = start(j, nw, W);
        const int64_t qb = r * qs.rs + h * head_dim * qs.ds, ob = r * os.rs + h * head_dim * os.ds;
        auto score = [&](int64_t key) {
            const int64_t kb = key * ks.rs + h * head_dim * ks.ds;
            float dot = 0.0f;
            for (int64_t d = 0; d < head_dim; ++d)
                dot += ldt(q, qb + d * qs.ds) * ldt(k, kb + d * ks.ds);
            return dot * scale;
        };
        float mx = -INFINITY;
        for (int64_t a1 = t0; a1 < t0 + nt; ++a1)
            for (int64_t b1 = i0; b1 < i0 + nh; ++b1)
                for (int64_t c1 = j0; c1 < j0 + nw; ++c1)
                    mx = std::max(mx, score((a1 * H + b1) * W + c1));
        float acc[REF_HD_MAX];
        for (int64_t d = 0; d < head_dim; ++d) acc[d] = 0.0f;
        float sum = 0.0f;
        for (int64_t a1 = t0; a1 < t0 + nt; ++a1)
            for (int64_t b1 = i0; b1 < i0 + nh; ++b1)
                for (int64_t c1 = j0; c1 < j0 + nw; ++c1) {
                    const int64_t key = (a1 * H + b1) * W + c1;
                    const float w = ref_exp(score(key) - mx);
                    sum += w;
                    const int64_t vb = key * vs.rs + h * head_dim * vs.ds;
                    for (int64_t d = 0; d < head_dim; ++d) acc[d] += w * ldt(v, vb + d * vs.ds);
                }
        attn_store_norm(o, ob, os.ds, acc, head_dim, sum);
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ kv_store */
/* Writes this step's keys and values into the paged cache at `slot_mapping`. The cache is INOUT,
 * not OUT: only mapped slots are touched and every other slot must survive, which the buffer
 * planner needs to know (docs/OPS.md draws it as an output; this plugin deliberately differs).
 *
 * A negative slot is skipped: it marks a padded row with no cache slot. libr4d treats slot <= 0 as
 * null because vLLM reserves block 0, but a generic reference must not steal a valid slot.
 *
 * `k` and `v` rows are not dense. A de-interleaved projection gives [tokens, kv_heads, head_dim];
 * otherwise they are a column slice of the fused QKV plane, [tokens, kv_heads * head_dim] with the
 * projection's row stride (2560 vs 256 for 16 heads and 2 kv heads). Deriving the stride from the
 * shape would write every token after the first from the wrong rows, so `row_stride` reads the
 * operand. */
int ref_kv_store(const RadArgs* a, RadStream) {
    if (!have(a, 4)) return RAD_E_INVAL;
    const RadTensor *k = &a->t[0], *v = &a->t[1], *sm = &a->t[2], *kv = &a->t[3];

    const int64_t head_dim   = p_int(a, "head_dim", k->rank >= 3 ? k->shape[k->rank - 1] : 0);
    const int64_t block_size = p_int(a, "block_size", 0);
    int64_t kv_heads = p_int(a, "n_head_kv", kv->rank == 4 ? kv->shape[1] : 0);
    const int64_t rope_dim   = p_int(a, "rope_dim", 0);
    if (head_dim <= 0 || block_size <= 0 || kv_heads <= 0 || rope_dim < 0) return RAD_E_SHAPE;
    if (rope_dim > 0) {
        if (kv->dtype != RAD_I8) return RAD_E_DTYPE;
        if (kv_heads != 1) return RAD_E_UNSUPPORTED;
        const int64_t L = 2 * head_dim - rope_dim, R = rope_dim;
        if ((R & 1) || L <= 0 || L % 128) return RAD_E_SHAPE;
        const int64_t row_bytes = L + 4 * (L / 128) + 2 * R;
        if (kv->rank != 4 || kv->shape[1] != 1 || kv->shape[2] != block_size ||
            kv->shape[3] != row_bytes || kv->stride[3] != 1)
            return RAD_E_SHAPE;
        const int64_t M = numel(sm);
        if (M <= 0 || numel(k) < M * head_dim || numel(v) < M * head_dim) return RAD_E_SHAPE;
        const int64_t n_blocks = kv->shape[0];
        const HeadStrides kst = head_strides(k, 1, head_dim);
        const HeadStrides vst = head_strides(v, 1, head_dim);
        const KVView kvv = kv_view(kv, head_dim, block_size, 1);
        for (int64_t t = 0; t < M; ++t) {
            const int64_t slot = ld_int(sm->dtype, sm->data, offlin(sm, t));
            if (slot >= 0 && n_blocks > 0 && slot / block_size >= n_blocks) return RAD_E_SHAPE;
        }
        REF_PAR_FOR(M * head_dim * 2)
        for (int64_t t = 0; t < M; ++t) {
            const int64_t slot = ld_int(sm->dtype, sm->data, offlin(sm, t));
            if (slot < 0) continue;
            const int64_t cb = (slot / block_size) * kvv.sb + (slot % block_size) * kvv.so;
            kv_row_i8_put((uint8_t*)kv->data + cb, k, t * kst.rs, kst.ds, v, t * vst.rs, vst.ds,
                          head_dim, L, R);
        }
        return RAD_OK;
    }
    /* The rotated int4 / int6 caches: each head's K and V rotated and quantised (kv_i4r_put). */
    const int rbits = rad_kvr_bits(kv->dtype);
    const bool i4r = rbits != 0;
    if (i4r && !kv_i4r_shape(kv, head_dim, rbits)) return RAD_E_SHAPE;
    if (kv->rank == 4 && (kv->shape[1] != kv_heads || kv->shape[2] != block_size ||
                          (!i4r && kv->shape[3] < 2 * head_dim))) return RAD_E_SHAPE;

    const int64_t M = numel(sm);
    if (M <= 0 || numel(k) < M * kv_heads * head_dim || numel(v) < M * kv_heads * head_dim)
        return RAD_E_SHAPE;
    const int64_t n_blocks = kv->rank == 4 ? kv->shape[0] : 0;

    const HeadStrides kst = head_strides(k, kv_heads, head_dim);
    const HeadStrides vst = head_strides(v, kv_heads, head_dim);
    const KVView kvv = kv_view(kv, head_dim, block_size, kv_heads);
    /* The int8 cache stores each head's codes and scale (kv_i8_put). An fp8 cache (GLM-5.3's
     * latent attention) stores k / k_scale, where the scales are the reader's descales (default
     * 1.0). A wider cache stores the value itself. */
    const bool i8 = kv->dtype == RAD_I8;
    if (i8 && (kv->rank != 4 || kv->shape[3] != 2 * head_dim + 4 || kv->stride[3] != 1))
        return RAD_E_SHAPE;
    const bool  fp8 = kv->dtype == RAD_F8E4M3 || kv->dtype == RAD_F8E5M2;
    const float ks = fp8 ? 1.0f / p_f32(a, "k_scale", 1.0f) : 1.0f;
    const float vs = fp8 ? 1.0f / p_f32(a, "v_scale", 1.0f) : 1.0f;

    for (int64_t t = 0; t < M; ++t) {
        const int64_t slot = ld_int(sm->dtype, sm->data, offlin(sm, t));
        if (slot >= 0 && n_blocks > 0 && slot / block_size >= n_blocks) return RAD_E_SHAPE;
    }
    if (i4r) {
        /* The rotated caches: each head's two halves are the codec's rows, so the bytes are
         * rad_kvr_put's -- the same function the device store reproduces, and the ablation switch
         * (RADIANCE_KV_I4R_ROTATE) is the one both read. */
        if (kv->rank != 4 || kv->stride[3] != 1) return RAD_E_SHAPE;
        REF_PAR_FOR(M * kv_heads)
        for (int64_t i = 0; i < M * kv_heads; ++i) {
            const int64_t t = i / kv_heads, h = i % kv_heads;
            const int64_t slot = ld_int(sm->dtype, sm->data, offlin(sm, t));
            if (slot < 0) continue;
            const int64_t cb = (slot / block_size) * kvv.sb + h * kvv.sh + (slot % block_size) * kvv.so;
            float x[RAD_KV_I4R_MAX_HD];
            for (int64_t d = 0; d < head_dim; ++d) x[d] = ldt(k, t * kst.rs + h * kst.hs + d * kst.ds);
            rad_kvr_put((uint8_t*)kv->data + cb, (int)head_dim, rbits, 0, x);
            for (int64_t d = 0; d < head_dim; ++d) x[d] = ldt(v, t * vst.rs + h * vst.hs + d * vst.ds);
            rad_kvr_put((uint8_t*)kv->data + cb, (int)head_dim, rbits, 1, x);
        }
        return RAD_OK;
    }

    REF_PAR_FOR(M * kv_heads * head_dim * 2)
    for (int64_t t = 0; t < M; ++t) {
        const int64_t slot = ld_int(sm->dtype, sm->data, offlin(sm, t));
        if (slot < 0) continue;
        const int64_t blk = slot / block_size, off = slot % block_size;
        for (int64_t h = 0; h < kv_heads; ++h) {
            const int64_t cb = blk * kvv.sb + h * kvv.sh + off * kvv.so;
            kv_put_head(kv, kvv, cb, k, t * kst.rs + h * kst.hs, kst.ds,
                        v, t * vst.rs + h * vst.hs, vst.ds, head_dim, rbits, i8, ks, vs);
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ rmsnorm_kv_store */
/* The normalized latent store: `rmsnorm` into y, then `kv_store` of y's two head_dim halves, in
 * one launch. The two calls are the reference's own, so y and the cache bytes are exactly the
 * unfused pair's; nothing is recomputed in another order. */
int ref_rmsnorm_kv_store(const RadArgs* a, RadStream) {
    if (!a || !a->t || a->n_t < 5) return RAD_E_INVAL;
    const int64_t n  = p_int(a, "n", 0);
    const int64_t hd = p_int(a, "head_dim", 0);
    const int64_t kvh = p_int(a, "n_head_kv", 1);
    const RadTensor& y = a->t[2];
    if (y.rank != 2 || y.shape[0] <= 0) return RAD_E_SHAPE;
    const int64_t M  = y.shape[0];
    if (n <= 0 || hd <= 0 || kvh <= 0 || n != 2 * hd * kvh || y.shape[1] != n) return RAD_E_SHAPE;
    if (y.stride[1] != 1 || y.stride[0] < n) return RAD_E_STRIDE;
    if (!a->t[0].data || !a->t[1].data || !a->t[2].data || !a->t[3].data || !a->t[4].data)
        return RAD_E_INVAL;

    const RadParam np[] = { RAD_INT("M", M), RAD_INT("n", n),
                            RAD_F64("eps", p_f32(a, "eps", 1e-6f)),
                            RAD_F64("wadd", p_f32(a, "wadd", 0.0f)),
                            RAD_STR("dtype", p_str(a, "dtype", "bf16")) };
    const RadTensor nt[] = { a->t[0], a->t[1], a->t[2] };
    RadArgs na{};
    na.t = nt;
    na.n_t = 3;
    na.p = np;
    na.n_p = (int)(sizeof np / sizeof np[0]);
    na.rank = a->rank;
    na.world_size = a->world_size;
    const int rc = ref_rmsnorm(&na, nullptr);
    if (rc < 0) return rc;

    RadTensor k = y, v = y;
    k.rank = v.rank = 2;
    k.shape[0] = v.shape[0] = M;
    k.shape[1] = v.shape[1] = kvh * hd;
    k.stride[0] = v.stride[0] = y.stride[0];
    k.stride[1] = v.stride[1] = 1;
    v.data = (uint8_t*)y.data + rad_dtype_bytes(y.dtype, kvh * hd);

    const RadParam sp[] = { RAD_INT("M", M), RAD_INT("head_dim", hd),
                            RAD_INT("n_head_kv", kvh),
                            RAD_INT("block_size", p_int(a, "block_size", 0)),
                            RAD_STR("kv_dtype", p_str(a, "kv_dtype", "bf16")),
                            RAD_F64("k_scale", p_f32(a, "k_scale", 1.0f)),
                            RAD_F64("v_scale", p_f32(a, "v_scale", 1.0f)) };
    const RadTensor st[] = { k, v, a->t[3], a->t[4] };
    RadArgs sa{};
    sa.t = st;
    sa.n_t = 4;
    sa.p = sp;
    sa.n_p = (int)(sizeof sp / sizeof sp[0]);
    sa.rank = a->rank;
    sa.world_size = a->world_size;
    return ref_kv_store(&sa, nullptr);
}

/* ------------------------------------------------------------------ kv_store_streamed */
/* The store of a streamed group (docs/OPS.md "kv_store_streamed"): `kv_store` into both of the
 * group's copies. host[b], the authoritative mirror, is written always; kv_cache[res[b]] only when
 * the block is resident. The writer must test residency: at decode the block a step writes is
 * usually the one the previous step made resident, so a mirror-only writer would leave the ring's
 * copy missing this step's tokens, and the resolve, seeing it resident, would not copy it. The
 * caller's order is store, resolve, attention. The planes are the same paged layout at the same
 * pitch, so one conversion writes both. `res` is read, never written; an entry outside
 * [-1, slots) for a touched block, or a slot past the id space, is refused before any write. */
/* The FP8-DS core is a single opaque row, so the streamed path writes the same row twice rather
 * than inventing a third row format. The first store addresses every host block; the second is
 * masked to the blocks the residency map already names. Reusing ref_kv_store_fp8ds for both is the
 * guarantee that both rows have the standalone row's exact scales and rounding. */
static int ref_kv_store_streamed_fp8ds(const RadArgs* a) {
    if (!have(a, 6)) return RAD_E_INVAL;
    const RadTensor *k = &a->t[0], *v = &a->t[1], *sm = &a->t[2], *kv = &a->t[3];
    const RadTensor *res = &a->t[4], *host = &a->t[5];
    const RadTensor* sb = have(a, 7) ? &a->t[6] : nullptr;
    if (sb && !sb->data) sb = nullptr;

    const char* kvd = p_str(a, "kv_dtype", nullptr);
    const int64_t D = p_int(a, "head_dim", 0);
    const int64_t bs = p_int(a, "block_size", 0);
    const int64_t kv_heads = p_int(a, "n_head_kv", 0);
    const int64_t rope_dim = p_int(a, "rope_dim", 0);
    if (!kvd || std::strcmp(kvd, "fp8_ds") || kv_heads != 1 || rope_dim != 0)
        return RAD_E_UNSUPPORTED;
    if (D < 128 || D % 128 || bs < 1) return RAD_E_SHAPE;
    if (k->dtype != RAD_BF16 || v->dtype != RAD_BF16 || sm->dtype != RAD_I32 ||
        res->dtype != RAD_I32 || host->dtype != RAD_U8 || (sb && sb->dtype != RAD_I32))
        return RAD_E_DTYPE;

    const int64_t groups = 2 * D / 128, row = 2 * D + 4 * groups, h_row = row * bs;
    const int64_t blocks = host->shape[0], ring_slots = kv->shape[0];
    if (kv->rank != 4 || ring_slots < 1 || kv->shape[1] != 1 || kv->shape[2] != bs ||
        kv->shape[3] != row || kv->stride[3] != 1 || kv->stride[2] != row ||
        kv->stride[0] != bs * row || host->rank != 2 || blocks < 1 || host->shape[1] != h_row ||
        host->stride[0] != h_row || res->rank != 1 || res->stride[0] != 1 ||
        numel(res) < blocks || sm->stride[0] != 1 ||
        (sb && (sb->stride[0] != 1 || numel(sb) < ring_slots)))
        return RAD_E_SHAPE;
    const int64_t M = numel(sm);
    if (M < 1 || numel(k) < M * D || numel(v) < M * D) return RAD_E_SHAPE;

    int32_t* const R = (int32_t*)res->data;
    int32_t* const SB = sb ? (int32_t*)sb->data : nullptr;
    for (int64_t t = 0; t < M; ++t) {
        const int64_t s = ld_int(sm->dtype, sm->data, offlin(sm, t));
        if (s < 0) continue;
        const int64_t blk = s / bs;
        if (blk >= blocks) return RAD_E_SHAPE;
        if (R[blk] < -1 || R[blk] >= ring_slots) return RAD_E_INVAL;
    }
    if (SB) {
        for (int64_t t = 0; t < M; ++t) {
            const int64_t s = ld_int(sm->dtype, sm->data, offlin(sm, t));
            if (s < 0 || (s % bs) != 0) continue;
            const int64_t blk = s / bs;
            if (blk >= ring_slots || (R[blk] >= 0 && R[blk] < ring_slots)) continue;
            if (SB[blk] != -1 && SB[blk] != (int32_t)blk) continue;
            if (R[blk] != -1 && R[blk] != (int32_t)blk) continue;
            SB[blk] = (int32_t)blk;
            R[blk] = (int32_t)blk;
        }
    }

    const RadParam params[2] = { RAD_INT("head_dim", D), RAD_INT("block_size", bs) };
    RadTensor hkv = *kv;
    hkv.data = host->data;
    hkv.shape[0] = blocks;
    hkv.shape[1] = 1;
    hkv.shape[2] = bs;
    hkv.shape[3] = row;
    hkv.stride[0] = h_row;
    hkv.stride[1] = h_row;
    hkv.stride[2] = row;
    hkv.stride[3] = 1;

    RadTensor hargs[4] = { *k, *v, *sm, hkv };
    RadArgs ha{};
    ha.t = hargs;
    ha.n_t = 4;
    ha.p = params;
    ha.n_p = 2;
    const int rc = ref_kv_store_fp8ds(&ha, nullptr);
    if (rc != RAD_OK) return rc;

    std::vector<int32_t> mapped((size_t)M, -1);
    bool any = false;
    for (int64_t t = 0; t < M; ++t) {
        const int64_t s = ld_int(sm->dtype, sm->data, offlin(sm, t));
        if (s < 0) continue;
        const int64_t blk = s / bs, rs = R[blk];
        if (rs < 0 || rs >= ring_slots) continue;
        mapped[(size_t)t] = (int32_t)(rs * bs + (s % bs));
        any = true;
    }
    if (!any) return RAD_OK;

    RadTensor msm = *sm;
    msm.data = mapped.data();
    msm.shape[0] = M;
    msm.stride[0] = 1;
    RadTensor rargs[4] = { *k, *v, msm, *kv };
    RadArgs ra{};
    ra.t = rargs;
    ra.n_t = 4;
    ra.p = params;
    ra.n_p = 2;
    return ref_kv_store_fp8ds(&ra, nullptr);
}

int ref_kv_store_streamed(const RadArgs* a, RadStream) {
    if (!have(a, 6)) return RAD_E_INVAL;
    const RadTensor *k = &a->t[0], *v = &a->t[1], *sm = &a->t[2], *kv = &a->t[3];
    const RadTensor *res = &a->t[4], *host = &a->t[5];
    const RadTensor* sb = have(a, 7) ? &a->t[6] : nullptr;
    if (sb && !sb->data) sb = nullptr;

    const int64_t head_dim   = p_int(a, "head_dim", k->rank >= 3 ? k->shape[k->rank - 1] : 0);
    const int64_t block_size = p_int(a, "block_size", 0);
    const int64_t kv_heads   = p_int(a, "n_head_kv", 0);
    const int64_t rope_dim   = p_int(a, "rope_dim", 0);
    if (head_dim <= 0 || block_size <= 0 || kv_heads <= 0 || rope_dim < 0) return RAD_E_SHAPE;
    if (kv->dtype == RAD_U8) {
        if (p_str(a, "kv_dtype", nullptr) && !std::strcmp(p_str(a, "kv_dtype", nullptr), "fp8_ds"))
            return ref_kv_store_streamed_fp8ds(a);
        return RAD_E_UNSUPPORTED;
    }
    if (k->dtype != RAD_BF16 || v->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (sm->dtype != RAD_I32 || res->dtype != RAD_I32) return RAD_E_DTYPE;
    if (host->dtype != RAD_U8) return RAD_E_DTYPE;
    /* The int8 cache, bf16, E4M3 or the rotated caches: a bf16 group stores the value itself, as
     * kv_store_bf16 does, the int8 one each head's codes and scale, an E4M3 one (GLM-5.3's latent
     * attention) the value over the reader's descale, a rotated one the codec's two coded halves
     * (abi/rad_kv_i4r.h). */
    const bool i8 = kv->dtype == RAD_I8, fp8 = kv->dtype == RAD_F8E4M3;
    const int rbits = rad_kvr_bits(kv->dtype);   /* the rotated int4 / int6 caches */
    const bool i4r = rbits != 0;
    if (!i8 && !i4r && !fp8 && kv->dtype != RAD_BF16) return RAD_E_UNSUPPORTED;
    if (rope_dim > 0) {
        if (!i8) return RAD_E_DTYPE;
        if (kv_heads != 1) return RAD_E_UNSUPPORTED;
    }
    const int64_t L_rot = rope_dim > 0 ? 2 * head_dim - rope_dim : 0;
    if (rope_dim > 0 && ((rope_dim & 1) || L_rot <= 0 || L_rot % 128)) return RAD_E_SHAPE;
    if (i4r && !rad_kv_i4r_hd_ok(head_dim)) return RAD_E_SHAPE;
    const float ks = fp8 ? 1.0f / p_f32(a, "k_scale", 1.0f) : 1.0f;
    const float vs = fp8 ? 1.0f / p_f32(a, "v_scale", 1.0f) : 1.0f;
    if (kv->rank != 4) return RAD_E_SHAPE;
    const int64_t rowe = (i8 && rope_dim > 0) ? L_rot + 4 * (L_rot / 128) + 2 * rope_dim
                       : i8  ? 2 * head_dim + 4
                       : i4r ? rad_kvr_row_bytes(head_dim, rbits)
                             : 2 * head_dim;   /* a token's row in a head */
    if (kv->shape[1] != kv_heads || kv->shape[2] != block_size || kv->shape[3] != rowe ||
        kv->stride[3] != 1) return RAD_E_SHAPE;
    if (host->rank != 2) return RAD_E_SHAPE;

    /* Both planes are dense rows of one block of one layer: a padded mirror row would copy over its
     * neighbour, and the two copies must share offsets. */
    const int64_t row = kv_heads * block_size * rowe * (kv->dtype == RAD_BF16 ? 2 : 1);
    const int64_t slots = kv->shape[0], blocks = host->shape[0];
    if (host->shape[1] != row || host->stride[0] * rad_dtype_bytes(host->dtype, 1) != row)
        return RAD_E_STRIDE;
    if (kv->stride[0] * rad_dtype_bytes(kv->dtype, 1) != row) return RAD_E_STRIDE;
    if (slots <= 0 || blocks <= 0) return RAD_E_SHAPE;
    if (numel(res) < blocks || res->stride[0] != 1) return RAD_E_SHAPE;
    if (sb && (sb->dtype != RAD_I32 || sb->stride[0] != 1 || numel(sb) < slots))
        return RAD_E_SHAPE;

    const int64_t M = numel(sm);
    if (M <= 0 || numel(k) < M * kv_heads * head_dim || numel(v) < M * kv_heads * head_dim)
        return RAD_E_SHAPE;

    const HeadStrides kst = head_strides(k, kv_heads, head_dim);
    const HeadStrides vst = head_strides(v, kv_heads, head_dim);
    /* Everything that can refuse is checked before the first write: a half-written mirror would
     * make later copies plausible and wrong. */
    int32_t* const R = (int32_t*)res->data;
    int32_t* const SB = sb ? (int32_t*)sb->data : nullptr;
    for (int64_t t = 0; t < M; ++t) {
        const int64_t s = ld_int(sm->dtype, sm->data, offlin(sm, t));
        if (s < 0) continue;                      /* padded row, no cache slot */
        const int64_t blk = s / block_size;
        if (blk >= blocks) return RAD_E_SHAPE;
        if (R[blk] < -1 || R[blk] >= slots) return RAD_E_INVAL;
    }
    /* The claim, once per block and before any copy (after all checks succeed): a fresh block
     * takes the free slot its own id names on its first row. */
    if (SB) {
        for (int64_t t = 0; t < M; ++t) {
            const int64_t s = ld_int(sm->dtype, sm->data, offlin(sm, t));
            if (s < 0 || (s % block_size) != 0) continue;
            const int64_t blk = s / block_size;
            if (blk >= slots || (R[blk] >= 0 && R[blk] < slots)) continue;
            if (SB[blk] != -1 && SB[blk] != (int32_t)blk) continue;
            if (R[blk] != -1 && R[blk] != (int32_t)blk) continue;
            SB[blk] = (int32_t)blk;
            R[blk] = (int32_t)blk;
        }
    }

    /* The mirror seen as the plane it holds, so both copies round the same. A view's strides are
     * in the plane's elements: the mirror's row pitch is `row` bytes. */
    RadTensor hkv = *kv;
    hkv.data = host->data;
    hkv.shape[0] = blocks;
    const KVView kvv = kv_view(kv, head_dim, block_size, kv_heads);
    const KVView hv  = kv_view(&hkv, head_dim, block_size, kv_heads);

    REF_PAR_FOR(M * kv_heads * head_dim * 2)
    for (int64_t t = 0; t < M; ++t) {
        const int64_t s = ld_int(sm->dtype, sm->data, offlin(sm, t));
        if (s < 0) continue;
        const int64_t blk = s / block_size, off = s % block_size;
        const int64_t hb = blk * hv.sb + off * hv.so;
        /* A non-resident block is written to the mirror alone; the resolve copies it in whole. */
        const int64_t cb = R[blk] >= 0 ? R[blk] * kvv.sb + off * kvv.so : -1;
        for (int64_t h = 0; h < kv_heads; ++h) {
            const int64_t kx = t * kst.rs + h * kst.hs, vx = t * vst.rs + h * vst.hs;
            if (rope_dim > 0) {
                uint8_t* const hp = (uint8_t*)hkv.data + hb + h * hv.sh;
                kv_row_i8_put(hp, k, kx, kst.ds, v, vx, vst.ds, head_dim, L_rot, rope_dim);
                if (cb >= 0) std::memcpy((uint8_t*)kv->data + cb + h * kvv.sh, hp, (size_t)rowe);
                continue;
            }
            kv_put_head(&hkv, hv, hb + h * hv.sh, k, kx, kst.ds, v, vx, vst.ds, head_dim, rbits, i8,
                        ks, vs);
            if (cb >= 0) {
                if (i8 || i4r) {
                    std::memcpy((uint8_t*)kv->data + cb + h * kvv.sh,
                                (const uint8_t*)hkv.data + hb + h * hv.sh, (size_t)rowe);
                } else {
                    kv_put_head(kv, kvv, cb + h * kvv.sh, k, kx, kst.ds, v, vx, vst.ds, head_dim,
                                rbits, i8, ks, vs);
                }
            }
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ rope */
namespace {

/* NeoX pairs element i with i + rotary_dim/2; GPT-J ("interleaved") pairs 2i with 2i+1. The
 * checkpoint decides, so it is a parameter: the wrong one yields fluent text with broken position
 * sense, which is hard to notice.
 *
 * The multi-component modes pair like NeoX and differ in which position component drives each
 * frequency (i indexes the rot/2 frequencies):
 *   mrope   contiguous sections: frequencies [0, s0) take component 0, the next s1 component 1...
 *           (Qwen2-VL), all on one ladder theta^(-2i/rot).
 *   imrope  interleaved (Qwen3-VL): component 1 where i % 3 == 1 and i < 3*s1, component 2 where
 *           i % 3 == 2 and i < 3*s2, component 0 everywhere else; one ladder.
 *   axial   contiguous sections, each on its own ladder theta^(-2j/(2*s_c)) for its j-th
 *           frequency: the vision tower's 2-D rotary embedding over (row, column).
 * With one position component per token (rank-1 `positions`) every component is the same, and
 * mrope and imrope reduce to neox. */
enum { ROPE_NEOX = 0, ROPE_GPTJ = 1, ROPE_MROPE = 2, ROPE_IMROPE = 3, ROPE_AXIAL = 4 };

struct RopeFreq {
    int   comp[REF_HD_MAX / 2];
    float inv[REF_HD_MAX / 2];
};

/* The component and inverse frequency of each of the rot/2 frequencies. `den` is the width the base
 * ladder is measured in: `rot` for a `rotary` ladder (a partial rotary is a full rotation of its
 * own width), `head_dim` for the proportional `head` variant. The loop count and pairing still come
 * from `rot`; `axial` overrides `inv`. */
static int rope_freqs(int mode, int64_t rot, int64_t den, float theta, const int64_t* sec,
                      int n_sec, RopeFreq* f) {
    const int64_t half = rot / 2;
    if (half > REF_HD_MAX / 2) return RAD_E_UNSUPPORTED;
    int64_t start[8] = {}, total = 0;
    for (int c = 0; c < n_sec; ++c) { start[c] = total; total += sec[c]; }
    if ((mode == ROPE_MROPE || mode == ROPE_AXIAL) && n_sec > 0 && total != half)
        return RAD_E_SHAPE;
    for (int64_t i = 0; i < half; ++i) {
        int c = 0;
        float inv = 1.0f / ref_pow(theta, (float)(2 * i) / (float)den);
        if (n_sec > 0 && (mode == ROPE_MROPE || mode == ROPE_AXIAL)) {
            while (c + 1 < n_sec && i >= start[c + 1]) ++c;
            if (mode == ROPE_AXIAL) {
                const int64_t j = i - start[c];
                inv = 1.0f / ref_pow(theta, (float)(2 * j) / (float)(2 * sec[c]));
            }
        } else if (n_sec >= 3 && mode == ROPE_IMROPE) {
            if (i % 3 == 1 && i < 3 * sec[1]) c = 1;
            else if (i % 3 == 2 && i < 3 * sec[2]) c = 2;
        }
        f->comp[i] = c;
        f->inv[i] = inv;
    }
    return RAD_OK;
}

static void rope_head(const RadTensor* t, int64_t base, int64_t ds, int64_t rot, int mode,
                      const RopeFreq& f, const float* pos, float magnitude = 1.0f,
                      int inverse = 0) {
    const int64_t half = rot / 2;
    for (int64_t i = 0; i < half; ++i) {
        const float ang = pos[f.comp[i]] * f.inv[i];
        const float c = ref_cos(ang) * magnitude;
        float s = ref_sin(ang) * magnitude;
        if (inverse) s = -s;
        const int64_t i0 = (mode == ROPE_GPTJ) ? 2 * i : i;
        const int64_t i1 = (mode == ROPE_GPTJ) ? 2 * i + 1 : i + half;
        const float x0 = ldt(t, base + i0 * ds), x1 = ldt(t, base + i1 * ds);
        stt(t, base + i0 * ds, x0 * c - x1 * s);
        stt(t, base + i1 * ds, x0 * s + x1 * c);
    }
}

/* A position as the rotation reads it, divided by the position scale in f32: an integer operand's
 * value, or a float operand's own value (a fractional coordinate, such as a video decoder's
 * normalised grid already multiplied by 2 pi). */
static inline float rope_pos(const RadTensor* pos, int64_t off, float div) {
    const uint32_t dt = pos->dtype;
    const bool flt = dt == RAD_F32 || dt == RAD_BF16 || dt == RAD_F16;
    return (flt ? ld_dt(dt, pos->data, off) : (float)ld_int(dt, pos->data, off)) / div;
}

/* "11 11 10" -> {11, 11, 10}. Absent is no sections. */
static int rope_sections(const RadArgs* a, int64_t* sec) {
    const char* v = p_str(a, "sections", nullptr);
    int n = 0;
    while (v && *v && n < 8) {
        char* end = nullptr;
        const long long x = std::strtoll(v, &end, 10);
        if (end == v) break;
        if (x <= 0) return -1;
        sec[n++] = x;
        v = end;
    }
    return n;
}

/* `ladder` names the width the base frequency ladder is measured in (see rope_freqs): absent or
 * `rotary` divides by `rot`, `head` by `head_dim`. An unknown value is refused, since a mistyped
 * ladder would silently give wrong angles. */
static int rope_ladder(const RadArgs* a, int64_t rot, int64_t head_dim, int64_t* den) {
    const char* lad = p_str(a, "ladder", nullptr);
    if (!lad) { *den = rot; return RAD_OK; }
    if (!std::strcmp(lad, "rotary")) { *den = rot; return RAD_OK; }
    if (!std::strcmp(lad, "head")) {
        if (head_dim <= 0) return RAD_E_SHAPE;
        *den = head_dim;
        return RAD_OK;
    }
    return RAD_E_UNSUPPORTED;
}

}  /* namespace */

/* Ministral 3's query multiplier, applied after rotary and rounded to the activation dtype
 * before the product. Only the supplied query slice is changed; keys and values stay intact. */
int ref_position_scale(const RadArgs* a, RadStream) {
    if (!have(a, 2)) return RAD_E_INVAL;
    const RadTensor *x = &a->t[0], *pos = &a->t[1];
    // M in the resolved geometry is a capacity band; issued views carry the active rows.
    const int64_t M = x->rank == 2 ? x->shape[0] : 0;
    const int64_t n = p_int(a, "n", 0), orig = p_int(a, "original", 0);
    const float beta = p_f32(a, "beta", -1);
    if (M <= 0 || M > p_int(a, "M", 0) || n <= 0 || orig <= 0 || !std::isfinite(beta) || beta < 0 ||
        x->rank != 2 || x->shape[0] < M || x->shape[1] != n || pos->rank != 1 || numel(pos) < M)
        return RAD_E_SHAPE;
    if (pos->dtype != RAD_I32 || (x->dtype != RAD_BF16 && x->dtype != RAD_F32)) return RAD_E_DTYPE;
    /* Validate all positions before writing: an invalid batch must not leave a partial result. */
    for (int64_t r = 0; r < M; ++r)
        if (ld_int(pos->dtype, pos->data, offlin(pos, r)) < 0) return RAD_E_INVAL;
    REF_PAR_FOR(M * n)
    for (int64_t r = 0; r < M; ++r) {
        const int64_t p = ld_int(pos->dtype, pos->data, offlin(pos, r));
        const float scale = round_dt(x->dtype, 1.0f + beta * std::log(1.0f + (float)(p / orig)));
        for (int64_t j = 0; j < n; ++j) {
            const int64_t at = rowoff(x, r, n) + j * laststride(x);
            stt(x, at, ldt(x, at) * scale);
        }
    }
    return RAD_OK;
}

int ref_rope(const RadArgs* a, RadStream) {
    if (!have(a, 2)) return RAD_E_INVAL;
    const RadTensor *qkv = &a->t[0], *pos = &a->t[1];

    const int64_t head_dim  = p_int(a, "head_dim", 0);
    const int64_t n_head    = p_int(a, "n_head", 0);
    const int64_t n_head_kv = p_int(a, "n_head_kv", 0);
    const float   theta     = p_f32(a, "theta", 10000.0f);
    const float   rscale    = p_f32(a, "scale", 1.0f);
    static const char* kModes[] = { "neox", "gptj", "mrope", "imrope", "axial" };
    const int mode = p_enum(a, "mode", kModes, 5, -1);
    if (mode < 0) return RAD_E_UNSUPPORTED;
    int64_t rot = p_int(a, "rotary_dim", head_dim);
    if (head_dim <= 0 || n_head <= 0 || n_head_kv < 0 || rot <= 0 || rot > head_dim || (rot & 1))
        return RAD_E_SHAPE;
    int64_t den;
    RAD_REF_TRY(rope_ladder(a, rot, head_dim, &den));

    int64_t sec[8] = {};
    const int n_sec = rope_sections(a, sec);
    if (n_sec < 0) return RAD_E_SHAPE;
    /* Positions: [M] is one component per token; [C, M] is C components, component-major. */
    const bool multi = pos->rank >= 2;
    const int64_t n_comp = multi ? pos->shape[0] : 1;
    const int64_t M = multi ? pos->shape[1] : numel(pos);
    if (multi) {
        if (mode == ROPE_NEOX || mode == ROPE_GPTJ || n_sec <= 0) return RAD_E_SHAPE;
        const int64_t need = mode == ROPE_IMROPE ? 3 : n_sec;
        if (n_comp < need || n_comp > 8) return RAD_E_SHAPE;
    }
    /* The proportional ladder (`head`) is HF's: the rotation spans the whole head, pair i being
     * (i, i + head_dim/2), and frequencies past rotary_dim/2 are zero so those pairs do not turn.
     * A rotary of rotary_dim's own width, pairing (i, i + rot/2), would turn other channels. */
    const int64_t nfreq = rot / 2;
    const int64_t rot_off = p_int(a, "rotary_offset", 0);
    const int64_t inverse = p_int(a, "inverse", 0);
    if (inverse != 0 && inverse != 1) return RAD_E_INVAL;
    if (rot_off < 0 || rot_off + rot > head_dim) return RAD_E_SHAPE;
    if (den == head_dim && rot < head_dim && rot_off != 0) return RAD_E_SHAPE;
    if (den == head_dim && rot < head_dim && !multi && mode == ROPE_NEOX) rot = head_dim;
    RopeFreq f;
    RAD_REF_TRY(rope_freqs(mode, rot, den, theta, sec, multi ? n_sec : 0, &f));
    const RadYarn yarn = rad_yarn_args(a);
    if (!rad_yarn_valid(yarn)) return RAD_E_INVAL;
    if (yarn.factor != 0.0f) {
        if (mode == ROPE_AXIAL || rscale != 1.0f) return RAD_E_UNSUPPORTED;
        for (int64_t i = 0; i < rot / 2; ++i) f.inv[i] = yarn.frequency(f.inv[i], (int)i);
    }
    const RadLlama3 l3 = rad_llama3_args(a);
    if (!rad_llama3_valid(l3) || (l3.factor != 0.0f && yarn.factor != 0.0f)) return RAD_E_INVAL;
    if (l3.factor != 0.0f) {
        if (mode == ROPE_AXIAL || multi) return RAD_E_UNSUPPORTED;
        for (int64_t i = 0; i < rot / 2; ++i) f.inv[i] = l3.frequency(f.inv[i]);
    }
    for (int64_t i = nfreq; i < rot / 2; ++i) f.inv[i] = 0.0f;

    const int64_t stride_row = (n_head + 2 * n_head_kv) * head_dim;
    if (M <= 0 || numel(qkv) < M * stride_row) return RAD_E_SHAPE;
    const int64_t rs = row_stride(qkv, stride_row);
    const int64_t ds = laststride(qkv);
    const int64_t pcs = multi ? pos->stride[0] : 0, pms = multi ? pos->stride[1] : 0;

    REF_PAR_FOR(M * stride_row)
    for (int64_t m = 0; m < M; ++m) {
        float p[8];
        const float div = rscale != 0.0f ? rscale : 1.0f;
        if (multi) {
            for (int64_t c = 0; c < n_comp; ++c) p[c] = rope_pos(pos, c * pcs + m * pms, div);
        } else {
            const float one = rope_pos(pos, offlin(pos, m), div);
            for (int c = 0; c < 8; ++c) p[c] = one;
        }
        const int64_t row = m * rs;
        /* Q heads then K heads; the V heads after them are left alone. */
        for (int64_t h = 0; h < n_head + n_head_kv; ++h)
            rope_head(qkv, row + (h * head_dim + rot_off) * ds, ds, rot, mode, f, p,
                      yarn.magnitude, (int)inverse);
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ qk_norm_rope */
/* QK-norm and rotation in one op: an RMS norm over each head_dim-wide q and k head against its own
 * gain vector, then RoPE. `v_norm` 1 also RMS-norms each v head with unit gain and no rotation
 * (Gemma 4's weightless value norm); otherwise v heads are untouched. An absent gain is a unit
 * gain, without `wadd` (a video decoder's weightless q and k norms); `rotary_dim` 0 is the norm
 * alone, and then `positions` may be absent.
 *
 * The norm output is rounded to the tensor's dtype before the rotation, as the unfused pair does;
 * libr4d's r4d_qk_norm_rope_gate matches this. A fused kernel keeping f32 across the seam would be
 * half a ULP better and fail the comparison. */
int ref_qk_norm_rope(const RadArgs* a, RadStream) {
    if (!a || !a->t || a->n_t < 4 || !t_in(a, 0)) return RAD_E_INVAL;
    const RadTensor *qkv = &a->t[0], *pos = t_in(a, 1), *qw = t_in(a, 2), *kw = t_in(a, 3);

    const int64_t head_dim  = p_int(a, "head_dim", 0);
    const int64_t n_head    = p_int(a, "n_head", 0);
    const int64_t n_head_kv = p_int(a, "n_head_kv", 0);
    const float   theta     = p_f32(a, "theta", 10000.0f);
    const float   eps       = p_f32(a, "eps", 1e-6f);
    const float   rscale    = p_f32(a, "scale", 1.0f);
    const float   wadd      = p_f32(a, "wadd", 0.0f);
    const int     v_norm    = (int)p_int(a, "v_norm", 0);
    /* `gptj_blocks` is `blocks` with each section's pairs adjacent, (start + 2j, start + 2j + 1):
     * the complex-number form of Qwen-Image's 3-axis rotary. `imrope` is `rope`'s interleaved
     * M-RoPE over NeoX pairs, after the norm (Qwen3-VL text attention). `axial` is `rope`'s axial
     * form (a 3-axis video rotary over NeoX pairs), its section ladders applied with rank-1
     * positions too, every component then being that one position. */
    static const char* kModes[] = { "neox", "gptj", "blocks", "gptj_blocks", "imrope", "axial" };
    const int mode = p_enum(a, "mode", kModes, 6, 0);
    if (mode < 0) return RAD_E_UNSUPPORTED;
    const bool blocks = mode == 2 || mode == 3;
    const bool adjacent = mode == 3;
    const bool im = mode == 4;
    const bool axial = mode == 5;
    int64_t rot = p_int(a, "rotary_dim", head_dim);
    if (head_dim <= 0 || n_head <= 0 || n_head_kv < 0 || rot < 0 || rot > head_dim || (rot & 1))
        return RAD_E_SHAPE;
    if ((qw && numel(qw) < head_dim) || (kw && numel(kw) < head_dim)) return RAD_E_SHAPE;
    const bool turn = rot > 0;
    if (turn && !pos) return RAD_E_INVAL;

    /* Blocks: section c is `sec[c]` rotary pairs over its own run of 2 * sec[c] channels, paired
     * (start + j, start + sec[c] + j) and turned by position component comps[c] at
     * theta^(-j / sec[c]), i.e. a complete neox rotary of its own width. The sections fill the
     * rotated prefix exactly. Positions are [C, M], component-major. */
    int64_t sec[8] = {}, comp[8] = {};
    int n_sec = 0;
    if (turn && (im || axial)) {
        n_sec = rope_sections(a, sec);
        if (n_sec < (im ? 3 : 1)) return RAD_E_SHAPE;
    }
    if (turn && blocks) {
        n_sec = rope_sections(a, sec);
        if (n_sec <= 0) return RAD_E_SHAPE;
        int64_t total = 0;
        for (int c = 0; c < n_sec; ++c) { total += sec[c]; comp[c] = c; }
        if (2 * total != rot) return RAD_E_SHAPE;
        if (const char* cs = p_str(a, "comps", nullptr)) {
            int k = 0;
            for (const char* v = cs; *v && k < 8; ) {
                char* end = nullptr;
                const long long x = std::strtoll(v, &end, 10);
                if (end == v) break;
                comp[k++] = x;
                v = end;
            }
            if (k != n_sec) return RAD_E_SHAPE;
        }
    }
    const int64_t stride_row = (n_head + 2 * n_head_kv) * head_dim;
    const bool multi = pos && pos->rank >= 2;
    const int64_t n_comp = multi ? pos->shape[0] : 1;
    const int64_t M = !pos ? rows_of(qkv, stride_row) : multi ? pos->shape[1] : numel(pos);
    if (turn) {
        if (multi && !blocks && !im && !axial) return RAD_E_SHAPE;
        if (multi && n_comp > 8) return RAD_E_SHAPE;
        if (multi && im && n_comp < 3) return RAD_E_SHAPE;
        if (multi && axial && n_comp < n_sec) return RAD_E_SHAPE;
        for (int c = 0; blocks && c < n_sec; ++c)
            if (comp[c] < 0 || comp[c] >= n_comp || comp[c] >= 8) return RAD_E_SHAPE;
    }
    const int64_t pcs = multi ? pos->stride[0] : 0, pms = multi ? pos->stride[1] : 0;

    if (M <= 0 || numel(qkv) < M * stride_row) return RAD_E_SHAPE;
    const int64_t rs = row_stride(qkv, stride_row);
    const int64_t ds = laststride(qkv);
    RopeFreq f;
    /* No `ladder` parameter here: the fused norm+rope measures by `rot`. */
    if (turn && im)
        RAD_REF_TRY(rope_freqs(ROPE_IMROPE, rot, rot, theta, sec, multi ? n_sec : 0, &f));
    else if (turn && axial)
        RAD_REF_TRY(rope_freqs(ROPE_AXIAL, rot, rot, theta, sec, n_sec, &f));
    else if (turn)
        RAD_REF_TRY(rope_freqs(blocks ? 0 : mode, rot, rot, theta, nullptr, 0, &f));
    const int pair_mode = im ? (int)ROPE_IMROPE : axial ? (int)ROPE_AXIAL : mode;

    /* RMS-norms one head in place, against gain `w` (+ wadd), or unit gain without one. */
    auto norm_head = [&](int64_t base, const RadTensor* w) {
        float ss = 0.0f;
        for (int64_t d = 0; d < head_dim; ++d) {
            const float x = ldt(qkv, base + d * ds);
            ss += x * x;
        }
        const float sc = 1.0f / std::sqrt(ss / (float)head_dim + eps);
        for (int64_t d = 0; d < head_dim; ++d) {
            const float x = ldt(qkv, base + d * ds) * sc;
            stt(qkv, base + d * ds, w ? x * (ldt(w, d * laststride(w)) + wadd) : x);
        }
    };

    REF_PAR_FOR(M * stride_row)
    for (int64_t m = 0; m < M; ++m) {
        float p[8];
        const float div = rscale != 0.0f ? rscale : 1.0f;
        if (turn && multi) {
            for (int64_t c = 0; c < n_comp && c < 8; ++c)
                p[c] = rope_pos(pos, c * pcs + m * pms, div);
        } else if (turn) {
            const float one = rope_pos(pos, offlin(pos, m), div);
            for (int c = 0; c < 8; ++c) p[c] = one;
        }
        const int64_t row = m * rs;
        for (int64_t h = 0; h < n_head + n_head_kv; ++h) {
            const int64_t base = row + h * head_dim * ds;
            norm_head(base, h < n_head ? qw : kw);
            if (!turn) continue;
            if (!blocks) {
                rope_head(qkv, base, ds, rot, pair_mode, f, p);
                continue;
            }
            int64_t start = 0;
            for (int c = 0; c < n_sec; ++c) {
                for (int64_t j = 0; j < sec[c]; ++j) {
                    const float inv = 1.0f / ref_pow(theta, (float)j / (float)sec[c]);
                    const float ang = p[comp[c]] * inv;
                    const float cs = ref_cos(ang), sn = ref_sin(ang);
                    const int64_t i0 = adjacent ? start + 2 * j : start + j;
                    const int64_t i1 = adjacent ? start + 2 * j + 1 : start + sec[c] + j;
                    const float x0 = ldt(qkv, base + i0 * ds), x1 = ldt(qkv, base + i1 * ds);
                    stt(qkv, base + i0 * ds, x0 * cs - x1 * sn);
                    stt(qkv, base + i1 * ds, x0 * sn + x1 * cs);
                }
                start += 2 * sec[c];
            }
        }
        for (int64_t h = 0; v_norm && h < n_head_kv; ++h)
            norm_head(row + (n_head + n_head_kv + h) * head_dim * ds, nullptr);
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ attn_local_rel */
/* Local attention with a relative-position term: Gemma 4's audio (USM conformer) attention.
 *
 * Query row i of a cu_seqlens segment sees the key rows j of the same segment with
 * 0 <= i - j <= left (`right` must be 0). Per head:
 *
 *   qf[d]  = q[i,d] * (head_dim^-0.5 / ln 2) * softplus(pds[d])
 *   logit  = sum_d qf[d] * k[j,d] * (ln(1 + e) / ln 2)  +  sum_d qf[d] * relk[i - j, d]
 *   logit  = softcap * tanh(logit / softcap)
 *
 * then a softmax over those keys and the weighted sum of v, all in f32 and rounded once. `relk`
 * is [left + 1, n_head * head_dim]: row d is the projected relative position for distance d.
 *
 * The upstream model computes this in 12-query blocks over 24-key windows with Transformer-XL's
 * rel_shift; keys outside 0 <= i - j <= left get a -1e9 logit and zero weight there, so this
 * sliding form is the same function. softplus(pds) is rounded to the weight's dtype before use,
 * as upstream evaluates it on the bf16 parameter. */
int ref_attn_local_rel(const RadArgs* a, RadStream) {
    if (!have(a, 7)) return RAD_E_INVAL;
    const RadTensor *q = &a->t[0], *k = &a->t[1], *v = &a->t[2], *rk = &a->t[3];
    const RadTensor *pds = &a->t[4], *cu = &a->t[5], *o = &a->t[6];
    const int64_t D = p_int(a, "head_dim", 0), H = p_int(a, "n_head", 0);
    const int64_t L = p_int(a, "left", 0), R = p_int(a, "right", 0);
    const int64_t cdiv = p_int(a, "cu_div", 1);
    const float cap = p_f32(a, "softcap", 0.0f);
    if (D <= 0 || H <= 0 || L < 0 || cdiv <= 0 || !(cap > 0.0f)) return RAD_E_SHAPE;
    if (R != 0) return RAD_E_UNSUPPORTED;
    if (D > REF_HD_MAX || L + 1 > REF_HD_MAX) return RAD_E_UNSUPPORTED;
    const int64_t W = H * D;
    if (numel(pds) < D || numel(rk) < (L + 1) * W) return RAD_E_SHAPE;
    const int64_t S = numel(cu) - 1;
    if (S <= 0) return RAD_E_SHAPE;
    const int64_t Mq = rows_of(q, W), Mk = rows_of(k, W), Mv = rows_of(v, W), Mo = rows_of(o, W);
    if (Mq <= 0 || Mo <= 0 || cu_at(cu, S) <= cu_at(cu, 0)) return RAD_E_SHAPE;   /* zero rows */

    const float qs = (float)(1.0 / std::sqrt((double)D) / std::log(2.0));
    const float ks = (float)(std::log(1.0 + std::exp(1.0)) / std::log(2.0));
    float spd[REF_HD_MAX];
    for (int64_t d = 0; d < D; ++d)
        spd[d] = round_dt(pds->dtype, act_softplus(ldt(pds, d * laststride(pds)), 20.0f));

    for (int64_t s = 0; s < S; ++s) {
        const int64_t c0 = cu_at(cu, s);
        const int64_t c1 = cu_at(cu, s + 1);
        if (c0 % cdiv || c1 % cdiv || c1 < c0) return RAD_E_SHAPE;
        const int64_t t0 = c0 / cdiv, t1 = c1 / cdiv;
        if (t1 > Mq || t1 > Mk || t1 > Mv || t1 > Mo) return RAD_E_SHAPE;

        REF_PAR_FOR((t1 - t0) * H * D * (L + R + 1))
        for (int64_t ih = 0; ih < (t1 - t0) * H; ++ih) {
            const int64_t i = t0 + ih / H, h = ih % H;
            float qf[REF_HD_MAX], lg[REF_HD_MAX], acc[REF_HD_MAX];
            const int64_t qb = rowoff(q, i, W) + h * D * laststride(q);
            for (int64_t d = 0; d < D; ++d) qf[d] = ldt(q, qb + d * laststride(q)) * qs * spd[d];
            const int64_t j0 = i - L > t0 ? i - L : t0;
            float mx = -INFINITY;
            for (int64_t j = j0; j <= i; ++j) {
                const int64_t kb = rowoff(k, j, W) + h * D * laststride(k);
                const int64_t rb = rowoff(rk, i - j, W) + h * D * laststride(rk);
                float ac = 0.0f, bd = 0.0f;
                for (int64_t d = 0; d < D; ++d) {
                    ac += qf[d] * (ldt(k, kb + d * laststride(k)) * ks);
                    bd += qf[d] * ldt(rk, rb + d * laststride(rk));
                }
                const float x = cap * ref_tanh((ac + bd) / cap);
                lg[j - j0] = x;
                mx = x > mx ? x : mx;
            }
            float sum = 0.0f;
            for (int64_t j = j0; j <= i; ++j) {
                lg[j - j0] = ref_exp(lg[j - j0] - mx);
                sum += lg[j - j0];
            }
            for (int64_t d = 0; d < D; ++d) acc[d] = 0.0f;
            for (int64_t j = j0; j <= i; ++j) {
                const float p = lg[j - j0] / sum;
                const int64_t vb = rowoff(v, j, W) + h * D * laststride(v);
                for (int64_t d = 0; d < D; ++d) acc[d] += p * ldt(v, vb + d * laststride(v));
            }
            const int64_t ob = rowoff(o, i, W) + h * D * laststride(o);
            for (int64_t d = 0; d < D; ++d) stt(o, ob + d * laststride(o), acc[d]);
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ rope_table */
/* The cos/sin plane a fused prologue reads instead of theta, written at each position's own row of
 * a [max_ctx, rot] table: cos in the first rot/2 values of a row, sin in the second.
 *
 * The angles must match `rope`'s to the last operation; any other construction gives subtly wrong
 * positions. Only rows named by `positions` are written; a negative position writes nothing. */
int ref_rope_table(const RadArgs* a, RadStream) {
    if (!have(a, 2)) return RAD_E_INVAL;
    const RadTensor *pos = &a->t[0], *cs = &a->t[1];
    const int64_t rot      = p_int(a, "rot", 0);
    const int64_t head_dim = p_int(a, "head_dim", 0);
    const float   theta = p_f32(a, "theta", 10000.0f);
    const float   rscale = p_f32(a, "scale", 1.0f);
    if (rot < 2 || (rot & 1)) return RAD_E_SHAPE;
    int64_t den;
    RAD_REF_TRY(rope_ladder(a, rot, head_dim, &den));
    const int64_t M = numel(pos);
    if (M <= 0 || numel(cs) % rot) return RAD_E_SHAPE;
    const int64_t rows = numel(cs) / rot;
    const int64_t half = rot / 2;

    const RadYarn yarn = rad_yarn_args(a);
    if (!rad_yarn_valid(yarn) || (yarn.factor != 0.0f && rscale != 1.0f)) return RAD_E_INVAL;
    REF_PAR_FOR(M * rot)
    for (int64_t m = 0; m < M; ++m) {
        const int64_t pp = ld_int(pos->dtype, pos->data, offlin(pos, m));
        if (pp < 0 || pp >= rows) continue;
        const float p = (float)pp / (rscale != 0.0f ? rscale : 1.0f);
        for (int64_t i = 0; i < half; ++i) {
            const float inv = yarn.frequency(1.0f / ref_pow(theta, (float)(2 * i) / (float)den),
                                             (int)i);
            const float ang = p * inv;
            stt(cs, offlin(cs, pp * rot + i),        ref_cos(ang) * yarn.magnitude);
            stt(cs, offlin(cs, pp * rot + half + i), ref_sin(ang) * yarn.magnitude);
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ rope_rows */
/* Rotary embedding from a rope_table plane over a window of each head: columns [off, off+rot) of
 * every head_dim-wide head of x [M, n_head*head_dim], in place. "gptj" pairs adjacent columns,
 * "neox" pairs i with i + rot/2. The pair (a, b) times (c + i s) is (a c - b s, a s + b c) in f32,
 * rounded once to x's dtype; `inverse` 1 conjugates (s -> -s), which undoes the rotation. A row
 * whose position is negative or past the table is left as it is. DeepSeek-V4 rotates the last 64
 * of each 512-wide head and un-rotates the attention output the same way. */
int ref_rope_rows(const RadArgs* a, RadStream) {
    if (!have(a, 3)) return RAD_E_INVAL;
    const RadTensor &x = a->t[0], &cs = a->t[1], &pos = a->t[2];
    const int64_t nh = p_int(a, "n_head", 0), hd = p_int(a, "head_dim", 0);
    const int64_t rot = p_int(a, "rot", 0), off = p_int(a, "off", -1);
    const int64_t inv = p_int(a, "inverse", -1);
    const char* mode = p_str(a, "mode", "");
    const bool gptj = !std::strcmp(mode, "gptj");
    if (!gptj && std::strcmp(mode, "neox")) return RAD_E_UNSUPPORTED;
    if (nh < 1 || hd < 2 || rot < 2 || (rot & 1) || off < 0 || off + rot > hd ||
        (inv != 0 && inv != 1))
        return RAD_E_SHAPE;
    if (x.rank != 2 || x.shape[0] < 1 || x.shape[1] != nh * hd ||
        cs.rank != 2 || cs.shape[1] != rot || numel(&pos) != x.shape[0])
        return RAD_E_SHAPE;
    const int64_t M = x.shape[0], rows = cs.shape[0], half = rot / 2;
    const float sign = inv ? -1.0f : 1.0f;
    REF_PAR_FOR(M * nh * hd)
    for (int64_t m = 0; m < M; ++m) {
        const int64_t p = ld_int(pos.dtype, pos.data, offlin(&pos, m));
        if (p < 0 || p >= rows) continue;
        const int64_t cb = rowoff(&cs, p, rot), css = laststride(&cs);
        const int64_t xb = rowoff(&x, m, nh * hd), xs = laststride(&x);
        for (int64_t h = 0; h < nh; ++h)
            for (int64_t i = 0; i < half; ++i) {
                const int64_t ia = h * hd + off + (gptj ? 2 * i : i);
                const int64_t ib = gptj ? ia + 1 : ia + half;
                const float c = ldt(&cs, cb + i * css), s = sign * ldt(&cs, cb + (half + i) * css);
                const float va = ldt(&x, xb + ia * xs), vb = ldt(&x, xb + ib * xs);
                stt(&x, xb + ia * xs, va * c - vb * s);
                stt(&x, xb + ib * xs, va * s + vb * c);
            }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ qsa_block_key */
/* The QSA indexer's compressed key (docs/OPS.md, docs/QSA.md): for each of M blocks,
 *
 *   pooled = mean of the block's `ratio` rows of k, accumulated in f32 and rounded to k's dtype
 *   normed = pooled * rsqrt(mean(pooled^2) + eps) * (wadd + w)
 *   out    = NeoX rotary of normed's first `rotary_dim` lanes at the block's position, the rest
 *            passed through, rounded once at the store
 *
 * The rounding after the mean is the upstream model's (`.float().mean(dim=1).to(dtype)`). The
 * block's position is `pos[b]` (a [>= M, 1 or 3] list holds a block's components side by side,
 * read under `mode` mrope/imrope and `sections`), or `pos0 + b*ratio` without one. `page[b]`, when
 * given, is the output row; a negative entry writes nothing. The rotary is `rope`'s ladder, with
 * YaRN's blend and magnitude when its coefficients are given. */
int ref_qsa_block_key(const RadArgs* a, RadStream) {
    const RadTensor* k = t_in(a, 0);
    const RadTensor* w = t_in(a, 1);
    const RadTensor* page = t_in(a, 2);
    const RadTensor* pos = t_in(a, 3);
    const RadTensor* out = t_in(a, 4);
    if (!k || !w || !out) return RAD_E_INVAL;
    const int64_t n = p_int(a, "n", 0), ratio = p_int(a, "ratio", 0);
    const int64_t rot = p_int(a, "rotary_dim", 0), pos0 = p_int(a, "pos0", -1);
    if (n <= 0 || n > REF_HD_MAX || ratio <= 0 || (pos0 < 0 && !pos)) return RAD_E_INVAL;
    if (rot < 0 || rot > n || (rot & 1)) return RAD_E_SHAPE;
    if (p_int(a, "block_size", ratio) != ratio) return RAD_E_SHAPE;
    if (k->rank != 2 || out->rank < 2 || out->shape[0] < 1) return RAD_E_SHAPE;
    const int64_t M = page ? numel(page) : out->shape[0];
    if (M < 1 || numel(out) / out->shape[0] != n) return RAD_E_SHAPE;
    if (k->shape[0] != M * ratio || k->shape[1] != n || numel(w) < n) return RAD_E_SHAPE;
    const bool pos2 = pos && pos->rank == 2;
    if (pos && (pos2 ? pos->shape[0] < M : numel(pos) < M)) return RAD_E_SHAPE;

    const float eps = p_f32(a, "eps", 1e-6f), wadd = p_f32(a, "wadd", 1.0f);
    const float theta = p_f32(a, "theta", 10000.0f), rscale = p_f32(a, "scale", 1.0f);
    static const char* kModes[] = { "neox", "mrope", "imrope" };
    const int mi = p_enum(a, "mode", kModes, 3, 0);
    if (mi < 0) return RAD_E_UNSUPPORTED;
    const int mode = mi == 1 ? ROPE_MROPE : mi == 2 ? ROPE_IMROPE : ROPE_NEOX;
    int64_t sec[8] = {};
    const int n_sec = rope_sections(a, sec);
    if (n_sec < 0 || n_sec > 3) return RAD_E_SHAPE;
    /* Multiple components need a mode, its sections and three columns of `pos`; otherwise every
     * frequency reads the block's single position, which reduces every mode to NeoX. */
    const bool mc = mode != ROPE_NEOX && n_sec > 0 && pos2 && pos->shape[1] >= 3;
    const RadYarn yarn = rad_yarn_args(a);
    if (!rad_yarn_valid(yarn) || (yarn.factor != 0.0f && (rot <= 0 || rscale != 1.0f)))
        return RAD_E_INVAL;
    RopeFreq f;
    RAD_REF_TRY(rope_freqs(mc ? mode : ROPE_NEOX, rot, rot, theta, sec, mc ? n_sec : 0, &f));
    for (int64_t i = 0; i < rot / 2; ++i) f.inv[i] = yarn.frequency(f.inv[i], (int)i);
    bool dup_page = false;
    if (page) {
        std::vector<int64_t> seen;
        seen.reserve((size_t)M);
        for (int64_t b = 0; b < M; ++b) {
            const int64_t orow = ld_int(page->dtype, page->data, offlin(page, b));
            if (orow >= out->shape[0]) return RAD_E_SHAPE;
            if (orow >= 0) seen.push_back(orow);
        }
        std::sort(seen.begin(), seen.end());
        dup_page = std::adjacent_find(seen.begin(), seen.end()) != seen.end();
    }

    auto run_row = [&](int64_t b) {
        const int64_t orow = page ? ld_int(page->dtype, page->data, offlin(page, b)) : b;
        if (orow < 0) return;
        float x[REF_HD_MAX], y[REF_HD_MAX];
        double ss = 0.0;
        for (int64_t t = 0; t < n; ++t) {
            float acc = 0.0f;
            for (int64_t j = 0; j < ratio; ++j) acc += ldt(k, offlin(k, (b * ratio + j) * n + t));
            x[t] = round_dt(k->dtype, acc / (float)ratio);
            ss += (double)x[t] * x[t];
        }
        const float inv = 1.0f / std::sqrt((float)(ss / (double)n) + eps);
        for (int64_t t = 0; t < n; ++t) y[t] = x[t] * inv * (wadd + ldt(w, offlin(w, t)));
        float p[3] = {};
        for (int c = 0; c < (mc ? 3 : 1); ++c) {
            const int64_t bp = !pos ? pos0 + b * ratio
                             : ld_int(pos->dtype, pos->data,
                                      offlin(pos, pos2 ? b * pos->shape[1] + c : b));
            p[c] = (float)bp / (rscale != 0.0f ? rscale : 1.0f);
        }
        const int64_t half = rot / 2;
        for (int64_t i = 0; i < half; ++i) {
            const float ang = p[f.comp[i]] * f.inv[i];
            const float c = ref_cos(ang) * yarn.magnitude, s = ref_sin(ang) * yarn.magnitude;
            const float x0 = y[i], x1 = y[half + i];
            y[i] = x0 * c - x1 * s;
            y[half + i] = x0 * s + x1 * c;
        }
        for (int64_t t = 0; t < n; ++t) stt(out, offlin(out, orow * n + t), y[t]);
    };
    if (dup_page) {
        for (int64_t b = 0; b < M; ++b) run_row(b);
    } else {
        REF_PAR_FOR(M * n * ratio)
        for (int64_t b = 0; b < M; ++b) run_row(b);
    }
    return RAD_OK;
}

int ref_attn_umt5(const RadArgs* a, RadStream) {
    if (!have(a, 6)) return RAD_E_INVAL;
    const RadTensor *q = &a->t[0], *k = &a->t[1], *v = &a->t[2];
    const RadTensor *cu = &a->t[3], *bias = &a->t[4], *out = &a->t[5];
    const RadTensor* matrices[] = { q, k, v, out };
    if (cu->rank != 1 || cu->shape[0] < 2) return RAD_E_SHAPE;
    const int64_t heads = p_int(a, "heads", 0), segments = cu->shape[0] - 1;
    int64_t rows = 0;
    const int status = rad_umt5::validate(matrices, cu, bias, heads, segments, rows);
    if (status < 0) return status;
    if (cu_at(cu, 0) != 0 || cu_at(cu, segments) != rows) return RAD_E_SHAPE;
    for (int64_t s = 0; s < segments; ++s) {
        const int64_t length = static_cast<int64_t>(cu_at(cu, s + 1)) - cu_at(cu, s);
        if (length < 1 || length > rad_umt5::max_tokens) return RAD_E_SHAPE;
    }
    auto bf_round = [](float x) { return bf16_to_f32(f32_to_bf16(x)); };
    constexpr int64_t hd = rad_umt5::head_width;
    REF_PAR_FOR(rows * heads * hd)
    for (int64_t h = 0; h < heads; ++h) {
        for (int64_t s = 0; s < segments; ++s) {
            const int64_t begin = cu_at(cu, s), end = cu_at(cu, s + 1);
            for (int64_t i = begin; i < end; ++i) {
                float scores[rad_umt5::max_tokens];
                float max_score = -INFINITY;
                const int64_t qb = i * q->stride[0] + h * hd;
                for (int64_t j = begin; j < end; ++j) {
                    const int64_t kb = j * k->stride[0] + h * hd;
                    float dot = 0.0f;
                    for (int64_t c = 0; c < hd; ++c) dot += ldt(q, qb + c) * ldt(k, kb + c);
                    const int r = rad_umt5::bucket(static_cast<int>(j - i));
                    const float logit = bf_round(bf_round(dot) + ldt(bias, r * bias->stride[0] + h));
                    scores[j - begin] = logit;
                    if (std::isnan(logit) || logit > max_score) max_score = logit;
                }
                const int64_t len = end - begin;
                float sum = 0.0f;
                for (int64_t j = 0; j < len; ++j) {
                    const float w = std::isnan(max_score) ? max_score
                                  : (max_score == -INFINITY ? 0.0f
                                     : (std::isinf(max_score) ? (scores[j] == max_score ? 1.0f : 0.0f)
                                                              : ref_exp(scores[j] - max_score)));
                    scores[j] = w;
                    sum += w;
                }
                float values[hd] = {};
                for (int64_t j = begin; j < end; ++j) {
                    const float prob = sum == 0.0f ? 0.0f : bf_round(scores[j - begin] / sum);
                    const int64_t vb = j * v->stride[0] + h * hd;
                    for (int64_t c = 0; c < hd; ++c) values[c] += prob * ldt(v, vb + c);
                }
                const int64_t ob = i * out->stride[0] + h * hd;
                for (int64_t c = 0; c < hd; ++c) stt(out, ob + c, values[c]);
            }
        }
    }
    return RAD_OK;
}
