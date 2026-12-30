/* avx_attn.cpp -- paged attention, dense attention, the KV write, and the rotary forms.
 *
 * Paged layout (libr4d's, stated in libref/ref_ops.h):
 *
 *     kv_cache[num_blocks, kv_heads, block_size, 2 * head_dim]      K then V inside a slot
 *
 * A flat slot s is block s / block_size, offset s % block_size. `block_table[seq, i]` holds the
 * block id of the sequence's i-th block; `slot_mapping[token]` is the flat slot a token writes.
 *
 * Mask. `seqused[s]` is the sequence's total key count including this step's queries, so query row
 * i of a q_len-row step is at position seqused[s] - q_len + i. One kernel thus serves decode
 * (q_len 1), speculative verify (q_len <= 64) and prefill chunks.
 *
 *   causal = 1   key j is visible when j <= pos
 *   causal = 0   key j is visible when j <  seqused[s]
 *   window > 0   causal: additionally pos - j < window; non-causal: |pos - j| < window (the
 *                two-sided reading documented by libr4d's h128 kernel).
 *
 * One pass over the cache. libref makes two passes (max, then exp-and-accumulate, recomputing every
 * dot) to avoid a context-sized buffer. Here the softmax is online and tiled (flash-attention
 * style): each tile's scores are computed once, the running maximum moves at tile boundaries, and
 * the accumulator is rescaled by exp(m_old - m_new). The final weights are mathematically the same
 * but the rescales add roundings, so results are not bit-exact with libref: ~1e-7 relative against
 * tolerances of 1e-4 (f32) / 2e-2 (bf16). The other choices match libref exactly:
 *
 *   Descales are applied per element: libref computes `dot += q[d] * (k[d] * kds)`, which differs
 *   from `dot(q, k) * kds`, so K rows are scaled by `kds` as they are widened (V by `vds`).
 *
 *   A row with no visible key is a zero row, not NaN, as in every kernel here. The checker
 *   compares the finiteness pattern first, so a mismatch is a hard failure.
 */
#include "avx_vec.h"
#include "avx_common.h"
#include "avx_isa.h"

#include <algorithm>
#include <vector>
#include "rad_yarn.h"
#include "rad_kv_i4r.h"

using namespace avx;

/* Widest supported head. The widest in use is an image VAE's single-head mid-block attention at
 * 1152 (Qwen-Image 2.1); wider heads return RAD_E_UNSUPPORTED. Same bound as libref. */
enum { AVX_HD_MAX = 2048 };

/* Keys per online-softmax tile, sized so a tile's scores and key rows stay in L1 with the query
 * and accumulator (at head_dim 128: 32 KiB of K plus the same of V). The cost curve is flat from
 * 32 to 128, so it is a constant, not a tunable. */
enum { AVX_KV_TILE = 64 };

struct KVView {
    const RadTensor* t;
    int64_t sb, sh, so, sd;   /* strides: block, kv head, slot offset, element */
    int64_t head_dim;
};

static KVView kv_view(const RadTensor* c, int64_t head_dim, int64_t block_size, int64_t kv_heads) {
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

/* One head of an operand widened to f32 and scaled by `mul` per element, which makes the descale
 * match libref exactly (see the header). */
static inline const float* head_f32(const RadTensor* t, int64_t base, int64_t ds, int64_t n,
                                    float mul, float* scr) {
    if (ds == 1) {
        if (mul == 1.0f) return row_f32_in(t->dtype, byte_at(t->data, t->dtype, base), scr, n);
        row_to_f32(t->dtype, byte_at(t->data, t->dtype, base), scr, n);
    } else {
        for (int64_t d = 0; d < n; ++d) scr[d] = ldt(t, base + d * ds);
    }
    if (mul != 1.0f) {
        const vf vm = vf_set1(mul);
        int64_t i = 0;
        for (; i + VF_N <= n; i += VF_N) vf_storeu(scr + i, vf_mul(vf_loadu(scr + i), vm));
        for (; i < n; ++i) scr[i] *= mul;
    }
    return scr;
}

/* The int8 cache (abi/rad_builder.h), as libref reads and writes it (ref_attn.cpp): a token's row
 * in a head is head_dim K codes, head_dim V codes and their two f16 scales. `row` is the row's
 * byte offset; `half` 0 is K, 1 V. */
static inline float kv_i8_scale(const void* cache, int64_t row, int64_t head_dim, int half) {
    uint16_t h;
    std::memcpy(&h, (const uint8_t*)cache + row + 2 * head_dim + 2 * half, sizeof h);
    return rad_f16_to_f32(h);
}
/* One head's K or V into its row: the scale is the head's absmax / 127 as an f16 (clamped at 515),
 * the codes round(x / scale) against the rounded scale, clamped to +-127. `x` is the head widened
 * to f32. */
static inline void kv_i8_put(void* cache, int64_t row, int64_t head_dim, int half, const float* x) {
    float am = 0.0f;
    for (int64_t d = 0; d < head_dim; ++d) am = std::fmax(am, std::fabs(x[d]));
    const uint16_t h = rad_f32_to_f16(std::fmin(am / 127.0f, 515.0f));
    const float sc = rad_f16_to_f32(h);
    int8_t* const c = (int8_t*)cache + row + half * head_dim;
    for (int64_t d = 0; d < head_dim; ++d) {
        const float r = sc > 0.0f ? std::nearbyint(x[d] / sc) : 0.0f;
        c[d] = std::isnan(r) ? (int8_t)0 : (int8_t)std::fmin(std::fmax(r, -127.0f), 127.0f);
    }
    std::memcpy((uint8_t*)cache + row + 2 * head_dim + 2 * half, &h, sizeof h);
}
static inline bool kv_i8_shape(const RadTensor* kv, int64_t head_dim) {
    return kv->rank == 4 && kv->shape[3] == 2 * head_dim + 4 && kv->stride[3] == 1;
}
/* The rotated int4 / int6 caches (abi/rad_kv_i4r.h, `bits` 4 or 6), as libref reads and writes
 * them: rad_kvr_row_bytes a token and head, K and V rotated and quantised. An attention over one
 * rotates each query once, reads keys and values as their levels in the rotated basis and
 * un-rotates each output row. */
static inline bool kv_i4r_shape(const RadTensor* kv, int64_t head_dim, int bits) {
    return kv->rank == 4 && kv->shape[3] == rad_kvr_row_bytes(head_dim, bits) &&
           kv->stride[3] == 1 && rad_kv_i4r_hd_ok(head_dim);
}

struct HeadStrides { int64_t rs, hs, ds; };
static inline HeadStrides head_strides(const RadTensor* t, int64_t heads, int64_t dim) {
    const int64_t ds = t->rank >= 2 ? t->stride[t->rank - 1] : 1;
    const int64_t hs = t->rank >= 3 ? t->stride[t->rank - 2] : dim * ds;
    return { row_stride(t, heads * dim), hs, ds };
}

struct BtStrides { int64_t max_blocks, rs, cs; };
static inline BtStrides bt_strides(const RadTensor* bt, int64_t n_seq) {
    const int64_t mb = bt->rank >= 2 ? bt->shape[bt->rank - 1] : numel(bt) / n_seq;
    return { mb, bt->rank >= 2 ? bt->stride[bt->rank - 2] : mb,
             bt->rank >= 2 ? bt->stride[bt->rank - 1] : 1 };
}

static inline void seq_pos(const RadTensor* cus, int64_t n_seq, int64_t q_len, int64_t tok,
                           int64_t* s_out, int64_t* qlen_out, int64_t* i_out) {
    if (cus) {
        int64_t s = 0;
        while (s + 1 < n_seq && ldi(cus, offlin(cus, s + 1)) <= tok) ++s;
        const int64_t beg = ldi(cus, offlin(cus, s));
        *s_out = s;
        *qlen_out = ldi(cus, offlin(cus, s + 1)) - beg;
        *i_out = tok - beg;
    } else {
        const int64_t s = tok / q_len;
        *s_out = s;
        *qlen_out = q_len;
        *i_out = tok - s * q_len;
    }
}

static inline void scale_vec(float* v, int64_t n, float s) {
    const vf vs = vf_set1(s);
    int64_t d = 0;
    for (; d + VF_N <= n; d += VF_N) vf_storeu(v + d, vf_mul(vf_loadu(v + d), vs));
    for (; d < n; ++d) v[d] *= s;
}

static inline void axpy(float* acc, const float* v, float w, int64_t n) {
    const vf vw = vf_set1(w);
    int64_t i = 0;
    for (; i + VF_N <= n; i += VF_N)
        vf_storeu(acc + i, vf_fma(vw, vf_loadu(v + i), vf_loadu(acc + i)));
    for (; i < n; ++i) acc[i] += w * v[i];
}

/* Update running max `m` from sbuf[0..ntile), rescaling `acc[0..head_dim)` and `l` when
 * `tmax > m`. */
static inline void tile_rescale(const float* sbuf, int ntile, float* acc, int64_t head_dim,
                                float* m, float* l) {
    float tmax = sbuf[0];
    for (int t = 1; t < ntile; ++t) if (sbuf[t] > tmax) tmax = sbuf[t];
    if (tmax > *m) {
        const float r = (*m == -INFINITY) ? 0.0f : sc_exp(*m - tmax);
        if (r != 1.0f) {
            scale_vec(acc, head_dim, r);
            *l *= r;
        }
        *m = tmax;
    }
}

/* Exponentiate sbuf[0..ntile) in place: sbuf[t] = exp(sbuf[t] - m), vectorised. */
static inline void tile_exp_vec(float* sbuf, int ntile, float m) {
    const vf vm = vf_set1(m);
    int t = 0;
    for (; t + VF_N <= ntile; t += VF_N)
        vf_storeu(sbuf + t, vf_exp(vf_sub(vf_loadu(sbuf + t), vm)));
    for (; t < ntile; ++t) sbuf[t] = sc_exp(sbuf[t] - m);
}

/* Normalise and store one attention output row, or zero-fill when no key was visible. */
static inline void attn_store_row(const RadTensor* o, int64_t ob, int64_t o_ds,
                                  float* acc, int64_t head_dim, float m, float l) {
    if (m == -INFINITY) {
        for (int64_t d = 0; d < head_dim; ++d) stt(o, ob + d * o_ds, 0.0f);
        return;
    }
    const float inv = (l == 0.0f) ? 0.0f : 1.0f / l;
    if (o_ds == 1) {
        scale_vec(acc, head_dim, inv);
        out_row(o, ob, head_dim, acc);
    } else {
        for (int64_t d = 0; d < head_dim; ++d) stt(o, ob + d * o_ds, acc[d] * inv);
    }
}

/* ------------------------------------------------------------------ attn_paged */
/* Prefill form, used for uniform (no cus) long queries (q_len >= 32). The decode form below widens
 * K/V per query row, re-converting the shared context q_len times. Here each (seq, kv-head,
 * q-block) unit widens the context once into panels and runs its rows from them. Per-row math
 * (ascending dots, the same rescale points) is the decode form's; the loads differ. q-blocks of 64
 * keep enough units for the thread pool. Ragged (cus) inputs always take the decode form. */
/* A sink (attn_paged_sink): one more logit in a row's softmax, with no value. Folded in after the
 * keys: the maximum moves to it if it is larger, and the sum takes its weight. */
static inline void sink_fold(float sk, float* acc, int64_t head_dim, float* m, float* l) {
    if (*m == -INFINITY) return;          /* no visible key: the row stays zero */
    if (sk > *m) {
        const float r = sc_exp(*m - sk);
        for (int64_t d = 0; d < head_dim; ++d) acc[d] *= r;
        *l = *l * r + 1.0f;
        *m = sk;
    } else {
        *l += sc_exp(sk - *m);
    }
}

struct PagedCtx {
    const RadTensor *q, *kv, *bt, *su, *o, *kdes, *vdes, *sinks;
    int64_t head_dim, gqa, block_size, window, kv_heads, n_seq, q_len;
    int causal;
    BtStrides bts;
    KVView kvv;
    HeadStrides qs, os;
    float scale;
    bool i8;
};

static int attn_paged_prefill(const PagedCtx& p) {
    const RadTensor *q = p.q, *kv = p.kv, *bt = p.bt, *su = p.su, *o = p.o;
    const RadTensor *kdes = p.kdes, *vdes = p.vdes, *sinks = p.sinks;
    const int64_t head_dim = p.head_dim, gqa = p.gqa, block_size = p.block_size;
    const int64_t window = p.window, kv_heads = p.kv_heads, n_seq = p.n_seq, q_len = p.q_len;
    const int causal = p.causal;
    const BtStrides bts = p.bts;
    const KVView kvv = p.kvv;
    const HeadStrides qs = p.qs, os = p.os;
    const float scale = p.scale;
    const bool i8 = p.i8;
    const int64_t n_blocks = kv->rank == 4 ? kv->shape[0] : 0;

    /* Fixed tile sizes independent of thread count so results are bit-identical across reruns,
     * bounding per-thread scratch to <= ~2.5 MiB regardless of context length. */
    const int64_t QB = head_dim <= 256 ? 64 : 16;
    const int64_t KT = head_dim <= 256 ? 256 : 64;
    const int64_t GB = head_dim <= 256 ? 8 : 4;
    const int64_t nqb = (q_len + QB - 1) / QB;
    const int64_t jcap = bts.max_blocks * block_size;
    AVX_PARALLEL_FOR_IF(n_seq * kv_heads * nqb >= 2)
    for (int64_t u = 0; u < n_seq * kv_heads * nqb; ++u) {
        const int64_t qb = u % nqb, kh = (u / nqb) % kv_heads, s = u / (nqb * kv_heads);
        const int64_t ctx = ldi(su, offlin(su, s));
        const int64_t i0 = qb * QB, i1 = (i0 + QB < q_len) ? i0 + QB : q_len;
        const int64_t nb = i1 - i0;
        const int64_t pos_first = ctx - q_len + i0;
        const int64_t pos_last = ctx - q_len + i1 - 1;
        int64_t jlo = 0;
        int64_t jhi = std::min(ctx, jcap);
        if (causal) {
            jhi = std::min(jhi, pos_last + 1);
        } else if (window > 0) {
            jhi = std::min(jhi, pos_last + window);
        }
        if (window > 0) jlo = std::max<int64_t>(0, pos_first - window + 1);
        if (ctx <= 0 || jlo >= jhi) {
            for (int64_t g = 0; g < gqa; ++g) {
                const int64_t h = kh * gqa + g;
                for (int64_t i = i0; i < i1; ++i) {
                    const int64_t ob = (s * q_len + i) * os.rs + h * os.hs;
                    for (int64_t d = 0; d < head_dim; ++d) stt(o, ob + d * os.ds, 0.0f);
                }
            }
            continue;
        }
        const float kds = kdes ? ldt(kdes, s * kv_heads + kh) : 1.0f;
        const float vds = vdes ? ldt(vdes, s * kv_heads + kh) : 1.0f;
        int64_t jidx[256];
        int vidx[AVX_KV_TILE];
        for (int64_t g0 = 0; g0 < gqa; g0 += GB) {
            const int64_t gb = std::min(GB, gqa - g0);
            const int64_t R = gb * nb;
            float* mem = scratch_f32((size_t)(2 * KT + 2 * R + 1) * (size_t)head_dim +
                                     (size_t)(2 * R + AVX_KV_TILE) + 16);
            float* Kp = mem;
            float* Vp = Kp + (size_t)KT * (size_t)head_dim;
            float* qpan = Vp + (size_t)KT * (size_t)head_dim;
            float* acc = qpan + (size_t)R * (size_t)head_dim;
            float* kbuf = acc + (size_t)R * (size_t)head_dim;
            float* mv = kbuf + head_dim;
            float* lv = mv + R;
            float* sbuf = lv + R;

            for (int64_t g = 0; g < gb; ++g) {
                const int64_t h = kh * gqa + g0 + g;
                for (int64_t ii = 0; ii < nb; ++ii) {
                    const int64_t r = g * nb + ii;
                    const int64_t tok = s * q_len + i0 + ii;
                    float* qd = qpan + (size_t)r * (size_t)head_dim;
                    const float* qr = head_f32(q, tok * qs.rs + h * qs.hs, qs.ds, head_dim,
                                               1.0f, qd);
                    if (qr != qd) std::memcpy(qd, qr, (size_t)head_dim * sizeof(float));
                    mv[r] = -INFINITY;
                    lv[r] = 0.0f;
                }
            }
            std::memset(acc, 0, (size_t)R * (size_t)head_dim * sizeof(float));

            for (int64_t j0 = jlo; j0 < jhi; j0 += KT) {
                const int64_t j1 = std::min(j0 + KT, jhi);
                int64_t nk = 0;
                for (int64_t j = j0; j < j1; ++j) {
                    const int64_t blk = ldi(bt, s * bts.rs + (j / block_size) * bts.cs);
                    if (blk < 0 || (n_blocks > 0 && blk >= n_blocks)) continue;
                    const int64_t kb = blk * kvv.sb + kh * kvv.sh + (j % block_size) * kvv.so;
                    const float km = i8 ? kv_i8_scale(kv->data, kb, head_dim, 0) : kds;
                    const float vm = i8 ? kv_i8_scale(kv->data, kb, head_dim, 1) : vds;
                    float* kd = Kp + (size_t)nk * (size_t)head_dim;
                    float* vd = Vp + (size_t)nk * (size_t)head_dim;
                    const float* kr = head_f32(kv, kb, kvv.sd, head_dim, km, kbuf);
                    std::memcpy(kd, kr, (size_t)head_dim * sizeof(float));
                    const float* vr = head_f32(kv, kb + head_dim * kvv.sd, kvv.sd, head_dim,
                                               vm, kbuf);
                    std::memcpy(vd, vr, (size_t)head_dim * sizeof(float));
                    jidx[nk++] = j;
                }
                if (nk == 0) continue;
                for (int64_t r = 0; r < R; ++r) {
                    const int64_t ii = r % nb;
                    const int64_t pos = ctx - q_len + i0 + ii;
                    const float* qv = qpan + (size_t)r * (size_t)head_dim;
                    float* ar = acc + (size_t)r * (size_t)head_dim;
                    float m = mv[r], l = lv[r];
                    int ntile = 0;
                    auto flush = [&]() {
                        if (ntile == 0) return;
                        tile_rescale(sbuf, ntile, ar, head_dim, &m, &l);
                        if (m != -INFINITY) {
                            for (int t = 0; t < ntile; ++t) {
                                const float w = sbuf[t] == -INFINITY ? 0.0f : sc_exp(sbuf[t] - m);
                                l += w;
                                axpy(ar, Vp + (size_t)vidx[t] * (size_t)head_dim, w, head_dim);
                            }
                        }
                        ntile = 0;
                    };
                    for (int64_t t = 0; t < nk; ++t) {
                        const int64_t j = jidx[t];
                        if (causal && j > pos) break;
                        if (window > 0) {
                            const int64_t d = pos - j;
                            if (causal ? (d >= window) : (d >= window || d <= -window)) continue;
                        }
                        sbuf[ntile] = dotf(qv, Kp + (size_t)t * (size_t)head_dim, head_dim) * scale;
                        vidx[ntile] = (int)t;
                        if (++ntile == AVX_KV_TILE) flush();
                    }
                    flush();
                    mv[r] = m;
                    lv[r] = l;
                }
            }

            for (int64_t g = 0; g < gb; ++g) {
                const int64_t h = kh * gqa + g0 + g;
                const float sk = sinks ? ldt(sinks, h) : 0.0f;
                for (int64_t ii = 0; ii < nb; ++ii) {
                    const int64_t r = g * nb + ii;
                    const int64_t ob = (s * q_len + i0 + ii) * os.rs + h * os.hs;
                    float* ar = acc + (size_t)r * (size_t)head_dim;
                    if (sinks) sink_fold(sk, ar, head_dim, &mv[r], &lv[r]);
                    attn_store_row(o, ob, os.ds, ar, head_dim, mv[r], lv[r]);
                }
            }
        }
    }
    return RAD_OK;
}

/* attn_paged, and attn_paged_sink with `sinks` (one logit a query head): out at operand `oi`. */
/* attn_paged_tree's ninth operand, `spec_parent` (rad_drafter_tree), is read here too, as libref
 * reads it: -2 an ordinary causal row; else the row's parent's index within its sequence's rows
 * (-1 for the block's first). Inside the block such a row sees itself and its ancestors only, and
 * its window is measured from the block's first position plus its depth. */
/* `shared_anchor_window` (attn_paged_anchor_window): every row of a sequence measures its window,
 * and a causal row its last visible key, from the sequence's first query position instead of its
 * own, as libref does (ref_attn.cpp, ref_attn_paged_impl). */
static int attn_paged_rows(const RadArgs* a, RadStream stream, const RadTensor* sinks, int oi,
                           bool shared_anchor_window = false) {
    if (a->n_t < oi + 1) return RAD_E_INVAL;
    const RadTensor *q = &a->t[0], *kv = &a->t[1], *bt = &a->t[2], *su = &a->t[3], *o = &a->t[oi];
    const RadTensor* kdes = rad_arg_in(a, 4);
    const RadTensor* vdes = rad_arg_in(a, 5);
    const RadTensor* cus  = rad_arg_in(a, 6);
    /* The tree operand sits where attn_paged_sink keeps its output; a sinked call has none. */
    const RadTensor* tpar = !sinks && a->n_t > 8 ? rad_arg_in(a, 8) : nullptr;
    if (!q->data || !kv->data || !bt->data || !su->data || !o->data) return RAD_E_INVAL;
    if (sinks && !sinks->data) return RAD_E_INVAL;

    const int64_t head_dim = p_int(a, "head_dim", q->rank >= 3 ? q->shape[q->rank - 1] : 0);
    const int64_t gqa = p_int(a, "gqa", 1);
    /* `block_size` is RAD_DERIVED (docs/OPS.md) and may be absent; the cache tensor's shape gives
     * it. */
    const int64_t block_size = p_int(a, "block_size", kv->rank == 4 ? kv->shape[2] : 0);
    const int causal = (int)p_int(a, "causal", 1);
    const int64_t window = p_int(a, "window", 0);
    if (head_dim <= 0 || gqa <= 0 || block_size <= 0 || (shared_anchor_window && window <= 0))
        return RAD_E_SHAPE;
    if (head_dim > AVX_HD_MAX) return RAD_E_UNSUPPORTED;

    const int64_t kv_heads = kv->rank == 4 ? kv->shape[1] : 0;
    if (kv_heads <= 0) return RAD_E_SHAPE;
    const int64_t q_heads = gqa * kv_heads;
    if (q->rank >= 3 && q->shape[q->rank - 2] != q_heads) return RAD_E_SHAPE;
    if (sinks && numel(sinks) != q_heads) return RAD_E_SHAPE;
    const int64_t n_seq = numel(su);
    const int64_t rows = numel(q) / (q_heads * head_dim);
    if (n_seq <= 0 || rows <= 0) return RAD_E_SHAPE;
    if (!cus && rows % n_seq != 0) return RAD_E_SHAPE;
    if (cus) {
        if (numel(cus) != n_seq + 1) return RAD_E_SHAPE;
        for (int64_t s = 0; s < n_seq; ++s) {
            const int64_t b0 = ldi(cus, offlin(cus, s)), b1 = ldi(cus, offlin(cus, s + 1));
            if (b0 < 0 || b1 < b0 || b1 > rows) return RAD_E_SHAPE;
        }
    }
    const int64_t q_len = cus ? 0 : rows / n_seq;
    if (tpar) {
        if (numel(tpar) < rows) return RAD_E_SHAPE;
        for (int64_t s = 0; s < n_seq; ++s) {
            const int64_t b0 = cus ? ldi(cus, offlin(cus, s)) : s * q_len;
            const int64_t b1 = cus ? ldi(cus, offlin(cus, s + 1)) : b0 + q_len;
            for (int64_t i = 64; b0 + i < b1; ++i)
                if (ldi(tpar, offlin(tpar, b0 + i)) != -2) return RAD_E_UNSUPPORTED;
        }
    }
    if (numel(o) < rows * q_heads * head_dim) return RAD_E_SHAPE;
    if (bt->rank >= 2 && bt->shape[0] < n_seq) return RAD_E_SHAPE;
    if (kv->rank == 4 && kv->shape[2] != block_size) return RAD_E_SHAPE;
    const int rbits = rad_kvr_bits(kv->dtype);   /* the rotated int4 / int6 caches */
    const bool i4r = rbits != 0;
    if (i4r && !kv_i4r_shape(kv, head_dim, rbits)) return RAD_E_SHAPE;
    if (!i4r && kv->rank == 4 && kv->shape[3] < 2 * head_dim) return RAD_E_SHAPE;
    /* The int8 cache: dense rows of 2 * head_dim + 4 bytes, each key's scales in its own row. */
    const bool i8 = kv->dtype == RAD_I8;
    if (i8 && !kv_i8_shape(kv, head_dim)) return RAD_E_SHAPE;
    const uint8_t* const kvb = (const uint8_t*)kv->data;
    const int64_t n_blocks = kv->rank == 4 ? kv->shape[0] : 0;

    const BtStrides bts = bt_strides(bt, n_seq);
    const KVView kvv = kv_view(kv, head_dim, block_size, kv_heads);

    /* q and out read as [rows, q_heads, head_dim] at any rank, as libref does; a rank-2 operand
     * is a column slice with its own row stride. */
    const HeadStrides qs = head_strides(q, q_heads, head_dim);
    const HeadStrides os = head_strides(o, q_heads, head_dim);

    const float scale = p_f32(a, "scale", 1.0f / std::sqrt((float)head_dim));
    /* Uniform long queries take the panel form; ragged (cus) inputs stay here. */
    if (!cus && q_len >= 32 && !tpar && !shared_anchor_window && !i4r)
        return attn_paged_prefill({ q, kv, bt, su, o, kdes, vdes, sinks, head_dim, gqa, block_size,
                                    window, kv_heads, n_seq, q_len, causal, bts, kvv, qs, os, scale,
                                    i8 });
    /* Work units are (token, kv-head) groups: the gqa query rows of a group share every key and
     * value row, so each is widened once for gqa dots/axpys. Per-row arithmetic is unchanged. */
    const int64_t total = rows * kv_heads;

    AVX_PARALLEL_FOR_IF(total >= 2)
    for (int64_t tidx = 0; tidx < total; ++tidx) {
        const int64_t kh = tidx % kv_heads;
        const int64_t tok = tidx / kv_heads;
        int64_t s, qlen, i;
        seq_pos(cus, n_seq, q_len, tok, &s, &qlen, &i);
        if (qlen <= 0 || i < 0 || i >= qlen) continue;
        const int64_t ctx = ldi(su, offlin(su, s));
        const int64_t pos = ctx - qlen + i;
        /* A tree row: its ancestors inside the block (a bit per row) and its depth. */
        const int64_t base = ctx - qlen;
        bool tree = false;
        uint64_t tmask = 0;
        int64_t tdep = 0;
        if (tpar) {
            int64_t pj = ldi(tpar, offlin(tpar, tok));
            if (pj != -2 && i < 64) {
                tree  = true;
                tmask = 1ull << i;
                for (int64_t at = i; pj >= 0 && pj < at; ) {
                    tmask |= 1ull << pj;
                    ++tdep;
                    at = pj;
                    pj = ldi(tpar, offlin(tpar, tok - i + pj));
                }
            }
        }
        const int64_t wpos = tree ? base + tdep : pos;
        const float kds = kdes ? ldt(kdes, s * kv_heads + kh) : 1.0f;
        const float vds = vdes ? ldt(vdes, s * kv_heads + kh) : 1.0f;

        /* The whole frame from one scratch call; a second may reallocate the first. */
        float* frame = (float*)scratch_f32((size_t)gqa * (size_t)(2 * head_dim + AVX_KV_TILE + 2) +
                                           (size_t)(2 * head_dim) + 16);
        float* qpan = frame;                                 /* [gqa, head_dim] queries */
        float* krow = qpan + (size_t)gqa * head_dim;         /* one widened key row */
        float* vrow = krow + head_dim;                       /* one widened value row */
        float* accs = vrow + head_dim;                       /* [gqa, head_dim] */
        float* sbufs = accs + (size_t)gqa * head_dim;        /* [gqa, TILE] scores */
        float* mm = sbufs + (size_t)gqa * AVX_KV_TILE;
        float* ll = mm + gqa;
        int64_t kbase[AVX_KV_TILE];

        for (int64_t g = 0; g < gqa; ++g) {
            const int64_t h = kh * gqa + g;
            float* qd = qpan + g * head_dim;
            const float* qr = head_f32(q, tok * qs.rs + h * qs.hs, qs.ds, head_dim, 1.0f, qd);
            if (qr != qd) std::memcpy(qd, qr, (size_t)head_dim * sizeof(float));
            if (i4r && (rad_kv_i4r_rot_mask() & RAD_KV_I4R_ROT_K)) rad_kv_i4r_fwd(qd, (int)head_dim);
            float* ac = accs + g * head_dim;
            for (int64_t d = 0; d < head_dim; ++d) ac[d] = 0.0f;
            mm[g] = -INFINITY;
            ll[g] = 0.0f;
        }
        int ntile = 0;

        /* Flush a tile: per row, update the running maximum and rescale the accumulator, then
         * add the tile's weighted values in ascending key order, widening each value row once
         * for the whole group. */
        auto flush = [&]() {
            if (ntile == 0) return;
            for (int64_t g = 0; g < gqa; ++g) {
                float* sb = sbufs + g * AVX_KV_TILE;
                tile_rescale(sb, ntile, accs + g * head_dim, head_dim, &mm[g], &ll[g]);
                if (mm[g] != -INFINITY) tile_exp_vec(sb, ntile, mm[g]);
                else std::memset(sb, 0, (size_t)ntile * sizeof(float));
            }
            for (int t = 0; t < ntile; ++t) {
                /* One widening per key, then gqa axpys. */
                const float* vv = vrow;
                if (i4r) {
                    rad_kvr_get_rot(kvb + kbase[t], (int)head_dim, rbits, 1, vrow);
                } else {
                    const float vm = i8 ? kv_i8_scale(kv->data, kbase[t], head_dim, 1) : vds;
                    vv = head_f32(kv, kbase[t] + head_dim * kvv.sd, kvv.sd, head_dim, vm, vrow);
                }
                for (int64_t g = 0; g < gqa; ++g) {
                    const float w = sbufs[g * AVX_KV_TILE + t];
                    ll[g] += w;
                    axpy(accs + g * head_dim, vv, w, head_dim);
                }
            }
            ntile = 0;
        };

        const int64_t mask_pos = shared_anchor_window ? base : pos;
        for (int64_t j = 0; j < ctx; ++j) {
            if (causal ? (j > mask_pos) : (j >= ctx)) continue;
            if (tree && j >= base && !((tmask >> (j - base)) & 1)) continue;
            if (window > 0) {
                const int64_t d = (shared_anchor_window ? base : wpos) - j;
                if (shared_anchor_window ? (d >= window)
                    : causal ? (d >= window) : (d >= window || d <= -window)) continue;
            }
            if (j / block_size >= bts.max_blocks) break;   /* past the block table's width */
            const int64_t blk = ldi(bt, s * bts.rs + (j / block_size) * bts.cs);
            if (blk < 0 || (n_blocks > 0 && blk >= n_blocks)) continue;
            const int64_t kb = blk * kvv.sb + kh * kvv.sh + (j % block_size) * kvv.so;
            /* One widening per key, then gqa dots. */
            const float* kvrow = krow;
            if (i4r) {
                rad_kvr_get_rot(kvb + kb, (int)head_dim, rbits, 0, krow);
            } else {
                const float km = i8 ? kv_i8_scale(kv->data, kb, head_dim, 0) : kds;
                kvrow = head_f32(kv, kb, kvv.sd, head_dim, km, krow);
            }
            for (int64_t g = 0; g < gqa; ++g)
                sbufs[g * AVX_KV_TILE + ntile] =
                    dotf(qpan + g * head_dim, kvrow, head_dim) * scale;
            kbase[ntile] = kb;
            if (++ntile == AVX_KV_TILE) flush();
        }
        flush();

        for (int64_t g = 0; g < gqa; ++g) {
            const int64_t h = kh * gqa + g;
            const int64_t ob = tok * os.rs + h * os.hs;
            float* ac = accs + g * head_dim;
            if (sinks) sink_fold(ldt(sinks, h), ac, head_dim, &mm[g], &ll[g]);
            if (i4r && mm[g] != -INFINITY) {
                /* The rotated basis's row, normalised as libref normalises it, then un-rotated. */
                const float inv = ll[g] > 0.0f ? 1.0f / ll[g] : 0.0f;
                for (int64_t d = 0; d < head_dim; ++d) ac[d] = ac[d] * inv;
                if (rad_kv_i4r_rot_mask() & RAD_KV_I4R_ROT_V) rad_kv_i4r_inv(ac, (int)head_dim);
                for (int64_t d = 0; d < head_dim; ++d) stt(o, ob + d * os.ds, ac[d]);
            } else {
                attn_store_row(o, ob, os.ds, ac, head_dim, mm[g], ll[g]);
            }
        }
    }
    return RAD_OK;
}

AVX_KERNEL(attn_paged_sink) {
    if (a->n_t < 9 || !a->t[7].data) return RAD_E_INVAL;
    return attn_paged_rows(a, stream, &a->t[7], 8);
}

/* ------------------------------------------------------------------ attn_paged_rel */
/* Inkling 2's attention, the contract of libref's ref_attn_paged_rel: attn_paged's mask with a bias
 * on each score, r[i,h] . rel_proj[:, d] at distance d = pos_i - pos_j for 0 <= d < extent, and one
 * sink logit per query row and head. One work unit a (token, head): the keys in ascending order
 * under this file's online softmax, the sink folded in last (sink_fold), so the denominator takes
 * it and the value does not. The bias comes from r and rel_proj per key (d_rel MACs), never from a
 * table of extent entries. */
AVX_KERNEL(attn_paged_rel) {
    if (a->n_t < 11) return RAD_E_INVAL;
    const RadTensor *q = &a->t[0], *kv = &a->t[1], *bt = &a->t[2], *su = &a->t[3], *o = &a->t[10];
    const RadTensor *rr = &a->t[7], *rp = &a->t[8], *sk = &a->t[9];
    const RadTensor* kdes = rad_arg_in(a, 4);
    const RadTensor* vdes = rad_arg_in(a, 5);
    const RadTensor* cus  = rad_arg_in(a, 6);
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
    if (head_dim > AVX_HD_MAX) return RAD_E_UNSUPPORTED;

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
            const int64_t b0 = ldi(cus, offlin(cus, s)), b1 = ldi(cus, offlin(cus, s + 1));
            if (b0 < 0 || b1 < b0 || b1 > rows) return RAD_E_SHAPE;
        }
    }
    const int64_t q_len = cus ? 0 : rows / n_seq;
    if (numel(o) < rows * q_heads * head_dim) return RAD_E_SHAPE;
    if (bt->rank >= 2 && bt->shape[0] < n_seq) return RAD_E_SHAPE;
    if (numel(rr) < rows * q_heads * d_rel || rr->rank < 2) return RAD_E_SHAPE;
    if (rp->rank != 2 || rp->shape[0] != d_rel || rp->shape[1] != extent) return RAD_E_SHAPE;
    if (sk->rank < 2 || numel(sk) < rows * q_heads) return RAD_E_SHAPE;
    if (kv->rank == 4 && kv->shape[2] != block_size) return RAD_E_SHAPE;
    if (kv->rank == 4 && kv->shape[3] < 2 * head_dim) return RAD_E_SHAPE;
    const bool i8 = kv->dtype == RAD_I8;
    if (i8 && !kv_i8_shape(kv, head_dim)) return RAD_E_SHAPE;
    const int64_t n_blocks = kv->rank == 4 ? kv->shape[0] : 0;

    const BtStrides bts = bt_strides(bt, n_seq);
    const KVView kvv = kv_view(kv, head_dim, block_size, kv_heads);

    const HeadStrides qs = head_strides(q, q_heads, head_dim);
    const HeadStrides os = head_strides(o, q_heads, head_dim);
    const HeadStrides rs = head_strides(rr, q_heads, d_rel);
    const int64_t s_hs = sk->stride[sk->rank - 1];
    const int64_t s_rs = row_stride(sk, q_heads);
    const int64_t rp_c = rp->stride[0], rp_d = rp->stride[1];

    const float scale = p_f32(a, "scale", 1.0f / std::sqrt((float)head_dim));
    const int64_t total = rows * q_heads;
    const int64_t jcap  = bts.max_blocks * block_size;

    AVX_PARALLEL_FOR_IF(total >= 2)
    for (int64_t idx = 0; idx < total; ++idx) {
        const int64_t h   = idx % q_heads;
        const int64_t tok = idx / q_heads;
        int64_t s, qlen, i;
        seq_pos(cus, n_seq, q_len, tok, &s, &qlen, &i);
        if (qlen <= 0 || i < 0 || i >= qlen) continue;
        const int64_t kh  = h / gqa;
        const int64_t ctx = ldi(su, offlin(su, s));
        const int64_t pos = ctx - qlen + i;
        const int64_t qb  = tok * qs.rs + h * qs.hs;
        const int64_t ob  = tok * os.rs + h * os.hs;
        const int64_t rb  = tok * rs.rs + h * rs.hs;
        const float kds = i8 ? 1.0f : kdes ? ldt(kdes, s * kv_heads + kh) : 1.0f;
        const float vds = i8 ? 1.0f : vdes ? ldt(vdes, s * kv_heads + kh) : 1.0f;

        /* One scratch call for the unit's query, accumulator and r row. */
        float* frame = scratch_f32((size_t)(2 * head_dim + d_rel) + 16);
        float* qf  = frame;
        float* acc = qf + head_dim;
        float* rv  = acc + head_dim;
        for (int64_t d = 0; d < head_dim; ++d) { qf[d] = ldt(q, qb + d * qs.ds); acc[d] = 0.0f; }
        for (int64_t c = 0; c < d_rel; ++c) rv[c] = ldt(rr, rb + c * rs.ds);

        float m = -INFINITY, l = 0.0f;
        for (int64_t j = 0; j < jcap && j < ctx; ++j) {
            /* Key j's slot, or none when the mask hides it or its block is unmapped. */
            if (causal ? j > pos : j >= ctx) continue;
            if (window > 0) {
                const int64_t dd = pos - j;
                if (causal ? dd >= window : (dd >= window || dd <= -window)) continue;
            }
            const int64_t blk = ldi(bt, s * bts.rs + (j / block_size) * bts.cs);
            if (blk < 0 || (n_blocks > 0 && blk >= n_blocks)) continue;
            const int64_t kb = blk * kvv.sb + kh * kvv.sh + (j % block_size) * kvv.so;

            const float km = i8 ? kv_i8_scale(kv->data, kb, head_dim, 0) : kds;
            float dot = 0.0f;
            for (int64_t d = 0; d < head_dim; ++d)
                dot += qf[d] * (ldt(kv, kb + d * kvv.sd) * km);
            float bias = 0.0f;
            const int64_t dist = pos - j;
            if (dist >= 0 && dist < extent)
                for (int64_t c = 0; c < d_rel; ++c) bias += rv[c] * ldt(rp, c * rp_c + dist * rp_d);
            const float sc = dot * scale + bias;
            if (sc == -INFINITY) continue;

            /* Online: the running maximum moves to a larger score and the sum and accumulator
             * are rescaled by exp(old max - new max). */
            if (sc > m) {
                const float r = (m == -INFINITY) ? 0.0f : sc_exp(m - sc);
                for (int64_t d = 0; d < head_dim; ++d) acc[d] *= r;
                l *= r;
                m = sc;
            }
            const float w = sc_exp(sc - m);
            l += w;
            const float vm = i8 ? kv_i8_scale(kv->data, kb, head_dim, 1) : vds;
            const int64_t vb = kb + head_dim * kvv.sd;
            for (int64_t d = 0; d < head_dim; ++d)
                acc[d] += w * (ldt(kv, vb + d * kvv.sd) * vm);
        }
        /* No visible key: a zero row, the sink or not. */
        if (m != -INFINITY) sink_fold(ldt(sk, tok * s_rs + h * s_hs), acc, head_dim, &m, &l);
        attn_store_row(o, ob, os.ds, acc, head_dim, m, l);
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ attn_dense, bf16 blocks */
/* Encoder attention is all prefill. The per-query loop in attn_dense parallelises over
 * (segment, head) only and re-widens every key row for every query (four million row conversions
 * per head for a 2000-token segment); it reached 130 GFLOPS on the sliding layers.
 *
 * When q, k and v are bf16 with unit element stride and the CPU has AVX512_BF16, this blocked form
 * runs instead. A task is (segment, KV head, 32 query positions) with the rows of every query head
 * sharing that KV head, so one key tile serves gqa x 32 rows. Per tile of 64 keys:
 *
 *   S = Q K^T     vdpbf16ps against the tile packed once as key-interleaved bf16 pairs, each
 *                 query pair broadcast into 16-key vectors: no score is horizontally reduced
 *   the mask      causal, window and segment end, on the scores
 *   the softmax   online, the running max moved at tile boundaries (this file's arrangement)
 *   O += P V      V's tile packed once for the task as key-interleaved bf16 pairs, P rounded to
 *                 bf16 pairs along the keys (as PyTorch's CPU flash attention does), six rows of
 *                 64 output columns a block
 *
 * The key range of a task is cut to what its queries can see, so a sliding layer costs
 * O(T * window). Each output row is one task's, so the result does not depend on the thread
 * count. Same arithmetic class as the loop below: f32 scores (bf16 products are exact in f32),
 * f32 softmax and accumulator, one rounding at the store. */
#if AVX_LEVEL == 3
#define AVX_BF16_TARGET __attribute__((target("avx512f,avx512bw,avx512vl,avx512bf16")))

/* S[r][0..63] for MB_ query rows against a key tile packed as bf16 pairs interleaved by key:
 * kp[d2 * 64 + j] holds key j's dims 2*d2 and 2*d2+1. Each step broadcasts one row's pair into
 * four 16-key vectors, so no score needs a horizontal reduction (which at head_dim 64 cost more
 * than the products). */
template <int MB_>
AVX_BF16_TARGET static inline void qk_rows(const uint16_t* const* qr, const uint32_t* kp,
                                           int64_t D2, float scale, float* S, int64_t ldS) {
    __m512 acc[MB_][4];
    #pragma GCC unroll 8
    for (int i = 0; i < MB_; ++i)
        #pragma GCC unroll 4
        for (int v = 0; v < 4; ++v) acc[i][v] = _mm512_setzero_ps();
    for (int64_t d2 = 0; d2 < D2; ++d2) {
        const uint32_t* kr = kp + d2 * 64;
        const __m512bh b0 = (__m512bh)_mm512_loadu_si512((const void*)(kr));
        const __m512bh b1 = (__m512bh)_mm512_loadu_si512((const void*)(kr + 16));
        const __m512bh b2 = (__m512bh)_mm512_loadu_si512((const void*)(kr + 32));
        const __m512bh b3 = (__m512bh)_mm512_loadu_si512((const void*)(kr + 48));
        #pragma GCC unroll 8
        for (int i = 0; i < MB_; ++i) {
            uint32_t pr;
            std::memcpy(&pr, qr[i] + 2 * d2, 4);
            const __m512bh a = (__m512bh)_mm512_set1_epi32((int)pr);
            acc[i][0] = _mm512_dpbf16_ps(acc[i][0], a, b0);
            acc[i][1] = _mm512_dpbf16_ps(acc[i][1], a, b1);
            acc[i][2] = _mm512_dpbf16_ps(acc[i][2], a, b2);
            acc[i][3] = _mm512_dpbf16_ps(acc[i][3], a, b3);
        }
    }
    const __m512 vs = _mm512_set1_ps(scale);
    #pragma GCC unroll 8
    for (int i = 0; i < MB_; ++i)
        #pragma GCC unroll 4
        for (int v = 0; v < 4; ++v)
            _mm512_storeu_ps(S + i * ldS + 16 * v, _mm512_mul_ps(acc[i][v], vs));
}

/* acc[r][c0 .. c0+63] += P[r] . V for MB_ rows, in bf16 pairs: pp[r * 32 + k2] holds row r's
 * probabilities for keys 2*k2 and 2*k2+1, vp[k2 * D + d] those two keys' values at column d. P is
 * rounded to bf16 here, as in PyTorch's CPU flash attention (the reference); the softmax sum uses
 * the unrounded P in f32. */
template <int MB_>
AVX_BF16_TARGET static inline void pv_rows(float* acc, int64_t D, const uint32_t* pp,
                                           const uint32_t* vp, int64_t K2, int64_t c0) {
    __m512 o[MB_][4];
    #pragma GCC unroll 8
    for (int i = 0; i < MB_; ++i)
        #pragma GCC unroll 4
        for (int v = 0; v < 4; ++v) o[i][v] = _mm512_loadu_ps(acc + i * D + c0 + 16 * v);
    for (int64_t k2 = 0; k2 < K2; ++k2) {
        const uint32_t* vr = vp + k2 * D + c0;
        const __m512bh b0 = (__m512bh)_mm512_loadu_si512((const void*)(vr));
        const __m512bh b1 = (__m512bh)_mm512_loadu_si512((const void*)(vr + 16));
        const __m512bh b2 = (__m512bh)_mm512_loadu_si512((const void*)(vr + 32));
        const __m512bh b3 = (__m512bh)_mm512_loadu_si512((const void*)(vr + 48));
        #pragma GCC unroll 8
        for (int i = 0; i < MB_; ++i) {
            const __m512bh a = (__m512bh)_mm512_set1_epi32((int)pp[i * 32 + k2]);
            o[i][0] = _mm512_dpbf16_ps(o[i][0], a, b0);
            o[i][1] = _mm512_dpbf16_ps(o[i][1], a, b1);
            o[i][2] = _mm512_dpbf16_ps(o[i][2], a, b2);
            o[i][3] = _mm512_dpbf16_ps(o[i][3], a, b3);
        }
    }
    #pragma GCC unroll 8
    for (int i = 0; i < MB_; ++i)
        #pragma GCC unroll 4
        for (int v = 0; v < 4; ++v) _mm512_storeu_ps(acc + i * D + c0 + 16 * v, o[i][v]);
}

/* P row (64 floats) to bf16 pairs. Kept out of attn_dense_bf16's OpenMP loop: clang's OpenMP
 * outlining drops the enclosing function's target attribute, and a bf16 intrinsic in the
 * outlined body then crashes the backend. The outlined function calls this, as it already calls
 * qk_rows and pv_rows. */
AVX_BF16_TARGET static inline void p_to_bf16_pairs(const float* sr, uint32_t* pr) {
    _mm512_storeu_si512((void*)pr, (__m512i)_mm512_cvtne2ps_pbh(_mm512_loadu_ps(sr + 16),
                                                                 _mm512_loadu_ps(sr)));
    _mm512_storeu_si512((void*)(pr + 16),
                        (__m512i)_mm512_cvtne2ps_pbh(_mm512_loadu_ps(sr + 48),
                                                     _mm512_loadu_ps(sr + 32)));
}

AVX_BF16_TARGET static bool attn_dense_bf16(const RadTensor* q, const RadTensor* k,
                                            const RadTensor* v, const RadTensor* cu,
                                            const RadTensor* o, int64_t D, int64_t gqa,
                                            int64_t kv_heads, int causal, int64_t window,
                                            int64_t wright, int64_t block, int64_t cdiv,
                                            float scale, int64_t q_rs, int64_t q_hs, int64_t q_ds,
                                            int64_t k_rs, int64_t k_hs, int64_t k_ds, int64_t v_rs,
                                            int64_t v_hs, int64_t v_ds, int64_t o_rs, int64_t o_hs,
                                            int64_t o_ds) {
    static const bool have = __builtin_cpu_supports("avx512bf16");
    if (!have) return false;
    if (q->dtype != RAD_BF16 || k->dtype != RAD_BF16 || v->dtype != RAD_BF16) return false;
    if (q_ds != 1 || k_ds != 1 || v_ds != 1 || o_ds != 1 || D % 64 != 0 || gqa > 16) return false;

    constexpr int64_t QB = 32, KT = 64;
    const int64_t n_seq = numel(cu) - 1;
    /* Tasks are (segment, kv head, query block), flattened with a prefix sum over segments. */
    std::vector<int64_t> first((size_t)n_seq + 1, 0);
    for (int64_t s = 0; s < n_seq; ++s) {
        const int64_t len = ldi(cu, offlin(cu, s + 1)) / cdiv - ldi(cu, offlin(cu, s)) / cdiv;
        first[(size_t)s + 1] = first[(size_t)s] + kv_heads * ((len + QB - 1) / QB);
    }
    const int64_t n_task = first[(size_t)n_seq];
    const uint16_t* Q = (const uint16_t*)q->data;
    const uint16_t* K = (const uint16_t*)k->data;
    const uint16_t* V = (const uint16_t*)v->data;
    const int64_t R_MAX = QB * gqa;

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if(n_task > 1 || avx_par_forced()) num_threads(avx_team_size())
#endif
    for (int64_t t = 0; t < n_task; ++t) {
        int64_t s = (int64_t)(std::upper_bound(first.begin(), first.end(), t) - first.begin()) - 1;
        const int64_t b0 = ldi(cu, offlin(cu, s)) / cdiv;
        const int64_t len = ldi(cu, offlin(cu, s + 1)) / cdiv - b0;
        const int64_t local = t - first[(size_t)s];
        const int64_t nqb = (len + QB - 1) / QB;
        const int64_t kh = local / nqb, q0 = (local % nqb) * QB;
        const int64_t q1 = std::min(q0 + QB, len), nq = q1 - q0, R = nq * gqa;

        float* frame = scratch_f32((size_t)(R_MAX * D + R_MAX * KT + 2 * R_MAX + KT * D / 2 +
                                            KT * D / 2 + R_MAX * KT / 2) + 64);
        float* acc = frame;
        float* S   = acc + R_MAX * D;
        float* m   = S + R_MAX * KT;
        float* l   = m + R_MAX;
        uint32_t* kpack = reinterpret_cast<uint32_t*>(l + R_MAX);
        uint32_t* vpack = kpack + KT * D / 2;
        uint32_t* ppack = vpack + KT * D / 2;
        const int64_t D2 = D / 2;
        const uint16_t* qrow[16 * QB];
        for (int64_t r = 0; r < R; ++r) {
            const int64_t qi = r / gqa, g = r % gqa;
            qrow[r] = Q + (b0 + q0 + qi) * q_rs + (kh * gqa + g) * q_hs;
            m[r] = -INFINITY;
            l[r] = 0.0f;
        }
        std::memset(acc, 0, sizeof(float) * (size_t)(R * D));

        int64_t jbeg = 0, jend = causal ? q1 : len;
        if (window > 0) {
            jbeg = std::max<int64_t>(0, q0 - window + 1);
            if (!causal) jend = std::min<int64_t>(len, q1 - 1 + wright);
        }
        if (block > 0) {
            jbeg = std::max<int64_t>(jbeg, q0 / block * block);
            jend = std::min<int64_t>(jend, ((q1 - 1) / block + 1) * block);
        }
        for (int64_t j0 = jbeg; j0 < jend; j0 += KT) {
            const int64_t kt = std::min(KT, jend - j0);
            /* Pack the key tile once for the task: pairs interleaved by key, keys past the tile's
             * end zero (their scores are never read). */
            for (int64_t d2 = 0; d2 < D2; ++d2) {
                uint32_t* dst = kpack + d2 * KT;
                for (int64_t j = 0; j < kt; ++j)
                    std::memcpy(dst + j, K + (b0 + j0 + j) * k_rs + kh * k_hs + 2 * d2, 4);
                for (int64_t j = kt; j < KT; ++j) dst[j] = 0;
            }

            /* S, six rows per block against the packed tile. */
            int64_t r = 0;
            for (; r + 6 <= R; r += 6) qk_rows<6>(qrow + r, kpack, D2, scale, S + r * KT, KT);
            for (; r < R; ++r) qk_rows<1>(qrow + r, kpack, D2, scale, S + r * KT, KT);
            /* Mask by position within the segment. */
            if (causal || window > 0 || block > 0) {
                for (int64_t r = 0; r < R; ++r) {
                    const int64_t i = q0 + r / gqa;
                    for (int64_t j = 0; j < kt; ++j) {
                        const int64_t d = i - (j0 + j);
                        bool ok = !causal || d >= 0;
                        if (window > 0)
                            ok = ok && (causal ? d < window : (d < window && -d < wright));
                        if (block > 0) ok = ok && i / block == (j0 + j) / block;
                        if (!ok) S[r * KT + j] = -INFINITY;
                    }
                }
            }
            /* Online softmax per row, four vectors per row; S becomes P in place. Keys past a short
             * tile's end score -inf, so P is zero there and rows are always full width. */
            if (kt < KT)
                for (int64_t r = 0; r < R; ++r)
                    for (int64_t j = kt; j < KT; ++j) S[r * KT + j] = -INFINITY;
            for (int64_t r = 0; r < R; ++r) {
                float* sr = S + r * KT;
                const float tmax = _mm512_reduce_max_ps(
                    _mm512_max_ps(_mm512_max_ps(_mm512_loadu_ps(sr), _mm512_loadu_ps(sr + 16)),
                                  _mm512_max_ps(_mm512_loadu_ps(sr + 32),
                                                _mm512_loadu_ps(sr + 48))));
                if (tmax == -INFINITY) {
                    for (int64_t j = 0; j < KT; ++j) sr[j] = 0.0f;
                    continue;
                }
                if (tmax > m[r]) {
                    const float alpha = m[r] == -INFINITY ? 0.0f : sc_exp(m[r] - tmax);
                    if (alpha != 1.0f) {
                        float* ar = acc + r * D;
                        const __m512 va = _mm512_set1_ps(alpha);
                        for (int64_t d = 0; d < D; d += 16)
                            _mm512_storeu_ps(ar + d, _mm512_mul_ps(_mm512_loadu_ps(ar + d), va));
                        l[r] *= alpha;
                    }
                    m[r] = tmax;
                }
                const vf vm = vf_set1(m[r]);
                __m512 sum = _mm512_setzero_ps();
                for (int64_t j = 0; j < KT; j += 16) {
                    /* vf_exp(-inf) is set to zero (see vf_exp). */
                    const vf e = vf_exp(vf_sub(vf_loadu(sr + j), vm));
                    vf_storeu(sr + j, e);
                    sum = _mm512_add_ps(sum, e);
                }
                l[r] += _mm512_reduce_add_ps(sum);
            }
            /* Pack V's tile once for the task, consecutive keys interleaved in pairs (a key past
             * the tile's end is zero), then round each row's P to bf16 pairs along the keys. */
            const int64_t K2 = (kt + 1) / 2;
            {
                /* Interleave two key rows, 32 columns per step: the first output holds
                 * (k0[d], k1[d]) for d = 0..15, the second for d = 16..31. */
                const __m512i ilo = _mm512_set_epi16(47, 15, 46, 14, 45, 13, 44, 12, 43, 11, 42, 10,
                                                     41, 9, 40, 8, 39, 7, 38, 6, 37, 5, 36, 4,
                                                     35, 3, 34, 2, 33, 1, 32, 0);
                const __m512i ihi = _mm512_set_epi16(63, 31, 62, 30, 61, 29, 60, 28, 59, 27, 58, 26,
                                                     57, 25, 56, 24, 55, 23, 54, 22, 53, 21, 52, 20,
                                                     51, 19, 50, 18, 49, 17, 48, 16);
                for (int64_t k2 = 0; k2 < K2; ++k2) {
                    const uint16_t* v0 = V + (b0 + j0 + 2 * k2) * v_rs + kh * v_hs;
                    const bool two = 2 * k2 + 1 < kt;
                    uint32_t* dst = vpack + k2 * D;
                    for (int64_t d = 0; d < D; d += 32) {
                        const __m512i a = _mm512_loadu_si512((const void*)(v0 + d));
                        const __m512i bb = two ? _mm512_loadu_si512((const void*)(v0 + v_rs + d))
                                               : _mm512_setzero_si512();
                        _mm512_storeu_si512((void*)(dst + d),
                                            _mm512_permutex2var_epi16(a, ilo, bb));
                        _mm512_storeu_si512((void*)(dst + d + 16),
                                            _mm512_permutex2var_epi16(a, ihi, bb));
                    }
                }
            }
            /* P to bf16, round to nearest even: a row's 64 values become its 32 key pairs. */
            for (int64_t r = 0; r < R; ++r) p_to_bf16_pairs(S + r * KT, ppack + r * 32);
            for (int64_t c0 = 0; c0 < D; c0 += 64) {
                int64_t r = 0;
                for (; r + 6 <= R; r += 6)
                    pv_rows<6>(acc + r * D, D, ppack + r * 32, vpack, K2, c0);
                for (; r < R; ++r) pv_rows<1>(acc + r * D, D, ppack + r * 32, vpack, K2, c0);
            }
        }
        for (int64_t r = 0; r < R; ++r) {
            const int64_t qi = r / gqa, g = r % gqa;
            const int64_t ob = (b0 + q0 + qi) * o_rs + (kh * gqa + g) * o_hs;
            float* ar = acc + r * D;
            const float inv = (m[r] == -INFINITY || l[r] <= 0.0f) ? 0.0f : 1.0f / l[r];
            const __m512 vi = _mm512_set1_ps(inv);
            for (int64_t d = 0; d < D; d += 16)
                _mm512_storeu_ps(ar + d, _mm512_mul_ps(_mm512_loadu_ps(ar + d), vi));
            out_row(o, ob, D, ar);
        }
    }
    return true;
}
#endif

AVX_KERNEL(attn_paged) { return attn_paged_rows(a, stream, nullptr, 7, false); }

/* attn_paged with one window anchor a sequence (DSpark's drafter); no tree operand. */
AVX_KERNEL(attn_paged_anchor_window) {
    if (!a || a->n_t < 8) return RAD_E_INVAL;
    if (a->n_t > 8 && rad_arg_in(a, 8)) return RAD_E_UNSUPPORTED;
    return attn_paged_rows(a, stream, nullptr, 7, true);
}

/* attn_paged with its tree operand present, which attn_paged reads (see there). Refused without
 * one, and for a non-causal layer. */
AVX_KERNEL(attn_paged_tree) {
    if (a->n_t < 9 || !rad_arg_in(a, 8)) return RAD_E_INVAL;
    if (p_int(a, "causal", 1) != 1) return RAD_E_UNSUPPORTED;
    return AVX_FN(avx_attn_paged)(a, stream);
}

/* ------------------------------------------------------------------ attn_dense */
/* Unpaged, unquantised attention (vision towers): `cu_seqlens` bounds one image or attention
 * window per entry, so a whole batch is one launch. `causal` is a parameter so a dense
 * decoder-only prefill can use it too.
 *
 * Same online softmax as the paged form; K and V rows are consecutive in memory, so the prefetcher
 * sees one stream. */
static int attn_dense_body(const RadArgs* a, bool reference) {
    if (!rad_args_have(a, reference ? 7 : 5)) return RAD_E_INVAL;
    const RadTensor *q = &a->t[0], *k = &a->t[1], *v = &a->t[2], *cu = &a->t[3], *o = &a->t[4];

    const int64_t head_dim = p_int(a, "head_dim", q->rank >= 3 ? q->shape[q->rank - 1] : 0);
    const int64_t gqa = p_int(a, "gqa", 1);
    const int causal = (int)p_int(a, "causal", 0);
    /* As libref: causal, i - j < window; non-causal, |i - j| < window, or i - j < window and
     * j - i < window_right when that is given; 0 means none. A `block` cuts a segment into blocks
     * attending within themselves; `cu_div` reads cu_seqlens in units that many rows apart. */
    const int64_t window = p_int(a, "window", 0), wright_p = p_int(a, "window_right", 0);
    const int64_t block = p_int(a, "block", 0), cdiv = p_int(a, "cu_div", 1);
    if (head_dim <= 0 || gqa <= 0 || window < 0 || block < 0 || cdiv <= 0 || wright_p < 0 ||
        (wright_p > 0 && (causal || window == 0)))
        return RAD_E_SHAPE;
    /* The right side of a non-causal window. */
    const int64_t wright = wright_p > 0 ? wright_p : window;
    if (head_dim > AVX_HD_MAX) return RAD_E_UNSUPPORTED;

    /* A rank-2 operand is [tokens, heads * head_dim]: its head count is width / head_dim. */
    const int64_t q_heads = q->rank >= 3 ? q->shape[q->rank - 2]
                          : (q->rank == 2 ? q->shape[1] / head_dim : 1);
    const int64_t kv_heads = q_heads / gqa;
    if (kv_heads <= 0 || q_heads % gqa != 0) return RAD_E_SHAPE;
    const int64_t n_seq = numel(cu) - 1;
    if (n_seq <= 0) return RAD_E_SHAPE;
    const int64_t total_q = numel(q) / (q_heads * head_dim);
    if (total_q <= 0 || ldi(cu, offlin(cu, n_seq)) <= ldi(cu, offlin(cu, 0)))
        return RAD_E_SHAPE;                         /* zero rows is not a call (docs/OPS.md) */
    if (numel(o) < total_q * q_heads * head_dim) return RAD_E_SHAPE;
    if (numel(k) < total_q * kv_heads * head_dim) return RAD_E_SHAPE;
    if (numel(v) < total_q * kv_heads * head_dim) return RAD_E_SHAPE;

    /* attn_dense_ref, libref's checks: `mode_cu` [3 S + 1] i32 holds each sequence's text,
     * reference and target starts and the last sequence's end; `ref_log_bias` [S] f32 is added to
     * a target query's score against that sequence's reference keys, finite in [-16, 16], or
     * negative infinity, which instead keeps the reference rows to their own keys. */
    const RadTensor* modes = reference ? &a->t[5] : nullptr;
    const RadTensor* biases = reference ? &a->t[6] : nullptr;
    if (reference) {
        if (modes->dtype != RAD_I32 || modes->rank != 1 || numel(modes) != 3 * n_seq + 1 ||
            !biases->data || biases->dtype != RAD_F32 || biases->rank != 1 ||
            numel(biases) != n_seq || causal || cdiv != 1)
            return RAD_E_SHAPE;
        for (int64_t s = 0; s < n_seq; ++s) {
            const int64_t begin = ldi(cu, offlin(cu, s)), end = ldi(cu, offlin(cu, s + 1));
            const int64_t first = ldi(modes, offlin(modes, 3 * s + 1));
            const int64_t last = ldi(modes, offlin(modes, 3 * s + 2));
            const float bias = ldt(biases, s * biases->stride[0]);
            if (begin < 0 || begin >= end || end > total_q || first < begin || first > last ||
                last > end || (bias != -INFINITY &&
                               (!std::isfinite(bias) || std::fabs(bias) > 16.0f)))
                return RAD_E_SHAPE;
        }
    }

    /* All four read as libref does at any rank; a rank-2 operand is a column slice with its own
     * row stride (avx_common.h: row_stride). */
    const HeadStrides qs = head_strides(q, q_heads, head_dim);
    const HeadStrides ks = head_strides(k, kv_heads, head_dim);
    const HeadStrides vs = head_strides(v, kv_heads, head_dim);
    const HeadStrides os = head_strides(o, q_heads, head_dim);

    const float scale = p_f32(a, "scale", 1.0f / std::sqrt((float)head_dim));
#if AVX_LEVEL == 3
    /* The bf16 tile path has no score bias; the reference form takes the portable loop below. */
    if (!reference &&
        attn_dense_bf16(q, k, v, cu, o, head_dim, gqa, kv_heads, causal, window, wright, block,
                        cdiv, scale, qs.rs, qs.hs, qs.ds, ks.rs, ks.hs, ks.ds, vs.rs, vs.hs, vs.ds,
                        os.rs, os.hs, os.ds))
        return RAD_OK;
#endif

    AVX_PARALLEL_FOR_IF(n_seq * q_heads >= 2)
    for (int64_t sh = 0; sh < n_seq * q_heads; ++sh) {
        const int64_t s = sh / q_heads, h = sh % q_heads, kh = h / gqa;
        const int64_t b0 = ldi(cu, offlin(cu, s)) / cdiv;
        const int64_t b1 = ldi(cu, offlin(cu, s + 1)) / cdiv;
        float* frame = (float*)scratch_f32((size_t)(4 * head_dim + AVX_KV_TILE) + 16);
        float* qbuf = frame;
        float* kbuf = frame + head_dim;
        float* vbuf = frame + 2 * head_dim;
        float* acc  = frame + 3 * head_dim;
        float* sbuf = frame + 4 * head_dim;
        int64_t vbase[AVX_KV_TILE];

        const float bias = reference ? ldt(biases, s * biases->stride[0]) : 0.0f;
        const bool isolate = bias == -INFINITY;
        const int64_t ref_begin = reference ? ldi(modes, offlin(modes, 3 * s + 1)) : b1;
        const int64_t ref_end = reference ? ldi(modes, offlin(modes, 3 * s + 2)) : b1;

        for (int64_t i = b0; i < b1; ++i) {
            const int64_t qb = i * qs.rs + h * qs.hs, ob = i * os.rs + h * os.hs;
            int64_t jbeg = b0, jend = causal ? (i + 1) : b1;
            if (window > 0) {
                jbeg = std::max<int64_t>(b0, i - window + 1);
                if (!causal) jend = std::min<int64_t>(b1, i + wright);
            }
            if (block > 0) {
                const int64_t blk = b0 + (i - b0) / block * block;
                jbeg = std::max<int64_t>(jbeg, blk);
                jend = std::min<int64_t>(jend, blk + block);
            }
            /* A reference row under isolation sees only its own sequence's reference keys; a
             * target row (at or after ref_end) adds the bias to its scores against them. */
            if (isolate && i >= ref_begin && i < ref_end) {
                jbeg = ref_begin;
                jend = ref_end;
            }
            const bool biased = !isolate && bias != 0.0f && i >= ref_end;
            const float* qv = head_f32(q, qb, qs.ds, head_dim, 1.0f, qbuf);
            for (int64_t d = 0; d < head_dim; ++d) acc[d] = 0.0f;
            float m = -INFINITY, l = 0.0f;
            int ntile = 0;

            auto flush = [&]() {
                if (ntile == 0) return;
                tile_rescale(sbuf, ntile, acc, head_dim, &m, &l);
                if (m == -INFINITY) { ntile = 0; return; }
                tile_exp_vec(sbuf, ntile, m);
                for (int t = 0; t < ntile; ++t) {
                    const float w = sbuf[t];
                    l += w;
                    axpy(acc, head_f32(v, vbase[t], vs.ds, head_dim, 1.0f, vbuf), w, head_dim);
                }
                ntile = 0;
            };

            for (int64_t j = jbeg; j < jend; ++j) {
                const float* kvr = head_f32(k, j * ks.rs + kh * ks.hs, ks.ds, head_dim, 1.0f, kbuf);
                sbuf[ntile] = dotf(qv, kvr, head_dim) * scale +
                              (biased && j >= ref_begin && j < ref_end ? bias : 0.0f);
                vbase[ntile] = j * vs.rs + kh * vs.hs;
                if (++ntile == AVX_KV_TILE) flush();
            }
            flush();
            attn_store_row(o, ob, os.ds, acc, head_dim, m, l);
        }
    }
    return RAD_OK;
}

AVX_KERNEL(attn_dense) { return attn_dense_body(a, false); }

/* attn_dense with a logit bias from a sequence's target queries to its reference keys (Krea 2's
 * edits), libref's attn_dense_ref: non-causal, cu_div 1. */
AVX_KERNEL(attn_dense_ref) { return attn_dense_body(a, true); }

/* ------------------------------------------------------------------ attn_local_rel */
/* libref's local attention with a relative-position term (Gemma 4's audio). A query sees at most
 * left + 1 keys (13 for that checkpoint), so this is libref's loop, vectorised along the head and
 * parallel over (row, head). */
AVX_KERNEL(attn_local_rel) {
    if (!rad_args_have(a, 7)) return RAD_E_INVAL;
    const RadTensor *q = &a->t[0], *k = &a->t[1], *v = &a->t[2], *rk = &a->t[3];
    const RadTensor *pds = &a->t[4], *cu = &a->t[5], *o = &a->t[6];
    const int64_t D = p_int(a, "head_dim", 0), H = p_int(a, "n_head", 0);
    const int64_t L = p_int(a, "left", 0), R = p_int(a, "right", 0);
    const int64_t cdiv = p_int(a, "cu_div", 1);
    const float cap = p_f32(a, "softcap", 0.0f);
    if (D <= 0 || H <= 0 || L < 0 || cdiv <= 0 || !(cap > 0.0f)) return RAD_E_SHAPE;
    if (R != 0) return RAD_E_UNSUPPORTED;
    if (D > AVX_HD_MAX || L + 1 > AVX_HD_MAX) return RAD_E_UNSUPPORTED;
    const int64_t Wd = H * D;
    if (numel(pds) < D || numel(rk) < (L + 1) * Wd) return RAD_E_SHAPE;
    const int64_t S = numel(cu) - 1;
    if (S <= 0) return RAD_E_SHAPE;
    const int64_t Mq = numel(q) / Wd, Mk = numel(k) / Wd, Mv = numel(v) / Wd, Mo = numel(o) / Wd;
    if (Mq <= 0 || Mo <= 0 || ldi(cu, offlin(cu, S)) <= ldi(cu, offlin(cu, 0)))
        return RAD_E_SHAPE;                         /* zero rows is not a call (docs/OPS.md) */
    const int64_t q_rs = row_stride(q, Wd), k_rs = row_stride(k, Wd), v_rs = row_stride(v, Wd);
    const int64_t r_rs = row_stride(rk, Wd), o_rs = row_stride(o, Wd);
    const int64_t q_ds = laststride(q), k_ds = laststride(k), v_ds = laststride(v);
    const int64_t r_ds = laststride(rk), o_ds = laststride(o);

    const float qs = (float)(1.0 / std::sqrt((double)D) / std::log(2.0));
    const float ks = (float)(std::log(1.0 + std::exp(1.0)) / std::log(2.0));
    /* softplus(pds), rounded to the weight's dtype as the reference evaluates it on the bf16
     * parameter (as libref does); the query's whole scale is folded into one vector. */
    float* spd = (float*)scratch_raw((size_t)D * sizeof(float) + 64);
    for (int64_t d = 0; d < D; ++d) {
        const float x = ldt(pds, d * laststride(pds));
        const float sp = x > 20.0f ? x : (x > 0.0f ? x + sc_log1p(sc_exp(-x))
                                                   : sc_log1p(sc_exp(x)));
        float r = sp;
        if (pds->dtype == RAD_BF16) r = rad_bf16_to_f32(rad_f32_to_bf16(sp));
        else if (pds->dtype == RAD_F16) r = rad_f16_to_f32(rad_f32_to_f16(sp));
        spd[d] = r;
    }

    for (int64_t s = 0; s < S; ++s) {
        const int64_t c0 = ldi(cu, offlin(cu, s)), c1 = ldi(cu, offlin(cu, s + 1));
        if (c0 % cdiv || c1 % cdiv || c1 < c0) return RAD_E_SHAPE;
        const int64_t t0 = c0 / cdiv, t1 = c1 / cdiv;
        if (t1 > Mq || t1 > Mk || t1 > Mv || t1 > Mo) return RAD_E_SHAPE;

        AVX_PARALLEL_FOR_IF((t1 - t0) * H * (L + 1) * D >= AVX_PAR_MIN)
        for (int64_t ih = 0; ih < (t1 - t0) * H; ++ih) {
            const int64_t i = t0 + ih / H, h = ih % H;
            float* frame = scratch_f32((size_t)(4 * D + L + 1) + 16);
            float* qf = frame;
            float* kb = frame + D;
            float* acc = frame + 2 * D;
            float* tmp = frame + 3 * D;
            float* lg = frame + 4 * D;
            const float* qv = head_f32(q, i * q_rs + h * D * q_ds, q_ds, D, 1.0f, tmp);
            for (int64_t d = 0; d < D; ++d) qf[d] = qv[d] * qs * spd[d];
            const int64_t j0 = i - L > t0 ? i - L : t0;
            float mx = -INFINITY;
            for (int64_t j = j0; j <= i; ++j) {
                const float* kv = head_f32(k, j * k_rs + h * D * k_ds, k_ds, D, 1.0f, tmp);
                for (int64_t d = 0; d < D; ++d) kb[d] = kv[d] * ks;
                float ac = dotf(qf, kb, D);
                const float* rv = head_f32(rk, (i - j) * r_rs + h * D * r_ds, r_ds, D, 1.0f, tmp);
                ac += dotf(qf, rv, D);
                const float x = cap * sc_tanh(ac / cap);
                lg[j - j0] = x;
                mx = x > mx ? x : mx;
            }
            float sum = 0.0f;
            for (int64_t j = j0; j <= i; ++j) {
                lg[j - j0] = sc_exp(lg[j - j0] - mx);
                sum += lg[j - j0];
            }
            for (int64_t d = 0; d < D; ++d) acc[d] = 0.0f;
            for (int64_t j = j0; j <= i; ++j)
                axpy(acc, head_f32(v, j * v_rs + h * D * v_ds, v_ds, D, 1.0f, tmp),
                     lg[j - j0] / sum, D);
            const int64_t ob = i * o_rs + h * D * o_ds;
            if (o_ds == 1) out_row(o, ob, D, acc);
            else for (int64_t d = 0; d < D; ++d) stt(o, ob + d * o_ds, acc[d]);
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ kv_store */
/* The cache operand is INOUT, not OUT: only the mapped slots are written and every other slot
 * must survive (the buffer planner relies on this).
 *
 * A negative slot is skipped; that is how a padded batch row says it has no cache slot. libr4d
 * treats slot <= 0 as null because vLLM reserves block 0, but slot 0 is valid in general, so only
 * negative slots are skipped (libref's rule). */
/* The scatter: token t's k and v rows into its slot of every KV head. MODE 3 rotates and quantises
 * them into the rotated int4 / int6 caches (`bits`, abi/rad_kv_i4r.h); MODE 2 writes the int8
 * cache's codes and scales (kv_i8_put); MODE 1 multiplies the rows by the fp8 cache's inverse
 * descales `ks` and `vs`; MODE 0 stores the values themselves, a separate instantiation so the
 * common path carries no scale. */
template <int MODE>
static void kv_scatter(const RadTensor* k, const RadTensor* v, const RadTensor* sm,
                       const RadTensor* kv, const KVView& kvv, int64_t M, int64_t kv_heads,
                       int64_t head_dim, int64_t block_size, int64_t k_rs, int64_t k_hs,
                       int64_t k_ds, int64_t v_rs, int64_t v_hs, int64_t v_ds, float ks,
                       float vs, int bits = 0) {
    constexpr bool I8 = MODE == 2, SCALED = MODE == 1, I4R = MODE == 3;
    AVX_PARALLEL_FOR_IF(M * kv_heads * head_dim >= AVX_PAR_MIN)
    for (int64_t t = 0; t < M; ++t) {
        const int64_t slot = ldi(sm, offlin(sm, t));
        if (slot < 0) continue;
        const int64_t blk = slot / block_size, off = slot % block_size;
        float* buf = scratch_f32((size_t)head_dim);
        for (int64_t h = 0; h < kv_heads; ++h) {
            const int64_t cb = blk * kvv.sb + h * kvv.sh + off * kvv.so;
            if constexpr (I4R) {
                for (int64_t d = 0; d < head_dim; ++d) buf[d] = ldt(k, t * k_rs + h * k_hs + d * k_ds);
                rad_kvr_put((uint8_t*)kv->data + cb, (int)head_dim, bits, 0, buf);
                for (int64_t d = 0; d < head_dim; ++d) buf[d] = ldt(v, t * v_rs + h * v_hs + d * v_ds);
                rad_kvr_put((uint8_t*)kv->data + cb, (int)head_dim, bits, 1, buf);
                continue;
            }
            if constexpr (I8) {
                for (int64_t d = 0; d < head_dim; ++d)
                    buf[d] = ldt(k, t * k_rs + h * k_hs + d * k_ds);
                kv_i8_put(kv->data, cb, head_dim, 0, buf);
                for (int64_t d = 0; d < head_dim; ++d)
                    buf[d] = ldt(v, t * v_rs + h * v_hs + d * v_ds);
                kv_i8_put(kv->data, cb, head_dim, 1, buf);
                continue;
            }
            /* A whole head at a time through the row converter; strided operands go per
             * element. */
            auto put_half = [&](const RadTensor* src, int64_t sb, int64_t sds, int64_t dst_off,
                                float sc) {
                if (sds == 1 && kvv.sd == 1) {
                    row_to_f32(src->dtype, byte_at(src->data, src->dtype, sb), buf, head_dim);
                    if constexpr (SCALED)
                        for (int64_t d = 0; d < head_dim; ++d) buf[d] *= sc;
                    out_row(kv, dst_off, head_dim, buf);
                } else {
                    for (int64_t d = 0; d < head_dim; ++d) {
                        const float x = ldt(src, sb + d * sds);
                        stt(kv, dst_off + d * kvv.sd, SCALED ? x * sc : x);
                    }
                }
            };
            put_half(k, t * k_rs + h * k_hs, k_ds, cb, ks);
            put_half(v, t * v_rs + h * v_hs, v_ds, cb + head_dim * kvv.sd, vs);
        }
    }
}

static inline void kv_row_i8_put(uint8_t* dst, const RadTensor* k, int64_t kx, int64_t k_ds,
                                 const RadTensor* v, int64_t vx, int64_t v_ds,
                                 int64_t head_dim, int64_t L, int64_t R) {
    constexpr int64_t kBlk = 128;
    constexpr float kRotScale = 0.08838834764831844f; /* 1 / sqrt(128) */
    auto col_f = [&](int64_t c) -> float {
        return c < head_dim ? ldt(k, kx + c * k_ds) : ldt(v, vx + (c - head_dim) * v_ds);
    };
    uint8_t* codes = dst;
    uint8_t* scales = dst + L;
    uint8_t* rope = dst + L + 4 * (L / kBlk);
    for (int64_t b = 0; b < L / kBlk; ++b) {
        float x[kBlk];
        for (int64_t i = 0; i < kBlk; ++i) x[i] = col_f(b * kBlk + i);
        for (int64_t h = 1; h < kBlk; h <<= 1) {
            for (int64_t j = 0; j < kBlk; j += 2 * h) {
                for (int64_t i = 0; i < h; ++i) {
                    const float a = x[j + i], bb = x[j + i + h];
                    x[j + i] = a + bb;
                    x[j + i + h] = a - bb;
                }
            }
        }
        float m = 0.0f;
        for (int64_t i = 0; i < kBlk; ++i) m = std::fmax(m, std::fabs(x[i]));
        const float qsc = m * (1.0f / 127.0f);
        const float inv = (m > 0.0f && std::isfinite(m) && qsc > 0.0f) ? (1.0f / qsc) : 0.0f;
        const bool live = std::isfinite(inv) && inv > 0.0f;
        const float sc = live ? qsc * kRotScale : 1.0f;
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

AVX_KERNEL(kv_store) {
    if (!rad_args_have(a, 4)) return RAD_E_INVAL;
    const RadTensor *k = &a->t[0], *v = &a->t[1], *sm = &a->t[2], *kv = &a->t[3];

    const int64_t head_dim = p_int(a, "head_dim", k->rank >= 3 ? k->shape[k->rank - 1] : 0);
    const int64_t block_size = p_int(a, "block_size", 0);
    const int64_t kv_heads = p_int(a, "n_head_kv", kv->rank == 4 ? kv->shape[1] : 0);
    const int64_t rope_dim = p_int(a, "rope_dim", 0);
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
        const HeadStrides ks_ = head_strides(k, 1, head_dim);
        const HeadStrides vs_ = head_strides(v, 1, head_dim);
        const KVView kvv = kv_view(kv, head_dim, block_size, 1);
        for (int64_t t = 0; t < M; ++t) {
            const int64_t slot = ldi(sm, offlin(sm, t));
            if (slot >= 0 && n_blocks > 0 && slot / block_size >= n_blocks) return RAD_E_SHAPE;
        }
        AVX_PARALLEL_FOR_IF(M * head_dim >= AVX_PAR_MIN)
        for (int64_t t = 0; t < M; ++t) {
            const int64_t slot = ldi(sm, offlin(sm, t));
            if (slot < 0) continue;
            const int64_t cb = (slot / block_size) * kvv.sb + (slot % block_size) * kvv.so;
            kv_row_i8_put((uint8_t*)kv->data + cb, k, t * ks_.rs, ks_.ds, v, t * vs_.rs, vs_.ds,
                          head_dim, L, R);
        }
        return RAD_OK;
    }
    if (kv->rank == 4 && (kv->shape[1] != kv_heads || kv->shape[2] != block_size ||
                          (!rad_kvr_bits(kv->dtype) && kv->shape[3] < 2 * head_dim)))
        return RAD_E_SHAPE;

    const int64_t M = numel(sm);
    if (M <= 0 || numel(k) < M * kv_heads * head_dim || numel(v) < M * kv_heads * head_dim)
        return RAD_E_SHAPE;
    const int64_t n_blocks = kv->rank == 4 ? kv->shape[0] : 0;
    const int rbits = rad_kvr_bits(kv->dtype);
    const bool i4r = rbits != 0;
    if (i4r && !kv_i4r_shape(kv, head_dim, rbits)) return RAD_E_SHAPE;

    /* `k` and `v` may arrive rank 2 as column slices of the fused QKV plane, whose row stride is
     * the whole projection's width, so the stride comes from row_stride, not the shape (as in
     * libref). */
    const HeadStrides ks_ = head_strides(k, kv_heads, head_dim);
    const HeadStrides vs_ = head_strides(v, kv_heads, head_dim);
    const KVView kvv = kv_view(kv, head_dim, block_size, kv_heads);
    const bool i8 = kv->dtype == RAD_I8;
    if (i8 && !kv_i8_shape(kv, head_dim)) return RAD_E_SHAPE;
    /* An fp8 cache (GLM-5.3's latent attention) stores k / k_scale and v / v_scale, the scales
     * being the reader's descales (default 1.0), as libref and libr4d store it. */
    const bool  fp8 = kv->dtype == RAD_F8E4M3 || kv->dtype == RAD_F8E5M2;
    const float ks = fp8 ? 1.0f / p_f32(a, "k_scale", 1.0f) : 1.0f;
    const float vs = fp8 ? 1.0f / p_f32(a, "v_scale", 1.0f) : 1.0f;

    /* Validated before the loop; an OpenMP body cannot return. */
    for (int64_t t = 0; t < M; ++t) {
        const int64_t slot = ldi(sm, offlin(sm, t));
        if (slot >= 0 && n_blocks > 0 && slot / block_size >= n_blocks) return RAD_E_SHAPE;
    }

    if (i4r)
        kv_scatter<3>(k, v, sm, kv, kvv, M, kv_heads, head_dim, block_size, ks_.rs, ks_.hs, ks_.ds,
                      vs_.rs, vs_.hs, vs_.ds, ks, vs, rbits);
    else if (i8)
        kv_scatter<2>(k, v, sm, kv, kvv, M, kv_heads, head_dim, block_size, ks_.rs, ks_.hs, ks_.ds,
                      vs_.rs, vs_.hs, vs_.ds, ks, vs);
    else if (ks != 1.0f || vs != 1.0f)
        kv_scatter<1>(k, v, sm, kv, kvv, M, kv_heads, head_dim, block_size, ks_.rs, ks_.hs, ks_.ds,
                      vs_.rs, vs_.hs, vs_.ds, ks, vs);
    else
        kv_scatter<0>(k, v, sm, kv, kvv, M, kv_heads, head_dim, block_size, ks_.rs, ks_.hs, ks_.ds,
                      vs_.rs, vs_.hs, vs_.ds, ks, vs);
    return RAD_OK;
}

/* ------------------------------------------------------------------ rmsnorm_kv_store */
/* The normalized latent store (libref/ref_attn.cpp, ref_rmsnorm_kv_store): rmsnorm into y through
 * the level's own row kernel, then kv_store of y's two halves through the level's own store. Both
 * are the calls the unfused pair makes, so y and the cache bytes are unchanged. */
AVX_KERNEL(rmsnorm_kv_store) {
    if (!a || !a->t || a->n_t < 5) return RAD_E_INVAL;
    const int64_t n = p_int(a, "n", 0), hd = p_int(a, "head_dim", 0);
    const int64_t kvh = p_int(a, "n_head_kv", 1);
    const RadTensor& y = a->t[2];
    if (y.rank != 2 || y.shape[0] <= 0) return RAD_E_SHAPE;
    const int64_t M = y.shape[0];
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
    const int rc = avx_table_live()->rmsnorm(&na, nullptr);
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
    return avx_table_live()->kv_store(&sa, nullptr);
}

/* ------------------------------------------------------------------ kv_store_streamed */
/* kv_store for a streamed group (libref/ref_attn.cpp, ref_kv_store_streamed): `host` written
 * always, `kv_cache[res[block]]` only where the block is resident. Both planes are the same paged
 * layout seen as the cache's dtype, so one conversion writes both: the int8 cache's codes and
 * scales, E4M3 as kv_store_fp8, or bf16 the value itself. `res` is read, never written. */
AVX_KERNEL(kv_store_streamed) {
    if (!rad_args_have(a, 6)) return RAD_E_INVAL;
    const RadTensor *k = &a->t[0], *v = &a->t[1], *sm = &a->t[2], *kv = &a->t[3];
    const RadTensor *res = &a->t[4], *host = &a->t[5];
    const RadTensor* sb = rad_arg_in(a, 6);

    const int64_t head_dim = p_int(a, "head_dim", k->rank >= 3 ? k->shape[k->rank - 1] : 0);
    const int64_t block_size = p_int(a, "block_size", 0);
    const int64_t kv_heads = p_int(a, "n_head_kv", 0);
    const int64_t rope_dim = p_int(a, "rope_dim", 0);
    if (head_dim <= 0 || block_size <= 0 || kv_heads <= 0 || rope_dim < 0) return RAD_E_SHAPE;
    if (k->dtype != RAD_BF16 || v->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (sm->dtype != RAD_I32 || res->dtype != RAD_I32) return RAD_E_DTYPE;
    if (host->dtype != RAD_U8) return RAD_E_DTYPE;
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
    const int64_t rowe = (i8 && rope_dim > 0) ? L_rot + 4 * (L_rot / 128) + 2 * rope_dim
                       : i8  ? 2 * head_dim + 4
                       : i4r ? rad_kvr_row_bytes(head_dim, rbits)
                             : 2 * head_dim;   /* a token's row in a head */
    if (kv->rank != 4 || kv->shape[1] != kv_heads || kv->shape[2] != block_size ||
        kv->shape[3] != rowe || kv->stride[3] != 1) return RAD_E_SHAPE;
    if (host->rank != 2) return RAD_E_SHAPE;

    /* Both planes are dense rows of one block of one layer, so one offset addresses both. */
    const int64_t row = kv_heads * block_size * rowe * (kv->dtype == RAD_BF16 ? 2 : 1);
    const int64_t slots = kv->shape[0], blocks = host->shape[0];
    if (host->shape[1] != row ||
        host->stride[0] * rad_dtype_bytes(host->dtype, 1) != row) return RAD_E_STRIDE;
    if (kv->stride[0] * rad_dtype_bytes(kv->dtype, 1) != row) return RAD_E_STRIDE;
    if (slots <= 0 || blocks <= 0) return RAD_E_SHAPE;
    if (numel(res) < blocks || res->stride[0] != 1) return RAD_E_SHAPE;
    if (sb && (sb->dtype != RAD_I32 || sb->stride[0] != 1 || numel(sb) < slots))
        return RAD_E_SHAPE;

    const int64_t M = numel(sm);
    if (M <= 0 || numel(k) < M * kv_heads * head_dim ||
        numel(v) < M * kv_heads * head_dim) return RAD_E_SHAPE;

    const HeadStrides ks_ = head_strides(k, kv_heads, head_dim);
    const HeadStrides vs_ = head_strides(v, kv_heads, head_dim);
    /* Refused before the first write, as libref refuses it (the device row, which cannot return a
     * status from its kernel, guards these instead). */
    int32_t* const R = (int32_t*)res->data;
    int32_t* const SB = sb ? (int32_t*)sb->data : nullptr;
    for (int64_t t = 0; t < M; ++t) {
        const int64_t slot = ldi(sm, offlin(sm, t));
        if (slot < 0) continue;
        const int64_t blk = slot / block_size;
        if (blk >= blocks) return RAD_E_SHAPE;
        if (R[blk] < -1 || R[blk] >= slots) return RAD_E_INVAL;
    }
    if (SB) {
        for (int64_t t = 0; t < M; ++t) {
            const int64_t slot = ldi(sm, offlin(sm, t));
            if (slot < 0 || (slot % block_size) != 0) continue;
            const int64_t blk = slot / block_size;
            if (blk >= slots || (R[blk] >= 0 && R[blk] < slots)) continue;
            if (SB[blk] != -1 && SB[blk] != (int32_t)blk) continue;
            if (R[blk] != -1 && R[blk] != (int32_t)blk) continue;
            SB[blk] = (int32_t)blk;
            R[blk] = (int32_t)blk;
        }
    }

    /* The mirror seen as the plane it holds: the ring's layout over the mirror's bytes. */
    RadTensor hkv = *kv;
    hkv.data = host->data;
    hkv.shape[0] = blocks;
    const KVView kvv = kv_view(kv, head_dim, block_size, kv_heads);
    const KVView hv  = kv_view(&hkv, head_dim, block_size, kv_heads);

    AVX_PARALLEL_FOR_IF(M * kv_heads * head_dim >= AVX_PAR_MIN)
    for (int64_t t = 0; t < M; ++t) {
        const int64_t slot = ldi(sm, offlin(sm, t));
        if (slot < 0) continue;
        const int64_t blk = slot / block_size, off = slot % block_size;
        const int64_t hb = blk * hv.sb + off * hv.so;
        const int64_t cb = R[blk] >= 0 ? R[blk] * kvv.sb + off * kvv.so : -1;
        float* buf = (i8 || i4r) ? scratch_f32((size_t)head_dim) : nullptr;
        for (int64_t h = 0; h < kv_heads; ++h) {
            const int64_t kx = t * ks_.rs + h * ks_.hs, vx = t * vs_.rs + h * vs_.hs;
            if (i4r) {
                uint8_t* const hp = (uint8_t*)hkv.data + hb + h * hv.sh;
                uint8_t* const cp = cb >= 0 ? (uint8_t*)kv->data + cb + h * kvv.sh : nullptr;
                for (int64_t d = 0; d < head_dim; ++d) buf[d] = ldt(k, kx + d * ks_.ds);
                rad_kvr_put(hp, (int)head_dim, rbits, 0, buf);
                for (int64_t d = 0; d < head_dim; ++d) buf[d] = ldt(v, vx + d * vs_.ds);
                rad_kvr_put(hp, (int)head_dim, rbits, 1, buf);
                /* The token's whole row, both halves and both scales: the same bytes in the ring. */
                if (cp) std::memcpy(cp, hp, (size_t)rowe);
                continue;
            }
            if (i8) {
                if (rope_dim > 0) {
                    uint8_t* const hp = (uint8_t*)hkv.data + hb + h * hv.sh;
                    kv_row_i8_put(hp, k, kx, ks_.ds, v, vx, vs_.ds, head_dim, L_rot, rope_dim);
                    if (cb >= 0) std::memcpy((uint8_t*)kv->data + cb + h * kvv.sh, hp, (size_t)rowe);
                    continue;
                }
                for (int64_t d = 0; d < head_dim; ++d) buf[d] = ldt(k, kx + d * ks_.ds);
                kv_i8_put(hkv.data, hb + h * hv.sh, head_dim, 0, buf);
                for (int64_t d = 0; d < head_dim; ++d) buf[d] = ldt(v, vx + d * vs_.ds);
                kv_i8_put(hkv.data, hb + h * hv.sh, head_dim, 1, buf);
                if (cb >= 0)
                    std::memcpy((uint8_t*)kv->data + cb + h * kvv.sh,
                                (const uint8_t*)hkv.data + hb + h * hv.sh, (size_t)rowe);
                continue;
            }
            for (int64_t d = 0; d < head_dim; ++d) {
                const float xk = ldt(k, kx + d * ks_.ds) * ks;
                const float xv = ldt(v, vx + d * vs_.ds) * vs;
                stt(&hkv, hb + h * hv.sh + d * hv.sd, xk);
                stt(&hkv, hb + h * hv.sh + (head_dim + d) * hv.sd, xv);
                if (cb >= 0) {
                    stt(kv, cb + h * kvv.sh + d * kvv.sd, xk);
                    stt(kv, cb + h * kvv.sh + (head_dim + d) * kvv.sd, xv);
                }
            }
        }
    }
    return RAD_OK;
}

/* ================================================================== rotary
 *
 * NeoX pairs element i with i + rotary_dim/2; GPT-J ("interleaved") pairs 2i with 2i+1. The style
 * is a checkpoint property and therefore a parameter; the wrong one still produces fluent text
 * with broken positions.
 *
 * libref computes 1/pow(theta, 2i/rot) and a cos and sin for every (token, head, i). The angle
 * depends only on (position, i), so here each token's cos/sin table is built once and reused for
 * all n_head + n_head_kv heads, and the inverse frequencies once per launch. Same computations,
 * so bit-identical.
 *
 * cos/sin stay libm calls: a vector sincos would be a polynomial with its own accuracy, and
 * positions are sensitive to fractions of an ulp. */
/* Multi-component modes (docs/OPS.md, `rope`): which position component drives each of the rot/2
 * frequencies, and for `axial` a frequency ladder per section. Same rule as libref's rope_freqs. */
enum { ROPE_NEOX = 0, ROPE_GPTJ = 1, ROPE_MROPE = 2, ROPE_IMROPE = 3, ROPE_AXIAL = 4 };

/* A position as libref's rope_pos reads it, divided by the position scale: a float operand's own
 * value (a fractional coordinate), an integer operand's integer. */
static inline float rope_pos(const RadTensor* pos, int64_t off, float div) {
    const uint32_t dt = pos->dtype;
    const bool flt = dt == RAD_F32 || dt == RAD_BF16 || dt == RAD_F16;
    return (flt ? ldt(pos, off) : (float)ldi(pos, off)) / div;
}

/* cos in [0, half), sin in [half, rot): the layout `rope_table` writes.
 *
 * Not sincosf: it gives the same bits but glibc's joint wrapper is slower than two separate
 * fast-path calls. */
static void angles(float* cs, const float* invf, int64_t half, float pos) {
    for (int64_t i = 0; i < half; ++i) {
        const float ang = pos * invf[i];
        cs[i] = sc_cos(ang);
        cs[half + i] = sc_sin(ang);
    }
}

/* As `angles`, with a position per component; frequency i reads component comp[i]. */
static void angles_multi(float* cs, const float* invf, const int* comp, int64_t half,
                         const float* pos) {
    for (int64_t i = 0; i < half; ++i) {
        const float ang = pos[comp[i]] * invf[i];
        cs[i] = sc_cos(ang);
        cs[half + i] = sc_sin(ang);
    }
}

static void rope_head(const RadTensor* t, int64_t base, int64_t ds, int64_t rot, int mode,
                      const float* cs, int64_t half, float* buf) {
    if (mode == ROPE_NEOX && ds == 1) {
        /* x0 and x1 are contiguous runs of `half`, so the rotation is all vector work. */
        row_to_f32(t->dtype, byte_at(t->data, t->dtype, base), buf, rot);
        int64_t i = 0;
        for (; i + VF_N <= half; i += VF_N) {
            const vf x0 = vf_loadu(buf + i), x1 = vf_loadu(buf + half + i);
            const vf c = vf_loadu(cs + i), s = vf_loadu(cs + half + i);
            vf_storeu(buf + i, vf_sub(vf_mul(x0, c), vf_mul(x1, s)));
            vf_storeu(buf + half + i, vf_add(vf_mul(x0, s), vf_mul(x1, c)));
        }
        for (; i < half; ++i) {
            const float x0 = buf[i], x1 = buf[half + i];
            buf[i] = x0 * cs[i] - x1 * cs[half + i];
            buf[half + i] = x0 * cs[half + i] + x1 * cs[i];
        }
        out_row(t, base, rot, buf);
        return;
    }
    /* GPT-J's interleave and every strided case, scalar: adjacent pairs would need a
     * de-interleave and re-interleave, not worth it for a layout only older checkpoints use. */
    for (int64_t i = 0; i < half; ++i) {
        const int64_t i0 = (mode == ROPE_GPTJ) ? 2 * i : i;
        const int64_t i1 = (mode == ROPE_GPTJ) ? 2 * i + 1 : i + half;
        const float x0 = ldt(t, base + i0 * ds), x1 = ldt(t, base + i1 * ds);
        const float c = cs[i], s = cs[half + i];
        stt(t, base + i0 * ds, x0 * c - x1 * s);
        stt(t, base + i1 * ds, x0 * s + x1 * c);
    }
}

/* Inverse frequencies. `den` is the width the frequency ladder is measured in: `rot` for a `rotary`
 * ladder (a partial rotary is a full rotation of its own width), `head_dim` for `head` (the
 * proportional variant). Shared by `rope` and `rope_table` so both compute the same angles. */
static float* inv_freqs(int64_t half, int64_t den, float theta) {
    float* f = (float*)scratch_raw((size_t)half * sizeof(float));
    for (int64_t i = 0; i < half; ++i)
        f[i] = 1.0f / sc_pow(theta, (float)(2 * i) / (float)den);
    return f;
}

/* Resolves the `ladder` parameter (see inv_freqs): absent or `rotary` gives `rot`, `head` gives
 * `head_dim`. Unknown values are refused. */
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

/* Parses up to `cap` space-separated integers from `s` (rejecting <= 0 when `pos_only`). */
static int parse_i64_list(const char* s, int64_t* dst, int cap, bool pos_only, int* n_out) {
    int n = 0;
    for (const char* v = s; v && *v && n < cap;) {
        char* e = nullptr;
        const long long x = std::strtoll(v, &e, 10);
        if (e == v) break;
        if (pos_only && x <= 0) return RAD_E_SHAPE;
        dst[n++] = x;
        v = e;
    }
    *n_out = n;
    return RAD_OK;
}

AVX_KERNEL(rope) {
    if (!rad_args_have(a, 2)) return RAD_E_INVAL;
    const RadTensor *qkv = &a->t[0], *pos = &a->t[1];

    const int64_t head_dim = p_int(a, "head_dim", 0);
    const int64_t n_head = p_int(a, "n_head", 0);
    const int64_t n_head_kv = p_int(a, "n_head_kv", 0);
    const float theta = p_f32(a, "theta", 10000.0f);
    const float rscale = p_f32(a, "scale", 1.0f);
    static const char* kModes[] = { "neox", "gptj", "mrope", "imrope", "axial" };
    const int mode = p_enum(a, "mode", kModes, 5, -1);
    if (mode < 0) return RAD_E_UNSUPPORTED;
    int64_t rot = p_int(a, "rotary_dim", head_dim);
    if (head_dim <= 0 || n_head <= 0 || n_head_kv < 0 || rot <= 0 || rot > head_dim || (rot & 1))
        return RAD_E_SHAPE;
    int64_t den;
    const int lrc = rope_ladder(a, rot, head_dim, &den);
    if (lrc != RAD_OK) return lrc;

    /* Positions: [M], one component per token, or [C, M] component-major with `sections`. */
    int64_t sec[8] = {};
    int n_sec = 0;
    if (int rc = parse_i64_list(p_str(a, "sections", nullptr), sec, 8, true, &n_sec)) return rc;
    const bool multi = pos->rank >= 2;
    const int64_t n_comp = multi ? pos->shape[0] : 1;
    if (multi && (mode <= ROPE_GPTJ || n_sec <= 0 || n_comp > 8 ||
                  n_comp < (mode == ROPE_IMROPE ? 3 : n_sec)))
        return RAD_E_SHAPE;

    const int64_t stride_row = (n_head + 2 * n_head_kv) * head_dim;
    const int64_t M = multi ? pos->shape[1] : numel(pos);
    if (M <= 0 || numel(qkv) < M * stride_row) return RAD_E_SHAPE;
    const int64_t rs = qkv->rank >= 2 ? qkv->stride[qkv->rank - 2] : stride_row;
    const int64_t ds = laststride(qkv);
    /* The proportional ladder (`head`) is HF's: the rotation spans the whole head (pair i is
     * (i, i + head_dim/2)) and every frequency past rotary_dim/2 is zero (libref: ref_rope). */
    const int64_t nfreq = rot / 2;
    /* `rotary_offset`: the rotated span starts this many channels into each head; `inverse` 1
     * rotates by -angle (libref: ref_rope). An offset beside the proportional ladder's whole-head
     * span is refused, as there. */
    const int64_t rot_off = p_int(a, "rotary_offset", 0);
    const int64_t inverse = p_int(a, "inverse", 0);
    if (inverse != 0 && inverse != 1) return RAD_E_INVAL;
    if (rot_off < 0 || rot_off + rot > head_dim) return RAD_E_SHAPE;
    if (den == head_dim && rot < head_dim && rot_off != 0) return RAD_E_SHAPE;
    if (den == head_dim && rot < head_dim && !multi && mode == ROPE_NEOX) rot = head_dim;
    const int64_t half = rot / 2;
    if (half > AVX_HD_MAX / 2) return RAD_E_UNSUPPORTED;
    float* invf = inv_freqs(half, den, theta);
    int comp[AVX_HD_MAX / 2];          /* filled and read only for multi-component positions */
    if (multi) {
        int64_t start[8] = {}, total = 0;
        for (int c = 0; c < n_sec; ++c) { start[c] = total; total += sec[c]; }
        if ((mode == ROPE_MROPE || mode == ROPE_AXIAL) && total != half) return RAD_E_SHAPE;
        for (int64_t i = 0; i < half; ++i) {
            int c = 0;
            if (mode == ROPE_MROPE || mode == ROPE_AXIAL) {
                while (c + 1 < n_sec && i >= start[c + 1]) ++c;
                if (mode == ROPE_AXIAL)
                    invf[i] = 1.0f / sc_pow(theta, (float)(2 * (i - start[c])) /
                                                     (float)(2 * sec[c]));
            } else if (mode == ROPE_IMROPE) {
                if (i % 3 == 1 && i < 3 * sec[1]) c = 1;
                else if (i % 3 == 2 && i < 3 * sec[2]) c = 2;
            }
            comp[i] = c;
        }
    }
    const int pair_mode = mode == ROPE_GPTJ ? ROPE_GPTJ : ROPE_NEOX;
    const RadYarn yarn = rad_yarn_args(a);
    if (!rad_yarn_valid(yarn)) return RAD_E_INVAL;
    if (yarn.factor != 0.0f) {
        if (mode == ROPE_AXIAL || rscale != 1.0f) return RAD_E_UNSUPPORTED;
        for (int64_t i = 0; i < half; ++i) invf[i] = yarn.frequency(invf[i], (int)i);
    }
    /* Llama 3's frequency scaling, refused beside YaRN or a multi-component mode as libref
     * refuses it. */
    const RadLlama3 l3 = rad_llama3_args(a);
    if (!rad_llama3_valid(l3) || (l3.factor != 0.0f && yarn.factor != 0.0f)) return RAD_E_INVAL;
    if (l3.factor != 0.0f) {
        if (mode == ROPE_AXIAL || multi) return RAD_E_UNSUPPORTED;
        for (int64_t i = 0; i < half; ++i) invf[i] = l3.frequency(invf[i]);
    }
    for (int64_t i = nfreq; i < half; ++i) invf[i] = 0.0f;
    const int64_t pcs = multi ? pos->stride[0] : 0, pms = multi ? pos->stride[1] : 0;

    AVX_PARALLEL_FOR_IF(M * (n_head + n_head_kv) * rot >= AVX_PAR_MIN)
    for (int64_t m = 0; m < M; ++m) {
        const float div = rscale != 0.0f ? rscale : 1.0f;
        const int64_t row = m * rs;
        float* cs = scratch_f32((size_t)rot);
        float* buf = scratch_f32_b((size_t)rot);
        if (multi) {
            float pc[8];
            for (int64_t c = 0; c < n_comp; ++c) pc[c] = rope_pos(pos, c * pcs + m * pms, div);
            angles_multi(cs, invf, comp, half, pc);
        } else {
            angles(cs, invf, half, rope_pos(pos, offlin(pos, m), div));
        }
        if (yarn.factor != 0.0f)
            for (int64_t i = 0; i < rot; ++i) cs[i] *= yarn.magnitude;
        if (inverse)
            for (int64_t i = half; i < rot; ++i) cs[i] = -cs[i];
        /* Q heads, then K heads; the V heads that follow in the fused qkv are left alone. */
        for (int64_t h = 0; h < n_head + n_head_kv; ++h)
            rope_head(qkv, row + (h * head_dim + rot_off) * ds, ds, rot, pair_mode, cs, half, buf);
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ qk_norm_rope */
/* Per-head RMS norm with its own gain, then RoPE. An absent gain is a unit gain without `wadd`,
 * and `rotary_dim` 0 is the norm alone, `positions` then optional (libref).
 *
 * The norm output is rounded to the tensor's dtype before the rotation, as the unfused pair does
 * (and libr4d's r4d_qk_norm_rope_gate matches): it is stored with out_row and re-read by the
 * rotation rather than kept in f32. */
AVX_KERNEL(qk_norm_rope) {
    if (!a || a->n_t < 4 || !rad_arg_in(a, 0)) return RAD_E_INVAL;
    const RadTensor *qkv = &a->t[0], *pos = rad_arg_in(a, 1);
    const RadTensor *qw = rad_arg_in(a, 2), *kw = rad_arg_in(a, 3);

    const int64_t head_dim = p_int(a, "head_dim", 0);
    const int64_t n_head = p_int(a, "n_head", 0);
    const int64_t n_head_kv = p_int(a, "n_head_kv", 0);
    const float theta = p_f32(a, "theta", 10000.0f);
    const float eps = p_f32(a, "eps", 1e-6f);
    const float rscale = p_f32(a, "scale", 1.0f);
    const float wadd = p_f32(a, "wadd", 0.0f);
    const int v_norm = (int)p_int(a, "v_norm", 0);
    /* libref's modes: `gptj_blocks` is `blocks` with each section's pairs adjacent, (start + 2j,
     * start + 2j + 1), Qwen-Image's 3-axis rotary; `imrope` is `rope`'s interleaved M-RoPE over
     * NeoX pairs (Qwen3-VL's text attention); `axial` is `rope`'s axial form, its section ladders
     * over rank-1 positions too. */
    static const char* kModes[] = { "neox", "gptj", "blocks", "gptj_blocks", "imrope", "axial" };
    const int mode = p_enum(a, "mode", kModes, 6, ROPE_NEOX);
    if (mode < 0) return RAD_E_UNSUPPORTED;
    const bool blocks = mode == 2 || mode == 3;
    const bool adjacent = mode == 3;
    const bool im = mode == 4;
    const bool axial = mode == 5;
    const int64_t rot = p_int(a, "rotary_dim", head_dim);
    if (head_dim <= 0 || n_head <= 0 || n_head_kv < 0 || rot < 0 || rot > head_dim || (rot & 1))
        return RAD_E_SHAPE;
    if ((qw && numel(qw) < head_dim) || (kw && numel(kw) < head_dim)) return RAD_E_SHAPE;
    const bool turn = rot > 0;
    if (turn && !pos) return RAD_E_INVAL;

    /* `blocks` mode (libref): section c is sec[c] pairs over its own 2 * sec[c] channels, paired
     * (start + j, start + sec[c] + j), rotated by position component comps[c]. */
    int64_t sec[8] = {}, comp[8] = {};
    int n_sec = 0;
    if (turn && (im || axial || blocks)) {
        if (int rc = parse_i64_list(p_str(a, "sections", nullptr), sec, 8, true, &n_sec)) return rc;
        if ((im || axial) && n_sec < (im ? 3 : 1)) return RAD_E_SHAPE;
    }
    if (turn && blocks) {
        int64_t total = 0;
        for (int c = 0; c < n_sec; ++c) { comp[c] = c; total += sec[c]; }
        if (n_sec <= 0 || 2 * total != rot) return RAD_E_SHAPE;
        if (const char* cs = p_str(a, "comps", nullptr)) {
            int k = 0;
            parse_i64_list(cs, comp, 8, false, &k);
            if (k != n_sec) return RAD_E_SHAPE;
        }
    }
    const bool multi = pos && pos->rank >= 2;
    const int64_t n_comp = multi ? pos->shape[0] : 1;
    const int64_t stride_row = (n_head + 2 * n_head_kv) * head_dim;
    if (turn) {
        if (multi && !blocks && !im && !axial) return RAD_E_SHAPE;
        if (multi && n_comp > 8) return RAD_E_SHAPE;
        if (multi && im && n_comp < 3) return RAD_E_SHAPE;
        if (multi && axial && n_comp < n_sec) return RAD_E_SHAPE;
        for (int c = 0; blocks && c < n_sec; ++c)
            if (comp[c] < 0 || comp[c] >= n_comp || comp[c] >= 8) return RAD_E_SHAPE;
    }
    /* The component axis at the operand's own pitch: a [C, M] view of a wider plane. */
    const int64_t pcs = multi ? pos->stride[0] : 0, pms = multi ? pos->stride[1] : 0;

    const int64_t M = !pos ? rows_of(qkv, stride_row) : multi ? pos->shape[1] : numel(pos);
    if (M <= 0 || numel(qkv) < M * stride_row) return RAD_E_SHAPE;
    const int64_t rs = qkv->rank >= 2 ? qkv->stride[qkv->rank - 2] : stride_row;
    const int64_t ds = laststride(qkv);
    const int64_t half = rot / 2;

    /* One scratch_raw call for the launch-invariant tables (inverse frequencies, each pair's
     * component for blocks, both gains); a second could reallocate under the parallel region. */
    float* tab = (float*)scratch_raw((size_t)(2 * half + 2 * head_dim) * sizeof(float) + 64);
    float* invf = tab;
    float* pcomp = tab + half;
    float* gq = tab + 2 * half;
    float* gk = tab + 2 * half + head_dim;
    /* imrope's component per frequency, as libref's rope_freqs: 1 where i % 3 == 1 and
     * i < 3 * sec[1], 2 where i % 3 == 2 and i < 3 * sec[2], 0 elsewhere. axial's sections are
     * contiguous, each its own ladder theta^(-2j / (2 sec[c])) and filling rot / 2 exactly. */
    const bool by_comp = blocks || (im && multi) || axial;
    if (axial) {
        int64_t i = 0;
        for (int c = 0; c < n_sec; ++c)
            for (int64_t j = 0; j < sec[c]; ++j, ++i) {
                if (i >= half) return RAD_E_SHAPE;
                invf[i] = 1.0f / sc_pow(theta, (float)(2 * j) / (float)(2 * sec[c]));
                pcomp[i] = (float)c;
            }
        if (i != half) return RAD_E_SHAPE;
    } else if (!blocks) {
        for (int64_t i = 0; i < half; ++i) {
            invf[i] = 1.0f / sc_pow(theta, (float)(2 * i) / (float)rot);
            pcomp[i] = !im ? 0.0f
                     : (i % 3 == 1 && i < 3 * sec[1]) ? 1.0f
                     : (i % 3 == 2 && i < 3 * sec[2]) ? 2.0f : 0.0f;
        }
    } else {
        int64_t i = 0;
        for (int c = 0; c < n_sec; ++c)
            for (int64_t j = 0; j < sec[c]; ++j, ++i) {
                invf[i] = 1.0f / sc_pow(theta, (float)j / (float)sec[c]);
                pcomp[i] = (float)comp[c];
            }
    }
    for (int64_t d = 0; d < head_dim; ++d) {
        gq[d] = qw ? ldt(qw, d * laststride(qw)) + wadd : 1.0f;
        gk[d] = kw ? ldt(kw, d * laststride(kw)) + wadd : 1.0f;
    }

    AVX_PARALLEL_FOR_IF(M * (n_head + n_head_kv) * head_dim >= AVX_PAR_MIN)
    for (int64_t m = 0; m < M; ++m) {
        const float div = rscale != 0.0f ? rscale : 1.0f;
        float pc[8] = {};
        if (turn && multi)
            for (int64_t c = 0; c < n_comp && c < 8; ++c)
                pc[c] = rope_pos(pos, c * pcs + m * pms, div);
        else if (turn)
            for (float& v : pc) v = rope_pos(pos, offlin(pos, m), div);
        const int64_t row = m * rs;
        /* cos and sin, then for adjacent pairs the same per rotated channel: cc[2i] = cc[2i+1]
         * = cos_i, ss[2i] = -sin_i, ss[2i+1] = sin_i, so channel d becomes
         * x[d] * cc[d] + x[d ^ 1] * ss[d] (x0 c - x1 s, x0 s + x1 c) in whole vectors. */
        float* cs = scratch_f32((size_t)(3 * rot));
        float* cc = cs + rot;
        float* ss = cs + 2 * rot;
        float* buf = scratch_f32_b((size_t)head_dim);
        float* rbuf = scratch_f32_c((size_t)head_dim);
        if (!by_comp) angles(cs, invf, half, pc[0]);
        else
            for (int64_t i = 0; i < half; ++i) {
                const float ang = pc[(int)pcomp[i]] * invf[i];
                cs[i] = sc_cos(ang);
                cs[half + i] = sc_sin(ang);
            }
        const bool pairs_vec = adjacent && ds == 1;
        if (pairs_vec)
            for (int64_t i = 0; i < half; ++i) {
                cc[2 * i] = cc[2 * i + 1] = cs[i];
                ss[2 * i] = -cs[half + i];
                ss[2 * i + 1] = cs[half + i];
            }
        for (int64_t h = 0; h < n_head + n_head_kv; ++h) {
            const float* g = h < n_head ? gq : gk;
            const int64_t base = row + h * head_dim * ds;
            const float* xv = head_f32(qkv, base, ds, head_dim, 1.0f, buf);
            const float sc = 1.0f / std::sqrt(row_sumsq(xv, head_dim) / (float)head_dim + eps);
            const vf vs = vf_set1(sc);
            int64_t d = 0;
            for (; d + VF_N <= head_dim; d += VF_N)
                vf_storeu(rbuf + d, vf_mul(vf_mul(vf_loadu(xv + d), vs), vf_loadu(g + d)));
            for (; d < head_dim; ++d) rbuf[d] = xv[d] * sc * g[d];
            /* Store through the operand's dtype; the rotation re-reads it (see above). */
            if (ds == 1) out_row(qkv, base, head_dim, rbuf);
            else for (int64_t i = 0; i < head_dim; ++i) stt(qkv, base + i * ds, rbuf[i]);
            if (!turn) continue;
            if (!blocks) {
                rope_head(qkv, base, ds, rot, im || axial ? (int)ROPE_NEOX : mode, cs, half, rbuf);
                continue;
            }
            if (pairs_vec) {
                /* The stored (rounded) row, rotated a vector at a time; channels past `rot`
                 * are rewritten unchanged. */
                row_to_f32(qkv->dtype, byte_at(qkv->data, qkv->dtype, base), buf, head_dim);
                int64_t d = 0;
#if AVX_LEVEL >= 1
                for (; d + VF_N <= rot; d += VF_N) {
                    const vf x = vf_loadu(buf + d);
#if AVX_LEVEL == 3
                    const vf xs = _mm512_permute_ps(x, 0xB1);
#else
                    const vf xs = _mm256_permute_ps(x, 0xB1);
#endif
                    vf_storeu(rbuf + d, vf_add(vf_mul(x, vf_loadu(cc + d)),
                                               vf_mul(xs, vf_loadu(ss + d))));
                }
#endif
                for (; d < rot; ++d) rbuf[d] = buf[d] * cc[d] + buf[d ^ 1] * ss[d];
                for (; d < head_dim; ++d) rbuf[d] = buf[d];
                out_row(qkv, base, head_dim, rbuf);
                continue;
            }
            int64_t i = 0, start = 0;
            for (int c = 0; c < n_sec; ++c) {
                for (int64_t j = 0; j < sec[c]; ++j, ++i) {
                    const int64_t i0 = adjacent ? start + 2 * j : start + j;
                    const int64_t i1 = adjacent ? start + 2 * j + 1 : start + sec[c] + j;
                    const float x0 = ldt(qkv, base + i0 * ds), x1 = ldt(qkv, base + i1 * ds);
                    stt(qkv, base + i0 * ds, x0 * cs[i] - x1 * cs[half + i]);
                    stt(qkv, base + i1 * ds, x0 * cs[half + i] + x1 * cs[i]);
                }
                start += 2 * sec[c];
            }
        }
        /* v_norm: V heads RMS-normed with unit gain, not rotated (libref). */
        for (int64_t h = 0; v_norm && h < n_head_kv; ++h) {
            const int64_t base = row + (n_head + n_head_kv + h) * head_dim * ds;
            const float* xv = head_f32(qkv, base, ds, head_dim, 1.0f, buf);
            const float sc = 1.0f / std::sqrt(row_sumsq(xv, head_dim) / (float)head_dim + eps);
            for (int64_t d = 0; d < head_dim; ++d) rbuf[d] = xv[d] * sc;
            if (ds == 1) out_row(qkv, base, head_dim, rbuf);
            else for (int64_t d = 0; d < head_dim; ++d) stt(qkv, base + d * ds, rbuf[d]);
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ rope_table */
/* The cos/sin plane a fused prologue reads instead of theta: row `pos` of a [max_ctx, rot] table,
 * cos in the first rot/2 values and sin in the second.
 *
 * The angles must equal `rope`'s exactly, so both use `inv_freqs` and `angles`. Only rows named by
 * `positions` are written; a negative position (padding) writes nothing. */
AVX_KERNEL(rope_table) {
    if (!rad_args_have(a, 2)) return RAD_E_INVAL;
    const RadTensor *pos = &a->t[0], *cs = &a->t[1];
    const int64_t rot      = p_int(a, "rot", 0);
    const int64_t head_dim = p_int(a, "head_dim", 0);
    const float theta = p_f32(a, "theta", 10000.0f);
    const float rscale = p_f32(a, "scale", 1.0f);
    if (rot < 2 || (rot & 1)) return RAD_E_SHAPE;
    int64_t den;
    const int lrc = rope_ladder(a, rot, head_dim, &den);
    if (lrc != RAD_OK) return lrc;
    const int64_t M = numel(pos);
    if (M <= 0 || numel(cs) % rot) return RAD_E_SHAPE;
    const int64_t rows = numel(cs) / rot;
    const int64_t half = rot / 2;
    float* invf = inv_freqs(half, den, theta);
    const RadYarn yarn = rad_yarn_args(a);
    if (!rad_yarn_valid(yarn) || (yarn.factor != 0.0f && rscale != 1.0f)) return RAD_E_INVAL;
    if (yarn.factor != 0.0f)
        for (int64_t i = 0; i < half; ++i) invf[i] = yarn.frequency(invf[i], (int)i);

    AVX_PARALLEL_FOR_IF(M * rot >= AVX_PAR_MIN)
    for (int64_t m = 0; m < M; ++m) {
        const int64_t pp = ldi(pos, offlin(pos, m));
        if (pp < 0 || pp >= rows) continue;
        const float p = (float)pp / (rscale != 0.0f ? rscale : 1.0f);
        float* buf = scratch_f32((size_t)rot);
        angles(buf, invf, half, p);
        if (yarn.factor != 0.0f)
            for (int64_t i = 0; i < rot; ++i) buf[i] *= yarn.magnitude;
        /* Dense: one row store. Strided: offlin per element, as libref always does. */
        if (rad_tensor_is_contiguous(cs)) {
            out_row(cs, pp * rot, rot, buf);
        } else {
            for (int64_t i = 0; i < rot; ++i) stt(cs, offlin(cs, pp * rot + i), buf[i]);
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ rope_rows */
/* rope from a rope_table plane over columns [off, off + rot) of each head_dim-wide head of x, in
 * place (libref's rope_rows): gptj pairs adjacent columns, neox i with i + rot/2; (a, b)(c + is)
 * in f32, rounded once; `inverse` conjugates. A negative or out-of-table position leaves its row.
 * The row is widened once, every head rotated, then narrowed back. */
AVX_KERNEL(rope_rows) {
    if (!rad_args_have(a, 3)) return RAD_E_INVAL;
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
    if (x.rank != 2 || x.shape[0] < 1 ||
        x.shape[1] != nh * hd || cs.rank != 2 || cs.shape[1] != rot || numel(&pos) != x.shape[0])
        return RAD_E_SHAPE;
    const int64_t M = x.shape[0], rows = cs.shape[0], half = rot / 2, n = nh * hd;
    const float sign = inv ? -1.0f : 1.0f;
    AVX_PARALLEL_FOR_IF(M * n >= AVX_PAR_MIN)
    for (int64_t m = 0; m < M; ++m) {
        const int64_t p = ldi(&pos, offlin(&pos, m));
        if (p < 0 || p >= rows) continue;
        float* buf = scratch_f32((size_t)(n + rot));
        float* xv = buf;
        float* cv = buf + n;
        const int64_t xb = rowoff(&x, m, n);
        const float* in = in_row(&x, xb, n, xv);
        if (in != xv) std::memcpy(xv, in, (size_t)n * sizeof(float));
        const float* c = in_row(&cs, rowoff(&cs, p, rot), rot, cv);
        for (int64_t h = 0; h < nh; ++h) {
            float* hx = xv + h * hd + off;
            for (int64_t i = 0; i < half; ++i) {
                const int64_t ia = gptj ? 2 * i : i, ib = gptj ? ia + 1 : ia + half;
                const float co = c[i], si = sign * c[half + i];
                const float va = hx[ia], vb = hx[ib];
                hx[ia] = va * co - vb * si;
                hx[ib] = va * si + vb * co;
            }
        }
        out_row(&x, xb, n, xv);
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ attn_dense_rope */
/* libref's definition: rope_rows (off 0, forward) over copies of q and k, then attn_dense
 * bidirectional at gqa 1. */
AVX_KERNEL(attn_dense_rope) {
    if (!rad_args_have(a, 7)) return RAD_E_INVAL;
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
        const int rc = AVX_FN(avx_rope_rows)(&ra, stream);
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
    return attn_dense_body(&aa, false);
}

/* ------------------------------------------------------------------ qsa_block_key */
/* QSA's compressed key (docs/OPS.md): a block's `ratio` rows of k averaged in f32 and rounded to
 * k's dtype, RMS-normed with gain (wadd + w), then NeoX-rotated over `rotary_dim` at the block's
 * position, YaRN included. libref's arithmetic and order; the block's angles come from one
 * `angles` table and the inverse frequencies are built once per launch. */
AVX_KERNEL(qsa_block_key) {
    const RadTensor* k = rad_arg_in(a, 0);
    const RadTensor* w = rad_arg_in(a, 1);
    const RadTensor* page = rad_arg_in(a, 2);
    const RadTensor* pos = rad_arg_in(a, 3);
    const RadTensor* out = rad_arg_in(a, 4);
    if (!k || !w || !out) return RAD_E_INVAL;
    const int64_t n = p_int(a, "n", 0), ratio = p_int(a, "ratio", 0);
    const int64_t rot = p_int(a, "rotary_dim", 0), pos0 = p_int(a, "pos0", -1);
    if (n <= 0 || ratio <= 0 || (pos0 < 0 && !pos)) return RAD_E_INVAL;
    if (rot < 0 || rot > n || (rot & 1) || rot / 2 > AVX_HD_MAX / 2) return RAD_E_SHAPE;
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
    int64_t sec[3] = {};
    int n_sec = 0;
    for (const char* v = p_str(a, "sections", nullptr); v && *v;) {
        char* e = nullptr;
        const long long x = std::strtoll(v, &e, 10);
        if (e == v) break;
        if (x <= 0 || n_sec >= 3) return RAD_E_SHAPE;
        sec[n_sec++] = x;
        v = e;
    }
    /* Multi-component positions need a mode, its sections and three columns of `pos`. */
    const bool mc = mi != 0 && n_sec > 0 && pos2 && pos->shape[1] >= 3;
    const RadYarn yarn = rad_yarn_args(a);
    if (!rad_yarn_valid(yarn) || (yarn.factor != 0.0f && (rot <= 0 || rscale != 1.0f)))
        return RAD_E_INVAL;
    const int64_t half = rot / 2;
    float* invf = inv_freqs(half, rot, theta);
    int comp[AVX_HD_MAX / 2];          /* filled and read only when `mc` */
    if (mc) {
        int64_t total = 0;
        for (int c = 0; c < n_sec; ++c) total += sec[c];
        if (mi == 1 && total != half) return RAD_E_SHAPE;
        for (int64_t i = 0; i < half; ++i) {
            int c = 0;
            if (mi == 1) {
                int64_t start = 0;
                while (c + 1 < n_sec && i >= start + sec[c]) { start += sec[c]; ++c; }
            } else if (n_sec >= 3) {
                if (i % 3 == 1 && i < 3 * sec[1]) c = 1;
                else if (i % 3 == 2 && i < 3 * sec[2]) c = 2;
            }
            comp[i] = c;
        }
    }
    for (int64_t i = 0; i < half; ++i) invf[i] = yarn.frequency(invf[i], (int)i);
    bool dup_page = false;
    if (page) {
        std::vector<int64_t> seen;
        seen.reserve((size_t)M);
        for (int64_t b = 0; b < M; ++b) {
            const int64_t orow = ldi(page, offlin(page, b));
            if (orow >= out->shape[0]) return RAD_E_SHAPE;
            if (orow >= 0) seen.push_back(orow);
        }
        std::sort(seen.begin(), seen.end());
        dup_page = std::adjacent_find(seen.begin(), seen.end()) != seen.end();
    }
    float* gain = (float*)scratch_f32_c((size_t)n);
    for (int64_t t = 0; t < n; ++t) gain[t] = wadd + ldt(w, offlin(w, t));

    auto run_row = [&](int64_t b) {
        const int64_t orow = page ? ldi(page, offlin(page, b)) : b;
        if (orow < 0) return;
        float* y = scratch_f32((size_t)n);
        float* cs = scratch_f32_b((size_t)(rot > 0 ? rot : 1));
        double ss = 0.0;
        for (int64_t t = 0; t < n; ++t) {
            float acc = 0.0f;
            for (int64_t j = 0; j < ratio; ++j) acc += ldt(k, offlin(k, (b * ratio + j) * n + t));
            uint64_t tmp = 0;
            st_elem(&tmp, k->dtype, 0, acc / (float)ratio);
            y[t] = ld_elem(&tmp, k->dtype, 0);
            ss += (double)y[t] * y[t];
        }
        const float s = 1.0f / std::sqrt((float)(ss / (double)n) + eps);
        for (int64_t t = 0; t < n; ++t) y[t] = y[t] * s * gain[t];
        const float div = rscale != 0.0f ? rscale : 1.0f;
        float pc[3] = {};
        for (int c = 0; c < (mc ? 3 : 1); ++c)
            pc[c] = (float)(!pos ? pos0 + b * ratio
                                 : ldi(pos, offlin(pos, pos2 ? b * pos->shape[1] + c : b))) / div;
        if (mc) angles_multi(cs, invf, comp, half, pc);
        else    angles(cs, invf, half, pc[0]);
        for (int64_t i = 0; i < half; ++i) {
            const float c = cs[i] * yarn.magnitude, sn = cs[half + i] * yarn.magnitude;
            const float x0 = y[i], x1 = y[half + i];
            y[i] = x0 * c - x1 * sn;
            y[half + i] = x0 * sn + x1 * c;
        }
        for (int64_t t = 0; t < n; ++t) stt(out, offlin(out, orow * n + t), y[t]);
    };
    if (dup_page) {
        for (int64_t b = 0; b < M; ++b) run_row(b);
    } else {
        AVX_PARALLEL_FOR_IF(M * ratio * n >= AVX_PAR_MIN)
        for (int64_t b = 0; b < M; ++b) run_row(b);
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ attn_cross */
/* attn_dense with each entry's keys a run of their own (`cu_k`), libref's attn_cross: causal
 * counts from each run's start, and a query that sees no key is zero. The same tiled online
 * softmax as attn_dense's portable path. */
AVX_KERNEL(attn_cross) {
    if (!rad_args_have(a, 6)) return RAD_E_INVAL;
    const RadTensor *q = &a->t[0], *k = &a->t[1], *v = &a->t[2], *cu = &a->t[3], *cuk = &a->t[4];
    const RadTensor *o = &a->t[5];
    const int64_t head_dim = p_int(a, "head_dim", q->rank >= 3 ? q->shape[q->rank - 1] : 0);
    const int64_t gqa = p_int(a, "gqa", 1);
    const int causal = (int)p_int(a, "causal", 0);
    if (head_dim <= 0 || gqa <= 0) return RAD_E_SHAPE;
    if (head_dim > AVX_HD_MAX) return RAD_E_UNSUPPORTED;
    const int64_t q_heads = q->rank >= 3 ? q->shape[q->rank - 2]
                          : (q->rank == 2 ? q->shape[1] / head_dim : 1);
    const int64_t kv_heads = q_heads / gqa;
    if (kv_heads <= 0 || q_heads % gqa != 0) return RAD_E_SHAPE;
    const int64_t n_seq = numel(cu) - 1;
    if (n_seq <= 0 || numel(cuk) < n_seq + 1) return RAD_E_SHAPE;
    const int64_t total_q = numel(q) / (q_heads * head_dim);
    const int64_t total_k = numel(k) / (kv_heads * head_dim);
    if (total_q <= 0 || ldi(cu, offlin(cu, n_seq)) <= ldi(cu, offlin(cu, 0)))
        return RAD_E_SHAPE;   /* zero rows */
    if (numel(o) < total_q * q_heads * head_dim) return RAD_E_SHAPE;
    for (int64_t s = 0; s < n_seq; ++s)
        if (ldi(cu, offlin(cu, s + 1)) < ldi(cu, offlin(cu, s)) ||
            ldi(cuk, offlin(cuk, s + 1)) < ldi(cuk, offlin(cuk, s)) ||
            ldi(cu, offlin(cu, s + 1)) > total_q || ldi(cuk, offlin(cuk, s + 1)) > total_k)
            return RAD_E_SHAPE;

    const HeadStrides qs = head_strides(q, q_heads, head_dim);
    const HeadStrides ks = head_strides(k, kv_heads, head_dim);
    const HeadStrides vs = head_strides(v, kv_heads, head_dim);
    const HeadStrides os = head_strides(o, q_heads, head_dim);
    const float scale = p_f32(a, "scale", 1.0f / std::sqrt((float)head_dim));

    AVX_PARALLEL_FOR_IF(n_seq * q_heads >= 2)
    for (int64_t sh = 0; sh < n_seq * q_heads; ++sh) {
        const int64_t s = sh / q_heads, h = sh % q_heads, kh = h / gqa;
        const int64_t b0 = ldi(cu, offlin(cu, s)), b1 = ldi(cu, offlin(cu, s + 1));
        const int64_t k0 = ldi(cuk, offlin(cuk, s)), k1 = ldi(cuk, offlin(cuk, s + 1));
        float* frame = (float*)scratch_f32((size_t)(4 * head_dim + AVX_KV_TILE) + 16);
        float* qbuf = frame;
        float* kbuf = frame + head_dim;
        float* vbuf = frame + 2 * head_dim;
        float* acc  = frame + 3 * head_dim;
        float* sbuf = frame + 4 * head_dim;
        int64_t vbase[AVX_KV_TILE];
        for (int64_t i = b0; i < b1; ++i) {
            const int64_t qb = i * qs.rs + h * qs.hs, ob = i * os.rs + h * os.hs;
            const int64_t jend = causal ? std::min<int64_t>(k1, k0 + (i - b0) + 1) : k1;
            const float* qv = head_f32(q, qb, qs.ds, head_dim, 1.0f, qbuf);
            for (int64_t d = 0; d < head_dim; ++d) acc[d] = 0.0f;
            float m = -INFINITY, l = 0.0f;
            int ntile = 0;
            auto flush = [&]() {
                if (ntile == 0) return;
                tile_rescale(sbuf, ntile, acc, head_dim, &m, &l);
                if (m == -INFINITY) { ntile = 0; return; }
                for (int t = 0; t < ntile; ++t) {
                    const float w = sc_exp(sbuf[t] - m);
                    l += w;
                    axpy(acc, head_f32(v, vbase[t], vs.ds, head_dim, 1.0f, vbuf), w, head_dim);
                }
                ntile = 0;
            };
            for (int64_t j = k0; j < jend; ++j) {
                const float* kvr = head_f32(k, j * ks.rs + kh * ks.hs, ks.ds, head_dim, 1.0f, kbuf);
                sbuf[ntile] = dotf(qv, kvr, head_dim) * scale;
                vbase[ntile] = j * vs.rs + kh * vs.hs;
                if (++ntile == AVX_KV_TILE) flush();
            }
            flush();
            attn_store_row(o, ob, os.ds, acc, head_dim, m, l);
        }
    }
    return RAD_OK;
}

/* attn_na3d: libref's neighborhood attention (libref/ref_attn.cpp), the window's keys through
 * attn_cross's online softmax. */
AVX_KERNEL(attn_na3d) {
    if (!rad_args_have(a, 5)) return RAD_E_INVAL;
    const RadTensor *q = &a->t[0], *k = &a->t[1], *v = &a->t[2], *G = &a->t[3], *o = &a->t[4];
    const int64_t head_dim = p_int(a, "head_dim", 0);
    const int64_t kt = p_int(a, "kt", 0), kh = p_int(a, "kh", 0), kw = p_int(a, "kw", 0);
    if (head_dim <= 0 || kt <= 0 || kh <= 0 || kw <= 0 || numel(G) < 3 || q->rank != 2)
        return RAD_E_SHAPE;
    if (head_dim > AVX_HD_MAX) return RAD_E_UNSUPPORTED;
    const int64_t heads = q->shape[1] / head_dim;
    const int64_t T = ldi(G, offlin(G, 0)), H = ldi(G, offlin(G, 1)), W = ldi(G, offlin(G, 2));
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
    AVX_PARALLEL_FOR_IF(N * heads >= 2)
    for (int64_t rh = 0; rh < N * heads; ++rh) {
        const int64_t r = rh / heads, h = rh % heads;
        const int64_t t = r / (H * W), i = (r / W) % H, j = r % W;
        const int64_t t0 = start(t, nt, T), i0 = start(i, nh, H), j0 = start(j, nw, W);
        float* frame = (float*)scratch_f32((size_t)(4 * head_dim + AVX_KV_TILE) + 16);
        float* qbuf = frame;
        float* kbuf = frame + head_dim;
        float* vbuf = frame + 2 * head_dim;
        float* acc  = frame + 3 * head_dim;
        float* sbuf = frame + 4 * head_dim;
        int64_t vbase[AVX_KV_TILE];
        const int64_t ob = r * os.rs + h * head_dim * os.ds;
        const float* qv = head_f32(q, r * qs.rs + h * head_dim * qs.ds, qs.ds, head_dim, 1.0f, qbuf);
        for (int64_t d = 0; d < head_dim; ++d) acc[d] = 0.0f;
        float m = -INFINITY, l = 0.0f;
        int ntile = 0;
        auto flush = [&]() {
            if (ntile == 0) return;
            tile_rescale(sbuf, ntile, acc, head_dim, &m, &l);
            if (m == -INFINITY) { ntile = 0; return; }
            for (int u = 0; u < ntile; ++u) {
                const float w = sc_exp(sbuf[u] - m);
                l += w;
                axpy(acc, head_f32(v, vbase[u], vs.ds, head_dim, 1.0f, vbuf), w, head_dim);
            }
            ntile = 0;
        };
        for (int64_t a1 = t0; a1 < t0 + nt; ++a1)
            for (int64_t b1 = i0; b1 < i0 + nh; ++b1)
                for (int64_t c1 = j0; c1 < j0 + nw; ++c1) {
                    const int64_t key = (a1 * H + b1) * W + c1;
                    const float* kr = head_f32(k, key * ks.rs + h * head_dim * ks.ds, ks.ds,
                                               head_dim, 1.0f, kbuf);
                    sbuf[ntile] = dotf(qv, kr, head_dim) * scale;
                    vbase[ntile] = key * vs.rs + h * head_dim * vs.ds;
                    if (++ntile == AVX_KV_TILE) flush();
                }
        flush();
        attn_store_row(o, ob, os.ds, acc, head_dim, m, l);
    }
    return RAD_OK;
}
