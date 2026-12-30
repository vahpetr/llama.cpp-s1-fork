/* ref_ernie_dsa.cpp -- ERNIE-5.5 D-layer token-level Lightning Indexer & sparse Absorbed MLA:
 *   - dsa_index_store: scatter token-level FP8 keys + F32 scales into paged U8 KV cache
 *   - dsa_token_score: multi-head FP8 ReLU dot-product scoring over causal remote token range
 *   - dsa_token_select: deterministic top-topk remote token selection union sliding window -> slots
 *   - mla_attn_sparse: causal sparse latent attention over physical token slots + optional q_rope/sink
 */
#include "ref_common.h"
#include "ref_ops.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

using namespace ref;

namespace {

static bool is_fdt(uint32_t dt) {
    return dt == (uint32_t)RAD_F32 || dt == (uint32_t)RAD_BF16 || dt == (uint32_t)RAD_F16;
}

static bool parse_head_mat_f(const RadTensor* t, int64_t M, int64_t heads, int64_t dim,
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

static inline float dsa_ceil_pow2_bits(float x) {
    if (!(x > 0.0f) || !std::isfinite(x)) return x;
    uint32_t u;
    std::memcpy(&u, &x, 4);
    u = (u + 0x7FFFFFu) & 0x7F800000u;
    float r;
    std::memcpy(&r, &u, 4);
    return r;
}

static inline uint32_t dsa_key_f32(float v, int32_t slot) {
    if (slot < 0 || !std::isfinite(v)) return 0u;
    uint32_t bits = 0u;
    if (v != 0.0f) std::memcpy(&bits, &v, 4);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

} /* namespace */

int ref_dsa_index_store(const RadArgs* a, RadStream) {
    const RadTensor *k = t_in(a, 0), *ks = t_in(a, 1), *sm = t_in(a, 2), *cache = t_in(a, 3);
    const RadTensor *nw = t_in(a, 4), *nb = t_in(a, 5), *gin = t_in(a, 6), *gout = t_in(a, 7);
    if (!k || !sm || !cache) return RAD_E_INVAL;
    if (sm->dtype != (uint32_t)RAD_I32 || cache->dtype != (uint32_t)RAD_U8)
        return RAD_E_DTYPE;

    const bool fused = k->dtype == (uint32_t)RAD_BF16;
    if (!fused && k->dtype != (uint32_t)RAD_F8E4M3) return RAD_E_DTYPE;
    if (!fused) {
        if (!ks || nw || nb || gin || gout) return RAD_E_INVAL;
        if (ks->dtype != (uint32_t)RAD_F32) return RAD_E_DTYPE;
    } else {
        if (ks || !nw || ((gin != nullptr) != (gout != nullptr))) return RAD_E_INVAL;
        if (nw->dtype != (uint32_t)RAD_F32 || (nb && nb->dtype != (uint32_t)RAD_F32))
            return RAD_E_DTYPE;
        if (gin && (gin->dtype != (uint32_t)RAD_BF16 || gout->dtype != (uint32_t)RAD_F32))
            return RAD_E_DTYPE;
    }

    const int64_t M_t = sm->rank >= 1 ? sm->shape[0] : 0;
    const int64_t M_b = p_int(a, "M", M_t);
    const int64_t M   = std::min(M_t, M_b);
    const int64_t n   = p_int(a, "n", 0);
    const int64_t bs  = p_int(a, "block_size", 0);
    if (M_t < 1 || M_b < 1 || M < 1 || n < 4 || (n % 4) != 0 || bs < 1) return RAD_E_SHAPE;

    if (sm->rank != 1 || sm->shape[0] < M || sm->stride[0] < 1) return RAD_E_SHAPE;

    if (cache->rank != 4 || cache->shape[0] < 1 || cache->shape[1] != 1 || cache->shape[2] != bs ||
        cache->shape[3] < n + 4 || (cache->shape[3] % 4) != 0 || cache->stride[3] != 1 ||
        cache->stride[2] < cache->shape[3] || (cache->stride[2] % 4) != 0 ||
        cache->stride[0] < bs * cache->stride[2] || (cache->stride[0] % 4) != 0 ||
        ((uintptr_t)cache->data & 3) != 0)
        return RAD_E_SHAPE;

    const int64_t pages = cache->shape[0];
    const int64_t sm_ds = sm->stride[0];
    const int64_t cp    = cache->stride[0];
    const int64_t ct    = cache->stride[2];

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

        const int64_t k_rs  = k->stride[0];
        const int64_t ks_rs = ks->stride[0];
        for (int64_t m = 0; m < M; ++m) {
            const int64_t slot = ld_int(RAD_I32, sm->data, m * sm_ds);
            if (slot < 0 || slot >= pages * bs) continue;
            const int64_t page = slot / bs, off = slot % bs;
            uint8_t* dst = (uint8_t*)cache->data + page * cp + off * ct;
            const uint8_t* src = (const uint8_t*)k->data + m * k_rs;
            std::memcpy(dst, src, (size_t)n);
            const float sc = ((const float*)ks->data)[m * ks_rs];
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

    const int64_t k_rs = k->stride[0];
    const float* nwp = (const float*)nw->data;
    const float* nbp = nb ? (const float*)nb->data : nullptr;
    std::vector<float> row((size_t)n);

    for (int64_t m = 0; m < M; ++m) {
        if (gin) {
            const uint16_t* gp = (const uint16_t*)gin->data + m * gin->stride[0];
            float* op = (float*)gout->data + m * gout->stride[0];
            for (int64_t j = 0; j < gate_cols; ++j) op[j] = bf16_to_f32(gp[j]);
        }

        const int64_t slot = ld_int(RAD_I32, sm->data, m * sm_ds);
        if (slot < 0 || slot >= pages * bs) continue;

        const uint16_t* xp = (const uint16_t*)k->data + m * k_rs;
        float sum = 0.0f;
        for (int64_t i = 0; i < n; ++i) sum += bf16_to_f32(xp[i]);
        const float mean = sum / (float)n;
        float ss = 0.0f;
        for (int64_t i = 0; i < n; ++i) {
            const float d = bf16_to_f32(xp[i]) - mean;
            ss += d * d;
        }
        const float inv_std = 1.0f / std::sqrt(ss / (float)n + eps);

        float amax = 0.0f;
        for (int64_t i = 0; i < n; ++i) {
            float v = (bf16_to_f32(xp[i]) - mean) * inv_std * nwp[i];
            if (nbp) v += nbp[i];
            const float y = bf16_to_f32(f32_to_bf16(v));
            row[(size_t)i] = y;
            amax = std::max(amax, std::fabs(y));
        }

        const float sc = dsa_ceil_pow2_bits(amax / 448.0f);
        const float inv = (sc > 0.0f && std::isfinite(sc)) ? 1.0f / sc : 0.0f;
        const int64_t page = slot / bs, off = slot % bs;
        uint8_t* dst = (uint8_t*)cache->data + page * cp + off * ct;
        for (int64_t i = 0; i < n; ++i) {
            const float qv = row[(size_t)i] * inv;
            dst[i] = f32_to_fp8e4m3(std::isnan(qv) ? qv : std::clamp(qv, -448.0f, 448.0f));
        }
        std::memcpy(dst + n, &sc, 4);
    }
    return RAD_OK;
}

int ref_dsa_token_score(const RadArgs* a, RadStream) {
    if (!have(a, 8)) return RAD_E_INVAL;
    RadTensor q = a->t[0], qs = a->t[1];
    const RadTensor &gate = a->t[2], &cache = a->t[3], &bt = a->t[4], &pos = a->t[5],
                    &cu = a->t[6], &out = a->t[7];
    const RadTensor* cu_part = t_in(a, 8);

    const int64_t n      = p_int(a, "n", 0);
    const int64_t h      = p_int(a, "heads", 0);
    const int64_t win    = p_int(a, "window", -1);
    const int64_t bs     = p_int(a, "block_size", 0);
    const int64_t seqs_p = p_int(a, "seqs", 0);
    const int64_t part   = p_int(a, "row_part", -1);
    const int64_t M_t    = out.rank == 2 ? out.shape[0]
                                         : (out.rank == 1 && gate.rank >= 1 ? gate.shape[0] : 0);
    const int64_t M_b    = p_int(a, "M", M_t);
    const int64_t M_p    = std::min(M_t, M_b);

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

    if (M_t < 1 || M_b < 1 || M_p < 1 || n < 4 || (n % 4) != 0 || h < 1 || h > 64 || win < 0 ||
        bs < 1 || seqs_p < 1)
        return RAD_E_SHAPE;
    if (q.dtype != (uint32_t)RAD_F8E4M3 || qs.dtype != (uint32_t)RAD_F32 ||
        gate.dtype != (uint32_t)RAD_F32 || cache.dtype != (uint32_t)RAD_U8 ||
        bt.dtype != (uint32_t)RAD_I32 || pos.dtype != (uint32_t)RAD_I32 ||
        cu.dtype != (uint32_t)RAD_I32 || out.dtype != (uint32_t)RAD_F32)
        return RAD_E_DTYPE;
    if (cu_part && part < 0) return RAD_E_INVAL;
    if (cu_part && cu_part->dtype != (uint32_t)RAD_I32) return RAD_E_DTYPE;

    const int64_t rows = M_p;
    const int64_t row0 = part > 0 ? part * rows : 0;
    if (bt.rank != 2 || bt.shape[0] < 1 || bt.shape[1] < 1 || bt.stride[1] < 1 ||
        bt.stride[0] < bt.shape[1] * bt.stride[1])
        return RAD_E_SHAPE;
    int64_t out_cols = 0, out_stride = 0;
    if (out.rank == 2) {
        if (out.shape[0] < rows || out.shape[1] < 1 || out.stride[1] != 1 ||
            out.stride[0] < out.shape[1] || out.shape[1] > bt.shape[1] * bs)
            return RAD_E_SHAPE;
        out_cols   = out.shape[1];
        out_stride = out.stride[0];
    } else if (out.rank == 1) {
        const int64_t live_cols = bt.shape[1] * bs;
        if (live_cols < 1 || out.stride[0] != 1 || out.shape[0] < rows * live_cols)
            return RAD_E_SHAPE;
        out_cols   = live_cols;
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
    if (cache.rank != 4 || cache.shape[0] < 1 || cache.shape[1] != 1 || cache.shape[2] != bs ||
        cache.shape[3] < n + 4 || (cache.shape[3] % 4) != 0 || cache.stride[3] != 1 ||
        cache.stride[2] < cache.shape[3] || (cache.stride[2] % 4) != 0 ||
        cache.stride[0] < bs * cache.stride[2] || (cache.stride[0] % 4) != 0 ||
        ((uintptr_t)cache.data & 3) != 0)
        return RAD_E_SHAPE;
    if (cu.rank != 1 || cu.shape[0] != bt.shape[0] + 1 || cu.stride[0] < 1) return RAD_E_SHAPE;
    if (cu_part && (cu_part->rank != 1 || cu_part->shape[0] != cu.shape[0] || cu_part->stride[0] < 1))
        return RAD_E_SHAPE;

    if (cu_part) {
        for (int64_t s = 0; s < cu.shape[0]; ++s)
            st_int(RAD_I32, cu_part->data, s * cu_part->stride[0],
                   ld_int(cu.dtype, cu.data, s * cu.stride[0]) - row0);
    }

    const int64_t seqs  = bt.shape[0];
    const int64_t pages = cache.shape[0];
    const int64_t cols  = out_cols;
    const float   norm  = 1.0f / std::sqrt((float)(h * n));

    REF_PAR_FOR(rows * cols * h * n)
    for (int64_t o = 0; o < rows; ++o) {
        const int64_t r = row0 + o;
        int64_t seq = -1;
        for (int64_t s = 0; s < seqs; ++s) {
            if (r >= cu_at(&cu, s) && r < cu_at(&cu, s + 1)) {
                seq = s;
                break;
            }
        }
        const int64_t p = seq >= 0 ? ld_int(RAD_I32, pos.data, r * pos.stride[0]) : -1;
        const int64_t remote_end = (seq >= 0 && p >= 0) ? std::max<int64_t>(0, p - win + 1) : 0;

        for (int64_t t = 0; t < cols; ++t) {
            if (seq < 0 || t >= remote_end) {
                stt(&out, o * out_stride + t, -INFINITY);
                continue;
            }
            const int64_t pg =
                ld_int(RAD_I32, bt.data, seq * bt.stride[0] + (t / bs) * bt.stride[1]);
            if (pg < 0 || pg >= pages) {
                stt(&out, o * out_stride + t, -INFINITY);
                continue;
            }
            const uint8_t* kp =
                (const uint8_t*)cache.data + pg * cache.stride[0] + (t % bs) * cache.stride[2];
            float k_sc = 0.0f;
            std::memcpy(&k_sc, kp + n, 4);

            float sum = 0.0f;
            for (int64_t head = 0; head < h; ++head) {
                const uint8_t* qp =
                    (const uint8_t*)q.data + r * q.stride[0] + head * q.stride[1];
                float dot = 0.0f;
                for (int64_t d = 0; d < n; ++d)
                    dot += fp8e4m3_lut(qp[d]) * fp8e4m3_lut(kp[d]);
                const float qsv = ((const float*)qs.data)[r * qs.stride[0] + head * qs.stride[1]];
                const float gv =
                    ((const float*)gate.data)[r * gate.stride[0] + head * gate.stride[1]];
                sum += std::max(dot, 0.0f) * qsv * gv;
            }
            stt(&out, o * out_stride + t, sum * k_sc * norm);
        }
    }
    return RAD_OK;
}

int ref_dsa_token_select(const RadArgs* a, RadStream) {
    if (!a || !a->t || a->n_t < 6) return RAD_E_INVAL;
    const RadTensor* scores = t_in(a, 0);
    const RadTensor* bt     = t_in(a, 1);
    const RadTensor* pos    = t_in(a, 2);
    const RadTensor* cu     = t_in(a, 3);
    const RadTensor* slots  = t_in(a, 4);
    const RadTensor* len    = t_in(a, 5);
    if (!bt || !pos || !cu || !slots || !len) return RAD_E_INVAL;

    if ((scores && scores->dtype != (uint32_t)RAD_F32) || bt->dtype != (uint32_t)RAD_I32 ||
        pos->dtype != (uint32_t)RAD_I32 || cu->dtype != (uint32_t)RAD_I32 ||
        slots->dtype != (uint32_t)RAD_I32 || len->dtype != (uint32_t)RAD_I32)
        return RAD_E_DTYPE;

    const int64_t M_t    = pos->rank >= 1 ? pos->shape[0] : 0;
    const int64_t M_b    = p_int(a, "M", M_t);
    const int64_t M      = std::min(M_t, M_b);
    const int64_t topk   = p_int(a, "topk", 0);
    const int64_t win    = p_int(a, "window", -1);
    const int64_t bs     = p_int(a, "block_size", 0);
    const int64_t seqs_p = p_int(a, "seqs", 0);
    if (M_t < 1 || M_b < 1 || M < 1 || topk < 1 || win < 0 || bs < 1 || seqs_p < 1)
        return RAD_E_SHAPE;

    if (bt->rank != 2 || bt->shape[0] < 1 || bt->shape[1] < 1 || bt->stride[1] < 1 ||
        bt->stride[0] < bt->shape[1] * bt->stride[1])
        return RAD_E_SHAPE;
    if (cu->rank != 1 || cu->shape[0] != bt->shape[0] + 1 || cu->stride[0] < 1)
        return RAD_E_SHAPE;
    if (pos->rank != 1 || pos->shape[0] < M || pos->stride[0] < 1) return RAD_E_SHAPE;
    if (slots->rank != 2 || slots->shape[0] < M || slots->shape[1] < topk + win ||
        slots->stride[1] != 1 || slots->stride[0] < topk + win)
        return RAD_E_SHAPE;
    if (len->rank != 1 || len->shape[0] < M || len->stride[0] < 1) return RAD_E_SHAPE;
    const int64_t seqs    = bt->shape[0];
    const int64_t max_tok = bt->shape[1] * bs;
    int64_t sc_cols = max_tok, sc_ld = 0;
    if (scores) {
        if (scores->rank == 2) {
            if (scores->shape[0] < M || scores->shape[1] < 1 ||
                scores->stride[1] != 1 || scores->stride[0] < scores->shape[1])
                return RAD_E_SHAPE;
            sc_cols = scores->shape[1];
            sc_ld   = scores->stride[0];
        } else if (scores->rank == 1) {
            if (max_tok < 1 || scores->stride[0] != 1 || scores->shape[0] < M * max_tok)
                return RAD_E_SHAPE;
            sc_cols = max_tok;
            sc_ld   = max_tok;
        } else {
            return RAD_E_SHAPE;
        }
    }

    struct Cand {
        uint32_t key;
        int32_t  slot;
    };

    REF_PAR_FOR(M * std::max<int64_t>(topk + win, sc_cols))
    for (int64_t m = 0; m < M; ++m) {
        int64_t seq = -1;
        for (int64_t s = 0; s < seqs; ++s) {
            if (m >= cu_at(cu, s) && m < cu_at(cu, s + 1)) {
                seq = s;
                break;
            }
        }
        int32_t* dst = (int32_t*)slots->data + m * slots->stride[0];
        const int64_t p = seq >= 0 ? ld_int(RAD_I32, pos->data, m * pos->stride[0]) : -1;
        if (seq < 0 || p < 0) {
            for (int64_t i = 0; i < topk + win; ++i) dst[i] = -1;
            ((int32_t*)len->data)[m * len->stride[0]] = 0;
            continue;
        }

        const int64_t win_lo  = std::max<int64_t>(0, p - win + 1);
        const int64_t win_hi  = std::min<int64_t>(p + 1, max_tok);
        const int64_t s_cols  = scores ? std::min<int64_t>(sc_cols, max_tok) : max_tok;
        const int64_t rem_end = std::min<int64_t>(win_lo, s_cols);

        auto slot_of = [&](int64_t t) -> int32_t {
            const int64_t pg =
                ld_int(RAD_I32, bt->data, seq * bt->stride[0] + (t / bs) * bt->stride[1]);
            return pg >= 0 ? (int32_t)(pg * bs + (t % bs)) : -1;
        };

        std::vector<Cand> live;
        if (rem_end > 0) {
            live.reserve((size_t)rem_end);
            const float* srow = scores ? (const float*)scores->data + m * sc_ld : nullptr;
            for (int64_t t = 0; t < rem_end; ++t) {
                const int32_t sl = slot_of(t);
                const float   v  = srow ? srow[t] : 0.0f;
                const uint32_t k = dsa_key_f32(v, sl);
                if (k != 0u) live.push_back({ k, sl });
            }
        }

        int64_t out_n = 0;
        if ((int64_t)live.size() <= topk) {
            for (const Cand& c : live) dst[out_n++] = c.slot;
        } else {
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
        ((int32_t*)len->data)[m * len->stride[0]] = (int32_t)out_n;
    }
    return RAD_OK;
}

int ref_mla_attn_sparse(const RadArgs* a, RadStream) {
    if (!a || !a->t || a->n_t < 7) return RAD_E_INVAL;
    const RadTensor* q     = t_in(a, 0);
    const RadTensor* qr    = t_in(a, 1);
    const RadTensor* kv    = t_in(a, 2);
    const RadTensor* slots = t_in(a, 3);
    const RadTensor* len   = t_in(a, 4);
    const RadTensor* sinks = t_in(a, 5);
    const RadTensor* out   = t_in(a, 6);
    if (!q || !kv || !slots || !len || !out) return RAD_E_INVAL;

    const int64_t M_t   = q->rank >= 2 ? q->shape[0] : 0;
    const int64_t M_b   = p_int(a, "M", M_t);
    const int64_t M     = std::min(M_t, M_b);
    const int64_t heads = p_int(a, "heads", 0);
    const int64_t L     = p_int(a, "latent_dim", 0);
    const int64_t R     = p_int(a, "rope_dim", 0);
    const int64_t bs    = p_int(a, "block_size", 0);
    const float   scale = p_f32(a, "scale", 0.0f);
    const char*   kvd   = p_str(a, "kv_dtype", nullptr);

    if (R > 0 && !qr) return RAD_E_INVAL;
    if (!is_fdt(q->dtype) || out->dtype != q->dtype || (qr && R > 0 && qr->dtype != q->dtype))
        return RAD_E_DTYPE;
    if (sinks && !is_fdt(sinks->dtype)) return RAD_E_DTYPE;
    if (slots->dtype != (uint32_t)RAD_I32 || len->dtype != (uint32_t)RAD_I32) return RAD_E_DTYPE;
    if (kvd && *kvd) {
        if (!std::strcmp(kvd, "fp8_e4m3")) {
            if (kv->dtype != (uint32_t)RAD_F8E4M3) return RAD_E_DTYPE;
        } else if (!std::strcmp(kvd, "i8")) {
            if (kv->dtype != (uint32_t)RAD_I8) return RAD_E_DTYPE;
        } else if (!std::strcmp(kvd, "bf16")) {
            if (kv->dtype != (uint32_t)RAD_BF16) return RAD_E_DTYPE;
        } else if (!std::strcmp(kvd, "f32") || !std::strcmp(kvd, "fp32")) {
            if (kv->dtype != (uint32_t)RAD_F32) return RAD_E_DTYPE;
        } else if (!std::strcmp(kvd, "f16") || !std::strcmp(kvd, "fp16")) {
            if (kv->dtype != (uint32_t)RAD_F16) return RAD_E_DTYPE;
        } else {
            return RAD_E_DTYPE;
        }
    } else if (kv->dtype != q->dtype) {
        return RAD_E_DTYPE;
    }

    const bool i8 = kv->dtype == (uint32_t)RAD_I8;
    if (M_t < 1 || M_b < 1 || M < 1 || heads < 1 || L < 1 || R < 0 || bs < 1 ||
        (i8 && (L + R) % 2 != 0))
        return RAD_E_SHAPE;
    if (!std::isfinite(scale) || scale <= 0.0f) return RAD_E_INVAL;

    int64_t q_rs = 0, q_hs = 0, qr_rs = 0, qr_hs = 0, o_rs = 0, o_hs = 0;
    if (!parse_head_mat_f(q, M, heads, L, &q_rs, &q_hs)) return RAD_E_SHAPE;
    if (R > 0 && !parse_head_mat_f(qr, M, heads, R, &qr_rs, &qr_hs)) return RAD_E_SHAPE;
    if (!parse_head_mat_f(out, M, heads, L, &o_rs, &o_hs)) return RAD_E_SHAPE;

    const int64_t row_elems = L + R + (i8 ? 4 : 0);
    if (kv->rank != 4 || kv->shape[0] < 1 || kv->shape[1] != 1 || kv->shape[2] != bs ||
        kv->shape[3] < row_elems || kv->stride[3] != 1 || kv->stride[2] < row_elems ||
        kv->stride[0] < bs * kv->stride[2])
        return RAD_E_SHAPE;
    if (slots->rank != 2 || slots->shape[0] < M || slots->shape[1] < 1 ||
        slots->stride[1] < 1 || slots->stride[0] < slots->shape[1] * slots->stride[1])
        return RAD_E_SHAPE;
    if (len->rank != 1 || len->shape[0] < M || len->stride[0] < 1) return RAD_E_SHAPE;
    if (sinks && numel(sinks) < heads) return RAD_E_SHAPE;

    const int64_t pages     = kv->shape[0];
    const int64_t max_slots = pages * bs;
    const int64_t max_sel   = slots->shape[1];
    const int64_t kv_ps     = kv->stride[0], kv_ts = kv->stride[2];
    const int64_t sl_rs     = slots->stride[0], sl_cs = slots->stride[1];
    const int64_t ln_ds     = len->stride[0];
    const int64_t sk_ds     = sinks ? laststride(sinks) : 0;

    const int64_t half      = (L + R) / 2;
    auto kv_scales = [&](int64_t kb, float (&s)[2]) {
        if (!i8) return;
        const int8_t* raw = (const int8_t*)kv->data + kb + L + R;
        uint16_t bits[2];
        std::memcpy(bits, raw, sizeof(bits));
        s[0] = f16_to_f32(bits[0]);
        s[1] = f16_to_f32(bits[1]);
    };
    auto kv_at = [&](int64_t kb, int64_t c, const float (&s)[2]) -> float {
        return i8 ? (float)((const int8_t*)kv->data)[kb + c] * s[c >= half ? 1 : 0]
                  : ldt(kv, kb + c);
    };

    REF_PAR_FOR(M * heads * L * 64)
    for (int64_t rh = 0; rh < M * heads; ++rh) {
        const int64_t r     = rh / heads;
        const int64_t h     = rh % heads;
        const int64_t obase = r * o_rs + h * o_hs;
        const int64_t qbase = r * q_rs + h * q_hs;
        const int64_t rbase = r * qr_rs + h * qr_hs;
        const int64_t live  = std::clamp<int64_t>(ld_int(RAD_I32, len->data, r * ln_ds), 0, max_sel);

        std::vector<int64_t> kv_off;
        std::vector<float>   scores;
        kv_off.reserve((size_t)live);
        scores.reserve((size_t)live);

        float mx = -std::numeric_limits<float>::infinity();
        for (int64_t k = 0; k < live; ++k) {
            const int64_t sl = ld_int(RAD_I32, slots->data, r * sl_rs + k * sl_cs);
            if (sl < 0 || sl >= max_slots) continue;
            const int64_t kb = (sl / bs) * kv_ps + (sl % bs) * kv_ts;
            float s[2] = { 1.0f, 1.0f };
            kv_scales(kb, s);
            float dot = 0.0f;
            for (int64_t c = 0; c < L; ++c) dot += ldt(q, qbase + c) * kv_at(kb, c, s);
            if (R > 0) {
                for (int64_t c = 0; c < R; ++c)
                    dot += ldt(qr, rbase + c) * kv_at(kb, L + c, s);
            }
            const float sc = dot * scale;
            if (sc > mx) mx = sc;
            kv_off.push_back(kb);
            scores.push_back(sc);
        }

        if (kv_off.empty()) {
            for (int64_t c = 0; c < L; ++c) stt(out, obase + c, 0.0f);
            continue;
        }

        float den = 0.0f;
        if (sinks) {
            const float sk = ldt(sinks, h * sk_ds);
            if (sk > mx) mx = sk;
            den = mx > -INFINITY ? ref_exp(sk - mx) : 0.0f;
        }
        std::vector<float> acc((size_t)L, 0.0f);
        for (size_t i = 0; i < kv_off.size(); ++i) {
            const float w = mx > -INFINITY ? ref_exp(scores[i] - mx) : 0.0f;
            den += w;
            const int64_t kb = kv_off[i];
            float s[2] = { 1.0f, 1.0f };
            kv_scales(kb, s);
            for (int64_t c = 0; c < L; ++c) acc[(size_t)c] += w * kv_at(kb, c, s);
        }
        const float inv = den > 0.0f ? 1.0f / den : 0.0f;
        for (int64_t c = 0; c < L; ++c) stt(out, obase + c, acc[(size_t)c] * inv);
    }
    return RAD_OK;
}
