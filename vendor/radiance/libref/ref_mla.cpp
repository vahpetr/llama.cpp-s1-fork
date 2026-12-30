/* Absorbed MLA: one latent vector is both the attention key and value. The
 * per-query table already contains the selected complete pages plus its tail.
 * `scale` comes from the original query/key head width, NOT the latent width. */
#include "ref_common.h"
#include "ref_ops.h"
#include "rad_kv_i4r.h"
#include <algorithm>
#include <cmath>
using namespace ref;

namespace {

void heads_view(RadTensor& t, int64_t h, int64_t width) {
    if (h > 0 && width > 0 && t.rank == 2 && t.shape[1] == h * width) {
        t.rank = 3;
        t.shape[1] = h;
        t.shape[2] = width;
        t.stride[2] = t.stride[1];
        t.stride[1] *= width;
    }
}

}  // namespace

/* Both projections share the checkpoint's [head,(K|V),latent] matrix.
 * Absorb: q @ Wk. Expand: attention_latent @ Wv^T. No per-head KV cache. */
int ref_mla_project(const RadArgs* a, RadStream) {
    if (!have(a, 3)) return RAD_E_INVAL;
    RadTensor x = a->t[0], y = a->t[2];
    const auto& w = a->t[1];
    const int64_t h = p_int(a, "heads", 0), d = p_int(a, "head_dim", 0),
                  l = p_int(a, "latent_dim", 0);
    const char* mode = p_str(a, "mode", "");
    const bool absorb = !std::strcmp(mode, "absorb"), expand = !std::strcmp(mode, "expand");
    const int64_t ws = p_int(a, "w_stride", 2 * d);
    const int64_t wo = p_int(a, "w_offset", expand ? d : 0);
    heads_view(x, h, absorb ? d : l);
    heads_view(y, h, absorb ? l : d);
    if ((!absorb && !expand) || h < 1 || d < 1 || l < 1 || ws < d || wo < 0 || wo + d > ws ||
        x.rank != 3 || w.rank != 2 || y.rank != 3 || x.shape[0] < 1 || x.shape[1] != h ||
        x.shape[2] != (absorb ? d : l) || w.shape[0] != h * ws || w.shape[1] != l ||
        y.shape[0] != x.shape[0] || y.shape[1] != h || y.shape[2] != (absorb ? l : d))
        return RAD_E_SHAPE;
    if (x.dtype != RAD_BF16 || w.dtype != RAD_BF16 || y.dtype != RAD_BF16) return RAD_E_DTYPE;
    REF_PAR_FOR(x.shape[0] * h * d * l)
    for (int64_t r = 0; r < x.shape[0]; ++r)
        for (int64_t head = 0; head < h; ++head)
            for (int64_t col = 0; col < (absorb ? l : d); ++col) {
                float sum = 0;
                for (int64_t j = 0; j < (absorb ? d : l); ++j) {
                    const int64_t wr = head * ws + wo + (absorb ? j : col), wc = absorb ? col : j;
                    sum += ldt(&x, r * x.stride[0] + head * x.stride[1] + j * x.stride[2]) *
                           ldt(&w, wr * w.stride[0] + wc * w.stride[1]);
                }
                stt(&y, r * y.stride[0] + head * y.stride[1] + col * y.stride[2], sum);
            }
    return RAD_OK;
}

/* Dense causal latent attention over a paged cache whose token row is the normed latent followed
 * by the rotated key part (Ling-3.0's MLA). A score is scale * (q . latent + q_rope . rope); the
 * value is the latent. Sequences, positions and the causal bound follow attn_paged: sequence s
 * owns query rows [cu[s], cu[s+1]), its context after this step is seqused[s], and row i of it
 * sits at position seqused[s] - qlen + i and sees keys 0..position. With `gate` the rounded output
 * is multiplied by the rounded sigmoid of the head's gate logit and rounded again. */
int ref_mla_attn_paged(const RadArgs* a, RadStream) {
    /* q_rope (1) is required when rope_dim is nonzero, gate (6) is optional. */
    if (!a || !a->t || a->n_t < 8 || !t_in(a, 0) || !t_in(a, 2) || !t_in(a, 3) || !t_in(a, 4) ||
        !t_in(a, 5) || !t_in(a, 7))
        return RAD_E_INVAL;
    RadTensor q = a->t[0], qr = a->t[1], o = a->t[7];
    const auto &kv = a->t[2], &bt = a->t[3], &su = a->t[4], &cu = a->t[5];
    const RadTensor* gate = t_in(a, 6);
    const int64_t h = p_int(a, "heads", 0), L = p_int(a, "latent_dim", 0),
                  R = p_int(a, "rope_dim", 0), bs = p_int(a, "block_size", 0);
    const float scale = p_f32(a, "scale", 0);
    heads_view(q, h, L);
    heads_view(qr, h, R);
    heads_view(o, h, L);
    if (h < 1 || L < 1 || L > 2048 || R < 0 || bs < 1 || !std::isfinite(scale) || scale <= 0 ||
        q.rank != 3 || q.shape[0] < 1 || q.shape[1] != h || q.shape[2] != L ||
            (R && (qr.rank != 3 ||
        qr.shape[0] != q.shape[0] || qr.shape[1] != h || qr.shape[2] != R)) || kv.rank != 4 ||
        kv.shape[1] != 1 || kv.shape[2] != bs || kv.shape[3] < L + R || bt.rank != 2 ||
        su.rank != 1 || cu.rank != 1 || numel(&cu) != numel(&su) + 1 || o.rank != 3 ||
        o.shape[0] != q.shape[0] || o.shape[1] != h || o.shape[2] != L ||
        (gate && (gate->rank != 2 || gate->shape[0] != q.shape[0] || gate->shape[1] < h)))
        return RAD_E_SHAPE;
    if (R && !qr.data) return RAD_E_INVAL;
    const int64_t n_seq = numel(&su), rows = q.shape[0];
    if (cu_at(&cu, 0) != 0 || cu_at(&cu, n_seq) != rows || bt.shape[0] < n_seq) return RAD_E_SHAPE;
    for (int64_t s = 0; s < n_seq; ++s) {
        const int64_t b0 = cu_at(&cu, s), b1 = cu_at(&cu, s + 1);
        if (b0 < 0 || b1 < b0 || b1 > rows) return RAD_E_SHAPE;
    }
    REF_PAR_FOR_DYN(rows * h * (L + R) * std::min<int64_t>(bt.shape[1] * bs, 4096))
    for (int64_t job = 0; job < rows * h; ++job) {
        const int64_t r = job / h, head = job % h;
        const int64_t s = seq_of(&cu, n_seq, r);
        const int64_t qlen = cu_at(&cu, s + 1) - cu_at(&cu, s), i = r - cu_at(&cu, s);
        const int64_t ctx = ld_int(su.dtype, su.data, s * su.stride[0]);
        const int64_t pos = ctx - qlen + i;
        const int64_t live = std::min(pos + 1, bt.shape[1] * bs);
        auto key_offset = [&](int64_t token) -> int64_t {
            const int64_t page =
                ld_int(bt.dtype, bt.data, s * bt.stride[0] + (token / bs) * bt.stride[1]);
            return page < 0 || page >= kv.shape[0]
                       ? -1
                       : page * kv.stride[0] + (token % bs) * kv.stride[2];
        };
        auto score = [&](int64_t base) -> float {
            float v = 0;
            for (int64_t c = 0; c < L; ++c)
                v += ldt(&q, r * q.stride[0] + head * q.stride[1] + c * q.stride[2]) *
                     ldt(&kv, base + c * kv.stride[3]);
            for (int64_t c = 0; c < R; ++c)
                v += ldt(&qr, r * qr.stride[0] + head * qr.stride[1] + c * qr.stride[2]) *
                     ldt(&kv, base + (L + c) * kv.stride[3]);
            return v * scale;
        };
        float* scores = live > 0 ? ws_get((size_t)live) : nullptr;
        float max = -INFINITY;
        for (int64_t j = 0; j < live; ++j) {
            const auto base = key_offset(j);
            if (base >= 0) {
                const float sc = score(base);
                scores[j] = sc;
                if (std::isnan(sc) || sc > max) max = sc;
            }
        }
        float val[2048] = {}, den = 0;
        for (int64_t j = 0; j < live; ++j) {
            const auto base = key_offset(j);
            if (base < 0) continue;
            const float sc = scores[j];
            const float w = std::isnan(max) ? max
                          : (sc == -INFINITY ? 0.0f
                             : (std::isinf(max) ? (sc == max ? 1.0f : 0.0f) : ref_exp(sc - max)));
            den += w;
            for (int64_t c = 0; c < L; ++c) val[c] += w * ldt(&kv, base + c * kv.stride[3]);
        }
        const float g = gate ? round_dt(RAD_BF16, act_sigmoid(ldt(gate, r * gate->stride[0] +
                                                                       head * gate->stride[1])))
                             : 1.0f;
        for (int64_t c = 0; c < L; ++c) {
            float v = den == 0.0f ? 0.0f : val[c] / den;
            if (gate) v = round_dt(RAD_BF16, v) * g;
            stt(&o, r * o.stride[0] + head * o.stride[1] + c * o.stride[2], v);
        }
    }
    return RAD_OK;
}

/* The two halves are parts of one latent vector, not separate attention K and V vectors.
 * The i8 KV ABI puts their f16 scales after all D signed codes; base is a byte offset. */
static inline void mla_i8_scales(const RadTensor& kv, int64_t base, int64_t d, float (&s)[2]) {
    uint16_t bits[2];
    std::memcpy(bits, (const uint8_t*)kv.data + base + d, sizeof bits);
    s[0] = rad_f16_to_f32(bits[0]);
    s[1] = rad_f16_to_f32(bits[1]);
}

/* One token's latent row `d` wide from the cache at `base` (in the tensor's element units), in the
 * model's basis: an int8 row is d codes then two f16 half scales; a rotated row (abi/rad_kv_i4r.h)
 * is two d/2-wide halves, each rotated and coded at the cache's width with its own scale; every
 * other dtype is read as it lies. */
static void mla_latent_row(const RadTensor& kv, int64_t base, int64_t d, int bits, float* v) {
    if (bits) {
        const int hd = (int)(d / 2);
        rad_kvr_get((const uint8_t*)kv.data + base, hd, bits, 0, v);
        rad_kvr_get((const uint8_t*)kv.data + base, hd, bits, 1, v + hd);
        return;
    }
    if (kv.dtype == RAD_I8) {
        float s[2] = {};
        mla_i8_scales(kv, base, d, s);
        for (int64_t c = 0; c < d; ++c)
            v[c] = (float)((const int8_t*)kv.data)[base + c] * s[c >= d / 2];
        return;
    }
    for (int64_t c = 0; c < d; ++c) v[c] = ldt(&kv, base + c * kv.stride[3]);
}

int ref_mla_attn(const RadArgs* a, RadStream) {
    if (!have(a, 5)) return RAD_E_INVAL;
    const auto &q = a->t[0], &kv = a->t[1], &bt = a->t[2], &len = a->t[3], &out = a->t[4];
    const int64_t d = p_int(a, "latent_dim", 0), h = p_int(a, "heads", 0),
                  bs = p_int(a, "block_size", 0);
    const float scale = p_f32(a, "scale", 0);
    const bool i8 = kv.dtype == RAD_I8;
    /* The rotated caches: the latent is two halves, each a signed-Hadamard rotation coded at the
     * dtype's width (i6r 6 bits, i4r 4). 'd + 4' at i8 is the same two-half shape in codes only. */
    const int bits = rad_kvr_bits(kv.dtype);
    const int64_t row = bits ? rad_kvr_row_bytes(d / 2, bits) : d + (i8 ? 4 : 0);
    if (d < 1 || d > 2048 || h < 1 || bs < 1 || !std::isfinite(scale) || scale <= 0 ||
        q.rank != 3 || q.shape[0] < 1 || q.shape[1] != h || q.shape[2] != d || kv.rank != 4 ||
        kv.shape[1] != 1 || kv.shape[2] != bs || kv.shape[3] != row || bt.rank != 2 ||
        bt.shape[0] != q.shape[0] || len.rank != 1 || len.shape[0] != q.shape[0] || out.rank != 3 ||
        out.shape[0] != q.shape[0] || out.shape[1] != h || out.shape[2] != d ||
        bt.dtype != RAD_I32 || len.dtype != RAD_I32)
        return RAD_E_SHAPE;
    if ((i8 || bits) && d % 2) return RAD_E_SHAPE;
    if (bits && !rad_kv_i4r_hd_ok(d / 2)) return RAD_E_SHAPE;
    // Metadata is byte-addressed and contiguous after the codes. Row/page padding is legal.
    if ((i8 || bits) && (kv.stride[3] != 1 || kv.stride[2] < row ||
                         kv.stride[0] / bs < kv.stride[2]))
        return RAD_E_STRIDE;
    for (int i = 0; i < 5; ++i)
        if (!a->t[i].data) return RAD_E_INVAL;
    REF_PAR_FOR_DYN(q.shape[0] * h * d * std::min<int64_t>(bt.shape[1] * bs, 4096))
    for (int64_t job = 0; job < q.shape[0] * h; ++job) {
        const int64_t r = job / h, head = job % h;
        const int64_t live = std::clamp(ld_int(len.dtype, len.data, r * len.stride[0]), (int64_t)0,
                                        bt.shape[1] * bs);
        auto key_offset = [&](int64_t token) -> int64_t {
            const int64_t page =
                ld_int(bt.dtype, bt.data, r * bt.stride[0] + (token / bs) * bt.stride[1]);
            return page < 0 || page >= kv.shape[0]
                       ? -1
                       : page * kv.stride[0] + (token % bs) * kv.stride[2];
        };
        float lat[2048];
        auto dot = [&](int64_t base) -> float {
            mla_latent_row(kv, base, d, bits, lat);
            float v = 0;
            for (int64_t c = 0; c < d; ++c)
                v += ldt(&q, r * q.stride[0] + head * q.stride[1] + c * q.stride[2]) * lat[c];
            return v * scale;
        };
        float* scores = live > 0 ? ws_get((size_t)live) : nullptr;
        float max = -INFINITY;
        for (int64_t j = 0; j < live; ++j) {
            const auto base = key_offset(j);
            if (base >= 0) {
                const float sc = dot(base);
                scores[j] = sc;
                if (std::isnan(sc) || sc > max) max = sc;
            }
        }
        float val[2048] = {}, den = 0;
        for (int64_t j = 0; j < live; ++j) {
            const auto base = key_offset(j);
            if (base < 0) continue;
            const float sc = scores[j];
            const float w = std::isnan(max) ? max
                          : (sc == -INFINITY ? 0.0f
                             : (std::isinf(max) ? (sc == max ? 1.0f : 0.0f) : ref_exp(sc - max)));
            den += w;
            mla_latent_row(kv, base, d, bits, lat);
            for (int64_t c = 0; c < d; ++c) val[c] += w * lat[c];
        }
        for (int64_t c = 0; c < d; ++c)
            stt(&out, r * out.stride[0] + head * out.stride[1] + c * out.stride[2],
                den == 0.0f ? 0.0f : val[c] / den);
    }
    return RAD_OK;
}
