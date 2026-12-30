#include "avx_vec.h"
#include "avx_common.h"
#include "rad_kv_i4r.h"
#include <algorithm>
#include <cmath>
using namespace avx;

namespace {
static inline void heads_view(RadTensor& t, int64_t h, int64_t width) {
    if (h > 0 && width > 0 && t.rank == 2 && t.shape[1] == h * width) {
        t.rank = 3;
        t.shape[1] = h;
        t.shape[2] = width;
        t.stride[2] = t.stride[1];
        t.stride[1] *= width;
    }
}
}  /* namespace */

AVX_KERNEL(mla_project) {
    if (!rad_args_have(a, 3)) return RAD_E_INVAL;
    RadTensor x = a->t[0], y = a->t[2];
    const auto& w = a->t[1];
    const int64_t h = p_int(a, "heads", 0), d = p_int(a, "head_dim", 0),
                  l = p_int(a, "latent_dim", 0);
    const char* mode = p_str(a, "mode", "");
    const bool absorb = !std::strcmp(mode, "absorb"), expand = !std::strcmp(mode, "expand");
    /* Head `head` reads weight rows head * ws + wo + j (libref's ref_mla_project): the default is
     * the [head, (K|V), latent] layout, K at offset 0 and V at head_dim. */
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
    AVX_PARALLEL_FOR_IF(x.shape[0] * h * d * l >= AVX_PAR_MIN)
    for (int64_t job = 0; job < x.shape[0] * h; ++job) {
        const int64_t r = job / h, head = job % h;
        float* tmp = scratch_f32((size_t)(2 * (d + l)));
        float *query = tmp, *weights = tmp + d + l;
        for (int64_t j = 0; j < (absorb ? d : l); ++j)
            query[j] = ldt(&x, r * x.stride[0] + head * x.stride[1] + j * x.stride[2]);
        for (int64_t col = 0; col < (absorb ? l : d); ++col) {
            const int64_t nk = absorb ? d : l;
            for (int64_t j = 0; j < nk; ++j) {
                const int64_t wr = head * ws + wo + (absorb ? j : col), wc = absorb ? col : j;
                weights[j] = ldt(&w, wr * w.stride[0] + wc * w.stride[1]);
            }
            vf acc = vf_zero();
            int64_t j = 0;
            for (; j + VF_N <= nk; j += VF_N)
                acc = vf_fma(vf_loadu(query + j), vf_loadu(weights + j), acc);
            float sum = vf_hsum(acc);
            for (; j < nk; ++j) sum += query[j] * weights[j];
            stt(&y, r * y.stride[0] + head * y.stride[1] + col * y.stride[2], sum);
        }
    }
    return RAD_OK;
}

/* libref's mla_attn_paged (libref/ref_mla.cpp): dense causal latent attention over a cache row of
 * the latent then the rotated key part, one sequence's page table, an optional head gate.
 * Tiled over fixed head groups (HB) and KV chunks (KT) so each KV row is widened once per head
 * tile instead of once per head, with identical per-head accumulation order across thread counts. */
static inline void mla_acc_step(float* value, const float* key, int64_t L, float score,
                                float& mx, float& den) {
    if (std::isnan(score) || std::isnan(mx)) {
        const float nanv = std::isnan(score) ? score : mx;
        mx = nanv;
        den = nanv;
        for (int64_t c = 0; c < L; ++c) value[c] = nanv;
        return;
    }
    if (score == -INFINITY) return;
    const bool first = (mx == -INFINITY);
    float old = 1.0f, w = 0.0f;
    if (score > mx) {
        old = first ? 0.0f : sc_exp(mx - score);
        mx = score;
        w = 1.0f;
    } else if (std::isinf(mx)) {
        w = (score == mx) ? 1.0f : 0.0f;
    } else {
        w = sc_exp(score - mx);
    }
    den = first ? w : (den * old + w);
    if (first) {
        const vf bw = vf_set1(w);
        int64_t c = 0;
        for (; c + VF_N <= L; c += VF_N) vf_storeu(value + c, vf_mul(vf_loadu(key + c), bw));
        for (; c < L; ++c) value[c] = key[c] * w;
    } else if (old == 1.0f) {
        const vf bw = vf_set1(w);
        int64_t c = 0;
        for (; c + VF_N <= L; c += VF_N)
            vf_storeu(value + c, vf_fma(vf_loadu(key + c), bw, vf_loadu(value + c)));
        for (; c < L; ++c) value[c] += key[c] * w;
    } else {
        const vf oa = vf_set1(old), bw = vf_set1(w);
        int64_t c = 0;
        for (; c + VF_N <= L; c += VF_N)
            vf_storeu(value + c, vf_fma(vf_loadu(key + c), bw, vf_mul(vf_loadu(value + c), oa)));
        for (; c < L; ++c) value[c] = value[c] * old + key[c] * w;
    }
}

AVX_KERNEL(mla_attn_paged) {
    if (!a || !a->t || a->n_t < 8 || !rad_arg_in(a, 0) || !rad_arg_in(a, 2) || !rad_arg_in(a, 3) ||
        !rad_arg_in(a, 4) || !rad_arg_in(a, 5) || !rad_arg_in(a, 7))
        return RAD_E_INVAL;
    RadTensor q = a->t[0], qr = a->t[1], o = a->t[7];
    const auto &kv = a->t[2], &bt = a->t[3], &su = a->t[4], &cu = a->t[5];
    const RadTensor* gate = rad_arg_in(a, 6);
    const int64_t h = p_int(a, "heads", 0), L = p_int(a, "latent_dim", 0),
                  R = p_int(a, "rope_dim", 0), bs = p_int(a, "block_size", 0);
    const float scale = p_f32(a, "scale", 0);
    heads_view(q, h, L);
    heads_view(qr, h, R);
    heads_view(o, h, L);
    if (h < 1 || L < 1 || L > 2048 || R < 0 || R > 2048 || bs < 1 || !std::isfinite(scale) ||
        scale <= 0 || q.rank != 3 || q.shape[0] < 1 || q.shape[1] != h || q.shape[2] != L ||
        (R && (!qr.data || qr.rank != 3 || qr.shape[0] != q.shape[0] || qr.shape[1] != h ||
               qr.shape[2] != R)) ||
        kv.rank != 4 || kv.shape[1] != 1 || kv.shape[2] != bs || kv.shape[3] < L + R ||
        bt.rank != 2 || su.rank != 1 || cu.rank != 1 || numel(&cu) != numel(&su) + 1 ||
        o.rank != 3 || o.shape[0] != q.shape[0] || o.shape[1] != h || o.shape[2] != L ||
        (gate && (gate->rank != 2 || gate->shape[0] != q.shape[0] || gate->shape[1] < h)))
        return RAD_E_SHAPE;
    const int64_t n_seq = numel(&su), rows = q.shape[0];
    auto cu_at = [&](int64_t i) { return ld_int_dt(cu.dtype, cu.data, i * laststride(&cu)); };
    if (cu_at(0) != 0 || cu_at(n_seq) != rows || bt.shape[0] < n_seq) return RAD_E_SHAPE;
    for (int64_t s = 0; s < n_seq; ++s) {
        const int64_t b0 = cu_at(s), b1 = cu_at(s + 1);
        if (b0 < 0 || b1 < b0 || b1 > rows) return RAD_E_SHAPE;
    }
    constexpr int64_t KT = 16;
    const int64_t nthr =
#ifdef _OPENMP
        avx_team_size();
#else
        1;
#endif
    const int64_t HB = rows >= 4 ? 32
                     : std::max<int64_t>(1, std::min<int64_t>(16, (rows * h + nthr - 1) / nthr));
    const int64_t nht = (h + HB - 1) / HB;
    AVX_PARALLEL_FOR_IF(rows * h * (L + R) * std::min<int64_t>(bt.shape[1] * bs, 4096) >=
                        AVX_PAR_MIN)
    for (int64_t job = 0; job < rows * nht; ++job) {
        const int64_t r = job / nht, h0 = (job % nht) * HB;
        const int64_t hb = std::min(HB, h - h0);
        int64_t s = 0;
        while (s + 1 < n_seq && cu_at(s + 1) <= r) ++s;
        const int64_t qlen = cu_at(s + 1) - cu_at(s), i = r - cu_at(s);
        const int64_t ctx = ld_int_dt(su.dtype, su.data, s * su.stride[0]);
        const int64_t live = std::min(ctx - qlen + i + 1, bt.shape[1] * bs);
        const size_t need = (size_t)((2 * hb + KT) * L + (hb + KT) * R);
        float* tmp = scratch_f32(need);
        float* qbuf = tmp;
        float* vbuf = qbuf + hb * L;
        float* kbuf = vbuf + hb * L;
        float* qrbuf = kbuf + KT * L;
        float* krbuf = qrbuf + hb * R;
        float mx[32], den[32];
        for (int64_t hh = 0; hh < hb; ++hh) {
            const int64_t head = h0 + hh;
            const float* qsrc = in_row(&q, r * q.stride[0] + head * q.stride[1], L, qbuf + hh * L);
            if (qsrc != qbuf + hh * L) std::memcpy(qbuf + hh * L, qsrc, (size_t)L * sizeof(float));
            if (R) {
                const float* qrsrc =
                    in_row(&qr, r * qr.stride[0] + head * qr.stride[1], R, qrbuf + hh * R);
                if (qrsrc != qrbuf + hh * R)
                    std::memcpy(qrbuf + hh * R, qrsrc, (size_t)R * sizeof(float));
            }
            std::memset(vbuf + hh * L, 0, (size_t)L * sizeof(float));
            mx[hh] = -INFINITY;
            den[hh] = 0.0f;
        }
        const float* kp[KT];
        const float* krp[KT];
        for (int64_t j0 = 0; j0 < live; j0 += KT) {
            const int64_t j1 = std::min(j0 + KT, live);
            int64_t nk = 0;
            for (int64_t j = j0; j < j1; ++j) {
                const int64_t page =
                    ld_int_dt(bt.dtype, bt.data, s * bt.stride[0] + (j / bs) * bt.stride[1]);
                if (page < 0 || page >= kv.shape[0]) continue;
                const int64_t base = page * kv.stride[0] + (j % bs) * kv.stride[2];
                kp[nk] = in_row(&kv, base, L, kbuf + nk * L);
                if (R) krp[nk] = in_row(&kv, base + L * kv.stride[3], R, krbuf + nk * R);
                ++nk;
            }
            for (int64_t hh = 0; hh < hb; ++hh) {
                const float* qh = qbuf + hh * L;
                const float* qrh = qrbuf + hh * R;
                float* vh = vbuf + hh * L;
                for (int64_t t = 0; t < nk; ++t) {
                    float score = dotf(qh, kp[t], L);
                    if (R) score += dotf(qrh, krp[t], R);
                    score *= scale;
                    mla_acc_step(vh, kp[t], L, score, mx[hh], den[hh]);
                }
            }
        }
        for (int64_t hh = 0; hh < hb; ++hh) {
            const int64_t head = h0 + hh;
            float* vh = vbuf + hh * L;
            float g = 1.0f;
            if (gate) {
                const float x = ldt(gate, r * gate->stride[0] + head * gate->stride[1]);
                g = narrow1(RAD_BF16, 1.0f / (1.0f + sc_exp(-x)));
            }
            for (int64_t c = 0; c < L; ++c) {
                float v = den[hh] == 0.0f ? 0.0f : vh[c] / den[hh];
                if (gate) v = narrow1(RAD_BF16, v) * g;
                vh[c] = v;
            }
            out_row(&o, r * o.stride[0] + head * o.stride[1], L, vh);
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

static inline void mla_i8_decode(const RadTensor& kv, int64_t base, int64_t d, float* dst) {
    float s[2];
    mla_i8_scales(kv, base, d, s);
    const int64_t hd = d / 2;
    const int8_t* codes = (const int8_t*)kv.data + base;
    cvt_i8_to_f32(codes, dst, d);
    const vf vs0 = vf_set1(s[0]), vs1 = vf_set1(s[1]);
    int64_t c = 0;
    for (; c + VF_N <= hd; c += VF_N) vf_storeu(dst + c, vf_mul(vf_loadu(dst + c), vs0));
    for (; c < hd; ++c) dst[c] *= s[0];
    c = hd;
    for (; c + VF_N <= d; c += VF_N) vf_storeu(dst + c, vf_mul(vf_loadu(dst + c), vs1));
    for (; c < d; ++c) dst[c] *= s[1];
}

AVX_KERNEL(mla_attn) {
    if (!rad_args_have(a, 5)) return RAD_E_INVAL;
    const auto &q = a->t[0], &kv = a->t[1], &bt = a->t[2], &len = a->t[3], &out = a->t[4];
    const int64_t d = p_int(a, "latent_dim", 0), h = p_int(a, "heads", 0),
                  bs = p_int(a, "block_size", 0);
    const float scale = p_f32(a, "scale", 0);
    const bool i8 = kv.dtype == RAD_I8;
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
    const int64_t rows = q.shape[0];
    constexpr int64_t KT = 16;
    const int64_t nthr =
#ifdef _OPENMP
        avx_team_size();
#else
        1;
#endif
    const int64_t HB = rows >= 4 ? 32
                     : std::max<int64_t>(1, std::min<int64_t>(16, (rows * h + nthr - 1) / nthr));
    const int64_t nht = (h + HB - 1) / HB;
    AVX_PARALLEL_FOR_IF(rows * h * d * std::min<int64_t>(bt.shape[1] * bs, 4096) >= AVX_PAR_MIN)
    for (int64_t job = 0; job < rows * nht; ++job) {
        const int64_t r = job / nht, h0 = (job % nht) * HB;
        const int64_t hb = std::min(HB, h - h0);
        const int64_t live = std::clamp(ld_int_dt(len.dtype, len.data, r * len.stride[0]),
                                        (int64_t)0, bt.shape[1] * bs);
        float* tmp = scratch_f32((size_t)((2 * hb + KT) * d));
        float* qbuf = tmp;
        float* vbuf = qbuf + hb * d;
        float* kbuf = vbuf + hb * d;
        float mx[32], den[32];
        for (int64_t hh = 0; hh < hb; ++hh) {
            const int64_t head = h0 + hh;
            const float* qsrc = in_row(&q, r * q.stride[0] + head * q.stride[1], d, qbuf + hh * d);
            if (qsrc != qbuf + hh * d) std::memcpy(qbuf + hh * d, qsrc, (size_t)d * sizeof(float));
            std::memset(vbuf + hh * d, 0, (size_t)d * sizeof(float));
            mx[hh] = -INFINITY;
            den[hh] = 0.0f;
        }
        const float* kp[KT];
        for (int64_t j0 = 0; j0 < live; j0 += KT) {
            const int64_t j1 = std::min(j0 + KT, live);
            int64_t nk = 0;
            for (int64_t j = j0; j < j1; ++j) {
                const int64_t page =
                    ld_int_dt(bt.dtype, bt.data, r * bt.stride[0] + (j / bs) * bt.stride[1]);
                if (page < 0 || page >= kv.shape[0]) continue;
                const int64_t base = page * kv.stride[0] + (j % bs) * kv.stride[2];
                float* dst = kbuf + nk * d;
                if (bits) {
                    const int hd = (int)(d / 2);
                    rad_kvr_get((const uint8_t*)kv.data + base, hd, bits, 0, dst);
                    rad_kvr_get((const uint8_t*)kv.data + base, hd, bits, 1, dst + hd);
                    kp[nk] = dst;
                } else if (i8) {
                    mla_i8_decode(kv, base, d, dst);
                    kp[nk] = dst;
                } else {
                    kp[nk] = in_row(&kv, base, d, dst);
                }
                ++nk;
            }
            for (int64_t hh = 0; hh < hb; ++hh) {
                const float* qh = qbuf + hh * d;
                float* vh = vbuf + hh * d;
                for (int64_t t = 0; t < nk; ++t) {
                    const float score = dotf(qh, kp[t], d) * scale;
                    mla_acc_step(vh, kp[t], d, score, mx[hh], den[hh]);
                }
            }
        }
        for (int64_t hh = 0; hh < hb; ++hh) {
            const int64_t head = h0 + hh;
            float* vh = vbuf + hh * d;
            if (den[hh] != 0.0f) {
                const vf dv = vf_set1(den[hh]);
                int64_t c = 0;
                for (; c + VF_N <= d; c += VF_N) vf_storeu(vh + c, vf_div(vf_loadu(vh + c), dv));
                for (; c < d; ++c) vh[c] /= den[hh];
            } else {
                std::memset(vh, 0, (size_t)d * sizeof(float));
            }
            out_row(&out, r * out.stride[0] + head * out.stride[1], d, vh);
        }
    }
    return RAD_OK;
}
