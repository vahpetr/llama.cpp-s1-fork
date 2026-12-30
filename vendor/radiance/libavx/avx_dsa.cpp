#include "avx_vec.h"
#include "avx_common.h"
#include <algorithm>
#include <cmath>
using namespace avx;

static void fwht_vec(float* v, int64_t n) {
    for (int64_t h = 1; h < n; h *= 2) {
        if (h >= VF_N) {
            for (int64_t i = 0; i < n; i += 2 * h)
                for (int64_t j = 0; j < h; j += VF_N) {
                    const vf lo = vf_loadu(v + i + j), hi = vf_loadu(v + i + j + h);
                    vf_storeu(v + i + j, vf_add(lo, hi));
                    vf_storeu(v + i + j + h, vf_sub(lo, hi));
                }
        } else {
            for (int64_t i = 0; i < n; i += 2 * h)
                for (int64_t j = 0; j < h; ++j) {
                    const float lo = v[i + j], hi = v[i + j + h];
                    v[i + j] = lo + hi;
                    v[i + j + h] = lo - hi;
                }
        }
    }
}

static int query_impl(const RadArgs* a, bool i8) {
    if (!rad_args_have(a, 3)) return RAD_E_INVAL;
    const auto &x = a->t[0], &q = a->t[1], &s = a->t[2];
    const int64_t n = p_int(a, "n", 0);
    if (n < 1 || n > 256 || (n & (n - 1)) || x.rank != 2 || q.rank != 2 || s.rank != 2 ||
        x.shape[0] < 1 || q.shape[0] != x.shape[0] || x.shape[1] != n || q.shape[1] != n ||
        s.shape[0] != x.shape[0] || s.shape[1] != 1)
        return RAD_E_SHAPE;
    if (x.dtype != RAD_BF16 || q.dtype != (i8 ? RAD_I8 : RAD_F8E4M3) || s.dtype != RAD_F32)
        return RAD_E_DTYPE;
    AVX_PARALLEL_FOR_IF(x.shape[0] * n >= AVX_PAR_MIN)
    for (int64_t r = 0; r < x.shape[0]; ++r) {
        float v[256];
        if (x.stride[1] == 1)
            row_to_f32(RAD_BF16, byte_at(x.data, RAD_BF16, r * x.stride[0]), v, n);
        else
            for (int64_t d = 0; d < n; ++d) v[d] = ldt(&x, r * x.stride[0] + d * x.stride[1]);
        fwht_vec(v, n);
        float am = 1e-4f;
        const float norm = 1.0f / std::sqrt((float)n);
        for (int64_t d = 0; d < n; ++d) {
            v[d] = i8 ? v[d] * norm : rad_bf16_to_f32(rad_f32_to_bf16(v[d] * norm));
            am = std::max(am, std::fabs(v[d]));
        }
        if (!std::isfinite(am)) am = 3.402823466e38f;
        if (i8) {
            const float sc = am * (1.0f / 127.0f), inv = 1.0f / sc;
            stt(&s, r * s.stride[0], sc);
            for (int64_t d = 0; d < n; ++d)
                stt(&q, r * q.stride[0] + d * q.stride[1],
                    std::nearbyint(std::clamp(v[d] * inv, -127.0f, 127.0f)));
            continue;
        }
        int exponent = 0;
        const float fraction = std::frexp(am * (1.0f / 448.0f), &exponent);
        const float sc = std::ldexp(1.0f, exponent - (fraction == 0.5f));
        stt(&s, r * s.stride[0], sc);
        for (int64_t d = 0; d < n; ++d)
            stt(&q, r * q.stride[0] + d * q.stride[1], std::clamp(v[d] / sc, -448.0f, 448.0f));
    }
    return RAD_OK;
}

AVX_KERNEL(dsa_query) { return query_impl(a, false); }
AVX_KERNEL(dsa_query_i8) { return query_impl(a, true); }

AVX_KERNEL(dsa_score) {
    if (!a || !a->t || a->n_t < 9) return RAD_E_INVAL;
    RadTensor q = a->t[0], qs = a->t[1];
    const auto& g = a->t[2];
    RadTensor k = a->t[3], ks = a->t[4];
    const bool packed = k.dtype == RAD_U8;
    if (packed) {
        if (ks.data || k.rank != 4 || k.shape[1] != 1 || k.shape[2] != 4 || k.shape[3] != 34 ||
            k.stride[3] != 1 || k.stride[2] != 34 || k.stride[0] < 136 || k.stride[0] % 4 ||
            ((uintptr_t)k.data & 3))
            return RAD_E_SHAPE;
        ks = {};
        ks.data = k.data ? (uint8_t*)k.data + 128 : nullptr;
        ks.dtype = RAD_F32;
        ks.rank = 1;
        ks.shape[0] = k.shape[0];
        ks.stride[0] = k.stride[0] / 4;
        k.dtype = RAD_F8E4M3;
        k.rank = 2;
        k.shape[1] = 128;
        k.stride[1] = 1;
    }
    const auto &bt = a->t[5], &cu = a->t[6], &nc = a->t[7], &out = a->t[8];
    const RadTensor* cu_part = rad_arg_in(a, 9);
    const int64_t n = p_int(a, "n", 0), h = p_int(a, "heads", 0);
    const int64_t part = p_int(a, "row_part", -1);
    if (h > 0 && q.rank == 2 && qs.rank == 2 && qs.shape[1] == 1 && g.rank == 2 &&
        q.shape[0] == g.shape[0] * h && qs.shape[0] == q.shape[0]) {
        q.rank = 3;
        q.shape[0] = g.shape[0];
        q.shape[2] = q.shape[1];
        q.shape[1] = h;
        q.stride[2] = q.stride[1];
        q.stride[1] = q.stride[0];
        q.stride[0] *= h;
        qs.shape[0] = g.shape[0];
        qs.shape[1] = h;
        qs.stride[1] = qs.stride[0];
        qs.stride[0] *= h;
    }
    if (n < 1 || h < 1 || h > 64 || q.rank != 3 || q.shape[0] < 1 || q.shape[1] != h ||
        q.shape[2] != n || qs.rank != 2 || g.rank != 2 || qs.shape[0] != q.shape[0] ||
        g.shape[0] != q.shape[0] || qs.shape[1] != h || g.shape[1] != h || k.rank != 2 ||
        k.shape[1] != n || ks.rank != 1 || ks.shape[0] != k.shape[0] || bt.rank != 2 ||
        cu.rank != 1 || nc.rank != 1 || cu.shape[0] != bt.shape[0] + 1 ||
        nc.shape[0] != bt.shape[0] || out.rank != 2 ||
        (part < 0 ? out.shape[0] != q.shape[0]
                  : out.shape[0] < 1 || q.shape[0] < (part + 1) * out.shape[0]) ||
        out.shape[1] > bt.shape[1])
        return RAD_E_SHAPE;
    if (cu_part && (part < 0 || cu_part->rank != 1 || cu_part->shape[0] != cu.shape[0]))
        return part < 0 ? RAD_E_INVAL : RAD_E_SHAPE;
    if (cu_part && cu_part->dtype != RAD_I32) return RAD_E_DTYPE;
    if (q.dtype != RAD_F8E4M3 || k.dtype != RAD_F8E4M3 || qs.dtype != RAD_F32 ||
        ks.dtype != RAD_F32 || g.dtype != RAD_F32 || bt.dtype != RAD_I32 || cu.dtype != RAD_I32 ||
        nc.dtype != RAD_I32 || out.dtype != RAD_F32)
        return RAD_E_DTYPE;
    for (int i = 0; i < 9; ++i)
        if (!(packed && i == 4) && !a->t[i].data) return RAD_E_INVAL;
    const float norm = 1.0f / std::sqrt((float)(h * n));
    /* A part scores out's rows from step row part * rows; the query operands span the step. */
    const int64_t row0 = part > 0 ? part * out.shape[0] : 0;
    if (cu_part)
        for (int64_t s = 0; s < cu.shape[0]; ++s)
            st_int_dt(RAD_I32, cu_part->data, s * cu_part->stride[0],
                ld_int_dt(cu.dtype, cu.data, s * cu.stride[0]) - row0);
    const bool q_dense = q.stride[2] == 1, k_dense = k.stride[1] == 1;
    AVX_PARALLEL_FOR_IF(out.shape[0] * out.shape[1] * h * n >= AVX_PAR_MIN)
    for (int64_t o = 0; o < out.shape[0]; ++o) {
        const int64_t r = row0 + o;
        int64_t seq = -1;
        for (int64_t s = 0; s < bt.shape[0]; ++s)
            if (r >= ld_int_dt(cu.dtype, cu.data, s * cu.stride[0]) &&
                r < ld_int_dt(cu.dtype, cu.data, (s + 1) * cu.stride[0])) {
                seq = s;
                break;
            }
        const int64_t live = seq >= 0 ? ld_int_dt(nc.dtype, nc.data, seq * nc.stride[0]) : 0;
        float* const ws = scratch_f32((size_t)(h * n + h + n + 16));
        float* const qf = ws;
        float* const qsg = qf + h * n;
        float* const kf = qsg + h;
        if (seq >= 0 && live > 0) {
            for (int64_t head = 0; head < h; ++head) {
                const int64_t qb = r * q.stride[0] + head * q.stride[1];
                if (q_dense)
                    cvt_fp8e4m3_to_f32((const uint8_t*)q.data + qb, qf + head * n, n);
                else
                    for (int64_t d = 0; d < n; ++d) qf[head * n + d] = ldt(&q, qb + d * q.stride[2]);
                qsg[head] = ldt(&qs, r * qs.stride[0] + head * qs.stride[1]) *
                            ldt(&g, r * g.stride[0] + head * g.stride[1]);
            }
        }
        for (int64_t b = 0; b < out.shape[1]; ++b) {
            const int64_t page =
                seq >= 0 && b < live
                    ? ld_int_dt(bt.dtype, bt.data, seq * bt.stride[0] + b * bt.stride[1])
                    : -1;
            float result = -INFINITY;
            if (page >= 0 && page < k.shape[0]) {
                const int64_t kb = page * k.stride[0];
                if (k_dense) cvt_fp8e4m3_to_f32((const uint8_t*)k.data + kb, kf, n);
                else for (int64_t d = 0; d < n; ++d) kf[d] = ldt(&k, kb + d * k.stride[1]);
                result = 0;
                for (int64_t head = 0; head < h; ++head) {
                    const float dot = dotf(qf + head * n, kf, n);
                    result += std::max(dot, 0.0f) * qsg[head];
                }
                result *= ldt(&ks, page * ks.stride[0]) * norm;
            }
            stt(&out, o * out.stride[0] + b * out.stride[1], result);
        }
    }
    return RAD_OK;
}

AVX_KERNEL(dsa_pool) {
    if (p_int(a, "block_size", 4) != 4) return RAD_E_SHAPE;
    if (!rad_args_have(a, 4)) return RAD_E_INVAL;
    const auto &kg = a->t[0], &ape = a->t[1], &q = a->t[2], &s = a->t[3];
    const int64_t n = p_int(a, "n", 0), ratio = p_int(a, "ratio", 0);
    const auto *page = rad_arg_in(a, 4), *cache = rad_arg_in(a, 5);
    if ((page != nullptr) != (cache != nullptr)) return RAD_E_INVAL;
    if (cache &&
        (n != 128 || ratio != 4 || page->dtype != RAD_I32 || page->rank != 1 ||
         page->shape[0] != q.shape[0] || page->stride[0] < 1 || cache->dtype != RAD_U8 ||
         cache->rank != 4 || cache->shape[0] < 1 || cache->shape[1] != 1 || cache->shape[2] != 4 ||
         cache->shape[3] != 34 || cache->stride[3] != 1 || cache->stride[2] != 34 ||
         cache->stride[0] < 136 || cache->stride[0] % 4 || ((uintptr_t)cache->data & 3)))
        return RAD_E_SHAPE;
    if (n < 1 || n > 256 || (n & (n - 1)) || ratio < 2 || ratio > 16 || kg.rank != 2 ||
        ape.rank != 2 || q.rank != 2 || s.rank != 2 || q.shape[0] < 1 ||
        kg.dtype != RAD_BF16 || ape.dtype != RAD_F32 ||
        q.dtype != RAD_F8E4M3 || s.dtype != RAD_F32 || kg.shape[0] != q.shape[0] * ratio ||
        kg.shape[1] != 2 * n || ape.shape[0] != ratio || ape.shape[1] != n || q.shape[1] != n ||
        s.shape[0] != q.shape[0] || s.shape[1] != 1)
        return RAD_E_SHAPE;
    AVX_PARALLEL_FOR_IF(q.shape[0] * n * ratio >= AVX_PAR_MIN)
    for (int64_t r = 0; r < q.shape[0]; ++r) {
        float x[256];
        for (int64_t d = 0; d < n; ++d) {
            float g[16], mx = -INFINITY;
            for (int64_t j = 0; j < ratio; ++j) {
                g[j] = ldt(&kg, (r * ratio + j) * kg.stride[0] + (n + d) * kg.stride[1]) +
                       ldt(&ape, j * ape.stride[0] + d * ape.stride[1]);
                mx = std::max(mx, g[j]);
            }
            float z = 0, den = 0;
            if (mx > -INFINITY) {
                for (int64_t j = 0; j < ratio; ++j) {
                    const float p = std::exp(g[j] - mx);
                    z += p * ldt(&kg, (r * ratio + j) * kg.stride[0] + d * kg.stride[1]);
                    den += p;
                }
            }
            x[d] = den > 0.0f ? rad_bf16_to_f32(rad_f32_to_bf16(z / den)) : 0.0f;
        }
        fwht_vec(x, n);
        float am = 1e-4f;
        const float norm = 1.0f / std::sqrt((float)n);
        for (int64_t d = 0; d < n; ++d) {
            x[d] = rad_bf16_to_f32(rad_f32_to_bf16(x[d] * norm));
            am = std::max(am, std::fabs(x[d]));
        }
        if (!std::isfinite(am)) am = 3.402823466e38f;
        int exponent = 0;
        const float fraction = std::frexp(am * (1.0f / 448.0f), &exponent);
        const float sc = std::ldexp(1.0f, exponent - (fraction == 0.5f));
        stt(&s, r * s.stride[0], sc);
        for (int64_t d = 0; d < n; ++d)
            stt(&q, r * q.stride[0] + d * q.stride[1], std::clamp(x[d] / sc, -448.0f, 448.0f));
    }
    /* Serial cache write so duplicate page ids are deterministic without a data race. */
    if (cache) {
        for (int64_t r = 0; r < q.shape[0]; ++r) {
            const int64_t p = ldi(page, r * page->stride[0]);
            if (p >= 0 && p < cache->shape[0]) {
                auto* dst = (uint8_t*)cache->data + p * cache->stride[0];
                for (int d = 0; d < 128; ++d)
                    dst[d] = ((uint8_t*)q.data)[r * q.stride[0] + d * q.stride[1]];
                const float sc = ldt(&s, r * s.stride[0]);
                std::memcpy(dst + 128, &sc, sizeof(sc));
            }
        }
    }
    return RAD_OK;
}
