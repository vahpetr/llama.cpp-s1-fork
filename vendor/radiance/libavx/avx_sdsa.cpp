/* avx_sdsa.cpp -- NemoChonk's sparse attention ops, libref's answers (libref/ref_sdsa.cpp):
 *
 *   dsa_quant        power-of-two E4M3 rows, no transform (the indexer's q and k)
 *   kv_store_fp8ds   one K/V head into the FP8 row with a scale per 128
 *   mqa_attn_sparse  MQA over per-row token slots, distinct K and V, no positions
 *
 * The two quantisers keep libref's scalar order: their codes and scales are compared exactly. The
 * attention runs its q.K dot products and its p.V accumulation on this level's vectors; the
 * normaliser and the rounding of p follow libref's order, so only the dot products' summation
 * order differs. Every parallel region owns whole output rows (avx_common.h).
 */
#include "avx_vec.h"
#include "avx_common.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

using namespace avx;

#include "avx_had.h"

namespace {

constexpr float   kE4m3Max  = 448.0f;
constexpr int64_t kFp8Group = 128;

bool is_fdt(uint32_t dt) { return dt == RAD_F32 || dt == RAD_BF16 || dt == RAD_F16; }

/* libref's ceil_pow2_bits and group_scale (§4.2 of nemochonk-ref/spec/attention.md). */
inline float ceil_pow2_bits(float x) {
    if (std::isnan(x)) return x;
    uint32_t u;
    std::memcpy(&u, &x, 4);
    u = (u + 0x7FFFFFu) & 0x7F800000u;
    float r;
    std::memcpy(&r, &u, 4);
    return r;
}
inline float group_scale(float amax, float floor_amax, float* inv) {
    const float s = ceil_pow2_bits(std::max(amax, floor_amax) / kE4m3Max);
    *inv = s == 0.0f ? 0.0f : 1.0f / s;
    return s;
}
inline uint8_t code_e4m3(float x, float inv) {
    return rad_f32_to_fp8e4m3(std::clamp(x * inv, -kE4m3Max, kE4m3Max));
}

/* v rounded to dtype dt, as libref's round_dt. */
inline float round_to(uint32_t dt, float v) {
    if (dt == RAD_BF16) return rad_bf16_to_f32(rad_f32_to_bf16(v));
    if (dt == RAD_F16) return rad_f16_to_f32(rad_f32_to_f16(v));
    return v;
}

float vdot(const float* x, const float* y, int64_t n) {
    vf acc = vf_zero();
    int64_t i = 0;
    for (; i + VF_N <= n; i += VF_N) acc = vf_fma(vf_loadu(x + i), vf_loadu(y + i), acc);
    float s = vf_hsum(acc);
    for (; i < n; ++i) s += x[i] * y[i];
    return s;
}

void vaxpy(float* acc, float w, const float* v, int64_t n) {
    const vf vw = vf_set1(w);
    int64_t i = 0;
    for (; i + VF_N <= n; i += VF_N)
        vf_storeu(acc + i, vf_fma(vw, vf_loadu(v + i), vf_loadu(acc + i)));
    for (; i < n; ++i) acc[i] += w * v[i];
}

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

/* libref's RowsOf: [R, n], or [rows, k * n] read as k logical rows each. */
struct RowsOf {
    int64_t rows = 0, per = 1, rs = 0, piece = 0;
    int64_t off(int64_t i) const { return (i / per) * rs + (i % per) * piece; }
};
RowsOf rows_of_n(const RadTensor& t, int64_t n) {
    RowsOf r;
    if (t.rank != 2 || t.shape[0] < 1 || t.shape[1] < n || t.shape[1] % n || t.stride[1] != 1 ||
        t.stride[0] < t.shape[1])
        return r;
    r.per = t.shape[1] / n;
    r.rows = t.shape[0] * r.per;
    r.rs = t.stride[0];
    r.piece = n;
    return r;
}

}  // namespace

/* ------------------------------------------------------------------ dsa_quant */
AVX_KERNEL(dsa_quant) {
    if (!rad_args_have(a, 3)) return RAD_E_INVAL;
    const RadTensor &x = a->t[0], &q = a->t[1], &s = a->t[2];
    const int64_t n = p_int(a, "n", 0);
    const float floor_amax = p_f32(a, "floor", 0.0f);
    if (n < 1 || n > 4096 || !std::isfinite(floor_amax) || floor_amax < 0.0f) return RAD_E_SHAPE;
    if (x.dtype != RAD_BF16 || q.dtype != RAD_F8E4M3 || s.dtype != RAD_F32) return RAD_E_DTYPE;
    const RowsOf xr = rows_of_n(x, n), qr = rows_of_n(q, n), sr = rows_of_n(s, 1);
    if (xr.rows < 1 || qr.rows < xr.rows || sr.rows < xr.rows) return RAD_E_SHAPE;
    const int64_t M = std::min<int64_t>(xr.rows, p_int(a, "M", xr.rows));
    if (M < 1) return RAD_E_SHAPE;
    AVX_PARALLEL_FOR_IF(M * n >= AVX_PAR_MIN)
    for (int64_t r = 0; r < M; ++r) {
        float* v = scratch_f32((size_t)n);
        row_to_f32(RAD_BF16, (const uint16_t*)x.data + xr.off(r), v, n);
        float amax = 0.0f;
        for (int64_t d = 0; d < n; ++d) amax = std::max(amax, std::fabs(v[d]));
        float inv = 0.0f;
        ((float*)s.data)[sr.off(r)] = group_scale(amax, floor_amax, &inv);
        uint8_t* dst = (uint8_t*)q.data + qr.off(r);
        for (int64_t d = 0; d < n; ++d) dst[d] = code_e4m3(v[d], inv);
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ kv_store_fp8ds */
AVX_KERNEL(kv_store_fp8ds) {
    if (!rad_args_have(a, 4)) return RAD_E_INVAL;
    const RadTensor &k = a->t[0], &v = a->t[1], &sm = a->t[2], &kv = a->t[3];
    const int64_t D = p_int(a, "head_dim", 0), bs = p_int(a, "block_size", 0);
    if (D < kFp8Group || D % kFp8Group || bs < 1) return RAD_E_SHAPE;
    if (!is_fdt(k.dtype) || v.dtype != k.dtype) return RAD_E_DTYPE;
    if (kv.dtype != RAD_U8 || (sm.dtype != RAD_I32 && sm.dtype != RAD_I64)) return RAD_E_DTYPE;
    const int64_t groups = 2 * D / kFp8Group, row = 2 * D + 4 * groups;
    if (kv.rank != 4 || kv.shape[0] < 1 || kv.shape[1] != 1 || kv.shape[2] != bs ||
        kv.shape[3] < row || kv.stride[3] != 1 || kv.stride[2] < row ||
        kv.stride[0] < bs * kv.stride[2])
        return RAD_E_SHAPE;
    const int64_t M_t = numel(&sm);
    const int64_t M = std::min<int64_t>(M_t, p_int(a, "M", M_t));
    if (M < 1) return RAD_E_SHAPE;
    const RowsOf kr = rows_of_n(k, D), vr = rows_of_n(v, D);
    if (kr.rows < M || vr.rows < M) return RAD_E_SHAPE;
    const int64_t slots = kv.shape[0] * bs;
    for (int64_t t = 0; t < M; ++t)
        if (ldi(&sm, offlin(&sm, t)) >= slots) return RAD_E_SHAPE;
    AVX_PARALLEL_FOR_IF(M * 2 * D >= AVX_PAR_MIN)
    for (int64_t t = 0; t < M; ++t) {
        const int64_t sl = ldi(&sm, offlin(&sm, t));
        if (sl < 0) continue;
        uint8_t* dst = (uint8_t*)kv.data + (sl / bs) * kv.stride[0] + (sl % bs) * kv.stride[2];
        float* buf = scratch_f32((size_t)(2 * D));
        row_to_f32(k.dtype, byte_at(k.data, k.dtype, kr.off(t)), buf, D);
        row_to_f32(v.dtype, byte_at(v.data, v.dtype, vr.off(t)), buf + D, D);
        for (int64_t g = 0; g < groups; ++g) {
            const float* src = buf + g * kFp8Group;
            float amax = 0.0f;
            for (int64_t d = 0; d < kFp8Group; ++d) amax = std::max(amax, std::fabs(src[d]));
            float inv = 0.0f;
            const float sc = group_scale(amax, 0.0f, &inv);
            std::memcpy(dst + 2 * D + 4 * g, &sc, 4);
            for (int64_t d = 0; d < kFp8Group; ++d) dst[g * kFp8Group + d] = code_e4m3(src[d], inv);
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ mqa_attn_sparse */
AVX_KERNEL(mqa_attn_sparse) {
    if (!a || !a->t || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor* q     = rad_arg_in(a, 0);
    const RadTensor* kv    = rad_arg_in(a, 1);
    const RadTensor* slots = rad_arg_in(a, 2);
    const RadTensor* len   = rad_arg_in(a, 3);
    const RadTensor* out   = rad_arg_in(a, 4);
    const RadTensor* oq    = rad_arg_in(a, 5);
    const RadTensor* os    = rad_arg_in(a, 6);
    if (!q || !kv || !slots || !len || !out) return RAD_E_INVAL;
    if ((oq != nullptr) != (os != nullptr)) return RAD_E_INVAL;
    const int64_t M_t = q->rank >= 2 ? q->shape[0] : 0;
    const int64_t M = std::min<int64_t>(M_t, p_int(a, "M", M_t));
    const int64_t heads = p_int(a, "heads", 0), D = p_int(a, "head_dim", 0),
                  bs = p_int(a, "block_size", 0);
    const float scale = p_f32(a, "scale", 0.0f);
    const char* kvd = p_str(a, "kv_dtype", nullptr);
    if (!is_fdt(q->dtype) || out->dtype != q->dtype) return RAD_E_DTYPE;
    if (slots->dtype != RAD_I32 || len->dtype != RAD_I32) return RAD_E_DTYPE;
    bool fp8 = false;
    if (kvd && *kvd) {
        if (!std::strcmp(kvd, "fp8_ds")) {
            if (kv->dtype != RAD_U8) return RAD_E_DTYPE;
            fp8 = true;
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
    if (M < 1 || heads < 1 || D < 1 || bs < 1 || (fp8 && (D % kFp8Group))) return RAD_E_SHAPE;
    if (!std::isfinite(scale) || scale <= 0.0f) return RAD_E_INVAL;
    int64_t q_rs = 0, q_hs = 0, o_rs = 0, o_hs = 0, oq_rs = 0, os_rs = 0, qgroup = 0;
    if (!parse_head_mat(q, M, heads, D, &q_rs, &q_hs)) return RAD_E_SHAPE;
    if (!parse_head_mat(out, M, heads, D, &o_rs, &o_hs)) return RAD_E_SHAPE;
    if (oq) {
        if (oq->dtype != RAD_I8 || os->dtype != RAD_F32) return RAD_E_DTYPE;
        if (D % 128 != 0) return RAD_E_SHAPE;
        const int64_t qcols = heads * D;
        if (oq->rank == 2) {
            if (oq->shape[0] < M || oq->shape[1] != qcols || oq->stride[1] != 1 ||
                oq->stride[0] < qcols)
                return RAD_E_SHAPE;
            oq_rs = oq->stride[0];
        } else if (oq->rank == 3) {
            if (oq->shape[0] < M || oq->shape[1] != heads || oq->shape[2] != D ||
                oq->stride[2] != 1 || oq->stride[1] != D || oq->stride[0] < qcols)
                return RAD_E_SHAPE;
            oq_rs = oq->stride[0];
        } else {
            return RAD_E_SHAPE;
        }
        const int64_t sc128 = heads * (D / 128);
        const int64_t sc256 = (D % 256 == 0) ? heads * (D / 256) : -1;
        if (os->rank == 2) {
            if (os->shape[0] < M || os->stride[1] != 1 || os->stride[0] < os->shape[1])
                return RAD_E_SHAPE;
            if (os->shape[1] == sc128) qgroup = 128;
            else if (sc256 > 0 && os->shape[1] == sc256) qgroup = 256;
            else return RAD_E_SHAPE;
            os_rs = os->stride[0];
        } else if (os->rank == 3) {
            if (os->shape[0] < M || os->shape[1] != heads || os->stride[2] != 1)
                return RAD_E_SHAPE;
            if (os->shape[2] == D / 128) qgroup = 128;
            else if (sc256 > 0 && os->shape[2] == D / 256) qgroup = 256;
            else return RAD_E_SHAPE;
            const int64_t ngrp = D / qgroup;
            if (os->stride[1] != ngrp || os->stride[0] < heads * ngrp) return RAD_E_SHAPE;
            os_rs = os->stride[0];
        } else {
            return RAD_E_SHAPE;
        }
    }
    const int64_t groups = 2 * D / kFp8Group;
    const int64_t row = fp8 ? 2 * D + 4 * groups : 2 * D;
    if (kv->rank != 4 || kv->shape[0] < 1 || kv->shape[1] != 1 || kv->shape[2] != bs ||
        kv->shape[3] < row || kv->stride[3] != 1 || kv->stride[2] < row ||
        kv->stride[0] < bs * kv->stride[2])
        return RAD_E_SHAPE;
    if (slots->rank != 2 || slots->shape[0] < M || slots->shape[1] < 1 || slots->stride[1] < 1 ||
        slots->stride[0] < slots->shape[1] * slots->stride[1])
        return RAD_E_SHAPE;
    if (len->rank != 1 || len->shape[0] < M || len->stride[0] < 1) return RAD_E_SHAPE;
    const int64_t max_slots = kv->shape[0] * bs, max_sel = slots->shape[1];
    const int64_t kv_ps = kv->stride[0], kv_ts = kv->stride[2];

    /* Half `half` (0 = K, 1 = V) of the row at element offset kb, as f32 in `buf` (or in place for
     * an f32 cache). The FP8 row's codes times their group's scale is exact (§5.1). */
    auto half_f32 = [&](int64_t kb, int half, float* buf) -> const float* {
        if (!fp8) return row_f32_in(kv->dtype, byte_at(kv->data, kv->dtype, kb + half * D), buf, D);
        const uint8_t* rp = (const uint8_t*)kv->data + kb;
        row_to_f32(RAD_F8E4M3, rp + half * D, buf, D);
        for (int64_t g = 0; g < D / kFp8Group; ++g) {
            float s;
            std::memcpy(&s, rp + 2 * D + 4 * (half * (D / kFp8Group) + g), 4);
            const vf vs = vf_set1(s);
            float* p = buf + g * kFp8Group;
            int64_t i = 0;
            for (; i + VF_N <= kFp8Group; i += VF_N) vf_storeu(p + i, vf_mul(vf_loadu(p + i), vs));
            for (; i < kFp8Group; ++i) p[i] *= s;
        }
        return buf;
    };

    AVX_PARALLEL_FOR_IF(M * heads * D >= AVX_PAR_MIN / 64)
    for (int64_t rh = 0; rh < M * heads; ++rh) {
        const int64_t r = rh / heads, h = rh % heads;
        const int64_t ob = r * o_rs + h * o_hs;
        const int64_t live = std::clamp<int64_t>(
            ((const int32_t*)len->data)[r * len->stride[0]], 0, max_sel);
        float* qv = scratch_f32((size_t)(3 * D));
        float* kr = qv + D;
        float* acc = kr + D;
        for (int64_t c = 0; c < D; ++c) acc[c] = 0.0f;
        row_to_f32(q->dtype, byte_at(q->data, q->dtype, r * q_rs + h * q_hs), qv, D);
        std::vector<int64_t> rows;
        std::vector<float> logit;
        rows.reserve((size_t)live);
        logit.reserve((size_t)live);
        float mx = -std::numeric_limits<float>::infinity();
        for (int64_t k = 0; k < live; ++k) {
            const int64_t sl =
                ((const int32_t*)slots->data)[r * slots->stride[0] + k * slots->stride[1]];
            if (sl < 0 || sl >= max_slots) continue;
            const int64_t kb = (sl / bs) * kv_ps + (sl % bs) * kv_ts;
            const float l = vdot(qv, half_f32(kb, 0, kr), D) * scale;
            mx = std::max(mx, l);
            rows.push_back(kb);
            logit.push_back(l);
        }
        if (!rows.empty()) {
            float den = 0.0f;
            for (size_t i = 0; i < rows.size(); ++i) {
                const float p = logit[i] == -std::numeric_limits<float>::infinity()
                                    ? 0.0f
                                    : sc_exp(logit[i] - mx);
                den += p;
                vaxpy(acc, round_to(q->dtype, p), half_f32(rows[i], 1, kr), D);
            }
            const float inv = den == 0.0f ? 0.0f : 1.0f / den;
            for (int64_t c = 0; c < D; ++c) acc[c] *= inv;
        }
        row_from_f32(out->dtype, acc, (void*)byte_at(out->data, out->dtype, ob), D);
        if (oq) {
            row_to_f32(out->dtype, byte_at(out->data, out->dtype, ob), acc, D);
            fwht_row(acc, D, 128);
            const int64_t ngrp = D / qgroup;
            int8_t* qp = (int8_t*)oq->data + r * oq_rs + h * D;
            float*  sp = (float*)os->data + r * os_rs + h * ngrp;
            for (int64_t gi = 0; gi < ngrp; ++gi) {
                const float amax = row_amax(acc + gi * qgroup, qgroup);
                const float sc = amax > 0.0f ? amax * (1.0f / 127.0f) : 1.0f;
                cvt_scaled_f32_to_i8(acc + gi * qgroup, 1.0f / sc, qp + gi * qgroup, qgroup);
                sp[gi] = sc;
            }
        }
    }
    return RAD_OK;
}
