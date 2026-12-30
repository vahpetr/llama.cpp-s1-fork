/* ref_sdsa.cpp -- NemoChonk's sparse attention (`*` layers): the plain power-of-two FP8 quantiser its
 * lightning indexer applies to q and k, the 528-byte FP8 K|V row its core cache holds, and the
 * sparse MQA attention over per-query-row token slots with distinct K and V.
 *
 *   dsa_quant        pow2-scaled E4M3 codes + f32 scale per n-wide row (no transform)
 *   kv_store_fp8ds   K and V into the FP8 row [K e4m3 | V e4m3 | one f32 scale per 128]
 *   mqa_attn_sparse  multi-query attention (one K/V head) over each row's selected slots
 *
 * The indexer's scoring and selection are ERNIE-5.5's ops (ref_ernie_dsa.cpp): dsa_token_score
 * at heads 4, window 0 is exactly Σ_h w·q_scale/sqrt(4·128) · relu(q_fp8·k_fp8 · k_scale), and
 * dsa_token_select at window 0 is the causal top-k of the spec (attention.md §4.3-4.4). What is
 * new here is the arithmetic those ops do not have; the spec it implements is
 * nemochonk-ref/spec/attention.md (§ numbers below refer to it).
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

constexpr float kE4m3Max = 448.0f;
constexpr int64_t kFp8Group = 128;

/* The smallest power of two >= x (x >= 0, finite), from its bits: (u + 0x7FFFFF) & 0x7F800000
 * (§4.2, §7 ceil_pow2). Zero stays zero; a subnormal rounds up to 2^-126. Not frexp: the bit form
 * is what the reference kernels compute, and it is the one torch's view trick reproduces. */
inline float ceil_pow2_bits(float x) {
    if (!(x > 0.0f) || !std::isfinite(x)) return x;
    uint32_t u;
    std::memcpy(&u, &x, 4);
    u = (u + 0x7FFFFFu) & 0x7F800000u;
    float r;
    std::memcpy(&r, &u, 4);
    return r;
}

/* One group's scale and its inverse: ceil_pow2(max(amax, floor) / 448), inv 0 for a zero scale
 * (an all-zero group with a zero floor codes to zeros, §4.2 / §5.1). The quotient, not
 * amax * (1/448): the two differ when amax/448 is a power of two. */
inline float group_scale(float amax, float floor_amax, float* inv) {
    const float s = ceil_pow2_bits(std::max(amax, floor_amax) / kE4m3Max);
    float iv = (s > 0.0f && std::isfinite(s)) ? 1.0f / s : 0.0f;
    if (!std::isfinite(iv)) iv = 0.0f;
    *inv = iv;
    return s;
}

inline uint8_t code_e4m3(float x, float inv) {
    const float v = x * inv;
    return f32_to_fp8e4m3(std::isnan(v) ? v : std::clamp(v, -kE4m3Max, kE4m3Max));
}

bool is_fdt(uint32_t dt) { return dt == RAD_F32 || dt == RAD_BF16 || dt == RAD_F16; }

/* [M, heads, dim] or packed [M, heads * dim] with a row stride of at least heads * dim (a column
 * view of a fused q|k|v row), unit innermost stride. */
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

/* A rank-2 operand read as rows of `n`: either [R, n], or [rows, k * n] whose k pieces are the
 * logical rows (the indexer's [T, heads * 128] query read as [T * heads, 128]). The innermost
 * stride is 1 in both. Returns the logical row count, 0 when the shape fits neither. */
struct RowsOf {
    int64_t rows = 0, per = 1, rs = 0, piece = 0;
    int64_t off(int64_t i) const { return (i / per) * rs + (i % per) * piece; }
};
RowsOf rows_of_n(const RadTensor& t, int64_t n) {
    RowsOf r;
    if (t.rank == 3 && t.shape[0] >= 1 && t.shape[1] == 1 && t.shape[2] == n &&
        t.stride[2] == 1 && t.stride[0] >= n) {
        r.per = 1;
        r.rows = t.shape[0];
        r.rs = t.stride[0];
        r.piece = n;
        return r;
    }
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
/* Rows of x (bf16) to E4M3 codes with one f32 power-of-two scale a row (§4.2): the indexer query at
 * one scale per (token, head) over its 128 values, the indexer key at one per token. No Hadamard,
 * unlike dsa_query; amax floored at `floor` (default 0, the checkpoint's config: absent
 * `fp8_indexer_{q,k}_amax_floor` read as 0.0, §4 preamble), not dsa_query's 1e-4. */
int ref_dsa_quant(const RadArgs* a, RadStream) {
    if (!have(a, 3)) return RAD_E_INVAL;
    const RadTensor &x = a->t[0], &q = a->t[1], &s = a->t[2];
    const int64_t n = p_int(a, "n", 0);
    const float floor_amax = p_f32(a, "floor", 0.0f);
    if (n < 1 || n > 4096 || !std::isfinite(floor_amax) || floor_amax < 0.0f) return RAD_E_SHAPE;
    if (x.dtype != RAD_BF16 || q.dtype != RAD_F8E4M3 || s.dtype != RAD_F32) return RAD_E_DTYPE;
    const RowsOf xr = rows_of_n(x, n), qr = rows_of_n(q, n), sr = rows_of_n(s, 1);
    if (xr.rows < 1 || qr.rows < xr.rows || sr.rows < xr.rows) return RAD_E_SHAPE;
    const int64_t M = std::min<int64_t>(xr.rows, p_int(a, "M", xr.rows));
    if (M < 1) return RAD_E_SHAPE;
    REF_PAR_FOR(M * n)
    for (int64_t r = 0; r < M; ++r) {
        const int64_t xb = xr.off(r), qb = qr.off(r);
        float amax = 0.0f;
        for (int64_t d = 0; d < n; ++d) amax = std::max(amax, std::fabs(ldt(&x, xb + d)));
        float inv = 0.0f;
        const float sc = group_scale(amax, floor_amax, &inv);
        stt(&s, sr.off(r), sc);
        for (int64_t d = 0; d < n; ++d)
            ((uint8_t*)q.data)[qb + d] = code_e4m3(ldt(&x, xb + d), inv);
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ kv_store_fp8ds */
/* The core K/V row of §5.1, for head_dim D a multiple of 128: bytes [0, D) K codes, [D, 2D) V
 * codes, then 2D/128 f32 scales (K's groups, then V's). At D 256 that is 528 bytes:
 * K0 K1 V0 V1 | sK0 sK1 sV0 sV1. Each 128-wide group at its own power-of-two scale with the scale
 * floor 0 (`fp8_kv_cache_scale_floor` absent), codes clamp(x * inv) rounded to nearest even. A
 * negative slot is padding and writes nothing. */
int ref_kv_store_fp8ds(const RadArgs* a, RadStream) {
    if (!have(a, 4)) return RAD_E_INVAL;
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
    for (int64_t t = 0; t < M; ++t) {
        const int64_t sl = ld_int(sm.dtype, sm.data, offlin(&sm, t));
        if (sl >= slots) return RAD_E_SHAPE;
    }
    REF_PAR_FOR(M * 2 * D)
    for (int64_t t = 0; t < M; ++t) {
        const int64_t sl = ld_int(sm.dtype, sm.data, offlin(&sm, t));
        if (sl < 0) continue;
        uint8_t* dst = (uint8_t*)kv.data + (sl / bs) * kv.stride[0] + (sl % bs) * kv.stride[2];
        for (int64_t g = 0; g < groups; ++g) {
            const bool is_v = g >= groups / 2;
            const RadTensor& src = is_v ? v : k;
            const int64_t base = (is_v ? vr.off(t) : kr.off(t)) + (g % (groups / 2)) * kFp8Group;
            float amax = 0.0f;
            for (int64_t d = 0; d < kFp8Group; ++d)
                amax = std::max(amax, std::fabs(ldt(&src, base + d)));
            float inv = 0.0f;
            const float sc = group_scale(amax, 0.0f, &inv);
            std::memcpy(dst + 2 * D + 4 * g, &sc, 4);
            for (int64_t d = 0; d < kFp8Group; ++d)
                dst[g * kFp8Group + d] = code_e4m3(ldt(&src, base + d), inv);
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ mqa_attn_sparse */
/* Each query row r attends, in every head, to the length[r] slots slots[r, 0..) of a cache with one
 * K/V head: K at [0, D) of the row and V at [D, 2D) (kv_store's row at n_head_kv 1), or the FP8 row
 * of kv_store_fp8ds (`kv_dtype` fp8_ds). No position enters (NoPE, §3); causality and sparsity are
 * the slot list's. A negative or out-of-range slot is skipped, and a row with no live slot is
 * zero (§3, the Triton kernel's masking).
 *
 * The softmax follows §7's reference: f32 logits q·K̂ · scale, max subtraction, the denominator the
 * f32 sum of p, and the numerator Σ rd(p) · V̂ with rd the rounding to q's dtype -- bf16 in the
 * model, where the reference kernels round p to bf16 before the PV product (sparse_mqa_triton.py,
 * §7 "Precision points"); an f32 q keeps p exact, so an f32 run is the plain softmax. Their
 * tile-local maximum (64-key tiles, online rescaling) is replaced by the row's global maximum,
 * which §7 states as the reference form; the two differ only by the rounding of p relative to
 * different maxima. */
int ref_mqa_attn_sparse(const RadArgs* a, RadStream) {
    if (!a || !a->t || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor* q     = t_in(a, 0);
    const RadTensor* kv    = t_in(a, 1);
    const RadTensor* slots = t_in(a, 2);
    const RadTensor* len   = t_in(a, 3);
    const RadTensor* out   = t_in(a, 4);
    const RadTensor* oq    = t_in(a, 5);
    const RadTensor* os    = t_in(a, 6);
    if (!q || !kv || !slots || !len || !out) return RAD_E_INVAL;
    if ((oq != nullptr) != (os != nullptr)) return RAD_E_INVAL;

    const int64_t M_t   = q->rank >= 2 ? q->shape[0] : 0;
    const int64_t M     = std::min<int64_t>(M_t, p_int(a, "M", M_t));
    const int64_t heads = p_int(a, "heads", 0);
    const int64_t D     = p_int(a, "head_dim", 0);
    const int64_t bs    = p_int(a, "block_size", 0);
    const float   scale = p_f32(a, "scale", 0.0f);
    const char*   kvd   = p_str(a, "kv_dtype", nullptr);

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

    /* Element c of a row's K (c < D) or V (c >= D, as D + c'), dequantized: float(code) * scale is
     * exact for a power-of-two scale (§5.1 "Dequant"). */
    auto kv_at = [&](int64_t kb, int64_t c) -> float {
        if (!fp8) return ldt(kv, kb + c);
        const uint8_t* rp = (const uint8_t*)kv->data + kb;
        float s;
        std::memcpy(&s, rp + 2 * D + 4 * (c / kFp8Group), 4);
        return rad_fp8e4m3_to_f32(rp[c]) * s;
    };

    REF_PAR_REGION(M * heads * D * 64)
    {
        float* const acc = ws_get((size_t)D);
        REF_FOR
        for (int64_t rh = 0; rh < M * heads; ++rh) {
            const int64_t r = rh / heads, h = rh % heads;
            const int64_t qb = r * q_rs + h * q_hs, ob = r * o_rs + h * o_hs;
            const int64_t live = std::clamp<int64_t>(ld_int(RAD_I32, len->data, r * len->stride[0]),
                                                     0, max_sel);
            std::vector<int64_t> rows;
            std::vector<float>   logit;
            rows.reserve((size_t)live);
            logit.reserve((size_t)live);
            float mx = -std::numeric_limits<float>::infinity();
            for (int64_t k = 0; k < live; ++k) {
                const int64_t sl = ld_int(RAD_I32, slots->data,
                                          r * slots->stride[0] + k * slots->stride[1]);
                if (sl < 0 || sl >= max_slots) continue;
                const int64_t kb = (sl / bs) * kv_ps + (sl % bs) * kv_ts;
                float dot = 0.0f;
                for (int64_t c = 0; c < D; ++c) dot += ldt(q, qb + c) * kv_at(kb, c);
                const float l = dot * scale;
                mx = std::max(mx, l);
                rows.push_back(kb);
                logit.push_back(l);
            }
            if (rows.empty()) {
                for (int64_t c = 0; c < D; ++c) stt(out, ob + c, 0.0f);
            } else {
                float den = 0.0f;
                for (int64_t c = 0; c < D; ++c) acc[c] = 0.0f;
                for (size_t i = 0; i < rows.size(); ++i) {
                    const float p = logit[i] == -std::numeric_limits<float>::infinity()
                                        ? 0.0f
                                        : ref_exp(logit[i] - mx);
                    den += p;
                    const float pb = round_dt(q->dtype, p);
                    for (int64_t c = 0; c < D; ++c) acc[c] += pb * kv_at(rows[i], D + c);
                }
                const float inv = den == 0.0f ? 0.0f : 1.0f / den;
                for (int64_t c = 0; c < D; ++c) stt(out, ob + c, acc[c] * inv);
            }
            if (oq) {
                const int64_t ngrp = D / qgroup;
                const int64_t oqb = r * oq_rs + h * D;
                const int64_t osb = r * os_rs + h * ngrp;
                float hbuf[256];
                for (int64_t gi = 0; gi < ngrp; ++gi) {
                    for (int64_t i = 0; i < qgroup; ++i) hbuf[i] = ldt(out, ob + gi * qgroup + i);
                    for (int64_t b = 0; b < qgroup; b += 128) fwht(hbuf + b, 128);
                    const float sc = q8_group([&](int64_t i) { return hbuf[i]; }, qgroup, 127.0f, oq,
                                              oqb + gi * qgroup, 1);
                    stt(os, osb + gi, sc);
                }
            }
        }
    }
    return RAD_OK;
}
