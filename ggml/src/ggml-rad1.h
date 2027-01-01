#pragma once

// [TAG_RAD1_MX4] The builder and both backends accept the same bounded layout.
// Plane bytes are unsigned on the wire. I8 is only their storage type.
#include "ggml.h"
#include <string.h>

static inline bool ggml_rad1_matrix(const struct ggml_tensor * t, enum ggml_type type,
                                    int64_t cols, int64_t rows, size_t alignment) {
    return t && t->type == type && t->ne[0] == cols && t->ne[1] == rows &&
           ggml_is_matrix(t) && ggml_is_contiguous(t) &&
           t->view_offs % alignment == 0 && (uintptr_t) t->data % alignment == 0;
}

static inline bool ggml_rad1_mx4_inputs(const struct ggml_tensor * codes, const struct ggml_tensor * scales,
                                       const struct ggml_tensor * x) {
    if (!codes || !x) {
        return false;
    }
    const int64_t k = x->ne[0], n = codes->ne[1], batch = x->ne[1];
    return ((k == 768 && n == 4096) || (k == 4096 && n == 768)) && batch >= 1 && batch <= 16 &&
           ggml_rad1_matrix(codes,  GGML_TYPE_I8,  k/2,  n, 16) &&
           ggml_rad1_matrix(scales, GGML_TYPE_I8,  k/32, n, 1) &&
           ggml_rad1_matrix(x,      GGML_TYPE_F32, k, batch, 4);
}

static inline bool ggml_rad1_mx4_valid(const struct ggml_tensor * op) {
    return op->op == GGML_OP_RAD1_MX4_MUL_MAT && !op->view_src &&
           ggml_rad1_mx4_inputs(op->src[0], op->src[1], op->src[2]) &&
           ggml_rad1_matrix(op, GGML_TYPE_F32, op->src[0]->ne[1], op->src[2]->ne[1], 4);
}

// [TAG_RAD1_M5_ROUTE] A row of ten weights, IDs and 512 logits per token.
// Kernels load eight adjacent BF16 values and sixteen MXFP4 bytes at a time.
static inline bool ggml_rad1_m5_route_inputs(const struct ggml_tensor * x, const struct ggml_tensor * w,
                                            const struct ggml_tensor * bias) {
    return x && x->ne[1] >= 1 && x->ne[1] <= 8 &&
           ggml_rad1_matrix(x, GGML_TYPE_BF16, 3072, x->ne[1], 16) &&
           ggml_rad1_matrix(w, GGML_TYPE_BF16, 3072, 512, 16) &&
           ggml_rad1_matrix(bias, GGML_TYPE_F32, 512, 1, 4);
}

static inline bool ggml_rad1_m5_route_valid(const struct ggml_tensor * op) {
    return op && op->op == GGML_OP_RAD1_M5_ROUTE && !op->view_src &&
           ggml_rad1_m5_route_inputs(op->src[0], op->src[1], op->src[2]) &&
           ggml_rad1_matrix(op, GGML_TYPE_F32, 532*op->src[0]->ne[1], 1, 4);
}

static inline bool ggml_rad1_bank(const struct ggml_tensor * t, enum ggml_type type,
                                  int64_t cols, int64_t rows, int64_t slots, size_t alignment) {
    return t && t->type == type && t->ne[0] == cols && t->ne[1] == rows &&
           t->ne[2] == slots && t->ne[3] == 1 && ggml_is_contiguous(t) &&
           t->view_offs % alignment == 0 && (uintptr_t) t->data % alignment == 0;
}

static inline bool ggml_rad1_mx4_id_inputs(const struct ggml_tensor * codes, const struct ggml_tensor * scales,
                                          const struct ggml_tensor * x, const struct ggml_tensor * ids,
                                          const struct ggml_tensor * mapping) {
    if (!codes || !x) {
        return false;
    }
    const int64_t k = x->ne[0], n = codes->ne[1], batch = x->ne[1], count = codes->ne[2];
    return ((k == 768 && n == 4096) || (k == 4096 && n == 768)) && batch >= 1 && batch <= 8 &&
           count >= 1 && count <= 512 &&
           ggml_rad1_bank(codes, GGML_TYPE_I8, k/2, n, count, 16) &&
           ggml_rad1_bank(scales, GGML_TYPE_I8, k/32, n, count, 1) &&
           ggml_rad1_bank(x, GGML_TYPE_F32, k, batch, k == 768 ? 1 : 10, 4) &&
           ggml_rad1_matrix(ids, GGML_TYPE_F32, 10, batch, 4) &&
           ggml_rad1_matrix(mapping, GGML_TYPE_I32, 512, 1, 4);
}

static inline bool ggml_rad1_mx4_id_valid(const struct ggml_tensor * op) {
    return op && op->op == GGML_OP_RAD1_MX4_MUL_MAT_ID && !op->view_src &&
           ggml_rad1_mx4_id_inputs(op->src[0], op->src[1], op->src[2], op->src[3], op->src[4]) &&
           ggml_rad1_bank(op, GGML_TYPE_F32, op->src[0]->ne[1], op->src[2]->ne[1], 10, 4);
}

// [TAG_RAD1_M5_GATHER] Both nodes read the route weights as src[0].
// The first folds slots 0..7, the second continues from src[3] with slots 8,9.
static inline bool ggml_rad1_m5_weights(const struct ggml_tensor * w) {
    return w && w->ne[1] >= 1 && w->ne[1] <= 16 &&
           ggml_rad1_matrix(w, GGML_TYPE_F32, 10, w->ne[1], 4);
}

static inline bool ggml_rad1_m5_gather_valid(const struct ggml_tensor * op) {
    if (!op || op->op != GGML_OP_RAD1_M5_GATHER || op->view_src || !ggml_rad1_m5_weights(op->src[0])) {
        return false;
    }
    const int first = op->op_params[0];
    const int64_t batch = op->src[0]->ne[1];
    if ((first != 0 && first != 8) || !ggml_rad1_matrix(op, GGML_TYPE_F32, 768, batch, 4)) {
        return false;
    }
    const int last = first == 0 ? 8 : 3;
    for (int j = 1; j <= last; ++j) {
        if (!ggml_rad1_matrix(op->src[j], GGML_TYPE_F32, 768, batch, 4)) {
            return false;
        }
    }
    for (int j = last + 1; j < GGML_MAX_SRC; ++j) {
        if (op->src[j]) {
            return false;
        }
    }
    return true;
}

#ifdef __cplusplus
// [TAG_RAD1_MX4] Adapted from tests/rad1-mistral5-{blocks.cpp,device.h} and
// Radiance 9de96b5f libhalo/halo_moe_mxfp4.hip (Apache-2.0).
// Copyright 2026 Deadcode and the radiance contributors.
// Keep the E4M3FN ties and power-of-two scale identical on host and device.
namespace ggml_rad1 {
#if defined(__HIP_DEVICE_COMPILE__)
#define RAD1_INLINE static __device__ __forceinline__
#else
#define RAD1_INLINE static inline
#endif

RAD1_INLINE uint32_t bits(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __float_as_uint(x);
#else
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    return u;
#endif
}

RAD1_INLINE float from_bits(uint32_t u) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __uint_as_float(u);
#else
    float x;
    memcpy(&x, &u, sizeof(x));
    return x;
#endif
}

RAD1_INLINE float activation_scale(float peak) {
    if (peak == 0) {
        return 1.0f;
    }
    const uint32_t e = (bits(peak*(1.0f/448.0f)) + 0x7fffffu) & 0x7f800000u;
    return from_bits(e < 0x00800000u ? 0x00800000u : e > 0x7f000000u ? 0x7f000000u : e);
}

// Quantize and immediately decode. The dot uses exact E4M3 x E2M1 products.
RAD1_INLINE float activation(float value, float scale) {
    if ((bits(value) & 0x7fffffffu) >= 0x7f800000u) {
        return from_bits(0x7fc00000u);
    }
    // Reciprocal of a normal power of two, including 1/2^127.
    const uint32_t b = bits(scale);
    const float inv = from_bits(b == 0x7f000000u ? 0x00400000u : 0x7f000000u - b);
    const uint32_t u = bits(value * inv);
    const uint32_t a = u & 0x7fffffffu;
    const int exp = int(a >> 23) - 127;
    if (a >= 0x43e00000u) {
        return u >> 31 ? -448.0f : 448.0f;
    }
    if (exp < -10) {
        return from_bits(u & 0x80000000u);
    }
    const int shift = 20 + (exp < -6 ? -6-exp : 0);
    const uint32_t m = (a & 0x7fffffu) | (exp < -6 ? 0x800000u : 0u);
    const uint32_t r = (m + ((1u << (shift-1))-1u) + ((m >> shift) & 1u)) >> shift;
    const uint32_t q = (exp < -6 ? 0 : (exp+7)*8) + r;
    const uint32_t e = q >> 3;
    const float x = from_bits((e ? e+120 : 121) << 23) * (float(q & 7)*0.125f + (e ? 1.0f : 0.0f));
    return u >> 31 ? -x : x;
}

RAD1_INLINE float weight_scale(uint8_t e) {
    return from_bits(e == 255 ? 0x7fc00000u : e ? uint32_t(e) << 23 : 0x00400000u);
}

// Reject NaN and infinity before conversion, then check both levels
// of indirection before any access to a potentially sparse expert bank.
RAD1_INLINE int resident(float id, const int32_t * mapping, int count) {
    if ((bits(id) & 0x7fffffffu) >= 0x7f800000u || id < 0 || id >= 512 || float(int(id)) != id) {
        return -1;
    }
    const int p = mapping[int(id)];
    return (p >= 0 && p < count) ? p : -1;
}

#undef RAD1_INLINE
} // namespace ggml_rad1
#endif
