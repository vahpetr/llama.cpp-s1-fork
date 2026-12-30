/* avx_planes.h -- libavx's reading of joined weight operands, backed by abi/rad_host_planes.h. */
#ifndef RAD_AVX_PLANES_H
#define RAD_AVX_PLANES_H

#include "rad_host_planes.h"

namespace avxp {

using namespace rad_host_planes;

static inline int avx_layout_gemm_q(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                                    const int* sel, const RadTensor* planes, int n,
                                    RadLayout* out) {
    /* libref serves M2XFP4 (ref_m2xfp4.cpp); refusing it here passes the op on to it. */
    if (enc && rad_enc_is(enc, "m2xfp4")) return RAD_E_DTYPE;
    return host_layout_gemm_q(p, n_p, operand, enc, sel, planes, n, out);
}

}  /* namespace avxp */

#ifdef AVX_LEVEL
/* The per-level decoders (avx_planes.cpp). */
namespace avx {
inline namespace AVX_SUFFIX {

void decode_scaled(uint32_t dt, const uint8_t* src, float s, float* dst, int64_t n);
void decode_zp(const uint8_t* row, int bits, int64_t k0, int64_t n, int32_t z, float s,
               float* dst);
void scaled_row(const avxp::ScaledRows& sr, int64_t r, int64_t K, float* dst);

}  /* inline namespace AVX_SUFFIX */
}  /* namespace avx */
#endif

#endif /* RAD_AVX_PLANES_H */
