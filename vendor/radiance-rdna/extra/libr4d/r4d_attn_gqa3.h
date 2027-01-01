/* r4d_attn_gqa3.h -- head_dim 128, gqa 3 paged attention entry points.
 * Kept out of r4d.h so adding gqa3 does not recompile libr4d's other HIP units. */
#pragma once

#include <cstdint>

#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#include "r4d.h"
#include "r4d_attn_args.h"
extern "C" long r4d_attn_decode_h128_gqa3_scratch_bytes(const R4DArgs* a);
extern "C" int  r4d_attn_decode_h128_gqa3_i8kv(const R4DArgs* a, hipStream_t s);
extern "C" int  r4d_attn_decode_h128_gqa3_bf16kv(const R4DArgs* a, hipStream_t s);
#endif

extern "C" int     r4d_rad_attn_prefill_h128_gqa3_i8(const RadArgs* a, RadStream s);
extern "C" int     r4d_rad_attn_prefill_h128_gqa3_bf16(const RadArgs* a, RadStream s);
extern "C" int64_t r4d_rad_attn_decode_h128_gqa3_scratch(const RadArgs* a);
extern "C" int64_t r4d_rad_attn_decode_h128_gqa3_i8_scratch(const RadArgs* a);
extern "C" int     r4d_rad_attn_decode_h128_gqa3_i8(const RadArgs* a, RadStream s);
extern "C" int     r4d_rad_attn_decode_h128_gqa3_bf16(const RadArgs* a, RadStream s);
