/* r3d_qk_norm_rope.hip -- qk_norm_rope, one thread block per (token, head).
 *
 * The body is libgeneric's neox path (gen_encoder_bf16.hip, qk_norm_rope_kernel<0>) with the
 * grid's second axis naming the head instead of walking the token's heads inside one 256-thread
 * block. Every per-head reduction is still over the same 32 lanes in the same order, and each
 * lane still holds elements lane, lane+32, ... and both halves of every rotary pair, so the
 * bytes are identical: only the schedule changes.
 */

#include "r3d.h"
#include "r3d_args.h"
#include "r3d_common.h"
#include "r3d_launch.h"

#include <cmath>
#include <cstdint>
#include <cstring>

constexpr int kHeadThreads = 32;
constexpr int kHeadMaxHalf = 512;   /* rotary pairs a head */
constexpr int kHeadMaxE    = 32;    /* elements a lane: head_dim up to 1024 */

__global__ __launch_bounds__(kHeadThreads)
void r3d_qk_norm_rope_head_kernel(
    uint16_t* __restrict__ qkv, const void* __restrict__ pos, const void* __restrict__ qw,
    const void* __restrict__ kw, uint32_t head_dim, uint32_t n_head, uint32_t n_head_kv,
    uint32_t rot, int v_norm, float theta, float eps, float rscale, float wadd, uint32_t ld,
    int w_f32, int pos_f32) {
  __shared__ float cs_s[kHeadMaxHalf], sn_s[kHeadMaxHalf];
  const uint32_t m = blockIdx.x, hh = blockIdx.y;
  const uint32_t n_rope = n_head + n_head_kv;
  const uint32_t half = rot / 2;
  uint16_t* row = qkv + (size_t)m * ld;
  const float div = rscale != 0.0f ? rscale : 1.0f;

  const float p = pos_f32 ? ((const float*)pos)[m] : (float)((const int*)pos)[m];
  const float pd = p / div;
  for (uint32_t i = threadIdx.x; i < half; i += kHeadThreads) {
    const float inv = 1.0f / powf(theta, (float)(2 * i) / (float)rot);
    sincosf(pd * inv, &sn_s[i], &cs_s[i]);
  }
  __syncthreads();

  const uint32_t lane = threadIdx.x & 31;
  const int E = (int)(head_dim / 32);
  auto at = [&](int j) -> uint32_t {
    return lane + 32u * (uint32_t)j;
  };
  uint16_t* h = row + hh * head_dim;
  float x[kHeadMaxE];
  float ss = 0.0f;
  #pragma unroll
  for (int j = 0; j < kHeadMaxE; ++j)
    if (j < E) { x[j] = bf16_to_f32(h[at(j)]); ss += x[j] * x[j]; }
  ss = wave_sum(ss);
  const float sc = 1.0f / sqrtf(ss / (float)head_dim + eps);
  const bool is_v = hh >= n_rope;
  const void* w = hh < n_head ? qw : kw;
  #pragma unroll
  for (int j = 0; j < kHeadMaxE; ++j)
    if (j < E) {
      const float g = is_v ? 1.0f
                           : (w ? (w_f32 ? ((const float*)w)[at(j)]
                                          : bf16_to_f32(((const uint16_t*)w)[at(j)])) + wadd
                                : 1.0f);
      x[j] = bf16_to_f32(f32_to_bf16(x[j] * sc * g));
    }
  if (!is_v) {
    const int hj = (int)(half / 32);
    #pragma unroll
    for (int j = 0; j < kHeadMaxE / 2; ++j)
      if (j < hj) {
        const uint32_t i = lane + 32u * (uint32_t)j;
        const float x0 = x[j], x1 = x[j + hj];
        x[j]      = x0 * cs_s[i] - x1 * sn_s[i];
        x[j + hj] = x0 * sn_s[i] + x1 * cs_s[i];
      }
  }
  #pragma unroll
  for (int j = 0; j < kHeadMaxE; ++j)
    if (j < E) h[at(j)] = f32_to_bf16(x[j]);
}

/* The row's constraint admits only mode "neox", head_dim a multiple of 32 up to 1024, and a
 * rotary_dim that is a multiple of 64 up to 1024 (rotary_dim / 2 a multiple of 32). Anything
 * else is libgeneric's. This shim re-checks the properties a constraint cannot state, and refuses
 * a geometry it cannot serve rather than launching a wrong kernel. */
extern "C" int r3d_rad_qk_norm_rope(const RadArgs* args, RadStream stream) {
  const RadTensor* qkv = r3d_opt(args, 0);
  const RadTensor* pos = r3d_opt(args, 1);
  const RadTensor* qw  = r3d_opt(args, 2);
  const RadTensor* kw  = r3d_opt(args, 3);
  if (!r3d_has(qkv) || !r3d_has(pos)) return R3D_NO(RAD_E_INVAL);

  const char* mode = r3d_gets(args, "mode");
  if (mode && std::strcmp(mode, "neox")) return R3D_NO(RAD_E_UNSUPPORTED);
  const long long hd  = r3d_geti_or(args, "head_dim", 0);
  const long long nh  = r3d_geti_or(args, "n_head", 0);
  const long long nkv = r3d_geti_or(args, "n_head_kv", 0);
  const long long rot = r3d_geti_or(args, "rotary_dim", hd);
  const long long vn  = r3d_geti_or(args, "v_norm", 0);
  if (hd <= 0 || nh <= 0 || nkv <= 0 || rot <= 0 || rot > hd || (rot & 1))
    return R3D_NO(RAD_E_SHAPE);
  if (hd > 1024 || hd % 32 || (rot / 2) % 32) return R3D_NO(RAD_E_SHAPE);
  if (qkv->dtype != RAD_BF16 || !r3d_contig(qkv)) return R3D_NO(RAD_E_DTYPE);
  if (!r3d_contig(pos) || (pos->dtype != RAD_I32 && pos->dtype != RAD_F32))
    return R3D_NO(RAD_E_DTYPE);
  if (pos->rank != 1 &&
      !(pos->rank == 2 && (pos->shape[0] == 1 || pos->shape[1] == 1)))
    return R3D_NO(RAD_E_SHAPE);

  const bool hq = r3d_has(qw), hk = r3d_has(kw);
  const RadTensor* w0 = hq ? qw : (hk ? kw : nullptr);
  if (hq || hk) {
    if ((hq && !r3d_contig(qw)) || (hk && !r3d_contig(kw))) return R3D_NO(RAD_E_STRIDE);
    if (hq && hk && qw->dtype != kw->dtype) return R3D_NO(RAD_E_DTYPE);
    if (w0->dtype != RAD_BF16 && w0->dtype != RAD_F32) return R3D_NO(RAD_E_DTYPE);
    if ((hq && r3d_numel(qw) < hd) || (hk && r3d_numel(kw) < hd))
      return R3D_NO(RAD_E_SHAPE);
  }
  const long long M = r3d_numel(pos);
  long long Mq = 0;
  const long long ld = r3d_rows_pitch(qkv, (nh + 2 * nkv) * hd, &Mq);
  if (M <= 0 || ld < 0 || Mq < M) return R3D_NO(RAD_E_SHAPE);

  const int w_f32 = (w0 && w0->dtype == RAD_F32) ? 1 : 0;
  const int pos_f32 = (pos->dtype == RAD_F32) ? 1 : 0;
  const unsigned n_norm = (unsigned)(nh + nkv + (vn ? nkv : 0));
  R3D_KLAUNCH(R3D_KNAME(r3d_qk_norm_rope_head_kernel), dim3((unsigned)M, n_norm),
              dim3(kHeadThreads), (hipStream_t)(uintptr_t)stream,
              (uint16_t*)r3d_wp(qkv), r3d_p(pos), r3d_p(qw), r3d_p(kw), (uint32_t)hd,
              (uint32_t)nh, (uint32_t)nkv, (uint32_t)rot, (int)vn,
              (float)r3d_getf(args, "theta", 10000.0), (float)r3d_getf(args, "eps", 1e-6),
              (float)r3d_getf(args, "scale", 1.0), (float)r3d_getf(args, "wadd", 0.0),
              (uint32_t)ld, w_f32, pos_f32);
  return hipGetLastError() == hipSuccess ? RAD_OK : R3D_NO(RAD_E_DEVICE);
}
