// r4d_gated_had_quant_i8.hip - r4d_gated_had_quant_i8: an elementwise gated product, then the block
// Hadamard, then the per-row int8 quantiser, in one pass.
//
// Two of the four rotated sites have this shape and differ by one multiply:
//
//   mode 0, down_proj's input      silu(a) * b  =  a * sigmoid(a) * b     (vLLM's silu_and_mul)
//   mode 1, o_proj's input         sigmoid(a) * b                        (Qwen3_5Attention does
//                                                                         attn_output * sigmoid(gate))
//   mode 2, SiTU (Inkling 2)       gcap*tanh(a/gcap)*sigmoid(a)*ucap*tanh(b/ucap), each cap optional
//                                  (0 = none); the sigmoid reads the raw gate. Caps with modes 0/1 are refused.
//
// so one kernel serves the MLP of all 64 layers and the attention output of the 16 full-attention
// ones. The 48 linear-attention layers reach out_proj through a gated RMSNorm instead.
//
// Mode 0 is the widest site and sets the rotation width. An intermediate of 17408 at TP=2 leaves
// 8704 = 2^9 * 17 per rank, so 512 is the largest power of two that tiles it (a rotation block
// cannot straddle a shard boundary). Between 128 and 512 the activation's quantisation error moves
// far less than the dominant weight error, so the width is chosen on cost.
//
// Gate and up arrive as two tensors, or as two halves of vLLM's fused gate_up with a row pitch of
// 2*K (`up` aliasing `gate + K`); the kernel takes pointers and strides either way.
//
// The transform is in registers (r4d_fwht.h), so this is one pass: read gate and up, multiply,
// rotate inside the wave, stage once for the row absmax.
//
// silu is computed in fp32: the product feeds a rotation that mixes 128 values, so a bf16 rounding
// error in one lands on all of them.
#include "gen_common.h"
#include "gen_fwht.h"
#include <hip/hip_bf16.h>
#include <cstdint>
#include <cstring>
#include <cmath>

template <int HAD, int MODE, int THR>
__global__ __launch_bounds__(THR) void gen_gated_had_quant_i8_kernel(
    const __hip_bfloat16* __restrict__ G, const __hip_bfloat16* __restrict__ U,
    signed char* __restrict__ Q, float* __restrict__ S,
    int K, long gstride, long ustride, float rnorm, float gcap, float ucap) {
  constexpr int VPL = HAD / 32, NW = THR / 32;
  extern __shared__ float lds[];
  float* red = lds + K;
  const int row = blockIdx.x;
  const __hip_bfloat16* g = G + (size_t)row * gstride;
  const __hip_bfloat16* u = U + (size_t)row * ustride;
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;

  float m = 0.f;
  for (int blk = wave; blk < K / HAD; blk += NW) {
    const int base = blk * HAD + lane * VPL;
    float v[VPL];
#pragma unroll
    for (int j = 0; j < VPL; j++) {
      const float xg = __bfloat162float(g[base + j]);
      const float xu = __bfloat162float(u[base + j]);
      if (MODE == 2) {
        /* SiTU: the gate capped by tanh and multiplied by the sigmoid of the raw gate, the up capped
         * by tanh; a cap of 0 leaves that side as it is. expf, not __expf: this is libref's oracle
         * arithmetic, and a rounded sigmoid moves codes at the rounding boundary. */
        const float sg = 1.f / (1.f + expf(-xg));
        const float ga = gcap > 0.f ? gcap * tanhf(xg / gcap) : xg;
        const float ua = ucap > 0.f ? ucap * tanhf(xu / ucap) : xu;
        v[j] = ga * sg * ua;
      } else {
        const float sg = 1.f / (1.f + __expf(-xg));
        v[j] = (MODE == 0 ? xg * sg : sg) * xu;
      }
    }
    gen_fwht_wave<HAD>(v, lane);
#pragma unroll
    for (int j = 0; j < VPL; j++) {
      lds[base + j] = v[j];
      m = fmaxf(m, fabsf(v[j]));
    }
  }
  m = gen_wave_max32(m);
  if (lane == 0) red[wave] = m;
  __syncthreads();
  m = red[0];
#pragma unroll
  for (int i = 1; i < NW; i++) m = fmaxf(m, red[i]);
  m = fmaxf(m, 1e-8f);
  const float inv = 127.f / m;
  if (threadIdx.x == 0) S[row] = m * rnorm / 127.f;

  signed char* q = Q + (size_t)row * K;
  for (int i = threadIdx.x; i < K; i += THR) {
    const int s = i >> 4, j = i & 15;
    const int sr = (s << 4) + 8 * ((j & 7) >> 2) + 4 * (j >> 3) + (j & 3);
    const int t = __float2int_rn(lds[sr] * inv);
    q[i] = (signed char)(t < -128 ? -128 : (t > 127 ? 127 : t));
  }
}

// The launch, as the plugin ABI's RadLaunchFn. See the note at the head of r4d_quant_act_i8.hip.
//
// A missing second operand is the packed gate_up form: one [M, 2n] tensor with `b` = `a + n`
// (vLLM's layout and what the MLP produces), so both row pitches are 2n. The row's dtype
// constraint guarantees bf16.
enum { GH_A = 0, GH_B, GH_Q, GH_S };

// act as libref spells it: "silu" (or "swish"), "sigmoid" or "situ" by name, or the integer `mode`
// (0, 1, 2) where the name is absent. Its own parser, not r4d_act_code: that one is shared with the
// other int8 gated ops, and widening it would hand them a SiTU they cannot run.
static int gh_act(const RadArgs* args) {
  if (const char* s = gen_gets(args, "act")) {
    if (!std::strcmp(s, "silu") || !std::strcmp(s, "swish")) return 0;
    if (!std::strcmp(s, "sigmoid")) return 1;
    if (!std::strcmp(s, "situ")) return 2;
    return -1;
  }
  long long v = 0;
  if (gen_geti(args, "mode", &v)) return (v >= 0 && v <= 2) ? (int)v : -1;
  return 0;
}

extern "C" int gen_rad_gated_had_quant_i8(const RadArgs* args, RadStream stream) {
  const RadTensor* ta = gen_opt(args, GH_A);
  const RadTensor* tb = gen_opt(args, GH_B);
  const RadTensor* q  = gen_opt(args, GH_Q);
  const RadTensor* sc = gen_opt(args, GH_S);
  if (!ta || !q || !sc) return GEN_NO(RAD_E_INVAL);
  if (!gen_contig(q) || !gen_contig(sc)) return GEN_NO(RAD_E_STRIDE);

  const long long K = gen_geti_or(args, "n", 0);   // the GATED width, half of a packed row
  if (K < 1) return GEN_NO(RAD_E_INVAL);
  if (ta->dtype != RAD_BF16 || (tb && tb->dtype != RAD_BF16) || q->dtype != RAD_I8 ||
      sc->dtype != RAD_F32)
    return GEN_NO(RAD_E_DTYPE);

  const __hip_bfloat16* pa = (const __hip_bfloat16*)gen_p(ta);
  const __hip_bfloat16* pb = nullptr;
  long long M = 0, a_stride = 0, b_stride = 0;

  if (tb) {
    a_stride = gen_rows_pitch(ta, K, &M);
    long long Mb = 0;
    b_stride = gen_rows_pitch(tb, K, &Mb);
    if (a_stride < 0 || b_stride < 0) return GEN_NO(RAD_E_STRIDE);
    if (M <= 0 || Mb < M) return GEN_NO(RAD_E_SHAPE);
    pb = (const __hip_bfloat16*)gen_p(tb);
  } else {
    a_stride = gen_rows_pitch(ta, 2 * K, &M);
    if (a_stride < 0) return GEN_NO(RAD_E_STRIDE);
    if (M <= 0) return GEN_NO(RAD_E_SHAPE);
    b_stride = a_stride;
    pb = pa + K;
  }

  const long long had = gen_geti_or(args, "group", 0);
  if (had != 128 && had != 256 && had != 512) return GEN_NO(RAD_E_SHAPE);
  // A rotation block cannot straddle a tensor-parallel shard; down_proj's input is 8704 per rank,
  // so 512 is the widest available.
  if (K % had) return GEN_NO(RAD_E_SHAPE);
  if (K % 16) return GEN_NO(RAD_E_SHAPE);

  const int mode = gh_act(args);
  if (mode < 0) return GEN_NO(RAD_E_INVAL);
  const double gcap = gen_getf(args, "gate_cap", 0.0), ucap = gen_getf(args, "up_cap", 0.0);
  if (!(gcap >= 0.0) || !(ucap >= 0.0) || !std::isfinite(gcap) || !std::isfinite(ucap))
    return GEN_NO(RAD_E_INVAL);
  /* The caps are SiTU's; with silu or sigmoid they would be silently ignored, so refuse them. */
  if (mode != 2 && (gcap != 0.0 || ucap != 0.0)) return GEN_NO(RAD_E_UNSUPPORTED);
  if (gen_numel(q) != M * K || gen_numel(sc) < M) return GEN_NO(RAD_E_SHAPE);

  const int thr = gen_act_threads((int)M, (int)K);
  const size_t shmem = (size_t)K * sizeof(float) + (thr / 32) * sizeof(float);
  if (shmem > 65536) return GEN_NO(RAD_E_SCRATCH);
  const long gs = (long)(a_stride ? a_stride : K), us = (long)(b_stride ? b_stride : K);
  const float rn = 1.f / sqrtf((float)had);
#define GEN_GHQ_LAUNCH(H, MD, T) hipLaunchKernelGGL((gen_gated_had_quant_i8_kernel<H, MD, T>), \
    dim3((int)M), dim3(T), shmem, (hipStream_t)stream, pa, pb, (signed char*)gen_wp(q), \
    (float*)gen_wp(sc), (int)K, gs, us, rn, (float)gcap, (float)ucap)
#define GEN_GHQ_T(H, MD) switch (thr) { \
    case 256: GEN_GHQ_LAUNCH(H, MD, 256); break; \
    case 512: GEN_GHQ_LAUNCH(H, MD, 512); break; \
    case 1024: GEN_GHQ_LAUNCH(H, MD, 1024); break; \
    default: return GEN_NO(RAD_E_INVAL); }
#define GEN_GHQ_MODE(MD) switch (had) { \
    case 128: GEN_GHQ_T(128, MD); break; \
    case 256: GEN_GHQ_T(256, MD); break; \
    default:  GEN_GHQ_T(512, MD); break; }
  if (mode == 0) { GEN_GHQ_MODE(0); } else if (mode == 1) { GEN_GHQ_MODE(1); } else { GEN_GHQ_MODE(2); }
#undef GEN_GHQ_MODE
#undef GEN_GHQ_T
#undef GEN_GHQ_LAUNCH
  return hipGetLastError() == hipSuccess ? RAD_OK : GEN_NO(RAD_E_DEVICE);
}
