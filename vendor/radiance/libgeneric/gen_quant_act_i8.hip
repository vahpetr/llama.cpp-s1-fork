#include "gen_common.h"
// gen_quant_act_i8.hip - gen_quant_act_i8: per-row symmetric int8 quantisation of a bf16 activation,
// written in the order r4d_gemm_w4a8_nt_m64's A fragment wants.
//
// One row per workgroup: absmax over K, then a second pass writing the bytes.
//
// Byte order: fragment element e of lane l is A[row][16s + 8*(e>>2) + 4*(l>>4) + (e&3)], two dwords
// eight bytes apart in a row-major activation. Each k step's sixteen bytes are written as
// [half 0's eight][half 1's eight], so the GEMM reads a fragment with one global_load_b64. Rows are
// not permuted; splitting A into two planes is slower (see the note in the GEMM).
#include "gen_chain.h"
#include <hip/hip_bf16.h>
#include <cstdint>

__device__ __forceinline__ int gen_qai8_clamp(float v, float inv) {
  const int t = __float2int_rn(v * inv);
  return t < -128 ? -128 : (t > 127 ? 127 : t);
}

__device__ __forceinline__ uint32_t gen_qai8_pack4(uint32_t u01, uint32_t u23, float inv,
                                                   int& gsum) {
  const int c0 = gen_qai8_clamp(__uint_as_float(u01 << 16), inv);
  const int c1 = gen_qai8_clamp(__uint_as_float(u01 & 0xFFFF0000u), inv);
  const int c2 = gen_qai8_clamp(__uint_as_float(u23 << 16), inv);
  const int c3 = gen_qai8_clamp(__uint_as_float(u23 & 0xFFFF0000u), inv);
  gsum += c0 + c1 + c2 + c3;
  return ((uint32_t)(uint8_t)c0) | (((uint32_t)(uint8_t)c1) << 8) |
         (((uint32_t)(uint8_t)c2) << 16) | (((uint32_t)(uint8_t)c3) << 24);
}

/* Single-read 16-element-per-thread register-cached quantiser for 16B-aligned A/Q and K <= 8192
 * (and power-of-2 group in [16, 512] when HAS_ASUM): each thread owns one 16-element k-step
 * (2 x 16B loads kept in 8 VGPRs), runs 1 LDS-only barrier for row absmax, writes one coalesced
 * 16B uint4 in fragment byte order, and reduces per-group Asum via intra-wave DPP shuffles with
 * zero LDS atomics and zero second pass over A. */
template <bool HAS_ASUM, class CH>
__global__ __launch_bounds__(512) void gen_quant_act_i8_vec16_kernel(
    const __hip_bfloat16* __restrict__ A, signed char* __restrict__ Q, float* __restrict__ S,
    float* __restrict__ Asum, int M, int K, int group, int Mpad) {
  if (CH::on) gen_chain_wait_vec();
  const int row = (int)blockIdx.x;
  if (row < M) {
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int nw = (int)blockDim.x >> 5;
    const int n_steps = K >> 4;

    const __hip_bfloat16* a = A + (size_t)row * K;
    signed char* q = Q + (size_t)row * K;

    uint4 a0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 a1 = make_uint4(0u, 0u, 0u, 0u);
    float m = 0.f;
    if (tid < n_steps) {
      const uint4* ap = reinterpret_cast<const uint4*>(a + (size_t)tid * 16u);
      a0 = ap[0];
      a1 = ap[1];
      auto upd = [&](uint32_t u) __attribute__((always_inline)) {
        m = fmaxf(m, fabsf(__uint_as_float(u << 16)));
        m = fmaxf(m, fabsf(__uint_as_float(u & 0xFFFF0000u)));
      };
      upd(a0.x); upd(a0.y); upd(a0.z); upd(a0.w);
      upd(a1.x); upd(a1.y); upd(a1.z); upd(a1.w);
    }

    __shared__ float red[16];
    m = gen_wave_max32(m);
    if (nw > 1) {
      if (lane == 0) red[wave] = m;
      gen_lds_barrier();
      m = red[0];
      for (int w = 1; w < nw; ++w) m = fmaxf(m, red[w]);
    }
    const float scale = fmaxf(m, 1e-8f) / 127.f;
    const float inv = 1.f / scale;
    if (tid == 0) S[row] = scale;

    int gsum = 0;
    if (tid < n_steps) {
      // Exact fragment byte order inside a 16-element k-step: [0..3][8..11][4..7][12..15].
      const uint32_t p0 = gen_qai8_pack4(a0.x, a0.y, inv, gsum);
      const uint32_t p1 = gen_qai8_pack4(a1.x, a1.y, inv, gsum);
      const uint32_t p2 = gen_qai8_pack4(a0.z, a0.w, inv, gsum);
      const uint32_t p3 = gen_qai8_pack4(a1.z, a1.w, inv, gsum);
      *reinterpret_cast<uint4*>(q + (size_t)tid * 16u) = make_uint4(p0, p1, p2, p3);
    }
    if constexpr (HAS_ASUM) {
      const int lpg = group >> 4;   // 1, 2, 4, 8, 16, or 32
      if (lpg >= 2)  gsum += __shfl_xor(gsum, 1);
      if (lpg >= 4)  gsum += __shfl_xor(gsum, 2);
      if (lpg >= 8)  gsum += __shfl_xor(gsum, 4);
      if (lpg >= 16) gsum += __shfl_xor(gsum, 8);
      if (lpg >= 32) gsum += __shfl_xor(gsum, 16);
      if (tid < n_steps && (lane & (lpg - 1)) == 0) {
        const int g = (tid * 16) / group;
        Asum[(size_t)g * Mpad + row] = (float)gsum;
      }
    }
  }
  if (CH::on) gen_chain_done();
}

/* CHAIN: the chained form's wait and add (r4d_chain.h) around the same body; no block returns
 * early. */
template <int THR, bool CHAIN = false>
__device__ __forceinline__ void gen_quant_act_i8_body(
    const __hip_bfloat16* __restrict__ A, signed char* __restrict__ Q, float* __restrict__ S,
    int K) {
  if (CHAIN) gen_chain_wait_vec();
  const int row = blockIdx.x;
  const __hip_bfloat16* a = A + (size_t)row * K;
  signed char* q = Q + (size_t)row * K;

  float m = 0.f;
  for (int i = threadIdx.x; i < K; i += THR) {
    const float v = __bfloat162float(a[i]);
    m = fmaxf(m, fabsf(v));
  }
  __shared__ float red[THR / 32];
  m = gen_wave_max32(m);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = m;
  gen_lds_barrier();
  m = red[0];
#pragma unroll
  for (int i = 1; i < THR / 32; i++) m = fmaxf(m, red[i]);
  const float scale = fmaxf(m, 1e-8f) / 127.f;
  const float inv = 1.f / scale;
  if (threadIdx.x == 0) S[row] = scale;

  // Byte j of a k step comes from lane-half j>>3 and element j&7, i.e. source 8*((j&7)>>2) +
  // 4*(j>>3) + (j&3) inside the step.
  for (int i = threadIdx.x; i < K; i += THR) {
    const int s = i >> 4, j = i & 15;
    const int src = (s << 4) + 8 * ((j & 7) >> 2) + 4 * (j >> 3) + (j & 3);
    const float v = __bfloat162float(a[src]) * inv;
    const int t = __float2int_rn(v);
    q[i] = (signed char)(t < -128 ? -128 : (t > 127 ? 127 : t));
  }
  if (CHAIN) gen_chain_done();
}

template <int THR>
__global__ __launch_bounds__(THR) void gen_quant_act_i8_kernel(
    const __hip_bfloat16* __restrict__ A, signed char* __restrict__ Q, float* __restrict__ S,
    int K) {
  gen_quant_act_i8_body<THR, false>(A, Q, S, K);
}
template <int THR>
__global__ __launch_bounds__(THR) void r4dchain_quant_act_i8(
    const __hip_bfloat16* __restrict__ A, signed char* __restrict__ Q, float* __restrict__ S,
    int K) {
  gen_quant_act_i8_body<THR, true>(A, Q, S, K);
}

// ---------------------------------------------------------------------------------------------
// Same quantisation, plus the per-row per-group sum of the int8 codes for an asymmetric weight
// grid: sum_k a_k (nibble_k - z_g) = sum_k a_k nibble_k - z_g * sum_k a_k, and the second term is
// computed once here instead of N times in the GEMM. Output is [K/group][Mpad], group-major with
// Mpad = ceil(M/16)*16, because a lane's eight accumulator elements are eight contiguous rows at
// one group, read as two aligned v4f. The caller zeroes it; pad rows are never written.
//
// The fragment permutation stays within a 16-element step and a group is whole steps, so group
// membership is unchanged.
#define GEN_QAI8_MAXG 256

#define GEN_QUANT_ACT_I8_ASUM_PARAMS                                                            \
    const __hip_bfloat16* __restrict__ A, signed char* __restrict__ Q,                          \
    float* __restrict__ S, float* __restrict__ Asum, int K, int group, int Mpad
template <int THR>
__device__ __forceinline__ void gen_quant_act_i8_asum_body(GEN_QUANT_ACT_I8_ASUM_PARAMS) {
  const int row = blockIdx.x;
  const __hip_bfloat16* a = A + (size_t)row * K;
  signed char* q = Q + (size_t)row * K;
  const int G = K / group;

  __shared__ int gs[GEN_QAI8_MAXG];
  for (int g = threadIdx.x; g < G; g += THR) gs[g] = 0;

  float m = 0.f;
  for (int i = threadIdx.x; i < K; i += THR) {
    const float v = __bfloat162float(a[i]);
    m = fmaxf(m, fabsf(v));
  }
  __shared__ float red[THR / 32];
  m = gen_wave_max32(m);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = m;
  gen_lds_barrier();
  m = red[0];
#pragma unroll
  for (int i = 1; i < THR / 32; i++) m = fmaxf(m, red[i]);
  const float scale = fmaxf(m, 1e-8f) / 127.f;
  const float inv = 1.f / scale;
  if (threadIdx.x == 0) S[row] = scale;

  for (int i = threadIdx.x; i < K; i += THR) {
    const int st = i >> 4, j = i & 15;
    const int src = (st << 4) + 8 * ((j & 7) >> 2) + 4 * (j >> 3) + (j & 3);
    const int t = __float2int_rn(__bfloat162float(a[src]) * inv);
    const int c = t < -128 ? -128 : (t > 127 ? 127 : t);
    q[i] = (signed char)c;
    atomicAdd(&gs[src / group], c);
  }
  gen_lds_barrier();
  for (int g = threadIdx.x; g < G; g += THR)
    Asum[(size_t)g * Mpad + row] = (float)gs[g];
}

// The kernel around the body: CH `r4dchain` is the chained form (r4d_chain.h), taken at decode
// heights.
template <int THR, class CH>
__global__ __launch_bounds__(THR)
void gen_quant_act_i8_asum_kernel(GEN_QUANT_ACT_I8_ASUM_PARAMS) {
  if (CH::on) gen_chain_wait_vec();
  gen_quant_act_i8_asum_body<THR>(A, Q, S, Asum, K, group, Mpad);
  if (CH::on) gen_chain_done();
}
#undef GEN_QUANT_ACT_I8_ASUM_PARAMS

// The plugin ABI entry point (RadLaunchFn); a refused shape is a status code, not a throw. See
// libr4d/r4d_args.h.
//
// The optional fourth operand (asum) selects the form: the row sums are a property of the call,
// so this is one row with a branch rather than two rows a constraint cannot tell apart.
enum { QA_X = 0, QA_Q, QA_S, QA_ASUM };

extern "C" int gen_rad_quant_act_i8(const RadArgs* args, RadStream stream) {
  int emit_rc = RAD_OK;
  const RadTensor* x  = gen_opt(args, QA_X);
  const RadTensor* q  = gen_opt(args, QA_Q);
  const RadTensor* sc = gen_opt(args, QA_S);
  const RadTensor* as = gen_opt(args, QA_ASUM);
  if (!x || !q || !sc) return GEN_NO(RAD_E_INVAL);
  if (!gen_contig(x) || !gen_contig(q) || !gen_contig(sc)) return GEN_NO(RAD_E_STRIDE);

  long long M = 0, K = 0;
  const int rc = gen_rows_of(x, &M, &K);
  if (rc != RAD_OK) return GEN_NO(rc);
  // The row is the op's `n` (x is [M, n], docs/OPS.md), not x's last axis: a buffer may carry more
  // axes (the delta net's output is [T, heads, head_v]), and folding those into M quantised each
  // head on its own scale and wrote M scales past a one-per-row plane. libref and libavx read `n`.
  const long long n = gen_geti_or(args, "n", 0);
  if (n > 0 && n != K) {
    if ((M * K) % n) return GEN_NO(RAD_E_SHAPE);
    M = M * K / n;
    K = n;
  }
  if (K % 16) return GEN_NO(RAD_E_SHAPE);          // a k step is sixteen bytes of one row
  if (gen_numel(q) != M * K) return GEN_NO(RAD_E_SHAPE);
  if (gen_numel(sc) < M) return GEN_NO(RAD_E_SHAPE);      // one scale a row

  const bool vec16_ok = (K <= 8192) && (((uintptr_t)gen_p(x) & 15u) == 0u) &&
                        (((uintptr_t)gen_wp(q) & 15u) == 0u);
  const int n_steps = (int)(K >> 4);
  const int vec_thr = ((n_steps + 31) / 32) * 32;
  const uint32_t vec_nw = (uint32_t)(vec_thr >> 5);

  const int thr = gen_act_threads((int)M, (int)K);   // the workgroup width, from M

  if (!as) {
    /* The chained form where the row resolved with `chain`, at decode heights. */
    const bool chain = gen_geti_or(args, "chain", 0) != 0 && M <= 64;
    if (vec16_ok) {
      const bool ch_v = chain && (uint64_t)M * vec_nw <= 384u;
      const uint32_t gx = ch_v ? (uint32_t)M : gen_cliff_rows((uint32_t)M, 1u, vec_nw);
      return ch_v
          ? GEN_EMIT(stream, (gen_quant_act_i8_vec16_kernel<false, r4dchain>), dim3(gx),
                     dim3((unsigned)vec_thr), 0, (const __hip_bfloat16*)gen_p(x),
                     (signed char*)gen_wp(q), (float*)gen_wp(sc), (float*)nullptr, (int)M, (int)K,
                     16, 0)
          : GEN_EMIT(stream, (gen_quant_act_i8_vec16_kernel<false, GenUnchained>), dim3(gx),
                     dim3((unsigned)vec_thr), 0, (const __hip_bfloat16*)gen_p(x),
                     (signed char*)gen_wp(q), (float*)gen_wp(sc), (float*)nullptr, (int)M, (int)K,
                     16, 0);
    }
#define GEN_QAI8_LAUNCH(T) emit_rc = chain                                                       \
    ? GEN_EMIT(stream, (r4dchain_quant_act_i8<T>), dim3((int)M), dim3(T), 0,                     \
               (const __hip_bfloat16*)gen_p(x), (signed char*)gen_wp(q), (float*)gen_wp(sc),       \
               (int)K)                                                                           \
    : GEN_EMIT(stream, (gen_quant_act_i8_kernel<T>), dim3((int)M), dim3(T), 0,                   \
               (const __hip_bfloat16*)gen_p(x), (signed char*)gen_wp(q), (float*)gen_wp(sc),       \
               (int)K)
    switch (thr) {
      case 128:  GEN_QAI8_LAUNCH(128);  break;
      case 256:  GEN_QAI8_LAUNCH(256);  break;
      case 512:  GEN_QAI8_LAUNCH(512);  break;
      case 1024: GEN_QAI8_LAUNCH(1024); break;
      default:   return GEN_NO(RAD_E_INVAL);       // gen_act_threads answers only these four
    }
#undef GEN_QAI8_LAUNCH
    return emit_rc;
  }

  if (!gen_contig(as)) return GEN_NO(RAD_E_STRIDE);
  const long long group = gen_geti_or(args, "group", GEN_W4_GROUP);
  if (group < 1 || K % group) return GEN_NO(RAD_E_SHAPE);
  if (K / group > GEN_QAI8_MAXG) return GEN_NO(RAD_E_SHAPE);   // the LDS accumulator's bound
  // asum is [K/group][Mpad], Mpad = ceil(M/16)*16, because the asymmetric GEMM reads whole
  // 16-row tiles. Sizing it from M alone overruns.
  const long long mpad = ((M + 15) / 16) * 16;
  if (gen_numel(as) < (K / group) * mpad) return GEN_NO(RAD_E_SCRATCH);

  const bool chain = gen_geti_or(args, "chain", 0) != 0 && M <= 64;
  if (vec16_ok && group >= 16 && group <= 512 && (group & (group - 1)) == 0) {
    const bool ch_v = chain && (uint64_t)M * vec_nw <= 384u;
    const uint32_t gx = ch_v ? (uint32_t)M : gen_cliff_rows((uint32_t)M, 1u, vec_nw);
    return ch_v
        ? GEN_EMIT(stream, (gen_quant_act_i8_vec16_kernel<true, r4dchain>), dim3(gx),
                   dim3((unsigned)vec_thr), 0, (const __hip_bfloat16*)gen_p(x),
                   (signed char*)gen_wp(q), (float*)gen_wp(sc), (float*)gen_wp(as), (int)M, (int)K,
                   (int)group, (int)mpad)
        : GEN_EMIT(stream, (gen_quant_act_i8_vec16_kernel<true, GenUnchained>), dim3(gx),
                   dim3((unsigned)vec_thr), 0, (const __hip_bfloat16*)gen_p(x),
                   (signed char*)gen_wp(q), (float*)gen_wp(sc), (float*)gen_wp(as), (int)M, (int)K,
                   (int)group, (int)mpad);
  }
#define GEN_QAI8A_CH(T, CH_) GEN_EMIT(stream, (gen_quant_act_i8_asum_kernel<T, CH_>),            \
    dim3((int)M), dim3(T), 0, (const __hip_bfloat16*)gen_p(x), (signed char*)gen_wp(q),          \
    (float*)gen_wp(sc), (float*)gen_wp(as), (int)K, (int)group, (int)mpad)
#define GEN_QAI8A_LAUNCH(T) emit_rc = chain ? GEN_QAI8A_CH(T, r4dchain)                          \
                                            : GEN_QAI8A_CH(T, GenUnchained)
  switch (thr) {
    case 128:  GEN_QAI8A_LAUNCH(128);  break;
    case 256:  GEN_QAI8A_LAUNCH(256);  break;
    case 512:  GEN_QAI8A_LAUNCH(512);  break;
    case 1024: GEN_QAI8A_LAUNCH(1024); break;
    default:   return GEN_NO(RAD_E_INVAL);
  }
#undef GEN_QAI8A_LAUNCH
#undef GEN_QAI8A_CH
  return emit_rc;
}
