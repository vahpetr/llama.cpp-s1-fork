// halo_qk_norm_rope_gate.hip -- halo_qk_norm_rope_gate: the whole gated-attention QKV preamble in one
// pass: split [q|gate] per head, QK RMS norm over the head, partial NeoX RoPE, and the gate copy.
//
// vLLM's equivalent fusion, `fused_qk_rmsnorm_rope_gate`, is gated on `is_cuda()`, and its Triton
// kernel does not compile on gfx1201 (Triton's AMD backend fails in
// `TritonAMDGPUCanonicalizePointers`). The unfused ROCm path is four kernels per attention layer
// (split, two GemmaRMSNorms, RoPE and gate chunk): 64 dispatches a decode step over 16 layers for
// ~6.3 us of work.
//
// Bit-identity: the reference stores the normed value as bf16 and RoPEs what it reads back, so the
// norm output is rounded to bf16 before the rotation. Skipping the round trip would be more
// accurate and a different function; vLLM's kernel has `.to(INPUT_DTYPE).to(tl.float32)` for the
// same reason.
//
// `wadd` is added to every gain: Qwen3NextRMSNorm is GemmaRMSNorm, `x_hat * (1 + w)` over a
// zero-centred gamma in fp32. This takes the stored gain and the offset and adds them in fp32 after
// the load, which matches vLLM's `weight.float() + 1.0` without a per-layer fp32 copy.
//
#include "halo.h"
#include "halo_args.h"
#include "halo_chain.h"
#include "halo_emit.h"
#include "halo_common.h"
#include "halo_fp8_wmma.h"   // halo_fp8::cvt_pk_fp8_f32 (no fp8-conversion-insts on gfx1151)
#include "rad_yarn.h"
#include <hip/hip_bf16.h>
#include <cstdint>
#include <cmath>

// One block per (token, head) and one element per lane, required for bit-equality.
//
// Eight consecutive elements per lane with one wave per head (no LDS, rotary partner one shuffle
// away) computes a different function. halo_rmsnorm_bf16's width decides which columns a thread
// folds into the sum of squares, and a last-bit difference in the norm becomes a few percent where
// a rotated element's two products nearly cancel, enough to change the engine's text within a few
// dozen steps.
//
// The reference's fold is easy to reproduce: `rmsnorm_bf16` runs
// `for (i = threadIdx.x; i < n; i += THR)`, `halo_act_threads` never returns fewer than 256 threads,
// and every head_dim here is at most 256, so it always folds exactly one element per thread. Lanes
// past the head add exact zeros, so `block_sum` over 8 or 32 wave partials gives the same number.
// Hence one element a lane, 256 threads, `block_sum` in ascending wave order.
//
// Cost: at rot 64 the rotary partner is in another wave. The lane re-derives it instead of an LDS
// exchange: it loads the partner's input (an L1-hot read) and norms it with the block's `inv`.
/* The paged cache the KV form writes: kv_store's operands and parameters in one argument, to stay
 * inside the emitter's parameter budget. Only the E4M3 form reads the descales. */
struct QkKvStore {
  const __hip_bfloat16* v;
  const int32_t*        slot;
  void*                 cache;
  int   v_pitch, block_size, n_blocks;
  float k_inv, v_inv;
  int   row;   /* fp8_v4 / k6_v4: a token's bytes in a page, 25 or 22 * HD / 16 */
  /* QK_KV_STREAMED only: the group's host mirror and per-layer residency map, as
   * kv_store_streamed takes them (libhalo/halo_model_bf16.hip). `blocks` is the mirror's block
   * count (the id space) while `n_blocks` stays the ring depth. */
  int32_t*              res;
  int32_t*              slot_block;
  void*                 host;
  int                   blocks;
};

/* Backend-only tail for fp8_v4 / k6_v4 paged caches. Neutral qk_norm_rope_gate, bf16/i8/fp8 KV
 * store, and rope_table live in libgeneric/gen_qk_norm_rope_gate.hip. */
enum { QK_KV_F8V4 = 3, QK_KV_K6V4 = 4 };

/* KV folds kv_store in: a k head's block, holding the token's rotated k one element per lane, also
 * writes that element and the head's v element into the cache at the token's slot, as E4M3 with
 * kv_store_fp8's arithmetic or as bf16 like kv_store_bf16 (see the store at the end). */
//
// The body is a function so the chained form (halo_chain.h, libr4d's) can bracket it: its blocks
// return early (a padding row's), and every block must reach halo_chain_done once.
#define HALO_QK_NORM_ROPE_GATE_PARAMS                                                            \
    const __hip_bfloat16* __restrict__ QG, const __hip_bfloat16* __restrict__ K,                \
    __hip_bfloat16* __restrict__ QO, __hip_bfloat16* __restrict__ KO,                           \
    __hip_bfloat16* __restrict__ GO, const void* __restrict__ WQ,                               \
    const void* __restrict__ WK, const void* __restrict__ CS, const void* __restrict__ POS,     \
    long cs_rows, int nq, int nkv, int rot, float eps, float wadd, int qg_pitch,                \
    int k_pitch, int cs_f32, int pos_i64, int w_f32, QkKvStore kvs
template <int HD, int KV>
__device__ __forceinline__ void halo_qk_norm_rope_gate_body(HALO_QK_NORM_ROPE_GATE_PARAMS) {
  constexpr int THR = 256;
  __shared__ float lds[THR / 32];
  const int tok = blockIdx.x, h = blockIdx.y;
  const int t = threadIdx.x;
  const long p = pos_i64 ? ((const long*)POS)[tok] : (long)((const int*)POS)[tok];
  const int half = rot >> 1;
  const bool isk = h >= nq;
  const int lh = isk ? h - nq : h;
  const __hip_bfloat16* in = isk ? (K + (size_t)tok * k_pitch + (size_t)lh * HD)
                                 : (QG + (size_t)tok * qg_pitch + (size_t)lh * 2 * HD);
  // The gain is f32 in this engine's plugins and bf16 in vLLM's; its width follows the operand.
  const void* w = isk ? WK : WQ;
  __hip_bfloat16* out = isk ? (KO + ((size_t)tok * nkv + lh) * HD)
                            : (QO + ((size_t)tok * nq + lh) * HD);
  const float* csf = (const float*)CS;
  const __hip_bfloat16* csb = (const __hip_bfloat16*)CS;

  // Spelled once so this lane's element and its rotary partner cannot use different widths.
  auto gain = [&](int i) -> float {
    return w_f32 ? ((const float*)w)[i] : __bfloat162float(((const __hip_bfloat16*)w)[i]);
  };
  // Rounded to bf16 before the rotation; see the bit-identity note at the top of this file.
  auto normed = [&](float v, float g, float inv) -> float {
    return __bfloat162float(__float2bfloat16(v * inv * (g + wadd)));
  };

  // Everything the rotation reads is loaded before the reduction, so it is in flight during the
  // sum of squares: this lane's element and gain, its partner's, and its cos and sin. Indices are
  // clamped instead of guarding the loads (a lane past the head reads its last element; a lane past
  // the rotary range reads its own element and table column 0, which exists since rot >= 2), and
  // the values are used only where the guards below allow.
  const int tc = t < HD ? t : HD - 1;
  const bool rl = t < rot, first = t < half;
  const int pt = rl ? (first ? t + half : t - half) : tc;
  const int ci = rl ? (first ? t : t - half) : 0;
  // The table row is clamped: a padded row (negative) or a position past the table's height has no
  // row rope_table wrote, and must not read outside the plane.
  const size_t co = (size_t)(p < 0 ? 0 : (p < cs_rows ? p : cs_rows - 1)) * rot;
  const float vt = __bfloat162float(in[tc]), gt = gain(tc);
  const float vp = __bfloat162float(in[pt]), gp = gain(pt);
  const float c = cs_f32 ? csf[co + ci] : __bfloat162float(csb[co + ci]);
  const float s = cs_f32 ? csf[co + half + ci] : __bfloat162float(csb[co + half + ci]);

  float ss = 0.0f;
  if (t < HD) ss = vt * vt;
  // rmsnorm_bf16's block_sum, transcribed: the wave butterfly, then the wave partials summed in
  // ascending order. Any other order breaks the bit-equality above. The barrier orders only the LDS
  // partials, so the loads above stay in flight across it.
  ss = halo_wave_sum(ss);
  if ((t & 31) == 0) lds[t >> 5] = ss;
  lds_barrier();
  float sum = 0.0f;
#pragma unroll
  for (int wv = 0; wv < THR / 32; ++wv) sum += lds[wv];
  const float inv = rsqrtf(sum / (float)HD + eps);

  float res = 0.0f;
  if (t < HD) {
    res = normed(vt, gt, inv);
    if (rl) {
      const float xp = normed(vp, gp, inv);
      res = first ? (res * c - xp * s) : (xp * s + res * c);
    }
  }
  // Every lane must read its input before any lane writes back: the engine rotates `k` in place,
  // and a lane's partner is a memory read, so without this barrier it may already be overwritten.
  // The failure is a ~1% scatter of wrong elements that looks like rounding; halo_selftest's
  // byte-equality row catches it.
  __syncthreads();
  if (t < HD) {
    out[t] = __float2bfloat16(res);
    // `gate_out` is optional: a caller that reads the gate straight from the interleaved projection
    // (the fp8 block, via gate_quant_fp8) passes none.
    if (!isk && GO) GO[((size_t)tok * nq + lh) * HD + t] = in[HD + t];
  }
  // The cache write kv_store would make next, from the same bytes: the rotated k as just stored
  // and the v row as the projection left it. The E4M3 form scales by the inverse descale, clamps
  // (v_cvt_pk_fp8_f32 returns NaN out of range) and converts each element on its own, so one
  // element a lane gives the same byte. The bf16 form stores the values as kv_store_bf16 does.
  // Layout [n_blocks, kv_heads, block_size, 2*head_dim], k then v; a negative or out-of-range slot
  // stores nothing.
  if (isk && t < HD) {
    const int32_t sl = kvs.slot[tok];
    if (sl >= 0 && (uint32_t)sl / (uint32_t)kvs.block_size < (uint32_t)kvs.n_blocks) {
      const uint32_t blk = (uint32_t)sl / (uint32_t)kvs.block_size;
      const uint32_t off = (uint32_t)sl % (uint32_t)kvs.block_size;
      const size_t rowb = (size_t)kvs.row;
      const size_t at = ((size_t)blk * nkv * kvs.block_size + off) * rowb +
                        (size_t)lh * kvs.block_size * rowb;
      const __hip_bfloat16 kb = __float2bfloat16(res);
      const __hip_bfloat16 vb = kvs.v[(size_t)tok * kvs.v_pitch + (size_t)lh * HD + t];
      unsigned char* c = (unsigned char*)kvs.cache + at;
      const float kf = __bfloat162float(kb) * kvs.k_inv;
      constexpr int voff = KV == QK_KV_K6V4 ? HD * 3 / 4 : HD;
      constexpr int vsoff = KV == QK_KV_K6V4 ? HD * 21 / 16 : HD * 3 / 2;
      if constexpr (KV == QK_KV_K6V4) {
        float kmax = fabsf(kf);
        for (int m = 16; m >= 1; m >>= 1) kmax = fmaxf(kmax, __shfl_xor(kmax, m, 32));
        const __fp16 k16 = (__fp16)fminf(kmax / 31.0f, 2112.0f);
        const float ksc = (float)k16;
        const float r = ksc > 0.0f ? rintf(kf / ksc) : 0.0f;
        const int q = ((int)fminf(fmaxf(r, -31.0f), 31.0f)) & 0x3F;
        const int qn = __shfl_xor(q & 15, 1, 32);
        if ((t & 1) == 0) c[t / 2] = (unsigned char)((q & 15) | (qn << 4));
        const int h01 = (q >> 4) | (__shfl_xor(q >> 4, 1, 32) << 2);
        const int hb  = h01 | (__shfl_xor(h01, 8, 32) << 4);
        if ((t & 1) == 0 && (t & 15) < 8) c[HD / 2 + (t / 16) * 4 + (t & 7) / 2] = (unsigned char)hb;
        if ((t & 31) == 0) *(uint16_t*)(c + HD * 5 / 4 + (t / 32) * 2) = __builtin_bit_cast(uint16_t, k16);
      } else {
        const int pk = halo_fp8::cvt_pk_fp8_f32(fminf(fmaxf(kf, -448.0f), 448.0f), 0.0f, 0, false);
        c[t] = (unsigned char)(pk & 0xFF);
      }
      const float vf = __bfloat162float(vb) * kvs.v_inv;
      float amax = fabsf(vf);
      for (int m = 16; m >= 1; m >>= 1) amax = fmaxf(amax, __shfl_xor(amax, m, 32));
      const __fp16 s16 = (__fp16)fminf(amax / 7.0f, 8188.0f);
      const float sc = (float)s16;
      const float r = sc > 0.0f ? rintf(vf / sc) : 0.0f;
      const int q = ((int)fminf(fmaxf(r, -7.0f), 7.0f)) & 0xF;
      const int qn = __shfl_xor(q, 1, 32);
      if ((t & 1) == 0) c[voff + t / 2] = (unsigned char)(q | (qn << 4));
      if ((t & 31) == 0) *(uint16_t*)(c + vsoff + (t / 32) * 2) = __builtin_bit_cast(uint16_t, s16);
    }
  }
}

template <int HD, int KV, class CH>
__global__ __launch_bounds__(256)
void halo_qk_norm_rope_gate_kernel(HALO_QK_NORM_ROPE_GATE_PARAMS) {
  if (CH::on) halo_chain_wait();
  halo_qk_norm_rope_gate_body<HD, KV>(QG, K, QO, KO, GO, WQ, WK, CS, POS, cs_rows, nq, nkv, rot,
                                      eps, wadd, qg_pitch, k_pitch, cs_f32, pos_i64, w_f32, kvs);
  if (CH::on) halo_chain_done();
}
#undef HALO_QK_NORM_ROPE_GATE_PARAMS

enum { QK_QGATE = 0, QK_K, QK_COSSIN, QK_POS, QK_WQ, QK_WK, QK_QOUT, QK_KOUT, QK_GOUT,
       QK_V, QK_SLOT, QK_CACHE, QK_RES, QK_HOST, QK_SBLK };

/* The body of both forms; KVF is the kv_store fold and `kvs` its cache, already checked. */
template <int KVF>
static int qk_body(const RadArgs* args, RadStream stream, const QkKvStore& kvs) {
  const RadTensor* qg = halo_opt(args, QK_QGATE);
  const RadTensor* k  = halo_opt(args, QK_K);
  const RadTensor* cs = halo_opt(args, QK_COSSIN);
  const RadTensor* po = halo_opt(args, QK_POS);
  const RadTensor* wq = halo_opt(args, QK_WQ);
  const RadTensor* wk = halo_opt(args, QK_WK);
  const RadTensor* qo = halo_opt(args, QK_QOUT);
  const RadTensor* ko = halo_opt(args, QK_KOUT);
  const RadTensor* go = halo_opt(args, QK_GOUT);
  // The k-only form: `n_head` 0 means there is no [q|gate] projection to split (each head is a
  // plain `head_dim` run), so `q_gate`, `q_w` and `q_out` are absent and every head is served off
  // `k`. The kernel needs nothing for it: `isk` is `h >= nq`, so at nq 0 every block takes the k
  // path and the absent operands (null via halo_p / halo_wp) are never dereferenced.
  if (!k || !cs || !po || !wk || !ko) return HALO_NO(RAD_E_INVAL);
  if (!halo_contig(cs) || !halo_contig(po) || !halo_contig(wk)) return HALO_NO(RAD_E_STRIDE);
  if (!halo_contig(ko)) return HALO_NO(RAD_E_STRIDE);
  if (go && !halo_contig(go)) return HALO_NO(RAD_E_STRIDE);

  const long long hd  = halo_geti_or(args, "head_dim", 0);
  const long long nq  = halo_geti_or(args, "n_head", 0);
  const long long nkv = halo_geti_or(args, "n_head_kv", 0);
  const long long rot = halo_geti_or(args, "rot", 0);
  if (nq < 0 || nkv < 1) return HALO_NO(RAD_E_SHAPE);
  if (nq >= 1 && (!qg || !wq || !qo)) return HALO_NO(RAD_E_INVAL);
  if (qg && (!halo_contig(wq) || !halo_contig(qo))) return HALO_NO(RAD_E_STRIDE);

  const long long qg_pitch = qg ? halo_row_pitch(qg) : 0;
  const long long k_pitch  = halo_row_pitch(k);
  if (qg_pitch < 0 || k_pitch < 0) return HALO_NO(RAD_E_STRIDE);

  // The row count is the operand's; which operand carries it depends on the form.
  const long long M = qg ? qg->shape[0] : k->shape[0];
  if (M < 1) return HALO_NO(RAD_E_SHAPE);
  if (hd != 64 && hd != 128 && hd != 256) return HALO_NO(RAD_E_SHAPE);   // the compiled set
  if (rot < 2 || (rot & 1) || rot > hd) return HALO_NO(RAD_E_SHAPE);
  const long long cs_rows = halo_numel(cs) / rot;
  if (cs_rows < 1 || halo_numel(cs) % rot) return HALO_NO(RAD_E_SHAPE);

  const float eps  = (float)halo_getf(args, "eps", 1e-6);
  const float wadd = (float)halo_getf(args, "wadd", 0.0);
  // The width flags come from the operands: a cos/sin table in f32 and positions in int64 are what
  // the tensors say they are.
  const int cs_f32  = (cs->dtype == RAD_F32) ? 1 : 0;
  const int pos_i64 = (po->dtype == RAD_I64) ? 1 : 0;
  // The norm gain's width is the operand's too (f32 in every architecture plugin here, bf16 in
  // vLLM). One flag serves both gains, so they must agree.
  if (wq && wq->dtype != wk->dtype) return HALO_NO(RAD_E_DTYPE);
  if (wk->dtype != RAD_F32 && wk->dtype != RAD_BF16) return HALO_NO(RAD_E_DTYPE);
  const int w_f32 = (wk->dtype == RAD_F32) ? 1 : 0;

  const int nh = (int)(nq + nkv);
  // One block per (token, head), 256 threads, one element per lane. The width is fixed at 256, not
  // fitted to the head count, so the sum of squares matches halo_rmsnorm_bf16 (see the kernel).
  const bool chain = halo_geti_or(args, "chain", 0) != 0 && M <= 64;   // the chained form (halo_chain.h), at decode heights
#define HALO_QKG_E(H, CH_) emit_rc = HALO_EMIT(stream, (halo_qk_norm_rope_gate_kernel<H, KVF, CH_>), \
    dim3((int)M, nh), dim3(256), 0, (const __hip_bfloat16*)halo_p(qg), \
    (const __hip_bfloat16*)halo_p(k), (__hip_bfloat16*)halo_wp(qo), (__hip_bfloat16*)halo_wp(ko), \
    (__hip_bfloat16*)halo_wp(go), halo_p(wq), halo_p(wk), halo_p(cs), halo_p(po), (long)cs_rows, \
    (int)nq, (int)nkv, (int)rot, eps, wadd, (int)qg_pitch, (int)k_pitch, cs_f32, pos_i64, w_f32, \
    kvs)
#define HALO_QKG_L(H) \
    do { if (chain) HALO_QKG_E(H, r4dchain); else HALO_QKG_E(H, HaloUnchained); } while (0)
  int emit_rc = RAD_OK;
  switch (hd) {
    case 64:  HALO_QKG_L(64); break;
    case 128: HALO_QKG_L(128); break;
    default:  HALO_QKG_L(256); break;
  }
#undef HALO_QKG_L
#undef HALO_QKG_E
  return emit_rc;
}

/* The fp8_v4 and k6_v4 forms: the same operands, the cache [n_blocks, kv_heads, block_size,
 * 25 or 22 * HD / 16] E4M3-typed bytes (fp8_v4: E4M3 K; k6_v4: int6 K; both int4 V, f16 scales). */
static int qk_kv_q4(const RadArgs* args, RadStream stream, int k6) {
  const long long r16 = k6 ? 22 : 25;
  const RadTensor* k  = halo_opt(args, QK_K);
  const RadTensor* qg = halo_opt(args, QK_QGATE);
  const RadTensor* v  = halo_opt(args, QK_V);
  const RadTensor* sm = halo_opt(args, QK_SLOT);
  const RadTensor* kv = halo_opt(args, QK_CACHE);
  if (!k || !v || !sm || !kv) return HALO_NO(RAD_E_INVAL);
  if (v->dtype != RAD_BF16 || sm->dtype != RAD_I32 || kv->dtype != RAD_F8E4M3)
    return HALO_NO(RAD_E_DTYPE);
  if (!halo_contig(sm) || !halo_contig(kv)) return HALO_NO(RAD_E_STRIDE);
  const long long hd  = halo_geti_or(args, "head_dim", 0);
  const long long nkv = halo_geti_or(args, "n_head_kv", 0);
  const long long bs  = halo_geti_or(args, "block_size", 0);
  if (hd <= 0 || nkv <= 0 || bs <= 0 || hd % 32) return HALO_NO(RAD_E_SHAPE);
  if (kv->rank != 4 || kv->shape[1] != nkv || kv->shape[2] != bs || kv->shape[3] != hd * r16 / 16)
    return HALO_NO(RAD_E_SHAPE);
  const long long M = qg ? qg->shape[0] : k->shape[0];
  long long Mv = 0;
  const long long v_ld = halo_rows_pitch(v, nkv * hd, &Mv);
  if (v_ld < 0) return HALO_NO(RAD_E_STRIDE);
  if (Mv < M || halo_numel(sm) != M) return HALO_NO(RAD_E_SHAPE);
  const double ks = halo_getf(args, "k_scale", 1.0);
  const double vs = halo_getf(args, "v_scale", 1.0);
  if (!(ks > 0.0) || !(vs > 0.0)) return HALO_NO(RAD_E_INVAL);
  QkKvStore kvs{};
  kvs.v          = (const __hip_bfloat16*)halo_p(v);
  kvs.slot       = (const int32_t*)halo_p(sm);
  kvs.cache      = halo_wp(kv);
  kvs.v_pitch    = (int)v_ld;
  kvs.block_size = (int)bs;
  kvs.n_blocks   = (int)kv->shape[0];
  kvs.k_inv      = 1.0f / (float)ks;
  kvs.v_inv      = 1.0f / (float)vs;
  kvs.row        = (int)(hd * r16 / 16);
  return k6 ? qk_body<QK_KV_K6V4>(args, stream, kvs) : qk_body<QK_KV_F8V4>(args, stream, kvs);
}
extern "C" int halo_rad_qk_norm_rope_gate_kv_store_fp8v4(const RadArgs* args, RadStream stream) {
  return qk_kv_q4(args, stream, 0);
}
extern "C" int halo_rad_qk_norm_rope_gate_kv_store_k6v4(const RadArgs* args, RadStream stream) {
  return qk_kv_q4(args, stream, 1);
}
