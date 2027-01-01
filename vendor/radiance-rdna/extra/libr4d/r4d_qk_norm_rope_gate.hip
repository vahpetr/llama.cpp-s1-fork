// r4d_qk_norm_rope_gate.hip -- r4d_qk_norm_rope_gate: the whole gated-attention QKV preamble in one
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
#include "r4d.h"
#include "r4d_args.h"
#include "r4d_chain.h"
#include "r4d_emit.h"
#include "r4d_common.h"
#include "r4d_kv_i4r.h"
#include "rad_kv_i4r.h"   // rad_kv_i4r_rot_mask
#include "rad_yarn.h"
#include <hip/hip_bf16.h>
#include <cstdint>
#include <cmath>

// One block per (token, head) and one element per lane, required for bit-equality.
//
// Eight consecutive elements per lane with one wave per head (no LDS, rotary partner one shuffle
// away) computes a different function. r4d_rmsnorm_bf16's partition decides which columns a lane
// folds into the sum of squares, and a last-bit difference in the norm becomes a few percent where
// a rotated element's two products nearly cancel, enough to change the engine's text within a few
// dozen steps.
//
// The reference's fold is easy to reproduce: `rmsnorm_bf16` folds a row over kR4dSumLanes' 256
// lanes, lane v adding columns v, v+256, ... (r4d_common.h), and every head_dim here is at most
// 256, so it always folds exactly one element per lane. Lanes past the head add exact zeros, so
// `block_sum` over 8 or 32 wave partials gives the same number.
// Hence one element a lane, 256 threads, `block_sum` in ascending wave order.
//
// Cost: at rot 64 the rotary partner is in another wave. The lane re-derives it instead of an LDS
// exchange: it loads the partner's input (an L1-hot read) and norms it with the block's `inv`.
/* The paged cache the KV form writes: kv_store's operands and parameters in one argument, to stay
 * inside the emitter's parameter budget. */
struct QkKvStore {
  const __hip_bfloat16* v;
  const int32_t*        slot;
  void*                 cache;
  int32_t*              res;
  int32_t*              slot_block;
  void*                 host;
  int   v_pitch, block_size, n_blocks, blocks;
  float                 nrm;
  int                   rot;
};

/* Backend-only tail for rotated int4/int6 paged caches (i4r/i6r). Neutral qk_norm_rope_gate,
 * bf16/i8 KV store, and rope_table live in libgeneric/gen_qk_norm_rope_gate.hip. */
enum { QK_KV_I4R = 9, QK_KV_STREAMED_I4R = 10, QK_KV_I6R = 11, QK_KV_STREAMED_I6R = 12 };

/* KV folds kv_store in: a k head's block, holding the token's rotated k one element per lane, also
 * writes that element and the head's v element into the cache at the token's slot, as bf16 like
 * kv_store_bf16 or as the int8 cache's codes like kv_store_i8 (see the store at the end). */
#define R4D_QK_NORM_ROPE_GATE_PARAMS                                                            \
    const __hip_bfloat16* __restrict__ QG, const __hip_bfloat16* __restrict__ K,                \
    __hip_bfloat16* __restrict__ QO, __hip_bfloat16* __restrict__ KO,                           \
    __hip_bfloat16* __restrict__ GO, const void* __restrict__ WQ,                               \
    const void* __restrict__ WK, const void* __restrict__ CS, const void* __restrict__ POS,     \
    long cs_rows, int nq, int nkv, int rot, float eps, float wadd, int qg_pitch,                \
    int k_pitch, int cs_f32, int pos_i64, int w_f32, QkKvStore kvs
template <int HD, int KV>
__device__ __forceinline__ void r4d_qk_norm_rope_gate_body(R4D_QK_NORM_ROPE_GATE_PARAMS) {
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
  ss = r4d_wave_sum(ss);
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
  // The failure is a ~1% scatter of wrong elements that looks like rounding; r4d_selftest's
  // byte-equality row catches it.
  __syncthreads();
  if (t < HD) {
    out[t] = __float2bfloat16(res);
    // `gate_out` is optional: a caller that reads the gate straight from the interleaved projection
    // passes none.
    if (!isk && GO) GO[((size_t)tok * nq + lh) * HD + t] = in[HD + t];
  }
  // The cache write kv_store would make next, from the same bytes: the rotated k as just stored
  // and the v row as the projection left it. Layout [n_blocks, kv_heads, block_size, row], k then
  // v; a negative or out-of-range slot stores nothing.
  //
  // A streamed group's cache is the ring and its truth is the host mirror: the token goes to the
  // mirror's block row always and to the ring slot only where the residency map says the block is
  // resident, exactly as kv_store_streamed writes it (libref/ref_attn.cpp states why the test
  // belongs in the writer). The block id bounds the mirror, the map bounds the ring, and a slot
  // names a ring block only through `res`.
  if constexpr (KV == QK_KV_I4R || KV == QK_KV_STREAMED_I4R || KV == QK_KV_I6R ||
                KV == QK_KV_STREAMED_I6R) {
    // The rotated int4 / int6 caches (kv_store_i4r's bytes): the head's k as stored and its v staged
    // in LDS, then wave 0 rotates and quantises K and wave 1 V, each holding the whole head HD / 32
    // values a lane (r4d_kv_i4r.h, store_head). `isk` is uniform over the block, so every thread of
    // a k head's block meets the barrier.
    if (isk) {
      __shared__ float s_y[2][HD];
      if (t < HD) {
        s_y[0][t] = __bfloat162float(__float2bfloat16(res));
        s_y[1][t] = __bfloat162float(kvs.v[(size_t)tok * kvs.v_pitch + (size_t)lh * HD + t]);
      }
      __syncthreads();
      const int wv = t >> 5, lane = t & 31;
      constexpr bool STREAMED = KV == QK_KV_STREAMED_I4R || KV == QK_KV_STREAMED_I6R;
      constexpr int BITS = (KV == QK_KV_I6R || KV == QK_KV_STREAMED_I6R) ? 6 : 4;
      const int32_t sl = kvs.slot[tok];
      const uint32_t id_space = (uint32_t)(STREAMED ? kvs.blocks : kvs.n_blocks);
      if (wv < 2 && sl >= 0 && (uint32_t)sl / (uint32_t)kvs.block_size < id_space) {
        constexpr int VPL = HD / 32;
        float x[VPL];
#pragma unroll
        for (int j = 0; j < VPL; ++j) x[j] = s_y[wv][lane * VPL + j];
        const uint32_t blk = (uint32_t)sl / (uint32_t)kvs.block_size;
        const uint32_t off = (uint32_t)sl % (uint32_t)kvs.block_size;
        const size_t rowb = (size_t)HD * BITS / 4 + 4;
        const int rot = (kvs.rot >> wv) & 1;
        if constexpr (STREAMED) {
          const size_t o = ((size_t)lh * kvs.block_size + off) * rowb;
          const size_t brow = (size_t)nkv * kvs.block_size * rowb;
          const int32_t rs = r4d_kv_stream_claim(kvs.res, kvs.slot_block, blk,
                                                 (uint32_t)kvs.n_blocks, kvs.res[blk],
                                                 r4d_kv_stream_first(kvs.slot, tok, sl, off));
          r4d_i4r::store_head<HD, BITS>(
              x, lane, wv, kvs.nrm, rot, (unsigned char*)kvs.host + (size_t)blk * brow + o,
              (rs >= 0 && (uint32_t)rs < (uint32_t)kvs.n_blocks)
                  ? (unsigned char*)kvs.cache + (size_t)rs * brow + o : nullptr);
        } else {
          r4d_i4r::store_head<HD, BITS>(
              x, lane, wv, kvs.nrm, rot,
              (unsigned char*)kvs.cache + (((size_t)blk * nkv + lh) * kvs.block_size + off) * rowb,
              nullptr);
        }
      }
    }
  }
}

// The kernel around the body: CH `r4dchain` is the chained form (r4d_chain.h).
template <int HD, int KV, class CH>
__global__ __launch_bounds__(256)
void r4d_qk_norm_rope_gate_kernel(R4D_QK_NORM_ROPE_GATE_PARAMS) {
  if (CH::on) r4d_chain_wait();
  r4d_qk_norm_rope_gate_body<HD, KV>(QG, K, QO, KO, GO, WQ, WK, CS, POS, cs_rows, nq, nkv, rot, eps,
                                     wadd, qg_pitch, k_pitch, cs_f32, pos_i64, w_f32, kvs);
  if (CH::on) r4d_chain_done();
}
#undef R4D_QK_NORM_ROPE_GATE_PARAMS

enum { QK_QGATE = 0, QK_K, QK_COSSIN, QK_POS, QK_WQ, QK_WK, QK_QOUT, QK_KOUT, QK_GOUT,
       QK_V, QK_SLOT, QK_CACHE, QK_RES, QK_HOST, QK_SBLK };

/* The body of both forms; KVF is the kv_store fold and `kvs` its cache, already checked. */
template <int KVF>
static int qk_body(const RadArgs* args, RadStream stream, const QkKvStore& kvs) {
  const bool chain = r4d_geti_or(args, "chain", 0) != 0;   // the chained form (r4d_chain.h)
  const RadTensor* qg = r4d_opt(args, QK_QGATE);
  const RadTensor* k  = r4d_opt(args, QK_K);
  const RadTensor* cs = r4d_opt(args, QK_COSSIN);
  const RadTensor* po = r4d_opt(args, QK_POS);
  const RadTensor* wq = r4d_opt(args, QK_WQ);
  const RadTensor* wk = r4d_opt(args, QK_WK);
  const RadTensor* qo = r4d_opt(args, QK_QOUT);
  const RadTensor* ko = r4d_opt(args, QK_KOUT);
  const RadTensor* go = r4d_opt(args, QK_GOUT);
  // The k-only form: `n_head` 0 means there is no [q|gate] projection to split (each head is a
  // plain `head_dim` run), so `q_gate`, `q_w` and `q_out` are absent and every head is served off
  // `k`. The kernel needs nothing for it: `isk` is `h >= nq`, so at nq 0 every block takes the k
  // path and the absent operands (null via r4d_p / r4d_wp) are never dereferenced.
  if (!k || !cs || !po || !wk || !ko) return R4D_NO(RAD_E_INVAL);
  if (!r4d_contig(cs) || !r4d_contig(po) || !r4d_contig(wk)) return R4D_NO(RAD_E_STRIDE);
  if (!r4d_contig(ko)) return R4D_NO(RAD_E_STRIDE);
  if (go && !r4d_contig(go)) return R4D_NO(RAD_E_STRIDE);

  const long long hd  = r4d_geti_or(args, "head_dim", 0);
  const long long nq  = r4d_geti_or(args, "n_head", 0);
  const long long nkv = r4d_geti_or(args, "n_head_kv", 0);
  const long long rot = r4d_geti_or(args, "rot", 0);
  if (nq < 0 || nkv < 1) return R4D_NO(RAD_E_SHAPE);
  if (nq >= 1 && (!qg || !wq || !qo)) return R4D_NO(RAD_E_INVAL);
  if (qg && (!r4d_contig(wq) || !r4d_contig(qo))) return R4D_NO(RAD_E_STRIDE);

  const long long qg_pitch = qg ? r4d_row_pitch(qg) : 0;
  const long long k_pitch  = r4d_row_pitch(k);
  if (qg_pitch < 0 || k_pitch < 0) return R4D_NO(RAD_E_STRIDE);

  // The row count is the operand's; which operand carries it depends on the form.
  const long long M = qg ? qg->shape[0] : k->shape[0];
  if (M < 1) return R4D_NO(RAD_E_SHAPE);
  if (hd != 64 && hd != 128 && hd != 256) return R4D_NO(RAD_E_SHAPE);   // the compiled set
  if (rot < 2 || (rot & 1) || rot > hd) return R4D_NO(RAD_E_SHAPE);
  const long long cs_rows = r4d_numel(cs) / rot;
  if (cs_rows < 1 || r4d_numel(cs) % rot) return R4D_NO(RAD_E_SHAPE);

  const float eps  = (float)r4d_getf(args, "eps", 1e-6);
  const float wadd = (float)r4d_getf(args, "wadd", 0.0);
  // The width flags come from the operands: a cos/sin table in f32 and positions in int64 are what
  // the tensors say they are.
  const int cs_f32  = (cs->dtype == RAD_F32) ? 1 : 0;
  const int pos_i64 = (po->dtype == RAD_I64) ? 1 : 0;
  // The norm gain's width is the operand's too (f32 in every architecture plugin here, bf16 in
  // vLLM). One flag serves both gains, so they must agree.
  if (wq && wq->dtype != wk->dtype) return R4D_NO(RAD_E_DTYPE);
  if (wk->dtype != RAD_F32 && wk->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
  const int w_f32 = (wk->dtype == RAD_F32) ? 1 : 0;

  const int nh = (int)(nq + nkv);
  // One block per (token, head), 256 threads, one element per lane. The width is fixed at 256, not
  // fitted to the head count, so the sum of squares matches r4d_rmsnorm_bf16 (see the kernel).
#define R4D_QKG_E(H, CH_) emit_rc = R4D_EMIT(stream, (r4d_qk_norm_rope_gate_kernel<H, KVF, CH_>), \
    dim3((int)M, nh), dim3(256), 0, (const __hip_bfloat16*)r4d_p(qg), \
    (const __hip_bfloat16*)r4d_p(k), (__hip_bfloat16*)r4d_wp(qo), (__hip_bfloat16*)r4d_wp(ko), \
    (__hip_bfloat16*)r4d_wp(go), r4d_p(wq), r4d_p(wk), r4d_p(cs), r4d_p(po), (long)cs_rows, \
    (int)nq, (int)nkv, (int)rot, eps, wadd, (int)qg_pitch, (int)k_pitch, cs_f32, pos_i64, w_f32, \
    kvs)
#define R4D_QKG_L(H) \
    do { if (chain) R4D_QKG_E(H, r4dchain); else R4D_QKG_E(H, R4dUnchained); } while (0)
  int emit_rc = RAD_OK;
  switch (hd) {
    case 64:  R4D_QKG_L(64); break;
    case 128: R4D_QKG_L(128); break;
    default:  R4D_QKG_L(256); break;
  }
#undef R4D_QKG_L
#undef R4D_QKG_E
  return emit_rc;
}

static int qk_kv_store(const RadArgs* args, RadStream stream, bool streamed) {
  const RadTensor* k   = r4d_opt(args, QK_K);
  const RadTensor* qg  = r4d_opt(args, QK_QGATE);
  const RadTensor* v   = r4d_opt(args, QK_V);
  const RadTensor* sm  = r4d_opt(args, QK_SLOT);
  const RadTensor* kv  = r4d_opt(args, QK_CACHE);
  const RadTensor* res = streamed ? r4d_opt(args, QK_RES) : nullptr;
  const RadTensor* ho  = streamed ? r4d_opt(args, QK_HOST) : nullptr;
  const RadTensor* sb  = streamed ? r4d_opt(args, QK_SBLK) : nullptr;
  if (!k || !v || !sm || !kv || (streamed && (!res || !ho))) return R4D_NO(RAD_E_INVAL);
  const char* kvd = r4d_gets(args, "kv_dtype");
  const uint32_t want = kvd ? rad_dtype_parse(kvd) : (uint32_t)RAD_DT_INVALID;
  if (v->dtype != RAD_BF16 || sm->dtype != RAD_I32 || kv->dtype != want ||
      (kv->dtype != RAD_I4R && kv->dtype != RAD_I6R))
    return R4D_NO(RAD_E_DTYPE);
  if (streamed && (res->dtype != RAD_I32 || ho->dtype != RAD_U8 || (sb && sb->dtype != RAD_I32)))
    return R4D_NO(RAD_E_DTYPE);
  if (!r4d_contig(sm) || !r4d_contig(kv)) return R4D_NO(RAD_E_STRIDE);
  if (streamed && (!r4d_contig(res) || !r4d_contig(ho) || ho->rank != 2 || (sb && !r4d_contig(sb))))
    return R4D_NO(RAD_E_STRIDE);
  const bool i4r = kv->dtype == RAD_I4R;

  const long long hd  = r4d_geti_or(args, "head_dim", 0);
  const long long nkv = r4d_geti_or(args, "n_head_kv", 0);
  const long long bs  = r4d_geti_or(args, "block_size", 0);
  if (hd <= 0 || nkv <= 0 || bs <= 0) return R4D_NO(RAD_E_SHAPE);
  const long long rowe = i4r ? hd + 4 : hd * 3 / 2 + 4;
  if (kv->rank != 4 || kv->shape[1] != nkv || kv->shape[2] != bs || kv->shape[3] != rowe)
    return R4D_NO(RAD_E_SHAPE);
  const long long M = qg ? qg->shape[0] : k->shape[0];
  long long Mv = 0;
  const long long v_ld = r4d_rows_pitch(v, nkv * hd, &Mv);
  if (v_ld < 0) return R4D_NO(RAD_E_STRIDE);
  if (Mv < M || r4d_numel(sm) != M) return R4D_NO(RAD_E_SHAPE);

  QkKvStore kvs{};
  kvs.v          = (const __hip_bfloat16*)r4d_p(v);
  kvs.slot       = (const int32_t*)r4d_p(sm);
  kvs.cache      = r4d_wp(kv);
  kvs.v_pitch    = (int)v_ld;
  kvs.block_size = (int)bs;
  kvs.n_blocks   = (int)kv->shape[0];
  kvs.nrm        = 1.0f / sqrtf((float)hd);
  kvs.rot        = rad_kv_i4r_rot_mask();
  if (!streamed)
    return i4r ? qk_body<QK_KV_I4R>(args, stream, kvs)
               : qk_body<QK_KV_I6R>(args, stream, kvs);

  const long long row    = nkv * bs * rowe;
  const long long blocks = ho->shape[0];
  if (blocks <= 0 || kvs.n_blocks <= 0 || row <= 0) return R4D_NO(RAD_E_SHAPE);
  if (ho->shape[1] != row || ho->stride[0] != row) return R4D_NO(RAD_E_STRIDE);
  if (r4d_numel(res) < blocks) return R4D_NO(RAD_E_SHAPE);
  if (sb && r4d_numel(sb) < kvs.n_blocks) return R4D_NO(RAD_E_SHAPE);
  kvs.res        = (int32_t*)r4d_wp(res);
  kvs.slot_block = sb ? (int32_t*)r4d_wp(sb) : nullptr;
  kvs.host       = r4d_wp(ho);
  kvs.blocks     = (int)blocks;
  return i4r ? qk_body<QK_KV_STREAMED_I4R>(args, stream, kvs)
             : qk_body<QK_KV_STREAMED_I6R>(args, stream, kvs);
}
extern "C" int r4d_rad_qk_norm_rope_gate_kv_store(const RadArgs* args, RadStream stream) {
  return qk_kv_store(args, stream, false);
}
extern "C" int r4d_rad_qk_norm_rope_gate_kv_store_streamed(const RadArgs* args, RadStream stream) {
  return qk_kv_store(args, stream, true);
}
