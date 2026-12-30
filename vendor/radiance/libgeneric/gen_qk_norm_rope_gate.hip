/* gen_qk_norm_rope_gate.hip -- fused QK RMS norm, partial NeoX RoPE, gate split, optional
 * bf16/int8/fp8 (resident or streamed) KV store, and rope_table.
 * Hardware-neutral GPU kernels shared across gfx9/gfx11/gfx12.
 * Backend-specific i4r/i6r (libr4d) and fp8v4/k6v4 (libhalo) KV tails remain in their backends. */
#include "gen_common.h"
#include "gen_chain.h"
#include "rad_yarn.h"
#include <hip/hip_bf16.h>
#include <cstdint>
#include <cmath>
#include <cstring>

namespace {

struct QkKvStore {
  const __hip_bfloat16* v;
  const int32_t*        slot;
  void*                 cache;
  int32_t*              res;
  int32_t*              slot_block;
  void*                 host;
  int   v_pitch, block_size, n_blocks, blocks;
  float k_inv, v_inv;
};

enum { QK_KV_NONE = 0, QK_KV_FP8 = 1, QK_KV_BF16 = 2,
       QK_KV_STREAMED = 5, QK_KV_STREAMED_BF16 = 6, QK_KV_I8 = 7, QK_KV_STREAMED_I8 = 8 };

#define GEN_QK_NORM_ROPE_GATE_PARAMS                                                            \
    const __hip_bfloat16* __restrict__ QG, const __hip_bfloat16* __restrict__ K,                \
    __hip_bfloat16* __restrict__ QO, __hip_bfloat16* __restrict__ KO,                           \
    __hip_bfloat16* __restrict__ GO, const void* __restrict__ WQ,                               \
    const void* __restrict__ WK, const void* __restrict__ CS, const void* __restrict__ POS,     \
    long cs_rows, int nq, int nkv, int rot, float eps, float wadd, int qg_pitch,                \
    int k_pitch, int cs_f32, int pos_i64, int w_f32, QkKvStore kvs

template <int HD, int KV = QK_KV_NONE, bool NORM = true>
__device__ __forceinline__ void gen_qk_norm_rope_gate_body(GEN_QK_NORM_ROPE_GATE_PARAMS) {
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
  const void* w = isk ? WK : WQ;
  __hip_bfloat16* out = isk ? (KO + ((size_t)tok * nkv + lh) * HD)
                            : (QO + ((size_t)tok * nq + lh) * HD);
  const float* csf = (const float*)CS;
  const __hip_bfloat16* csb = (const __hip_bfloat16*)CS;

  auto gain = [&](int i) -> float {
    return w_f32 ? ((const float*)w)[i] : __bfloat162float(((const __hip_bfloat16*)w)[i]);
  };
  auto normed = [&](float v, float g, float inv) -> float {
    return __bfloat162float(__float2bfloat16(v * inv * (g + wadd)));
  };

  const int tc = t < HD ? t : HD - 1;
  const bool rl = t < rot, first = t < half;
  const int pt = rl ? (first ? t + half : t - half) : tc;
  const int ci = rl ? (first ? t : t - half) : 0;
  const size_t co = (size_t)(p < 0 ? 0 : (p < cs_rows ? p : cs_rows - 1)) * rot;
  const float vt = __bfloat162float(in[tc]);
  const float vp = __bfloat162float(in[pt]);
  const float c = cs_f32 ? csf[co + ci] : __bfloat162float(csb[co + ci]);
  const float s = cs_f32 ? csf[co + half + ci] : __bfloat162float(csb[co + half + ci]);

  float res = 0.0f;
  if constexpr (NORM) {
    const float gt = gain(tc), gp = gain(pt);
    float ss = 0.0f;
    if (t < HD) ss = vt * vt;
    ss = gen_wave_sum32(ss);
    if ((t & 31) == 0) lds[t >> 5] = ss;
    __syncthreads();
    float sum = 0.0f;
#pragma unroll
    for (int wv = 0; wv < THR / 32; ++wv) sum += lds[wv];
    const float inv = rsqrtf(sum / (float)HD + eps);
    if (t < HD) {
      res = normed(vt, gt, inv);
      if (rl) {
        const float xp = normed(vp, gp, inv);
        res = first ? (res * c - xp * s) : (xp * s + res * c);
      }
    }
  } else {
    if (t < HD) {
      res = vt;
      if (rl) res = first ? (vt * c - vp * s) : (vp * s + vt * c);
    }
  }
  __syncthreads();
  if (t < HD) {
    out[t] = __float2bfloat16(res);
    if (!isk && GO) GO[((size_t)tok * nq + lh) * HD + t] = in[HD + t];
  }

  if constexpr (KV == QK_KV_I8 || KV == QK_KV_STREAMED_I8) {
    if (isk) {
      __shared__ float s_m[2][THR / 32];
      const bool in_h = t < HD;
      const float kf = in_h ? __bfloat162float(__float2bfloat16(res)) : 0.0f;
      const float vf =
          in_h ? __bfloat162float(kvs.v[(size_t)tok * kvs.v_pitch + (size_t)lh * HD + t]) : 0.0f;
      float km = gen_wave_max32(fabsf(kf)), vm = gen_wave_max32(fabsf(vf));
      if ((t & 31) == 0) { s_m[0][t >> 5] = km; s_m[1][t >> 5] = vm; }
      __syncthreads();
      km = 0.0f; vm = 0.0f;
#pragma unroll
      for (int wv = 0; wv < THR / 32; ++wv) {
        km = fmaxf(km, s_m[0][wv]);
        vm = fmaxf(vm, s_m[1][wv]);
      }
      const int32_t sl = kvs.slot[tok];
      constexpr bool STREAMED = KV == QK_KV_STREAMED_I8;
      const uint32_t id_space = (uint32_t)(STREAMED ? kvs.blocks : kvs.n_blocks);
      if (in_h && sl >= 0 && (uint32_t)sl / (uint32_t)kvs.block_size < id_space) {
        const uint32_t blk = (uint32_t)sl / (uint32_t)kvs.block_size;
        const uint32_t off = (uint32_t)sl % (uint32_t)kvs.block_size;
        const size_t rowb = (size_t)(2 * HD + 4);
        const __fp16 k16 = (__fp16)fminf(km / 127.0f, 515.0f);
        const __fp16 v16 = (__fp16)fminf(vm / 127.0f, 515.0f);
        const float ksc = (float)k16, vsc = (float)v16;
        const float kr = ksc > 0.0f ? rintf(kf / ksc) : 0.0f;
        const float vr = vsc > 0.0f ? rintf(vf / vsc) : 0.0f;
        const unsigned char kc = (unsigned char)(signed char)(int)fminf(fmaxf(kr, -127.0f), 127.0f);
        const unsigned char vc = (unsigned char)(signed char)(int)fminf(fmaxf(vr, -127.0f), 127.0f);
        auto put = [&](unsigned char* c_dst) {
          c_dst[t]      = kc;
          c_dst[HD + t] = vc;
          if (t == 0) {
            *(uint16_t*)(c_dst + 2 * HD)     = __builtin_bit_cast(uint16_t, k16);
            *(uint16_t*)(c_dst + 2 * HD + 2) = __builtin_bit_cast(uint16_t, v16);
          }
        };
        if constexpr (STREAMED) {
          const size_t o = ((size_t)lh * kvs.block_size + off) * rowb;
          const size_t brow = (size_t)nkv * kvs.block_size * rowb;
          put((unsigned char*)kvs.host + (size_t)blk * brow + o);
          const int32_t rs = gen_kv_stream_claim(kvs.res, kvs.slot_block, blk,
                                                 (uint32_t)kvs.n_blocks, kvs.res[blk],
                                                 gen_kv_stream_first(kvs.slot, tok, sl, off));
          if (rs >= 0 && (uint32_t)rs < (uint32_t)kvs.n_blocks)
            put((unsigned char*)kvs.cache + (size_t)rs * brow + o);
        } else {
          put((unsigned char*)kvs.cache + (((size_t)blk * nkv + lh) * kvs.block_size + off) * rowb);
        }
      }
    }
  } else if constexpr (KV != QK_KV_NONE) {
    if (isk && t < HD) {
      const int32_t sl = kvs.slot[tok];
      if constexpr (KV == QK_KV_STREAMED || KV == QK_KV_STREAMED_BF16) {
        if (sl >= 0 && (uint32_t)sl / (uint32_t)kvs.block_size < (uint32_t)kvs.blocks) {
          const uint32_t blk = (uint32_t)sl / (uint32_t)kvs.block_size;
          const uint32_t off = (uint32_t)sl % (uint32_t)kvs.block_size;
          const size_t EB = KV == QK_KV_STREAMED_BF16 ? 2 : 1;
          const size_t rowb = (size_t)(2 * HD) * EB;
          const size_t at = ((size_t)blk * nkv * kvs.block_size + off) * rowb +
                            (size_t)lh * kvs.block_size * rowb;
          const __hip_bfloat16 kb = __float2bfloat16(res);
          const __hip_bfloat16 vb = kvs.v[(size_t)tok * kvs.v_pitch + (size_t)lh * HD + t];
          const int32_t rs = gen_kv_stream_claim(kvs.res, kvs.slot_block, blk,
                                                 (uint32_t)kvs.n_blocks, kvs.res[blk],
                                                 gen_kv_stream_first(kvs.slot, tok, sl, off));
          unsigned char* const m = (unsigned char*)kvs.host + at;
          unsigned char* const c_dst =
              (rs >= 0 && (uint32_t)rs < (uint32_t)kvs.n_blocks)
                  ? (unsigned char*)kvs.cache +
                        (((size_t)rs * nkv * kvs.block_size + off) * rowb +
                         (size_t)lh * kvs.block_size * rowb)
                  : nullptr;
          if constexpr (KV == QK_KV_STREAMED_BF16) {
            *(__hip_bfloat16*)(m + EB * t)      = kb;
            *(__hip_bfloat16*)(m + EB * (HD + t)) = vb;
            if (c_dst) {
              *(__hip_bfloat16*)(c_dst + EB * t)      = kb;
              *(__hip_bfloat16*)(c_dst + EB * (HD + t)) = vb;
            }
          } else {
            const float kf = __bfloat162float(kb) * kvs.k_inv;
            const float vf = __bfloat162float(vb) * kvs.v_inv;
            const unsigned char pk = (unsigned char)gen_f32_to_e4m3(fminf(fmaxf(kf, -448.0f), 448.0f));
            const unsigned char pv = (unsigned char)gen_f32_to_e4m3(fminf(fmaxf(vf, -448.0f), 448.0f));
            m[t]      = pk;
            m[HD + t] = pv;
            if (c_dst) {
              c_dst[t]      = pk;
              c_dst[HD + t] = pv;
            }
          }
        }
      } else if (sl >= 0 && (uint32_t)sl / (uint32_t)kvs.block_size < (uint32_t)kvs.n_blocks) {
        const uint32_t blk = (uint32_t)sl / (uint32_t)kvs.block_size;
        const uint32_t off = (uint32_t)sl % (uint32_t)kvs.block_size;
        const size_t rowb = (size_t)(2 * HD);
        const size_t at = ((size_t)blk * nkv * kvs.block_size + off) * rowb +
                          (size_t)lh * kvs.block_size * rowb;
        const __hip_bfloat16 kb = __float2bfloat16(res);
        const __hip_bfloat16 vb = kvs.v[(size_t)tok * kvs.v_pitch + (size_t)lh * HD + t];
        if constexpr (KV == QK_KV_BF16) {
          __hip_bfloat16* c_dst = (__hip_bfloat16*)kvs.cache + at;
          c_dst[t]      = kb;
          c_dst[HD + t] = vb;
        } else {
          unsigned char* c_dst = (unsigned char*)kvs.cache + at;
          const float kf = __bfloat162float(kb) * kvs.k_inv;
          const float vf = __bfloat162float(vb) * kvs.v_inv;
          c_dst[t]      = (unsigned char)gen_f32_to_e4m3(fminf(fmaxf(kf, -448.0f), 448.0f));
          c_dst[HD + t] = (unsigned char)gen_f32_to_e4m3(fminf(fmaxf(vf, -448.0f), 448.0f));
        }
      }
    }
  }
}

template <int HD, int KV, class CH, bool NORM = true>
__global__ __launch_bounds__(256)
void gen_qk_norm_rope_gate_kernel(GEN_QK_NORM_ROPE_GATE_PARAMS) {
  if (CH::on) gen_chain_wait();
  gen_qk_norm_rope_gate_body<HD, KV, NORM>(
      QG, K, QO, KO, GO, WQ, WK, CS, POS, cs_rows, nq, nkv, rot,
      eps, wadd, qg_pitch, k_pitch, cs_f32, pos_i64, w_f32, kvs);
  if (CH::on) gen_chain_done();
}
#undef GEN_QK_NORM_ROPE_GATE_PARAMS

#define GEN_QK_ROPE_TABLE_PARAMS                                                                \
    const void* __restrict__ POS, void* __restrict__ CS, long rows, int rot, int den,           \
    float theta, float rscale, int cs_f32, int pos_i64, RadYarn yarn

__device__ __forceinline__ void gen_qk_rope_table_body(GEN_QK_ROPE_TABLE_PARAMS) {
  const int m = blockIdx.x;
  const long pp = pos_i64 ? ((const long*)POS)[m] : (long)((const int*)POS)[m];
  if (pp < 0 || pp >= rows) return;
  const int half = rot >> 1;
  const float p = (float)pp / (rscale != 0.0f ? rscale : 1.0f);
  const size_t o = (size_t)pp * rot;
  for (int i = threadIdx.x; i < half; i += (int)blockDim.x) {
    const float inv = yarn.frequency(1.0f / powf(theta, (float)(2 * i) / (float)den), i);
    float c, s;
    sincosf(p * inv, &s, &c);
    if (yarn.factor != 0.0f) { c *= yarn.magnitude; s *= yarn.magnitude; }
    if (cs_f32) {
      ((float*)CS)[o + i] = c;
      ((float*)CS)[o + half + i] = s;
    } else {
      ((__hip_bfloat16*)CS)[o + i] = __float2bfloat16(c);
      ((__hip_bfloat16*)CS)[o + half + i] = __float2bfloat16(s);
    }
  }
}

template <class CH>
__global__ __launch_bounds__(64)
void gen_qk_rope_table_kernel(GEN_QK_ROPE_TABLE_PARAMS) {
  if (CH::on) gen_chain_wait();
  gen_qk_rope_table_body(POS, CS, rows, rot, den, theta, rscale, cs_f32, pos_i64, yarn);
  if (CH::on) gen_chain_done();
}
#undef GEN_QK_ROPE_TABLE_PARAMS

enum { QK_QGATE = 0, QK_K, QK_COSSIN, QK_POS, QK_WQ, QK_WK, QK_QOUT, QK_KOUT, QK_GOUT,
       QK_V, QK_SLOT, QK_CACHE, QK_RES, QK_HOST, QK_SBLK };

template <int KVF>
int qk_body(const RadArgs* args, RadStream stream, const QkKvStore& kvs) {
  const RadTensor* qg = gen_opt(args, QK_QGATE);
  const RadTensor* k  = gen_opt(args, QK_K);
  const RadTensor* cs = gen_opt(args, QK_COSSIN);
  const RadTensor* po = gen_opt(args, QK_POS);
  const RadTensor* wq = gen_opt(args, QK_WQ);
  const RadTensor* wk = gen_opt(args, QK_WK);
  const RadTensor* qo = gen_opt(args, QK_QOUT);
  const RadTensor* ko = gen_opt(args, QK_KOUT);
  const RadTensor* go = gen_opt(args, QK_GOUT);
  const bool no_norm = gen_geti_or(args, "no_norm", 0) != 0;
  if (!k || !cs || !po || !ko) return GEN_NO(RAD_E_INVAL);
  if (!gen_contig(cs) || !gen_contig(po) || !gen_contig(ko)) return GEN_NO(RAD_E_STRIDE);
  if (go && !gen_contig(go)) return GEN_NO(RAD_E_STRIDE);
  if (no_norm && (wq || wk)) return GEN_NO(RAD_E_INVAL);
  if (!no_norm && (!wk || !gen_contig(wk))) return GEN_NO(!wk ? RAD_E_INVAL : RAD_E_STRIDE);

  const long long hd  = gen_geti_or(args, "head_dim", 0);
  const long long nq  = gen_geti_or(args, "n_head", 0);
  const long long nkv = gen_geti_or(args, "n_head_kv", 0);
  const long long rot = gen_geti_or(args, "rot", 0);
  if (nq < 0 || nkv < 1) return GEN_NO(RAD_E_SHAPE);
  if (nq >= 1 && (!qg || !qo || (!no_norm && !wq))) return GEN_NO(RAD_E_INVAL);
  if (qg && (!gen_contig(qo) || (!no_norm && !gen_contig(wq)))) return GEN_NO(RAD_E_STRIDE);

  const long long qg_pitch = qg ? gen_row_pitch(qg) : 0;
  const long long k_pitch  = gen_row_pitch(k);
  if (qg_pitch < 0 || k_pitch < 0) return GEN_NO(RAD_E_STRIDE);

  const long long M = qg ? qg->shape[0] : k->shape[0];
  if (M < 1) return GEN_NO(RAD_E_SHAPE);
  if (hd != 64 && hd != 128 && hd != 256) return GEN_NO(RAD_E_SHAPE);
  if (rot < 2 || (rot & 1) || rot > hd) return GEN_NO(RAD_E_SHAPE);
  const long long cs_rows = gen_numel(cs) / rot;
  if (cs_rows < 1 || gen_numel(cs) % rot) return GEN_NO(RAD_E_SHAPE);

  const float eps  = (float)gen_getf(args, "eps", 1e-6);
  const float wadd = (float)gen_getf(args, "wadd", 0.0);
  const int cs_f32  = (cs->dtype == RAD_F32) ? 1 : 0;
  const int pos_i64 = (po->dtype == RAD_I64) ? 1 : 0;
  int w_f32 = 0;
  if (!no_norm) {
    if (wq && wq->dtype != wk->dtype) return GEN_NO(RAD_E_DTYPE);
    if (wk->dtype != RAD_F32 && wk->dtype != RAD_BF16) return GEN_NO(RAD_E_DTYPE);
    w_f32 = (wk->dtype == RAD_F32) ? 1 : 0;
  }

  const int nh = (int)(nq + nkv);
  const bool chain = gen_geti_or(args, "chain", 0) != 0 && M <= 64;
#define GEN_QKG_E(H, CH_, NRM_) emit_rc = GEN_EMIT(stream, (gen_qk_norm_rope_gate_kernel<H, KVF, CH_, NRM_>), \
    dim3((int)M, nh), dim3(256), 0, (const __hip_bfloat16*)gen_p(qg), \
    (const __hip_bfloat16*)gen_p(k), (__hip_bfloat16*)gen_wp(qo), (__hip_bfloat16*)gen_wp(ko), \
    (__hip_bfloat16*)gen_wp(go), gen_p(wq), gen_p(wk), gen_p(cs), gen_p(po), (long)cs_rows, \
    (int)nq, (int)nkv, (int)rot, eps, wadd, (int)qg_pitch, (int)k_pitch, cs_f32, pos_i64, w_f32, \
    kvs)
#define GEN_QKG_L(H)                                                                                \
    do {                                                                                            \
      if (no_norm) {                                                                                \
        if (chain) GEN_QKG_E(H, r4dchain, false); else GEN_QKG_E(H, GenUnchained, false);          \
      } else {                                                                                      \
        if (chain) GEN_QKG_E(H, r4dchain, true);  else GEN_QKG_E(H, GenUnchained, true);           \
      }                                                                                             \
    } while (0)
  int emit_rc = RAD_OK;
  switch (hd) {
    case 64:  GEN_QKG_L(64); break;
    case 128: GEN_QKG_L(128); break;
    default:  GEN_QKG_L(256); break;
  }
#undef GEN_QKG_L
#undef GEN_QKG_E
  return emit_rc;
}

}  // namespace

extern "C" int gen_rad_qk_norm_rope_gate(const RadArgs* args, RadStream stream) {
  return qk_body<QK_KV_NONE>(args, stream, QkKvStore{});
}

extern "C" int gen_rad_qk_norm_rope_gate_kv_store(const RadArgs* args, RadStream stream) {
  const RadTensor* k  = gen_opt(args, QK_K);
  const RadTensor* qg = gen_opt(args, QK_QGATE);
  const RadTensor* v  = gen_opt(args, QK_V);
  const RadTensor* sm = gen_opt(args, QK_SLOT);
  const RadTensor* kv = gen_opt(args, QK_CACHE);
  if (!k || !v || !sm || !kv) return GEN_NO(RAD_E_INVAL);
  const char* kvd = gen_gets(args, "kv_dtype");
  const uint32_t want = kvd ? rad_dtype_parse(kvd) : (uint32_t)RAD_DT_INVALID;
  if (v->dtype != RAD_BF16 || sm->dtype != RAD_I32 || kv->dtype != want ||
      (kv->dtype != RAD_F8E4M3 && kv->dtype != RAD_BF16 && kv->dtype != RAD_I8))
    return GEN_NO(RAD_E_DTYPE);
  if (!gen_contig(sm) || !gen_contig(kv)) return GEN_NO(RAD_E_STRIDE);
  const bool i8 = kv->dtype == RAD_I8;

  const long long hd  = gen_geti_or(args, "head_dim", 0);
  const long long nkv = gen_geti_or(args, "n_head_kv", 0);
  const long long bs  = gen_geti_or(args, "block_size", 0);
  if (hd <= 0 || nkv <= 0 || bs <= 0) return GEN_NO(RAD_E_SHAPE);
  if (kv->rank != 4 || kv->shape[1] != nkv || kv->shape[2] != bs ||
      kv->shape[3] != (i8 ? 2 * hd + 4 : 2 * hd))
    return GEN_NO(RAD_E_SHAPE);
  const long long M = qg ? qg->shape[0] : k->shape[0];
  long long Mv = 0;
  const long long v_ld = gen_rows_pitch(v, nkv * hd, &Mv);
  if (v_ld < 0) return GEN_NO(RAD_E_STRIDE);
  if (Mv < M || gen_numel(sm) != M) return GEN_NO(RAD_E_SHAPE);

  const double ks = gen_getf(args, "k_scale", 1.0);
  const double vs = gen_getf(args, "v_scale", 1.0);
  if (!(ks > 0.0) || !(vs > 0.0)) return GEN_NO(RAD_E_INVAL);

  QkKvStore kvs{};
  kvs.v          = (const __hip_bfloat16*)gen_p(v);
  kvs.slot       = (const int32_t*)gen_p(sm);
  kvs.cache      = gen_wp(kv);
  kvs.v_pitch    = (int)v_ld;
  kvs.block_size = (int)bs;
  kvs.n_blocks   = (int)kv->shape[0];
  kvs.k_inv      = 1.0f / (float)ks;
  kvs.v_inv      = 1.0f / (float)vs;
  if (i8) return qk_body<QK_KV_I8>(args, stream, kvs);
  return kv->dtype == RAD_BF16 ? qk_body<QK_KV_BF16>(args, stream, kvs)
                               : qk_body<QK_KV_FP8>(args, stream, kvs);
}

extern "C" int gen_rad_qk_norm_rope_gate_kv_store_streamed(const RadArgs* args, RadStream stream) {
  const RadTensor* k   = gen_opt(args, QK_K);
  const RadTensor* qg  = gen_opt(args, QK_QGATE);
  const RadTensor* v   = gen_opt(args, QK_V);
  const RadTensor* sm  = gen_opt(args, QK_SLOT);
  const RadTensor* kv  = gen_opt(args, QK_CACHE);
  const RadTensor* res = gen_opt(args, QK_RES);
  const RadTensor* ho  = gen_opt(args, QK_HOST);
  const RadTensor* sb  = gen_opt(args, QK_SBLK);
  if (!k || !v || !sm || !kv || !res || !ho) return GEN_NO(RAD_E_INVAL);
  const char* kvd = gen_gets(args, "kv_dtype");
  const uint32_t want = kvd ? rad_dtype_parse(kvd) : (uint32_t)RAD_DT_INVALID;
  if (v->dtype != RAD_BF16 || sm->dtype != RAD_I32 || kv->dtype != want ||
      (kv->dtype != RAD_F8E4M3 && kv->dtype != RAD_BF16 && kv->dtype != RAD_I8) ||
      res->dtype != RAD_I32 || ho->dtype != RAD_U8 || (sb && sb->dtype != RAD_I32))
    return GEN_NO(RAD_E_DTYPE);
  if (!gen_contig(sm) || !gen_contig(kv) || !gen_contig(res) || !gen_contig(ho) ||
      ho->rank != 2 || (sb && !gen_contig(sb)))
    return GEN_NO(RAD_E_STRIDE);
  const bool i8 = kv->dtype == RAD_I8;

  const long long hd  = gen_geti_or(args, "head_dim", 0);
  const long long nkv = gen_geti_or(args, "n_head_kv", 0);
  const long long bs  = gen_geti_or(args, "block_size", 0);
  if (hd <= 0 || nkv <= 0 || bs <= 0) return GEN_NO(RAD_E_SHAPE);
  if (kv->rank != 4 || kv->shape[1] != nkv || kv->shape[2] != bs ||
      kv->shape[3] != (i8 ? 2 * hd + 4 : 2 * hd))
    return GEN_NO(RAD_E_SHAPE);
  const long long M = qg ? qg->shape[0] : k->shape[0];
  long long Mv = 0;
  const long long v_ld = gen_rows_pitch(v, nkv * hd, &Mv);
  if (v_ld < 0) return GEN_NO(RAD_E_STRIDE);
  if (Mv < M || gen_numel(sm) != M) return GEN_NO(RAD_E_SHAPE);

  const long long row    = i8 ? nkv * bs * (2 * hd + 4)
                               : nkv * bs * 2 * hd * (kv->dtype == RAD_BF16 ? 2 : 1);
  const long long blocks = ho->shape[0], slots = kv->shape[0];
  if (blocks <= 0 || slots <= 0 || row <= 0) return GEN_NO(RAD_E_SHAPE);
  if (ho->shape[1] != row || ho->stride[0] != row) return GEN_NO(RAD_E_STRIDE);
  if (gen_numel(res) < blocks) return GEN_NO(RAD_E_SHAPE);
  if (sb && gen_numel(sb) < slots) return GEN_NO(RAD_E_SHAPE);

  const double ks = gen_getf(args, "k_scale", 1.0);
  const double vs = gen_getf(args, "v_scale", 1.0);
  if (!(ks > 0.0) || !(vs > 0.0)) return GEN_NO(RAD_E_INVAL);

  QkKvStore kvs{};
  kvs.v          = (const __hip_bfloat16*)gen_p(v);
  kvs.slot       = (const int32_t*)gen_p(sm);
  kvs.cache      = gen_wp(kv);
  kvs.v_pitch    = (int)v_ld;
  kvs.block_size = (int)bs;
  kvs.n_blocks   = (int)slots;
  kvs.k_inv      = 1.0f / (float)ks;
  kvs.v_inv      = 1.0f / (float)vs;
  kvs.res        = (int32_t*)gen_wp(res);
  kvs.slot_block = sb ? (int32_t*)gen_wp(sb) : nullptr;
  kvs.host       = gen_wp(ho);
  kvs.blocks     = (int)blocks;
  if (i8) return qk_body<QK_KV_STREAMED_I8>(args, stream, kvs);
  return kv->dtype == RAD_BF16 ? qk_body<QK_KV_STREAMED_BF16>(args, stream, kvs)
                               : qk_body<QK_KV_STREAMED>(args, stream, kvs);
}

extern "C" int gen_rad_rope_table(const RadArgs* args, RadStream stream) {
  const RadTensor* po = gen_opt(args, 0);
  const RadTensor* cs = gen_opt(args, 1);
  if (!po || !cs) return GEN_NO(RAD_E_INVAL);
  if (!gen_contig(po) || !gen_contig(cs)) return GEN_NO(RAD_E_STRIDE);
  if (cs->dtype != RAD_F32 && cs->dtype != RAD_BF16) return GEN_NO(RAD_E_DTYPE);
  if (po->dtype != RAD_I32 && po->dtype != RAD_I64) return GEN_NO(RAD_E_DTYPE);

  const long long M   = gen_numel(po);
  const long long rot = gen_geti_or(args, "rot", 0);
  if (M < 1 || rot < 2 || (rot & 1)) return GEN_NO(RAD_E_SHAPE);
  if (gen_numel(cs) % rot) return GEN_NO(RAD_E_SHAPE);

  const long long head_dim = gen_geti_or(args, "head_dim", 0);
  const char* lad = gen_gets(args, "ladder");
  long long den = rot;
  if (lad) {
    if (!std::strcmp(lad, "head")) {
      if (head_dim <= 0) return GEN_NO(RAD_E_SHAPE);
      den = head_dim;
    } else if (std::strcmp(lad, "rotary")) {
      return GEN_NO(RAD_E_UNSUPPORTED);
    }
  }

  const float theta  = (float)gen_getf(args, "theta", 10000.0);
  const float rscale = (float)gen_getf(args, "scale", 1.0);
  const RadYarn yarn = rad_yarn_args(args);
  if (!rad_yarn_valid(yarn) || (yarn.factor != 0.0f && rscale != 1.0f)) return GEN_NO(RAD_E_INVAL);
#define GEN_RT(CH_)                                                                              \
  GEN_EMIT(stream, gen_qk_rope_table_kernel<CH_>, dim3((int)M), dim3(64), 0,                     \
           gen_p(po), gen_wp(cs), (long)(gen_numel(cs) / rot), (int)rot, (int)den, theta,        \
           rscale, cs->dtype == RAD_F32 ? 1 : 0, po->dtype == RAD_I64 ? 1 : 0, yarn)
  const int rc = gen_geti_or(args, "chain", 0) != 0 && M <= 64 ? GEN_RT(r4dchain)
                                                               : GEN_RT(GenUnchained);
#undef GEN_RT
  return rc;
}
