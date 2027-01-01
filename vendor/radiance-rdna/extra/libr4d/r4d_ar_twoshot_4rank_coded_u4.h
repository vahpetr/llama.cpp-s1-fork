#pragma once
// r4d_ar_twoshot_4rank_coded_u4.h: zero-spill, zero-LDS-barrier 4-rank two-shot P2P all-reduce
// using the 100% bit-exact lossless 12.125-bit BF16 exponent-delta codec (r4d_ar_arc.h) packed in
// 4-iteration coalesced uint4 bursts (1,024 BF16 elems = 3 x uint4 + 1 x uint4 bases per wave).
//
// Eliminates all 18 ds_bpermute payload transpose shuffles per 8 elements and replaces scalar 4-byte
// PCIe BAR stores/loads with coalesced 16-byte uint4 bursts while preserving exact BF16 bits
// (0.000000 wire quantization error, bit-identical to rank-ordered exact BF16 all-reduce).
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <cstdint>
#include <stdexcept>
#include <string>
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_ar_arc.h"
#include "r4d_ar_wide.h"
#include "r4d_ar_shards.h"
#include "r4d_chain.h"
#include "r4d_ar_wres.h"

namespace r4d_coded4 {

static constexpr int kGroup      = 64;
static constexpr int kEpl        = 8;
static constexpr int kLpg        = 8;
static constexpr int kWave       = 32;
static constexpr int kGpw        = 4;
static constexpr int kCg         = 16;          // 16 groups = 1024 BF16 elems = 128 int4 / wave-chunk
static constexpr int kNu4        = 3;           // 3 x uint4 payload per lane
static constexpr int kPayBytes   = kNu4 * kWave * 16;   // 1536 B
static constexpr int kBaseBytes  = kCg;                 // 16 B (1 x uint4 per wave-chunk)
static constexpr int kSpillBytes = 4 * kWave * 4;       // 512 B (128 u32 v.w, touched only on base==0xFF)
static constexpr int kChunkBytes = kPayBytes + kBaseBytes + kSpillBytes; // 2064 B (16.125 B/int4)

struct ShardOff {
  int off[5];
  int sh_max;
  int sc_max;
};

__device__ __forceinline__ void unpack_bf16_add(int4 raw, float* acc) {
  const unsigned w[4] = {(unsigned)raw.x, (unsigned)raw.y, (unsigned)raw.z, (unsigned)raw.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    acc[2 * j]     += __uint_as_float((w[j] & 0xFFFFu) << 16);
    acc[2 * j + 1] += __uint_as_float(w[j] & 0xFFFF0000u);
  }
}

__device__ __forceinline__ int4 pack_bf16_f32(const float* v) {
  int4 o;
  o.x = (int)bf16_pack_hi(bf16_hi_rne_nan(v[0]), bf16_hi_rne_nan(v[1]));
  o.y = (int)bf16_pack_hi(bf16_hi_rne_nan(v[2]), bf16_hi_rne_nan(v[3]));
  o.z = (int)bf16_pack_hi(bf16_hi_rne_nan(v[4]), bf16_hi_rne_nan(v[5]));
  o.w = (int)bf16_pack_hi(bf16_hi_rne_nan(v[6]), bf16_hi_rne_nan(v[7]));
  return o;
}

__device__ __forceinline__ unsigned pack_wave_bases(unsigned base) {
  // Use __shfl_xor rather than DPP/permlanex16: only lane 0 consumes the packed word, and the
  // compiler may sink a pure DPP chain under the lane-0 branch where partner lanes are inactive.
  const unsigned b01 = base | (__shfl_xor(base, 8, 32) << 8);
  return b01 | (__shfl_xor(b01, 16, 32) << 16);
}

// Zero-LDS DPP16 lossless 12-bit BF16 ARC encoder (bit-identical to r4d_arc_enc in r4d_ar_arc.h,
// replacing 9 LDS ds_bpermute round-trips with 3 single-cycle packed DPP16 ROW_XMASK ops).
__device__ __forceinline__ R4dArcEnc r4d_arc_enc_dpp(int4 v, bool valid) {
  const unsigned d[4] = {(unsigned)v.x, (unsigned)v.y, (unsigned)v.z, (unsigned)v.w};
  unsigned u8[8], e8[8];
  unsigned emin = 255u, emax = 0u, bad = 0u;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    u8[2 * j]     = d[j] & 0xffffu;
    u8[2 * j + 1] = d[j] >> 16;
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const unsigned u = u8[i];
    const unsigned e = (u >> 7) & 0xffu, m = u & 0x7fu;
    e8[i] = e;
    const unsigned e_lo = e ? e : 255u;
    emin = e_lo < emin ? e_lo : emin;
    emax = e > emax ? e : emax;
    bad |= (unsigned)(e == 0u && m != 0u) | (unsigned)(e == 255u);
  }
  if (!valid) { emin = 255u; emax = 0u; bad = 0u; }
  unsigned pk = (emin << 16) | (emax << 8) | bad;
  auto fold = [&](unsigned o) {
    const unsigned oe = o >> 16, ox = (o >> 8) & 0xffu, ob = o & 1u;
    emin = oe < emin ? oe : emin;
    emax = ox > emax ? ox : emax;
    bad |= ob;
    pk = (emin << 16) | (emax << 8) | bad;
  };
  fold(r4d_xor_lane_u32<1>(pk));
  fold(r4d_xor_lane_u32<2>(pk));
  fold(r4d_xor_lane_u32<4>(pk));
  R4dArcEnc r;
  const unsigned base = emin == 255u ? 1u : emin;
  r.base = (bad || emax > base + 14u) ? 0xFFu : base;
  const unsigned one_m_base = 1u - base;
  unsigned c[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const unsigned u = u8[i], e = e8[i];
    c[i] = ((u & 0x8000u) >> 4) | ((u & 0x7fu) << 4) | (e ? (e + one_m_base) & 15u : 0u);
  }
  r.w[0] = c[0] | (c[1] << 12) | (c[2] << 24);
  r.w[1] = (c[2] >> 8) | (c[3] << 4) | (c[4] << 16) | (c[5] << 28);
  r.w[2] = (c[5] >> 4) | (c[6] << 8) | (c[7] << 20);
  return r;
}

__device__ __forceinline__ int4 r4d_arc_dec_fast(unsigned w0, unsigned w1, unsigned w2,
                                                 unsigned base) {
  unsigned c[8];
  c[0] = w0 & 0xfffu; c[1] = (w0 >> 12) & 0xfffu; c[2] = (w0 >> 24) | ((w1 & 0xfu) << 8);
  c[3] = (w1 >> 4) & 0xfffu; c[4] = (w1 >> 16) & 0xfffu; c[5] = (w1 >> 28) | ((w2 & 0xffu) << 4);
  c[6] = (w2 >> 8) & 0xfffu; c[7] = w2 >> 20;
  const unsigned bm1 = base - 1u;
  unsigned u[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const unsigned ci = c[i], off = ci & 15u;
    u[i] = ((ci & 0x800u) << 4) | ((off ? bm1 + off : 0u) << 7) | ((ci >> 4) & 0x7fu);
  }
  int4 v;
  v.x = (int)(u[0] | (u[1] << 16)); v.y = (int)(u[2] | (u[3] << 16));
  v.z = (int)(u[4] | (u[5] << 16)); v.w = (int)(u[6] | (u[7] << 16));
  return v;
}

struct Wres4Args {
  const int4*     u2_4;
  unsigned short* s_buf;
  const void*     wl;
  const void*     rl;
  long            sld;
  long            wst;
  long            rst;
  int             n;
  int             n8;
  uint32_t        inv_n8;
  int             ns;
  int             wbf16;
  int             rbf16;
  float           mf;
  int             pad_;
};
static_assert(sizeof(Wres4Args) == 88, "Wres4Args layout padding");

template <bool PIECED, class CH = R4dUnchained, bool WRES = false>
__global__ void twoshot_4rank_coded_u4_kernel(
    const int4* __restrict__ in4, R4DArWidePeers<char, 3> peers, const char* my_base,
    unsigned int* __restrict__ my_flags, int4* __restrict__ out4,
    unsigned int* __restrict__ seq_ctrs, ShardOff sh, long slot_stride_bytes,
    long base_off_bytes, long shad_off_bytes, long b_off_bytes, int rank, int drain, int acq,
    int pub, long long* gate, unsigned int* gate_ctr, int pieces_arg, Wres4Args wres = {}) {
  if constexpr (CH::on) r4d_chain_wait();
  constexpr int WS = 4;
  constexpr int NPEERS = 3;
  const int pieces = PIECED ? pieces_arg : 1;
  const int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x, nt = blockDim.x;
  const int lane  = tid & (kWave - 1);
  const int wid   = tid >> 5;
  const int nwarp = nt >> 5;
  const int lig   = lane & (kLpg - 1);
  const int gw    = lane >> 3;

  __shared__ unsigned int s_seq, s_slot;

  const long long gate_word = r4d_ar_link_word(gate, (unsigned int)tid);
  r4d_ar_seq_take(seq_ctrs, R4D_AR_WIDE_MAX_BLOCKS, s_seq, s_slot, (unsigned int)pieces);
  const unsigned int v0 = 2u * s_seq - 1u;
  const int parity = (int)s_slot;

  const int sc_max = sh.sc_max;
  const int cpb = (sc_max + nb - 1) / nb;
  const int cA = b * cpb;
  const int cB = (cA + cpb < sc_max) ? (cA + cpb) : sc_max;
  const int pc = PIECED ? ((cpb + pieces - 1) / pieces) : cpb;

  char* pslot[NPEERS];
#pragma unroll
  for (int p = 0; p < NPEERS; ++p)
    pslot[p] = peers.scratch[p] + ((size_t)parity * WS + rank) * (size_t)slot_stride_bytes;

  const int my_g_len = sh.off[rank + 1] - sh.off[rank];
  const int my_c_len = (my_g_len + kCg - 1) / kCg;
  const int4* my_in  = in4  + (size_t)sh.off[rank] * kLpg;
  int4*       my_out = out4 + (size_t)sh.off[rank] * kLpg;

  R4dArWresCoeff wcoef;
  if constexpr (WRES) {
    r4d_ar_wres_load_coeffs(wres.wl, wres.rl, wres.ns, wres.wbf16, wres.wst,
                            wres.rbf16, wres.rst, wres.mf, wcoef);
  }
  auto wres_store = [&](size_t idx, int4 val) {
    if constexpr (WRES) {
      const uint32_t u = (uint32_t)idx;
      const uint32_t n8 = (uint32_t)wres.n8;
      uint32_t row = __umulhi(u, wres.inv_n8);
      if (row * n8 > u) --row;
      while ((row + 1u) * n8 <= u) ++row;
      const int col = (int)((u - row * n8) << 3);
      r4d_ar_wres_word(wres.s_buf, (int)row, col, wres.n, wres.ns, wres.sld, val, wcoef);
    }
  };

  // ---- Phase 1: streaming lossless 12.125b ARC encode + coalesced uint4 push into Region A
  auto push1 = [&](int j) {
    const int pA = PIECED ? (cA + j * pc) : cA;
    const int pB = PIECED ? (pA + pc < cB ? pA + pc : cB) : cB;
    for (int i = 0; i < NPEERS; ++i) {
      const int p = (i + rank) % NPEERS;
      const int owner = peers.rank[p];
      const int g_len = sh.off[owner + 1] - sh.off[owner];
      const int c_len = (g_len + kCg - 1) / kCg;
      const int cE = pB < c_len ? pB : c_len;
      if (pA >= cE) continue;
      const int4* src = in4 + (size_t)sh.off[owner] * kLpg;
      uint4* dst_pay = (uint4*)pslot[p];
      uint4* dst_base = (uint4*)(pslot[p] + base_off_bytes);
      unsigned int* dst_spill = (unsigned int*)(pslot[p] + shad_off_bytes);
      for (int c = pA + wid; c < cE; c += nwarp) {
        const long cbase = (long)c * (kNu4 * kWave) + lane;
        auto enc_t = [&](int t, unsigned& b32) -> R4dArcEnc {
          const int g = c * kCg + t * kGpw + gw;
          const bool live = (g < g_len);
          const int4 v = live
              ? (WRES ? r4d_ar_wres_u_word(in4, wres.u2_4, (int)((size_t)(sh.off[owner] + g) * kLpg + lig))
                      : src[(size_t)g * kLpg + lig])
              : make_int4(0, 0, 0, 0);
          R4dArcEnc e = r4d_arc_enc_dpp(v, live);
          b32 = pack_wave_bases(e.base);
          if (live && e.base == 0xFFu) {
            e.w[0] = (unsigned)v.x; e.w[1] = (unsigned)v.y; e.w[2] = (unsigned)v.z;
            dst_spill[((size_t)c * 4 + t) * kWave + lane] = (unsigned)v.w;
          }
          return e;
        };
        unsigned b0, b1, b2, b3;
        const R4dArcEnc e0 = enc_t(0, b0);
        const R4dArcEnc e1 = enc_t(1, b1);
        dst_pay[cbase + 0 * kWave] = make_uint4(e0.w[0], e0.w[1], e0.w[2], e1.w[0]);
        const R4dArcEnc e2 = enc_t(2, b2);
        dst_pay[cbase + 1 * kWave] = make_uint4(e1.w[1], e1.w[2], e2.w[0], e2.w[1]);
        const R4dArcEnc e3 = enc_t(3, b3);
        dst_pay[cbase + 2 * kWave] = make_uint4(e2.w[2], e3.w[0], e3.w[1], e3.w[2]);
        if (lane == 0) dst_base[c] = make_uint4(b0, b1, b2, b3);
      }
    }
  };

  // ---- Phase 2: lossless decode + rank-ordered FP32 sum + BF16 round + re-encode + push Region B
  auto reduce2 = [&](int j) {
    const int pA = PIECED ? (cA + j * pc) : cA;
    const int pB = PIECED ? (pA + pc < cB ? pA + pc : cB) : cB;
    const int cE = pB < my_c_len ? pB : my_c_len;
    if (pA < cE) {

    const uint4*        peer_pay[WS];
    const uint4*        peer_base[WS];
    const unsigned int* peer_spill[WS];
#pragma unroll
    for (int r = 0; r < WS; ++r) {
      const char* base = my_base + ((size_t)parity * WS + r) * (size_t)slot_stride_bytes;
      peer_pay[r]   = (const uint4*)base;
      peer_base[r]  = (const uint4*)(base + base_off_bytes);
      peer_spill[r] = (const unsigned int*)(base + shad_off_bytes);
    }

    for (int c = pA + wid; c < cE; c += nwarp) {
      const long cbase = (long)c * (kNu4 * kWave) + lane;
      uint4 pbase[NPEERS];
      uint32_t zv = 0u;
#if defined(__HIP_DEVICE_COMPILE__)
      asm("" : "+v"(zv));
#endif
#pragma unroll
      for (int p = 0; p < NPEERS; ++p) {
        const uint4* bp = (const uint4*)((const char*)(peer_base[peers.rank[p]] + c) + zv);
        pbase[p] = *bp;
      }

      auto push_u4 = [&](int u, uint4 q) {
#pragma unroll
        for (int i = 0; i < NPEERS; ++i) {
          const int p = (i + rank) % NPEERS;
          ((uint4*)(pslot[p] + b_off_bytes))[cbase + u * kWave] = q;
        }
      };

      auto do_t = [&](int t, const unsigned int w0[NPEERS], const unsigned int w1[NPEERS],
                      const unsigned int w2[NPEERS], unsigned& b32_out) -> R4dArcEnc {
        const int g = c * kCg + t * kGpw + gw;
        const bool live = (g < my_g_len);
        float acc[kEpl];
#pragma unroll
        for (int e = 0; e < kEpl; ++e) acc[e] = 0.f;
        if (live) {
          const size_t sh_idx = ((size_t)c * 4 + t) * kWave + lane;
#pragma unroll
          for (int r = 0; r < WS; ++r) {
            int4 v;
            if (r == rank) {
              v = WRES ? r4d_ar_wres_u_word(in4, wres.u2_4, (int)((size_t)(sh.off[rank] + g) * kLpg + lig))
                       : my_in[(size_t)g * kLpg + lig];
            } else {
              const int pi = (r < rank) ? r : (r - 1);
              const unsigned bw = (t == 0) ? pbase[pi].x :
                                  (t == 1) ? pbase[pi].y :
                                  (t == 2) ? pbase[pi].z : pbase[pi].w;
              const unsigned base = (bw >> (gw * 8)) & 0xFFu;
              if (base == 0xFFu) {
                v = make_int4((int)w0[pi], (int)w1[pi], (int)w2[pi], (int)peer_spill[r][sh_idx]);
              } else {
                v = r4d_arc_dec_fast(w0[pi], w1[pi], w2[pi], base);
              }
            }
            unpack_bf16_add(v, acc);
          }
        }
        const int4 o = live ? pack_bf16_f32(acc) : make_int4(0, 0, 0, 0);
        if (live) {
          if constexpr (WRES) wres_store((size_t)(sh.off[rank] + g) * kLpg + lig, o);
          else                my_out[(size_t)g * kLpg + lig] = o;
        }
        R4dArcEnc e = r4d_arc_enc_dpp(o, live);
        b32_out = pack_wave_bases(e.base);
        if (live && e.base == 0xFFu) {
          e.w[0] = (unsigned)o.x; e.w[1] = (unsigned)o.y; e.w[2] = (unsigned)o.z;
          const size_t sh_idx = ((size_t)c * 4 + t) * kWave + lane;
#pragma unroll
          for (int i = 0; i < NPEERS; ++i) {
            const int p = (i + rank) % NPEERS;
            ((unsigned int*)(pslot[p] + b_off_bytes + shad_off_bytes))[sh_idx] = (unsigned)o.w;
          }
        }
        return e;
      };

      uint4 qA[NPEERS], qB[NPEERS];
      unsigned int w0[NPEERS], w1[NPEERS], w2[NPEERS];
      unsigned b0, b1, b2, b3;
#pragma unroll
      for (int p = 0; p < NPEERS; ++p) {
        qA[p] = peer_pay[peers.rank[p]][cbase + 0 * kWave];
        qB[p] = peer_pay[peers.rank[p]][cbase + 1 * kWave];
      }
      for (int p = 0; p < NPEERS; ++p) { w0[p] = qA[p].x; w1[p] = qA[p].y; w2[p] = qA[p].z; }
      const R4dArcEnc e0 = do_t(0, w0, w1, w2, b0);
      for (int p = 0; p < NPEERS; ++p) { w0[p] = qA[p].w; w1[p] = qB[p].x; w2[p] = qB[p].y; }
      const R4dArcEnc e1 = do_t(1, w0, w1, w2, b1);
      push_u4(0, make_uint4(e0.w[0], e0.w[1], e0.w[2], e1.w[0]));
#pragma unroll
      for (int p = 0; p < NPEERS; ++p) qA[p] = peer_pay[peers.rank[p]][cbase + 2 * kWave];
      for (int p = 0; p < NPEERS; ++p) { w0[p] = qB[p].z; w1[p] = qB[p].w; w2[p] = qA[p].x; }
      const R4dArcEnc e2 = do_t(2, w0, w1, w2, b2);
      push_u4(1, make_uint4(e1.w[1], e1.w[2], e2.w[0], e2.w[1]));
      for (int p = 0; p < NPEERS; ++p) { w0[p] = qA[p].y; w1[p] = qA[p].z; w2[p] = qA[p].w; }
      const R4dArcEnc e3 = do_t(3, w0, w1, w2, b3);
      push_u4(2, make_uint4(e2.w[2], e3.w[0], e3.w[1], e3.w[2]));
      if (lane == 0) {
        const uint4 bu = make_uint4(b0, b1, b2, b3);
#pragma unroll
        for (int i = 0; i < NPEERS; ++i) {
          const int p = (i + rank) % NPEERS;
          ((uint4*)(pslot[p] + b_off_bytes + base_off_bytes))[c] = bu;
        }
      }
    }
    }
  };

  // ---- Phase 3: streaming local lossless decode -> out4
  auto assemble_range = [&](int pA, int pB) {
    for (int p = 0; p < NPEERS; ++p) {
      const int owner = peers.rank[p];
      const int g_len = sh.off[owner + 1] - sh.off[owner];
      const int c_len = (g_len + kCg - 1) / kCg;
      const int cE = pB < c_len ? pB : c_len;
      if (pA >= cE) continue;
      const char* baseB = my_base +
          ((size_t)parity * WS + owner) * (size_t)slot_stride_bytes + b_off_bytes;
      const uint4*        src_pay   = (const uint4*)baseB;
      const uint4*        src_base  = (const uint4*)(baseB + base_off_bytes);
      const unsigned int* src_spill = (const unsigned int*)(baseB + shad_off_bytes);
      int4* dst = out4 + (size_t)sh.off[owner] * kLpg;
      for (int c = pA + wid; c < cE; c += nwarp) {
        const long cbase = (long)c * (kNu4 * kWave) + lane;
        uint32_t zv = 0u;
#if defined(__HIP_DEVICE_COMPILE__)
        asm("" : "+v"(zv));
#endif
        const uint4 bu = *(const uint4*)((const char*)(src_base + c) + zv);
        auto dec_t = [&](int t, unsigned bw, unsigned int w0, unsigned int w1, unsigned int w2) {
          const int g = c * kCg + t * kGpw + gw;
          if (g < g_len) {
            const unsigned base = (bw >> (gw * 8)) & 0xFFu;
            int4 v;
            if (base == 0xFFu) {
              v = make_int4((int)w0, (int)w1, (int)w2,
                            (int)src_spill[((size_t)c * 4 + t) * kWave + lane]);
            } else {
              v = r4d_arc_dec_fast(w0, w1, w2, base);
            }
            if constexpr (WRES) wres_store((size_t)(sh.off[owner] + g) * kLpg + lig, v);
            else                dst[(size_t)g * kLpg + lig] = v;
          }
        };
        const uint4 q0 = src_pay[cbase + 0 * kWave];
        const uint4 q1 = src_pay[cbase + 1 * kWave];
        dec_t(0, bu.x, q0.x, q0.y, q0.z);
        dec_t(1, bu.y, q0.w, q1.x, q1.y);
        const uint4 q2 = src_pay[cbase + 2 * kWave];
        dec_t(2, bu.z, q1.z, q1.w, q2.x);
        dec_t(3, bu.w, q2.y, q2.z, q2.w);
      }
    }
  };

  push1(0);
  r4d_ar_handshake<WS>(peers, my_flags, b, rank, v0, drain, acq, pub);
  for (int j = 0; j < pieces; ++j) {
    reduce2(j);
    if (j + 1 < pieces) push1(j + 1);
    if constexpr (PIECED) {
      if (j > 0) {
        r4d_ar_publish<WS>(peers, b, rank, v0 + 1u + (unsigned int)j, drain, pub);
        const int aA = cA + (j - 1) * pc;
        const int aB = aA + pc < cB ? aA + pc : cB;
        assemble_range(aA, aB);
        r4d_ar_await<WS>(peers, my_flags, b, v0 + 1u + (unsigned int)j, acq);
      } else {
        r4d_ar_handshake<WS>(peers, my_flags, b, rank, v0 + 1u + (unsigned int)j, drain, acq, pub);
      }
    } else {
      r4d_ar_handshake<WS>(peers, my_flags, b, rank, v0 + 1u + (unsigned int)j, drain, acq, pub);
    }
  }
  r4d_ar_link_landed(gate, gate_word, gate_ctr, (unsigned int)nb, (unsigned int)tid);
  if constexpr (PIECED) {
    const int aA = cA + (pieces - 1) * pc;
    const int aB = aA + pc < cB ? aA + pc : cB;
    assemble_range(aA, aB);
  } else {
    assemble_range(cA, cB);
  }
  if constexpr (CH::on) r4d_chain_done();
}

static inline bool coded_u4_fits_slot(long n_elem, long slot_stride_bytes, const int* shard_weights = nullptr) {
  if (n_elem < kGroup || n_elem % kGroup != 0) return false;
  long off[5];
  const long sg_l = r4d_ar_shard_table(n_elem / kGroup, 4, shard_weights, off);
  const long sc_max = (sg_l + kCg - 1) / kCg;
  const long b_off = ((sc_max * (long)kChunkBytes) + 255L) & ~255L;
  return 2 * b_off <= slot_stride_bytes;
}

static void launch_4rank_coded_u4(const long* peer_scratch, const long* peer_flags,
                                  long my_scratch, long my_flags, long seq_ctrs,
                                  long slot_stride_bytes, long inp, long out, long n_elem,
                                  long dtype, long rank, long stream_i, long nblocks,
                                  long nthreads, long drain, long acq, long pub, long gate,
                                  long gate_ctr, const int* shard_weights, long pieces,
                                  bool chain = false, bool use_wres = false,
                                  Wres4Args wres = {}) {
  constexpr int WS = 4;
  constexpr int NPEERS = 3;
  if (rank < 0 || rank >= WS) throw std::runtime_error("coded_u4 ar: rank out of range");
  if (dtype != 0) throw std::runtime_error("coded_u4 ar: only bf16 payloads");
  if (n_elem % kGroup != 0) throw std::runtime_error("coded_u4 ar: n_elem must be multiple of 64");
  const long n_groups = n_elem / kGroup;
  if (n_groups < 1) throw std::runtime_error("coded_u4 ar: empty message");

  long off[WS + 1];
  const long sg_l = r4d_ar_shard_table(n_groups, WS, shard_weights, off);
  ShardOff sh{};
  for (int s = 0; s <= WS; ++s) sh.off[s] = (int)off[s];
  sh.sh_max = (int)sg_l;
  sh.sc_max = (int)((sg_l + kCg - 1) / kCg);

  const long pay_bytes  = (long)sh.sc_max * kPayBytes;
  const long base_off   = pay_bytes;
  const long base_bytes = (long)sh.sc_max * kBaseBytes;
  const long shad_off   = base_off + base_bytes;
  const long shad_bytes = (long)sh.sc_max * kSpillBytes;
  const long b_off      = (shad_off + shad_bytes + 255L) & ~255L;
  if (2 * b_off > slot_stride_bytes)
    throw std::runtime_error("coded_u4 ar: slot stride " + std::to_string(slot_stride_bytes) +
                             " too small (needs " + std::to_string(2 * b_off) + ")");

  int nb = (int)nblocks;
  if (nb < 1) nb = R4D_AR_NB_DESIGN;
  if (nb > sh.sc_max) nb = sh.sc_max;
  if (nb > R4D_AR_WIDE_MAX_BLOCKS) nb = R4D_AR_WIDE_MAX_BLOCKS;
  int nt = (int)nthreads;
  if (nt < 64) nt = 64;
  if (nt > 1024) nt = 1024;
  nt = (nt / 32) * 32;

  if (pieces < 1 || pieces > R4D_AR_TS_MAX_PIECES)
    throw std::runtime_error("coded_u4 ar: pieces out of range");
  const long chunks_a_block = (sh.sc_max + nb - 1) / nb;
  const int np = (int)(pieces < chunks_a_block ? pieces : chunks_a_block);

  R4DArWidePeers<char, NPEERS> peers{};
  for (int i = 0; i < NPEERS; ++i) {
    if (!peer_scratch[i] || !peer_flags[i])
      throw std::runtime_error("coded_u4 ar: null peer scratch/flag pointer");
    peers.scratch[i] = (char*)peer_scratch[i];
    peers.flags[i]   = (unsigned int*)peer_flags[i];
    peers.rank[i]    = (i < (int)rank) ? i : i + 1;
  }

  const long slot_bytes = 2L * WS * slot_stride_bytes;
  const long flag_bytes = (long)nb * WS * (long)sizeof(unsigned int);
  r4d_ar_check_extent(my_scratch, slot_bytes, "coded_u4 ar", "my_scratch");
  r4d_ar_check_extent(my_flags, flag_bytes, "coded_u4 ar", "my_flags");
  r4d_ar_check_extent(seq_ctrs, 2L * R4D_AR_WIDE_MAX_BLOCKS * (long)sizeof(unsigned int),
                      "coded_u4 ar", "seq_ctrs");
  for (int i = 0; i < NPEERS; ++i) {
    r4d_ar_check_extent(peer_scratch[i], slot_bytes, "coded_u4 ar", "peer scratch");
    r4d_ar_check_extent(peer_flags[i], flag_bytes, "coded_u4 ar", "peer flags");
  }

  RadStream st = (RadStream)stream_i;
#define R4D_CODED4_EMIT(PIECED_, CH_, WRES_, NP_)                                                  \
  R4D_EMIT(st, (twoshot_4rank_coded_u4_kernel<PIECED_, CH_, WRES_>), dim3((unsigned)nb),           \
           dim3((unsigned)nt), 0, (const int4*)inp, peers, (const char*)my_scratch,                \
           (unsigned int*)my_flags, (int4*)out, (unsigned int*)seq_ctrs, sh, slot_stride_bytes,    \
           base_off, shad_off, b_off, (int)rank, (int)drain, (int)acq, (int)pub,                   \
           (long long*)gate, (unsigned int*)gate_ctr, (int)(NP_), wres)
  int rc = 0;
  if (use_wres) {
    rc = (np > 1)
        ? (chain ? R4D_CODED4_EMIT(true, r4dchain, true, np) : R4D_CODED4_EMIT(true, R4dUnchained, true, np))
        : (chain ? R4D_CODED4_EMIT(false, r4dchain, true, 1) : R4D_CODED4_EMIT(false, R4dUnchained, true, 1));
  } else {
    rc = (np > 1)
        ? (chain ? R4D_CODED4_EMIT(true, r4dchain, false, np) : R4D_CODED4_EMIT(true, R4dUnchained, false, np))
        : (chain ? R4D_CODED4_EMIT(false, r4dchain, false, 1) : R4D_CODED4_EMIT(false, R4dUnchained, false, 1));
  }
#undef R4D_CODED4_EMIT
  if (rc != RAD_OK) throw std::runtime_error("coded_u4 ar: R4D_EMIT failed");
}

} // namespace r4d_coded4
