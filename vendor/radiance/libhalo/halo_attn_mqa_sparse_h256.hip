/* halo_attn_mqa_sparse_h256.hip -- mqa_attn_sparse at head_dim 256 for AMD gfx1151 (RDNA 3.5,
 * wave32): NemoChonk's sparse MQA core (libref/ref_sdsa.cpp, nemochonk-ref/spec/attention.md §3,
 * §5.1, §7).
 *
 * Every query row r attends, in each of its heads, to the slots slots[r, 0 .. length[r]) of a
 * cache with one K/V head: bf16 [K 256 | V 256] (kv_store at n_head_kv 1) or the 528-byte FP8 row
 * of kv_store_fp8ds (`kv_dtype` fp8_ds). No positions; a negative or out-of-range slot is skipped
 * and a row with no live slot is zero.
 *
 * Layout (gfx1151 wave32 WMMA). One workgroup (4 waves, 128 threads) takes a row, a group of up to
 * 16 heads and a chunk of its slot list. Wave sl owns dims 64 sl .. + 63 of D for both
 * S^T = K Q^T and O^T = V^T P^T on wave32 v_wmma_f32_16x16x16_bf16 (v16bf A/B fragments hold all
 * 16 k-elements in both wave halves; D accumulator v8f element e in lane L holds
 * D[2*e + (L >> 4)][L & 15], interleaved by parity across half-waves).
 *
 * Fetch and LDS staging. Each wave fetches 8 consecutive keys (`sl * 8 + 0..7` for fp8_ds,
 * `sl * 4 + 0..3` for bf16) with one coalesced lane-0..7/0..3 vector slot load, one lane-0..7
 * float4 scale load (32-bit byte offsets on flat caches under 4 GiB), and coalesced 512-byte
 * global_load_b128 row reads (32 lanes x 16 B).
 *
 * For fp8_ds, a 32-key tile keeps separate K (8192 B, 16-byte XOR-swizzled for conflict-free
 * ds_store_b128 / ds_load_b128) and sub-tile-contiguous V^T (8192 B, 32-lane transposed via
 * permlanex16 + v_perm_b32 into conflict-free ds_store_b32 / ds_load_b128 where each 16-byte load
 * delivers all 16 keys of a sub-tile), plus parity-major sK/sV scale buffers (aligned float4 reads
 * matching gfx1151's interleaved 2*e + hh accumulator rows; sK double-buffered for H <= 8) and
 * double-buffered parity-packed valid masks (32 B). Since gfx1151 has no hardware fp8 convert
 * instructions and bf16 WMMA flushes bf16 subnormals, E4M3 codes widen through f16 + v_cvt_f32_f16
 * into exact non-subnormal bf16 values scaled by 2^-8, with 2^8 folded into the per-128 K and V
 * scales (exact power of two, preserving all E4M3 subnormals). Total LDS is 21280 B for heads <= 8
 * and 25120 B for > 8 heads; the dead s_k buffer is reused for fused FWHT-128 epilogue staging.
 *
 * For bf16 caches, a 16-key tile shares an 8448 B K/V^T union (10512 B at heads <= 8, 12560 B at
 * > 8 heads), issuing all K loads ahead of all V loads so V stays in flight across K staging and
 * QK WMMA.
 *
 * Numerics, as libref and the reference Triton kernels: f32 logits q.K * scale (Q and K bf16, the
 * products exact in the f32 WMMA sum), an exact base-2 online softmax (skipping rescaling when no
 * lane's tile max exceeds m), P rounded to bf16 (q's dtype) before the PV product while the
 * denominator sums the unrounded f32 P. Each wave's 64 dims lie inside one 128-wide FP8 scale
 * group, so its partial score folds `sK * scale * log2(e) * 2^8` at staging and its probabilities
 * fold `sV * 2^8` before bf16 rounding.
 *
 * Split. A launch of at most kSplitRows rows (decode, a short verify) cuts each slot list into
 * chunks of `chunk` slots, one workgroup a chunk, and merges the chunks' (m, l, O) partials in a
 * second kernel in chunk order; `chunk` depends on the slot list's width alone, so a row's bits do
 * not depend on M within that band. Up to kSplitRowsWide rows (a decode batch) the chunks are
 * kWideFactor times longer, the same partial count; past that (prefill), one workgroup a row and no
 * scratch. The scratch hook sizes the partials; a launch handed too little runs unsplit.
 */
#include "halo_common.h"
#include "halo_wmma.h"
#include "halo_q8.h"
#include "halo_args.h"
#include "halo_chain.h"
#include "halo_plugin.h"
#include "halo_emit.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

constexpr int   kD             = 256;          /* head_dim: K and V */
constexpr int   kWaves         = 4;
constexpr int   kThreads       = kWaves * 32;
constexpr int   kDW            = kD / kWaves;  /* dims a wave: 64 */
constexpr int   kVtGrpBf16     = 528;          /* 16 dims x 16 bf16 keys + 16 B pad (bank spread) */
constexpr int   kSplitRows     = 16;           /* rows a launch may have and split finely */
constexpr int   kSplitRowsWide = 64;           /* ... and split at all */
constexpr int   kWideFactor    = 4;            /* chunk length past kSplitRows, in fine chunks */
constexpr int   kMaxSplits     = 32;
constexpr int   kMinChunk      = 64;
constexpr int   kPart          = kD + 4;       /* floats a partial: O[256], m, l, pad */
constexpr int   kMergeThreads  = 32;           /* one wave per (row, head), one split per lane */
constexpr float kFp8E8Fix      = 256.0f;       /* 2^8: cancels 2^-8 from fp8x16_to_v16bf_e8 */

static_assert(kMaxSplits <= kMergeThreads, "merge kernel maps one split per lane");

typedef float        v4f_t   __attribute__((ext_vector_type(4)));
typedef unsigned int u32x2_t __attribute__((ext_vector_type(2)));

typedef __attribute__((address_space(1))) const halo_u32x4* g_cu32x4;
typedef __attribute__((address_space(1)))       halo_u32x4* g_u32x4;
typedef __attribute__((address_space(1)))       u32x2_t*    g_u32x2;
typedef __attribute__((address_space(1)))       uint32_t*   g_u32;
typedef __attribute__((address_space(1))) const v4f_t*      g_cf32x4;
typedef __attribute__((address_space(1)))       v4f_t*      g_f32x4;
typedef __attribute__((address_space(1))) const v2f*        g_cf32x2;
typedef __attribute__((address_space(1)))       v2f*        g_f32x2;
typedef __attribute__((address_space(1)))       float*      g_f32;
typedef __attribute__((address_space(1))) const int32_t*    g_ci32;

__device__ __forceinline__ int32_t mqa_vldg_i32(const int32_t* p) {
    uint32_t zv = 0u;
#if defined(__HIP_DEVICE_COMPILE__)
    asm("" : "+v"(zv));
#endif
    return *(const __attribute__((address_space(1))) int32_t*)((const uint8_t*)p + zv);
}

struct Meta {
    const uint16_t* q;
    const uint8_t*  kv;
    const int32_t*  slots;
    const int32_t*  len;
    uint16_t*       out;
    float*          part;
    int8_t*         oq;
    float*          os;
    long q_r, q_h, o_r, o_h, oq_r, os_r, kv_p, kv_t, sl_r, sl_c, ln_s;
    int  rows, heads, bs, max_sel, max_slots, splits, chunk, oq_g;
    float sscale;                            /* scale * log2(e) [* 256.0f for fp8_ds] */
    int  align_flags;                        /* b0: q 16B, b1: out 16B, b2: part 16B, b3: flat kv,
                                              * b4: sl_c == 1, b5: flat kv with 32-bit byte off */
};
static_assert(sizeof(Meta) <= RAD_CHAIN_KARG_OFF, "Meta overlaps chain record");

typedef const __attribute__((address_space(4))) Meta MetaKarg;
__device__ __forceinline__ MetaKarg* meta_karg() {
    MetaKarg* p = (MetaKarg*)__builtin_amdgcn_kernarg_segment_ptr();
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+s"(p));
#endif
    return p;
}

union alignas(16) KvTileBf16 {
    unsigned char k[16 * (kD * 2)];          /* 8192 B: 16 keys x 512 B bf16, 16B-swizzled by k & 7 */
    unsigned char vt[16 * kVtGrpBf16];       /* 8448 B: 16 dim-groups x (16 x 32 B + 16 B pad) */
    uint16_t      out[16 * kD];              /* 8192 B: unsplit epilogue bf16 staging for FWHT-128 */
};

static_assert(sizeof(KvTileBf16) == 8448, "unexpected bf16 KV LDS union size");

__device__ __forceinline__ float h16_to_f32(uint32_t bits16) {
    union { uint16_t u; _Float16 h; } c;
    c.u = (uint16_t)bits16;
    return (float)c.h;
}

/* Sixteen E4M3 codes (one 16-byte halo_u32x4) to a v16bf WMMA fragment, exact and never
 * bf16-subnormal (gfx1151 bf16 WMMA flushes bf16 subnormals to zero, which would drop E4M3
 * subnormals under raw shift-only decode). Each E4M3 code is placed into IEEE f16 (2^-8 low,
 * f16 bias 15 vs E4M3 bias 7, E4M3 subnormals landing as f16 subnormals), widened via
 * v_cvt_f32_f16 (which preserves f16 subnormals into normal f32 >= 2^-17), and packed into bf16
 * (exact: E4M3 has 3 mantissa bits). Caller folds kFp8E8Fix (256.0f) into the K and V scales. */
__device__ __forceinline__ v16bf fp8x16_to_v16bf_e8(halo_u32x4 q) {
    union { uint32_t u[8]; v16bf f; } r;
#pragma unroll
    for (int d = 0; d < 4; ++d) {
        const uint32_t v = q[d];
        const uint32_t h02 = ((v << 8) & 0x80008000u) | ((v << 7) & 0x3f803f80u);
        const uint32_t h13 = (v & 0x80008000u) | ((v >> 1) & 0x3f803f80u);
        const float f0 = h16_to_f32(h02);
        const float f2 = h16_to_f32(h02 >> 16);
        const float f1 = h16_to_f32(h13);
        const float f3 = h16_to_f32(h13 >> 16);
        r.u[2 * d + 0] = bf16_pack_hi(__float_as_uint(f0), __float_as_uint(f1));
        r.u[2 * d + 1] = bf16_pack_hi(__float_as_uint(f2), __float_as_uint(f3));
    }
    return r.f;
}

/* Assemble a 16-key v16bf fragment {k0, k1, ..., k14, k15} from this lane's 8 parity-interleaved
 * bf16 values (mine[i] = {k_{4i+hh}, k_{4i+2+hh}}) and partner lane l^16's 8 values. Both wave
 * halves receive the identical 16-key fragment in 4 v_permlanex16 + 8 v_perm_b32. */
__device__ __forceinline__ v16bf p16_from_interleaved(halo_u32x4 mine, int hh) {
    union { uint32_t u[8]; v16bf f; } r;
    const uint32_t sel_lo = hh ? 0x01000504u : 0x05040100u;
    const uint32_t sel_hi = hh ? 0x03020706u : 0x07060302u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t other = halo_xor_lane_u32<16>(mine[i]);
        r.u[2 * i + 0] = __builtin_amdgcn_perm(other, mine[i], sel_lo);
        r.u[2 * i + 1] = __builtin_amdgcn_perm(other, mine[i], sel_hi);
    }
    return r.f;
}

/* Value selects to avoid lvalue-array ternary lowering. */
__device__ __forceinline__ const uint8_t* pick_ptr(bool c, const uint8_t* a, const uint8_t* b) {
    return c ? a : b;
}
__device__ __forceinline__ uint32_t pick_u32(bool c, uint32_t a, uint32_t b) {
    return c ? a : b;
}

/* Cross-half lane swap (lane ^ 16) with fetch-inactive enabled so an active half can pull from an
 * inactive partner half without a separate select. */
__device__ __forceinline__ uint32_t swap16_fi_u32(uint32_t old_v, uint32_t src_v) {
    return (uint32_t)__builtin_amdgcn_permlanex16((int)old_v, (int)src_v,
                                                  0x76543210u, 0xFEDCBA98u, true, false);
}

/* Balanced fmaxf reductions so gfx11 lowers them to v_max3_f32. */
__device__ __forceinline__ float max8_f32(const float (&v)[8]) {
    const float a = fmaxf(fmaxf(v[0], v[1]), v[2]);
    const float b = fmaxf(fmaxf(v[3], v[4]), v[5]);
    const float c = fmaxf(fmaxf(v[6], v[7]), a);
    return fmaxf(b, c);
}
__device__ __forceinline__ float max4_f32(const float (&v)[4]) {
    return fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3]));
}

/* Cache row pointer for slot index `sl`, or null when negative or out of range. */
__device__ __forceinline__ const uint8_t* slot_to_row(const uint8_t* kv, long kv_p, long kv_t,
                                                      int bs, int max_slots, int align_flags,
                                                      int sl) {
    if ((uint32_t)sl >= (uint32_t)max_slots) return nullptr;
    if (align_flags & 8) return kv + (long)sl * kv_t;
    if (bs == 16)
        return kv + (long)(sl >> 4) * kv_p + (long)(sl & 15) * kv_t;
    if (bs == 64)
        return kv + (long)(sl >> 6) * kv_p + (long)(sl & 63) * kv_t;
    return kv + (long)(sl / bs) * kv_p + (long)(sl % bs) * kv_t;
}

/* Q^T fragments for wave `sl` (dims 64 sl .. + 63). On gfx1151 each v16bf holds a full 16-dim run
 * replicated across both wave halves, so fp8_ds and bf16 share the exact same contiguous loader. */
__device__ __forceinline__ void load_q(const uint16_t* q, long q_r, long q_h, int align_flags,
                                       int r, int head, int sl, bool hv,
                                       v16bf (&qf)[kDW / 16]) {
    if (!hv) {
        union { halo_u32x4 w[2]; v16bf f; } z;
        z.w[0] = (halo_u32x4){ 0u, 0u, 0u, 0u };
        z.w[1] = (halo_u32x4){ 0u, 0u, 0u, 0u };
#pragma unroll
        for (int c = 0; c < kDW / 16; ++c) qf[c] = z.f;
        return;
    }
    const uint16_t* qp = q + (long)r * q_r + (long)head * q_h + sl * kDW;
    if (align_flags & 1) {
#pragma unroll
        for (int c = 0; c < kDW / 16; ++c) {
            union { halo_u32x4 w[2]; v16bf f; } u;
            u.w[0] = *(g_cu32x4)(qp + c * 16 + 0);
            u.w[1] = *(g_cu32x4)(qp + c * 16 + 8);
            qf[c] = u.f;
        }
    } else {
#pragma unroll
        for (int c = 0; c < kDW / 16; ++c) {
            union { uint16_t h[16]; v16bf f; } u;
#pragma unroll
            for (int e = 0; e < 16; ++e) u.h[e] = qp[c * 16 + e];
            qf[c] = u.f;
        }
    }
}

/* Rotate both 128-wide bf16-rounded halves of one D=256 head (each held 4 consecutive dims per
 * lane) and write symmetric int8 codes and f32 scale(s) at group 128 or 256, matching
 * had_quant_act_i8g bit for bit. */
__device__ __forceinline__ void emit_had_i8g_head(float v0[4], float v1[4], int lane, int head,
                                                  int8_t* q_row, float* s_row, int oq_g) {
    halo_fwht_wave<128>(v0, lane);
    halo_fwht_wave<128>(v1, lane);
    int8_t* qp = q_row + (long)head * kD;
    const float m0 = fmaxf(fmaxf(fabsf(v0[0]), fabsf(v0[1])), fmaxf(fabsf(v0[2]), fabsf(v0[3])));
    const float m1 = fmaxf(fmaxf(fabsf(v1[0]), fabsf(v1[1])), fmaxf(fabsf(v1[2]), fabsf(v1[3])));
    if (oq_g == 256) {
        const float m = halo_wave_max(fmaxf(m0, m1));
        const float sc = m > 0.0f ? m * (1.0f / q8_top<true>()) : 1.0f;
        if (lane == 0) *(g_f32)(s_row + head) = sc;
        const float inv = 1.0f / sc;
        *(g_u32)(qp + lane * 4)       = q8_pack4<true>(v0[0], v0[1], v0[2], v0[3], inv);
        *(g_u32)(qp + 128 + lane * 4) = q8_pack4<true>(v1[0], v1[1], v1[2], v1[3], inv);
    } else {
        const float wm0 = halo_wave_max(m0);
        const float wm1 = halo_wave_max(m1);
        const float sc0 = wm0 > 0.0f ? wm0 * (1.0f / q8_top<true>()) : 1.0f;
        const float sc1 = wm1 > 0.0f ? wm1 * (1.0f / q8_top<true>()) : 1.0f;
        if (lane == 0) {
            *(g_f32)(s_row + head * 2 + 0) = sc0;
            *(g_f32)(s_row + head * 2 + 1) = sc1;
        }
        *(g_u32)(qp + lane * 4)       = q8_pack4<true>(v0[0], v0[1], v0[2], v0[3], 1.0f / sc0);
        *(g_u32)(qp + 128 + lane * 4) = q8_pack4<true>(v1[0], v1[1], v1[2], v1[3], 1.0f / sc1);
    }
}

/* Reassemble 8 consecutive bf16 values per half-wave (hh=0: dims 0..7, hh=1: dims 8..15) from
 * gfx1151's interleaved accumulator o[0..7] (dims 2*e + hh), rounded to bf16 via RNE.
 * All 32 lanes must be active. */
__device__ __forceinline__ halo_u32x4 pack_acc_bf16(const v8f& oc, float inv, bool hv, int hh) {
    uint32_t p[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float a = hv ? oc[2 * i + 0] * inv : 0.0f;
        const float b = hv ? oc[2 * i + 1] * inv : 0.0f;
        p[i] = bf16x2_rne(a, b);
    }
    const uint32_t k0 = hh ? p[2] : p[0];
    const uint32_t k1 = hh ? p[3] : p[1];
    const uint32_t g0 = halo_xor_lane_u32<16>(hh ? p[0] : p[2]);
    const uint32_t g1 = halo_xor_lane_u32<16>(hh ? p[1] : p[3]);
    const uint32_t sl = hh ? 0x01000504u : 0x05040100u;
    const uint32_t sh = hh ? 0x03020706u : 0x07060302u;
    return (halo_u32x4){
        __builtin_amdgcn_perm(g0, k0, sl),
        __builtin_amdgcn_perm(g0, k0, sh),
        __builtin_amdgcn_perm(g1, k1, sl),
        __builtin_amdgcn_perm(g1, k1, sh),
    };
}

__device__ __forceinline__ void store_output(int r, int sp, int hg, int n, int head, int sl,
                                             int lane, int hh, bool hv,
                                             const v8f (&o)[kDW / 16], float m, float lt,
                                             uint16_t* s_out) {
    MetaKarg* M = meta_karg();
    float* const part = M->part;
    const int align_flags = M->align_flags;
    if (part) {
        float* pp = part + (((long)r * M->heads + head) * M->splits + sp) * kPart;
        if (hv && sl == 0 && hh == 0) {
            if (align_flags & 4) *(g_f32x2)(pp + kD) = (v2f){ m, lt };
            else { pp[kD] = m; pp[kD + 1] = lt; }
        }
        /* The merge kernel skips partials with m == -inf and never reads their O[256] vector. */
        if (__builtin_amdgcn_ballot_w32(hv && m != -__builtin_inff()) == 0u) return;
        float* dp = pp + sl * kDW + 8 * hh;
#pragma unroll
        for (int c = 0; c < kDW / 16; ++c) {
            /* De-interleave D[2*e + hh] across half-waves into 8 consecutive floats per lane. */
            float f[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float mine = hh ? o[c][i + 4] : o[c][i];
                const float send = hh ? o[c][i]     : o[c][i + 4];
                const float got  = swap16(send);
                f[2 * i + 0] = hh ? got  : mine;
                f[2 * i + 1] = hh ? mine : got;
            }
            if (hv && m != -__builtin_inff()) {
                if (align_flags & 4) {
                    *(g_f32x4)(dp + c * 16 + 0) = (v4f_t){ f[0], f[1], f[2], f[3] };
                    *(g_f32x4)(dp + c * 16 + 4) = (v4f_t){ f[4], f[5], f[6], f[7] };
                } else {
#pragma unroll
                    for (int e = 0; e < 8; ++e) dp[c * 16 + e] = f[e];
                }
            }
        }
        return;
    }
    const float inv = (hv && lt > 0.0f) ? 1.0f / lt : 0.0f;
    halo_u32x4 pk[kDW / 16];
#pragma unroll
    for (int c = 0; c < kDW / 16; ++c)
        pk[c] = pack_acc_bf16(o[c], inv, hv, hh);
    if (hv) {
        uint16_t* op = M->out + (long)r * M->o_r + (long)head * M->o_h + sl * kDW + 8 * hh;
        if (align_flags & 2) {
#pragma unroll
            for (int c = 0; c < kDW / 16; ++c) *(g_u32x4)(op + c * 16) = pk[c];
        } else {
#pragma unroll
            for (int c = 0; c < kDW / 16; ++c) {
                op[c * 16 + 0] = (uint16_t)(pk[c][0] & 0xFFFFu);
                op[c * 16 + 1] = (uint16_t)(pk[c][0] >> 16);
                op[c * 16 + 2] = (uint16_t)(pk[c][1] & 0xFFFFu);
                op[c * 16 + 3] = (uint16_t)(pk[c][1] >> 16);
                op[c * 16 + 4] = (uint16_t)(pk[c][2] & 0xFFFFu);
                op[c * 16 + 5] = (uint16_t)(pk[c][2] >> 16);
                op[c * 16 + 6] = (uint16_t)(pk[c][3] & 0xFFFFu);
                op[c * 16 + 7] = (uint16_t)(pk[c][3] >> 16);
            }
        }
    }
    int8_t* const oq = M->oq;
    if (!oq) return;
    /* Reuse the dead K LDS buffer to stage bf16 outputs across waves for wave-wise FWHT-128. */
    lds_barrier();
    if (hv) {
        uint16_t* dst = s_out + n * kD + sl * kDW + 8 * hh;
#pragma unroll
        for (int c = 0; c < kDW / 16; ++c) *(halo_u32x4*)(dst + c * 16) = pk[c];
    }
    lds_barrier();
    const int head_base = hg * 16;
    const int block_heads = min(16, M->heads - head_base);
    int8_t* const oq_row = oq + (long)r * M->oq_r;
    float* const os_row = M->os + (long)r * M->os_r;
    const int oq_g = M->oq_g;
    for (int lh = sl; lh < block_heads; lh += kWaves) {
        const uint16_t* rb = s_out + lh * kD;
        const u32x2_t w0 = *(const u32x2_t*)(rb + lane * 4);
        const u32x2_t w1 = *(const u32x2_t*)(rb + 128 + lane * 4);
        float v0[4] = { bf16w_lo(w0[0]), bf16w_hi(w0[0]), bf16w_lo(w0[1]), bf16w_hi(w0[1]) };
        float v1[4] = { bf16w_lo(w1[0]), bf16w_hi(w1[0]), bf16w_lo(w1[1]), bf16w_hi(w1[1]) };
        emit_had_i8g_head(v0, v1, lane, head_base + lh, oq_row, os_row, oq_g);
    }
}

/* ====================================================================== fp8_ds path (KT = 32) */

template <bool H8>
__device__ __forceinline__ void mqa_sparse_h256_fp8_body() {
    /* Separate s_k (8192 B) and s_vt (8192 B) decouple QK from PV: 2 barriers per 32 keys and
     * full-tile KV prefetch overlap across Barrier A + V^T store + QK + softmax + PV.
     * s_sc_k and s_sc_v are stored parity-major ([sub 0..1][parity 0..1][e 0..7]) so each lane
     * reads its 8 interleaved keys (2*e + hh) as two aligned float4 loads.
     * Total LDS: 21280 B (H8) or 25120 B (!H8), <= 25.6 KiB (2+ WGs/CU in 64 KiB CU LDS). */
    __shared__ __align__(16) unsigned char s_k[32 * kD];
    __shared__ __align__(16) unsigned char s_vt[16 * 512];
    __shared__ __align__(16) float4 s_x[H8 ? (kWaves * 4 * 16) : (kWaves * 4 * 32)];
    __shared__ __align__(16) float  s_sc_k[H8 ? 2 : 1][2 * 32]; /* [buf][grp 0..1][sub][par][e] */
    __shared__ __align__(16) float  s_sc_v[2 * 32];   /* [grp 0..1][sub][par][e]: sV * 256 */
    __shared__ __align__(8)  uint32_t s_ok[2][kWaves];/* [buf][wave]: lo4=even keys, hi4=odd keys */

    static_assert(sizeof(s_k) + sizeof(s_vt) + sizeof(s_x) + sizeof(s_sc_k) + sizeof(s_sc_v) +
                  sizeof(s_ok) <= (H8 ? 21504 : 25600),
                  "fp8_ds LDS budget exceeded target");

    const int tid = (int)threadIdx.x, lane = tid & 31;
    const int sl = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int r = (int)blockIdx.x, sp = (int)blockIdx.y, hg = (int)blockIdx.z;
    const int n = lane & 15, hh = lane >> 4;
    const int head = hg * 16 + n;

    const uint8_t* kv;
    const int32_t* srow;
    long kv_p, kv_t, sl_c;
    int  heads, bs, max_slots, align_flags, k0, k1, nkt;
    float sscale;
    bool hv;
    v16bf qf[kDW / 16];
    {
        MetaKarg* M = meta_karg();
        if (r >= M->rows) return;
        heads = M->heads;
        hv = head < heads;
        const int live = __builtin_amdgcn_readfirstlane(
            min(max(mqa_vldg_i32(M->len + (long)r * M->ln_s), 0), M->max_sel));
        k0 = sp * M->chunk;
        k1 = min(live, k0 + M->chunk);
        const int total = max(0, k1 - k0);
        nkt = (total + 31) / 32;
        align_flags = M->align_flags;
        if (nkt == 0 && M->part) {
            if (hv && sl == 0 && hh == 0) {
                float* pp = M->part + (((long)r * heads + head) * M->splits + sp) * kPart;
                if (align_flags & 4) *(g_f32x2)(pp + kD) = (v2f){ -__builtin_inff(), 0.0f };
                else { pp[kD] = -__builtin_inff(); pp[kD + 1] = 0.0f; }
            }
            return;
        }
        if (nkt > 0) load_q(M->q, M->q_r, M->q_h, align_flags, r, head, sl, hv, qf);
        kv = M->kv;
        kv_p = M->kv_p;
        kv_t = M->kv_t;
        srow = M->slots + (long)r * M->sl_r;
        sl_c = M->sl_c;
        bs = M->bs;
        max_slots = M->max_slots;
        sscale = M->sscale;
    }

    v8f o[kDW / 16];
#pragma unroll
    for (int c = 0; c < kDW / 16; ++c)
#pragma unroll
        for (int e = 0; e < 8; ++e) o[c][e] = 0.0f;
    float m = -__builtin_inff(), l = 0.0f;

    halo_u32x4 raw[8];
    uint32_t ok_bits = 0u;
    v4f_t sc_lane = (v4f_t){ 0.0f, 0.0f, 0.0f, 0.0f };
    int32_t s_lane = -1;

    auto fetch_slots = [&](int kt) __attribute__((always_inline)) {
        const int base_k = k0 + kt * 32;
        if (lane < 8) {
            const int k = base_k + sl * 8 + lane;
            if (base_k + 32 <= k1) {
                s_lane = (align_flags & 16)
                    ? *(g_ci32)(srow + k)
                    : *(g_ci32)(srow + (long)k * sl_c);
            } else {
                s_lane = (k < k1)
                    ? *(g_ci32)(srow + (long)k * sl_c)
                    : -1;
            }
        }
    };

    auto fetch_kv = [&]() __attribute__((always_inline)) {
        ok_bits = 0u;
        const bool b0 = (lane & 1) != 0, b1 = (lane & 2) != 0, b2 = (lane & 4) != 0;
        if (align_flags & 32) {
            uint32_t off[8];
            const uint32_t kv_t32 = (uint32_t)kv_t;
            const uint32_t max_sl = (uint32_t)max_slots;
#pragma unroll
            for (int idx = 0; idx < 8; ++idx) {
                const uint32_t s = (uint32_t)__builtin_amdgcn_readlane(s_lane, idx);
                off[idx] = s * kv_t32;
                if (s < max_sl) ok_bits |= (1u << idx);
            }
            const uint32_t off_sc = pick_u32(
                b2,
                pick_u32(b1, pick_u32(b0, off[7], off[6]), pick_u32(b0, off[5], off[4])),
                pick_u32(b1, pick_u32(b0, off[3], off[2]), pick_u32(b0, off[1], off[0])));
            if (ok_bits == 0xffu) {
                if (lane < 8) sc_lane = *(g_cf32x4)(kv + (size_t)off_sc + 2 * kD);
#pragma unroll
                for (int idx = 0; idx < 8; ++idx)
                    raw[idx] = *(g_cu32x4)((kv + (size_t)off[idx]) + lane * 16);
            } else {
                if (lane < 8) {
                    if ((ok_bits >> lane) & 1u) sc_lane = *(g_cf32x4)(kv + (size_t)off_sc + 2 * kD);
                    else                        sc_lane = (v4f_t){ 0.0f, 0.0f, 0.0f, 0.0f };
                }
#pragma unroll
                for (int idx = 0; idx < 8; ++idx) {
                    if ((ok_bits >> idx) & 1u)
                        raw[idx] = *(g_cu32x4)((kv + (size_t)off[idx]) + lane * 16);
                    else
                        raw[idx] = (halo_u32x4){ 0u, 0u, 0u, 0u };
                }
            }
        } else {
            const uint8_t* rp[8];
#pragma unroll
            for (int idx = 0; idx < 8; ++idx) {
                const int s = __builtin_amdgcn_readlane(s_lane, idx);
                rp[idx] = slot_to_row(kv, kv_p, kv_t, bs, max_slots, align_flags, s);
                if (rp[idx]) ok_bits |= (1u << idx);
            }
            const uint8_t* const rp_sc = pick_ptr(
                b2,
                pick_ptr(b1, pick_ptr(b0, rp[7], rp[6]), pick_ptr(b0, rp[5], rp[4])),
                pick_ptr(b1, pick_ptr(b0, rp[3], rp[2]), pick_ptr(b0, rp[1], rp[0])));
            if (ok_bits == 0xffu) {
                if (lane < 8) sc_lane = *(g_cf32x4)(rp_sc + 2 * kD);
#pragma unroll
                for (int idx = 0; idx < 8; ++idx)
                    raw[idx] = *(g_cu32x4)(rp[idx] + lane * 16);
            } else {
                if (lane < 8) {
                    if (rp_sc) sc_lane = *(g_cf32x4)(rp_sc + 2 * kD);
                    else       sc_lane = (v4f_t){ 0.0f, 0.0f, 0.0f, 0.0f };
                }
#pragma unroll
                for (int idx = 0; idx < 8; ++idx) {
                    if (rp[idx]) raw[idx] = *(g_cu32x4)(rp[idx] + lane * 16);
                    else         raw[idx] = (halo_u32x4){ 0u, 0u, 0u, 0u };
                }
            }
        }
    };

    const int kl_sc = sl * 8 + lane;
    const int idx_sc = (kl_sc & 16) + ((kl_sc & 1) << 3) + ((kl_sc >> 1) & 7);

    auto stage_k = [&](int kt) __attribute__((always_inline)) {
        const int sb = H8 ? (kt & 1) : 0;
        if (lane == 0) {
            const uint32_t ev = ((ok_bits >> 0) & 1u) | ((ok_bits >> 1) & 2u) |
                                ((ok_bits >> 2) & 4u) | ((ok_bits >> 3) & 8u);
            const uint32_t od = ((ok_bits >> 1) & 1u) | ((ok_bits >> 2) & 2u) |
                                ((ok_bits >> 3) & 4u) | ((ok_bits >> 4) & 8u);
            s_ok[kt & 1][sl] = ev | (od << 4);
        }
        if (lane < 8) {
            /* sscale already includes scale * log2(e) * kFp8E8Fix (256.0f). */
            s_sc_k[sb][0 * 32 + idx_sc] = sc_lane[0] * sscale;
            s_sc_k[sb][1 * 32 + idx_sc] = sc_lane[1] * sscale;
        }
        if (lane < 16) {
            /* 16-byte XOR swizzle by key mod 8 (= idx): 8 aligned conflict-free ds_store_b128. */
            unsigned char* k_wave = s_k + (sl * 8) * kD;
#pragma unroll
            for (int idx = 0; idx < 8; ++idx)
                *(halo_u32x4*)(k_wave + idx * kD + (lane ^ idx) * 16) = raw[idx];
        }
    };

    auto transpose_v = [&](unsigned (&vt_w)[16], float& sc_v0, float& sc_v1)
        __attribute__((always_inline)) {
        sc_v0 = sc_lane[2];
        sc_v1 = sc_lane[3];
        /* Transfer keys 4..7 from lanes 16..31 into lanes 0..15 so all 32 lanes transpose 4 keys
         * each into 16 registers (32 v_perm_b32), freeing raw[0..7] for early next-tile fetch_kv. */
        if (lane < 16) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                raw[i][0] = swap16_fi_u32(raw[i][0], raw[4 + i][0]);
                raw[i][1] = swap16_fi_u32(raw[i][1], raw[4 + i][1]);
                raw[i][2] = swap16_fi_u32(raw[i][2], raw[4 + i][2]);
                raw[i][3] = swap16_fi_u32(raw[i][3], raw[4 + i][3]);
            }
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const unsigned a = raw[0][q];
            const unsigned b = raw[1][q];
            const unsigned c = raw[2][q];
            const unsigned d = raw[3][q];
            const unsigned t0 = __builtin_amdgcn_perm(b, a, 0x05010400u);
            const unsigned t1 = __builtin_amdgcn_perm(d, c, 0x05010400u);
            const unsigned t2 = __builtin_amdgcn_perm(b, a, 0x07030602u);
            const unsigned t3 = __builtin_amdgcn_perm(d, c, 0x07030602u);
            vt_w[q * 4 + 0] = __builtin_amdgcn_perm(t1, t0, 0x05040100u);
            vt_w[q * 4 + 1] = __builtin_amdgcn_perm(t1, t0, 0x07060302u);
            vt_w[q * 4 + 2] = __builtin_amdgcn_perm(t3, t2, 0x05040100u);
            vt_w[q * 4 + 3] = __builtin_amdgcn_perm(t3, t2, 0x07060302u);
        }
    };

    /* Bank-conflict-free V^T layout for gfx1151: each 16-byte chunk holds all 16 keys of one
     * sub-tile (with dwords {0..1} and {2..3} swapped when g & 1 == 1 so every store_v dword hits
     * a unique bank across all 32 lanes, undone for free by register renaming on read). */
    const int g = n;
    const int g_hi = g >> 2;
    const int h16_even = (sl >> 1) ^ ((g >> 1) & 1);
    const int h16_odd  = h16_even ^ 1;
    const int dw_w     = ((sl & 1) ^ (g & 1)) * 2 + (1 - hh);
    const int col0     = h16_even * 4 + dw_w;
    const int col1     = h16_odd  * 4 + dw_w;
    const int r0 = 0 ^ g_hi, r1 = 1 ^ g_hi, r2 = 2 ^ g_hi, r3 = 3 ^ g_hi;
    unsigned* const dst_g = (unsigned*)(s_vt + g * 512);
    unsigned* const dst_e0 = dst_g + r0 * 8 + col0;
    unsigned* const dst_e1 = dst_g + r1 * 8 + col0;
    unsigned* const dst_e2 = dst_g + r2 * 8 + col0;
    unsigned* const dst_e3 = dst_g + r3 * 8 + col0;
    unsigned* const dst_o0 = dst_g + r0 * 8 + col1;
    unsigned* const dst_o1 = dst_g + r1 * 8 + col1;
    unsigned* const dst_o2 = dst_g + r2 * 8 + col1;
    unsigned* const dst_o3 = dst_g + r3 * 8 + col1;

    auto store_v = [&](const unsigned (&vt_w)[16], float sc_v0, float sc_v1)
        __attribute__((always_inline)) {
        if (lane < 8) {
            s_sc_v[0 * 32 + idx_sc] = sc_v0 * kFp8E8Fix;
            s_sc_v[1 * 32 + idx_sc] = sc_v1 * kFp8E8Fix;
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int q_off = q * 32;
            if ((q & 1) == 0) {
                dst_e0[q_off] = vt_w[q * 4 + 0];
                dst_e1[q_off] = vt_w[q * 4 + 1];
                dst_e2[q_off] = vt_w[q * 4 + 2];
                dst_e3[q_off] = vt_w[q * 4 + 3];
            } else {
                dst_o0[q_off] = vt_w[q * 4 + 0];
                dst_o1[q_off] = vt_w[q * 4 + 1];
                dst_o2[q_off] = vt_w[q * 4 + 2];
                dst_o3[q_off] = vt_w[q * 4 + 3];
            }
        }
    };

    const int ch_base = sl * 4;
    const unsigned char* const kp0 = s_k + n * kD + (((ch_base + 0) ^ (n & 7)) * 16);
    const unsigned char* const kp1 = s_k + n * kD + (((ch_base + 1) ^ (n & 7)) * 16);
    const unsigned char* const kp2 = s_k + n * kD + (((ch_base + 2) ^ (n & 7)) * 16);
    const unsigned char* const kp3 = s_k + n * kD + (((ch_base + 3) ^ (n & 7)) * 16);
    const int vr_st = n ^ sl;
    const int vh0 = (n >> 2) & 1;
    const unsigned char* const v_base0 = s_vt + (4 * sl) * 512 + vr_st * 32 + vh0 * 16;
    const unsigned char* const v_base1 = s_vt + (4 * sl) * 512 + vr_st * 32 + (vh0 ^ 1) * 16;
    const bool all_hv = (hg * 16 + (H8 ? 8 : 16)) <= heads;

    if (nkt > 0) {
        fetch_slots(0);
        fetch_kv();
        if (nkt > 1) fetch_slots(1);
    }
    for (int kt = 0; kt < nkt; ++kt) {
        /* Phase 1: stage K, transpose V^T in registers, and launch next tile's KV loads before
         * Barrier A so VMEM latency hides behind Barrier A, V^T LDS stores, QK, softmax, and PV. */
        stage_k(kt);
        unsigned vt_w[16];
        float sc_v0, sc_v1;
        transpose_v(vt_w, sc_v0, sc_v1);
        if (kt + 1 < nkt) fetch_kv();
        lds_barrier();                           /* s_k, sK, s_ok ready; prev PV/s_x/s_vt done */

        /* Phase 2: store V^T, prefetch kt+2 slots, and run QK WMMA. */
        store_v(vt_w, sc_v0, sc_v1);
        if (kt + 2 < nkt) fetch_slots(kt + 2);

        v8f sacc0, sacc1;
#pragma unroll
        for (int e = 0; e < 8; ++e) { sacc0[e] = 0.0f; sacc1[e] = 0.0f; }

        const halo_u32x4 k0_0 = *(const halo_u32x4*)(kp0);
        const halo_u32x4 k1_0 = *(const halo_u32x4*)(kp0 + 16 * kD);
        const halo_u32x4 k0_1 = *(const halo_u32x4*)(kp1);
        const halo_u32x4 k1_1 = *(const halo_u32x4*)(kp1 + 16 * kD);
        sched_barrier();

        sacc0 = halo::mma(fp8x16_to_v16bf_e8(k0_0), qf[0], sacc0);
        sacc1 = halo::mma(fp8x16_to_v16bf_e8(k1_0), qf[0], sacc1);
        sacc0 = halo::mma(fp8x16_to_v16bf_e8(k0_1), qf[1], sacc0);
        sacc1 = halo::mma(fp8x16_to_v16bf_e8(k1_1), qf[1], sacc1);

        const halo_u32x4 k0_2 = *(const halo_u32x4*)(kp2);
        const halo_u32x4 k1_2 = *(const halo_u32x4*)(kp2 + 16 * kD);
        const halo_u32x4 k0_3 = *(const halo_u32x4*)(kp3);
        const halo_u32x4 k1_3 = *(const halo_u32x4*)(kp3 + 16 * kD);

        if constexpr (H8) {
            sched_barrier();
            sacc0 = halo::mma(fp8x16_to_v16bf_e8(k0_2), qf[2], sacc0);
            sacc1 = halo::mma(fp8x16_to_v16bf_e8(k1_2), qf[2], sacc1);
            sacc0 = halo::mma(fp8x16_to_v16bf_e8(k0_3), qf[3], sacc0);
            sacc1 = halo::mma(fp8x16_to_v16bf_e8(k1_3), qf[3], sacc1);

            if (n < 8) {
                const int lid = hh * 8 + n;
                s_x[(sl * 4 + 0) * 16 + lid] = make_float4(sacc0[0], sacc0[1], sacc0[2], sacc0[3]);
                s_x[(sl * 4 + 1) * 16 + lid] = make_float4(sacc0[4], sacc0[5], sacc0[6], sacc0[7]);
                s_x[(sl * 4 + 2) * 16 + lid] = make_float4(sacc1[0], sacc1[1], sacc1[2], sacc1[3]);
                s_x[(sl * 4 + 3) * 16 + lid] = make_float4(sacc1[4], sacc1[5], sacc1[6], sacc1[7]);
            }
        } else {
            /* Load K group scales across the second half of QK so LDS latency hides behind WMMAs. */
            const float* const sk_ptr = s_sc_k[0] + (sl >> 1) * 32 + 8 * hh;
            const v4f_t sk0a = *(const v4f_t*)(sk_ptr);
            const v4f_t sk0b = *(const v4f_t*)(sk_ptr + 4);
            const v4f_t sk1a = *(const v4f_t*)(sk_ptr + 16);
            const v4f_t sk1b = *(const v4f_t*)(sk_ptr + 20);
            sched_barrier();

            sacc0 = halo::mma(fp8x16_to_v16bf_e8(k0_2), qf[2], sacc0);
            sacc1 = halo::mma(fp8x16_to_v16bf_e8(k1_2), qf[2], sacc1);
            sacc0 = halo::mma(fp8x16_to_v16bf_e8(k0_3), qf[3], sacc0);
            sacc1 = halo::mma(fp8x16_to_v16bf_e8(k1_3), qf[3], sacc1);

            sacc0[0] *= sk0a[0]; sacc0[1] *= sk0a[1]; sacc0[2] *= sk0a[2]; sacc0[3] *= sk0a[3];
            sacc0[4] *= sk0b[0]; sacc0[5] *= sk0b[1]; sacc0[6] *= sk0b[2]; sacc0[7] *= sk0b[3];
            sacc1[0] *= sk1a[0]; sacc1[1] *= sk1a[1]; sacc1[2] *= sk1a[2]; sacc1[3] *= sk1a[3];
            sacc1[4] *= sk1b[0]; sacc1[5] *= sk1b[1]; sacc1[6] *= sk1b[2]; sacc1[7] *= sk1b[3];

            s_x[(sl * 4 + 0) * 32 + lane] = make_float4(sacc0[0], sacc0[1], sacc0[2], sacc0[3]);
            s_x[(sl * 4 + 1) * 32 + lane] = make_float4(sacc0[4], sacc0[5], sacc0[6], sacc0[7]);
            s_x[(sl * 4 + 2) * 32 + lane] = make_float4(sacc1[0], sacc1[1], sacc1[2], sacc1[3]);
            s_x[(sl * 4 + 3) * 32 + lane] = make_float4(sacc1[4], sacc1[5], sacc1[6], sacc1[7]);
        }
        lds_barrier();                           /* s_x, s_vt, sV ready; s_k consumed */

        /* Phase 3: reduce s_x, online softmax (lazy rescale), and PV WMMA. */
        if constexpr (H8) {
            /* Half-wave lane-split reduction & softmax: n < 8 owns sub 0, n >= 8 owns sub 1 for
             * head n8 = n & 7. Fold K-group scales after summing waves (0,1) and (2,3). */
            const int n8 = n & 7;
            const int sub_me = n >> 3;
            const bool hv8 = (hg * 16 + n8) < heads;
            const int x_base = sub_me * 32 + hh * 8 + n8;
            const float* sk_k = s_sc_k[kt & 1] + sub_me * 16 + 8 * hh;
            const float4 w0a = s_x[0 * 64 + x_base];
            const float4 w0b = s_x[0 * 64 + x_base + 16];
            const float4 w1a = s_x[1 * 64 + x_base];
            const float4 w1b = s_x[1 * 64 + x_base + 16];
            const v4f_t sk0a = *(const v4f_t*)(sk_k);
            const v4f_t sk0b = *(const v4f_t*)(sk_k + 4);
            const float g0[8] = {
                (w0a.x + w1a.x) * sk0a[0], (w0a.y + w1a.y) * sk0a[1],
                (w0a.z + w1a.z) * sk0a[2], (w0a.w + w1a.w) * sk0a[3],
                (w0b.x + w1b.x) * sk0b[0], (w0b.y + w1b.y) * sk0b[1],
                (w0b.z + w1b.z) * sk0b[2], (w0b.w + w1b.w) * sk0b[3],
            };
            const float4 w2a = s_x[2 * 64 + x_base];
            const float4 w2b = s_x[2 * 64 + x_base + 16];
            const float4 w3a = s_x[3 * 64 + x_base];
            const float4 w3b = s_x[3 * 64 + x_base + 16];
            const v4f_t sk1a = *(const v4f_t*)(sk_k + 32);
            const v4f_t sk1b = *(const v4f_t*)(sk_k + 36);
            const u32x2_t ok_p = *(const u32x2_t*)(s_ok[kt & 1] + sub_me * 2);
            const uint32_t ok_me = ((ok_p[0] >> (hh * 4)) & 0xfu) |
                                   (((ok_p[1] >> (hh * 4)) & 0xfu) << 4);
            const float* sv_base = s_sc_v + (sl >> 1) * 32 + sub_me * 16 + 8 * hh;
            const v4f_t sva = *(const v4f_t*)(sv_base);
            const v4f_t svb = *(const v4f_t*)(sv_base + 4);
            const float tot[8] = {
                fmaf(w2a.x + w3a.x, sk1a[0], g0[0]),
                fmaf(w2a.y + w3a.y, sk1a[1], g0[1]),
                fmaf(w2a.z + w3a.z, sk1a[2], g0[2]),
                fmaf(w2a.w + w3a.w, sk1a[3], g0[3]),
                fmaf(w2b.x + w3b.x, sk1b[0], g0[4]),
                fmaf(w2b.y + w3b.y, sk1b[1], g0[5]),
                fmaf(w2b.z + w3b.z, sk1b[2], g0[6]),
                fmaf(w2b.w + w3b.w, sk1b[3], g0[7]),
            };

            float sv[8];
            if (__builtin_amdgcn_ballot_w32(ok_me != 0xffu) == 0u) {
                if (all_hv) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) sv[e] = tot[e];
                } else {
#pragma unroll
                    for (int e = 0; e < 8; ++e) sv[e] = hv8 ? tot[e] : -__builtin_inff();
                }
            } else {
                const uint32_t m_me = hv8 ? ok_me : 0u;
#pragma unroll
                for (int e = 0; e < 8; ++e)
                    sv[e] = ((m_me >> e) & 1u) ? tot[e] : -__builtin_inff();
            }
            float mx = max8_f32(sv);
            mx = fmaxf(mx, halo_xor_lane<8>(mx));
            mx = fmaxf(mx, swap16(mx));
            const bool grow = (mx > m);
            const float mn = grow ? mx : m;
            const float mn_safe = mn == -__builtin_inff() ? 0.0f : mn;

            /* Issue sub-tile 0's 4 aligned ds_load_b128 ahead of exp2/bf16 pack. */
            halo_u32x4 rv0[kDW / 16];
            rv0[0] = *(const halo_u32x4*)(v_base0 + 0);
            rv0[1] = *(const halo_u32x4*)(v_base0 + 512);
            rv0[2] = *(const halo_u32x4*)(v_base1 + 1024);
            rv0[3] = *(const halo_u32x4*)(v_base1 + 1536);
            sched_barrier();

            const float s_v[8] = { sva[0], sva[1], sva[2], sva[3], svb[0], svb[1], svb[2], svb[3] };
            float ps0 = 0.0f, ps1 = 0.0f;
            halo_u32x4 pf_me;
#pragma unroll
            for (int e = 0; e < 8; e += 2) {
                const float pa = ex2(sv[e]     - mn_safe);
                const float pb = ex2(sv[e + 1] - mn_safe);
                ps0 += pa;
                ps1 += pb;
                pf_me[e >> 1] = bf16x2_rne(pa * s_v[e], pb * s_v[e + 1]);
            }
            const float ps_me = ps0 + ps1;
            const float ps = ps_me + halo_xor_lane<8>(ps_me);
            if (kt == 0) {
                l = ps;
                m = mn;
            } else if (__builtin_amdgcn_ballot_w32(grow) == 0u) {
                l += ps;
            } else {
                const float corr = grow ? ex2(m - mn) : 1.0f;
                l = l * corr + ps;
                m = mn;
#pragma unroll
                for (int c = 0; c < kDW / 16; ++c) o[c] *= corr;
            }

            /* Assemble sub-tile 0's 16-key fragment in lanes 0..7,16..23 (and sub-tile 1's in
             * lanes 8..15,24..31); xor-8 delivers sub-tile 1 to live columns without another
             * permlanex16. */
            const v16bf pf0 = p16_from_interleaved(pf_me, hh);
            halo_u32x4 rv1[kDW / 16];
            rv1[0] = *(const halo_u32x4*)(v_base1 + 0);
            rv1[1] = *(const halo_u32x4*)(v_base1 + 512);
            rv1[2] = *(const halo_u32x4*)(v_base0 + 1024);
            rv1[3] = *(const halo_u32x4*)(v_base0 + 1536);
            sched_barrier();
#pragma unroll
            for (int c = 0; c < kDW / 16; ++c) {
                const halo_u32x4 q = (c & 1)
                    ? (halo_u32x4){ rv0[c][2], rv0[c][3], rv0[c][0], rv0[c][1] }
                    : rv0[c];
                o[c] = halo::mma(fp8x16_to_v16bf_e8(q), pf0, o[c]);
            }
            union { uint32_t u[8]; v16bf f; } pf0_u, pf1_u;
            pf0_u.f = pf0;
#pragma unroll
            for (int i = 0; i < 8; ++i) pf1_u.u[i] = halo_xor_lane_u32<8>(pf0_u.u[i]);
            const v16bf pf1 = pf1_u.f;
#pragma unroll
            for (int c = 0; c < kDW / 16; ++c) {
                const halo_u32x4 q = (c & 1)
                    ? (halo_u32x4){ rv1[c][2], rv1[c][3], rv1[c][0], rv1[c][1] }
                    : rv1[c];
                o[c] = halo::mma(fp8x16_to_v16bf_e8(q), pf1, o[c]);
            }
        } else {
            float tot0[8], tot1[8];
#pragma unroll
            for (int w = 0; w < kWaves; ++w) {
                const float4 a0 = s_x[(w * 4 + 0) * 32 + lane];
                const float4 b0 = s_x[(w * 4 + 1) * 32 + lane];
                const float4 a1 = s_x[(w * 4 + 2) * 32 + lane];
                const float4 b1 = s_x[(w * 4 + 3) * 32 + lane];
                const float v0[8] = { a0.x, a0.y, a0.z, a0.w, b0.x, b0.y, b0.z, b0.w };
                const float v1[8] = { a1.x, a1.y, a1.z, a1.w, b1.x, b1.y, b1.z, b1.w };
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    tot0[e] = w == 0 ? v0[e] : tot0[e] + v0[e];
                    tot1[e] = w == 0 ? v1[e] : tot1[e] + v1[e];
                }
            }
            const halo_u32x4 ok4 = *(const halo_u32x4*)s_ok[kt & 1];
            const uint32_t sh_ok = (uint32_t)(hh * 4);
            const uint32_t ok0 = ((ok4[0] >> sh_ok) & 0xfu) | (((ok4[1] >> sh_ok) & 0xfu) << 4);
            const uint32_t ok1 = ((ok4[2] >> sh_ok) & 0xfu) | (((ok4[3] >> sh_ok) & 0xfu) << 4);
            const float* sv_base = s_sc_v + (sl >> 1) * 32 + 8 * hh;
            const v4f_t sv0a = *(const v4f_t*)(sv_base);
            const v4f_t sv0b = *(const v4f_t*)(sv_base + 4);
            const v4f_t sv1a = *(const v4f_t*)(sv_base + 16);
            const v4f_t sv1b = *(const v4f_t*)(sv_base + 20);

            float sv0[8], sv1[8];
            if (__builtin_amdgcn_ballot_w32((ok0 & ok1) != 0xffu) == 0u) {
                if (all_hv) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) { sv0[e] = tot0[e]; sv1[e] = tot1[e]; }
                } else {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        sv0[e] = hv ? tot0[e] : -__builtin_inff();
                        sv1[e] = hv ? tot1[e] : -__builtin_inff();
                    }
                }
            } else {
                const uint32_t m0 = hv ? ok0 : 0u;
                const uint32_t m1 = hv ? ok1 : 0u;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    sv0[e] = ((m0 >> e) & 1u) ? tot0[e] : -__builtin_inff();
                    sv1[e] = ((m1 >> e) & 1u) ? tot1[e] : -__builtin_inff();
                }
            }
            float mx = fmaxf(max8_f32(sv0), max8_f32(sv1));
            mx = fmaxf(mx, swap16(mx));
            const bool grow = (mx > m);
            const float mn = grow ? mx : m;
            const float mn_safe = mn == -__builtin_inff() ? 0.0f : mn;

            halo_u32x4 rv0[kDW / 16];
            rv0[0] = *(const halo_u32x4*)(v_base0 + 0);
            rv0[1] = *(const halo_u32x4*)(v_base0 + 512);
            rv0[2] = *(const halo_u32x4*)(v_base1 + 1024);
            rv0[3] = *(const halo_u32x4*)(v_base1 + 1536);
            sched_barrier();

            const float s_v0[8] = { sv0a[0], sv0a[1], sv0a[2], sv0a[3], sv0b[0], sv0b[1], sv0b[2], sv0b[3] };
            const float s_v1[8] = { sv1a[0], sv1a[1], sv1a[2], sv1a[3], sv1b[0], sv1b[1], sv1b[2], sv1b[3] };

            float ps0 = 0.0f, ps1 = 0.0f;
            halo_u32x4 pf0_me, pf1_me;
#pragma unroll
            for (int e = 0; e < 8; e += 2) {
                const float p0a = ex2(sv0[e]     - mn_safe);
                const float p0b = ex2(sv0[e + 1] - mn_safe);
                const float p1a = ex2(sv1[e]     - mn_safe);
                const float p1b = ex2(sv1[e + 1] - mn_safe);
                ps0 += p0a + p0b;
                ps1 += p1a + p1b;
                pf0_me[e >> 1] = bf16x2_rne(p0a * s_v0[e], p0b * s_v0[e + 1]);
                pf1_me[e >> 1] = bf16x2_rne(p1a * s_v1[e], p1b * s_v1[e + 1]);
            }
            const float ps = ps0 + ps1;
            if (kt == 0) {
                l = ps;
                m = mn;
            } else if (__builtin_amdgcn_ballot_w32(grow) == 0u) {
                l += ps;
            } else {
                const float corr = grow ? ex2(m - mn) : 1.0f;
                l = l * corr + ps;
                m = mn;
#pragma unroll
                for (int c = 0; c < kDW / 16; ++c) o[c] *= corr;
            }

            const v16bf pf0 = p16_from_interleaved(pf0_me, hh);
            halo_u32x4 rv1[kDW / 16];
            rv1[0] = *(const halo_u32x4*)(v_base1 + 0);
            rv1[1] = *(const halo_u32x4*)(v_base1 + 512);
            rv1[2] = *(const halo_u32x4*)(v_base0 + 1024);
            rv1[3] = *(const halo_u32x4*)(v_base0 + 1536);
            sched_barrier();
#pragma unroll
            for (int c = 0; c < kDW / 16; ++c) {
                const halo_u32x4 q = (c & 1)
                    ? (halo_u32x4){ rv0[c][2], rv0[c][3], rv0[c][0], rv0[c][1] }
                    : rv0[c];
                o[c] = halo::mma(fp8x16_to_v16bf_e8(q), pf0, o[c]);
            }
            const v16bf pf1 = p16_from_interleaved(pf1_me, hh);
#pragma unroll
            for (int c = 0; c < kDW / 16; ++c) {
                const halo_u32x4 q = (c & 1)
                    ? (halo_u32x4){ rv1[c][2], rv1[c][3], rv1[c][0], rv1[c][1] }
                    : rv1[c];
                o[c] = halo::mma(fp8x16_to_v16bf_e8(q), pf1, o[c]);
            }
        }
    }

    const float lt = l + swap16(l);
    store_output(r, sp, hg, n, head, sl, lane, hh, hv, o, m, lt, (uint16_t*)s_k);
}

/* ====================================================================== bf16 path (KT = 16) */

template <bool H8>
__device__ __forceinline__ void mqa_sparse_h256_bf16_body() {
    /* Total LDS: 8448 (s_kv) + (2048 or 4096) (s_x) + 16 (s_ok) = 10512 B (H8) or 12560 B (H16). */
    __shared__ KvTileBf16 s_kv;
    __shared__ __align__(16) float4 s_x[H8 ? (kWaves * 2 * 16) : (kWaves * 2 * 32)];
    __shared__ __align__(16) uint32_t s_ok[kWaves]; /* lo2=even keys, hi2=odd keys */

    static_assert(sizeof(s_kv) + sizeof(s_x) + sizeof(s_ok) <= 12800,
                  "bf16 LDS budget exceeded target");

    const int tid = (int)threadIdx.x, lane = tid & 31;
    const int sl = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int r = (int)blockIdx.x, sp = (int)blockIdx.y, hg = (int)blockIdx.z;
    const int n = lane & 15, hh = lane >> 4;
    const int head = hg * 16 + n;

    const uint8_t* kv;
    const int32_t* srow;
    long kv_p, kv_t, sl_c;
    int  heads, bs, max_slots, align_flags, k0, k1, nkt;
    float sscale;
    bool hv;
    v16bf qf[kDW / 16];
    {
        MetaKarg* M = meta_karg();
        if (r >= M->rows) return;
        heads = M->heads;
        hv = head < heads;
        const int live = __builtin_amdgcn_readfirstlane(
            min(max(mqa_vldg_i32(M->len + (long)r * M->ln_s), 0), M->max_sel));
        k0 = sp * M->chunk;
        k1 = min(live, k0 + M->chunk);
        const int total = max(0, k1 - k0);
        nkt = (total + 15) / 16;
        align_flags = M->align_flags;
        if (nkt == 0 && M->part) {
            if (hv && sl == 0 && hh == 0) {
                float* pp = M->part + (((long)r * heads + head) * M->splits + sp) * kPart;
                if (align_flags & 4) *(g_f32x2)(pp + kD) = (v2f){ -__builtin_inff(), 0.0f };
                else { pp[kD] = -__builtin_inff(); pp[kD + 1] = 0.0f; }
            }
            return;
        }
        if (nkt > 0) load_q(M->q, M->q_r, M->q_h, align_flags, r, head, sl, hv, qf);
        kv = M->kv;
        kv_p = M->kv_p;
        kv_t = M->kv_t;
        srow = M->slots + (long)r * M->sl_r;
        sl_c = M->sl_c;
        bs = M->bs;
        max_slots = M->max_slots;
        sscale = M->sscale;
    }

    v8f o[kDW / 16];
#pragma unroll
    for (int c = 0; c < kDW / 16; ++c)
#pragma unroll
        for (int e = 0; e < 8; ++e) o[c][e] = 0.0f;
    float m = -__builtin_inff(), l = 0.0f;

    /* Each wave fetches 4 keys (sl * 4 + 0..3): all 4 K loads are issued before all 4 V loads so
     * V stays in flight across K staging and QK WMMA under FIFO VMEM completion. */
    halo_u32x4 raw_k[4], raw_v[4];
    uint32_t ok_bits = 0u;
    int32_t s_lane = -1;

    auto fetch_slots = [&](int kt) __attribute__((always_inline)) {
        const int base_k = k0 + kt * 16;
        if (lane < 4) {
            const int k = base_k + sl * 4 + lane;
            if (base_k + 16 <= k1) {
                s_lane = (align_flags & 16)
                    ? *(g_ci32)(srow + k)
                    : *(g_ci32)(srow + (long)k * sl_c);
            } else {
                s_lane = (k < k1)
                    ? *(g_ci32)(srow + (long)k * sl_c)
                    : -1;
            }
        }
    };

    auto fetch_kv = [&]() __attribute__((always_inline)) {
        ok_bits = 0u;
        if (align_flags & 32) {
            uint32_t off[4];
            const uint32_t kv_t32 = (uint32_t)kv_t;
            const uint32_t max_sl = (uint32_t)max_slots;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t s = (uint32_t)__builtin_amdgcn_readlane(s_lane, j);
                off[j] = s * kv_t32;
                if (s < max_sl) ok_bits |= (1u << j);
            }
            if (ok_bits == 0xfu) {
#pragma unroll
                for (int j = 0; j < 4; ++j) raw_k[j] = *(g_cu32x4)((kv + (size_t)off[j]) + lane * 16);
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    raw_v[j] = *(g_cu32x4)((kv + (size_t)off[j]) + kD * 2 + lane * 16);
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if ((ok_bits >> j) & 1u) raw_k[j] = *(g_cu32x4)((kv + (size_t)off[j]) + lane * 16);
                    else                     raw_k[j] = (halo_u32x4){ 0u, 0u, 0u, 0u };
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if ((ok_bits >> j) & 1u)
                        raw_v[j] = *(g_cu32x4)((kv + (size_t)off[j]) + kD * 2 + lane * 16);
                    else
                        raw_v[j] = (halo_u32x4){ 0u, 0u, 0u, 0u };
                }
            }
        } else {
            const uint8_t* rp[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int s = __builtin_amdgcn_readlane(s_lane, j);
                rp[j] = slot_to_row(kv, kv_p, kv_t, bs, max_slots, align_flags, s);
                if (rp[j]) ok_bits |= (1u << j);
            }
            if (ok_bits == 0xfu) {
#pragma unroll
                for (int j = 0; j < 4; ++j) raw_k[j] = *(g_cu32x4)(rp[j] + lane * 16);
#pragma unroll
                for (int j = 0; j < 4; ++j) raw_v[j] = *(g_cu32x4)(rp[j] + kD * 2 + lane * 16);
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (rp[j]) raw_k[j] = *(g_cu32x4)(rp[j] + lane * 16);
                    else       raw_k[j] = (halo_u32x4){ 0u, 0u, 0u, 0u };
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (rp[j]) raw_v[j] = *(g_cu32x4)(rp[j] + kD * 2 + lane * 16);
                    else       raw_v[j] = (halo_u32x4){ 0u, 0u, 0u, 0u };
                }
            }
        }
    };

    const bool all_hv = (hg * 16 + (H8 ? 8 : 16)) <= heads;
    if (nkt > 0) {
        fetch_slots(0);
        fetch_kv();
    }
    for (int kt = 0; kt < nkt; ++kt) {
        if (kt != 0) lds_barrier();              /* previous PV done reading s_kv.vt */
        if (lane == 0) {
            const uint32_t ev = (ok_bits & 1u) | ((ok_bits >> 1) & 2u);
            const uint32_t od = ((ok_bits >> 1) & 1u) | ((ok_bits >> 2) & 2u);
            s_ok[sl] = ev | (od << 2);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int k = sl * 4 + j;
            *(halo_u32x4*)(s_kv.k + k * (kD * 2) + (lane ^ (k & 7)) * 16) = raw_k[j];
        }
        lds_barrier();                           /* s_kv.k and s_ok ready */
        if (kt + 1 < nkt) fetch_slots(kt + 1);   /* overlap next tile's slot loads with QK */

        v8f sacc;
#pragma unroll
        for (int e = 0; e < 8; ++e) sacc[e] = 0.0f;
        const unsigned char* krow = s_kv.k + n * (kD * 2);
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            halo_u32x4 rk_lo0 = *(const halo_u32x4*)(krow + ((sl * 8 + (b * 2 + 0) * 2 + 0) ^ (n & 7)) * 16);
            halo_u32x4 rk_hi0 = *(const halo_u32x4*)(krow + ((sl * 8 + (b * 2 + 0) * 2 + 1) ^ (n & 7)) * 16);
            halo_u32x4 rk_lo1 = *(const halo_u32x4*)(krow + ((sl * 8 + (b * 2 + 1) * 2 + 0) ^ (n & 7)) * 16);
            halo_u32x4 rk_hi1 = *(const halo_u32x4*)(krow + ((sl * 8 + (b * 2 + 1) * 2 + 1) ^ (n & 7)) * 16);
            sched_barrier();
            union { halo_u32x4 w[2]; v16bf f; } kf0, kf1;
            kf0.w[0] = rk_lo0; kf0.w[1] = rk_hi0;
            kf1.w[0] = rk_lo1; kf1.w[1] = rk_hi1;
            sacc = halo::mma(kf0.f, qf[b * 2 + 0], sacc);
            sacc = halo::mma(kf1.f, qf[b * 2 + 1], sacc);
        }
        if constexpr (H8) {
            if (n < 8) {
                const int lid = hh * 8 + n;
                s_x[(sl * 2 + 0) * 16 + lid] = make_float4(sacc[0], sacc[1], sacc[2], sacc[3]);
                s_x[(sl * 2 + 1) * 16 + lid] = make_float4(sacc[4], sacc[5], sacc[6], sacc[7]);
            }
        } else {
            s_x[(sl * 2 + 0) * 32 + lane] = make_float4(sacc[0], sacc[1], sacc[2], sacc[3]);
            s_x[(sl * 2 + 1) * 32 + lane] = make_float4(sacc[4], sacc[5], sacc[6], sacc[7]);
        }
        lds_barrier();                           /* s_x ready, s_kv.k consumed */

        /* Stage V^T into s_kv.vt and launch next tile's KV loads before reducing s_x. */
        {
            const int g = lane >> 1;
            const int r0 = (lane & 1) * 8;
            const int hh_w = sl >> 1, sh_w = sl & 1;
            unsigned char* dst_g = s_kv.vt + g * kVtGrpBf16;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int dr = r0 + 2 * q;
                const int sw_hh = hh_w ^ ((dr >> 2) & 1);
                const int col_off = sw_hh * 16 + sh_w * 8;
                const unsigned lo0 = __builtin_amdgcn_perm(raw_v[1][q], raw_v[0][q], 0x05040100u);
                const unsigned hi0 = __builtin_amdgcn_perm(raw_v[3][q], raw_v[2][q], 0x05040100u);
                const unsigned lo1 = __builtin_amdgcn_perm(raw_v[1][q], raw_v[0][q], 0x07060302u);
                const unsigned hi1 = __builtin_amdgcn_perm(raw_v[3][q], raw_v[2][q], 0x07060302u);
                *(u32x2_t*)(dst_g + (dr + 0) * 32 + col_off) = (u32x2_t){ lo0, hi0 };
                *(u32x2_t*)(dst_g + (dr + 1) * 32 + col_off) = (u32x2_t){ lo1, hi1 };
            }
        }
        if (kt + 1 < nkt) fetch_kv();

        /* ---- online softmax, log2 domain (lazy rescale) */
        halo_u32x4 pf_me;
        float ps, mn;
        bool grow;
        if constexpr (H8) {
            const int n8 = n & 7;
            const int half_me = n >> 3;
            const bool hv8 = (hg * 16 + n8) < heads;
            const int x_base = half_me * 16 + hh * 8 + n8;
            float tot[4];
#pragma unroll
            for (int w = 0; w < kWaves; ++w) {
                const float4 a = s_x[w * 32 + x_base];
                const float v[4] = { a.x, a.y, a.z, a.w };
#pragma unroll
                for (int e = 0; e < 4; ++e) tot[e] = w == 0 ? v[e] : tot[e] + v[e];
            }
            const u32x2_t ok_p = *(const u32x2_t*)(s_ok + half_me * 2);
            const uint32_t ok_me = ((ok_p[0] >> (hh * 2)) & 3u) |
                                   (((ok_p[1] >> (hh * 2)) & 3u) << 2);
            float sv[4];
            if (__builtin_amdgcn_ballot_w32(ok_me != 0xfu) == 0u) {
                if (all_hv) {
#pragma unroll
                    for (int e = 0; e < 4; ++e) sv[e] = tot[e] * sscale;
                } else {
#pragma unroll
                    for (int e = 0; e < 4; ++e) sv[e] = hv8 ? tot[e] * sscale : -__builtin_inff();
                }
            } else {
                const uint32_t m_me = hv8 ? ok_me : 0u;
#pragma unroll
                for (int e = 0; e < 4; ++e)
                    sv[e] = ((m_me >> e) & 1u) ? tot[e] * sscale : -__builtin_inff();
            }
            float mx = max4_f32(sv);
            mx = fmaxf(mx, halo_xor_lane<8>(mx));
            mx = fmaxf(mx, swap16(mx));
            grow = (mx > m);
            mn = grow ? mx : m;
            const float mn_safe = mn == -__builtin_inff() ? 0.0f : mn;
            const float p0 = ex2(sv[0] - mn_safe);
            const float p1 = ex2(sv[1] - mn_safe);
            const float p2 = ex2(sv[2] - mn_safe);
            const float p3 = ex2(sv[3] - mn_safe);
            const float ps_me = (p0 + p1) + (p2 + p3);
            ps = ps_me + halo_xor_lane<8>(ps_me);
            const uint32_t pf_me0 = bf16x2_rne(p0, p1);
            const uint32_t pf_me1 = bf16x2_rne(p2, p3);
            pf_me = (halo_u32x4){
                pf_me0, pf_me1,
                halo_xor_lane_u32<8>(pf_me0), halo_xor_lane_u32<8>(pf_me1),
            };
        } else {
            float tot[8];
#pragma unroll
            for (int w = 0; w < kWaves; ++w) {
                const float4 a = s_x[(w * 2 + 0) * 32 + lane];
                const float4 b = s_x[(w * 2 + 1) * 32 + lane];
                const float v[8] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
#pragma unroll
                for (int e = 0; e < 8; ++e) tot[e] = w == 0 ? v[e] : tot[e] + v[e];
            }
            const halo_u32x4 ok4 = *(const halo_u32x4*)s_ok;
            const uint32_t sh_ok = (uint32_t)(hh * 2);
            const uint32_t ok = ((ok4[0] >> sh_ok) & 3u) |
                                (((ok4[1] >> sh_ok) & 3u) << 2) |
                                (((ok4[2] >> sh_ok) & 3u) << 4) |
                                (((ok4[3] >> sh_ok) & 3u) << 6);
            float sv[8];
            if (__builtin_amdgcn_ballot_w32(ok != 0xffu) == 0u) {
                if (all_hv) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) sv[e] = tot[e] * sscale;
                } else {
#pragma unroll
                    for (int e = 0; e < 8; ++e) sv[e] = hv ? tot[e] * sscale : -__builtin_inff();
                }
            } else {
                const uint32_t m0 = hv ? ok : 0u;
#pragma unroll
                for (int e = 0; e < 8; ++e)
                    sv[e] = ((m0 >> e) & 1u) ? tot[e] * sscale : -__builtin_inff();
            }
            float mx = max8_f32(sv);
            mx = fmaxf(mx, swap16(mx));
            grow = (mx > m);
            mn = grow ? mx : m;
            const float mn_safe = mn == -__builtin_inff() ? 0.0f : mn;
            float ps0 = 0.0f, ps1 = 0.0f;
#pragma unroll
            for (int e = 0; e < 8; e += 2) {
                const float pa = ex2(sv[e]     - mn_safe);
                const float pb = ex2(sv[e + 1] - mn_safe);
                ps0 += pa;
                ps1 += pb;
                pf_me[e >> 1] = bf16x2_rne(pa, pb);
            }
            ps = ps0 + ps1;
        }
        const v16bf pf = p16_from_interleaved(pf_me, hh);
        if (kt == 0) {
            l = ps;
            m = mn;
        } else if (__builtin_amdgcn_ballot_w32(grow) == 0u) {
            l += ps;
        } else {
            const float corr = grow ? ex2(m - mn) : 1.0f;
            l = l * corr + ps;
            m = mn;
#pragma unroll
            for (int c = 0; c < kDW / 16; ++c) o[c] *= corr;
        }

        lds_barrier();                           /* s_kv.vt ready, s_x consumed */

        const unsigned char* v_lo = s_kv.vt + (4 * sl) * kVtGrpBf16 + n * 32
                                  + ((n >> 2) & 1) * 16;
        const unsigned char* v_hi = s_kv.vt + (4 * sl) * kVtGrpBf16 + n * 32
                                  + (((n >> 2) & 1) ^ 1) * 16;
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            halo_u32x4 lo0 = *(const halo_u32x4*)(v_lo + (b * 2 + 0) * kVtGrpBf16);
            halo_u32x4 hi0 = *(const halo_u32x4*)(v_hi + (b * 2 + 0) * kVtGrpBf16);
            halo_u32x4 lo1 = *(const halo_u32x4*)(v_lo + (b * 2 + 1) * kVtGrpBf16);
            halo_u32x4 hi1 = *(const halo_u32x4*)(v_hi + (b * 2 + 1) * kVtGrpBf16);
            sched_barrier();
            union { halo_u32x4 w[2]; v16bf f; } vf0, vf1;
            vf0.w[0] = lo0; vf0.w[1] = hi0;
            vf1.w[0] = lo1; vf1.w[1] = hi1;
            o[b * 2 + 0] = halo::mma(vf0.f, pf, o[b * 2 + 0]);
            o[b * 2 + 1] = halo::mma(vf1.f, pf, o[b * 2 + 1]);
        }
    }

    const float lt = l + swap16(l);
    store_output(r, sp, hg, n, head, sl, lane, hh, hv, o, m, lt, s_kv.out);
}

template <bool FP8, bool H8, class CH>
__global__ __launch_bounds__(kThreads)
void mqa_sparse_h256_kernel(Meta M) {
    if (CH::on) halo_chain_wait();
    (void)M;
    if constexpr (FP8) mqa_sparse_h256_fp8_body<H8>();
    else               mqa_sparse_h256_bf16_body<H8>();
    if (CH::on) halo_chain_done();
}

/* The split partials of a (row, head) merged in chunk order: one wave (32 lanes), each lane
 * owning 8 dims (two contiguous float4 chunks covering dims 0..127 and 128..255). */
__device__ __forceinline__ void mqa_sparse_h256_merge_body(Meta M) {
    const int r = (int)blockIdx.x, head = (int)blockIdx.y, lane = (int)threadIdx.x;
    if (r >= M.rows) return;
    const float* pp = M.part + ((long)r * M.heads + head) * M.splits * kPart;

    float ms = -__builtin_inff(), ls = 0.0f;
    if (lane < M.splits) {
        if (M.align_flags & 4) {
            const v2f ml = *(g_cf32x2)(pp + (long)lane * kPart + kD);
            ms = ml[0];
            ls = ml[1];
        } else {
            ms = pp[(long)lane * kPart + kD];
            ls = pp[(long)lane * kPart + kD + 1];
        }
    }
    const float mx = halo_wave_max(ms);
    const bool live_s = (lane < M.splits) && (ms != -__builtin_inff());
    const float w = live_s ? ex2(ms - mx) : 0.0f;
    uint32_t mask = __builtin_amdgcn_ballot_w32(live_s);

    v4f_t acc0 = (v4f_t){ 0.0f, 0.0f, 0.0f, 0.0f };
    v4f_t acc1 = (v4f_t){ 0.0f, 0.0f, 0.0f, 0.0f };
    const float den = halo_wave_sum(live_s ? ls * w : 0.0f);

    if (mask != 0u) {
        auto load_pair = [&](int s, v4f_t& a, v4f_t& b) __attribute__((always_inline)) {
            const float* ps = pp + (long)s * kPart;
            if (M.align_flags & 4) {
                a = *(g_cf32x4)(ps + lane * 4);
                b = *(g_cf32x4)(ps + 128 + lane * 4);
            } else {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    a[e] = ps[lane * 4 + e];
                    b[e] = ps[128 + lane * 4 + e];
                }
            }
        };
        auto accum_one = [&](int s, const v4f_t& a, const v4f_t& b) __attribute__((always_inline)) {
            const float ws = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(w), s));
            acc0 += a * ws;
            acc1 += b * ws;
        };
        /* Stream 4 splits ahead (up to 16 global_load_b128 in flight) in exact ascending chunk
         * order to hide L2 latency across 8..32 decode splits. */
        if (__builtin_popcount(mask) >= 4) {
            int sc0 = __builtin_ctz(mask); mask &= mask - 1u;
            int sc1 = __builtin_ctz(mask); mask &= mask - 1u;
            int sc2 = __builtin_ctz(mask); mask &= mask - 1u;
            int sc3 = __builtin_ctz(mask); mask &= mask - 1u;
            v4f_t ac0, bc0, ac1, bc1, ac2, bc2, ac3, bc3;
            load_pair(sc0, ac0, bc0);
            load_pair(sc1, ac1, bc1);
            load_pair(sc2, ac2, bc2);
            load_pair(sc3, ac3, bc3);

            while (__builtin_popcount(mask) >= 4) {
                const int sn0 = __builtin_ctz(mask); mask &= mask - 1u;
                const int sn1 = __builtin_ctz(mask); mask &= mask - 1u;
                const int sn2 = __builtin_ctz(mask); mask &= mask - 1u;
                const int sn3 = __builtin_ctz(mask); mask &= mask - 1u;
                v4f_t an0, bn0, an1, bn1, an2, bn2, an3, bn3;
                load_pair(sn0, an0, bn0);
                load_pair(sn1, an1, bn1);
                load_pair(sn2, an2, bn2);
                load_pair(sn3, an3, bn3);

                accum_one(sc0, ac0, bc0);
                accum_one(sc1, ac1, bc1);
                accum_one(sc2, ac2, bc2);
                accum_one(sc3, ac3, bc3);

                sc0 = sn0; sc1 = sn1; sc2 = sn2; sc3 = sn3;
                ac0 = an0; bc0 = bn0; ac1 = an1; bc1 = bn1;
                ac2 = an2; bc2 = bn2; ac3 = an3; bc3 = bn3;
            }
            int tn = 0, st0 = 0, st1 = 0, st2 = 0;
            v4f_t at0{}, bt0{}, at1{}, bt1{}, at2{}, bt2{};
            if (mask != 0u) { st0 = __builtin_ctz(mask); mask &= mask - 1u; load_pair(st0, at0, bt0); tn = 1; }
            if (mask != 0u) { st1 = __builtin_ctz(mask); mask &= mask - 1u; load_pair(st1, at1, bt1); tn = 2; }
            if (mask != 0u) { st2 = __builtin_ctz(mask); mask &= mask - 1u; load_pair(st2, at2, bt2); tn = 3; }

            accum_one(sc0, ac0, bc0);
            accum_one(sc1, ac1, bc1);
            accum_one(sc2, ac2, bc2);
            accum_one(sc3, ac3, bc3);
            if (tn >= 1) accum_one(st0, at0, bt0);
            if (tn >= 2) accum_one(st1, at1, bt1);
            if (tn >= 3) accum_one(st2, at2, bt2);
        } else {
            int tn = 0, st0 = 0, st1 = 0, st2 = 0;
            v4f_t at0{}, bt0{}, at1{}, bt1{}, at2{}, bt2{};
            if (mask != 0u) { st0 = __builtin_ctz(mask); mask &= mask - 1u; load_pair(st0, at0, bt0); tn = 1; }
            if (mask != 0u) { st1 = __builtin_ctz(mask); mask &= mask - 1u; load_pair(st1, at1, bt1); tn = 2; }
            if (mask != 0u) { st2 = __builtin_ctz(mask); mask &= mask - 1u; load_pair(st2, at2, bt2); tn = 3; }
            if (tn >= 1) accum_one(st0, at0, bt0);
            if (tn >= 2) accum_one(st1, at1, bt1);
            if (tn >= 3) accum_one(st2, at2, bt2);
        }
    }

    const float inv = den > 0.0f ? 1.0f / den : 0.0f;
    uint16_t* op = M.out + (long)r * M.o_r + (long)head * M.o_h;
    const uint32_t pk0a = bf16x2_rne(acc0[0] * inv, acc0[1] * inv);
    const uint32_t pk0b = bf16x2_rne(acc0[2] * inv, acc0[3] * inv);
    const uint32_t pk1a = bf16x2_rne(acc1[0] * inv, acc1[1] * inv);
    const uint32_t pk1b = bf16x2_rne(acc1[2] * inv, acc1[3] * inv);
    if (M.align_flags & 2) {
        *(g_u32x2)(op + lane * 4)       = (u32x2_t){ pk0a, pk0b };
        *(g_u32x2)(op + 128 + lane * 4) = (u32x2_t){ pk1a, pk1b };
    } else {
        op[lane * 4 + 0]       = (uint16_t)(pk0a & 0xFFFFu);
        op[lane * 4 + 1]       = (uint16_t)(pk0a >> 16);
        op[lane * 4 + 2]       = (uint16_t)(pk0b & 0xFFFFu);
        op[lane * 4 + 3]       = (uint16_t)(pk0b >> 16);
        op[128 + lane * 4 + 0] = (uint16_t)(pk1a & 0xFFFFu);
        op[128 + lane * 4 + 1] = (uint16_t)(pk1a >> 16);
        op[128 + lane * 4 + 2] = (uint16_t)(pk1b & 0xFFFFu);
        op[128 + lane * 4 + 3] = (uint16_t)(pk1b >> 16);
    }
    if (M.oq) {
        float v0[4] = { bf16w_lo(pk0a), bf16w_hi(pk0a), bf16w_lo(pk0b), bf16w_hi(pk0b) };
        float v1[4] = { bf16w_lo(pk1a), bf16w_hi(pk1a), bf16w_lo(pk1b), bf16w_hi(pk1b) };
        emit_had_i8g_head(v0, v1, lane, head, M.oq + (long)r * M.oq_r, M.os + (long)r * M.os_r,
                          M.oq_g);
    }
}

template <class CH>
__global__ __launch_bounds__(kMergeThreads) void mqa_sparse_h256_merge(Meta M) {
    if (CH::on) halo_chain_wait();
    mqa_sparse_h256_merge_body(M);
    if (CH::on) halo_chain_done();
}

/* [M, heads, D] or packed [M, heads * D] bf16, unit innermost stride (libref parse_head_mat) */
bool head_mat(const RadTensor* t, long rows, long heads, long* rs, long* hs) {
    if (!t || t->dtype != RAD_BF16 || t->shape[0] < rows) return false;
    if (t->rank == 3) {
        if (t->shape[1] != heads || t->shape[2] != kD || t->stride[2] != 1 ||
            t->stride[1] < kD || t->stride[0] < heads * t->stride[1])
            return false;
        *rs = (long)t->stride[0];
        *hs = (long)t->stride[1];
        return true;
    }
    if (t->rank == 2) {
        if (t->shape[1] != heads * kD || t->stride[1] != 1 || t->stride[0] < heads * kD) return false;
        *rs = (long)t->stride[0];
        *hs = kD;
        return true;
    }
    return false;
}

/* The chunk a split launch cuts a slot list of `max_sel` into: at most kMaxSplits chunks of a
 * multiple of 32 slots, at least kMinChunk. A function of the list's width alone. */
int split_chunk(long max_sel) {
    long c = (max_sel + kMaxSplits - 1) / kMaxSplits;
    c = (c + 31) / 32 * 32;
    return (int)std::max<long>(c, kMinChunk);
}

template <bool FP8, bool H8>
int emit_mqa_main(RadStream s, bool chain_main, dim3 grid, Meta m) {
    return chain_main
        ? HALO_EMIT(s, (mqa_sparse_h256_kernel<FP8, H8, r4dchain>),      grid, dim3(kThreads), 0, m)
        : HALO_EMIT(s, (mqa_sparse_h256_kernel<FP8, H8, HaloUnchained>), grid, dim3(kThreads), 0, m);
}

} /* namespace */

extern "C" int64_t halo_rad_mqa_attn_sparse_h256_scratch(const RadArgs* a) {
    const long heads = (long)halo_geti_or(a, "heads", 0);
    long rows = (long)halo_geti_or(a, "M", 0);
    if (rows <= 0 && halo_opt(a, 0)) rows = (long)halo_opt(a, 0)->shape[0];
    if (heads < 1 || heads > 64 || rows < 1) return 0;
    const long parts = std::max<long>(std::min<long>(rows, kSplitRows) * kMaxSplits,
                                      std::min<long>(rows, kSplitRowsWide) * (kMaxSplits / kWideFactor));
    return (int64_t)parts * heads * kPart * 4;
}

extern "C" int halo_rad_mqa_attn_sparse_h256(const RadArgs* a, RadStream s) {
    const RadTensor* q     = halo_opt(a, 0);
    const RadTensor* kv    = halo_opt(a, 1);
    const RadTensor* slots = halo_opt(a, 2);
    const RadTensor* len   = halo_opt(a, 3);
    const RadTensor* out   = halo_opt(a, 4);
    const RadTensor* oq    = halo_opt(a, 5);
    const RadTensor* os    = halo_opt(a, 6);
    if (!q || !kv || !slots || !len || !out) return HALO_NO(RAD_E_INVAL);
    if ((oq != nullptr) != (os != nullptr)) return HALO_NO(RAD_E_INVAL);

    const long M_t   = q->rank >= 2 ? (long)q->shape[0] : 0;
    const long M     = std::min<long>(M_t, (long)halo_geti_or(a, "M", M_t));
    const long heads = (long)halo_geti_or(a, "heads", 0);
    const long D     = (long)halo_geti_or(a, "head_dim", 0);
    const long bs    = (long)halo_geti_or(a, "block_size", 0);
    const float scale = (float)halo_getf(a, "scale", 0.0);
    const char* kvd  = halo_gets(a, "kv_dtype");
    const char* dt   = halo_gets(a, "dtype");

    bool fp8 = false;
    if (kvd && *kvd) {
        if (!std::strcmp(kvd, "fp8_ds")) fp8 = true;
        else if (std::strcmp(kvd, "bf16")) return HALO_NO(RAD_E_UNSUPPORTED);
    }
    if (dt && *dt && std::strcmp(dt, "bf16")) return HALO_NO(RAD_E_UNSUPPORTED);
    if (q->dtype != RAD_BF16 || out->dtype != RAD_BF16 || kv->dtype != (fp8 ? RAD_U8 : RAD_BF16) ||
        slots->dtype != RAD_I32 || len->dtype != RAD_I32)
        return HALO_NO(RAD_E_DTYPE);
    if (M < 1 || M > 65535 || heads < 1 || heads > 64 || D != kD || bs < 1) return HALO_NO(RAD_E_SHAPE);
    if (!std::isfinite(scale) || scale <= 0.0f) return HALO_NO(RAD_E_INVAL);

    long q_r = 0, q_h = 0, o_r = 0, o_h = 0, oq_r = 0, os_r = 0;
    int oq_g = 0;
    if (!head_mat(q, M, heads, &q_r, &q_h) || !head_mat(out, M, heads, &o_r, &o_h))
        return HALO_NO(RAD_E_SHAPE);
    if (oq) {
        if (oq->dtype != RAD_I8 || os->dtype != RAD_F32) return HALO_NO(RAD_E_DTYPE);
        const long qcols = heads * kD, sc128 = heads * (kD / 128), sc256 = heads * (kD / 256);
        if (oq->rank == 2) {
            if (oq->shape[0] < M || oq->shape[1] != qcols || oq->stride[1] != 1 ||
                oq->stride[0] < qcols)
                return HALO_NO(RAD_E_SHAPE);
            oq_r = (long)oq->stride[0];
        } else if (oq->rank == 3) {
            if (oq->shape[0] < M || oq->shape[1] != heads || oq->shape[2] != kD ||
                oq->stride[2] != 1 || oq->stride[1] != kD || oq->stride[0] < qcols)
                return HALO_NO(RAD_E_SHAPE);
            oq_r = (long)oq->stride[0];
        } else {
            return HALO_NO(RAD_E_SHAPE);
        }
        if (os->rank == 2) {
            if (os->shape[0] < M || os->stride[1] != 1 || os->stride[0] < os->shape[1])
                return HALO_NO(RAD_E_SHAPE);
            if (os->shape[1] == sc128) oq_g = 128;
            else if (os->shape[1] == sc256) oq_g = 256;
            else return HALO_NO(RAD_E_SHAPE);
            os_r = (long)os->stride[0];
        } else if (os->rank == 3) {
            if (os->shape[0] < M || os->shape[1] != heads || os->stride[2] != 1)
                return HALO_NO(RAD_E_SHAPE);
            if (os->shape[2] == kD / 128) oq_g = 128;
            else if (os->shape[2] == kD / 256) oq_g = 256;
            else return HALO_NO(RAD_E_SHAPE);
            const long ngrp = kD / oq_g;
            if (os->stride[1] != ngrp || os->stride[0] < heads * ngrp) return HALO_NO(RAD_E_SHAPE);
            os_r = (long)os->stride[0];
        } else {
            return HALO_NO(RAD_E_SHAPE);
        }
        if (((uintptr_t)oq->data & 3) || (oq_r & 3)) return HALO_NO(RAD_E_UNSUPPORTED);
    }
    const long row = fp8 ? 2 * kD + 4 * (2 * kD / 128) : 2 * kD;
    if (kv->rank != 4 || kv->shape[0] < 1 || kv->shape[1] != 1 || kv->shape[2] != bs ||
        kv->shape[3] < row || kv->stride[3] != 1 || kv->stride[2] < row ||
        kv->stride[0] < bs * kv->stride[2] || (long)kv->shape[0] * bs > INT_MAX)
        return HALO_NO(RAD_E_SHAPE);
    if (slots->rank != 2 || slots->shape[0] < M || slots->shape[1] < 1 ||
        slots->shape[1] > INT_MAX || slots->stride[1] < 1 ||
        slots->stride[0] < slots->shape[1] * slots->stride[1])
        return HALO_NO(RAD_E_SHAPE);
    if (len->rank != 1 || len->shape[0] < M || len->stride[0] < 1) return HALO_NO(RAD_E_SHAPE);
    /* Key rows are read 16 bytes at a time (bf16 K/V halves or fp8 K/V + float4 scales). */
    const long eb = fp8 ? 1 : 2, al = 16;
    if (((uintptr_t)kv->data % al) || (kv->stride[0] * eb) % al || (kv->stride[2] * eb) % al)
        return HALO_NO(RAD_E_UNSUPPORTED);

    Meta m{};
    m.q = (const uint16_t*)q->data;
    m.kv = (const uint8_t*)kv->data;
    m.slots = (const int32_t*)slots->data;
    m.len = (const int32_t*)len->data;
    m.out = (uint16_t*)out->data;
    if (oq) {
        m.oq = (int8_t*)oq->data;
        m.os = (float*)os->data;
        m.oq_r = oq_r;
        m.os_r = os_r;
        m.oq_g = oq_g;
    }
    m.q_r = q_r; m.q_h = q_h; m.o_r = o_r; m.o_h = o_h;
    m.kv_p = (long)kv->stride[0] * eb;           /* bytes */
    m.kv_t = (long)kv->stride[2] * eb;
    m.sl_r = (long)slots->stride[0]; m.sl_c = (long)slots->stride[1];
    m.ln_s = (long)len->stride[0];
    m.rows = (int)M;
    m.heads = (int)heads;
    m.bs = (int)bs;
    m.max_sel = (int)slots->shape[1];
    m.max_slots = (int)((long)kv->shape[0] * bs);
    m.sscale = scale * 1.4426950408889634f * (fp8 ? kFp8E8Fix : 1.0f);
    m.chunk = m.max_sel;
    m.splits = 1;
    if (M <= kSplitRowsWide) {
        const int chunk = split_chunk(m.max_sel) * (M > kSplitRows ? kWideFactor : 1);
        const int splits = (m.max_sel + chunk - 1) / chunk;
        const int64_t need = (int64_t)M * heads * splits * kPart * 4;
        if (splits > 1 && a->scratch && a->scratch_bytes >= need) {
            m.chunk = chunk;
            m.splits = splits;
            m.part = (float*)a->scratch;
        }
    }
    const bool flat_kv = (m.kv_p == (long)m.bs * m.kv_t);
    const bool kv_off32 = flat_kv && m.kv_t > 0 && m.kv_t < (1L << 20) &&
                          (uint64_t)m.max_slots * (uint64_t)m.kv_t + 1024ull < (1ull << 32);
    m.align_flags =
        ((((uintptr_t)q->data   & 15) == 0 && (q_r & 7) == 0 && (q_h & 7) == 0) ? 1 : 0) |
        ((((uintptr_t)out->data & 15) == 0 && (o_r & 7) == 0 && (o_h & 7) == 0) ? 2 : 0) |
        ((m.part != nullptr && ((uintptr_t)m.part & 15) == 0) ? 4 : 0) |
        (flat_kv ? 8 : 0) |
        ((m.sl_c == 1) ? 16 : 0) |
        (kv_off32 ? 32 : 0);

    const long hg = (heads + 15) / 16;
    const uint32_t gx = (uint32_t)M;
    const dim3 grid(gx, (unsigned)m.splits, (unsigned)hg);
    const bool chain_req = halo_geti_or(a, "chain", 0) != 0 && M <= 32;
    const long main_blocks = (long)gx * (long)m.splits * hg;
    const bool chain_main = chain_req && main_blocks * kWaves <= 384 && main_blocks <= 128;
    const bool h8 = heads <= 8;
    const int rc = fp8
        ? (h8 ? emit_mqa_main<true,  true>(s, chain_main, grid, m)
              : emit_mqa_main<true,  false>(s, chain_main, grid, m))
        : (h8 ? emit_mqa_main<false, true>(s, chain_main, grid, m)
              : emit_mqa_main<false, false>(s, chain_main, grid, m));
    if (rc != RAD_OK || !m.part) return rc;
    const uint32_t mgx = (uint32_t)M;
    const bool chain_merge = chain_req && (long)mgx * heads <= 128;
    const dim3 mgrid(mgx, (unsigned)heads);
    return chain_merge ? HALO_EMIT(s, mqa_sparse_h256_merge<r4dchain>,      mgrid, dim3(kMergeThreads), 0, m)
                       : HALO_EMIT(s, mqa_sparse_h256_merge<HaloUnchained>, mgrid, dim3(kMergeThreads), 0, m);
}
