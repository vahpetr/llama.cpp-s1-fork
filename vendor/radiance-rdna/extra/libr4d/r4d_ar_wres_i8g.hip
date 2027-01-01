/* r4d_ar_wres_i8g.hip -- two-rank exact all-reduce fused with NemoChonk's wide-residual write
 * port (optional local bf16 u + u2 combine before push) and 1- or 2-port wide-residual read +
 * RMSNorm + width-128 Walsh-Hadamard + per-group (128 or 256) int8 quantisation in one launch.
 *
 * Matches ar_wres_write followed by wres_read_had_quant_i8g (1-port) or
 * wres_read_had_quant_i8g_dual (2-port):
 *   - Updates S in place using ar_wres_write's exact coefficients, rounding and stream order.
 *   - Collapses the updated streams directly from registers into 1 or 2 read ports without
 *     re-reading S from HBM (for n <= 4096; wider n re-reads L1-hot S on pass 2).
 *
 * Kernel forms share the same ArInst transport and sequence counters (r4d_ar_seq.h):
 *   1. Direct-in-register coded P2P (prefill, n <= 4096, n % 256 == 0): zero dynamic LDS,
 *      8 columns/lane (16B S loads/stores, 8B q stores, 16-lane DPP FWHT via r4d_fwht_part<8,16>),
 *      up to S = 16 stages, single-pass checksum+decode into registers (eliminating the second
 *      uncached read of peer scratch), non-temporal S streaming above L3 capacity, and LDS-only
 *      DPP handshake barriers.
 *   2. LDS-batched coded P2P (prefill, n > 4096, n % 256 == 0): 1024 threads, S = 1 or 4 stages,
 *      with LDS-only DPP handshake barriers.
 *   3. Direct-in-register P2P (decode / verify, 512 <= n <= 4096, n % 256 == 0): zero dynamic LDS,
 *      exact row-matched wave count (n/256 waves/row, 0% idle waves), r4d_chain_wait_vec(),
 *      overlapped seq/parity atomics with u loads, deferred link-gate/parity/S/gain/logit
 *      prefetch during PCIe RTT, and 16B S / 8B q vectorised stores.
 *   4. LDS-staged register P2P (decode / verify, non-256-aligned n or n == 256) and plain /
 *      host-mailbox twin (stage != 0 or uncoded shapes).
 *
 * Every path calls r4d_ar_link_landed after its last handshake so the row safely participates in
 * early link-gate release (RAD_LINK_ENDED over P2P, RAD_OK over host mailbox). */
#include <hip/hip_runtime.h>

#include "r4d.h"
#include "r4d_ar_arc2.h"
#include "r4d_ar_seq.h"
#include "r4d_ar_wres.h"
#include "r4d_ar_wres_i8g.h"
#include "r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_fwht.h"
#include "r4d_q8.h"

#include <cstdint>
#include <cstring>

namespace {

constexpr uint32_t kWave = 32;
constexpr uint32_t kCodedThreads = 1024;
constexpr unsigned long long kSpinMax = 4000000000ULL;
constexpr size_t kMaxDynLds = 49152u;
constexpr size_t kNarrowDynLds = 12288u;

/* Single packed kernel-argument block placed at kernarg offset 0. Accessing each sub-phase
 * through arwi_karg() reloads only that phase's pointers and strides from scalar L1 instead of
 * keeping every phase's arguments live simultaneously in SGPRs across loops. */
struct ArwiKargs {
    R4dArWresI8gArgs A;
    int4*         peer_base;
    const int4*   my_base;
    unsigned int* peer_flags;
    unsigned int* my_flags;
    unsigned int* seq_ctrs;
    long long*    gate;
    unsigned int* gate_ctr;
    long          stage;
    int           slot_stride16;
    int           drain;
    int           acq;
    unsigned int  nbw;
    int           batch_rows;
    int           use_nt_s;
};
static_assert(sizeof(ArwiKargs) <= RAD_CHAIN_KARG_OFF,
              "ArwiKargs overlaps chain record");

typedef const __attribute__((address_space(4))) ArwiKargs ArwiKargsKarg;
using ArwiKarg = ArwiKargsKarg*;
__device__ __forceinline__ ArwiKarg arwi_karg() {
    ArwiKarg p = (ArwiKarg)__builtin_amdgcn_kernarg_segment_ptr();
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+s"(p));
#endif
    return p;
}

__device__ __forceinline__ unsigned int arwi_wave_sum_u32(unsigned int h) {
    h += r4d_xor_lane_u32<16>(h);
    h += r4d_xor_lane_u32<8>(h);
    h += r4d_xor_lane_u32<4>(h);
    h += r4d_xor_lane_u32<2>(h);
    h += r4d_xor_lane_u32<1>(h);
    return h;
}

__device__ __forceinline__ void arwi_store_rel(unsigned int* p, unsigned int v) {
    __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ r4d_u32x4 arwi_i4_to_u4(int4 v) {
    return r4d_u32x4{ (uint32_t)v.x, (uint32_t)v.y, (uint32_t)v.z, (uint32_t)v.w };
}

__device__ __forceinline__ int4 arwi_u4_to_i4(r4d_u32x4 v) {
    return make_int4((int)v[0], (int)v[1], (int)v[2], (int)v[3]);
}

__device__ __forceinline__ unsigned int arwi_archk_u4v(r4d_u32x4 v, unsigned int e) {
    return r4d_archk_mix(v[0], e) + r4d_archk_mix(v[1], e + 1u) +
           r4d_archk_mix(v[2], e + 2u) + r4d_archk_mix(v[3], e + 3u);
}

__device__ __forceinline__ r4d_u32x4 arwi_load_u4(const void* p, bool nt) {
    if (nt) return __builtin_nontemporal_load(reinterpret_cast<const r4d_u32x4*>(p));
    return *reinterpret_cast<const r4d_u32x4*>(p);
}

__device__ __forceinline__ void arwi_store_u4(void* p, r4d_u32x4 v, bool nt) {
    if (nt) __builtin_nontemporal_store(v, reinterpret_cast<r4d_u32x4*>(p));
    else *reinterpret_cast<r4d_u32x4*>(p) = v;
}

/* Exact bf16x8 add matching r4d_ar_oneshot_2rank_exact.hip's vadd<__hip_bfloat16, 8>. */
__device__ __forceinline__ r4d_u32x4 arwi_add_bf16x8_u4(r4d_u32x4 a, r4d_u32x4 b) {
    return r4d_u32x4{
        bf16x2_rne_nan(bf16w_lo(a[0]) + bf16w_lo(b[0]), bf16w_hi(a[0]) + bf16w_hi(b[0])),
        bf16x2_rne_nan(bf16w_lo(a[1]) + bf16w_lo(b[1]), bf16w_hi(a[1]) + bf16w_hi(b[1])),
        bf16x2_rne_nan(bf16w_lo(a[2]) + bf16w_lo(b[2]), bf16w_hi(a[2]) + bf16w_hi(b[2])),
        bf16x2_rne_nan(bf16w_lo(a[3]) + bf16w_lo(b[3]), bf16w_hi(a[3]) + bf16w_hi(b[3]))
    };
}

__device__ __forceinline__ int4 arwi_add_bf16x8(const int4& a, const int4& b) {
    return arwi_u4_to_i4(arwi_add_bf16x8_u4(arwi_i4_to_u4(a), arwi_i4_to_u4(b)));
}

__device__ __forceinline__ r4d_u32x4 arwi_u_word_u4(const r4d_u32x4* __restrict__ u4,
                                                    const r4d_u32x4* __restrict__ u2_4, int k) {
    const r4d_u32x4 a = u4[k];
    return u2_4 ? arwi_add_bf16x8_u4(a, u2_4[k]) : a;
}

__device__ __forceinline__ int4 arwi_u_word(const int4* __restrict__ u4,
                                            const int4* __restrict__ u2_4, int k) {
    const int4 a = u4[k];
    return u2_4 ? arwi_add_bf16x8(a, u2_4[k]) : a;
}

/* Single-pass coded checksum + decode over wave chunks [k0, k0 + 32): reads the fine-grained
 * peer slot once instead of once for r4d_arc2_sum and again for r4d_arc2_get. Bit-identical to
 * r4d_arc2_sum + r4d_arc2_get in r4d_ar_arc2.h. */
__device__ __forceinline__ r4d_u32x4 arwi_arc2_sum_get(
    const R4dArc2& s, int k0, unsigned int& hh) {
    const int lane = (int)(threadIdx.x & 31u);
    const unsigned bw = s.bases[k0 >> 5];
    if (lane == 0) hh += r4d_archk_mix(bw, R4D_ARC2_BASES + (unsigned)(k0 >> 5));
    unsigned ld[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const unsigned at = 3u * (unsigned)k0 + (unsigned)(32 * j + lane);
        ld[j] = s.packed[at];
        hh += r4d_archk_mix(ld[j], at);
    }
    const unsigned base = (bw >> ((lane >> 3) * 8)) & 0xffu;
    unsigned sp = 0u;
    if (base == 0xFFu) {
        sp = s.spill[k0 + lane];
        hh += r4d_archk_mix(sp, R4D_ARC2_SPILL + (unsigned)(k0 + lane));
    }
    unsigned w[3];
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int q = 3 * lane + i, sl = q & 31, j = q >> 5;
        const unsigned a0 = r4d_arc_shfl(ld[0], sl);
        const unsigned a1 = r4d_arc_shfl(ld[1], sl);
        const unsigned a2 = r4d_arc_shfl(ld[2], sl);
        w[i] = (j == 0) ? a0 : (j == 1) ? a1 : a2;
    }
    if (base == 0xFFu) return r4d_u32x4{ w[0], w[1], w[2], sp };
    return arwi_i4_to_u4(r4d_arc_dec(w, base));
}

/* LDS-only DPP publish of a stage's push checksum and release flag, avoiding __syncthreads()'s
 * vector-cache invalidation and ds_bpermute wave shuffles. */
__device__ __forceinline__ void arwi_archk_publish(
    unsigned int hck, unsigned int* peer_flags, unsigned int nbw,
    unsigned int slot, unsigned int v, unsigned int seq, int drain,
    bool late, unsigned int* s_ck_put, uint32_t nw) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & (kWave - 1u);
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(tid >> 5));
    hck = arwi_wave_sum_u32(hck);
    if (lane == 0u) s_ck_put[wave] = hck;
    if (drain == 1 || late) __threadfence_system();
    else asm volatile("s_wait_storecnt 0x0" ::: "memory");
    r4d_lds_barrier();
    if (tid == 0u) {
        unsigned int t = 0u;
        for (uint32_t w = 0u; w < nw; ++w) t += s_ck_put[w];
        unsigned int* const cw = r4d_archk_word(peer_flags, nbw, slot, v);
        if (late) {
            arwi_store_rel(cw, t + seq * R4D_ARCHK_SALT);
        } else {
            __hip_atomic_store(cw, t + seq * R4D_ARCHK_SALT, __ATOMIC_RELAXED,
                               __HIP_MEMORY_SCOPE_SYSTEM);
            if (drain == 2) __threadfence_system();
            arwi_store_rel(&peer_flags[v], seq);
        }
    }
}

/* LDS-only DPP push-check wait matching r4d_archk_wait (r4d_ar_seq.h). */
template <typename F>
__device__ __forceinline__ void arwi_archk_wait(
    unsigned int* my_flags, unsigned int nbw, unsigned int slot,
    unsigned int v, unsigned int seq, unsigned int* s_ck_chk,
    unsigned int& s_ck_ok, uint32_t nw, const F& rehash) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & (kWave - 1u);
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(tid >> 5));
    const unsigned long long t0 = (tid == 0u) ? wall_clock64() : 0ull;
    for (;;) {
        const unsigned int want = (tid == 0u)
            ? __hip_atomic_load(r4d_archk_word(my_flags, nbw, slot, v),
                                __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)
            : 0u;
        unsigned int h = 0u;
        rehash(h);
        h = arwi_wave_sum_u32(h);
        if (lane == 0u) s_ck_chk[wave] = h;
        r4d_lds_barrier();
        if (tid == 0u) {
            unsigned int t = 0u;
            for (uint32_t w = 0u; w < nw; ++w) t += s_ck_chk[w];
            const bool ok = (t + seq * R4D_ARCHK_SALT == want);
            if (!ok && wall_clock64() - t0 > R4D_ARCHK_DEADLINE) __builtin_trap();
            s_ck_ok = ok ? 1u : 0u;
        }
        r4d_lds_barrier();
        if (s_ck_ok) return;
        r4d_lds_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
        __builtin_amdgcn_s_sleep(2);
    }
}

/* Word handshake identical to r4d_ar_word_handshake, with a `prefetch` callback invoked after
 * pushing and publishing `peer_flags[b]` and before spinning on `my_flags[b]`, overlapping
 * independent HBM reads (S, norm gains, logits, parity updates) with the PCIe round-trip. */
template <uint32_t MAX_NW, typename P, typename PRE, typename F>
__device__ __forceinline__ void arwi_word_handshake_prefetch(
    unsigned int* peer_flags, unsigned int* my_flags, unsigned int nbw,
    unsigned int slot, unsigned int b, unsigned int seq, int drain,
    uint32_t nw, const P& push, const PRE& prefetch, const F& rehash) {
    __shared__ unsigned int s_wput[MAX_NW];
    __shared__ unsigned int s_wchk[MAX_NW];
    __shared__ unsigned int s_wok;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & (kWave - 1u);
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(tid >> 5));
    const bool late = (drain == 4);
    if (late) {
        if (tid == 0u) arwi_store_rel(&peer_flags[b], seq);
        const unsigned long long t0 = wall_clock64();
        while (wall_clock64() - t0 < 2000ull) __builtin_amdgcn_s_sleep(8);
    }
    unsigned int hck = 0u;
    push(hck);
    hck = arwi_wave_sum_u32(hck);
    if (lane == 0u) s_wput[wave] = hck;
    if (drain == 1 || late) __threadfence_system();
    else asm volatile("s_wait_storecnt 0x0" ::: "memory");
    r4d_lds_barrier();
    if (tid == 0u) {
        unsigned int t = 0u;
        for (uint32_t w = 0u; w < nw; ++w) t += s_wput[w];
        unsigned int* const cw = r4d_archk_word(peer_flags, nbw, slot, b);
        if (late) {
            arwi_store_rel(cw, t + seq * R4D_ARCHK_SALT);
        } else {
            __hip_atomic_store(cw, t + seq * R4D_ARCHK_SALT, __ATOMIC_RELAXED,
                               __HIP_MEMORY_SCOPE_SYSTEM);
            if (drain == 2) __threadfence_system();
            arwi_store_rel(&peer_flags[b], seq);
        }
    }
    prefetch();
    if (tid == 0u) {
        unsigned long long z = 0;
        while (r4d_ar_seq_behind(__hip_atomic_load(&my_flags[b], __ATOMIC_RELAXED,
                                                   __HIP_MEMORY_SCOPE_SYSTEM), seq)) {
            if (++z > kSpinMax) __builtin_trap();
        }
    }
    r4d_lds_barrier();
    const unsigned long long t0 = (tid == 0u) ? wall_clock64() : 0ull;
    for (;;) {
        const unsigned int want = (tid == 0u)
            ? __hip_atomic_load(r4d_archk_word(my_flags, nbw, slot, b),
                                __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)
            : 0u;
        unsigned int h = 0u;
        rehash(h);
        h = arwi_wave_sum_u32(h);
        if (lane == 0u) s_wchk[wave] = h;
        r4d_lds_barrier();
        if (tid == 0u) {
            unsigned int t = 0u;
            for (uint32_t w = 0u; w < nw; ++w) t += s_wchk[w];
            const bool ok = (t + seq * R4D_ARCHK_SALT == want);
            if (!ok && wall_clock64() - t0 > R4D_ARCHK_DEADLINE) __builtin_trap();
            s_wok = ok ? 1u : 0u;
        }
        r4d_lds_barrier();
        if (s_wok) return;
        r4d_lds_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
        __builtin_amdgcn_s_sleep(2);
    }
}

/* Compute write (beta, gamma) and read (f0, optional f1) rounded bf16 factors into LDS once per
 * workgroup ahead of the sequence barrier, matching r4d_ar_wres.h and r4d_nemochonk_elem_bf16.hip. */
template <int PORTS>
__device__ __forceinline__ void arwi_load_cf(ArwiKarg K, float s_cf[4][R4D_ARWRES_MAX]) {
    const uint32_t tid = threadIdx.x;
    if (tid < 4u * (uint32_t)R4D_ARWRES_MAX) {
        const int which = (int)(tid >> 3);
        const int k = (int)(tid & 7u);
        float v = 0.0f;
        if (k < K->A.ns) {
            if (which == 0) {
                v = arw_rnd(2.0f * arw_sigm(arw_coef_at(K->A.wl, K->A.wbf16, K->A.wst, k)));
            } else if (which == 1) {
                const float fg = K->A.mf * arw_sigm(-arw_coef_at(K->A.rl, K->A.rbf16, K->A.rst, k));
                v = arw_rnd(1.0f - fg);
            } else if (which == 2) {
                v = arw_rnd(arw_sigm(arw_coef_at(K->A.r[0], K->A.pbf16[0], K->A.rst_p[0], k)));
            } else if (PORTS == 2) {
                v = arw_rnd(arw_sigm(arw_coef_at(K->A.r[1], K->A.pbf16[1], K->A.rst_p[1], k)));
            }
        }
        s_cf[which][k] = v;
    }
}

/* Wave-1 variant of arwi_load_cf (requires THR >= 64) so wave 0 does not wait on logit loads or
 * expf before polling my_flags during the PCIe RTT. */
template <int PORTS>
__device__ __forceinline__ void arwi_load_cf_w1(ArwiKarg K, float s_cf[4][R4D_ARWRES_MAX]) {
    const uint32_t ctid = threadIdx.x - kWave;
    if (ctid < 4u * (uint32_t)R4D_ARWRES_MAX) {
        const int which = (int)(ctid >> 3);
        const int k = (int)(ctid & 7u);
        float v = 0.0f;
        if (k < K->A.ns) {
            if (which == 0) {
                v = arw_rnd(2.0f * arw_sigm(arw_coef_at(K->A.wl, K->A.wbf16, K->A.wst, k)));
            } else if (which == 1) {
                const float fg = K->A.mf * arw_sigm(-arw_coef_at(K->A.rl, K->A.rbf16, K->A.rst, k));
                v = arw_rnd(1.0f - fg);
            } else if (which == 2) {
                v = arw_rnd(arw_sigm(arw_coef_at(K->A.r[0], K->A.pbf16[0], K->A.rst_p[0], k)));
            } else if (PORTS == 2) {
                v = arw_rnd(arw_sigm(arw_coef_at(K->A.r[1], K->A.pbf16[1], K->A.rst_p[1], k)));
            }
        }
        s_cf[which][k] = v;
    }
}

/* ================================================= 8-column-per-lane direct-in-register helpers */
/* For n % 256 == 0, each wave owns 256 contiguous columns (two 128-column FWHT blocks, 8 columns
 * per lane): lanes 0..15 hold block 2*lw and lanes 16..31 hold block 2*lw+1. This matches
 * r4d_arc2's 32-word wave layout directly, eliminating dynamic LDS staging of reduced U. */

template <int PORTS>
__device__ __forceinline__ void arwi_preload_gains8(
    ArwiKarg K, uint32_t lw, uint32_t lane, float g_pre[PORTS][8]) {
    typedef float f4a4 __attribute__((ext_vector_type(4), aligned(4)));
    typedef uint32_t u4a2 __attribute__((ext_vector_type(4), aligned(2)));
    const float wadd = K->A.wadd;
    const int wf32 = K->A.wf32;
    const uint32_t c_base = lw * 256u;
    const uint32_t l8 = lane * 8u;
#pragma unroll
    for (int p = 0; p < PORTS; ++p) {
        const void* __restrict__ wp = K->A.w[p];
        if (wf32) {
            const f4a4 g0 = *reinterpret_cast<const f4a4*>(((const float*)wp + c_base) + l8);
            const f4a4 g1 = *reinterpret_cast<const f4a4*>(((const float*)wp + c_base) + l8 + 4u);
            g_pre[p][0] = g0[0] + wadd; g_pre[p][1] = g0[1] + wadd;
            g_pre[p][2] = g0[2] + wadd; g_pre[p][3] = g0[3] + wadd;
            g_pre[p][4] = g1[0] + wadd; g_pre[p][5] = g1[1] + wadd;
            g_pre[p][6] = g1[2] + wadd; g_pre[p][7] = g1[3] + wadd;
        } else {
            const u4a2 gv = *reinterpret_cast<const u4a2*>(((const uint16_t*)wp + c_base) + l8);
            g_pre[p][0] = bf16w_lo(gv[0]) + wadd; g_pre[p][1] = bf16w_hi(gv[0]) + wadd;
            g_pre[p][2] = bf16w_lo(gv[1]) + wadd; g_pre[p][3] = bf16w_hi(gv[1]) + wadd;
            g_pre[p][4] = bf16w_lo(gv[2]) + wadd; g_pre[p][5] = bf16w_hi(gv[2]) + wadd;
            g_pre[p][6] = bf16w_lo(gv[3]) + wadd; g_pre[p][7] = bf16w_hi(gv[3]) + wadd;
        }
    }
}

/* Pure global loads of 8 norm gains per lane with zero dependent ALU so wave 0 enters the
 * my_flags poll without waiting for HBM latency. */
template <int PORTS>
__device__ __forceinline__ void arwi_preload_gains8_raw(
    ArwiKarg K, uint32_t lw, uint32_t lane, r4d_u32x4 g_raw[PORTS][2]) {
    typedef uint32_t u4a4 __attribute__((ext_vector_type(4), aligned(4)));
    typedef uint32_t u4a2 __attribute__((ext_vector_type(4), aligned(2)));
    const int wf32 = K->A.wf32;
    const uint32_t c_base = lw * 256u;
    const uint32_t l8 = lane * 8u;
#pragma unroll
    for (int p = 0; p < PORTS; ++p) {
        const void* __restrict__ wp = K->A.w[p];
        if (wf32) {
            const u4a4 g0 = *reinterpret_cast<const u4a4*>(((const float*)wp + c_base) + l8);
            const u4a4 g1 = *reinterpret_cast<const u4a4*>(((const float*)wp + c_base) + l8 + 4u);
            g_raw[p][0] = r4d_u32x4{ g0[0], g0[1], g0[2], g0[3] };
            g_raw[p][1] = r4d_u32x4{ g1[0], g1[1], g1[2], g1[3] };
        } else {
            const u4a2 gv = *reinterpret_cast<const u4a2*>(((const uint16_t*)wp + c_base) + l8);
            g_raw[p][0] = r4d_u32x4{ gv[0], gv[1], gv[2], gv[3] };
            g_raw[p][1] = r4d_u32x4{ 0u, 0u, 0u, 0u };
        }
    }
}

/* Update 8 columns of S across all streams using 16B loads/stores and immediately collapse the
 * updated streams into 1 or 2 read ports in registers. */
template <int PORTS, bool PRELOAD_S>
__device__ __forceinline__ void arwi_update_collapse8(
    ArwiKarg K, const float s_cf[4][R4D_ARWRES_MAX],
    const r4d_u32x4& u_red, long row, uint32_t c_base, uint32_t l8,
    const r4d_u32x4& sp0, const r4d_u32x4& sp1, const r4d_u32x4& sp2,
    bool nt_s, r4d_u32x4& out_h0, r4d_u32x4& out_h1) {
    const float uv[8] = {
        bf16w_lo(u_red[0]), bf16w_hi(u_red[0]),
        bf16w_lo(u_red[1]), bf16w_hi(u_red[1]),
        bf16w_lo(u_red[2]), bf16w_hi(u_red[2]),
        bf16w_lo(u_red[3]), bf16w_hi(u_red[3])
    };
    float a0[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    float a1[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    uint16_t* const srow_base = K->A.s_buf + row * K->A.sld + c_base;
    const long stride_n = (long)K->A.n;
    const int ns = K->A.ns;

    auto step_stream = [&](int k, const r4d_u32x4& sv4, void* sk) {
        const float sb[8] = {
            bf16w_lo(sv4[0]), bf16w_hi(sv4[0]),
            bf16w_lo(sv4[1]), bf16w_hi(sv4[1]),
            bf16w_lo(sv4[2]), bf16w_hi(sv4[2]),
            bf16w_lo(sv4[3]), bf16w_hi(sv4[3])
        };
        const float g = s_cf[1][k], b = s_cf[0][k];
        const float f0 = s_cf[2][k];
        const float f1 = (PORTS == 2) ? s_cf[3][k] : 0.0f;
        uint32_t nhi[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float kept = __uint_as_float(bf16_hi_rne_nan(sb[j] * g) & 0xFFFF0000u);
            const float add = uv[j] * b;
            const uint32_t hi = bf16_hi_rne_nan(kept + add);
            nhi[j] = hi;
            const float sv = __uint_as_float(hi & 0xFFFF0000u);
            a0[j] = a0[j] + f0 * sv;
            if constexpr (PORTS == 2) a1[j] = a1[j] + f1 * sv;
        }
        const r4d_u32x4 out_s = {
            bf16_pack_hi(nhi[0], nhi[1]), bf16_pack_hi(nhi[2], nhi[3]),
            bf16_pack_hi(nhi[4], nhi[5]), bf16_pack_hi(nhi[6], nhi[7])
        };
        arwi_store_u4(sk, out_s, nt_s);
    };

    if constexpr (PRELOAD_S) {
        if (ns > 0) step_stream(0, sp0, srow_base + l8);
        if (ns > 1) step_stream(1, sp1, (srow_base + stride_n) + l8);
        if (ns > 2) step_stream(2, sp2, (srow_base + 2L * stride_n) + l8);
    } else if (ns == 3) {
        const r4d_u32x4 sv0 = arwi_load_u4(srow_base + l8, nt_s);
        const r4d_u32x4 sv1 = arwi_load_u4((srow_base + stride_n) + l8, nt_s);
        const r4d_u32x4 sv2 = arwi_load_u4((srow_base + 2L * stride_n) + l8, nt_s);
        step_stream(0, sv0, srow_base + l8);
        step_stream(1, sv1, (srow_base + stride_n) + l8);
        step_stream(2, sv2, (srow_base + 2L * stride_n) + l8);
    } else if (ns <= 4) {
        r4d_u32x4 sv0 = {}, sv1 = {}, sv2 = {}, sv3 = {};
        if (ns > 0) sv0 = arwi_load_u4(srow_base + l8, nt_s);
        if (ns > 1) sv1 = arwi_load_u4((srow_base + stride_n) + l8, nt_s);
        if (ns > 2) sv2 = arwi_load_u4((srow_base + 2L * stride_n) + l8, nt_s);
        if (ns > 3) sv3 = arwi_load_u4((srow_base + 3L * stride_n) + l8, nt_s);
        if (ns > 0) step_stream(0, sv0, srow_base + l8);
        if (ns > 1) step_stream(1, sv1, (srow_base + stride_n) + l8);
        if (ns > 2) step_stream(2, sv2, (srow_base + 2L * stride_n) + l8);
        if (ns > 3) step_stream(3, sv3, (srow_base + 3L * stride_n) + l8);
    } else {
        for (int k = 0; k < ns; ++k) {
            void* const sk = (srow_base + (long)k * stride_n) + l8;
            step_stream(k, arwi_load_u4(sk, nt_s), sk);
        }
    }

    out_h0 = r4d_u32x4{
        bf16x2_rne_nan(a0[0], a0[1]), bf16x2_rne_nan(a0[2], a0[3]),
        bf16x2_rne_nan(a0[4], a0[5]), bf16x2_rne_nan(a0[6], a0[7])
    };
    if constexpr (PORTS == 2) {
        out_h1 = r4d_u32x4{
            bf16x2_rne_nan(a1[0], a1[1]), bf16x2_rne_nan(a1[2], a1[3]),
            bf16x2_rne_nan(a1[4], a1[5]), bf16x2_rne_nan(a1[6], a1[7])
        };
    }
}

/* Sum of squares over 8 columns/lane reproducing the exact floating-point reduction tree of
 * 32-lane r4d_wave_sum over 4 columns/lane (for both SUB=1 128-col groups and SUB=2 256-col
 * groups). Each lane's first 4 elements map to even 32-lane index 2*hlane and its last 4 elements
 * map to odd index 2*hlane+1; reducing even and odd halves separately with xor 8, 4, 2, 1 and
 * summing them at the end executes the identical addition tree as xor 16, 8, 4, 2, 1 on 32 lanes. */
template <int SUB>
__device__ __forceinline__ float arwi_sumsq8_group(const r4d_u32x4& h) {
    float s_lo = 0.0f;
    {
        const float x0 = bf16w_lo(h[0]), x1 = bf16w_hi(h[0]);
        const float x2 = bf16w_lo(h[1]), x3 = bf16w_hi(h[1]);
        s_lo += x0 * x0; s_lo += x1 * x1; s_lo += x2 * x2; s_lo += x3 * x3;
    }
    float s_hi = 0.0f;
    {
        const float x4 = bf16w_lo(h[2]), x5 = bf16w_hi(h[2]);
        const float x6 = bf16w_lo(h[3]), x7 = bf16w_hi(h[3]);
        s_hi += x4 * x4; s_hi += x5 * x5; s_hi += x6 * x6; s_hi += x7 * x7;
    }
    if constexpr (SUB == 2) {
        s_lo += swap16(s_lo);
        s_hi += swap16(s_hi);
    }
    s_lo = r4d_xor_sum<16>(s_lo);
    s_hi = r4d_xor_sum<16>(s_hi);
    return s_lo + s_hi;
}

/* RMSNorm gain + optional unrotated bf16 store + width-128 FWHT (16-lane DPP r4d_fwht_part<8,16>)
 * + per-group int8 quantisation (8B q store when aligned) for 8 columns/lane. Bit-identical to
 * arwi_emit_port. */
template <int SUB, bool RAW_G>
__device__ __forceinline__ void arwi_emit_port8(
    int p, long row, uint32_t lw, const r4d_u32x4& hx,
    const float* g_pre, const r4d_u32x4* g_raw, float rs, uint32_t lane) {
    const uint32_t c_base = lw * 256u;
    const uint32_t l8 = lane * 8u;
    float v[8];
    {
        const ArwiKarg K = arwi_karg();
        float gw[8];
        if constexpr (RAW_G) {
            const float wadd = K->A.wadd;
            if (K->A.wf32) {
                gw[0] = __uint_as_float(g_raw[0][0]) + wadd;
                gw[1] = __uint_as_float(g_raw[0][1]) + wadd;
                gw[2] = __uint_as_float(g_raw[0][2]) + wadd;
                gw[3] = __uint_as_float(g_raw[0][3]) + wadd;
                gw[4] = __uint_as_float(g_raw[1][0]) + wadd;
                gw[5] = __uint_as_float(g_raw[1][1]) + wadd;
                gw[6] = __uint_as_float(g_raw[1][2]) + wadd;
                gw[7] = __uint_as_float(g_raw[1][3]) + wadd;
            } else {
                gw[0] = bf16w_lo(g_raw[0][0]) + wadd;
                gw[1] = bf16w_hi(g_raw[0][0]) + wadd;
                gw[2] = bf16w_lo(g_raw[0][1]) + wadd;
                gw[3] = bf16w_hi(g_raw[0][1]) + wadd;
                gw[4] = bf16w_lo(g_raw[0][2]) + wadd;
                gw[5] = bf16w_hi(g_raw[0][2]) + wadd;
                gw[6] = bf16w_lo(g_raw[0][3]) + wadd;
                gw[7] = bf16w_hi(g_raw[0][3]) + wadd;
            }
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) gw[j] = g_pre[j];
        }
        const float xh[8] = {
            bf16w_lo(hx[0]), bf16w_hi(hx[0]),
            bf16w_lo(hx[1]), bf16w_hi(hx[1]),
            bf16w_lo(hx[2]), bf16w_hi(hx[2]),
            bf16w_lo(hx[3]), bf16w_hi(hx[3])
        };
        uint32_t ho[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t hi = bf16_hi_rne_nan(xh[j] * rs * gw[j]);
            ho[j] = hi;
            v[j] = __uint_as_float(hi & 0xFFFF0000u);
        }
        if (uint16_t* const yp = K->A.y[p]) {
            uint16_t* const yr_base = yp + row * K->A.yld[p] + c_base;
            if ((((uintptr_t)yr_base) & 15u) == 0u) {
                *reinterpret_cast<r4d_u32x4*>(yr_base + l8) = r4d_u32x4{
                    bf16_pack_hi(ho[0], ho[1]), bf16_pack_hi(ho[2], ho[3]),
                    bf16_pack_hi(ho[4], ho[5]), bf16_pack_hi(ho[6], ho[7])
                };
            } else if (K->A.yvec[p]) {
                uint16_t* const yr = yr_base + l8;
                *reinterpret_cast<uint2*>(yr) =
                    make_uint2(bf16_pack_hi(ho[0], ho[1]), bf16_pack_hi(ho[2], ho[3]));
                *reinterpret_cast<uint2*>(yr + 4u) =
                    make_uint2(bf16_pack_hi(ho[4], ho[5]), bf16_pack_hi(ho[6], ho[7]));
            } else {
                uint16_t* const yr = yr_base + l8;
#pragma unroll
                for (int j = 0; j < 8; ++j) yr[j] = (uint16_t)(ho[j] >> 16);
            }
        }
    }

    r4d_fwht_part<8, 16>(v, (int)lane);

    const float m0 = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    const float m1 = fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7])));
    float m = fmaxf(m0, m1);
    if constexpr (SUB == 1) m = r4d_xor_max<16>(m);
    else                    m = r4d_wave_max(m);
    const float sc = m > 0.0f ? m * (1.0f / 127.0f) : 1.0f;
    const ArwiKarg Kq = arwi_karg();
    if constexpr (SUB == 1) {
        if ((lane & 15u) == 0u) {
            const long kb = (long)(lw * 2u + (lane >> 4));
            Kq->A.sc[p][row * Kq->A.scld[p] + kb] = sc;
        }
    } else {
        if (lane == 0u) Kq->A.sc[p][row * Kq->A.scld[p] + (long)lw] = sc;
    }
    const float isc = 1.0f / sc;
    const uint32_t q0 = q8_pack4<true>(v[0], v[1], v[2], v[3], isc);
    const uint32_t q1 = q8_pack4<true>(v[4], v[5], v[6], v[7], isc);
    uint8_t* const q_row = Kq->A.q[p] + row * Kq->A.qld[p] + c_base;
    if ((((uintptr_t)q_row) & 7u) == 0u) {
        *reinterpret_cast<uint2*>(q_row + l8) = make_uint2(q0, q1);
    } else {
        *reinterpret_cast<uint32_t*>(q_row + l8)      = q0;
        *reinterpret_cast<uint32_t*>(q_row + l8 + 4u) = q1;
    }
}

/* =================================================== 4-column-per-lane LDS-staged fallback helpers */

template <int PORTS, int SUB>
__device__ __forceinline__ void arwi_preload_gains(
    ArwiKarg K, uint32_t wave, uint32_t lane, float g_pre[PORTS][SUB][4]) {
    if ((long)wave >= (long)K->A.nkb) return;
    typedef float f4a4 __attribute__((ext_vector_type(4), aligned(4)));
    typedef uint32_t u2a2 __attribute__((ext_vector_type(2), aligned(2)));
    const float wadd = K->A.wadd;
    const int wf32 = K->A.wf32;
    const uint32_t l4 = lane * 4u;
#pragma unroll
    for (int p = 0; p < PORTS; ++p) {
        const void* __restrict__ wp = K->A.w[p];
#pragma unroll
        for (int sb = 0; sb < SUB; ++sb) {
            const uint32_t c_base = (wave * (uint32_t)SUB + (uint32_t)sb) * 128u;
            if (wf32) {
                const f4a4 gv = *reinterpret_cast<const f4a4*>(((const float*)wp + c_base) + l4);
                g_pre[p][sb][0] = gv[0] + wadd; g_pre[p][sb][1] = gv[1] + wadd;
                g_pre[p][sb][2] = gv[2] + wadd; g_pre[p][sb][3] = gv[3] + wadd;
            } else {
                const u2a2 gv = *reinterpret_cast<const u2a2*>(((const uint16_t*)wp + c_base) + l4);
                g_pre[p][sb][0] = bf16w_lo(gv[0]) + wadd; g_pre[p][sb][1] = bf16w_hi(gv[0]) + wadd;
                g_pre[p][sb][2] = bf16w_lo(gv[1]) + wadd; g_pre[p][sb][3] = bf16w_hi(gv[1]) + wadd;
            }
        }
    }
}

template <int PORTS, int SUB>
__device__ __forceinline__ void arwi_preload_gains_raw(
    ArwiKarg K, uint32_t lw, uint32_t lane, uint4 g_raw[PORTS][SUB]) {
    if ((long)lw >= (long)K->A.nkb) return;
    typedef uint32_t u4a4 __attribute__((ext_vector_type(4), aligned(4)));
    typedef uint32_t u2a2 __attribute__((ext_vector_type(2), aligned(2)));
    const int wf32 = K->A.wf32;
    const uint32_t l4 = lane * 4u;
#pragma unroll
    for (int p = 0; p < PORTS; ++p) {
        const void* __restrict__ wp = K->A.w[p];
#pragma unroll
        for (int sb = 0; sb < SUB; ++sb) {
            const uint32_t c_base = (lw * (uint32_t)SUB + (uint32_t)sb) * 128u;
            if (wf32) {
                const u4a4 gv = *reinterpret_cast<const u4a4*>(((const float*)wp + c_base) + l4);
                g_raw[p][sb] = make_uint4(gv[0], gv[1], gv[2], gv[3]);
            } else {
                const u2a2 gv = *reinterpret_cast<const u2a2*>(((const uint16_t*)wp + c_base) + l4);
                g_raw[p][sb] = make_uint4(gv[0], gv[1], 0u, 0u);
            }
        }
    }
}

template <int PORTS, bool PRELOAD_S>
__device__ __forceinline__ void arwi_update_collapse4(
    ArwiKarg K, const float s_cf[4][R4D_ARWRES_MAX],
    const uint16_t* s_u_row, long row, uint32_t c_base, uint32_t l4,
    const uint2* s_pre_blk, uint2& out_h0, uint2& out_h1) {
    const uint2 uv2 = *reinterpret_cast<const uint2*>((s_u_row + c_base) + l4);
    const float uv[4] = { bf16w_lo(uv2.x), bf16w_hi(uv2.x),
                          bf16w_lo(uv2.y), bf16w_hi(uv2.y) };

    float a0[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float a1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    uint16_t* const srow_base = K->A.s_buf + row * K->A.sld + c_base;
    const long stride_n = (long)K->A.n;
    const int ns = K->A.ns;

    auto step_stream = [&](int k, uint2 sv2, uint2* sk) {
        const float sb[4] = { bf16w_lo(sv2.x), bf16w_hi(sv2.x),
                              bf16w_lo(sv2.y), bf16w_hi(sv2.y) };
        const float g = s_cf[1][k], b = s_cf[0][k];
        const float f0 = s_cf[2][k];
        const float f1 = (PORTS == 2) ? s_cf[3][k] : 0.0f;
        uint32_t nhi[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float kept = __uint_as_float(bf16_hi_rne_nan(sb[j] * g) & 0xFFFF0000u);
            const float add = uv[j] * b;
            const uint32_t hi = bf16_hi_rne_nan(kept + add);
            nhi[j] = hi;
            const float sv = __uint_as_float(hi & 0xFFFF0000u);
            a0[j] = a0[j] + f0 * sv;
            if constexpr (PORTS == 2) a1[j] = a1[j] + f1 * sv;
        }
        *sk = make_uint2(bf16_pack_hi(nhi[0], nhi[1]), bf16_pack_hi(nhi[2], nhi[3]));
    };

    if constexpr (PRELOAD_S) {
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            if (k >= ns) break;
            uint2* const sk = reinterpret_cast<uint2*>((srow_base + (long)k * stride_n) + l4);
            step_stream(k, s_pre_blk[k], sk);
        }
    } else if (ns <= 4) {
        uint2 sv[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (k < ns) sv[k] = *reinterpret_cast<const uint2*>((srow_base + (long)k * stride_n) + l4);
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (k < ns) {
                uint2* const sk = reinterpret_cast<uint2*>((srow_base + (long)k * stride_n) + l4);
                step_stream(k, sv[k], sk);
            }
        }
    } else {
        for (int k = 0; k < ns; ++k) {
            uint2* const sk = reinterpret_cast<uint2*>((srow_base + (long)k * stride_n) + l4);
            step_stream(k, *sk, sk);
        }
    }

    out_h0 = make_uint2(bf16x2_rne_nan(a0[0], a0[1]), bf16x2_rne_nan(a0[2], a0[3]));
    if constexpr (PORTS == 2)
        out_h1 = make_uint2(bf16x2_rne_nan(a1[0], a1[1]), bf16x2_rne_nan(a1[2], a1[3]));
}

template <int PORTS, int SUB>
__device__ __forceinline__ void arwi_read_collapse4(
    const float s_cf[4][R4D_ARWRES_MAX], long row, long kb, uint32_t l4,
    uint2 out_h0[SUB], uint2 out_h1[SUB]) {
    const ArwiKarg K = arwi_karg();
    const long stride_n = (long)K->A.n;
    const int ns = K->A.ns;
    const uint16_t* const srow_kb = K->A.s_buf + row * K->A.sld + (size_t)kb * (size_t)SUB * 128u;
#pragma unroll
    for (int sb = 0; sb < SUB; ++sb) {
        float a0[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        float a1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        const uint16_t* const srow_base = srow_kb + (size_t)sb * 128u;
        for (int k = 0; k < ns; ++k) {
            const uint2 sv2 = *reinterpret_cast<const uint2*>((srow_base + (long)k * stride_n) + l4);
            const float sv[4] = { bf16w_lo(sv2.x), bf16w_hi(sv2.x),
                                  bf16w_lo(sv2.y), bf16w_hi(sv2.y) };
            const float f0 = s_cf[2][k];
            const float f1 = (PORTS == 2) ? s_cf[3][k] : 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                a0[j] = a0[j] + f0 * sv[j];
                if constexpr (PORTS == 2) a1[j] = a1[j] + f1 * sv[j];
            }
        }
        out_h0[sb] = make_uint2(bf16x2_rne_nan(a0[0], a0[1]), bf16x2_rne_nan(a0[2], a0[3]));
        if constexpr (PORTS == 2)
            out_h1[sb] = make_uint2(bf16x2_rne_nan(a1[0], a1[1]), bf16x2_rne_nan(a1[2], a1[3]));
    }
}

__device__ __forceinline__ float arwi_sumsq4(uint2 h) {
    const float x0 = bf16w_lo(h.x), x1 = bf16w_hi(h.x);
    const float x2 = bf16w_lo(h.y), x3 = bf16w_hi(h.y);
    float ss = 0.0f;
    ss += x0 * x0;
    ss += x1 * x1;
    ss += x2 * x2;
    ss += x3 * x3;
    return ss;
}

template <int SUB, bool USE_PRE_G, bool RAW_G = false>
__device__ __forceinline__ void arwi_emit_port(
    int p, long row, long kb, const uint2 hx[SUB], const float (*g_pre)[4],
    const uint4* g_raw, float rs, uint32_t lane) {
    typedef float f4a4 __attribute__((ext_vector_type(4), aligned(4)));
    typedef uint32_t u2a2 __attribute__((ext_vector_type(2), aligned(2)));
    const uint32_t l4 = lane * 4u;

    float v[SUB][4];
    {
        const ArwiKarg K = arwi_karg();
#pragma unroll
        for (int sb = 0; sb < SUB; ++sb) {
            const uint32_t c_base = ((uint32_t)kb * (uint32_t)SUB + (uint32_t)sb) * 128u;
            float gw[4];
            if constexpr (RAW_G) {
                const float wadd = K->A.wadd;
                if (K->A.wf32) {
                    gw[0] = __uint_as_float(g_raw[sb].x) + wadd;
                    gw[1] = __uint_as_float(g_raw[sb].y) + wadd;
                    gw[2] = __uint_as_float(g_raw[sb].z) + wadd;
                    gw[3] = __uint_as_float(g_raw[sb].w) + wadd;
                } else {
                    gw[0] = bf16w_lo(g_raw[sb].x) + wadd;
                    gw[1] = bf16w_hi(g_raw[sb].x) + wadd;
                    gw[2] = bf16w_lo(g_raw[sb].y) + wadd;
                    gw[3] = bf16w_hi(g_raw[sb].y) + wadd;
                }
            } else if constexpr (USE_PRE_G) {
#pragma unroll
                for (int j = 0; j < 4; ++j) gw[j] = g_pre[sb][j];
            } else {
                const void* __restrict__ wp = K->A.w[p];
                const float wadd = K->A.wadd;
                if (K->A.wf32) {
                    const f4a4 gv = *reinterpret_cast<const f4a4*>(((const float*)wp + c_base) + l4);
                    gw[0] = gv[0] + wadd; gw[1] = gv[1] + wadd;
                    gw[2] = gv[2] + wadd; gw[3] = gv[3] + wadd;
                } else {
                    const u2a2 gv = *reinterpret_cast<const u2a2*>(((const uint16_t*)wp + c_base) + l4);
                    gw[0] = bf16w_lo(gv[0]) + wadd; gw[1] = bf16w_hi(gv[0]) + wadd;
                    gw[2] = bf16w_lo(gv[1]) + wadd; gw[3] = bf16w_hi(gv[1]) + wadd;
                }
            }
            const float xh[4] = { bf16w_lo(hx[sb].x), bf16w_hi(hx[sb].x),
                                  bf16w_lo(hx[sb].y), bf16w_hi(hx[sb].y) };
            uint32_t ho[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t hi = bf16_hi_rne_nan(xh[j] * rs * gw[j]);
                ho[j] = hi;
                v[sb][j] = __uint_as_float(hi & 0xFFFF0000u);
            }
            if (uint16_t* const yp = K->A.y[p]) {
                uint16_t* const yr = yp + row * K->A.yld[p] + c_base;
                if (K->A.yvec[p]) {
                    *reinterpret_cast<uint2*>(yr + l4) =
                        make_uint2(bf16_pack_hi(ho[0], ho[1]), bf16_pack_hi(ho[2], ho[3]));
                } else {
                    uint16_t* const yrl = yr + l4;
#pragma unroll
                    for (int j = 0; j < 4; ++j) yrl[j] = (uint16_t)(ho[j] >> 16);
                }
            }
            r4d_fwht_wave<128>(v[sb], (int)lane);
        }
    }

    float m = 0.0f;
#pragma unroll
    for (int sb = 0; sb < SUB; ++sb)
        m = fmaxf(m, fmaxf(fmaxf(fabsf(v[sb][0]), fabsf(v[sb][1])),
                           fmaxf(fabsf(v[sb][2]), fabsf(v[sb][3]))));
    m = r4d_wave_max(m);
    const float sc = m > 0.0f ? m * (1.0f / 127.0f) : 1.0f;
    const ArwiKarg Kq = arwi_karg();
    if (lane == 0u) Kq->A.sc[p][row * Kq->A.scld[p] + kb] = sc;
    const float isc = 1.0f / sc;
    uint8_t* const q_row = Kq->A.q[p] + row * Kq->A.qld[p] + (size_t)kb * (size_t)SUB * 128u;
#pragma unroll
    for (int sb = 0; sb < SUB; ++sb) {
        *reinterpret_cast<uint32_t*>(q_row + (size_t)sb * 128u + l4) =
            q8_pack4<true>(v[sb][0], v[sb][1], v[sb][2], v[sb][3], isc);
    }
}

template <int PORTS, int SUB, uint32_t THR, bool REG_CACHE, bool PRELOAD_S>
__device__ __forceinline__ void arwi_row(
    const float s_cf[4][R4D_ARWRES_MAX], float s_red[2][THR / kWave],
    const uint16_t* s_u_base, int ro, long row, uint32_t wave, uint32_t lane,
    const uint2 (*s_pre)[3], const float (*g_pre)[SUB][4]) {
    constexpr uint32_t kNW = THR / kWave;
    const uint32_t l4 = lane * 4u;

    float ss0 = 0.0f, ss1 = 0.0f;
    uint2 hx0[SUB];
    uint2 hx1[SUB];
    {
        const ArwiKarg K1 = arwi_karg();
        const long nkb = (long)K1->A.nkb;
        const uint16_t* const s_u_row = s_u_base + (size_t)ro * (size_t)K1->A.n;
        if constexpr (REG_CACHE) {
            if ((long)wave < nkb) {
#pragma unroll
                for (int sb = 0; sb < SUB; ++sb) {
                    const uint32_t c_base = (wave * (uint32_t)SUB + (uint32_t)sb) * 128u;
                    uint2 h0 = { 0u, 0u }, h1 = { 0u, 0u };
                    const uint2* pre_ptr = PRELOAD_S ? s_pre[sb] : nullptr;
                    arwi_update_collapse4<PORTS, PRELOAD_S>(K1, s_cf, s_u_row, row, c_base, l4,
                                                            pre_ptr, h0, h1);
                    hx0[sb] = h0;
                    ss0 += arwi_sumsq4(h0);
                    if constexpr (PORTS == 2) {
                        hx1[sb] = h1;
                        ss1 += arwi_sumsq4(h1);
                    }
                }
            }
        } else {
            for (long kb = (long)wave; kb < nkb; kb += (long)kNW) {
#pragma unroll
                for (int sb = 0; sb < SUB; ++sb) {
                    const uint32_t c_base = ((uint32_t)kb * (uint32_t)SUB + (uint32_t)sb) * 128u;
                    uint2 h0 = { 0u, 0u }, h1 = { 0u, 0u };
                    arwi_update_collapse4<PORTS, false>(K1, s_cf, s_u_row, row, c_base, l4,
                                                        nullptr, h0, h1);
                    ss0 += arwi_sumsq4(h0);
                    if constexpr (PORTS == 2) ss1 += arwi_sumsq4(h1);
                }
            }
        }
    }

    ss0 = r4d_wave_sum(ss0);
    if constexpr (PORTS == 2) ss1 = r4d_wave_sum(ss1);
    if (lane == 0u) {
        s_red[0][wave] = ss0;
        if constexpr (PORTS == 2) s_red[1][wave] = ss1;
    }
    r4d_lds_barrier();

    float rs0 = 0.0f, rs1 = 0.0f;
    long nkb = 0;
    {
        const ArwiKarg Kr = arwi_karg();
        nkb = (long)Kr->A.nkb;
        if constexpr (REG_CACHE) {
            if ((long)wave >= nkb) return;
        }
        float b0 = 0.0f, b1 = 0.0f;
#pragma unroll
        for (uint32_t ww = 0; ww < kNW; ww += 4u) {
            const float4 v0 = *reinterpret_cast<const float4*>(&s_red[0][ww]);
            b0 += v0.x; b0 += v0.y; b0 += v0.z; b0 += v0.w;
            if constexpr (PORTS == 2) {
                const float4 v1 = *reinterpret_cast<const float4*>(&s_red[1][ww]);
                b1 += v1.x; b1 += v1.y; b1 += v1.z; b1 += v1.w;
            }
        }
        const float nf = (float)Kr->A.n;
        const float eps = Kr->A.eps;
        rs0 = rsqrtf(b0 / nf + eps);
        rs1 = (PORTS == 2) ? rsqrtf(b1 / nf + eps) : 0.0f;
    }

    if constexpr (REG_CACHE) {
        arwi_emit_port<SUB, true, false>(0, row, (long)wave, hx0, g_pre[0], nullptr, rs0, lane);
        if constexpr (PORTS == 2)
            arwi_emit_port<SUB, true, false>(1, row, (long)wave, hx1, g_pre[1], nullptr, rs1, lane);
    } else {
        for (long kb = (long)wave; kb < nkb; kb += (long)kNW) {
            uint2 t0[SUB], t1[SUB];
            arwi_read_collapse4<PORTS, SUB>(s_cf, row, kb, l4, t0, t1);
            arwi_emit_port<SUB, false, false>(0, row, kb, t0, nullptr, nullptr, rs0, lane);
            if constexpr (PORTS == 2)
                arwi_emit_port<SUB, false, false>(1, row, kb, t1, nullptr, nullptr, rs1, lane);
        }
    }
}

template <int PORTS, int SUB, uint32_t THR, bool PRELOAD_S, bool RAW_G>
__device__ __forceinline__ void arwi_rows_par(
    const float s_cf[4][R4D_ARWRES_MAX], float s_red[2][2][THR / kWave],
    const uint16_t* s_u_base, int row0, int b_rows,
    uint32_t wpr_row, uint32_t rpar, uint32_t rb_id, uint32_t lw,
    uint32_t wave, uint32_t lane,
    const uint2 (*s_pre)[3], const float (*g_pre)[SUB][4], const uint4 (*g_raw)[SUB]) {
    const uint32_t l4 = lane * 4u;
    const uint32_t base_w = rb_id * wpr_row;

    for (int ro0 = 0, bi = 0; ro0 < b_rows; ro0 += (int)rpar, ++bi) {
        const int ro = ro0 + (int)rb_id;
        const bool live_row = (ro < b_rows);
        const long row = (long)(row0 + ro);
        float ss0 = 0.0f, ss1 = 0.0f;
        uint2 hx0[SUB];
        uint2 hx1[SUB];
        bool active = false;
        {
            const ArwiKarg K1 = arwi_karg();
            active = live_row && ((long)lw < (long)K1->A.nkb);
            if (active) {
                const uint16_t* const s_u_row = s_u_base + (size_t)ro * (size_t)K1->A.n;
#pragma unroll
                for (int sb = 0; sb < SUB; ++sb) {
                    const uint32_t c_base = (lw * (uint32_t)SUB + (uint32_t)sb) * 128u;
                    uint2 h0 = { 0u, 0u }, h1 = { 0u, 0u };
                    const uint2* pre_ptr = PRELOAD_S ? s_pre[sb] : nullptr;
                    arwi_update_collapse4<PORTS, PRELOAD_S>(K1, s_cf, s_u_row, row, c_base, l4,
                                                            pre_ptr, h0, h1);
                    hx0[sb] = h0;
                    ss0 += arwi_sumsq4(h0);
                    if constexpr (PORTS == 2) {
                        hx1[sb] = h1;
                        ss1 += arwi_sumsq4(h1);
                    }
                }
            }
        }
        ss0 = r4d_wave_sum(ss0);
        if constexpr (PORTS == 2) ss1 = r4d_wave_sum(ss1);
        if (lane == 0u) {
            s_red[bi & 1][0][wave] = ss0;
            if constexpr (PORTS == 2) s_red[bi & 1][1][wave] = ss1;
        }
        r4d_lds_barrier();
        if (active) {
            float b0 = 0.0f, b1 = 0.0f;
            for (uint32_t ww = 0; ww < wpr_row; ww += 4u) {
                const float4 v0 = *reinterpret_cast<const float4*>(&s_red[bi & 1][0][base_w + ww]);
                b0 += v0.x; b0 += v0.y; b0 += v0.z; b0 += v0.w;
                if constexpr (PORTS == 2) {
                    const float4 v1 = *reinterpret_cast<const float4*>(&s_red[bi & 1][1][base_w + ww]);
                    b1 += v1.x; b1 += v1.y; b1 += v1.z; b1 += v1.w;
                }
            }
            const ArwiKarg Kr = arwi_karg();
            const float nf = (float)Kr->A.n;
            const float eps = Kr->A.eps;
            const float rs0 = rsqrtf(b0 / nf + eps);
            const float rs1 = (PORTS == 2) ? rsqrtf(b1 / nf + eps) : 0.0f;
            arwi_emit_port<SUB, !RAW_G, RAW_G>(
                0, row, (long)lw, hx0, RAW_G ? nullptr : g_pre[0],
                RAW_G ? g_raw[0] : nullptr, rs0, lane);
            if constexpr (PORTS == 2) {
                arwi_emit_port<SUB, !RAW_G, RAW_G>(
                    1, row, (long)lw, hx1, RAW_G ? nullptr : g_pre[1],
                    RAW_G ? g_raw[1] : nullptr, rs1, lane);
            }
        }
        if constexpr (PRELOAD_S) break;
    }
}

/* =================================================== Path 1A: Direct-in-Register Decode P2P */
/* Zero-dynamic-LDS decode/verify kernel (P2P, 512 <= n <= 4096, n % 256 == 0, <= 4 passes/wave).
 * Launches exactly rpar * (n / 256) waves (<= 768 threads, 0% idle waves on all phases), overlaps
 * seq/parity atomics with u loads, defers link-gate, parity tail updates, logits, gains, and 16B
 * S loads into the PCIe RTT, and performs S update + collapse + bit-exact RMSNorm + 16-lane DPP
 * FWHT + int8 quantisation directly from registers without staging U in LDS. */
template <int PORTS, int SUB, int WPT, bool PRELOAD_S, class CH>
__global__ __launch_bounds__(768) void ar_wres_i8g_reg_direct_kernel(ArwiKargs K_arg) {
    (void)K_arg;
    {
        const ArwiKarg Kw = arwi_karg();
        r4d_ar_link_wake(Kw->peer_flags, Kw->nbw);
    }
    if (CH::on) r4d_chain_wait();

    __shared__ float s_cf[4][R4D_ARWRES_MAX];
    __shared__ alignas(16) float s_red[2][PORTS][4][32];
    __shared__ unsigned int s_seq, s_slot;
    __shared__ long long s_gate_word;

    const int b = (int)blockIdx.x, nb = (int)gridDim.x;
    const uint32_t tid = threadIdx.x, nt = blockDim.x;
    const uint32_t lane = tid & (kWave - 1u);
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(tid >> 5));
    const uint32_t nw_blk = nt >> 5;

    int r0, r1, nrow, wpr;
    uint32_t nw_row, rpar, rb_id, lw;
    r4d_u32x4 v[WPT];
    {
        const ArwiKarg K0 = arwi_karg();
        unsigned int seq_old = 0u, slot_old = 0u;
        if (tid == 0u) seq_old = atomicAdd(&K0->seq_ctrs[b], 1u);
        if (tid == kWave) slot_old = atomicAdd(&K0->seq_ctrs[K0->nbw + (unsigned)b], 1u);

        r0 = (int)(((long)b * K0->A.M) / nb);
        r1 = (int)(((long)(b + 1) * K0->A.M) / nb);
        nrow = r1 - r0;
        wpr = K0->A.n >> 3;
        nw_row = (uint32_t)(K0->A.n >> 8);
        rpar = nw_blk / nw_row;
        rb_id = wave / nw_row;
        lw = wave - rb_id * nw_row;

        const r4d_u32x4* const u4 = reinterpret_cast<const r4d_u32x4*>(K0->A.u);
        const r4d_u32x4* const u2_4 = reinterpret_cast<const r4d_u32x4*>(K0->A.u2);
#pragma unroll
        for (int p = 0; p < WPT; ++p) {
            const int row_p = r0 + p * (int)rpar + (int)rb_id;
            if (row_p < r1) {
                const int k_p = row_p * wpr + (int)(lw * 32u) + (int)lane;
                v[p] = arwi_u_word_u4(u4, u2_4, k_p);
            } else {
                v[p] = r4d_u32x4{ 0u, 0u, 0u, 0u };
            }
        }
        if (tid == 0u) s_seq = seq_old + 1u;
        if (tid == kWave) s_slot = (slot_old + 1u) & 1u;
        r4d_lds_barrier();
    }

    r4d_u32x4 g_raw[PORTS][2];
    r4d_u32x4 sp0 = {}, sp1 = {}, sp2 = {};
    r4d_u32x4 m[WPT];
#pragma unroll
    for (int p = 0; p < WPT; ++p) m[p] = r4d_u32x4{ 0u, 0u, 0u, 0u };

    {
        const ArwiKarg Kh = arwi_karg();
        const unsigned int sq = s_seq;
        const unsigned int slot = s_slot;
        r4d_u32x4* const ps =
            reinterpret_cast<r4d_u32x4*>(Kh->peer_base + (size_t)slot * Kh->slot_stride16);
        const r4d_u32x4* const ms =
            reinterpret_cast<const r4d_u32x4*>(Kh->my_base + (size_t)slot * Kh->slot_stride16);

        arwi_word_handshake_prefetch<24u>(
            Kh->peer_flags, Kh->my_flags, Kh->nbw, slot, (unsigned)b, sq, Kh->drain, nw_blk,
            [&](unsigned int& hh) {
#pragma unroll
                for (int p = 0; p < WPT; ++p) {
                    const int row_p = r0 + p * (int)rpar + (int)rb_id;
                    if (row_p < r1) {
                        const int k_p = row_p * wpr + (int)(lw * 32u) + (int)lane;
                        ps[k_p] = v[p];
                        hh += arwi_archk_u4v(v[p], 4u * (unsigned)k_p);
                    }
                }
            },
            [&]() {
                const ArwiKarg Kp = arwi_karg();
                arwi_load_cf_w1<PORTS>(Kp, s_cf);
                if (tid == kWave) {
                    s_gate_word = Kp->gate
                        ? __hip_atomic_load(Kp->gate, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)
                        : 0LL;
                }
                if (tid >= kWave) {
                    unsigned int* const par = Kp->seq_ctrs + Kp->nbw;
                    const uint32_t ctid = tid - kWave;
                    const uint32_t nt_tail = nt - kWave;
                    for (unsigned int j = (unsigned)b + (ctid + 1u) * (unsigned)nb; j < Kp->nbw;
                         j += nt_tail * (unsigned)nb)
                        atomicAdd(&par[j], 1u);
                }
                arwi_preload_gains8_raw<PORTS>(Kp, lw, lane, g_raw);
                if constexpr (PRELOAD_S) {
                    const int row_pre = r0 + (int)rb_id;
                    if (row_pre < r1) {
                        const uint16_t* const srow_p =
                            Kp->A.s_buf + (long)row_pre * Kp->A.sld + (size_t)lw * 256u;
                        const long stride_n = (long)Kp->A.n;
                        const int ns = Kp->A.ns;
                        const uint32_t l8 = lane * 8u;
                        if (ns > 0) sp0 = *reinterpret_cast<const r4d_u32x4*>(srow_p + l8);
                        if (ns > 1) sp1 = *reinterpret_cast<const r4d_u32x4*>((srow_p + stride_n) + l8);
                        if (ns > 2) sp2 = *reinterpret_cast<const r4d_u32x4*>((srow_p + 2L * stride_n) + l8);
                    }
                }
            },
            [&](unsigned int& hh) {
#pragma unroll
                for (int p = 0; p < WPT; ++p) {
                    const int row_p = r0 + p * (int)rpar + (int)rb_id;
                    if (row_p < r1) {
                        const int k_p = row_p * wpr + (int)(lw * 32u) + (int)lane;
                        m[p] = ms[k_p];
                        hh += arwi_archk_u4v(m[p], 4u * (unsigned)k_p);
                    }
                }
            });
    }
    {
        const ArwiKarg Kl = arwi_karg();
        r4d_ar_link_landed(Kl->gate, (tid == 0u) ? s_gate_word : 0LL, Kl->gate_ctr,
                           (unsigned int)nb, tid);
    }

    const uint32_t c_base = lw * 256u;
    const uint32_t l8 = lane * 8u;
#pragma nounroll
    for (int p = 0; p < WPT; ++p) {
        const int ro0 = p * (int)rpar;
        if (ro0 >= nrow) break;
        const int row = r0 + ro0 + (int)rb_id;
        const bool live = (row < r1);
        r4d_u32x4 h0 = {}, h1 = {};
        if (live) {
            r4d_u32x4 vp, mp;
            if constexpr (WPT == 1) {
                vp = v[0]; mp = m[0];
            } else if constexpr (WPT == 2) {
                if (p == 0) { vp = v[0]; mp = m[0]; }
                else        { vp = v[1]; mp = m[1]; }
            } else {
                if (p == 0)      { vp = v[0]; mp = m[0]; }
                else if (p == 1) { vp = v[1]; mp = m[1]; }
                else if (p == 2) { vp = v[2]; mp = m[2]; }
                else             { vp = v[3]; mp = m[3]; }
            }
            const r4d_u32x4 u_red = arwi_add_bf16x8_u4(vp, mp);
            const ArwiKarg K1 = arwi_karg();
            if constexpr (PRELOAD_S) {
                if (p == 0) {
                    arwi_update_collapse8<PORTS, true>(
                        K1, s_cf, u_red, (long)row, c_base, l8, sp0, sp1, sp2, false, h0, h1);
                } else {
                    arwi_update_collapse8<PORTS, false>(
                        K1, s_cf, u_red, (long)row, c_base, l8, sp0, sp1, sp2, false, h0, h1);
                }
            } else {
                arwi_update_collapse8<PORTS, false>(
                    K1, s_cf, u_red, (long)row, c_base, l8, sp0, sp1, sp2, false, h0, h1);
            }
            const float ss0 = arwi_sumsq8_group<SUB>(h0);
            const float ss1 = (PORTS == 2) ? arwi_sumsq8_group<SUB>(h1) : 0.0f;
            if constexpr (SUB == 1) {
                if ((lane & 15u) == 0u) {
                    const uint32_t gidx = lw * 2u + (lane >> 4);
                    s_red[p & 1][0][rb_id][gidx] = ss0;
                    if constexpr (PORTS == 2) s_red[p & 1][1][rb_id][gidx] = ss1;
                }
            } else {
                if (lane == 0u) {
                    s_red[p & 1][0][rb_id][lw] = ss0;
                    if constexpr (PORTS == 2) s_red[p & 1][1][rb_id][lw] = ss1;
                }
            }
        }
        r4d_lds_barrier();
        if (live) {
            const ArwiKarg Kr = arwi_karg();
            const uint32_t nkb = (uint32_t)Kr->A.nkb;
            float b0 = 0.0f, b1 = 0.0f;
            if ((nkb & 3u) == 0u) {
                for (uint32_t ww = 0u; ww < nkb; ww += 4u) {
                    const float4 v0 = *reinterpret_cast<const float4*>(&s_red[p & 1][0][rb_id][ww]);
                    b0 += v0.x; b0 += v0.y; b0 += v0.z; b0 += v0.w;
                    if constexpr (PORTS == 2) {
                        const float4 v1 = *reinterpret_cast<const float4*>(&s_red[p & 1][1][rb_id][ww]);
                        b1 += v1.x; b1 += v1.y; b1 += v1.z; b1 += v1.w;
                    }
                }
            } else {
                for (uint32_t ww = 0u; ww < nkb; ++ww) {
                    b0 += s_red[p & 1][0][rb_id][ww];
                    if constexpr (PORTS == 2) b1 += s_red[p & 1][1][rb_id][ww];
                }
            }
            const float nf = (float)Kr->A.n;
            const float eps = Kr->A.eps;
            const float rs0 = rsqrtf(b0 / nf + eps);
            const float rs1 = (PORTS == 2) ? rsqrtf(b1 / nf + eps) : 0.0f;
            arwi_emit_port8<SUB, true>(0, (long)row, lw, h0, nullptr, g_raw[0], rs0, lane);
            if constexpr (PORTS == 2)
                arwi_emit_port8<SUB, true>(1, (long)row, lw, h1, nullptr, g_raw[1], rs1, lane);
        }
    }
    if (CH::on) r4d_chain_done();
}

/* =================================================== Path 1B: LDS-Staged Register Decode P2P */
/* Fallback decode/verify register kernel for non-256-aligned widths or n == 256. */
template <int PORTS, int SUB, uint32_t THR, int WPT, bool PRELOAD_S, class CH>
__global__ __launch_bounds__(THR) void ar_wres_i8g_reg_kernel(ArwiKargs K_arg) {
    (void)K_arg;
    {
        const ArwiKarg Kw = arwi_karg();
        r4d_ar_link_wake(Kw->peer_flags, Kw->nbw);
    }
    if (CH::on) r4d_chain_wait();
    constexpr uint32_t kNW = THR / kWave;
    extern __shared__ uint16_t s_u[];
    __shared__ float s_cf[4][R4D_ARWRES_MAX];
    __shared__ alignas(16) float s_red[2][2][kNW];
    __shared__ unsigned int s_seq, s_slot;
    __shared__ long long s_gate_word;

    const int b = (int)blockIdx.x, nb = (int)gridDim.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & (kWave - 1u);
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(tid >> 5));

    int r0, nrow, k0, k1;
    uint32_t wpr_row, rpar, rb_id, lw;
    r4d_u32x4 v[WPT];
    {
        const ArwiKarg K0 = arwi_karg();
        unsigned int seq_old = 0u, slot_old = 0u;
        if (tid == 0u) seq_old = atomicAdd(&K0->seq_ctrs[b], 1u);
        if (tid == kWave) slot_old = atomicAdd(&K0->seq_ctrs[K0->nbw + (unsigned)b], 1u);

        r0 = (int)(((long)b * K0->A.M) / nb);
        const int r1 = (int)(((long)(b + 1) * K0->A.M) / nb);
        nrow = r1 - r0;
        const int wpr = K0->A.n >> 3;
        k0 = r0 * wpr;
        k1 = r1 * wpr;

        const int nkb = K0->A.nkb;
        const uint32_t wpr_shift = (nkb > 16) ? 5u
                                 : (nkb > 8)  ? 4u
                                 : (nkb > 4)  ? 3u
                                              : 2u;
        wpr_row = 1u << wpr_shift;
        rpar    = kNW >> wpr_shift;
        rb_id   = wave >> wpr_shift;
        lw      = wave & (wpr_row - 1u);

        const r4d_u32x4* const u4 = reinterpret_cast<const r4d_u32x4*>(K0->A.u);
        const r4d_u32x4* const u2_4 = reinterpret_cast<const r4d_u32x4*>(K0->A.u2);
#pragma unroll
        for (int p = 0; p < WPT; ++p) {
            const int k = k0 + p * (int)THR + (int)tid;
            v[p] = (k < k1) ? arwi_u_word_u4(u4, u2_4, k) : r4d_u32x4{ 0u, 0u, 0u, 0u };
        }

        if (tid == 0u) s_seq = seq_old + 1u;
        if (tid == kWave) s_slot = (slot_old + 1u) & 1u;
        r4d_lds_barrier();
    }

    uint4 g_raw[PORTS][SUB];
    uint2 s_pre[SUB][3];
    r4d_u32x4 m[WPT];
#pragma unroll
    for (int p = 0; p < WPT; ++p) m[p] = r4d_u32x4{ 0u, 0u, 0u, 0u };

    {
        const ArwiKarg Kh = arwi_karg();
        const unsigned int sq = s_seq;
        const unsigned int slot = s_slot;
        r4d_u32x4* const ps =
            reinterpret_cast<r4d_u32x4*>(Kh->peer_base + (size_t)slot * Kh->slot_stride16);
        const r4d_u32x4* const ms =
            reinterpret_cast<const r4d_u32x4*>(Kh->my_base + (size_t)slot * Kh->slot_stride16);

        arwi_word_handshake_prefetch<kNW>(
            Kh->peer_flags, Kh->my_flags, Kh->nbw, slot, (unsigned)b, sq, Kh->drain, kNW,
            [&](unsigned int& hh) {
#pragma unroll
                for (int p = 0; p < WPT; ++p) {
                    const int k = k0 + p * (int)THR + (int)tid;
                    if (k < k1) {
                        ps[k] = v[p];
                        hh += arwi_archk_u4v(v[p], 4u * (unsigned)k);
                    }
                }
            },
            [&]() {
                const ArwiKarg Kp = arwi_karg();
                arwi_load_cf_w1<PORTS>(Kp, s_cf);
                if (tid == kWave) {
                    s_gate_word = Kp->gate
                        ? __hip_atomic_load(Kp->gate, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)
                        : 0LL;
                }
                if (tid >= kWave) {
                    unsigned int* const par = Kp->seq_ctrs + Kp->nbw;
                    const uint32_t ctid = tid - kWave;
                    const uint32_t nt_tail = THR - kWave;
                    for (unsigned int j = (unsigned)b + (ctid + 1u) * (unsigned)nb; j < Kp->nbw;
                         j += nt_tail * (unsigned)nb)
                        atomicAdd(&par[j], 1u);
                }
                arwi_preload_gains_raw<PORTS, SUB>(Kp, lw, lane, g_raw);
                if constexpr (PRELOAD_S) {
                    if ((int)rb_id < nrow && (long)lw < (long)Kp->A.nkb) {
                        const uint16_t* const srow_p =
                            Kp->A.s_buf + (long)(r0 + (int)rb_id) * Kp->A.sld;
                        const long stride_n = (long)Kp->A.n;
                        const int ns = Kp->A.ns;
                        const uint32_t l4 = lane * 4u;
#pragma unroll
                        for (int sb = 0; sb < SUB; ++sb) {
                            const uint32_t c_base = (lw * (uint32_t)SUB + (uint32_t)sb) * 128u;
#pragma unroll
                            for (int k = 0; k < 3; ++k) {
                                if (k < ns)
                                    s_pre[sb][k] = *reinterpret_cast<const uint2*>(
                                        (srow_p + (long)k * stride_n + c_base) + l4);
                            }
                        }
                    }
                }
            },
            [&](unsigned int& hh) {
#pragma unroll
                for (int p = 0; p < WPT; ++p) {
                    const int k = k0 + p * (int)THR + (int)tid;
                    if (k < k1) {
                        m[p] = ms[k];
                        hh += arwi_archk_u4v(m[p], 4u * (unsigned)k);
                    }
                }
            });
    }
    {
        const ArwiKarg Kl = arwi_karg();
        r4d_ar_link_landed(Kl->gate, (tid == 0u) ? s_gate_word : 0LL, Kl->gate_ctr,
                           (unsigned int)nb, tid);
    }

    r4d_u32x4* const s_u4v = reinterpret_cast<r4d_u32x4*>(s_u);
#pragma unroll
    for (int p = 0; p < WPT; ++p) {
        const int loc = p * (int)THR + (int)tid;
        const int k = k0 + loc;
        if (k < k1) s_u4v[loc] = arwi_add_bf16x8_u4(v[p], m[p]);
    }
    r4d_lds_barrier();

    arwi_rows_par<PORTS, SUB, THR, PRELOAD_S, true>(
        s_cf, s_red, s_u, r0, nrow, wpr_row, rpar, rb_id, lw, wave, lane,
        PRELOAD_S ? s_pre : nullptr, nullptr, g_raw);
    if (CH::on) r4d_chain_done();
}

/* =================================================== Path 2A: Direct-in-Register Coded Staged */
/* Zero-dynamic-LDS row-staged lossless coded prefill path (P2P, n <= 4096, n % 256 == 0).
 * Launches rpar * (n / 256) waves (0% idle waves) across S = 1, 4, 8, or 16 stages in a single
 * pipelined push(j) -> publish(j) -> fold(j - 1) loop, caching decoded peer scratch in registers
 * during the push check to eliminate redundant uncached VRAM reads, overlapping u and non-temporal
 * S loads, and writing 16B S / 8B q directly from registers. */
template <int PORTS, int SUB, int S, class CH>
__global__ __launch_bounds__(1024) void ar_wres_i8g_coded_direct_kernel(ArwiKargs K_arg) {
    (void)K_arg;
    {
        const ArwiKarg Kw = arwi_karg();
        r4d_ar_link_wake(Kw->peer_flags, Kw->nbw);
    }
    if (CH::on) r4d_chain_wait();

    __shared__ float s_cf[4][R4D_ARWRES_MAX];
    __shared__ alignas(16) float s_red[2][PORTS][8][32];
    __shared__ unsigned int s_seqv[S], s_slot;
    __shared__ unsigned int s_ck_put[2][32], s_ck_chk[32], s_ck_ok;
    __shared__ long long s_gate_word;
    __shared__ int s_r0, s_rb;

    const int b = (int)blockIdx.x, nb = (int)gridDim.x;
    const uint32_t tid = threadIdx.x, nt = blockDim.x;
    const uint32_t lane = tid & (kWave - 1u);
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(tid >> 5));
    const uint32_t nw_blk = nt >> 5;

    float g_pre[PORTS][8];
    uint32_t rpar, rb_id, lw;
    {
        const ArwiKarg K0 = arwi_karg();
        unsigned int* const seq_ctrs = K0->seq_ctrs;
        const unsigned int nbw = K0->nbw;
        unsigned int* const par = seq_ctrs + nbw;
        unsigned int seq_old = 0u, slot_old = 0u;
        if (tid < (uint32_t)S) seq_old = atomicAdd(&seq_ctrs[b * S + tid], 1u);
        if (tid == kWave) slot_old = atomicAdd(&par[b], 1u);
        const long long gw = r4d_ar_link_word(K0->gate, tid);

        const uint32_t nw_row = (uint32_t)(K0->A.n >> 8);
        rpar = nw_blk / nw_row;
        rb_id = wave / nw_row;
        lw = wave - rb_id * nw_row;

        arwi_load_cf<PORTS>(K0, s_cf);
        arwi_preload_gains8<PORTS>(K0, lw, lane, g_pre);

        const int r0_v = (int)(((long)b * K0->A.M) / nb);
        const int r1_v = (int)(((long)(b + 1) * K0->A.M) / nb);

        if (tid == 0u) {
            s_gate_word = gw;
            s_r0 = r0_v;
            s_rb = r1_v - r0_v;
        }
        if (tid < (uint32_t)S) s_seqv[tid] = seq_old + 1u;
        if (tid == kWave) s_slot = (slot_old + 1u) & 1u;
        for (unsigned int j = (unsigned)b + (tid + 1u) * (unsigned)nb; j < nbw;
             j += nt * (unsigned)nb)
            atomicAdd(&par[j], 1u);
        r4d_lds_barrier();
    }

    auto rj_of = [&](int j) { return s_r0 + (int)(((long)j * s_rb) / S); };

    if constexpr (S == 1) {
        const ArwiKarg Kl = arwi_karg();
        if (Kl->drain == 4) {
            if (tid == 0u) arwi_store_rel(&Kl->peer_flags[b], s_seqv[0]);
            const unsigned long long t0 = wall_clock64();
            while (wall_clock64() - t0 < 2000ull) __builtin_amdgcn_s_sleep(8);
        }
    }

#pragma nounroll
    for (int step = 0; step <= S; ++step) {
        if (step < S) {
            const int j = step;
            unsigned int hck = 0u;
            {
                const ArwiKarg Kp = arwi_karg();
                const int wpr = Kp->A.n >> 3;
                const int n16 = Kp->A.M * wpr;
                const R4dArc2 ps =
                    r4d_arc2_at(Kp->peer_base + (size_t)s_slot * Kp->slot_stride16, n16);
                const r4d_u32x4* const u4 = reinterpret_cast<const r4d_u32x4*>(Kp->A.u);
                const r4d_u32x4* const u2_4 = reinterpret_cast<const r4d_u32x4*>(Kp->A.u2);
                const int rj0 = rj_of(j), rj1 = rj_of(j + 1);
                const int stage_rows = rj1 - rj0;
                for (int ro0 = 0; ro0 < stage_rows; ro0 += (int)rpar) {
                    const int row = rj0 + ro0 + (int)rb_id;
                    if (row < rj1) {
                        const int k0 = row * wpr + (int)(lw * 32u);
                        const r4d_u32x4 v = arwi_u_word_u4(u4, u2_4, k0 + (int)lane);
                        hck += r4d_arc2_put(ps, k0, arwi_u4_to_i4(v));
                    }
                }
            }
            {
                const ArwiKarg Kpub = arwi_karg();
                const unsigned int v = (unsigned)(b * S + j);
                const int drain = Kpub->drain;
                arwi_archk_publish(hck, Kpub->peer_flags, Kpub->nbw, s_slot, v, s_seqv[j], drain,
                                   (S == 1 && drain == 4), s_ck_put[j & 1], nw_blk);
            }
        }
        if (step > 0) {
            const int j = step - 1;
            const int rj0 = rj_of(j), rj1 = rj_of(j + 1);
            const int stage_rows = rj1 - rj0;
            constexpr int kCacheP = (PORTS == 1) ? 8 : 4;
            r4d_u32x4 pv0 = {}, pv1 = {}, pv2 = {}, pv3 = {};
            r4d_u32x4 pv4 = {}, pv5 = {}, pv6 = {}, pv7 = {};
            (void)pv4; (void)pv5; (void)pv6; (void)pv7;
            {
                const ArwiKarg Kw = arwi_karg();
                const unsigned int v = (unsigned)(b * S + j);
                const unsigned int sq = s_seqv[j];
                const unsigned int slot = s_slot;
                const int wpr = Kw->A.n >> 3;
                const int n16 = Kw->A.M * wpr;
                const R4dArc2 ms =
                    r4d_arc2_at(Kw->my_base + (size_t)slot * Kw->slot_stride16, n16);
                if (tid == 0u) {
                    unsigned long long z = 0;
                    while (r4d_ar_seq_behind(__hip_atomic_load(&Kw->my_flags[v], __ATOMIC_RELAXED,
                                                               __HIP_MEMORY_SCOPE_SYSTEM), sq)) {
                        if (++z > kSpinMax) __builtin_trap();
                        __builtin_amdgcn_s_sleep(1);
                    }
                }
                r4d_lds_barrier();
                if (Kw->acq) __threadfence_system();
                arwi_archk_wait(Kw->my_flags, Kw->nbw, slot, v, sq, s_ck_chk, s_ck_ok, nw_blk,
                                [&](unsigned int& hh) {
                    int pass = 0;
                    for (int ro0 = 0; ro0 < stage_rows; ro0 += (int)rpar, ++pass) {
                        const int row = rj0 + ro0 + (int)rb_id;
                        if (row < rj1) {
                            const int k0 = row * wpr + (int)(lw * 32u);
                            if (pass < kCacheP) {
                                const r4d_u32x4 dec = arwi_arc2_sum_get(ms, k0, hh);
                                if (pass == 0)      pv0 = dec;
                                else if (pass == 1) pv1 = dec;
                                else if (pass == 2) pv2 = dec;
                                else if (pass == 3) pv3 = dec;
                                else if constexpr (kCacheP == 8) {
                                    if (pass == 4)      pv4 = dec;
                                    else if (pass == 5) pv5 = dec;
                                    else if (pass == 6) pv6 = dec;
                                    else                pv7 = dec;
                                }
                            } else {
                                hh += r4d_arc2_sum(ms, k0);
                            }
                        }
                    }
                });
                if (j == S - 1) {
                    r4d_ar_link_landed(Kw->gate, (tid == 0u) ? s_gate_word : 0LL, Kw->gate_ctr,
                                       (unsigned int)nb, tid);
                }
            }

            const uint32_t c_base = lw * 256u;
            const uint32_t l8 = lane * 8u;
            int pass = 0;
#pragma nounroll
            for (int ro0 = 0; ro0 < stage_rows; ro0 += (int)rpar, ++pass) {
                const int row = rj0 + ro0 + (int)rb_id;
                const bool live = (row < rj1);
                r4d_u32x4 h0 = {}, h1 = {};
                if (live) {
                    const ArwiKarg Kd = arwi_karg();
                    const int wpr = Kd->A.n >> 3;
                    const int k0 = row * wpr + (int)(lw * 32u);
                    const int k = k0 + (int)lane;
                    const bool nt_s = (Kd->use_nt_s != 0);
                    const r4d_u32x4* const u4 = reinterpret_cast<const r4d_u32x4*>(Kd->A.u);
                    const r4d_u32x4* const u2_4 = reinterpret_cast<const r4d_u32x4*>(Kd->A.u2);
                    const r4d_u32x4 lv = arwi_u_word_u4(u4, u2_4, k);
                    r4d_u32x4 pv;
                    if (pass < kCacheP) {
                        if (pass == 0)      pv = pv0;
                        else if (pass == 1) pv = pv1;
                        else if (pass == 2) pv = pv2;
                        else if (pass == 3) pv = pv3;
                        else if constexpr (kCacheP == 8) {
                            if (pass == 4)      pv = pv4;
                            else if (pass == 5) pv = pv5;
                            else if (pass == 6) pv = pv6;
                            else                pv = pv7;
                        }
                    } else {
                        const R4dArc2 ms = r4d_arc2_at(
                            Kd->my_base + (size_t)s_slot * Kd->slot_stride16, Kd->A.M * wpr);
                        pv = arwi_i4_to_u4(r4d_arc2_get(ms, k0));
                    }
                    if (Kd->A.ns == 3) {
                        uint16_t* const srow_base = Kd->A.s_buf + (long)row * Kd->A.sld + c_base;
                        const long stride_n = (long)Kd->A.n;
                        const r4d_u32x4 sp0 = arwi_load_u4(srow_base + l8, nt_s);
                        const r4d_u32x4 sp1 = arwi_load_u4((srow_base + stride_n) + l8, nt_s);
                        const r4d_u32x4 sp2 = arwi_load_u4((srow_base + 2L * stride_n) + l8, nt_s);
                        const r4d_u32x4 u_red = arwi_add_bf16x8_u4(lv, pv);
                        arwi_update_collapse8<PORTS, true>(
                            Kd, s_cf, u_red, (long)row, c_base, l8, sp0, sp1, sp2, nt_s, h0, h1);
                    } else {
                        const r4d_u32x4 z4 = { 0u, 0u, 0u, 0u };
                        const r4d_u32x4 u_red = arwi_add_bf16x8_u4(lv, pv);
                        arwi_update_collapse8<PORTS, false>(
                            Kd, s_cf, u_red, (long)row, c_base, l8, z4, z4, z4, nt_s, h0, h1);
                    }
                    const float ss0 = arwi_sumsq8_group<SUB>(h0);
                    const float ss1 = (PORTS == 2) ? arwi_sumsq8_group<SUB>(h1) : 0.0f;
                    if constexpr (SUB == 1) {
                        if ((lane & 15u) == 0u) {
                            const uint32_t gidx = lw * 2u + (lane >> 4);
                            s_red[pass & 1][0][rb_id][gidx] = ss0;
                            if constexpr (PORTS == 2) s_red[pass & 1][1][rb_id][gidx] = ss1;
                        }
                    } else {
                        if (lane == 0u) {
                            s_red[pass & 1][0][rb_id][lw] = ss0;
                            if constexpr (PORTS == 2) s_red[pass & 1][1][rb_id][lw] = ss1;
                        }
                    }
                }
                r4d_lds_barrier();
                if (live) {
                    const ArwiKarg Kr = arwi_karg();
                    const uint32_t nkb = (uint32_t)Kr->A.nkb;
                    float b0 = 0.0f, b1 = 0.0f;
                    if ((nkb & 3u) == 0u) {
                        for (uint32_t ww = 0u; ww < nkb; ww += 4u) {
                            const float4 v0 =
                                *reinterpret_cast<const float4*>(&s_red[pass & 1][0][rb_id][ww]);
                            b0 += v0.x; b0 += v0.y; b0 += v0.z; b0 += v0.w;
                            if constexpr (PORTS == 2) {
                                const float4 v1 =
                                    *reinterpret_cast<const float4*>(&s_red[pass & 1][1][rb_id][ww]);
                                b1 += v1.x; b1 += v1.y; b1 += v1.z; b1 += v1.w;
                            }
                        }
                    } else {
                        for (uint32_t ww = 0u; ww < nkb; ++ww) {
                            b0 += s_red[pass & 1][0][rb_id][ww];
                            if constexpr (PORTS == 2) b1 += s_red[pass & 1][1][rb_id][ww];
                        }
                    }
                    const float nf = (float)Kr->A.n;
                    const float eps = Kr->A.eps;
                    const float rs0 = rsqrtf(b0 / nf + eps);
                    const float rs1 = (PORTS == 2) ? rsqrtf(b1 / nf + eps) : 0.0f;
                    arwi_emit_port8<SUB, false>(0, (long)row, lw, h0, g_pre[0], nullptr, rs0, lane);
                    if constexpr (PORTS == 2)
                        arwi_emit_port8<SUB, false>(1, (long)row, lw, h1, g_pre[1], nullptr, rs1, lane);
                }
            }
        }
    }
    if (CH::on) r4d_chain_done();
}

/* =================================================== Path 2B: Wide Coded Staged (n > 4096) */
/* Row-staged lossless coded prefill path for wide hidden sizes (n > 4096, n % 256 == 0). */
template <int PORTS, int SUB, int S, class CH>
__global__ __launch_bounds__(kCodedThreads) void ar_wres_i8g_coded_staged_kernel(ArwiKargs K_arg) {
    (void)K_arg;
    {
        const ArwiKarg Kw = arwi_karg();
        r4d_ar_link_wake(Kw->peer_flags, Kw->nbw);
    }
    if (CH::on) r4d_chain_wait();
    constexpr uint32_t kNW = kCodedThreads / kWave;
    extern __shared__ uint16_t s_u[];
    int4* const s_u4 = reinterpret_cast<int4*>(s_u);
    __shared__ float s_cf[4][R4D_ARWRES_MAX];
    __shared__ alignas(16) float s_red[2][2][kNW];
    __shared__ unsigned int s_seqv[S], s_slot;
    __shared__ unsigned int s_ck_put[2][kNW], s_ck_chk[kNW], s_ck_ok;
    __shared__ long long s_gate_word;

    const int b = (int)blockIdx.x, nb = (int)gridDim.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & (kWave - 1u);
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(tid >> 5));

    int r0, rb;
    {
        const ArwiKarg K0 = arwi_karg();
        unsigned int* const seq_ctrs = K0->seq_ctrs;
        const unsigned int nbw = K0->nbw;
        unsigned int* const par = seq_ctrs + nbw;
        unsigned int seq_old = 0u, slot_old = 0u;
        if (tid < (uint32_t)S) seq_old = atomicAdd(&seq_ctrs[b * S + tid], 1u);
        if (tid == kWave) slot_old = atomicAdd(&par[b], 1u);
        const long long gw = r4d_ar_link_word(K0->gate, tid);
        arwi_load_cf<PORTS>(K0, s_cf);
        r0 = (int)(((long)b * K0->A.M) / nb);
        const int r1 = (int)(((long)(b + 1) * K0->A.M) / nb);
        rb = r1 - r0;
        if (tid == 0u) s_gate_word = gw;
        if (tid < (uint32_t)S) s_seqv[tid] = seq_old + 1u;
        if (tid == kWave) s_slot = (slot_old + 1u) & 1u;
        for (unsigned int j = (unsigned)b + (tid + 1u) * (unsigned)nb; j < nbw;
             j += kCodedThreads * (unsigned)nb)
            atomicAdd(&par[j], 1u);
        r4d_lds_barrier();
    }

    auto rj_of = [&](int j) { return r0 + (int)(((long)j * rb) / S); };

    if constexpr (S == 1) {
        const ArwiKarg Kl = arwi_karg();
        if (Kl->drain == 4) {
            if (tid == 0u) arwi_store_rel(&Kl->peer_flags[b], s_seqv[0]);
            const unsigned long long t0 = wall_clock64();
            while (wall_clock64() - t0 < 2000ull) __builtin_amdgcn_s_sleep(8);
        }
    }

#pragma nounroll
    for (int step = 0; step <= S; ++step) {
        if (step < S) {
            const int j = step;
            unsigned int hck = 0u;
            {
                const ArwiKarg Kp = arwi_karg();
                const int wpr = Kp->A.n >> 3;
                const int n16 = Kp->A.M * wpr;
                const R4dArc2 ps =
                    r4d_arc2_at(Kp->peer_base + (size_t)s_slot * Kp->slot_stride16, n16);
                const int4* const u4 = reinterpret_cast<const int4*>(Kp->A.u);
                const int4* const u2_4 = reinterpret_cast<const int4*>(Kp->A.u2);
                const int s0 = rj_of(j) * wpr, e = rj_of(j + 1) * wpr;
                for (int k = s0 + (int)tid; k < e; k += (int)kCodedThreads) {
                    const int4 v = arwi_u_word(u4, u2_4, k);
                    hck += r4d_arc2_put(ps, k - (int)lane, v);
                }
            }
            {
                const ArwiKarg Kpub = arwi_karg();
                const unsigned int v = (unsigned)(b * S + j);
                const int drain = Kpub->drain;
                arwi_archk_publish(hck, Kpub->peer_flags, Kpub->nbw, s_slot, v, s_seqv[j], drain,
                                   (S == 1 && drain == 4), s_ck_put[j & 1], kNW);
            }
        }
        if (step > 0) {
            const int j = step - 1;
            const int rj0 = rj_of(j), rj1 = rj_of(j + 1);
            {
                const ArwiKarg Kw = arwi_karg();
                const unsigned int v = (unsigned)(b * S + j);
                const unsigned int sq = s_seqv[j];
                const unsigned int slot = s_slot;
                const int wpr = Kw->A.n >> 3;
                const int n16 = Kw->A.M * wpr;
                const int s0 = rj0 * wpr, e = rj1 * wpr;
                const R4dArc2 ms =
                    r4d_arc2_at(Kw->my_base + (size_t)slot * Kw->slot_stride16, n16);
                if (tid == 0u) {
                    unsigned long long z = 0;
                    while (r4d_ar_seq_behind(__hip_atomic_load(&Kw->my_flags[v], __ATOMIC_RELAXED,
                                                               __HIP_MEMORY_SCOPE_SYSTEM), sq)) {
                        if (++z > kSpinMax) __builtin_trap();
                        __builtin_amdgcn_s_sleep(1);
                    }
                }
                r4d_lds_barrier();
                if (Kw->acq) __threadfence_system();
                arwi_archk_wait(Kw->my_flags, Kw->nbw, slot, v, sq, s_ck_chk, s_ck_ok, kNW,
                                [&](unsigned int& hh) {
                    for (int k = s0 + (int)tid; k < e; k += (int)kCodedThreads)
                        hh += r4d_arc2_sum(ms, k - (int)lane);
                });
                if (j == S - 1) {
                    r4d_ar_link_landed(Kw->gate, (tid == 0u) ? s_gate_word : 0LL, Kw->gate_ctr,
                                       (unsigned int)nb, tid);
                }
            }

            const int batch_rows = arwi_karg()->batch_rows;
            for (int row0 = rj0; row0 < rj1; row0 += batch_rows) {
                const int b_rows = (rj1 - row0 < batch_rows) ? (rj1 - row0) : batch_rows;
                {
                    const ArwiKarg Kd = arwi_karg();
                    const int wpr = Kd->A.n >> 3;
                    const int n16 = Kd->A.M * wpr;
                    const R4dArc2 ms =
                        r4d_arc2_at(Kd->my_base + (size_t)s_slot * Kd->slot_stride16, n16);
                    const int4* const u4 = reinterpret_cast<const int4*>(Kd->A.u);
                    const int4* const u2_4 = reinterpret_cast<const int4*>(Kd->A.u2);
                    const int b_words = b_rows * wpr;
                    for (int loc = (int)tid; loc < b_words; loc += (int)kCodedThreads) {
                        const int k = row0 * wpr + loc;
                        const int4 lv = arwi_u_word(u4, u2_4, k);
                        const int4 pv = r4d_arc2_get(ms, k - (int)lane);
                        s_u4[loc] = arwi_add_bf16x8(lv, pv);
                    }
                }
                r4d_lds_barrier();
                for (int ro = 0; ro < b_rows; ++ro) {
                    arwi_row<PORTS, SUB, kCodedThreads, false, false>(
                        s_cf, s_red[ro & 1], s_u, ro, (long)(row0 + ro), wave, lane, nullptr,
                        nullptr);
                }
                if (row0 + b_rows < rj1) r4d_lds_barrier();
            }
        }
    }
    if (CH::on) r4d_chain_done();
}

/* ================================================================== Path 3: Plain / Host Twin */
/* Host-mailbox twin (stage != 0, VRAM mirror via r4d_archk_keep/moved) and uncoded fallback. */
template <int PORTS, int SUB, uint32_t THR, bool REG_CACHE, class CH>
__global__ __launch_bounds__(THR) void ar_wres_i8g_plain_kernel(ArwiKargs K_arg) {
    (void)K_arg;
    {
        const ArwiKarg Kw = arwi_karg();
        if (!Kw->stage) r4d_ar_link_wake(Kw->peer_flags, Kw->nbw);
    }
    if (CH::on) r4d_chain_wait();
    constexpr uint32_t kNW = THR / kWave;
    extern __shared__ uint16_t s_u[];
    int4* const s_u4 = reinterpret_cast<int4*>(s_u);
    __shared__ float s_cf[4][R4D_ARWRES_MAX];
    __shared__ alignas(16) float s_red[2][2][kNW];
    __shared__ unsigned int s_seq, s_slot;
    __shared__ unsigned int s_ck_put[kNW], s_ck_chk[kNW], s_ck_ok;
    __shared__ long long s_gate_word;

    const int b = (int)blockIdx.x, nb = (int)gridDim.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & (kWave - 1u);
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(tid >> 5));

    float g_pre[PORTS][SUB][4];
    int r0, r1;
    {
        const ArwiKarg K0 = arwi_karg();
        const long long gw = r4d_ar_link_word(K0->gate, tid);
        if (tid == 0u) s_gate_word = gw;
        arwi_load_cf<PORTS>(K0, s_cf);
        if constexpr (REG_CACHE) arwi_preload_gains<PORTS, SUB>(K0, wave, lane, g_pre);
        r0 = (int)(((long)b * K0->A.M) / nb);
        r1 = (int)(((long)(b + 1) * K0->A.M) / nb);
        r4d_ar_seq_take(K0->seq_ctrs, K0->nbw, s_seq, s_slot);
    }

    {
        const ArwiKarg Kh = arwi_karg();
        const unsigned int sq = s_seq;
        const unsigned int slot = s_slot;
        int4* const ps = Kh->peer_base + (size_t)slot * Kh->slot_stride16;
        const int4* const ms = Kh->my_base + (size_t)slot * Kh->slot_stride16;
        const long md = r4d_archk_md(Kh->stage, Kh->my_base);
        const int wpr = Kh->A.n >> 3;
        const int k0 = r0 * wpr, k1 = r1 * wpr;
        const int4* const u4 = reinterpret_cast<const int4*>(Kh->A.u);
        const int4* const u2_4 = reinterpret_cast<const int4*>(Kh->A.u2);
        const int drain = Kh->drain;

        if (drain == 4) {
            if (tid == 0u) arwi_store_rel(&Kh->peer_flags[b], sq);
            const unsigned long long t0 = wall_clock64();
            while (wall_clock64() - t0 < 2000ull) __builtin_amdgcn_s_sleep(8);
        }
        unsigned int hck = 0u;
        for (int k = k0 + (int)tid; k < k1; k += (int)THR) {
            const int4 v = arwi_u_word(u4, u2_4, k);
            ps[k] = v;
            hck += r4d_archk_u4(v, 4u * (unsigned)k);
        }
        arwi_archk_publish(hck, Kh->peer_flags, Kh->nbw, slot, (unsigned)b, sq, drain,
                           drain == 4, s_ck_put, kNW);
        if (tid == 0u) {
            unsigned long long z = 0;
            while (r4d_ar_seq_behind(__hip_atomic_load(&Kh->my_flags[b], __ATOMIC_RELAXED,
                                                       __HIP_MEMORY_SCOPE_SYSTEM), sq)) {
                if (++z > kSpinMax) __builtin_trap();
                __builtin_amdgcn_s_sleep(1);
            }
        }
        r4d_lds_barrier();
        if (Kh->acq) __threadfence_system();
        arwi_archk_wait(Kh->my_flags, Kh->nbw, slot, (unsigned)b, sq, s_ck_chk, s_ck_ok, kNW,
                        [&](unsigned int& h) {
            for (int k = k0 + (int)tid; k < k1; k += (int)THR)
                h += r4d_archk_u4(r4d_archk_keep(&ms[k], md), 4u * (unsigned)k);
        });
        if (md) __syncthreads();
    }
    {
        const ArwiKarg Kl = arwi_karg();
        r4d_ar_link_landed(Kl->gate, (tid == 0u) ? s_gate_word : 0LL, Kl->gate_ctr,
                           (unsigned int)nb, tid);
    }

    const int batch_rows = arwi_karg()->batch_rows;
    for (int row0 = r0; row0 < r1; row0 += batch_rows) {
        const int b_rows = (r1 - row0 < batch_rows) ? (r1 - row0) : batch_rows;
        {
            const ArwiKarg Kd = arwi_karg();
            const int wpr = Kd->A.n >> 3;
            const int b_words = b_rows * wpr;
            const int4* const ms0 = Kd->my_base + (size_t)s_slot * Kd->slot_stride16;
            const int4* const ms = r4d_archk_moved(ms0, r4d_archk_md(Kd->stage, Kd->my_base));
            const int4* const u4 = reinterpret_cast<const int4*>(Kd->A.u);
            const int4* const u2_4 = reinterpret_cast<const int4*>(Kd->A.u2);
            for (int loc = (int)tid; loc < b_words; loc += (int)THR) {
                const int k = row0 * wpr + loc;
                const int4 lv = arwi_u_word(u4, u2_4, k);
                s_u4[loc] = arwi_add_bf16x8(lv, ms[k]);
            }
        }
        r4d_lds_barrier();
        for (int ro = 0; ro < b_rows; ++ro) {
            arwi_row<PORTS, SUB, THR, REG_CACHE, false>(
                s_cf, s_red[ro & 1], s_u, ro, (long)(row0 + ro), wave, lane, nullptr, g_pre);
        }
        if (row0 + b_rows < r1) r4d_lds_barrier();
    }
    if (CH::on) r4d_chain_done();
}

}  /* namespace */

extern "C" int r4d_ar_wres_write_read_had_quant_i8g(
    const R4dArWresI8gArgs* args,
    long peer_scratch, long my_scratch,
    long peer_flags, long my_flags,
    long seq_ctrs, long slot_stride16,
    int nblocks, int drain, int acq,
    long stage, long gate, long gate_ctr,
    int ports, int group, int chain, int coded,
    long stream) {
    if (!args || !peer_scratch || !my_scratch || !peer_flags || !my_flags || !seq_ctrs) return -1;
    if (gate && !gate_ctr) return -1;
    if (ports != 1 && ports != 2) return -1;
    if (group != 128 && group != 256) return -2;
    if (args->M <= 0 || args->n <= 0 || args->n > 24576 || (args->n % group) != 0) return -2;
    if (args->ns < 1 || args->ns > R4D_ARWRES_MAX) return -2;

    ArwiKargs K;
    std::memset(&K, 0, sizeof(K));
    std::memcpy(&K.A, args, sizeof(K.A));
    const R4dArWresI8gArgs& A = K.A;

    const int wpr = A.n >> 3;
    const long n16 = (long)A.M * (long)wpr;
    if (n16 > slot_stride16) return -2;

    int nb = nblocks < 1 ? 1 : nblocks;
    if (nb > A.M) nb = A.M;
    const int nbw = r4d_ar_max_blocks();
    if (nb > nbw) nb = nbw;

    K.peer_base     = (int4*)peer_scratch;
    K.my_base       = (const int4*)my_scratch;
    K.peer_flags    = (unsigned int*)peer_flags;
    K.my_flags      = (unsigned int*)my_flags;
    K.seq_ctrs      = (unsigned int*)seq_ctrs;
    K.gate          = (long long*)gate;
    K.gate_ctr      = (unsigned int*)gate_ctr;
    K.stage         = stage;
    K.slot_stride16 = (int)slot_stride16;
    K.drain         = drain;
    K.acq           = acq;
    K.nbw           = (unsigned int)nbw;
    /* Stream wide-residual state past L3 when S exceeds a third of the 64 MiB MALL so u, q, and
     * concurrent lane-0 GEMM working sets stay L3-resident. */
    K.use_nt_s      = ((size_t)A.M * (size_t)A.ns * (size_t)A.n * 2u >= (24u << 20)) ? 1 : 0;

    const bool wide = (group == 256);
    const bool reg_cache = (A.n <= 4096);
    const int max_rpb = (A.M + nb - 1) / nb;
    const int max_words = max_rpb * wpr;
    const RadStream st = (RadStream)(uintptr_t)stream;
    int emit_rc = RAD_OK;

    /* 1. Row-staged lossless coded prefill path (P2P, n % 256 == 0). */
    if (coded && !stage && (wpr % 32 == 0) &&
        r4d_arc2_bytes(n16) <= (size_t)slot_stride16 * 16u) {
        const bool ch_c = (chain != 0 && reg_cache);
        if (reg_cache) {
            /* Overlapped lane-1 grids (nb <= 8) cap at S = 4 stages so system-scope publish/wait
             * fences fire 4x less often while lane-0 router/MoE kernels run concurrently. */
            const int stg = (!ch_c && drain != 4 && nb > 8 && n16 >= 262144L &&
                             nb * 16 <= nbw && A.M >= nb * 16) ? 16
                          : (!ch_c && drain != 4 && nb > 8 && n16 >= 131072L &&
                             nb * 8 <= nbw && A.M >= nb * 8) ? 8
                          : (!ch_c && drain != 4 && n16 >= 65536L &&
                             nb * 4 <= nbw && A.M >= nb * 4) ? 4
                                                             : 1;
            const uint32_t nw_row = (uint32_t)(A.n >> 8);
            const uint32_t rpar_c = (32u / nw_row) < 8u ? (32u / nw_row) : 8u;
            const uint32_t cd_thr = rpar_c * nw_row * kWave;
#define R4D_ARWI_CD(P_, SUB_, S_, CH_)                                                             \
    emit_rc = R4D_EMIT(st, (ar_wres_i8g_coded_direct_kernel<P_, SUB_, S_, CH_>),                   \
                       dim3((uint32_t)nb), dim3(cd_thr), 0, K)
#define R4D_ARWI_CD_S(P_, SUB_)                                                                    \
    do {                                                                                           \
        if (stg == 16)     R4D_ARWI_CD(P_, SUB_, 16, R4dUnchained);                                \
        else if (stg == 8) R4D_ARWI_CD(P_, SUB_, 8, R4dUnchained);                                 \
        else if (stg == 4) R4D_ARWI_CD(P_, SUB_, 4, R4dUnchained);                                 \
        else if (ch_c)     R4D_ARWI_CD(P_, SUB_, 1, r4dchain);                                     \
        else               R4D_ARWI_CD(P_, SUB_, 1, R4dUnchained);                                 \
    } while (0)
#define R4D_ARWI_CD_P(P_)                                                                          \
    do { if (wide) R4D_ARWI_CD_S(P_, 2); else R4D_ARWI_CD_S(P_, 1); } while (0)
            if (ports == 2) R4D_ARWI_CD_P(2);
            else            R4D_ARWI_CD_P(1);
#undef R4D_ARWI_CD_P
#undef R4D_ARWI_CD_S
#undef R4D_ARWI_CD
            if (emit_rc != RAD_OK) return -4;
            return hipGetLastError() == hipSuccess ? 0 : -4;
        }
        const int stg = (drain != 4 && n16 >= 65536L &&
                         nb * 4 <= nbw && A.M >= nb * 4) ? 4 : 1;
        const int max_stage_rows = (A.M + nb * stg - 1) / (nb * stg);
        int batch_rows = (int)(kMaxDynLds / ((size_t)A.n * sizeof(uint16_t)));
        if (batch_rows < 1) batch_rows = 1;
        if (batch_rows > max_stage_rows) batch_rows = max_stage_rows;
        K.batch_rows = batch_rows;
        const size_t shmem = (size_t)batch_rows * (size_t)A.n * sizeof(uint16_t);
#define R4D_ARWI_CS(P_, SUB_, S_, CH_)                                                             \
    emit_rc = R4D_EMIT(st, (ar_wres_i8g_coded_staged_kernel<P_, SUB_, S_, CH_>),                   \
                       dim3((uint32_t)nb), dim3(kCodedThreads), shmem, K)
#define R4D_ARWI_CS_S(P_, SUB_)                                                                    \
    do {                                                                                           \
        if (stg == 4) R4D_ARWI_CS(P_, SUB_, 4, R4dUnchained);                                      \
        else          R4D_ARWI_CS(P_, SUB_, 1, R4dUnchained);                                      \
    } while (0)
#define R4D_ARWI_CS_P(P_)                                                                          \
    do { if (wide) R4D_ARWI_CS_S(P_, 2); else R4D_ARWI_CS_S(P_, 1); } while (0)
        if (ports == 2) R4D_ARWI_CS_P(2);
        else            R4D_ARWI_CS_P(1);
#undef R4D_ARWI_CS_P
#undef R4D_ARWI_CS_S
#undef R4D_ARWI_CS
        if (emit_rc != RAD_OK) return -4;
        return hipGetLastError() == hipSuccess ? 0 : -4;
    }

    /* 2A. Direct-in-register decode / verify path (P2P, 512 <= n <= 4096, n % 256 == 0). */
    if (!stage && reg_cache && A.n >= 512 && (wpr % 32 == 0)) {
        const int nw_row = A.n >> 8;
        const bool ch_r = (chain != 0);
        int rpar_d = (nw_row > 12) ? 1
                   : (nw_row >= 8) ? (max_rpb >= 2 ? 2 : 1)
                                   : (8 / nw_row);
        if (rpar_d > max_rpb) rpar_d = max_rpb;
        if (rpar_d < 1) rpar_d = 1;
        const int wpt_d = (max_rpb + rpar_d - 1) / rpar_d;
        if (wpt_d <= 4) {
            const uint32_t rd_thr = (uint32_t)(rpar_d * nw_row) * kWave;
            const bool pre_s = (A.ns <= 3 && wpt_d <= 2);
#define R4D_ARWI_RD(P_, SUB_, WPT_, PRE_, CH_)                                                     \
    emit_rc = R4D_EMIT(st, (ar_wres_i8g_reg_direct_kernel<P_, SUB_, WPT_, PRE_, CH_>),             \
                       dim3((uint32_t)nb), dim3(rd_thr), 0, K)
#define R4D_ARWI_RDC(P_, SUB_, WPT_, PRE_)                                                         \
    do { if (ch_r) R4D_ARWI_RD(P_, SUB_, WPT_, PRE_, r4dchain);                                    \
         else      R4D_ARWI_RD(P_, SUB_, WPT_, PRE_, R4dUnchained); } while (0)
#define R4D_ARWI_RDW(P_, SUB_)                                                                     \
    do {                                                                                           \
        if (wpt_d == 1) {                                                                          \
            if (pre_s) R4D_ARWI_RDC(P_, SUB_, 1, true);                                            \
            else       R4D_ARWI_RDC(P_, SUB_, 1, false);                                           \
        } else if (wpt_d == 2) {                                                                   \
            if (pre_s) R4D_ARWI_RDC(P_, SUB_, 2, true);                                            \
            else       R4D_ARWI_RDC(P_, SUB_, 2, false);                                           \
        } else {                                                                                   \
            R4D_ARWI_RDC(P_, SUB_, 4, false);                                                      \
        }                                                                                          \
    } while (0)
#define R4D_ARWI_RDP(P_)                                                                           \
    do { if (wide) R4D_ARWI_RDW(P_, 2); else R4D_ARWI_RDW(P_, 1); } while (0)
            if (ports == 2) R4D_ARWI_RDP(2);
            else            R4D_ARWI_RDP(1);
#undef R4D_ARWI_RDP
#undef R4D_ARWI_RDW
#undef R4D_ARWI_RDC
#undef R4D_ARWI_RD
            if (emit_rc != RAD_OK) return -4;
            return hipGetLastError() == hipSuccess ? 0 : -4;
        }
    }

    /* 2B. LDS-staged register-preloaded decode / verify fallback (non-256-aligned n or n == 256). */
    const uint32_t reg_thr = (A.nkb <= 8) ? 256u
                           : (A.nkb <= 16 && max_rpb == 1) ? 512u
                                                           : 1024u;
    const size_t reg_shmem = (size_t)max_rpb * (size_t)A.n * sizeof(uint16_t);
    if (!stage && reg_cache && (!wide || reg_thr == 256u) &&
        max_words <= 4 * (int)reg_thr && reg_shmem <= kMaxDynLds) {
        const int wpt = (max_words + (int)reg_thr - 1) / (int)reg_thr;
        const int reg_nw = (int)(reg_thr / kWave);
        const int wpr_row_h = (A.nkb > 16) ? 32 : (A.nkb > 8) ? 16 : (A.nkb > 4) ? 8 : 4;
        const int rpar_h = reg_nw / wpr_row_h;
        const bool pre_s = (max_rpb <= rpar_h && A.ns <= 3 && wpt == 1);
        const bool ch_r = (chain != 0);
#define R4D_ARWI_R(P_, SUB_, THR_, WPT_, PRE_, CH_)                                                \
    emit_rc = R4D_EMIT(st, (ar_wres_i8g_reg_kernel<P_, SUB_, THR_, WPT_, PRE_, CH_>),              \
                       dim3((uint32_t)nb), dim3(THR_), reg_shmem, K)
#define R4D_ARWI_RC(P_, SUB_, THR_, WPT_, PRE_)                                                    \
    do { if (ch_r) R4D_ARWI_R(P_, SUB_, THR_, WPT_, PRE_, r4dchain);                               \
         else      R4D_ARWI_R(P_, SUB_, THR_, WPT_, PRE_, R4dUnchained); } while (0)
#define R4D_ARWI_RW(P_, SUB_, THR_)                                                                \
    do {                                                                                           \
        if (pre_s)         R4D_ARWI_RC(P_, SUB_, THR_, 1, true);                                   \
        else if (wpt == 1) R4D_ARWI_RC(P_, SUB_, THR_, 1, false);                                  \
        else if (wpt == 2) R4D_ARWI_RC(P_, SUB_, THR_, 2, false);                                  \
        else               R4D_ARWI_RC(P_, SUB_, THR_, 4, false);                                  \
    } while (0)
#define R4D_ARWI_RT(P_)                                                                            \
    do {                                                                                           \
        if (wide) {                                                                                \
            R4D_ARWI_RW(P_, 2, 256u);                                                              \
        } else if (reg_thr == 1024u) {                                                             \
            R4D_ARWI_RW(P_, 1, 1024u);                                                             \
        } else if (reg_thr == 512u) {                                                              \
            if (pre_s) R4D_ARWI_RC(P_, 1, 512u, 1, true);                                          \
            else       R4D_ARWI_RC(P_, 1, 512u, 1, false);                                         \
        } else {                                                                                   \
            R4D_ARWI_RW(P_, 1, 256u);                                                              \
        }                                                                                          \
    } while (0)
        if (ports == 2) R4D_ARWI_RT(2);
        else            R4D_ARWI_RT(1);
#undef R4D_ARWI_RT
#undef R4D_ARWI_RW
#undef R4D_ARWI_RC
#undef R4D_ARWI_R
        if (emit_rc != RAD_OK) return -4;
        return hipGetLastError() == hipSuccess ? 0 : -4;
    }

    /* 3. Plain / host-mailbox fallback (stage != 0, n > 4096, or uncoded wide M). */
    const uint32_t plain_thr = (A.nkb <= 8) ? 256u : 1024u;
    const size_t plain_lds_cap = (plain_thr == 1024u) ? kMaxDynLds : kNarrowDynLds;
    int plain_batch = (int)(plain_lds_cap / ((size_t)A.n * sizeof(uint16_t)));
    if (plain_batch < 1) plain_batch = 1;
    if (plain_batch > max_rpb) plain_batch = max_rpb;
    K.batch_rows = plain_batch;
    const size_t plain_shmem = (size_t)plain_batch * (size_t)A.n * sizeof(uint16_t);
    const bool ch_p = (chain != 0 && reg_cache);
#define R4D_ARWI_PL(P_, SUB_, THR_, RC_, CH_)                                                      \
    emit_rc = R4D_EMIT(st, (ar_wres_i8g_plain_kernel<P_, SUB_, THR_, RC_, CH_>),                   \
                       dim3((uint32_t)nb), dim3(THR_), plain_shmem, K)
#define R4D_ARWI_PLS(P_, SUB_)                                                                     \
    do {                                                                                           \
        if (reg_cache) {                                                                           \
            if (plain_thr == 1024u) {                                                              \
                if (ch_p) R4D_ARWI_PL(P_, SUB_, 1024u, true, r4dchain);                            \
                else      R4D_ARWI_PL(P_, SUB_, 1024u, true, R4dUnchained);                        \
            } else {                                                                               \
                if (ch_p) R4D_ARWI_PL(P_, SUB_, 256u, true, r4dchain);                             \
                else      R4D_ARWI_PL(P_, SUB_, 256u, true, R4dUnchained);                         \
            }                                                                                      \
        } else {                                                                                   \
            R4D_ARWI_PL(P_, SUB_, 1024u, false, R4dUnchained);                                     \
        }                                                                                          \
    } while (0)
#define R4D_ARWI_PLP(P_)                                                                           \
    do { if (wide) R4D_ARWI_PLS(P_, 2); else R4D_ARWI_PLS(P_, 1); } while (0)
    if (ports == 2) R4D_ARWI_PLP(2);
    else            R4D_ARWI_PLP(1);
#undef R4D_ARWI_PLP
#undef R4D_ARWI_PLS
#undef R4D_ARWI_PL
    if (emit_rc != RAD_OK) return -4;
    return hipGetLastError() == hipSuccess ? 0 : -4;
}
