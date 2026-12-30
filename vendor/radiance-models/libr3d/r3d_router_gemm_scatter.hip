/* r3d_router_gemm_scatter.hip -- router_gemm_topk_scatter as ONE launch.
 *
 *   logits[M,N] = a[M,K] @ b[N,K]^T      (the router, N = n_expert)
 *   gate[M]     = a[M,K] @ gate_b[K]^T   (the shared expert's gate, when the pair is present)
 *   then router_topk_scatter over the logits
 *
 * The three steps are the three rows the composition (r3d_rad_router_gemm_topk_scatter_composed,
 * r3d_moe_router_topk_bf16.hip) launches, fused into one block-wide pipeline so a routed layer is
 * one dispatch instead of three to eight:
 *
 *   - the GEMM phase is r3d_gemm_bf16_nt_m16.hip's gemm_m16_kernel, unchanged in arithmetic: one
 *     output element a lane, f16-widened weights, dot4_f16x4, ascending k, A staged in LDS. The
 *     split law is that row's pick_sk(K, 16) applied per GEMM (the router at N = n_expert, the gate
 *     at N = 1 -- K is the same so the split is too, but each GEMM computes its own, as the two
 *     launches it replaces do). With sk > 1 a block writes an f32 partial to
 *     scratch[((split*M + m)*N + n)]; with sk == 1 it narrows once into the output, as the
 *     SPLIT=false launch does. The gate's partials live after the router's plane, sk*M*N floats in.
 *   - the arrival counter names the last block (atomicAdd after a __threadfence, ACQ_REL); it
 *     reduces each output ascending over the splits and narrows once (gemm_split_reduce's law),
 *     writes the logits (and the gate), then runs the selection and the sort. The selection is
 *     r3d_router_topk_bf16.hip's r3d_router_topk_row, one wave a row; the sort is
 *     r3d_moe_scatter.hip's scatter_small_place, exactly scatter_small_kernel's small form.
 *
 * Byte-identical to the composition by construction; the selftest compares the two by value.
 *
 * gfx1102 notes: the block-wide barriers (R3D_BARRIER in the row function, the sort's own) require
 * every wave to execute the same number of rounds, so the selection's early-out freezes its state
 * instead of breaking out of the loop, and rows past M run with a clamped row index and drop their
 * stores. No DPP inside a loop body; every wave reduction here is an LDS pass.
 *
 * The GEMM phase, the top-k row and the sort are libhalo's structure (halo_router_gemm_scatter.hip)
 * with libr3d's arithmetic, which is the contract: the composition is the oracle.
 */
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "r3d.h"
#include "r3d_args.h"
#include "r3d_common.h"
#include "r3d_launch.h"

#define R3D_BARRIER() do { __syncthreads(); asm volatile("" ::: "memory"); } while (0)

namespace {
constexpr int kW = 32;

/* (order-preserving value, ~id); 0 = absent or NaN. The key's high half is the logit's bits with
 * the sign folded (so larger logit -> larger key) and the low half is the complemented id, so a
 * tie goes to the lower id. */
__device__ __forceinline__ uint32_t topk_key(uint16_t raw, uint32_t e, bool ok) {
    const bool nan = ((raw & 0x7F80u) == 0x7F80u) && (raw & 0x7Fu);
    const uint16_t u = (raw == 0x8000u) ? (uint16_t)0u : raw;   // -0.0 folds to +0.0
    const uint16_t k = (u & 0x8000u) ? (uint16_t)~u : (uint16_t)(u | 0x8000u);
    return nan ? 0u : (((uint32_t)k << 16) | (~e & 0xFFFFu));
}
__device__ __forceinline__ uint16_t topk_key_raw(uint32_t key) {
    const uint32_t k = key >> 16;
    return (uint16_t)((k & 0x8000u) ? (k & 0x7FFFu) : ~k);
}

/* One row, one wave (the block is a single wave). `wmin` holds 32 slots per round: round 0 the
 * max, round 1 the sum, rounds 2..(1+top_k) the per-round minimums. A separate slot per round so
 * the loop never reuses one (gfx1102). */
template <int MAXOWN>
__device__ __forceinline__ void r3d_router_topk_row(
    const unsigned short* __restrict__ lg, int32_t* __restrict__ ids,
    unsigned short* __restrict__ w, uint32_t m, uint32_t n_expert, uint32_t top_k,
    uint32_t lg_ld, int norm, uint32_t lane, __shared__ uint32_t* wmin, bool keep)
{
    const unsigned short* row = lg + (size_t)m * lg_ld;

    uint16_t raw[MAXOWN];
#pragma unroll
    for (int i = 0; i < MAXOWN; ++i) {
        const uint32_t e = lane + i * kW;
        raw[i] = row[e < n_expert ? e : 0u];
    }
    float v[MAXOWN];
    uint32_t key[MAXOWN];
#pragma unroll
    for (int i = 0; i < MAXOWN; ++i) {
        const uint32_t e = lane + i * kW;
        const bool ok = e < n_expert;
        v[i] = ok ? bf16_to_f32(raw[i]) : -INFINITY;
        key[i] = topk_key(raw[i], e, ok) & (0u - (uint32_t)ok);
    }

    float mx = -INFINITY;
#pragma unroll
    for (int i = 0; i < MAXOWN; ++i) mx = fmaxf(mx, v[i]);

    // Wave max through LDS (round 0).
    wmin[lane] = __builtin_bit_cast(uint32_t, mx);
    R3D_BARRIER();
#pragma unroll
    for (int i = 0; i < kW; ++i)
        mx = fmaxf(mx, __builtin_bit_cast(float, wmin[i]));

    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < MAXOWN; ++i) sum += __expf(v[i] - mx);
    // Wave sum through LDS (round 1).
    wmin[kW + lane] = __builtin_bit_cast(uint32_t, sum);
    R3D_BARRIER();
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < kW; ++i) s += __builtin_bit_cast(float, wmin[kW + i]);
    sum = s;
    const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;

    uint32_t P = 0xFFFFFFFFu, mykey = 0u, nsel = 0;
    bool done = false;
    for (uint32_t r = 0; r < top_k; ++r) {
        uint32_t d = 0xFFFFFFFFu;
#pragma unroll
        for (int i = 0; i < MAXOWN; ++i) {
            const uint32_t t = P - key[i];
            d = d < t ? d : t;
        }
        // Wave minimum through LDS, round (2 + r): a fresh slot each round.
        const uint32_t base = (2 + r) * kW;
        wmin[base + lane] = d;
        R3D_BARRIER();
        uint32_t mn = 0xFFFFFFFFu;
#pragma unroll
        for (int i = 0; i < kW; ++i) mn = mn < wmin[base + i] ? mn : wmin[base + i];
        const uint32_t best = P - mn;
        /* Exhausted (a NaN logit or an absent slot): freeze the state instead of breaking -- the
         * barrier above is block-wide, so every wave must run the same rounds. */
        done = done || ((best & 0xFFFFu) == 0u);
        if (!done) {
            if (lane == r) mykey = best;
            P = best - 1u;
            ++nsel;
        }
    }
    const float p = __expf(bf16_to_f32(topk_key_raw(mykey)) - mx) * inv;
    const uint16_t pb = f32_to_bf16(p);
    float wsum = 0.0f;
    for (uint32_t r = 0; r < nsel; ++r)
        wsum += __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, p),
                                                                    (int)r));
    if (keep && lane < nsel) {
        ids[(size_t)m * top_k + lane] = (int32_t)(~mykey & 0xFFFFu);
        w[(size_t)m * top_k + lane] =
            (norm && wsum > 0.0f) ? f32_to_bf16(bf16_to_f32(pb) * (1.0f / wsum)) : pb;
    }
}

constexpr int kBlockThreads = 256;           // eight waves, the default
constexpr int kWaves        = kBlockThreads / kWave;
constexpr int kKTile        = 128;           // k covered by one staged tile of a
constexpr int kAPitch       = kKTile / 2 + 4;   // dwords per staged row of a
constexpr int kMTMax        = 16;            // the band's upper bound

/* The split rule, shared by the launcher, the shim and the row's gemm_tune_valid. `kUnit` is the
 * k one lane step consumes (eight elements, four f16 pairs); a slice must be whole steps, so a
 * split is legal when K divides by sk * kUnit. The ladder is the row's `sk` axis descending; its
 * top is the split the scratch hook sizes the arena for. */
constexpr int kUnit = 8;
inline int pick_sk(long long K, int maxsk)
{
    static const int kLadder[] = { 16, 8, 4, 2, 1 };
    for (int s : kLadder)
        if (s <= maxsk && K % ((long long)s * kUnit) == 0) return s;
    return 1;
}

/* A 16-byte weight read. NT true is the address-space-1 form (global_load_b128, no cache modifier,
 * no swizzle); NT false goes through the generic pointer (flat_load_dwordx4). See the header. */
template <bool NT>
__device__ __forceinline__ r3d_u32x4 ldw(const uint16_t* p)
{
    if constexpr (NT) return *(const __attribute__((address_space(1))) r3d_u32x4*)p;
    else return __builtin_bit_cast(r3d_u32x4, *(const uint4*)p);
}

__device__ __forceinline__ r3d_u32x4 lds_a(const uint32_t* p)
{
    return *(const r3d_u32x4*)p;
}

/* y[M,N] = a[M,K] @ b[N,K]^T, one output element per lane.
 *
 * `kslab` is the k range split `split` owns -- the split index the kernel used to read from
 * blockIdx.y, passed in so the same body can be the gate's column block. With sk = 1 the phase
 * narrows once into Y; with sk > 1 each split writes an f32 partial into a dense [sk][M][N] plane,
 * and the last-arriving block adds them. `s_a` is the caller's staging buffer (the fused kernel
 * unions it with the selection's and the sort's LDS). */
template <int MT, bool NT>
__device__ __forceinline__ void rg_gemm_phase(
    const uint16_t* __restrict__ A, const uint16_t* __restrict__ B,
    uint16_t* __restrict__ Y, float* __restrict__ Part,
    int M, int N, int K, int a_ld, int y_ld, int w_ld, int kslab, int split, int cblk,
    uint32_t* s_a)
{
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & (kWave - 1);
    const uint32_t wave = tid / kWave;
    const uint32_t waves = blockDim.x / kWave;
    constexpr uint32_t kNT = kWave / MT;              // weight rows a wave covers

    const uint32_t n0  = ((uint32_t)cblk * waves + wave) * kNT + lane / MT;
    const uint32_t m   = lane & (MT - 1);
    const int n_real = (int)(n0 < (uint32_t)N ? n0 : (uint32_t)(N - 1));
    const int m_real = (int)(m < (uint32_t)M ? m : (uint32_t)(M - 1));

    const int kbeg = split * kslab;
    const int kend = kbeg + kslab < K ? kbeg + kslab : K;

    const uint16_t* w = B + (size_t)n_real * w_ld;
    float acc = 0.0f;

    for (int kt = kbeg; kt < kend; kt += kKTile) {
        const int kl = std::min(kKTile, kend - kt);

        /* Stage: eight elements per unit, MT * (kl/8) units. A row past M re-reads the last real
         * row, whose products the store drops. */
        const int nu = (kl + 7) / 8;
        /* Stride by blockDim.x, not 256: the wv axis launches one, two, four or eight waves, and a
         * fixed stride would leave part of the tile unstaged (wv = 1 would stage 32 of MT*16
         * units). */
        for (int i = (int)tid; i < MT * nu; i += (int)blockDim.x) {
            const int r = i / nu, c = (i % nu) * 8;
            const int rr = r < M ? r : M - 1;
            const uint16_t* src = A + (size_t)rr * a_ld + kt + c;
            uint32_t* dst = s_a + (size_t)r * kAPitch + c / 2;
            if (c + 8 <= kl) {
                const r3d_u32x4 q = *(const __attribute__((address_space(1))) r3d_u32x4*)src;
                *(r3d_u32x4*)dst = r3d_u32x4{
                    bf16x2_to_f16x2(q.x), bf16x2_to_f16x2(q.y),
                    bf16x2_to_f16x2(q.z), bf16x2_to_f16x2(q.w) };
            } else {
                uint32_t p[4] = { 0, 0, 0, 0 };
                for (int e = 0; e < kl - c; e += 2) {
                    const uint32_t lo = ldg_u16(src + e);
                    const uint32_t hi = (e + 1 < kl) ? ldg_u16(src + e + 1) : 0u;
                    p[e / 2] = bf16x2_to_f16x2(lo | (hi << 16));
                }
                for (int e = 0; e < (kl - c + 1) / 2; ++e) dst[e] = p[e];
            }
        }
        group_barrier();

        const uint32_t* ap = s_a + (size_t)m * kAPitch;
        const int kf = kl & ~7;
        for (int k = 0; k < kf; k += 8) {
            const r3d_u32x4 aw = lds_a(ap + k / 2);
            const r3d_u32x4 b16 = ldw<NT>(w + kt + k);
            /* The weight must be widened: dot2's operands are f16, and a bf16 bit pattern read as
             * f16 is a different number (bf16 1.0, 0x3F80, reads as 1.875; magnitudes >= 2^16
             * become infinities). Four v_cvt_pk_rtz_f16_f32_e32 per eight values, each with two
             * VALU of unpack, so the widening costs one ALU slot per dot2 product; RDNA3 pairs
             * some of the dots as v_dual_dot2acc_f32_f16 alongside the converts. */
            const r3d_u32x4 bw = r3d_u32x4{ bf16x2_to_f16x2(b16.x), bf16x2_to_f16x2(b16.y),
                                            bf16x2_to_f16x2(b16.z), bf16x2_to_f16x2(b16.w) };
            acc = dot4_f16x4(aw.x, aw.y, bw.x, bw.y, acc);
            acc = dot4_f16x4(aw.z, aw.w, bw.z, bw.w, acc);
        }
        /* The elements past the last whole step of eight, ascending. The launcher's
         * K % (sk * 8) == 0 rule leaves none, so this loop does not run. */
        for (int k = kf; k < kl; ++k)
            acc = acc + bf16_to_f32((uint16_t)ldg_u16(A + (size_t)m_real * a_ld + kt + k))
                      * bf16_to_f32((uint16_t)ldg_u16(w + kt + k));
        group_barrier();                      // the next tile's stage must not race these reads
    }

    const bool keep = (n0 < (uint32_t)N) && (m < (uint32_t)M);
    if (!keep) return;
    if (Part) {
        /* Partial plane [sk][M][N], split-major: the reducer reads sk values M*N apart. */
        Part[((size_t)split * M + m) * N + n0] = acc;
    } else {
        Y[(size_t)m * y_ld + n0] = f32_to_bf16(acc);   // narrowed once, here
    }
}

constexpr uint32_t kSortWave = 32;
constexpr uint32_t kMaxExpert = 512;
constexpr uint32_t kMaxProtect = 8;
constexpr uint32_t kScatterSmall = 1024;
constexpr uint32_t kScatWaves = 8;   // 256 threads

struct Protect {
    uint32_t n;
    uint16_t e[kMaxProtect];
};

/* Local expert `e`'s place in the sort: the protected ones last, the rest closed up in order. */
__device__ __forceinline__ int32_t sort_place(int32_t e, uint32_t n_local, const Protect& p) {
    int32_t below = 0;
    for (uint32_t j = 0; j < p.n; ++j) {
        if ((int32_t)p.e[j] == e) return (int32_t)(n_local - p.n + j);
        below += (int32_t)p.e[j] < e;
    }
    return e - below;
}

template <uint32_t NW>
struct ScatterLds {
    static constexpr uint32_t kTiles = (kMaxExpert + NW * kSortWave - 1) / (NW * kSortWave);
    int32_t e[kScatterSmall];
    int32_t tk[kScatterSmall];
    int32_t run[kScatterSmall];
    int32_t cnt[kMaxExpert + 1];
    int32_t off[kMaxExpert + 1];
    int32_t wt[kTiles][NW];
    int32_t scan[NW * kSortWave];   // the LDS inclusive-scan scratch (gfx1102: no DPP here)
};

/* The sort, from a filled slot list on: histogram, offsets and counts, placement. The caller has
 * written sl.e[0,T) and zeroed sl.cnt[0,n_expert), followed by a barrier. */
template <uint32_t NW, bool INV = false>
__device__ __forceinline__ void scatter_small_place(
    int32_t* __restrict__ sorted, int32_t* __restrict__ off, int32_t* __restrict__ cnt,
    uint32_t T, uint32_t n_expert, ScatterLds<NW>& sl, int32_t* __restrict__ inv) {
    const uint32_t tid = threadIdx.x, lane = tid % kSortWave, wave = tid / kSortWave;

    for (uint32_t i = tid; i < T; i += blockDim.x) {
        const int32_t e = sl.e[i];
        if (e >= 0) sl.tk[i] = atomicAdd(&sl.cnt[e], 1);
    }
    R3D_BARRIER();

    int32_t carry = 0;
    for (uint32_t b = 0, t = 0; b < n_expert; b += NW * kSortWave, ++t) {
        const uint32_t e = b + tid;
        const int32_t v = (e < n_expert) ? sl.cnt[e] : 0;
        // Inclusive wave scan through LDS (a DPP row-shift miscompiles on gfx1102).
        sl.scan[wave * kSortWave + lane] = v;
        R3D_BARRIER();
        int32_t x = 0;
        for (int i = 0; i <= (int)lane; ++i) x += sl.scan[wave * kSortWave + i];
        if (lane == kSortWave - 1) sl.wt[t][wave] = x;
        R3D_BARRIER();
        int32_t below = 0, tot = 0;
#pragma unroll
        for (uint32_t k = 0; k < NW; ++k) {
            const int32_t c = sl.wt[t][k];
            below += (k < wave) ? c : 0;
            tot += c;
        }
        if (e < n_expert) {
            const int32_t o = carry + below + x - v;   // inclusive -> exclusive
            sl.off[e] = o;
            off[e] = o;
            cnt[e] = v;
        }
        carry += tot;
    }
    if (tid == 0) off[n_expert] = carry;
    R3D_BARRIER();

    for (uint32_t i = (uint32_t)carry + tid; i < T; i += blockDim.x) sorted[i] = -1;
    for (uint32_t i = tid; i < T; i += blockDim.x) {
        const int32_t e = sl.e[i];
        if (e >= 0) sl.run[sl.off[e] + sl.tk[i]] = (int32_t)i;
    }
    R3D_BARRIER();
    for (uint32_t i = tid; i < T; i += blockDim.x) {
        const int32_t e = sl.e[i];
        if (e < 0) {
            if (INV) inv[i] = -1;
            continue;
        }
        const int32_t o = sl.off[e], n = sl.cnt[e];
        int32_t rank = 0;
        for (int32_t k = 0; k < n; ++k) rank += sl.run[o + k] < (int32_t)i;
        sorted[o + rank] = (int32_t)i;
        if (INV) inv[i] = o + rank;
    }
}
/* =================================================================== the fused kernel
 *
 * One launch for the whole op. blockIdx.y is the split (as gemm_m16_kernel's), blockIdx.x < nrb
 * covers the router's columns (a wave a column group, as that kernel's grid), and blockIdx.x ==
 * nrb is the shared expert's gate GEMM (N = 1) when `gate` is present. Every block stages its
 * GEMM, stores, fences, and adds to the instance's counter; the block that completes the count
 * reduces the partials (ascending split, one narrowing -- gemm_split_reduce's law), runs the
 * selection (a wave a row) and the counting sort, then zeroes the counter for the next launch.
 *
 * LDS: the GEMM's staged A tile, the selection's per-wave `wmin` and the sort's ScatterLds are
 * never live together, but they are separate declarations (57 KiB in all, under the 64 KiB a
 * workgroup has), so no union is needed.
 */
template <int MT, int MAXOWN>
__global__ __launch_bounds__(kBlockThreads) R3D_WAVES(kWaves) void rg_kernel(
    const uint16_t* __restrict__ A, const uint16_t* __restrict__ B,
    const uint16_t* __restrict__ GB, uint16_t* __restrict__ lg, uint16_t* __restrict__ gate,
    float* __restrict__ Part, int32_t* __restrict__ ids, uint16_t* __restrict__ w,
    int32_t* __restrict__ sorted, int32_t* __restrict__ off, int32_t* __restrict__ cnt,
    uint32_t* __restrict__ ctr, int M, int N, int K, int n_local, int top_k, int norm,
    int32_t base, int sk, int nrb, Protect prot)
{
    __shared__ uint32_t s_gemm[kMTMax * kAPitch];
    __shared__ uint32_t s_wmin[kWaves * kW * (2 + kW)];
    __shared__ ScatterLds<kScatWaves> s_sl;
    __shared__ uint32_t s_arrived;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid / kWave, lane = tid & (kWave - 1);
    const bool gb = (int)blockIdx.x == nrb;      /* the shared expert's one-column gate */
    const int mn = M * N;                        /* the router's partial plane, floats a split */
    const int kslab = K / sk;
    const int split = (int)blockIdx.y;

    if (gb)
        rg_gemm_phase<MT, true>(A, GB, gate, Part ? Part + (size_t)sk * mn : nullptr, M, 1, K, K,
                                1, K, kslab, split, 0, s_gemm);
    else
        rg_gemm_phase<MT, true>(A, B, lg, Part, M, N, K, K, N, K, kslab, split,
                                (int)blockIdx.x, s_gemm);

    /* ---- arrival: every store is visible device-wide before the count is published; the block
     * that completes it owns the reduction, the selection and the sort. ACQ_REL on the counter plus
     * the fence gives the last block the other blocks' partials (the reads below are relaxed
     * atomics, so no stale L0 line). */
    __threadfence();
    __syncthreads();
    if (tid == 0)
        s_arrived = __hip_atomic_fetch_add(ctr, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    if (s_arrived + 1u != gridDim.x * gridDim.y) return;
    if (tid == 0) __hip_atomic_store(ctr, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __threadfence();

    /* ---- the reduction: v = ((p0 + p1) + ...) ascending, one narrowing (gemm_split_reduce). */
    if (Part) {
        for (int i = (int)tid; i < mn; i += (int)blockDim.x) {
            float v = __builtin_bit_cast(
                float, __atomic_load_n((const uint32_t*)(Part + i), __ATOMIC_RELAXED));
            for (int q = 1; q < sk; ++q)
                v = v + __builtin_bit_cast(
                            float, __atomic_load_n((const uint32_t*)(Part + (size_t)q * mn + i),
                                                   __ATOMIC_RELAXED));
            lg[i] = f32_to_bf16(v);
        }
        if (gate) {
            const float* gp = Part + (size_t)sk * mn;
            for (int i = (int)tid; i < M; i += (int)blockDim.x) {
                float v = __builtin_bit_cast(
                    float, __atomic_load_n((const uint32_t*)(gp + i), __ATOMIC_RELAXED));
                for (int q = 1; q < sk; ++q)
                    v = v + __builtin_bit_cast(float,
                                               __atomic_load_n((const uint32_t*)(gp +
                                                                                 (size_t)q * M + i),
                                                               __ATOMIC_RELAXED));
                gate[i] = f32_to_bf16(v);
            }
        }
    }
    R3D_BARRIER();

    /* ---- the selection: one wave a row, the rows in wave-sized rounds. Every wave runs every
     * round (the row function's barrier is block-wide); a wave whose row is past M clamps its read
     * to row 0 and drops its stores. */
    for (uint32_t e = tid; e < (uint32_t)n_local; e += kBlockThreads) s_sl.cnt[e] = 0;
    for (int m0 = 0; m0 < M; m0 += kWaves) {
        const int m = m0 + (int)wave;
        const bool keep = m < M;
        r3d_router_topk_row<MAXOWN>(lg, ids, w, (uint32_t)(keep ? m : 0), (uint32_t)N,
                                    (uint32_t)top_k, (uint32_t)N, norm, lane,
                                    s_wmin + (size_t)wave * kW * (2 + kW), keep);
    }
    R3D_BARRIER();

    /* ---- the sort: scatter_small_kernel's small form, from the ids the selection just wrote. */
    const uint32_t T = (uint32_t)M * (uint32_t)top_k;
    for (uint32_t i = tid; i < T; i += kBlockThreads) {
        const int32_t e = ids[i] - base;
        s_sl.e[i] = (e >= 0 && e < (int32_t)n_local) ? sort_place(e, (uint32_t)n_local, prot) : -1;
    }
    R3D_BARRIER();
    scatter_small_place<kScatWaves>(sorted, off, cnt, T, (uint32_t)n_local, s_sl, nullptr);
}

/* protect: a comma list of local expert indices, strictly ascending, at most kMaxProtect -- the
 * scatter row's parser. */
static int rg_protect(const RadArgs* a, long long n_local, Protect* prot) {
    const char* str = r3d_gets(a, "protect");
    if (!str) return RAD_OK;
    const char* p = str;
    long long prev = -1;
    while (*p) {
        char* end = nullptr;
        const long long v = std::strtoll(p, &end, 10);
        if (end == p || v <= prev || v >= n_local || prot->n >= kMaxProtect) return RAD_E_SHAPE;
        prot->e[prot->n++] = (uint16_t)v;
        prev = v;
        p = end;
        if (*p == ',') ++p;
        else if (*p) return RAD_E_SHAPE;
    }
    return RAD_OK;
}

}  // namespace

/* ============================================================== the instance's counter
 *
 * One zeroed uint32 (on its own cache line: every block of every launch writes it) per resolved
 * instance. Zeroed once, here, and synchronized -- under HIP's own runtime a memset on the null
 * stream is not ordered against the stream a launch runs on -- then the last block of each launch
 * resets it, so one counter serves launch after launch on one stream. Per instance, not shared, so
 * concurrent layers never collide.
 */
extern "C" int r3d_router_gemm_init(const RadParam* p, int n, int rank, int world, void** out) {
    (void)p; (void)n; (void)rank; (void)world;
    if (!out) return RAD_E_INVAL;
    *out = nullptr;
    uint32_t* ctr = nullptr;
    if (hipMalloc((void**)&ctr, 64) != hipSuccess) return RAD_E_NOMEM;
    if (hipMemset(ctr, 0, 64) != hipSuccess || hipDeviceSynchronize() != hipSuccess) {
        (void)hipFree(ctr);
        return RAD_E_DEVICE;
    }
    *out = ctr;
    return RAD_OK;
}

extern "C" void r3d_router_gemm_fini(void* p) {
    if (p) (void)hipFree(p);
}

/* router_gemm_topk_scatter, fused: the operands are the composition's, in its order --
 * 0 a [M,K] bf16, 1 b [n_expert,K] bf16 (a weight), 2 gate_b [K] bf16 (optional), 3 logits
 * [M,n_expert] bf16 out, 4 expert_ids [M*top_k] i32 out, 5 expert_w [M*top_k] bf16 out,
 * 6 sorted_tok [M*top_k] i32 out, 7 expert_offset [n_local+1] i32 out, 8 expert_count [n_local]
 * i32 out, 9 gate [M] bf16 out (present iff gate_b is). */
extern "C" int r3d_rad_router_gemm_topk_scatter(const RadArgs* a, RadStream s) {
    if (!a || !a->t || a->n_t < 9) return R3D_NO(RAD_E_INVAL);
    const RadTensor* A   = r3d_opt(a, 0), *B   = r3d_opt(a, 1), *GB = r3d_opt(a, 2),
                   *L   = r3d_opt(a, 3), *I   = r3d_opt(a, 4), *W  = r3d_opt(a, 5),
                   *ST  = r3d_opt(a, 6), *OFF = r3d_opt(a, 7), *CNT = r3d_opt(a, 8),
                   *G   = r3d_opt(a, 9);
    const bool gate_b = r3d_has(GB), gate = r3d_has(G);
    if (gate_b != gate) return R3D_NO(RAD_E_INVAL);
    if (!r3d_p(A) || !r3d_wp(B) || !r3d_p(L) || !r3d_wp(I) || !r3d_wp(W) || !r3d_wp(ST) ||
        !r3d_wp(OFF) || !r3d_wp(CNT))
        return R3D_NO(RAD_E_INVAL);
    if (gate && (!r3d_wp(GB) || !r3d_wp(G))) return R3D_NO(RAD_E_INVAL);

    const long long ne = r3d_geti_or(a, "n_expert", 0), nl = r3d_geti_or(a, "n_local", ne),
                    tk = r3d_geti_or(a, "top_k", 0), K = r3d_geti_or(a, "K", 0);
    const long long Mp = r3d_geti_or(a, "M", 0);
    const int norm = (int)r3d_geti_or(a, "norm", 0);
    const int32_t base = (int32_t)r3d_geti_or(a, "expert_base", 0);
    if (ne <= 0 || ne > (long long)kMaxExpert || tk <= 0 || tk > ne || tk > (long long)kW ||
        nl <= 0 || nl > ne || K <= 0 || base < 0)
        return R3D_NO(RAD_E_SHAPE);

    /* M is the logits' row count (the composition's GEMM reads it from the output), bounded by the
     * declared band parameter when given. */
    const long long nel = r3d_numel(L);
    if (nel < ne || nel % ne) return R3D_NO(RAD_E_SHAPE);
    const long long M = nel / ne;
    if (M < 1 || M > (long long)kMTMax || (Mp > 0 && M > Mp)) return R3D_NO(RAD_E_SHAPE);
    const long long T = M * tk;
    if (T > (long long)kScatterSmall) return R3D_NO(RAD_E_SHAPE);
    if (K % kUnit) return R3D_NO(RAD_E_SHAPE);         /* the GEMM's lane step of eight */

    if (A->dtype != RAD_BF16 || B->dtype != RAD_BF16 || L->dtype != RAD_BF16 ||
        W->dtype != RAD_BF16)
        return R3D_NO(RAD_E_DTYPE);
    if (I->dtype != RAD_I32 || ST->dtype != RAD_I32 || OFF->dtype != RAD_I32 ||
        CNT->dtype != RAD_I32)
        return R3D_NO(RAD_E_DTYPE);
    if (gate && (GB->dtype != RAD_BF16 || G->dtype != RAD_BF16)) return R3D_NO(RAD_E_DTYPE);

    /* gemm_nt takes a dense `a` (its row pitch is K), a dense weight and a dense output; the
     * selection and the sort index flat planes. */
    if (!r3d_contig(A) || !r3d_contig(B) || !r3d_contig(L) || !r3d_contig(I) || !r3d_contig(W) ||
        !r3d_contig(ST) || !r3d_contig(OFF) || !r3d_contig(CNT))
        return R3D_NO(RAD_E_STRIDE);
    if (gate && (!r3d_contig(GB) || !r3d_contig(G))) return R3D_NO(RAD_E_STRIDE);

    if (r3d_numel(A) < M * K || r3d_numel(B) < ne * K) return R3D_NO(RAD_E_SHAPE);
    if (gate && (r3d_numel(GB) < K || r3d_numel(G) < M)) return R3D_NO(RAD_E_SHAPE);
    if (r3d_numel(I) < T || r3d_numel(W) < T || r3d_numel(ST) < T) return R3D_NO(RAD_E_SHAPE);
    if (r3d_numel(OFF) < nl + 1 || r3d_numel(CNT) < nl) return R3D_NO(RAD_E_SHAPE);
    if (!r3d_aligned(A->data, 16) || !r3d_aligned(B->data, 16) ||
        (gate && !r3d_aligned(GB->data, 16)))
        return R3D_NO(RAD_E_ALIGN);

    Protect prot;
    std::memset(&prot, 0, sizeof(prot));
    const int prc = rg_protect(a, nl, &prot);
    if (prc != RAD_OK) return R3D_NO(prc);

    /* The split law, per GEMM: the router asks with its N, the gate with N = 1. K decides, so the
     * two agree; the gate's partials follow the router's plane (sk * M * N floats in). */
    const int skr = pick_sk(K, 16);
    const int need_floats = skr > 1 ? skr * (int)(M * ne) + (gate ? skr * (int)M : 0) : 0;
    if (need_floats > 0 &&
        (!a->scratch || a->scratch_bytes < (int64_t)need_floats * 4))
        return R3D_NO(RAD_E_SCRATCH);

    uint32_t* const ctr = (uint32_t*)a->instance;
    if (!ctr) return R3D_NO(RAD_E_STATE);

    const int mt = M <= 1 ? 1 : M <= 2 ? 2 : M <= 4 ? 4 : M <= 8 ? 8 : kMTMax;
    const int cols = kWaves * (kWave / mt);             /* columns a block covers (a wave a group) */
    const int nrb = (int)((ne + cols - 1) / cols);
    const dim3 grid((unsigned)(nrb + (gate ? 1 : 0)), (unsigned)skr);
    const dim3 blk(kBlockThreads);

    const uint16_t* const Ap = (const uint16_t*)r3d_p(A);
    const uint16_t* const Bp = (const uint16_t*)r3d_p(B);
    const uint16_t* const GBp = gate ? (const uint16_t*)r3d_p(GB) : nullptr;
    uint16_t* const lgp = (uint16_t*)r3d_wp(L);
    uint16_t* const gp = gate ? (uint16_t*)r3d_wp(G) : nullptr;
    float* const Partp = need_floats > 0 ? (float*)a->scratch : nullptr;
    int32_t* const idp = (int32_t*)r3d_wp(I);
    uint16_t* const wp = (uint16_t*)r3d_wp(W);
    int32_t* const stp = (int32_t*)r3d_wp(ST);
    int32_t* const offp = (int32_t*)r3d_wp(OFF);
    int32_t* const cntp = (int32_t*)r3d_wp(CNT);

#define R3D_RG(MTV, OWN)                                                                    \
    R3D_KLAUNCH(R3D_KNAME((rg_kernel<MTV, OWN>)), grid, blk, (hipStream_t)s, Ap, Bp, GBp,   \
                lgp, gp, Partp, idp, wp, stp, offp, cntp, ctr, (int)M, (int)ne, (int)K,     \
                (int)nl, (int)tk, norm, base, skr, nrb, prot)
    if (ne <= (long long)8 * kW) {
        switch (mt) {
            case 1:  R3D_RG(1, 8);  break;
            case 2:  R3D_RG(2, 8);  break;
            case 4:  R3D_RG(4, 8);  break;
            case 8:  R3D_RG(8, 8);  break;
            default: R3D_RG(16, 8); break;
        }
    } else {
        switch (mt) {
            case 1:  R3D_RG(1, 16);  break;
            case 2:  R3D_RG(2, 16);  break;
            case 4:  R3D_RG(4, 16);  break;
            case 8:  R3D_RG(8, 16);  break;
            default: R3D_RG(16, 16); break;
        }
    }
#undef R3D_RG
    return hipGetLastError() == hipSuccess ? RAD_OK : R3D_NO(RAD_E_DEVICE);
}
