/* gen_router.hip -- hardware-neutral MoE router selection & single-workgroup scatter kernels:
 * router_sigmoid_topk, router_sigmoid_group_topk, router_ernie_topk, router_sigmoid_topk_scatter,
 * router_topk (bf16), router_topk_scatter (bf16).
 * Uses portable __shfl / __shfl_xor / gen_wave_prefix_u32 (works on gfx9/gfx11/gfx12). */
#include "gen_common.h"
#include "gen_chain.h"
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace {

constexpr uint32_t kWave = 32;
constexpr uint32_t kMaxExpert = 512;
constexpr uint32_t kMaxProtect = 8;
constexpr uint32_t kScatterSmall = 1024;

struct Protect {
    uint32_t n;
    uint16_t e[kMaxProtect];
};

__device__ __forceinline__ int32_t sort_place(int32_t e, uint32_t n_local, const Protect& p) {
    if (p.n == 0) return e;
    int32_t below = 0;
#pragma unroll
    for (uint32_t j = 0; j < kMaxProtect; ++j) {
        if (j < p.n) {
            if ((int32_t)p.e[j] == e) return (int32_t)(n_local - p.n + j);
            below += (int32_t)p.e[j] < e;
        }
    }
    return e - below;
}

inline int protect_of(const RadArgs* a, long long n_local, Protect* p) {
    *p = Protect{};
    const char* s = gen_gets(a, "protect");
    if (!s) return RAD_OK;
    long long prev = -1;
    while (*s) {
        char* end = nullptr;
        const long long v = std::strtoll(s, &end, 10);
        if (end == s || v <= prev || v >= n_local || p->n >= kMaxProtect)
            return GEN_NO(RAD_E_SHAPE);
        p->e[p->n++] = (uint16_t)v;
        prev = v;
        s = end;
        if (*s == ',') ++s;
        else if (*s) return GEN_NO(RAD_E_SHAPE);
    }
    return RAD_OK;
}

template <uint32_t NW>
struct ScatterLds {
    static constexpr uint32_t kTiles = (kMaxExpert + NW * kWave - 1) / (NW * kWave);
    int32_t e[kScatterSmall];
    int32_t tk[kScatterSmall];
    int32_t run[kScatterSmall];
    int32_t cnt[kMaxExpert + 1];
    int32_t off[kMaxExpert + 1];
    int32_t wt[kTiles][NW];
};

template <uint32_t NW, bool INV = false>
__device__ __forceinline__ void scatter_small_place(
    int32_t* __restrict__ sorted, int32_t* __restrict__ off, int32_t* __restrict__ cnt,
    uint32_t T, uint32_t n_expert, ScatterLds<NW>& sl, int32_t* __restrict__ inv = nullptr) {
    const uint32_t tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;

    for (uint32_t i = tid; i < T; i += blockDim.x) {
        const int32_t e = sl.e[i];
        if (e >= 0) sl.tk[i] = atomicAdd(&sl.cnt[e], 1);
    }
    __syncthreads();

    int32_t carry = 0;
    for (uint32_t b = 0, t = 0; b < n_expert; b += NW * kWave, ++t) {
        const uint32_t e = b + tid;
        const int32_t  v = (e < n_expert) ? sl.cnt[e] : 0;
        const int32_t  x = (int32_t)gen_wave_prefix_u32((uint32_t)v, (int)lane);
        if (lane == kWave - 1) sl.wt[t][wave] = x;
        __syncthreads();
        int32_t below = 0, tot = 0;
#pragma unroll
        for (uint32_t k = 0; k < NW; ++k) {
            const int32_t c = sl.wt[t][k];
            below += (k < wave) ? c : 0;
            tot   += c;
        }
        if (e < n_expert) {
            const int32_t o = carry + below + x - v;
            sl.off[e] = o;
            off[e]    = o;
            cnt[e]    = v;
        }
        carry += tot;
    }
    if (tid == 0) off[n_expert] = carry;
    __syncthreads();

    for (uint32_t i = (uint32_t)carry + tid; i < T; i += blockDim.x) sorted[i] = -1;
    for (uint32_t i = tid; i < T; i += blockDim.x) {
        const int32_t e = sl.e[i];
        if (e >= 0) sl.run[sl.off[e] + sl.tk[i]] = (int32_t)i;
    }
    __syncthreads();
    for (uint32_t i = tid; i < T; i += blockDim.x) {
        const int32_t e = sl.e[i];
        if (e < 0) {
            if constexpr (INV) inv[i] = -1;
            continue;
        }
        const int32_t o = sl.off[e], n = sl.cnt[e];
        int32_t rank = 0;
        for (int32_t k = 0; k < n; ++k) rank += sl.run[o + k] < (int32_t)i;
        sorted[o + rank] = (int32_t)i;
        if constexpr (INV) inv[i] = o + rank;
    }
}

/* ---- sigmoid routing (f32 logits) ---- */

__device__ __forceinline__ unsigned long long router_rank_key(float rank, int e) {
    uint32_t u = __float_as_uint(rank);
    if (u == 0x80000000u) u = 0;
    const uint32_t k = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return rank == rank ? ((unsigned long long)k << 32) | (uint32_t)~e : 0ull;
}

__device__ __forceinline__ unsigned long long router_wave_max(unsigned long long b) {
    unsigned long long o;
    o = gen_xor_lane_u64<16>(b); b = b > o ? b : o;
    o = gen_xor_lane_u64<8>(b);  b = b > o ? b : o;
    o = gen_xor_lane_u64<4>(b);  b = b > o ? b : o;
    o = gen_xor_lane_u64<2>(b);  b = b > o ? b : o;
    o = gen_xor_lane_u64<1>(b);  b = b > o ? b : o;
    return b;
}

__device__ __forceinline__ uint32_t router_rank_u32(float rank) {
    if (rank != rank) return 0u;
    uint32_t u = __float_as_uint(rank);
    if (u == 0x80000000u) u = 0;
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ uint32_t router_wave_max_u32(uint32_t b) {
    uint32_t o;
    o = (uint32_t)__shfl_xor((int)b, 16, 32); b = b > o ? b : o;
    o = (uint32_t)__shfl_xor((int)b, 8, 32);  b = b > o ? b : o;
    o = (uint32_t)__shfl_xor((int)b, 4, 32);  b = b > o ? b : o;
    o = (uint32_t)__shfl_xor((int)b, 2, 32);  b = b > o ? b : o;
    o = (uint32_t)__shfl_xor((int)b, 1, 32);  b = b > o ? b : o;
    return b;
}

__device__ __forceinline__ uint32_t router_wave_min_u32(uint32_t b) {
    uint32_t o;
    o = (uint32_t)__shfl_xor((int)b, 16, 32); b = b < o ? b : o;
    o = (uint32_t)__shfl_xor((int)b, 8, 32);  b = b < o ? b : o;
    o = (uint32_t)__shfl_xor((int)b, 4, 32);  b = b < o ? b : o;
    o = (uint32_t)__shfl_xor((int)b, 2, 32);  b = b < o ? b : o;
    o = (uint32_t)__shfl_xor((int)b, 1, 32);  b = b < o ? b : o;
    return b;
}

template <int OWN>
__device__ __forceinline__ int router_sigmoid_row_bias(const float* logits, const float (&b)[OWN],
                                                       int* ids, float* weights, long lp, long ip,
                                                       long wp, int r, int ne, int k, int norm,
                                                       float factor, int lane, int logit_bias = 0) {
    float p[OWN];
    uint32_t rk[OWN];
#pragma unroll
    for (int i = 0; i < OWN; ++i) {
        const int e = lane + 32 * i, s = e < ne ? e : 0;
        const float lv = logits[(long)r * lp + s];
        p[i] = 1.0f / (1.0f + expf(-lv));
        rk[i] = e < ne ? router_rank_u32((logit_bias ? lv : p[i]) + b[i]) : 0u;
    }
    int mine_e = 0;
    for (int j = 0; j < k; ++j) {
        uint32_t lmax = 0u;
        int lidx = 0;
#pragma unroll
        for (int i = 0; i < OWN; ++i) {
            if (rk[i] > lmax) {
                lmax = rk[i];
                lidx = i;
            }
        }
        const uint32_t best = router_wave_max_u32(lmax);
        uint32_t win_e = 0u;
        if (best != 0u) {
            const uint32_t cand_e = (lmax == best) ? (uint32_t)(lane + 32 * lidx) : 0xFFFFFFFFu;
            win_e = router_wave_min_u32(cand_e);
            if ((win_e & 31u) == (uint32_t)lane) {
#pragma unroll
                for (int i = 0; i < OWN; ++i)
                    if (i == lidx) rk[i] = 0u;
            }
        }
        if (lane == j) mine_e = (int)win_e;
    }
    const int e = mine_e;
    float chosen = 0;
#pragma unroll
    for (int i = 0; i < OWN; ++i) {
        const float v = __shfl(p[i], e & 31, 32);
        if ((e >> 5) == i) chosen = v;
    }
    float total = 0;
    for (int j = 0; j < k; ++j) total += __shfl(chosen, j, 32);
    const float mult = norm ? factor / (total + 1e-20f) : factor;
    if (lane < k) {
        ids[(long)r * ip + lane] = e;
        weights[(long)r * wp + lane] = chosen * mult;
    }
    return e;
}

template <int OWN>
__device__ __forceinline__ int router_sigmoid_row(const float* logits, const float* bias, int* ids,
                                                  float* weights, long lp, long bp, long ip,
                                                  long wp, int r, int ne, int k, int norm,
                                                  float factor, int lane, int logit_bias = 0) {
    float b[OWN];
#pragma unroll
    for (int i = 0; i < OWN; ++i) {
        const int e = lane + 32 * i, s = e < ne ? e : 0;
        b[i] = bias[(long)s * bp];
    }
    return router_sigmoid_row_bias<OWN>(logits, b, ids, weights, lp, ip, wp, r, ne, k, norm, factor,
                                        lane, logit_bias);
}

template <int OWN>
__device__ __forceinline__ int router_sigmoid_group_row(
    const float* logits, const float* bias, int* ids, float* weights,
    long lp, long bp, long ip, long wp, int r, int ne, int k, int ng, int kg,
    int norm, float factor, int lane) {
    const int gs = ne / ng;
    float p[OWN], rank[OWN];
#pragma unroll
    for (int i = 0; i < OWN; ++i) {
        const int e = lane + 32 * i, s = e < ne ? e : 0;
        p[i] = 1.0f / (1.0f + expf(-logits[(long)r * lp + s]));
        rank[i] = e < ne ? p[i] + bias[(long)s * bp] : -INFINITY;
    }
    float group = -INFINITY;
    for (int g = 0; g < ng; ++g) {
        float t0 = -INFINITY, t1 = -INFINITY;
#pragma unroll
        for (int i = 0; i < OWN; ++i) {
            const int e = lane + 32 * i;
            if (e < ne && e / gs == g) {
                const float v = rank[i];
                if (v > t0) {
                    t1 = t0;
                    t0 = v;
                } else if (v > t1)
                    t1 = v;
            }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float o0 = __shfl_xor(t0, mask, 32), o1 = __shfl_xor(t1, mask, 32);
            const float hi = fmaxf(t0, o0), lo = fmaxf(fminf(t0, o0), fmaxf(t1, o1));
            t0 = hi;
            t1 = lo;
        }
        if (lane == g) group = t0 + t1;
    }
    const unsigned long long gkey =
        lane < ng && group > -INFINITY ? router_rank_key(group, lane) : 0ull;
    unsigned kept = 0;
    unsigned long long below = ~0ull;
    for (int j = 0; j < kg; ++j) {
        const unsigned long long best = router_wave_max(gkey < below ? gkey : 0ull);
        if (best) kept |= 1u << (int)~(uint32_t)best;
        below = best;
    }
    /* Compute rank keys on the fly from rank[OWN] + kept instead of holding a 64-bit key[OWN]
     * array in VGPRs so 512-expert (OWN=16) 1024-thread workgroups stay at zero spills. */
    unsigned long long mine = 0;
    below = ~0ull;
    for (int j = 0; j < k; ++j) {
        unsigned long long best = 0;
#pragma unroll
        for (int i = 0; i < OWN; ++i) {
            const int e = lane + 32 * i;
            const unsigned long long ki =
                e < ne && ((kept >> (e / gs)) & 1u) ? router_rank_key(rank[i], e) : 0ull;
            const unsigned long long c = ki < below ? ki : 0ull;
            best = c > best ? c : best;
        }
        best = router_wave_max(best);
        if (lane == j) mine = best;
        below = best;
    }
    const int e = mine ? (int)~(uint32_t)mine : 0;
    float chosen = 0;
#pragma unroll
    for (int i = 0; i < OWN; ++i) {
        const float v = __shfl(p[i], e & 31, 32);
        if ((e >> 5) == i) chosen = v;
    }
    float total = 0;
    for (int j = 0; j < k; ++j) total += __shfl(chosen, j, 32);
    const float mult = norm ? factor / (total + 1e-20f) : factor;
    if (lane < k) {
        ids[(long)r * ip + lane] = e;
        weights[(long)r * wp + lane] = chosen * mult;
    }
    return e;
}

template <int OWN>
__global__ void __launch_bounds__(128)
    router_group_wave_kernel(const float* logits, const float* bias, int* ids, float* weights,
                             long lp, long bp, long ip, long wp, int m, int ne, int k, int ng,
                             int kg, int norm, float factor) {
    const int lane = threadIdx.x & 31, r = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (r >= m) return;
    (void)router_sigmoid_group_row<OWN>(logits, bias, ids, weights, lp, bp, ip, wp, r, ne, k, ng,
                                        kg, norm, factor, lane);
}

template <int OWN, uint32_t NW, bool INV, class CH = GenUnchained>
__global__ void __launch_bounds__(NW * 32)
    router_sigmoid_group_scatter_kernel(const float* logits, const float* bias, int* ids,
                                        float* weights, int32_t* sorted, int32_t* off,
                                        int32_t* cnt, uint16_t* gate, int32_t* inv, long lp,
                                        long bp, long ip, long wp, long gp, int m, int ne,
                                        int n_local, int k, int ng, int kg, int norm, float factor,
                                        int base, Protect prot) {
    if (CH::on) gen_chain_wait();
    __shared__ ScatterLds<NW> sl;
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    for (int e = threadIdx.x; e < n_local; e += (int)(NW * 32)) sl.cnt[e] = 0;
    for (int r = wave; r < m; r += (int)NW) {
        const int e = router_sigmoid_group_row<OWN>(logits, bias, ids, weights, lp, bp, ip, wp, r,
                                                    ne, k, ng, kg, norm, factor, lane) - base;
        if (lane < k)
            sl.e[r * k + lane] =
                e >= 0 && e < n_local ? sort_place(e, (uint32_t)n_local, prot) : -1;
        if (gate && !lane) gate[(long)r * gp] = f32_to_bf16(1.0f);
    }
    __syncthreads();
    scatter_small_place<NW, INV>(sorted, off, cnt, (uint32_t)(m * k), (uint32_t)n_local, sl, inv);
    if (CH::on) gen_chain_done();
}

template <int OWN, class CH = GenUnchained>
__global__ void __launch_bounds__(128)
    router_sigmoid_wave_kernel(const float* logits, const float* bias, int* ids, float* weights,
                               long lp, long bp, long ip, long wp, int m, int ne, int k, int norm,
                               float factor, int logit_bias) {
    if (CH::on) gen_chain_wait();
    const int lane = threadIdx.x & 31, r = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (r < m)
        (void)router_sigmoid_row<OWN>(logits, bias, ids, weights, lp, bp, ip, wp, r, ne, k, norm,
                                      factor, lane, logit_bias);
    if (CH::on) gen_chain_done();
}

template <int OWN, uint32_t NW, bool INV, class CH = GenUnchained>
__global__ void __launch_bounds__(NW * 32)
    router_sigmoid_scatter_kernel(const float* logits, const float* bias, int* ids, float* weights,
                                  int32_t* sorted, int32_t* off, int32_t* cnt, uint16_t* gate,
                                  int32_t* inv, long lp, long bp, long ip, long wp, long gp, int m,
                                  int ne, int n_local, int k, int norm, float factor, int base,
                                  Protect prot, int logit_bias) {
    __shared__ ScatterLds<NW> sl;
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    for (int e = threadIdx.x; e < n_local; e += (int)(NW * 32)) sl.cnt[e] = 0;
    float b[OWN];
    if (wave < m) {
#pragma unroll
        for (int i = 0; i < OWN; ++i) {
            const int e = lane + 32 * i, s = e < ne ? e : 0;
            b[i] = bias[(long)s * bp];
        }
    }
    if (CH::on) gen_chain_wait();
    for (int r = wave; r < m; r += (int)NW) {
        const int e = router_sigmoid_row_bias<OWN>(logits, b, ids, weights, lp, ip, wp, r, ne, k,
                                                   norm, factor, lane, logit_bias) - base;
        if (lane < k)
            sl.e[r * k + lane] =
                e >= 0 && e < n_local ? sort_place(e, (uint32_t)n_local, prot) : -1;
        if (gate && !lane) gate[(long)r * gp] = f32_to_bf16(1.0f);
    }
    __syncthreads();
    scatter_small_place<NW, INV>(sorted, off, cnt, (uint32_t)(m * k), (uint32_t)n_local, sl, inv);
    if (CH::on) gen_chain_done();
}

template <int OWN>
__device__ __forceinline__ int router_ernie_row(const float* logits, const float* bias,
                                                const float* scale, int* ids, float* weights,
                                                long lp, long bp, long sp, long ip, long wp,
                                                int r, int ne, int k, int norm, int lane) {
    float p[OWN];
    unsigned long long key[OWN];
#pragma unroll
    for (int i = 0; i < OWN; ++i) {
        const int e = lane + 32 * i, s = e < ne ? e : 0;
        const float l0 = logits[(long)r * lp + s];
        const float l1 = logits[(long)r * lp + ne + s];
        p[i] = 1.0f / (1.0f + expf(-l0)) + 1.0f / (1.0f + expf(-l1));
        key[i] = e < ne ? router_rank_key(p[i] + bias[(long)s * bp], e) : 0ull;
    }
    unsigned long long below = ~0ull, mine = 0;
    for (int j = 0; j < k; ++j) {
        unsigned long long best = 0;
#pragma unroll
        for (int i = 0; i < OWN; ++i) {
            const unsigned long long c = key[i] < below ? key[i] : 0ull;
            best = c > best ? c : best;
        }
        best = router_wave_max(best);
        if (lane == j) mine = best;
        below = best;
    }
    const int e = mine ? (int)~(uint32_t)mine : 0;
    float chosen = 0;
#pragma unroll
    for (int i = 0; i < OWN; ++i) {
        const float v = __shfl(p[i], e & 31, 32);
        if ((e >> 5) == i) chosen = v;
    }
    float total = 0;
    for (int j = 0; j < k; ++j) total += __shfl(chosen, j, 32);
    if (lane < k) {
        const float base = norm ? chosen / (total + 1e-20f) : chosen;
        ids[(long)r * ip + lane] = e;
        weights[(long)r * wp + lane] = base * scale[(long)e * sp];
    }
    return e;
}

template <int OWN, class CH>
__global__ void __launch_bounds__(128)
    router_ernie_wave_kernel(const float* logits, const float* bias, const float* scale, int* ids,
                             float* weights, long lp, long bp, long sp, long ip, long wp, int m,
                             int ne, int k, int norm) {
    if (CH::on) gen_chain_wait();
    const int lane = threadIdx.x & 31, r = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (r < m)
        (void)router_ernie_row<OWN>(logits, bias, scale, ids, weights, lp, bp, sp, ip, wp, r, ne,
                                    k, norm, lane);
    if (CH::on) gen_chain_done();
}

// router_ernie_topk then moe_scatter over its ids in one workgroup (M * top_k <= 1024).
template <int OWN, uint32_t NW, bool INV, class CH = GenUnchained>
__global__ void __launch_bounds__(NW * 32)
    router_ernie_scatter_kernel(const float* logits, const float* bias, const float* scale,
                                int* ids, float* weights, int32_t* sorted, int32_t* off,
                                int32_t* cnt, int32_t* inv, long lp, long bp, long sp, long ip,
                                long wp, int m, int ne, int n_local, int k, int norm, int base,
                                Protect prot) {
    if (CH::on) gen_chain_wait();
    __shared__ ScatterLds<NW> sl;
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    for (int e = threadIdx.x; e < n_local; e += (int)(NW * 32)) sl.cnt[e] = 0;
    for (int r = wave; r < m; r += (int)NW) {
        const int e = router_ernie_row<OWN>(logits, bias, scale, ids, weights, lp, bp, sp, ip, wp,
                                            r, ne, k, norm, lane) -
                      base;
        if (lane < k)
            sl.e[r * k + lane] =
                e >= 0 && e < n_local ? sort_place(e, (uint32_t)n_local, prot) : -1;
    }
    __syncthreads();
    scatter_small_place<NW, INV>(sorted, off, cnt, (uint32_t)(m * k), (uint32_t)n_local, sl, inv);
    if (CH::on) gen_chain_done();
}

__device__ __forceinline__ int router_ernie_block_row(
    const float* logits, const float* bias, const float* scale, int* ids, float* weights, long lp,
    long bp, long sp, long ip, long wp, int r, int ne, int k, int norm, int tid, int lane,
    int wid, unsigned long long (*s_best)[8], float* s_chosen) {
    const int e0 = tid, e1 = tid + 256;
    const int s0 = e0 < ne ? e0 : 0, s1 = e1 < ne ? e1 : 0;
    const float l00 = logits[(long)r * lp + s0];
    const float l01 = logits[(long)r * lp + ne + s0];
    const float p0 = 1.0f / (1.0f + expf(-l00)) + 1.0f / (1.0f + expf(-l01));
    const unsigned long long key0 = e0 < ne ? router_rank_key(p0 + bias[(long)s0 * bp], e0) : 0ull;
    const float l10 = logits[(long)r * lp + s1];
    const float l11 = logits[(long)r * lp + ne + s1];
    const float p1 = 1.0f / (1.0f + expf(-l10)) + 1.0f / (1.0f + expf(-l11));
    const unsigned long long key1 = e1 < ne ? router_rank_key(p1 + bias[(long)s1 * bp], e1) : 0ull;

    unsigned long long below = ~0ull;
    int mine_e = 0;
    for (int j = 0; j < k; ++j) {
        unsigned long long best = key0 < below ? key0 : 0ull;
        const unsigned long long c1 = key1 < below ? key1 : 0ull;
        if (c1 > best) best = c1;
        best = router_wave_max(best);
        if (lane == 0) s_best[j][wid] = best;
        __syncthreads();
        unsigned long long wb = lane < 8 ? s_best[j][lane] : 0ull;
        wb = router_wave_max(wb);
        const int win_e = wb ? (int)~(uint32_t)wb : 0;
        if (e0 < ne && e0 == win_e) s_chosen[j] = p0;
        else if (e1 < ne && e1 == win_e) s_chosen[j] = p1;
        if (tid == j) mine_e = win_e;
        below = wb;
    }
    __syncthreads();
    if (tid < 32) {
        float total = 0.0f;
        for (int j = 0; j < k; ++j) total += s_chosen[j];
        if (tid < k) {
            const float base = norm ? s_chosen[tid] / (total + 1e-20f) : s_chosen[tid];
            ids[(long)r * ip + tid] = mine_e;
            weights[(long)r * wp + tid] = base * scale[(long)mine_e * sp];
        }
    }
    return mine_e;
}

template <class CH>
__global__ void __launch_bounds__(256)
    router_ernie_block_kernel(const float* logits, const float* bias, const float* scale, int* ids,
                              float* weights, long lp, long bp, long sp, long ip, long wp, int ne,
                              int k, int norm) {
    if (CH::on) gen_chain_wait();
    __shared__ unsigned long long s_best[32][8];
    __shared__ float s_chosen[32];
    const int r = (int)blockIdx.x, tid = (int)threadIdx.x;
    (void)router_ernie_block_row(logits, bias, scale, ids, weights, lp, bp, sp, ip, wp, r, ne, k,
                                 norm, tid, tid & 31, tid >> 5, s_best, s_chosen);
    if (CH::on) gen_chain_done();
}

// Collaborative single-row ERNIE router + scatter in one 256-thread workgroup (2 experts/thread).
template <bool INV, class CH = GenUnchained>
__global__ void __launch_bounds__(256)
    router_ernie_block_scatter_kernel(const float* logits, const float* bias, const float* scale,
                                      int* ids, float* weights, int32_t* sorted, int32_t* off,
                                      int32_t* cnt, int32_t* inv, long lp, long bp, long sp,
                                      long ip, long wp, int ne, int n_local, int k, int norm,
                                      int base, Protect prot) {
    if (CH::on) gen_chain_wait();
    __shared__ ScatterLds<8u> sl;
    __shared__ unsigned long long s_best[32][8];
    __shared__ float s_chosen[32];
    const int tid = (int)threadIdx.x;
    for (int e = tid; e < n_local; e += 256) sl.cnt[e] = 0;
    const int mine_e =
        router_ernie_block_row(logits, bias, scale, ids, weights, lp, bp, sp, ip, wp, 0, ne, k,
                               norm, tid, tid & 31, tid >> 5, s_best, s_chosen) -
        base;
    if (tid < k)
        sl.e[tid] =
            mine_e >= 0 && mine_e < n_local ? sort_place(mine_e, (uint32_t)n_local, prot) : -1;
    __syncthreads();
    scatter_small_place<8u, INV>(sorted, off, cnt, (uint32_t)k, (uint32_t)n_local, sl, inv);
    if (CH::on) gen_chain_done();
}

/* ---- softmax routing (bf16 logits) ---- */

__device__ __forceinline__ uint32_t topk_key_bf16(uint16_t raw, uint32_t e) {
    const bool nan = ((raw & 0x7F80u) == 0x7F80u) && (raw & 0x7Fu);
    uint16_t u = (raw == 0x8000u) ? (uint16_t)0u : raw;
    const uint16_t k = (u & 0x8000u) ? (uint16_t)~u : (uint16_t)(u | 0x8000u);
    return nan ? 0u : (((uint32_t)k << 16) | (~e & 0xFFFFu));
}

__device__ __forceinline__ uint16_t topk_key_raw(uint32_t key) {
    const uint16_t k = (uint16_t)(key >> 16);
    return (k & 0x8000u) ? (uint16_t)(k & 0x7FFFu) : (uint16_t)~k;
}

__device__ __forceinline__ uint32_t wave_min_u32(uint32_t b) {
    uint32_t o;
    o = (uint32_t)__shfl_xor((int)b, 16, 32); b = b < o ? b : o;
    o = (uint32_t)__shfl_xor((int)b, 8, 32);  b = b < o ? b : o;
    o = (uint32_t)__shfl_xor((int)b, 4, 32);  b = b < o ? b : o;
    o = (uint32_t)__shfl_xor((int)b, 2, 32);  b = b < o ? b : o;
    o = (uint32_t)__shfl_xor((int)b, 1, 32);  b = b < o ? b : o;
    return b;
}

struct SlotSink {
    int32_t* e;
    int32_t  base;
    uint32_t n_local;
    Protect  prot;
};

template <uint32_t MAXOWN>
__device__ __forceinline__ void router_topk_row(
    const uint16_t* __restrict__ lg, int32_t* __restrict__ ids, uint16_t* __restrict__ w,
    uint32_t m, uint32_t n_expert, uint32_t top_k, uint32_t lg_ld, int norm, uint32_t lane,
    SlotSink snk) {
    const uint16_t* row = lg + (size_t)m * lg_ld;
    uint16_t raw[MAXOWN];
#pragma unroll
    for (uint32_t i = 0; i < MAXOWN; ++i) {
        const uint32_t e = lane + i * kWave;
        raw[i] = row[e < n_expert ? e : 0u];
    }
    float    v[MAXOWN];
    uint32_t key[MAXOWN];
#pragma unroll
    for (uint32_t i = 0; i < MAXOWN; ++i) {
        const uint32_t e  = lane + i * kWave;
        const bool     ok = e < n_expert;
        v[i]   = ok ? bf16_to_f32(raw[i]) : -INFINITY;
        key[i] = topk_key_bf16(raw[i], e) & (0u - (uint32_t)ok);
    }
    float mx = -INFINITY;
#pragma unroll
    for (uint32_t i = 0; i < MAXOWN; ++i) mx = fmaxf(mx, v[i]);
    mx = gen_wave_max32(mx);
    float sum = 0.0f;
#pragma unroll
    for (uint32_t i = 0; i < MAXOWN; ++i) sum += __expf(v[i] - mx);
    sum = gen_wave_sum32(sum);
    const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;

    uint32_t P     = 0xFFFFFFFFu;
    uint32_t mykey = 0u;
    uint32_t nsel  = 0;
    for (uint32_t r = 0; r < top_k; ++r) {
        uint32_t d = 0xFFFFFFFFu;
#pragma unroll
        for (uint32_t i = 0; i < MAXOWN; ++i) {
            const uint32_t t = P - key[i];
            d = d < t ? d : t;
        }
        const uint32_t best = P - wave_min_u32(d);
        if ((best & 0xFFFFu) == 0u) break;
        if (lane == r) mykey = best;
        P = best - 1u;
        ++nsel;
    }
    const float    p  = __expf(bf16_to_f32(topk_key_raw(mykey)) - mx) * inv;
    const uint16_t pb = f32_to_bf16(p);
    float wsum = 0.0f;
    for (uint32_t r = 0; r < nsel; ++r) wsum += __shfl(p, (int)r, 32);
    if (lane < nsel) {
        ids[(size_t)m * top_k + lane] = (int32_t)(~mykey & 0xFFFFu);
        w[(size_t)m * top_k + lane]   = (norm && wsum > 0.0f)
                                      ? f32_to_bf16(bf16_to_f32(pb) * (1.0f / wsum)) : pb;
    }
    if (snk.e && lane < top_k) {
        const int32_t e  = (int32_t)(~mykey & 0xFFFFu) - snk.base;
        const bool    ok = lane < nsel && e >= 0 && e < (int32_t)snk.n_local;
        snk.e[m * top_k + lane] = ok ? sort_place(e, snk.n_local, snk.prot) : -1;
    }
}

template <uint32_t NW, uint32_t MAXOWN, class CH = GenUnchained>
__global__ __launch_bounds__(NW * kWave) void router_topk_kernel(
    const uint16_t* __restrict__ lg, int32_t* __restrict__ ids, uint16_t* __restrict__ w,
    uint32_t M, uint32_t n_expert, uint32_t top_k, uint32_t lg_ld, int norm) {
    if constexpr (CH::on) gen_chain_wait();
    const uint32_t wave = threadIdx.x / kWave, lane = threadIdx.x % kWave;
    const uint32_t m = blockIdx.x * NW + wave;
    if (m < M)
        router_topk_row<MAXOWN>(lg, ids, w, m, n_expert, top_k, lg_ld, norm, lane,
                                SlotSink{nullptr, 0, 0, Protect{}});
    if constexpr (CH::on) gen_chain_done();
}

template <uint32_t MAXOWN, uint32_t NW, class CH = GenUnchained>
__global__ __launch_bounds__(NW * kWave) void router_topk_scatter_kernel(
    const uint16_t* __restrict__ lg, int32_t* __restrict__ ids, uint16_t* __restrict__ w,
    int32_t* __restrict__ sorted, int32_t* __restrict__ off, int32_t* __restrict__ cnt,
    uint32_t M, uint32_t n_expert, uint32_t n_local, uint32_t top_k, uint32_t lg_ld, int norm,
    int32_t base, Protect prot) {
    if constexpr (CH::on) gen_chain_wait();
    __shared__ ScatterLds<NW> sl;
    const uint32_t wave = threadIdx.x / kWave, lane = threadIdx.x % kWave;
    for (uint32_t e = threadIdx.x; e < n_local; e += blockDim.x) sl.cnt[e] = 0;
    const SlotSink snk{sl.e, base, n_local, prot};
    for (uint32_t m = wave; m < M; m += NW)
        router_topk_row<MAXOWN>(lg, ids, w, m, n_expert, top_k, lg_ld, norm, lane, snk);
    __syncthreads();
    scatter_small_place(sorted, off, cnt, M * top_k, n_local, sl);
    if constexpr (CH::on) gen_chain_done();
}

constexpr uint32_t scatter_waves(uint32_t M) { return M <= 8 ? 8u : M <= 16 ? 16u : 32u; }

}  // namespace

extern "C" int gen_rad_router_sigmoid_topk(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 4) return RAD_E_INVAL;
    const auto &lg = a->t[0], &bias = a->t[1], &ids = a->t[2], &w = a->t[3];
    const long ne = gen_geti_or(a, "n_expert", 0), k = gen_geti_or(a, "top_k", 0);
    const float factor = (float)gen_getf(a, "route_scale", 0);
    if (lg.dtype != RAD_F32 || bias.dtype != RAD_F32 || ids.dtype != RAD_I32 || w.dtype != RAD_F32)
        return RAD_E_DTYPE;
    if (ne < 1 || ne > 512 || k < 1 || k > 32 || k > ne || !std::isfinite(factor) || factor <= 0 ||
        !lg.data || !bias.data || !ids.data || !w.data || lg.rank != 2 || lg.shape[0] < 1 ||
        lg.shape[0] > 65535 || lg.shape[1] != ne || bias.rank != 1 || bias.shape[0] != ne ||
        ids.rank != 2 || w.rank != 2 || ids.shape[0] != lg.shape[0] || w.shape[0] != lg.shape[0] ||
        ids.shape[1] != k || w.shape[1] != k || lg.stride[1] != 1 || ids.stride[1] != 1 ||
        w.stride[1] != 1 || lg.stride[0] < ne || ids.stride[0] < k || w.stride[0] < k ||
        bias.stride[0] < 1)
        return RAD_E_SHAPE;
    const int norm = (int)(gen_geti_or(a, "norm", 0) != 0);
    const int logit_bias = (int)(gen_geti_or(a, "logit_bias", 0) != 0);
    const bool chain = gen_geti_or(a, "chain", 0) != 0;
    const dim3 grid((unsigned)((lg.shape[0] + 3) / 4));
    if (ne <= 9 * 32)
        return GEN_EMIT(stream,
                        (chain ? router_sigmoid_wave_kernel<9, r4dchain>
                               : router_sigmoid_wave_kernel<9, GenUnchained>),
                        grid, dim3(128), 0,
                        (const float*)lg.data, (const float*)bias.data, (int*)ids.data,
                        (float*)w.data, lg.stride[0], bias.stride[0], ids.stride[0], w.stride[0],
                        (int)lg.shape[0], (int)ne, (int)k, norm, factor, logit_bias);
    return GEN_EMIT(stream,
                    (chain ? router_sigmoid_wave_kernel<16, r4dchain>
                           : router_sigmoid_wave_kernel<16, GenUnchained>),
                    grid, dim3(128), 0,
                    (const float*)lg.data, (const float*)bias.data, (int*)ids.data, (float*)w.data,
                    lg.stride[0], bias.stride[0], ids.stride[0], w.stride[0], (int)lg.shape[0],
                    (int)ne, (int)k, norm, factor, logit_bias);
}

extern "C" int gen_rad_router_sigmoid_group_topk(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 4) return RAD_E_INVAL;
    const auto &lg = a->t[0], &bias = a->t[1], &ids = a->t[2], &w = a->t[3];
    const long ne = gen_geti_or(a, "n_expert", 0), k = gen_geti_or(a, "top_k", 0),
               ng = gen_geti_or(a, "n_group", 0), kg = gen_geti_or(a, "topk_group", 0);
    const float factor = (float)gen_getf(a, "route_scale", 0);
    if (lg.dtype != RAD_F32 || bias.dtype != RAD_F32 || ids.dtype != RAD_I32 || w.dtype != RAD_F32)
        return RAD_E_DTYPE;
    if (ne < 1 || ne > 512 || k < 1 || k > 32 || ng < 1 || ng > 32 || ne % ng || ne / ng < 2 ||
        kg < 1 || kg > ng || k > kg * (ne / ng) || !std::isfinite(factor) || factor <= 0 ||
        !lg.data || !bias.data || !ids.data || !w.data || lg.rank != 2 || lg.shape[0] < 1 ||
        lg.shape[0] > 65535 || lg.shape[1] != ne || bias.rank != 1 || bias.shape[0] != ne ||
        ids.rank != 2 || w.rank != 2 || ids.shape[0] != lg.shape[0] || w.shape[0] != lg.shape[0] ||
        ids.shape[1] != k || w.shape[1] != k || lg.stride[1] != 1 || ids.stride[1] != 1 ||
        w.stride[1] != 1 || lg.stride[0] < ne || ids.stride[0] < k || w.stride[0] < k ||
        bias.stride[0] < 1)
        return RAD_E_SHAPE;
    const int norm = (int)(gen_geti_or(a, "norm", 0) != 0);
    const dim3 grid((unsigned)((lg.shape[0] + 3) / 4));
    if (ne <= 9 * 32)
        return GEN_EMIT(stream, router_group_wave_kernel<9>, grid, dim3(128), 0,
                        (const float*)lg.data, (const float*)bias.data, (int*)ids.data,
                        (float*)w.data, lg.stride[0], bias.stride[0], ids.stride[0], w.stride[0],
                        (int)lg.shape[0], (int)ne, (int)k, (int)ng, (int)kg, norm, factor);
    return GEN_EMIT(stream, router_group_wave_kernel<16>, grid, dim3(128), 0,
                    (const float*)lg.data, (const float*)bias.data, (int*)ids.data, (float*)w.data,
                    lg.stride[0], bias.stride[0], ids.stride[0], w.stride[0], (int)lg.shape[0],
                    (int)ne, (int)k, (int)ng, (int)kg, norm, factor);
}

extern "C" int gen_rad_router_sigmoid_group_topk_scatter(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 7) return RAD_E_INVAL;
    const auto &lg = a->t[0], &bias = a->t[1], &ids = a->t[2], &w = a->t[3];
    const RadTensor *sorted = &a->t[4], *off = &a->t[5], *cnt = &a->t[6];
    const RadTensor* gate = a->n_t > 7 ? gen_opt(a, 7) : nullptr;
    const RadTensor* inv  = a->n_t > 8 ? gen_opt(a, 8) : nullptr;
    const long ne = gen_geti_or(a, "n_expert", 0), k = gen_geti_or(a, "top_k", 0),
               ng = gen_geti_or(a, "n_group", 0), kg = gen_geti_or(a, "topk_group", 0);
    const long nl = gen_geti_or(a, "n_local", ne), base = gen_geti_or(a, "expert_base", 0);
    const float factor = (float)gen_getf(a, "route_scale", 0);
    if (lg.dtype != RAD_F32 || bias.dtype != RAD_F32 || ids.dtype != RAD_I32 ||
        w.dtype != RAD_F32 || sorted->dtype != RAD_I32 || off->dtype != RAD_I32 ||
        cnt->dtype != RAD_I32 || (gate && gate->dtype != RAD_BF16) ||
        (inv && inv->dtype != RAD_I32))
        return RAD_E_DTYPE;
    if (ne < 2 || ne > 512 || k < 1 || k > 32 || ng < 1 || ng > 32 || ne % ng || ne / ng < 2 ||
        kg < 1 || kg > ng || k > kg * (ne / ng) || !std::isfinite(factor) || factor <= 0 ||
        !lg.data || !bias.data || !ids.data || !w.data || !sorted->data || !off->data ||
        !cnt->data || lg.rank != 2 || lg.shape[0] < 1 || lg.shape[1] != ne || bias.rank != 1 ||
        bias.shape[0] != ne || ids.rank != 2 || w.rank != 2 || ids.shape[0] != lg.shape[0] ||
        w.shape[0] != lg.shape[0] || ids.shape[1] != k || w.shape[1] != k || lg.stride[1] != 1 ||
        ids.stride[1] != 1 || w.stride[1] != 1 || lg.stride[0] < ne || ids.stride[0] < k ||
        w.stride[0] < k || bias.stride[0] < 1)
        return RAD_E_SHAPE;
    const long m = lg.shape[0], T = m * k;
    if (T > (long)kScatterSmall || nl < 1 || nl > ne || base < 0 || base + nl > ne ||
        !gen_contig(sorted) || !gen_contig(off) || !gen_contig(cnt) || gen_numel(sorted) < T ||
        gen_numel(off) < nl + 1 || gen_numel(cnt) < nl ||
        (inv && (!gen_contig(inv) || gen_numel(inv) < T)))
        return RAD_E_SHAPE;
    long long grows = 0;
    const long long gp = gate ? gen_rows_pitch(gate, 1, &grows) : 0;
    if (gate && (gp < 1 || grows < m)) return RAD_E_SHAPE;
    Protect prot;
    const int prc = protect_of(a, nl, &prot);
    if (prc != RAD_OK) return prc;
    const int norm = (int)(gen_geti_or(a, "norm", 0) != 0);
    const int nw = m <= 8 ? 8 : m <= 16 ? 16 : 32;
    const bool chain = gen_geti_or(a, "chain", 0) != 0;
#define GEN_RSGS_I(OWN, NW, INV)                                                                   \
    return GEN_EMIT(stream,                                                                        \
                    (chain ? router_sigmoid_group_scatter_kernel<OWN, NW, INV, r4dchain>           \
                           : router_sigmoid_group_scatter_kernel<OWN, NW, INV, GenUnchained>),     \
                    dim3(1), dim3((NW) * 32), 0, (const float*)lg.data, (const float*)bias.data,   \
                    (int*)ids.data, (float*)w.data, (int32_t*)sorted->data, (int32_t*)off->data,   \
                    (int32_t*)cnt->data, gate ? (uint16_t*)gate->data : (uint16_t*)nullptr,        \
                    inv ? (int32_t*)inv->data : (int32_t*)nullptr, lg.stride[0], bias.stride[0],   \
                    ids.stride[0], w.stride[0], (long)gp, (int)m, (int)ne, (int)nl, (int)k,        \
                    (int)ng, (int)kg, norm, factor, (int)base, prot)
#define GEN_RSGS(OWN, NW)                                                                          \
    do {                                                                                           \
        if (inv) GEN_RSGS_I(OWN, NW, true);                                                        \
        GEN_RSGS_I(OWN, NW, false);                                                                \
    } while (0)
    if (ne <= 9 * 32) {
        if (nw == 8) GEN_RSGS(9, 8u);
        if (nw == 16) GEN_RSGS(9, 16u);
        GEN_RSGS(9, 32u);
    }
    if (nw == 8) GEN_RSGS(16, 8u);
    if (nw == 16) GEN_RSGS(16, 16u);
    GEN_RSGS(16, 32u);
#undef GEN_RSGS
#undef GEN_RSGS_I
}

extern "C" int gen_rad_router_ernie_topk(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 5) return RAD_E_INVAL;
    const auto &lg = a->t[0], &bias = a->t[1], &sc = a->t[2], &ids = a->t[3], &w = a->t[4];
    const long ne = gen_geti_or(a, "n_expert", 0), k = gen_geti_or(a, "top_k", 0);
    if (lg.dtype != RAD_F32 || bias.dtype != RAD_F32 || sc.dtype != RAD_F32 ||
        ids.dtype != RAD_I32 || w.dtype != RAD_F32)
        return RAD_E_DTYPE;
    if (ne < 1 || ne > 512 || k < 1 || k > 32 || k > ne || !lg.data || !bias.data || !sc.data ||
        !ids.data || !w.data || lg.rank != 2 || lg.shape[0] < 1 || lg.shape[0] > 65535 ||
        lg.shape[1] != 2 * ne || bias.rank != 1 || bias.shape[0] != ne || sc.rank != 1 ||
        sc.shape[0] != ne || ids.rank != 2 || w.rank != 2 || ids.shape[0] != lg.shape[0] ||
        w.shape[0] != lg.shape[0] || ids.shape[1] != k || w.shape[1] != k || lg.stride[1] != 1 ||
        ids.stride[1] != 1 || w.stride[1] != 1 || lg.stride[0] < 2 * ne || ids.stride[0] < k ||
        w.stride[0] < k || bias.stride[0] < 1 || sc.stride[0] < 1)
        return RAD_E_SHAPE;
    const int norm = (int)(gen_geti_or(a, "norm", 0) != 0);
    const bool chain = gen_geti_or(a, "chain", 0) != 0 && gen_chain_rows_ok(lg.shape[0]);
    if (ne > 9 * 32 && lg.shape[0] <= 16)
        return GEN_EMIT(stream,
                        (chain ? router_ernie_block_kernel<r4dchain>
                               : router_ernie_block_kernel<GenUnchained>),
                        dim3((unsigned)lg.shape[0]), dim3(256), 0,
                        (const float*)lg.data, (const float*)bias.data, (const float*)sc.data,
                        (int*)ids.data, (float*)w.data, lg.stride[0], bias.stride[0], sc.stride[0],
                        ids.stride[0], w.stride[0], (int)ne, (int)k, norm);
    const dim3 grid((unsigned)((lg.shape[0] + 3) / 4));
    if (ne <= 9 * 32)
        return GEN_EMIT(stream,
                        (chain ? router_ernie_wave_kernel<9, r4dchain>
                               : router_ernie_wave_kernel<9, GenUnchained>),
                        grid, dim3(128), 0,
                        (const float*)lg.data, (const float*)bias.data, (const float*)sc.data,
                        (int*)ids.data, (float*)w.data, lg.stride[0], bias.stride[0], sc.stride[0],
                        ids.stride[0], w.stride[0], (int)lg.shape[0], (int)ne, (int)k, norm);
    return GEN_EMIT(stream,
                    (chain ? router_ernie_wave_kernel<16, r4dchain>
                           : router_ernie_wave_kernel<16, GenUnchained>),
                    grid, dim3(128), 0,
                    (const float*)lg.data, (const float*)bias.data, (const float*)sc.data,
                    (int*)ids.data, (float*)w.data, lg.stride[0], bias.stride[0], sc.stride[0],
                    ids.stride[0], w.stride[0], (int)lg.shape[0], (int)ne, (int)k, norm);
}

extern "C" int gen_rad_router_ernie_topk_scatter(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 8) return RAD_E_INVAL;
    const auto &lg = a->t[0], &bias = a->t[1], &sc = a->t[2], &ids = a->t[3], &w = a->t[4];
    const RadTensor *sorted = &a->t[5], *off = &a->t[6], *cnt = &a->t[7];
    const RadTensor* inv = a->n_t > 8 ? gen_opt(a, 8) : nullptr;
    const long ne = gen_geti_or(a, "n_expert", 0), k = gen_geti_or(a, "top_k", 0);
    const long nl = gen_geti_or(a, "n_local", ne), base = gen_geti_or(a, "expert_base", 0);
    if (lg.dtype != RAD_F32 || bias.dtype != RAD_F32 || sc.dtype != RAD_F32 ||
        ids.dtype != RAD_I32 || w.dtype != RAD_F32 || sorted->dtype != RAD_I32 ||
        off->dtype != RAD_I32 || cnt->dtype != RAD_I32 || (inv && inv->dtype != RAD_I32))
        return RAD_E_DTYPE;
    if (ne < 1 || ne > 512 || k < 1 || k > 32 || k > ne || !lg.data || !bias.data || !sc.data ||
        !ids.data || !w.data || !sorted->data || !off->data || !cnt->data || lg.rank != 2 ||
        lg.shape[0] < 1 || lg.shape[1] != 2 * ne || bias.rank != 1 || bias.shape[0] != ne ||
        sc.rank != 1 || sc.shape[0] != ne || ids.rank != 2 || w.rank != 2 ||
        ids.shape[0] != lg.shape[0] || w.shape[0] != lg.shape[0] || ids.shape[1] != k ||
        w.shape[1] != k || lg.stride[1] != 1 || ids.stride[1] != 1 || w.stride[1] != 1 ||
        lg.stride[0] < 2 * ne || ids.stride[0] < k || w.stride[0] < k || bias.stride[0] < 1 ||
        sc.stride[0] < 1)
        return RAD_E_SHAPE;
    const long m = lg.shape[0], T = m * k;
    if (T > (long)kScatterSmall || nl < 1 || nl > ne || base < 0 || base + nl > ne ||
        !gen_contig(sorted) || !gen_contig(off) || !gen_contig(cnt) || gen_numel(sorted) < T ||
        gen_numel(off) < nl + 1 || gen_numel(cnt) < nl ||
        (inv && (!gen_contig(inv) || gen_numel(inv) < T)))
        return RAD_E_SHAPE;
    Protect prot;
    const int prc = protect_of(a, nl, &prot);
    if (prc != RAD_OK) return prc;
    const int norm = (int)(gen_geti_or(a, "norm", 0) != 0);
    const int nw = m <= 8 ? 8 : m <= 16 ? 16 : 32;
    const bool chain = gen_geti_or(a, "chain", 0) != 0;
    if (m == 1) {
#define GEN_REBS(INV)                                                                              \
    return GEN_EMIT(stream,                                                                        \
                    (chain ? router_ernie_block_scatter_kernel<INV, r4dchain>                      \
                           : router_ernie_block_scatter_kernel<INV, GenUnchained>),                \
                    dim3(1), dim3(256), 0, (const float*)lg.data, (const float*)bias.data,         \
                    (const float*)sc.data, (int*)ids.data, (float*)w.data, (int32_t*)sorted->data, \
                    (int32_t*)off->data, (int32_t*)cnt->data,                                      \
                    inv ? (int32_t*)inv->data : (int32_t*)nullptr, lg.stride[0], bias.stride[0],   \
                    sc.stride[0], ids.stride[0], w.stride[0], (int)ne, (int)nl, (int)k, norm,      \
                    (int)base, prot)
        if (inv) GEN_REBS(true);
        GEN_REBS(false);
#undef GEN_REBS
    }
#define GEN_RES_I(OWN, NW, INV)                                                                    \
    return GEN_EMIT(stream,                                                                        \
                    (chain ? router_ernie_scatter_kernel<OWN, NW, INV, r4dchain>                   \
                           : router_ernie_scatter_kernel<OWN, NW, INV, GenUnchained>),             \
                    dim3(1), dim3((NW) * 32), 0, (const float*)lg.data, (const float*)bias.data,   \
                    (const float*)sc.data, (int*)ids.data, (float*)w.data, (int32_t*)sorted->data, \
                    (int32_t*)off->data, (int32_t*)cnt->data,                                      \
                    inv ? (int32_t*)inv->data : (int32_t*)nullptr, lg.stride[0], bias.stride[0],   \
                    sc.stride[0], ids.stride[0], w.stride[0], (int)m, (int)ne, (int)nl, (int)k,    \
                    norm, (int)base, prot)
#define GEN_RES(OWN, NW)                                                                           \
    do {                                                                                           \
        if (inv) GEN_RES_I(OWN, NW, true);                                                         \
        GEN_RES_I(OWN, NW, false);                                                                 \
    } while (0)
    if (ne <= 9 * 32) {
        if (nw == 8) GEN_RES(9, 8u);
        if (nw == 16) GEN_RES(9, 16u);
        GEN_RES(9, 32u);
    }
    if (nw == 8) GEN_RES(16, 8u);
    if (nw == 16) GEN_RES(16, 16u);
    GEN_RES(16, 32u);
#undef GEN_RES
#undef GEN_RES_I
}

extern "C" int gen_rad_router_sigmoid_topk_scatter(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 7) return RAD_E_INVAL;
    const auto &lg = a->t[0], &bias = a->t[1], &ids = a->t[2], &w = a->t[3];
    const RadTensor *sorted = &a->t[4], *off = &a->t[5], *cnt = &a->t[6];
    const RadTensor* gate = a->n_t > 7 ? gen_opt(a, 7) : nullptr;
    const RadTensor* inv  = a->n_t > 8 ? gen_opt(a, 8) : nullptr;
    const long ne = gen_geti_or(a, "n_expert", 0), k = gen_geti_or(a, "top_k", 0);
    const long nl = gen_geti_or(a, "n_local", ne), base = gen_geti_or(a, "expert_base", 0);
    const float factor = (float)gen_getf(a, "route_scale", 0);
    if (lg.dtype != RAD_F32 || bias.dtype != RAD_F32 || ids.dtype != RAD_I32 ||
        w.dtype != RAD_F32 || sorted->dtype != RAD_I32 || off->dtype != RAD_I32 ||
        cnt->dtype != RAD_I32 || (gate && gate->dtype != RAD_BF16) ||
        (inv && inv->dtype != RAD_I32))
        return RAD_E_DTYPE;
    if (ne < 1 || ne > 512 || k < 1 || k > 32 || k > ne || !std::isfinite(factor) || factor <= 0 ||
        !lg.data || !bias.data || !ids.data || !w.data || !sorted->data || !off->data ||
        !cnt->data || lg.rank != 2 || lg.shape[0] < 1 || lg.shape[1] != ne || bias.rank != 1 ||
        bias.shape[0] != ne || ids.rank != 2 || w.rank != 2 || ids.shape[0] != lg.shape[0] ||
        w.shape[0] != lg.shape[0] || ids.shape[1] != k || w.shape[1] != k || lg.stride[1] != 1 ||
        ids.stride[1] != 1 || w.stride[1] != 1 || lg.stride[0] < ne || ids.stride[0] < k ||
        w.stride[0] < k || bias.stride[0] < 1)
        return RAD_E_SHAPE;
    const long m = lg.shape[0], T = m * k;
    if (T > (long)kScatterSmall || nl < 1 || nl > ne || base < 0 || base + nl > ne ||
        !gen_contig(sorted) || !gen_contig(off) || !gen_contig(cnt) || gen_numel(sorted) < T ||
        gen_numel(off) < nl + 1 || gen_numel(cnt) < nl ||
        (inv && (!gen_contig(inv) || gen_numel(inv) < T)))
        return RAD_E_SHAPE;
    long long grows = 0;
    const long long gp = gate ? gen_rows_pitch(gate, 1, &grows) : 0;
    if (gate && (gp < 1 || grows < m)) return RAD_E_SHAPE;
    Protect prot;
    const int prc = protect_of(a, nl, &prot);
    if (prc != RAD_OK) return prc;
    const int norm = (int)(gen_geti_or(a, "norm", 0) != 0);
    const int logit_bias = (int)(gen_geti_or(a, "logit_bias", 0) != 0);
    const int nw = m <= 8 ? 8 : m <= 16 ? 16 : 32;
    const bool chain = gen_geti_or(a, "chain", 0) != 0;
#define GEN_RSS_I(OWN, NW, INV)                                                                    \
    return GEN_EMIT(stream,                                                                        \
                    (chain ? router_sigmoid_scatter_kernel<OWN, NW, INV, r4dchain>                 \
                           : router_sigmoid_scatter_kernel<OWN, NW, INV, GenUnchained>),           \
                    dim3(1), dim3((NW) * 32), 0, (const float*)lg.data, (const float*)bias.data,   \
                    (int*)ids.data, (float*)w.data, (int32_t*)sorted->data, (int32_t*)off->data,   \
                    (int32_t*)cnt->data, gate ? (uint16_t*)gate->data : (uint16_t*)nullptr,        \
                    inv ? (int32_t*)inv->data : (int32_t*)nullptr, lg.stride[0], bias.stride[0],   \
                    ids.stride[0], w.stride[0], (long)gp, (int)m, (int)ne, (int)nl, (int)k, norm,  \
                    factor, (int)base, prot, logit_bias)
#define GEN_RSS(OWN, NW)                                                                           \
    do {                                                                                           \
        if (inv) GEN_RSS_I(OWN, NW, true);                                                         \
        GEN_RSS_I(OWN, NW, false);                                                                 \
    } while (0)
    if (ne <= 9 * 32) {
        if (nw == 8) GEN_RSS(9, 8u);
        if (nw == 16) GEN_RSS(9, 16u);
        GEN_RSS(9, 32u);
    }
    if (nw == 8) GEN_RSS(16, 8u);
    if (nw == 16) GEN_RSS(16, 16u);
    GEN_RSS(16, 32u);
#undef GEN_RSS
#undef GEN_RSS_I
}

extern "C" int gen_rad_router_topk(const RadArgs* a, RadStream s) {
    const RadTensor* lg  = gen_opt(a, 0);
    const RadTensor* ids = gen_opt(a, 1);
    const RadTensor* w   = gen_opt(a, 2);
    if (!lg || !ids || !w || !lg->data || !ids->data || !w->data) return GEN_NO(RAD_E_INVAL);
    const long long n_expert = gen_geti_or(a, "n_expert", 0);
    const long long top_k    = gen_geti_or(a, "top_k", 0);
    const long long norm     = gen_geti_or(a, "norm", 0);
    if (n_expert <= 0 || n_expert > (long long)kMaxExpert || top_k <= 0 || top_k > n_expert)
        return GEN_NO(RAD_E_SHAPE);
    if (top_k > (long long)kWave) return GEN_NO(RAD_E_SHAPE);
    if (lg->dtype != RAD_BF16 || w->dtype != RAD_BF16) return GEN_NO(RAD_E_DTYPE);
    if (ids->dtype != RAD_I32) return GEN_NO(RAD_E_DTYPE);

    long long M = 0;
    const long long lg_ld = gen_rows_pitch(lg, n_expert, &M);
    if (lg_ld < 0 || M <= 0) return GEN_NO(RAD_E_STRIDE);
    if (!gen_contig(ids) || !gen_contig(w)) return GEN_NO(RAD_E_STRIDE);
    if (gen_numel(ids) < M * top_k || gen_numel(w) < M * top_k) return GEN_NO(RAD_E_SHAPE);

    constexpr uint32_t NW = 4;
    const dim3 grid((unsigned)((M + NW - 1) / NW)), blk(NW * kWave);
    const bool chain = gen_geti_or(a, "chain", 0) != 0 && gen_chain_rows_ok(M);
    int rc;
    if (n_expert <= (long long)(8 * kWave))
        rc = GEN_EMIT(s,
                      (chain ? router_topk_kernel<NW, 8, r4dchain>
                             : router_topk_kernel<NW, 8, GenUnchained>),
                      grid, blk, 0,
                      (const uint16_t*)lg->data, (int32_t*)ids->data, (uint16_t*)w->data,
                      (uint32_t)M, (uint32_t)n_expert, (uint32_t)top_k, (uint32_t)lg_ld,
                      (int)norm);
    else
        rc = GEN_EMIT(s,
                      (chain ? router_topk_kernel<NW, 16, r4dchain>
                             : router_topk_kernel<NW, 16, GenUnchained>),
                      grid, blk, 0,
                      (const uint16_t*)lg->data, (int32_t*)ids->data, (uint16_t*)w->data,
                      (uint32_t)M, (uint32_t)n_expert, (uint32_t)top_k, (uint32_t)lg_ld,
                      (int)norm);
    return rc == RAD_OK && hipGetLastError() == hipSuccess ? RAD_OK : GEN_NO(RAD_E_DEVICE);
}

extern "C" int gen_rad_router_topk_scatter(const RadArgs* a, RadStream s) {
    const RadTensor* lg     = gen_opt(a, 0);
    const RadTensor* ids    = gen_opt(a, 1);
    const RadTensor* w      = gen_opt(a, 2);
    const RadTensor* sorted = gen_opt(a, 3);
    const RadTensor* off    = gen_opt(a, 4);
    const RadTensor* cnt    = gen_opt(a, 5);
    if (!lg || !ids || !w || !sorted || !off || !cnt) return GEN_NO(RAD_E_INVAL);
    if (!lg->data || !ids->data || !w->data || !sorted->data || !off->data || !cnt->data)
        return GEN_NO(RAD_E_INVAL);

    const long long n_expert = gen_geti_or(a, "n_expert", 0);
    const long long n_local  = gen_geti_or(a, "n_local", n_expert);
    const long long top_k    = gen_geti_or(a, "top_k", 0);
    const long long norm     = gen_geti_or(a, "norm", 0);
    const long long base     = gen_geti_or(a, "expert_base", 0);
    if (n_expert <= 0 || n_expert > (long long)kMaxExpert || top_k <= 0 || top_k > n_expert)
        return GEN_NO(RAD_E_SHAPE);
    if (top_k > (long long)kWave) return GEN_NO(RAD_E_SHAPE);
    if (n_local <= 0 || n_local > n_expert) return GEN_NO(RAD_E_SHAPE);
    if (base < 0 || base + n_local > n_expert) return GEN_NO(RAD_E_SHAPE);
    Protect prot;
    const int prc = protect_of(a, n_local, &prot);
    if (prc != RAD_OK) return prc;
    if (lg->dtype != RAD_BF16 || w->dtype != RAD_BF16) return GEN_NO(RAD_E_DTYPE);
    if (ids->dtype != RAD_I32 || sorted->dtype != RAD_I32 || off->dtype != RAD_I32 ||
        cnt->dtype != RAD_I32) return GEN_NO(RAD_E_DTYPE);

    long long M = 0;
    const long long lg_ld = gen_rows_pitch(lg, n_expert, &M);
    if (lg_ld < 0 || M <= 0) return GEN_NO(RAD_E_STRIDE);
    if (!gen_contig(ids) || !gen_contig(w) || !gen_contig(sorted) || !gen_contig(off) ||
        !gen_contig(cnt)) return GEN_NO(RAD_E_STRIDE);

    const long long T = M * top_k;
    if (T > (long long)kScatterSmall) return GEN_NO(RAD_E_SHAPE);
    if (gen_numel(ids) < T || gen_numel(w) < T) return GEN_NO(RAD_E_SHAPE);
    if (gen_numel(sorted) < T) return GEN_NO(RAD_E_SHAPE);
    if (gen_numel(off) < n_local + 1 || gen_numel(cnt) < n_local) return GEN_NO(RAD_E_SHAPE);

    const uint32_t nw = scatter_waves((uint32_t)M);
    const bool chain = gen_geti_or(a, "chain", 0) != 0;
#define GEN_RTS_L(OWN, NWV)                                                                     \
    GEN_EMIT(s,                                                                                 \
             (chain ? router_topk_scatter_kernel<OWN, NWV, r4dchain>                            \
                    : router_topk_scatter_kernel<OWN, NWV, GenUnchained>),                      \
             dim3(1), dim3((NWV) * kWave), 0,                                                   \
             (const uint16_t*)lg->data, (int32_t*)ids->data, (uint16_t*)w->data,                \
             (int32_t*)sorted->data, (int32_t*)off->data, (int32_t*)cnt->data, (uint32_t)M,     \
             (uint32_t)n_expert, (uint32_t)n_local, (uint32_t)top_k, (uint32_t)lg_ld, (int)norm,\
             (int32_t)base, prot)
    int rc;
    if (n_expert <= (long long)(8 * kWave)) {
        if      (nw == 8)  rc = GEN_RTS_L(8, 8);
        else if (nw == 16) rc = GEN_RTS_L(8, 16);
        else               rc = GEN_RTS_L(8, 32);
    } else {
        if      (nw == 8)  rc = GEN_RTS_L(16, 8);
        else if (nw == 16) rc = GEN_RTS_L(16, 16);
        else               rc = GEN_RTS_L(16, 32);
    }
#undef GEN_RTS_L
    return rc == RAD_OK && hipGetLastError() == hipSuccess ? RAD_OK : GEN_NO(RAD_E_DEVICE);
}
