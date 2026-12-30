/* cputail.hip -- the CPU tail's two kernels (see cputail.h): ct_post after the scatter, ct_merge
 * after the routed down GEMM. Both take only arguments that are the same at every play, so a
 * recorded pass records them like any other dispatch. */
#include <hip/hip_runtime.h>
#include <stdint.h>

#include "cputail.h"

namespace {

constexpr int kPostThreads = 512;

/* Exclusive prefix of `v` over the block, every thread calling; `*tot` gets the sum. */
__device__ int ct_scan(int v, int* s_w, int* tot) {
    const int lane = threadIdx.x % warpSize, wave = threadIdx.x / warpSize;
    const int nw = (blockDim.x + warpSize - 1) / warpSize;
    int x = v;
    for (int d = 1; d < warpSize; d <<= 1) {
        const int y = __shfl_up(x, d, warpSize);
        if (lane >= d) x += y;
    }
    __syncthreads();
    if (lane == warpSize - 1) s_w[wave] = x;
    __syncthreads();
    if (threadIdx.x == 0) {
        int acc = 0;
        for (int w = 0; w < nw; ++w) { const int t = s_w[w]; s_w[w] = acc; acc += t; }
        s_w[32] = acc;
    }
    __syncthreads();
    const int r = x - v + s_w[wave];
    *tot = s_w[32];
    __syncthreads();
    return r;
}

__device__ bool ct_in_pool(uint64_t p, const rad::CtPools& pl) {
    for (int i = 0; i < pl.n; ++i)
        if (p >= pl.lo[i] && p < pl.hi[i]) return true;
    return false;
}

__global__ __launch_bounds__(kPostThreads) void ct_post_k(
    int32_t* __restrict__ eoff, int32_t* __restrict__ sorted, int32_t* __restrict__ inv, int T, int ne, void* const* map,
    rad::CtPools pools, const int8_t* __restrict__ aq, const float* __restrict__ as, int rows,
    int n_embd, int n_as, int top_k, int cap, int check, rad::CtBox* box, const uint32_t* done,
    rad::CtCtl* ctl, int layer, int wq0, int wq1, int wmax) {
    __shared__ int s_sorted[rad::kCtMaxSlots];
    __shared__ int s_w[33];
    __shared__ int s_ok, s_skip;
    const int tid = threadIdx.x;
    /* Skip offloading if the tail is dead or a prior timed-out mailbox is still in flight on the
     * CPU workers; never overwrite `box` until `*done == ctl->ctr` is observed with acquire. */
    if (tid == 0) {
        ctl->layer = layer;
        const int skip = !rad::ct_ctl_try_claim_box(ctl, done);
        s_skip = skip;
        if (skip) ctl->n_list = 0;
    }
    __syncthreads();
    if (s_skip) return;
    for (int i = tid; i < T; i += blockDim.x) s_sorted[i] = sorted[i];
    if (tid == 0) s_ok = map != nullptr && eoff[ne] == T;
    int c0 = 0, cnt = 0, host = 0;
    uint64_t p[4] = { 0, 0, 0, 0 };
    if (tid < ne) {
        c0 = eoff[tid];
        cnt = eoff[tid + 1] - c0;
        if (cnt > 0 && map) {
            host = 1;
            for (int k = 0; k < 4; ++k) {
                void* const* ent = (void* const*)__hip_atomic_load(
                    (uint64_t*)&map[(size_t)tid * 4 + k], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                if (!ent) { host = 0; break; }
                p[k] = (uint64_t)(uintptr_t)*ent;
                if (!ct_in_pool(p[k], pools)) { host = 0; break; }
            }
        }
    }
    __syncthreads();
    if (!s_ok) host = 0;
    int n_host = 0;
    const int hpos = ct_scan(host, s_w, &n_host);
    const int eff = host && hpos < cap && hpos < rad::kCtMaxJobs;
    int nj = 0, nl = 0, row0 = c0, lpos = 0;
    const int j = ct_scan(eff, s_w, &nj);
    if (check) {
        /* Nothing moves: the jobs name the rows where the card writes them too. */
        lpos = ct_scan(eff ? cnt : 0, s_w, &nl);
    } else {
        int vt = 0, ht = 0;
        const int vpre = ct_scan(eff ? 0 : cnt, s_w, &vt);
        lpos = ct_scan(eff ? cnt : 0, s_w, &ht);
        nl = ht;
        if (nj > 0) {
            if (tid < ne) eoff[tid] = vpre;
            if (tid == 0) eoff[ne] = vt;
            if (cnt > 0 && !eff)
                for (int i = 0; i < cnt; ++i) {
                    sorted[vpre + i] = s_sorted[c0 + i];
                    if (inv) inv[s_sorted[c0 + i]] = vpre + i;
                }
            row0 = vt + lpos;
        }
    }
    if (eff) {
        box->jobs[j] = { p[0], p[1], p[2], p[3], tid & 1, row0, cnt, 0 };
        for (int i = 0; i < cnt; ++i) {
            if (!check) {
                sorted[row0 + i] = s_sorted[c0 + i];
                if (inv) inv[s_sorted[c0 + i]] = row0 + i;
            }
            box->slot[row0 + i] = s_sorted[c0 + i];
            ctl->list[lpos + i] = row0 + i;
        }
    }
    if (tid == 0) ctl->n_list = nj > 0 ? nl : 0;
    if (nj > 0) {
        /* The pass's activation rows: n_embd int8 codes and n_as f32 scales each. */
        const int nq = rows * n_embd / 16;
        for (int i = tid; i < nq; i += blockDim.x)
            ((uint4*)box->aq)[i] = ((const uint4*)aq)[i];
        for (int i = tid; i < rows * n_as; i += blockDim.x) box->as[i] = as[i];
        if (tid == 0) {
            box->n_jobs = nj; box->rows = rows; box->top_k = top_k; box->layer = layer;
            box->n_embd = n_embd; box->a_group = n_embd / n_as; box->check = check;
            box->wq0 = wq0; box->wq1 = wq1; box->wmax = wmax;
        }
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0 && nj > 0) {
        const uint32_t s = rad::ct_ctl_next_seq(ctl->ctr);
        ctl->ctr = s;
        __hip_atomic_store(&ctl->in_flight, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_store(&box->seq, s, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

constexpr int kMergeThreads = 256;
constexpr int kMergeBlocks = 16;

__device__ __forceinline__ float ct_bf(uint16_t h) { return __uint_as_float((uint32_t)h << 16); }
__device__ __forceinline__ uint16_t ct_f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
__device__ __forceinline__ int ct_dot16(uint4 a, uint4 w) {
    const uint32_t av[4] = { a.x, a.y, a.z, a.w }, wv[4] = { w.x, w.y, w.z, w.w };
    int s = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int k = 0; k < 4; ++k)
            s += (int)(int8_t)(av[i] >> (8 * k)) * (int)(int8_t)(wv[i] >> (8 * k));
    return s;
}

/* The on-card fallback for one job: the CPU's arithmetic (gate_up, bf16, silu x up, bf16, FWHT128,
 * int8 per 128, down, bf16) by one block, reading the weights over the link. Only after a timeout. */
__device__ void ct_fallback_job(const rad::CtBox* box, const rad::CtJob& jb, float* fb,
                                uint16_t* edn, int n_embd, unsigned char* lds) {
    const int tid = threadIdx.x, nt = blockDim.x;
    const int fc = jb.cls & 1 ? box->wq1 : box->wq0, wmax = box->wmax;
    const int nr = jb.n, top_k = box->top_k, ag = box->a_group, n_as = n_embd / ag;
    const int ash = ag == 256 ? 1 : 0, nb = n_embd / 128, nbk = fc / 128;
    int8_t* s_a = (int8_t*)lds;                                   /* [16][kCtFbEmbd] */
    float*  s_v = (float*)lds;                                    /* [16][kCtFbFf], after phase 1 */
    int8_t* s_q = (int8_t*)(lds + rad::kCtMaxRows * rad::kCtFbEmbd);   /* [16][kCtFbFf] */
    float*  s_as = (float*)(s_q + rad::kCtMaxRows * rad::kCtFbFf);     /* [16][20] */
    float*  s_qs = s_as + rad::kCtMaxRows * (rad::kCtFbEmbd / 128);    /* [16][kCtFbFf/128] */
    for (int r = 0; r < nr; ++r) {
        const int t = box->slot[jb.row0 + r] / top_k;
        const uint4* src = (const uint4*)(box->aq + (size_t)t * n_embd);
        for (int i = tid; i < n_embd / 16; i += nt) ((uint4*)(s_a + r * rad::kCtFbEmbd))[i] = src[i];
        for (int i = tid; i < n_as; i += nt) s_as[r * (rad::kCtFbEmbd / 128) + i] = box->as[t * n_as + i];
    }
    __syncthreads();
    const int8_t* W = (const int8_t*)(uintptr_t)jb.gu;
    const uint16_t* WS = (const uint16_t*)(uintptr_t)jb.gus;
    for (int o = tid; o < 2 * fc; o += nt) {
        float acc[rad::kCtMaxRows];
#pragma unroll
        for (int r = 0; r < rad::kCtMaxRows; ++r) acc[r] = 0.f;
        for (int b = 0; b < nb; ++b) {
            int id[rad::kCtMaxRows];
#pragma unroll
            for (int r = 0; r < rad::kCtMaxRows; ++r) id[r] = 0;
            for (int c = 0; c < 8; ++c) {
                const uint4 w16 = *(const uint4*)(W + (size_t)o * n_embd + b * 128 + c * 16);
#pragma unroll
                for (int r = 0; r < rad::kCtMaxRows; ++r)
                    if (r < nr) id[r] += ct_dot16(*(const uint4*)(s_a + r * rad::kCtFbEmbd + b * 128 + c * 16), w16);
            }
            const float ws = ct_bf(WS[(size_t)o * nb + b]);
#pragma unroll
            for (int r = 0; r < rad::kCtMaxRows; ++r)
                if (r < nr) acc[r] += (float)id[r] * (s_as[r * (rad::kCtFbEmbd / 128) + (b >> ash)] * ws);
        }
        const int col = (o / fc) * wmax + (o % fc);
        for (int r = 0; r < nr; ++r)
            fb[(size_t)(jb.row0 + r) * (2 * rad::kCtFbFf) + col] = ct_bf(ct_f2bf(acc[r]));
    }
    __syncthreads();
    /* silu x up, rotation and quantiser, one thread a (row, 128-block). */
    for (int p = tid; p < nr * nbk; p += nt) {
        const int r = p / nbk, b0 = (p % nbk) * 128;
        const float* g = fb + (size_t)(jb.row0 + r) * (2 * rad::kCtFbFf);
        float* v = s_v + r * rad::kCtFbFf + b0;
        for (int i = 0; i < 128; ++i) {
            const float gt = g[b0 + i], up = g[wmax + b0 + i];
            v[i] = ct_bf(ct_f2bf(gt / (1.0f + __expf(-gt)) * up));
        }
        for (int h = 1; h < 128; h <<= 1)
            for (int i = 0; i < 128; i += 2 * h)
                for (int j = i; j < i + h; ++j) { const float x = v[j], y = v[j + h]; v[j] = x + y; v[j + h] = x - y; }
        float amax = 0.f;
        for (int i = 0; i < 128; ++i) amax = fmaxf(amax, fabsf(v[i]));
        const float sc = amax > 0.f ? amax * (1.0f / 127.0f) : 1.0f, inv = 1.0f / sc;
        for (int i = 0; i < 128; ++i) {
            const float c = fminf(fmaxf(v[i] * inv, -127.f), 127.f);
            s_q[r * rad::kCtFbFf + b0 + i] = (int8_t)__float2int_rn(c);
        }
        s_qs[r * (rad::kCtFbFf / 128) + b0 / 128] = sc;
    }
    __syncthreads();
    const int8_t* D = (const int8_t*)(uintptr_t)jb.dn;
    const uint16_t* DS = (const uint16_t*)(uintptr_t)jb.dns;
    for (int o = tid; o < n_embd; o += nt) {
        float acc[rad::kCtMaxRows];
#pragma unroll
        for (int r = 0; r < rad::kCtMaxRows; ++r) acc[r] = 0.f;
        for (int b = 0; b < nbk; ++b) {
            int id[rad::kCtMaxRows];
#pragma unroll
            for (int r = 0; r < rad::kCtMaxRows; ++r) id[r] = 0;
            for (int c = 0; c < 8; ++c) {
                const uint4 w16 = *(const uint4*)(D + (size_t)o * fc + b * 128 + c * 16);
#pragma unroll
                for (int r = 0; r < rad::kCtMaxRows; ++r)
                    if (r < nr) id[r] += ct_dot16(*(const uint4*)(s_q + r * rad::kCtFbFf + b * 128 + c * 16), w16);
            }
            const float ws = ct_bf(DS[(size_t)o * nbk + b]);
#pragma unroll
            for (int r = 0; r < rad::kCtMaxRows; ++r)
                if (r < nr) acc[r] += (float)id[r] * (s_qs[r * (rad::kCtFbFf / 128) + b] * ws);
        }
        for (int r = 0; r < nr; ++r) edn[(size_t)(jb.row0 + r) * n_embd + o] = ct_f2bf(acc[r]);
    }
    __syncthreads();
}

constexpr int kFbLds = rad::kCtMaxRows * rad::kCtFbEmbd + rad::kCtMaxRows * rad::kCtFbFf +
                       4 * rad::kCtMaxRows * (rad::kCtFbEmbd / 128 + rad::kCtFbFf / 128);

__global__ __launch_bounds__(kMergeThreads) void ct_merge_k(rad::CtCtl* ctl, const uint32_t* done,
                                                          const uint16_t* plane, uint16_t* edn,
                                                          int n_embd, int check,
                                                          rad::CtStats* host_st,
                                                          const rad::CtBox* box, float* fb,
                                                          unsigned long long limit,
                                                          int max_timeouts) {
    const int n = ctl->n_list;
    if (n <= 0) return;
    const uint32_t want = ctl->ctr;
    __shared__ int s_ok;
    __shared__ double s_d2[kMergeThreads / 32], s_r2[kMergeThreads / 32], s_mx[kMergeThreads / 32];
    __shared__ __attribute__((aligned(16))) unsigned char s_lds[kFbLds];
    if (threadIdx.x == 0) {
        int ok = 1;
        /* Elect whichever workgroup SPI schedules first as leader so low-CU or contended GPUs
         * never deadlock waiting on an unscheduled blockIdx.x == 0. */
        const bool leader = (__hip_atomic_exchange(&ctl->verdict_claim, want, __ATOMIC_ACQ_REL,
                                                   __HIP_MEMORY_SCOPE_AGENT) != want);
        if (leader) {
            /* The leader waits for the CPU and tells the others, so every block takes the same path. */
            const uint64_t t0 = wall_clock64();
            uint64_t t1 = t0;
            while (__hip_atomic_load(done, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != want) {
                t1 = wall_clock64();
                if (t1 - t0 > limit) { ok = 0; break; }
                __builtin_amdgcn_s_sleep(8);
            }
            if (ok) {
                __hip_atomic_store(&ctl->in_flight, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            } else {
                /* `ctl->in_flight` stays 1, so subsequent `ct_post_k` calls skip offloading until
                 * late CPU workers finish this mailbox and publish `*done == want`. */
                rad::ct_ctl_timeout(ctl, host_st, (uint32_t)box->n_jobs, (unsigned long long)(t1 - t0),
                                    limit, !check && !fb, max_timeouts);
            }
            __hip_atomic_store(&ctl->verdict_ok, (uint32_t)ok, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&ctl->verdict_seq, want, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        } else {
            while (__hip_atomic_load(&ctl->verdict_seq, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) != want)
                __builtin_amdgcn_s_sleep(1);
            ok = (int)__hip_atomic_load(&ctl->verdict_ok, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        s_ok = ok;
    }
    __syncthreads();
    __threadfence_system();
    const int w64 = n_embd / 4;
    if (!s_ok) {
        /* Late CPU: in check mode the card already computed these rows; otherwise compute them. */
        if (check) return;
        /* No fallback buffer: a form the card cannot recompute (rescue). The rows stay without
         * the CPU's values, and CtStats::lost has the step loop fail the requests. */
        if (!fb) return;
        const int nj = box->n_jobs;
        for (int j = blockIdx.x; j < nj; j += gridDim.x) {
            const rad::CtJob jb = box->jobs[j];
            ct_fallback_job(box, jb, fb, edn, n_embd, s_lds);
        }
        return;
    }
    if (!check) {
        for (int r = blockIdx.x; r < n; r += gridDim.x) {
            const int row = ctl->list[r];
            const uint64_t* src = (const uint64_t*)(plane + (size_t)row * n_embd);
            uint64_t* dst = (uint64_t*)(edn + (size_t)row * n_embd);
            for (int w = threadIdx.x; w < w64; w += blockDim.x)
                dst[w] = __hip_atomic_load(src + w, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        }
        return;
    }
    /* Check: one block (the launcher's grid), compare the CPU's rows with the card's. */
    double d2 = 0, r2 = 0, mx = 0;
    for (int r = 0; r < n; ++r) {
        const int row = ctl->list[r];
        const uint16_t* src = plane + (size_t)row * n_embd;
        const uint16_t* ref = edn + (size_t)row * n_embd;
        for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
            const uint16_t a = __hip_atomic_load(src + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            const float fa = __uint_as_float((uint32_t)a << 16);
            const float fb2 = __uint_as_float((uint32_t)ref[i] << 16);
            const double d = (double)fa - (double)fb2;
            d2 += d * d;
            r2 += (double)fb2 * fb2;
            if (fabs(d) > mx) mx = fabs(d);
        }
    }
    for (int o = warpSize / 2; o > 0; o >>= 1) {
        d2 += __shfl_down(d2, o, warpSize);
        r2 += __shfl_down(r2, o, warpSize);
        mx = fmax(mx, __shfl_down(mx, o, warpSize));
    }
    const int lane = threadIdx.x % warpSize, wave = threadIdx.x / warpSize;
    if (lane == 0) { s_d2[wave] = d2; s_r2[wave] = r2; s_mx[wave] = mx; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < (int)(blockDim.x / warpSize); ++w) {
            d2 += s_d2[w]; r2 += s_r2[w]; mx = fmax(mx, s_mx[w]);
        }
        rad::CtStats& st = ctl->st;
        st.sum_d2 += d2;
        st.sum_r2 += r2;
        if (mx > st.max_abs) st.max_abs = mx;
        st.checked_rows += (unsigned long long)n;
        __hip_atomic_store(&host_st->sum_d2, st.sum_d2, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(&host_st->sum_r2, st.sum_r2, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(&host_st->max_abs, st.max_abs, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(&host_st->checked_rows, st.checked_rows, __ATOMIC_RELAXED,
                           __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

}  // namespace

extern "C" int rad_ct_wall_clock_khz(int device) {
    int khz = 0;
    if (hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, device) == hipSuccess &&
        khz > 0)
        return khz;
    return 100000;
}

extern "C" int rad_ct_pci_bus_id(int device, char* buf, int n) {
    buf[0] = 0;
    return hipDeviceGetPCIBusId(buf, n, device) == hipSuccess && buf[0] ? 0 : -1;
}

extern "C" int rad_ct_post_launch(int32_t* eoff, int32_t* sorted, int32_t* inv, int T, int ne, void* const* map,
                                  rad::CtPools pools, const int8_t* aq, const float* as, int rows,
                                  int n_embd, int n_as, int top_k, int cap, int check,
                                  rad::CtBox* box, const uint32_t* done, rad::CtCtl* ctl, int layer,
                                  int wq0, int wq1, int wmax, void* stream) {
    if (ne > kPostThreads || T > rad::kCtMaxSlots || rows > rad::kCtMaxRows ||
        n_embd > rad::kCtMaxEmbd || n_embd % 16)
        return -1;
    hipLaunchKernelGGL(ct_post_k, dim3(1), dim3(kPostThreads), 0, (hipStream_t)stream, eoff, sorted, inv, T,
                       ne, map, pools, aq, as, rows, n_embd, n_as, top_k, cap, check, box, done, ctl,
                       layer, wq0, wq1, wmax);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

extern "C" int rad_ct_merge_launch(rad::CtCtl* ctl, const uint32_t* done, const uint16_t* plane,
                                   uint16_t* edn, int n_embd, int check, rad::CtStats* host_st,
                                   const rad::CtBox* box, float* fb, unsigned long long limit,
                                   int max_timeouts, void* stream) {
    if (n_embd % 4 || n_embd > rad::ct_merge_max_embd(fb != nullptr)) return -1;
    hipLaunchKernelGGL(ct_merge_k, dim3(check ? 1 : kMergeBlocks), dim3(kMergeThreads), 0,
                       (hipStream_t)stream, ctl, done, plane, edn, n_embd, check, host_st, box, fb,
                       limit, max_timeouts);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}
