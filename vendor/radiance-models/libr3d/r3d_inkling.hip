/* r3d_inkling.hip -- Inkling 2's drafter-side fusions, ported from libr4d/r4d_inkling.hip for
 * RDNA3: loop_ctl (two chained launches), loop_ctl_blend, plane_copy, kv_clip_norm_store (bf16 and
 * int8 caches) and qr_l2_clip. Verbatim but for the r4d_ -> r3d_ rename and the launch path:
 * libr4d's r4d_emit (typed hipLaunchKernel with a dispatch trace) becomes this unit's own
 * ink_emit, the same conversion without the trace; the wave sums are libr3d's wave_sum /
 * r3d_xor_sum, which are the same DPP butterflies as libr4d's, so a row's bytes do not depend on
 * the plugin. The chained form keeps libr4d's `r4dchain` tag spelling (r3dh_chain.h) so the engine
 * recognises a chained dispatch; the plain form is HaloUnchained. attn_res_mix3/mix4 live in the
 * Qwen4-specific DFlash2 fusions are omitted here.
 *
 *   - loop_ctl: fuses all 12 core controller ops (two RMS norms, down projection into f32 scratch,
 *     gain/forget projections, tanh softcap, and gated blend) into two chained launches at M <= 16.
 *   - loop_ctl_blend: fuses the 7 elementwise ops after gain/forget GEMMs at M > 16.
 *   - plane_copy: copies the first M = ref->shape[0] rows of src to dst without host-side fills
 *     of ones, supporting rank-2 [M, n] and rank-3 [1, MT, n] planes.
 *   - kv_clip_norm_store: fuses k l2_clip + v weightless rmsnorm + kv_store (bf16/i8) in 1 wave/head.
 *   - qr_l2_clip: fuses q l2_clip + r l2_clip (with optional position tau) in 1 launch.
 */
#include "r3d.h"
#include "r3d_args.h"
#include "r3d_common.h"
#include "r3d_codecs.h"
#include "r3d_launch.h"
#include "r3dh_chain.h"
#include "rad_plugin.h"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <tuple>

namespace {

/* The typed launch path, as libr4d's r4d_emit minus its dispatch log and trace: the arguments are
 * converted to the kernel's declared parameter types, so a `long long` passed for a `uint32_t`
 * slot cannot corrupt later arguments. */
template <class... P, class... A>
static int ink_emit(RadStream stream, void (*kernel)(P...), dim3 grid, dim3 block,
                    uint32_t shared_bytes, const A&... args) {
    static_assert(sizeof...(P) == sizeof...(A),
                  "a kernel argument list must match the kernel's parameter list");
    const void* func = (const void*)kernel;
    std::tuple<P...> vals(static_cast<P>(args)...);
    void* params[sizeof...(P) + 1];
    std::apply([&](P&... v) {
        int i = 0;
        ((params[i++] = (void*)&v), ...);
    }, vals);
    params[sizeof...(P)] = nullptr;
    return hipLaunchKernel(func, grid, block, params, shared_bytes,
                           (hipStream_t)stream) == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

#ifndef R3D_INK_EMIT
#define R3D_INK_EMIT(stream, kernel, grid, block, lds, ...) \
    ink_emit((stream), (kernel), (grid), (block), (uint32_t)(lds), __VA_ARGS__)
#endif

/* LDS-only barrier, as libr4d's and libhalo's: __syncthreads() would emit a workgroup-scope
 * global fence on both sides, which on RDNA3 discards the L0/L1 lines the next tile's loads
 * would hit. These barriers order LDS traffic only. */
__device__ __forceinline__ void lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}


#define R3D_INK_CHK() do { hipError_t e_ = hipGetLastError();                        \
                           if (e_ != hipSuccess) return R3D_NO(RAD_E_DEVICE); } while (0)

constexpr long long kLoopCtlMaxM    = 16;
constexpr long long kLoopCtlMaxN    = 8192;
constexpr long long kLoopCtlMaxRank = 256;

__device__ __forceinline__ uint4 ink_ld_u4(const void* p) {
    return *(const uint4*)p;
}

__device__ __forceinline__ void ink_st_u4(void* p, uint4 v) {
    *(uint4*)p = v;
}

/* ---- loop_ctl: Kernel 1 (RMS norms into LDS + down projection to f32 scratch) ---------------- */

constexpr int kDownWaves = 8;
constexpr int kDownThr   = kDownWaves * 32;   /* 256 threads */
constexpr int kDownPre   = 4;                 /* weight chunks a lane loads ahead of the norms */

template <bool VEC8>
__device__ __forceinline__ void loop_ctl_down_body(
    const uint16_t* __restrict__ x, long long x_ld,
    const uint16_t* __restrict__ msg, long long msg_ld,
    const uint16_t* __restrict__ w_dx, long long wdx_ld,
    float* __restrict__ scratch, int n, int rank, float eps) {
    __shared__ float s_ws[2][kDownWaves];
    R3D_DYN_LDS(uint4, s_nm_u4);
    uint16_t* s_nx = (uint16_t*)s_nm_u4;
    uint16_t* s_nm = s_nx + n;

    const int m = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const uint16_t* xr = x + (long long)m * x_ld;
    const uint16_t* mr = msg + (long long)m * msg_ld;

    /* The wave's first kDownPre weight chunks load before the norms, which they do not depend on,
     * so their latency hides behind the two passes over x and msg. */
    const int r = (int)blockIdx.y * kDownWaves + wave;
    const uint16_t* wx = w_dx + (long long)(r < rank ? r : 0) * wdx_ld;
    const uint16_t* wm = wx + n;
    uint4 pw_x[kDownPre], pw_m[kDownPre];
    if constexpr (VEC8) {
#pragma unroll
        for (int p = 0; p < kDownPre; ++p) {
            const int c = lane * 8 + p * 256;
            if (r < rank && c < n) {
                pw_x[p] = ink_ld_u4(wx + c);
                pw_m[p] = ink_ld_u4(wm + c);
            }
        }
    }

    float sx = 0.0f, sm = 0.0f;
    if constexpr (VEC8) {
        for (int c = tid * 8; c < n; c += kDownThr * 8) {
            const uint4 vx = ink_ld_u4(xr + c);
            const uint4 vm = ink_ld_u4(mr + c);
            const uint32_t ax[4] = { vx.x, vx.y, vx.z, vx.w };
            const uint32_t am[4] = { vm.x, vm.y, vm.z, vm.w };
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float x0 = bf16w_lo(ax[p]), x1 = bf16w_hi(ax[p]);
                const float m0 = bf16w_lo(am[p]), m1 = bf16w_hi(am[p]);
                sx += x0 * x0 + x1 * x1;
                sm += m0 * m0 + m1 * m1;
            }
        }
    } else {
        for (int c = tid; c < n; c += kDownThr) {
            const float xv = bf16_to_f32(xr[c]);
            const float mv = bf16_to_f32(mr[c]);
            sx += xv * xv;
            sm += mv * mv;
        }
    }
    sx = wave_sum(sx);
    sm = wave_sum(sm);
    if (lane == 0) {
        s_ws[0][wave] = sx;
        s_ws[1][wave] = sm;
    }
    lds_barrier();

    float sx_tot = 0.0f, sm_tot = 0.0f;
#pragma unroll
    for (int w = 0; w < kDownWaves; ++w) {
        sx_tot += s_ws[0][w];
        sm_tot += s_ws[1][w];
    }
    const float rx = rsqrtf(sx_tot / (float)n + eps);
    const float rm = rsqrtf(sm_tot / (float)n + eps);
    if constexpr (VEC8) {
        for (int c = tid * 8; c < n; c += kDownThr * 8) {
            const uint4 vx = ink_ld_u4(xr + c);
            const uint4 vm = ink_ld_u4(mr + c);
            const uint32_t ax[4] = { vx.x, vx.y, vx.z, vx.w };
            const uint32_t am[4] = { vm.x, vm.y, vm.z, vm.w };
            uint32_t nx[4], nm[4];
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                nx[p] = (uint32_t)f32_to_bf16(bf16w_lo(ax[p]) * rx) |
                        ((uint32_t)f32_to_bf16(bf16w_hi(ax[p]) * rx) << 16);
                nm[p] = (uint32_t)f32_to_bf16(bf16w_lo(am[p]) * rm) |
                        ((uint32_t)f32_to_bf16(bf16w_hi(am[p]) * rm) << 16);
            }
            ink_st_u4(s_nx + c, make_uint4(nx[0], nx[1], nx[2], nx[3]));
            ink_st_u4(s_nm + c, make_uint4(nm[0], nm[1], nm[2], nm[3]));
        }
    } else {
        for (int c = tid; c < n; c += kDownThr) {
            s_nx[c] = f32_to_bf16(bf16_to_f32(xr[c]) * rx);
            s_nm[c] = f32_to_bf16(bf16_to_f32(mr[c]) * rm);
        }
    }
    lds_barrier();

    if (r < rank) {
        float dot = 0.0f;
        if constexpr (VEC8) {
            auto acc = [&](int c, uint4 vw_x, uint4 vw_m) {
                const uint4 vx = ink_ld_u4(s_nx + c);
                const uint4 vm = ink_ld_u4(s_nm + c);
                const uint32_t ax[4] = { vw_x.x, vw_x.y, vw_x.z, vw_x.w };
                const uint32_t bx[4] = { vx.x, vx.y, vx.z, vx.w };
                const uint32_t am[4] = { vw_m.x, vw_m.y, vw_m.z, vw_m.w };
                const uint32_t bm[4] = { vm.x, vm.y, vm.z, vm.w };
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    dot += bf16w_lo(ax[p]) * bf16w_lo(bx[p]) +
                           bf16w_hi(ax[p]) * bf16w_hi(bx[p]) +
                           bf16w_lo(am[p]) * bf16w_lo(bm[p]) +
                           bf16w_hi(am[p]) * bf16w_hi(bm[p]);
                }
            };
#pragma unroll
            for (int p = 0; p < kDownPre; ++p) {
                const int c = lane * 8 + p * 256;
                if (c < n) acc(c, pw_x[p], pw_m[p]);
            }
            for (int c = lane * 8 + kDownPre * 256; c < n; c += 256)
                acc(c, ink_ld_u4(wx + c), ink_ld_u4(wm + c));
        } else {
            for (int c = lane; c < n; c += 32) {
                dot += bf16_to_f32(wx[c]) * bf16_to_f32(s_nx[c]);
                dot += bf16_to_f32(wm[c]) * bf16_to_f32(s_nm[c]);
            }
        }
        dot = wave_sum(dot);
        if (lane == 0) scratch[(long long)m * rank + r] = bf16_to_f32(f32_to_bf16(dot));
    }
}

template <bool VEC8, class CH>
__global__ __launch_bounds__(kDownThr) void loop_ctl_down_kernel(
    const uint16_t* __restrict__ x, long long x_ld,
    const uint16_t* __restrict__ msg, long long msg_ld,
    const uint16_t* __restrict__ w_dx, long long wdx_ld,
    float* __restrict__ scratch, int n, int rank, float eps) {
    if (CH::on) r3dh_chain_wait();
    loop_ctl_down_body<VEC8>(x, x_ld, msg, msg_ld, w_dx, wdx_ld, scratch, n, rank, eps);
    if (CH::on) r3dh_chain_done();
}

/* ---- loop_ctl: Kernel 2 (gain/forget projections + tanh + blend) ---------------------------- */

constexpr int kApplyCols  = 16;
constexpr int kApplyLanes = 8;
constexpr int kApplyThr   = kApplyCols * kApplyLanes;   /* 128 threads */

template <bool VEC64>
__device__ __forceinline__ void loop_ctl_apply_body(
    const uint16_t* __restrict__ x, long long x_ld,
    const uint16_t* __restrict__ msg, long long msg_ld,
    const uint16_t* __restrict__ wg, long long wg_ld,
    const uint16_t* __restrict__ wf, long long wf_ld,
    const float* __restrict__ scratch,
    uint16_t* __restrict__ y, long long y_ld,
    int n, int rank) {
    __shared__ float s_g[kLoopCtlMaxRank];
    const int m = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    for (int k = tid; k < rank; k += kApplyThr) s_g[k] = scratch[(long long)m * rank + k];
    lds_barrier();

    const int col = (int)blockIdx.y * kApplyCols + (tid / kApplyLanes);
    const int lk = tid & (kApplyLanes - 1);
    if (col >= n) return;

    const uint16_t* wgr = wg + (long long)col * wg_ld;
    const uint16_t* wfr = wf + (long long)col * wf_ld;
    float gp = 0.0f, fp = 0.0f;

    if constexpr (VEC64) {
        for (int k0 = 0; k0 < rank; k0 += 64) {
            const uint4 vg = ink_ld_u4(wgr + k0 + lk * 8);
            const uint4 vf = ink_ld_u4(wfr + k0 + lk * 8);
            const uint32_t g4[4] = { vg.x, vg.y, vg.z, vg.w };
            const uint32_t f4[4] = { vf.x, vf.y, vf.z, vf.w };
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int k = k0 + lk * 8 + p * 2;
                const float g0 = s_g[k + 0], g1 = s_g[k + 1];
                gp += bf16_to_f32((uint16_t)(g4[p] & 0xffffu)) * g0 +
                      bf16_to_f32((uint16_t)(g4[p] >> 16)) * g1;
                fp += bf16_to_f32((uint16_t)(f4[p] & 0xffffu)) * g0 +
                      bf16_to_f32((uint16_t)(f4[p] >> 16)) * g1;
            }
        }
    } else {
        for (int k = lk; k < rank; k += kApplyLanes) {
            const float gv = s_g[k];
            gp += bf16_to_f32(wgr[k]) * gv;
            fp += bf16_to_f32(wfr[k]) * gv;
        }
    }

    gp = r3d_xor_sum<kApplyLanes>(gp);
    fp = r3d_xor_sum<kApplyLanes>(fp);
    if (lk == 0) {
        const float gp_r = bf16_to_f32(f32_to_bf16(gp));
        const float fp_r = bf16_to_f32(f32_to_bf16(fp));
        const float gt = bf16_to_f32(f32_to_bf16(tanhf(gp_r)));
        const float ft = bf16_to_f32(f32_to_bf16(tanhf(fp_r)));
        const float xv = bf16_to_f32(x[(long long)m * x_ld + col]);
        const float mv = bf16_to_f32(msg[(long long)m * msg_ld + col]);
        y[(long long)m * y_ld + col] = f32_to_bf16((1.0f - ft) * xv + gt * mv);
    }
}

template <bool VEC64, class CH>
__global__ __launch_bounds__(kApplyThr) void loop_ctl_apply_kernel(
    const uint16_t* __restrict__ x, long long x_ld,
    const uint16_t* __restrict__ msg, long long msg_ld,
    const uint16_t* __restrict__ wg, long long wg_ld,
    const uint16_t* __restrict__ wf, long long wf_ld,
    const float* __restrict__ scratch,
    uint16_t* __restrict__ y, long long y_ld,
    int n, int rank) {
    if (CH::on) r3dh_chain_wait();
    loop_ctl_apply_body<VEC64>(x, x_ld, msg, msg_ld, wg, wg_ld, wf, wf_ld, scratch, y, y_ld, n, rank);
    if (CH::on) r3dh_chain_done();
}

/* ---- loop_ctl_blend: prefill elementwise fusion --------------------------------------------- */

template <bool VEC8, class CH>
__global__ __launch_bounds__(256) void loop_ctl_blend_kernel(
    const uint16_t* __restrict__ x, long long x_ld,
    const uint16_t* __restrict__ msg, long long msg_ld,
    const uint16_t* __restrict__ gp, long long gp_ld,
    const uint16_t* __restrict__ fp, long long fp_ld,
    uint16_t* __restrict__ y, long long y_ld,
    long long M, int n) {
    if (CH::on) r3dh_chain_wait();
    if constexpr (VEC8) {
        const int c8 = (int)(blockIdx.x * 256u + threadIdx.x) * 8;
        if (c8 < n) {
            for (long long m = (long long)blockIdx.y; m < M; m += (long long)gridDim.y) {
                const uint4 vx  = ink_ld_u4(x + m * x_ld + c8);
                const uint4 vm  = ink_ld_u4(msg + m * msg_ld + c8);
                const uint4 vgp = ink_ld_u4(gp + m * gp_ld + c8);
                const uint4 vfp = ink_ld_u4(fp + m * fp_ld + c8);
                const uint32_t xs[4] = { vx.x, vx.y, vx.z, vx.w };
                const uint32_t ms[4] = { vm.x, vm.y, vm.z, vm.w };
                const uint32_t gs[4] = { vgp.x, vgp.y, vgp.z, vgp.w };
                const uint32_t fs[4] = { vfp.x, vfp.y, vfp.z, vfp.w };
                uint32_t out[4];
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float gt0 = bf16_to_f32(f32_to_bf16(tanhf(bf16w_lo(gs[p]))));
                    const float ft0 = bf16_to_f32(f32_to_bf16(tanhf(bf16w_lo(fs[p]))));
                    const float y0  = (1.0f - ft0) * bf16w_lo(xs[p]) + gt0 * bf16w_lo(ms[p]);
                    const float gt1 = bf16_to_f32(f32_to_bf16(tanhf(bf16w_hi(gs[p]))));
                    const float ft1 = bf16_to_f32(f32_to_bf16(tanhf(bf16w_hi(fs[p]))));
                    const float y1  = (1.0f - ft1) * bf16w_hi(xs[p]) + gt1 * bf16w_hi(ms[p]);
                    out[p] = bf16x2_rne(y0, y1);
                }
                ink_st_u4(y + m * y_ld + c8, make_uint4(out[0], out[1], out[2], out[3]));
            }
        }
    } else {
        const int c = (int)(blockIdx.x * 256u + threadIdx.x);
        if (c < n) {
            for (long long m = (long long)blockIdx.y; m < M; m += (long long)gridDim.y) {
                const float xv = bf16_to_f32(x[m * x_ld + c]);
                const float mv = bf16_to_f32(msg[m * msg_ld + c]);
                const float gt = bf16_to_f32(f32_to_bf16(tanhf(bf16_to_f32(gp[m * gp_ld + c]))));
                const float ft = bf16_to_f32(f32_to_bf16(tanhf(bf16_to_f32(fp[m * fp_ld + c]))));
                y[m * y_ld + c] = f32_to_bf16((1.0f - ft) * xv + gt * mv);
            }
        }
    }
    if (CH::on) r3dh_chain_done();
}

/* ---- plane_copy: row-count-guided copy for [M, n] and [1, MT, n] planes --------------------- */

template <bool VEC8, class CH>
__global__ __launch_bounds__(256) void plane_copy_kernel(
    const uint16_t* __restrict__ src, long long s_ld,
    uint16_t* __restrict__ dst, long long d_ld,
    long long M, int n) {
    if (CH::on) r3dh_chain_wait();
    if constexpr (VEC8) {
        const int c8 = (int)(blockIdx.x * 256u + threadIdx.x) * 8;
        if (c8 < n) {
            for (long long m = (long long)blockIdx.y; m < M; m += (long long)gridDim.y) {
                const uint4 v = ink_ld_u4(src + m * s_ld + c8);
                ink_st_u4(dst + m * d_ld + c8, v);
            }
        }
    } else {
        const int c = (int)(blockIdx.x * 256u + threadIdx.x);
        if (c < n) {
            for (long long m = (long long)blockIdx.y; m < M; m += (long long)gridDim.y)
                dst[m * d_ld + c] = src[m * s_ld + c];
        }
    }
    if (CH::on) r3dh_chain_done();
}

bool plane_view(const RadTensor* t, long long n, long long* rows_out, long long* ld_out) {
    if (!t || !t->data || t->dtype != RAD_BF16) return false;
    if (t->rank == 2) {
        if (t->shape[1] != n || t->stride[1] != 1 || t->stride[0] < n) return false;
        *rows_out = t->shape[0];
        *ld_out = t->stride[0];
        return true;
    }
    if (t->rank == 3) {
        if (t->shape[0] != 1 || t->shape[2] != n || t->stride[2] != 1 || t->stride[1] < n)
            return false;
        *rows_out = t->shape[1];
        *ld_out = t->stride[1];
        return true;
    }
    return false;
}

/* ---- kv_clip_norm_store: K l2_clip + V weightless rmsnorm + paged KV store ------------------ */

template <bool KV_I8, int MAX_E>
__device__ __forceinline__ void kv_clip_norm_store_body(
    const uint16_t* __restrict__ k, long long k_ld,
    const uint16_t* __restrict__ v, long long v_ld,
    const int32_t* __restrict__ slot,
    void* __restrict__ kv, long long kv_s0, long long kv_s1, long long kv_s2,
    long long T, uint32_t head_dim, uint32_t n_blocks, uint32_t block_size,
    float threshold, float eps) {
    const int lane = (int)threadIdx.x;
    const uint32_t h = (uint32_t)blockIdx.x;
    const float inv_n = 1.0f / (float)head_dim;

    for (long long t = (long long)blockIdx.y; t < T; t += (long long)gridDim.y) {
        const int32_t s = slot[t];
        if (s < 0 || (uint32_t)s / block_size >= n_blocks) continue;

        const uint16_t* kr = k + t * k_ld + (long long)h * head_dim;
        const uint16_t* vr = v + t * v_ld + (long long)h * head_dim;
        float kv_f[MAX_E], vv_f[MAX_E];
        float ss_k = 0.0f, ss_v = 0.0f;
#pragma unroll
        for (int e = 0; e < MAX_E; ++e) {
            const int d = lane + e * 32;
            const bool active = (uint32_t)d < head_dim;
            const float kf = active ? bf16_to_f32(kr[d]) : 0.0f;
            const float vf = active ? bf16_to_f32(vr[d]) : 0.0f;
            kv_f[e] = kf;
            vv_f[e] = vf;
            ss_k += kf * kf;
            ss_v += vf * vf;
        }
        ss_k = wave_sum(ss_k);
        ss_v = wave_sum(ss_v);
        const float fk = fminf(1.0f, threshold / (sqrtf(ss_k) + 1e-6f));
        const float rv = rsqrtf(ss_v * inv_n + eps);

        const uint32_t blk = (uint32_t)s / block_size;
        const uint32_t off = (uint32_t)s % block_size;
        const size_t base = (size_t)blk * (size_t)kv_s0 + (size_t)h * (size_t)kv_s1 +
                            (size_t)off * (size_t)kv_s2;

        if constexpr (!KV_I8) {
            uint16_t* dst = (uint16_t*)kv + base;
#pragma unroll
            for (int e = 0; e < MAX_E; ++e) {
                const int d = lane + e * 32;
                if ((uint32_t)d < head_dim) {
                    dst[d]            = f32_to_bf16(kv_f[e] * fk);
                    dst[head_dim + d] = f32_to_bf16(vv_f[e] * rv);
                }
            }
        } else {
            float km = 0.0f, vm = 0.0f;
#pragma unroll
            for (int e = 0; e < MAX_E; ++e) {
                const int d = lane + e * 32;
                if ((uint32_t)d < head_dim) {
                    kv_f[e] = bf16_to_f32(f32_to_bf16(kv_f[e] * fk));
                    vv_f[e] = bf16_to_f32(f32_to_bf16(vv_f[e] * rv));
                    km = fmaxf(km, fabsf(kv_f[e]));
                    vm = fmaxf(vm, fabsf(vv_f[e]));
                }
            }
            km = wave_max(km);
            vm = wave_max(vm);
            const _Float16 k16 = (_Float16)fminf(km / 127.0f, 515.0f);
            const _Float16 v16 = (_Float16)fminf(vm / 127.0f, 515.0f);
            const float ksc = (float)k16;
            const float vsc = (float)v16;
            uint8_t* dst = (uint8_t*)kv + base;
#pragma unroll
            for (int e = 0; e < MAX_E; ++e) {
                const int d = lane + e * 32;
                if ((uint32_t)d < head_dim) {
                    const float kr_f = ksc > 0.0f ? rintf(kv_f[e] / ksc) : 0.0f;
                    const float vr_f = vsc > 0.0f ? rintf(vv_f[e] / vsc) : 0.0f;
                    dst[d]            = (uint8_t)(int8_t)(int)fminf(fmaxf(kr_f, -127.0f), 127.0f);
                    dst[head_dim + d] = (uint8_t)(int8_t)(int)fminf(fmaxf(vr_f, -127.0f), 127.0f);
                }
            }
            if (lane == 0) {
                *(uint16_t*)(dst + 2 * head_dim)     = __builtin_bit_cast(uint16_t, k16);
                *(uint16_t*)(dst + 2 * head_dim + 2) = __builtin_bit_cast(uint16_t, v16);
            }
        }
    }
}

template <bool KV_I8, int MAX_E, class CH>
__global__ __launch_bounds__(32) void kv_clip_norm_store_kernel(
    const uint16_t* __restrict__ k, long long k_ld,
    const uint16_t* __restrict__ v, long long v_ld,
    const int32_t* __restrict__ slot,
    void* __restrict__ kv, long long kv_s0, long long kv_s1, long long kv_s2,
    long long T, uint32_t head_dim, uint32_t n_blocks, uint32_t block_size,
    float threshold, float eps) {
    if (CH::on) r3dh_chain_wait();
    kv_clip_norm_store_body<KV_I8, MAX_E>(k, k_ld, v, v_ld, slot, kv, kv_s0, kv_s1, kv_s2,
                                          T, head_dim, n_blocks, block_size, threshold, eps);
    if (CH::on) r3dh_chain_done();
}

/* ---- qr_l2_clip: fused Q and R per-group L2 clip with optional position tau ----------------- */

__device__ __forceinline__ void qr_l2_clip_body(
    const uint16_t* __restrict__ xq, long long xq_ld, const uint16_t* __restrict__ wq,
    const uint16_t* __restrict__ xr, long long xr_ld, const uint16_t* __restrict__ wr,
    uint16_t* __restrict__ yq, long long yq_ld,
    uint16_t* __restrict__ yr, long long yr_ld,
    const int32_t* __restrict__ pos,
    long long T, int gq_cnt, int gq_sz, float thrq, int gr_sz, float thrr,
    float inv_floor, float alpha) {
    const int lane = (int)threadIdx.x;
    const int g_idx = (int)blockIdx.x;
    const bool is_q = g_idx < gq_cnt;
    const int g     = is_q ? g_idx : (g_idx - gq_cnt);
    const uint16_t* const src = is_q ? xq : xr;
    const long long s_ld      = is_q ? xq_ld : xr_ld;
    const uint16_t* const w   = (is_q ? wq : wr) + (long long)g * (is_q ? gq_sz : gr_sz);
    uint16_t* const dst       = is_q ? yq : yr;
    const long long d_ld      = is_q ? yq_ld : yr_ld;
    const int grp             = is_q ? gq_sz : gr_sz;
    const float thr           = is_q ? thrq : thrr;
    const long long off_c     = (long long)g * grp;

    for (long long t = (long long)blockIdx.y; t < T; t += (long long)gridDim.y) {
        float tau = 1.0f;
        if (pos && alpha != 0.0f) {
            const float arg = fmaxf(1.0f, ((float)pos[t] + 1.0f) * inv_floor);
            tau = 1.0f + alpha * logf(arg);
        }
        const uint16_t* srow = src + t * s_ld + off_c;
        uint16_t* drow       = dst + t * d_ld + off_c;
        if (grp <= 256) {
            float vals[8];
            float ss = 0.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int i = lane + e * 32;
                const float v = i < grp ? bf16_to_f32(srow[i]) * bf16_to_f32(w[i]) : 0.0f;
                vals[e] = v;
                ss += v * v;
            }
            ss = wave_sum(ss);
            const float sc = fminf(1.0f, thr / (sqrtf(ss) + 1e-6f)) * tau;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int i = lane + e * 32;
                if (i < grp) drow[i] = f32_to_bf16(vals[e] * sc);
            }
        } else {
            float ss = 0.0f;
            for (int i = lane; i < grp; i += 32) {
                const float v = bf16_to_f32(srow[i]) * bf16_to_f32(w[i]);
                ss += v * v;
            }
            ss = wave_sum(ss);
            const float sc = fminf(1.0f, thr / (sqrtf(ss) + 1e-6f)) * tau;
            for (int i = lane; i < grp; i += 32) {
                const float v = bf16_to_f32(srow[i]) * bf16_to_f32(w[i]);
                drow[i] = f32_to_bf16(v * sc);
            }
        }
    }
}

template <class CH>
__global__ __launch_bounds__(32) void qr_l2_clip_kernel(
    const uint16_t* __restrict__ xq, long long xq_ld, const uint16_t* __restrict__ wq,
    const uint16_t* __restrict__ xr, long long xr_ld, const uint16_t* __restrict__ wr,
    uint16_t* __restrict__ yq, long long yq_ld,
    uint16_t* __restrict__ yr, long long yr_ld,
    const int32_t* __restrict__ pos,
    long long T, int gq_cnt, int gq_sz, float thrq, int gr_sz, float thrr,
    float inv_floor, float alpha) {
    if (CH::on) r3dh_chain_wait();
    qr_l2_clip_body(xq, xq_ld, wq, xr, xr_ld, wr, yq, yq_ld, yr, yr_ld, pos,
                    T, gq_cnt, gq_sz, thrq, gr_sz, thrr, inv_floor, alpha);
    if (CH::on) r3dh_chain_done();
}

}  // namespace


extern "C" int64_t r3d_rad_loop_ctl_scratch(const RadArgs* a) {
    const long long M    = r3d_geti_or(a, "M", 0);
    const long long rank = r3d_geti_or(a, "rank", 0);
    if (M <= 0 || M > kLoopCtlMaxM || rank <= 0 || rank > kLoopCtlMaxRank) return 0;
    return M * rank * (long long)sizeof(float);
}

extern "C" int r3d_rad_loop_ctl(const RadArgs* a, RadStream stream) {
    const RadTensor* x   = r3d_opt(a, 0);
    const RadTensor* msg = r3d_opt(a, 1);
    const RadTensor* wdx = r3d_opt(a, 2);
    const RadTensor* wg  = r3d_opt(a, 3);
    const RadTensor* wf  = r3d_opt(a, 4);
    const RadTensor* y   = r3d_opt(a, 5);
    if (!x || !msg || !wdx || !wg || !wf || !y) return R3D_NO(RAD_E_INVAL);
    if (!x->data || !msg->data || !wdx->data || !wg->data || !wf->data || !y->data)
        return R3D_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16 || msg->dtype != RAD_BF16 || wdx->dtype != RAD_BF16 ||
        wg->dtype != RAD_BF16 || wf->dtype != RAD_BF16 || y->dtype != RAD_BF16)
        return R3D_NO(RAD_E_DTYPE);

    const long long n    = r3d_geti_or(a, "n", 0);
    const long long rank = r3d_geti_or(a, "rank", 0);
    if (n <= 0 || n > kLoopCtlMaxN || rank <= 0 || rank > kLoopCtlMaxRank)
        return R3D_NO(RAD_E_SHAPE);

    long long M = 0, Mm = 0, My = 0, Rw = 0, Ng = 0, Nf = 0;
    const long long x_ld   = r3d_rows_pitch(x, n, &M);
    const long long msg_ld = r3d_rows_pitch(msg, n, &Mm);
    const long long y_ld   = r3d_rows_pitch(y, n, &My);
    const long long wdx_ld = r3d_rows_pitch(wdx, 2 * n, &Rw);
    const long long wg_ld  = r3d_rows_pitch(wg, rank, &Ng);
    const long long wf_ld  = r3d_rows_pitch(wf, rank, &Nf);
    if (x_ld < 0 || msg_ld < 0 || y_ld < 0 || wdx_ld < 0 || wg_ld < 0 || wf_ld < 0)
        return R3D_NO(RAD_E_STRIDE);
    if (M <= 0 || M > kLoopCtlMaxM || Mm < M || My < M || Rw != rank || Ng != n || Nf != n)
        return R3D_NO(RAD_E_SHAPE);

    if (!a->scratch || a->scratch_bytes < M * rank * (long long)sizeof(float))
        return R3D_NO(RAD_E_SCRATCH);

    const float eps = (float)r3d_getf(a, "eps", 1e-6);
    const bool chain = r3d_geti_or(a, "chain", 0) != 0;
    const size_t lds = (size_t)(2 * n) * sizeof(uint16_t);
    const unsigned nr_blk = (unsigned)((rank + kDownWaves - 1) / kDownWaves);
    const bool vec8 = (n % 8) == 0 && (wdx_ld % 8) == 0 && rad_ptr_aligned(wdx->data, 16) &&
                      (x_ld % 8) == 0 && (msg_ld % 8) == 0 &&
                      rad_ptr_aligned(x->data, 16) && rad_ptr_aligned(msg->data, 16);
    int emit_rc;
    if (vec8) {
        emit_rc = R3D_INK_EMIT(stream,
                           (chain ? loop_ctl_down_kernel<true, r4dchain>
                                  : loop_ctl_down_kernel<true, HaloUnchained>),
                           dim3((unsigned)M, nr_blk), dim3(kDownThr), lds,
                           (const uint16_t*)x->data, x_ld,
                           (const uint16_t*)msg->data, msg_ld,
                           (const uint16_t*)wdx->data, wdx_ld,
                           (float*)a->scratch, (int)n, (int)rank, eps);
    } else {
        emit_rc = R3D_INK_EMIT(stream,
                           (chain ? loop_ctl_down_kernel<false, r4dchain>
                                  : loop_ctl_down_kernel<false, HaloUnchained>),
                           dim3((unsigned)M, nr_blk), dim3(kDownThr), lds,
                           (const uint16_t*)x->data, x_ld,
                           (const uint16_t*)msg->data, msg_ld,
                           (const uint16_t*)wdx->data, wdx_ld,
                           (float*)a->scratch, (int)n, (int)rank, eps);
    }
    if (emit_rc != RAD_OK) return emit_rc;

    const bool vec64 = (rank % 64) == 0 && (wg_ld % 8) == 0 && (wf_ld % 8) == 0 &&
                       rad_ptr_aligned(wg->data, 16) && rad_ptr_aligned(wf->data, 16);
    const unsigned ny = (unsigned)((n + kApplyCols - 1) / kApplyCols);
    if (vec64) {
        emit_rc = R3D_INK_EMIT(stream,
                           (chain ? loop_ctl_apply_kernel<true, r4dchain>
                                  : loop_ctl_apply_kernel<true, HaloUnchained>),
                           dim3((unsigned)M, ny), dim3(kApplyThr), 0,
                           (const uint16_t*)x->data, x_ld,
                           (const uint16_t*)msg->data, msg_ld,
                           (const uint16_t*)wg->data, wg_ld,
                           (const uint16_t*)wf->data, wf_ld,
                           (const float*)a->scratch, (uint16_t*)y->data, y_ld,
                           (int)n, (int)rank);
    } else {
        emit_rc = R3D_INK_EMIT(stream,
                           (chain ? loop_ctl_apply_kernel<false, r4dchain>
                                  : loop_ctl_apply_kernel<false, HaloUnchained>),
                           dim3((unsigned)M, ny), dim3(kApplyThr), 0,
                           (const uint16_t*)x->data, x_ld,
                           (const uint16_t*)msg->data, msg_ld,
                           (const uint16_t*)wg->data, wg_ld,
                           (const uint16_t*)wf->data, wf_ld,
                           (const float*)a->scratch, (uint16_t*)y->data, y_ld,
                           (int)n, (int)rank);
    }
    if (emit_rc != RAD_OK) return emit_rc;
    R3D_INK_CHK();
    return RAD_OK;
}

extern "C" int r3d_rad_loop_ctl_blend(const RadArgs* a, RadStream stream) {
    const RadTensor* x   = r3d_opt(a, 0);
    const RadTensor* msg = r3d_opt(a, 1);
    const RadTensor* gp  = r3d_opt(a, 2);
    const RadTensor* fp  = r3d_opt(a, 3);
    const RadTensor* y   = r3d_opt(a, 4);
    if (!x || !msg || !gp || !fp || !y) return R3D_NO(RAD_E_INVAL);
    if (!x->data || !msg->data || !gp->data || !fp->data || !y->data)
        return R3D_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16 || msg->dtype != RAD_BF16 || gp->dtype != RAD_BF16 ||
        fp->dtype != RAD_BF16 || y->dtype != RAD_BF16)
        return R3D_NO(RAD_E_DTYPE);

    const long long n = r3d_geti_or(a, "n", 0);
    if (n <= 0) return R3D_NO(RAD_E_SHAPE);
    long long M = 0, Mm = 0, Mg = 0, Mf = 0, My = 0;
    const long long x_ld   = r3d_rows_pitch(x, n, &M);
    const long long msg_ld = r3d_rows_pitch(msg, n, &Mm);
    const long long gp_ld  = r3d_rows_pitch(gp, n, &Mg);
    const long long fp_ld  = r3d_rows_pitch(fp, n, &Mf);
    const long long y_ld   = r3d_rows_pitch(y, n, &My);
    if (x_ld < 0 || msg_ld < 0 || gp_ld < 0 || fp_ld < 0 || y_ld < 0)
        return R3D_NO(RAD_E_STRIDE);
    if (M <= 0 || Mm < M || Mg < M || Mf < M || My < M) return R3D_NO(RAD_E_SHAPE);

    const bool chain = r3d_geti_or(a, "chain", 0) != 0;
    const bool vec8 = (n % 8) == 0 && (x_ld % 8) == 0 && (msg_ld % 8) == 0 &&
                      (gp_ld % 8) == 0 && (fp_ld % 8) == 0 && (y_ld % 8) == 0 &&
                      rad_ptr_aligned(x->data, 16) && rad_ptr_aligned(msg->data, 16) &&
                      rad_ptr_aligned(gp->data, 16) && rad_ptr_aligned(fp->data, 16) &&
                      rad_ptr_aligned(y->data, 16);
    const unsigned gy = (unsigned)(M < 65535LL ? M : 65535LL);
    int emit_rc;
    if (vec8) {
        const unsigned nx = (unsigned)(((n / 8) + 255) / 256);
        emit_rc = R3D_INK_EMIT(stream,
                           (chain ? loop_ctl_blend_kernel<true, r4dchain>
                                  : loop_ctl_blend_kernel<true, HaloUnchained>),
                           dim3(nx, gy), dim3(256), 0,
                           (const uint16_t*)x->data, x_ld,
                           (const uint16_t*)msg->data, msg_ld,
                           (const uint16_t*)gp->data, gp_ld,
                           (const uint16_t*)fp->data, fp_ld,
                           (uint16_t*)y->data, y_ld, M, (int)n);
    } else {
        const unsigned nx = (unsigned)((n + 255) / 256);
        emit_rc = R3D_INK_EMIT(stream,
                           (chain ? loop_ctl_blend_kernel<false, r4dchain>
                                  : loop_ctl_blend_kernel<false, HaloUnchained>),
                           dim3(nx, gy), dim3(256), 0,
                           (const uint16_t*)x->data, x_ld,
                           (const uint16_t*)msg->data, msg_ld,
                           (const uint16_t*)gp->data, gp_ld,
                           (const uint16_t*)fp->data, fp_ld,
                           (uint16_t*)y->data, y_ld, M, (int)n);
    }
    if (emit_rc != RAD_OK) return emit_rc;
    R3D_INK_CHK();
    return RAD_OK;
}

extern "C" int r3d_rad_plane_copy(const RadArgs* a, RadStream stream) {
    const RadTensor* src = r3d_opt(a, 0);
    const RadTensor* ref = r3d_opt(a, 1);
    const RadTensor* dst = r3d_opt(a, 2);
    if (!src || !ref || !dst) return R3D_NO(RAD_E_INVAL);
    if (!src->data || !dst->data) return R3D_NO(RAD_E_INVAL);
    if (src->dtype != RAD_BF16 || dst->dtype != RAD_BF16) return R3D_NO(RAD_E_DTYPE);

    const long long n = r3d_geti_or(a, "n", 0);
    if (n <= 0 || ref->rank < 2 || ref->shape[0] <= 0) return R3D_NO(RAD_E_SHAPE);
    const long long M = ref->shape[0];
    long long s_rows = 0, s_ld = 0, d_rows = 0, d_ld = 0;
    if (!plane_view(src, n, &s_rows, &s_ld) || !plane_view(dst, n, &d_rows, &d_ld))
        return R3D_NO(RAD_E_STRIDE);
    if (M > s_rows || M > d_rows) return R3D_NO(RAD_E_SHAPE);

    const bool chain = r3d_geti_or(a, "chain", 0) != 0;
    const bool vec8 = (n % 8) == 0 && (s_ld % 8) == 0 && (d_ld % 8) == 0 &&
                      rad_ptr_aligned(src->data, 16) && rad_ptr_aligned(dst->data, 16);
    const unsigned gy = (unsigned)(M < 65535LL ? M : 65535LL);
    int emit_rc;
    if (vec8) {
        const unsigned nx = (unsigned)(((n / 8) + 255) / 256);
        emit_rc = R3D_INK_EMIT(stream,
                           (chain ? plane_copy_kernel<true, r4dchain>
                                  : plane_copy_kernel<true, HaloUnchained>),
                           dim3(nx, gy), dim3(256), 0,
                           (const uint16_t*)src->data, s_ld, (uint16_t*)dst->data, d_ld, M, (int)n);
    } else {
        const unsigned nx = (unsigned)((n + 255) / 256);
        emit_rc = R3D_INK_EMIT(stream,
                           (chain ? plane_copy_kernel<false, r4dchain>
                                  : plane_copy_kernel<false, HaloUnchained>),
                           dim3(nx, gy), dim3(256), 0,
                           (const uint16_t*)src->data, s_ld, (uint16_t*)dst->data, d_ld, M, (int)n);
    }
    if (emit_rc != RAD_OK) return emit_rc;
    R3D_INK_CHK();
    return RAD_OK;
}

extern "C" int r3d_rad_kv_clip_norm_store(const RadArgs* a, RadStream stream) {
    const RadTensor* k    = r3d_opt(a, 0);
    const RadTensor* v    = r3d_opt(a, 1);
    const RadTensor* slot = r3d_opt(a, 2);
    const RadTensor* kv   = r3d_opt(a, 3);
    if (!k || !v || !slot || !kv) return R3D_NO(RAD_E_INVAL);
    if (!k->data || !v->data || !slot->data || !kv->data) return R3D_NO(RAD_E_INVAL);
    if (k->dtype != RAD_BF16 || v->dtype != RAD_BF16 || slot->dtype != RAD_I32)
        return R3D_NO(RAD_E_DTYPE);

    const long long head_dim   = r3d_geti_or(a, "head_dim", 0);
    const long long n_head_kv  = r3d_geti_or(a, "n_head_kv", 0);
    const long long block_size = r3d_geti_or(a, "block_size", 0);
    const char* kv_dtype       = r3d_gets(a, "kv_dtype");
    if (!kv_dtype) return R3D_NO(RAD_E_INVAL);
    const bool is_i8   = kv_dtype[0] == 'i' && kv_dtype[1] == '8' && kv_dtype[2] == '\0';
    const bool is_bf16 = kv_dtype[0] == 'b' && kv_dtype[1] == 'f' && kv_dtype[2] == '1' &&
                         kv_dtype[3] == '6' && kv_dtype[4] == '\0';
    if (!is_i8 && !is_bf16) return R3D_NO(RAD_E_DTYPE);
    if (head_dim <= 0 || head_dim > 256 || (head_dim % 4) != 0 || n_head_kv <= 0 || block_size <= 0)
        return R3D_NO(RAD_E_SHAPE);

    if (kv->dtype != (is_i8 ? (uint32_t)RAD_I8 : (uint32_t)RAD_BF16))
        return R3D_NO(RAD_E_DTYPE);
    if (kv->rank != 4 || kv->stride[3] != 1 || kv->shape[1] != n_head_kv ||
        kv->shape[2] != block_size ||
        kv->shape[3] != (is_i8 ? (2 * head_dim + 4) : (2 * head_dim)))
        return R3D_NO(RAD_E_SHAPE);
    if (kv->shape[0] <= 0) return R3D_NO(RAD_E_SHAPE);

    long long Tk = 0, Tv = 0;
    const long long cols = n_head_kv * head_dim;
    const long long k_ld = r3d_rows_pitch(k, cols, &Tk);
    const long long v_ld = r3d_rows_pitch(v, cols, &Tv);
    if (k_ld < 0 || v_ld < 0) return R3D_NO(RAD_E_STRIDE);
    if (Tk <= 0 || Tv < Tk) return R3D_NO(RAD_E_SHAPE);
    if (slot->rank < 1 || slot->stride[slot->rank - 1] != 1 || slot->shape[0] < Tk)
        return R3D_NO(RAD_E_SHAPE);

    const float threshold = (float)r3d_getf(a, "threshold", 0.0);
    const float eps       = (float)r3d_getf(a, "eps", 1e-6);
    const bool  chain     = r3d_geti_or(a, "chain", 0) != 0;
    const unsigned gy     = (unsigned)(Tk < 65535LL ? Tk : 65535LL);

    int emit_rc;
#define R3D_KV_CNS(I8_, ME_, CH_)                                                               \
    R3D_INK_EMIT(stream, (kv_clip_norm_store_kernel<I8_, ME_, CH_>),                                \
             dim3((unsigned)n_head_kv, gy), dim3(32), 0,                                        \
             (const uint16_t*)k->data, k_ld, (const uint16_t*)v->data, v_ld,                    \
             (const int32_t*)slot->data, kv->data, kv->stride[0], kv->stride[1], kv->stride[2], \
             Tk, (uint32_t)head_dim, (uint32_t)kv->shape[0], (uint32_t)block_size,              \
             threshold, eps)
    if (head_dim <= 128) {
        if (is_i8) {
            emit_rc = chain ? R3D_KV_CNS(true, 4, r4dchain) : R3D_KV_CNS(true, 4, HaloUnchained);
        } else {
            emit_rc = chain ? R3D_KV_CNS(false, 4, r4dchain) : R3D_KV_CNS(false, 4, HaloUnchained);
        }
    } else {
        if (is_i8) {
            emit_rc = chain ? R3D_KV_CNS(true, 8, r4dchain) : R3D_KV_CNS(true, 8, HaloUnchained);
        } else {
            emit_rc = chain ? R3D_KV_CNS(false, 8, r4dchain) : R3D_KV_CNS(false, 8, HaloUnchained);
        }
    }
#undef R3D_KV_CNS
    if (emit_rc != RAD_OK) return emit_rc;
    R3D_INK_CHK();
    return RAD_OK;
}

extern "C" int r3d_rad_qr_l2_clip(const RadArgs* a, RadStream stream) {
    const RadTensor* xq  = r3d_opt(a, 0);
    const RadTensor* wq  = r3d_opt(a, 1);
    const RadTensor* xr  = r3d_opt(a, 2);
    const RadTensor* wr  = r3d_opt(a, 3);
    const RadTensor* yq  = r3d_opt(a, 4);
    const RadTensor* yr  = r3d_opt(a, 5);
    const RadTensor* pos = r3d_opt(a, 6);
    if (!xq || !wq || !xr || !wr || !yq || !yr) return R3D_NO(RAD_E_INVAL);
    if (!xq->data || !wq->data || !xr->data || !wr->data || !yq->data || !yr->data)
        return R3D_NO(RAD_E_INVAL);
    if (xq->dtype != RAD_BF16 || wq->dtype != RAD_BF16 || xr->dtype != RAD_BF16 ||
        wr->dtype != RAD_BF16 || yq->dtype != RAD_BF16 || yr->dtype != RAD_BF16)
        return R3D_NO(RAD_E_DTYPE);

    const long long nq = r3d_geti_or(a, "nq", 0);
    const long long gq = r3d_geti_or(a, "gq", 0);
    const long long nr = r3d_geti_or(a, "nr", 0);
    const long long gr = r3d_geti_or(a, "gr", 0);
    if (nq <= 0 || gq <= 0 || (nq % gq) != 0 || nr <= 0 || gr <= 0 || (nr % gr) != 0)
        return R3D_NO(RAD_E_SHAPE);

    long long T = 0, Tr = 0, Tyq = 0, Tyr = 0;
    const long long xq_ld = r3d_rows_pitch(xq, nq, &T);
    const long long xr_ld = r3d_rows_pitch(xr, nr, &Tr);
    const long long yq_ld = r3d_rows_pitch(yq, nq, &Tyq);
    const long long yr_ld = r3d_rows_pitch(yr, nr, &Tyr);
    if (xq_ld < 0 || xr_ld < 0 || yq_ld < 0 || yr_ld < 0) return R3D_NO(RAD_E_STRIDE);
    if (T <= 0 || Tr < T || Tyq < T || Tyr < T) return R3D_NO(RAD_E_SHAPE);
    if (!r3d_contig(wq) || r3d_numel(wq) != nq || !r3d_contig(wr) || r3d_numel(wr) != nr)
        return R3D_NO(RAD_E_SHAPE);
    if (pos) {
        if (pos->dtype != RAD_I32) return R3D_NO(RAD_E_DTYPE);
        if (!pos->data || pos->rank < 1 || pos->stride[pos->rank - 1] != 1 || pos->shape[0] < T)
            return R3D_NO(RAD_E_SHAPE);
    }

    const double floorv = r3d_getf(a, "floor", 1.0);
    const double alpha  = r3d_getf(a, "alpha", 0.0);
    if (!(floorv > 0.0)) return R3D_NO(RAD_E_INVAL);
    const float thrq      = (float)r3d_getf(a, "thrq", 0.0);
    const float thrr      = (float)r3d_getf(a, "thrr", 0.0);
    const float inv_floor = (float)(1.0 / floorv);
    const int   gq_cnt    = (int)(nq / gq);
    const int   gr_cnt    = (int)(nr / gr);
    const bool  chain     = r3d_geti_or(a, "chain", 0) != 0;
    const unsigned gy     = (unsigned)(T < 65535LL ? T : 65535LL);

    const int emit_rc = R3D_INK_EMIT(
        stream, (chain ? qr_l2_clip_kernel<r4dchain> : qr_l2_clip_kernel<HaloUnchained>),
        dim3((unsigned)(gq_cnt + gr_cnt), gy), dim3(32), 0,
        (const uint16_t*)xq->data, xq_ld, (const uint16_t*)wq->data,
        (const uint16_t*)xr->data, xr_ld, (const uint16_t*)wr->data,
        (uint16_t*)yq->data, yq_ld, (uint16_t*)yr->data, yr_ld,
        pos ? (const int32_t*)pos->data : nullptr,
        T, gq_cnt, (int)gq, thrq, (int)gr, thrr, inv_floor, (float)alpha);
    if (emit_rc != RAD_OK) return emit_rc;
    R3D_INK_CHK();
    return RAD_OK;
}