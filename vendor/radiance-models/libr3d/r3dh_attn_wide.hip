/* Ported from libhalo/halo_attn_gen.hip's wide-heads section, verbatim but for the
 * halo_ -> r3dh_ rename, with the head_dim dispatch cut to 640 and 1024 (wave 2,
 * worker F): libr4d's attn_dense_h640/h1024 rows are gfx12 WMMA bodies; libhalo's
 * wide kernel is the same kernel already adapted to the gfx11 wave matrix (it serves
 * 384/512/768/1152 for libr3d's existing rows), and it is HD-generic -- the LDS
 * budget is fixed (~38 KiB) and the only HD constraint is the static_assert HD %% 128
 * == 0, which 640 and 1024 satisfy -- so the port instantiates it at those two
 * widths. The 384/512/768/1152 instantiations stay in libhalo's unit; this entry
 * refuses every other head_dim. */
#include "r3dh_args.h"
#include "r3dh_common.h"
#include "r3dh_dt16.h"

#include <hip/hip_runtime.h>
#include <cmath>
#include <type_traits>

// ============================================================== wide heads (attn_dense, h384 .. h1152)
// Image decoder mid-block attention: one head 384 to 1152 wide over every latent pixel. A lane
// cannot hold a 1152-wide output row (576 accumulator VGPRs), so the head is split across the
// workgroup's eight waves: a wave owns HD/8 dims of the 16-query block.
//
//   S  = Q.K^T in eight partial tiles (one per wave), summed through LDS in fixed wave order so
//        the result is run-to-run deterministic.
//   P  formed by sixteen threads (one per query row), rounded to bf16; the row sum uses the
//        rounded values.
//   O  += P.V over the wave's own dims: the wave's V^T slab transposed into LDS once a tile, P^T
//        from LDS.
//
// S^T = K.Q^T as above, so a partial tile's C element e is (query = lane % 16, key = 2*e +
// (lane / 16)) here, and the P^T fragment is the half-pair interleaved one p16w assembles.
template<int HD>
__global__ __launch_bounds__(256)
void r3dh_attn_wide_kernel(const uint16_t* __restrict__ gq, const uint16_t* __restrict__ gk,
                           const uint16_t* __restrict__ gv, uint16_t* __restrict__ go,
                           const int* __restrict__ cu, int num_seqs, float scale, int q_ld,
                           int k_ld, int v_ld, int o_ld)
{
    typedef DT16<0> D;
    constexpr int DW = HD / 8;          // dims a wave
    constexpr int NS = DW / 16;         // its 16-wide steps
    constexpr int KT = 64;              // keys a tile
    constexpr int PP = KT + 8;          // P's LDS row pitch, in bf16
    static_assert(HD % 128 == 0, "eight waves of whole 16-wide steps");

    __shared__ float sPart[8 * KT * 16];
    __shared__ float sS[KT * 16];
    __shared__ __align__(16) uint16_t sP[16 * PP];
    __shared__ float sAlpha[16], sL[16];

    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int c = lane & 15, h = lane >> 4;
    const int head = blockIdx.y;

    int seq = -1, q0 = 0;
    for (int s = 0, b = blockIdx.x; s < num_seqs; ++s) {
        const int nb = (cu[s + 1] - cu[s] + 15) / 16;
        if (b < nb) { seq = s; q0 = b * 16; break; }
        b -= nb;
    }
    if (seq < 0) return;
    const int s0 = cu[seq], slen = cu[seq + 1] - s0;
    if (slen <= 0 || q0 >= slen) return;

    const int d0 = wave * DW;
    const uint16_t* qb = gq + (long)head * HD + d0;
    const uint16_t* kb = gk + (long)head * HD + d0;
    const uint16_t* vb = gv + (long)head * HD + d0;
    const float mul = scale * 1.44269504089f;

    D::frag qf[NS];
    {
        const int qr = min(q0 + c, slen - 1);
        const uint16_t* p = qb + (long)(s0 + qr) * q_ld;
        #pragma unroll
        for (int t = 0; t < NS; ++t) {
            const uint4 u0 = *(const uint4*)(p + 16 * t);
            const uint4 u1 = *(const uint4*)(p + 16 * t + 8);
            const uint32_t w8[8] = { u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w };
            qf[t] = D::mk(w8);
        }
    }
    v8f acc[NS];
    #pragma unroll
    for (int t = 0; t < NS; ++t) acc[t] = (v8f){0, 0, 0, 0, 0, 0, 0, 0};
    float m_run = -INFINITY, l_run = 0.0f;

    for (int k0 = 0; k0 < slen; k0 += KT) {
        // ---- this wave's share of S^T for the tile's four 16-key blocks
        #pragma unroll
        for (int j = 0; j < KT / 16; ++j) {
            v8f sp = (v8f){0, 0, 0, 0, 0, 0, 0, 0};
            const int kr = min(k0 + 16 * j + c, slen - 1);
            const uint16_t* p = kb + (long)(s0 + kr) * k_ld;
            #pragma unroll
            for (int t = 0; t < NS; ++t) {
                const uint4 u0 = *(const uint4*)(p + 16 * t);
                const uint4 u1 = *(const uint4*)(p + 16 * t + 8);
                const uint32_t w8[8] = { u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w };
                sp = D::wmma(D::mk(w8), qf[t], sp);
            }
            #pragma unroll
            for (int e = 0; e < 8; ++e) sPart[wave * KT * 16 + (16 * j + 2 * e + h) * 16 + c] = sp[e];
        }
        __syncthreads();
        for (int u = tid; u < KT * 16; u += 256) {
            float t = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) t += sPart[w * KT * 16 + u];
            sS[u] = t;
        }
        __syncthreads();
        // ---- the softmax, a thread a query row
        if (tid < 16) {
            const int nk = min(KT, slen - k0);
            float mx = m_run;
            for (int key = 0; key < nk; ++key) mx = fmaxf(mx, sS[key * 16 + tid] * mul);
            const float alpha = ex2(m_run - mx);
            float lsum = 0.0f;
            for (int key = 0; key < KT; ++key) {
                const uint16_t pb = key < nk ? f32_to_bf16(ex2(sS[key * 16 + tid] * mul - mx)) : 0;
                sP[tid * PP + key] = pb;
                lsum += bf16_to_f32(pb);
            }
            l_run = l_run * alpha + lsum;
            m_run = mx;
            sAlpha[tid] = alpha;
        }
        __syncthreads();
        // ---- O^T += V^T . P^T over the wave's dims
        const float al = sAlpha[c];
        #pragma unroll
        for (int t = 0; t < NS; ++t)
            #pragma unroll
            for (int e = 0; e < 8; ++e) acc[t][e] *= al;
        #pragma unroll
        for (int ks = 0; ks < KT / 16; ++ks) {
            const uint4 p0 = *(const uint4*)&sP[c * PP + 16 * ks];
            const uint4 p1 = *(const uint4*)&sP[c * PP + 16 * ks + 8];
            const uint32_t pw8[8] = { p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w };
            const D::frag pf = D::mk(pw8);
            #pragma unroll
            for (int t = 0; t < NS; ++t) {
                // The lane's A row is dim (lane & 15) = c; element e is key e, so this is sixteen
                // strided 16-bit gathers of one dim, the half-wave's sixteen a single 32-byte
                // transaction a key. Keys past the segment repeat its last row and P is zero there.
                uint32_t w8[8];
                #pragma unroll
                for (int q = 0; q < 8; ++q) {
                    const uint16_t* r0 = vb + (long)(s0 + min(k0 + 16 * ks + 2 * q, slen - 1)) * v_ld;
                    const uint16_t* r1 = vb + (long)(s0 + min(k0 + 16 * ks + 2 * q + 1, slen - 1)) * v_ld;
                    w8[q] = (uint32_t)r0[16 * t + c] | ((uint32_t)r1[16 * t + c] << 16);
                }
                acc[t] = D::wmma(D::mk(w8), pf, acc[t]);
            }
        }
        __syncthreads();        // the next tile's partial scores overwrite sPart
    }
    if (tid < 16) sL[tid] = l_run;
    __syncthreads();
    if (q0 + c >= slen) return;
    const float inv = sL[c] > 0.0f ? 1.0f / sL[c] : 0.0f;
    uint16_t* op = go + (long)(s0 + q0 + c) * o_ld + (long)head * HD + d0;
    #pragma unroll
    for (int t = 0; t < NS; ++t)
        #pragma unroll
        for (int e = 0; e < 8; ++e)
            ((uint16_t*)op)[16 * t + 2 * e + h] = f32_to_bf16(acc[t][e] * inv);
}

/* attn_dense at head_dim 384, 512, 768 or 1152 (image encoder/decoder mid block): one query head
 * per KV head, bidirectional. */
extern "C" int r3dh_rad_attn_dense_wide(const RadArgs* a, RadStream s) {
    const RadTensor* q  = r3dh_opt(a, 0);
    const RadTensor* k  = r3dh_opt(a, 1);
    const RadTensor* v  = r3dh_opt(a, 2);
    const RadTensor* cu = r3dh_opt(a, 3);
    const RadTensor* o  = r3dh_opt(a, 4);
    if (!q || !k || !v || !cu || !o) return R3DH_NO(RAD_E_INVAL);
    if (!r3dh_contig(cu) || cu->rank != 1 || cu->shape[0] < 2) return R3DH_NO(RAD_E_SHAPE);
    const long long hd = r3dh_geti_or(a, "head_dim", 0);
    if ((hd != 640 && hd != 1024) || r3dh_geti_or(a, "gqa", 1) != 1 ||
        r3dh_geti_or(a, "causal", 0) != 0 ||
        r3dh_geti_or(a, "window", 0) != 0 || r3dh_geti_or(a, "block", 0) != 0 ||
        r3dh_geti_or(a, "cu_div", 1) != 1)
        return R3DH_NO(RAD_E_UNSUPPORTED);
    long long total = 0, nh = 0, q_ld = 0, tk = 0, hk = 0, k_ld = 0, tv = 0, hv = 0, v_ld = 0;
    long long to = 0, ho = 0, o_ld = 0;
    if (!r3dh_head_rows(q, hd, &total, &nh, &q_ld) ||
        !r3dh_head_rows(k, hd, &tk, &hk, &k_ld) ||
        !r3dh_head_rows(v, hd, &tv, &hv, &v_ld) ||
        !r3dh_head_rows(o, hd, &to, &ho, &o_ld))
        return R3DH_NO(RAD_E_STRIDE);
    if (hk != nh || hv != nh || ho != nh) return R3DH_NO(RAD_E_SHAPE);
    if (tk < total || tv < total || to < total) return R3DH_NO(RAD_E_SHAPE);
    if ((q_ld | k_ld | v_ld | o_ld) & 7) return R3DH_NO(RAD_E_STRIDE);
    const int num_seqs = (int)(cu->shape[0] - 1);
    const float scale = (float)r3dh_getf(a, "scale", 1.0 / std::sqrt((double)hd));
    dim3 grid((unsigned)((total + 15) / 16 + num_seqs), (unsigned)nh);
#define R3DH_WIDE(HD)                                                                            \
    hipLaunchKernelGGL((r3dh_attn_wide_kernel<HD>), grid, dim3(256), 0, (hipStream_t)s,           \
                       (const uint16_t*)q->data, (const uint16_t*)k->data,                        \
                       (const uint16_t*)v->data, (uint16_t*)o->data, (const int*)cu->data,        \
                       num_seqs, scale, (int)q_ld, (int)k_ld, (int)v_ld, (int)o_ld)
    if (hd == 640)      R3DH_WIDE(640);
    else                R3DH_WIDE(1024);
#undef R3DH_WIDE
    return hipGetLastError() == hipSuccess ? RAD_OK : R3DH_NO(RAD_E_DEVICE);
}
