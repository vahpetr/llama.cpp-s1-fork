// r4d_qsa_score_h16_bf16.hip -- QSA indexer block score for 9..16 query heads on RDNA4 (gfx12xx).
//
// Companion to r4d_qsa_score_bf16.hip (which caps `heads` at 8 in registers). Models with 9..16
// indexer query heads (such as Qwen4 dense, indexer_n_heads = 16, indexer_head_dim = 256) stage
// the kQT query rows in LDS so block keys are read once per tile without VGPR spilling, and
// provide level-2 kernel chaining (`r4dchain` / `R4dUnchained`).
//
// Formula (identical to r4d_qsa_score_bf16):
//   score[m][b] = ( sum_{h=0..heads-1} relu( q[m][h] . bk[bt[seq(m)][b]] ) ) / sqrt(n)
// A negative page id in `bt` scores -INFINITY.

#include "r4d.h"
#include "r4d_args.h"
#include "r4d_chain.h"
#include "r4d_emit.h"
#include "r4d_common.h"

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <cmath>
#include <cstdint>

namespace {

constexpr int kWave    = 32;
constexpr int kThreads = 256;
constexpr int kWaves   = kThreads / kWave;
constexpr int kMaxH    = 16;
constexpr int kMaxVPL  = 8;     // n / kWave, so n <= 256
constexpr int kBPW     = 4;     // blocks per wave; kWaves * kBPW = 32 blocks per workgroup
constexpr int kQT      = 4;     // query rows per workgroup

template <int VPL>
__device__ __forceinline__ void qsa_score_h16_body(
    const __hip_bfloat16* __restrict__ q, const __hip_bfloat16* __restrict__ bk,
    const int32_t* __restrict__ bt, const int32_t* __restrict__ cu,
    const int32_t* __restrict__ nc, float* __restrict__ out,
    int heads, int nb, int nseq, int pages, int nbg, int q_ld, int bk_ld, int bt_ld, int out_ld) {

    constexpr int N = VPL * kWave;
    __shared__ int      sh_seq;
    __shared__ uint16_t sh_q[kQT * kMaxH * N];

    const int lane = threadIdx.x & (kWave - 1);
    const int wave = threadIdx.x >> 5;
    const float inv = rsqrtf((float)N);
    const uintptr_t bk_addr = (uintptr_t)bk;
    const int kvec = ((VPL & 3) == 0 && (bk_ld & 3) == 0 && (bk_addr & 7u) == 0) ? 4
                   : ((VPL & 1) == 0 && (bk_ld & 1) == 0 && (bk_addr & 3u) == 0) ? 2 : 1;
    /* 1D grid (nbg * nmg) to avoid blockIdx.y / TTMP7 on gfx12. */
    const uint32_t bid = blockIdx.x;
    const int by = (int)(bid / (uint32_t)nbg);
    const int bx = (int)(bid - (uint32_t)by * (uint32_t)nbg);
    const int m0 = by * kQT;

    if (nseq <= 0) return;
    const int cu0 = cu[0];
    for (int m = m0 < cu0 ? cu0 : m0; m < m0 + kQT; ) {
        if (threadIdx.x == 0) sh_seq = -1;
        __syncthreads();
        for (int i = (int)threadIdx.x; i < nseq; i += kThreads)
            if (m >= cu[i] && m < cu[i + 1]) sh_seq = i;
        __syncthreads();
        const int seq = sh_seq;
        if (seq < 0) return;
        const int mend = cu[seq + 1] < m0 + kQT ? cu[seq + 1] : m0 + kQT;
        const int nq   = mend - m;

        const int nbs = nc[seq] < nb ? nc[seq] : nb;
        const int b0  = bx * (kWaves * kBPW);
        if (nbs <= 0 || b0 >= nbs) {
            m = mend;
            if (m < m0 + kQT) __syncthreads();
            continue;
        }
        const int b1 = (b0 + kWaves * kBPW) < nbs ? (b0 + kWaves * kBPW) : nbs;

        /* Stage nq x heads x N bf16 query elements in LDS (at most 32 KiB at N=256, heads=16). */
        const int n_rows = nq * heads;
        for (int r = wave; r < n_rows; r += kWaves) {
            const int mi = r / heads;
            const int h  = r - mi * heads;
            const uint16_t* qp = (const uint16_t*)q + (size_t)(m + mi) * q_ld
                               + (size_t)h * N + lane * VPL;
            uint16_t* sp = sh_q + (size_t)r * N + lane * VPL;
#pragma unroll
            for (int j = 0; j < VPL; ++j) sp[j] = qp[j];
        }
        __syncthreads();

        /* Read all kBPW page ids first, then all block keys to overlap dependent memory latency. */
        int   pg[kBPW];
        float kvs[kBPW][VPL];
#pragma unroll
        for (int i = 0; i < kBPW; ++i) {
            const int b = b0 + wave + i * kWaves;
            const int p = b < b1 ? bt[(size_t)seq * bt_ld + b] : -1;
            pg[i] = (p >= 0 && p < pages) ? p : -1;
        }
#pragma unroll
        for (int i = 0; i < kBPW; ++i) {
            float* kv = kvs[i];
            const uint16_t* kp = (const uint16_t*)bk + (size_t)(pg[i] >= 0 ? pg[i] : 0) * bk_ld
                               + lane * VPL;
            if (kvec == 4) {
#pragma unroll
                for (int j = 0; j < VPL; j += 4) {
                    const uint2 v = *(const uint2*)(kp + j);
                    kv[j + 0] = __uint_as_float((v.x & 0xFFFFu) << 16);
                    kv[j + 1] = __uint_as_float(v.x & 0xFFFF0000u);
                    kv[j + 2] = __uint_as_float((v.y & 0xFFFFu) << 16);
                    kv[j + 3] = __uint_as_float(v.y & 0xFFFF0000u);
                }
            } else if (kvec == 2) {
#pragma unroll
                for (int j = 0; j < VPL; j += 2) {
                    const uint32_t v = *(const uint32_t*)(kp + j);
                    kv[j + 0] = __uint_as_float((v & 0xFFFFu) << 16);
                    kv[j + 1] = __uint_as_float(v & 0xFFFF0000u);
                }
            } else {
#pragma unroll
                for (int j = 0; j < VPL; ++j)
                    kv[j] = __uint_as_float((uint32_t)kp[j] << 16);
            }
        }

#pragma unroll
        for (int i = 0; i < kBPW; ++i) {
            const int b = b0 + wave + i * kWaves;
            if (b >= b1) break;
            if (pg[i] < 0) {
                if (lane == 0) {
                    for (int mi = 0; mi < nq; ++mi)
                        out[(size_t)(m + mi) * out_ld + b] = -INFINITY;
                }
                continue;
            }
            const float* kv = kvs[i];
            for (int mi = 0; mi < nq; ++mi) {
                float s = 0.0f;
                /* Score 4 heads at a time so the 5-step wave butterfly overlaps 4 independent
                 * shuffles while keeping VGPR usage low. */
                for (int h0 = 0; h0 < heads; h0 += 4) {
                    const int nh = (h0 + 4 <= heads) ? 4 : (heads - h0);
                    float dv[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
                    for (int dh = 0; dh < 4; ++dh) {
                        if (dh < nh) {
                            const uint16_t* sp = sh_q + (size_t)(mi * heads + h0 + dh) * N
                                               + lane * VPL;
                            float d = 0.0f;
#pragma unroll
                            for (int j = 0; j < VPL; ++j) {
                                const float qf = __uint_as_float((uint32_t)sp[j] << 16);
                                d = fmaf(qf, kv[j], d);
                            }
                            dv[dh] = d;
                        }
                    }
#pragma unroll
                    for (int dh = 0; dh < 4; ++dh) dv[dh] += swap16(dv[dh]);
#pragma unroll
                    for (int dh = 0; dh < 4; ++dh) dv[dh] = r4d_dpp_xor_add<0x168>(dv[dh]);
#pragma unroll
                    for (int dh = 0; dh < 4; ++dh) dv[dh] = r4d_dpp_xor_add<0x164>(dv[dh]);
#pragma unroll
                    for (int dh = 0; dh < 4; ++dh) dv[dh] = r4d_dpp_xor_add<0x162>(dv[dh]);
#pragma unroll
                    for (int dh = 0; dh < 4; ++dh) dv[dh] = r4d_dpp_xor_add<0x161>(dv[dh]);
#pragma unroll
                    for (int dh = 0; dh < 4; ++dh)
                        if (dh < nh) s += fmaxf(dv[dh], 0.0f);
                }
                if (lane == 0) out[(size_t)(m + mi) * out_ld + b] = s * inv;
            }
        }
        m = mend;
        __syncthreads();
    }
}

template <int VPL, class CH>
__global__ __launch_bounds__(kThreads) void qsa_score_h16_kernel(
    const __hip_bfloat16* __restrict__ q, const __hip_bfloat16* __restrict__ bk,
    const int32_t* __restrict__ bt, const int32_t* __restrict__ cu,
    const int32_t* __restrict__ nc, float* __restrict__ out,
    int heads, int nb, int nseq, int pages, int nbg, int q_ld, int bk_ld, int bt_ld, int out_ld) {
    if (CH::on) r4d_chain_wait();
    qsa_score_h16_body<VPL>(q, bk, bt, cu, nc, out, heads, nb, nseq, pages, nbg,
                            q_ld, bk_ld, bt_ld, out_ld);
    if (CH::on) r4d_chain_done();
}

int r4d_qsa_score_h16_bf16_emit(long q, long bk, long bt, long cu, long nc, long out,
                                int M, int n, int heads, int nb, int nseq, int pages,
                                int q_ld, int bk_ld, int bt_ld, int out_ld, RadStream stream,
                                bool chain) {
    int emit_rc = RAD_OK;
    if (!q || !bk || !bt || !cu || !nc || !out) return R4D_NO(RAD_E_INVAL);
    if (M <= 0 || n <= 0 || heads <= 0 || nb <= 0 || nseq <= 0 || pages <= 0) return R4D_NO(RAD_E_SHAPE);
    if ((n % kWave) != 0 || n / kWave > kMaxVPL || heads > kMaxH) return R4D_NO(RAD_E_SHAPE);
    if (!q_ld) q_ld = heads * n;
    if (!bk_ld) bk_ld = n;
    if (!bt_ld) bt_ld = nb;
    if (!out_ld) out_ld = nb;

    const unsigned nbg = (unsigned)((nb + kWaves * kBPW - 1) / (kWaves * kBPW));
    const unsigned nmg = (unsigned)((M + kQT - 1) / kQT);
    const uint64_t gtot = (uint64_t)nbg * (uint64_t)nmg;
    if (gtot == 0 || gtot > 0xFFFFFFFFull / kThreads) return R4D_NO(RAD_E_SHAPE);

#define RAD_QSA_H16_E(V, CH_)                                                                     \
    emit_rc = R4D_EMIT(stream, (qsa_score_h16_kernel<V, CH_>), dim3((unsigned)gtot),              \
                       dim3(kThreads), 0,                                                         \
                       (const __hip_bfloat16*)q, (const __hip_bfloat16*)bk, (const int32_t*)bt,   \
                       (const int32_t*)cu, (const int32_t*)nc, (float*)out,                       \
                       heads, nb, nseq, pages, (int)nbg, q_ld, bk_ld, bt_ld, out_ld)
#define RAD_QSA_H16(V)                                                                            \
    do { if (chain) RAD_QSA_H16_E(V, r4dchain); else RAD_QSA_H16_E(V, R4dUnchained); } while (0)

    switch (n / kWave) {
        case 1: RAD_QSA_H16(1); break;
        case 2: RAD_QSA_H16(2); break;
        case 3: RAD_QSA_H16(3); break;
        case 4: RAD_QSA_H16(4); break;
        case 5: RAD_QSA_H16(5); break;
        case 6: RAD_QSA_H16(6); break;
        case 7: RAD_QSA_H16(7); break;
        case 8: RAD_QSA_H16(8); break;
        default: return R4D_NO(RAD_E_SHAPE);
    }
#undef RAD_QSA_H16
#undef RAD_QSA_H16_E
    return emit_rc;
}

}  // namespace

enum { QS_Q = 0, QS_BK = 1, QS_BT = 2, QS_CU = 3, QS_NC = 4, QS_OUT = 5 };

extern "C" int r4d_rad_qsa_score_h16(const RadArgs* a, RadStream stream) {
    const RadTensor* q  = r4d_opt(a, QS_Q);
    const RadTensor* bk = r4d_opt(a, QS_BK);
    const RadTensor* bt = r4d_opt(a, QS_BT);
    const RadTensor* cu = r4d_opt(a, QS_CU);
    const RadTensor* nc = r4d_opt(a, QS_NC);
    const RadTensor* o  = r4d_opt(a, QS_OUT);
    if (!q || !bk || !bt || !cu || !nc || !o) return R4D_NO(RAD_E_INVAL);
    if (q->dtype != RAD_BF16 || bk->dtype != RAD_BF16 || o->dtype != RAD_F32 ||
        bt->dtype != RAD_I32 || cu->dtype != RAD_I32 || nc->dtype != RAD_I32)
        return R4D_NO(RAD_E_DTYPE);
    if (bk->rank < 2 || bt->rank != 2 || o->rank != 2) return R4D_NO(RAD_E_SHAPE);
    const long long n     = r4d_geti_or(a, "n", 0);
    const long long heads = r4d_geti_or(a, "heads", 0);
    if (n <= 0 || heads <= 0) return R4D_NO(RAD_E_INVAL);
    const long long M  = o->shape[0];
    const long long nb = bt->shape[1] < o->shape[1] ? bt->shape[1] : o->shape[1];
    if (M < 1 || nb < 1) return R4D_NO(RAD_E_SHAPE);
    if (cu->rank != 1 || cu->shape[0] < 2) return R4D_NO(RAD_E_SHAPE);
    const long long nseq = cu->shape[0] - 1;
    if (bt->shape[0] < nseq || r4d_numel(nc) < nseq) return R4D_NO(RAD_E_SHAPE);
    if (bk->shape[0] < 1 || bk->shape[0] > 0x7FFFFFFFLL || r4d_numel(bk) / bk->shape[0] != n)
        return R4D_NO(RAD_E_SHAPE);
    if (r4d_numel(q) < M * heads * n) return R4D_NO(RAD_E_SHAPE);
    const long long qp = r4d_row_pitch(q), kp = r4d_row_pitch(bk);
    const long long tp = r4d_row_pitch(bt), op = r4d_row_pitch(o);
    if (qp < 0 || kp < 0 || tp < 0 || op < 0) return R4D_NO(RAD_E_STRIDE);
    return r4d_qsa_score_h16_bf16_emit(r4d_addr(q), r4d_addr(bk), r4d_addr(bt), r4d_addr(cu),
                                       r4d_addr(nc), r4d_addr(o),
                                       (int)M, (int)n, (int)heads, (int)nb, (int)nseq,
                                       (int)bk->shape[0],
                                       (int)qp, (int)kp, (int)tp, (int)op, stream,
                                       r4d_geti_or(a, "chain", 0) != 0);
}
