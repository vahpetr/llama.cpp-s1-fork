/* r3d_dsa_token_score_lanes.hip -- dsa_token_score below 16 heads on gfx11 (NemoChonk's indexer has 4).
 *
 * Long window=0 4-head rows use the key-sharing kernel below; other shapes use a thread a key.
 * r3d_ernie_dsa.hip's kernel scores sixteen heads a matrix tile; at 4 heads three quarters of it
 * would be padding. This one is a thread a key: the row's queries decoded once to f16 in LDS, a
 * tile of 256 keys staged through LDS as bytes, each key's codes decoded through a 256-entry
 * E4M3 -> f16 table and dotted against every head with v_dot2_f32_f16. Every E4M3 value is exact in
 * f16 and every product of two exact in f32, so the score differs from libref's
 * (ref_ernie_dsa.cpp) only by f32 summation order: libref adds the 128 products in order, dot2 adds
 * them in pairs. Each head's term is relu(dot) * qs * gate in libref's order. Padding heads
 * (h <= HMAX) carry a zero query and a zero gate, adding an exact zero.
 */
#include "r3dh_common.h"
#include "r3dh_args.h"
#include "r3dh_emit.h"
#include "r3dh_fp8_wmma.h"   /* r3dh_fp8::e4m3: the software E4M3 decode */

#include <hip/hip_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {
static inline bool is_f32(const RadTensor* t)    { return t && t->dtype == (uint32_t)RAD_F32; }
static inline bool is_i32(const RadTensor* t)    { return t && t->dtype == (uint32_t)RAD_I32; }
static inline bool is_u8(const RadTensor* t)     { return t && t->dtype == (uint32_t)RAD_U8; }
static inline bool is_f8e4m3(const RadTensor* t) { return t && t->dtype == (uint32_t)RAD_F8E4M3; }

__device__ __forceinline__ uint32_t bytes4(const uint8_t* p) {
    if (!((uintptr_t)p & 3u)) return *(const uint32_t*)p;
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

/* ====================================================================== dsa_token_score */

struct TokenScoreMeta {
    long qr, qh, qsr, qsc, gr, gc, kp, kt, btr, btc, cur, pos_s, op;
    int  rows, cols, seqs, pages, bs, window, row0;
    float norm;
    int  h;       /* live heads; HEADS - h padding heads score zero */
    int  kiter;   /* unused here (libr4d's key tiles a block) */
};

__global__ __launch_bounds__(64) void dsa_lanes_rebase_cu_kernel(const int32_t* __restrict__ cu,
                                                            int32_t* __restrict__ out,
                                                            long cs, long os, int n, int row0) {
    for (int i = (int)threadIdx.x; i < n; i += (int)blockDim.x)
        out[(long)i * os] = cu[(long)i * cs] - row0;
}

/* Long TP4 rows (four-head indexer). Note: four lanes cooperate on each key,
 * so the 128-element FP8 dot product uses a 4-lane tree reduction rather than
 * strict ascending scalar order (analogous to libr4d's WMMA scorer). */
constexpr int kScThreads = 128;   /* 4 waves */
constexpr int kScWaves   = 4;

template <int NR, bool Packed = false>
__global__ __launch_bounds__(kScThreads) void dsa_token_score_h4_kernel(
    const uint8_t* __restrict__ q, const float* __restrict__ qs,
    const float* __restrict__ gate, const uint8_t* __restrict__ cache,
    const int32_t* __restrict__ bt, const int32_t* __restrict__ pos,
    const int32_t* __restrict__ cu, float* __restrict__ out, TokenScoreMeta m, int kstep) {
    __shared__ float4 qa[NR * 4][32];
    __shared__ float qs_s[NR * 4], gate_s[NR * 4];
    __shared__ int   sh_seq[NR], sh_rem[NR];
    __shared__ int   seq_k, rem_k;

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int lr0  = (int)blockIdx.y * (Packed ? 1 : NR);
    // Packed boundaries live on device. Launch one candidate per row, retaining
    // only leaders at multiples of NR relative to this sequence's first local
    // row. Clip the last group to the sequence even for ragged/partial batches.
    if constexpr (Packed) {
        const int sr = m.row0 + lr0;
        int end = lr0 + 1;  // uncovered padding still needs a row of -infinity
        for (int i = 0; i < m.seqs; ++i) {
            const int begin = cu[(long)i * m.cur], next = cu[(long)(i + 1) * m.cur];
            if (sr >= begin && sr < next) {
                if ((sr - max(begin, m.row0)) % NR) return;
                end = next - m.row0;
                break;
            }
        }
        m.rows = min(m.rows, end);
    }
    const int tb   = (int)blockIdx.x * kstep;
    const int tend = (int)min((long)m.cols, (long)tb + kstep);

    if (tid < NR) {
        const int lr = lr0 + tid, sr = m.row0 + lr;
        int s = -1;
        if (lr < m.rows) {
            for (int i = 0; i < m.seqs; ++i) {
                if (sr >= cu[(long)i * m.cur] && sr < cu[(long)(i + 1) * m.cur]) {
                    s = i;
                    break;
                }
            }
        }
        const int p = (s >= 0) ? pos[(long)sr * m.pos_s] : -1;
        sh_seq[tid] = (s >= 0 && p >= 0) ? s : -1;
        const long rem_raw = (s >= 0 && p >= 0) ? max(0L, (long)p - m.window + 1) : 0L;
        sh_rem[tid] = (int)min(rem_raw, (long)m.cols);
    }
    __syncthreads();
    if (tid == 0) {
        int sq = -1, rm = 0;
        for (int k = 0; k < NR; ++k) {
            sq = max(sq, sh_seq[k]);
            rm = max(rm, sh_rem[k]);
        }
        seq_k = sq;
        rem_k = rm;
    }
    __syncthreads();

    const int seq = seq_k, rem = rem_k;
    if (seq < 0 || rem <= 0 || tb >= rem) {
        for (long tok = (long)tb + tid; tok < (long)tend; tok += kScThreads) {
            for (int k = 0; k < NR; ++k)
                if (lr0 + k < m.rows) out[(long)(lr0 + k) * m.op + tok] = -INFINITY;
        }
        return;
    }

    for (int s = tid; s < NR * 4; s += kScThreads) {
        const int k = s >> 2, h = s & 3;
        const bool ok = (lr0 + k < m.rows) && (sh_seq[k] >= 0);
        qs_s[s]   = ok ? qs[(long)(lr0 + k) * m.qsr + (long)h * m.qsc] : 0.0f;
        gate_s[s] = ok ? gate[(long)(lr0 + k) * m.gr + (long)h * m.gc] : 0.0f;
    }
    for (int s = wave; s < NR * 4; s += kScWaves) {
        const int k = s >> 2, h = s & 3;
        const bool ok = (lr0 + k < m.rows) && (sh_seq[k] >= 0);
        const uint32_t w = ok ? bytes4(q + (long)(lr0 + k) * m.qr + (long)h * m.qh + lane * 4) : 0u;
        qa[s][lane] = make_float4(r3dh_fp8::e4m3(w & 255),
                                  r3dh_fp8::e4m3((w >> 8) & 255),
                                  r3dh_fp8::e4m3((w >> 16) & 255),
                                  r3dh_fp8::e4m3(w >> 24));
    }
    __syncthreads();

    /* Four lanes cooperate on a key, so all four heads reduce with two shuffles.
     * Each query vector is reused across 32 keys in the block. Each key vector
     * is unpacked just once for all the heads and all NR queries. */
    constexpr int width = 4;
    const int sub = tid % width;
    for (long tok = (long)tb + tid / width; tok < (long)tend; tok += kScThreads / width) {
        const int page = tok < rem ? bt[(long)seq * m.btr + (long)(tok / m.bs) * m.btc] : -1;
        if (page < 0 || page >= m.pages) {
            if (sub == 0) {
                for (int k = 0; k < NR; ++k)
                    if (lr0 + k < m.rows) out[(long)(lr0 + k) * m.op + tok] = -INFINITY;
            }
            continue;
        }
        const uint8_t* key = cache + (long)page * m.kp + (long)(tok % m.bs) * m.kt;
        float acc[NR * 4] = {};
#pragma unroll 2
        for (int c = sub; c < 32; c += width) {
            const uint32_t kw = bytes4(key + c * 4);
            const float4 v = make_float4(r3dh_fp8::e4m3(kw & 255),
                                         r3dh_fp8::e4m3((kw >> 8) & 255),
                                         r3dh_fp8::e4m3((kw >> 16) & 255),
                                         r3dh_fp8::e4m3(kw >> 24));
#pragma unroll
            for (int i = 0; i < NR * 4; ++i) {
                const float4 u = qa[i][c];
                acc[i] += u.x * v.x + u.y * v.y + u.z * v.z + u.w * v.w;
            }
        }
        const float sc = *(const float*)(key + 128);
#pragma unroll
        for (int k = 0; k < NR; ++k) {
            if (lr0 + k >= m.rows) break;
            float val = 0.0f;
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                const int i = k * 4 + h;
                float d = acc[i];
                d += __shfl_xor(d, 2, width);
                d += __shfl_xor(d, 1, width);
                val += fmaxf(d, 0.0f) * qs_s[i] * gate_s[i];
            }
            if (sub == 0)
                out[(long)(lr0 + k) * m.op + tok] = tok < sh_rem[k] ? val * sc * m.norm : -INFINITY;
        }
    }
}

/* General 1..15-head portable scoring kernel: 1 row per block, 8 wave32 waves walking keys. */
constexpr int kScoreThreads = 256;   /* a thread a key */
constexpr int kScorePitch   = 132;   /* bytes a staged key: 128 codes + 4, 33 dwords (odd: no bank aliasing) */

typedef _Float16 h2v __attribute__((ext_vector_type(2)));

/* A block scores 256 keys of one row against HMAX head slots (h live, the rest zero). */
template <int HMAX>
__global__ __launch_bounds__(kScoreThreads) void dsa_lanes_token_score_kernel(
    const uint8_t* __restrict__ q, const float* __restrict__ qs,
    const float* __restrict__ gate, const uint8_t* __restrict__ cache,
    const int32_t* __restrict__ bt, const int32_t* __restrict__ pos,
    const int32_t* __restrict__ cu, float* __restrict__ out, TokenScoreMeta m) {
    __shared__ uint16_t tbl[256];                                   /* E4M3 code -> f16 bits */
    __shared__ __align__(16) uint32_t qh[HMAX * 64];                /* head-major f16 pairs */
    __shared__ __align__(16) uint8_t kb[kScoreThreads * kScorePitch];
    __shared__ float qsv[HMAX], gv[HMAX];
    __shared__ int sh_seq, sh_rem;

    const int tid = (int)threadIdx.x;
    const int r   = (int)blockIdx.y;
    const int t0  = (int)blockIdx.x * kScoreThreads;

    if (tid == 0) {
        int s = -1;
        const int sr = m.row0 + r;
        for (int i = 0; i < m.seqs; ++i) {
            if (sr >= cu[(long)i * m.cur] && sr < cu[(long)(i + 1) * m.cur]) {
                s = i;
                break;
            }
        }
        sh_seq = s;
        const int p = (s >= 0) ? pos[(long)sr * m.pos_s] : -1;
        sh_rem = (s >= 0 && p >= 0) ? max(0, p - m.window + 1) : 0;
    }
    __syncthreads();
    const int seq = sh_seq, rem = sh_rem;
    const int tok = t0 + tid;
    if (t0 >= rem) {                       /* the whole tile is past the remote range */
        if (tok < m.cols) out[(long)r * m.op + tok] = -INFINITY;
        return;
    }

    {
        const _Float16 hv = (_Float16)r3dh_fp8::e4m3((uint32_t)tid);   /* exact */
        tbl[tid] = __builtin_bit_cast(uint16_t, hv);
    }
    if (tid < HMAX) {
        qsv[tid] = tid < m.h ? qs[(long)r * m.qsr + (long)tid * m.qsc] : 0.0f;
        gv[tid]  = tid < m.h ? gate[(long)r * m.gr + (long)tid * m.gc] : 0.0f;
    }

    /* The key tile: 256 rows of 128 codes, a dword a lane a step, coalesced along each key. */
    int page = -1;
    if (seq >= 0 && tok < rem && tok < m.cols) {
        page = bt[(long)seq * m.btr + (long)(tok / m.bs) * m.btc];
        if (page >= m.pages) page = -1;
    }
    __shared__ int pages[kScoreThreads];
    pages[tid] = page;
    __syncthreads();                       /* tbl, pages */

    for (int h = 0; h < HMAX; ++h) {       /* queries: 64 f16 pairs a head */
        if (tid < 64) {
            uint32_t w = 0;
            if (h < m.h) {
                const uint8_t* qp = q + (long)r * m.qr + (long)h * m.qh + tid * 2;
                w = (uint32_t)tbl[qp[0]] | ((uint32_t)tbl[qp[1]] << 16);
            }
            qh[h * 64 + tid] = w;
        }
    }
    for (int j = tid; j < kScoreThreads * 32; j += kScoreThreads) {
        const int b = j >> 5, d = (j & 31) * 4;
        const int p = pages[b];
        const uint32_t w = (p >= 0)
            ? bytes4(cache + (long)p * m.kp + (long)((t0 + b) % m.bs) * m.kt + d)
            : 0u;
        *(uint32_t*)(kb + b * kScorePitch + d) = w;
    }
    __syncthreads();
    if (tok >= m.cols) return;
    if (tok >= rem || page < 0) { out[(long)r * m.op + tok] = -INFINITY; return; }

    float acc[HMAX];
#pragma unroll
    for (int h = 0; h < HMAX; ++h) acc[h] = 0.0f;
    const uint8_t* kr = kb + tid * kScorePitch;
#pragma unroll 4
    for (int d = 0; d < 128; d += 4) {
        const uint32_t w = *(const uint32_t*)(kr + d);
        const uint32_t k01 = (uint32_t)tbl[w & 0xffu] | ((uint32_t)tbl[(w >> 8) & 0xffu] << 16);
        const uint32_t k23 = (uint32_t)tbl[(w >> 16) & 0xffu] | ((uint32_t)tbl[w >> 24] << 16);
        const h2v a = __builtin_bit_cast(h2v, k01), b = __builtin_bit_cast(h2v, k23);
#pragma unroll
        for (int h = 0; h < HMAX; ++h) {
            const h2v qa = __builtin_bit_cast(h2v, qh[h * 64 + d / 2]);
            const h2v qb = __builtin_bit_cast(h2v, qh[h * 64 + d / 2 + 1]);
            acc[h] = __builtin_amdgcn_fdot2(qa, a, acc[h], false);
            acc[h] = __builtin_amdgcn_fdot2(qb, b, acc[h], false);
        }
    }
    float sum = 0.0f;
#pragma unroll
    for (int h = 0; h < HMAX; ++h) sum += fmaxf(acc[h], 0.0f) * qsv[h] * gv[h];
    const float k_sc = *(const float*)(cache + (long)page * m.kp + (long)(tok % m.bs) * m.kt + 128);
    out[(long)r * m.op + tok] = sum * k_sc * m.norm;
}

}  // namespace

extern "C" int r3d_rad_dsa_token_score_lanes(const RadArgs* a, RadStream s) {
    if (!a || !a->t || a->n_t < 8) return R3DH_NO(RAD_E_INVAL);
    RadTensor q = a->t[0], qs = a->t[1], gate = a->t[2], out = a->t[7];
    const RadTensor &cache = a->t[3], &bt = a->t[4], &pos = a->t[5],
                    &cu = a->t[6];
    const RadTensor* cu_part = r3dh_opt(a, 8);
    for (int i = 0; i < 8; ++i)
        if (!a->t[i].data) return R3DH_NO(RAD_E_INVAL);

    const long n      = (long)r3dh_geti_or(a, "n", 0);
    const long h      = (long)r3dh_geti_or(a, "heads", 0);
    const long win    = (long)r3dh_geti_or(a, "window", -1);
    const long bs     = (long)r3dh_geti_or(a, "block_size", 0);
    const long seqs_p = (long)r3dh_geti_or(a, "seqs", 0);
    const long part   = (long)r3dh_geti_or(a, "row_part", -1);
    /* A flat plane holds rows packed at the table's live columns: read it as [rows, live]. */
    if (out.rank == 1 && bt.rank == 2 && gate.rank >= 1) {
        const long live = (long)bt.shape[1] * bs, r = std::min<long>((long)gate.shape[0],
                                                                     (long)r3dh_geti_or(a, "M", gate.shape[0]));
        if (bs < 1 || live < 1 || live > INT_MAX - 31 || r < 1 || out.stride[0] != 1 ||
            (long)out.shape[0] < r * live)
            return R3DH_NO(RAD_E_SHAPE);
        out.rank = 2;
        out.shape[0] = r; out.shape[1] = live;
        out.stride[0] = live; out.stride[1] = 1;
    }
    const long M_t    = out.rank >= 2 ? (long)out.shape[0] : 0;
    const long M_b    = (long)r3dh_geti_or(a, "M", M_t);
    const long M_p    = std::min(M_t, M_b);

    if (h > 0 && q.rank == 2 && qs.rank == 2 && qs.shape[1] == 1 && gate.rank == 2 &&
        q.shape[0] == gate.shape[0] * h && qs.shape[0] == q.shape[0]) {
        q.rank = 3;
        q.shape[0] = gate.shape[0];
        q.shape[2] = q.shape[1];
        q.shape[1] = h;
        q.stride[2] = q.stride[1];
        q.stride[1] = q.stride[0];
        q.stride[0] *= h;
        qs.shape[0] = gate.shape[0];
        qs.shape[1] = h;
        qs.stride[1] = qs.stride[0];
        qs.stride[0] *= h;
    }

    if (M_t < 1 || M_b < 1 || M_p < 1 || M_p > 65535 || n != 128 || h < 1 || h > 15 || win < 0 ||
        bs < 1 || seqs_p < 1)
        return R3DH_NO(RAD_E_SHAPE);
    if (!is_f8e4m3(&q) || !is_f32(&qs) || !is_f32(&gate) || !is_u8(&cache) ||
        !is_i32(&bt) || !is_i32(&pos) || !is_i32(&cu) || !is_f32(&out))
        return R3DH_NO(RAD_E_DTYPE);
    if (cu_part && part < 0) return R3DH_NO(RAD_E_INVAL);
    if (cu_part && !is_i32(cu_part)) return R3DH_NO(RAD_E_DTYPE);

    const long rows = M_p;
    if (part > 0 && part > INT_MAX / rows) return R3DH_NO(RAD_E_SHAPE);
    const long row0 = part > 0 ? part * rows : 0;

    if (out.rank != 2 || out.shape[0] < rows || out.shape[1] < 1 ||
        out.shape[1] > INT_MAX - 31 || out.stride[1] != 1 || out.stride[0] < out.shape[1])
        return R3DH_NO(RAD_E_SHAPE);
    if (q.rank != 3 || q.shape[0] < row0 + rows || q.shape[1] != h || q.shape[2] != n ||
        q.stride[2] != 1 || q.stride[1] < n || q.stride[0] < h * q.stride[1])
        return R3DH_NO(RAD_E_SHAPE);
    if (qs.rank != 2 || qs.shape[0] < row0 + rows || qs.shape[1] != h || qs.stride[1] < 1 ||
        qs.stride[0] < h * qs.stride[1])
        return R3DH_NO(RAD_E_SHAPE);
    if (gate.rank != 2 || gate.shape[0] < row0 + rows || gate.shape[1] != h ||
        gate.stride[1] < 1 || gate.stride[0] < h * gate.stride[1])
        return R3DH_NO(RAD_E_SHAPE);
    if (pos.rank != 1 || pos.shape[0] < row0 + rows || pos.stride[0] < 1)
        return R3DH_NO(RAD_E_SHAPE);
    if (cache.rank != 4 || cache.shape[0] < 1 || cache.shape[0] > INT_MAX ||
        cache.shape[1] != 1 || cache.shape[2] != bs || cache.shape[3] < 132 ||
        (cache.shape[3] % 4) != 0 || cache.stride[3] != 1 || cache.stride[2] < cache.shape[3] ||
        (cache.stride[2] % 4) != 0 || cache.stride[0] < bs * cache.stride[2] ||
        (cache.stride[0] % 4) != 0 || ((uintptr_t)cache.data & 3) != 0)
        return R3DH_NO(RAD_E_SHAPE);
    if (bt.rank != 2 || bt.shape[0] < 1 || bt.shape[0] > INT_MAX || bt.shape[1] < 1 ||
        bt.stride[1] < 1 || bt.stride[0] < bt.shape[1] * bt.stride[1])
        return R3DH_NO(RAD_E_SHAPE);
    if (cu.rank != 1 || cu.shape[0] != bt.shape[0] + 1 || cu.stride[0] < 1)
        return R3DH_NO(RAD_E_SHAPE);
    if (out.shape[1] > bt.shape[1] * bs) return R3DH_NO(RAD_E_SHAPE);
    if (cu_part && (cu_part->rank != 1 || cu_part->shape[0] != cu.shape[0] || cu_part->stride[0] < 1))
        return R3DH_NO(RAD_E_SHAPE);

    if (part > 0) {
        q.data    = (uint8_t*)q.data + row0 * q.stride[0];
        qs.data   = (float*)qs.data + row0 * qs.stride[0];
        gate.data = (float*)gate.data + row0 * gate.stride[0];
    }

    const float norm = 1.0f / std::sqrt((float)(h * n));
    TokenScoreMeta m{
        (long)q.stride[0], (long)q.stride[1], (long)qs.stride[0], (long)qs.stride[1],
        (long)gate.stride[0], (long)gate.stride[1], (long)cache.stride[0], (long)cache.stride[2],
        (long)bt.stride[0], (long)bt.stride[1], (long)cu.stride[0], (long)pos.stride[0],
        (long)out.stride[0], (int)rows, (int)out.shape[1], (int)bt.shape[0], (int)cache.shape[0],
        (int)bs, (int)win, (int)row0, norm, (int)h, 1
    };

    if (cu_part) {
        const int rc = R3DH_EMIT(s, dsa_lanes_rebase_cu_kernel, dim3(1), dim3(64), 0,
                                 (const int32_t*)cu.data, (int32_t*)cu_part->data,
                                 (long)cu.stride[0], (long)cu_part->stride[0],
                                 (int)cu.shape[0], (int)row0);
        if (rc != RAD_OK) return rc;
    }

    if (h == 4 && win == 0 && m.cols > 12288) {
        // Only share decoded keys among queries using the same page table.
        const bool packed = m.seqs > 1 && rows <= 24 && rows >= 2L * m.seqs;
        const int nr = packed ? (rows >= 3L * m.seqs ? 3 : 2)
                              : m.seqs != 1 ? 1 : rows >= 8 ? 8 : rows >= 4 ? 4 : 1;
        const long gy = (rows + nr - 1) / nr;
        const long candidates = packed ? rows : gy;
        const long want_gx = std::max(1L, 512L / gy);
        const long raw_step = (m.cols + want_gx - 1) / want_gx;
        const int kstep = (int)std::min(1024L, ((raw_step + 31) / 32) * 32);
        const unsigned gx = (unsigned)(((long)m.cols + kstep - 1) / kstep);
#define SCORE_H4(NR, PACKED)                                                                            \
        R3DH_EMIT(s, (dsa_token_score_h4_kernel<NR, PACKED>), dim3(gx, (unsigned)candidates), dim3(kScThreads), \
                  0, (const uint8_t*)q.data, (const float*)qs.data, (const float*)gate.data,     \
                  (const uint8_t*)cache.data, (const int32_t*)bt.data, (const int32_t*)pos.data, \
                  (const int32_t*)cu.data, (float*)out.data, m, kstep)
        if (packed && nr == 3) return SCORE_H4(3, true);
        if (packed) return SCORE_H4(2, true);
        if (nr == 8) return SCORE_H4(8, false);
        if (nr == 4) return SCORE_H4(4, false);
        return SCORE_H4(1, false);
#undef SCORE_H4
    }

#define TOKEN_SCORE_LAUNCH(HH)                                                                   \
    R3DH_EMIT(s, (dsa_lanes_token_score_kernel<HH>),                                                   \
              dim3((unsigned)((m.cols + kScoreThreads - 1) / kScoreThreads), (unsigned)m.rows),  \
              dim3((unsigned)kScoreThreads), 0, (const uint8_t*)q.data, (const float*)qs.data,   \
              (const float*)gate.data, (const uint8_t*)cache.data, (const int32_t*)bt.data,      \
              (const int32_t*)pos.data, (const int32_t*)cu.data, (float*)out.data, m)
    if (h <= 4)  return TOKEN_SCORE_LAUNCH(4);
    if (h <= 8)  return TOKEN_SCORE_LAUNCH(8);
    return TOKEN_SCORE_LAUNCH(16);
#undef TOKEN_SCORE_LAUNCH
}
