// r4d_attn_window_small_h64.hip -- attn_paged (docs/OPS.md) at head_dim 64 for a causal sliding
// window of at most kWinMax keys over a bf16 cache: Ming-3.0-tts's vocoder and reference encoder
// (a 65-key window, 14 query heads over 2 KV heads, a few dozen rows a pass).
//
// The windowed kernel (r4d_attn_paged_window.hip) is built for decode over a long context: a wave
// a query row, sixteen keys a step. At a short window and a short query it spends ~8 us a key tile
// on that serial walk, splits the key range to hide it, and merges the partials through the
// arena's scratch in a second launch, whose placement then moves the vocode pass by 10% either way.
//
// Here one block takes kPos query positions of one sequence on one KV head (kPos * GQA rows): the
// keys their windows reach go to LDS in one round of loads (block table, then every piece). Each
// score is a dot over the 64 columns in order in f32 (q times k times its descale) times `scale`,
// as libref takes it; the softmax a wave a row (its max and sum butterflies, so the sum's order is
// not libref's); the weighted values accumulated over the keys in order, times 1 / sum, rounded to
// bf16. A row with no visible key is zero. No split, no scratch, no merge.
#include "r4d_args.h"
#include "r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_plugin.h"

#include <cmath>

namespace {

constexpr int kHd = 64;
constexpr int kPos = 2;                    // query positions a block
constexpr int kWinMax = 93;                // the widest window served
constexpr int kKeyMax = kWinMax + kPos - 1;  // keys a block reads at most
constexpr int kThreads = 256;
constexpr int kKp = kHd + 8;               // an LDS key row in bf16: 144 bytes, 16-byte rows whose
                                           // 128-bit reads land on distinct banks, 8 lanes a pass

// rad_f32_to_bf16: round to nearest even, a NaN quieted.
__device__ __forceinline__ uint16_t ws_bf16(float f) {
    const uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

struct WsArgs {
    const uint16_t* q;
    long q_rs;                     // query row pitch, elements; heads are kHd apart
    const uint16_t* kv;            // [blocks, kv_heads, 16, 2 * kHd]
    long kv_sb, kv_sh;             // block and head strides, elements
    const int32_t* bt;
    long bt_rs;
    int max_blocks;
    const int32_t* seqused;
    const int32_t* cu;             // null: every sequence has q_len rows
    const float *kdes, *vdes;      // null: 1
    uint16_t* o;
    long o_rs;
    int q_len, tps, kv_heads, window, q_vec;   // q_vec: 16-byte query rows
    float scale;
};

__device__ __forceinline__ float ws_wave_max(float v) {
#pragma unroll
    for (int m = 16; m >= 1; m >>= 1) v = fmaxf(v, __shfl_xor(v, m, 32));
    return v;
}
__device__ __forceinline__ float ws_wave_sum(float v) {
#pragma unroll
    for (int m = 16; m >= 1; m >>= 1) v += __shfl_xor(v, m, 32);
    return v;
}

template <int G>
__device__ __forceinline__ void ws_run(const WsArgs& A) {
    constexpr int R = kPos * G;                            // rows a block
    constexpr int NL = (kKeyMax * 16 + kThreads - 1) / kThreads;   // 16-byte pieces a thread
    constexpr int NW = kThreads / 32, NJ = (kKeyMax + 31) / 32;     // waves; keys a lane
    constexpr int RG = kThreads / kHd, RPT = (R + RG - 1) / RG;     // row groups; rows a thread
    constexpr int SWP = (kKeyMax + 3) / 4 * 4;             // score rows in 16-byte steps
    __shared__ __attribute__((aligned(16))) uint32_t sk[kKeyMax * kKp / 2], sv[kKeyMax * kKp / 2];
    __shared__ __attribute__((aligned(16))) float sq[R][kHd], sw[R][SWP];
    __shared__ float sinv[R];
    __shared__ int sok[kKeyMax];

    const int tid = threadIdx.x, kh = blockIdx.y, lane = tid & 31, wave = tid >> 5;
    const int s = blockIdx.x / A.tps, t = blockIdx.x - s * A.tps;
    int tokb, qlen;
    if (A.cu) { tokb = A.cu[s]; qlen = A.cu[s + 1] - tokb; }
    else      { tokb = s * A.q_len; qlen = A.q_len; }
    const int p0 = t * kPos;
    const int np = min(kPos, qlen - p0);
    if (np <= 0) return;                                   // uniform across the block
    const int ctx = A.seqused[s];
    const int pos0 = ctx - qlen + p0;                      // the first row's position
    const int jend = min(ctx, A.max_blocks * 16);          // keys past the table are never read
    const int klo = max(0, pos0 - A.window + 1);
    const int khi = min(pos0 + np - 1, jend - 1);
    const int nk = khi >= klo ? khi - klo + 1 : 0;         // <= kKeyMax: the launch checks window
    const int nr = np * G;
    const float kds = A.kdes ? A.kdes[(long)s * A.kv_heads + kh] : 1.0f;
    const float vds = A.vdes ? A.vdes[(long)s * A.kv_heads + kh] : 1.0f;

    // The keys: sixteen 16-byte pieces a slot, K the first eight, V the last eight. Every block
    // table entry is read first and every piece issued after, so the window costs two round trips.
    int blk[NL];
#pragma unroll
    for (int u = 0; u < NL; ++u) {
        const int i = tid + u * kThreads;
        blk[u] = i < nk * 16 ? A.bt[(long)s * A.bt_rs + ((klo + (i >> 4)) >> 4)] : -1;
    }
    uint4 pc[NL];
#pragma unroll
    for (int u = 0; u < NL; ++u) {
        const int i = tid + u * kThreads, key = klo + (i >> 4);
        pc[u] = make_uint4(0u, 0u, 0u, 0u);
        if (blk[u] >= 0)
            pc[u] = *(const uint4*)(A.kv + (long)blk[u] * A.kv_sb + (long)kh * A.kv_sh +
                                    (long)(key & 15) * (2 * kHd) + (i & 15) * 8);
    }
    // The queries, eight columns a thread: row r is position p0 + r / G, head kh * G + r % G.
    if (tid < nr * (kHd / 8)) {
        const int r = tid >> 3, c = (tid & 7) * 8, p = r / G, g = r - p * G;
        const uint16_t* src = A.q + (long)(tokb + p0 + p) * A.q_rs + (long)(kh * G + g) * kHd + c;
        if (A.q_vec) {
            const uint4 w = *(const uint4*)src;
            const uint32_t ww[4] = { w.x, w.y, w.z, w.w };
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                sq[r][c + 2 * e] = bf16_to_f32((uint16_t)(ww[e] & 0xffffu));
                sq[r][c + 2 * e + 1] = bf16_to_f32((uint16_t)(ww[e] >> 16));
            }
        } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) sq[r][c + e] = bf16_to_f32(src[e]);
        }
    }
#pragma unroll
    for (int u = 0; u < NL; ++u) {
        const int i = tid + u * kThreads;
        if (i >= nk * 16) continue;
        const int j = i >> 4, part = i & 15;
        if (part == 0) sok[j] = blk[u] >= 0;
        *(uint4*)((part < 8 ? sk : sv) + j * (kKp / 2) + (part & 7) * 4) = pc[u];
    }
    __syncthreads();

    // Scores: each a dot over the 64 columns in order, q times k times its descale, times scale.
    const uint16_t* v16 = (const uint16_t*)sv;
    for (int i = tid; i < nr * nk; i += kThreads) {
        const int r = i / nk, j = i - r * nk, key = klo + j, pos = pos0 + r / G;
        float sc = -INFINITY;
        if (sok[j] && key <= pos && pos - key < A.window) {
            const uint4* kr = (const uint4*)(sk + j * (kKp / 2));
            const float4* qr = (const float4*)sq[r];
            float dot = 0.0f;
#pragma unroll
            for (int c = 0; c < kHd / 8; ++c) {
                const uint4 kw = kr[c];
                const float4 qa = qr[2 * c], qb = qr[2 * c + 1];
                const uint32_t w[4] = { kw.x, kw.y, kw.z, kw.w };
                const float qv[8] = { qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w };
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    dot += qv[2 * e] * (bf16_to_f32((uint16_t)(w[e] & 0xffffu)) * kds);
                    dot += qv[2 * e + 1] * (bf16_to_f32((uint16_t)(w[e] >> 16)) * kds);
                }
            }
            sc = dot * A.scale;
        }
        sw[r][j] = sc;
    }
    __syncthreads();
    // The softmax, a wave a row: exp(s - max), and 1 / the sum (zero for a row with no key).
    for (int r = wave; r < nr; r += NW) {
        float v[NJ], mx = -INFINITY;
#pragma unroll
        for (int u = 0; u < NJ; ++u) {
            const int j = lane + u * 32;
            v[u] = j < nk ? sw[r][j] : -INFINITY;
            mx = fmaxf(mx, v[u]);
        }
        mx = ws_wave_max(mx);
        float sum = 0.0f;
#pragma unroll
        for (int u = 0; u < NJ; ++u) {
            const int j = lane + u * 32;
            const float w = (mx == -INFINITY || j >= nk) ? 0.0f : expf(v[u] - mx);
            if (j < SWP) sw[r][j] = w;                     // zeros past nk, for the 4-key steps
            sum += w;
        }
        sum = ws_wave_sum(sum);
        if (lane == 0) sinv[r] = sum > 0.0f ? 1.0f / sum : 0.0f;
    }
    __syncthreads();
    // The values: a thread a column of RPT rows, the keys in order, one V read a key.
    const int d = tid & (kHd - 1), rg = tid / kHd;
    float acc[RPT];
#pragma unroll
    for (int i = 0; i < RPT; ++i) acc[i] = 0.0f;
    // Four keys a step (the score row is padded with zeros past nk, so a step never reads past).
    for (int j0 = 0; j0 < nk; j0 += 4) {
        float vv[4];
#pragma unroll
        for (int e = 0; e < 4; ++e)
            vv[e] = j0 + e < nk ? bf16_to_f32(v16[(j0 + e) * kKp + d]) * vds : 0.0f;
#pragma unroll
        for (int i = 0; i < RPT; ++i) {
            const int r = rg + i * RG;
            if (r >= nr) continue;
            const float4 w = *(const float4*)&sw[r][j0];
            acc[i] += w.x * vv[0];
            acc[i] += w.y * vv[1];
            acc[i] += w.z * vv[2];
            acc[i] += w.w * vv[3];
        }
    }
#pragma unroll
    for (int i = 0; i < RPT; ++i) {
        const int r = rg + i * RG;
        if (r >= nr) continue;
        const int p = r / G, g = r - p * G;
        A.o[(long)(tokb + p0 + p) * A.o_rs + (long)(kh * G + g) * kHd + d] = ws_bf16(acc[i] * sinv[r]);
    }
}

template <int G, class CH>
__global__ __launch_bounds__(kThreads) void attn_window_small_kernel(WsArgs A) {
    if (CH::on) r4d_chain_wait_vec();
    ws_run<G>(A);
    if (CH::on) r4d_chain_done();
}

enum { WS_Q = 0, WS_KV, WS_BT, WS_SU, WS_KD, WS_VD, WS_CU, WS_OUT };

template <int G>
int launch_window_small(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 8) return R4D_NO(RAD_E_INVAL);
    const RadTensor* q = rad_arg_in(a, WS_Q);
    const RadTensor* kv = rad_arg_in(a, WS_KV);
    const RadTensor* bt = rad_arg_in(a, WS_BT);
    const RadTensor* su = rad_arg_in(a, WS_SU);
    const RadTensor* kd = rad_arg_in(a, WS_KD);
    const RadTensor* vd = rad_arg_in(a, WS_VD);
    const RadTensor* cu = rad_arg_in(a, WS_CU);
    const RadTensor* o = rad_arg_in(a, WS_OUT);
    if (!q || !kv || !bt || !su || !o) return R4D_NO(RAD_E_INVAL);
    if (r4d_geti_or(a, "head_dim", kHd) != kHd || r4d_geti_or(a, "gqa", G) != G ||
        r4d_geti_or(a, "block_size", 16) != 16)
        return R4D_NO(RAD_E_SHAPE);
    const long long window = r4d_geti_or(a, "window", 0);
    if (r4d_geti_or(a, "causal", 1) != 1 || window < 1 || window > kWinMax)
        return R4D_NO(RAD_E_UNSUPPORTED);
    if (q->dtype != RAD_BF16 || o->dtype != RAD_BF16 || kv->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    if (bt->dtype != RAD_I32 || su->dtype != RAD_I32 || (cu && cu->dtype != RAD_I32))
        return R4D_NO(RAD_E_DTYPE);
    if ((kd && kd->dtype != RAD_F32) || (vd && vd->dtype != RAD_F32)) return R4D_NO(RAD_E_DTYPE);
    if (kv->rank != 4 || kv->shape[2] != 16 || kv->shape[3] != 2 * kHd) return R4D_NO(RAD_E_SHAPE);
    if (kv->stride[3] != 1 || kv->stride[2] != 2 * kHd || kv->stride[0] % 8 || kv->stride[1] % 8 ||
        !r4d_aligned(kv->data, 16))
        return R4D_NO(RAD_E_STRIDE);
    const long long kvh = kv->shape[1];
    if (kvh < 1 || kvh > 65535) return R4D_NO(RAD_E_SHAPE);
    long long rows = 0, qh = 0, q_rs = 0, orows = 0, oh = 0, o_rs = 0;
    if (!r4d_head_rows(q, kHd, &rows, &qh, &q_rs) || !r4d_head_rows(o, kHd, &orows, &oh, &o_rs))
        return R4D_NO(RAD_E_STRIDE);
    if (qh != kvh * G || oh != qh || orows < rows) return R4D_NO(RAD_E_SHAPE);
    if (rows == 0) return RAD_OK;
    const long long n_seq = rad_tensor_numel(su);
    if (n_seq < 1 || n_seq > (1 << 24)) return R4D_NO(RAD_E_SHAPE);
    if ((kd && rad_tensor_numel(kd) < n_seq * kvh) || (vd && rad_tensor_numel(vd) < n_seq * kvh))
        return R4D_NO(RAD_E_SHAPE);
    long long max_blocks = 0, bt_rs = 0;
    if (bt->rank >= 2) {
        if (bt->stride[bt->rank - 1] != 1) return R4D_NO(RAD_E_STRIDE);
        max_blocks = bt->shape[bt->rank - 1];
        bt_rs = bt->stride[bt->rank - 2];
        if (rad_tensor_numel(bt) / max_blocks < n_seq) return R4D_NO(RAD_E_SHAPE);
    } else {
        max_blocks = rad_tensor_numel(bt) / n_seq;
        bt_rs = max_blocks;
    }
    if (max_blocks <= 0 || max_blocks > (1 << 26)) return R4D_NO(RAD_E_SHAPE);
    // A uniform batch, or (with cu) a bound on any one sequence's rows.
    long long qlen = 0;
    if (!cu) {
        if (rows % n_seq) return R4D_NO(RAD_E_SHAPE);
        qlen = rows / n_seq;
    } else {
        if (rad_tensor_numel(cu) != n_seq + 1 || !r4d_contig(cu)) return R4D_NO(RAD_E_SHAPE);
        qlen = r4d_geti_or(a, "q_len", rows);
        if (qlen <= 0 || qlen > rows) qlen = rows;
    }
    const long long tps = (qlen + kPos - 1) / kPos;
    if (n_seq * tps > 0x7fffffffll) return R4D_NO(RAD_E_SHAPE);

    WsArgs A{};
    A.q = (const uint16_t*)q->data;           A.q_rs = (long)q_rs;
    A.q_vec = r4d_aligned(q->data, 16) && q_rs % 8 == 0;
    A.kv = (const uint16_t*)kv->data;         A.kv_sb = (long)kv->stride[0];  A.kv_sh = (long)kv->stride[1];
    A.bt = (const int32_t*)bt->data;          A.bt_rs = (long)bt_rs;  A.max_blocks = (int)max_blocks;
    A.seqused = (const int32_t*)su->data;
    A.cu = cu ? (const int32_t*)cu->data : nullptr;
    A.kdes = kd ? (const float*)kd->data : nullptr;
    A.vdes = vd ? (const float*)vd->data : nullptr;
    A.o = (uint16_t*)o->data;                 A.o_rs = (long)o_rs;
    A.q_len = (int)qlen;
    A.tps = (int)tps;
    A.kv_heads = (int)kvh;
    A.window = (int)window;
    A.scale = (float)r4d_getf(a, "scale", 1.0 / std::sqrt((double)kHd));
    const dim3 grid((unsigned)(n_seq * tps), (unsigned)kvh);
    const bool chain = r4d_geti_or(a, "chain", 0) != 0 && r4d_chain_rows_ok(rows);
    return chain ? R4D_EMIT(stream, (attn_window_small_kernel<G, r4dchain>), grid, dim3(kThreads), 0, A)
                 : R4D_EMIT(stream, (attn_window_small_kernel<G, R4dUnchained>), grid, dim3(kThreads), 0, A);
}

}  // namespace

extern "C" int r4d_rad_attn_window_small_h64_gqa7_bf16(const RadArgs* a, RadStream stream) {
    return launch_window_small<7>(a, stream);
}
