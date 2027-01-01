// r4d_attn_dense_rope_h64.hip -- attn_dense_rope (docs/OPS.md) at head_dim 64 over segments of at
// most kSeg rows: the rotary of ds41_rope_rows on q and k, then non-causal attn_dense, in one
// launch. A flow head's blocks attend within entries of two or three rows (Ming-3.0-tts: 16 heads
// a block, 80 blocks a frame), where the rope and the attention were three launches of a few
// microseconds each.
//
// One block a (segment, head), a thread a column of the head. The segment's rows go to LDS
// rotated and rounded to bf16 as ds41_rope_rows stores them; then libref's order: each score a dot
// over the 64 columns in order in f32, the softmax as exp(s - max) with the sum and the weighted
// values accumulated over the keys in order, one multiply by 1 / sum, rounded to bf16. (A 32-lane
// butterfly per score measured slower, 5.4 against 5.0 us at 24 rows: the launch is the cost.)
#include "r4d_args.h"
#include "r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_plugin.h"

#include <cmath>
#include <cstring>

namespace {

constexpr int kHd = 64, kSeg = 8;

// rad_f32_to_bf16: round to nearest even, a NaN quieted.
__device__ __forceinline__ uint16_t ar_bf16(float f) {
    const uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

struct ArArgs {
    const uint16_t *q, *k, *v;
    long qp, kp, vp;               // row pitches, elements
    const float* cs;
    long cp, cst, tab_rows;        // the cos | sin plane's row pitch, column stride, rows
    const int32_t* pos;
    const int32_t* cu;
    uint16_t* o;
    long op;
    int rot, half, gptj;
    float scale;
};

// Column d of a row rotated (or left, past `rot` or at a position outside the table), as bf16.
__device__ __forceinline__ float ar_rotate(const uint16_t* row, int d, long p, const ArArgs& A) {
    const float x = bf16_to_f32(row[d]);
    if (d >= A.rot || p < 0 || p >= A.tab_rows) return x;
    int i, partner;
    bool first;
    if (A.gptj) {
        i = d >> 1;
        partner = d ^ 1;
        first = (d & 1) == 0;
    } else {
        first = d < A.half;
        i = first ? d : d - A.half;
        partner = first ? d + A.half : d - A.half;
    }
    const float c = A.cs[p * A.cp + (long)i * A.cst], s = A.cs[p * A.cp + (long)(A.half + i) * A.cst];
    const float y = bf16_to_f32(row[partner]);
    const float va = first ? x : y, vb = first ? y : x;
    return bf16_to_f32(ar_bf16(first ? va * c - vb * s : va * s + vb * c));
}

__device__ __forceinline__ void ar_run(const ArArgs& A) {
    __shared__ float sq[kSeg][kHd], sk[kSeg][kHd], sv[kSeg][kHd], sw[kSeg][kSeg], sinv[kSeg];
    const int seg = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const long b0 = A.cu[seg];
    const int n = (int)min((long)A.cu[seg + 1] - b0, (long)kSeg);
    for (int r = 0; r < n; ++r) {
        const long m = b0 + r, p = A.pos[m];
        sq[r][d] = ar_rotate(A.q + m * A.qp + h * kHd, d, p, A);
        sk[r][d] = ar_rotate(A.k + m * A.kp + h * kHd, d, p, A);
        sv[r][d] = bf16_to_f32(A.v[m * A.vp + h * kHd + d]);
    }
    __syncthreads();
    if (d < n * n) {
        const int i = d / n, j = d - i * n;
        float dot = 0.0f;
        for (int c = 0; c < kHd; ++c) dot += sq[i][c] * sk[j][c];
        sw[i][j] = dot * A.scale;
    }
    __syncthreads();
    if (d < n) {
        float mx = -INFINITY;
        for (int j = 0; j < n; ++j) mx = fmaxf(mx, sw[d][j]);
        float sum = 0.0f;
        for (int j = 0; j < n; ++j) {
            const float w = expf(sw[d][j] - mx);
            sw[d][j] = w;
            sum += w;
        }
        sinv[d] = sum > 0.0f ? 1.0f / sum : 0.0f;
    }
    __syncthreads();
    for (int i = 0; i < n; ++i) {
        float acc = 0.0f;
        for (int j = 0; j < n; ++j) acc += sw[i][j] * sv[j][d];
        A.o[(b0 + i) * A.op + h * kHd + d] = ar_bf16(acc * sinv[i]);
    }
}

template <class CH>
__global__ __launch_bounds__(kHd) void attn_dense_rope_kernel(ArArgs A) {
    if (CH::on) r4d_chain_wait_vec();
    ar_run(A);
    if (CH::on) r4d_chain_done();
}

enum { AR_Q = 0, AR_K, AR_V, AR_CS, AR_POS, AR_CU, AR_OUT };

}  // namespace

extern "C" int r4d_rad_attn_dense_rope_h64(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 7) return R4D_NO(RAD_E_INVAL);
    const RadTensor *q = &a->t[AR_Q], *k = &a->t[AR_K], *v = &a->t[AR_V], *cs = &a->t[AR_CS];
    const RadTensor *pos = &a->t[AR_POS], *cu = &a->t[AR_CU], *o = &a->t[AR_OUT];
    if (!q->data || !k->data || !v->data || !cs->data || !pos->data || !cu->data || !o->data)
        return R4D_NO(RAD_E_INVAL);
    if (q->dtype != RAD_BF16 || k->dtype != RAD_BF16 || v->dtype != RAD_BF16 ||
        o->dtype != RAD_BF16 || cs->dtype != RAD_F32 || pos->dtype != RAD_I32 ||
        cu->dtype != RAD_I32)
        return R4D_NO(RAD_E_DTYPE);
    const long long hd = r4d_geti_or(a, "head_dim", 0), nh = r4d_geti_or(a, "n_head", 0);
    const long long rot = r4d_geti_or(a, "rot", 0), msl = r4d_geti_or(a, "max_seqlen", 0);
    const char* mode = r4d_gets(a, "mode");
    if (!mode || (std::strcmp(mode, "gptj") && std::strcmp(mode, "neox")))
        return R4D_NO(RAD_E_UNSUPPORTED);
    if (hd != kHd || nh < 1 || rot < 2 || (rot & 1) || rot > hd || msl < 1 || msl > kSeg)
        return R4D_NO(RAD_E_SHAPE);
    long long tq = 0, hq = 0, ldq = 0, tk = 0, hk = 0, ldk = 0, tv = 0, hv = 0, ldv = 0;
    long long to = 0, ho = 0, ldo = 0;
    if (!r4d_head_rows(q, hd, &tq, &hq, &ldq) || !r4d_head_rows(k, hd, &tk, &hk, &ldk) ||
        !r4d_head_rows(v, hd, &tv, &hv, &ldv) || !r4d_head_rows(o, hd, &to, &ho, &ldo))
        return R4D_NO(RAD_E_STRIDE);
    if (hq != nh || hk != nh || hv != nh || ho != nh || tk < tq || tv < tq || to < tq)
        return R4D_NO(RAD_E_SHAPE);
    if (cs->rank != 2 || cs->shape[1] != rot || !r4d_contig(pos) ||
        rad_tensor_numel(pos) < tq || !r4d_contig(cu) || cu->rank != 1 || cu->shape[0] < 2 ||
        cu->shape[0] - 1 > 65535)
        return R4D_NO(RAD_E_SHAPE);
    ArArgs A{};
    A.q = (const uint16_t*)q->data;
    A.k = (const uint16_t*)k->data;
    A.v = (const uint16_t*)v->data;
    A.qp = (long)ldq;
    A.kp = (long)ldk;
    A.vp = (long)ldv;
    A.cs = (const float*)cs->data;
    A.cp = (long)cs->stride[0];
    A.cst = (long)cs->stride[1];
    A.tab_rows = (long)cs->shape[0];
    A.pos = (const int32_t*)pos->data;
    A.cu = (const int32_t*)cu->data;
    A.o = (uint16_t*)o->data;
    A.op = (long)ldo;
    A.rot = (int)rot;
    A.half = (int)(rot / 2);
    A.gptj = std::strcmp(mode, "gptj") == 0;
    A.scale = (float)r4d_getf(a, "scale", 1.0 / std::sqrt((double)hd));
    const dim3 grid((unsigned)(cu->shape[0] - 1), (unsigned)nh);
    const bool chain = r4d_geti_or(a, "chain", 0) != 0 && r4d_chain_rows_ok(tq);
    return chain ? R4D_EMIT(stream, attn_dense_rope_kernel<r4dchain>, grid, dim3(kHd), 0, A)
                 : R4D_EMIT(stream, attn_dense_rope_kernel<R4dUnchained>, grid, dim3(kHd), 0, A);
}
