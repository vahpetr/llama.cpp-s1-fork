// R4D attention dispatch for head_dim 128, 3 queries per KV head (e.g.
// TensorFold/NemoChonk-Nano-95B-A7B-DFlash2: 24 query heads over 8 KV heads,
// 4 sliding-window 4096 layers + 1 full non-causal layer).
// Instantiates the h256/gqa6 kernel templates with WIN = 1, which serves both
// window == 0 (full attention) and window >= 1 (sliding window).
#include "r4d.h"
#include "r4d_attn_args.h"
#include "r4d_attn_gqa3.h"
#include "r4d_common.h"
#include <cmath>
#include <algorithm>
using std::max;
#include "r4d_attn_prefill_h256_gqa6.hip"
#include "r4d_attn_decode_h256_gqa6.hip"

#define CHK3() do { hipError_t e_ = hipGetLastError(); if (e_ != hipSuccess) return -100 - (int)e_; } while (0)

#define B_HEAD_DIM   128
#define B_GQA          3
#define B_BLOCK_SIZE  16
#define B_TILE 16
#define B_OPT  20207163

extern "C" long r4d_attn_decode_h128_gqa3_scratch_bytes(const R4DArgs* a) {
    return r4d_decode_scratch(a, r4d_decode_splits_win(a, B_TILE), B_OPT);
}

extern "C" int r4d_attn_decode_h128_gqa3_i8kv(const R4DArgs* a, hipStream_t s) {
    if (a->kv_heads <= 0 || a->q_heads != a->kv_heads * B_GQA) return -2;
    return r4d_decode_launch_win<B_HEAD_DIM, B_GQA, (B_OPT & ~O_KRAW) | O_KVI8, 0>(a, s);
}

extern "C" int r4d_attn_decode_h128_gqa3_bf16kv(const R4DArgs* a, hipStream_t s) {
    if (a->kv_heads <= 0 || a->q_heads != a->kv_heads * B_GQA) return -2;
    return r4d_decode_launch_win<B_HEAD_DIM, B_GQA, B_OPT, 1>(a, s);
}

// Prefill: BQ = (24 * 16) / 3 = 128 query positions per block; WIN=1 handles window >= 0.
#define P_NWARPS 24
#define P_TILE   48
#define P_OPT    3430923

template <int KVP, int XOPT = 0>
static int prefill_launch_h128_gqa3(const R4DArgs* a, hipStream_t s) {
    if (a->head_dim != B_HEAD_DIM || a->block_size != B_BLOCK_SIZE) return -1;
    if (a->kv_heads <= 0 || a->q_heads != a->kv_heads * B_GQA) return -2;
    constexpr int BQ = (P_NWARPS * 16) / B_GQA;
    dim3 grid((a->q_len + BQ - 1) / BQ, a->kv_heads, a->num_seqs);
    hipLaunchKernelGGL((r4d_attn_prefill_kernel<P_NWARPS, P_TILE, B_HEAD_DIM, B_GQA,
                                                B_BLOCK_SIZE, KVP, P_OPT | XOPT, 1>),
                       grid, dim3(P_NWARPS * 32), 0, s, *a);
    CHK3();
    return 0;
}

extern "C" int r4d_attn_prefill_h128_gqa3_i8kv(const R4DArgs* a, hipStream_t s) {
    return prefill_launch_h128_gqa3<0, O_KVI8>(a, s);
}

extern "C" int r4d_attn_prefill_h128_gqa3_bf16kv(const R4DArgs* a, hipStream_t s) {
    return prefill_launch_h128_gqa3<1>(a, s);
}

extern "C" int r4d_rad_attn_prefill_h128_gqa3_i8(const RadArgs* a, RadStream s) {
    R4DArgs r;
    int rc = fill_paged_row(a, &r, B_HEAD_DIM, 2 * B_HEAD_DIM + 4);
    if (rc != RAD_OK) return rc;
    return r4d_attn_prefill_h128_gqa3_i8kv(&r, (hipStream_t)s);
}

extern "C" int r4d_rad_attn_prefill_h128_gqa3_bf16(const RadArgs* a, RadStream s) {
    R4DArgs r;
    int rc = fill_paged(a, &r, B_HEAD_DIM);
    if (rc != RAD_OK) return rc;
    return r4d_attn_prefill_h128_gqa3_bf16kv(&r, (hipStream_t)s);
}
