// Halo attention dispatch for a DFlash2 drafter with eight queries per KV head at head_dim 128 and
// a sliding window: RadixArk/Qwen4-35B-A3B-Dflash2 (16 query heads over 2, window 2048). The same
// instantiation of the h128 prefill and split-KV decode templates with WIN = 1 as
// halo_attn_paged_h128_gqa2w.hip, at gqa 8.
//
// Both bands: decode (q_len * gqa <= 64, so q_len <= 8: the drafter's block of 8) and the
// query-tiled prefill kernel (its context pass). window >= 1 only. The bf16 and int8 caches, as in
// libr4d (the drafter declares no fp8 cache).
#include "halo.h"
#include "halo_args.h"
#include "halo_attn_args.h"
#include "halo_common.h"
#include <cmath>
#include <algorithm>
using std::max;
#include "halo_attn_prefill_h256_gqa6.hip"

#define B_HEAD_DIM   128
#define B_GQA          8
#define B_BLOCK_SIZE  16

// ---- prefill ---------------------------------------------------------------------------------
// The windowless h128 prefill option set (halo_attn_paged_gqa8.hip, G8_P_OPT_128: no O_KWIDE, which
// is a head_dim 256 fetch, K prefetch 4) with WIN on. At gqa 8 a block covers NWARPS * 16 / 8 = 48
// query positions. window <= 0 would give full attention, but the rows never send one here.
#define P_NWARPS 24
#define P_TILE   48
#define P_OPT    3430923

template <int KVP, int XOPT = 0>
static int prefill_launch_h128_gqa8w(const HaloArgs* a, hipStream_t s) {
    if (a->head_dim != B_HEAD_DIM || a->block_size != B_BLOCK_SIZE) return -1;
    if (a->q_heads / a->kv_heads != B_GQA) return -2;
    // The shared launch: the query-tiled grid unsplit (these rows set no split), in the form the
    // part takes (the narrow form, halo_attn_prefill_h256_gqa6.hip).
    return halo_prefill_launch<P_NWARPS, P_TILE, B_HEAD_DIM, B_GQA, B_BLOCK_SIZE, KVP,
                               P_OPT | XOPT, 1>(a, s);
}

extern "C" int halo_attn_prefill_h128_gqa8w_bf16kv(const HaloArgs* a, hipStream_t s) {
    return prefill_launch_h128_gqa8w<1>(a, s);
}
extern "C" int halo_attn_prefill_h128_gqa8w_i8kv(const HaloArgs* a, hipStream_t s) {
    return prefill_launch_h128_gqa8w<0, O_KVI8>(a, s);
}

/* Prefill RadArgs wrappers. */
extern "C" int halo_rad_attn_prefill_h128_gqa8w_bf16(const RadArgs* a, RadStream s) {
    HaloArgs r;
    int rc = fill_paged(a, &r, B_HEAD_DIM);
    if (rc != RAD_OK) return rc;
    return halo_attn_prefill_h128_gqa8w_bf16kv(&r, (hipStream_t)s);
}
/* The int8 cache: a token's row is 2 * 128 + 4 bytes. */
extern "C" int halo_rad_attn_prefill_h128_gqa8w_i8(const RadArgs* a, RadStream s) {
    HaloArgs r;
    int rc = fill_paged_row(a, &r, B_HEAD_DIM, 2 * B_HEAD_DIM + 4);
    if (rc != RAD_OK) return rc;
    return halo_attn_prefill_h128_gqa8w_i8kv(&r, (hipStream_t)s);
}

// ============================================================== the split-KV decode leg
//
// Same geometry, the decode band (q_len * gqa <= 64, so q_len <= 8), with the window bit on: the
// body halo_attn_decode_h256_gqa6.hip instantiated at h128/gqa8 with WIN = 1.
#include "halo_attn_decode_h256_gqa6.hip"

#define B_TILE HALO_D_TILE
// The h256/gqa6 decode option set, as the gqa2w unit takes it: libr4d's h128 windowed set adds
// O_KRAW, a gfx12 shape this port does not instantiate; the set's GPREV turns itself off at
// head_dim 128.
#define B_OPT  HALO_D_OPT

extern "C" long halo_attn_decode_h128_gqa8w_scratch_bytes(const HaloArgs* a) {
    return decode_scratch_bytes<B_OPT, 1>(a);
}

extern "C" int halo_attn_decode_h128_gqa8w_bf16kv(const HaloArgs* a, hipStream_t s) {
    return decode_launch<B_HEAD_DIM, B_GQA, B_BLOCK_SIZE, B_OPT, 1, 1>(a, s);
}
// The int8 cache: K is widened from the paged cache a fragment at a time.
extern "C" int halo_attn_decode_h128_gqa8w_i8kv(const HaloArgs* a, hipStream_t s) {
    return decode_launch<B_HEAD_DIM, B_GQA, B_BLOCK_SIZE, B_OPT | O_KVI8, 0, 1>(a, s);
}

/* ---- the plugin ABI entry points of the decode band */
#define DEF_HDEC_SCR(name, ...)                                                                    \
    extern "C" int64_t name(const RadArgs* a) {                                                    \
        return decode_scratch<B_HEAD_DIM, B_GQA, B_BLOCK_SIZE, B_OPT, 1>(a, ##__VA_ARGS__);        \
    }
#define DEF_HDEC(name, fn, ...)                                                                    \
    extern "C" int name(const RadArgs* a, RadStream s) {                                           \
        HaloArgs r;                                                                                \
        const int rc = decode_common<B_HEAD_DIM, B_GQA, B_BLOCK_SIZE, B_OPT, 1>(a, &r, ##__VA_ARGS__); \
        return rc != RAD_OK ? rc : fn(&r, (hipStream_t)s);                                         \
    }

DEF_HDEC_SCR(halo_rad_attn_decode_h128_gqa8w_scratch)
DEF_HDEC(halo_rad_attn_decode_h128_gqa8w_bf16, halo_attn_decode_h128_gqa8w_bf16kv)
DEF_HDEC_SCR(halo_rad_attn_decode_h128_gqa8w_i8_scratch, 2 * B_HEAD_DIM + 4)
DEF_HDEC(halo_rad_attn_decode_h128_gqa8w_i8, halo_attn_decode_h128_gqa8w_i8kv, 2 * B_HEAD_DIM + 4)
#undef DEF_HDEC
#undef DEF_HDEC_SCR
