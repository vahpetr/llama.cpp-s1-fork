/* r3d_kv_store_i4r.hip -- kv_store for the rotated int4 / int6 caches (kv-cache-dtype i4r, i6r;
 * abi/rad_kv_i4r.h) on gfx11: a (token, head)'s K and V rotated (signed Hadamard) and quantised to
 * 4- or 6-bit midrise codes with one f16 scale each, written to the paged cache.
 *
 * libr4d/r4d_model_bf16.hip's kv_store_i4r, ported onto libr3d's
 * wave helpers through r3d_kv_i4r.h, with its chained form. Two waves a (token, head): wave 0 K, wave 1 V, each lane
 * holding head_dim / 32 contiguous elements. The bytes are libref's (rad_kvr_quant), byte for byte;
 * r3d_selftest holds them to that. The streamed form (kv_store_streamed_i4r, the host KV tier) writes the host
 * mirror and the resident ring slot. Head_dim 64, 128 or 256. */
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include "r3dh_launch.h"
#include "r3dh_args.h"
#include "r3dh_common.h"
#include "r3dh_fwht.h"
#include "r3dh_chain.h"
#include "rad_kv_i4r.h"
#include "r3d_kv_i4r.h"

namespace {

// STREAMED (kv_store_streamed_*, the host KV tier): the row goes to the host mirror's block always
// and to the ring slot `res[block]` names when that is in [0, slots), as kv_store_streamed_i8 writes
// it; `blocks` is then the mirror's block count (the id space). libr4d's.
template <int HD, int BITS, int STREAMED>
__device__ __forceinline__ void kv_store_i4r_body(
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const int32_t* __restrict__ slot, uint8_t* __restrict__ kv,
    int32_t* __restrict__ res, uint8_t* __restrict__ host, int32_t* __restrict__ slot_block,
    uint32_t kv_heads, uint32_t block_size, uint32_t blocks, uint32_t slots,
    uint32_t k_ld, uint32_t v_ld, float nrm, int rot) {
    constexpr int VPL = HD / 32;
    const uint32_t t = blockIdx.x, h = blockIdx.y;
    const int lane = (int)(threadIdx.x & 31u), half = (int)(threadIdx.x >> 5);
    const int32_t s = slot[t];
    if (s < 0 || (uint32_t)s / block_size >= blocks) return;
    const uint32_t blk = (uint32_t)s / block_size, off = (uint32_t)s % block_size;
    const uint16_t* src = half ? v + (size_t)t * v_ld : k + (size_t)t * k_ld;
    src += (size_t)h * HD + (size_t)lane * VPL;
    float x[VPL];
#pragma unroll
    for (int j = 0; j < VPL; ++j) x[j] = bf16_to_f32(src[j]);
    constexpr size_t row = (size_t)HD * BITS / 4 + 4;
    const int rot_h = (rot >> half) & 1;
    if constexpr (STREAMED) {
        __shared__ int32_t s_sl;
        if (threadIdx.x == 0)
            s_sl = r3d_kv_stream_claim(res, slot_block, blk, slots, res[blk],
                                       r3d_kv_stream_first(slot, t, s, off));
        __syncthreads();
        const int32_t sl = s_sl;
        const size_t brow = (size_t)kv_heads * block_size * row;
        const size_t o = ((size_t)h * block_size + off) * row;
        r3d_i4r::store_head<HD, BITS>(x, lane, half, nrm, rot_h, host + (size_t)blk * brow + o,
                                      (sl >= 0 && (uint32_t)sl < slots) ? kv + (size_t)sl * brow + o
                                                                        : nullptr);
    } else {
        r3d_i4r::store_head<HD, BITS>(x, lane, half, nrm, rot_h,
                                      kv + (((size_t)blk * kv_heads + h) * block_size + off) * row,
                                      nullptr);
    }
}

#define R3D_KVR_PARAMS                                                                           \
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,                              \
    const int32_t* __restrict__ slot, uint8_t* __restrict__ kv,                                  \
    int32_t* __restrict__ res, uint8_t* __restrict__ host, int32_t* __restrict__ slot_block,     \
    uint32_t kv_heads, uint32_t block_size, uint32_t blocks, uint32_t slots,                     \
    uint32_t k_ld, uint32_t v_ld, float nrm, int rot
#define R3D_KVR_ARGS k, v, slot, kv, res, host, slot_block, kv_heads, block_size, blocks, slots, \
                     k_ld, v_ld, nrm, rot
// CH `r4dchain` is the chained form (r3dh_chain.h): the body is a __device__ function, so every
// block reaches r3dh_chain_done once whatever it stores.
template <int HD, int BITS, int STREAMED, class CH>
__global__ __launch_bounds__(64) void r3d_kv_store_i4r_kernel(R3D_KVR_PARAMS) {
    if (CH::on) r3dh_chain_wait();
    kv_store_i4r_body<HD, BITS, STREAMED>(R3D_KVR_ARGS);
    if (CH::on) r3dh_chain_done();
}
#undef R3D_KVR_ARGS
#undef R3D_KVR_PARAMS

enum { KS_K = 0, KS_V, KS_SLOT, KS_CACHE, KS_RES, KS_HOST, KS_SBLK };

}  // namespace

/* kv_store over an i4r / i6r cache: k, v (bf16, [T, kv_heads * head_dim] or pitched), slot mapping
 * (i32, one a token, negative = skip), the cache [n_blocks, kv_heads, block_size, row bytes]. */
static int kv_store_i4r_launch(const RadArgs* a, RadStream stream, bool streamed) {
    const RadTensor* k  = r3dh_opt(a, KS_K);
    const RadTensor* v  = r3dh_opt(a, KS_V);
    const RadTensor* sm = r3dh_opt(a, KS_SLOT);
    const RadTensor* kv = r3dh_opt(a, KS_CACHE);
    if (!k || !v || !sm || !kv) return R3DH_NO(RAD_E_INVAL);
    const int bits = rad_kvr_bits(kv->dtype);
    if (!bits) return R3DH_NO(RAD_E_DTYPE);
    if (k->dtype != RAD_BF16 || v->dtype != RAD_BF16) return R3DH_NO(RAD_E_DTYPE);
    if (sm->dtype != RAD_I32) return R3DH_NO(RAD_E_DTYPE);
    if (!r3dh_contig(sm) || !r3dh_contig(kv)) return R3DH_NO(RAD_E_STRIDE);
    const long long head_dim   = r3dh_geti_or(a, "head_dim", r3dh_dim(k, (int)k->rank - 1));
    const long long block_size = r3dh_geti_or(a, "block_size", 0);
    const long long kv_heads   = r3dh_geti_or(a, "n_head_kv", kv->rank == 4 ? kv->shape[1] : 0);
    if (head_dim <= 0 || block_size <= 0 || kv_heads <= 0) return R3DH_NO(RAD_E_SHAPE);
    if (head_dim != 64 && head_dim != 128 && head_dim != 256) return R3DH_NO(RAD_E_SHAPE);
    if (kv->rank != 4 || kv->shape[1] != kv_heads || kv->shape[2] != block_size ||
        kv->shape[3] != rad_kvr_row_bytes(head_dim, bits)) return R3DH_NO(RAD_E_SHAPE);
    const long long n_blocks = kv->shape[0];
    const long long lane = kv_heads * head_dim;
    long long M = 0, Mv = 0;
    long long k_ld = r3dh_rows_pitch(k, lane, &M);
    long long v_ld = r3dh_rows_pitch(v, lane, &Mv);
    if (k_ld < 0 || v_ld < 0) return R3DH_NO(RAD_E_STRIDE);
    const long long T = r3dh_numel(sm);
    if (T <= 0 || M < T || Mv < T) return R3DH_NO(RAD_E_SHAPE);
    if (!k_ld) k_ld = lane;
    if (!v_ld) v_ld = lane;
    /* The host's 1 / sqrtf(head_dim), so the device multiplies by the same f32 (rad_kv_i4r_norm). */
    const float nrm = 1.0f / sqrtf((float)head_dim);
    const int rot = rad_kv_i4r_rot_mask();
    /* streamed: the residency map and the host mirror [blocks, kv_heads * block_size * row], the
     * ring (`kv`) [slots, ...] as kv_store_streamed_i8 takes them */
    const RadTensor* res  = streamed ? r3dh_opt(a, KS_RES) : nullptr;
    const RadTensor* host = streamed ? r3dh_opt(a, KS_HOST) : nullptr;
    const RadTensor* sb   = streamed ? r3dh_opt(a, KS_SBLK) : nullptr;
    long long blocks = n_blocks;
    if (streamed) {
        if (!res || !host) return R3DH_NO(RAD_E_INVAL);
        if (res->dtype != RAD_I32 || !r3dh_contig(res)) return R3DH_NO(RAD_E_STRIDE);
        if (host->dtype != RAD_U8 || !r3dh_contig(host) || host->rank != 2) return R3DH_NO(RAD_E_STRIDE);
        if (sb && (sb->dtype != RAD_I32 || !r3dh_contig(sb))) return R3DH_NO(RAD_E_STRIDE);
        const long long brow = kv_heads * block_size * rad_kvr_row_bytes(head_dim, bits);
        blocks = host->shape[0];
        if (blocks <= 0 || n_blocks <= 0) return R3DH_NO(RAD_E_SHAPE);
        if (host->shape[1] != brow || host->stride[0] != brow) return R3DH_NO(RAD_E_STRIDE);
        if (r3dh_numel(res) < blocks) return R3DH_NO(RAD_E_SHAPE);
        if (sb && r3dh_numel(sb) < n_blocks) return R3DH_NO(RAD_E_SHAPE);
    }
    hipStream_t st = (hipStream_t)stream;
    /* the chained form at decode heights only (r3dh_chain_small's rule); the streamed form has none */
    const bool chain = !streamed && r3dh_geti_or(a, "chain", 0) != 0 && T <= 64;
#define R3D_KVR_L(KER, HD, B)                                                                    \
    if (streamed) R3D_KVR_E(KER, HD, B, 1, HaloUnchained);                                       \
    else if (chain) R3D_KVR_E(KER, HD, B, 0, r4dchain); else R3D_KVR_E(KER, HD, B, 0, HaloUnchained)
#define R3D_KVR_E(KER, HD, B, ST, CH)                                                            \
    hipLaunchKernelGGL((KER<HD, B, ST, CH>), dim3((uint32_t)T, (uint32_t)kv_heads), dim3(64), 0, st, \
                       (const uint16_t*)r3dh_p(k), (const uint16_t*)r3dh_p(v),                   \
                       (const int32_t*)r3dh_p(sm), (uint8_t*)r3dh_wp(kv),                        \
                       (int32_t*)(res ? r3dh_wp(res) : nullptr),                                 \
                       (uint8_t*)(host ? r3dh_wp(host) : nullptr),                               \
                       (int32_t*)(sb ? r3dh_wp(sb) : nullptr),                                   \
                       (uint32_t)kv_heads, (uint32_t)block_size, (uint32_t)blocks,               \
                       (uint32_t)n_blocks, (uint32_t)k_ld, (uint32_t)v_ld, nrm, rot)
#define R3D_KVR_HD(HD)                                                                           \
    do { if (bits == 6) R3D_KVR_L(r3d_kv_store_i4r_kernel, HD, 6);                                \
         else           R3D_KVR_L(r3d_kv_store_i4r_kernel, HD, 4); } while (0)
    if (head_dim == 64) R3D_KVR_HD(64);
    else if (head_dim == 128) R3D_KVR_HD(128);
    else R3D_KVR_HD(256);
#undef R3D_KVR_HD
#undef R3D_KVR_E
#undef R3D_KVR_L
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}
extern "C" int r3d_rad_kv_store_i4r(const RadArgs* a, RadStream stream) {
    return kv_store_i4r_launch(a, stream, false);
}
/* kv_store_streamed over an i4r / i6r ring: the operands above, then the residency map (i32, one
 * a block id) and the host mirror (u8 [blocks, kv_heads * block_size * row bytes]). */
extern "C" int r3d_rad_kv_store_streamed_i4r(const RadArgs* a, RadStream stream) {
    return kv_store_i4r_launch(a, stream, true);
}

/* ---- qk_norm_rope_gate_kv_store over the rotated caches -------------------------------------
 *
 * The gated-attention prologue (split [q|gate], QK RMS norm, partial NeoX RoPE, gate copy) and the
 * rotated store in one launch, as libr4d/r4d_qk_norm_rope_gate.hip's I4R / I6R forms do (with
 * the chained and streamed forms). The prologue is libgeneric's
 * gen_qk_norm_rope_gate_body, the one gfx11 runs for the other caches, transcribed: one block a
 * (token, head), 256 threads, one element a lane, the sum of squares a wave32 xor butterfly then the
 * eight wave partials in ascending order, the norm rounded to bf16 before the rotation. So q, k and
 * the gate are its bytes exactly; r3d_selftest holds them to that, and the cache to kv_store_i4r's.
 * The tail: a k head's block stages its rotated k (as stored) and its v row in LDS, then wave 0
 * rotates and quantises K and wave 1 V (r3d_i4r::store_head). */
namespace {
struct QkKvrStore {
    const uint16_t* v;
    const int32_t*  slot;
    uint8_t*        cache;
    int   v_pitch, block_size, n_blocks;
    float nrm;
    int   rot;
    /* The streamed form only: the residency map, slot_block, and the host mirror; `blocks` is the
     * mirror's block count (the id space) while `n_blocks` stays the ring depth. */
    int32_t*        res;
    int32_t*        slot_block;
    uint8_t*        host;
    int             blocks;
};
#define R3D_QKR_PARAMS                                                                            \
    const uint16_t* __restrict__ QG, const uint16_t* __restrict__ K, uint16_t* __restrict__ QO,   \
    uint16_t* __restrict__ KO, uint16_t* __restrict__ GO, const void* __restrict__ WQ,            \
    const void* __restrict__ WK, const void* __restrict__ CS, const void* __restrict__ POS,       \
    long cs_rows, int nq, int nkv, int rot, float eps, float wadd, int qg_pitch, int k_pitch,     \
    int cs_f32, int pos_i64, int w_f32, QkKvrStore kvs
template <int HD, int BITS, int STREAMED>
__device__ __forceinline__ void r3d_qk_norm_rope_gate_kv_i4r_body(R3D_QKR_PARAMS) {
    constexpr int THR = 256;
    __shared__ float lds[THR / 32];
    const int tok = blockIdx.x, h = blockIdx.y;
    const int t = threadIdx.x;
    const long p = pos_i64 ? ((const long*)POS)[tok] : (long)((const int*)POS)[tok];
    const int half = rot >> 1;
    const bool isk = h >= nq;
    const int lh = isk ? h - nq : h;
    const uint16_t* in = isk ? (K + (size_t)tok * k_pitch + (size_t)lh * HD)
                             : (QG + (size_t)tok * qg_pitch + (size_t)lh * 2 * HD);
    const void* w = isk ? WK : WQ;
    uint16_t* out = isk ? (KO + ((size_t)tok * nkv + lh) * HD) : (QO + ((size_t)tok * nq + lh) * HD);
    const float* csf = (const float*)CS;
    const uint16_t* csb = (const uint16_t*)CS;
    auto gain = [&](int i) -> float {
        return w_f32 ? ((const float*)w)[i] : bf16_to_f32(((const uint16_t*)w)[i]);
    };
    auto normed = [&](float v, float g, float inv) -> float {
        return bf16_to_f32(f32_to_bf16(v * inv * (g + wadd)));
    };
    const int tc = t < HD ? t : HD - 1;
    const bool rl = t < rot, first = t < half;
    const int pt = rl ? (first ? t + half : t - half) : tc;
    const int ci = rl ? (first ? t : t - half) : 0;
    const size_t co = (size_t)(p < 0 ? 0 : (p < cs_rows ? p : cs_rows - 1)) * rot;
    const float vt = bf16_to_f32(in[tc]), gt = gain(tc);
    const float vp = bf16_to_f32(in[pt]), gp = gain(pt);
    const float c = cs_f32 ? csf[co + ci] : bf16_to_f32(csb[co + ci]);
    const float s = cs_f32 ? csf[co + half + ci] : bf16_to_f32(csb[co + half + ci]);
    float ss = 0.0f;
    if (t < HD) ss = vt * vt;
    ss += __shfl_xor(ss, 16, 32);
    ss += __shfl_xor(ss, 8, 32);
    ss += __shfl_xor(ss, 4, 32);
    ss += __shfl_xor(ss, 2, 32);
    ss += __shfl_xor(ss, 1, 32);
    if ((t & 31) == 0) lds[t >> 5] = ss;
    __syncthreads();
    float sum = 0.0f;
#pragma unroll
    for (int wv = 0; wv < THR / 32; ++wv) sum += lds[wv];
    const float inv = rsqrtf(sum / (float)HD + eps);
    float res = 0.0f;
    if (t < HD) {
        res = normed(vt, gt, inv);
        if (rl) {
            const float xp = normed(vp, gp, inv);
            res = first ? (res * c - xp * s) : (xp * s + res * c);
        }
    }
    // Every lane reads its input before any lane writes: the engine rotates `k` in place.
    __syncthreads();
    const uint16_t rb = f32_to_bf16(res);
    if (t < HD) {
        out[t] = rb;
        if (!isk && GO) GO[((size_t)tok * nq + lh) * HD + t] = in[HD + t];
    }
    if (isk) {   // uniform over the block, so every thread meets the barrier
        __shared__ float s_y[2][HD];
        __shared__ int32_t s_rs;
        const int32_t sl = kvs.slot[tok];
        const uint32_t id_space = (uint32_t)(STREAMED ? kvs.blocks : kvs.n_blocks);
        if (t < HD) {
            s_y[0][t] = bf16_to_f32(rb);
            s_y[1][t] = bf16_to_f32(kvs.v[(size_t)tok * kvs.v_pitch + (size_t)lh * HD + t]);
        }
        if constexpr (STREAMED) {
            if (t == 0) {
                if (sl >= 0 && (uint32_t)sl / (uint32_t)kvs.block_size < id_space) {
                    const uint32_t blk = (uint32_t)sl / (uint32_t)kvs.block_size;
                    const uint32_t off = (uint32_t)sl % (uint32_t)kvs.block_size;
                    s_rs = r3d_kv_stream_claim(kvs.res, kvs.slot_block, blk,
                                               (uint32_t)kvs.n_blocks, kvs.res[blk],
                                               r3d_kv_stream_first(kvs.slot, tok, sl, off));
                } else {
                    s_rs = -1;
                }
            }
        }
        __syncthreads();
        const int wv = t >> 5, lane = t & 31;
        if (wv < 2 && sl >= 0 && (uint32_t)sl / (uint32_t)kvs.block_size < id_space) {
            constexpr int VPL = HD / 32;
            float x[VPL];
#pragma unroll
            for (int j = 0; j < VPL; ++j) x[j] = s_y[wv][lane * VPL + j];
            const uint32_t blk = (uint32_t)sl / (uint32_t)kvs.block_size;
            const uint32_t off = (uint32_t)sl % (uint32_t)kvs.block_size;
            constexpr size_t rowb = (size_t)HD * BITS / 4 + 4;
            const int rh = (kvs.rot >> wv) & 1;
            if constexpr (STREAMED) {
                const size_t o = ((size_t)lh * kvs.block_size + off) * rowb;
                const size_t brow = (size_t)nkv * kvs.block_size * rowb;
                const int32_t rs = s_rs;
                r3d_i4r::store_head<HD, BITS>(x, lane, wv, kvs.nrm, rh, kvs.host + (size_t)blk * brow + o,
                                              (rs >= 0 && (uint32_t)rs < (uint32_t)kvs.n_blocks)
                                                  ? kvs.cache + (size_t)rs * brow + o : nullptr);
            } else {
                r3d_i4r::store_head<HD, BITS>(x, lane, wv, kvs.nrm, rh,
                                              kvs.cache + (((size_t)blk * nkv + lh) * kvs.block_size + off) * rowb,
                                              nullptr);
            }
        }
    }
}
template <int HD, int BITS, int STREAMED, class CH>
__global__ __launch_bounds__(256) void r3d_qk_norm_rope_gate_kv_i4r_kernel(R3D_QKR_PARAMS) {
    if (CH::on) r3dh_chain_wait();
    r3d_qk_norm_rope_gate_kv_i4r_body<HD, BITS, STREAMED>(QG, K, QO, KO, GO, WQ, WK, CS, POS, cs_rows, nq, nkv,
                                                rot, eps, wadd, qg_pitch, k_pitch, cs_f32, pos_i64,
                                                w_f32, kvs);
    if (CH::on) r3dh_chain_done();
}
#undef R3D_QKR_PARAMS
enum { QK_QGATE = 0, QK_K, QK_COSSIN, QK_POS, QK_WQ, QK_WK, QK_QOUT, QK_KOUT, QK_GOUT,
       QK_V, QK_SLOT, QK_CACHE, QK_RES, QK_HOST, QK_SBLK };
}  // namespace

static int qk_kv_i4r_launch(const RadArgs* args, RadStream stream, bool streamed) {
    const RadTensor* qg = r3dh_opt(args, QK_QGATE);
    const RadTensor* k  = r3dh_opt(args, QK_K);
    const RadTensor* cs = r3dh_opt(args, QK_COSSIN);
    const RadTensor* po = r3dh_opt(args, QK_POS);
    const RadTensor* wq = r3dh_opt(args, QK_WQ);
    const RadTensor* wk = r3dh_opt(args, QK_WK);
    const RadTensor* qo = r3dh_opt(args, QK_QOUT);
    const RadTensor* ko = r3dh_opt(args, QK_KOUT);
    const RadTensor* go = r3dh_opt(args, QK_GOUT);
    const RadTensor* v  = r3dh_opt(args, QK_V);
    const RadTensor* sm = r3dh_opt(args, QK_SLOT);
    const RadTensor* kv = r3dh_opt(args, QK_CACHE);
    if (!k || !cs || !po || !wk || !ko || !v || !sm || !kv) return R3DH_NO(RAD_E_INVAL);
    if (!r3dh_contig(cs) || !r3dh_contig(po) || !r3dh_contig(wk) || !r3dh_contig(ko))
        return R3DH_NO(RAD_E_STRIDE);
    if (go && !r3dh_contig(go)) return R3DH_NO(RAD_E_STRIDE);
    const char* kvd = r3dh_gets(args, "kv_dtype");
    const uint32_t want = kvd ? rad_dtype_parse(kvd) : (uint32_t)RAD_DT_INVALID;
    const int bits = rad_kvr_bits(kv->dtype);
    if (!bits || kv->dtype != want || v->dtype != RAD_BF16 || sm->dtype != RAD_I32)
        return R3DH_NO(RAD_E_DTYPE);
    if (!r3dh_contig(sm) || !r3dh_contig(kv)) return R3DH_NO(RAD_E_STRIDE);

    const long long hd  = r3dh_geti_or(args, "head_dim", 0);
    const long long nq  = r3dh_geti_or(args, "n_head", 0);
    const long long nkv = r3dh_geti_or(args, "n_head_kv", 0);
    const long long rot = r3dh_geti_or(args, "rot", 0);
    const long long bs  = r3dh_geti_or(args, "block_size", 0);
    if (nq < 0 || nkv < 1 || bs < 1) return R3DH_NO(RAD_E_SHAPE);
    if (nq >= 1 && (!qg || !wq || !qo)) return R3DH_NO(RAD_E_INVAL);
    if (qg && (!r3dh_contig(wq) || !r3dh_contig(qo))) return R3DH_NO(RAD_E_STRIDE);
    if (hd != 64 && hd != 128 && hd != 256) return R3DH_NO(RAD_E_SHAPE);
    if (rot < 2 || (rot & 1) || rot > hd) return R3DH_NO(RAD_E_SHAPE);
    if (kv->rank != 4 || kv->shape[1] != nkv || kv->shape[2] != bs ||
        kv->shape[3] != rad_kvr_row_bytes(hd, bits)) return R3DH_NO(RAD_E_SHAPE);
    const long long qg_pitch = qg ? r3dh_row_pitch(qg) : 0;
    const long long k_pitch  = r3dh_row_pitch(k);
    if (qg_pitch < 0 || k_pitch < 0) return R3DH_NO(RAD_E_STRIDE);
    const long long M = qg ? qg->shape[0] : k->shape[0];
    if (M < 1) return R3DH_NO(RAD_E_SHAPE);
    long long Mv = 0;
    const long long v_ld = r3dh_rows_pitch(v, nkv * hd, &Mv);
    if (v_ld < 0) return R3DH_NO(RAD_E_STRIDE);
    if (Mv < M || r3dh_numel(sm) != M) return R3DH_NO(RAD_E_SHAPE);
    const long long cs_rows = r3dh_numel(cs) / rot;
    if (cs_rows < 1 || r3dh_numel(cs) % rot) return R3DH_NO(RAD_E_SHAPE);
    if (wq && wq->dtype != wk->dtype) return R3DH_NO(RAD_E_DTYPE);
    if (wk->dtype != RAD_F32 && wk->dtype != RAD_BF16) return R3DH_NO(RAD_E_DTYPE);

    QkKvrStore kvs{};
    kvs.v          = (const uint16_t*)r3dh_p(v);
    kvs.slot       = (const int32_t*)r3dh_p(sm);
    kvs.cache      = (uint8_t*)r3dh_wp(kv);
    kvs.v_pitch    = (int)(v_ld ? v_ld : nkv * hd);
    kvs.block_size = (int)bs;
    kvs.n_blocks   = (int)kv->shape[0];
    kvs.nrm        = 1.0f / sqrtf((float)hd);
    kvs.rot        = rad_kv_i4r_rot_mask();
    const float eps  = (float)r3dh_getf(args, "eps", 1e-6);
    const float wadd = (float)r3dh_getf(args, "wadd", 0.0);
    const int cs_f32 = cs->dtype == RAD_F32, pos_i64 = po->dtype == RAD_I64, w_f32 = wk->dtype == RAD_F32;
    if (streamed) {
        const RadTensor* res = r3dh_opt(args, QK_RES);
        const RadTensor* ho  = r3dh_opt(args, QK_HOST);
        const RadTensor* sb  = r3dh_opt(args, QK_SBLK);
        if (!res || !ho) return R3DH_NO(RAD_E_INVAL);
        if (res->dtype != RAD_I32 || ho->dtype != RAD_U8 || (sb && sb->dtype != RAD_I32))
            return R3DH_NO(RAD_E_DTYPE);
        if (!r3dh_contig(res) || !r3dh_contig(ho) || ho->rank != 2 || (sb && !r3dh_contig(sb)))
            return R3DH_NO(RAD_E_STRIDE);
        const long long brow = nkv * bs * rad_kvr_row_bytes(hd, bits);
        const long long blocks = ho->shape[0];
        if (blocks <= 0 || kvs.n_blocks <= 0) return R3DH_NO(RAD_E_SHAPE);
        if (ho->shape[1] != brow || ho->stride[0] != brow) return R3DH_NO(RAD_E_STRIDE);
        if (r3dh_numel(res) < blocks) return R3DH_NO(RAD_E_SHAPE);
        if (sb && r3dh_numel(sb) < kvs.n_blocks) return R3DH_NO(RAD_E_SHAPE);
        kvs.res        = (int32_t*)r3dh_wp(res);
        kvs.slot_block = sb ? (int32_t*)r3dh_wp(sb) : nullptr;
        kvs.host       = (uint8_t*)r3dh_wp(ho);
        kvs.blocks     = (int)blocks;
    }
    hipStream_t st = (hipStream_t)stream;
    /* the chained form at decode heights only (r3dh_chain_small's rule); the streamed form has none */
    const bool chain = !streamed && r3dh_geti_or(args, "chain", 0) != 0 && M <= 64;
#define R3D_QKR_L(HD, B)                                                                          \
    if (streamed) R3D_QKR_E(HD, B, 1, HaloUnchained);                                             \
    else if (chain) R3D_QKR_E(HD, B, 0, r4dchain); else R3D_QKR_E(HD, B, 0, HaloUnchained)
#define R3D_QKR_E(HD, B, ST, CH)                                                                  \
    hipLaunchKernelGGL((r3d_qk_norm_rope_gate_kv_i4r_kernel<HD, B, ST, CH>), dim3((uint32_t)M, (uint32_t)(nq + nkv)), \
                       dim3(256), 0, st, (const uint16_t*)r3dh_p(qg), (const uint16_t*)r3dh_p(k),   \
                       (uint16_t*)r3dh_wp(qo), (uint16_t*)r3dh_wp(ko), (uint16_t*)r3dh_wp(go),     \
                       r3dh_p(wq), r3dh_p(wk), r3dh_p(cs), r3dh_p(po), (long)cs_rows, (int)nq,     \
                       (int)nkv, (int)rot, eps, wadd, (int)qg_pitch, (int)k_pitch, cs_f32, pos_i64, \
                       w_f32, kvs)
#define R3D_QKR_HD(HD) do { if (bits == 6) R3D_QKR_L(HD, 6); else R3D_QKR_L(HD, 4); } while (0)
    if (hd == 64) R3D_QKR_HD(64);
    else if (hd == 128) R3D_QKR_HD(128);
    else R3D_QKR_HD(256);
#undef R3D_QKR_HD
#undef R3D_QKR_E
#undef R3D_QKR_L
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}
extern "C" int r3d_rad_qk_norm_rope_gate_kv_store_i4r(const RadArgs* args, RadStream stream) {
    return qk_kv_i4r_launch(args, stream, false);
}
/* The streamed form: the operands above, then the residency map and the host mirror. */
extern "C" int r3d_rad_qk_norm_rope_gate_kv_store_streamed_i4r(const RadArgs* args, RadStream stream) {
    return qk_kv_i4r_launch(args, stream, true);
}
