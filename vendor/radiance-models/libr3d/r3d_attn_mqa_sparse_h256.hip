/* r3d_attn_mqa_sparse_h256.hip -- mqa_attn_sparse at head_dim 256: NemoChonk's sparse MQA core
 * (libref/ref_sdsa.cpp, nemochonk-ref/spec/attention.md §3, §5.1, §7), the gfx11 port of
 * libr4d/r4d_attn_mqa_sparse_h256.hip.
 *
 * gfx11 port. The algorithm, tiles, split and numerics are libr4d's; what changes is the wave32
 * WMMA fragment layout (kernelcommon/rad_gpu_wmma_gfx11.h): an A/B lane holds its row's whole
 * 16-wide k run (the halves replicate) where gfx12 splits it 8 + 8, and result element e of lane L
 * is row 2 e + (L >> 4) where gfx12 has 8 (L >> 4) + e. The column -- the head -- is still L % 16,
 * so the softmax stays lane-private. Concretely: the Q, K and V^T gathers read 16 contiguous
 * values; a lane's scores are keys 2 e + hh (not 8 hh + e) and its output dims 2 e + hh of each
 * 16-dim chunk; and P^T, a B operand that must hold all 16 keys in every lane, is assembled from
 * the lane's own 8 rounded probabilities and its partner's (lane ^ 16). E4M3 codes are decoded in
 * software (gfx11 has no FP8 convert instruction).
 *
 * Every query row r attends, in each of its heads, to the slots slots[r, 0 .. length[r]) of a
 * cache with one K/V head: bf16 [K 256 | V 256] (kv_store at n_head_kv 1) or the 528-byte FP8 row
 * of kv_store_fp8ds (`kv_dtype` fp8_ds). No positions; a negative or out-of-range slot is skipped
 * and a row with no live slot is zero.
 *
 * Layout. One workgroup (4 waves) takes a row, a group of 16 heads and a chunk of its slot list.
 * Each 16-key tile is gathered once into LDS -- K as key rows, V transposed -- and shared by all 16
 * heads: S^T = K Q^T and O^T = V^T P^T as wave32 v_wmma_f32_16x16x16_bf16, the layout of
 * r4d_latent_mqa_wmma.h (lane L: head L % 16; here keys or dims 2 e + L / 16). Wave w owns dims
 * 64 w .. + 63 of D for both products; the four partial scores meet in LDS and every wave sums them
 * in wave order, so all four see the same scores and the same probabilities. The FP8 row's codes
 * are staged as bf16 (exact) and its four power-of-two scales applied where the reference FP8
 * kernel applies them: a wave's 64 dims lie in one 128-wide group, so its partial score is scaled
 * by that key's K group scale, and its probabilities by the V group scale before the bf16 rounding
 * ((p * sV).to(bf16) @ v_codes, sparse_mqa_triton.py; the same product as rd(p) * V-hat since sV is
 * a power of two).
 *
 * Numerics, as libref and the reference Triton kernels: f32 logits q.K * scale (Q and K bf16, the
 * products exact in the f32 WMMA sum), a base-2 online softmax, P rounded to bf16 (q's dtype) before
 * the PV product while the denominator sums the unrounded f32 P. libref rounds P against the row's
 * global maximum; here, as in the Triton kernel, against the running maximum of the tiles seen so
 * far, then the accumulator is rescaled in f32. The two differ by that rounding only.
 *
 * Split. A launch of at most kSplitRows rows (decode, a short verify) cuts each slot list into
 * chunks of `chunk` slots, one workgroup a chunk, and merges the chunks' (m, l, O) partials in a
 * second kernel in chunk order; `chunk` depends on the slot list's width alone, so a row's bits do
 * not depend on M within that band. Up to kSplitRowsWide rows (a decode batch) the chunks are
 * kWideFactor times longer, the same partial count; past that (prefill), one workgroup a row and no
 * scratch. A row's bits depend on which of the three bands its launch is in. The scratch hook sizes the partials; a launch handed too little runs
 * unsplit.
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

extern "C" int r3d_rad_had_quant_act_i8g(const RadArgs* a, RadStream s);   /* r3d_had_quant.hip */

namespace {

constexpr int kD         = 256;             /* head_dim: K and V */
constexpr int kWaves     = 4;
constexpr int kThreads   = kWaves * 32;
constexpr int kDW        = kD / kWaves;     /* dims a wave: 64 */
constexpr int kKS        = kD * 2 + 16;     /* bytes a key row of the K tile (pad: bank spread) */
constexpr int kVS        = 48;              /* bytes a dim row of the V^T tile: 16 keys + pad */
constexpr int kItems     = 8 * (2 * kD / 8);   /* load items a tile: (key pair, 8-dim chunk) */
constexpr int kIPT       = kItems / kThreads;  /* 4 */
constexpr int kSplitRows = 16;              /* rows a launch may have and split finely */
constexpr int kSplitRowsWide = 64;          /* ... and split at all */
constexpr int kWideFactor = 4;              /* chunk length past kSplitRows, in fine chunks */
constexpr int kMaxSplits = 32;
constexpr int kMinChunk  = 64;
constexpr int kPart      = kD + 4;          /* floats a partial: O[256], m, l, pad */

static_assert(kItems % kThreads == 0, "whole load items a thread");

typedef short  v16s_t __attribute__((ext_vector_type(16)));
#if defined(RAD_HIP_STRICT_BUILTINS)
typedef short  v16bf_t __attribute__((ext_vector_type(16)));
#else
typedef __bf16 v16bf_t __attribute__((ext_vector_type(16)));
#endif
typedef float  v8f_t  __attribute__((ext_vector_type(8)));

struct Meta {
    const uint16_t* q;
    const uint8_t*  kv;
    const int32_t*  slots;
    const int32_t*  len;
    uint16_t*       out;
    float*          part;
    long q_r, q_h, o_r, o_h, kv_p, kv_t, sl_r, sl_c, ln_s;
    int  rows, heads, bs, max_sel, max_slots, splits, chunk;
    float sscale;                            /* scale * log2(e) */
};

/* gfx11: A lane = row L % 16, all 16 k; B lane = column L % 16, all 16 k; D[2 e + L / 16][L % 16]. */
__device__ __forceinline__ v8f_t wmma_bf16(v16s_t a, v16s_t b, v8f_t c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(__builtin_bit_cast(v16bf_t, a),
                                                        __builtin_bit_cast(v16bf_t, b), c);
}
/* 16 bf16 from 32 bytes at a 16-byte-aligned address. */
__device__ __forceinline__ v16s_t ld16(const unsigned char* p) {
    union { r3dh_u32x4 v[2]; v16s_t f; } u;
    u.v[0] = *(const r3dh_u32x4*)p;
    u.v[1] = *(const r3dh_u32x4*)(p + 16);
    return u.f;
}
__device__ __forceinline__ float xor16(float v) {
    const int l = (int)(threadIdx.x & 31u);
    return __int_as_float(__builtin_amdgcn_ds_bpermute((l ^ 16) << 2, __float_as_int(v)));
}

/* Eight E4M3 codes (a little-endian dword pair) as eight bf16 in four dwords. An E4M3 value has
 * at most four significant bits and is a normal f32, so the high half of its f32 bits is exactly
 * its bf16. */
__device__ __forceinline__ r3dh_u32x4 fp8x8_bf16(uint2 w) {
    auto dec = [](uint32_t b) -> float { return r3dh_fp8::e4m3(b & 0xffu); };
    auto pk = [&](uint32_t x) -> unsigned {   /* codes x[0], x[1] -> one bf16 pair */
        return (__float_as_uint(dec(x)) >> 16) | (__float_as_uint(dec(x >> 8)) & 0xffff0000u);
    };
    return (r3dh_u32x4){ pk(w.x), pk(w.x >> 16), pk(w.y), pk(w.y >> 16) };
}

/* The key row of slot-list entry k of row r, or null when the entry is past the row's live length
 * or its slot is negative or out of range. */
__device__ __forceinline__ const uint8_t* key_row(const Meta& M, int r, int k, int end) {
    if (k >= end) return nullptr;
    const int sl = M.slots[(long)r * M.sl_r + (long)k * M.sl_c];
    if (sl < 0 || sl >= M.max_slots) return nullptr;
    return M.kv + (long)(sl / M.bs) * M.kv_p + (long)(sl % M.bs) * M.kv_t;
}

template <bool FP8>
__global__ __launch_bounds__(kThreads) void mqa_sparse_h256_kernel(Meta M) {
    __shared__ __align__(16) unsigned char s_k[16 * kKS];
    __shared__ __align__(16) unsigned char s_vt[kD * kVS];
    __shared__ float4 s_x[kWaves * 2 * 32];
    __shared__ int    s_ok[16];
    __shared__ float  s_sc[FP8 ? 16 * 4 : 1];   /* a key's sK0 sK1 sV0 sV1 */

    const int tid = (int)threadIdx.x, lane = tid & 31, sl = tid >> 5;
    const int r = (int)blockIdx.x, sp = (int)blockIdx.y, hg = (int)blockIdx.z;
    const int n = lane & 15, hh = lane >> 4;
    const int head = hg * 16 + n;
    const bool hv = head < M.heads;

    const int live = min(max(M.len[(long)r * M.ln_s], 0), M.max_sel);
    const int k0 = sp * M.chunk;
    const int k1 = min(live, k0 + M.chunk);
    const int total = max(0, k1 - k0);
    const int nkt = (total + 15) / 16;

    /* Q^T fragment (B): head n, dims 64 sl + 16 c .. + 15, the whole run in every lane */
    v16s_t qf[kDW / 16];
    {
        const uint16_t* qp = M.q + (long)r * M.q_r + (long)head * M.q_h + sl * kDW;
#pragma unroll
        for (int c = 0; c < kDW / 16; ++c)
#pragma unroll
            for (int e = 0; e < 16; ++e) qf[c][e] = hv ? (short)qp[c * 16 + e] : (short)0;
    }
    v8f_t o[kDW / 16];
#pragma unroll
    for (int c = 0; c < kDW / 16; ++c)
#pragma unroll
        for (int e = 0; e < 8; ++e) o[c][e] = 0.0f;
    float m = -__builtin_inff(), l = 0.0f;

    /* A thread's load items all touch the same key pair (kp = tid % 8): one slot lookup each a
     * tile. Chunk ch of a key row is dims 8 ch .. + 7 of [K | V]. */
    const int kp = tid & 7;
    r3dh_u32x4 pa[kIPT], pb[kIPT];
    bool oka = false, okb = false;
    float sca[4] = { 0.0f, 0.0f, 0.0f, 0.0f }, scb[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    auto fetch = [&](int kt) __attribute__((always_inline)) {
        const int k = k0 + kt * 16 + 2 * kp;
        const uint8_t* ra = key_row(M, r, k, k1);
        const uint8_t* rb = key_row(M, r, k + 1, k1);
        oka = ra != nullptr;
        okb = rb != nullptr;
        if constexpr (FP8) {
            if (tid < 8) {
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    sca[g] = ra ? *(const float*)(ra + 2 * kD + 4 * g) : 0.0f;
                    scb[g] = rb ? *(const float*)(rb + 2 * kD + 4 * g) : 0.0f;
                }
            }
        }
#pragma unroll
        for (int j = 0; j < kIPT; ++j) {
            const int ch = (tid >> 3) + j * (kThreads / 8);
            pa[j] = pb[j] = (r3dh_u32x4){ 0u, 0u, 0u, 0u };
            if constexpr (FP8) {
                if (ra) pa[j] = fp8x8_bf16(*(const uint2*)(ra + ch * 8));
                if (rb) pb[j] = fp8x8_bf16(*(const uint2*)(rb + ch * 8));
            } else {
                if (ra) pa[j] = *(const r3dh_u32x4*)(ra + ch * 16);
                if (rb) pb[j] = *(const r3dh_u32x4*)(rb + ch * 16);
            }
        }
    };

    if (nkt > 0) fetch(0);
    for (int kt = 0; kt < nkt; ++kt) {
        __syncthreads();                         /* the previous tile is consumed */
        if (tid < 8) {
            s_ok[2 * kp] = oka;
            s_ok[2 * kp + 1] = okb;
            if constexpr (FP8) {
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    s_sc[(2 * kp) * 4 + g] = sca[g];
                    s_sc[(2 * kp + 1) * 4 + g] = scb[g];
                }
            }
        }
#pragma unroll
        for (int j = 0; j < kIPT; ++j) {
            const int ch = (tid >> 3) + j * (kThreads / 8);
            if (ch < kD / 8) {
                *(r3dh_u32x4*)(s_k + (2 * kp) * kKS + ch * 16)     = pa[j];
                *(r3dh_u32x4*)(s_k + (2 * kp + 1) * kKS + ch * 16) = pb[j];
            } else {
                /* V^T: dim row d holds the tile's 16 keys, two a dword (key 2 kp low) */
                const int d0 = (ch - kD / 8) * 8;
                unsigned* col = (unsigned*)(s_vt + d0 * kVS) + kp;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    col[(2 * q) * (kVS / 4)]     = (pa[j][q] & 0xffffu) | (pb[j][q] << 16);
                    col[(2 * q + 1) * (kVS / 4)] = (pa[j][q] >> 16) | (pb[j][q] & 0xffff0000u);
                }
            }
        }
        __syncthreads();
        if (kt + 1 < nkt) fetch(kt + 1);

        /* ---- S^T over this wave's 64 dims: A = K tile (key n), B = Q^T (head n) */
        v8f_t sacc;
#pragma unroll
        for (int e = 0; e < 8; ++e) sacc[e] = 0.0f;
        const unsigned char* ka = s_k + n * kKS + (sl * kDW) * 2;
#pragma unroll
        for (int c = 0; c < kDW / 16; ++c) sacc = wmma_bf16(ld16(ka + c * 32), qf[c], sacc);
        if constexpr (FP8) {
#pragma unroll
            for (int e = 0; e < 8; ++e) sacc[e] *= s_sc[(2 * e + hh) * 4 + (sl >> 1)];
        }
        s_x[(sl * 2 + 0) * 32 + lane] = make_float4(sacc[0], sacc[1], sacc[2], sacc[3]);
        s_x[(sl * 2 + 1) * 32 + lane] = make_float4(sacc[4], sacc[5], sacc[6], sacc[7]);
        __syncthreads();
        float tot[8];
#pragma unroll
        for (int w = 0; w < kWaves; ++w) {
            const float4 a = s_x[(w * 2 + 0) * 32 + lane];
            const float4 b = s_x[(w * 2 + 1) * 32 + lane];
            const float v[8] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
#pragma unroll
            for (int e = 0; e < 8; ++e) tot[e] = w == 0 ? v[e] : tot[e] + v[e];
        }

        /* ---- online softmax, log2 domain: head n, keys 2 e + hh here and the rest in lane ^ 16 */
        float sv[8], mx = -__builtin_inff();
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            sv[e] = s_ok[2 * e + hh] ? tot[e] * M.sscale : -__builtin_inff();
            mx = fmaxf(mx, sv[e]);
        }
        mx = fmaxf(mx, xor16(mx));
        const float mn = fmaxf(m, mx);
        const float corr = mn == -__builtin_inff() ? 1.0f : ex2(m - mn);
        float ps = 0.0f;
        uint32_t own[4];   /* this lane's rounded P, keys 2 e + hh, two a dword (e even low) */
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float pe = sv[e] == -__builtin_inff() ? 0.0f : ex2(sv[e] - mn);
            ps += pe;
            const uint32_t b =
                f32_to_bf16(FP8 ? pe * s_sc[(2 * e + hh) * 4 + 2 + (sl >> 1)] : pe);
            own[e >> 1] = (e & 1) ? (own[e >> 1] | (b << 16)) : b;
        }
        /* P^T (B): every key of the tile in every lane. Key k is e = k / 2 of the lane whose
         * half is k % 2: this lane's for k % 2 == hh, its partner's (lane ^ 16) otherwise. */
        v16s_t pf;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t oth = __builtin_bit_cast(uint32_t, swap16(__builtin_bit_cast(float, own[j])));
            const uint32_t lo = hh ? oth : own[j], hi = hh ? own[j] : oth;   /* half 0, half 1 */
            pf[4 * j + 0] = (short)(lo & 0xffffu);       /* key 4 j     (e = 2 j,     half 0) */
            pf[4 * j + 1] = (short)(hi & 0xffffu);       /* key 4 j + 1 (e = 2 j,     half 1) */
            pf[4 * j + 2] = (short)(lo >> 16);           /* key 4 j + 2 (e = 2 j + 1, half 0) */
            pf[4 * j + 3] = (short)(hi >> 16);           /* key 4 j + 3 (e = 2 j + 1, half 1) */
        }
        l = l * corr + ps;
        m = mn;
        if (__builtin_amdgcn_ballot_w32(corr != 1.0f) != 0) {
#pragma unroll
            for (int c = 0; c < kDW / 16; ++c) o[c] *= corr;
        }
        /* ---- O^T += V^T P^T: A = V^T rows (dim n of the chunk), all 16 keys */
        const unsigned char* va = s_vt + (sl * kDW + n) * kVS;
#pragma unroll
        for (int c = 0; c < kDW / 16; ++c) o[c] = wmma_bf16(ld16(va + c * 16 * kVS), pf, o[c]);
    }

    const float lt = l + xor16(l);
    if (!hv) return;
    if (M.part) {
        float* pp = M.part + (((long)r * M.heads + head) * M.splits + sp) * kPart;
#pragma unroll
        for (int c = 0; c < kDW / 16; ++c)
#pragma unroll
            for (int e = 0; e < 8; ++e) pp[sl * kDW + c * 16 + 2 * e + hh] = o[c][e];
        if (sl == 0 && hh == 0) {
            pp[kD] = m;
            pp[kD + 1] = lt;
        }
        return;
    }
    const float inv = lt > 0.0f ? 1.0f / lt : 0.0f;
    uint16_t* op = M.out + (long)r * M.o_r + (long)head * M.o_h + sl * kDW + hh;
#pragma unroll
    for (int c = 0; c < kDW / 16; ++c)
#pragma unroll
        for (int e = 0; e < 8; ++e) op[c * 16 + 2 * e] = f32_to_bf16(o[c][e] * inv);
}

/* The split partials of a (row, head) merged in chunk order: one thread a dim. */
__global__ __launch_bounds__(kD) void mqa_sparse_h256_merge(Meta M) {
    const int r = (int)blockIdx.x, head = (int)blockIdx.y, d = (int)threadIdx.x;
    const float* pp = M.part + ((long)r * M.heads + head) * M.splits * kPart;
    float mx = -__builtin_inff();
    for (int s = 0; s < M.splits; ++s) mx = fmaxf(mx, pp[(long)s * kPart + kD]);
    float acc = 0.0f, den = 0.0f;
    if (mx != -__builtin_inff()) {
        for (int s = 0; s < M.splits; ++s) {
            const float ms = pp[(long)s * kPart + kD];
            if (ms == -__builtin_inff()) continue;
            const float w = ex2(ms - mx);
            den += pp[(long)s * kPart + kD + 1] * w;
            acc += pp[(long)s * kPart + d] * w;
        }
    }
    const float inv = den > 0.0f ? 1.0f / den : 0.0f;
    M.out[(long)r * M.o_r + (long)head * M.o_h + d] = f32_to_bf16(acc * inv);
}

/* [M, heads, D] or packed [M, heads * D] bf16, unit innermost stride (libref parse_head_mat) */
bool head_mat(const RadTensor* t, long rows, long heads, long* rs, long* hs) {
    if (!t || t->dtype != RAD_BF16 || t->shape[0] < rows) return false;
    if (t->rank == 3) {
        if (t->shape[1] != heads || t->shape[2] != kD || t->stride[2] != 1 ||
            t->stride[1] < kD || t->stride[0] < heads * t->stride[1])
            return false;
        *rs = (long)t->stride[0];
        *hs = (long)t->stride[1];
        return true;
    }
    if (t->rank == 2) {
        if (t->shape[1] != heads * kD || t->stride[1] != 1 || t->stride[0] < heads * kD) return false;
        *rs = (long)t->stride[0];
        *hs = kD;
        return true;
    }
    return false;
}

/* The chunk a split launch cuts a slot list of `max_sel` into: at most kMaxSplits chunks of a
 * multiple of 16 slots, at least kMinChunk. A function of the list's width alone. */
int split_chunk(long max_sel) {
    long c = (max_sel + kMaxSplits - 1) / kMaxSplits;
    c = (c + 15) / 16 * 16;
    return (int)std::max<long>(c, kMinChunk);
}

} /* namespace */

extern "C" int64_t r3d_rad_mqa_attn_sparse_h256_scratch(const RadArgs* a) {
    const long heads = (long)r3dh_geti_or(a, "heads", 0);
    long rows = (long)r3dh_geti_or(a, "M", 0);
    if (rows <= 0 && r3dh_opt(a, 0)) rows = (long)r3dh_opt(a, 0)->shape[0];
    if (heads < 1 || heads > 64 || rows < 1) return 0;
    const long parts = std::max<long>(std::min<long>(rows, kSplitRows) * kMaxSplits,
                                      std::min<long>(rows, kSplitRowsWide) * (kMaxSplits / kWideFactor));
    return (int64_t)parts * heads * kPart * 4;
}

extern "C" int r3d_rad_mqa_attn_sparse_h256(const RadArgs* a, RadStream s) {
    const RadTensor* q     = r3dh_opt(a, 0);
    const RadTensor* kv    = r3dh_opt(a, 1);
    const RadTensor* slots = r3dh_opt(a, 2);
    const RadTensor* len   = r3dh_opt(a, 3);
    const RadTensor* out   = r3dh_opt(a, 4);
    /* Optional: out's codes, rotated a 128-wide block at a time, at one int8 scale per 128 or 256
     * columns. libr4d quantises in its merge; here had_quant_act_i8g's kernel runs behind it. */
    const RadTensor* oq    = a->n_t > 5 ? r3dh_opt(a, 5) : nullptr;
    const RadTensor* os    = a->n_t > 6 ? r3dh_opt(a, 6) : nullptr;
    if (!q || !kv || !slots || !len || !out || !oq != !os) return R3DH_NO(RAD_E_INVAL);

    const long M_t   = q->rank >= 2 ? (long)q->shape[0] : 0;
    const long M     = std::min<long>(M_t, (long)r3dh_geti_or(a, "M", M_t));
    const long heads = (long)r3dh_geti_or(a, "heads", 0);
    const long D     = (long)r3dh_geti_or(a, "head_dim", 0);
    const long bs    = (long)r3dh_geti_or(a, "block_size", 0);
    const float scale = (float)r3dh_getf(a, "scale", 0.0);
    const char* kvd  = r3dh_gets(a, "kv_dtype");
    const char* dt   = r3dh_gets(a, "dtype");

    bool fp8 = false;
    if (kvd && *kvd) {
        if (!std::strcmp(kvd, "fp8_ds")) fp8 = true;
        else if (std::strcmp(kvd, "bf16")) return R3DH_NO(RAD_E_UNSUPPORTED);
    }
    if (dt && *dt && std::strcmp(dt, "bf16")) return R3DH_NO(RAD_E_UNSUPPORTED);
    if (q->dtype != RAD_BF16 || out->dtype != RAD_BF16 || kv->dtype != (fp8 ? RAD_U8 : RAD_BF16) ||
        slots->dtype != RAD_I32 || len->dtype != RAD_I32)
        return R3DH_NO(RAD_E_DTYPE);
    if (M < 1 || M > 65535 || heads < 1 || heads > 64 || D != kD || bs < 1) return R3DH_NO(RAD_E_SHAPE);
    if (!std::isfinite(scale) || scale <= 0.0f) return R3DH_NO(RAD_E_INVAL);

    long q_r = 0, q_h = 0, o_r = 0, o_h = 0;
    if (!head_mat(q, M, heads, &q_r, &q_h) || !head_mat(out, M, heads, &o_r, &o_h))
        return R3DH_NO(RAD_E_SHAPE);
    long qgroup = 0;
    if (oq) {
        if (oq->dtype != RAD_I8 || os->dtype != RAD_F32) return R3DH_NO(RAD_E_DTYPE);
        const long n = heads * kD;
        if (o_h != kD || o_r != n || !r3dh_contig(oq) || !r3dh_contig(os))
            return R3DH_NO(RAD_E_STRIDE);
        if (oq->rank < 2 || oq->shape[0] < M || r3dh_numel(oq) != oq->shape[0] * n || os->rank < 2 ||
            os->shape[0] < M)
            return R3DH_NO(RAD_E_SHAPE);
        const long ns = (long)(r3dh_numel(os) / os->shape[0]);
        qgroup = ns == n / 128 ? 128 : ns == n / 256 ? 256 : 0;
        if (!qgroup) return R3DH_NO(RAD_E_SHAPE);
    }
    const long row = fp8 ? 2 * kD + 4 * (2 * kD / 128) : 2 * kD;
    if (kv->rank != 4 || kv->shape[0] < 1 || kv->shape[1] != 1 || kv->shape[2] != bs ||
        kv->shape[3] < row || kv->stride[3] != 1 || kv->stride[2] < row ||
        kv->stride[0] < bs * kv->stride[2] || (long)kv->shape[0] * bs > INT_MAX)
        return R3DH_NO(RAD_E_SHAPE);
    if (slots->rank != 2 || slots->shape[0] < M || slots->shape[1] < 1 ||
        slots->shape[1] > INT_MAX || slots->stride[1] < 1 ||
        slots->stride[0] < slots->shape[1] * slots->stride[1])
        return R3DH_NO(RAD_E_SHAPE);
    if (len->rank != 1 || len->shape[0] < M || len->stride[0] < 1) return R3DH_NO(RAD_E_SHAPE);
    /* Key rows are read 16 bytes (bf16) or 8 bytes and a scale dword (fp8) at a time. */
    const long eb = fp8 ? 1 : 2, al = fp8 ? 8 : 16;
    if (((uintptr_t)kv->data % al) || (kv->stride[0] * eb) % al || (kv->stride[2] * eb) % al)
        return R3DH_NO(RAD_E_UNSUPPORTED);

    Meta m{};
    m.q = (const uint16_t*)q->data;
    m.kv = (const uint8_t*)kv->data;
    m.slots = (const int32_t*)slots->data;
    m.len = (const int32_t*)len->data;
    m.out = (uint16_t*)out->data;
    m.q_r = q_r; m.q_h = q_h; m.o_r = o_r; m.o_h = o_h;
    m.kv_p = (long)kv->stride[0] * eb;           /* bytes */
    m.kv_t = (long)kv->stride[2] * eb;
    m.sl_r = (long)slots->stride[0]; m.sl_c = (long)slots->stride[1];
    m.ln_s = (long)len->stride[0];
    m.rows = (int)M;
    m.heads = (int)heads;
    m.bs = (int)bs;
    m.max_sel = (int)slots->shape[1];
    m.max_slots = (int)((long)kv->shape[0] * bs);
    m.sscale = scale * 1.4426950408889634f;
    m.chunk = m.max_sel;
    m.splits = 1;
    if (M <= kSplitRowsWide) {
        const int chunk = split_chunk(m.max_sel) * (M > kSplitRows ? kWideFactor : 1);
        const int splits = (m.max_sel + chunk - 1) / chunk;
        const int64_t need = (int64_t)M * heads * splits * kPart * 4;
        if (splits > 1 && a->scratch && a->scratch_bytes >= need) {
            m.chunk = chunk;
            m.splits = splits;
            m.part = (float*)a->scratch;
        }
    }
    const dim3 grid((unsigned)M, (unsigned)m.splits, (unsigned)((heads + 15) / 16));
    const int rc = fp8 ? R3DH_EMIT(s, mqa_sparse_h256_kernel<true>, grid, dim3(kThreads), 0, m)
                       : R3DH_EMIT(s, mqa_sparse_h256_kernel<false>, grid, dim3(kThreads), 0, m);
    if (rc != RAD_OK) return rc;
    if (m.part) {
        const int mrc = R3DH_EMIT(s, mqa_sparse_h256_merge, dim3((unsigned)M, (unsigned)heads), dim3(kD), 0, m);
        if (mrc != RAD_OK) return mrc;
    }
    if (!oq) return RAD_OK;
    RadTensor t[3] = {};
    const long n = heads * kD, ng = n / qgroup;
    auto mat = [&](RadTensor* d, const RadTensor* src, long cols) {
        d->data = src->data; d->dtype = src->dtype; d->rank = 2;
        d->shape[0] = M; d->shape[1] = cols; d->stride[0] = cols; d->stride[1] = 1;
    };
    mat(&t[0], out, n); mat(&t[1], oq, n); mat(&t[2], os, ng);
    RadParam p[3] = {};
    p[0].key = "M";     p[0].kind = RAD_P_INT; p[0].ival = M;
    p[1].key = "n";     p[1].kind = RAD_P_INT; p[1].ival = n;
    p[2].key = "group"; p[2].kind = RAD_P_INT; p[2].ival = qgroup;
    RadArgs qa = *a;
    qa.t = t; qa.n_t = 3; qa.p = p; qa.n_p = 3; qa.scratch = nullptr; qa.scratch_bytes = 0;
    return r3d_rad_had_quant_act_i8g(&qa, s);
}
