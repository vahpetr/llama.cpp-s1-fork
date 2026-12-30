/* plugin/glm/glm_mla.hip -- mla_attn over the latent caches GLM-5.3-Flash's MLA keeps, on the
 * card: the int8 cache (kv_dtype i8) and the rotated int6 cache (kv_dtype i6r, abi/rad_kv_i4r.h).
 *
 * ---- the int8 cache ----
 *
 * GLM-5.3-Flash's absorbed MLA keeps one 512-wide latent a token. The int8 cache is the ordinary
 * paged i8 row at head_dim 256 (abi/rad_builder.h): 256 codes of the first half, 256 of the second,
 * then the halves' f16 scales, 516 bytes a token. Both halves are key and value: a token's latent
 * is z[c] = code[c] * scale[c / 256], and score = scale_attn * q.z, out = sum p z / sum p over the
 * unscaled probabilities (docs/OPS.md, mla_attn; libref/ref_mla.cpp reads it the same way).
 *
 * The wave form is libr4d's `attend`/`merge` (libr4d/r4d_mla.hip) with the load replaced: a wave a
 * (row, head), lane l holding latent columns 16l .. 16l + 15, so lanes 0-15 take the first half's
 * scale and 16-31 the second's. A key is decoded to f32 once and that vector feeds both the dot and
 * the value sum. A cache row is only 4-byte aligned (516 bytes), so the codes are four dword loads;
 * the scales are read as halves at bytes 512 and 514. The history splits over waves as there and
 * the f32 partials merge the same way.
 *
 * The matrix form is libr4d's unpaired `attend_matrix` (sixteen heads of one row the WMMA tile's
 * rows, a 16-token chunk its columns), which the head form serves at four ranks and fewer. Its key
 * tile holds the raw codes, each exactly a bf16 (|code| <= 127), and the scales stay outside the
 * products: the scores are two dot products, columns 0-255 and 256-511, each times its half's scale
 * before they add; the probabilities stay unscaled for the maximum and the denominator, and the
 * value product takes p * scale as its high/low bf16 operand, half 0's for waves 0-1 (columns
 * 0-255) and half 1's for waves 2-3. So no dequantised key is ever rounded to bf16. Eight heads
 * (eight ranks), whose tile pairs two rows, take the wave form.
 *
 * ---- the rotated int6 cache ----
 *
 * At i6r the latent is not stored: it is two 256-wide halves, each rotated by the signed Hadamard
 * R = H D / sqrt(256) and coded at 6 bits against its own f16 scale (abi/rad_kv_i4r.h), 388 bytes
 * a token. The wave form is the i8 one with two changes, both from the format:
 *
 * - the query's two halves are each rotated once when the wave loads them (r4d_i4r::rot_block,
 *   16 values a lane over the half's sixteen lanes), so the dot is in the rotated basis and equals
 *   q . latent: a key's columns are decoded to the codec's level, (c + 0.5) * scale, by
 *   r4d_i4r::get6x16 from the half's nibble and high-pair planes and its f16 scale;
 * - the value sum accumulates in the rotated basis (a key's decoded level is R v for the same
 *   latent) and the output half is un-rotated once per (row, head), after the split merge when the
 *   history is split (r4d_i4r::unrot_block).
 *
 * So no per-token inverse, no dequantised key ever re-quantised, and the scale search's bytes are
 * the store's (rad_kvr_put, r4d_kv_i4r::store_head). Only the wave form reads this cache: the
 * matrix form's key tile is int8 codes, which a 6-bit row does not hold.
 */
#include "glm.h"

#include <hip/hip_fp16.h>

#include "../../libr4d/r4d_common.h"
#include "../../libr4d/r4d_emit.h"
#include "../../libr4d/r4d_gdn_wmma.h"
#include "../../libr4d/r4d_kv_i4r.h"
#include "rad_kv_i4r.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdlib>

namespace {

constexpr int D = 512, PART = D + 2, ROW = D + 4;
/* The rotated int6 cache's row (abi/rad_kv_i4r.h at 6 bits): two D/2-wide halves, 1.5 bytes an
 * element each, then the two f16 scales -- 388 bytes at GLM's 512-wide latent. */
constexpr int H6 = D / 2, ROW6 = H6 * 6 / 4 + 4;
constexpr int64_t kScratch = 512ll * PART * 4;
/* The matrix form's partials, as libr4d's matrix_scratch_bytes. */
constexpr int64_t kMatrixScratch = 2048ll * PART * 4;

struct Meta {
    long qr, qh, kp, kt, bp, bc, lp, orr, oh;
    int rows, heads, blocks, bs, pages, splits;
    float scale;
};

/* An f16 bit pattern as f32. */
__device__ __forceinline__ float h2f(uint16_t h) { return __half2float(__ushort_as_half(h)); }

/* Sixteen latent columns of a query row (bf16), as libr4d's load_latent. */
__device__ __forceinline__ void load_query(const uint16_t* p, float (&v)[16]) {
#pragma unroll
    for (int j = 0; j < 16; ++j) v[j] = bf16_to_f32(p[j]);
}

/* Columns 16 * lane .. + 15 of a cache row: four dword loads of signed codes, times the lane's
 * half's f16 scale. `row` is the token's row base, dword aligned. */
__device__ __forceinline__ void load_key(const int8_t* row, int lane, float (&v)[16]) {
    const uint32_t* w = (const uint32_t*)(row + lane * 16);
    const uint16_t sb = *(const uint16_t*)(row + D + 2 * (lane >> 4));
    const float s = h2f(sb);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t x = w[k];
#pragma unroll
        for (int b = 0; b < 4; ++b) v[4 * k + b] = (float)(int8_t)(x >> (8 * b)) * s;
    }
}

__global__ __launch_bounds__(128) void attend_i8(const uint16_t* q, const int8_t* kv, const int* bt,
                                                 const int* len, uint16_t* out, float* scratch,
                                                 Meta m) {
    const int lane = threadIdx.x & 31, head = blockIdx.y * 4 + (threadIdx.x >> 5), r = blockIdx.x,
              split = blockIdx.z;
    if (head >= m.heads) return;
    const int live = min(max(len[(long)r * m.lp], 0), m.blocks * m.bs);
    const int begin = (int)((long)live * split / m.splits),
              end = (int)((long)live * (split + 1) / m.splits);
    float query[16], value[16] = {};
    load_query(q + (long)r * m.qr + (long)head * m.qh + lane * 16, query);
    float max_score = -INFINITY, den = 0;
    for (int token = begin; token < end; ++token) {
        const int page = bt[(long)r * m.bp + (token / m.bs) * m.bc];
        if (page < 0 || page >= m.pages) continue;
        float key[16];
        load_key(kv + (long)page * m.kp + (long)(token % m.bs) * m.kt, lane, key);
        float score = 0;
#pragma unroll
        for (int j = 0; j < 16; ++j) score += query[j] * key[j];
        score = r4d_wave_sum(score) * m.scale;
        if (score == -INFINITY && max_score == -INFINITY) continue;
        if (score == INFINITY && max_score == INFINITY) {
#pragma unroll
            for (int j = 0; j < 16; ++j) value[j] += key[j];
            den += 1.0f;
            continue;
        }
        const bool higher = score > max_score;
        const float weight = expf(higher ? max_score - score : score - max_score);
        if (higher) {
#pragma unroll
            for (int j = 0; j < 16; ++j) value[j] = value[j] * weight + key[j];
            den = den * weight + 1;
            max_score = score;
        } else {
#pragma unroll
            for (int j = 0; j < 16; ++j) value[j] += key[j] * weight;
            den += weight;
        }
    }
    if (m.splits == 1) {
#pragma unroll
        for (int j = 0; j < 16; ++j)
            out[(long)r * m.orr + (long)head * m.oh + lane * 16 + j] =
                f32_to_bf16(den > 0 ? value[j] / den : 0);
    } else {
        float* dst = scratch + (((long)r * m.heads + head) * m.splits + split) * PART;
#pragma unroll
        for (int j = 0; j < 16; ++j) dst[lane * 16 + j] = value[j];
        if (!lane) {
            dst[D] = max_score;
            dst[D + 1] = den;
        }
    }
}

/* Eight signed int8 codes as four bf16 pairs, exact. XOR 0x80808080 gives ubytes for
 * v_cvt_f32_ubyte; every int8 in [-128, 127] is exact in bf16 so perm packs the upper halves. */
__device__ __forceinline__ uint4 codes8(const int8_t* p) {
    const uint32_t raw[2] = { ((const uint32_t*)p)[0] ^ 0x80808080u,
                              ((const uint32_t*)p)[1] ^ 0x80808080u };
    uint32_t w[4];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t u = raw[i];
        const float f0 = (float)(u & 0xffu) - 128.0f;
        const float f1 = (float)((u >> 8) & 0xffu) - 128.0f;
        const float f2 = (float)((u >> 16) & 0xffu) - 128.0f;
        const float f3 = (float)(u >> 24) - 128.0f;
        w[2 * i] = __builtin_amdgcn_perm(__float_as_uint(f1), __float_as_uint(f0), 0x07060302u);
        w[2 * i + 1] = __builtin_amdgcn_perm(__float_as_uint(f3), __float_as_uint(f2), 0x07060302u);
    }
    return make_uint4(w[0], w[1], w[2], w[3]);
}

/* Wave-local LDS fence for wave-0 score -> softmax handoff. */
__device__ __forceinline__ void wave_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
#if defined(__GFX12__)
    asm volatile("s_wait_dscnt 0" ::: "memory");
#endif
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
#endif
}

__global__ __launch_bounds__(128) void attend_matrix_i8(const uint16_t* q, const int8_t* kv,
                                                        const int* bt, const int* len,
                                                        uint16_t* out, float* scratch, Meta m) {
    __shared__ __align__(16) uint16_t query[16 * 520], keys[16 * 520], prob_hi[2][16 * 24],
        prob_lo[2][16 * 24];
    __shared__ __align__(32) float qk_part[4][32 * 8];
    __shared__ float score[16 * 17], maximum[16], denominator[16], alpha[16], kscale[16][2];
    __shared__ long source[16];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int r = blockIdx.x, h0 = blockIdx.y * 16, split = blockIdx.z;
    const int live = min(max(len[(long)r * m.lp], 0), m.blocks * m.bs);
    for (int j = tid; j < 16 * 512; j += 128)
        query[(j / 512) * 520 + j % 512] = q[(long)r * m.qr + (long)(h0 + j / 512) * m.qh + j % 512];
    if (tid < 16) {
        maximum[tid] = -INFINITY;
        denominator[tid] = 0;
    }
    v8f value[8];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) value[nt] = (v8f){ 0 };
    const int begin = (int)((long)live * split / m.splits),
              end = (int)((long)live * (split + 1) / m.splits);
    lds_barrier();
    for (int start = begin; start < end; start += 16) {
        if (tid < 16) {
            const int token = start + tid;
            const int page = token < end ? bt[(long)r * m.bp + (token / m.bs) * m.bc] : -1;
            const long at =
                page >= 0 && page < m.pages ? (long)page * m.kp + (long)(token % m.bs) * m.kt : -1;
            source[tid] = at;
            kscale[tid][0] = at >= 0 ? h2f(*(const uint16_t*)(kv + at + D)) : 0.0f;
            kscale[tid][1] = at >= 0 ? h2f(*(const uint16_t*)(kv + at + D + 2)) : 0.0f;
        }
        lds_barrier();
        {
            /* Unconditional loads (an absent row reads row 0 and is zeroed after), all eight in
             * flight before the first wait. */
            uint4 part[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int flat = tid + j * 128;
                const long at = source[flat >> 6];
                part[j] = codes8(kv + (at >= 0 ? at : 0) + (flat & 63) * 8);
                if (at < 0) part[j] = make_uint4(0, 0, 0, 0);
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int flat = tid + j * 128;
                *(uint4*)(keys + (flat >> 6) * 520 + (flat & 63) * 8) = part[j];
            }
        }
        lds_barrier();
        {
            /* All 4 waves split K = 512 into 4x128 (8 WMMAs each): waves 0-1 cover half 0
             * (columns 0-255) and waves 2-3 cover half 1 (columns 256-511). */
            v8f dot = { 0 };
            const int d0 = wave * 128;
#pragma unroll
            for (int d = 0; d < 128; d += 16)
                dot = mma(frag(query, 520, 0, d0 + d, lane), frag(keys, 520, 0, d0 + d, lane), dot);
            *(v8f*)&qk_part[wave][lane * 8] = dot;
        }
        lds_barrier();
        if (!wave) {
            const v8f dot0 =
                *(const v8f*)&qk_part[0][lane * 8] + *(const v8f*)&qk_part[1][lane * 8];
            const v8f dot1 =
                *(const v8f*)&qk_part[2][lane * 8] + *(const v8f*)&qk_part[3][lane * 8];
            const int col = lane & 15;
            const bool ok = source[col] >= 0;
            const float ks0 = kscale[col][0], ks1 = kscale[col][1];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int head = (lane >> 4) * 8 + j;
                score[head * 17 + col] =
                    ok ? (dot0[j] * ks0 + dot1[j] * ks1) * m.scale : -INFINITY;
            }
            wave_lds_barrier();
            if (lane < 16) {
                float mx = maximum[lane];
                for (int j = 0; j < 16; ++j) mx = fmaxf(mx, score[lane * 17 + j]);
                const float a = isfinite(mx) ? expf(maximum[lane] - mx) : 1;
                float den = denominator[lane] * a;
                for (int j = 0; j < 16; ++j) {
                    const float sc = score[lane * 17 + j];
                    const float p = isfinite(sc) ? expf(sc - mx) : 0;
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const float x = p * kscale[j][h];
                        const uint16_t hi = f32_to_bf16(x);
                        prob_hi[h][lane * 24 + j] = hi;
                        prob_lo[h][lane * 24 + j] = f32_to_bf16(x - bf16_to_f32(hi));
                    }
                    den += p;
                }
                maximum[lane] = mx;
                denominator[lane] = den;
                alpha[lane] = a;
            }
        }
        lds_barrier();
        const int half = wave >> 1;
        const auto hi = frag(prob_hi[half], 24, 0, 0, lane), lo = frag(prob_lo[half], 24, 0, 0, lane);
        float al[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) al[j] = alpha[(lane >> 4) * 8 + j];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
            for (int j = 0; j < 8; ++j) value[nt][j] *= al[j];
            /* Direct transposed read from [16][520] (stride 260 dwords, conflict-free). */
            const auto v = fragT(keys, 520, wave * 128 + nt * 16, 0, lane);
            value[nt] = mma(hi, v, value[nt]);
            value[nt] = mma(lo, v, value[nt]);
        }
    }
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int col = wave * 128 + nt * 16 + (lane & 15);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int row = (lane >> 4) * 8 + j, head = h0 + row;
            if (m.splits == 1) {
                const float den = denominator[row];
                out[(long)r * m.orr + (long)head * m.oh + col] =
                    f32_to_bf16(den > 0 ? value[nt][j] / den : 0);
            } else
                scratch[(((long)r * m.heads + head) * m.splits + split) * PART + col] =
                    value[nt][j];
        }
    }
    if (m.splits > 1 && tid < 16) {
        float* dst = scratch + (((long)r * m.heads + h0 + tid) * m.splits + split) * PART;
        dst[D] = maximum[tid];
        dst[D + 1] = denominator[tid];
    }
}

/* libr4d's merge, flattened to 1D grid to avoid gfx12 blockIdx.y (TTMP7) preemption leaks. */
__global__ __launch_bounds__(128) void merge(const float* scratch, uint16_t* out, Meta m,
                                             int hgroups) {
    const int lane = threadIdx.x & 31;
    const int r = (int)blockIdx.x / hgroups, hg = (int)blockIdx.x % hgroups;
    const int head = hg * 4 + (threadIdx.x >> 5);
    if (head >= m.heads) return;
    const float* src = scratch + ((long)r * m.heads + head) * m.splits * PART;
    float max_score = -INFINITY;
    for (int s = 0; s < m.splits; ++s)
        if (src[s * PART + D + 1] > 0) max_score = fmaxf(max_score, src[s * PART + D]);
    float value[16] = {}, den = 0;
    for (int s = 0; s < m.splits; ++s) {
        const float part_den = src[s * PART + D + 1];
        if (!(part_den > 0)) continue;
        const float sm = src[s * PART + D];
        const float w = isinf(max_score) ? ((max_score > 0.0f && sm == max_score) ? 1.0f : 0.0f)
                                         : expf(sm - max_score);
        den += part_den * w;
#pragma unroll
        for (int j = 0; j < 16; ++j) value[j] += src[s * PART + lane * 16 + j] * w;
    }
#pragma unroll
    for (int j = 0; j < 16; ++j)
        out[(long)r * m.orr + (long)head * m.oh + lane * 16 + j] =
            f32_to_bf16(den > 0 ? value[j] / den : 0);
}

/* ---- the rotated int6 cache (kv_dtype i6r) -------------------------------------------- */

/* Sixteen latent columns of a 6-bit cache row, columns 16 * lane .. + 15: lane 0-15 read the first
 * half, 16-31 the second, each lane two nibble dwords (8 bytes a sixteen-element chunk) and the
 * chunk's high-pair dword, at the offsets abi/rad_kv_i4r.h fixes, then the half's f16 scale. The
 * value is the codec's level ((c + 0.5) * scale, r4d_i4r::get6x16), not a re-derivation. */
__device__ __forceinline__ void load_key6(const uint8_t* row, int lane, float (&v)[16]) {
    const int half = lane >> 4, t = lane & 15;
    const uint8_t* lo = row + half * (H6 / 2) + 8 * t;
    const uint32_t lo0 = *(const uint32_t*)lo, lo1 = *(const uint32_t*)(lo + 4);
    const uint32_t hb = *(const uint32_t*)(row + H6 + half * (H6 / 4) + 4 * t);
    const float s = h2f(*(const uint16_t*)(row + H6 * 6 / 4 + 2 * half));
    r4d_i4r::get6x16(lo0, lo1, hb, s, v);
}

/* A wave a (row, head), as attend_i8: lane l holds latent columns 16l .. 16l + 15, lanes 0-15 the
 * first rotated half and 16-31 the second. `rot` is RADIANCE_KV_I4R_ROTATE's mask (bit 0 the
 * first half, bit 1 the second): 3 is the deployment, the others the ablation switch, and a mask
 * that rotates one half only must not diverge a wave -- r4d_i4r::rot_block runs the transform for
 * the whole wave and selects per lane. */
__global__ __launch_bounds__(128) void attend_i6r(const uint16_t* q, const uint8_t* kv,
                                                  const int* bt, const int* len, uint16_t* out,
                                                  float* scratch, Meta m, int rot) {
    const int lane = threadIdx.x & 31, head = blockIdx.y * 4 + (threadIdx.x >> 5), r = blockIdx.x,
              split = blockIdx.z;
    if (head >= m.heads) return;
    const int half = lane >> 4, rh = (rot >> half) & 1;
    const int live = min(max(len[(long)r * m.lp], 0), m.blocks * m.bs);
    const int begin = (int)((long)live * split / m.splits),
              end = (int)((long)live * (split + 1) / m.splits);
    float query[16], value[16] = {};
    load_query(q + (long)r * m.qr + (long)head * m.qh + lane * 16, query);
    /* R q for this half, once: the keys are R latent, so the dot is q . latent in this basis. */
    r4d_i4r::rot_half<16, 16>(query, lane, 0.0625f, rot, rh);
    float max_score = -INFINITY, den = 0;
    for (int token = begin; token < end; ++token) {
        const int page = bt[(long)r * m.bp + (token / m.bs) * m.bc];
        if (page < 0 || page >= m.pages) continue;
        float key[16];
        load_key6(kv + (long)page * m.kp + (long)(token % m.bs) * m.kt, lane, key);
        float score = 0;
#pragma unroll
        for (int j = 0; j < 16; ++j) score += query[j] * key[j];
        score = r4d_wave_sum(score) * m.scale;
        if (score == -INFINITY && max_score == -INFINITY) continue;
        if (score == INFINITY && max_score == INFINITY) {
#pragma unroll
            for (int j = 0; j < 16; ++j) value[j] += key[j];
            den += 1.0f;
            continue;
        }
        const bool higher = score > max_score;
        const float weight = expf(higher ? max_score - score : score - max_score);
        if (higher) {
#pragma unroll
            for (int j = 0; j < 16; ++j) value[j] = value[j] * weight + key[j];
            den = den * weight + 1;
            max_score = score;
        } else {
#pragma unroll
            for (int j = 0; j < 16; ++j) value[j] += key[j] * weight;
            den += weight;
        }
    }
    if (m.splits == 1) {
        /* The one un-rotation of this (row, head) half: after the normalisation, so the f32 sum is
         * R^T of the rotated sum (the reference's order, libref/ref_mla.cpp). */
#pragma unroll
        for (int j = 0; j < 16; ++j) value[j] = den > 0 ? value[j] / den : 0;
        r4d_i4r::unrot_half<16, 16>(value, lane, 0.0625f, rot, rh);
#pragma unroll
        for (int j = 0; j < 16; ++j)
            out[(long)r * m.orr + (long)head * m.oh + lane * 16 + j] = f32_to_bf16(value[j]);
    } else {
        /* The split's partials stay in the rotated basis, the space they were summed in; merge_i6r
         * un-rotates the sum once. */
        float* dst = scratch + (((long)r * m.heads + head) * m.splits + split) * PART;
#pragma unroll
        for (int j = 0; j < 16; ++j) dst[lane * 16 + j] = value[j];
        if (!lane) {
            dst[D] = max_score;
            dst[D + 1] = den;
        }
    }
}

/* libr4d's merge over the f32 partials, flattened to 1D grid, then the one un-rotation. */
__global__ __launch_bounds__(128) void merge_i6r(const float* scratch, uint16_t* out, Meta m,
                                                 int rot, int hgroups) {
    const int lane = threadIdx.x & 31;
    const int r = (int)blockIdx.x / hgroups, hg = (int)blockIdx.x % hgroups;
    const int head = hg * 4 + (threadIdx.x >> 5);
    if (head >= m.heads) return;
    const int rh = (rot >> (lane >> 4)) & 1;
    const float* src = scratch + ((long)r * m.heads + head) * m.splits * PART;
    float max_score = -INFINITY;
    for (int s = 0; s < m.splits; ++s)
        if (src[s * PART + D + 1] > 0) max_score = fmaxf(max_score, src[s * PART + D]);
    float value[16] = {}, den = 0;
    for (int s = 0; s < m.splits; ++s) {
        const float part_den = src[s * PART + D + 1];
        if (!(part_den > 0)) continue;
        const float sm = src[s * PART + D];
        const float w = isinf(max_score) ? ((max_score > 0.0f && sm == max_score) ? 1.0f : 0.0f)
                                         : expf(sm - max_score);
        den += part_den * w;
#pragma unroll
        for (int j = 0; j < 16; ++j) value[j] += src[s * PART + lane * 16 + j] * w;
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) value[j] = den > 0 ? value[j] / den : 0;
    r4d_i4r::unrot_half<16, 16>(value, lane, 0.0625f, rot, rh);
#pragma unroll
    for (int j = 0; j < 16; ++j)
        out[(long)r * m.orr + (long)head * m.oh + lane * 16 + j] = f32_to_bf16(value[j]);
}

}  /* namespace */

extern "C" int64_t rad_glm_mla_i8_scratch(const RadArgs*) { return kMatrixScratch; }
extern "C" int64_t rad_glm_mla_i6r_scratch(const RadArgs*) { return kScratch; }

/* mla_attn's operands: q [M, heads, 512] bf16, kv [pages, 1, block_size, 516] i8, block table
 * [M, blocks] i32, lengths [M] i32, out [M, heads, 512] bf16. */
extern "C" int rad_glm_mla_i8_launch(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 5) return RAD_E_INVAL;
    const auto &q = a->t[0], &kv = a->t[1], &bt = a->t[2], &len = a->t[3], &o = a->t[4];
    if (q.dtype != RAD_BF16 || kv.dtype != RAD_I8 || o.dtype != RAD_BF16 || bt.dtype != RAD_I32 ||
        len.dtype != RAD_I32)
        return RAD_E_DTYPE;
    for (int i = 0; i < 5; ++i)
        if (!a->t[i].data) return RAD_E_INVAL;
    const long heads = rad_args_geti_or(a, "heads", 0), bs = rad_args_geti_or(a, "block_size", 0);
    const float scale = (float)rad_args_getf_or(a, "scale", 0);
    if (rad_args_geti_or(a, "latent_dim", 0) != D || heads < 1 || heads > 64 || bs < 1 ||
        bs > 256 || !std::isfinite(scale) || scale <= 0 || q.rank != 3 || q.shape[0] < 1 ||
        q.shape[0] > 65535 || q.shape[1] != heads || q.shape[2] != D || q.stride[2] != 1 ||
        q.stride[1] < D || q.stride[0] < heads * q.stride[1] || kv.rank != 4 || kv.shape[0] < 1 ||
        kv.shape[0] > INT_MAX || kv.shape[1] != 1 || kv.shape[2] != bs || kv.shape[3] != ROW ||
        kv.stride[3] != 1 || kv.stride[2] < ROW || kv.stride[0] < bs * kv.stride[2] ||
        bt.rank != 2 || bt.shape[0] != q.shape[0] || bt.shape[1] < 1 ||
        bt.shape[1] > INT_MAX / bs || bt.stride[1] < 1 ||
        bt.stride[0] < bt.shape[1] * bt.stride[1] || len.rank != 1 || len.shape[0] != q.shape[0] ||
        len.stride[0] < 1 || o.rank != 3 || o.shape[0] != q.shape[0] || o.shape[1] != heads ||
        o.shape[2] != D || o.stride[2] != 1 || o.stride[1] < D || o.stride[0] < heads * o.stride[1])
        return RAD_E_SHAPE;
    /* The codes are dword loads and the scales halfword loads: every row base dword aligned. */
    if (((uintptr_t)kv.data & 3) || (kv.stride[2] & 3) || (kv.stride[0] & 3)) return RAD_E_STRIDE;
    /* Sixteen heads a tile: the matrix form, as libr4d's unpaired attend_matrix splits. Otherwise
     * (eight heads, or fewer than eight) the wave form. */
    const bool matrix = heads % 16 == 0 && std::getenv("RADIANCE_GLM_MLA_WAVE") == nullptr;
    int splits;
    if (matrix) {
        const long jobs = q.shape[0] * heads / 16;
        splits = (int)std::min(64l, (64 + jobs - 1) / jobs);
        splits = (int)std::max(1l, std::min((long)splits, (bt.shape[1] * bs + 15) / 16));
        if (!a->scratch || ((uintptr_t)a->scratch & 3u) != 0 || a->scratch_bytes < kMatrixScratch)
            splits = 1;
    } else {
        const long jobs = q.shape[0] * heads;
        splits = (int)std::min(16l, (256 + jobs - 1) / jobs);
        splits = (int)std::max(1l, std::min((long)splits, (bt.shape[1] * bs + 63) / 64));
        if (!a->scratch || ((uintptr_t)a->scratch & 3u) != 0 || a->scratch_bytes < kScratch)
            splits = 1;
    }
    Meta m{ q.stride[0],  q.stride[1],     kv.stride[0],  kv.stride[2],
            bt.stride[0], bt.stride[1],    len.stride[0], o.stride[0],
            o.stride[1],  (int)q.shape[0], (int)heads,    (int)bt.shape[1],
            (int)bs,      (int)kv.shape[0], splits,       scale };
    int rc = matrix
                 ? R4D_EMIT(stream, attend_matrix_i8, dim3(m.rows, m.heads / 16, m.splits),
                            dim3(128), 0, (const uint16_t*)q.data, (const int8_t*)kv.data,
                            (const int*)bt.data, (const int*)len.data, (uint16_t*)o.data,
                            (float*)a->scratch, m)
                 : R4D_EMIT(stream, attend_i8, dim3(m.rows, (m.heads + 3) / 4, m.splits),
                            dim3(128), 0, (const uint16_t*)q.data, (const int8_t*)kv.data,
                            (const int*)bt.data, (const int*)len.data, (uint16_t*)o.data,
                            (float*)a->scratch, m);
    if (rc == RAD_OK && splits > 1) {
        const int hg = (m.heads + 3) / 4;
        rc = R4D_EMIT(stream, merge, dim3((unsigned)(m.rows * hg)), dim3(128), 0,
                      (const float*)a->scratch, (uint16_t*)o.data, m, hg);
    }
    return rc;
}

/* mla_attn over the rotated int6 latent cache: q [M, heads, 512] bf16, kv [pages, 1, block_size,
 * 388] i6r (abi/rad_kv_i4r.h: two 256-wide rotated halves, a f16 scale each), block table
 * [M, blocks] i32, lengths [M] i32, out [M, heads, 512] bf16. The wave form only -- a wave a
 * (row, head), the history split over waves when the batch is short, the un-rotation once an
 * output half. */
extern "C" int rad_glm_mla_i6r_launch(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 5) return RAD_E_INVAL;
    const auto &q = a->t[0], &kv = a->t[1], &bt = a->t[2], &len = a->t[3], &o = a->t[4];
    if (q.dtype != RAD_BF16 || kv.dtype != RAD_I6R || o.dtype != RAD_BF16 || bt.dtype != RAD_I32 ||
        len.dtype != RAD_I32)
        return RAD_E_DTYPE;
    for (int i = 0; i < 5; ++i)
        if (!a->t[i].data) return RAD_E_INVAL;
    const long heads = rad_args_geti_or(a, "heads", 0), bs = rad_args_geti_or(a, "block_size", 0);
    const float scale = (float)rad_args_getf_or(a, "scale", 0);
    if (rad_args_geti_or(a, "latent_dim", 0) != D || heads < 1 || heads > 64 || bs < 1 ||
        bs > 256 || !std::isfinite(scale) || scale <= 0 || q.rank != 3 || q.shape[0] < 1 ||
        q.shape[0] > 65535 || q.shape[1] != heads || q.shape[2] != D || q.stride[2] != 1 ||
        q.stride[1] < D || q.stride[0] < heads * q.stride[1] || kv.rank != 4 || kv.shape[0] < 1 ||
        kv.shape[0] > INT_MAX || kv.shape[1] != 1 || kv.shape[2] != bs || kv.shape[3] != ROW6 ||
        kv.stride[3] != 1 || kv.stride[2] < ROW6 || kv.stride[0] < bs * kv.stride[2] ||
        bt.rank != 2 || bt.shape[0] != q.shape[0] || bt.shape[1] < 1 ||
        bt.shape[1] > INT_MAX / bs || bt.stride[1] < 1 ||
        bt.stride[0] < bt.shape[1] * bt.stride[1] || len.rank != 1 || len.shape[0] != q.shape[0] ||
        len.stride[0] < 1 || o.rank != 3 || o.shape[0] != q.shape[0] || o.shape[1] != heads ||
        o.shape[2] != D || o.stride[2] != 1 || o.stride[1] < D || o.stride[0] < heads * o.stride[1])
        return RAD_E_SHAPE;
    /* A lane reads two nibble dwords and the chunk's high-pair dword relative to a token's row,
     * and the scales as halfwords: every row base dword aligned. A 388-byte row is 4-aligned, so
     * the page and slot pitches must be too. */
    if (((uintptr_t)kv.data & 3) || (kv.stride[2] & 3) || (kv.stride[0] & 3)) return RAD_E_STRIDE;
    /* The wave form's splits, as the int8 row's: enough waves to fill the card, bounded by the
     * shortest live history and by the scratch the builder lent. */
    const long jobs = q.shape[0] * heads;
    int splits = (int)std::min(16l, (256 + jobs - 1) / jobs);
    splits = (int)std::max(1l, std::min((long)splits, (bt.shape[1] * bs + 63) / 64));
    if (!a->scratch || ((uintptr_t)a->scratch & 3u) != 0 || a->scratch_bytes < kScratch) splits = 1;
    Meta m{ q.stride[0],  q.stride[1],     kv.stride[0],  kv.stride[2],
            bt.stride[0], bt.stride[1],    len.stride[0], o.stride[0],
            o.stride[1],  (int)q.shape[0], (int)heads,    (int)bt.shape[1],
            (int)bs,      (int)kv.shape[0], splits,       scale };
    const int rot = rad_kv_i4r_rot_mask();
    int rc = R4D_EMIT(stream, attend_i6r, dim3(m.rows, (m.heads + 3) / 4, m.splits), dim3(128), 0,
                      (const uint16_t*)q.data, (const uint8_t*)kv.data, (const int*)bt.data,
                      (const int*)len.data, (uint16_t*)o.data, (float*)a->scratch, m, rot);
    if (rc == RAD_OK && splits > 1) {
        const int hg = (m.heads + 3) / 4;
        rc = R4D_EMIT(stream, merge_i6r, dim3((unsigned)(m.rows * hg)), dim3(128), 0,
                      (const float*)a->scratch, (uint16_t*)o.data, m, rot, hg);
    }
    return rc;
}
