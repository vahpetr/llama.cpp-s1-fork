// docs/OPS.md's decomposed sampler chain, on the device. gen_sample_chain_f32 does temperature,
// softmax, top_k, top_p, min_p and the draw in one workgroup in vLLM's fixed order. This engine's
// chain is eleven ops composed per request (core/sample/sampler.h), with penalties, DRY, a grammar
// bitmask, locally-typical and XTC stages the fused kernel lacks, and stages a request may skip.
// Since fusion is a selection (spec §2.3), both exist: this unit runs a served request's sampler;
// gen_sample_chain_f32 serves the speculative-verify path and its three outputs.
//
// Every scalar is per row: `params` is an array of RadSampleParams, one row per sampled position,
// uploaded once a step. The struct is included from abi/rad_sample.h rather than restated, since it
// is a wire format between the core and this library.
//
// What is exact, and why. libref is the oracle (spec §17), and two samplers that disagree on one
// candidate's survival emit different tokens, which compounds:
//
//   * The top-k is exact, without ref's O(k*n_vocab) repeated-maximum scan: eight radix passes over
//     a monotone 32-bit key, four for the k-th largest logit and four over the token id to break a
//     tie at that logit by the lower id (ref's rule), then a bitonic sort of the k survivors, since
//     every later stage assumes descending order.
//
//   * The sequential stages stay sequential: `top_p` accumulates a cumulative probability in f32 in
//     candidate order and `sample_pick` walks an inverse CDF the same way. A parallel prefix sum
//     rounds differently and would flip a candidate near the cut. Both run on one thread over at
//     most a few thousand candidates.
//
//   * The draw is the specified one: splitmix64 over (seed * golden + pos), top 24 bits as a float
//     in [0,1), fixed by rad_sample.h so a host reference, the device and a rerun agree.
//
//   * expf / logf / fabsf are the accurate forms, not __expf, because ref uses libm.
//
// A dropped candidate is index -1, value -infinity, and the buffers never shrink. Kept candidates
// stay in place in descending order, so a later stage may stop at the first hole or skip it (these
// skip). `cand_val` carries logits, and each narrowing stage takes its own softmax over the live
// set, so the stages compose in any order.

#include "gen_common.h"
#include "gen_chain.h"

#include <cfloat>

// The params row is the engine's struct, included rather than redeclared: two declarations of one
// wire format drift silently (a sampler reading `top_p` out of `min_p` still produces text).
#include "rad_sample.h"

namespace {

constexpr uint32_t kWave    = 32;
constexpr uint32_t kThreads = 256;
constexpr uint32_t kWaves   = kThreads / kWave;

// The vocabulary scan gets its own width. Every kernel after `topk_kernel` reads a candidate set
// of a thousand or two words, where 256 threads is plenty; `topk_kernel` reads the whole row
// (124160 floats on this model). At 256 threads that took 117.6 us a step for 3.97 MB, 34 GB/s on
// a part that streams 620: one block per row is eight blocks on a 64-CU card, and two waves per
// SIMD cannot keep enough loads in flight. 1024 threads is eight waves per SIMD on the same grid.
//
// It changes no bit, a property of this kernel: the scan reduces with max over a packed (key, ~id)
// word and the select counts histogram bins, both associative. The narrowing stages are not:
// `sum_block` folds lds[0..kWaves) in wave order and a float sum is not associative, so widening
// them would move the last bits of top_p and min_p. Hence a second constant, not a larger
// kThreads. argmax_kernel uses the same width for the same reason.
constexpr uint32_t kArgmaxThreads = 1024;
constexpr uint32_t kTopkThreads = 1024;
constexpr uint32_t kTopkWaves   = kTopkThreads / kWave;

// The largest candidate width this unit sorts. The bitonic network runs in LDS over a power-of-two
// padding, so the bound is 4096 x 8 bytes = 32 KiB, half a workgroup's 64 KiB. The engine declares
// 1024 (core/sample/sampler.h sizes it from max_num_seqs); the shim refuses anything wider rather
// than truncating a set.
constexpr uint32_t kMaxCand = 4096;

// The vocabulary scans' float4 walk: thread t visits r4[t], r4[t + T], ... in that order, as the
// plain strided loop does, with four loads issued before the first of them is visited while the
// grid is a few rows. One float4 in flight a thread left a row scan at ~20 us a pass on one block
// (1 MB: ~50 GB/s), the cost of a one-row sample_topk (103 -> 83 us); with 32 and more rows the
// part is DRAM-bound and the deeper walk only adds traffic in flight (64 rows: 928 -> 1018 us), so
// those grids keep one. The visits, and so every count, sum and candidate, are the plain loop's.
template <class F>
__device__ __forceinline__ void scan_row4(const float4* __restrict__ r4, uint32_t n4, F&& f) {
    constexpr uint32_t T = kTopkThreads;
    uint32_t j = threadIdx.x;
    if (gridDim.x < 16) {                       // one block a row: gridDim.x is the row count
        for (; j + 3 * T < n4; j += 4 * T) {
            float4 v[4];
#pragma unroll
            for (uint32_t u = 0; u < 4; ++u) v[u] = r4[j + u * T];
#pragma unroll
            for (uint32_t u = 0; u < 4; ++u) f(v[u], j + u * T);
        }
    }
    for (; j < n4; j += T) f(r4[j], j);
}

// ---------------------------------------------------------------------------- the params row
// The engine's declaration; see the note at the include.
using SP = RadSampleParams;

enum {
    SP_GREEDY  = 1 << 0,
    SP_PENALTY = 1 << 1,
    SP_MASK    = 1 << 2,
    SP_XTC     = 1 << 3,
    SP_DRY     = 1 << 4,
    SP_LOGPROBS = 1 << 5
};

__device__ __forceinline__ uint64_t splitmix64(uint64_t z) {
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
__device__ __forceinline__ float uniform01(uint64_t seed, uint64_t pos) {
    const uint64_t z = splitmix64(seed * 0x9E3779B97F4A7C15ull + pos);
    return (float)(uint32_t)(z >> 40) * (1.0f / 16777216.0f);
}

// A float's order-preserving 32-bit key: flip the sign bit of a positive and every bit of a
// negative, so unsigned comparison matches float comparison. -infinity and NaN map to 0, so a
// dropped or NaN candidate sorts last and never beats a finite logit.
__device__ __forceinline__ uint32_t fkey(float f) {
    if (isnan(f)) return 0u;
    if (f == 0.0f) return 0x80000000u;
    const uint32_t u = __builtin_bit_cast(uint32_t, f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// The wave's largest (key, ~index), by an xor butterfly on gen_xor_lane's exchange. An integer max
// is order-independent.
__device__ __forceinline__ unsigned long long wave_max_u64(unsigned long long b) {
    unsigned long long o;
    o = gen_xor_lane_u64<16>(b); if (o > b) b = o;
    o = gen_xor_lane_u64<8>(b);  if (o > b) b = o;
    o = gen_xor_lane_u64<4>(b);  if (o > b) b = o;
    o = gen_xor_lane_u64<2>(b);  if (o > b) b = o;
    o = gen_xor_lane_u64<1>(b);  if (o > b) b = o;
    return b;
}

__device__ __forceinline__ float block_max(float v, float* lds) {
    v = gen_wave_max32(v);
    const uint32_t lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;
    if (lane == 0) lds[wave] = v;
    __syncthreads();
    float s = -INFINITY;
#pragma unroll
    for (uint32_t w = 0; w < kWaves; ++w) s = fmaxf(s, lds[w]);
    __syncthreads();
    return s;
}

// ---------------------------------------------------------------------------- sample_temp
// ref_sample_temp. temp <= 0 leaves the row alone: greedy is `sample_argmax`, and a temperature of
// zero silently meaning something else would make the chain unreadable.
template <class CH = GenUnchained>
__global__ __launch_bounds__(kThreads) void temp_kernel(
    float* __restrict__ lg, const SP* __restrict__ sp, uint32_t n_vocab, uint32_t lg_ld) {
    if constexpr (CH::on) gen_chain_wait();
    const uint32_t m = blockIdx.x;
    const float t = sp[m].temp;
    if (isfinite(t) && t > 0.0f && t != 1.0f) {
        const float inv = 1.0f / t;
        float* __restrict__ row = lg + (size_t)m * lg_ld;
        for (uint32_t i = threadIdx.x + blockIdx.y * kThreads; i < n_vocab; i += kThreads * gridDim.y)
            row[i] *= inv;
    }
    if constexpr (CH::on) gen_chain_done();
}

// ---------------------------------------------------------------------------- sample_mask
// ref_sample_mask. A set bit means allowed: the mask is the grammar's admissible set. Word w bit b
// covers token 32w + b, least significant first. `mask_row` is -1 for an unconstrained sequence,
// which is why the plane is shared and shorter than M.
__global__ __launch_bounds__(kThreads) void mask_kernel(
    float* __restrict__ lg, const SP* __restrict__ sp, const uint32_t* __restrict__ bm,
    uint32_t n_vocab, uint32_t lg_ld, uint32_t words, int32_t mask_rows) {
    const uint32_t m = blockIdx.x;
    const SP p = sp[m];
    if (!(p.flags & SP_MASK)) return;
    if (p.mask_row < 0 || p.mask_row >= mask_rows) return;
    float* __restrict__ row = lg + (size_t)m * lg_ld;
    const uint32_t* __restrict__ mrow = bm + (size_t)p.mask_row * words;
    for (uint32_t i = threadIdx.x + blockIdx.y * kThreads; i < n_vocab; i += kThreads * gridDim.y)
        if (!((mrow[i >> 5] >> (i & 31)) & 1u)) row[i] = -INFINITY;
}

// ---------------------------------------------------------------------------- sample_logit_bias
// Per-row single-token additive logit bias. Preserves non-finite entries (such as -inf masks).
__global__ __launch_bounds__(64) void logit_bias_kernel(
    float* __restrict__ lg, const int32_t* __restrict__ cols, const float* __restrict__ boosts,
    uint32_t M, uint32_t n_vocab, uint32_t lg_ld) {
    const uint32_t m = blockIdx.x * 64u + threadIdx.x;
    if (m >= M) return;
    const int32_t c = cols[m];
    const float   b = boosts[m];
    if (c < 0 || (uint32_t)c >= n_vocab || !isfinite(b) || b <= 0.0f) return;
    const size_t idx = (size_t)m * lg_ld + (size_t)c;
    const float  v   = lg[idx];
    if (isfinite(v)) lg[idx] = v + b;
}

// ---------------------------------------------------------------------------- sample_penalties
// ref_sample_penalties, in llama.cpp's order:
//
//     repetition   logit = logit > 0 ? logit / rep : logit * rep    (once per DISTINCT token)
//     frequency    logit -= count * freq
//     presence     logit -= pres                                     (once per distinct token)
//
// The repetition penalty is multiplicative and sign-dependent: dividing a negative logit would make
// it larger.
//
// Parallel over the history and still race-free: only the first occurrence of a token updates it,
// so each distinct token has exactly one writing thread (the same `first` test ref needs anyway).
//
// History ids are global and the row is this rank's shard: a token's column is its id minus
// `voff`, and a token outside the shard is another rank's to penalise.

// The window both history stages read, ref's hist_window: the row's own span of the plane, clamped,
// then its last `last_n` tokens. last_n 0 disables the stage for the row (false); negative keeps
// the whole span.
__device__ __forceinline__ bool hist_window(const SP& p, int32_t last_n, uint32_t hmax,
                                            int32_t* ho_out, int32_t* hl_out) {
    if (last_n == 0) return false;
    int32_t hl = p.hist_len;
    int32_t ho = p.hist_off < 0 ? 0 : p.hist_off;
    if (ho > (int32_t)hmax) ho = (int32_t)hmax;
    if (hl > (int32_t)hmax - ho) hl = (int32_t)hmax - ho;
    if (last_n > 0 && hl > last_n) {
        ho += hl - last_n;
        hl = last_n;
    }
    *ho_out = ho;
    *hl_out = hl;
    return hl > 0;
}

__global__ __launch_bounds__(kThreads) void penalties_kernel(
    float* __restrict__ lg, const SP* __restrict__ sp, const int32_t* __restrict__ hist,
    uint32_t n_vocab, uint32_t lg_ld, uint32_t hmax, int32_t voff) {
    const uint32_t m = blockIdx.x;
    const SP p = sp[m];
    if (!(p.flags & SP_PENALTY)) return;
    const float rep = p.rep_penalty, freq = p.freq_penalty, pres = p.pres_penalty;
    if (rep == 1.0f && freq == 0.0f && pres == 0.0f) return;

    int32_t ho = 0, hl = 0;
    if (!hist_window(p, p.penalty_last_n, hmax, &ho, &hl)) return;

    const int32_t* __restrict__ h = hist + (size_t)m * hmax + ho;
    float* __restrict__ row = lg + (size_t)m * lg_ld;

    for (int32_t i = (int32_t)threadIdx.x; i < hl; i += (int32_t)kThreads) {
        const int32_t tok = h[i];
        const int64_t col = (int64_t)tok - voff;
        if (tok < 0 || col < 0 || col >= (int64_t)n_vocab) continue;
        bool  first = true;
        int32_t count = 0;
        for (int32_t j = 0; j < hl; ++j) {
            if (h[j] != tok) continue;
            if (j < i) { first = false; break; }
            ++count;
        }
        if (!first) continue;
        float v = row[col];
        if (rep > 0.0f && rep != 1.0f) v = v > 0.0f ? v / rep : v * rep;
        v -= (float)count * freq;
        v -= pres;
        row[col] = v;
    }
}

// ---------------------------------------------------------------------------- sample_dry
// ref_sample_dry, which is llama.cpp's DRY: every token that would extend a suffix of the window
// that occurred before is penalised once, by multiplier * base^(L - allowed) for the longest repeat
// L it would extend, with repeats capped at the row's dry_rep_limit; a position the optional `brk`
// plane marks (a sequence breaker) is never penalised.
//
// One block per row, two phases, no atomics. Phase one is parallel over earlier positions j: each
// thread measures how long a suffix of the window also ends at j and stores it in LDS (zero where
// the continuation after j is exempt or another rank's). Phase two picks, for each continuation
// token, one representative position (its longest repeat, earliest on a tie), and only that thread
// writes the token's logit. One writer and one subtraction per token is llama.cpp's rule and makes
// the result independent of thread order; a per-position or atomic sum would give neither.
//
// The cost is quadratic only for a genuinely repetitive history: phase one's match loop exits at
// the first mismatch, and phase two only scans for positions that already qualify. The penalty is
// formed by repeated multiplication stopping short of overflow, as ref forms it, so the two agree
// to the bit.
__device__ __forceinline__ float dry_penalty(float multiplier, float base, int32_t e) {
    float pen = multiplier;
    if (base == 1.0f) return pen;
    const float lim = FLT_MAX / base;
    for (int32_t i = 0; i < e; ++i) {
        if (pen > lim) break;
        pen *= base;
    }
    return pen;
}

__global__ __launch_bounds__(kThreads) void dry_kernel(
    float* __restrict__ lg, const SP* __restrict__ sp, const int32_t* __restrict__ hist,
    const uint8_t* __restrict__ brk, uint32_t n_vocab, uint32_t lg_ld, uint32_t hmax,
    int32_t voff) {
    extern __shared__ uint16_t len[];
    const uint32_t m = blockIdx.x;
    const SP p = sp[m];
    // Every test below reads only the row's params, so the whole block leaves together.
    if (!(p.flags & SP_DRY) || !(p.dry_multiplier > 0.0f)) return;
    const int32_t allowed = p.dry_allowed_length > 0 ? p.dry_allowed_length : 2;

    int32_t ho = 0, hl = 0;
    if (!hist_window(p, p.dry_penalty_last_n, hmax, &ho, &hl)) return;
    if (hl <= allowed) return;
    const int32_t cap = p.dry_rep_limit > 0 && p.dry_rep_limit < hl ? p.dry_rep_limit : hl;
    if (cap < allowed) return;

    const int32_t* __restrict__ h = hist + (size_t)m * hmax + ho;
    const uint8_t* __restrict__ f = brk ? brk + (size_t)m * hmax + ho : nullptr;
    float* __restrict__ row = lg + (size_t)m * lg_ld;

    for (int32_t j = (int32_t)threadIdx.x; j + 1 < hl; j += (int32_t)kThreads) {
        const int32_t lim = j + 1 < cap ? j + 1 : cap;
        int32_t n = 0;
        while (n < lim && h[j - n] == h[hl - 1 - n]) ++n;
        const int64_t col = (int64_t)h[j + 1] - voff;
        const bool skip = (f && f[j + 1]) || h[j + 1] < 0 || col < 0 || col >= (int64_t)n_vocab;
        len[j] = skip ? (uint16_t)0 : (uint16_t)n;
    }
    __syncthreads();

    const float base = p.dry_base > 0.0f ? p.dry_base : 1.75f;
    for (int32_t j = (int32_t)threadIdx.x; j + 1 < hl; j += (int32_t)kThreads) {
        const int32_t n = len[j];
        if (n < allowed) continue;
        const int32_t next = h[j + 1];
        bool rep = true;
        for (int32_t j2 = 0; j2 + 1 < hl; ++j2) {
            if (j2 == j || h[j2 + 1] != next) continue;
            const int32_t n2 = len[j2];
            if (n2 > n || (n2 == n && j2 < j)) { rep = false; break; }
        }
        if (!rep) continue;
        const int64_t col = (int64_t)next - voff;
        row[col] -= dry_penalty(p.dry_multiplier, base, n - allowed);
    }
}

// ---------------------------------------------------------------------------- sample_argmax
// ref_sample_argmax. Greedy, ties to the lower token id (the top-k selection's rule, so a greedy
// step and a top-1 step agree). Packing (key, ~id) into one 64-bit word makes that tie rule a plain
// unsigned max.
//
// One workgroup per row, so the row is read wide. A greedy step samples one row, so the grid is one
// workgroup regardless. At a 248320-entry vocabulary (993 KB), 256 threads of scalar loads took
// 170 us (5.8 GB/s, too few loads in flight); 4x the threads with float4 loads take 15.5 us.
//
// Splitting the row across workgroups is faster (7.3 us over 128 partials) but needs an ABI scratch
// plane and a second launch, and the per-dispatch floor of ~4.5 us brings it to ~12 us, not worth
// an extra operand.
//
// The vector path needs the row aligned (base and pitch together); the launcher chooses `VEC`, and
// the scalar body is the fallback.
template <uint32_t TH, bool VEC>
__global__ __launch_bounds__(TH) void argmax_kernel(
    const float* __restrict__ lg, int32_t* __restrict__ tok, uint32_t n_vocab, uint32_t lg_ld) {
    __shared__ unsigned long long lds[TH / kWave];
    const uint32_t m = blockIdx.x;
    const float* __restrict__ row = lg + (size_t)m * lg_ld;

    unsigned long long best = 0;
    if (VEC) {
        const uint32_t  n4 = n_vocab >> 2;
        const float4* __restrict__ r4 = (const float4*)row;
        for (uint32_t j = threadIdx.x; j < n4; j += TH) {
            const float4   v = r4[j];
            const uint32_t i = j << 2;
            unsigned long long e;
            e = ((unsigned long long)fkey(v.x) << 32) | (unsigned long long)(~(i + 0u));
            if (e > best) best = e;
            e = ((unsigned long long)fkey(v.y) << 32) | (unsigned long long)(~(i + 1u));
            if (e > best) best = e;
            e = ((unsigned long long)fkey(v.z) << 32) | (unsigned long long)(~(i + 2u));
            if (e > best) best = e;
            e = ((unsigned long long)fkey(v.w) << 32) | (unsigned long long)(~(i + 3u));
            if (e > best) best = e;
        }
        /* The up to 3 entries left when the vocabulary is not a multiple of four. */
        for (uint32_t i = (n4 << 2) + threadIdx.x; i < n_vocab; i += TH) {
            const unsigned long long e =
                ((unsigned long long)fkey(row[i]) << 32) | (unsigned long long)(~i);
            if (e > best) best = e;
        }
    } else {
        for (uint32_t i = threadIdx.x; i < n_vocab; i += TH) {
            const unsigned long long e =
                ((unsigned long long)fkey(row[i]) << 32) | (unsigned long long)(~i);
            if (e > best) best = e;
        }
    }
    best = wave_max_u64(best);
    const uint32_t lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;
    if (lane == 0) lds[wave] = best;
    __syncthreads();
    if (threadIdx.x != 0) return;
    for (uint32_t w = 1; w < TH / kWave; ++w) if (lds[w] > lds[0]) lds[0] = lds[w];
    tok[m] = (int32_t)(~(uint32_t)(lds[0] & 0xffffffffull));
}

// ---------------------------------------------------------------------------- sample_topk
//
// The radix select: four passes over the row, most significant byte first, narrowing a prefix of
// the monotone key until the k-th largest is pinned exactly. `remaining` is how many of the k are
// still owed once every strictly larger prefix is counted; at the end it is how many elements equal
// to the threshold belong in the set.
//
// Only when the tie group is larger than what is owed, four more passes over the token id within
// that group find which of them: the lowest ids, ref's rule. Ids are unique, so `idx <= I` takes
// exactly the right number.
//
// DESC selects on the logit key and walks the bins from 255 down; ASC selects on the token id and
// walks from 0 up. `gate` is the tie group the ASC pass is restricted to (only elements whose key
// equals it count); the DESC pass ignores it and sees the whole row.
//
// Loads are float4 where the shape allows (as in the top-1 path below), since bytes per load
// instruction set the pass's speed. The digit comes from a scan rather than one thread walking 256
// bins while 1023 wait: the bins' running sums in the walk's direction (suffix for DESC, prefix for
// ASC) are a DPP scan per wave plus one add across the eight waves, and the chosen bin is the one
// whose running sum first reaches `remaining` (exactly one, as the sums are monotone), with `cum`
// the sum before it. A walk that never stops ends on the last bin with every bin counted, and so
// does this. Counts are integers, so the digit and `cum` match the walk. `scan` holds 256 words and
// `wt` eight.
template <bool DESC>
__device__ uint32_t radix_select(const float* __restrict__ row, uint32_t n, uint32_t gate,
                                 uint32_t rank, uint32_t* hist, uint32_t* scan, uint32_t* wt,
                                 uint32_t* remaining_out, uint32_t* tie_out) {
    const uint32_t t = threadIdx.x;
    const int      lane = (int)(t & (kWave - 1)), wave = (int)(t / kWave);
    const bool     v4 = ((uintptr_t)row & 15u) == 0 && (n & 3u) == 0;
    uint32_t prefix = 0, mask = 0, remaining = rank;
    /* One histogram a wave, reduced into `hist` after the count: a single shared
     * histogram makes every element's atomic queue on a few hot bins (the keys are
     * concentrated), which is most of this kernel's time over a vocabulary row. The
     * counts are integers, so the reduced histogram is the same one. */
    __shared__ uint32_t phist[8][256];
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (uint32_t b = t; b < 8 * 256; b += kTopkThreads) ((uint32_t*)phist)[b] = 0;
        __syncthreads();
        auto count = [&](uint32_t key, uint32_t i) {
            if (!DESC && key != gate) return;
            const uint32_t v = DESC ? key : i;
            if ((v & mask) != prefix) return;
            atomicAdd(&phist[wave >> 2][(v >> shift) & 0xffu], 1u);
        };
        if (v4) {
            scan_row4((const float4*)row, n >> 2, [&](const float4 f, uint32_t j) {
                count(fkey(f.x), 4 * j);
                count(fkey(f.y), 4 * j + 1);
                count(fkey(f.z), 4 * j + 2);
                count(fkey(f.w), 4 * j + 3);
            });
        } else {
            for (uint32_t i = t; i < n; i += kTopkThreads) count(fkey(row[i]), i);
        }
        __syncthreads();
        if (t < 256) {
            uint32_t s = 0;
#pragma unroll
            for (uint32_t w = 0; w < 8; ++w) s += phist[w][t];
            hist[t] = s;
        }
        __syncthreads();
        uint32_t x = 0;
        if (t < 256) {
            x = DESC ? gen_wave_suffix_u32(hist[t], lane) : gen_wave_prefix_u32(hist[t], lane);
            if (lane == (DESC ? 0 : kWave - 1)) wt[wave] = x;
        }
        __syncthreads();
        if (t < 256) {
            uint32_t add = 0;
            if (DESC) for (int w = wave + 1; w < 256 / (int)kWave; ++w) add += wt[w];
            else      for (int w = 0; w < wave; ++w) add += wt[w];
            scan[t] = x + add;
        }
        __syncthreads();
        if (t < 256) {
            const uint32_t before = DESC ? (t < 255 ? scan[t + 1] : 0u) : (t > 0 ? scan[t - 1] : 0u);
            if (scan[t] >= remaining && before < remaining) { hist[256] = t; hist[257] = before; }
        }
        if (t == 0) {
            const uint32_t total = DESC ? scan[0] : scan[255];
            if (total < remaining) { hist[256] = DESC ? 0u : 255u; hist[257] = total; }
        }
        __syncthreads();
        const uint32_t b = hist[256], cum = hist[257];
        if (tie_out) *tie_out = hist[b];
        remaining -= cum;
        prefix |= b << shift;
        mask |= 0xffu << shift;
        __syncthreads();
    }
    *remaining_out = remaining;
    return prefix;
}

__device__ __forceinline__ void bitonic_sort_desc(unsigned long long* cand, uint32_t sn,
                                                  uint32_t first = 2u) {
    for (uint32_t sz = first; sz <= sn; sz <<= 1) {
        for (uint32_t st = sz >> 1; st > 0; st >>= 1) {
            for (uint32_t t = threadIdx.x; t < sn; t += kTopkThreads) {
                const uint32_t partner = t ^ st;
                if (partner <= t) continue;
                const bool up = (t & sz) == 0;                 // `up` here means DESCENDING
                const unsigned long long a = cand[t], b = cand[partner];
                if (up ? (a < b) : (a > b)) { cand[t] = b; cand[partner] = a; }
            }
            __syncthreads();
        }
    }
}

__device__ __forceinline__ uint32_t radix_topk_sort(
    const float* __restrict__ row, uint32_t n_vocab, uint32_t k, uint32_t cap,
    unsigned long long* cand, uint32_t* hist, uint32_t* scan, uint32_t* wt, uint32_t* fill) {
    uint32_t n_eq = 0, dummy = 0, n_tie = 0;
    const uint32_t T = radix_select<true>(row, n_vocab, 0, k, hist, scan, wt, &n_eq, &n_tie);
    const uint32_t idx_cut = (n_tie == n_eq)
                                 ? 0xffffffffu
                                 : radix_select<false>(row, n_vocab, T, n_eq, hist, scan, wt,
                                                       &dummy, &n_tie);
    if (threadIdx.x == 0) *fill = 0;
    __syncthreads();
    auto collect = [&](float f, uint32_t i) {
        const uint32_t key = fkey(f);
        if (!(key > T || (key == T && i <= idx_cut))) return;
        const uint32_t slot = atomicAdd(fill, 1u);
        if (slot < cap) cand[slot] = ((unsigned long long)key << 32) | (unsigned long long)(~i);
    };
    if (((uintptr_t)row & 15u) == 0 && (n_vocab & 3u) == 0) {
        scan_row4((const float4*)row, n_vocab >> 2, [&](const float4 f, uint32_t j) {
            collect(f.x, 4 * j);
            collect(f.y, 4 * j + 1);
            collect(f.z, 4 * j + 2);
            collect(f.w, 4 * j + 3);
        });
    } else {
        for (uint32_t i = threadIdx.x; i < n_vocab; i += kTopkThreads) collect(row[i], i);
    }
    __syncthreads();
    const uint32_t got = *fill < cap ? *fill : cap;
    uint32_t sn = 1;
    while (sn < got) sn <<= 1;
    for (uint32_t i = got + threadIdx.x; i < sn; i += kTopkThreads) cand[i] = 0;
    __syncthreads();
    bitonic_sort_desc(cand, sn);
    return got;
}

template <class CH = GenUnchained>
__global__ __launch_bounds__(kTopkThreads) void topk_kernel(
    const float* __restrict__ lg, const SP* __restrict__ sp,
    int32_t* __restrict__ ci, float* __restrict__ cv, uint32_t* __restrict__ pr,
    uint32_t n_vocab, uint32_t n_cand, uint32_t lg_ld, uint32_t ci_ld, uint32_t cv_ld,
    uint32_t pr_ld, int32_t vocab_off, uint32_t pad) {
    if constexpr (CH::on) gen_chain_wait();
    extern __shared__ unsigned long long shared_cand[];
    __shared__ uint32_t hist[258];
    __shared__ uint32_t scan[256], wt[256 / kWave];
    __shared__ uint32_t fill;
    __shared__ unsigned long long lds[kTopkWaves];

    const uint32_t m = blockIdx.x;
    const float* __restrict__ row = lg + (size_t)m * lg_ld;
    int32_t* __restrict__ oi = ci + (size_t)m * ci_ld;
    float*   __restrict__ ov = cv + (size_t)m * cv_ld;

    if (sp[m].flags & SP_GREEDY) {
        uint32_t* __restrict__ gp = pr ? pr + (size_t)m * pr_ld : nullptr;
        for (uint32_t r = threadIdx.x; r < n_cand; r += kTopkThreads) {
            oi[r] = -1;
            ov[r] = -INFINITY;
            if (gp) {
                gp[2 * r]     = 0xffffffffu;
                gp[2 * r + 1] = __builtin_bit_cast(uint32_t, -INFINITY);
            }
        }
        if constexpr (CH::on) gen_chain_done();
        return;
    }

    uint32_t k = (uint32_t)(sp[m].top_k > 0 ? sp[m].top_k : (int32_t)n_cand);
    if (k > n_cand) k = n_cand;
    if (k > n_vocab) k = n_vocab;

    uint32_t got;
    if (k == 1) {
        unsigned long long best = 0;
        const bool v4 = ((uintptr_t)row & 15u) == 0 && (n_vocab & 3u) == 0;
        if (v4) {
            scan_row4((const float4*)row, n_vocab >> 2, [&](const float4 f, uint32_t j) {
                const uint32_t i0 = j << 2;
                const float fs[4] = { f.x, f.y, f.z, f.w };
#pragma unroll
                for (uint32_t c = 0; c < 4; ++c) {
                    const unsigned long long e = ((unsigned long long)fkey(fs[c]) << 32) |
                                                 (unsigned long long)(~(i0 + c));
                    if (e > best) best = e;
                }
            });
        } else {
            for (uint32_t i = threadIdx.x; i < n_vocab; i += kTopkThreads) {
                const unsigned long long e =
                    ((unsigned long long)fkey(row[i]) << 32) | (unsigned long long)(~i);
                if (e > best) best = e;
            }
        }
        best = wave_max_u64(best);
        const uint32_t lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;
        if (lane == 0) lds[wave] = best;
        __syncthreads();
        if (threadIdx.x == 0) {
            for (uint32_t w = 1; w < kTopkWaves; ++w) if (lds[w] > lds[0]) lds[0] = lds[w];
            shared_cand[0] = lds[0];
        }
        __syncthreads();
        got = 1;
    } else {
        got = radix_topk_sort(row, n_vocab, k, kMaxCand, shared_cand, hist, scan, wt, &fill);
    }
    (void)pad;

    uint32_t* __restrict__ op = pr ? pr + (size_t)m * pr_ld : nullptr;
    for (uint32_t r = threadIdx.x; r < n_cand; r += kTopkThreads) {
        const bool live = r < got && r < k;
        const unsigned long long e = live ? shared_cand[r] : 0ull;
        const uint32_t loc = (uint32_t)(~(uint32_t)(e & 0xffffffffull));
        const float    val = live ? row[loc] : -INFINITY;
        oi[r] = live ? (int32_t)loc : -1;
        ov[r] = val;
        if (op) {
            op[2 * r]     = live ? (uint32_t)((int32_t)loc + vocab_off) : 0xffffffffu;
            op[2 * r + 1] = __builtin_bit_cast(uint32_t, val);
        }
    }
    if constexpr (CH::on) gen_chain_done();
}

// ---------------------------------------------------------------------------- sample_logprobs
constexpr uint32_t kMaxLogprobs = 64;

__global__ __launch_bounds__(kTopkThreads) void logprobs_kernel(
    const float* __restrict__ lg, const SP* __restrict__ sp, float* __restrict__ st,
    uint32_t n_vocab, uint32_t k, uint32_t lg_ld, uint32_t st_ld, int32_t vocab_off) {
    __shared__ unsigned long long cand[kMaxLogprobs];
    __shared__ uint32_t hist[258];
    __shared__ uint32_t scan[256], wt[256 / kWave];
    __shared__ uint32_t fill;
    __shared__ float red[kTopkWaves];

    const uint32_t m = blockIdx.x;
    if (sp && !(sp[m].flags & SP_LOGPROBS)) return;   /* no params: every row */
    const float* __restrict__ row = lg + (size_t)m * lg_ld;
    float* __restrict__ out = st + (size_t)m * st_ld;
    const uint32_t kk = k < n_vocab ? k : n_vocab;

    const uint32_t got_raw = radix_topk_sort(row, n_vocab, kk, kMaxLogprobs, cand, hist, scan, wt,
                                             &fill);
    const uint32_t got = got_raw < kk ? got_raw : kk;

    const float mx = got ? row[~(uint32_t)(cand[0] & 0xffffffffull)] : -INFINITY;
    auto exp_w = [mx](float v) -> float {
        if (isinf(mx)) return (mx > 0.0f && v == mx) ? 1.0f : 0.0f;
        return expf(v - mx);
    };
    const bool v4 = ((uintptr_t)row & 15u) == 0 && (n_vocab & 3u) == 0;
    float s = 0.0f;
    if (v4) {
        scan_row4((const float4*)row, n_vocab >> 2, [&](const float4 f, uint32_t) {
            s += exp_w(f.x) + exp_w(f.y) + exp_w(f.z) + exp_w(f.w);
        });
    } else {
        for (uint32_t i = threadIdx.x; i < n_vocab; i += kTopkThreads) s += exp_w(row[i]);
    }
    s = gen_wave_sum32(s);
    const uint32_t lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;
    if (lane == 0) red[wave] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        float sum = 0.0f;
        for (uint32_t w = 0; w < kTopkWaves; ++w) sum += red[w];
        out[0] = mx;
        out[1] = sum;
    }
    for (uint32_t r = threadIdx.x; r < k; r += kTopkThreads) {
        const bool live = r < got;
        const uint32_t loc = live ? ~(uint32_t)(cand[r] & 0xffffffffull) : 0u;
        out[2 + 2 * r] = live ? (float)((int32_t)loc + vocab_off) : -1.0f;
        out[3 + 2 * r] = live ? row[loc] : -INFINITY;
    }
}

// ---------------------------------------------------------------------------- the narrowing stages
//
// All four read a fixed-width candidate set in place: index -1 and value -infinity mark a hole, and
// the live set keeps its descending order. n_cand is a thousand or two, so one block per row with a
// couple of block reductions is the whole cost.

enum { NR_TOPP = 0, NR_MINP, NR_TYPICAL, NR_XTC };

__global__ __launch_bounds__(kThreads) void narrow_kernel(
    int32_t* __restrict__ ci, float* __restrict__ cv, const SP* __restrict__ sp,
    uint32_t n_cand, uint32_t ci_ld, uint32_t cv_ld, int which) {
    __shared__ float red[kWaves];
    __shared__ float sh_mx, sh_inv, sh_H;
    __shared__ int   sh_cut_bits, sh_have_cut, sh_last, sh_above;

    const uint32_t m = blockIdx.x;
    const SP p = sp[m];
    // A greedy row has no candidates to narrow; the whole block leaves together.
    if (p.flags & SP_GREEDY) return;
    int32_t* __restrict__ oi = ci + (size_t)m * ci_ld;
    float*   __restrict__ ov = cv + (size_t)m * cv_ld;

    float mx = -INFINITY;
    for (uint32_t i = threadIdx.x; i < n_cand; i += kThreads)
        if (oi[i] >= 0) mx = fmaxf(mx, ov[i]);
    mx = block_max(mx, red);
    if (mx == -INFINITY) return;
    if (threadIdx.x == 0) sh_mx = mx;
    __syncthreads();

    if (which == NR_MINP) {
        // Keep everything within a factor min_p of the most likely candidate. Comparing
        // exp(v - max) against p is the same test as prob >= p * max_prob without the normaliser:
        // one pass and one rounding fewer.
        if (!(p.min_p > 0.0f)) return;
        for (uint32_t i = threadIdx.x; i < n_cand; i += kThreads) {
            if (oi[i] < 0) continue;
            const float v = ov[i];
            if (v == mx) continue;                       // the max always survives
            if (expf(v - mx) < p.min_p) { oi[i] = -1; ov[i] = -INFINITY; }
        }
        return;
    }

    // The other three need the normalised probabilities. Sum in candidate order (like libref) so
    // the normaliser matches bit for bit and boundary cuts in top_p / typical / xtc cannot flip
    // from parallel reduction rounding (issue #795).
    extern __shared__ float sh_qd[];
    const bool staged = n_cand <= kMaxCand;
    if (staged) {
        for (uint32_t i = threadIdx.x; i < n_cand; i += kThreads) {
            const float e = oi[i] >= 0 ? expf(ov[i] - mx) : -1.0f;
            sh_qd[i] = (e >= 0.0f) ? e : -1.0f;
        }
        __syncthreads();
    }
    if (staged && threadIdx.x < kWave) {
        const uint32_t lane = threadIdx.x;
        float sum = 0.0f;
        for (uint32_t i0 = 0; i0 < n_cand; i0 += kWave) {
            const float mine = i0 + lane < n_cand ? sh_qd[i0 + lane] : -1.0f;
#pragma unroll
            for (uint32_t j = 0; j < kWave; ++j) {
                const float e = __int_as_float(__shfl(__float_as_int(mine), (int)j, 32));
                if (e >= 0.0f) sum += e;
            }
        }
        if (lane == 0) sh_inv = sum > 0.0f ? 1.0f / sum : 0.0f;
    } else if (!staged && threadIdx.x == 0) {
        float sum = 0.0f;
        for (uint32_t i = 0; i < n_cand; ++i)
            if (oi[i] >= 0) {
                const float e = expf(ov[i] - mx);
                if (e >= 0.0f) sum += e;
            }
        sh_inv = sum > 0.0f ? 1.0f / sum : 0.0f;
    }
    __syncthreads();
    const float inv = sh_inv;

    if (which == NR_TOPP) {
        // One thread finds the cut: the shortest prefix whose cumulative probability reaches
        // top_p, accumulated in f32 in candidate order, as ref does; a parallel prefix sum would
        // round differently at the boundary.
        //
        // Only the cut is serial; the whole block removes the candidates past it. Walking them on
        // one thread costs a dependent global load each (~50 us a row at 1024 candidates), on
        // every step of a greedy request over a split vocabulary, whose top-1 row reaches any top_p
        // at its first candidate.
        if (!(p.top_p < 1.0f) || !(p.top_p > 0.0f)) return;
        __shared__ uint32_t sh_cut;
        /* The walk's operands are already in sh_qd: each live candidate's expf(v - mx), -1 for a
         * hole. The adds are the walk's, in its order, as separate multiply and add (-ffp-contract=off). */
        if (staged && threadIdx.x < kWave) {
            /* Wave 0 fetches 32 operands a load, one a lane, and the walk reads them back lane by
             * lane in candidate order: its arithmetic is uniform, so it runs on the scalar unit. */
            const uint32_t lane = threadIdx.x;
            float cum = 0.0f;
            uint32_t cut = n_cand;
            bool done = false;
            for (uint32_t i0 = 0; i0 < n_cand && !done; i0 += kWave) {
                const float mine = i0 + lane < n_cand ? sh_qd[i0 + lane] : -1.0f;
#pragma unroll
                for (uint32_t j = 0; j < kWave; ++j) {
                    const float e = __int_as_float(__shfl(__float_as_int(mine), (int)j, 32));
                    if (done || !(e >= 0.0f)) continue;
                    cum += e * inv;
                    if (cum >= p.top_p) { cut = i0 + j + 1; done = true; }   // keep at least one
                }
            }
            if (lane == 0) sh_cut = cut;
        } else if (!staged && threadIdx.x == 0) {
            float cum = 0.0f;
            uint32_t cut = n_cand;
            for (uint32_t i = 0; i < n_cand; ++i) {
                if (oi[i] < 0) continue;
                const float e = expf(ov[i] - mx);
                if (!(e >= 0.0f)) continue;
                cum += e * inv;
                if (cum >= p.top_p) { cut = i + 1; break; }   // always keep at least one
            }
            sh_cut = cut;
        }
        __syncthreads();
        for (uint32_t i = sh_cut + threadIdx.x; i < n_cand; i += kThreads)
            if (oi[i] >= 0) { oi[i] = -1; ov[i] = -INFINITY; }
        return;
    }

    if (which == NR_TYPICAL) {
        // Locally typical: keep the candidates whose surprisal is closest to the entropy until
        // their mass reaches typical_p. Not a prefix (candidates are ordered by probability, this
        // by |surprisal - H|), so it is a threshold on the distance with ties kept, which can
        // overshoot p slightly, rather than an order that depends on the candidate index.
        if (!(p.typical_p < 1.0f) || !(p.typical_p > 0.0f)) return;
        /* Stage q and log(q) once (n_cand expf/logf pairs), then sum H in candidate order (like
         * libref) so the entropy matches bit for bit, then turn sh_d into |(-log(q)) - H|. */
        float* const sh_q = sh_qd;
        float* const sh_d = sh_qd + n_cand;
        if (staged) {
            for (uint32_t i = threadIdx.x; i < n_cand; i += kThreads) {
                const float e = sh_q[i];
                const float q = e >= 0.0f ? e * inv : 0.0f;
                sh_q[i] = q;
                sh_d[i] = q > 0.0f ? logf(q) : 0.0f;
            }
            __syncthreads();
            if (threadIdx.x < kWave) {
                const uint32_t lane = threadIdx.x;
                float H = 0.0f;
                for (uint32_t i0 = 0; i0 < n_cand; i0 += kWave) {
                    const float mq = i0 + lane < n_cand ? sh_q[i0 + lane] : 0.0f;
                    const float ml = i0 + lane < n_cand ? sh_d[i0 + lane] : 0.0f;
#pragma unroll
                    for (uint32_t j = 0; j < kWave; ++j) {
                        const float q = __int_as_float(__shfl(__float_as_int(mq), (int)j, 32));
                        const float lq = __int_as_float(__shfl(__float_as_int(ml), (int)j, 32));
                        if (q > 0.0f) H -= q * lq;
                    }
                }
                if (lane == 0) {
                    sh_H = H;
                    /* A non-negative float's bit pattern orders like the float, so the minimum can be an
                     * integer atomicMin. */
                    sh_cut_bits = __float_as_int(INFINITY);
                    sh_have_cut = 0;
                }
            }
            __syncthreads();
            for (uint32_t i = threadIdx.x; i < n_cand; i += kThreads)
                sh_d[i] = sh_q[i] > 0.0f ? fabsf(-sh_d[i] - sh_H) : INFINITY;
            __syncthreads();
        } else {
            if (threadIdx.x == 0) {
                float H = 0.0f;
                for (uint32_t i = 0; i < n_cand; ++i) {
                    if (oi[i] < 0) continue;
                    const float q = expf(ov[i] - sh_mx) * inv;
                    if (q > 0.0f) H -= q * logf(q);
                }
                sh_H = H;
                sh_cut_bits = __float_as_int(INFINITY);
                sh_have_cut = 0;
            }
            __syncthreads();
        }

        // The smallest distance threshold whose mass reaches p, over the distances that occur.
        // Quadratic in n_cand, parallel over the outer index; the reduction is a minimum, so it is
        // order-independent.
        float local_cut = INFINITY;
        bool  local_have = false;
        for (uint32_t c = threadIdx.x; c < n_cand; c += kThreads) {
            float qc, dc;
            if (staged) {
                qc = sh_q[c];
                dc = sh_d[c];
            } else {
                if (oi[c] < 0) continue;
                qc = expf(ov[c] - sh_mx) * inv;
                dc = (qc > 0.0f) ? fabsf(-logf(qc) - sh_H) : INFINITY;
            }
            if (!(qc > 0.0f)) continue;
            float mass = 0.0f;
            if (staged) {
                /* The adds stay in candidate order (the cut is defined by that sum);
                 * wider shared loads only fetch further ahead of them. n_cand is a
                 * multiple of four wherever the candidates come from a top-k, and the
                 * scalar tail covers the rest. */
                uint32_t i = 0;
                if ((n_cand & 3u) == 0) {
                    const float4* q4 = (const float4*)sh_q;
                    const float4* d4 = (const float4*)sh_d;
                    for (; i + 4 <= n_cand; i += 4) {
                        const float4 qv = q4[i >> 2], dv = d4[i >> 2];
                        if (qv.x > 0.0f && dv.x <= dc) mass += qv.x;
                        if (qv.y > 0.0f && dv.y <= dc) mass += qv.y;
                        if (qv.z > 0.0f && dv.z <= dc) mass += qv.z;
                        if (qv.w > 0.0f && dv.w <= dc) mass += qv.w;
                    }
                }
                for (; i < n_cand; ++i) {
                    const float q = sh_q[i];
                    if (q > 0.0f && sh_d[i] <= dc) mass += q;
                }
            } else {
                for (uint32_t i = 0; i < n_cand; ++i) {
                    if (oi[i] < 0) continue;
                    const float q = expf(ov[i] - sh_mx) * inv;
                    if (!(q > 0.0f)) continue;
                    if (fabsf(-logf(q) - sh_H) <= dc) mass += q;
                }
            }
            if (mass >= p.typical_p && dc < local_cut) { local_cut = dc; local_have = true; }
        }
        if (local_have) {
            atomicMin(&sh_cut_bits, __float_as_int(local_cut));
            atomicOr(&sh_have_cut, 1);
        }
        __syncthreads();
        if (!sh_have_cut) return;
        const float cut = __int_as_float(sh_cut_bits);
        for (uint32_t i = threadIdx.x; i < n_cand; i += kThreads) {
            if (oi[i] < 0) continue;
            if (staged) {
                if (!(sh_q[i] > 0.0f) || sh_d[i] > cut) { oi[i] = -1; ov[i] = -INFINITY; }
            } else {
                const float q = expf(ov[i] - sh_mx) * inv;
                if (!(q > 0.0f) || fabsf(-logf(q) - sh_H) > cut) { oi[i] = -1; ov[i] = -INFINITY; }
            }
        }
        return;
    }

    // XTC ("exclude top choices"): with probability xtc_probability, drop every candidate at or
    // above xtc_threshold except the least likely of them, removing the obvious continuations. The
    // draw comes from the row's own stream, so it reproduces.
    if (!(p.xtc_probability > 0.0f) || !(p.xtc_threshold > 0.0f)) return;
    if (uniform01(p.seed ^ RAD_SAMPLE_KEY_XTC, p.pos) >= p.xtc_probability) return;

    if (threadIdx.x == 0) { sh_last = -1; sh_above = 0; }
    __syncthreads();
    for (uint32_t i = threadIdx.x; i < n_cand; i += kThreads) {
        if (oi[i] < 0) continue;
        if (expf(ov[i] - mx) * inv >= p.xtc_threshold) {
            atomicAdd(&sh_above, 1);
            atomicMax(&sh_last, (int)i);
        }
    }
    __syncthreads();
    // Only when at least two clear the threshold: dropping the only one would leave the row
    // without its own choice.
    if (sh_above < 2) return;
    for (uint32_t i = threadIdx.x; i < n_cand; i += kThreads) {
        if (oi[i] < 0 || (int)i == sh_last) continue;
        if (expf(ov[i] - mx) * inv >= p.xtc_threshold) { oi[i] = -1; ov[i] = -INFINITY; }
    }
}

// ---------------------------------------------------------------------------- sample_pick
// ref_sample_pick: the inverse CDF over the candidate set, walked in candidate order with an f32
// sum, on one thread like top_p because the walk's rounding is the contract. The fallback is the
// last candidate above -infinity: `u` is below 1 but the probabilities only sum to 1 in exact
// arithmetic, and a draw that falls through must still yield an allowed token. A live candidate at
// -infinity is a grammar-masked logit top-k took to fill its width; it adds nothing to `cum`, so
// the comparison never chooses one, and the fallback must not either.
//
// A greedy row is not touched: its token is the argmax's, written before the chain ran.
// The body; the plain kernel and its chained form (gen_chain.h) wrap it below. Its returns are
// a whole block's, or every thread but the walker's after the last barrier.
__device__ __forceinline__ void pick_body(
    const int32_t* __restrict__ ci, const float* __restrict__ cv, const SP* __restrict__ sp,
    int32_t* __restrict__ tok, uint32_t n_cand, uint32_t ci_ld, uint32_t cv_ld) {
    __shared__ float red[kWaves];

    const uint32_t m = blockIdx.x;
    if (sp[m].flags & SP_GREEDY) return;
    const int32_t* __restrict__ oi = ci + (size_t)m * ci_ld;
    const float*   __restrict__ ov = cv + (size_t)m * cv_ld;

    float mx = -INFINITY;
    for (uint32_t i = threadIdx.x; i < n_cand; i += kThreads)
        if (oi[i] >= 0) mx = fmaxf(mx, ov[i]);
    mx = block_max(mx, red);
    if (mx == -INFINITY) { if (threadIdx.x == 0) tok[m] = -1; return; }

    /* The walk's operands, staged by the whole block when the launch gave the LDS: a live
     * candidate's expf(v - mx) (-1 for a hole) and its id, the top bit set when v is -infinity
     * (such a candidate is never the fallback). The normaliser is summed in candidate order
     * (like libref) so boundary draws cannot flip from parallel reduction rounding (issue #795). */
    extern __shared__ float sh_pk[];
    const bool staged = n_cand <= kMaxCand;
    float* const sh_e = sh_pk;
    uint32_t* const sh_w = (uint32_t*)(sh_pk + (staged ? n_cand : 0));
    if (staged) {
        for (uint32_t i = threadIdx.x; i < n_cand; i += kThreads) {
            const int32_t id = oi[i];
            const float v = ov[i];
            const float e = id >= 0 ? (isinf(mx) ? ((mx > 0.0f && v == mx) ? 1.0f : 0.0f) : expf(v - mx)) : -1.0f;
            sh_e[i] = (e >= 0.0f) ? e : -1.0f;
            sh_w[i] = (uint32_t)id | (v > -INFINITY ? 0u : 0x80000000u);
        }
        __syncthreads();
    }
    if (threadIdx.x >= (staged ? kWave : 1u)) return;

    const float u = uniform01(sp[m].seed ^ RAD_SAMPLE_KEY_PICK, sp[m].pos);
    float cum = 0.0f;
    int32_t chosen = -1, last = -1;
    if (staged) {
        /* As sample_top_p's walk: wave 0 fetches 32 candidates a load and reads them back lane by
         * lane in candidate order, the arithmetic on the scalar unit. */
        const uint32_t lane = threadIdx.x;
        float sum = 0.0f;
        for (uint32_t i0 = 0; i0 < n_cand; i0 += kWave) {
            const float me = i0 + lane < n_cand ? sh_e[i0 + lane] : -1.0f;
#pragma unroll
            for (uint32_t j = 0; j < kWave; ++j) {
                const float e = __int_as_float(__shfl(__float_as_int(me), (int)j, 32));
                if (e >= 0.0f) sum += e;
            }
        }
        const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
        bool done = false;
        for (uint32_t i0 = 0; i0 < n_cand && !done; i0 += kWave) {
            const float me = i0 + lane < n_cand ? sh_e[i0 + lane] : -1.0f;
            const uint32_t mw = i0 + lane < n_cand ? sh_w[i0 + lane] : 0u;
#pragma unroll
            for (uint32_t j = 0; j < kWave; ++j) {
                const float e = __int_as_float(__shfl(__float_as_int(me), (int)j, 32));
                const uint32_t w = (uint32_t)__shfl((int)mw, (int)j, 32);
                if (done || !(e >= 0.0f)) continue;
                const int32_t id = (int32_t)(w & 0x7fffffffu);
                if (!(w & 0x80000000u)) last = id;
                cum += e * inv;
                if (u < cum) { chosen = id; done = true; }
            }
        }
        if (lane != 0) return;
    } else {
        float sum = 0.0f;
        for (uint32_t i = 0; i < n_cand; ++i)
            if (oi[i] >= 0) {
                const float e = expf(ov[i] - mx);
                if (e >= 0.0f) sum += e;
            }
        const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
        for (uint32_t i = 0; i < n_cand; ++i) {
            const int32_t id = oi[i];
            if (id < 0) continue;
            const float v = ov[i];
            const float e = expf(v - mx);
            if (!(e >= 0.0f)) continue;
            if (v > -INFINITY) last = id;
            cum += e * inv;
            if (u < cum) { chosen = id; break; }
        }
    }
    tok[m] = chosen >= 0 ? chosen : last;
}
template <class CH = GenUnchained>
__global__ __launch_bounds__(kThreads) void pick_kernel(
    const int32_t* __restrict__ ci, const float* __restrict__ cv, const SP* __restrict__ sp,
    int32_t* __restrict__ tok, uint32_t n_cand, uint32_t ci_ld, uint32_t cv_ld) {
    if constexpr (CH::on) gen_chain_wait();
    pick_body(ci, cv, sp, tok, n_cand, ci_ld, cv_ld);
    if constexpr (CH::on) gen_chain_done();
}

// ---------------------------------------------------------------------------- sample_merge_topk
__device__ __forceinline__ void merge_topk_body(
    const uint32_t* __restrict__ gt, const SP* __restrict__ sp,
    int32_t* __restrict__ ci, float* __restrict__ cv,
    uint32_t n_in, uint32_t n_cand, uint32_t gt_ld, uint32_t ci_ld, uint32_t cv_ld, uint32_t pad) {
    extern __shared__ unsigned long long shared_cand[];
    const uint32_t m = blockIdx.x;
    const uint32_t* __restrict__ g = gt + (size_t)m * gt_ld;
    int32_t* __restrict__ oi = ci + (size_t)m * ci_ld;
    float*   __restrict__ ov = cv + (size_t)m * cv_ld;

    if (sp[m].flags & SP_GREEDY) {
        for (uint32_t r = threadIdx.x; r < n_cand; r += kTopkThreads) { oi[r] = -1; ov[r] = -INFINITY; }
        return;
    }

    const bool     runs  = (n_cand & (n_cand - 1)) == 0 && pad == n_in;
    const uint32_t first = runs ? 2 * n_cand : 2;
    for (uint32_t j = threadIdx.x; j < pad; j += kTopkThreads) {
        if (j >= n_in) { shared_cand[j] = 0ull; continue; }
        const uint32_t run = runs ? j / n_cand : 0;
        const uint32_t src = (run & 1u) ? run * n_cand + (n_cand - 1 - (j - run * n_cand)) : j;
        const uint32_t id = g[2 * src];
        const float    v  = __builtin_bit_cast(float, g[2 * src + 1]);
        shared_cand[j] = (int32_t)id < 0
                             ? 0ull
                             : (((unsigned long long)fkey(v) << 32) | (unsigned long long)(~id));
    }
    __syncthreads();
    bitonic_sort_desc(shared_cand, pad, first);

    const uint32_t keep = (uint32_t)(sp[m].top_k > 0 ? sp[m].top_k : (int32_t)n_cand);
    for (uint32_t r = threadIdx.x; r < n_cand; r += kTopkThreads) {
        const unsigned long long e = (r < pad && r < keep) ? shared_cand[r] : 0ull;
        if (e == 0ull) { oi[r] = -1; ov[r] = -INFINITY; continue; }
        const uint32_t key = (uint32_t)(e >> 32);
        oi[r] = (int32_t)(~(uint32_t)(e & 0xffffffffull));
        ov[r] = __builtin_bit_cast(float, (key & 0x80000000u) ? (key & 0x7fffffffu) : ~key);
    }
}
template <class CH = GenUnchained>
__global__ __launch_bounds__(kTopkThreads) void merge_topk_kernel(
    const uint32_t* __restrict__ gt, const SP* __restrict__ sp,
    int32_t* __restrict__ ci, float* __restrict__ cv,
    uint32_t n_in, uint32_t n_cand, uint32_t gt_ld, uint32_t ci_ld, uint32_t cv_ld, uint32_t pad) {
    if constexpr (CH::on) gen_chain_wait();
    merge_topk_body(gt, sp, ci, cv, n_in, n_cand, gt_ld, ci_ld, cv_ld, pad);
    if constexpr (CH::on) gen_chain_done();
}

}  // namespace

// ================================================================================ entry points

static uint32_t host_pow2(uint32_t v) { uint32_t p = 1; while (p < v) p <<= 1; return p; }

static inline int stage_rc(int rc) { return rc == RAD_OK ? RAD_OK : GEN_NO(RAD_E_DEVICE); }

static int gen_sample_temp_f32(long lg, long params, int M, int n_vocab, int lg_ld,
                               long stream, bool chain = false) {
    if (!lg || !params) return GEN_NO(RAD_E_INVAL);
    if (M <= 0 || n_vocab <= 0) return GEN_NO(RAD_E_SHAPE);
    if (!lg_ld) lg_ld = n_vocab;
    const uint32_t gy = ((uint32_t)n_vocab + kThreads - 1) / kThreads;
    return stage_rc(gen_emit((RadStream)(uintptr_t)stream,
                             chain ? temp_kernel<r4dchain> : temp_kernel<GenUnchained>,
                             dim3((uint32_t)M, gy > 256u ? 256u : gy), dim3(kThreads), 0,
                             (float*)lg, (const SP*)params, (uint32_t)n_vocab, (uint32_t)lg_ld));
}

static int gen_sample_mask_f32(long lg, long params, long bitmask, int M, int n_vocab,
                               int mask_rows, int lg_ld, long stream) {
    if (!lg || !params || !bitmask) return GEN_NO(RAD_E_INVAL);
    if (M <= 0 || n_vocab <= 0 || mask_rows <= 0) return GEN_NO(RAD_E_SHAPE);
    if (!lg_ld) lg_ld = n_vocab;
    const uint32_t words = ((uint32_t)n_vocab + 31u) / 32u;
    const uint32_t gy = ((uint32_t)n_vocab + kThreads - 1) / kThreads;
    return stage_rc(gen_emit((RadStream)(uintptr_t)stream, mask_kernel,
                             dim3((uint32_t)M, gy > 256u ? 256u : gy), dim3(kThreads), 0,
                             (float*)lg, (const SP*)params, (const uint32_t*)bitmask,
                             (uint32_t)n_vocab, (uint32_t)lg_ld, words, (int32_t)mask_rows));
}

static int gen_sample_penalties_f32(long lg, long params, long hist, int M, int n_vocab,
                                    int hmax, int lg_ld, int vocab_off, long stream) {
    if (!lg || !params || !hist) return GEN_NO(RAD_E_INVAL);
    if (M <= 0 || n_vocab <= 0 || hmax <= 0) return GEN_NO(RAD_E_SHAPE);
    if (!lg_ld) lg_ld = n_vocab;
    return stage_rc(gen_emit((RadStream)(uintptr_t)stream, penalties_kernel, dim3((uint32_t)M),
                             dim3(kThreads), 0, (float*)lg, (const SP*)params,
                             (const int32_t*)hist, (uint32_t)n_vocab, (uint32_t)lg_ld,
                             (uint32_t)hmax, (int32_t)vocab_off));
}

constexpr uint32_t kDryMaxHist = 16384;

static int gen_sample_dry_f32(long lg, long params, long hist, long brk, int M, int n_vocab,
                              int hmax, int lg_ld, int vocab_off, long stream) {
    if (!lg || !params || !hist) return GEN_NO(RAD_E_INVAL);
    if (M <= 0 || n_vocab <= 0 || hmax <= 0 || (uint32_t)hmax > kDryMaxHist)
        return GEN_NO(RAD_E_SHAPE);
    if (!lg_ld) lg_ld = n_vocab;
    return stage_rc(gen_emit((RadStream)(uintptr_t)stream, dry_kernel, dim3((uint32_t)M),
                             dim3(kThreads), (uint32_t)((size_t)hmax * sizeof(uint16_t)),
                             (float*)lg, (const SP*)params, (const int32_t*)hist,
                             (const uint8_t*)brk, (uint32_t)n_vocab, (uint32_t)lg_ld,
                             (uint32_t)hmax, (int32_t)vocab_off));
}

static int gen_sample_argmax_f32(long lg, long tok, int M, int n_vocab, int lg_ld, long stream) {
    if (!lg || !tok) return GEN_NO(RAD_E_INVAL);
    if (M <= 0 || n_vocab <= 0) return GEN_NO(RAD_E_SHAPE);
    if (!lg_ld) lg_ld = n_vocab;
    const bool vec = ((uintptr_t)lg % (4 * sizeof(float)) == 0) && ((uint32_t)lg_ld % 4u == 0u);
    auto* kern = vec ? argmax_kernel<kArgmaxThreads, true> : argmax_kernel<kArgmaxThreads, false>;
    return stage_rc(gen_emit((RadStream)(uintptr_t)stream, kern, dim3((uint32_t)M),
                             dim3(kArgmaxThreads), 0, (const float*)lg, (int32_t*)tok,
                             (uint32_t)n_vocab, (uint32_t)lg_ld));
}

static int gen_sample_logprobs_f32(long lg, long params, long stats, int M, int n_vocab, int k,
                                   int lg_ld, int st_ld, int vocab_off, long stream) {
    if (!lg || !stats) return GEN_NO(RAD_E_INVAL);
    if (M <= 0 || n_vocab <= 0 || k <= 0 || (uint32_t)k > kMaxLogprobs) return GEN_NO(RAD_E_SHAPE);
    if (!lg_ld) lg_ld = n_vocab;
    if (!st_ld) st_ld = 2 + 2 * k;
    return stage_rc(gen_emit((RadStream)(uintptr_t)stream, logprobs_kernel, dim3((uint32_t)M),
                             dim3(kTopkThreads), 0, (const float*)lg, (const SP*)params,
                             (float*)stats, (uint32_t)n_vocab, (uint32_t)k, (uint32_t)lg_ld,
                             (uint32_t)st_ld, (int32_t)vocab_off));
}

static int gen_sample_topk_f32(long lg, long params, long cand_idx, long cand_val, long pairs,
                               int M, int n_vocab, int n_cand, int lg_ld, int ci_ld, int cv_ld,
                               int pr_ld, int vocab_off, long stream, bool chain = false) {
    if (!lg || !params || !cand_idx || !cand_val) return GEN_NO(RAD_E_INVAL);
    if (M <= 0 || n_vocab <= 0 || n_cand <= 0 || (uint32_t)n_cand > kMaxCand)
        return GEN_NO(RAD_E_SHAPE);
    if (!lg_ld) lg_ld = n_vocab;
    if (!ci_ld) ci_ld = n_cand;
    if (!cv_ld) cv_ld = n_cand;
    if (!pr_ld) pr_ld = 2 * n_cand;
    const uint32_t pad = host_pow2((uint32_t)n_cand);
    return stage_rc(gen_emit((RadStream)(uintptr_t)stream,
                             chain ? topk_kernel<r4dchain> : topk_kernel<GenUnchained>,
                             dim3((uint32_t)M), dim3(kTopkThreads),
                             (uint32_t)(pad * sizeof(unsigned long long)), (const float*)lg,
                             (const SP*)params, (int32_t*)cand_idx, (float*)cand_val,
                             (uint32_t*)pairs, (uint32_t)n_vocab, (uint32_t)n_cand,
                             (uint32_t)lg_ld, (uint32_t)ci_ld, (uint32_t)cv_ld, (uint32_t)pr_ld,
                             (int32_t)vocab_off, pad));
}

extern "C" int gen_sample_topk(long lg, long params, long cand_idx, long cand_val, long pairs,
                               int M, int n_vocab, int n_cand,
                               long long lg_ld, long long ci_ld, long long cv_ld, long long pr_ld,
                               int vocab_off, long stream) {
    return gen_sample_topk_f32(lg, params, cand_idx, cand_val, pairs, M, n_vocab, n_cand,
                               (int)lg_ld, (int)ci_ld, (int)cv_ld, (int)pr_ld, vocab_off, stream);
}

static int gen_sample_narrow_f32(long cand_idx, long cand_val, long params, int M, int n_cand,
                                 int which, int ci_ld, int cv_ld, long stream) {
    if (!cand_idx || !cand_val || !params) return GEN_NO(RAD_E_INVAL);
    if (M <= 0 || n_cand <= 0 || which < 0 || which > 3) return GEN_NO(RAD_E_SHAPE);
    if (!ci_ld) ci_ld = n_cand;
    if (!cv_ld) cv_ld = n_cand;
    const uint32_t lds = n_cand <= (int)kMaxCand ? 2u * (uint32_t)n_cand * (uint32_t)sizeof(float) : 0u;
    return stage_rc(gen_emit((RadStream)(uintptr_t)stream, narrow_kernel, dim3((uint32_t)M),
                             dim3(kThreads), lds, (int32_t*)cand_idx, (float*)cand_val,
                             (const SP*)params, (uint32_t)n_cand, (uint32_t)ci_ld, (uint32_t)cv_ld,
                             which));
}

static int gen_sample_pick_f32(long cand_idx, long cand_val, long params, long tok,
                               int M, int n_cand, int ci_ld, int cv_ld, long stream,
                               bool chain = false) {
    if (!cand_idx || !cand_val || !params || !tok) return GEN_NO(RAD_E_INVAL);
    if (M <= 0 || n_cand <= 0) return GEN_NO(RAD_E_SHAPE);
    if (!ci_ld) ci_ld = n_cand;
    if (!cv_ld) cv_ld = n_cand;
    const uint32_t lds = n_cand <= (int)kMaxCand ? 2u * (uint32_t)n_cand * 4u : 0u;
    return stage_rc(gen_emit((RadStream)(uintptr_t)stream,
                             chain ? pick_kernel<r4dchain> : pick_kernel<GenUnchained>,
                             dim3((uint32_t)M), dim3(kThreads), lds, (const int32_t*)cand_idx,
                             (const float*)cand_val, (const SP*)params, (int32_t*)tok,
                             (uint32_t)n_cand, (uint32_t)ci_ld, (uint32_t)cv_ld));
}

static int gen_sample_merge_topk_f32(long gathered, long params, long cand_idx, long cand_val,
                                     int M, int n_in, int n_cand, int gt_ld, int ci_ld, int cv_ld,
                                     long stream, bool chain = false) {
    if (!gathered || !params || !cand_idx || !cand_val) return GEN_NO(RAD_E_INVAL);
    if (M <= 0 || n_in <= 0 || n_cand <= 0 || (uint32_t)n_in > kMaxCand)
        return GEN_NO(RAD_E_SHAPE);
    if (!gt_ld) gt_ld = 2 * n_in;
    if (!ci_ld) ci_ld = n_cand;
    if (!cv_ld) cv_ld = n_cand;
    const uint32_t pad = host_pow2((uint32_t)n_in);
    return stage_rc(gen_emit((RadStream)(uintptr_t)stream,
                             chain ? merge_topk_kernel<r4dchain> : merge_topk_kernel<GenUnchained>,
                             dim3((uint32_t)M), dim3(kTopkThreads),
                             (uint32_t)(pad * sizeof(unsigned long long)),
                             (const uint32_t*)gathered, (const SP*)params, (int32_t*)cand_idx,
                             (float*)cand_val, (uint32_t)n_in, (uint32_t)n_cand, (uint32_t)gt_ld,
                             (uint32_t)ci_ld, (uint32_t)cv_ld, pad));
}

// ============================================================== the plugin ABI entry points

#define GEN_NEED(x) do { const int _s = (x); if (_s != RAD_OK) return GEN_NO(_s); } while (0)

static inline int dt_f32(const RadTensor* t) {
    return (t && t->dtype == RAD_F32) ? RAD_OK : RAD_E_DTYPE;
}
static inline int dt_i32(const RadTensor* t) {
    return (t && (t->dtype == RAD_I32 || t->dtype == RAD_U32)) ? RAD_OK : RAD_E_DTYPE;
}

static int params_ok(const RadTensor* t, long long M) {
    if (!t || !t->data) return GEN_NO(RAD_E_INVAL);
    if (t->dtype != RAD_U32 && t->dtype != RAD_I32 && t->dtype != RAD_F32) return GEN_NO(RAD_E_DTYPE);
    if (!gen_contig(t)) return GEN_NO(RAD_E_STRIDE);
    if (gen_numel(t) * 4 < M * (long long)sizeof(RadSampleParams)) return GEN_NO(RAD_E_SHAPE);
    return RAD_OK;
}

static int cand_of(const RadArgs* a, const RadTensor* ci, const RadTensor* cv, long long* M_out,
                   long long* nc_out, long long* ci_ld_out, long long* cv_ld_out) {
    const long long nc = gen_geti_or(a, "n_cand", gen_dim(ci, (int)ci->rank - 1));
    if (nc <= 0) return RAD_E_SHAPE;
    long long M = 0, Mv = 0;
    const long long ci_ld = gen_rows_pitch(ci, nc, &M);
    const long long cv_ld = gen_rows_pitch(cv, nc, &Mv);
    if (ci_ld < 0 || cv_ld < 0) return RAD_E_STRIDE;
    if (M <= 0 || Mv < M) return RAD_E_SHAPE;
    *M_out = M; *nc_out = nc; *ci_ld_out = ci_ld; *cv_ld_out = cv_ld;
    return RAD_OK;
}

/* Every [rows, n] operand is read with gen_rows_pitch, which takes the row count from the operand:
 * `M` is ranged, so the arg holds the band's upper bound and a loop bounded by it would run off the
 * arena. */

/* ------------------------------------------------------------------ the vocabulary-wide stages */

enum { V_LOGITS = 0, V_PARAMS, V_AUX };

/* logits [M, n_vocab] f32, and the M that matters. */
static int logits_of(const RadArgs* a, const RadTensor** lg, long long* M, long long* n_vocab,
                     long long* ld) {
    *lg = gen_opt(a, V_LOGITS);
    if (!*lg) return GEN_NO(RAD_E_INVAL);
    GEN_NEED(dt_f32(*lg));
    *n_vocab = gen_geti_or(a, "n_vocab", gen_dim(*lg, (int)(*lg)->rank - 1));
    if (*n_vocab <= 0) return GEN_NO(RAD_E_SHAPE);
    *ld = gen_rows_pitch(*lg, *n_vocab, M);
    if (*ld < 0) return GEN_NO(RAD_E_STRIDE);
    if (*M <= 0) return GEN_NO(RAD_E_SHAPE);
    return RAD_OK;
}

extern "C" int gen_rad_sample_temp(const RadArgs* a, RadStream s) {
    const RadTensor* lg;
    long long M = 0, nv = 0, ld = 0;
    GEN_NEED(logits_of(a, &lg, &M, &nv, &ld));
    const RadTensor* pr = gen_opt(a, V_PARAMS);
    GEN_NEED(params_ok(pr, M));
    /* The chained form at decode heights, where the row resolved with `chain`. */
    const bool ch = gen_geti_or(a, "chain", 0) != 0 && M <= 64;
    return gen_sample_temp_f32(gen_addr(lg), gen_addr(pr), (int)M, (int)nv, (int)ld,
                               (long)(uintptr_t)s, ch);
}

extern "C" int gen_rad_sample_mask(const RadArgs* a, RadStream s) {
    const RadTensor* lg;
    long long M = 0, nv = 0, ld = 0;
    GEN_NEED(logits_of(a, &lg, &M, &nv, &ld));
    const RadTensor* pr = gen_opt(a, V_PARAMS);
    const RadTensor* bm = gen_opt(a, V_AUX);
    GEN_NEED(params_ok(pr, M));
    if (!bm) return GEN_NO(RAD_E_INVAL);
    GEN_NEED(dt_i32(bm));
    if (!gen_contig(bm)) return GEN_NO(RAD_E_STRIDE);
    /* The plane is [rows, ceil(n_vocab/32)] and shorter than M: constrained and unconstrained
     * sequences share it, and `mask_row` is -1 for the latter. */
    const long long words = (nv + 31) / 32;
    const long long rows = gen_numel(bm) / (words > 0 ? words : 1);
    if (rows <= 0) return GEN_NO(RAD_E_SHAPE);
    return gen_sample_mask_f32(gen_addr(lg), gen_addr(pr), gen_addr(bm), (int)M, (int)nv,
                               (int)rows, (int)ld, (long)(uintptr_t)s);
}

extern "C" int gen_rad_sample_logit_bias(const RadArgs* a, RadStream s) {
    const RadTensor* lg;
    long long M = 0, nv = 0, ld = 0;
    GEN_NEED(logits_of(a, &lg, &M, &nv, &ld));
    const RadTensor* cols   = gen_opt(a, 1);
    const RadTensor* boosts = gen_opt(a, 2);
    if (!cols || !boosts || !lg->data || !cols->data || !boosts->data) return GEN_NO(RAD_E_INVAL);
    GEN_NEED(dt_i32(cols));
    GEN_NEED(dt_f32(boosts));
    if (!gen_contig(cols) || !gen_contig(boosts)) return GEN_NO(RAD_E_STRIDE);
    if (gen_numel(cols) < M || gen_numel(boosts) < M) return GEN_NO(RAD_E_SHAPE);
    const uint32_t grid = (uint32_t)((M + 63) / 64);
    return stage_rc(gen_emit(s, logit_bias_kernel, dim3(grid), dim3(64), 0,
                             (float*)lg->data, (const int32_t*)cols->data,
                             (const float*)boosts->data, (uint32_t)M, (uint32_t)nv,
                             (uint32_t)ld));
}

/* `history` is [M, max_hist] int32 of global token ids, row m's window addressed by its hist_off /
 * hist_len. `vocab_off` is this rank's first vocabulary row (0 for a whole vocabulary). DRY's
 * optional fourth operand, `breakers`, is a u8 plane of the same shape, nonzero where the token is
 * a sequence breaker. */
static int penal(const RadArgs* a, int dry, RadStream s) {
    const RadTensor* lg;
    long long M = 0, nv = 0, ld = 0;
    GEN_NEED(logits_of(a, &lg, &M, &nv, &ld));
    const RadTensor* pr = gen_opt(a, V_PARAMS);
    const RadTensor* h  = gen_opt(a, V_AUX);
    GEN_NEED(params_ok(pr, M));
    if (!h) return GEN_NO(RAD_E_INVAL);
    GEN_NEED(dt_i32(h));
    if (!gen_contig(h)) return GEN_NO(RAD_E_STRIDE);
    const long long hmax = gen_numel(h) / M;
    if (hmax <= 0) return GEN_NO(RAD_E_SHAPE);
    const long long voff = gen_geti_or(a, "vocab_off", 0);
    if (dry) {
        const RadTensor* b = gen_opt(a, V_AUX + 1);
        if (b) {
            if (b->dtype != RAD_U8 && b->dtype != RAD_I8 && b->dtype != RAD_BOOL)
                return GEN_NO(RAD_E_DTYPE);
            if (!gen_contig(b)) return GEN_NO(RAD_E_STRIDE);
            if (gen_numel(b) < M * hmax) return GEN_NO(RAD_E_SHAPE);
        }
        if (hmax > (long long)kDryMaxHist) return GEN_NO(RAD_E_SHAPE);
        return gen_sample_dry_f32(gen_addr(lg), gen_addr(pr), gen_addr(h),
                                  b ? gen_addr(b) : 0, (int)M, (int)nv, (int)hmax, (int)ld,
                                  (int)voff, (long)(uintptr_t)s);
    }
    return gen_sample_penalties_f32(gen_addr(lg), gen_addr(pr), gen_addr(h), (int)M, (int)nv,
                                    (int)hmax, (int)ld, (int)voff, (long)(uintptr_t)s);
}

extern "C" int gen_rad_sample_penalties(const RadArgs* a, RadStream s) {
    return penal(a, 0, s);
}
extern "C" int gen_rad_sample_dry(const RadArgs* a, RadStream s) { return penal(a, 1, s); }

extern "C" int gen_rad_sample_argmax(const RadArgs* a, RadStream s) {
    const RadTensor* lg;
    long long M = 0, nv = 0, ld = 0;
    GEN_NEED(logits_of(a, &lg, &M, &nv, &ld));
    const RadTensor* tok = gen_opt(a, 2);
    if (!tok) return GEN_NO(RAD_E_INVAL);
    GEN_NEED(dt_i32(tok));
    if (!gen_contig(tok) || gen_numel(tok) < M) return GEN_NO(RAD_E_SHAPE);
    return gen_sample_argmax_f32(gen_addr(lg), gen_addr(tok), (int)M, (int)nv, (int)ld,
                                 (long)(uintptr_t)s);
}

/* stats [M, 2 + 2k] f32: max, sum of exp(l - max), then k (global id, logit) pairs. */
extern "C" int gen_rad_sample_logprobs(const RadArgs* a, RadStream s) {
    const RadTensor* lg;
    long long M = 0, nv = 0, ld = 0;
    GEN_NEED(logits_of(a, &lg, &M, &nv, &ld));
    const RadTensor* pr = gen_opt(a, V_PARAMS);
    if (pr) GEN_NEED(params_ok(pr, M));
    const RadTensor* st = gen_opt(a, 2);
    if (!st) return GEN_NO(RAD_E_INVAL);
    GEN_NEED(dt_f32(st));
    const long long k = gen_geti_or(a, "k", 0);
    if (k <= 0 || k > (long long)kMaxLogprobs) return GEN_NO(RAD_E_SHAPE);
    long long Ms = 0;
    const long long st_ld = gen_rows_pitch(st, 2 + 2 * k, &Ms);
    if (st_ld < 0) return GEN_NO(RAD_E_STRIDE);
    if (Ms < M) return GEN_NO(RAD_E_SHAPE);
    const long long voff = gen_geti_or(a, "vocab_off", 0);
    return gen_sample_logprobs_f32(gen_addr(lg), gen_addr(pr), gen_addr(st), (int)M, (int)nv,
                                   (int)k, (int)ld, (int)st_ld, (int)voff,
                                   (long)(uintptr_t)s);
}

/* ------------------------------------------------------------------ top-k */

enum { TK_LOGITS = 0, TK_PARAMS, TK_CI, TK_CV, TK_PAIRS };

extern "C" int gen_rad_sample_topk(const RadArgs* a, RadStream s) {
    const RadTensor* lg;
    long long M = 0, nv = 0, ld = 0;
    GEN_NEED(logits_of(a, &lg, &M, &nv, &ld));
    const RadTensor* pr = gen_opt(a, TK_PARAMS);
    const RadTensor* ci = gen_opt(a, TK_CI);
    const RadTensor* cv = gen_opt(a, TK_CV);
    GEN_NEED(params_ok(pr, M));
    if (!ci || !cv) return GEN_NO(RAD_E_INVAL);
    GEN_NEED(dt_i32(ci));
    GEN_NEED(dt_f32(cv));

    /* The candidate width is the buffer's, not the request's: the deployment bound the arena was
     * sized for, read by every later stage. A narrower top_k leaves holes. */
    const long long n_cand = ci->rank >= 2 ? ci->shape[ci->rank - 1] : gen_numel(ci) / M;
    if (n_cand <= 0 || n_cand > (int)kMaxCand) return GEN_NO(RAD_E_SHAPE);
    long long Mi = 0, Mv = 0;
    const long long ci_ld = gen_rows_pitch(ci, n_cand, &Mi);
    const long long cv_ld = gen_rows_pitch(cv, n_cand, &Mv);
    if (ci_ld < 0 || cv_ld < 0) return GEN_NO(RAD_E_STRIDE);
    if (Mi < M || Mv < M) return GEN_NO(RAD_E_SHAPE);

    /* The optional vocab-parallel pair plane, present only when lm_head is row-sharded: this rank's
     * candidates as (u32 global id, f32 logit) pairs, what the all-gather moves and
     * sample_merge_topk reads. The kernel adds `vocab_off`, so the gather needs no shard layout. */
    const RadTensor* pp = gen_opt(a, TK_PAIRS);
    long long pr_ld = 0, Mp = 0;
    if (pp) {
        GEN_NEED(dt_i32(pp));
        pr_ld = gen_rows_pitch(pp, 2 * n_cand, &Mp);
        if (pr_ld < 0) return GEN_NO(RAD_E_STRIDE);
        if (Mp < M) return GEN_NO(RAD_E_SHAPE);
    }
    const long long voff = gen_geti_or(a, "vocab_off", 0);

    const bool ch = gen_geti_or(a, "chain", 0) != 0 && M <= 64;
    return gen_sample_topk_f32(gen_addr(lg), gen_addr(pr), gen_addr(ci), gen_addr(cv),
                               pp ? gen_addr(pp) : 0,
                               (int)M, (int)nv, (int)n_cand, (int)ld, (int)ci_ld, (int)cv_ld,
                               (int)pr_ld, (int)voff, (long)(uintptr_t)s, ch);
}

/* ------------------------------------------------------------------ the narrowing stages */

enum { NR_CI = 0, NR_CV, NR_PARAMS };

static int narrow(const RadArgs* a, int which, RadStream s) {
    const RadTensor* ci = gen_opt(a, NR_CI), *cv = gen_opt(a, NR_CV), *pr = gen_opt(a, NR_PARAMS);
    if (!ci || !cv) return GEN_NO(RAD_E_INVAL);
    GEN_NEED(dt_i32(ci)); GEN_NEED(dt_f32(cv));
    long long M, n_cand, ci_ld, cv_ld;
    GEN_NEED(cand_of(a, ci, cv, &M, &n_cand, &ci_ld, &cv_ld));
    GEN_NEED(params_ok(pr, M));
    return gen_sample_narrow_f32(gen_addr(ci), gen_addr(cv), gen_addr(pr), (int)M,
                                 (int)n_cand, which, (int)ci_ld, (int)cv_ld,
                                 (long)(uintptr_t)s);
}

extern "C" int gen_rad_sample_topp(const RadArgs* a, RadStream s)    { return narrow(a, 0, s); }
extern "C" int gen_rad_sample_minp(const RadArgs* a, RadStream s)    { return narrow(a, 1, s); }
extern "C" int gen_rad_sample_typical(const RadArgs* a, RadStream s) { return narrow(a, 2, s); }
extern "C" int gen_rad_sample_xtc(const RadArgs* a, RadStream s)     { return narrow(a, 3, s); }

/* ------------------------------------------------------------------ pick */
enum { PK_CI = 0, PK_CV, PK_PARAMS, PK_TOK };

extern "C" int gen_rad_sample_pick(const RadArgs* a, RadStream s) {
    const RadTensor* ci = gen_opt(a, PK_CI), *cv = gen_opt(a, PK_CV);
    const RadTensor* pr = gen_opt(a, PK_PARAMS), *tok = gen_opt(a, PK_TOK);
    if (!ci || !cv || !tok) return GEN_NO(RAD_E_INVAL);
    GEN_NEED(dt_i32(ci)); GEN_NEED(dt_f32(cv)); GEN_NEED(dt_i32(tok));
    if (!gen_contig(tok)) return GEN_NO(RAD_E_STRIDE);
    long long M, n_cand, ci_ld, cv_ld;
    GEN_NEED(cand_of(a, ci, cv, &M, &n_cand, &ci_ld, &cv_ld));
    if (gen_numel(tok) < M) return GEN_NO(RAD_E_SHAPE);
    GEN_NEED(params_ok(pr, M));
    const bool ch = gen_geti_or(a, "chain", 0) != 0 && M <= 64;
    return gen_sample_pick_f32(gen_addr(ci), gen_addr(cv), gen_addr(pr), gen_addr(tok),
                               (int)M, (int)n_cand, (int)ci_ld, (int)cv_ld,
                               (long)(uintptr_t)s, ch);
}

/* ------------------------------------------------------------------ merge_topk */
enum { MG_GATHERED = 0, MG_PARAMS, MG_CI, MG_CV };

extern "C" int gen_rad_sample_merge_topk(const RadArgs* a, RadStream s) {
    const RadTensor* gt = gen_opt(a, MG_GATHERED), *pr = gen_opt(a, MG_PARAMS);
    const RadTensor* ci = gen_opt(a, MG_CI), *cv = gen_opt(a, MG_CV);
    if (!gt || !pr || !ci || !cv) return GEN_NO(RAD_E_INVAL);
    GEN_NEED(dt_i32(gt)); GEN_NEED(dt_i32(ci)); GEN_NEED(dt_f32(cv));
    if (!gen_contig(gt)) return GEN_NO(RAD_E_STRIDE);
    long long M, n_cand, ci_ld, cv_ld;
    GEN_NEED(cand_of(a, ci, cv, &M, &n_cand, &ci_ld, &cv_ld));
    const long long per_row = gen_numel(gt) / M;
    const long long n_in = per_row / 2;
    if (n_in <= 0 || n_in > (int)kMaxCand) return GEN_NO(RAD_E_SHAPE);
    const bool ch = gen_geti_or(a, "chain", 0) != 0 && M <= 64;
    return gen_sample_merge_topk_f32(gen_addr(gt), gen_addr(pr), gen_addr(ci), gen_addr(cv),
                                     (int)M, (int)n_in, (int)n_cand, (int)per_row, (int)ci_ld,
                                     (int)cv_ld, (long)(uintptr_t)s, ch);
}
