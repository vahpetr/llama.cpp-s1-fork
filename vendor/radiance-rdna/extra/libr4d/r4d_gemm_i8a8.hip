// The int8 GEMMs over a fragment-order weight with a bf16 scale per row and 128 (or 256) of K, or
// one per 8 / 32 rows. Both operands are int8 codes; v_wmma_i32_16x16x16_iu8 accumulates them in
// int32. Three tiles share one operand mapping:
//
//   narrow   M <= 64 (decode and speculative verify). A wave's 16 weight rows against up to four
//            16-token tiles, split-K over the caller's scratch (gemm_i8a8_nt_m16).
//   K-par    M <= 16, a weight of few rows (gemm_i8_kpar_kernel, gemm_nt_q_multi).
//   prefill  any M. 128x128 tile, eight waves, each 2 weight tiles x 4 activation tiles; the
//            weight from registers, the activation from LDS (gemm_i8a8_tiled and its row forms).
//
// Properties of the K loop:
//   1. The bf16 scale decodes as `__uint_as_float(s << 16)` (r4d_fp8_wmma.h).
//   2. The weight is the WMMA A operand on both tiles, so D is C^T of `C[M,N] = A[M,K] @ W[N,K]^T`
//      and a lane's eight accumulator slots are eight weight rows of one activation row.
//   3. Split-K uses the caller's scratch (nothing on a launch path allocates), sized by
//      m16_scratch(). The summation order is fixed.
//   4. C is bf16, like every GEMM in this library.
//
// Load-bearing: the padded LDS row pitch (r4d_fp8_wmma.h `lds_pitch`), the one-K-tile-ahead
// register prefetch, the two accumulator sets, the staging assignment (`kTPR`) and, on the prefill
// tile, keeping the weight out of LDS. Reasons are at each.
//
// Entry points return a negative code rather than throwing: they are reachable from a kernel
// plugin, and an exception must not cross the .so boundary.

#include "r4d.h"
#include "r4d_keyed.h"
#include "r4d_quant_args.h"
#include "r4d_emit.h"
#include "r4d_chain.h"
#include "r4d_fp8_wmma.h"
#include "r4d_q8.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <type_traits>

namespace {

using namespace r4d_fp8;

constexpr uint32_t kWave = 32;

// The scale group along K. The weight's scale grid, the activation quantiser's group
// (r4d_quant_act_fp8) and this fold must agree, so it is one constant, not a build flag.
constexpr uint32_t kBlock = 128;

// Narrow-tile K width: one gfx1201 cacheline, 256 B. `kTPR` is FK/32, so this puts eight threads
// on a row, which makes the weight stream coalesce (64 B would put two and cost a third of the
// bandwidth; 128 B is also full speed; 512 B needs 64 VGPRs of prefetch and does not build).
constexpr uint32_t kFKNarrow = 256;

// ---- the prefill tile: its geometry and body (shared with the IQR tile) ------------------------
#include "r4d_gemm_8a8_prefill.h"

// Blocks the split aims for. A fixed tuning default, not derived from the CU count: `ksplit` sets
// the order K partials are summed in, so deriving it would make output depend on the card.
//
// `gx * mw` is N/16, so the rule depends on N alone. A target of 512 leaves the attention
// projections (4096-5120 rows) at ~60% of their split speed; 256 leaves the 2048-3072-row
// projections 3-12% short; above 8192 rows splitting costs. 128 holds across the whole M band: the
// split's cost (an M*N f32 partial plane) grows with M while its benefit does not.
//
// The scratch query is asked once at declare with the band's upper bound and is safe only because
// `ksplit * M * N` falls with M, so any rule that splits more at small M could exceed the bound's
// answer and the launch would silently fall back to ksplit 1. A lower target would also
// repartition K and change the emitted text, so the target is kept.
constexpr uint32_t kSplitTarget = 128u;
// Split cap when the output is thin (`M*N < 8192`), where the reduce could be thinner than the GEMM
// the split widened. The reduce keeps eight loads in flight, which lets the cap sit this high.
constexpr uint32_t kSplitThinCap = 64u;
// Maximum arrival counters per keyed block (split-K finisher and fused 128-col epilogues).
constexpr uint32_t kMaxCtr = 8192;

// ---- fragment-order weight ---------------------------------------------------------------------
//
// A 16x16 fragment from a row-major [N][K] plane is 8 bytes every `w_ld`, so the weight would have
// to go global -> LDS -> fragment (a staging pass, a barrier per K tile, 36 KiB of LDS). In
// fragment order (r4d_fp8_frag.h, applied by the layout hook at convert) the bytes are contiguous
// and none of that is needed. The order is a container property, so the prefill tile serves it
// too. 8 bytes per lane (a 256 B request) loses to staging; 32 bytes per lane (1 KiB per wave)
// wins everywhere, by ~13% on gate_up's decode shape.
//
// ---- the body ----------------------------------------------------------------------------------
//
// int8 x int8 -> int32 with no conversion in the loop: both operands are staged as raw bytes.
// Both carry a scale per `group` of K, so the scales are applied once per group: `raw` accumulates
// the group unscaled and then folds into `out` as f32 (no per-element arithmetic in the inner
// loop).
//
// ---- the weight is the A operand ---------------------------------------------------------------
//
// On both tiles a lane's A fragment bytes are its 32 bytes of the fragment-order plane, and the
// activation is B. The accumulator is column-distributed (a lane owns one B row and eight A rows),
// so with the weight on A a lane's eight accumulator slots share one activation scale and hold
// eight weight rows, whose scales are one 16-byte load from the tile-major plane. D is [N][M]: the
// narrow tile's epilogue transposes on the way out (sixteen lanes write addresses `N` apart),
// which at M <= 64 is negligible against the weight read; the prefill tile stores C row by row,
// eight consecutive weight rows of one activation row as one 16-byte store.
//
// The narrow path's weight loads carry no nontemporal hint: the activation every block re-reads
// was just written by the previous kernel and is resident, so protecting it does not move a step.

/* Waves per SIMD for each narrow tile shape (R4D_WAVES): pins the register budget each shape was
 * tuned at (the NT accumulators and K-step unroll are sized against it), so a compiler release
 * cannot change occupancy. */
constexpr uint32_t narrow_waves(bool full, uint32_t nt, uint32_t mw, uint32_t fk) {
    if (fk == 128u)
        return nt == 1u ? 16u : nt == 2u ? (full ? 10u : 12u) : nt == 3u ? (full ? 9u : 10u)
             : full ? 7u : 9u;
    /* 10, not 12: the fold's LDS-staged scales need a few more registers than the 120 that 12
     * waves leave, and spill there. gfx12 allocates registers 24 at a time, so 11 waves leave 120
     * as well and 10 is the next step (144). No decode shape puts more than 8 of these waves on a
     * SIMD, so the lower pin costs no occupancy. */
    if (nt == 1u) return 10u;
    if (nt == 2u) return full ? 9u : mw == 4u ? 9u : 10u;
    if (nt == 3u) return full ? (mw == 16u ? 8u : 7u) : (mw == 4u ? 8u : 9u);
    return full ? (mw == 4u ? 5u : 6u) : (mw == 4u ? 7u : 8u);
}

/* The narrow tile: MW waves a block, a wave one 16-row weight tile (A, fragments straight from the
 * plane into registers) against NT 16-token tiles (B, staged through LDS). The weight scale is one
 * bf16 per row per SB of K, tile-major [N/16][K/SB][16] (r4d_fp8_layout.cpp).
 *
 * The body is a function of its own with two kernels around it (gemm_i8a8_narrow_kernel and its
 * chained form r4dchain_gemm_i8a8_narrow, r4d_chain.h): blocks return early here (an empty K slice,
 * the finisher's losers), and every block of a chained launch must still count itself in. */
template <bool Full, uint32_t NT, uint32_t MW, uint32_t FK, uint32_t SB = kBlock>
__device__ __forceinline__ void gemm_i8a8_narrow_body(
    const uint8_t* __restrict__ Ap, const void* __restrict__ Sa,
    const uint8_t* __restrict__ Bp, const void* __restrict__ Sb,
    void* __restrict__ Y, void* __restrict__ C, unsigned int* __restrict__ Ctr,
    uint32_t rows, uint32_t cols, uint32_t nb,
    uint32_t a_ld, uint32_t b_ld, uint32_t sa_ld, uint32_t sb_ld, uint32_t ck) {
    constexpr uint32_t FN = NT * 16;              // B rows a block
    constexpr uint32_t FM = MW * 16;              // A rows a block

    // One buffer: two (74 KiB) would be over the 64 KiB limit, and decode waits on HBM anyway, so
    // the two-barrier structure is kept by the barrier at the loop foot. No LDS for A: a lane loads
    // its fragment bytes straight from global, so the tile needs 4 KiB of LDS instead of 38.
    __shared__ uint8_t s_b[FN * lds_pitch<FK>()];

    const uint32_t tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    // Split-K. `ck` is a multiple of both 128 (the scale block) and FK, and the launcher derives
    // ksplit from it, so every slice has work and starts on a scale boundary.
    const uint32_t kbeg = ck ? blockIdx.z * ck : 0u;
    const uint32_t kend = ck ? min(cols, kbeg + ck) : cols;
    if (kbeg >= kend) return;

    const uint32_t m0 = blockIdx.x * FM;
    const uint32_t n0 = blockIdx.y * FN;
    // Wave grid MW(M) x 1(N): a wave owns 16 A rows and all FN B rows.
    const uint32_t wm = wave * 16u, wn = 0;
    const uint32_t wrow0 = m0 + wm;
    /* SB: the K extent of one scale on both sides. 128, or 256 at IQ8R's group
     * (R4D_I8_GROUP_WIDE), whose int32 sums then run over two rotation blocks before one fold
     * (|sum| <= 256 * 127 * 127 < 2^24, exact in the f32 conversion). The staged tile must not
     * be wider than the group's two halves meet in: FK 256 with SB 256 folds once a tile. */
    static_assert(SB == kBlock || (SB == 256u && FK == 256u),
                  "a 256-wide scale group is the tile's at the 256-byte K step");

    f8v raw[NT], out[NT];
#pragma unroll
    for (uint32_t j = 0; j < NT; ++j) { raw[j] = acc_zero(); out[j] = acc_zero(); }

    // ---- staging assignment (a bandwidth decision) ------------------------------------------------
    //
    // A thread stages one 32-byte granule pair, and the threads sharing a row are consecutive, so
    // `kTPR` threads cover a row and one wave load asks for `32 * 32 / kTPR` rows of `kTPR * 32`
    // contiguous bytes. Streaming 5120-byte rows on gfx1201:
    //
    //     threads per row    2         4         8        16        32
    //     GB/s             422       626       633       635       636      (plain stream: 638)
    //
    // Two threads per row leaves a third of the bandwidth unused; four recover it. kTPR = FK/32 is 8
    // on the 256-byte K tile (fetch-bound). A pass covers blockDim/kTPR rows.
    constexpr uint32_t kSeg = 32;                       // bytes a thread stages, contiguous
    constexpr uint32_t kTPR = FK / kSeg;                // threads covering one row
    constexpr uint32_t kRPP = (MW * kWave) / kTPR;      // rows one pass covers
    // Fragment-order supertiles per staged K tile: one 32-byte load per lane, four fragments each
    // (see r4d_fp8_frag.h).
    constexpr uint32_t kAF  = FK / r4d_fp8::kSuperK;
    constexpr uint32_t kBP  = (FN + kRPP - 1) / kRPP;   // passes over the B tile
    static_assert(kTPR >= 1 && kRPP >= 1, "FK must be at least 32 B and no wider than the block");

    const uint32_t sn = tid / kTPR, sk = (tid % kTPR) * kSeg;

    const uint8_t* bsrc = Bp + (size_t)(n0 + sn) * b_ld + sk;
    // A as fragments: a wave owns one 16-row weight tile, so its A operand for 64 k is this lane's
    // 32 bytes. `ksuper` is the plane's tile stride; `arow` is out of range only when N is not a
    // multiple of FM.
    const uint32_t ksuper = cols / r4d_fp8::kSuperK;
    const uint32_t arow   = wrow0 / 16u;
    const bool     alive  = wrow0 < rows;
    const uint8_t* afrag  = Ap + (size_t)lane * r4d_fp8::kLaneBytes;

    // One K tile ahead in registers: the load for tile c0+FK is issued before tile c0's WMMA and
    // consumed after it, hiding memory latency under arithmetic. `sk` is the same column for every
    // pass, so only row existence varies per pass.
    const bool k_live = Full || (kbeg + sk + kSeg <= cols);
    /* `pf` is read straight from registers by the mma loop, so its prefetch goes to `pfn` and the
     * loop foot rotates them; prefetching into `pf` would overwrite the current tile (a bug hidden
     * whenever split-K gives a block only one K iteration). */
    Stage8 pb[kBP];
    Stage8 pf[kAF], pfn[kAF];
#pragma unroll
    for (uint32_t p = 0; p < kBP; ++p) {
        const uint32_t r = sn + p * kRPP;
        pb[p] = stage8_load(bsrc + (size_t)p * kRPP * b_ld + kbeg,
                            k_live && r < FN && (Full || (n0 + r) < nb));
    }
#pragma unroll
    for (uint32_t p = 0; p < kAF; ++p) {
        const uint32_t st = kbeg / r4d_fp8::kSuperK + p;
        pf[p] = stage8_load(
            afrag + (size_t)(arow * ksuper + st) * r4d_fp8::kTileBytes, alive && st < ksuper);
    }

    /* The fold's scales are staged through LDS one K tile ahead, beside the B tile. A fold that
     * loaded its own scales after the next tile's prefetch was issued would wait for that whole
     * prefetch (loads return in order), twice a tile at FK = 256. Instead each thread loads one
     * weight-scale dword and one activation scale of tile c0+FK with its B prefetch (a few each
     * only in the selftest's one- and two-wave pins) and stores them with the B tile at the top of
     * the next pass, so a fold reads LDS. That costs two registers a thread; holding a tile's
     * scales per lane (8 + 2*NT registers) spills at the decode shapes' register pins. The staged
     * values are the ones a direct load reads, so results are bit-identical. A dead wave's
     * scales read as 0; its rows are never stored.
     *
     * A tile holds kFolds = FK / SB scale blocks, and the fold at `ks` uses block ks / SB of its
     * tile. s_ws: each wave's 16 bf16 row scales a block, [MW][kFolds][8] dwords (the tile-major
     * plane). s_as: each B row's f32 scale a block, [kFolds][FN]. */
    constexpr uint32_t kFolds = (FK + SB - 1) / SB;
    constexpr uint32_t kWS = MW * kFolds * 8u;
    constexpr uint32_t kAS = kFolds * FN;
    constexpr uint32_t kWSPer = (kWS + MW * kWave - 1) / (MW * kWave);
    constexpr uint32_t kASPer = (kAS + MW * kWave - 1) / (MW * kWave);
    __shared__ __attribute__((aligned(16))) uint32_t s_ws[kWS];
    __shared__ float s_as[kAS];
    const uint32_t nkb8 = (cols + SB - 1) / SB;
    auto load_ws = [&](uint32_t c, uint32_t i) -> uint32_t {
        if (i >= kWS) return 0u;
        const uint32_t tr = (m0 + (i / (kFolds * 8u)) * 16u) / 16u;
        const uint32_t kb = c / SB + (i / 8u) % kFolds;
        return ((Full || tr * 16u < rows) && kb < nkb8)
            ? ((const uint32_t*)Sa)[((size_t)tr * nkb8 + kb) * 8u + i % 8u] : 0u;
    };
    auto load_as = [&](uint32_t c, uint32_t i) -> float {
        if (i >= kAS) return 0.0f;
        const uint32_t tok = n0 + i % FN, kb = c / SB + i / FN;
        return ((Full || tok < nb) && kb < nkb8) ? ((const float*)Sb)[(size_t)tok * sb_ld + kb]
                                                 : 0.0f;
    };
    uint32_t qws[kWSPer];
    float qas[kASPer];
    auto load_q = [&](uint32_t c) {
#pragma unroll
        for (uint32_t r = 0; r < kWSPer; ++r) qws[r] = load_ws(c, tid + r * MW * kWave);
#pragma unroll
        for (uint32_t r = 0; r < kASPer; ++r) qas[r] = load_as(c, tid + r * MW * kWave);
    };
    load_q(kbeg);
    // The B rows this lane owns within the tile, one per N tile (column `frag_c` of each of its NT
    // accumulators, 16 apart). A per-B-row scale must be looked up for each, not just the first.
    const uint32_t bl0 = wn + frag_c(lane);

    for (uint32_t c0 = kbeg; c0 < kend; c0 += FK) {
#pragma unroll
        for (uint32_t p = 0; p < kBP; ++p) {
            const uint32_t r = sn + p * kRPP;
            if (r < FN) stage8_store<FK>(s_b, r, sk, pb[p]);
        }
#pragma unroll
        for (uint32_t r = 0; r < kWSPer; ++r)
            if (tid + r * MW * kWave < kWS) s_ws[tid + r * MW * kWave] = qws[r];
#pragma unroll
        for (uint32_t r = 0; r < kASPer; ++r)
            if (tid + r * MW * kWave < kAS) s_as[tid + r * MW * kWave] = qas[r];
        lds_barrier();
        const uint32_t c1 = c0 + FK;
        if (c1 < kend) {
            const bool live = Full || (c1 + sk + kSeg <= cols);
#pragma unroll
            for (uint32_t p = 0; p < kBP; ++p) {
                const uint32_t r = sn + p * kRPP;
                if (r < FN)
                    pb[p] = stage8_load(bsrc + (size_t)p * kRPP * b_ld + c1,
                                        live && (Full || (n0 + r) < nb));
            }
#pragma unroll
            for (uint32_t p = 0; p < kAF; ++p) {
                const uint32_t st = c1 / r4d_fp8::kSuperK + p;
                pfn[p] = stage8_load(
                    afrag + (size_t)(arow * ksuper + st) * r4d_fp8::kTileBytes,
                    alive && st < ksuper);
            }
            load_q(c1);
        }

#pragma unroll
        for (uint32_t ks = 0; ks < FK; ks += kK) {
            // A comes from registers: the 32 bytes this lane loaded for the 64-k supertile are its
            // four fragments (+0, +8, +16, +24). `ks` is constant after unrolling, so the selection
            // folds away.
            const i2v af = frag_of(pf[ks / r4d_fp8::kSuperK], (ks % r4d_fp8::kSuperK) / 16u);
            i2v bf[NT];
#pragma unroll
            for (uint32_t j = 0; j < NT; ++j) bf[j] = frag<FK>(s_b, wn + j * 16, ks, lane);
#pragma unroll
            for (uint32_t j = 0; j < NT; ++j) raw[j] = mma_i8(af, bf[j], raw[j]);

            // End of a scale group: fold both scales in and reset. Inside the ks loop because at
            // FK = 256 one staged tile spans two 128-wide groups.
            //
            // `c0` is a runtime value, so the compiler if-converts this test at every unrolled ks.
            // Gating it at the compile-time-known positions is legal and byte-identical but raises
            // the register live range of the fold; see libr4d/isa/README.md.
            if ((c0 + ks + kK) % SB == 0 || c0 + ks + kK >= kend) {
                /* This tile's scale block for `ks`, staged with the tile. */
                const uint32_t f = ks / SB < kFolds ? ks / SB : kFolds - 1u;
                // A is the int8 weight with a bf16 scale per row. A lane's eight accumulator slots
                // are eight consecutive rows of one 16-row tile, adjacent in the tile-major
                // [N/16][K/SB][16] plane: one 16-byte load. B is the activation.
                float wsr[8];
                {
                    const uint4 w8 =
                        *(const uint4*)&s_ws[(wave * kFolds + f) * 8u + (lane >> 4) * 4u];
                    const uint32_t d[4] = { w8.x, w8.y, w8.z, w8.w };
#pragma unroll
                    for (uint32_t t = 0; t < 8; ++t)
                        wsr[t] = bscale((uint16_t)(d[t / 2] >> (16 * (t % 2))));
                }
#pragma unroll
                for (uint32_t j = 0; j < NT; ++j) {
                    const float s = s_as[f * FN + bl0 + j * 16u];
#pragma unroll
                    for (uint32_t t = 0; t < 8; ++t) {
                        out[j][t] += acc_i32(raw[j][t]) * (wsr[t] * s);
                        raw[j][t] = 0.0f;
                    }
                }
            }
        }
        // Wait until every wave has finished reading before the tile and its scales are
        // overwritten. The prefetched fragments become current.
#pragma unroll
        for (uint32_t p = 0; p < kAF; ++p) pf[p] = pfn[p];
        lds_barrier();
    }

    // Split-K writes an f32 partial plane; without it the store is the final bf16 C.
    float* const part = ck ? (float*)Y + (size_t)blockIdx.z * rows * nb : nullptr;
    uint16_t* const c16 = (uint16_t*)Y;

    const uint32_t c = frag_c(lane);
    /* ---- eight consecutive elements in one store ---------------------------------------------
     *
     * `acc_row(lane, t)` is `(lane>>4)*8 + t`, so with the output index `col * rows + r` a lane's
     * eight slots are eight consecutive addresses in one 16-byte piece; one store instead of eight
     * removes the epilogue's M-proportional cost. Bit-identical. Requires `rows` % 8 == 0 for
     * 16-byte alignment (`r` is already a multiple of 8). */
    const bool vec8 = (rows & 7u) == 0u;
    /* C's row pitch: the output and the split-K partial plane are dense at N. */
    const uint32_t cld = rows;
    /* The split-K and vec8 tests are hoisted out of the store loop as template arguments;
     * otherwise the compiler keeps a compare and branch at every store and assembles the vec8
     * words from register halves. */
    auto store = [&](auto split, auto v8) {
        constexpr bool CK = decltype(split)::value;
        constexpr bool V8 = decltype(v8)::value;
#pragma unroll
        for (uint32_t j = 0; j < NT; ++j) {
            const uint32_t col = n0 + wn + j * 16 + c;
            if (!Full && col >= nb) continue;
            const uint32_t rb = m0 + wm;
            const uint32_t r0 = rb + acc_row(lane, 0);
            f8v ov = out[j];
            if (V8 && (Full || r0 + 8u <= rows)) {
                const size_t o = (size_t)col * cld + r0;
                if constexpr (CK) {
                    __attribute__((aligned(16))) float pv[8];
#pragma unroll
                    for (uint32_t t = 0; t < 8; ++t) pv[t] = ov[t];
                    *(uint4*)(part + o)     = *(const uint4*)pv;
                    *(uint4*)(part + o + 4) = *(const uint4*)(pv + 4);
                } else {
                    /* Packed in whole registers (bf16x2_rne, f32_to_bf16's bits); a
                     * uint16_t[8] would be assembled from register halves. */
                    *(uint4*)(c16 + o) = make_uint4(bf16x2_rne(ov[0], ov[1]), bf16x2_rne(ov[2], ov[3]),
                                                    bf16x2_rne(ov[4], ov[5]), bf16x2_rne(ov[6], ov[7]));
                }
                continue;
            }
#pragma unroll
            for (uint32_t t = 0; t < 8; ++t) {
                const uint32_t r = rb + acc_row(lane, t);
                if (!Full && r >= rows) continue;
                // A held the weight, so [r][col] is [N][M] and C is [M][N].
                const size_t o = (size_t)col * cld + r;
                if constexpr (CK) part[o] = ov[t];
                else              c16[o]  = f32_to_bf16(ov[t]);
            }
        }
    };
    if (vec8) {
        if (ck) store(std::true_type{}, std::true_type{});
        else    store(std::false_type{}, std::true_type{});
    } else {
        if (ck) store(std::true_type{}, std::false_type{});
        else    store(std::false_type{}, std::false_type{});
    }

    // ---- split finisher ---------------------------------------------------------------------------
    //
    // Dependent dispatches cost ~2.8 us each on this part (2.3 in a hipGraph), so a separate reduce
    // launch per split GEMM is expensive. Instead the last z block of a column reduces it:
    // `ctr[blockIdx.x]` counts arrivals, and the block that reaches gridDim.z resets it and sums.
    // The z loop runs in fixed ascending order with no atomic on an accumulator, so the result is
    // bit-identical to the separate reduce and deterministic.
    //
    // The counters are a small allocation keyed on (stream, output) (`split_ctr`), not the caller's
    // scratch, which other ops overwrite. The self-reset keeps them zero, which is sound only while
    // launches sharing a counter block never overlap; see split_ctr.
    if (ck && Ctr) {
        // Every thread's stores must be visible device-wide before the arrival is published: a
        // per-thread fence, then the barrier.
        __threadfence();
        __syncthreads();
        __shared__ unsigned int s_arrived;
        if (tid == 0)
            s_arrived = __hip_atomic_fetch_add(&Ctr[blockIdx.x], 1u, __ATOMIC_ACQ_REL,
                                               __HIP_MEMORY_SCOPE_AGENT);
        lds_barrier();
        if (s_arrived + 1u == gridDim.z) {
            if (tid == 0)
                __hip_atomic_store(&Ctr[blockIdx.x], 0u, __ATOMIC_RELAXED,
                                   __HIP_MEMORY_SCOPE_AGENT);
            __threadfence();                       // acquire the other slices' partials
            // This block owns A rows [m0, m0+FM) and all nb output columns, exactly what the stores
            // above wrote.
            const uint32_t rlo = m0, rhi = min(m0 + FM, rows);
            const float* const w0 = (const float*)Y;
            uint16_t* const cy = (uint16_t*)C;
            /* Consecutive threads take consecutive weight rows, which are adjacent in a
             * partial plane ([nb][rows]): four rows a thread as one 16-byte load, kFinU quads in
             * flight at each z. Walking the token index fastest would put consecutive threads
             * `rows` floats apart, a cache line and a round trip per element. Both branches sum
             * each element from 0.0f in ascending z, so they are bit-identical. */
            const uint32_t nr = rhi - rlo;
            const size_t zs = (size_t)rows * nb;
            if ((rows & 3u) == 0u && (nr & 3u) == 0u && ((uintptr_t)C & 7u) == 0u
                && ((uintptr_t)Y & 15u) == 0u) {
                constexpr uint32_t kFinU = 4;
                const uint32_t nq = nr / 4u, total = nq * nb;
                for (uint32_t b = tid; b < total; b += kFinU * MW * kWave) {
                    size_t o[kFinU];
                    float4 acc[kFinU];
#pragma unroll
                    for (uint32_t u = 0; u < kFinU; ++u) {
                        const uint32_t idx = b + u * MW * kWave;
                        o[u] = idx < total ? (size_t)(idx / nq) * rows + rlo + (idx % nq) * 4u : 0u;
                        acc[u] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    }
                    for (uint32_t z = 0; z < gridDim.z; ++z) {
                        float4 v[kFinU];
#pragma unroll
                        for (uint32_t u = 0; u < kFinU; ++u)
                            v[u] = b + u * MW * kWave < total ? *(const float4*)(w0 + z * zs + o[u])
                                                              : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
                        for (uint32_t u = 0; u < kFinU; ++u) {
                            acc[u].x += v[u].x; acc[u].y += v[u].y;
                            acc[u].z += v[u].z; acc[u].w += v[u].w;
                        }
                    }
#pragma unroll
                    for (uint32_t u = 0; u < kFinU; ++u) {
                        if (b + u * MW * kWave >= total) continue;
                        *(uint2*)(cy + o[u]) = make_uint2(bf16x2_rne(acc[u].x, acc[u].y),
                                                          bf16x2_rne(acc[u].z, acc[u].w));
                    }
                }
            } else {
                for (uint32_t idx = tid; idx < nr * nb; idx += MW * kWave) {
                    const size_t o = (size_t)(idx / nr) * rows + rlo + idx % nr;
                    float acc = 0.0f;
                    for (uint32_t z = 0; z < gridDim.z; ++z) acc += w0[z * zs + o];
                    cy[o] = f32_to_bf16(acc);
                }
            }
        }
    }
}

#define R4D_NARROW_ARGS Ap, Sa, Bp, Sb, Y, C, Ctr, rows, cols, nb, a_ld, b_ld, sa_ld, sb_ld, ck
#define R4D_NARROW_PARAMS                                                                      \
    const uint8_t* __restrict__ Ap, const void* __restrict__ Sa,                               \
    const uint8_t* __restrict__ Bp, const void* __restrict__ Sb,                               \
    void* __restrict__ Y, void* __restrict__ C, unsigned int* __restrict__ Ctr,                \
    uint32_t rows, uint32_t cols, uint32_t nb,                                                 \
    uint32_t a_ld, uint32_t b_ld, uint32_t sa_ld, uint32_t sb_ld, uint32_t ck
template <bool Full, uint32_t NT, uint32_t MW, uint32_t FK, uint32_t SB = kBlock>
__global__ __launch_bounds__(MW * kWave) R4D_WAVES(narrow_waves(Full, NT, MW, FK))
void gemm_i8a8_narrow_kernel(R4D_NARROW_PARAMS) {
    gemm_i8a8_narrow_body<Full, NT, MW, FK, SB>(R4D_NARROW_ARGS);
}
template <bool Full, uint32_t NT, uint32_t MW, uint32_t FK, uint32_t SB = kBlock>
__global__ __launch_bounds__(MW * kWave) R4D_WAVES(narrow_waves(Full, NT, MW, FK))
void r4dchain_gemm_i8a8_narrow(R4D_NARROW_PARAMS) {
    r4d_chain_wait();
    gemm_i8a8_narrow_body<Full, NT, MW, FK, SB>(R4D_NARROW_ARGS);
    r4d_chain_done();
}
#undef R4D_NARROW_PARAMS
#undef R4D_NARROW_ARGS

// ---- the K-parallel int8 tile: M <= 16 ---------------------------------------------------------
//
// The narrow tile walks a wave down all of K, and a weight of few rows fills the card only through
// split-K: partial planes in global scratch and a finisher behind arrival counters. That holds an
// int8 GEMM near 18 us at K = 2560 whatever its rows (256 rows: 18.5 us, where the IQR 16-token
// tile takes 5). Here a block is one 16-row weight tile and its KW waves stride K by scale group
// (wave w takes groups w, w + KW, ..), as the IQR tile's do: the weight's fragments and the
// activation's are read straight from global memory, a group's int32 sums fold once with its
// (row, group) and (token, group) scales, and the waves' partials meet in LDS in ascending wave
// order. No scratch, no counters and no block barrier in the K loop. A block multiplies its weight
// tile against NT token tiles of sixteen; token columns past M read token M - 1 and are not stored. The sum order is this tile's own (per wave, then across waves,
// whatever N and M are), so its output is the product within f32 rounding, not the narrow tile's
// bytes.
#define R4D_I8KPAR_PARAMS                                                                      \
    const uint8_t* __restrict__ Ap, const uint16_t* __restrict__ Sa,                           \
    const int8_t* __restrict__ Bp, const float* __restrict__ Sb, uint16_t* __restrict__ C,     \
    uint32_t rows, uint32_t cols, uint32_t M, uint32_t b_ld, uint32_t sb_ld

typedef uint32_t r4d_u32x4_a8 __attribute__((ext_vector_type(4), aligned(8)));

/* Unpack four 16-byte activation loads (h=0 owns even 16-K steps, h=1 owns odd 16-K steps) into
 * eight WMMA B fragments via four v_permlanex16 swaps, halving activation VMEM load instructions
 * while keeping the exact same fragment register mapping. */
__device__ __forceinline__ void kpar_unpack_b(const r4d_u32x4 (&v)[4], uint32_t h, i2v (&bf)[8]) {
#pragma unroll
    for (uint32_t p = 0u; p < 4u; ++p) {
        const uint32_t s0 = h ? v[p][0] : v[p][2];
        const uint32_t s1 = h ? v[p][1] : v[p][3];
        const uint32_t r0 = r4d_xor_lane_u32<16>(s0);
        const uint32_t r1 = r4d_xor_lane_u32<16>(s1);
        bf[2u * p][0]      = (int)(h ? r0 : v[p][0]);
        bf[2u * p][1]      = (int)(h ? r1 : v[p][1]);
        bf[2u * p + 1u][0] = (int)(h ? v[p][2] : r0);
        bf[2u * p + 1u][1] = (int)(h ? v[p][3] : r1);
    }
}

__device__ __forceinline__ f8v kpar_wmma_128(const Stage8 (&a)[2], const r4d_u32x4 (&v)[4],
                                             uint32_t h, f8v acc) {
#pragma unroll
    for (uint32_t p = 0u; p < 4u; ++p) {
        const uint32_t s0 = h ? v[p][0] : v[p][2];
        const uint32_t s1 = h ? v[p][1] : v[p][3];
        const uint32_t r0 = r4d_xor_lane_u32<16>(s0);
        const uint32_t r1 = r4d_xor_lane_u32<16>(s1);
        i2v b0, b1;
        b0[0] = (int)(h ? r0 : v[p][0]);
        b0[1] = (int)(h ? r1 : v[p][1]);
        b1[0] = (int)(h ? v[p][2] : r0);
        b1[1] = (int)(h ? v[p][3] : r1);
        acc = mma_i8(frag_of(a[p >> 1], (p & 1u) * 2u),      b0, acc);
        acc = mma_i8(frag_of(a[p >> 1], (p & 1u) * 2u + 1u), b1, acc);
    }
    return acc;
}

/* Fold a 128-K biased int32 accumulator (started at kRbBias = 0x4B400000) into f32 `dst`.
 * Folding two elements per iteration lets mul/sub/fma pair into VOPD on gfx1201 while keeping
 * temporary VGPR usage to 4 registers and staying bit-exact to (float)sum for |sum| < 2^22. */
template <bool INIT = false>
__device__ __forceinline__ void kpar_fold_128(f8v& dst, const f8v& raw, const r4d_u32x4& q,
                                              float as) {
#pragma unroll
    for (uint32_t t = 0u; t < 4u; ++t) {
        const float s0 = __uint_as_float(q[t] << 16) * as;
        const float s1 = __uint_as_float(q[t] & 0xFFFF0000u) * as;
        const float r0 = raw[2u * t] - kRbBiasF;
        const float r1 = raw[2u * t + 1u] - kRbBiasF;
        dst[2u * t]      = __builtin_fmaf(r0, s0, INIT ? 0.0f : dst[2u * t]);
        dst[2u * t + 1u] = __builtin_fmaf(r1, s1, INIT ? 0.0f : dst[2u * t + 1u]);
    }
}

/* Waves per SIMD for the K-parallel tile (R4D_WAVES): sizes the register budget to the live
 * double-buffered operand/scale state plus NT accumulators (SB 128 folds each token tile in place
 * with one 8-VGPR raw accumulator; SB 256 keeps NT raw accumulators across its two 128-K units;
 * SINGLE drops the next-group double buffers when each wave owns exactly one scale group). Targets
 * are rounded to multiples achievable at the block's wave count on a 4-SIMD WGP. */
constexpr uint32_t kpar_waves(uint32_t sb, uint32_t nt, uint32_t kw = 4u, bool single = false) {
    if (single) return nt == 1u ? 12u : nt <= 3u ? 9u : 6u;
    if (kw == 8u) return nt <= 2u ? 10u : 5u;
    if (sb == kBlock)
        return nt <= 2u ? 10u : 5u;
    return nt == 1u ? 10u : nt == 2u ? 9u : nt == 3u ? 8u : 7u;
}

/* Waves per SIMD for paired 2-tile-per-wave K-parallel blocks (gemm_i8_kpar2_kernel). */
constexpr uint32_t kpar2_waves(uint32_t kw, uint32_t nt) {
    if (kw >= 24u) return 6u;
    if (kw >= 16u) return nt <= 2u ? 8u : 6u;
    if (kw >= 12u) return nt == 1u ? 9u : 6u;
    return 6u;
}

/* Waves per SIMD for 2*KW-wave K-parallel blocks (gated and quant_fp8): sized to both the register
 * budget and the WGP wave/LDS granularity of a 2*KW-wave workgroup so every (KW, NT) stays at zero
 * spills without giving up LDS-capped occupancy. */
constexpr uint32_t kpar_waves_2x(uint32_t kw, uint32_t nt) {
    if (kw >= 12u) return nt <= 2u ? 6u : 5u;
    if (kw >= 8u)  return nt <= 2u ? 8u : 5u;
    if (kw == 1u)  return nt == 1u ? 10u : nt == 2u ? 7u : 5u;
    return nt == 1u ? 10u : nt == 2u ? 8u : 5u;
}

/* K-parallel group accumulation over one 16-row weight tile `rt` for K-slice wave `kw_id`.
 *
 * VMEM loads return in FIFO order on gfx12, so a group's weight and activation scales are
 * prefetched alongside its weight and first token tile, ahead of the next unit's loads, and every
 * remaining token tile of the current unit is issued before the next unit's weight/scale prefetch.
 * Activation fragments load four 16-byte chunks per token tile and redistribute odd/even k-steps
 * via v_permlanex16 (half the activation VMEM load instructions). For chained launches the static
 * weight and weight-scale loads for the first group are issued before r4d_chain_wait_vec() so they
 * overlap the predecessor's tail while activation reads stay strictly behind the acquire. */
template <uint32_t KW, uint32_t SB, uint32_t NT, bool SINGLE = false, class CH = R4dUnchained>
__device__ __forceinline__ void gemm_i8_kpar_accum(
    const uint8_t* __restrict__ Ap, const uint16_t* __restrict__ Sa,
    const int8_t* __restrict__ Bp, const float* __restrict__ Sb,
    uint32_t cols, uint32_t M, uint32_t b_ld, uint32_t sb_ld,
    uint32_t rt, uint32_t kw_id, uint32_t lane, f8v (&out)[NT]) {
    static_assert(!SINGLE || SB == kBlock, "single-group K-parallel path requires SB == 128");
    constexpr uint32_t kUG = SB / kBlock;   /* 128-K units a scale group */
    const uint32_t ngrp = cols / SB;
    const uint32_t ksuper = cols / r4d_fp8::kSuperK;
    /* Token tile j is tokens 16 j .. 16 j + 15; a column past M reads token M - 1. */
    const uint32_t col = frag_c(lane);
    const uint32_t h = lane >> 4;
    /* Keep per-lane offsets in 32-bit VGPRs against uniform 64-bit SGPR bases so global loads
     * use SADDR addressing without 64-bit vector pointer arithmetic. */
    const uint32_t aoff = lane * r4d_fp8::kLaneBytes;
    const uint32_t saoff = acc_row(lane, 0) * (uint32_t)sizeof(uint16_t);
    uint32_t xoff[NT];
    uint32_t xsoff[NT];
#pragma unroll
    for (uint32_t j = 0; j < NT; ++j) {
        const uint32_t tok = min(j * 16u + col, M - 1u);
        xoff[j] = tok * b_ld + h * 16u;
        xsoff[j] = tok * sb_ld * (uint32_t)sizeof(float);
    }

    const uint8_t* const abase = Ap + (size_t)rt * ksuper * r4d_fp8::kTileBytes;
    const uint16_t* const sabase = Sa + (size_t)rt * ngrp * 16u;

    /* Unit u of the tile: the weight's two 64-K supertiles, a token tile's four 16-byte loads. */
    auto aload = [&](uint32_t u, Stage8 (&a)[2]) {
        const uint8_t* const base = abase + (size_t)(2u * u) * r4d_fp8::kTileBytes;
#pragma unroll
        for (uint32_t p = 0; p < 2u; ++p) {
            const uint8_t* const src = base + (size_t)p * r4d_fp8::kTileBytes + aoff;
            const r4d_u32x4 v = __builtin_nontemporal_load((const r4d_u32x4*)src);
            const r4d_u32x4 w = __builtin_nontemporal_load((const r4d_u32x4*)(src + 16));
            a[p].v = StageU4(v[0], v[1], v[2], v[3]);
            a[p].w = StageU4(w[0], w[1], w[2], w[3]);
        }
    };
    auto bload = [&](uint32_t j, uint32_t u, r4d_u32x4 (&b)[4]) {
        const uint8_t* const base = (const uint8_t*)Bp + (size_t)u * kBlock;
#pragma unroll
        for (uint32_t p = 0u; p < 4u; ++p)
            b[p] = *(const r4d_u32x4_a8*)(base + xoff[j] + p * 32u);
    };
    /* The lane's eight rows' bf16 scales of group g are consecutive in the tile-major plane
     * (one 16-byte load), paired with each token tile's f32 activation scale for group g. */
    auto saload = [&](uint32_t g) -> r4d_u32x4 {
        const uint8_t* const sa_g = (const uint8_t*)(sabase + (size_t)g * 16u);
        return *(const r4d_u32x4*)(sa_g + saoff);
    };
    auto sbload = [&](uint32_t g, float (&as)[NT]) {
        const uint8_t* const sb_g = (const uint8_t*)(Sb + g);
#pragma unroll
        for (uint32_t j = 0; j < NT; ++j)
            as[j] = *(const float*)(sb_g + xsoff[j]);
    };

    if constexpr (SINGLE) {
        constexpr uint32_t kBQ = NT > 1u ? 2u : 1u;
        Stage8 ac[2];
        r4d_u32x4 bq[kBQ][4];
        float asc[NT];
        aload(kw_id, ac);
        const r4d_u32x4 qc = saload(kw_id);
        if constexpr (CH::on) r4d_chain_wait_vec();
        bload(0u, kw_id, bq[0]);
        sbload(kw_id, asc);
#pragma unroll
        for (uint32_t j = 0u; j < NT; ++j) {
            if constexpr (NT > 1u) {
                if (j + 1u < NT) bload(j + 1u, kw_id, bq[(j + 1u) & 1u]);
            }
            const f8v raw = kpar_wmma_128(ac, bq[j & 1u], h, rb_first<1>());
            kpar_fold_128<true>(out[j], raw, qc, asc[j]);
        }
        return;
    }

    constexpr uint32_t kPfJ = NT >= 2u ? NT - 2u : 0u;

#pragma unroll
    for (uint32_t j = 0; j < NT; ++j) out[j] = acc_zero();

    if constexpr (kUG == 1u) {
        /* Every dispatcher guarantees ngrp >= KW (so kw_id < ngrp always); keeping the prologue
         * and loop-body prefetches unconditional avoids CFG joins with mismatched VMEM counts that
         * otherwise force s_wait_loadcnt 0 before the WMMA steps. */
        Stage8 abuf[2][2];
        r4d_u32x4 bq[2][4];
        r4d_u32x4 qbuf[2];
        float asbuf[2][NT];
        aload(kw_id, abuf[0]);
        qbuf[0] = saload(kw_id);
        if constexpr (CH::on) r4d_chain_wait_vec();
        bload(0u, kw_id, bq[0]);
        sbload(kw_id, asbuf[0]);

        auto step_ug1 = [&](auto par_c, uint32_t g, uint32_t gn, auto has_next_c) {
            constexpr uint32_t P = decltype(par_c)::value;
            constexpr uint32_t PN = P ^ 1u;
            constexpr bool kHasNext = decltype(has_next_c)::value;
#pragma unroll
            for (uint32_t j = 0u; j < NT; ++j) {
                const uint32_t bj = (P * NT + j) & 1u;
                const uint32_t bjn = bj ^ 1u;
                if constexpr (NT > 1u) {
                    if (j + 1u < NT) bload(j + 1u, g, bq[bjn]);
                }
                if constexpr (kHasNext) {
                    if (j == kPfJ) {
                        aload(gn, abuf[PN]);
                        qbuf[PN] = saload(gn);
                        if constexpr (NT == 1u) bload(0u, gn, bq[bjn]);
                        sbload(gn, asbuf[PN]);
                    }
                    if constexpr (NT > 1u) {
                        if (j + 1u == NT) bload(0u, gn, bq[bjn]);
                    }
                }
                const f8v raw = kpar_wmma_128(abuf[P], bq[bj], h, rb_first<1>());
                kpar_fold_128<false>(out[j], raw, qbuf[P], asbuf[P][j]);
                if constexpr (NT >= 3u) sched_barrier();
            }
        };

        uint32_t g = kw_id;
        for (; g + 2u * KW < ngrp; g += 2u * KW) {
            step_ug1(std::integral_constant<uint32_t, 0u>{}, g, g + KW, std::true_type{});
            step_ug1(std::integral_constant<uint32_t, 1u>{}, g + KW, g + 2u * KW, std::true_type{});
        }
        if (g + KW < ngrp) {
            step_ug1(std::integral_constant<uint32_t, 0u>{}, g, g + KW, std::true_type{});
            step_ug1(std::integral_constant<uint32_t, 1u>{}, g + KW, g + 2u * KW,
                     std::false_type{});
        } else if (g < ngrp) {
            step_ug1(std::integral_constant<uint32_t, 0u>{}, g, g + KW, std::false_type{});
        }
        return;
    }

    auto qload = [&](uint32_t g, r4d_u32x4& q, float (&as)[NT]) {
        q = saload(g);
        sbload(g, as);
    };
    constexpr uint32_t kBQ = NT > 1u ? 2u : 1u;
    const uint32_t nunit = cols / kBlock;
    Stage8 ac[2], an[2];
    r4d_u32x4 bq[kBQ][4], bn[4];
    r4d_u32x4 qc, qn;
    float asc[NT], asn[NT];
    if (kw_id < ngrp) {
        aload(kw_id * kUG, ac);
        qc = saload(kw_id);
    }
    if constexpr (CH::on) r4d_chain_wait_vec();
    if (kw_id < ngrp) {
        bload(0u, kw_id * kUG, bq[0]);
        sbload(kw_id, asc);
    }

    for (uint32_t g = kw_id; g < ngrp; g += KW) {
        f8v raw[NT];   /* int32 sums */
#pragma unroll
        for (uint32_t j = 0; j < NT; ++j) raw[j] = acc_zero();
#pragma unroll
        for (uint32_t h_u = 0; h_u < kUG; ++h_u) {
            const uint32_t u = g * kUG + h_u;
            const uint32_t un = h_u + 1u < kUG ? u + 1u : (g + KW) * kUG;
#pragma unroll
            for (uint32_t j = 0; j < NT; ++j) {
                if constexpr (NT > 1u) {
                    if (j + 1u < NT) bload(j + 1u, u, bq[(j + 1u) & 1u]);
                }
                if (j == kPfJ) {
                    if (un < nunit) {
                        aload(un, an);
                        if constexpr (NT == 1u) bload(0u, un, bn);
                    }
                    if (h_u + 1u == kUG && g + KW < ngrp) qload(g + KW, qn, asn);
                }
                if constexpr (NT > 1u) {
                    if (j + 1u == NT && un < nunit) bload(0u, un, bq[NT & 1u]);
                }
                raw[j] = kpar_wmma_128(ac, bq[j & 1u], h, raw[j]);
            }
            if (h_u + 1u < kUG) {
#pragma unroll
                for (uint32_t p = 0; p < 2u; ++p) ac[p] = an[p];
                if constexpr (NT == 1u) {
#pragma unroll
                    for (uint32_t p = 0; p < 4u; ++p) bq[0][p] = bn[p];
                } else if constexpr ((NT & 1u) != 0u) {
#pragma unroll
                    for (uint32_t p = 0; p < 4u; ++p) bq[0][p] = bq[1][p];
                }
            }
        }
#pragma unroll
        for (uint32_t j = 0; j < NT; ++j) {
            const float as = asc[j];
#pragma unroll
            for (uint32_t t = 0; t < 4u; ++t) {
                out[j][2 * t] = __builtin_fmaf(acc_i32(raw[j][2 * t]),
                                               __uint_as_float(qc[t] << 16) * as,
                                               out[j][2 * t]);
                out[j][2 * t + 1] = __builtin_fmaf(acc_i32(raw[j][2 * t + 1]),
                                                   __uint_as_float(qc[t] & 0xFFFF0000u) * as,
                                                   out[j][2 * t + 1]);
            }
        }
#pragma unroll
        for (uint32_t p = 0; p < 2u; ++p) ac[p] = an[p];
        if constexpr (NT == 1u) {
#pragma unroll
            for (uint32_t p = 0; p < 4u; ++p) bq[0][p] = bn[p];
        } else if constexpr ((NT & 1u) != 0u) {
#pragma unroll
            for (uint32_t p = 0; p < 4u; ++p) bq[0][p] = bq[1][p];
        }
        qc = qn;
#pragma unroll
        for (uint32_t j = 0; j < NT; ++j) asc[j] = asn[j];
    }
}

/* Paired 2-tile-per-wave K-parallel accumulation (SB == 128): one wave computes two consecutive
 * 16-row weight tiles `rt0` and `rt0 + 1` against the same activation fragments and scales,
 * halving activation L1/L2 traffic and sharing one v_permlanex16 unpack across both tiles while
 * ping-ponging `abuf[0..1]` between tiles with continuous HBM prefetch overlap. */
template <uint32_t KW, uint32_t NT, bool SINGLE = false, class CH = R4dUnchained>
__device__ __forceinline__ void gemm_i8_kpar2_accum(
    const uint8_t* __restrict__ Ap, const uint16_t* __restrict__ Sa,
    const int8_t* __restrict__ Bp, const float* __restrict__ Sb,
    uint32_t cols, uint32_t M, uint32_t b_ld, uint32_t sb_ld,
    uint32_t rt0, uint32_t kw_id, uint32_t lane, f8v (&out0)[NT], f8v (&out1)[NT]) {
    const uint32_t ngrp = cols / kBlock;
    const uint32_t ksuper = cols / r4d_fp8::kSuperK;
    const uint32_t col = frag_c(lane);
    const uint32_t h = lane >> 4;
    const uint32_t aoff = lane * r4d_fp8::kLaneBytes;
    const uint32_t saoff = acc_row(lane, 0) * (uint32_t)sizeof(uint16_t);
    uint32_t xoff[NT];
    uint32_t xsoff[NT];
#pragma unroll
    for (uint32_t j = 0u; j < NT; ++j) {
        const uint32_t tok = min(j * 16u + col, M - 1u);
        xoff[j] = tok * b_ld + h * 16u;
        xsoff[j] = tok * sb_ld * (uint32_t)sizeof(float);
    }

    const uint8_t* const abase0 = Ap + (size_t)rt0 * ksuper * r4d_fp8::kTileBytes;
    const uint8_t* const abase1 = abase0 + (size_t)ksuper * r4d_fp8::kTileBytes;
    const uint16_t* const sabase0 = Sa + (size_t)rt0 * ngrp * 16u;
    const uint16_t* const sabase1 = sabase0 + (size_t)ngrp * 16u;

    auto aload = [&](const uint8_t* abase, uint32_t u, Stage8 (&a)[2]) {
        const uint8_t* const base = abase + (size_t)(2u * u) * r4d_fp8::kTileBytes;
#pragma unroll
        for (uint32_t p = 0u; p < 2u; ++p) {
            const uint8_t* const src = base + (size_t)p * r4d_fp8::kTileBytes + aoff;
            const r4d_u32x4 v = __builtin_nontemporal_load((const r4d_u32x4*)src);
            const r4d_u32x4 w = __builtin_nontemporal_load((const r4d_u32x4*)(src + 16));
            a[p].v = StageU4(v[0], v[1], v[2], v[3]);
            a[p].w = StageU4(w[0], w[1], w[2], w[3]);
        }
    };
    auto bload = [&](uint32_t j, uint32_t u, r4d_u32x4 (&b)[4]) {
        const uint8_t* const base = (const uint8_t*)Bp + (size_t)u * kBlock;
#pragma unroll
        for (uint32_t p = 0u; p < 4u; ++p)
            b[p] = *(const r4d_u32x4_a8*)(base + xoff[j] + p * 32u);
    };
    auto saload = [&](const uint16_t* sabase, uint32_t g) -> r4d_u32x4 {
        const uint8_t* const sa_g = (const uint8_t*)(sabase + (size_t)g * 16u);
        return *(const r4d_u32x4*)(sa_g + saoff);
    };
    auto sbload = [&](uint32_t g, float (&as)[NT]) {
        const uint8_t* const sb_g = (const uint8_t*)(Sb + g);
#pragma unroll
        for (uint32_t j = 0u; j < NT; ++j)
            as[j] = *(const float*)(sb_g + xsoff[j]);
    };

    if constexpr (SINGLE) {
        constexpr uint32_t kBQ = NT > 1u ? 2u : 1u;
        Stage8 a0[2], a1[2];
        r4d_u32x4 bq[kBQ][4];
        float asc[NT];
        aload(abase0, kw_id, a0);
        const r4d_u32x4 q0 = saload(sabase0, kw_id);
        aload(abase1, kw_id, a1);
        const r4d_u32x4 q1 = saload(sabase1, kw_id);
        if constexpr (CH::on) r4d_chain_wait_vec();
        bload(0u, kw_id, bq[0]);
        sbload(kw_id, asc);
#pragma unroll
        for (uint32_t j = 0u; j < NT; ++j) {
            if constexpr (NT > 1u) {
                if (j + 1u < NT) bload(j + 1u, kw_id, bq[(j + 1u) & 1u]);
            }
            i2v bf[8];
            kpar_unpack_b(bq[j & 1u], h, bf);
            f8v r0 = rb_first<1>();
#pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks)
                r0 = mma_i8(frag_of(a0[ks >> 2], ks & 3u), bf[ks], r0);
            kpar_fold_128<true>(out0[j], r0, q0, asc[j]);
            f8v r1 = rb_first<1>();
#pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks)
                r1 = mma_i8(frag_of(a1[ks >> 2], ks & 3u), bf[ks], r1);
            kpar_fold_128<true>(out1[j], r1, q1, asc[j]);
        }
        return;
    }

#pragma unroll
    for (uint32_t j = 0u; j < NT; ++j) {
        out0[j] = acc_zero();
        out1[j] = acc_zero();
    }

    Stage8 abuf[2][2];
    r4d_u32x4 bq[2][4];
    r4d_u32x4 qbuf[2];
    float asbuf[2][NT];
    aload(abase0, kw_id, abuf[0]);
    qbuf[0] = saload(sabase0, kw_id);
    if constexpr (CH::on) r4d_chain_wait_vec();
    bload(0u, kw_id, bq[0]);
    sbload(kw_id, asbuf[0]);
    aload(abase1, kw_id, abuf[1]);
    qbuf[1] = saload(sabase1, kw_id);

    auto step2 = [&](auto par_c, uint32_t g, uint32_t gn, auto has_next_c) {
        constexpr uint32_t P = decltype(par_c)::value;
        constexpr uint32_t PN = P ^ 1u;
        constexpr bool kHasNext = decltype(has_next_c)::value;
#pragma unroll
        for (uint32_t j = 0u; j < NT; ++j) {
            const uint32_t bj = (P * NT + j) & 1u;
            const uint32_t bjn = bj ^ 1u;
            if constexpr (NT > 1u) {
                if (j + 1u < NT) bload(j + 1u, g, bq[bjn]);
            }
            i2v bf[8];
            kpar_unpack_b(bq[bj], h, bf);
            f8v r0 = rb_first<1>();
#pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks)
                r0 = mma_i8(frag_of(abuf[0][ks >> 2], ks & 3u), bf[ks], r0);
            kpar_fold_128<false>(out0[j], r0, qbuf[0], asbuf[P][j]);
            if constexpr (kHasNext) {
                if (j + 1u == NT) {
                    aload(abase0, gn, abuf[0]);
                    qbuf[0] = saload(sabase0, gn);
                    bload(0u, gn, bq[bjn]);
                    sbload(gn, asbuf[PN]);
                }
            }
            f8v r1 = rb_first<1>();
#pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks)
                r1 = mma_i8(frag_of(abuf[1][ks >> 2], ks & 3u), bf[ks], r1);
            kpar_fold_128<false>(out1[j], r1, qbuf[1], asbuf[P][j]);
            if constexpr (kHasNext) {
                if (j + 1u == NT) {
                    aload(abase1, gn, abuf[1]);
                    qbuf[1] = saload(sabase1, gn);
                }
            }
        }
    };

    uint32_t g = kw_id;
    for (; g + 2u * KW < ngrp; g += 2u * KW) {
        step2(std::integral_constant<uint32_t, 0u>{}, g, g + KW, std::true_type{});
        step2(std::integral_constant<uint32_t, 1u>{}, g + KW, g + 2u * KW, std::true_type{});
    }
    if (g + KW < ngrp) {
        step2(std::integral_constant<uint32_t, 0u>{}, g, g + KW, std::true_type{});
        step2(std::integral_constant<uint32_t, 1u>{}, g + KW, g + 2u * KW, std::false_type{});
    } else if (g < ngrp) {
        step2(std::integral_constant<uint32_t, 0u>{}, g, g + KW, std::false_type{});
    }
}

/* `rt` is the block's 16-row weight tile: its blockIdx.x, or its place in a slice of the
 * several-weight form (gemm_i8_kpar_multi_kernel). */
template <uint32_t KW, uint32_t SB, uint32_t NT, bool SINGLE = false, class CH = R4dUnchained>
__device__ __forceinline__ void gemm_i8_kpar_body(R4D_I8KPAR_PARAMS, uint32_t rt) {
    const uint32_t tid = threadIdx.x, lane = tid & (kWave - 1u);
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid / kWave);

    f8v out[NT];
    gemm_i8_kpar_accum<KW, SB, NT, SINGLE, CH>(Ap, Sa, Bp, Sb, cols, M, b_ld, sb_ld, rt, wave,
                                               lane, out);
    const uint32_t col = frag_c(lane);

    if constexpr (KW == 1u) {
#pragma unroll
        for (uint32_t j = 0u; j < NT; ++j) {
            const uint32_t tok = j * 16u + col;
            if (tok < M)
                *(uint4*)(C + (size_t)tok * rows + rt * 16u + acc_row(lane, 0)) =
                    make_uint4(bf16x2_rne(out[j][0], out[j][1]), bf16x2_rne(out[j][2], out[j][3]),
                               bf16x2_rne(out[j][4], out[j][5]), bf16x2_rne(out[j][6], out[j][7]));
        }
    } else {
        __shared__ float4 s_red[KW - 1u][NT][2][kWave];

        if constexpr (KW >= NT && NT > 1u) {
            /* Parallel epilogue: wave j (0..NT-1) keeps out[j] in registers, receives the other
             * KW-1 waves through s_red, and sums in ascending wave order so all NT tiles store
             * concurrently with identical rounding. */
#pragma unroll
            for (uint32_t j = 0u; j < NT; ++j) {
                if (wave != j) {
                    const uint32_t slot = (wave < j) ? wave : (wave - 1u);
                    s_red[slot][j][0][lane] =
                        make_float4(out[j][0], out[j][1], out[j][2], out[j][3]);
                    s_red[slot][j][1][lane] =
                        make_float4(out[j][4], out[j][5], out[j][6], out[j][7]);
                }
            }
            lds_barrier();
            if (wave >= NT) return;
            f8v mine = out[0];
#pragma unroll
            for (uint32_t j = 1u; j < NT; ++j)
                if (wave == j) mine = out[j];
            float4 a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 a1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (uint32_t w = 0u; w < KW; ++w) {
                float4 v0, v1;
                if (w == wave) {
                    v0 = make_float4(mine[0], mine[1], mine[2], mine[3]);
                    v1 = make_float4(mine[4], mine[5], mine[6], mine[7]);
                } else {
                    const uint32_t slot = (w < wave) ? w : (w - 1u);
                    v0 = s_red[slot][wave][0][lane];
                    v1 = s_red[slot][wave][1][lane];
                }
                a0.x += v0.x; a0.y += v0.y; a0.z += v0.z; a0.w += v0.w;
                a1.x += v1.x; a1.y += v1.y; a1.z += v1.z; a1.w += v1.w;
            }
            const uint32_t tok = wave * 16u + col;
            if (tok < M)
                *(uint4*)(C + (size_t)tok * rows + rt * 16u + acc_row(lane, 0)) =
                    make_uint4(bf16x2_rne(a0.x, a0.y), bf16x2_rne(a0.z, a0.w),
                               bf16x2_rne(a1.x, a1.y), bf16x2_rne(a1.z, a1.w));
            return;
        }

        if (wave != 0u) {
#pragma unroll
            for (uint32_t j = 0u; j < NT; ++j) {
                s_red[wave - 1u][j][0][lane] =
                    make_float4(out[j][0], out[j][1], out[j][2], out[j][3]);
                s_red[wave - 1u][j][1][lane] =
                    make_float4(out[j][4], out[j][5], out[j][6], out[j][7]);
            }
        }
        lds_barrier();
        if (wave != 0u) return;
#pragma unroll
        for (uint32_t j = 0u; j < NT; ++j) {
            float4 a0 = make_float4(0.0f + out[j][0], 0.0f + out[j][1],
                                    0.0f + out[j][2], 0.0f + out[j][3]);
            float4 a1 = make_float4(0.0f + out[j][4], 0.0f + out[j][5],
                                    0.0f + out[j][6], 0.0f + out[j][7]);
#pragma unroll
            for (uint32_t w = 1u; w < KW; ++w) {
                const float4 v0 = s_red[w - 1u][j][0][lane];
                const float4 v1 = s_red[w - 1u][j][1][lane];
                a0.x += v0.x; a0.y += v0.y; a0.z += v0.z; a0.w += v0.w;
                a1.x += v1.x; a1.y += v1.y; a1.z += v1.z; a1.w += v1.w;
            }
            const uint32_t tok = j * 16u + col;
            if (tok < M)
                *(uint4*)(C + (size_t)tok * rows + rt * 16u + acc_row(lane, 0)) =
                    make_uint4(bf16x2_rne(a0.x, a0.y), bf16x2_rne(a0.z, a0.w),
                               bf16x2_rne(a1.x, a1.y), bf16x2_rne(a1.z, a1.w));
        }
    }
}

// The kernel around the body, whose non-storing waves return after the fold: CH `r4dchain` is
// the chained form (r4d_chain.h). Unchained launches may pad grid.x past the 2048-wave cliff.
template <uint32_t KW, uint32_t SB, uint32_t NT, bool SINGLE, class CH>
__global__ __launch_bounds__(KW * kWave) R4D_WAVES(kpar_waves(SB, NT, KW, SINGLE))
void gemm_i8_kpar_kernel(R4D_I8KPAR_PARAMS) {
    if constexpr (!CH::on) {
        if (blockIdx.x >= (rows >> 4)) return;
    }
    gemm_i8_kpar_body<KW, SB, NT, SINGLE, CH>(Ap, Sa, Bp, Sb, C, rows, cols, M, b_ld, sb_ld,
                                              blockIdx.x);
    if constexpr (CH::on) r4d_chain_done();
}

/* Paired 2-tile-per-wave K-parallel kernel (SB == 128, unchained): each block owns 32 output rows
 * (`rt0 = 2 * blockIdx.x`, `rt0 + 1`) across KW waves (KW >= 8), halving activation L1/L2 traffic
 * and reducing both tiles and up to 2 token tiles per pass in parallel across 2..4 waves. */
template <uint32_t KW, uint32_t NT>
__global__ __launch_bounds__(KW * kWave) R4D_WAVES(kpar2_waves(KW, NT))
void gemm_i8_kpar2_kernel(R4D_I8KPAR_PARAMS) {
    const uint32_t bx = blockIdx.x;
    if (bx >= (rows >> 5)) return;
    constexpr uint32_t kRedT = (NT < 2u) ? NT : 2u;
    __shared__ float4 s_red[KW - 1u][2][kRedT][2][kWave];
    const uint32_t tid = threadIdx.x, lane = tid & (kWave - 1u);
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const uint32_t rt0 = bx * 2u;

    f8v out0[NT], out1[NT];
    gemm_i8_kpar2_accum<KW, NT, false, R4dUnchained>(Ap, Sa, Bp, Sb, cols, M, b_ld, sb_ld, rt0,
                                                     wave, lane, out0, out1);
    const uint32_t col = frag_c(lane);
    const uint32_t r0base = rt0 * 16u + acc_row(lane, 0);

    auto reduce_pass = [&](auto jbeg_c, auto jend_c) {
        constexpr uint32_t JB = decltype(jbeg_c)::value;
        constexpr uint32_t JE = decltype(jend_c)::value;
        constexpr uint32_t JC = JE - JB;
#pragma unroll
        for (uint32_t jj = 0u; jj < JC; ++jj) {
            const uint32_t own0 = jj * 2u;
            const uint32_t own1 = jj * 2u + 1u;
            if (wave != own0) {
                const uint32_t slot = (wave < own0) ? wave : (wave - 1u);
                s_red[slot][0][jj][0][lane] =
                    make_float4(out0[JB + jj][0], out0[JB + jj][1], out0[JB + jj][2], out0[JB + jj][3]);
                s_red[slot][0][jj][1][lane] =
                    make_float4(out0[JB + jj][4], out0[JB + jj][5], out0[JB + jj][6], out0[JB + jj][7]);
            }
            if (wave != own1) {
                const uint32_t slot = (wave < own1) ? wave : (wave - 1u);
                s_red[slot][1][jj][0][lane] =
                    make_float4(out1[JB + jj][0], out1[JB + jj][1], out1[JB + jj][2], out1[JB + jj][3]);
                s_red[slot][1][jj][1][lane] =
                    make_float4(out1[JB + jj][4], out1[JB + jj][5], out1[JB + jj][6], out1[JB + jj][7]);
            }
        }
        lds_barrier();
        if (wave < 2u * JC) {
            const uint32_t my_jj = wave >> 1;
            const uint32_t my_p  = wave & 1u;
            f8v mine = out0[JB];
            if (wave == 1u) mine = out1[JB];
            if constexpr (JC > 1u) {
                if (wave == 2u) mine = out0[JB + 1u];
                if (wave == 3u) mine = out1[JB + 1u];
            }
            float4 a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 a1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (uint32_t w = 0u; w < KW; ++w) {
                float4 v0, v1;
                if (w == wave) {
                    v0 = make_float4(mine[0], mine[1], mine[2], mine[3]);
                    v1 = make_float4(mine[4], mine[5], mine[6], mine[7]);
                } else {
                    const uint32_t slot = (w < wave) ? w : (w - 1u);
                    v0 = s_red[slot][my_p][my_jj][0][lane];
                    v1 = s_red[slot][my_p][my_jj][1][lane];
                }
                a0.x += v0.x; a0.y += v0.y; a0.z += v0.z; a0.w += v0.w;
                a1.x += v1.x; a1.y += v1.y; a1.z += v1.z; a1.w += v1.w;
            }
            const uint32_t tok = (JB + my_jj) * 16u + col;
            if (tok < M)
                *(uint4*)(C + (size_t)tok * rows + r0base + my_p * 16u) =
                    make_uint4(bf16x2_rne(a0.x, a0.y), bf16x2_rne(a0.z, a0.w),
                               bf16x2_rne(a1.x, a1.y), bf16x2_rne(a1.z, a1.w));
        }
        if constexpr (JE < NT) lds_barrier();
    };

    reduce_pass(std::integral_constant<uint32_t, 0u>{},
                std::integral_constant<uint32_t, kRedT>{});
    if constexpr (NT > kRedT) {
        reduce_pass(std::integral_constant<uint32_t, kRedT>{},
                    std::integral_constant<uint32_t, NT>{});
    }
}
#undef R4D_I8KPAR_PARAMS

/* Several int8 linears at one M and K in one launch (gemm_nt_q_multi): slice s owns blocks
 * [end[s-1], end[s]) of the grid, a block its 16-row weight tile, so each slice's bytes are the
 * K-parallel tile's for that linear alone. */
constexpr uint32_t kI8MultiMax = 5;
struct I8KparSlices {
    const uint8_t*  w[kI8MultiMax];
    const uint16_t* ws[kI8MultiMax];
    const int8_t*   a[kI8MultiMax];
    const float*    as[kI8MultiMax];
    uint16_t*       c[kI8MultiMax];
    uint32_t        rows[kI8MultiMax], a_ld[kI8MultiMax], sa_ld[kI8MultiMax], end[kI8MultiMax];
    uint32_t        n;
};

template <uint32_t KW, uint32_t SB, uint32_t NT, bool SINGLE, class CH>
__global__ __launch_bounds__(KW * kWave) R4D_WAVES(kpar_waves(SB, NT, KW, SINGLE))
void gemm_i8_kpar_multi_kernel(I8KparSlices S, uint32_t cols, uint32_t M) {
    const uint32_t b = blockIdx.x;
    if constexpr (!CH::on) {
        if (b >= S.end[S.n - 1u]) return;
    }
    uint32_t s = 0, beg = 0;
    while (s + 1u < S.n && b >= S.end[s]) beg = S.end[s++];
    gemm_i8_kpar_body<KW, SB, NT, SINGLE, CH>(S.w[s], S.ws[s], S.a[s], S.as[s], S.c[s], S.rows[s],
                                              cols, M, S.a_ld[s], S.sa_ld[s], b - beg);
    if constexpr (CH::on) r4d_chain_done();
}

/* Fused i8a8h gate_up (K-parallel 16-row tile) + SiLU + FWHT-128 + int8 group-128 quantisation:
 * block `rt` computes 16 gated columns (KW waves on gate tile `rt`, KW waves on up tile
 * `rt + ff/16`), writes bf16(silu(bf16(g)) * bf16(u)) into coalesced group-major scratch
 * `H[grp][tok][128]` (and optional `Yb`), and the 8th block of each 128-column group to arrive
 * runs r4d_fwht_wave<128> + q8_pack4<true> into `(Q, S)`. Eliminates the [M, 2*ff] bf16 plane and
 * gated_had_quant_i8g launch. */
template <uint32_t KW, uint32_t NT, class CH>
__global__ __launch_bounds__(2 * KW * kWave) R4D_WAVES(kpar_waves_2x(KW, NT))
void gemm_i8_kpar_gated_kernel(
    const uint8_t* __restrict__ Ap, const uint16_t* __restrict__ Sa,
    const int8_t* __restrict__ Bp, const float* __restrict__ Sb,
    uint16_t* __restrict__ H, uint16_t* __restrict__ Yb,
    uint8_t* __restrict__ Q, float* __restrict__ S,
    unsigned int* __restrict__ ctr,
    uint32_t ff, uint32_t cols, uint32_t M,
    uint32_t b_ld, uint32_t sb_ld, uint32_t q_ld, uint32_t s_ld, uint32_t y_ld) {
    /* Alias s_last with s_red (disjoint lifetimes across lds_barrier()) so KW=4 NT=4 and KW=8 NT=2
     * stay at 32 KiB LDS rather than spilling 4 bytes over the occupancy boundary. */
    __shared__ __attribute__((aligned(16))) union {
        float red[2][KW][NT][2][kWave][4];
        unsigned last;
    } smem;
    const uint32_t rt    = blockIdx.x;
    if constexpr (!CH::on) {
        if (rt >= (ff >> 4)) return;
    }
    const uint32_t tid   = threadIdx.x;
    const uint32_t lane  = tid & (kWave - 1u);
    const uint32_t wave  = __builtin_amdgcn_readfirstlane(tid >> 5);
    const uint32_t is_up = (wave >= KW) ? 1u : 0u;
    const uint32_t kw_id = is_up ? (wave - KW) : wave;
    const uint32_t wrt   = rt + (is_up ? (ff >> 4) : 0u);

    f8v out[NT];
    gemm_i8_kpar_accum<KW, kBlock, NT, false, CH>(Ap, Sa, Bp, Sb, cols, M, b_ld, sb_ld, wrt, kw_id,
                                                  lane, out);

#pragma unroll
    for (uint32_t j = 0; j < NT; ++j) {
        *(float4*)smem.red[is_up][kw_id][j][0][lane] =
            make_float4(out[j][0], out[j][1], out[j][2], out[j][3]);
        *(float4*)smem.red[is_up][kw_id][j][1][lane] =
            make_float4(out[j][4], out[j][5], out[j][6], out[j][7]);
    }
    lds_barrier();

    const uint32_t col = frag_c(lane);
    const bool yb_vec = Yb && ((y_ld & 7u) == 0u) && ((((uintptr_t)Yb) & 15u) == 0u);
    const uint32_t grp = rt >> 3;
    const uint32_t rbase = rt * 16u + acc_row(lane, 0);
    const uint32_t h_off = (rt & 7u) * 16u + acc_row(lane, 0);
    for (uint32_t j = wave; j < NT; j += 2u * KW) {
        const uint32_t tok = j * 16u + col;
        if (tok >= M) continue;
        float gv[8], uv[8];
#pragma unroll
        for (uint32_t h = 0; h < 2u; ++h) {
            float4 ga = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 ua = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (uint32_t w = 0; w < KW; ++w) {
                const float4 g4 = *(const float4*)smem.red[0][w][j][h][lane];
                const float4 u4 = *(const float4*)smem.red[1][w][j][h][lane];
                ga.x += g4.x; ga.y += g4.y; ga.z += g4.z; ga.w += g4.w;
                ua.x += u4.x; ua.y += u4.y; ua.z += u4.z; ua.w += u4.w;
            }
            gv[4 * h + 0] = ga.x; gv[4 * h + 1] = ga.y; gv[4 * h + 2] = ga.z; gv[4 * h + 3] = ga.w;
            uv[4 * h + 0] = ua.x; uv[4 * h + 1] = ua.y; uv[4 * h + 2] = ua.z; uv[4 * h + 3] = ua.w;
        }
        uint32_t hi[8];
#pragma unroll
        for (uint32_t t = 0; t < 8u; ++t) {
            const float gf = __uint_as_float(bf16_hi_rne(gv[t]) & 0xFFFF0000u);
            const float uf = __uint_as_float(bf16_hi_rne(uv[t]) & 0xFFFF0000u);
            hi[t] = bf16_hi_rne((gf / (1.0f + expf(-gf))) * uf);
        }
        const uint4 v4 = make_uint4(bf16_pack_hi(hi[0], hi[1]), bf16_pack_hi(hi[2], hi[3]),
                                    bf16_pack_hi(hi[4], hi[5]), bf16_pack_hi(hi[6], hi[7]));
        *(uint4*)(H + ((size_t)grp * M + tok) * 128u + h_off) = v4;
        if (yb_vec) {
            *(uint4*)(Yb + (size_t)tok * y_ld + rbase) = v4;
        } else if (Yb) {
            const uint32_t w4[4] = { v4.x, v4.y, v4.z, v4.w };
#pragma unroll
            for (uint32_t t = 0u; t < 4u; ++t) {
                Yb[(size_t)tok * y_ld + rbase + 2u * t]      = (uint16_t)(w4[t] & 0xFFFFu);
                Yb[(size_t)tok * y_ld + rbase + 2u * t + 1u] = (uint16_t)(w4[t] >> 16);
            }
        }
    }

    const uint32_t cstride = ((ff >> 7) <= kMaxCtr / 64u) ? 64u : 1u;
    if constexpr (NT == 1u) {
        if (wave == 0u) {
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
            if (lane == 0u) {
                const bool last =
                    __hip_atomic_fetch_add(&ctr[grp * cstride], 1u, __ATOMIC_ACQ_REL,
                                           __HIP_MEMORY_SCOPE_AGENT) + 1u == 8u;
                if (last)
                    __hip_atomic_store(&ctr[grp * cstride], 0u, __ATOMIC_RELAXED,
                                       __HIP_MEMORY_SCOPE_AGENT);
                smem.last = last;
            }
        }
    } else {
        if (wave < NT) __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        lds_barrier();
        if (tid == 0u) {
            const bool last =
                __hip_atomic_fetch_add(&ctr[grp * cstride], 1u, __ATOMIC_ACQ_REL,
                                       __HIP_MEMORY_SCOPE_AGENT) + 1u == 8u;
            if (last)
                __hip_atomic_store(&ctr[grp * cstride], 0u, __ATOMIC_RELAXED,
                                   __HIP_MEMORY_SCOPE_AGENT);
            smem.last = last;
        }
    }
    lds_barrier();
    if (!smem.last) { if constexpr (CH::on) r4d_chain_done(); return; }

    if (wave < M) {
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        const uint32_t j0 = grp * 128u;
        const uint32_t c0 = lane * 4u;
        const uint16_t* const h_grp = H + (size_t)grp * M * 128u;
        const uint32_t h_lane = c0 * (uint32_t)sizeof(uint16_t);
        constexpr uint32_t kNW = 2u * KW;
        constexpr uint32_t kTB = (NT >= 2u) ? 4u : 2u;
        for (uint32_t tok0 = wave; tok0 < M; tok0 += kNW * kTB) {
            uint32_t rx[kTB] = {}, ry[kTB] = {};
#pragma unroll
            for (uint32_t b = 0u; b < kTB; ++b) {
                if (b == 0u || tok0 + b * kNW < M) {
                    const uint32_t t = tok0 + b * kNW;
                    const uint2 r = *(const uint2*)((const uint8_t*)(h_grp + (size_t)t * 128u) + h_lane);
                    rx[b] = r.x;
                    ry[b] = r.y;
                }
            }
#pragma unroll
            for (uint32_t b = 0u; b < kTB; ++b) {
                const uint32_t tok = tok0 + b * kNW;
                if (tok >= M) break;
                float v[4];
                v[0] = __uint_as_float((rx[b] & 0xFFFFu) << 16);
                v[1] = __uint_as_float(rx[b] & 0xFFFF0000u);
                v[2] = __uint_as_float((ry[b] & 0xFFFFu) << 16);
                v[3] = __uint_as_float(ry[b] & 0xFFFF0000u);
                r4d_fwht_wave<128>(v, (int)lane);
                float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
                m = r4d_wave_max(m);
                const float sc = m > 0.0f ? m * (1.0f / 127.0f) : 1.0f;
                if (lane == 0u) S[(size_t)tok * s_ld + grp] = sc;
                *(uint32_t*)(Q + (size_t)tok * q_ld + j0 + c0) =
                    q8_pack4<true>(v[0], v[1], v[2], v[3], 1.0f / sc);
            }
        }
    }
    if constexpr (CH::on) r4d_chain_done();
}

__device__ __forceinline__ float i8_ue8m0_ceil(float raw) {
    uint32_t bits = __float_as_uint(raw);
    if (bits < 0x00800000u) bits = 0x00800000u;
    uint32_t e = (bits + 0x7fffffu) & 0x7f800000u;
    if (e > 0x7f000000u) e = 0x7f000000u;
    return __uint_as_float(e);
}

__device__ __forceinline__ float i8_ue8m0_inv(float sc) {
    const uint32_t sb = __float_as_uint(sc);
    return __uint_as_float(sb == 0x7f000000u ? 0x00400000u : (0x7f000000u - sb));
}

__device__ __forceinline__ float i8_fast_tanh_pos(float x) {
    const float e = __builtin_amdgcn_exp2f(x * (-2.8853900817779268147f));
    return (1.0f - e) * __builtin_amdgcn_rcpf(1.0f + e);
}

__device__ __forceinline__ float i8_relu2c(float v, float limit, float inv, int round) {
    if (v <= 0.0f) return 0.0f;
    const float x = inv != 0.0f ? v * inv : v / limit;
    float t = limit * i8_fast_tanh_pos(x);
    if (round) t = __uint_as_float(bf16_hi_rne_nan(t) & 0xFFFF0000u);
    if (!(t >= 0.0f) && !(t != t)) t = 0.0f;
    return t * t;
}

/* Fused i8a8h K-parallel GEMM + per-32 E4M3 activation quantisation:
 * block `bx` covers 32 output columns (KW waves on tile `2*bx`, KW waves on tile `2*bx + 1`),
 * reduces both halves in LDS (in two passes of up to 2 token tiles when KW >= 8 and NT > 2 so LDS
 * stays within 48 KiB), rounds to bf16 (storing optional `Yb`), takes the 32-column absmax via one
 * cross-half lane exchange (`hh` 0 <-> 1), and writes E4M3 `Q` and f32 scales `S` (power-of-two
 * ceil scales when `ue8m0` is nonzero). No global scratch or atomics. */
template <uint32_t KW, uint32_t NT, class CH>
__global__ __launch_bounds__(2 * KW * kWave) R4D_WAVES(kpar_waves_2x(KW, NT))
void gemm_i8_kpar_quant_fp8_kernel(
    const uint8_t* __restrict__ Ap, const uint16_t* __restrict__ Sa,
    const int8_t* __restrict__ Bp, const float* __restrict__ Sb,
    uint16_t* __restrict__ Yb, uint8_t* __restrict__ Q, float* __restrict__ S,
    uint32_t nblk, uint32_t cols, uint32_t M,
    uint32_t b_ld, uint32_t sb_ld, uint32_t q_ld, uint32_t s_ld, uint32_t y_ld,
    int ue8m0) {
    const uint32_t bx    = blockIdx.x;
    if constexpr (!CH::on) {
        if (bx >= nblk) return;
    }
    constexpr uint32_t kRedT = (KW <= 4u) ? NT : (NT < 2u ? NT : 2u);
    __shared__ float4 s_red[2][KW][kRedT][2][kWave];
    const uint32_t tid   = threadIdx.x;
    const uint32_t lane  = tid & (kWave - 1u);
    const uint32_t wave  = __builtin_amdgcn_readfirstlane(tid >> 5);
    const uint32_t half  = (wave >= KW) ? 1u : 0u;
    const uint32_t kw_id = half ? (wave - KW) : wave;
    const uint32_t wrt   = bx * 2u + half;

    f8v out[NT];
    gemm_i8_kpar_accum<KW, kBlock, NT, false, CH>(Ap, Sa, Bp, Sb, cols, M, b_ld, sb_ld, wrt, kw_id,
                                                  lane, out);

    const uint32_t col = frag_c(lane);
    const uint32_t hh  = lane >> 4;
    const bool yb_vec  = Yb && ((y_ld & 7u) == 0u) && ((((uintptr_t)Yb) & 15u) == 0u);
    const bool q_vec   = ((q_ld & 7u) == 0u) && ((((uintptr_t)Q) & 7u) == 0u);
    const uint32_t rbase0 = bx * 32u + hh * 8u;
    const uint32_t rbase1 = rbase0 + 16u;

    auto reduce_pass = [&](auto jbeg_c, auto jend_c) {
        constexpr uint32_t JB = decltype(jbeg_c)::value;
        constexpr uint32_t JE = decltype(jend_c)::value;
        constexpr uint32_t JC = JE - JB;
#pragma unroll
        for (uint32_t jj = 0u; jj < JC; ++jj) {
            s_red[half][kw_id][jj][0][lane] =
                make_float4(out[JB + jj][0], out[JB + jj][1], out[JB + jj][2], out[JB + jj][3]);
            s_red[half][kw_id][jj][1][lane] =
                make_float4(out[JB + jj][4], out[JB + jj][5], out[JB + jj][6], out[JB + jj][7]);
        }
        lds_barrier();

        for (uint32_t jj = wave; jj < JC; jj += 2u * KW) {
            const uint32_t tok = (JB + jj) * 16u + col;
            if (tok >= M) continue;
            float v0[8], v1[8];
#pragma unroll
            for (uint32_t h = 0u; h < 2u; ++h) {
                float4 a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                float4 a1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
                for (uint32_t w = 0u; w < KW; ++w) {
                    const float4 p0 = s_red[0][w][jj][h][lane];
                    const float4 p1 = s_red[1][w][jj][h][lane];
                    a0.x += p0.x; a0.y += p0.y; a0.z += p0.z; a0.w += p0.w;
                    a1.x += p1.x; a1.y += p1.y; a1.z += p1.z; a1.w += p1.w;
                }
                v0[4 * h + 0] = a0.x; v0[4 * h + 1] = a0.y; v0[4 * h + 2] = a0.z; v0[4 * h + 3] = a0.w;
                v1[4 * h + 0] = a1.x; v1[4 * h + 1] = a1.y; v1[4 * h + 2] = a1.z; v1[4 * h + 3] = a1.w;
            }
            uint32_t p0[4], p1[4];
            float amax16 = 0.0f;
#pragma unroll
            for (uint32_t t = 0u; t < 4u; ++t) {
                const uint32_t h0a = bf16_hi_rne(v0[2u * t]);
                const uint32_t h0b = bf16_hi_rne(v0[2u * t + 1u]);
                const uint32_t h1a = bf16_hi_rne(v1[2u * t]);
                const uint32_t h1b = bf16_hi_rne(v1[2u * t + 1u]);
                p0[t] = bf16_pack_hi(h0a, h0b);
                p1[t] = bf16_pack_hi(h1a, h1b);
                v0[2u * t]      = __uint_as_float(h0a & 0xFFFF0000u);
                v0[2u * t + 1u] = __uint_as_float(h0b & 0xFFFF0000u);
                v1[2u * t]      = __uint_as_float(h1a & 0xFFFF0000u);
                v1[2u * t + 1u] = __uint_as_float(h1b & 0xFFFF0000u);
                amax16 = fmaxf(amax16, fmaxf(fmaxf(fabsf(v0[2u * t]), fabsf(v0[2u * t + 1u])),
                                             fmaxf(fabsf(v1[2u * t]), fabsf(v1[2u * t + 1u]))));
            }
            if (Yb) {
                if (yb_vec) {
                    *(uint4*)(Yb + (size_t)tok * y_ld + rbase0) =
                        make_uint4(p0[0], p0[1], p0[2], p0[3]);
                    *(uint4*)(Yb + (size_t)tok * y_ld + rbase1) =
                        make_uint4(p1[0], p1[1], p1[2], p1[3]);
                } else {
#pragma unroll
                    for (uint32_t t = 0u; t < 4u; ++t) {
                        Yb[(size_t)tok * y_ld + rbase0 + 2u * t]      = (uint16_t)(p0[t] & 0xFFFFu);
                        Yb[(size_t)tok * y_ld + rbase0 + 2u * t + 1u] = (uint16_t)(p0[t] >> 16);
                        Yb[(size_t)tok * y_ld + rbase1 + 2u * t]      = (uint16_t)(p1[t] & 0xFFFFu);
                        Yb[(size_t)tok * y_ld + rbase1 + 2u * t + 1u] = (uint16_t)(p1[t] >> 16);
                    }
                }
            }
            const float amax32 = fmaxf(amax16, swap16_fi(amax16));
            const float raw_sc = amax32 * (1.0f / 448.0f);
            const float sc = amax32 > 0.0f ? (ue8m0 ? i8_ue8m0_ceil(raw_sc) : raw_sc) : 1.0f;
            if (hh == 0u) S[(size_t)tok * s_ld + bx] = sc;
            const float inv = ue8m0 ? i8_ue8m0_inv(sc) : (1.0f / sc);
            const uint2 q0 = make_uint2(
                q8_pack4<false>(v0[0], v0[1], v0[2], v0[3], inv),
                q8_pack4<false>(v0[4], v0[5], v0[6], v0[7], inv));
            const uint2 q1 = make_uint2(
                q8_pack4<false>(v1[0], v1[1], v1[2], v1[3], inv),
                q8_pack4<false>(v1[4], v1[5], v1[6], v1[7], inv));
            if (q_vec) {
                *(uint2*)(Q + (size_t)tok * q_ld + rbase0) = q0;
                *(uint2*)(Q + (size_t)tok * q_ld + rbase1) = q1;
            } else {
                *(uint32_t*)(Q + (size_t)tok * q_ld + rbase0)      = q0.x;
                *(uint32_t*)(Q + (size_t)tok * q_ld + rbase0 + 4u) = q0.y;
                *(uint32_t*)(Q + (size_t)tok * q_ld + rbase1)      = q1.x;
                *(uint32_t*)(Q + (size_t)tok * q_ld + rbase1 + 4u) = q1.y;
            }
        }
        if constexpr (JE < NT) lds_barrier();
    };

    reduce_pass(std::integral_constant<uint32_t, 0u>{},
                std::integral_constant<uint32_t, kRedT>{});
    if constexpr (NT > kRedT) {
        reduce_pass(std::integral_constant<uint32_t, kRedT>{},
                    std::integral_constant<uint32_t, NT>{});
    }
    if constexpr (CH::on) r4d_chain_done();
}

/* Single-group paired 2-tile-per-wave quant_fp8 kernel (ngrp == KW, KW in {16, 24}): each wave
 * owns one 128-K scale group across both 16-row halves of the 32-column output block, eliminating
 * the K loop and double-buffering registers while halving activation L1/L2 traffic. A two-stage
 * in-place LDS reduction (KW -> 8 -> 1) keeps LDS <= 32 KiB across all NT = 1..4 with zero
 * cross-wave races (wave w in 1..7 writes back to its own slot s_red[w]). */
template <uint32_t KW, uint32_t NT, class CH>
__global__ __launch_bounds__(KW * kWave) R4D_WAVES(kpar2_waves(KW, NT))
void gemm_i8_kpar2_quant_fp8_single_kernel(
    const uint8_t* __restrict__ Ap, const uint16_t* __restrict__ Sa,
    const int8_t* __restrict__ Bp, const float* __restrict__ Sb,
    uint16_t* __restrict__ Yb, uint8_t* __restrict__ Q, float* __restrict__ S,
    uint32_t nblk, uint32_t cols, uint32_t M,
    uint32_t b_ld, uint32_t sb_ld, uint32_t q_ld, uint32_t s_ld, uint32_t y_ld,
    int ue8m0) {
    static_assert(KW == 16u || KW == 24u, "single-group paired quant_fp8 supports KW = 16 or 24");
    const uint32_t bx = blockIdx.x;
    if constexpr (!CH::on) {
        if (bx >= nblk) return;
    }
    __shared__ float4 s_red[KW - 8u][2][2][kWave];
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & (kWave - 1u);
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);

    f8v out0[NT], out1[NT];
    gemm_i8_kpar2_accum<KW, NT, true, CH>(Ap, Sa, Bp, Sb, cols, M, b_ld, sb_ld, bx * 2u, wave,
                                          lane, out0, out1);

    const uint32_t col = frag_c(lane);
    const uint32_t hh  = lane >> 4;
    const bool yb_vec  = Yb && ((y_ld & 7u) == 0u) && ((((uintptr_t)Yb) & 15u) == 0u);
    const bool q_vec   = ((q_ld & 7u) == 0u) && ((((uintptr_t)Q) & 7u) == 0u);
    const uint32_t rbase0 = bx * 32u + hh * 8u;
    const uint32_t rbase1 = rbase0 + 16u;

#pragma unroll
    for (uint32_t j = 0u; j < NT; ++j) {
        if (wave >= 8u) {
            s_red[wave - 8u][0][0][lane] =
                make_float4(out0[j][0], out0[j][1], out0[j][2], out0[j][3]);
            s_red[wave - 8u][0][1][lane] =
                make_float4(out0[j][4], out0[j][5], out0[j][6], out0[j][7]);
            s_red[wave - 8u][1][0][lane] =
                make_float4(out1[j][0], out1[j][1], out1[j][2], out1[j][3]);
            s_red[wave - 8u][1][1][lane] =
                make_float4(out1[j][4], out1[j][5], out1[j][6], out1[j][7]);
        }
        lds_barrier();

        float4 a00, a01, a10, a11;
        if (wave < 8u) {
            a00 = make_float4(out0[j][0], out0[j][1], out0[j][2], out0[j][3]);
            a01 = make_float4(out0[j][4], out0[j][5], out0[j][6], out0[j][7]);
            a10 = make_float4(out1[j][0], out1[j][1], out1[j][2], out1[j][3]);
            a11 = make_float4(out1[j][4], out1[j][5], out1[j][6], out1[j][7]);
#pragma unroll
            for (uint32_t s = 0u; s < (KW / 8u) - 1u; ++s) {
                const float4 p00 = s_red[wave + s * 8u][0][0][lane];
                const float4 p01 = s_red[wave + s * 8u][0][1][lane];
                const float4 p10 = s_red[wave + s * 8u][1][0][lane];
                const float4 p11 = s_red[wave + s * 8u][1][1][lane];
                a00.x += p00.x; a00.y += p00.y; a00.z += p00.z; a00.w += p00.w;
                a01.x += p01.x; a01.y += p01.y; a01.z += p01.z; a01.w += p01.w;
                a10.x += p10.x; a10.y += p10.y; a10.z += p10.z; a10.w += p10.w;
                a11.x += p11.x; a11.y += p11.y; a11.z += p11.z; a11.w += p11.w;
            }
            if (wave != 0u) {
                s_red[wave][0][0][lane] = a00;
                s_red[wave][0][1][lane] = a01;
                s_red[wave][1][0][lane] = a10;
                s_red[wave][1][1][lane] = a11;
            }
        }
        lds_barrier();

        if (wave == 0u) {
            const uint32_t tok = j * 16u + col;
            if (tok < M) {
#pragma unroll
                for (uint32_t w = 1u; w < 8u; ++w) {
                    const float4 p00 = s_red[w][0][0][lane];
                    const float4 p01 = s_red[w][0][1][lane];
                    const float4 p10 = s_red[w][1][0][lane];
                    const float4 p11 = s_red[w][1][1][lane];
                    a00.x += p00.x; a00.y += p00.y; a00.z += p00.z; a00.w += p00.w;
                    a01.x += p01.x; a01.y += p01.y; a01.z += p01.z; a01.w += p01.w;
                    a10.x += p10.x; a10.y += p10.y; a10.z += p10.z; a10.w += p10.w;
                    a11.x += p11.x; a11.y += p11.y; a11.z += p11.z; a11.w += p11.w;
                }
                const float v0[8] = { a00.x, a00.y, a00.z, a00.w, a01.x, a01.y, a01.z, a01.w };
                const float v1[8] = { a10.x, a10.y, a10.z, a10.w, a11.x, a11.y, a11.z, a11.w };
                uint32_t hi0[8], hi1[8];
                float bf0[8], bf1[8];
                float amax16 = 0.0f;
#pragma unroll
                for (uint32_t t = 0u; t < 8u; ++t) {
                    hi0[t] = bf16_hi_rne(v0[t]);
                    hi1[t] = bf16_hi_rne(v1[t]);
                    bf0[t] = __uint_as_float(hi0[t] & 0xFFFF0000u);
                    bf1[t] = __uint_as_float(hi1[t] & 0xFFFF0000u);
                    amax16 = fmaxf(amax16, fmaxf(fabsf(bf0[t]), fabsf(bf1[t])));
                }
                if (Yb) {
                    if (yb_vec) {
                        *(uint4*)(Yb + (size_t)tok * y_ld + rbase0) =
                            make_uint4(bf16_pack_hi(hi0[0], hi0[1]), bf16_pack_hi(hi0[2], hi0[3]),
                                       bf16_pack_hi(hi0[4], hi0[5]), bf16_pack_hi(hi0[6], hi0[7]));
                        *(uint4*)(Yb + (size_t)tok * y_ld + rbase1) =
                            make_uint4(bf16_pack_hi(hi1[0], hi1[1]), bf16_pack_hi(hi1[2], hi1[3]),
                                       bf16_pack_hi(hi1[4], hi1[5]), bf16_pack_hi(hi1[6], hi1[7]));
                    } else {
#pragma unroll
                        for (uint32_t t = 0u; t < 8u; ++t) {
                            Yb[(size_t)tok * y_ld + rbase0 + t] = (uint16_t)(hi0[t] >> 16);
                            Yb[(size_t)tok * y_ld + rbase1 + t] = (uint16_t)(hi1[t] >> 16);
                        }
                    }
                }
                const float amax32 = fmaxf(amax16, swap16_fi(amax16));
                const float raw_sc = amax32 * (1.0f / 448.0f);
                const float sc = amax32 > 0.0f ? (ue8m0 ? i8_ue8m0_ceil(raw_sc) : raw_sc) : 1.0f;
                if (hh == 0u) S[(size_t)tok * s_ld + bx] = sc;
                const float inv = ue8m0 ? i8_ue8m0_inv(sc) : (1.0f / sc);
                const uint2 q0 = make_uint2(
                    q8_pack4<false>(bf0[0], bf0[1], bf0[2], bf0[3], inv),
                    q8_pack4<false>(bf0[4], bf0[5], bf0[6], bf0[7], inv));
                const uint2 q1 = make_uint2(
                    q8_pack4<false>(bf1[0], bf1[1], bf1[2], bf1[3], inv),
                    q8_pack4<false>(bf1[4], bf1[5], bf1[6], bf1[7], inv));
                if (q_vec) {
                    *(uint2*)(Q + (size_t)tok * q_ld + rbase0) = q0;
                    *(uint2*)(Q + (size_t)tok * q_ld + rbase1) = q1;
                } else {
                    *(uint32_t*)(Q + (size_t)tok * q_ld + rbase0)      = q0.x;
                    *(uint32_t*)(Q + (size_t)tok * q_ld + rbase0 + 4u) = q0.y;
                    *(uint32_t*)(Q + (size_t)tok * q_ld + rbase1)      = q1.x;
                    *(uint32_t*)(Q + (size_t)tok * q_ld + rbase1 + 4u) = q1.y;
                }
            }
        }
        if (j + 1u < NT) lds_barrier();
    }
    if constexpr (CH::on) r4d_chain_done();
}

/* Fused i8a8h K-parallel GEMM + clamped relu^2 + FWHT-128 + int8 group-128 quantisation:
 * block `rt` computes 16 output columns with KW waves, writes bf16(relu2_clamped(bf16(x))) into
 * coalesced group-major scratch `H[grp][tok][128]` (and optional `Yb`), and the 8th block of each
 * 128-column group to arrive runs batched r4d_fwht_wave<128> + q8_pack4<true> into `(Q, S)`. */
template <uint32_t KW, uint32_t NT, bool SINGLE, class CH>
__global__ __launch_bounds__(KW * kWave) R4D_WAVES((KW == 1u && NT == 2u) ? 8u : kpar_waves(kBlock, NT, KW, SINGLE))
void gemm_i8_kpar_relu2_had_i8g_kernel(
    const uint8_t* __restrict__ Ap, const uint16_t* __restrict__ Sa,
    const int8_t* __restrict__ Bp, const float* __restrict__ Sb,
    uint16_t* __restrict__ H, uint16_t* __restrict__ Yb,
    uint8_t* __restrict__ Q, float* __restrict__ S,
    unsigned int* __restrict__ ctr,
    uint32_t rows, uint32_t cols, uint32_t M,
    uint32_t b_ld, uint32_t sb_ld, uint32_t q_ld, uint32_t s_ld, uint32_t y_ld,
    float limit, float inv_limit, int round) {
    /* Each reducing wave keeps its own tile in registers, so s_red needs KW-1 slots per tile
     * (12 KiB at KW=4 NT=4, 28 KiB at KW=8 NT=4), and `last` reuses the same LDS after the LDS
     * reduction so the arrival flag never bumps occupancy. */
    constexpr uint32_t kRedW = KW > 1u ? KW - 1u : 1u;
    __shared__ __attribute__((aligned(16))) union {
        float red[kRedW][NT][2][kWave][4];
        unsigned last;
    } smem;
    const uint32_t rt   = blockIdx.x;
    if constexpr (!CH::on) {
        if (rt >= (rows >> 4)) return;
    }
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & (kWave - 1u);
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);

    f8v out[NT];
    gemm_i8_kpar_accum<KW, kBlock, NT, SINGLE, CH>(Ap, Sa, Bp, Sb, cols, M, b_ld, sb_ld, rt, wave,
                                                   lane, out);

    const uint32_t col = frag_c(lane);
    const bool yb_vec = Yb && ((y_ld & 7u) == 0u) && ((((uintptr_t)Yb) & 15u) == 0u);
    const uint32_t grp = rt >> 3;
    const uint32_t rbase = rt * 16u + acc_row(lane, 0);
    const uint32_t h_off = (rt & 7u) * 16u + acc_row(lane, 0);
    auto store_tile = [&](uint32_t j, const float (&xv)[8]) {
        const uint32_t tok = j * 16u + col;
        if (tok >= M) return;
        uint32_t hi[8];
#pragma unroll
        for (uint32_t t = 0u; t < 8u; ++t) {
            const float xf = __uint_as_float(bf16_hi_rne(xv[t]) & 0xFFFF0000u);
            hi[t] = (xf <= 0.0f) ? 0u : bf16_hi_rne_nan(i8_relu2c(xf, limit, inv_limit, round));
        }
        const uint4 v4 = make_uint4(bf16_pack_hi(hi[0], hi[1]), bf16_pack_hi(hi[2], hi[3]),
                                    bf16_pack_hi(hi[4], hi[5]), bf16_pack_hi(hi[6], hi[7]));
        *(uint4*)(H + ((size_t)grp * M + tok) * 128u + h_off) = v4;
        if (yb_vec) {
            *(uint4*)(Yb + (size_t)tok * y_ld + rbase) = v4;
        } else if (Yb) {
            const uint32_t w4[4] = { v4.x, v4.y, v4.z, v4.w };
#pragma unroll
            for (uint32_t t = 0u; t < 4u; ++t) {
                Yb[(size_t)tok * y_ld + rbase + 2u * t]      = (uint16_t)(w4[t] & 0xFFFFu);
                Yb[(size_t)tok * y_ld + rbase + 2u * t + 1u] = (uint16_t)(w4[t] >> 16);
            }
        }
    };

    if constexpr (KW == 1u) {
#pragma unroll
        for (uint32_t j = 0u; j < NT; ++j) {
            float xv[8];
#pragma unroll
            for (uint32_t t = 0u; t < 8u; ++t) xv[t] = out[j][t];
            store_tile(j, xv);
        }
    } else if constexpr (KW >= NT && NT > 1u) {
#pragma unroll
        for (uint32_t j = 0u; j < NT; ++j) {
            if (wave != j) {
                const uint32_t slot = (wave < j) ? wave : (wave - 1u);
                *(float4*)smem.red[slot][j][0][lane] =
                    make_float4(out[j][0], out[j][1], out[j][2], out[j][3]);
                *(float4*)smem.red[slot][j][1][lane] =
                    make_float4(out[j][4], out[j][5], out[j][6], out[j][7]);
            }
        }
        lds_barrier();
        if (wave < NT) {
            f8v mine = out[0];
#pragma unroll
            for (uint32_t j = 1u; j < NT; ++j)
                if (wave == j) mine = out[j];
            float4 a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 a1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (uint32_t w = 0u; w < KW; ++w) {
                float4 v0, v1;
                if (w == wave) {
                    v0 = make_float4(mine[0], mine[1], mine[2], mine[3]);
                    v1 = make_float4(mine[4], mine[5], mine[6], mine[7]);
                } else {
                    const uint32_t slot = (w < wave) ? w : (w - 1u);
                    v0 = *(const float4*)smem.red[slot][wave][0][lane];
                    v1 = *(const float4*)smem.red[slot][wave][1][lane];
                }
                a0.x += v0.x; a0.y += v0.y; a0.z += v0.z; a0.w += v0.w;
                a1.x += v1.x; a1.y += v1.y; a1.z += v1.z; a1.w += v1.w;
            }
            const float xv[8] = { a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w };
            store_tile(wave, xv);
        }
    } else {
        if (wave != 0u) {
#pragma unroll
            for (uint32_t j = 0u; j < NT; ++j) {
                *(float4*)smem.red[wave - 1u][j][0][lane] =
                    make_float4(out[j][0], out[j][1], out[j][2], out[j][3]);
                *(float4*)smem.red[wave - 1u][j][1][lane] =
                    make_float4(out[j][4], out[j][5], out[j][6], out[j][7]);
            }
        }
        lds_barrier();
        if (wave == 0u) {
#pragma unroll
            for (uint32_t j = 0u; j < NT; ++j) {
                float4 a0 = make_float4(0.0f + out[j][0], 0.0f + out[j][1],
                                        0.0f + out[j][2], 0.0f + out[j][3]);
                float4 a1 = make_float4(0.0f + out[j][4], 0.0f + out[j][5],
                                        0.0f + out[j][6], 0.0f + out[j][7]);
#pragma unroll
                for (uint32_t w = 1u; w < KW; ++w) {
                    const float4 v0 = *(const float4*)smem.red[w - 1u][j][0][lane];
                    const float4 v1 = *(const float4*)smem.red[w - 1u][j][1][lane];
                    a0.x += v0.x; a0.y += v0.y; a0.z += v0.z; a0.w += v0.w;
                    a1.x += v1.x; a1.y += v1.y; a1.z += v1.z; a1.w += v1.w;
                }
                const float xv[8] = { a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w };
                store_tile(j, xv);
            }
        }
    }

    /* Space group counters 256 B apart when the counter block allows so the 128-col groups do not
     * contend on one L2 cache line, and release only the writer waves at agent scope rather than
     * running __syncthreads() (which invalidates L0/L1 across every block). */
    const uint32_t cstride = ((rows >> 7) <= kMaxCtr / 64u) ? 64u : 1u;
    if constexpr (KW >= NT && NT > 1u) {
        if (wave < NT) __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        lds_barrier();
        if (tid == 0u) {
            const bool last =
                __hip_atomic_fetch_add(&ctr[grp * cstride], 1u, __ATOMIC_ACQ_REL,
                                       __HIP_MEMORY_SCOPE_AGENT) + 1u == 8u;
            if (last)
                __hip_atomic_store(&ctr[grp * cstride], 0u, __ATOMIC_RELAXED,
                                   __HIP_MEMORY_SCOPE_AGENT);
            smem.last = last;
        }
    } else {
        if (wave == 0u) {
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
            if (lane == 0u) {
                const bool last =
                    __hip_atomic_fetch_add(&ctr[grp * cstride], 1u, __ATOMIC_ACQ_REL,
                                           __HIP_MEMORY_SCOPE_AGENT) + 1u == 8u;
                if (last)
                    __hip_atomic_store(&ctr[grp * cstride], 0u, __ATOMIC_RELAXED,
                                       __HIP_MEMORY_SCOPE_AGENT);
                smem.last = last;
            }
        }
    }
    lds_barrier();
    if (!smem.last) { if constexpr (CH::on) r4d_chain_done(); return; }

    if (wave < M) {
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        const uint32_t j0 = grp * 128u;
        const uint32_t c0 = lane * 4u;
        const uint16_t* const h_grp = H + (size_t)grp * M * 128u;
        const uint32_t h_lane = c0 * (uint32_t)sizeof(uint16_t);
        constexpr uint32_t kTB = (NT >= 2u) ? 4u : 2u;
        for (uint32_t tok0 = wave; tok0 < M; tok0 += KW * kTB) {
            uint32_t rx[kTB] = {}, ry[kTB] = {};
#pragma unroll
            for (uint32_t b = 0u; b < kTB; ++b) {
                if (b == 0u || tok0 + b * KW < M) {
                    const uint32_t t = tok0 + b * KW;
                    const uint2 r = *(const uint2*)((const uint8_t*)(h_grp + (size_t)t * 128u) + h_lane);
                    rx[b] = r.x;
                    ry[b] = r.y;
                }
            }
#pragma unroll
            for (uint32_t b = 0u; b < kTB; ++b) {
                const uint32_t tok = tok0 + b * KW;
                if (tok >= M) break;
                float v[4];
                v[0] = __uint_as_float((rx[b] & 0xFFFFu) << 16);
                v[1] = __uint_as_float(rx[b] & 0xFFFF0000u);
                v[2] = __uint_as_float((ry[b] & 0xFFFFu) << 16);
                v[3] = __uint_as_float(ry[b] & 0xFFFF0000u);
                r4d_fwht_wave<128>(v, (int)lane);
                float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
                m = r4d_wave_max(m);
                const float sc = m > 0.0f ? m * (1.0f / 127.0f) : 1.0f;
                if (lane == 0u) S[(size_t)tok * s_ld + grp] = sc;
                *(uint32_t*)(Q + (size_t)tok * q_ld + j0 + c0) =
                    q8_pack4<true>(v[0], v[1], v[2], v[3], 1.0f / sc);
            }
        }
    }
    if constexpr (CH::on) r4d_chain_done();
}

/* Paired 2-tile-per-wave fused clamped relu^2 + FWHT-128 + int8 quantisation (32 cols/block,
 * 4 blocks per 128-col FWHT group, unchained): halves activation L1/L2 traffic and cuts global
 * arrival-counter synchronization and __threadfence() flushes in half while keeping 2 blocks/WGP
 * at 6 waves/SIMD (`R4D_WAVES(6)`, 240 VGPR budget, zero spills across all NT = 1..4). */
template <uint32_t KW, uint32_t NT>
__global__ __launch_bounds__(KW * kWave) R4D_WAVES(kpar2_waves(KW, NT))
void gemm_i8_kpar2_relu2_had_i8g_kernel(
    const uint8_t* __restrict__ Ap, const uint16_t* __restrict__ Sa,
    const int8_t* __restrict__ Bp, const float* __restrict__ Sb,
    uint16_t* __restrict__ H, uint16_t* __restrict__ Yb,
    uint8_t* __restrict__ Q, float* __restrict__ S,
    unsigned int* __restrict__ ctr,
    uint32_t rows, uint32_t cols, uint32_t M,
    uint32_t b_ld, uint32_t sb_ld, uint32_t q_ld, uint32_t s_ld, uint32_t y_ld,
    float limit, float inv_limit, int round) {
    const uint32_t bx = blockIdx.x;
    if (bx >= (rows >> 5)) return;
    constexpr uint32_t kRedT = (NT < 2u) ? NT : 2u;
    __shared__ __attribute__((aligned(16))) union {
        float red[KW - 1u][2][kRedT][2][kWave][4];
        unsigned last;
    } smem;
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & (kWave - 1u);
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const uint32_t rt0  = bx * 2u;

    f8v out0[NT], out1[NT];
    gemm_i8_kpar2_accum<KW, NT, false, R4dUnchained>(Ap, Sa, Bp, Sb, cols, M, b_ld, sb_ld, rt0,
                                                     wave, lane, out0, out1);

    const uint32_t col = frag_c(lane);
    const bool yb_vec  = Yb && ((y_ld & 7u) == 0u) && ((((uintptr_t)Yb) & 15u) == 0u);
    const uint32_t grp = bx >> 2;
    const uint32_t sub = bx & 3u;
    const uint32_t r0base = bx * 32u + acc_row(lane, 0);
    const uint32_t h0off  = sub * 32u + acc_row(lane, 0);

    auto reduce_pass = [&](auto jbeg_c, auto jend_c) {
        constexpr uint32_t JB = decltype(jbeg_c)::value;
        constexpr uint32_t JE = decltype(jend_c)::value;
        constexpr uint32_t JC = JE - JB;
#pragma unroll
        for (uint32_t jj = 0u; jj < JC; ++jj) {
            const uint32_t own0 = jj * 2u;
            const uint32_t own1 = jj * 2u + 1u;
            if (wave != own0) {
                const uint32_t slot = (wave < own0) ? wave : (wave - 1u);
                *(float4*)smem.red[slot][0][jj][0][lane] =
                    make_float4(out0[JB + jj][0], out0[JB + jj][1], out0[JB + jj][2], out0[JB + jj][3]);
                *(float4*)smem.red[slot][0][jj][1][lane] =
                    make_float4(out0[JB + jj][4], out0[JB + jj][5], out0[JB + jj][6], out0[JB + jj][7]);
            }
            if (wave != own1) {
                const uint32_t slot = (wave < own1) ? wave : (wave - 1u);
                *(float4*)smem.red[slot][1][jj][0][lane] =
                    make_float4(out1[JB + jj][0], out1[JB + jj][1], out1[JB + jj][2], out1[JB + jj][3]);
                *(float4*)smem.red[slot][1][jj][1][lane] =
                    make_float4(out1[JB + jj][4], out1[JB + jj][5], out1[JB + jj][6], out1[JB + jj][7]);
            }
        }
        lds_barrier();
        if (wave < 2u * JC) {
            const uint32_t my_jj = wave >> 1;
            const uint32_t my_p  = wave & 1u;
            const uint32_t tok = (JB + my_jj) * 16u + col;
            if (tok < M) {
                f8v mine = out0[JB];
                if (wave == 1u) mine = out1[JB];
                if constexpr (JC > 1u) {
                    if (wave == 2u) mine = out0[JB + 1u];
                    if (wave == 3u) mine = out1[JB + 1u];
                }
                float4 a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                float4 a1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
                for (uint32_t w = 0u; w < KW; ++w) {
                    float4 v0, v1;
                    if (w == wave) {
                        v0 = make_float4(mine[0], mine[1], mine[2], mine[3]);
                        v1 = make_float4(mine[4], mine[5], mine[6], mine[7]);
                    } else {
                        const uint32_t slot = (w < wave) ? w : (w - 1u);
                        v0 = *(const float4*)smem.red[slot][my_p][my_jj][0][lane];
                        v1 = *(const float4*)smem.red[slot][my_p][my_jj][1][lane];
                    }
                    a0.x += v0.x; a0.y += v0.y; a0.z += v0.z; a0.w += v0.w;
                    a1.x += v1.x; a1.y += v1.y; a1.z += v1.z; a1.w += v1.w;
                }
                const float xv[8] = { a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w };
                uint32_t hi[8];
#pragma unroll
                for (uint32_t t = 0u; t < 8u; ++t) {
                    const float xf = __uint_as_float(bf16_hi_rne(xv[t]) & 0xFFFF0000u);
                    hi[t] = (xf <= 0.0f) ? 0u : bf16_hi_rne_nan(i8_relu2c(xf, limit, inv_limit, round));
                }
                const uint4 v4 = make_uint4(bf16_pack_hi(hi[0], hi[1]), bf16_pack_hi(hi[2], hi[3]),
                                            bf16_pack_hi(hi[4], hi[5]), bf16_pack_hi(hi[6], hi[7]));
                *(uint4*)(H + ((size_t)grp * M + tok) * 128u + h0off + my_p * 16u) = v4;
                if (yb_vec) {
                    *(uint4*)(Yb + (size_t)tok * y_ld + r0base + my_p * 16u) = v4;
                } else if (Yb) {
                    const uint32_t rbase = r0base + my_p * 16u;
                    const uint32_t w4[4] = { v4.x, v4.y, v4.z, v4.w };
#pragma unroll
                    for (uint32_t t = 0u; t < 4u; ++t) {
                        Yb[(size_t)tok * y_ld + rbase + 2u * t]      = (uint16_t)(w4[t] & 0xFFFFu);
                        Yb[(size_t)tok * y_ld + rbase + 2u * t + 1u] = (uint16_t)(w4[t] >> 16);
                    }
                }
            }
        }
        if constexpr (JE < NT) lds_barrier();
    };

    reduce_pass(std::integral_constant<uint32_t, 0u>{},
                std::integral_constant<uint32_t, kRedT>{});
    if constexpr (NT > kRedT) {
        reduce_pass(std::integral_constant<uint32_t, kRedT>{},
                    std::integral_constant<uint32_t, NT>{});
    }

    const uint32_t cstride = ((rows >> 7) <= kMaxCtr / 64u) ? 64u : 1u;
    if (wave < 2u * kRedT) __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    lds_barrier();
    if (tid == 0u) {
        const bool last =
            __hip_atomic_fetch_add(&ctr[grp * cstride], 1u, __ATOMIC_ACQ_REL,
                                   __HIP_MEMORY_SCOPE_AGENT) + 1u == 4u;
        if (last)
            __hip_atomic_store(&ctr[grp * cstride], 0u, __ATOMIC_RELAXED,
                               __HIP_MEMORY_SCOPE_AGENT);
        smem.last = last;
    }
    lds_barrier();
    if (!smem.last) return;

    if (wave < M) {
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        const uint32_t j0 = grp * 128u;
        const uint32_t c0 = lane * 4u;
        const uint16_t* const h_grp = H + (size_t)grp * M * 128u;
        const uint32_t h_lane = c0 * (uint32_t)sizeof(uint16_t);
        constexpr uint32_t kTB = (NT >= 2u) ? 4u : 2u;
        for (uint32_t tok0 = wave; tok0 < M; tok0 += KW * kTB) {
            uint32_t rx[kTB] = {}, ry[kTB] = {};
#pragma unroll
            for (uint32_t b = 0u; b < kTB; ++b) {
                if (b == 0u || tok0 + b * KW < M) {
                    const uint32_t t = tok0 + b * KW;
                    const uint2 r = *(const uint2*)((const uint8_t*)(h_grp + (size_t)t * 128u) + h_lane);
                    rx[b] = r.x;
                    ry[b] = r.y;
                }
            }
#pragma unroll
            for (uint32_t b = 0u; b < kTB; ++b) {
                const uint32_t tok = tok0 + b * KW;
                if (tok >= M) break;
                float v[4];
                v[0] = __uint_as_float((rx[b] & 0xFFFFu) << 16);
                v[1] = __uint_as_float(rx[b] & 0xFFFF0000u);
                v[2] = __uint_as_float((ry[b] & 0xFFFFu) << 16);
                v[3] = __uint_as_float(ry[b] & 0xFFFF0000u);
                r4d_fwht_wave<128>(v, (int)lane);
                float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
                m = r4d_wave_max(m);
                const float sc = m > 0.0f ? m * (1.0f / 127.0f) : 1.0f;
                if (lane == 0u) S[(size_t)tok * s_ld + grp] = sc;
                *(uint32_t*)(Q + (size_t)tok * q_ld + j0 + c0) =
                    q8_pack4<true>(v[0], v[1], v[2], v[3], 1.0f / sc);
            }
        }
    }
}

// Sum the split-K partials into bf16 C, in fixed z order with no atomics. Latency bound, so eight
// loads are issued before their adds; the order of the adds is unchanged.
__global__ void splitk_reduce_kernel(const float* __restrict__ ws, uint16_t* __restrict__ y,
                                     uint32_t n_out, uint32_t ksplit) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t n = (size_t)n_out;
    if (i >= n) return;
    const float* __restrict__ p = ws + i;
    constexpr uint32_t U = 8;
    float acc = 0.0f;
    uint32_t z = 0;
    for (; z + U <= ksplit; z += U) {
        float v[U];
#pragma unroll
        for (uint32_t u = 0; u < U; ++u) v[u] = p[(size_t)(z + u) * n];
#pragma unroll
        for (uint32_t u = 0; u < U; ++u) acc += v[u];
    }
    for (; z < ksplit; ++z) acc += p[(size_t)z * n];
    y[i] = f32_to_bf16(acc);
}

template <int RB = 0, uint32_t SB = kBlock>
__global__ __launch_bounds__(kPWaves * kWave) R4D_WAVES(6)
void gemm_8a8_prefill_kernel(const uint8_t* __restrict__ A, const float* __restrict__ Sa,
                             const uint8_t* __restrict__ W, const uint16_t* __restrict__ Sw,
                             uint16_t* __restrict__ C, uint32_t M, uint32_t K, uint32_t N,
                             uint32_t a_ld, uint32_t sa_ld, uint32_t sw_ld) {
    gemm_8a8_prefill_body<RB, PrefillPlain, false, SB>(A, Sa, W, Sw, C, M, K, N, a_ld, sa_ld,
                                                       sw_ld, PrefillPlain{});
}

/* 4-wave 128(N) x 64(M) prefill tile for small-grid prefill shapes (fewer than 96 128x128 blocks),
 * doubling workgroup parallelism across the 32 WGPs while keeping bit-identical wave accumulators
 * and fold order. */
__global__ __launch_bounds__(kPWW * kWave) R4D_WAVES(6)
void gemm_8a8_prefill_m64_kernel(const uint8_t* __restrict__ A, const float* __restrict__ Sa,
                                 const uint8_t* __restrict__ W, const uint16_t* __restrict__ Sw,
                                 uint16_t* __restrict__ C, uint32_t M, uint32_t K, uint32_t N,
                                 uint32_t a_ld, uint32_t sa_ld, uint32_t sw_ld) {
    gemm_8a8_prefill_body<0, PrefillPlain, false, kBlock, false, 1u>(
        A, Sa, W, Sw, C, M, K, N, a_ld, sa_ld, sw_ld, PrefillPlain{});
}

/* The same int8 prefill tile over a row-major weight and row-major per-row scales: the container's
 * bytes, so a vision tower on the mapped tier needs no relayout. `w_ld` is the weight's row pitch
 * in bytes (one byte a code). */
__global__ __launch_bounds__(kPWaves * kWave) R4D_WAVES(6)
void gemm_8a8_prefill_row_kernel(const uint8_t* __restrict__ A, const float* __restrict__ Sa,
                                 const uint8_t* __restrict__ W, const uint16_t* __restrict__ Sw,
                                 uint16_t* __restrict__ C, uint32_t M, uint32_t K, uint32_t N,
                                 uint32_t a_ld, uint32_t sa_ld, uint32_t w_ld, uint32_t sw_ld) {
    gemm_8a8_prefill_body<0, PrefillPlain, false, kBlock, true>(
        A, Sa, W, Sw, C, M, K, N, a_ld, sa_ld, sw_ld, PrefillPlain{}, nullptr, nullptr, w_ld);
}

// The narrow tile's K width is kFKNarrow (256 B); 128 B loses at every wave count (see `kTPR`), and
// is used only via narrow_fk for a K that 256 does not divide.

// Double-buffering the narrow tile is ~10% slower even where it fits (MW = 2): the tile is short
// of LDS, not waiting on the barrier.

// The finisher's arrival counters, one per grid.x column (see the finisher). Zeroed once and kept
// zero by the finisher. If allocation fails, the caller falls back to the separate reduce kernel,
// which computes the same bytes. (kMaxCtr is declared above for the fused epilogues too.)

/* One counter block per (stream, output), so concurrent launches never share one (sharing would
 * mean a hang or a wrong answer). Launches overlap across streams (`rad_lane`) or on one stream
 * (rad_kernel_concurrent); overlapping launches on one stream write disjoint outputs, and launches
 * sharing an output on one stream are ordered by their dependency. A step has a few dozen distinct
 * outputs at fixed arena addresses, so this is a few dozen 32 KiB blocks, allocated once. A block
 * lives as long as its output's memory (r4d_keyed.h): a recorded pass replays the pointer.
 *
 * The lock is not held while a block is made. Zeroing it waits for the card, and under tensor
 * parallelism the card can be inside an all-reduce whose other half the peer rank has yet to issue;
 * if the peer's first launch of a split GEMM then waited on this lock, neither rank would advance. */
unsigned int* split_ctr(RadStream s, const void* out) {
  return r4d::keyed_block(r4d::Keyed::SplitI8, s, out,
                          (size_t)kMaxCtr * sizeof(unsigned int));
}
// The narrow tile's wave count MW, which is its M tile: the wave grid is MW x 1, so a block covers
// MW*16 weight rows and the grid over N is N/(MW*16). The rule is fitted together with
// kSplitTarget (which shapes split decides whether narrow or wide blocks win) on the shapes the
// engine actually issues (R4D_F8_MWLOG; n_ff is already per rank).
//
//   - M <= 16: MW = 4, best or within a microsecond on every decode shape.
//   - M > 16: MW = 8. The weight is streamed once whatever MW is, but every block stages the whole
//     [M, K] activation, so a call moves N*K + M*K*N/(MW*16) bytes; the second term matches the
//     weight at M = 64 (served from cache, but it is the drop from 586 to 460 GB/s on gate_up).
//     MW = 8 halves it at the same N/16 waves. The crossover is where NT leaves 1.
//   - M > 32 and N >= 2048: MW = 16 (FM = 256, legal because the fold reads the weight scale per
//     wave). Halves the re-read again; narrower N would leave too few blocks for 32 WGPs.
//
// Token tiles NT = ceil(M/16), including 3: rounding 33..48 up to a 64-token tile would spend
// three-eighths of the work at M = 40 on padding.
//
// Neither MW nor NT changes the output bits: `narrow_ksplit` depends on `gx * mw` = N/16 (the rule
// requires `n % 128` so that holds), so every element is one wave's accumulation over the same K
// tiles in the same order.
//
// This part shows occasional correlated +5 us outliers across repetitions; a cell that breaks its
// row's monotonicity needs re-measuring.
uint32_t narrow_mw(uint32_t n, uint32_t m) {
    uint32_t mw = 4u;
    if (m > 16u && (n % 128u) == 0u) mw = 8u;
    if (m > 32u && n >= 2048u && (n % 256u) == 0u) mw = 16u;
    /* Regrouping the same waves into more or fewer blocks (e.g. N = 2560: 40 blocks at MW 4) is
     * slower both ways: the cost is per-block work (activation re-read, scale plane, prologue), not
     * scheduling balance. */
    /* `R4D_F8_MWLOG` prints each distinct (N, M) once, up to 64 (n_ff in a container is already
     * per rank, so the shapes must be read, not derived). */
    static const bool mwlog = [] { const char* v = std::getenv("R4D_F8_MWLOG");
                                   return v && std::strtoul(v, nullptr, 10) != 0; }();
    if (mwlog) {
        static std::mutex lm;
        static uint64_t seen[64];
        static int nseen = 0;
        const uint64_t key = ((uint64_t)n << 32) | m;
        std::lock_guard<std::mutex> lk(lm);
        int i = 0;
        while (i < nseen && seen[i] != key) ++i;
        if (i == nseen && nseen < 64) {
            seen[nseen++] = key;
            std::fprintf(stderr, "[mwlog] N=%u M=%u -> mw=%u\n", n, m, mw);
        }
    }
    return mw;
}

// Raising the split target so N = 2560 (160 waves, 40 blocks) splits does not change its time, so
// the narrow grid is not parallelism-starved at 128. A split shows in grid.z, not grid.x.

/* The narrow tile's K width: 256, or 128 when K is a multiple of 128 but not 256 (e.g. K = 640, a
 * shared expert's down projection), which would otherwise fall to the prefill kernel. At 128 the
 * fold takes the `FK <= kBlock` branch. One function, because the scratch query and the launch
 * must agree. */
inline uint32_t narrow_fk(uint32_t K) { return (K % kFKNarrow == 0u) ? kFKNarrow : 128u; }

/* Test hook behind r4d_gemm_i8a8_pin_split_waves: zero is each caller's own target, anything else
 * overrides every call's. The selftest pins the IQR narrow tile's target around its int8
 * reference, so the two sum their K partials in one order and compare to the byte. */
std::atomic<uint32_t> g_split_waves_force{0u};

// The split, given the narrow grid. Shared by the scratch query and the launch so they agree on the
// number of partial planes.
// `target` is the waves the split aims for: kSplitTarget for the i8a8 tiles; the IQR
// narrow tile (r4d_gemm_iqr.hip), whose waves decode before they multiply, asks for more.
uint32_t narrow_ksplit(uint32_t N, uint32_t K, uint32_t M, uint32_t* ck_out,
                       uint32_t target = kSplitTarget) {
    *ck_out = 0;
    if (const uint32_t f = g_split_waves_force.load(std::memory_order_relaxed)) target = f;
    const uint32_t mw = narrow_mw(N, M);
    const uint32_t fm = mw * 16u;   // the narrow tile is one M tile a wave
    const uint32_t gx = (N + fm - 1) / fm;              // the M grid runs over the weight rows
    if (K < 512u || gx * mw >= target) return 1;
    const uint32_t want = (target + gx * mw - 1) / (gx * mw);
    uint32_t ckw = ((K / want) + kBlock - 1u) / kBlock * kBlock;
    if (ckw < kBlock) ckw = kBlock;
    uint32_t k2 = (K + ckw - 1) / ckw;
    if (k2 > kSplitThinCap && (uint64_t)N * M < 8192) k2 = kSplitThinCap;
    if (k2 < 2) return 1;
    // Round the slice to the staged tile, not the 128-column scale block: a slice that is only a
    // multiple of 128 would run one 256-wide tile past its end into the next slice.

    const uint32_t fk = narrow_fk(K);
    uint32_t ck = ((K + k2 - 1) / k2 + fk - 1u) / fk * fk;
    k2 = (K + ck - 1) / ck;
    if (k2 < 2) return 1;
    *ck_out = ck;
    return k2;
}

}  // namespace

/* The narrow tile's grid and split rules and its finisher's counters, for the IQR narrow tile
 * (r4d_gemm_iqr.hip): its split sums each output as this tile's does. */
uint32_t r4d_8a8_narrow_mw(uint32_t n, uint32_t m) { return narrow_mw(n, m); }
uint32_t r4d_8a8_narrow_ksplit(uint32_t N, uint32_t K, uint32_t M, uint32_t* ck, uint32_t target) {
    return narrow_ksplit(N, K, M, ck, target);
}
unsigned int* r4d_8a8_split_ctr(RadStream s, const void* out) { return split_ctr(s, out); }

// ================================================================== the entry points

extern "C" int r4d_gemm_i8a8_group(void)          { return (int)kBlock; }

extern "C" int r4d_gemm_i8a8_nt_m16_max_m(void)   { return 64; }

/* See r4d.h. */
extern "C" void r4d_gemm_i8a8_pin_split_waves(int waves) {
    g_split_waves_force.store(waves > 0 ? (uint32_t)waves : 0u, std::memory_order_relaxed);
}

// Bytes of f32 scratch one r4d_gemm_i8a8_nt_m16 call needs, or 0 when it will not split. The
// caller may pass more, or none (the launch then runs unsplit: correct but slow, and unreported).
// The bound is max_m() so the query and the band cannot drift apart.
//
// `split_n` (0: N) is the width the split is chosen for. The split depends on N alone, and it
// fixes the order K partials are summed in, so a row slice of a wider linear (N rows of a
// split_n-row weight) passes the whole width to sum each output as the whole linear does: the
// slice's outputs are then the linear's to the bit.
static long m16_scratch(int M, int K, int N, int split_n) {
    if (M <= 0 || K <= 0 || N <= 0 || M > r4d_gemm_i8a8_nt_m16_max_m()) return 0;
    uint32_t ck = 0;
    const uint32_t k2 = narrow_ksplit((uint32_t)(split_n > 0 ? split_n : N), (uint32_t)K,
                                      (uint32_t)M, &ck);
    return k2 > 1 ? (long)k2 * M * N * (long)sizeof(float) : 0;
}

// C[M,N] = A[M,K] @ dequant(Wq)[N,K]^T for M <= 64, int8 codes on both sides.
//
//   a       [M][K]                     int8, row-major, `a_ld` bytes a row (0 = K)
//   ascale  [M][K/group]               f32,  `sa_ld` elements a row (0 = K/group)
//   wq      [N][K]                     int8, fragment order (r4d_fp8_frag.h)
//   ws      [N/16][K/group][16]        bf16, tile-major
//   c       [M][N]                     bf16
//
// Returns 0, or a negative code for a shape it does not serve. `scratch` may be 0. `split_n` is
// m16_scratch's. `wide` selects the scale group: 256 (IQ8R, K a multiple of 256) over 128.
static int gemm_i8a8_nt_m16_emit(long a, long ascale, long wq, long ws, long c,
                                 int M, int K, int N, int a_ld, int sa_ld, int w_ld, int sw_ld,
                                 long scratch, long scratch_bytes, RadStream stream, bool wide,
                                 int split_n, bool chain) {
    int emit_rc = RAD_OK;
    if (!a || !ascale || !wq || !ws || !c) return -1;
    if (M <= 0 || K <= 0 || N <= 0) return -2;
    // K must be a multiple of 128; the staged tile is 256 bytes where K allows and 128 otherwise
    // (narrow_fk). The declared constraint must match this guard (cGemmNtI8A8M16 in r4d_rows.cpp):
    // the resolver offers a call by what a row claims, not by what the entry point accepts.
    if (K % 128) return -4;
    // A wave owns 16 weight rows and the transposing store writes `N`-strided columns.
    if (N % 16) return -5;
    if (!a_ld)  a_ld  = K;
    if (!w_ld)  w_ld  = K;
    const int grp = wide ? (int)R4D_I8_GROUP_WIDE : (int)kBlock;
    if (K % grp) return -4;
    const int nkb = (K + grp - 1) / grp;
    if (!sa_ld) sa_ld = nkb;
    if (!sw_ld) sw_ld = nkb;

    /* An int8 weight to 16 tokens: the K-parallel tile (its 16-byte stores want an aligned C). */
    /* Measured against the narrow tile at Flash-Next's per-rank shapes, weights cold (us, narrow
     * -> this): to 16 tokens 768 x 2560 8.5 -> 6.1, 512 x 2560 6.3 -> 4.4, 2560 x 3072 16.7 ->
     * 15.9, 8192 x 2560 38.0 -> 36.8; at 64 tokens 768 x 2560 10.9 -> 7.5, 2560 x 3072 22.8 ->
     * 18.5, 6144 x 2560 level, and 8192 x 2560 41.8 -> 42.8, so from 49 tokens a weight of 8192
     * rows and up keeps the narrow tile. Never slower elsewhere. A call under
     * r4d_gemm_i8a8_pin_split_waves keeps the narrow tile too: the pin asks for the narrow
     * tile's split, whose bytes the IQR narrow tile is compared with. */
    const bool split_pinned = g_split_waves_force.load(std::memory_order_relaxed) != 0u;
    if (!split_pinned && M <= 64 && (M <= 48 || N < 8192) &&
        ((uintptr_t)c & 15u) == 0u && ((uintptr_t)a & 7u) == 0u && (a_ld & 7) == 0) {
        const uint32_t ngrp = (uint32_t)(K / grp);
        const uint32_t knt = ((uint32_t)M + 15u) / 16u;
        const uint32_t nblk = (uint32_t)N / 16u;
        if (!wide && knt <= 2u && N > 2048 && (N % 512) == 0 && ngrp >= 8u &&
            ((ngrp >= 12u && (ngrp % 12u) == 0u) || (ngrp % 8u) == 0u)) {
            /* Wide decode shapes (N > 2048, multiple of 32 WGPs at 32 rows/block, M <= 32): pair
             * two 16-row weight tiles per wave (halving activation L1/L2 traffic and aligning grid
             * width to 32 WGPs). Wave count is always >= 768 (> chain_room), so launch unchained
             * with cliff padding. */
            const uint32_t nblk2 = (uint32_t)N / 32u;
#define R4D_I8K2_E(kw_, nt_)                                                                   \
            emit_rc = R4D_EMIT(stream, (gemm_i8_kpar2_kernel<kw_, nt_>),                       \
                               dim3(r4d_cliff_rows(nblk2, 1u, kw_)), dim3((kw_) * kWave), 0,   \
                               (const uint8_t*)wq, (const uint16_t*)ws,                        \
                               (const int8_t*)a, (const float*)ascale, (uint16_t*)c,           \
                               (uint32_t)N, (uint32_t)K, (uint32_t)M,                          \
                               (uint32_t)a_ld, (uint32_t)sa_ld)
#define R4D_I8K2_NT(kw_)                                                                       \
            do { if (knt == 1u)      R4D_I8K2_E(kw_, 1u);                                      \
                 else                R4D_I8K2_E(kw_, 2u); } while (0)
            if (ngrp >= 12u && (ngrp % 12u) == 0u) R4D_I8K2_NT(12u);
            else                                   R4D_I8K2_NT(8u);
#undef R4D_I8K2_NT
#undef R4D_I8K2_E
            if (emit_rc != RAD_OK || hipGetLastError() != hipSuccess) return -6;
            return 0;
        }
#define R4D_I8K_E(kw_, sb_, nt_, sg_, ch_, gr_)                                                \
        emit_rc = R4D_EMIT(stream, (gemm_i8_kpar_kernel<kw_, sb_, nt_, sg_, ch_>), gr_,        \
                           dim3((kw_) * kWave), 0, (const uint8_t*)wq, (const uint16_t*)ws,    \
                           (const int8_t*)a, (const float*)ascale, (uint16_t*)c, (uint32_t)N,  \
                           (uint32_t)K, (uint32_t)M, (uint32_t)a_ld, (uint32_t)sa_ld)
#define R4D_I8K(kw_, sb_, nt_, sg_) do {                                                       \
        if (chain && r4d_chain_rows_ok(M))                                                     \
            R4D_I8K_E(kw_, sb_, nt_, sg_, r4dchain, dim3(nblk));                               \
        else                                                                                   \
            R4D_I8K_E(kw_, sb_, nt_, sg_, R4dUnchained,                                        \
                      dim3(r4d_cliff_rows(nblk, 1u, kw_)));                                    \
} while (0)
#define R4D_I8K_NT(kw_, sb_, sg_)                                                              \
        do { if (knt == 1u)      R4D_I8K(kw_, sb_, 1u, sg_);                                   \
             else if (knt == 2u) R4D_I8K(kw_, sb_, 2u, sg_);                                   \
             else if (knt == 3u) R4D_I8K(kw_, sb_, 3u, sg_);                                   \
             else                R4D_I8K(kw_, sb_, 4u, sg_); } while (0)
        if (wide) {
            if (ngrp >= 4u)      R4D_I8K_NT(4u, 256u, false);
            else if (ngrp >= 2u) R4D_I8K_NT(2u, 256u, false);
            else                 R4D_I8K_NT(1u, 256u, false);
        } else if (ngrp == 6u) {
            /* Six scale groups (K = 768): KW = 6 gives one group per wave with zero load
             * imbalance and no double-buffering overhead. */
            R4D_I8K_NT(6u, 128u, true);
        } else if (N <= 2048 && ngrp >= 8u && (ngrp % 8u) == 0u && knt <= 2u) {
            /* NT <= 2 with K a multiple of 1024 on narrow N <= 2048: KW = 8 doubles CU wave fill
             * while halving K-loop depth. Matched in r4d_rad_gemm_i8a8_gated so fused gate_up
             * (ff <= 1024) stays bit-identical to the unfused linear. */
            if (knt == 1u) R4D_I8K(8u, 128u, 1u, false);
            else           R4D_I8K(8u, 128u, 2u, false);
        } else if (ngrp >= 4u) {
            R4D_I8K_NT(4u, 128u, false);
        } else if (ngrp >= 2u) {
            R4D_I8K_NT(2u, 128u, false);
        } else {
            R4D_I8K_NT(1u, 128u, false);
        }
#undef R4D_I8K_NT
#undef R4D_I8K
#undef R4D_I8K_E
        if (emit_rc != RAD_OK || hipGetLastError() != hipSuccess) return -6;
        return 0;
    }

    const uint32_t mw = narrow_mw((uint32_t)N, (uint32_t)M);
    const uint32_t fm = mw * 16u;   // the narrow tile is one M tile a wave
    const uint32_t gx = ((uint32_t)N + fm - 1) / fm;

    uint32_t ck = 0;
    uint32_t ksplit = narrow_ksplit((uint32_t)(split_n > 0 ? split_n : N), (uint32_t)K,
                                    (uint32_t)M, &ck);
    const long need = ksplit > 1 ? (long)ksplit * M * N * (long)sizeof(float) : 0;
    if (need && (!scratch || scratch_bytes < need)) { ksplit = 1; ck = 0; }

    const dim3 grid(gx, 1, ksplit);
    void* const dst = ksplit > 1 ? (void*)scratch : (void*)c;
    /* Token tiles per wave: the activation is the B operand, so NT tiles cover NT*16 tokens with
     * one weight read. NT = ceil(M/16), including 3 (see the note above narrow_mw). */
    uint32_t nt = (M > 48) ? 4u : ((M > 32) ? 3u : ((M > 16) ? 2u : 1u));
    /* `Full` drops the column guard, so it must mean all NT tiles are live, not just M % 16 == 0.
     * Otherwise (e.g. M = 48, NT = 4) the epilogue writes past a split-K scratch sized for M, over
     * the arrival counter, and the finisher hangs. */
    const bool full = ((uint32_t)N % fm == 0) && ((uint32_t)M % (nt * 16u) == 0) &&
                      (K % (int)kBlock == 0);
    // The finisher needs one counter per column; beyond kMaxCtr or on allocation failure, the
    // separate reduce kernel computes the same bytes.
    unsigned int* const ctr =
        (ksplit > 1 && gx <= kMaxCtr) ? split_ctr(stream, (const void*)c) : nullptr;

    const bool narrow_chain = chain && r4d_chain_rows_ok(M);
#define R4D_NARROW(f, mw_, nt_, fk_, sb_)                                                      \
    emit_rc = R4D_EMIT(stream,                                                                 \
                       (narrow_chain ? r4dchain_gemm_i8a8_narrow<f, nt_, mw_, fk_, sb_>        \
                                     : gemm_i8a8_narrow_kernel<f, nt_, mw_, fk_, sb_>),        \
                       grid, dim3(mw_ * kWave),                                                \
                       0, (const uint8_t*)wq, (const void*)ws,                                 \
                       (const uint8_t*)a, (const void*)ascale, dst, (void*)c, ctr,              \
                       (uint32_t)N, (uint32_t)K,                                                \
                       (uint32_t)M, (uint32_t)w_ld, (uint32_t)a_ld, (uint32_t)sw_ld,            \
                       (uint32_t)sa_ld, ck)
#define R4D_NARROW_NT(f, mw_, fk_, sb_)                                                        \
    do { if (nt == 4u)      R4D_NARROW(f, mw_, 4u, fk_, sb_);                                  \
         else if (nt == 3u) R4D_NARROW(f, mw_, 3u, fk_, sb_);                                  \
         else if (nt == 2u) R4D_NARROW(f, mw_, 2u, fk_, sb_);                                  \
         else               R4D_NARROW(f, mw_, 1u, fk_, sb_); } while (0)
#define R4D_NARROW_MW(fk_, sb_)                                                                \
    do { if (full) {                                                                           \
             if (mw == 4u)      R4D_NARROW_NT(true, 4u, fk_, sb_);                             \
             else if (mw == 8u) R4D_NARROW_NT(true, 8u, fk_, sb_);                             \
             else               R4D_NARROW_NT(true, 16u, fk_, sb_);                            \
         } else {                                                                              \
             if (mw == 4u)      R4D_NARROW_NT(false, 4u, fk_, sb_);                            \
             else if (mw == 8u) R4D_NARROW_NT(false, 8u, fk_, sb_);                            \
             else               R4D_NARROW_NT(false, 16u, fk_, sb_);                           \
         } } while (0)
    if (narrow_fk((uint32_t)K) == kFKNarrow) {
        if (wide) R4D_NARROW_MW(kFKNarrow, 256u);
        else      R4D_NARROW_MW(kFKNarrow, kBlock);
    } else {
        if (wide) return -4;   /* K % 256 was checked above; unreachable */
        R4D_NARROW_MW(128u, kBlock);
    }
#undef R4D_NARROW_MW
#undef R4D_NARROW_NT
#undef R4D_NARROW
    if (emit_rc != RAD_OK) return -6;
    if (hipGetLastError() != hipSuccess) return -6;

    if (ksplit > 1 && !ctr) {
        const uint32_t n = (uint32_t)M * (uint32_t)N;
        if (R4D_EMIT(stream, splitk_reduce_kernel, dim3((n + 255) / 256), dim3(256), 0,
                     (const float*)scratch, (uint16_t*)c, n, ksplit) != RAD_OK) return -7;
    }
    return 0;
}

// The same GEMM for prefill row counts: same operands and layouts, the 128x128 prefill tile
// (gemm_8a8_prefill_kernel). No split-K: the grid is ceil(M/128) x N/128, hundreds of blocks at any
// prefill shape.
template <int RB = 0, uint32_t SB = kBlock>
static int gemm_8a8_tiled(long a, long ascale, long wq, long ws, long c, int M, int K, int N,
                          int a_ld, int sa_ld, int w_ld, int sw_ld, long stream);

// The int8 form: i8 codes for both operands and a bf16 weight scale per row per 128 K (ws is
// [N][ceil(K/128)]).
extern "C" int r4d_gemm_i8a8_tiled(long a, long ascale, long wq, long ws, long c,
                                   int M, int K, int N, int a_ld, int sa_ld, int w_ld, int sw_ld,
                                   long stream) {
    return gemm_8a8_tiled<>(a, ascale, wq, ws, c, M, K, N, a_ld, sa_ld, w_ld, sw_ld, stream);
}

// The same with the weight's scale one per 8 rows and 128 K (each row of the plane holding its
// block's value), folded as a block scale (gemm_8a8_prefill_kernel's RB).
extern "C" int r4d_gemm_i8a8_rb8_tiled(long a, long ascale, long wq, long ws, long c,
                                       int M, int K, int N, int a_ld, int sa_ld, int w_ld,
                                       int sw_ld, long stream) {
    return gemm_8a8_tiled<8>(a, ascale, wq, ws, c, M, K, N, a_ld, sa_ld, w_ld, sw_ld, stream);
}

// The same at a weight scale per 32 rows, a wave's: one scale per wave.
extern "C" int r4d_gemm_i8a8_rb32_tiled(long a, long ascale, long wq, long ws, long c,
                                        int M, int K, int N, int a_ld, int sa_ld, int w_ld,
                                        int sw_ld, long stream) {
    return gemm_8a8_tiled<32>(a, ascale, wq, ws, c, M, K, N, a_ld, sa_ld, w_ld, sw_ld, stream);
}

template <int RB, uint32_t SB>
static int gemm_8a8_tiled(long a, long ascale, long wq, long ws, long c, int M, int K, int N,
                          int a_ld, int sa_ld, int w_ld, int sw_ld, long stream) {
    if (!a || !ascale || !wq || !ws || !c) return -1;
    if (M <= 0 || K <= 0 || N <= 0) return -2;
    // Required: the fold assumes whole SB-column scale blocks, and a block's 128 weight rows are
    // one scale row.
    if (K % (int)SB) return -4;
    if (N % (int)kPBN) return -5;
    // C is written 16 bytes at a time.
    if ((uintptr_t)c & 15u) return -3;
    if (!a_ld)  a_ld  = K;
    (void)w_ld;   // the fragment-order plane has no row pitch
    const int nkb = (K + (int)SB - 1) / (int)SB;
    if (!sa_ld) sa_ld = nkb;
    if (!sw_ld) sw_ld = nkb;

    const uint32_t m_blks = ((uint32_t)M + kPBM - 1u) / kPBM;
    const uint32_t n_blks = (uint32_t)N / kPBN;
    if constexpr (RB == 0 && SB == kBlock) {
        if (m_blks * n_blks < 96u) {
            constexpr uint32_t kM64 = kPBM / 2u;
            const uint32_t m64_blks = ((uint32_t)M + kM64 - 1u) / kM64;
            const dim3 grid(r4d_cliff_rows(m64_blks * n_blks, 1u, kPWW), 1u, 1u);
            const int rc = R4D_EMIT((RadStream)(uintptr_t)stream, gemm_8a8_prefill_m64_kernel,
                                    grid, dim3(kPWW * kWave), 0, (const uint8_t*)a,
                                    (const float*)ascale, (const uint8_t*)wq, (const uint16_t*)ws,
                                    (uint16_t*)c, (uint32_t)M, (uint32_t)K, (uint32_t)N,
                                    (uint32_t)a_ld, (uint32_t)sa_ld, (uint32_t)sw_ld);
            return rc == RAD_OK && hipGetLastError() == hipSuccess ? 0 : -6;
        }
    }
    const dim3 grid(r4d_cliff_rows(m_blks * n_blks, 1u, kPWaves), 1u, 1u);
    const int rc = R4D_EMIT((RadStream)(uintptr_t)stream, (gemm_8a8_prefill_kernel<RB, SB>), grid,
                            dim3(kPWaves * kWave), 0, (const uint8_t*)a, (const float*)ascale,
                            (const uint8_t*)wq, (const uint16_t*)ws, (uint16_t*)c, (uint32_t)M,
                            (uint32_t)K, (uint32_t)N, (uint32_t)a_ld, (uint32_t)sa_ld,
                            (uint32_t)sw_ld);
    return rc == RAD_OK && hipGetLastError() == hipSuccess ? 0 : -6;
}

/* The operands of an int8 linear, with the activation's dtype checked. */
static int i8_gemm_ops_checked(const RadArgs* a, I8GemmOps* g) {
    const int rc = i8_gemm_ops(a, g);
    if (rc != RAD_OK) return rc;
    if (g->a->dtype != RAD_I8) return R4D_NO(RAD_E_DTYPE);
    return RAD_OK;
}

extern "C" int64_t r4d_rad_gemm_i8a8_m16_scratch(const RadArgs* a) {
    const long long M = r4d_geti_or(a, "M", 0), N = r4d_geti_or(a, "N", 0),
                    K = r4d_geti_or(a, "K", 0), sn = r4d_geti_or(a, "split_n", 0);
    if (M < 1 || N < 1 || K < 1) return 0;
    if (M > r4d_gemm_i8a8_nt_m16_max_m()) return 0;
    return (int64_t)m16_scratch((int)M, (int)K, (int)N, (int)sn);
}

extern "C" int64_t r4d_rad_gemm_i8a8_gated_scratch(const RadArgs* a) {
    const long long M = r4d_geti_or(a, "M", 0), N = r4d_geti_or(a, "N", 0);
    if (M < 1 || N < 2) return 0;
    return (int64_t)(((M * (N / 2) * 2) + 255) & ~255LL);
}

extern "C" int r4d_rad_gemm_i8a8_gated(const RadArgs* a, RadStream stream) {
    const RadTensor* at = r4d_opt(a, 0);
    const RadTensor* as = r4d_opt(a, 1);
    const RadTensor* wt = r4d_opt(a, 2);
    const RadTensor* ws = r4d_opt(a, 3);
    const RadTensor* qt = r4d_opt(a, 4);
    const RadTensor* qs = r4d_opt(a, 5);
    const RadTensor* yb = r4d_opt(a, 6);
    if (!at || !as || !wt || !ws || !qt || !qs) return R4D_NO(RAD_E_INVAL);
    if (!at->data || !as->data || !wt->data || !ws->data || !qt->data || !qs->data)
        return R4D_NO(RAD_E_INVAL);
    if (at->dtype != RAD_I8 || as->dtype != RAD_F32 || wt->dtype != RAD_I8 ||
        ws->dtype != RAD_BF16 || qt->dtype != RAD_I8 || qs->dtype != RAD_F32)
        return R4D_NO(RAD_E_DTYPE);
    if (yb && (!yb->data || yb->dtype != RAD_BF16)) return R4D_NO(RAD_E_DTYPE);
    const long long N = r4d_geti_or(a, "N", 0), K = r4d_geti_or(a, "K", 0);
    const long long group = r4d_geti_or(a, "group", kBlock);
    const char* act = r4d_gets(a, "act");
    if (N <= 0 || K <= 0 || (N % 256) || (K % kBlock) || group != (long long)kBlock)
        return R4D_NO(RAD_E_SHAPE);
    if (act && std::strcmp(act, "silu")) return R4D_NO(RAD_E_UNSUPPORTED);
    const long long ff = N / 2;
    long long M = 0, Ms = 0, Mq = 0, Mqs = 0, My = 0;
    const long long a_ld  = r4d_rows_pitch(at, K, &M);
    const long long sa_ld = r4d_rows_pitch(as, K / kBlock, &Ms);
    const long long q_ld  = r4d_rows_pitch(qt, ff, &Mq);
    const long long s_ld  = r4d_rows_pitch(qs, ff / 128, &Mqs);
    const long long y_ld  = yb ? r4d_rows_pitch(yb, ff, &My) : 0;
    if (a_ld < 0 || sa_ld < 0 || q_ld < 0 || s_ld < 0 || y_ld < 0 ||
        M < 1 || M > 64 || Ms < M || Mq < M || Mqs < M || (yb && My < M))
        return R4D_NO(RAD_E_STRIDE);
    if ((a_ld & 7) || (q_ld & 3) || !r4d_aligned(at->data, 8) || !r4d_aligned(wt->data, 16) ||
        !r4d_aligned(qt->data, 4))
        return R4D_NO(RAD_E_ALIGN);
    const long long need = ((M * ff * 2) + 255) & ~255LL;
    if (!a->scratch || (long long)a->scratch_bytes < need) return R4D_NO(RAD_E_SCRATCH);
    unsigned int* ctr = split_ctr(stream, qt->data);
    if (!ctr || ff / 128 > (long long)kMaxCtr) return R4D_NO(RAD_E_DEVICE);

    const uint32_t nt = (uint32_t)((M + 15) / 16);
    const uint32_t ngrp = (uint32_t)(K / kBlock);
    const uint32_t nblk = (uint32_t)(ff / 16);
    uint32_t kw = 1u;
    if (ff <= 1024 && ngrp >= 8u) kw = (nt <= 2u && (ngrp % 8u) == 0u) ? 8u : 4u;
    else if (ngrp >= 4u) kw = 2u;
    const bool use_chain = r4d_geti_or(a, "chain", 0) != 0 && r4d_chain_rows_ok(M);
    const dim3 gr(use_chain ? nblk : r4d_cliff_rows(nblk, 1u, 2u * kw));
    int rc = RAD_OK;
#define R4D_I8G_EMIT(KW_, NT_, CH_)                                                              \
    rc = R4D_EMIT(stream, (gemm_i8_kpar_gated_kernel<KW_, NT_, CH_>), gr,                        \
                  dim3(2u * (KW_) * kWave), 0,                                                   \
                  (const uint8_t*)wt->data, (const uint16_t*)ws->data,                           \
                  (const int8_t*)at->data, (const float*)as->data,                               \
                  (uint16_t*)a->scratch, yb ? (uint16_t*)yb->data : nullptr,                     \
                  (uint8_t*)qt->data, (float*)qs->data, ctr,                                     \
                  (uint32_t)ff, (uint32_t)K, (uint32_t)M,                                        \
                  (uint32_t)a_ld, (uint32_t)sa_ld, (uint32_t)q_ld, (uint32_t)s_ld, (uint32_t)y_ld)
#define R4D_I8G_NT(KW_, CH_) do {                                                                \
    if (nt == 1u)      R4D_I8G_EMIT(KW_, 1u, CH_);                                               \
    else if (nt == 2u) R4D_I8G_EMIT(KW_, 2u, CH_);                                               \
    else if (nt == 3u) R4D_I8G_EMIT(KW_, 3u, CH_);                                               \
    else               R4D_I8G_EMIT(KW_, 4u, CH_);                                               \
} while (0)
#define R4D_I8G_KW(CH_) do {                                                                     \
    if (kw == 8u) {                                                                              \
        if (nt == 1u)  R4D_I8G_EMIT(8u, 1u, CH_);                                                \
        else           R4D_I8G_EMIT(8u, 2u, CH_);                                                \
    } else if (kw == 4u) R4D_I8G_NT(4u, CH_);                                                    \
    else if (kw == 2u) R4D_I8G_NT(2u, CH_);                                                      \
    else               R4D_I8G_NT(1u, CH_);                                                      \
} while (0)
    if (use_chain) R4D_I8G_KW(r4dchain);
    else           R4D_I8G_KW(R4dUnchained);
#undef R4D_I8G_KW
#undef R4D_I8G_NT
#undef R4D_I8G_EMIT
    if (rc != RAD_OK) return rc;
    return hipGetLastError() == hipSuccess ? RAD_OK : R4D_NO(RAD_E_DEVICE);
}

extern "C" int r4d_rad_gemm_i8a8_quant_fp8(const RadArgs* a, RadStream stream) {
    const RadTensor* at = r4d_opt(a, 0);
    const RadTensor* as = r4d_opt(a, 1);
    const RadTensor* wt = r4d_opt(a, 2);
    const RadTensor* ws = r4d_opt(a, 3);
    const RadTensor* qt = r4d_opt(a, 4);
    const RadTensor* qs = r4d_opt(a, 5);
    const RadTensor* yb = r4d_opt(a, 6);
    if (!at || !as || !wt || !ws || !qt || !qs) return R4D_NO(RAD_E_INVAL);
    if (!at->data || !as->data || !wt->data || !ws->data || !qt->data || !qs->data)
        return R4D_NO(RAD_E_INVAL);
    if (at->dtype != RAD_I8 || as->dtype != RAD_F32 || wt->dtype != RAD_I8 ||
        ws->dtype != RAD_BF16 || qt->dtype != RAD_F8E4M3 || qs->dtype != RAD_F32)
        return R4D_NO(RAD_E_DTYPE);
    if (yb && (!yb->data || yb->dtype != RAD_BF16)) return R4D_NO(RAD_E_DTYPE);
    const long long N = r4d_geti_or(a, "N", 0), K = r4d_geti_or(a, "K", 0);
    const long long group = r4d_geti_or(a, "group", kBlock);
    const long long out_group = r4d_geti_or(a, "out_group", 32);
    const int ue8m0 = r4d_geti_or(a, "ue8m0", 0) != 0 ? 1 : 0;
    const char* dtype = r4d_gets(a, "dtype");
    if (N <= 0 || K <= 0 || (N % 32) || (K % kBlock) || group != (long long)kBlock ||
        out_group != 32)
        return R4D_NO(RAD_E_SHAPE);
    if (dtype && std::strcmp(dtype, "i8a8h")) return R4D_NO(RAD_E_UNSUPPORTED);
    long long M = 0, Ms = 0, Mq = 0, Mqs = 0, My = 0;
    const long long a_ld  = r4d_rows_pitch(at, K, &M);
    const long long sa_ld = r4d_rows_pitch(as, K / kBlock, &Ms);
    const long long q_ld  = r4d_rows_pitch(qt, N, &Mq);
    const long long s_ld  = r4d_rows_pitch(qs, N / 32, &Mqs);
    const long long y_ld  = yb ? r4d_rows_pitch(yb, N, &My) : 0;
    if (a_ld < 0 || sa_ld < 0 || q_ld < 0 || s_ld < 0 || y_ld < 0 ||
        M < 1 || M > 64 || Ms < M || Mq < M || Mqs < M || (yb && My < M))
        return R4D_NO(RAD_E_STRIDE);
    if ((a_ld & 7) || (q_ld & 3) || !r4d_aligned(at->data, 8) || !r4d_aligned(wt->data, 16) ||
        !r4d_aligned(qt->data, 4))
        return R4D_NO(RAD_E_ALIGN);

    const uint32_t nt = (uint32_t)((M + 15) / 16);
    const uint32_t ngrp = (uint32_t)(K / kBlock);
    const uint32_t nblk = (uint32_t)(N / 32);
    const bool asked_chain = r4d_geti_or(a, "chain", 0) != 0;
    int rc = RAD_OK;
    if ((ngrp == 24u && nblk <= 32u) || (ngrp == 16u && nblk <= 64u)) {
        const bool use_chain = asked_chain && r4d_chain_rows_ok(M);
        const dim3 gr(use_chain ? nblk : r4d_cliff_rows(nblk, 1u, ngrp));
#define R4D_I8Q2_EMIT(KW_, NT_, CH_)                                                             \
        rc = R4D_EMIT(stream, (gemm_i8_kpar2_quant_fp8_single_kernel<KW_, NT_, CH_>), gr,        \
                      dim3((KW_) * kWave), 0,                                                    \
                      (const uint8_t*)wt->data, (const uint16_t*)ws->data,                       \
                      (const int8_t*)at->data, (const float*)as->data,                           \
                      yb ? (uint16_t*)yb->data : nullptr, (uint8_t*)qt->data, (float*)qs->data,  \
                      nblk, (uint32_t)K, (uint32_t)M,                                            \
                      (uint32_t)a_ld, (uint32_t)sa_ld, (uint32_t)q_ld, (uint32_t)s_ld,           \
                      (uint32_t)y_ld, ue8m0)
#define R4D_I8Q2_NT(KW_, CH_) do {                                                               \
        if (nt == 1u)      R4D_I8Q2_EMIT(KW_, 1u, CH_);                                          \
        else if (nt == 2u) R4D_I8Q2_EMIT(KW_, 2u, CH_);                                          \
        else if (nt == 3u) R4D_I8Q2_EMIT(KW_, 3u, CH_);                                          \
        else               R4D_I8Q2_EMIT(KW_, 4u, CH_);                                          \
} while (0)
#define R4D_I8Q2_KW(CH_) do {                                                                    \
        if (ngrp == 24u)   R4D_I8Q2_NT(24u, CH_);                                                \
        else               R4D_I8Q2_NT(16u, CH_);                                                \
} while (0)
        if (use_chain) R4D_I8Q2_KW(r4dchain);
        else           R4D_I8Q2_KW(R4dUnchained);
#undef R4D_I8Q2_KW
#undef R4D_I8Q2_NT
#undef R4D_I8Q2_EMIT
        if (rc != RAD_OK) return rc;
        return hipGetLastError() == hipSuccess ? RAD_OK : R4D_NO(RAD_E_DEVICE);
    }
    uint32_t kw = 1u;
    if (nblk <= 32u && ngrp >= 12u && (ngrp % 12u) == 0u) kw = 12u;
    else if (nblk <= 64u && ngrp >= 8u && (ngrp % 8u) == 0u) kw = 8u;
    else if (ngrp >= 4u) kw = 4u;
    else if (ngrp >= 2u) kw = 2u;
    const uint32_t kRedT = (kw <= 4u) ? nt : (nt < 2u ? nt : 2u);
    const bool use_chain = asked_chain && r4d_chain_rows_ok(M);
    const dim3 gr(use_chain ? nblk : r4d_cliff_rows(nblk, 1u, 2u * kw));
#define R4D_I8Q_EMIT(KW_, NT_, CH_)                                                              \
    rc = R4D_EMIT(stream, (gemm_i8_kpar_quant_fp8_kernel<KW_, NT_, CH_>), gr,                    \
                  dim3(2u * (KW_) * kWave), 0,                                                   \
                  (const uint8_t*)wt->data, (const uint16_t*)ws->data,                           \
                  (const int8_t*)at->data, (const float*)as->data,                               \
                  yb ? (uint16_t*)yb->data : nullptr, (uint8_t*)qt->data, (float*)qs->data,      \
                  nblk, (uint32_t)K, (uint32_t)M,                                                \
                  (uint32_t)a_ld, (uint32_t)sa_ld, (uint32_t)q_ld, (uint32_t)s_ld,               \
                  (uint32_t)y_ld, ue8m0)
#define R4D_I8Q_NT(KW_, CH_) do {                                                                \
    if (nt == 1u)      R4D_I8Q_EMIT(KW_, 1u, CH_);                                               \
    else if (nt == 2u) R4D_I8Q_EMIT(KW_, 2u, CH_);                                               \
    else if (nt == 3u) R4D_I8Q_EMIT(KW_, 3u, CH_);                                               \
    else               R4D_I8Q_EMIT(KW_, 4u, CH_);                                               \
} while (0)
#define R4D_I8Q_KW(CH_) do {                                                                     \
    if (kw == 12u)     R4D_I8Q_NT(12u, CH_);                                                     \
    else if (kw == 8u) R4D_I8Q_NT(8u, CH_);                                                      \
    else if (kw == 4u) R4D_I8Q_NT(4u, CH_);                                                      \
    else if (kw == 2u) R4D_I8Q_NT(2u, CH_);                                                      \
    else               R4D_I8Q_NT(1u, CH_);                                                      \
} while (0)
    if (use_chain) R4D_I8Q_KW(r4dchain);
    else           R4D_I8Q_KW(R4dUnchained);
#undef R4D_I8Q_KW
#undef R4D_I8Q_NT
#undef R4D_I8Q_EMIT
    if (rc != RAD_OK) return rc;
    return hipGetLastError() == hipSuccess ? RAD_OK : R4D_NO(RAD_E_DEVICE);
}

extern "C" int64_t r4d_rad_gemm_i8a8_relu2_had_i8g_scratch(const RadArgs* a) {
    const long long M = r4d_geti_or(a, "M", 0), N = r4d_geti_or(a, "N", 0);
    if (M < 1 || N < 1) return 0;
    return (int64_t)(((M * N * 2) + 255) & ~255LL);
}

extern "C" int r4d_rad_gemm_i8a8_relu2_had_i8g(const RadArgs* a, RadStream stream) {
    const RadTensor* at = r4d_opt(a, 0);
    const RadTensor* as = r4d_opt(a, 1);
    const RadTensor* wt = r4d_opt(a, 2);
    const RadTensor* ws = r4d_opt(a, 3);
    const RadTensor* qt = r4d_opt(a, 4);
    const RadTensor* qs = r4d_opt(a, 5);
    const RadTensor* yb = r4d_opt(a, 6);
    if (!at || !as || !wt || !ws || !qt || !qs) return R4D_NO(RAD_E_INVAL);
    if (!at->data || !as->data || !wt->data || !ws->data || !qt->data || !qs->data)
        return R4D_NO(RAD_E_INVAL);
    if (at->dtype != RAD_I8 || as->dtype != RAD_F32 || wt->dtype != RAD_I8 ||
        ws->dtype != RAD_BF16 || qt->dtype != RAD_I8 || qs->dtype != RAD_F32)
        return R4D_NO(RAD_E_DTYPE);
    if (yb && (!yb->data || yb->dtype != RAD_BF16)) return R4D_NO(RAD_E_DTYPE);
    const long long N = r4d_geti_or(a, "N", 0), K = r4d_geti_or(a, "K", 0);
    const long long group = r4d_geti_or(a, "group", kBlock);
    const double limit = r4d_getf(a, "limit", 0.0);
    const int round = r4d_geti_or(a, "round", 0) != 0 ? 1 : 0;
    const char* dtype = r4d_gets(a, "dtype");
    if (N <= 0 || K <= 0 || (N % 128) || (K % kBlock) || group != (long long)kBlock ||
        !std::isfinite(limit) || !(limit > 0.0))
        return R4D_NO(RAD_E_SHAPE);
    if (dtype && std::strcmp(dtype, "i8a8h")) return R4D_NO(RAD_E_UNSUPPORTED);
    long long M = 0, Ms = 0, Mq = 0, Mqs = 0, My = 0;
    const long long a_ld  = r4d_rows_pitch(at, K, &M);
    const long long sa_ld = r4d_rows_pitch(as, K / kBlock, &Ms);
    const long long q_ld  = r4d_rows_pitch(qt, N, &Mq);
    const long long s_ld  = r4d_rows_pitch(qs, N / 128, &Mqs);
    const long long y_ld  = yb ? r4d_rows_pitch(yb, N, &My) : 0;
    if (a_ld < 0 || sa_ld < 0 || q_ld < 0 || s_ld < 0 || y_ld < 0 ||
        M < 1 || M > 64 || Ms < M || Mq < M || Mqs < M || (yb && My < M))
        return R4D_NO(RAD_E_STRIDE);
    if ((a_ld & 7) || (q_ld & 3) || !r4d_aligned(at->data, 8) || !r4d_aligned(wt->data, 16) ||
        !r4d_aligned(qt->data, 4))
        return R4D_NO(RAD_E_ALIGN);
    const long long need = ((M * N * 2) + 255) & ~255LL;
    if (!a->scratch || (long long)a->scratch_bytes < need) return R4D_NO(RAD_E_SCRATCH);
    unsigned int* ctr = split_ctr(stream, qt->data);
    if (!ctr || N / 128 > (long long)kMaxCtr) return R4D_NO(RAD_E_DEVICE);

    const float lf = (float)limit;
    int ex = 0;
    const float inv_limit = std::frexp(lf, &ex) == 0.5f && ex > -125 && ex < 126
        ? std::ldexp(1.0f, 1 - ex) : 0.0f;
    const uint32_t nt = (uint32_t)((M + 15) / 16);
    const uint32_t ngrp = (uint32_t)(K / kBlock);
    int rc = RAD_OK;
    if (nt <= 2u && ((N >= 1024 && ngrp >= 12u && (ngrp % 12u) == 0u) ||
                     (N >= 2048 && ngrp >= 8u && (ngrp % 8u) == 0u))) {
        const uint32_t nblk2 = (uint32_t)(N / 32);
#define R4D_I8R2_EMIT(KW_, NT_)                                                                  \
        rc = R4D_EMIT(stream, (gemm_i8_kpar2_relu2_had_i8g_kernel<KW_, NT_>),                    \
                      dim3(r4d_cliff_rows(nblk2, 1u, KW_)), dim3((KW_) * kWave), 0,              \
                      (const uint8_t*)wt->data, (const uint16_t*)ws->data,                       \
                      (const int8_t*)at->data, (const float*)as->data,                           \
                      (uint16_t*)a->scratch, yb ? (uint16_t*)yb->data : nullptr,                 \
                      (uint8_t*)qt->data, (float*)qs->data, ctr,                                 \
                      (uint32_t)N, (uint32_t)K, (uint32_t)M,                                     \
                      (uint32_t)a_ld, (uint32_t)sa_ld, (uint32_t)q_ld, (uint32_t)s_ld,           \
                      (uint32_t)y_ld, lf, inv_limit, round)
#define R4D_I8R2_NT(KW_) do {                                                                    \
        if (nt == 1u)      R4D_I8R2_EMIT(KW_, 1u);                                               \
        else               R4D_I8R2_EMIT(KW_, 2u);                                               \
} while (0)
        if (ngrp >= 12u && (ngrp % 12u) == 0u) R4D_I8R2_NT(12u);
        else                                   R4D_I8R2_NT(8u);
#undef R4D_I8R2_NT
#undef R4D_I8R2_EMIT
        if (rc != RAD_OK) return rc;
        return hipGetLastError() == hipSuccess ? RAD_OK : R4D_NO(RAD_E_DEVICE);
    }
    uint32_t kw = 1u;
    if (ngrp == 6u) kw = 6u;
    else if (ngrp >= 8u && (ngrp % 8u) == 0u) kw = 8u;
    else if (ngrp >= 4u) kw = 4u;
    else if (ngrp >= 2u) kw = 2u;
    const uint32_t nblk = (uint32_t)(N / 16);
    const bool use_chain = r4d_geti_or(a, "chain", 0) != 0 && r4d_chain_rows_ok(M);
    const dim3 gr(use_chain ? nblk : r4d_cliff_rows(nblk, 1u, kw));
#define R4D_I8R_EMIT(KW_, NT_, SG_, CH_)                                                         \
    rc = R4D_EMIT(stream, (gemm_i8_kpar_relu2_had_i8g_kernel<KW_, NT_, SG_, CH_>), gr,           \
                  dim3((KW_) * kWave), 0,                                                        \
                  (const uint8_t*)wt->data, (const uint16_t*)ws->data,                           \
                  (const int8_t*)at->data, (const float*)as->data,                               \
                  (uint16_t*)a->scratch, yb ? (uint16_t*)yb->data : nullptr,                     \
                  (uint8_t*)qt->data, (float*)qs->data, ctr,                                     \
                  (uint32_t)N, (uint32_t)K, (uint32_t)M,                                         \
                  (uint32_t)a_ld, (uint32_t)sa_ld, (uint32_t)q_ld, (uint32_t)s_ld,               \
                  (uint32_t)y_ld, lf, inv_limit, round)
#define R4D_I8R_NT(KW_, SG_, CH_) do {                                                           \
    if (nt == 1u)      R4D_I8R_EMIT(KW_, 1u, SG_, CH_);                                          \
    else if (nt == 2u) R4D_I8R_EMIT(KW_, 2u, SG_, CH_);                                          \
    else if (nt == 3u) R4D_I8R_EMIT(KW_, 3u, SG_, CH_);                                          \
    else               R4D_I8R_EMIT(KW_, 4u, SG_, CH_);                                          \
} while (0)
#define R4D_I8R_KW(CH_) do {                                                                     \
    if (kw == 8u)      R4D_I8R_NT(8u, false, CH_);                                               \
    else if (kw == 6u) R4D_I8R_NT(6u, true, CH_);                                                \
    else if (kw == 4u) R4D_I8R_NT(4u, false, CH_);                                               \
    else if (kw == 2u) R4D_I8R_NT(2u, false, CH_);                                               \
    else               R4D_I8R_NT(1u, false, CH_);                                               \
} while (0)
    if (use_chain) R4D_I8R_KW(r4dchain);
    else           R4D_I8R_KW(R4dUnchained);
#undef R4D_I8R_KW
#undef R4D_I8R_NT
#undef R4D_I8R_EMIT
    if (rc != RAD_OK) return rc;
    return hipGetLastError() == hipSuccess ? RAD_OK : R4D_NO(RAD_E_DEVICE);
}

extern "C" int r4d_rad_gemm_i8a8_m16(const RadArgs* a, RadStream stream) {
    I8GemmOps g;
    const int rc = i8_gemm_ops(a, &g);
    if (rc != RAD_OK) return rc;
    if (g.M > r4d_gemm_i8a8_nt_m16_max_m()) return R4D_NO(RAD_E_SHAPE);
    if (g.a->dtype != RAD_I8) return R4D_NO(RAD_E_DTYPE);
    const int e = gemm_i8a8_nt_m16_emit(
        r4d_addr(g.a), r4d_addr(g.ascale), r4d_addr(g.b), r4d_addr(g.bscale), r4d_addr(g.y),
        (int)g.M, (int)g.K, (int)g.N, (int)g.a_ld, (int)g.sa_ld, (int)g.w_ld, (int)g.sw_ld,
        (long)(uintptr_t)a->scratch, (long)a->scratch_bytes, stream,
        g.group == R4D_I8_GROUP_WIDE,
        (int)r4d_geti_or(a, "split_n", 0), r4d_geti_or(a, "chain", 0) != 0);
    return e == 0 ? RAD_OK : RAD_E_SHAPE;
}

/* gemm_nt_q_multi (oGemmNtQMulti in r4d_rows.cpp): up to five int8 linears at one M and K,
 * slice i reading input src<i> (operands 2 src, 2 src + 1) with weight 6 + 2 i, its scale 7 + 2 i,
 * into y 16 + i, in one K-parallel launch. Each slice is checked as gemm_nt_q's own operands. */
enum { QM_A = 0, QM_B = 6, QM_Y = 16, QM_NIN = 3 };

extern "C" int r4d_rad_gemm_i8a8_multi(const RadArgs* a, RadStream stream) {
    static const char* const kN[kI8MultiMax]   = { "N0", "N1", "N2", "N3", "N4" };
    static const char* const kSrc[kI8MultiMax] = { "src0", "src1", "src2", "src3", "src4" };
    if (!a || !a->t) return R4D_NO(RAD_E_INVAL);
    if (r4d_geti_or(a, "group", 0) != (long long)kBlock) return R4D_NO(RAD_E_SHAPE);
    I8KparSlices S{};
    long long M = -1, K = -1;
    uint32_t blocks = 0;
    for (uint32_t i = 0; i < kI8MultiMax; ++i) {
        const long long Ni = r4d_geti_or(a, kN[i], 0);
        if (Ni <= 0) break;
        const long long src = r4d_geti_or(a, kSrc[i], 0);
        if (src < 0 || src >= QM_NIN) return R4D_NO(RAD_E_SHAPE);
        const int at[5] = { QM_A + 2 * (int)src, QM_A + 2 * (int)src + 1, QM_B + 2 * (int)i,
                            QM_B + 2 * (int)i + 1, QM_Y + (int)i };
        RadTensor t[5];
        for (int k = 0; k < 5; ++k) {
            const RadTensor* x = r4d_opt(a, at[k]);
            if (!x) return R4D_NO(RAD_E_INVAL);
            t[k] = *x;
        }
        RadArgs sub = *a;
        sub.t = t;
        sub.n_t = 5;
        I8GemmOps g;
        const int rc = i8_gemm_ops_checked(&sub, &g);
        if (rc != RAD_OK) return rc;
        if (g.N != Ni || g.N % 16 || g.K % (long long)kBlock) return R4D_NO(RAD_E_SHAPE);
        if ((M >= 0 && g.M != M) || (K >= 0 && g.K != K)) return R4D_NO(RAD_E_SHAPE);
        if ((((uintptr_t)g.y->data) & 15u) || (((uintptr_t)g.a->data) & 7u) || (g.a_ld & 7))
            return R4D_NO(RAD_E_ALIGN);
        M = g.M;
        K = g.K;
        S.w[i]  = (const uint8_t*)g.b->data;
        S.ws[i] = (const uint16_t*)g.bscale->data;
        S.a[i]  = (const int8_t*)g.a->data;
        S.as[i] = (const float*)g.ascale->data;
        S.c[i]  = (uint16_t*)g.y->data;
        S.rows[i]  = (uint32_t)g.N;
        S.a_ld[i]  = (uint32_t)g.a_ld;
        S.sa_ld[i] = (uint32_t)g.sa_ld;
        blocks += (uint32_t)(g.N / 16);
        S.end[i] = blocks;
        S.n = i + 1;
    }
    if (S.n == 0) return R4D_NO(RAD_E_SHAPE);
    if (M < 1 || M > 16) return R4D_NO(RAD_E_SHAPE);
    const bool chain = r4d_geti_or(a, "chain", 0) != 0;
    const uint32_t ngrp = (uint32_t)(K / (long long)kBlock);
    int rc = RAD_OK;
#define R4D_I8M_E(kw_, sg_, ch_, gr_)                                                          \
    rc = R4D_EMIT(stream, (gemm_i8_kpar_multi_kernel<kw_, kBlock, 1u, sg_, ch_>),              \
                  gr_, dim3((kw_) * kWave), 0, S, (uint32_t)K, (uint32_t)M)
#define R4D_I8M(kw_, sg_) do {                                                                 \
    if (chain && r4d_chain_rows_ok(M))                                                         \
        R4D_I8M_E(kw_, sg_, r4dchain, dim3(blocks));                                           \
    else                                                                                       \
        R4D_I8M_E(kw_, sg_, R4dUnchained, dim3(r4d_cliff_rows(blocks, 1u, kw_)));              \
} while (0)
    if (ngrp == 6u)      R4D_I8M(6u, true);
    else if (ngrp >= 4u) R4D_I8M(4u, false);
    else if (ngrp >= 2u) R4D_I8M(2u, false);
    else                 R4D_I8M(1u, false);
#undef R4D_I8M
#undef R4D_I8M_E
    return rc == RAD_OK && hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_SHAPE;
}

extern "C" int r4d_rad_gemm_i8a8_tiled(const RadArgs* a, RadStream s) {
    I8GemmOps g;
    const int rc = i8_gemm_ops_checked(a, &g);
    if (rc != RAD_OK) return rc;
    const int e = g.group == R4D_I8_GROUP_WIDE
        ? gemm_8a8_tiled<0, 256u>(
              r4d_addr(g.a), r4d_addr(g.ascale), r4d_addr(g.b), r4d_addr(g.bscale), r4d_addr(g.y),
              (int)g.M, (int)g.K, (int)g.N, (int)g.a_ld, (int)g.sa_ld, (int)g.w_ld, (int)g.sw_ld,
              (long)(uintptr_t)s)
        : r4d_gemm_i8a8_tiled(
        r4d_addr(g.a), r4d_addr(g.ascale), r4d_addr(g.b), r4d_addr(g.bscale), r4d_addr(g.y),
        (int)g.M, (int)g.K, (int)g.N, (int)g.a_ld, (int)g.sa_ld, (int)g.w_ld, (int)g.sw_ld,
        (long)(uintptr_t)s);
    return e == 0 ? RAD_OK : RAD_E_SHAPE;
}

/* Vision's int8 linear: the prefill tile over container-form weights. `w_rb` 1 is how the
 * architecture names it; the fragment rows do not read the parameter, so they stay the text path. */
extern "C" int r4d_rad_gemm_i8a8_row(const RadArgs* a, RadStream s) {
    I8GemmOps g;
    const int rc = i8_gemm_ops(a, &g);
    if (rc != RAD_OK) return rc;
    if (g.a->dtype != RAD_I8 || g.b->dtype != RAD_I8 || g.bscale->dtype != RAD_BF16 ||
        g.ascale->dtype != RAD_F32 || g.y->dtype != RAD_BF16)
        return R4D_NO(RAD_E_DTYPE);
    if (r4d_geti_or(a, "w_rb", 0) != 1 || g.group != R4D_I8_GROUP) return R4D_NO(RAD_E_SHAPE);
    if (g.K % (int)kBlock || g.N % (int)kPBN) return R4D_NO(RAD_E_SHAPE);
    if (((uintptr_t)g.y->data) & 15u) return R4D_NO(RAD_E_ALIGN);
    const uint32_t m_blks = ((uint32_t)g.M + kPBM - 1u) / kPBM;
    const uint32_t n_blks = (uint32_t)g.N / kPBN;
    const int e = R4D_EMIT(s, gemm_8a8_prefill_row_kernel,
                           dim3(r4d_cliff_rows(m_blks * n_blks, 1u, kPWaves), 1u, 1u),
                           dim3(kPWaves * kWave), 0, (const uint8_t*)r4d_addr(g.a),
                           (const float*)r4d_addr(g.ascale), (const uint8_t*)r4d_addr(g.b),
                           (const uint16_t*)r4d_addr(g.bscale), (uint16_t*)r4d_addr(g.y),
                           (uint32_t)g.M, (uint32_t)g.K, (uint32_t)g.N, (uint32_t)g.a_ld,
                           (uint32_t)g.sa_ld, (uint32_t)g.w_ld, (uint32_t)g.sw_ld);
    return e == RAD_OK && hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_SHAPE;
}

extern "C" int r4d_rad_gemm_i8a8_rb8_tiled(const RadArgs* a, RadStream s) {
    I8GemmOps g;
    const int rc = i8_gemm_ops_checked(a, &g);
    if (rc != RAD_OK) return rc;
    const int e = r4d_gemm_i8a8_rb8_tiled(
        r4d_addr(g.a), r4d_addr(g.ascale), r4d_addr(g.b), r4d_addr(g.bscale), r4d_addr(g.y),
        (int)g.M, (int)g.K, (int)g.N, (int)g.a_ld, (int)g.sa_ld, (int)g.w_ld, (int)g.sw_ld,
        (long)(uintptr_t)s);
    return e == 0 ? RAD_OK : RAD_E_SHAPE;
}

extern "C" int r4d_rad_gemm_i8a8_rb32_tiled(const RadArgs* a, RadStream s) {
    I8GemmOps g;
    const int rc = i8_gemm_ops_checked(a, &g);
    if (rc != RAD_OK) return rc;
    const int e = r4d_gemm_i8a8_rb32_tiled(
        r4d_addr(g.a), r4d_addr(g.ascale), r4d_addr(g.b), r4d_addr(g.bscale), r4d_addr(g.y),
        (int)g.M, (int)g.K, (int)g.N, (int)g.a_ld, (int)g.sa_ld, (int)g.w_ld, (int)g.sw_ld,
        (long)(uintptr_t)s);
    return e == 0 ? RAD_OK : RAD_E_SHAPE;
}

