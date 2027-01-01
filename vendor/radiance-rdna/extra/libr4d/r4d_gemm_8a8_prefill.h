// r4d_gemm_8a8_prefill.h -- the int8 prefill tile's body (gemm_8a8_prefill_body), shared
// by r4d_gemm_i8a8.hip's tiles and r4d_gemm_iqr.hip's, which decodes its weight in the body's
// `begin` hook. Included inside an anonymous namespace after the includer's kWave (32) and kBlock
// (128), with r4d_fp8_wmma.h's names in scope.

// ---- the prefill tile's geometry ---------------------------------------------------------------
//
// A block owns 128 weight rows x 128 activation rows: eight waves as kPWW (weight) x kPWA
// (activation), each wave kPTW weight tiles x kPTA activation tiles of 16 x 16. Eight accumulator
// tiles a wave is a hard cap: each is two f32 sets (`raw` and `out`), so more spills. The staged K
// tile is kPFK bytes, two per 128-column scale block. See gemm_8a8_prefill_kernel for the layout
// and what was measured.
constexpr uint32_t kPTW = 2, kPTA = 4, kPWW = 4, kPWA = 2;
constexpr uint32_t kPBN = kPWW * kPTW * 16, kPBM = kPWA * kPTA * 16;   // weight x activation rows
constexpr uint32_t kPWaves = kPWW * kPWA;
constexpr uint32_t kPFK = 64;
static_assert(kPBN == kBlock, "a block's weight rows are one scale row");
// Activation bands per raster group of the prefill tile; see the kernel's grouping.
constexpr uint32_t kGroupM = 8;
/* The LDS the body's activation staging holds, which a `begin` hook may borrow. */
constexpr uint32_t kPrefillLds = 2u * kPBM * (kPFK + 8u);

// ---- the prefill tile ---------------------------------------------------------------------------
//
// 128 weight rows x 128 activation rows a block, eight waves as kPWW (weight) x kPWA (activation),
// a wave kPTW weight tiles x kPTA activation tiles. The weight is the WMMA A operand, read from the
// fragment-order plane straight into registers: a lane's 32 bytes are its four fragments for 64 k,
// so a wave's load is one contiguous KiB and the weight never touches LDS. The activation is the B
// operand, staged through LDS and read by the four waves that share its rows. A lane's accumulator
// is eight consecutive weight rows of one activation row, so the fold takes one activation scale a
// lane a tile (and the block's one weight scale), and the store is one 16-byte write.
//
// What decides the layout is LDS bandwidth. gfx1201 serves 64 bytes of LDS a clock per CU, loads
// and stores alike, and issues an 8-bit WMMA every 8 clocks per SIMD, so a CU has 256 bytes of LDS
// per WMMA at the WMMA rate (libr4d/isa/wmmamix.hip). Staging both operands with one activation
// tile x eight weight tiles a wave moves 288 bytes of fragment reads and 64 of stores per WMMA,
// which alone caps a loop at ~73% of the WMMA rate (measured with nothing else in it). This layout
// reads 128 bytes and stores 32 per WMMA, and the weight's 64 bytes come through the vector cache.
//
// At the 300 W limit every GEMM shape here is power-bound (sclk 2.1-2.3 GHz against 2.55 for bare
// WMMA on random operands), so a variant's speed tracks the bytes it moves as much as the
// instructions it issues. Measured against the both-operands-through-LDS 1x8 tile at the DiT's
// shapes (M 18648) and LLM prefill shapes (M 300-4096), 160 TFLOP/s at gate_up:
//   - this layout with the per-row activation scales gathered from global, mul + add fold: +12%;
//   - the activation scales staged through LDS (`s_as`), one row a thread: +4%. A lane's gather
//     touched sixteen cachelines a load, more bytes than its weight fragments;
//   - the fold as one fma instead of a rounded multiply and an add: +4-5%. Not bit-identical to
//     the separate multiply (rel_l2 ~2e-5 against it, both well inside bf16 output);
//   - unconditional prefetch (the last tile's prefetch re-reads the last tile, discarded): +1%.
//     A conditional load joins two paths with different counts and the compiler waits for zero;
//   - the LDS-only barrier (lds_barrier) instead of __syncthreads: +1%; the latter's release waits
//     for every outstanding load, the weight prefetch included;
//   - kGroupM 8 instead of 16: +1-3%; 4 ties 8.
// Measured and rejected:
//   - 2 x 4 waves of 4 weight x 2 activation tiles (half the LDS reads, twice the weight bytes
//     through the vector cache): 3-5% slower;
//   - 8 x 1 waves (256 x 64 blocks, no weight tile read twice in a block): ties at o and gate_up;
//   - the weight two tiles ahead: 240 VGPRs and scratch spills, 25-38% slower;
//   - 12 or 16 waves (192 or 256 activation rows a block, up to a quarter less L2 traffic): ties
//     to 1% slower, a higher clock at a lower rate per clock;
//   - four threads an activation row, 16 bytes each (whole 64-byte segments a load): neutral;
//   - raw buffer loads with 32-bit offsets for both operands: 20% slower;
//   - s_setprio around the WMMA run: neutral. CU mode (-mcumode): ~10% slower.
/* RB: the weight's scale is one per RB rows and 128 K, as a trellis on libquant's tcq_rb grid
 * widens (r4d_fp8_layout.cpp; the per-row plane holds the block's one value in each row): RB 8, a
 * lane's eight accumulator rows, one scale per lane per tile; RB 32, a wave's two tiles, one scale
 * per wave. The fold is then a block fold, one fma per slot: the int32 accumulator starts each
 * 128-K block at 0x4B400000, so the slot read as an f32 is exactly 12582912 + sum
 * (|sum| <= 128 * 127 * 127 < 2^22) and needs no conversion. The scales are summed in `corr` (per
 * lane and tile at RB 8, per lane at RB 32), and 12582912 times them leaves `out` every kRbFlush
 * blocks and at the store, which keeps the f32 sum within a few bias terms of its value (6.8e-4 of
 * the output's rms against the exact fold, under bf16's own rounding).
 *
 * At M = 2048 on one rank RB 32 is the fastest form, RB 8 is within a few percent of it, and the
 * per-row tile is 15-20% slower. */
constexpr int kRbBias = 0x4B400000;
constexpr float kRbBiasF = 12582912.0f;
constexpr uint32_t kRbFlush = 8;
template <int RB>
__device__ __forceinline__ f8v rb_first() {
    if constexpr (RB != 0) return __builtin_bit_cast(f8v, (i8v)(kRbBias));
    else return acc_zero();
}

/* What the tile does around its K loop besides the GEMM: `begin(bm, bn, lds)` once the block's
 * bands are known and before any weight load, with the activation's staging LDS (`kPrefillLds`
 * bytes) free to borrow; `end(bn)` after the block's stores. The int8 tiles do nothing; the
 * IQR tile decodes its weight there (r4d_gemm_iqr.hip). */
struct PrefillPlain {
    __device__ void begin(uint32_t, uint32_t, uint8_t*) const {}
    __device__ void end(uint32_t) const {}
};
template <uint32_t V>
struct PrefillHalf { static constexpr uint32_t value = V; };

/* ROWF (RB 0 or RB 32): the weight's scale is one f32 a row times one f32 a 128-K block for all
 * rows (an IQR weight under kRowF32): the block's factor `Cf[kb]` is the fold's wave-uniform
 * scale, and each row's `Rs[n]` scales its outputs at the store. */
/* SB (I8, RB 0): the K extent of one scale on both sides, 128 or IQ8R's 256. A block of SB
 * columns is SB / kPFK staged tiles; the int32 sums run over all of them before the one fold
 * (|sum| <= 256 * 127 * 127 < 2^24, exact in the f32 conversion), so at 256 the tile folds half as
 * often. */
/* ROWM: the weight and its per-row scales are the container's own bytes, not the fragment-order
 * plane. A lane's 32 fragment bytes are four 8-byte gathers from one row (r4d_fp8_frag.h), and its
 * eight scales are eight gathers a row apart. The MMA and the fold are the fragment tile's, so the
 * bf16 product is that tile's. Vision declares this form (`w_rb` 1): a per-request tower can sit
 * on the mapped tier, which reads the container where it lies and cannot take a relayout. */
template <int RB, class Pre, bool ROWF = false, uint32_t SB = kBlock, bool ROWM = false,
          uint32_t PWA = kPWA>
__device__ __forceinline__ void gemm_8a8_prefill_body(
    const uint8_t* __restrict__ A, const float* __restrict__ Sa, const uint8_t* __restrict__ W,
    const uint16_t* __restrict__ Sw, uint16_t* __restrict__ C, uint32_t M, uint32_t K, uint32_t N,
    uint32_t a_ld, uint32_t sa_ld, uint32_t sw_ld, const Pre& pre,
    const float* __restrict__ Rs = nullptr, const float* __restrict__ Cf = nullptr,
    uint32_t w_ld = 0) {
    static_assert(!ROWM || (RB == 0 && !ROWF && SB == kBlock),
                  "the container-form tile is the per-row int8 one");
    static_assert(!ROWF || RB == 0 || RB == 32,
                  "a row's scale and a block's factor fold as RB 32's one scale or scale directly");
    static_assert(SB == kBlock || (RB == 0 && SB == 256u), "a 256 group is the per-row tile's");
    static_assert(PWA == 1u || PWA == 2u, "prefill tile supports 1 or 2 activation wave rows");
    constexpr uint32_t kBM = PWA * kPTA * 16u;
    constexpr uint32_t kWaves = kPWW * PWA;
    constexpr uint32_t kGrpM = (PWA == 1u) ? (kGroupM * 2u) : kGroupM;
    constexpr uint32_t kTPB = SB / kPFK;   // staged tiles a scale block
    constexpr uint32_t P = lds_pitch<kPFK>();
    static_assert(kBM * 2u == kWaves * kWave, "two threads stage an activation row");
    // Double-buffered: one barrier a staged tile, which publishes it.
    __shared__ __attribute__((aligned(16))) uint8_t s_a[2][kBM * P];
    if constexpr (PWA == kPWA)
        static_assert(sizeof(s_a) == kPrefillLds, "the staging LDS a begin hook may borrow");
    // The activation scales of the current and the next 128-column block, one per block row.
    __shared__ float s_as[2][kBM];

    // The grid runs in groups of kGrpM activation bands. Blocks dispatch in flattened-id order;
    // with the plain x-fastest grid the activation is read once per 128 weight rows, which halves
    // the rate once it exceeds the 64 MB MALL. Within a group the bands stay cached across the N
    // sweep and the weight is read once per group. Callers launch a 1D grid (optionally
    // cliff-padded via r4d_cliff_rows) to avoid blockIdx.y / TTMP7 on gfx12; blocks past
    // m_blks * n_blks exit before touching memory or `pre`.
    const uint32_t m_blks = (M + kBM - 1u) / kBM;
    const uint32_t n_blks = N / kPBN;
    const uint32_t total_blks = m_blks * n_blks;
    const uint32_t lin = blockIdx.x;
    if (lin >= total_blks) return;

    const uint32_t tid = threadIdx.x, lane = tid % kWave;
    // Uniform per wave, and through readfirstlane known so, so what derives from it stays scalar.
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid / kWave);
    const uint32_t ww = wave % kPWW, wa = wave / kPWW;

    uint32_t bm, bn;
    if (m_blks > kGrpM) {
        const uint32_t per = kGrpM * n_blks;
        const uint32_t first = (lin / per) * kGrpM, r = lin % per;
        const uint32_t gm = min(m_blks - first, kGrpM);
        bm = first + r % gm;
        bn = r / gm;
    } else {
        bm = lin % m_blks;
        bn = lin / m_blks;
    }
    // One value for all lanes. Told so, the compiler keeps what derives from it in scalar registers.
    bm = __builtin_amdgcn_readfirstlane(bm);
    bn = __builtin_amdgcn_readfirstlane(bn);
    const uint32_t m0 = bm * kBM, n0 = bn * kPBN;
    const uint32_t ksuper = K / kSuperK, nkb = K / SB;
    pre.begin(bm, bn, &s_a[0][0]);

    // Staging: two threads a row, 32 bytes each. Rows past M re-read row M-1, keeping per-block
    // and per-wave base pointers uniform in SGPRs with 32-bit per-lane VGPR offsets so K-loop
    // pointer increments stay on SALU (SADDR global loads) instead of serial VALU.
    const uint32_t sr = tid / 2u, sc = (tid % 2u) * 32u;
    const uint8_t* const a_blk = A + (size_t)m0 * a_ld;
    const uint32_t a_off = (min(m0 + sr, M - 1u) - m0) * a_ld + sc;
    // Thread t loads the scale of block row t % kBM; both threads of a row write the same value.
    const float* const s_blk = Sa + (size_t)m0 * sa_ld;
    const uint32_t s_off = (min(m0 + (tid % kBM), M - 1u) - m0) * sa_ld * (uint32_t)sizeof(float);
    // This wave's weight tiles, kTileBytes a 64-k supertile, `ksuper` supertiles a tile row.
    const uint32_t wt0 = n0 / 16u + ww * kPTW;
    const uint8_t* w_wave[kPTW];
    const uint16_t* sw_wave_t[kPTW];
#pragma unroll
    for (uint32_t i = 0; i < kPTW; ++i) {
        w_wave[i] = ROWM ? nullptr : W + (size_t)(wt0 + i) * ksuper * kTileBytes;
        sw_wave_t[i] = (ROWM || ROWF) ? nullptr : Sw + (size_t)(wt0 + i) * nkb * 16u;
    }
    const uint32_t w_lane_off = lane * kLaneBytes;
    [[maybe_unused]] const uint32_t sw_lane_off = (lane >> 4) * 8u * (uint32_t)sizeof(uint16_t);
    const uint32_t wpitch = w_ld ? w_ld : K;
    /* Keep ROWM base pointers wave-uniform (SGPR) and per-lane row offsets in 32-bit VGPRs so
     * LLVM does not hoist 64-bit per-row pointers across the K loop and spill. */
    [[maybe_unused]] const uint8_t* const wrow_wave =
        ROWM ? W + (size_t)(n0 + ww * kPTW * 16u) * wpitch : nullptr;
    [[maybe_unused]] const uint32_t wrow_off = (lane & 15u) * wpitch + (lane >> 4) * 8u;
    [[maybe_unused]] const uint16_t* const sw_wave =
        ROWM ? Sw + (size_t)(n0 + ww * kPTW * 16u) * sw_ld : nullptr;
    [[maybe_unused]] const uint32_t sw_half_off = (lane >> 4) * 8u * sw_ld;
    /* Lane l's 32 fragment bytes of tile i at k0: four 8-byte pieces of row (l & 15), at
     * k0 + (l>>4)*8 + 16t. The same bytes frag_src names, so the MMA sees the fragment tile's A. */
    auto row_stage = [&](uint32_t tile_i, uint32_t k0) -> Stage8 {
        const uint8_t* const base = wrow_wave + (size_t)tile_i * 16u * wpitch + k0;
        uint2 fr[4];
#pragma unroll
        for (uint32_t t = 0; t < 4; ++t) fr[t] = *(const uint2*)(base + wrow_off + t * 16u);
        Stage8 s;
        s.v = make_uint4(fr[0].x, fr[0].y, fr[1].x, fr[1].y);
        s.w = make_uint4(fr[2].x, fr[2].y, fr[3].x, fr[3].y);
        return s;
    };
    // Activation rows this wave reads from the staged tile, and precomputed 32-bit LDS offsets.
    const uint32_t arow = wa * kPTA * 16u;
    const uint32_t st_off = sr * P + sc;
    const uint32_t b_off = (arow + frag_c(lane)) * P + frag_k0(lane);
    auto st_a = [&](uint8_t* __restrict__ lds, Stage8 r) {
        const uint4 v = r.v, w = r.w;
        uint8_t* const dst = lds + st_off;
        *(uint2*)(dst +  0u) = make_uint2(v.x, v.y);
        *(uint2*)(dst +  8u) = make_uint2(v.z, v.w);
        *(uint2*)(dst + 16u) = make_uint2(w.x, w.y);
        *(uint2*)(dst + 24u) = make_uint2(w.z, w.w);
    };
    auto ld_b = [&](const uint8_t* __restrict__ lds, uint32_t j, uint32_t ks) -> i2v {
        const uint2 v = *(const uint2*)(lds + b_off + j * (16u * P) + ks * kK);
        i2v f;
        f[0] = (int)v.x;
        f[1] = (int)v.y;
        return f;
    };

    static_assert(RB == 0 || RB == 8 || RB == 32, "a weight scale per 8 or 32 rows");
    static_assert(RB != 32 || kPTW * 16 == 32, "RB 32 is a wave's rows");
    /* A 128-wide signed int8 dot product satisfies |sum| <= 128 * 128 * 128 = 2^21 < 2^22, so
     * starting the int32 accumulator at kRbBias (0x4B400000, 12582912.0f) makes the slot read as
     * f32 equal 12582912.0f + sum with zero rounding, and subtracting kRbBiasF is bit-exact to
     * (float)sum while using VOPD-eligible v_add_f32 instead of v_cvt_f32_i32. A 256-wide one stays
     * below 2^22 too, because weight codes are within +-127: 256 * 128 * 127 = 4161536 < 4194304. */
    constexpr bool kBiasAcc = (RB != 0) || (SB == kBlock) || (SB == 256u);
    constexpr uint32_t kCI = RB == 8 ? kPTW : 1u;   // corr's tiles: one per tile, or the wave's
    f8v raw[kPTW][kPTA], out[kPTW][kPTA];
    float corr[kCI][kPTA];
#pragma unroll
    for (uint32_t i = 0; i < kPTW; ++i)
#pragma unroll
        for (uint32_t j = 0; j < kPTA; ++j) {
            out[i][j] = acc_zero();
            if constexpr (RB != 0) raw[i][j] = acc_zero();
        }
#pragma unroll
    for (uint32_t i = 0; i < kCI; ++i)
#pragma unroll
        for (uint32_t j = 0; j < kPTA; ++j) corr[i][j] = 0.0f;

    Stage8 pa = stage8_load(a_blk + a_off, true);
    Stage8 w0[kPTW], w1[kPTW];
#pragma unroll
    for (uint32_t i = 0; i < kPTW; ++i)
        w0[i] = ROWM ? row_stage(i, 0u) : stage8_load(w_wave[i] + w_lane_off, true);
    s_as[0][tid % kBM] = *(const float*)((const uint8_t*)s_blk + s_off);
    float scn = *(const float*)((const uint8_t*)(s_blk + min(1u, nkb - 1u)) + s_off);
    /* Stage the first half-0 activation tile ahead of the K loop; subsequent half-0 tiles are
     * stored into the dead s_a[0] buffer during the fold and intermediate half tiles are stored
     * into the alternate s_a buffer under ks=3 WMMAs so ds_store drains before lds_barrier(). */
    st_a(s_a[0], pa);

    [[maybe_unused]] float asv[RB == 0 && !ROWF ? kPTA : 1u];

    /* One staged K tile of scale block `kb`: publish the activation tile stored by the previous
     * half/fold, issue the next tile's loads (when `do_pf` is true), then run four k steps from
     * `cur`. For non-final halves (`H + 1 < kTPB`) the prefetched activation tile (and next-block
     * activation scale when `wr_sas`) is stored into the dead alternate LDS buffer after the first
     * ks=3 WMMA so the ds_stores overlap the remaining seven WMMAs. */
    auto tile = [&](uint32_t kb, auto half_c, auto do_pf_c, auto wr_sas_c,
                    Stage8 (&cur)[kPTW], Stage8 (&nxt)[kPTW]) {
        constexpr uint32_t H = decltype(half_c)::value;
        constexpr bool kPf = decltype(do_pf_c)::value;
        constexpr bool kWrSas = decltype(wr_sas_c)::value;
        constexpr bool kStageNext = (H + 1u < kTPB);
        lds_barrier();
        if constexpr (kPf) {
            const uint32_t c1 = kb * SB + (H + 1u) * kPFK;
            pa = stage8_load((a_blk + c1) + a_off, true);
#pragma unroll
            for (uint32_t i = 0; i < kPTW; ++i)
                nxt[i] = ROWM ? row_stage(i, c1)
                              : stage8_load((w_wave[i] + (size_t)(c1 / kSuperK) * kTileBytes) +
                                            w_lane_off, true);
            if constexpr (H == kTPB - 1u)
                scn = *(const float*)((const uint8_t*)(s_blk + min(kb + 2u, nkb - 1u)) + s_off);
        }
#pragma unroll
        for (uint32_t ks = 0; ks < kPFK / kK - 1u; ++ks) {
            i2v bf[kPTA];
#pragma unroll
            for (uint32_t j = 0; j < kPTA; ++j) bf[j] = ld_b(s_a[H % 2u], j, ks);
#pragma unroll
            for (uint32_t i = 0; i < kPTW; ++i) {
                const i2v af = frag_of(cur[i], ks);
#pragma unroll
                for (uint32_t j = 0; j < kPTA; ++j)
                    raw[i][j] = mma_i8(af, bf[j],
                                       (H == 0u && ks == 0u) ? rb_first<kBiasAcc ? 1 : 0>() : raw[i][j]);
            }
        }
        {
            constexpr uint32_t ks = kPFK / kK - 1u;
            i2v bf[kPTA];
#pragma unroll
            for (uint32_t j = 0; j < kPTA; ++j) bf[j] = ld_b(s_a[H % 2u], j, ks);
            raw[0][0] = mma_i8(frag_of(cur[0], ks), bf[0], raw[0][0]);
            if constexpr (kStageNext) {
                st_a(s_a[(H + 1u) % 2u], pa);
                if constexpr (kWrSas) s_as[(kb + 1u) % 2u][tid % kBM] = scn;
            }
#pragma unroll
            for (uint32_t i = 0; i < kPTW; ++i) {
                const i2v af = frag_of(cur[i], ks);
#pragma unroll
                for (uint32_t j = 0; j < kPTA; ++j)
                    if (i != 0u || j != 0u) raw[i][j] = mma_i8(af, bf[j], raw[i][j]);
            }
        }
        if constexpr (H == kTPB - 1u && RB == 0 && !ROWF && !ROWM) {
            /* s_as[kb % 2] has been resident since the previous block; fetch the fold's four
             * activation scales under the final k-step's WMMAs so the fold starts stall-free. */
#pragma unroll
            for (uint32_t j = 0; j < kPTA; ++j)
                asv[j] = s_as[kb % 2u][arow + j * 16u + frag_c(lane)];
        }
        if constexpr (!ROWM) {
            /* Pipeline LDS fragment reads one k-step ahead of the WMMAs (8 extra VGPRs, well
             * inside the 240-VGPR 6-wave budget), spread the next tile's global loads across the
             * first three k-steps, and overlap non-final half LDS stores under ks=3 WMMAs. */
            __builtin_amdgcn_sched_group_barrier(0x100, 4, 0);              /* ks=0 DS */
            if constexpr (kPf)
                __builtin_amdgcn_sched_group_barrier(0x020, 2, 0);          /* pa VMEM */
            __builtin_amdgcn_sched_group_barrier(0x100, 4, 0);              /* ks=1 DS */
            __builtin_amdgcn_sched_group_barrier(0x008, 8, 0);              /* ks=0 WMMA */
            if constexpr (kPf)
                __builtin_amdgcn_sched_group_barrier(0x020, 2, 0);          /* nxt[0] VMEM */
            __builtin_amdgcn_sched_group_barrier(0x100, 4, 0);              /* ks=2 DS */
            __builtin_amdgcn_sched_group_barrier(0x008, 8, 0);              /* ks=1 WMMA */
            if constexpr (kPf) {
                constexpr int kVmemLast = (H == kTPB - 1u) ? 3 : 2;
                __builtin_amdgcn_sched_group_barrier(0x020, kVmemLast, 0);  /* nxt[1] (+ scn) VMEM */
            }
            __builtin_amdgcn_sched_group_barrier(0x100, 4, 0);              /* ks=3 DS */
            __builtin_amdgcn_sched_group_barrier(0x008, 8, 0);              /* ks=2 WMMA */
            if constexpr (kStageNext) {
                __builtin_amdgcn_sched_group_barrier(0x008, 1, 0);          /* drain ks=3 DS */
                __builtin_amdgcn_sched_group_barrier(0x200, kWrSas ? 5 : 4, 0); /* s_a (+ s_as) */
                __builtin_amdgcn_sched_group_barrier(0x008, 7, 0);          /* ks=3 WMMA tail */
            } else {
                if constexpr (H == kTPB - 1u && RB == 0 && !ROWF)
                    __builtin_amdgcn_sched_group_barrier(0x100, 4, 0);      /* asv DS */
                __builtin_amdgcn_sched_group_barrier(0x008, 8, 0);          /* ks=3 WMMA */
            }
            sched_barrier();
        }
    };

    auto run_block = [&](uint32_t kb, auto has_next_c) {
        constexpr bool kHasNext = decltype(has_next_c)::value;
        // The weight's scales for this block, read ahead of the tiles that hide them: one bf16 for
        // the block's rows, or with I8 one per row, a lane's eight rows of a tile adjacent in the
        // tile-major [N/16][K/SB][16] plane.
        float ws = 0.0f;
        [[maybe_unused]] uint4 w8[!RB && !ROWF && !ROWM ? kPTW : 1u];
        float wb[RB == 8 ? kPTW : 1u];
        if constexpr (ROWF) {
            ws = Cf[kb];
        } else if constexpr (RB == 32) {
            /* the wave's 32 rows hold one value: the first's, a wave-uniform load */
            ws = bscale(sw_wave_t[0][kb * 16u]);
        } else if constexpr (RB == 8) {
#pragma unroll
            for (uint32_t i = 0; i < kPTW; ++i)
                wb[i] = bscale(*(const uint16_t*)((const uint8_t*)(sw_wave_t[i] + kb * 16u) +
                                                  sw_lane_off));
        } else if constexpr (!ROWM) {
#pragma unroll
            for (uint32_t i = 0; i < kPTW; ++i)
                w8[i] = *(const uint4*)((const uint8_t*)(sw_wave_t[i] + kb * 16u) + sw_lane_off);
        }
        if constexpr (kTPB == 2u) {
            tile(kb, PrefillHalf<0u>{}, std::true_type{}, has_next_c, w0, w1);
            tile(kb, PrefillHalf<1u>{}, has_next_c, std::false_type{}, w1, w0);
        } else {
            tile(kb, PrefillHalf<0u>{}, std::true_type{}, std::false_type{}, w0, w1);
            tile(kb, PrefillHalf<1u>{}, std::true_type{}, std::false_type{}, w1, w0);
            tile(kb, PrefillHalf<2u>{}, std::true_type{}, has_next_c, w0, w1);
            tile(kb, PrefillHalf<3u>{}, has_next_c, std::false_type{}, w1, w0);
        }
        if constexpr (RB != 0) {
            if (kb % kRbFlush == 0u && kb) {   // the last kRbFlush blocks' bias, before this fold
#pragma unroll
                for (uint32_t i = 0; i < kPTW; ++i)
#pragma unroll
                    for (uint32_t j = 0; j < kPTA; ++j)
#pragma unroll
                        for (uint32_t t = 0; t < 8; ++t)
                            out[i][j][t] = __builtin_fmaf(-kRbBiasF, corr[RB == 8 ? i : 0][j],
                                                          out[i][j][t]);
#pragma unroll
                for (uint32_t i = 0; i < kCI; ++i)
#pragma unroll
                    for (uint32_t j = 0; j < kPTA; ++j) corr[i][j] = 0.0f;
            }
        }
        if constexpr (RB == 0 && !ROWF) {
            /* Hoist the per-row bf16 weight-scale unpack out of the activation-tile loop (one
             * unpack per weight tile instead of kPTA), keeping separate multiply / unbias / fma
             * loops so all three pair into VOPD on gfx1201. Store the next block's half-0
             * activation tile into the dead s_a[0] buffer between i=0 and i=1 so the ds_stores
             * drain under the second half of the fold. */
            if constexpr (ROWM) {
#pragma unroll
                for (uint32_t j = 0; j < kPTA; ++j)
                    asv[j] = s_as[kb % 2u][arow + j * 16u + frag_c(lane)];
            }
#pragma unroll
            for (uint32_t i = 0; i < kPTW; ++i) {
                float wsc[8];
                if constexpr (ROWM) {
                    const uint16_t* const sw_base = sw_wave + (size_t)i * 16u * sw_ld + kb;
#pragma unroll
                    for (uint32_t r = 0u; r < 8u; ++r)
                        wsc[r] = bscale(ldg_u16(sw_base + sw_half_off + r * sw_ld));
                } else {
                    const uint32_t d[4] = { w8[i].x, w8[i].y, w8[i].z, w8[i].w };
#pragma unroll
                    for (uint32_t t = 0; t < 4u; ++t) {
                        wsc[2 * t]     = __uint_as_float(d[t] << 16);
                        wsc[2 * t + 1] = __uint_as_float(d[t] & 0xFFFF0000u);
                    }
                }
                /* -bias * scale is exact (a bf16 scale has 8 significant bits, the bias is 3 * 2^22), so
                 * fma(raw, wsc, wbias) is sum * wsc rounded once: a slot folds in two instructions, not
                 * three. The activation's scale is a full f32; its product with the bias would round. */
                float wbias[8];
#pragma unroll
                for (uint32_t t = 0; t < 8u; ++t) wbias[t] = -kRbBiasF * wsc[t];
#pragma unroll
                for (uint32_t j = 0; j < kPTA; ++j) {
                    const float as = asv[j];
                    if constexpr (kBiasAcc) {
                        float rw[8];
#pragma unroll
                        for (uint32_t t = 0; t < 8u; ++t)
                            rw[t] = __builtin_fmaf(raw[i][j][t], wsc[t], wbias[t]);
#pragma unroll
                        for (uint32_t t = 0; t < 8u; ++t)
                            out[i][j][t] = __builtin_fmaf(rw[t], as, out[i][j][t]);
                        continue;
                    }
                    float s[8], rf[8];
#pragma unroll
                    for (uint32_t t = 0; t < 8u; ++t) s[t] = as * wsc[t];
#pragma unroll
                    for (uint32_t t = 0; t < 8u; ++t)
                        rf[t] = kBiasAcc ? (raw[i][j][t] - kRbBiasF) : acc_i32(raw[i][j][t]);
#pragma unroll
                    for (uint32_t t = 0; t < 8u; ++t)
                        out[i][j][t] = __builtin_fmaf(rf[t], s[t], out[i][j][t]);
                }
                if constexpr (kHasNext) {
                    if (i == 0u) st_a(s_a[0], pa);
                }
            }
        } else {
#pragma unroll
            for (uint32_t j = 0; j < kPTA; ++j) {
                const float as = s_as[kb % 2u][arow + j * 16u + frag_c(lane)];
                if constexpr (RB == 32) corr[0][j] = __builtin_fmaf(ws, as, corr[0][j]);
#pragma unroll
                for (uint32_t i = 0; i < kPTW; ++i) {
                    if constexpr (RB != 0) {
                        const float sb = (RB == 8 ? wb[i] : ws) * as;
                        if constexpr (RB == 8) corr[i][j] += sb;
#pragma unroll
                        for (uint32_t t = 0; t < 8; ++t)
                            out[i][j][t] = __builtin_fmaf(raw[i][j][t], sb, out[i][j][t]);
                    } else {
                        const float sb = ws * as;
                        float rf[8];
#pragma unroll
                        for (uint32_t t = 0; t < 8; ++t)
                            rf[t] = kBiasAcc ? (raw[i][j][t] - kRbBiasF) : acc_i32(raw[i][j][t]);
#pragma unroll
                        for (uint32_t t = 0; t < 8; ++t)
                            out[i][j][t] = __builtin_fmaf(rf[t], sb, out[i][j][t]);
                    }
                }
            }
            if constexpr (kHasNext) st_a(s_a[0], pa);
        }
    };

    /* Peel the final scale block so the main loop issues unconditional prefetches with exact VMEM
     * wait counts while the final block drops dead tail loads and LDS stores (important at small K
     * such as K = 384 / 768). */
    for (uint32_t kb = 0; kb + 1u < nkb; ++kb) run_block(kb, std::true_type{});
    run_block(nkb - 1u, std::false_type{});

    // D is [weight row][activation row]: eight consecutive columns of one C row a lane a tile.
    const uint32_t nbase = n0 + ww * kPTW * 16u + acc_row(lane, 0);
#pragma unroll
    for (uint32_t j = 0; j < kPTA; ++j) {
        const uint32_t m = m0 + arow + j * 16u + frag_c(lane);
        if (m < M) {
            uint16_t* const crow = C + (size_t)m * N + nbase;
#pragma unroll
            for (uint32_t i = 0; i < kPTW; ++i) {
                f8v v = out[i][j];
                if constexpr (RB != 0)
#pragma unroll
                    for (uint32_t t = 0; t < 8; ++t)
                        v[t] = __builtin_fmaf(-kRbBiasF, corr[RB == 8 ? i : 0][j], v[t]);
                if constexpr (ROWF) {
                    const uint32_t n = nbase + i * 16u;
#pragma unroll
                    for (uint32_t t = 0; t < 8; ++t) v[t] *= Rs[n + t];
                }
                /* Packed in whole registers (bf16x2_rne, f32_to_bf16's bits). */
                *(uint4*)(crow + i * 16u) =
                    make_uint4(bf16x2_rne(v[0], v[1]), bf16x2_rne(v[2], v[3]),
                               bf16x2_rne(v[4], v[5]), bf16x2_rne(v[6], v[7]));
            }
        }
    }
    pre.end(bn);
}
