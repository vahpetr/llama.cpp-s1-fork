/* r3d_mla.hip -- mla_attn: absorbed MLA over a shared latent cache and split history, ported
 * from libr4d/r4d_mla.hip for RDNA3 (Ling/DeepSeek's decode-side MLA).
 *
 *     out[r, head, :] = softmax_j( scale * ( q[r, head, :] . kv[j, :] ) ) . kv[j, :]
 *
 * over one page table a row and a live length a row, the value being the latent itself. A wave is
 * a (query row, head): lane l holds latent columns 16l..16l+15, so a score is one wave sum, then
 * scale. The running softmax is online (a rescaling max/den update per token), exactly the libr4d
 * kernel's: a row's bytes do not depend on the batch it is in. A short batch splits its history
 * over the z axis, one (value[512], max, den) f32 partial per (row, head, split) in the scratch
 * arena, and merge joins the partials against the global maximum before the single narrowing.
 *
 * RDNA4 -> RDNA3, and what this unit does NOT carry: libr4d serves the mla_attn op with three
 * kernels -- the wave row above (vectorised), the head-tiled WMMA `attend_matrix` (16 heads a
 * block, PAIR/UNION page pairing) and the row-tiled WMMA `attend_rows` (64 heads a workgroup).
 * The two WMMA kernels gather their fragments in RDNA4's lane map (8 bf16 a lane, k split across
 * the half-wave) and their LDS tiles are built around those gathers; bf16 wave matrix exists on
 * gfx11 (v_wmma_f32_16x16x16_bf16 assembles on gfx1100 and gfx1151 alike, verified by probe), but
 * re-deriving the 520/584-pitch tile gathers for libr3d's fragment layer is a kernel rewrite this
 * port does not attempt. The matrix and rows rows therefore land over THIS kernel -- the same
 * arithmetic the wave row runs, at their own head bands and priorities, so the op is served at
 * every geometry libr4d declares and the value checks hold at the oracle's tolerance. Their
 * tiling was a bandwidth optimisation (one key load for 8/16/64 heads); on RDNA3 it is deferred
 * with the fragment rewrite.
 *
 * The E4M3 cache rows (kv_dtype fp8_e4m3) read the same codes: every E4M3 value is exactly a
 * bf16 (three mantissa bits against seven, an exponent range bf16 contains), so a code decodes
 * to the value the bf16 kernels always held and the arithmetic past the load is the bf16
 * instance's. gfx11 has no fp8 convert instruction, so the decode is the library's software one
 * (r3d_codecs.h, checked bit for bit against the ABI's).
 *
 * Operands: q [M, heads, 512] bf16, kv [pages, 1, bs, 512] bf16 or E4M3, block_table [M, blocks]
 * i32, len [M] i32, out [M, heads, 512] bf16.
 *
 * The launchers check: the dtypes above; latent_dim 512, heads 1..64, block_size 1..256 (the rows
 * state block_size 4); scale finite and positive; M 1..65535; the shapes, strides and pitches as
 * libr4d's (last axes contiguous, row pitches at least the dense ones). RAD_E_INVAL, RAD_E_DTYPE,
 * RAD_E_SHAPE. The matrix row refuses heads not a multiple of 8 and the rows row heads not a
 * multiple of 32 with RAD_E_UNSUPPORTED, no launch, as libr4d does. Scratch: the split count is
 * min(16, ceil(256 / (M * heads))) capped by the history's 64-token chunks; the arena holds the
 * 256 partials that bound takes, and one too small lowers the split, down to 1, which needs none.
 */
#include "r3d.h"
#include "r3d_args.h"
#include "r3d_common.h"
#include "r3d_codecs.h"
#include "r3d_launch.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>

namespace {

constexpr int D = 512, PART = D + 2, kRopeDim = 64;
constexpr int64_t kScratchBytes = 512ll * PART * 4;

struct Meta {
    long qr, qh, kp, kt, bp, bc, lp, orr, oh;
    int rows, heads, blocks, bs, pages, splits;
    float scale;
};

__device__ __forceinline__ void load_latent(const uint16_t* p, float (&v)[16]) {
    if (!((uintptr_t)p & 15)) {
        const uint4 a = *(const uint4*)p, b = *(const uint4*)(p + 8);
        const uint32_t packed[8] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
#pragma unroll
        for (int j = 0; j < 16; ++j)
            v[j] = bf16_to_f32((uint16_t)(packed[j / 2] >> (16 * (j & 1))));
    } else {
#pragma unroll
        for (int j = 0; j < 16; ++j) v[j] = bf16_to_f32(p[j]);
    }
}
/* E4M3: one code at a time, the library's software decode (no fp8 convert on gfx11). The order
 * is the natural one, as libr4d's packed decode's. */
__device__ __forceinline__ void load_latent(const uint8_t* p, float (&v)[16]) {
#pragma unroll
    for (int j = 0; j < 16; ++j) v[j] = e4m3_to_f32(p[j]);
}

/* One wave a (row, head, split): the latent columns 16l..16l+15 of the query held per lane, the
 * score one wave sum, the running softmax online, the partial (value, max, den) per split. */
template <typename K>
__global__ __launch_bounds__(128) void attend_mla(const uint16_t* __restrict__ q, const K* __restrict__ kv,
                                                  const int* __restrict__ bt,
                                                  const int* __restrict__ len, uint16_t* __restrict__ out,
                                                  float* __restrict__ scratch, Meta m) {
    const int lane = threadIdx.x & 31, head = blockIdx.y * 4 + (threadIdx.x >> 5), r = blockIdx.x,
              split = blockIdx.z;
    if (head >= m.heads) return;
    const int live = std::min(std::max(len[(long)r * m.lp], 0), m.blocks * m.bs);
    const int begin = (int)((long)live * split / m.splits),
              end = (int)((long)live * (split + 1) / m.splits);
    float query[16], value[16] = {};
    load_latent(q + (long)r * m.qr + (long)head * m.qh + lane * 16, query);
    float max_score = -INFINITY, den = 0;
    for (int token = begin; token < end; ++token) {
        const int page = bt[(long)r * m.bp + (token / m.bs) * m.bc];
        if (page < 0 || page >= m.pages) continue;
        const K* const row = kv + (long)page * m.kp + (token % m.bs) * m.kt;
        float key[16];
        load_latent(row + lane * 16, key);
        float score = 0;
#pragma unroll
        for (int j = 0; j < 16; ++j) score += query[j] * key[j];
        score = wave_sum(score) * m.scale;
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

template <typename K>
__global__ __launch_bounds__(128) void merge_mla(const float* __restrict__ scratch,
                                                 uint16_t* __restrict__ out, Meta m) {
    const int lane = threadIdx.x & 31, head = blockIdx.y * 4 + (threadIdx.x >> 5), r = blockIdx.x;
    if (head >= m.heads) return;
    const float* src = scratch + ((long)r * m.heads + head) * m.splits * PART;
    float max_score = -INFINITY;
    for (int s = 0; s < m.splits; ++s)
        if (src[s * PART + D + 1] > 0) max_score = fmaxf(max_score, src[s * PART + D]);
    float value[16] = {}, den = 0;
    for (int s = 0; s < m.splits; ++s) {
        const float part_den = src[s * PART + D + 1];
        if (!(part_den > 0)) continue;
        const float w = expf(src[s * PART + D] - max_score);
        den += part_den * w;
#pragma unroll
        for (int j = 0; j < 16; ++j) value[j] += src[s * PART + lane * 16 + j] * w;
    }
#pragma unroll
    for (int j = 0; j < 16; ++j)
        out[(long)r * m.orr + (long)head * m.oh + lane * 16 + j] =
            f32_to_bf16(den > 0 ? value[j] / den : 0);
}

/* K is the cache's element: uint16_t for a bf16 cache, uint8_t for an E4M3 one. `head_mod` is the
 * row's head band's refusal (the matrix row's 8, the rows row's 32, the wave row's none): a head
 * count outside it is RAD_E_UNSUPPORTED, no launch, as libr4d's launchers answer. */
template <typename K, int HEAD_MOD>
int mla_attn_body(const RadArgs* a, RadStream stream) {
    constexpr uint32_t KV = sizeof(K) == 1 ? (uint32_t)RAD_F8E4M3 : (uint32_t)RAD_BF16;
    if (!a || a->n_t < 5) return RAD_E_INVAL;
    const auto& q = a->t[0];
    const auto& kv = a->t[1], &bt = a->t[2], &len = a->t[3], &o = a->t[4];
    const long heads = r3d_geti_or(a, "heads", 0);
    if (q.dtype != RAD_BF16 || kv.dtype != KV || o.dtype != RAD_BF16 || bt.dtype != RAD_I32 ||
        len.dtype != RAD_I32)
        return RAD_E_DTYPE;
    for (int i = 0; i < 5; ++i)
        if (!a->t[i].data) return RAD_E_INVAL;
    const long bs = r3d_geti_or(a, "block_size", 0);
    const float scale = (float)r3d_getf(a, "scale", 0);
    if (r3d_geti_or(a, "latent_dim", 0) != D || heads < 1 || heads > 64 || bs < 1 || bs > 256 ||
        !std::isfinite(scale) || scale <= 0 || q.rank != 3 || q.shape[0] < 1 ||
        q.shape[0] > 65535 || q.shape[1] != heads || q.shape[2] != D || q.stride[2] != 1 ||
        q.stride[1] < D || q.stride[0] < heads * q.stride[1] || kv.rank != 4 || kv.shape[0] < 1 ||
        kv.shape[0] > INT_MAX || kv.shape[1] != 1 || kv.shape[2] != bs || kv.shape[3] != D ||
        kv.stride[3] != 1 || kv.stride[2] < D || kv.stride[0] < bs * kv.stride[2] || bt.rank != 2 ||
        bt.shape[0] != q.shape[0] || bt.shape[1] < 1 || bt.shape[1] > INT_MAX / bs ||
        bt.stride[1] < 1 || bt.stride[0] < bt.shape[1] * bt.stride[1] || len.rank != 1 ||
        len.shape[0] != q.shape[0] || len.stride[0] < 1 || o.rank != 3 ||
        o.shape[0] != q.shape[0] || o.shape[1] != heads || o.shape[2] != D || o.stride[2] != 1 ||
        o.stride[1] < D || o.stride[0] < heads * o.stride[1])
        return RAD_E_SHAPE;
    if (HEAD_MOD && heads % HEAD_MOD) return RAD_E_UNSUPPORTED;

    const long jobs = q.shape[0] * heads;
    /* A row's bytes must not depend on the batch it is in: the split count is a function of the
     * head count and the job count alone (libr4d's rule for this kernel). */
    int splits = (int)std::min(16l, (256l + jobs - 1) / jobs);
    splits = (int)std::max(1l, std::min((long)splits, (bt.shape[1] * bs + 63) / 64));
    if (!a->scratch || a->scratch_bytes < kScratchBytes) splits = 1;
    const Meta m{ q.stride[0], q.stride[1],      kv.stride[0],  kv.stride[2],
                  bt.stride[0], bt.stride[1],    len.stride[0], o.stride[0],
                  o.stride[1],  (int)q.shape[0], (int)heads,    (int)bt.shape[1],
                  (int)bs,      (int)kv.shape[0], splits,       scale };

    R3D_KLAUNCH(attend_mla<K>, dim3((unsigned)m.rows, (unsigned)((m.heads + 3) / 4),
                                    (unsigned)m.splits),
                dim3(128), (hipStream_t)stream, (const uint16_t*)q.data, (const K*)kv.data,
                (const int*)bt.data, (const int*)len.data, (uint16_t*)o.data,
                (float*)a->scratch, m);
    int rc = hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
    if (rc == RAD_OK && splits > 1) {
        R3D_KLAUNCH(merge_mla<K>, dim3((unsigned)m.rows, (unsigned)((m.heads + 3) / 4)), dim3(128),
                    (hipStream_t)stream, (const float*)a->scratch, (uint16_t*)o.data, m);
        rc = hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
    }
    return rc;
}


/* ---------------------------------------------------------------- the decompressed chain's
 * expand, gate and pack ops (libr4d's expand_body / gate_slice_body / q_pack_body /
 * expand_rows_body). All four are vectorised f32 element-wise kernels -- no WMMA -- so they port
 * verbatim but for the launch path (r4d_emit -> this unit's EXP_EMIT) and the helper renames. */

/* The launch r4d_emit gives: status from hipGetLastError, returned straight from the body. */
#define EXP_EMIT(stream, kern, grid, block, ...)                                          \
    do {                                                                                  \
        kern<<<grid, block, 0, (hipStream_t)stream>>>(__VA_ARGS__);                       \
        if (hipGetLastError() != hipSuccess) return RAD_E_DEVICE;                         \
    } while (0)

/* The expand op of decompressed MLA prefill: a block [offset, offset+M) of the latent cache's
 * rows through the sequence's page table, expanded by kv_b into the scratch page, page first:
 * [pages, heads, block_size, 512], one block of 16 rows a page, so the prefill reads the scratch
 * as a paged cache with the identity page table. K = [K_nope 128 | rope 64 | 0 64],
 * V = [V 128 | 0 128]. K_nope and V are the absorb and expand halves of project_expand_rows over
 * kv_b's key and value rows, F32 accumulation; the rope is the cache row's rotated key, copied
 * per head. A row past the sequence's live rows, or on a missing page, expands to zero, so a
 * partial block leaves no stale bytes in a reused scratch page. */
struct ExpandMeta {
    long kp, kt, wp, spg, hs, rr, bp;  /* cache page/row, weight, scratch and block-table row strides */
    int rows, heads, bs, pages, bt_blocks, bc, offset, ngroups, seq;
    int pps;                       /* the pages one sequence slot owns of the scratch */
    int* eo;                       /* the per-sequence block extent, written by one thread each */
};
template <int R>
__global__ void expand_kv(const uint16_t* kv, const int* bt, const int* su, const uint16_t* w,
                          uint16_t* out, ExpandMeta m) {
    const int lane = threadIdx.x & 31, col = blockIdx.x * 4 + (threadIdx.x >> 5), head = blockIdx.y;
    const int z = blockIdx.z, seq = z / m.ngroups, group = z - seq * m.ngroups, r0 = group * R;
    const int* bt_s = bt + (long)seq * m.bp;
    const int su_s = su[seq];
    /* The out's base for this sequence and head: the slot's pages, then the head's slice. */
    const long ob = (long)seq * m.pps * m.spg + (long)head * m.hs;
    /* One wave a column, as in project_expand_rows: columns 0-127 through kv_b's key rows to
     * K_nope, 128-255 through its value rows to V, the latter's out column +256. */
    const bool v = col >= 128;
    const int c = v ? col - 128 : col;
    const uint16_t* const wr = w + ((long)head * 256 + (v ? 128 : 0) + c) * m.wp;
    const uint16_t* xr[R];
    bool ok[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int srow = m.offset + min(r0 + r, m.rows - 1);
        const int blk = srow / m.bs;
        const int page = (srow < su_s && blk < m.bt_blocks) ? bt_s[(long)blk * m.bc] : -1;
        ok[r] = srow < su_s && page >= 0 && page < m.pages;
        xr[r] = kv + (long)(ok[r] ? page : 0) * m.kp + (ok[r] ? srow % m.bs : 0) * m.kt;
    }
    /* The block's live rows for this sequence, written once so the scratch's seqused is exact;
     * 0 for a sequence whose history ends at or before the block, so the partial stays empty. */
    if (col == 0 && lane == 0 && head == 0 && group == 0)
        m.eo[seq] = su_s > m.offset ? (su_s - m.offset < m.rows ? su_s - m.offset : m.rows) : 0;
    float sum[R];
#pragma unroll
    for (int r = 0; r < R; ++r) sum[r] = 0;
    for (int j = lane; j < D; j += 32) {
        const float wv = bf16_to_f32(wr[j]);
#pragma unroll
        for (int r = 0; r < R; ++r) sum[r] = fmaf(ok[r] ? bf16_to_f32(xr[r][j]) : 0.0f, wv, sum[r]);
    }
    float mine = 0;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        sum[r] = r3d_xor_sum<32>(sum[r]);
        if (lane == r) mine = sum[r];
    }
    if (lane < R && r0 + lane < m.rows) {
        const int r = r0 + lane;  /* the block row's page and row in the page */
        out[ob + (long)(r / m.bs) * m.spg + (long)(r % m.bs) * m.rr + (v ? 256 : 0) + c] =
            f32_to_bf16(mine);
    }
}
/* The rope and the two pads of each expanded row: the rope is the cache row's rotated key,
 * copied per head; the pads stay zero. */
__global__ void expand_fill(const uint16_t* kv, const int* bt, const int* su, uint16_t* out,
                            ExpandMeta m) {
    const int head = blockIdx.x, row = blockIdx.y, t = threadIdx.x, seq = blockIdx.z;
    const int* bt_s = bt + (long)seq * m.bp;
    const int su_s = su[seq];
    const int srow = m.offset + row;
    const int blk = srow / m.bs;
    const int page = (srow < su_s && blk < m.bt_blocks) ? bt_s[(long)blk * m.bc] : -1;
    const bool ok = srow < su_s && page >= 0 && page < m.pages;
    const uint16_t* cr = kv + (long)(ok ? page : 0) * m.kp + (ok ? srow % m.bs : 0) * m.kt;
    uint16_t* o = out + (long)seq * m.pps * m.spg + (long)head * m.hs
                   + (long)(row / m.bs) * m.spg + (long)(row % m.bs) * m.rr;
    if (t < kRopeDim) o[128 + t] = ok ? cr[D + t] : (uint16_t)0;
    else if (t < 2 * kRopeDim) o[192 + (t - kRopeDim)] = 0;
    else o[384 + (t - 2 * kRopeDim)] = 0;
}
/* Operands: kv [pages, 1, block_size, >= 576], block_table [seq, blocks], seqused [seq], w
 * [heads*256, 512], out the scratch page, page first: [pages, heads, block_size, 512], the
 * sequence axis on the page axis (one slot per sequence, pages % slots == 0, `slots` the
 * page axis' slot count - the deployment's, so the step's sequences ride the first slots),
 * offset and rows (a praw i32 pair whose data is a host pointer - the op reads the values
 * on the host and bakes them into the launch; the kernel never touches the operand), extent
 * [seq]. The M param is the band's high: the engine's issue geometry collapses the range to
 * the band's upper bound (rad_abi.h), so the block's row count comes from the operand, not
 * the param. The block's rows must sit inside each sequence's table; the extent is written
 * per sequence. */
int expand_body(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 7) return RAD_E_INVAL;
    const auto &kv = a->t[0], &bt = a->t[1], &su = a->t[2], &w = a->t[3], &o = a->t[4],
                &off = a->t[5], &eo = a->t[6];
    const long heads = r3d_geti_or(a, "heads", 0), bs = r3d_geti_or(a, "block_size", 0),
               M = r3d_geti_or(a, "M", 0);
    if (kv.dtype != RAD_BF16 || bt.dtype != RAD_I32 || su.dtype != RAD_I32 || w.dtype != RAD_BF16 ||
        o.dtype != RAD_BF16 || off.dtype != RAD_I32 || eo.dtype != RAD_I32)
        return RAD_E_DTYPE;
    if (!kv.data || !bt.data || !su.data || !w.data || !o.data || !off.data || !eo.data)
        return RAD_E_INVAL;
    if (off.rank != 1 || off.shape[0] != 2 || !r3d_contig(&off)) return RAD_E_SHAPE;
    const int32_t* offp = (const int32_t*)off.data;
    const long offset = offp[0];  /* the per-issue block start */
    const long rows   = offp[1];  /* the block's rows this issue expands */
    /* The out is the scratch page, page first: [pages, heads, block_size, 512]. The op expands
     * M rows of each sequence's block into that sequence's slot (pages_per_slot pages at the
     * front of the page axis); the extent array is written once per sequence. */
    long spg = 0, hs = 0, rr = 0;
    int64_t P = 0, pps = 0;
    if (o.rank != 4) return RAD_E_SHAPE;
    P   = o.shape[0];
    spg = o.stride[0];
    hs  = o.stride[1];
    rr  = o.stride[2];
    const int64_t ns = bt.shape[0];
    const int64_t slots = r3d_geti_or(a, "slots", 0);
    if (ns < 1 || slots < 1 || slots > 65535 || ns > slots || P % slots) return RAD_E_SHAPE;
    pps = P / slots;
    if (M < 1 || M > 65535 || rows < 1 || rows > M || r3d_geti_or(a, "latent_dim", 0) != D ||
        r3d_geti_or(a, "rope_dim", 0) != kRopeDim || heads < 1 || heads > 64 || bs < 1 || bs > 256 ||
        offset < 0 || ns > 65535 ||
        kv.rank != 4 || kv.shape[0] < 1 || kv.shape[0] > INT_MAX || kv.shape[1] != 1 ||
        kv.shape[2] != bs || kv.shape[3] < D + kRopeDim || kv.stride[3] != 1 || kv.stride[2] < D + kRopeDim ||
        kv.stride[0] < bs * kv.stride[2] || bt.rank != 2 || bt.shape[1] < 1 ||
        bt.shape[1] > INT_MAX / bs || bt.stride[1] < 1 ||
        bt.stride[0] < bt.shape[1] * bt.stride[1] || (int64_t)bt.shape[1] * bs < (int64_t)offset + rows ||
        su.rank != 1 || su.shape[0] != ns || !r3d_contig(&su) || w.rank != 2 ||
        w.shape[0] != heads * 256 || w.shape[1] != D || w.stride[1] != 1 || w.stride[0] < D ||
        eo.rank != 1 || eo.shape[0] != ns || !r3d_contig(&eo) ||
        o.shape[1] != heads || o.shape[2] != bs || o.shape[3] != 512 || o.stride[3] != 1 ||
        rr < 512 || hs < bs * rr || spg < (int64_t)heads * hs ||
        pps < (rows + bs - 1) / bs || pps > INT_MAX)
        return RAD_E_SHAPE;
    ExpandMeta m{ kv.stride[0], kv.stride[2], w.stride[0], spg, hs, rr, bt.stride[0],
                  (int)rows, (int)heads, (int)bs, (int)kv.shape[0], (int)bt.shape[1],
                  (int)bt.stride[1], (int)offset, 0, (int)ns, (int)pps, (int*)eo.data };
    /* The largest of 8, 4, 2 and 1 rows a group that the batch fills. */
    const int R = m.rows >= 8 ? 8 : m.rows >= 4 ? 4 : m.rows >= 2 ? 2 : 1;
#define EXPAND_LAUNCH(RR)                                                                           \
    do {                                                                                           \
        const unsigned groups = (unsigned)((m.rows + RR - 1) / RR);                                 \
        ExpandMeta mm = m;                                                                          \
        mm.ngroups = (int)groups;                                                                   \
        EXP_EMIT(stream, expand_kv<RR>,                                                           \
                dim3(64, m.heads, (unsigned)m.seq * groups), dim3(128),                              \
                (const uint16_t*)kv.data, (const int*)bt.data, (const int*)su.data,                 \
                (const uint16_t*)w.data, (uint16_t*)o.data, mm);                                    \
        EXP_EMIT(stream, expand_fill, dim3(m.heads, m.rows, m.seq), dim3(256),                       \
                (const uint16_t*)kv.data, (const int*)bt.data, (const int*)su.data,                  \
                (uint16_t*)o.data, mm);                                                             \
        return RAD_OK;                                                                             \
    } while (0)
    if (R == 8) EXPAND_LAUNCH(8);
    if (R == 4) EXPAND_LAUNCH(4);
    if (R == 2) EXPAND_LAUNCH(2);
    EXPAND_LAUNCH(1);
#undef EXPAND_LAUNCH
}
/* The gate + slice op of the decompressed prefill (the note's 1.2): the paged_store rounding
 * chain on the prefill row's output, its first 128 columns. The value is already rounded to
 * BF16 by the row, so its rounding is the value itself; the gate's sigmoid is rounded to BF16
 * before the product, as in paged_store. */
struct GateMeta {
    long xr, xh, gr, orr, oh;
};
__global__ void gate_slice(const uint16_t* x, const uint16_t* gate, uint16_t* out, GateMeta m) {
    const int c = threadIdx.x, head = blockIdx.y, r = blockIdx.x;
    const float g = gate
                        ? bf16_to_f32(f32_to_bf16(
                              1.0f / (1.0f + expf(-bf16_to_f32(gate[(long)r * m.gr + head])))))
                        : 1.0f;
    out[(long)r * m.orr + (long)head * m.oh + c] =
        f32_to_bf16(bf16_to_f32(x[(long)r * m.xr + (long)head * m.xh + c]) * g);
}
/* Operands: x [M, heads, >= 128], gate [M, >= heads] (optional), out [M, heads, 128]. */
int gate_slice_body(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 3) return RAD_E_INVAL;
    RadTensor x = a->t[0], o = a->t[2];
    const RadTensor* gate = r3d_opt(a, 1);
    const long heads = r3d_geti_or(a, "heads", 0), in_dim = r3d_geti_or(a, "in_dim", 0);
    auto heads_view = [&](RadTensor& t, long width) {
        if (width > 0 && t.rank == 2 && t.shape[1] == heads * width) {
            t.rank = 3;
            t.shape[1] = heads;
            t.shape[2] = width;
            t.stride[2] = t.stride[1];
            t.stride[1] *= width;
        }
    };
    heads_view(x, in_dim);
    heads_view(o, 128);
    if (x.dtype != RAD_BF16 || o.dtype != RAD_BF16 || (gate && gate->dtype != RAD_BF16))
        return RAD_E_DTYPE;
    if (!x.data || !o.data) return RAD_E_INVAL;
    if (heads < 1 || heads > 64 || in_dim < 128 || in_dim > 512 || x.rank != 3 ||
        x.shape[0] < 1 || x.shape[0] > 65535 || x.shape[1] != heads || x.shape[2] != in_dim ||
        x.stride[2] != 1 || x.stride[1] < in_dim || x.stride[0] < heads * x.stride[1] ||
        o.rank != 3 || o.shape[0] != x.shape[0] || o.shape[1] != heads || o.shape[2] != 128 ||
        o.stride[2] != 1 || o.stride[1] < 128 || o.stride[0] < heads * o.stride[1] ||
        (gate && (gate->rank != 2 || gate->shape[0] != x.shape[0] || gate->shape[1] < heads ||
                  gate->stride[1] != 1)))
        return RAD_E_SHAPE;
    const GateMeta m{ x.stride[0], x.stride[1], gate ? (long)gate->stride[0] : 0L, o.stride[0],
                      o.stride[1] };
    EXP_EMIT(stream, gate_slice, dim3((int)x.shape[0], (int)heads), dim3(128),
             (const uint16_t*)x.data, gate ? (const uint16_t*)gate->data : nullptr,
             (uint16_t*)o.data, m);
    return RAD_OK;
}
/* The query pack of decompressed MLA prefill: the step's query rows in the padded head layout
 * [nope 128 | rope 64 | 0 64] per head, from the absorbed path's two projections. The pad
 * columns stay zero, so the 256-wide score is the 192-wide dot product. */
__global__ void q_pack(const uint16_t* nope, const uint16_t* rope, uint16_t* out, long nr, long rr,
                       long orr) {
    const int r = blockIdx.x, h = blockIdx.y, c = threadIdx.x;
    uint16_t v = 0;
    if (c < 128) v = nope[(long)r * nr + (long)h * 128 + c];
    else if (c < 192) v = rope[(long)r * rr + (long)h * 64 + (c - 128)];
    out[(long)r * orr + (long)h * 256 + c] = v;
}
/* Operands: q_nope [M, heads*128], q_rope [M, heads*64], out [M, heads*256] or [M, heads, 256]. */
int q_pack_body(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 3) return RAD_E_INVAL;
    const RadTensor& n = a->t[0], &rp = a->t[1];
    RadTensor o = a->t[2];
    const long heads = r3d_geti_or(a, "heads", 0);
    if (n.dtype != RAD_BF16 || rp.dtype != RAD_BF16 || o.dtype != RAD_BF16) return RAD_E_DTYPE;
    if (!n.data || !rp.data || !o.data) return RAD_E_INVAL;
    if (o.rank == 3 && o.shape[1] == heads && o.shape[2] == 256 && o.stride[2] == 1 &&
        o.stride[1] == 256) {
        o.rank = 2;
        o.shape[1] = heads * 256;
        o.stride[1] = 1;
    }
    if (heads < 1 || heads > 64 || n.rank != 2 || n.shape[0] < 1 || n.shape[0] > 65535 ||
        n.shape[1] != heads * 128 || n.stride[1] != 1 || n.stride[0] < heads * 128 ||
        rp.rank != 2 || rp.shape[0] != n.shape[0] || rp.shape[1] != heads * 64 || rp.stride[1] != 1 ||
        rp.stride[0] < heads * 64 || o.rank != 2 || o.shape[0] != n.shape[0] ||
        o.shape[1] != heads * 256 || o.stride[1] != 1 || o.stride[0] < heads * 256)
        return RAD_E_SHAPE;
    EXP_EMIT(stream, q_pack, dim3((int)n.shape[0], (int)heads), dim3(256),
             (const uint16_t*)n.data, (const uint16_t*)rp.data, (uint16_t*)o.data,
             (long)n.stride[0], (long)rp.stride[0], (long)o.stride[0]);
    return RAD_OK;
}
/* The dense expand of the decompressed chain: the step's own rows, still in the arch's row
 * buffer (the normed latent 512 | the rotated key 64), through kv_b into the scratch page,
 * page first, each sequence's rows into its own slot: batch row t (cu_seqlens order) goes to
 * slot s = its sequence, row t - cu[s] of the slot. The paged form reads the history blocks
 * from the latent cache; this one reads the chunk's rows before the store, where the page
 * table's 16-token alignment does not reach the chunk's start. The optional pages operand is
 * the scratch's identity page table [seq, pages], entry (s, p) = s * pps + p for p < pps and
 * -1 past the slot; the chain's first op writes it, the partials read it as the block table. */
struct ExpandRowsMeta {
    long xr, wp, spg, hs, rr;  /* row pitch, weight pitch, the out's page, head and row strides */
    int rows, heads, bs, nslot, pps;  /* rows: the batch rows; nslot: the sequences */
    long rps;                       /* the rows one slot holds, pps * bs */
    const int* cu;                  /* [nslot+1] the batch row of each sequence's first row */
};
/* The scratch's identity page table, entry (s, p) the physical page s's slot owns (s * pps + p),
 * or -1 past the slot so an out-of-slot lookup is masked rather than aliasing another slot. */
__global__ void pages_fill(int* tbl, long n, long P, int pps) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) {
        const long p = i % P;
        tbl[i] = p < pps ? (int)((i / P) * pps + p) : -1;
    }
}
template <int R>
__global__ void expand_rows_kv(const uint16_t* x, const uint16_t* w, uint16_t* out,
                               ExpandRowsMeta m) {
    const int lane = threadIdx.x & 31, col = blockIdx.x * 4 + (threadIdx.x >> 5), head = blockIdx.y,
              r0 = blockIdx.z * R;
    /* One wave a column, as in expand_kv: columns 0-127 through kv_b's key rows to K_nope,
     * 128-255 through its value rows to V, the latter's out column +256. */
    const bool v = col >= 128;
    const int c = v ? col - 128 : col;
    const uint16_t* const wr = w + ((long)head * 256 + (v ? 128 : 0) + c) * m.wp;
    const uint16_t* xr[R];
    long oa[R];
    bool on[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int t = min(r0 + r, m.rows - 1);
        /* The batch row's sequence (cu's row offsets) and its row within the slot; a row past
         * the slot is clamped to the slot's last row and left unwritten. */
        int s = 0;
        while (s + 1 < m.nslot && t >= m.cu[s + 1]) ++s;
        const long j = (long)t - m.cu[s];
        on[r] = j >= 0 && j < m.rps;
        xr[r] = x + (long)t * m.xr;
        oa[r] = on[r] ? (long)s * m.pps * m.spg + (j / m.bs) * m.spg + (j % m.bs) * m.rr : 0;
    }
    float sum[R];
#pragma unroll
    for (int r = 0; r < R; ++r) sum[r] = 0;
    for (int j = lane; j < D; j += 32) {
        const float wv = bf16_to_f32(wr[j]);
#pragma unroll
        for (int r = 0; r < R; ++r) sum[r] = fmaf(bf16_to_f32(xr[r][j]), wv, sum[r]);
    }
    float mine = 0;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        sum[r] = r3d_xor_sum<32>(sum[r]);
        if (lane == r) mine = sum[r];
    }
    if (lane < R && r0 + lane < m.rows && on[lane])
        out[oa[lane] + (long)head * m.hs + (v ? 256 : 0) + c] = f32_to_bf16(mine);
}
/* The rope and the two pads of each expanded row: the rope is the row's rotated key, copied
 * per head; the pads stay zero, so a reused page's rows hold no stale bytes. */
__global__ void expand_rows_fill(const uint16_t* x, uint16_t* out, ExpandRowsMeta m) {
    const int head = blockIdx.x, t = blockIdx.y, th = threadIdx.x;
    int s = 0;
    while (s + 1 < m.nslot && t >= m.cu[s + 1]) ++s;
    const long j = (long)t - m.cu[s];
    if (j < 0 || j >= m.rps) return;
    const uint16_t* cr = x + (long)t * m.xr;
    uint16_t* o = out + (long)s * m.pps * m.spg + (long)head * m.hs
                   + (j / m.bs) * m.spg + (j % m.bs) * m.rr;
    if (th < kRopeDim) o[128 + th] = cr[D + th];
    else if (th < 2 * kRopeDim) o[192 + (th - kRopeDim)] = 0;
    else o[384 + (th - 2 * kRopeDim)] = 0;
}
/* Operands: x [M, >= latent + rope] bf16 (the arch's row buffer, the batch's rows), w
 * [heads*256, 512], cu [seq+1] i32 (the batch row of each sequence's first row), out the
 * scratch page, page first: [pages, heads, block_size, 512], one slot per seq, and the
 * optional pages table [seq, pages] i32 it writes, row pitch pages. `slots` is the page
 * axis' slot count (the scratch is declared with the deployment's slot count; the step's
 * sequences ride the first of them), so a slot's pages = pages / slots. */
int expand_rows_body(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 4) return RAD_E_INVAL;
    const RadTensor& x = a->t[0], &w = a->t[1], &cu = a->t[2], &o = a->t[3];
    const RadTensor* tbl = r3d_opt(a, 4);
    const long heads = r3d_geti_or(a, "heads", 0), bs = r3d_geti_or(a, "block_size", 0),
               band = r3d_geti_or(a, "M", 0);
    if (x.dtype != RAD_BF16 || w.dtype != RAD_BF16 || cu.dtype != RAD_I32 || o.dtype != RAD_BF16)
        return RAD_E_DTYPE;
    if (tbl && tbl->dtype != RAD_I32) return RAD_E_DTYPE;
    if (!x.data || !w.data || !cu.data || !o.data) return RAD_E_INVAL;
    long spg = 0, hs = 0, rr = 0;
    int64_t P = 0, ns = 0, pps = 0;
    if (cu.rank != 1 || cu.shape[0] < 2 || !r3d_contig(&cu)) return RAD_E_SHAPE;
    ns  = cu.shape[0] - 1;
    if (o.rank != 4) return RAD_E_SHAPE;
    P   = o.shape[0];
    spg = o.stride[0];
    hs  = o.stride[1];
    rr  = o.stride[2];
    const long slots = r3d_geti_or(a, "slots", 0);
    if (ns > 65535 || slots < 1 || slots > 65535 || ns > slots || P % slots) return RAD_E_SHAPE;
    pps = P / slots;
    /* The engine's issue geometry collapses the M range to the band's high; the batch's row
     * count is the row buffer's, the param caps it (as paged_body does from its query). */
    if (x.rank != 2 || x.shape[0] < 1 || x.shape[0] > 65535 || x.shape[1] < D + kRopeDim ||
        x.stride[1] != 1)
        return RAD_E_SHAPE;
    const long M = x.shape[0];
    if (band > 0 && M > band || r3d_geti_or(a, "latent_dim", 0) != D ||
        r3d_geti_or(a, "rope_dim", 0) != kRopeDim || heads < 1 || heads > 64 || bs < 1 || bs > 256 ||
        w.rank != 2 || w.shape[0] != heads * 256 || w.shape[1] != D ||
        w.stride[1] != 1 || w.stride[0] < D || o.shape[1] != heads || o.shape[2] != bs ||
        o.shape[3] != 512 || o.stride[3] != 1 || rr < 512 || hs < bs * rr ||
        spg < (int64_t)heads * hs || pps < (M + bs - 1) / bs || pps > INT_MAX ||
        (tbl && (tbl->rank != 2 || tbl->shape[0] != ns || tbl->shape[1] != P || !r3d_contig(tbl))))
        return RAD_E_SHAPE;
    const ExpandRowsMeta m{ x.stride[0], w.stride[0], spg, hs, rr, (int)M, (int)heads, (int)bs,
                            (int)ns, (int)pps, (long)pps * bs, (const int*)cu.data };
    /* The largest of 8, 4, 2 and 1 rows a group that the batch fills. */
    const int R = m.rows >= 8 ? 8 : m.rows >= 4 ? 4 : m.rows >= 2 ? 2 : 1;
#define EXPAND_ROWS_LAUNCH(RR)                                                                      \
    do {                                                                                           \
        const unsigned groups = (unsigned)((m.rows + RR - 1) / RR);                                \
        EXP_EMIT(stream, expand_rows_kv<RR>, dim3(64, m.heads, groups), dim3(128),               \
                 (const uint16_t*)x.data, (const uint16_t*)w.data,                                 \
                 (uint16_t*)o.data, m);                                                            \
        EXP_EMIT(stream, expand_rows_fill, dim3(m.heads, m.rows), dim3(256),                       \
                 (const uint16_t*)x.data, (uint16_t*)o.data, m);                                   \
        if (!tbl) return RAD_OK;                                                                   \
        EXP_EMIT(stream, pages_fill, dim3((unsigned)((ns * P + 255) / 256)),                       \
                 dim3(256), (int*)tbl->data, (long)ns * P, P, (int)pps);                           \
        return RAD_OK;                                                                             \
    } while (0)
    if (R == 8) EXPAND_ROWS_LAUNCH(8);
    if (R == 4) EXPAND_ROWS_LAUNCH(4);
    if (R == 2) EXPAND_ROWS_LAUNCH(2);
    EXPAND_ROWS_LAUNCH(1);
#undef EXPAND_ROWS_LAUNCH
}

}  /* namespace */

extern "C" int r3d_rad_mla_attn(const RadArgs* a, RadStream stream) {
    return mla_attn_body<uint16_t, 0>(a, stream);
}
extern "C" int r3d_rad_mla_attn_matrix(const RadArgs* a, RadStream stream) {
    return mla_attn_body<uint16_t, 8>(a, stream);
}
extern "C" int r3d_rad_mla_attn_rows(const RadArgs* a, RadStream stream) {
    return mla_attn_body<uint16_t, 32>(a, stream);
}
/* The same three rows over an E4M3 latent cache (kv_dtype fp8_e4m3). */
extern "C" int r3d_rad_mla_attn_fp8kv(const RadArgs* a, RadStream stream) {
    return mla_attn_body<uint8_t, 0>(a, stream);
}
extern "C" int r3d_rad_mla_attn_matrix_fp8kv(const RadArgs* a, RadStream stream) {
    return mla_attn_body<uint8_t, 8>(a, stream);
}
extern "C" int r3d_rad_mla_attn_rows_fp8kv(const RadArgs* a, RadStream stream) {
    return mla_attn_body<uint8_t, 32>(a, stream);
}
extern "C" int64_t r3d_rad_mla_attn_scratch(const RadArgs*) { return kScratchBytes; }

/* The four decompressed-chain rows of worker H's ledger. */
extern "C" int r3d_rad_mla_expand_paged(const RadArgs* a, RadStream stream) {
    return expand_body(a, stream);
}
extern "C" int r3d_rad_mla_expand_rows(const RadArgs* a, RadStream stream) {
    return expand_rows_body(a, stream);
}
extern "C" int r3d_rad_mla_gate_slice(const RadArgs* a, RadStream stream) {
    return gate_slice_body(a, stream);
}
extern "C" int r3d_rad_mla_q_pack(const RadArgs* a, RadStream stream) {
    return q_pack_body(a, stream);
}
