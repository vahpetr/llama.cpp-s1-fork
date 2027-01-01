// R4D paged attention dispatch at one query head per KV head, head_dim 256: plain MHA.
//
// The Unlimited-OCR decoder's 128-wide MHA leg is r4d_attn_paged_h128_gqa1.hip; Ling's geometry
// is the same shape at 256 wide (32 query heads over 32 KV heads, head_dim 256, paged block 16,
// see docs/ARCHITECTURES.md:1249), and no h256 row takes the ratio: the closest rows are the
// gqa-2/4/6/8/12 prefill legs, all at ratios 2 or above. The device code is the generic body
// (r4d_attn_paged_gqa8.hip, parameterised by R4D_ATTN_GQA) instantiated at ratio 1, the same
// pattern as the h128 gqa1 unit, with the h256 option set (G8_P_OPT_256, the 48-key tile and the
// 24-warp workgroup) so a workgroup holds 384 query rows.
//
// This unit serves decompressed MLA prefill: the expand op writes the fixed scratch page,
// and this row's launches run over it -- the causal chunk (the O_PSPLIT form at splits 1, whose
// O/m/l partial seeds the running state) and the per-block history launches (a non-causal segment:
// the row takes causal = 0, klimit = ctx - 1), merged incrementally (r4d_prefill_partial_merge).
// The plain launch below keeps the row usable on the card as a normal prefill row.
#define R4D_ATTN_GQA  1
#define R4D_ATTN_H128 0
#define R4D_ATTN_H256 1

#include "r4d_attn_paged_gqa8.hip"
#include <mutex>

/* Test hooks (r4d_selftest, tests/r4d_emu): the partial-out launch and the two-partial merge.
 * The row's own launcher only takes the O_PSPLIT form when a->splits > 1, so the chain's chunk
 * and block launches get this hook, which pins splits 1 (idx = (tok * q_heads + qhead),
 * nrow = q_total * q_heads, one segment a row). */
extern "C" int r4d_attn_prefill_h256_gqa1_partial(const R4DArgs* a, hipStream_t s) {
    if (a->head_dim != 256 || a->block_size != 16) return -1;
    if (a->kv_heads <= 0 || a->q_heads != a->kv_heads) return -2;
    if (!a->scratch) return -3;
    R4DArgs r = *a;
    r.splits = 1;
    constexpr int BQ = G8_P_BQ;
    dim3 grid((r.q_len + BQ - 1) / BQ, r.kv_heads, r.num_seqs);
    hipLaunchKernelGGL((r4d_attn_prefill_kernel<G8_P_NWARPS, G8_P_TILE, 256, 1, 16, 1,
                                                G8_P_OPT_256 | O_PSPLIT>),
                       grid, dim3(G8_P_NWARPS * 32), 0, s, r);
    CHK8();
    return 0;
}
extern "C" int r4d_attn_prefill_h256_gqa1_partial_merge(const R4DArgs* a, const float* block,
                                                       hipStream_t s) {
    if (a->head_dim != 256 || a->block_size != 16) return -1;
    if (a->kv_heads <= 0 || a->q_heads != a->kv_heads) return -2;
    if (!a->scratch || !block) return -3;
    return r4d_prefill_partial_merge<256, 2>(a, block, s);
}

/* Final normalize: the running table (one segment in the O_PSPLIT f32 O/m/l layout) to bf16 out.
 * The kernel guards each row by its per-sequence ctx, which at splits 1 only needs to be
 * positive: the segment count is one either way, and an empty partial (m at the -3e38 cut)
 * normalises to zero through the tot > 0 check. The running table's callers name no seqused,
 * so where the R4DArgs leaves it null, give the kernel a one. It must sit in memory the
 * kernel can read: on the card a host static is not present (page-not-present), but pinned
 * host memory is mapped into the card's address space, and the value is set host-side before
 * the first launch - no device write, no first-call race between streams. In the emu the
 * kernel runs on the CPU, where the host static is present. */
extern "C" int r4d_attn_prefill_h256_gqa1_combine(const R4DArgs* a, hipStream_t s) {
    if (a->head_dim != 256 || a->block_size != 16) return -1;
    if (a->kv_heads <= 0 || a->q_heads != a->kv_heads) return -2;
    if (!a->scratch) return -3;
    R4DArgs r = *a;
    if (r.num_seqs <= 0) return -2;
    if (!r.seqused_k) {
        if (r.num_seqs != 1) return -2;
        static int* pin = nullptr;
        static std::once_flag done;
        std::call_once(done, [] {
            void* p = nullptr;
            if (hipHostMalloc(&p, 4) == hipSuccess) {
                *(int*)p = 1;
                pin = (int*)p;
            }
        });
        if (!pin) return -4;
        r.seqused_k = pin;
    }
    return r4d_prefill_combine<256, G8_D_JPB, G8_D_VECMIN>(&r, 1, G8_P_TILE, s);
}

/* The decompressed chain's three RadArgs launches: the arch issues them over the expand op's
 * scratch page (read as a paged cache with the scratch's own identity page table) and the f32
 * O/m/l running table. Several sequences ride one launch: cu_seqlens splits the rows, the block
 * table's rows the sequences. */
extern "C" int r4d_rad_attn_partial(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 6) return RAD_E_INVAL;
    const auto &q = a->t[0], &kv = a->t[1], &bt = a->t[2], &su = a->t[3], &cu = a->t[4],
              &os = a->t[5];
    const long M = r4d_geti_or(a, "M", 0), h = r4d_geti_or(a, "heads", 0),
               d = r4d_geti_or(a, "head_dim", 0), bs = r4d_geti_or(a, "block_size", 0);
    if (q.dtype != RAD_BF16 || kv.dtype != RAD_BF16 || bt.dtype != RAD_I32 || su.dtype != RAD_I32 ||
        cu.dtype != RAD_I32 || os.dtype != RAD_F32)
        return RAD_E_DTYPE;
    if (!q.data || !kv.data || !bt.data || !su.data || !cu.data || !os.data) return RAD_E_INVAL;
    if (q.rank < 1 || kv.rank != 4 || bt.rank != 2 || su.rank != 1 || cu.rank != 1 ||
        h < 1 || h > 64 || d != 256 || bs != 16 || M < 1 || q.shape[0] < 1 || kv.shape[0] < 1 ||
        kv.shape[1] != h || kv.shape[2] != bs || kv.shape[3] != 2 * d || kv.stride[2] < 2 * d ||
        kv.stride[3] != 1 || kv.stride[0] < (long long)bs * kv.stride[2] || bt.shape[0] < 1 ||
        bt.shape[0] != su.shape[0] || bt.shape[1] < 1 || bt.stride[1] != 1 ||
        bt.stride[0] < bt.shape[1] || su.shape[0] < 1 || cu.shape[0] != su.shape[0] + 1 ||
        !r4d_contig(&q) || !r4d_contig(&su) || !r4d_contig(&cu) || !r4d_contig(&os) ||
        r4d_numel(&q) != q.shape[0] * h * d || r4d_numel(&os) < q.shape[0] * h * (d + 2))
        return RAD_E_SHAPE;
    const float scale = (float)r4d_getf(a, "scale", 1.0 / std::sqrt((double)d));
    if (!(scale > 0.0f) || !std::isfinite(scale)) return RAD_E_INVAL;
    R4DArgs r{};
    r.q = q.data;
    r.kv = kv.data;
    r.block_table = (const int*)bt.data;
    r.seqused_k = (const int*)su.data;
    r.scratch = os.data;
    r.cu_q = (const int*)cu.data;
    r.num_seqs = (int)su.shape[0];
    r.total_q = (int)q.shape[0];
    r.q_len = (int)q.shape[0];
    r.q_heads = (int)h;
    r.kv_heads = (int)h;  /* 1 query per kv head */
    r.head_dim = (int)d;
    r.block_size = (int)bs;
    r.max_blocks = (int)bt.stride[0];
    r.kv_block_stride = kv.stride[0];
    r.kv_head_stride = kv.stride[1];
    r.scale = scale;
    r.causal = r4d_geti_or(a, "causal", 1) != 0;
    r.max_ctx = (int)q.shape[0];
    r.splits = 1;
    return r4d_attn_prefill_h256_gqa1_partial(&r, (hipStream_t)stream);
}
/* The engine's issue geometry collapses the M range to the band's high (rad_abi.h: "ranges
 * collapsed"); the step's row count is the tensor's, the param caps it. */
extern "C" int r4d_rad_attn_partial_merge(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 2) return RAD_E_INVAL;
    const auto& run = a->t[0], &blk = a->t[1];
    const long band = r4d_geti_or(a, "M", 0), h = r4d_geti_or(a, "heads", 0),
               d = r4d_geti_or(a, "head_dim", 0);
    if (run.dtype != RAD_F32 || blk.dtype != RAD_F32) return RAD_E_DTYPE;
    if (!run.data || !blk.data) return RAD_E_INVAL;
    if (run.rank < 1 || blk.rank < 1 || h < 1 || h > 64 || d != 256 ||
        !r4d_contig(&run) || !r4d_contig(&blk))
        return RAD_E_SHAPE;
    const long long row_elems = (long long)h * (d + 2);
    long long M = 0;
    if (run.rank == 1) {
        const long long nel = r4d_numel(&run);
        if (nel <= 0 || nel % row_elems != 0) return RAD_E_SHAPE;
        M = nel / row_elems;
    } else {
        M = run.shape[0];
    }
    if (M < 1 || M > 65535 || (band > 0 && M > band) ||
        r4d_numel(&run) < M * row_elems || r4d_numel(&blk) < M * row_elems)
        return RAD_E_SHAPE;
    R4DArgs r{};
    r.scratch = run.data;
    r.q_len = (int)M;
    r.q_heads = (int)h;
    r.kv_heads = (int)h;
    r.head_dim = (int)d;
    r.block_size = 16;
    r.num_seqs = 1;
    r.total_q = (int)M;
    return r4d_attn_prefill_h256_gqa1_partial_merge(&r, (const float*)blk.data, (hipStream_t)stream);
}
extern "C" int r4d_rad_attn_combine(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 2) return RAD_E_INVAL;
    const auto& run = a->t[0], &out = a->t[1];
    const long band = r4d_geti_or(a, "M", 0), h = r4d_geti_or(a, "heads", 0),
               d = r4d_geti_or(a, "head_dim", 0);
    if (run.dtype != RAD_F32 || out.dtype != RAD_BF16) return RAD_E_DTYPE;
    if (!run.data || !out.data) return RAD_E_INVAL;
    if (run.rank < 1 || out.rank < 1) return RAD_E_SHAPE;
    const long M = out.shape[0];
    if (M < 1 || M > 65535 || (band > 0 && M > band) || h < 1 || h > 64 || d != 256 ||
        !r4d_contig(&run) || !r4d_contig(&out) ||
        r4d_numel(&run) < M * h * (d + 2) || r4d_numel(&out) != M * h * d)
        return RAD_E_SHAPE;
    R4DArgs r{};
    r.scratch = run.data;
    r.out = out.data;
    r.q_len = (int)M;
    r.q_heads = (int)h;
    r.kv_heads = (int)h;
    r.head_dim = (int)d;
    r.block_size = 16;
    r.num_seqs = 1;
    r.total_q = (int)M;
    r.splits = 1;
    return r4d_attn_prefill_h256_gqa1_combine(&r, (hipStream_t)stream);
}
