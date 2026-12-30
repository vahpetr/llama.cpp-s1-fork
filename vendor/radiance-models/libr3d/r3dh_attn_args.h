#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>
struct HaloArgs {
    const void*  q;             // (num_seqs*q_len, q_heads, head_dim)  bf16
    const void*  kv;            // (num_blocks, kv_heads, block_size, 2*head_dim)  fp8 e4m3 or bf16
                                //   strides below are in elements of that dtype; K then V per slot
    const int*   block_table;   // (num_seqs, max_blocks)            int32
    const int*   seqused_k;     // (num_seqs,)                       int32
    void*        out;           // (total_q, q_heads, head_dim)      bf16
    const float* k_descale;     // (num_seqs, kv_heads)
    const float* v_descale;     // (num_seqs, kv_heads)
    const float* q_descale;     // unused: the query is bf16
    void*        scratch;       // split-KV partials (decode only), or null
    int num_seqs, q_len, q_heads, kv_heads, head_dim, block_size, max_blocks;
    long kv_block_stride;       // elements between consecutive blocks
    long kv_head_stride;        // elements between kv heads inside a block
    float scale;
    int  splits;                // decode only; 0 = let the split law choose
    int  max_ctx;               // host-visible context bound (seqused_k is device-side)
    int  window;                // sliding window, 0 = none (a full-attention layer)
    int  causal;                // 1 = key <= query; 0 = key < seq_len, window two-sided
    const void* causal_seq;     // (num_seqs,) uint8 per-sequence flag, or null for `causal`

    // ---- Ragged batches --------------------------------------------------------------------
    // A serving step mixes one sequence's prefill chunk with other sequences' single decode rows,
    // so query lengths differ per sequence.
    //
    // `cu_q` is cu_seqlens: [num_seqs + 1] int32 on the device, cu_q[0] == 0, cu_q[num_seqs] ==
    // total_q; sequence s owns query rows [cu_q[s], cu_q[s+1]) of q and out. Null means uniform:
    // row r of sequence `seq` is row `seq * q_len + r`.
    //
    // With cu_q set, `q_len` is the maximum query length in the batch (it sizes the grid and picks
    // the decode kernel's wave count) and `total_q` is the row count of q and out, host-side so the
    // split-KV scratch can be sized without reading device memory. Both are ignored when cu_q is
    // null.
    const int* cu_q;            // (num_seqs+1,) int32 device, or null for a uniform q_len
    int  total_q;               // rows of q/out; ignored unless cu_q is set

    // ---- Views the split-KV decode kernel reads (r3dh_attn_decode_h256_gqa6.hip); every other
    // kernel leaves them at zero and reads q dense with one cache head per query group.
    //
    // `q_ld` is the element distance between q rows, 0 for dense (q_heads * head_dim): the q part
    // of a fused [q|k|v] projection read where it lies (attn_paged_qrow). A multiple of 4.
    //
    // `kv_rep` maps query groups onto cache heads: group g (q heads g*GQA .. g*GQA+GQA-1) reads
    // cache head g / kv_rep, and the descales are per cache head. kv_heads then counts the groups
    // (q_heads / GQA) and the cache holds kv_heads / kv_rep heads. 0 or 1 is one head a group. It
    // runs a gqa of GQA * kv_rep on the kernel compiled for GQA, whose workgroup holds at most 64
    // rows of q_len * GQA: the 31B's DFlash drafter, gqa 8 at a block of 16, on the gqa-4 kernel.
    long q_ld;
    int  kv_rep;
    // The engine's chained launch (RadKernelChainFn, r3dh_chain.h): the decode path launches its
    // chained forms. fill_paged sets it from the resolved `chain` parameter.
    int  chain;
    // The union form of the split-KV decode kernel (O_UNION, r3dh_attn_decode_h256_gqa6.hip): a
    // "sequence" is a group of query rows, `block_table` its pages' union and `umask` one word a
    // union page, four bits a row of the group: how many of the page's tokens that row attends to.
    const uint32_t* umask;
    // A tree verify (attn_paged_qrow_tree, docs/OPS.md): RadBatch::spec_parent, one int32 a query
    // row, -2 for an ordinary causal row, else the row's parent's index within its sequence's rows
    // (-1 for the block's first). Read only by the O_TREE instances; null elsewhere.
    const int* spec_parent;
};

// Rows of q and out. The split-KV scratch is laid out by dense query row, so the host sizing hook
// and the device kernels must agree on this count; hence total_q is carried rather than read off
// the end of cu_q.
__host__ __device__ __forceinline__ int r3dh_q_total(const HaloArgs& a) {
    return a.cu_q ? a.total_q : a.num_seqs * a.q_len;
}

/* r3dh_attn_args.h -- the paged-attention operand reader shared by every paged kernel geometry.
 *
 * The paged kernels (h256/gqa6, h128/gqa4, the gqa8/gqa12 instantiations; prefill and decode) take
 * the same operands in the same order, so one reader serves them all.
 *
 * HaloArgs uses RadTensor's convention (strides in elements, spec 2.1), so this is field extraction
 * plus the per-call validation a constraint cannot express: contiguity, alignment and buffer
 * sizes, each refused with the code that names the class.
 *
 * Kernel return codes for an unserved shape (-1 head_dim or block_size, -2 gqa, -4 too many decode
 * rows, -100-hipError for a launch failure) pass through unchanged. Getting one means a selection
 * bug, and the value says which.
 */
#ifndef R3DH_ATTN_ARGS_H
#define R3DH_ATTN_ARGS_H

#include "r3dh_args.h"

#include <cmath>
#include <cstring>


/* Operand indices, from oAttnPaged in r3dh_rows.cpp. */
enum { AP_Q = 0, AP_KV, AP_BT, AP_SEQ, AP_KDS, AP_VDS, AP_CU, AP_OUT };

/* Fill HaloArgs from a RadArgs. Returns RAD_OK, or the negative code naming what is wrong.
 *
 * Ragged batches: the kernels take a scalar q_len and an optional cu_seqlens. Without cu_seqlens
 * every sequence must have the same query length, which RAD_PHASE_MIXED steps (decode rows riding
 * on another sequence's prefill chunk, core/sched/scheduler.cpp) do not satisfy; refusing them
 * would abort the engine. So cu_seqlens is used whenever present, and the uniform arithmetic
 * (q_len = total_q / num_seqs) only when it is not. In the ragged case q_len is the batch maximum,
 * taken from the parameter the arch block issued the op with (batch->max_q_len).
 *
 * `q_pitched`: q may be a column slice of a wider row (attn_paged_qrow), its pitch in r->q_ld. Only
 * the split-KV decode kernel reads q_ld; every other caller leaves this off.
 */
/* `row` is a token's bytes (elements for a 16-bit cache) in a (block, head) page: 2 * head_dim,
 * or 25 * head_dim / 16 for the fp8_v4 cache (E4M3 K, int4 V, f16 group scales). */
static inline int fill_paged_row(const RadArgs* a, HaloArgs* r, int expect_head_dim, long long row,
                                 bool q_pitched = false) {
    const RadTensor* q  = r3dh_opt(a, AP_Q);
    const RadTensor* kv = r3dh_opt(a, AP_KV);
    const RadTensor* bt = r3dh_opt(a, AP_BT);
    const RadTensor* su = r3dh_opt(a, AP_SEQ);
    const RadTensor* cu = r3dh_opt(a, AP_CU);
    const RadTensor* o  = r3dh_opt(a, AP_OUT);
    if (!q || !kv || !bt || !su || !o) return R3DH_NO(RAD_E_INVAL);

    if (q->rank < 2 || o->rank < 2 || bt->rank != 2 || su->rank < 1) return R3DH_NO(RAD_E_SHAPE);
    if (kv->rank != 4) return R3DH_NO(RAD_E_SHAPE);

    /* The query may be [tokens, n_head, head_dim] or flattened to [tokens, n_head*head_dim]
     * (a gated attention block's de-interleaved query). Both are the same dense block, so any rank
     * is accepted; head_dim comes from the op parameter, which makes the flattened form readable. */
    const long long head_dim = expect_head_dim;
    const long long total_q  = q->shape[0];
    const long long num_seqs = bt->shape[0];
    if (num_seqs <= 0 || total_q <= 0 || head_dim <= 0) return R3DH_NO(RAD_E_SHAPE);
    if (r3dh_numel(q) % (total_q * head_dim)) return R3DH_NO(RAD_E_SHAPE);
    const long long q_heads = r3dh_numel(q) / (total_q * head_dim);
    if (q_heads <= 0) return R3DH_NO(RAD_E_SHAPE);
    /* Ragged exactly when cu_seqlens is present; see the note above fill_paged. */
    const bool ragged = (cu != nullptr) && cu->data;
    if (ragged) {
        if (cu->rank != 1 || cu->shape[0] != num_seqs + 1) return R3DH_NO(RAD_E_SHAPE);
        if (!r3dh_contig(cu)) return R3DH_NO(RAD_E_STRIDE);
    } else if (total_q % num_seqs) {
        return R3DH_NO(RAD_E_SHAPE);
    }

    /* q and out are indexed as one dense [total_q, q_heads, head_dim] block; the kernel has no
     * pitch argument for either -- except q under q_pitched, whose rows may be apart: dense inside
     * a row, a pitch in whole 8-byte loads (the kernel reads q four elements at a time). */
    long long q_ld = 0;
    if (q_pitched && !r3dh_contig(q)) {
        q_ld = r3dh_row_pitch(q);
        if (q_ld < q_heads * head_dim || q_ld % 4) return R3DH_NO(RAD_E_STRIDE);
    } else if (!r3dh_contig(q)) {
        return R3DH_NO(RAD_E_STRIDE);
    }
    if (!r3dh_contig(o)) return R3DH_NO(RAD_E_STRIDE);
    if (o->shape[0] != total_q || r3dh_numel(o) != total_q * q_heads * head_dim)
        return R3DH_NO(RAD_E_SHAPE);
    if (su->shape[0] != num_seqs) return R3DH_NO(RAD_E_SHAPE);
    if (!r3dh_contig(bt) || !r3dh_contig(su)) return R3DH_NO(RAD_E_STRIDE);

    /* The KV cache is pitched (kv_block_stride, kv_head_stride), so a padded cache is legal.
     * Each (block, head) slot must be dense, because the kernel walks it with vector loads. */
    const long long block_size = kv->shape[2];
    if (kv->stride[3] != 1) return R3DH_NO(RAD_E_STRIDE);
    if (kv->stride[2] != row) return R3DH_NO(RAD_E_STRIDE);
    if (kv->shape[3] != row) return R3DH_NO(RAD_E_SHAPE);
    /* The kernels divide q_heads by kv_heads for the GQA factor. */
    if (kv->shape[1] <= 0) return R3DH_NO(RAD_E_SHAPE);

    /* 16-byte alignment for 128-bit loads. */
    if (!r3dh_aligned(q->data, 16) || !r3dh_aligned(o->data, 16) || !r3dh_aligned(kv->data, 16))
        return R3DH_NO(RAD_E_ALIGN);

    const RadTensor* kds = r3dh_opt(a, AP_KDS);
    const RadTensor* vds = r3dh_opt(a, AP_VDS);

    std::memset(r, 0, sizeof(*r));
    r->q           = q->data;
    r->kv          = kv->data;
    r->block_table = (const int*)bt->data;
    r->seqused_k   = (const int*)su->data;
    r->out         = o->data;
    r->k_descale   = kds ? (const float*)kds->data : nullptr;
    r->v_descale   = vds ? (const float*)vds->data : nullptr;
    r->q_descale   = nullptr;                 /* the query is bf16 in every variant */
    r->q_ld        = (long)q_ld;              /* 0: dense */
    r->scratch     = a->scratch;
    r->num_seqs    = (int)num_seqs;
    r->cu_q        = ragged ? (const int*)cu->data : nullptr;
    r->total_q     = (int)total_q;
    /* q_len is exact for a uniform batch and an upper bound for a ragged one; it sizes the
     * prefill grid and the decode wave count, and the kernels read exact lengths from cu_seqlens.
     * The bound is min(band, total_q): the `q_len` parameter is the resolved band selected by
     * max_q_len, and total_q is a sum of lengths, so both are >= the true maximum. The min keeps
     * decode legal (band bound 10 * gqa 6 = 60 rows fits a 64-row workgroup; total_q alone would
     * be refused with -4). A loose bound only costs workgroups that exit on their first compare. */
    r->q_len       = (int)(total_q / num_seqs);
    if (ragged) {
        const long long band = r3dh_geti_or(a, "q_len", total_q);
        r->q_len = (int)(band > 0 && band < total_q ? band : total_q);
    }
    r->q_heads     = (int)q_heads;
    r->kv_heads    = (int)kv->shape[1];
    r->head_dim    = (int)head_dim;
    r->block_size  = (int)block_size;
    r->max_blocks  = (int)bt->shape[1];
    r->kv_block_stride = (long)kv->stride[0];
    r->kv_head_stride  = (long)kv->stride[1];
    r->window      = (int)r3dh_geti_or(a, "window", 0);
    r->causal      = (int)r3dh_geti_or(a, "causal", 1);
    r->causal_seq  = nullptr;

    /* Softmax scale; defaults to 1/sqrt(head_dim). */
    r->scale = (float)r3dh_getf(a, "scale", 1.0 / std::sqrt((double)head_dim));

    /* max_ctx is the host-visible context bound for the split law (seqused_k is device-side).
     * Block-table width times block size is a safe upper bound. */
    long long mc = r3dh_geti_or(a, "max_ctx", 0);
    if (mc <= 0) mc = (long long)r->max_blocks * block_size;
    r->max_ctx = (int)mc;

    /* Set by the caller from the tuned `splits`; 0 means libhalo's own split law. */
    r->splits = 0;
    r->chain = r3dh_geti_or(a, "chain", 0) != 0 ? 1 : 0;
    return RAD_OK;
}

/* The decode rows declare a `splits` axis; its default is 0, which is that same law. */
static inline int split_of(const RadArgs* a) {
    (void)a; return 0;  /* libr3d rows have no split tunable: libhalo's law */
}


static inline int fill_paged(const RadArgs* a, HaloArgs* r, int expect_head_dim,
                             bool q_pitched = false) {
    return fill_paged_row(a, r, expect_head_dim, 2LL * expect_head_dim, q_pitched);
}

#endif  /* R3DH_ATTN_ARGS_H */
