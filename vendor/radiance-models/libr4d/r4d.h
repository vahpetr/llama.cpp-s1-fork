// R4D -- the RDNA4 (gfx1201) kernel library: attention, gated delta net, all-reduce, GEMMs and
// the small model ops, compiled into one shared object. Plain C ABI: every entry point takes raw
// device pointers and a stream, so a consumer needs no C++ ABI coupling. Nothing on the launch
// paths allocates or synchronises, so any of them can be recorded into a HIP graph.
//
// Naming. An entry point is
//
//     r4d_<family>_<op>_<geometry it is compiled for>
//
// Every dimension in the geometry suffix is a compile-time constant, and the entry point rejects a
// mismatch instead of running. `attn_decode_h256_gqa6_i8kv` serves head_dim 256, 6 queries per KV
// head and an int8 paged cache, nothing else; another head size gets its own instantiation
// beside it. Dimensions fixed for the whole library stay out of the names and are reported by
// r4d_*_dims() and the kernel registry: the paged block size (16), the query dtype (bf16
// everywhere, see r4d_attn_paged_h256_gqa6.hip) and the target architecture.
//
// Source files carry the entry point's name, geometry included:
// r4d_gdn_kkt_solve_k128_c64_bf16.hip holds r4d_gdn_kkt_solve_k128_c64_bf16. A unit providing a
// family that differs only in a suffix stops at the shared part (r4d_gdn_conv_w4_h128_bf16.hip,
// r4d_attn_paged_h256_gqa6.hip). Shared machinery that provides no kernel -- r4d_common.h,
// r4d_dt16.h, r4d_gdn_wmma.h -- is named for what it is.
//
// On an unsupported shape the attention and GDN entry points return a negative code; the
// all-reduce and GEMM entry points throw std::runtime_error, which the plugin shim's R4D_TRY turns
// into an ABI status code. Nothing throws across the .so boundary.
#pragma once
#include <hip/hip_runtime.h>

struct R4DArgs {
    const void*  q;             // (num_seqs*q_len, q_heads, head_dim)  bf16
    const void*  kv;            // (num_blocks, kv_heads, block_size, 2*head_dim)  bf16, or the int8
                                //   cache's 2*head_dim + 4 bytes; strides below are in elements of
                                //   that dtype; K then V per slot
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

    // ---- Views the split-KV decode kernel reads (r4d_attn_decode_h256_gqa6.hip); every other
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
    // The engine's chained launch (RadKernelChainFn, r4d_chain.h): the decode path launches its
    // chained forms. fill_paged sets it from the resolved `chain` parameter.
    int  chain;
    // A tree verify (attn_paged_qrow_tree, docs/OPS.md): RadBatch::spec_parent, one int32 a query
    // row, -2 for an ordinary causal row, else the row's parent's index within its sequence's rows
    // (-1 for the block's first). Read only by the O_TREE instances; null elsewhere.
    const int* spec_parent;
    // The rotated int4 cache (O_I4R) only: which halves the store rotated, bit 0 K, bit 1 V
    // (abi/rad_kv_i4r.h's ablation switch, RADIANCE_KV_I4R_ROTATE). The kernel rotates its query
    // where K is rotated and the merge un-rotates the output where V is. Zero elsewhere.
    int  i4r_rot;
};

// Rows of q and out. The split-KV scratch is laid out by dense query row, so the host sizing hook
// and the device kernels must agree on this count; hence total_q is carried rather than read off
// the end of cu_q.
__host__ __device__ __forceinline__ int r4d_q_total(const R4DArgs& a) {
    return a.cu_q ? a.total_q : a.num_seqs * a.q_len;
}

extern "C" {
// ---- attention: paged, causal, varlen ------------------------------------------------------
// Compiled for head_dim 256, 6 queries per KV head, paged block size 16, bf16 query. The prefill
// kernel tiles the query; the decode kernel splits the KV and takes at most 64 query rows
// (q_len * gqa), the band a speculative-decode verify step falls in.
// Return 0 on success, negative on a shape this instantiation does not serve.
int  r4d_attn_prefill_h256_gqa6_i8kv  (const R4DArgs* a, hipStream_t stream);
int  r4d_attn_prefill_h256_gqa6_bf16kv(const R4DArgs* a, hipStream_t stream);
int  r4d_attn_decode_h256_gqa6_i8kv   (const R4DArgs* a, hipStream_t stream);
int  r4d_attn_decode_h256_gqa6_bf16kv (const R4DArgs* a, hipStream_t stream);
// The DFlash2 drafter's geometry: head_dim 128, 4 queries per KV head, sliding window. Decode
// only (q_len * gqa <= 64).
int  r4d_attn_decode_h128_gqa4_i8kv   (const R4DArgs* a, hipStream_t stream);
int  r4d_attn_decode_h128_gqa4_bf16kv (const R4DArgs* a, hipStream_t stream);
long r4d_attn_decode_h128_gqa4_scratch_bytes(const R4DArgs* a);
// ...with R4DArgs::kv_rep and q_ld read: a gqa of 4 * kv_rep over a cache of kv_heads / kv_rep.
int  r4d_attn_decode_h128_gqa4_rep_i8kv   (const R4DArgs* a, hipStream_t stream);
int  r4d_attn_decode_h128_gqa4_rep_bf16kv (const R4DArgs* a, hipStream_t stream);
// Bytes of split-KV partial buffer one decode launch of this shape needs. Independent of the cache
// dtype: the partials are f16 either way.
long r4d_attn_decode_h256_gqa6_scratch_bytes(const R4DArgs* a);
// The Gemma 4 dense sliding-window geometry: head_dim 256, 2 queries per KV head. Both bands:
// decode (q_len*gqa <= 64, i.e. q_len <= 32) and windowed prefill, which is the h256/gqa6
// r4d_attn_prefill_kernel with the window bit on.
int  r4d_attn_prefill_h256_gqa2_i8kv  (const R4DArgs* a, hipStream_t stream);
int  r4d_attn_prefill_h256_gqa2_bf16kv(const R4DArgs* a, hipStream_t stream);
int  r4d_attn_decode_h256_gqa2_i8kv   (const R4DArgs* a, hipStream_t stream);
int  r4d_attn_decode_h256_gqa2_bf16kv (const R4DArgs* a, hipStream_t stream);
long r4d_attn_decode_h256_gqa2_scratch_bytes(const R4DArgs* a);
/* Gemma 3 sliding window (r4d_attn_paged_h128_gqa2w.hip): head_dim 128, gqa 2, window >= 1. */
int  r4d_attn_prefill_h128_gqa2w_i8kv  (const R4DArgs* a, hipStream_t stream);
int  r4d_attn_prefill_h128_gqa2w_bf16kv(const R4DArgs* a, hipStream_t stream);
int  r4d_attn_decode_h128_gqa2w_i8kv   (const R4DArgs* a, hipStream_t stream);
int  r4d_attn_decode_h128_gqa2w_bf16kv (const R4DArgs* a, hipStream_t stream);
long r4d_attn_decode_h128_gqa2w_scratch_bytes(const R4DArgs* a);
/* A DFlash2 drafter's sliding window (r4d_attn_paged_h128_gqa8w.hip): head_dim 128, gqa 8,
 * window >= 1. */
int  r4d_attn_prefill_h128_gqa8w_i8kv  (const R4DArgs* a, hipStream_t stream);
int  r4d_attn_prefill_h128_gqa8w_bf16kv(const R4DArgs* a, hipStream_t stream);
int  r4d_attn_decode_h128_gqa8w_i8kv   (const R4DArgs* a, hipStream_t stream);
int  r4d_attn_decode_h128_gqa8w_bf16kv (const R4DArgs* a, hipStream_t stream);
long r4d_attn_decode_h128_gqa8w_scratch_bytes(const R4DArgs* a);
/* Muse Glimmer's sliding-window layers at decode and verify heights
 * (r4d_attn_paged_h128_gqa16w.hip): head_dim 128, gqa 16, window >= 1, q_len <= 16. */
int  r4d_attn_decode_h128_gqa16w_i8kv  (const R4DArgs* a, hipStream_t stream);
int  r4d_attn_decode_h128_gqa16w_bf16kv(const R4DArgs* a, hipStream_t stream);
long r4d_attn_decode_h128_gqa16w_scratch_bytes(const R4DArgs* a);
/* A DFlash2 drafter's sliding window (r4d_attn_paged_h128_gqa4w.hip): head_dim 128, gqa 4,
 * window >= 1. */
int  r4d_attn_prefill_h128_gqa4w_i8kv  (const R4DArgs* a, hipStream_t stream);
int  r4d_attn_prefill_h128_gqa4w_bf16kv(const R4DArgs* a, hipStream_t stream);
int  r4d_attn_decode_h128_gqa4w_i8kv   (const R4DArgs* a, hipStream_t stream);
int  r4d_attn_decode_h128_gqa4w_bf16kv (const R4DArgs* a, hipStream_t stream);
long r4d_attn_decode_h128_gqa4w_scratch_bytes(const R4DArgs* a);
// ...with q at R4DArgs::q_ld (attn_paged_qrow).
int  r4d_attn_decode_h256_gqa2_qld_i8kv   (const R4DArgs* a, hipStream_t stream);
int  r4d_attn_decode_h256_gqa2_qld_bf16kv (const R4DArgs* a, hipStream_t stream);
// ...and a tree verify's mask from R4DArgs::spec_parent (attn_paged_qrow_tree).
int  r4d_attn_decode_h256_gqa2_qld_tree_i8kv   (const R4DArgs* a, hipStream_t stream);
int  r4d_attn_decode_h256_gqa2_qld_tree_bf16kv (const R4DArgs* a, hipStream_t stream);
// The geometry the attention kernels above are compiled for, so a caller can check a model
// before the first launch.
void r4d_attn_dims(int* head_dim, int* gqa, int* block_size, int* max_decode_rows);

// ---- attention: vision encoder -------------------------------------------------------------
// Dense, non-causal, multi-head attention at the vision tower's head_dim of 72, bf16 throughout.
// q, k, v and o are contiguous [total_tokens, heads, 72]; cu_seqlens [num_seqs + 1] bounds one
// image (or attention window) per entry, so a batch is one launch. `max_seqlen` is the host-side
// bound on those lengths and selects the query-block height. head_dim 72 is carried natively
// (5 k-tiles of 16, the last half zero), not padded to 128. Returns -1 for any other head size.
int  r4d_attn_vit_h72_bf16(const void* q, const void* k, const void* v, void* o,
                           const void* cu_seqlens, int num_seqs, int max_seqlen,
                           int heads, int head_dim, float scale, void* stream);
// The same over strided q, k, v and o rows (`*_ld` elements a row).
int  r4d_attn_vit_h72_strided_bf16(const void* q, const void* k, const void* v, void* o,
                                   const void* cu_seqlens, int num_seqs, int max_seqlen,
                                   int heads, int head_dim, float scale, int q_ld, int k_ld,
                                   int v_ld, int o_ld, void* stream);

// ---- gated delta net -----------------------------------------------------------------------
// One chunked scan over N variable-length sequences: the WY recompute, the recurrent state scan
// and the output in one kernel (FLA's recompute_w_u_fwd + chunk_gated_delta_rule_fwd_h +
// chunk_fwd_o). Layouts, all contiguous and bf16 unless stated:
//   q,k [T, Hg, K]   v,o [T, H, V]   A [T, H, bt]   g,beta [T, H] fp32
//   h0,ht [N, H, V, K] fp32          cu [N+1] int32
// K, V and bt must be the compile-time 128/128/64 in the name; a mismatch returns -1. Prefill and
// chunked prefill run this; decode runs the recurrent update.
int r4d_gdn_chunk_scan_k128_v128_c64_bf16(
        const void* q, const void* k, const void* v, const void* A,
        const void* g, const void* beta, const void* h0, void* o, void* ht,
        const void* cu, int N, int H, int Hg, int K, int V, int bt,
        float scale, int state_fp16, void* stream);
// The same scan against a slot-indexed state cache: `ssm_state_indices` [N] names each batch
// row's slot, and the two strides are the cache's, in elements. The call above is this one with a
// null index and packed [N, H, V, K] strides, which is correct only while slot == batch row.
int r4d_gdn_chunk_scan_k128_v128_c64_bf16_sidx(
        const void* q, const void* k, const void* v, const void* A,
        const void* g, const void* beta, const void* h0, void* o, void* ht,
        const void* cu, const void* ssm_state_indices, long indices_stride,
        long state_slot_stride, long state_head_stride,
        int N, int H, int Hg, int K, int V, int bt,
        float scale, int state_fp16, void* stream);
void r4d_gdn_dims(int* head_k, int* head_v, int* chunk);

// The chunk preamble: A = (I + strict_lower(diag(beta) K K^T e^{g_i-g_j}))^-1 per chunk, i.e.
// FLA's chunk_scaled_dot_kkt_fwd then solve_tril, with the fp32 gram kept out of HBM.
// k [T,Hg,K] bf16; beta, g [T,H] fp32 (g already summed along the chunk); A [T,H,64] bf16 out;
// cu [N+1] int32. Returns -1 for a geometry it was not compiled for.
int r4d_gdn_kkt_solve_k128_c64_bf16(const void* k, const void* beta, const void* g, void* A,
                                    const void* cu, int N, int T, int H, int Hg, int K, int bt,
                                    void* stream);

// Everything between the qkv projection and the chunked scan, in one kernel: the depthwise causal
// convolution (width 4, silu) with its state cache, the q/k/v split, the l2 norm on q and k, the
// gate g = -exp(A_log).softplus(a + dt_bias) with its per-chunk cumsum, and beta = sigmoid(b).
// Replaces causal_conv1d_fn + fused_post_conv_prep + chunk_local_cumsum. Strides are in elements;
// x may be a padded view (the qkvz split). `hi_i32` is has_init's width: 1 for int32, 0 for
// unsigned char (reading int32 flags as bytes is right only when the value is 0).
// The gated RMS norm on the layer's output: out = rms(x) . w . act(z), one row per (token, head).
// Replaces FLA's rmsnorm_fn. act: 0 = silu/swish, 1 = sigmoid. Prefill only; the decode kernel
// folds the same arithmetic into its epilogue.
int r4d_gdn_gated_rmsnorm_h128_bf16(const void* x, const void* z, const void* w, void* o,
                                    long rows, long xrow, long zrow, long orow,
                                    long zheads, long ztok, int width,
                                    float eps, int act, void* stream);

// The recurrent delta-rule update decode runs: gating, the qk l2 norm, the state update and the
// output, against the paged state cache. The state is fp32 (per the model config) and one is
// written per candidate token, which dominates the cost. Replaces
// fused_sigmoid_gating_delta_rule_update.
int r4d_gdn_recurrent_update_k128_v128_bf16_fp32state(
        const void* q, const void* k, const void* v, const void* a, const void* b,
        long ab_stride, int ab_is_bf16, const void* A_log, const void* dt_bias, void* state,
        long state_slot_stride, long state_head_stride, void* o, void* oq, void* os,
        long oq_pitch, long os_ld, const void* cu,
        const void* ssm_state_indices, long indices_stride, const void* num_accepted,
        const void* z_gate, long z_pitch, const void* norm_weight, float norm_eps, int norm_act,
        int N, int H, int Hg, int K, int V, float scale, float softplus_thr, int state_fp16,
        void* stream);

// ---- all-reduce: one-shot, push, 2 ranks over P2P ------------------------------------------
// Each rank pushes its whole input into the peer's IPC scratch, then reduces locally; no ring, so
// the scratch is sized by the full message. Exactly 2 ranks: the handshake is a single peer flag.
// Every 2-rank kernel on one buffer set shares its counters: `seq_ctrs` is 2 * r4d_ar_max_blocks()
// zeroed words, a handshake and a slot-parity counter per block of capacity (r4d_ar_seq.h).
enum { R4D_AR_HANDLE_BYTES = 64 };
// IPC scratch helpers, startup-only: alloc returns the device pointer and writes the IPC handle
// (up to HANDLE_BYTES) into out_handle. A refused export (beside another engine on the same cards)
// leaves it zeroed with *out_len 0: libr4d's ranks are threads of one process and share the pointer.
long r4d_ar_ipc_alloc(long size, int finegrained, char* out_handle, int* out_len);
// Strided peer (or local) device-to-device copy through the copy engines; pitches and width in
// bytes, height in rows. Returns 0 or -100 - hipError_t.
int r4d_p2p_copy2d_kernel(long dst, long src, long dpitch, long spitch, long width, long height,
                          int bx, int by, int threads, long stream);
int r4d_p2p_fence(long stream);
int r4d_p2p_copy2d(long dst, long src, long dpitch, long spitch, long width, long height,
                   long stream);
void r4d_ar_ipc_free(long p);
void r4d_ar_ipc_enable_peer(long peer);
// Exchange buffers in pinned, fine-grained host memory, for cards that cannot reach each other's
// VRAM. Zeroed; the address is valid on every card and the CPU. Startup-only.
long r4d_ar_host_alloc(long size);
void r4d_ar_host_free(long p);
// `stage`, the last argument of every 2-rank kernel below: 0, or a host-mailbox instance's mirror
// of its slots in this card's VRAM (same layout), which the reader's push check fills as it reads
// the slot so the reduce reads VRAM instead of the link a second time (r4d_ar_seq.h).
// Exact sum, fp32 accumulate, bf16 / fp16 / fp32 payload (dtype 0 / 1 / 2). `chain` launches the
// chained form (r4d_chain.h). `coded` nonzero sends a bf16 message of whole 32-chunk waves as the
// coded push (r4d_arc2_*, bit-exact) where its image fits the slot; on a host mailbox it runs
// single-phase, reading the link once, and writes through `stage` only when `out` overlaps `inp`.
// The register form, at one chunk a thread, does not use `stage`.
void r4d_ar_oneshot_2rank_exact(long peer_scratch, long my_scratch, long peer_flags, long my_flags,
                                long seq_ctrs, long slot_stride16, long inp, long out, long n_elem,
                                long dtype, long stream, long nblocks, long nthreads, long drain,
                                long acq, long stage = 0, long chain = 0);
// Same topology, with the wire payload Walsh-Hadamard rotated and quantised to 6 bits per element
// in groups of 64 (plus a bf16 scale per group). Lossy; bf16 / fp16 payload only. loc_pack is this
// rank's own packed copy, so the reduce folds exactly the bytes it sent.
void r4d_ar_oneshot_2rank_wht6(long peer_scratch, long my_scratch, long peer_flags, long my_flags,
                               long seq_ctrs, long loc_pack, long slot_stride_bytes,
                               long scale_off_bytes, long inp, long out, long n_elem, long dtype,
                               long stream, long nblocks, long nthreads, long drain, long acq,
                               long stage = 0);
// The exact all-reduce of `y` [M][n] bf16 with hc_write as its epilogue: h[r][c*n + i] +=
// inj[r][c] * y[r][i] over the reduced y, byte-identical to all_reduce then hc_write. `irow` and
// `hrow` are the pitches of inj [M][hc] and h [M][hc*n] in elements; y is tight. A non-zero `gate`
// is the engine's link word, ended once the peer's push has landed (r4d_ar_link_landed);
// `gate_ctr` is its block counter. The gather form below takes the same pair. A non-zero `chain`
// launches the chained form (r4d_chain.h), which the gather form has at decode heights.
// At a message of one 16B word a thread on a P2P instance (`stage` 0) both take their register
// form (r4d_ar_hc_write_reg_kernel), which also stores into the peer's wake word: `peer_flags` is
// then 3 * r4d_ar_max_blocks() words (the flags and two slots' check words) and one more line of
// 64 bytes behind them, as r4d_ar_entry.hip allocates it.
// A non-zero `coded` (the gather form takes it too) carries the push at ~12.1 bits a bf16 value,
// losslessly (r4d_ar_hc_write_coded_kernel: the same y and h, byte for byte), wherever
// r4d_ar_coded2_ok says the message fits the form: whole 256-value waves, a P2P instance, and a
// slot of r4d_ar_coded2_bytes. Both ranks must pass the same value. It then takes precedence over
// the register form, which the caller keeps by coding large messages only.
void r4d_ar_hc_write(long peer_scratch, long my_scratch, long peer_flags, long my_flags,
                     long seq_ctrs, long slot_stride16, long y, long inj, long h, long M, long n,
                     long hc, long irow, long hrow, long stream, long nblocks, long nthreads,
                     long drain, long acq, long gate, long gate_ctr, long stage = 0,
                     long chain = 0, long coded = 0);
void r4d_ar_wres_write(long peer_scratch, long my_scratch, long peer_flags, long my_flags,
                       long seq_ctrs, long slot_stride16, long u, long u2, long wl, long rl,
                       long s_buf, long M, long n, long ns, long sld, long wbf16, long wst,
                       long rbf16, long rst, double mf, long stream, long nblocks, long nthreads,
                       long drain, long acq, long gate, long gate_ctr, long stage = 0,
                       long chain = 0, long coded = 0);
int  r4d_ar_coded2_ok(long n16, long slot_stride16, long stage);
// Bytes a slot must have for the coded form of any message of up to n16 16-byte words.
long r4d_ar_coded2_bytes(long n16);
// The same with the MoE gather as its prologue: y is produced, not read, from the routed experts'
// rows `ye` [M*top_k][ye_ld] summed to token order by weights `ew` [M][ew_ld] and `sorted`
// [M*top_k], with the shared arm `sh` [M][sh_ld] and its gate `sg` folded when both are non-zero.
// Byte-identical to moe_gather, all_reduce, hc_write. A non-zero `inv` is M*top_k int32 device
// scratch for the inverse slot table a prefill-sized call reads instead of a per-block LDS one.
// Returns 0, or a negative code for a shape it does not serve.
int  r4d_ar_gather_hc_write(long peer_scratch, long my_scratch, long peer_flags, long my_flags,
                            long seq_ctrs, long slot_stride16, long y, long inj, long h, long M,
                            long n, long hc, long irow, long hrow, long ye, long ew, long sorted,
                            long sh, long sg, long ye_ld, long ew_ld, long sh_ld, long sg_ld,
                            long top_k, long sig, long stream, long nblocks, long nthreads,
                            long drain, long acq, long inv, long gate, long gate_ctr,
                            long stage = 0, long chain = 0, long coded = 0);
// Test hook: the parts of the staged coded form (r4d_ar_hc_write_coded_staged_kernel) every fused
// write that takes the coded push uses, 0 for the single-phase kernel; -1 restores the rule.
void r4d_ar_coded_stages_pin(int stages);
// r4d_ar_hc_write and r4d_ar_gather_hc_write on the rotated 6-bit wire (r4d_ar_oneshot_2rank_wht6's
// format, loc_pack and scratch split): byte-identical to all_reduce on that wire then hc_write,
// with `ye` non-zero preceded by moe_gather. Gather operands as r4d_ar_gather_hc_write; its slot
// table is built in LDS, and the grid is widened until a block's table fits. M*n must be a
// multiple of 64. `gate` / `gate_ctr` as r4d_ar_hc_write. Returns 0, or a negative code for a
// shape it does not serve.
int  r4d_ar_hc_write_wht6(long peer_scratch, long my_scratch, long peer_flags, long my_flags,
                          long seq_ctrs, long loc_pack, long slot_stride_bytes,
                          long scale_off_bytes, long y, long inj, long h, long M, long n, long hc,
                          long irow, long hrow, long ye, long ew, long sorted, long sh, long sg,
                          long ye_ld, long ew_ld, long sh_ld, long sg_ld, long top_k, long sig,
                          long stream, long nblocks, long nthreads, long drain, long acq,
                          long gate, long gate_ctr, long stage = 0);
int  r4d_ar_max_blocks(void);                                   // the two 2-rank kernels
void r4d_ar_wht6_dims(int* group, int* bits, int* chunk_elems); // rotated-6-bit payload only

// ---- all-gather: one-shot, push, exactly 2 ranks over P2P ----------------------------------
// The push and per-block flag handshake of r4d_ar_oneshot_2rank_exact, with placement instead of
// reduction: `out` is 2 * n_elem elements, this rank's input at rank * n_elem and the peer's at
// (1 - rank) * n_elem. `dtype` only gives the element size; the payload is never summed, because
// the vocab-parallel sampler gathers (u32 token id, f32 logit) pairs.
void r4d_ar_gather_2rank(long peer_scratch, long my_scratch, long peer_flags, long my_flags,
                         long seq_ctrs, long slot_stride16, long inp, long out, long n_elem,
                         long dtype, long rank, long row_elems, long stream, long nblocks,
                         long nthreads, long drain, long acq, long dpitch,
                         long spitch, long stage = 0);

// ---- all-reduce: one-shot, push, 4 or 8 ranks over P2P -------------------------------------
// The same algorithm at width (r4d_ar_oneshot_Nrank_exact.hip). Peer arguments are in ascending
// global rank with the current rank removed. Scratch is 2*world-size slots of slot_stride16 16B
// words (parity x source rank, this rank's own slot unused); flags are max_blocks*ws words indexed
// [block][source rank]; seq_ctrs is 2 * max_blocks words, a handshake and a slot-parity counter
// per block of capacity (r4d_ar_seq.h).
// Three ranks is the same kernel at WS=3; the wide family does not need a power of two. The
// two-shot serves 3 too, with shards one word uneven where the message does not divide.
void r4d_ar_oneshot_3rank_exact(long peer_scratch0, long peer_scratch1,
                                long peer_flags0, long peer_flags1,
                                long my_scratch, long my_flags, long seq_ctrs, long slot_stride16,
                                long inp, long out, long n_elem, long dtype, long rank,
                                long stream, long nblocks, long nthreads, long drain, long acq,
                                long pub, long chain = 0);
void r4d_ar_oneshot_6rank_exact(long peer_scratch0, long peer_scratch1, long peer_scratch2, long peer_scratch3, long peer_scratch4,
                                long peer_flags0, long peer_flags1, long peer_flags2, long peer_flags3, long peer_flags4,
                                long my_scratch, long my_flags, long seq_ctrs, long slot_stride16,
                                long inp, long out, long n_elem, long dtype, long rank,
                                long stream, long nblocks, long nthreads, long drain, long acq,
                                long pub);
void r4d_ar_oneshot_4rank_exact(long peer_scratch0, long peer_scratch1, long peer_scratch2,
                                long peer_flags0, long peer_flags1, long peer_flags2,
                                long my_scratch, long my_flags, long seq_ctrs, long slot_stride16,
                                long inp, long out, long n_elem, long dtype, long rank,
                                long stream, long nblocks, long nthreads, long drain, long acq,
                                long pub, long gate, long gate_ctr, long chain = 0);
// The two wide releases' extra pair at four ranks: `gate` is the engine's link word (0 when this
// launch holds nothing -- the host mailbox, a recorded pass, or a width the row does not release),
// `gate_ctr` the block counter beside the sequence counters (r4d_ar_seq.h). The 3- and 8-rank
// entries take neither: their rows answer 1 and the engine releases by barrier.
// ---- all-gather at width (r4d_ar_gather_Nrank.hip) ------------------------------------------
// The 2-rank gather's placement on the wide family's transport: `out` is world * n_elem elements,
// rank r's slice at r * n_elem, or row-interleaved [rows][world][row] when row_elems > 0. Shares
// the wide all-reduce's instance (scratch, [block][source] flags, seq counters).
void r4d_ar_gather_3rank(long peer_scratch0, long peer_scratch1, long peer_flags0,
                         long peer_flags1, long my_scratch, long my_flags, long seq_ctrs,
                         long slot_stride16, long inp, long out, long n_elem, long dtype,
                         long rank, long row_elems, long stream, long nblocks, long nthreads,
                         long drain, long acq, long pub, long dpitch,
                         long spitch);
void r4d_ar_gather_6rank(long peer_scratch0, long peer_scratch1, long peer_scratch2, long peer_scratch3, long peer_scratch4, long peer_flags0,
                         long peer_flags1, long peer_flags2, long peer_flags3, long peer_flags4, long my_scratch, long my_flags, long seq_ctrs,
                         long slot_stride16, long inp, long out, long n_elem, long dtype,
                         long rank, long row_elems, long stream, long nblocks, long nthreads,
                         long drain, long acq, long pub, long dpitch,
                         long spitch);
void r4d_ar_oneshot_8rank_exact(long peer_scratch0, long peer_scratch1, long peer_scratch2,
                                long peer_scratch3, long peer_scratch4, long peer_scratch5,
                                long peer_scratch6, long peer_flags0, long peer_flags1,
                                long peer_flags2, long peer_flags3, long peer_flags4,
                                long peer_flags5, long peer_flags6, long my_scratch,
                                long my_flags, long seq_ctrs, long slot_stride16, long inp,
                                long out, long n_elem, long dtype, long rank, long stream,
                                long nblocks, long nthreads, long drain, long acq, long pub,
                                long chain = 0);
// r4d_ar_hc_write at four ranks: the 4-rank exact one-shot of `y` [M][n] bf16, in place, with
// hc_write as its epilogue, byte-identical to that all-reduce then hc_write. Buffers, peer order,
// flag values and slots match r4d_ar_oneshot_4rank_exact, so the two (and the two-shots) may share
// one instance. `irow`/`hrow` as r4d_ar_hc_write; y is tight.
void r4d_ar_hc_write_4rank(long peer_scratch0, long peer_scratch1, long peer_scratch2,
                           long peer_flags0, long peer_flags1, long peer_flags2,
                           long my_scratch, long my_flags, long seq_ctrs, long slot_stride16,
                           long y, long inj, long h, long M, long n, long hc, long irow,
                           long hrow, long rank, long stream, long nblocks, long nthreads,
                           long drain, long acq, long pub, long gate, long gate_ctr, long chain,
                           long reg);
// `chain`: the chained form (r4d_chain.h). `reg`: the register form may serve (the caller passes 0
// for a host mailbox) when every thread owns at most one word at the grid given. Both forms and
// both chain forms are byte-identical and share the instance's handshake, slots and partition.

void r4d_ar_hc_write_6rank(long peer_scratch0, long peer_scratch1, long peer_scratch2, long peer_scratch3, long peer_scratch4,
                           long peer_flags0, long peer_flags1, long peer_flags2, long peer_flags3, long peer_flags4,
                           long my_scratch, long my_flags, long seq_ctrs, long slot_stride16,
                           long y, long inj, long h, long M, long n, long hc, long irow,
                           long hrow, long rank, long stream, long nblocks, long nthreads,
                           long drain, long acq, long pub, long gate, long gate_ctr);
// r4d_ar_hc_write_4rank with the MoE gather as its prologue, byte-identical to moe_gather, the
// 4-rank exact all-reduce, then hc_write. Gather operands, `inv` and the grid rule are
// r4d_ar_gather_hc_write's; buffers, peer order, flag values and slots are
// r4d_ar_oneshot_4rank_exact's. Exact wire only.
void r4d_ar_gather_hc_write_4rank(long peer_scratch0, long peer_scratch1, long peer_scratch2,
                                  long peer_flags0, long peer_flags1, long peer_flags2,
                                  long my_scratch, long my_flags, long seq_ctrs,
                                  long slot_stride16, long y, long inj, long h, long M, long n,
                                  long hc, long irow, long hrow, long ye, long ew, long sorted,
                                  long sh, long sg, long ye_ld, long ew_ld, long sh_ld,
                                  long sg_ld, long top_k, long sig, long rank, long stream,
                                  long nblocks, long nthreads, long drain, long acq, long pub,
                                  long inv, long gate, long gate_ctr, long chain, long reg);

void r4d_ar_gather_hc_write_6rank(long peer_scratch0, long peer_scratch1, long peer_scratch2, long peer_scratch3, long peer_scratch4,
                                  long peer_flags0, long peer_flags1, long peer_flags2, long peer_flags3, long peer_flags4,
                                  long my_scratch, long my_flags, long seq_ctrs,
                                  long slot_stride16, long y, long inj, long h, long M, long n,
                                  long hc, long irow, long hrow, long ye, long ew, long sorted,
                                  long sh, long sg, long ye_ld, long ew_ld, long sh_ld,
                                  long sg_ld, long top_k, long sig, long rank, long stream,
                                  long nblocks, long nthreads, long drain, long acq, long pub,
                                  long inv, long gate, long gate_ctr);
// The inverse slot table both widths' gather forms read at a prefill-sized call: inv[f] = the
// sorted row holding slot f, -1 where none does, over T = M*top_k int32. One block, on `stream`.
// Returns 0 or a negative / HIP error code.
int  r4d_ar_gather_inv(long inv, long sorted, long T, long stream);
void r4d_ar_wide_dims(int* max_blocks, int* nb_design, int* max_peers);
/* ar_rmsnorm_ihc_junction's launch (r4d_ar_ihc_junction.hip): `j` points at r4d_ihc::R4dIhcJunction. */
int  r4d_ar_ihc_junction_4rank(long peer_scratch0, long peer_scratch1, long peer_scratch2,
                               long peer_flags0, long peer_flags1, long peer_flags2,
                               long my_scratch, long my_flags, long seq_ctrs, long slot_stride16,
                               const void* j, int rank, long stream, int nblocks, int drain,
                               int acq, int pub, int chain,
                               long gate = 0, long gate_ctr = 0);

// ---- all-reduce: two-shot, 3, 4 or 8 ranks over P2P ----------------------------------------
// Reduce-scatter + all-gather on the wide one-shot's buffer trio and peer order
// (r4d_ar_twoshot_Nrank_exact.hip): shard s, a contiguous run of 16-byte words, is reduced by
// rank s (fp32, ascending rank order), then gathered. Sends 2*(ws-1)/ws*N bytes per rank in two
// hops, for sizes where the one-shot's (ws-1)*N send is too heavy. Shards are as even as the word
// count allows (the first n16 % ws take one more word), so the message need not divide by the
// rank count. At 8 ranks `shard_weights` (8 ints, or null for the even split) sizes the shards per
// rank instead (r4d_ar_shards.h); every rank must pass the same weights. Regions A and B sit at 0
// and the longest shard, so the slot stride must hold twice that. `pieces` (8 ranks, 1 to
// R4D_AR_TS_MAX_PIECES, the same on every rank) pipelines each block's words in that many runs so
// phase 1 of one run and phase 2 of the previous share the link; 1 is the unpipelined kernel.
// Above the bound below the caller falls back to the one-shot; it only guards the kernel's int
// word offsets (2^28 elements is 2^26 words at fp32). A lower bound would send large prefill
// chunks (e.g. 8192 tokens at Gemma 4's 2816 width, 23M-46M elements) to the one-shot.
enum { R4D_AR_TWOSHOT_WIDE_MAX_ELEMS = 268435456, R4D_AR_TS_MAX_PIECES = 16 };
void r4d_ar_twoshot_3rank_exact(long peer_scratch0, long peer_scratch1, long peer_flags0,
                                long peer_flags1, long my_scratch, long my_flags, long seq_ctrs,
                                long slot_stride16, long inp, long out, long n_elem, long dtype,
                                long rank, long stream, long nblocks, long nthreads, long drain,
                                long acq, long pub);
void r4d_ar_twoshot_6rank_exact(long peer_scratch0, long peer_scratch1, long peer_scratch2, long peer_scratch3, long peer_scratch4, long peer_flags0,
                                long peer_flags1, long peer_flags2, long peer_flags3, long peer_flags4, long my_scratch, long my_flags, long seq_ctrs,
                                long slot_stride16, long inp, long out, long n_elem, long dtype,
                                long rank, long stream, long nblocks, long nthreads, long drain,
                                long acq, long pub);
void r4d_ar_twoshot_4rank_exact(long peer_scratch0, long peer_scratch1, long peer_scratch2,
                                long peer_flags0, long peer_flags1, long peer_flags2,
                                long my_scratch, long my_flags, long seq_ctrs,
                                long slot_stride16, long inp, long out, long n_elem, long dtype,
                                long rank, long stream, long nblocks, long nthreads, long drain,
                                long acq, long pub, long gate, long gate_ctr, long chain);
// The same with a shard table from `shard_weights` (four weights, r4d_ar_shards.h; null: even). A
// rank weighted 0 owns no shard: it receives each message once (the reduced shards) instead of 1.5
// times, and the ranks that own the shards receive more. Same bits under every table.
void r4d_ar_twoshot_4rank_exact_w(long peer_scratch0, long peer_scratch1, long peer_scratch2,
                                  long peer_flags0, long peer_flags1, long peer_flags2,
                                  long my_scratch, long my_flags, long seq_ctrs,
                                  long slot_stride16, long inp, long out, long n_elem, long dtype,
                                  long rank, long stream, long nblocks, long nthreads, long drain,
                                  long acq, long pub, long gate, long gate_ctr, long chain,
                                  const int* shard_weights);
// The four-rank exact two-shot with both pushes coded losslessly at ~12.2 bits a bf16 value (the
// same bytes out; r4d_ar_twoshot_Nrank_exact.hip). r4d_ar_twoshot_coded_ok says whether a message
// and slot fit the coded form: bf16, shards of whole 256-value waves, two coded regions a slot.
int r4d_ar_twoshot_coded_ok(long n_elem, long dtype, long world, long slot_stride16);
void r4d_ar_twoshot_4rank_exact_coded(long peer_scratch0, long peer_scratch1, long peer_scratch2,
                                      long peer_flags0, long peer_flags1, long peer_flags2,
                                      long my_scratch, long my_flags, long seq_ctrs,
                                      long slot_stride16, long inp, long out, long n_elem,
                                      long rank, long stream, long nblocks, long nthreads,
                                      long drain, long acq, long pub, long gate, long gate_ctr,
                                      long chain);
void r4d_ar_twoshot_8rank_exact(long peer_scratch0, long peer_scratch1, long peer_scratch2,
                                long peer_scratch3, long peer_scratch4, long peer_scratch5,
                                long peer_scratch6, long peer_flags0, long peer_flags1,
                                long peer_flags2, long peer_flags3, long peer_flags4,
                                long peer_flags5, long peer_flags6, long my_scratch,
                                long my_flags, long seq_ctrs, long slot_stride16, long inp,
                                long out, long n_elem, long dtype, long rank, long stream,
                                long nblocks, long nthreads, long drain, long acq, long pub,
                                const int* shard_weights, long pieces, long timeline,
                                long form);
extern "C" void r4d_ar_twoshot_8rank_exact_c(
    long peer_scratch0, long peer_scratch1, long peer_scratch2, long peer_scratch3,
    long peer_scratch4, long peer_scratch5, long peer_scratch6, long peer_flags0,
    long peer_flags1, long peer_flags2, long peer_flags3, long peer_flags4, long peer_flags5,
    long peer_flags6, long my_scratch, long my_flags, long seq_ctrs, long slot_stride16,
    long inp, long out, long n_elem, long dtype, long rank, long stream, long nblocks,
    long nthreads, long drain, long acq, long pub, const int* shard_weights, long pieces,
    long timeline, long form, long chain);
int r4d_ar_twoshot_8rank_coded_ok(long n_elem, long dtype, const int* shard_weights,
                                  long slot_stride16);
void r4d_ar_twoshot_8rank_exact_coded(const long* peer_scratch, const long* peer_flags,
                                      long my_scratch, long my_flags, long seq_ctrs,
                                      long slot_stride16, long inp, long out, long n_elem,
                                      long rank, long stream, long nblocks, long nthreads,
                                      long drain, long acq, long pub, const int* shard_weights,
                                      long pieces, long chain = 0);
// `form` is R4D_AR8_FORM_* (r4d_ar_shards.h), the same on every rank: lockstep, ring or split,
// all with the same bits. `timeline`, a diagnostic, is 0 or a device buffer of
// nblocks * R4D_AR_TL_WORDS int64 that every block fills with wall-clock stamps (r4d_ar_wide.h):
// its start, each handshake's arrival and release, its end. r4d_selftest --perfar8 --timeline
// reads it.
// The tiered int8 wire on both two-shot hops (r4d_ar_twoshot_Nrank_ti8.hip; codec in
// r4d_ar_ti8.h), 3 or 4 ranks. Int8 groups of 32 with an fp16 scale and a per-group record
// (T1 plain, T2 top-1-exact, T3 wht32), 38 bytes/group; tiering is deterministic and
// bit-identical across ranks. Peer order and flag layout as the exact pair; slot stride in bytes
// (the wire is not 16B-aligned), holding two wire images; the encoder writes its own slot too (no
// loc_pack). numel must be whole 32-element groups, split over the ranks as evenly as they divide
// (the first ng % ws shards one group longer), with every slot laid out for the longest shard.
// The 4-rank entry still requires numel % 128 == 0, the even split.
void r4d_ar_twoshot_3rank_ti8(long peer_scratch0, long peer_scratch1, long peer_flags0,
                              long peer_flags1, long my_scratch, long my_flags, long seq_ctrs,
                              long slot_stride_bytes, long inp, long out, long n_elem,
                              long dtype, long rank, long stream, long nblocks,
                              long nthreads, long drain, long acq, long pub);
void r4d_ar_twoshot_4rank_ti8(long peer_scratch0, long peer_scratch1, long peer_scratch2,
                              long peer_flags0, long peer_flags1, long peer_flags2,
                              long my_scratch, long my_flags, long seq_ctrs,
                              long slot_stride_bytes, long inp, long out, long n_elem,
                              long dtype, long rank, long stream, long nblocks,
                              long nthreads, long drain, long acq, long pub, long gate,
                              long gate_ctr);
void r4d_ar_ti8_dims(int* group, int* group_bytes);  // tiered-int8 wire only

// ---- GEMM ----------------------------------------------------------------------------------
// Skinny bf16 GEMM for M up to 64: C[M,N] = A[M,K] @ W[N,K]^T with 16x16x16 WMMA, so a 16-wide K
// step costs ceil(M/16) activation fragments and one weight fragment.
void r4d_gemm_bf16_nt_m64(long a, long w, long c, int M, int K, int N, int WV, int SK, int MB,
                          long stream);
int  r4d_gemm_bf16_nt_m64_max_m(void);
// The same GEMM at prefill row counts: LDS-staged tiles, eight waves a block, output bytes
// identical to r4d_gemm_bf16_nt_m64 at the same split count SK. `tile` picks the block: 1 = 128 x
// 128, 2 = 64 x 64; r4d_gemm_bf16_nt_tiled_arm is the automatic choice. K a multiple of 64.
// Returns 0, negative on a shape it does not serve, or the launch's HIP error.
int  r4d_gemm_bf16_nt_tiled(long a, long w, long c, int M, int K, int N, int SK, int tile,
                            long stream);
int  r4d_gemm_bf16_nt_tiled_arm(int M, int N);

// Skinny GEMM with a 4-bit weight: C[M,N] = A[M,K] @ dequant(Wq)[N,K]^T, f16 A, bf16 C. The weight
// is asymmetric per output channel per group of `group()` contiguous K -- w ~= scale * (q - zero),
// q in 0..15, zero an integer -- and pre-permuted offline into WMMA fragment order, so the weight
// path is one global_load_b128 per lane per four k steps. Wq is N*K/2 bytes; Wsz is one dword per
// (row, group): the f16 scale low, the f16 of -(1024 + zero) high. N must be a multiple of 16 and
// K divisible by SK * group().
void r4d_gemm_w4a16_nt_m64(long a, long wq, long wsz, long c, int M, int K, int N,
                           int WV, int SK, int MB, int NPW, int NT, long stream);
int  r4d_gemm_w4a16_nt_m64_max_m(void);
int  r4d_gemm_w4a16_nt_m64_group(void);

// Skinny GEMM with an 8-bit weight: same fragment order, packed-block size and (scale, zero) dword
// as r4d_gemm_w4a16_nt_m64, with one packed block covering 32 K instead of 64. q in 0..255. Wq is
// N*K bytes.
void r4d_gemm_w8a16_nt_m64(long a, long wq, long wsz, long c, int M, int K, int N,
                           int WV, int SK, int MB, int NPW, int NT, long stream);
int  r4d_gemm_w8a16_nt_m64_max_m(void);
int  r4d_gemm_w8a16_nt_m64_group(void);


// Exact per-row top-R of a wide bf16 matrix (the row_topk op, r4d_rowtopk_bf16.hip): the number
// of chunks a launch over N columns uses for a requested chunk count NCH. The chunk width is
// rounded up to a multiple of eight columns, and the stage-1 partial plane is M * chunks * RC
// int64, so a scratch sizer asks this rather than recomputing it.
int  r4d_rowtopk_bf16_chunks(int N, int NCH);

// 2-bit weight, 8-bit activation, for the DFlash2 draft head. Unsigned 2-bit codes in the byte's
// high two bits, asymmetric per (row, group of group()) K, corrected with r4d_quant_act_i8_asum's
// [K/group][Mpad] group-major sums: the activation, quantiser and layout of
// r4d_gemm_w4a8_asym_nt_m64. Wq is N*K/4 bytes; Ws is the shared (f16 scale, f16 of
// -(1024+zero)) dword per (row, group).
void r4d_gemm_w2a8_nt(long a, long ascale, long wq, long ws, long asum, long c,
                      int M, int K, int N, int WV, int SK, int MB, int NPW, int NT, long stream);
int  r4d_gemm_w2a8_nt_group(void);

// 4-bit weight, 8-bit activation. Signed 4-bit codes, per-row activation scale, int8 WMMA.
void r4d_gemm_w4a8_nt_m64(long a, long ascale, long wq, long ws, long c, int M, int K, int N,
                          int WV, int SK, int MB, int NPW, int NT, long stream);
// Asymmetric variant: the WMMA reads the weight nibble unsigned and the stored zero point is
// corrected with `asum` from r4d_quant_act_i8_asum. Same packed weight and scale dword; the zero
// is the f16 of -(1024 + zero) in its high half, the f16 kernel's encoding.
void r4d_gemm_w4a8_asym_nt_m64(long a, long ascale, long wq, long ws, long asum, long c,
                               int M, int K, int N, int WV, int SK, int MB, int NPW, int NT,
                               long stream);
// The same GEMM tiled for prefill batches, where the skinny kernel's 64-row block re-reads the
// weight M/64 times. Same packed weight and pre-shuffled activation; N must be a multiple of 256
// and K of the scale group. `variant` is one of the kernel's compiled tile arms (r4d_rows.cpp,
// kTileArms); 0 is the shipped default.
void r4d_gemm_w4a8_tiled(long a, long ascale, long wq, long ws, long c, int M, int K, int N,
                         long stream, int variant = 0);
// Same kernel on the asymmetric grid: unsigned nibbles plus r4d_quant_act_i8_asum's [G][Mpad] row
// sums.
void r4d_gemm_w4a8_asym_tiled(long a, long ascale, long wq, long ws, long asum, long c, int M,
                              int K, int N, long stream, int variant = 0);
// The same GEMM for prefill row counts where the matrix pipe, not the weight stream, is the limit.
// Same packed weight and rotated int8 activation as the tiled kernel; N a multiple of BN (256 at
// the default shape), K of the scale group. The activation is stored half-major in LDS so one
// `ds_load_b128` fetches two k steps, and the group fold is plain `v_fmac_f32` so VOPD can pair it.
void r4d_gemm_w4a8_prefill(long a, long ascale, long wq, long ws, long c, int M, int K, int N,
                           long stream, int variant = 0);
int  r4d_gemm_w4a8_nt_m64_max_m(void);
int  r4d_gemm_w4a8_nt_m64_group(void);

// 8-bit weight, 8-bit activation: the promoted linears of the INT4 target (every down_proj and the
// attention o_proj) and lm_head. Signed int8 codes in the iu8 16x16x16 fragment order, the order
// the A side uses, with one f16 scale per (output row, group() of K) in an f16-only plane; the
// per-row activation scale is applied at the store. `a` is the same permuted int8 buffer
// r4d_gemm_w4a8_nt_m64 reads. Wq is N*K bytes; Ws is N*K/group() f16.
void r4d_gemm_w8a8_nt_m64(long a, long ascale, long wq, long ws, long c, int M, int K, int N,
                          int WV, int SK, int MB, int NPW, int NT, long stream);
int  r4d_gemm_w8a8_nt_m64_max_m(void);
int  r4d_gemm_w8a8_nt_m64_group(void);
int  r4d_gemm_w8a8_nt_m64_kpb(void);
// The same 8-bit GEMM tiled for prefill, where the skinny kernel's MB*16-row block re-reads the
// weight M/(MB*16) times. Same packed weight and permuted activation; N a multiple of the variant's
// BN (256 at the default shape), K of the scale group. Built on r4d_gemm_w4a8_tiled's "unpack at
// staging" path, whose LDS buffer already holds bytes.
void r4d_gemm_w8a8_tiled(long a, long ascale, long wq, long ws, long c, int M, int K, int N,
                         long stream, int variant = 0);

// OCP-MXFP4 weight, fp8 activation. e2m1 elements with one E8M0 exponent per 32 K, folded
// against a per-row reference exponent so the inner loop has no rescale; fp8 WMMA.
// as_group 0 = one f32 activation scale per row, 128 = one per (row, 128 of K) at row stride as_rs.
void r4d_gemm_mxfp4a8_nt_m64(long a, long ascale, long wq, long ws, long wref, long c,
                             int M, int K, int N, int WV, int SK, int MB, int NPW,
                             int as_group, int as_rs, long stream,
                             int lda = 0, int ldws = 0, int ldc = 0);
int  r4d_gemm_mxfp4a8_nt_m64_max_m(void);
int  r4d_gemm_mxfp4a8_nt_m64_group(void);
// The same weight tiled for prefill: a 256-row block reads A fragments from a fragment-ordered copy
// of the activation (`at`, written by r4d_mxfp4a8_tile_a, at least r4d_mxfp4a8_tile_a_bytes long)
// and unpacks the weight once per K slab. TN (2 or 4, 0 = by M) is the per-wave column width in
// 16-column fragments. as_group as r4d_gemm_mxfp4a8_nt_m64.
void r4d_gemm_mxfp4a8_tiled(long at, long ascale, long wq, long ws, long wref, long c,
                            int M, int K, int N, int TN, int as_group, int as_rs, long stream,
                            int ldws = 0, int ldc = 0);
// `lda` is the activation's row pitch in bytes (0 = K), for a window of a wider plane.
void r4d_mxfp4a8_tile_a(long a, long at, int M, int K, long stream, int lda = 0);
long r4d_mxfp4a8_tile_a_bytes(int M, int K);
// The decode band (M <= 128) is r4d_rad_gemm_mxfp4a8_decode only: its split-K partial is the op's
// scratch, which only the plugin ABI provides.
int  r4d_gemm_mxfp4a8_decode_max_m(void);

// ---- the 8-bit-activation GEMMs (r4d_gemm_i8a8.hip) ---------------------------------------------
//
// The weight is a fragment-order plane with a bf16 scale per row and 128 (or 256) of K; the narrow
// tile's split-K partial is the op's scratch, so its only entry is the plugin ABI's
// r4d_rad_gemm_i8a8_m16. `r4d_gemm_i8a8_group` reports the scale group, and every entry point
// rejects a K that would leave a partial group. All return 0 or a negative code instead of
// throwing, since they are reachable from C consumers.
//
// Split-K is not bit-comparable across settings: ksplit repartitions K, so the accumulation order
// differs. Two runs of the same binary still agree.
int  r4d_gemm_i8a8_nt_m16_max_m(void);
// Test hook: pins the waves the narrow tiles' K split aims for (i8a8 128, the IQR narrow tile 512)
// for every subsequent call on every thread; 0 restores each caller's own. Not for serving;
// r4d_selftest holds it at the IQR tile's target around the i8a8 reference, so the two split K
// alike and their bytes compare. While it is set an int8 GEMM takes the narrow tile at every M,
// not the K-parallel tile, whose sums run in another order.
void r4d_gemm_i8a8_pin_split_waves(int waves);
// Test hook: pins the QSA score's form. 0 is the launcher's rule, 1 the scalar decode form, 2 the
// matrix form (which refuses a shape it is not built for). The two sum in different orders, so
// r4d_selftest --perfqsa compares them to a tolerance.
void r4d_qsa_score_pin_form(int form);
// Test hook: pins the QSA selection's form. 0 is the launcher's rule, 1 the single-workgroup
// kernel, 2 the wide-launch (three-pass) kernel; the split path keeps its own rule. The pinned
// forms are bit-identical, and r4d_selftest compares them.
// Test hook: pins the routed-expert GEMM's form. 0 is the launcher's rule, 1 the run-aligned
// prefill form, 2 the (tile, run) decode form, 3 the uniform prefill grid. r4d_selftest --perfmoe
// times each and compares it with form 1.
void r4d_moe_gemm_pin_prefill(int form);
// Test hook: pins the decode form's staged K. 0 is the launcher's row limit (kMoeGuFk256Rows),
// 1 one 128-wide block a pass, 2 two wherever the shape allows (the token-operand projection,
// every class's K a multiple of 256, a format that folds scale groups). Bit-identical.
void r4d_moe_gemm_pin_fk(int pin);
// Test hook: pins the run-aligned form's column tile. 0 is the launcher's rule (the down
// projection's 256-column tile wherever the sorted operand, one part, a w4 weight and every
// class's width allow it), 1 never that tile, 2 always (refused where the shape cannot take it or
// the launch is not the aligned form). Bit-identical.
void r4d_moe_gemm_pin_down_tile(int pin);
// Test hook: pins the gather's form. 0 is the launcher's rule, 1 a column a thread
// (gather_kernel), 2 a wave a token and sixteen bytes a lane (gather_wide_kernel), refused on a
// shape it cannot take. Bit-identical.
void r4d_moe_gather_pin_form(int form);
// Test hook: pins the sorted operand's decode kernel. 0 is the launcher's rule
// (moe_down_dec_kernel on the sorted operand, one part, at most 512 experts, column tiles set by
// the routed rows -- kMoeDownDecG2Rows), -1 the (tile, run) form, n > 0 moe_down_dec_kernel at n
// column tiles a block (capped at 16, refused on a shape it does not serve). Applies inside the
// decode form only, which r4d_moe_gemm_pin_prefill(2) pins. Bit-identical.
void r4d_moe_gemm_pin_down_dec(int pin);
// Test hook: pins the gated residual read's prefill tile. 0 is the launcher's rule, 1 the decode
// tiles' kernels at 128 rows (hc_down_tiled, then hc_up_tiled into `ubuf` and hc_mix), 2 the wide
// kernels (refusing shapes they are not built for), 3 the PF2 kernels with the wide kernel as their
// up product (refused likewise, and below 512 rows, whose scratch is not sized for their weight
// planes), 4 the PF2 kernels as the rule takes them from 512 rows, the up product
// hc_up_mix_pf3_kernel. All bit-identical; r4d_selftest compares their bytes.
void r4d_hc_read_pin_prefill(int form);
// Test hook: the PF2 up product's reciprocal rule against the division, over every float whose bit
// pattern lies in [lo, hi] (r4d_hc_bf16.hip). Returns how many take another bf16 (the claim: none
// from 1.0 to infinity and over the NaNs), -1 when the launch fails; `far` (optional) receives how
// many reciprocals the rule keeps lie more than one unit in the last place from the quotient.
long long r4d_hc_rcp_check(unsigned lo, unsigned hi, long long* far);
// Test hook: pins the gated residual read's decode kernels. 0 is the launcher's rule (kernels A and
// B as one grid at one to seven rows where the per-stream counters exist, the tiled up-mix's K
// passes pipelined from eight rows), 1 the two-grid form (A, then the up-mix in a second launch;
// the tiled up-mix's passes unpipelined), 2 the rule with the 64-row tile from 33 rows, 3 the
// rule with the 48-row tile at kTNT columns a workgroup. Bit-identical; r4d_selftest compares
// their bytes and --perfhc times them.
void r4d_hc_read_pin_decode(int form);
// Test hooks: the sparse attention launch's prefill form at twelve queries a KV head
// (r4d_attn_usel.h). `form` 0 the tiled form from 256 launch rows of q_len 1, 1 the decode kernel
// a row at every row count (what a process serves), 2 the tiled form at every row count; `lim` the
// union past which a tile is handed back to the decode kernel (0: the launcher's; 2^20 or more:
// never, nor for sharing too little). Bits 8 and up of `form` leave launches out, for timing.
// r4d_attn_usel_gqa12_geom picks one of the tiled kernel's built geometries and returns its rows a
// tile (-1 past the last; a negative index asks for the one in force).
void r4d_attn_usel_gqa12_pin(int form, int lim);
int  r4d_attn_usel_gqa12_geom(int idx, int* desc);
// Test hook: pins the MLA matrix row's key load. 0 is the launcher's rule (sixteen-byte vectors
// wherever the cache rows are aligned to them), 1 the element-wise load the rule falls back to.
// Bit-identical; r4d_selftest compares them and --perfmla times both.
void r4d_mla_matrix_pin_form(int form);
// Test hook: pins the MLA rows row's form. 0 is the launcher's rule (64 heads a workgroup, vector
// key loads where aligned; the matrix row's kernel under 32 rows), 1 the element-wise key load
// (bit-identical to 3), 2 32 heads a workgroup, 3 the rows kernel of the rule at any row count.
void r4d_mla_rows_pin_form(int form);
// Test hook: 1 makes every r4d_ar_oneshot_2rank_exact launch send its flags before its pushes and
// push ~20 us later, so each reader finds a flag whose bytes have not landed; the push check
// (r4d_ar_seq.h) must still give exact sums. 0 is the normal order.
void r4d_ar_late_push_pin(int on);
// Test hook: the form of r4d_ar_hc_write_4rank and r4d_ar_gather_hc_write_4rank at one word a
// thread. -1 is the launchers' rule (register form on P2P), 0 pins the plain kernels, 1 the
// register form (r4d_ar_oneshot_Nrank_exact.hip). r4d_selftest compares them byte for byte.
void r4d_ar4_form_pin(int form);
// Test hook: records the function each launch dispatches into `fns[0..cap)`, in order, until the
// next call, and returns how many launches the previous recording saw (which may exceed its cap).
// Null `fns` stops recording. r4d_selftest uses it to show that a pinned form dispatches a kernel
// of its own, so a pin that is ignored cannot pass by comparing a form with itself.
int r4d_record_dispatches(const void** fns, int cap);
// Test hook: the eight-rank two-shot's settings (r4d_ar_shards.h) for instances built after the
// call; null restores the engine's. r4d_selftest checks weighted and empty shards, fixed piece
// counts and the size floors with it, and --perfar8 --ar8-weights times another board's weights.
void r4d_ar8_test_settings(const struct R4DAr8Settings* s);
// The prefill tile at int8 codes for both operands (r4d_gemm_i8a8.hip): the activation i8 with an
// f32 scale per (row, 128 K), the weight i8 in fragment order with a bf16 scale per row per 128 K,
// tile-major: ws is [N/16][ceil(K/128)][16] (written by r4d_fp8_layout.cpp's i8 hooks); sw_ld is
// not read.
int  r4d_gemm_i8a8_tiled(long a, long ascale, long wq, long ws, long c,
                         int M, int K, int N, int a_ld, int sa_ld, int w_ld, int sw_ld,
                         long stream);
// The same at a weight scale constant over 8 or 32 rows (a tcq_rb trellis).
int  r4d_gemm_i8a8_rb8_tiled(long a, long ascale, long wq, long ws, long c,
                             int M, int K, int N, int a_ld, int sa_ld, int w_ld, int sw_ld,
                             long stream);
int  r4d_gemm_i8a8_rb32_tiled(long a, long ascale, long wq, long ws, long c,
                              int M, int K, int N, int a_ld, int sa_ld, int w_ld, int sw_ld,
                              long stream);
int  r4d_gemm_i8a8_group(void);

// Per-(row, 128-column) symmetric E4M3 quantisation of a bf16 activation. Plain row-major output,
// unlike r4d_quant_act_i8's fragment order. The scale is amax/448, a dequant multiplier, so a
// consumer multiplies by it and never divides.
int  r4d_quant_act_fp8(long a, long q, long s, int M, int K,
                       int x_ld, int q_ld, int s_ld, long stream);
int  r4d_quant_act_fp8_group(void);

// The same norm with the preceding tensor-parallel all-reduce folded in. Every row-parallel
// linear's output is all-reduced then normalised (128 adjacent dispatches per decode step); fused,
// the all-reduce's bf16 output is never read back and the peer's contribution is a second operand
// on the norm's load. IPC arguments are r4d_ar_oneshot_2rank_exact's; `nblocks` is clamped to M
// because a block owns whole rows, and `x` takes no pitch because it is also the message. Like the
// int8 twin r4d_ar_ln_had_quant_i8 it has two wires: `wire` 0 is the exact bf16 payload, 6 the
// rotated 6-bit one. Wire 6 needs `n` to be a multiple of 64 (a group never straddles a row); a
// row that is not whole r4d_ar_rmsnorm_quant_fp8_chunk_elems() chunks pads its last one with zeros.
int  r4d_ar_rmsnorm_quant_fp8(long peer_scratch, long my_scratch, long peer_flags, long my_flags,
                              long seq_ctrs, long slot_stride16,
                              long x, long res, long w, long y, long q, long s,
                              int M, int n, float eps, float wadd, int w_f32,
                              int r_ld, int y_ld, int q_ld, int s_ld, long stream,
                              int nblocks, int nthreads, int drain, int acq, int wire,
                              long loc_pack, long loc_scale_off, long wp = 0, long stage = 0);
int  r4d_ar_rmsnorm_quant_fp8_chunk_elems(void);
// Its rotated int8 form: the reduction and the norm unchanged, the norm's pass quantised by
// had_quant_act_i8g's rule (the width-128 Hadamard, then int8 codes at amax / 127 per (row, 128)).
// No post-norm. `group` is the scale group, 128 or IQ8R's 256 (`s` [M][n/group]). `chain`
// launches the chained form (r4d_chain.h). Non-zero `gate` / `gate_ctr` release the engine's link
// hold once the peer's push lands (r4d_ar_link_landed). Non-zero `coded` sends the exact bf16
// payload with the lossless two-rank chunk codec (r4d_ar_arc2.h) where n % 256 == 0 and the coded
// image fits the slot.
int  r4d_ar_rmsnorm_had_quant_i8g(long peer_scratch, long my_scratch, long peer_flags,
                                  long my_flags, long seq_ctrs, long slot_stride16,
                                  long x, long res, long w, long y, long q, long s,
                                  int M, int n, float eps, float wadd, int w_f32,
                                  int r_ld, int y_ld, int q_ld, int s_ld, long stream,
                                  int nblocks, int nthreads, int drain, int acq, int wire,
                                  long loc_pack, long loc_scale_off, long stage = 0,
                                  int group = 128, int chain = 0, long gate = 0,
                                  long gate_ctr = 0, int coded = 0);
// Two-rank exact all-reduce with the MoE gather as its prologue and RMS norm + width-128 Hadamard
// + int8 group quantisation as its epilogue: byte-identical to moe_gather -> all_reduce ->
// rmsnorm_had_quant_i8g. `sorted_or_inv` is inv[M*top_k] when `inv_given` is non-zero, otherwise
// sorted_tok[M*top_k]. `y` (post-norm bf16) and `x_out` (reduced latent sum) are optional.
// `inv_scratch` holds the inverse table when `!inv_given` on prefill/plain paths; `ring_scratch`
// (`ring_bytes` bytes) holds the two-stage per-block ring buffer on the staged coded prefill path.
int  r4d_ar_gather_rmsnorm_had_quant_i8g(long peer_scratch, long my_scratch, long peer_flags,
                                         long my_flags, long seq_ctrs, long slot_stride16,
                                         long ye, long ew, long sorted_or_inv, long w,
                                         long q, long s, long y, long x_out,
                                         int M, int n, int top_k, float eps, float wadd,
                                         int w_f32, int ew_f32, int inv_given,
                                         int ye_ld, int ew_ld, int y_ld, int x_ld,
                                         int q_ld, int s_ld, long stream, int nblocks,
                                         int nthreads, int drain, int acq, long inv_scratch,
                                         long ring_scratch, long ring_bytes, long stage = 0,
                                         int group = 128, int chain = 0, long gate = 0,
                                         long gate_ctr = 0, int coded = 0);
int  r4d_ar_rmsnorm_had_quant_i8g_4rank(long peer_scratch0, long peer_scratch1, long peer_scratch2,
                                        long peer_flags0, long peer_flags1, long peer_flags2,
                                        long my_scratch, long my_flags, long seq_ctrs,
                                        long slot_stride16, long x, long res, long w, long y,
                                        long q, long s, int M, int n, float eps, float wadd,
                                        int w_f32, int r_ld, int y_ld, int q_ld, int s_ld,
                                        int rank, long stream, int nblocks, int drain, int acq,
                                        int pub, long gate, long gate_ctr, int group = 256,
                                        int chain = 0);
int  r4d_ar_rmsnorm_post_had_quant_i8g_2rank(long peer_scratch, long my_scratch, long peer_flags,
                                             long my_flags, long seq_ctrs, long slot_stride16,
                                             long x, long res, long w, long wp, long y, long q,
                                             long s, int M, int n, float eps, float post_eps,
                                             float wadd, int w_f32, int r_ld, int y_ld, int q_ld,
                                             int s_ld, long stream, int nblocks, int nthreads,
                                             int drain, int acq, long stage = 0, int group = 256,
                                             int chain = 0);
int  r4d_ar_rmsnorm_post_had_quant_i8g_4rank(long peer_scratch0, long peer_scratch1,
                                             long peer_scratch2, long peer_flags0,
                                             long peer_flags1, long peer_flags2, long my_scratch,
                                             long my_flags, long seq_ctrs, long slot_stride16,
                                             long x, long res, long w, long wp, long y, long q,
                                             long s, int M, int n, float eps, float post_eps,
                                             float wadd, int w_f32, int r_ld, int y_ld, int q_ld,
                                             int s_ld, int rank, long stream, int nblocks,
                                             int drain, int acq, int pub, long gate, long gate_ctr,
                                             long tail_ctr, int tail_nbt, int group = 256,
                                             int chain = 0, int sp = 0);
// And with no quantiser (ar_rmsnorm): the reduction, the residual add and the norm into `y`
// (required), bf16 only, the exact wire only, no post-norm. `chain`: the chained form at the decode
// width (1024 threads), as r4d_ar_rmsnorm_had_quant_i8g's.
int  r4d_ar_rmsnorm_bf16(long peer_scratch, long my_scratch, long peer_flags, long my_flags,
                         long seq_ctrs, long slot_stride16,
                         long x, long res, long w, long y, int M, int n, float eps, float wadd,
                         int w_f32, int r_ld, int y_ld, long stream,
                         int nblocks, int nthreads, int drain, int acq, long stage = 0,
                         int chain = 0);

// The same IPC with the sandwich-norm junction after it (r4d_rmsnorm_quant_i8.hip): post-norm of
// the reduced `x` (`wp`), the residual add, the [1] scalar (`sc`), the norm (`w`) and the w4a8
// GEMM's per-row int8 quantiser. Exact wire only; `x` is the message and takes no pitch. `grp`
// takes quant_act_i8g's quantiser instead (ar_rmsnorm_quant_i8g): `s` [M][n / 128], n % 128 == 0.
// `chain` launches the chained form (r4d_chain.h) where the launch is 1024 threads wide.
int  r4d_ar_rmsnorm_quant_i8(long peer_scratch, long my_scratch, long peer_flags, long my_flags,
                             long seq_ctrs, long slot_stride16, long x, long res, long w, long wp,
                             long sc, int sc_f32, long y, long q, long s, int M, int n, float eps,
                             float wadd, int w_f32, int r_ld, int y_ld, long stream, int nblocks,
                             int drain, int acq, int grp, long stage = 0, int chain = 0);
// ...and at four ranks, on the wide family's transport: r4d_ar_oneshot_4rank_exact's IPC
// arguments (peers in ascending rank, this rank's own, the counters, the slot stride), `pub`, the
// engine's link gate with the instance's landed counter (0 for none; r4d_ar_seq.h), and, with
// `tail_nbt` blocks (positive), the standalone two-shot on that many with the junction as its tail,
// counting on the two words at `tail_ctr` (ar_rmsnorm_quant_i8_tail_kernel). With `sp` 1 or 2 the
// all-reduce split around the junction instead (ar_rmsnorm_quant_i8_sp_kernel): q and S on every
// row, the residual on this rank's rows (every row at 2), `x` left as it came.
int  r4d_ar_rmsnorm_quant_i8_4rank(long peer_scratch0, long peer_scratch1, long peer_scratch2,
                                   long peer_flags0, long peer_flags1, long peer_flags2,
                                   long my_scratch, long my_flags, long seq_ctrs,
                                   long slot_stride16, long x, long res, long w, long wp, long sc,
                                   int sc_f32, long y, long q, long s, int M, int n, float eps,
                                   float wadd, int w_f32, int r_ld, int y_ld, int rank,
                                   long stream, int nblocks, int drain, int acq, int pub,
                                   long gate, long gate_ctr, long tail_ctr, int tail_nbt,
                                   int chain, int sp);

// Four-rank exact all-reduce fused with DeepSeek-V4.1's mhc_post_collapse_rmsnorm
// (r4d_ar_mhc_pcn.hip): exact ascending-rank fold in place into `x`, then post -> collapse ->
// rmsnorm into `out`, `xc`, `y`. Supports one-shot wide (`tail_nbt == 0`) and two-shot tail
// (`tail_nbt > 0` for M <= 32).
int  r4d_ar_mhc_pcn_4rank(long peer_scratch0, long peer_scratch1, long peer_scratch2,
                          long peer_flags0, long peer_flags1, long peer_flags2, long my_scratch,
                          long my_flags, long seq_ctrs, long slot_stride16, long x, long h,
                          long hp, long post, long ptp, long comb, long cbp, long out, long op,
                          long pre, long pp, long pst, long xc, long xc_ld, long w, int w_f32,
                          long y, long y_ld, int M, int n, int hc, float eps, float wadd,
                          float mult, int rank, long stream, int nblocks, int drain, int acq,
                          int pub, long gate, long gate_ctr, long tail_ctr, int tail_nbt,
                          int chain);
// The same at three ranks (two peers): the fold is the three-rank one-shot's, ascending rank.
int  r4d_ar_mhc_pcn_3rank(long peer_scratch0, long peer_scratch1, long peer_flags0,
                          long peer_flags1, long my_scratch, long my_flags, long seq_ctrs,
                          long slot_stride16, long x, long h, long hp, long post, long ptp,
                          long comb, long cbp, long out, long op, long pre, long pp, long pst,
                          long xc, long xc_ld, long w, int w_f32, long y, long y_ld, int M, int n,
                          int hc, float eps, float wadd, float mult, int rank, long stream,
                          int nblocks, int drain, int acq, int pub, long gate, long gate_ctr,
                          long tail_ctr, int tail_nbt, int chain);
int r4d_ar_mhc_pcn_6rank(const long* ps, const long* pf, long my_scratch, long my_flags, long seq_ctrs,
                          long slot_stride16, long x, long h, long hp, long post, long ptp,
                          long comb, long cbp, long out, long op, long pre, long pp, long pst,
                          long xc, long xc_ld, long w, int w_f32, long y, long y_ld, int M, int n,
                          int hc, float eps, float wadd, float mult, int rank, long stream,
                          int nblocks, int drain, int acq, int pub, long gate, long gate_ctr,
                          long tail_ctr, int tail_nbt, int chain);

// ---- sampling ----------------------------------------------------------------------------------
//
// One workgroup a position: temperature, softmax, top_k, top_p, min_p, renormalise and the draw,
// in vLLM's order (reordering changes which tokens survive). Three outputs for a greedy-draft
// speculative verify: a draw, a draw with the proposed token removed and the rest renormalised,
// and the proposal's filtered probability, which is the rejection-sampling accept probability.
struct R4DSpecDraw {
    unsigned int  tok;        // a draw from the filtered distribution
    unsigned int  tok_excl;   // a draw with `query` removed and the remainder renormalised
    float         p_query;    // filtered probability of `query` -- the accept probability
};

// ---------------------------------------------------------------------------- the quantisers
//
// These take the plugin ABI's arguments: `int r4d_rad_<name>(const RadArgs*, RadStream)`, declared
// in libr4d/r4d_plugin.h because the row table is the only caller and that header is host-only.
// The entry point named under each note is the symbol. See libr4d/r4d_args.h for why this is
// libr4d's only calling convention.

// Per-row symmetric int8 quantisation of a bf16 activation, in the A-fragment byte order. The
// optional fourth operand asks for the per-row per-group sum of the int8 codes an asymmetric
// weight grid needs -- [K/group][Mpad] float, group-major; see r4d_gemm_w4a8_asym_nt_m64.
//   r4d_rad_quant_act_i8
// Block Hadamard of width `had` along K, then the same per-row int8 quantisation. `had` must be a
// power of two dividing K; a rotation block cannot cross a tensor-parallel shard, so it must
// divide the per-rank K (5120 / 3072 / 8704 here, which rules 1024 out).
//   r4d_rad_had_quant_act_i8
// The residual add, the RMS norm, the same block Hadamard and int8 quantiser in one pass.
// `residual` and `out_bf16` may be null: pass a residual for vLLM's fused_add_rms_norm form, and
// out_bf16 only on layers with a bf16 consumer of the post-norm tensor (a GDN block's in_proj_a /
// in_proj_b, which stay bf16 and read it unrotated).
// `wadd` is added to every gain element in fp32 after the bf16 load: GemmaRMSNorm (Qwen3.5,
// Qwen3-Next, Gemma) stores a zero-centred gamma and uses `1 + w`, and forming that in bf16 costs
// 0.3% per channel. Pass 0.0f for a plain RMS norm.
//   r4d_rad_rmsnorm_had_quant_i8
// The same norm with the preceding all-reduce folded in, as in r4d_ar_rmsnorm_quant_fp8: IPC
// arguments, double-buffered scratch, per-block flags and device-resident sequence counters
// are r4d_ar_oneshot_2rank_exact's; `nblocks` is clamped to M because a block owns whole rows.
void r4d_ar_ln_wire_dims(int* stage_bits, int* chunk_elems, int* chunk_bytes,
                         int* scale_bytes);
// The fewest blocks at which [M, K] fits the kernel's LDS at this width and wire (`nthreads` 0
// means the norm's own width), or -1 when no block count does. A block count below it is one the
// launcher refuses.
int  r4d_ar_ln_blocks_min(int M, int K, int had, int nthreads, int wire);
void r4d_ar_ln_had_quant_i8(long peer_scratch, long my_scratch, long peer_flags, long my_flags,
                            long seq_ctrs, long slot_stride16,
                            long x, long residual, long wgain, long out_bf16, long q, long s,
                            int M, int K, int had, float eps, float wadd,
                            long stream, int nblocks, int nthreads, int drain, int acq,
                            int wire = 0, long stage = 0);
// An elementwise gated product, then the same Hadamard and int8 quantiser. Mode 0 is silu(a)*b
// (down_proj's input, vLLM's silu_and_mul); mode 1 is sigmoid(a)*b (o_proj's input, since
// Qwen3_5Attention computes attn_output * sigmoid(gate)). Strides are in elements and may be 0 for
// a tight K-pitch; pass 2*K for vLLM's fused gate_up layout where `b` is `a + K`.
//   r4d_rad_gated_had_quant_i8
// The gated-attention QKV preamble: split [q|gate] per head, QK RMS norm, partial NeoX RoPE and
// the gate copy, in one pass. The norm output is rounded to bf16 before the rotation, because the
// unfused reference stores it and reads it back. `wadd` is the GemmaRMSNorm `1 +` (see
// r4d_rmsnorm_had_quant_i8). Pitches are in elements.
//   r4d_rad_qk_norm_rope_gate
// Fills the cos/sin table the fused kernel above reads, at each position's own row of an
// [max_ctx, rot] plane: `rot` values a row, cos for the first rot/2 and sin for the second. One
// launch a step serves every layer. The arithmetic matches r4d_model_bf16.hip's rope_kernel line
// for line, so the fusion is bit-identical to the unfused norm + rope pair.
//   r4d_rad_rope_table
// The GDN block's gated RMS norm (x * rsqrt(mean_head(x^2)+eps) * w * silu(z) over 128-wide heads),
// then the same Hadamard and int8 quantiser over the flattened row: out_proj's input on the
// linear-attention layers. `wgain` is 128 floats; strides are in elements and may be 0.
// `zgrp`/`zblk` let Z be the interleaved qkvz projection instead of a compacted gate: element i of
// the flattened row is at (i / zblk) * zgrp + (i % zblk). Pass 0 for a contiguous gate.
//   r4d_rad_gdn_gated_norm_hq_i8

// ---- the small bf16 model ops (r4d_model_bf16.hip) ---------------------------------------------
//
// The embedding gather, norm, adds and rotary between the larger kernels, on the device because
// the buffers are in VRAM and the engine refuses an op with no device launch. The arithmetic is
// libref's, the oracle they are compared against: every reduction in f32, only the store narrows,
// round-to-nearest-even.
//
// Every pitch is in elements and 0 means tight. Index arrays are i32. A negative or out-of-range
// index writes a zero row or skips the store: a kernel cannot return a per-row error, and a
// defined answer beats a fault, which is why the bounds are arguments.

// C[M,N] f32 = A[M,K] bf16 @ W[N,K]^T bf16, f32 accumulate. The output is f32 because the
// engine's logits buffer is: a bf16 logit has eight mantissa bits, too coarse for a nucleus cut
// that compares neighbouring probabilities. K must be a multiple of 8.
int r4d_logits_gemm_bf16(long a, long w, long c, int M, int K, int N, int a_ld, int c_ld,
                         long stream);
// The same bytes from a wave per four vocabulary columns; K must be 4096 or 5120.
int r4d_logits_gemm_bf16_cols(long a, long w, long c, int M, int K, int N, int a_ld, int c_ld,
                              long stream);

// ---- the decomposed sampler chain (r4d_sample_stages_f32.hip) -----------------------------------
//
// docs/OPS.md's eleven ops, one entry point each, beside sample_chain's fused form
// (libgeneric/gen_sample_chain_f32.hip). The
// fused one suits a fixed order and a speculative verify; these let an engine compose the chain
// per request and add the stages the fused one lacks: penalties, DRY, a grammar bitmask,
// locally-typical, XTC.
//
// `params` is an array of abi/rad_sample.h's RadSampleParams, one row per sampled position; the
// header is included, not restated. Logits are f32. A dropped candidate is index -1, value
// -infinity, and the buffers never shrink.
//
// The entry points are r4d_rad_sample_{temp,mask,penalties,dry,argmax,topk,topp,minp,typical,xtc,
// pick,merge_topk}, declared in libr4d/r4d_plugin.h with the plugin ABI's signature. The flattened
// `(long lg, long params, int M, ...)` launch forms are private to r4d_sample_stages_f32.hip.
//
// Exact top-k: a radix select over the monotone logit key, a second over the token id to break a
// tie at the threshold by the lower id, then a descending bitonic sort of the survivors, which
// every later stage assumes. The optional `pairs` plane is the vocab-parallel path: (u32 global
// id, f32 logit) pairs with vocab_off added, what the all-gather moves and the merge reads. The
// merge re-applies the row's top_k: each rank kept k, so the merged set holds up to
// world_size * k and nothing downstream narrows again (at k = 1 it would no longer be an argmax).

}
