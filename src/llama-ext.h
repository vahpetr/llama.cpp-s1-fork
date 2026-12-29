#pragma once

// this is a staging header for new llama.cpp API
// breaking changes and C++ are allowed. everything here should be considered WIP
// try as much as possible to not include this header in the rest of the codebase

#include "llama.h"

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>

// [TAG_COMPATIBLE_PREFIX] Private, no public ABI. Observe one successful
// decode on a single stream. The caller also checks speculative catch-up.
LLAMA_API void llama_prefix_begin(llama_context * ctx);
LLAMA_API bool llama_prefix_end(llama_context * ctx, int pos, int rows, bool draft);
LLAMA_API bool llama_prefix_live(llama_context * ctx, int rows);

// Muse subset of upstream PR 35154. Keep the public llama_context_params layout unchanged.
LLAMA_API llama_context * llama_init_from_model_swa(
        llama_model * model, llama_context_params params, ggml_type type_k_swa, ggml_type type_v_swa);

// [TAG_Q38_CKPT_OVERLAP] Private, allocation only. The caller owns the empty
// target until it either publishes a fully checked restore or discards the bind.
enum class llama_q38_stage { check, bind, discard };
LLAMA_API bool llama_q38_stage_empty(llama_context * ctx, uint32_t cells, uint64_t bytes, llama_q38_stage op);

// Private server admission. No public C struct changes or new slot format.
LLAMA_API bool llama_sparse_kv_admit(llama_context * ctx, uint64_t cells);
LLAMA_API bool llama_sparse_kv_active(llama_context * ctx);
LLAMA_API bool llama_sparse_kv_growth_failed(llama_context * ctx);
struct ggml_vk_sparse_kv_report;
LLAMA_API bool llama_sparse_kv_report(llama_context * ctx, ggml_vk_sparse_kv_report * out);
// Single idle Qwen sequence only. On success the caller must immediately
// finish the full target + draft prompt clear without yielding.
LLAMA_API bool llama_sparse_kv_unbind_idle(llama_context * ctx, uint64_t expected_bytes);
LLAMA_API bool llama_sparse_kv_stage_slot(llama_context * ctx, const char * path, size_t metadata_offset, bool * allocation = nullptr);

// Private: require a supported backend, no output consumers, caller-owned undo.
// As for llama_decode, return 2 on cancellation. Unsupported returns -1 before submission.
LLAMA_API int32_t llama_decode_guarded(llama_context * ctx, llama_batch batch, ggml_backend_submit_guard & guard);

// Private, bounded, same-process undo for one non-final prompt batch. Never serialized.
// [TAG_TOOL_PREFILL_CAPS] One native non-final batch and the qualified
// input envelope. The protocol excludes both ordinary prompt-end splits.
struct llama_tool_delta_limits {
    static constexpr int batch_rows = 2048;
    static constexpr int max_input = 524288;
    static constexpr int min_extra = 2*batch_rows + 1;
    static constexpr int max_prefix = max_input - min_extra;
};
LLAMA_API bool llama_submit_guard_supported(llama_context * ctx, uint32_t interval);

// Internal write option for a speculative host checkpoint. Never saved as a state flag.
// Refuse instead of materializing the deferred GDN window in the live sequence.
constexpr llama_state_seq_flags LLAMA_STATE_SEQ_FLAGS_READ_ONLY_HINT = 4;

// Reserve a new compute graph. It is valid until the next call to llama_graph_reserve.
LLAMA_API struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs);

// Get the default ggml_type for a given ftype.
LLAMA_API ggml_type llama_ftype_get_default_type(llama_ftype ftype);

struct quantize_state_impl;

LLAMA_API quantize_state_impl * llama_quant_init(
        const llama_model * model,
        const llama_model_quantize_params * params);

LLAMA_API void llama_quant_free(quantize_state_impl * qs);

// Descriptor for constructing a mock model for quantization testing.
struct llama_quant_model_desc {
    const char * architecture;
    uint32_t n_embd;
    uint32_t n_ff;
    uint32_t n_layer;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t n_expert;
    uint32_t n_embd_head_k;
    uint32_t n_embd_head_v;
};

// Create a mock model from a metadata descriptor (for testing).
// The returned model must be freed with llama_model_free().
LLAMA_API llama_model * llama_quant_model_from_metadata(const llama_quant_model_desc * desc);

// Returns true if this tensor should be quantized (based on name, dims, params).
LLAMA_API bool llama_quant_tensor_allows_quantization(
        const quantize_state_impl * qs,
        const ggml_tensor * tensor);

// Compute quantization type assignments for a list of tensors.
// All tensors should be quantizable (use llama_quant_tensor_allows_quantization to filter).
// result_types: caller-allocated array of n_tensors elements, filled with assigned types.
LLAMA_API void llama_quant_compute_types(
        quantize_state_impl * qs,
        llama_ftype ftype,
        ggml_tensor ** tensors,
        ggml_type * result_types,
        size_t n_tensors);

//
// device memory querying
//

// "memory" as in physical memory for a buffer type, in bytes
struct llama_memory_breakdown_data {
    size_t model   = 0; // memory allocated for the model
    size_t context = 0; // memory allocated for the context
    size_t compute = 0; // memory allocated for temporary compute buffers

    size_t total() const {
        return model + context + compute;
    }
};

struct llama_device_memory_data {
    int64_t total;
    int64_t free;
    llama_memory_breakdown_data mb;
};

// TODO: convert to C-style data structure
using llama_memory_breakdown = std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data>;

LLAMA_API int32_t llama_model_n_expert (const struct llama_model * model);
LLAMA_API int32_t llama_model_n_devices(const struct llama_model * model);

LLAMA_API ggml_backend_dev_t llama_model_get_device(const struct llama_model * model, int i);

LLAMA_API llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx);

// Set whether the context outputs nextn embeddings or not
// If masked == true,  output the embeddings only for the tokens with batch.logits != 0
// If masked == false, output the embeddings for all tokens in the batch regardless of batch.logits
LLAMA_API void llama_set_embeddings_nextn(struct llama_context * ctx, bool value, bool masked);

// Select which appended NextN block the DECODER_MTP graph runs (offset past
// the trunk: il = n_layer() + offset). Used by the speculative NextN driver to
// chain multiple trained NextN heads. Default 0 (first head).
LLAMA_API void llama_set_nextn_layer_offset(struct llama_context * ctx, int32_t offset);

// mirrors:
// LLAMA_API float * llama_get_embeddings(struct llama_context * ctx);
LLAMA_API float * llama_get_embeddings_nextn(struct llama_context * ctx);

// LLAMA_API float * llama_get_embeddings_ith(struct llama_context * ctx, int32_t i);
LLAMA_API float * llama_get_embeddings_nextn_ith(struct llama_context * ctx, int32_t i);

// Single-slot Qwen MTP staging API: contiguous text prefill, unchanged host carry/slot serialization.
LLAMA_API bool llama_mtp_prefill_enable(struct llama_context * target, struct llama_context * draft);
LLAMA_API void llama_mtp_prefill_disable(struct llama_context * target, struct llama_context * draft);
LLAMA_API bool llama_mtp_prefill_available(struct llama_context * target, struct llama_batch batch);
LLAMA_API int  llama_mtp_prefill_decode(struct llama_context * draft, struct llama_context * target, struct llama_batch batch, const float * carry);
LLAMA_API void llama_mtp_prefill_read(struct llama_context * target, int32_t first, int32_t count, float * out);

// The target owns the buffer. The paired draft reads rows of the last successful decode.
LLAMA_API bool llama_dflash_rows_enable(struct llama_context * target, struct llama_context * draft);
LLAMA_API void llama_dflash_rows_disable(struct llama_context * target, struct llama_context * draft);
LLAMA_API int  llama_dflash_rows_decode(struct llama_context * draft, struct llama_context * target, struct llama_batch batch, int32_t first);

// Set whether the context outputs the input embeddings of a specific layer
LLAMA_API void llama_set_embeddings_layer_inp(struct llama_context * ctx, uint32_t lid, bool value);

// mirrors:
// LLAMA_API float * llama_get_embeddings(struct llama_context * ctx);
LLAMA_API float * llama_get_embeddings_layer_inp(struct llama_context * ctx, uint32_t lid);

LLAMA_API llama_context * llama_get_ctx_other(struct llama_context * ctx);

// [TAG_SPEC_ROUND_TIMING] (R80.1 v49) add one speculative round's host wall times (us) to the context's open
// kqvis-prof window (LLAMA_KQ_VIS_PROF=1; a no-op otherwise): the drafter call, the draft catch-up (process), the
// verify decode and the rest of the round. Pure telemetry: never changes what the context computes.
LLAMA_API void llama_kqvis_prof_add_spec_round(struct llama_context * ctx, int64_t t_draft_us, int64_t t_catchup_us,
        int64_t t_verify_us, int64_t t_host_us);

// [TAG_SPEC_ROUND_TIMING] the draft catch-up wall time (us) of a server pass in which no slot drafted (prompt processing)
// -> t_catchup_pf_ms of the open kqvis-prof window (LLAMA_KQ_VIS_PROF=1; a no-op otherwise). Pure telemetry.
LLAMA_API void llama_kqvis_prof_add_catchup_pf(struct llama_context * ctx, int64_t t_catchup_us);

//
// model/context data extraction
//

LLAMA_API int32_t llama_model_dflash_selector_top_k(const struct llama_model * model);

// returns pointer to the target-model layer indices
LLAMA_API const int32_t * llama_model_target_layer_ids  (const struct llama_model * model);
// returns the number of extracted layers from target model
LLAMA_API uint32_t        llama_model_target_layer_ids_n(const struct llama_model * model);

// retrieves the whole token embedding matrix in F32 format (n_embd * n_vocab)
// returns total number of elements or 0 on error
// if out is nullptr, returns the number of tokens without writing to out
// caller must allocate enough memory for out before calling
LLAMA_API uint32_t llama_model_get_tok_embd(const struct llama_model * model, float * out);

//
// streamed sequence state [TAG_DISK_DELTA] (fork): the same bytes as llama_state_seq_save_file / load_file after
// their header, through callbacks, so a caller can store large tensor ranges by content and rebuild the stream
//

struct llama_state_seq_writer {
    // small fields (counts, cell metadata, types)
    std::function<void(const void * src, size_t size)> write;
    // a range of a state tensor (KV rows, recurrent state); the callee reads it with ggml_backend_tensor_get
    std::function<void(struct ggml_tensor * tensor, size_t offset, size_t size)> write_tensor;
    // [TAG_DISK_INCR] optional incremental capture: with write_tensor_kv set, every KV-cache range (attention / indexer K
    //   and V rows) arrives there instead, with clean = its leading bytes whose cells were not modified since `since` (a
    //   llama_state_mod_clock_tick() value taken when an earlier capture began; 0 = none: clean is 0) (whole rows; a callee
    //   holding the earlier capture's bytes of the same (tensor, offset) range may take those instead of reading the
    //   device). Recurrent state and everything else still arrive through write_tensor. The stream is unchanged
    uint64_t since = 0;
    std::function<void(struct ggml_tensor * tensor, size_t offset, size_t size, size_t clean)> write_tensor_kv;
};

// [TAG_DISK_INCR] advance the cell modification clock and return the new value: call it right before a capture and keep
//   the value as the `since` of the next incremental capture of the same sequence (cells modified from now on are newer)
LLAMA_API uint64_t llama_state_mod_clock_tick(void);

struct llama_state_seq_reader {
    // fill dst with the next size bytes of the stream; return false on failure
    std::function<bool(void * dst, size_t size)> read;
};

// returns the number of bytes in the stream, 0 on failure
LLAMA_API size_t llama_state_seq_write_cb(struct llama_context * ctx, llama_seq_id seq_id, llama_state_seq_flags flags,
                                          const llama_state_seq_writer & writer);
// [TAG_STATE_READ_STATUS] why a sequence state read failed, set by the memory readers at the failure site (the first
//   reason wins): NO_SPACE = the stream is well-formed so far but this context has no room for its cells (KV and
//   recurrent "failed to find ... available cells"), INVALID = the stream contradicts this context (layer count, types,
//   row sizes, cell / seq_id ranges, stream count), OTHER = anything else (a short stream, an allocation or I/O error)
enum llama_state_read_status {
    LLAMA_STATE_READ_OK       = 0,
    LLAMA_STATE_READ_NO_SPACE = 1,
    LLAMA_STATE_READ_INVALID  = 2,
    LLAMA_STATE_READ_OTHER    = 3,
};

// status (optional): LLAMA_STATE_READ_OK on success, else the failure reason
LLAMA_API size_t llama_state_seq_read_cb (struct llama_context * ctx, llama_seq_id seq_id, llama_state_seq_flags flags,
                                          const llama_state_seq_reader & reader,
                                          enum llama_state_read_status * status = nullptr);

// [TAG_STATE_DESCRIPTOR] canonical text of what a sequence state stream of ctx contains: the state ABI revision, the
//   full / partial stream rule, the memory sections in stream order with per-layer presence, types (block encoding)
//   and serialized widths, streams / unified mode / capacities, causal mode, the effective RoPE / YaRN parameters and
//   the per-layer QSA ratio. Two contexts with different descriptors must not exchange state streams. The revision
//   moves with any change of the stream's meaning that keeps its fields (e.g. a channel repacking).
//   [TAG_CELL_EXT_PROVENANCE] the qwen4exp hybrid-idx stream gained the LLAMA_STATE_IXY_MARK word under rev 1 on purpose
//   (old cache entries must keep their key to be healed or rejected by content, see llama-memory-hybrid-idx.cpp)
#define LLAMA_STATE_ABI_REV 1

// [TAG_CELL_EXT_PROVENANCE] the qwen4exp hybrid-idx provenance mark "IXY1": written in front of the indexer section
//   and, in a PARTIAL_ONLY trunk stream (recurrent only), in front of the recurrent section as the decoy recurrent
//   header {u32 1, u32 0, u32 mark} (an older reader refuses it after a 1-cell reservation), by a build whose indexer
//   x / y are authoritative at save time. In a per-seq data blob (u32 magic, i32 seq id, stream) of a PARTIAL_ONLY
//   trunk checkpoint: the words at bytes 8 / 12 / 16 are 1 / 0 / the mark
#define LLAMA_STATE_IXY_MARK 0x31595849u

// [TAG_CELL_EXT_PROVENANCE] an UNMARKED (pre-fix) qwen4exp state stream or context checkpoint is refused by default -
//   its cells cannot prove that no image (zeroed indexer x / y) shaped its rows. accept = true lets the following
//   restores of ctx load unmarked ones (healed, still refused when they hold an image cell or no intact history) - set
//   it ONLY around a restore whose conversation the caller can prove text-only from its own records (the server: the
//   disk-cache entry's stored token stream has no media chunk), and reset it after. Per context; no effect on marked
//   states or on other memories
LLAMA_API void llama_state_legacy_unmarked_accept(struct llama_context * ctx, bool accept);
LLAMA_API bool llama_state_legacy_unmarked_accepted(const struct llama_context * ctx);

// [TAG_CELL_EXT_PROVENANCE] the only way the server sets the flag: on construction for both contexts (b may be null),
//   cleared again on every exit of the scope - normal return or exception (a bad_alloc in a state reader included)
struct llama_state_legacy_accept_scope {
    llama_context * a;
    llama_context * b;
    llama_state_legacy_accept_scope(llama_context * a, llama_context * b, bool accept) : a(a), b(b) {
        llama_state_legacy_unmarked_accept(a, accept);
        if (b) {
            llama_state_legacy_unmarked_accept(b, accept);
        }
    }
    ~llama_state_legacy_accept_scope() {
        llama_state_legacy_unmarked_accept(a, false);
        if (b) {
            llama_state_legacy_unmarked_accept(b, false);
        }
    }
    llama_state_legacy_accept_scope(const llama_state_legacy_accept_scope &) = delete;
    llama_state_legacy_accept_scope & operator=(const llama_state_legacy_accept_scope &) = delete;
};
LLAMA_API std::string llama_state_seq_descriptor(const struct llama_context * ctx);

// [TAG_MULTISLOT] the state the context-creation line `qsa_history_dense = on|off (reason)` prints (a library INFO
//   line, below the server's default verbosity): -1 = the context's model has no QSA indexer (no such line), else
//   0 = off / 1 = on; reason (optional) receives the same static string
LLAMA_API int32_t llama_qsa_history_dense_info(const struct llama_context * ctx, const char ** reason);
