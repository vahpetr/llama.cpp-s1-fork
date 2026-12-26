#pragma once

#include "llama.h"
#include "llama-ext.h"
#include "llama-cparams.h"
#include "llama-graph.h"
#include "llama-adapter.h"
#include "llama-impl.h"
#include "llama-memory.h"

#include "ggml-cpp.h"
#include "ggml-opt.h"

#include <map>
#include <vector>

struct llama_model;
class llama_batch_allocr;

class llama_io_read_i;
class llama_io_write_i;

// "memory" as in abstract memory for the context
struct llama_memory_i;
struct llama_memory_context_i;
struct llama_qsa_ids_dump; // [TAG_QSA_DUMP_IDS]

// stores copy of the memory in device buffer. used for fast state save/load
struct llama_memory_buffer {
    int n_tensors = 0;
    size_t total_size = 0;

    ggml_backend_buffer_ptr buf;

    ggml_context_ptr ctx;

    std::vector<ggml_tensor *> org;
    std::vector<ggml_tensor *> cpy;
};

using llama_memory_buffers = std::map<ggml_backend_buffer_type_t, llama_memory_buffer>;

struct llama_context {
    // No external buffer or pointer lives across an async decode.
    struct {
        bool armed = false;
        int calls = 0, start = -1, rows = 0;
    } prefix_observation;

    // init scheduler and compute buffers, reserve worst-case graphs
    llama_context(
            const llama_model & model,
                  llama_context_params params,
                  ggml_type type_k_swa,
                  ggml_type type_v_swa);

    ~llama_context();

    // reserve a new backend scheduler (if needed)
    // for example, when:
    //   - changing loras
    //   - changing samplers
    //   - changing attention type
    //   - etc.
    void sched_reserve();

    void synchronize();

    const llama_model   & get_model()   const;
    const llama_cparams & get_cparams() const;

    ggml_backend_sched_t get_sched() const;

    uint32_t n_ctx()     const;
    uint32_t n_ctx_seq() const;
    uint32_t n_batch()   const;
    uint32_t n_ubatch()  const;
    uint32_t n_seq_max() const;

    uint32_t n_threads()       const;
    uint32_t n_threads_batch() const;

    llama_memory_t get_memory() const;

    // return true if the memory was updated
    bool memory_update(bool optimize);

    enum llama_pooling_type pooling_type() const;

    float * get_logits();
    float * get_logits_ith(int32_t i);

    float * get_embeddings();
    float * get_embeddings_ith(int32_t i);
    float * get_embeddings_seq(llama_seq_id seq_id);

    float * get_embeddings_nextn();
    float * get_embeddings_nextn_ith(int32_t i);

    bool enable_mtp_prefill(llama_context & draft);
    void disable_mtp_prefill(llama_context & draft);
    bool has_mtp_prefill(const llama_batch & batch) const;
    int decode_mtp_prefill(llama_context & target, const llama_batch & batch, const float * carry);
    void read_mtp_prefill(int32_t first, int32_t count, float * out);

    bool enable_dflash_rows(llama_context & draft);
    void disable_dflash_rows(llama_context & draft);
    int decode_dflash_rows(llama_context & target, llama_batch batch, int32_t first);

    float * get_embeddings_layer_inp(uint32_t lid);

    llama_token * get_sampled_tokens() const;
    llama_token   get_sampled_token_ith(int32_t idx);

    float * get_sampled_logits_ith(int32_t idx);
    size_t  get_sampled_logits_count(int32_t idx);

    float * get_sampled_probs_ith(int32_t idx);
    size_t  get_sampled_probs_count(int32_t idx);

    const llama_token * get_sampled_candidates_ith(int32_t idx);
    size_t get_sampled_candidates_count(int32_t idx);

    void attach_threadpool(
            ggml_threadpool_t threadpool,
            ggml_threadpool_t threadpool_batch);

    void detach_threadpool();

    void set_n_threads(int32_t n_threads, int32_t n_threads_batch);

    void set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data);
    int32_t decode_guarded(const llama_batch * batch, ggml_backend_submit_guard & guard);

    void set_embeddings (bool value);
    void set_embeddings_nextn(bool value, bool masked);
    void set_embeddings_layer_inp(uint32_t lid, bool enable);
    void set_nextn_layer_offset(int32_t offset);
    void set_causal_attn(bool value);
    void set_warmup(bool value);
    void set_rs_rollback_depth(uint32_t depth);

    void set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales);

    bool adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales);

    bool set_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end);

    // process a single ubatch with a specific graph type
    // if memory_context is provided, it will be applied first to the context's memory
    // ret contains the status of the graph computation
    // returns nullptr only if ret != GGML_STATUS_SUCCESS
    llm_graph_result * process_ubatch(
                const llama_ubatch & ubatch,
                    llm_graph_type   gtype,
            llama_memory_context_i * mctx,
                       ggml_status & ret);

    int encode(const llama_batch & batch_inp);
    int decode(const llama_batch & batch_inp, int32_t dflash_first = -1);

    //
    // state save/load
    //

    size_t state_get_size();
    size_t state_get_data(      uint8_t * dst, size_t size);
    size_t state_set_data(const uint8_t * src, size_t size);

    size_t state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags);

    size_t state_seq_get_data(llama_seq_id seq_id,       uint8_t * dst, size_t size, llama_state_seq_flags flags);
    size_t state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags);

    bool state_load_file(
            const char * filepath,
           llama_token * tokens_out,
                size_t   n_token_capacity,
                size_t * n_token_count_out);

    bool state_save_file(
            const char * filepath,
     const llama_token * tokens,
                size_t   n_token_count);

    size_t state_seq_load_file(
          llama_seq_id   seq_id,
            const char * filepath,
           llama_token * tokens_out,
                size_t   n_token_capacity,
                size_t * n_token_count_out);

    size_t state_seq_save_file(
          llama_seq_id   seq_id,
            const char * filepath,
     const llama_token * tokens,
                size_t   n_token_count);

    // [TAG_DISK_DELTA] the stream of state_seq_save_file / load_file without the file
    size_t state_seq_write_io(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags);
    size_t state_seq_read_io (llama_io_read_i  & io, llama_seq_id seq_id, llama_state_seq_flags flags);

    //
    // perf
    //

    llama_perf_context_data perf_get_data() const;
    void perf_reset();

    llama_memory_breakdown memory_breakdown() const;

    //
    // training
    //

    void opt_init(struct llama_model * model, struct llama_opt_params lopt_params);

    // TODO: more flexible combinations of logical/physical batch size and context size
    void opt_epoch(
            ggml_opt_dataset_t      dataset,
            ggml_opt_result_t       result_train,
            ggml_opt_result_t       result_eval,
            int64_t                 idata_split,
            ggml_opt_epoch_callback callback_train,
            ggml_opt_epoch_callback callback_eval);

    void opt_epoch_iter(
            ggml_opt_dataset_t               dataset,
            ggml_opt_result_t                result,
            const std::vector<llama_token> & tokens,
            const std::vector<llama_token> & labels_sparse,
            llama_batch                    & batch,
            ggml_opt_epoch_callback          callback,
            bool                             train,
            int64_t                          idata_in_loop,
            int64_t                          ndata_in_loop,
            int64_t                          t_loop_start);

private:
    //
    // output
    //

    // Make sure enough space is available for outputs.
    // Returns max number of outputs for which space was reserved.
    uint32_t output_reserve(int32_t n_outputs);

    void output_reorder();

    // map the output row index `i` to batch index
    int64_t output_resolve_row(int32_t i) const;

    // async-copy enabled layer-input tensors (per cparams.output_layer_inp)
    // from backend into host-side embd_layer_inp buffers
    void extract_layer_inputs(const llm_graph_result * res, size_t token_offset, size_t n_tokens);

    //
    // graph
    //

public:
    uint32_t graph_max_nodes(uint32_t n_tokens) const;

    // can reuse the llm_graph_result instance of the context (for example to update a memory module)
    llm_graph_result * get_gf_res_reserve() const;

    // returns the result of ggml_backend_sched_graph_compute_async execution
    ggml_status graph_compute(ggml_cgraph * gf, bool batched, ggml_backend_sched_t s_other = nullptr); // [TAG_GRAPH_CACHE] s_other: CHECK=2 scratch scheduler

    // reserve a graph with a dummy ubatch of the specified size
    ggml_cgraph * graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only = false, size_t * sizes = nullptr);

    bool set_sampler(llama_seq_id seq_id, llama_sampler * sampler);
    llama_sampler * get_sampler(llama_seq_id seq_id) const;

    // [TAG_SPEC_ROUND_TIMING] adds one speculative round to the open kqvis-prof window (llama_kqvis_prof_add_spec_round)
    void kqvis_prof_add_spec_round(int64_t t_draft_us, int64_t t_catchup_us, int64_t t_verify_us, int64_t t_host_us) const;
    void kqvis_prof_add_catchup_pf(int64_t t_catchup_us) const;

private:
    llm_graph_params graph_params(
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype) const;

    llm_graph_cb graph_get_cb() const;

    // disable auto fused ops (Flash Attention, Gated Delta Net) whose op lands on a device
    // that differs from the layer it belongs to (usually due to missing backend support)
    void resolve_fused_ops(const llama_memory_context_i * mctx, uint32_t n_seqs);

    // TODO: read/write lora adapters and cvec
    size_t state_write_data(llama_io_write_i & io);
    size_t state_read_data (llama_io_read_i  & io);

    size_t state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags);

    // [TAG_GDN_REPLAY] commits the deferred gated delta net states of seq_id (-1: all): before a state is written into
    //   snapshots (the live state stays deferred), in place for seq_cp and before a decode without a rollback depth
    void gdn_commit(llama_seq_id seq_id, bool in_place = false, bool hint = false);
    size_t state_seq_read_data (llama_io_read_i  & io, llama_seq_id seq_id, llama_state_seq_flags flags);

    //
    // members
    //

    const llama_model & model;

    llama_cparams cparams;

    uint32_t rs_rollback_depth = 0;

    llama_adapter_cvec_ptr  cvec;
    llama_adapter_loras_ptr loras;

    llama_cross cross; // TODO: tmp for handling cross-attention - need something better probably

    llama_memory_ptr memory;

    // decode output (2-dimensional array: [n_outputs][n_vocab])
    buffer_view<float> logits = {nullptr, 0};

    // embeddings output (2-dimensional array: [n_outputs][n_embd])
    // populated only when pooling_type == LLAMA_POOLING_TYPE_NONE
    buffer_view<float> embd = {nullptr, 0};

    // hidden state required by the nextn layers (2-dimensional array: [n_outputs][n_embd])
    // populated only when cparams.embeddings_nextn is enabled and the model graph
    // sets llm_graph_result::t_h_nextn
    buffer_view<float> embd_nextn = {nullptr, 0};
    // Only the target owns the persistent row buffer. Its first row is the carried hidden state.
    ggml_context_ptr mtp_rows_ctx;
    ggml_backend_buffer_ptr mtp_rows_buf;
    ggml_tensor * mtp_rows = nullptr;
    int32_t mtp_rows_count = 0;
    llama_pos mtp_first_pos = -1;
    std::vector<llama_token> mtp_tokens;
    bool mtp_enabled = false;
    bool mtp_host_valid = false;
    bool mtp_writing = false;
    ggml_tensor * mtp_source = nullptr; // borrowed from the paired target while speculative MTP is enabled
    bool mtp_reading = false;
    llama_pos mtp_read_pos = -1;
    int32_t mtp_read_offset = -1; // active only while building/executing a real draft ubatch

    ggml_context_ptr dflash_rows_ctx;
    ggml_backend_buffer_ptr dflash_rows_buf;
    ggml_tensor * dflash_rows = nullptr;
    ggml_tensor * dflash_source = nullptr; // borrowed from the paired target
    int32_t dflash_valid = 0;

    // host buffers for output layer input embeddings, per layer
    // populated when cparams.output_layer_inp[il] is true
    std::vector<buffer_view<float>> embd_layer_inp;

    struct sampling_info {
        // !samplers.empty() to check if any samplers are active
        std::map<llama_seq_id, llama_sampler *> samplers;

        buffer_view<float>       logits     = {nullptr, 0};
        buffer_view<llama_token> sampled    = {nullptr, 0};
        buffer_view<float>       probs      = {nullptr, 0};
        buffer_view<llama_token> candidates = {nullptr, 0};

        std::vector<uint32_t> logits_count;
        std::vector<uint32_t> probs_count;
        std::vector<uint32_t> candidates_count;

        // optimization
        std::vector<llama_token> token_ids_full_vocab;
    };

    sampling_info sampling;

    // sequence embeddings output (map of [n_embd] vectors)
    // populated only when pooling_type != LLAMA_POOLING_TYPE_NONE
    std::map<llama_seq_id, std::vector<float>> embd_seq;

    // reuse the batch_allocr to avoid unnecessary memory allocations
    std::unique_ptr<llama_batch_allocr> balloc;

    // [TAG_QSA_DUMP_IDS] LLAMA_QSA_DUMP_IDS=1: the eval-callback state; null when the knob is off
    std::shared_ptr<llama_qsa_ids_dump> qsa_ids_dump;

    uint32_t n_outputs = 0; // number of actually-used outputs in the current ubatch or last logical batch

    std::vector<int32_t> output_ids; // map batch token positions to ids of the logits and embd buffers

    struct swap_info {
        uint32_t i0;
        uint32_t i1;
    };

    std::vector<swap_info> output_swaps;

    ggml_backend_sched_ptr sched;

    bool sched_need_reserve = true;

    ggml_backend_t backend_cpu = nullptr;
    std::vector<ggml_backend_ptr> backends;

    // training
    ggml_opt_context_t opt_ctx = nullptr;

    ggml_threadpool_t threadpool       = nullptr;
    ggml_threadpool_t threadpool_batch = nullptr;

    bool guarded_decode = false;
    ggml_abort_callback abort_callback      = nullptr;
    void *              abort_callback_data = nullptr;

    std::vector<std::pair<ggml_backend_t, ggml_backend_set_n_threads_t>> set_n_threads_fns;

    // pointers and buffer types used for the compute buffer of each backend
    std::vector<ggml_backend_t>             backend_ptrs;
    std::vector<ggml_backend_buffer_type_t> backend_buft;
    std::vector<size_t>                     backend_buf_exp_size; // expected buffer sizes

    llm_graph_result_ptr gf_res_prev;
    llm_graph_result_ptr gf_res_reserve;

    // [TAG_GRAPH_CACHE] env LLAMA_GRAPH_CACHE=<K> (default 0 = only gf_res_prev, as before): an LRU of K built and
    // allocated graphs, each with the scheduler state of its allocation (ggml_backend_sched_take/_restore). The
    // scheduler's live state belongs to the one resident entry (snap == nullptr). LLAMA_GRAPH_CACHE_CHECK=1 rebuilds
    // every hit into a scratch result and aborts if its topology differs from the cached graph.
    struct sched_snapshot_deleter {
        void operator()(ggml_backend_sched_snapshot_t s) const { ggml_backend_sched_snapshot_free(s); }
    };
    // the allocation manifest of a cache entry: every compute-buffer tensor of the graph as allocated (CHECK)
    struct graph_cache_alloc_rec {
        const ggml_tensor *   t;
        ggml_backend_buffer_t buf;
        size_t                offs;     // data - base(buf)
        size_t                size;     // ggml_nbytes
        const ggml_tensor *   view_src;
        size_t                view_offs;
    };
    struct graph_cache_entry {
        llm_graph_result_ptr res;
        std::unique_ptr<ggml_backend_sched_snapshot, sched_snapshot_deleter> snap; // nullptr while resident
        bool resident = false;
        uint64_t buffer_gen = 0; // the scheduler's buffer generation at allocation
        std::vector<graph_cache_alloc_rec> manifest; // CHECK only
    };
    int32_t graph_cache_k     = 0;
    std::string graph_cache_inject; // test seam LLAMA_GRAPH_CACHE_CHECK_INJECT=ptr|view|route (first CHECK only)
    int32_t graph_cache_check = 0; // 1 = rebuild + compare plan and manifest, 2 = also execute the fresh plan and compare
    bool    graph_cache_active = false; // the live scheduler state belongs to the cache, not to gf_res_prev
    size_t  graph_cache_max_nodes = 0;
    std::vector<graph_cache_entry> graph_cache; // most recently used first
    llm_graph_result_ptr  graph_cache_check_res;
    ggml_backend_sched_ptr graph_cache_check_sched;
    ggml_backend_sched_t   graph_cache_check_owner = nullptr; // the main scheduler the scratch one was made for
    size_t                 graph_cache_check_nodes = 0;       // and its node budget
    struct graph_cache_stats {
        int64_t hit = 0, miss = 0, check = 0, inval = 0, evict = 0, clear = 0, check2 = 0, check_sched = 0, park_fail = 0, bypass = 0, check2_state_only = 0;
    };
    graph_cache_stats graph_cache_tot;

    // drop every cached graph (the scheduler is about to be reset, reserved or replaced)
    void graph_cache_clear();
    // CHECK: the allocation manifest of the resident entry's graph / its validation on a hit (abort on mismatch)
    void graph_cache_manifest_take(graph_cache_entry & e);
    void graph_cache_manifest_check(const graph_cache_entry & e);
    // CHECK=2: before the cached graph runs, execute a fresh plan of the same ubatch on the scratch scheduler and
    // record its outputs and the persistent bytes it writes, then restore those bytes; after the cached graph ran,
    // compare (abort on mismatch)
    struct graph_cache_exec_rec {
        std::vector<std::pair<const ggml_tensor *, std::vector<uint8_t>>> outputs; // cached-graph tensor -> fresh bytes
        std::vector<std::pair<const ggml_tensor *, std::vector<uint8_t>>> state;   // persistent tensors written
    };
    graph_cache_exec_rec graph_cache_exec;
    uint32_t graph_cache_exec_n_tokens = 0;
    void graph_cache_check_exec_pre(llm_graph_result * res, const llama_ubatch & ubatch, llm_graph_type gtype, llama_memory_context_i * mctx);
    void graph_cache_check_exec_post(llm_graph_result * res);
    // the cache path of process_ubatch: a reused or newly built and allocated graph, nullptr on failure
    llm_graph_result * graph_cache_get(const llama_ubatch & ubatch, llm_graph_type gtype, llama_memory_context_i * mctx, ggml_status & ret, bool & reused);

    // host buffer for the model output (logits and embeddings)
    ggml_backend_buffer_ptr buf_output;

    // keep copies of the per-sequence memory on the device
    std::map<llama_seq_id, llama_memory_buffers> mem_storage;

    bool has_evaluated_once = false;

    // env: LLAMA_GRAPH_REUSE_DISABLE
    bool graph_reuse_disable = false;

    // perf
    mutable int64_t t_start_us  = 0;
    mutable int64_t t_load_us   = 0;
    mutable int64_t t_p_eval_us = 0;
    mutable int64_t t_eval_us   = 0;

    mutable int64_t t_compute_start_us = 0;
    mutable int64_t n_queued_tokens    = 0;

    mutable int32_t n_p_eval = 0; // number of tokens in eval calls for the prompt (with batch size > 1)
    mutable int32_t n_eval   = 0; // number of eval calls

    mutable int32_t n_reused = 0; // number of times the previous graph was reused

    // env: GGML_SCHED_PROFILE=1 - host-side timing of the last ubatch. process_ubatch() fills it,
    // decode()/encode() print it once the output copies are queued. Never touched when the env is off.
    struct {
        int64_t t_start_us   = 0;
        int64_t t_build_us   = 0;
        int64_t t_alloc_us   = 0;
        int64_t t_inputs_us  = 0;
        int64_t t_compute_us = 0;
        int64_t n_kv         = -1;
        bool    reused       = false;
    } sched_prof;

    void sched_prof_print_ubatch(const char * ctx_name, uint32_t n_tokens, int64_t t_outputs_start_us) const;

    // [TAG_KQVIS_PROF] LLAMA_KQ_VIS_PROF=1 (diagnostic probe): the open window of this context - at most 64 graphs of one
    // class (dec: n_tokens < 64, pp: >= 64) and one fill mode, closed by the next graph that does not fit (full, other
    // class/mode, or an idle gap > 1.5 s of every context since it started) and printed as one "kqvis-prof:" WARN line.
    // Never touched when the env is off.
    struct kqvis_prof_window {
        int32_t  graphs = 0;
        int32_t  reused = 0;
        int32_t  gc_hit = 0, gc_miss = 0, gc_check = 0, gc_inval = 0; // [TAG_GRAPH_CACHE]
        int32_t  cls    = -1; // 0 = dec, 1 = pp
        int32_t  mode   = -1; // bit 0 = mask fill, bit 1 = metadata fill (0 = none)
        uint64_t epoch  = 0;  // the global idle epoch at the first graph
        int64_t  tokens = 0;
        int64_t  n_kv_min = 0, n_kv_max = 0, n_kv_sum = 0;
        int64_t  build_us = 0, inputs_us = 0, fill_us = 0;
        int64_t  in_wait_us = 0, in_copy_us = 0, kq_copy_us = 0, kq_bytes = 0;
        int64_t  compute_us = 0, sync_us = 0, n_sync = 0;
        int64_t  t0_ms = 0, t1_ms = 0; // unix ms: start of the first graph, end of the last graph or sync
        // [TAG_QSA_CENSUS_INC] the QSA store plans of the window (deltas of llama_qsa_pooled_store::stats)
        int64_t  plan_us = 0, n_plan = 0, n_plan_inc = 0, n_cen_inc = 0, n_cen_full = 0;
        int64_t  n_cen_fb[5] = {};
        int64_t  qin_us = 0, mir_bytes = 0, mir_runs = 0, mir_full = 0; // [TAG_QSA_INPUTS_INC]
        int64_t  vmir_bytes = 0, n_vmir = 0, n_vmir_full = 0;           // [TAG_KQ_VIS_MIRROR]
        // [TAG_SPEC_ROUND_TIMING] speculative rounds reported by the server (llama_kqvis_prof_add_spec_round)
        int64_t  n_round = 0, t_draft_us = 0, t_catchup_us = 0, t_verify_us = 0, t_host_us = 0;
        int64_t  t_catchup_pf_us = 0; // the catch-up of passes without a drafting slot (prompt processing)
    };
    mutable kqvis_prof_window kqvis_win;
    mutable int64_t           kqvis_n_win = 0;

    void kqvis_prof_flush(const char * reason) const;
};
