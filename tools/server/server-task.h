#pragma once

#include "common.h"
#include "llama.h"

#include <atomic>
#include <string>
#include <unordered_set>
#include <list>
#include <map>

// TODO: prevent including the whole server-common.h as we only use server_tokens
#include "server-common.h"
#include "server-cache-align.h" // [TAG_CACHE_ALIGN]


enum server_task_type {
    SERVER_TASK_TYPE_COMPLETION,
    SERVER_TASK_TYPE_EMBEDDING,
    SERVER_TASK_TYPE_RERANK,
    SERVER_TASK_TYPE_INFILL,
    SERVER_TASK_TYPE_CANCEL,
    SERVER_TASK_TYPE_CONTROL,
    SERVER_TASK_TYPE_NEXT_RESPONSE,
    SERVER_TASK_TYPE_METRICS,
    SERVER_TASK_TYPE_SLOT_GET,
    SERVER_TASK_TYPE_SLOT_SAVE,
    SERVER_TASK_TYPE_SLOT_RESTORE,
    SERVER_TASK_TYPE_SLOT_ERASE,
    SERVER_TASK_TYPE_GET_LORA,
    SERVER_TASK_TYPE_SET_LORA,
};

// TODO: change this to more generic "response_format" to replace the "format_response_*" in server-common
enum task_response_type {
    TASK_RESPONSE_TYPE_NONE, // llama.cpp native format
    TASK_RESPONSE_TYPE_OAI_CHAT,
    TASK_RESPONSE_TYPE_OAI_CMPL,
    TASK_RESPONSE_TYPE_OAI_RESP,
    TASK_RESPONSE_TYPE_OAI_ASR, // transcriptions API
    TASK_RESPONSE_TYPE_OAI_EMBD,
    TASK_RESPONSE_TYPE_ANTHROPIC,
};

enum stop_type {
    STOP_TYPE_NONE,
    STOP_TYPE_EOS,
    STOP_TYPE_WORD,
    STOP_TYPE_LIMIT,
    STOP_TYPE_THINK_REENTER, // [TAG_DRIFT_GUARD] the content phase generated the think-close special token again (not emitted)
};

struct task_params {
    bool stream          = false;
    bool include_usage   = false;
    bool cache_prompt    = true; // remember the prompt to avoid reprocessing all prompt
    // [TAG_CACHE_PIN] (SC1) `cache_pin: {"tokens": N}`: keep a recurrent checkpoint at the first N prompt tokens in the disk
    //   cache as this conversation's pin (-1 = none)
    int64_t cache_pin_tokens = -1;
    bool return_tokens   = false;
    bool return_progress = false;

    int32_t sse_ping_interval = 30; // seconds between SSE comment pings while the stream stays silent, -1 disables

    int32_t n_keep    =  0; // number of tokens to keep from initial prompt
    int32_t n_discard =  0; // number of tokens after n_keep that may be discarded when shifting context, 0 defaults to half
    int32_t n_predict = -1; // new tokens to predict
    int32_t n_indent  =  0; // minimum line indentation for the generated text in number of whitespace characters
    int32_t n_cmpl    =  1; // number of completions to generate from this prompt

    int32_t n_cache_reuse = 0; // min chunk size to attempt reusing from the cache via KV shifting (0 = disabled)

    int64_t t_max_prompt_ms  = -1; // TODO: implement
    int64_t t_max_predict_ms = -1; // if positive, limit the generation phase to this time limit

    std::map<int, float> lora; // mapping adapter ID -> scale

    std::vector<std::string> antiprompt;
    std::vector<std::string> response_fields;

    bool timings_per_token   = false;
    bool post_sampling_probs = false;
    bool drift_guard         = false; // [TAG_DRIFT_GUARD] stop at a duplicate reasoning close in the content phase (default: --drift-guard != off)

    struct common_params_sampling sampling;
    struct common_params_speculative speculative;

    // response formatting
    bool               verbose  = false;
    task_response_type res_type = TASK_RESPONSE_TYPE_NONE;
    std::string        oaicompat_model;
    std::string        oaicompat_cmpl_id;

    // realtime control (SERVER_TASK_TYPE_CONTROL)
    std::string        control_action;
    std::string        control_cmpl_id;
    // One-time owner proofs, never serialized by task_params::to_json.
    std::string        tool_ticket;
    std::string        tool_confirm;

    // per-request parameters for chat parsing
    common_chat_parser_params chat_parser_params;

    // message spans for checkpointing
    common_chat_msg_spans message_spans;

    // [TAG_CACHE_ALIGN] provenance: true only when the server tokenized this prompt from text (a string /
    //   prompt_string subprompt, the chat rendering); caller-chosen ids (numeric / mixed arrays) stay false and are
    //   never re-aligned. Copied to child tasks with the params. message_delimiters = the tokenized delimiters the
    //   spans came from (the span identity check of a splice)
    bool cache_align_from_text = false;
    common_chat_msg_delimiters message_delimiters;
    // [TAG_CACHE_ALIGN] (review r1 6) eligibility decided once on the HTTP thread (knob, text provenance, completion,
    //   cache_prompt, n_cmpl <= 1); the matcher is then built from the task in O(1)
    bool cache_align_active = false;

    // Embeddings
    int32_t embd_normalize = 2; // (-1=none, 0=max absolute int16, 1=taxicab, 2=Euclidean/L2, >2=p-norm)

    json format_logit_bias(const std::vector<llama_logit_bias> & logit_bias) const;
    json to_json(bool only_metrics = false) const;
};

// struct for tracking the state of a task (e.g., for streaming)
struct task_result_state {
    // tracking diffs for partial tool calls
    std::vector<common_chat_msg_diff> diffs;
    common_chat_parser_params chat_parser_params;
    common_chat_msg chat_msg;
    std::string generated_text; // append new chunks of generated text here
    std::vector<std::string> generated_tool_call_ids;
    std::unordered_set<size_t> sent_tool_call_names;

    // for OpenAI Responses and Anthropic streaming API:
    // track output item / content block state across chunks
    bool thinking_block_started = false;
    bool text_block_started = false;

    // for OpenAI Responses streaming API
    bool oai_resp_created = false;
    const std::string oai_resp_id;
    const std::string oai_resp_reasoning_id;
    const std::string oai_resp_message_id;
    std::string oai_resp_fc_id; // function call ID for current args delta

    task_result_state(const common_chat_parser_params & chat_parser_params);

    // parse partial tool calls and update the internal state
    common_chat_msg update_chat_msg(
        const std::string & text_added,
        bool is_partial,
        std::vector<common_chat_msg_diff> & diffs,
        bool filter_tool_calls = false);
};

struct server_task {
    int id = -1; // to be filled by server_queue

    // TODO @ngxson : remove this field and implement a mapping task_id -> idx in the response_reader
    size_t index = 0; // used when there are multiple prompts (batch request)

    // used by SERVER_TASK_TYPE_CANCEL
    int id_target = -1;
    int id_slot   = -1;
    // Control disconnects are detected by the HTTP reader. The compute
    // thread never accesses the HTTP request or its socket.
    std::shared_ptr<std::atomic_bool> tool_cancel;

    // used by parallel sampling (multiple completions from same prompt)
    int id_parent  = -1;
    // temporary store of child tasks for scheduling
    // note: accessing to elements is invalid after the task is moved to server_slot
    std::vector<server_task> child_tasks;

    // used by SERVER_TASK_TYPE_INFERENCE
    task_params   params;
    server_tokens tokens;

    // only used by CLI, this allow tokenizing CLI inputs on server side
    // we need this because mtmd_context and vocab are not accessible outside of server_context
    bool                    cli = false;
    std::string             cli_prompt;
    std::vector<raw_buffer> cli_files;

    server_task_type type;

    // used by SERVER_TASK_TYPE_SLOT_SAVE, SERVER_TASK_TYPE_SLOT_RESTORE, SERVER_TASK_TYPE_SLOT_ERASE
    struct slot_action {
        int id_slot;
        int expected_tokens = 0; // positive only for restore_if_empty
        std::string filename;
        std::string filepath;
    };
    slot_action slot_action;

    // used by SERVER_TASK_TYPE_METRICS
    bool metrics_reset_bucket = false;

    // used by SERVER_TASK_TYPE_SET_LORA
    std::map<int, float> set_lora; // mapping adapter ID -> scale

    server_task() = default;

    server_task(server_task_type type) : type(type) {}

    int32_t n_tokens() const {
        return tokens.size();
    }

    // [TAG_CACHE_ALIGN] (review r1 3) a byte-aligned splice changes tokens.size() by delta; what the client is told
    //   (usage prompt_tokens, progress, errors) stays in its own coordinates: |N| and positions mapped back
    int32_t align_n_request = -1; // |N| when spliced, else -1
    int32_t align_n_lcp     = 0;
    int32_t align_n_c       = 0;
    int32_t align_delta     = 0;

    int32_t n_tokens_request() const {
        return align_n_request >= 0 ? align_n_request : n_tokens();
    }

    // an S position (n_past, processed count) in request coordinates
    int32_t to_request_pos(int32_t pos) const {
        if (align_n_request < 0) {
            return pos;
        }
        return pos >= align_n_c ? pos - align_delta : std::min(pos, align_n_lcp);
    }

    bool need_embd() const {
        switch (type) {
            case SERVER_TASK_TYPE_EMBEDDING:
            case SERVER_TASK_TYPE_RERANK:
                return true;
            default:
                return false;
        }
    }

    bool need_logits() const {
        switch (type) {
            case SERVER_TASK_TYPE_COMPLETION:
            case SERVER_TASK_TYPE_INFILL:
                return true;
            default:
                return false;
        }
    }

    bool need_sampling() const {
        switch (type) {
            case SERVER_TASK_TYPE_COMPLETION:
            case SERVER_TASK_TYPE_INFILL:
                return true;
            default:
                return false;
        }
    }

    // utility function
    static std::unordered_set<int> get_list_id(const std::vector<server_task> & tasks) {
        std::unordered_set<int> ids(tasks.size());
        for (size_t i = 0; i < tasks.size(); i++) {
            ids.insert(tasks[i].id);
            for (auto & child : tasks[i].child_tasks) {
                ids.insert(child.id);
            }
        }
        return ids;
    }

    void add_child(int id_parent, int id_child) {
        server_task copy;

        copy.id        = id_child;
        copy.id_parent = id_parent;
        copy.params    = params;
        copy.type      = type;
        copy.tokens    = tokens.clone();
        copy.id_slot   = -1; // child tasks cannot specify slot

        // use different sampling seed for each child
        // note: https://github.com/ggml-org/llama.cpp/pull/18700#discussion_r2675115723
        if (copy.params.sampling.seed != LLAMA_DEFAULT_SEED) {
            copy.params.sampling.seed += (uint32_t)child_tasks.size() + 1;
        }

        child_tasks.push_back(std::move(copy));
    }

    // the task will be moved into queue, then onto slots
    // however, the state must be kept by caller (e.g., HTTP thread)
    task_result_state create_state() const {
        return task_result_state(params.chat_parser_params);
    }

    bool is_parent() const {
        return child_tasks.size() > 0;
    }

    bool is_child() const {
        return id_parent != -1;
    }

    // embedding and rerank tasks always process their whole prompt, their state is never reused
    bool is_stateless() const {
        return type == SERVER_TASK_TYPE_EMBEDDING || type == SERVER_TASK_TYPE_RERANK;
    }
};

struct result_prompt_progress {
    int32_t total = 0;
    int32_t cache = 0;
    int32_t processed = 0;
    int64_t time_ms = 0;

    json to_json() const;
};

struct server_task_result {
    int id           = -1;
    int id_slot      = -1;

    // TODO @ngxson : remove this field and implement a mapping task_id -> idx in the response_reader
    size_t index = 0; // to be used for batched tasks

    virtual bool is_error() {
        // only used by server_task_result_error
        return false;
    }
    virtual bool is_stop() {
        // only used by server_task_result_cmpl_*
        return true;
    }
    virtual void update(task_result_state &) {
        // only used by server_task_result_cmpl_*
    }
    virtual json to_json() = 0;
    virtual ~server_task_result() = default;
    virtual server_task_result * clone() const {
        GGML_ABORT("not implemented for this task type");
    }
};

// using shared_ptr for polymorphism of server_task_result
using server_task_result_ptr = std::unique_ptr<server_task_result>;

struct completion_token_output {
    llama_token tok;
    float prob;
    std::string text_to_send;
    struct prob_info {
        llama_token tok;
        std::string txt;
        float prob;
    };
    std::vector<prob_info> probs;

    json to_json(bool post_sampling_probs) const;

    static json probs_vector_to_json(const std::vector<completion_token_output> & probs, bool post_sampling_probs);

    static float logarithm(float x);

    static std::vector<unsigned char> str_to_bytes(const std::string & str);

};

struct server_task_result_cmpl_final : server_task_result {
    std::string content;
    llama_tokens tokens;

    bool stream;
    bool include_usage;
    server_slot_stats stats;
    std::string prompt;

    bool truncated;
    int32_t n_decoded;
    int32_t n_prompt_tokens;
    int32_t n_prompt_tokens_cache;
    int32_t n_tokens_cached;
    bool has_new_line;
    std::string stopping_word;
    stop_type stop = STOP_TYPE_NONE;

    bool post_sampling_probs;
    std::vector<completion_token_output> probs_output;
    std::vector<std::string>  response_fields;

    task_params generation_params;

    // response formatting
    bool               verbose  = false;
    task_response_type res_type = TASK_RESPONSE_TYPE_NONE;
    std::string        oaicompat_model;
    std::string        oaicompat_cmpl_id;
    common_chat_msg    oaicompat_msg; // to be populated by update()

    std::vector<common_chat_msg_diff> oaicompat_msg_diffs; // to be populated by update()
    bool is_updated = false;

    // for OpenAI Responses API
    std::string oai_resp_id;
    std::string oai_resp_reasoning_id;
    std::string oai_resp_message_id;

    virtual bool is_stop() override {
        return true; // in stream mode, final responses are considered stop
    }

    virtual json to_json() override;

    virtual void update(task_result_state & state) override {
        is_updated = true;
        oaicompat_msg = state.update_chat_msg(content, false, oaicompat_msg_diffs);

        oai_resp_id = state.oai_resp_id;
        oai_resp_reasoning_id = state.oai_resp_reasoning_id;
        oai_resp_message_id = state.oai_resp_message_id;
    }

    json to_json_non_oaicompat();

    json usage_json_oaicompat();

    json to_json_oaicompat();

    json to_json_oaicompat_chat();

    json to_json_oaicompat_chat_stream();

    json to_json_oaicompat_resp();

    json to_json_oaicompat_resp_stream();

    json to_json_oaicompat_asr();

    json to_json_anthropic();

    json to_json_anthropic_stream();
};

struct server_task_result_cmpl_partial : server_task_result {
    std::string  content;
    llama_tokens tokens;

    int32_t n_decoded;
    int32_t n_prompt_tokens;
    int32_t n_prompt_tokens_cache;

    bool post_sampling_probs;
    bool is_progress = false;
    bool is_begin = false; // whether to send 200 status to HTTP client (begin of SSE stream)
                           // ref: https://github.com/ggml-org/llama.cpp/pull/23884
    completion_token_output prob_output;
    server_slot_stats stats;
    result_prompt_progress progress;

    // response formatting
    bool               verbose  = false;
    task_response_type res_type = TASK_RESPONSE_TYPE_NONE;
    std::string        oaicompat_model;
    std::string        oaicompat_cmpl_id;
    std::vector<common_chat_msg_diff> oaicompat_msg_diffs; // to be populated by update()
    bool is_updated = false;

    // Streaming state copied from task_result_state for this chunk
    bool thinking_block_started = false;
    bool text_block_started     = false;

    // for OpenAI Responses API
    bool oai_resp_created = false;
    std::string oai_resp_id;
    std::string oai_resp_reasoning_id;
    std::string oai_resp_message_id;
    std::string oai_resp_fc_id;

    // for Anthropic API: track if any reasoning content has been generated
    bool anthropic_has_reasoning = false;

    virtual bool is_stop() override {
        return false; // in stream mode, partial responses are not considered stop
    }

    virtual void update(task_result_state & state) override;

    virtual json to_json() override;

    json to_json_non_oaicompat();

    json to_json_oaicompat();

    json to_json_oaicompat_chat();

    json to_json_oaicompat_resp();

    json to_json_oaicompat_asr();

    json to_json_anthropic();
};

struct server_task_result_embd : server_task_result {
    std::vector<std::vector<float>> embedding;

    int32_t n_tokens;

    // response formatting
    task_response_type res_type = TASK_RESPONSE_TYPE_NONE;

    virtual json to_json() override;

    json to_json_non_oaicompat();

    json to_json_oaicompat();
};

struct server_task_result_rerank : server_task_result {
    float score = -1e6;

    int32_t n_tokens;

    virtual json to_json() override;
};

struct server_task_result_error : server_task_result {
    error_type err_type = ERROR_TYPE_SERVER;
    std::string err_msg;
    json memory_details; // immutable snapshot from the failing operation

    // for ERROR_TYPE_EXCEED_CONTEXT_SIZE
    int32_t n_prompt_tokens = 0;
    int32_t n_ctx           = 0;

    virtual bool is_error() override {
        return true;
    }

    virtual json to_json() override;
};

// used by /metrics API
struct server_task_result_metrics : server_task_result {
    // these are immediate stats, not accumulated (server_metrics is cumulative)
    int n_processing_slots = 0;
    int n_tasks_deferred = 0;

    server_metrics metrics;

    virtual json to_json() override;

    struct metric_item {
        std::string name;
        std::string description;
        double value; // prometheus values are always float64
    };
    std::string to_metrics();
};

// used by /slots API
struct server_task_result_slots : server_task_result {
    int n_idle_slots = 0;

    // while we can also use std::vector<server_slot> this requires copying the slot object which can be quite messy
    // therefore, we use json to temporarily store the slot.to_json() result
    json slots_data = json::array();

    virtual json to_json() override;
};

struct server_task_result_slot_save_load : server_task_result {
    std::string filename;
    bool is_save; // true = save, false = load

    size_t n_tokens;
    size_t n_bytes;
    double t_ms;

    virtual json to_json() override;
};

struct server_task_result_slot_erase : server_task_result {
    size_t n_erased;

    virtual json to_json() override;
};

struct server_task_result_control : server_task_result {
    bool        success = false;
    std::string message; // optional detail when success is false

    virtual json to_json() override {
        json out = json { { "success", success } };
        if (!message.empty()) {
            out["message"] = message;
        }
        return out;
    }
};

struct server_task_result_get_lora : server_task_result {
    struct lora {
        common_adapter_lora_info info;
        std::string  alora_invocation_string;
        llama_tokens alora_invocation_tokens;
    };
    std::vector<lora> loras;

    virtual json to_json() override;
};

struct server_task_result_apply_lora : server_task_result {
    virtual json to_json() override;
};

// [TAG_DEEP_CKPT] a recurrent-state checkpoint that left the in-RAM list and lives in the disk cache's
// content-addressed checkpoint store (server_disk_cache), referenced by the conversation that owns it
struct server_deep_ref {
    int64_t     n_tokens = 0;
    std::string key;            // server_tokens::prefix_keys of [0, n_tokens)
    uint8_t     kind     = 0;   // DEEP_KIND_*

    static constexpr uint8_t DEEP_KIND_DEPTH  = 0; // kept by the depth schedule
    static constexpr uint8_t DEEP_KIND_ANCHOR = 1; // first checkpoint of the conversation (system prompt + tools)
    static constexpr uint8_t DEEP_KIND_BRANCH = 2; // a point a branch was taken from
    // [TAG_SEMANTIC_CKPT] (SC1) a checkpoint at a message boundary (a user turn start, the end of the system prompt or of
    //   a tool result): the newest --cache-disk-ckpt-semantic of them are kept, older ones fall back to the depth rule
    static constexpr uint8_t DEEP_KIND_SEMANTIC = 3;
    // [TAG_CACHE_PIN] (SC1) the prefix a request pinned (`cache_pin`): never thinned, one per conversation (a newer pin
    //   demotes the older one to a depth candidate); it lives as long as the conversation's entry - quota / TTL eviction
    //   of the entry lets deep_gc() collect it like any other checkpoint
    static constexpr uint8_t DEEP_KIND_PIN = 4;

    // which ref survives at one position: pin > branch > anchor (as before) > semantic > depth (an older build orders by
    //   value and keeps every kind but depth / branch, so a semantic / pin ref written here stays kept there: a rollback
    //   reads it)
    static int rank(uint8_t kind) {
        switch (kind) {
            case DEEP_KIND_PIN:      return 4;
            case DEEP_KIND_BRANCH:   return 3;
            case DEEP_KIND_ANCHOR:   return 2;
            case DEEP_KIND_SEMANTIC: return 1;
            default:                 return 0;
        }
    }
    static const char * name(uint8_t kind) {
        switch (kind) {
            case DEEP_KIND_PIN:      return "pin";
            case DEEP_KIND_ANCHOR:   return "anchor";
            case DEEP_KIND_BRANCH:   return "branch";
            case DEEP_KIND_SEMANTIC: return "semantic";
            default:                 return "depth";
        }
    }
};

// [TAG_SLOT_FILE_CKPT_NO_DEEP] the origin mark (common_prompt_checkpoint::id_task) of a checkpoint read from a /slots
//   file (U5, 0257): such a checkpoint is used from RAM only - never a deep checkpoint, a pin or a disk entry's .aux
static constexpr int SERVER_SLOT_FILE_CKPT_ID_TASK = -2;

struct server_prompt {
    server_tokens tokens;

    std::list<common_prompt_checkpoint> checkpoints;

    std::vector<server_deep_ref> deep; // ascending n_tokens, all <= tokens.size()

    // [TAG_NONCANONICAL] the retained KV was computed with tokens that are no longer in `tokens` (context shift,
    //   n_cache_reuse shift): it is not the state of this token prefix, so it is never published (disk save, deep_put)
    bool noncanonical = false;

    // [TAG_TURN_BOUNDARY] token positions of the user-message starts of this prompt (from the task's message_spans),
    //   ascending; positions >= tokens.size() are stale (a trimmed prompt) and ignored by users_beyond(). Empty =
    //   unknown (raw /completion, a legacy snapshot, a v5 disk entry): the late-branch save rule is then inactive
    std::vector<int32_t> user_starts;

    // [TAG_PARTIAL_PROMPT] the draft side is incomplete (a legacy /slots restore brings the target state only: the
    //   draft KV restarts empty and is not rebuilt for the restored prefix); never published (disk save, deep_put)
    //   until a full recompute (n_past = 0) clears it
    bool partial = false;

    // [TAG_DRAFT_PARTIAL] the TARGET state is canonical, only the draft history lacks the rows [0, draft_gap) (an adopted
    //   target-only disk load, or an entry saved with draft_cover < n_tokens): prefix reuse, disk saves and deep
    //   checkpoints are allowed; a save records draft_cover = draft_cover_rows(). The rows appended after the load are
    //   computed by the target and caught up by the draft (decode / catch-up path), so the draft holds [draft_gap, n);
    //   a trim below draft_gap lowers it, a full recompute (n_past = 0) clears it. Distinct from `partial` (series C:
    //   the legacy /slots restore, never published)
    int32_t draft_gap = 0;

    bool draft_partial() const {
        return draft_gap > 0;
    }

    // the number of prompt rows present in the draft history
    int64_t draft_cover_rows() const {
        return std::max<int64_t>(0, (int64_t) tokens.size() - draft_gap);
    }

    // a trim of the prompt to n tokens: the draft gap cannot exceed the kept prefix
    void draft_trim(int64_t n) {
        draft_gap = (int32_t) std::max<int64_t>(0, std::min<int64_t>(draft_gap, n));
    }

    // [TAG_DISK_ADOPT] (Hermes gate Minor 2) the adopt source this state was loaded from, stamped as adopted_from on
    //   its next disk save; it lives with the prompt, so every clear / erase / invalidation / full reset drops it
    std::string adopted_from;

    // [TAG_EOS_SAVE] the generation that left these tokens finished on its own: stopped on an EOG token or a stop word
    //   (set by release(), before reset() clears the slot's stop status; a cancel, a limit and a pre-encode with
    //   n_predict 0 are not finished). last_reply_start = where that reply's generated tokens begin (the task's prompt
    //   size, i.e. after the generation prompt's <think>). A request diverging inside that reply (a pre-encode or a
    //   next turn whose reasoning boundary re-renders differently) makes the outgoing save rule fire on the lost tail
    bool    last_stop_finished = false;
    int32_t last_reply_start   = -1;

    // [TAG_MUSE_SWA_APPEND] Proof of a completed, contiguous live generation.
    // Never copied to a checkpoint, file or clone. Slot restore calls clear().
    int32_t swa_live_n = 0;

    void mark_swa_live(bool completed, int32_t cached) {
        const bool continuous = cached == 0 || (swa_live_n > 0 && cached == swa_live_n);
        swa_live_n = completed && continuous && !partial && !draft_partial() && !noncanonical &&
                     adopted_from.empty() && !tokens.has_media() ? n_tokens() : 0;
    }

    // prefix is the exact token LCP (no reuse shifts). Rewinding either
    // sequence, even by one token for prompt logits, takes the normal path.
    bool can_append_swa(const server_tokens & input, int32_t prefix, int32_t window, llama_pos next,
                        llama_pos tgt_min, llama_pos tgt_max, llama_pos dft_min, llama_pos dft_max) const {
        return prefix > 0 && prefix <= window && prefix == swa_live_n && prefix == n_tokens() &&
               (size_t) prefix < input.size() && next == prefix &&
               tgt_min == 0 && dft_min == 0 && tgt_max == next - 1 && dft_max == next - 1 &&
               !partial && !draft_partial() && !noncanonical && adopted_from.empty() &&
               !tokens.has_media() && !input.has_media();
    }

    void clear() {
        tokens.clear();
        checkpoints.clear();
        deep.clear();
        noncanonical = false;
        user_starts.clear();
        partial = false;
        draft_gap = 0;
        adopted_from.clear();
        last_stop_finished = false;
        last_reply_start   = -1;
        swa_live_n = 0;
    }

    // [TAG_TURN_BOUNDARY] a user message of this prompt starts at or after pos: a whole later turn lies there
    bool user_start_from(int32_t pos) const {
        for (const int32_t p : user_starts) {
            if (p >= pos && p < (int32_t) tokens.size()) {
                return true;
            }
        }
        return false;
    }

    int n_tokens() const {
        return tokens.size();
    }

    server_prompt clone() const {
        return server_prompt {
            tokens.clone(),
            checkpoints,
            deep,
            noncanonical,
            user_starts,
            partial,
            draft_gap,
            adopted_from,
            last_stop_finished,
            last_reply_start,
            0, // swa_live_n is local to the original slot
        };
    }
};

struct server_prompt_data {
    std::vector<uint8_t> main;
    std::vector<uint8_t> drft;
    std::vector<uint8_t> spec; // [TAG_CACHE_COMPAT2] the speculative carry (common_speculative_get_state) at save

    size_t size() const {
        return main.size() + drft.size() + spec.size();
    }
};

struct server_prompt_cache_state {
    server_prompt prompt;
    server_prompt_data data;
    std::string desc; // [TAG_CACHE_COMPAT2] the state descriptor hash of the contexts that wrote it

    size_t size() const {
        size_t res = data.size();

        for (const auto & ckpt : prompt.checkpoints) {
            res += ckpt.size();
        }

        return res;
    }
};

struct server_prompt_cache {
    server_prompt_cache(int32_t limit_size_mib, size_t limit_tokens) {
        this->limit_size   = 1024ull*1024ull*(limit_size_mib < 0 ? 0 : limit_size_mib);
        this->limit_tokens = limit_tokens;
    }

    std::list<server_prompt_cache_state> states;

    // in bytes, 0 = no limit
    size_t limit_size = 0;

    // in tokens, 0 = no limit
    size_t limit_tokens = 0;

    size_t size() const;

    size_t n_tokens() const;

    // desc: the state descriptor hash of the saving contexts (server_cache_state_desc); load() only swaps in a state
    //   whose desc equals the loading contexts' (a cheap guard, astra compat2 r2)
    server_prompt_cache_state * alloc(const server_prompt & prompt, size_t state_size_main, size_t state_size_drft,
                                      const std::string & desc = "");

    // swapped_spec: when a cached state was swapped in, set to its saved speculative carry and *swapped = true (the
    //   caller restores the carry or resets the draft side)
    bool load(server_prompt & prompt, const server_tokens & tokens_new, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot,
              const std::string & desc = "", std::vector<uint8_t> * swapped_spec = nullptr, bool * swapped = nullptr,
              const server_cache_matcher * matcher = nullptr /* [TAG_CACHE_ALIGN] */);

    void update();
};

// used exclusively by router mode
struct server_task_result_router : server_task_result {
    json data;
    virtual json to_json() override { return data; }
    virtual server_task_result * clone() const override {
        return new server_task_result_router(*this);
    }
};
