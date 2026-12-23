#pragma once
#include "server-task.h"
#include "server-cache-align.h"
#include "../../src/llama-ext.h"
#include "../../src/llama-memory-transaction.h"
#include "speculative.h"

#include <algorithm>
#include <set>
#include <string>

// [TAG_TOOL_PREFILL] One native non-final ubatch. There must be enough
// confirmed data to exclude both normal prompt-end checkpoint splits.
namespace server_tool_prefill {
constexpr size_t rows = 512;
constexpr size_t lookahead = rows + 4;
constexpr size_t max_extra = 32768;

inline bool ticket(const std::string & s) {
    return s.size() == 32 && s.find_first_not_of("0123456789abcdef") == std::string::npos;
}

inline bool extends(const server_tokens & prev, const server_tokens & input, size_t capacity) {
    const size_t n = prev.size();
    return n > 2048 && input.size() < capacity && input.size() > n + rows + lookahead &&
           !prev.has_media() && !input.has_media() && prev.get_common_prefix(input) == n;
}

// Q38 trial only. Reject a second page, a partial batch or the two normal
// prompt-end splits. Check the actual post-alignment batch again at consumption.
constexpr int pp = llama_tool_delta_limits::batch_rows;

// [TAG_TOOL_PREFILL_CAPS] Describe a loaded implementation, never a promise
// to accept an individual hint. A requested but unavailable guard cannot run
// the trial, so it must not be advertised as an unguarded implementation.
template<class Layout, class Guard>
json delta_capability(bool enabled, bool cancel, uint32_t interval, Layout layout, Guard guard) {
    if (!enabled || cancel != bool(interval) || !layout() || (cancel && !guard())) { return nullptr; }
    return json {
        { "version", 1 }, { "mode", "delta" }, { "batch_rows", pp },
        { "max_prefix", llama_tool_delta_limits::max_prefix }, { "cancel", cancel }
    };
}

// Bound the qualified envelope including the extra text. The route threshold
// uses max(pos)+1 in the real target ubatch, not the live slot size.
inline bool qwen_range(int n, int extra, bool delta = false) {
    return n > 0 && extra >= llama_tool_delta_limits::min_extra && extra <= (int) max_extra &&
           n <= (delta ? llama_tool_delta_limits::max_input - extra : 8192 - pp);
}

// [TAG_TOOL_PREFIX_ALIGN] A text-only proposal may cross an earlier BPE
// difference only with the foreground matcher's full structural/span proof.
// Addresses after the splice remain in two different coordinate systems:
// n_c is the unchanged live prefix, n_n is the start of new input rows.
struct tool_alignment {
    server_cache_align_result match;
    int reason = 0;
};

inline tool_alignment align_tool_prefix(const llama_tokens & cached, const llama_tokens & input,
        size_t reply, bool block, bool delta, const server_cache_align_vocab * vocab,
        const task_params & previous, const common_chat_msg_delimiters & rendered) {
    tool_alignment out;
    auto & r = out.match;
    // The caller has excluded media in both inputs and validated input IDs.
    const size_t raw = std::mismatch(cached.begin(), cached.end(), input.begin(), input.end()).first - cached.begin();
    r.n_c = r.n_n = r.n_lcp = raw;
    const bool earlier = raw < reply;
    if (earlier && !(block && delta && previous.cache_align_active && previous.cache_align_from_text)) {
        out.reason = 1;
    } else if (block && raw != cached.size()) {
        if (!vocab) {
            out.reason = 2;
            return out;
        }
        server_cache_align_params p;
        p.n_lcp = raw;
        p.prompt_has_media = 0;
        if (earlier) {
            const auto & a = previous.message_delimiters.delimiters;
            const auto & b = rendered.delimiters;
            if (b.empty() || a.size() != b.size() || !std::equal(a.begin(), a.end(), b.begin(),
                    [](const auto & l, const auto & r) {
                        return !r.tokens.empty() && !r.delimiter.empty() && l.role == r.role &&
                               l.delimiter == r.delimiter && l.tokens == r.tokens;
                    })) {
                out.reason = 3;
                return out;
            }
            p.delims = &rendered;
        }
        r = server_cache_align(cached, input, *vocab, p);
        if (!r.aligned() || r.stop != CACHE_ALIGN_STOP_END || r.n_c != cached.size() || r.n_n >= input.size()) {
            out.reason = 4;
        } else if (!qwen_range((int) cached.size(), (int) (input.size() - r.n_n), delta)) {
            out.reason = 5;
        }
    }
    return out;
}

struct qwen_block {
    llama_tokens ids;
    llama_memory_transaction memory;
    common_mtp_image original, prepared;

    bool same_rows(int n, const llama_batch & b) const {
        if (b.n_tokens != pp || b.embd || !b.token || !b.pos || !b.logits || !b.seq_id || !b.n_seq_id ||
                ids.size() != pp) { return false; }
        for (int i = 0; i < pp; ++i) {
            if (b.logits[i] || b.pos[i] != n + i || b.token[i] != ids[i] ||
                    b.n_seq_id[i] != 1 || !b.seq_id[i] || b.seq_id[i][0] != 0) { return false; }
        }
        return true;
    }
};

// For a recurrent model the next ubatch depends on the *final* tool output.
// Cache only the immutable checkpoint before that ubatch. The normal slot
// matcher, alignment and checkpoint policy remain authoritative.
struct qwen_hint {
    common_prompt_checkpoint checkpoint = {};
    qwen_block block;
    llama_tokens live;
    // A successful no-copy check references only the still-live, unchanged
    // prefix. Release, replacement and invalidation bump the slot generation.
    uint64_t generation = 0;
    int previous = -1;
    std::shared_ptr<std::atomic_bool> cancelled;
    bool active() const { return !cancelled || !cancelled->load(); }
    std::string owner;
    int request = -1;
    int64_t until = 0;

    bool attach(const server_task & next, int64_t now) {
        if (!active() || request != -1 || now > until || next.id < 0 || next.id_slot != 0 ||
                next.type != SERVER_TASK_TYPE_COMPLETION || next.cli || next.is_child() || next.is_parent() ||
                next.params.res_type != TASK_RESPONSE_TYPE_OAI_CHAT || !next.params.cache_prompt ||
                next.params.n_cache_reuse || !next.params.lora.empty() || next.tokens.has_media() ||
                !ticket(owner) || next.params.tool_confirm != owner) {
            return false;
        }
        request = next.id;
        return true;
    }

    bool matches(const server_task & next, int64_t now, int64_t n, llama_pos lo, llama_pos hi,
                 const llama_tokens * current = nullptr, uint64_t epoch = 0, int prev = -1) const {
        if (!active() || request < 0 || request != next.id || owner != next.params.tool_confirm ||
                now > until || n <= 0 || n != checkpoint.n_tokens || lo != checkpoint.pos_min ||
                hi != checkpoint.pos_max || (size_t) n >= next.tokens.size()) { return false; }
        if (generation) {
            if (generation != epoch || prev < 0 || prev != previous || !current ||
                    current->size() < (size_t) n || !live.empty()) { return false; }
        } else {
            if (live.size() != (size_t) n) { return false; }
            current = &live;
        }
        return std::equal(current->begin(), current->begin() + n, next.tokens.get_raw_tokens().begin());
    }
};

// Only a contiguous, *incomplete* ordered prefix of real tool results.
// Skip rich media before the normal protected chat renderer can load it.
inline bool tool_prefix(const json & messages) {
    if (!messages.is_array() || messages.size() < 3) {
        return false;
    }
    for (const auto & msg : messages) {
        if (!msg.is_object() || !msg.contains("role") || !msg["role"].is_string()) {
            return false;
        }
        if (!msg.contains("content") || msg["content"].is_null() || msg["content"].is_string()) {
            continue;
        }
        if (!msg["content"].is_array()) {
            return false;
        }
        for (const auto & part : msg["content"]) {
            if (!part.is_object() || !part.contains("type") || part["type"] != "text" ||
                    !part.contains("text") || !part["text"].is_string()) {
                return false;
            }
        }
    }
    size_t first = messages.size();
    while (first && messages[first-1]["role"] == "tool") {
        --first;
    }
    if (first < 2 || first == messages.size() || messages[first-1]["role"] != "assistant" ||
            !messages[first-1].contains("tool_calls")) {
        return false;
    }
    const auto & calls = messages[first-1]["tool_calls"];
    if (!calls.is_array() || calls.size() <= messages.size() - first) {
        return false;
    }
    // A duplicate in the unfinished suffix makes even the first result ambiguous.
    std::set<std::string> ids;
    for (const auto & call : calls) {
        if (!call.is_object() || !call.contains("id") || !call["id"].is_string() || call["id"] == "" ||
                !ids.insert(call["id"].get<std::string>()).second) {
            return false;
        }
    }
    for (size_t i = first; i < messages.size(); ++i) {
        const auto & msg = messages[i];
        const auto & call = calls[i - first];
        if (!msg.contains("tool_call_id") || msg["tool_call_id"] != call["id"] ||
                !msg.contains("content") || !msg["content"].is_string()) {
            return false;
        }
    }
    return true;
}
} // namespace server_tool_prefill
