#pragma once

#include "llama.h"

#include <memory>
#include <utility>

// [TAG_MEMORY_APPEND_TX] Private, in-process and single-owner. A provider
// knows the layout and can prove a bounded write set. Unsupported memories
// decline before the caller is allowed to run the first mutation.
struct llama_memory_append_backend {
    struct stats {
        uint32_t prior, trial;
        size_t before_bytes, after_bytes;
        bool indexed;
    };
    virtual ~llama_memory_append_backend() = default;
    virtual bool capture_after() = 0;
    virtual bool matches_before() = 0;
    // Includes synchronization and verification of the entire write set.
    virtual bool restore_verified(bool after) = 0;
    virtual stats usage() const = 0;
};

enum class llama_memory_tx_result { rejected, prepared, applied, invalid };

class llama_memory_transaction {
    using result = llama_memory_tx_result;
    std::unique_ptr<llama_memory_append_backend> backend;
    enum class phase { fresh, ready, spent } state = phase::fresh;

    template<class Restore>
    bool restore(bool after, Restore & companion) noexcept {
        try { return backend->restore_verified(after) && companion(); }
        catch (...) { return false; }
    }

public:
    llama_memory_transaction() = default;
    explicit llama_memory_transaction(std::unique_ptr<llama_memory_append_backend> p) : backend(std::move(p)) {}

    explicit operator bool() const { return backend && state != phase::spent; }
    bool ready() const { return backend && state == phase::ready; }
    llama_memory_append_backend::stats usage() const {
        return backend ? backend->usage() : llama_memory_append_backend::stats{};
    }

    // The caller owns non-memory state (e.g. sampler carry). Its restore and
    // verification are part of the same decision. No lazy undo on destruction:
    // even a failed capture must leave the live state restored before return.
    template<class Run, class Capture, class Restore>
    result prepare(Run && run, Capture && capture, Restore && original, int64_t * undo_begin = nullptr) noexcept {
        if (!backend || state != phase::fresh) { return result::rejected; }
        state = phase::spent;
        bool ok = false;
        try { ok = run() && backend->capture_after() && capture(); } catch (...) {}
        if (undo_begin) { *undo_begin = ggml_time_us(); }
        if (!restore(false, original)) { return result::invalid; }
        if (!ok) { return result::rejected; }
        state = phase::ready;
        return result::prepared;
    }

    // The prepared transaction is consumed even on owner mismatch. A failed
    // write is recoverable only if the original is independently restored.
    template<class Apply, class Restore>
    result adopt(Apply && prepared, Restore && original) noexcept {
        if (!ready()) { return result::rejected; }
        state = phase::spent;
        try {
            if (!backend->matches_before()) { return result::rejected; }
        } catch (...) { return result::invalid; }
        if (restore(true, prepared)) { return result::applied; }
        return restore(false, original) ? result::rejected : result::invalid;
    }
};

// Keep provider selection private to libllama. No change to the C ABI or
// persisted state. Layout support alone never authorizes a specific append.
LLAMA_API bool llama_memory_supports_delta(llama_context * target, llama_context * draft);
LLAMA_API llama_memory_transaction llama_memory_begin_append(
        llama_context * target, llama_context * draft, uint32_t start, uint32_t rows, bool delta);
