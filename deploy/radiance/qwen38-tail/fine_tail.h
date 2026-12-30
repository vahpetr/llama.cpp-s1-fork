// SPDX-License-Identifier: Apache-2.0
// Optional, scheduler-local Qwen3.8 experiment for Radiance 2.14.0 (ABI 54).
#pragma once
#include "scheduler.h"
#include <algorithm>
#include <cstdint>
#include <string_view>

namespace rad::fine_tail {
#ifndef RAD_Q38_FINE_TAIL
#define RAD_Q38_FINE_TAIL 0
#endif
static_assert(RAD_Q38_FINE_TAIL == 0 || RAD_Q38_FINE_TAIL == 1);
inline constexpr bool enabled = RAD_Q38_FINE_TAIL != 0;
inline constexpr int64_t Q = 64, B = 4, I = 256;

// Refuse unrelated profiles in the opt-in binary. The launcher additionally
// checks the model SHA, image, YAML, rank placement and gfx1151.
inline bool compatible(const Program& p, const Config& c, const ChunkGeometry& g) {
    return p.meta.arch_id && std::string_view(p.meta.arch_id) == "qwen4exp" &&
        p.meta.n_layers == 48 && !p.encoder.bidirectional &&
        p.drafter.kind == RAD_DRAFT_SERIAL && c.tp == 1 &&
        c.max_ctx == 1048576 && c.max_seqs == 1 && c.max_tok == 1024 &&
        c.kv_cache_dtype == "i8" && c.n_spec == 5 && c.draft_coupling &&
        c.draft_window == DraftWindow::Fixed && !c.draft_depth_adaptive &&
        !c.draft_verify_block && !c.draft_verify_traversal &&
        c.prefill_span == 4 && c.prefill_span_step && c.prefill_tail_snapshot &&
        c.prefix_cache && !c.prefix_exact && c.checkpoint_slots == 2 &&
        c.checkpoint_interval == I && g.checkpoint_interval == I &&
        g.attn_block == B && g.state_chunk == Q && g.quantum == Q && g.span == 4 &&
        !g.window_ckpt && !g.tail_64 && !g.exact;
}

inline bool chat(const Request& r) {
    return (r.state == ReqState::Running || r.state == ReqState::Waiting) &&
        r.history_end > 0 && r.history_end <= (int64_t)r.prompt.size() &&
        !r.checkpoint_at && r.output.empty() && !r.media && !r.embed && !r.score &&
        !r.parcel_in && !r.parcel_out && !r.token_scores && r.plugin_words.empty();
}

// Only replace an *existing* inside-the-last-step history snapshot. End
// before the generation suffix and leave at least one full KV block for logits.
// Never alter chunk budgets or the scan's declared sequence quantum.
inline int64_t position(const Request& r, int64_t old, int64_t start, int64_t end) {
    if (!chat(r) || end != (int64_t)r.prompt.size() || old <= start || old <= I ||
        old % Q || old % I == 0 || old != r.history_end / Q * Q)
        return old;
    const int64_t cut = std::min(r.history_end, end - B) / B * B;
    return cut > old && cut < old + Q ? cut : old;
}

// A finer hit may only supply the final single prefill. Longer branch edits,
// unsupported consumers and split batches must resume from an actual earlier
// checkpoint, not a rounded position paired with the newer state slot.
// At most two slots exist. A capped lookup walks the same block hashes again.
template<class Lookup>
inline CacheHit bounded(CacheHit h, const Request& r, bool last_step, Lookup earlier) {
    if (h.n_linear_tokens <= 0 || h.n_linear_tokens % Q == 0) return h;
    const int64_t pos = h.n_linear_tokens;
    const int64_t left = (int64_t)r.prompt.size() - pos;
    if (last_step && chat(r) && h.checkpoint_slot >= 0 && h.n_attn_tokens >= pos &&
        pos % B == 0 && pos <= r.history_end && left >= 1 && left <= I) return h;
    for (int i = 0; i < 2; ++i) {
        const int64_t limit = h.n_linear_tokens / Q * Q;
        h = earlier(HitCap{limit, INT64_MAX});
        if (h.n_linear_tokens < 0 || h.n_linear_tokens > limit) return {};
        h.given_back = 0;   // Not a drafter-window refill.
        if (h.n_linear_tokens % Q == 0) return h;
    }
    return {};
}
} // namespace rad::fine_tail
