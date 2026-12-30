/* core/server/metrics.h -- Prometheus /metrics, with vLLM's metric names.
 *
 * Names, bucket boundaries and the label set (`model_name`, `engine`) are copied exactly from vLLM,
 * so existing vLLM dashboards and alerts work unchanged against radiance. Where vLLM renamed a
 * metric both spellings are emitted (`vllm:gpu_cache_usage_perc`, which dashboards query, and
 * `vllm:kv_cache_usage_perc`, which current vLLM emits).
 *
 * Anything vLLM lacks goes under `radiance:`; a new `vllm:` name would pass for a metric a
 * dashboard knows.
 *
 * Not emitted: `vllm:iteration_tokens_total` and `vllm:request_queue_time_seconds`. They belong to
 * the scheduler's step loop, which the HTTP boundary cannot observe, and an approximation would
 * mislead. They stay absent until the scheduler reports them.
 */
#pragma once

#include "rad_core.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace rad {
namespace server {

struct SchedMetrics;

/* A label value as the Prometheus text format spells it: backslash, quote and newline escaped. */
std::string esc_label(const std::string& s);

/* Disaggregated prefill (docs/DISAGG.md), one model's share of it. A prefill end counts the
 * prefixes it computed for another model and copied out; a decode end the parcels it took in. A
 * model that is neither reports zeros and `on` false. */
struct HandoffCounters {
    bool    on = false;
    /* The prefill end. `export_ns` runs from a prompt's last step to its copy landed. */
    int64_t exports = 0, export_failed = 0, export_bytes = 0, export_ns = 0;
    int64_t pool_bytes = 0, pool_in_use_bytes = 0, pool_refused = 0;
    /* The decode end. `import_ns` is the step thread's time on parcels, under the scheduler's
     * lock; `refused` parcels were of another layout, `short` ones found no room in the pool or
     * the snapshot store, `failed` ones were not copied in whole, and all three prompts were
     * computed here. */
    int64_t imports = 0, import_entries = 0, import_bytes = 0, import_ns = 0;
    int64_t import_refused = 0, import_short = 0, import_failed = 0;
    /* Chunk-level P2P streaming telemetry. */
    int64_t p2p_stream_chunks_out = 0, p2p_stream_chunks_in = 0;
    int64_t p2p_backpressure_ns = 0;
    int64_t p2p_ring_cap_slots = 0, p2p_ring_free_slots = 0;
};

/* ------------------------------------------------------------------ primitives */

class Counter {
public:
    void inc(double v = 1.0) {
        double cur = v_.load(std::memory_order_relaxed);
        while (!v_.compare_exchange_weak(cur, cur + v, std::memory_order_relaxed)) {}
    }
    /* Raises the count to `total`, a cumulative value kept elsewhere; never lowers it. */
    void advance_to(double total) { inc(std::max(0.0, total - get())); }
    double get() const { return v_.load(std::memory_order_relaxed); }
private:
    std::atomic<double> v_{0.0};
};

class Gauge {
public:
    void set(double v) { v_.store(v, std::memory_order_relaxed); }
    double get() const { return v_.load(std::memory_order_relaxed); }
private:
    std::atomic<double> v_{0.0};
};

/* Cumulative buckets, the Prometheus convention: bucket i counts observations <= bounds[i] and
 * the implicit +Inf bucket is `count`. Atomic, since every HTTP thread observes while /metrics
 * is scraped. */
class Histogram {
public:
    explicit Histogram(std::vector<double> bounds);
    void observe(double v);

    const std::vector<double>& bounds() const { return bounds_; }
    /* Read the buckets in ascending order, then the count, for a consistent picture (observe). */
    uint64_t bucket(size_t i) const { return cnt_[i].load(std::memory_order_acquire); }
    uint64_t count() const { return n_.load(std::memory_order_acquire); }
    double   sum() const { return sum_.load(std::memory_order_relaxed); }

private:
    std::vector<double> bounds_;
    std::unique_ptr<std::atomic<uint64_t>[]> cnt_;
    std::atomic<uint64_t> n_{0};
    std::atomic<double>   sum_{0.0};
};

/* vLLM's bucket layouts, verbatim. Changing one breaks every histogram quantile a dashboard
 * computes across versions, so they are constants, not options. */
std::vector<double> buckets_ttft();          /* vllm:time_to_first_token_seconds */
std::vector<double> buckets_tpot();          /* vllm:time_per_output_token_seconds */
std::vector<double> buckets_latency();       /* every vllm:request_*_seconds */
std::vector<double> buckets_1_2_5(int64_t max_value);   /* token-count histograms */

/* ------------------------------------------------------------------ the registry */

/* The finish reasons `vllm:request_success_total` is broken down by. A fixed set, because label
 * cardinality must never depend on user input. */
enum class SuccessReason { Stop = 0, Length, ToolCalls, Abort, Error, N_ };

class Metrics {
public:
    Metrics(std::string model_name, int64_t max_model_len);

    /* --- observed at the HTTP boundary, per finished request --- */
    /* A time below zero was not observed (`queue_s`: the request was never admitted). */
    void observe_request(int64_t n_prompt, int64_t n_generated,
                         double ttft_s, double tpot_s, double e2e_s, double decode_s,
                         double queue_s, int n_choices, int64_t max_tokens, SuccessReason r);
    void observe_rejected();        /* 429: the admission queue was full */
    void observe_disconnect();      /* the client went away mid-stream */
    void observe_overflow();        /* the sink ring filled: the HTTP side could not keep up */
    void observe_http(int status);

    void set_queue_depth(int64_t d) { queue_depth_.set((double)d); }
    /* The cache settings vllm:cache_config_info carries as labels; set once, before serving. */
    void set_cache_config(const std::string& dtype, int64_t block_size, bool prefix_caching,
                          int64_t prefix_cache_mib);

    /* --- pulled from the scheduler at scrape time --- */
    void sample(const SchedMetrics& m);
    /* Disaggregated prefill's counters, pulled from the engine at scrape time; never called on a
     * model that takes no part, whose exposition then has none of the series. */
    void sample_handoff(const HandoffCounters& h);

    /* Prometheus text exposition format, version 0.0.4. */
    std::string render() const;


private:
    std::string model_;
    std::string labels_;        /* {model_name="...",engine="0"} */
    std::string cache_labels_;  /* vllm:cache_config_info's; empty until set_cache_config */

    Gauge   g_running_, g_waiting_, g_kv_util_, g_prefix_hit_;
    Gauge   g_aged_waiting_, g_oldest_wait_;
    Gauge   g_kv_max_tokens_, g_kv_max_bytes_, g_kv_resident_blocks_;
    /* KV streaming: blocks and bytes copied into the rings, cumulative. */
    Counter c_kv_stream_misses_, c_kv_stream_bytes_;
    Gauge   g_prefill_tps_, g_decode_tps_, g_draft_accept_, g_preempted_;
    /* The decode floor in seconds: the fastest and the most recent single-sequence window. 0
     * until a window completes, and render() omits a 0. */
    Gauge   g_step_best_, g_step_recent_;
    Gauge   queue_depth_;
    /* Per-position conditional draft acceptance (see render() and core/sched/draft.h). */
    enum { MAX_DRAFT_POS = 64 };
    Gauge   g_draft_pos_[MAX_DRAFT_POS];
    Gauge   g_draft_pos_reached_[MAX_DRAFT_POS];
    Gauge   g_draft_pos_accepted_[MAX_DRAFT_POS];
    std::atomic<int> draft_pos_seen_{0};
    /* Adaptive draft window (--draft-window adaptive): the running sequences' mean window, and
     * verifies by the window they carried (index = drafts). Rendered only while the policy is on. */
    Gauge   g_draft_depth_adapt_;
    Gauge   g_draft_vdepth_[MAX_DRAFT_POS + 1];
    std::atomic<bool> draft_adapt_on_{false};
    std::atomic<int>  draft_vdepth_top_{0};   /* the deepest window with a verify counted */

    /* sample() turns the scheduler's cumulative totals into counter increments (read, add the
     * difference). Concurrent scrapes would both add the same difference, so they are serialised. */
    mutable std::mutex sample_mu_;
    HandoffCounters handoff_;

    Counter c_prompt_tokens_, c_generation_tokens_, c_preemptions_, c_preempt_forced_;
    /* Engine steps. With speculation a step emits 1 + the accepted drafts, so tokens/s does not
     * give step time; two scrapes of this counter and a clock do. */
    Counter c_steps_;
    /* Steps by shape, and decode rows that ran unspeculated. Counters, so two scrapes give the
     * rate over a window rather than an average dominated by startup. */
    Counter c_steps_prefill_, c_steps_mixed_, c_steps_decode_, c_rows_unspec_, c_steps_ahead_;
    Counter c_prefill_capped_, c_steps_held_;
    Counter c_mixed_step_target_steps_, c_mixed_step_target_misses_;
    Gauge   g_mixed_step_target_cap_;
    /* Seconds inside a step, all shapes and decode-only. Wall clock over a step count is not a
     * step time (see SchedMetrics::step_ns). */
    Counter c_step_secs_, c_step_secs_decode_, c_step_secs_mixed_;
    /* Exact totals behind the rate gauges; see render(). */
    Counter c_prefill_tokens_, c_decode_tokens_, c_draft_tokens_, c_draft_accepted_;
    Counter c_draft_refills_, c_draft_refill_tokens_, c_window_seed_failures_;
    Counter c_draft_window_stale_ckpts_, c_draft_gated_steps_, c_draft_acc_gated_steps_;
    Counter c_draft_reach_declined_steps_;
    Gauge   g_draft_spec_off_seqs_;
    Counter c_lookup_proposals_, c_lookup_held_, c_lookup_held_drafts_, c_lookup_held_hits_;
    Counter c_suffix_steps_, c_suffix_rows_, c_suffix_accepted_, c_suffix_held_ahead_;
    /* Depth 0 and the hybrid; rendered only once any is nonzero, so a deployment without them
     * renders none of these series. */
    Counter c_draft_zero_cycles_, c_draft_probe_cycles_, c_draft_zero_moves_;
    Counter c_hybrid_lookup_, c_hybrid_head_, c_hybrid_unahead_;
    Counter c_attn_cached_, c_linear_cached_, c_checkpoints_;
    Counter c_prefix_queries_;
    Counter c_prefix_evict_, c_prefix_ckpt_evict_;
    Counter c_prefix_expired_, c_prefix_ckpt_expired_;
    Counter c_prefix_released_, c_prefix_ckpt_released_;
    Counter c_prefix_ckpt_dead_;
    Counter c_kv_dropped_[kDropFroms][kDropWhys], c_preempted_tokens_;
    Counter c_ckpt_retired_, c_ckpt_lru_, c_ckpt_refused_;
    Counter c_cut_no_snapshot_, c_cut_window_, c_cut_adopt_, c_cut_resumed_below_, c_cut_tokens_;
    Counter c_restore_cuts_;
    Gauge   g_linear_hit_;
    Counter c_success_[(size_t)SuccessReason::N_];
    Counter c_rejected_, c_disconnect_, c_overflow_;
    Counter c_http_2xx_, c_http_4xx_, c_http_5xx_;

    Histogram h_ttft_, h_tpot_, h_e2e_, h_decode_, h_queue_;
    Histogram h_prompt_tokens_, h_generation_tokens_, h_params_n_, h_params_max_tokens_;
};

}  /* namespace server */
}  /* namespace rad */
