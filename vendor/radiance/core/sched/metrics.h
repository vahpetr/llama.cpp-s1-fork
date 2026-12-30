/* metrics.h -- the scheduler's snapshot for the server's /metrics endpoint (spec §14).
 *
 * Plain numbers only; each exporter (Prometheus, the live view) does its own formatting. Fixed
 * arrays, so a scrape allocates nothing and never contends with the step path for the allocator.
 */
#pragma once
#include "rad_core.h"
#include "sched/metrics_common.h"

namespace rad {

enum { RAD_SCHED_MAX_KV_GROUPS = 16 };

struct SchedMetrics : SchedMetricsCommon {
    int64_t step = 0;

    /* Queue state, instantaneous (`running` is inherited from SchedMetricsCommon). */
    int64_t queue_depth = 0;         /* requests waiting, including preempted ones */
    int64_t preempted_waiting = 0;   /* of queue_depth, how many are awaiting recompute */

    /* Cumulative request outcome counters. */
    int64_t admitted = 0;
    int64_t finished = 0;
    int64_t failed = 0;
    int64_t cancelled = 0;

    /* When the encode pass under way began (steady clock, ns), 0 when none. metrics() and
     * observed_metrics() add the time since to encode_ns, so a long pass reads as busy while
     * it runs; the field is how the observers' copy carries that between publications. */
    int64_t encode_started_ns = 0;

    /* Per KV group. `name` points into the Program, which outlives any scrape. */
    int n_kv_groups = 0;
    struct Group {
        const char* name = "";
        int64_t blocks_total = 0;
        int64_t blocks_free = 0;
        float   utilisation = 0.0f;   /* 1 - free/total */
        /* Tokens one block covers, 0 for a stateful group. */
        int64_t block_tokens = 0;
        /* A windowed group recycles blocks below the window, so its size bounds how far back a
         * sequence sees, not how much context fits. */
        bool    window = false;
        /* The group in bytes, the only unit that sums across groups: a stateful group has no
         * token axis, and paged groups share one, so summed tokens overcount. */
        int64_t bytes_total = 0;
        int64_t bytes_used = 0;
        /* Bytes the group was carved to address. bytes_total is what the card holds now; the
         * difference is the VRAM the elastic pool released behind unheld blocks. */
        int64_t bytes_carved = 0;
    } kv[RAD_SCHED_MAX_KV_GROUPS];

    /* Prefix caching (§7.3) scheduler-only fields and float rates. */
    int64_t prompt_tokens = 0;
    float   attn_hit_rate = 0.0f;
    /* Tokens of context held only by the cache, i.e. what eviction would free. Excludes blocks
     * shared with a running sequence. Same token axis as the paged groups, so comparable with
     * kv_tokens_used. */
    int64_t prefix_held_tokens = 0;
    float   linear_hit_rate = 0.0f;

    /* Throughput EWMA rates (exact counters live on SchedMetricsCommon). */
    float   prefill_tps = 0.0f;
    float   decode_tps = 0.0f;

    /* Speculation float rates and current controller depth. */
    float   draft_acceptance = 0.0f;
    int     draft_depth = 0;          /* what the controller would choose right now */
    float   draft_depth_adaptive = 0.0f;
};


/* Estimator for the single-sequence decode floor (SchedMetrics::step_ns_decode_best): a min over
 * window means, not over raw step brackets. A decode step issued ahead behind a step with long
 * host work (a prefill chunk, a KV checkpoint save) has its forward pass finished before its own
 * bracket opens, so the bracket holds only readback and commit, about a tenth of a real step; a
 * raw min would latch that forever. Such brackets are rejected before they enter a window, and the
 * window mean dilutes what remains. */
struct DecodeFloor {
    /* Steps averaged into one floor candidate: about what the dashboard's 500 ms poll spans at a
     * single-sequence step, so the engine's floor and the page's are over comparable windows. */
    static constexpr int kWindow = 32;
    static constexpr int64_t kHorizon = 8 * kWindow;

    void update(int64_t ns) {
        /* A degenerate bracket is ~0.09 of a real step and a real one ~0.96 of the mean, so half
         * the reference separates them. The reference is a running mean over every step, the
         * rejected ones included, with a horizon of kHorizon steps: degenerates are rare enough to
         * barely move it, and when the real step gets faster (a slow warm-up, a shorter context)
         * it follows instead of rejecting every later step. No rejection until a window's worth
         * of samples has been seen. */
        ++seen_;
        mean_ += (ns - mean_) / (double)(seen_ < kHorizon ? seen_ : kHorizon);
        if (seen_ > kWindow && ns * 2 < mean_) return;
        sum_ += ns;
        if (++count_ < kWindow) return;
        const int64_t mean = sum_ / count_;
        /* The first window ran before the gate could judge and may carry degenerates, so it is
         * recorded by neither side. */
        if (warmed_) {
            if (best_ == 0 || mean < best_) best_ = mean;
            recent_ = mean;
        }
        warmed_ = true;
        sum_ = 0;
        count_ = 0;
    }
    /* The fastest window mean seen. */
    int64_t best() const { return best_; }
    /* The most recent completed window mean, from the same stream and window size as best();
     * 0 until the first gated window completes. */
    int64_t recent() const { return recent_; }

private:
    int64_t sum_      = 0;
    int     count_    = 0;      /* samples in the window being accumulated */
    int64_t best_     = 0;
    int64_t recent_   = 0;
    bool    warmed_   = false;  /* one window has completed */
    int64_t seen_     = 0;      /* samples seen, rejected ones included */
    double  mean_     = 0.0;    /* the rejection reference */
};

/* Feedback controller for the scheduler mixed-step target. Completed mixed-step service time includes the
 * forward and drafter work, but not queueing or HTTP transport. Scale rows by target/observed when the
 * target is missed; grow only after three representative steps below 95% of the target and by at
 * most a quarter of the measured headroom. A one-quantum probe lets a conservative cap recover
 * when fixed decode cost makes proportional scaling alone predict no larger legal chunk.
 *
 * The controller is deliberately model-agnostic. It may take a cap below an expert stager's
 * throughput floor: satisfying an explicitly requested latency target while decoders are active
 * is the point of the flag. With the flag off no caller consults it. */
struct MixedStepTarget {
    void reset() { cap_ = 0; good_ = 0; }

    /* A new server has no mixed-step timing yet. Begin at a conservative fraction of that
     * model's declared mixed-step capacity instead of allowing one unbounded calibration miss;
     * subsequent observations replace or grow this seed exactly like any learned cap. */
    void seed(int64_t rows, int64_t quantum, int64_t max_rows) {
        if (rows <= 0 || max_rows <= 0) return;
        const int64_t q = quantum > 0 ? quantum : 1;
        max_rows = std::max<int64_t>(q, max_rows / q * q);
        rows = std::max<int64_t>(q, rows / q * q);
        cap_ = std::min(rows, max_rows);
        good_ = 0;
    }

    void observe(int64_t rows, int64_t ns, int64_t target_ns, int64_t quantum,
                 int64_t max_rows, bool representative = true) {
        if (rows <= 0 || ns <= 0 || target_ns <= 0 || max_rows <= 0) return;
        const int64_t q = quantum > 0 ? quantum : 1;
        max_rows = max_rows / q * q;
        if (max_rows < q) max_rows = q;

        long double scaled = (long double)rows * (long double)target_ns / (long double)ns;
        int64_t want = scaled >= (long double)max_rows ? max_rows : (int64_t)scaled;
        want = want / q * q;
        if (want < q) want = q;

        if (cap_ == 0) {
            cap_ = want;
            good_ = 0;
            return;
        }
        if (ns > target_ns) {
            good_ = 0;
            /* A prompt tail did not exercise a reusable limit. A checkpoint, fixed busy cap or
             * other policy boundary still leaves the prompt unfinished and is representative:
             * reducing this controller below that boundary can shorten the next mixed step. */
            if (!representative) return;
            /* A representative miss corrects immediately. */
            if (want < cap_) cap_ = want;
            return;
        }
        /* A short tail did not exercise the cap and cannot justify growing it. Near-target steps
         * reset the recovery streak; three clearly fast full-cap samples earn one probe. */
        if (!representative || ns * 20 >= target_ns * 19 || cap_ >= max_rows) {
            good_ = 0;
            return;
        }
        if (++good_ < 3) return;
        good_ = 0;
        const int64_t goal = std::max<int64_t>(want, std::min(max_rows, cap_ + q));
        int64_t grow = (goal - cap_) / 4;
        if (grow < q) grow = q;
        cap_ = cap_ + grow;
        cap_ = cap_ / q * q;
        if (cap_ > goal) cap_ = goal;
        if (cap_ > max_rows) cap_ = max_rows;
    }

    int64_t cap() const { return cap_; }
    int64_t limit(int64_t budget, int64_t quantum) const {
        if (cap_ <= 0 || budget <= 0) return budget;
        const int64_t q = quantum > 0 ? quantum : 1;
        const int64_t c = cap_ / q * q;
        return c > 0 && c < budget ? c : budget;
    }

private:
    int64_t cap_ = 0;
    int     good_ = 0;
};

}  /* namespace rad */
