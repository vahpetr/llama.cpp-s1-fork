/* driver_base.h -- CRTP base for the four generator pass drivers (Driver, VideoDriver,
 * AudioDriver, ShapeDriver). Owns the shared queue, mutex, staging slab, rank batches, readbacks,
 * and the common init/fini/submit/shutdown/retire/next/done/batch_for lifecycle skeletons. */
#pragma once

#include "pass.h"
#include "staging_slab.h"

#include <cstdint>
#include <deque>
#include <iterator>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace rad {
namespace gen {

template <class Derived, class Job, class Req, class Pass, int NReg>
class DriverBase : public IPassDriver {
public:
    struct RankIO {
        int       device = 0;
        RadStream stream = nullptr;
    };

    void fini() {
        slab_.fini(ranks_);
        self().fini_extra();
    }

    void shutdown(const char* why, int status) override {
        std::lock_guard<std::mutex> lk(mu_);
        closed_ = true;
        closed_why_ = why ? why : "the engine stopped";
        closed_status_ = status;
        for (auto& j : jobs_) {
            j->req->ticket->finish(status, closed_why_);
            self().release_locked(*j);
        }
        jobs_.clear();
        pass_ = Pass{};
        self().on_next_reset();
        rb_.clear();
    }

    const RadBatch* next(int step) override {
        std::lock_guard<std::mutex> lk(mu_);
        pass_ = Pass{};
        self().on_next_reset();
        rb_.clear();
        if (closed_) return nullptr;
        retire_locked();
        self().admit_locked();
        return self().pick_pass_locked(step);
    }

    const RadBatch* batch_for(int rank) const override {
        if (rank < 0 || (size_t)rank >= out_.size() || pass_.kind == 0) return nullptr;
        return &out_[(size_t)rank];
    }

    const std::vector<Readback>& readbacks() const override { return rb_; }

    int done() override {
        std::lock_guard<std::mutex> lk(mu_);
        self().finish_pass_locked((int64_t)rad_mono_ns());
        pass_ = Pass{};
        self().on_next_reset();
        rb_.clear();
        return RAD_OK;
    }

    int64_t queued() const override { return count_admitted(false); }
    int64_t running() const override { return count_admitted(true); }

protected:
    using Region = StagingRegion;

    Derived&       self()       { return static_cast<Derived&>(*this); }
    const Derived& self() const { return static_cast<const Derived&>(*this); }

    template <class T> T* hptr(int r) const { return slab_.hptr<T>(reg_[r]); }
    template <class T> T* dptr(int rank, int r) const { return slab_.dptr<T>(rank, reg_[r]); }

    void clear_regions() {
        for (int g = 0; g < NReg; ++g) reg_[g].used = 0;
    }

    int upload() { return slab_.upload(reg_, NReg, ranks_, &fatal_); }

    int init_staging(const int64_t (*carved)[2], int64_t total_bytes,
                     const std::vector<RankIO>& ranks, const char* tag) {
        ranks_ = ranks;
        RAD_TRY(slab_.init(carved, NReg, total_bytes, reg_, ranks_, tag));
        out_.assign(ranks_.size(), RadBatch{});
        return RAD_OK;
    }

    void init_lanes(int64_t n) {
        free_lanes_.clear();
        for (int64_t i = n - 1; i >= 0; --i) free_lanes_.push_back((int32_t)i);
    }

    int enqueue(std::unique_ptr<Job> j, std::unique_ptr<Req> r, std::string* why) {
        std::lock_guard<std::mutex> lk(mu_);
        if (closed_) {
            if (why) *why = closed_why_;
            return closed_status_;
        }
        j->id = next_id_++;
        j->req = std::move(r);
        /* Waiting jobs stay in (priority desc, arrival asc), as the scheduler's waiting queue;
         * a job never passes an admitted one. */
        const int p = priority_of(*j->req);
        auto at = jobs_.end();
        while (at != jobs_.begin() && !(*std::prev(at))->admitted &&
               priority_of(*(*std::prev(at))->req) < p)
            --at;
        jobs_.insert(at, std::move(j));
        return RAD_OK;
    }

    static int priority_of(const Req& r) {
        if constexpr (requires { r.priority; }) return r.priority;
        else return 0;
    }

    Job* job_locked(uint64_t id) {
        for (auto& j : jobs_)
            if (j->id == id) return j.get();
        return nullptr;
    }

    void fail_locked(Job& j, int status, const std::string& why) {
        j.failed = true;
        j.req->ticket->finish(status, why);
    }

    /* Default hooks for single-lane drivers; multi-lane or KV-owning drivers override as needed. */
    void on_next_reset() {}
    void fini_extra() {}
    bool job_finished(const Job& j) const { return j.finished; }

    void release_locked(Job& j) {
        if (j.lane >= 0) {
            free_lanes_.push_back(j.lane);
            j.lane = -1;
        }
    }

    void admit_locked() {
        for (auto& jp : jobs_) {
            Job& j = *jp;
            if (j.admitted || j.failed) continue;
            if (free_lanes_.empty()) break;
            j.lane = free_lanes_.back();
            free_lanes_.pop_back();
            j.admitted = true;
        }
    }

    /* Retire finished, failed and cancelled jobs, returning their resources before admitting.
     * Safe because next() runs between passes, with nothing in flight. */
    void retire_locked() {
        for (auto it = jobs_.begin(); it != jobs_.end();) {
            Job& j = **it;
            const bool cancelled = j.req->ticket->cancel.load(std::memory_order_acquire);
            const bool finished = self().job_finished(j);
            if (!(j.failed || cancelled || finished)) { ++it; continue; }
            if (cancelled && !j.failed && !finished)
                j.req->ticket->finish(RAD_E_CANCELLED, "the request was cancelled");
            self().release_locked(j);
            it = jobs_.erase(it);
        }
    }

    int64_t count_admitted(bool want_admitted) const {
        std::lock_guard<std::mutex> lk(mu_);
        int64_t n = 0;
        for (const auto& j : jobs_)
            if (j->admitted == want_admitted) ++n;
        return n;
    }

    std::vector<RankIO>              ranks_;
    StagingSlab                      slab_;
    Region                           reg_[NReg];
    std::vector<Readback>            rb_;
    std::vector<RadBatch>            out_;      /* one per rank */
    Pass                             pass_;

    mutable std::mutex               mu_;
    std::deque<std::unique_ptr<Job>> jobs_;     /* admitted, then priority and arrival order */
    std::vector<int32_t>             free_lanes_;
    uint64_t                         next_id_ = 1;
    bool                             closed_ = false;
    std::string                      closed_why_;
    int                              closed_status_ = RAD_E_STATE;
};

}  /* namespace gen */
}  /* namespace rad */
