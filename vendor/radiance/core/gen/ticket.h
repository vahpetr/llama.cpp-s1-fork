/* ticket.h -- the driver-to-caller channel shared by the image, video and audio generators.
 *
 * The driver thread pushes finished items and calls finish() once; the caller waits with next()
 * until every item has been taken and done_ is set. `cancel` is set by the caller and read by the
 * driver at its next pass. */
#pragma once

#include "rad_abi.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <string>
#include <utility>

namespace rad {
namespace gen {

template <typename T>
class TicketChannel {
public:
    /* driver side */
    void push(T&& item) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            q_.push_back(std::move(item));
        }
        cv_.notify_all();
    }

    void finish(int status, const std::string& why = std::string()) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (done_) return;
            done_ = true;
            status_ = status;
            why_ = why;
        }
        cv_.notify_all();
    }

    /* caller side: the next item, or false once the request has ended and every item was taken.
     * Waits at most `ms` milliseconds; `*timed_out` marks a false that was a timeout, not the end. */
    bool next(T* out, int ms, bool* timed_out) {
        std::unique_lock<std::mutex> lk(mu_);
        if (timed_out) *timed_out = false;
        if (q_.empty() && !done_)
            cv_.wait_for(lk, std::chrono::milliseconds(ms), [this] { return !q_.empty() || done_; });
        if (!q_.empty()) {
            *out = std::move(q_.front());
            q_.pop_front();
            return true;
        }
        if (!done_ && timed_out) *timed_out = true;
        return false;
    }

    bool finished() const {
        std::lock_guard<std::mutex> lk(mu_);
        return done_ && q_.empty();
    }

    int status() const {
        std::lock_guard<std::mutex> lk(mu_);
        return status_;
    }

    std::string why() const {
        std::lock_guard<std::mutex> lk(mu_);
        return why_;
    }

    /* The items pushed and not yet taken that `pred` holds for. */
    template <class Pred>
    int64_t count(Pred pred) const {
        std::lock_guard<std::mutex> lk(mu_);
        return std::count_if(q_.begin(), q_.end(), pred);
    }

    std::atomic<bool> cancel{false};

private:
    mutable std::mutex      mu_;
    std::condition_variable cv_;
    std::deque<T>           q_;
    bool                    done_ = false;
    int                     status_ = RAD_OK;
    std::string             why_;
};

}  // namespace gen
}  // namespace rad
