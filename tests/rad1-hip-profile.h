// [TAG_RAD1_GPU_TUNE] DIAG 0616. One profiling step on an existing HIP stream.
#pragma once

#include "rad1-hip-runtime.h"

#include <cmath>
#include <cstdio>
#include <map>

namespace radgpu {

// No event creation or recording during the preceding control runs. Bound
// the event pool before the measured step. Labels must be string literals.
// mark(nullptr) skips the preceding interval (e.g. a host cache lookup).
// The remaining intervals include any GPU queue gaps between launches.
class profile {
    std::vector<hipEvent_t> events;
    std::vector<const char *> labels;
    hipStream_t stream = nullptr;
    size_t used = 0;
    bool recording = false;

public:
    profile() = default;
    profile(const profile &) = delete;
    profile & operator=(const profile &) = delete;

    ~profile() {
        for (auto event : events) {
            if (event) {
                (void) hipEventDestroy(event);
            }
        }
    }

    void prepare(size_t max_marks, hipStream_t s) {
        if (!events.empty() || !max_marks || max_marks > 4096) {
            throw std::invalid_argument("invalid HIP event budget");
        }
        stream = s;
        events.resize(max_marks+1);
        labels.resize(max_marks);
        for (auto & event : events) {
            check(hipEventCreate(&event));
        }
    }

    bool active() const { return recording; }

    void mark(const char * name) {
        if (!recording) {
            return;
        }
        if (used == labels.size()) {
            throw std::runtime_error("HIP profile exceeds event budget");
        }
        labels[used++] = name;
        check(hipEventRecord(events[used],stream));
    }

    void start() {
        if (recording) {
            mark(nullptr);
        } else if (!events.empty()) {
            check(hipEventRecord(events[0],stream));
            recording = true;
        }
    }

    void report(size_t run, size_t step) {
        if (!recording || !used) {
            throw std::runtime_error("empty HIP profile");
        }
        recording = false;
        check(hipEventSynchronize(events[used]));
        struct sample { size_t calls = 0; double ms = 0; };
        std::map<std::string,sample> stages;
        double total = 0;
        for (size_t i = 0; i < used; ++i) {
            if (labels[i]) {
                float ms;
                check(hipEventElapsedTime(&ms,events[i],events[i+1]));
                if (!std::isfinite(ms) || ms < 0) {
                    throw std::runtime_error("invalid HIP stage interval");
                }
                auto & stage = stages[labels[i]];
                ++stage.calls;
                stage.ms += ms;
                total += ms;
            }
        }
        if (total <= 0) {
            throw std::runtime_error("no measured HIP intervals");
        }
        for (const auto & item : stages) {
            std::printf("stage=%s calls=%zu ms=%.6f\n",item.first.c_str(),item.second.calls,item.second.ms);
        }
        std::printf("profile_run=%zu profile_step=%zu total_ms=%.6f\n",run,step,total);
    }
};

} // namespace radgpu
