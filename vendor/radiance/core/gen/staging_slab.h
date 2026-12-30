/* staging_slab.h -- shared pinned-host + per-rank device staging slab for the four CRTP generator
 * pass drivers (Driver, VideoDriver, AudioDriver, ShapeDriver). */
#pragma once

#include "device/device.h"
#include "rad_internal.h"
#include "rad_plugin.h"

#include <cstdint>
#include <cstring>
#include <vector>

namespace rad {
namespace gen {

constexpr int64_t kStagingAlign = 256;

struct StagingRegion {
    int64_t off = 0, bytes = 0, used = 0;
};

inline int64_t carve_regions(const int64_t* want, int64_t (*bytes)[2], int n) {
    int64_t off = 0;
    for (int r = 0; r < n; ++r) {
        bytes[r][0] = off;
        bytes[r][1] = want[r];
        off = align_up(off + want[r], kStagingAlign);
    }
    return off;
}

struct StagingSlab {
    char*              host = nullptr;
    int64_t            bytes = 0;
    std::vector<void*> dev;

    template <class RankT>
    int init(const int64_t (*carved)[2], int n, int64_t total_bytes, StagingRegion* reg,
             const std::vector<RankT>& ranks, const char* tag) {
        bytes = total_bytes;
        for (int r = 0; r < n; ++r) {
            reg[r].off = carved[r][0];
            reg[r].bytes = carved[r][1];
            reg[r].used = 0;
        }
        host = static_cast<char*>(rad_dev_alloc(bytes, RAD_MEM_HOST_PINNED));
        if (!host) {
            RAD_ERR("%s: no pinned host memory for the pass staging (%lld bytes)",
                    tag, (long long)bytes);
            bytes = 0;
            return RAD_E_NOMEM;
        }
        std::memset(host, 0, (size_t)bytes);
        dev.assign(ranks.size(), nullptr);
        for (size_t r = 0; r < ranks.size(); ++r) {
            const int st = rad_dev_set(ranks[r].device);
            if (st < 0) {
                fini(ranks);
                return st;
            }
            dev[r] = rad_dev_alloc(bytes, RAD_MEM_DEVICE);
            if (!dev[r]) {
                RAD_ERR("%s: rank %zu has no room for the pass staging (%lld bytes)",
                        tag, r, (long long)bytes);
                fini(ranks);
                return RAD_E_NOMEM;
            }
        }
        if (!ranks.empty()) {
            const int st = rad_dev_set(ranks[0].device);
            if (st < 0) {
                fini(ranks);
                return st;
            }
        }
        return RAD_OK;
    }

    template <class RankT>
    void fini(const std::vector<RankT>& ranks) {
        for (size_t r = 0; r < dev.size(); ++r)
            if (dev[r]) {
                if (r < ranks.size()) rad_dev_set(ranks[r].device);
                rad_dev_free(dev[r], RAD_MEM_DEVICE);
            }
        dev.clear();
        if (!ranks.empty()) rad_dev_set(ranks[0].device);
        if (host) rad_dev_free(host, RAD_MEM_HOST_PINNED);
        host = nullptr;
        bytes = 0;
    }

    template <class RankT>
    int upload(const StagingRegion* reg, int n, const std::vector<RankT>& ranks, int* fatal) const {
        for (size_t r = 0; r < ranks.size(); ++r)
            for (int g = 0; g < n; ++g) {
                if (reg[g].used <= 0) continue;
                const int st = rad_memcpy_async((char*)dev[r] + reg[g].off, host + reg[g].off,
                                                reg[g].used, ranks[r].stream);
                if (st < 0) {
                    if (fatal) *fatal = st;
                    return st;
                }
            }
        return RAD_OK;
    }

    template <class T> T* hptr(const StagingRegion& r) const {
        return reinterpret_cast<T*>(host + r.off);
    }
    template <class T> T* dptr(int rank, const StagingRegion& r) const {
        return reinterpret_cast<T*>((char*)dev[(size_t)rank] + r.off);
    }
};

}  /* namespace gen */
}  /* namespace rad */
