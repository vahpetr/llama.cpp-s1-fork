#pragma once

#include "ggml-backend.h"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

// [TAG_MOE_BANK_PLACEMENT] Cap individual tensors inside the MoE cache budget.
// Placement is per existing (device, tensor layout) group. Positions refer to
// its list of canonical physical layers, not to the model's virtual layer IDs.
namespace llama_moe_banks {

inline uint64_t parse_limit(const char * value) {
    if (!value || !*value) {
        return 0;
    }
    const char * end = value + std::strlen(value);
    uint64_t bytes = 0;
    const auto parsed = std::from_chars(value, end, bytes);
    if (parsed.ec != std::errc() || parsed.ptr != end || bytes > SIZE_MAX) {
        throw std::runtime_error("invalid LLAMA_MOE_CACHE_BANK_BYTES");
    }
    return bytes;
}

inline uint64_t limit_for(ggml_backend_dev_t dev, uint64_t requested) {
    // buft_get_max_size can be a batching hint. A single tensor is indivisible.
    auto reg = ggml_backend_dev_backend_reg(dev);
    auto query = (ggml_backend_dev_get_tensor_limit_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_tensor_limit");
    const uint64_t limit = query ? query(dev) : 0;
    if (!limit) {
        throw std::runtime_error("MoE bank limit is unavailable on this device");
    }
    return std::min(requested, limit);
}

struct layout {
    int32_t n_layer;
    int32_t n_expert;
    int32_t n_used;
    int32_t n_zero;
    uint64_t alignment;
    uint64_t limit;
    uint64_t budget;
    uint64_t n_scalar;
    std::vector<uint64_t> strides; // one per projection and per bank of scales
};

struct part {
    int32_t first;
    int32_t count;
    int32_t slots;
};

constexpr int32_t max_groups = 128;
constexpr uint64_t max_keys = 4*1024*1024; // bound the additional per-group ClassLRU state

// Sum the aligned allocations of one group. Every bank has a spare row
// after the zero slots. A zero return means the shape cannot be allocated.
inline uint64_t cost(const layout & g, int32_t slots) {
    const uint64_t rows = uint64_t(slots) + g.n_zero + 1;
    const uint64_t cap = g.limit - g.limit % g.alignment;
    uint64_t total = 0;
    for (uint64_t stride : g.strides) {
        if (!stride || stride > cap/rows) {
            return 0;
        }
        const uint64_t bytes = ((stride*rows - 1)/g.alignment + 1)*g.alignment;
        if (bytes > g.budget - total) {
            return 0;
        }
        total += bytes;
    }
    return total;
}

inline std::vector<part> plan(const layout & g) {
    if (g.n_layer < 1 || g.n_used < 1 || g.n_expert < g.n_used || g.n_zero < 0 || g.n_zero > 64 ||
        uint64_t(g.n_layer)*g.n_expert > max_keys || !g.alignment || (g.alignment & (g.alignment - 1)) ||
        g.alignment < sizeof(float) || g.limit < g.alignment || g.n_scalar > g.budget/g.alignment ||
        g.strides.empty() || g.strides.size() > 12) {
        throw std::runtime_error("invalid or excessive MoE bank layout");
    }

    // Scalar scales occur once per layer, regardless of the partition.
    const uint64_t budget = g.budget - g.n_scalar*g.alignment;
    std::vector<part> best;
    int32_t best_slots = 0;
    for (int32_t k = 1; k <= std::min(max_groups, g.n_layer); ++k) {
        const int32_t per = g.n_layer/k;
        const int32_t extra = g.n_layer%k;
        const int32_t small = per*g.n_expert;
        const int32_t large = small + (extra ? g.n_expert : 0);

        // At most two layer counts. Find the largest common slot count that
        // fits, saturating the shorter groups first. Then spend the remainder.
        auto fits = [&](int32_t slots, uint64_t & used) {
            const uint64_t a = cost(g, slots);
            const uint64_t b = slots > small ? cost(g, small) : a;
            if (!a || !b || a > budget/std::max(1, extra)) {
                return false;
            }
            used = a*extra;
            if (b > (budget - used)/(k - extra)) {
                return false;
            }
            used += b*(k - extra);
            return true;
        };
        uint64_t used = 0;
        int32_t lo = g.n_used;
        int32_t hi = large;
        if (!fits(lo, used)) {
            break;
        }
        while (lo < hi) {
            const int32_t mid = lo + (hi - lo + 1)/2;
            uint64_t next;
            if (fits(mid, next)) {
                lo = mid;
                used = next;
            } else {
                hi = mid - 1;
            }
        }
        int32_t plus = 0;
        if (lo < large) {
            const uint64_t a = cost(g, lo);
            const uint64_t b = cost(g, lo + 1);
            if (b > a) {
                plus = (int32_t) std::min<uint64_t>(lo < small ? k : extra, (budget - used)/(b - a));
            }
        }
        const int32_t total = extra*lo + (k - extra)*std::min(small, lo) + plus;
        if (total > best_slots) {
            best_slots = total;
            best.clear();
            int32_t first = 0;
            for (int32_t i = 0; i < k; ++i) {
                const int32_t count = per + (i < extra);
                best.push_back({ first, count, std::min(count*g.n_expert, lo) + (i < plus) });
                first += count;
            }
        }
        if (best_slots == g.n_layer*g.n_expert) {
            break;
        }
    }
    if (best.empty()) {
        throw std::runtime_error("MoE banks cannot hold a single selection");
    }
    return best;
}

// Both the fixed banks and their zero-offset views are contiguous. Only
// the view, which excludes the final spare, is used as a matrix operand.
inline ggml_tensor * view(ggml_context * ctx, ggml_tensor * bank) {
    return ggml_view_3d(ctx, bank, bank->ne[0], bank->ne[1], bank->ne[2] - 1, bank->nb[1], bank->nb[2], 0);
}

inline void upload(ggml_backend_t backend, ggml_tensor * bank, const ggml_tensor * src,
                   int32_t expert, int32_t slot, size_t count) {
    GGML_ASSERT(src->nb[2] == bank->nb[2] && expert >= 0 && slot >= 0 && count > 0);
    GGML_ASSERT(expert < src->ne[2] && count <= size_t(src->ne[2] - expert));
    GGML_ASSERT(slot < bank->ne[2] - 1 && count <= size_t(bank->ne[2] - 1 - slot));
    ggml_backend_tensor_set_async(backend, bank, (const uint8_t *) src->data + expert*src->nb[2],
                                  slot*bank->nb[2], count*bank->nb[2]);
}

} // namespace llama_moe_banks
