/* rad_expert_order.h -- a layer's expert labels when its experts are stored at more than one rate and
 * every rank holds whole experts.
 *
 * MoeQ serves one rate (a code width, or an expert width: MoeQ::same_serve) with one grouped GEMM, so
 * a rate must be a single run of labels on each rank, and its two parity tables want an even count.
 * expert_order_by_rate deals each rate's experts to the ranks in pairs: a rank's share of every rate
 * is within a pair of the others', so its bytes and its launches are too. A pair is a hot expert and a
 * cold one (the hottest left with the coldest left), dealt to the rank with the least traffic so
 * far: two hot experts are never tied to one rank. Label j of the layer is then model expert
 * order[j], and rank r's window [base[r], base[r] + count[r]) holds its experts rate by rate.
 */
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace rad::arch {

/* `rate`: each model expert's rate, numbered from 0 (MoeQ::rate_groups). `share`: its traffic, or
 * null when nothing is known. `base`/`count`: each rank's label window; the windows must tile the
 * experts in rank order. False when they do not. */
inline bool expert_order_by_rate(const std::vector<int>& rate, const float* share,
                                 const std::vector<int64_t>& base,
                                 const std::vector<int64_t>& count, std::vector<int32_t>* order) {
    const size_t n = rate.size(), world = base.size();
    if (!order || n == 0 || world == 0 || count.size() != world) return false;
    int64_t at = 0;
    for (size_t r = 0; r < world; ++r) {
        if (base[r] != at || count[r] < 0) return false;
        at += count[r];
    }
    if (at != (int64_t)n) return false;
    int n_rate = 0;
    for (const int t : rate) {
        if (t < 0) return false;
        n_rate = std::max(n_rate, t + 1);
    }

    const auto heat = [&](int32_t e) { return share ? (double)share[e] : 0.0; };
    std::vector<std::vector<int32_t>> held(world);
    std::vector<double> load(world, 0.0);
    for (int t = 0; t < n_rate; ++t) {
        std::vector<int32_t> es, deal;
        for (size_t e = 0; e < n; ++e)
            if (rate[e] == t) es.push_back((int32_t)e);
        std::stable_sort(es.begin(), es.end(),
                         [&](int32_t a, int32_t b) { return heat(a) > heat(b); });
        for (size_t i = 0, lo = 0, hi = es.size(); i < es.size(); ++i)   /* hot, cold, hot, ... */
            deal.push_back(i % 2 ? es[--hi] : es[lo++]);
        es.swap(deal);
        std::vector<int64_t> of_rate(world, 0);
        /* The rank with room for `need` more: fewest of this rate, then fewest in all, then the
         * least traffic, then the lowest rank. */
        const auto pick = [&](int64_t need) {
            int best = -1;
            for (size_t r = 0; r < world; ++r) {
                if ((int64_t)held[r].size() + need > count[r]) continue;
                if (best < 0) { best = (int)r; continue; }
                const size_t b = (size_t)best;
                if (of_rate[r] != of_rate[b]) { if (of_rate[r] < of_rate[b]) best = (int)r; }
                else if (held[r].size() != held[b].size()) {
                    if (held[r].size() < held[b].size()) best = (int)r;
                } else if (load[r] < load[b]) best = (int)r;
            }
            return best;
        };
        for (size_t i = 0; i < es.size();) {
            int64_t take = i + 1 < es.size() ? 2 : 1;
            int r = pick(take);
            if (r < 0 && take == 2) r = pick(take = 1);
            if (r < 0) return false;
            for (int64_t k = 0; k < take; ++k, ++i) {
                held[(size_t)r].push_back(es[i]);
                load[(size_t)r] += heat(es[i]);
            }
            of_rate[(size_t)r] += take;
        }
    }
    order->clear();
    order->reserve(n);
    for (const auto& h : held) order->insert(order->end(), h.begin(), h.end());
    return order->size() == n;
}

}  /* namespace rad::arch */
