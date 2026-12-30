/* rank_cards.h -- which card each tensor-parallel rank runs on when the ranks' loads differ.
 *
 * `expert-split` gives the ranks uneven runs of routed experts (rad_expert_split.h): a rank given
 * few enough holds them all in VRAM and streams none over its link, while the others read their
 * off-card experts from the host pool every step. That pays only if the light rank sits on the
 * narrow link. Rank i takes the i-th card given, so a split alone can put the heaviest rank on the
 * narrowest link, and nothing about the split says which card is which. The engine pairs them
 * instead: the ranks with the most experts take the cards with the widest links.
 *
 * It moves only the ranks that sit on the wrong class of link. Cards whose links are equal are
 * interchangeable, so equal links, an even split or a split already paired leave every rank where
 * it was. It does nothing unless every card is the same chip with the same VRAM: only then is a
 * rank's work the same on any of them, and otherwise the split may have been chosen for the VRAM.
 *
 * Output does not change. A rank computes the same thing on any card of the same chip, the
 * reductions run in ascending rank order, and only the card under a rank moves, never its number.
 */
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

struct RankCard {
    int64_t     link = -1;   /* the narrowest hop's rated rate (rad_link_rate); <= 0 unknown */
    std::string chip;        /* what a rank's work depends on: the target and the VRAM */
};

/* A hop's rated rate, tenths of GT/s times lanes, from sysfs's "32.0 GT/s PCIe" and a width; -1
 * when either is unreadable. Only the ratio between cards matters. */
inline int64_t rad_link_rate(const std::string& speed, int width) {
    char* end = nullptr;
    const double gts = std::strtod(speed.c_str(), &end);
    if (end == speed.c_str() || gts <= 0 || width <= 0) return -1;
    return (int64_t)(gts * 10 + 0.5) * width;
}

/* The card each rank takes: `order[r]` indexes `cards`. The given order (order[r] == r) when the
 * split does not parse into one count a card, when the counts are all equal, when a link is
 * unknown, or when the cards are not all the same chip. */
inline std::vector<int> rad_rank_cards(const std::string& split, const std::vector<RankCard>& cards) {
    const int n = (int)cards.size();
    std::vector<int> order((size_t)n);
    for (int i = 0; i < n; ++i) order[(size_t)i] = i;
    std::vector<int64_t> share;
    for (const char* p = split.c_str(); *p;) {
        char* end = nullptr;
        const long long x = std::strtoll(p, &end, 10);
        if (end == p || (*end && *end != ',')) return order;
        share.push_back(x);
        p = *end ? end + 1 : end;
    }
    if ((int)share.size() != n || n < 2) return order;
    if (std::all_of(share.begin(), share.end(), [&](int64_t x) { return x == share[0]; })) return order;
    for (const RankCard& c : cards)
        if (c.link <= 0 || c.chip.empty() || c.chip != cards[0].chip) return order;

    /* Ranks heaviest first and cards widest first, ties in the given order. The k-th heaviest rank
     * takes a card from the k-th widest card's class of equal links. Within a class, a rank whose
     * given card is in it keeps that card, and the others take the rest in ascending order, so only
     * the ranks on the wrong class of link move. */
    std::vector<int> rk = order, cd = order;
    std::stable_sort(rk.begin(), rk.end(), [&](int a, int b) { return share[(size_t)a] > share[(size_t)b]; });
    std::stable_sort(cd.begin(), cd.end(), [&](int a, int b) { return cards[(size_t)a].link > cards[(size_t)b].link; });
    for (size_t k = 0; k < cd.size();) {
        size_t e = k;
        while (e < cd.size() && cards[(size_t)cd[e]].link == cards[(size_t)cd[k]].link) ++e;
        std::vector<int> rs(rk.begin() + (ptrdiff_t)k, rk.begin() + (ptrdiff_t)e);
        std::vector<int> cs(cd.begin() + (ptrdiff_t)k, cd.begin() + (ptrdiff_t)e);
        std::sort(rs.begin(), rs.end());
        std::sort(cs.begin(), cs.end());
        std::vector<int> move, free_cards;
        for (int r : rs)
            if (!std::binary_search(cs.begin(), cs.end(), r)) move.push_back(r);
        for (int c : cs)
            if (!std::binary_search(rs.begin(), rs.end(), c)) free_cards.push_back(c);
        for (size_t i = 0; i < move.size(); ++i) order[(size_t)move[i]] = free_cards[i];
        k = e;
    }
    return order;
}
