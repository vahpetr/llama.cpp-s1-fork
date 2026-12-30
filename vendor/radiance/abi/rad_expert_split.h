/* rad_expert_split.h -- how many routed experts each rank holds, for a model that gives each rank
 * whole experts (expert parallelism: MoeQ::Config::n_expert and expert_base).
 *
 * Header-only C++ shared by the core and the architecture plugins (both see abi/ through
 * radiance::abi), not one of the C ABI struct headers: the core must agree with the plugins on the
 * split and on the routed-expert kernels' contract, and abi/ is the one interface directory they
 * share. (It lived in arch/common/, which the core may not reach into.)
 *
 * By default every rank holds n_expert / world. `list` (RadBuildCtx::expert_split, the
 * `expert-split` setting) gives every rank's count instead, comma-separated in rank order
 * ("108,84,108,84"): whole experts, in steps of `step` (2 where the block's quantised GEMM takes two
 * tables by parity, which is what MoeQ does), summing to the model's. The router is replicated
 * and each rank sorts only the slots in its own range, so the ranks need not hold equal runs.
 *
 * It is for a machine whose cards are not on equal links: a rank given few enough experts holds
 * all of them in VRAM, so none is streamed to it over its link, and the ranks on the faster links
 * take the rest. What the counts should be depends on the links and on what a card holds, so the
 * deployment states them. Which card each rank runs on the engine picks itself
 * (core/rank_cards.h): the ranks with the most experts take the widest links.
 *
 * A list that does not fit the model or the world is refused, not ignored: the function returns
 * false with *given true, and the caller stops the start, naming the list. A rank at or past
 * `world` (a shape probe) takes rank 0's run. */
#pragma once
#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

inline bool rad_expert_split(int64_t n_expert, int world, int rank, int step, const char* list,
                             int64_t* n, int64_t* base, bool* given) {
    if (given) *given = false;
    if (step < 1) step = 1;
    if (rank < 0 || rank >= world) rank = 0;
    if (!list || !*list || world <= 1) {
        *n = world > 0 ? n_expert / world : n_expert;
        *base = rank * *n;
        return world <= 1 || (n_expert % world == 0 && *n % step == 0);
    }
    if (given) *given = true;
    std::vector<int64_t> v;
    for (const char* p = list;;) {
        if (*p < '0' || *p > '9') return false;
        char* end = nullptr;
        errno = 0;
        const long long x = std::strtoll(p, &end, 10);
        if (end == p || errno == ERANGE) return false;
        v.push_back((int64_t)x);
        if (!*end) break;
        if (*end != ',') return false;
        p = end + 1;
    }
    int64_t sum = 0;
    for (int64_t x : v) {
        if (x < step || x % step || x > INT64_MAX - sum) return false;
        sum += x;
    }
    if ((int)v.size() != world || sum != n_expert) return false;
    *n = v[(size_t)rank];
    *base = 0;
    for (int r = 0; r < rank; ++r) *base += v[(size_t)r];
    return true;
}

/* The per-rank expert counts a routed-expert grouped GEMM accepts. These are the grouped MXFP4
 * expert GEMM's (moe_gemm_mxfp4a8, libr4d/r4d_moe_mxfp4.hip and libhalo/halo_moe_mxfp4.hip), which
 * refuses at issue when `n_expert < 2`, `n_expert > 512`, or `top_k > n_expert`: it tiles the
 * step's rows by `top_k`, so a rank holding fewer experts than a token routes to cannot be served.
 * Named here as a contract rather than hard-coded in the core, so an architecture whose GEMM differs
 * reports its own (rad_expert_split_kernel_refusal takes these). */
struct RadExpertLimits {
    int64_t least      = 2;     /* at least this many experts on a rank */
    int64_t most       = 512;   /* at most this many */
    bool    needs_topk = true;  /* a rank needs at least top_k experts */
};
/* The grouped quantised MoE GEMM every routed-expert architecture here uses. */
inline constexpr RadExpertLimits kRadExpertLimitsGroupedGemm{};

/* Why a configured `expert-split` names a per-rank expert count no routed-expert kernel accepts.
 * That refusal otherwise arrives on the first request, in the middle of a step, and the rank that
 * did not refuse waits in the all-reduce (a 2-rank world hung and the watchdog exited). Returned
 * here instead as a sentence naming the rank, its count and the rule -- with a hint that matches the
 * rule (raise to the least, or lower to the most) -- or an empty string when every rank's count is
 * accepted. A list that does not parse is the block's own refusal (rad_expert_split above), so it is
 * not repeated here. */
inline std::string rad_expert_split_kernel_refusal(int64_t n_expert, int world, int64_t top_k,
                                                   int step, const char* list,
                                                   RadExpertLimits lim = {}) {
    if (!list || !*list || world <= 0 || n_expert <= 0) return std::string();
    for (int r = 0; r < world; ++r) {
        int64_t n = 0, base = 0;
        bool given = false;
        if (!rad_expert_split(n_expert, world, r, step, list, &n, &base, &given) || !given)
            return std::string();   /* not a list this parses: the block reports it */
        const bool too_few  = n < lim.least;
        const bool too_many = n > lim.most;
        const bool short_topk = !too_few && !too_many && lim.needs_topk && top_k > n;
        if (!too_few && !too_many && !short_topk) continue;
        std::string why = "--expert-split '" + std::string(list) + "': rank " + std::to_string(r) +
                          " would hold " + std::to_string(n) + " routed experts, and a ";
        if (too_few)
            why += "routed-expert GEMM needs at least " + std::to_string(lim.least) +
                   " experts on a rank; give every rank at least " + std::to_string(lim.least) +
                   " experts";
        else if (too_many)
            why += "routed-expert GEMM takes at most " + std::to_string(lim.most) +
                   " experts on a rank; give every rank at most " + std::to_string(lim.most) +
                   " experts";
        else
            why += "rank holding fewer experts than the model routes to (top_k " +
                   std::to_string(top_k) + ") cannot serve the tokens routed to it; give every "
                   "rank at least " + std::to_string(top_k) + " experts (the model's top_k)";
        return why;
    }
    return std::string();
}
