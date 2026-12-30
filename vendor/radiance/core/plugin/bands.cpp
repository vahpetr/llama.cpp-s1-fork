/* bands.cpp -- the bucket table. spec.md §2.2.
 *
 * A parameter may be declared as a range, because some parameters belong to the batch rather
 * than the model. M is the main one: a GEMM sees one row at decode, 64 at a speculative verify
 * and thousands in a prefill chunk, and libr4d has a different kernel for each band. Resolving
 * once at M = max_tok would run the prefill kernel at M = 1.
 *
 * The bucket boundaries are the candidate kernels' own constraint values. There is no
 * power-of-two ladder or bucket-count policy here.
 */
#include "registry.h"

#include <algorithm>
#include <cstdlib>
#include <string>

namespace rad {

namespace {

/* The DIV a row places on the ranged parameter, or the least common multiple of several; 0 when
 * it places none. */
int64_t ranged_div(const KernelRow* r, std::string_view key) {
    if (!r || !r->info || key.empty()) return 0;
    int64_t d = 0;
    for (int i = 0; i < r->info->n_constraints; ++i) {
        const RadConstraint& c = r->info->constraints[i];
        if (c.op != RAD_C_DIV || !c.key || key != c.key || c.ival <= 1) continue;
        int64_t a = d ? d : 1, b = c.ival;
        while (b) { const int64_t t = a % b; a = b; b = t; }
        d = (d ? d : 1) / a * c.ival;
    }
    return d;
}

/* "M <= 64" for the first band, "M in (16, 64]" for a later one, so the printed table does not
 * read as overlapping. */
std::string band_span(std::string_view key, int64_t lo_excl, int64_t hi, bool first) {
    if (hi == INT64_MAX) return std::string("any shape");   /* the op has no ranged parameter */
    if (first) return fmt("%.*s <= %lld", (int)key.size(), key.data(), (long long)hi);
    return fmt("%.*s in (%lld, %lld]", (int)key.size(), key.data(), (long long)lo_excl,
               (long long)hi);
}

}  /* namespace */

std::vector<Band> Registry::build_bands(std::string_view op, std::string_view ranged_key,
                                        int64_t lo, int64_t hi, const Geometry& base,
                                        const RowFilter* accept) {
    std::vector<Band> out;

    /* No ranged parameter: one band covering everything. hi is INT64_MAX, not the declared value,
     * so the issue path's band scan finds it for any issue count. */
    if (ranged_key.empty()) {
        lo = 0;
        hi = INT64_MAX;
    } else if (hi < lo) {
        RAD_WARN("op '%s' declares the empty range %s in [%lld, %lld]; resolving the single value "
                 "%lld", std::string(op).c_str(), std::string(ranged_key).c_str(),
                 (long long)lo, (long long)hi, (long long)lo);
        hi = lo;
    }

    /* The union of the LE, GE and EQ values that candidate kernels from `orders` (every plugin
     * when it is empty) and both domains place on the ranged parameter: boundaries belong to the
     * candidate set, not to the kernel that wins a band. An IN on the ranged parameter lists its
     * values, each an EQ with a band of its own, so the row wins only values it serves. A DIV is
     * not an interval and cuts no edge: a row with one is resolved at a band's upper bound, which
     * it divides, and the band records the divisor so the issue path refuses a value inside it
     * the row does not serve (Resolved::ranged_div). */
    auto collect = [&](const std::vector<int>& orders) {
        std::vector<int64_t> bounds;
        auto add = [&](int64_t b) {
            if (b >= lo && b < hi) bounds.push_back(b);   /* clamped to the declared range; hi
                                                           * closes the last band, appended below */
        };
        if (!ranged_key.empty()) {
            if (const std::vector<const KernelRow*>* rows = rows_for(op)) {
                for (const KernelRow* r : *rows) {
                    if (!orders.empty() &&
                        std::find(orders.begin(), orders.end(), r->plugin_order) == orders.end())
                        continue;
                    for (int i = 0; i < r->info->n_constraints; ++i) {
                        const RadConstraint& c = r->info->constraints[i];
                        if (!c.key || ranged_key != c.key) continue;
                        switch (c.op) {
                            case RAD_C_LE: add(c.ival);     break;
                            /* A kernel that starts at v ends the band below it at v-1. */
                            case RAD_C_GE: add(c.ival - 1); break;
                            /* An EQ needs both edges, so its value gets a band of its own. */
                            case RAD_C_EQ: add(c.ival - 1); add(c.ival); break;
                            case RAD_C_IN:
                                for (std::string_view tok : split_ws(c.sval ? c.sval : "")) {
                                    const std::string t(tok);
                                    char* end = nullptr;
                                    const long long v = std::strtoll(t.c_str(), &end, 10);
                                    if (end && *end == '\0' && end != t.c_str()) {
                                        add(v - 1); add(v);
                                    }
                                }
                                break;
                            default: break;
                        }
                    }
                }
            }
        }
        std::sort(bounds.begin(), bounds.end());
        bounds.erase(std::unique(bounds.begin(), bounds.end()), bounds.end());
        bounds.push_back(hi);
        return bounds;
    };

    struct PendingRecord {
        int            domain = 0;
        Geometry       geom;
        SelectionTrace trace;
    };

    /* Each band is resolved at its upper bound, in both domains: the upper bound is the band's
     * worst case, so a kernel that serves it serves the whole band. `won` collects the plugin
     * orders that supplied a row (either domain), for the fixed point below. Selection recording
     * is deferred when `recs` is supplied so only the converged bands enter the selection table. */
    auto assemble = [&](const std::vector<int64_t>& bounds, std::vector<int>& won,
                        std::vector<PendingRecord>* recs, bool record) {
        std::vector<Band> bands;
        int64_t prev = lo - 1;
        for (size_t i = 0; i < bounds.size(); ++i) {
            Band b;
            b.hi = bounds[i];

            Geometry g = base;
            if (!ranged_key.empty()) g.set_i(ranged_key, b.hi);

            SelectionTrace t;
            for (int dom = 0; dom < RAD_N_DOMAINS; ++dom) {
                b.dom[dom] = resolve(op, g, dom, &t, accept, record);
                if (recs) recs->push_back({ dom, g, t });
                if (!b.dom[dom]) b.miss[dom] = t.reason;
                else {
                    b.dom[dom].ranged_div = ranged_div(b.dom[dom].row, ranged_key);
                    const int ord = b.dom[dom].row->plugin_order;
                    if (std::find(won.begin(), won.end(), ord) == won.end()) won.push_back(ord);
                }
            }

            b.span = band_span(ranged_key, prev, b.hi, i == 0);
            if (!b.dom[RAD_DOMAIN_HOST])
                b.miss[RAD_DOMAIN_HOST] += "; site 'host' is unavailable for this band";
            bands.push_back(std::move(b));
            prev = bounds[i];
        }
        return bands;
    };

    /* Without a ranged key there is a single band at INT64_MAX; no boundary narrowing applies. */
    if (ranged_key.empty()) {
        std::vector<int> won;
        return assemble({ hi }, won, nullptr, true);
    }

    /* The hierarchy is absolute (select.cpp: the scan stops at the first plugin with a match), so
     * a plugin ordered behind one that already serves a shape can never win it there. A boundary
     * only such a plugin declares must not cut the band: the cut moves the geometry every band
     * resolves at, and that geometry is the tune cache's key (select.cpp's geom_key,
     * tunecache.h), so a loaded plugin that wins nothing would invalidate tuned rows for shapes
     * its constraints carve out. libhalo's gemm_nt tiled row starts at M = 65 and split libr3d's
     * M 17..2048 band in two; the new M 17..64 band keyed at M = 64 and missed the rows measured
     * at M = 2048, so a plugin set that ran the same kernels ran a different tuned `impl`.
     *
     * First pass: every plugin cuts, as before. Then rebuild with only the plugin orders that won
     * a band, until that set or its boundary set is stable. A band's winner depends only on the
     * geometry it is resolved at, never on the boundary set, so dropping a boundary cannot move
     * an existing winner: the winner set only shrinks, and each unstable pass drops at least one
     * order, so the loop ends within the number of plugins. Only the converged bands are recorded
     * in the selection table. */
    std::vector<int> orders, won;
    std::vector<int64_t> bounds = collect(orders);
    std::vector<PendingRecord> recs;
    out = assemble(bounds, won, &recs, false);
    for (size_t pass = 0; pass <= plugins().size() && !won.empty(); ++pass) {
        std::sort(won.begin(), won.end());
        won.erase(std::unique(won.begin(), won.end()), won.end());
        if (won == orders) break;
        std::vector<int64_t> next_bounds = collect(won);
        if (next_bounds == bounds) break;
        orders = std::move(won);
        bounds = std::move(next_bounds);
        won.clear();
        recs.clear();
        out = assemble(bounds, won, &recs, false);
    }
    const std::string op_s(op);
    for (const PendingRecord& pr : recs)
        record_(op_s, pr.domain, pr.geom, pr.trace);

    /* No device kernel is fatal. No host kernel only removes host-site execution for this op;
     * its weights may still live in the host and SSD tiers and stage to the device (§5.1).
     *
     * Neither is reported here: this runs once per declared op (64 times for the same op on a
     * 64-layer model). Declare always completes, and Builder collects the bands' miss strings and
     * reports once per graph (§3.1), a hole in a range as that band. */
    return out;
}

}  /* namespace rad */
