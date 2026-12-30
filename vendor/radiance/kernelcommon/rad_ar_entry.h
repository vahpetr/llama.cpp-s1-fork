/* rad_ar_entry.h -- shared host all-reduce orchestration for libr4d, libhalo, and libr3d.
 *
 * Pure host C++ (zero GPU device code): rendezvous, peer pointer exchange, link-arena allocation,
 * init/fini, and dispatch shims. Included by r4d_ar_entry.hip, halo_ar_entry.hip, and
 * r3dh_ar_entry.hip after defining:
 *   RAD_AR_PFX        lowercase prefix (r4d, halo, r3dh)
 *   RAD_AR_UPFX       uppercase prefix (R4D, HALO, R3DH)
 *   RAD_AR_TAG        log tag string ("r4d", "halo", "r3dh")
 *   RAD_AR_LINK_T     link struct type (R4DArLink, HaloArLink, R3dhArLink)
 *   RAD_AR_AR8SET_T   ar8 settings type (R4DAr8Settings, HaloAr8Settings, R3dhAr8Settings)
 *   RAD_AR_CFG_T      ar cfg type (R4dArCfg, HaloArCfg, R3dhArCfg)
 *   RAD_AR_EXTENDED   1 for libr4d (multi-group rv, my_stage, coded/chain, mhc, traffic),
 *                     0 for libhalo / libr3d.
 */
#ifndef RAD_AR_ENTRY_H
#define RAD_AR_ENTRY_H

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <vector>

#define RAD_AR_CAT2(a, b) a##_##b
#define RAD_AR_CAT(a, b)  RAD_AR_CAT2(a, b)
#define RAD_AR_FN(name)   RAD_AR_CAT(RAD_AR_PFX, name)
#define RAD_AR_SYM(name)  RAD_AR_CAT(RAD_AR_UPFX, name)


static_assert(RAD_AR_SYM(AR_TWOSHOT_WIDE_MAX_ELEMS) == 268435456,
#if RAD_AR_EXTENDED
              "r4d_rows.cpp restates this bound; libr4d changed it");
#else
              "halo_rows.cpp restates this bound; libhalo changed it");
#endif
static_assert(RAD_AR_SYM(MAX_RANKS) == 8, "the 8-rank entry point names exactly seven peers");

/* ------------------------------------------------------------------ throw conversion
 *
 * The all-reduce entry points throw; the ABI returns error codes, so every call is wrapped. The
 * shim pre-checks everything the entry points throw about, so an escaping throw is a library or
 * device fault: it becomes RAD_E_DEVICE and is printed once. An allocation the card or host could
 * not make (std::bad_alloc, HIPOK's out of memory) is RAD_E_NOMEM instead: a load beside another
 * may find the room once that one is in. */
static int rad_ar_caught(const char* who, const char* what, int code = RAD_E_DEVICE) {
    static bool said = false;
    if (!said) {
        said = true;
        std::fprintf(stderr, "[" RAD_AR_TAG "] %s threw: %s\n", who, what ? what : "(null)");
    }
    return code;
}

#define RAD_AR_TRY(who, ...)                                                       \
    do {                                                                           \
        try { __VA_ARGS__; }                                                       \
        catch (const std::bad_alloc&) {                                            \
            return rad_ar_caught(who, "out of memory", RAD_E_NOMEM);               \
        }                                                                          \
        catch (const std::exception& e_) { return rad_ar_caught(who, e_.what()); } \
        catch (...) { return rad_ar_caught(who, "unknown exception"); }            \
    } while (0)

#define RAD_AR_TRY_BEGIN try {
#define RAD_AR_TRY_END(who)                                                        \
    } catch (const std::bad_alloc&) {                                              \
        return rad_ar_caught(who, "out of memory", RAD_E_NOMEM);                   \
    } catch (const std::exception& e_) { return rad_ar_caught(who, e_.what()); }   \
      catch (...) { return rad_ar_caught(who, "unknown exception"); }

/* ------------------------------------------------------------------ the rendezvous */

namespace {

struct Rendezvous {
    std::mutex              m;
    std::condition_variable cv;
    uint32_t arrived_mask = 0;
    int  epoch   = 0;
    long scratch[RAD_AR_SYM(MAX_RANKS)] = { 0 };
    long flags  [RAD_AR_SYM(MAX_RANKS)] = { 0 };
    long seq    [RAD_AR_SYM(MAX_RANKS)] = { 0 };
    int  dev    [RAD_AR_SYM(MAX_RANKS)] = { 0 };
    /* Each rank's card's link, which the eight-rank two-shot's weights are derived from. */
    RAD_AR_LINK_T ar8_link[RAD_AR_SYM(MAX_RANKS)];
    int  failed = 0;
    int  failed_epoch = -1;
};

#if RAD_AR_EXTENDED
/* One rendezvous per tensor-parallel group. Several engines may run in one process
 * (docs/MULTIMODEL.md), each with its own ranks 0..world-1, so the ranks that meet are the ranks of
 * one group: the core names it in init's `tp_group` parameter (absent, the one group 0). Entries
 * live for the process; a group's id is reused only by a later engine with the same ranks. */
std::mutex                                       g_rv_mu;
std::map<long long, std::unique_ptr<Rendezvous>> g_rvs;

Rendezvous& rv_for(long long group) {
    std::lock_guard<std::mutex> lk(g_rv_mu);
    std::unique_ptr<Rendezvous>& r = g_rvs[group];
    if (!r) r.reset(new Rendezvous());
    return *r;
}
#else
Rendezvous g_rv;
#endif

/* Sense-reversing barrier on a monotone epoch, so a rank that wakes and re-enters for the next
 * instance cannot be counted twice. Per-rank bitmask arrival prevents a failing rank from
 * advancing the epoch by itself across retries. A rank that fails before reaching a barrier calls
 * rv_fail_impl() so peers wake immediately instead of holding VRAM for the 60 s timeout. */
int rv_barrier_impl(Rendezvous& rv, int rank, int world) {
    if (world <= 0 || world > RAD_AR_SYM(MAX_RANKS) || rank < 0 || rank >= world)
        return RAD_E_INVAL;
    const uint32_t bit = 1u << (unsigned)rank;
    const uint32_t all = (1u << (unsigned)world) - 1u;
    std::unique_lock<std::mutex> lk(rv.m);
    const int e = rv.epoch;
    rv.arrived_mask |= bit;
    if (rv.arrived_mask == all) {
        const bool bad = rv.failed != 0;
        if (bad) rv.failed_epoch = e;
        rv.arrived_mask = 0;
        rv.failed = 0;
        rv.epoch++;
        rv.cv.notify_all();
        return bad ? RAD_E_STATE : RAD_OK;
    }
    const bool ok = rv.cv.wait_for(lk, std::chrono::seconds(60),
                                   [&] { return rv.epoch != e; });
    /* A rank that gave up takes its arrival back: a peer that failed before arriving would
     * otherwise leave it counted, and the group's next engine (its id is reused) would be released
     * one rank early. */
    if (!ok) {
        rv.arrived_mask &= ~bit;
        return RAD_E_STATE;
    }
    return rv.failed_epoch == e ? RAD_E_STATE : RAD_OK;
}

void rv_fail_impl(Rendezvous& rv, int rank, int world) {
    if (world <= 0 || world > RAD_AR_SYM(MAX_RANKS) || rank < 0 || rank >= world) return;
    const uint32_t bit = 1u << (unsigned)rank;
    const uint32_t all = (1u << (unsigned)world) - 1u;
    std::lock_guard<std::mutex> lk(rv.m);
    rv.failed = 1;
    rv.arrived_mask |= bit;
    if (rv.arrived_mask == all) {
        rv.failed_epoch = rv.epoch;
        rv.arrived_mask = 0;
        rv.failed = 0;
        rv.epoch++;
        rv.cv.notify_all();
    }
}

struct RvFailGuard {
    Rendezvous* rv;
    int         rank;
    int         world;
    RvFailGuard(Rendezvous& r, int rk, int w) : rv(&r), rank(rk), world(w) {}
    void disarm() { rv = nullptr; }
    ~RvFailGuard() { if (rv) rv_fail_impl(*rv, rank, world); }
};

#if RAD_AR_EXTENDED
int rv_barrier(Rendezvous& rv, int rank, int world) { return rv_barrier_impl(rv, rank, world); }
#else
int rv_barrier(int rank, int world) { return rv_barrier_impl(g_rv, rank, world); }
#endif

/* One resolved instance's view of the world: its own buffers and its peers', the latter in
 * ascending global rank with this rank removed (the order libr4d's wide entry points take). */
struct ArInst {
    int  rank = 0, world = 0;
#if RAD_AR_EXTENDED
    long long group = 0;      /* the tensor-parallel group it rendezvoused in (rv_for) */
    int       dev = -1;       /* HIP device ordinal owning my_scratch/locpack/my_stage */
    int       parked = 0;     /* 1 while my_scratch/locpack/my_stage are freed by ar_park */
    long      scratch_bytes = 0; /* VRAM bytes of my_scratch (0 when host-backed) */
    long      locpack_bytes = 0; /* VRAM bytes of locpack (0 for fp32) */
    long      stage_bytes = 0;   /* VRAM bytes of my_stage (2-rank host-mailbox only) */
#endif
    long my_scratch = 0, my_flags = 0, my_seq = 0, locpack = 0;
#if RAD_AR_EXTENDED
    /* A 2-rank host-mailbox instance's VRAM mirror of its slots, 0 otherwise (r4d_ar_seq.h). */
    long my_stage = 0;
#endif
    long peer_scratch[RAD_AR_SYM(MAX_PEERS)] = { 0 };
    long peer_flags  [RAD_AR_SYM(MAX_PEERS)] = { 0 };
    long slot_bytes = 0;      /* per-slot capacity, 16-byte aligned                  */
    long slot16     = 0;      /* the same in 16-byte words                           */
    long max_numel  = 0;      /* the declared bound the sizing was computed from     */
    long window     = 0;      /* elements an entry carries per launch (ar_window_elems) */
    int  whole      = 1;      /* its slot holds a whole message; 0: one window (ar_gates) */
    int  esize      = 2;
    int  dtype      = 0;      /* libr4d code: 0 bf16, 1 fp16, 2 fp32                 */
    int  max_blocks = 0;      /* what the flag array was sized for; a hard bound      */
    /* Block count a launch may use: a tuning, unlike the max_blocks capacity. Each block drives its
     * own flag handshake, so more blocks help only until the link saturates, then add round trips
     * (at a 2048-token chunk the capacity allows 936 blocks; 24 is used). */
    int  nb_cap     = 0;
    /* Exchange buffers: 0 in each rank's VRAM, written by peers over P2P; 1 in pinned host memory
     * each card reaches over its own link (see build). */
    int  host       = 0;
    long gate_ctr   = 0;      /* the blocks that have seen their peer's bytes land (r4d_ar_seq.h) */
    long tail_ctr   = 0;      /* two-shot tail arrival counters past gate_ctr (full maxb offset) */
    /* The eight-rank two-shot's per-rank shard weights (r4d_ar_shards.h), fixed at build so the
     * scratch was sized for them and a recorded launch keeps its table. */
    int  shard_weighted = 0;
    int  shard_w[RAD_AR_SYM(MAX_RANKS)] = { 0 };
    /* Its piece count, 0 for the size rule (r4d_ar8_auto_pieces); a launch's `pieces` parameter
     * overrides it. */
    int  pieces = 0;
    /* Messages under these sizes (elements) run even and in one piece, whatever is configured. */
    long long weights_min = RAD_AR_SYM(AR8_MIN_ELEMS_DEFAULT);
    long long pieces_min  = RAD_AR_SYM(AR8_MIN_ELEMS_DEFAULT);
};

/* A parameter that may be declared as a range: init gets one band's frozen geometry, and buffers
 * are sized for the band's upper bound. */
long long pgeti_hi(const RadParam* p, int n_p, const char* k, long long dflt) {
    if (!p || !k) return dflt;
    for (int i = 0; i < n_p; ++i) {
        if (!p[i].key || std::strcmp(p[i].key, k) != 0) continue;
        if (p[i].kind == RAD_P_INT)   return p[i].ival;
        if (p[i].kind == RAD_P_RANGE) return p[i].ihi;
    }
    return dflt;
}

long align16(long v) { return (v + 15) & ~15L; }
long align32(long v) { return (v + 31) & ~31L; }

/* The eight-rank two-shot's settings for the next build: the engine's defaults unless
 * r4d_ar8_test_settings set others. */
std::mutex     g_ar8_m;
RAD_AR_AR8SET_T g_ar8;

RAD_AR_AR8SET_T ar8_settings() {
    std::lock_guard<std::mutex> lk(g_ar8_m);
    return g_ar8;
}

/* This rank's card's slowest PCIe hop, from sysfs by the runtime's bus id. */
bool ar8_own_link(RAD_AR_LINK_T* l) {
    int dev = 0;
    char bus[64] = { 0 };
    if (hipGetDevice(&dev) != hipSuccess ||
        hipDeviceGetPCIBusId(bus, (int)sizeof bus, dev) != hipSuccess)
        return false;
    unsigned dom = 0, b = 0, d = 0, f = 0;
    if (std::sscanf(bus, "%x:%x:%x.%x", &dom, &b, &d, &f) != 4) return false;
    char bdf[32];
    std::snprintf(bdf, sizeof bdf, "%04x:%02x:%02x.%x", dom, b, d, f);
    return RAD_AR_FN(ar_link_bottleneck)("", bdf, l);
}

#if RAD_AR_EXTENDED
/* Card-to-card traffic of the collectives. Ctx::ar_bytes is each rank's own
 * payload; what a card receives depends on the route libr4d picks for the message, which only this
 * file knows. Each entry below adds, for its rank, the bytes it sends to every other rank, so
 * g_ar_sent[r][p] is what went from card r to card p and a column's sum is what arrived at a card.
 * By construction, not by measuring the wire:
 *   one-shot    the whole message to every peer.
 *   two-shot    to peer p, this rank's part of p's shard (the push) and then this rank's own reduced
 *               shard (the assemble): shard_p + shard_r bytes. Even shards make that half a message
 *               a peer at four ranks; a rank that owns no shard sends only its parts of the others'.
 *   coded       the two-shot with both pushes coded at about 12.2 bits a bf16 value; the bytes are
 *               the data's, so this is an estimate at 12.2 / 16 of the plain two-shot's.
 *   lossy       the tiered-int8 two-shot at 38 bytes a 32-value group, the two-rank wht6 at 6 bits
 *               a value.
 *   gather      this rank's piece to every peer.
 * The fused collectives (the quantising reductions, hc_write) are not followed: they are counted as
 * calls in g_ar_uncounted, so a reader can tell whether the table is the whole of the traffic.
 * These entries run when a pass is issued in full. A pass the engine plays back from a tape does not
 * come through here, so the engine takes the difference a recording made to its rank's counts
 * (r4d_ar_traffic_rank before and after) and adds it again for every play (Ctx::record_pass).
 * Relaxed atomics: a rank's thread is the only writer of its row. */
enum { kTrOneShot = 0, kTrTwoShot, kTrCoded, kTrLossy, kTrGather, kTrRoutes };
std::atomic<long long> g_ar_sent[RAD_AR_SYM(MAX_RANKS)][RAD_AR_SYM(MAX_RANKS)];
std::atomic<long long> g_ar_route_calls[RAD_AR_SYM(MAX_RANKS)][kTrRoutes], g_ar_route_bytes[RAD_AR_SYM(MAX_RANKS)][kTrRoutes];
std::atomic<long long> g_ar_uncounted[RAD_AR_SYM(MAX_RANKS)];

void traffic_route(int rank, int route, long long payload) {
    g_ar_route_calls[rank][route].fetch_add(1, std::memory_order_relaxed);
    g_ar_route_bytes[rank][route].fetch_add(payload, std::memory_order_relaxed);
}
/* The whole message, or a rank's piece, to every peer; `num` / `den` scales a coded wire. */
void traffic_all(const ArInst* in, long numel, int route, long num = 1, long den = 1) {
    if (!in || in->rank < 0 || in->rank >= RAD_AR_SYM(MAX_RANKS) || in->world > RAD_AR_SYM(MAX_RANKS)) return;
    const long long b = (long long)numel * in->esize;
    for (int p = 0; p < in->world; ++p)
        if (p != in->rank) g_ar_sent[in->rank][p].fetch_add(b * num / den, std::memory_order_relaxed);
    traffic_route(in->rank, route, b);
}
void traffic_twoshot(const ArInst* in, long numel, const int* weights, int route, long num = 1, long den = 1) {
    if (!in || in->rank < 0 || in->rank >= RAD_AR_SYM(MAX_RANKS) || in->world > RAD_AR_SYM(MAX_RANKS)) return;
    long off[RAD_AR_SYM(MAX_RANKS) + 1];
    RAD_AR_FN(ar_shard_table)((long)numel * in->esize / 16, in->world, weights, off);
    const long long mine = (long long)(off[in->rank + 1] - off[in->rank]) * 16;
    for (int p = 0; p < in->world; ++p) {
        if (p == in->rank) continue;
        const long long theirs = (long long)(off[p + 1] - off[p]) * 16;
        g_ar_sent[in->rank][p].fetch_add((theirs + mine) * num / den, std::memory_order_relaxed);
    }
    traffic_route(in->rank, route, (long long)numel * in->esize);
}
/* The fused entries have their instance under other names, so they are counted against rank 0's
 * row: the count says whether there were any, not whose. */
void traffic_uncounted_rank() { g_ar_uncounted[0].fetch_add(1, std::memory_order_relaxed); }

#endif
/* The eight-rank two-shot's choice for one message, a function of its size and the instance
 * alone: a recorded launch keeps the table and piece count it was recorded with, and replays of
 * the same size agree with it. */
const int* ar8_weights_for(const ArInst* in, long numel) {
    return in->shard_weighted && numel >= in->weights_min ? in->shard_w : nullptr;
}
long long ar8_pieces_for(const ArInst* in, long numel, long long asked) {
    if (numel < in->pieces_min) return 1;
    return asked > 0 ? asked : RAD_AR_FN(ar8_auto_pieces)(numel);
}

/* The eight-rank two-shot's settings, fixed before anything is sized: each rank publishes its own
 * card's link, and after one barrier every rank derives the same weights from the same eight
 * entries. */
int ar8_settle(ArInst* in, int rank, int world) {
#if RAD_AR_EXTENDED
    Rendezvous& rv = rv_for(in->group);
#endif
    static std::once_flag said_links, said_unknown, said_set;
    const RAD_AR_AR8SET_T set = ar8_settings();
    RAD_AR_LINK_T own;
    if (set.weights == RAD_AR_SYM(AR8_WEIGHTS_AUTO) && !ar8_own_link(&own)) own = RAD_AR_LINK_T();
    {
#if RAD_AR_EXTENDED
        std::lock_guard<std::mutex> lk(rv.m);
        rv.ar8_link[rank] = own;
    }
    const int rc = rv_barrier(rv, rank, world);
#else
        std::lock_guard<std::mutex> lk(g_rv.m);
        g_rv.ar8_link[rank] = own;
    }
    const int rc = rv_barrier(rank, world);
#endif
    if (rc != RAD_OK) return rc;

#if RAD_AR_EXTENDED
    const RAD_AR_LINK_T* all = rv.ar8_link;
#else
    const RAD_AR_LINK_T* all = g_rv.ar8_link;
#endif
    in->pieces = set.pieces;
    in->weights_min = set.weights_min;
    in->pieces_min = set.pieces_min;

    int w[RAD_AR_SYM(MAX_RANKS)] = { 0 };
    if (set.weights == RAD_AR_SYM(AR8_WEIGHTS_SET)) {
        std::memcpy(w, set.w, sizeof(set.w));
        std::call_once(said_set, [&w] {
            std::fprintf(stderr, "[" RAD_AR_TAG "] eight-rank two-shot shards weighted "
#if RAD_AR_EXTENDED
                         "%d,%d,%d,%d,%d,%d,%d,%d (r4d_ar8_test_settings)\n", w[0], w[1], w[2],
#else
                         "%d,%d,%d,%d,%d,%d,%d,%d (halo_ar8_test_settings)\n", w[0], w[1], w[2],
#endif
                         w[3], w[4], w[5], w[6], w[7]);
        });
    } else if (set.weights == RAD_AR_SYM(AR8_WEIGHTS_AUTO)) {
        double gbs[RAD_AR_SYM(MAX_RANKS)] = { 0 };
        for (int r = 0; r < world; ++r) gbs[r] = RAD_AR_FN(ar_link_gbs)(all[r]);
        if (!RAD_AR_FN(ar_weights_from_rates)(gbs, world, w)) {
            std::call_once(said_unknown, [all, world] {
                std::string who;
                for (int r = 0; r < world; ++r)
                    if (RAD_AR_FN(ar_link_gbs)(all[r]) <= 0.0) who += " " + std::to_string(r);
                std::fprintf(stderr, "[" RAD_AR_TAG "] eight-rank two-shot: no PCIe link speed in sysfs for "
                             "rank%s; shards stay even\n", who.c_str());
            });
            return RAD_OK;
        }
        std::call_once(said_links, [all, world, &w] {
            std::string l;
            for (int r = 0; r < world; ++r) {
                char one[96];
                std::snprintf(one, sizeof one, "%s r%d %.1f GT/s x%d %.1f GB/s w%d",
                              r ? "," : "", r, all[r].gts, all[r].width,
                              RAD_AR_FN(ar_link_gbs)(all[r]), w[r]);
                l += one;
            }
            std::fprintf(stderr, "[" RAD_AR_TAG "] eight-rank two-shot shard weights from the slowest PCIe "
                         "hop of each card:%s\n", l.c_str());
        });
        bool same = true;
        for (int r = 1; r < world; ++r) same = same && w[r] == w[0];
        if (same) return RAD_OK;   /* equal links: the even split, on the unweighted path */
    } else {
        return RAD_OK;
    }
    in->shard_weighted = 1;
    std::memcpy(in->shard_w, w, sizeof(in->shard_w));
    return RAD_OK;
}

#if RAD_AR_EXTENDED
/* The four-rank exact two-shot's shard weights, fixed before anything is sized: each rank publishes its
 * own card's slowest PCIe hop, and after one barrier every rank derives the same weights from the same
 * four entries by the duplex model (r4d_ar_weights_duplex, r4d_ar_links.h). On equal links that is the
 * even split. With two cards at half the others' rate (x8 and x4 slots, x8, x4, x8, x4) it
 * gives the slow pair no shard, 1,0,1,0 in effect: each message then reaches them once instead of 1.5
 * times, the fast pair takes what they give up (1 + 2 * share of the message each), and every link's
 * time is the same where the even split waits on the slow pair; on such a board that table is faster than
 * the even split. A link sysfs does not describe leaves the shards even. Weights apply from the first
 * element: the one-shot below `ts_min` carries the small messages, so only two-shot messages see them.
 * The table changes which link a word crosses, never its fold, so the result has the same bits
 * (r4d_ar_shards.h). Both four-rank two-shot forms take it, the plain one (ar_twoshot_4rank_exact_w) and
 * the coded one, whose kernel already reads the same table (ar_twoshot_4rank_exact_coded_w,
 * r4d_ar_twoshot_4rank_coded_u4.h); the tiered-int8 wire and the one-shot keep their own layouts. */
int ar4_settle(ArInst* in, int rank, int world) {
    Rendezvous& rv = rv_for(in->group);
    static std::once_flag said;
    RAD_AR_LINK_T own;
    if (!ar8_own_link(&own)) own = RAD_AR_LINK_T();
    {
        std::lock_guard<std::mutex> lk(rv.m);
        rv.ar8_link[rank] = own;
    }
    const int rc = rv_barrier(rv, rank, world);
    if (rc != RAD_OK) return rc;
    /* Diagnostic override, not a tuning knob: R4D_AR4_SHARD_WEIGHTS=w0,w1,w2,w3 forces the table, so
     * a board with four equal links can run the weighted plain and coded two-shot forms the way a
     * mixed x8/x4 board does (the selftest and serve checks of outside PR #1 use it). Read after
     * the barrier, so every rank publishes and meets whatever the environment says, and parsed by
     * the eight-rank settings' parser. The value must be the same on every rank: a rank reading a
     * different table hangs its peers' handshakes and folds a different message. A forced table
     * moves words onto links that should carry more of them, so the time it reports is not the
     * box's speed; only the bits it produces are meaningful. */
    int forced[RAD_AR_SYM(MAX_RANKS)] = { 0 };
    bool is_forced = false;
    if (const char* s4 = std::getenv("R4D_AR4_SHARD_WEIGHTS")) {
        is_forced = RAD_AR_FN(ar_shard_weights_parse)(s4, world, forced);
        if (!is_forced && rank == 0)
            std::fprintf(stderr, "[" RAD_AR_TAG "] R4D_AR4_SHARD_WEIGHTS '%s': not %d comma-separated "
                         "non-negative integers, ignored\n", s4, world);
    }
    double gbs[RAD_AR_SYM(MAX_RANKS)] = { 0 };
    for (int r = 0; r < world; ++r) gbs[r] = RAD_AR_FN(ar_link_gbs)(rv.ar8_link[r]);
    int w[RAD_AR_SYM(MAX_RANKS)] = { 0 };
    if (!is_forced && !RAD_AR_FN(ar_weights_duplex)(gbs, world, w)) return RAD_OK;  /* a rate unknown */
    if (is_forced) std::memcpy(w, forced, sizeof w);
    bool same = !is_forced;   /* a forced table is weighted even when every weight is equal */
    for (int r = 1; r < world; ++r) same = same && w[r] == w[0];
    if (same) return RAD_OK;                                        /* equal links: even */
    const RAD_AR_LINK_T* all = rv.ar8_link;
    std::call_once(said, [all, world, &w, is_forced] {
        std::string l;
        for (int r = 0; r < world; ++r) {
            char one[96];
            std::snprintf(one, sizeof one, "%s r%d %.1f GT/s x%d %.1f GB/s w%d", r ? "," : "", r,
                          all[r].gts, all[r].width, RAD_AR_FN(ar_link_gbs)(all[r]), w[r]);
            l += one;
        }
        if (is_forced)
            std::fprintf(stderr, "[" RAD_AR_TAG "] four-rank exact two-shot shard weights forced by "
                         "R4D_AR4_SHARD_WEIGHTS, not derived from the links:%s\n", l.c_str());
        else
            std::fprintf(stderr, "[" RAD_AR_TAG "] four-rank exact two-shot shard weights from the slowest PCIe hop of "
                         "each card:%s\n", l.c_str());
    });
    in->shard_weighted = 1;
    std::memcpy(in->shard_w, w, sizeof(in->shard_w));
    in->weights_min = 0;
    return RAD_OK;
}
#endif

/* Sequence counter allocation in words: 2 * nbw (*_ar_seq.h), then *_ar_link_landed's block
 * counter, padded to a cache line. */
long kSeqWords(long nbw) { return 2L * nbw + 32; }
#if RAD_AR_EXTENDED
/* Behind a flags allocation's flags and check words: a 2-rank instance's wake word
 * (r4d_ar_link_wake, r4d_ar_seq.h), on a line of its own. */
constexpr long kWakeBytes = 64;
constexpr long kLocpackScaleDiv = 16;
#else
constexpr long kWakeBytes = 0;
constexpr long kLocpackScaleDiv = 32;
#endif

/* The most a windowed instance's slot holds - ar_gates says which instances are windowed. Big
 * enough for a full decode step of a wide model in any dtype, small enough that the pool is
 * kilobytes rather than the largest message it may be asked to carry: at a 4096-token chunk the
 * difference on a 5120-wide residual is 40 MiB a slot. */
constexpr long long kSlotCapBytes = 4LL << 20;

/* Build the world. `max_numel` is the largest message any launch on this instance carries.
 *
 * One sizing rule for the whole family: a slot holds a full message. The one-shots need exactly
 * that; the two-shot's two regions (2 * message / world_size) and the tiered-int8 wire's two
 * images (2 * ceil(shard/32) * 38 bytes) are smaller. RadInitFn is not told which row resolved,
 * so sizing for the maximum avoids reconstructing which kernel this instance serves. The one
 * exception is a weighted eight-rank two-shot whose largest weight is over half the sum: its two
 * regions of the longest shard outgrow a message, and the slot grows to hold them.
 *
 * Cost: at a 4096-token chunk on a 5120-wide residual, 40 MiB a slot and 80 MiB for the pair. One
 * set serves every op with the same (rank, world, dtype, bound); see the cache below. */
#if RAD_AR_EXTENDED
int build(ArInst* in, long long group, int rank, int world, long long max_numel, int dtype_code,
          int host, int whole, int row_window, int model_window) {
#else
int build(ArInst* in, int rank, int world, long long max_numel, int dtype_code, int host,
          int whole, int row_window, int model_window) {
    (void)row_window; (void)model_window;
#endif
    if (world < 2 || world > RAD_AR_SYM(MAX_RANKS)) return RAD_E_SHAPE;
    if (rank < 0 || rank >= world) return RAD_E_INVAL;
    if (max_numel <= 0) return RAD_E_INVAL;

#if RAD_AR_EXTENDED
    in->group = group;
#endif
    in->rank = rank;
    in->world = world;
    in->host = host;
    in->dtype = dtype_code;
    in->esize = RAD_AR_FN(ar_esize)(dtype_code);
    in->max_numel = (long)max_numel;
    in->whole = whole;
    /* A windowed instance (both gates of ar_gates above) pays for one window instead of for the
     * largest message its pool may ever carry: that is the standing VRAM the engine's budget cannot
     * see. The declared bound is untouched - it is the acceptance bound, checked at every entry - and
     * a whole-message instance gets a slot that holds it, as before. my_stage and locpack scale with
     * the slot, so they shrink with it. */
    const long long slot_cap = (!host && world == 4) ? (16LL << 20) : kSlotCapBytes;
    const long long cap_numel = whole || max_numel * in->esize <= slot_cap
                                    ? max_numel : slot_cap / in->esize;
    in->slot_bytes = align16((long)cap_numel * in->esize);
    /* The window is what the slot was sized for, fixed here: the slot itself may grow below (the
     * two-rank coded form, the weighted two-shot's shard pair), and a window read back from the
     * grown slot would carry a shard pair wider than the slot it grew to. */
    in->window = (long)cap_numel;
    if (world == 2 && dtype_code != 2) {
        /* WHT6 writes full padded 2048-elem (1536 B) payload chunks and places scales at
         * slot_bytes/2 (up to 4 B/group in locpack); ensure both halves fit without aliasing. */
        const long wht6_groups = ((long)cap_numel + 63L) / 64L;
        const long wht6_chunks = (wht6_groups + 31L) / 32L;
        const long wht6_half = align16(wht6_chunks * 1536L > wht6_groups * 4L
                                           ? wht6_chunks * 1536L
                                           : wht6_groups * 4L);
        if (2L * wht6_half > in->slot_bytes) in->slot_bytes = 2L * wht6_half;
    }
#if RAD_AR_EXTENDED
    /* A two-rank bf16 slot over P2P also holds the coded form of its largest message (the fused
     * writes' coded push, r4d_ar_oneshot_2rank_exact.hip): 16.125 bytes a 16-byte word, 1/128
     * more than the message. */
    if (world == 2 && dtype_code == 0 && !host) {
        const long coded = align32(RAD_AR_FN(ar_coded2_bytes)(in->slot_bytes / 16));
        if (coded > in->slot_bytes) in->slot_bytes = coded;
    }
#endif
    /* WHT6 splits a two-rank slot at (slot_stride16 >> 1) * 16 in the fused kernels and at
     * slot_bytes / 2 in the host shims and standalone WHT6 kernels; align slot_bytes to 32 bytes
     * (even slot16) so both halves always agree and start on a 16-byte boundary. */
    if (world == 2 && dtype_code != 2) in->slot_bytes = align32(in->slot_bytes);
    in->slot16 = in->slot_bytes / 16;
    if (world == 8) {
        const int rc8 = ar8_settle(in, rank, world);
        if (rc8 != RAD_OK) return rc8;
#if RAD_AR_EXTENDED
    } else if (world == 4) {
        const int rc4 = ar4_settle(in, rank, world);
        if (rc4 != RAD_OK) return rc4;
#endif
    }
    if (in->shard_weighted) {
        const long need16 =
#if RAD_AR_EXTENDED
            2 * RAD_AR_FN(ar_shard_max_bound)((long)cap_numel * in->esize / 16, world, in->shard_w);
#else
            2 * RAD_AR_FN(ar_shard_max_bound)((long)cap_numel * in->esize / 16, 8, in->shard_w);
#endif
        /* Sized only if some message this instance carries is weighted. */
        if (max_numel >= in->weights_min && need16 > in->slot16) {
            in->slot16 = need16;
            in->slot_bytes = need16 * 16;
        }
    }
#if RAD_AR_EXTENDED
    /* The 4-rank coded_u4 two-shot form (incl. ar_wres_write_4rank) requires 2 * b_off bytes even
     * on unweighted links and small cap_numel (e.g. M=1, n=2048). */
    if (world == 4 && dtype_code == 0 && !host) {
        const int even_w[4] = { 1, 1, 1, 1 };
        const long coded = align16(RAD_AR_FN(ar_twoshot_4rank_coded_w_bytes)(
            (long)cap_numel, in->shard_weighted ? in->shard_w : even_w));
        if (coded > in->slot_bytes) {
            in->slot_bytes = coded;
            in->slot16 = coded / 16;
        }
    }
#endif

    int maxb = 0, nb_design = 0, max_peers = 0;
    if (world == 2) {
        maxb = RAD_AR_FN(ar_max_blocks)();
    } else {
        RAD_AR_FN(ar_wide_dims)(&maxb, &nb_design, &max_peers);
        if (world - 1 > max_peers) return RAD_E_SHAPE;
    }
    if (maxb <= 0) return RAD_E_DEVICE;
    in->max_blocks = maxb;
    /* R4D_AR_MAX_BLOCKS: a ceiling on every collective's block count, for two engines sharing one
     * set of cards. Each block of a collective spins until its twin on the peer card has pushed, and
     * a prefill-sized ar_rmsnorm_quant_fp8 launches up to 256 blocks of 16 waves, twice what an
     * R9700 holds. One engine survives that (both cards dispatch blocks in the same order, so the
     * lowest unfinished block is resident on both); two engines do not: one engine's spinning blocks
     * fill a card while their twins wait behind the other engine's kernel on the peer card, which
     * waits for a slot on the full card. Not capped: the hyper-connection gathers of the MoE paths
     * (r4d_ar_gather_hc_write without its inverse scratch, r4d_ar_hc_write_wht6), whose LDS table
     * needs a minimum block count, which may exceed the ceiling (dense models do not use them).
     * Two TP2 engines on two R9700s (Qwen3.8-27B and Gemma 3 27B) hung within a minute of
     * concurrent prefill; MES then failed to evict the queues and the failed reset froze the
     * host. Capped in both engines so that their spinners together cannot
     * fill a card, the cycle cannot close. The flag and counter arrays keep their full size (maxb);
     * only the launch counts shrink, and each element's sum is the same. Unset, nothing changes. */
#if RAD_AR_EXTENDED
    if (const char* e = std::getenv("R4D_AR_MAX_BLOCKS")) {
#else
    if (const char* e = std::getenv("HALO_AR_MAX_BLOCKS")) {
#endif
        const int cap = std::atoi(e);
        if (cap > 0 && cap < in->max_blocks) in->max_blocks = cap;
    }
    /* Launch ceilings: 24 at two ranks, the library's design count at width. The compressed
     * 2-rank wire uses up to 48, set at its own call site: it moves three eighths of the bytes, so
     * it needs more blocks to saturate the link. */
    in->nb_cap = (world == 2) ? 24 : (nb_design > 0 ? nb_design : maxb);
    if (in->nb_cap > in->max_blocks) in->nb_cap = in->max_blocks;

    /* Slots: one per (parity, source rank) at width; two at world 2, where there is one remote
     * writer. Flags: one word per (block, source rank) at width, one per block at world 2.
     * Sequence counters: a handshake and a parity word per block of capacity (r4d_ar_seq.h),
     * device-resident so a captured graph replays. */
    const int  nslots     = (world == 2) ? 2 : 2 * world;
    const long flag_words = (long)maxb * ((world == 2) ? 1 : world);
    const long sc_bytes   = host ? 0L : (long)nslots * in->slot_bytes;
    const long lp_bytes   = in->dtype != 2
                                ? in->slot_bytes / 2 + in->slot_bytes / kLocpackScaleDiv + 4096
                                : 0L;
#if RAD_AR_EXTENDED
    const long stg_bytes  = (host && world == 2) ? (long)nslots * in->slot_bytes : 0L;
    in->scratch_bytes = sc_bytes;
    in->locpack_bytes = lp_bytes;
    in->stage_bytes   = stg_bytes;
#endif

    long sc = 0, fl = 0, sq = 0, lp = 0;
    int  dev = 0;
#if RAD_AR_EXTENDED
    Rendezvous& rv = rv_for(group);
#else
    Rendezvous& rv = g_rv;
#endif
    RvFailGuard alloc_guard(rv, rank, world);

    /* Fine-grained: the peer writes the scratch and this rank reads it bypassing L2, so a
     * coarse-grained allocation could leave the peer's bytes in a cache this rank never
     * invalidates, and the launches run without an acquire fence. r4d_ar_ipc_alloc throws when it
     * cannot allocate fine-grained memory; there is no coarse fallback.
     *
     * Without peer access the scratch and flags move to pinned host memory and nothing else
     * changes: kernels touch other ranks only through those two, so no card addresses another's
     * VRAM. A message then crosses two links instead of one; only rows requiring device.p2p == 0
     * take this path (r4d_rows.cpp). Sequence counters stay in VRAM, since only their own rank
     * reads them, and coarse-grained: only this rank's kernels touch them, with device- and
     * agent-scope atomics, which then complete in L2 rather than past it -- the first returning
     * atomic of every launch (r4d_ar_seq_take) is on the push's path. */
    if (hipGetDevice(&dev) != hipSuccess) return RAD_E_DEVICE;
#if RAD_AR_EXTENDED
    in->dev = dev;
#endif
    RAD_AR_TRY("ar_ipc_alloc",
        if (host) {
            sc = RAD_AR_FN(ar_host_alloc)((long)nslots * in->slot_bytes);
            in->my_scratch = sc;
            fl = RAD_AR_FN(ar_host_alloc)((flag_words + 2L * maxb) * 4 + kWakeBytes);
            in->my_flags = fl;
        } else {
            sc = RAD_AR_FN(ar_ipc_alloc)(sc_bytes, 1, nullptr, nullptr);
            in->my_scratch = sc;
            fl = RAD_AR_FN(ar_ipc_alloc)((flag_words + 2L * maxb) * 4 + kWakeBytes, 1, nullptr, nullptr);
            in->my_flags = fl;
        }
        sq = RAD_AR_FN(ar_ipc_alloc)(kSeqWords(maxb) * 4, 0, nullptr, nullptr);
        in->my_seq = sq);

#if RAD_AR_EXTENDED
    /* A host mailbox is read over the link past every cache, so the 2-rank kernels' push check
     * copies what it reads into this VRAM mirror for the reduce, crossing the link once
     * (r4d_ar_seq.h). Coarse-grained: only this rank's kernels touch it, each block its own words.
     * The wide family has no push check and reads its slots once. Host-memory slots free the same
     * VRAM over P2P, so the mirror keeps the footprint where the P2P instance has it. */
    long stg = 0;
    if (host && world == 2) {
        RAD_AR_TRY("ar_ipc_alloc(stage)",
            stg = RAD_AR_FN(ar_ipc_alloc)(stg_bytes, 0, nullptr, nullptr);
            in->my_stage = stg);
    }

#endif
    /* This rank's own packed copy, for the rotated 6-bit wire only: the reduce must fold exactly
     * the bytes it sent. The 6-bit payload is 3/8 of the bf16 message and the f32 scales 1/32 of
     * it, laid out from half the slot; a row padded to whole 512-element chunks
     * (ar_rmsnorm_quant_fp8) adds up to 7 groups' scales a row, so the scales get a sixteenth
     * (enough for any row of 512 or more) plus a page. ar_rmsnorm_quant checks the fit. */
    if (in->dtype != 2) {
        RAD_AR_TRY("ar_ipc_alloc(locpack)",
            lp = RAD_AR_FN(ar_ipc_alloc)(lp_bytes, 0, nullptr, nullptr);
            in->locpack = lp);
    }

    in->my_scratch = sc;
    in->my_flags   = fl;
    in->my_seq     = sq;
    in->locpack    = lp;
#if RAD_AR_EXTENDED
    in->my_stage   = stg;
    /* One census line per built instance: the full declared bound, the slot it pays for, and
     * everything this card allocated for it. The pool is invisible to the engine's VRAM
     * budget; this is the only place its full cost is visible at once. `row` and `model` are
     * the two gates behind `whole` (see ar_init) - a row whose entry folds a message through a
     * slot in windows, and the model asking to be served those slots - so a line reads on its own:
     * whole=1 row=1 says the model did not ask, whole=1 row=0 says this row cannot. */
    std::fprintf(stderr,
                 "[" RAD_AR_TAG "] ar instance: world=%d dtype=%d host=%d bound_elems=%lld slot_MiB=%.2f "
                 "device_MiB=%.2f whole=%d row=%d model=%d\n",
                 world, dtype_code, host, max_numel, in->slot_bytes / 1048576.0,
                 ((host ? 0L : sc_bytes + (flag_words + 2L * maxb) * 4L + kWakeBytes) +
                  kSeqWords(maxb) * 4L + lp_bytes + (stg ? stg_bytes : 0L)) /
                     1048576.0, whole, row_window, model_window);
    in->gate_ctr   = sq + 2L * maxb * 4;   /* the word after the sequence counters (r4d_ar_seq.h) */
    in->tail_ctr   = sq + (2L * maxb + 8) * 4;
#else
    in->gate_ctr   = sq + 2L * maxb * 4;   /* the word after the sequence counters (halo_ar_seq.h) */
    in->tail_ctr   = sq + (2L * maxb + 8) * 4;

#endif
    {
        std::lock_guard<std::mutex> lk(rv.m);
        rv.scratch[rank] = sc;
        rv.flags[rank]   = fl;
        rv.seq[rank]     = sq;
        rv.dev[rank]     = dev;
    }
    alloc_guard.disarm();
    int rc = rv_barrier_impl(rv, rank, world);
    if (rc != RAD_OK) return rc;

    /* Peer access is per context, so each rank enables its own, after the publish barrier where
     * peer device ordinals are known. A host can expose more HIP devices than ranks (e.g. an
     * integrated GPU), so the ordinal comes from the peer rather than the rank. A peer on this
     * rank's own card needs none (the runtime refuses to enable it): r4d_selftest runs eight ranks
     * on one card that way, each on its own stream. */
    RvFailGuard peer_guard(rv, rank, world);
    int j = 0;
    for (int r = 0; r < world; ++r) {
        if (r == rank) continue;
        if (!rv.scratch[r] || !rv.flags[r]) return RAD_E_STATE;
        in->peer_scratch[j] = rv.scratch[r];
        in->peer_flags[j]   = rv.flags[r];
        ++j;
        if (!host && rv.dev[r] != dev)
            RAD_AR_TRY("ar_ipc_enable_peer", RAD_AR_FN(ar_ipc_enable_peer)((long)rv.dev[r]));
    }

    /* Second barrier: no rank may launch until every rank has enabled peer access, or the first
     * message would be pushed into a mapping the receiver has not opened. */
    peer_guard.disarm();
    return rv_barrier_impl(rv, rank, world);
}

/* ------------------------------------------------------------------ one world, shared
 *
 * One instance per (rank, world, dtype, message bound), not per op. The core calls init per
 * resolved instance, and a 64-layer tensor-parallel model declares 128 identical all-reduces.
 * Scratch is sized by the largest message (at a 2048-token chunk on a 5120-wide residual, ~53 MiB
 * per instance), so per-op instances would cost 6.7 GiB a card. It comes from hipMalloc, outside
 * the VRAM budget, so over-allocation shows up as the KV cache or a prefill chunk failing to fit.
 *
 * Sharing is safe. Slots are double-buffered by the parity of the launch on this instance, and a
 * rank's all-reduces run on one stream in declared order, so all-reduce k+2 (the next user of k's
 * slot) cannot launch until k+1 completed, which needed the peer's k+1 flag, set only after the
 * peer's k kernel finished reading that slot. This needs the launch's parity, not a block's: ops
 * sharing an instance use different block counts (r4d_ar_seq.h).
 *
 * The rendezvous stays symmetric because every rank declares the same graph in the same order:
 * the Nth all-reduce misses the cache on every rank or on none. */
/* `whole` is part of what an instance is, not a sizing detail: a row that carries a message in one
 * slot cannot use a slot bounded below that message, and a row that windows one through it needs no
 * more than a window. A row is `whole` unless its init says otherwise, so a row that knows nothing
 * of this is sized for its bound, exactly as it has always been. */
struct CacheKey {
#if RAD_AR_EXTENDED
    long long group;          /* the tensor-parallel group: another engine's ranks never share */
#endif
    int       rank, world, dtype;
    long long numel;
    int       host;
    int       whole;
    bool operator==(const CacheKey& o) const {
#if RAD_AR_EXTENDED
        return group == o.group && rank == o.rank && world == o.world && dtype == o.dtype &&
               numel == o.numel && host == o.host && whole == o.whole;
#else
        return rank == o.rank && world == o.world && dtype == o.dtype && numel == o.numel &&
               host == o.host && whole == o.whole;
#endif
    }
};

struct CacheSlot {
    CacheKey key;
    ArInst*  in   = nullptr;
    int      refs = 0;
};

std::mutex             g_cache_mu;
std::vector<CacheSlot> g_cache;

void free_allocs(ArInst* in) {
    /* Free only this rank's own allocations; peer pointers belong to the peer. */
    if (in->host) {
        if (in->my_scratch) RAD_AR_FN(ar_host_free)(in->my_scratch);
        if (in->my_flags)   RAD_AR_FN(ar_host_free)(in->my_flags);
    } else {
        if (in->my_scratch) RAD_AR_FN(ar_ipc_free)(in->my_scratch);
        if (in->my_flags)   RAD_AR_FN(ar_ipc_free)(in->my_flags);
    }
    if (in->my_seq)  RAD_AR_FN(ar_ipc_free)(in->my_seq);
    if (in->locpack) RAD_AR_FN(ar_ipc_free)(in->locpack);
#if RAD_AR_EXTENDED
    if (in->my_stage) RAD_AR_FN(ar_ipc_free)(in->my_stage);
#endif
}

/* `row_window` and `model_window` are the two gates the caller resolved (see ar_init). They are not
 * part of the key: what an instance is made of follows from `whole` alone, and splitting the cache by
 * how it came to be would hand two models that agree on `whole` two copies of one buffer. They are
 * carried to build() so the census line can say which gate kept a whole-message slot. */
/* acquire() / acquire_at_least() only run during bringup (and each live engine holds a distinct
 * tp_group), so they can never hand out a parked instance. */
int acquire(const CacheKey& k, ArInst** out, int row_window = 0, int model_window = 0) {
    {
        std::lock_guard<std::mutex> lk(g_cache_mu);
        for (CacheSlot& s : g_cache)
            if (s.key == k && s.in) { ++s.refs; *out = s.in; return RAD_OK; }
    }
    /* Built outside the lock: build() rendezvouses with the other ranks, and holding the mutex
     * across that barrier would deadlock with the peer's lookup. Keys include the rank and each
     * rank has one declare thread, so no two builders race for one key. */
    ArInst* in = new (std::nothrow) ArInst();
    if (!in) return RAD_E_NOMEM;
#if RAD_AR_EXTENDED
    int rc = build(in, k.group, k.rank, k.world, k.numel, k.dtype, k.host, k.whole, row_window,
                   model_window);
#else
    int rc = build(in, k.rank, k.world, k.numel, k.dtype, k.host, k.whole, row_window,
                   model_window);
#endif
    if (rc != RAD_OK) { free_allocs(in); delete in; return rc; }
    {
        std::lock_guard<std::mutex> lk(g_cache_mu);
        g_cache.push_back(CacheSlot{ k, in, 1 });
    }
    *out = in;
    return RAD_OK;
#if RAD_AR_EXTENDED
}

int acquire_at_least(const CacheKey& k, ArInst** out, int row_window = 0, int model_window = 0) {
    {
        std::lock_guard<std::mutex> lk(g_cache_mu);
        for (CacheSlot& s : g_cache)
            if (s.key.group == k.group && s.key.rank == k.rank && s.key.world == k.world &&
                s.key.dtype == k.dtype && s.key.host == k.host && s.key.whole == k.whole &&
                s.key.numel >= k.numel && s.in) {
                ++s.refs;
                *out = s.in;
                return RAD_OK;
            }
    }
    return acquire(k, out, row_window, model_window);
#endif
}

void release(ArInst* in) {
    if (!in) return;
    {
        std::lock_guard<std::mutex> lk(g_cache_mu);
        for (size_t i = 0; i < g_cache.size(); ++i) {
            if (g_cache[i].in != in) continue;
            if (--g_cache[i].refs > 0) return;
            g_cache.erase(g_cache.begin() + (long)i);
            break;
        }
    }
    free_allocs(in);
    delete in;
}

}  /* namespace */

/* ------------------------------------------------------------------ init / fini */

/* Whether an instance holds a whole message, and which gate said so.
 *
 * Two gates, and both have to say "window". `row_window` is the row's answer: an entry that folds a
 * message through the slot in pieces asks to be given one window, and a row says so by naming one of
 * the windowing inits below - the only thing it can say at that point, since init is not told which
 * row resolved. `ar_windowed` is the model's: the core appends it to init's parameters from the
 * model's `--ar-slots`, because a row being able is not a reason to change a deployment that was
 * measured as it is, and a model asking is no reason to window a row whose entry cannot. A model that
 * says nothing - and any caller that passes no such parameter, which is what every test of this file
 * was until the option existed - is served what it was served before it did. */
struct ArSlotGates {
    int whole;        /* the instance holds the whole message: what the cache keys on */
    int row_window;   /* the row's entry carries a message through a bounded slot */
    int model_window; /* the model asked to be served bounded slots */
};

static ArSlotGates ar_gates(const RadParam* p, int n_p, int row_window) {
    const int model_window = pgeti_hi(p, n_p, "ar_windowed", 0) != 0;
    ArSlotGates g{ (row_window && model_window) ? 0 : 1, row_window ? 1 : 0, model_window ? 1 : 0 };
    return g;
}

static int ar_init(const RadParam* p, int n_p, int rank, int world, int host, int row_window,
                   void** out) {
    if (!out) return RAD_E_INVAL;
    *out = nullptr;

    /* world_size is both an ABI argument and a declared parameter. The parameter is what the
     * constraint matched; the argument is what the engine runs. A mismatch means the graph and the
     * process describe different deployments, so refuse here instead of at the first handshake. */
    const long long ws_param = pgeti_hi(p, n_p, "world_size", world);
    if (ws_param != world) return RAD_E_SHAPE;

    const int dt = RAD_AR_FN(ar_dtype_code)(RAD_AR_FN(pgets)(p, n_p, "dtype"));
    if (dt < 0) return RAD_E_DTYPE;

    const long long numel = pgeti_hi(p, n_p, "numel", 0);
    if (numel <= 0) return RAD_E_INVAL;

    ArInst* in = nullptr;
    const ArSlotGates g = ar_gates(p, n_p, row_window);
#if RAD_AR_EXTENDED
    const long long group = pgeti_hi(p, n_p, "tp_group", 0);
    int rc = acquire(CacheKey{ group, rank, world, dt, numel, host, g.whole }, &in, g.row_window,
                     g.model_window);
#else
    int rc = acquire(CacheKey{ rank, world, dt, numel, host, g.whole }, &in, g.row_window,
                     g.model_window);
#endif
    if (rc != RAD_OK) return rc;
    *out = in;
    return RAD_OK;
}

extern "C" void RAD_AR_FN(ar8_test_settings)(const RAD_AR_AR8SET_T* s) {
    std::lock_guard<std::mutex> lk(g_ar8_m);
    g_ar8 = s ? *s : RAD_AR_AR8SET_T();
}

extern "C" int RAD_AR_FN(rad_ar_init)(const RadParam* p, int n_p, int rank, int world, void** out) {
    return ar_init(p, n_p, rank, world, 0, 0, out);
}
extern "C" int RAD_AR_FN(rad_ar_host_init)(const RadParam* p, int n_p, int rank, int world, void** out) {
    return ar_init(p, n_p, rank, world, 1, 0, out);
}
#if RAD_AR_EXTENDED
/* A row opts its entry in by naming this as its init - the row's gate, and only that: the instance is
 * bounded as well only when the model asks for bounded slots (`--ar-slots`, ar_gates above). */
extern "C" int RAD_AR_FN(rad_ar_win_init)(const RadParam* p, int n_p, int rank, int world,
                                          void** out) {
    return ar_init(p, n_p, rank, world, 0, 1, out);
}
extern "C" int RAD_AR_FN(rad_ar_win_host_init)(const RadParam* p, int n_p, int rank, int world,
                                               void** out) {
    return ar_init(p, n_p, rank, world, 1, 1, out);
}
#endif

/* The fused all-reduce + norm declares `M` (range) and `n` instead of `numel`; the bound is
 * M * n, over the same world and buffers. */
static int ar_mn_acquire(const RadParam* p, int n_p, int rank, int world, int host, int row_window,
                         void** out) {
    const long long M = pgeti_hi(p, n_p, "M", 0);
    const long long K = pgeti_hi(p, n_p, "n", 0);
    if (M <= 0 || K <= 0) return RAD_E_INVAL;

    ArInst* in = nullptr;
    const ArSlotGates g = ar_gates(p, n_p, row_window);
#if RAD_AR_EXTENDED
    const long long group = pgeti_hi(p, n_p, "tp_group", 0);
    int rc = acquire(CacheKey{ group, rank, world, 0 /* bf16 */, M * K, host, g.whole }, &in,
                     g.row_window, g.model_window);
#else
    int rc = acquire(CacheKey{ rank, world, 0 /* bf16 */, M * K, host, g.whole }, &in,
                     g.row_window, g.model_window);
#endif
    if (rc != RAD_OK) return rc;
    *out = in;
    return RAD_OK;
}

static int ar_ln_init(const RadParam* p, int n_p, int rank, int world, int host, int row_window,
                      void** out) {
    if (!out) return RAD_E_INVAL;
    *out = nullptr;

    const long long ws_param = pgeti_hi(p, n_p, "world_size", world);
    if (ws_param != world) return RAD_E_SHAPE;
    if (world != 2) return RAD_E_SHAPE;   /* the handshake is one peer flag per block */

    return ar_mn_acquire(p, n_p, rank, world, host, row_window, out);
}

#if RAD_AR_EXTENDED
extern "C" int RAD_AR_FN(rad_ar_ln_win_init)(const RadParam* p, int n_p, int rank, int world,
                                             void** out) {
    return ar_ln_init(p, n_p, rank, world, 0, 1, out);
}
extern "C" int RAD_AR_FN(rad_ar_ln_win_host_init)(const RadParam* p, int n_p, int rank, int world,
                                                  void** out) {
    return ar_ln_init(p, n_p, rank, world, 1, 1, out);
}
#endif
extern "C" int RAD_AR_FN(rad_ar_ln_init)(const RadParam* p, int n_p, int rank, int world, void** out) {
    return ar_ln_init(p, n_p, rank, world, 0, 0, out);
}
extern "C" int RAD_AR_FN(rad_ar_ln_host_init)(const RadParam* p, int n_p, int rank, int world,
                                       void** out) {
    return ar_ln_init(p, n_p, rank, world, 1, 0, out);
}

/* The four-rank ar_hc_write, ar_gather_hc_write and ar_rmsnorm_quant_i8 (the norm declares no
 * `wire`). The key is {rank, 4, bf16, M_hi * n}, shared with a standalone all_reduce band only where
 * the bounds agree. Either way is safe on one stream: every wide kernel advances the instance's seq
 * counters once per all-reduce and writes only its (parity, source) slot (r4d_ar_wide.h), so ops on
 * one instance interleave in any order all ranks share. Exact wire only; `wire` 6 is refused. */
static int ar_hc_wide_init(const RadParam* p, int n_p, int rank, int world, int host,
                           int row_window, void** out) {
    if (!out) return RAD_E_INVAL;
    *out = nullptr;

    const long long ws_param = pgeti_hi(p, n_p, "world_size", world);
    if (ws_param != world) return RAD_E_SHAPE;
    if (world != 4 && world != 6) return RAD_E_SHAPE;   /* the peer bundles: four, and six (TP6) */
    if (pgeti_hi(p, n_p, "wire", 0) != 0) return RAD_E_UNSUPPORTED;

    return ar_mn_acquire(p, n_p, rank, world, host, row_window, out);
}

#if RAD_AR_EXTENDED
extern "C" int RAD_AR_FN(rad_ar_hc_wide_win_init)(const RadParam* p, int n_p, int rank, int world,
                                                  void** out) {
    return ar_hc_wide_init(p, n_p, rank, world, 0, 1, out);
}
extern "C" int RAD_AR_FN(rad_ar_hc_wide_win_host_init)(const RadParam* p, int n_p, int rank,
                                                       int world, void** out) {
    return ar_hc_wide_init(p, n_p, rank, world, 1, 1, out);
}
#endif
extern "C" int RAD_AR_FN(rad_ar_hc_wide_init)(const RadParam* p, int n_p, int rank, int world,
                                       void** out) {
    return ar_hc_wide_init(p, n_p, rank, world, 0, 0, out);
}
extern "C" int RAD_AR_FN(rad_ar_hc_wide_host_init)(const RadParam* p, int n_p, int rank, int world,
                                            void** out) {
    return ar_hc_wide_init(p, n_p, rank, world, 1, 0, out);
#if RAD_AR_EXTENDED
}

/* The four-rank mHC collectives (`ar_mhc_post` and `ar_mhc_post_collapse_rmsnorm`): accept wire 0
 * (exact, device or host) and wire 6 (ti8, device P2P only with n >= 128 and n % 32 == 0). Shares
 * the ArInst cache key with r4d_rad_ar_hc_wide_init and r4d_rad_ar_init, freeing via
 * r4d_rad_ar_fini. No windowing init yet: its entry has no row loop to carry a message through, so
 * both inits below answer the row's gate with 0 and these instances are whole for any model. */
static int ar_mhc_wide_init(const RadParam* p, int n_p, int rank, int world, int host,
                            int row_window, void** out) {
    if (!out) return RAD_E_INVAL;
    *out = nullptr;

    const long long ws_param = pgeti_hi(p, n_p, "world_size", world);
    if (ws_param != world) return RAD_E_SHAPE;
    if (world != 3 && world != 4 && world != 6) return RAD_E_SHAPE;
    const long long wire = pgeti_hi(p, n_p, "wire", 0);
    if (wire != 0 && wire != 6) return RAD_E_UNSUPPORTED;
    if (wire == 6) {
        if (world != 4 || host) return RAD_E_UNSUPPORTED;
        const long long n = pgeti_hi(p, n_p, "n", 0);
        if (n < 128 || (n % 32) != 0) return RAD_E_SHAPE;
    }

    const long long M = pgeti_hi(p, n_p, "M", 0);
    const long long K = pgeti_hi(p, n_p, "n", 0);
    if (M <= 0 || K <= 0) return RAD_E_INVAL;

    ArInst* in = nullptr;
    const long long group = pgeti_hi(p, n_p, "tp_group", 0);
    const ArSlotGates g = ar_gates(p, n_p, row_window);
    int rc = acquire_at_least(CacheKey{ group, rank, world, 0 /* bf16 */, M * K, host,
                                        g.whole }, &in, g.row_window, g.model_window);
    if (rc != RAD_OK) return rc;
    *out = in;
    return RAD_OK;
}

extern "C" int RAD_AR_FN(rad_ar_mhc_wide_init)(const RadParam* p, int n_p, int rank, int world,
                                        void** out) {
    return ar_mhc_wide_init(p, n_p, rank, world, 0, 0, out);
}
extern "C" int RAD_AR_FN(rad_ar_mhc_wide_host_init)(const RadParam* p, int n_p, int rank, int world,
                                             void** out) {
    return ar_mhc_wide_init(p, n_p, rank, world, 1, 0, out);
#endif
}

extern "C" void RAD_AR_FN(rad_ar_fini)(void* instance) {
    /* One fini per successful init; the instance is shared, so the last release frees it. */
    release((ArInst*)instance);
}

#if RAD_AR_EXTENDED
/* Whether an instance's slot holds a whole message (1) or one window (0). */
extern "C" int RAD_AR_FN(ar_instance_whole)(const void* instance) {
    return instance ? ((const ArInst*)instance)->whole : -1;
}
#endif

/* ------------------------------------------------------------------ launch helpers */

/* The engine's link word, if it passed one (rad_abi.h, `link_gate`). Over P2P the fused kernels
 * end the hold when the peer's push lands, on either wire, and return RAD_LINK_ENDED. Through the
 * host mailbox the reduce itself reads across the link, so those launches return RAD_OK and leave
 * the hold to the engine. */
static long link_gate(const RadArgs* a) {
    long long g = 0;
    return rad_args_geti(a, "link_gate", &g) ? (long)g : 0L;
}

enum { AR_X = 0, AR_Y };

struct ArCall {
    const ArInst* in;
    long inp, out;
    long numel;
    int  nblocks, nthreads, drain, acq, pub;
};

/* Block count. PCIe saturates with very few blocks and more only help the local reduce, so the
 * count scales with the message and then stops: 1400 sixteen-byte words per block, floor 4,
 * ceiling max_nb. A tuned `nblocks` overrides it. */
static int nb_for(long words16, int max_nb) {
    long nb = words16 / 1400;
    if (nb < 4) nb = 4;
    if (nb > max_nb) nb = max_nb;
    if (nb > words16) nb = words16 > 0 ? words16 : 1;
    return (int)nb;
}

/* The four-rank exact two-shot at decode and verify heights (the one-shot row's band from ts_min,
 * the junction's tail form, the two-shot row up to kTsDecodeShard words a shard), over the words of
 * one shard: one block per 2688 words, floor 2, ceiling 8 (and max_nb). A two-shot takes two
 * handshakes, each a PCIe round trip a block, so a block more costs more than its share of the
 * bytes saves until the shards are large. On 4x R9700, one launch at a time on the 31B's payload,
 * 64 rows of 5376 (8 users x DFlash2's 8 rows) took 85.6 us at 16 blocks against 75.3 at 4, 32
 * rows 47.1 at 8 against 44.2 at 4, and 128 rows 143.5 at 16 against 137.9 at 8. The block count
 * moves no byte: every word is folded by one thread in ascending rank order whatever the grid. */
/* The chained two-shot (r4d_chain.h) where the row resolved with `chain`, for a decode-sized
 * message only (up to kR4dChainMaxRows=32 rows of an 8192-wide residual). */
static long ar_chain(const RadArgs* a, long numel) {
    return RAD_AR_FN(geti_or)(a, "chain", 0) != 0 && numel <= 32L * 8192L ? 1L : 0L;
}

static constexpr long kTsDecodeShard = 43008;   /* 256 rows of 5376 at tp 4 */
static int nb_for_shard(long shard16, int max_nb) {
    long nb = shard16 / 2688;
    if (nb < 2) nb = 2;
    if (nb > 8) nb = 8;
    if (nb > max_nb) nb = max_nb;
    if (nb > shard16) nb = shard16 > 0 ? shard16 : 1;
    return (int)nb;
}

/* Shared front half of every all-reduce launch: find the instance, check the message against
 * init's sizing, resolve the tuned point. Every kernel of the family is safe in place (`y` absent
 * or equal to `x`); each entry point says why. */
static int ar_setup(const RadArgs* a, ArCall* c, int shard_nb) {
    const ArInst* in = (const ArInst*)(a ? a->instance : nullptr);
    if (!in) return RAD_E_STATE;                  /* init did not run: a core sequencing bug */
    const RadTensor* x = RAD_AR_FN(opt)(a, AR_X);
    if (!x) return RAD_E_INVAL;
    if (!RAD_AR_FN(contig)(x)) return RAD_E_STRIDE;

    const RadTensor* y = RAD_AR_FN(opt)(a, AR_Y);
    if (y) {
        if (!RAD_AR_FN(contig)(y)) return RAD_E_STRIDE;
        if (RAD_AR_FN(numel)(y) != RAD_AR_FN(numel)(x)) return RAD_E_SHAPE;
    }

    const long n = (long)RAD_AR_FN(numel)(x);
    if (n <= 0) return RAD_E_SHAPE;
    if (n > in->max_numel) return RAD_E_SHAPE;    /* the peer scratch was sized for max_numel */

    /* The push uses 16-byte vector stores and libr4d throws on a partial word; check it here. */
    if (((long long)n * in->esize) % 16) return RAD_E_ALIGN;
    if (!RAD_AR_FN(aligned)(x->data, 16)) return RAD_E_ALIGN;
    if (y && !RAD_AR_FN(aligned)(y->data, 16)) return RAD_E_ALIGN;

    RAD_AR_CFG_T cfgv;
    RAD_AR_FN(cfg_ar)(a, &cfgv);

    c->in    = in;
    c->inp   = RAD_AR_FN(addr)(x);
    c->out   = y ? RAD_AR_FN(addr)(y) : RAD_AR_FN(addr)(x);
    c->numel = n;
    c->nthreads = cfgv.nthreads;
    c->drain    = cfgv.drain;
    c->acq      = cfgv.acq;
    c->pub      = cfgv.pub;

    const long words16 = (long)n * in->esize / 16;
    long basis = shard_nb ? words16 / in->world : words16;
    if (shard_nb && ar8_weights_for(in, n)) {
        long off[RAD_AR_SYM(MAX_RANKS) + 1];
        basis = RAD_AR_FN(ar_shard_table)(words16, in->world, in->shard_w, off);
    }
    /* The two-shots move shards, so they use the smaller basis and a tighter ceiling; the
     * full-message rule over-launches across the mid band. */
    int cap = in->nb_cap;
    if (shard_nb && cap > 24) cap = 24;
    /* Every block handshakes with all seven peers at eight ranks; past eight blocks the extra
     * flag rounds cost more than the added reduce bandwidth (8 against 16 blocks measured up to 3 %
     * faster from 2097152 elements on). */
    if (shard_nb && in->world == 8 && cap > 8) cap = 8;
    /* a decode-sized shard takes the decode rule (nb_for_shard), a prompt-sized one nb_for's */
    c->nblocks = cfgv.nblocks > 0 ? cfgv.nblocks
               : (shard_nb && basis <= kTsDecodeShard) ? nb_for_shard(basis, cap) : nb_for(basis, cap);
    if (c->nblocks > in->max_blocks) c->nblocks = in->max_blocks;
    return RAD_OK;
}

/* ------------------------------------------------------------------ all-gather
 *
 * The instance, scratch and flags are the all-reduce's; a slot holds a full input message, so
 * r4d_rad_ar_init sizes it from the same `numel` parameter. The wide form uses the wide family's
 * peer arrays and r4d_ar_handshake (r4d_ar_wide.h), as the wide one-shots do. Its launchers live in
 * r4d_ar_gather_Nrank.hip and are declared here, not in r4d.h, since their only caller is this
 * plugin. */
extern "C" void RAD_AR_FN(ar_gather_4rank)(long peer_scratch0, long peer_scratch1, long peer_scratch2,
                                    long peer_flags0, long peer_flags1, long peer_flags2,
                                    long my_scratch, long my_flags, long seq_ctrs,
                                    long slot_stride16, long inp, long out, long n_elem,
                                    long dtype, long rank, long row_elems, long stream,
                                    long nblocks, long nthreads, long drain, long acq, long pub,
                                    long gate, long gate_ctr, long dpitch, long spitch, long chain);
extern "C" void RAD_AR_FN(ar_gather_8rank)(long peer_scratch0, long peer_scratch1, long peer_scratch2,
                                    long peer_scratch3, long peer_scratch4, long peer_scratch5,
                                    long peer_scratch6, long peer_flags0, long peer_flags1,
                                    long peer_flags2, long peer_flags3, long peer_flags4,
                                    long peer_flags5, long peer_flags6, long my_scratch,
                                    long my_flags, long seq_ctrs, long slot_stride16, long inp,
                                    long out, long n_elem, long dtype, long rank, long row_elems,
                                    long stream, long nblocks, long nthreads, long drain, long acq,
                                    long pub, long dpitch, long spitch);

/* Not ar_setup: an all-gather's output is world_size times its input. With `row`, `y` may also be
 * the leading world_size * row columns of a wider buffer and `x` a row-wide window of one
 * (docs/OPS.md); `*dpitch_out` and `*spitch_out` are then their row pitches in elements, else 0. */
static int ar_gather_wide_setup(const RadArgs* a, int ws, const ArInst** out_in, ArCall* c,
                                long long* row_out, long long* dpitch_out,
                                long long* spitch_out) {
    const ArInst* in = (const ArInst*)(a ? a->instance : nullptr);
    if (!in) return RAD_E_STATE;                  /* init did not run: a core sequencing bug */
    if (in->world != ws) return RAD_E_SHAPE;      /* the peer bundle is compiled for this width */

    const RadTensor* x = RAD_AR_FN(opt)(a, AR_X);
    const RadTensor* y = RAD_AR_FN(opt)(a, AR_Y);
#if RAD_AR_EXTENDED
    /* The operand rules (r4d_ar_gather_admit.h: host-callable, so a test holds an architecture's issued
     * gather to them without a card; the DSpark walk's key gather, tests/r4d_emu/test_ds41walk.cpp). */
#else
    if (!x || !y) return RAD_E_INVAL;             /* the gather has no in-place form */
    if (y->data == x->data) return RAD_E_INVAL;

    const long n = (long)RAD_AR_FN(numel)(x);
    if (n <= 0 || n > in->max_numel) return RAD_E_SHAPE;
    /* y is [world_size * numel], rank r's contribution at offset r * numel (docs/OPS.md). */
    if ((long long)RAD_AR_FN(numel)(y) != (long long)n * in->world) return RAD_E_SHAPE;

#endif
    const long long row = RAD_AR_FN(pgeti_or)(a->p, a->n_p, "row", 0);
#if RAD_AR_EXTENDED
    long long dpitch = 0, spitch = 0;
    const int adm = RAD_AR_FN(ar_gather_admit)(x, y, in->world, in->max_numel, in->esize, row, &dpitch, &spitch);
    if (adm != RAD_OK) return adm;
    const long n = (long)RAD_AR_FN(numel)(x);
#else
    if (row < 0 || (row > 0 && (n % row || (row * in->esize) % 16))) return RAD_E_SHAPE;
    /* A row-interleaved gather's [rows][world * row] may sit in the leading columns of a wider
     * buffer, the pitch in whole 16-byte words: rows land at that pitch, the rest of each row is
     * left alone. */
    long long dpitch = 0;
    if (!RAD_AR_FN(contig)(y)) {
        const long long p = RAD_AR_FN(row_pitch)(y);
        if (row <= 0 || y->rank != 2 || p <= 0 || y->shape[1] != (int64_t)row * in->world ||
            (p * in->esize) % 16)
            return RAD_E_STRIDE;
        dpitch = p;
    }
    /* Likewise x may be [rows][row] read at a wider pitch: a rank's window of a row it computed
     * wider (a split linear's block-aligned superset, arch/common/rad_block_dflash2.h). */
    long long spitch = 0;
    if (!RAD_AR_FN(contig)(x)) {
        const long long p = RAD_AR_FN(row_pitch)(x);
        if (row <= 0 || x->rank != 2 || p <= 0 || x->shape[1] != (int64_t)row ||
            (p * in->esize) % 16)
            return RAD_E_STRIDE;
        spitch = p;
    }

    if (((long long)n * in->esize) % 16) return RAD_E_ALIGN;
    if (!RAD_AR_FN(aligned)(x->data, 16) || !RAD_AR_FN(aligned)(y->data, 16)) return RAD_E_ALIGN;
#endif

    RAD_AR_CFG_T cfgv;
    RAD_AR_FN(cfg_ar)(a, &cfgv);
    const long words16 = (long)n * in->esize / 16;
    int nblocks = cfgv.nblocks > 0 ? cfgv.nblocks : nb_for(words16, in->nb_cap);
    if (nblocks > in->max_blocks) nblocks = in->max_blocks;

    *out_in = in;
    c->in = in;
    c->inp = RAD_AR_FN(addr)(x);
    c->out = RAD_AR_FN(addr)(y);
    c->numel = n;
    c->nblocks = nblocks;
    c->nthreads = cfgv.nthreads;
    c->drain = cfgv.drain;
    c->acq = cfgv.acq;
    c->pub = cfgv.pub;
    *row_out = row;
    *dpitch_out = dpitch;
    *spitch_out = spitch;
    return RAD_OK;
}

extern "C" int RAD_AR_FN(rad_ar_gather_2rank)(const RadArgs* a, RadStream s) {
    const ArInst* in = nullptr;
    ArCall c;
    long long row = 0, dpitch = 0, spitch = 0;
    int rc = ar_gather_wide_setup(a, 2, &in, &c, &row, &dpitch, &spitch);
    if (rc != RAD_OK) return rc;
    const long wcap = in->window;
    if (wcap <= 0) return RAD_E_SHAPE;
    const long e = in->esize;
    auto launch_win = [&](long inp, long out, long n, long wrow, long wdp, long wsp) -> int {
        const long words16 = n * e / 16;
        int nb = c.nblocks;
        if (nb > words16) nb = (int)words16;
        if (nb < 1) nb = 1;
#if RAD_AR_EXTENDED
        traffic_all(in, n, kTrGather);
#endif
        RAD_AR_TRY_BEGIN
            RAD_AR_FN(ar_gather_2rank)(in->peer_scratch[0], in->my_scratch, in->peer_flags[0], in->my_flags,
                                in->my_seq, in->slot16, inp, out, n, in->dtype, in->rank,
                                wrow, (long)(uintptr_t)s, nb, c.nthreads, c.drain,
#if RAD_AR_EXTENDED
                                c.acq, wdp, wsp, in->my_stage);
#else
                                c.acq, wdp, wsp);
#endif
        RAD_AR_TRY_END("ar_gather_2rank")
        return RAD_OK;
    };
    if (c.numel <= wcap) {
        return launch_win(c.inp, c.out, c.numel, (long)row, (long)dpitch, (long)spitch);
    }
    if (row <= 0) {
        const long align_e = 16 / e;
        const long step = wcap - (wcap % align_e);
        if (step <= 0) return RAD_E_SHAPE;
        for (long off = 0; off < c.numel; off += step) {
            const long n = (c.numel - off < step) ? (c.numel - off) : step;
            const int ret = launch_win(c.inp + off * e, c.out + off * e, n, 0L, c.numel, 0L);
            if (ret != RAD_OK) return ret;
        }
        return RAD_OK;
    }
    const long sp = spitch > 0 ? (long)spitch : (long)row;
    const long dp = dpitch > 0 ? (long)dpitch : 2L * (long)row;
    const long M = c.numel / (long)row;
    if (row <= wcap) {
        const long rstep = wcap / (long)row;
        for (long r0 = 0; r0 < M; r0 += rstep) {
            const long rm = (M - r0 < rstep) ? (M - r0) : rstep;
            const int ret = launch_win(c.inp + r0 * sp * e, c.out + r0 * dp * e, rm * (long)row,
                                       (long)row, (long)dpitch, (long)spitch);
            if (ret != RAD_OK) return ret;
        }
        return RAD_OK;
    }
    const long align_e = 16 / e;
    const long cstep = wcap - (wcap % align_e);
    if (cstep <= 0) return RAD_E_SHAPE;
    for (long m = 0; m < M; ++m) {
        for (long c0 = 0; c0 < (long)row; c0 += cstep) {
            const long cw = ((long)row - c0 < cstep) ? ((long)row - c0) : cstep;
            const int ret = launch_win(c.inp + (m * sp + c0) * e, c.out + (m * dp + c0) * e,
                                       cw, 0L, (long)row, 0L);
            if (ret != RAD_OK) return ret;
        }
    }
    return RAD_OK;
}

extern "C" int RAD_AR_FN(rad_ar_gather_3rank)(const RadArgs* a, RadStream s) {
    const ArInst* in = nullptr;
    ArCall c;
    long long row = 0, dpitch = 0, spitch = 0;
    int rc = ar_gather_wide_setup(a, 3, &in, &c, &row, &dpitch, &spitch);
    if (rc != RAD_OK) return rc;
#if RAD_AR_EXTENDED
    traffic_all(in, c.numel, kTrGather);
#endif
    RAD_AR_TRY("ar_gather_3rank",
        RAD_AR_FN(ar_gather_3rank)(in->peer_scratch[0], in->peer_scratch[1],
                            in->peer_flags[0], in->peer_flags[1],
                            in->my_scratch, in->my_flags, in->my_seq, in->slot16,
                            c.inp, c.out, c.numel, in->dtype, in->rank, (long)row,
                            (long)(uintptr_t)s, c.nblocks, c.nthreads, c.drain, c.acq, c.pub,
                            (long)dpitch, (long)spitch));
    return RAD_OK;
}

extern "C" int RAD_AR_FN(rad_ar_gather_4rank)(const RadArgs* a, RadStream s) {
    const ArInst* in = nullptr;
    ArCall c;
    long long row = 0, dpitch = 0, spitch = 0;
    int rc = ar_gather_wide_setup(a, 4, &in, &c, &row, &dpitch, &spitch);
    if (rc != RAD_OK) return rc;
    /* One handshake, placement after it local: the release is the one-shot's. */
    const long gate = link_gate(a), early = in->host ? 0L : gate;
    const long wcap = in->window;
    if (wcap <= 0) return RAD_E_SHAPE;
    const long e = in->esize;
    auto launch_win = [&](long inp, long out, long n, long wrow, long wdp, long wsp, bool last) -> int {
        const long ew = last ? early : 0L;
#if RAD_AR_EXTENDED
        traffic_all(in, n, kTrGather);
#endif
        RAD_AR_TRY("ar_gather_4rank",
            RAD_AR_FN(ar_gather_4rank)(in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2],
                                in->peer_flags[0], in->peer_flags[1], in->peer_flags[2],
                                in->my_scratch, in->my_flags, in->my_seq, in->slot16,
                                inp, out, n, in->dtype, in->rank, wrow,
                                (long)(uintptr_t)s, c.nblocks, c.nthreads, c.drain, c.acq, c.pub,
                                ew, ew ? in->gate_ctr : 0L, wdp, wsp,
                                ar_chain(a, n)));
        return ew ? RAD_LINK_ENDED : RAD_OK;
    };
    if (c.numel <= wcap) {
        return launch_win(c.inp, c.out, c.numel, (long)row, (long)dpitch, (long)spitch, true);
    }
    if (row <= 0) {
        const long align_e = 16 / e;
        const long step = wcap - (wcap % align_e);
        if (step <= 0) return RAD_E_SHAPE;
        for (long off = 0; off < c.numel; off += step) {
            const long n = (c.numel - off < step) ? (c.numel - off) : step;
            const bool last = (off + n >= c.numel);
            const int ret = launch_win(c.inp + off * e, c.out + off * e, n, 0L, c.numel, 0L, last);
            if (ret != RAD_OK) return ret;
        }
        return RAD_OK;
    }
    const long sp = spitch > 0 ? (long)spitch : (long)row;
    const long dp = dpitch > 0 ? (long)dpitch : 4L * (long)row;
    const long M = c.numel / (long)row;
    if (row <= wcap) {
        const long rstep = wcap / (long)row;
        for (long r0 = 0; r0 < M; r0 += rstep) {
            const long rm = (M - r0 < rstep) ? (M - r0) : rstep;
            const bool last = (r0 + rm >= M);
            const int ret = launch_win(c.inp + r0 * sp * e, c.out + r0 * dp * e, rm * (long)row,
                                       (long)row, (long)dpitch, (long)spitch, last);
            if (ret != RAD_OK) return ret;
        }
        return RAD_OK;
    }
    const long align_e = 16 / e;
    const long cstep = wcap - (wcap % align_e);
    if (cstep <= 0) return RAD_E_SHAPE;
    for (long m = 0; m < M; ++m) {
        for (long c0 = 0; c0 < (long)row; c0 += cstep) {
            const long cw = ((long)row - c0 < cstep) ? ((long)row - c0) : cstep;
            const bool last = (m + 1 == M) && (c0 + cw >= (long)row);
            const int ret = launch_win(c.inp + (m * sp + c0) * e, c.out + (m * dp + c0) * e,
                                       cw, 0L, (long)row, 0L, last);
            if (ret != RAD_OK) return ret;
        }
    }
    return RAD_OK;
}

extern "C" int RAD_AR_FN(rad_ar_gather_8rank)(const RadArgs* a, RadStream s) {
    const ArInst* in = nullptr;
    ArCall c;
    long long row = 0, dpitch = 0, spitch = 0;
    int rc = ar_gather_wide_setup(a, 8, &in, &c, &row, &dpitch, &spitch);
    if (rc != RAD_OK) return rc;
#if RAD_AR_EXTENDED
    traffic_all(in, c.numel, kTrGather);
#endif
    RAD_AR_TRY("ar_gather_8rank",
        RAD_AR_FN(ar_gather_8rank)(in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2],
                            in->peer_scratch[3], in->peer_scratch[4], in->peer_scratch[5],
                            in->peer_scratch[6],
                            in->peer_flags[0], in->peer_flags[1], in->peer_flags[2],
                            in->peer_flags[3], in->peer_flags[4], in->peer_flags[5],
                            in->peer_flags[6],
                            in->my_scratch, in->my_flags, in->my_seq, in->slot16,
                            c.inp, c.out, c.numel, in->dtype, in->rank, (long)row,
                            (long)(uintptr_t)s, c.nblocks, c.nthreads, c.drain, c.acq, c.pub,
                            (long)dpitch, (long)spitch));
    return RAD_OK;
}

/* ------------------------------------------------------------------ 2-rank one-shot */

/* A window is what build() sized the slot for: the declared bound for a whole-message instance,
 * the cap for a windowed one. */
static inline long ar_window_elems(const ArInst* in) { return in->window; }

extern "C" int RAD_AR_FN(rad_ar_oneshot_2rank_exact)(const RadArgs* a, RadStream s) {
    ArCall c;
    int rc = ar_setup(a, &c, 0);
    if (rc != RAD_OK) return rc;
    if (c.in->world != 2) return RAD_E_SHAPE;
    const long wcap = ar_window_elems(c.in);
    if (wcap <= 0) return RAD_E_SHAPE;
    for (long off = 0; off < c.numel; off += wcap) {
        const long n = c.numel - off < wcap ? c.numel - off : wcap;
        const long e = c.in->esize;
#if RAD_AR_EXTENDED
        traffic_all(c.in, n, kTrOneShot);
#endif
        RAD_AR_TRY_BEGIN
            RAD_AR_FN(ar_oneshot_2rank_exact)(c.in->peer_scratch[0], c.in->my_scratch,
                                       c.in->peer_flags[0], c.in->my_flags, c.in->my_seq,
                                       c.in->slot16, c.inp + off * e, c.out + off * e, n,
                                       c.in->dtype,
#if RAD_AR_EXTENDED
                                       (long)(uintptr_t)s, c.nblocks, c.nthreads, c.drain, c.acq,
                                       c.in->my_stage, ar_chain(a, n));
#else
                                       (long)(uintptr_t)s, c.nblocks, c.nthreads, c.drain, c.acq);
#endif
        RAD_AR_TRY_END("ar_oneshot_2rank_exact")
    }
    return RAD_OK;
}

/* Below this size the compressed wire does not pay. A decode all-reduce (eight residual rows,
 * 80 KiB) already runs at ~92% of one-way link bandwidth on the exact kernel, leaving nothing for a
 * 2.4x smaller payload to recover against rotate, pack and unpack. A prefill chunk is 40x larger
 * and bandwidth-bound. So the row is chosen at declare and the wire per launch. */
enum { RAD_AR_SYM(AR_WHT6_MIN_BYTES) = 128 * 1024 };

/* Block ceiling for the compressed path: it moves three eighths of the bytes, so it needs more
 * blocks to saturate the same link. */
enum { RAD_AR_SYM(AR_WHT6_NB_CAP) = 48 };

/* The rotated wire's fused writes run 512 threads per block, not 1024. Their waves are
 * latency-bound on the gather's routed rows and the write's streams; at a 2048-row chunk, twice as
 * many resident blocks of half the size is 5-9% faster per call, while 96 or 192 blocks of 1024
 * do not help. */
enum { RAD_AR_SYM(AR_WHT6_FUSED_THREADS) = 512 };
#if RAD_AR_EXTENDED

/* The two-rank fused writes' coded push (r4d_ar_hc_write_coded_kernel: ~12.1 bits a bf16 value
 * instead of 16, the same bytes out) from this message size. Coding costs each block its encode and
 * the peer's decode and saves a quarter of the bytes, so it pays where a message's time is the
 * link's. On 2x R9700 (PCIe 4.0 P2P), rows of 2560 with four streams, N x [producer, reduction]
 * chained on both cards, coded against plain time a reduction, each at its grid below (the gather
 * form in brackets):
 *
 *     20 KiB  1.48 (1.48)    240 KiB  1.01 (1.04)    960 KiB  0.89 (0.75)      5 MiB  0.84 (0.82)
 *     65 KiB  1.14 (1.11)    320 KiB  0.97 (0.99)   1.25 MiB  0.86 (0.71)     10 MiB  0.82 (0.82)
 *    120 KiB  1.11 (1.08)    480 KiB  0.92 (0.95)    2.5 MiB  0.83 (0.84)   11.7 MiB  0.84 (0.84)
 *    160 KiB  1.05 (1.05)    640 KiB  0.89 (0.89)
 *
 * (20 KiB is the register form's step, 3.7 us against 5.5; 10 MiB a 2048-row chunk's, 533 us
 * against 436 and 627 against 513), and the same crossing with the link idle 100 us between
 * reductions, as in a decode step. The forms meet near 280 KiB, so the floor sits at 512 KiB,
 * where coding has begun to pay: a prefill chunk from 103 rows of 2560 is coded, and a decode or
 * verify step of eight streams (48 rows, 240 KiB) is not. A message that does not code at all
 * (every group raw) costs 14% more than plain at 240 KiB, 7% at 640 KiB and 1% at 10 MiB;
 * Qwen3.8-Flash-Next's prefill sends 0.8% (the mixers) and 0.02% (the experts) of its words raw,
 * 12.16 and 12.13 bits a value.
 *
 * `coded` (0 or 1), a launch parameter no declaration carries, pins one launch: r4d_selftest's
 * arms. */
enum { RAD_AR_SYM(AR_CODED_MIN_BYTES) = 512 * 1024 };

/* The coded form's grid. Its blocks code and decode in waves of 32 words, so it runs 1024 threads
 * a block whatever the row's tuned `nthreads` (at 512 a 10 MiB reduction takes 536 us against 435),
 * and with a quarter of the bytes off the link the memory behind it shows: up to 48 blocks instead
 * of 24 (the gather form at 2048 rows 559 us at 24 blocks and 513 at 48, at 192 rows 53 and 42;
 * 3% slower at 384 to 512 rows, nothing else). Part of the table's 0.75 and 0.71 is that grid: the
 * plain gather at 192 rows takes 59 us at 24 blocks and 49 at 48, where coding alone gives 0.87. */
enum { RAD_AR_SYM(AR_CODED_NB_CAP) = 48, RAD_AR_SYM(AR_CODED_THREADS) = 1024 };

static long long ar_coded_min_bytes() { return (long long)RAD_AR_SYM(AR_CODED_MIN_BYTES); }

/* Whether a fused write of `words16` 16-byte words takes the coded push: asked for (the floor, or
 * the launch's `coded`) and fitting the form (r4d_ar_coded2_ok; the gather's launcher adds its
 * table's bound). Both ranks decide from the same M and n. */
static long ar_coded(const RadArgs* a, const ArInst* in, long words16) {
    if (in->host || !RAD_AR_FN(ar_coded2_ok)(words16, in->slot16, in->my_stage)) return 0;
    const long long pin = RAD_AR_FN(geti_or)(a, "coded", -1);
    if (pin >= 0) return pin != 0;
    return (long long)words16 * 16 >= ar_coded_min_bytes();
}
#endif

extern "C" int RAD_AR_FN(rad_ar_oneshot_2rank_wht6)(const RadArgs* a, RadStream s) {
    ArCall c;
    int rc = ar_setup(a, &c, 0);
    if (rc != RAD_OK) return rc;
    if (c.in->world != 2) return RAD_E_SHAPE;
    if (c.in->dtype == 2) return RAD_E_DTYPE;      /* the rotated wire is bf16/fp16 only */
    if (!c.in->locpack) return RAD_E_STATE;

    int group = 0, bits = 0, chunk = 0;
    RAD_AR_FN(ar_wht6_dims)(&group, &bits, &chunk);

    /* Size gate: below the floor, or when the rotation's group does not tile the message, use the
     * exact kernel. Both share this instance's scratch, flags and sequence counters and one flag
     * value space, so mixing them on a stream is protocol-safe. A floor of 0 forces the rotated
     * wire. */
    const long long floor_b = RAD_AR_FN(pgeti_or)(a->p, a->n_p, "min_bytes", RAD_AR_SYM(AR_WHT6_MIN_BYTES));
    const long long msg_b   = (long long)c.numel * c.in->esize;
    const long wcap = ar_window_elems(c.in);
    if (wcap <= 0) return RAD_E_SHAPE;
    const long e = c.in->esize;
    if (group <= 0 || c.numel % group || msg_b < floor_b) {
        for (long off = 0; off < c.numel; off += wcap) {
            const long n = c.numel - off < wcap ? c.numel - off : wcap;
#if RAD_AR_EXTENDED
            traffic_all(c.in, n, kTrOneShot);
#endif
            RAD_AR_TRY_BEGIN
                RAD_AR_FN(ar_oneshot_2rank_exact)(c.in->peer_scratch[0], c.in->my_scratch,
                                           c.in->peer_flags[0], c.in->my_flags, c.in->my_seq,
                                           c.in->slot16, c.inp + off * e, c.out + off * e, n, c.in->dtype,
#if RAD_AR_EXTENDED
                                           (long)(uintptr_t)s, c.nblocks, c.nthreads, c.drain, c.acq,
                                           c.in->my_stage, ar_chain(a, n));
#else
                                           (long)(uintptr_t)s, c.nblocks, c.nthreads, c.drain, c.acq);
#endif
            RAD_AR_TRY_END("ar_oneshot_2rank_exact")
        }
        return RAD_OK;
    }

    const long wcap_g = (wcap / group) * group;
    if (wcap_g <= 0) return RAD_E_SHAPE;
    RAD_AR_CFG_T cfgv;
    RAD_AR_FN(cfg_ar)(a, &cfgv);
    for (long off = 0; off < c.numel; off += wcap_g) {
        const long n = c.numel - off < wcap_g ? c.numel - off : wcap_g;
        int nb_use = c.nblocks;
        if (cfgv.nblocks <= 0) {
            int nb = nb_for(n * e / 16, RAD_AR_SYM(AR_WHT6_NB_CAP));
            if (nb > c.in->max_blocks) nb = c.in->max_blocks;
            nb_use = nb;
        }
#if RAD_AR_EXTENDED
        traffic_all(c.in, n, kTrLossy, 6, 8 * c.in->esize);
#endif
        RAD_AR_TRY_BEGIN
            RAD_AR_FN(ar_oneshot_2rank_wht6)(c.in->peer_scratch[0], c.in->my_scratch,
                                      c.in->peer_flags[0], c.in->my_flags, c.in->my_seq,
                                      c.in->locpack, c.in->slot_bytes, c.in->slot_bytes / 2,
                                      c.inp + off * e, c.out + off * e, n, c.in->dtype,
#if RAD_AR_EXTENDED
                                      (long)(uintptr_t)s, nb_use, c.nthreads, c.drain, c.acq,
                                      c.in->my_stage);
#else
                                      (long)(uintptr_t)s, nb_use, c.nthreads, c.drain, c.acq);
#endif
        RAD_AR_TRY_END("ar_oneshot_2rank_wht6")
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ wide (3 / 4 / 8 rank)
 *
 * Peer arguments are in ascending global rank with the current rank removed, the order build()
 * filled peer_scratch/peer_flags in. */

/* The one-shots are safe in place: the thread that stores output word k is the one that read
 * input word k (for its push and its own term of the fold), and peers read only their own scratch
 * (r4d_ar_oneshot_Nrank_exact.hip). */
extern "C" int RAD_AR_FN(rad_ar_oneshot_3rank_exact)(const RadArgs* a, RadStream s) {
    ArCall c;
    int rc = ar_setup(a, &c, 0);
    if (rc != RAD_OK) return rc;
    if (c.in->world != 3) return RAD_E_SHAPE;
    const ArInst* in = c.in;
    const long wcap = ar_window_elems(in), esz = in->esize;
    if (wcap <= 0) return RAD_E_SHAPE;
    for (long off = 0; off < c.numel; off += wcap) {
        const long n = c.numel - off < wcap ? c.numel - off : wcap;
#if RAD_AR_EXTENDED
        traffic_all(in, n, kTrOneShot);
#endif
        RAD_AR_TRY_BEGIN
            RAD_AR_FN(ar_oneshot_3rank_exact)(in->peer_scratch[0], in->peer_scratch[1],
                                       in->peer_flags[0], in->peer_flags[1],
                                       in->my_scratch, in->my_flags, in->my_seq, in->slot16,
                                       c.inp + off * esz, c.out + off * esz, n, in->dtype,
                                       in->rank, (long)(uintptr_t)s, c.nblocks, c.nthreads,
#if RAD_AR_EXTENDED
                                       c.drain, c.acq, c.pub, ar_chain(a, n));
#else
                                       c.drain, c.acq, c.pub);
#endif
        RAD_AR_TRY_END("ar_oneshot_3rank_exact")
    }
    return RAD_OK;
}

extern "C" int RAD_AR_FN(rad_ar_oneshot_4rank_exact)(const RadArgs* a, RadStream s) {
    ArCall c;
    int rc = ar_setup(a, &c, 0);
    if (rc != RAD_OK) return rc;
    if (c.in->world != 4) return RAD_E_SHAPE;
    const ArInst* in = c.in;
    const long wcap = ar_window_elems(in), esz = in->esize;
    if (wcap <= 0) return RAD_E_SHAPE;
    for (long off = 0; off < c.numel; off += wcap) {
        const long n = c.numel - off < wcap ? c.numel - off : wcap;
        const long inp = c.inp + off * esz, out = c.out + off * esz;
        const long ts_min = RAD_AR_FN(cfg_ar_ts_min)(a);
        const long words16 = n * in->esize / 16;
#if RAD_AR_EXTENDED
        const int* weights = ar8_weights_for(in, n);
        long ts_off[RAD_AR_SYM(MAX_RANKS) + 1];
        const long ts_sh_max = words16 >= in->world || weights
                                   ? RAD_AR_FN(ar_shard_table)(words16, in->world, weights, ts_off) : 0;
        if (ts_min > 0 && n >= ts_min && (weights || words16 % in->world == 0) &&
            ts_sh_max > 0 && 2 * ts_sh_max * 16 <= in->slot_bytes &&
#else
        if (ts_min > 0 && n >= ts_min && words16 % in->world == 0 &&
            2 * (n * in->esize) / in->world <= in->slot_bytes &&
#endif
            n <= RAD_AR_SYM(AR_TWOSHOT_WIDE_MAX_ELEMS)) {
            RAD_AR_CFG_T cfgv;
            RAD_AR_FN(cfg_ar)(a, &cfgv);
            int nb = cfgv.nblocks > 0 ? cfgv.nblocks
#if RAD_AR_EXTENDED
                                      : nb_for_shard(ts_sh_max, in->nb_cap > 24 ? 24 : in->nb_cap);
#else
                                      : nb_for_shard(words16 / in->world,
                                                     in->nb_cap > 24 ? 24 : in->nb_cap);
#endif
            if (nb > in->max_blocks) nb = in->max_blocks;
            const long gate = link_gate(a), early = (in->host || off + n < c.numel) ? 0L : gate;
#if RAD_AR_EXTENDED
            traffic_twoshot(in, n, weights, kTrTwoShot);
#endif
            RAD_AR_TRY_BEGIN
#if RAD_AR_EXTENDED
                RAD_AR_FN(ar_twoshot_4rank_exact_w)(in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2],
                                             in->peer_flags[0], in->peer_flags[1], in->peer_flags[2],
                                             in->my_scratch, in->my_flags, in->my_seq, in->slot16,
                                             inp, out, n, in->dtype, in->rank,
                                             (long)(uintptr_t)s, nb, c.nthreads, c.drain, c.acq,
                                             c.pub, early, early ? in->gate_ctr : 0L,
                                             ar_chain(a, n), weights);
#else
                RAD_AR_FN(ar_twoshot_4rank_exact)(in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2],
                                           in->peer_flags[0], in->peer_flags[1], in->peer_flags[2],
                                           in->my_scratch, in->my_flags, in->my_seq, in->slot16,
                                           inp, out, n, in->dtype, in->rank,
                                           (long)(uintptr_t)s, nb, c.nthreads, c.drain, c.acq,
                                           c.pub, early, early ? in->gate_ctr : 0L,
                                           ar_chain(a, n));
#endif
            RAD_AR_TRY_END("ar_oneshot_4rank_exact (two-shot)")
            if (early) return RAD_LINK_ENDED;
            continue;
        }
        const long gate = link_gate(a), early = (in->host || off + n < c.numel) ? 0L : gate;
#if RAD_AR_EXTENDED
        traffic_all(in, n, kTrOneShot);
#endif
        RAD_AR_TRY_BEGIN
            RAD_AR_FN(ar_oneshot_4rank_exact)(in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2],
                                       in->peer_flags[0], in->peer_flags[1], in->peer_flags[2],
                                       in->my_scratch, in->my_flags, in->my_seq, in->slot16,
                                       inp, out, n, in->dtype, in->rank,
                                       (long)(uintptr_t)s, c.nblocks, c.nthreads, c.drain, c.acq,
#if RAD_AR_EXTENDED
                                       c.pub, early, early ? in->gate_ctr : 0L, ar_chain(a, n));
#else
                                       c.pub, early, early ? in->gate_ctr : 0L);
#endif
        RAD_AR_TRY_END("ar_oneshot_4rank_exact")
        if (early) return RAD_LINK_ENDED;
    }
    return RAD_OK;
}

extern "C" int RAD_AR_FN(rad_ar_oneshot_8rank_exact)(const RadArgs* a, RadStream s) {
    ArCall c;
    int rc = ar_setup(a, &c, 0);
    if (rc != RAD_OK) return rc;
    if (c.in->world != 8) return RAD_E_SHAPE;
    const ArInst* in = c.in;
#if RAD_AR_EXTENDED
    traffic_all(c.in, c.numel, kTrOneShot);
#endif
    RAD_AR_TRY("ar_oneshot_8rank_exact",
        RAD_AR_FN(ar_oneshot_8rank_exact)(in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2],
                                   in->peer_scratch[3], in->peer_scratch[4], in->peer_scratch[5],
                                   in->peer_scratch[6],
                                   in->peer_flags[0], in->peer_flags[1], in->peer_flags[2],
                                   in->peer_flags[3], in->peer_flags[4], in->peer_flags[5],
                                   in->peer_flags[6],
                                   in->my_scratch, in->my_flags, in->my_seq, in->slot16,
                                   c.inp, c.out, c.numel, in->dtype, in->rank,
                                   (long)(uintptr_t)s, c.nblocks, c.nthreads, c.drain, c.acq,
#if RAD_AR_EXTENDED
                                   c.pub, ar_chain(a, c.numel)));
#else
                                   c.pub));
#endif
    return RAD_OK;
}

/* The two-shots shard the message, so their block count scales with the shard.
 *
 * In place is safe (r4d_ar_twoshot_Nrank_exact.hip): a thread uses the same word offsets k in all
 * three phases (push reads word k of every peer's shard, reduce overwrites word k of its own,
 * assemble writes word k of every peer's shard), so each input word is overwritten only by the
 * thread that already read it, and peers read only their own scratch. The selector gives the
 * two-shot messages above the one-shot's size bound (r4d_rows.cpp, cArTsExact4). */
/* At three ranks the shards are uneven, so there is no divisibility check: the first
 * (words % 3) shards get one extra word and the slot holds two of the longest. The fold is the
 * one-shot's (fp32, ascending rank), so the band edge between the two rows changes no bits. */
extern "C" int RAD_AR_FN(rad_ar_twoshot_3rank_exact)(const RadArgs* a, RadStream s) {
    ArCall c;
    int rc = ar_setup(a, &c, 1);
    if (rc != RAD_OK) return rc;
    if (c.in->world != 3) return RAD_E_SHAPE;
    if (c.numel > RAD_AR_SYM(AR_TWOSHOT_WIDE_MAX_ELEMS)) return RAD_E_SHAPE;
    const long words16 = c.numel * c.in->esize / 16;
    if (words16 < c.in->world) return RAD_E_SHAPE;
    const long sh_max = (words16 + c.in->world - 1) / c.in->world;
    if (2 * sh_max * 16 > c.in->slot_bytes) return RAD_E_SCRATCH;
    const ArInst* in = c.in;
#if RAD_AR_EXTENDED
    traffic_twoshot(c.in, c.numel, nullptr, kTrTwoShot);
#endif
    RAD_AR_TRY("ar_twoshot_3rank_exact",
        RAD_AR_FN(ar_twoshot_3rank_exact)(in->peer_scratch[0], in->peer_scratch[1],
                                   in->peer_flags[0], in->peer_flags[1],
                                   in->my_scratch, in->my_flags, in->my_seq, in->slot16,
                                   c.inp, c.out, c.numel, in->dtype, in->rank,
                                   (long)(uintptr_t)s, c.nblocks, c.nthreads, c.drain, c.acq,
                                   c.pub));
    return RAD_OK;
}

extern "C" int RAD_AR_FN(rad_ar_twoshot_4rank_exact)(const RadArgs* a, RadStream s) {
    ArCall c;
    int rc = ar_setup(a, &c, 1);
    if (rc != RAD_OK) return rc;
    if (c.in->world != 4) return RAD_E_SHAPE;
    if (c.numel > RAD_AR_SYM(AR_TWOSHOT_WIDE_MAX_ELEMS)) return RAD_E_SHAPE;
    const ArInst* in = c.in;
    const long wcap = ar_window_elems(in), esz = in->esize;
    if (wcap <= 0) return RAD_E_SHAPE;
    for (long off = 0; off < c.numel; off += wcap) {
        const long n = c.numel - off < wcap ? c.numel - off : wcap;
        const long inp = c.inp + off * esz, out = c.out + off * esz;
        const long words16 = n * in->esize / 16;
#if RAD_AR_EXTENDED
        const int* weights = ar8_weights_for(in, n);
        if (!weights && words16 % in->world) return RAD_E_SHAPE;
        {
            long xoff[RAD_AR_SYM(MAX_RANKS) + 1];
            const long sh_max = RAD_AR_FN(ar_shard_table)(words16, in->world, weights, xoff);
            if (2 * sh_max * 16 > in->slot_bytes) return RAD_E_SCRATCH;
        }
#else
        if (words16 % in->world) return RAD_E_SHAPE;
        if (2 * (n * in->esize) / in->world > in->slot_bytes) return RAD_E_SCRATCH;
#endif
        const bool lane = RAD_AR_FN(geti_or)(a, "overlap", 0) == 1;
#if RAD_AR_EXTENDED
        const bool want_coded = lane || (!in->host && (long long)n * in->esize >= 262144LL);
        if (weights && !in->host && want_coded && RAD_AR_FN(geti_or)(a, "coded", 1) != 0 &&
            RAD_AR_FN(ar_twoshot_4rank_coded_w_ok)(n, in->dtype, in->slot16, weights)) {
            const long gate = link_gate(a), early = off + n < c.numel ? 0L : gate;
            traffic_twoshot(in, n, weights, kTrCoded, 121, 160);
            RAD_AR_TRY("ar_twoshot_4rank_exact (coded, weighted)",
                RAD_AR_FN(ar_twoshot_4rank_exact_coded_w)(in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2],
                                                   in->peer_flags[0], in->peer_flags[1], in->peer_flags[2],
                                                   in->my_scratch, in->my_flags, in->my_seq, in->slot16,
                                                   inp, out, n, in->rank, (long)(uintptr_t)s,
                                                   lane ? 16L : c.nblocks, 256L, c.drain, c.acq, c.pub,
                                                   early, early ? in->gate_ctr : 0L, ar_chain(a, n),
                                                   weights));
            if (early) return RAD_LINK_ENDED;
            continue;
        }
        if (!weights && want_coded && RAD_AR_FN(geti_or)(a, "coded", 1) != 0 &&
#else
        if (lane && RAD_AR_FN(geti_or)(a, "coded", 1) != 0 &&
#endif
            RAD_AR_FN(ar_twoshot_coded_ok)(n, in->dtype, 4, in->slot16)) {
            const long gate = link_gate(a), early = (in->host || off + n < c.numel) ? 0L : gate;
#if RAD_AR_EXTENDED
            const long nb_coded = lane ? 16L : c.nblocks;
            const long nt_coded = 256L;
            traffic_twoshot(in, n, nullptr, kTrCoded, 121, 160);
#else
            const long nb_coded = 4L;
            const long nt_coded = 1024L;
#endif
            RAD_AR_TRY("ar_twoshot_4rank_exact (coded)",
                RAD_AR_FN(ar_twoshot_4rank_exact_coded)(in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2],
                                                 in->peer_flags[0], in->peer_flags[1], in->peer_flags[2],
                                                 in->my_scratch, in->my_flags, in->my_seq, in->slot16,
                                                 inp, out, n, in->rank, (long)(uintptr_t)s,
                                                 nb_coded, nt_coded, c.drain, c.acq, c.pub, early,
                                                 early ? in->gate_ctr : 0L, ar_chain(a, n)));
            if (early) return RAD_LINK_ENDED;
            continue;
        }
        const long gate = link_gate(a), early = (in->host || off + n < c.numel) ? 0L : gate;
#if RAD_AR_EXTENDED
        traffic_twoshot(in, n, weights, kTrTwoShot);
#endif
        RAD_AR_TRY_BEGIN
#if RAD_AR_EXTENDED
            RAD_AR_FN(ar_twoshot_4rank_exact_w)(in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2],
                                         in->peer_flags[0], in->peer_flags[1], in->peer_flags[2],
                                         in->my_scratch, in->my_flags, in->my_seq, in->slot16,
                                         inp, out, n, in->dtype, in->rank,
                                         (long)(uintptr_t)s, c.nblocks, c.nthreads, c.drain, c.acq,
                                         c.pub, early, early ? in->gate_ctr : 0L,
                                         ar_chain(a, n), weights);
#else
            RAD_AR_FN(ar_twoshot_4rank_exact)(in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2],
                                       in->peer_flags[0], in->peer_flags[1], in->peer_flags[2],
                                       in->my_scratch, in->my_flags, in->my_seq, in->slot16,
                                       inp, out, n, in->dtype, in->rank,
                                       (long)(uintptr_t)s, c.nblocks, c.nthreads, c.drain, c.acq,
                                       c.pub, early, early ? in->gate_ctr : 0L,
                                       ar_chain(a, n));
#endif
        RAD_AR_TRY_END("ar_twoshot_4rank_exact")
        if (early) return RAD_LINK_ENDED;
    }
    return RAD_OK;
}

#if RAD_AR_EXTENDED
enum { kAr8CodedMinBytes = 4 << 20, kAr8CodedNbCap = 16 };
static bool ar8_coded(const RadArgs* a, const ArInst* in, long numel, const int* weights) {
    if (in->host || in->dtype != 0) return false;
    const long long pin = RAD_AR_FN(pgeti_or)(a->p, a->n_p, "coded", -1);
    const bool want = pin >= 0 ? pin != 0 : (long long)numel * in->esize >= kAr8CodedMinBytes;
    return want && r4d_ar_twoshot_8rank_coded_ok(numel, in->dtype, weights, in->slot16);
}
#endif

extern "C" int RAD_AR_FN(rad_ar_twoshot_8rank_exact)(const RadArgs* a, RadStream s) {
    ArCall c;
    int rc = ar_setup(a, &c, 1);
    if (rc != RAD_OK) return rc;
    if (c.in->world != 8) return RAD_E_SHAPE;
    if (c.numel > RAD_AR_SYM(AR_TWOSHOT_WIDE_MAX_ELEMS)) return RAD_E_SHAPE;
    const ArInst* in = c.in;
    const int* weights = ar8_weights_for(in, c.numel);
    /* Even shards keep the four-rank rule (whole words a rank); weighted ones are uneven anyway. */
    const long words16 = c.numel * in->esize / 16;
    if (!weights && words16 % in->world) return RAD_E_SHAPE;
    long off[RAD_AR_SYM(MAX_RANKS) + 1];
    const long sh_max = RAD_AR_FN(ar_shard_table)(words16, in->world, weights, off);
    if (2 * sh_max * 16 > in->slot_bytes) return RAD_E_SCRATCH;
    /* Pieces only move the handshakes; the regions stay at 0 and sh_max, so scratch is as above. */
    const long long asked = RAD_AR_FN(pgeti_or)(a->p, a->n_p, "pieces", in->pieces);
    if (asked < 0 || asked > RAD_AR_SYM(AR_TS_MAX_PIECES)) return RAD_E_INVAL;
    const long long pieces = ar8_pieces_for(in, c.numel, asked);
    /* Both for measuring a board (r4d_selftest --perfar8), never set by the engine: `timeline` a
     * device buffer of nblocks * R4D_AR_TL_WORDS int64 stamps (r4d.h), `form` a schedule other than
     * lockstep (r4d_ar_shards.h). Lockstep is the serving form: on eight R9700 the ring form takes
     * 2-6% less time for 8 and 16 MiB messages, but at TP8 the split form, which includes the ring
     * order, moves neither prefill nor decode beyond run-to-run noise. */
    const long long timeline = RAD_AR_FN(pgeti_or)(a->p, a->n_p, "timeline", 0);
    const long long form = RAD_AR_FN(pgeti_or)(a->p, a->n_p, "form", RAD_AR_SYM(AR8_FORM_LOCKSTEP));
    if (form < RAD_AR_SYM(AR8_FORM_LOCKSTEP) || form > RAD_AR_SYM(AR8_FORM_SPLIT)) return RAD_E_INVAL;
#if RAD_AR_EXTENDED
    if (ar8_coded(a, in, c.numel, weights) && form == RAD_AR_SYM(AR8_FORM_LOCKSTEP) && !timeline) {
        RAD_AR_CFG_T cfgv;
        RAD_AR_FN(cfg_ar)(a, &cfgv);
        int nb = c.nblocks;
        if (cfgv.nblocks <= 0) {
            const bool ov = RAD_AR_FN(pgeti_or)(a->p, a->n_p, "overlap", 0) > 0;
            const int cap = std::min(in->max_blocks, ov ? 8 : (int)kAr8CodedNbCap);
            nb = nb_for(sh_max, cap);
            if (nb > in->max_blocks) nb = in->max_blocks;
        }
        traffic_twoshot(in, c.numel, weights, kTrCoded, 122, 160);
        RAD_AR_TRY("ar_twoshot_8rank_exact (coded)",
            r4d_ar_twoshot_8rank_exact_coded(in->peer_scratch, in->peer_flags, in->my_scratch,
                                             in->my_flags, in->my_seq, in->slot16, c.inp, c.out,
                                             c.numel, in->rank, (long)(uintptr_t)s, nb,
                                             RAD_AR_SYM(AR_CODED_THREADS), c.drain, c.acq, c.pub,
                                             weights, (long)pieces, ar_chain(a, c.numel)));
        return RAD_OK;
    }
    traffic_twoshot(in, c.numel, weights, kTrTwoShot);
    RAD_AR_TRY("ar_twoshot_8rank_exact",
        r4d_ar_twoshot_8rank_exact_c(in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2],
                                     in->peer_scratch[3], in->peer_scratch[4], in->peer_scratch[5],
                                     in->peer_scratch[6],
                                     in->peer_flags[0], in->peer_flags[1], in->peer_flags[2],
                                     in->peer_flags[3], in->peer_flags[4], in->peer_flags[5],
                                     in->peer_flags[6],
                                     in->my_scratch, in->my_flags, in->my_seq, in->slot16,
                                     c.inp, c.out, c.numel, in->dtype, in->rank,
                                     (long)(uintptr_t)s, c.nblocks, c.nthreads, c.drain, c.acq,
                                     c.pub, weights, (long)pieces, (long)timeline, (long)form,
                                     ar_chain(a, c.numel)));
#else
    RAD_AR_TRY("ar_twoshot_8rank_exact",
        RAD_AR_FN(ar_twoshot_8rank_exact)(in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2],
                                   in->peer_scratch[3], in->peer_scratch[4], in->peer_scratch[5],
                                   in->peer_scratch[6],
                                   in->peer_flags[0], in->peer_flags[1], in->peer_flags[2],
                                   in->peer_flags[3], in->peer_flags[4], in->peer_flags[5],
                                   in->peer_flags[6],
                                   in->my_scratch, in->my_flags, in->my_seq, in->slot16,
                                   c.inp, c.out, c.numel, in->dtype, in->rank,
                                   (long)(uintptr_t)s, c.nblocks, c.nthreads, c.drain, c.acq,
                                   c.pub, weights, (long)pieces, (long)timeline, (long)form));
#endif
    return RAD_OK;
}

/* The tiered-int8 wire. Its slot stride is in bytes, not 16-byte words: the wire is 38 bytes per
 * group of 32.
 *
 * It is the only lossy row at three and four ranks, so a lossy request resolves it at every size.
 * As in r4d_rad_ar_oneshot_2rank_wht6, a message under `min_bytes` (or not whole groups) goes to
 * the exact one-shot. The default floor is the two-rank wire's; blocks declare `min_bytes` from
 * --tp-wire-min-kb, and no four-rank crossover has been measured. In place is safe for the exact
 * two-shot's reason: a thread owns the same 8 elements of a shard in all phases and reads them
 * before writing them, and no peer reads this rank's input. */
/* Three ranks run over the uneven two-shot (r4d_ar_twoshot_Nrank_ti8.hip), so the group count
 * need not divide by three. */
extern "C" int RAD_AR_FN(rad_ar_twoshot_3rank_ti8)(const RadArgs* a, RadStream s) {
    ArCall c;
    int rc = ar_setup(a, &c, 1);
    if (rc != RAD_OK) return rc;
    if (c.in->world != 3) return RAD_E_SHAPE;
    if (c.in->dtype == 2) return RAD_E_DTYPE;

    int group = 0, group_bytes = 0;
    RAD_AR_FN(ar_ti8_dims)(&group, &group_bytes);
    if (group <= 0) return RAD_E_DEVICE;
    const long long floor_b = RAD_AR_FN(pgeti_or)(a->p, a->n_p, "min_bytes", RAD_AR_SYM(AR_WHT6_MIN_BYTES));
    const long n_groups = c.numel / group;
    if ((long long)c.numel * c.in->esize < floor_b || c.numel % group || n_groups < c.in->world)
        return RAD_AR_FN(rad_ar_oneshot_3rank_exact)(a, s);
    /* The slot holds two wire images of the longest shard. */
    const long sg = (n_groups + c.in->world - 1) / c.in->world;
    const long wire = (sg * group_bytes + 15) / 16 * 16;
    if (2 * wire > c.in->slot_bytes) return RAD_E_SCRATCH;
    /* nthreads must be a multiple of the encoder's group width; the entry point throws otherwise. */
    if (c.nthreads % 32) return RAD_E_INVAL;

    const ArInst* in = c.in;
#if RAD_AR_EXTENDED
    traffic_twoshot(c.in, c.numel, nullptr, kTrLossy, 38, 32 * c.in->esize);
#endif
    RAD_AR_TRY("ar_twoshot_3rank_ti8",
        RAD_AR_FN(ar_twoshot_3rank_ti8)(in->peer_scratch[0], in->peer_scratch[1],
                                 in->peer_flags[0], in->peer_flags[1],
                                 in->my_scratch, in->my_flags, in->my_seq, in->slot_bytes,
                                 c.inp, c.out, c.numel, in->dtype, in->rank,
                                 (long)(uintptr_t)s, c.nblocks, c.nthreads, c.drain, c.acq,
                                 c.pub));
    return RAD_OK;
}

extern "C" int RAD_AR_FN(rad_ar_twoshot_4rank_ti8)(const RadArgs* a, RadStream s) {
    ArCall c;
    int rc = ar_setup(a, &c, 1);
    if (rc != RAD_OK) return rc;
    if (c.in->world != 4) return RAD_E_SHAPE;
    if (c.in->dtype == 2) return RAD_E_DTYPE;

    int group = 0, group_bytes = 0;
    RAD_AR_FN(ar_ti8_dims)(&group, &group_bytes);
    if (group <= 0) return RAD_E_DEVICE;
    const long long floor_b = RAD_AR_FN(pgeti_or)(a->p, a->n_p, "min_bytes", RAD_AR_SYM(AR_WHT6_MIN_BYTES));
    if ((long long)c.numel * c.in->esize < floor_b || c.numel % ((long)group * c.in->world))
        return RAD_AR_FN(rad_ar_oneshot_4rank_exact)(a, s);
    /* The slot holds two wire images of one shard, each 16-byte aligned. */
    const long wire = ((c.numel / c.in->world / group) * group_bytes + 15) / 16 * 16;
    if (2 * wire > c.in->slot_bytes) return RAD_E_SCRATCH;
    if (c.nthreads % 32) return RAD_E_INVAL;

    const ArInst* in = c.in;
    /* Released after the second handshake, as in the exact two-shot. */
    const long gate = link_gate(a), early = in->host ? 0L : gate;
#if RAD_AR_EXTENDED
    traffic_twoshot(c.in, c.numel, nullptr, kTrLossy, 38, 32 * c.in->esize);
#endif
    RAD_AR_TRY("ar_twoshot_4rank_ti8",
        RAD_AR_FN(ar_twoshot_4rank_ti8)(in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2],
                                 in->peer_flags[0], in->peer_flags[1], in->peer_flags[2],
                                 in->my_scratch, in->my_flags, in->my_seq, in->slot_bytes,
                                 c.inp, c.out, c.numel, in->dtype, in->rank,
                                 (long)(uintptr_t)s, c.nblocks, c.nthreads, c.drain, c.acq,
                                 c.pub, early, early ? in->gate_ctr : 0L));
    return early ? RAD_LINK_ENDED : RAD_OK;
}

/* ------------------------------------------------------------------ the fused all-reduce + norm */

enum { AL_X = 0, AL_RESID, AL_W, AL_Q, AL_SCALE, AL_OUTBF16, AL_WPOST };

extern "C" int RAD_AR_FN(rad_ar_ln_had_quant_i8)(const RadArgs* a, RadStream s) {
    const ArInst* in = (const ArInst*)(a ? a->instance : nullptr);
    if (!in) return RAD_E_STATE;
    if (in->world != 2) return RAD_E_SHAPE;

    const RadTensor* x  = RAD_AR_FN(opt)(a, AL_X);
    const RadTensor* rs = RAD_AR_FN(opt)(a, AL_RESID);
    const RadTensor* w  = RAD_AR_FN(opt)(a, AL_W);
    const RadTensor* q  = RAD_AR_FN(opt)(a, AL_Q);
    const RadTensor* sc = RAD_AR_FN(opt)(a, AL_SCALE);
    const RadTensor* ob = RAD_AR_FN(opt)(a, AL_OUTBF16);
    if (!x || !w || !q || !sc) return RAD_E_INVAL;
    if (x->rank < 2 || q->rank < 2) return RAD_E_SHAPE;
    /* A workgroup owns whole rows and walks them with vector loads, so nothing may be pitched. */
    if (!RAD_AR_FN(contig)(x) || !RAD_AR_FN(contig)(q) || !RAD_AR_FN(contig)(w) || !RAD_AR_FN(contig)(sc))
        return RAD_E_STRIDE;
    if (rs && !RAD_AR_FN(contig)(rs)) return RAD_E_STRIDE;
    if (ob && !RAD_AR_FN(contig)(ob)) return RAD_E_STRIDE;

    const long long K = x->shape[x->rank - 1];
    long long M = 1;
    for (uint32_t i = 0; i + 1 < x->rank; ++i) M *= x->shape[i];
    if (M < 1 || K < 1) return RAD_E_SHAPE;
    if (M * K > in->max_numel) return RAD_E_SHAPE;

    const long long had  = RAD_AR_FN(geti_or)(a, "group", 0);
    const int       wire = (int)RAD_AR_FN(geti_or)(a, "wire", 0);
    const float     eps  = (float)RAD_AR_FN(getf)(a, "eps", 1e-6);
    const float     wadd = (float)RAD_AR_FN(getf)(a, "wadd", 0.0);

    /* Everything the entry point throws about, checked here. */
    if (K % 16) return RAD_E_SHAPE;
    if (had < 2 || (had & (had - 1))) return RAD_E_INVAL;
    if (had != 128 && had != 256 && had != 512) return RAD_E_SHAPE;
    if (K % had) return RAD_E_SHAPE;
    if (wire != 0 && wire != 6) return RAD_E_INVAL;
    if (wire == 6) {
        int stage_bits = 0, chunk_elems = 0, chunk_bytes = 0, scale_bytes = 0;
        RAD_AR_FN(ar_ln_wire_dims)(&stage_bits, &chunk_elems, &chunk_bytes, &scale_bytes);
        if (chunk_elems <= 0 || K % chunk_elems) return RAD_E_SHAPE;
    }

    RAD_AR_CFG_T cfgv;
    RAD_AR_FN(cfg_ar)(a, &cfgv);
    int nthreads = cfgv.nthreads;
    if (nthreads != 128 && nthreads != 256 && nthreads != 512 && nthreads != 1024)
        return RAD_E_INVAL;
    /* The entry point clamps nblocks to M (a block owns whole rows); clamping here too keeps the
     * shim's count equal to the kernel's. */
    int nblocks = cfgv.nblocks > 0 ? cfgv.nblocks : nb_for(M * K * 2 / 16, in->max_blocks);
    if (nblocks > (int)M) nblocks = (int)M;
#if RAD_AR_EXTENDED
    if (nblocks > in->max_blocks) nblocks = in->max_blocks;   // a tuned count under R4D_AR_MAX_BLOCKS too
#else
    if (nblocks > in->max_blocks) nblocks = in->max_blocks;   // a tuned count under HALO_AR_MAX_BLOCKS too
#endif
    /* LDS floor on the block count. The compressed wire stages every row a block owns, so a count
     * chosen for the push alone can exceed LDS (at K = 5120, more than two rows per block). Raise
     * the count to the kernel's floor; refuse shapes no count within the flag capacity serves.
     * Block count changes no bytes, since every reduction closes over one row. */
    const int nb_min = RAD_AR_FN(ar_ln_blocks_min)((int)M, (int)K, (int)had, nthreads, wire);
    if (nb_min < 1 || nb_min > in->max_blocks) return RAD_E_SHAPE;
    if (nblocks < nb_min) nblocks = nb_min;

#if RAD_AR_EXTENDED
    traffic_uncounted_rank();
#endif
    RAD_AR_TRY_BEGIN
        RAD_AR_FN(ar_ln_had_quant_i8)(in->peer_scratch[0], in->my_scratch, in->peer_flags[0],
                               in->my_flags, in->my_seq, in->slot16,
                               RAD_AR_FN(addr)(x), RAD_AR_FN(addr)(rs), RAD_AR_FN(addr)(w), RAD_AR_FN(addr)(ob),
                               RAD_AR_FN(addr)(q), RAD_AR_FN(addr)(sc),
                               (int)M, (int)K, (int)had, eps, wadd,
                               (long)(uintptr_t)s, nblocks, nthreads, cfgv.drain, cfgv.acq,
#if RAD_AR_EXTENDED
                               wire, in->my_stage);
#else
                               wire);
#endif
    RAD_AR_TRY_END("ar_ln_had_quant_i8")
    return RAD_OK;
}

/* The fp8 counterpart: the int8 shim without the Hadamard rotation.
 *
 * `x` is inout here, unlike the int8 form (which keeps the reduced row in LDS): the reduced row is
 * stored back as the standalone all-reduce does, so other readers of `x` see the unfused pair's
 * bytes. This holds on both wires.
 *
 * `wire` is passed through: 0 for exact bf16, 6 for the rotated 6-bit payload. The architecture
 * chooses it as the standalone `all_reduce` row would (lossy wire allowed, group tiles the message,
 * size above --tp-wire-min-kb), and both ranks decide on the same T. A wire-6 chunk that would
 * straddle a row is refused as a shape. */
/* `hi8`: ar_rmsnorm_had_quant_i8g, the same with had_quant_act_i8g's quantiser on the norm's pass
 * (int8 codes, K whole scale groups of 128 or IQ8R's 256, no post-norm). */
static int rad_ar_rmsnorm_quant(const RadArgs* a, RadStream s, bool hi8) {
#if RAD_AR_EXTENDED
    traffic_uncounted_rank();
#endif
    const ArInst* in = (const ArInst*)(a ? a->instance : nullptr);
    if (!in) return RAD_E_STATE;
    if (in->world != 2) return RAD_E_SHAPE;

    const RadTensor* x  = RAD_AR_FN(opt)(a, AL_X);
    const RadTensor* rs = RAD_AR_FN(opt)(a, AL_RESID);
    const RadTensor* w  = RAD_AR_FN(opt)(a, AL_W);
    const RadTensor* q  = RAD_AR_FN(opt)(a, AL_Q);
    const RadTensor* sc = RAD_AR_FN(opt)(a, AL_SCALE);
    const RadTensor* ob = RAD_AR_FN(opt)(a, AL_OUTBF16);
    /* ar_rmsnorm_quant_fp8's optional post-norm (Gemma 3's sandwich); ar_ln_had_quant_i8 has no
     * seventh operand, and this function serves only the fp8 op and its rotated int8 twin. */
    const RadTensor* wpo = RAD_AR_FN(opt)(a, AL_WPOST);
    if (!x || !w || !q || !sc) return RAD_E_INVAL;
    if (hi8 && q->dtype != RAD_I8) return RAD_E_DTYPE;
    if (hi8 && wpo) return RAD_E_UNSUPPORTED;
    if (!RAD_AR_FN(contig)(w)) return RAD_E_STRIDE;
    if (wpo && (!rs || !RAD_AR_FN(contig)(wpo) || RAD_AR_FN(numel)(wpo) != RAD_AR_FN(numel)(w) || wpo->dtype != w->dtype))
        return RAD_E_SHAPE;

    /* Rank 2 everywhere, as in rmsnorm_quant_fp8: a norm has a gain per channel, so flattening
     * everything after dim 0 into the row would put one gain across several heads. */
    if (x->rank != 2 || q->rank != 2 || sc->rank != 2) return RAD_E_SHAPE;
    if (ob && ob->rank != 2) return RAD_E_SHAPE;
    const long long M = x->shape[0], K = x->shape[1];
    if (M < 1 || K < 1) return RAD_E_SHAPE;
    if (M * K > in->max_numel) return RAD_E_SHAPE;
    /* A row must be whole 16B words, since a block pushes its rows as words. */
    if (K % 8) return RAD_E_SHAPE;

    /* 128, or IQ8R's 256 for the rotated int8 form (ar_rmsnorm_had_quant_iq8r). */
    const long long g0 = RAD_AR_FN(quant_act_fp8_group)();
    const long long grp = RAD_AR_FN(geti_or)(a, "group", g0);
    if (grp != g0 && !(hi8 && grp == RAD_AR_SYM(I8_GROUP_WIDE))) return RAD_E_SHAPE;
    const long long nkb = (K + grp - 1) / grp;
    if (hi8 && K % grp) return RAD_E_SHAPE;
    if (RAD_AR_FN(numel)(w) != K) return RAD_E_SHAPE;
    if (w->dtype != RAD_F32 && w->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (q->shape[0] != M || q->shape[1] != K) return RAD_E_SHAPE;
    if (sc->shape[0] != M || sc->shape[1] != nkb) return RAD_E_SHAPE;
    if (ob && (ob->shape[0] != M || ob->shape[1] != K)) return RAD_E_SHAPE;
    if (rs && (rs->rank != 2 || rs->shape[0] != M || rs->shape[1] != K)) return RAD_E_SHAPE;
    /* x is the message, so it must be tight; other operands may be pitched. */
    const long long xp = RAD_AR_FN(row_pitch)(x), qp = RAD_AR_FN(row_pitch)(q), sp = RAD_AR_FN(row_pitch)(sc);
    const long long yp = ob ? RAD_AR_FN(row_pitch)(ob) : 0, rp = rs ? RAD_AR_FN(row_pitch)(rs) : 0;
    if (xp < 0 || qp < 0 || sp < 0 || yp < 0 || rp < 0) return RAD_E_STRIDE;
    if (xp != K) return RAD_E_STRIDE;

    const float eps  = (float)RAD_AR_FN(getf)(a, "eps", 1e-6);
    const float wadd = (float)RAD_AR_FN(getf)(a, "wadd", 0.0);
    /* Gain dtype comes from the operand, as in rmsnorm_quant_fp8's shim. */
    const int w_f32 = w->dtype == RAD_F32;

    const int wire = (int)RAD_AR_FN(geti_or)(a, "wire", 0);
    if (wire != 0 && wire != 6) return RAD_E_INVAL;
    if (wire == 6) {
        const int ce = RAD_AR_FN(ar_rmsnorm_quant_fp8_chunk_elems)();
#if RAD_AR_EXTENDED
        /* Whole 64-element groups a row; the last 512-element chunk may be partial (padded). */
        if (ce <= 0 || K % 64) return RAD_E_SHAPE;
#else
        if (ce <= 0 || K % ce) return RAD_E_SHAPE;
#endif
        /* This rank's packed-half side buffer exists for every bf16 instance; missing means a
         * broken init. */
        if (!in->locpack) return RAD_E_STATE;
#if !RAD_AR_EXTENDED
        if (wpo) return RAD_E_UNSUPPORTED;   // the post-norm is the exact wire's only
#endif
    }

    RAD_AR_CFG_T cfgv;
    RAD_AR_FN(cfg_ar)(a, &cfgv);
    const int nthreads = 0;
    int nblocks = cfgv.nblocks > 0 ? cfgv.nblocks : (int)M;
    if (nblocks > (int)M) nblocks = (int)M;
    constexpr int kNbCap = 256;
    if (nblocks > kNbCap) nblocks = kNbCap;
    if (nblocks > in->max_blocks) nblocks = in->max_blocks;
    if (nblocks < 1) nblocks = 1;

    const long wcap = ar_window_elems(in);
    if (wcap <= 0) return RAD_E_SHAPE;
    long rows_w = M;
    if (M * K > wcap) { rows_w = wcap / K; if (rows_w < 1) return RAD_E_SHAPE; }
#if RAD_AR_EXTENDED
    const int ce = RAD_AR_FN(ar_rmsnorm_quant_fp8_chunk_elems)();
    const long gate = hi8 ? link_gate(a) : 0L;
    const long early = (hi8 && !in->host) ? gate : 0L;
#endif
    const long loc_scale_off = (in->slot16 >> 1) * 16;
    for (long r0 = 0; r0 < M; r0 += rows_w) {
        const long long mm = M - r0 < rows_w ? M - r0 : rows_w;
#if RAD_AR_EXTENDED
        if (wire == 6) {
            const long long chunks = mm * ((K + ce - 1) / ce), groups = chunks * (ce / 64);
            if (chunks * (ce * 6 / 8) > loc_scale_off || groups * 2 > loc_scale_off ||
                groups * 4 > in->slot_bytes / 16 + 4096)
                return RAD_E_SHAPE;
        }
        const long words16 = (long)(mm * K * 2 / 16);
        const int coded = (hi8 && wire == 0 && (K % 256 == 0))
                              ? (int)ar_coded(a, in, words16)
                              : 0;
        int nbw = nblocks;
        if (hi8 && cfgv.nblocks <= 0) {
            if (coded) {
                /* For n <= 4096 the direct-in-register coded path runs 1 block/WGP across all 32
                 * WGPs (nb = 32, unlocking S = 16 stages within nbw = 512 with zero WGP imbalance).
                 * Wider rows keep the 48-block LDS-batched cap. */
                const int coded_cap = (K <= 4096) ? 32 : RAD_AR_SYM(AR_CODED_NB_CAP);
                const int nbc = nb_for(words16, coded_cap);
                nbw = nbc < (int)mm ? nbc : (int)mm;
            } else if (wire == 0 && !in->host && mm <= 64 &&
                       (K <= 1024 || (K <= 4096 && (K % 256) == 0))) {
                /* Cap chained wide-row decode grids at 16 blocks so nb * (K / 256) stays within
                 * the AQL unbarred occupancy budget through M = 64 while keeping <= 4 rows/block
                 * in registers. */
                const int ch_dec = RAD_AR_FN(geti_or)(a, "chain", 0) != 0 ? 1 : 0;
                const int nb_dec_cap = (ch_dec && mm <= 32 && K > 2048) ? 16 : 32;
                nbw = (mm <= nb_dec_cap) ? (int)mm : nb_dec_cap;
            } else {
                const int nbp = nb_for(words16, in->nb_cap);
                nbw = nbp < (int)mm ? nbp : (int)mm;
            }
            /* Overlapped prefill runs on lane 1 with <= 12 KiB LDS/block; 16 blocks keep the
             * n=768 latent AR inside the ~790 us shared-expert window while preserving lane-0
             * GEMM occupancy. */
            if (RAD_AR_FN(geti_or)(a, "overlap", 0) != 0 && cfgv.nblocks <= 0 && mm > 64 && nbw > 16)
                nbw = 16;
            if (nbw > in->max_blocks) nbw = in->max_blocks;
            if (nbw < 1) nbw = 1;
        } else {
            if (nbw > (int)mm) nbw = (int)mm;
        }
        const long ew = (r0 + mm < M) ? 0L : early;
#else
        int nbw = nblocks;
        if (nbw > (int)mm) nbw = (int)mm;
#endif
        const int e = hi8
            ? RAD_AR_FN(ar_rmsnorm_had_quant_i8g)(
                  in->peer_scratch[0], in->my_scratch,
                  in->peer_flags[0], in->my_flags, in->my_seq,
                  in->slot16,
                  RAD_AR_FN(addr)(x) + r0 * K * rad_dtype_bytes(x->dtype, 1),
                  rs ? RAD_AR_FN(addr)(rs) + r0 * rp * rad_dtype_bytes(rs->dtype, 1) : 0L,
                  RAD_AR_FN(addr)(w),
                  ob ? RAD_AR_FN(addr)(ob) + r0 * yp * rad_dtype_bytes(ob->dtype, 1) : 0L,
                  RAD_AR_FN(addr)(q) + r0 * qp, RAD_AR_FN(addr)(sc) + r0 * sp * 4, (int)mm, (int)K,
                  eps, wadd, w_f32, (int)rp, (int)yp, (int)qp, (int)sp,
                  (long)(uintptr_t)s, nbw, nthreads, cfgv.drain, cfgv.acq, wire,
#if RAD_AR_EXTENDED
                  in->locpack, loc_scale_off, in->my_stage, (int)grp,
                  (RAD_AR_FN(geti_or)(a, "chain", 0) != 0 && mm <= 64) ? 1 : 0,
                  ew, ew ? in->gate_ctr : 0L, coded)
#else
                  in->locpack, loc_scale_off, (int)grp)
#endif
            : RAD_AR_FN(ar_rmsnorm_quant_fp8)(
                  in->peer_scratch[0], in->my_scratch,
                  in->peer_flags[0], in->my_flags, in->my_seq,
                  in->slot16,
                  RAD_AR_FN(addr)(x) + r0 * K * rad_dtype_bytes(x->dtype, 1),
                  rs ? RAD_AR_FN(addr)(rs) + r0 * rp * rad_dtype_bytes(rs->dtype, 1) : 0L,
                  RAD_AR_FN(addr)(w),
                  ob ? RAD_AR_FN(addr)(ob) + r0 * yp * rad_dtype_bytes(ob->dtype, 1) : 0L,
                  RAD_AR_FN(addr)(q) + r0 * qp, RAD_AR_FN(addr)(sc) + r0 * sp * 4, (int)mm, (int)K,
                  eps, wadd, w_f32, (int)rp, (int)yp, (int)qp, (int)sp,
                  (long)(uintptr_t)s, nbw, nthreads, cfgv.drain, cfgv.acq, wire,
#if RAD_AR_EXTENDED
                  in->locpack, loc_scale_off, wpo ? RAD_AR_FN(addr)(wpo) : 0, in->my_stage);
#else
                  in->locpack, loc_scale_off, wpo ? RAD_AR_FN(addr)(wpo) : 0);
#endif
        if (e != 0) return RAD_E_SHAPE;
    }
#if RAD_AR_EXTENDED
    return early ? RAD_LINK_ENDED : RAD_OK;
#else
    return RAD_OK;
#endif
}

extern "C" int RAD_AR_FN(rad_ar_rmsnorm_quant_fp8)(const RadArgs* a, RadStream s) {
    return rad_ar_rmsnorm_quant(a, s, false);
}

extern "C" int RAD_AR_FN(rad_ar_rmsnorm_had_quant_i8g)(const RadArgs* a, RadStream s) {
    return rad_ar_rmsnorm_quant(a, s, true);
#if RAD_AR_EXTENDED
}

/* Four-rank exact one-shot all-reduce + RMS norm + 128-wide Hadamard + IQ8R (256-group) int8
 * quantisation on the wide transport (r4d_fused_quant.hip's ar_rmsnorm_had_quant_i8g_wide_kernel). */
extern "C" int RAD_AR_FN(rad_ar_rmsnorm_had_quant_i8g_4rank)(const RadArgs* a, RadStream s) {
    traffic_uncounted_rank();
    const ArInst* in = (const ArInst*)(a ? a->instance : nullptr);
    if (!in) return RAD_E_STATE;
    if (in->world != 4) return RAD_E_SHAPE;
    if (in->dtype != 0) return RAD_E_DTYPE;

    const RadTensor* x  = RAD_AR_FN(opt)(a, AL_X);
    const RadTensor* rs = RAD_AR_FN(opt)(a, AL_RESID);
    const RadTensor* w  = RAD_AR_FN(opt)(a, AL_W);
    const RadTensor* q  = RAD_AR_FN(opt)(a, AL_Q);
    const RadTensor* sc = RAD_AR_FN(opt)(a, AL_SCALE);
    const RadTensor* ob = RAD_AR_FN(opt)(a, AL_OUTBF16);
    const RadTensor* wpo = RAD_AR_FN(opt)(a, AL_WPOST);
    if (!x || !w || !q || !sc) return RAD_E_INVAL;
    if (q->dtype != RAD_I8) return RAD_E_DTYPE;
    if (wpo) return RAD_E_UNSUPPORTED;
    if (!RAD_AR_FN(contig)(w)) return RAD_E_STRIDE;
    if (x->rank != 2 || q->rank != 2 || sc->rank != 2) return RAD_E_SHAPE;
    if (ob && ob->rank != 2) return RAD_E_SHAPE;
    const long long M = x->shape[0], K = x->shape[1];
    if (M < 1 || K < 1 || M * K > in->max_numel) return RAD_E_SHAPE;
    const long long grp = RAD_AR_FN(geti_or)(a, "group", RAD_AR_SYM(I8_GROUP_WIDE));
    if (grp != RAD_AR_SYM(I8_GROUP_WIDE) || K % grp) return RAD_E_SHAPE;
    const long long nkb = K / grp;
    if (RAD_AR_FN(numel)(w) != K) return RAD_E_SHAPE;
    if (w->dtype != RAD_F32 && w->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (q->shape[0] != M || q->shape[1] != K) return RAD_E_SHAPE;
    if (sc->shape[0] != M || sc->shape[1] != nkb) return RAD_E_SHAPE;
    if (ob && (ob->shape[0] != M || ob->shape[1] != K)) return RAD_E_SHAPE;
    if (rs && (rs->rank != 2 || rs->shape[0] != M || rs->shape[1] != K)) return RAD_E_SHAPE;
    const long long xp = RAD_AR_FN(row_pitch)(x), qp = RAD_AR_FN(row_pitch)(q),
                    sp = RAD_AR_FN(row_pitch)(sc);
    const long long yp = ob ? RAD_AR_FN(row_pitch)(ob) : 0, rp = rs ? RAD_AR_FN(row_pitch)(rs) : 0;
    if (xp < 0 || qp < 0 || sp < 0 || yp < 0 || rp < 0) return RAD_E_STRIDE;
    if (xp != K) return RAD_E_STRIDE;

    if ((int)RAD_AR_FN(geti_or)(a, "wire", 0) != 0) return RAD_E_INVAL;
    const float eps  = (float)RAD_AR_FN(getf)(a, "eps", 1e-6);
    const float wadd = (float)RAD_AR_FN(getf)(a, "wadd", 0.0);
    const int w_f32  = w->dtype == RAD_F32;

    RAD_AR_CFG_T cfgv;
    RAD_AR_FN(cfg_ar)(a, &cfgv);
    int nblocks = cfgv.nblocks > 0 ? cfgv.nblocks : (int)M;
    if (cfgv.nblocks <= 0 && nblocks > 8) nblocks = 8;
    if (nblocks > in->max_blocks) nblocks = in->max_blocks;
    if (nblocks < 1) nblocks = 1;

    const long gate = link_gate(a), early = in->host ? 0L : gate;
    const long wcap = in->window;
    if (wcap <= 0) return RAD_E_SHAPE;
    long rows_w = M;
    if (M * K > wcap) { rows_w = wcap / K; if (rows_w < 1) return RAD_E_SHAPE; }
    for (long r0 = 0; r0 < M; r0 += rows_w) {
        const long long mm = M - r0 < rows_w ? M - r0 : rows_w;
        int nbw = nblocks;
        if (nbw > (int)mm) nbw = (int)mm;
        if (nbw < 1) nbw = 1;
        const long ew = (r0 + mm < M) ? 0L : early;
        const int e = RAD_AR_FN(ar_rmsnorm_had_quant_i8g_4rank)(
            in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2],
            in->peer_flags[0], in->peer_flags[1], in->peer_flags[2],
            in->my_scratch, in->my_flags, in->my_seq, in->slot16,
            RAD_AR_FN(addr)(x) + r0 * K * 2,
            rs ? RAD_AR_FN(addr)(rs) + r0 * rp * rad_dtype_bytes(rs->dtype, 1) : 0L,
            RAD_AR_FN(addr)(w),
            ob ? RAD_AR_FN(addr)(ob) + r0 * yp * rad_dtype_bytes(ob->dtype, 1) : 0L,
            RAD_AR_FN(addr)(q) + r0 * qp, RAD_AR_FN(addr)(sc) + r0 * sp * 4,
            (int)mm, (int)K, eps, wadd, w_f32, (int)rp, (int)yp, (int)qp, (int)sp,
            (int)in->rank, (long)(uintptr_t)s, nbw, cfgv.drain, cfgv.acq, cfgv.pub, ew,
            ew ? in->gate_ctr : 0L, (int)grp,
            (RAD_AR_FN(geti_or)(a, "chain", 0) != 0 && mm <= 64) ? 1 : 0);
        if (e != 0) return RAD_E_SHAPE;
        if (ew) return RAD_LINK_ENDED;
    }
    return RAD_OK;
}

/* Two-rank exact sandwich + IQ8R (256-group) rotated int8 quantisation with distinct post_eps. */
extern "C" int RAD_AR_FN(rad_ar_rmsnorm_post_had_quant_i8g_2rank)(const RadArgs* a, RadStream s) {
    traffic_uncounted_rank();
    const ArInst* in = (const ArInst*)(a ? a->instance : nullptr);
    if (!in) return RAD_E_STATE;
    if (in->world != 2) return RAD_E_SHAPE;

    const RadTensor* x   = RAD_AR_FN(opt)(a, AL_X);
    const RadTensor* rs  = RAD_AR_FN(opt)(a, AL_RESID);
    const RadTensor* w   = RAD_AR_FN(opt)(a, AL_W);
    const RadTensor* q   = RAD_AR_FN(opt)(a, AL_Q);
    const RadTensor* sc  = RAD_AR_FN(opt)(a, AL_SCALE);
    const RadTensor* ob  = RAD_AR_FN(opt)(a, AL_OUTBF16);
    const RadTensor* wpo = RAD_AR_FN(opt)(a, AL_WPOST);
    if (!x || !rs || !w || !wpo || !q || !sc) return RAD_E_INVAL;
    if (q->dtype != RAD_I8) return RAD_E_DTYPE;
    if (w->dtype != RAD_F32 && w->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (wpo->dtype != w->dtype) return RAD_E_SHAPE;
    if (!RAD_AR_FN(contig)(w) || !RAD_AR_FN(contig)(wpo)) return RAD_E_STRIDE;
    if (x->rank != 2 || rs->rank != 2 || q->rank != 2 || sc->rank != 2) return RAD_E_SHAPE;
    if (ob && ob->rank != 2) return RAD_E_SHAPE;
    const long long M = x->shape[0], K = x->shape[1];
    if (M < 1 || K < 1 || M * K > in->max_numel) return RAD_E_SHAPE;
    const long long grp = RAD_AR_FN(geti_or)(a, "group", RAD_AR_SYM(I8_GROUP_WIDE));
    if (grp != RAD_AR_SYM(I8_GROUP_WIDE) || K % grp || K > 28672) return RAD_E_SHAPE;
    const long long nkb = K / grp;
    if (RAD_AR_FN(numel)(w) != K || RAD_AR_FN(numel)(wpo) != K) return RAD_E_SHAPE;
    if (rs->shape[0] != M || rs->shape[1] != K) return RAD_E_SHAPE;
    if (q->shape[0] != M || q->shape[1] != K) return RAD_E_SHAPE;
    if (sc->shape[0] != M || sc->shape[1] != nkb) return RAD_E_SHAPE;
    if (ob && (ob->shape[0] != M || ob->shape[1] != K)) return RAD_E_SHAPE;
    const long long xp = RAD_AR_FN(row_pitch)(x), qp = RAD_AR_FN(row_pitch)(q),
                    sp = RAD_AR_FN(row_pitch)(sc), rp = RAD_AR_FN(row_pitch)(rs);
    const long long yp = ob ? RAD_AR_FN(row_pitch)(ob) : 0;
    if (xp < 0 || qp < 0 || sp < 0 || yp < 0 || rp < 0) return RAD_E_STRIDE;
    if (xp != K) return RAD_E_STRIDE;
    if ((int)RAD_AR_FN(geti_or)(a, "wire", 0) != 0) return RAD_E_INVAL;
    if ((int)RAD_AR_FN(geti_or)(a, "sp", 0) != 0) return RAD_E_INVAL;

    const float eps      = (float)RAD_AR_FN(getf)(a, "eps", 1e-6);
    const float post_eps = (float)RAD_AR_FN(getf)(a, "post_eps", 1e-6);
    const float wadd     = (float)RAD_AR_FN(getf)(a, "wadd", 0.0);
    const int w_f32      = w->dtype == RAD_F32;

    RAD_AR_CFG_T cfgv;
    RAD_AR_FN(cfg_ar)(a, &cfgv);
    constexpr int kNbCap = 256;
    int nblocks = cfgv.nblocks > 0 ? cfgv.nblocks : (int)M;
    if (nblocks > (int)M) nblocks = (int)M;
    if (nblocks > kNbCap) nblocks = kNbCap;
    if (nblocks > in->max_blocks) nblocks = in->max_blocks;
    if (nblocks < 1) nblocks = 1;

    const long wcap = ar_window_elems(in);
    if (wcap <= 0) return RAD_E_SHAPE;
    long rows_w = M;
    if (M * K > wcap) { rows_w = wcap / K; if (rows_w < 1) return RAD_E_SHAPE; }
    for (long r0 = 0; r0 < M; r0 += rows_w) {
        const long long mm = M - r0 < rows_w ? M - r0 : rows_w;
        int nbw = nblocks;
        if (nbw > (int)mm) nbw = (int)mm;
        const int e = RAD_AR_FN(ar_rmsnorm_post_had_quant_i8g_2rank)(
            in->peer_scratch[0], in->my_scratch,
            in->peer_flags[0], in->my_flags, in->my_seq, in->slot16,
            RAD_AR_FN(addr)(x) + r0 * K * 2,
            RAD_AR_FN(addr)(rs) + r0 * rp * 2,
            RAD_AR_FN(addr)(w), RAD_AR_FN(addr)(wpo),
            ob ? RAD_AR_FN(addr)(ob) + r0 * yp * 2 : 0L,
            RAD_AR_FN(addr)(q) + r0 * qp,
            RAD_AR_FN(addr)(sc) + r0 * sp * 4,
            (int)mm, (int)K, eps, post_eps, wadd, w_f32,
            (int)rp, (int)yp, (int)qp, (int)sp,
            (long)(uintptr_t)s, nbw, 0, cfgv.drain, cfgv.acq, in->my_stage, (int)grp,
            (RAD_AR_FN(geti_or)(a, "chain", 0) != 0 && mm <= 64) ? 1 : 0);
        if (e != 0) return RAD_E_SHAPE;
    }
    return RAD_OK;
}

/* Four-rank exact sandwich + IQ8R (256-group) rotated int8 quantisation with distinct post_eps.
 * Supports one-shot wide (1..4 rows / tail=0), two-shot tail (5..32 rows, tail=1), and split
 * (`sp` 1/2, no bf16 output y). */
extern "C" int RAD_AR_FN(rad_ar_rmsnorm_post_had_quant_i8g_4rank)(const RadArgs* a, RadStream s) {
    traffic_uncounted_rank();
    const ArInst* in = (const ArInst*)(a ? a->instance : nullptr);
    if (!in) return RAD_E_STATE;
    if (in->world != 4) return RAD_E_SHAPE;
    if (in->dtype != 0) return RAD_E_DTYPE;

    const RadTensor* x   = RAD_AR_FN(opt)(a, AL_X);
    const RadTensor* rs  = RAD_AR_FN(opt)(a, AL_RESID);
    const RadTensor* w   = RAD_AR_FN(opt)(a, AL_W);
    const RadTensor* q   = RAD_AR_FN(opt)(a, AL_Q);
    const RadTensor* sc  = RAD_AR_FN(opt)(a, AL_SCALE);
    const RadTensor* ob  = RAD_AR_FN(opt)(a, AL_OUTBF16);
    const RadTensor* wpo = RAD_AR_FN(opt)(a, AL_WPOST);
    if (!x || !rs || !w || !wpo || !q || !sc) return RAD_E_INVAL;
    if (q->dtype != RAD_I8) return RAD_E_DTYPE;
    if (w->dtype != RAD_F32 && w->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (wpo->dtype != w->dtype) return RAD_E_SHAPE;
    if (!RAD_AR_FN(contig)(w) || !RAD_AR_FN(contig)(wpo)) return RAD_E_STRIDE;
    if (x->rank != 2 || rs->rank != 2 || q->rank != 2 || sc->rank != 2) return RAD_E_SHAPE;
    if (ob && ob->rank != 2) return RAD_E_SHAPE;
    const long long M = x->shape[0], K = x->shape[1];
    if (M < 1 || K < 1 || M * K > in->max_numel) return RAD_E_SHAPE;
    const long long grp = RAD_AR_FN(geti_or)(a, "group", RAD_AR_SYM(I8_GROUP_WIDE));
    if (grp != RAD_AR_SYM(I8_GROUP_WIDE) || K % grp || K > 28672) return RAD_E_SHAPE;
    const long long nkb = K / grp;
    if (RAD_AR_FN(numel)(w) != K || RAD_AR_FN(numel)(wpo) != K) return RAD_E_SHAPE;
    if (rs->shape[0] != M || rs->shape[1] != K) return RAD_E_SHAPE;
    if (q->shape[0] != M || q->shape[1] != K) return RAD_E_SHAPE;
    if (sc->shape[0] != M || sc->shape[1] != nkb) return RAD_E_SHAPE;
    if (ob && (ob->shape[0] != M || ob->shape[1] != K)) return RAD_E_SHAPE;
    const long long xp = RAD_AR_FN(row_pitch)(x), qp = RAD_AR_FN(row_pitch)(q),
                    sp_ld = RAD_AR_FN(row_pitch)(sc), rp = RAD_AR_FN(row_pitch)(rs);
    const long long yp = ob ? RAD_AR_FN(row_pitch)(ob) : 0;
    if (xp < 0 || qp < 0 || sp_ld < 0 || yp < 0 || rp < 0) return RAD_E_STRIDE;
    if (xp != K) return RAD_E_STRIDE;
    if ((int)RAD_AR_FN(geti_or)(a, "wire", 0) != 0) return RAD_E_INVAL;
    const long long sp = RAD_AR_FN(geti_or)(a, "sp", 0);
    if (sp < 0 || sp > 2) return RAD_E_INVAL;

    const float eps      = (float)RAD_AR_FN(getf)(a, "eps", 1e-6);
    const float post_eps = (float)RAD_AR_FN(getf)(a, "post_eps", 1e-6);
    const float wadd     = (float)RAD_AR_FN(getf)(a, "wadd", 0.0);
    const int w_f32      = w->dtype == RAD_F32;

    RAD_AR_CFG_T cfgv;
    RAD_AR_FN(cfg_ar)(a, &cfgv);
    int nblocks = cfgv.nblocks > 0 ? cfgv.nblocks : (int)M;
    if (cfgv.nblocks <= 0 && nblocks > 8) nblocks = 8;
    if (nblocks > in->max_blocks) nblocks = in->max_blocks;
    if (nblocks < 1) nblocks = 1;

    const bool want_tail = RAD_AR_FN(cfg_ar_tail)(a) && !in->host;
    const long tail_ctr = in->tail_ctr;
    const long gate = link_gate(a), early = in->host ? 0L : gate;
    const long wcap = in->window;
    if (wcap <= 0) return RAD_E_SHAPE;
    long rows_w = M;
    if (M * K > wcap) { rows_w = wcap / K; if (rows_w < 1) return RAD_E_SHAPE; }
    for (long r0 = 0; r0 < M; r0 += rows_w) {
        const long long mm = M - r0 < rows_w ? M - r0 : rows_w;
        int nbw = nblocks;
        if (nbw > (int)mm) nbw = (int)mm;
        if (nbw < 1) nbw = 1;
        int tnbw = 0;
        if (want_tail && mm >= 5) {
            const long words16 = (long)mm * K / 8;
            tnbw = nb_for_shard(words16 / in->world, in->nb_cap > 24 ? 24 : in->nb_cap);
            if (tnbw > in->max_blocks) tnbw = in->max_blocks;
        }
        const long ew = (r0 + mm < M) ? 0L : early;
        const int e = RAD_AR_FN(ar_rmsnorm_post_had_quant_i8g_4rank)(
            in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2],
            in->peer_flags[0], in->peer_flags[1], in->peer_flags[2],
            in->my_scratch, in->my_flags, in->my_seq, in->slot16,
            RAD_AR_FN(addr)(x) + r0 * K * 2,
            RAD_AR_FN(addr)(rs) + r0 * rp * 2,
            RAD_AR_FN(addr)(w), RAD_AR_FN(addr)(wpo),
            ob ? RAD_AR_FN(addr)(ob) + r0 * yp * 2 : 0L,
            RAD_AR_FN(addr)(q) + r0 * qp,
            RAD_AR_FN(addr)(sc) + r0 * sp_ld * 4,
            (int)mm, (int)K, eps, post_eps, wadd, w_f32,
            (int)rp, (int)yp, (int)qp, (int)sp_ld,
            (int)in->rank, (long)(uintptr_t)s, nbw, cfgv.drain, cfgv.acq, cfgv.pub, ew,
            ew ? in->gate_ctr : 0L, tail_ctr, tnbw, (int)grp,
            (RAD_AR_FN(geti_or)(a, "chain", 0) != 0 && mm <= 64) ? 1 : 0,
            in->host ? 0 : (int)sp);
        if (e != 0) return RAD_E_SHAPE;
        if (ew) return RAD_LINK_ENDED;
    }
    return RAD_OK;
}

/* ar_rmsnorm: ar_rmsnorm_quant_fp8 without the quantiser, for a block whose linears read the bf16
 * norm output (arch/common's bf16 blocks). Its operands are that op's minus `q` and `scale`, with
 * `y` required; the exact wire only. The checks, the block count and the norm's width are
 * rad_ar_rmsnorm_quant's, for the same reasons. */
enum { AN_X = 0, AN_RESID, AN_W, AN_Y };

extern "C" int RAD_AR_FN(rad_ar_rmsnorm)(const RadArgs* a, RadStream s) {
    const ArInst* in = (const ArInst*)(a ? a->instance : nullptr);
    if (!in) return RAD_E_STATE;
    if (in->world != 2) return RAD_E_SHAPE;

    const RadTensor* x  = RAD_AR_FN(opt)(a, AN_X);
    const RadTensor* rs = RAD_AR_FN(opt)(a, AN_RESID);
    const RadTensor* w  = RAD_AR_FN(opt)(a, AN_W);
    const RadTensor* y  = RAD_AR_FN(opt)(a, AN_Y);
    if (!x || !w || !y) return RAD_E_INVAL;
    if (!RAD_AR_FN(contig)(w)) return RAD_E_STRIDE;
    if (x->rank != 2 || y->rank != 2) return RAD_E_SHAPE;
    const long long M = x->shape[0], K = x->shape[1];
    if (M < 1 || K < 1) return RAD_E_SHAPE;
    if (M * K > in->max_numel) return RAD_E_SHAPE;
    if (K % 8) return RAD_E_SHAPE;
    if (RAD_AR_FN(numel)(w) != K) return RAD_E_SHAPE;
    if (w->dtype != RAD_F32 && w->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (y->shape[0] != M || y->shape[1] != K) return RAD_E_SHAPE;
    if (rs && (rs->rank != 2 || rs->shape[0] != M || rs->shape[1] != K)) return RAD_E_SHAPE;
    const long long xp = RAD_AR_FN(row_pitch)(x), yp = RAD_AR_FN(row_pitch)(y);
    const long long rp = rs ? RAD_AR_FN(row_pitch)(rs) : 0;
    if (xp < 0 || yp < 0 || rp < 0) return RAD_E_STRIDE;
    if (xp != K) return RAD_E_STRIDE;
    if (RAD_AR_FN(geti_or)(a, "wire", 0) != 0) return RAD_E_UNSUPPORTED;

    RAD_AR_CFG_T cfgv;
    RAD_AR_FN(cfg_ar)(a, &cfgv);
    int nblocks = cfgv.nblocks > 0 ? cfgv.nblocks : (int)M;
    if (nblocks > (int)M) nblocks = (int)M;
#if RAD_AR_EXTENDED
    if (cfgv.nblocks <= 0 && !in->host && M <= 64) {
        const int ch_dec = RAD_AR_FN(geti_or)(a, "chain", 0) != 0 ? 1 : 0;
        const int nb_dec_cap = (ch_dec && M <= 32 && K > 2048 && K <= 4096 && (K % 256) == 0) ? 16 : 32;
        if (nblocks > nb_dec_cap && (K <= 1024 || (K <= 4096 && (K % 256) == 0)))
            nblocks = nb_dec_cap;
    }
#endif
    constexpr int kNbCap = 256;
    if (nblocks > kNbCap) nblocks = kNbCap;
    if (nblocks > in->max_blocks) nblocks = in->max_blocks;
    if (nblocks < 1) nblocks = 1;

    const int e = RAD_AR_FN(ar_rmsnorm_bf16)(
        in->peer_scratch[0], in->my_scratch, in->peer_flags[0], in->my_flags, in->my_seq,
        in->slot16, RAD_AR_FN(addr)(x), rs ? RAD_AR_FN(addr)(rs) : 0, RAD_AR_FN(addr)(w), RAD_AR_FN(addr)(y), (int)M, (int)K,
        (float)RAD_AR_FN(getf)(a, "eps", 1e-6), (float)RAD_AR_FN(getf)(a, "wadd", 0.0), w->dtype == RAD_F32,
        (int)rp, (int)yp, (long)(uintptr_t)s, nblocks, 0, cfgv.drain, cfgv.acq, in->my_stage,
        (RAD_AR_FN(geti_or)(a, "chain", 0) != 0 && M <= 64) ? 1 : 0);
    return e == 0 ? RAD_OK : RAD_E_SHAPE;
#endif
}

/* The all-reduce and the sandwich-norm junction after it, int8 out: exact `all_reduce` of `x`, then
 * `rmsnorm_quant_i8` (post-norm of the reduced x, residual add, scalar, norm and the per-row int8
 * quantiser the w4a8 skinny GEMM reads). Operands are rmsnorm_quant_i8's with `x` inout, since the
 * reduced sum lands back in it. Exact wire only; a lossy deployment keeps the standalone
 * all-reduce. Width and block count as in ar_rmsnorm_quant_fp8. */
enum { AQ8_X = 0, AQ8_RES, AQ8_W, AQ8_Q, AQ8_S, AQ8_Y, AQ8_WP, AQ8_SC };

/* The operands and their rules, the same at every width. `grp`: quant_act_i8g's grid
 * (ar_rmsnorm_quant_i8g), a scale per (row, 128 columns) and K in whole groups. */
struct ArQ8Args {
    const RadTensor *x = nullptr, *rs = nullptr, *w = nullptr, *q = nullptr, *sc = nullptr;
    const RadTensor *ob = nullptr, *wp = nullptr, *sl = nullptr;
    long long M = 0, K = 0, yp = 0, rp = 0;
    long long skb = 1;   /* scales a row: one, or K/128 at quant_act_i8g's grid */
};

static int ar_q8_args(const RadArgs* a, const ArInst* in, ArQ8Args* o, bool grp = false) {
    const RadTensor* x  = o->x  = RAD_AR_FN(opt)(a, AQ8_X);
    const RadTensor* rs = o->rs = RAD_AR_FN(opt)(a, AQ8_RES);
    const RadTensor* w  = o->w  = RAD_AR_FN(opt)(a, AQ8_W);
    const RadTensor* q  = o->q  = RAD_AR_FN(opt)(a, AQ8_Q);
    const RadTensor* sc = o->sc = RAD_AR_FN(opt)(a, AQ8_S);
    const RadTensor* ob = o->ob = RAD_AR_FN(opt)(a, AQ8_Y);
    const RadTensor* wp = o->wp = RAD_AR_FN(opt)(a, AQ8_WP);
    const RadTensor* sl = o->sl = RAD_AR_FN(opt)(a, AQ8_SC);
    if (!x || !w || !q || !sc) return RAD_E_INVAL;
    if ((wp || sl) && !rs) return RAD_E_INVAL;
    if (!RAD_AR_FN(contig)(w) || (wp && !RAD_AR_FN(contig)(wp))) return RAD_E_STRIDE;
    if (x->dtype != RAD_BF16 || q->dtype != RAD_I8 || sc->dtype != RAD_F32) return RAD_E_DTYPE;
    long long M = 0, K = 0;
    if (RAD_AR_FN(rows_of)(x, &M, &K) != RAD_OK) return RAD_E_SHAPE;
    if (M * K > in->max_numel) return RAD_E_SHAPE;
    if (K % 16 || (grp && K % 128)) return RAD_E_SHAPE;
    if (RAD_AR_FN(numel)(w) != K || (w->dtype != RAD_F32 && w->dtype != RAD_BF16)) return RAD_E_DTYPE;
    if (wp && (RAD_AR_FN(numel)(wp) != K || wp->dtype != w->dtype)) return RAD_E_SHAPE;
    if (sl && (RAD_AR_FN(numel)(sl) != 1 || (sl->dtype != RAD_F32 && sl->dtype != RAD_BF16))) return RAD_E_SHAPE;
    if (RAD_AR_FN(numel)(q) != M * K || !RAD_AR_FN(contig)(q)) return RAD_E_SHAPE;
    if (RAD_AR_FN(numel)(sc) != M * (grp ? K / 128 : 1) || !RAD_AR_FN(contig)(sc)) return RAD_E_SHAPE;
    if (ob && RAD_AR_FN(numel)(ob) != M * K) return RAD_E_SHAPE;
    if (rs && RAD_AR_FN(numel)(rs) != M * K) return RAD_E_SHAPE;
    const long long xp = RAD_AR_FN(row_pitch)(x), yp = ob ? RAD_AR_FN(row_pitch)(ob) : 0, rp = rs ? RAD_AR_FN(row_pitch)(rs) : 0;
    if (xp != K || yp < 0 || rp < 0) return RAD_E_STRIDE;   /* x is the message: tight */
    if (RAD_AR_FN(geti_or)(a, "wire", 0) != 0) return RAD_E_INVAL;
    o->M = M; o->K = K; o->yp = yp; o->rp = rp;
    o->skb = grp ? K / 128 : 1;
    return RAD_OK;
}

static int rad_ar_rmsnorm_quant_i8(const RadArgs* a, RadStream s, bool grp) {
#if RAD_AR_EXTENDED
    traffic_uncounted_rank();
#endif
    const ArInst* in = (const ArInst*)(a ? a->instance : nullptr);
    if (!in) return RAD_E_STATE;
    if (in->world != 2) return RAD_E_SHAPE;
    ArQ8Args v;
    const int arc = ar_q8_args(a, in, &v, grp);
    if (arc != RAD_OK) return arc;
    const long long M = v.M, K = v.K;

    RAD_AR_CFG_T cfgv;
    RAD_AR_FN(cfg_ar)(a, &cfgv);
    const long wcap = ar_window_elems(in);
    if (wcap <= 0) return RAD_E_SHAPE;
    long rows_w = M;
    if (M * K > wcap) { rows_w = wcap / K; if (rows_w < 1) return RAD_E_SHAPE; }
    for (long r0 = 0; r0 < M; r0 += rows_w) {
        const long long mm = M - r0 < rows_w ? M - r0 : rows_w;
        int nblocks = cfgv.nblocks > 0 ? cfgv.nblocks : (int)mm;
        if (nblocks > (int)mm) nblocks = (int)mm;
        if (nblocks > 256) nblocks = 256;
        if (nblocks > in->max_blocks) nblocks = in->max_blocks;
        if (nblocks < 1) nblocks = 1;
        const int e = RAD_AR_FN(ar_rmsnorm_quant_i8)(
            in->peer_scratch[0], in->my_scratch, in->peer_flags[0], in->my_flags, in->my_seq,
            in->slot16,
            RAD_AR_FN(addr)(v.x) + r0 * K * 2,
            v.rs ? RAD_AR_FN(addr)(v.rs) + r0 * v.rp * rad_dtype_bytes(v.rs->dtype, 1) : 0L,
            RAD_AR_FN(addr)(v.w), RAD_AR_FN(addr)(v.wp), RAD_AR_FN(addr)(v.sl),
            v.sl ? (v.sl->dtype == RAD_F32) : 0,
            v.ob ? RAD_AR_FN(addr)(v.ob) + r0 * v.yp * rad_dtype_bytes(v.ob->dtype, 1) : 0L,
            RAD_AR_FN(addr)(v.q) + r0 * K, RAD_AR_FN(addr)(v.sc) + r0 * v.skb * 4, (int)mm,
            (int)K, (float)RAD_AR_FN(getf)(a, "eps", 1e-6), (float)RAD_AR_FN(getf)(a, "wadd", 0.0),
            v.w->dtype == RAD_F32, (int)v.rp, (int)v.yp, (long)(uintptr_t)s, nblocks, cfgv.drain,
#if RAD_AR_EXTENDED
            cfgv.acq, grp ? 1 : 0, in->my_stage,
            (RAD_AR_FN(geti_or)(a, "chain", 0) != 0 && mm <= 64) ? 1 : 0);
#else
            cfgv.acq, grp ? 1 : 0);
#endif
        if (e != 0) return RAD_E_SHAPE;
    }
    return RAD_OK;
}

extern "C" int RAD_AR_FN(rad_ar_rmsnorm_quant_i8)(const RadArgs* a, RadStream s) {
    return rad_ar_rmsnorm_quant_i8(a, s, false);
}

/* The same at quant_act_i8g's grid (rmsnorm_quant_i8g's junction): two ranks only. A four-rank
 * deployment declares it, finds no row, and issues the all-reduce apart. */
extern "C" int RAD_AR_FN(rad_ar_rmsnorm_quant_i8g)(const RadArgs* a, RadStream s) {
    return rad_ar_rmsnorm_quant_i8(a, s, true);
}

/* The same at four ranks, on the wide family's one-shot transport (r4d_rmsnorm_quant_i8.hip's
 * ar_rmsnorm_quant_i8_wide_kernel), the one ar_hc_write_4rank rides, with the junction as its
 * epilogue. The operands and the norm's width are the two-rank form's. The block count is one per
 * row, capped by the wide family's flag array in the launcher and by the instance here. The
 * instance is the four-rank family's {rank, 4, bf16, M_hi * n} (ar_hc_wide_init), so it is a
 * standalone all_reduce band's where the two bounds agree, which is safe on one stream for the
 * reason that init gives. The plugin issues it only at one-shot heights: each rank sends three
 * times the message, which the two-shot the standalone takes above them does not. */
extern "C" int RAD_AR_FN(rad_ar_rmsnorm_quant_i8_4rank)(const RadArgs* a, RadStream s) {
    const ArInst* in = (const ArInst*)(a ? a->instance : nullptr);
    if (!in) return RAD_E_STATE;
    if (in->world != 4) return RAD_E_SHAPE;
    if (in->dtype != 0) return RAD_E_DTYPE;
    ArQ8Args v;
    const int arc = ar_q8_args(a, in, &v);
    if (arc != RAD_OK) return arc;

    RAD_AR_CFG_T cfgv;
    RAD_AR_FN(cfg_ar)(a, &cfgv);
    int nblocks = cfgv.nblocks > 0 ? cfgv.nblocks : (int)v.M;
    if (nblocks > in->max_blocks) nblocks = in->max_blocks;
    /* Above one-shot heights (the plugin's fold band at 5 rows and up), the `tail` axis's form:
     * the standalone two-shot over words on the blocks the standalone all_reduce would take for
     * this message (nb_for_shard), with the junction as its tail; its two counters are words of the
     * instance's zeroed sequence allocation past the landed counter (r4d_ar_seq.h). P2P only. */
    const bool want_tail = RAD_AR_FN(cfg_ar_tail)(a) && !in->host;
    const long tail_ctr = in->tail_ctr;
    /* `sp` (0 unless asked): the all-reduce split around the junction, P2P only. The host mailbox
     * runs the whole form, which leaves every byte the split one does. */
    const long long sp = RAD_AR_FN(geti_or)(a, "sp", 0);
    if (sp < 0 || sp > 2) return RAD_E_INVAL;
    /* The junction after the last handshake is local, so either form releases there. */
    const long gate = link_gate(a), early = in->host ? 0L : gate;
    const long wcap = ar_window_elems(in);
    if (wcap <= 0) return RAD_E_SHAPE;
    long rows_w = v.M;
    if (v.M * v.K > wcap) { rows_w = wcap / v.K; if (rows_w < 1) return RAD_E_SHAPE; }
    for (long r0 = 0; r0 < v.M; r0 += rows_w) {
        const long long mm = v.M - r0 < rows_w ? v.M - r0 : rows_w;
        int nbw = nblocks;
        if (nbw > (int)mm) nbw = (int)mm;
        if (nbw < 1) nbw = 1;
        int tnbw = 0;
        if (want_tail && mm >= 5) {
            const long words16 = (long)mm * v.K / 8;
            tnbw = nb_for_shard(words16 / in->world, in->nb_cap > 24 ? 24 : in->nb_cap);
            if (tnbw > in->max_blocks) tnbw = in->max_blocks;
        }
        const long ew = (r0 + mm < v.M) ? 0L : early;
        const int e = RAD_AR_FN(ar_rmsnorm_quant_i8_4rank)(
            in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2],
            in->peer_flags[0], in->peer_flags[1], in->peer_flags[2],
            in->my_scratch, in->my_flags, in->my_seq, in->slot16,
            RAD_AR_FN(addr)(v.x) + r0 * v.K * 2,
            v.rs ? RAD_AR_FN(addr)(v.rs) + r0 * v.rp * rad_dtype_bytes(v.rs->dtype, 1) : 0L,
            RAD_AR_FN(addr)(v.w), v.wp ? RAD_AR_FN(addr)(v.wp) : 0L, RAD_AR_FN(addr)(v.sl),
            v.sl ? (v.sl->dtype == RAD_F32) : 0,
            v.ob ? RAD_AR_FN(addr)(v.ob) + r0 * v.yp * rad_dtype_bytes(v.ob->dtype, 1) : 0L,
            RAD_AR_FN(addr)(v.q) + r0 * v.K,
            RAD_AR_FN(addr)(v.sc) + r0 * v.skb * 4,
            (int)mm, (int)v.K, (float)RAD_AR_FN(getf)(a, "eps", 1e-6),
            (float)RAD_AR_FN(getf)(a, "wadd", 0.0), v.w->dtype == RAD_F32, (int)v.rp, (int)v.yp,
            (int)in->rank, (long)(uintptr_t)s, nbw, cfgv.drain, cfgv.acq, cfgv.pub, ew,
            ew ? in->gate_ctr : 0L, tail_ctr, tnbw,
            (RAD_AR_FN(geti_or)(a, "chain", 0) != 0 && mm <= 64) ? 1 : 0, in->host ? 0 : (int)sp);
        if (e != 0) return RAD_E_SHAPE;
        if (ew) return RAD_LINK_ENDED;
    }
    return RAD_OK;
}

#if RAD_AR_EXTENDED
/* Launchers compiled in r4d_ar_mhc_pcn.hip (not in r4d.h since this shim is their only caller). */
extern "C" int RAD_AR_FN(ar_mhc_pcn_4rank_ti8)(long peer_scratch0, long peer_scratch1, long peer_scratch2,
                                        long peer_flags0, long peer_flags1, long peer_flags2,
                                        long my_scratch, long my_flags, long seq_ctrs,
                                        long slot_bytes, long x, long h, long hp, long post,
                                        long ptp, long comb, long cbp, long out, long op,
                                        long pre, long pp, long pst, long xc, long xc_ld,
                                        long w, int w_f32, long y, long y_ld, int M, int n,
                                        int hc, float eps, float wadd, float mult, int rank,
                                        long stream, int nbt, int drain, int acq, int pub,
                                        long gate, long gate_ctr, long tail_ctr, int chain);
extern "C" int RAD_AR_FN(ar_mhc_post_4rank)(long peer_scratch0, long peer_scratch1, long peer_scratch2,
                                     long peer_flags0, long peer_flags1, long peer_flags2,
                                     long my_scratch, long my_flags, long seq_ctrs,
                                     long slot_stride16, long x, long h, long hp, long post,
                                     long ptp, long comb, long cbp, long out, long op, int M,
                                     int n, int hc, int rank, long stream, int nblocks,
                                     int drain, int acq, int pub, long gate, long gate_ctr,
                                     long tail_ctr, int tail_nbt, int chain);
extern "C" int RAD_AR_FN(ar_mhc_post_3rank)(long peer_scratch0, long peer_scratch1, long peer_flags0,
                                     long peer_flags1, long my_scratch, long my_flags,
                                     long seq_ctrs, long slot_stride16, long x, long h, long hp,
                                     long post, long ptp, long comb, long cbp, long out, long op,
                                     int M, int n, int hc, int rank, long stream, int nblocks,
                                     int drain, int acq, int pub, long gate, long gate_ctr,
                                     long tail_ctr, int tail_nbt, int chain);
extern "C" int RAD_AR_FN(ar_mhc_post_4rank_ti8)(long peer_scratch0, long peer_scratch1,
                                         long peer_scratch2, long peer_flags0,
                                         long peer_flags1, long peer_flags2, long my_scratch,
                                         long my_flags, long seq_ctrs, long slot_bytes, long x,
                                         long h, long hp, long post, long ptp, long comb,
                                         long cbp, long out, long op, int M, int n, int hc,
                                         int rank, long stream, int nbt, int drain, int acq,
                                         int pub, long gate, long gate_ctr, long tail_ctr,
                                         int chain);

static int mhc_ti8_nbt(const RAD_AR_CFG_T& cfgv, const ArInst* in, long numel, long n, long rows,
                       int* nbt_out) {
    if (in->host) return RAD_E_UNSUPPORTED;
    if (n < 128 || (n % 32) != 0 || (numel % 128) != 0) return RAD_E_SHAPE;
    int group = 0, group_bytes = 0;
    RAD_AR_FN(ar_ti8_dims)(&group, &group_bytes);
    if (group <= 0) return RAD_E_DEVICE;
    const long n_groups = numel / group;
    const long sg = (n_groups + in->world - 1) / in->world;
    const long b_off = (sg * group_bytes + 15L) & ~15L;
    if (2L * b_off > in->slot_bytes) return RAD_E_SCRATCH;
    const long words16 = numel / 8L;
    int nbt = cfgv.nblocks > 0 ? cfgv.nblocks
                               : nb_for_shard(words16 / in->world,
                                              in->nb_cap > 24 ? 24 : in->nb_cap);
    const int max_nbt = in->max_blocks - (int)rows;
    if (max_nbt < 1) return RAD_E_SHAPE;
    if (nbt > max_nbt) nbt = max_nbt;
    if (sg > 0 && (long)nbt > sg) nbt = (int)sg;
    if (nbt < 1) nbt = 1;
    *nbt_out = nbt;
    return RAD_OK;
}

static int mhc_tail_nbt(const RadArgs* a, const RAD_AR_CFG_T& cfgv, const ArInst* in, long rows,
                        long n) {
    if (!RAD_AR_FN(cfg_ar_tail)(a) || rows < 5 || rows > 32 || in->host) return 0;
    const long words16 = rows * n / 8;
    int nbt = cfgv.nblocks > 0 ? cfgv.nblocks
                               : nb_for_shard(words16 / in->world,
                                              in->nb_cap > 24 ? 24 : in->nb_cap);
    const int max_nbt = in->max_blocks - (int)rows;
    if (nbt > max_nbt) nbt = max_nbt;
    return nbt < 1 ? 0 : nbt;
}

/* Four ranks, wire 0 exact or wire 6 tiered-int8, or three ranks, wire 0: `all_reduce` of `x`
 * fused with `mhc_post_collapse_rmsnorm` (r4d_ar_mhc_pcn.hip) on an instance from
 * r4d_rad_ar_mhc_wide_init. */
extern "C" int RAD_AR_FN(rad_ar_mhc_post_collapse_rmsnorm)(const RadArgs* a, RadStream s) {
    const ArInst* in = (const ArInst*)(a ? a->instance : nullptr);
    if (!in) return RAD_E_STATE;
    if (in->world != 3 && in->world != 4 && in->world != 6) return RAD_E_SHAPE;
    if (in->dtype != 0) return RAD_E_DTYPE;
    if (!a || a->n_t < 9 || !a->t) return RAD_E_INVAL;

    const long n = (long)RAD_AR_FN(geti_or)(a, "n", 0), hc = (long)RAD_AR_FN(geti_or)(a, "hc", 0);
    if (n <= 0 || n > 16384 || (n % 16) || hc < 2 || hc > 8) return RAD_E_SHAPE;
    if ((long)RAD_AR_FN(geti_or)(a, "world_size", in->world) != in->world) return RAD_E_SHAPE;
    const long wire = (long)RAD_AR_FN(geti_or)(a, "wire", 0);
    if (wire != 0 && wire != 6) return RAD_E_INVAL;
    if (const char* dt = RAD_AR_FN(gets)(a, "dtype"))
        if (std::strcmp(dt, "bf16") != 0) return RAD_E_DTYPE;

    const RadTensor &xi = a->t[0], &h = a->t[1], &po = a->t[2], &cb = a->t[3], &o = a->t[4];
    const RadTensor &pre = a->t[5], &xc = a->t[6], &w = a->t[7], &y = a->t[8];
    if (!xi.data || !h.data || !po.data || !cb.data || !o.data || !pre.data || !xc.data ||
        !w.data || !y.data)
        return RAD_E_INVAL;
    if (xi.dtype != RAD_BF16 || h.dtype != RAD_BF16 || po.dtype != RAD_F32 || cb.dtype != RAD_F32 ||
        o.dtype != RAD_BF16 || pre.dtype != RAD_F32 || xc.dtype != RAD_BF16 || y.dtype != RAD_BF16)
        return RAD_E_DTYPE;
    if (xi.rank != 2 || xi.shape[0] < 1 || xi.shape[0] > 32) return RAD_E_SHAPE;
    const long rows = xi.shape[0];
    if (rows * n > in->max_numel) return RAD_E_SHAPE;

    auto mat = [](const RadTensor& t, uint32_t dt, long r, long c) {
        return t.data && t.dtype == dt && t.rank == 2 && t.shape[0] == r && t.shape[1] == c &&
               t.stride[1] == 1 && t.stride[0] >= c;
    };
    auto mat_s = [](const RadTensor& t, uint32_t dt, long r, long c) {
        return t.data && t.dtype == dt && t.rank == 2 && t.shape[0] == r && t.shape[1] == c;
    };
    if (!mat(xi, RAD_BF16, rows, n) || !mat(h, RAD_BF16, rows, hc * n) ||
        !mat(po, RAD_F32, rows, hc) || !mat(cb, RAD_F32, rows, hc * hc) ||
        !mat(o, RAD_BF16, rows, hc * n) || o.data == h.data || !mat_s(pre, RAD_F32, rows, hc) ||
        !mat(xc, RAD_BF16, rows, n))
        return RAD_E_SHAPE;
    if (xi.stride[0] != n) return RAD_E_STRIDE;   /* x is the message: tight [M, n] */
    if (!RAD_AR_FN(aligned)(xi.data, 16)) return RAD_E_ALIGN;
    if (!RAD_AR_FN(contig)(&w)) return RAD_E_STRIDE;
    if (w.dtype != RAD_F32 && w.dtype != RAD_BF16) return RAD_E_DTYPE;
    if (RAD_AR_FN(numel)(&w) < n) return RAD_E_SHAPE;
    long long My = 0;
    const long long y_ld = RAD_AR_FN(rows_pitch)(&y, n, &My);
    if (y_ld < 0) return RAD_E_STRIDE;
    if (My < rows) return RAD_E_SHAPE;

    RAD_AR_CFG_T cfgv;
    RAD_AR_FN(cfg_ar)(a, &cfgv);
    const long tail_ctr = in->tail_ctr;
    const long gate = link_gate(a), early = in->host ? 0L : gate;
    const int chain = RAD_AR_FN(geti_or)(a, "chain", 0) != 0 && RAD_AR_FN(chain_rows_ok)(rows) ? 1 : 0;

    if (wire == 6) {
        if (in->world != 4) return RAD_E_UNSUPPORTED;
        int nbt = 0;
        const int chk = mhc_ti8_nbt(cfgv, in, rows * n, n, rows, &nbt);
        if (chk != RAD_OK) return chk;
        const int e = RAD_AR_FN(ar_mhc_pcn_4rank_ti8)(
            in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2], in->peer_flags[0],
            in->peer_flags[1], in->peer_flags[2], in->my_scratch, in->my_flags, in->my_seq,
            in->slot_bytes, RAD_AR_FN(addr)(&xi), RAD_AR_FN(addr)(&h), (long)h.stride[0], RAD_AR_FN(addr)(&po),
            (long)po.stride[0], RAD_AR_FN(addr)(&cb), (long)cb.stride[0], RAD_AR_FN(addr)(&o), (long)o.stride[0],
            RAD_AR_FN(addr)(&pre), (long)pre.stride[0], (long)pre.stride[1], RAD_AR_FN(addr)(&xc),
            (long)xc.stride[0], RAD_AR_FN(addr)(&w), w.dtype == RAD_F32 ? 1 : 0, RAD_AR_FN(addr)(&y),
            (long)y_ld, (int)rows, (int)n, (int)hc, (float)RAD_AR_FN(getf)(a, "eps", 1e-6),
            (float)RAD_AR_FN(getf)(a, "wadd", 0.0), (float)RAD_AR_FN(getf)(a, "mult", 1.0), (int)in->rank,
            (long)(uintptr_t)s, nbt, cfgv.drain, cfgv.acq, cfgv.pub, early,
            early ? in->gate_ctr : 0L, tail_ctr, chain);
        if (e != 0) return (e == -4 || e == -8) ? RAD_E_DEVICE : RAD_E_SHAPE;
        return early ? RAD_LINK_ENDED : RAD_OK;
    }

    int nblocks = cfgv.nblocks > 0 ? cfgv.nblocks : (int)rows;
    if (nblocks > (int)rows) nblocks = (int)rows;
    if (nblocks > in->max_blocks) nblocks = in->max_blocks;
    if (nblocks < 1) nblocks = 1;
    const int tail_nbt = mhc_tail_nbt(a, cfgv, in, rows, n);
#define RAD_AMP_REST                                                                               \
        in->my_scratch, in->my_flags, in->my_seq,                                                  \
        in->slot16, RAD_AR_FN(addr)(&xi), RAD_AR_FN(addr)(&h), (long)h.stride[0],                  \
        RAD_AR_FN(addr)(&po), (long)po.stride[0], RAD_AR_FN(addr)(&cb), (long)cb.stride[0],        \
        RAD_AR_FN(addr)(&o), (long)o.stride[0], RAD_AR_FN(addr)(&pre), (long)pre.stride[0],        \
        (long)pre.stride[1], RAD_AR_FN(addr)(&xc), (long)xc.stride[0], RAD_AR_FN(addr)(&w),        \
        w.dtype == RAD_F32 ? 1 : 0, RAD_AR_FN(addr)(&y), (long)y_ld,                               \
        (int)rows, (int)n, (int)hc, (float)RAD_AR_FN(getf)(a, "eps", 1e-6),                        \
        (float)RAD_AR_FN(getf)(a, "wadd", 0.0), (float)RAD_AR_FN(getf)(a, "mult", 1.0),            \
        (int)in->rank, (long)(uintptr_t)s, nblocks, cfgv.drain, cfgv.acq, cfgv.pub, early,         \
        early ? in->gate_ctr : 0L, tail_ctr, tail_nbt, chain
    const int e = in->world == 6
        ? RAD_AR_FN(ar_mhc_pcn_6rank)(in->peer_scratch, in->peer_flags, RAD_AMP_REST)
        : in->world == 3
        ? RAD_AR_FN(ar_mhc_pcn_3rank)(in->peer_scratch[0], in->peer_scratch[1], in->peer_flags[0],
                                      in->peer_flags[1], RAD_AMP_REST)
        : RAD_AR_FN(ar_mhc_pcn_4rank)(in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2],
                                      in->peer_flags[0], in->peer_flags[1], in->peer_flags[2],
                                      RAD_AMP_REST);
#undef RAD_AMP_REST
    if (e != 0) return (e == -4 || e == -8) ? RAD_E_DEVICE : RAD_E_SHAPE;
    return early ? RAD_LINK_ENDED : RAD_OK;
}

/* Three or four ranks, wire 0 exact (or 4-rank wire 6 tiered-int8): `all_reduce` of `x` fused
 * with `mhc_post` (r4d_ar_mhc_pcn.hip) on the shared ArInst from r4d_rad_ar_mhc_wide_init. */
static int ar_mhc_post_wide_launch(const RadArgs* a, RadStream s, int expect_world) {
    const ArInst* in = (const ArInst*)(a ? a->instance : nullptr);
    if (!in) return RAD_E_STATE;
    if (in->world != expect_world) return RAD_E_SHAPE;
    if (in->dtype != 0) return RAD_E_DTYPE;
    if (!a || a->n_t < 5 || !a->t) return RAD_E_INVAL;

    const long n = (long)RAD_AR_FN(geti_or)(a, "n", 0), hc = (long)RAD_AR_FN(geti_or)(a, "hc", 0);
    if (n <= 0 || n > 16384 || (n % 16) != 0 || hc < 2 || hc > 8) return RAD_E_SHAPE;
    if ((long)RAD_AR_FN(geti_or)(a, "world_size", in->world) != in->world) return RAD_E_SHAPE;
    const long wire = (long)RAD_AR_FN(geti_or)(a, "wire", 0);
    if (wire != 0 && (wire != 6 || expect_world != 4)) return RAD_E_INVAL;
    if (const char* dt = RAD_AR_FN(gets)(a, "dtype"))
        if (std::strcmp(dt, "bf16") != 0) return RAD_E_DTYPE;

    const RadTensor &xi = a->t[0], &h = a->t[1], &po = a->t[2], &cb = a->t[3], &o = a->t[4];
    if (!xi.data || !h.data || !po.data || !cb.data || !o.data) return RAD_E_INVAL;
    if (xi.dtype != RAD_BF16 || h.dtype != RAD_BF16 || po.dtype != RAD_F32 ||
        cb.dtype != RAD_F32 || o.dtype != RAD_BF16)
        return RAD_E_DTYPE;
    if (xi.rank != 2 || xi.shape[0] < 1 || xi.shape[0] > 32) return RAD_E_SHAPE;
    const long rows = xi.shape[0];
    if (rows * n > in->max_numel) return RAD_E_SHAPE;

    auto mat = [](const RadTensor& t, uint32_t dt, long r, long c) {
        return t.data && t.dtype == dt && t.rank == 2 && t.shape[0] == r && t.shape[1] == c &&
               t.stride[1] == 1 && t.stride[0] >= c;
    };
    if (!mat(xi, RAD_BF16, rows, n) || !mat(h, RAD_BF16, rows, hc * n) ||
        !mat(po, RAD_F32, rows, hc) || !mat(cb, RAD_F32, rows, hc * hc) ||
        !mat(o, RAD_BF16, rows, hc * n) || o.data == h.data)
        return RAD_E_SHAPE;
    if (xi.stride[0] != n) return RAD_E_STRIDE;
    if (!RAD_AR_FN(aligned)(xi.data, 16)) return RAD_E_ALIGN;

    RAD_AR_CFG_T cfgv;
    RAD_AR_FN(cfg_ar)(a, &cfgv);
    const long tail_ctr = in->tail_ctr;
    const long gate = link_gate(a), early = (in->host || expect_world != 4) ? 0L : gate;
    const int chain = RAD_AR_FN(geti_or)(a, "chain", 0) != 0 && RAD_AR_FN(chain_rows_ok)(rows) ? 1 : 0;

    if (wire == 6) {
        int nbt = 0;
        const int chk = mhc_ti8_nbt(cfgv, in, rows * n, n, rows, &nbt);
        if (chk != RAD_OK) return chk;
        const int e = RAD_AR_FN(ar_mhc_post_4rank_ti8)(
            in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2], in->peer_flags[0],
            in->peer_flags[1], in->peer_flags[2], in->my_scratch, in->my_flags, in->my_seq,
            in->slot_bytes, RAD_AR_FN(addr)(&xi), RAD_AR_FN(addr)(&h), (long)h.stride[0], RAD_AR_FN(addr)(&po),
            (long)po.stride[0], RAD_AR_FN(addr)(&cb), (long)cb.stride[0], RAD_AR_FN(addr)(&o), (long)o.stride[0],
            (int)rows, (int)n, (int)hc, (int)in->rank, (long)(uintptr_t)s, nbt, cfgv.drain,
            cfgv.acq, cfgv.pub, early, early ? in->gate_ctr : 0L, tail_ctr, chain);
        if (e != 0) return (e == -4 || e == -8) ? RAD_E_DEVICE : RAD_E_SHAPE;
        return early ? RAD_LINK_ENDED : RAD_OK;
    }

    int nblocks = cfgv.nblocks > 0 ? cfgv.nblocks : (int)rows;
    if (nblocks > (int)rows) nblocks = (int)rows;
    if (nblocks > in->max_blocks) nblocks = in->max_blocks;
    if (nblocks < 1) nblocks = 1;
    const int tail_nbt = mhc_tail_nbt(a, cfgv, in, rows, n);
    const int e =
        expect_world == 4
            ? RAD_AR_FN(ar_mhc_post_4rank)(
                  in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2], in->peer_flags[0],
                  in->peer_flags[1], in->peer_flags[2], in->my_scratch, in->my_flags, in->my_seq,
                  in->slot16, RAD_AR_FN(addr)(&xi), RAD_AR_FN(addr)(&h), (long)h.stride[0],
                  RAD_AR_FN(addr)(&po), (long)po.stride[0], RAD_AR_FN(addr)(&cb),
                  (long)cb.stride[0], RAD_AR_FN(addr)(&o), (long)o.stride[0], (int)rows, (int)n,
                  (int)hc, (int)in->rank, (long)(uintptr_t)s, nblocks, cfgv.drain, cfgv.acq,
                  cfgv.pub, early, early ? in->gate_ctr : 0L, tail_ctr, tail_nbt, chain)
            : RAD_AR_FN(ar_mhc_post_3rank)(
                  in->peer_scratch[0], in->peer_scratch[1], in->peer_flags[0], in->peer_flags[1],
                  in->my_scratch, in->my_flags, in->my_seq, in->slot16, RAD_AR_FN(addr)(&xi),
                  RAD_AR_FN(addr)(&h), (long)h.stride[0], RAD_AR_FN(addr)(&po), (long)po.stride[0],
                  RAD_AR_FN(addr)(&cb), (long)cb.stride[0], RAD_AR_FN(addr)(&o), (long)o.stride[0],
                  (int)rows, (int)n, (int)hc, (int)in->rank, (long)(uintptr_t)s, nblocks,
                  cfgv.drain, cfgv.acq, cfgv.pub, early, early ? in->gate_ctr : 0L, tail_ctr,
                  tail_nbt, chain);
    if (e != 0) return (e == -4 || e == -8) ? RAD_E_DEVICE : RAD_E_SHAPE;
    return early ? RAD_LINK_ENDED : RAD_OK;
}

extern "C" int RAD_AR_FN(rad_ar_mhc_post_3rank)(const RadArgs* a, RadStream s) {
    return ar_mhc_post_wide_launch(a, s, 3);
}

extern "C" int RAD_AR_FN(rad_ar_mhc_post_4rank)(const RadArgs* a, RadStream s) {
    return ar_mhc_post_wide_launch(a, s, 4);
}
#endif

/* The all-reduce with the gated residual write: `all_reduce` of `y`, then `hc_write` of the reduced
 * `y` into `h`, in one kernel. A block whose output feeds a hyper-connection write skips its own
 * collective when this runs.
 *
 * `y` is the message, pushed as 16B words, so it must be tight. The streams may be pitched; n and
 * the pitch being multiples of eight keep every write whole 16B words.
 *
 * `wire` (0 exact bf16, 6 rotated 6-bit) belongs to the op, not the message: the architecture
 * declares one op per wire and issues the one ar_wire_is_exact picks for the step, decided on both
 * ranks from the same T. A wire-6 op is 6 at every size, with no floor. */
enum { AH_Y = 0, AH_INJ, AH_H };

/* ---- ar_gather_hc_write: moe_gather, then ar_hc_write, in one kernel. Operands:
 *   [0] y_expert  [1] expert_w  [2] sorted_tok  [3] shared?  [4] shared_gate?  [5] y  [6] inj  [7] h
 * The first five are moe_gather's and the last three ar_hc_write's. `wire` is as in ar_hc_write;
 * wire 6 builds its slot table in LDS at every size and needs no scratch. */
enum { AG_YE = 0, AG_EW, AG_SORTED, AG_SH, AG_SG, AG_Y, AG_INJ, AG_H };

/* ar_gather_hc_write's operand and shape rules at every width: moe_gather's five operands,
 * ar_hc_write's three, and the inverse table's scratch. */
struct GatherHcWriteArgs {
    const RadTensor *ye = nullptr, *ew = nullptr, *so = nullptr, *sh = nullptr, *sg = nullptr;
    const RadTensor *y = nullptr, *inj = nullptr, *h = nullptr;
    long long M = 0, n = 0, hc = 0, top_k = 0, irow = 0, hrow = 0;
    long long ye_ld = 0, ew_ld = 0, sh_ld = 0, sg_ld = 0;
    int sig = 0, wire = 0;
    bool has_inv = false;
};

static int ar_gather_hc_write_args(const RadArgs* a, const ArInst* in, GatherHcWriteArgs* o) {
    const RadTensor* ye  = RAD_AR_FN(opt)(a, AG_YE);
    const RadTensor* ew  = RAD_AR_FN(opt)(a, AG_EW);
    const RadTensor* so  = RAD_AR_FN(opt)(a, AG_SORTED);
    const RadTensor* sh  = RAD_AR_FN(opt)(a, AG_SH);
    const RadTensor* sg  = RAD_AR_FN(opt)(a, AG_SG);
    const RadTensor* y   = RAD_AR_FN(opt)(a, AG_Y);
    const RadTensor* inj = RAD_AR_FN(opt)(a, AG_INJ);
    const RadTensor* h   = RAD_AR_FN(opt)(a, AG_H);
    if (!ye || !ew || !so || !y || !inj || !h) return RAD_E_INVAL;
    if ((sh != nullptr) != (sg != nullptr)) return RAD_E_INVAL;
    if (y->rank != 2 || inj->rank != 2 || h->rank != 2) return RAD_E_SHAPE;
    const long long M = y->shape[0], n = y->shape[1];
    const long long hc = RAD_AR_FN(geti_or)(a, "hc", 0);
    const long long top_k = RAD_AR_FN(geti_or)(a, "top_k", 0);
    if (M < 1 || n < 1 || hc < 1 || hc > 8 || top_k < 1) return RAD_E_SHAPE;
    if (M * n > in->max_numel) return RAD_E_SHAPE;
    if (n % 8) return RAD_E_SHAPE;
    if (inj->shape[0] < M || inj->shape[1] != hc) return RAD_E_SHAPE;
    if (h->shape[0] < M || h->shape[1] != hc * n) return RAD_E_SHAPE;
    if (!RAD_AR_FN(contig)(y)) return RAD_E_STRIDE;
    const long long irow = RAD_AR_FN(row_pitch)(inj), hrow = RAD_AR_FN(row_pitch)(h);
    if (irow < 0 || hrow < 0) return RAD_E_STRIDE;
    if (hrow % 8) return RAD_E_ALIGN;
    if (!RAD_AR_FN(aligned)(y->data, 16) || !RAD_AR_FN(aligned)(h->data, 16)) return RAD_E_ALIGN;

    /* moe_gather's side: its pitches and the shared-arm pair. */
    const long long T = M * top_k;
    long long Te = 0, Mw = 0;
    const long long ye_ld = RAD_AR_FN(rows_pitch)(ye, n, &Te);
    const long long ew_ld = RAD_AR_FN(rows_pitch)(ew, top_k, &Mw);
    if (ye_ld < 0 || ew_ld < 0 || Te < T || Mw < M) return RAD_E_STRIDE;
    if (so->dtype != RAD_I32 || !RAD_AR_FN(contig)(so) || RAD_AR_FN(numel)(so) < T) return RAD_E_SHAPE;
    if (ye->dtype != RAD_BF16 || ew->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (ye_ld % 8 || !RAD_AR_FN(aligned)(ye->data, 16)) return RAD_E_ALIGN;
    long long sh_ld = 0, sg_ld = 0, shrows = 0, sgrows = 0;
    int sig = 0;
    if (sh) {
        if (sh->dtype != RAD_BF16 || sg->dtype != RAD_BF16) return RAD_E_DTYPE;
        sh_ld = RAD_AR_FN(rows_pitch)(sh, n, &shrows);
        sg_ld = RAD_AR_FN(rows_pitch)(sg, 1, &sgrows);
        if (sh_ld < 0 || sg_ld < 0 || shrows < M || sgrows < M) return RAD_E_STRIDE;
        const char* const act = RAD_AR_FN(gets)(a, "act");
        if (act && !std::strcmp(act, "sigmoid"))  sig = 1;
        else if (act && std::strcmp(act, "none")) return RAD_E_UNSUPPORTED;
    }

    const int wire = (int)RAD_AR_FN(geti_or)(a, "wire", 0);
    if (wire != 0 && wire != 6) return RAD_E_INVAL;

    o->ye = ye; o->ew = ew; o->so = so; o->sh = sh; o->sg = sg;
    o->y = y; o->inj = inj; o->h = h;
    o->M = M; o->n = n; o->hc = hc; o->top_k = top_k; o->irow = irow; o->hrow = hrow;
    o->ye_ld = ye_ld; o->ew_ld = ew_ld; o->sh_ld = sh_ld; o->sg_ld = sg_ld;
    o->sig = sig; o->wire = wire;
    o->has_inv = a->scratch && a->scratch_bytes >= T * (long long)sizeof(int);
    return RAD_OK;
}

#if RAD_AR_EXTENDED
/* On a 2-rank P2P chained decode/verify launch, widening nblocks up to 8 keeps every thread at
 * one word (words16 <= nb * nt) so the fused writes take their register form (e.g. M=32, n=2048:
 * 5 -> 8 blocks). Respects explicit cfgv.nblocks and the instance's block caps. */
static int ar_hc_reg_nb(int nb, long words16, int nt, long long hc, int cap) {
    if (hc > 8) return nb;
    int t = nt < 64 ? 64 : (nt > 1024 ? 1024 : nt);
    t &= ~31;
    const long nb_reg = (words16 + t - 1) / t;
    const int lim = cap < 8 ? cap : 8;
    if (nb_reg > nb && nb_reg <= lim) return (int)nb_reg;
    return nb;
}
#endif

extern "C" int RAD_AR_FN(rad_ar_gather_hc_write)(const RadArgs* a, RadStream s) {
    const ArInst* in = (const ArInst*)(a ? a->instance : nullptr);
    if (!in) return RAD_E_STATE;
    if (in->world != 2) return RAD_E_SHAPE;
    if (in->dtype != 0) return RAD_E_DTYPE;

    GatherHcWriteArgs g;
    const int arc = ar_gather_hc_write_args(a, in, &g);
    if (arc != RAD_OK) return arc;
    const RadTensor* const ye = g.ye;
    const RadTensor* const ew = g.ew;
    const RadTensor* const so = g.so;
    const RadTensor* const sh = g.sh;
    const RadTensor* const sg = g.sg;
    const RadTensor* const y = g.y;
    const RadTensor* const inj = g.inj;
    const RadTensor* const h = g.h;
    const long long M = g.M, n = g.n, hc = g.hc, top_k = g.top_k, irow = g.irow, hrow = g.hrow;
    const long long ye_ld = g.ye_ld, ew_ld = g.ew_ld, sh_ld = g.sh_ld, sg_ld = g.sg_ld;
    const int sig = g.sig, wire = g.wire;
    const bool has_inv = g.has_inv;

    RAD_AR_CFG_T cfgv;
    RAD_AR_FN(cfg_ar)(a, &cfgv);
    const long words16 = (long)(M * n * 2 / 16);
    if (wire == 6) {
        if (!in->locpack) return RAD_E_STATE;
        int nblocks = cfgv.nblocks > 0 ? cfgv.nblocks : nb_for(words16, RAD_AR_SYM(AR_WHT6_NB_CAP));
        if (nblocks > in->max_blocks) nblocks = in->max_blocks;
        const long gate = link_gate(a), early = in->host ? 0L : gate;
        const int rc = RAD_AR_FN(ar_hc_write_wht6)(
            in->peer_scratch[0], in->my_scratch, in->peer_flags[0], in->my_flags, in->my_seq,
            in->locpack, in->slot_bytes, in->slot_bytes / 2, RAD_AR_FN(addr)(y), RAD_AR_FN(addr)(inj),
            RAD_AR_FN(addr)(h), (long)M, (long)n, (long)hc, (long)irow, (long)hrow, RAD_AR_FN(addr)(ye),
            RAD_AR_FN(addr)(ew), RAD_AR_FN(addr)(so), sh ? RAD_AR_FN(addr)(sh) : 0L, sh ? RAD_AR_FN(addr)(sg) : 0L,
            (long)ye_ld, (long)ew_ld, (long)sh_ld, (long)sg_ld, (long)top_k, (long)sig,
            (long)(uintptr_t)s, nblocks, RAD_AR_SYM(AR_WHT6_FUSED_THREADS), cfgv.drain, cfgv.acq,
#if RAD_AR_EXTENDED
            early, early ? in->gate_ctr : 0L, in->my_stage);
#else
            early, early ? in->gate_ctr : 0L);
#endif
        if (rc != 0) return RAD_E_SHAPE;
        return early ? RAD_LINK_ENDED : RAD_OK;
    }
#if RAD_AR_EXTENDED
    const long coded = ar_coded(a, in, words16);
    const long chain = (RAD_AR_FN(geti_or)(a, "chain", 0) != 0 && M <= 64) ? 1L : 0L;
    int nblocks = cfgv.nblocks > 0 ? cfgv.nblocks
                                   : nb_for(words16, coded ? RAD_AR_SYM(AR_CODED_NB_CAP) : in->nb_cap);
    if (cfgv.nblocks <= 0 && !coded && chain && !in->host)
        nblocks = ar_hc_reg_nb(nblocks, words16, cfgv.nthreads, hc, in->nb_cap);
#else
    int nblocks = cfgv.nblocks > 0 ? cfgv.nblocks : nb_for(words16, in->nb_cap);
#endif
    if (nblocks > in->max_blocks) nblocks = in->max_blocks;

    const long gate = link_gate(a), early = in->host ? 0L : gate;
    const int rc = RAD_AR_FN(ar_gather_hc_write)(
        in->peer_scratch[0], in->my_scratch, in->peer_flags[0], in->my_flags, in->my_seq,
        in->slot16, RAD_AR_FN(addr)(y), RAD_AR_FN(addr)(inj), RAD_AR_FN(addr)(h), (long)M, (long)n, (long)hc,
        (long)irow, (long)hrow, RAD_AR_FN(addr)(ye), RAD_AR_FN(addr)(ew), RAD_AR_FN(addr)(so),
        sh ? RAD_AR_FN(addr)(sh) : 0L, sh ? RAD_AR_FN(addr)(sg) : 0L, (long)ye_ld, (long)ew_ld, (long)sh_ld,
#if RAD_AR_EXTENDED
        (long)sg_ld, (long)top_k, (long)sig, (long)(uintptr_t)s, nblocks,
        coded ? RAD_AR_SYM(AR_CODED_THREADS) : cfgv.nthreads,
#else
        (long)sg_ld, (long)top_k, (long)sig, (long)(uintptr_t)s, nblocks, cfgv.nthreads,
#endif
        cfgv.drain, cfgv.acq, has_inv ? (long)(uintptr_t)a->scratch : 0L, early,
#if RAD_AR_EXTENDED
        early ? in->gate_ctr : 0L, in->my_stage, chain, coded);
#else
        early ? in->gate_ctr : 0L);
#endif
    if (rc != 0) return RAD_E_SHAPE;
    return early ? RAD_LINK_ENDED : RAD_OK;
}

#if RAD_AR_EXTENDED
/* The four-rank fused writes' chained form (r4d_chain.h): used where the row resolved with `chain`
 * and the step is within r4d_chain_rows_ok (32 rows). */
static long ar4_hc_chain(const RadArgs* a, long long M) {
    return RAD_AR_FN(geti_or)(a, "chain", 0) != 0 && RAD_AR_FN(chain_rows_ok)(M) ? 1L : 0L;
}
#endif

/* Four ranks, exact wire only: r4d_rad_ar_hc_write_4rank with the gather in front, on an instance
 * from r4d_rad_ar_hc_wide_init. Issued only on steps whose write takes the exact fused form
 * (the architecture's ar_exact_write_takes) and whose gather is a single pass. The block count
 * is the write's rule, widened by the launcher until a block's slot table fits in LDS, or, when
 * that needs more blocks and scratch is present, kept and served from the inverse table. */
extern "C" int RAD_AR_FN(rad_ar_gather_hc_write_4rank)(const RadArgs* a, RadStream s) {
    const ArInst* in = (const ArInst*)(a ? a->instance : nullptr);
    if (!in) return RAD_E_STATE;
    if (in->world != 4) return RAD_E_SHAPE;
    if (in->dtype != 0) return RAD_E_DTYPE;

    GatherHcWriteArgs g;
    const int arc = ar_gather_hc_write_args(a, in, &g);
    if (arc != RAD_OK) return arc;
    if (g.wire != 0) return RAD_E_UNSUPPORTED;

    RAD_AR_CFG_T cfgv;
    RAD_AR_FN(cfg_ar)(a, &cfgv);
    const long words16 = (long)(g.M * g.n * 2 / 16);
    int nblocks = cfgv.nblocks > 0 ? cfgv.nblocks : nb_for(words16, in->nb_cap);
    if (nblocks > in->max_blocks) nblocks = in->max_blocks;
    const long gate = link_gate(a), early = in->host ? 0L : gate;

#if RAD_AR_EXTENDED
    traffic_uncounted_rank();
#endif
    RAD_AR_TRY("ar_gather_hc_write_4rank",
        RAD_AR_FN(ar_gather_hc_write_4rank)(
            in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2],
            in->peer_flags[0], in->peer_flags[1], in->peer_flags[2],
            in->my_scratch, in->my_flags, in->my_seq, in->slot16,
            RAD_AR_FN(addr)(g.y), RAD_AR_FN(addr)(g.inj), RAD_AR_FN(addr)(g.h), (long)g.M, (long)g.n, (long)g.hc,
            (long)g.irow, (long)g.hrow, RAD_AR_FN(addr)(g.ye), RAD_AR_FN(addr)(g.ew), RAD_AR_FN(addr)(g.so),
            g.sh ? RAD_AR_FN(addr)(g.sh) : 0L, g.sh ? RAD_AR_FN(addr)(g.sg) : 0L, (long)g.ye_ld,
            (long)g.ew_ld, (long)g.sh_ld, (long)g.sg_ld, (long)g.top_k, (long)g.sig,
            (long)in->rank, (long)(uintptr_t)s, nblocks, cfgv.nthreads, cfgv.drain, cfgv.acq,
            cfgv.pub, g.has_inv ? (long)(uintptr_t)a->scratch : 0L, early,
#if RAD_AR_EXTENDED
            early ? in->gate_ctr : 0L, ar4_hc_chain(a, g.M), in->host ? 0L : 1L));
#else
            early ? in->gate_ctr : 0L));
#endif
    return early ? RAD_LINK_ENDED : RAD_OK;
}

/* Inverse slot table for the exact wire's prefill form: one int per (token, slot) at the band's M.
 * The rotated wire keeps its table in LDS. */
extern "C" int64_t RAD_AR_FN(rad_ar_gather_hc_write_scratch)(const RadArgs* a) {
    if (RAD_AR_FN(geti_or)(a, "wire", 0) == 6) return 0;
    const long long M = RAD_AR_FN(geti_or)(a, "M", 0), k = RAD_AR_FN(geti_or)(a, "top_k", 0);
    return M > 0 && k > 0 ? M * k * (int64_t)sizeof(int) : 0;
}

/* ar_hc_write's operand and shape rules at every width. */
struct HcWriteArgs {
    const RadTensor* y = nullptr;
    const RadTensor* inj = nullptr;
    const RadTensor* h = nullptr;
    long long M = 0, n = 0, hc = 0, irow = 0, hrow = 0;
    int wire = 0;
};

static int ar_hc_write_args(const RadArgs* a, const ArInst* in, HcWriteArgs* o) {
    const RadTensor* y   = RAD_AR_FN(opt)(a, AH_Y);
    const RadTensor* inj = RAD_AR_FN(opt)(a, AH_INJ);
    const RadTensor* h   = RAD_AR_FN(opt)(a, AH_H);
    if (!y || !inj || !h) return RAD_E_INVAL;
    if (y->rank != 2 || inj->rank != 2 || h->rank != 2) return RAD_E_SHAPE;
    const long long M = y->shape[0], n = y->shape[1];
    const long long hc = RAD_AR_FN(geti_or)(a, "hc", 0);
    if (M < 1 || n < 1 || hc < 1 || hc > 8) return RAD_E_SHAPE;
    if (M * n > in->max_numel) return RAD_E_SHAPE;
    if (n % 8) return RAD_E_SHAPE;
    if (inj->shape[0] < M || inj->shape[1] != hc) return RAD_E_SHAPE;
    if (h->shape[0] < M || h->shape[1] != hc * n) return RAD_E_SHAPE;
    if (!RAD_AR_FN(contig)(y)) return RAD_E_STRIDE;
    const long long irow = RAD_AR_FN(row_pitch)(inj), hrow = RAD_AR_FN(row_pitch)(h);
    if (irow < 0 || hrow < 0) return RAD_E_STRIDE;
    if (hrow % 8) return RAD_E_ALIGN;
    if (!RAD_AR_FN(aligned)(y->data, 16) || !RAD_AR_FN(aligned)(h->data, 16)) return RAD_E_ALIGN;

    const int wire = (int)RAD_AR_FN(geti_or)(a, "wire", 0);
    if (wire != 0 && wire != 6) return RAD_E_INVAL;

    o->y = y; o->inj = inj; o->h = h;
    o->M = M; o->n = n; o->hc = hc; o->irow = irow; o->hrow = hrow;
    o->wire = wire;
    return RAD_OK;
}

extern "C" int RAD_AR_FN(rad_ar_hc_write)(const RadArgs* a, RadStream s) {
    const ArInst* in = (const ArInst*)(a ? a->instance : nullptr);
    if (!in) return RAD_E_STATE;
    if (in->world != 2) return RAD_E_SHAPE;
    if (in->dtype != 0) return RAD_E_DTYPE;

    HcWriteArgs w;
    const int arc = ar_hc_write_args(a, in, &w);
    if (arc != RAD_OK) return arc;
    const RadTensor* const y = w.y;
    const RadTensor* const inj = w.inj;
    const RadTensor* const h = w.h;
    const long long M = w.M, n = w.n, hc = w.hc, irow = w.irow, hrow = w.hrow;
    const int wire = w.wire;

    RAD_AR_CFG_T cfgv;
    RAD_AR_FN(cfg_ar)(a, &cfgv);
    const long words16 = (long)(M * n * 2 / 16);
    if (wire == 6) {
        if (!in->locpack) return RAD_E_STATE;
        int nblocks = cfgv.nblocks > 0 ? cfgv.nblocks : nb_for(words16, RAD_AR_SYM(AR_WHT6_NB_CAP));
        if (nblocks > in->max_blocks) nblocks = in->max_blocks;
        const long gate = link_gate(a), early = in->host ? 0L : gate;
        const int rc = RAD_AR_FN(ar_hc_write_wht6)(
            in->peer_scratch[0], in->my_scratch, in->peer_flags[0], in->my_flags, in->my_seq,
            in->locpack, in->slot_bytes, in->slot_bytes / 2, RAD_AR_FN(addr)(y), RAD_AR_FN(addr)(inj),
            RAD_AR_FN(addr)(h), (long)M, (long)n, (long)hc, (long)irow, (long)hrow, 0L, 0L, 0L, 0L, 0L,
            0L, 0L, 0L, 0L, 0L, 0L, (long)(uintptr_t)s, nblocks, RAD_AR_SYM(AR_WHT6_FUSED_THREADS),
#if RAD_AR_EXTENDED
            cfgv.drain, cfgv.acq, early, early ? in->gate_ctr : 0L, in->my_stage);
#else
            cfgv.drain, cfgv.acq, early, early ? in->gate_ctr : 0L);
#endif
        if (rc != 0) return RAD_E_SHAPE;
        return early ? RAD_LINK_ENDED : RAD_OK;
    }
#if RAD_AR_EXTENDED
    const long coded = ar_coded(a, in, words16);
    const long chain = (RAD_AR_FN(geti_or)(a, "chain", 0) != 0 && M <= 64) ? 1L : 0L;
    int nblocks = cfgv.nblocks > 0 ? cfgv.nblocks
                                   : nb_for(words16, coded ? RAD_AR_SYM(AR_CODED_NB_CAP) : in->nb_cap);
    if (cfgv.nblocks <= 0 && !coded && chain && !in->host)
        nblocks = ar_hc_reg_nb(nblocks, words16, cfgv.nthreads, hc, in->nb_cap);
#else
    int nblocks = cfgv.nblocks > 0 ? cfgv.nblocks : nb_for(words16, in->nb_cap);
#endif
    if (nblocks > in->max_blocks) nblocks = in->max_blocks;

    const long gate = link_gate(a), early = in->host ? 0L : gate;
#if RAD_AR_EXTENDED
    traffic_uncounted_rank();
#endif
    RAD_AR_TRY_BEGIN
        RAD_AR_FN(ar_hc_write)(in->peer_scratch[0], in->my_scratch, in->peer_flags[0], in->my_flags,
                        in->my_seq, in->slot16, RAD_AR_FN(addr)(y), RAD_AR_FN(addr)(inj), RAD_AR_FN(addr)(h),
                        (long)M, (long)n, (long)hc, (long)irow, (long)hrow, (long)(uintptr_t)s,
#if RAD_AR_EXTENDED
                        nblocks, coded ? RAD_AR_SYM(AR_CODED_THREADS) : cfgv.nthreads, cfgv.drain,
                        cfgv.acq, early, early ? in->gate_ctr : 0L, in->my_stage,
                        chain, coded);
#else
                        nblocks, cfgv.nthreads, cfgv.drain, cfgv.acq, early,
                        early ? in->gate_ctr : 0L);
#endif
    RAD_AR_TRY_END("ar_hc_write")
    return early ? RAD_LINK_ENDED : RAD_OK;
}

/* Four ranks, exact wire only: the wide one-shot with the write as its epilogue. The four-rank
 * lossy wire (the ti8 two-shot) has no fused form, so `wire` 6 is refused. Any message up to the
 * instance's bound is correct here as a one-shot; the architecture issues it on decode and verify
 * steps (the architecture's ar_wide_write_exact), since a message the standalone bands would
 * send as a two-shot costs more traffic here.
 *
 * Block count follows the plain one-shot's rule (nb_for over the whole message under nb_cap);
 * words, flags and slot match the one-shot's, so the two can share an instance. */
extern "C" int RAD_AR_FN(rad_ar_hc_write_4rank)(const RadArgs* a, RadStream s) {
    const ArInst* in = (const ArInst*)(a ? a->instance : nullptr);
    if (!in) return RAD_E_STATE;
    if (in->world != 4) return RAD_E_SHAPE;
    if (in->dtype != 0) return RAD_E_DTYPE;

    HcWriteArgs w;
    const int arc = ar_hc_write_args(a, in, &w);
    if (arc != RAD_OK) return arc;
    if (w.wire != 0) return RAD_E_UNSUPPORTED;

    RAD_AR_CFG_T cfgv;
    RAD_AR_FN(cfg_ar)(a, &cfgv);
    const long words16 = (long)(w.M * w.n * 2 / 16);
    int nblocks = cfgv.nblocks > 0 ? cfgv.nblocks : nb_for(words16, in->nb_cap);
    if (nblocks > in->max_blocks) nblocks = in->max_blocks;
    /* The two-rank fused write's release, at width: the reduce and the write behind the
     * handshake are local VRAM traffic, so the kernel ends the hold once the pushes land. */
    const long gate = link_gate(a), early = in->host ? 0L : gate;

#if RAD_AR_EXTENDED
    traffic_uncounted_rank();
#endif
    RAD_AR_TRY("ar_hc_write_4rank",
        RAD_AR_FN(ar_hc_write_4rank)(in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2],
                              in->peer_flags[0], in->peer_flags[1], in->peer_flags[2],
                              in->my_scratch, in->my_flags, in->my_seq, in->slot16,
                              RAD_AR_FN(addr)(w.y), RAD_AR_FN(addr)(w.inj), RAD_AR_FN(addr)(w.h),
                              (long)w.M, (long)w.n, (long)w.hc, (long)w.irow, (long)w.hrow,
                              (long)in->rank, (long)(uintptr_t)s, nblocks, cfgv.nthreads,
                              cfgv.drain, cfgv.acq, cfgv.pub, early,
#if RAD_AR_EXTENDED
                              early ? in->gate_ctr : 0L, ar4_hc_chain(a, w.M),
                              in->host ? 0L : 1L));
#else
                              early ? in->gate_ctr : 0L));
#endif
    return early ? RAD_LINK_ENDED : RAD_OK;
}
#if RAD_AR_EXTENDED

/* One rank's card-to-card traffic as counted above, for the engine (Ctx::record_pass and the
 * server's /stats). `to` takes `cap` counts: the bytes this rank sent to each rank. `routes` takes
 * 2 * cap_routes counts, calls then payload bytes for each route in the order one-shot, two-shot,
 * coded two-shot, lossy, gather. `uncounted` gets the rank's calls of the fused collectives, whose
 * traffic is not in the table. Returns the number of routes, or 0 for a rank out of range. */
extern "C" __attribute__((visibility("default")))
int RAD_AR_FN(ar_traffic_rank)(int rank, long long* to, int cap, long long* routes, int cap_routes, long long* uncounted) {
    if (rank < 0 || rank >= RAD_AR_SYM(MAX_RANKS)) return 0;
    for (int p = 0; to && p < cap; ++p)
        to[p] = p < RAD_AR_SYM(MAX_RANKS) ? g_ar_sent[rank][p].load(std::memory_order_relaxed) : 0;
    for (int i = 0; routes && i < cap_routes; ++i) {
        routes[2 * i]     = i < kTrRoutes ? g_ar_route_calls[rank][i].load(std::memory_order_relaxed) : 0;
        routes[2 * i + 1] = i < kTrRoutes ? g_ar_route_bytes[rank][i].load(std::memory_order_relaxed) : 0;
    }
    if (uncounted) *uncounted = g_ar_uncounted[rank].load(std::memory_order_relaxed);
    return kTrRoutes;
}

/* Parked all-reduce VRAM reclamation: free my_scratch (non-host only), locpack, and my_stage
 * for every active instance of `group`, keeping the tiny flags/seq/gate_ctr allocations so
 * handshake and sequence state survive across park/unpark. Idempotent when already parked. */
extern "C" __attribute__((visibility("default")))
long long RAD_AR_FN(ar_park)(long long group) {
    std::lock_guard<std::mutex> lk(g_cache_mu);
    int prev_dev = -1;
    const bool have_prev = (hipGetDevice(&prev_dev) == hipSuccess && prev_dev >= 0);
    long long freed = 0;
    for (CacheSlot& s : g_cache) {
        if (s.key.group != group || !s.in || s.in->parked) continue;
        ArInst* in = s.in;
        if (!in->scratch_bytes && !in->locpack_bytes && !in->stage_bytes &&
            (in->host || !in->my_scratch) && !in->locpack && !in->my_stage)
            continue;
        if (in->dev >= 0) (void)hipSetDevice(in->dev);
        if (!in->host && in->my_scratch) {
            RAD_AR_FN(ar_ipc_free)(in->my_scratch);
            in->my_scratch = 0;
            freed += in->scratch_bytes;
        }
        if (in->locpack) {
            RAD_AR_FN(ar_ipc_free)(in->locpack);
            in->locpack = 0;
            freed += in->locpack_bytes;
        }
        if (in->my_stage) {
            RAD_AR_FN(ar_ipc_free)(in->my_stage);
            in->my_stage = 0;
            freed += in->stage_bytes;
        }
        if (!in->host) {
            for (int j = 0; j < RAD_AR_SYM(MAX_PEERS); ++j) in->peer_scratch[j] = 0;
        }
        in->parked = 1;
    }
    if (have_prev) (void)hipSetDevice(prev_dev);
    return freed;
}

extern "C" __attribute__((visibility("default")))
long long RAD_AR_FN(ar_parked_bytes)(long long group, int dev) {
    std::lock_guard<std::mutex> lk(g_cache_mu);
    long long total = 0;
    for (const CacheSlot& s : g_cache) {
        if (s.key.group == group && s.in && s.in->parked && (dev < 0 || s.in->dev == dev))
            total += (long long)s.in->scratch_bytes + s.in->locpack_bytes + s.in->stage_bytes;
    }
    return total;
}

extern "C" __attribute__((visibility("default")))
int RAD_AR_FN(ar_restore)(long long group) {
    std::lock_guard<std::mutex> lk(g_cache_mu);
    std::vector<CacheSlot*> slots;
    for (CacheSlot& s : g_cache) {
        if (s.key.group == group && s.in && s.in->parked) slots.push_back(&s);
    }
    if (slots.empty()) return RAD_OK;

    int prev_dev = -1;
    const bool have_prev = (hipGetDevice(&prev_dev) == hipSuccess && prev_dev >= 0);
    auto restore_dev = [&] {
        if (have_prev) (void)hipSetDevice(prev_dev);
    };
    auto rollback = [&] {
        for (CacheSlot* s : slots) {
            ArInst* in = s->in;
            if (in->dev >= 0) (void)hipSetDevice(in->dev);
            if (!in->host && in->my_scratch) {
                RAD_AR_FN(ar_ipc_free)(in->my_scratch);
                in->my_scratch = 0;
            }
            if (in->locpack) {
                RAD_AR_FN(ar_ipc_free)(in->locpack);
                in->locpack = 0;
            }
            if (in->my_stage) {
                RAD_AR_FN(ar_ipc_free)(in->my_stage);
                in->my_stage = 0;
            }
            if (!in->host) {
                for (int j = 0; j < RAD_AR_SYM(MAX_PEERS); ++j) in->peer_scratch[j] = 0;
            }
            in->parked = 1;
        }
        restore_dev();
    };

    /* Pass 1: re-allocate this rank's VRAM buffers on each instance's owning device. */
    int rc = RAD_OK;
    for (CacheSlot* s : slots) {
        ArInst* in = s->in;
        if (in->dev < 0 || hipSetDevice(in->dev) != hipSuccess) {
            rc = RAD_E_DEVICE;
            break;
        }
        try {
            if (!in->host && in->scratch_bytes > 0)
                in->my_scratch = RAD_AR_FN(ar_ipc_alloc)(in->scratch_bytes, 1, nullptr, nullptr);
            if (in->locpack_bytes > 0)
                in->locpack = RAD_AR_FN(ar_ipc_alloc)(in->locpack_bytes, 0, nullptr, nullptr);
            if (in->stage_bytes > 0)
                in->my_stage = RAD_AR_FN(ar_ipc_alloc)(in->stage_bytes, 0, nullptr, nullptr);
        } catch (const std::bad_alloc&) {
            rc = rad_ar_caught("ar_restore", "out of memory", RAD_E_NOMEM);
            break;
        } catch (const std::exception& e_) {
            const char* msg = e_.what();
            const bool oom = msg && (std::strstr(msg, "out of memory") ||
                                     std::strstr(msg, "OutOfMemory"));
            rc = rad_ar_caught("ar_restore", msg, oom ? RAD_E_NOMEM : RAD_E_DEVICE);
            break;
        } catch (...) {
            rc = rad_ar_caught("ar_restore", "unknown exception", RAD_E_DEVICE);
            break;
        }
    }
    if (rc != RAD_OK) {
        rollback();
        return rc;
    }

    /* Pass 2: rebuild peer_scratch[] for every non-host instance in ascending rank order. */
    for (CacheSlot* s : slots) {
        ArInst* in = s->in;
        if (in->host) continue;
        if (in->scratch_bytes > 0 && !in->my_scratch) {
            rollback();
            return RAD_E_STATE;
        }
        int j = 0;
        for (int r = 0; r < in->world; ++r) {
            if (r == in->rank) continue;
            long peer_sc = 0;
            bool found = false;
            for (CacheSlot* p : slots) {
                if (p->key.world == s->key.world &&
                    p->key.dtype == s->key.dtype &&
                    p->key.numel == s->key.numel &&
                    p->key.host  == s->key.host  &&
                    p->key.whole == s->key.whole &&
                    p->key.rank  == r &&
                    p->in) {
                    peer_sc = p->in->my_scratch;
                    found = true;
                    break;
                }
            }
            if (!found || !peer_sc) {
                rollback();
                return RAD_E_STATE;
            }
            in->peer_scratch[j++] = peer_sc;
        }
        if (j != in->world - 1) {
            rollback();
            return RAD_E_STATE;
        }
    }

    for (CacheSlot* s : slots) s->in->parked = 0;
    restore_dev();
    return RAD_OK;
}

/* Whether an init is one of the windowed ones - the row's half of the two gates. */
extern "C" int RAD_AR_FN(ar_init_windows)(RadInitFn init) {
    return init == RAD_AR_FN(rad_ar_win_init)         || init == RAD_AR_FN(rad_ar_win_host_init) ||
           init == RAD_AR_FN(rad_ar_ln_win_init)      || init == RAD_AR_FN(rad_ar_ln_win_host_init) ||
           init == RAD_AR_FN(rad_ar_hc_wide_win_init) || init == RAD_AR_FN(rad_ar_hc_wide_win_host_init);
}

extern "C" int RAD_AR_FN(rad_ar_wres_write_4rank)(const RadArgs*, RadStream);
extern "C" int RAD_AR_FN(ar_row_decl_ok)(RadInitFn init, RadLaunchFn launch) {
    if (!RAD_AR_FN(ar_init_windows)(init)) return 1;
    return launch == RAD_AR_FN(rad_ar_oneshot_2rank_exact) ||
           launch == RAD_AR_FN(rad_ar_oneshot_2rank_wht6) ||
           launch == RAD_AR_FN(rad_ar_gather_2rank) ||
           launch == RAD_AR_FN(rad_ar_gather_4rank) ||
           launch == RAD_AR_FN(rad_ar_oneshot_3rank_exact) ||
           launch == RAD_AR_FN(rad_ar_oneshot_4rank_exact) ||
           launch == RAD_AR_FN(rad_ar_twoshot_4rank_exact) ||
           launch == RAD_AR_FN(rad_ar_wres_write_4rank) ||
           launch == RAD_AR_FN(rad_ar_rmsnorm_quant_fp8) ||
           launch == RAD_AR_FN(rad_ar_rmsnorm_had_quant_i8g) ||
           launch == RAD_AR_FN(rad_ar_rmsnorm_had_quant_i8g_4rank) ||
           launch == RAD_AR_FN(rad_ar_rmsnorm_post_had_quant_i8g_2rank) ||
           launch == RAD_AR_FN(rad_ar_rmsnorm_post_had_quant_i8g_4rank) ||
           launch == RAD_AR_FN(rad_ar_rmsnorm_quant_i8) ||
           launch == RAD_AR_FN(rad_ar_rmsnorm_quant_i8g) ||
           launch == RAD_AR_FN(rad_ar_rmsnorm_quant_i8_4rank);
}
#endif

#undef RAD_AR_SYM
#undef RAD_AR_FN
#undef RAD_AR_CAT
#undef RAD_AR_CAT2

#endif /* RAD_AR_ENTRY_H */
