/* cputail_state.h -- the CPU tail's host state, held by the Ctx (Ctx::ct_). See cputail.h. */
#pragma once
#include "cputail.h"

#include <atomic>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <vector>

/* RAD_NOINIT marks a local array of the workers' hot loops that the code fills before it reads any
 * of it. The host build's -ftrivial-auto-var-init=zero (CMakeLists.txt) would otherwise clear it
 * each time its scope is entered, which in the item loops is once an item. Each use says why the
 * array is written first. Empty where the compiler lacks the attribute (it lacks the flag too). */
#if defined(__has_attribute)
#if __has_attribute(uninitialized)
#define RAD_NOINIT __attribute__((uninitialized))
#endif
#endif
#ifndef RAD_NOINIT
#define RAD_NOINIT
#endif

struct RadCpuTail;   /* abi/rad_runtime.h */

namespace rad {

struct WeightInfo;   /* core/rad_core.h */
struct CtKernel;
struct CtFormat;
struct CtState;

/* What a format's kernels need to know about a layer beyond the job's pointers, read by ct_bind
 * from the weights' stored forms (CtFormat::bind_part) and the same for every expert of the layer. */
struct CtFmtParams {
    uint32_t gu_word = 0;             /* trellis: the gate_up codes' IQR form word (rad_gpu_iqr.h) */
    uint32_t dn_word = 0;             /* reserved: the down weight's form */
};

/* A routed layer as the tail knows it: its class widths and whether its map is bound. */
struct CtLayer {
    CtFmtParams fp;                   /* set by the first expert ct_bind accepts */
    bool    fp_set = false;
    std::vector<int32_t> slots;       /* the weight tables its four parts live in */
    int64_t wq[2] = { 0, 0 };
    int64_t wmax = 0;
    int64_t n_ok = 0;                 /* experts the bound map lets the CPU serve */
    int32_t format = 0;               /* RAD_CPU_TAIL_FMT_* the layer was bound as */
    bool    bound = false;
    bool    seen = false;
    int     unready = 0;              /* posts that found a GEMM table not made yet */
};

/* Posts a layer may wait for its tables before the rank says so. */
constexpr int kCtWaitWarn = 64;

/* Of the tables that list one weight, newest first (n of them), the oldest one made, or -1 when none
 * is: the weight's entry in a made table is kept current by the mover. */
inline int ct_pick_made(const bool* made, int n) {
    for (int i = n - 1; i >= 0; --i)
        if (made[i]) return i;
    return -1;
}

struct CtState {
    int      rank = 0;
    int      nthr = 0;
    std::vector<int> cpus;             /* default placement: worker id -> CPU (-1: unpinned); empty: none */
    int      cap = kCtMaxJobs;
    int      check = 0;
    /* RADIANCE_CPU_TAIL_RESCUE=1 (off by default): serve formats that have no on-card recompute
     * yet (CtFormat::card_fallback false); it is opt-in because a late CPU then fails the running
     * requests instead of being covered by the card. The merge waits for the CPU up to
     * `rescue_limit` ticks and, past it, copies nothing and recomputes nothing: the rows are
     * missing, CtStats::lost says so, and the step loop fails every running request (ct_poll).
     * `no_fb` is whether the layer posted last is of such a form: its merge is issued without the
     * fallback's buffer. */
    int      rescue = 0;
    int      no_fb = 0;
    unsigned long long rescue_limit = 0;
    /* The reasons a layer or an expert stayed on the card that this rank has logged, a bit
     * each (ct_post_refusal's numbers, then Ctx::ct_post's and Ctx::ct_bind's own): each is
     * said once. */
    uint32_t told = 0;
    CtPools  pools{};
    /* Pinned host memory (same address on the card). */
    CtBox*    box = nullptr;
    uint32_t* done = nullptr;          /* its own 64-byte line */
    uint16_t* plane = nullptr;         /* [kCtMaxSlots][kCtMaxEmbd] bf16, by edn row */
    void**    maps = nullptr;          /* [kCtMaxLayers][kCtMaxNe][4]: table entry addresses */
    CtStats*  hst = nullptr;
    /* Device. */
    CtCtl*    ctl = nullptr;
    float*    fb = nullptr;            /* the merge fallback's gate_up rows */
    std::vector<CtLayer> layers;

    /* The workers. Thread 0 waits for the mailbox and lays out the work; all of them run it. */
    std::vector<std::thread> thr;
    bool     started = false;          /* workers spawned (at the first bound layer) */
    std::atomic<bool>        stop{ false };
    /* Set only by thread 0 right before bumping `go` on exit so helpers never deadlock at a
     * barrier during an in-flight layer and never sleep for the 1 s futex timeout on shutdown. */
    std::atomic<bool>        go_stop{ false };
    alignas(64) std::atomic<uint32_t> go{ 0 };
    /* Idle blocking: thread 0 polls the mailbox only while steps are being issued (Ctx::ct_kick);
     * past `idle_ns` without a step it sleeps on the `kick` futex, and the helpers past `idle_ns`
     * without work sleep on `go`'s. */
    alignas(64) std::atomic<uint32_t> kick{ 0 };
    std::atomic<int>      t0_sleeping{ 0 };
    /* Set by the step loop's idle branch (Ctx::ct_idle: nothing issued, everything collected, so no
     * mailbox can come), cleared by every step issued (Ctx::ct_kick). Thread 0 sleeps only after
     * the engine has been idle for idle_ns: a time since the last host event is no proof, because
     * the card can run queued work (a long prefill chunk) far past it. */
    std::atomic<int>      eng_idle{ 1 };
    std::atomic<uint64_t> idle_since_ns{ 0 };
    std::atomic<int>      sleepers{ 0 };
    std::atomic<uint64_t> last_go_ns{ 0 };
    uint64_t idle_ns = 50000000ull;
    /* RADIANCE_CPU_TAIL_TEST_STALL: one stall of rank 0's workers on this layer, `stall_ms` long
     * (0: 500 ms past the limit the layer's merge has, ct_late_ms). */
    int      stall_layer = -1;
    uint64_t stall_after = 20000;
    int      stall_ms = 0;
    bool     stalled = false;
    bool     dead_told = false;
    /* Shared per-engine dead flag across TP ranks of the same engine (keyed by Registry*), so one
     * engine's timeout switch-off disables its sibling ranks without poisoning unrelated engines. */
    const void* group_key = nullptr;
    std::shared_ptr<std::atomic<int>> group_dead;
    /* The merge's watchdog (wall-clock ticks) and device wall-clock rate in kHz (ticks per ms);
     * the events before the tail switches off and the events the host has reported. */
    unsigned long long wall_khz = 100000ull;
    unsigned long long limit = 200000000ull;
    int      max_timeouts = 3;
    unsigned long long told_timeouts = 0;
    uint32_t told_lost = 0;             /* CtStats::lost at the last poll */
    /* Thread 0's futex sleeps, and those it left with a mailbox already waiting (a late wake). */
    uint64_t t0_sleeps = 0, t0_late = 0;
    alignas(64) std::atomic<uint64_t> bar{ 0 };
    alignas(64) std::atomic<uint64_t> items[3] = {};
    uint64_t base[3] = { 0, 0, 0 };
    int      n_items[3] = { 0, 0, 0 };

    /* The layer being worked (written by thread 0 before `go`). */
    int      n_jobs = 0, rows = 0, top_k = 0, layer = 0, n_embd = 0, a_group = 128;
    const CtKernel* kern = nullptr;       /* the layer's kernels (written by thread 0 before `go`) */
    int             gu_chunk = 32, dn_chunk = 64;   /* and its items' rows */
    CtFmtParams     fp;                   /* and the layer's format parameters */
    int64_t  wq[2] = { 0, 0 }, wmax = 0;
    /* The layer's strides, from its format (CtFormat): a row of activation codes, of their scales,
     * of the second projection's inputs, of the first projection's outputs. The int8 form's are the
     * kCtMax* widths, as before. */
    uint64_t nan_codes = 0;               /* NaN activation codes seen (CtFormat::scan_act), total */
    bool     nan_said = false;            /* and said once */
    int      gu_mult = 2;                 /* gate_up rows a class column: 2 gated, 1 ungated */
    int      a_str = kCtMaxEmbd, a_sc_str = kCtMaxEmbd / 128;
    int      q_str = kCtMaxFf, q_bias_str = kCtMaxFf / 8, q_sc_str = kCtMaxFf / 128;
    int      g_str = 2 * kCtMaxFf;
    void   (*epi)(CtState& x, int64_t ti, int64_t fc) = nullptr;
    /* The epilogue by columns (CtFormat::epi_part): null, or the function, its columns an item and the
     * items a tail row (the widest class's). */
    void   (*epi_part)(CtState& x, int64_t ti, int64_t fc, int64_t c0, int64_t c1) = nullptr;
    int      epi_chunk = 0, epi_per = 1;
    CtJob    jobs[kCtMaxJobs];
    int32_t  job_ti[kCtMaxJobs + 1];      /* first tail index of each job */
    int32_t  item0[3][kCtMaxJobs + 1];    /* first item of each job, per phase */
    int32_t  ti_tok[kCtMaxSlots], ti_row[kCtMaxSlots], ti_job[kCtMaxSlots];
    int      n_tail = 0;

    /* Scratch: the pass's activation rows prepared for the kernels (signed codes + per-lane 128*sum(a)
     * bias so unsigned-biased weights (w ^ 0x80) never overflow int8_t(-128)), the gate_up output,
     * and the down input. */
    std::vector<int8_t>   a_q;         /* [kCtMaxRows][kCtMaxEmbd] */
    std::vector<int32_t>  a_bias;      /* [kCtMaxRows][kCtMaxEmbd / 8] (16 lanes per 128-block) */
    std::vector<float>    a_sc;        /* [kCtMaxRows][kCtMaxEmbd / 128] */
    std::vector<float>    gbuf;        /* [kCtMaxSlots][2 * kCtMaxFf] */
    std::vector<int8_t>   q_q;         /* [kCtMaxSlots][kCtMaxFf] */
    std::vector<int32_t>  q_bias;      /* [kCtMaxSlots][kCtMaxFf / 8] */
    std::vector<float>    q_sc;        /* [kCtMaxSlots][kCtMaxFf / 128] */

    /* Counters, thread 0's. */
    uint64_t n_layers = 0, n_jobs_tot = 0, n_rows_tot = 0, bytes_tot = 0;
    double   busy_us = 0;
    uint64_t last_log_ns = 0;
};

/* ---- the format interface ---------------------------------------------------------------------
 *
 * A routed layer's expert format (RadCpuTail::format) selects a CtFormat (what the layer may be,
 * how its weights bind and where it stops) and, with the host's level, a CtKernel (the three
 * functions the workers call). The int8 rotated form is the first entry of both tables; a new
 * format adds its entries beside it in its own file and a line to ct_find_kernel / ct_find_format
 * (cputail.cpp). Levels are ct_isa()'s numbers, and kCtLvScalar is the plain C++ reference, asked
 * for with RADIANCE_CPU_TAIL_ISA=scalar and never chosen on its own. */
constexpr int kCtLvScalar = 4;
constexpr int kCtChunkMax = 128;      /* weight rows a worker item: the largest chunk a format may ask for */

/* The pass's activation rows as a kernel sees them: signed codes, per-lane bias (the VNNI levels')
 * and f32 scales a 128 (or 256, `ash` 1) of K, for `nr` rows. */
struct CtRows {
    const int8_t* const*  aq;
    const int32_t* const* abias;
    const float* const*   asc;
    int                   nr;
    int                   ash;
};
/* Prepares one activation row (n a multiple of 128): copies its codes and makes the level's bias. */
using CtPrepFn = void (*)(const int8_t* q, int n, int8_t* dst_q, int32_t* bias);
/* Weight rows [n0, n1) of a job's projection, `N` rows in all and a contraction of `K`, against every
 * row in `a`: out[r * kCtChunkMax + (n - n0)], f32 before the caller's rounding. gate_up has N = 2 *
 * the class width and K = n_embd; down has N = n_embd and K = the class width. A kernel reads
 * `jb.gu`/`gus` or `jb.dn`/`dns` as its format's bytes. n0 is a multiple of 16. */
using CtRowsFn = void (*)(const CtJob& jb, int64_t n0, int64_t n1, int64_t N, int64_t K,
                          const CtRows& a, const CtFmtParams& fp, float* out);

struct CtKernel {
    int         format;     /* RAD_CPU_TAIL_FMT_* */
    int         level;      /* ct_isa()'s numbers, or kCtLvScalar */
    const char* name;
    CtPrepFn    prep;
    CtRowsFn    gu, dn;
};

/* What a format is, apart from its level. */
struct CtFormat {
    int         format;
    const char* name;
    bool        card_fallback;   /* the merge kernel can recompute a late job on the card */
    int64_t     max_ff;          /* widest class slice an expert may have (0: kCtMaxFf) */
    int64_t     max_embd;        /* widest n_embd (0: kCtMaxEmbd) */
    int         gu_chunk, dn_chunk;   /* weight rows a worker item of each projection (<= kCtChunkMax, a
                                         multiple of 16): a format whose rows are tied to a tile or a
                                         run takes the whole run, so no item re-reads its neighbour */
    /* Whether weight `part` (0 gate_up codes, 1 gate_up scales, 2 down codes, 3 down scales) of an
     * expert whose class width is `fc` and whose n_embd is `embd` is stored as the kernels read it:
     * 0 when so, else a reason number (2 laid out for another kernel, 3 another dtype, 4 another
     * size) and in `why` what was found and what the CPU reads. `fp` receives the parameters the
     * kernels need from this weight (a part that has none leaves its fields alone). */
    int       (*bind_part)(const WeightInfo& wi, int part, int64_t fc, int64_t embd, CtFmtParams* fp,
                           std::string* why);
    /* What differs between forms beyond the kernels. Every field 0 / null is the int8 rotated, gated
     * silu form, so a format that leaves them out is unchanged. */
    int         a_group;         /* the first projection's activation scale group, the only one the
                                    format reads (0: the post's, 128 or 256) */
    int         q_group;         /* the second projection's (0: 128) */
    int         gu_mult;         /* gate_up rows a class column: 1 ungated (0: 2, gate and up) */
    int         act_mul;         /* bytes an element of a prepared activation row (0: 1) */
    /* Between the projections, for tail row `ti` with class width `fc`: reads x.gbuf's row (f32 from
     * the first projection, rounded as the card stores it) and leaves the second projection's input
     * in x.q_q / x.q_bias / x.q_sc (null: silu(gate) * up, the rotation and the int8 quantiser). */
    void      (*epi)(CtState& x, int64_t ti, int64_t fc);
    /* Bytes of weights one expert of class width `fc` reads (null: the int8 form's), for the log. */
    int64_t   (*expert_bytes)(int64_t fc, int64_t embd);
    /* Looks at one activation row as the post copied it (`q` the n codes, `sc` its scales, already
     * copied): returns the number of codes the card's matrix unit turns into NaN, and sets the
     * scale of each one's group to NaN so the CPU's outputs carry it as the card's do (null: none). */
    int       (*scan_act)(const int8_t* q, int n, float* sc);
    /* For a format whose epilogue is local to `epi_chunk` columns (a multiple of its q_group and of
     * 128): the epilogue of columns [c0, c1) of tail row `ti`, c0 a multiple of epi_chunk, leaving
     * what `epi` leaves for those columns. The workers then take a tail row epi_chunk columns an item
     * instead of one worker a row (0 / null: `epi`, the whole row). */
    int         epi_chunk;
    void      (*epi_part)(CtState& x, int64_t ti, int64_t fc, int64_t c0, int64_t c1);
};
const CtFormat* ct_find_format(int format);
/* The kernel for `format` at the host's level `isa` (ct_isa()): the exact level when the format has
 * one; the plain AVX2 entry (3) on a host with a VNNI level (1, 2) that the format has no
 * kernel of its own for; null otherwise. */
const CtKernel* ct_find_kernel(int format, int isa);
/* The per-format kernel tables, each in its file. */
const CtKernel* ct_int8_kernels(int* n);
const CtKernel* ct_trellis_kernels(int* n);
const CtFormat* ct_trellis_format(int format);   /* null unless `format` is its */
const CtKernel* ct_mxfp4_kernels(int* n);        /* cputail_mxfp4_ct.cpp */
const CtFormat* ct_mxfp4_format(int format);     /* null unless `format` is its */

/* One worker of the pool (cputail.cpp): `id` 0 waits for the mailbox and lays out the layer, all
 * of them compute it; returns once `stop` is set. Ctx::ct_post starts them; tests drive the pool
 * on a state of their own. Needs ct_isa() > 0 for non-empty layers (rows > 0 or n_jobs > 0). */
void ct_worker(CtState& x, int id);

/* Stops and joins all workers in `x`, waking sleeping threads without waiting for idle timeouts. */
void ct_stop_workers(CtState& x);

/* Why Ctx::ct_post leaves a layer on the card before binding it: 0 when `d` is within every limit
 * the post, the workers and the merge's on-card fallback hold a layer to, else the number of the
 * first one it breaks (1..kCtPostLimits, in ct_post's order), and with `why` a line naming that
 * limit and the values. The post says each number once a rank. */
constexpr int kCtPostLimits = 15;
int ct_post_refusal(const RadCpuTail& d, std::string* why);

/* Ctx::ct_post's record of what Ctx::ct_bind found: `all` false is a table not made yet, and the
 * layer stays unbound, to be bound at a later issue. Otherwise the layer is bound for good with
 * `n_ok` experts the CPU can serve: what decides that is declared, so it does not change. */
void ct_layer_bind(CtLayer& L, bool all, int64_t n_ok);
/* Whether the layer is posted. One whose map serves no expert is not: posting it would only take
 * the routed GEMM's fused form away and add the post and the merge, for nothing. */
inline bool ct_layer_posts(const CtLayer& L) { return L.bound && L.n_ok > 0; }

/* CPU core to pin worker `id` of `rank` (`nthr` workers per rank) to under RADIANCE_CPU_TAIL_CPU0
 * (`base`: rank r takes base + r * nthr on), or -1 to leave unpinned: also when `base < 0`, because
 * the default placement is ct_place_cpus. `ncpus > 0` is the host's online CPU count. */
int ct_worker_cpu(int rank, int nthr, int id, int base, int ncpus);

/* The kernels the workers run: 2 AVX-512 F/BW/VNNI, 1 AVX2 + FMA + AVX-VNNI (256-bit), 3 AVX2 + FMA
 * without VNNI (picked only when neither VNNI level exists), 0 none (the tail stays off), 4
 * kCtLvScalar (never picked: only RADIANCE_CPU_TAIL_ISA=scalar asks for it, for the formats that
 * have a plain C++ reference kernel).
 * RADIANCE_CPU_TAIL_ISA=avx512, avx2 (the AVX-VNNI level), avx2-plain or scalar asks for one (0 if
 * the host lacks it). */
int ct_isa();

/* Test entry: out[r] = sum over the nb 128-blocks of dot(a[r], w) * asc[r][0] * bf16 ws[b] on kernel
 * level `isa` (as ct_isa()), preparing the activation rows as the pass does. The host must have it. */
void ct_dot_test(int isa, const int8_t* w, const uint16_t* ws, int nb, const int8_t* const* a,
                 const float* const* asc, int nr, float* out);

/* "NUMA node of a card" from its PCI address ("0000:05:00.0"), -1 when sysfs has none. */
int ct_pci_numa_node(const std::string& bus);

/* "0-3,8,10-11" -> {0,1,2,3,8,10,11}; stops at the first malformed entry. */
std::vector<int> ct_parse_cpulist(const std::string& s);

/* What the default placement needs to know about the host. */
struct CtTopo {
    std::vector<int> allowed;        /* CPUs the process may run on (sched_getaffinity) */
    int              node = -1;      /* NUMA node of the rank's card, -1 when unknown */
    std::vector<int> node_cpus;      /* CPUs of that node */
    std::map<int,int> core;          /* cpu -> lowest CPU of its core (SMT siblings share it) */
};

/* The CPUs for the `nthr` workers of the rank that is number `slot` among the ranks sharing the
 * card's node (0 for the first). Only allowed CPUs, on the card's node when it has any, one thread
 * a core before any SMT sibling, the node's first core left to the engine's own threads when more
 * than `nthr` cores exist, and a disjoint slice per slot. Fewer than `nthr` entries are -1 (left
 * unpinned). `how` gets the reason: "node N", "node N has no allowed CPU (remote)" or "node unknown". */
std::vector<int> ct_place_cpus(const CtTopo& t, int slot, int nthr, std::string* how);

/* Worker `id` of `rank` on `cpus` (a hybrid host's core list), or -1 past its end. */
int ct_worker_cpu_list(const std::vector<int>& cpus, int rank, int nthr, int id);

/* Converts watchdog milliseconds (clamped to [1, 5000]) and device wall-clock kHz (fallback 100000
 * when <= 0) into device wall-clock ticks, returning the effective kHz via `*eff_khz` if non-null. */
unsigned long long ct_watchdog_ticks(int watchdog_ms, int wall_khz,
                                     unsigned long long* eff_khz = nullptr);

/* Per-engine shared dead flag lifecycle and poll reconciliation (isolated per `key`, or private
 * when `key == nullptr`). `ct_poll_dead` returns true once when a sibling rank switched off first. */
std::shared_ptr<std::atomic<int>> ct_group_dead_acquire(const void* key);
void ct_group_dead_release(const void* key, std::shared_ptr<std::atomic<int>>& sp);
bool ct_poll_dead(CtState& x);

/* Logs the merges that timed out since the last call. True when the rows of one of them were computed
 * by nobody (CtStats::lost): what the step sampled from them must not reach a client. */
bool ct_poll_timeouts(CtState& x);

/* The milliseconds that make the workers late for a layer of `format`: 500 past the limit its merge
 * has, the watchdog's or, for a form the card cannot recompute, the rescue limit. */
int ct_late_ms(const CtState& x, int format);

}  /* namespace rad */
