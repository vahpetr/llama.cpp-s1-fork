/* stage.cpp -- see stage.h, which states the ordering rule. */
#include "kvstream/stage.h"

#include "device/device.h"
#include "kvstream/bind.h"
#include "runtime/wtab.h"
#include "sched/mem_iface.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <unordered_map>

namespace rad {

namespace {
/* What the pass staged, reported at the next pass's start. */
struct PassStage {
    uint64_t layers = 0, bytes = 0;
    int64_t  tokens = 0, ctx = 0, live_row = 0;   /* live_row: the history one layer reads */
    int64_t  bound_blocks = 0;                    /* blocks a layer's copy covers, the gaps it joins included */
    int64_t  runs = 0;                            /* ranges a layer's list carries */
    int      phase = -1;
};

/* A staged layer's copy: ranges of its mirror row (by group-local position, not model layer) to
 * the same offsets from the pool base, where both views start. */
struct StageSrc {
    std::vector<uint64_t> src, dst, len;
    int64_t               bytes = 0;      /* the ranges' total */
};

/* The one list in flight per Ctx: the layer it fills and the ride it waits on. */
struct StagePipe {
    RadEvent done = nullptr;
    int      inflight = -1;    /* the layer the outstanding list fills */
    int      group = -1;
    void*    mark = nullptr;
    int64_t  bytes = 0;        /* what that list was told to move, for the pass's counter */
    uint64_t pass_id = 0;

    void clear() {
        inflight = -1;
        group    = -1;
        bytes    = 0;
        pass_id  = 0;
        mark     = nullptr;
    }

    ~StagePipe() {
        if (mark) {
            rad_ride_release(mark, nullptr, 0);
            mark = nullptr;
        }
        if (done) {
            rad_event_destroy(done);
            done = nullptr;
        }
        clear();
    }
};

/* Pinned host array of int32_t reused across Stage->Ring hand-offs so ring_prefill_from_mirror()
 * copies from pinned memory in a single rad_memcpy_list_async batch instead of pageable syncs. */
struct PinnedInts {
    int32_t* data = nullptr;
    size_t   cap  = 0;

    void release() {
        if (data) rad_dev_free(data, RAD_MEM_HOST_PINNED);
        data = nullptr;
        cap  = 0;
    }
    ~PinnedInts() { release(); }

    /* Grows to at least `need` elements, syncing `s` before freeing an older buffer so no
     * in-flight async copy reads freed memory. Sets `*grew = true` when reallocated. */
    bool ensure(size_t need, RadStream s, bool* grew) {
        *grew = false;
        if (need <= cap) return true;
        const int64_t bytes = (int64_t)need * (int64_t)sizeof(int32_t);
        int32_t* p = static_cast<int32_t*>(rad_dev_alloc(bytes, RAD_MEM_HOST_PINNED));
        if (!p) return false;
        if (data) {
            if (s) (void)rad_stream_sync(s);
            rad_dev_free(data, RAD_MEM_HOST_PINNED);
        }
        data = p;
        cap  = need;
        *grew = true;
        return true;
    }
};

/* Per-Ctx staging state, keyed by Ctx* rather than thread_local so Ctx::shutdown() on another
 * thread reliably drains and destroys its DMA event/ride before the host mirror is freed. */
struct StageState {
    int        last_layer = -1;
    int        last_group = -1;
    uint64_t   pass_id = 0;
    PassStage  pass;
    StagePipe  pipe;
    StageSrc   src;
    PinnedInts ramp;
    PinnedInts warm;
    std::vector<RadCopySeg> prefill_segs;
    bool       warned_ride = false;
};

std::mutex g_stage_mu;
std::unordered_map<const Ctx*, std::unique_ptr<StageState>> g_stages;

StageState* stage_state(const Ctx* c, bool create) {
    if (!c) return nullptr;
    std::lock_guard<std::mutex> lk(g_stage_mu);
    auto it = g_stages.find(c);
    if (it != g_stages.end()) return it->second.get();
    if (!create) return nullptr;
    auto st = std::make_unique<StageState>();
    StageState* p = st.get();
    g_stages.emplace(c, std::move(st));
    return p;
}

bool trace_stage() {
    static const bool on = std::getenv("RADIANCE_KV_STAGE_TRACE") != nullptr;
    return on;
}

/* Under RADIANCE_KV_STAGE_TRACE, one line per pass that staged: the bytes it moved against the
 * bytes of history it could read. */
void report_pass(const PassStage& ps) {
    if (!ps.layers || !trace_stage()) return;
    const double live = (double)ps.live_row * (double)ps.layers;
    RAD_INFO("kv streaming: stage pass phase=%d tokens=%lld ctx=%lld: %llu layers, %.1f MiB moved, "
             "%.1f MiB of live history (%.1fx), bound %lld blocks in %lld ranges",
             ps.phase, (long long)ps.tokens, (long long)ps.ctx,
             (unsigned long long)ps.layers, (double)ps.bytes / (1024.0 * 1024.0),
             live / (1024.0 * 1024.0), live > 0.0 ? (double)ps.bytes / live : 0.0,
             (long long)ps.bound_blocks, (long long)ps.runs);
}

/* A list handed over by arm_and_submit() is normally waited for by the next kvstage_wait or
 * consumed by kvstage_next, but a pass can end with one in flight. On the transition back to the
 * ring such a list, still writing base + 0, would land on the ring's layer-0 slots after the
 * refill the map reset causes, and `res` would call another layer's bytes resident. */
void stage_pipe_drain(Ctx* c, StageState& st, bool sync_stream) {
    if (st.pipe.inflight < 0) return;
    if (c && c->stream() && st.pipe.done) {
        (void)rad_event_wait(c->stream(), st.pipe.done);
        if (sync_stream) (void)rad_stream_sync(c->stream());
    }
    if (st.pipe.mark) rad_ride_release(st.pipe.mark, nullptr, 0);
    st.pipe.clear();
}

void ensure_stage_event(StagePipe& pipe) {
    if (!pipe.done && rad_event_create_local(&pipe.done) < 0) pipe.done = nullptr;
}

/* Wipe a streamed group's residency/reverse/state maps on `s`. Returns RAD_OK or the first
 * failing memset's negative status. */
int wipe_ring_maps(const RadKVStream* ks, int64_t blocks, int64_t layers, RadStream s,
                   const char* where) {
    const int r0 = rad_memset_async(ks->res, 0xff,
                                    layers * blocks * (int64_t)sizeof(int32_t), s);
    const int r1 = rad_memset_async(ks->slot_block, 0xff,
                                    layers * ks->slots * (int64_t)sizeof(int32_t), s);
    const int r2 = rad_memset_async(ks->slot_state, 0,
                                    layers * ks->slots * 2 * (int64_t)sizeof(int32_t), s);
    if (r0 < 0 || r1 < 0 || r2 < 0) {
        RAD_ERR("kvstream: residency-map clear failed%s (res=%d slot_block=%d slot_state=%d)",
                where, r0, r1, r2);
        return r0 < 0 ? r0 : (r1 < 0 ? r1 : r2);
    }
    return RAD_OK;
}

bool ring_prefill_from_mirror(Ctx* c, StageState& state, KVPoolBinding* kb, const RadKVStream* st,
                              int64_t block_size, bool* partial, int64_t* filled,
                              bool* identity,
                              const std::vector<KVStageRun>* override_runs = nullptr);
bool stage_src(Ctx* ctx, int group, const RadKVGroupBatch* kvb, int layer, StageSrc* o);
bool dma_stage(Ctx* c);
bool arm_and_submit(Ctx* c, StageState& st, int group, int layer, const StageSrc& s,
                    void* mark);

/* A pass visits its layers in order and may ask for one layer once per attention launch, so a
 * layer is staged once and a consecutive repeat is already done. */
void kvstage_begin_pass(StageState& st) {
    report_pass(st.pass);
    st.last_layer = -1;
    st.last_group = -1;
    st.pass = PassStage();
    ++st.pass_id;
}
}  /* namespace */

void kvstream_enter(Ctx* c, const RadBatch* b) {
    if (!c) return;
    if (b && b->enc != 0) return;
    StageState* stp = stage_state(c, b != nullptr);
    if (!stp) return;
    StageState& st = *stp;
    kvstage_begin_pass(st);
    stage_pipe_drain(c, st, /*sync_stream=*/false);
    if (!b) return;
    st.pass.tokens = b->n_tok;
    st.pass.ctx    = b->max_ctx_len;
    st.pass.phase  = b->phase;
    for (int i = 0; i < b->n_kv_groups; ++i) {
        if (!b->kv[i].stream) continue;
        KVPoolBinding* kb = c->kv_binding(b->kv[i].group);
        if (!kb || !kb->has_stage) continue;
        const bool was_dirty = kb->stage_dirty;
        const int64_t cov = b->kv[i].stream->covered;
        const KVView view =
            cov != 0 ? KVView::Ring : kv_pass_view(b->phase, b->n_tok, b->n_seq, b->n_spec);
        kv_binding_enter(*kb, view);
        const RadKVStream* ks = b->kv[i].stream;
        const int64_t bb     = ks->block_bytes;
        const int64_t blocks = bb > 0 ? ks->host_layer_stride / bb : 0;
        const int64_t layers = ks->host_layer_stride > 0
                                   ? ks->host_bytes / ks->host_layer_stride : 0;
        auto wipe_maps = [&]() -> bool {
            return wipe_ring_maps(ks, blocks, layers, c->stream(), "") == RAD_OK;
        };
        if (cov == 2 && kb->depth == 0) {
            /* In-ring covered prefill reset: wipe dirty/scrambled maps and restore only
             * pre-existing prefix blocks (if any) at block-id identity. Fresh prompts (ctx == 0)
             * copy zero bytes from the host mirror. */
            kb->handoff_runs.clear();
            kb->handoff_valid = false;
            if (blocks > 0 && layers > 0 && ks->slots > 0 && ks->slots < blocks) {
                stage_pipe_drain(c, st, /*sync_stream=*/false);
                bool ok = wipe_maps(), partial = false, ident = ok;
                kb->stage_dirty = !ok;
                if (!ok) rad_step_fail(c, "kvstream: residency-map clear failed");
                const std::vector<KVStageRun>* pre =
                    kb->has_copy_runs ? &kb->copy_runs : &kb->stage_runs;
                int64_t filled = 0;
                if (ok && pre && !pre->empty()) {
                    ok = ring_prefill_from_mirror(c, st, kb, ks, b->kv[i].block_size, &partial,
                                                  &filled, &ident, pre);
                    if (!ok && partial && !wipe_maps()) {
                        kb->stage_dirty = true;
                        rad_step_fail(c, "kvstream: residency-map clear failed");
                    }
                }
                if (IKVManager* kv = c->kv_iface()) {
                    const int32_t gi = (int32_t)b->kv[i].group;
                    if (ok && ident) {
                        kv->reset_stream_identity(gi);
                        kv->set_stream_gate(gi, true);
                    } else {
                        kv->set_stream_gate(gi, false);
                    }
                }
            } else {
                kb->stage_dirty = false;
            }
        } else if (was_dirty && kb->depth == 0) {
            if (blocks > 0 && layers > 0 && ks->slots > 0 && ks->slots < blocks) {
                /* A list of the pass that just ended lands before the refill, not after it. */
                stage_pipe_drain(c, st, /*sync_stream=*/false);
                bool ok = wipe_maps(), partial = false, ident = false;
                kb->stage_dirty = !ok;
                if (!ok) rad_step_fail(c, "kvstream: residency-map clear failed");
                int64_t filled = 0;
                if (ok && kb->handoff_valid) {
                    ok = ring_prefill_from_mirror(c, st, kb, ks, b->kv[i].block_size,
                                                  &partial, &filled, &ident);
                    if (!ok && partial && !wipe_maps()) {
                        kb->stage_dirty = true;
                        rad_step_fail(c, "kvstream: residency-map clear failed");
                    }
                }
                if (IKVManager* kv = c->kv_iface()) {
                    const int32_t gi = (int32_t)b->kv[i].group;
                    if (ok && filled > 0 && ident) {
                        kv->reset_stream_identity(gi);
                        kv->set_stream_gate(gi, true);
                    } else {
                        kv->set_stream_gate(gi, false);
                    }
                }
            } else {
                kb->stage_dirty = false;
            }
            kb->handoff_runs.clear();
            kb->handoff_valid = false;
        } else if (kb->depth == 1 && b->draft_pass == 0) {
            /* Entering Stage view from Ring view: wipe stale ring residency maps (`res[blk]`)
             * before any staged store runs so streamed store kernels do not see stale ring slots
             * `rs >= 0` from a prior request and overwrite historical block `rs` inside the stage
             * buffer (which is addressed by block id, not ring slot). */
            bool wiped = true;
            if (!kb->stage_dirty && blocks > 0 && layers > 0 && ks->slots > 0 && ks->slots < blocks) {
                wiped = wipe_maps();
                if (!wiped) {
                    if (IKVManager* kv = c->kv_iface())
                        kv->set_stream_gate((int32_t)b->kv[i].group, false);
                    rad_step_fail(c, "kvstream: residency-map clear failed");
                } else {
                    /* Ring maps are now wiped; mark stage_dirty immediately so kvstage_run does
                     * not issue a duplicate clear on fresh prompts (ctx == 0). */
                    kb->stage_dirty = true;
                }
            }
            if (wiped && dma_stage(c) && st.pipe.inflight < 0) {
                /* Pre-stage the first bound layer at pass start so its host->VRAM stage copy
                 * overlaps behind earlier layers instead of stalling at the first streamed layer. */
                int first = -1;
                for (int l = 0; l < (int)kb->layer_slot.size(); ++l)
                    if (c->kv_layer_index((int)b->kv[i].group, l) >= 0) { first = l; break; }
                if (first >= 0 && stage_src(c, (int)b->kv[i].group, &b->kv[i], first, &st.src) &&
                    st.src.bytes > 0) {
                    if (kb->handoff_pass_id != st.pass_id) {
                        kb->handoff_runs = kb->stage_runs;
                        kb->handoff_valid = b->n_out > 0;
                        kb->handoff_pass_id = st.pass_id;
                    }
                    kb->stage_dirty = true;
                    ensure_stage_event(st.pipe);
                    void* mark = nullptr;
                    if (st.pipe.done && rad_ride(c->stream(), &mark) == RAD_OK) {
                        if (!arm_and_submit(c, st, (int)b->kv[i].group, first, st.src, mark))
                            rad_ride_release(mark, nullptr, 0);
                    }
                }
            }
        }
        /* The history one layer can read, up to the longest sequence's end, for the report. */
        if (kb->stage.bytes > 0 && b->kv[i].block_size > 0 && b->kv[i].stream->block_bytes > 0) {
            const int64_t reach = b->max_ctx_len + b->max_q_len;
            const int64_t live_blocks = (reach + b->kv[i].block_size - 1) / b->kv[i].block_size;
            const int64_t row = std::min(live_blocks * b->kv[i].stream->block_bytes, kb->stage.bytes);
            if (row > st.pass.live_row) st.pass.live_row = row;
            int64_t staged = 0;
            for (const KVStageRun& r : kb->stage_runs) staged += r.bytes;
            const int64_t bound = staged / b->kv[i].stream->block_bytes;
            if (bound > st.pass.bound_blocks) st.pass.bound_blocks = bound;
            if ((int64_t)kb->stage_runs.size() > st.pass.runs) st.pass.runs = (int64_t)kb->stage_runs.size();
        }
    }
}

void kvstream_runs(const std::vector<const std::vector<int32_t>*>& tables, int64_t block_bytes,
                   std::vector<KVStageRun>* out) {
    out->clear();
    if (block_bytes <= 0) return;
    using Run = std::pair<int64_t, int64_t>;   /* [first, end) in blocks */
    thread_local std::vector<Run> r, m, j;
    thread_local std::vector<int64_t> gaps;
    r.clear();
    /* Runs of consecutive ids in table order: an allocator that hands out ascending ids makes a
     * long table a few runs, so the sort below is over runs, not entries. */
    for (const std::vector<int32_t>* t : tables) {
        if (!t) continue;
        for (const int32_t id : *t) {
            if (id < 0) continue;
            if (!r.empty() && r.back().second == id) ++r.back().second;
            else r.emplace_back((int64_t)id, (int64_t)id + 1);
        }
    }
    if (r.empty()) return;
    std::sort(r.begin(), r.end());
    m.clear();
    for (const Run& x : r) {
        if (!m.empty() && x.first <= m.back().second + kStageGapBlocks)
            m.back().second = std::max(m.back().second, x.second);
        else
            m.push_back(x);
    }
    if ((int64_t)m.size() > kStageMaxRuns) {
        /* Join across the smallest gaps: close exactly `cut` gaps so tied gaps at the threshold
         * do not collapse the remaining runs into a single span. */
        gaps.clear();
        for (size_t i = 1; i < m.size(); ++i) gaps.push_back(m[i].first - m[i - 1].second);
        const size_t cut = m.size() - (size_t)kStageMaxRuns;
        std::nth_element(gaps.begin(), gaps.begin() + (ptrdiff_t)(cut - 1), gaps.end());
        const int64_t th = gaps[cut - 1];
        size_t less = 0;
        for (const int64_t g : gaps) less += g < th;
        size_t ties = cut - less;
        j.clear();
        for (const Run& x : m) {
            if (!j.empty()) {
                const int64_t gap = x.first - j.back().second;
                if (gap < th) {
                    j.back().second = x.second;
                    continue;
                }
                if (gap == th && ties > 0) {
                    --ties;
                    j.back().second = x.second;
                    continue;
                }
            }
            j.push_back(x);
        }
        m.swap(j);
    }
    for (const Run& x : m)
        out->push_back(KVStageRun{ x.first * block_bytes, (x.second - x.first) * block_bytes });
}

void kvstream_step_runs(const KVManager& kv, const RadBatch* b, const std::vector<uint64_t>* seqs,
                        std::vector<std::vector<KVStageRun>>* runs,
                        const std::vector<int32_t>* seq_ctx,
                        std::vector<std::vector<KVStageRun>>* copy_runs) {
    const size_t ng = (size_t)std::max(0, (int)kv.n_groups());
    runs->resize(ng);
    if (copy_runs) copy_runs->resize(ng);
    const bool stages = b && kv_pass_view(b->phase, b->n_tok, b->n_seq, b->n_spec) == KVView::Stage;
    thread_local std::vector<const std::vector<int32_t>*> tables;
    thread_local std::vector<std::vector<int32_t>> prev_slices;
    thread_local std::vector<const std::vector<int32_t>*> prev_tables;
    for (int g = 0; g < kv.n_groups(); ++g) {
        std::vector<KVStageRun>& out = (*runs)[(size_t)g];
        out.clear();
        if (copy_runs) (*copy_runs)[(size_t)g].clear();
        const RadKVStream* st = kv.stream_view(g);
        if (!st || st->block_bytes <= 0) continue;
        bool cov_reset = false;
        if (b && b->kv) {
            for (int bi = 0; bi < b->n_kv_groups; ++bi)
                if (b->kv[bi].group == g && b->kv[bi].stream && b->kv[bi].stream->covered == 2) {
                    cov_reset = true;
                    break;
                }
        }
        if (stages && seqs) {
            tables.clear();
            for (const uint64_t q : *seqs) tables.push_back(&kv.block_table(q, g));
            kvstream_runs(tables, st->block_bytes, &out);
            if (copy_runs) {
                if (cov_reset) {
                    /* covered == 2 resets the group-wide VRAM ring validity invariant
                     * (stage_dirty = false, stream_gate = true, stream_identity = true). Unless
                     * this single cold prompt owns every held block in the group, restore all
                     * held blocks below held_top_blocks so prefix-cached and non-batch sequences
                     * remain valid at block-id identity in VRAM. */
                    const int64_t top = kv.held_top_blocks(g);
                    const bool lone_cold =
                        seqs->size() == 1 && seq_ctx && seq_ctx->size() == 1 &&
                        (*seq_ctx)[0] == 0 &&
                        (int64_t)kv.block_table((*seqs)[0], g).size() == kv.held_blocks(g);
                    if (!lone_cold && top > 0)
                        (*copy_runs)[(size_t)g].push_back(KVStageRun{ 0, top * st->block_bytes });
                } else if (seq_ctx && seq_ctx->size() == seqs->size()) {
                    const KVGroupPlan* gp = kv.plan(g);
                    const int64_t bs = (gp && gp->block_size > 0) ? gp->block_size : 1;
                    prev_slices.resize(seqs->size());
                    prev_tables.clear();
                    for (size_t si = 0; si < seqs->size(); ++si) {
                        const auto& bt = kv.block_table((*seqs)[si], g);
                        const int64_t prev_tok = (*seq_ctx)[si];
                        const int64_t prev_b = prev_tok > 0 ? (prev_tok + bs - 1) / bs : 0;
                        const size_t take = (size_t)std::min<int64_t>((int64_t)bt.size(), prev_b);
                        prev_slices[si].assign(bt.begin(), bt.begin() + (ptrdiff_t)take);
                        if (!prev_slices[si].empty()) prev_tables.push_back(&prev_slices[si]);
                    }
                    if (!prev_tables.empty())
                        kvstream_runs(prev_tables, st->block_bytes, &(*copy_runs)[(size_t)g]);
                } else {
                    (*copy_runs)[(size_t)g] = out;
                }
            }
            if (!out.empty()) continue;
        }
        const int64_t top = kv.held_top_blocks(g);
        if (top > 0) {
            out.push_back(KVStageRun{ 0, top * st->block_bytes });
            if (copy_runs) (*copy_runs)[(size_t)g] = out;
        }
    }
}

void kvstream_bound_live(Ctx* c, const std::vector<std::vector<KVStageRun>>& runs,
                         const std::vector<std::vector<KVStageRun>>* copy_runs) {
    if (!c) return;
    for (size_t g = 0; g < runs.size(); ++g) {
        KVPoolBinding* b = c->kv_binding((int)g);
        if (!b || !b->has_stage) continue;
        b->stage_runs = runs[g];
        if (copy_runs && g < copy_runs->size()) {
            b->copy_runs = (*copy_runs)[g];
            b->has_copy_runs = true;
        } else {
            b->copy_runs.clear();
            b->has_copy_runs = false;
        }
    }
}

namespace {

bool stage_src(Ctx* ctx, int group, const RadKVGroupBatch* kvb, int layer, StageSrc* o) {
    const KVPoolBinding* b = ctx->kv_binding(group);
    const RadKVStream* st = kvb ? kvb->stream : nullptr;
    if (!b || !st) return false;
    const int64_t li = ctx->kv_layer_index(group, layer);
    if (!st->host || st->block_bytes <= 0 || st->host_layer_stride <= 0 || li < 0) return false;
    const uint8_t* row = st->host + li * st->host_layer_stride;
    /* The stage holds one layer, and the mirror row is one layer of the same layout. */
    int64_t end = b->bytes;
    if (end <= 0 || end > st->host_layer_stride) end = st->host_layer_stride;
    o->src.clear(); o->dst.clear(); o->len.clear();
    o->bytes = 0;
    bool clamped = false;
    auto add = [&](int64_t off, int64_t n) {
        if (off >= end) { clamped = true; return; }
        if (n > end - off) clamped = true;
        n = std::min(n, end - off);
        if (n <= 0) return;
        o->src.push_back((uint64_t)(uintptr_t)(row + off));
        o->dst.push_back((uint64_t)(uintptr_t)((uint8_t*)b->base + off));
        o->len.push_back((uint64_t)n);
        o->bytes += n;
    };
    /* Only the step's ranges (stage.h, "Volume"); when !has_copy_runs and none set, copy the row. */
    const std::vector<KVStageRun>& runs = b->has_copy_runs ? b->copy_runs : b->stage_runs;
    if (!b->has_copy_runs && runs.empty()) add(0, end);
    for (const KVStageRun& r : runs) add(r.off, r.bytes);
    if (clamped) {
        /* Once, not per step: a run naming a block past the mirror row means pool and host
         * layer disagree on the layout, and the bytes past the clamp silently never stage --
         * attention then reads a row that is part copy and part stale. The clamp is the
         * memory-safe answer; this is the promise that it is never a silent one. */
        static std::atomic<bool> said{false};
        if (log_once(said))
            RAD_WARN("kvstream: group %d stage runs reach past the host layer's end (%lld of "
                     "%lld bytes): the stage drops what lies past it, and staged attention "
                     "reads stale bytes there (first of possibly many)",
                     group, (long long)end, (long long)st->host_layer_stride);
    }
    return b->has_copy_runs ? true : (o->bytes > 0);
}

/* Whether the card has the DMA queue the pipelined path needs. */
bool dma_stage(Ctx* c) {
    return rad_xp_supported(c->device()) != 0;
}

/* Bulk-fill the ring from the host mirror at the Stage->Ring hand-off.
 * - In-ring, all ids < slots: identity placement (block b -> slot b), opens covered mode.
 * - In-ring, some id >= slots: densely packed from slot 0.
 * - Over-ring (n_blocks > slots): keep initial sink (~512 tokens, capped at slots/8) plus recent
 *   tail (slots - sink), dropping only the cold middle, packed from slot 0 as
 *   [oldest-tail ... newest-tail | sink] with CLOCK hand reset to 0 and heat pre-warmed to 3 on
 *   the newest tail window (~2048 tokens) + sink so CLOCK sweeps the oldest tail first. */
bool ring_prefill_from_mirror(Ctx* c, StageState& state, KVPoolBinding* kb, const RadKVStream* st,
                              int64_t block_size, bool* partial, int64_t* filled,
                              bool* identity,
                              const std::vector<KVStageRun>* override_runs) {
    const int64_t bb = st->block_bytes, ls = kb->layer_stride;
    if (filled) *filled = 0;
    if (identity) *identity = false;
    const std::vector<KVStageRun>& src_runs =
        override_runs ? *override_runs
                      : (!kb->handoff_runs.empty() ? kb->handoff_runs : kb->stage_runs);
    if (src_runs.empty() || !kb->base || !st->host || bb <= 0 || ls <= 0) return false;
    const int64_t blocks = st->host_layer_stride / bb;
    int64_t n_blocks = 0;
    for (const KVStageRun& r : src_runs) {
        const int64_t b0 = r.off / bb, n = r.bytes / bb;
        if (b0 * bb != r.off || n * bb != r.bytes || b0 < 0 || n <= 0) return false;
        if (b0 > blocks || (b0 + n) * bb > st->host_layer_stride) return false;
        n_blocks += n;
    }
    if (n_blocks <= 0) return false;

    std::vector<KVStageRun> kept;
    int64_t sink_kept = 0;
    int64_t warm_slots = 0;
    if (n_blocks > st->slots) {
        const int64_t bs = block_size > 0 ? block_size : 1;
        const int64_t sink_want = std::min<int64_t>((512 + bs - 1) / bs, st->slots / 8);
        int64_t need_sink = sink_want;
        int64_t drop = n_blocks - st->slots;
        std::vector<KVStageRun> sink_runs, tail_runs;
        for (const KVStageRun& r : src_runs) {
            int64_t off = r.off;
            int64_t rem = r.bytes / bb;
            if (need_sink > 0 && rem > 0) {
                const int64_t take = std::min(need_sink, rem);
                sink_runs.push_back({ off, take * bb });
                off += take * bb;
                rem -= take;
                need_sink -= take;
                sink_kept += take;
            }
            if (drop > 0 && rem > 0) {
                const int64_t skip = std::min(drop, rem);
                off += skip * bb;
                rem -= skip;
                drop -= skip;
            }
            if (rem > 0) tail_runs.push_back({ off, rem * bb });
        }
        /* Place oldest-tail .. newest-tail first, then sink at the end of the ring so CLOCK
         * starting at hand 0 sweeps oldest-tail first and reaches newest-tail + sink last. */
        kept.reserve(tail_runs.size() + sink_runs.size());
        kept.insert(kept.end(), tail_runs.begin(), tail_runs.end());
        kept.insert(kept.end(), sink_runs.begin(), sink_runs.end());
        const int64_t tail_kept = st->slots - sink_kept;
        const int64_t warm_tail =
            std::min<int64_t>((2048 + bs - 1) / bs, std::max<int64_t>(0, tail_kept / 4));
        warm_slots = std::min<int64_t>(st->slots, warm_tail + sink_kept);
        n_blocks = st->slots;
    }
    const std::vector<KVStageRun>& runs = kept.empty() ? src_runs : kept;

    const int64_t layers = st->host_bytes / st->host_layer_stride;
    const auto n_ints = [](int64_t n) { return n * (int64_t)sizeof(int32_t); };
    RadStream s = c->stream();

    bool ramp_grew = false;
    if (!state.ramp.ensure((size_t)blocks, s, &ramp_grew)) return false;
    if (ramp_grew) {
        for (size_t i = 0; i < state.ramp.cap; ++i) state.ramp.data[i] = (int32_t)i;
    }
    if (warm_slots > 0) {
        const size_t warm_need = (size_t)(std::max(warm_slots, st->slots) * 2);
        bool warm_grew = false;
        if (!state.warm.ensure(warm_need, s, &warm_grew)) return false;
        if (warm_grew) {
            for (size_t i = 0; i < state.warm.cap; i += 2) {
                state.warm.data[i]     = 0;  /* epoch = 0 (unvisited this call) */
                state.warm.data[i + 1] = 3;  /* max 2-bit heat to protect sink + recent tail */
            }
        }
    }

    bool ident = true;
    int64_t want = 0;
    for (const KVStageRun& r : runs) {
        const int64_t b0 = r.off / bb, n = r.bytes / bb;
        if (b0 + n > st->slots) ident = false;
        want += n;
    }
    if (identity) *identity = ident;
    if (filled) *filled = want;

    state.prefill_segs.clear();
    state.prefill_segs.reserve((size_t)(layers * (int64_t)(runs.size() * 3 + 1)));
    int64_t slot0 = 0;
    for (int64_t l = 0; l < layers; ++l) {
        slot0 = 0;
        for (const KVStageRun& r : runs) {
            const int64_t b0 = r.off / bb, n = r.bytes / bb;
            const int64_t dst = ident ? b0 : slot0;
            state.prefill_segs.push_back(
                { st->host + l * st->host_layer_stride + r.off,
                  (uint8_t*)kb->base + l * ls + dst * bb, r.bytes });
            state.prefill_segs.push_back(
                { state.ramp.data + dst, st->res + l * blocks + b0, n_ints(n) });
            state.prefill_segs.push_back(
                { state.ramp.data + b0, st->slot_block + l * st->slots + dst, n_ints(n) });
            slot0 += n;
        }
        if (!ident && warm_slots > 0 && slot0 >= warm_slots) {
            const int64_t dst_warm = slot0 - warm_slots;
            state.prefill_segs.push_back(
                { state.warm.data, st->slot_state + (l * st->slots + dst_warm) * 2,
                  n_ints(warm_slots * 2) });
        }
    }
    if (!state.prefill_segs.empty() &&
        rad_memcpy_list_async(state.prefill_segs.data(), (int)state.prefill_segs.size(), 0, s) < 0) {
        *partial = true;
        return false;
    }
    /* On over-ring packed hand-off, reset CLOCK hand (ctl[1]) to 0 so evictions begin at the
     * oldest-tail end of the ring rather than wherever a previous sequence left the hand. */
    if (!kept.empty() && !ident && st->ctl)
        (void)rad_memset_async(st->ctl + 1, 0, (int64_t)sizeof(int32_t), s);
    if (trace_stage() && c->rank() == 0)
        RAD_INFO("kv streaming: ring prefill: %lld blocks in %zu runs x %lld layers from mirror%s%s"
                 " (warm=%lld)",
                 (long long)slot0, runs.size(), (long long)layers,
                 ident ? " (identity)" : "",
                 kept.empty() ? "" : (sink_kept > 0 ? " (tail+sink, past ring)" : " (tail, past ring)"),
                 (long long)warm_slots);
    return true;
}

/* Arm the completion word in stream order and hand the list over. The arm (a 1 written by the
 * weight table's patch dispatch, runtime/wtab.h) is also what completes the list's ride, so the
 * list cannot write its 0 before the 1 the wait looks for. */
bool arm_and_submit(Ctx* c, StageState& st, int group, int layer, const StageSrc& s,
                    void* mark) {
    uint32_t* word = nullptr;
    if (!st.pipe.done || rad_event_dma(st.pipe.done, c->stream(), &word) < 0) return false;
    WtabPatch arm;
    arm.n = 1;
    arm.dst[0] = (void**)(void*)word;
    arm.val[0] = (void*)(uintptr_t)1;
    /* The word reads pending from rad_event_dma on: a list that will not write its 0 leaves it
     * completed in stream order instead, or it would stay out of the signal pool for good. */
    auto abandon = [&] { (void)rad_event_dma_complete(st.pipe.done, c->stream()); return false; };
    if (wtab_patch(arm, c->stream()) < 0) return abandon();
    /* No yield: the compute stream waits on this copy, so yielding the link to a hold whose release
     * is behind that wait would deadlock (docs/KV-STREAMING.md §6.1). */
    if (rad_xp_list(c->device(), mark, (int)s.len.size(), s.src.data(), s.dst.data(), s.len.data(),
                    word, 0, RAD_XP_NO_YIELD) != RAD_OK)
        fatal("kv streaming: the DMA queue failed a list part way (%s); exiting for restart",
              rad_dev_last_error());
    st.pipe.inflight = layer;
    st.pipe.group    = group;
    st.pipe.mark     = mark;
    st.pipe.bytes    = s.bytes;
    st.pipe.pass_id  = st.pass_id;
    if (trace_stage())
        RAD_INFO("kv streaming: handed over layer %d (%lld bytes), behind %lld", layer,
                 (long long)s.bytes, (long long)rad_xp_behind(c->device()));
    return true;
}

/* The copy on the compute stream: for a backend with no DMA queue, and when no ride is spare. */
int serial_stage(Ctx* c, const StageSrc& s) {
    RadStream st = c->stream();
    for (size_t i = 0; i < s.len.size(); ++i) {
        void* d = (void*)(uintptr_t)s.dst[i];
        const void* f = (const void*)(uintptr_t)s.src[i];
        const int64_t n = (int64_t)s.len[i];
        const int rc = ((n | (int64_t)s.dst[i] | (int64_t)s.src[i]) & 15) == 0
                           ? rad_memcpy_ranges_async(d, f, n, nullptr, 0, st)
                           : rad_memcpy_async(d, f, n, st);
        if (rc < 0) return rc;
    }
    return 0;
}

void count_stage(Ctx* c, StageState& st, int group, int layer, int64_t bytes) {
    st.last_layer = layer;
    st.last_group = group;
    st.pass.layers += 1;
    st.pass.bytes  += (uint64_t)bytes;
    if (trace_stage() && c->rank() == 0)
        RAD_INFO("kv streaming: stage layer %d (%lld bytes)", layer, (long long)bytes);
}

/* While recording, a host tape step that re-runs the arm and the submit at every play. */
int stage_issue_host(Ctx* c, int group, int layer, bool after) {
    if (c->recording())
        return c->tape_kv_stage(after, group, layer);
    return kvstage_run(c, group, layer, after);
}

/* Before the layer's store: wait for the pipelined copy, or copy now. 1 when staged, 0 when the
 * group has no stage view. A failure fails the step and returns a negative RAD_E_* status code. */
int kvstage_wait(Ctx* c, int group, const RadKVGroupBatch* kvb, int layer) {
    if (!c || !kvb || !kvb->stream) return 0;
    const KVPoolBinding* b = c->kv_binding(group);
    if (!b || !b->has_stage || b->depth != 1) return 0;
    if (const StageState* st = stage_state(c, false)) {
        if (layer == st->last_layer && group == st->last_group) return 1;
    }
    return stage_issue_host(c, group, layer, false);
}

/* After every attention launch of `layer`: start the copy of the group's next layer, riding the
 * next dispatch on the compute stream. Nothing reads the stage again before the next layer's
 * wait. */
int kvstage_next(Ctx* c, int group, int layer) {
    if (!c) return 0;
    const KVPoolBinding* b = c->kv_binding(group);
    if (!b || !b->has_stage || b->depth != 1) return 0;
    return stage_issue_host(c, group, layer, true);
}

}  /* namespace */

int kvstage_run(Ctx* c, int group, int layer, bool after) {
    if (!c) return 0;
    const RadBatch* b = c->batch();
    const RadKVGroupBatch* kvb = nullptr;
    if (b)
        for (int i = 0; i < b->n_kv_groups; ++i)
            if ((int)b->kv[i].group == group) { kvb = &b->kv[i]; break; }
    if (!kvb || !kvb->stream) return 0;
    KVPoolBinding* kb = c->kv_binding(group);
    if (!kb || !kb->has_stage || kb->depth != 1) return 0;

    StageState& st = *stage_state(c, true);
    if (!after) {
        /* This pass actually stages into this group's pool, overwriting the ring's bytes: wipe
         * any stale ring residency maps before the first staged store can run, mark dirty for the
         * next Stage->Ring hand-off, and snapshot this pass's exact runs. */
        if (!kb->stage_dirty) {
            const RadKVStream* ks = kvb->stream;
            const int64_t bb      = ks->block_bytes;
            const int64_t blocks  = bb > 0 ? ks->host_layer_stride / bb : 0;
            const int64_t layers  = ks->host_layer_stride > 0
                                        ? ks->host_bytes / ks->host_layer_stride : 0;
            if (blocks > 0 && layers > 0 && ks->slots > 0 && ks->slots < blocks) {
                const int err = wipe_ring_maps(ks, blocks, layers, c->stream(), " in stage run");
                if (err < 0) {
                    if (IKVManager* kv = c->kv_iface()) kv->set_stream_gate(group, false);
                    rad_step_fail(c, "kvstream: residency-map clear failed");
                    return err;
                }
            }
        }
        if (kb->handoff_pass_id != st.pass_id) {
            kb->handoff_runs = kb->stage_runs;
            if (!b || b->draft_pass == 0 || b->n_out > 0)
                kb->handoff_valid = (b && b->n_out > 0);
            kb->handoff_pass_id = st.pass_id;
        }
        kb->stage_dirty = true;
        if (b && b->draft_pass != 0)
            if (IKVManager* kv = c->kv_iface()) kv->set_stream_gate(group, false);
        /* Make `layer`'s row whole. A pipelined list was handed over at the layer before; its
         * wait is a barrier on the compute stream. */
        if (st.pipe.inflight >= 0 &&
            (st.pipe.inflight != layer || st.pipe.group != group ||
             st.pipe.pass_id != st.pass_id)) {
            /* A list for a layer this pass does not read (one an earlier pass started): it must
             * land before anything rewrites the buffer. */
            stage_pipe_drain(c, st, /*sync_stream=*/false);
        }
        if (st.pipe.inflight == layer && st.pipe.group == group &&
            st.pipe.pass_id == st.pass_id) {
            if (const int wrc = rad_event_wait(c->stream(), st.pipe.done); wrc < 0) {
                if (st.pipe.mark) rad_ride_release(st.pipe.mark, nullptr, 0);
                st.pipe.clear();
                rad_step_fail(c, "kv streaming: the compute stream could not wait for the stage copy "
                                 "the DMA engine is filling; the layer's attention would read the "
                                 "previous layer's bytes");
                return wrc;
            }
            const int64_t moved = st.pipe.bytes;
            if (st.pipe.mark) rad_ride_release(st.pipe.mark, nullptr, 0);
            st.pipe.clear();
            count_stage(c, st, group, layer, moved);
            return 1;
        }
        StageSrc& s = st.src;
        if (!stage_src(c, group, kvb, layer, &s)) {
            rad_step_fail(c, "kv streaming: a layer needs its prefill stage but the group has no host "
                             "mirror row for it, so the attention would read an unstaged layer");
            return RAD_E_STATE;
        }
        if (s.bytes == 0) {
            count_stage(c, st, group, layer, 0);
            return 1;
        }
        /* Nothing pipelined (the pass's first layer): copy now and wait, in the layer's prologue. */
        if (dma_stage(c)) {
            ensure_stage_event(st.pipe);
            void* mark = nullptr;
            if (st.pipe.done && rad_ride(c->stream(), &mark) == RAD_OK) {
                if (arm_and_submit(c, st, group, layer, s, mark)) {
                    const int wrc = rad_event_wait(c->stream(), st.pipe.done);
                    if (st.pipe.mark) rad_ride_release(st.pipe.mark, nullptr, 0);
                    st.pipe.clear();
                    if (wrc >= 0) {
                        count_stage(c, st, group, layer, s.bytes);
                        return 1;
                    }
                    rad_step_fail(c, "kv streaming: the compute stream could not wait for the stage copy "
                                     "the DMA engine is filling; the layer's attention would read the "
                                     "previous layer's bytes");
                    return wrc;
                } else {
                    rad_ride_release(mark, nullptr, 0);
                }
            }
        }
        if (const int src_rc = serial_stage(c, s); src_rc < 0) {
            rad_step_fail(c, "kv streaming: the prefill stage copy failed; the layer's attention "
                             "would read the previous layer's bytes");
            return src_rc;
        }
        count_stage(c, st, group, layer, s.bytes);
        return 1;
    }

    /* Do not overwrite an already in-flight stage list or leak its ride handle: if another
     * streamed group or duplicate call already has a list in flight for this Ctx, leave the
     * next layer to stage on demand at its kvstage_wait. */
    if (st.pipe.inflight >= 0) return 0;
    /* The group's next bound layer within this pass. On a trunk pass (draft_pass == 0), never
     * speculatively pre-stage draft layers (>= meta.n_layers): kvstream_enter() drains inflight
     * lists at the next pass boundary, so pre-staging a draft layer at the end of the trunk would
     * copy its full history only to discard it. */
    int next = -1;
    const auto& ls = kb->layer_slot;
    const int lim = (b && b->draft_pass == 0 && c->program() && c->program()->meta.n_layers > 0)
                        ? std::min((int)ls.size(), (int)c->program()->meta.n_layers)
                        : (int)ls.size();
    for (int l = layer + 1; l < lim; ++l)
        if (c->kv_layer_index(group, l) >= 0) { next = l; break; }
    if (next < 0 || !dma_stage(c)) return 0;
    ensure_stage_event(st.pipe);
    if (!st.pipe.done) return 0;
    StageSrc& s = st.src;
    if (!stage_src(c, group, kvb, next, &s) || s.bytes == 0) return 0;
    /* No spare ride: the next layer's wait copies it on the compute stream. */
    void* mark = nullptr;
    if (rad_ride(c->stream(), &mark) != RAD_OK) {
        if (!st.warned_ride) {
            st.warned_ride = true;
            RAD_INFO("rank %d: kv streaming: no spare ride for the stage's DMA list, so its layer "
                     "copies serially", c->rank());
        }
        return 0;
    }
    if (!arm_and_submit(c, st, group, next, s, mark)) {
        rad_ride_release(mark, nullptr, 0);
        return 0;
    }
    return 0;
}

void kvstage_drain(Ctx* c) {
    if (!c) return;
    if (StageState* st = stage_state(c, false))
        stage_pipe_drain(c, *st, /*sync_stream=*/false);
}

void kvstage_shutdown(Ctx* c) {
    if (!c) return;
    std::unique_ptr<StageState> owned;
    {
        std::lock_guard<std::mutex> lk(g_stage_mu);
        auto it = g_stages.find(c);
        if (it == g_stages.end()) return;
        owned = std::move(it->second);
        g_stages.erase(it);
    }
    if (!owned) return;
    stage_pipe_drain(c, *owned, /*sync_stream=*/true);
    if ((owned->ramp.data || owned->warm.data) && c && c->stream())
        (void)rad_stream_sync(c->stream());
    owned->ramp.release();
    owned->warm.release();
    if (owned->pipe.done) {
        rad_event_destroy(owned->pipe.done);
        owned->pipe.done = nullptr;
    }
}

}  /* namespace rad */

extern "C" int rad_kv_stage_layer(RadCtx* c, rad_kvgroup group, const RadKVGroupBatch* kvb,
                                  int layer) {
    using namespace rad;
    if (!c || !kvb || !kvb->stream) return 0;
    Ctx* ctx = static_cast<Ctx*>(c);
    if (layer < 0) {
        const KVPoolBinding* b = ctx->kv_binding(group);
        return (b && b->has_stage && b->depth == 1) ? 1 : 0;
    }
    return kvstage_wait(ctx, group, kvb, layer);
}

extern "C" int rad_kv_stage_next(RadCtx* c, rad_kvgroup group, int layer) {
    using namespace rad;
    if (!c) return 0;
    return kvstage_next(static_cast<Ctx*>(c), group, layer);
}
