/* stager.cpp -- see stager.h. */
#include "place/stager.h"

#include <algorithm>

namespace rad {

namespace {

/* The units `take` accepts, grouped by layer, in first-op order. Sets `*clash` to the first layer
 * whose span starts inside the one before it, or 0 when no spans interleave. */
template <class Take>
std::vector<StagedLayer> routed_layers(const Plan& plan, Take take, size_t* clash) {
    std::map<int32_t, StagedLayer> by_layer;
    for (size_t u = 0; u < plan.units.size(); ++u) {
        const MoveUnit& mu = plan.units[u];
        if (mu.layer < 0 || mu.first_use_op < 0 || mu.last_use_op < 0 || !take(mu)) continue;
        StagedLayer& L = by_layer[mu.layer];
        L.layer = mu.layer;
        L.units.push_back((int32_t)u);
        L.first_op = L.first_op < 0 ? mu.first_use_op : std::min(L.first_op, mu.first_use_op);
        L.last_op = std::max(L.last_op, mu.last_use_op);
    }
    std::vector<StagedLayer> out;
    for (auto& kv : by_layer) out.push_back(std::move(kv.second));
    std::sort(out.begin(), out.end(),
              [](const StagedLayer& a, const StagedLayer& b) { return a.first_op < b.first_op; });
    *clash = 0;
    for (size_t i = 1; i < out.size() && *clash == 0; ++i)
        if (out[i].first_op <= out[i - 1].last_op) *clash = i;
    return out;
}

/* Maps op handles to their layer index in `layers` (non-interleaving spans). Any table pointer
 * may be null when that stager does not use it. */
void index_layer_ops(size_t n_ops, const std::vector<StagedLayer>& layers,
                     std::vector<int32_t>* first_of, std::vector<int32_t>* last_of,
                     std::vector<int32_t>* span_of) {
    if (first_of) first_of->assign(n_ops, -1);
    if (last_of)  last_of->assign(n_ops, -1);
    if (span_of)  span_of->assign(n_ops, -1);
    for (size_t i = 0; i < layers.size(); ++i) {
        if (first_of && (size_t)layers[i].first_op < first_of->size())
            (*first_of)[(size_t)layers[i].first_op] = (int32_t)i;
        if (last_of && (size_t)layers[i].last_op < last_of->size())
            (*last_of)[(size_t)layers[i].last_op] = (int32_t)i;
        if (span_of) {
            for (int32_t op = std::max<int32_t>(layers[i].first_op, 0);
                 op <= layers[i].last_op && (size_t)op < span_of->size(); ++op)
                (*span_of)[(size_t)op] = (int32_t)i;
        }
    }
}

/* First layer index in `layers` whose `first_op >= op`, or -1 if none. */
int32_t first_layer_at_or_after(const std::vector<StagedLayer>& layers, int32_t op) {
    const auto it = std::lower_bound(
        layers.begin(), layers.end(), op,
        [](const StagedLayer& L, int32_t h) { return L.first_op < h; });
    return it != layers.end() ? (int32_t)(it - layers.begin()) : -1;
}

}  /* namespace */

PrefillStager::~PrefillStager() {
    for (Place& p : place_) {
        if (p.done) rad_event_destroy(p.done);
        if (p.free) rad_event_destroy(p.free);
    }
    for (RadEvent& g : gate_)
        if (g) rad_event_destroy(g);
    if (moved_c_) rad_event_destroy(moved_c_);
    if (wb_) rad_event_destroy(wb_);
}

int PrefillStager::init(const Program& prog, const Plan& plan, Mover* mover, char* region,
                        char* low, int64_t bytes, int64_t min_rows) {
    layers_.clear();
    if (!mover || !region || bytes <= 0) return RAD_OK;

    /* A routed layer is its expert units; its op span is their declared uses. The first op must
     * find the copies; after the last (once the block's last pass of rows issued it) nothing reads
     * them. A draft head's layer, numbered past the trunk's, is excluded (see stager.h). */
    const int32_t trunk = prog.drafter.kind != RAD_DRAFT_NONE && prog.meta.n_layers > 0
                              ? (int32_t)prog.meta.n_layers : INT32_MAX;
    size_t c = 0;
    layers_ = routed_layers(
        plan, [&](const MoveUnit& mu) { return mu.expert >= 0 && mu.layer < trunk; }, &c);
    /* Two layers' spans must not overlap: a layer's copies are given back at the next layer's
     * first op, which must be past every op that reads them. */
    if (c > 0) {
        RAD_WARN("prefill staging: routed layers %d and %d are read by interleaved ops (%d..%d "
                 "and %d..%d); staging is off", layers_[c - 1].layer, layers_[c].layer,
                 layers_[c - 1].first_op, layers_[c - 1].last_op, layers_[c].first_op,
                 layers_[c].last_op);
        layers_.clear();
        return RAD_OK;
    }
    if (layers_.empty()) return RAD_OK;

    index_layer_ops(prog.ops.size(), layers_, &first_of_, &last_of_, &span_of_);

    mover_ = mover;
    region_ = region;
    low_ = low ? low : region;
    base_ = region;
    want_ = nullptr;
    rebase_ = false;
    ring_ = bytes / 2 / RAD_ALIGN_UNIT * RAD_ALIGN_UNIT * 2;
    if (ring_ <= 0) {
        layers_.clear();
        return RAD_OK;
    }
    head_ = 0;
    min_rows_ = min_rows;
    n_early_ = 0;
    armed_ = false;
    first_op_ = false;
    ring_order_.clear();
    spare_.clear();
    after_.clear();
    for (int i = kPlaces - 1; i >= 0; --i) {
        Place& p = place_[i];
        p.li = -1;
        p.beg = p.end = 0;
        p.free_rec = p.read = p.retired = false;
        p.staged.clear();
        if ((!p.done && rad_event_create_local(&p.done) < 0) ||
            (!p.free && rad_event_create_local(&p.free) < 0)) {
            layers_.clear();
            return RAD_E_DEVICE;
        }
        spare_.push_back(i);
    }
    for (int i = 0; i < kGates; ++i) {
        if (!gate_[i] && rad_event_create_local(&gate_[i]) < 0) {
            layers_.clear();
            return RAD_E_DEVICE;
        }
        gate_li_[i] = -1;
    }
    /* For the ring's move, only where it has a second place to move to (rebase). System release:
     * the DMA engine waits for it and then overwrites what the compute work behind it wrote. */
    if (low_ != region_ && !moved_c_ && rad_event_create_as(&moved_c_, 0) < 0) {
        layers_.clear();
        return RAD_E_DEVICE;
    }
    /* System release too: a pass's first list goes behind it (before_op). */
    if (!wb_ && rad_event_create_as(&wb_, 0) < 0) {
        layers_.clear();
        return RAD_E_DEVICE;
    }
    /* An empty list makes the backend open the card's DMA queue now, at bring-up, rather than in
     * the first long prompt's first step. */
    return rad_memcpy_list_async(nullptr, 0, 0, mover_->transfer_stream());
}

/* Arms only for a trunk pass whose level has a ring and with at least min_rows tokens (see
 * stager.h). Layers the previous pass staged early are kept if it arms with the ring where they
 * are, and withdrawn if not. */
bool PrefillStager::begin_pass(const RadBatch* b) {
    if (!b || b->draft_pass != 0) return false;
    armed_ = want_ != nullptr && enabled() && b->n_tok >= min_rows_;
    if (!armed_) {
        withdraw_early();
        return false;
    }
    if (want_ != base_) {
        withdraw_early();
        rebase_ = true;
    }
    first_op_ = true;
    next_ = 0;
    first_li_ = -1;
    last_li_ = -1;
    for (int32_t& g : gate_li_) g = -1;
    return true;
}

/* Withdraw the early layers' copies. Nothing has read them, so there is no `free` to record. */
void PrefillStager::withdraw_early() {
    for (int32_t i : ring_order_) {
        Place& p = place_[i];
        if (!p.retired) retire(p);
    }
    n_early_ = 0;
}

/* Between steps only the early layers are published in the ring (end_pass retired the rest), and
 * the next armed pass with the ring in the same place would adopt them as they are. */
void PrefillStager::forget_ring() { withdraw_early(); }

/* The host half of giving a place back: its units are published at their pool slots again, for
 * the next residency sync. The device half is `free`, which the copy that laps the place waits
 * on. */
void PrefillStager::retire(Place& p) {
    mover_->unstage_units(p.staged);
    p.staged.clear();
    p.retired = true;
}

/* The oldest place leaves the ring; the next copy goes behind its last reader, so it and later
 * ones into the place are ordered behind that read. */
int PrefillStager::recycle_front() {
    const int32_t i = ring_order_.front();
    Place& p = place_[i];
    if (p.free_rec) after_.push_back(p.free);
    p.li = -1;
    p.free_rec = p.read = p.retired = false;
    ring_order_.pop_front();
    spare_.push_back(i);
    return RAD_OK;
}

/* Moves the ring (see stager.h) at the first op of a pass whose ring is not where the last armed
 * pass left it. Nothing in it is published any more (begin_pass withdrew it), so it starts over,
 * empty, at its new place. Either place is the other level's buffers, hence two waits: the compute
 * stream does not reach the new step before the copies still going into the old place land, and
 * the first copy into the new place goes behind the compute work already queued, which used it. */
int PrefillStager::rebase(RadStream s) {
    rebase_ = false;
    RAD_TRY(mover_->wait_stage(s));
    RAD_TRY(rad_event_record(moved_c_, s));
    while (!ring_order_.empty()) RAD_TRY(recycle_front());
    after_.clear();   /* every reader of the old places is behind moved_c_ */
    after_.push_back(moved_c_);
    head_ = 0;
    base_ = want_;
    return RAD_OK;
}

/* A place of `want` bytes at the head of the ring or, with `partial`, all the room the head can
 * reach when `want` does not fit. The head may only overwrite retired places: it stays within one
 * ring of the oldest place still published. *out is -1 when nothing fits. */
int PrefillStager::take(int64_t want, bool partial, int32_t* out) {
    *out = -1;
    int64_t limit = head_ + ring_;
    for (int32_t i : ring_order_)
        if (!place_[i].retired) { limit = place_[i].beg + ring_; break; }
    int64_t len = std::min(want, limit - head_);
    if (len < want && !partial) return RAD_OK;
    if (len < RAD_ALIGN_UNIT) return RAD_OK;
    const int64_t end = head_ + len;
    /* Every place the new one laps leaves the ring first; then, if the table is full, the oldest
     * retired ones (their waits are on reads long finished). */
    while (!ring_order_.empty() && place_[ring_order_.front()].beg + ring_ < end)
        RAD_TRY(recycle_front());
    while (spare_.empty() && !ring_order_.empty() && place_[ring_order_.front()].retired)
        RAD_TRY(recycle_front());
    if (spare_.empty()) return RAD_OK;
    const int32_t i = spare_.back();
    spare_.pop_back();
    Place& p = place_[i];
    p.beg = head_;
    p.end = end;
    *out = i;
    return RAD_OK;
}

/* Stage one layer into the ring, behind `gate` when not null. The layer the run reaches next
 * (`now`) takes whatever room there is up to its need; any other goes only whole and within half
 * the ring, so the next layer always has at least half the ring. *got is kStaged, kNone when
 * nothing of the layer is pooled, or kLater when the ring has no room yet. */
int PrefillStager::stage_layer(int32_t li, bool now, RadEvent gate, int* got) {
    *got = kLater;
    const Layer& L = layers_[(size_t)li];
    int64_t unit = 0;
    const int64_t need = mover_->stage_need(L.units, &unit);
    if (need <= 0) { *got = kNone; return RAD_OK; }
    if (!now && need > ring_ / 2) return RAD_OK;
    /* A place that wraps past the region's end is two stretches, and the first may end with less
     * room than a unit, so it asks for one unit extra. */
    const int64_t want = head_ % ring_ + need > ring_ ? need + unit : need;
    int32_t i = -1;
    RAD_TRY(take(want, now, &i));
    if (i < 0) return RAD_OK;
    Place& p = place_[i];
    p.li = li;
    if (gate) after_.push_back(gate);
    /* A wrapping place continues at the region's start. */
    const int64_t off = p.beg % ring_, len = p.end - p.beg;
    Mover::StageSpan sp[2] = { { base_ + off, std::min(len, ring_ - off) },
                               { base_, len - std::min(len, ring_ - off) } };
    RAD_TRY(mover_->stage_units(L.units, sp, sp[1].cap > 0 ? 2 : 1, &after_, p.done, &p.staged));
    if (p.staged.empty()) {
        /* The gate paced this layer only; kept, it could be re-recorded before the next copy. */
        if (gate) after_.pop_back();
        p.li = -1;
        spare_.push_back(i);
        *got = kNone;
        return RAD_OK;
    }
    after_.clear();
    head_ = p.end;
    ring_order_.push_back(i);
    *got = kStaged;
    return RAD_OK;
}

/* Stage the layers after `cur` as far as the pace and the ring allow. A layer with nothing pooled
 * is skipped; one without room yet, or whose pace layer the run has not reached, stops the walk
 * until a later op. */
int PrefillStager::stage_ahead(int32_t cur, bool* resync) {
    while ((size_t)next_ < layers_.size()) {
        const int32_t g = next_ - kLead;
        RadEvent gate = nullptr;
        if (g >= first_li_) {
            if (gate_li_[g % kGates] != g) break;
            gate = gate_[g % kGates];
        }
        int got = kLater;
        RAD_TRY(stage_layer(next_, next_ <= cur + 1, gate, &got));
        if (got == kLater) break;
        *resync = *resync || got == kStaged;
        ++next_;
    }
    return RAD_OK;
}

int PrefillStager::before_op(rad_op h, RadStream s, bool* resync) {
    *resync = false;

    /* At the pass's first op of any kind, stage its first routed layer and the ones after it as
     * far as the pace and ring allow. Layers the previous pass staged early are adopted here. */
    if (first_op_) {
        first_op_ = false;
        /* The engine copies past the L2, and the ring's bytes may sit dirty in it from whatever
         * used them since the last armed pass (the slab, when a smaller step was lent the room):
         * written back later, they would land on the copies. So the pass's lists go behind a
         * system-scope release here, the first directly and the rest through the list before
         * (Mover::stage_units). A rebase's moved_c_ is one. Layers staged early went behind the
         * previous pass's, and nothing has written the ring since. */
        if (rebase_) {
            RAD_TRY(rebase(s));
        } else {
            RAD_TRY(rad_event_record(wb_, s));
            if (std::find(after_.begin(), after_.end(), wb_) == after_.end()) after_.push_back(wb_);
        }
        const int32_t li0 = first_layer_at_or_after(layers_, (int32_t)h);
        if (li0 >= 0) {
            next_ = li0;
            first_li_ = next_;
            if (n_early_ > 0 && next_ != 0) {
                withdraw_early();
                *resync = true;
            }
            next_ = std::max(next_, n_early_);
            n_early_ = 0;
            RAD_TRY(stage_ahead(first_li_ - 1, resync));
        }
    }

    if ((size_t)h >= first_of_.size()) return RAD_OK;
    int32_t li = first_of_[(size_t)h];
    /* The layer's declared first op need not be issued: a block may declare two forms of one
     * projection and issue one of them per pass (rad_block_moe_q.h declares the unfused routed
     * gate_up, moe_gemm_q, ahead of the fused moe_gemm_q_gated and issues only the fused one where
     * it serves). Then the first op issued inside the layer's span enters the layer instead;
     * without this nothing waits on the layer's copies (published settled, Mover::stage_units),
     * and its GEMMs read ring places the DMA engine may still be writing. */
    if (li < 0) {
        const int32_t sl = span_of_[(size_t)h];
        if (sl < 0 || sl == last_li_) return RAD_OK;
        li = sl;
    }
    /* A layer started again after a later one (a looped trunk runs a range of layers twice): the
     * layers retired in between are published at their pool slots, but an op table takes that
     * only at a resync, and without one the second run would read ring places a later copy may
     * lap. */
    if (li < last_li_) *resync = true;
    last_li_ = li;
    /* The run's arrival at this layer paces the copies kLead layers on. */
    RAD_TRY(rad_event_record(gate_[li % kGates], s));
    gate_li_[li % kGates] = li;
    /* This layer's copies were published when issued; this one wait orders its ops behind them. */
    for (int32_t i : ring_order_) {
        Place& p = place_[i];
        if (!p.retired && p.li == li) RAD_TRY(rad_event_wait(s, p.done));
    }
    /* Earlier layers are done: layers do not interleave, so entering `li` guarantees all ops of
     * any earlier layer have been issued on `s`. Retire every active earlier placement even if an
     * op variant skipped its declared last op, recording `free` on `s` when after_op did not. */
    for (int32_t i : ring_order_) {
        Place& p = place_[i];
        if (p.retired || p.li >= li) continue;
        if (!p.free_rec) {
            RAD_TRY(rad_event_record(p.free, s));
            p.free_rec = true;
        }
        retire(p);
    }
    /* Stage further ahead into the freed room. */
    if (next_ <= li) next_ = li + 1;
    const bool was = *resync;
    RAD_TRY(stage_ahead(li, resync));
    *resync = *resync || was;
    return RAD_OK;
}

/* A layer's last op: record `free` behind it so a lapping copy can start as early as possible.
 * The op may repeat for another pass of rows, moving `free` again, which is why the copies are
 * retired only when the next layer starts. */
int PrefillStager::after_op(rad_op h, RadStream s) {
    if ((size_t)h >= last_of_.size()) return RAD_OK;
    const int32_t li = last_of_[(size_t)h];
    if (li < 0) return RAD_OK;
    for (int32_t i : ring_order_) {
        Place& p = place_[i];
        if (p.retired || p.li != li) continue;
        RAD_TRY(rad_event_record(p.free, s));
        p.free_rec = true;
        p.read = true;
    }
    return RAD_OK;
}

/* Retire everything this pass staged. Then, when the next step continues a prompt, stage its
 * trunk pass's first layers, layer k paced on this pass's layer n - kLead + k, as if the two
 * passes were one. */
int PrefillStager::end_pass(RadStream s) {
    if (!armed_) return RAD_OK;
    armed_ = false;
    int rc = RAD_OK;
    for (int32_t i : ring_order_) {
        Place& p = place_[i];
        if (p.retired) continue;
        const int r = rad_event_record(p.free, s);
        if (r < 0 && rc >= 0) rc = r;
        p.free_rec = r >= 0 || p.free_rec;
        retire(p);
    }
    if (rc < 0 || !next_prefill_) return rc;
    const int32_t n = (int32_t)layers_.size();
    for (int32_t k = 0; k < kLead && k < n; ++k) {
        const int32_t g = n - kLead + k;
        if (g < first_li_ || gate_li_[g % kGates] != g) break;
        int got = kLater;
        RAD_TRY(stage_layer(k, /*now=*/false, gate_[g % kGates], &got));
        if (got == kLater) break;
        n_early_ = k + 1;
    }
    return RAD_OK;
}

/* ================================================================== the file stager */
FileStager::~FileStager() {
    for (int b = 0; b < 2; ++b) {
        if (done_[b]) rad_event_destroy(done_[b]);
        if (free_[b]) rad_event_destroy(free_[b]);
    }
    if (scratch_) rad_dev_free(scratch_, RAD_MEM_HOST_PINNED);
}

int FileStager::init(const Program& prog, const Plan& plan, Mover* mover,
                     RouteCounts routes, void* routes_ud) {
    layers_.clear();
    first_of_.clear();
    span_of_.clear();
    pass_last_.clear();
    for (int b = 0; b < 2; ++b) {
        free_rec_[b] = pending_[b] = false;
        holds_[b] = -1;
        rd_[b].clear();
    }
    cur_ = -1;
    cur_entry_ = RAD_NULL_HANDLE;
    armed_ = false;
    first_op_ = false;
    if (scratch_) {
        rad_dev_free(scratch_, RAD_MEM_HOST_PINNED);
        scratch_ = nullptr;
    }
    scratch_n_ = 0;
    if (!mover) return RAD_OK;

    /* Routing-aware reads. The source may still decline per layer (a layer that has not
     * reported yet is read whole). */
    routes_ = routes;
    routes_ud_ = routes_ud;
    if (routes_ && prog.meta.n_expert > 0) {
        scratch_n_ = prog.meta.n_expert;
        scratch_ = (int32_t*)rad_dev_alloc((size_t)scratch_n_ * sizeof(int32_t),
                                           RAD_MEM_HOST_PINNED);
        if (!scratch_) { scratch_n_ = 0; routes_ = nullptr; }
    }
    /* A pass's rows each route n_expert_used of the model's n_expert experts, so a pass of
     * kWholeRows * n_expert / n_expert_used rows routes kWholeRows to an expert on average, on
     * every rank: an expert-parallel rank holds fewer experts and gets their share of the rows. */
    whole_rows_ = routes_ && prog.meta.n_expert_used > 0
                      ? (kWholeRows * prog.meta.n_expert + prog.meta.n_expert_used - 1) /
                            prog.meta.n_expert_used
                      : 0;
    whole_ = false;

    /* The plan's file-tier units, and under a dynamic plan every movable routed unit of a class
     * that has some: a deposit can relabel those to the file tier (see stager.h, "which units").
     * A unit declared and never read has no op span and is left out. */
    auto on_file = [](const MoveUnit& mu) {
        return mu.tier == Tier::SSD && mu.access == RAD_ACCESS_CONDITIONAL;
    };
    std::vector<uint8_t> file_class(plan.classes.size(), 0);
    for (const MoveUnit& mu : plan.units)
        if (on_file(mu) && mu.slab_class >= 0 && (size_t)mu.slab_class < file_class.size())
            file_class[(size_t)mu.slab_class] = 1;
    auto may_be = [&](const MoveUnit& mu) {
        return on_file(mu) ||
               (plan.dynamic && mu.access == RAD_ACCESS_CONDITIONAL && mu.movable &&
                mu.expert >= 0 && mu.slab_class >= 0 && (size_t)mu.slab_class < file_class.size() &&
                file_class[(size_t)mu.slab_class]);
    };
    size_t c = 0;
    layers_ = routed_layers(plan, may_be, &c);
    bool wide = !layers_.empty();
    if (c > 0) {
        wide = false;
        layers_ = routed_layers(plan, on_file, &c);
    }
    if (layers_.empty()) return RAD_OK;
    /* A layer's copies stay published until the next one starts, so interleaved layers would need
     * a third buffer for the read-ahead; with no fallback address, such a plan is refused. */
    if (c > 0) {
        RAD_ERR("file stager: routed layers %d and %d are read by interleaved ops (%d..%d and "
                "%d..%d), and a routed layer read from the container is published one layer at a "
                "time", layers_[c - 1].layer, layers_[c].layer, layers_[c - 1].first_op,
                layers_[c - 1].last_op, layers_[c].first_op, layers_[c].last_op);
        layers_.clear();
        return RAD_E_UNSUPPORTED;
    }

    buf_[0] = mover->file_buffer(0);
    buf_[1] = mover->file_buffer(1);
    cap_ = mover->file_buffer_bytes();
    if (!buf_[0] || !buf_[1] || cap_ < plan.file_layer_max) {
        RAD_ERR("file stager: the plan reads %zu routed layers from the container and the mover "
                "holds no buffers for them", layers_.size());
        layers_.clear();
        return RAD_E_STATE;
    }
    index_layer_ops(prog.ops.size(), layers_, &first_of_, nullptr, &span_of_);
    mover_ = mover;
    if (wide) {
        std::vector<int32_t> more;
        for (const Layer& L : layers_)
            for (int32_t u : L.units)
                if (!on_file(plan.units[(size_t)u])) more.push_back(u);
        mover_->cover_file_units(more);
    }
    for (int b = 0; b < 2; ++b)
        if ((!done_[b] && rad_event_create_local(&done_[b]) < 0) ||
            (!free_[b] && rad_event_create_local(&free_[b]) < 0)) {
            layers_.clear();
            return RAD_E_DEVICE;
        }
    return RAD_OK;
}

/* Arms for every pass: a file-tier unit has no other address, so an unarmed pass would reach its
 * first routed layer with null expert pointers. */
bool FileStager::begin_pass(const RadBatch* b) {
    armed_ = enabled() && b;
    if (!armed_) return false;
    holds_[0] = holds_[1] = -1;
    cur_ = -1;
    cur_entry_ = RAD_NULL_HANDLE;
    first_op_ = true;
    pass_kind_ = PassKind{ b->draft_pass, b->gen, b->enc };
    last_issued_ = -1;
    whole_ = whole_rows_ > 0 && b->n_tok >= whole_rows_;
    deposit_ = !(b->phase == RAD_PHASE_PREFILL && b->n_tok > 0);
    return true;
}

bool FileStager::will_issue(int32_t li) const {
    const auto it = pass_last_.find(pass_kind_);
    return it == pass_last_.end() || layers_[(size_t)li].first_op <= it->second;
}

bool FileStager::counted(int32_t li) const {
    if (!routes_ || whole_) return false;
    int64_t n = 0;
    const int32_t* dev = routes_(routes_ud_, layers_[(size_t)li].layer, &n);
    return dev && n > 0 && n <= scratch_n_;
}

/* Called only at the layer's trigger or a repeat of it, so the router of the rows about to run
 * has been issued on `s` ahead of the copy. The drain costs far less than the read it decides. */
int FileStager::counts(int32_t li, RadStream s, const int32_t** ecnt, int32_t* n_expert) {
    *ecnt = nullptr;
    *n_expert = 0;
    if (!routes_) return RAD_OK;
    int64_t n = 0;
    const int32_t* dev = routes_(routes_ud_, layers_[(size_t)li].layer, &n);
    if (!dev || n <= 0 || n > scratch_n_) return RAD_OK;
    RAD_TRY(rad_memcpy_async(scratch_, dev, (size_t)n * sizeof(int32_t), s));
    RAD_TRY(rad_stream_sync(s));
    *ecnt = scratch_;
    *n_expert = (int32_t)n;
    return RAD_OK;
}

/* Read layer `li` into its buffer: with this pass's counts when the source has them (only at the
 * layer's trigger), whole otherwise. A layer with nothing on the file tier now is not held. */
int FileStager::start(int32_t li, RadStream s, bool* resync) {
    const int b = li & 1;
    if (holds_[b] >= 0) return RAD_E_STATE;     /* released before the next read, by construction */
    const Layer& L = layers_[(size_t)li];
    if (!mover_->on_file_tier(L.units)) return RAD_OK;
    const int32_t* ecnt = nullptr;
    int32_t n_expert = 0;
    if (counted(li)) RAD_TRY(counts(li, s, &ecnt, &n_expert));
    /* The layer read, the one held in the other buffer, and the one whose ops are being issued
     * (cur_: it may hold nothing on the file tier, and so be held by neither): their pooled units
     * must keep their addresses. */
    const int32_t protect[3] = { L.layer, holds_[b ^ 1] >= 0 ? layers_[(size_t)holds_[b ^ 1]].layer
                                                              : -1,
                                 cur_ >= 0 ? layers_[(size_t)cur_].layer : -1 };
    rd_[b].clear();
    holds_[b] = li;
    *resync = true;
    RAD_TRY(mover_->stage_file_units(L.units, buf_[b], cap_, free_rec_[b] ? free_[b] : nullptr,
                                     done_[b], &rd_[b], ecnt, n_expert, protect, 3, deposit_));
    pending_[b] = rd_[b].copied;
    return RAD_OK;
}

/* Another slice of the current layer's rows: its router has rewritten the counts, and an expert
 * the earlier slices did not route is read now. The buffer is the layer's, and the new units are
 * packed after the ones already there, so nothing is waited on before the copies. */
int FileStager::top_up(int32_t li, RadStream s, bool* resync) {
    const int b = li & 1;
    if (holds_[b] != li || rd_[b].skipped.empty()) return RAD_OK;
    const int32_t* ecnt = nullptr;
    int32_t n_expert = 0;
    RAD_TRY(counts(li, s, &ecnt, &n_expert));
    /* The earlier slices were read with counts, so the source has them; were it to decline,
     * everything left is read. A slice that routes nothing new changes nothing. */
    if (!mover_->routes_any(rd_[b].skipped, ecnt, n_expert)) return RAD_OK;
    again_.swap(rd_[b].skipped);
    rd_[b].skipped.clear();
    rd_[b].copied = false;
    const int32_t protect[3] = { layers_[(size_t)li].layer,
                                 holds_[b ^ 1] >= 0 ? layers_[(size_t)holds_[b ^ 1]].layer : -1,
                                 cur_ >= 0 ? layers_[(size_t)cur_].layer : -1 };
    *resync = true;
    const int rc = mover_->stage_file_units(again_, buf_[b], cap_, nullptr, done_[b], &rd_[b],
                                            ecnt, n_expert, protect, 3, deposit_);
    if (rc < 0) {
        rd_[b].skipped.swap(again_);
        again_.clear();
        return rc;
    }
    again_.clear();
    if (rd_[b].copied) pending_[b] = true;
    return wait(b, s);
}

int FileStager::wait(int32_t b, RadStream s) {
    if (!pending_[b]) return RAD_OK;
    RAD_TRY(rad_event_wait(s, done_[b]));
    pending_[b] = false;
    ++waits_;
    return RAD_OK;
}

int FileStager::finish(int32_t b, RadStream s) {
    /* A read the pass never reached (a read-ahead past where it ended) still deposited into the
     * pool or admitted into the hot cache, whose publications outlive it: order the stream behind
     * those copies before anything later can read them. */
    RAD_TRY(wait(b, s));
    RAD_TRY(rad_event_record(free_[b], s));
    free_rec_[b] = true;
    mover_->unstage_units(rd_[b].staged);
    /* The skipped units' dummy publications go to null too. Hot-cache units are not unstaged:
     * their publications name their slots, which outlive the buffer. */
    mover_->unstage_units(rd_[b].skipped);
    rd_[b].clear();
    holds_[b] = -1;
    return RAD_OK;
}

int FileStager::before_op(rad_op h, RadStream s, bool* resync) {
    *resync = false;
    if ((int32_t)h > last_issued_) last_issued_ = (int32_t)h;

    /* Read the pass's first routed layer at its first op of any kind, when it is read whole. */
    if (first_op_) {
        first_op_ = false;
        const int32_t li = first_layer_at_or_after(layers_, (int32_t)h);
        if (li >= 0 && will_issue(li) && !counted(li)) RAD_TRY(start(li, s, resync));
    }

    if ((size_t)h >= first_of_.size()) return RAD_OK;
    int32_t li = first_of_[(size_t)h];
    if (li < 0) {
        const int32_t sl = span_of_[(size_t)h];
        if (sl < 0) return RAD_OK;
        if (sl == cur_) return h == cur_entry_ ? top_up(sl, s, resync) : RAD_OK;
        li = sl;
    }
    if (li == cur_) return top_up(li, s, resync);

    /* Entering layer `li`: the layer before is behind every op issued so far on this stream. */
    for (int b = 0; b < 2; ++b)
        if (holds_[b] >= 0 && holds_[b] != li) { RAD_TRY(finish(b, s)); *resync = true; }
    /* Read here unless read ahead: a counted layer always, a whole one the read-ahead skipped
     * (the learned bound said the pass ends before it). */
    if (holds_[li & 1] != li) RAD_TRY(start(li, s, resync));
    RAD_TRY(wait(li & 1, s));
    cur_ = li;
    cur_entry_ = h;

    const int32_t next = li + 1;
    if ((size_t)next < layers_.size() && will_issue(next) && !counted(next))
        RAD_TRY(start(next, s, resync));
    return RAD_OK;
}

int FileStager::end_pass(RadStream s) {
    if (!armed_) return RAD_OK;
    armed_ = false;
    pass_last_[pass_kind_] = last_issued_;
    int rc = RAD_OK;
    for (int b = 0; b < 2; ++b)
        if (holds_[b] >= 0) {
            const int r = finish(b, s);
            if (r < 0 && rc >= 0) rc = r;
        }
    cur_ = -1;
    return rc;
}

/* ================================================================== the layer stager */
LayerStager::~LayerStager() {
    for (int b = 0; b < 2; ++b) {
        if (done_[b]) rad_event_destroy(done_[b]);
        if (free_[b]) rad_event_destroy(free_[b]);
    }
}

int LayerStager::init(const Program& prog, const Plan& plan, Mover* mover) {
    layers_.clear();
    first_of_.clear();
    last_of_.clear();
    span_of_.clear();
    for (int b = 0; b < 2; ++b) {
        free_rec_[b] = pending_[b] = read_[b] = false;
        holds_[b] = -1;
        staged_[b].clear();
    }
    cur_ = -1;
    armed_ = false;
    first_op_ = false;
    if (!mover) return RAD_OK;

    size_t c = 0;
    layers_ = routed_layers(
        plan,
        [](const MoveUnit& mu) {
            return mu.site == Site::DeviceStaged && mu.expert < 0 && mu.layer >= 0;
        },
        &c);
    if (c > 0) {
        RAD_ERR("layer stager: dense layers %d and %d are read by interleaved ops (%d..%d and "
                "%d..%d)",
                layers_[c - 1].layer, layers_[c].layer, layers_[c - 1].first_op,
                layers_[c - 1].last_op, layers_[c].first_op, layers_[c].last_op);
        layers_.clear();
        return RAD_E_UNSUPPORTED;
    }
    if (layers_.empty()) return RAD_OK;

    index_layer_ops(prog.ops.size(), layers_, &first_of_, &last_of_, &span_of_);

    for (const Layer& L : layers_) {
        for (int32_t u : L.units) {
            const int32_t klass = plan.units[(size_t)u].slab_class;
            if (klass >= 0) {
                const int rc = mover->reserve_layer_stage(klass);
                if (rc < 0) {
                    layers_.clear();
                    return rc;
                }
            }
        }
    }

    for (int b = 0; b < 2; ++b)
        if ((!done_[b] && rad_event_create_local(&done_[b]) < 0) ||
            (!free_[b] && rad_event_create_local(&free_[b]) < 0)) {
            layers_.clear();
            return RAD_E_DEVICE;
        }
    mover_ = mover;
    pass_uses_.clear();
    return RAD_OK;
}

bool LayerStager::begin_pass(const RadBatch* b) {
    armed_ = enabled() && b != nullptr;
    if (!armed_) return false;
    holds_[0] = holds_[1] = -1;
    pending_[0] = pending_[1] = false;
    read_[0] = read_[1] = false;
    staged_[0].clear();
    staged_[1].clear();
    cur_ = -1;
    first_op_ = true;
    hit_ = false;
    pass_key_ = PassKey{ b->draft_pass, b->gen, b->enc };
    const auto it = pass_uses_.find(pass_key_);
    may_use_ = it == pass_uses_.end() ? true : it->second;
    return true;
}

int LayerStager::start(int32_t li, bool* resync) {
    const int b = li & 1;
    if (holds_[b] >= 0) return RAD_E_STATE;
    const Layer& L = layers_[(size_t)li];
    RadEvent after = free_rec_[b] ? free_[b] : nullptr;
    for (int32_t u : L.units) {
        const int rc = mover_->stage_layer_unit(u, b, after, done_[b]);
        if (rc < 0) {
            if (!staged_[b].empty()) {
                for (int32_t done_u : staged_[b]) mover_->republish(done_u);
                staged_[b].clear();
                if (resync) *resync = true;
            }
            return rc;
        }
        after = nullptr;
        staged_[b].push_back(u);
    }
    holds_[b] = li;
    pending_[b] = !L.units.empty();
    read_[b] = false;
    if (resync) *resync = true;
    return RAD_OK;
}

int LayerStager::release_slot(int b, RadStream s, bool* resync) {
    if (holds_[b] < 0) return RAD_OK;
    if (pending_[b]) {
        RAD_TRY(rad_event_wait(s, done_[b]));
        pending_[b] = false;
    }
    if (!read_[b]) {
        RAD_TRY(rad_event_record(free_[b], s));
        free_rec_[b] = true;
    }
    read_[b] = false;
    for (int32_t u : staged_[b]) mover_->republish(u);
    staged_[b].clear();
    holds_[b] = -1;
    if (resync) *resync = true;
    return RAD_OK;
}

int LayerStager::before_op(rad_op h, RadStream s, bool* resync) {
    *resync = false;
    if (first_op_) {
        first_op_ = false;
        if (may_use_) {
            const int32_t li = first_layer_at_or_after(layers_, (int32_t)h);
            if (li >= 0) RAD_TRY(start(li, resync));
        }
    }

    if ((size_t)h >= first_of_.size()) return RAD_OK;
    int32_t li = first_of_[(size_t)h];
    if (li < 0) {
        const int32_t sl = (size_t)h < span_of_.size() ? span_of_[(size_t)h] : -1;
        if (sl < 0 || sl == cur_) return RAD_OK;
        li = sl;
    }
    hit_ = true;
    if (li == cur_) return RAD_OK;

    for (int b = 0; b < 2; ++b)
        if (holds_[b] >= 0 && holds_[b] != li)
            RAD_TRY(release_slot(b, s, resync));

    const int b = li & 1;
    if (holds_[b] != li) RAD_TRY(start(li, resync));
    if (pending_[b]) {
        RAD_TRY(rad_event_wait(s, done_[b]));
        pending_[b] = false;
    }
    cur_ = li;

    const int32_t next = li + 1;
    if ((size_t)next < layers_.size()) RAD_TRY(start(next, resync));
    return RAD_OK;
}

int LayerStager::after_op(rad_op h, RadStream s) {
    if ((size_t)h >= last_of_.size()) return RAD_OK;
    const int32_t li = last_of_[(size_t)h];
    if (li < 0) return RAD_OK;
    const int b = li & 1;
    if (holds_[b] != li) return RAD_OK;
    RAD_TRY(rad_event_record(free_[b], s));
    free_rec_[b] = true;
    read_[b] = true;
    return RAD_OK;
}

int LayerStager::end_pass(RadStream s) {
    if (!armed_) return RAD_OK;
    armed_ = false;
    pass_uses_[pass_key_] = hit_;
    int rc = RAD_OK;
    for (int b = 0; b < 2; ++b)
        if (holds_[b] >= 0) {
            const int r = release_slot(b, s, nullptr);
            if (r < 0 && rc >= 0) rc = r;
        }
    cur_ = -1;
    return rc;
}

}  /* namespace rad */
