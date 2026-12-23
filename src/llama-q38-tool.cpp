// [TAG_Q38_TOOL_PP] Process-local undo. Normal slot files intentionally omit
// rollback planes and stash. [TAG_Q38_TOOL_DELTA] Contiguous append only:
// save a bounded write set, no copy of the preceding KV rows or prefix cells.
#include "llama-q38-tool.h"
#include "llama-memory-transaction.h"
#include "llama-memory-hybrid-idx.h"

#include <array>
#include <cstring>

struct llama_q38_image {
    static constexpr uint32_t rows = llama_tool_delta_limits::batch_rows;
    uint32_t n;
    bool after;
    bool delta;
    uint32_t committed = 0;
    size_t bytes = 0;

    struct region {
        ggml_tensor * tensor;
        size_t first;
        size_t skip; // 0545 also verifies existing KV. Neither path overwrites it.
        std::vector<uint8_t> data;
    };
    std::vector<region> regions;
    std::vector<uint8_t> scratch;

    bool take(ggml_tensor * t, size_t start, size_t end, bool inspect) {
        const size_t first = delta ? start : 0;
        if (!t || !t->buffer || !ggml_is_contiguous(t) || end <= start || end > ggml_nbytes(t) ||
                end - first > (296u << 20) - bytes) { return false; }
        bytes += end - first;
        if (inspect) { return true; }
        scratch.resize(std::max(scratch.size(), end - first));
        regions.push_back({ t, first, start - first, std::vector<uint8_t>(end - first) });
        ggml_backend_tensor_get(t, regions.back().data.data(), first, end - first);
        return true;
    }

    struct recurrence {
        uint32_t head, used, n;
        int32_t rs_z;
        std::vector<llama_memory_recurrent::mem_cell> cells;
        std::vector<uint32_t> idx, depth, replay, half;
        std::vector<int32_t> ctl;

        void save(const llama_memory_recurrent & r) {
            head = r.head; used = r.used; n = r.n; rs_z = r.rs_z;
            cells = r.cells; idx = r.rs_idx; depth = r.rs_valid_depth;
            replay = r.replay_n; half = r.replay_half; ctl = r.gdn_ctl_cur;
        }
        void load(llama_memory_recurrent & r) const {
            r.gdn_release();
            r.head = head; r.used = used; r.n = n; r.rs_z = rs_z;
            r.cells = cells; r.rs_idx = idx; r.rs_valid_depth = depth;
            r.replay_n = replay; r.replay_half = half; r.gdn_ctl_cur = ctl;
        }
        bool same(const llama_memory_recurrent & r) const {
            const auto & a = cells[0];
            const auto & b = r.cells[0];
            return head == r.head && used == r.used && n == r.n && rs_z == r.rs_z &&
                   a.pos == b.pos && a.src == b.src && a.src0 == b.src0 && a.tail == b.tail &&
                   a.seq_id == b.seq_id && idx == r.rs_idx && depth == r.rs_valid_depth &&
                   replay == r.replay_n && half == r.replay_half && ctl == r.gdn_ctl_cur;
        }
    };
    std::array<recurrence, 2> rec;
    struct window {
        uint32_t head;
        llama_kv_cells cells, tail;
    };
    std::array<window, 4> kv;
    std::array<llama_memory_hybrid_idx *, 2> owner;
    std::array<std::vector<uint32_t>, 2> generations;
    std::array<uint64_t, 2> published{};

    bool layout(llama_kv_cache & k, bool main) const {
        if (k.other || k.v_trans || k.v_heads.size() != 1 || k.get_has_shift() ||
                k.get_size() != 1048576 || k.sparse_enabled() != main ||
                (main && !delta && k.sparse.committed != llama_sparse_kv::step)) { return false; }
        if (main && delta && (k.sparse.row_bytes != 544 || k.sparse.committed < n ||
                k.sparse.committed > k.get_size() || k.sparse.committed % llama_sparse_kv::step)) { return false; }
        return true;
    }

    static bool contiguous(const llama_kv_cells & c, uint32_t hi) {
        if (c.get_used() != hi || c.used_max_p1() != hi) { return false; }
        for (uint32_t i = 0; i < hi; ++i) {
            if (c.is_empty(i) || c.pos_get(i) != (llama_pos) i || !c.seq_has(i, 0) || c.seq_count(i) != 1) {
                return false;
            }
        }
        return true;
    }

    // The startup inspection checks the same descriptors and byte budget
    // as a full append, without accessing mapped data or changing the slot.
    bool capture(llama_context * ctx, int d, bool inspect = false) {
        if (!inspect) { llama_synchronize(ctx); }
        auto * m = owner[d] = dynamic_cast<llama_memory_hybrid_idx *>(llama_get_memory(ctx));
        if (!m || m->is_recr_none() != (d == 1) || !m->get_mem_idx() ||
                (m->get_qsa_store() && m->get_qsa_store()->pending_armed)) { return false; }
        if (delta) {
            auto * st = m->get_qsa_store();
            if (!st || st->ratio != 4 || st->strm.size() != 1 || st->phase != 0 ||
                    !st->pending.empty() || !st->pending_streams.empty()) { return false; }
            const auto & gen = st->strm[0].gen;
            if (gen.size() < n + rows) { return false; }
            if (!inspect) { generations[d].assign(gen.begin() + n, gen.begin() + n + rows); }
            published[d] = st->stats.n_publish;
        }
        const auto & r = *m->get_mem_recr();
        if (r.size != 1 || r.cells.size() != 1 || (!d && (!r.gdn_replay || r.n_rs_seq != 5))) { return false; }
        if (!inspect) { rec[d].save(r); }
        for (auto * planes : { &r.r_l, &r.s_l, &r.p_l, &r.st_l }) {
            for (auto * t : *planes) {
                if (t && (d || !take(t, 0, ggml_nbytes(t), inspect))) { return false; }
            }
        }
        for (int idx : { 0, 1 }) {
            auto & k = *(idx ? m->get_mem_idx() : m->get_mem_attn());
            const uint32_t live = after ? n + rows : n;
            if (!layout(k, !d && !idx) || k.layers.size() != (d ? 1u : 12u)) { return false; }
            if (!inspect) {
                if (k.v_heads[0] != live || !contiguous(k.v_cells[0], live)) { return false; }
                auto & w = kv[d*2 + idx];
                w.head = live;
                if (!delta) { w.cells = k.v_cells[0].cp(0, live); }
                w.tail = k.v_cells[0].cp(n, rows);
            }
            uint32_t end = n + rows;
            if (k.sparse_enabled() && !inspect) {
                committed = k.sparse.committed;
                if (committed < live) { return false; }
                // Never access an unmapped byte. On growth, the backend zeroes
                // the new page before binding. Undo unbinds it after the fences.
                end = std::min(end, committed);
            }
            for (const auto & layer : k.layers) {
                if (!layer.k || bool(layer.v) == bool(idx)) { return false; }
                for (auto * t : { layer.k, layer.v }) {
                    if (!t) { continue; }
                    if (t->ne[1] != k.get_size() || t->nb[1] != (idx ? 136u : d ? 1024u : 544u) ||
                            (end != n && !take(t, n*t->nb[1], end*t->nb[1], inspect))) { return false; }
                }
            }
        }
        return true;
    }

    bool transfer(llama_context * tgt, llama_context * dft, bool apply, bool before_use) {
        // Only the server thread owns this pair. Synchronize BOTH contexts
        // before touching a binding, also on cancellation between target/MTP.
        for (int d : { 0, 1 }) {
            auto * ctx = d ? dft : tgt;
            llama_synchronize(ctx);
            auto * m = owner[d];
            if (m != llama_get_memory(ctx) || !layout(*m->get_mem_attn(), !d) ||
                    !layout(*m->get_mem_idx(), false)) { return false; }
            if (delta) {
                auto * st = m->get_qsa_store();
                if (!st || st->strm.size() != 1 || st->strm[0].gen.size() < n + rows ||
                        (!apply && (st->pending_armed || !st->pending.empty() || !st->pending_streams.empty()))) {
                    return false;
                }
            }
        }
        auto & attn = *owner[0]->get_mem_attn();
        auto & pages = attn.sparse;
        if (delta && pages.committed != committed) {
            if (!apply) { return false; }
            if (after) {
                if (pages.committed >= committed || committed - pages.committed != llama_sparse_kv::step ||
                        !pages.admit(n + rows, attn.get_size(), attn.n_pad) ||
                        !pages.ensure(n + rows, attn.get_size(), attn.n_pad) ||
                        pages.committed != committed) { return false; }
            } else if (pages.committed < committed || pages.committed - committed != llama_sparse_kv::step) {
                return false;
            }
        }
        for (auto & part : regions) {
            const size_t len = part.data.size();
            if (apply) {
                ggml_backend_tensor_set(part.tensor, part.data.data() + part.skip, part.first + part.skip, len - part.skip);
            }
            ggml_backend_tensor_get(part.tensor, scratch.data(), part.first, len);
            if (memcmp(part.data.data(), scratch.data(), len)) { return false; }
        }
        for (int d : { 0, 1 }) {
            auto * m = owner[d];
            auto & r = *m->get_mem_recr();
            if (apply) { rec[d].load(r); }
            // Hybrid-idx's MTP context has no recurrent layers. The mandatory
            // ordinary seq_rm(n, -1) clears its empty cursor before each prompt.
            if (!(d && before_use && !r.used && r.cells[0].pos == -1) && !rec[d].same(r)) { return false; }
            for (int idx : { 0, 1 }) {
                auto & k = *(idx ? m->get_mem_idx() : m->get_mem_attn());
                auto & c = k.v_cells[0];
                const auto & w = kv[d*2 + idx];
                if (apply) {
                    c.set(n, w.tail);
                    k.v_heads[0] = w.head;
                }
                if (k.v_heads[0] != w.head || !contiguous(c, w.head)) { return false; }
                for (uint32_t i = delta ? n : 0; i < (delta ? n + rows : w.head); ++i) {
                    if (delta && !after) {
                        if (!c.is_empty(i) || !w.tail.is_empty(i - n)) { return false; }
                        continue;
                    }
                    const auto & a = c.ext_get(i);
                    const auto & b = delta ? w.tail.ext_get(i - n) : w.cells.ext_get(i);
                    if (a.x != b.x || a.y != b.y || a.tok != b.tok) { return false; }
                }
            }
            auto * st = m->get_qsa_store();
            if (delta) {
                auto begin = st->strm[0].gen.begin() + n;
                if (apply) {
                    // Discard all transient stamps (also the F16 mirror) and
                    // invalidate the census before its next incremental update.
                    if (st->pending_armed || !st->pending_streams.empty() || !st->pending.empty()) {
                        st->publish(false);
                    }
                    for (auto & mirror : st->mir_layout) { mirror.valid = false; }
                    std::copy(generations[d].begin(), generations[d].end(), begin);
                }
                if (!std::equal(generations[d].begin(), generations[d].end(), begin)) { return false; }
            }
            if (apply && st) { st->reset_stream(0); }
        }
        return !delta || after || !apply || pages.undo_growth(committed, n, attn.get_size());
    }
};

bool llama_memory_supports_delta(llama_context * tgt, llama_context * dft) {
    llama_q38_image image = {};
    image.delta = true;
    return tgt && dft && image.capture(tgt, 0, true) && image.capture(dft, 1, true);
}

using llama_q38_image_ptr = std::unique_ptr<llama_q38_image>;
static llama_q38_image_ptr llama_q38_capture(llama_context * tgt, llama_context * dft, uint32_t n, bool after, bool delta) {
    if (!n || n > (delta ? llama_tool_delta_limits::max_input : llama_sparse_kv::step) - llama_q38_image::rows) { return {}; }
    auto image = std::make_unique<llama_q38_image>();
    image->n = n;
    image->after = after;
    image->delta = delta;
    if (!image->capture(tgt, 0) || !image->capture(dft, 1)) { return {}; }
    return image;
}

// Check the actual indexer write generations and the graph's successful
// store publications. A threshold alone does not prove that QSA ran.
static bool llama_q38_transition(const llama_q38_image_ptr & before, const llama_q38_image_ptr & after, bool expect_qsa) {
    if (!before || !after || !before->delta || !after->delta || before->n != after->n ||
            before->after || !after->after || before->owner != after->owner) { return false; }
    for (int d : { 0, 1 }) {
        // The 2048-token MTP catch-up is cache-only even above the threshold.
        if (after->published[d] != before->published[d] + (expect_qsa && !d ? 1 : 0)) { return false; }
        for (uint32_t i = 0; i < llama_q38_image::rows; ++i) {
            if (after->generations[d][i] != before->generations[d][i] + 1u) { return false; }
        }
    }
    return true;
}

namespace {
struct hybrid_idx_append final : llama_memory_append_backend {
    llama_context * target;
    llama_context * draft;
    llama_q38_image_ptr before;
    llama_q38_image_ptr after;

    hybrid_idx_append(llama_context * t, llama_context * d, llama_q38_image_ptr prior)
        : target(t), draft(d), before(std::move(prior)) {}

    bool capture_after() override {
        const auto n = before->n;
        after = llama_q38_capture(target, draft, n, true, before->delta);
        return after && (!before->delta ||
                (llama_q38_tool::growth(n, before->committed, after->committed) &&
                 llama_q38_transition(before, after, llama_q38_tool::route_qsa(n))));
    }
    bool matches_before() override {
        return before->transfer(target, draft, false, true);
    }
    bool restore_verified(bool prepared) override {
        auto & image = prepared ? after : before;
        return image && image->transfer(target, draft, true, false);
    }
    stats usage() const override {
        return {before->committed, after ? after->committed : 0, before->bytes,
                after ? after->bytes : 0, llama_q38_tool::route_qsa(before->n)};
    }
};
} // namespace

llama_memory_transaction llama_memory_begin_append(
        llama_context * target, llama_context * draft, uint32_t start, uint32_t rows, bool delta) try {
    if (!target || !draft || rows != llama_q38_image::rows) { return {}; }
    auto prior = llama_q38_capture(target, draft, start, false, delta);
    if (!prior) { return {}; }
    return llama_memory_transaction(std::make_unique<hybrid_idx_append>(target, draft, std::move(prior)));
} catch (...) {
    return {}; // no mutation before capture succeeds
}
