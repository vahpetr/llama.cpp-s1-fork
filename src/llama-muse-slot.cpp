#include "llama-muse-slot.h"
#include "llama-kv-cache-iswa.h"

#define XXH_INLINE_ALL
#include "../vendor/hash/xxhash/xxhash.h"

#include <cstring>
#include <utility>

// MSWA v1 extends a *manual* slot only. The legacy target and SDFT
// already contain the visible SWA rows, in physical order with the holes
// squeezed out. Keep their positions authoritative. Only older, masked rows
// are written here. Reconstitute both rings off to the side before applying
// either one. In particular, no state reader or cache trust rule is relaxed.
namespace {
struct stream {
    std::vector<uint8_t> & bytes;
    bool reading;
    size_t cursor = 0;
    uint64_t check = 0;

    // Corruption detector over binding + logical layout + complete tensor rows.
    // As with SDFT the source must be a trusted local slot, not user input.
    void update(const void * src, size_t n) {
        check = XXH64(src, n, check);
    }

    bool transfer(void * p, size_t n) {
        if (n > LLAMA_MUSE_SLOT_MAX - cursor) {
            return false;
        }
        if (reading) {
            if (n > bytes.size() - cursor) {
                return false;
            }
            memcpy(p, bytes.data() + cursor, n);
        } else {
            bytes.resize(cursor + n);
            memcpy(bytes.data() + cursor, p, n);
        }
        cursor += n;
        return true;
    }

    bool match(uint32_t expected) {
        uint32_t value = expected;
        return transfer(&value, sizeof(value)) && value == expected;
    }
};

struct plane {
    ggml_tensor * tensor;
    std::vector<uint8_t> bytes;
};
} // namespace

struct llama_muse_slot {
    llama_kv_cache * local = nullptr;
    llama_kv_cells staged;
    uint32_t head = 0;
    std::vector<plane> planes;

    bool prepare(stream & io, llama_context * ctx, uint32_t n) {
        auto * kv = dynamic_cast<llama_kv_cache_iswa *>(llama_get_memory(ctx));
        if (!kv || !kv->get_base() || !kv->get_swa()) {
            return false;
        }
        llama_synchronize(ctx);
        const auto * base = kv->get_base();
        local = kv->get_swa();
        if (base->n_seq_max != 1 || base->n_stream != 1 || base->other ||
            local->n_seq_max != 1 || local->n_stream != 1 || local->other ||
            local->v_trans || local->has_cell_ext() || local->sparse.resize ||
            local->swa_type != LLAMA_SWA_TYPE_STANDARD || local->layers.empty()) {
            return false;
        }

        // Keep all global K/V exactly as loaded. Only the canonical linear
        // layout, including its next write head, is eligible.
        const auto & global = base->v_cells[0];
        if (global.get_has_shift() || global.get_used() != n || base->v_heads[0] != n) {
            return false;
        }
        for (uint32_t i = 0; i < n; ++i) {
            if (global.is_empty(i) || !global.seq_has(i, 0) || global.pos_get(i) != (int32_t) i) {
                return false;
            }
        }

        const auto & cells = local->v_cells[0];
        const uint32_t cap = cells.size();
        const uint32_t win = local->n_swa;
        if (!win || win >= cap || cap > 8192 || n <= win || cells.get_has_shift() ||
            !io.match(cap) || !io.match(win) || !io.match(local->layers.size())) {
            return false;
        }

        // map visible positions to the rows in the standard reader's layout
        std::vector<int32_t> visible(win, -1), pos(cap, -1);
        for (uint32_t i = 0; i < cap; ++i) {
            if (cells.is_empty(i)) {
                continue;
            }
            if (cells.seq_count(i) != 1 || !cells.seq_has(i, 0)) {
                return false;
            }
            const uint32_t p = cells.pos_get(i);
            if (p >= n) {
                return false;
            }
            pos[i] = p;
            if (p >= n - win) {
                visible[p - (n - win)] = i;
            }
        }
        if (io.reading && cells.get_used() != win) {
            return false;
        }
        head = local->v_heads[0];
        if (!io.transfer(&head, sizeof(head)) || head > cap ||
            !io.transfer(pos.data(), pos.size()*sizeof(pos[0]))) {
            return false;
        }
        io.update(&head, sizeof(head));
        io.update(pos.data(), pos.size()*sizeof(pos[0]));

        // Reject gaps, duplicate positions and data from another prefix. In
        // particular a compacted state may never gain a fictitious older row.
        std::vector<bool> seen(cap, false);
        std::vector<uint32_t> hidden;
        uint32_t used = 0;
        staged = cells;
        staged.reset();
        for (uint32_t i = 0; i < cap; ++i) {
            if (pos[i] == -1) {
                continue;
            }
            const uint32_t p = pos[i];
            if (p >= n || n - p > cap || seen[n - p - 1]) {
                return false;
            }
            seen[n - p - 1] = true;
            ++used;
            if (p < n - win) {
                hidden.push_back(i);
            } else if (visible[p - (n - win)] < 0) {
                return false;
            }
            staged.pos_set(i, p);
            staged.seq_add(i, 0);
        }
        if (used <= win || staged.seq_pos_min(0) != (int32_t) (n - used)) {
            return false;
        }

        size_t staged_size = 0;
        for (const auto & layer : local->layers) {
            for (auto * t : { layer.k_stream[0], layer.v_stream[0] }) {
                if (!t || t->type != GGML_TYPE_F16 || !ggml_is_contiguous(t) ||
                    t->ne[1] != cap || t->nb[1]*cap != ggml_nbytes(t) ||
                    ggml_nbytes(t) > LLAMA_MUSE_SLOT_MAX - staged_size ||
                    !io.match(layer.il) || !io.match(t->nb[1])) {
                    return false;
                }
                const size_t stride = t->nb[1];
                staged_size += ggml_nbytes(t);
                std::vector<uint8_t> raw(ggml_nbytes(t));
                ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
                // Unoccupied rows are not slot data. Never serialize their contents.
                std::vector<uint8_t> full(raw.size(), 0);
                for (uint32_t i = 0; i < cap; ++i) {
                    if (pos[i] < 0) {
                        continue;
                    }
                    if ((uint32_t) pos[i] >= n - win) {
                        const uint32_t src = visible[pos[i] - (n - win)];
                        memcpy(&full[i*stride], &raw[src*stride], stride);
                    } else if (!io.reading) {
                        memcpy(&full[i*stride], &raw[i*stride], stride);
                    }
                }
                for (const uint32_t i : hidden) {
                    if (!io.transfer(&full[i*stride], stride)) {
                        return false;
                    }
                }
                io.update(full.data(), full.size());
                if (io.reading) {
                    planes.push_back({ t, std::move(full) });
                }
            }
        }
        return true;
    }

    void apply() {
        for (const auto & p : planes) {
            ggml_backend_tensor_set(p.tensor, p.bytes.data(), 0, p.bytes.size());
        }
        local->v_cells[0] = std::move(staged);
        local->v_heads[0] = head;
    }
};

bool llama_muse_slot_state(llama_context * tgt, llama_context * dft, uint32_t n,
        const std::string & binding, std::vector<uint8_t> & bytes, bool restore) {
    if (!tgt || !dft || tgt == dft || !n || n > INT32_MAX || binding.empty() ||
        (restore && bytes.size() > LLAMA_MUSE_SLOT_MAX)) {
        return false;
    }
    try {
        if (!restore) {
            bytes.clear();
        }
        stream io{bytes, restore};
        io.update(binding.data(), binding.size());
        io.update(&n, sizeof(n));
        llama_muse_slot target, draft;
        if (!io.match(0x4157534d) || !io.match(1) || !io.match(n) ||
            !target.prepare(io, tgt, n) || !draft.prepare(io, dft, n)) {
            return false;
        }
        uint64_t check = io.check;
        if (!io.transfer(&check, sizeof(check)) || io.cursor != bytes.size() || check != io.check) {
            return false;
        }
        if (restore) {
            target.apply();
            draft.apply();
        }
        return true;
    } catch (const std::bad_alloc &) {
        return false;
    }
}
