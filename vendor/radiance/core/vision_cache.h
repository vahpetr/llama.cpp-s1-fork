#pragma once
#include "vision_tag.h"
#include "rad_builder.h"
#include <chrono>
#include <list>
#include <vector>

namespace rad::ds41vision {
class Cache {
    using Clock = std::chrono::steady_clock;
    using Time = Clock::time_point;
    using Image = std::shared_ptr<mm::Item>;
    struct Entry {
        Scope token;
        Time expires;
        uint64_t hi, lo;
        int32_t h, w;
        int64_t dim;
        rad_buf out, span_rows;
        std::vector<uint8_t> types;
        std::vector<int32_t> expand, row_tokens;
        std::vector<uint16_t> embd, pixels;
        size_t bytes;
        bool same(const Scope& scope, const mm::Item& it, const RadEncoderDecl& enc) const {
            // Content hashes are a fast filter only. Compare all transformed patch
            // bytes, geometry, placeholder ids, row mapping and position types.
            return token == scope && hi == it.key_hi && lo == it.key_lo &&
                   h == it.grid_h && w == it.grid_w && dim == enc.n_embd &&
                   out == enc.out && span_rows == enc.span_rows &&
                   types == it.types && expand == it.expand && row_tokens == it.row_tokens &&
                   pixels == it.pixels;
        }
    };
    std::list<Entry> entries_;
    size_t budget_, bytes_ = 0;
    static constexpr size_t max_entries = 128;

    static bool eligible(const mm::Item& it, const RadEncoderDecl& e) {
        if (it.encoded || it.cancelled.load(std::memory_order_acquire) || it.seg_done ||
            e.modalities != RAD_MM_IMAGE || !e.out || e.n_aux != 0 ||
            e.align_dim != 0 || e.bound_dim != 0 ||
            e.patch_dim <= 0 || e.merge <= 0 || e.n_embd <= 0 || e.n_embd > 65536 ||
            it.kind != mm::Kind::Image || it.grid_t != 1 || it.n_seg != 1 ||
            it.grid_h <= 0 || it.grid_w <= 0 || it.grid_h > 65536 || it.grid_w > 65536 ||
            it.n_patch != (int64_t)it.grid_h * it.grid_w || it.n_patch > e.max_patches ||
            it.patch_dim != e.patch_dim || it.pixels.size() != (size_t)(it.n_patch * it.patch_dim) ||
            !it.segments.empty() || it.seg_prefix != 0 || it.prefix_at_origin ||
            it.valid || it.chunk_read || it.chunk_staged ||
            !it.aux_embd.empty() || !it.span_rows.empty())
            return false;
        if (e.span_rows) {
            return e.patch_dim == 592 && e.merge == 9 &&
                it.seg_at.size() == 1 && it.seg_at[0] == 0 &&
                it.rows_h == (it.grid_h + 2) / 3 && it.rows_w == (it.grid_w + 2) / 3 &&
                it.seg_rows == it.rows_h * it.rows_w && it.seg_rows <= e.max_patches / e.merge &&
                it.patch_raster && it.rope_1d &&
                it.types.size() == (size_t)(2 + it.rows_h * (it.rows_w + 1)) &&
                it.expand.size() == it.types.size() && it.row_tokens.size() == it.types.size();
        }
        return it.types.empty() && (it.seg_at.empty() || (it.seg_at.size() == 1 && it.seg_at[0] == 0)) &&
            it.n_patch % e.merge == 0 && it.seg_rows == it.n_patch / e.merge &&
            it.seg_rows > 0 && it.seg_rows <= e.max_patches / e.merge;
    }
    auto find(const Scope& token, const mm::Item& it, const RadEncoderDecl& enc, Time now) {
        auto found = entries_.end();
        for (auto p = entries_.begin(); p != entries_.end();) {
            if (p->expires <= now) {
                bytes_ -= p->bytes;
                p = entries_.erase(p);
                continue;
            }
            if (p->same(token, it, enc)) found = p;
            ++p;
        }
        return found;
    }
public:
    explicit Cache(size_t bytes) : budget_(bytes) {}
    bool enabled() const { return budget_ != 0; }
    size_t bytes() const { return bytes_; }
    size_t count() const { return entries_.size(); }

    bool restore(const Image& ip, const RadEncoderDecl& enc, Time now = Clock::now()) noexcept {
        auto* tag = std::get_deleter<Tag>(ip);
        if (!enabled() || !tag || !ip || !eligible(*ip, enc)) return false;
        auto p = find(tag->scope, *ip, enc, now);
        if (p == entries_.end()) return false;
        try { ip->embd = p->embd; } catch (...) { return false; }
        p->expires = now + std::chrono::minutes(30);
        entries_.splice(entries_.begin(), entries_, p);
        std::vector<uint16_t>().swap(ip->pixels);
        ip->seg_done = 1;
        ip->encoded = true;
        return true;
    }

    // Called only after successful tower synchronization and complete typed
    // readback, immediately before the driver would otherwise free the patches.
    void remember(const Image& ip, const RadEncoderDecl& enc, Time now = Clock::now()) noexcept {
        auto* tag = std::get_deleter<Tag>(ip);
        if (!enabled() || !tag || !ip || !eligible(*ip, enc)) return;
        auto& it = *ip;
        const size_t want_embd = (it.types.empty() ? (size_t)it.seg_rows : it.types.size()) *
                                 (size_t)enc.n_embd;
        if (it.embd.size() != want_embd) return;
        auto p = find(tag->scope, it, enc, now);
        if (p != entries_.end()) {
            p->expires = now + std::chrono::minutes(30);
            entries_.splice(entries_.begin(), entries_, p);
            return;
        }
        // Charge allocation capacity, entry metadata, list links and allocator overhead.
        const size_t charge = sizeof(Entry) + 256 + 2*(it.pixels.capacity()+it.embd.size()) +
            4*(it.expand.size()+it.row_tokens.size()) + it.types.size();
        if (charge > budget_) return;
        while (bytes_ > budget_ - charge || entries_.size() >= max_entries) {
            bytes_ -= entries_.back().bytes;
            entries_.pop_back();
        }
        try {
            Entry entry{tag->scope, now + std::chrono::minutes(30), it.key_hi, it.key_lo,
                        it.grid_h, it.grid_w, enc.n_embd, enc.out, enc.span_rows, it.types,
                        it.expand, it.row_tokens, it.embd, {}, charge};
            entry.bytes += entry.types.capacity() - entry.types.size() +
                4*(entry.expand.capacity()-entry.expand.size()) +
                4*(entry.row_tokens.capacity()-entry.row_tokens.size()) +
                2*(entry.embd.capacity()-entry.embd.size());
            if (entry.bytes > budget_ - bytes_) return;
            entries_.push_front(std::move(entry));
            entries_.front().pixels.swap(it.pixels);
            bytes_ += entries_.front().bytes;
        } catch (...) { /* Leave the completed image available for this request. */ }
    }
};
}
