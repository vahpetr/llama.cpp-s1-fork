/* prefix_file.cpp -- the prefix cache across a restart (--prefix-cache-save); see prefix.h.
 *
 * Layout, native byte order (the identity names the build, so a file never crosses machines it
 * could be misread on):
 *
 *   u32 identity length, identity bytes (the caller's, plus the slot and block sizes),
 *   u64 entries, u64 snapshots, u64 sessions,
 *   entries:   hash, u64 age ns, i64 depth, u8 children, i32 tokens[block], slot bytes
 *   snapshots: hash, u64 session, i64 pos, u64 age ns, slot bytes
 *   sessions:  u64 id, i64 tokens, u64 first-seen age, u64 last-used age, u32 label length,
 *              label, u64 chain length, hashes
 *   u64 checksum of everything after the identity.
 *
 * Entries are written most valuable first (recent, then shallow), so a smaller host tier at load
 * keeps what it would have kept anyway and skips the rest. */
#include "mem/kvtier.h"
#include "mem/prefix.h"

#include "rad_internal.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <unordered_set>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace rad {

namespace {

/* Restored sessions get ids no request of this process takes: request ids count up from one, so
 * the top bit keeps them apart and leaves each saved id distinct. */
constexpr uint64_t kRestoredId = 1ull << 63;

/* Not FNV-1a (the core's fnv() copies hash a byte at a time, ~8x slower on tens of GiB): FNV's
 * constants over 64-bit words with a shift to mix the high bits down. It guards against a short or
 * damaged file, not an adversary. Writer and reader call it with the same record boundaries. */
uint64_t sum64(uint64_t h, const void* p, size_t n) {
    const unsigned char* b = static_cast<const unsigned char*>(p);
    for (; n >= 8; n -= 8, b += 8) {
        uint64_t w;
        std::memcpy(&w, b, 8);
        h = (h ^ w) * 0x100000001b3ull;
        h ^= h >> 29;
    }
    for (; n; --n, ++b) h = (h ^ *b) * 0x100000001b3ull;
    return h;
}

struct Out {
    FILE* f = nullptr;
    uint64_t sum = 0xcbf29ce484222325ull;
    bool ok = true;
    void raw(const void* p, size_t n) {
        if (ok && n && std::fwrite(p, 1, n, f) != n) ok = false;
    }
    void put(const void* p, size_t n) { sum = sum64(sum, p, n); raw(p, n); }
    template <class T> void val(const T& v) { put(&v, sizeof v); }
};

struct In {
    FILE* f = nullptr;
    uint64_t sum = 0xcbf29ce484222325ull;
    uint64_t rem = 0;
    bool ok = true;
    bool raw(void* p, size_t n) {
        if (!ok) return false;
        if (n > rem) { ok = false; return false; }
        if (n && std::fread(p, 1, n, f) != n) { ok = false; return false; }
        rem -= n;
        return true;
    }
    bool get(void* p, size_t n) {
        if (!raw(p, n)) return false;
        sum = sum64(sum, p, n);
        return true;
    }
    template <class T> bool val(T* v) { return get(v, sizeof *v); }
};

uint64_t age_of(uint64_t now, uint64_t t) { return now > t ? now - t : 0; }
/* After a host reboot the monotonic clock can be younger than an entry: such entries all land on
 * the clock's start, still ordered by depth on the host list. */
uint64_t stamp_of(uint64_t now, uint64_t age) { return now - std::min(age, now - 1); }

int64_t slot_bytes_of(const HostArena* a) { return a && a->enabled() ? a->slot_bytes() : 0; }

/* The caller's identity plus what this file's records are cut to. */
std::string file_id(const std::string& identity, int64_t slot, int64_t ck, int64_t block) {
    return identity + fmt("; slot %lld, snapshot %lld, block %lld", (long long)slot, (long long)ck,
                          (long long)block);
}

uint64_t remap_saved_sid(std::unordered_map<uint64_t, uint64_t>* sid_map, uint64_t* next_sid,
                         uint64_t id) {
    auto [it, inserted] = sid_map->emplace(id, kRestoredId | *next_sid);
    if (inserted) ++(*next_sid);
    return it->second;
}

}  /* namespace */

void PrefixCache::collect_save_entries_locked(uint64_t now, SaveSnapshot* out,
                                              std::unordered_set<BlockHash, BlockHashHash>* want,
                                              std::unordered_map<uint64_t, uint64_t>* sid_map,
                                              uint64_t* next_sid) const {
    IdleTiers& T = *tiers_;
    /* Rows, minus the adapter ones: an adapter's load uid is in every block's key, and the next
     * process loads it under a new one. Their blocks and snapshots stay out with them. */
    struct RowRef { uint64_t id; const IdleTiers::Session* s; };
    std::vector<RowRef> rows;
    for (const auto& [id, s] : T.sessions_) {
        if (s.last_lora_slot >= 0 || s.chain.empty()) continue;
        rows.push_back({ id, &s });
        want->insert(s.chain.begin(), s.chain.end());
    }

    struct EntRef { const BlockHash* key; const Entry* e; const IdleTiers::Rec* r; };
    std::vector<EntRef> ents;
    for (const BlockHash& h : *want) {
        auto e = map_.find(h);
        auto r = T.recs_.find(h);
        if (e == map_.end() || r == T.recs_.end()) continue;
        const IdleTiers::Rec& rec = r->second;
        if (rec.host_slot < 0 || rec.pending || rec.doomed) continue;
        ents.push_back({ &e->first, &e->second, &rec });
    }
    std::sort(ents.begin(), ents.end(), [](const EntRef& a, const EntRef& b) {
        return a.e->used_ns != b.e->used_ns ? a.e->used_ns > b.e->used_ns : a.r->depth < b.r->depth;
    });

    out->slot_bytes = T.arena_.slot_bytes();
    out->ents.reserve(ents.size());
    for (const EntRef& x : ents) {
        const void* ptr = T.arena_.at(x.r->host_slot);
        if (!ptr) continue;
        SaveSnapshot::Ent e;
        e.key = *x.key;
        e.age_ns = age_of(now, x.e->used_ns);
        e.depth = x.r->depth;
        e.n_children = x.e->n_children;
        e.tokens = x.e->tokens;
        e.host_slot = x.r->host_slot;
        e.data = ptr;
        out->ents.push_back(std::move(e));
    }
    out->rows.reserve(rows.size());
    for (const RowRef& r : rows) {
        const IdleTiers::Session& s = *r.s;
        SaveSnapshot::Row row;
        row.id = remap_saved_sid(sid_map, next_sid, r.id);
        row.n_tokens = s.n_tokens;
        row.first_age_ns = age_of(now, s.first_seen_ns);
        row.last_age_ns = age_of(now, s.last_used_ns);
        row.label = s.label;
        row.chain = s.chain;
        out->rows.push_back(std::move(row));
    }
}

void PrefixCache::collect_save_ckpts(uint64_t now, const HostArena* ck_store,
                                     const std::unordered_set<BlockHash, BlockHashHash>& want,
                                     bool skip_reserved,
                                     const std::unordered_set<int32_t>* skip_ck_slots,
                                     std::unordered_map<uint64_t, uint64_t>* sid_map,
                                     uint64_t* next_sid,
                                     std::vector<SaveSnapshot::Ck>* out) const {
    for (const auto& [h, c] : ck_by_prefix_) {
        if (!c.valid || c.slot < 0 || !want.count(h)) continue;
        if (skip_reserved && reserved(h)) continue;
        if (skip_ck_slots && skip_ck_slots->count(c.slot)) continue;
        const void* ptr = ck_store->at(c.slot);
        if (!ptr) continue;
        SaveSnapshot::Ck ck;
        ck.prefix = c.prefix;
        ck.session = remap_saved_sid(sid_map, next_sid, c.session);
        ck.pos = c.pos;
        ck.age_ns = age_of(now, c.used_ns);
        ck.ck_slot = c.slot;
        ck.data = ptr;
        out->push_back(std::move(ck));
    }
}

int PrefixCache::prepare_save(const std::string& identity, HostArena* ck_store, SaveSnapshot* out,
                              const std::unordered_set<int32_t>* skip_ck_slots) const {
    if (!out) return RAD_E_INVAL;
    *out = SaveSnapshot{};
    if (!enabled_ || !tiers_ || !tiers_->host_on() || !demotable_) return RAD_E_UNSUPPORTED;
    IdleTiers& T = *tiers_;
    const uint64_t now = rad_mono_ns();
    std::unordered_set<BlockHash, BlockHashHash> want;
    std::unordered_map<uint64_t, uint64_t> sid_map;
    uint64_t next_sid = 1;
    {
        std::lock_guard lk(T.mu_);
        /* Build metadata copies before pinning so a vector allocation failure cannot leak pins. */
        collect_save_entries_locked(now, out, &want, &sid_map, &next_sid);
        /* Pin host slots after all allocations under T.mu_ have succeeded. */
        size_t kept = 0;
        for (size_t i = 0; i < out->ents.size(); ++i) {
            if (!T.arena_.pin(out->ents[i].host_slot)) continue;
            if (kept != i) out->ents[kept] = std::move(out->ents[i]);
            ++kept;
        }
        out->ents.resize(kept);
    }

    /* Checkpoint arena is governed by the caller's scheduler lock (not T.mu_), matching
     * finish_save(). Build metadata first, then pin. */
    const int64_t ck_bytes = slot_bytes_of(ck_store);
    out->id = file_id(identity, out->slot_bytes, ck_bytes, block_size_);
    out->block_size = block_size_;
    out->ck_bytes = ck_bytes;
    if (ck_bytes > 0 && ck_store) {
        std::vector<SaveSnapshot::Ck> cks;
        collect_save_ckpts(now, ck_store, want, /*skip_reserved=*/true, skip_ck_slots,
                           &sid_map, &next_sid, &cks);
        size_t kept = 0;
        for (size_t i = 0; i < cks.size(); ++i) {
            if (!ck_store->pin(cks[i].ck_slot)) continue;
            if (kept != i) cks[kept] = std::move(cks[i]);
            ++kept;
        }
        cks.resize(kept);
        out->cks = std::move(cks);
    }
    return RAD_OK;
}

void PrefixCache::finish_save(SaveSnapshot* snap, HostArena* ck_store) const {
    if (!snap) return;
    if (tiers_) {
        IdleTiers& T = *tiers_;
        std::lock_guard lk(T.mu_);
        bool unpinned_any = false;
        for (const SaveSnapshot::Ent& e : snap->ents)
            if (e.host_slot >= 0) {
                (void)T.arena_.unpin(e.host_slot);
                unpinned_any = true;
            }
        /* Unpinning restores host_lru_ eviction eligibility even when no slot had a deferred free,
         * so always clear wb_stuck_ to let deferred writebacks resume. */
        if (unpinned_any) T.wb_stuck_ = false;
    }
    if (ck_store) {
        for (const SaveSnapshot::Ck& c : snap->cks)
            if (c.ck_slot >= 0) (void)ck_store->unpin(c.ck_slot);
    }
    *snap = SaveSnapshot{};
}

int PrefixCache::write_save(const std::string& path, const SaveSnapshot& snap, FileStats* out) {
    if (!out) return RAD_E_INVAL;
    *out = FileStats{};
    if (snap.block_size <= 0 || snap.slot_bytes <= 0 || snap.ck_bytes < 0) return RAD_E_IO;
    for (const SaveSnapshot::Ent& x : snap.ents)
        if (!x.data || x.tokens.size() != (size_t)snap.block_size) return RAD_E_IO;
    for (const SaveSnapshot::Ck& c : snap.cks)
        if (!c.data || snap.ck_bytes <= 0) return RAD_E_IO;
    const std::string tmp = path + ".tmp";
    Out o;
    /* Owner-only and new: the file holds every saved conversation's token ids. A .tmp left by a
     * crash is removed first; one that cannot be (another user's) fails the exclusive create. */
    std::remove(tmp.c_str());
    const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    o.f = fd >= 0 ? ::fdopen(fd, "wb") : nullptr;
    if (!o.f && fd >= 0) ::close(fd);
    if (!o.f) {
        RAD_WARN("prefix cache: cannot write %s: %s", tmp.c_str(), std::strerror(errno));
        return RAD_E_IO;
    }
    std::setvbuf(o.f, nullptr, _IOFBF, 1 << 20);   /* records are a few small fields and a slot */
    const uint32_t id_len = (uint32_t)snap.id.size();
    o.raw(&id_len, sizeof id_len);
    o.raw(snap.id.data(), snap.id.size());
    o.val((uint64_t)snap.ents.size());
    o.val((uint64_t)snap.cks.size());
    o.val((uint64_t)snap.rows.size());
    for (const SaveSnapshot::Ent& x : snap.ents) {
        o.val(x.key);
        o.val(x.age_ns);
        o.val(x.depth);
        o.val(x.n_children);
        o.put(x.tokens.data(), (size_t)snap.block_size * sizeof(int32_t));
        o.put(x.data, (size_t)snap.slot_bytes);
    }
    for (const SaveSnapshot::Ck& c : snap.cks) {
        o.val(c.prefix);
        o.val(c.session);
        o.val(c.pos);
        o.val(c.age_ns);
        o.put(c.data, (size_t)snap.ck_bytes);
    }
    for (const SaveSnapshot::Row& r : snap.rows) {
        o.val(r.id);
        o.val(r.n_tokens);
        o.val(r.first_age_ns);
        o.val(r.last_age_ns);
        o.val((uint32_t)r.label.size());
        o.put(r.label.data(), r.label.size());
        o.val((uint64_t)r.chain.size());
        o.put(r.chain.data(), r.chain.size() * sizeof(BlockHash));
    }
    const uint64_t sum = o.sum;
    o.raw(&sum, sizeof sum);

    /* Written whole or not at all: a crash mid-write leaves only the .tmp, which is never read. */
    bool ok = o.ok && std::fflush(o.f) == 0 && ::fsync(::fileno(o.f)) == 0;
    out->bytes = (int64_t)std::ftell(o.f);
    ok = std::fclose(o.f) == 0 && ok;
    if (!ok || std::rename(tmp.c_str(), path.c_str()) != 0) {
        RAD_WARN("prefix cache: writing %s failed: %s", path.c_str(), std::strerror(errno));
        std::remove(tmp.c_str());
        return RAD_E_IO;
    }
    out->entries = (int64_t)snap.ents.size();
    out->snapshots = (int64_t)snap.cks.size();
    out->sessions = (int64_t)snap.rows.size();
    return RAD_OK;
}

int PrefixCache::save(const std::string& path, const std::string& identity,
                      const HostArena* ck_store, FileStats* out) const {
    if (!out) return RAD_E_INVAL;
    *out = FileStats{};
    if (!enabled_ || !tiers_ || !tiers_->host_on() || !demotable_) return RAD_E_UNSUPPORTED;
    IdleTiers& T = *tiers_;
    std::lock_guard lk(T.mu_);
    const uint64_t now = rad_mono_ns();

    std::unordered_set<BlockHash, BlockHashHash> want;
    std::unordered_map<uint64_t, uint64_t> sid_map;
    uint64_t next_sid = 1;
    SaveSnapshot snap;
    collect_save_entries_locked(now, &snap, &want, &sid_map, &next_sid);
    const int64_t ck_bytes = slot_bytes_of(ck_store);
    snap.id = file_id(identity, snap.slot_bytes, ck_bytes, block_size_);
    snap.block_size = block_size_;
    snap.ck_bytes = ck_bytes;
    if (ck_bytes > 0 && ck_store)
        collect_save_ckpts(now, ck_store, want, /*skip_reserved=*/false, nullptr,
                           &sid_map, &next_sid, &snap.cks);
    return write_save(path, snap, out);
}

int PrefixCache::load(const std::string& path, const std::string& identity, HostArena* ck_store,
                      FileStats* out) {
    if (!out) return RAD_E_INVAL;
    *out = FileStats{};
    In in;
    const int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return errno == ENOENT ? RAD_E_NOTFOUND : RAD_E_IO;
    auto cold = [&](const char* why) {
        RAD_WARN("prefix cache: %s is not used (%s); starting cold", path.c_str(), why);
        return RAD_E_FORMAT;
    };
    /* Its bytes are served as KV: only a file this server's user wrote and nobody else can
     * change is read. Validate ownership/mode and host-tier availability BEFORE unlinking so an
     * untrusted path or misconfigured server never deletes a file it did not consume. */
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_uid != ::geteuid() ||
        (st.st_mode & (S_IWGRP | S_IWOTH)) != 0) {
        ::close(fd);
        return cold("not a regular file owned and writable only by this server's user");
    }
    if (!enabled_ || !tiers_ || !tiers_->host_on() || !demotable_) {
        ::close(fd);
        return cold("this server has no host tier to load it into");
    }
    in.f = ::fdopen(fd, "rb");
    if (!in.f) { ::close(fd); return RAD_E_IO; }
    in.rem = st.st_size > 0 ? (uint64_t)st.st_size : 0;
    /* Used once, whatever happens below. */
    std::remove(path.c_str());
    struct Closer { FILE* f; ~Closer() { std::fclose(f); } } closer{ in.f };

    IdleTiers& T = *tiers_;
    const int64_t slot_bytes = T.arena_.slot_bytes();
    const int64_t ck_bytes = slot_bytes_of(ck_store);
    const std::string want_id = file_id(identity, slot_bytes, ck_bytes, block_size_);
    uint32_t id_len = 0;
    std::string id;
    if (in.raw(&id_len, sizeof id_len) && id_len == want_id.size()) {
        id.resize(id_len);
        in.raw(id.data(), id_len);
    }
    if (!in.ok || id != want_id) return cold("written by another model, build or KV layout");
    uint64_t n_ent = 0, n_ck = 0, n_rows = 0;
    if (!in.val(&n_ent) || !in.val(&n_ck) || !in.val(&n_rows)) return cold("short file");
    if (n_ck > 0 && (ck_bytes <= 0 || !ck_store || !kv_))
        return cold("file contains snapshots but no memory snapshot store is active");
    const uint64_t ent_min = sizeof(BlockHash) + sizeof(uint64_t) + sizeof(int64_t) +
                             sizeof(uint8_t) + (uint64_t)block_size_ * sizeof(int32_t) +
                             (uint64_t)slot_bytes;
    const uint64_t ck_min = sizeof(BlockHash) + sizeof(uint64_t) + sizeof(int64_t) +
                            sizeof(uint64_t) + (uint64_t)ck_bytes;
    const uint64_t row_min = sizeof(uint64_t) + sizeof(int64_t) + sizeof(uint64_t) +
                             sizeof(uint64_t) + sizeof(uint32_t) + sizeof(uint64_t);
    if (in.rem < sizeof(uint64_t)) return cold("short file");
    uint64_t avail = in.rem - sizeof(uint64_t);
    if (n_ent > avail / ent_min) return cold("short file");
    avail -= n_ent * ent_min;
    if (n_ck > 0) {
        if (n_ck > avail / ck_min) return cold("short file");
        avail -= n_ck * ck_min;
    }
    if (n_rows > avail / row_min) return cold("short file");

    const uint64_t now = rad_mono_ns();
    std::vector<char> skip((size_t)std::max(slot_bytes, ck_bytes));
    std::vector<int32_t> toks((size_t)block_size_);
    {
        std::lock_guard lk(T.mu_);
        for (uint64_t i = 0; i < n_ent && in.ok; ++i) {
            BlockHash h;
            uint64_t age = 0;
            int64_t depth = 0;
            uint8_t children = 0;
            in.val(&h); in.val(&age); in.val(&depth); in.val(&children);
            in.get(toks.data(), toks.size() * sizeof(int32_t));
            /* Most valuable first: once the arena is full the rest is read past. */
            const int32_t slot = in.ok && !map_.count(h) ? T.arena_.alloc() : -1;
            void* dst = slot >= 0 ? T.arena_.at(slot) : skip.data();
            if (!in.get(dst, (size_t)slot_bytes)) {
                if (slot >= 0) T.arena_.free(slot);
                break;
            }
            if (slot < 0) continue;
            const uint64_t used = stamp_of(now, age);
            Entry e;
            e.tokens = toks;
            e.n_children = children;
            e.used_ns = used;
            map_.emplace(h, std::move(e));
            IdleTiers::Rec& r = T.recs_[h];
            r.tier = KVTier::Host;
            r.host_slot = slot;
            r.used_ns = used;
            r.depth = depth;
            T.relist(h, r);
            ++out->entries;
        }
    }

    for (uint64_t i = 0; i < n_ck && in.ok; ++i) {
        Ckpt c;
        uint64_t age = 0;
        in.val(&c.prefix); in.val(&c.session); in.val(&c.pos); in.val(&age);
        int32_t slot = -1;
        const bool fits = in.ok && ck_bytes > 0 && ck_store && kv_ &&
                          !ck_by_prefix_.count(c.prefix) && c.pos > 0 &&
                          c.pos % block_size_ == 0;
        if (fits && kv_->alloc_checkpoint(&slot) < 0) slot = -1;
        void* dst = slot >= 0 ? ck_store->at(slot) : skip.data();
        if (slot >= 0 && !dst) {
            kv_->free_checkpoint(slot);
            in.ok = false;
            break;
        }
        if (!in.get(dst, (size_t)ck_bytes)) {
            if (slot >= 0) kv_->free_checkpoint(slot);
            break;
        }
        if (slot < 0) continue;
        c.slot = slot;
        c.valid = true;
        c.used = c.made = ++clock_;
        c.used_ns = stamp_of(now, age);
        ck_by_prefix_.emplace(c.prefix, c);
        ++ck_positions_[c.pos];
        ck_by_session_[c.session].push_back(c.prefix);
        T.note_snapshot(c.prefix, slot, c.pos);
        ++out->snapshots;
    }

    {
        std::lock_guard lk(T.mu_);
        for (uint64_t i = 0; i < n_rows && in.ok; ++i) {
            uint64_t sid = 0, first = 0, last = 0, n_chain = 0;
            IdleTiers::Session s;
            uint32_t label_len = 0;
            in.val(&sid); in.val(&s.n_tokens); in.val(&first); in.val(&last); in.val(&label_len);
            if (!in.ok || label_len > (1u << 20) || label_len > in.rem) { in.ok = false; break; }
            s.label.resize(label_len);
            in.get(s.label.data(), label_len);
            in.val(&n_chain);
            if (!in.ok || n_chain > (1ull << 24) || n_chain > in.rem / sizeof(BlockHash)) {
                in.ok = false;
                break;
            }
            s.chain.resize((size_t)n_chain);
            in.get(s.chain.data(), s.chain.size() * sizeof(BlockHash));
            if (!in.ok || s.chain.empty() || T.sessions_.count(sid)) continue;
            /* Trim chains at the first block that was not loaded (e.g. smaller host arena than the
             * saved file) and drop sessions whose root was not loaded so non-hybrid models do not
             * keep phantom session rows. */
            size_t loaded = 0;
            while (loaded < s.chain.size() && map_.count(s.chain[loaded])) ++loaded;
            if (loaded == 0) continue;
            if (loaded < s.chain.size()) {
                s.chain.resize(loaded);
                s.n_tokens = std::min<int64_t>(s.n_tokens, (int64_t)loaded * block_size_);
            }
            s.first_seen_ns = stamp_of(now, first);
            s.last_used_ns = stamp_of(now, last);
            T.roots_[s.chain[0]].push_back(sid);
            T.sessions_.emplace(sid, std::move(s));
            ++out->sessions;
        }
    }

    uint64_t sum = 0;
    const uint64_t want = in.sum;
    if (!in.ok || !in.raw(&sum, sizeof sum) || sum != want) {
        clear();
        {
            std::lock_guard lk(T.mu_);
            T.sessions_.clear();
            T.roots_.clear();
        }
        *out = FileStats{};
        return cold("short file or bad checksum");
    }
    out->bytes = (int64_t)std::ftell(in.f);
    /* Rows whose chain lost a block that was not saved (no host copy) are cut at the next step. */
    dead_pending_ = true;
    return RAD_OK;
}

}  /* namespace rad */
