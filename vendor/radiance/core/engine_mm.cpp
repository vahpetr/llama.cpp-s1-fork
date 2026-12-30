/* engine_mm.cpp -- the encoder driver (spec §11).
 *
 * The scheduler holds back a request whose media is not encoded (Scheduler::media_ready) and hands
 * its items here. They are encoded between steps, never inside one: a pass runs with no step in
 * flight, is read back, and the item is marked done, so admission finds its rows in host memory and
 * the batch builder copies them in with the chunk that reaches them. The step path never waits on
 * the tower.
 *
 * A pass holds whole segments: an image is one segment, a video one per temporal group, and the
 * encoder attends within a segment (the processor keeps each within a pass). Several items share a
 * pass when they fit. An audio clip is one segment of the audio encoder, whose passes are separate.
 *
 * Every rank runs the whole tower from its own copy of the patches: every rank embeds every token,
 * so this costs compute per card instead of a transfer between them.
 */
#include "engine_priv.h"

#include "mm/processor.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <string>

#include "vision_cache.h"

namespace rad {

void* Engine::PinnedBytes::reserve(int64_t want) {
    if (want <= 0) return p;
    if (p && bytes >= want) return p;
    void* np = rad_dev_alloc(want, RAD_MEM_HOST_PINNED);
    if (!np) return nullptr;
    if (p) rad_dev_free(p, RAD_MEM_HOST_PINNED);
    p = np;
    bytes = want;
    return p;
}

void Engine::PinnedBytes::reset() {
    if (p) rad_dev_free(p, RAD_MEM_HOST_PINNED);
    p = nullptr;
    bytes = 0;
}

Engine::PinnedBytes::~PinnedBytes() {
    if (p) rad_dev_free(p, RAD_MEM_HOST_PINNED);
}

int Engine::run_encodes() {
    std::vector<std::shared_ptr<mm::Item>> items;
    sched_.take_encodes(&items);
    if (items.empty()) return RAD_OK;
    const auto t0 = std::chrono::steady_clock::now();

    /* Diagnostic: RADIANCE_DEBUG_MM_DUMP=<dir> writes each item's patches (`.pix.bf16`, processor
     * output in merge-block order) and rows (`.bf16`) as raw bf16, named by content key, for
     * comparison against a reference encoder. */
    static const char* const dump_dir = std::getenv("RADIANCE_DEBUG_MM_DUMP");
    auto dump = [&](const mm::Item& it, const char* ext, const uint16_t* p, size_t n) {
        char path[512];
        std::snprintf(path, sizeof path, "%s/mm_%016llx%016llx_%dx%dx%d%s", dump_dir,
                      (unsigned long long)it.key_hi, (unsigned long long)it.key_lo, it.grid_t,
                      it.grid_h, it.grid_w, ext);
        if (FILE* f = std::fopen(path, "wb")) {
            std::fwrite(p, sizeof(uint16_t), n, f);
            std::fclose(f);
            RAD_INFO("encoder: wrote %s", path);
        }
    };

    Rank& r0 = *ranks_[0];
    const Program& prog = r0.program;

    /* Diagnostic: RADIANCE_DEBUG_MM_BUFFERS names encoder buffers (comma separated, with an
     * optional `:rows` cap) and each pass writes them, as raw bytes, to `<dump dir>/buf.<name>`.
     * The pass has finished and been read back, so the copy sees each buffer's last writer; the
     * tower's per-stage intermediates are tapped inside the pass instead (rad_block_sam.h). */
    struct DumpBuf { std::string name; int64_t rows; };
    std::vector<DumpBuf> dump_bufs;
    static const char* const dump_list = std::getenv("RADIANCE_DEBUG_MM_BUFFERS");
    if (dump_dir && *dump_dir && dump_list) {
        for (const char* s = dump_list; *s; ) {
            const char* e = s;
            while (*e && *e != ',') ++e;
            std::string want(s, (size_t)(e - s));
            s = *e ? e + 1 : e;
            int64_t rows = 0;
            if (const size_t colon = want.find(':'); colon != std::string::npos) {
                rows = std::strtoll(want.c_str() + colon + 1, nullptr, 10);
                want.resize(colon);
            }
            if (!want.empty()) dump_bufs.push_back({ want, rows });
        }
    }
    auto answers_to = [](const std::string& name, const std::string& want) {
        if (name.size() < want.size() ||
            name.compare(name.size() - want.size(), want.size(), want) != 0) return false;
        return name.size() == want.size() || name[name.size() - want.size() - 1] == '.';
    };
    /* What this pass encodes, for the counters: an item another pass already encoded is not. The
     * pass ends on every return, a failed one included, or the encoder would read busy forever. */
    int64_t n_items = 0, n_patches = 0;
    struct RunEnd {
        Scheduler& s; const int64_t& items; const int64_t& patches;
        std::chrono::steady_clock::time_point t0;
        ~RunEnd() {
            const double wall_s = std::chrono::duration<double>(
                                      std::chrono::steady_clock::now() - t0).count();
            s.encodes_done(items, patches, wall_s);
        }
    } run_end{sched_, n_items, n_patches, t0};

    /* Pick the encoder of the first unencoded item and run at most one pass so concurrent decode
     * sequences are not stalled across a multi-item or multi-segment backlog. */
    const bool reuse = ds41vision::budget() && !(dump_dir && *dump_dir) &&
                       prog.encoder.out && prog.encoder.modalities == RAD_MM_IMAGE &&
                       prog.encoder.n_aux == 0 &&
                       prog.encoder.align_dim == 0 && prog.encoder.bound_dim == 0;
    if (reuse && !vision_cache_) {
        try { vision_cache_ = std::make_shared<ds41vision::Cache>(ds41vision::budget()); }
        catch (const std::bad_alloc&) { /* Continue with the normal encoder. */ }
    }
    if (reuse && vision_cache_) {
        int64_t hits = 0;
        for (auto& ip : items)
            if (vision_cache_->restore(ip, prog.encoder)) ++hits;
        if (hits) RAD_INFO("vision cache reused %lld image(s), %zu bytes retained",
                           (long long)hits, vision_cache_->bytes());
    }
    mm::Item* first_unencoded = nullptr;
    for (auto& ip : items) {
        if (!ip->encoded) { first_unencoded = ip.get(); break; }
    }
    if (!first_unencoded) return RAD_OK;

    const mm::Kind pass_kind = first_unencoded->kind;
    const bool audio = pass_kind == mm::Kind::Audio;
    const RadEncoderDecl& enc = audio ? prog.audio_encoder : prog.encoder;
    const std::string& enc_name = audio ? prog.audio_encoder_name : prog.encoder_name;
    if (enc.modalities == 0) {
        RAD_ERR("encoder: a %s item reached the encoder and this program declares no %s "
                "encoder", audio ? "audio" : "picture", audio ? "audio" : "image");
        return RAD_E_STATE;
    }
    const int64_t max_p = enc.max_patches;
    const int64_t max_r = enc.merge > 0 ? max_p / enc.merge : max_p;
    const int64_t max_segs = max_r + 1;
    const int64_t n_embd = enc.n_embd;
    const bool one_grid = enc.one_grid != 0;
    /* While other sequences are running, cap each pass to one non-separator segment so decode
     * lanes step between segments instead of waiting behind a full max_patches batch. */
    const bool one_seg = sched_.has_running();

    auto fail_item = [&](mm::Item& it, const char* why) {
        it.cancelled.store(true, std::memory_order_release);
        it.pixels.clear();
        it.pixels.shrink_to_fit();
        it.embd.clear();
        it.embd.shrink_to_fit();
        it.aux_embd.clear();
        it.align.clear();
        it.bound.clear();
        sched_.fail_media_item(&it, RAD_E_INVAL, why);
    };

    std::vector<BatchBuilder::EncoderPart> parts;
    int64_t np = 0, nr = 0, n_segs = 0;
    int32_t seg_grid = 0;
    int non_sep_segs = 0;
    for (auto& ip : items) {
        mm::Item& it = *ip;
        if (it.cancelled.load(std::memory_order_acquire) ||
            it.encoded || it.kind != pass_kind) continue;
        if (it.seg_done == 0 && it.embd.empty()) {
            if (it.n_rows() < 0 || enc.n_embd <= 0 || enc.n_aux < 0 ||
                enc.n_aux > RAD_ENCODER_MAX_AUX ||
                it.n_rows() > INT64_MAX / enc.n_embd / (int64_t)sizeof(uint16_t) / (1 + enc.n_aux)) {
                RAD_ERR("encoder: media item has invalid output shape (%lld rows)",
                        (long long)it.n_rows());
                fail_item(it, "media item has invalid encoder output shape");
                continue;
            }
            const size_t elements = (size_t)(it.n_rows() * enc.n_embd);
            it.embd.assign(elements, 0);
            it.aux_embd.resize((size_t)enc.n_aux);
            for (auto& plane : it.aux_embd) plane.assign(elements, 0);
            /* The alignment readback, when this encoder declares one: the word-timestamp head's
             * logits per output row and the word-boundary head's per staged frame. */
            it.align_dim = (int32_t)enc.align_dim;
            it.bound_dim = (int32_t)enc.bound_dim;
            if (enc.align_dim > 0) {
                if (it.n_rows() > INT64_MAX / enc.align_dim / (int64_t)sizeof(uint16_t)) {
                    RAD_ERR("encoder: media item has invalid alignment output shape (%lld rows)",
                            (long long)it.n_rows());
                    fail_item(it, "media item has invalid encoder output shape");
                    continue;
                }
                it.align.assign((size_t)(it.n_rows() * enc.align_dim), 0);
            }
            if (enc.bound_dim > 0) {
                const int64_t bound_frames = std::max<int64_t>(it.patch_at(it.n_seg),
                                                               it.n_rows() * enc.merge);
                if (bound_frames < 0 ||
                    bound_frames > INT64_MAX / enc.bound_dim / (int64_t)sizeof(uint16_t)) {
                    RAD_ERR("encoder: media item has invalid boundary output shape (%lld frames)",
                            (long long)bound_frames);
                    fail_item(it, "media item has invalid encoder output shape");
                    continue;
                }
                it.bound.assign((size_t)(bound_frames * enc.bound_dim), 0);
            }
            if (dump_dir && *dump_dir) dump(it, ".pix.bf16", it.pixels.data(), it.pixels.size());
        }
        if (it.seg_done >= it.n_seg) {
            it.encoded = true;
            it.pixels.clear();
            it.pixels.shrink_to_fit();
            ++n_items;
            continue;
        }
        const int32_t first = it.seg_done;
        bool bad_item = false;
        for (int32_t q = first; q < it.n_seg; ++q) {
            const int64_t sp = it.patch_at(q + 1) - it.patch_at(q);
            const int64_t sr = it.row_at(q + 1) - it.row_at(q);
            if (sp < 0 || sp > max_p || sr < 0 || sr > max_r) {
                RAD_ERR("encoder: segment %d (%lld patches, %lld rows) exceeds pass capacity "
                        "(%lld patches, %lld rows)", q, (long long)sp, (long long)sr,
                        (long long)max_p, (long long)max_r);
                fail_item(it, "media item exceeds encoder pass capacity");
                bad_item = true;
                break;
            }
        }
        if (bad_item) continue;
        int32_t seg = first;
        for (; seg < it.n_seg; ++seg) {
            const int32_t g = it.seg_h(seg);
            /* The one-output-row view separator (core/mm marks it explicitly) belongs to
             * the pass of the view before it, so it neither breaks at a "grid change" nor
             * sets the pass's grid. A square segment that is a real view (a chunked line
             * of one tile) keeps the ordinary geometry rule below. */
            const bool sep = it.seg_is_sep(seg);
            const int64_t seg_p = it.patch_at(seg + 1) - it.patch_at(seg);
            const int64_t seg_r = it.row_at(seg + 1) - it.row_at(seg);
            if (one_grid && !sep && np > 0 && seg_grid != 0 && g != seg_grid) break;
            if (one_seg && !sep && non_sep_segs > 0) break;
            if (np + seg_p > max_p || nr + seg_r > max_r || n_segs + 1 > max_segs) break;
            np += seg_p;
            nr += seg_r;
            ++n_segs;
            if (!sep) { seg_grid = g; ++non_sep_segs; }
        }
        if (seg == first) break;
        parts.push_back({ &it, first, seg - first });
        if (one_seg && non_sep_segs > 0) break;
    }

    /* --vision-tower-placement disk: the encoder towers are in the container until a pass needs
     * them. This runs on the step thread while the card gate is dropped and streams are drained,
     * so every rank is idle while the bytes are read and the addresses published. The buffer then
     * stays for the hold (Engine::tower_hold_ms) in case the next turn carries the same picture,
     * and the step loop releases it when nothing renews it. */
    struct TowerGuard {
        Engine& e;
        bool armed;
        /* The passes of this call have drained (finish_copies, or a release path): start the
         * hold. Engine::tower_idle_tick releases the buffer when no later encode renews it. */
        ~TowerGuard() { if (armed) e.tower_last_use_ = std::chrono::steady_clock::now(); }
    } tower_guard{ *this, false };
    if (!parts.empty() && cfg_.tower_resolved == TablePlacement::Disk) {
        std::string why;
        const int lrc = load_towers(&why);
        if (lrc != RAD_OK) {
            const std::string msg = fmt("--vision-tower-placement disk: the encoder towers could not "
                                        "be read for the encode: %s", why.c_str());
            RAD_ERR("%s", msg.c_str());
            for (BatchBuilder::EncoderPart& ep : parts) {
                mm::Item& it = *const_cast<mm::Item*>(ep.item);
                if (it.cancelled.load(std::memory_order_acquire) || it.encoded) continue;
                it.cancelled.store(true, std::memory_order_release);
                it.pixels.clear();
                it.pixels.shrink_to_fit();
                it.embd.clear();
                it.embd.shrink_to_fit();
                it.aux_embd.clear();
                it.align.clear();
                it.bound.clear();
                sched_.fail_media_item(&it, lrc == RAD_E_NOMEM ? RAD_E_NOMEM : RAD_E_INVAL,
                                       msg.c_str());
            }
            return RAD_OK;
        }
        tower_guard.armed = true;
    }

    if (!parts.empty()) {
        /* Hold the per-card step gate before build_encoder submits async uploads (exclusive for
         * TP>=2, shared for TP=1) so TpCardPause waits for encoder DMA and kernels to drain. */
        const std::vector<int> tp_cards = rank_devices();
        TpStepLock tp_lock(tp_cards, !tp_cards.empty());
        const RadBatch* b = sched_.build_encoder(parts, enc_step_++, enc);
        if (!b) return RAD_E_STATE;
        auto finish_copies = [&](int first_error) {
            /* Never release a request's destinations or tp_lock while GPU work from this pass can
             * still be running, even after an error. */
            int fence_error = RAD_OK;
            for (auto& rk : ranks_) {
                const int status = rad_stream_sync(rk->ctx.stream());
                if (status < 0 && fence_error == RAD_OK) fence_error = status;
            }
            if (fence_error < 0) fatal("encoder readback did not drain; request storage is still owned");
            return first_error;
        };
        if (const int pr = prepare_release(b); pr < 0) return finish_copies(pr);
        /* Diagnostic: RADIANCE_DEBUG_MM_DUMP also writes the card's pixel staging exactly
         * as the pass reads it, so a bad upload is visible without a host probe. */
        if (dump_dir && *dump_dir && b->enc_pixels && b->enc_n_patch > 0) {
            const int64_t nbytes = (int64_t)b->enc_n_patch * enc.patch_dim *
                                   (int64_t)sizeof(uint16_t);
            std::vector<char> pix((size_t)nbytes);
            if (rad_memcpy_async(pix.data(), b->enc_pixels, nbytes, r0.ctx.stream()) >= 0) {
                rad_stream_sync(r0.ctx.stream());
                char path[512];
                std::snprintf(path, sizeof path, "%s/mm_pix.%016llx%016llx.raw", dump_dir,
                              (unsigned long long)parts.front().item->key_hi,
                              (unsigned long long)parts.front().item->key_lo);
                if (FILE* f = std::fopen(path, "wb")) {
                    std::fwrite(pix.data(), 1, pix.size(), f);
                    std::fclose(f);
                    RAD_INFO("encoder: wrote %s (%lld patches)", path,
                             (long long)b->enc_n_patch);
                }
            }
        }
        /* Read the output address after prepare_release: a pass runs at the arena's full plan
         * (Engine::arena_step), and a buffer's offset differs per level. */
        void* out = r0.ctx.buf_ptr(enc.out);
        if (!out) {
            RAD_ERR("encoder '%s': its output buffer was declared but never planned",
                    enc_name.c_str());
            return finish_copies(RAD_E_STATE);
        }
        /* kIssueModel: the pass only, with no sampler and no tiering tick. */
        issue_what_.store(kIssueModel, std::memory_order_release);
        step_batch_.store(b, std::memory_order_release);
        barrier_->arrive_and_wait();
        barrier_->arrive_and_wait();
        const int st = step_status_.load(std::memory_order_acquire);
        if (st < 0) {
            RAD_ERR("encoder pass failed: %s -- the engine cannot continue", rad_strerror(st));
            return finish_copies(st);
        }
        const char* aux[RAD_ENCODER_MAX_AUX]{};
        for (int tap = 0; tap < enc.n_aux; ++tap) {
            aux[tap] = static_cast<const char*>(r0.ctx.buf_ptr(enc.aux_out[tap]));
            if (!aux[tap]) return finish_copies(RAD_E_STATE);
        }
        const char* align = enc.align_dim > 0
            ? static_cast<const char*>(r0.ctx.buf_ptr(enc.align_out)) : nullptr;
        const char* bound = enc.bound_dim > 0
            ? static_cast<const char*>(r0.ctx.buf_ptr(enc.bound_out)) : nullptr;
        if ((enc.align_dim > 0 && !align) || (enc.bound_dim > 0 && !bound))
            return finish_copies(RAD_E_STATE);
        /* The rows, in pass order: each part's segments are consecutive rows of its item. A
         * typed span (Item::types) covers every span position: its image rows are copied in
         * place from the pass's output, its other rows from the encoder's span_rows table,
         * assembled after the sync below. */
        int64_t row = 0;
        struct TypedPart { mm::Item* it; int64_t off; int64_t rows; };
        std::vector<TypedPart> typed;
        for (const BatchBuilder::EncoderPart& p : parts) {
            mm::Item& it = *const_cast<mm::Item*>(p.item);
            const int64_t first = it.row_at(p.seg0);
            const int64_t rows = it.row_at(p.seg0 + p.n_seg) - first;
            if (!it.types.empty()) {
                if (enc.n_aux > 0) return finish_copies(RAD_E_UNSUPPORTED);
                typed.push_back(TypedPart{ &it, row * n_embd * (int64_t)sizeof(uint16_t), rows });
            }
            /* The word-timestamp head's logits, in the order of the rows. */
            if (align) {
                if (first < 0 || rows < 0 ||
                    (first + rows) * enc.align_dim > (int64_t)it.align.size())
                    return finish_copies(RAD_E_STATE);
                const int64_t ab = rows * enc.align_dim * (int64_t)sizeof(uint16_t);
                const int as = rad_memcpy_async(it.align.data() + first * enc.align_dim,
                                         align + row * enc.align_dim * (int64_t)sizeof(uint16_t),
                                         ab, r0.ctx.stream());
                if (as < 0) return finish_copies(as);
            }
            /* ...and the word-boundary head's, per staged frame: the pass's frames are the item's
             * patches, whose count is its rows times the merge. */
            if (bound) {
                if (first < 0 || rows < 0 ||
                    (first + rows) * enc.merge * enc.bound_dim > (int64_t)it.bound.size())
                    return finish_copies(RAD_E_STATE);
                const int64_t bb = rows * enc.merge * enc.bound_dim * (int64_t)sizeof(uint16_t);
                const int bs = rad_memcpy_async(it.bound.data() + first * enc.merge * enc.bound_dim,
                                         bound + row * enc.merge * enc.bound_dim *
                                             (int64_t)sizeof(uint16_t),
                                         bb, r0.ctx.stream());
                if (bs < 0) return finish_copies(bs);
            }
            row += rows;
        }
        const int64_t total_rows = row;
        /* One landing buffer for the pass: a device-to-host copy into a pageable host vector
         * bounces synchronously through the runtime's staging buffer and blocks the step loop
         * (Engine::Readback's note). Read every produced plane into pinned memory, then copy from
         * there into the items; the buffer is reused and grows to the largest pass. */
        const int64_t plane_bytes = total_rows * n_embd * (int64_t)sizeof(uint16_t);
        void* span_ptr = (!typed.empty() && enc.span_rows)
            ? r0.ctx.buf_ptr(enc.span_rows) : nullptr;
        if (!typed.empty()) {
            bool need_span = false;
            for (const TypedPart& t : typed)
                for (size_t ty : t.it->types)
                    if (ty != 1 && ty <= 3) { need_span = true; break; }
            if ((enc.span_rows && !span_ptr) || (need_span && !span_ptr))
                return finish_copies(RAD_E_STATE);
        }
        const bool have_span = span_ptr != nullptr;
        const int64_t span_bytes = have_span
            ? 4 * n_embd * (int64_t)sizeof(uint16_t) : 0;
        const int64_t host_bytes = plane_bytes * (1 + enc.n_aux) + span_bytes;
        char* host = nullptr;
        std::vector<char> pageable;
        if (host_bytes > 0) {
            host = static_cast<char*>(enc_readback_.reserve(host_bytes));
            if (!host) {
                pageable.resize((size_t)host_bytes);
                host = pageable.data();
            }
            int copy_rc = RAD_OK;
            if (plane_bytes > 0) {
                copy_rc = rad_memcpy_async(host, out, plane_bytes, r0.ctx.stream());
                for (int tap = 0; tap < enc.n_aux && copy_rc >= 0; ++tap)
                    copy_rc = rad_memcpy_async(host + plane_bytes * (1 + tap), aux[tap],
                                               plane_bytes, r0.ctx.stream());
            }
            if (copy_rc >= 0 && have_span)
                copy_rc = rad_memcpy_async(host + plane_bytes * (1 + enc.n_aux), span_ptr,
                                           span_bytes, r0.ctx.stream());
            if (copy_rc < 0) return finish_copies(copy_rc);
            RAD_TRY(finish_copies(RAD_OK));
        } else {
            RAD_TRY(finish_copies(RAD_OK));
        }
        const char* main_host = host;
        std::vector<uint16_t> zero_span;
        const uint16_t* span = have_span
            ? reinterpret_cast<const uint16_t*>(host + plane_bytes * (1 + enc.n_aux))
            : nullptr;
        if (!typed.empty() && !span) {
            zero_span.assign((size_t)(4 * n_embd), 0);
            span = zero_span.data();
        }
        row = 0;
        for (const BatchBuilder::EncoderPart& p : parts) {
            mm::Item& it = *const_cast<mm::Item*>(p.item);
            const int64_t first = it.row_at(p.seg0);
            const int64_t rows = it.row_at(p.seg0 + p.n_seg) - first;
            const int64_t bytes = rows * n_embd * (int64_t)sizeof(uint16_t);
            if (!it.types.empty()) { row += rows; continue; }
            if (bytes > 0) {
                std::memcpy(it.embd.data() + first * n_embd,
                            main_host + row * n_embd * (int64_t)sizeof(uint16_t), (size_t)bytes);
                for (int tap = 0; tap < enc.n_aux; ++tap)
                    std::memcpy(it.aux_embd[(size_t)tap].data() + first * n_embd,
                                host + plane_bytes * (1 + tap) +
                                    row * n_embd * (int64_t)sizeof(uint16_t), (size_t)bytes);
            }
            row += rows;
        }
        /* Typed spans: the image rows take the pass's output, every other position the encoder's
         * learned row for its type (0 start, 2 newline, 3 end). */
        for (const TypedPart& t : typed) {
            mm::Item& it = *t.it;
            const uint16_t* src = reinterpret_cast<const uint16_t*>(main_host + t.off);
            it.embd.assign((size_t)it.expand.size() * (size_t)n_embd, 0);
            int64_t k = 0;
            for (size_t pos = 0; pos < it.types.size() && pos < it.expand.size(); ++pos) {
                const size_t ty = it.types[pos];
                const uint16_t* from = nullptr;
                if (ty == 1) {
                    if (k >= t.rows) return RAD_E_STATE;
                    from = src + k * n_embd;
                    ++k;
                } else {
                    if (ty > 3) return RAD_E_INVAL;
                    from = span + ty * (size_t)n_embd;
                }
                std::memcpy(it.embd.data() + pos * (size_t)n_embd, from,
                            (size_t)n_embd * sizeof(uint16_t));
            }
        }
        if (dump_dir && *dump_dir && !dump_bufs.empty()) {
            for (const DumpBuf& d : dump_bufs) {
                for (size_t bi = 1; bi < prog.buffers.size(); ++bi) {
                    const BufferInfo& info = prog.buffers[bi];
                    if (!answers_to(info.name, d.name) || info.bytes <= 0) continue;
                    const int64_t nrow = info.decl.rank >= 1 ? info.decl.shape[0] : 1;
                    const int64_t rowb = nrow > 0 ? info.bytes / nrow : info.bytes;
                    const int64_t rows = d.rows > 0 ? std::min<int64_t>(d.rows, nrow) : nrow;
                    void* ptr = r0.ctx.buf_ptr((rad_buf)bi);
                    std::vector<char> raw((size_t)(rows * rowb));
                    if (!ptr || rad_memcpy_async(raw.data(), ptr, raw.size(),
                                                 r0.ctx.stream()) < 0)
                        continue;
                    rad_stream_sync(r0.ctx.stream());
                    char path[512];
                    std::snprintf(path, sizeof path, "%s/mm_%016llx%016llx_buf.%s.raw",
                                  dump_dir, (unsigned long long)parts.front().item->key_hi,
                                  (unsigned long long)parts.front().item->key_lo,
                                  info.name.c_str());
                    if (FILE* f = std::fopen(path, "wb")) {
                        std::fwrite(raw.data(), 1, raw.size(), f);
                        std::fclose(f);
                        RAD_INFO("encoder: wrote %s (%lld rows of %lld bytes)", path,
                                 (long long)rows, (long long)rowb);
                    }
                }
            }
        }

        n_patches = np;
        for (const BatchBuilder::EncoderPart& p : parts) {
            mm::Item& it = *const_cast<mm::Item*>(p.item);
            if (reuse && vision_cache_ && !audio && p.seg0 == 0 && p.n_seg == 1) {
                for (const auto& ip : items) {
                    if (ip.get() == &it) {
                        vision_cache_->remember(ip, enc);
                        break;
                    }
                }
            }
            it.seg_done = p.seg0 + p.n_seg;
            if (it.seg_done >= it.n_seg && !it.encoded) {
                it.encoded = true;
                it.pixels.clear();
                it.pixels.shrink_to_fit();
                ++n_items;
                if (dump_dir && *dump_dir) dump(it, ".bf16", it.embd.data(), it.embd.size());
            }
        }
    }

    std::vector<std::shared_ptr<mm::Item>> remaining;
    for (auto& ip : items)
        if (!ip->encoded && !ip->cancelled.load(std::memory_order_acquire))
            remaining.push_back(std::move(ip));
    if (!remaining.empty()) sched_.requeue_encodes(&remaining);

    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0).count();
    RAD_DEBUG("encoder: pass encoded %lld patch(es), %lld item(s) done in %.1f ms",
              (long long)n_patches, (long long)n_items, ms);
    return RAD_OK;
}

}  /* namespace rad */
