/* engine_kld.cpp -- the KL mode on the Engine: the driver that replaces the HTTP server, and the
 * copy of a step's scored rows off the cards. The arithmetic and files are core/kld.h's. */
#include "engine_priv.h"
#include "kld.h"

#include "device/device.h"
#include "mm/media.h"
#include "mm/processor.h"
#include "server/sink.h"
#include "text/tokenizer.h"

#include <sys/stat.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

namespace rad {

/* mkdir -p for a run's output directory. The calibration tap opens <dir>/gram.r<rank>.<what>.bin
 * with fopen and creates nothing, and Kld::record_into creates only one level, so nested
 * --calib-dir and --kld-record paths are created up front and verified to be directories. */
static bool make_dirs(const std::string& dir) {
    if (dir.empty()) return true;
    std::string cur;
    size_t i = 0;
    if (dir[0] == '/') { cur = "/"; i = 1; }
    while (i < dir.size()) {
        size_t j = dir.find('/', i);
        if (j == std::string::npos) j = dir.size();
        if (j > i) {
            if (!cur.empty() && cur.back() != '/') cur += '/';
            cur.append(dir, i, j - i);
            if (::mkdir(cur.c_str(), 0755) != 0) {
                if (errno != EEXIST) return false;
                struct stat st{};
                if (::stat(cur.c_str(), &st) != 0) return false;
                if (!S_ISDIR(st.st_mode)) {
                    errno = ENOTDIR;
                    return false;
                }
            }
        }
        i = j + 1;
    }
    return true;
}

/* Every request of a corpus run through the scheduler, each reaped once its sink is done; the
 * documents that ended in an error go to *bad. With `fit_pool`, a request is submitted only while
 * the whole lengths of those in flight, its own included, fit the KV pool at once, so none is ever
 * preempted: a 256K-token document runs beside short ones only as far as the pool holds both.
 * Without it, all are submitted under one hold of the queue, so batching depends only on the
 * corpus and the flags and a rerun batches identically. `progress` runs every `every_s` seconds
 * with the documents done and the seconds since the start. */
int Engine::run_docs(std::vector<std::unique_ptr<Request>>& reqs,
                     std::vector<std::unique_ptr<server::Sink>>& sinks, bool fit_pool,
                     const char* tag, int every_s,
                     const std::function<void(size_t, double)>& progress, int* bad) {
    const size_t n = reqs.size();
    const KVManager& kv = ranks_[0]->kv;
    /* What a document holds of the pool at most: its tokens, plus a block lost to rounding and
     * one to a copy-on-write in each group, bounded generously. */
    constexpr int64_t kSlack = 1024;
    std::vector<int64_t> len(n);
    for (size_t d = 0; d < n; ++d) len[d] = (int64_t)reqs[d]->prompt.size() + kSlack;
    std::vector<char> live(n, 0);
    auto drain_live = [&] {
        for (size_t d = 0; d < n; ++d)
            if (live[d] && sinks[d] && !sinks[d]->done()) sched_.cancel(sinks[d]->id);
        for (size_t d = 0; d < n; ++d) {
            if (!live[d] || !sinks[d]) continue;
            while (!sinks[d]->done() && loop_status_.load(std::memory_order_acquire) >= 0)
                sinks[d]->wait(200);
            sched_.reap(sinks[d]->id);
            sinks[d].reset();
            live[d] = 0;
        }
    };
    size_t next = 0, n_live = 0, finished = 0;
    int64_t held = 0;
    if (!fit_pool) {
        std::vector<int> rc(n, RAD_OK);
        sched_.add_all(reqs.data(), n, rc.data());
        int err = RAD_OK;
        for (size_t d = 0; d < n; ++d) {
            if (rc[d] >= 0) { live[d] = 1; continue; }
            if (err == RAD_OK) {
                RAD_ERR("%s: the scheduler refused document %zu (%zu tokens): %s", tag, d,
                        (size_t)(len[d] - kSlack), rad_strerror(rc[d]));
                err = rc[d];
            }
        }
        if (err < 0) { drain_live(); return err; }
        next = n_live = n;
    }
    const auto t0 = std::chrono::steady_clock::now();
    auto last = t0;
    while (finished < n) {
        while (next < n && (n_live == 0 || kv.can_ever_fit(held + len[next]))) {
            int rc = RAD_OK;
            sched_.add_all(&reqs[next], 1, &rc);
            if (rc < 0) {
                RAD_ERR("%s: the scheduler refused document %zu (%zu tokens): %s", tag, next,
                        (size_t)(len[next] - kSlack), rad_strerror(rc));
                drain_live();
                return rc;
            }
            live[next] = 1;
            ++n_live;
            held += len[next];
            ++next;
        }
        const int ls = loop_status_.load(std::memory_order_acquire);
        if (ls < 0) { drain_live(); return ls; }
        size_t oldest = 0;
        while (oldest < next && !live[oldest]) ++oldest;
        sinks[oldest]->wait(200);
        for (size_t d = oldest; d < next; ++d) {
            if (!live[d] || !sinks[d]->done()) continue;
            const server::Finish f = sinks[d]->finish_reason();
            if (f == server::Finish::Error || f == server::Finish::Cancelled) {
                RAD_ERR("%s: document %zu did not finish: %s", tag, d,
                        rad_strerror(sinks[d]->status()));
                ++*bad;
            }
            sched_.reap(sinks[d]->id);
            sinks[d].reset();
            live[d] = 0;
            --n_live;
            held -= len[d];
            ++finished;
        }
        const auto now = std::chrono::steady_clock::now();
        if (now - last >= std::chrono::seconds(every_s)) {
            last = now;
            progress(finished, std::chrono::duration<double>(now - t0).count());
        }
    }
    return RAD_OK;
}

int Engine::run_kld() {
    if (!make_dirs(cfg_.calib_dir)) {
        RAD_ERR("calib: cannot create %s: %s", cfg_.calib_dir.c_str(), std::strerror(errno));
        return RAD_E_IO;
    }
    if (!make_dirs(cfg_.kld_record)) {
        RAD_ERR("kld: cannot create %s: %s", cfg_.kld_record.c_str(), std::strerror(errno));
        return RAD_E_IO;
    }
    /* Each rank's logits buffer must hold a step's tokens after the sampler's rows
     * (RadBuildCtx::max_out_rows); a plugin that ignored the field is refused here rather than
     * overrun. */
    const int64_t need = cfg_.max_tok + cfg_.max_seqs;
    const int64_t nv = meta_.n_vocab;
    kld_vocab0_.clear();
    kld_width_.clear();
    kld_pitch_.clear();
    for (const auto& rk : ranks_) {
        const Program& p = rk->program;
        if (p.logits_buf == RAD_NULL_HANDLE || (size_t)p.logits_buf >= p.buffers.size()) {
            RAD_ERR("kld: rank %d declared no logits buffer", rk->index);
            return RAD_E_UNSUPPORTED;
        }
        const RadBufDecl& d = p.buffers[p.logits_buf].decl;
        if (d.dtype != RAD_F32 || d.rank != 2 || d.shape[0] < need) {
            RAD_ERR("kld: the '%s' plugin's logits buffer is %lld rows of %s; the KL mode needs "
                    "f32 rows for a whole step, %lld (it reads RadBuildCtx::max_out_rows)",
                    plugins_.arch_plugin.c_str(), (long long)d.shape[0],
                    d.dtype == RAD_F32 ? "f32" : "another dtype", (long long)need);
            return RAD_E_UNSUPPORTED;
        }
        /* The columns a rank owns: the sampler's split, which declare_sampler checked, or the
         * whole vocabulary on every rank (then read from rank 0 only). */
        const int64_t w = d.shape[1];
        if (w >= nv) {
            if (!kld_width_.empty()) continue;
            kld_vocab0_.push_back(0);
            kld_width_.push_back(nv);
            kld_pitch_.push_back(w);
            continue;
        }
        kld_vocab0_.push_back(rk->sampler.config().vocab_off);
        kld_width_.push_back(w);
        kld_pitch_.push_back(w);
    }
    int64_t cover = 0;
    for (int64_t w : kld_width_) cover += w;
    if (cover != nv) {
        RAD_ERR("kld: the ranks' logits columns add up to %lld of a %lld-token vocabulary",
                (long long)cover, (long long)nv);
        return RAD_E_STATE;
    }
    kld_host_.assign(kld_width_.size(), nullptr);
    for (size_t r = 0; r < kld_width_.size(); ++r) {
        kld_host_[r] = static_cast<float*>(
            rad_dev_alloc(cfg_.max_tok * kld_width_[r] * (int64_t)sizeof(float), RAD_MEM_HOST_PINNED));
        if (!kld_host_[r]) {
            RAD_ERR("kld: no pinned host memory for a step's logits (%lld MiB a rank); lower "
                    "--max-num-batched-tokens", (long long)(cfg_.max_tok * kld_width_[r] * 4 >> 20));
            return RAD_E_NOMEM;
        }
    }

    /* Pictures in the corpus (core/kld.h): with the tower on the card (--mm-max-patches > 0),
     * the container's processor as the server builds it, the pixel bands from the flags. */
    std::unique_ptr<mm::Processor> mm_proc;
    std::shared_ptr<Tokenizer> mm_tok;
    auto kld = std::make_unique<Kld>();
    const RadEncoderDecl& encd = ranks_[0]->program.encoder;
    if (cfg_.mm_max_patches > 0 && (encd.modalities & RAD_MM_IMAGE)) {
        mm::VisionConfig vc;
        std::string why;
        if (vc.from_meta(meta_, &why) < 0) {
            RAD_ERR("kld: the '%s' encoder has no processor: %s",
                    ranks_[0]->program.encoder_name.c_str(), why.c_str());
            return RAD_E_INVAL;
        }
        vc.max_patches = encd.max_patches;
        if (vc.family != mm::Family::QwenVL) {
            RAD_ERR("kld: media in the KL mode is the Qwen-VL processor's only");
            return RAD_E_UNSUPPORTED;
        }
        if (cfg_.image_min_pixels) vc.image_min_pixels = *cfg_.image_min_pixels;
        if (cfg_.image_max_pixels) vc.image_max_pixels = *cfg_.image_max_pixels;
        if (cfg_.media_flags_set() && vc.check(&why) < 0) {
            RAD_ERR("kld: the media flags and what the container states disagree: %s", why.c_str());
            return RAD_E_INVAL;
        }
        if (vc.patch_dim() != encd.patch_dim || (int64_t)vc.merge * vc.merge != encd.merge) {
            RAD_ERR("kld: the container's processor and the '%s' encoder disagree on the patch",
                    ranks_[0]->program.encoder_name.c_str());
            return RAD_E_INVAL;
        }
        if (!mm::decoder_available()) {
            RAD_ERR("kld: this build has no media decoder (RAD_WITH_FFMPEG)");
            return RAD_E_UNSUPPORTED;
        }
        mm_tok = std::make_shared<Tokenizer>();
        RAD_TRY(mm_tok->init(vocab_));
        mm_proc = std::make_unique<mm::Processor>();
        RAD_TRY(mm_proc->init(
            vc,
            [tok = mm_tok](const std::string& t) {
                std::vector<int32_t> ids;
                (void)tok->encode(t, ids, false, false);
                return ids;
            },
            [this](const std::string& t) { return vocab_->find(t); }));
        const mm::Processor* proc = mm_proc.get();
        kld->set_media([proc](const std::string& path, std::shared_ptr<mm::Item>* out, std::string* why) {
            constexpr int64_t kMaxImageBytes = 64ll << 20;
            struct stat st{};
            if (::stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) {
                *why = "cannot read regular image file";
                return (int)RAD_E_IO;
            }
            if (st.st_size > kMaxImageBytes) {
                *why = "image file exceeds 64 MiB cap";
                return (int)RAD_E_INVAL;
            }
            std::ifstream in(path, std::ios::binary);
            if (!in) { *why = "cannot read the file"; return (int)RAD_E_IO; }
            std::vector<uint8_t> bytes((size_t)st.st_size);
            if (st.st_size > 0 && !in.read(reinterpret_cast<char*>(bytes.data()), st.st_size)) {
                *why = "failed reading image file";
                return (int)RAD_E_IO;
            }
            return proc->image(bytes.data(), bytes.size(), 0, out, why);
        });
        RAD_INFO("kld: pictures through '%s', resized to %lld..%lld pixels",
                 ranks_[0]->program.encoder_name.c_str(), (long long)vc.image_min_pixels,
                 (long long)vc.image_max_pixels);
    }
    RAD_TRY(kld->open(cfg_, vocab_, nv, cfg_.model));
    /* Published before add_all takes the scheduler's lock; the step loop reads it only on steps
     * planned under that lock afterwards. */
    kld_ = std::move(kld);

    const size_t n = kld_->n_docs();
    /* A document the KV pool cannot hold even alone would wait at the head of the queue forever:
     * admission takes only a chunk the pool can hold, and nothing ever frees enough. Refused up
     * front, naming every such document. The pool is the least that a full paged group holds. */
    {
        const KVManager& kv = ranks_[0]->kv;
        int64_t pool = INT64_MAX;
        for (int32_t g = 0; g < kv.n_groups(); ++g) {
            const KVGroupPlan* p = kv.plan(g);
            if (p && p->paged() && p->window_blocks == 0)
                pool = std::min<int64_t>(pool, p->n_blocks * p->block_size);
        }
        int too_long = 0;
        const std::string pool_str = pool == INT64_MAX ? std::string("a window/linear-only limit")
                                                       : fmt("%lld", (long long)pool);
        for (size_t d = 0; d < n; ++d) {
            const int64_t len = (int64_t)kld_->tokens(d).size();
            if (kv.can_ever_fit(len)) continue;
            RAD_ERR("kld: document %zu is %lld tokens and the KV pool holds %s, so it can never "
                    "be scored; give the cache more room or shorten the document", d,
                    (long long)len, pool_str.c_str());
            ++too_long;
        }
        if (too_long) return RAD_E_FULL;
    }

    /* --kld-lora: every document runs through one runtime LoRA adapter, held for the whole run --
     * how an adapter is scored against a reference recorded from its merged or HF counterpart. */
    int32_t  lora_slot = -1;
    uint64_t lora_uid = 0;
    std::shared_ptr<void> lora_hold;
    if (!cfg_.kld_lora.empty() &&
        lora_acquire(cfg_.kld_lora, &lora_slot, &lora_uid, &lora_hold) != RAD_OK) {
        RAD_ERR("kld: --kld-lora '%s' is not a loaded adapter (--lora NAME=PATH)", cfg_.kld_lora.c_str());
        return RAD_E_NOTFOUND;
    }
    if (lora_slot >= 0)
        RAD_INFO("kld: scoring through the runtime LoRA adapter '%s' (slot %d)", cfg_.kld_lora.c_str(),
                 lora_slot);

    /* With control-vector slots, a default-on run scores through the `default` slot. */
    CvecSlots::Lease cvec;
    if (cvec_slotted() && cvec_default_on()) {
        std::string why;
        if (cvec_acquire(kCvecDefaultSlot, &cvec, &why) != RAD_OK) {
            RAD_ERR("kld: --control-vector on: %s", why.c_str());
            return RAD_E_NOTFOUND;
        }
    }

    std::vector<std::unique_ptr<server::Sink>> sinks(n);
    std::vector<std::unique_ptr<Request>> reqs(n);
    for (size_t d = 0; d < n; ++d) {
        sinks[d] = std::make_unique<server::Sink>(64);
        auto r = std::make_unique<Request>();
        r->id         = d + 1;
        r->prompt     = kld_->tokens(d);
        r->media      = kld_->media(d);
        r->max_tokens = 1;
        r->ignore_eos = true;
        r->sp.temp    = 0.0f;
        r->score      = true;
        /* A loaded control vector scores at the deployment's default (--control-vector on|off). */
        r->sp.use_control_vector = cvec_default_on();
        r->cvec_offset = cvec.offset;
        r->cvec_salt   = cvec.salt;
        r->cvec_add    = cvec_default_on() &&
                         (cvec_slotted() ? cvec.mode == CvecMode::Add : cvec_.mode == CvecMode::Add);
        r->cvec_hold   = cvec.hold;
        /* --kld-lora-sources: the other documents run as the base, in the same steps. */
        const bool via = cfg_.kld_lora_sources.empty() ||
                         kld_->source(d).rfind(cfg_.kld_lora_sources, 0) == 0;
        r->lora_slot  = via ? lora_slot : -1;
        r->lora_uid   = via ? lora_uid : 0;
        r->sink       = sinks[d].get();
        sinks[d]->id  = r->id;
        reqs[d] = std::move(r);
    }
    /* A recording that also records the calibration statistics (--calib-dir) must not preempt:
     * the re-prefilled tokens would count twice. */
    const auto t0 = std::chrono::steady_clock::now();
    int bad = 0;
    RAD_TRY(run_docs(reqs, sinks, !cfg_.calib_dir.empty(), "kld", 15, [&](size_t done, double s) {
        RAD_INFO("kld: %lld / %lld positions, %zu / %zu documents, %.0f s",
                 (long long)kld_->rows_done(), (long long)kld_->n_rows(), done, n, s);
    }, &bad));
    if (bad) return RAD_E_STATE;
    RAD_INFO("kld: %zu documents in %.0f s, %lld preemption(s)", n,
             std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
             (long long)sched_.metrics().preemptions);
    if (!cfg_.calib_dir.empty() && sched_.metrics().preemptions) {
        RAD_ERR("kld: the calibration statistics counted the tokens of %lld preempted request(s) "
                "twice; the reference is written, the statistics are not to be used",
                (long long)sched_.metrics().preemptions);
        RAD_TRY(kld_->finish());
        return RAD_E_STATE;
    }
    return kld_->finish();
}

/* --calib-corpus: every document through prefill once as a plain request, nothing scored. The
 * plugin records its statistics while the steps run and writes them once it has seen the corpus's
 * tokens (RadBuildCtx::calib_tokens). A preempted request is prefilled again, which would count
 * its tokens twice, so the documents are fed so that it cannot (run_docs), and a run that
 * preempts all the same is reported as failed. */
int Engine::run_calib() {
    if (!calib_) return RAD_E_STATE;
    if (!make_dirs(cfg_.calib_dir)) {
        RAD_ERR("calib: cannot create %s: %s", cfg_.calib_dir.c_str(), std::strerror(errno));
        return RAD_E_IO;
    }
    const size_t n = calib_->n_docs();
    {
        const KVManager& kv = ranks_[0]->kv;
        int too_long = 0;
        for (size_t d = 0; d < n; ++d) {
            const int64_t len = (int64_t)calib_->tokens(d).size();
            if (kv.can_ever_fit(len)) continue;
            RAD_ERR("calib: document %zu is %lld tokens, more than the KV pool can ever hold", d,
                    (long long)len);
            ++too_long;
        }
        if (too_long) return RAD_E_FULL;
    }
    std::vector<std::unique_ptr<server::Sink>> sinks(n);
    std::vector<std::unique_ptr<Request>> reqs(n);
    for (size_t d = 0; d < n; ++d) {
        sinks[d] = std::make_unique<server::Sink>(64);
        auto r = std::make_unique<Request>();
        r->id         = d + 1;
        r->prompt     = calib_->tokens(d);
        r->max_tokens = 1;           /* sampled from the last prefill row, never fed back */
        r->ignore_eos = true;
        r->sp.temp    = 0.0f;
        r->sink       = sinks[d].get();
        sinks[d]->id  = r->id;
        reqs[d] = std::move(r);
    }
    const auto t0 = std::chrono::steady_clock::now();
    int bad = 0;
    RAD_TRY(run_docs(reqs, sinks, true, "calib", 30, [&](size_t done, double s) {
        RAD_INFO("calib: %zu / %zu documents, %.0f s", done, n, s);
    }, &bad));
    const long long pre = (long long)sched_.metrics().preemptions;
    RAD_INFO("calib: %zu documents, %lld tokens in %.0f s, %lld preemption(s)", n,
             (long long)calib_->n_tokens(),
             std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), pre);
    if (pre) {
        RAD_ERR("calib: %lld request(s) were preempted and prefilled again, so their tokens were "
                "counted twice; rerun with fewer --max-num-seqs or a larger KV pool", pre);
        return RAD_E_STATE;
    }
    return bad ? RAD_E_STATE : RAD_OK;
}

/* Copy a step's scored rows off the cards. They follow the sampler's rows in the logits buffer in
 * the batch builder's entry order (core/sched/batch.cpp), so the walk below repeats that loop and
 * checks the count. Each rank copies on its own stream behind the step; KL mode does not
 * pipeline, so the next step waits for this. */
int Engine::score_rows(const RadBatch* b, const StepOut& so) {
    const int64_t n = b->n_out - so.n_rows;
    if (n <= 0) return RAD_OK;
    const StepPlan& plan = sched_.plan();
    std::vector<KldSpan> spans;
    int64_t row = 0;
    for (const StepEntry& e : plan.e) {
        if (!(e.req && e.req->score && e.is_prefill && e.hidden_row < 0)) continue;
        spans.push_back({ e.req->id, (int64_t)e.ctx_len, (int64_t)e.n_tokens, row });
        row += e.n_tokens;
    }
    if (row != n || n > cfg_.max_tok) {
        RAD_ERR("kld: step %d names %lld scored rows and its plan %lld", b->step, (long long)n,
                (long long)row);
        return RAD_E_STATE;
    }
    size_t queued = 0;
    int copy_rc = RAD_OK;
    for (size_t r = 0; r < kld_width_.size(); ++r) {
        Rank& rk = *ranks_[r];
        if (const int rc = rad_dev_set(rk.device); rc < 0) { copy_rc = rc; break; }
        const auto* src = static_cast<const float*>(rk.ctx.buf_ptr(rk.program.logits_buf));
        if (!src) { copy_rc = RAD_E_STATE; break; }
        const float* row_src = src + (int64_t)so.n_rows * kld_pitch_[r];
        const int64_t row_bytes = kld_width_[r] * (int64_t)sizeof(float);
        const int rc = kld_pitch_[r] == kld_width_[r]
            ? rad_memcpy_async(kld_host_[r], row_src, n * row_bytes, rk.ctx.stream())
            : rad_memcpy_2d_async(kld_host_[r], row_bytes, row_src,
                                  kld_pitch_[r] * (int64_t)sizeof(float), row_bytes, n,
                                  rk.ctx.stream());
        if (rc < 0) { copy_rc = rc; break; }
        queued = r + 1;
    }
    int sync_rc = RAD_OK;
    for (size_t r = 0; r < queued; ++r) {
        if (const int rc = rad_dev_set(ranks_[r]->device); rc < 0 && sync_rc == RAD_OK) sync_rc = rc;
        if (const int rc = rad_stream_sync(ranks_[r]->ctx.stream()); rc < 0 && sync_rc == RAD_OK)
            sync_rc = rc;
    }
    if (sync_rc < 0)
        fatal("kld: logits readback stream did not drain (%s); refusing to leave kld_host_ DMA in "
              "flight", rad_strerror(sync_rc));
    const int bind_rc = rad_dev_set(ranks_[0]->device);
    if (copy_rc < 0) return copy_rc;
    if (bind_rc < 0) return bind_rc;
    std::vector<KldShard> shards(kld_width_.size());
    for (size_t r = 0; r < shards.size(); ++r)
        shards[r] = { kld_host_[r], kld_vocab0_[r], kld_width_[r] };
    return kld_->score(spans, shards);
}

}  /* namespace rad */
