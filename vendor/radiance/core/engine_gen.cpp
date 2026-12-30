/* engine_gen.cpp -- a generator's loop: the driver's passes (core/gen/pass.h; driver.h for
 * images, audio_driver.h for audio, video_driver.h for video, shape_driver.h for shapes) run on the
 * ranks like token steps, one at a time, each drained before the next.
 *
 * Draining is cheap: a pass is tens to thousands of milliseconds of device work, and the next
 * pass depends only on the driver's host bookkeeping, so the wait costs the microseconds of
 * building it. Issuing ahead would need a second staging region and a commit protocol.
 */
#include "engine_priv.h"
#include "gen/pass.h"

#include <chrono>
#include <thread>

namespace rad {

/* A generator pass's kind, for the buffer probe's lines. */
static const char* pass_name(int gen) {
    switch (gen) {
    case RAD_GEN_PASS_COND:    return "cond";
    case RAD_GEN_PASS_DENOISE: return "denoise";
    case RAD_GEN_PASS_DECODE:  return "decode";
    case RAD_GEN_PASS_PROMPT:  return "prompt";
    case RAD_GEN_PASS_FRAME:   return "frame";
    case RAD_GEN_PASS_WINDOW:  return "window";
    case RAD_GEN_PASS_VOCODE:  return "vocode";
    case RAD_GEN_PASS_VCOND:   return "vcond";
    case RAD_GEN_PASS_VSTEP:   return "vstep";
    case RAD_GEN_PASS_ADECODE: return "adecode";
    case RAD_GEN_PASS_VDECODE: return "vdecode";
    case RAD_GEN_PASS_VUPSCALE: return "vupscale";
    case RAD_GEN_PASS_VENCODE: return "vencode";
    case RAD_GEN_PASS_AENCODE: return "aencode";
    case RAD_GEN_PASS_SCOND:   return "scond";
    case RAD_GEN_PASS_SSTEP:   return "sstep";
    case RAD_GEN_PASS_SLATENT: return "slatent";
    case RAD_GEN_PASS_SQUERY:  return "squery";
    case RAD_GEN_PASS_FILTER:  return "filter";
    default:                   return "";
    }
}

int Engine::gen_loop() {
    if (rad_dev_set(ranks_[0]->device) < 0)
        RAD_ERR("generator loop: could not bind rank 0's device");
    const std::vector<int> tp_cards = rank_devices();
    const TpGateActive tp_active(tp_cards);
    int step = 0, idle = 0;
    /* Drain every rank stream before releasing TP gates or tearing down request host buffers;
     * an undrained GPU stream is fatal. */
    auto drain_ranks = [&]() {
        for (auto& rk : ranks_) {
            if (rad_stream_sync(rk->ctx.stream()) < 0)
                fatal("generator pass did not drain; request storage or card lock is still owned");
        }
    };
    /* An error ends the driver's requests, then the loop. */
    auto stop = [&](int st) {
        gen_->shutdown("the engine stopped on an error and is not serving", st);
        return fail_loop(st);
    };
    while (!stopping_.load(std::memory_order_acquire)) {
        /* Every rank stream was synced at the end of the previous pass (or we are idle), so any
         * idle adapter slot has zero GPU work in flight and is safe to reuse immediately. */
        lora_epoch_.fetch_add(lora::kSlotCoolRounds, std::memory_order_acq_rel);
        flex_service();
        quiet_service();
        flex_room_tick(rad_mono_ns());
        /* A failed memory handoff can wake a parked generator. Do not let next() stage
         * another pass against allocations whose ownership is still unresolved. Call next()
         * BEFORE acquiring tp_lock because AudioDriver::next() can grow flex KV via
         * broker_->flex_grow() + TpCardPause (which would self-deadlock under tp_lock). */
        if (memory_fence_status() < 0) return stop(memory_fence_status());
        const RadBatch* b = gen_->next(step);
        if (!b) {
            step_batch_.store(nullptr, std::memory_order_release);
            if (const int fs = gen_->fatal_status(); fs < 0) {
                RAD_ERR("generator staging failed: %s -- the engine cannot continue",
                        rad_strerror(fs));
                drain_ranks();
                return stop(fs);
            }
            if (hold_req_.load(std::memory_order_acquire)) {
                hold_point();
                continue;
            }
            if (idle < 200) ++idle;
            std::this_thread::sleep_for(std::chrono::microseconds(idle * 50));
            continue;
        }
        idle = 0;
        std::optional<TpStepLock> tp_lock;
        if (!tp_cards.empty()) tp_lock.emplace(tp_cards, true);
        /* A hybrid model's recurrent state: the slots a newly admitted request was granted. */
        clear_fresh_states();
        if (const int ps = prepare_release(b); ps < 0) {
            drain_ranks();
            return stop(ps);
        }
        for (auto& rk : ranks_) rk->ctx.set_gen_lora_slot(gen_->lora_slot());
        issue_what_.store(kIssueModel, std::memory_order_release);
        step_batch_.store(b, std::memory_order_release);
        barrier_->arrive_and_wait();      /* release the ranks */
        barrier_->arrive_and_wait();      /* wait for them */
        int st = step_status_.load(std::memory_order_acquire);
        if (st < 0) {
            RAD_ERR("generator pass %d failed: %s -- the engine cannot continue", step,
                    rad_strerror(st));
            drain_ranks();
            return stop(st);
        }
        /* What the pass leaves for the host (an image, a window's samples, the frames' status),
         * copied behind it on rank 0's stream; every rank holds the same values. */
        for (const gen::IPassDriver::Readback& r : gen_->readbacks()) {
            if (st < 0 || r.bytes <= 0) continue;
            const void* src = ranks_[0]->ctx.buf_ptr(r.buf);
            if (!src) {
                const char* bname = ((size_t)r.buf < ranks_[0]->program.buffers.size())
                    ? ranks_[0]->program.buffers[(size_t)r.buf].name.c_str() : "?";
                RAD_ERR("the generator's output buffer '%s' was declared but never planned", bname);
                st = RAD_E_STATE;
                break;
            }
            st = rad_memcpy_async(r.host, src, r.bytes, ranks_[0]->ctx.stream());
        }
        /* Always drain every rank's stream before stop() tears down request host buffers. */
        drain_ranks();
        /* The CPU tail's late merges, logged; rows nobody computed end the driver's requests. */
        for (auto& rk : ranks_)
            if (rk->ctx.ct_poll() && st >= 0) st = RAD_E_DEVICE;
        if (st < 0) {
            RAD_ERR("generator pass %d: the device failed: %s", step, rad_strerror(st));
            return stop(st);
        }
        dump_buffers(ranks_[0]->ctx, step, pass_name(b->gen));
        gen_->done();
        ++step;
    }
    return RAD_OK;
}

}  /* namespace rad */
