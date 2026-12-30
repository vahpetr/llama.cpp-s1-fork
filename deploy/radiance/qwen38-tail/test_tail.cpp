// SPDX-License-Identifier: Apache-2.0
// Compile with the pinned project's scheduler fixture, linked to the patched core.
#include "sched_test.cpp"
#include "sched/fine_tail.h"

namespace {
struct Q38Fixture : Fixture {
    Q38Fixture() : Fixture(4096, 8, 1024, 1048576) {
        cfg.tp = 1;
        cfg.max_seqs = 1;
        cfg.kv_cache_dtype = "i8";
        cfg.prefill_span = 4;
        cfg.prefill_span_step = true;
        cfg.prefill_span_first = true;
        cfg.prefill_tail_snapshot = true;
        cfg.n_spec = 5;
        cfg.draft_coupling = true;
        cfg.checkpoint_slots = 2;
        prog.meta.arch_id = "qwen4exp";
        prog.meta.n_layers = 48;
        prog.kv_groups[0].block_size = 4;
        prog.drafter.kind = RAD_DRAFT_SERIAL;
        prog.drafter.depth = 5;
        kv.setup(prog.kv_groups, cfg.max_ctx, 4096, 8);
    }
};
}

TEST(q38_fine_tail_refuses_unrelated_profiles) {
    for (int i = 0; i < 12; ++i) {
        Q38Fixture f;
        switch (i) {
            case 0: f.cfg.tp = 2; break;
            case 1: f.cfg.max_seqs = 2; break;
            case 2: f.cfg.prefix_exact = true; break;
            case 3: f.cfg.max_ctx = 262144; break;
            case 4: f.cfg.n_spec = 3; break;
            case 5: f.cfg.prefill_span = 1; break;
            case 6: f.cfg.draft_coupling = false; break;
            case 7: f.cfg.draft_depth_adaptive = true; break;
            case 8: f.prog.meta.arch_id = "deepseek41"; break;
            case 9: f.prog.kv_groups[0].block_size = 16; break;
            case 10: f.cfg.prefill_tail_snapshot = false; break;
            case 11: f.cfg.checkpoint_slots = 4; break;
        }
        ChunkGeometry g;
        CHECK_OK(chunk_geometry_resolve(f.prog, f.cfg, &g));
        CHECK(!fine_tail::compatible(f.prog, f.cfg, g));
        if (fine_tail::enabled) CHECK(f.start() < 0);
    }
}

TEST(q38_fine_tail_uses_only_complete_history_blocks) {
    Q38Fixture f;
    REQUIRE(f.start() == RAD_OK);
    auto r = f.request(2432, 64);
    r->history_end = 2429;
    int64_t pos = -1;
    f.sch.set_ckpt_inside(true);
    CHECK_EQ(f.sch.plan_chunk(2048, 2432, 1024, &pos, 0, r.get()), 384);
    CHECK_EQ(pos, fine_tail::enabled ? 2428 : 2368);
    f.sch.set_ckpt_inside(false);
    CHECK_EQ(f.sch.plan_chunk(2048, 2432, 1024, &pos, 0, r.get()), 320);
    CHECK_EQ(pos, 2368);
    f.sch.set_ckpt_inside(true);
    for (int n = 2049; n <= 3072; ++n) {
        r->prompt.resize(n);
        for (int suffix : {0, 1, 2, 3, 4, 7, 16, 63, 64, 65, 256}) {
            r->history_end = n - suffix;
            const int64_t old = r->history_end / 64 * 64;
            const int64_t cut = fine_tail::position(*r, old, 2048, n);
            CHECK(cut >= old && cut <= r->history_end && cut % 4 == 0);
            if (cut > old) {
                CHECK(cut <= n - 4 && cut < old + 64 && old % 256 != 0);
                CHECK_EQ(cut, std::min<int64_t>(r->history_end, n - 4) / 4 * 4);
            }
            if (old > 2048 && old < n && old % 256 != 0) {
                CHECK_EQ(f.sch.plan_chunk(2048, n, 1024, &pos, 0, r.get()), n - 2048);
                CHECK_EQ(pos, fine_tail::enabled ? cut : old);
            }
        }
    }
}

TEST(q38_fine_tail_request_and_resume_guards) {
    Q38Fixture f;
    auto r = f.request(2432, 64);
    r->history_end = 2429;
    const CacheHit hit{2428, 2428, 1};
    const auto previous = [](const HitCap& cap) {
        CHECK_EQ(cap.tokens, 2368);
        return CacheHit{2368, 2048, 0};
    };
    CHECK_EQ(fine_tail::bounded(hit, *r, true, previous).checkpoint_slot, 1);
    CHECK_EQ(fine_tail::bounded(hit, *r, false, previous).checkpoint_slot, 0);
    CHECK_EQ(fine_tail::bounded(hit, *r, false, [&](const HitCap&) { return hit; }).n_linear_tokens, 0);
    for (int i = 0; i < 10; ++i) {
        auto q = f.request(2432, 64);
        q->history_end = 2429;
        switch (i) {
            case 0: q->checkpoint_at = 2048; break;
            case 1: q->state = ReqState::Cancelled; break;
            case 2: q->output.push_back(4); break;
            case 3: q->score = true; break;
            case 4: q->embed = true; break;
            case 5: q->media = std::make_shared<mm::PromptMedia>(); break;
            case 6: q->history_end = 0; break;
            case 7: q->plugin_words.push_back(1); break;
            case 8: q->history_end = 2433; break;
            case 9: q->state = ReqState::Preempted; break;
        }
        CHECK_EQ(fine_tail::position(*q, 2368, 2048, 2432), 2368);
        const auto h = fine_tail::bounded(hit, *q, true, previous);
        CHECK_EQ(h.n_linear_tokens, 2048);
        CHECK_EQ(h.checkpoint_slot, 0);
    }
    r->prompt.resize(2684);
    CHECK_EQ(fine_tail::bounded(hit, *r, true, previous).checkpoint_slot, 1);
    r->prompt.resize(2685);
    CHECK_EQ(fine_tail::bounded(hit, *r, true, previous).checkpoint_slot, 0);
}

TEST(q38_fine_tail_cancel_cannot_commit) {
    for (const bool cancel : {false, true}) {
        Q38Fixture f;
        REQUIRE(f.start() == RAD_OK);
        f.sch.set_ckpt_inside(true);
        auto q = f.request(448, 1);
        q->history_end = 445;
        auto id = f.add(std::move(q));
        REQUIRE(id != 0);
        const auto* batch = f.step_req();
        REQUIRE(batch != nullptr);
        CHECK_EQ(batch->n_seq, 1);
        CHECK_EQ(batch->ckpt_cut, fine_tail::enabled ? 444 : 384);
        if (cancel) CHECK_OK(f.sch.cancel(id));
        CHECK_OK(f.commit(77));
        CHECK_EQ(f.pc.committed.size(), (size_t)!cancel);
        if (!f.pc.committed.empty()) CHECK_EQ(f.pc.committed[0], fine_tail::enabled ? 444 : 384);
    }
}

TEST(q38_fine_tail_real_admission_preserves_logit_row) {
    if (!fine_tail::enabled) return;
    for (const int len : {2432, 2496, 2560}) {
        Q38Fixture f;
        REQUIRE(f.start() == RAD_OK);
        f.sch.set_ckpt_inside(true);
        f.pc.seed(2428);
        f.pc.lin = 2428;
        f.pc.src = 1;
        auto q = f.request(len, 1);
        q->history_end = len - 3;
        REQUIRE(f.add(std::move(q)) != 0);
        const auto* batch = f.step_req();
        REQUIRE(batch != nullptr);
        CHECK_EQ(batch->n_tok, len - 2428);
        const StepEntry& e = f.sch.plan().e[0];
        CHECK_EQ(e.ctx_len, 2428);
        CHECK_EQ(e.ckpt_restore, 1);
        CHECK(e.produces_token);
        CHECK_OK(f.commit(77));
    }
}
