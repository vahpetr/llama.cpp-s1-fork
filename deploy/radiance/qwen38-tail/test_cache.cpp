// SPDX-License-Identifier: Apache-2.0
// Uses the project's real PrefixCache, CheckpointStore and KVManager on CPU.
// The build copies the upstream fixture with B=4 and I=256 for these cases alone.
#include "q38_mem_fixture.cpp"

TEST(q38_fine_cache_hit_requires_all_prior_blocks_and_committed_state) {
    RealMemRig r;
    REQUIRE_OK(r.init(8, 2));
    std::vector<int32_t> tokens(2432);
    for (int i = 0; i < 2432; ++i) tokens[i] = 100 + i;
    REQUIRE_OK(r.kv.add_sequence(1));
    REQUIRE_OK(r.kv.ensure(1, (int64_t)tokens.size()));
    const std::vector<std::vector<int32_t>> blocks{r.kv.block_table(1, G_FULL)};
    REQUIRE_OK(r.pc.insert(1, tokens, {}, blocks, 2432));
    for (const int at : {2048, 2428}) {
        const auto key = r.pc.prefix_key(tokens, {}, at);
        int32_t slot = -1;
        REQUIRE_OK(r.pc.reserve_checkpoint(1, at, key, &slot));
        REQUIRE(slot >= 0);
        auto* p = r.kv.checkpoint_ptr(slot);
        REQUIRE(p);
        std::memset(p, at == 2048 ? 0x11 : 0x22, (size_t)r.kv.checkpoint_bytes());
        CHECK(r.pc.probe_hit(tokens, {}).n_linear_tokens != at);
        r.pc.commit_checkpoint(key);
        r.pc.begin_step();
    }
    const auto exact = r.pc.lookup(tokens, {});
    CHECK_EQ(exact.n_attn_tokens, 2428);
    CHECK_EQ(exact.n_linear_tokens, 2428);
    REQUIRE(exact.checkpoint_slot >= 0);
    CHECK_EQ(*(unsigned char*)r.kv.checkpoint_ptr(exact.checkpoint_slot), 0x22);
    r.pc.begin_step();
    for (const int edit : {0, 2047, 2048, 2260, 2427, 2428, 2431, 2432}) {
        auto other = tokens;
        other.push_back(72);
        other.push_back(88);
        other.at(edit) += 1;
        const auto h = r.pc.lookup(other, {});
        const int expected = edit < 2048 ? 0 : edit < 2428 ? 2048 : 2428;
        CHECK_EQ(h.n_linear_tokens, expected);
        if (!expected) CHECK_EQ(h.checkpoint_slot, -1);
        else {
            REQUIRE(h.checkpoint_slot >= 0);
            CHECK_EQ(*(unsigned char*)r.kv.checkpoint_ptr(h.checkpoint_slot),
                     expected == 2048 ? 0x11 : 0x22);
        }
        r.pc.begin_step();
    }
    const HitCap cap{2368, INT64_MAX};
    CHECK_EQ(r.pc.lookup(tokens, {}, nullptr, &cap).n_linear_tokens, 2048);
    r.pc.begin_step();
    r.pc.clear();
    CHECK_EQ(r.pc.lookup(tokens, {}).n_linear_tokens, 0);
    r.kv.free_sequence(1);
}

TEST(q38_fine_cache_cancel_or_reset_cannot_publish_half_written_state) {
    for (const bool reset : {false,true}) {
        RealMemRig r;
        REQUIRE_OK(r.init(8, 2));
        std::vector<int32_t> tokens(2432, 100);
        REQUIRE_OK(r.kv.add_sequence(1));
        REQUIRE_OK(r.kv.ensure(1, (int64_t)tokens.size()));
        const std::vector<std::vector<int32_t>> blocks{r.kv.block_table(1, G_FULL)};
        REQUIRE_OK(r.pc.insert(1, tokens, {}, blocks, 2432));
        int32_t slot = -1;
        const auto key = r.pc.prefix_key(tokens, {}, 2428);
        REQUIRE_OK(r.pc.reserve_checkpoint(1, 2428, key, &slot));
        if (reset) {
            r.pc.clear();
            r.pc.commit_checkpoint(key);
        } else r.pc.abort_checkpoint(key);
        r.pc.begin_step();
        CHECK_EQ(r.pc.lookup(tokens, {}).n_linear_tokens, 0);
        CHECK_EQ(r.pc.lookup(tokens, {}).checkpoint_slot, -1);
        r.kv.free_sequence(1);
    }
}
