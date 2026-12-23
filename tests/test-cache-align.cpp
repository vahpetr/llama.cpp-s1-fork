// [TAG_CACHE_ALIGN] byte-aligned prompt-cache splice core (P16e part 1): synthetic cases for every boundary rule on a
// toy vocab table, then the three logged v75 incidents replayed from their disk-cache .tok entries on the prod vocab
// (vocab-only load; skipped with a note when the GGUF / .tok files are absent, CACHE_ALIGN_REQUIRE_REAL=1 = fail)
#include "server-cache-align.h"
#include "server-common.h"
#include "server-context.h"
#include "server-task.h"
#include "server-tool-prefill.h"
#include "server-slot-restore.h"
#include <sstream>
#include "../ggml/src/ggml-vulkan/submit-guard.hpp"
#include "server-ckpt-buffer.h"
#include "../src/llama-gdn-admission.h"
#include "../src/llama-kv-cache.h"
#include "../src/llama-q38-tool.h"
#include "chat.h"
#include "common.h"
#include "llama.h"
#include "mtmd.h"

#include <chrono>
#include <cstdio>
#include <random>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static int n_fail = 0;

#define CHECK(c)                                                         \
    do {                                                                 \
        if (!(c)) {                                                      \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            n_fail++;                                                    \
        }                                                                \
    } while (0)

// toy vocab
enum : llama_token {
    IM_START = 0, IM_END = 1, THINK_END = 2, USER = 3, NL = 4, SP_PAREN = 5, PREC = 6, ACHE = 7, PRE = 8, CACHE = 9,
    LT = 10, BAR = 11, IM = 12, UEND = 13, BAR_GT = 14, LT_SLASH = 15, THINK = 16, GT = 17, B_D0 = 18, B_BC = 19,
    CYR_M = 20, ASSISTANT = 21, HELLO = 22, WORLD = 23, BOX = 24, BOX2 = 25, USER_NL = 26, UNUSED = 27, X = 28,
    W_LIT = 29, // ordinary " world<|im_end|>\n"
    N_TOY = 30,
};

static server_cache_align_vocab toy_vocab() {
    std::vector<std::string> p(N_TOY);
    p[IM_START] = "<|im_start|>"; p[IM_END] = "<|im_end|>"; p[THINK_END] = "</think>";
    p[USER] = "user"; p[NL] = "\n"; p[SP_PAREN] = " ("; p[PREC] = "prec"; p[ACHE] = "ache"; p[PRE] = "pre";
    p[CACHE] = "cache"; p[LT] = "<"; p[BAR] = "|"; p[IM] = "im"; p[UEND] = "_end"; p[BAR_GT] = "|>";
    p[LT_SLASH] = "</"; p[THINK] = "think"; p[GT] = ">"; p[B_D0] = "\xD0"; p[B_BC] = "\xBC"; p[CYR_M] = "\xD0\xBC";
    p[ASSISTANT] = "assistant"; p[HELLO] = "hello"; p[WORLD] = " world"; p[BOX] = "\xE2\x95\x90";
    p[BOX2] = "\xE2\x95\x90\xE2\x95\x90"; p[USER_NL] = "user\n"; p[UNUSED] = ""; p[X] = "x";
    p[W_LIT] = " world<|im_end|>\n";
    return server_cache_align_vocab::from_pieces(p, { IM_START, IM_END, THINK_END });
}

static common_chat_msg_delimiters toy_delims() {
    // "<|im_start|>user\n" tokenized canonically in the toy vocab
    common_chat_msg_delimiters d;
    d.delimiters.push_back({ COMMON_CHAT_ROLE_ASSISTANT, "<|im_start|>assistant", { IM_START, ASSISTANT } });
    d.delimiters.push_back({ COMMON_CHAT_ROLE_USER,      "<|im_start|>user\n",    { IM_START, USER, NL } });
    return d;
}

// full-split cross-check of the position-local span check: spans of S == spans of N mapped through the splice
static bool spans_match(const common_chat_msg_delimiters & d, const llama_tokens & N, const llama_tokens & S,
                        const server_cache_align_result & r) {
    const auto sn = d.split(N), ss = d.split(S);
    if (sn.spans.size() != ss.spans.size()) {
        return false;
    }
    for (size_t k = 0; k < sn.spans.size(); k++) {
        const auto mp = server_cache_align_map_pos(r, sn.spans[k].pos);
        if (mp.snapped || mp.pos != ss.spans[k].pos || sn.spans[k].role != ss.spans[k].role) {
            return false;
        }
    }
    return true;
}

static std::string bytes_of(const server_cache_align_vocab & v, const llama_tokens & t) {
    std::string s;
    for (auto x : t) {
        s += v.piece[x];
    }
    return s;
}

static void synthetic() {
    const auto v = toy_vocab();
    const auto d = toy_delims();
    server_cache_align_params pd;
    pd.delims = &d;

    // structural flags: listed ids + the empty piece
    CHECK(v.is_structural(IM_END) && v.is_structural(UNUSED) && !v.is_structural(USER) && v.is_structural(-5));

    // 1. forced split ` (` `prec` `ache` vs ` (` `pre` `cache`, next turn: rule (b) at the end of C, delta 0
    {
        const llama_tokens C = { IM_START, ASSISTANT, NL, HELLO, SP_PAREN, PREC, ACHE };
        const llama_tokens N = { IM_START, ASSISTANT, NL, HELLO, SP_PAREN, PRE, CACHE, IM_END, NL, IM_START, USER, NL, X };
        const auto r = server_cache_align(C, N, v, pd);
        CHECK(r.status == CACHE_ALIGN_ALIGNED);
        CHECK(r.n_lcp == 5 && r.n_c == 7 && r.n_n == 7 && r.delta() == 0 && r.n_spans == 1);
        const auto S = server_cache_align_splice(C, N, r);
        CHECK(bytes_of(v, S) == bytes_of(v, N));
        CHECK(llama_tokens(S.begin(), S.begin() + 7) == C);
        const auto ss = d.split(S);
        CHECK(ss.spans.size() == 2 && ss.spans[1].role == COMMON_CHAT_ROLE_USER && ss.spans[1].pos == 9);
        CHECK(spans_match(d, N, S, r));
        // no delimiters: same splice, no span check
        const auto r0 = server_cache_align(C, N, v);
        CHECK(r0.aligned() && r0.n_c == 7 && r0.n_n == 7);
    }
    // 2. BOX BOX (cached) vs BOX2 (canonical): delta +1, spans after the splice shift by delta
    {
        const llama_tokens C = { IM_START, USER, NL, HELLO, BOX, BOX, WORLD };
        const llama_tokens N = { IM_START, USER, NL, HELLO, BOX2, WORLD, IM_END, NL, IM_START, USER, NL, X };
        const auto r = server_cache_align(C, N, v, pd);
        CHECK(r.aligned() && r.n_lcp == 4 && r.n_c == 7 && r.n_n == 6 && r.delta() == 1);
        const auto S = server_cache_align_splice(C, N, r);
        const auto ss = d.split(S);
        CHECK(ss.spans.size() == 2 && ss.spans[0].pos == 0 && ss.spans[1].pos == 9); // 8 + 1
        CHECK(spans_match(d, N, S, r));
        CHECK(S.size() == N.size() + 1 && bytes_of(v, S) == bytes_of(v, N));
    }
    // 3. literal vs structural collisions, both directions, `<|im_end|>` and `</think>`: stop before, no splice
    {
        const llama_tokens C = { HELLO, SP_PAREN, PREC, ACHE, LT, BAR, IM, UEND, BAR_GT };     // literal spelling
        const llama_tokens N = { HELLO, SP_PAREN, PRE, CACHE, IM_END, NL };                    // structural
        auto r = server_cache_align(C, N, v, pd);
        CHECK(r.status == CACHE_ALIGN_NONE && r.n_c == 2 && r.n_n == 2 && r.stop == CACHE_ALIGN_STOP_LITERAL);
        r = server_cache_align(N, C, v, pd);                                                     // reversed
        CHECK(r.status == CACHE_ALIGN_NONE && r.n_c == 2 && r.stop == CACHE_ALIGN_STOP_LITERAL);
        const llama_tokens C2 = { HELLO, SP_PAREN, PREC, ACHE, THINK_END, X };
        const llama_tokens N2 = { HELLO, SP_PAREN, PRE, CACHE, LT_SLASH, THINK, GT, X };
        r = server_cache_align(C2, N2, v);
        CHECK(r.status == CACHE_ALIGN_NONE && r.n_c == 2 && r.stop == CACHE_ALIGN_STOP_LITERAL);
        r = server_cache_align(N2, C2, v);
        CHECK(r.status == CACHE_ALIGN_NONE && r.n_c == 2 && r.stop == CACHE_ALIGN_STOP_LITERAL);
        // a structural token that does not start at a joint boundary (BOX2 cached vs BOX + `<|im_end|>`)
        r = server_cache_align({ HELLO, BOX2, X }, { HELLO, BOX, IM_END }, v);
        CHECK(r.status == CACHE_ALIGN_NONE && r.n_c == 1 && r.stop == CACHE_ALIGN_STOP_STRUCTURAL);
        // (review r1 5) the unmatched remainder is longer than the structural piece: ordinary bytes spelling
        //   `<|im_end|>\n` against `<|im_end|>` - LITERAL, both directions
        r = server_cache_align({ HELLO, W_LIT, X }, { HELLO, WORLD, IM_END, NL }, v);
        CHECK(r.status == CACHE_ALIGN_NONE && r.n_c == 1 && r.stop == CACHE_ALIGN_STOP_LITERAL);
        r = server_cache_align({ HELLO, WORLD, IM_END, NL }, { HELLO, W_LIT, X }, v);
        CHECK(r.status == CACHE_ALIGN_NONE && r.n_c == 1 && r.stop == CACHE_ALIGN_STOP_LITERAL);
        // a remainder that is no head of the structural piece stays STRUCTURAL
        r = server_cache_align({ HELLO, BOX2, LT, BAR, IM }, { HELLO, BOX, IM_END }, v);
        CHECK(r.stop == CACHE_ALIGN_STOP_STRUCTURAL); // the remainder BOX is not a head of `<|im_end|>`
    }
    // 4. UTF-8: byte pieces vs the full character, joint boundary after the character
    {
        const llama_tokens C = { HELLO, B_D0, B_BC, WORLD };
        const llama_tokens N = { HELLO, CYR_M, WORLD, IM_END };
        const auto r = server_cache_align(C, N, v);
        CHECK(r.aligned() && r.n_c == 4 && r.n_n == 3 && r.delta() == 1);
        CHECK(r.syncs.size() == 3 && r.syncs[1] == std::make_pair((size_t) 2, (size_t) 3));
        // a pin between the byte pieces (C side) is not a request coordinate; the request's 2 = after CYR_M -> C 3
        const auto mp = server_cache_align_map_pos(r, 2);
        CHECK(mp.pos == 3 && !mp.snapped);
    }
    // 5. Continue (rule c): prompt ends inside the cached reply
    {
        const llama_tokens C = { HELLO, SP_PAREN, PREC, ACHE, WORLD };
        // at a joint boundary
        auto r = server_cache_align(C, { HELLO, SP_PAREN, PRE, CACHE }, v);
        CHECK(r.aligned() && r.n_c == 4 && r.n_n == 4);
        CHECK(server_cache_align_splice(C, { HELLO, SP_PAREN, PRE, CACHE }, r) == llama_tokens({ HELLO, SP_PAREN, PREC, ACHE }));
        // mid-token (`pre` ends inside `prec`): the last common boundary = the LCP
        r = server_cache_align(C, { HELLO, SP_PAREN, PRE }, v);
        CHECK(r.status == CACHE_ALIGN_NONE && r.n_c == 2 && r.n_n == 2);
        // mid-UTF-8 character: N ends after the lead byte, C holds the full character
        r = server_cache_align({ HELLO, CYR_M, WORLD }, { HELLO, B_D0 }, v);
        CHECK(r.status == CACHE_ALIGN_NONE && r.n_c == 1 && r.n_n == 1);
        // BOX vs BOX2 at the end of N
        r = server_cache_align({ HELLO, BOX2 }, { HELLO, BOX }, v);
        CHECK(r.status == CACHE_ALIGN_NONE && r.n_c == 1);
    }
    // 6. byte mismatch after a re-segmented span inside the same fragment: the intermediate sync is not usable
    {
        const llama_tokens C = { IM_START, ASSISTANT, NL, HELLO, SP_PAREN, PREC, ACHE, WORLD };
        const llama_tokens N = { IM_START, ASSISTANT, NL, HELLO, SP_PAREN, PRE, CACHE, X, IM_END };
        const auto r = server_cache_align(C, N, v, pd);
        CHECK(r.status == CACHE_ALIGN_NONE && r.n_c == 5 && r.n_n == 5 && r.stop == CACHE_ALIGN_STOP_BYTES);
        CHECK(server_cache_align_splice(C, N, r) == N);
    }
    // 7. delimiter ambiguity: the cached `<|im_start|>` `user\n` (explicit-id origin) breaks the user span at the
    //    later point (n 10 / c 9) -> retry the earlier usable point (before the common `<|im_start|>`)
    {
        const llama_tokens C = { HELLO, SP_PAREN, PREC, ACHE, IM_END, NL, IM_START, USER_NL, HELLO, IM_END };
        const llama_tokens N = { HELLO, SP_PAREN, PRE, CACHE, IM_END, NL, IM_START, USER, NL, HELLO, IM_END, NL, IM_START, ASSISTANT, NL };
        auto r = server_cache_align(C, N, v, pd);
        CHECK(r.aligned() && r.n_c == 6 && r.n_n == 6 && r.n_tried == 1);
        const auto ss = d.split(server_cache_align_splice(C, N, r));
        CHECK(ss.spans.size() == 2 && ss.spans[0].pos == 6 && ss.spans[0].role == COMMON_CHAT_ROLE_USER);
        CHECK(spans_match(d, N, server_cache_align_splice(C, N, r), r));
        // without delimiters the later point wins
        r = server_cache_align(C, N, v);
        CHECK(r.aligned() && r.n_c == 9 && r.n_n == 10);
        // the only usable point breaks the span -> declined, never an assert
        const llama_tokens C2 = { HELLO, IM_START, USER_NL, PREC, ACHE, IM_END };
        const llama_tokens N2 = { HELLO, IM_START, USER, NL, PRE, CACHE, IM_END, NL };
        r = server_cache_align(C2, N2, v, pd);
        CHECK(r.status == CACHE_ALIGN_DECLINED_SPANS && r.n_c == 2 && r.n_n == 2 && r.n_tried == 1);
        CHECK(server_cache_align_splice(C2, N2, r) == N2);
        // retries exhausted
        server_cache_align_params p0 = pd;
        p0.max_span_retries = 0;
        r = server_cache_align(C, N, v, p0);
        CHECK(r.status == CACHE_ALIGN_DECLINED_SPANS && r.n_c == 2 && r.n_n == 2);
    }
    // 8. pin mapping: exact boundary, shift past the splice, snap inside a re-segmented token
    {
        const llama_tokens C = { HELLO, BOX2, WORLD };
        const llama_tokens N = { HELLO, BOX, BOX, WORLD, IM_END };
        const auto r = server_cache_align(C, N, v);
        CHECK(r.aligned() && r.n_c == 3 && r.n_n == 4 && r.delta() == -1);
        auto mp = server_cache_align_map_pos(r, 1);
        CHECK(mp.pos == 1 && !mp.snapped);
        mp = server_cache_align_map_pos(r, 2);                 // between BOX and BOX = inside the cached BOX2
        CHECK(mp.pos == 1 && mp.snapped);
        mp = server_cache_align_map_pos(r, 3);
        CHECK(mp.pos == 2 && !mp.snapped);
        mp = server_cache_align_map_pos(r, 4);
        CHECK(mp.pos == 3 && !mp.snapped);
        mp = server_cache_align_map_pos(r, 5);
        CHECK(mp.pos == 4 && !mp.snapped);
    }
    // 8b. (review r1 7) cache_pin at a turn start inside a re-split region maps to that turn's start in S; a pin inside a
    //     re-split token snaps down to the previous span start of S (where checkpoints are made), not to a bare boundary
    {
        // turn 1 (user) | reply with two re-split spans | turn 2 (user) | re-split | end of C; N continues
        const llama_tokens C = { IM_START, USER, NL, X, IM_END, NL, IM_START, ASSISTANT, NL, BOX, BOX, IM_END, NL,
                                 IM_START, USER, NL, PREC, ACHE };
        const llama_tokens N = { IM_START, USER, NL, X, IM_END, NL, IM_START, ASSISTANT, NL, BOX2, IM_END, NL,
                                 IM_START, USER, NL, PRE, CACHE, IM_END, NL, IM_START, ASSISTANT, NL };
        const auto r = server_cache_align(C, N, v, pd);
        CHECK(r.aligned() && r.n_lcp == 9 && r.n_c == 18 && r.n_n == 17 && r.delta() == 1);
        const auto S  = server_cache_align_splice(C, N, r);
        const auto sn = d.split(N), ss = d.split(S);
        CHECK(spans_match(d, N, S, r) && sn.spans.size() == 4 && ss.spans.size() == 4);
        // the second user turn starts at 12 in N, at 13 in S
        CHECK(sn.spans[2].pos == 12 && ss.spans[2].pos == 13);
        auto mp = server_cache_align_map_pin(r, 12, sn, ss);
        CHECK(mp.pos == 13 && !mp.snapped);
        // 16 = between `pre` and `cache` (inside the cached `prec` `ache` split): snapped to the turn start 13
        mp = server_cache_align_map_pin(r, 16, sn, ss);
        CHECK(mp.pos == 13 && mp.snapped);
        // an exact boundary that is no span start maps exactly
        mp = server_cache_align_map_pin(r, 15, sn, ss);
        CHECK(mp.pos == 16 && !mp.snapped);
    }
    // 9. media: the walk stops at a placeholder; media after the splice point in N declines
    {
        const llama_tokens C = { HELLO, SP_PAREN, PREC, ACHE };
        const llama_tokens N = { HELLO, SP_PAREN, PRE, CACHE, IM_END, LLAMA_TOKEN_NULL, LLAMA_TOKEN_NULL };
        auto r = server_cache_align(C, N, v);
        CHECK(r.status == CACHE_ALIGN_DECLINED_MEDIA && r.n_c == 2 && r.n_n == 2);
        r = server_cache_align({ HELLO, LLAMA_TOKEN_NULL, X }, { HELLO, LLAMA_TOKEN_NULL, WORLD }, v);
        CHECK(r.n_lcp == 1 && r.stop == CACHE_ALIGN_STOP_MEDIA && r.status == CACHE_ALIGN_NONE);
    }
    // 10. ids outside the table, empty pieces, identical prompts, caller-given LCP
    {
        auto r = server_cache_align({ HELLO, 999 }, { HELLO, 998 }, v);
        CHECK(r.status == CACHE_ALIGN_NONE && r.stop == CACHE_ALIGN_STOP_STRUCTURAL);
        r = server_cache_align({ HELLO, UNUSED, PREC, ACHE }, { HELLO, PRE, CACHE }, v);
        CHECK(r.status == CACHE_ALIGN_NONE && r.n_c == 1);
        const llama_tokens A = { IM_START, USER, NL, HELLO };
        r = server_cache_align(A, A, v, pd);
        CHECK(r.status == CACHE_ALIGN_NONE && r.n_c == 4 && r.n_n == 4 && server_cache_align_splice(A, A, r) == A);
        server_cache_align_params pl;
        pl.n_lcp = 2;
        r = server_cache_align({ HELLO, SP_PAREN, PREC, ACHE }, { HELLO, SP_PAREN, PRE, CACHE }, v, pl);
        CHECK(r.n_lcp == 2 && r.aligned() && r.n_c == 4);
    }
    // 11. provenance + gate (knob off = never)
    {
        CHECK(server_cache_align_prompt_from_text(common_json("text")));
        CHECK(server_cache_align_prompt_from_text(common_json::parse(R"({"prompt_string":"x","multimodal_data":[]})")));
        CHECK(!server_cache_align_prompt_from_text(common_json::parse("[1,2,3]")));
        CHECK(!server_cache_align_prompt_from_text(common_json::parse(R"([1,"a",3])")));
        CHECK(!server_cache_align_prompt_from_text(common_json::parse(R"(["a","b"])")));
        CHECK(!server_cache_align_prompt_from_text(common_json::parse(R"({"prompt_string":[1,2]})")));
        server_cache_align_gate g;
        g.from_text = true;
        CHECK(!server_cache_align_eligible(g));                // knob off (default)
        g.enabled = true;
        CHECK(server_cache_align_eligible(g));
        g.n_cmpl = 2;     CHECK(!server_cache_align_eligible(g)); g.n_cmpl = 1;
        g.is_child = true; CHECK(!server_cache_align_eligible(g)); g.is_child = false;
        g.cache_prompt = false; CHECK(!server_cache_align_eligible(g)); g.cache_prompt = true;
        g.from_text = false; CHECK(!server_cache_align_eligible(g));
    }
}

// ---- part 2: the two-coordinate match the server's matching sites use ----
static void coordinates() {
    const auto v = toy_vocab();
    const auto d = toy_delims();
    const auto st = [](const llama_tokens & t) { return server_tokens(t, false); };

    const llama_tokens N = { HELLO, CYR_M, CYR_M, IM_END, NL, X };
    server_cache_matcher m;
    m.vocab  = &v;
    m.delims = &d;

    // inactive (knob off / ineligible / nullptr): n_c = n_n = the id LCP - the v75 comparisons
    const llama_tokens C1 = { HELLO, B_D0, B_BC, B_D0, B_BC };   // finer segmentation, fewer bytes
    const llama_tokens C2 = { HELLO, CYR_M, CYR_M, IM_END };     // fewer tokens, more bytes
    for (const server_cache_matcher * off : { (const server_cache_matcher *) nullptr, (const server_cache_matcher *) new server_cache_matcher() }) {
        const auto a = server_cache_match_tokens(st(C1), st(N), off);
        CHECK(a.n_lcp == 1 && a.n_c == 1 && a.n_n == 1 && !a.aligned);
        const auto b = server_cache_match_tokens(st(C2), st(N), off);
        CHECK(b.n_lcp == 4 && b.n_c == 4 && b.n_n == 4);
        delete off;
    }

    // active: two coordinates. C1 keeps 5 cached tokens (retention n_c) for 3 prompt tokens (coverage n_n)
    const auto a = server_cache_match_tokens(st(C1), st(N), &m);
    CHECK(a.aligned && a.n_lcp == 1 && a.n_c == 5 && a.n_n == 3);
    const auto b = server_cache_match_tokens(st(C2), st(N), &m);
    CHECK(!b.aligned && b.n_c == 4 && b.n_n == 4);
    // the rank key n_n (monotone in the matched bytes): C1 keeps more cached tokens, C2 covers more of the prompt -> C2
    CHECK(a.n_c > b.n_c && b.n_n > a.n_n);
    // f_keep = n_c / |C| (1.0 for C1: the whole cache is kept), f_sim = n_n / |N|
    CHECK(a.n_c == C1.size() && b.n_c == C2.size());

    // the media-aware id LCP of server_tokens is the walk's start
    const auto c = server_cache_match_tokens(st({ HELLO, CYR_M, B_D0, B_BC }), st(N), &m);
    CHECK(c.n_lcp == 2 && c.aligned && c.n_c == 4 && c.n_n == 3);
    // the full result for a later splice of the same pair (the launch reuses the selection's walk)
    server_cache_align_result full;
    const auto c2 = server_cache_match_tokens(st({ HELLO, CYR_M, B_D0, B_BC }), st(N), &m, &full);
    CHECK(c2.aligned && full.aligned() && full.n_c == 4 && full.n_n == 3 && full.syncs.size() == 2);

    // provenance per subprompt, mirroring tokenize_input_prompts' split
    auto pf = server_cache_align_prompts_from_text(common_json::parse(R"(["a", {"prompt_string":"b"}, [1,2]])"));
    CHECK(pf.size() == 3 && pf[0] && pf[1] && !pf[2]);
    pf = server_cache_align_prompts_from_text(common_json::parse(R"([1, "a"])")); // one mixed prompt
    CHECK(pf.size() == 1 && !pf[0]);
    pf = server_cache_align_prompts_from_text(common_json("text"));
    CHECK(pf.size() == 1 && pf[0]);
}

// ---- an mmproj-loaded server: every server_tokens has has_mtmd = true; media positions read LLAMA_TOKEN_NULL ----
static mtmd_input_chunk * audio_chunk(uint32_t n_tokens, const std::string & id) {
    // a placeholder audio chunk in mtmd's serialization (version, type, no text, no image, audio{n, id, batch{})})
    std::vector<char> b;
    const auto put = [&](const void * p, size_t n) { b.insert(b.end(), (const char *) p, (const char *) p + n); };
    const uint64_t ver = MTMD_SERIALIZATION_VERSION, zero64 = 0, id_len = id.size();
    const uint32_t type = MTMD_INPUT_CHUNK_TYPE_AUDIO;
    const uint8_t  no = 0, yes = 1;
    put(&ver, 8); put(&type, 4); put(&zero64, 8); put(&no, 1); put(&yes, 1);
    put(&n_tokens, 4); put(&id_len, 8); put(id.data(), id.size());
    put(&yes, 1); put(&zero64, 8); // batch_f32: is_audio, 0 entries
    return mtmd_input_chunk_load(b.data(), b.size());
}

// [TAG_MUSE_SWA_APPEND] Same text LCP, position ranges and slot-local
// provenance as the server. Any uncertainty must keep the checkpoint path.
static void test_swa_append() {
    const auto text = [](int n) { return server_tokens(llama_tokens(n, HELLO), true); };
    for (int n : { 1, 575, 1087, 2047, 2048, 2049, 32831 }) {
        server_prompt p;
        p.tokens = text(n);
        p.mark_swa_live(true, 0);
        const auto next = text(n + 512);
        const int lcp = p.tokens.get_common_prefix(next);
        CHECK(p.can_append_swa(next, lcp, 2048, n, 0, n-1, 0, n-1) == (n <= 2048));
        CHECK(!p.can_append_swa(next, lcp, 0, n, 0, n-1, 0, n-1));
        CHECK(!p.can_append_swa(next, lcp, 2048, n, 1, n-1, 0, n-1)); // wrapped target
        CHECK(!p.can_append_swa(next, lcp, 2048, n, 0, n-1, 1, n-1)); // wrapped draft
        CHECK(!p.can_append_swa(next, lcp, 2048, n, 0, n, 0, n-1));   // untrimmed target
        CHECK(!p.can_append_swa(next, lcp, 2048, n, 0, n-1, 0, n-2)); // missing draft tail
        CHECK(!p.can_append_swa(next, lcp, 2048, n+1, 0, n-1, 0, n-1));
        CHECK(!p.can_append_swa(p.tokens, n, 2048, n, 0, n-1, 0, n-1)); // identical: re-evaluate logits
    }

    server_prompt p;
    p.tokens = text(575);
    const auto next = text(1087);
    auto eligible = [&]() { return p.can_append_swa(next, 575, 2048, 575, 0, 574, 0, 574); };
    CHECK(!eligible()); // restored states do not inherit live provenance
    p.mark_swa_live(true, 507);
    CHECK(!eligible()); // old checkpoint
    p.mark_swa_live(true, 0);
    CHECK(eligible());
    auto divergent = text(574);
    divergent.push_back(WORLD);
    divergent.push_back(HELLO);
    CHECK(!p.can_append_swa(divergent, p.tokens.get_common_prefix(divergent), 2048, 574, 0, 574, 0, 574));
    auto media_input = text(575);
    mtmd::input_chunk_ptr chunk(audio_chunk(3, "append"));
    CHECK(chunk);
    if (chunk) {
        media_input.push_back(chunk.get());
        CHECK(!p.can_append_swa(media_input, 575, 2048, 575, 0, 574, 0, 574));
    }
    p.partial = true; CHECK(!eligible()); p.partial = false;
    p.noncanonical = true; CHECK(!eligible()); p.noncanonical = false;
    p.draft_gap = 1; CHECK(!eligible()); p.draft_gap = 0;
    p.adopted_from = "other"; CHECK(!eligible()); p.adopted_from.clear();
    CHECK(p.clone().swa_live_n == 0);
    p.mark_swa_live(false, 575); CHECK(!eligible()); // cancel
    p.mark_swa_live(true, 0); CHECK(eligible());
    p.clear();
    p.tokens = text(575);
    CHECK(!eligible()); // identical /slots restore including a valid draft appendix
    p.mark_swa_live(true, 0);
    p.tokens = text(1087);
    p.mark_swa_live(true, 575);
    CHECK(p.swa_live_n == 1087); // a second live append
}

static void media() {
    const auto v = toy_vocab();
    const auto d = toy_delims();
    server_cache_matcher m;
    m.vocab  = &v;
    m.delims = &d;
    mtmd::input_chunk_ptr a(audio_chunk(3, "a0"));
    CHECK(a && mtmd_input_chunk_get_n_tokens(a.get()) == 3);
    if (!a) {
        return;
    }
    const auto mk = [&](const llama_tokens & pre, const llama_tokens & post) {
        server_tokens t(pre, true);
        t.push_back(a.get());
        for (auto x : post) { t.push_back(x); }
        return t;
    };
    const auto txt = [](const llama_tokens & t) { return server_tokens(t, true); }; // mmproj loaded, no media

    // text-only prompts with has_mtmd = true (the W1 abort): same result as has_mtmd = false
    const llama_tokens C1 = { HELLO, B_D0, B_BC, B_D0, B_BC };
    const llama_tokens N  = { HELLO, CYR_M, CYR_M, IM_END, NL, X };
    const auto r0 = server_cache_match_tokens(server_tokens(C1, false), server_tokens(N, false), &m);
    const auto r1 = server_cache_match_tokens(txt(C1), txt(N), &m);
    CHECK(r1.aligned && r1.n_lcp == r0.n_lcp && r1.n_c == r0.n_c && r1.n_n == r0.n_n);
    CHECK(txt(N).get_raw_tokens() == N);

    // media chunk in the shared prefix: the media-aware LCP passes it, the walk aligns the text after it
    const server_tokens Cm = mk({ HELLO }, { B_D0, B_BC, B_D0, B_BC });
    const server_tokens Nm = mk({ HELLO }, { CYR_M, CYR_M, IM_END, NL, X });
    CHECK(Cm.get_raw_tokens().size() == 8 && Cm.get_raw_tokens()[1] == LLAMA_TOKEN_NULL && Cm.get_raw_tokens()[3] == LLAMA_TOKEN_NULL);
    const auto rm = server_cache_match_tokens(Cm, Nm, &m);
    CHECK(rm.n_lcp == 4 && rm.aligned && rm.n_c == 8 && rm.n_n == 6);

    // media in the cache past the LCP: the walk stops at LLAMA_TOKEN_NULL, no splice across it
    const server_tokens Cx = mk({ HELLO, B_D0 }, { X });
    const auto rx = server_cache_match_tokens(Cx, txt(N), &m);
    CHECK(rx.n_lcp == 1 && rx.n_c <= 2 && rx.n_n <= 2);
    // media in the prompt past the splice point: declined (n_c = n_n = the id LCP)
    const server_tokens Nx = mk({ HELLO, CYR_M, CYR_M }, { X });
    const auto ry = server_cache_match_tokens(txt(C1), Nx, &m);
    CHECK(!ry.aligned && ry.n_c == ry.n_lcp && ry.n_n == ry.n_lcp);
}

// ---- (review r1 1) cost of one matching pass at 1M: |N| = 1M, 60 candidates, matcher active vs inactive ----
static void perf_1m() {
    // vocab: 4 structural ids, 8 one-char + 64 two-char ordinary pieces over "abcdefgh"
    std::vector<std::string> p = { "<|s|>", "<|e|>", "<|u|>", "<|a|>" };
    const std::string al = "abcdefgh";
    for (char a : al) { p.push_back(std::string(1, a)); }
    for (char a : al) { for (char b : al) { p.push_back(std::string(1, a) + b); } }
    const auto v = server_cache_align_vocab::from_pieces(p, { 0, 1, 2, 3 });
    const auto one = [](char c) { return (llama_token) (4 + (c - 'a')); };
    common_chat_msg_delimiters d;
    d.delimiters.push_back({ COMMON_CHAT_ROLE_USER,      "", { 0, 2 } });
    d.delimiters.push_back({ COMMON_CHAT_ROLE_ASSISTANT, "", { 0, 3 } });

    std::mt19937 rng(42);
    const size_t n_prompt = 1u << 20;
    llama_tokens N;
    N.reserve(n_prompt);
    while (N.size() < n_prompt) {
        if (N.size() % 2048 == 0) {
            N.push_back(1); N.push_back(0); N.push_back(N.size() % 4096 == 2 ? 2 : 3); // <|e|><|s|> role
        } else {
            N.push_back((llama_token) (12 + rng() % 64)); // a two-char piece
        }
    }
    N.resize(n_prompt);
    const auto resplit = [&](llama_tokens & C, size_t at) {
        // replace one two-char token at `at` by its two one-char pieces (same bytes)
        while (at < C.size() && C[at] < 12) { at++; }
        if (at >= C.size()) { return; }
        const std::string & s2 = v.piece[C[at]];
        C[at] = one(s2[0]);
        C.insert(C.begin() + at + 1, one(s2[1]));
    };
    std::vector<server_tokens> cands;
    for (int k = 0; k < 10; k++) {
        const size_t len = n_prompt - (size_t) k * 10000 - 7;   // same conversation, earlier snapshots
        llama_tokens C(N.begin(), N.begin() + len);
        if (k % 2 == 0) {
            for (int j = 0; j < 8; j++) { resplit(C, len - 30000 + j * 3000); }
        }
        cands.emplace_back(C, false);
    }
    for (int k = 0; k < 50; k++) {
        llama_tokens C(n_prompt - 1000);
        for (auto & t : C) { t = (llama_token) (12 + rng() % 64); }
        cands.emplace_back(C, false);
    }
    const server_tokens NN(N, false);
    server_cache_matcher on;
    on.vocab  = &v;
    on.delims = &d;
    const auto pass = [&](const server_cache_matcher * m, size_t & sum_n, size_t & n_aligned) {
        const auto t0 = std::chrono::steady_clock::now();
        sum_n = n_aligned = 0;
        for (const auto & c : cands) {
            const auto r = server_cache_match_tokens(c, NN, m);
            sum_n += r.n_n;
            n_aligned += r.aligned;
        }
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };
    size_t s_off = 0, s_on = 0, a_off = 0, a_on = 0;
    double t_off = 1e9, t_on = 1e9;
    for (int rep = 0; rep < 3; rep++) {
        t_off = std::min(t_off, pass(nullptr, s_off, a_off));
        t_on  = std::min(t_on,  pass(&on, s_on, a_on));
    }
    fprintf(stderr, "perf 1M: |N| %zu, %zu candidates (10 same-conversation, 5 with re-splits; 50 unrelated): "
            "off %.1f ms, on %.1f ms (aligned %zu, coverage %zu -> %zu)\n", N.size(), cands.size(), t_off, t_on, a_on, s_off, s_on);
    CHECK(a_off == 0 && a_on == 5 && s_on > s_off);
    CHECK(t_on < 3.0 * t_off + 50.0); // the walk + window span check stay proportional to the re-segmented region
}

// ---- the three logged v75 incidents (design sec. 1 / 7.2) ----

static bool read_tok(const std::string & path, llama_tokens & out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        return false;
    }
    int32_t hdr[3];
    if (!f.read((char *) hdr, sizeof(hdr)) || hdr[2] <= 0) {
        return false;
    }
    out.resize(hdr[2]);
    return (bool) f.read((char *) out.data(), sizeof(llama_token) * out.size());
}

static int real_cases() {
    const char * e_gguf = getenv("CACHE_ALIGN_VOCAB_GGUF");
    const char * e_dir  = getenv("CACHE_ALIGN_TOK_DIR");
    const std::string gguf = e_gguf ? e_gguf : "/mnt/data/models/qwen3.8-flash-next-uncensored/Qwen3.8-Flash-Next-Uncensored.i1-Q4_K_M.gguf";
    const std::string dir  = e_dir ? e_dir : "/mnt/data/piagent-slots/prompt-cache/qwen38-flash-next-uncensored-brain-1m/ns-36557823e9dde84e/";
    const bool require = getenv("CACHE_ALIGN_REQUIRE_REAL") != nullptr;

    struct incident { const char * key; size_t reply_start, n_cache, id_lcp; };
    const incident cases[] = {
        { "ba543f058ab248da",  89623, 124316,  92653 },
        { "95ea69c1eb053e22", 234824, 257289, 238290 },
        { "a32a45b7e9f14c89", 306875, 336262, 310735 },
    };

    std::ifstream probe(gguf);
    if (!probe) {
        fprintf(stderr, "real cases: SKIPPED (no vocab GGUF %s)\n", gguf.c_str());
        return require ? 1 : 0;
    }

    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.vocab_only = true;
    llama_model * model = llama_model_load_from_file(gguf.c_str(), mp);
    if (model == nullptr) {
        fprintf(stderr, "real cases: cannot load the vocab of %s\n", gguf.c_str());
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const auto v = server_cache_align_vocab::from_llama(vocab);

    common_chat_msg_delimiters d;
    d.add(COMMON_CHAT_ROLE_ASSISTANT, "<|im_start|>assistant");
    d.add(COMMON_CHAT_ROLE_TOOL,      "<|im_start|>user\n<tool_response>");
    d.add(COMMON_CHAT_ROLE_TOOL,      "<|im_start|>tool_response");
    d.add(COMMON_CHAT_ROLE_USER,      "<|im_start|>user");
    d.add(COMMON_CHAT_ROLE_SYSTEM,    "<|im_start|>system");
    d.tokenize(vocab);
    server_cache_align_params pd;
    pd.delims = &d;

    int rc = 0;
    for (const auto & c : cases) {
        llama_tokens C;
        if (!read_tok(dir + c.key + ".tok", C)) {
            fprintf(stderr, "real case %s: SKIPPED (no .tok)\n", c.key);
            if (require) {
                rc = 1;
            }
            continue;
        }
        CHECK(C.size() == c.n_cache);
        // the client re-sends the reply as text: N = C up to the last structural token at/before the reply start,
        // then the canonical tokenization of the same bytes + the next turn (splice_sim.py)
        size_t s = c.reply_start;
        while (s > 0 && !v.is_structural(C[s])) {
            s--;
        }
        s++;
        const std::string tail = bytes_of(v, llama_tokens(C.begin() + s, C.end()));
        llama_tokens N(C.begin(), C.begin() + s);
        const auto can = common_tokenize(vocab, tail + "<|im_end|>\n<|im_start|>user\nnext turn", false, true);
        N.insert(N.end(), can.begin(), can.end());

        const auto r = server_cache_align(C, N, v, pd);
        const auto S = server_cache_align_splice(C, N, r);
        fprintf(stderr, "real case %s: |C| %zu |N| %zu id-lcp %zu (lost %zu) -> %s n_c %zu n_n %zu delta %lld spans %zu, "
                "dropped %zu, message spans %zu\n", c.key, C.size(), N.size(), r.n_lcp, C.size() - r.n_lcp,
                server_cache_align_status_str(r.status), r.n_c, r.n_n, (long long) r.delta(), r.n_spans,
                C.size() - r.n_c, d.split(S).spans.size());
        CHECK(r.n_lcp == c.id_lcp);           // the bug, reproduced
        CHECK(r.aligned());
        CHECK(r.n_c == C.size());             // 0 dropped
        CHECK(r.n_spans > 0);
        CHECK(bytes_of(v, S) == bytes_of(v, N));
        CHECK(llama_tokens(S.begin(), S.begin() + C.size()) == C);
        CHECK(spans_match(d, N, S, r));
    }

    llama_model_free(model);
    llama_backend_free();
    return rc;
}

// Earlier generated turns can render the same bytes under a different BPE
// segmentation. An incomplete tool result must prove the entire live prefix.
static void test_tool_prefix_alignment() {
    const auto v = toy_vocab();
    const auto d = toy_delims();
    task_params prev;
    prev.cache_align_active = prev.cache_align_from_text = true;
    prev.message_delimiters = d;
    constexpr size_t reply = 20688;
    llama_tokens C(639, X), N = C;
    for (int k = 0; k < 8; ++k) {
        C.push_back(BOX2);
        N.insert(N.end(), { BOX, BOX });
        for (auto * rows : { &C, &N }) {
            rows->insert(rows->end(), { IM_END, NL, IM_START, USER, NL, HELLO, IM_END, NL, IM_START, ASSISTANT });
        }
    }
    C.resize(20728, X);
    N.resize(C.size()+8, X);
    N.push_back(IM_END);
    N.resize(N.size()+6500, X);
    const auto align = [&](const llama_tokens & in, bool block = true, bool delta = true) {
        return server_tool_prefill::align_tool_prefix(C, in, reply, block, delta, &v, prev, d);
    };
    const auto good = align(N);
    const auto & m = good.match;
    CHECK(!good.reason && m.n_lcp == 639 && m.n_lcp < reply && m.aligned());
    CHECK(m.n_c == C.size() && m.n_n == C.size()+8 && m.n_tried == 0);
    const auto S = server_cache_align_splice(C, N, m);
    CHECK(spans_match(d, N, S, m) && bytes_of(v, N) == bytes_of(v, S));
    CHECK(std::equal(C.begin(), C.end(), S.begin()));
    CHECK(std::equal(N.begin()+m.n_n, N.end(), S.begin()+m.n_c));
    CHECK(align(N, false).reason && align(N, true, false).reason);
    CHECK(!align(S).reason && align(S).match.n_n == C.size());
    auto edit = N;
    edit[12] = WORLD;
    CHECK(align(edit).reason);
    edit = N;
    edit.erase(edit.begin()+641);
    edit.insert(edit.begin()+641, { LT, BAR, IM, UEND, BAR_GT });
    CHECK(bytes_of(v, edit) == bytes_of(v, N) && align(edit).reason);
    edit = N;
    edit.resize(C.size()+8+2*server_tool_prefill::pp);
    CHECK(align(edit).reason);
    prev.cache_align_from_text = false;
    CHECK(align(N).reason);
    prev.cache_align_from_text = true;
    prev.cache_align_active = false;
    CHECK(align(N).reason);
    prev.cache_align_active = true;
    prev.message_delimiters.delimiters[0].role = COMMON_CHAT_ROLE_USER;
    CHECK(align(N).reason);
    prev.message_delimiters = {};
    CHECK(align(N).reason);
    fprintf(stdout, "tool_prefix_align raw=%zu reply=%zu live=%zu input=%zu reason=%d\n",
            m.n_lcp, reply, m.n_c, m.n_n, good.reason);
}

static void test_slot_restore() {
    namespace sr = server_slot_restore;
    const json good = {{"filename","a.bin"}, {"expected_tokens",2}};
    CHECK(sr::expected(good) == 2);
    for (auto bad : json::array({0,-1,1.0,true,"2",2147483648ULL,UINT64_MAX,nullptr})) {
        auto body = good;
        body["expected_tokens"] = bad;
        CHECK(!sr::expected(body));
    }
    CHECK(!sr::expected(json{{"filename","a.bin"}}));
    auto extra = good;
    extra["action"] = "restore";
    CHECK(!sr::expected(extra));
    const auto accepts = [](llama_tokens head, size_t words, bool media = false) {
        std::istringstream f(std::string(reinterpret_cast<const char *>(head.data()), head.size()*sizeof(llama_token)));
        return sr::matches_count(f, words, 2, media);
    };
    CHECK(accepts({1,2}, 2) && !accepts({1,2}, 6));
    const llama_tokens header = {LLAMA_TOKEN_NULL, SERVER_TOKENS_STATE_VERSION, 2, 1, 2, 0};
    CHECK(accepts(header, 6) && !accepts(header, 2) && !accepts(header, 7));
    CHECK(accepts(header, 6, true) && !accepts(header, UINT32_MAX, true) && !accepts(header, 5, true));
    // Synthetic envelope only. The model deserializer still checks the chunk itself.
    llama_tokens media = {LLAMA_TOKEN_NULL, SERVER_TOKENS_STATE_VERSION, 2, LLAMA_TOKEN_NULL, 2, 1, 0, 3, 123};
    CHECK(accepts(media, 9, true) && !accepts(media, 9) && !accepts(media, 10, true));
    media[7] = 5;
    CHECK(!accepts(media, 9, true));
    media[5] = 3;
    CHECK(!accepts(media, 9, true));
    CHECK(!accepts({LLAMA_TOKEN_NULL,SERVER_TOKENS_STATE_VERSION,3}, 6, true));
    CHECK(!accepts({LLAMA_TOKEN_NULL,SERVER_TOKENS_STATE_VERSION}, 6, true));
    CHECK(!accepts({LLAMA_TOKEN_NULL,99,2}, 6));
    sr::refusal conflict;
    CHECK(conflict.is_stop() && !conflict.is_error());
    printf("restore_if_empty: typed count, packed text, media header, legacy and terminal rejection checked\n");
}

// No model, tensor layout or hardware assumption in the transaction contract.
static void test_memory_transaction() {
    using result = llama_memory_tx_result;
    struct fake final : llama_memory_append_backend {
        int state = 1, writes = 0;
        bool capture = true, throw_write = false, verify = true;
        bool capture_after() override { return capture && state == 2; }
        bool matches_before() override { return state == 1; }
        bool restore_verified(bool after) override {
            ++writes;
            state = after ? 2 : 1;
            if (after && throw_write) { throw 1; }
            return verify;
        }
        stats usage() const override { return {}; }
    };
    auto yes = [] { return true; };
    auto no = [] { return false; };
    auto unsupported = llama_memory_begin_append(nullptr, nullptr, 1, 2, true);
    CHECK(!unsupported && !unsupported.ready());
    CHECK(unsupported.prepare(yes, yes, yes) == result::rejected);
    CHECK(unsupported.adopt(yes, yes) == result::rejected);
    for (int mode = 0; mode <= 12; ++mode) {
        auto backend = std::make_unique<fake>();
        auto & mem = *backend;
        llama_memory_transaction tx(std::move(backend));
        mem.capture = mode != 5;
        mem.verify = mode != 6;
        const auto status = tx.prepare([&] {
            mem.state = 2;
            if (mode == 1) { throw 1; }
            return mode != 2;
        }, yes, [&] {
            if (mode == 3) { throw 1; }
            return mode != 4;
        });
        CHECK(mem.state == 1 && mem.writes == 1);
        CHECK(status == (mode == 0 || mode >= 7 ? result::prepared :
                         mode <= 2 || mode == 5 ? result::rejected : result::invalid));
        CHECK(tx.prepare(yes, yes, yes) == result::rejected);
        if (!tx.ready()) {
            CHECK(tx.adopt(yes, yes) == result::rejected && mem.writes == 1);
            continue;
        }
        if (mode == 7) { continue; } // discard a prepared trial, already restored
        if (mode == 8) { mem.state = 3; } // intervening mutation must survive
        mem.throw_write = mode == 9;
        auto owner = std::move(tx);
        CHECK(!tx.ready() && tx.adopt(yes, yes) == result::rejected);
        const auto applied = owner.adopt([&] {
            if (mode == 10) { throw 1; }
            return mode < 11;
        }, [&] { return mode != 12; });
        CHECK(applied == (!mode ? result::applied : mode == 12 ? result::invalid : result::rejected));
        CHECK(mem.state == (!mode ? 2 : mode == 8 ? 3 : 1));
        CHECK(owner.adopt(yes, no) == result::rejected);
        CHECK(mem.writes == (!mode ? 2 : mode == 8 ? 1 : 3));
    }
    printf("append transaction: unsupported, abort, mismatch, exceptions, invalid and single use checked\n");
}

static void test_tool_prefill() {
    namespace pf = server_tool_prefill;
    const auto text = [](int n) { return server_tokens(llama_tokens(n, HELLO), true); };
    constexpr int n = 4096;
    auto live = text(n);
    auto ext = text(n + 1029);
    CHECK(pf::extends(live, ext, 8192));
    CHECK(!pf::extends(live, text(n + 1028), 8192));
    CHECK(!pf::extends(live, ext, n + 1029));
    CHECK(!pf::extends(text(2048), ext, 8192));
    using mode = llama_gdn_save_mode;
    constexpr uint64_t mib = 1024u * 1024u;
    const llama_gdn_heap heaps[] = { { 620*mib, 1*mib, true }, { 620*mib, 500*mib, false } };
    const uint64_t avail = llama_gdn_heaps_free(heaps, 2, true);
    CHECK(llama_gdn_save_decision(avail, 108*mib, 512*mib, false) == mode::in_place);
    CHECK(llama_gdn_save_decision(avail, 108*mib, 512*mib, true) == mode::skip);
    CHECK(llama_gdn_save_decision(avail+mib, 108*mib, 512*mib, true) == mode::copy);
    CHECK(llama_gdn_save_decision(0, 108*mib, 512*mib, true) == mode::skip);

    pf::qwen_hint hint;
    hint.live = live.get_raw_tokens();
    hint.checkpoint.update_pos(n, n-1, n-1);
    hint.owner = std::string(32, 'b');
    hint.until = 110;
    server_task real(SERVER_TASK_TYPE_COMPLETION);
    real.id = 10;
    real.id_slot = 0;
    real.params.cache_prompt = true;
    real.params.cache_align_active = true;
    real.params.res_type = TASK_RESPONSE_TYPE_OAI_CHAT;
    real.params.tool_confirm = std::string(32, 'c');
    real.tokens = text(n + 128);
    CHECK(!hint.attach(real, 101));
    real.params.tool_confirm = hint.owner;
    CHECK(!hint.attach(real, 111));
    real.params.cache_prompt = false;
    CHECK(!hint.attach(real, 101));
    real.params.cache_prompt = true;
    real.id_slot = 1;
    CHECK(!hint.attach(real, 101));
    real.id_slot = 0;
    CHECK(hint.attach(real, 101));
    CHECK(!hint.attach(real, 101));
    CHECK(hint.matches(real, 105, n, n-1, n-1));
    CHECK(!hint.matches(real, 111, n, n-1, n-1));
    CHECK(!hint.matches(real, 105, n-1, n-1, n-1));
    CHECK(!hint.matches(real, 105, n, n-1, n));
    real.id++;
    CHECK(!hint.matches(real, 105, n, n-1, n-1));
    real.id--;
    real.tokens = text(n + 512);
    CHECK(hint.matches(real, 105, n, n-1, n-1));
    hint.live.back() = WORLD;
    CHECK(!hint.matches(real, 105, n, n-1, n-1));
    auto changed = ext.get_raw_tokens();
    changed[n-1] = WORLD;
    CHECK(!pf::extends(live, server_tokens(std::move(changed), true), 8192));
    CHECK(pf::ticket(std::string(32, 'd')) && !pf::ticket(std::string(33, 'd')) && !pf::ticket(""));
    CHECK(common_mtp_image::valid_shape(10240, 2048, 2048u*10240));
    CHECK(!common_mtp_image::valid_shape(10240, 2049, 2049u*10240));
    CHECK(!common_mtp_image::valid_shape(10240, 2048, 2048u*10240-1));
    CHECK(!common_mtp_image::valid_shape(1024, 2048, 2048u*1024));
    int checks = 0;
    const auto yes = [&] { ++checks; return true; };
    const auto no = [&] { ++checks; return false; };
    CHECK(pf::delta_capability(false, true, 256, yes, yes).is_null() && checks == 0);
    CHECK(pf::delta_capability(true, true, 0, yes, yes).is_null() && checks == 0);
    CHECK(pf::delta_capability(true, false, 256, yes, yes).is_null() && checks == 0);
    CHECK(pf::delta_capability(true, true, 256, no, yes).is_null() && checks == 1);
    CHECK(pf::delta_capability(true, true, 256, yes, no).is_null() && checks == 3);
    auto cap = pf::delta_capability(true, false, 0, yes, no);
    CHECK(checks == 4 && cap.size() == 5 && cap.at("version") == 1 && cap.at("mode") == "delta" &&
          cap.at("batch_rows") == 2048 && cap.at("max_prefix") == 520191 && cap.at("cancel") == false);
    cap["cancel"] = true;
    CHECK(pf::delta_capability(true, true, 256, yes, yes) == cap && checks == 6);
    // Use the route's actual serializer. No live model, server, or operator settings.
    server_chat_params chat = {};
    chat.tmpls = common_chat_templates_init(nullptr, "chatml");
    common_params params;
    params.n_parallel = 1;
    params.use_jinja = true;
    server_context_meta fixture {
        "fixture-build", cap, "unit-model", {}, {}, "/models/fixture.gguf", false, false, false, false,
        json{{"q38ToolPrefill", true}, {"q38ToolAdaptive", true}, {"q38ToolAdaptiveStats", true}},
        1048576, LLAMA_POOLING_TYPE_NONE,
        chat, json{{"supports_tools", true}, {"supports_tool_calls", true}},
        "", "", 0, 0, 0, 0, 0, 0, {}, LLAMA_VOCAB_TYPE_NONE, 0, 1048576, 0, 0, 0, "fixture",
        false, "", "draft-mtp", 5,
    };
    const auto bytes = fixture.to_props(params, false).dump();
    const auto parsed = json::parse(bytes);
    CHECK(parsed.at("tool_prefill") == cap && parsed.at("total_slots") == 1);
    CHECK(!fixture.to_props(params, true).contains("tool_prefill"));
    CHECK(!parsed.contains("slot_restore_if_empty"));
    params.endpoint_slots = true;
    params.slot_save_path = "/slots/";
    CHECK(fixture.to_props(params, false).at("slot_restore_if_empty").at("version") == 1);
    CHECK(!fixture.to_props(params, true).contains("slot_restore_if_empty"));
    params.endpoint_slots = false;
    CHECK(!fixture.to_props(params, false).contains("slot_restore_if_empty"));
    fixture.tool_prefill = nullptr;
    CHECK(!fixture.to_props(params, false).contains("tool_prefill"));
    printf("tool_prefill_props=%s\n", bytes.c_str());

    CHECK(pf::qwen_range(520191, 4097, true) && !pf::qwen_range(520192, 4097, true));
    CHECK(!llama_memory_supports_delta(nullptr, nullptr) && !llama_submit_guard_supported(nullptr, 256));
    CHECK(!common_mtp_image::supported(nullptr));
    CHECK(pf::qwen_range(6144, 4097) && pf::qwen_range(3013, 4636));
    CHECK(!pf::qwen_range(6145, 4608) && !pf::qwen_range(3013, 4096));
    CHECK(!pf::qwen_range(0, 4608) && !pf::qwen_range(257, 32769));
    CHECK(!pf::qwen_range(1, 4096, true) && !pf::qwen_range(1, 32769, true));
    CHECK(pf::qwen_range(524288 - 4608, 4608, true) && !pf::qwen_range(524288 - 4607, 4608, true));
    CHECK(!llama_q38_tool::growth(0, 8192, 8192) && !llama_q38_tool::growth(8193, 8192, 16384));
    CHECK(!llama_q38_tool::growth(8191, 8192, 8192) && !llama_q38_tool::growth(8191, 8192, 24576));
    CHECK(!llama_q38_tool::growth(8192, 8191, 16384) && llama_q38_tool::growth(8192, 16384, 16384));
    for (int h : { 6144,6145,8191,8192,8193,32768,63487,63488,63489,65535,65536,65537,67647,131072,262144 }) {
        CHECK(pf::qwen_range(h, 4608, true));
        CHECK(llama_q38_tool::route_qsa(h) == (h + 2048 >= 65536));
        llama_sparse_kv pages;
        pages.row_bytes = 544;
        pages.resize = [](ggml_backend_buffer_t, size_t size) { return size > 0 && size % (544 * 8192) == 0; };
        pages.check = pages.resize;
        constexpr uint32_t max_cells = 1048576;
        CHECK(pages.ensure(h, max_cells, 256));
        const uint32_t old = pages.committed;
        CHECK(pages.admit(h + pf::pp, max_cells, 256) && pages.committed == old);
        CHECK(pages.ensure(h + pf::pp, max_cells, 256));
        const uint32_t grown = pages.committed;
        CHECK(llama_q38_tool::growth(h, old, grown));
        CHECK(pages.ensure(h, max_cells, 256) && pages.committed == grown); // normal hysteresis
        CHECK(pages.undo_growth(old, h, max_cells) && pages.committed == old);
        CHECK(pages.ensure(h + pf::pp, max_cells, 256) && pages.committed == grown);
        auto resize = pages.resize;
        pages.resize = [](ggml_backend_buffer_t, size_t) { return false; };
        CHECK(pages.undo_growth(old, h, max_cells) == (old == grown));
        CHECK(pages.committed == grown && !pages.undo_growth(old, old + 1, max_cells));
        pages.resize = resize;
        CHECK(pages.undo_growth(old, h, max_cells) && pages.committed == old);
    }
    auto prefix = live.get_raw_tokens();
    hint.live.clear();
    hint.previous = 77;
    hint.generation = 101;
    CHECK(hint.matches(real, 105, n, n-1, n-1, &prefix, 101, 77));
    CHECK(!hint.matches(real, 105, n, n-1, n-1, &prefix, 102, 77));
    CHECK(!hint.matches(real, 105, n, n-1, n-1, &prefix, 101, 78));
    prefix[100] = WORLD;
    CHECK(!hint.matches(real, 105, n, n-1, n-1, &prefix, 101, 77));
    prefix[100] = HELLO;
    hint.cancelled = std::make_shared<std::atomic_bool>(true);
    CHECK(!hint.matches(real, 105, n, n-1, n-1, &prefix, 101, 77));
    hint.request = -1;
    CHECK(!hint.attach(real, 101));
    printf("Q38 delta: generation, ownership, cancellation, page rollback and QSA depth checked\n");
    pf::qwen_block q;
    q.ids.assign(pf::pp, HELLO);
    auto b = llama_batch_init(pf::pp, 0, 1);
    b.n_tokens = pf::pp;
    for (int i = 0; i < pf::pp; ++i) {
        b.token[i] = HELLO;
        b.pos[i] = 3013 + i;
        b.n_seq_id[i] = 1;
        b.seq_id[i][0] = 0;
        b.logits[i] = 0;
    }
    CHECK(q.same_rows(3013, b));
    b.token[12] = WORLD;
    CHECK(!q.same_rows(3013, b));
    b.token[12] = HELLO;
    b.pos[pf::pp-1]--;
    CHECK(!q.same_rows(3013, b));
    b.pos[pf::pp-1]++;
    b.seq_id[100][0] = 1;
    CHECK(!q.same_rows(3013, b));
    b.seq_id[100][0] = 0;
    b.logits[0] = 1;
    CHECK(!q.same_rows(3013, b));
    b.logits[0] = 0;
    b.n_tokens--;
    CHECK(!q.same_rows(3013, b));
    llama_batch_free(b);
    test_memory_transaction();
    printf("Q38 trial: bounds, carry shape, full native rows, cancellation, exceptions and rollback checked\n");
    auto messages = json::parse(R"([{"role":"user","content":"task"},{"role":"assistant","tool_calls":[{"id":"a"},{"id":"b"}]},{"role":"tool","tool_call_id":"a","content":"first"}])");
    CHECK(pf::tool_prefix(messages));
    messages[1]["tool_calls"][1]["id"] = "a";
    CHECK(!pf::tool_prefix(messages));
    messages[1]["tool_calls"][1]["id"] = "";
    CHECK(!pf::tool_prefix(messages));
    messages[1]["tool_calls"][1]["id"] = 2;
    CHECK(!pf::tool_prefix(messages));
    messages[1]["tool_calls"][1]["id"] = "b";
    CHECK(pf::tool_prefix(messages));
    messages[2]["tool_call_id"] = "b";
    CHECK(!pf::tool_prefix(messages));
    messages[2]["tool_call_id"] = "a";
    messages[0]["content"] = json::parse(R"([{"type":"image_url"}])");
    CHECK(!pf::tool_prefix(messages));
    messages[0]["content"] = "task";
    messages.push_back(json::parse(R"({"role":"tool","tool_call_id":"b","content":"last"})"));
    CHECK(!pf::tool_prefix(messages));
}

static void test_ckpt_buffer() {
    const auto victim = []() {
        common_prompt_checkpoint c = {};
        c.id_task = 7;
        c.update_pos(101, 100, 100);
        c.data_tgt.resize(257, 0xab);
        c.data_spec = { 7, 8 };
        c.flags_tgt = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
        return c;
    };
    for (int kind = 0; kind < 6; ++kind) {
        server_ckpt_buffer spare;
        auto old = victim();
        if (kind == 0) { old.id_task = SERVER_SLOT_FILE_CKPT_ID_TASK; }
        if (kind == 1) { old.foreign_unverified = true; }
        if (kind == 2) { old.flags_tgt |= LLAMA_STATE_SEQ_FLAGS_ON_DEVICE; }
        if (kind == 3) { old.flags_tgt = 0; }
        if (kind == 4) { old.data_dft.push_back(9); }
        if (kind == 5) { old.flags_dft = LLAMA_STATE_SEQ_FLAGS_ON_DEVICE; }
        spare.take_discarded(old);
        CHECK(spare.bytes.empty() && old.data_tgt.size() == 257);
    }
    const auto carry = [](std::vector<uint8_t> & v) { v = { 77, 88 }; return true; };
    const auto write = [](uint8_t * p, size_t n) {
        for (size_t i = 0; i < n; ++i) { p[i] = (uint8_t) (1 + i); }
        return n;
    };
    for (size_t n : { 256, 257, 258 }) {
        auto old = victim();
        const auto published = old;
        const auto * address = old.data_tgt.data();
        server_ckpt_buffer spare;
        spare.take_discarded(old);
        auto second = victim();
        spare.take_discarded(second);
        CHECK(old.data_tgt.empty() && spare.bytes.data() == address && !second.data_tgt.empty());
        CHECK(spare.prepare(n) == (n == 257));
        common_prompt_checkpoint got = {};
        got.id_task = 9;
        got.update_pos(201, 200, 200);
        CHECK(spare.capture(got, write, carry));
        std::vector<uint8_t> fresh(n);
        write(fresh.data(), n);
        CHECK(got.data_tgt == fresh && (n != 257 || got.data_tgt.data() == address));
        CHECK(published.data_tgt == victim().data_tgt && old.data_spec == victim().data_spec);
        CHECK(got.flags_tgt == LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY && got.id_task == 9 && got.n_tokens == 201);
        CHECK(got.data_spec == std::vector<uint8_t>({77, 88}) && !got.flags_dft && got.data_dft.empty());
    }
    for (int kind = 0; kind < 4; ++kind) {
        server_ckpt_buffer spare;
        auto old = victim();
        spare.take_discarded(old);
        spare.prepare(kind ? 257 : 0);
        common_prompt_checkpoint out = {};
        bool called = false;
        CHECK(!spare.capture(out, [&](uint8_t * p, size_t n) {
            called = true;
            return write(p, kind == 1 ? n-1 : n);
        }, [&](std::vector<uint8_t> & v) { if (kind == 2) { v.push_back(1); } return kind != 2; }));
        CHECK(called == (kind != 0) && !out.flags_tgt && out.data_tgt.empty() && out.data_spec.empty());
    }
    printf("checkpoint buffer: ownership, full host write, carry, flags, failed writes checked\n");
}

// Synthetic command buffers, no device, model or inference. A stop after a
// completed submission must drain it before the next graph reuses the backend.
static void test_submit_guard() {
    vk_submit_guard endpoint;
    bool cancel = false;
    ggml_backend_submit_guard g = {};
    g.should_abort = [](void * data) { return *static_cast<bool *>(data); };
    g.user_data = &cancel;
    CHECK(!endpoint.set(&g, true)); // zero cadence
    g.node_interval = 6;
    auto other = g;
    int sum = 0, pending = 0, waits = 0, drained = 0;
    const auto compute = [&](bool cancel_on_wait) {
        int remaining = 15;
        for (int n : {3, 4, 1, 7}) {
            pending += n;
            remaining -= n;
            if (endpoint.stop(n, remaining, [&] {
                    ++waits;
                    sum += pending;
                    pending = 0;
                    cancel = cancel_on_wait;
                }, [&] {
                    ++drained;
                    sum += pending;
                    pending = 0;
                })) {
                return GGML_STATUS_ABORTED;
            }
        }
        sum += pending;
        pending = 0;
        return GGML_STATUS_SUCCESS;
    };
    CHECK(endpoint.set(&g, true) && !endpoint.set(&other, true) && !endpoint.set(&other, false));
    std::thread alien([&] {
        CHECK(!endpoint.set(&g, false));
        CHECK(!endpoint.stop(3, 12, [] { CHECK(false); }, [] { CHECK(false); }));
    });
    alien.join();
    CHECK(compute(true) == GGML_STATUS_ABORTED);
    CHECK(sum == 7 && drained == 1 && !pending && g.remaining == 8 && g.submits == 2 && g.waits == 1);
    CHECK(endpoint.set(&g, false));
    sum = 0;
    CHECK(compute(true) == GGML_STATUS_SUCCESS && sum == 15 && waits == 1 && drained == 1);
    CHECK(endpoint.set(&other, true));
    CHECK(compute(false) == GGML_STATUS_ABORTED && !pending && drained == 2 && other.remaining == 12);
    CHECK(endpoint.set(&other, false));
    cancel = false;
    sum = 0;
    auto ok = other;
    CHECK(endpoint.set(&ok, true));
    CHECK(compute(false) == GGML_STATUS_SUCCESS && sum == 15 && !pending && drained == 2);
    CHECK(endpoint.set(&ok, false));
    auto fail = other;
    fail.should_abort = [](void *) -> bool { throw 1; };
    CHECK(endpoint.set(&fail, true));
    CHECK(compute(false) == GGML_STATUS_ABORTED && !pending && drained == 3);
    CHECK(endpoint.set(&fail, false));
    printf("submit guard: pacing, drain, ownership, callback failure and next graph checked\n");
}

int main() {
    test_submit_guard();
    test_ckpt_buffer();
    test_tool_prefix_alignment();
    test_slot_restore();
    test_tool_prefill();
    test_swa_append();
    synthetic();
    coordinates();
    media();
    perf_1m();
    const int rc = real_cases();
    if (n_fail > 0 || rc != 0) {
        fprintf(stderr, "test-cache-align: %d check(s) failed, real rc %d\n", n_fail, rc);
        return 1;
    }
    fprintf(stderr, "test-cache-align: OK\n");
    return 0;
}
