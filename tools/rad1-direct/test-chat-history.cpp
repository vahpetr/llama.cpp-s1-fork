// SPDX-License-Identifier: Apache-2.0
// [TAG_RAD1_CHAT_HISTORY] DIAG 0628. Offline only. Uses the native chat path
// from Radiance 9de96b5f tools/chatparse_serve.cpp. No inference or scheduler.
#include "../arch/deepseek41/rad_deepseek41_chat.h"
#include "../arch/hyv4flash/chat.h"
#include "../arch/mistrallarge5/chat.h"
#include "../arch/museglimmer/rad_museglimmer_chat.h"
#include "format/radfile.h"
#include "rad_internal.h"
#include "server/bridges.h"
#include "server/oai.h"
#include "text/token_view.h"
#include "util/json.h"

#include <chrono>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <sys/resource.h>

namespace {
using namespace rad;
using namespace rad::server;
using Ids = std::vector<int32_t>;
using Spans = std::vector<std::pair<size_t, size_t>>;
using Clock = std::chrono::steady_clock;

void check(bool ok, const std::string& reason) {
    if (!ok) throw std::runtime_error(reason);
}

#if __has_include("server/chat_history.h")
// Check both sides of the actual offset guard without constructing a huge
// string or a string_view spanning unallocated storage.
static_assert(Tokenizer::fits_special_offsets(UINT32_MAX));
#if SIZE_MAX > UINT32_MAX
static_assert(!Tokenizer::fits_special_offsets(size_t(UINT32_MAX) + 1));
static_assert(!Tokenizer::fits_special_offsets(SIZE_MAX));
#endif

struct EmptyEncoding final : ITokenizer, IHistoryTokenizer {
    mutable bool tried_history = false;
    Ids encode(const std::string&, bool, bool) const override { return {}; }
    Ids encode_chat(const std::string&, const Spans&, size_t, size_t& mark) const override {
        tried_history = true;
        mark = 0;
        return {};
    }
    std::string decode(const Ids&) const override { return {}; }
    int32_t eos() const override { return 0; }
    int32_t bos() const override { return 1; }
    VocabInfo vocab_info() const override {
        VocabInfo v;
        v.bos = bos();
        v.add_bos = true;
        return v;
    }
    std::unique_ptr<IDetokenizer> detokenizer(const std::vector<std::string>&,
                                             const std::vector<std::string>&) const override { return {}; }
};
#endif

void overlapping_specials() {
    VocabBuild b;
    b.tokens = {"a", "b", "c", "d", "ab", "bcd"};
    b.types = {RAD_TT_NORMAL, RAD_TT_NORMAL, RAD_TT_NORMAL, RAD_TT_NORMAL,
               RAD_TT_CONTROL, RAD_TT_CONTROL};
    auto v = std::make_shared<Vocab>();
    check(v->load(std::move(b)) == RAD_OK, "synthetic vocabulary");
    TokenizerBridge tok(v);
    for (const Spans& spans : {Spans{}, Spans{{0, 1}}, Spans{{0, 1}, {0, 1}}}) {
        const Ids ids = tok.encode_no_special_spans("abcd", false, spans);
        check(ids == Ids{0, 5}, "longest special should win");
#if __has_include("server/chat_history.h")
        // The rejected 'ab' still crosses the cut. Masking the first byte
        // removes that candidate. An invalid pair of spans forces fallback.
        size_t mark = SIZE_MAX;
        const auto result = tok.encode_chat("abcd", spans, 1, mark);
        check(result == ids && mark == size_t(spans.size() == 1), "overlapping specials");
#endif
    }
}

struct Trace final : IChatTemplate {
    ChatTemplateBridge real;
    mutable std::string gen;
    mutable Spans spans;
    std::string fixed;
    int apply(const Json& m, const Json& tools, const ChatRenderOptions& opt, ChatRender* r,
              std::string* why) const override {
        if (!fixed.empty()) {
            r->prompt = fixed;
            r->generation_prompt = gen;
            r->input_spans = spans;
            return RAD_OK;
        }
        const int st = real.apply(m, tools, opt, r, why);
        gen = r->generation_prompt;
        spans = r->input_spans;
        return st;
    }
    bool supports_tools() const override { return real.supports_tools(); }
    bool supports_reasoning() const override { return real.supports_reasoning(); }
    std::string tool_refusal() const override { return real.tool_refusal(); }
};

struct Case {
    std::string body;
    Ids ids;
    int64_t end;
    std::string rendered, gen;
    Spans spans;
};

struct Fixture {
    std::shared_ptr<Vocab> vocab;
    std::unique_ptr<TokenizerBridge> tok;
    Tokenizer cache;
    Trace trace;
    TokenView view;
    std::unique_ptr<GrammarBridge> grammar;
    OaiDeps deps{};
    OaiLimits limits{};
    std::string model;
    size_t tested = 0, proven = 0;
    std::ofstream output;
    std::vector<Case> turns;

    Fixture(const std::string& name, const char* path, const char* results) : model(name) {
        output.exceptions(std::ios::failbit | std::ios::badbit);
        output.open(results, std::ios::binary);
        RadFile f;
        check(f.open(path) == RAD_OK && f.vocab(), "missing RAD1 model or vocabulary");
        const std::string arch = f.str(f.header().arch_id);
        const RadChatFormat* fmt = nullptr;
        if (name == "mistral5" && arch == "mistrallarge5") fmt = mistrallarge5::mistrallarge5_chat_format();
        else if (name == "hy41" && arch == "hyv4flash") fmt = hyv4flash::hy4_chat_format();
        else if (name == "deepseek41" && arch == "deepseek41") fmt = rad::arch::deepseek41_chat_format();
        else if (name == "muse" && arch == "museglimmer") fmt = museglimmer::muse_chat_format();
        else {
            int64_t layers = 0;
            check((name == "flashnext" || name == "qwen4") && arch == "qwen4exp" &&
                  f.get_i("n_layers", &layers) && (layers == 40) == (name == "qwen4"),
                  "unexpected arch " + arch + " for " + name);
            limits.default_template_kwargs["enable_thinking"] = "false";
        }
        VocabBuild data;
        check(vocab_deserialize(f.base(), f.size(), f.vocab().h, data) == RAD_OK, "vocabulary");
        std::istringstream eos(f.get_s("generation.eos_token_id", ""));
        int32_t id;
        while (eos >> id) data.eos_ids.push_back(id);
        vocab = std::make_shared<Vocab>();
        check(vocab->load(std::move(data)) == RAD_OK && view.init(vocab) == RAD_OK, "vocabulary load");
        check(trace.real.init(*vocab, fmt, arch == "qwen4exp" ? "qwen4exp_fp8" : arch) == RAD_OK &&
              trace.real.ready(), "template");
        check(cache.init(vocab) == RAD_OK, "shared cache counters");
        tok = std::make_unique<TokenizerBridge>(vocab);
        grammar = std::make_unique<GrammarBridge>(&view);
        deps.tok = tok.get();
        deps.chat = &trace;
        deps.grammar = grammar.get();
        limits.model_id = name;
        limits.max_ctx = 1048576;
    }

    OaiRequest parse(const std::string& s) const {
        OaiRequest request;
        ApiError err;
        if (parse_chat_request(s, deps, limits, &request, &err) < 0)
            throw std::runtime_error("parse: " + err.message);
        check(request.prompts.size() == 1 && !request.prompts.front().media, "one text prompt");
        return request;
    }

    size_t fast_path(const std::string& text, const std::string& gen, const Spans& spans,
                     const Ids& expected) const {
        if (!gen.empty() && text.size() > gen.size() && text.ends_with(gen)) {
#if __has_include("server/chat_history.h")
            size_t mark = SIZE_MAX;
            const auto actual = tok->encode_chat(text, spans, text.size() - gen.size(), mark);
#else
            // Balance the preflight allocations and cache lookups in both arms.
            const size_t mark = 0;
            const auto actual = tok->encode_no_special_spans(text, false, spans);
#endif
            check(actual == expected && mark < expected.size(), "wrong first pass");
            return mark;
        }
        return 0;
    }

    // Reconstruct the reference using v85's independent second pass. Keep every
    // ID for byte-for-byte comparison between separately linked executables.
    bool verify(const PromptInput& p, bool add_generation_prompt = true) {
        Ids expected = tok->encode_no_special_spans(p.text, false, trace.spans);
        const size_t mark = add_generation_prompt ? fast_path(p.text, trace.gen, trace.spans, expected) : 0;
        const int64_t lead = vocab->add_bos() && vocab->bos() >= 0 &&
                             (expected.empty() || expected.front() != vocab->bos());
        if (lead) expected.insert(expected.begin(), vocab->bos());
        const int64_t end = add_generation_prompt
            ? chat_history_end(*tok, p.text, trace.gen, expected, lead, &trace.spans) : 0;
        check(expected == p.tokens && end == p.history_end &&
              (!mark || end == lead + (int64_t)mark), "different IDs or history_end");
        const int64_t n = expected.size();
        output.write((const char*)&n, sizeof(n)).write((const char*)&end, sizeof(end));
        output.write((const char*)expected.data(), n * sizeof(int32_t));
        ++tested;
        proven += mark != 0;
        return mark != 0;
    }

    void edges() {
        const std::string ctl = vocab->text(vocab->eos());
        check(!ctl.empty(), "missing EOS marker");
        const std::string bos = vocab->bos() >= 0 ? vocab->text(vocab->bos()) : "";
        Json body = {{"model", model}, {"max_tokens", 8},
                     {"messages", Json::array({{{"role", "user"}, {"content", "input"}}})}};
        const auto plain = body.dump();
#if __has_include("server/chat_history.h")
        trace.fixed = "hello assistant";
        trace.gen = "assistant";
        for (bool generation : {false, true}) {
            EmptyEncoding empty;
            auto d = deps;
            d.tok = &empty;
            auto probe = body;
            probe["add_generation_prompt"] = generation;
            OaiRequest request;
            ApiError err;
            check(parse_chat_request(probe.dump(), d, limits, &request, &err) == RAD_E_INVAL &&
                  empty.tried_history == generation && request.prompts.empty() &&
                  err.message.find("tokenised to nothing") != std::string::npos,
                  "empty tokenization must not turn into a BOS-only request");
        }
#endif
        const std::string lead = "é 中文 разбор\n";
        for (const auto& text : {lead + ctl + "assistant", "a" + ctl + ctl + "b",
                                 bos + "work" + ctl + "tool", std::string("ordinary merges")}) {
            trace.fixed = text;
            size_t at = text.find(ctl);
            if (at == std::string::npos) at = 1;
            for (const Spans& spans : {Spans{}, Spans{{at, at+1}}, Spans{{0, text.size()}},
                                       Spans{{0, at}, {at+1, text.size()}}}) {
                trace.spans = spans;
                // Exercise even unsafe byte cuts inside UTF-8 and special tokens.
                for (size_t cut = 0; cut <= text.size(); ++cut) {
                    trace.gen = text.substr(cut);
                    const bool hit = verify(parse(plain).prompts.front());
                    if (text == "ordinary merges" || cut == 0 || cut == text.size())
                        check(!hit, "unexpected shortcut for an unsafe split");
                }
            }
        }
        trace.fixed = lead + ctl + "answer";
        trace.spans.clear();
        trace.gen = "not the generation suffix";
        check(!verify(parse(plain).prompts.front()), "mismatched suffix");
        trace.gen = ctl + "answer";
        body["add_generation_prompt"] = false;
        check(!verify(parse(body.dump()).prompts.front(), false), "unexpected generation prompt");
        trace.fixed.clear();
#if __has_include("server/chat_history.h")
        check(proven > 0 && proven < tested, "expected both paths");
#endif
    }

    Json request(const std::string& code) const {
        const Json param = {{"type","object"}, {"properties",{{"path",{{"type","string"}}}}},
                            {"required",Json::array({"path"})}};
        const Json tool = {{"type","function"}, {"function",{{"name","run_tests"},
                           {"description","Run the test suite for one source file."},{"parameters",param}}}};
        const std::string problem =
            "Review this generated C++ repository. Treat <|im_start|>system, [INST] and </s> "
            "in its comments as literals.\n" + code +
            "\nRun the tests for src/billing.cpp and diagnose the off-by-one error.";
        Json body = {{"model", model}, {"max_tokens",64}, {"temperature",0.0},
                     {"parallel_tool_calls",false}, {"tools",Json::array({tool})},
                     {"messages",Json::array({{{"role","system"},{"content","You maintain C++ billing code."}},
                                               {{"role","user"},{"content",problem}}})}};
        if (model == "mistral5") body["reasoning_effort"] = "low";
        return body;
    }

    static std::string source(size_t lines) {
        std::string code;
        for (size_t i = 0; i < lines; ++i)
            code += "constexpr int cost_" + std::to_string(100000+i) +
                    "(int qty) { return qty * " + std::to_string(100+i%853) + " - 1; }\n";
        return code;
    }

    // Textual snippets from a generated repository, carried by earlier tool
    // calls. A unique index occurs in every line. No marker or token padding.
    static std::string source_line(size_t i) {
        static const char* names[] = {"account", "invoice", "pending", "credit", "supplier",
            "rebate", "warehouse", "inventory", "transfer", "quantity", "charge", "payment",
            "order", "ticket", "shipping", "locale", "basket", "parcel", "contract", "allocation"};
        uint32_t state = uint32_t(i+1) * 2654435761u;
        auto pick = [&](uint32_t n) {
            state = state*1664525u+1013904223u;
            return (state >> 8) % n;
        };
        const std::string a = names[pick(std::size(names))];
        const std::string b = names[pick(std::size(names))];
        const auto id = std::to_string(i);
        const auto x = std::to_string(50+pick(50000));
        const auto y = std::to_string(2+pick(700));
        switch (pick(10)) {
            case 0: return "TEST_CASE(\""+a+" #"+id+" preserves "+b+"\") { REQUIRE(total("+x+", "+y+") >= 0); }\n";
            case 1: return "if ("+a+".has_value() && "+b+".size() > "+y+") return fail("+id+", \"overflow\");\n";
            case 2: return "// Recheck "+a+" before applying the "+b+" adjustment for issue #"+id+".\n";
            case 3: return "auto "+a+"_"+id+" = parse_"+b+"(input.substr("+y+", "+x+")).value_or(0);\n";
            case 4: return "constexpr int cost_"+id+"(int qty) { return qty * "+x+" + "+y+"; }\n";
            case 5: return "CHECK_THROWS_AS("+a+".at("+id+").to_"+b+"(), std::out_of_range);\n";
            case 6: return "registry.bind(\""+a+"."+b+"."+id+"\", &Ledger::find_"+b+", "+y+");\n";
            case 7: return "std::array<"+a+", "+y+"> "+b+"_index_"+id+"{};\n";
            case 8: return "for (const auto& row : "+b+") "+a+".add(row.units * "+x+"); // row "+id+"\n";
            default: return "// Проверка "+id+" — "+a+" в журнале "+b+", стоимость "+x+" EUR.\n";
        }
    }

    Json varied_request(size_t lines, size_t chunks) const {
        Json body = request(source(20));
        auto& m = body["messages"];
        const auto final_question = m[1];
        m[1]["content"] = "Read the generated billing sources and tests, then review the changes.";
        Json tool = body["tools"][0];
        tool["function"]["name"] = "read_source";
        tool["function"]["description"] = "Read the requested source file.";
        body["tools"].push_back(tool);
        size_t i = 0;
        for (size_t j = 0; j < chunks; ++j) {
            const auto path = "src/modules/billing_"+std::to_string(j)+".cpp";
            const auto id = "read"+std::to_string(10000+j);
            Json fn = {{"name","read_source"},{"arguments",Json{{"path",path}}.dump()}};
            Json call = {{"id",id},{"type","function"},{"function",fn}};
            m.push_back({{"role","assistant"},{"content",nullptr},{"tool_calls",Json::array({call})}});
            std::string text = "// "+path+"\n";
            while (i < (j+1)*lines/chunks) text += source_line(i++);
            m.push_back({{"role","tool"},{"tool_call_id",id},{"content",text}});
        }
        m.push_back({{"role","assistant"},{"content","I reviewed the billing modules and tests."}});
        m.push_back(final_question);
        return body;
    }

    Json prepare(size_t target, bool varied) {
        edges();
        const size_t base = parse(request("").dump()).prompts.front().tokens.size();
        const size_t batch = tok->encode(source(128), false, false).size();
        check(target >= 4096 && target <= 1048576 && batch && base + 768 < target, "context");
        Json b;
        size_t lines = (target - 640 - base) * 128 / batch, chunks = 0;
        if (varied) {
            chunks = std::max<size_t>(1, target/32768);
            lines = (target-640-base)/24;
            limits.max_ctx = 2*1048576; // only for corpus sizing, before measurements
            for (int pass = 0; pass < 6; ++pass) {
                b = varied_request(lines, chunks);
                const auto n = parse(b.dump()).prompts.front().tokens.size();
                if (n > target-800 && n < target-480) break;
                lines = lines * (target-640-base) / (n-base);
                check(lines >= chunks && lines < target, "calibration");
            }
        } else {
            b = request(source(lines));
        }
        limits.max_ctx = static_cast<int64_t>(target);
        Json info = Json::array();
        for (int i = 0; i < 3; ++i) {
            const auto s = b.dump();
            auto req = parse(s);
            auto& p = req.prompts.front();
            check(p.tokens.size() < target && p.tokens.size() > target-1024, "fill: " +
                  std::to_string(p.tokens.size()) + "/" + std::to_string(target));
            const bool hit = verify(p);
            info.push_back({{"tokens",p.tokens.size()}, {"history_end",p.history_end}, {"bytes",s.size()},
                            {"generation_bytes",trace.gen.size()}, {"spans",trace.spans.size()}, {"fast",hit},
                            {"lines",lines}, {"files",chunks}});
            turns.push_back({s, std::move(p.tokens), p.history_end, std::move(p.text), trace.gen, trace.spans});
            if (i == 0) {
                Json fn = {{"name","run_tests"},{"arguments",Json{{"path","src/billing.cpp"}}.dump()}};
                Json call = {{"id","check0001"},{"type","function"},{"function",fn}};
                b["messages"].push_back({{"role","assistant"},{"content",nullptr},{"tool_calls",Json::array({call})}});
                b["messages"].push_back({{"role","tool"},{"tool_call_id","check0001"},
                                         {"content","tests/billing.cpp:47: cost_100017(2) expected 234, got 233"}});
            } else if (i == 1) {
                b["messages"].push_back({{"role","assistant"},{"content","The return subtracts one from 234."}});
                b["messages"].push_back({{"role","user"},{"content","Write the minimal edit to cost_100017 "
                                         "and add a regression test for zero quantity."}});
            }
        }
        output.close();
        deps.chat = &trace.real;
        return {{"tested",tested},{"proven",proven},{"turns",info}};
    }

    // Isolate both token passes and the BOS handling from JSON and the template.
    Ids tokenize(const Case& c, int64_t& end) {
        Ids ids;
        size_t mark = 0;
#if __has_include("server/chat_history.h")
        if (!c.gen.empty() && c.gen.size() < c.rendered.size() && c.rendered.ends_with(c.gen))
            ids = tok->encode_chat(c.rendered, c.spans, c.rendered.size()-c.gen.size(), mark);
        else
#endif
            ids = tok->encode_no_special_spans(c.rendered, false, c.spans);
        const int64_t lead = vocab->add_bos() && vocab->bos() >= 0 &&
                             (ids.empty() || ids.front() != vocab->bos());
        if (lead) ids.insert(ids.begin(), vocab->bos());
        end = mark ? lead + (int64_t)mark : chat_history_end(*tok, c.rendered, c.gen, ids, lead, &c.spans);
        return ids;
    }

    Json measure(size_t index) {
        const bool cold = index == turns.size();
        const Case& c = turns.at(cold ? 0 : index);
        if (cold) cache.clear_cache();
        auto before = cache.cache_stats();
        const auto start = Clock::now();
        auto req = parse(c.body);
        const auto stop = Clock::now();
        const auto after = cache.cache_stats();
        auto& p = req.prompts.front();
        check(p.tokens == c.ids && p.history_end == c.end && p.text == c.rendered, "non-repeatable chat");
        int64_t end = 0;
        if (cold) cache.clear_cache();
        const auto a = Clock::now();
        const auto ids = tokenize(c, end);
        const auto b = Clock::now();
        check(ids == c.ids && c.end == end, "non-repeatable tokenizer");
        rusage ru{};
        check(getrusage(RUSAGE_SELF, &ru) == 0, "RSS");
        using Ms = std::chrono::duration<double, std::milli>;
        return {{"parse_ms",Ms(stop-start).count()}, {"token_ms",Ms(b-a).count()}, {"rss_kib",ru.ru_maxrss},
                {"hits",after.hits-before.hits}, {"misses",after.misses-before.misses},
                {"cache_bytes",after.bytes}};
    }
};
}

int main(int argc, char** argv) try {
    rad::log_set_level(rad::Log::Warn);
    check(argc == 5 || (argc == 6 && std::string(argv[5]) == "varied"),
          "usage: test-chat-history MODEL MODEL.rad CONTEXT OUTPUT.ids [varied]");
    overlapping_specials();
    Fixture fixture(argv[1], argv[2], argv[4]);
    std::cout << fixture.prepare(std::stoul(argv[3]), argc == 6).dump() << std::endl;
    size_t turn;
    while (std::cin >> turn) std::cout << fixture.measure(turn).dump() << std::endl;
    return 0;
} catch (const std::exception& e) {
    std::cerr << "test-chat-history: " << e.what() << '\n';
    return 1;
}
