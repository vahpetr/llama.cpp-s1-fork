// SPDX-License-Identifier: Apache-2.0
// [TAG_RAD1_ID_PROMPT] DIAG 0624. One host-only probe object for both engines.
// The real router, JSON reader and tokenizer stop at a synchronous test scheduler.
#include "fleet/config.h"
#include "format/radfile.h"
#include "server/bridges.h"
#include "server/server.h"

#include <chrono>
#include <cstdio>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <sys/resource.h>

namespace {
namespace api = rad::server;
using rad::Json;
using Ids = std::vector<int32_t>;
using Clock = std::chrono::steady_clock;

void require(bool ok, const std::string & why) {
    if (!ok) throw std::runtime_error(why);
}

double ms(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

// Same token fingerprint and ID domain as the 0623 driver.
std::string hash_ids(const Ids & ids) {
    uint64_t hash = 14695981039346656037ULL;
    for (int32_t id : ids) hash = (hash ^ uint32_t(id)) * 1099511628211ULL;
    char hex[17];
    std::snprintf(hex, sizeof(hex), "%016llx", (unsigned long long) hash);
    return hex;
}

void validate_ids(const Ids & ids, int64_t vocab) {
    require(!ids.empty(), "empty IDs");
    for (int id : ids) if (id < 0 || id >= vocab) throw std::runtime_error("invalid token");
}

#include "session.h"

struct Capture final : api::IScheduler {
    Clock::time_point start;
    double submit_ms = 0;
    std::vector<Ids> sent;
    int64_t n_vocab() const override { return 248077; }
    void cancel(uint64_t) override {}
    api::SchedMetrics metrics() const override { return {}; }
    uint64_t submit(rad::Request && r) override {
        submit_ms = ms(start);
        sent.emplace_back(std::move(r.prompt));
        api::sink_prompt_stats(r.sink, int32_t(sent.back().size()), 0);
        api::sink_admitted(r.sink);
        require(api::sink_push(r.sink, 0), "reply rejected");
        api::sink_finish(r.sink, api::Finish::Length);
        return sent.size();
    }
};

struct Tokenizer final : api::ITokenizer {
    api::TokenizerBridge real;
    mutable double decode_ms = 0;
    mutable int calls = 0;
    explicit Tokenizer(std::shared_ptr<const rad::Vocab> vocab) : real(std::move(vocab)) {}
    Ids encode(const std::string & text, bool bos, bool special) const override {
        return real.encode(text, bos, special);
    }
    std::string decode(const Ids & ids) const override {
        const auto start = Clock::now();
        auto text = real.decode(ids);
        decode_ms += ms(start);
        ++calls;
        return text;
    }
    int32_t eos() const override { return real.eos(); }
    int32_t bos() const override { return real.bos(); }
    std::unique_ptr<api::IDetokenizer> detokenizer(const std::vector<std::string> & stops,
                                                const std::vector<std::string> & kept) const override {
        return real.detokenizer(stops, kept);
    }
};

// Include the type when comparing dumps. Positive unsigned and signed integers
// can have the same decimal spelling.
Json boundaries() {
    Json cases = Json::array();
    for (int n : {255, 256, 257, 1024}) {
        std::string a = "[";
        for (int i = 3; i < n; ++i) a += "1,";
        a += "-9223372036854775808,0,18446744073709551615]";
        for (auto s : {a, "[" + a + ",0," + a + "]", "{\"x\":1,\"x\":" + a + "}",
                       a.substr(0, a.size()-1) + ",null,0.5,\"a\",{}]"}) {
            for (auto [budget, depth] : {std::pair{n, 2}, {n+1, 1}, {n+2, 1}, {n+2, 2}, {n*3, 5}}) {
                bool over, deep;
                auto j = Json::parse_bounded(s, budget, depth, &over, &deep);
                cases.push_back({over, deep, j.is_discarded() ? "discarded" : j.dump()});
                if (s == a && budget == n+1) {
                    require(!over && !deep && j.size() == size_t(n) &&
                            !j.at(n-3).is_number_unsigned() && j.at(n-1).is_number_unsigned(),
                            "integer limits or signedness changed");
                }
            }
        }
    }
    return cases;
}

Json checks(api::Server & server, Capture & scheduler, Tokenizer & tok) {
    Json results = Json::array();
    api::OaiDeps deps;
    deps.tok = &tok;
    api::OaiLimits limits;
    limits.max_ctx = 1048576;
    api::ApiError err;
    api::OaiRequest pub;
    require(api::parse_completion_request(R"({"prompt":[104,105]})", deps, limits, &pub, &err) == RAD_OK &&
            pub.prompts.at(0).text == tok.real.decode({104,105}), "public parser lost prompt text");
    for (const char * body : {R"({"prompt":[0,1]})", R"({"prompt":"Привет"})",
                             R"({"prompt":[[0],[1,2]]})", R"({"prompt":[0],"echo":true})",
                             R"({"prompt":[1,2],"prompt":[0],"echo":true})",
                             R"({"prompt":[0,1],"stream":true})", R"({"prompt":[0],"stream":true,"echo":true})",
                             R"({"prompt":[0.0]})", R"({"prompt":["a",0]})", R"({"prompt":[]})",
                             R"({"prompt":[-1]})", R"({"prompt":[248077]})",
                             R"({"prompt":[2147483648]})", R"({"prompt":[18446744073709551615]})",
                             R"({"prompt":[1],"echo":1})", R"({"prompt":[1,]})"}) {
        scheduler.sent.clear();
        scheduler.start = Clock::now();
        auto res = server.router().call("POST", "/v1/completions", body);
        require(res.status == (results.size() < 7 ? 200 : 400), "unexpected status " + std::to_string(res.status));
        Json value;
        if (res.streaming()) {
            value = Json::array();
            std::string chunk;
            bool more;
            do {
                chunk.clear();
                more = res.next(chunk); // The last chunk carries data and returns false.
                std::istringstream lines(chunk);
                std::string line;
                while (std::getline(lines, line)) {
                    if (line.starts_with("data: {")) value.push_back(Json::parse(line.substr(6)).at("choices"));
                }
            } while (more);
            require(!value.empty() && chunk.ends_with("data: [DONE]\n\n"), "incomplete stream");
        } else {
            auto out = Json::parse(res.body);
            value = res.status == 200 ? out.at("choices") : out.at("error");
        }
        if (res.on_close) res.on_close(true);
        results.push_back({res.status, scheduler.sent, value.dump()});
    }
    auto native = server.router().call("POST", "/completion", R"({"prompt":[0,1]})");
    require(native.status == 200 && Json::parse(native.body).at("prompt").get<std::string>() ==
            tok.real.decode({0,1}), "native prompt lost");
    if (native.on_close) native.on_close(true);
    results.push_back(boundaries());
    return results;
}

Json probe(api::Server & server, Capture & scheduler, Tokenizer & tok, const Ids & ids) {
    // Match the frozen driver. Construction and dump precede the engine clock.
    api::HttpRequest req;
    req.path = "/v1/completions";
    req.method = "POST";
    auto start = Clock::now();
    req.body = Json{{"prompt",ids},{"max_tokens",64},{"temperature",0.0},{"seed",42},
        {"top_p",1.0},{"top_k",0},{"min_p",0.0},{"repetition_penalty",1.0},{"presence_penalty",0.0},
        {"frequency_penalty",0.0},{"ignore_eos",false},{"return_token_ids",true},{"stream",false},
        {"model","flashnext"}}.dump();
    const double body_ms = ms(start);
    const auto bytes = req.body.size();
    // Time the bounded DOM in a separate pass. This cost also lies within submit_ms.
    start = Clock::now();
    bool over, deep;
    {
        auto body = api::parse_json_bounded(req.body, 1048576, &over, &deep);
        require(!over && !deep && body.at("prompt").size() == ids.size(), "invalid DOM");
    }
    const double json_ms = ms(start);
    tok.calls = 0;
    tok.decode_ms = 0;
    scheduler.sent.clear();
    scheduler.start = Clock::now();
    auto res = server.router().dispatch(std::move(req));
    if (res.on_close) res.on_close(true);
    require(res.status == 200 && scheduler.sent.size() == 1 && scheduler.sent.front() == ids,
            "different IDs at submit");
    return {{"n", ids.size()}, {"hash", hash_ids(ids)}, {"bytes", bytes}, {"body_ms", body_ms},
            {"json_ms", json_ms}, {"submit_ms", scheduler.submit_ms},
            {"decode_ms", tok.decode_ms}, {"calls", tok.calls}};
}
} // namespace

int main(int argc, char ** argv) try {
    require(argc == 2, "usage: test-id-prompt CONFIG.yaml");
    rad::fleet::FleetConfig fleet;
    require(rad::fleet::load(argv[1], &fleet) == RAD_OK && fleet.models.size() == 1, "bad config");
    const auto & cfg = fleet.models[0].cfg;
    rad::RadFile file;
    rad::VocabBuild data;
    auto vocab = std::make_shared<rad::Vocab>();
    rad::Tokenizer tok;
    require(file.open(cfg.model.c_str()) == RAD_OK && file.vocab() &&
            rad::vocab_deserialize(file.base(), file.size(), file.vocab().h, data) == RAD_OK &&
            vocab->load(std::move(data)) == RAD_OK && tok.init(vocab) == RAD_OK, "vocabulary failed");
    Tokenizer trace(vocab);
    Capture capture;
    api::Deps deps;
    deps.sched = &capture;
    deps.tok = &trace;
    api::ServerOptions opt;
    opt.docs.enabled = false;
    opt.model_id = cfg.served_model_name;
    opt.max_ctx = cfg.max_ctx;
    api::Server server(deps, opt);
    Json report = {{"checks", checks(server, capture, trace)}, {"trials", Json::array()}};
    Session s("long", tok, cfg);
    for (int pass = 0; pass <= 1; ++pass) {
        auto record = [&](const Ids & ids) {
            const auto row = probe(server, capture, trace, ids);
            if (pass) report["trials"].push_back(row);
        };
        record(Ids(s.repository.begin(), s.repository.begin() + 4096));
        Ids history, reply;
        for (const auto & t : s.turns) {
            history = s.next(t, history, reply);
            if (t.mode == "edit") record(history);
            reply = trace.real.encode(t.expected[0] + " " + t.expected[1] + " " + t.expected[2], false, false);
            reply.push_back(248046);
        }
    }
    rusage peak{};
    require(getrusage(RUSAGE_SELF, &peak) == 0, "missing RSS");
    report["rss_kib"] = peak.ru_maxrss;
    std::cout << report.dump() << '\n';
    return 0;
} catch (const std::exception & e) {
    std::cerr << "test-id-prompt: " << e.what() << '\n';
    return 1;
}
