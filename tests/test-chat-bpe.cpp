#include "../tools/server/server-chat-bpe.h"
#include "../src/llama-vocab.h"

#include <stdexcept>

using namespace server_chat_bpe;
using segments = std::vector<segment>;

static void check(bool condition) {
    if (!condition) {
        throw std::runtime_error("chat BPE provenance mismatch");
    }
}

static void same(const segments & a, const segments & b) {
    check(a.size() == b.size());
    for (size_t i = 0; i < a.size(); ++i) {
        check(a[i].text == b[i].text && a[i].is_media == b[i].is_media && a[i].is_input == b[i].is_input);
    }
}

int main() {
    check(llama_vocab::protected_bpe_type(LLAMA_TOKEN_TYPE_UNUSED, "[pad123]"));
    check(!llama_vocab::protected_bpe_type(LLAMA_TOKEN_TYPE_UNUSED, "1"));
    check(!llama_vocab::protected_bpe_type(LLAMA_TOKEN_TYPE_UNUSED, "pad"));
    check(!llama_vocab::protected_bpe_type(LLAMA_TOKEN_TYPE_UNUSED, "1\n"));
    check(!llama_vocab::protected_bpe_type(LLAMA_TOKEN_TYPE_NORMAL, ""));
    for (int type : std::vector<int>{LLAMA_TOKEN_TYPE_UNKNOWN, LLAMA_TOKEN_TYPE_USER_DEFINED, LLAMA_TOKEN_TYPE_BYTE,
                                    LLAMA_TOKEN_TYPE_UNDEFINED, -1, 100}) {
        check(!llama_vocab::protected_bpe_type(type, "[unknown1]"));
    }
    const std::vector<std::string> controls{"<|start|>", "<end>"};
    check(supported(controls));
    check(!supported({}) && !supported({""}) && !supported({"<|!|>"}) && !supported({"<ab cd>"}));
    check(!supported({"<a>","<a>b>"}) && !supported({"<a>","<<a>"}) && !supported({"<a>", "[b]"}));
    check(!supported({"<a>", "<\xc3\xa1>"}));

    const segment media{"", false, true};
    segments clean{{"<|start|><end>x=", false, false}, {"read", true, false}, {"<end>", false, false},
                   media, {"A\t", true, false}, {"B", false, false}, media};
    coalesce(controls, clean);
    same(clean, {{"<|start|>", false, false}, {"<end>", false, false}, {"x=read", true, false},
                 {"<end>", false, false}, media, {"A\tB", true, false}, media});

    const auto fallback = [&](segments input) {
        auto original = input;
        coalesce(controls, input);
        same(input, original);
    };
    for (const auto & s : controls) {
        for (size_t i = 0; i < s.size(); ++i) {
            for (size_t j = i + 1; j <= s.size(); ++j) {
                fallback({{"<end>x=" + s.substr(0, i), false, false}, {s.substr(i, j - i), true, false},
                          {s.substr(j) + "<end>", false, false}});
            }
        }
    }
    fallback({{"<end>", false, false}, {"<<|start|>>", true, false}, {"<end>", false, false}});
    fallback({{"<|sta", false, false}, {"rt|>", false, false}, {"abc", true, false}});
    for (const auto & suspicious : std::vector<std::string>{"<\xd0\xb5nd>", "<e\xc2\xadnd>", "\r\1", std::string("\0",1)}) {
        fallback({{"=", false, false}, {suspicious, true, false}});
    }
    segments mixed{{"x=", false, false}, {"read", true, false}, media, {"=", false, false}, {"<end>", true, false}};
    coalesce(controls, mixed);
    same(mixed, {{"x=read", true, false}, media, {"=", false, false}, {"<end>", true, false}});
    segments roles{{"user: ", false, false}, {"Привет", true, false}, {"<end>=", false, false}, {"read", true, false}};
    coalesce(controls, roles);
    same(roles, {{"user: ", false, false}, {"Привет", true, false}, {"<end>", false, false}, {"=read", true, false}});
}
