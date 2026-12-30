// [TAG_RAD1_TEXT] Standalone CPU checks for plain text and the two RAD1 BPE chains.
#include "rad1-catalog.h"
#include "rad1-text.h"
#include "rad1-text/tokenizer.h"

#include <charconv>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {

using ids = std::vector<int32_t>;

void check(bool ok, const char * reason) {
    if (!ok) {
        throw std::runtime_error(reason);
    }
}

template<class F> void reject(F attempt, const char * reason) {
    try {
        attempt();
    } catch (const std::exception &) {
        return;
    }
    throw std::runtime_error(reason);
}

ids parse_ids(std::string_view text, size_t size) {
    ids out;
    for (;;) {
        uint32_t id;
        const auto result = std::from_chars(text.data(), text.data()+text.size(), id);
        check(result.ec == std::errc{} && id < size, "invalid or out-of-range token ID");
        out.push_back(int32_t(id));
        if (result.ptr == text.data()+text.size()) {
            return out;
        }
        check(*result.ptr == ',', "expected comma between token IDs");
        text.remove_prefix(size_t(result.ptr - text.data())+1);
    }
}

void controls(const rad1_text & text, const rad1_vocab & v, bool m5) {
    const std::string input = m5 ? "<s>[INST]Привет[/INST]</s>" :
                                   "<|im_start|>system\n<|im_end|><|endoftext|>";
    const auto encoded = text.encode(input);
    check(!encoded.empty() && (!m5 || encoded[0] == v.bos), "missing initial token");
    for (size_t i = m5 ? 1 : 0; i < encoded.size(); ++i) {
        check(v.types.at(size_t(encoded[i])) == 1, "control spelling changed the token type");
    }
    check(text.decode(encoded) == input, "control spelling did not round-trip");
    check(text.is_eog(v.eos) && text.is_eog(v.pad) == !m5, "wrong generation stop set");
    const std::string mixed = "Привет, мир!\n東京 🌍";
    check(text.decode(text.encode(mixed)) == mixed, "Unicode round-trip failed");
}

void synthetic(bool m5) {
    rad1_vocab v;
    std::vector<std::string> tokens;
    std::vector<std::pair<uint32_t, uint32_t>> merges;
    auto add = [&](const std::string & token, uint8_t type) {
        tokens.push_back(token);
        v.types.push_back(type);
        return int32_t(tokens.size()-1);
    };
    // GPT-2 byte alphabet. Use the byte itself as the synthetic ID.
    unsigned next = 256;
    for (unsigned i = 0; i < 256; ++i) {
        const unsigned cp = (i >= 33 && i <= 126) || (i >= 161 && i <= 172) || i >= 174 ? i : next++;
        std::string token;
        if (cp < 128) {
            token += char(cp);
        } else {
            token += char(0xc0 | (cp >> 6));
            token += char(0x80 | (cp & 63));
        }
        add(token, 1);
    }
    if (m5) {
        v.unk = add("<unk>", 3);
        v.bos = add("<s>", 3);
        v.eos = v.eot = add("</s>", 3);
        v.pad = add("<pad>", 3);
        add("[INST]", 3);
        add("[/INST]", 3);
        v.add_bos = v.ignore_merges = true;
        v.steps.push_back({41, 0, rad1_text_impl::tekken_split, "", 0});
    } else {
        v.pad = add("<|endoftext|>", 3);
        add("<|im_start|>", 3);
        v.eos = v.eot = add("<|im_end|>", 3);
        v.eos_ids = {v.eos, v.pad};
        v.steps.push_back({1, 0, "", "", 0});
        v.steps.push_back({33, 0, rad1_text_impl::qwen_split, "", 1});
    }
    v.steps.push_back({32, 0, "", "", 0});
    v.steps.push_back({64, 0, "", "", 0});
    const auto ab = add("ab", 1);
    const auto zx = add("zx", 1);
    const auto d23 = add("23", 1);
    const auto d234 = add("234", 1);
    const auto d56 = add("56", 1);
    const auto d567 = add("567", 1);
    const auto user = add("<think>", 4);
    merges = {{'a','b'}, {'2','3'}, {uint32_t(d23),'4'}, {'5','6'}, {uint32_t(d56),'7'}};
    const rad1_text text(v, tokens, merges);
    const ids prefix = m5 ? ids{v.bos} : ids{};
    auto expect = [&](const std::string & input, const ids & body) {
        auto expected = prefix;
        expected.insert(expected.end(), body.begin(), body.end());
        check(text.encode(input) == expected, "synthetic BPE IDs differ");
    };
    expect("", {});
    // The first adjacent pair merges, leaving a final inactive slot in the linear queue.
    expect("abc", {ab, 'c'});
    // Both sides of the 64-byte linear/heap cutoff use the same ranked pair.
    std::string word;
    for (int n = 1; n <= 33; ++n) {
        word += "ab";
        if (n >= 32) {
            expect(word, ids(size_t(n), ab));
        }
    }
    expect("zx", m5 ? ids{zx} : ids{'z','x'});
    expect("1234567", m5 ? ids{'1',d234,d567} : ids{'1','2','3','4','5','6','7'});
    expect("<think>", {user});
    expect("и\u0306", m5 ? ids{0xd0,0xb8,0xcc,0x86} : ids{0xd0,0xb9});
    controls(text, v, m5);

    auto stream = text.decoder();
    check(stream.push(0xd0).empty() && stream.push(0x96) == "Ж", "split Cyrillic bytes");
    check(stream.push(0xf0).empty() && stream.push(0x9f).empty() &&
          stream.push(0x8c).empty() && stream.push(0x8d) == "🌍", "split four-byte character");
    check(stream.push(0xd0).empty() && stream.push(v.eos) == "\xef\xbf\xbd" &&
          stream.stopped() && stream.push('x').empty() && stream.flush().empty(), "stream stop");
    auto partial = text.decoder();
    check(partial.push(0xe2).empty() && partial.flush() == "\xef\xbf\xbd" &&
          partial.flush().empty(), "incomplete UTF-8 at flush");
    check(text.decode({'a', v.eos, 'b'}) == "a", "decode passed end of generation");
    reject([&] { text.decode({int32_t(tokens.size())}); }, "accepted out-of-range ID");
    reject([&] { text.decode({-1}); }, "accepted negative ID");
    reject([&] { text.encode("\xc0\x80"); }, "accepted overlong UTF-8");
    auto bad = v;
    bad.steps.front().flags = 1;
    reject([&] { rad1_text invalid(bad, tokens, merges); }, "accepted unknown tokenizer flags");
    merges.emplace_back('b', 'c');
    reject([&] { rad1_text invalid(v, tokens, merges); }, "accepted missing merge output");
}

void checkpoint(const rad1_reader & reader, const rad1_text & text, bool m5) {
    const auto & v = reader.vocab();
    check(reader.tokens().size() == (m5 ? 262144 : 248077) &&
          reader.merges().size() == (m5 ? 532391 : 247587) &&
          v.eos == (m5 ? 2 : 248046) && v.pad == (m5 ? 11 : 248044) &&
          v.eos_ids == (m5 ? ids{} : ids{248046, 248044}), "unexpected checkpoint vocabulary");
    const ids japan = m5 ? ids{1,2599,9056,1398,14756,1460} : ids{760,6511,314,6124,369};
    const ids france = m5 ? ids{1,2599,9056,1398,10188,1460} : ids{760,6511,314,9338,369};
    check(text.encode("The capital of Japan is") == japan, "Japan prompt IDs differ");
    check(text.encode("The capital of France is") == france, "France prompt IDs differ");
    check(text.decode(m5 ? ids{57907,1046,3339,1460,1327,24996} : ids{25358,13,198}) ==
          (m5 ? " Tokyo. It is the largest" : " Tokyo.\n"), "Japan reply differs");
    check(text.decode(m5 ? ids{13125,1046} : ids{11751,13}) == " Paris.", "France reply differs");
    check(text.encode("Привет") == (m5 ? ids{1,18705,3118,1891} : ids{51844,26125,7921}), "Cyrillic IDs differ");
    check(text.encode("и\u0306") == (m5 ? ids{1,1301,113809} : ids{11796}), "NFC IDs differ");
    check(text.encode("1234567") == (m5 ? ids{1,1049,16557,28299} : ids{16,17,18,19,20,21,22}),
          "digit groups differ");
    if (!m5) {
        check(text.encode("<think><tool_call>") == ids{248068,248058}, "added token IDs differ");
    }
    controls(text, v, m5);
}

} // namespace

int main(int argc, char ** argv) try {
    if (argc == 1) {
        synthetic(true);
        synthetic(false);
        check(parse_ids("0,12,2", 13) == ids{0,12,2}, "incorrect ID list");
        for (const char * bad : {"", "-1", "+0", "13", "4294967296", ",1", "1,", "1,,2", "1 2", "1x"}) {
            reject([&] { parse_ids(bad, 13); }, "accepted malformed ID list");
        }
        std::cout << "RAD1 text fixtures passed\n";
        return 0;
    }
    const std::string_view model(argv[1]);
    const bool m5 = model == "m5";
    const std::string_view op(argc == 5 ? argv[3] : "");
    if ((!m5 && model != "qwen") || (argc != 3 && !(argc == 5 && (op == "--encode" || op == "--decode")))) {
        std::cerr << "usage: test-rad1-text [m5|qwen MODEL [--encode TEXT | --decode ID,...]]\n";
        return 2;
    }
    std::ifstream input(argv[2], std::ios::binary);
    check(bool(input), "cannot open RAD1 model");
    const rad1_reader reader(input, m5 ? "mistrallarge5" : "qwen4exp");
    const rad1_text text(reader);
    if (argc == 3) {
        checkpoint(reader, text, m5);
        std::cout << "RAD1 " << model << " text checks passed\n";
    } else if (op == "--encode") {
        const auto encoded = text.encode(argv[4]);
        for (size_t i = 0; i < encoded.size(); ++i) {
            std::cout << (i ? "," : "") << encoded[i];
        }
        std::cout << '\n';
    } else {
        std::cout << text.decode(parse_ids(argv[4], reader.tokens().size()));
    }
    check(std::cout.flush().good(), "cannot write output");
    return 0;
} catch (const std::exception & e) {
    std::cerr << "RAD1 text: " << e.what() << '\n';
    return 1;
}
