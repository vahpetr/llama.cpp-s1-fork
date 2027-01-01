// [TAG_RAD1_VOCAB] Differential check of the public llama API against
// Radiance's own VocabBuild and Tokenizer. This executable is opt-in and
// reads just the front tables. See rad1-vocab-donor.sh.
#include "llama.h"
#include "text/tokenizer.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <streambuf>
#include <string>
#include <string_view>
#include <vector>

namespace {

using ids = std::vector<int32_t>;

void check(bool valid, const std::string & message) {
    if (!valid) {
        throw std::runtime_error(message);
    }
}

std::string read_front(const char * path, RadFileHeader & header) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    const std::streamoff length = in.tellg();
    check(length >= std::streamoff(sizeof header), "missing or truncated RAD1 file");
    in.seekg(0);
    in.read(reinterpret_cast<char *>(&header), sizeof header);
    check(in && header.magic == RAD_MAGIC && header.version == RAD_FORMAT_VER &&
          header.file_bytes == uint64_t(length) && header.data_off >= sizeof header &&
          header.data_off <= 64u*1024*1024 && header.data_off < header.file_bytes, "invalid RAD1 header");
    std::string bytes(header.data_off, '\0');
    std::memcpy(bytes.data(), &header, sizeof header);
    in.read(bytes.data()+sizeof header, std::streamsize(bytes.size()-sizeof header));
    check(bool(in), "short RAD1 catalog");
    return bytes;
}

rad::VocabBuild deserialize(const std::string & bytes, const RadFileHeader & h) {
    auto range = [&](uint64_t off, uint64_t size) {
        return off <= bytes.size() && size <= bytes.size()-off;
    };
    check(range(h.vocab_off, h.vocab_bytes) && h.vocab_bytes >= sizeof(RadVocabHeader) &&
          range(h.str_off, h.str_bytes) && h.str_bytes && bytes[h.str_off+h.str_bytes-1] == '\0' &&
          h.meta_count <= bytes.size()/sizeof(RadFileKV) &&
          range(h.meta_off, h.meta_count*sizeof(RadFileKV)), "invalid RAD1 table bounds");
    auto str = [&](uint64_t off) {
        check(off < h.str_bytes, "string outside RAD1 table");
        return bytes.data()+h.str_off+off;
    };
    RadVocabHeader header{};
    std::memcpy(&header, bytes.data()+h.vocab_off, sizeof header);
    rad::VocabBuild b;
    check(rad::vocab_deserialize(bytes.data(), bytes.size(), &header, b) == RAD_OK, "donor deserialization failed");

    // As in core/engine_bringup.cpp, generation.eos_token_id is extra
    // checkpoint metadata, separate from the vocabulary's EOS and EOT.
    for (size_t i = 0; i < h.meta_count; ++i) {
        RadFileKV kv{};
        std::memcpy(&kv, bytes.data()+h.meta_off+i*sizeof kv, sizeof kv);
        if (kv.type == RAD_P_STR && !std::strcmp(str(kv.key), "generation.eos_token_id")) {
            std::istringstream input(str(kv.v.s));
            int32_t id;
            while (input >> id) {
                check(id >= 0 && size_t(id) < b.tokens.size(), "invalid generation EOS");
                b.eos_ids.push_back(id);
            }
            check(input.eof() && !b.eos_ids.empty(), "malformed generation EOS");
        }
    }
    return b;
}

void compare(const char * path) {
    RadFileHeader header{};
    auto prefix = read_front(path, header);
    auto vocab = std::make_shared<rad::Vocab>();
    check(vocab->load(deserialize(prefix, header)) == RAD_OK, "donor vocabulary");
    rad::Tokenizer tok;
    check(tok.init(vocab) == RAD_OK, "donor tokenizer initialization");
    tok.set_segment_cache(false);

    auto params = llama_model_default_params();
    params.vocab_only = true;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(path, params), llama_model_free);
    check(model != nullptr, "llama_model_load_from_file failed");
    auto * v = llama_model_get_vocab(model.get());
    check(llama_vocab_type(v) == LLAMA_VOCAB_TYPE_BPE && llama_vocab_n_tokens(v) == vocab->n_tokens() &&
          llama_vocab_bos(v) == vocab->bos() && llama_vocab_eos(v) == vocab->eos() &&
          llama_vocab_eot(v) == vocab->eot() && llama_vocab_pad(v) == vocab->pad() &&
          llama_vocab_sep(v) == vocab->build().sep && llama_vocab_get_add_bos(v) == vocab->add_bos() &&
          llama_vocab_get_add_eos(v) == vocab->add_eos(), "special ids or flags differ");
    const auto * tmpl = llama_model_chat_template(model.get(), nullptr);
    check(tmpl && vocab->chat_template() == tmpl, "embedded chat template differs");

    std::array<char, 4096> piece{};
    for (int32_t i = 0; i < vocab->n_tokens(); ++i) {
        check(llama_vocab_get_text(v, i) == vocab->text(i) &&
              llama_vocab_is_eog(v, i) == vocab->is_eog(i) &&
              llama_vocab_is_control(v, i) == (vocab->type(i) == RAD_TT_CONTROL),
              "token role or spelling differs at id " + std::to_string(i));
        for (bool render : {false, true}) {
            int32_t n = llama_token_to_piece(v, i, piece.data(), piece.size(), 0, render);
            check(n >= 0 && std::string_view(piece.data(), size_t(n)) == tok.piece(i, render),
                  "piece differs at id " + std::to_string(i));
        }
    }

    size_t inputs = 0, encodes = 0, decodes = 0;
    auto encode = [&](const std::string & input, const std::string & label) {
        ++inputs;
        for (bool add : {false, true}) {
            for (bool parse : {false, true}) {
                ids expected;
                check(tok.encode(input, expected, add, parse) == RAD_OK, "donor encode " + label);
                const auto n = int32_t(input.size());
                int32_t count = llama_tokenize(v, input.data(), n, nullptr, 0, add, parse);
                check(count == -int32_t(expected.size()), "count differs in " + label);
                ids got(expected.size());
                count = llama_tokenize(v, input.data(), n, got.data(), int32_t(got.size()), add, parse);
                check(count == int32_t(expected.size()) && got == expected, "ids differ in " + label);
                ++encodes;
                for (bool remove : {false, true}) {
                    auto tokens = expected;
                    if (remove && vocab->add_bos() && !tokens.empty() && tokens.front() == vocab->bos()) {
                        tokens.erase(tokens.begin());
                    }
                    if (remove && vocab->add_eos() && !tokens.empty() && tokens.back() == vocab->eos()) {
                        tokens.pop_back();
                    }
                    for (bool render : {false, true}) {
                        const auto ref = tok.decode(tokens, render);
                        int32_t size = llama_detokenize(v, got.data(), count, nullptr, 0, remove, render);
                        check(size == -int32_t(ref.size()), "decoded length differs in " + label);
                        std::string result(ref.size(), '\0');
                        size = llama_detokenize(v, got.data(), count, result.data(), int32_t(result.size()), remove, render);
                        check(size == int32_t(ref.size()) && result == ref, "decode differs in " + label);
                        ++decodes;
                    }
                }
            }
        }
    };

    std::vector<std::string> corpus = {
        "", " ", "a", "abc", "\t\n\r\n   ", "  \n2 foo", "Ёж идёт в лес. Кот съел рыбу.\nЧто дальше?",
        "Съешь ещё этих мягких французских булок, да выпей чаю!", "и\u0306 й е\u0308 ё ЯЁ ИЙ",
        "é e\u0301\u0327 a\u0300\u0301\u031b", "Å A\u030A \u212B", "東京🌍 👨‍👩‍👧‍👦", "🧑🏽‍💻 🇩🇪",
        "مرحبا ١٢٣۴۵", "שלום עולם", "नमस्ते दुनिया", "각 각 한글", "☃️\u200d🤖",
        "\u00a0\u2003\u200b\u200d\u2028\u2029\ufeff", "1234567890123456789", "0 1 11 123 1234 12345 123456 1234567",
        "１２３４５６７８９０", "1٢③四ⅥⅫ1234", "0x0123456789ABCDEF", "don't we're I'LL you've",
        "<think><tool_call>print('Тест')</tool_call></think>", "<|im_start|>system\nПривет!<|im_end|>\n<|endoftext|>",
        "<s>[INST]Привет[/INST]</s>", "[SYSTEM_PROMPT]цена 12.30[/SYSTEM_PROMPT]", "<unk><pad></s>", "<|repo_name|>x\n<|file_sep|>",
        std::string("abc\0\t\n", 6) + "Привет", std::string(64, 'a'), std::string(65, 'b'), std::string(8193, 'c'),
    };
    corpus.push_back("def f(x: list[int]) -> int:\n    return sum(y for y in x if y != 0)\r\n");
    corpus.push_back("#include <string>\nint main() { std::string s = \"🐧\"; return s.size(); }\n");
    corpus.push_back("<|im_start|>assistant\n<tool_call>\n{\"name\":\"read\", \"arguments\":{\"file\":\"путь\"}}"
                     "\n</tool_call><|im_end|>\n<|im_start|>tool\n0<|im_end|>");
    corpus.push_back("[INST]inspect[/INST][TOOL_CALLS]read[ARGS]{\"path\":\"README.md\"}"
                     "[TOOL_RESULTS]OK[/TOOL_RESULTS]");
    corpus.push_back("<｜User｜>read<｜Assistant｜><｜tool▁calls▁begin｜>read<｜tool▁calls▁end｜>");
    corpus.push_back("<tool_call:opensource>build<arg_key:opensource>target</arg_key:opensource>"
                     "<arg_value:opensource>test</arg_value:opensource></tool_call:opensource>");
    corpus.push_back("<|begin_of_text|>hello<|eot|><|end_of_text|>");
    corpus.push_back("naïve日本語かなカナABC1234567.9+ABC_字e\u0301_\n\t");
    corpus.push_back(vocab->chat_template());
    if (vocab->bos() >= 0) {
        corpus.push_back(vocab->text(vocab->bos()) + "hello" + vocab->text(vocab->eos()));
    }
    std::string long_word;
    for (int i = 0; i < 120; ++i) {
        long_word += "abracadabra";
    }
    corpus.push_back(long_word);
    for (size_t i = 0; i < corpus.size(); ++i) {
        encode(corpus[i], "fixed-" + std::to_string(i));
    }
    for (auto marker : vocab->special_ids()) {
        encode(vocab->text(marker), "special-" + std::to_string(marker));
    }
    std::mt19937 rng(0x06181230);
    const std::vector<std::string> atoms = {
        "а", "Я", "ё", "\u0306", "e\u0301", "𐐷", "β", "👁️", "\u200d", "🚀", "🎁", "東京", "㍍", "\t", "\n",
        "\r\n", " ", "!", "/", "🇯🇵", "ab", "ABC", "'m", "a", "1234", "1", "१२", "۱", "⅓", "𝟤", "𞅀",
        "<think>", "<tool_call>", "<|im_end|>", "[INST]", "</s>", "\u00a0",
    };
    for (int i = 0; i < 512; ++i) {
        std::string s;
        const size_t length = 1+rng()%90;
        for (size_t j = 0; j < length; ++j) {
            s += atoms[rng()%atoms.size()];
        }
        encode(s, "random-" + std::to_string(i));
    }

    std::cout << "PASS vocab=" << vocab->n_tokens() << " eog=" << vocab->eog().size()
              << " template_bytes=" << vocab->chat_template().size() << " inputs=" << inputs
              << " encodes=" << encodes << " decodes=" << decodes << '\n';
}

} // namespace

int main(int argc, char ** argv) try {
    check(argc >= 2, "expected MODEL.rad [MODEL.rad ...]");
    for (int i = 1; i < argc; ++i) {
        compare(argv[i]);
    }
    return 0;
} catch (const std::exception & e) {
    std::cerr << "RAD1 vocab differential check failed: " << e.what() << '\n';
    return 1;
}
