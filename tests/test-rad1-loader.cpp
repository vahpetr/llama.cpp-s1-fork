// [TAG_RAD1_LOADER] Synthetic and real-file tests of the public interface.
#include "common.h"
#include "llama.h"
#include "rad1-fixture.h"
#include "rad1-text/tokenizer.h"

#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace rad1_fixture;
using catalog_ptr = std::unique_ptr<llama_rad1_catalog, decltype(&llama_rad1_free)>;

std::string messages;
void capture(ggml_log_level, const char * text, void *) {
    messages += text;
}

void check(bool ok, const char * what) {
    if (!ok) {
        throw std::runtime_error(what);
    }
}

struct fixture_files {
    std::filesystem::path dir;
    std::string first, second;

    fixture_files() {
        dir = "test-rad1-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
        check(std::filesystem::create_directory(dir), "create private fixture directory");
        first = (dir / "one.gguf").string();
        second = (dir / "two.rad").string();
    }
    ~fixture_files() {
        std::error_code ec;
        std::filesystem::remove(first, ec);
        std::filesystem::remove(second, ec);
        std::filesystem::remove(dir, ec);
    }
};

void write(const std::string & path, const std::string & bytes) {
    std::ofstream file(path, std::ios::binary);
    file.write(bytes.data(), std::streamsize(bytes.size()));
    file.close();
    check(file.good(), "write fixture");
}

void reject(const char * path, const char * reason) {
    messages.clear();
    catalog_ptr c(llama_rad1_open(path), llama_rad1_free);
    check(!c && messages.find(reason) != std::string::npos, reason);
    messages.clear();
    auto params = llama_model_default_params();
    params.vocab_only = true;
    check(!llama_model_load_from_file(path, params) && messages.find("invalid RAD1") != std::string::npos &&
          messages.find(reason) != std::string::npos, "corrupt RAD1 reached GGUF or lost its error");
}

void check_catalog(const char * path) {
    catalog_ptr c(llama_rad1_open(path), llama_rad1_free);
    auto * r = c.get();
    llama_rad1_info h;
    check(llama_rad1_get_info(r, &h) && std::string(h.architecture) == "test" &&
          std::string(h.chat_template) == "a\nb" && h.n_metadata == 1 && h.n_tensors == 2 &&
          h.n_tokens == 2 && h.n_merges == 1 && h.n_steps == 1 && h.eos == 1 && !h.add_bos, "catalog");
    llama_rad1_metadata m;
    check(llama_rad1_get_metadata(r, 0, &m) && m.type == 2 && std::string(m.key) == "test" &&
          std::string(m.text) == "a", "metadata");
    llama_rad1_tensor t;
    check(llama_rad1_get_tensor(r, 1, &t) && std::string(t.name) == "b" && t.slot == 1 &&
          t.n_dims == 2 && t.shape[0] == 2 && t.shape[1] == 3 && t.n_planes == 1, "tensor");
    llama_rad1_plane p;
    check(llama_rad1_get_plane(r, 1, 0, &p) && std::string(p.role) == "codes" && p.dtype == 19 &&
          p.offset == data_start + 4096 && p.bytes == 4, "packed plane");
    const char * spelling;
    uint8_t type;
    uint32_t l, h_id;
    llama_rad1_step step;
    check(llama_rad1_get_token(r, 1, &spelling, &type) && type == 3 && std::string(spelling) == "b" &&
          llama_rad1_get_merge(r, 0, &l, &h_id) && l == 0 && h_id == 1 &&
          llama_rad1_get_step(r, 0, &step) && step.kind == 32, "vocabulary");
    check(!llama_rad1_get_info(nullptr, &h) && !llama_rad1_get_metadata(r, 1, &m) &&
          !llama_rad1_get_tensor(r, 2, &t) && !llama_rad1_get_plane(r, 0, 1, &p) &&
          !llama_rad1_get_plane(r, SIZE_MAX, 0, &p) && !llama_rad1_get_token(r, 2, &spelling, &type) &&
          !llama_rad1_get_merge(r, 1, &l, &h_id) && !llama_rad1_get_step(r, 1, &step), "index bounds");
    char bytes[4] = {};
    check(!llama_rad1_read(r, 0, 0, 0, nullptr, 1) && !llama_rad1_read(r, 0, 0, 3, bytes, 2) &&
          !llama_rad1_read(r, 0, 0, UINT64_MAX, bytes, 1) && !llama_rad1_read(r, 0, 0, 0, bytes, SIZE_MAX) &&
          !llama_rad1_read(r, 0, 0, 0, bytes, 0) && !llama_rad1_read(r, 0, 1, 0, bytes, 1) &&
          llama_rad1_read(r, 1, 0, 1, bytes, 2) && std::string(bytes) == "BC" &&
          llama_rad1_read(r, 0, 0, 3, bytes, 1) && bytes[0] == 'D', "plane reads");
}

void check_gguf(llama_model * model) {
    check(model != nullptr, "GGUF model load");
    char name[16];
    check(llama_model_meta_val_str(model, "general.name", name, sizeof(name)) == 4 &&
          std::string(name) == "gguf", "GGUF metadata");
    llama_model_free(model);
}

// [TAG_RAD1_VOCAB] File-backed ByteLevel fixture with the Qwen4 chain,
// one merge, a whole-word shortcut, control and user-defined markers.
void check_vocab(const char * path, const char * save_path) {
    auto b = fixture();
    constexpr size_t shift = 4096;
    b.replace(meta + shift, vocab - meta, b.substr(meta, vocab - meta));
    put(b, 72, meta + shift);
    put(b, 88, dir + shift);
    put(b, 104, planes + shift);
    put(b, 120, enc + shift);
    constexpr size_t base = 8192, count = 263;
    constexpr size_t names = base + 128, types = names + count * 8;
    constexpr size_t pairs = types + 264, steps = pairs + 8;
    put(b, 136, base);
    put(b, 144, steps + 96 - base);
    put(b, 152, 0);
    put(b, 160, 0);
    size_t off = 32;
    auto append = [&](const std::string & s) {
        const auto start = off;
        off += s.size() + 1;
        check(off <= shift, "fixture string space");
        b.replace(248 + start, s.size(), s);
        b[248 + off - 1] = 0;
        return start;
    };
    unsigned next = 256;
    for (size_t i = 0; i < 256; ++i) {
        const unsigned cp = (i >= 33 && i <= 126) || (i >= 161 && i <= 172) || i >= 174 ? unsigned(i) : next++;
        std::string token;
        if (cp >= 128) {
            token += char(0xc0 | (cp >> 6));
            token += char(0x80 | (cp & 63));
        } else {
            token += char(cp);
        }
        put(b, names + 8*i, append(token));
        b[types + i] = 1;
    }
    size_t id = 256;
    for (const char * name : {"<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "ab", "zx"}) {
        put(b, names + 8*id, append(name));
        b[types + id] = id < 259 ? 3 : id == 259 ? 4 : 1;
        ++id;
    }
    // Exactly 2^20 occurrences of this control spelling require INT32_MAX + 1 bytes.
    const llama_token long_control = llama_token(id);
    put(b, names + 8*id, append(std::string(2048, 'Z')));
    b[types + id] = 3;
    put(b, pairs, 'a', 4);
    put(b, pairs + 4, 'b', 4);
    put(b, base, 1, 4);
    put(b, base + 4, count, 4);
    put(b, base + 8, 1, 4);
    put(b, base + 12, 3, 4);
    put(b, base + 16, names);
    put(b, base + 32, types);
    put(b, base + 40, pairs);
    put(b, base + 48, steps);
    put(b, base + 56, UINT32_MAX, 4);
    put(b, base + 60, 258, 4);
    put(b, base + 64, 258, 4);
    put(b, base + 68, 256, 4);
    put(b, base + 72, UINT32_MAX, 4);
    put(b, base + 76, UINT32_MAX, 4);
    put(b, base + 88, 10);
    put(b, base + 96, 1);
    put(b, steps, 33, 4);
    put(b, steps + 8, append(rad1_text_impl::qwen_split));
    put(b, steps + 24, 1);
    put(b, steps + 32, 32, 4);
    put(b, steps + 64, 64, 4);
    put(b, 64, off);
    write(path, b);
    auto params = llama_model_default_params();
    params.vocab_only = true;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(llama_model_load_from_file(path, params), llama_model_free);
    check(model != nullptr, "load synthetic RAD1 vocabulary");
    const auto * v = llama_model_get_vocab(model.get());
    check(llama_vocab_n_tokens(v) == count && llama_vocab_type(v) == LLAMA_VOCAB_TYPE_BPE &&
          llama_vocab_bos(v) == -1 && llama_vocab_eos(v) == 258 && llama_vocab_pad(v) == 256 &&
          llama_vocab_is_eog(v, 256) && llama_vocab_is_eog(v, 258) && !llama_vocab_is_eog(v, 257) &&
          llama_vocab_nl(v) == '\n', "synthetic RAD1 vocabulary metadata");
    check(llama_model_ftype(model.get()) == LLAMA_FTYPE_VOCAB_ONLY && !llama_model_has_decoder(model.get()) &&
          !llama_model_has_encoder(model.get()) && !llama_model_n_head(model.get()) && !llama_model_n_head_kv(model.get()) &&
          !llama_model_n_params(model.get()) && !llama_model_size(model.get()) &&
          llama_model_rope_type(model.get()) == LLAMA_ROPE_TYPE_NONE, "misleading inference properties");
    check(!llama_init_from_model(model.get(), llama_context_default_params()), "RAD1 context created");
    llama_model_save_to_file(model.get(), save_path);
    check(!std::filesystem::exists(save_path), "RAD1 vocabulary saved as GGUF");
    const char * chat = llama_model_chat_template(model.get(), nullptr);
    check(chat && std::string(chat) == "a\nb", "RAD1 embedded template");
    const std::string input = "<|im_start|>abc\nzx<think><|im_end|>";
    const std::vector<llama_token> ref{257,260,'c','\n',261,259,258};
    std::vector<llama_token> tokens(ref.size());
    check(llama_tokenize(v, input.c_str(), input.size(), nullptr, 0, true, true) == -int32_t(ref.size()) &&
          llama_tokenize(v, input.c_str(), input.size(), tokens.data(), tokens.size(), true, true) == int32_t(ref.size()) &&
          tokens == ref, "special and merged ids");
    check(llama_tokenize(v, input.c_str(), input.size(), nullptr, 0, false, false) < -int32_t(ref.size()),
          "control parsing disabled");
    check(llama_tokenize(v, "\xc0\x80", 2, nullptr, 0, false, false) == INT32_MIN, "invalid UTF-8 input");
    bool invalid_utf8 = false;
    try {
        common_tokenize(v, "\xc0\x80", false, false);
    } catch (const std::runtime_error & e) {
        invalid_utf8 = std::string(e.what()).find("UTF-8") != std::string::npos;
    }
    check(invalid_utf8, "common_tokenize malformed UTF-8 diagnostic");
    char text[64];
    int32_t n = llama_detokenize(v, tokens.data(), tokens.size(), text, sizeof(text), false, false);
    check(n > 0 && std::string(text, n) == "abc\nzx<think>", "render controls disabled");
    n = llama_detokenize(v, tokens.data(), tokens.size(), text, sizeof(text), false, true);
    check(n > 0 && std::string(text, n) == input, "render controls enabled");
    check(common_tokenize(v, input, true, true) == ref && common_detokenize(v, tokens, true) == input,
          "common vocabulary round trip");
    check(llama_detokenize(v, nullptr, 1, text, sizeof(text), false, true) == INT32_MIN &&
          llama_detokenize(v, tokens.data(), 1, nullptr, 1, false, true) == INT32_MIN &&
          llama_detokenize(v, tokens.data(), -1, nullptr, 0, false, true) == INT32_MIN &&
          llama_detokenize(v, tokens.data(), 1, nullptr, -1, false, true) == INT32_MIN, "invalid detokenization buffers");

    std::vector<llama_token> repeated(1u << 20, long_control);
    check(llama_detokenize(v, repeated.data(), repeated.size(), nullptr, 0, false, true) == INT32_MIN &&
          llama_detokenize(v, repeated.data(), repeated.size(), nullptr, 0, false, false) == 0,
          "detokenization overflow sentinel");
    bool overflow = false;
    try {
        common_detokenize(v, repeated, true);
    } catch (const std::length_error & e) {
        overflow = std::string(e.what()).find("exceeds int32_t") != std::string::npos;
    }
    check(overflow, "common_detokenize must check INT32_MIN before negation");
    repeated.pop_back();
    repeated.insert(repeated.end(), 2047, 'x');
    check(llama_detokenize(v, repeated.data(), repeated.size(), nullptr, 0, false, true) == -INT32_MAX,
          "largest representable detokenized size");

    auto invalid = [&](const char * why, size_t field, uint64_t value) {
        auto bad = b;
        put(bad, field, value, 4);
        write(path, bad);
        messages.clear();
        check(!llama_model_load_from_file(path, params) && messages.find(why) != std::string::npos, why);
    };
    invalid("tokenizer chain", steps + 4, 1);
    invalid("duplicate token spelling", names + 8, 32);
    invalid("invalid BPE merge result", pairs + 4, 'c');
    invalid("invalid BPE merge operands", pairs + 4, 258);
}

void self_test() {
    fixture_files files;
    const char * paths[] = {files.first.c_str(), files.second.c_str()};
    const auto valid = fixture();
    write(paths[0], valid);
    check_catalog(paths[0]); // RAD1 inside a file named .gguf
    auto params = llama_model_default_params();
    params.vocab_only = true;
    messages.clear();
    check(!llama_model_load_from_file(paths[0], params) && messages.find("unsupported RAD1 tokenizer chain") != std::string::npos,
          "accepted unsupported RAD1 vocabulary");
    messages.clear();
    check(!llama_model_load_from_file(paths[0], llama_model_default_params()) &&
          (messages.find("RAD1 v2 inference") != std::string::npos || messages.find("no backends") != std::string::npos),
          "unexpected RAD1 inference model");
    messages.clear();
    check(!llama_model_load_from_splits(paths, 2, params) && messages.find("RAD1 does not support split") != std::string::npos,
          "RAD1 primary split");
    FILE * file = std::tmpfile();
    check(file && std::fwrite("padRAD1", 1, 7, file) == 7 && std::fseek(file, 3, SEEK_SET) == 0, "offset fixture");
    messages.clear();
    check(!llama_model_load_from_file_ptr(file, params) && messages.find("RAD1 FILE*") != std::string::npos &&
          std::ftell(file) == 3, "FILE* probe at nonzero offset");
    std::fclose(file);

    auto invalid = [&](const char * why, auto mutate) {
        auto b = valid;
        mutate(b);
        write(paths[0], b);
        reject(paths[0], why);
    };
    invalid("truncated header", [](auto & b) { b.resize(4); });
    invalid("version", [](auto & b) { put(b, 4, 3, 4); });
    invalid("duplicate tensor", [](auto & b) { put(b, dir + 136, 6); });
    invalid("overflow", [](auto & b) { put(b, dir + 32, INT64_MAX); });
    invalid("table out", [](auto & b) { put(b, 80, UINT64_MAX); });
    invalid("unknown encoding", [](auto & b) { b.replace(enc, 5, "other"); });
    invalid("excessive BPE", [](auto & b) { put(b, vocab + 4, UINT32_MAX, 4); });
    invalid("plane out", [](auto & b) { put(b, planes + 8, UINT64_MAX); });
    invalid("duplicate typed metadata", [](auto & b) {
        put(b, 72, meta - 24);
        put(b, 80, 2);
        put(b, 64, 16);
        b.replace(meta - 24, 24, b.substr(meta, 24));
    });
    // Real files repeat head_dim with distinct wire types. Keep both values.
    for (uint32_t type : {1u, 100u}) {
        auto b = valid;
        put(b, 72, meta - 24);
        put(b, 80, 2);
        put(b, 64, 16);
        put(b, meta - 24, 1);
        put(b, meta - 16, type, 4);
        put(b, meta - 8, type == 1 ? UINT64_MAX : UINT64_C(0x3ff0000000000000));
        write(paths[0], b);
        catalog_ptr c(llama_rad1_open(paths[0]), llama_rad1_free);
        llama_rad1_metadata a, s;
        check(llama_rad1_get_metadata(c.get(), 0, &a) && llama_rad1_get_metadata(c.get(), 1, &s) &&
              a.type == type && s.type == 2 && std::string(a.key) == s.key && std::string(s.text) == "a" &&
              (type == 1 ? a.integer == -1 : a.real == 1.0), "mixed metadata types");
    }

    check_vocab(paths[0], paths[1]);
    std::unique_ptr<gguf_context, decltype(&gguf_free)> g(gguf_init_empty(), gguf_free);
    gguf_set_val_str(g.get(), "general.architecture", "llama");
    gguf_set_val_str(g.get(), "general.name", "gguf");
    gguf_set_val_str(g.get(), "tokenizer.ggml.model", "none");
    check(gguf_write_to_file(g.get(), paths[1], true), "write GGUF");
    check_gguf(llama_model_load_from_file(paths[1], params)); // GGUF named .rad
    check(!llama_rad1_open(paths[1]), "GGUF as RAD1");
    write(paths[0], valid);
    const char * unsplit[] = {paths[1], paths[0]};
    check_gguf(llama_model_load_from_splits(unsplit, 1, params));
    messages.clear();
    check(!llama_model_load_from_splits(unsplit, 2, params) && messages.find("invalid split count") != std::string::npos,
          "extra RAD1 path ignored on unsplit GGUF");
    file = std::tmpfile();
    check(file && gguf_write_to_file_ptr(g.get(), file, true), "write GGUF stream");
    std::rewind(file);
    check_gguf(llama_model_load_from_file_ptr(file, params));
    std::fclose(file);
    gguf_set_val_u16(g.get(), "split.count", 2);
    gguf_set_val_u16(g.get(), "split.no", 0);
    gguf_set_val_i32(g.get(), "split.tensors.count", 0);
    check(gguf_write_to_file(g.get(), paths[0], true), "write GGUF split 0");
    gguf_set_val_u16(g.get(), "split.no", 1);
    check(gguf_write_to_file(g.get(), paths[1], true), "write GGUF split 1");
    check_gguf(llama_model_load_from_splits(paths, 2, params));
    std::vector<const char *> too_many(size_t(UINT16_MAX) + 3, paths[1]);
    too_many[0] = paths[0];
    messages.clear();
    check(!llama_model_load_from_splits(too_many.data(), too_many.size(), params) &&
          messages.find("invalid split count") != std::string::npos, "split count narrowed to uint16_t");
    check(!llama_model_load_from_splits(paths, 1, params), "missing GGUF split");
    write(paths[1], valid);
    messages.clear();
    check(!llama_model_load_from_splits(paths, 2, params) && messages.find("RAD1 does not support split") != std::string::npos,
          "mixed-format split");
}

void inspect(const char * path) {
    catalog_ptr c(llama_rad1_open(path), llama_rad1_free);
    auto * r = c.get();
    llama_rad1_info h;
    check(llama_rad1_get_info(r, &h), "catalog open");
    auto params = llama_model_default_params();
    params.vocab_only = true;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(llama_model_load_from_file(path, params), llama_model_free);
    check(model != nullptr, "RAD1 vocab_only load");
    const auto * vocab = llama_model_get_vocab(model.get());
    check(vocab && llama_vocab_n_tokens(vocab) == int32_t(h.n_tokens) && llama_vocab_bos(vocab) == h.bos &&
          llama_vocab_eos(vocab) == h.eos && llama_vocab_eot(vocab) == h.eot && llama_vocab_pad(vocab) == h.pad &&
          llama_vocab_sep(vocab) == h.sep && llama_vocab_get_add_bos(vocab) == h.add_bos &&
          llama_vocab_get_add_eos(vocab) == h.add_eos, "RAD1 special token ids");
    const char * tmpl = llama_model_chat_template(model.get(), nullptr);
    check(tmpl && std::string(tmpl) == h.chat_template && !llama_model_chat_template(model.get(), "missing"), "RAD1 template");
    size_t n_planes = 0;
    for (size_t i = 0; i < h.n_tensors; ++i) {
        llama_rad1_tensor t;
        check(llama_rad1_get_tensor(r, i, &t) && *t.name && t.n_dims && t.n_planes, "tensor");
        for (size_t j = 0; j < t.n_planes; ++j) {
            llama_rad1_plane p;
            check(llama_rad1_get_plane(r, i, j, &p) && *p.role && p.bytes, "plane");
            ++n_planes;
        }
    }
    for (size_t i = 0; i < h.n_tokens; ++i) {
        const char * spelling;
        uint8_t type;
        check(llama_rad1_get_token(r, i, &spelling, &type) && spelling && type &&
              std::strcmp(llama_vocab_get_text(vocab, llama_token(i)), spelling) == 0 &&
              (type == 3) == llama_vocab_is_control(vocab, llama_token(i)), "token");
    }
    for (size_t i = 0; i < h.n_merges; ++i) {
        uint32_t left, right;
        check(llama_rad1_get_merge(r, i, &left, &right) && left < h.n_tokens && right < h.n_tokens, "merge");
    }
    std::cout << h.architecture << ',' << h.n_metadata << ',' << h.n_tensors << ',' << n_planes
              << ',' << h.n_tokens << ',' << h.n_merges << ',' << h.n_steps << ',' << std::strlen(h.chat_template) << '\n';
}

} // namespace

int main(int argc, char ** argv) {
    llama_log_set(capture, nullptr);
    try {
        self_test();
        for (int i = 1; i < argc; ++i) {
            inspect(argv[i]);
        }
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n' << messages;
        return 1;
    }
    return 0;
}
