// [TAG_RAD1_LOADER] Synthetic and real-file tests of the public interface.
#include "llama.h"
#include "rad1-fixture.h"

#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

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

void self_test() {
    fixture_files files;
    const char * paths[] = {files.first.c_str(), files.second.c_str()};
    const auto valid = fixture();
    write(paths[0], valid);
    check_catalog(paths[0]); // RAD1 inside a file named .gguf
    auto params = llama_model_default_params();
    params.vocab_only = true;
    messages.clear();
    check(!llama_model_load_from_file(paths[0], params) && messages.find("RAD1 v2 inference") != std::string::npos,
          "unexpected RAD1 model");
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

    std::unique_ptr<gguf_context, decltype(&gguf_free)> g(gguf_init_empty(), gguf_free);
    gguf_set_val_str(g.get(), "general.architecture", "llama");
    gguf_set_val_str(g.get(), "general.name", "gguf");
    gguf_set_val_str(g.get(), "tokenizer.ggml.model", "none");
    check(gguf_write_to_file(g.get(), paths[1], true), "write GGUF");
    check_gguf(llama_model_load_from_file(paths[1], params)); // GGUF named .rad
    check(!llama_rad1_open(paths[1]), "GGUF as RAD1");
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
        check(llama_rad1_get_token(r, i, &spelling, &type) && spelling && type, "token");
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
