// [TAG_RAD1_CATALOG] Standalone CPU checks. No Radiance or llama runtime required.
#include "rad1-catalog.h"

#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {

constexpr size_t meta = 288, dir = 312, planes = 584, enc = 616, vocab = 1184;
constexpr size_t profile = vocab + 192;
constexpr size_t data_start = 2u << 20;

void put(std::string & bytes, size_t pos, uint64_t value, size_t width = 8) {
    for (size_t j = 0; j < width; ++j) {
        bytes.at(pos + j) = char(value >> (j * 8));
    }
}

// One expert, two slots. Three u4 codes per row take two bytes, including
// the unused high nibble, so two rows occupy four bytes, not three.
std::string fixture() {
    std::string b(data_start + 4096 + 4, '\0');
    b.replace(0, 4, "RAD1");
    put(b, 4, 2, 4);
    put(b, 8, b.size());
    put(b, 16, 1);
    put(b, 24, 1);
    put(b, 56, 248);
    put(b, 64, 32);
    put(b, 72, meta);
    put(b, 80, 1);
    put(b, 88, dir);
    put(b, 96, 2);
    put(b, 104, planes);
    put(b, 112, 2);
    put(b, 120, enc);
    put(b, 128, 1);
    put(b, 136, vocab);
    put(b, 144, 192);
    put(b, 152, profile);
    put(b, 160, 1);
    put(b, 168, data_start);
    put(b, 176, b.size() - data_start);
    b.replace(249, 4, "test");
    b.replace(254, 1, "a");
    b.replace(256, 1, "b");
    b.replace(258, 3, "a\nb");
    put(b, meta, 1);
    put(b, meta + 8, 2, 4);
    put(b, meta + 16, 6);
    for (size_t i = 0; i < 2; ++i) {
        const size_t row = dir + 136*i;
        const size_t base = data_start + 4096*i;
        put(b, row, 6 + 2*i);
        put(b, row + 28, 2, 4);
        put(b, row + 32, 2);
        put(b, row + 40, 3);
        put(b, row + 88, i, 4);
        put(b, row + 92, 1, 4);
        put(b, row + 96, i);
        put(b, row + 104, base);
        put(b, row + 112, 4);
        put(b, planes + 16*i, base);
        put(b, planes + 16*i + 8, 4);
        b.replace(base, 4, "ABCD");
    }
    b.replace(enc, 5, "plain");
    put(b, enc + 48, 1, 4);
    b.replace(enc + 56, 5, "codes");
    put(b, enc + 80, 19, 4);
    put(b, enc + 88, 1);
    put(b, enc + 96, 1);
    put(b, vocab, 1, 4);
    put(b, vocab + 4, 2, 4);
    put(b, vocab + 8, 1, 4);
    put(b, vocab + 12, 1, 4);
    put(b, vocab + 16, vocab + 128);
    put(b, vocab + 32, vocab + 144);
    put(b, vocab + 40, vocab + 152);
    put(b, vocab + 48, vocab + 160);
    put(b, vocab + 60, 1, 4);
    put(b, vocab + 88, 10);
    put(b, vocab + 128, 6);
    put(b, vocab + 136, 8);
    put(b, vocab + 144, 1, 1);
    put(b, vocab + 145, 3, 1);
    put(b, vocab + 156, 1, 4);
    put(b, vocab + 160, 32, 4);
    put(b, profile + 8, 0x3f800000u, 4); // layer 0, expert 0, share 1.0
    return b;
}

// [TAG_RAD1_TEXT] Keep wire fields after the front-table buffer goes away.
void vocab_test(std::string b) {
    put(b, 64, meta - 248);
    b.replace(262, 23, "generation.eos_token_id");
    put(b, meta, 14);
    put(b, meta + 16, 10);
    b.replace(258, 3, "1 0");
    put(b, vocab + 64, 1, 4);
    put(b, vocab + 76, UINT32_MAX, 4);
    put(b, vocab + 80, 1, 4);
    put(b, vocab + 88, 8);
    put(b, vocab + 96, 1);
    put(b, vocab + 164, 3, 4);
    put(b, vocab + 168, 6);
    put(b, vocab + 176, 8);
    put(b, vocab + 184, UINT64_MAX);
    std::istringstream input(b);
    rad1_reader r(input, "test");
    const auto & v = r.vocab();
    const auto & s = v.steps.at(0);
    if (v.types != std::vector<uint8_t>{1, 3} || v.eos_ids != std::vector<int32_t>{1, 0} ||
            v.bos != 0 || v.eos != 1 || v.eot != 1 || v.pad != 0 || v.unk != 0 || v.sep != -1 ||
            !v.add_bos || v.add_eos || !v.ignore_merges || v.chat_template != "b" ||
            v.steps.size() != 1 || s.kind != 32 || s.flags != 3 || s.arg0 != "a" || s.arg1 != "b" || s.iarg != -1) {
        throw std::runtime_error("incorrect RAD1 vocabulary");
    }
    for (const char * bad : {"   ", "1 2", "1,0", "-1 ", "1x0"}) {
        b.replace(258, 3, bad);
        std::istringstream invalid(b);
        try {
            rad1_reader rejected(invalid, "test");
        } catch (const std::runtime_error & e) {
            if (std::string(e.what()).find("generation.eos_token_id") != std::string::npos) {
                continue;
            }
            throw;
        }
        throw std::runtime_error("accepted invalid RAD1 stop list");
    }
}

void self_test() {
    const auto valid = fixture();
    vocab_test(valid);
    std::istringstream input(valid);
    std::ostringstream dump;
    inspect_rad1(input, &dump);
    const auto result = dump.str();
    for (const char * expected : {
            "H\t2\t2101252\t74657374\t74657374\t\t\t\t1\t2\t2\t1\n",
            "M\t74657374\t2\t61\n", "E\t706c61696e\t\t1\t636f646573\t19\t0\t1\t1\t0\t0\n",
            "D\t62\t\t\t0\t2\t2\t3\t0\t0\t1\t1\t1\t2101248\t4\t2101248\t4\n",
            "V\t1\t2\t1\t1\t0\t1\t0\t0\t0\t0\t0\t0\t0\t610a62\n",
            "T\t1\t61\nT\t3\t62\nB\t0\t1\nS\t32\t0\t\t\t0\n",
            "X\t1\t0\t41424344\t41424344\nP\t0\t0\t1065353216\n"}) {
        if (result.find(expected) == std::string::npos) {
            throw std::runtime_error(std::string("missing fixture row ") + expected);
        }
    }

    // [TAG_RAD1_CPU] Names are resolved in request order. Read a full plane,
    // not the packed size inferred from the product of the dimensions.
    const auto matrices = load_rad1(input, "test", {"b", "a"});
    const auto & b0 = matrices.at(0);
    const auto & codes = b0.planes.at(0);
    if (b0.name != "b" || b0.rows != 2 || b0.cols != 3 || b0.slot != 1 || b0.scheme != "plain" ||
            codes.role != "codes" || codes.dtype != 19 || codes.offset != data_start + 4096 ||
            codes.data != std::vector<uint8_t>{'A', 'B', 'C', 'D'} || matrices.at(1).slot != 0) {
        throw std::runtime_error("incorrect selected matrix");
    }

    size_t negatives = 0;
    auto reject_selection = [&](const std::string & bytes, const char * arch,
                                const std::vector<std::string> & names, const char * reason) {
        std::istringstream bad(bytes);
        try {
            load_rad1(bad, arch, names);
        } catch (const std::runtime_error & e) {
            if (std::string(e.what()).find(reason) != std::string::npos) {
                ++negatives;
                return;
            }
            throw;
        }
        throw std::runtime_error(std::string("accepted invalid selection, expected ") + reason);
    };
    reject_selection(valid, "other", {"a"}, "architecture");
    reject_selection(valid, "test", {"c"}, "missing");
    reject_selection(valid, "test", {"b", "b"}, "duplicate");
    reject_selection(valid, "test", {}, "selection");
    auto rank_one = valid;
    put(rank_one, dir + 28, 1, 4);
    put(rank_one, dir + 32, 7);
    reject_selection(rank_one, "test", {"a"}, "not a matrix");
    // [TAG_RAD1_BLOCKS] Metadata, 1-D and 3-D views and bounded lazy reads.
    auto mixed = rank_one;
    put(mixed, dir + 136 + 28, 3, 4);
    put(mixed, dir + 136 + 40, 1);
    put(mixed, dir + 136 + 48, 3);
    std::istringstream indexed(mixed);
    rad1_reader reader(indexed, "test");
    if (indexed.tellg() != std::streamoff(data_start) || !reader.has_metadata("test") ||
            reader.has_metadata("missing") || reader.str("test") != "a" ||
            reader.info("a").shape != std::vector<uint64_t>{7} ||
            reader.info("b").shape != std::vector<uint64_t>{2, 1, 3} ||
            reader.info("b").planes[0].bytes != 4 || !reader.info("b").planes[0].data.empty() ||
            reader.tokens() != std::vector<std::string>{"a", "b"} || reader.merges().size() != 1 ||
            reader.slice("a", 0, 1, 2) != std::vector<uint8_t>{'B', 'C'} ||
            reader.load("b").planes[0].data != codes.data) {
        throw std::runtime_error("incorrect RAD1 lazy reader");
    }
    for (const auto & bad : std::vector<std::vector<uint64_t>>{
            {1, 0, 1}, {0, 0, 0}, {0, UINT64_MAX, 1}, {0, 3, 2}, {0, 0, 129u << 20}}) {
        try {
            reader.slice("b", size_t(bad[0]), bad[1], size_t(bad[2]));
        } catch (const std::runtime_error &) {
            ++negatives;
            continue;
        }
        throw std::runtime_error("accepted invalid plane slice");
    }
    auto bad_vocab = valid;
    put(bad_vocab, vocab + 60, 2, 4);
    reject_selection(bad_vocab, "test", {"a"}, "special token");
    auto reject = [&](const char * reason, auto mutate) {
        auto b = valid;
        mutate(b);
        std::istringstream bad(b);
        try {
            inspect_rad1(bad, nullptr);
        } catch (const std::runtime_error & e) {
            if (std::string(e.what()).find(reason) != std::string::npos) {
                ++negatives;
                return;
            }
            throw;
        }
        throw std::runtime_error(std::string("accepted invalid fixture, expected ") + reason);
    };
    reject("signature",       [](auto & b) { b.replace(0, 4, "GGUF"); });
    reject("version",         [](auto & b) { put(b, 4, 3, 4); });
    reject("truncated header",[](auto & b) { b.resize(16); });
    reject("truncated file",  [](auto & b) { b.pop_back(); });
    reject("table out",       [](auto & b) { put(b, 88, data_start); });
    reject("table out",       [](auto & b) { put(b, 80, UINT64_MAX / 24 + 1); });
    reject("overlapping",     [](auto & b) { put(b, 104, dir); });
    reject("duplicate",       [](auto & b) { put(b, dir + 136, 6); });
    reject("overflow",        [](auto & b) { put(b, dir + 32, INT64_MAX); });
    reject("expert sequence", [](auto & b) { put(b, dir + 136 + 88, 2, 4); });
    reject("tensor out",      [](auto & b) { put(b, dir + 104, UINT64_MAX - 4095); });
    reject("plane range",     [](auto & b) { put(b, dir + 96, UINT64_MAX); });
    reject("plane out",       [](auto & b) { put(b, planes, data_start + 256); });
    reject("plane byte",      [](auto & b) { put(b, planes + 8, 3); });
    reject("unknown encoding",[](auto & b) { b.replace(enc, 5, "alien"); });
    reject("encoding label",  [](auto & b) { b.replace(enc, 24, 24, 'A'); });
    reject("dtype",           [](auto & b) { put(b, enc + 80, 999, 4); });
    reject("metadata type",   [](auto & b) { put(b, meta + 8, 3, 4); });
    reject("string offset",   [](auto & b) { put(b, vocab + 88, 32); });
    reject("table out",       [](auto & b) { put(b, vocab + 16, data_start); });
    reject("special token",   [](auto & b) { put(b, vocab + 60, 2, 4); });
    reject("merge ID",        [](auto & b) { put(b, vocab + 152, 2, 4); });
    reject("profile ID",      [](auto & b) { put(b, profile, UINT32_MAX, 4); });
    reject("profile ID",      [](auto & b) { put(b, profile, 1u << 20, 4); });
    reject("profile ID",      [](auto & b) { put(b, profile + 4, UINT32_MAX, 4); });
    reject("profile ID",      [](auto & b) { put(b, profile + 4, 1u << 20, 4); });
    std::cout << "RAD1 v2 fixture passed, rejected " << negatives << " invalid files\n";
}

} // namespace

int main(int argc, char ** argv) {
    try {
        if (argc == 1) {
            self_test();
            return 0;
        }
        const bool dump = argc > 1 && std::string(argv[1]) == "--dump";
        if (argc != (dump ? 3 : 2)) {
            std::cerr << "usage: test-rad1 [ [--dump] FILE ]\n";
            return 2;
        }
        std::ios::sync_with_stdio(false);
        std::ifstream input(argv[argc - 1], std::ios::binary);
        if (!input) {
            throw std::runtime_error("cannot open file for reading");
        }
        inspect_rad1(input, dump ? &std::cout : nullptr);
        if (!dump) {
            std::cout << "RAD1 v2 catalog and samples OK\n";
        }
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "RAD1: " << e.what() << '\n';
        return 1;
    }
}
