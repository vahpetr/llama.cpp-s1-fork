// [TAG_RAD1_BLOCKS] DIAG 0614. Offline token-ID prompt, greedy decode, CPU only.
#include "rad1-flashnext.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace {
using namespace q38;
using clock_type = std::chrono::steady_clock;

// Logical bytes returned through the validated reader, not physical disk I/O.
struct metered_file : std::filebuf {
    uint64_t bytes = 0;
    std::streamsize xsgetn(char * dst, std::streamsize n) override {
        const auto count = std::filebuf::xsgetn(dst, n);
        bytes += uint64_t(count);
        return count;
    }
};

double elapsed(clock_type::time_point t) {
    return std::chrono::duration<double>(clock_type::now()-t).count();
}

int number(const std::string & s) {
    require(!s.empty() && s.size() <= 6 && s.find_first_not_of("0123456789") == std::string::npos,
            "expected an unsigned decimal");
    return std::stoi(s);
}

void report(int step, const rad1_reader & reader, int id, const floats & logits) {
    std::printf("step=%d id=%d logit=%.8g logits_hash=%016llx piece=\"", step, id, logits[id],
                (unsigned long long)fingerprint(logits));
    for (unsigned char c : piece(reader.tokens()[id])) {
        if (c < 32 || c >= 127 || c == '"' || c == '\\') {
            std::printf("\\x%02x", unsigned(c));
        } else {
            std::putchar(c);
        }
    }
    std::puts("\"");
    std::fflush(stdout);
}
} // namespace

int main(int argc, char ** argv) try {
    if (argc == 1) {
        flashnext_fixture();
        std::puts("Flash-Next CPU fixture passed");
        return 0;
    }
    int depth = layers, count = 1;
    bool trace = false, check = false, cache = false, head = false, hc = false;
    std::vector<int> ids{9419}; // Hello
    const char * path = nullptr;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--layers" && i+1 < argc) {
            depth = number(argv[++i]);
        } else if (arg == "--generate" && i+1 < argc) {
            count = number(argv[++i]);
        } else if (arg == "--ids" && i+1 < argc) {
            std::string s(argv[++i]);
            require(!s.empty() && s.back() != ',', "empty token");
            std::istringstream input(s);
            ids.clear();
            while (std::getline(input, s, ',')) {
                ids.push_back(number(s));
            }
        } else if (arg == "--check") {
            check = true;
        } else if (arg == "--trace") {
            trace = true;
        } else if (arg == "--cache-trunk") {
            cache = true;
        } else if (arg == "--cache-head") {
            head = true;
        } else if (arg == "--cache-hc") {
            hc = true;
        } else if (!path && !arg.empty() && arg[0] != '-') {
            path = argv[i];
        } else {
            throw std::invalid_argument("usage: [--layers N] [--ids i,j,...] [--generate N] "
                                        "[--check] [--trace] [--cache-trunk] [--cache-head] [--cache-hc] MODEL");
        }
    }
    require(path && count >= 1 && (depth == layers || count == 1) &&
            ids.size() <= 64 && ids.size()+count-1 <= max_context, "invalid model, depth, batch or length");
    auto start = clock_type::now();
    metered_file file;
    require(file.open(path, std::ios::in | std::ios::binary) != nullptr, "cannot open RAD1 model");
    std::istream input(&file);
    const rad1_reader reader(input, "qwen4exp");
    check_model(reader);
    session live(reader, depth, cache, head, hc);
    const double open = elapsed(start);
    const uint64_t catalog = file.bytes;
    const size_t vocab = reader.tokens().size();
    start = clock_type::now();
    auto result = live.forward(ids, trace);
    const double prefill = elapsed(start);
    const double pp = prefill-live.head_seconds;
    int id = depth == layers ? greedy(result, vocab) : -1;
    const double ttft = elapsed(start);
    const auto prompt_bytes = file.bytes-catalog;
    std::printf("cpu_layers=%d prompt=%zu catalog_s=%.6f prefill_s=%.6f output_hash=%016llx routes=%016llx\n",
                depth, ids.size(), open, prefill, (unsigned long long)fingerprint(result),
                (unsigned long long)live.route_hash);
    std::printf("catalog_bytes=%llu prompt_read_bytes=%llu u5_cache_bytes=%llu u5_pack_s=%.6f head_s=%.6f\n",
                (unsigned long long)catalog, (unsigned long long)prompt_bytes, (unsigned long long)live.cache_bytes,
                live.packed_seconds, live.head_seconds);
    std::printf("lm_cache_bytes=%llu lm_pack_s=%.6f hc_read_s=%.6f\n",
                (unsigned long long)(live.lm ? live.lm->size() : 0), live.head_pack_seconds, live.mixer_seconds);
    std::printf("hc_cache_bytes=%llu hc_pack_s=%.6f\n", (unsigned long long)live.mixer_bytes(),
                live.mixer_pack_seconds);
    std::fflush(stdout);
    std::unique_ptr<session> replay;
    if (check) {
        check_protected(reader);
        replay = std::make_unique<session>(reader, depth);
        floats last;
        for (int token : ids) {
            last = replay->forward({token}, false);
        }
        require(replay->same_state(live) && result == last, "prefill vs incremental replay mismatch");
        std::puts("replay=exact state=equal routes=equal protected_bf16_pairs=10");
    }
    if (depth == layers) {
        double decode = 0, packing = 0, lm_seconds = 0, hc_seconds = 0;
        uint64_t read = 0;
        int n = 0;
        for (; n < count;) {
            report(n++, reader, id, result);
            if (n == count || id == eos_id || id == 248046) {
                break;
            }
            const auto before = file.bytes;
            const int previous = id;
            start = clock_type::now();
            result = live.forward({previous}, trace);
            id = greedy(result, vocab);
            decode += elapsed(start);
            read += file.bytes-before;
            packing += live.packed_seconds;
            lm_seconds += live.head_seconds;
            hc_seconds += live.mixer_seconds;
            if (check) {
                auto ref = replay->forward({previous}, false);
                require(ref == result && replay->same_state(live), "incremental replay mismatch");
            }
        }
        std::printf("ttft_s=%.6f pp_s=%.6f pp_tps=%.6f tg_steps=%d tg_s=%.6f tg_read_bytes=%llu "
                    "tg_u5_pack_s=%.6f tg_head_s=%.6f tg_hc_read_s=%.6f", ttft, pp, ids.size()/pp, n-1, decode,
                    (unsigned long long)read, packing, lm_seconds, hc_seconds);
        if (n > 1) {
            std::printf(" tg_tps=%.6f", (n-1)/decode);
        }
        std::puts("");
    }
#ifdef RAD1_FLASHNEXT_REF
    std::puts("Radiance CPU operation checks passed (timing includes reference)");
#endif
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "Flash-Next: %s\n", e.what());
    return 1;
}
