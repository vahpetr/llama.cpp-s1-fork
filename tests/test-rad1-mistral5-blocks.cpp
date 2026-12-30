// [TAG_RAD1_BLOCKS] DIAG 0614. Text-only RAD1 Mistral 5 Nano CPU probe.
#include "rad1-mistral5-blocks.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

using namespace rad1_m5;
using clock_type = std::chrono::steady_clock;
using ids = std::vector<uint32_t>;

double elapsed(clock_type::time_point start) {
    return std::chrono::duration<double,std::milli>(clock_type::now()-start).count();
}

uint32_t parse(const std::string & input, uint32_t minimum, uint32_t maximum) {
    uint32_t n = 0;
    const auto * end = input.data()+input.size();
    const auto r = std::from_chars(input.data(),end,n);
    if (r.ec != std::errc{} || r.ptr != end || n < minimum || n > maximum) {
        throw std::invalid_argument("out-of-range or malformed number");
    }
    return n;
}

ids parse_ids(const std::string & s) {
    ids out;
    size_t i = 0;
    while (true) {
        const auto j = s.find(',',i);
        out.push_back(parse(s.substr(i,j-i),0,vocabulary_size-1));
        if (j == std::string::npos) {
            return out;
        }
        i = j+1;
    }
}

// Fixed Tekken pieces, not a general tokenizer or chat template.
ids fixture(const std::vector<std::string> & tokens) {
    ids out;
    for (const char * word : {"<s>", "The", "\xC4\xA0" "capital", "\xC4\xA0of",
                               "\xC4\xA0" "France", "\xC4\xA0is"}) {
        const auto it = std::find(tokens.begin(),tokens.end(),word);
        if (it == tokens.end()) {
            throw std::runtime_error("missing prompt piece");
        }
        out.push_back(uint32_t(it-tokens.begin()));
    }
    return out;
}

std::string piece(const std::string & input) {
    std::string out;
    for (size_t j = 0; j < input.size(); ++j) {
        const auto c = static_cast<unsigned char>(input[j]);
        if (c == 0xc4 && j+1 < input.size() && uint8_t(input[j+1]) == 0xa0) {
            out += ' ';
            ++j;
        } else if (c >= 32 && c < 127 && c != '"' && c != '\\') {
            out += char(c);
        } else {
            char escaped[5];
            std::snprintf(escaped,sizeof(escaped),"\\x%02x",unsigned(c));
            out += escaped;
        }
    }
    return out;
}

void run(int argc, char ** argv) {
    if (argc == 1) {
        block_selftest();
        std::puts("Mistral 5 Nano synthetic CPU blocks PASS");
        return;
    }
    bool cache_head = false, simd_mxfp4 = false;
    trunk_cache cache = trunk_cache::none;
    while (argc > 1 && std::strncmp(argv[1],"--",2) == 0) {
        const std::string flag(argv[1]);
        if (flag == "--cache-head" && !cache_head) {
            cache_head = true;
        } else if (flag == "--simd-mxfp4" && !simd_mxfp4) {
            simd_mxfp4 = true;
        } else if (flag == "--cache-trunk" && cache == trunk_cache::none) {
            cache = trunk_cache::gdp;
        } else if (flag == "--cache-all-trunk" && cache == trunk_cache::none) {
            cache = trunk_cache::all_fwht;
        } else {
            throw std::invalid_argument("unknown or conflicting option");
        }
        ++argv;
        --argc;
    }
    if (argc < 2 || argc > 5) {
        throw std::invalid_argument("usage: test-rad1-mistral5-blocks [--simd-mxfp4] [--cache-head] "
                                    "[--cache-trunk|--cache-all-trunk] MODEL.rad [ID[,ID...] [N_PREDICT [N_BLOCKS]]]");
    }
    const auto start = clock_type::now();
    std::ifstream input(argv[1],std::ios::binary);
    if (!input) {
        throw std::runtime_error("model open failed");
    }
    const rad1_reader catalog(input,"mistrallarge5");
    const auto & tokens = catalog.tokens();
    const ids prompt = argc > 2 ? parse_ids(argv[2]) : fixture(tokens);
    const auto predicted = argc > 3 ? parse(argv[3],1,2049) : 2;
    const auto depth = argc > 4 ? parse(argv[4],1,full_depth) : full_depth;
    const bool whole = depth == full_depth;
    if (cache_head && !whole) {
        throw std::invalid_argument("--cache-head requires 40 blocks");
    }
    if (prompt.size()+predicted-1 > 2049 || (!whole && predicted != 1)) {
        throw std::invalid_argument("max 2049 steps, partial stacks require N_PREDICT=1 and emit no logits");
    }
    session model(catalog,depth,cache_head,cache,simd_mxfp4);
    std::printf("Mistral 5 Nano CPU GGML blocks=%zu batch=1 cache_head=%d cache_trunk=%s simd_mxfp4=%d setup_ms=%.3f prompt_ids=",
                depth,int(cache_head),cache==trunk_cache::none ? "off" : cache==trunk_cache::gdp ? "gdp" : "all_fwht",
                int(simd_mxfp4),elapsed(start));
    for (size_t i = 0; i < prompt.size(); ++i) {
        std::printf("%s%u",i ? "," : "",prompt[i]);
    }
    std::printf(" prompt_pieces=\"");
    for (auto id : prompt) {
        std::printf("%s",piece(tokens.at(id)).c_str());
    }
    std::printf("\"");
#ifdef RAD1_M5_BLOCK_REFERENCE
    std::printf(" libref_check=on");
#endif
    std::puts("");
    std::fflush(stdout);
    uint32_t next = 0;
    uint64_t bytes = 0;
    double pp_ms = 0, ttft = 0, tg_ms = 0;
    size_t generated = 0;
    for (size_t i = 0; i < prompt.size()+predicted-1; ++i) {
        const uint32_t id = i < prompt.size() ? prompt[i] : next;
        const bool emit = whole && i+1 >= prompt.size();
        const auto begin = clock_type::now();
        auto z = model.step(id,emit);
        const double forward_ms = elapsed(begin);
        if (whole && (z.expert_calls != 280 || z.states != 32 || z.kv_rows != 8*(i+1))) {
            throw std::runtime_error("incomplete block execution");
        }
        bytes += z.bytes;
        if (emit) {
            const auto best = std::max_element(z.logits.begin(),z.logits.end());
            next = uint32_t(best-z.logits.begin());
            ++generated;
        }
        const double ms = elapsed(begin);
        if (i < prompt.size()) {
            pp_ms += forward_ms-z.head_ms;
            ttft += ms;
        } else {
            tg_ms += ms;
        }
        std::printf("step=%zu id=%u gdp=%zu kv_rows=%zu expert_pairs=%zu bytes=%llu streams=%016llx ms=%.3f",
                    i,id,z.states,z.kv_rows,z.expert_calls,(unsigned long long)z.bytes,
                    (unsigned long long)z.digest,ms);
        if (emit) {
            uint64_t digest = 14695981039346656037ull;
            for (float v : z.logits) {
                uint32_t u;
                std::memcpy(&u,&v,sizeof(u));
                digest = (digest ^ u)*1099511628211ull;
            }
            const float best = z.logits[next];
            z.logits[next] = -std::numeric_limits<float>::infinity();
            const auto second = std::max_element(z.logits.begin(),z.logits.end());
            std::printf(" head_ms=%.3f logits=%016llx next=%u piece=\"%s\" logit=%.9g second=%u margin=%.9g",
                        z.head_ms,(unsigned long long)digest,next,piece(tokens[next]).c_str(),best,
                        unsigned(second-z.logits.begin()),best-*second);
        }
        std::puts("");
        std::fflush(stdout);
        if (emit && next == 2 && tokens[next] == "</s>") {
            break;
        }
    }
    if (whole) {
        std::printf("PP=%zu TG=%zu TTFT_ms=%.3f pp_tps=%.6f",prompt.size(),generated,ttft,1000*prompt.size()/pp_ms);
        if (generated >= 2) {
            std::printf(" tg_steps=%zu tg_tps=%.6f",generated-1,1000*(generated-1)/tg_ms);
        }
        std::printf(" read_bytes=%llu includes_weight_io=1\n",(unsigned long long)bytes);
    }
}

} // namespace

int main(int argc, char ** argv) {
    try {
        run(argc,argv);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr,"%s\n",e.what());
        return 1;
    }
}
