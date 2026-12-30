// [TAG_RAD1_TEXT] DIAG 0618. Host-side text I/O shared by the two HIP probes.
#pragma once

#include "rad1-catalog.h"
#include "rad1-text.h"

#include <chrono>
#include <cstdio>
#include <optional>
#include <stdexcept>

namespace rad1_cli {

struct prompt {
    std::string_view input;
    std::optional<rad1_text> tokenizer;

    // Keep a view into argv. A literal leading "--" uses --prompt=TEXT so
    // a missing argument cannot silently consume the next option.
    void set(std::string_view text, bool attached = false) {
        if (!input.empty() || text.empty() || (!attached && text.substr(0,2) == "--")) {
            throw std::invalid_argument("expected one nonempty --prompt TEXT or --prompt=TEXT");
        }
        input = text;
    }

    // Work on the validated vocabulary before sizing the device or issuing
    // any HIP calls. The time to construct the BPE tables belongs to setup.
    template<class T>
    void encode(const rad1_reader & reader, std::vector<T> & ids, size_t limit) {
        if (input.empty()) {
            return;
        }
        const auto & v = reader.vocab();
        tokenizer.emplace(reader);
        const auto start = std::chrono::steady_clock::now();
        const auto encoded = tokenizer->encode(input);
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
        if (encoded.size() <= size_t(v.add_bos) || encoded.size() > limit) {
            throw std::invalid_argument("encoded prompt is empty or exceeds the supported prefix");
        }
        uint64_t hash = 14695981039346656037ull;
        for (size_t i = 0; i < encoded.size(); ++i) {
            const auto id = encoded[i];
            const auto type = v.types.at(size_t(id));
            // Only ordinary and model-defined text pieces after the optional BOS.
            const bool bos = i == 0 && v.add_bos;
            if (bos ? id != v.bos : (type != 1 && type != 4) || tokenizer->is_eog(id)) {
                throw std::runtime_error("unexpected control ID in plain prompt");
            }
            hash = (hash^uint32_t(id))*1099511628211ull;
        }
        ids.assign(encoded.begin(),encoded.end());
        std::printf("prompt_tokens=%zu add_bos=%d prompt_hash=%016llx encode_s=%.6f\n",
                    ids.size(),int(v.add_bos),(unsigned long long)hash,seconds);
    }
};

// Decoder output is valid UTF-8. Also escape C1 controls and the Unicode
// line separators so a generated response occupies exactly one log row.
inline std::string json_string(std::string_view text) {
    std::string out = "\"";
    constexpr char hex[] = "0123456789abcdef";
    for (size_t i = 0; i < text.size(); ++i) {
        unsigned char c = text[i];
        if (c == 0xc2 && i+1 < text.size() && uint8_t(text[i+1]) < 0xa0) {
            c = text[++i];
        } else if (text.substr(i,3) == "\xe2\x80\xa8" || text.substr(i,3) == "\xe2\x80\xa9") {
            out += uint8_t(text[i+2]) == 0xa8 ? "\\u2028" : "\\u2029";
            i += 2;
            continue;
        } else if (c >= 0x80) {
            out += text[i];
            continue;
        }
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 32 || c >= 127) {
                    out += "\\u00";
                    out += hex[c>>4];
                    out += hex[c&15];
                } else {
                    out += char(c);
                }
        }
    }
    return out+'"';
}

// One decoder per response, independent of retained device weights. The
// stream omits BOS and control pieces, and drains split UTF-8 at EOG.
struct response {
    std::optional<rad1_text::stream> decoder;
    std::string text;

    explicit response(const prompt & p) {
        if (p.tokenizer) {
            decoder.emplace(p.tokenizer->decoder());
        }
    }

    bool push(int32_t id) {
        text += decoder->push(id);
        return decoder->stopped();
    }

    void report(size_t run) {
        if (decoder) {
            text += decoder->flush();
            std::printf("response={\"run\":%zu,\"text\":%s,\"finish_reason\":\"%s\"}\n",
                        run,json_string(text).c_str(),decoder->stopped() ? "eog" : "length");
        }
    }
};

} // namespace rad1_cli
