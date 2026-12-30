/* oai_priv.h -- internal JSON/session helpers shared by oai.cpp, oai_anthropic.cpp and
 * oai_responses.cpp. */
#pragma once

#include "oai.h"
#include "rad_internal.h"

#include <climits>
#include <cstdint>
#include <string>

namespace rad {
namespace server {

template <size_t N>
inline bool in_list(const char* const (&list)[N], const std::string& k) {
    for (const char* s : list) if (k == s) return true;
    return false;
}

/* Typed optional JSON field extractors that refuse wrong types rather than coercing: absent or
 * null leaves `*out` untouched and returns true. */
inline bool opt_num(const json& b, const char* k, double* out, ApiError* err) {
    auto it = b.find(k);
    if (it == b.end() || it->is_null()) return true;
    if (!it->is_number()) { *err = err_bad(k, "expected a number"); return false; }
    *out = it->get<double>();
    return true;
}

inline bool opt_int(const json& b, const char* k, int64_t* out, ApiError* err) {
    auto it = b.find(k);
    if (it == b.end() || it->is_null()) return true;
    if (!it->is_number_integer()) { *err = err_bad(k, "expected an integer"); return false; }
    const bool fits = it->is_number_unsigned()
                          ? it->get<uint64_t>() <= (uint64_t)INT32_MAX
                          : it->get<int64_t>() >= INT32_MIN && it->get<int64_t>() <= INT32_MAX;
    if (!fits) {
        *err = err_bad(k, "must fit in a 32-bit signed integer, got " + it->dump());
        return false;
    }
    *out = it->get<int64_t>();
    return true;
}

inline bool opt_bool(const json& b, const char* k, bool* out, ApiError* err) {
    auto it = b.find(k);
    if (it == b.end() || it->is_null()) return true;
    if (!it->is_boolean()) { *err = err_bad(k, "expected a boolean"); return false; }
    *out = it->get<bool>();
    return true;
}

inline bool opt_str(const json& o, const char* k, std::string* out, ApiError* err,
                    const char* param = nullptr) {
    auto it = o.find(k);
    if (it == o.end() || it->is_null()) return true;
    if (!it->is_string()) { *err = err_bad(param ? param : k, "expected a string"); return false; }
    *out = it->get<std::string>();
    return true;
}

/* Compatibility shims for existing call sites. */
inline bool get_int(const json& b, const char* k, int64_t* out, ApiError* err) {
    return opt_int(b, k, out, err);
}
inline bool get_bool(const json& b, const char* k, bool* out, ApiError* err) {
    return opt_bool(b, k, out, err);
}
inline bool member_str(const json& o, const char* k, const char* param, std::string* out,
                       ApiError* err) {
    return opt_str(o, k, out, err, param);
}

inline std::string session_label_of(const std::string& s) {
    std::string t = log_sanitize(s);
    constexpr size_t kMax = 128;
    if (t.size() <= kMax) return t;
    size_t cut = kMax;
    while (cut > 0 && ((unsigned char)t[cut] & 0xC0) == 0x80) --cut;
    return t.substr(0, cut);
}

/* Internal DOM-based entry points avoiding JSON dump + re-parse round-trips between API
 * translation layers, infill, and the chat/completion parsers. */
int parse_chat_request_json(const json& b, const OaiDeps& d, const OaiLimits& lim,
                            OaiRequest* out, ApiError* err);
int parse_completion_request_json(const json& b, const OaiDeps& d, const OaiLimits& lim,
                                  OaiRequest* out, ApiError* err, bool native = false);
int anthropic_to_chat_json(const json& b, const OaiLimits& lim, json* chat,
                           std::string* label, ApiError* err,
                           bool* context_management = nullptr);
int responses_to_chat_json(const json& b, const OaiLimits& lim, json* chat,
                           std::string* echo, ApiError* err,
                           std::map<std::string, std::pair<std::string, std::string>>* ns = nullptr);

/* Direct JSON-value logprobs builders avoiding stringify + re-parse round-trips in server.cpp. */
json logprobs_content_json(const LogprobEntry* e, size_t n);
json logprobs_legacy_json(const LogprobEntry* e, size_t n, size_t offset);

}  /* namespace server */
}  /* namespace rad */
