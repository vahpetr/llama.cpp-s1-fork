/* media_req.h -- shared multipart/JSON body normalization, base64 output encoding, and SSE
 * preview/progress/error helpers for the media generation handlers (images.cpp, videos.cpp,
 * audio_gen.cpp). */
#pragma once

#include "http.h"
#include "oai.h"

#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <string>
#include <vector>

namespace rad {
namespace server {

/* Maximum decoded source image pixels before model-specific caps (images.cpp, shapes.cpp). */
inline constexpr int64_t kMaxSourcePixels = (int64_t)1 << 26;

/* True when object `o` has a non-null field `k`. */
inline bool has_nonnull(const json& o, const char* k) {
    return o.contains(k) && !o[k].is_null();
}

/* Optional string field: 0 absent/null, 1 string stored in `*out`, -1 wrong type. */
inline int opt_media_str(const json& body, const char* k, std::string* out) {
    if (!has_nonnull(body, k)) return 0;
    if (!body[k].is_string()) return -1;
    *out = body[k].get<std::string>();
    return 1;
}

/* A JSON number, or a string holding one (multipart form fields arrive as text). */
inline bool json_or_str_num(const json& v, double* out) {
    if (v.is_number()) { *out = v.get<double>(); return std::isfinite(*out); }
    if (!v.is_string()) return false;
    const std::string& s = v.get_ref<const std::string&>();
    if (s.empty() || std::isspace((unsigned char)s[0]) || s[0] == '+') return false;
    char* e = nullptr;
    errno = 0;
    *out = std::strtod(s.c_str(), &e);
    return e == s.c_str() + s.size() && errno != ERANGE && std::isfinite(*out);
}

/* "1344x768" -> (1344, 768); false for anything else. */
inline bool parse_size(const std::string& s, int64_t* w, int64_t* h) {
    const size_t x = s.find_first_of("xX");
    if (x == std::string::npos || x == 0 || x + 1 >= s.size()) return false;
    if (s[0] < '0' || s[0] > '9' || s[x + 1] < '0' || s[x + 1] > '9') return false;
    char* e = nullptr;
    errno = 0;
    *w = std::strtoll(s.c_str(), &e, 10);
    if (errno == ERANGE || e != s.c_str() + x) return false;
    errno = 0;
    *h = std::strtoll(s.c_str() + x + 1, &e, 10);
    return errno != ERANGE && e == s.c_str() + s.size() && *w > 0 && *h > 0;
}

/* Bounded JSON parse for a multipart form field holding JSON text. */
inline bool parse_form_json(const std::string& data, json* out) {
    bool over = false, deep = false;
    json v = parse_json_bounded(data, 0, &over, &deep);
    if (v.is_discarded() || over || deep) return false;
    *out = std::move(v);
    return true;
}

/* Convert a multipart text field to int64, double, or bool when valid; otherwise keep as string. */
inline json form_to_int(const std::string& v) {
    if (v.empty()) return json(v);
    const bool lead_ok = v[0] == '-' ? (v.size() > 1 && v[1] >= '0' && v[1] <= '9')
                                     : (v[0] >= '0' && v[0] <= '9');
    if (!lead_ok) return json(v);
    char* e = nullptr;
    errno = 0;
    const long long x = std::strtoll(v.c_str(), &e, 10);
    return (errno != ERANGE && e == v.c_str() + v.size()) ? json(x) : json(v);
}

inline json form_to_double(const std::string& v) {
    if (v.empty() || std::isspace((unsigned char)v[0]) || v[0] == '+') return json(v);
    char* e = nullptr;
    errno = 0;
    const double x = std::strtod(v.c_str(), &e);
    return (errno != ERANGE && e == v.c_str() + v.size() && std::isfinite(x)) ? json(x) : json(v);
}

inline json form_to_bool(const std::string& v) {
    if (v == "true" || v == "1") return json(true);
    if (v == "false" || v == "0") return json(false);
    return json(v);
}

/* Extract an image URL from a JSON string, `{image_url: "..."}`, or `{image_url: {url: "..."}}`. */
inline bool extract_image_url(const json& v, std::string* u) {
    if (v.is_string()) { *u = v.get<std::string>(); return true; }
    if (v.is_object() && v.contains("image_url")) {
        const json& iu = v["image_url"];
        if (iu.is_string()) { *u = iu.get<std::string>(); return true; }
        if (iu.is_object() && iu.contains("url") && iu["url"].is_string()) {
            *u = iu["url"].get<std::string>();
            return true;
        }
    }
    return false;
}

/* Base64 output encoders for generated media buffers. */
inline std::string encode_b64_output(const void* data, size_t n) {
    return base64_encode(data, n);
}
inline std::string encode_b64_output(const std::vector<uint8_t>& bytes) {
    return base64_encode(bytes.data(), bytes.size());
}
inline std::string encode_b64_output(const std::string& bytes) {
    return base64_encode(bytes.data(), bytes.size());
}

/* SSE response setup and named event formatting for streaming previews, audio deltas and errors. */
inline void init_sse_response(HttpResponse* res) {
    res->status = 200;
    res->content_type = "text/event-stream";
    res->set_header("Cache-Control", "no-cache");
}

inline std::string sse_named_event(const std::string& type, const json& ev) {
    return "event: " + type + "\ndata: " + json_dump(ev) + "\n\n";
}

inline std::string sse_typed_event(const json& ev) {
    return sse_named_event(ev["type"].get<std::string>(), ev);
}

inline std::string sse_error_event(const char* event_type, int status, const std::string& msg,
                                   const char* fallback_msg = nullptr) {
    json ev;
    ev["type"] = event_type;
    ev["error"] = json{
        { "message", (!msg.empty() || !fallback_msg) ? msg : std::string(fallback_msg) },
        { "type", status == RAD_E_INVAL ? "invalid_request_error" : "server_error" } };
    return sse_named_event(event_type, ev);
}

}  /* namespace server */
}  /* namespace rad */
