#include "oai_priv.h"
#include "documents.h"
#include "http.h"
#include "json_partial.h"
#include "rad_internal.h"
#include "mm/processor.h"
#include "server/adapters/nemotron35.h"

#include "util/json.h"
#include "util/rowpool.h"
#include "util/simd.h"

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstring>
#include <ctime>
#include <limits>
#include <random>
#include <type_traits>

namespace rad {
namespace server {

const char* const SSE_DONE = "data: [DONE]\n\n";

/* ================================================================== small helpers */

int64_t unix_now() { return (int64_t)std::time(nullptr); }

std::string json_dump(const json& j) { return j.dump(); }

std::string random_id(const char* prefix) {
    static thread_local std::mt19937_64 rng{std::random_device{}()};
    uint64_t a = rng(), b = rng();
    std::string s = prefix;
    for (int i = 0; i < 16; ++i) s.push_back(kHexDigits[(a >> (i * 4)) & 0xF]);
    for (int i = 0; i < 8; ++i)  s.push_back(kHexDigits[(b >> (i * 4)) & 0xF]);
    return s;
}

std::string replace_all(std::string s, const std::string& from, const std::string& to) {
    if (from.empty()) return s;
    size_t at = s.find(from);
    if (at == std::string::npos) return s;
    std::string out;
    out.reserve(s.size());
    size_t pos = 0;
    for (; at != std::string::npos; at = s.find(from, pos)) {
        out.append(s, pos, at - pos);
        out.append(to);
        pos = at + from.size();
    }
    out.append(s, pos, s.size() - pos);
    return out;
}

static bool batch_within_limit(size_t count, int64_t mul, const OaiLimits& lim,
                               const char* field, ApiError* err) {
    if (lim.max_batch <= 0) return true;
    const int64_t m = mul > 1 ? mul : 1;
    if (count <= (size_t)(lim.max_batch / m)) return true;
    *err = err_bad(field, "batch of " + std::to_string(count) +
                              (m > 1 ? " x n=" + std::to_string(m) : std::string()) +
                              " exceeds this server's admission limit (at most " +
                              std::to_string(lim.max_batch) + "); split it");
    return false;
}

static const char kB64[] =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

std::string base64_encode(const void* data, size_t len) {
    const uint8_t* p = (const uint8_t*)data;
    std::string out((len + 2) / 3 * 4, '\0');
    char* w = out.data();
    /* The vector levels take whole blocks; the scalar loop below the rest and the padding. */
    size_t i = simd::b64_encode_run(p, len, w);
    w += i / 3 * 4;
    for (; i + 2 < len; i += 3) {
        uint32_t v = (uint32_t)p[i] << 16 | (uint32_t)p[i + 1] << 8 | p[i + 2];
        w[0] = kB64[(v >> 18) & 63]; w[1] = kB64[(v >> 12) & 63];
        w[2] = kB64[(v >> 6) & 63];  w[3] = kB64[v & 63];
        w += 4;
    }
    if (i < len) {
        uint32_t v = (uint32_t)p[i] << 16;
        bool two = (i + 1 < len);
        if (two) v |= (uint32_t)p[i + 1] << 8;
        w[0] = kB64[(v >> 18) & 63];
        w[1] = kB64[(v >> 12) & 63];
        w[2] = two ? kB64[(v >> 6) & 63] : '=';
        w[3] = '=';
    }
    return out;
}

bool base64_decode(const std::string& in, std::vector<uint8_t>* out) {
    /* One table lookup per character: 0..63 a digit, -2 padding or whitespace (skipped anywhere),
     * -1 invalid. Media parts are megabytes, so a per-character branch ladder is too slow. */
    static const auto kVal = [] {
        std::array<int8_t, 256> t{};
        t.fill(-1);
        for (int i = 0; i < 26; ++i) { t[(size_t)('A' + i)] = (int8_t)i; t[(size_t)('a' + i)] = (int8_t)(26 + i); }
        for (int i = 0; i < 10; ++i) t[(size_t)('0' + i)] = (int8_t)(52 + i);
        t[(size_t)'+'] = 62;
        t[(size_t)'/'] = 63;
        for (char c : { '=', '\n', '\r', ' ', '\t' }) t[(size_t)(uint8_t)c] = -2;
        return t;
    }();
    out->resize(in.size() * 3 / 4 + 3);
    uint8_t* o = out->data();
    const uint8_t* p = (const uint8_t*)in.data();
    const uint8_t* const end = p + in.size();
    uint32_t acc = 0;
    int bits = 0;
    /* The scalar level has no vector run to offer. */
    const uint8_t* vec_from = simd::level() > simd::kScalar ? p : end;
    while (p < end) {
        /* Whole vector blocks of digits, then four valid digits at once. A block the vector
         * levels did not take (a line break or padding) is not offered again
         * for its 16 bytes, so the scalar path below pays no call per group. */
        if (bits == 0 && p >= vec_from && end - p >= 16) {
            const size_t k = simd::b64_decode_run(p, (size_t)(end - p), o);
            p += k;
            o += k / 4 * 3;
            if (p == end) break;
            vec_from = p + 16;
        }
        if (bits == 0 && end - p >= 4) {
            const int a = kVal[p[0]], b = kVal[p[1]], c = kVal[p[2]], d = kVal[p[3]];
            if ((a | b | c | d) >= 0) {
                const uint32_t v = ((uint32_t)a << 18) | ((uint32_t)b << 12) | ((uint32_t)c << 6) | (uint32_t)d;
                o[0] = (uint8_t)(v >> 16); o[1] = (uint8_t)(v >> 8); o[2] = (uint8_t)v;
                o += 3;
                p += 4;
                continue;
            }
        }
        const int v = kVal[*p++];
        if (v == -2) continue;
        if (v < 0) { out->clear(); return false; }   /* nothing of a refused payload is left */
        acc = (acc << 6) | (uint32_t)v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            *o++ = (uint8_t)((acc >> bits) & 0xFF);
        }
    }
    out->resize((size_t)(o - out->data()));
    return true;
}

/* The parsed tree is bounded, not only the body. Each JSON value costs a 16-byte node plus
 * container slack however short its text, so `[1,1,1,...]` grows about eightfold and a body at
 * the transport limit could become gigabytes before any field is checked. A legitimate request
 * needs few values per context token (a token-id prompt is one per token; everything else is
 * small), so past a budget scaled from the context the parse keeps nothing and is refused. */
int64_t json_value_budget(int64_t max_ctx) {
    const int64_t kFloor = 1 << 20;        /* what a request needs with no context to scale by */
    const int64_t kPerToken = 16;          /* a batch of up to this many full-context prompts */
    return kFloor + kPerToken * std::max<int64_t>(max_ctx, 0);
}

/* Depth is bounded too: the parser does not recurse, but `dump` and destroying a field-by-field
 * copy recurse once per level, and a request's schema is serialised on the way to its grammar.
 * A few hundred KB of brackets, well inside the value budget, would overflow the worker's stack.
 * No legitimate request nests near it; the grammar compiler refuses schemas at half the bound. */
/* The bounded read itself lives in util/json.cpp. Both of its bounds -- the value count here,
 * the reader's byte cap -- are enforced as the document is discovered, so a body refused for
 * size or nesting is refused while the conversion's scratch is still budget-sized; what stays
 * proportional to the body is yyjson's own read arena, capped by the byte bound at its open. */
json parse_json_bounded(const std::string& body, int64_t max_ctx, bool* over, bool* deep) {
    return Json::parse_bounded(body, json_value_budget(max_ctx), kJsonMaxDepth, over, deep);
}

bool token_id(const json& v, int32_t* out) {
    if (v.is_number_unsigned()) {
        if (v.get<uint64_t>() > (uint64_t)INT32_MAX) return false;
    } else if (!v.is_number_integer() || v.get<int64_t>() < 0 || v.get<int64_t>() > INT32_MAX) {
        return false;
    }
    *out = (int32_t)v.get<int64_t>();
    return true;
}

/* ================================================================== errors */

std::string ApiError::dump() const {
    json e;
    e["message"] = message;
    e["type"] = type;
    if (param.empty()) e["param"] = nullptr; else e["param"] = param;
    if (code.empty()) e["code"] = nullptr; else e["code"] = code;
    if (!supported.empty()) e["supported"] = supported;
    if (n_prompt_tokens >= 0) e["n_prompt_tokens"] = n_prompt_tokens;
    if (n_ctx >= 0) e["n_ctx"] = n_ctx;
    json o;
    o["error"] = e;
    /* A message can carry raw request text (a URL-decoded label, an echoed field name): dump
     * must survive invalid UTF-8 by replacing it rather than throwing and turning a 404 into
     * a 500. The JSON parsers refuse invalid UTF-8 in bodies, but URL-decoded params do not
     * pass through one. */
    return o.dump(-1, ' ', false, json::error_handler_t::replace);
}

ApiError err_bad(const std::string& param, const std::string& why) {
    ApiError e;
    e.status = 400;
    e.param = param;
    e.message = param.empty() ? why : (param + ": " + why);
    return e;
}

ApiError err_unsupported(const std::string& param, const std::string& why) {
    ApiError e = err_bad(param, why);
    e.code = "unsupported_parameter";
    return e;
}

ApiError err_not_found(const std::string& param, const std::string& msg) {
    ApiError e;
    e.status = 404;
    e.type = "not_found_error";
    e.param = param;
    e.message = msg;
    return e;
}

ApiError err_forbidden(const std::string& why) {
    ApiError e;
    e.status = 403;
    e.type = "permission_error";
    e.message = why;
    return e;
}

ApiError err_not_implemented(const std::string& what) {
    ApiError e;
    e.status = 501;
    e.type = "not_implemented_error";
    e.message = what;
    return e;
}

ApiError err_overloaded(const std::string& why) {
    ApiError e;
    e.status = 429;
    e.type = "rate_limit_error";
    e.code = "server_overloaded";
    e.message = why;
    return e;
}

std::vector<std::string> dry_breakers(const std::vector<std::string>& deployment, bool set) {
    if (set || !deployment.empty()) return deployment;
    return { "\n", ":", "\"", "*" };
}

ApiError err_lora_acquire(int status, const std::string& why) {
    ApiError e = err_bad("loras", why);
    if (status == RAD_E_NOTFOUND) { e.status = 404; e.type = "not_found_error"; }
    else if (status != RAD_E_INVAL) { e.status = 503; e.type = "server_error"; }
    return e;
}

ApiError err_internal(const std::string& why) {
    ApiError e;
    e.status = 500;
    e.type = "internal_server_error";
    e.message = why;
    return e;
}

/* ================================================================== key vetting
 *
 * Four kinds of field; the lists below are the whole policy.
 *
 * `kAccepted*`: read and honoured, in OpenAI's, vLLM's and llama.cpp's spellings alike
 * (`repetition_penalty` and `repeat_penalty`, `max_tokens` and `n_predict`).
 *
 * `kInert`: cannot change the answer. Routing and bookkeeping labels (`user`, `metadata`), and
 * llama.cpp's speed and slot knobs (`cache_prompt`, `id_slot`, `speculative.*`, ...); this server
 * caches and speculates on its own terms. Accepted and ignored.
 *
 * `kGuarded`: known, not implemented, and would change the answer (mirostat, top-n-sigma,
 * dynamic temperature, logit bias). llama.cpp-built clients send them on every request at their
 * "off" value, so each is accepted at that value and refused by name at any other. A 200 thus
 * means every answer-changing field was honoured.
 *
 * Anything else is ignored, as llama.cpp and vLLM do: an unknown field is far more often a
 * client's own extension than a misunderstood request. Ignored names are logged at debug.
 */
namespace {

const char* kAcceptedCommon[] = {
    "model", "stream", "stream_options", "usage", "n", "seed", "stop", "max_tokens",
    "max_completion_tokens", "max_output_tokens", "max_new_tokens", "n_predict",
    "temperature", "top_p", "top_k", "min_p", "typical_p", "typ_p",
    "presence_penalty", "frequency_penalty", "repetition_penalty", "repeat_penalty",
    "repeat_last_n", "xtc_probability", "xtc_threshold",
    "dry_multiplier", "dry_base", "dry_allowed_length", "dry_penalty_last_n",
    "dry_sequence_breakers", "samplers",
    "grammar", "json_schema", "priority", "logprobs", "ignore_eos",
    "timings_per_token", "return_progress", "session_id", "n_probs",
    "control_vector",
    "ngram_ban_n", "ngram_window", "ngram_whitelist", "no_repeat_ngram_whitelist",
    "no_repeat_ngram_size", "no_repeat_ngram_window_size",
};

const char* kAcceptedChat[] = {
    "messages", "tools", "tool_choice", "response_format", "top_logprobs",
    "parallel_tool_calls", "add_generation_prompt", "max_completion_tokens",
    "chat_template_kwargs", "reasoning_effort", "reasoning", "thinking",
    "enable_thinking", "preserve_thinking",
    "thinking_token_budget", "thinking_budget", "thinking_budget_tokens",
    "reasoning_budget_tokens", "reasoning_format", "continue_final_message",
    "functions", "function_call",
    /* Unlimited-OCR's picture modes: which of the checkpoint's two a request's pictures get. */
    "images_config",
};

/* `preserved_tokens` is llama-server's: control tokens a raw completion's text keeps. On chat the
 * reply format decides them (guarded below); a raw completion has no format, and a client that
 * renders its own template and parses its own reply (e.g. a tool-call sidecar) needs it to see
 * a format built from control tokens. */
const char* kAcceptedCompletion[] = { "prompt", "echo", "preserved_tokens" };

const char* kAcceptedEmbedding[] = { "model", "input", "messages", "encoding_format",
                                      "dimensions", "image_tokens", "prompt_name" };

/* Listed explicitly so ignoring them is a recorded decision, and the debug line of ignored names
 * shows only undecided fields. */
const char* kInert[] = {
    /* OpenAI's and OpenRouter's bookkeeping */
    "user", "metadata", "store", "service_tier", "safety_identifier", "prompt_cache_key",
    "prediction",
    /* llama.cpp's own speed, slot and transport knobs */
    "cache_prompt", "id_slot", "n_cache_reuse", "backend_sampling", "reasoning_control",
    "t_max_prompt_ms", "n_keep", "n_discard", "sse_ping_interval", "verbose", "response_fields",
    /* the parameters of a guarded sampler, which mean nothing while it is off */
    "mirostat_tau", "mirostat_eta", "dynatemp_exponent",
};
/* llama.cpp's speculative-decoding knobs travel as dotted keys ("speculative.n_max"). */
const char* kInertPrefixes[] = { "speculative." };

/* A field this server does not implement and the value at which it does nothing. */
struct Guarded {
    const char* key;
    bool (*neutral)(const json& v);
    const char* off;     /* how a client turns it off, for the refusal */
    const char* why;     /* why it is not served */
};

bool is_zero(const json& v)      { return v.is_null() || (v.is_number() && v.get<double>() == 0.0); }
bool non_positive(const json& v) { return v.is_null() || (v.is_number() && v.get<double>() <= 0.0); }
bool falsy(const json& v)        { return v.is_null() || (v.is_boolean() && !v.get<bool>()); }
bool truthy(const json& v)       { return v.is_null() || (v.is_boolean() && v.get<bool>()); }
/* json::empty() is false for every string, the empty one included, so a string is tested as one. */
bool empty_value(const json& v) {
    if (v.is_string()) return v.get_ref<const std::string&>().empty();
    return v.is_null() || ((v.is_object() || v.is_array()) && v.empty());
}
bool at_most_one(const json& v)  { return v.is_null() || (v.is_number() && v.get<double>() <= 1.0); }
bool text_only(const json& v) {
    if (v.is_null()) return true;
    if (!v.is_array()) return false;
    for (const json& m : v) if (!m.is_string() || m.get<std::string>() != "text") return false;
    return true;
}

const Guarded kGuarded[] = {
    { "logit_bias", empty_value, "an empty object",
      "the device sampler has no per-token bias stage" },
    { "mirostat", is_zero, "0", "mirostat is not one of the device samplers" },
    { "top_n_sigma", non_positive, "-1", "top-n-sigma is not one of the device samplers" },
    { "dynatemp_range", non_positive, "0",
      "dynamic temperature is not one of the device samplers" },
    { "min_keep", is_zero, "0", "the cut stages keep no minimum candidate count" },
    { "post_sampling_probs", falsy, "false",
      "logprobs are the raw distribution's; the distribution after the sampler's stages is not "
      "returned" },
    { "best_of", at_most_one, "1", "sampling several candidates and returning the best is not "
                                   "implemented" },
    { "suffix", empty_value, "an empty string", "infilling through /v1/completions is not "
                                                "implemented" },
    { "lora", empty_value, "an empty list",
      "a per-request adapter list is not served; a runtime LoRA adapter is chosen by `model` "
      "(--lora)" },
    { "modalities", text_only, "[\"text\"]", "output modalities other than text are not "
                                             "implemented" },
    { "audio", empty_value, "null", "audio output is not implemented" },
    { "n_indent", is_zero, "0", "indentation-limited infill is not implemented" },
    { "t_max_predict_ms", non_positive, "0", "a generation time limit is not implemented" },
    { "grammar_lazy", falsy, "false",
      "a caller's grammar applies from the first token; the lazy form is the chat format's own" },
    { "grammar_triggers", empty_value, "an empty list",
      "a caller's grammar applies from the first token; the lazy form is the chat format's own" },
    { "preserved_tokens", empty_value, "an empty list",
      "the chat format names the control tokens a reply keeps" },
    /* vLLM's and SGLang's switches for keeping the reasoning out of, or merged into, the
     * reply. Their "off" meanings differ between servers, so each is served only at the
     * value that matches this server's separated reasoning; `reasoning_format` names the
     * same choice here. */
    { "include_reasoning", truthy, "true",
      "suppressing the reasoning in a reply is not served; it is returned beside the "
      "content (`reasoning_format` names the spellings served)" },
    { "separate_reasoning", truthy, "true",
      "merging the reasoning into the content is `reasoning_format: \"none\"` here" },
};

int vet_keys(const json& body, Endpoint ep, ApiError* err, bool native = false) {
    std::string ignored;
    for (auto it = body.begin(); it != body.end(); ++it) {
        const std::string& k = it.key();
        if (in_list(kInert, k)) continue;
        bool prefixed = false;
        for (const char* p : kInertPrefixes) prefixed = prefixed || k.starts_with(p);
        if (prefixed) continue;
        if (ep == Endpoint::Embedding) {
            if (in_list(kAcceptedEmbedding, k)) continue;
        } else {
            if (in_list(kAcceptedCommon, k)) continue;
            if (ep == Endpoint::Chat && in_list(kAcceptedChat, k)) continue;
            if (ep == Endpoint::Completion && in_list(kAcceptedCompletion, k)) continue;
        }
        /* The generated token ids beside the text: llama-server's name, and vLLM's on the OpenAI
         * endpoints (read_return_tokens). */
        if (ep != Endpoint::Embedding && (k == "return_tokens" || (!native && k == "return_token_ids")))
            continue;
        bool guarded = false;
        for (const Guarded& g : kGuarded) {
            if (k != g.key) continue;
            guarded = true;
            if (!g.neutral(it.value())) {
                *err = err_unsupported(k, std::string(g.why) + "; it is accepted only at " +
                                              g.off + ", where it does nothing");
                return RAD_E_UNSUPPORTED;
            }
        }
        if (!guarded) ignored += (ignored.empty() ? "" : ", ") + k;
    }
    if (!ignored.empty()) RAD_DEBUG("request fields ignored: %s", ignored.c_str());
    return RAD_OK;
}

/* `return_tokens` (llama-server) or `return_token_ids` (vLLM): either asks for the ids. */
bool read_return_tokens(const json& b, bool native, OaiRequest* out, ApiError* err) {
    bool a = false, v = false;
    if (!opt_bool(b, "return_tokens", &a, err)) return false;
    if (!native && !opt_bool(b, "return_token_ids", &v, err)) return false;
    out->return_tokens = a || v;
    return true;
}

/* One field under several spellings (OpenAI's, vLLM's, llama.cpp's), read as a number (double)
 * or a 32-bit integer (int64_t). Any may be sent; two that disagree are refused, since no reading
 * order could be what the caller meant. */
template <class T>
bool get_any(const json& b, std::initializer_list<const char*> keys, T* out, bool* present,
             ApiError* err) {
    const char* named = nullptr;
    T v = *out;
    for (const char* k : keys) {
        auto it = b.find(k);
        if (it == b.end() || it->is_null()) continue;
        T x = 0;
        bool ok;
        if constexpr (std::is_same_v<T, double>) ok = opt_num(b, k, &x, err);
        else ok = opt_int(b, k, &x, err);
        if (!ok) return false;
        if (named && x != v) {
            *err = err_bad(k, std::string("disagrees with ") + named + ", which is the same field");
            return false;
        }
        v = x;
        named = k;
    }
    *out = v;
    if (present) *present = named != nullptr;
    return true;
}

}  /* namespace */

std::string str_or(const json& o, const char* k, const std::string& def) {
    auto it = o.find(k);
    return it != o.end() && it->is_string() ? it->get<std::string>() : def;
}

bool names_loaded_model(const json& b, const std::string& model_id, ApiError* err) {
    auto it = b.find("model");
    if (it == b.end() || (it->is_string() && it->get<std::string>() == model_id)) return true;
    *err = err_bad("model", "must name the loaded model, " + model_id);
    return false;
}

namespace {

/* The identity every response carries: endpoint, a fresh id, the creation time, the served
 * model's name (replaced by the request's own, see read_model). */
void begin_request(OaiRequest* out, Endpoint ep, const char* id_prefix, const OaiLimits& lim) {
    out->endpoint = ep;
    out->id = random_id(id_prefix);
    out->created = unix_now();
    out->model = lim.model_id;
}

/* The request's `model` when it names one; the served model's name otherwise. */
bool read_model(const json& b, const OaiLimits& lim, OaiRequest* out, ApiError* err) {
    if (!opt_str(b, "model", &out->model, err)) return false;
    if (out->model.empty()) out->model = lim.model_id;
    return true;
}

}  /* namespace */

KeyPolicy request_key_policy() {
    KeyPolicy p;
    p.common.assign(std::begin(kAcceptedCommon), std::end(kAcceptedCommon));
    p.chat.assign(std::begin(kAcceptedChat), std::end(kAcceptedChat));
    p.completion.assign(std::begin(kAcceptedCompletion), std::end(kAcceptedCompletion));
    p.embedding.assign(std::begin(kAcceptedEmbedding), std::end(kAcceptedEmbedding));
    p.inert.assign(std::begin(kInert), std::end(kInert));
    p.inert_prefixes.assign(std::begin(kInertPrefixes), std::end(kInertPrefixes));
    for (const Guarded& g : kGuarded) p.guarded.push_back(g.key);
    return p;
}

/* The body of every generation endpoint: one JSON object, parsed into a bounded tree. */
int parse_request_object(const std::string& body, const OaiLimits& lim, json* b, ApiError* err) {
    bool over = false, deep = false;
    *b = parse_json_bounded(body, lim.max_ctx, &over, &deep);
    if (deep) {
        *err = err_bad("", "the request body nests more than " + std::to_string(kJsonMaxDepth) +
                               " levels deep");
        return RAD_E_INVAL;
    }
    if (over) {
        char msg[160];
        snprintf(msg, sizeof msg,
                 "the request body holds more than %lld JSON values, which no request this "
                 "server can serve needs", (long long)json_value_budget(lim.max_ctx));
        *err = err_bad("", msg);
        return RAD_E_INVAL;
    }
    if (b->is_discarded() || !b->is_object()) {
        *err = err_bad("", "request body is not a JSON object");
        return RAD_E_INVAL;
    }
    return RAD_OK;
}

/* ================================================================== sampling params */

namespace {

/* One row per bounded sampler field. `lo_open` excludes the lower bound; `hi` of infinity is no
 * upper bound. `why` is the refusal text, or null to print the closed interval and the value. */
struct SamplerRange {
    const char* field;
    double      lo, hi;
    bool        lo_open;
    const char* why;
};

constexpr double kInf = std::numeric_limits<double>::infinity();

const SamplerRange kSamplerRanges[] = {
    { "temperature",        0.0,  2.0,  false, nullptr },
    { "top_p",              0.0,  1.0,  true,  "must be in (0, 1]" },
    { "top_k",              0.0,  kInf, false,
      "must be >= 0 (0 samples from the 1024 most likely tokens, the sampler's candidate width)" },
    { "min_p",              0.0,  1.0,  false, nullptr },
    { "typical_p",          0.0,  1.0,  true,  "must be in (0, 1]" },
    { "presence_penalty",   -2.0, 2.0,  false, nullptr },
    { "frequency_penalty",  -2.0, 2.0,  false, nullptr },
    { "repetition_penalty", 1e-6, 1e6,  false, "must be > 0" },
    { "repeat_last_n",      -1.0, kInf, false, "must be >= -1" },
    { "xtc_probability",    0.0,  1.0,  false, nullptr },
    { "xtc_threshold",      0.0,  1.0,  false, nullptr },
    { "dry_multiplier",     -1e6, 1e6,  false, "must be finite and in [-1e6, 1e6]" },
    { "dry_base",           1.0,  1e6,  false, "must be >= 1" },
    { "dry_allowed_length", 1.0,  kInf, false, "must be >= 1" },
    { "dry_penalty_last_n", -1.0, kInf, false, "must be >= -1" },
};

}  /* namespace */

/* Tested as "inside the range" so a NaN (which a flag can parse, though JSON cannot carry one)
 * fails every row. */
bool sampler_value_ok(const char* field, double v, std::string* why) {
    for (const SamplerRange& r : kSamplerRanges) {
        if (std::strcmp(r.field, field) != 0) continue;
        const bool in = (r.lo_open ? v > r.lo : v >= r.lo) && v <= r.hi;
        if (in) return true;
        if (why) {
            if (r.why) *why = r.why;
            else {
                char b[160];
                snprintf(b, sizeof b, "must be in [%g, %g], got %g", r.lo, r.hi, v);
                *why = b;
            }
        }
        return false;
    }
    return true;
}

/* ================================================================== the sampler order
 *
 * llama.cpp's `samplers`: which stages run and in what order, as names ("top_k", "temperature",
 * with llama.cpp's aliases) or a string of letters ("kypmxt"). A stage the list leaves out does
 * not run, whatever its own field says (llama.cpp's meaning).
 *
 * The chain here is fixed (core/sample/sampler.h): penalties, DRY, top-k, top-p, min-p, typical,
 * XTC, with temperature either before the cuts (vLLM's order, the default) or after them
 * (llama.cpp's). A list is honoured when its enabled stages appear in that relative order with
 * temperature at either end of the cuts, and refused by name otherwise. Only enabled stages are
 * compared, since a stage at its identity value commutes with everything; this admits
 * llama.cpp's default list (typ_p before top_p) whenever typical is off. top-n-sigma is guarded
 * at its off value (kGuarded), so it may appear anywhere. */
static int apply_sampler_order(const json& b, SamplingParams* sp, ApiError* err) {
    auto it = b.find("samplers");
    if (it == b.end() || it->is_null()) return RAD_OK;

    enum { PEN, DRY, TOPK, TOPP, MINP, TYP, XTC, TEMP, SIGMA, N_STAGE };
    static const char* const kName[N_STAGE] = { "penalties", "dry", "top_k", "top_p", "min_p",
                                                "typ_p", "xtc", "temperature", "top_n_sigma" };
    auto by_name = [](std::string n) -> int {
        std::replace(n.begin(), n.end(), '-', '_');
        if (n == "penalties") return PEN;
        if (n == "dry") return DRY;
        if (n == "top_k") return TOPK;
        if (n == "top_p" || n == "nucleus") return TOPP;
        if (n == "min_p") return MINP;
        if (n == "typ_p" || n == "typ" || n == "typical_p" || n == "typical") return TYP;
        if (n == "xtc") return XTC;
        if (n == "temperature" || n == "temp") return TEMP;
        if (n == "top_n_sigma") return SIGMA;
        return -1;
    };
    auto by_char = [](char c) -> int {
        switch (c) {
            case 'e': return PEN;  case 'd': return DRY;  case 'k': return TOPK;
            case 'p': return TOPP; case 'm': return MINP; case 'y': return TYP;
            case 'x': return XTC;  case 't': return TEMP; case 's': return SIGMA;
            default:  return -1;
        }
    };
    auto unknown = [&](const std::string& what) {
        *err = err_unsupported("samplers", what + " names no sampler this server runs (infill and "
                                                  "adaptive_p are not served)");
        return RAD_E_UNSUPPORTED;
    };
    std::vector<int> list;
    if (it->is_string()) {
        for (char c : it->get<std::string>()) {
            const int st = by_char(c);
            if (st < 0) return unknown(std::string("'") + c + "'");
            list.push_back(st);
        }
    } else if (it->is_array()) {
        for (const json& n : *it) {
            if (!n.is_string()) { *err = err_bad("samplers", "expected sampler names"); return RAD_E_INVAL; }
            const int st = by_name(n.get<std::string>());
            if (st < 0) return unknown("\"" + n.get<std::string>() + "\"");
            list.push_back(st);
        }
    } else {
        *err = err_bad("samplers", "expected an array of sampler names or a string of letters");
        return RAD_E_INVAL;
    }

    auto listed = [&](int st) { return std::find(list.begin(), list.end(), st) != list.end(); };
    /* Stages the list leaves out are off. Temperature 0 stays greedy: it is the argmax either
     * way. */
    if (!listed(PEN))  { sp->rep_penalty = 1.0f; sp->freq_penalty = 0.0f; sp->pres_penalty = 0.0f; }
    if (!listed(DRY))  sp->dry_multiplier = 0.0f;
    if (!listed(TOPK)) sp->top_k = 0;
    if (!listed(TOPP)) sp->top_p = 1.0f;
    if (!listed(MINP)) sp->min_p = 0.0f;
    if (!listed(TYP))  sp->typical_p = 1.0f;
    if (!listed(XTC))  sp->xtc_probability = 0.0f;
    if (!listed(TEMP) && sp->temp > 0.0f) sp->temp = 1.0f;

    bool on[N_STAGE] = {};
    on[PEN]  = sp->rep_penalty != 1.0f || sp->freq_penalty != 0.0f || sp->pres_penalty != 0.0f;
    on[DRY]  = sp->dry_multiplier > 0.0f;
    on[TOPK] = sp->top_k > 0;
    on[TOPP] = sp->top_p < 1.0f;
    on[MINP] = sp->min_p > 0.0f;
    on[TYP]  = sp->typical_p < 1.0f;
    on[XTC]  = sp->xtc_probability > 0.0f;
    on[TEMP] = sp->temp > 0.0f && sp->temp != 1.0f;
    if (sp->temp <= 0.0f) return RAD_OK;     /* greedy: no order to honour */

    /* The enabled stages, first occurrence each, in the list's order. */
    std::vector<int> seq;
    for (int st : list)
        if (on[st] && std::find(seq.begin(), seq.end(), st) == seq.end()) seq.push_back(st);
    auto pos = [&](int st) {
        return (int)(std::find(seq.begin(), seq.end(), st) - seq.begin());
    };
    auto refuse = [&](int a, int bst) {
        *err = err_unsupported("samplers", std::string("\"") + kName[a] + "\" after \"" +
                               kName[bst] + "\" is an order this server's sampler chain cannot run "
                               "(penalties, dry, top_k, top_p, min_p, typ_p, xtc, with temperature "
                               "first or last)");
        return RAD_E_UNSUPPORTED;
    };
    /* Everything but temperature in the chain's own relative order. */
    static const int kChain[] = { PEN, DRY, TOPK, TOPP, MINP, TYP, XTC };
    int last = -1, last_st = -1;
    for (int st : kChain) {
        if (!on[st]) continue;
        const int p = pos(st);
        if (p < last) return refuse(last_st, st);
        last = p;
        last_st = st;
    }
    if (!on[TEMP]) return RAD_OK;
    /* Temperature: after the penalties, and before all enabled cuts or after all of them. top-k
     * commutes with it (a monotone rescale keeps the same k largest), so it is not a cut here. */
    const int pt = pos(TEMP);
    for (int st : { PEN, DRY })
        if (on[st] && pos(st) > pt) return refuse(st, TEMP);
    bool before = false, after = false;
    int first_cut = -1;
    for (int st : { TOPP, MINP, TYP, XTC }) {
        if (!on[st]) continue;
        if (first_cut < 0) first_cut = st;
        (pos(st) > pt ? before : after) = true;
    }
    if (before && after) return refuse(TEMP, first_cut);
    sp->temp_last = after;
    return RAD_OK;
}

static int parse_sampling(const json& b, const OaiLimits& lim, OaiRequest* r, ApiError* err) {
    int64_t i64;
    bool bl;
    auto ok = [err](const char* k, double v) {
        std::string why;
        if (sampler_value_ok(k, v, &why)) return true;
        *err = err_bad(k, why);
        return false;
    };

    /* Start from the deployment's defaults; each field below overrides only when the request
     * names it. Done here, not per endpoint, so /v1/completions and /v1/chat/completions sample
     * identically. */
    r->sp = lim.default_sampling;

    auto sf = [&](const char* k, float* dst, bool check = true) {
        double v = *dst;
        if (!opt_num(b, k, &v, err) || (check && !ok(k, v))) return false;
        *dst = (float)v;
        return true;
    };
    auto si = [&](const char* k, int* dst) {
        int64_t v = *dst;
        if (!opt_int(b, k, &v, err) || !ok(k, (double)v)) return false;
        *dst = (int)v;
        return true;
    };
    auto sf_any = [&](const char* canonical, std::initializer_list<const char*> ks, float* dst) {
        double v = *dst;
        if (!get_any(b, ks, &v, nullptr, err) || !ok(canonical, v)) return false;
        *dst = (float)v;
        return true;
    };
    if (!sf("temperature", &r->sp.temp) ||
        !sf("top_p", &r->sp.top_p) ||
        !si("top_k", &r->sp.top_k) ||
        !sf("min_p", &r->sp.min_p) ||
        /* /props spells it `typ_p` beside `typical_p`, and llama.cpp's clients echo /props back. */
        !sf_any("typical_p", { "typical_p", "typ_p" }, &r->sp.typical_p) ||
        !sf("presence_penalty", &r->sp.pres_penalty) ||
        !sf("frequency_penalty", &r->sp.freq_penalty) ||
        !sf_any("repetition_penalty", { "repetition_penalty", "repeat_penalty" }, &r->sp.rep_penalty) ||
        !si("repeat_last_n", &r->sp.penalty_last_n) ||
        !sf("xtc_probability", &r->sp.xtc_probability) ||
        !sf("xtc_threshold", &r->sp.xtc_threshold) ||
        !sf("dry_multiplier", &r->sp.dry_multiplier) ||
        !sf("dry_base", &r->sp.dry_base) ||
        !si("dry_allowed_length", &r->sp.dry_allowed_length) ||
        !si("dry_penalty_last_n", &r->sp.dry_penalty_last_n))
        return RAD_E_INVAL;

    /* Absent means llama.cpp's four breakers (newline, colon, quote, asterisk), not none; a sent
     * list, even empty, replaces them. The sampler resolves breakers only when DRY runs. */
    auto dsb = b.find("dry_sequence_breakers");
    if (dsb == b.end() || dsb->is_null()) {
        r->sp.dry_seq_breakers = dry_breakers(r->sp.dry_seq_breakers, lim.default_dry_breakers_set);
    } else {
        r->sp.dry_seq_breakers.clear();
        if (!dsb->is_array()) {
            *err = err_bad("dry_sequence_breakers", "expected an array of strings");
            return RAD_E_INVAL;
        }
        for (const auto& s : *dsb) {
            if (!s.is_string()) {
                *err = err_bad("dry_sequence_breakers", "expected an array of strings");
                return RAD_E_INVAL;
            }
            r->sp.dry_seq_breakers.push_back(s.get<std::string>());
        }
    }

    /* An absent seed is random, per OpenAI's contract; seed 0 would make every unseeded request
     * draw the same sample. -1 is random too: llama-server's spelling of "no seed", which its
     * clients send back from /props. */
    auto sit = b.find("seed");
    if (sit != b.end() && !sit->is_null() && !sit->is_number_integer()) {
        *err = err_bad("seed", "expected an integer");
        return RAD_E_INVAL;
    }
    if (sit != b.end() && !sit->is_null() &&
        !(!sit->is_number_unsigned() && sit->get<int64_t>() == -1)) {
        r->sp.seed = (uint64_t)sit->get<int64_t>();
    } else {
        static thread_local std::mt19937_64 rng{std::random_device{}()};
        r->sp.seed = rng();
    }

    /* n is served by fan-out: n independent requests over one prompt, nearly free after the first
     * through the prefix cache (spec 7.3). Their seeds are offset from the request's so the n
     * completions differ. */
    i64 = 1;
    if (!get_int(b, "n", &i64, err)) return RAD_E_INVAL;
    if (i64 < 1 || i64 > lim.max_n) {
        char msg[128];
        snprintf(msg, sizeof msg, "must be in [1, %d]", lim.max_n);
        *err = err_bad("n", msg);
        return RAD_E_INVAL;
    }
    r->n = (int)i64;

    i64 = 0;
    if (!get_int(b, "priority", &i64, err)) return RAD_E_INVAL;
    r->priority = (int)i64;

    /* max_tokens, also spelled max_completion_tokens (OpenAI) and n_predict (llama.cpp). A
     * negative value is llama.cpp's "no limit": stored as 0, which clamp_max_tokens resolves to
     * what the context leaves; unlike an absent field it ignores --default-max-tokens. */
    int64_t mt = 0;
    bool mt_named = false;
    if (!get_any(b, { "max_tokens", "max_completion_tokens", "max_output_tokens",
                      "max_new_tokens", "n_predict" }, &mt, &mt_named, err))
        return RAD_E_INVAL;
    if (mt_named && mt == 0) { *err = err_bad("max_tokens", "must be >= 1, or -1 for no limit"); return RAD_E_INVAL; }
    r->max_tokens = (int32_t)(mt > 0 ? mt : mt < 0 ? 0 : lim.default_max_tokens);

    /* ignore_eos: generate to max_tokens whatever the model emits. See Request::ignore_eos. */
    if (!get_bool(b, "ignore_eos", &r->ignore_eos, err)) return RAD_E_INVAL;

    /* The control vector (core/cvec.h), per request: absent or null takes the deployment's
     * default. With slots, a string names one slot or a 1..2-element array stacks up to two slots
     * in order (e.g. projective refusal ablation followed by additive style steering). */
    if (const auto it = b.find("control_vector"); it != b.end() && !it->is_null()) {
        if (lim.control_vector_names && it->is_string()) {
            r->control_vector_name = it->get<std::string>();
            if (r->control_vector_name.empty()) {
                *err = err_bad("control_vector", "an empty name; send true, false or a name");
                return RAD_E_INVAL;
            }
            r->control_vector = 1;
        } else if (lim.control_vector_names && it->is_array()) {
            if (it->empty() || it->size() > 2) {
                *err = err_bad("control_vector",
                               "expected 1 or 2 slot names, got " + std::to_string(it->size()));
                return RAD_E_INVAL;
            }
            for (size_t i = 0; i < it->size(); ++i) {
                if (!(*it)[i].is_string() || (*it)[i].get<std::string>().empty()) {
                    *err = err_bad("control_vector",
                                   "each entry must be a non-empty slot name");
                    return RAD_E_INVAL;
                }
            }
            r->control_vector_name = (*it)[0].get<std::string>();
            if (it->size() == 2) r->control_vector_name2 = (*it)[1].get<std::string>();
            r->control_vector = 1;
        } else {
            bool on = false;
            if (!get_bool(b, "control_vector", &on, err)) return RAD_E_INVAL;
            r->control_vector = on ? 1 : 0;
        }
    }

    /* stop: a string or an array of strings. Bounded in count and length because every stop
     * string is searched in each piece of generated text (by the decoder and the server's scan),
     * so per-token cost is count x longest. OpenAI allows four; the bounds are far above that
     * and configurable (--max-stop-strings, --max-stop-bytes). */
    const size_t max_stops = (size_t)lim.max_stops, max_stop_bytes = (size_t)lim.max_stop_bytes;
    auto st = b.find("stop");
    if (st != b.end() && !st->is_null()) {
        if (st->is_string()) r->stop.push_back(st->get<std::string>());
        else if (st->is_array()) {
            if (st->size() > max_stops) {
                *err = err_bad("stop", "at most " + std::to_string(max_stops) +
                                           " stop strings are accepted, got " +
                                           std::to_string(st->size()));
                return RAD_E_INVAL;
            }
            for (const auto& s : *st) {
                if (!s.is_string()) {
                    *err = err_bad("stop", "expected a string or an array of strings");
                    return RAD_E_INVAL;
                }
                r->stop.push_back(s.get<std::string>());
            }
        } else {
            *err = err_bad("stop", "expected a string or an array of strings");
            return RAD_E_INVAL;
        }
        for (const auto& s : r->stop) {
            if (s.size() > max_stop_bytes) {
                *err = err_bad("stop", "a stop string may be at most " +
                                           std::to_string(max_stop_bytes) + " bytes, got one of " +
                                           std::to_string(s.size()));
                return RAD_E_INVAL;
            }
        }
    }

    bl = false;
    if (!get_bool(b, "stream", &bl, err)) return RAD_E_INVAL;
    r->stream = bl;

    /* llama.cpp's streaming extras: timings on every chunk, and prompt progress chunks. */
    if (!get_bool(b, "timings_per_token", &r->timings_per_token, err)) return RAD_E_INVAL;
    if (!get_bool(b, "return_progress", &r->return_progress, err)) return RAD_E_INVAL;

    /* OpenRouter's `session_id`: the client's conversation name, used only as a label on
     * /sessions and the dashboard. A non-string value is ignored. */
    auto sid = b.find("session_id");
    if (sid != b.end() && sid->is_string()) r->session_label = session_label_of(sid->get<std::string>());

    /* The windowed no-repeat-ngram ban (core/sample/sampler.h): `ngram_ban_n` is the banned
     * n-gram's length and `ngram_window` how far back it looks; the checkpoint's own generation
     * config asks for 35 and 128 (Unlimited-OCR). The reference spells them
     * no_repeat_ngram_size and no_repeat_ngram_window_size; both are taken. */
    i64 = r->sp.ngram_ban_n;
    if (!get_any(b, { "ngram_ban_n", "no_repeat_ngram_size" }, &i64, nullptr, err))
        return RAD_E_INVAL;
    if (i64 < 0 || i64 > 256) {
        *err = err_bad("ngram_ban_n", "must be in [0, 256]");
        return RAD_E_INVAL;
    }
    r->sp.ngram_ban_n = (int)i64;
    i64 = r->sp.ngram_window;
    if (!get_any(b, { "ngram_window", "no_repeat_ngram_window_size" }, &i64, nullptr, err))
        return RAD_E_INVAL;
    if (i64 < 0 || i64 > 131072) {
        /* The reference's negative window spelling belongs to generation_config, where it is
         * normalized to 0; a request states the whole-sequence form as 0, matching the sampler's
         * admission check (check_request refuses a negative window). */
        *err = err_bad("ngram_window", "must be 0 (search the whole sequence) or a count of at "
                                       "most 131072 history tokens");
        return RAD_E_INVAL;
    }
    r->sp.ngram_window = (int)i64;

    /* The ban's whitelist (the reference's `whitelist_token_ids`, which is removed from the
     * banned set before the -inf writes): token ids the ban must never touch. An array of
     * non-negative integers; absent, empty or null is off, the reference's empty whitelist and
     * the form the model's generation_config ships. */
    auto nwl = b.find("ngram_whitelist");
    if (nwl == b.end()) nwl = b.find("no_repeat_ngram_whitelist");
    if (nwl != b.end() && !nwl->is_null()) {
        if (!nwl->is_array()) {
            *err = err_bad("ngram_whitelist", "expected an array of integer token ids");
            return RAD_E_INVAL;
        }
        std::vector<int32_t> wl;
        for (const auto& v : *nwl) {
            int32_t id = 0;
            if (!token_id(v, &id)) {
                *err = err_bad("ngram_whitelist",
                               "expected token ids in [0, " + std::to_string(INT32_MAX) + "]");
                return RAD_E_INVAL;
            }
            if (wl.size() >= (size_t)1 << 20) {
                *err = err_bad("ngram_whitelist", "at most 1048576 ids");
                return RAD_E_INVAL;
            }
            wl.push_back(id);
        }
        r->sp.ngram_whitelist = std::move(wl);
    }

    /* `images_config`: Unlimited-OCR's two picture modes. A string names one ("gundam" for a
     * single picture -- the global view plus crops --, "base" for a page of a multi-page
     * document); an object carries the reference runner's own dict. */
    auto ic = b.find("images_config");
    if (ic != b.end() && !ic->is_null()) {
        if (ic->is_string()) {
            const std::string m = ic->get<std::string>();
            if (m == "gundam") r->image_mode = 1;
            else if (m == "base") r->image_mode = 2;
            else if (!m.empty()) {
                *err = err_bad("images_config", "expected \"gundam\" or \"base\", got \"" + m +
                                                    "\"");
                return RAD_E_INVAL;
            }
        } else if (ic->is_object()) {
            const json& o = *ic;
            int64_t bs = 0, is = 0;
            if (!get_int(o, "base_size", &bs, err)) return RAD_E_INVAL;
            if (!get_int(o, "image_size", &is, err)) return RAD_E_INVAL;
            bool crop = true;
            if (!get_bool(o, "crop_mode", &crop, err)) return RAD_E_INVAL;
            if (bs < 0 || bs > 65536 || is < 0 || is > 65536) {
                *err = err_bad("images_config", "base_size and image_size must be in [0, 65536]");
                return RAD_E_INVAL;
            }
            r->image_mode = crop ? 1 : 2;
            r->image_base_size = (int32_t)bs;
            r->image_size = (int32_t)is;
        } else {
            *err = err_bad("images_config",
                           "expected \"gundam\", \"base\", or an object with base_size, "
                           "image_size and crop_mode");
            return RAD_E_INVAL;
        }
    }

    RAD_TRY(apply_sampler_order(b, &r->sp, err));

    auto so = b.find("stream_options");
    if (so != b.end() && !so->is_null()) {
        if (!so->is_object()) { *err = err_bad("stream_options", "expected an object"); return RAD_E_INVAL; }
        bool iu = false;
        if (!get_bool(*so, "include_usage", &iu, err)) return RAD_E_INVAL;
        r->include_usage = iu;
        /* Continuous stats would put a usage object on every chunk; this server sends it in
         * the final chunk only, so asking for more is refused rather than dropped. */
        bool cont = false;
        if (!get_bool(*so, "continuous_usage_stats", &cont, err)) return RAD_E_INVAL;
        if (cont) {
            *err = err_unsupported("stream_options.continuous_usage_stats",
                                   "usage is sent in the final chunk only; send "
                                   "`stream_options.include_usage`");
            return RAD_E_UNSUPPORTED;
        }
    }
    /* OpenRouter's spelling of the same ask, at the top level. */
    auto uo = b.find("usage");
    if (uo != b.end() && !uo->is_null()) {
        if (!uo->is_object()) { *err = err_bad("usage", "expected an object"); return RAD_E_INVAL; }
        bool iu = false;
        if (!get_bool(*uo, "include", &iu, err)) return RAD_E_INVAL;
        if (iu) r->include_usage = true;
    }

    return RAD_OK;
}

/* ================================================================== thinking
 *
 * Three spellings ask whether the model reasons before answering:
 * `chat_template_kwargs: {"enable_thinking": false}` (vLLM's clients), top-level
 * `enable_thinking` (a common shorthand), and OpenAI's `reasoning_effort`, whose "none" and
 * "minimal" turn thinking off.
 *
 * "Off" is enable_thinking = false for a template that reads it. One that does not, and has the
 * off words (or "no_think") on its own effort ladder, gets the word as its `reasoning_effort`
 * instead (probe_off_efforts, apply_off_effort). One that has neither gets its lowest level, in
 * every spelling of "off" (probe_off_switch): it cannot stop thinking, and its default may be
 * the most.
 *
 * The kwarg alone is not enough: the chat template layer copies chat_template_kwargs into the
 * template context and then overwrites `enable_thinking` with its own boolean field. The kwarg
 * is therefore lifted into that field.
 *
 * Deployment defaults go in first and the request overwrites them key by key, but a default in
 * one spelling must not survive a request using another. A request that says anything about
 * thinking drops the deployment's enable_thinking; one that names an effort also drops the
 * deployment's effort. Otherwise `--chat-template-kwargs '{"enable_thinking":false}'` would
 * disable thinking for a caller sending `reasoning_effort: "high"`.
 */
RequestThinking request_thinking(const json& b) {
    auto kw = b.find("chat_template_kwargs");
    const bool obj = kw != b.end() && kw->is_object();
    auto top = b.find("enable_thinking");
    /* An empty reasoning_effort string reads as unset, so it names no effort either. */
    auto re = b.find("reasoning_effort");
    /* The grouped spellings count as saying something, too: OpenRouter's `reasoning`
     * object and Anthropic's `thinking` object, both read in parse_thinking. */
    auto ro = b.find("reasoning");
    const bool ro_obj = ro != b.end() && ro->is_object();
    auto th = b.find("thinking");
    const bool th_obj = th != b.end() && th->is_object();
    RequestThinking t;
    t.effort = (obj && kw->contains("reasoning_effort")) ||
               (re != b.end() && re->is_string() && !re->get<std::string>().empty()) ||
               (ro_obj && ro->contains("effort") && ro->at("effort").is_string() &&
                !ro->at("effort").get_ref<const std::string&>().empty());
    t.thinking = t.effort || (top != b.end() && !top->is_null()) ||
                 (obj && kw->contains("enable_thinking")) ||
                 (ro_obj && (ro->contains("enabled") || ro->contains("max_tokens"))) || th_obj;
    return t;
}

void apply_template_defaults(const json& b, const OaiLimits& lim, ChatRenderOptions* opt) {
    const RequestThinking says = request_thinking(b);
    for (const auto& [k, v] : lim.default_template_kwargs) {
        if (k == "enable_thinking") {
            if (says.thinking) continue;
            opt->enable_thinking = v == "true";
        }
        if (k == "reasoning_effort" && says.effort) continue;
        opt->template_kwargs[k] = v;
    }
    opt->reasoning_format = lim.reasoning_format;
}

void map_reasoning_effort(const OaiLimits& lim, ChatRenderOptions* opt) {
    if (lim.reasoning_effort_map.empty()) return;
    auto it = opt->template_kwargs.find("reasoning_effort");
    if (it == opt->template_kwargs.end()) return;
    /* The kwarg is client text re-parsed as JSON: bound it like a body, a string of brackets
     * would overflow this worker's stack when the tree comes down. */
    bool over = false, deep = false;
    const json v = parse_json_bounded(it->second, 0, &over, &deep);
    if (over || deep || !v.is_string()) return;
    auto m = lim.reasoning_effort_map.find(v.get<std::string>());
    if (m == lim.reasoning_effort_map.end()) return;
    if (is_off_effort(m->second)) {
        /* By value: the entry is erased or rewritten under it. */
        const std::string word = m->second;
        opt->template_kwargs.erase(it);
        apply_off_effort(lim.template_off_efforts, lim.off_switch, word, /*replace=*/true, opt);
    } else {
        it->second = json(m->second).dump();
    }
}

/* One startup probe: a one-message chat, with the switch and an effort word or none. */
static bool probe_render(const IChatTemplate& chat, bool think, const char* effort,
                         ChatRender* out) {
    ChatRenderOptions opt;
    opt.quiet = true;
    opt.enable_thinking = think;
    if (effort) opt.template_kwargs["reasoning_effort"] = json(effort).dump();
    std::string why;
    return chat.apply(json::array({ json{ { "role", "user" }, { "content", "Hello" } } }),
                      json::array(), opt, out, &why) >= 0;
}

/* The prompt, and the reasoning block the reply is read with: the chat layer may act on the
 * switch there for a template whose text never names it, and that template reads it too. */
static bool same_render(const ChatRender& a, const ChatRender& b) {
    return a.prompt == b.prompt && a.think_starts_open == b.think_starts_open &&
           a.think_open == b.think_open && a.think_close == b.think_close;
}

std::vector<std::string> probe_off_efforts(const IChatTemplate& chat) {
    ChatRender plain, off;
    if (!probe_render(chat, true, nullptr, &plain) || !probe_render(chat, false, nullptr, &off) ||
        !same_render(plain, off))
        return {};
    std::vector<std::string> out;
    for (const char* w : { "none", "minimal", "no_think" }) {
        ChatRender r;
        /* A word that renders as no word does is not shown to mean anything to the template. */
        if (probe_render(chat, true, w, &r) && r.prompt != plain.prompt) out.push_back(w);
    }
    return out;
}

OffSwitch probe_off_switch(const IChatTemplate& chat) {
    OffSwitch sw;
    ChatRender plain, off, r;
    if (!probe_render(chat, true, nullptr, &plain) || !probe_render(chat, false, nullptr, &off))
        return sw;
    sw.read = !same_render(plain, off);
    if (probe_render(chat, true, "radiance-probe-not-a-level", &r)) return sw;
    /* Lowest first. A switch that renders as "none" or "minimal" does what it says. A default that
     * is none of these words may be an "off" under another name, which no level may replace. */
    std::string lowest;
    bool default_known = false;
    for (const char* w : { "none", "minimal", "low", "medium", "high", "xhigh", "max" }) {
        if (!probe_render(chat, true, w, &r)) continue;
        if (sw.read && !is_off_effort(w) && r.prompt == off.prompt) {
            sw.level = w;
            return sw;
        }
        if (lowest.empty()) lowest = w;
        default_known |= r.prompt == plain.prompt;
    }
    if (!sw.read && default_known) sw.level = lowest;
    return sw;
}

void apply_off_effort(const std::vector<std::string>& template_off, const OffSwitch& sw,
                      const std::string& word, bool replace, ChatRenderOptions* opt) {
    /* "off" is a client alias of "none", so it follows "none" on templates whose own ladder names
     * "none" rather than reading enable_thinking. Templates that use "no_think" instead of
     * "none"/"minimal" get "no_think" for those off words. */
    std::string eff = word == "off" ? std::string("none") : word;
    if (std::find(template_off.begin(), template_off.end(), eff) == template_off.end()) {
        if (std::find(template_off.begin(), template_off.end(), "no_think") != template_off.end()) {
            eff = "no_think";
        } else if (sw.read || sw.level.empty()) {
            opt->enable_thinking = false;
            return;
        } else {
            eff = sw.level;
        }
    }
    /* enable_thinking is left alone: the template does not read it, and a level such as
     * "minimal" may still reason, which the reply parser must go on expecting. */
    if (replace) opt->template_kwargs["reasoning_effort"] = json(eff).dump();
    else opt->template_kwargs.emplace("reasoning_effort", json(eff).dump());
}

std::string off_efforts_note(const std::vector<std::string>& template_off, const OffSwitch& sw) {
    auto has = [&](const char* w) {
        return std::find(template_off.begin(), template_off.end(), w) != template_off.end();
    };
    const bool none = has("none"), minimal = has("minimal"), no_think = has("no_think");
    if (none && minimal) return "'none' and 'minimal' are passed to it as levels of its own";
    if (!none && !minimal) {
        if (no_think) return "'none' and 'minimal' map to 'no_think'";
        if (sw.read)
            return sw.level.empty()
                       ? "'none' and 'minimal' turn thinking off"
                       : "'none' and 'minimal' do not turn thinking off: this template renders "
                         "enable_thinking false as '" + sw.level + "'";
        if (sw.level.empty())
            return "'none' and 'minimal' change nothing: this template does not read "
                   "enable_thinking";
        /* The level a silent request gets too, or it would be in `template_off`. */
        if (is_off_effort(sw.level))
            return "'none' and 'minimal' are sent as '" + sw.level + "', its default";
        return "'none' and 'minimal' do not turn thinking off: this template does not read "
               "enable_thinking, so they are sent as '" + sw.level + "', the lowest of these";
    }
    /* One word on the template's ladder and one not: map the other to 'no_think' if present,
     * else the lowest level, or enable_thinking which this template was probed not to read. */
    const char* in = none ? "none" : "minimal";
    const char* outw = none ? "minimal" : "none";
    if (no_think)
        return std::string("'") + in + "' is passed to it as a level of its own; '" + outw +
               "' maps to 'no_think'";
    return std::string("'") + in + "' is passed to it as a level of its own; '" + outw +
           (sw.level.empty()
                ? "' sets enable_thinking false, which this template does not read"
                : "' is sent as '" + sw.level +
                      "', since this template does not read enable_thinking");
}

ApiError template_refusal(const ChatRenderOptions& opt, const OaiLimits& lim, int rs,
                          const std::string& why) {
    /* With a known set and an effort outside it, the effort is the reason: no other probed
     * variable was in the render. The set is more actionable than the template's traceback. */
    auto it = opt.template_kwargs.find("reasoning_effort");
    if (it != opt.template_kwargs.end() && !lim.reasoning_efforts.empty()) {
        bool over = false, deep = false;
        const json v = parse_json_bounded(it->second, 0, &over, &deep);
        const std::vector<std::string>& set = lim.reasoning_efforts;
        /* An off word the template was probed to take is in the render as a level and is not
         * the reason either, though the probed set never lists it. */
        const std::vector<std::string>& off = lim.template_off_efforts;
        if (!over && !deep && v.is_string() &&
            std::find(set.begin(), set.end(), v.get<std::string>()) == set.end() &&
            std::find(off.begin(), off.end(), v.get<std::string>()) == off.end()) {
            std::string list;
            for (size_t i = 0; i < set.size(); ++i)
                list += (i ? (i + 1 == set.size() ? " and " : ", ") : "") + ("'" + set[i] + "'");
            ApiError e = err_bad("reasoning_effort",
                                 "'" + v.get<std::string>() + "' is not a level this model's chat "
                                 "template takes. It takes " + list + "; " +
                                 off_efforts_note(lim.template_off_efforts, lim.off_switch));
            e.code = "unsupported_value";
            e.supported = { "none", "minimal" };
            e.supported.insert(e.supported.end(), set.begin(), set.end());
            return e;
        }
    }
    return rs == RAD_E_UNSUPPORTED
               ? err_unsupported("messages", why.empty() ? "the chat template refused this request"
                                                         : why)
               : err_bad("messages", why.empty() ? "the chat template could not render this "
                                                   "request" : why);
}

static int parse_thinking(const json& b, const OaiLimits& lim, ChatRenderOptions* opt,
                          std::string* effective_effort, ApiError* err) {
    auto kw = b.find("chat_template_kwargs");
    const bool has_kw = kw != b.end() && !kw->is_null();
    if (has_kw && !kw->is_object()) {
        *err = err_bad("chat_template_kwargs", "expected an object");
        return RAD_E_INVAL;
    }
    const RequestThinking says = request_thinking(b);
    apply_template_defaults(b, lim, opt);

    if (has_kw) {
        for (auto it = kw->begin(); it != kw->end(); ++it) {
            const std::string& k = it.key();
            if (k == "messages" || k == "tools" || k == "bos_token" || k == "eos_token" ||
                k == "strftime_now" || k == "raise_exception") {
                *err = err_bad("chat_template_kwargs." + k,
                               "reserved template variable cannot be overridden");
                return RAD_E_INVAL;
            }
            /* dump(), not get<string>(): the template context takes JSON, so strings stay
             * quoted. See ChatRenderOptions. */
            opt->template_kwargs[k] = it.value().dump();
            if (k == "enable_thinking") {
                if (!it.value().is_boolean()) {
                    *err = err_bad("chat_template_kwargs.enable_thinking", "expected a boolean");
                    return RAD_E_INVAL;
                }
                opt->enable_thinking = it.value().get<bool>();
            }
        }
    }
    map_reasoning_effort(lim, opt);

    /* OpenRouter groups the same switches in one `reasoning` object on Chat
     * (`effort`, `enabled`, `max_tokens`), and Anthropic's `thinking` object names its
     * switch by `type`. Both are read onto the flat fields here; the flat spellings,
     * read below, still win. `reasoning.exclude` would keep the reasoning out of the
     * reply altogether, which is not served, so it is refused rather than dropped --
     * silently ignoring it would return the very text the caller asked to withhold.
     * A budget in either object is read with the flat ones in parse_thinking_budget. */
    std::string grouped_effort;
    if (auto ro = b.find("reasoning"); ro != b.end() && !ro->is_null()) {
        if (!ro->is_object()) {
            *err = err_bad("reasoning", "expected an object");
            return RAD_E_INVAL;
        }
        bool enabled = opt->enable_thinking;
        if (!get_bool(*ro, "enabled", &enabled, err)) return RAD_E_INVAL;
        if (ro->contains("enabled") && !ro->at("enabled").is_null())
            opt->enable_thinking = enabled;
        bool exclude = false;
        if (!get_bool(*ro, "exclude", &exclude, err)) return RAD_E_INVAL;
        if (exclude) {
            *err = err_unsupported("reasoning.exclude",
                                   "the reasoning is returned beside the content, or in "
                                   "it with `reasoning_format: \"none\"`; it is not withheld");
            return RAD_E_UNSUPPORTED;
        }
        if (!opt_str(*ro, "effort", &grouped_effort, err)) return RAD_E_INVAL;
    }
    if (auto th = b.find("thinking"); th != b.end() && !th->is_null()) {
        if (!th->is_object()) {
            *err = err_bad("thinking", "expected an object");
            return RAD_E_INVAL;
        }
        std::string type;
        if (!member_str(*th, "type", "thinking.type", &type, err)) return RAD_E_INVAL;
        if (type == "disabled" || type == "between_tools") opt->enable_thinking = false;
        else if (type == "enabled" || type == "adaptive") opt->enable_thinking = true;
        else if (!type.empty()) {
            *err = err_bad("thinking.type", "must be \"enabled\", \"adaptive\", "
                                            "\"disabled\" or \"between_tools\"");
            return RAD_E_INVAL;
        }
    }

    bool think = opt->enable_thinking;
    if (!get_bool(b, "enable_thinking", &think, err)) return RAD_E_INVAL;
    opt->enable_thinking = think;

    /* Top-level `preserve_thinking` is shorthand for the template variable, as llama.cpp maps it
     * and as some clients send it. Qwen3.6+ templates read it to keep earlier assistant turns'
     * reasoning in the prompt; other templates ignore it. The top-level spelling wins. */
    auto pt = b.find("preserve_thinking");
    if (pt != b.end() && !pt->is_null()) {
        if (!pt->is_boolean()) {
            *err = err_bad("preserve_thinking", "expected a boolean");
            return RAD_E_INVAL;
        }
        opt->template_kwargs["preserve_thinking"] = pt->dump();
    }

    /* Reasoning effort is the template's vocabulary, so there is no allow-list: OpenAI's ladder is
     * none/minimal/low/medium/high, while e.g. Qwen3.8's template takes xhigh/medium/low and
     * raises on anything else.
     *
     * The server owns one mapping: "none" and "minimal" mean enable_thinking = false, except on
     * a template probed to ignore enable_thinking, which gets the word (or "no_think") where it
     * is a level of its own (OaiLimits::template_off_efforts) and its lowest level where it is
     * not (OaiLimits::off_switch). Every other word is passed as template context; a template
     * that refuses it says so through ChatPrompt::error (core/text/chat.h). An explicit
     * chat_template_kwargs entry wins, since emplace does not overwrite. */
    std::string effort;
    if (!opt_str(b, "reasoning_effort", &effort, err)) return RAD_E_INVAL;
    if (effort.empty()) effort = grouped_effort;
    /* --reasoning-effort-map, before "none" and "minimal" are read, so a map can name either. */
    if (auto m = lim.reasoning_effort_map.find(effort);
        !effort.empty() && m != lim.reasoning_effort_map.end())
        effort = m->second;
    /* enable_thinking = false with no effort beside it, on a template that does not read it: the
     * same as "none". Before the deployment's default, which the switch overrules wherever it is
     * read. */
    if (!opt->enable_thinking && !says.effort &&
        ((!lim.off_switch.read && !lim.off_switch.level.empty()) ||
         !lim.template_off_efforts.empty()))
        apply_off_effort(lim.template_off_efforts, lim.off_switch, "none", /*replace=*/true, opt);
    /* The deployment's default, where the request is silent. "none" and "minimal" act as an
     * enable_thinking default, dropped by any word about thinking; a level is an effort default,
     * dropped by an effort. The two words keep that rule on a template that takes them as
     * levels: they still mean "off", and a caller asking for thinking in any spelling must not
     * be answered with the deployment's none. */
    if (effort.empty()) {
        const std::string& def = lim.default_reasoning_effort;
        const bool off = is_off_effort(def);
        if (off ? !says.thinking : !says.effort) effort = def;
    }
    if (!effort.empty()) {
        if (is_off_effort(effort))
            apply_off_effort(lim.template_off_efforts, lim.off_switch, effort, /*replace=*/false,
                             opt);
        else opt->template_kwargs.emplace("reasoning_effort", json(effort).dump());
    }
    effective_effort->clear();
    if (auto it = opt->template_kwargs.find("reasoning_effort"); it != opt->template_kwargs.end()) {
        bool over = false, deep = false;
        const json v = parse_json_bounded(it->second, 0, &over, &deep);
        if (!over && !deep && v.is_string()) *effective_effort = v.get<std::string>();
    }
    return RAD_OK;
}

/* ================================================================== grammar / response_format */

/* A non-null `schema_json` returns the schema instead of compiling it, for the chat endpoint:
 * the chat layer builds the grammar from the schema and its tool-call syntax together, and keys
 * response-format handling off `opt.json_schema`. A precompiled GBNF would be overwritten by its
 * empty result. /v1/completions has no template, passes null, and the schema is compiled here. */
static int parse_output_format(const json& b, const OaiDeps& d, OaiRequest* r, ApiError* err,
                               std::string* schema_json = nullptr) {
    std::string gram;
    if (!opt_str(b, "grammar", &gram, err)) return RAD_E_INVAL;

    /* A schema goes back as JSON for the template path, or is compiled into the grammar. */
    auto use_schema = [&](const json& schema, const char* param) -> int {
        if (schema_json) { *schema_json = schema.dump(); return RAD_OK; }
        if (!d.grammar) {
            *err = err_not_implemented(std::string(param) + " requires the JSON-schema to GBNF "
                                       "compiler, which this build was wired without");
            return RAD_E_UNSUPPORTED;
        }
        std::string out, why;
        const int st = d.grammar->from_json_schema(schema, out, why);
        if (st < 0) {
            *err = err_bad(param, "the schema could not be compiled to a grammar: " + why);
            return st;
        }
        r->sp.grammar = std::move(out);
        return RAD_OK;
    };

    auto rf = b.find("response_format");
    const bool has_rf = rf != b.end() && !rf->is_null();
    if (!gram.empty() && has_rf) {
        *err = err_bad("response_format", "cannot be combined with an explicit `grammar`");
        return RAD_E_INVAL;
    }
    /* llama.cpp's `json_schema`: the schema itself at the top level, the shorthand for a
     * response_format of type json_schema. */
    auto js = b.find("json_schema");
    if (js != b.end() && !js->is_null()) {
        if (!gram.empty() || has_rf) {
            *err = err_bad("json_schema", "cannot be combined with `grammar` or `response_format`");
            return RAD_E_INVAL;
        }
        if (!js->is_object()) { *err = err_bad("json_schema", "expected a JSON Schema object"); return RAD_E_INVAL; }
        return use_schema(*js, "json_schema");
    }
    if (!gram.empty()) { r->sp.grammar = gram; return RAD_OK; }
    if (!has_rf) return RAD_OK;

    if (!rf->is_object()) { *err = err_bad("response_format", "expected an object"); return RAD_E_INVAL; }
    std::string type;
    if (!opt_str(*rf, "type", &type, err)) return RAD_E_INVAL;
    if (type.empty() || type == "text") return RAD_OK;

    json schema;
    if (type == "json_object") {
        schema = json::object();
        schema["type"] = "object";
    } else if (type == "json_schema") {
        auto w = rf->find("json_schema");
        if (w == rf->end() || !w->is_object()) {
            *err = err_bad("response_format.json_schema", "expected an object");
            return RAD_E_INVAL;
        }
        auto s = w->find("schema");
        if (s == w->end() || !s->is_object()) {
            *err = err_bad("response_format.json_schema.schema", "expected a JSON Schema object");
            return RAD_E_INVAL;
        }
        schema = *s;
    } else {
        *err = err_bad("response_format.type",
                       "must be one of \"text\", \"json_object\", \"json_schema\", got \"" +
                       type + "\"");
        return RAD_E_INVAL;
    }
    return use_schema(schema, "response_format");
}

/* Appends a token-id array, refused under `param` unless every element is a valid id. */
static int token_ids(const json& arr, const char* param, std::vector<int32_t>* out,
                     ApiError* err) {
    for (const auto& v : arr) {
        int32_t id = 0;
        if (!v.is_number_integer()) {
            *err = err_bad(param, "token arrays must contain integers only");
            return RAD_E_INVAL;
        }
        if (!token_id(v, &id)) {
            *err = err_bad(param, "a token id must be in [0, 2147483647], got " + v.dump());
            return RAD_E_INVAL;
        }
        out->push_back(id);
    }
    return RAD_OK;
}

/* Compiles the request's grammar at admission, while failure is still a 400; on the step path
 * it would fail a request that is already streaming. `param` names the field it came from. */
static int compile_grammar(const OaiDeps& d, OaiRequest* r, const char* param, ApiError* err) {
    if (r->sp.grammar.empty() || !d.grammar) return RAD_OK;
    std::string why;
    if (d.grammar->compile(r->sp.grammar, &r->sp.grammar_program, why) >= 0) return RAD_OK;
    *err = err_bad(param, "the grammar this request implies cannot be run: " + why);
    return RAD_E_INVAL;
}

/* ================================================================== multimodal content parts */

/* Decode a base64 string or a base64-encoded `data:` URL into `out`. When `require_data_url` is
 * true, non-`data:` inputs are refused: fetching arbitrary http(s) URLs would make the server an
 * SSRF proxy into everything the deployment can reach. */
int decode_base64_or_data_url(const std::string& s, const std::string& field,
                              std::vector<uint8_t>* out, ApiError* err,
                              bool require_data_url) {
    if (s.starts_with("data:")) {
        const size_t comma = s.find(',');
        if (comma == std::string::npos) {
            *err = err_bad(field, "malformed data: URL");
            return RAD_E_INVAL;
        }
        const std::string meta = s.substr(5, comma - 5);
        if (meta.find("base64") == std::string::npos) {
            *err = err_bad(field, "data: URL must be base64 encoded");
            return RAD_E_INVAL;
        }
        if (!base64_decode(s.substr(comma + 1), out)) {
            *err = err_bad(field, "invalid base64");
            return RAD_E_INVAL;
        }
        return RAD_OK;
    }
    if (require_data_url) {
        *err = err_bad(field, "only data: URLs are accepted; the server does not fetch remote URLs "
                              "on a request's behalf");
        return RAD_E_INVAL;
    }
    if (!base64_decode(s, out)) {
        *err = err_bad(field, "invalid base64");
        return RAD_E_INVAL;
    }
    return RAD_OK;
}

int decode_media_url(const std::string& url, const std::string& field,
                     std::vector<uint8_t>* out, ApiError* err) {
    return decode_base64_or_data_url(url, field, out, err, true);
}

/* The deepest bracket nesting in a JSON text, counted without parsing (brackets outside string
 * literals, valid JSON or not). */
static int json_text_depth(const std::string& s) {
    int d = 0, most = 0;
    bool in_str = false, esc = false;
    for (char c : s) {
        if (in_str) {
            if (esc) esc = false;
            else if (c == '\\') esc = true;
            else if (c == '"') in_str = false;
            continue;
        }
        if (c == '"') in_str = true;
        else if (c == '[' || c == '{') most = std::max(most, ++d);
        else if ((c == ']' || c == '}') && d > 0) --d;
    }
    return most;
}

/* True when `s` is valid JSON nesting deeper than the bound. Invalid JSON is rendered as a plain
 * string, so its brackets do not count. The cheap count runs first; json::accept (no tree, no
 * recursion) only when it is over. */
static bool json_text_too_deep(const std::string& s) {
    return json_text_depth(s) > kJsonMaxDepth && json::accept(s);
}

/* Strings the chat template parses as JSON are depth-bounded like the body (parse_json_bounded).
 * Tool-call arguments and tool-message content arrive as strings; the template layer parses and
 * re-serialises them recursively, so a string of brackets could overflow the worker's stack. */
int check_template_json(const json& msg, const std::string& role, ApiError* err) {
    /* Whatever the role: the chat lift reads tool_calls on any message (both standard
     * tc.function.arguments and flat tc.arguments promoted by alias_reasoning), and parses their
     * arguments text recursively. */
    auto tcs = msg.find("tool_calls");
    if (tcs != msg.end() && tcs->is_array()) {
        for (const auto& tc : *tcs) {
            if (!tc.is_object()) continue;
            auto fn = tc.find("function");
            if (fn != tc.end() && fn->is_object()) {
                auto args = fn->find("arguments");
                if (args != fn->end() && args->is_string() &&
                    json_text_too_deep(args->get_ref<const std::string&>())) {
                    *err = err_bad("messages[].tool_calls[].function.arguments",
                                   "nests more than " + std::to_string(kJsonMaxDepth) +
                                       " levels deep");
                    return RAD_E_INVAL;
                }
            }
            auto flat_args = tc.find("arguments");
            if (flat_args != tc.end() && flat_args->is_string() &&
                json_text_too_deep(flat_args->get_ref<const std::string&>())) {
                *err = err_bad("messages[].tool_calls[].arguments",
                               "nests more than " + std::to_string(kJsonMaxDepth) +
                                   " levels deep");
                return RAD_E_INVAL;
            }
        }
    }
    if (role == "tool") {
        auto c = msg.find("content");
        if (c != msg.end() && c->is_string() &&
            json_text_too_deep(c->get_ref<const std::string&>())) {
            *err = err_bad("messages[].content", "a tool result nests more than " +
                                                     std::to_string(kJsonMaxDepth) +
                                                     " levels deep");
            return RAD_E_INVAL;
        }
    }
    return RAD_OK;
}

/* Read and decode one media content part. Returns 1 with `*kind` and `*bytes` set for an image,
 * video or audio part, 0 for any other type (the caller decides), negative with `*err` for a
 * media part that cannot be served. `field` prefixes the error's field name
 * ("messages[].content[]" for chat, "input[]" for embeddings).
 *
 * Image and video: OpenAI's {"type":"image_url","image_url":{"url":...}} (or a bare string), the
 * Responses API's "input_image", and vLLM's {"type":"video_url","video_url":{"url":...}} and
 * "input_video". Audio: OpenAI's {"type":"input_audio","input_audio":{"data": base64, "format":
 * ...}} with any format the decoder admits, or vLLM's {"type":"audio_url","audio_url":{"url":
 * data URL}}. */
static int read_media_part(const json& part, const std::string& type, const std::string& field,
                           const OaiDeps& d, const OaiLimits& lim, MediaKind* kind,
                           std::vector<uint8_t>* bytes, ApiError* err) {
    /* A {"url": ...} object or a bare string under `key`, decoded from its data: URL. */
    auto from_url = [&](const char* key) -> int {
        const std::string fld = field + "." + key;
        auto it = part.find(key);
        std::string url;
        if (it != part.end() && it->is_object() && it->contains("url") && it->at("url").is_string())
            url = it->at("url").get<std::string>();
        else if (it != part.end() && it->is_string())
            url = it->get<std::string>();
        else {
            *err = err_bad(fld, "expected {\"url\": ...}");
            return RAD_E_INVAL;
        }
        RAD_TRY(decode_media_url(url, fld + ".url", bytes, err));
        return 1;
    };
    const bool is_image = type == "image_url" || type == "input_image";
    const bool is_video = type == "video_url" || type == "input_video";
    if (is_image || is_video) {
        *kind = is_image ? MediaKind::Image : MediaKind::Video;
        const char* what = is_image ? "image" : "video";
        const bool allowed = is_image ? lim.allow_image : lim.allow_video;
        if (!allowed || !d.mm || !d.mm->accepts(*kind)) {
            *err = err_not_implemented(
                std::string(what) + " input requires a vision encoder; this "
                "model was loaded without one");
            return RAD_E_UNSUPPORTED;
        }
        return from_url(is_image ? "image_url" : "video_url");
    }
    if (type == "input_audio" || type == "audio_url") {
        *kind = MediaKind::Audio;
        if (!lim.allow_audio || !d.mm || !d.mm->accepts(MediaKind::Audio)) {
            *err = err_not_implemented(
                "audio input requires an audio encoder; this model was loaded "
                "without one");
            return RAD_E_UNSUPPORTED;
        }
        if (type == "audio_url") return from_url("audio_url");
        auto ia = part.find("input_audio");
        if (ia == part.end() || !ia->is_object() || !ia->contains("data") ||
            !ia->at("data").is_string()) {
            *err = err_bad(field + ".input_audio", "expected {\"data\": ..., \"format\": ...}");
            return RAD_E_INVAL;
        }
        const std::string fmt = str_or(*ia, "format");
        /* The decoder detects the container from its bytes; the format is checked anyway so a
         * typo is reported as such rather than as an undecodable clip. */
        static const char* const kAudioFormats[] = { "wav", "mp3", "flac", "ogg", "opus",
                                                     "m4a", "aac", "webm", "aiff" };
        if (!in_list(kAudioFormats, fmt)) {
            std::string names;
            for (const char* f : kAudioFormats)
                names += (names.empty() ? "" : ", ") + std::string(f);
            *err = err_bad(field + ".input_audio.format", "must be one of " + names);
            return RAD_E_INVAL;
        }
        if (!base64_decode(ia->at("data").get<std::string>(), bytes)) {
            *err = err_bad(field + ".input_audio.data", "invalid base64");
            return RAD_E_INVAL;
        }
        return 1;
    }
    return 0;
}

/* Whether any string in `v` (a key or a value) contains RAD_MEDIA_MARKER. Iterative: the tree is
 * up to kJsonMaxDepth deep. When `allow_content_markers` is true (`v` is lowered `messages`), only
 * exact 2-key `{"type":"media_marker","text":RAD_MEDIA_MARKER}` direct elements of a message's
 * `content` array are skipped; caller-supplied objects anywhere else are never exempted. */
static bool spells_media_marker(const json& v, bool allow_content_markers = false) {
    auto is_lowered_marker = [](const json& e) {
        if (!e.is_object() || e.size() != 2) return false;
        auto t = e.find("type"), x = e.find("text");
        return t != e.end() && x != e.end() && t->is_string() && x->is_string() &&
               t->get_ref<const std::string&>() == "media_marker" &&
               x->get_ref<const std::string&>() == RAD_MEDIA_MARKER;
    };
    std::vector<const json*> todo;
    if (allow_content_markers && v.is_array()) {
        for (const json& msg : v) {
            if (!msg.is_object()) { todo.push_back(&msg); continue; }
            for (auto it = msg.begin(); it != msg.end(); ++it) {
                if (it.key().find(RAD_MEDIA_MARKER) != std::string::npos) return true;
                if (it.key() == "content" && it.value().is_array()) {
                    for (const json& part : it.value()) {
                        if (is_lowered_marker(part)) continue;
                        todo.push_back(&part);
                    }
                } else {
                    todo.push_back(&it.value());
                }
            }
        }
    } else {
        todo.push_back(&v);
    }
    while (!todo.empty()) {
        const json* j = todo.back();
        todo.pop_back();
        if (j->is_string()) {
            if (j->get_ref<const std::string&>().find(RAD_MEDIA_MARKER) != std::string::npos)
                return true;
        } else if (j->is_object()) {
            for (auto it = j->begin(); it != j->end(); ++it) {
                if (it.key().find(RAD_MEDIA_MARKER) != std::string::npos) return true;
                todo.push_back(&it.value());
            }
        } else if (j->is_array()) {
            for (const json& e : *j) todo.push_back(&e);
        }
    }
    return false;
}

// A screenshot can accompany a quoted log or source snippet anywhere in
// the history. Separate the opening bracket in text only. In particular,
// never rewrite a media_marker part inserted by lower_content_parts.
static void quote_media_literals(json& messages) {
    auto quote_string = [](json& v) {
        auto& s = v.get_ref<std::string&>();
        size_t pos = s.find(RAD_MEDIA_MARKER);
        if (pos == std::string::npos) return;
        std::string out;
        size_t start = 0;
        do {
            out.append(s, start, pos - start + 1);
            out.push_back(' ');
            start = pos + 1;
            pos = s.find(RAD_MEDIA_MARKER, start);
        } while (pos != std::string::npos);
        out.append(s, start);
        s.swap(out);
    };
    auto quote = [&](json& obj, const char* key) {
        auto it = obj.find(key);
        if (it != obj.end() && it->is_string()) quote_string(*it);
    };
    // Both the standard and the flat call format can carry arguments as
    // serialized JSON or as an object. Only quote values, never field names.
    auto arguments = [&](json& call) {
        auto it = call.find("arguments");
        if (it == call.end()) return;
        if (it->is_string()) return quote_string(*it);
        std::vector<json*> pending{&*it};
        while (!pending.empty()) {
            json& value = *pending.back();
            pending.pop_back();
            if (value.is_string()) quote_string(value);
            else if (value.is_array() || value.is_object())
                for (auto& child : value) pending.push_back(&child);
        }
    };
    for (auto& msg : messages) {
        quote(msg, "content");
        quote(msg, "reasoning_content");
        quote(msg, "reasoning");
        auto content = msg.find("content");
        if (content != msg.end() && content->is_array()) {
            for (auto& part : *content) {
                const auto type = str_or(part, "type");
                if (type == "text" || type == "thinking" || type == "reasoning" ||
                    type == "reasoning_text") {
                    quote(part, "text");
                    quote(part, "thinking");
                    quote(part, "reasoning");
                    quote(part, "reasoning_content");
                    quote(part, "summary");
                }
            }
        }
        auto calls = msg.find("tool_calls");
        if (calls != msg.end() && calls->is_array()) {
            for (auto& call : *calls) {
                auto fn = call.find("function");
                arguments(call);
                if (fn != call.end()) arguments(*fn);
            }
        }
    }
}

/* Rewrite content parts in place: text stays, media becomes the marker and its bytes go to
 * `media` as (kind, bytes) in the order the markers appear in the rendered prompt. */
static int lower_content_parts(json& messages, const OaiDeps& d, const OaiLimits& lim,
                               std::vector<std::pair<MediaKind, std::vector<uint8_t>>>* media,
                               ApiError* err) {
    if (!messages.is_array()) { *err = err_bad("messages", "expected an array"); return RAD_E_INVAL; }
    if (messages.empty()) { *err = err_bad("messages", "must not be empty"); return RAD_E_INVAL; }

    /* Files (documents.h): a page's picture goes in only where a picture part would. */
    const bool doc_pictures = lim.allow_image && d.mm && d.mm->accepts(MediaKind::Image);
    int64_t doc_pages_left = d.docs ? d.docs->options().max_pages : 0;
    int n_docs = 0;

    for (auto& msg : messages) {
        if (!msg.is_object()) { *err = err_bad("messages[]", "expected an object"); return RAD_E_INVAL; }
        std::string role;
        auto rit = msg.find("role");
        if (rit == msg.end() || !rit->is_string()) {
            *err = err_bad("messages[].role", "expected a string");
            return RAD_E_INVAL;
        }
        role = rit->get<std::string>();
        if (role != "system" && role != "developer" && role != "user" &&
            role != "assistant" && role != "tool") {
            *err = err_bad("messages[].role", "unknown role \"" + role + "\"");
            return RAD_E_INVAL;
        }
        RAD_TRY(check_template_json(msg, role, err));

        auto cit = msg.find("content");
        if (cit == msg.end() || cit->is_null()) {
            if (role == "assistant") {
                if (!msg.contains("tool_calls")) msg["content"] = "";
                continue;
            }
            *err = err_bad("messages[].content",
                           "required for every message except an assistant message");
            return RAD_E_INVAL;
        }
        if (cit->is_string()) continue;
        if (!cit->is_array()) {
            *err = err_bad("messages[].content", "expected a string or an array of content parts");
            return RAD_E_INVAL;
        }

        /* A file part becomes several parts (documents.h); they are spliced in after the walk, so
         * its indices stay put, and its pictures' bytes join `media` in order as it goes. */
        std::vector<std::pair<size_t, json>> docs;
        for (size_t pi = 0; pi < cit->size(); ++pi) {
            json& part = cit->at(pi);
            std::string type;
            auto tit = part.find("type");
            if (tit == part.end() || !tit->is_string()) {
                *err = err_bad("messages[].content[].type", "expected a string");
                return RAD_E_INVAL;
            }
            type = tit->get<std::string>();

            if (is_document_part(type)) {
                json rep = json::array();
                RAD_TRY(expand_document(part, type, "messages[].content[]", d.docs, doc_pictures,
                                        &doc_pages_left, &n_docs, &rep, media, err));
                docs.emplace_back(pi, std::move(rep));
                continue;
            }

            if (type == "text" || type == "input_text" || type == "output_text") {
                if (!part.contains("text") || !part.at("text").is_string()) {
                    *err = err_bad("messages[].content[].text", "expected a string");
                    return RAD_E_INVAL;
                }
                /* The Responses API's names for a text part, in a Chat message: the chat
                 * layer reads only `text`, so the part is renamed on its way there. */
                part["type"] = "text";
                continue;
            }
            /* Reasoning carried as a part is moved onto the message by the chat layer
             * (core/text/chat.cpp); it is admitted here and left for that pass. */
            if (type == "thinking" || type == "reasoning" || type == "reasoning_text" ||
                type == "redacted_thinking")
                continue;
            /* Media parts (read_media_part) become a media_marker part, not text: the chat layer
             * joins text parts with a newline but a marker with nothing, matching the model's own
             * template (<|vision_end|> runs straight into the following text). As text, each
             * picture would add a '\n' token the model never saw. */
            {
                MediaKind kind;
                std::vector<uint8_t> bytes;
                const int mr = read_media_part(part, type, "messages[].content[]", d, lim, &kind,
                                               &bytes, err);
                if (mr < 0) return mr;
                if (mr > 0) {
                    media->emplace_back(kind, std::move(bytes));
                    part = json{ { "type", "media_marker" }, { "text", RAD_MEDIA_MARKER } };
                    continue;
                }
            }
            *err = err_bad("messages[].content[].type",
                           "unsupported content part type \"" + type + "\"");
            return RAD_E_INVAL;
        }
        if (!docs.empty()) {
            json spliced = json::array();
            size_t next = 0;
            for (size_t pi = 0; pi < cit->size(); ++pi) {
                if (next < docs.size() && docs[next].first == pi) {
                    for (json& p : docs[next].second) spliced.push_back(std::move(p));
                    ++next;
                } else {
                    spliced.push_back(std::move(cit->at(pi)));
                }
            }
            *cit = std::move(spliced);
        }
    }
    // Only ordinary text may quote the marker. Keep the structural check
    // below for unexpected keys, fields and forged marker objects.
    if (!media->empty()) quote_media_literals(messages);
    if (!media->empty() && spells_media_marker(messages, /*allow_content_markers=*/true)) {
        *err = err_bad("messages", std::string("a message contains \"") + RAD_MEDIA_MARKER +
                                       "\", which this server reserves for the place of a media "
                                       "part, in a request that carries media");
        return RAD_E_INVAL;
    }
    return RAD_OK;
}

/* Each marker becomes its media part's token run: the processor's placeholders (the model's pad
 * ids, which a hashed n-gram embedding reads like any other) with the model's surrounding markers
 * and timestamps. The encoder's rows replace the placeholder embeddings later (spec §11); here
 * only the ids and offsets, and so the rotary layout, are fixed.
 *
 * Media is processed here, on the request's worker, because decoding and resizing video is the
 * most expensive host work a request brings and must not stall the scheduler thread. */
static std::vector<std::pair<size_t, size_t>> slice_spans(
    const std::vector<std::pair<size_t, size_t>>& spans, size_t lo, size_t hi) {
    std::vector<std::pair<size_t, size_t>> out;
    for (const auto& s : spans) {
        if (s.second <= lo) continue;
        if (s.first >= hi) break;
        out.emplace_back(s.first > lo ? s.first - lo : 0, std::min(s.second, hi) - lo);
    }
    return out;
}

int tokenize_with_media(const std::string& rendered, const OaiDeps& d,
                        std::vector<std::pair<MediaKind, std::vector<uint8_t>>>& media,
                        const MediaOpts& opts, PromptInput* out, ApiError* err,
                        const std::vector<std::pair<size_t, size_t>>* input_spans) {
    out->text = rendered;
    auto pm = std::make_shared<mm::PromptMedia>();
    const std::string marker = RAD_MEDIA_MARKER;
    /* Whether the request carries several pictures: a processor with a multi-page mode picks it
     * for a picture whose mode the request did not name (mm::ImageMode::several). */
    size_t n_images = 0;
    for (const auto& m : media) n_images += m.first == MediaKind::Image ? 1 : 0;
    auto opts_for = [&](MediaKind k) {
        MediaOpts mo = opts;
        if (k == MediaKind::Image) mo.several_pictures = n_images > 1;
        return mo;
    };
    size_t pos = 0, mi = 0;
    for (;;) {
        size_t at = rendered.find(marker, pos);
        std::string seg = rendered.substr(pos, at == std::string::npos ? std::string::npos : at - pos);
        if (!seg.empty()) {
            /* add_special is false for every segment: the template already renders the special
             * tokens, and an extra BOS would shift every position after it. */
            auto ids = input_spans && !input_spans->empty()
                ? d.tok->encode_no_special_spans(seg, false,
                                                 slice_spans(*input_spans, pos, pos + seg.size()))
                : d.tok->encode(seg, false, /*parse_special=*/true);
            out->tokens.insert(out->tokens.end(), ids.begin(), ids.end());
        }
        if (at == std::string::npos) break;
        if (mi >= media.size()) {
            *err = err_bad("messages",
                           "the chat template rendered more media markers than the request had "
                           "media parts");
            return RAD_E_INVAL;
        }
        std::shared_ptr<mm::Item> item;
        std::string why;
        const int s = d.mm->prepare(media[mi].first, media[mi].second, opts_for(media[mi].first),
                                    &item, &why);
        if (s < 0 || !item) {
            *err = err_bad("messages[].content[]", "the media could not be used: " +
                                                       (why.empty() ? std::string(rad_strerror(s))
                                                                    : why));
            return s < 0 ? s : RAD_E_INVAL;
        }
        media[mi].second.clear();
        media[mi].second.shrink_to_fit();
        mm::Placed pl;
        pl.item = item;
        pl.tok = (int32_t)out->tokens.size();
        out->tokens.insert(out->tokens.end(), item->expand.begin(), item->expand.end());
        pm->items.push_back(std::move(pl));
        ++mi;
        pos = at + marker.size();
    }
    /* A media part the template rendered no marker for. Normally that is the template dropping
     * something it should not have, and it is refused. But a model whose clip is not in the token
     * stream at all (RadEncoderDecl::cross) has an item that expands to NO tokens, so there is no
     * marker for it to take and the item rides beside the prompt exactly as the transcription route
     * places it. The test is the item's own expansion rather than the model's name: an item that
     * expands to tokens and finds no marker has lost them, and one that expands to nothing has not. */
    while (mi < media.size()) {
        std::shared_ptr<mm::Item> item;
        std::string why;
        const int s = d.mm->prepare(media[mi].first, media[mi].second, opts_for(media[mi].first),
                                    &item, &why);
        if (s < 0 || !item) {
            *err = err_bad("messages[].content[]",
                           "the media could not be used: " +
                               (why.empty() ? std::string(rad_strerror(s)) : why));
            return s < 0 ? s : RAD_E_INVAL;
        }
        if (!item->expand.empty()) {
            *err = err_bad("messages",
                           "the chat template dropped a media part: the request carried more media "
                           "than the rendered prompt has markers for");
            return RAD_E_INVAL;
        }
        media[mi].second.clear();
        media[mi].second.shrink_to_fit();
        mm::Placed pl;
        pl.item = item;
        pl.tok  = (int32_t)out->tokens.size();
        pm->items.push_back(std::move(pl));
        ++mi;
    }
    pm->layout();
    out->media = std::move(pm);
    return RAD_OK;
}

/* ================================================================== the context bound
 *
 * The context clamps max_tokens instead of refusing the request. max_tokens is an upper bound and
 * the context is another that holds regardless, so refusing yields no tokens where clamping
 * yields the same ones. Clients commonly send a fixed large max_tokens and cannot compute the
 * remaining window without the tokeniser.
 *
 * A prompt that does not fit on its own is still an error, naming how much to cut.
 *
 * This is the one exception to "a 200 means every field was honoured": the vetted keys are
 * settings, this is a bound the context would hit anyway. The reply still says so through
 * finish_reason "length" and `usage`.
 */
/* The deployment's cap (OaiLimits::max_tokens_cap) clamps the same way. A max_tokens of 0
 * (the `--default-max-tokens auto` default) means what the context leaves, resolved here
 * against this prompt so the scheduler always sees a finite bound. */
static int clamp_max_tokens(size_t n_prompt, const OaiLimits& lim, const char* field,
                            OaiRequest* out, ApiError* err) {
    if (lim.max_tokens_cap > 0 &&
        (out->max_tokens <= 0 || (int64_t)out->max_tokens > lim.max_tokens_cap))
        out->max_tokens = (int32_t)lim.max_tokens_cap;

    if (lim.max_ctx <= 0) return RAD_OK;          /* no bound declared, nothing to clamp against */

    const int64_t room = lim.max_ctx - (int64_t)n_prompt;
    if (room <= 0) {
        /* Agents detect overflow by the message text to compact their history, so the sentence
         * carries both OpenAI's "maximum context length is N tokens" and llama-server's
         * "exceeds the available context size", beside OpenAI's code and llama-server's numbers. */
        char msg[384];
        snprintf(msg, sizeof msg,
                 "This model's maximum context length is %lld tokens: the request (%zu tokens) "
                 "exceeds the available context size (%lld tokens) and leaves nothing to generate "
                 "into; shorten the prompt by at least %lld tokens",
                 (long long)lim.max_ctx, n_prompt, (long long)lim.max_ctx, (long long)(1 - room));
        *err = err_bad(field, msg);
        err->message = msg;
        err->code = "context_length_exceeded";
        err->n_prompt_tokens = (int64_t)n_prompt;
        err->n_ctx = lim.max_ctx;
        return RAD_E_INVAL;
    }

    if (out->max_tokens <= 0) {
        out->max_tokens = (int32_t)std::min<int64_t>(room, INT32_MAX);
    } else if ((int64_t)out->max_tokens > room) {
        /* Debug, not Warn: clients sending a constant max_tokens trigger this on every normal
         * request. */
        RAD_DEBUG("max_tokens %d does not fit beside %zu prompt tokens in a %lld token context; "
                  "serving %lld", (int)out->max_tokens, n_prompt, (long long)lim.max_ctx,
                  (long long)room);
        out->max_tokens = (int32_t)room;
    }
    return RAD_OK;
}

/* ================================================================== chat */

/* The reasoning block by token id, and its budget.
 *
 * The render names the markers as text; the engine counts and closes the block by token, so the
 * markers are encoded here once per request. A marker that is not one token leaves the span
 * unknown: reasoning is still split out, but not counted and not closable by forcing a token.
 * The opener matters only when the reply must open its own block.
 *
 * Budget spellings: vLLM's `thinking_token_budget`, Qwen's `thinking_budget`, and llama.cpp's.
 * A budget on an unknown span is a 400 naming why, not unbounded reasoning. The deployment's
 * default applies only where the span is known. */
static int parse_thinking_budget(const json& b, const OaiDeps& d, const OaiLimits& lim,
                                 const ChatRender& render, const std::string& effective_effort,
                                 SamplingParams* sp, ApiError* err) {
    ReasoningSpan span;
    size_t n_close = 0, n_open = 0;
    if (!render.think_close.empty() && d.tok) {
        const std::vector<int32_t> c = d.tok->encode(render.think_close, false, true);
        std::vector<int32_t> o;
        if (!render.think_open.empty()) o = d.tok->encode(render.think_open, false, true);
        n_close = c.size();
        n_open  = o.size();
        /* An opener that is one control token followed by text (Gemma 4's `<|channel>thought`)
         * is found by that first token; the text after it counts as reasoning. An opener with a
         * second control token is not, since its first token may open something else. */
        bool open_first = o.size() > 1 && d.tok->reply_bytes(o[0]).empty() &&
                          !d.tok->token_bytes(o[0]).empty();
        for (size_t i = 1; open_first && i < o.size(); ++i)
            if (d.tok->reply_bytes(o[i]).empty()) open_first = false;
        if (c.size() >= 1 && c.size() <= (size_t)ReasoningSpan::kMaxSeq &&
            (render.think_starts_open ||
             (o.size() >= 1 && o.size() <= (size_t)ReasoningSpan::kMaxSeq) || open_first)) {
            span.close       = c[0];
            span.n_close     = (uint8_t)c.size();
            for (size_t i = 0; i < c.size(); ++i) span.close_seq[i] = c[i];
            if (c.size() > 1) {
                const std::vector<int32_t> c_nl = d.tok->encode(render.think_close + "\n", false, true);
                if (c_nl.size() == c.size() &&
                    std::equal(c.begin(), c.end() - 1, c_nl.begin()) &&
                    c_nl.back() != c.back())
                    span.close_alt_last = c_nl.back();
            }
            if (open_first || o.size() == 1) {
                span.open   = o[0];
                span.n_open = 1;
                span.open_seq[0] = o[0];
            } else if (!render.think_starts_open && o.size() > 1) {
                span.open   = o[0];
                span.n_open = (uint8_t)o.size();
                for (size_t i = 0; i < o.size(); ++i) span.open_seq[i] = o[i];
                /* The parser trims leading whitespace. Muse can emit " to" instead of "to"
                 * after the assistant header. Accept it only if the rest still matches. */
                const auto spaced = d.tok->encode(" " + render.think_open, false, true);
                if (spaced.size() == o.size() && spaced.front() != o.front() &&
                    std::equal(o.begin() + 1, o.end(), spaced.begin() + 1))
                    span.open_alt_first = spaced.front();
                const std::vector<int32_t> o_nl = d.tok->encode(render.think_open + "\n", false, true);
                if (o_nl.size() == o.size() &&
                    std::equal(o.begin(), o.end() - 1, o_nl.begin()) &&
                    o_nl.back() != o.back())
                    span.open_alt_last = o_nl.back();
            }
            span.starts_open = render.think_starts_open;
            /* A one-token message header the reply opens with, ahead of the opener. */
            if (span.open >= 0 && !render.think_frame.empty()) {
                const std::vector<int32_t> f = d.tok->encode(render.think_frame, false, true);
                if (f.size() == 1 && f[0] != span.open && f[0] != span.close) span.frame = f[0];
            }
        }
    }
    sp->reasoning = span;

    ThinkingTokenRange range;
    bool has_range = false;
    if (auto it = lim.reasoning_effort_budgets.find(effective_effort);
        !effective_effort.empty() && it != lim.reasoning_effort_budgets.end()) {
        range = it->second;
        has_range = true;
    }

    int64_t budget = -1;
    const char* named = nullptr;
    for (const char* k : { "thinking_token_budget", "thinking_budget", "thinking_budget_tokens",
                           "reasoning_budget_tokens" }) {
        auto it = b.find(k);
        if (it == b.end() || it->is_null()) continue;
        int64_t v = 0;
        if (!get_int(b, k, &v, err)) return RAD_E_INVAL;
        /* A negative budget means "none" (llama.cpp) and still overrides the deployment's
         * default. */
        if (v < 0) v = -1;
        if (named && v != budget) {
            *err = err_bad(k, std::string("disagrees with ") + named + ", which is the same field");
            return RAD_E_INVAL;
        }
        budget = v;
        named = k;
    }
    /* The grouped spellings carry the same budget: OpenRouter's `reasoning.max_tokens`
     * and Anthropic's `thinking.budget_tokens`. A second, disagreeing budget is refused
     * like the flat spellings above. */
    {
        struct Grouped { const char* outer; const char* inner; const char* name; };
        for (const Grouped g :
             { Grouped{ "reasoning", "max_tokens", "reasoning.max_tokens" },
               Grouped{ "thinking", "budget_tokens", "thinking.budget_tokens" } }) {
            auto outer = b.find(g.outer);
            if (outer == b.end() || !outer->is_object()) continue;
            auto inner = outer->find(g.inner);
            if (inner == outer->end() || inner->is_null()) continue;
            int64_t v = 0;
            if (!get_int(*outer, g.inner, &v, err)) return RAD_E_INVAL;
            if (v < 0) v = -1;
            if (named && v != budget) {
                *err = err_bad(g.name, std::string("disagrees with ") + named +
                                           ", which is the same field");
                return RAD_E_INVAL;
            }
            budget = v;
            named = g.name;
        }
    }
    int64_t minimum = range.min_tokens;
    const char* min_named = nullptr;
    if (auto ro = b.find("reasoning"); ro != b.end() && ro->is_object()) {
        auto it = ro->find("min_tokens");
        if (it != ro->end() && !it->is_null()) {
            if (!get_int(*ro, "min_tokens", &minimum, err)) return RAD_E_INVAL;
            if (minimum < 0 || minimum > INT32_MAX) {
                *err = err_bad("reasoning.min_tokens", "must be between 0 and 2147483647");
                return RAD_E_INVAL;
            }
            min_named = "reasoning.min_tokens";
        }
    }
    if (!named)
        budget = has_range ? range.max_tokens : lim.default_thinking_budget;
    if (budget > INT32_MAX) {
        *err = err_bad(named ? named : "reasoning.max_tokens",
                       "must be at most 2147483647");
        return RAD_E_INVAL;
    }
    if (budget >= 0 && minimum > budget) {
        *err = err_bad(min_named ? min_named : named ? named : "reasoning",
                       "minimum thinking tokens cannot exceed the maximum");
        return RAD_E_INVAL;
    }
    if (minimum == 0 && budget < 0) return RAD_OK;
    std::string configured = "reasoning-effort-budgets." + effective_effort;
    const char* field = min_named ? min_named : named ? named : configured.c_str();
    /* Deployment defaults are conditional on a countable block, as the existing maximum is. */
    if (!span.known() && !min_named && !named) return RAD_OK;
    if (!span.known()) {
        std::string why;
        if (render.think_close.empty())
            why = "this model's chat template has no reasoning block to hold bounds on";
        else if (n_close == 0 || n_close > (size_t)ReasoningSpan::kMaxSeq)
            why = "this model's reasoning block ends in `" + render.think_close + "`, which is " +
                  std::to_string(n_close) + " tokens, exceeding the " +
                  std::to_string(ReasoningSpan::kMaxSeq) + "-token reasoning delimiter limit";
        else
            why = "this reply has to open its own reasoning block, and the opener `" +
                  render.think_open + "` is " + std::to_string(n_open) + " tokens, exceeding the " +
                  std::to_string(ReasoningSpan::kMaxSeq) + "-token reasoning delimiter limit";
        *err = err_unsupported(field, why);
        return RAD_E_UNSUPPORTED;
    }
    sp->thinking_min_tokens = (int32_t)minimum;
    sp->thinking_budget = (int32_t)budget;
    return RAD_OK;
}

/* Logprobs, in each endpoint's spelling, into one count.
 *
 *   chat         `logprobs` true, with `top_logprobs` alternatives (0 when absent, OpenAI's default)
 *   completions  `logprobs` the number of alternatives, OpenAI's legacy integer
 *   any          llama-server's `n_probs`, which wins over both
 *
 * A count of 0 still returns each token's own logprob on chat (OpenAI's meaning) and nothing on
 * completions (llama-server treats `logprobs` 0 and `n_probs` 0 as off). Values are the raw
 * distribution's, as OpenAI and llama-server report them. */
static int parse_logprobs(const json& b, const OaiLimits& lim, Endpoint ep, OaiRequest* out,
                          ApiError* err) {
    bool want = false;
    int64_t top = 0;
    const char* field = "logprobs";
    if (ep == Endpoint::Chat) {
        if (!get_bool(b, "logprobs", &want, err)) return RAD_E_INVAL;
        if (!get_int(b, "top_logprobs", &top, err)) return RAD_E_INVAL;
        auto t = b.find("top_logprobs");
        const bool named = t != b.end() && !t->is_null();
        if (!want && named) {
            *err = err_bad("top_logprobs", "requires logprobs to be true");
            return RAD_E_INVAL;
        }
        if (named) field = "top_logprobs";
    } else {
        auto lit = b.find("logprobs");
        if (lit != b.end() && !lit->is_null()) {
            if (!lit->is_number_integer()) {
                *err = err_bad("logprobs", "expected an integer (the number of alternatives)");
                return RAD_E_INVAL;
            }
            top = lit->get<int64_t>();
            want = top > 0;
        }
    }
    auto np = b.find("n_probs");
    if (np != b.end() && !np->is_null()) {
        if (!np->is_number_integer()) {
            *err = err_bad("n_probs", "expected an integer (the number of alternatives)");
            return RAD_E_INVAL;
        }
        top = np->get<int64_t>();
        want = top > 0;
        field = "n_probs";
    }
    if (top < 0 || top > RAD_MAX_LOGPROBS) {
        *err = err_bad(field, "must be in [0, " + std::to_string(RAD_MAX_LOGPROBS) + "]");
        return RAD_E_INVAL;
    }
    if (want && !lim.supports_logprobs) {
        *err = err_unsupported(field, "the kernel libraries loaded have no sample_logprobs");
        return RAD_E_UNSUPPORTED;
    }
    out->want_logprobs = want;
    out->n_logprobs = (int)top;
    out->sp.n_probs = want ? (int)top : -1;
    return RAD_OK;
}

/* The history is tokenised again rather than the generation prompt alone: what has to hold is
 * that the history's own tokens are the prompt's first ones, which a match at the end does not
 * show where a merge reaches across the boundary. The tokenizer's segment cache has just seen the
 * same text, so the second pass costs little. */
int64_t chat_history_end(const ITokenizer& tok, const std::string& rendered,
                         const std::string& generation_prompt, const std::vector<int32_t>& tokens,
                         int64_t lead,
                         const std::vector<std::pair<size_t, size_t>>* input_spans) {
    if (generation_prompt.empty() || generation_prompt.size() >= rendered.size() ||
        !rendered.ends_with(generation_prompt) || lead < 0 || lead > (int64_t)tokens.size())
        return 0;
    const size_t n = rendered.size() - generation_prompt.size();
    const std::string prefix = rendered.substr(0, n);
    const std::vector<int32_t> h = input_spans && !input_spans->empty()
        ? tok.encode_no_special_spans(prefix, false, slice_spans(*input_spans, 0, n))
        : tok.encode(prefix, false, /*parse_special=*/true);
    const int64_t end = lead + (int64_t)h.size();
    if (h.empty() || end >= (int64_t)tokens.size() ||
        !std::equal(h.begin(), h.end(), tokens.begin() + lead))
        return 0;
    return end;
}

int parse_chat_request_json(const json& b, const OaiDeps& d, const OaiLimits& lim,
                            OaiRequest* out, ApiError* err) {
    RAD_TRY(vet_keys(b, Endpoint::Chat, err));
    if (!read_return_tokens(b, false, out, err)) return RAD_E_INVAL;

    begin_request(out, Endpoint::Chat, "chatcmpl-", lim);
    if (!lim.version.empty()) out->system_fingerprint = "radiance-" + lim.version;
    if (!read_model(b, lim, out, err)) return RAD_E_INVAL;

    RAD_TRY(parse_sampling(b, lim, out, err));
    std::string schema_json;
    RAD_TRY(parse_output_format(b, d, out, err, &schema_json));

    RAD_TRY(parse_logprobs(b, lim, Endpoint::Chat, out, err));

    if (!d.chat) {
        *err = err_not_implemented(
            "/v1/chat/completions requires a chat template; this model was loaded "
            "without one. Use /v1/completions");
        return RAD_E_UNSUPPORTED;
    }

    auto mit = b.find("messages");
    if (mit == b.end()) { *err = err_bad("messages", "is required"); return RAD_E_INVAL; }
    json messages = *mit;
    /* Deprecated functions-API turns in current form: an assistant `function_call` becomes one
     * tool call and a `function` message its result, paired by synthesised call ids. */
    if (messages.is_array()) {
        std::string call_id;
        int n_calls = 0;
        for (json& m : messages) {
            const std::string role = str_or(m, "role");
            auto fc = m.find("function_call");
            if (role == "assistant" && fc != m.end() && fc->is_object() && !m.contains("tool_calls")) {
                call_id = "call_" + std::to_string(n_calls++);
                m["tool_calls"] = json::array(
                    { json{ { "id", call_id }, { "type", "function" }, { "function", *fc } } });
                m.erase("function_call");
            } else if (role == "function") {
                m["role"] = "tool";
                m["tool_call_id"] = call_id;
            }
        }
    }
    if (messages.is_array()) {
        out->n_messages = (int)messages.size();
        for (auto it = messages.rbegin(); it != messages.rend(); ++it) {
            if (!it->is_object() || !it->contains("role") || it->at("role") != "user") continue;
            const auto cit = it->find("content");
            if (cit == it->end()) break;
            /* Keep at most 160 bytes, copying no more than that from a possibly huge message,
             * and cut on a UTF-8 lead byte. */
            constexpr size_t kKeep = 160;
            std::string t;
            auto take = [&t](const std::string& s) {
                if (t.size() <= kKeep) t.append(s, 0, kKeep + 1 - t.size());
            };
            if (cit->is_string()) take(cit->get_ref<const std::string&>());
            else if (cit->is_array())
                for (const auto& part : *cit)
                    if (str_or(part, "type") == "text") take(str_or(part, "text"));
            for (char& c : t) if (c == '\n' || c == '\r' || c == '\t') c = ' ';
            if (t.size() > kKeep) {
                size_t cut = kKeep - 3;
                while (cut > 0 && ((unsigned char)t[cut] & 0xC0) == 0x80) --cut;
                t.resize(cut);
                t += "...";
            }
            out->last_user = std::move(t);
            break;
        }
    }

    /* OpenAI's deprecated functions API: `functions` is `tools` with each entry unwrapped, and
     * `function_call` is `tool_choice` ("none", "auto" or {"name": ...}). Rewritten into the
     * current fields and refused alongside them. The old API returns at most one call, so the
     * grammar admits one. */
    json legacy_tools, legacy_tc;
    const json* tools_src = nullptr;
    const json* tc_src = nullptr;
    auto fns = b.find("functions");
    if (fns != b.end() && !fns->is_null()) {
        if (b.contains("tools") && !b.at("tools").is_null()) {
            *err = err_bad("functions", "send `tools` or the deprecated `functions`, not both");
            return RAD_E_INVAL;
        }
        if (!fns->is_array()) { *err = err_bad("functions", "expected an array"); return RAD_E_INVAL; }
        legacy_tools = json::array();
        for (const json& f : *fns) legacy_tools.push_back(json{ { "type", "function" }, { "function", f } });
        tools_src = &legacy_tools;
        out->legacy_functions = true;
    } else if (auto tit = b.find("tools"); tit != b.end() && !tit->is_null()) {
        tools_src = &*tit;
    }
    auto fcall = b.find("function_call");
    if (fcall != b.end() && !fcall->is_null()) {
        if (b.contains("tool_choice") && !b.at("tool_choice").is_null()) {
            *err = err_bad("function_call",
                           "send `tool_choice` or the deprecated `function_call`, not both");
            return RAD_E_INVAL;
        }
        if (fcall->is_string()) {
            legacy_tc = *fcall;
        } else if (fcall->is_object() && fcall->contains("name") && fcall->at("name").is_string()) {
            legacy_tc = json{ { "type", "function" },
                              { "function", { { "name", fcall->at("name") } } } };
        } else {
            *err = err_bad("function_call", "expected \"none\", \"auto\" or {\"name\": ...}");
            return RAD_E_INVAL;
        }
        tc_src = &legacy_tc;
    } else if (auto tcit = b.find("tool_choice"); tcit != b.end() && !tcit->is_null()) {
        tc_src = &*tcit;
    }

    /* tools and tool_choice. The Responses API spells a function tool flat
     * ({"type":"function","name":..., "parameters":...}) where Chat nests it under
     * `function`; unified SDKs send the flat form to both, so it is folded into the
     * nested one here, as the deprecated `functions` list is above. */
    json tools = json::array();
    if (tools_src) {
        if (!tools_src->is_array()) { *err = err_bad("tools", "expected an array"); return RAD_E_INVAL; }
        for (const auto& t : *tools_src) {
            json tool = t;
            if (tool.is_object() && tool.contains("type") && tool.at("type") == "function" &&
                !tool.contains("function") && tool.contains("name") &&
                tool.at("name").is_string()) {
                json fn = json::object();
                for (auto it = tool.begin(); it != tool.end(); ++it)
                    if (it.key() != "type") fn[it.key()] = it.value();
                tool = json{ { "type", "function" }, { "function", std::move(fn) } };
            }
            if (!tool.is_object() || !tool.contains("type") || tool.at("type") != "function" ||
                !tool.contains("function") || !tool.at("function").is_object() ||
                !tool.at("function").contains("name") ||
                !tool.at("function").at("name").is_string()) {
                *err = err_bad("tools[]",
                               "expected {\"type\":\"function\",\"function\":{\"name\":...}}");
                return RAD_E_INVAL;
            }
            tools.push_back(std::move(tool));
        }
        out->n_tools = (int)tools.size();
    }

    /* A forced choice ("required", or an object naming one function) makes the call grammar the
     * whole reply instead of a lazy one: reasoning, then the calls (one when
     * `parallel_tool_calls` is false), then the end. A named function narrows the calls to it. */
    std::string tool_choice = "auto", named;
    if (tc_src) {
        if (tc_src->is_string()) {
            tool_choice = tc_src->get<std::string>();
        } else if (tc_src->is_object()) {
            auto f = tc_src->find("function");
            if ((f == tc_src->end() || !f->is_object()) && tc_src->contains("name") &&
                tc_src->at("name").is_string()) {
                /* The flat Responses spelling: {"type":"function","name":...}. */
                named = tc_src->at("name").get<std::string>();
            } else if (f == tc_src->end() || !f->is_object() || !f->contains("name") ||
                !f->at("name").is_string()) {
                *err = err_bad("tool_choice",
                               "an object tool_choice must be {\"type\":\"function\","
                               "\"function\":{\"name\":...}}");
                return RAD_E_INVAL;
            } else {
                named = f->at("name").get<std::string>();
            }
            if (named.empty()) {
                *err = err_bad("tool_choice", "tool name must not be empty");
                return RAD_E_INVAL;
            }
            tool_choice = "required";
        } else {
            *err = err_bad("tool_choice", "expected a string or an object");
            return RAD_E_INVAL;
        }
    }
    if (tool_choice == "none") {
        tools = json::array();
    } else if (tool_choice == "required") {
        if (tools.empty()) {
            *err = err_bad("tool_choice", "a tool call is required, but `tools` is empty");
            return RAD_E_INVAL;
        }
        if (!named.empty() &&
            std::none_of(tools.begin(), tools.end(), [&](const json& t) {
                return t.at("function").at("name") == named;
            })) {
            *err = err_bad("tool_choice", "names \"" + named + "\", which is not in `tools`");
            return RAD_E_INVAL;
        }
        if (!schema_json.empty() || !out->sp.grammar.empty()) {
            *err = err_bad("tool_choice", "a forced tool call is the whole reply, so it cannot be "
                                          "combined with `response_format` or `grammar`");
            return RAD_E_INVAL;
        }
    } else if (tool_choice != "auto") {
        *err = err_bad("tool_choice", "must be \"none\", \"auto\", \"required\", or an object");
        return RAD_E_INVAL;
    }

    /* Enforced by the grammar: the reply grammar emits a repeatable call section only when this
     * is true. */
    bool parallel = true;
    if (out->legacy_functions) parallel = false;
    else if (!get_bool(b, "parallel_tool_calls", &parallel, err)) return RAD_E_INVAL;

    if (!tools.empty() && !d.chat->supports_tools()) {
        /* A probe that threw says so: the template may declare tools and call something the
         * engine lacks (ChatCaps::probe_error). */
        const std::string probe = d.chat->tools_probe_error();
        *err = err_unsupported("tools",
                               probe.empty()
                                   ? "this model's chat template does not declare tool support"
                                   : "this model's chat template failed the tool capability "
                                     "probe: " + probe);
        return RAD_E_UNSUPPORTED;
    }
    if (!tools.empty()) {
        const std::string why = d.chat->tool_refusal();
        if (!why.empty()) {
            *err = err_unsupported("tools", "this model's tool calls cannot be read back: " + why);
            return RAD_E_UNSUPPORTED;
        }
    }
    out->tools_present = !tools.empty();

    ChatRenderOptions opt;
    opt.quiet = lim.probe;
    opt.tool_choice = tool_choice;
    opt.tool_name = named;
    opt.parallel_tool_calls = parallel;
    const bool agp_named = b.contains("add_generation_prompt") && !b.at("add_generation_prompt").is_null();
    if (!get_bool(b, "add_generation_prompt", &opt.add_generation_prompt, err)) return RAD_E_INVAL;

    /* llama.cpp's `reasoning_format`: "none" leaves reasoning in `content` between the template's
     * markers; "auto" and "deepseek" move it to `reasoning_content` (the default behaviour).
     * "deepseek-legacy" (both at once) is not served. */
    std::string rfmt;
    if (!opt_str(b, "reasoning_format", &rfmt, err)) return RAD_E_INVAL;
    if (rfmt == "deepseek-legacy") {
        *err = err_unsupported("reasoning_format", "\"deepseek-legacy\" keeps the reasoning in "
                               "`content` and `reasoning_content` both, which is not served; send "
                               "\"none\" or \"deepseek\"");
        return RAD_E_UNSUPPORTED;
    } else if (!rfmt.empty() && rfmt != "none" && rfmt != "auto" && rfmt != "deepseek") {
        *err = err_bad("reasoning_format", "must be \"none\", \"auto\" or \"deepseek\"");
        return RAD_E_INVAL;
    }

    /* Assistant prefill: a conversation ending in an assistant message is continued, not
     * answered (llama.cpp's default and Anthropic's meaning). vLLM's `continue_final_message`
     * requests it explicitly: true, or llama.cpp's "content" / "reasoning_content". Naming
     * `add_generation_prompt` opens a new turn instead, as in vLLM; naming it true together with
     * `continue_final_message` is refused, as in llama.cpp. */
    {
        std::string cont;
        auto cf = b.find("continue_final_message");
        if (cf != b.end() && !cf->is_null()) {
            if (cf->is_boolean()) cont = cf->get<bool>() ? "auto" : "";
            else if (cf->is_string() && (*cf == "content" || *cf == "reasoning_content"))
                cont = cf->get<std::string>();
            else {
                *err = err_bad("continue_final_message",
                               "expected a boolean, \"content\" or \"reasoning_content\"");
                return RAD_E_INVAL;
            }
            if (!cont.empty() && agp_named && opt.add_generation_prompt) {
                *err = err_bad("continue_final_message",
                               "cannot be combined with add_generation_prompt true");
                return RAD_E_INVAL;
            }
        }
        const json* last = messages.is_array() && !messages.empty() ? &messages.back() : nullptr;
        const bool ends_assistant = last && str_or(*last, "role") == "assistant";
        if (cont.empty() && cf == b.end() && ends_assistant && !agp_named) cont = "auto";
        if (!cont.empty()) {
            if (!ends_assistant) {
                *err = err_bad("continue_final_message",
                               "the last message is not an assistant message to continue");
                return RAD_E_INVAL;
            }
            if (last->contains("tool_calls") && !last->at("tool_calls").is_null() &&
                !last->at("tool_calls").empty()) {
                *err = err_bad("messages", "an assistant message that made tool calls cannot be "
                                           "continued");
                return RAD_E_INVAL;
            }
            if (messages.size() >= 2 && str_or(messages[messages.size() - 2], "role") == "assistant") {
                *err = err_bad("messages", "two assistant messages at the end cannot be "
                                           "continued");
                return RAD_E_INVAL;
            }
            opt.continue_final = cont;
            opt.add_generation_prompt = false;
            const json& c = last->contains("content") ? last->at("content") : json();
            if (c.is_string()) out->continued = c.get<std::string>();
            else if (c.is_array())
                for (const json& p : c) {
                    const std::string pt = str_or(p, "type");
                    if (pt == "text" || pt == "input_text" || pt == "output_text")
                        out->continued += str_or(p, "text");
                }
        }
    }

    /* The caller's constraint goes into the render, which merges it with the format's tool-call
     * syntax into one grammar: a raw GBNF as `grammar`, a `response_format` as its schema. */
    opt.grammar     = out->sp.grammar;
    opt.json_schema = schema_json;

    std::string effective_effort;
    RAD_TRY(parse_thinking(b, lim, &opt, &effective_effort, err));
    out->reasoning_effort = effective_effort;
    /* The request's reasoning_format overrides the deployment's (--reasoning-format), applied by
     * parse_thinking's template defaults. */
    if (!rfmt.empty()) opt.reasoning_format = rfmt;

    std::vector<std::pair<MediaKind, std::vector<uint8_t>>> media;
    RAD_TRY(lower_content_parts(messages, d, lim, &media, err));
    if (!media.empty() && (spells_media_marker(tools) ||
                           (b.contains("chat_template_kwargs") &&
                            spells_media_marker(b["chat_template_kwargs"])))) {
        *err = err_bad("tools", std::string("tools or chat_template_kwargs contains \"") +
                                    RAD_MEDIA_MARKER +
                                    "\", which this server reserves for the place of a media part, "
                                    "in a request that carries media");
        return RAD_E_INVAL;
    }
    opt.split_media = !media.empty();

    ChatRender render;
    std::string why;
    const int rs = d.chat->apply(messages, tools, opt, &render, &why);
    if (rs < 0) {
        *err = template_refusal(opt, lim, rs, why);
        return rs;
    }
    if (render.prompt.empty()) {
        *err = err_bad("messages", "the chat template rendered an empty prompt");
        return RAD_E_INVAL;
    }

    /* A requested constraint that came back without a grammar is refused, not served
     * unconstrained. */
    if (render.grammar.empty() && !(opt.grammar.empty() && opt.json_schema.empty())) {
        *err = err_unsupported(opt.json_schema.empty() ? "grammar" : "response_format",
                               "this model's chat template produced no grammar for it, so the "
                               "constraint could not be enforced");
        return RAD_E_UNSUPPORTED;
    }

    /* What the render decided. A tool-calling template may return a grammar when none went in;
     * it is lazy, so the reply is free prose until a call starts. Dropping `grammar_lazy` would
     * force every reply to be a tool call. */
    out->sp.grammar          = render.grammar;
    out->sp.grammar_lazy     = render.grammar_lazy;
    out->sp.grammar_triggers = render.grammar_triggers;
    out->sp.grammar_prefix   = render.generation_prompt;
    out->reply_parser        = render.parser;
    out->preserved_tokens    = render.preserved_tokens;
    out->parse_tools         = out->tools_present && render.parser != nullptr;
    RAD_TRY(parse_thinking_budget(b, d, lim, render, effective_effort, &out->sp, err));
    /* A call quoted while thinking arms no lazy call grammar; the parser decides it later. */
    out->sp.grammar_after_reasoning = render.grammar_after_reasoning && out->sp.grammar_lazy &&
                                      out->sp.reasoning.known();

    /* The format's end-of-turn markers join the caller's stop strings; both end generation with
     * `finish_reason: "stop"` (sink.cpp). n_client_stops records where the caller's end. */
    out->n_client_stops = out->stop.size();
    for (const auto& s : render.additional_stops)
        if (std::find(out->stop.begin(), out->stop.end(), s) == out->stop.end())
            out->stop.push_back(s);

    /* A reply starting inside the reasoning block applies its stop strings only after the
     * block's closer (Detokenizer::defer_stops_until). */
    if (render.think_starts_open && !render.think_close.empty())
        out->stops_after = render.think_close;

    /* The grammar may be the caller's or the template's own. */
    RAD_TRY(compile_grammar(d, out, out->tools_present ? "tools" : "grammar", err));

    const std::string& rendered = render.prompt;

    PromptInput p;
    if (media.empty()) {
        /* add_special is false: the template renders the model's special tokens; BOS is placed
         * below. Control tokens inside caller-supplied message/tool spans are tokenised as
         * ordinary text so user content cannot inject control tokens. */
        p.tokens = d.tok->encode_no_special_spans(rendered, false, render.input_spans);
        p.text = rendered;
    } else {
        MediaOpts mo;
        mo.image_mode = out->image_mode;
        mo.image_base_size = out->image_base_size;
        mo.image_size = out->image_size;
        RAD_TRY(tokenize_with_media(rendered, d, media, mo, &p, err, &render.input_spans));
    }
    /* A tokenizer that states add_bos gets exactly one BOS in front. The render drops a BOS the
     * template writes when add_bos is set (ChatTemplate, as llama.cpp's chat does, which leaves it
     * to the tokenizer), and some templates never write one, so it is added here unless the
     * prompt already starts with it. A media run's placeholders shift by one with it. */
    int64_t lead = 0;
    {
        const ITokenizer::VocabInfo vi = d.tok->vocab_info();
        if (vi.add_bos && vi.bos >= 0 && (p.tokens.empty() || p.tokens.front() != vi.bos)) {
            p.tokens.insert(p.tokens.begin(), vi.bos);
            lead = 1;
            if (p.media) {
                for (auto& pl : p.media->items) pl.tok += 1;
                p.media->layout();
            }
        }
    }
    if (p.tokens.empty()) {
        *err = err_bad("messages", "the rendered prompt tokenised to nothing");
        return RAD_E_INVAL;
    }
    /* The next turn of this conversation renders the same history and replaces the generation
     * prompt with the reply, so the two prompts part where the history ends; a template that puts
     * a block before the assistant prefix (a reasoning effort, which may change every turn) moves
     * that point further from the prompt's end. The scheduler snapshots the linear state there
     * (Request::history_end). A media prompt's tokens are not its text's, so it is left out. */
    if (media.empty() && opt.add_generation_prompt) {
        p.history_end = chat_history_end(*d.tok, rendered, render.generation_prompt, p.tokens, lead,
                                         &render.input_spans);
        RAD_DEBUG("chat: generation prompt of %zu bytes; the history ends at token %lld of %zu",
                  render.generation_prompt.size(), (long long)p.history_end, p.tokens.size());
    }
    RAD_TRY(clamp_max_tokens(p.tokens.size(), lim, "messages", out, err));
    if (out->sp.thinking_min_tokens > 0) {
        /* The body minimum still needs its closer and at least one answer token. A reply that has
         * to open its own block also spends the opener (and, on Inkling, its frame) here. */
        const int64_t n_close = std::max<int64_t>(out->sp.reasoning.n_close, 1);
        const int64_t n_open  = std::max<int64_t>(out->sp.reasoning.n_open, 1);
        int64_t need = (int64_t)out->sp.thinking_min_tokens + n_close + 1;
        if (!out->sp.reasoning.starts_open && out->sp.reasoning.open >= 0) need += n_open;
        if (!out->sp.reasoning.starts_open && out->sp.reasoning.frame >= 0) ++need;
        if (out->max_tokens < need) {
            *err = err_bad("reasoning.min_tokens",
                           "the request permits " + std::to_string(out->max_tokens) +
                           " output tokens, but this minimum needs at least " +
                           std::to_string(need) + " including a close and answer token");
            return RAD_E_INVAL;
        }
    }
    out->prompts.push_back(std::move(p));
    return RAD_OK;
}

int parse_chat_request(const std::string& body, const OaiDeps& d, const OaiLimits& lim,
                       OaiRequest* out, ApiError* err) {
    json b;
    RAD_TRY(parse_request_object(body, lim, &b, err));
    return parse_chat_request_json(b, d, lim, out, err);
}

/* ================================================================== completions */

int precheck_request(const std::string& body, Endpoint ep, bool native, ApiError* err,
                     bool control_vector_names) {
    OaiLimits lim;
    lim.max_n = INT_MAX;
    lim.max_stops = INT64_MAX;
    lim.max_stop_bytes = INT64_MAX;
    lim.control_vector_names = control_vector_names;
    json b;
    RAD_TRY(parse_request_object(body, lim, &b, err));
    RAD_TRY(vet_keys(b, ep, err, native));
    OaiRequest r;
    if (!read_return_tokens(b, native, &r, err)) return RAD_E_INVAL;
    return parse_sampling(b, lim, &r, err);
}

int parse_completion_request_json(const json& b, const OaiDeps& d, const OaiLimits& lim,
                                  OaiRequest* out, ApiError* err, bool native) {
    RAD_TRY(vet_keys(b, Endpoint::Completion, err, native));
    if (!read_return_tokens(b, native, out, err)) return RAD_E_INVAL;

    begin_request(out, Endpoint::Completion, "cmpl-", lim);
    if (!lim.version.empty()) out->system_fingerprint = "radiance-" + lim.version;
    if (!read_model(b, lim, out, err)) return RAD_E_INVAL;

    RAD_TRY(parse_sampling(b, lim, out, err));
    RAD_TRY(parse_output_format(b, d, out, err));

    RAD_TRY(compile_grammar(d, out, b.contains("grammar") ? "grammar" : "response_format", err));

    if (!get_bool(b, "echo", &out->echo, err)) return RAD_E_INVAL;

    /* llama-server's `preserved_tokens`: control tokens in these strings are rendered in the
     * text rather than dropped. Bounded like stop strings, since the decoder checks each per
     * token. */
    {
        auto pt = b.find("preserved_tokens");
        if (pt != b.end() && !pt->is_null()) {
            if (!pt->is_array() || pt->size() > (size_t)lim.max_stops) {
                *err = err_bad("preserved_tokens", "expected an array of at most " +
                                                       std::to_string(lim.max_stops) + " strings");
                return RAD_E_INVAL;
            }
            for (const auto& s : *pt) {
                if (!s.is_string() || s.get<std::string>().size() > (size_t)lim.max_stop_bytes) {
                    *err = err_bad("preserved_tokens", "expected strings of at most " +
                                                           std::to_string(lim.max_stop_bytes) +
                                                           " bytes");
                    return RAD_E_INVAL;
                }
                out->preserved_tokens.push_back(s.get<std::string>());
            }
        }
    }

    RAD_TRY(parse_logprobs(b, lim, Endpoint::Completion, out, err));
    /* `echo` with logprobs would need the prompt's logprobs, which never leave the card. */
    if (out->echo && out->want_logprobs) {
        *err = err_unsupported("echo", "logprobs for the prompt are not returned; send echo "
                                       "without logprobs, or logprobs without echo");
        return RAD_E_UNSUPPORTED;
    }

    auto pit = b.find("prompt");
    if (pit == b.end() || pit->is_null()) {
        *err = err_bad("prompt", "is required");
        return RAD_E_INVAL;
    }

    /* A raw prompt has no template or roles to protect, so control tokens in it are parsed, as
     * in vLLM and llama.cpp: a client rendering its own template means "<|im_start|>" as the
     * token. Token ids can name any control token anyway. */
    auto push_text = [&](const std::string& s) {
        PromptInput p;
        p.text = s;
        p.tokens = d.tok->encode(s, true, /*parse_special=*/true);
        out->prompts.push_back(std::move(p));
    };
    auto push_ids = [&](const json& arr) -> int {
        PromptInput p;
        RAD_TRY(token_ids(arr, "prompt", &p.tokens, err));
        p.text = d.tok->decode(p.tokens);
        out->prompts.push_back(std::move(p));
        return RAD_OK;
    };

    /* llama-server's mixed prompt: strings and token ids in one array form one prompt, strings
     * tokenised in place, BOS only on the first element. */
    bool mixed = false;
    if (native && pit->is_array()) {
        bool s = false, n = false;
        for (const auto& v : *pit) { s = s || v.is_string(); n = n || v.is_number_integer(); }
        mixed = s && n;
    }
    if (mixed) {
        PromptInput p;
        bool first = true;
        for (const auto& v : *pit) {
            if (v.is_string()) {
                const std::vector<int32_t> t = d.tok->encode(v.get<std::string>(), first, true);
                p.tokens.insert(p.tokens.end(), t.begin(), t.end());
            } else {
                int32_t id = 0;
                if (!v.is_number_integer() || !token_id(v, &id)) {
                    *err = err_bad("prompt", "a mixed prompt holds strings and token ids only");
                    return RAD_E_INVAL;
                }
                p.tokens.push_back(id);
            }
            first = false;
        }
        p.text = d.tok->decode(p.tokens);
        out->prompts.push_back(std::move(p));
    } else if (pit->is_string()) {
        push_text(pit->get<std::string>());
    } else if (pit->is_array()) {
        if (pit->empty()) { *err = err_bad("prompt", "must not be empty"); return RAD_E_INVAL; }
        if (pit->front().is_string()) {
            if (!batch_within_limit(pit->size(), out->n, lim, "prompt", err)) return RAD_E_INVAL;
            for (const auto& s : *pit) {
                if (!s.is_string()) {
                    *err = err_bad("prompt", "a prompt array must be all strings or all tokens");
                    return RAD_E_INVAL;
                }
                push_text(s.get<std::string>());
            }
        } else if (pit->front().is_number_integer()) {
            RAD_TRY(push_ids(*pit));
        } else if (pit->front().is_array()) {
            if (!batch_within_limit(pit->size(), out->n, lim, "prompt", err)) return RAD_E_INVAL;
            for (const auto& a : *pit) {
                if (!a.is_array()) {
                    *err = err_bad("prompt", "a batch of token arrays must be all arrays");
                    return RAD_E_INVAL;
                }
                RAD_TRY(push_ids(a));
            }
        } else {
            *err = err_bad("prompt", "expected a string, an array of strings, an array of token "
                                     "ids, or an array of token id arrays");
            return RAD_E_INVAL;
        }
    } else {
        *err = err_bad("prompt", "expected a string or an array");
        return RAD_E_INVAL;
    }

    /* The batch shares one `max_tokens`, so the longest prompt sets the clamp. */
    size_t longest = 0;
    for (const auto& p : out->prompts) {
        if (p.tokens.empty()) { *err = err_bad("prompt", "tokenised to nothing"); return RAD_E_INVAL; }
        if (p.tokens.size() > longest) longest = p.tokens.size();
    }
    RAD_TRY(clamp_max_tokens(longest, lim, "prompt", out, err));
    return RAD_OK;
}

int parse_completion_request(const std::string& body, const OaiDeps& d, const OaiLimits& lim,
                             OaiRequest* out, ApiError* err, bool native) {
    json b;
    RAD_TRY(parse_request_object(body, lim, &b, err));
    return parse_completion_request_json(b, d, lim, out, err, native);
}

/* ================================================================== embeddings */

/* One embedding input from text and its media, with the tokenizer's special tokens around the
 * whole. tokenize_with_media adds none, and with no template to place them the tokenizer's own
 * BOS/EOS rule applies; a BOS shifts the media runs by one. */
static int embedding_input(const std::string& text,
                           std::vector<std::pair<MediaKind, std::vector<uint8_t>>>& media,
                           const OaiDeps& d, int32_t image_tokens, OaiRequest* out,
                           ApiError* err) {
    PromptInput p;
    if (media.empty()) {
        p.text = text;
        p.tokens = d.tok->encode(text, true, /*parse_special=*/true);
    } else {
        MediaOpts mo;
        mo.image_tokens = image_tokens;
        RAD_TRY(tokenize_with_media(text, d, media, mo, &p, err));
        const ITokenizer::VocabInfo vi = d.tok->vocab_info();
        if (vi.add_bos && vi.bos >= 0) {
            p.tokens.insert(p.tokens.begin(), vi.bos);
            for (auto& pl : p.media->items) pl.tok += 1;
            p.media->layout();
        }
        if (vi.add_eos && vi.eos >= 0) p.tokens.push_back(vi.eos);
    }
    out->prompts.push_back(std::move(p));
    return RAD_OK;
}

/* Keep model-owned image blocks typed: sending an internal sentinel through this template
 * turns it into escaped user text. Adjacent text is joined before tokenization, preserving BPE
 * boundaries, and no implicit BOS/EOS is added to the retrieval template's output. */
static int nemotron35_embedding_input(const json& messages, const OaiDeps& d, const OaiLimits& lim,
                                      int32_t image_tokens, const char* field, OaiRequest* out,
                                      ApiError* err, bool rerank = false) {
    std::vector<Nemotron35Piece> pieces;
    std::string why;
    const int formatted = rerank ? nemotron35_rerank_format(messages, &pieces, &why)
                                 : nemotron35_format(messages, &pieces, &why);
    if (formatted < 0) {
        *err = err_bad(field, why);
        return RAD_E_INVAL;
    }
    size_t n_images = 0;
    for (const auto& piece : pieces)
        n_images += piece.image ? 1 : 0;
    PromptInput p;
    auto media = std::make_shared<mm::PromptMedia>();
    for (const auto& piece : pieces) {
        if (!piece.image) {
            p.text += piece.text;
            const auto ids = d.tok->encode(piece.text, false, /*parse_special=*/true);
            p.tokens.insert(p.tokens.end(), ids.begin(), ids.end());
            continue;
        }
        MediaKind kind;
        std::vector<uint8_t> bytes;
        std::string type = piece.content["type"].get<std::string>();
        if (type == "image")
            type = "image_url"; // template spelling; transport still requires a data URL
        const char* part_field = rerank                            ? "documents[].content[]"
                                 : !std::strcmp(field, "messages") ? "messages[].content[]"
                                                                   : "input[]";
        const int rc = read_media_part(piece.content, type, part_field, d, lim, &kind, &bytes, err);
        if (rc < 0) return rc;
        if (rc == 0 || kind != MediaKind::Image) {
            *err = err_bad(part_field,
                           "Nemotron retrieval inputs support only text and image data URLs");
            return RAD_E_INVAL;
        }
        MediaOpts opts;
        opts.image_tokens = image_tokens;
        opts.several_pictures = n_images > 1;
        std::shared_ptr<mm::Item> item;
        const int status = d.mm->prepare(kind, bytes, opts, &item, &why);
        if (status < 0 || !item) {
            *err = err_bad(part_field, "the image could not be used: " +
                                           (why.empty() ? std::string(rad_strerror(status)) : why));
            return status < 0 ? status : RAD_E_INVAL;
        }
        p.text += "[IMG]";
        mm::Placed pl;
        pl.item = std::move(item);
        pl.tok = (int32_t)p.tokens.size();
        p.tokens.insert(p.tokens.end(), pl.item->expand.begin(), pl.item->expand.end());
        media->items.push_back(std::move(pl));
    }
    if (!media->items.empty()) {
        media->layout();
        p.media = std::move(media);
    }
    out->prompts.push_back(std::move(p));
    return RAD_OK;
}

int check_embedding_template(const IEmbedder* embed, bool overridden, std::string* why) {
    if (overridden && embed &&
        (nemotron35_retrieval_meta(embed->metadata()) || is_reranker(embed))) {
        if (why)
            *why = "This model uses its reference retrieval formatter; "
                   "--override-chat-template is not supported for this model. "
                   "Use a system prefix or prompt_name.";
        return RAD_E_UNSUPPORTED;
    }
    return RAD_OK;
}

int parse_embeddings_request(const std::string& body, const OaiDeps& d, const OaiLimits& lim,
                             OaiRequest* out, ApiError* err) {
    if (is_reranker(d.embed)) {
        *err = err_unsupported("model", "this is a reranker; use /rerank with query and documents");
        return RAD_E_UNSUPPORTED;
    }
    json b;
    RAD_TRY(parse_request_object(body, lim, &b, err));
    RAD_TRY(vet_keys(b, Endpoint::Embedding, err));

    begin_request(out, Endpoint::Embedding, "embd-", lim);
    if (!read_model(b, lim, out, err)) return RAD_E_INVAL;

    std::string enc = "float";
    if (!opt_str(b, "encoding_format", &enc, err)) return RAD_E_INVAL;
    if (enc != "float" && enc != "base64") {
        *err = err_bad("encoding_format", "must be \"float\" or \"base64\"");
        return RAD_E_INVAL;
    }
    out->base64_embeddings = (enc == "base64");

    if (b.contains("dimensions") && !b.at("dimensions").is_null()) {
        const json& dv = b.at("dimensions");
        if (!dv.is_number_integer() || dv.get<int64_t>() <= 0) {
            *err = err_bad("dimensions", "must be a positive integer");
            return RAD_E_INVAL;
        }
        /* Bounded by the model's width in the handler, which knows it. */
        out->dimensions = dv.get<int64_t>();
    }
    /* A soft-token budget for this request's images (Gemma 4's processor); other processors
     * refuse it. */
    if (b.contains("image_tokens") && !b.at("image_tokens").is_null()) {
        const json& iv = b.at("image_tokens");
        const int64_t n = iv.is_number_integer() ? iv.get<int64_t>() : 0;
        if (n != 70 && n != 140 && n != 280 && n != 560 && n != 1120) {
            *err = err_bad("image_tokens", "must be one of 70, 140, 280, 560, 1120");
            return RAD_E_INVAL;
        }
        out->image_tokens = (int32_t)n;
    }

    /* sentence-transformers' `prompt_name`: the model's own text in front of each text or
     * content-part input. A model's default prompt applies when none is named, as in its
     * reference library. */
    std::string prefix;
    const bool prompt_named = b.contains("prompt_name") && !b.at("prompt_name").is_null();
    {
        std::string pname;
        if (prompt_named) {
            if (!b.at("prompt_name").is_string()) {
                *err = err_bad("prompt_name", "expected a string");
                return RAD_E_INVAL;
            }
            pname = b.at("prompt_name").get<std::string>();
        } else if (d.embed) {
            pname = d.embed->default_prompt();
        }
        if (!pname.empty() && (!d.embed || !d.embed->prompt(pname, &prefix))) {
            *err = err_bad("prompt_name", "this model states no prompt named \"" + pname + "\"");
            return RAD_E_INVAL;
        }
    }

    const bool nemotron35 =
        d.embed && nemotron35_retrieval_meta(d.embed->metadata());
    auto finish_inputs = [&]() -> int {
        int64_t cap = lim.max_ctx;
        if (nemotron35) {
            cap = cap > 0 ? std::min<int64_t>(cap, 32768) : 32768;
            if (d.embed->max_input() > 0) cap = std::min(cap, d.embed->max_input());
        }
        for (size_t i = 0; i < out->prompts.size(); ++i) {
            const int64_t n = (int64_t)out->prompts[i].tokens.size();
            if (n == 0) {
                *err = err_bad("input", "tokenised to nothing");
                return RAD_E_INVAL;
            }
            if (cap > 0 && n > cap) {
                *err = err_bad("input",
                               "input " + std::to_string(i) + " is " + std::to_string(n) +
                                   (nemotron35 ? " tokens, more than the embedding input limit of "
                                               : " tokens, more than the model context of ") +
                                   std::to_string(cap));
                err->code = "context_length_exceeded";
                err->n_prompt_tokens = n;
                err->n_ctx = cap;
                return RAD_E_INVAL;
            }
        }
        return RAD_OK;
    };
    auto retrieval = [&](const json& content) -> int {
        json messages = json::array();
        if (!prefix.empty()) messages.push_back({{"role", "system"}, {"content", prefix}});
        messages.push_back({{"role", "user"}, {"content", content}});
        return nemotron35_embedding_input(messages, d, lim, out->image_tokens, "input", out, err);
    };

    /* vLLM's chat embedding (`messages`): one input rendered by the model's chat template
     * (EmbeddingGemma 2's concatenates the system text, then each message's text and media
     * placeholders), with the tokenizer's special tokens around the whole. */
    if (b.contains("messages") && !b.at("messages").is_null()) {
        if (b.contains("input") && !b.at("input").is_null()) {
            *err = err_bad("messages", "a request takes `input` or `messages`, not both");
            return RAD_E_INVAL;
        }
        if (prompt_named) {
            *err = err_bad("prompt_name", "a `messages` input is rendered by the chat template "
                                          "and takes no prompt");
            return RAD_E_INVAL;
        }
        if (nemotron35) {
            RAD_TRY(nemotron35_embedding_input(b.at("messages"), d, lim, out->image_tokens,
                                               "messages", out, err));
            return finish_inputs();
        }
        IChatTemplate* tpl = d.embed ? d.embed->message_template() : nullptr;
        if (!tpl) {
            *err = err_bad("messages", "this model has no chat template to render messages with");
            return RAD_E_INVAL;
        }
        json messages = b.at("messages");
        std::vector<std::pair<MediaKind, std::vector<uint8_t>>> media;
        RAD_TRY(lower_content_parts(messages, d, lim, &media, err));
        ChatRenderOptions opt;
        opt.add_generation_prompt = false;
        opt.split_media = !media.empty();
        ChatRender render;
        std::string why;
        if (tpl->apply(messages, json::array(), opt, &render, &why) < 0 || render.prompt.empty()) {
            *err = err_bad("messages", "the chat template did not render the messages" +
                                           (why.empty() ? std::string() : ": " + why));
            return RAD_E_INVAL;
        }
        RAD_TRY(embedding_input(render.prompt, media, d, out->image_tokens, out, err));
        return finish_inputs();
    }

    auto it = b.find("input");
    if (it == b.end() || it->is_null()) { *err = err_bad("input", "is required"); return RAD_E_INVAL; }

    auto push_ids = [&](const json& arr) -> int {
        /* A named prompt cannot precede token ids and is refused; a default prompt applies to
         * text inputs only. */
        if (prompt_named && !prefix.empty()) {
            *err = err_bad("prompt_name", "a prompt is text and cannot go in front of token ids");
            return RAD_E_INVAL;
        }
        PromptInput p;
        RAD_TRY(token_ids(arr, "input", &p.tokens, err));
        out->prompts.push_back(std::move(p));
        return RAD_OK;
    };
    /* Control tokens are parsed as for a /v1/completions prompt: no template wraps the input. */
    auto push_text = [&](const std::string& s) {
        if (nemotron35) return retrieval(s);
        std::vector<std::pair<MediaKind, std::vector<uint8_t>>> none;
        return embedding_input(prefix + s, none, d, out->image_tokens, out, err);
    };

    /* One input of content parts (text, image, video, audio, in order) yields one vector. Parts
     * are joined with nothing between them, each media part becoming its token run, and the
     * tokenizer's special tokens go around the whole, matching what HuggingFace's processor feeds
     * the model (EmbeddingGemma 2's template concatenates text and placeholders). */
    auto push_parts = [&](const json& parts, ApiError* e) -> int {
        if (nemotron35) return retrieval(parts);
        std::vector<std::pair<MediaKind, std::vector<uint8_t>>> media;
        std::string rendered = prefix;
        for (const auto& part : parts) {
            if (!part.is_object()) {
                *e = err_bad("input[]", "a content part must be an object");
                return RAD_E_INVAL;
            }
            auto tit = part.find("type");
            if (tit == part.end() || !tit->is_string()) {
                *e = err_bad("input[].type", "expected a string");
                return RAD_E_INVAL;
            }
            const std::string type = tit->get<std::string>();
            if (type == "text" || type == "input_text" || type == "output_text") {
                if (!part.contains("text") || !part.at("text").is_string()) {
                    *e = err_bad("input[].text", "expected a string");
                    return RAD_E_INVAL;
                }
                const std::string t = part.at("text").get<std::string>();
                /* Text containing the marker would be taken for a media part. */
                if (t.find(RAD_MEDIA_MARKER) != std::string::npos) {
                    *e = err_bad("input[].text", std::string("contains \"") + RAD_MEDIA_MARKER +
                                                     "\", which this server reserves for media");
                    return RAD_E_INVAL;
                }
                rendered += t;
                continue;
            }
            MediaKind kind;
            std::vector<uint8_t> bytes;
            const int mr = read_media_part(part, type, "input[]", d, lim, &kind, &bytes, e);
            if (mr < 0) return mr;
            if (mr == 0) {
                *e = err_bad("input[].type", "unsupported content part type \"" + type + "\"");
                return RAD_E_INVAL;
            }
            media.emplace_back(kind, std::move(bytes));
            rendered += RAD_MEDIA_MARKER;
        }
        return embedding_input(rendered, media, d, out->image_tokens, out, e);
    };
    auto is_parts = [](const json& a) { return a.is_array() && !a.empty() && a.front().is_object(); };

    if (it->is_string()) {
        RAD_TRY(push_text(it->get<std::string>()));
    } else if (it->is_array()) {
        if (it->empty()) { *err = err_bad("input", "must not be empty"); return RAD_E_INVAL; }
        if (it->front().is_number_integer()) {
            RAD_TRY(push_ids(*it));
        } else if (is_parts(*it)) {
            RAD_TRY(push_parts(*it, err));
        } else {
            /* A batch: each element is one input (a string, a token array or content parts). */
            if (!batch_within_limit(it->size(), 1, lim, "input", err)) return RAD_E_INVAL;
            for (const auto& el : *it) {
                if (el.is_string()) {
                    RAD_TRY(push_text(el.get<std::string>()));
                } else if (is_parts(el)) {
                    RAD_TRY(push_parts(el, err));
                } else if (el.is_array()) {
                    RAD_TRY(push_ids(el));
                } else {
                    *err = err_bad("input", "expected strings, token arrays or arrays of content "
                                            "parts");
                    return RAD_E_INVAL;
                }
            }
        }
    } else {
        *err = err_bad("input", "expected a string or an array");
        return RAD_E_INVAL;
    }

    return finish_inputs();
}

static bool qwen3_rerank_meta(const RadModelMeta* meta) {
    return meta && meta->arch_id && !std::strcmp(meta->arch_id, "qwen3") &&
           !std::strcmp(rad_meta_gets(meta, "retrieval.type", ""), "rerank");
}

/* A ModernBERT cross-encoder: a sequence classifier of one logit that its conversion declared a
 * reranker (--set retrieval.type=rerank). Never inferred from the architecture: a single-label
 * classifier is not a reranker, and stays on /classify. */
static bool modernbert_rerank_meta(const RadModelMeta* meta) {
    return meta && meta->arch_id && !std::strcmp(meta->arch_id, "modernbert") &&
           !std::strcmp(rad_meta_gets(meta, "retrieval.type", ""), "rerank");
}

bool is_reranker(const IEmbedder* embed) {
    return embed && (nemotron35_rerank_meta(embed->metadata()) ||
                     qwen3_rerank_meta(embed->metadata()) ||
                     (modernbert_rerank_meta(embed->metadata()) && embed->dim() == 1));
}

int parse_rerank_request(const std::string& body, const OaiDeps& d, const OaiLimits& lim,
                         OaiRequest* out, ApiError* err) {
    if (!is_reranker(d.embed) || d.embed->dim() != 1) {
        *err = err_unsupported("model", "/rerank requires a reranking model");
        return RAD_E_UNSUPPORTED;
    }
    json b;
    RAD_TRY(parse_request_object(body, lim, &b, err));
    const bool qwen3 = qwen3_rerank_meta(d.embed->metadata());
    const bool xenc = modernbert_rerank_meta(d.embed->metadata());
    /* A pair ends on the tokenizer's EOS. Refuse containers whose tokenizer names none upfront. */
    if (xenc && (!d.tok || d.tok->eos() < 0)) {
        *err = err_not_implemented("this ModernBERT reranker's tokenizer names no EOS token, and a "
                                   "query-document pair ends on one (tokenizer_config.json's "
                                   "eos_token)");
        return RAD_E_UNSUPPORTED;
    }
    for (auto it = b.begin(); it != b.end(); ++it)
        if (it.key() != "model" && it.key() != "query" && it.key() != "documents" &&
            it.key() != "top_n" && it.key() != "return_documents" && it.key() != "use_activation" &&
            !(qwen3 && it.key() == "instruction")) {
            *err = err_unsupported(it.key(), "this reranker serves query, documents and top_n "
                                             "without truncation, instructions or activation");
            return RAD_E_UNSUPPORTED;
        }
    begin_request(out, Endpoint::Rerank, "rerank-", lim);
    bool activation = false;
    if (!read_model(b, lim, out, err) || !get_int(b, "top_n", &out->top_n, err) ||
        !get_bool(b, "return_documents", &out->return_documents, err) ||
        !get_bool(b, "use_activation", &activation, err))
        return RAD_E_INVAL;
    if (activation) {
        *err = err_unsupported("use_activation", "this model returns its native relevance score");
        return RAD_E_UNSUPPORTED;
    }
    if (out->top_n < 0) {
        *err = err_bad("top_n", "must be zero (all documents) or positive");
        return RAD_E_INVAL;
    }
    if (!b.contains("query") || !b["query"].is_string()) {
        *err = err_bad("query", "expected a text string");
        return RAD_E_INVAL;
    }
    if (!b.contains("documents") || !b["documents"].is_array() || b["documents"].empty() ||
        b["documents"].size() > (size_t)INT_MAX) {
        *err = err_bad("documents", "expected a nonempty array of strings or content objects");
        return RAD_E_INVAL;
    }
    if (!batch_within_limit(b["documents"].size(), 1, lim, "documents", err)) return RAD_E_INVAL;
    const int64_t model_cap = qwen3 || xenc ? d.embed->metadata()->n_ctx_train : 32768;
    int64_t cap = lim.max_ctx > 0 ? std::min<int64_t>(lim.max_ctx, model_cap) : model_cap;
    if (d.embed->max_input() > 0)
        cap = std::min(cap, d.embed->max_input());
    std::string instruction = "Given a web search query, retrieve relevant passages that answer the query";
    if (qwen3 && !opt_str(b, "instruction", &instruction, err)) return RAD_E_INVAL;
    for (const auto& doc : b["documents"]) {
        json content, echo;
        if (doc.is_string()) {
            content = doc;
            echo = {{"text", doc}};
        } else if (doc.is_object() && doc.size() == 1 && doc.contains("content") &&
                   doc["content"].is_array()) {
            content = doc["content"];
            echo = {{"multi_modal", content}};
        } else {
            *err =
                err_bad("documents", "each document must be a string or {content: [typed blocks]}");
            return RAD_E_INVAL;
        }
        const json messages = json::array({{{"role", "query"}, {"content", b["query"]}},
                                           {{"role", "document"}, {"content", content}}});
        if (xenc) {
            if (!doc.is_string()) {
                *err = err_bad("documents", "a cross-encoder reranks text strings");
                return RAD_E_INVAL;
            }
            /* The tokenizer's pair template: <bos> query <eos> document <eos>. Encode untrusted
             * query and document text with parse_special=false so control tokens cannot be injected. */
            PromptInput p;
            p.tokens = d.tok->encode(b["query"].get<std::string>(), true, /*parse_special=*/false);
            const std::vector<int32_t> dt =
                d.tok->encode(doc.get<std::string>(), false, /*parse_special=*/false);
            p.tokens.insert(p.tokens.end(), dt.begin(), dt.end());
            p.tokens.push_back(d.tok->eos());
            out->prompts.push_back(std::move(p));
        } else if (qwen3) {
            if (!doc.is_string()) {
                *err = err_bad("documents", "Qwen3 reranking requires text strings");
                return RAD_E_INVAL;
            }
            if (!d.tok) return RAD_E_INVAL;
            const std::string query_s = b["query"].get<std::string>();
            const std::string doc_s = doc.get<std::string>();
            PromptInput p;
            std::vector<std::pair<size_t, size_t>> spans;
            auto append_untrusted = [&](const std::string& s) {
                const size_t lo = p.text.size();
                p.text += s;
                if (p.text.size() > lo) spans.push_back({ lo, p.text.size() });
            };
            p.text = "<|im_start|>system\nJudge whether the Document meets the requirements based on "
                     "the Query and the Instruct provided. Note that the answer can only be \"yes\" "
                     "or \"no\".<|im_end|>\n<|im_start|>user\n<Instruct>: ";
            append_untrusted(instruction);
            p.text += "\n<Query>: ";
            append_untrusted(query_s);
            p.text += "\n<Document>: ";
            append_untrusted(doc_s);
            p.text += "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
            p.tokens = d.tok->encode_no_special_spans(p.text, false, spans);
            out->prompts.push_back(std::move(p));
        } else {
            RAD_TRY(nemotron35_embedding_input(messages, d, lim, 0, "documents", out, err, true));
        }
        const int64_t n = (int64_t)out->prompts.back().tokens.size();
        if (n <= 0 || n > cap) {
            *err = err_bad("documents",
                           "query/document pair " + std::to_string(out->prompts.size() - 1) +
                               " has " + std::to_string(n) +
                               " tokens; this deployment accepts 1 through " + std::to_string(cap));
            err->code = "context_length_exceeded";
            err->n_prompt_tokens = n;
            err->n_ctx = cap;
            return RAD_E_INVAL;
        }
        out->rerank_documents.push_back(std::move(echo));
    }
    return RAD_OK;
}

/* ================================================================== responses */

static json tool_calls_json(const std::vector<ToolCall>& tcs) {
    json a = json::array();
    for (const auto& t : tcs) {
        json f;
        f["name"] = t.name;
        f["arguments"] = t.arguments;
        json c;
        c["id"] = t.id;
        c["type"] = "function";
        c["function"] = f;
        a.push_back(std::move(c));
    }
    return a;
}

static json usage_json(const UsageOut& u) {
    json d;
    d["cached_tokens"] = u.cached;
    json o;
    o["prompt_tokens"] = u.prompt;
    o["completion_tokens"] = u.completion;
    o["total_tokens"] = u.prompt + u.completion;
    o["prompt_tokens_details"] = d;
    /* The share of completion_tokens spent reasoning, so a reply cut at max_tokens inside its
     * reasoning can be told apart from one that answered nothing. */
    if (u.reasoning >= 0) {
        json c;
        c["reasoning_tokens"] = u.reasoning;
        o["completion_tokens_details"] = c;
    }
    return o;
}

json timings_json(const TimingsOut& t) {
    auto per = [](int64_t n, double ms) -> json {
        return n > 0 && ms > 0.0 ? json(ms / (double)n) : json(nullptr);
    };
    auto rate = [](int64_t n, double ms) -> json {
        return n > 0 && ms > 0.0 ? json((double)n * 1000.0 / ms) : json(nullptr);
    };
    const json pms = t.prompt_ms >= 0.0 ? json(t.prompt_ms) : json(nullptr);
    json o;
    o["cache_n"]                = t.cache_n;
    o["prompt_n"]               = t.prompt_n;
    o["prompt_ms"]              = pms;
    o["prompt_per_token_ms"]    = per(t.prompt_n, t.prompt_ms);
    o["prompt_per_second"]      = rate(t.prompt_n, t.prompt_ms);
    o["predicted_n"]            = t.predicted_n;
    o["predicted_ms"]           = t.predicted_ms;
    o["preempted_ms"]           = t.preempted_ms;
    o["predicted_per_token_ms"] = per(t.decode_n, t.predicted_ms);
    o["predicted_per_second"]   = rate(t.decode_n, t.predicted_ms);
    o["ttft_ms"]                = t.ttft_ms >= 0.0 ? json(t.ttft_ms) : json(nullptr);
    o["total_ms"]               = t.total_ms >= 0.0 ? json(t.total_ms) : json(nullptr);
    if (t.draft_n > 0) {
        o["draft_n"]          = t.draft_n;
        o["draft_n_accepted"] = t.draft_n_accepted;
    }
    return o;
}

/* OpenAI's completion object of type `object` around `choices`, as JSON text. */
static std::string completion_object(const OaiRequest& r, const char* object, json choices,
                                     const UsageOut& u, const TimingsOut& t) {
    json o;
    o["id"] = r.id;
    o["object"] = object;
    o["created"] = r.created;
    o["model"] = r.model;
    if (!r.system_fingerprint.empty()) o["system_fingerprint"] = r.system_fingerprint;
    o["choices"] = std::move(choices);
    o["usage"] = usage_json(u);
    if (t.valid) o["timings"] = timings_json(t);
    return o.dump();
}

/* The usage chunk for `stream_options.include_usage`, on both endpoints. OpenAI's contract: an
 * empty choices array, after the last content chunk and before [DONE]. Only `object` differs. */
static std::string usage_chunk(const OaiRequest& r, const UsageOut& u, const TimingsOut& t,
                               const char* object) {
    return sse_event(completion_object(r, object, json::array(), u, t));
}

std::string text_usage_chunk(const OaiRequest& r, const UsageOut& u, const TimingsOut& t) {
    return usage_chunk(r, u, t, "text_completion");
}

std::string chat_usage_chunk(const OaiRequest& r, const UsageOut& u, const TimingsOut& t) {
    return usage_chunk(r, u, t, "chat.completion.chunk");
}

static json lp_bytes(const std::string& b) {
    json a = json::array();
    for (unsigned char c : b) a.push_back((int)c);
    return a;
}

static json lp_entry(const LogprobEntry& e) {
    json top = json::array();
    for (const LogprobAlt& a : e.top)
        top.push_back(json{ { "id", a.token }, { "token", a.text }, { "bytes", lp_bytes(a.bytes) },
                            { "logprob", a.logprob } });
    return json{ { "id", e.token }, { "token", e.text }, { "bytes", lp_bytes(e.bytes) },
                 { "logprob", e.logprob }, { "top_logprobs", std::move(top) } };
}

json logprobs_content_json(const LogprobEntry* e, size_t n) {
    json a = json::array();
    for (size_t i = 0; i < n; ++i) a.push_back(lp_entry(e[i]));
    return a;
}

std::string logprobs_content(const LogprobEntry* e, size_t n) {
    std::string s;
    for (size_t i = 0; i < n; ++i) {
        if (i) s += ',';
        s += lp_entry(e[i]).dump();
    }
    return s;
}

/* OpenAI's legacy shape: parallel arrays, and the alternatives as one {text: logprob} object per
 * token. Alternatives with the same text (distinct ids that decode alike) collapse to the
 * likelier. */
json logprobs_legacy_json(const LogprobEntry* e, size_t n, size_t offset) {
    json toks = json::array(), lps = json::array(), tops = json::array(), offs = json::array();
    for (size_t i = 0; i < n; ++i) {
        toks.push_back(e[i].text);
        lps.push_back(e[i].logprob);
        json t = json::object();
        for (const LogprobAlt& a : e[i].top)
            if (!t.contains(a.text)) t[a.text] = a.logprob;
        tops.push_back(std::move(t));
        /* The token's offset is where the previous one ended: its own `text` can be shorter than
         * what it added (half a character, held back). */
        offs.push_back(offset);
        offset = e[i].end;
    }
    return json{ { "tokens", std::move(toks) }, { "token_logprobs", std::move(lps) },
                 { "top_logprobs", std::move(tops) }, { "text_offset", std::move(offs) },
                 { "content", logprobs_content_json(e, n) } };
}

std::string logprobs_legacy(const LogprobEntry* e, size_t n, size_t offset) {
    return logprobs_legacy_json(e, n, offset).dump();
}

static json chat_logprobs_json(const std::vector<LogprobEntry>& lp) {
    json o;
    o["content"] = logprobs_content_json(lp.data(), lp.size());
    return o;
}

std::string chat_completion_body(const OaiRequest& r, const std::vector<ChoiceOut>& choices,
                                 const UsageOut& u, const TimingsOut& t) {
    json arr = json::array();
    for (const auto& c : choices) {
        json m;
        m["role"] = "assistant";
        if (c.msg.content.empty() && !c.msg.tool_calls.empty()) m["content"] = nullptr;
        else m["content"] = c.msg.content;
        /* Both spellings, the one text: llama.cpp's clients read `reasoning_content`,
         * vLLM's and OpenRouter's read `reasoning`. A client that takes only the other
         * name would drop the reasoning at receipt and replay none of it. */
        if (!c.msg.reasoning.empty()) {
            m["reasoning_content"] = c.msg.reasoning;
            m["reasoning"] = c.msg.reasoning;
        }
        if (!c.msg.tool_calls.empty() && r.legacy_functions)
            m["function_call"] = json{ { "name", c.msg.tool_calls[0].name },
                                       { "arguments", c.msg.tool_calls[0].arguments } };
        else if (!c.msg.tool_calls.empty())
            m["tool_calls"] = tool_calls_json(c.msg.tool_calls);

        json ch;
        ch["index"] = c.index;
        ch["message"] = std::move(m);
        if (r.want_logprobs) ch["logprobs"] = chat_logprobs_json(c.logprobs);
        else ch["logprobs"] = nullptr;
        if (r.return_tokens) ch["token_ids"] = c.tokens;
        ch["finish_reason"] = r.legacy_functions && c.finish == Finish::ToolCalls
                                  ? "function_call" : finish_reason_oai(c.finish);
        arr.push_back(std::move(ch));
    }
    return completion_object(r, "chat.completion", std::move(arr), u, t);
}

std::string text_completion_body(const OaiRequest& r, const std::vector<ChoiceOut>& choices,
                                 const UsageOut& u, const TimingsOut& t) {
    json arr = json::array();
    for (const auto& c : choices) {
        json ch;
        ch["text"] = c.text;
        ch["index"] = c.index;
        if (r.want_logprobs) {
            ch["logprobs"] = logprobs_legacy_json(c.logprobs.data(), c.logprobs.size(), 0);
        } else {
            ch["logprobs"] = nullptr;
        }
        if (r.return_tokens) ch["token_ids"] = c.tokens;
        ch["finish_reason"] = finish_reason_oai(c.finish);
        arr.push_back(std::move(ch));
    }
    return completion_object(r, "text_completion", std::move(arr), u, t);
}

std::string embeddings_body(const OaiRequest& r, const std::vector<std::vector<float>>& vecs,
                            const UsageOut& u) {
    /* Written directly rather than via a DOM: a batch carries hundreds of thousands of floats,
     * where allocating and dumping a DOM node per float roughly doubles serialization cost. The
     * object shape and key order match the DOM output. */
    std::string out;
    size_t est = 128 + r.model.size();
    int64_t floats = 0;
    for (const auto& v : vecs) {
        est += 48 + (r.base64_embeddings ? v.size() * sizeof(float) / 3 * 4 + 4 : v.size() * 20);
        floats += (int64_t)v.size();
    }
    out.reserve(est);
    /* Each value is the shortest digits that read back as the float, so a reader narrowing to
     * float gets the engine's value exactly (OpenAI's spelling); a non-finite value is null. */
    auto spell = [](std::string& o, const std::vector<float>& v) {
        o += '[';
        for (size_t j = 0; j < v.size(); ++j) {
            if (j) o += ',';
            json_append_float(o, v[j]);
        }
        o += ']';
    };
    /* A batch's vectors are spelled on the row pool, each into its own string, and joined in
     * order: the shortest spelling of a float is ~40 ns, a millisecond for 32 vectors of 768. */
    constexpr int64_t kParFloats = 16384;
    std::vector<std::string> spelled;
    if (!r.base64_embeddings && vecs.size() > 1 && floats >= kParFloats) {
        spelled.resize(vecs.size());
        row_pool_run((int64_t)vecs.size(), 8, [&](int64_t i) {
            spelled[(size_t)i].reserve(vecs[(size_t)i].size() * 20 + 2);
            spell(spelled[(size_t)i], vecs[(size_t)i]);
        });
    }
    out += "{\"object\":\"list\",\"data\":[";
    for (size_t i = 0; i < vecs.size(); ++i) {
        if (i) out += ',';
        out += "{\"object\":\"embedding\",\"embedding\":";
        if (r.base64_embeddings) {
            out += '"';
            out += base64_encode(vecs[i].data(), vecs[i].size() * sizeof(float));
            out += '"';
        } else if (!spelled.empty()) {
            out += spelled[i];
        } else {
            spell(out, vecs[i]);
        }
        out += ",\"index\":";
        out += std::to_string(i);
        out += '}';
    }
    out += "],\"model\":";
    if (!json_quote_append(out, r.model)) out += json(r.model).dump();
    out += ",\"usage\":{\"prompt_tokens\":";
    out += std::to_string(u.prompt);
    out += ",\"total_tokens\":";
    out += std::to_string(u.prompt);
    out += "}}";
    return out;
}

/* ================================================================== classification */

namespace {

/* id2label's names in label order, or empty when the config does not number them 0..n-1. */
std::vector<std::string> classifier_labels(const RadModelMeta* meta) {
    std::vector<std::string> out;
    if (!meta) return out;
    for (int64_t i = 0;; ++i) {
        const std::string k = "id2label." + std::to_string(i);
        const char* v = rad_meta_gets(meta, k.c_str(), nullptr);
        if (!v) break;
        out.emplace_back(v);
    }
    return out;
}

}  /* namespace */

bool is_classifier(const IEmbedder* embed) {
    if (!embed || is_reranker(embed)) return false;
    const RadModelMeta* meta = embed->metadata();
    if (!meta) return false;
    if (!std::strstr(rad_meta_gets(meta, "architectures", ""), "ForSequenceClassification"))
        return false;
    const int64_t n = (int64_t)classifier_labels(meta).size();
    return n >= 1 && n == embed->dim();
}

void classify_probs(const IEmbedder* embed, bool use_activation, std::vector<float>* v) {
    if (!use_activation || v->empty()) return;
    const char* pt = embed && embed->metadata()
                         ? rad_meta_gets(embed->metadata(), "problem_type", "") : "";
    if (!std::strcmp(pt, "regression")) return;
    if (!std::strcmp(pt, "multi_label_classification") || v->size() == 1) {
        for (float& x : *v) x = (float)(1.0 / (1.0 + std::exp(-(double)x)));
        return;
    }
    double mx = -std::numeric_limits<double>::infinity();
    for (float x : *v) mx = std::max(mx, (double)x);
    double sum = 0.0;
    for (float x : *v) sum += std::exp((double)x - mx);
    for (float& x : *v) x = (float)(std::exp((double)x - mx) / sum);
}

int parse_classify_request(const std::string& body, const OaiDeps& d, const OaiLimits& lim,
                           OaiRequest* out, ApiError* err) {
    if (!is_classifier(d.embed)) {
        *err = err_unsupported("model", "/classify requires a sequence classification model");
        return RAD_E_UNSUPPORTED;
    }
    json b;
    RAD_TRY(parse_request_object(body, lim, &b, err));
    /* vLLM's completion form. What would change the answer and is not served is refused by name;
     * its defaults (no truncation, the tokenizer's special tokens, priority 0) are accepted. */
    for (auto it = b.begin(); it != b.end(); ++it) {
        const std::string& k = it.key();
        if (k == "model" || k == "input" || k == "use_activation" || k == "user" ||
            k == "request_id")
            continue;
        const json& v = it.value();
        if (v.is_null()) continue;
        if (k == "truncate_prompt_tokens") {
            *err = err_unsupported(k, "this server never truncates a classification input; an "
                                      "input longer than the model's maximum is refused");
            return RAD_E_UNSUPPORTED;
        }
        if ((k == "add_special_tokens" && v.is_boolean() && v.get<bool>()) ||
            (k == "priority" && v.is_number_integer() && v.get<int64_t>() == 0))
            continue;
        *err = err_unsupported(k, k == "messages"
                                      ? "a classifier reads `input`, a string or a list of strings"
                                      : "this classifier serves model, input and use_activation");
        return RAD_E_UNSUPPORTED;
    }
    begin_request(out, Endpoint::Classify, "classify-", lim);
    if (!read_model(b, lim, out, err) || !get_bool(b, "use_activation", &out->use_activation, err))
        return RAD_E_INVAL;

    /* vLLM's four forms: a string, a list of strings, one list of token ids, or a list of them.
     * Ids are taken as given (no special tokens added), so a client can send what transformers'
     * tokenizer made of a text. */
    auto it = b.find("input");
    const char* kForms = "expected a string, a nonempty list of strings, a list of token ids or a "
                         "nonempty list of them";
    if (it == b.end() || it->is_null()) {
        *err = err_bad("input", "is required");
        return RAD_E_INVAL;
    }
    std::vector<json> items;
    if (it->is_string() || (it->is_array() && !it->empty() && it->front().is_number_integer()))
        items.push_back(*it);
    else if (it->is_array() && !it->empty()) {
        if (!batch_within_limit(it->size(), 1, lim, "input", err)) return RAD_E_INVAL;
        for (const auto& t : *it) items.push_back(t);
    } else {
        *err = err_bad("input", kForms);
        return RAD_E_INVAL;
    }

    /* The model's own limit (max_position_embeddings), or max-model-len when that is lower. */
    const RadModelMeta* meta = d.embed->metadata();
    int64_t cap = meta->n_ctx_train;
    if (lim.max_ctx > 0 && (cap <= 0 || lim.max_ctx < cap)) cap = lim.max_ctx;
    for (size_t i = 0; i < items.size(); ++i) {
        PromptInput p;
        if (items[i].is_string()) {
            p.text = items[i].get<std::string>();
            /* The tokenizer's special tokens around the text, as transformers' tokenizer call adds
             * them (embedding_input's rule). */
            p.tokens = d.tok->encode(p.text, true, /*parse_special=*/true);
        } else if (items[i].is_array() && !items[i].empty()) {
            RAD_TRY(token_ids(items[i], "input", &p.tokens, err));
            for (int32_t id : p.tokens)
                if (meta->n_vocab > 0 && id >= meta->n_vocab) {
                    *err = err_bad("input", "input " + std::to_string(i) + " holds token id " +
                                                std::to_string(id) + ", past the vocabulary's " +
                                                std::to_string(meta->n_vocab));
                    return RAD_E_INVAL;
                }
        } else {
            *err = err_bad("input", kForms);
            return RAD_E_INVAL;
        }
        const int64_t n = (int64_t)p.tokens.size();
        if (n == 0) {
            *err = err_bad("input", "input " + std::to_string(i) + " tokenised to nothing");
            return RAD_E_INVAL;
        }
        if (cap > 0 && n > cap) {
            *err = err_bad("input", "This model's maximum context length is " +
                                        std::to_string(cap) + " tokens. However, input " +
                                        std::to_string(i) + " contains " + std::to_string(n) +
                                        " tokens. Please reduce the length of the input; it is "
                                        "not truncated.");
            err->code = "context_length_exceeded";
            err->n_prompt_tokens = n;
            err->n_ctx = cap;
            return RAD_E_INVAL;
        }
        out->prompts.push_back(std::move(p));
    }
    return RAD_OK;
}

std::string classify_body(const OaiRequest& r, const IEmbedder* embed,
                          const std::vector<std::vector<float>>& probs, const UsageOut& u) {
    const std::vector<std::string> labels =
        classifier_labels(embed ? embed->metadata() : nullptr);
    json data = json::array();
    for (size_t i = 0; i < probs.size(); ++i) {
        const std::vector<float>& p = probs[i];
        size_t top = 0;
        for (size_t j = 1; j < p.size(); ++j)
            if (p[j] > p[top]) top = j;
        json row = {{"index", i}};
        row["label"] = top < labels.size() ? json(labels[top]) : json(nullptr);
        row["probs"] = p;
        row["num_classes"] = p.size();
        data.push_back(std::move(row));
    }
    return json({{"id", r.id},
                 {"object", "list"},
                 {"created", r.created},
                 {"model", r.model},
                 {"data", std::move(data)},
                 {"usage", {{"prompt_tokens", u.prompt},
                            {"total_tokens", u.prompt},
                            {"completion_tokens", 0},
                            {"prompt_tokens_details", nullptr}}}})
        .dump();
}

std::string rerank_body(const OaiRequest& r, const std::vector<std::vector<float>>& scores,
                        const UsageOut& u) {
    std::vector<size_t> order(scores.size());
    for (size_t i = 0; i < order.size(); ++i)
        order[i] = i;
    std::stable_sort(order.begin(), order.end(),
                     [&](size_t a, size_t b) { return scores[a][0] > scores[b][0]; });
    if (r.top_n > 0 && (uint64_t)r.top_n < order.size())
        order.resize((size_t)r.top_n);
    json results = json::array();
    for (size_t i : order) {
        json row = {{"index", i}, {"relevance_score", scores[i][0]}};
        if (r.return_documents)
            row["document"] = r.rerank_documents[i];
        results.push_back(std::move(row));
    }
    return json({{"id", r.id},
                 {"model", r.model},
                 {"results", std::move(results)},
                 {"usage", {{"prompt_tokens", u.prompt}, {"total_tokens", u.prompt}}}})
        .dump();
}

static json model_card(const ModelCard& c) {
    json m;
    m["id"] = c.id;
    m["object"] = "model";
    m["created"] = c.created;
    m["owned_by"] = "radiance";
    if (c.max_model_len > 0) m["max_model_len"] = c.max_model_len;
    if (!c.root.empty()) m["root"] = c.root;
    if (!c.parent.empty()) m["parent"] = c.parent;
    if (!c.capabilities.empty()) {
        json caps = json::parse(c.capabilities, nullptr, false);
        if (!caps.is_discarded() && caps.is_object()) m["capabilities"] = std::move(caps);
    }
    return m;
}

std::string models_body(const ModelCard& c) {
    return models_body(std::vector<ModelCard>{ c });
}

std::string models_body(const std::vector<ModelCard>& cards) {
    json o;
    o["object"] = "list";
    o["data"] = json::array();
    for (const ModelCard& c : cards) o["data"].push_back(model_card(c));
    return o.dump();
}

std::string model_body(const ModelCard& c) {
    return model_card(c).dump();
}

/* ================================================================== SSE */

std::string sse_event(const std::string& json_text) {
    return "data: " + json_text + "\n\n";
}

std::string sse_error(const ApiError& e) {
    /* After the headers are sent the status cannot change, so the error travels in the
     * stream. */
    return sse_event(e.dump());
}

/* ================================================================== the streaming path */

ReplyStream::ReplyStream(const OaiRequest& r, int index, const IReplyParser* parser)
    : reader_(parser ? parser->open() : nullptr), id_(r.id), model_(r.model),
      fingerprint_(r.system_fingerprint), created_(r.created), index_(index) {}

/* Fold one increment into `last_`. Call ids are minted here, since the model writes none.
 * Returns false for an increment that adds nothing and is not sent. */
bool ReplyStream::absorb(const ReplyDelta& d) {
    switch (d.kind) {
    case ReplyDelta::Reasoning:
        if (d.text.empty()) return false;
        last_.reasoning += d.text;
        return true;
    case ReplyDelta::Content:
        if (d.text.empty()) return false;
        last_.content += d.text;
        return true;
    case ReplyDelta::CallBegin: {
        ToolCall tc;
        tc.id   = random_id("call_");
        tc.name = d.text;
        last_.tool_calls.push_back(std::move(tc));
        return true;
    }
    case ReplyDelta::CallArgs:
        if (d.text.empty() || d.call >= last_.tool_calls.size()) return false;
        last_.tool_calls[d.call].arguments += d.text;
        return true;
    case ReplyDelta::CallEnd:
        return true;
    }
    return false;
}

std::string ReplyStream::push(std::string_view appended, bool is_final) {
    if (finished_) return std::string();
    std::string out;
    if (!reader_) {
        /* No parser: the text is the content as it arrives. */
        if (!appended.empty()) {
            ev_.clear();
            ReplyDelta d;
            d.kind = ReplyDelta::Content;
            d.text = std::string(appended);
            ev_.push_back(std::move(d));
            out = emit(ev_);
        }
        finished_ = is_final;
        return out;
    }
    ev_.clear();
    if (!appended.empty()) reader_->feed(appended, &ev_);
    if (is_final) reader_->finish(&ev_);
    out = emit(ev_);
    if (is_final) {
        finished_ = true;
        /* The reader's message is authoritative; keep the call ids this stream minted. */
        ParsedMessage m = reader_->message();
        for (size_t i = 0; i < m.tool_calls.size() && i < last_.tool_calls.size(); ++i)
            m.tool_calls[i].id = last_.tool_calls[i].id;
        last_ = std::move(m);
    }
    return out;
}

std::string ReplyStream::error_chunk(const ApiError& e, const TimingsOut& t, const UsageOut& u) {
    return final_chunk(Finish::Error, t, u) + sse_error(e);
}

bool calls_complete(const ParsedMessage& m) {
    if (m.tool_calls.empty() || m.open_call) return false;
    for (const auto& tc : m.tool_calls)
        if (tc.name.empty() || !json_complete(tc.arguments)) return false;
    return true;
}

Finish ReplyStream::adjusted_finish(Finish f) const {
    if (f != Finish::Stop && f != Finish::StopString) return f;
    /* Claim tool_calls only if every call closed and its arguments parse (json_partial.h), so a
     * truncated call is not run. Its deltas have already been sent. */
    return calls_complete(last_) ? Finish::ToolCalls : f;
}

/* ------------------------------------------------------------------ OpenAI's chunks */

std::string ChatDeltaStream::chunk(json delta, const char* finish_reason, const TimingsOut* t) {
    std::string out;
    delta_open(out);
    out += delta.dump();
    if (!lp_.empty()) {
        out += ",\"logprobs\":{\"content\":[";
        out += lp_;
        out += "]}";
        lp_.clear();
    }
    if (!ids_.empty()) {
        out += ",\"token_ids\":[";
        out += ids_;
        out += "]";
        ids_.clear();
    }
    out += ",\"finish_reason\":";
    if (finish_reason) quote(out, finish_reason);
    else out += "null";
    out += "}]";
    if (t && t->valid) {
        out += ",\"timings\":";
        out += timings_json(*t).dump();
    }
    out += "}\n\n";
    return out;
}

void ChatDeltaStream::delta_open(std::string& out) {
    /* Built from Json::dump of each field, on first use rather than in the constructor,
     * so a field dump() refuses throws where chunk() would. */
    if (head_.empty())
        head_ = "data: {\"id\":" + json(id_).dump() +
                ",\"object\":\"chat.completion.chunk\",\"created\":" + json(created_).dump() +
                ",\"model\":" + json(model_).dump() +
                (fingerprint_.empty() ? std::string()
                                      : ",\"system_fingerprint\":" + json(fingerprint_).dump()) +
                ",\"choices\":[{\"index\":" +
                json(index_).dump() + ",\"delta\":";
    out += head_;
}

void ChatDeltaStream::add_logprobs(const std::string& elems) {
    if (elems.empty()) return;
    if (!lp_.empty()) lp_ += ',';
    lp_ += elems;
}

void ChatDeltaStream::add_token_ids(const int32_t* ids, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (!ids_.empty()) ids_ += ',';
        ids_ += std::to_string(ids[i]);
    }
}

void ChatDeltaStream::delta_close(std::string& out) {
    if (!lp_.empty()) {
        out += ",\"logprobs\":{\"content\":[";
        out += lp_;
        out += "]}";
        lp_.clear();
    }
    if (!ids_.empty()) {
        out += ",\"token_ids\":[";
        out += ids_;
        out += "]";
        ids_.clear();
    }
    if (timings_.empty()) { out += ",\"finish_reason\":null}]}\n\n"; return; }
    out += ",\"finish_reason\":null}],";
    out += timings_;
    out += "}\n\n";
}

void ChatDeltaStream::set_timings(const TimingsOut& t) {
    timings_.clear();
    if (t.valid) timings_ = "\"timings\":" + timings_json(t).dump();
}

/* Malformed UTF-8 falls back to Json::dump, which throws the same exception chunk() would. */
void ReplyStream::quote(std::string& out, std::string_view s) {
    if (!json_quote_append(out, s)) out += json(std::string(s)).dump();
}

std::string ChatDeltaStream::first_chunk() { return std::string(); }

std::string ChatDeltaStream::started() {
    std::string out;
    open_role(out);
    return out;
}

/* The bytes chunk() writes for this delta, without taking the pending logprobs or timings,
 * which belong to the output chunk that follows. */
void ChatDeltaStream::open_role(std::string& out) {
    if (role_sent_) return;
    role_sent_ = true;
    delta_open(out);
    out += "{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]}\n\n";
}

/* One SSE chunk per increment, in reader order. A call is announced with its id, name and empty
 * arguments before its arguments flow, since clients cannot resolve an unnamed entry. */
std::string ChatDeltaStream::emit(const std::vector<ReplyDelta>& ev) {
    std::string out;
    for (const ReplyDelta& d : ev) {
        if (!absorb(d) || d.kind == ReplyDelta::CallEnd) continue;
        /* The functions API has one call; any further call is not sent. */
        if (legacy_ && (d.kind == ReplyDelta::CallBegin || d.kind == ReplyDelta::CallArgs) &&
            (d.kind == ReplyDelta::CallBegin ? last_.tool_calls.size() - 1 : d.call) > 0)
            continue;
        open_role(out);
        delta_open(out);
        switch (d.kind) {
        case ReplyDelta::Reasoning:
            /* Both spellings of the one delta, as in chat_completion_body. */
            out += "{\"reasoning_content\":";
            quote(out, d.text);
            out += ",\"reasoning\":";
            quote(out, d.text);
            out += '}';
            break;
        case ReplyDelta::Content:
            out += "{\"content\":";
            quote(out, d.text);
            out += '}';
            break;
        case ReplyDelta::CallBegin: {
            const ToolCall& tc = last_.tool_calls.back();
            if (legacy_) {
                out += "{\"function_call\":{\"name\":";
                quote(out, tc.name);
                out += ",\"arguments\":\"\"}}";
                break;
            }
            out += "{\"tool_calls\":[{\"index\":";
            out += std::to_string((int64_t)d.call);
            out += ",\"id\":";
            quote(out, tc.id);
            out += ",\"type\":\"function\",\"function\":{\"name\":";
            quote(out, tc.name);
            out += ",\"arguments\":\"\"}}]}";
            break;
        }
        case ReplyDelta::CallArgs:
            if (legacy_) {
                out += "{\"function_call\":{\"arguments\":";
                quote(out, d.text);
                out += "}}";
                break;
            }
            out += "{\"tool_calls\":[{\"index\":";
            out += std::to_string((int64_t)d.call);
            out += ",\"function\":{\"arguments\":";
            quote(out, d.text);
            out += "}}]}";
            break;
        case ReplyDelta::CallEnd:
            break;
        }
        delta_close(out);
    }
    return out;
}

std::string ChatDeltaStream::final_chunk(Finish f, const TimingsOut& t, const UsageOut&) {
    /* Resolve whatever the reader holds; a no-op if push already saw is_final. */
    std::string out = push(std::string_view(), true);
    open_role(out);
    const Finish a = adjusted_finish(f);
    out += chunk(json::object(), legacy_ && a == Finish::ToolCalls ? "function_call"
                                                                   : finish_reason_oai(a), &t);
    return out;
}

std::string ChatDeltaStream::error_chunk(const ApiError& e, const TimingsOut& t, const UsageOut& u) {
    /* Before any token is sent (e.g. eviction or failure during prefill), emit only the SSE error
     * frame so proxies and strict OpenAI clients see a clean zero-token failure rather than a
     * synthetic assistant message with finish_reason:"error". Once partial content has gone out,
     * close the open choice with finish_reason:"error" before the error event. */
    if (!role_sent_) return sse_error(e);
    return final_chunk(Finish::Error, t, u) + sse_error(e);
}


}  /* namespace server */
}  /* namespace rad */
