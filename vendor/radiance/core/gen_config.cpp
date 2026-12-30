/* gen_config.cpp -- reading a checkpoint's own sampling; see gen_config.h. */
#include "gen_config.h"

#include "rad_internal.h"

#include "util/json.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace rad {
namespace {

/* A numeric field, taken only if in range; otherwise warned about and dropped. */
void take(const char* what, const char* src, double v, double lo, double hi, bool lo_open,
          float* dst) {
    const bool ok = (lo_open ? v > lo : v >= lo) && v <= hi;
    if (ok) { *dst = (float)v; return; }
    RAD_WARN("%s states %s %g, which is outside %s%g, %g]; ignoring it",
             src, what, v, lo_open ? "(" : "[", lo, hi);
}

/* An integer field (a token count), same contract. */
void take_i(const char* what, const char* src, int64_t v, int64_t lo, int64_t hi, int* dst) {
    if (v >= lo && v <= hi) { *dst = (int)v; return; }
    RAD_WARN("%s states %s %lld, which is outside [%lld, %lld]; ignoring it",
             src, what, (long long)v, (long long)lo, (long long)hi);
}

/* Names the fields of `fields` that `read` does not hold, so a setting the sampler does not apply
 * (a repetition_penalty, say) is not dropped unseen: one warning for those, one info line for the
 * fields generation_config.json carries for other readers (eos_token_id is the stop set). */
void note_unread(const std::vector<std::string>& fields, const char* const* read, size_t n_read,
                 const char* src) {
    static const char* const kOther[] = { "bos_token_id", "eos_token_id", "pad_token_id",
                                          "decoder_start_token_id", "transformers_version",
                                          "_from_model_config", "use_cache" };
    std::string unread, other;
    for (const std::string& f : fields) {
        if (std::find(read, read + n_read, f) != read + n_read) continue;
        const bool known = std::find(std::begin(kOther), std::end(kOther), f) != std::end(kOther);
        std::string& to = known ? other : unread;
        to += (to.empty() ? "" : ", ") + log_sanitize(f);
    }
    if (!unread.empty()) RAD_WARN("%s: not read, so not applied: %s", src, unread.c_str());
    if (!other.empty()) RAD_INFO("%s: not sampler fields: %s", src, other.c_str());
}

void parse_token_id_array(const Json& arr, const char* src, const char* field,
                          std::vector<int32_t>* dst) {
    for (const auto& v : arr) {
        const int64_t id = v.is_number_integer() ? v.get<int64_t>() : -1;
        if (id < 0 || id > INT32_MAX) {
            RAD_WARN("%s states a %s entry outside [0, %d]; ignoring it",
                     src, field, INT32_MAX);
            continue;
        }
        dst->push_back((int)id);
    }
}

}  /* namespace */

SamplingParams GenSampling::onto(SamplingParams base) const {
    if (temp  >= 0.0f) base.temp  = temp;
    if (top_p >= 0.0f) base.top_p = top_p;
    if (min_p >= 0.0f) base.min_p = min_p;
    if (top_k >= 0)    base.top_k = top_k;
    if (ngram_ban_n >= 0)    base.ngram_ban_n = ngram_ban_n;
    if (ngram_window >= 0)   base.ngram_window = ngram_window;
    if (!ngram_whitelist.empty()) base.ngram_whitelist = ngram_whitelist;
    if (!suppress.empty())   base.suppress_tokens = suppress;
    return base;
}

/* Format a one-line summary of the active sampling configuration for startup logging.
 * Output format is pinned by tests/gen_config_test.cpp (gen_config_reads_the_ngram_ban). */
std::string GenSampling::describe(const SamplingParams& sp) {
    char buf[320];
    std::snprintf(buf, sizeof buf, "temperature %.2f, top_k %d%s, top_p %.2f, min_p %.2f",
                  (double)sp.temp, sp.top_k,
                  sp.top_k == 0 ? " (the 1024 most likely tokens, the sampler's candidate width)" : "",
                  (double)sp.top_p, (double)sp.min_p);
    std::string s(buf);
    if (sp.ngram_ban_n > 0) {
        char ban[96];
        if (sp.ngram_window > 0)
            std::snprintf(ban, sizeof ban, ", ngram ban n %d over the last %d tokens",
                          sp.ngram_ban_n, sp.ngram_window);
        else
            std::snprintf(ban, sizeof ban, ", ngram ban n %d over the whole sequence",
                          sp.ngram_ban_n);
        s += ban;
        if (!sp.ngram_whitelist.empty())
            s += ", whitelist " + std::to_string(sp.ngram_whitelist.size()) + " ids";
    }
    return s;
}

std::vector<GenFieldSource> gen_sampling_sources(const GenSampling& stated, const std::string& src,
                                                 const SamplingParams& served, const Config& cfg) {
    std::vector<GenFieldSource> out;
    auto field = [&](const char* flag, const char* name, bool given, bool said, std::string value) {
        if (given) return;   /* the option's own row says "command line" */
        std::string why = said        ? "from " + src
                        : src.empty() ? std::string("the model states no sampling of its own, so "
                                                    "this is the built-in default")
                                      : src + " states no " + name +
                                            ", so this is the built-in default";
        out.push_back({ flag, std::move(value), std::move(why) });
    };
    field("--temp", "temperature", cfg.sample_temp >= 0.0f, stated.temp >= 0.0f,
          fmt("%g", (double)served.temp));
    field("--top-k", "top_k", cfg.sample_top_k >= 0, stated.top_k >= 0,
          std::to_string(served.top_k));
    field("--top-p", "top_p", cfg.sample_top_p >= 0.0f, stated.top_p >= 0.0f,
          fmt("%g", (double)served.top_p));
    field("--min-p", "min_p", cfg.sample_min_p >= 0.0f, stated.min_p >= 0.0f,
          fmt("%g", (double)served.min_p));
    return out;
}

bool gen_sampling_parse(const std::string& json_text, const char* src, GenSampling* out) {
    /* A model-repo file, and container metadata reaches here too. Read it with the container's
     * bounds: a file that is refused never becomes a tree -- an unbounded read of a hostile one
     * could overflow this process's stack on the way to the dump or destructor below. */
    bool over = false, deep = false;
    Json j = Json::parse_container(json_text, &over, &deep);
    if (over || deep) {
        RAD_WARN("%s: %s; ignoring it", src, Json::bound_why(over, deep));
        return false;
    }
    if (j.is_discarded()) { RAD_WARN("%s: not valid JSON; ignoring it", src); return false; }
    if (!j.is_object()) { RAD_WARN("%s: not a JSON object; ignoring it", src); return false; }

    static const char* const kRead[] = { "do_sample", "temperature", "top_p", "min_p", "top_k",
                                         "no_repeat_ngram_size", "ngram_ban_n",
                                         "no_repeat_ngram_window_size", "ngram_window",
                                         "no_repeat_ngram_whitelist", "ngram_whitelist",
                                         "suppress_tokens" };
    std::vector<std::string> fields;
    for (auto f = j.begin(); f != j.end(); ++f) fields.push_back(f.key());
    note_unread(fields, kRead, std::size(kRead), src);

    /* `do_sample: false` means greedy, and transformers then ignores every other sampler field,
     * so take nothing else. */
    auto it = j.find("do_sample");
    if (it != j.end() && it->is_boolean() && !it->get<bool>()) { out->temp = 0.0f; return true; }

    it = j.find("temperature");
    if (it != j.end() && it->is_number()) take("temperature", src, it->get<double>(), 0.0, 2.0, false, &out->temp);
    it = j.find("top_p");
    if (it != j.end() && it->is_number()) take("top_p", src, it->get<double>(), 0.0, 1.0, true, &out->top_p);
    it = j.find("min_p");
    if (it != j.end() && it->is_number()) take("min_p", src, it->get<double>(), 0.0, 1.0, false, &out->min_p);
    it = j.find("top_k");
    if (it != j.end() && it->is_number_integer()) {
        if (it->is_number_unsigned() && it->get<uint64_t>() > (uint64_t)INT32_MAX) {
            RAD_WARN("%s states top_k %llu, which exceeds the supported range; ignoring it",
                     src, (unsigned long long)it->get<uint64_t>());
        } else {
            const int64_t v = it->get<int64_t>();
            /* -1 is transformers' "no top_k", this sampler's 0; below -1 is invalid. */
            if (v >= -1 && v <= (int64_t)INT32_MAX) out->top_k = (int)(v < 0 ? 0 : v);
            else RAD_WARN("%s states top_k %lld, which is not a count; ignoring it", src, (long long)v);
        }
    }

    /* The windowed no-repeat-n-gram ban. Its checkpoint name in transformers is
     * no_repeat_ngram_size / no_repeat_ngram_window_size (Unlimited-OCR ships 35 over the last
     * 128); this sampler's own names are taken too. The reference's negative window means the
     * whole sequence, which this sampler spells 0. */
    it = j.find("no_repeat_ngram_size");
    if (it == j.end() || !it->is_number_integer()) it = j.find("ngram_ban_n");
    if (it != j.end() && it->is_number_integer()) {
        if (it->is_number_unsigned() && it->get<uint64_t>() > (uint64_t)INT64_MAX) {
            RAD_WARN("%s states no_repeat_ngram_size %llu, which exceeds the supported range; ignoring it",
                     src, (unsigned long long)it->get<uint64_t>());
        } else {
            take_i("no_repeat_ngram_size", src, it->get<int64_t>(), 0, 256, &out->ngram_ban_n);
        }
    }

    it = j.find("no_repeat_ngram_window_size");
    if (it == j.end() || !it->is_number_integer()) it = j.find("ngram_window");
    if (it != j.end() && it->is_number_integer()) {
        if (it->is_number_unsigned() && it->get<uint64_t>() > (uint64_t)INT64_MAX) {
            RAD_WARN("%s states no_repeat_ngram_window_size %llu, which exceeds the supported range; ignoring it",
                     src, (unsigned long long)it->get<uint64_t>());
        } else {
            const int64_t v = it->get<int64_t>();
            take_i("no_repeat_ngram_window_size", src, v < 0 ? 0 : v, 0, 131072, &out->ngram_window);
        }
    }

    /* The ban's whitelist, a JSON array of token ids (the reference's whitelist_token_ids).
     * Values are warned about and dropped, like every other field here: an id is a vocabulary
     * coordinate, so a negative one is not a value at all. */
    it = j.find("no_repeat_ngram_whitelist");
    if (it == j.end() || !it->is_array()) {
        const auto own = j.find("ngram_whitelist");
        if (own != j.end() && own->is_array()) {
            it = own;
        } else if (it != j.end()) {
            RAD_WARN("%s states a no_repeat_ngram_whitelist that is not an array; ignoring it",
                     src);
            it = j.end();
        } else if (own != j.end()) {
            RAD_WARN("%s states an ngram_whitelist that is not an array; ignoring it", src);
            it = j.end();
        }
    }
    if (it != j.end() && it->is_array())
        parse_token_id_array(*it, src, "no_repeat_ngram_whitelist", &out->ngram_whitelist);

    /* transformers' suppress_tokens, a JSON array of ids. Dropped entry by entry like the
     * whitelist above. */
    it = j.find("suppress_tokens");
    if (it != j.end() && !it->is_array()) {
        RAD_WARN("%s states suppress_tokens that is not an array; ignoring it", src);
    } else if (it != j.end()) {
        parse_token_id_array(*it, src, "suppress_tokens", &out->suppress);
    }
    return out->any();
}

bool gen_sampling_from_file(const std::string& path, bool required, GenSampling* out) {
    std::string text;
    const int rst = read_text_file(path, text, kMaxContainerFile);
    if (rst == RAD_E_IO) {
        if (required) RAD_ERR("%s: cannot be read", path.c_str());
        return false;
    }
    if (rst != RAD_OK) {
        RAD_ERR("%s: larger than the 256 MiB a container file may be", path.c_str());
        return false;
    }
    return gen_sampling_parse(text, path.c_str(), out);
}

bool gen_sampling_from_kv(const std::function<const char*(const char*)>& get, GenSampling* out,
                          const std::vector<std::string>* fields) {
    /* Rebuilt as JSON and passed to gen_sampling_parse, so container metadata and the original
     * file share one set of range checks and one reading of `do_sample`. */
    Json j = Json::object();
    static const char* const kFields[] = { "do_sample", "temperature", "top_p", "min_p", "top_k",
                                           "no_repeat_ngram_size", "no_repeat_ngram_window_size",
                                           "no_repeat_ngram_whitelist", "suppress_tokens" };
    if (fields)
        note_unread(*fields, kFields, std::size(kFields), "the container's generation metadata");
    for (const char* k : kFields) {
        const char* v = get(k);
        if (!v || !*v) continue;
        if (std::strcmp(k, "do_sample") == 0) {
            /* rad-convert writes a JSON boolean as "1" or "0"; accept string booleans too. */
            if (std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0 ||
                std::strcmp(v, "False") == 0 || std::strcmp(v, "FALSE") == 0) {
                j[k] = false;
            } else if (std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 ||
                       std::strcmp(v, "True") == 0 || std::strcmp(v, "TRUE") == 0) {
                j[k] = true;
            } else {
                RAD_WARN("the container states generation.%s as \"%s\", which is not a boolean; "
                         "ignoring it", k, log_sanitize(v).c_str());
            }
            continue;
        }
        if (std::strcmp(k, "no_repeat_ngram_whitelist") == 0) {
            /* Not a number: the container's metadata is string-valued, and the whitelist is a
             * JSON array spelled as JSON text. Bounded like every other container input. */
            bool over = false, deep = false;
            Json w = Json::parse_container(v, &over, &deep);
            if (over || deep)
                RAD_WARN("the container states generation.%s as \"%s\", which is not a JSON "
                         "array of ids (%s); ignoring it",
                         k, log_sanitize(v).c_str(), Json::bound_why(over, deep));
            else if (!w.is_discarded()) j[k] = std::move(w);
            else
                RAD_WARN("the container states generation.%s as \"%s\", which is not a JSON "
                         "array of ids; ignoring it", k, log_sanitize(v).c_str());
            continue;
        }
        if (std::strcmp(k, "suppress_tokens") == 0) {
            /* An array of scalars is flattened to a space-separated string (flatten_json). */
            Json ids = Json::array();
            const char* p = v;
            while (*p) {
                while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') ++p;
                if (!*p) break;
                errno = 0;
                char* e = nullptr;
                const long long id = std::strtoll(p, &e, 10);
                const bool at_sep = (e != p) && (*e == '\0' || *e == ' ' || *e == '\t' ||
                                                 *e == '\r' || *e == '\n');
                if (!at_sep || errno == ERANGE) {
                    const char* tok_end = p;
                    while (*tok_end && *tok_end != ' ' && *tok_end != '\t' &&
                           *tok_end != '\r' && *tok_end != '\n')
                        ++tok_end;
                    RAD_WARN("the container states generation.%s entry \"%s\", which is not a valid "
                             "integer; ignoring it",
                             k, log_sanitize(std::string(p, tok_end)).c_str());
                    p = tok_end;
                    continue;
                }
                ids.push_back((int64_t)id);
                p = e;
            }
            j[k] = std::move(ids);
            continue;
        }
        char* end = nullptr;
        const bool is_int = std::strcmp(k, "top_k") == 0 ||
                            std::strncmp(k, "no_repeat_ngram", 15) == 0;
        if (is_int) {
            errno = 0;
            const long long iv = std::strtoll(v, &end, 10);
            if (end == v || *end != '\0' || errno == ERANGE) {
                RAD_WARN("the container states generation.%s as \"%s\", which is not an integer; "
                         "ignoring it", k, v);
                continue;
            }
            j[k] = (int64_t)iv;
        } else {
            errno = 0;
            const double d = std::strtod(v, &end);
            if (end == v || *end != '\0' || errno == ERANGE || !std::isfinite(d)) {
                RAD_WARN("the container states generation.%s as \"%s\", which is not a number; "
                         "ignoring it", k, v);
                continue;
            }
            j[k] = d;
        }
    }
    if (j.empty()) return false;
    return gen_sampling_parse(j.dump(), "the container's generation metadata", out);
}

std::string gen_sidecar_path(const std::string& model_path) {
    const size_t slash = model_path.find_last_of("/\\");
    const size_t dot   = model_path.find_last_of('.');
    const bool has_ext = dot != std::string::npos && (slash == std::string::npos || dot > slash);
    return (has_ext ? model_path.substr(0, dot) : model_path) + ".generation.json";
}

}  /* namespace rad */
