/* config.cpp -- the command line. Every pool is budgeted explicitly, with no profiling pass,
 * utilisation fraction or workload inference. The KV-versus-weights trade is workload-dependent
 * and the operator's to make; re-optimising it quietly would make benchmarks irreproducible
 * (spec §6).
 */
#include "rad_core.h"
#include "sched/draft_depth.h"   /* the --draft-depth-load lists */
#include "kld.h"
#include "cvec.h"
#include "format/rope_override.h"
#include "sample/host_ref.h"
#include "server/oai.h"
#include "server/http.h"
#include "server/loras.h"
#include "diag/diag.h"
#include "fleet/config.h"
#include "util/kernel_list.h"
#include "place/planner.h"
#include "kvstream/plan.h"
#include "util/json.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <set>
#include <sys/stat.h>

namespace rad {

namespace {

/* ------------------------------------------------------------------ parsing & display helpers */

/* The long name is the point: nobody types it by accident (see Config::keyless_remote_access). */
const char* const g_keyless_remote_flag =
    "--DO_NOT_USE_UNLESS_YOU_KNOW_WHAT_YOU_ARE_DOING_enable_remote_dashboard_access_without_apikey";

/* The four names exactly, lower case; anything else is refused rather than mapped to a tier. */
bool parse_table_placement(const char* v, TablePlacement* out) {
    if      (!std::strcmp(v, "auto")) *out = TablePlacement::Auto;
    else if (!std::strcmp(v, "vram")) *out = TablePlacement::Vram;
    else if (!std::strcmp(v, "ram"))  *out = TablePlacement::Ram;
    else if (!std::strcmp(v, "disk")) *out = TablePlacement::Disk;
    else return false;
    return true;
}

/* The whole argument must be a number: atof reads "high" as 0, which for --temp silently means
 * greedy decoding. */
bool parse_num(const char* flag, const char* v, double* out) {
    char* end = nullptr;
    errno = 0;
    const double d = std::strtod(v, &end);
    if (!*v || !end || *end || errno == ERANGE || !std::isfinite(d)) {
        RAD_ERR("%s takes a number, not '%s'", flag, v);
        return false;
    }
    *out = d;
    return true;
}

bool parse_int(const char* flag, const char* v, int64_t lo, int64_t hi, int64_t* out) {
    char* end = nullptr;
    errno = 0;
    const long long n = std::strtoll(v, &end, 10);
    if (!*v || !end || *end || errno == ERANGE) {
        RAD_ERR("%s takes a whole number, not '%s'", flag, v);
        return false;
    }
    if (n < lo || n > hi) {
        if (lo > INT32_MIN && (hi == INT32_MAX || hi == INT64_MAX))
            RAD_ERR("%s must be >= %lld, not %lld", flag, (long long)lo, n);
        else
            RAD_ERR("%s must be in [%lld, %lld], not %lld", flag, (long long)lo, (long long)hi, n);
        return false;
    }
    *out = n;
    return true;
}

/* A comma-separated list of whole numbers (--diagnose-concurrency, --diagnose-prefill). An empty
 * element, a trailing comma or a value out of range refuses the list rather than dropping it. */
bool parse_int_list(const char* flag, const char* v, int64_t lo, int64_t hi,
                    std::vector<int>* out) {
    std::vector<int> got;
    const char* p = v;
    for (;;) {
        const char* comma = std::strchr(p, ',');
        const std::string one(p, comma ? (size_t)(comma - p) : std::strlen(p));
        int64_t n = 0;
        if (!parse_int(flag, one.c_str(), lo, hi, &n)) return false;
        got.push_back((int)n);
        if (!comma) break;
        p = comma + 1;
    }
    *out = std::move(got);
    return true;
}

/* Sampler defaults are checked against the request range (server::sampler_value_ok) at startup;
 * an out-of-range default would 400 every request that omits the field. */
bool sampler_num(const char* flag, const char* field, const char* v, double* out) {
    if (!parse_num(flag, v, out)) return false;
    std::string why;
    if (!server::sampler_value_ok(field, *out, &why)) {
        RAD_ERR("%s %s: %s %s", flag, v, field, why.c_str());
        return false;
    }
    return true;
}

bool sampler_int(const char* flag, const char* field, const char* v, int* out) {
    int64_t n = 0;
    double d = 0;
    if (!parse_int(flag, v, INT32_MIN, INT32_MAX, &n) || !sampler_num(flag, field, v, &d))
        return false;
    *out = (int)n;
    return true;
}

const char* const kTemplateOwnNames[] = {
    "messages", "tools", "bos_token", "eos_token", "add_generation_prompt",
};

/* --chat-template-kwargs: a JSON object, or @FILE holding one, merged key by key into `out`. */
bool parse_template_kwargs(const char* v, std::map<std::string, std::string>* out, bool dry_run) {
    std::string text = v, src = "--chat-template-kwargs";
    if (!text.empty() && text[0] == '@') {
        if (dry_run) {
            RAD_ERR("--chat-template-kwargs @FILE cannot be read during dry-run validation");
            return false;
        }
        const std::string path = text.substr(1);
        constexpr size_t kMaxTemplateKwargsBytes = (size_t)1 << 20;
        if (read_text_file(path, text, kMaxTemplateKwargsBytes) != RAD_OK) {
            RAD_ERR("--chat-template-kwargs %s: cannot read %s (must be a regular file <= 1 MiB)",
                    v, path.c_str());
            return false;
        }
        src += " " + path;
    }
    bool over = false, deep = false;
    const Json j = Json::parse_container(text, &over, &deep);
    if (j.is_discarded() || !j.is_object()) {
        RAD_ERR("%s takes a JSON object, such as '{\"enable_thinking\": false}'", src.c_str());
        return false;
    }
    for (auto it = j.begin(); it != j.end(); ++it) {
        for (const char* own : kTemplateOwnNames)
            if (it.key() == own) {
                RAD_ERR("%s: '%s' is set by the server for every request and cannot be a template "
                        "variable", src.c_str(), own);
                return false;
            }
        if (it.key() == "enable_thinking" && !it.value().is_boolean()) {
            RAD_ERR("%s: enable_thinking takes true or false", src.c_str());
            return false;
        }
        (*out)[it.key()] = it.value().dump();
    }
    return true;
}

std::string onoff(bool b) { return b ? "on" : "off"; }
std::string num_s(int64_t v) { return std::to_string(v); }
std::string or_none(const std::string& s, const char* none) { return s.empty() ? std::string(none) : s; }
std::string fnum(double v) { char b[48]; snprintf(b, sizeof b, "%g", v); return b; }
template <class T>
std::string opt_s(const std::optional<T>& v, const char* unset) {
    if (!v) return unset;
    if constexpr (std::is_floating_point_v<T>) return fnum((double)*v);
    else return std::to_string(*v);
}
std::string joined(const std::map<std::string, std::string>& m, const char* sep) {
    std::string s;
    for (const auto& [k, v] : m) s += (s.empty() ? "" : ",") + k + sep + v;
    return s.empty() ? "none" : s;
}
std::string joined_vec(const std::vector<std::string>& v, const char* empty_label) {
    std::string s;
    for (const std::string& e : v) s += (s.empty() ? "" : ",") + e;
    return s.empty() ? std::string(empty_label) : s;
}
std::string joined_ints(const std::vector<int>& v) {
    std::string s;
    for (int n : v) s += (s.empty() ? "" : ",") + num_s(n);
    return s;
}

/* ------------------------------------------------------------------ declarative option table */

struct ParseCtx {
    bool pool_all = false;   /* --host-pool-mib was given: split among the ranks at the end */
    bool dry_run  = false;   /* untrusted validation: skip host @FILE reads, stat() and getenv() */
    int  verbose  = 0;       /* 1 for -v (Debug), 2 for -vv (Trace); applied on !dry_run success */
};

using ParseFn = std::function<bool(const char* flag, const char* v, Config* c, ParseCtx* ctx)>;
using ShowFn  = std::function<std::string(const Config& c)>;

/* Single source of truth for every CLI flag: drives --help, config_flags(), config_parse(), and
 * the startup report (diag::config_rows / config_option_names). */
struct ConfigOpt {
    const char* name;
    const char* arg;     /* nullptr for switches */
    const char* help;
    ParseFn     parse;
    ShowFn      show;    /* nullptr only for --help */
    const char* alias = nullptr;
};

ConfigOpt opt_custom(const char* n, const char* a, const char* h, ParseFn p, ShowFn s) {
    return { n, a, h, std::move(p), std::move(s), nullptr };
}
ConfigOpt opt_str(const char* n, const char* a, const char* h,
                  std::string Config::*m, const char* empty = nullptr) {
    return { n, a, h,
             [m](const char*, const char* v, Config* c, ParseCtx*) { c->*m = v; return true; },
             [m, empty](const Config& c) { return empty ? or_none(c.*m, empty) : c.*m; } };
}
ConfigOpt opt_str_enum(const char* n, const char* a, const char* h, std::string Config::*m,
                       std::initializer_list<const char*> vals, const char* expected,
                       bool Config::*given = nullptr) {
    std::vector<const char*> allowed(vals);
    return { n, a, h,
             [m, allowed, expected, given](const char* f, const char* v, Config* c, ParseCtx*) {
                 for (const char* ok : allowed)
                     if (!std::strcmp(v, ok)) {
                         c->*m = v;
                         if (given) c->*given = true;
                         return true;
                     }
                 RAD_ERR("%s takes %s, not '%s'", f, expected, v);
                 return false;
             },
             [m](const Config& c) { return c.*m; } };
}
template <class T>
ConfigOpt opt_int(const char* n, const char* a, const char* h, T Config::*m,
                  int64_t lo, int64_t hi, ShowFn show = nullptr, const char* alias = nullptr) {
    if (!show) show = [m](const Config& c) { return num_s((int64_t)(c.*m)); };
    return { n, a, h,
             [m, lo, hi](const char* f, const char* v, Config* c, ParseCtx*) {
                 int64_t x = 0;
                 if (!parse_int(f, v, lo, hi, &x)) return false;
                 c->*m = static_cast<T>(x);
                 return true;
             },
             std::move(show), alias };
}
template <class T>
ConfigOpt opt_int_z(const char* n, const char* a, const char* h, T Config::*m,
                    int64_t lo, int64_t hi, const char* z) {
    return opt_int(n, a, h, m, lo, hi,
                   [m, z](const Config& c) { return (c.*m) > 0 ? num_s((int64_t)(c.*m)) : std::string(z); });
}
template <class T>
ConfigOpt opt_int_s(const char* n, const char* a, const char* h, T Config::*m,
                    int64_t lo, int64_t hi, const char* z = nullptr) {
    return opt_int(n, a, h, m, lo, hi, [m, z](const Config& c) {
        return (z && !(c.*m)) ? std::string(z) : num_s((int64_t)(c.*m)) + " s";
    });
}
template <class T>
ConfigOpt opt_auto(const char* n, const char* a, const char* h, T Config::*m,
                   int64_t lo, int64_t hi, const char* z = nullptr) {
    return { n, a, h,
             [m, lo, hi](const char* f, const char* v, Config* c, ParseCtx*) {
                 int64_t x = -1;
                 if (std::strcmp(v, "auto") && !parse_int(f, v, lo, hi, &x)) return false;
                 c->*m = static_cast<T>(x);
                 return true;
             },
             [m, z](const Config& c) {
                 return (c.*m) < 0 ? std::string("auto")
                      : (z && (c.*m) == 0) ? std::string(z) : num_s((int64_t)(c.*m));
             } };
}
ConfigOpt opt_flag(const char* n, const char* h, bool Config::*m, bool val = true,
                   ShowFn show = nullptr) {
    if (!show) show = [m](const Config& c) { return onoff(c.*m); };
    return { n, nullptr, h,
             [m, val](const char*, const char*, Config* c, ParseCtx*) { c->*m = val; return true; },
             std::move(show) };
}
ConfigOpt opt_bool(const char* n, const char* a, const char* h, bool Config::*m,
                   const char* tw, const char* fw, const char* expected = nullptr) {
    return { n, a, h,
             [m, tw, fw, expected](const char* f, const char* v, Config* c, ParseCtx*) {
                 if      (!std::strcmp(v, tw)) c->*m = true;
                 else if (!std::strcmp(v, fw)) c->*m = false;
                 else {
                     if (expected) RAD_ERR("%s takes %s, not '%s'", f, expected, v);
                     else          RAD_ERR("%s takes %s or %s, not '%s'", f, tw, fw, v);
                     return false;
                 }
                 return true;
             },
             [m, tw, fw](const Config& c) { return std::string(c.*m ? tw : fw); } };
}
ConfigOpt opt_bin(const char* n, const char* a, const char* h, int Config::*m,
                  const char* w0, const char* w1, const char* first = nullptr) {
    return { n, a, h,
             [m, w0, w1, first](const char* f, const char* v, Config* c, ParseCtx*) {
                 if      (!std::strcmp(v, w0)) c->*m = 0;
                 else if (!std::strcmp(v, w1)) c->*m = 1;
                 else {
                     const char* a = first ? first : w0;
                     const char* b = (first && !std::strcmp(first, w1)) ? w0 : w1;
                     RAD_ERR("%s takes %s or %s, not '%s'", f, a, b, v);
                     return false;
                 }
                 return true;
             },
             [m, w0, w1](const Config& c) { return std::string(c.*m ? w1 : w0); } };
}
template <class T>
ConfigOpt opt_prob(const char* n, const char* a, const char* h, T Config::*m,
                   const char* what, ShowFn show = nullptr) {
    if (!show) show = [m](const Config& c) { return fnum((double)(c.*m)); };
    return { n, a, h,
             [m, what](const char* f, const char* v, Config* c, ParseCtx*) {
                 char* e = nullptr;
                 const double d = std::strtod(v, &e);
                 if (e == v || *e || !(d >= 0.0 && d <= 1.0)) {
                     RAD_ERR("%s takes %s in [0, 1], not '%s'", f, what, v);
                     return false;
                 }
                 c->*m = static_cast<T>(d);
                 return true;
             },
             std::move(show) };
}
template <class T>
ConfigOpt opt_opt_i(const char* n, const char* a, const char* h, std::optional<T> Config::*m,
                    int64_t lo, int64_t hi, const char* unset) {
    return { n, a, h,
             [m, lo, hi](const char* f, const char* v, Config* c, ParseCtx*) {
                 int64_t x = 0;
                 if (!parse_int(f, v, lo, hi, &x)) return false;
                 c->*m = static_cast<T>(x);
                 return true;
             },
             [m, unset](const Config& c) { return opt_s(c.*m, unset); } };
}
ConfigOpt opt_samp_f(const char* n, const char* a, const char* h, const char* field, float Config::*m) {
    return { n, a, h,
             [field, m](const char* f, const char* v, Config* c, ParseCtx*) {
                 double d = 0;
                 if (!sampler_num(f, field, v, &d)) return false;
                 c->*m = (float)d;
                 return true;
             },
             [m](const Config& c) { return c.*m < 0 ? std::string("unset") : fnum(c.*m); } };
}
ConfigOpt opt_samp_of(const char* n, const char* a, const char* h, const char* field,
                      std::optional<float> Config::*m) {
    return { n, a, h,
             [field, m](const char* f, const char* v, Config* c, ParseCtx*) {
                 double d = 0;
                 if (!sampler_num(f, field, v, &d)) return false;
                 c->*m = (float)d;
                 return true;
             },
             [m](const Config& c) { return opt_s(c.*m, "the request default"); } };
}
ConfigOpt opt_samp_oi(const char* n, const char* a, const char* h, const char* field,
                      std::optional<int> Config::*m, int min_v = INT32_MIN) {
    return { n, a, h,
             [field, m, min_v](const char* f, const char* v, Config* c, ParseCtx*) {
                 int x = 0;
                 if (!sampler_int(f, field, v, &x)) return false;
                 if (x < min_v) { RAD_ERR("%s must be >= %d, not %d", f, min_v, x); return false; }
                 c->*m = x;
                 return true;
             },
             [m](const Config& c) { return opt_s(c.*m, "the request default"); } };
}
ConfigOpt opt_load_list(const char* n, const char* h, std::string Config::*m, bool jump = false) {
    return { n, "LIST", h,
             [m, jump](const char* f, const char* v, Config* c, ParseCtx*) {
                 double probe[DraftDepthCfg::kLoadSeqs];
                 const int cap = jump ? (int)DraftDepthCfg::kJumps : (int)DraftDepthCfg::kLoadSeqs;
                 if (*v && draft_depth_parse_list(v, probe, cap, jump ? 0.0 : 1e-6, 1000.0) < 1) {
                     RAD_ERR("%s takes 1..%d comma-separated %s numbers, not '%s'", f, cap,
                             jump ? "non-negative" : "positive", v);
                     return false;
                 }
                 c->*m = v;
                 return true;
             },
             [m](const Config& c) { return or_none(c.*m, "builtin"); } };
}
ConfigOpt opt_ilist(const char* n, const char* a, const char* h,
                    std::vector<int> Config::*m, int64_t lo, int64_t hi) {
    return { n, a, h,
             [m, lo, hi](const char* f, const char* v, Config* c, ParseCtx*) {
                 return parse_int_list(f, v, lo, hi, &(c->*m));
             },
             [m](const Config& c) { return joined_ints(c.*m); } };
}

/* Custom parsers for the genuinely complex flags. */
bool parse_prefill_interleave(const char* f, const char* v, Config* c, ParseCtx*) {
    c->prefill_interleave_set = true;
    if (!std::strcmp(v, "auto")) { c->prefill_interleave = -1; c->prefill_interleave_share = 0.25; return true; }
    if (!std::strncmp(v, "auto:", 5)) {
        char* e = nullptr;
        const double sh = std::strtod(v + 5, &e);
        if (e == v + 5 || *e || !(sh > 0.0 && sh <= 4.0)) {
            RAD_ERR("--prefill-interleave %s: auto:SHARE takes a share in (0, 4]", v);
            return false;
        }
        c->prefill_interleave = -1; c->prefill_interleave_share = sh; return true;
    }
    return parse_int(f, v, 0, 64, &c->prefill_interleave);
}

bool parse_kv_cache_dtype(const char*, const char* v, Config* c, ParseCtx*) {
    if (!std::strcmp(v, "fp8_v4") || !std::strcmp(v, "k6_v4")) {
        RAD_ERR("--kv-cache-dtype %s: the packed caches are no longer served; i8 is the "
                "8-bit cache (int8 K and V, a scale each per token and head)", v);
        return false;
    }
    if (std::strcmp(v, "bf16") && std::strcmp(v, "i8") && std::strcmp(v, "i6r") &&
        std::strcmp(v, "i4r") && std::strcmp(v, "fp8")) {
        RAD_ERR("--kv-cache-dtype takes bf16, i8, i6r, i4r or fp8, not '%s'", v);
        return false;
    }
    c->kv_cache_dtype = v;
    return true;
}

bool parse_embedding_placement(const char*, const char* v, Config* c, ParseCtx*) {
    TablePlacement p;
    if (!parse_table_placement(v, &p) || (p != TablePlacement::Ram && p != TablePlacement::Vram)) {
        if (parse_table_placement(v, &p) && p == TablePlacement::Auto)
            RAD_ERR("--embedding-placement auto was removed: ram, the default, holds the "
                    "table in pinned host memory, and vram keeps it on the card");
        else
            RAD_ERR("--embedding-placement takes ram or vram, not '%s'", v);
        return false;
    }
    c->embedding_placement = p;
    c->embedding_placement_given = true;
    return true;
}

bool parse_ngram_placement(const char* f, const char* v, Config* c, ParseCtx*) {
    TablePlacement p;
    std::string share_dir, disk_dir;
    if (!std::strncmp(v, "ram=", 4)) {
        share_dir = v + 4;
        if (share_dir.empty()) {
            RAD_ERR("--ngram-placement ram= needs a directory: ram=DIR, the tmpfs that "
                    "holds the shared table");
            return false;
        }
        p = TablePlacement::Ram;
    } else if (!std::strncmp(v, "disk=", 5)) {
        disk_dir = v + 5;
        if (disk_dir.empty()) {
            RAD_ERR("--ngram-placement disk= needs a directory: disk=DIR, where the table "
                    "is read from its own file");
            return false;
        }
        p = TablePlacement::Disk;
    } else if (!parse_table_placement(v, &p)) {
        RAD_ERR("%s takes auto, vram, ram, ram=DIR, disk or disk=DIR, not '%s'", f, v);
        return false;
    }
    c->ngram_share_dir = share_dir; c->ngram_disk_dir = disk_dir; c->ngram_placement = p;
    return true;
}

bool parse_lora_targets(const char*, const char* v, Config* c, ParseCtx*) {
    std::set<std::string> leaves;
    std::string cur;
    for (const char* q = v;; ++q) {
        if (*q == ',' || !*q) {
            if (!cur.empty()) leaves.insert(cur);
            cur.clear();
            if (!*q) break;
        } else if (std::isalnum((unsigned char)*q) || *q == '_') {
            cur += *q;
        } else if (*q != ' ') {
            RAD_ERR("--lora-target-modules takes module leaf names (q_proj,k_proj,...); '%s' holds '%c'", v, *q);
            return false;
        }
    }
    if (leaves.empty()) { RAD_ERR("--lora-target-modules names no module"); return false; }
    c->lora.targets.assign(leaves.begin(), leaves.end());
    return true;
}

bool parse_draft_min_accept(const char* f, const char* v, Config* c, ParseCtx*) {
    double d = 0;
    if (!parse_num(f, v, &d)) return false;
    if (!(d >= 0.0 && d <= 16.0)) {
        RAD_ERR("--draft-min-accept must be in [0, 16] tokens per verify step, not '%s'", v);
        return false;
    }
    if (d > 0.0 && d <= 1.0) {
        RAD_ERR("--draft-min-accept %s never gates: a verify yields at least 1 token; give "
                "0 (off) or a value above 1", v);
        return false;
    }
    c->draft_min_accept = d;
    return true;
}

bool parse_draft_verify(const char*, const char* v, Config* c, ParseCtx*) {
    if (!std::strcmp(v, "token") || !std::strcmp(v, "rowwise")) {
        c->draft_verify_block = false; c->draft_verify_traversal = false;
    } else if (!std::strcmp(v, "block")) {
        c->draft_verify_block = true;  c->draft_verify_traversal = false;
    } else if (!std::strcmp(v, "traversal")) {
        c->draft_verify_block = false; c->draft_verify_traversal = true;
    } else {
        RAD_ERR("--draft-verify takes token (rowwise), block or traversal, not '%s'", v);
        return false;
    }
    return true;
}

bool parse_api_key_env(const char*, const char* v, Config* c, ParseCtx* ctx) {
    if (!*v) { RAD_ERR("--api-key-env takes the name of an environment variable"); return false; }
    if (ctx && ctx->dry_run) {
        c->api_key_env = v;
        return true;
    }
    const char* k = std::getenv(v);
    if (!k || !*k) {
        RAD_ERR("--api-key-env: %s is unset or empty; refusing to serve keyless under a "
                "guarded-looking command line", v);
        return false;
    }
    c->api_key = k; c->api_key_env = v;
    return true;
}

bool parse_reasoning_effort_map(const char*, const char* v, Config* c, ParseCtx*) {
    const std::string all = v;
    for (size_t at = 0; at <= all.size(); ) {
        const size_t end = std::min(all.find(',', at), all.size());
        const std::string pair = all.substr(at, end - at);
        const size_t eq = pair.find('=');
        if (eq == std::string::npos || eq == 0 || eq + 1 == pair.size() ||
            pair.find('=', eq + 1) != std::string::npos) {
            RAD_ERR("--reasoning-effort-map takes FROM=TO pairs separated by commas, not '%s'", pair.c_str());
            return false;
        }
        c->reasoning_effort_map[pair.substr(0, eq)] = pair.substr(eq + 1);
        at = end + 1;
    }
    return true;
}

bool parse_reasoning_effort_budgets(const char*, const char* v, Config* c, ParseCtx*) {
    bool over = false, deep = false;
    const Json j = Json::parse_container(v, &over, &deep);
    if (j.is_discarded() || !j.is_object()) {
        RAD_ERR("--reasoning-effort-budgets takes a JSON object");
        return false;
    }
    std::map<std::string, ThinkingTokenRange> parsed;
    for (auto it = j.begin(); it != j.end(); ++it) {
        if (it.key().empty() || !it.value().is_object()) {
            RAD_ERR("--reasoning-effort-budgets: '%s' must name an object", it.key().c_str());
            return false;
        }
        ThinkingTokenRange r;
        for (auto b = it.value().begin(); b != it.value().end(); ++b) {
            if (b.key() != "min-tokens" && b.key() != "max-tokens") {
                RAD_ERR("--reasoning-effort-budgets: '%s.%s' is not min-tokens or max-tokens",
                        it.key().c_str(), b.key().c_str());
                return false;
            }
            if (!b.value().is_number_integer()) {
                RAD_ERR("--reasoning-effort-budgets: '%s.%s' takes a whole number",
                        it.key().c_str(), b.key().c_str());
                return false;
            }
            if (b.value().is_number_unsigned() && b.value().get<uint64_t>() > INT32_MAX) {
                RAD_ERR("--reasoning-effort-budgets: '%s.%s' is out of range",
                        it.key().c_str(), b.key().c_str());
                return false;
            }
            const int64_t n = b.value().get<int64_t>();
            if ((b.key() == "min-tokens" && (n < 0 || n > INT32_MAX)) ||
                (b.key() == "max-tokens" && (n < -1 || n > INT32_MAX))) {
                RAD_ERR("--reasoning-effort-budgets: '%s.%s' is out of range",
                        it.key().c_str(), b.key().c_str());
                return false;
            }
            if (b.key() == "min-tokens") r.min_tokens = (int32_t)n;
            else                          r.max_tokens = (int32_t)n;
        }
        if (r.max_tokens >= 0 && r.min_tokens > r.max_tokens) {
            RAD_ERR("--reasoning-effort-budgets: '%s' has min-tokens %d above max-tokens %d",
                    it.key().c_str(), r.min_tokens, r.max_tokens);
            return false;
        }
        parsed[it.key()] = r;
    }
    c->reasoning_effort_budgets = std::move(parsed);
    return true;
}

std::string reasoning_effort_budgets_json(const Config& c) {
    Json j = Json::object();
    for (const auto& [effort, r] : c.reasoning_effort_budgets)
        j[effort] = { { "min-tokens", r.min_tokens }, { "max-tokens", r.max_tokens } };
    return j.empty() ? std::string("none") : j.dump();
}

bool parse_dry_breakers(const char*, const char* v, Config* c, ParseCtx*) {
    bool over = false, deep = false;
    const Json j = Json::parse_container(v, &over, &deep);
    bool strings = j.is_array();
    if (strings) for (const auto& e : j) strings = strings && e.is_string();
    if (!strings) {
        RAD_ERR("--dry-sequence-breakers takes a JSON array of strings, such as '[\"\\n\", \":\"]', not '%s'", v);
        return false;
    }
    if (j.size() > kDryMaxBreakers) {
        RAD_ERR("--dry-sequence-breakers holds %zu strings; the sampler takes at most %zu",
                j.size(), kDryMaxBreakers);
        return false;
    }
    c->sample_dry_seq_breakers = j.get<std::vector<std::string>>();
    return true;
}

/* Built once on first use so the dynamic help string for --draft-window is always initialised. */
const std::vector<ConfigOpt>& config_opts() {
    static const std::string kDraftWindowHelp =
        std::string("fixed | adaptive: how many drafts each sequence carries. fixed drafts\n"
                    "                                    --num-speculative-tokens every step; adaptive makes that\n"
                    "                                    the ceiling and follows each sequence's acceptance and the\n"
                    "                                    measured step cost (a draft head, or prompt lookup alone). Default ") +
        draft_window_name(kDraftWindowDefault);

    static const std::vector<ConfigOpt> kOpts = {
        opt_str("--model", "PATH",
                "the .rad container, a checkpoint served as it stands, or a\n"
                "Hugging Face repo id (owner/name), fetched before startup", &Config::model),
        opt_str("--download-dir", "DIR",
                "where a repo id is fetched to; default\n"
                "$XDG_CACHE_HOME/radiance/hf, else ~/.cache/radiance/hf",
                &Config::download_dir, "the XDG cache (~/.cache/radiance/hf)"),
        opt_str("--model-revision", "REV",
                "the hub revision -- a branch, tag, full commit sha or refs/pr/N --\n"
                "a repo id is fetched at; default the repo's moving main branch",
                &Config::model_revision, "the repo's main branch"),
        opt_str("--radiance-home", "DIRS",
                "where kernels/, architectures/ and quantizers/ live; several\n"
                "homes separated by ':' are searched in order, the first winning",
                &Config::radiance_home),
        opt_custom("--kernels", "LIST",
                "the kernel libraries to use, separated by ',' or ':', first wins; unnamed ones are not loaded. Default: every library found",
                [](const char*, const char* v, Config* c, ParseCtx*) { c->kernel_hierarchy = rad_split_kernel_list(v); return true; },
                [](const Config& c) { return joined_vec(c.kernel_hierarchy, "every library found"); }),

        opt_int("--tp", "N", "tensor-parallel ranks", &Config::tp, 1, INT32_MAX),
        opt_bin("--tp-wire", "MODE",
                "cross-rank all-reduce payload: exact (default) or wht6, a\n"
                "lossy wire: rotated 6-bit at 2 ranks, tiered int8 at 3\n"
                "and 4, none at 8", &Config::tp_wire_exact, "wht6", "exact", "exact"),
        opt_int("--tp-wire-min-kb", "N", "smallest all-reduce, in KiB, the lossy wire is used for",
                &Config::tp_wire_min_kb, 0, INT64_MAX / 1024),
        opt_custom("--shard-trunk", "MODE",
                "auto (default) | on | off -- shard replicated shared expert\n"
                "across ranks (auto weighs bytes saved vs collectives; off when drafting)",
                [](const char*, const char* v, Config* c, ParseCtx*) {
                    if      (!std::strcmp(v, "auto")) c->shard_trunk = 0;
                    else if (!std::strcmp(v, "on"))   c->shard_trunk = 1;
                    else if (!std::strcmp(v, "off"))  c->shard_trunk = -1;
                    else { RAD_ERR("--shard-trunk takes auto, on or off, not '%s'", v); return false; }
                    return true;
                },
                [](const Config& c) { return std::string(c.shard_trunk > 0 ? "on" : c.shard_trunk < 0 ? "off" : "auto"); }),
        opt_custom("--shard-attn", "MODE",
                "auto (default) | on | off -- shard attention heads across\n"
                "attn_world (auto weighs bytes saved vs collectives; off when drafting)",
                [](const char*, const char* v, Config* c, ParseCtx*) {
                    if      (!std::strcmp(v, "auto")) c->shard_attn = 0;
                    else if (!std::strcmp(v, "on"))   c->shard_attn = 1;
                    else if (!std::strcmp(v, "off"))  c->shard_attn = -1;
                    else { RAD_ERR("--shard-attn takes auto, on or off, not '%s'", v); return false; }
                    return true;
                },
                [](const Config& c) { return std::string(c.shard_attn > 0 ? "on" : c.shard_attn < 0 ? "off" : "auto"); }),
        opt_bin("--tp-attn-split", "MODE",
                "heads (default) | rows -- how a prefill-sized step's\n"
                "attention splits over the ranks: rows gives each rank all\n"
                "heads of its rows, a faster prefill for the projections at\n"
                "full width on every card; not bit-identical to heads",
                &Config::tp_attn_rows, "heads", "rows"),
        opt_bool("--prefill-staging", "MODE",
                "on (default) | off -- copy a prefill step's pooled experts onto the card into\n"
                "the arena's ring before the GEMMs that read them; off reads them in place over\n"
                "the link instead, which is faster where the link has the room",
                &Config::prefill_staging, "on", "off"),
        opt_bool("--weight-prefetch", "MODE",
                "on (default) | off -- read a GEMM's weight into the cache\n"
                "beside the collective before it; off for an engine that\n"
                "shares its cards with another server", &Config::weight_prefetch, "on", "off"),
        opt_custom("--p2p", "MODE",
                "how the collectives reach the other cards: auto (default)\n"
                "asks the driver, on requires peer access and stops without\n"
                "it, off exchanges through pinned host memory",
                [](const char*, const char* v, Config* c, ParseCtx*) {
                    if      (!std::strcmp(v, "auto")) c->p2p = RAD_P2P_AUTO;
                    else if (!std::strcmp(v, "on"))   c->p2p = RAD_P2P_ON;
                    else if (!std::strcmp(v, "off"))  c->p2p = RAD_P2P_OFF;
                    else { RAD_ERR("--p2p takes auto, on or off, not '%s'", v); return false; }
                    return true;
                },
                [](const Config& c) { return std::string(c.p2p == RAD_P2P_ON ? "on" : c.p2p == RAD_P2P_OFF ? "off" : "auto"); }),
        opt_int("--max-num-batched-tokens", "N", "the largest token count one step may carry",
                &Config::max_tok, 1, INT64_MAX),
        opt_custom("--busy-prefill-chunk", "MODE",
                "a prefill chunk's share of a step that has other work: auto\n"
                "(default) leaves decode rows and new requests their room,\n"
                "off takes the whole step, N holds the chunk to N tokens",
                [](const char* f, const char* v, Config* c, ParseCtx*) {
                    if      (!std::strcmp(v, "auto")) { c->busy_prefill_chunk = -1; return true; }
                    else if (!std::strcmp(v, "off"))  { c->busy_prefill_chunk = 0;  return true; }
                    return parse_int(f, v, 1, INT64_MAX, &c->busy_prefill_chunk);
                },
                [](const Config& c) {
                    return c.busy_prefill_chunk < 0 ? std::string("auto")
                         : c.busy_prefill_chunk == 0 ? std::string("off") : num_s(c.busy_prefill_chunk);
                }),
        opt_custom("--prefill-interleave", "N",
                "decode-only steps after each prefill chunk while other\n"
                "sequences decode, at most 64; auto fits them in a quarter\n"
                "of the chunk step's time, auto:SHARE in SHARE of it (0-4];\n"
                "0 lets every step carry a chunk; served default auto:0.25\n"
                "(0 under --deterministic, KL mode, generators)",
                parse_prefill_interleave,
                [](const Config& c) {
                    return c.prefill_interleave > 0 ? num_s(c.prefill_interleave)
                         : c.prefill_interleave < 0 ? "auto:" + std::to_string(c.prefill_interleave_share)
                                                    : std::string("off");
                }),
        opt_int("--preempt-wait-ms", "N",
                "how long a preempted prefill may wait for the whole-\n"
                "recompute gate before reclaiming cache blocks and\n"
                "preempting the lowest-priority running request; 0\n"
                "(default 5000) falls back on the next step", &Config::preempt_wait_ms, 0, INT64_MAX),
        opt_int("--sched-max-wait-ms", "N",
                "throughput: a request waiting this long goes ahead of\n"
                "every request of its priority (default 120000)",
                &Config::sched_max_wait_ms, 1, INT64_MAX),
        opt_int("--max-num-seqs", "N", "the largest number of sequences one step may carry",
                &Config::max_seqs, 1, 1 << 20),
        opt_int_z("--max-model-len", "N", "context bound; 0 takes the model's training context",
                &Config::max_ctx, 0, INT64_MAX, "0 (the model's training context)"),
        opt_custom("--rope-scaling", "SPEC",
                "yarn:FACTOR[:ORIG]: static YaRN over the container's own rotary\n"
                "keys, no reconvert (docs/YARN.md); none: off",
                [](const char*, const char* v, Config* c, ParseCtx*) {
                    RopeSpec rs;
                    if (!rope_spec_parse(v, &rs) || rs.kind == RopeSpec::Keep) {
                        RAD_ERR("--rope-scaling takes yarn:FACTOR (above 1) with an optional :ORIG trained "
                                "length, or none -- got '%s'", v);
                        return false;
                    }
                    c->rope_scaling = v; return true;
                },
                [](const Config& c) { return or_none(c.rope_scaling, "the checkpoint's own"); }),

        opt_int_z("--gpu-memory-mib", "N",
                "VRAM claimed on every card; the rest is left unclaimed.\n"
                "Not with --gpu-headroom-mib", &Config::gpu_memory_mib, 1, INT64_MAX / ((int64_t)1 << 20), "0 (use --gpu-headroom-mib)"),
        /* --gpu-headroom is accepted as an alias of --gpu-headroom-mib. */
        opt_int("--gpu-headroom-mib", "N",
                "VRAM left unclaimed on every card (default 96).\n"
                "Not with --gpu-memory-mib", &Config::gpu_headroom_mib, 0, INT64_MAX / ((int64_t)1 << 20), nullptr, "--gpu-headroom"),
        opt_custom("--kv-cache-dtype", "T",
                "bf16 (default) | i8 | i6r | i4r | fp8 -- i8 halves what a\n"
                "token of context costs: K and V as int8 with one scale each per\n"
                "token and head. i6r/i4r: the rotated caches at 6/4-bit codes,\n"
                "3/4 and half of i8's bytes, where a plugin serves them. fp8\n"
                "(E4M3): GLM-5.3's latent cache; DeepSeek-V4.1's compressed\n"
                "latent and index keys, exact (the bf16 cache's bits)",
                parse_kv_cache_dtype, [](const Config& c) { return c.kv_cache_dtype; }),
        opt_str_enum("--state-cache-dtype", "T",
                "f32 (default) | f16 -- the recurrent state cache (delta net):\n"
                "f16 halves the state pool, its checkpoints and its traffic,\n"
                "and is lossy; the qwen35 plugins serve it",
                &Config::state_cache_dtype, { "f32", "f16" }, "f32 or f16"),
        ConfigOpt{ "--kv-streaming", "V",
                "off (default) | on | N -- stream the sparse attention group's KV from\n"
                "                                    host memory (alias --kv-resident). When on (or given N),\n"
                "                                    sizes the VRAM ring automatically to the largest of 48K\n"
                "                                    (49152), the free one-layer prefill stage ceiling, one\n"
                "                                    decode step's selection, and N. A ring that covers the\n"
                "                                    context (sequences x --max-model-len) streams nothing",
                [](const char* f, const char* v, Config* c, ParseCtx*) {
                    if (!std::strcmp(v, "off") || !std::strcmp(v, "false")) {
                        c->kv_resident = 0;
                        return true;
                    }
                    if (!std::strcmp(v, "on") || !std::strcmp(v, "true")) {
                        c->kv_resident = kStreamFloorTokens;
                        return true;
                    }
                    int64_t x = 0;
                    if (!parse_int(f, v, 0, INT64_MAX, &x)) return false;
                    c->kv_resident = x;
                    return true;
                },
                [](const Config& c) {
                    return c.kv_resident <= 0 ? std::string("off") : num_s(c.kv_resident);
                },
                "--kv-resident" },
        opt_int_z("--kv-host-tokens", "N",
                "with --kv-resident: the tokens all sequences together keep in\n"
                "                                    the streamed group's host mirror (0, the default, is\n"
                "                                    --max-num-seqs x --max-model-len). At least --max-model-len\n"
                "                                    plus one step; a full mirror evicts the prefix cache, then\n"
                "                                    preempts",
                &Config::kv_host_tokens, 0, INT64_MAX, "0 (--max-num-seqs x --max-model-len)"),
        opt_custom("--host-pool-mib", "N",
                "pinned host tier for weights, in all: the ranks of a model\n"
                "                                    pin equal shares of it (N / --tp each)",
                [](const char* f, const char* v, Config* c, ParseCtx* ctx) {
                    if (!parse_int(f, v, 0, INT64_MAX / ((int64_t)1 << 20), &c->host_pool_mib)) return false;
                    ctx->pool_all = true; return true;
                },
                [](const Config& c) { return num_s(c.host_pool_mib * std::max(c.tp, 1)); }),
        opt_int("--host-headroom-mib", "N",
                "host RAM to leave free for the system when radiance\n"
                "                                    pins its host memory at startup (default 4096)",
                &Config::host_headroom_mib, 0, INT64_MAX / ((int64_t)1 << 20)),
        opt_custom("--embedding-placement", "WHERE",
                "ram (default) | vram: where the token embedding lives. ram\n"
                "                                    pins it in host memory beside --host-pool-mib, read over the\n"
                "                                    link in place; by default a model whose output head reads the\n"
                "                                    table, or a host without the memory, keeps it on the card",
                parse_embedding_placement,
                [](const Config& c) { return std::string(table_placement_name(c.embedding_placement)); }),
        opt_custom("--vision-tower-placement", "WHERE",
                "vram (default) | ram | disk: where the encoder towers live\n"
                "                                    (the vision tower; the audio encoder too). ram pins them in\n"
                "                                    host memory beside --host-pool-mib, read over the link once\n"
                "                                    an image, and gives their VRAM to the KV cache. disk keeps\n"
                "                                    them in the container and reads them into host memory for\n"
                "                                    each encode, then releases it: no VRAM and no host memory\n"
                "                                    between images, at the cost of the read on the first one",
                [](const char*, const char* v, Config* c, ParseCtx*) {
                    TablePlacement p;
                    if (!parse_table_placement(v, &p) ||
                        (p != TablePlacement::Ram && p != TablePlacement::Vram && p != TablePlacement::Disk)) {
                        RAD_ERR("--vision-tower-placement takes vram, ram or disk, not '%s'", v); return false;
                    }
                    c->tower_placement = p; return true;
                },
                [](const Config& c) { return std::string(table_placement_name(c.tower_placement)); }),
        opt_custom("--ngram-placement", "WHERE",
                "auto (default) | vram | ram | disk: where an n-gram\n"
                "                                    embedding table lives (Qwen3.8-Flash-Next: 47.7 GiB).\n"
                "                                    vram puts all of it on every card; ram copies it into\n"
                "                                    host memory at load, pinned for the cards to read\n"
                "                                    (locked, where only a host kernel reads it); disk reads\n"
                "                                    its rows from the container on the host. auto takes the\n"
                "                                    first of the three that holds it. ram=DIR makes the\n"
                "                                    pinned copy a file in DIR (a tmpfs) mapped shared, so\n"
                "                                    two engines on separate cards hold one table: the\n"
                "                                    first fills it, the last to exit deletes it",
                parse_ngram_placement,
                [](const Config& c) {
                    std::string v = table_placement_name(c.ngram_placement);
                    const std::string& dir = c.ngram_share_dir.empty() ? c.ngram_disk_dir : c.ngram_share_dir;
                    return dir.empty() ? v : v + "=" + dir;
                }),
        opt_flag("--weights-disk-tier",
                "read weights that fit neither VRAM nor the host pool from the\n"
                "                                    container on disk (O_DIRECT) -- the file tier, units on\n"
                "                                    Tier::SSD; a routed expert is read a layer at\n"
                "                                    a time, so a step is paced by the drive",
                &Config::weights_disk_tier),
        opt_int_z("--prefix-cache-mib", "N",
                "copy finished conversations' KV to host memory, up to N MiB,\n"
                "                                    so their VRAM can go to experts and a return restores\n"
                "                                    instead of re-prefilling. A full tier drops its least\n"
                "                                    recently used entries. 0 is off. Off while a KV group\n"
                "                                    streams (--kv-resident)",
                &Config::prefix_cache_mib, 0, INT32_MAX, "0 (off)"),
        opt_int_s("--prefix-cache-ttl", "S",
                "seconds a cached conversation no request uses is kept, in VRAM\n"
                "                                    or host memory (default 3600). 0 keeps it until the memory\n"
                "                                    is wanted",
                &Config::prefix_cache_ttl, 0, INT32_MAX, "0 (never)"),
        opt_bool("--prefix-cache-ttl-stop", "BOOL",
                "true: when the last cached conversation would expire under\n"
                "                                    --prefix-cache-ttl, unload the idle model gracefully\n"
                "                                    (drain and write --prefix-cache-save); older expired\n"
                "                                    conversations still discard as usual. The next request\n"
                "                                    loads it again. Needs --prefix-cache-save and a\n"
                "                                    --prefix-cache-ttl above 0",
                &Config::prefix_cache_ttl_stop, "true", "false"),
        opt_str("--prefix-cache-save", "FILE",
                "keep the prefix cache across a graceful restart: on SIGTERM\n"
                "                                    or an unload, write the host tier and the checkpoint slots\n"
                "                                    to FILE; at start, load it if the model, build and KV\n"
                "                                    layout match, then delete it. Nothing is written while\n"
                "                                    serving. Needs --prefix-cache-mib",
                &Config::prefix_cache_save, "off"),
        opt_str("--prefill-model", "NAME",
                "disaggregated prefill: prompts of this model are computed by\n"
                "                                    the model NAME (the same container on other cards) and\n"
                "                                    generated from here, so a long prompt never holds up\n"
                "                                    the sequences decoding. Needs --prefix-cache-mib here\n"
                "                                    and there, and --handoff-pool-mib there",
                &Config::prefill_model, "(none)"),
        opt_int_z("--handoff-pool-mib", "N",
                "disaggregated prefill, the prefill end: N MiB of pinned host\n"
                "                                    memory for computed prompts on their way to the model\n"
                "                                    that generates from them. 0 is off",
                &Config::handoff_pool_mib, 0, INT32_MAX, "0 (off)"),
        opt_int_z("--handoff-p2p-mib", "N",
                "disaggregated prefill, the decode end: N MiB per decode card\n"
                "                                    of VRAM staging for direct GPU-to-GPU P2P KV handoff\n"
                "                                    (posted writes from prefill into decode VRAM). 0 is off",
                &Config::handoff_p2p_mib, 0, INT32_MAX, "0 (off)"),
        opt_int("--handoff-min-tokens", "N",
                "disaggregated prefill: the shortest prefix handed over\n"
                "                                    (default 1024); a shorter prompt is computed where it\n"
                "                                    is generated",
                &Config::handoff_min_tokens, 1, INT32_MAX),
        opt_flag("--handoff-mixed-quant",
                "disaggregated quantization: allow --prefill-model to serve\n"
                "                                    a different container of the same architecture, vocabulary\n"
                "                                    and KV/state layout (default off)",
                &Config::handoff_mixed_quant),

        opt_custom("--lora", "ADAPTER",
                "NAME=PATH: serve a LoRA adapter beside the base model\n"
                "                                    (repeatable). A text model takes a PEFT directory and\n"
                "                                    serves it as model NAME; an image or video generator takes\n"
                "                                    a .safetensors file (kohya, ComfyUI, PEFT, LyCORIS) that\n"
                "                                    a request names in `loras`. The base stays as it is",
                [](const char*, const char* v, Config* c, ParseCtx*) {
                    const char* eq = std::strchr(v, '=');
                    if (!eq || eq == v || !eq[1]) { RAD_ERR("--lora wants NAME=PATH, got '%s'", v); return false; }
                    c->lora.adapters.emplace_back(std::string(v, eq), std::string(eq + 1)); return true;
                },
                [](const Config& c) {
                    std::string o;
                    for (const auto& [n, p] : c.lora.adapters) o += (o.empty() ? "" : ", ") + n + "=" + p;
                    return o.empty() ? std::string("none") : o;
                }),
        opt_custom("--lora-dir", "DIR",
                "image and video generators: a request may name any\n"
                "                                    NAME.safetensors under DIR in `loras`, opened when first\n"
                "                                    asked for",
                [](const char*, const char* v, Config* c, ParseCtx*) { c->lora.dir = v; return true; },
                [](const Config& c) { return or_none(c.lora.dir, "none"); }),
        opt_custom("--max-loras", "N",
                "adapter slots resident at once (default: the number of\n"
                "                                    --lora, 2 with --lora-dir alone). A text model's slot holds\n"
                "                                    one adapter, a generator's one request's combination",
                [](const char* f, const char* v, Config* c, ParseCtx*) {
                    int64_t n = 0; if (!parse_int(f, v, 0, 64, &n)) return false; c->lora.max_loras = (int)n; return true;
                },
                [](const Config& c) { return c.lora.enabled() ? num_s(c.lora.slots()) : std::string("0 (off)"); }),
        opt_custom("--max-lora-rank", "R",
                "the rank each slot is sized for (default 16 for a text\n"
                "                                    model, 64 for a generator); a text model's larger adapter is\n"
                "                                    refused, a generator's larger combination truncated",
                [](const char* f, const char* v, Config* c, ParseCtx*) {
                    int64_t n = 0; if (!parse_int(f, v, 1, 512, &n)) return false; c->lora.max_rank = (int)n; return true;
                },
                [](const Config& c) {
                    return c.lora.max_rank > 0 ? num_s(c.lora.max_rank) : std::string("auto (16 text, 64 generator)");
                }),
        opt_custom("--lora-merge", "MODE",
                "image and video generators: off | on | auto. on adds each\n"
                "                                    request's combination into the bf16 base weights before\n"
                "                                    its passes (exact at any rank, no per-step cost; requests\n"
                "                                    with another combination wait for the swap); auto merges\n"
                "                                    only what the slots would truncate (default off)",
                [](const char*, const char* v, Config* c, ParseCtx*) {
                    const std::string m = v;
                    if (m == "off") c->lora.merge = LoraConfig::kMergeOff;
                    else if (m == "on") c->lora.merge = LoraConfig::kMergeOn;
                    else if (m == "auto") c->lora.merge = LoraConfig::kMergeAuto;
                    else { RAD_ERR("--lora-merge wants off, on or auto, got '%s'", v); return false; }
                    return true;
                },
                [](const Config& c) {
                    return std::string(c.lora.merge == LoraConfig::kMergeOn ? "on" :
                                       c.lora.merge == LoraConfig::kMergeAuto ? "auto" : "off");
                }),
        opt_custom("--edit-lora", "ADAPTER",
                "image generators: NAME or NAME:SCALE, an adapter from\n"
                "                                    --lora or --lora-dir that every /v1/images/edits request\n"
                "                                    runs with; an edit that names adapters of its own is\n"
                "                                    refused. Generations are unchanged",
                [](const char*, const char* v, Config* c, ParseCtx*) {
                    if (server::split_lora(v, &c->lora.edit, &c->lora.edit_scale)) return true;
                    RAD_ERR("--edit-lora wants NAME or NAME:SCALE, got '%s'", v);
                    return false;
                },
                [](const Config& c) {
                    return c.lora.edit.empty() ? std::string("none")
                                               : c.lora.edit + ":" + fnum(c.lora.edit_scale);
                }),
        opt_custom("--lora-target-modules", "LIST",
                "comma-separated HF module leaf names adapters may\n"
                "                                    target (q_proj,k_proj,...). Default: what the --lora\n"
                "                                    adapters target. Needed with --max-loras and no --lora",
                parse_lora_targets,
                [](const Config& c) { return joined_vec(c.lora.targets, c.lora.enabled() ? "the adapters' own" : "-"); }),

        opt_custom("--placement", "MODE", "all_vram | layer_offload | expert_tiered | auto",
                [](const char*, const char* v, Config* c, ParseCtx*) {
                    Strategy st;
                    if (strategy_parse(v, &st) < 0) {
                        RAD_ERR("--placement takes all_vram, layer_offload, expert_tiered or auto, not '%s'", v);
                        return false;
                    }
                    c->placement = v; return true;
                },
                [](const Config& c) { return c.placement; }),
        opt_str_enum("--control-vector", "MODE",
                "off | on | disabled: load the control-vector file found\n"
                "                                    for this model and start requests off (off) or on (on).\n"
                "                                    disabled -- the default, also with no flag at all -- loads\n"
                "                                    nothing: no projection op is declared, and a request that\n"
                "                                    asks for the vector is refused",
                &Config::control_vector, { "off", "on", "disabled" },
                "off, on or disabled", &Config::control_vector_given),
        opt_str("--control-vector-file", "PATH",
                "load a model's control vector at this exact file, instead\n"
                "                                    of the one discovery finds for the container (sidecar, model dir,\n"
                "                                    $RADIANCE_HOME/vectors). An empty value reverts to auto-discovery.\n"
                "                                    A file that does not load is refused at startup",
                &Config::control_vector_file, "discovery"),
        opt_int_z("--control-vector-slots", "N",
                "hold N control vectors (1..64; 0, the default: one, found\n"
                "                                    at startup), uploaded, re-tuned and deleted while serving\n"
                "                                    (/admin/control-vectors); a request's `control_vector` names\n"
                "                                    one. A file found at startup fills the slot `default`.\n"
                "                                    Implies --control-vector off. Uploads are not kept across\n"
                "                                    a restart or an unload",
                &Config::control_vector_slots, 0, kCvecMaxSlots, "0 (one vector, found at startup)"),
        opt_custom("--control-vector-variant", "NAME",
                "list MODEL:NAME, a name of this model whose\n"
                "                                    requests run with the control vector on; the model's\n"
                "                                    own name keeps --control-vector's default. Needs\n"
                "                                    --control-vector off or on",
                [](const char*, const char* v, Config* c, ParseCtx*) {
                    if (!fleet::valid_name(v)) {
                        RAD_ERR("--control-vector-variant takes a name with no ':' or whitespace -- got '%s'", v);
                        return false;
                    }
                    c->control_vector_variant = v; return true;
                },
                [](const Config& c) { return or_none(c.control_vector_variant, "none: no variant listed"); }),
        opt_flag("--deterministic",
                "pin placement to the plan the loader made, so the resident\n"
                "                                    set cannot change under the heat engine. The sampler is\n"
                "                                    already order-independent and needs no pinning; note that\n"
                "                                    this does NOT make the engine bit-reproducible across\n"
                "                                    batch positions -- see spec §19", &Config::deterministic),
        opt_flag("--copyless-residents",
                "keep a host copy of every movable expert for life (seeded\n"
                "                                    at load), so a demotion is a copyless drop with no device-\n"
                "                                    to-host traffic. The host pool must hold the whole expert\n"
                "                                    plane. Off by default (classic overflow pool)", &Config::copyless_residents),
        opt_int("--checkpoint-interval", "N", "linear-attention state checkpoint interval, in tokens",
                &Config::checkpoint_interval, 0, INT64_MAX),
        opt_int("--prefill-span", "N",
                "checkpoint intervals one step may carry of a prefill alone\n"
                "                                    in its step, from the prompt's second interval on (default\n"
                "                                    1); needs --max-num-batched-tokens of N intervals. Prompts\n"
                "                                    prefilling side by side with nothing decoding take such\n"
                "                                    steps one at a time, the fewest tokens left first. Every\n"
                "                                    other step is planned at the budget less the extra\n"
                "                                    intervals, and the checkpoints inside a span are not\n"
                "                                    written", &Config::prefill_span, 1, INT32_MAX),
        opt_bool("--prefill-span-pass", "MODE",
                "step (default) | piece -- the routed (MoE) block's pass of a\n"
                "                                    spanned step: a pass an interval, or one pass over the\n"
                "                                    whole step where the model runs such a step serially\n"
                "                                    (Flash-Next at one or two ranks). Each expert's weight is\n"
                "                                    then read once for all the step's rows; the arena grows by\n"
                "                                    the expert planes' extra rows and the output differs from\n"
                "                                    piece passes at tie level. Needs --prefill-span above 1",
                &Config::prefill_span_step, "step", "piece", "piece or step"),
        opt_bool("--prefill-tail-snapshot", "MODE",
                "on (default): a prompt's last chunk ends where the\n"
                "                                    next turn's linear-state snapshot goes (prefix resume\n"
                "                                    nearest), leaving its last tokens a step of their own (a\n"
                "                                    lone spanned prefill on a model that snapshots inside a step\n"
                "                                    takes it inside the chunk, no step more); off: the last chunk\n"
                "                                    runs to the prompt's end, one step fewer, and a next turn\n"
                "                                    resumes up to an interval earlier",
                &Config::prefill_tail_snapshot, "on", "off"),
        opt_flag("--prefill-tail-64",
                 "leave 64 to 79 trailing tokens after a linear checkpoint\n"
                 "                                    on 16-token nearest-resume grids. May add one prefill\n"
                 "                                    step. Needs --prefix-resume nearest and a\n"
                 "                                    --checkpoint-interval of at least 8192. Off by default",
                 &Config::prefill_tail_64),
        opt_bool("--prefill-span-first", "MODE",
                "on (default) | off -- whether a lone prefill may span from\n"
                "                                    its first token; on: the first interval rides the span (its\n"
                "                                    rows read QSA's selection, the same keys as the dense pass\n"
                "                                    below the exactness bound, summed in another order)",
                &Config::prefill_span_first, "on", "off"),
        opt_auto("--prefill-span-min", "N",
                "the shortest prompt, in tokens, a prefill spans for: auto\n"
                "                                    (default) is 8 intervals where routed experts are read from\n"
                "                                    host memory and 0 elsewhere; 0 spans every lone prefill",
                &Config::prefill_span_min, 0, INT64_MAX),
        /* A total, not per sequence: the snapshot store is one pool of N slots
         * (KVManager::set_checkpoint_store). */
        opt_custom("--checkpoint-slots", "N",
                "linear-state or sliding-window snapshots the server holds in\n"
                "                                    total, in pinned host memory. Default `auto`: what\n"
                "                                    --checkpoint-policy keeps for a --max-model-len session, plus\n"
                "                                    one, for each of --max-num-seqs, within an eighth of host\n"
                "                                    memory. N fixes the total; 0 keeps none",
                [](const char* f, const char* v, Config* c, ParseCtx*) {
                    if (!std::strcmp(v, "auto")) { c->checkpoint_slots = -1; return true; }
                    if (!*v || std::strspn(v, "0123456789") != std::strlen(v)) {
                        RAD_ERR("--checkpoint-slots takes auto or a whole number, not '%s'", v); return false;
                    }
                    return parse_int(f, v, 0, INT64_MAX, &c->checkpoint_slots);
                },
                [](const Config& c) { return c.checkpoint_slots < 0 ? std::string("auto") : num_s(c.checkpoint_slots); }),
        opt_custom("--checkpoint-dtype", "T",
                "f32 (default) | bf16 | f16 -- the precision a snapshot\n"
                "                                    stores an f32 recurrent state in. bf16 and f16 about\n"
                "                                    halve a slot, so the same memory holds about twice the\n"
                "                                    snapshots; a resume then rounds the state once. The live\n"
                "                                    state is not narrowed",
                [](const char*, const char* v, Config* c, ParseCtx*) {
                    if (std::strcmp(v, "f32") && std::strcmp(v, "bf16") && std::strcmp(v, "f16")) {
                        RAD_ERR("--checkpoint-dtype takes f32, bf16 or f16, not '%s'", v);
                        return false;
                    }
                    c->checkpoint_dtype = v;
                    return true;
                },
                [](const Config& c) { return c.checkpoint_dtype; }),
        opt_flag("--no-prefix-cache", "disable prefix caching", &Config::prefix_cache, false,
                [](const Config& c) { return std::string(c.prefix_cache ? "not given: prefix caching on" : "prefix caching off"); }),
        opt_flag("--checkpoint-draft-window",
                "keep a block drafter's own sliding-window KV in the checkpoint\n"
                "                                    slots of a model with linear state (no effect elsewhere), so\n"
                "                                    a prefix hit restores it rather than re-prefilling for it.\n"
                "                                    One drafter window more pinned host memory per slot (fewer\n"
                "                                    auto slots). Needs the prefix cache",
                &Config::checkpoint_draft_window),
        opt_bool("--prefix-resume", "MODE",
                "where a prefix hit resumes: exact (default) only where\n"
                "                                    an idle server's cold prefill of the prompt starts a\n"
                "                                    chunk, so the hit answers bit-identically to a cold run;\n"
                "                                    nearest at the deepest snapshot, up to a chunk less to\n"
                "                                    re-prefill",
                &Config::prefix_exact, "exact", "nearest"),
        opt_bool("--reply-snapshot", "MODE",
                "off (default) | on -- on a model with sliding-window attention, also\n"
                "                                    snapshot the window where a reply ends, so a next turn that\n"
                "                                    carries the reply resumes there instead of computing the\n"
                "                                    reply again. Needs --prefix-resume nearest; one GPU",
                &Config::reply_snapshot, "on", "off", "off or on"),
        opt_str_enum("--checkpoint-policy", "NAME",
                "which snapshots a session retains: geometric-backoff (default), tip-only, keep-all",
                &Config::checkpoint_policy, { "geometric-backoff", "tip-only", "keep-all" },
                "geometric-backoff, tip-only or keep-all"),

        opt_auto("--num-speculative-tokens", "N",
                "speculative window; 0 disables. Default `auto`: the drafter's\n"
                "                                    own operating point, which the plugin states. A container\n"
                "                                    with no draft head is unaffected -- auto resolves to 0.",
                &Config::n_spec, 0, INT32_MAX),
        opt_int_z("--spec-ngram", "K",
                "speculate by prompt lookup alone: up to K drafts a step\n"
                "                                    copied from what followed the latest earlier occurrence of\n"
                "                                    the sequence's last n tokens (no weights, no draft pass).\n"
                "                                    Sets the window to K; a draft head the container carries is\n"
                "                                    not loaded. A proposal is verified only when its record\n"
                "                                    says it pays at the measured step cost. 0 (default) off",
                &Config::spec_ngram, 0, 64, "0 (off)"),
        opt_int("--spec-ngram-min", "N", "shortest pattern prompt lookup matches (default 2)",
                &Config::spec_ngram_min, 1, 15),
        opt_int("--spec-ngram-max", "N", "longest pattern prompt lookup matches, tried first\n(default 4, at most 15)",
                &Config::spec_ngram_max, 1, 15),
        opt_int_z("--spec-ngram-cost", "PCT",
                "what each draft row adds to a step, in percent of a plain step, for\n"
                "                                    the rule that verifies a lookup proposal only when it pays.\n"
                "                                    0 (default) measures it online, so which steps carry drafts\n"
                "                                    follows the clock; where a kernel rounds a row differently at\n"
                "                                    another row count, a greedy near-tie then does too. Given,\n"
                "                                    no step is timed. --deterministic without it uses 6",
                &Config::spec_ngram_cost, 0, 400, "0 (measured)"),
        opt_custom("--draft-window", "MODE", kDraftWindowHelp.c_str(),
                [](const char*, const char* v, Config* c, ParseCtx*) {
                    if      (!std::strcmp(v, "fixed"))    c->draft_window = DraftWindow::Fixed;
                    else if (!std::strcmp(v, "adaptive")) c->draft_window = DraftWindow::Adaptive;
                    else { RAD_ERR("--draft-window takes fixed or adaptive, not '%s'", v); return false; }
                    return true;
                },
                [](const Config& c) { return std::string(draft_window_name(c.draft_window)); }),
        opt_auto("--draft-short-from", "N",
                "a block drafter that also serves a shorter block runs it\n"
                "from N decoding sequences on (0 never): the long block pays\n"
                "at one sequence, the short one at many. auto (the default):\n"
                "never for a chain, from 2 for a tree drafter",
                &Config::draft_short_from, 0, INT32_MAX, "0 (never)"),
        opt_int_z("--draft-max-lanes", "K",
                "a block drafter drafts only while at most K sequences decode;\n"
                "above K the scheduler runs the plain target step for all of\n"
                "them (the drafter's context pass still runs, so drafting\n"
                "resumes at once when load falls back to K). Steps gated off\n"
                "are counted in radiance:draft_gated_steps_total. 0 (default)\n"
                "never gates", &Config::draft_max_lanes, 0, INT32_MAX, "0 (no gating)"),
        opt_bool("--draft-depth0", "MODE",
                "off (default) | on -- under --draft-window adaptive the window\n"
                "may also choose depth 0: no query pass and no verify row, the\n"
                "plain step (a block drafter's context pass still runs), where\n"
                "the measured plain step emits more tokens a millisecond than\n"
                "the drafting depth. The output is the same",
                &Config::draft_depth0, "on", "off", "off or on"),
        opt_int("--draft-probe", "N",
                "with --draft-depth0 on, a step at the drafting depth every N\n"
                "cycles at depth 0 keeps its estimate measured (default 16,\n"
                "2 to 4096)", &Config::draft_probe, 2, 4096),
        opt_int("--draft-probe-backoff", "N",
                "with --draft-depth0 on, each probe that leaves depth 0 in place\n"
                "doubles the probe interval, up to N doublings; a move starts it\n"
                "over. 0 (default) keeps the interval, at most 8", &Config::draft_probe_backoff, 0, 8),
        opt_bool("--draft-hybrid", "MODE",
                "on (default) | off -- beside a chain draft head (serial or\n"
                "block, not a tree), a sequence whose prompt lookup matches at\n"
                "least --draft-hybrid-match tokens back verifies the lookup's\n"
                "proposal instead of the head's, and its next step is planned\n"
                "after the commit. The output is the same",
                &Config::draft_hybrid, "on", "off", "on or off"),
        opt_int("--draft-hybrid-match", "N",
                "the lookup match --draft-hybrid needs, in tokens (default 8,\n1 to 256)",
                &Config::draft_hybrid_match, 1, 256),
        opt_bool("--dspark-walk", "MODE",
                "off (default) | on -- DeepSeek-V4.1's DSpark drafter walks its\n"
                "Markov tables over the whole vocabulary, as the reference\n"
                "implementation does, instead of re-ranking the draft head's top\n"
                "candidates. The trunk verifies, so the output is the same",
                &Config::dspark_walk, "on", "off", "off or on"),
        opt_custom("--draft-min-accept", "X",
                "a block drafter stops drafting for a sequence whose smoothed\n"
                "tokens per verify step (1 + accepted drafts) falls below X,\n"
                "and resumes above X + 0.4. A plain step gives 1 token, so X\n"
                "is a value above 1 at which a draft step pays for its extra\n"
                "cost; that depends on the model and the load, so measure it.\n"
                "While stopped, one block is proposed after 128 generated\n"
                "tokens (doubling after each failed try, up to 1024) to\n"
                "measure again; the context pass keeps running. Counted in\n"
                "radiance:draft_acc_gated_steps_total. 0 (default) never gates",
                parse_draft_min_accept,
                [](const Config& c) { return c.draft_min_accept > 0 ? fnum(c.draft_min_accept) : std::string("0 (no gating)"); }),
        opt_bool("--draft-coupling", "MODE",
                "off (default) | on -- a linear MTP drafter or DFlash2's walk\n"
                "                                    samples each proposal from its own shortlist and the sampler\n"
                "                                    couples the target's draw to it: more accepted drafts on sampled\n"
                "                                    requests, the same output law, other tokens than off for a fixed\n"
                "                                    seed",
                &Config::draft_coupling, "on", "off", "off or on"),
        opt_custom("--draft-verify", "MODE",
                "token (default, alias rowwise) | block | traversal -- how a coupled draft chain is\n"
                "                                    verified: token decides each row on its own (maximal coupling);\n"
                "                                    block decides the whole chain at once (Block Verification, arXiv\n"
                "                                    2403.10444; switches --draft-coupling on); traversal decides a\n"
                "                                    root-to-leaf path bottom-up (Traversal Verification, arXiv\n"
                "                                    2505.12398; switches --draft-coupling on). The same output law in\n"
                "                                    every mode, more drafts accepted per step in block and traversal",
                parse_draft_verify,
                [](const Config& c) { return std::string(c.draft_verify_block ? "block" : c.draft_verify_traversal ? "traversal" : "token"); }),
        opt_bool("--draft-depth", "MODE",
                "fixed (default) | adaptive -- a coupled serial chain stops within\n"
                "                                    the step once the product of the head's probabilities along it falls\n"
                "                                    below --draft-depth-stop, and the next verify carries only the drafts\n"
                "                                    made (1 .. --draft-depth-max). Same output law (the rule reads the\n"
                "                                    draft's own laws only); switches --draft-coupling and traversal\n"
                "                                    verification on (an explicit coupling off is refused; an explicit\n"
                "                                    --draft-verify token|block wins) and needs --draft-window fixed (both choose the\n"
                "                                    depth, so they are not served together)",
                &Config::draft_depth_adaptive, "adaptive", "fixed", "fixed or adaptive"),
        opt_int_z("--draft-depth-max", "N", "--draft-depth adaptive: the deepest chain (default 0 =\nnum-speculative-tokens)",
                &Config::draft_depth_max, 0, 16, "auto"),
        opt_int("--draft-depth-min", "N", "--draft-depth adaptive: rounds that always run (default 1)",
                &Config::draft_depth_min, 1, 16),
        opt_prob("--draft-depth-stop", "P",
                "--draft-depth adaptive: the chain goes on while its confidence\nis at least P (default 0.85)",
                &Config::draft_depth_stop, "a probability"),
        opt_int("--draft-depth-lag", "K",
                "--draft-depth adaptive: rounds the decision trails the chain,\n"
                "0 or 1 (default 1: the host decides while the next round runs)", &Config::draft_depth_lag, 0, 1),
        opt_bin("--draft-depth-stat", "S",
                "--draft-depth adaptive: top (default, each round's largest\n"
                "probability) | path (the probability of the token it drew)", &Config::draft_depth_stat, "top", "path"),
        opt_int_z("--draft-depth-lawless", "N",
                "--draft-depth adaptive on a coupled block drafter: drafts verified\n"
                "for a row with no law (default 0 = off, verify all drafts)",
                &Config::draft_depth_lawless, 0, RAD_MTP_COUPLE_MAX_ROUNDS, "off"),
        opt_bool("--draft-depth-load", "MODE",
                "off (default) | on -- --draft-depth adaptive with several sequences\n"
                "                                    in a step: draft round j only for the rows whose expected accepted\n"
                "                                    drafts pay their verify\n"
                "                                    rows, the kernel tile they open and the round, at the measured\n"
                "                                    throughput; fewer sequences than --draft-depth-load-from keep the\n"
                "                                    stop rule. Same output law",
                &Config::draft_depth_load, "on", "off", "off or on"),
        opt_int("--draft-depth-load-from", "N",
                "--draft-depth-load: the fewest drafting sequences of a step the\nload-aware rule decides (default 5)",
                &Config::draft_depth_load_from, 1, 64),
        opt_int("--draft-depth-load-min", "N",
                "--draft-depth-load: rounds a load-aware step always runs (default 2)",
                &Config::draft_depth_load_min, 1, 16),
        opt_bool("--draft-depth-load-late", "MODE",
                "on (default) | off -- --draft-depth-load: choose each row's verified\n"
                "drafts again when the next verify is issued, from the laws read by then",
                &Config::draft_depth_load_late, "on", "off", "off or on"),
        opt_bool("--draft-depth-load-calib", "MODE",
                "--draft-depth-load: online (default; acceptance by confidence,\n"
                "                                    throughput and row/round/tile prices follow the running server) |\n"
                "                                    static (the built-in or given tables only)",
                &Config::draft_depth_load_online, "online", "static"),
        opt_load_list("--draft-depth-load-tok-ms",
                "--draft-depth-load: tokens a millisecond by drafting sequences\n"
                "1..8, comma-separated (a short list repeats its last; default built in)", &Config::draft_depth_load_tok_ms),
        opt_load_list("--draft-depth-load-row-ms",
                "--draft-depth-load: a verify row's milliseconds, by drafting\nsequences 1..8", &Config::draft_depth_load_row_ms),
        opt_load_list("--draft-depth-load-round-ms",
                "--draft-depth-load: a draft round's milliseconds, by drafting\nsequences 1..8", &Config::draft_depth_load_round_ms),
        opt_load_list("--draft-depth-load-jump-ms",
                "--draft-depth-load: what a verify of more than 16, 32, 48, 64\nrows costs on top, in milliseconds (four numbers)",
                &Config::draft_depth_load_jump_ms, /*jump=*/true),
        opt_bool("--draft-suffix", "MODE",
                "off (default) | on -- SuffixDecoding as a step selector on a serial head's chain: when the\n"
                "sequence's last --draft-suffix-min-match tokens occurred earlier in\n"
                "its own prompt ++ output, a host-built step verifies the earlier\n"
                "continuation (a chain, up to --draft-suffix-max rows) instead of the\n"
                "head's draft. Lossless; works beside the fixed chain, --draft-verify\n"
                "traversal and --draft-depth adaptive, not --draft-verify block",
                &Config::draft_suffix, "on", "off", "off or on"),
        opt_int("--draft-suffix-min-match", "L", "shortest suffix match that selects a suffix step (default 6)",
                &Config::draft_suffix_min_match, 1, 12),
        opt_int("--draft-suffix-max", "N",
                "most rows of a suffix step (default 7; the verify window becomes\n"
                "max(--num-speculative-tokens, N), the head still drafts its own)",
                &Config::draft_suffix_max, 1, 32),
        opt_prob("--draft-suffix-min-score", "D",
                "cut the suffix chain where its path score (the product of the\n"
                "follower frequencies along it, SuffixDecoding's D) falls under D\n(default 0.3)",
                &Config::draft_suffix_min_score, "a number"),
        opt_custom("--draft-model", "PATH", "NOT IMPLEMENTED -- merge the drafter at convert time",
                [](const char*, const char*, Config*, ParseCtx*) {
                    RAD_ERR("--draft-model is not implemented. This engine loads its drafter from the "
                            "model container, not from a second one: merge it at conversion time with "
                            "`rad-convert --draft-model DIR` and pass the container to --model. "
                            "An MTP head that ships inside the target checkpoint needs neither flag.");
                    return false;
                },
                [](const Config&) { return std::string("not implemented (the container's own drafter)"); }),

        opt_str("--host", "ADDR", "listen address", &Config::host),
        opt_int("--port", "N", "listen port", &Config::port, 0, 65535),
        opt_custom("--api-key", "KEY",
                "require `Authorization: Bearer KEY` or `X-Api-Key: KEY` on every request but /health,\n"
                "                                    /v1/health, /ping and the dashboard page",
                [](const char*, const char* v, Config* c, ParseCtx*) {
                    if (!*v) { RAD_ERR("--api-key takes a non-empty key; an empty value guards nothing"); return false; }
                    c->api_key = v; return true;
                },
                [](const Config& c) { return std::string(c.api_key.empty() ? "not set" : "set"); }),
        opt_custom("--api-key-env", "NAME",
                "read the API key from the named environment variable; keeps it off the\n"
                "                                    command line, where every process on the machine can read it",
                parse_api_key_env, [](const Config& c) { return or_none(c.api_key_env, "not used"); }),
        opt_custom("--allow-host", "NAME",
                "a Host name the keyless loopback-only routes (/diagnostics,\n"
                "                                    /admin/control-vector, the LoRA and session admin) accept besides\n"
                "                                    localhost; repeatable",
                [](const char*, const char* v, Config* c, ParseCtx*) {
                    if (!*v) { RAD_ERR("--allow-host takes a non-empty name"); return false; }
                    c->allow_hosts.emplace_back(v); return true;
                },
                [](const Config& c) { return joined_vec(c.allow_hosts, "the loopback names only"); }),
        opt_flag(g_keyless_remote_flag,
                "with no --api-key, open read-only dashboard and status routes\n"
                "                                    (GET /diagnostics, /admin/fleet, /history, /admin/control-vector(s),\n"
                "                                    model paths) to any client that can reach the port, a browser page on\n"
                "                                    another origin excepted; mutating admin routes (POST/DELETE) still\n"
                "                                    require loopback. DO NOT USE UNLESS YOU KNOW WHAT YOU ARE DOING;\n"
                "                                    refused together with --api-key; warns at every start",
                &Config::keyless_remote_access, true,
                [](const Config& c) {
                    return std::string(c.keyless_remote_access
                        ? "ON: read-only dashboard/status routes answer any client without a foreign Origin"
                        : "not given: those routes answer the machine itself only"); }),
        opt_custom("--trusted-proxy", "CIDR",
                "a network whose sockets may name the client behind them via\n"
                "                                    X-Forwarded-For, for the log; vouching changes attribution,\n"
                "                                    never access; repeatable",
                [](const char*, const char* v, Config* c, ParseCtx*) {
                    if (!server::cidr_valid(v)) {
                        RAD_ERR("--trusted-proxy takes a numeric network with a prefix length, like "
                                "127.0.0.0/8 or ::1/128 (no brackets, no bare address), got '%s'", v);
                        return false;
                    }
                    c->trusted_proxies.emplace_back(v); return true;
                },
                [](const Config& c) { return joined_vec(c.trusted_proxies, "no socket vouches for a caller"); }),
        opt_custom("--served-model-name", "NAME",
                "the model id /v1/models lists and responses carry; default the container's name",
                [](const char*, const char* v, Config* c, ParseCtx*) {
                    if (!*v) { RAD_ERR("--served-model-name takes a non-empty name"); return false; }
                    c->served_model_name = v; return true;
                },
                [](const Config& c) { return or_none(c.served_model_name, "the container's name"); }),
        opt_auto("--mm-max-patches", "N",
                "patches one encoder pass carries, and so the largest image (a patch is 16x16\n"
                "pixels). Default `auto`: 16384 when the container carries a vision tower (0 in a build\n"
                "without a media decoder, which would refuse every media part). 0 serves text\n"
                "only and keeps the tower off the card", &Config::mm_max_patches, 0, INT64_MAX),
        opt_int_z("--image-gen-max-pixels", "N",
                "an image generator's largest image, in pixels (1048576: 1024 x 1024).\n"
                "                              Default: the model's. Its per-image buffers, and the activation\n"
                "                              arena with them, are sized for it; larger requests are refused",
                &Config::image_gen_max_pixels, 256, INT64_MAX, "the model's"),
        opt_int_z("--image-gen-max-refs", "N",
                "the reference pictures an image generator takes a request. Default: the\n"
                "                              model's; its conditioning buffers are sized for them",
                &Config::image_gen_max_refs, 1, INT64_MAX, "the model's"),
        /* The bound quoted below is the arch plugin's own: kMaxChunks (21) chunks of 17 frames
         * after a 5-frame tail, 21 * 17 + 5 = 362 (arch/minimaxh3/minimaxh3.cpp). The option table
         * cannot reach the plugin's constants, so the figure is spelled out here -- keep the two in
         * step when kMaxChunks moves. */
        opt_int_z("--video-gen-max-frames", "N",
                "a video generator's longest video, in frames. Default: the model's.\n"
                "                              Its step-sized activation buffers, and the activation arena with them, are\n"
                "                              sized for it; a longer request is refused. Frames run in chunks of 17\n"
                "                              after a 5-frame tail; the model's own bound is 362 (15.08 s at 24 fps)",
                &Config::video_gen_max_frames, 1, INT64_MAX, "the model's"),
        opt_int_z("--video-gen-max-steps", "N",
                "a video generator's longest schedule, in denoising steps. Default: the\n"
                "                              model's (its trained schedule, else the plugin's maximum). Its\n"
                "                              precomputed modulation table and the other step-sized buffers,\n"
                "                              and the activation arena with them, are sized for it; a longer\n"
                "                              request is refused",
                &Config::video_gen_max_steps, 1, INT64_MAX, "the model's"),
        opt_str("--generation-config", "PATH",
                "a generation_config.json whose sampler settings become the default\n"
                "                                    for requests that send none. Without it a <model>.generation.json\n"
                "                                    beside the container is used, then the container's own\n"
                "                                    `generation.*` metadata, then the built-in defaults",
                &Config::generation_config, "none"),
        opt_str("--override-chat-template", "PATH",
                "a Jinja chat template file, used in place of the one the container carries",
                &Config::override_chat_template, "none (the container's)"),
        opt_str("--voice-dir", "PATH",
                "a speech model's voice library: <name>.wav clips and a prompt_text file\n"
                "                                    of <name>|<transcript> lines. A request's `voice` naming one\n"
                "                                    clones it; GET /v1/audio/voices lists them",
                &Config::voice_dir, "none"),
        opt_str("--aligner", "NAME",
                "a speech model's aligner: the fleet model NAME (one that serves\n"
                "                                    /v1/audio/align) gives a request that sets\n"
                "                                    timestamp_granularities each word's time in the audio",
                &Config::aligner, "(none)"),
        opt_samp_f("--temp", "F", "default temperature for requests that do not set one",
                "temperature", &Config::sample_temp),
        opt_custom("--top-k", "N",
                "default top_k for requests that do not set one; 0 is the 1024 most\n"
                "                                    likely tokens, the sampler's candidate width",
                [](const char*, const char* v, Config* c, ParseCtx*) { return sampler_int("--top-k", "top_k", v, &c->sample_top_k); },
                [](const Config& c) { return c.sample_top_k < 0 ? std::string("unset") : num_s(c.sample_top_k); }),
        opt_samp_f("--top-p", "F", "default top_p for requests that do not set one",
                "top_p", &Config::sample_top_p),
        opt_samp_f("--min-p", "F",
                "default min_p (0 = off) for requests that do not set one.\n"
                "                                    These four override whatever the container or its generation\n"
                "                                    config asked for; unset, they are resolved from it",
                "min_p", &Config::sample_min_p),
        opt_str("--reasoning-effort", "S",
                "default `reasoning_effort` for chat requests that do not set one.\n"
                "                                    The value goes to the model's chat template verbatim, so the legal\n"
                "                                    set is the template's: Qwen3.8 takes xhigh|medium|low and defaults\n"
                "                                    to xhigh, which on a short task can spend the whole token budget\n"
                "                                    inside <think> and answer nothing. \"none\" turns thinking off, or is\n"
                "                                    passed as the level where the template has one by that name",
                &Config::reasoning_effort, "the template's default"),
        opt_custom("--reasoning-effort-map", "MAP",
                "FROM=TO[,FROM=TO...]: a `reasoning_effort` a request sends, replaced before\n"
                "                                    the chat template sees it -- high=xhigh lets a client that always sends\n"
                "                                    OpenAI's top level reach Qwen3.8's. TO is checked against the template at\n"
                "                                    startup; none and minimal turn thinking off, or are passed where the\n"
                "                                    template has levels by those names. Repeatable",
                parse_reasoning_effort_map, [](const Config& c) { return joined(c.reasoning_effort_map, "="); }),
        opt_custom("--reasoning-effort-budgets", "JSON",
                "per-effective-effort reasoning body bounds as a JSON object; each effort takes\n"
                "                                    min-tokens (omitted: 0) and max-tokens (omitted: -1, unlimited). The effort\n"
                "                                    map is applied first; request reasoning.min_tokens/max_tokens override",
                parse_reasoning_effort_budgets, reasoning_effort_budgets_json),
        opt_int("--thinking-token-budget", "N",
                "default `thinking_token_budget` for chat requests that do not set one: at\n"
                "                                    N reasoning tokens the reasoning block is closed and the answer follows,\n"
                "                                    so a client's max_tokens is not spent on reasoning alone. Unset is no\n"
                "                                    limit. Needs a reasoning block that ends in one token, as </think> is",
                &Config::thinking_token_budget, 0, INT32_MAX,
                [](const Config& c) { return c.thinking_token_budget < 0 ? std::string("none") : num_s(c.thinking_token_budget); }),
        opt_samp_of("--typical-p", "F",
                "default typical_p, (0, 1]. This flag and the eleven below set the default\n"
                "                                    for requests that do not name the field; a request that names it wins",
                "typical_p", &Config::sample_typical_p),
        opt_samp_of("--presence-penalty", "F", "default presence_penalty, [-2, 2]",
                "presence_penalty", &Config::sample_pres_penalty),
        opt_samp_of("--frequency-penalty", "F", "default frequency_penalty, [-2, 2]",
                "frequency_penalty", &Config::sample_freq_penalty),
        opt_samp_of("--repetition-penalty", "F", "default repetition_penalty, > 0",
                "repetition_penalty", &Config::sample_rep_penalty),
        opt_samp_oi("--repeat-last-n", "N",
                "default repeat_last_n, the tokens those penalties look back over; -1 is all",
                "repeat_last_n", &Config::sample_penalty_last_n),
        opt_samp_of("--dry-multiplier", "F", "default dry_multiplier; 0 is DRY off",
                "dry_multiplier", &Config::sample_dry_multiplier),
        opt_samp_of("--dry-base", "F", "default dry_base, >= 1", "dry_base", &Config::sample_dry_base),
        opt_samp_oi("--dry-allowed-length", "N", "default dry_allowed_length, >= 1",
                "dry_allowed_length", &Config::sample_dry_allowed_length, 1),
        opt_samp_oi("--dry-penalty-last-n", "N", "default dry_penalty_last_n; -1 is the whole context",
                "dry_penalty_last_n", &Config::sample_dry_penalty_last_n),
        opt_custom("--dry-sequence-breakers", "JSON",
                "default dry_sequence_breakers, a JSON array of at most 16 strings",
                parse_dry_breakers,
                [](const Config& c) {
                    return c.sample_dry_seq_breakers
                               ? Json(*c.sample_dry_seq_breakers).dump(-1, ' ', false, Json::error_handler_t::replace)
                               : std::string("the request default");
                }),
        opt_samp_of("--xtc-probability", "F", "default xtc_probability, [0, 1]",
                "xtc_probability", &Config::sample_xtc_probability),
        opt_samp_of("--xtc-threshold", "F", "default xtc_threshold, [0, 1]",
                "xtc_threshold", &Config::sample_xtc_threshold),
        opt_custom("--default-max-tokens", "N",
                "max_tokens for requests that do not set one: N, or `auto` (default),\n"
                "                                    whatever the context leaves after the prompt",
                [](const char* f, const char* v, Config* c, ParseCtx*) {
                    if (!std::strcmp(v, "auto")) { c->default_max_tokens = 0; return true; }
                    if (!parse_int(f, v, 1, INT32_MAX, &c->default_max_tokens)) {
                        RAD_ERR("--default-max-tokens takes a token count >= 1, or auto"); return false;
                    }
                    return true;
                },
                [](const Config& c) {
                    return c.default_max_tokens > 0 ? num_s(c.default_max_tokens)
                                                    : std::string("auto (what the context leaves after the prompt)");
                }),
        opt_int_z("--max-tokens-cap", "N",
                "the most any request may generate. A larger max_tokens is cut to it rather\n"
                "                                    than refused, and the reply ends with finish_reason \"length\". 0 is none\n"
                "                                    (default)", &Config::max_tokens_cap, 0, INT32_MAX, "none"),
        opt_int_z("--max-n", "N",
                "the largest `n` a request may ask for (default: the larger of 8 and\n"
                "                                    --max-num-seqs)",
                &Config::max_n, 1, INT32_MAX, "auto (the larger of 8 and --max-num-seqs)"),
        opt_int_z("--max-queued-requests", "N",
                "requests admitted and unfinished at once, past which the answer is 429\n"
                "                                    (default 8 x --max-num-seqs)",
                &Config::max_queued_requests, 1, INT32_MAX, "auto (8 x --max-num-seqs)"),
        opt_int("--max-stop-strings", "N", "stop strings one request may send (default 64)",
                &Config::max_stop_strings, 1, INT32_MAX),
        opt_int("--max-stop-bytes", "N", "bytes in one stop string (default 4096)",
                &Config::max_stop_bytes, 1, INT32_MAX),
        opt_custom("--chat-template-kwargs", "JSON",
                "variables handed to the chat template on every chat request: a JSON object,\n"
                "                                    or @FILE to read one. Repeatable, a later key replacing an earlier one.\n"
                "                                    A key the request's own chat_template_kwargs names is the request's, and a\n"
                "                                    request that says anything about thinking replaces enable_thinking and\n"
                "                                    reasoning_effort here",
                [](const char*, const char* v, Config* c, ParseCtx* ctx) {
                    return parse_template_kwargs(v, &c->chat_template_kwargs, ctx && ctx->dry_run);
                },
                [](const Config& c) { return joined(c.chat_template_kwargs, "="); }),
        opt_int("--grammar-mask-mib", "N",
                "the most host memory one grammar's precomputed token masks may take (default 64).\n"
                "                                    A grammar or JSON schema that needs more is refused with a 400\n"
                "                                    naming this option; long bounded strings on a large vocabulary\n"
                "                                    are what need it. The work one compile may do rises with it, and\n"
                "                                    the cache keeps four grammars of this size",
                &Config::grammar_mask_mib, 1, (int64_t)1 << 16),
        opt_custom("--keep-token", "TOKEN",
                "a control token chat replies keep as text instead of dropping (as\n"
                "                                    skip_special_tokens=False would, for this token only); repeatable",
                [](const char*, const char* v, Config* c, ParseCtx*) {
                    if (!*v) { RAD_ERR("--keep-token takes a non-empty token"); return false; }
                    c->keep_tokens.emplace_back(v); return true;
                },
                [](const Config& c) { return joined_vec(c.keep_tokens, "none"); }),
        opt_str_enum("--reasoning-format", "MODE",
                "auto (default): a reasoning block comes back as reasoning_content.\n"
                "                                    none: it stays inline in content",
                &Config::reasoning_format, { "auto", "none" }, "auto or none"),

        opt_int_z("--http-threads", "N", "HTTP workers kept while idle (default: one per core, at least 4)",
                &Config::http_threads, 4, INT32_MAX, "auto (one a hardware thread, at least 4)"),
        opt_int_s("--read-timeout", "S", "seconds a client may go silent while sending a request (default 30)",
                &Config::http_read_timeout_s, 1, INT32_MAX),
        opt_int_s("--write-timeout", "S", "seconds one write to a client may block (default 600)",
                &Config::http_write_timeout_s, 1, INT32_MAX),
        opt_int_s("--keep-alive-timeout", "S", "seconds an idle connection is held open between requests (default 5)",
                &Config::http_keep_alive_timeout_s, 1, INT32_MAX),
        opt_int("--max-body-mib", "N",
                "the largest request body; images and video arrive base64 inside it\n"
                "                                    (default 512)", &Config::http_max_body_mib, 1, (int64_t)1 << 20),
        opt_int_s("--retry-after", "S", "the Retry-After a 429 carries, in seconds (default 1)",
                &Config::retry_after_s, 0, INT32_MAX),
        opt_flag("--no-cors", "send no CORS headers, so a page on another origin cannot read the API",
                &Config::cors, false,
                [](const Config& c) { return std::string(c.cors ? "not given: CORS headers sent" : "no CORS headers"); }),

        opt_opt_i("--image-min-pixels", "N", "an image is resized to at least N pixels (default: the container's)",
                &Config::image_min_pixels, 1, INT64_MAX, "the container's"),
        opt_opt_i("--image-max-pixels", "N", "and to at most N; one encoder pass (--mm-max-patches) still bounds it",
                &Config::image_max_pixels, 1, INT64_MAX, "the container's"),
        opt_opt_i("--video-min-pixels", "N", "a video's sampled frames together resize to at least N pixels",
                &Config::video_min_pixels, 1, INT64_MAX, "the container's"),
        opt_opt_i("--video-max-pixels", "N", "and to at most N",
                &Config::video_max_pixels, 1, INT64_MAX, "the container's"),
        opt_custom("--video-fps", "F", "frames sampled per second of video",
                [](const char* f, const char* v, Config* c, ParseCtx*) {
                    double d = 0; if (!parse_num(f, v, &d)) return false;
                    if (!(d > 0.0)) { RAD_ERR("--video-fps must be > 0, not '%s'", v); return false; }
                    c->video_fps = d; return true;
                },
                [](const Config& c) { return opt_s(c.video_fps, "the container's"); }),
        opt_opt_i("--video-min-frames", "N", "the fewest frames sampled from a video",
                &Config::video_min_frames, 1, INT32_MAX, "the container's"),
        opt_opt_i("--video-max-frames", "N", "the most frames sampled from a video",
                &Config::video_max_frames, 1, INT32_MAX, "the container's"),
        opt_opt_i("--video-max-frame-tokens", "N",
                "the most prompt tokens one video frame may become; 0 is no cap (a token\n"
                "                                    budget processor -- Gemma 4's -- takes 70, 140, 280, 560 or 1120)",
                &Config::video_max_frame_tokens, 0, INT32_MAX, "the container's"),
        opt_opt_i("--image-tokens", "N",
                "a token-budget processor's image budget (Gemma 4: 70, 140, 280, 560, 1120,\n"
                "                                    which a request's `image_tokens` overrides; GLM-5.3 and Muse Glimmer: the\n"
                "                                    most tokens an image becomes, at most --mm-max-patches / 4; default the container's)",
                &Config::image_tokens, 1, INT32_MAX, "the container's"),
        opt_opt_i("--max-source-pixels", "N",
                "the largest image or video frame the decoder accepts, before any resize\n"
                "                                    (default 67108864). The media flags above default to what the container\n"
                "                                    states, and do nothing for a model that takes no media",
                &Config::max_source_pixels, 1, INT64_MAX, "67108864"),

        opt_flag("--documents", "read PDF and text files sent as file parts (OpenAI's \"file\" and\n"
                "                                    \"input_file\", Anthropic's \"document\"): each page becomes its text\n"
                "                                    and, for a model that takes images, a picture of it. Needs rad-pdf",
                &Config::documents),
        opt_str_enum("--document-layers", "MODE",
                "both (default): each page's picture and text. image: the picture alone.\n"
                "                                    text: the text alone (a model without vision always gets this)",
                &Config::document_layers, { "both", "image", "text" }, "both, image or text"),
        opt_str_enum("--document-text-order", "ORDER",
                "layout (default): a page's text line by line down the page, columns of prose one at a\n"
                "                                    time; a table drawn a column at a time keeps its rows. stream: in\n"
                "                                    the order the page draws it",
                &Config::document_text_order, { "layout", "stream" }, "layout or stream"),
        opt_int("--document-max-pages", "N", "the most pages a request's files may have together (default 100)",
                &Config::document_max_pages, 1, 100000),
        opt_int("--document-max-mib", "N", "the largest file, decoded (default 50)",
                &Config::document_max_mib, 1, (int64_t)1 << 20),
        opt_int("--document-page-tokens", "N",
                "the image tokens a page's picture may cost at `detail: auto` (default 1568;\n"
                "                                    low is 512, high twice N)",
                &Config::document_page_tokens, 64, 65536),
        opt_int_s("--document-timeout", "S", "seconds to read one PDF before giving up on it (default 60)",
                &Config::document_timeout_s, 1, 3600),
        opt_int("--document-cache-mib", "N",
                "read files kept for the next turn, which sends them again (default 512; 0 off)",
                &Config::document_cache_mib, 0, (int64_t)1 << 20),

        opt_str("--kld-record", "DIR",
                "instead of serving, run --kld-corpus through prefill and write this\n"
                "                                    model's log-probabilities at every scored position to DIR: the\n"
                "                                    reference a quantised model is measured against",
                &Config::kld_record, "none"),
        opt_str("--kld-ref", "DIR",
                "instead of serving, score this model against the reference in DIR:\n"
                "                                    mean, median, 99/99.9/99.99th percentile KL divergence, top-1\n"
                "                                    agreement and the positions the reference is sure of that this\n"
                "                                    model answers otherwise, over the positions and tokens DIR was\n"
                "                                    recorded at",
                &Config::kld_ref, "none"),
        opt_str("--kld-corpus", "FILE", "JSONL, one {\"prompt\", \"score_from\"?, \"source\"?} a line; --kld-record only",
                &Config::kld_corpus, "none"),
        opt_str("--calib-corpus", "FILE",
                "instead of serving, run a JSONL corpus ({\"prompt\"} a line) through\n"
                "                                    prefill once, every token, and record the calibration statistics\n"
                "                                    the model keeps (each linear's input Gram, GPTQ's Hessian)",
                &Config::calib_corpus, "none"),
        opt_str("--calib-dir", "DIR",
                "where --calib-corpus writes the statistics; beside --kld-record, the\n"
                "                                    reference's run records them over the KL corpus too",
                &Config::calib_dir, "none"),
        opt_custom("--calib-layers", "RANGE",
                "LO:HI, record layers LO..HI-1 only (default every layer), for a model\n"
                "                                    whose statistics do not fit in memory in one run",
                [](const char*, const char* v, Config* c, ParseCtx*) {
                    int lo = -1, hi = -1, used = 0;
                    if (std::sscanf(v, "%d:%d%n", &lo, &hi, &used) != 2 || v[used] != '\0' || lo < 0 || hi <= lo) {
                        RAD_ERR("--calib-layers takes LO:HI with 0 <= LO < HI, not '%s'", v); return false;
                    }
                    c->calib_layer_lo = lo; c->calib_layer_hi = hi; return true;
                },
                [](const Config& c) {
                    return c.calib_layer_hi ? num_s(c.calib_layer_lo) + ":" + num_s(c.calib_layer_hi) : std::string("every layer");
                }),
        opt_int_z("--kld-top", "N",
                "--kld-record keeps each position's N most likely tokens exactly and the\n"
                "                                    mass of the rest, not the whole vocabulary (a corpus too large for\n"
                "                                    full rows); 0 (default) keeps the whole vocabulary",
                &Config::kld_top, 0, kKldTopMax, "0 (the whole vocabulary)"),
        opt_str("--kld-out", "FILE", "the --kld-ref report as JSON, and every position's numbers in FILE.rows",
                &Config::kld_out, "none"),
        opt_str("--kld-progress", "FILE",
                "--kld-ref starts FILE anew and writes a JSON line to it as each document's\n"
                "                                    last position is scored (its KL sum, rows, top-1), and the document's\n"
                "                                    per-position KL to FILE.kl: a watcher can stop a run early. The report\n"
                "                                    is unchanged",
                &Config::kld_progress, "none"),
        opt_str("--kld-lora", "NAME", "run --kld-record / --kld-ref through the --lora adapter NAME",
                &Config::kld_lora, "none (the base)"),
        opt_str("--kld-lora-sources", "PREFIX",
                "--kld-lora only for documents whose source starts with PREFIX; the\n"
                "                                    rest run as the base, in the same steps (a mixed batch)",
                &Config::kld_lora_sources, "every document"),

        opt_str("--diagnose", "DIR",
                "instead of serving, run a fixed workload on this engine and write\n"
                "                                    diagnose.json and diagnose.md to DIR: decode by prompt category,\n"
                "                                    a concurrency sweep, a prefill sweep with decode at each depth and\n"
                "                                    a prompt arriving into running streams -- step times, tokens a\n"
                "                                    step, draft acceptance, TTFT, emission intervals, jitter. Prompts\n"
                "                                    are salted so the prefix cache serves none of them",
                &Config::diagnose, "off (serve)"),
        opt_int("--diagnose-tokens", "N", "tokens a --diagnose decode stream generates (default 256)",
                &Config::diagnose_tokens, 2, 1 << 20),
        opt_int("--diagnose-runs", "N", "measured runs of every --diagnose point, after one unmeasured (default 3)",
                &Config::diagnose_runs, 1, 100),
        opt_ilist("--diagnose-concurrency", "LIST",
                "stream counts of the concurrency sweep, comma-separated (default\n"
                "                                    1,2,4,8; counts above --max-num-seqs are skipped and reported)",
                &Config::diagnose_concurrency, 1, 4096),
        opt_ilist("--diagnose-prefill", "LIST",
                "prompt lengths of the prefill sweep in tokens, comma-separated\n"
                "                                    (default 1024,4096,16384,65536; lengths the context cannot hold\n"
                "                                    are skipped and reported)",
                &Config::diagnose_prefill, 16, 1 << 24),
        opt_str("--diagnose-corpus", "FILE",
                "JSONL of category prompts, one {\"category\", \"messages\" or \"prompt\",\n"
                "                                    \"max_tokens\"?} a line; default: a built-in set of code, reasoning,\n"
                "                                    prose, json, file_edit and summarization prompts",
                &Config::diagnose_corpus, "the built-in set"),
        opt_str("--diagnose-baseline", "FILE",
                "an earlier diagnose.json of the same workload: compare every request's\n"
                "                                    tokens with it and fail the run on any difference (parity)",
                &Config::diagnose_baseline, "none"),
        opt_flag("--autodiagnose",
                 "run automated correctness checks (greedy determinism, op-repeat, op-oracle\n"
                 "                                    against libref, prefix-cache consistency) and exit",
                 &Config::autodiagnose),

        opt_custom("--debug-graph", nullptr, "print the entire declared graph and exit-quality detail",
                [](const char*, const char*, Config* c, ParseCtx*) { c->debug_graph = true; c->debug_selection = true; return true; },
                [](const Config& c) { return onoff(c.debug_graph); }),
        opt_flag("--debug-selection", "print the selection table", &Config::debug_selection),
        opt_flag("--debug-placement", "print the placement plan", &Config::debug_placement),
        opt_str("--debug-draft-oracle", "FILE",
                "a verify-path test, not a drafter: with --spec-ngram, prompt\n"
                "                                    lookup proposes from the token ids in FILE (a plain greedy\n"
                "                                    run's continuation of the one prompt the test sends), 30% of\n"
                "                                    the drafts corrupted; the text must stay the plain run's",
                &Config::debug_draft_oracle, "none"),
        opt_flag("--debug-accept-reference-kernels",
                "serve even when ops resolve only to a reference library. NOT a production configuration: the reference\n"
                "                              implementation is an oracle and a last resort, and falling back\n"
                "                              to it is orders of magnitude of speed with nothing to say so.",
                &Config::accept_reference_kernels),
        opt_flag("--proceed-with-incompatible-configuration",
                "start on a machine configuration radiance refuses (amdgpu CWSR off where cards serve).\n"
                "                              UNSUPPORTED: all guarantees are off, and the log and the startup\n"
                "                              report say so.", &Config::proceed_incompatible),
        opt_flag("--profile-ops", "per-op device timing (see the caveat it prints)", &Config::profile_ops),
        opt_str("--expert-stats", "FILE",
                "count the routed experts every layer selects, apart for prefill, decode,\n"
                "                                    mixed steps and draft-head passes, and write the counts to FILE as\n"
                "                                    JSON every 30 s and at shutdown. From the routing histograms the core\n"
                "                                    already copies back: no device work, no synchronisation",
                &Config::expert_stats, "off"),
        opt_str("--expert-split", "LIST",
                "the routed experts a layer each rank holds, comma-separated in\n"
                "rank order, even counts summing to the model's (deepseek41,\n"
                "glm5next). A rank given few enough to hold them all in VRAM\n"
                "streams none over its link. The ranks with the most take the\n"
                "cards with the widest links. Empty (default): the even split", &Config::expert_split, "even"),
        opt_str_enum("--per-card-budget", "MODE",
                "under an uneven --expert-split on cards of different capacity,\n"
                "                                    `on` sizes each card by its own memory: a larger card's surplus moves\n"
                "                                    to its weights pool, so it keeps more experts resident. `off` (the\n"
                "                                    default) keeps the smallest card's budget for every rank. Equal cards are\n"
                "                                    unaffected either way",
                &Config::per_card_budget, { "on", "off" }, "on or off"),
        opt_str("--weight-sidecar", "FILE",
                "a second container whose entries replace the model container's\n"
                "of the same name and logical shape, in another encoding\n"
                "(rad-sidecar writes one). Empty (default): none", &Config::weight_sidecar, "none"),
        opt_str("--expert-profile", "FILE",
                "rank the expert plane by this radiance-expert-stats JSON's `decode`\n"
                "                                    counts instead of the container's activation profile, which is\n"
                "                                    prefill-heavy: decode-hot experts differ. The planner keeps the\n"
                "                                    hottest resident; --expert-pin-top makes a chosen slice unmovable",
                &Config::expert_profile, "off"),
        opt_prob("--expert-pin-top", "F",
                "pin the hottest fraction F of the routed experts (0 < F <= 1) by\n"
                "                                    --expert-profile's share: heat never demotes them, so the decode-hot\n"
                "                                    set stays resident while the rest streams. 0 is off",
                &Config::expert_pin_top, "a fraction",
                [](const Config& c) { return fmt("%.4g", c.expert_pin_top); }),
        opt_str_enum("--draft-expert-placement", "PLACEMENT",
                "where a draft head's (MTP/DSpark) routed experts live.\n"
                "                                    `host` pins them in the host pool before any strategy runs, read in\n"
                "                                    place like a pooled expert: the drafter's experts fit beside a trunk\n"
                "                                    that already fills the card, instead of the strategy having to make\n"
                "                                    room on the card. `auto` (the default) leaves them to the strategy",
                &Config::draft_expert_placement, { "auto", "host" },
                "auto or host", &Config::draft_expert_placement_given),
        opt_flag("--live",
                "the live view: cards, throughput, draft acceptance, the expert plane.\n"
                "                                    Redirected it prints one greppable key=value line instead",
                &Config::live_view),
        opt_custom("-v", nullptr, "verbose",
                [](const char*, const char*, Config*, ParseCtx* ctx) {
                    if (ctx && ctx->verbose < 1) ctx->verbose = 1;
                    return true;
                },
                [](const Config& c) { return onoff(c.given.count("-v") > 0); }),
        opt_custom("-vv", nullptr, "very verbose",
                [](const char*, const char*, Config*, ParseCtx* ctx) {
                    if (ctx) ctx->verbose = 2;
                    return true;
                },
                [](const Config& c) { return onoff(c.given.count("-vv") > 0); }),
        opt_custom("--help", nullptr, "this", nullptr, nullptr),
    };
    return kOpts;
}

const ConfigOpt* find_opt(const std::string& name) {
    for (const ConfigOpt& o : config_opts())
        if (name == o.name || (o.alias && name == o.alias)) return &o;
    return nullptr;
}

/* Removed flags that still carry migration messages pointing operators at their replacements. */
bool diagnose_removed_flag(const std::string& a) {
    if (a == "--vram-weights-mib" || a == "--vram-kv-mib") {
        RAD_ERR("%s was removed: the card is split between the weights and the cache from what "
                "the model needs. --gpu-headroom-mib or --gpu-memory-mib take card space away, "
                "--max-model-len and --max-num-seqs bound the cache, and --host-pool-mib "
                "decides which experts stay on the card", a.c_str());
        return true;
    }
    if (a == "--prefix-cache-host-mib") {
        RAD_ERR("--prefix-cache-host-mib was renamed: use --prefix-cache-mib");
        return true;
    }
    if (a == "--prefix-cache-dir" || a == "--prefix-cache-disk-mib") {
        RAD_ERR("%s was removed: the prefix cache is kept in VRAM and host memory only "
                "(--prefix-cache-mib), and --prefix-cache-ttl says how long", a.c_str());
        return true;
    }
    if (a == "--mixed-step-target-ms" || a == "--long-prefill-token-threshold" ||
        a == "--prefill-room-gate" || a == "--sched-policy") {
        RAD_ERR("%s was removed: the scheduler now serves the tuned defaults "
                "(throughput admission, automatic busy-prefill chunking, auto:0.25 interleave); "
                "no tuning flag is needed", a.c_str());
        return true;
    }
    return false;
}

}  /* namespace */

const ConfigFlag* config_flags(size_t* n) {
    static const std::vector<ConfigFlag> kFlags = [] {
        const auto& opts = config_opts();
        std::vector<ConfigFlag> out;
        out.reserve(opts.size());
        for (const ConfigOpt& o : opts) out.push_back({ o.name, o.arg, o.help, o.alias });
        return out;
    }();
    *n = kFlags.size();
    return kFlags.data();
}

void config_usage(const char* argv0) {
    fprintf(stderr, "usage: %s --model FILE [options]\n\n", argv0);
    /* Align help continuation lines under the first, whatever indentation the string carries. */
    for (const ConfigOpt& f : config_opts()) {
        char left[128];
        snprintf(left, sizeof left, "%s%s%s", f.name, f.arg ? " " : "", f.arg ? f.arg : "");
        std::string help;
        for (const char* p = f.help; *p; ++p) {
            help += *p;
            if (*p != '\n') continue;
            help.append(35, ' ');
            while (p[1] == ' ') ++p;
        }
        fprintf(stderr, "  %-32s %s\n", left, help.c_str());
    }
    fprintf(stderr,
        "\nEvery pool is budgeted explicitly: the split between KV blocks and resident weights\n"
        "is the operator's to set.\n");
}

/* Returns 0 on success, 1 for --help (caller exits 0), negative on a bad argument. An unknown flag
 * is an error, not a warning, since a mistyped budget flag changes the plan. */
int config_parse(int argc, char** argv, Config* c, bool dry_run) {
    ParseCtx ctx;
    ctx.dry_run = dry_run;
    /* --help wins from anywhere on the line, even after an otherwise fatal argument. */
    for (int i = 1; i < argc; ++i)
        if (!std::strcmp(argv[i], "--help") || !std::strcmp(argv[i], "-h")) return 1;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const ConfigOpt* o = find_opt(a);
        if (!o || !o->parse) {
            if (!diagnose_removed_flag(a)) RAD_ERR("unknown option '%s'", a.c_str());
            return RAD_E_INVAL;
        }
        const char* v = nullptr;
        if (o->arg) {
            if (i + 1 >= argc) {
                RAD_ERR("%s needs an argument", argv[i]);
                return RAD_E_INVAL;
            }
            v = argv[++i];
        }
        if (!o->parse(a.c_str(), v, c, &ctx)) return RAD_E_INVAL;
        /* Record the option's source for the startup report (core/diag/diag.h), under the
         * table's spelling so aliases report as their option. */
        c->given[o->name] = "command line";
    }

    /* Both variables are read as the tools read them (rad_home() and rad_hierarchy_from_env() in
     * tools/iface.cpp), so a plugin validated with rad-kbench or rad-tune serves the same way. Set
     * but empty is unset, as for RADIANCE_KERNELS: an empty home would load no plugin at all. */
    if (c->radiance_home.empty()) {
        const char* h = getenv("RADIANCE_HOME");
        const bool set = h && *h;
        c->radiance_home = set ? h : RAD_DEFAULT_HOME;
        if (set) c->given["--radiance-home"] = "environment (RADIANCE_HOME)";
    }
    if (c->kernel_hierarchy.empty()) {
        const char* e = getenv("RADIANCE_KERNELS");
        if (e && *e) {
            c->kernel_hierarchy = rad_split_kernel_list(e);
            c->given["--kernels"] = "environment (RADIANCE_KERNELS)";
        }
    }
    if (c->model.empty()) {
        RAD_ERR("--model is required");
        return RAD_E_INVAL;
    }

    /* --gpu-memory-mib claims the card; --gpu-headroom-mib leaves it unclaimed. The alias
     * --gpu-headroom is recorded as --gpu-headroom-mib, so it is covered. */
    if (c->given.count("--gpu-memory-mib") && c->given.count("--gpu-headroom-mib")) {
        RAD_ERR("--gpu-memory-mib claims the card and --gpu-headroom-mib leaves it unclaimed; "
                "give one");
        return RAD_E_INVAL;
    }
    if (c->prefix_cache_ttl_stop && c->prefix_cache_ttl <= 0) {
        RAD_ERR("--prefix-cache-ttl-stop needs a --prefix-cache-ttl above 0: with 0 the cache "
                "never expires, so there is no last conversation to unload at");
        return RAD_E_INVAL;
    }
    if (c->prefix_cache_ttl_stop && c->prefix_cache_save.empty()) {
        RAD_ERR("--prefix-cache-ttl-stop needs --prefix-cache-save: without a file to save the "
                "cache to, unloading would lose it as an expiry does");
        return RAD_E_INVAL;
    }

    /* The keyless remote switch exists for a server with no key; with one, the guards it relaxes
     * are not in play and the combination is a misunderstanding, so say so and stop. */
    if (c->keyless_remote_access && (!c->api_key.empty() || !c->api_key_env.empty())) {
        RAD_ERR("%s and --api-key (server.api-key / server.api-key-env) are both set: the "
                "first opens every keyless loopback-only route to remote clients and only makes "
                "sense with no API key; remove one of them", g_keyless_remote_flag);
        return RAD_E_INVAL;
    }

    /* Prompt lookup alone: the window is its K, stated once. */
    if (c->spec_ngram_min > c->spec_ngram_max) {
        RAD_ERR("--spec-ngram-min %d is longer than --spec-ngram-max %d", c->spec_ngram_min,
                c->spec_ngram_max);
        return RAD_E_INVAL;
    }
    if (c->spec_ngram > 0) {
        if (c->given.count("--num-speculative-tokens") && c->n_spec != c->spec_ngram) {
            RAD_ERR("--spec-ngram %d sets the speculative window to %d, and "
                    "--num-speculative-tokens asks for %s; give one", c->spec_ngram,
                    c->spec_ngram, c->n_spec < 0 ? "auto" : std::to_string(c->n_spec).c_str());
            return RAD_E_INVAL;
        }
        c->n_spec = c->spec_ngram;
    }

    /* KL mode: exactly one direction, each with the inputs it reads. */
    if (!c->kld_record.empty() && !c->kld_ref.empty()) {
        RAD_ERR("--kld-record writes a reference and --kld-ref scores against one; give one");
        return RAD_E_INVAL;
    }
    if (!c->kld_record.empty() && c->kld_corpus.empty()) {
        RAD_ERR("--kld-record needs --kld-corpus: the reference is recorded over a corpus");
        return RAD_E_INVAL;
    }
    if (!c->kld_ref.empty() && !c->kld_corpus.empty()) {
        RAD_ERR("--kld-ref reads its tokens from the reference, which recorded them; drop "
                "--kld-corpus");
        return RAD_E_INVAL;
    }
    if (c->calib() && c->calib_dir.empty()) {
        RAD_ERR("--calib-corpus records into --calib-dir; give one");
        return RAD_E_INVAL;
    }
    if (c->control_vector_slots > 0 && c->control_vector == "disabled") {
        if (c->control_vector_given) {
            RAD_ERR("--control-vector-slots %d with --control-vector disabled: disabled loads "
                    "nothing, so there would be no slots; say off or on, or leave the flag out",
                    c->control_vector_slots);
            return RAD_E_INVAL;
        }
        c->control_vector = "off";
    }
    if (!c->control_vector_file.empty() && c->control_vector == "disabled") {
        if (c->control_vector_given) {
            RAD_ERR("--control-vector-file with --control-vector disabled: disabled loads "
                    "nothing, so the file would be ignored; say off or on, or leave --control-vector "
                    "out");
            return RAD_E_INVAL;
        }
        c->control_vector = "off";
    }
    if (!c->control_vector_variant.empty()) {
        if (c->control_vector == "disabled") {
            RAD_ERR("--control-vector-variant needs --control-vector off or on: with no vector "
                    "loaded, '%s' would have nothing to switch on",
                    c->control_vector_variant.c_str());
            return RAD_E_INVAL;
        }
        for (const auto& [name, dir] : c->lora.adapters)
            if (name == c->control_vector_variant) {
                RAD_ERR("--control-vector-variant '%s' is also a --lora adapter's name, so a "
                        "request naming it could mean either; rename one", name.c_str());
                return RAD_E_INVAL;
            }
    }
    if ((!c->calib_dir.empty() || c->calib_layer_hi) && !c->calib() && c->kld_record.empty()) {
        RAD_ERR("--calib-dir and --calib-layers belong to a --calib-corpus or --kld-record run");
        return RAD_E_INVAL;
    }
    if (c->calib_layer_hi && c->calib_dir.empty()) {
        RAD_ERR("--calib-layers chooses what --calib-dir records; give one");
        return RAD_E_INVAL;
    }
    if (c->calib() && c->kld()) {
        RAD_ERR("--calib-corpus and the KL mode each replace the server; give one");
        return RAD_E_INVAL;
    }
    if (c->kld_top && c->kld_record.empty()) {
        RAD_ERR("--kld-top is how --kld-record stores a reference; --kld-ref reads the form from it");
        return RAD_E_INVAL;
    }
    if (!c->kld_out.empty() && c->kld_ref.empty()) {
        RAD_ERR("--kld-out is the --kld-ref report");
        return RAD_E_INVAL;
    }
    if (!c->kld_progress.empty() && c->kld_ref.empty()) {
        RAD_ERR("--kld-progress follows a --kld-ref run");
        return RAD_E_INVAL;
    }

    /* ONE MODE A RUN. Each replaces serving with its own driver, so two given together would have
     * to pick one silently; --debug-graph returns before either runs. */
    if (!c->diagnose_mode() && (!c->diagnose_corpus.empty() || !c->diagnose_baseline.empty())) {
        RAD_ERR("--diagnose-corpus and --diagnose-baseline belong to the --diagnose workload; give "
                "--diagnose DIR as well");
        return RAD_E_INVAL;
    }
    if (c->diagnose_mode() && (c->kld() || c->calib() || c->debug_graph || c->autodiagnose_mode())) {
        RAD_ERR("--diagnose runs its own workload; it cannot be combined with --autodiagnose, "
                "--kld-record, --kld-ref, --calib-corpus or --debug-graph");
        return RAD_E_INVAL;
    }
    if (c->autodiagnose_mode() && (c->kld() || c->calib() || c->debug_graph)) {
        RAD_ERR("--autodiagnose runs its own checks; it cannot be combined with --kld-record, "
                "--kld-ref, --calib-corpus or --debug-graph");
        return RAD_E_INVAL;
    }

    /* Runtime LoRA: the slot flags need slots, the named adapters must fit them, and KL mode's
     * adapter is one of them. */
    {
        const LoraConfig& L = c->lora;
        std::set<std::string> names;
        for (const auto& [name, path] : L.adapters)
            if (!names.insert(name).second) {
                RAD_ERR("--lora names the adapter '%s' twice", name.c_str());
                return RAD_E_INVAL;
            }
        const bool rank_given = c->given.count("--max-lora-rank") != 0;
        if (!L.enabled() && (rank_given || !L.targets.empty())) {
            RAD_ERR("%s sizes runtime LoRA slots, and there are none: give --lora or --max-loras",
                    rank_given ? "--max-lora-rank" : "--lora-target-modules");
            return RAD_E_INVAL;
        }
        if (!L.dir.empty() && !dry_run) {
            struct stat sb{};
            if (stat(L.dir.c_str(), &sb) != 0 || !S_ISDIR(sb.st_mode)) {
                RAD_ERR("--lora-dir '%s' is not a directory", L.dir.c_str());
                return RAD_E_INVAL;
            }
        }
        if (!L.edit.empty() && L.adapters.empty() && L.dir.empty()) {
            RAD_ERR("--edit-lora names an adapter, and none is served: give --lora or --lora-dir");
            return RAD_E_INVAL;
        }
        if (!L.edit.empty() && !L.adapters.empty() && L.dir.empty() && !names.count(L.edit)) {
            RAD_ERR("--edit-lora '%s' is not one of the adapters --lora names", L.edit.c_str());
            return RAD_E_INVAL;
        }
        if (!c->kld_lora.empty() && !c->kld()) {
            RAD_ERR("--kld-lora scores through an adapter in KL mode; give --kld-record or "
                    "--kld-ref");
            return RAD_E_INVAL;
        }
        if (!c->kld_lora.empty() && !names.count(c->kld_lora)) {
            RAD_ERR("--kld-lora '%s' is not one of the adapters --lora names", c->kld_lora.c_str());
            return RAD_E_INVAL;
        }
        if (!c->kld_lora_sources.empty() && c->kld_lora.empty()) {
            RAD_ERR("--kld-lora-sources picks the documents that run through --kld-lora's adapter; "
                    "give --kld-lora");
            return RAD_E_INVAL;
        }
    }

    if (!c->reasoning_effort.empty() &&
        (c->chat_template_kwargs.count("reasoning_effort") ||
         c->chat_template_kwargs.count("enable_thinking"))) {
        RAD_ERR("--reasoning-effort and a reasoning_effort or enable_thinking key in "
                "--chat-template-kwargs both set the default for thinking; give one");
        return RAD_E_INVAL;
    }
    if (c->default_max_tokens > 0 && c->max_tokens_cap > 0 &&
        c->default_max_tokens > c->max_tokens_cap) {
        RAD_ERR("--default-max-tokens %lld is above --max-tokens-cap %lld, so no request could be "
                "served at the default", (long long)c->default_max_tokens,
                (long long)c->max_tokens_cap);
        return RAD_E_INVAL;
    }
    if (c->max_n > 0 || c->max_queued_requests > 0) {
        const int64_t n = c->max_n > 0 ? c->max_n : std::max<int64_t>(8, c->max_seqs);
        const int64_t q = c->max_queued_requests > 0 ? c->max_queued_requests : c->max_seqs * 8;
        if (n > q) {
            RAD_ERR("--max-n %lld is above the %lld requests the queue admits "
                    "(--max-queued-requests), so a request asking for it could never be admitted",
                    (long long)n, (long long)q);
            return RAD_E_INVAL;
        }
    }
    if (c->image_min_pixels && c->image_max_pixels && *c->image_min_pixels > *c->image_max_pixels) {
        RAD_ERR("--image-min-pixels is above --image-max-pixels"); return RAD_E_INVAL; }
    if (c->video_min_pixels && c->video_max_pixels && *c->video_min_pixels > *c->video_max_pixels) {
        RAD_ERR("--video-min-pixels is above --video-max-pixels"); return RAD_E_INVAL; }
    if (c->video_min_frames && c->video_max_frames && *c->video_min_frames > *c->video_max_frames) {
        RAD_ERR("--video-min-frames is above --video-max-frames"); return RAD_E_INVAL; }
    if (c->prefill_span_step && c->prefill_span <= 1 && c->given.count("--prefill-span-pass")) {
        RAD_ERR("--prefill-span-pass step is the routed pass of a spanned step and needs "
                "--prefill-span above 1");
        return RAD_E_INVAL;
    }
    if (c->prefill_span_min >= 0 && c->prefill_span <= 1) {
        RAD_ERR("--prefill-span-min is the shortest prompt a span is taken for and needs "
                "--prefill-span above 1");
        return RAD_E_INVAL;
    }
    if (c->draft_depth_adaptive) {
        if (c->given.count("--draft-coupling") && !c->draft_coupling) {
            RAD_ERR("--draft-depth adaptive needs the coupled drafting (--draft-coupling on): the "
                    "stop rule reads the law each draft was drawn from");
            return RAD_E_INVAL;
        }
        if (c->draft_window == DraftWindow::Adaptive) {
            RAD_ERR("--draft-depth adaptive and --draft-window adaptive both choose the chain's "
                    "depth; serve one of them");
            return RAD_E_INVAL;
        }
        if (c->draft_verify_block) {
            RAD_ERR("--draft-depth adaptive is verified token by token or by traversal "
                    "(--draft-verify token | traversal), not as a fixed block");
            return RAD_E_INVAL;
        }
        if (c->draft_depth_min > 1 && c->draft_depth_max > 0 && c->draft_depth_min > c->draft_depth_max) {
            RAD_ERR("--draft-depth-min is above --draft-depth-max");
            return RAD_E_INVAL;
        }
        c->draft_coupling = true;
        if (!c->given.count("--draft-verify")) c->draft_verify_traversal = true;
    }
    if (c->draft_depth_load) {
        if (!c->draft_depth_adaptive) {
            RAD_ERR("--draft-depth-load on needs --draft-depth adaptive: it decides the adaptive "
                    "chain's rounds for a step of several sequences");
            return RAD_E_INVAL;
        }
        if (c->draft_depth_stat != 0) {
            RAD_ERR("--draft-depth-load on needs --draft-depth-stat top: its tables and the late "
                    "choice of the verify's rows read each round's largest probability");
            return RAD_E_INVAL;
        }
    }
    if (c->draft_verify_block) {
        if (c->given.count("--draft-coupling") && !c->draft_coupling) {
            RAD_ERR("--draft-verify block needs the coupled drafting (--draft-coupling on); "
                    "--draft-coupling off contradicts it");
            return RAD_E_INVAL;
        }
        c->draft_coupling = true;
    }
    if (c->draft_verify_traversal) {
        if (c->given.count("--draft-coupling") && !c->draft_coupling) {
            RAD_ERR("--draft-verify traversal needs the coupled drafting (--draft-coupling on); "
                    "--draft-coupling off contradicts it");
            return RAD_E_INVAL;
        }
        c->draft_coupling = true;
    }
    /* --host-pool-mib is what the model pins for its weights in all; Config::host_pool_mib is a
     * rank's share of it, whichever of the two options came first. */
    if (ctx.pool_all) c->host_pool_mib /= std::max(c->tp, 1);

    if (!dry_run && ctx.verbose > 0)
        log_set_level(ctx.verbose >= 2 ? Log::Trace : Log::Debug);

    return RAD_OK;
}

namespace diag {

std::vector<ConfigRow> config_rows(const Config& c) {
    std::vector<ConfigRow> out;
    for (const ConfigOpt& o : config_opts()) {
        /* --help is not a setting. */
        if (!std::strcmp(o.name, "--help")) continue;
        ConfigRow r;
        r.flag = o.name;
        r.value = o.show ? o.show(c) : "(not shown)";
        auto g = c.given.find(o.name);
        r.source = g != c.given.end() ? g->second : "default";
        out.push_back(std::move(r));
    }
    return out;
}

std::vector<std::string> config_option_names() {
    std::vector<std::string> out;
    for (const ConfigOpt& o : config_opts())
        if (std::strcmp(o.name, "--help")) out.push_back(o.name);
    return out;
}

}  /* namespace diag */

}  /* namespace rad */
