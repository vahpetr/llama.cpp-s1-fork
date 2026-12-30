/* recipe.cpp -- see recipe.h. */
#include "recipe.h"
#include "../plugin/registry.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace rad {

std::string RecipeRule::options_text() const {
    std::vector<std::pair<std::string, std::string>> o = options;
    std::sort(o.begin(), o.end());
    std::string s;
    for (const auto& [k, v] : o) {
        if (!s.empty()) s += ',';
        s += k + "=" + v;
    }
    return s;
}

bool recipe_glob(const char* p, const char* n) {
    /* Iterative, with one backtrack point: the last `*` and where it was tried from. */
    const char *star = nullptr, *retry = nullptr;
    while (*n) {
        if (*p == '*') { star = p++; retry = n; continue; }
        if (*p && (*p == '?' || *p == *n)) { ++p; ++n; continue; }
        if (!star) return false;
        p = star + 1;
        n = ++retry;
    }
    while (*p == '*') ++p;
    return *p == 0;
}

namespace {

/* Expand `$NAME` and `${NAME}` from the environment. An unset name is refused rather than
 * expanded to empty (e.g. an empty calibration directory). */
bool expand(const std::string& in, std::string* out, std::string* why) {
    out->clear();
    for (size_t i = 0; i < in.size(); ++i) {
        if (in[i] != '$') { out->push_back(in[i]); continue; }
        size_t b = i + 1, e;
        const bool braced = b < in.size() && in[b] == '{';
        if (braced) {
            e = in.find('}', ++b);
            if (e == std::string::npos) { *why = "an unclosed ${ in '" + in + "'"; return false; }
        } else {
            e = b;
            while (e < in.size() && (std::isalnum((unsigned char)in[e]) || in[e] == '_')) ++e;
        }
        const std::string name = in.substr(b, e - b);
        if (name.empty()) { *why = "a bare $ in '" + in + "'"; return false; }
        const char* v = std::getenv(name.c_str());
        if (!v) { *why = "$" + name + " is not set"; return false; }
        out->append(v);
        i = braced ? e : e - 1;
    }
    return true;
}

bool add_option(RecipeRule* r, const std::string& kv, std::string* why) {
    const size_t eq = kv.find('=');
    if (eq == std::string::npos || eq == 0) {
        *why = "'" + kv + "' is not key=value";
        return false;
    }
    std::string v;
    if (!expand(kv.substr(eq + 1), &v, why)) return false;
    for (const auto& o : r->options)
        if (o.first == kv.substr(0, eq)) {
            *why = "option '" + o.first + "' given twice";
            return false;
        }
    r->options.emplace_back(kv.substr(0, eq), v);
    return true;
}

/* Read `rank:LO-HI` / `rank:*`, with an optional third field, `rank:LO-HI:GLOB`. The bounds are
 * places in an order: 1-based, negative counted from its end; `*` is all of them. With a GLOB the
 * rule wants both: the place in range and the name matched -- what a projection needs, since a
 * gate_up and a down expert of the same expert share a rank but not a rule. Only the shape is
 * checked here -- a negative bound resolves against the order's length at match time -- so what
 * can be known without the order is refused where the rule is read: a bound of 0 (no rank is
 * zero), and a head bound above a tail one. */
bool rank_parse(const std::string& p, long long* lo, long long* hi, std::string* glob) {
    std::string s = p.substr(5);
    glob->clear();
    const size_t colon = s.find(':');
    if (colon != std::string::npos) {
        *glob = s.substr(colon + 1);
        s.resize(colon);
        if (glob->empty()) return false;
    }
    if (s == "*") { *lo = 1; *hi = INT64_MAX; return true; }
    /* A bound is '-'?digits and nothing else: strtoll would otherwise take " 7", "+7" and,
     * past long long's range, a clamped LLONG_MAX with errno==ERANGE. */
    auto bound = [](const char* p, long long* out, const char** end) {
        if (*p != '-' && !std::isdigit((unsigned char)*p)) return false;
        if (*p == '-' && !std::isdigit((unsigned char)p[1])) return false;
        errno = 0;
        char* e = nullptr;
        const long long v = std::strtoll(p, &e, 10);
        if (e == p || errno == ERANGE) return false;
        *out = v;
        *end = e;
        return true;
    };
    const char* e1 = nullptr;
    const char* e2 = nullptr;
    long long a = 0, b = 0;
    if (!bound(s.c_str(), &a, &e1) || *e1 != '-') return false;
    if (!bound(e1 + 1, &b, &e2) || *e2) return false;
    if (a == 0 || b == 0) return false;
    /* Both signs must agree, and the head must not be above the tail -- including inside the
     * negatives, where -1--10 reads like a range but is an empty one. */
    if ((a > 0 && b > 0 && a > b) || (a < 0 && b < 0 && a > b) || (a < 0 && b > 0)) return false;
    *lo = a;
    *hi = b;
    return true;
}

/* Which model expert's weight this is, by the name every MoE block gives one --
 * `blk.7.ffn_gate_up_exps.123.weight`, `ffn_down_exps.5.weight`: the digits after `_exps.`,
 * which no other weight in the tree's naming has. -1 for any other name. */
long long rank_expert_of(const std::string& name) {
    for (size_t at = 0;;) {
        at = name.find("_exps.", at);
        if (at == std::string::npos) return -1;
        at += 6;
        size_t e = at;
        while (e < name.size() && std::isdigit((unsigned char)name[e])) ++e;
        if (e > at && e < name.size() && name[e] == '.') {
            const std::string id = name.substr(at, e - at);
            return (long long)std::strtoll(id.c_str(), nullptr, 10);
        }
    }
}

}  /* namespace */

long long recipe_rank_expert(const std::string& name) { return rank_expert_of(name); }

bool is_rank_pattern(const std::string& p) {
    return p.size() >= 5 && p.compare(0, 5, "rank:") == 0;
}

/* One shape check for a rank: pattern, wherever the rule was read. A rank rule's text is refused
 * at load: a bound of 0 (no rank is zero), a head above its tail. */
bool rank_rule_ok(const std::string& pattern, const std::string& origin, std::string* why) {
    long long lo = 0, hi = 0;
    std::string glob;
    if (rank_parse(pattern, &lo, &hi, &glob)) return true;
    if (why)
        *why = origin + ": '" + pattern + "' is not rank:LO-HI[:GLOB] (ranks from 1, negatives"
               " from the end), rank:*[:GLOB], or rank:LO-HI:GLOB";
    return false;
}

namespace {

bool rank_match(const std::string& pattern, const std::string& name,
                const std::vector<int32_t>& rank_of, int64_t max_rank) {
    long long lo = 0, hi = 0;
    std::string glob;
    if (!rank_parse(pattern, &lo, &hi, &glob)) return false;
    if (!glob.empty() && !recipe_glob(glob.c_str(), name.c_str())) return false;
    if (rank_of.empty() || max_rank <= 0) return false;   /* no order: no rank rule matches */
    const long long e = rank_expert_of(name);
    if (e < 0 || (size_t)e >= rank_of.size()) return false;
    const long long r = rank_of[(size_t)e];
    if (r <= 0) return false;                             /* the order leaves this expert out */
    const long long a = lo < 0 ? (long long)max_rank + lo + 1 : lo;
    const long long b = hi < 0 ? (long long)max_rank + hi + 1 : hi;
    return a <= r && r <= b;
}

}  /* namespace */

int Recipe::add_text(const std::string& text, const std::string& origin, std::string* why) {
    size_t at = 0;
    int line = 0;
    while (at <= text.size()) {
        size_t nl = text.find('\n', at);
        if (nl == std::string::npos) nl = text.size();
        std::string l = text.substr(at, nl - at);
        at = nl + 1;
        ++line;
        const size_t hash = l.find('#');
        if (hash != std::string::npos) l.resize(hash);
        std::vector<std::string> words;
        size_t i = 0;
        while (i < l.size()) {
            while (i < l.size() && std::isspace((unsigned char)l[i])) ++i;
            const size_t s = i;
            while (i < l.size() && !std::isspace((unsigned char)l[i])) ++i;
            if (i > s) words.push_back(l.substr(s, i - s));
        }
        if (words.empty()) continue;
        const std::string where = origin + ":" + std::to_string(line);
        if (words.size() < 2) {
            if (why) *why = where + ": a rule is PATTERN QUANTISER [key=value ...]";
            return RAD_E_FORMAT;
        }
        RecipeRule r;
        r.pattern = words[0];
        r.quantizer = words[1];
        r.origin = where;
        if (is_rank_pattern(r.pattern) && !rank_rule_ok(r.pattern, where, why)) return RAD_E_FORMAT;
        for (size_t k = 2; k < words.size(); ++k) {
            std::string w;
            if (!add_option(&r, words[k], &w)) {
                if (why) *why = where + ": " + w;
                return RAD_E_FORMAT;
            }
        }
        rules_.push_back(std::move(r));
    }
    return RAD_OK;
}

int Recipe::add_flag(const std::string& spec, std::string* why) {
    const size_t eq = spec.find('=');
    if (eq == std::string::npos || eq == 0) {
        if (why) *why = "--quant '" + spec + "': PATTERN=QUANTISER[:key=value,...]";
        return RAD_E_FORMAT;
    }
    RecipeRule r;
    r.pattern = spec.substr(0, eq);
    r.origin = "--quant";
    if (is_rank_pattern(r.pattern) && !rank_rule_ok(r.pattern, "--quant '" + spec + "'", why))
        return RAD_E_FORMAT;
    const std::string rest = spec.substr(eq + 1);
    const size_t colon = rest.find(':');
    r.quantizer = rest.substr(0, colon);
    if (r.quantizer.empty()) {
        if (why) *why = "--quant '" + spec + "' names no quantiser";
        return RAD_E_FORMAT;
    }
    if (colon != std::string::npos) {
        const std::string opts = rest.substr(colon + 1);
        size_t at = 0;
        while (at <= opts.size()) {
            size_t c = opts.find(',', at);
            if (c == std::string::npos) c = opts.size();
            std::string w;
            if (c > at && !add_option(&r, opts.substr(at, c - at), &w)) {
                if (why) *why = "--quant '" + spec + "': " + w;
                return RAD_E_FORMAT;
            }
            at = c + 1;
        }
    }
    rules_.push_back(std::move(r));
    return RAD_OK;
}

void Recipe::set_ranks(const std::vector<int32_t>& rank_of) {
    rank_of_ = rank_of;
    max_rank_ = 0;
    for (int32_t r : rank_of) max_rank_ = std::max(max_rank_, (int64_t)r);
}

int64_t Recipe::set_ranks_from_traffic(const std::vector<RadFileProfile>& traffic,
                                       int32_t n_trunk, size_t n_expert, int32_t* best) {
    constexpr int32_t kMaxTrafficExpert = 1 << 16;
    size_t wide = n_expert;
    for (const RadFileProfile& p : traffic) {
        if (p.expert < 0 || p.expert >= kMaxTrafficExpert || (n_trunk > 0 && p.layer >= n_trunk))
            continue;
        wide = std::max(wide, (size_t)p.expert + 1);
    }
    std::vector<double> heat(wide, 0.0);
    bool any = false;
    for (const RadFileProfile& p : traffic) {
        if (p.expert < 0 || (size_t)p.expert >= wide || (n_trunk > 0 && p.layer >= n_trunk))
            continue;
        if (!std::isfinite(p.share) || p.share < 0.0f) continue;
        heat[(size_t)p.expert] += p.share;
        if (p.share > 0.0f) any = true;
    }
    std::vector<int32_t> ids(wide);
    for (size_t e = 0; e < wide; ++e) ids[e] = (int32_t)e;
    std::sort(ids.begin(), ids.end(), [&](int32_t x, int32_t y) {
        return heat[(size_t)x] != heat[(size_t)y] ? heat[(size_t)x] > heat[(size_t)y] : x < y;
    });
    rank_of_.assign(wide, 0);
    max_rank_ = 0;
    if (best) *best = -1;
    if (!any) return 0;
    /* All of them, not only the ones with traffic: a left-out expert is unranked, and an
     * unranked expert takes the fallback rule. Zero-traffic experts are the coldest thing a
     * model has, so they belong at the tail of the order, not above the paid rates. */
    for (size_t i = 0; i < ids.size(); ++i) rank_of_[(size_t)ids[i]] = (int32_t)(i + 1);
    max_rank_ = (int64_t)ids.size();
    if (best && !ids.empty()) *best = ids[0];
    return (int64_t)ids.size();
}

const RecipeRule* Recipe::match(const std::string& name) const {
    for (const RecipeRule& r : rules_) {
        if (is_rank_pattern(r.pattern)) {
            if (rank_match(r.pattern, name, rank_of_, max_rank_)) return &r;
            continue;
        }
        if (recipe_glob(r.pattern.c_str(), name.c_str())) return &r;
    }
    return nullptr;
}

int CompiledRule::build(const RecipeRule& r, const Registry& reg, std::string* why) {
    rule = &r;
    const Registry::QuantRow* row = reg.quantizer(r.quantizer);
    if (!row || !row->info) {
        std::string have;
        for (const auto& qr : reg.quantizers())
            if (qr.info) have += std::string(have.empty() ? "" : ", ") + qr.info->name;
        *why = r.origin + ": no quantiser '" + r.quantizer + "' is loaded (" +
               (have.empty() ? std::string("none are -- is $RADIANCE_HOME/quantizers there?")
                             : "loaded: " + have) + ")";
        return RAD_E_NOTFOUND;
    }
    q = row->info;
    keys.reserve(r.options.size());
    vals.reserve(r.options.size());
    for (const auto& [k, v] : r.options) {
        const RadQuantOption* opt = nullptr;
        for (int i = 0; i < q->n_options; ++i)
            if (k == q->options[i].key) opt = &q->options[i];
        if (!opt) {
            std::string takes;
            for (int i = 0; i < q->n_options; ++i)
                takes += std::string(i ? ", " : "") + q->options[i].key;
            *why = r.origin + ": " + q->name + " takes no option '" + k + "' (it takes " + takes +
                   ")";
            return RAD_E_INVAL;
        }
        char* end = nullptr;
        errno = 0;
        if (opt->type == RAD_P_INT) {
            const long long x = std::strtoll(v.c_str(), &end, 10);
            if (v.empty() || !end || *end || errno == ERANGE) {
                *why = r.origin + ": " + k + "=" + v + " is not a whole number";
                return RAD_E_INVAL;
            }
            keys.push_back(k);
            vals.push_back(v);
            params.push_back(RAD_INT(nullptr, x));
        } else if (opt->type == RAD_P_F64) {
            const double x = std::strtod(v.c_str(), &end);
            if (v.empty() || !end || *end || errno == ERANGE || !std::isfinite(x)) {
                *why = r.origin + ": " + k + "=" + v + " is not a number";
                return RAD_E_INVAL;
            }
            keys.push_back(k);
            vals.push_back(v);
            params.push_back(RAD_F64(nullptr, x));
        } else {
            keys.push_back(k);
            vals.push_back(v);
            params.push_back(RAD_STR(nullptr, nullptr));
        }
    }
    for (size_t i = 0; i < params.size(); ++i) {
        params[i].key = keys[i].c_str();
        if (params[i].kind == RAD_P_STR) params[i].sval = vals[i].c_str();
    }
    return RAD_OK;
}

std::string Recipe::text() const {
    std::string s;
    for (const RecipeRule& r : rules_) {
        s += r.pattern + " " + r.quantizer;
        for (const auto& [k, v] : r.options) s += " " + k + "=" + v;
        s += "\n";
    }
    return s;
}

}  /* namespace rad */
