/* scaling.cpp -- the scale rules of a PEFT adapter_config.json (scaling.h). */
#include "scaling.h"
#include "lora_internal.h"

#include "util/json.h"

#include <cmath>
#include <cstdint>
#include <cstring>

namespace rad {
namespace lora {

int read_adapter_scaling(const Json& cfg, const std::string& where, AdapterScaling* out,
                         std::string* err) {
    *out = AdapterScaling{};
    if (!cfg.contains("r") || !cfg["r"].is_number_integer())
        return fail(err, RAD_E_FORMAT, where + ": no positive integer `r`");
    const int64_t top_r = cfg["r"].get<int64_t>();
    if (top_r <= 0 || top_r > INT32_MAX)
        return fail(err, RAD_E_FORMAT, where + ": no positive integer `r`");
    if (!cfg.contains("lora_alpha") || !cfg["lora_alpha"].is_number())
        return fail(err, RAD_E_FORMAT, where + ": no numeric `lora_alpha`");
    const double top_alpha = cfg["lora_alpha"].get<double>();
    if (!std::isfinite(top_alpha))
        return fail(err, RAD_E_FORMAT, where + ": `lora_alpha` is not a finite number");
    out->r = top_r;
    out->alpha = top_alpha;
    out->rslora = cfg.contains("use_rslora") && cfg["use_rslora"].is_boolean() &&
                  cfg["use_rslora"].get<bool>();
    /* PEFT's get_pattern_key: a key matches a module whose name ends in it on a dot boundary,
     * `(.*\.)?(key)$` from the start of the name, and the first matching key in the file's order
     * wins. */
    for (const char* which : { "rank_pattern", "alpha_pattern" }) {
        if (!cfg.contains(which) || cfg[which].is_null()) continue;
        if (!cfg[which].is_object())
            return fail(err, RAD_E_FORMAT, where + ": " + which + " is not an object");
        if (cfg[which].size() > 1024)
            return fail(err, RAD_E_FORMAT, where + ": " + which + " has more than 1024 entries");
        for (auto it = cfg[which].begin(); it != cfg[which].end(); ++it) {
            if (!it.value().is_number())
                return fail(err, RAD_E_FORMAT, where + ": " + which + "[" + it.key() +
                                                   "] is not a number");
            AdapterScaling::Pattern p;
            p.key = it.key();
            if (p.key.size() > 256)
                return fail(err, RAD_E_FORMAT, where + ": " + which + " key exceeds 256 bytes");
            /* Reject catastrophic backtracking constructs (backreferences, lookarounds, unbalanced
             * parens/brackets, nested quantifiers, quantified alternations, chained wildcards,
             * adjacent quantifiers, or large/excessive quantifiers) before handing untrusted
             * adapter_config.json patterns to std::regex. */
            bool unsafe_re = false;
            int total_quant = 0;
            int wildcard_quant = 0;
            bool in_class = false;
            bool prev_dot = false;
            bool prev_quant = false;
            bool prev_lazy = false;
            struct Grp { bool has_quant = false; bool has_alt = false; };
            std::vector<Grp> grps;
            for (size_t k = 0; k < p.key.size() && !unsafe_re; ++k) {
                const char ch = p.key[k];
                if (ch == '\\') {
                    if (!in_class && k + 1 < p.key.size() && p.key[k + 1] >= '1' && p.key[k + 1] <= '9')
                        unsafe_re = true;
                    ++k;
                    prev_dot = false;
                    prev_quant = false;
                    prev_lazy = false;
                    continue;
                }
                if (in_class) {
                    if (ch == ']') in_class = false;
                    prev_dot = false;
                    prev_quant = false;
                    prev_lazy = false;
                    continue;
                }
                if (ch == '[') {
                    in_class = true;
                    prev_dot = false;
                    prev_quant = false;
                    prev_lazy = false;
                    continue;
                }
                if (ch == '(') {
                    grps.push_back(Grp{});
                    if (grps.size() > 16) unsafe_re = true;
                    if (k + 1 < p.key.size() && p.key[k + 1] == '?') {
                        /* Only allow non-capturing `(?:`; reject lookarounds / extensions. */
                        if (k + 2 < p.key.size() && p.key[k + 2] == ':') k += 2;
                        else unsafe_re = true;
                    }
                    prev_dot = false;
                    prev_quant = false;
                    prev_lazy = false;
                } else if (ch == ')') {
                    if (grps.empty()) { unsafe_re = true; break; }
                    const Grp g = grps.back();
                    grps.pop_back();
                    const bool next_quant = k + 1 < p.key.size() &&
                        (p.key[k + 1] == '*' || p.key[k + 1] == '+' || p.key[k + 1] == '?' || p.key[k + 1] == '{');
                    if (next_quant && (g.has_quant || g.has_alt))
                        unsafe_re = true;
                    if (g.has_quant && !grps.empty()) grps.back().has_quant = true;
                    if (g.has_alt && !grps.empty()) grps.back().has_alt = true;
                    prev_dot = false;
                    prev_quant = false;
                    prev_lazy = false;
                } else if (ch == '|') {
                    if (!grps.empty()) grps.back().has_alt = true;
                    prev_dot = false;
                    prev_quant = false;
                    prev_lazy = false;
                } else if (ch == '*' || ch == '+' || ch == '?' || ch == '{') {
                    /* A single trailing `?` after a quantifier is a lazy modifier, not stacked. */
                    if (ch == '?' && prev_quant && !prev_lazy) {
                        prev_lazy = true;
                        prev_dot = false;
                        continue;
                    }
                    if (prev_quant) { unsafe_re = true; break; }
                    ++total_quant;
                    if (total_quant > 16) { unsafe_re = true; break; }
                    if (prev_dot && (ch == '*' || ch == '+' || ch == '{')) {
                        if (++wildcard_quant > 3) { unsafe_re = true; break; }
                    }
                    if (ch == '{') {
                        size_t j = k + 1;
                        int lo = 0, hi = 0;
                        bool has_lo = false, has_comma = false, has_hi = false;
                        while (j < p.key.size() && p.key[j] >= '0' && p.key[j] <= '9') {
                            has_lo = true;
                            lo = lo * 10 + (p.key[j] - '0');
                            if (lo > 64) { unsafe_re = true; break; }
                            ++j;
                        }
                        if (!unsafe_re && j < p.key.size() && p.key[j] == ',') {
                            has_comma = true;
                            ++j;
                            while (j < p.key.size() && p.key[j] >= '0' && p.key[j] <= '9') {
                                has_hi = true;
                                hi = hi * 10 + (p.key[j] - '0');
                                if (hi > 64) { unsafe_re = true; break; }
                                ++j;
                            }
                        }
                        if (unsafe_re || !has_lo || j >= p.key.size() || p.key[j] != '}' ||
                            (has_comma && has_hi && hi < lo)) {
                            unsafe_re = true;
                            break;
                        }
                        k = j;
                    }
                    if (!grps.empty()) grps.back().has_quant = true;
                    prev_dot = false;
                    prev_quant = true;
                    prev_lazy = false;
                } else {
                    prev_dot = (ch == '.');
                    prev_quant = false;
                    prev_lazy = false;
                }
            }
            if (in_class || !grps.empty()) unsafe_re = true;
            if (unsafe_re)
                return fail(err, RAD_E_FORMAT, where + ": " + which + " key '" + p.key +
                                                   "' contains nested quantifiers or backreferences");
            try {
                p.re = std::regex("(.*\\.)?(" + p.key + ")$", std::regex::ECMAScript);
            } catch (const std::regex_error& e) {
                return fail(err, RAD_E_FORMAT, where + ": " + which + " key '" + p.key +
                                                   "' is not a regex this engine reads (" + e.what() + ")");
            }
            p.v = it.value().get<double>();
            if (!std::isfinite(p.v))
                return fail(err, RAD_E_FORMAT, where + ": " + which + "[" + p.key +
                                                   "] is not a finite number");
            if (!std::strcmp(which, "rank_pattern")) {
                if (!it.value().is_number_integer() || p.v <= 0 || p.v > (double)INT32_MAX)
                    return fail(err, RAD_E_FORMAT, where + ": rank_pattern[" + p.key +
                                                       "] is not a positive integer");
                out->rank_pattern.push_back(std::move(p));
            } else {
                out->alpha_pattern.push_back(std::move(p));
            }
        }
    }
    return RAD_OK;
}

int64_t AdapterScaling::rank_of(const std::string& name) const {
    for (const Pattern& p : rank_pattern)
        if (std::regex_match(name, p.re)) return (int64_t)p.v;
    return r;
}

double AdapterScaling::alpha_of(const std::string& name) const {
    for (const Pattern& p : alpha_pattern)
        if (std::regex_match(name, p.re)) return p.v;
    return alpha;
}

double AdapterScaling::scale(double a, int64_t rank) const {
    return rslora ? a / std::sqrt((double)rank) : a / (double)rank;
}

}  /* namespace lora */
}  /* namespace rad */
