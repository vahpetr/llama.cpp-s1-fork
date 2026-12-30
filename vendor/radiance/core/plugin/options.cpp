/* options.cpp -- plugin options: declaration checks, value parsing, and resolution against the
 * settings radiance.yaml gave. See options.h.
 */
#include "plugin/options.h"
#include "plugin/registry.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <set>

namespace rad {

const char* option_type_name(int type) {
    switch (type) {
        case RAD_OPT_BOOL:   return "bool";
        case RAD_OPT_INT:    return "int";
        case RAD_OPT_FLOAT:  return "float";
        case RAD_OPT_ENUM:   return "enum";
        case RAD_OPT_STRING: return "string";
        default:             return "unknown";
    }
}

std::string option_domain(const OptionSpec& s) {
    switch (s.type) {
        case RAD_OPT_BOOL:   return "true | false";
        case RAD_OPT_INT:    return "a whole number";
        case RAD_OPT_FLOAT:  return "a number";
        case RAD_OPT_ENUM:   return join(s.values, " | ");
        default:             return "text";
    }
}

bool parse_option_value(const OptionSpec& spec, const std::string& text, OptionValue* out,
                        std::string* why) {
    OptionValue v;
    switch (spec.type) {
        case RAD_OPT_BOOL:
            if (text == "true" || text == "True" || text == "TRUE")        v.i = 1;
            else if (text == "false" || text == "False" || text == "FALSE") v.i = 0;
            else { *why = "takes true or false, not '" + text + "'"; return false; }
            break;
        case RAD_OPT_INT: {
            char* end = nullptr;
            errno = 0;
            const long long n = std::strtoll(text.c_str(), &end, 10);
            if (text.empty() || *end || errno == ERANGE) {
                *why = "takes a whole number, not '" + text + "'";
                return false;
            }
            v.i = n;
            break;
        }
        case RAD_OPT_FLOAT: {
            char* end = nullptr;
            errno = 0;
            const double d = std::strtod(text.c_str(), &end);
            if (text.empty() || *end || errno == ERANGE || !std::isfinite(d)) {
                *why = "takes a number, not '" + text + "'";
                return false;
            }
            v.f = d;
            break;
        }
        case RAD_OPT_ENUM:
            if (std::find(spec.values.begin(), spec.values.end(), text) == spec.values.end()) {
                *why = "takes " + join(spec.values, ", ") + ", not '" + text + "'";
                return false;
            }
            v.s = text;
            break;
        case RAD_OPT_STRING:
            v.s = text;
            break;
        default:
            *why = "has an unknown type";
            return false;
    }
    *out = std::move(v);
    return true;
}

namespace {

bool key_ok(const std::string& k) {
    if (k.empty()) return false;
    for (size_t i = 0; i < k.size(); ++i) {
        const char c = k[i];
        const bool alnum = (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9');
        if (!alnum && !(c == '-' && i > 0)) return false;
    }
    return true;
}

}  /* namespace */

std::string check_option_specs(const std::vector<OptionSpec>& specs) {
    std::set<std::string> seen;
    for (const OptionSpec& s : specs) {
        if (!key_ok(s.key))
            return "option '" + s.key + "' is not a key: lower case letters, digits and '-', "
                   "starting with a letter or digit";
        if (!seen.insert(s.key).second) return "option '" + s.key + "' is declared twice";
        if (s.type < RAD_OPT_BOOL || s.type > RAD_OPT_STRING)
            return "option '" + s.key + "' has type " + std::to_string(s.type) +
                   ", which is not one of the RAD_OPT_ types";
        if (s.type == RAD_OPT_ENUM) {
            if (s.values.empty()) return "enum option '" + s.key + "' declares no values";
            std::set<std::string> vs;
            for (const std::string& v : s.values) {
                if (v.empty()) return "enum option '" + s.key + "' declares an empty value";
                if (!vs.insert(v).second)
                    return "enum option '" + s.key + "' declares the value '" + v + "' twice";
            }
        } else if (!s.values.empty()) {
            return std::string(option_type_name(s.type)) + " option '" + s.key +
                   "' declares values; only an enum takes them";
        }
        OptionValue v;
        std::string why;
        if (!parse_option_value(s, s.deflt, &v, &why))
            return "option '" + s.key + "' has the default '" + s.deflt +
                   "', which is not a value of it (it " + why + ")";
    }
    return "";
}

bool same_option_values(const PluginOptionSettings& a, const PluginOptionSettings& b) {
    if (a.size() != b.size()) return false;
    for (auto ia = a.begin(), ib = b.begin(); ia != a.end(); ++ia, ++ib) {
        if (ia->first != ib->first || ia->second.size() != ib->second.size()) return false;
        for (auto ja = ia->second.begin(), jb = ib->second.begin(); ja != ia->second.end();
             ++ja, ++jb)
            if (ja->first != jb->first || ja->second.value != jb->second.value) return false;
    }
    return true;
}

/* ------------------------------------------------------------------ resolved sets */

const std::vector<ResolvedOption>* ResolvedPluginOptions::of(const std::string& plugin) const {
    auto it = by_plugin_.find(plugin);
    return it == by_plugin_.end() ? nullptr : &it->second;
}

const Geometry* ResolvedPluginOptions::params(const std::string& plugin) const {
    auto it = plain_.find(plugin);
    return it == plain_.end() ? nullptr : &it->second;
}

namespace {

void put(Geometry* g, const std::string& key, const ResolvedOption& o) {
    switch (o.spec.type) {
        case RAD_OPT_BOOL:
        case RAD_OPT_INT:   g->set_i(key, o.value.i); break;
        case RAD_OPT_FLOAT: g->set_f(key, o.value.f); break;
        default:            g->set_s(key, o.value.s); break;
    }
}

}  /* namespace */

void ResolvedPluginOptions::add_to(const std::string& plugin, Geometry* g) const {
    const std::vector<ResolvedOption>* os = of(plugin);
    if (!os) return;
    for (const ResolvedOption& o : *os) put(g, RAD_OPTION_PARAM_PREFIX + o.spec.key, o);
}

/* The path of the plugin level of a setting's path: "models.m.plugin-options.p.k" -> "...p". */
static std::string plugin_path(const PluginOptionSetting& s, const std::string& key) {
    const std::string tail = "." + key;
    if (s.path.size() > tail.size() && s.path.compare(s.path.size() - tail.size(), tail.size(), tail) == 0)
        return s.path.substr(0, s.path.size() - tail.size());
    return s.path;
}

int resolve_plugin_options(const std::vector<PluginOptionSchema>& declared,
                           const PluginOptionSettings& settings, ResolvedPluginOptions* out) {
    std::map<std::string, const PluginOptionSchema*> by_name;
    std::vector<std::string> names;
    for (const PluginOptionSchema& d : declared) {
        if (d.options.empty()) continue;
        if (by_name.emplace(d.plugin, &d).second) names.push_back(d.plugin);
    }
    std::sort(names.begin(), names.end());

    /* Every setting is checked before anything is built, so a refusal leaves *out as it was. */
    for (const auto& [plugin, keys] : settings) {
        if (keys.empty()) continue;
        const auto d = by_name.find(plugin);
        if (d == by_name.end()) {
            const auto& first = keys.begin()->second;
            const std::string near = suggest(plugin, names);
            RAD_ERR("%s: %s: '%s' is not a plugin that declares options%s%s", first.where.c_str(),
                    plugin_path(first, keys.begin()->first).c_str(), plugin.c_str(),
                    near.empty() ? "" : (" (did you mean " + near + "?)").c_str(),
                    names.empty() ? "; none of the loaded plugins declares any"
                                  : ("; those that do: " + join(names)).c_str());
            return RAD_E_INVAL;
        }
        std::vector<std::string> known;
        for (const OptionSpec& s : d->second->options) known.push_back(s.key);
        for (const auto& [key, set] : keys) {
            const auto spec = std::find_if(d->second->options.begin(), d->second->options.end(),
                                           [&](const OptionSpec& s) { return s.key == key; });
            if (spec == d->second->options.end()) {
                const std::string near = suggest(key, known);
                RAD_ERR("%s: %s is not an option of plugin '%s'%s; it declares: %s",
                        set.where.c_str(), set.path.c_str(), plugin.c_str(),
                        near.empty() ? "" : (" (did you mean " + near + "?)").c_str(),
                        join(known).c_str());
                return RAD_E_INVAL;
            }
            OptionValue v;
            std::string why;
            if (!parse_option_value(*spec, set.value, &v, &why)) {
                RAD_ERR("%s: %s %s", set.where.c_str(), set.path.c_str(), why.c_str());
                return RAD_E_INVAL;
            }
        }
    }

    ResolvedPluginOptions r;
    for (const std::string& plugin : names) {
        const PluginOptionSchema& d = *by_name[plugin];
        const auto given = settings.find(plugin);
        std::vector<ResolvedOption>& list = r.by_plugin_[plugin];
        Geometry& plain = r.plain_[plugin];
        for (const OptionSpec& spec : d.options) {
            ResolvedOption o;
            o.spec = spec;
            const PluginOptionSetting* set = nullptr;
            if (given != settings.end()) {
                auto k = given->second.find(spec.key);
                if (k != given->second.end()) set = &k->second;
            }
            std::string why;
            o.text = set ? set->value : spec.deflt;
            parse_option_value(spec, o.text, &o.value, &why);   /* checked above, and at load */
            o.set = set != nullptr;
            o.per_model = set && set->per_model;
            o.source = set ? set->where + " (" + set->path + ")" : "default";
            put(&plain, spec.key, o);
            list.push_back(std::move(o));
        }
    }
    *out = std::move(r);
    return RAD_OK;
}

std::vector<std::string> describe_plugin_options(const ResolvedPluginOptions& r) {
    std::vector<std::string> lines;
    for (const auto& [plugin, list] : r.all()) {
        std::string l = plugin + ":";
        for (size_t i = 0; i < list.size(); ++i) {
            const ResolvedOption& o = list[i];
            const char* level = !o.set ? "default" : o.per_model ? "model" : "server-wide";
            l += (i ? ", " : " ") + o.spec.key + "=" + o.text + " (" + level + ")";
        }
        lines.push_back(std::move(l));
    }
    return lines;
}

}  /* namespace rad */
