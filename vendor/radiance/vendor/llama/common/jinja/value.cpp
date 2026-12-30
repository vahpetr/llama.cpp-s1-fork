#include "runtime.h"
#include "unicode.h"
#include "value.h"

// for converting from JSON to jinja values
#include "util/json.h"

#include <sstream>
#include <string>
#include <cctype>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_set>
#include <vector>
#include <optional>
#include <algorithm>

#define FILENAME "jinja-value"

namespace jinja {

static constexpr size_t kMaxStringBytes = 64ull << 20;
static constexpr int    kMaxRecurseDepth = 128;

static bool value_has_input(const value & val, int depth = 0) {
    if (!val || depth > kMaxRecurseDepth) return false;
    if (is_val<value_string>(val)) {
        for (const auto & p : val->val_str.parts) {
            if (p.is_input) return true;
        }
        return false;
    }
    if (is_val<value_array>(val)) {
        for (const auto & item : val->val_arr) {
            if (value_has_input(item, depth + 1)) return true;
        }
        return false;
    }
    if (is_val<value_object>(val)) {
        for (const auto & pair : val->val_obj) {
            if (value_has_input(pair.first, depth + 1) ||
                value_has_input(pair.second, depth + 1)) return true;
        }
        return false;
    }
    return false;
}

// func_args method implementations

value func_args::get_kwarg(const std::string & key, value default_val) const {
    for (const auto & arg : args) {
        if (is_val<value_kwarg>(arg)) {
            auto * kwarg = cast_val<value_kwarg>(arg);
            if (kwarg->key == key) {
                return kwarg->val;
            }
        }
    }
    return default_val;
}

value func_args::get_kwarg_or_pos(const std::string & key, size_t pos) const {
    value val = get_kwarg(key, mk_val<value_undefined>());

    if (val->is_undefined() && pos < count() && !is_val<value_kwarg>(args[pos])) {
        return args[pos];
    }

    return val;
}

value func_args::get_pos(size_t pos) const {
    if (count() > pos) {
        return args[pos];
    }
    throw raised_exception("Function '" + func_name + "' expected at least " + std::to_string(pos + 1) + " arguments, got " + std::to_string(count()));
}

value func_args::get_pos(size_t pos, value default_val) const {
    if (count() > pos) {
        return args[pos];
    }
    return default_val;
}

void func_args::push_back(const value & val) {
    args.push_back(val);
}

void func_args::push_front(const value & val) {
    args.insert(args.begin(), val);
}

const std::vector<value> & func_args::get_args() const {
    return args;
}

/**
 * Function that mimics Python's array slicing.
 */
template<typename T>
static T slice(const T & array, int64_t start, int64_t stop, int64_t step = 1) {
    int64_t len = static_cast<int64_t>(array.size());
    int64_t direction = (step > 0) ? 1 : ((step < 0) ? -1 : 0);
    int64_t start_val = 0;
    int64_t stop_val = 0;
    if (direction >= 0) {
        start_val = start;
        if (start_val < 0) {
            start_val = std::max(len + start_val, (int64_t)0);
        } else {
            start_val = std::min(start_val, len);
        }

        stop_val = stop;
        if (stop_val < 0) {
            stop_val = std::max(len + stop_val, (int64_t)0);
        } else {
            stop_val = std::min(stop_val, len);
        }
    } else {
        start_val = len - 1;
        if (start_val < 0) {
            start_val = std::max(len + start_val, (int64_t)-1);
        } else {
            start_val = std::min(start_val, len - 1);
        }

        stop_val = -1;
        if (stop_val < -1) {
            stop_val = std::max(len + stop_val, (int64_t)-1);
        } else {
            stop_val = std::min(stop_val, len - 1);
        }
    }
    T result;
    if (direction == 0) {
        return result;
    }
    const __int128 span = direction > 0
        ? (__int128)stop_val - start_val
        : (__int128)start_val - stop_val;
    const __int128 abs_step = step > 0 ? (__int128)step : -(__int128)step;
    const int64_t count = span > 0 ? (int64_t)((span + abs_step - 1) / abs_step) : 0;
    for (int64_t k = 0; k < count; ++k) {
        const __int128 idx = (__int128)start_val + (__int128)k * step;
        if (idx >= 0 && idx < len) {
            result.push_back(array[static_cast<size_t>(idx)]);
        }
    }
    return result;
}

template<typename T>
static value empty_value_fn(const func_args &) {
    if constexpr (std::is_same_v<T, value_int>) {
        return mk_val<T>(0);
    } else if constexpr (std::is_same_v<T, value_float>) {
        return mk_val<T>(0.0);
    } else if constexpr (std::is_same_v<T, value_bool>) {
        return mk_val<T>(false);
    } else {
        return mk_val<T>();
    }
}
template<typename T>
static value test_type_fn(const func_args & args) {
    args.ensure_count(1);
    bool is_type = is_val<T>(args.get_pos(0));
    JJ_DEBUG("test_type_fn: type=%s result=%d", typeid(T).name(), is_type ? 1 : 0);
    return mk_val<value_bool>(is_type);
}
template<typename T, typename U>
static value test_type_fn(const func_args & args) {
    args.ensure_count(1);
    bool is_type = is_val<T>(args.get_pos(0)) || is_val<U>(args.get_pos(0));
    JJ_DEBUG("test_type_fn: type=%s or %s result=%d", typeid(T).name(), typeid(U).name(), is_type ? 1 : 0);
    return mk_val<value_bool>(is_type);
}
template<typename T, typename U, typename V>
static value test_type_fn(const func_args & args) {
    args.ensure_count(1);
    bool is_type = is_val<T>(args.get_pos(0)) || is_val<U>(args.get_pos(0)) || is_val<V>(args.get_pos(0));
    JJ_DEBUG("test_type_fn: type=%s, %s or %s result=%d", typeid(T).name(), typeid(U).name(), typeid(V).name(), is_type ? 1 : 0);
    return mk_val<value_bool>(is_type);
}
template<value_compare_op op>
static value test_compare_fn(const func_args & args) {
    args.ensure_count(2, 2);
    return mk_val<value_bool>(value_compare(args.get_pos(0), args.get_pos(1), op));
}

static void append_codepoint_as_ascii_json_escape(std::string & out, uint32_t codepoint) {
    auto append_u16 = [&out](uint32_t value) {
        char buf[8];
        snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(value));
        out += buf;
    };

    if (codepoint <= 0xFFFF) {
        append_u16(codepoint);
        return;
    }

    codepoint -= 0x10000;
    append_u16(0xD800 + ((codepoint >> 10) & 0x3FF));
    append_u16(0xDC00 + (codepoint & 0x3FF));
}

static std::string json_ensure_ascii_preserving_format(const std::string & json_str) {
    std::string output;
    output.reserve(json_str.size());

    bool in_string = false;
    bool escaped = false;

    for (size_t pos = 0; pos < json_str.size();) {
        const char ch = json_str[pos];
        if (!in_string) {
            output.push_back(ch);
            if (ch == '"') {
                in_string = true;
            }
            ++pos;
            continue;
        }

        if (escaped) {
            output.push_back(ch);
            escaped = false;
            ++pos;
            continue;
        }

        if (ch == '\\') {
            output.push_back(ch);
            escaped = true;
            ++pos;
            continue;
        }

        if (ch == '"') {
            output.push_back(ch);
            in_string = false;
            ++pos;
            continue;
        }

        const unsigned char uch = static_cast<unsigned char>(ch);
        if (uch < 0x80) {
            output.push_back(ch);
            ++pos;
            continue;
        }

        auto parsed = common_parse_utf8_codepoint(json_str, pos);
        if (parsed.status != utf8_parse_result::SUCCESS) {
            output += "\\ufffd";
            ++pos;
            continue;
        }

        append_codepoint_as_ascii_json_escape(output, parsed.codepoint);
        pos += parsed.bytes_consumed;
    }

    return output;
}

static value tojson(const func_args & args) {
    args.ensure_count(1, 5);
    value val_ascii      = args.get_kwarg_or_pos("ensure_ascii", 1);
    value val_indent     = args.get_kwarg_or_pos("indent",       2);
    value val_separators = args.get_kwarg_or_pos("separators",   3);
    value val_sort       = args.get_kwarg_or_pos("sort_keys",    4);
    int indent = -1;
    if (args.ctx.is_get_stats) {
        // mark as used (recursively) for stats
        auto val_input = args.get_pos(0);
        value_t::stats_t::mark_used(const_cast<value&>(val_input), true);
    }
    if (is_val<value_int>(val_indent)) {
        const int64_t raw = val_indent->as_int();
        if (raw > 64) {
            throw raised_exception("tojson: indent exceeds maximum (64)");
        }
        indent = raw < -1 ? -1 : static_cast<int>(raw);
    }
    const bool sort_keys = val_sort->as_bool(); // undefined == false
    const bool ensure_ascii = val_ascii->as_bool(); // undefined == false
    auto separators = (is_val<value_array>(val_separators) ? val_separators : mk_val<value_array>())->as_array();
    std::string item_sep = separators.size() > 0 ? separators[0]->as_string().str() : (indent < 0 ? ", " : ",");
    std::string key_sep = separators.size() > 1 ? separators[1]->as_string().str() : ": ";
    std::string json_str = value_to_json(args.get_pos(0), indent, item_sep, key_sep, sort_keys);
    if (ensure_ascii) {
        json_str = json_ensure_ascii_preserving_format(json_str);
    }
    auto res = mk_val<value_string>(json_str);
    if (value_has_input(args.get_pos(0))) {
        res->val_str.mark_input();
    }
    return res;
}

/* jinja2's min()/max() over a sequence: the smallest (largest) ITEM, compared by `attribute`
 * where one is given, and undefined for an empty sequence. `case_sensitive` is accepted and
 * ignored, exactly as `sort` above it does. */
template<value_compare_op op>
static value minmax_fn(const func_args & args) {
    args.ensure_count(1, 3);
    if (!is_val<value_array>(args.get_pos(0))) {
        throw raised_exception("min/max: first argument must be an array");
    }
    value val       = args.get_pos(0);
    value attribute = args.get_kwarg_or_pos("attribute", 2);
    const bool attr_is_int = is_val<value_int>(attribute);
    const int64_t attr_int = attr_is_int ? attribute->as_int() : 0;
    const std::vector<value> arr = val->as_array();   // copy, as sort does
    if (arr.empty()) {
        return mk_val<value_undefined>();
    }
    auto key = [&](const value & v) -> value {
        if (attribute->is_undefined()) {
            return v;
        }
        if (attr_is_int && is_val<value_array>(v)) {
            return v->at(attr_int);
        }
        if (!attr_is_int && is_val<value_object>(v)) {
            return v->at(attribute);
        }
        throw raised_exception("min/max: unsupported object attribute comparison on " + v->type());
    };
    value best = arr[0];
    for (size_t i = 1; i < arr.size(); ++i) {
        if (value_compare(key(arr[i]), key(best), op)) {
            best = arr[i];
        }
    }
    return best;
}

/* jinja2's unique() over a sequence: the first occurrence of each item, in order, compared by
 * `attribute` where one is given. Strings compare lowercased unless `case_sensitive` is true
 * (jinja2's default is false). A tuple stays a tuple. */
static value unique_fn(const func_args & args) {
    args.ensure_count(1, 3);
    if (!is_val<value_array>(args.get_pos(0))) {
        throw raised_exception("unique: first argument must be an array");
    }
    value val       = args.get_pos(0);
    value cs        = args.get_kwarg_or_pos("case_sensitive", 1);
    value attribute = args.get_kwarg_or_pos("attribute", 2);
    const bool case_sensitive = !cs->is_undefined() && cs->as_bool();
    const bool attr_is_int = is_val<value_int>(attribute);
    const int64_t attr_int = attr_is_int ? attribute->as_int() : 0;
    const std::vector<value> & arr = val->as_array();
    auto key = [&](const value & v) -> value {
        value k = v;
        if (!attribute->is_undefined()) {
            if (attr_is_int && is_val<value_array>(v)) {
                k = v->at(attr_int);
            } else if (!attr_is_int && is_val<value_object>(v)) {
                k = v->at(attribute);
            } else {
                throw raised_exception("unique: unsupported object attribute comparison on " + v->type());
            }
        }
        if (!case_sensitive && is_val<value_string>(k)) {
            jinja::string low = k->as_string().lowercase();
            return mk_val<value_string>(low);
        }
        return k;
    };
    std::vector<value> keys, out;
    for (const auto & item : arr) {
        value k = key(item);
        bool seen = false;
        for (const auto & have : keys) {
            /* value_compare reads a number against a string as text; jinja2 keeps 1 and "1" apart */
            if (is_val<value_string>(k) == is_val<value_string>(have) &&
                value_compare(k, have, value_compare_op::eq)) {
                seen = true;
                break;
            }
        }
        if (!seen) {
            keys.push_back(std::move(k));
            out.push_back(item);
        }
    }
    return is_val<value_tuple>(val) ? mk_val<value_tuple>(std::move(out)) : mk_val<value_array>(std::move(out));
}

template<bool is_reject>
static value selectattr(const func_args & args) {
    args.ensure_count(2, 4);
    args.ensure_vals<value_array, value_string, value_string, value_string>(true, true, false, false);

    auto arr = args.get_pos(0)->as_array();
    auto attribute = args.get_pos(1);
    auto out = mk_val<value_array>();
    value val_default = mk_val<value_undefined>();

    if (args.count() == 2) {
        // example: array | selectattr("active")
        for (const auto & item : arr) {
            if (!is_val<value_object>(item)) {
                throw raised_exception("selectattr: item is not an object");
            }
            value attr_val = item->at(attribute, val_default);
            bool is_selected = attr_val->as_bool();
            if constexpr (is_reject) is_selected = !is_selected;
            if (is_selected) out->push_back(item);
        }
        return out;

    } else if (args.count() == 3) {
        // example: array | selectattr("equalto", "text")
        // translated to: test_is_equalto(item, "text")
        std::string test_name = args.get_pos(1)->as_string().str();
        value test_val = args.get_pos(2);
        auto & builtins = global_builtins();
        auto it = builtins.find("test_is_" + test_name);
        if (it == builtins.end()) {
            throw raised_exception("selectattr: unknown test '" + test_name + "'");
        }
        auto test_fn = it->second;
        for (const auto & item : arr) {
            func_args test_args(args.ctx);
            test_args.push_back(item); // current object
            test_args.push_back(test_val); // extra argument
            value test_result = test_fn(test_args);
            bool is_selected = test_result->as_bool();
            if constexpr (is_reject) is_selected = !is_selected;
            if (is_selected) out->push_back(item);
        }
        return out;

    } else if (args.count() == 4) {
        // example: array | selectattr("status", "equalto", "active")
        // translated to: test_is_equalto(item.status, "active")
        std::string test_name = args.get_pos(2)->as_string().str();
        auto extra_arg = args.get_pos(3);
        auto & builtins = global_builtins();
        auto it = builtins.find("test_is_" + test_name);
        if (it == builtins.end()) {
            throw raised_exception("selectattr: unknown test '" + test_name + "'");
        }
        auto test_fn = it->second;
        for (const auto & item : arr) {
            if (!is_val<value_object>(item)) {
                throw raised_exception("selectattr: item is not an object");
            }
            value attr_val = item->at(attribute, val_default);
            func_args test_args(args.ctx);
            test_args.push_back(attr_val); // attribute value
            test_args.push_back(extra_arg); // extra argument
            value test_result = test_fn(test_args);
            bool is_selected = test_result->as_bool();
            if constexpr (is_reject) is_selected = !is_selected;
            if (is_selected) out->push_back(item);
        }
        return out;
    } else {
        throw raised_exception("selectattr: invalid number of arguments");
    }

    return out;
}

static value default_value(const func_args & args) {
    args.ensure_count(2, 3);
    value val_check = args.get_kwarg_or_pos("boolean", 2);
    bool check_bool = val_check->as_bool(); // undefined == false
    bool no_value = check_bool
        ? (!args.get_pos(0)->as_bool())
        : (args.get_pos(0)->is_undefined() || args.get_pos(0)->is_none());
    return no_value ? args.get_pos(1) : args.get_pos(0);
}

static value toobject(const func_args & args) {
    auto out = mk_val<value_object>();
    value iter = args.get_pos(0, mk_val<value_undefined>());
    bool iter_first = false;
    if (is_val<value_array>(iter)) {
        iter_first = true;
        for (const auto & it : iter->as_array()) {
            if (is_val<value_array>(it) && it->as_array().size() == 2) {
                auto tuple = it->as_array();
                auto key = tuple[0];
                auto val = tuple[1];
                JJ_DEBUG("namespace/dict: adding key '%s'", key->as_string().str().c_str());
                out->insert(key, val);
            } else {
                throw raised_exception("namespace/dict() iterable argument must consist of tuples, not " + it->type());
            }
        }
    } else if (is_val<value_object>(iter)) {
        iter_first = true;
        for (const auto & pair : iter->as_ordered_object()) {
            JJ_DEBUG("namespace/dict: adding key '%s'", pair.first->as_string().str().c_str());
            out->insert(pair.first, pair.second);
        }
    }
    for (const auto & arg : args.get_args()) {
        if (is_val<value_kwarg>(arg)) {
            auto kwarg = cast_val<value_kwarg>(arg);
            JJ_DEBUG("namespace/dict: adding key '%s'", kwarg->key.c_str());
            out->insert(kwarg->key, kwarg->val);
        } else if (!iter_first) {
            throw raised_exception("namespace/dict() arguments must be kwargs, dict and/or iterable of tuples, not " + arg->type());
        }
        iter_first = false;
    }
    return out;
}

const func_builtins & global_builtins() {
    static const func_builtins builtins = {
        {"raise_exception", [](const func_args & args) -> value {
            args.ensure_vals<value_string>();
            std::string msg = args.get_pos(0)->as_string().str();
            throw raised_exception("Jinja Exception: " + msg);
        }},
        {"dict", toobject},
        {"namespace", toobject},
        {"strftime_now", [](const func_args & args) -> value {
            args.ensure_vals<value_string>();
            std::string format = args.get_pos(0)->as_string().str();
            // get current time (thread-safe localtime_r)
            struct tm tm_buf{};
            const struct tm * tm_ptr = localtime_r(&args.ctx.current_time, &tm_buf);
            char buf[100];
            if (tm_ptr && std::strftime(buf, sizeof(buf), format.c_str(), tm_ptr)) {
                return mk_val<value_string>(std::string(buf));
            } else {
                throw raised_exception("strftime_now: failed to format time");
            }
        }},
        {"range", [](const func_args & args) -> value {
            args.ensure_count(1, 3);
            args.ensure_vals<value_int, value_int, value_int>(true, false, false);

            auto arg0 = args.get_pos(0);
            auto arg1 = args.get_pos(1, mk_val<value_undefined>());
            auto arg2 = args.get_pos(2, mk_val<value_undefined>());

            int64_t start, stop, step;
            if (args.count() == 1) {
                start = 0;
                stop = arg0->as_int();
                step = 1;
            } else if (args.count() == 2) {
                start = arg0->as_int();
                stop = arg1->as_int();
                step = 1;
            } else {
                start = arg0->as_int();
                stop = arg1->as_int();
                step = arg2->as_int();
            }

            auto out = mk_val<value_array>();
            if (step == 0) {
                throw raised_exception("range() step argument must not be zero");
            }
            // RADIANCE: a container template is server-side attacker data, and range() emitted
            // one element per step with no bound: {{ range(4000000000) }} OOMed the process per
            // render. No real chat template counts past a handful; 65536 is far past plausible
            // and small enough that even the join of the whole range is transient, not fatal.
            int64_t count = 0;
            {
                const __int128 span = step > 0 ? (__int128)stop - start : (__int128)start - stop;
                const __int128 abs_step = step > 0 ? step : -(__int128)step;
                if (span > 0) {
                    const __int128 n = (span + abs_step - 1) / abs_step;
                    if (n > 65536) {
                        throw raised_exception("range() would produce more than 65536 values");
                    }
                    count = (int64_t)n;
                }
            }
            for (int64_t k = 0; k < count; ++k) {
                const int64_t val = (int64_t)((__int128)start + (__int128)k * step);
                out->push_back(mk_val<value_int>(val));
            }
            return out;
        }},
        {"tojson", tojson},

        // tests
        {"test_is_boolean", test_type_fn<value_bool>},
        {"test_is_callable", test_type_fn<value_func>},
        {"test_is_odd", [](const func_args & args) -> value {
            args.ensure_vals<value_int>();
            int64_t val = args.get_pos(0)->as_int();
            return mk_val<value_bool>(val % 2 != 0);
        }},
        {"test_is_even", [](const func_args & args) -> value {
            args.ensure_vals<value_int>();
            int64_t val = args.get_pos(0)->as_int();
            return mk_val<value_bool>(val % 2 == 0);
        }},
        {"test_is_false", [](const func_args & args) -> value {
            args.ensure_count(1);
            bool val = is_val<value_bool>(args.get_pos(0)) && !args.get_pos(0)->as_bool();
            return mk_val<value_bool>(val);
        }},
        {"test_is_true", [](const func_args & args) -> value {
            args.ensure_count(1);
            bool val = is_val<value_bool>(args.get_pos(0)) && args.get_pos(0)->as_bool();
            return mk_val<value_bool>(val);
        }},
        {"test_is_divisibleby", [](const func_args & args) -> value {
            args.ensure_vals<value_int, value_int>();
            const int64_t a = args.get_pos(0)->val_int;
            const int64_t b = args.get_pos(1)->val_int;
            if (b == 0) {
                throw raised_exception("divisibleby: division by zero");
            }
            if (a == INT64_MIN && b == -1) {
                return mk_val<value_bool>(true);
            }
            return mk_val<value_bool>(a % b == 0);
        }},
        {"test_is_string", test_type_fn<value_string>},
        {"test_is_integer", test_type_fn<value_int>},
        {"test_is_float", test_type_fn<value_float>},
        {"test_is_number", test_type_fn<value_int, value_float>},
        {"test_is_iterable", test_type_fn<value_array, value_string, value_undefined>},
        {"test_is_sequence", test_type_fn<value_array, value_string, value_undefined>},
        {"test_is_mapping", test_type_fn<value_object>},
        {"test_is_lower", [](const func_args & args) -> value {
            args.ensure_vals<value_string>();
            return mk_val<value_bool>(args.get_pos(0)->val_str.is_lowercase());
        }},
        {"test_is_upper", [](const func_args & args) -> value {
            args.ensure_vals<value_string>();
            return mk_val<value_bool>(args.get_pos(0)->val_str.is_uppercase());
        }},
        {"test_is_none", test_type_fn<value_none>},
        {"test_is_defined", [](const func_args & args) -> value {
            args.ensure_count(1);
            bool res = !args.get_pos(0)->is_undefined();
            JJ_DEBUG("test_is_defined: result=%d", res ? 1 : 0);
            return mk_val<value_bool>(res);
        }},
        {"test_is_undefined", test_type_fn<value_undefined>},
        {"test_is_eq", test_compare_fn<value_compare_op::eq>},
        {"test_is_equalto", test_compare_fn<value_compare_op::eq>},
        {"test_is_ge", test_compare_fn<value_compare_op::ge>},
        {"test_is_gt", test_compare_fn<value_compare_op::gt>},
        {"test_is_greaterthan", test_compare_fn<value_compare_op::gt>},
        {"test_is_lt", test_compare_fn<value_compare_op::lt>},
        {"test_is_lessthan", test_compare_fn<value_compare_op::lt>},
        {"test_is_ne", test_compare_fn<value_compare_op::ne>},
        {"test_is_in", [](const func_args & args) -> value {
            args.ensure_count(2);
            auto needle   = args.get_pos(0);
            auto haystack = args.get_pos(1);
            if (is_val<value_undefined>(haystack)) {
                return mk_val<value_bool>(false);
            }
            if (is_val<value_array>(haystack)) {
                for (const auto & item : haystack->as_array()) {
                    if (*needle == *item) {
                        return mk_val<value_bool>(true);
                    }
                }
                return mk_val<value_bool>(false);
            }
            if (is_val<value_string>(haystack)) {
                if (!is_val<value_string>(needle)) {
                    throw raised_exception("'in' test expects args[1] as string when args[0] is string, got args[1] as " + needle->type());
                }
                return mk_val<value_bool>(
                    haystack->as_string().str().find(needle->as_string().str()) != std::string::npos);
            }
            if (is_val<value_object>(haystack)) {
                return mk_val<value_bool>(haystack->has_key(needle));
            }
            throw raised_exception("'in' test expects iterable as first argument, got " + haystack->type());
        }},
        {"test_is_test", [](const func_args & args) -> value {
            args.ensure_vals<value_string>();
            auto & builtins = global_builtins();
            std::string test_name = args.get_pos(0)->val_str.str();
            auto it = builtins.find("test_is_" + test_name);
            bool res = it != builtins.end();
            return mk_val<value_bool>(res);
        }},
        {"test_is_sameas", [](const func_args & args) -> value {
            // RADIANCE: implement Jinja2's `sameas` (Python `is`) for templates such as
            // Muse Glimmer 1.5 (`d is not sameas false`). Match shared_ptr identity plus
            // Python singleton identity for None and booleans (never `0 is sameas false`).
            args.ensure_count(2);
            const value & a = args.get_pos(0);
            const value & b = args.get_pos(1);
            if (a.get() == b.get()) {
                return mk_val<value_bool>(true);
            }
            if (is_val<value_none>(a) && is_val<value_none>(b)) {
                return mk_val<value_bool>(true);
            }
            if (is_val<value_bool>(a) && is_val<value_bool>(b)) {
                return mk_val<value_bool>(a->as_bool() == b->as_bool());
            }
            return mk_val<value_bool>(false);
        }},
        {"test_is_escaped", [](const func_args & args) -> value {
            (void)args;
            throw not_implemented_exception("escaped test not implemented");
        }},
        {"test_is_filter", [](const func_args & args) -> value {
            (void)args;
            throw not_implemented_exception("filter test not implemented");
        }},
    };
    return builtins;
}


const func_builtins & value_int_t::get_builtins() const {
    static const func_builtins builtins = {
        {"default", default_value},
        {"abs", [](const func_args & args) -> value {
            args.ensure_vals<value_int>();
            int64_t val = args.get_pos(0)->as_int();
            return mk_val<value_int>(val < 0 ? -val : val);
        }},
        {"int", [](const func_args & args) -> value {
            args.ensure_vals<value_int>();
            return mk_val<value_int>(args.get_pos(0)->as_int());
        }},
        {"float", [](const func_args & args) -> value {
            args.ensure_vals<value_int>();
            double val = static_cast<double>(args.get_pos(0)->as_int());
            return mk_val<value_float>(val);
        }},
        {"safe", tojson},
        {"string", tojson},
        {"tojson", tojson},
    };
    return builtins;
}


static std::string float_repr(double val);

string value_float_t::as_string() const {
    return float_repr(val_flt);
}

const func_builtins & value_float_t::get_builtins() const {
    // Python's str() of a float, nan and inf stay as they are (tojson writes NaN and Infinity)
    static const func_handler tostring = [](const func_args & args) -> value {
        args.ensure_vals<value_float>();
        return mk_val<value_string>(args.get_pos(0)->as_string());
    };
    static const func_builtins builtins = {
        {"default", default_value},
        {"abs", [](const func_args & args) -> value {
            args.ensure_vals<value_float>();
            double val = args.get_pos(0)->as_float();
            return mk_val<value_float>(val < 0.0 ? -val : val);
        }},
        {"int", [](const func_args & args) -> value {
            args.ensure_vals<value_float>();
            int64_t val = static_cast<int64_t>(args.get_pos(0)->as_float());
            return mk_val<value_int>(val);
        }},
        {"float", [](const func_args & args) -> value {
            args.ensure_vals<value_float>();
            return mk_val<value_float>(args.get_pos(0)->as_float());
        }},
        {"safe", tostring},
        {"string", tostring},
        {"tojson", tojson},
    };
    return builtins;
}

static bool string_startswith(const std::string & str, const std::string & prefix) {
    if (str.length() < prefix.length()) return false;
    return str.compare(0, prefix.length(), prefix) == 0;
}

static bool string_endswith(const std::string & str, const std::string & suffix) {
    if (str.length() < suffix.length()) return false;
    return str.compare(str.length() - suffix.length(), suffix.length(), suffix) == 0;
}

[[noreturn]] static value string_join_not_implemented(const func_args &) {
    throw not_implemented_exception("String join builtin not implemented");
}

const func_builtins & value_string_t::get_builtins() const {
    static const func_builtins builtins = {
        {"default", default_value},
        {"upper", [](const func_args & args) -> value {
            args.ensure_vals<value_string>();
            jinja::string str = args.get_pos(0)->as_string().uppercase();
            return mk_val<value_string>(str);
        }},
        {"lower", [](const func_args & args) -> value {
            args.ensure_vals<value_string>();
            jinja::string str = args.get_pos(0)->as_string().lowercase();
            return mk_val<value_string>(str);
        }},
        {"strip", [](const func_args & args) -> value {
            value val_input = args.get_pos(0);
            if (!is_val<value_string>(val_input)) {
                throw raised_exception("strip() first argument must be a string");
            }
            value val_chars = args.get_kwarg_or_pos("chars", 1);
            if (val_chars->is_undefined()) {
                return mk_val<value_string>(args.get_pos(0)->as_string().strip(true, true));
            } else {
                return mk_val<value_string>(args.get_pos(0)->as_string().strip(true, true, val_chars->as_string().str()));
            }
        }},
        {"rstrip", [](const func_args & args) -> value {
            args.ensure_vals<value_string>();
            value val_chars = args.get_kwarg_or_pos("chars", 1);
            if (val_chars->is_undefined()) {
                return mk_val<value_string>(args.get_pos(0)->as_string().strip(false, true));
            } else {
                return mk_val<value_string>(args.get_pos(0)->as_string().strip(false, true, val_chars->as_string().str()));
            }
        }},
        {"lstrip", [](const func_args & args) -> value {
            args.ensure_vals<value_string>();
            value val_chars = args.get_kwarg_or_pos("chars", 1);
            if (val_chars->is_undefined()) {
                return mk_val<value_string>(args.get_pos(0)->as_string().strip(true, false));
            } else {
                return mk_val<value_string>(args.get_pos(0)->as_string().strip(true, false, val_chars->as_string().str()));
            }
        }},
        {"title", [](const func_args & args) -> value {
            args.ensure_vals<value_string>();
            jinja::string str = args.get_pos(0)->as_string().titlecase();
            return mk_val<value_string>(str);
        }},
        {"capitalize", [](const func_args & args) -> value {
            args.ensure_vals<value_string>();
            jinja::string str = args.get_pos(0)->as_string().capitalize();
            return mk_val<value_string>(str);
        }},
        {"length", [](const func_args & args) -> value {
            args.ensure_vals<value_string>();
            jinja::string str = args.get_pos(0)->as_string();
            return mk_val<value_int>(str.length());
        }},
        {"startswith", [](const func_args & args) -> value {
            args.ensure_vals<value_string, value_string>();
            std::string str = args.get_pos(0)->as_string().str();
            std::string prefix = args.get_pos(1)->as_string().str();
            return mk_val<value_bool>(string_startswith(str, prefix));
        }},
        {"endswith", [](const func_args & args) -> value {
            args.ensure_vals<value_string, value_string>();
            std::string str = args.get_pos(0)->as_string().str();
            std::string suffix = args.get_pos(1)->as_string().str();
            return mk_val<value_bool>(string_endswith(str, suffix));
        }},
        /* str.format with positional fields: "{}" (auto-numbered), "{0}", and "{{" / "}}" for
         * the braces. Names, attribute access and format specs are refused by name, not guessed
         * at. Preserves jinja::string per-part is_input taint and enforces the 64 MiB output cap. */
        {"format", [](const func_args & args) -> value {
            value val_input = args.get_pos(0);
            if (!is_val<value_string>(val_input)) {
                throw raised_exception("format() first argument must be a string");
            }
            constexpr size_t kMaxFormatBytes = 64ull * 1024 * 1024;
            const jinja::string fmt_js = val_input->as_string();
            std::string fmt;
            std::vector<uint8_t> fmt_taint;
            fmt.reserve(fmt_js.length());
            fmt_taint.reserve(fmt_js.length());
            for (const auto & p : fmt_js.parts) {
                fmt.append(p.val);
                fmt_taint.insert(fmt_taint.end(), p.val.size(), p.is_input ? 1u : 0u);
            }
            const size_t n_args = args.count() - 1;
            jinja::string out;
            size_t out_bytes = 0;
            auto append_lit = [&](char ch, bool is_in) {
                if (out_bytes + 1 > kMaxFormatBytes) {
                    throw std::runtime_error("format() result exceeds 64 MiB limit");
                }
                if (!out.parts.empty() && out.parts.back().is_input == is_in) {
                    out.parts.back().val.push_back(ch);
                } else {
                    out.parts.push_back({is_in, std::string(1, ch)});
                }
                ++out_bytes;
            };
            size_t next_auto = 0;
            for (size_t i = 0; i < fmt.size(); ++i) {
                const char c = fmt[i];
                if (c == '{' && i + 1 < fmt.size() && fmt[i + 1] == '{') {
                    append_lit('{', fmt_taint[i] || fmt_taint[i + 1]);
                    ++i;
                    continue;
                }
                if (c == '}' && i + 1 < fmt.size() && fmt[i + 1] == '}') {
                    append_lit('}', fmt_taint[i] || fmt_taint[i + 1]);
                    ++i;
                    continue;
                }
                if (c == '}') throw raised_exception("format(): single '}' encountered in the string");
                if (c != '{') { append_lit(c, fmt_taint[i] != 0); continue; }
                const size_t close = fmt.find('}', i + 1);
                if (close == std::string::npos)
                    throw raised_exception("format(): expected '}' before end of string");
                const std::string field = fmt.substr(i + 1, close - i - 1);
                size_t idx;
                if (field.empty()) {
                    idx = next_auto++;
                } else if (field.find_first_not_of("0123456789") == std::string::npos) {
                    if (field.size() > 9)
                        throw raised_exception("format(): replacement index " + field + " out of range for positional args");
                    idx = static_cast<size_t>(std::stoull(field));
                } else {
                    throw not_implemented_exception("format(): only positional fields are implemented, got '{" + field + "}'");
                }
                if (idx >= n_args) throw raised_exception("format(): replacement index " + std::to_string(idx) + " out of range for positional args");
                jinja::string arg_js = args.get_pos(idx + 1)->as_string();
                const size_t arg_len = arg_js.length();
                if (arg_len > kMaxFormatBytes || out_bytes > kMaxFormatBytes - arg_len) {
                    throw std::runtime_error("format() result exceeds 64 MiB limit");
                }
                bool brace_tainted = false;
                for (size_t k = i; k <= close; ++k) {
                    if (fmt_taint[k]) { brace_tainted = true; break; }
                }
                if (brace_tainted) arg_js.mark_input();
                out.append(arg_js);
                out_bytes += arg_len;
                i = close;
            }
            return mk_val<value_string>(std::move(out));
        }},
        {"split", [](const func_args & args) -> value {
            args.ensure_count(1, 3);
            value val_input = args.get_pos(0);
            if (!is_val<value_string>(val_input)) {
                throw raised_exception("split() first argument must be a string");
            }
            const std::string str = val_input->as_string().str();
            // FIXME: Support non-specified delimiter (split on consecutive (no leading or trailing) whitespace)
            const std::string delim = (args.count() > 1) ? args.get_pos(1)->as_string().str() : " ";
            if (delim.empty()) {
                throw raised_exception("split(): empty separator");
            }
            int64_t maxsplit = (args.count() > 2) ? args.get_pos(2)->as_int() : -1;
            auto result = mk_val<value_array>();
            size_t start = 0;
            size_t pos = 0;
            while (maxsplit != 0 && (pos = str.find(delim, start)) != std::string::npos) {
                auto piece = mk_val<value_string>(str.substr(start, pos - start));
                piece->val_str.mark_input_based_on(val_input->val_str);
                result->push_back(std::move(piece));
                start = pos + delim.length();
                if (maxsplit > 0) --maxsplit;
            }
            auto res = mk_val<value_string>(str.substr(start));
            res->val_str.mark_input_based_on(val_input->val_str);
            result->push_back(std::move(res));
            return result;
        }},
        {"rsplit", [](const func_args & args) -> value {
            args.ensure_count(1, 3);
            value val_input = args.get_pos(0);
            if (!is_val<value_string>(val_input)) {
                throw raised_exception("rsplit() first argument must be a string");
            }
            const std::string str = val_input->as_string().str();
            // FIXME: Support non-specified delimiter (split on consecutive (no leading or trailing) whitespace)
            const std::string delim = (args.count() > 1) ? args.get_pos(1)->as_string().str() : " ";
            if (delim.empty()) {
                throw raised_exception("rsplit(): empty separator");
            }
            int64_t maxsplit = (args.count() > 2) ? args.get_pos(2)->as_int() : -1;
            auto result = mk_val<value_array>();
            size_t end = str.size();
            while (maxsplit != 0 && end >= delim.length()) {
                const size_t pos = str.rfind(delim, end - delim.length());
                if (pos == std::string::npos) break;
                auto piece = mk_val<value_string>(str.substr(pos + delim.length(), end - (pos + delim.length())));
                piece->val_str.mark_input_based_on(val_input->val_str);
                result->push_back(std::move(piece));
                end = pos;
                if (maxsplit > 0) --maxsplit;
            }
            auto res = mk_val<value_string>(str.substr(0, end));
            res->val_str.mark_input_based_on(val_input->val_str);
            result->push_back(std::move(res));
            result->reverse();
            return result;
        }},
        {"replace", [](const func_args & args) -> value {
            args.ensure_vals<value_string, value_string, value_string, value_int>(true, true, true, false);
            const std::string str = args.get_pos(0)->as_string().str();
            const std::string old_str = args.get_pos(1)->as_string().str();
            const std::string new_str = args.get_pos(2)->as_string().str();
            int64_t count = args.count() > 3 ? args.get_pos(3)->as_int() : -1;
            if (count > 0) {
                throw not_implemented_exception("String replace with count argument not implemented");
            }
            std::string out;
            if (old_str.empty()) {
                if (new_str.size() > 0 && (str.size() + 1) > kMaxStringBytes / new_str.size()) {
                    throw raised_exception("replace(): result exceeds maximum string size");
                }
                if (str.size() + (str.size() + 1) * new_str.size() > kMaxStringBytes) {
                    throw raised_exception("replace(): result exceeds maximum string size");
                }
                out.reserve(str.size() + (str.size() + 1) * new_str.size());
                out.append(new_str);
                for (char ch : str) {
                    out.push_back(ch);
                    out.append(new_str);
                }
            } else {
                out.reserve(str.size());
                size_t cur = 0;
                for (size_t pos = str.find(old_str, cur); pos != std::string::npos; pos = str.find(old_str, cur)) {
                    const size_t add = (pos - cur) + new_str.size();
                    if (add > kMaxStringBytes - out.size()) {
                        throw raised_exception("replace(): result exceeds maximum string size");
                    }
                    out.append(str, cur, pos - cur);
                    out.append(new_str);
                    cur = pos + old_str.length();
                }
                if (str.size() - cur > kMaxStringBytes - out.size()) {
                    throw raised_exception("replace(): result exceeds maximum string size");
                }
                out.append(str, cur, str.size() - cur);
            }
            auto res = mk_val<value_string>(std::move(out));
            res->val_str.mark_input_based_on(args.get_pos(0)->val_str);
            return res;
        }},
        {"int", [](const func_args & args) -> value {
            value val_input   = args.get_pos(0);
            value val_default = args.get_kwarg_or_pos("default", 1);
            value val_base    = args.get_kwarg_or_pos("base",    2);
            const int base = val_base->is_undefined() ? 10 : val_base->as_int();
            if (is_val<value_string>(val_input) == false) {
                throw raised_exception("int() first argument must be a string");
            }
            std::string str = val_input->as_string().str();
            try {
                return mk_val<value_int>(std::stoi(str, nullptr, base));
            } catch (...) {
                return mk_val<value_int>(val_default->is_undefined() ? 0 : val_default->as_int());
            }
        }},
        {"float", [](const func_args & args) -> value {
            args.ensure_vals<value_string>();
            value val_default = args.get_kwarg_or_pos("default", 1);
            std::string str = args.get_pos(0)->as_string().str();
            try {
                return mk_val<value_float>(std::stod(str));
            } catch (...) {
                return mk_val<value_float>(val_default->is_undefined() ? 0.0 : val_default->as_float());
            }
        }},
        {"string", [](const func_args & args) -> value {
            // no-op
            args.ensure_vals<value_string>();
            return mk_val<value_string>(args.get_pos(0)->as_string());
        }},
        {"default", [](const func_args & args) -> value {
            value input = args.get_pos(0);
            if (!is_val<value_string>(input)) {
                throw raised_exception("default() first argument must be a string");
            }
            value default_val = mk_val<value_string>("");
            if (args.count() > 1 && !args.get_pos(1)->is_undefined()) {
                default_val = args.get_pos(1);
            }
            value boolean_val = args.get_kwarg_or_pos("boolean", 2); // undefined == false
            if (input->is_undefined() || (boolean_val->as_bool() && !input->as_bool())) {
                return default_val;
            } else {
                return input;
            }
        }},
        {"slice", [](const func_args & args) -> value {
            args.ensure_count(1, 4);
            args.ensure_vals<value_string, value_int, value_int, value_int>(true, true, false, false);

            auto arg0 = args.get_pos(1);
            auto arg1 = args.get_pos(2, mk_val<value_undefined>());
            auto arg2 = args.get_pos(3, mk_val<value_undefined>());

            int64_t start, stop, step;
            if (args.count() == 1) {
                start = 0;
                stop = arg0->as_int();
                step = 1;
            } else if (args.count() == 2) {
                start = arg0->as_int();
                stop = arg1->as_int();
                step = 1;
            } else {
                start = arg0->as_int();
                stop = arg1->as_int();
                step = arg2->as_int();
            }
            if (step == 0) {
                throw raised_exception("slice step cannot be zero");
            }
            auto input = args.get_pos(0);
            auto sliced = slice(input->as_string().str(), start, stop, step);
            auto res = mk_val<value_string>(sliced);
            res->val_str.mark_input_based_on(input->as_string());
            return res;
        }},
        {"safe", [](const func_args & args) -> value {
            // no-op for now
            args.ensure_vals<value_string>();
            return args.get_pos(0);
        }},
        {"tojson", tojson},
        {"indent", [](const func_args &args) -> value {
            args.ensure_count(1, 4);
            value val_input  = args.get_pos(0);
            value val_width  = args.get_kwarg_or_pos("width", 1);
            const bool first = args.get_kwarg_or_pos("first", 2)->as_bool(); // undefined == false
            const bool blank = args.get_kwarg_or_pos("blank", 3)->as_bool(); // undefined == false
            if (!is_val<value_string>(val_input)) {
                throw raised_exception("indent() first argument must be a string");
            }
            std::string indent;
            if (is_val<value_int>(val_width)) {
                const int64_t w = val_width->as_int();
                if (w > 1024) {
                    throw raised_exception("indent(): width exceeds maximum (1024)");
                }
                if (w > 0) indent.assign(static_cast<size_t>(w), ' ');
            } else if (is_val<value_string>(val_width)) {
                indent = val_width->as_string().str();
                if (indent.size() > 1024) {
                    throw raised_exception("indent(): prefix exceeds maximum length (1024)");
                }
            } else {
                indent = "    ";
            }
            std::string indented;
            std::string input = val_input->as_string().str();
            std::istringstream iss = std::istringstream(input);
            std::string line;
            while (std::getline(iss, line)) {
                if (!indented.empty()) {
                    if (indented.size() >= kMaxStringBytes) {
                        throw raised_exception("indent(): result exceeds maximum string size");
                    }
                    indented.push_back('\n');
                }
                if ((indented.empty() ? first : (!line.empty() || blank))) {
                    if (indent.size() > kMaxStringBytes - indented.size()) {
                        throw raised_exception("indent(): result exceeds maximum string size");
                    }
                    indented += indent;
                }
                if (line.size() > kMaxStringBytes - indented.size()) {
                    throw raised_exception("indent(): result exceeds maximum string size");
                }
                indented += line;
            }
            if (!input.empty() && input.back() == '\n') {
                if (indented.size() >= kMaxStringBytes) {
                    throw raised_exception("indent(): result exceeds maximum string size");
                }
                indented.push_back('\n');
                if (blank) {
                    if (indent.size() > kMaxStringBytes - indented.size()) {
                        throw raised_exception("indent(): result exceeds maximum string size");
                    }
                    indented += indent;
                }
            }

            auto res = mk_val<value_string>(indented);
            res->val_str.mark_input_based_on(val_input->as_string());
            return res;
        }},
        {"join", string_join_not_implemented},
    };
    return builtins;
}


const func_builtins & value_bool_t::get_builtins() const {
    static const func_handler tostring = [](const func_args & args) -> value {
        args.ensure_vals<value_bool>();
        bool val = args.get_pos(0)->as_bool();
        return mk_val<value_string>(val ? "True" : "False");
    };
    static const func_builtins builtins = {
        {"default", default_value},
        {"int", [](const func_args & args) -> value {
            args.ensure_vals<value_bool>();
            bool val = args.get_pos(0)->as_bool();
            return mk_val<value_int>(val ? 1 : 0);
        }},
        {"float", [](const func_args & args) -> value {
            args.ensure_vals<value_bool>();
            bool val = args.get_pos(0)->as_bool();
            return mk_val<value_float>(val ? 1.0 : 0.0);
        }},
        {"safe", tostring},
        {"string", tostring},
        {"tojson", tojson},
    };
    return builtins;
}

const func_builtins & value_array_t::get_builtins() const {
    static const func_builtins builtins = {
        {"default", default_value},
        {"list", [](const func_args & args) -> value {
            args.ensure_vals<value_array>();
            const auto & arr = args.get_pos(0)->as_array();
            auto result = mk_val<value_array>();
            for (const auto& v : arr) {
                result->push_back(v);
            }
            return result;
        }},
        {"first", [](const func_args & args) -> value {
            args.ensure_vals<value_array>();
            const auto & arr = args.get_pos(0)->as_array();
            if (arr.empty()) {
                return mk_val<value_undefined>();
            }
            return arr[0];
        }},
        {"last", [](const func_args & args) -> value {
            args.ensure_vals<value_array>();
            const auto & arr = args.get_pos(0)->as_array();
            if (arr.empty()) {
                return mk_val<value_undefined>();
            }
            return arr[arr.size() - 1];
        }},
        {"length", [](const func_args & args) -> value {
            args.ensure_vals<value_array>();
            const auto & arr = args.get_pos(0)->as_array();
            return mk_val<value_int>(static_cast<int64_t>(arr.size()));
        }},
        {"slice", [](const func_args & args) -> value {
            args.ensure_count(1, 4);
            args.ensure_vals<value_array, value_int, value_int, value_int>(true, true, false, false);

            auto val  = args.get_pos(0);
            auto arg0 = args.get_pos(1);
            auto arg1 = args.get_pos(2, mk_val<value_undefined>());
            auto arg2 = args.get_pos(3, mk_val<value_undefined>());

            int64_t start, stop, step;
            if (args.count() == 1) {
                start = 0;
                stop = arg0->as_int();
                step = 1;
            } else if (args.count() == 2) {
                start = arg0->as_int();
                stop = arg1->as_int();
                step = 1;
            } else {
                start = arg0->as_int();
                stop = arg1->as_int();
                step = arg2->as_int();
            }
            if (step == 0) {
                throw raised_exception("slice step cannot be zero");
            }
            auto arr = slice(val->as_array(), start, stop, step);
            return is_val<value_tuple>(val) ? mk_val<value_tuple>(std::move(arr)) : mk_val<value_array>(std::move(arr));
        }},
        {"selectattr", selectattr<false>},
        {"select", selectattr<false>},
        {"rejectattr", selectattr<true>},
        {"reject", selectattr<true>},
        {"join", [](const func_args & args) -> value {
            args.ensure_count(1, 3);
            if (!is_val<value_array>(args.get_pos(0))) {
                throw raised_exception("join() first argument must be an array");
            }
            value val_delim = args.get_kwarg_or_pos("d",         1);
            value attribute = args.get_kwarg_or_pos("attribute", 2);
            const auto & arr = args.get_pos(0)->as_array();
            const bool attr_is_int = is_val<value_int>(attribute);
            if (!attribute->is_undefined() && !is_val<value_string>(attribute) && !attr_is_int) {
                throw raised_exception("join() attribute must be string or integer");
            }
            const int64_t attr_int = attr_is_int ? attribute->as_int() : 0;
            const string delim = val_delim->is_undefined() ? string("") : val_delim->as_string();
            auto res = mk_val<value_string>();
            size_t total_len = 0;
            for (size_t i = 0; i < arr.size(); ++i) {
                value val_arr = arr[i];
                if (!attribute->is_undefined()) {
                    if (attr_is_int && is_val<value_array>(val_arr)) {
                        val_arr = val_arr->at(attr_int);
                    } else if (!attr_is_int && is_val<value_object>(val_arr)) {
                        val_arr = val_arr->at(attribute);
                    }
                }
                if (!is_val<value_string>(val_arr) && !is_val<value_int>(val_arr) && !is_val<value_float>(val_arr)) {
                    throw raised_exception("join() can only join arrays of strings or numerics");
                }
                const string piece = val_arr->as_string();
                if (piece.length() > kMaxStringBytes - total_len) {
                    throw raised_exception("join(): result exceeds maximum string size");
                }
                total_len += piece.length();
                res->val_str.append(piece);
                if (i < arr.size() - 1) {
                    if (delim.length() > kMaxStringBytes - total_len) {
                        throw raised_exception("join(): result exceeds maximum string size");
                    }
                    total_len += delim.length();
                    res->val_str.append(delim);
                }
            }
            return res;
        }},
        {"string", [](const func_args & args) -> value {
            args.ensure_vals<value_array>();
            if (args.ctx.is_get_stats) {
                // mark as used (recursively) for stats
                auto val_input = args.get_pos(0);
                value_t::stats_t::mark_used(const_cast<value&>(val_input), true);
            }
            auto res = mk_val<value_string>(args.get_pos(0)->as_string());
            if (value_has_input(args.get_pos(0))) res->val_str.mark_input();
            return res;
        }},
        {"tojson", tojson},
        {"map", [](const func_args & args) -> value {
            args.ensure_count(2);
            if (!is_val<value_array>(args.get_pos(0))) {
                throw raised_exception("map: first argument must be an array");
            }
            if (!is_val<value_kwarg>(args.get_args().at(1))) {
                throw not_implemented_exception("map: filter-mapping not implemented");
            }
            value val       = args.get_pos(0);
            value attribute = args.get_kwarg_or_pos("attribute", 1);
            const bool attr_is_int = is_val<value_int>(attribute);
            if (!is_val<value_string>(attribute) && !attr_is_int) {
                throw raised_exception("map: attribute must be string or integer");
            }
            const int64_t attr_int = attr_is_int ? attribute->as_int() : 0;
            value default_val = args.get_kwarg("default", mk_val<value_undefined>());
            auto out = mk_val<value_array>();
            auto arr = val->as_array();
            for (const auto & item : arr) {
                value attr_val;
                if (attr_is_int) {
                    attr_val = is_val<value_array>(item) ? item->at(attr_int, default_val) : default_val;
                } else {
                    attr_val = is_val<value_object>(item) ? item->at(attribute, default_val) : default_val;
                }
                out->push_back(attr_val);
            }
            return is_val<value_tuple>(val) ? mk_val<value_tuple>(std::move(out->as_array())) : out;
        }},
        {"append", [](const func_args & args) -> value {
            args.ensure_count(2);
            if (!is_val<value_array>(args.get_pos(0))) {
                throw raised_exception("append: first argument must be an array");
            }
            const value_array_t * arr = cast_val<value_array>(args.get_pos(0));
            // need to use const_cast here to modify the array
            value_array_t * arr_editable = const_cast<value_array_t *>(arr);
            arr_editable->push_back(args.get_pos(1));
            return args.get_pos(0);
        }},
        {"pop", [](const func_args & args) -> value {
            args.ensure_count(1, 2);
            args.ensure_vals<value_array, value_int>(true, false);
            int64_t index = args.count() == 2 ? args.get_pos(1)->as_int() : -1;
            const value_array_t * arr = cast_val<value_array>(args.get_pos(0));
            // need to use const_cast here to modify the array
            value_array_t * arr_editable = const_cast<value_array_t *>(arr);
            return arr_editable->pop_at(index);
        }},
        {"sort", [](const func_args & args) -> value {
            args.ensure_count(1, 4);
            if (!is_val<value_array>(args.get_pos(0))) {
                throw raised_exception("sort: first argument must be an array");
            }
            value val         = args.get_pos(0);
            value val_reverse = args.get_kwarg_or_pos("reverse",        1);
            value val_case    = args.get_kwarg_or_pos("case_sensitive", 2);
            value attribute   = args.get_kwarg_or_pos("attribute",      3);
            // FIXME: sorting is currently always case sensitive
            //const bool case_sensitive = val_case->as_bool(); // undefined == false
            const bool reverse = val_reverse->as_bool(); // undefined == false
            const bool attr_is_int = is_val<value_int>(attribute);
            const int64_t attr_int = attr_is_int ? attribute->as_int() : 0;
            std::vector<value> arr = val->as_array(); // copy
            std::sort(arr.begin(), arr.end(),[&](const value & a, const value & b) {
                value val_a = a;
                value val_b = b;
                if (!attribute->is_undefined()) {
                    if (attr_is_int && is_val<value_array>(a) && is_val<value_array>(b)) {
                        val_a = a->at(attr_int);
                        val_b = b->at(attr_int);
                    } else if (!attr_is_int && is_val<value_object>(a) && is_val<value_object>(b)) {
                        val_a = a->at(attribute);
                        val_b = b->at(attribute);
                    } else {
                        throw raised_exception("sort: unsupported object attribute comparison between " + a->type() + " and " + b->type());
                    }
                }
                return value_compare(val_a, val_b, reverse ? value_compare_op::gt : value_compare_op::lt);
            });
            return is_val<value_tuple>(val) ? mk_val<value_tuple>(std::move(arr)) : mk_val<value_array>(std::move(arr));
        }},
        /* RADIANCE: upstream has sort but neither min nor max, and a template that uses one
         * throws mid-render -- which the capability probe SWALLOWS, so the model is reported as
         * having no tool support at all instead of the engine being reported as short a filter.
         * MiniCPM5-2B's tool block is exactly that template. */
        {"min", minmax_fn<value_compare_op::lt>},
        {"max", minmax_fn<value_compare_op::gt>},
        {"reverse", [](const func_args & args) -> value {
            args.ensure_vals<value_array>();
            value val = args.get_pos(0);
            std::vector<value> arr = val->as_array(); // copy
            std::reverse(arr.begin(), arr.end());
            return is_val<value_tuple>(val) ? mk_val<value_tuple>(std::move(arr)) : mk_val<value_array>(std::move(arr));
        }},
        /* RADIANCE: upstream leaves `unique` a stub that throws, with the same result as a
         * missing min or max above: GLM-5.3-Flash's template checks its tool-call ids with it,
         * and the model was reported as having no tool support. */
        {"unique", unique_fn},
    };
    return builtins;
}

[[noreturn]] static value object_join_not_implemented(const func_args &) {
    throw not_implemented_exception("object join not implemented");
}

const func_builtins & value_object_t::get_builtins() const {
    if (!has_builtins) {
        static const func_builtins no_builtins = {};
        return no_builtins;
    }

    static const func_builtins builtins = {
        // {"default", default_value}, // cause issue with gpt-oss
        {"get", [](const func_args & args) -> value {
            args.ensure_count(2, 3);
            if (!is_val<value_object>(args.get_pos(0))) {
                throw raised_exception("get: first argument must be an object");
            }
            if (!is_val<value_string>(args.get_pos(1))) {
                throw raised_exception("get: second argument must be a string (key)");
            }
            value default_val = mk_val<value_none>();
            if (args.count() == 3) {
                default_val = args.get_pos(2);
            }
            const value obj = args.get_pos(0);
            const value key = args.get_pos(1);
            return obj->at(key, default_val);
        }},
        {"update", [](const func_args & args) -> value {
            args.ensure_count(1);
            if (!is_val<value_object>(args.get_pos(0))) {
                throw raised_exception("update: first argument must be an object");
            }
            value obj = args.get_pos(0);
            bool saw_pos = false;
            const auto & all = args.get_args();
            for (size_t i = 1; i < all.size(); ++i) {
                const value & arg = all[i];
                if (is_val<value_kwarg>(arg)) {
                    auto kwarg = cast_val<value_kwarg>(arg);
                    obj->insert(mk_val<value_string>(kwarg->key), kwarg->val);
                } else if (!saw_pos) {
                    saw_pos = true;
                    if (is_val<value_object>(arg)) {
                        if (arg.get() == obj.get()) {
                            continue;
                        }
                        for (const auto & pair : arg->as_ordered_object()) {
                            obj->insert(pair.first, pair.second);
                        }
                    } else if (is_val<value_array>(arg)) {
                        for (const auto & it : arg->as_array()) {
                            if (is_val<value_array>(it) && it->as_array().size() == 2) {
                                const auto & pair = it->as_array();
                                obj->insert(pair[0], pair[1]);
                            } else {
                                throw raised_exception("update: iterable argument must consist of pairs, not " + it->type());
                            }
                        }
                    } else {
                        throw raised_exception("update: argument must be a mapping or iterable of pairs, not " + arg->type());
                    }
                } else {
                    throw raised_exception("update: expected at most 1 positional argument");
                }
            }
            return mk_val<value_none>();
        }},
        {"keys", [](const func_args & args) -> value {
            args.ensure_vals<value_object>();
            const auto & obj = args.get_pos(0)->as_ordered_object();
            auto result = mk_val<value_array>();
            for (const auto & pair : obj) {
                result->push_back(pair.first);
            }
            return result;
        }},
        {"values", [](const func_args & args) -> value {
            args.ensure_vals<value_object>();
            const auto & obj = args.get_pos(0)->as_ordered_object();
            auto result = mk_val<value_array>();
            for (const auto & pair : obj) {
                result->push_back(pair.second);
            }
            return result;
        }},
        {"items", [](const func_args & args) -> value {
            args.ensure_vals<value_object>();
            const auto & obj = args.get_pos(0)->as_ordered_object();
            auto result = mk_val<value_array>();
            for (const auto & pair : obj) {
                auto item = mk_val<value_tuple>(pair);
                result->push_back(std::move(item));
            }
            return result;
        }},
        {"tojson", tojson},
        {"string", [](const func_args & args) -> value {
            args.ensure_vals<value_object>();
            if (args.ctx.is_get_stats) {
                // mark as used (recursively) for stats
                auto val_input = args.get_pos(0);
                value_t::stats_t::mark_used(const_cast<value&>(val_input), true);
            }
            auto res = mk_val<value_string>(args.get_pos(0)->as_string());
            if (value_has_input(args.get_pos(0))) res->val_str.mark_input();
            return res;
        }},
        {"length", [](const func_args & args) -> value {
            args.ensure_vals<value_object>();
            const auto & obj = args.get_pos(0)->as_ordered_object();
            return mk_val<value_int>(static_cast<int64_t>(obj.size()));
        }},
        {"tojson", [](const func_args & args) -> value {
            args.ensure_vals<value_object>();
            // use global to_json
            return global_builtins().at("tojson")(args);
        }},
        {"dictsort", [](const func_args & args) -> value {
            value val_input   = args.get_pos(0);
            value val_case    = args.get_kwarg_or_pos("case_sensitive", 1);
            value val_by      = args.get_kwarg_or_pos("by",             2);
            value val_reverse = args.get_kwarg_or_pos("reverse",        3);
            // FIXME: sorting is currently always case sensitive
            //const bool case_sensitive = val_case->as_bool(); // undefined == false
            const bool reverse = val_reverse->as_bool(); // undefined == false
            const bool by_value = is_val<value_string>(val_by) && val_by->as_string().str() == "value" ? true : false;
            auto result = mk_val<value_object>(val_input); // copy
            std::sort(result->val_obj.begin(), result->val_obj.end(), [&](const auto & a, const auto & b) {
                if (by_value) {
                    return value_compare(a.second, b.second, reverse ? value_compare_op::gt : value_compare_op::lt);
                } else {
                    return value_compare(a.first, b.first, reverse ? value_compare_op::gt : value_compare_op::lt);
                }
            });
            return result;
        }},
        {"join", object_join_not_implemented},
    };
    return builtins;
}

const func_builtins & value_none_t::get_builtins() const {
    static const func_handler tostring = [](const func_args &) -> value {
        return mk_val<value_string>("None");
    };
    static const func_builtins builtins = {
        {"default", default_value},
        {"tojson", tojson},
        {"string", tostring},
        {"safe", tostring},
        {"items", empty_value_fn<value_array>},
        {"map", empty_value_fn<value_array>},
        {"reject", empty_value_fn<value_array>},
        {"rejectattr", empty_value_fn<value_array>},
        {"select", empty_value_fn<value_array>},
        {"selectattr", empty_value_fn<value_array>},
        {"unique", empty_value_fn<value_array>},
    };
    return builtins;
}


const func_builtins & value_undefined_t::get_builtins() const {
    static const func_builtins builtins = {
        {"default", default_value},
        {"capitalize", empty_value_fn<value_string>},
        {"first", empty_value_fn<value_undefined>},
        {"items", empty_value_fn<value_array>},
        {"join", empty_value_fn<value_string>},
        {"last", empty_value_fn<value_undefined>},
        {"length", empty_value_fn<value_int>},
        {"list", empty_value_fn<value_array>},
        {"lower", empty_value_fn<value_string>},
        {"map", empty_value_fn<value_array>},
        {"max", empty_value_fn<value_undefined>},
        {"min", empty_value_fn<value_undefined>},
        {"reject", empty_value_fn<value_array>},
        {"rejectattr", empty_value_fn<value_array>},
        {"replace", empty_value_fn<value_string>},
        {"reverse", empty_value_fn<value_array>},
        {"safe", empty_value_fn<value_string>},
        {"select", empty_value_fn<value_array>},
        {"selectattr", empty_value_fn<value_array>},
        {"sort", empty_value_fn<value_array>},
        {"string", empty_value_fn<value_string>},
        {"strip", empty_value_fn<value_string>},
        {"sum", empty_value_fn<value_int>},
        {"title", empty_value_fn<value_string>},
        {"truncate", empty_value_fn<value_string>},
        {"unique", empty_value_fn<value_array>},
        {"upper", empty_value_fn<value_string>},
        {"wordcount", empty_value_fn<value_int>},
    };
    return builtins;
}


//////////////////////////////////


static value from_json(const rad::Json & j, bool mark_input) {
    if (j.is_null()) {
        return mk_val<value_none>();
    } else if (j.is_boolean()) {
        return mk_val<value_bool>(j.get<bool>());
    } else if (j.is_number_integer()) {
        return mk_val<value_int>(j.get<int64_t>());
    } else if (j.is_number_float()) {
        return mk_val<value_float>(j.get<double>());
    } else if (j.is_string()) {
        auto str = mk_val<value_string>(j.get_ref<const std::string &>());
        if (mark_input) {
            str->mark_input();
        }
        return str;
    } else if (j.is_array()) {
        auto arr = mk_val<value_array>();
        for (const auto & item : j) {
            arr->push_back(from_json(item, mark_input));
        }
        return arr;
    } else if (j.is_object()) {
        auto obj = mk_val<value_object>();
        for (auto it = j.begin(); it != j.end(); ++it) {
            auto key = mk_val<value_string>(it.key());
            if (mark_input) {
                key->val_str.mark_input();
            }
            obj->insert_new(std::move(key), from_json(it.value(), mark_input));
        }
        return obj;
    } else {
        throw std::runtime_error("Unsupported JSON value type");
    }
}

static int value_type_rank(const value & v) {
    if (!v || v->is_undefined()) return 0;
    if (is_val<value_none>(v))    return 1;
    if (is_val<value_bool>(v))    return 2;
    if (is_val<value_int>(v) || is_val<value_float>(v)) return 3;
    if (is_val<value_string>(v))  return 4;
    if (is_val<value_array>(v))   return 5;
    if (is_val<value_object>(v))  return 6;
    return 7;
}

// compare operator for value_t (strict weak ordering for lt/gt/le/ge)
bool value_compare(const value & a, const value & b, value_compare_op op) {
    auto cmp = [&]() {
        const bool a_num = is_val<value_int>(a) || is_val<value_float>(a);
        const bool b_num = is_val<value_int>(b) || is_val<value_float>(b);
        // compare numeric types (with total ordering over NaN)
        if (a_num && b_num) {
            try {
                const double da = a->as_float();
                const double db = b->as_float();
                const bool na = std::isnan(da);
                const bool nb = std::isnan(db);
                if (na || nb) {
                    if (op == value_compare_op::eq) return false;
                    if (op == value_compare_op::ne) return true;
                    if (op == value_compare_op::lt) return !na && nb;
                    if (op == value_compare_op::gt) return na && !nb;
                    if (op == value_compare_op::ge) return na;
                    return false;
                }
                if (op == value_compare_op::eq) return da == db;
                if (op == value_compare_op::ge) return da >= db;
                if (op == value_compare_op::gt) return da > db;
                if (op == value_compare_op::lt) return da < db;
                if (op == value_compare_op::ne) return da != db;
                throw std::runtime_error("Unsupported comparison operator for numeric types");
            } catch (...) {}
        }
        // compare strings
        if (is_val<value_string>(a) && is_val<value_string>(b)) {
            const std::string sa = a->as_string().str();
            const std::string sb = b->as_string().str();
            if (op == value_compare_op::eq) return sa == sb;
            if (op == value_compare_op::ge) return sa >= sb;
            if (op == value_compare_op::gt) return sa > sb;
            if (op == value_compare_op::lt) return sa < sb;
            if (op == value_compare_op::ne) return sa != sb;
            throw std::runtime_error("Unsupported comparison operator for string types");
        }
        // compare booleans
        if (is_val<value_bool>(a) && is_val<value_bool>(b)) {
            const bool ba = a->as_bool();
            const bool bb = b->as_bool();
            if (op == value_compare_op::eq) return ba == bb;
            if (op == value_compare_op::ne) return ba != bb;
            if (op == value_compare_op::lt) return !ba && bb;
            if (op == value_compare_op::gt) return ba && !bb;
            if (op == value_compare_op::ge) return ba >= bb;
            throw std::runtime_error("Unsupported comparison operator for bool type");
        }
        // cross-type: total order by type rank so std::sort never sees intransitive cycles
        const int ra = value_type_rank(a);
        const int rb = value_type_rank(b);
        if (ra != rb) {
            if (op == value_compare_op::ne) return true;
            if (op == value_compare_op::lt) return ra < rb;
            if (op == value_compare_op::gt) return ra > rb;
            if (op == value_compare_op::ge) return ra >= rb;
            return false;
        }
        return false;
    };
    auto result = cmp();
    JJ_DEBUG("Comparing types: %s and %s result=%d", a->type().c_str(), b->type().c_str(), result);
    return result;
}

template<>
void global_from_json(context & ctx, const rad::Json & json_obj, bool mark_input) {
    // printf("global_from_json: %s\n" , json_obj.dump(2).c_str());
    if (json_obj.is_null() || !json_obj.is_object()) {
        throw std::runtime_error("global_from_json: input JSON value must be an object");
    }
    for (auto it = json_obj.begin(); it != json_obj.end(); ++it) {
        JJ_DEBUG("global_from_json: setting key '%s'", it.key().c_str());
        ctx.set_val(it.key(), from_json(it.value(), mark_input));
    }
}

void global_set_from_json(context & ctx, const std::string & key,
                          const rad::Json & j, bool mark_input) {
    ctx.set_val(key, from_json(j, mark_input));
}

// a float as Python's repr() and str() write it: the shortest digits that read back as the same value
static std::string float_repr(double val) {
    if (!std::isfinite(val)) {
        return std::isnan(val) ? "nan" : val < 0 ? "-inf" : "inf";
    }
    const double mag = std::fabs(val);

    // at a power of 2 the gap to the value below is half the gap above, the nearest digits can miss while the next ones up read back
    int exp2 = 0;
    const bool is_pow2 = std::frexp(mag, &exp2) == 0.5;

    // a normal double has at most one decimal of up to DBL_DIG digits that reads back as it, the search can start at DBL_DIG digits
    // 17 digits always read back
    std::string digits;
    int exp10 = 0;
    for (int prec = mag < DBL_MIN ? 0 : DBL_DIG - 1; digits.empty(); prec++) {
        char buf[32];
        snprintf(buf, sizeof(buf), "%.*e", prec, mag);
        const char * e = std::strchr(buf, 'e');
        // only the digits, the decimal point depends on the locale
        std::string d(buf, e - buf);
        d.erase(std::remove_if(d.begin(), d.end(), [](char c) { return c < '0' || c > '9'; }), d.end());
        exp10 = std::atoi(e + 1);
        const auto reads_back = [&](const std::string & cand) {
            return std::strtod((cand + "e" + std::to_string(exp10 - prec)).c_str(), nullptr) == mag;
        };
        if (prec == 16 || reads_back(d)) {
            digits = d;
        } else if (is_pow2 && d.back() != '9') {
            // a last digit 9 is not bumped (it would carry): no power of 2, from 2^-1074 to 2^1023, needs it
            d.back()++;
            if (reads_back(d)) {
                digits = d;
            }
        }
    }
    while (digits.size() > 1 && digits.back() == '0') {
        digits.pop_back();
    }

    // fixed notation for 1e-4 <= |val| < 1e16, else d.ddde+XX
    const int n     = static_cast<int>(digits.size());
    const int point = exp10 + 1; // number of digits before the decimal point
    std::string out = std::signbit(val) ? "-" : "";
    if (point > -4 && point <= 16) {
        if (point <= 0) {
            out += "0." + std::string(-point, '0') + digits;
        } else if (point >= n) {
            out += digits + std::string(point - n, '0') + ".0";
        } else {
            out += digits.substr(0, point) + "." + digits.substr(point);
        }
    } else {
        char buf[16];
        snprintf(buf, sizeof(buf), "e%c%02d", exp10 < 0 ? '-' : '+', std::abs(exp10));
        out += digits.substr(0, 1) + (n > 1 ? "." + digits.substr(1) : "") + buf;
    }
    return out;
}

// a float as json.dumps writes it: nan and inf as NaN and Infinity, which are not valid JSON
static std::string float_json(double val) {
    if (std::isnan(val)) {
        return "NaN";
    }
    if (std::isinf(val)) {
        return val < 0 ? "-Infinity" : "Infinity";
    }
    return float_repr(val);
}

// recursively convert value to JSON string with cycle/depth and output size guards
static void value_to_json_internal(std::ostringstream & oss, const value & val, int curr_lvl, int indent, const std::string_view item_sep, const std::string_view key_sep, bool sort_keys, std::unordered_set<const value_t *> & active) {
    if (curr_lvl > kMaxRecurseDepth) {
        throw raised_exception("tojson: maximum nesting depth exceeded");
    }
    if (oss.tellp() > static_cast<std::streampos>(kMaxStringBytes)) {
        throw raised_exception("tojson: output exceeds maximum size");
    }
    auto indent_str = [indent, curr_lvl]() -> std::string {
        return (indent > 0) ? std::string(static_cast<size_t>(curr_lvl) * static_cast<size_t>(indent), ' ') : "";
    };
    auto newline = [indent]() -> std::string {
        return (indent >= 0) ? "\n" : "";
    };

    if (is_val<value_none>(val) || val->is_undefined()) {
        oss << "null";
    } else if (is_val<value_bool>(val)) {
        oss << (val->as_bool() ? "true" : "false");
    } else if (is_val<value_int>(val)) {
        oss << val->as_int();
    } else if (is_val<value_float>(val)) {
        oss << float_json(val->as_float());
    } else if (is_val<value_string>(val)) {
        oss << "\"";
        for (char c : val->as_string().str()) {
            switch (c) {
                case '"': oss << "\\\""; break;
                case '\\': oss << "\\\\"; break;
                case '\b': oss << "\\b"; break;
                case '\f': oss << "\\f"; break;
                case '\n': oss << "\\n"; break;
                case '\r': oss << "\\r"; break;
                case '\t': oss << "\\t"; break;
                default:
                    if (static_cast<unsigned char>(c) < 0x20) {
                        char buf[7];
                        snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned char>(c));
                        oss << buf;
                    } else {
                        oss << c;
                    }
            }
        }
        oss << "\"";
    } else if (is_val<value_array>(val)) {
        if (!active.insert(val.get()).second) {
            throw raised_exception("tojson: circular reference detected");
        }
        struct ActiveGuard { std::unordered_set<const value_t *> & s; const value_t * p; ~ActiveGuard() { s.erase(p); } } guard{active, val.get()};
        const auto & arr = val->as_array();
        oss << "[";
        if (!arr.empty()) {
            oss << newline();
            for (size_t i = 0; i < arr.size(); ++i) {
                oss << indent_str() << (indent > 0 ? std::string(static_cast<size_t>(indent), ' ') : "");
                value_to_json_internal(oss, arr[i], curr_lvl + 1, indent, item_sep, key_sep, sort_keys, active);
                if (i < arr.size() - 1) {
                    oss << item_sep;
                }
                oss << newline();
            }
            oss << indent_str();
        }
        oss << "]";
    } else if (is_val<value_object>(val)) {
        if (!active.insert(val.get()).second) {
            throw raised_exception("tojson: circular reference detected");
        }
        struct ActiveGuard { std::unordered_set<const value_t *> & s; const value_t * p; ~ActiveGuard() { s.erase(p); } } guard{active, val.get()};
        const auto & obj = val->as_ordered_object(); // IMPORTANT: need to keep exact order
        std::vector<std::pair<std::string, value>> items;
        items.reserve(obj.size());
        for (const auto & pair : obj) {
            items.emplace_back(is_val<value_float>(pair.first) ? float_json(pair.first->as_float()) : pair.first->as_string().str(), pair.second);
        }
        if (sort_keys) {
            // same order as python json.dumps(sort_keys=True): utf-8 byte order is code point order
            std::stable_sort(items.begin(), items.end(), [](const auto & a, const auto & b) { return a.first < b.first; });
        }
        oss << "{";
        if (!items.empty()) {
            oss << newline();
            size_t i = 0;
            for (const auto & [key, item] : items) {
                oss << indent_str() << (indent > 0 ? std::string(static_cast<size_t>(indent), ' ') : "");
                value_to_json_internal(oss, mk_val<value_string>(key), curr_lvl + 1, indent, item_sep, key_sep, sort_keys, active);
                oss << key_sep;
                value_to_json_internal(oss, item, curr_lvl + 1, indent, item_sep, key_sep, sort_keys, active);
                if (i < items.size() - 1) {
                    oss << item_sep;
                }
                oss << newline();
                ++i;
            }
            oss << indent_str();
        }
        oss << "}";
    } else {
        oss << "null";
    }
}

std::string value_to_json(const value & val, int indent, const std::string_view item_sep, const std::string_view key_sep, bool sort_keys) {
    if (indent > 64) {
        throw raised_exception("tojson: indent exceeds maximum (64)");
    }
    std::ostringstream oss;
    std::unordered_set<const value_t *> active;
    value_to_json_internal(oss, val, 0, indent, item_sep, key_sep, sort_keys, active);
    JJ_DEBUG("value_to_json: result=%s", oss.str().c_str());
    return oss.str();
}

std::string value_to_string_repr(const value & val) {
    static thread_local int repr_depth = 0;
    if (repr_depth > kMaxRecurseDepth) {
        throw raised_exception("repr: maximum nesting depth exceeded");
    }
    struct DepthGuard { int & d; DepthGuard(int & x) : d(x) { ++d; } ~DepthGuard() { --d; } } guard(repr_depth);
    if (is_val<value_string>(val)) {
        /* RADIANCE: Python's str repr, which jinja2 prints for a string inside a list or a dict:
         * single quotes unless the text holds one and no double quote, and backslash escapes for
         * the backslash, the quote, \t \n \r and the other ASCII controls. Python also escapes
         * non-printable non-ASCII code points; those pass through here. */
        const std::string s = val->as_string().str();
        const char q = s.find('\'') != std::string::npos && s.find('"') == std::string::npos ? '"' : '\'';
        std::string out(1, q);
        for (const char ch : s) {
            const unsigned char c = (unsigned char) ch;
            if (ch == q || ch == '\\') {
                out += '\\';
                out += ch;
            } else if (ch == '\t') {
                out += "\\t";
            } else if (ch == '\n') {
                out += "\\n";
            } else if (ch == '\r') {
                out += "\\r";
            } else if (c < 0x20 || c == 0x7f) {
                static const char hex[] = "0123456789abcdef";
                out += "\\x";
                out += hex[c >> 4];
                out += hex[c & 15];
            } else {
                out += ch;
            }
        }
        out += q;
        return out;
    } else {
        return val->as_repr();
    }
}

// stats utility
static void mark_used_impl(value & val, bool deep, std::unordered_set<const value_t *> & seen) {
    if (!val) return;
    val->stats.used = true;
    if (deep) {
        if (!seen.insert(val.get()).second) return;
        if (is_val<value_array>(val)) {
            for (auto & item : val->val_arr) {
                mark_used_impl(item, deep, seen);
            }
        } else if (is_val<value_object>(val)) {
            for (auto & pair : val->val_obj) {
                mark_used_impl(pair.first, deep, seen);
                mark_used_impl(pair.second, deep, seen);
            }
        }
    }
}

void value_t::stats_t::mark_used(value & val, bool deep) {
    std::unordered_set<const value_t *> seen;
    mark_used_impl(val, deep, seen);
}

} // namespace jinja
