#include "trace_context.h"

#include <cctype>
#include <utility>

namespace rad {
namespace server {

namespace {

bool lower_hex(std::string_view s) {
    for (unsigned char c : s)
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    return true;
}

bool all_zero(std::string_view s) {
    for (char c : s)
        if (c != '0') return false;
    return true;
}

}  /* namespace */

std::string parse_traceparent(std::string_view value) {
    while (!value.empty() && std::isspace((unsigned char)value.front())) value.remove_prefix(1);
    while (!value.empty() && std::isspace((unsigned char)value.back())) value.remove_suffix(1);
    if (value.size() < 55) return std::string();
    if (value[2] != '-' || value[35] != '-' || value[52] != '-') return std::string();
    const std::string_view version = value.substr(0, 2);
    if (!lower_hex(version) || version == "ff") return std::string();
    if (version == "00") {
        if (value.size() != 55) return std::string();
    } else if (value.size() > 55 && value[55] != '-') {
        return std::string();
    }
    const std::string_view trace = value.substr(3, 32);
    const std::string_view parent = value.substr(36, 16);
    const std::string_view flags = value.substr(53, 2);
    if (!lower_hex(trace) || !lower_hex(parent) || !lower_hex(flags)) return std::string();
    if (all_zero(trace) || all_zero(parent)) return std::string();
    return std::string(trace);
}

namespace {
thread_local std::string g_trace;
thread_local bool        g_trace_scoped = false;
}

const std::string& current_trace() { return g_trace; }
bool trace_scoped() { return g_trace_scoped; }

TraceScope::TraceScope(std::string trace)
    : prev_(std::move(g_trace)), prev_scoped_(g_trace_scoped) {
    g_trace = std::move(trace);
    g_trace_scoped = true;
}

TraceScope::~TraceScope() {
    g_trace = std::move(prev_);
    g_trace_scoped = prev_scoped_;
}

}  /* namespace server */
}  /* namespace rad */
