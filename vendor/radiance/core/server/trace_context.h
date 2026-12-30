/* core/server/trace_context.h -- W3C Trace Context `traceparent` parsing and the current trace id
 * for request log lines. */
#pragma once

#include <string>
#include <string_view>

namespace rad {
namespace server {

/* The 32-lowercase-hex trace id from a W3C Trace Context level 1 `traceparent` header value, or
 * "" when the value is absent or invalid. */
std::string parse_traceparent(std::string_view value);

/* The trace id of the request being dispatched on this thread, "" when there is none. */
const std::string& current_trace();

/* True while a TraceScope is active on this thread (set by Router::dispatch). */
bool trace_scoped();

/* Sets current_trace() for the scope of one in-process request dispatch and restores the previous
 * value on exit (nested dispatches in the fleet front keep their own request's trace). */
class TraceScope {
public:
    explicit TraceScope(std::string trace);
    ~TraceScope();
    TraceScope(const TraceScope&) = delete;
    TraceScope& operator=(const TraceScope&) = delete;

private:
    std::string prev_;
    bool        prev_scoped_;
};

}  /* namespace server */
}  /* namespace rad */
