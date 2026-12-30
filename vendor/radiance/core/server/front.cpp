/* front.cpp -- the listener in front of every model's server (front.h, docs/MULTIMODEL.md §5). */
#include "server/front.h"
#include "lora/library.h"
#include "server/media_req.h"
#include "server/server.h"
#include "text/tokenizer.h"
#include "rad_internal.h"

#include "util/json.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <cstring>
#include <map>

namespace rad {
namespace server {

namespace {

/* Requests that name a job by its id in the path. Without a model, ask the resident servers. */
bool id_route(const std::string& path) {
    return path.starts_with("/v1/videos/") || path.starts_with("/status/");
}

/* The id in such a path: the segment after the route's prefix. */
std::string route_id(const std::string& path) {
    const size_t at = path.starts_with("/status/") ? 8 : 11;
    const size_t end = path.find('/', at);
    return path.substr(at, end == std::string::npos ? std::string::npos : end - at);
}

HttpResponse refuse(const std::string& path, int status, const char* type, const std::string& msg,
                    const char* code = nullptr) {
    return HttpResponse::json_body(status, error_body(path, status, type, msg, code));
}

/* A chat or completion request's model-free checks (precheck_request), by the route's last
 * segments; false for any other route. A base prefix (/models/NAME) may precede them. */
bool precheck_route(const HttpRequest& q, bool cvec_names, ApiError* err) {
    auto ends = [&](const char* s) {
        const size_t n = std::strlen(s);
        return q.path.size() >= n && q.path.compare(q.path.size() - n, n, s) == 0;
    };
    if (q.method != "POST") return true;
    auto check = [&](Endpoint ep, bool native) {
        return precheck_request(q.body, ep, native, err, cvec_names) >= 0;
    };
    if (ends("/chat/completions")) return check(Endpoint::Chat, false);
    if (ends("/v1/completions")) return check(Endpoint::Completion, false);
    if (ends("/completion") || ends("/completions")) return check(Endpoint::Completion, true);
    return true;
}

/* A refusal inside an event stream already answered 200, in the shape the endpoint's own stream
 * ends in: images', Anthropic's and Responses' an `error` event, speech's `speech.audio.error`,
 * the rest a bare data event, as chat's and completions' errors are. */
std::string stream_refusal(const std::string& path, const std::string& body) {
    std::string p = path;
    while (p.size() > 1 && p.back() == '/') p.pop_back();
    const char* type = p.ends_with("/images/generations") || p.ends_with("/images/edits") ||
                               p.ends_with("/v1/messages") || p.ends_with("/responses")
                           ? "error"
                       : p.ends_with("/audio/speech") ? "speech.audio.error"
                                                      : nullptr;
    if (!type) return "data: " + body + "\n\n";
    json e = json::parse(body, nullptr, false);
    json err = e.is_object() && e.contains("error") ? std::move(e["error"])
                                                    : json{ { "message", body } };
    return sse_named_event(type, json{ { "type", type }, { "error", std::move(err) } });
}

/* An event stream that has sent nothing for `ms` (its request queued, or in line for an adapter
 * slot) sends an SSE comment, as a load wait does. Non-SSE streams (e.g. raw PCM/WAV audio) are
 * left untouched. */
void keep_alive(HttpResponse& r, int64_t ms) {
    if (!r.streaming() || !r.content_type.starts_with("text/event-stream")) return;
    r.next = [next = std::move(r.next), ms,
              last = std::chrono::steady_clock::now()](std::string& chunk) mutable {
        const bool more = next(chunk);
        const auto now = std::chrono::steady_clock::now();
        if (!chunk.empty()) {
            last = now;
        } else if (more && now - last >= std::chrono::milliseconds(ms)) {
            chunk = ": waiting\n\n";
            last = now;
        }
        return more;
    };
}

/* `r` holds `lease` until the transport has finished with it (on_close), so the model's server
 * outlives the response and its stream. */
void hold_until_close(HttpResponse& r, std::shared_ptr<void> lease) {
    std::function<void(bool)> prev = std::move(r.on_close);
    r.on_close = [prev, lease](bool ok) { if (prev) prev(ok); };
}

}  // namespace

/* ------------------------------------------------------------------ reading the model */

/* The member `key` of the top-level object: its raw value in [*begin, *end). `string_only` refuses
 * a value that is not a string and returns a string's text without its quotes. */
static bool json_top(const std::string& s, const char* key, bool string_only, size_t* begin,
                     size_t* end) {
    const size_t n = s.size();
    size_t i = 0;
    auto ws = [&] { while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i; };
    /* A string starting at s[i] == '"': i ends past the closing quote. False if unterminated. */
    auto skip_string = [&]() -> bool {
        for (++i; i < n; ++i) {
            if (s[i] == '\\') { ++i; continue; }
            if (s[i] == '"') { ++i; return true; }
        }
        return false;
    };
    /* Any value at s[i]: i ends past it. */
    auto skip_value = [&]() -> bool {
        if (i >= n) return false;
        if (s[i] == '"') return skip_string();
        if (s[i] == '{' || s[i] == '[') {
            int depth = 0;
            while (i < n) {
                const char c = s[i];
                if (c == '"') { if (!skip_string()) return false; continue; }
                if (c == '{' || c == '[') ++depth;
                else if (c == '}' || c == ']') { if (--depth == 0) { ++i; return true; } }
                ++i;
            }
            return false;
        }
        while (i < n && s[i] != ',' && s[i] != '}' && s[i] != ']') ++i;
        return true;
    };
    const size_t klen = std::strlen(key);
    ws();
    if (i >= n || s[i] != '{') return false;
    ++i;
    /* Scan all top-level pairs so duplicate keys resolve last-key-wins, matching JSON DOM parsing. */
    bool found = false;
    size_t fb = 0, fe = 0;
    for (;;) {
        ws();
        if (i >= n) return false;
        if (s[i] == '}') break;
        if (s[i] != '"') return false;
        const size_t kb = i + 1;
        if (!skip_string()) return false;
        const size_t ke = i - 1;
        ws();
        if (i >= n || s[i] != ':') return false;
        ++i;
        ws();
        if (ke - kb == klen && s.compare(kb, klen, key) == 0) {
            if (string_only) {
                if (i < n && s[i] == '"') {
                    const size_t vb = i + 1;
                    if (!skip_string()) return false;
                    fb = vb;
                    fe = i - 1;
                    found = true;
                } else {
                    if (!skip_value()) return false;
                    found = false;
                }
            } else {
                const size_t vb = i;
                if (!skip_value()) return false;
                size_t ve = i;
                while (ve > vb && (s[ve - 1] == ' ' || s[ve - 1] == '\t' || s[ve - 1] == '\n' ||
                                   s[ve - 1] == '\r'))
                    --ve;
                fb = vb;
                fe = ve;
                found = true;
            }
        } else {
            if (!skip_value()) return false;
        }
        ws();
        if (i < n && s[i] == ',') { ++i; continue; }
        if (i < n && s[i] == '}') break;
        return false;
    }
    if (!found) return false;
    *begin = fb;
    *end = fe;
    return true;
}

bool json_top_string(const std::string& s, const char* key, size_t* begin, size_t* end) {
    return json_top(s, key, true, begin, end);
}

bool json_top_value(const std::string& s, const char* key, size_t* begin, size_t* end) {
    return json_top(s, key, false, begin, end);
}

std::string Front::requested_model(const HttpRequest& q) {
    auto it = q.query.find("model");
    if (it != q.query.end()) return it->second;
    if (const FormPart* p = q.part("model")) return p->data;
    size_t b = 0, e = 0;
    if (!q.body.empty() && json_top_string(q.body, "model", &b, &e)) {
        const std::string raw = q.body.substr(b, e - b);
        if (raw.find('\\') == std::string::npos) return raw;
        /* An escaped name: decode it as JSON does. */
        const json j = json::parse("\"" + raw + "\"", nullptr, false);
        return j.is_string() ? j.get<std::string>() : std::string();
    }
    return std::string();
}

/* ------------------------------------------------------------------ metrics */

std::string merge_metrics(const std::vector<std::string>& texts) {
    struct Family { std::string help, type; std::vector<std::string> samples; };
    std::vector<std::string> order;
    std::map<std::string, Family> fam;
    auto family = [&](const std::string& name) -> Family& {
        auto it = fam.find(name);
        if (it == fam.end()) { order.push_back(name); it = fam.emplace(name, Family{}).first; }
        return it->second;
    };
    for (const std::string& t : texts) {
        std::string current;
        size_t at = 0;
        while (at < t.size()) {
            size_t nl = t.find('\n', at);
            if (nl == std::string::npos) nl = t.size();
            const std::string line = t.substr(at, nl - at);
            at = nl + 1;
            if (line.empty()) continue;
            if (line.starts_with("# HELP ") || line.starts_with("# TYPE ")) {
                const size_t ns = 7, ne = line.find(' ', ns);
                current = line.substr(ns, ne == std::string::npos ? std::string::npos : ne - ns);
                Family& f = family(current);
                std::string& slot = line[2] == 'H' ? f.help : f.type;
                if (slot.empty()) slot = line;
                continue;
            }
            if (line[0] == '#') continue;
            const size_t ne = line.find_first_of("{ ");
            const std::string name = line.substr(0, ne);
            /* _bucket, _sum, _count belong to the histogram declared above them. */
            const std::string owner =
                !current.empty() && name.compare(0, current.size(), current) == 0 ? current : name;
            family(owner).samples.push_back(line);
        }
    }
    std::string out;
    for (const std::string& name : order) {
        const Family& f = fam[name];
        if (!f.help.empty()) out += f.help + "\n";
        if (!f.type.empty()) out += f.type + "\n";
        for (const std::string& s : f.samples) out += s + "\n";
    }
    return out;
}

/* ------------------------------------------------------------------ the Front */

/* A failed model as a request sees it: once its retry hold is over the next request loads it
 * again, so it is listed as cold, not failed. */
Front::State Front::shown(const Entry* e) {
    return e->state == State::Failed && rad_mono_ns() >= e->retry_ns ? State::Cold : e->state;
}

const char* Front::state_name(State s) {
    switch (s) {
    case State::Cold:    return "cold";
    case State::Loading: return "loading";
    case State::Open:    return "resident";
    case State::Closing: return "closing";
    case State::Failed:  return "failed";
    case State::Parked:  return "parked";
    }
    return "?";
}

Front::Front(TransportOptions t, int64_t keepalive_ms)
    : topts_(std::move(t)), keepalive_ms_(keepalive_ms) {
    /* Every model server registers the same routes whatever it serves (Server::register_routes),
     * so a server built on nothing gives the table, and the Front can listen before any model is
     * loaded. Its handlers are never called. */
    Server proto(Deps{}, ServerOptions{});
    install_routes(proto.router());
}

Front::~Front() { stop(); }

void Front::install_routes(const Router& model_router) {
    /* The GET routes that describe the whole process: answered here, never forwarded. */
    using Own = HttpResponse (Front::*)(const HttpRequest&);
    static const std::pair<const char*, Own> own[] = {
        { "/v1/models", &Front::models }, { "/models", &Front::models },
        { "/v1/models/*id", &Front::models }, { "/health", &Front::health },
        { "/v1/health", &Front::health }, { "/metrics", &Front::metrics },
    };
    for (const std::string& sig : model_router.routes()) {
        const size_t sp = sig.find(' ');
        const std::string method = sig.substr(0, sp), path = sig.substr(sp + 1);
        bool fleet = method == "GET" && (path == "/" || path == "/dashboard");
        for (const auto& [p, fn] : own) fleet |= method == "GET" && path == p;
        if (fleet) continue;
        /* Copy the guarded mark with the route: the front's wake-guard then reads the same fact
         * the engine's registration set, through the same matcher. */
        router_.add(method, path, [this](const HttpRequest& q) { return forward(q); },
                    model_router.guarded(method, path));
    }
    for (const auto& [p, fn] : own)
        router_.get(p, [this, fn = fn](const HttpRequest& q) { return (this->*fn)(q); });
    /* The page itself, from here: it names no model, and asking one for it would wake that one. */
    router_.get("/", [](const HttpRequest&) { return dashboard_page(); });
    router_.get("/dashboard", [](const HttpRequest&) { return dashboard_page(); });
    for (const std::string& path : model_router.socket_routes())
        router_.socket(path, [this](const HttpRequest& q, WsConn& c) { forward_socket(q, c); });
}

void Front::route(const std::string& method, const std::string& path, Handler h) {
    router_.add(method, path, std::move(h));
}

void Front::add(const std::string& name, const std::vector<std::string>& aliases, int64_t wait_ms,
                bool required, const std::vector<std::string>& members, bool cvec_names,
                int64_t max_model_len, bool balance, const std::string& declared_caps,
                const LoraConfig& lora, const std::string& metadata,
                const std::string& request_defaults) {
    std::lock_guard<std::mutex> lk(mu_);
    /* A name served before (a virtual id that a reload turned into a model, or the reverse)
     * keeps its entry, and `members` restates what it is now: routing and registration land in
     * the same lock hold, so no request sees the name between the two meanings. */
    for (auto& p : entries_)
        if (!p->removed && p->name == name) {
            p->aliases = aliases;
            p->wait_ms = wait_ms;
            p->required = required;
            if (p->members.empty() != members.empty()) p->caps.clear();
            p->members = members;
            p->balance = balance;
            p->spill = 0;
            p->cvec_names = cvec_names;
            p->max_model_len = max_model_len;
            p->declared_caps = declared_caps;
            p->lora = lora;
            p->metadata = metadata;
            p->request_defaults = request_defaults;
            changed_.notify_all();
            return;
        }
    auto e = std::make_unique<Entry>();
    e->name = name;
    e->aliases = aliases;
    e->wait_ms = wait_ms;
    e->required = required;
    e->members = members;
    e->balance = balance;
    e->cvec_names = cvec_names;
    e->max_model_len = max_model_len;
    e->declared_caps = declared_caps;
    e->lora = lora;
    e->metadata = metadata;
    e->request_defaults = request_defaults;
    entries_.push_back(std::move(e));
}

void Front::set_spill(const std::string& name, int64_t spill) {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& p : entries_)
        if (p->name == name && !p->removed) p->spill = spill;
}

void Front::set_room(const std::string& name, bool room) {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& p : entries_)
        if (p->name == name && !p->removed && p->room != room) {
            p->room = room;
            changed_.notify_all();
        }
}

void Front::update(const std::string& name, const std::vector<std::string>& aliases,
                   int64_t wait_ms, bool required, bool cvec_names, int64_t max_model_len,
                   const std::string& declared_caps, bool reconfigured, const LoraConfig& lora,
                   const std::string& metadata, const std::string& request_defaults) {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& p : entries_)
        if (p->name == name && !p->removed) {
            p->aliases = aliases;
            p->wait_ms = wait_ms;
            p->required = required;
            p->cvec_names = cvec_names;
            p->max_model_len = max_model_len;
            p->declared_caps = declared_caps;
            p->lora = lora;
            p->metadata = metadata;
            p->request_defaults = request_defaults;
            if (reconfigured) p->caps.clear();
        }
}

bool Front::is_virtual(const std::string& name) const {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& p : entries_)
        if (!p->removed && (p->name == name ||
                            std::find(p->aliases.begin(), p->aliases.end(), name) != p->aliases.end()))
            return !p->members.empty();
    return false;
}

std::vector<std::string> Front::virtual_members(const std::string& name) const {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& p : entries_)
        if (!p->removed && (p->name == name ||
                            std::find(p->aliases.begin(), p->aliases.end(), name) != p->aliases.end()))
            return p->members;
    return {};
}

void Front::remove(const std::string& name, bool abort_waiters) {
    std::unique_lock<std::mutex> lk(mu_);
    for (size_t i = 0; i < entries_.size(); ++i) {
        Entry* e = entries_[i].get();
        if (e->name != name || e->removed) continue;
        e->removed = true;
        e->abort_waiters = abort_waiters;
        changed_.notify_all();
        changed_.wait(lk, [&] { return e->leases == 0 && e->waiting == 0; });
        for (size_t j = 0; j < entries_.size(); ++j)
            if (entries_[j].get() == e) { entries_.erase(entries_.begin() + (long)j); break; }
        return;
    }
}

void Front::loading(const std::string& name) {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& p : entries_)
        if (p->name == name && !p->removed) p->state = State::Loading;
    changed_.notify_all();
}

void Front::abandon(const std::string& name) {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& p : entries_)
        if (p->name == name && !p->removed && p->state == State::Loading) p->state = State::Cold;
    changed_.notify_all();
}

void Front::retry(const std::string& name) {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& p : entries_)
        if (p->name == name && !p->removed && p->state == State::Failed) p->state = State::Cold;
    changed_.notify_all();
}

void Front::set_parked(const std::string& name, bool parked) {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& p : entries_)
        if (p->name == name && !p->removed) {
            if (parked && p->state == State::Cold) p->state = State::Parked;
            else if (!parked && p->state == State::Parked) p->state = State::Cold;
        }
    changed_.notify_all();
}

void Front::fail(const std::string& name, const std::string& why, const char* code,
                 int64_t retry_ms) {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& p : entries_)
        if (p->name == name && !p->removed) {
            p->state = State::Failed;
            p->why = why;
            p->code = code;
            p->retry_ns = rad_mono_ns() + (uint64_t)std::max<int64_t>(retry_ms, 0) * 1000000ull;
            p->server = nullptr;
        }
    changed_.notify_all();
}

std::string Front::Entry::card_caps() const {
    if (!caps.empty()) return caps;
    if (declared_caps.empty() || cached_caps.empty()) return !declared_caps.empty() ? declared_caps
                                                                                : cached_caps;
    json c = json::parse(cached_caps, nullptr, false);
    const json d = json::parse(declared_caps, nullptr, false);
    if (!c.is_object() || !d.is_object()) return declared_caps;
    c.update(d);
    return c.dump();
}

void Front::seed_caps(const std::string& name, const std::string& caps) {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& p : entries_)
        if (p->name == name && !p->removed) p->cached_caps = caps;
}

void Front::attach(const std::string& name, const std::vector<std::string>& aliases, Server* s) {
    std::unique_lock<std::mutex> lk(mu_);
    Entry* e = nullptr;
    for (auto& p : entries_)
        if (p->name == name && !p->removed) e = p.get();
    if (!e) {
        entries_.push_back(std::make_unique<Entry>());
        e = entries_.back().get();
        e->name = name;
    }
    e->aliases = aliases;
    e->server = s;
    if (s) e->caps = s->capabilities_json();
    e->state = State::Open;
    e->why.clear();
    e->last_used_ns = rad_mono_ns();
    changed_.notify_all();
    const std::string learnt = s ? e->caps : std::string();
    lk.unlock();
    if (!learnt.empty() && caps_learnt_) caps_learnt_(name, learnt);
}

void Front::invalidate_sessions_cache(const std::string& name) {
    std::lock_guard<std::mutex> lk(sessions_mu_);
    sessions_read_.erase({ name, false });
    sessions_read_.erase({ name, true });
}

bool Front::detach(const std::string& name, int wait_ms) {
    std::unique_lock<std::mutex> lk(mu_);
    Entry* e = nullptr;
    for (auto& p : entries_)
        if (p->name == name && (p->state == State::Open || p->state == State::Closing)) e = p.get();
    if (!e) return true;
    e->state = State::Closing;
    changed_.notify_all();
    const bool idle = changed_.wait_for(lk, std::chrono::milliseconds(wait_ms),
                                        [&] { return e->leases == 0; });
    if (idle) {
        e->state = State::Cold;
        e->server = nullptr;
        changed_.notify_all();
    }
    lk.unlock();
    if (idle) invalidate_sessions_cache(name);
    return idle;
}

std::string Front::capabilities(const std::string& name) const {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& p : entries_)
        if (p->name == name && !p->removed) {
            Entry* t = routed_locked(p.get());
            if (!p->members.empty()) return pool_caps_locked(p.get(), t);
            return t ? t->card_caps() : std::string();
        }
    return std::string();
}

Front::Activity Front::activity(const std::string& name) const {
    std::lock_guard<std::mutex> lk(mu_);
    Activity a;
    for (auto& p : entries_)
        if (p->name == name && !p->removed) {
            /* A virtual name's activity is the member it currently routes to: what /admin/fleet
             * and the dashboards show for it is what could actually serve it right now. */
            const Entry* x = routed_locked(p.get());
            if (!x) x = p.get();
            a.state = x->state;
            a.leases = x->leases;
            a.waiting = x->waiting > 0
                ? x->waiting
                : (x->state != State::Open && x->wait_grace_ns > rad_mono_ns() ? 1 : 0);
            a.last_used_ns = x->last_used_ns;
            a.uses = x->uses;
            a.waits = x->waits;
            a.wait_s = x->wait_s;
            a.wait_le = x->wait_le;
        }
    return a;
}

std::vector<std::string> Front::names() const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<std::string> v;
    for (auto& p : entries_)
        if (!p->removed) v.push_back(p->name);
    return v;
}

int64_t Front::adapter_leases(const std::string& name, const std::string& adapter) const {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& p : entries_)
        if (p->name == name && !p->removed) {
            const auto it = p->adapter_leases.find(adapter);
            return it == p->adapter_leases.end() ? 0 : it->second;
        }
    return 0;
}

std::shared_ptr<void> Front::lease_entry(Entry* e, const std::string& adapter) {
    ++e->leases;
    ++e->uses;
    e->last_used_ns = rad_mono_ns();
    std::map<std::string, int64_t>* per = adapter.empty() ? nullptr : &e->adapter_leases;
    if (per) ++(*per)[adapter];
    return std::shared_ptr<void>(static_cast<void*>(e), [this, per, adapter](void* p) {
        std::lock_guard<std::mutex> lk(mu_);
        Entry* x = static_cast<Entry*>(p);
        --x->leases;
        if (per) {
            const auto it = per->find(adapter);
            if (it != per->end() && --it->second <= 0) per->erase(it);
        }
        x->last_used_ns = rad_mono_ns();
        changed_.notify_all();
    });
}

/* A hold on an open model's server that is not a use of the model: detach() waits for it, and the
 * idle clock and the use count do not see it. For the dashboard's reads. Under mu_. */
std::shared_ptr<void> Front::lease_quiet(Entry* e) {
    ++e->leases;
    ++e->quiet_leases;
    return std::shared_ptr<void>(static_cast<void*>(e), [this](void* p) {
        std::lock_guard<std::mutex> lk(mu_);
        Entry* x = static_cast<Entry*>(p);
        --x->leases;
        --x->quiet_leases;
        changed_.notify_all();
    });
}

std::string Front::peek(const std::string& model, const std::string& path) {
    Entry* e = nullptr;
    std::shared_ptr<void> hold;
    {
        std::lock_guard<std::mutex> lk(mu_);
        e = resolve(model);
        e = routed_locked(e);
        if (!e || e->removed || e->state != State::Open || !e->server) return std::string();
        hold = lease_quiet(e);
    }
    HttpRequest q;
    q.path = path;
    HttpResponse r = e->server->router().dispatch(std::move(q));
    return r.status == 200 && !r.streaming() ? std::move(r.body) : std::string();
}

Front::Entry* Front::resolve(const std::string& model) {
    if (utf8_valid_prefix(model) != model.size()) return nullptr;
    auto names = [](const Entry& e, const std::string& m) {
        if (e.name == m) return true;
        for (const std::string& a : e.aliases)
            if (a == m) return true;
        return false;
    };
    const std::string want = model.empty() ? std::string("default") : model;
    for (auto& p : entries_)
        if (!p->removed && names(*p, want)) return p.get();
    if (!model.empty()) {
        const size_t colon = model.find(':');
        if (colon != std::string::npos)
            for (auto& p : entries_)
                if (!p->removed && names(*p, model.substr(0, colon))) return p.get();
        return nullptr;
    }
    Entry* only = nullptr;
    int n = 0;
    for (auto& p : entries_)
        if (!p->removed) { only = p.get(); ++n; }
    return n == 1 ? only : nullptr;
}

Front::Ask Front::read_ask(const HttpRequest& q) {
    Ask a;
    json b = json::object();
    if (!q.form.empty()) {
        for (const FormPart& p : q.form) {
            if (p.name == "image" || p.name == "image[]") {
                ++a.refs;
            } else if (p.name == "size" || p.name == "width" || p.name == "height" ||
                       p.name == "seconds" || p.name == "priority" || p.name == "loras" || p.name == "n" ||
                       p.name == "lora" || p.name == "prompt") {
                b[p.name] = std::string(p.data.begin(), p.data.end());
            }
        }
    } else {
        bool over = false, deep = false;
        b = parse_json_bounded(q.body, 0, &over, &deep);
        if (!b.is_object()) return a;
        for (const char* k : { "images", "image" })
            if (const auto it = b.find(k); it != b.end() && !it->is_null() && *it != "")
                a.refs += it->is_array() ? (int64_t)it->size() : 1;
    }
    auto number = [&](const char* k, double* out) {
        const auto it = b.find(k);
        if (it == b.end()) return;
        double v = 0;
        if (it->is_number()) v = it->get<double>();
        else if (it->is_string()) v = std::strtod(it->get<std::string>().c_str(), nullptr);
        else return;
        if (std::isfinite(v)) *out = v;
    };
    double w = 0, h = 0, pri = 0, n = 0;
    if (const auto it = b.find("size"); it != b.end() && it->is_string()) {
        double sw = 0, sh = 0;
        if (std::sscanf(it->get<std::string>().c_str(), "%lfx%lf", &sw, &sh) == 2 &&
            std::isfinite(sw) && std::isfinite(sh)) {
            w = sw;
            h = sh;
        }
    }
    number("width", &w);
    number("height", &h);
    number("seconds", &a.seconds);
    number("priority", &pri);
    number("n", &n);
    a.width = (w > 0 && w <= 1e9) ? (int64_t)w : 0;
    a.height = (h > 0 && h <= 1e9) ? (int64_t)h : 0;
    if (!std::isfinite(a.seconds) || a.seconds < 0) a.seconds = 0;
    a.n = (n > 0 && n <= 1e9) ? (int64_t)n : 0;
    a.low = pri < 0;
    for (const char* k : { "loras", "lora" })
        if (const auto it = b.find(k); it != b.end() && !it->is_null() && !it->empty() &&
                                       *it != "")
            a.loras = true;
    if (const auto it = b.find("prompt"); it != b.end() && it->is_string())
        a.loras |= it->get<std::string>().find("<lora:") != std::string::npos;
    return a;
}

std::string Front::misfit(const std::string& caps, const Ask& a) {
    const json c = json::parse(caps.empty() ? std::string("{}") : caps, nullptr, false);
    if (!c.is_object()) return std::string();
    auto limit = [&](const char* k) {
        const auto it = c.find(k);
        return it != c.end() && it->is_number() ? it->get<double>() : -1.0;
    };
    auto num = [](double v) { return std::to_string((long long)v); };
    if (a.width > 0 && a.height > 0 && limit("image_max_output_pixels") >= 0 &&
        (double)a.width * (double)a.height > limit("image_max_output_pixels"))
        return "makes at most " + num(limit("image_max_output_pixels")) + " pixels an image";
    if (a.n > 0 && limit("image_max_batch") >= 0 && (double)a.n > limit("image_max_batch"))
        return "makes at most " + num(limit("image_max_batch")) + " images a request";
    if (a.refs > 0 && c.value("image_generation", false)) {
        if (!c.value("image_edit", true)) return "edits no pictures";
        if (limit("image_max_ref_images") >= 0 && (double)a.refs > limit("image_max_ref_images"))
            return "takes at most " + num(limit("image_max_ref_images")) + " pictures a request";
    }
    if (a.loras && c.contains("loras") && c["loras"] == false) return "takes no LoRA adapters";
    if (a.seconds > 0 && limit("video_max_frames") > 0 && limit("video_fps_num") > 0 &&
        limit("video_fps_den") > 0 &&
        a.seconds * limit("video_fps_num") / limit("video_fps_den") > limit("video_max_frames"))
        return "makes at most " + num(limit("video_max_frames")) + " frames a video";
    return std::string();
}

bool Front::fits(const std::string& caps, const Ask& a) { return misfit(caps, a).empty(); }

void Front::fill_defaults(HttpRequest* q, const std::string& path, const std::string& defaults) {
    if (defaults.empty() || q->method != "POST") return;
    const bool edit  = path == "/v1/images/edits" || path == "/images/edits";
    const bool gen   = path == "/v1/images/generations" || path == "/images/generations";
    const bool video = path == "/v1/videos";
    if (!edit && !gen && !video) return;
    const json d = json::parse(defaults, nullptr, false);
    if (!d.is_object()) return;
    /* The request's fields: the JSON body, or a form's text parts. */
    json b = json::object();
    if (!q->form.empty()) {
        for (const FormPart& p : q->form)
            if (p.filename.empty()) b[p.name] = p.data;
    } else {
        bool over = false, deep = false;
        b = parse_json_bounded(q->body, 0, &over, &deep);
        if (!b.is_object()) return;
    }
    auto given = [&](const char* k) {
        const auto it = b.find(k);
        return it != b.end() && !it->is_null();
    };
    /* A video's `target` sizes it by aspect_ratio and short_edge; a form carries it as text. */
    json target = given("target") ? b["target"] : json::object();
    if (target.is_string()) {
        bool tover = false, tdeep = false;
        target = parse_json_bounded(target.get<std::string>(), 0, &tover, &tdeep);
    }
    const bool target_sized = target.is_object() &&
                              ((target.contains("aspect_ratio") && !target["aspect_ratio"].is_null()) ||
                               (target.contains("short_edge") && !target["short_edge"].is_null()));
    const bool tagged = given("prompt") && b["prompt"].is_string() &&
                        b["prompt"].get<std::string>().find("<lora:") != std::string::npos;
    json add = json::object();
    for (const auto& [k, v] : d.items()) {
        if (given(k.c_str()) || k.starts_with("recommended_")) continue;
        if ((k == "rebalance" || k == "shift_terminal") && video) continue;
        if ((k == "latent_upscale" || k == "upscale_refine_steps") && !video) continue;
        if (k == "size" && (edit || given("width") || given("height") || target_sized)) continue;
        if (k == "guidance_scale" && !video && given("true_cfg_scale")) continue;
        if (k == "loras" && (given("lora") || tagged)) continue;
        add[k] = v;
    }
    /* Refine steps count only after an upscale, the request's or the default's. */
    if (add.contains("upscale_refine_steps")) {
        const json& f = add.contains("latent_upscale") ? add["latent_upscale"] : b.value("latent_upscale", json());
        const double up = f.is_number()   ? f.get<double>()
                        : f.is_string()   ? std::strtod(f.get<std::string>().c_str(), nullptr)
                                          : 0.0;
        if (!(up > 1.0)) add.erase("upscale_refine_steps");
    }
    if (add.empty()) return;
    if (!q->form.empty()) {
        for (const auto& [k, v] : add.items())
            q->form.push_back(FormPart{ k, "", "", v.is_string() ? v.get<std::string>() : v.dump() });
        return;
    }
    for (const auto& [k, v] : add.items()) b[k] = v;
    q->body = b.dump(-1, ' ', false, json::error_handler_t::replace);
}

/* A card with the request defaults it is served with (Front::fill_defaults): the object itself as
 * `request_defaults`, and the capabilities that state what a request that omits a field gets. */
static void show_defaults(json* card, const std::string& defaults) {
    if (defaults.empty()) return;
    const json d = json::parse(defaults, nullptr, false);
    if (!d.is_object()) return;
    json fields = d;
    fields.erase("recommended_steps");
    fields.erase("recommended_guidance");
    if (!fields.empty()) (*card)["request_defaults"] = std::move(fields);
    const auto c = card->find("capabilities");
    if (c == card->end() || !c->is_object()) return;
    json& caps = *c;
    static const char* const kShown[][2] = {
        { "num_inference_steps", "image_default_steps" }, { "num_inference_steps", "video_default_steps" },
        { "size", "image_default_size" },                 { "size", "video_default_size" },
        { "upscale_refine_steps", "video_upscale_refine_steps" },
    };
    for (const auto& [field, k] : kShown)
        if (d.contains(field) && caps.contains(k)) caps[k] = d[field];
    if (d.contains("guidance_scale") && caps.value("image_generation", false)) {
        const double g = d["guidance_scale"].get<double>();
        const auto off = caps.find("image_guidance_off");
        const bool guided = off == caps.end() || !off->is_number() || g > off->get<double>();
        if (off != caps.end() && off->is_number()) caps["image_negative_prompt"] = guided;
        if (guided) caps["image_default_guidance"] = g;
        else caps.erase("image_default_guidance");
    }
    for (const char* kind : { "image", "video" })
        if (caps.value(std::string(kind) + "_generation", false))
            for (const char* r : { "steps", "guidance" })
                if (d.contains(std::string("recommended_") + r))
                    caps[std::string(kind) + "_recommended_" + r] = d[std::string("recommended_") + r];
}

std::string Front::pool_caps(const std::string& routed, const std::vector<std::string>& members) {
    json c = json::parse(routed.empty() ? std::string("{}") : routed, nullptr, false);
    if (!c.is_object() || c.empty()) return routed;
    std::vector<json> known;
    for (const std::string& m : members) {
        json j = json::parse(m.empty() ? std::string("{}") : m, nullptr, false);
        if (j.is_object() && !j.empty()) known.push_back(std::move(j));
    }
    /* The limits fit() reads become the widest a known member states; one that states none
     * takes anything, so the pool does too. */
    for (const char* k : { "image_max_batch", "image_max_output_pixels" }) {
        if (!c.contains(k) || !c[k].is_number()) continue;
        for (const json& j : known) {
            const auto it = j.find(k);
            if (it == j.end() || !it->is_number()) { c.erase(k); break; }
            if (it->get<double>() > c[k].get<double>()) c[k] = *it;
        }
    }
    const bool had_edit = c.value("image_edit", true);
    bool widened_edit = false;
    for (const json& j : known)
        if (!c.value("image_edit", true) && j.value("image_edit", true)) {
            c["image_edit"] = true;
            widened_edit = true;
        }
    if (widened_edit || (had_edit && c.contains("image_max_ref_images") &&
                         c["image_max_ref_images"].is_number())) {
        bool unlimited = false;
        bool have_limit = !widened_edit;
        double best = have_limit ? c["image_max_ref_images"].get<double>() : 0.0;
        for (const json& j : known) {
            if (!j.value("image_edit", true)) continue;
            const auto it = j.find("image_max_ref_images");
            if (it == j.end() || !it->is_number()) { unlimited = true; break; }
            if (!have_limit || it->get<double>() > best) {
                best = it->get<double>();
                have_limit = true;
            }
        }
        if (unlimited || !have_limit) c.erase("image_max_ref_images");
        else c["image_max_ref_images"] = (int64_t)best;
    }
    auto seconds = [](const json& j) {
        const double n = j.value("video_fps_num", 0.0), d = j.value("video_fps_den", 0.0);
        return n > 0 && d > 0 && j.value("video_max_frames", 0.0) > 0
                   ? j.value("video_max_frames", 0.0) * d / n : -1.0;
    };
    if (seconds(c) > 0)
        for (const json& j : known) {
            if (seconds(j) < 0) { c.erase("video_max_frames"); break; }
            if (seconds(j) > seconds(c))
                for (const char* k : { "video_max_frames", "video_fps_num", "video_fps_den" }) c[k] = j[k];
        }
    if (c.contains("loras") && c["loras"] == false)
        for (const json& j : known)
            if (!j.contains("loras") || j["loras"] != false) {
                if (j.contains("loras")) c["loras"] = j["loras"];
                else c.erase("loras");
                break;
            }
    /* As many adapter combinations, at as high a rank, as the widest member taking adapters
     * holds; one that states none leaves the pool stating none. */
    if (c.value("loras", false))
        for (const char* k : { "max_loras", "max_lora_rank" }) {
            bool unknown = false;
            for (const json& j : known) {
                if (!j.value("loras", false)) continue;
                const auto it = j.find(k);
                if (it == j.end() || !it->is_number()) { unknown = true; break; }
                if (!c.contains(k) || it->get<double>() > c[k].get<double>()) c[k] = *it;
            }
            if (unknown) c.erase(k);
        }
    return c.dump();
}

std::string Front::pool_caps_locked(const Entry* virt, const Entry* routed) const {
    std::vector<std::string> members;
    for (const std::string& m : virt->members)
        for (auto& p : entries_)
            if (!p->removed && p->name == m) { members.push_back(p->card_caps()); break; }
    return pool_caps(routed ? routed->card_caps() : std::string(), members);
}

Front::Entry* Front::routed_locked(Entry* e, const Ask* ask) const {
    if (!e || e->members.empty()) return e;
    const Ask none;
    const Ask& a = ask ? *ask : none;
    /* Fit first: the members that would accept the request; when none would, all of them, and
     * the one chosen refuses it as it would by its own name. */
    std::vector<Entry*> pool, fit;
    for (const std::string& m : e->members)
        for (auto& p : entries_)
            if (!p->removed && p->name == m) {
                pool.push_back(p.get());
                if (!ask || fits(p->card_caps(), a)) fit.push_back(p.get());
                break;
            }
    if (!fit.empty()) pool.swap(fit);
    const uint64_t now = rad_mono_ns();
    auto held = [&](const Entry* x) { return x->state == State::Failed && now < x->retry_ns; };
    auto load = [](const Entry* x) { return x->leases - x->quiet_leases + x->waiting; };
    /* The first open member in the list takes the request. With `balance`, open members share
     * the load instead: the one with the fewest responses in flight takes it (quiet leases --
     * dashboard reads, probes -- are not load), the earlier in the list on a tie, so an idle pool
     * still answers from its front. lease() takes the lease under the same lock, so a burst
     * spreads instead of every request reading the same count. */
    Entry* open = nullptr;
    Entry* loading = nullptr;
    Entry* parked = nullptr;
    for (Entry* p : pool) {
        if (p->state == State::Open &&
            (!open ||
             (e->balance && (p->leases - p->quiet_leases) < (open->leases - open->quiet_leases))))
            open = p;
        if (!loading && p->state == State::Loading) loading = p;
        if (!parked && p->state == State::Parked) parked = p;
    }
    if (open) {
        if (e->spill <= 0 || a.low || load(open) < e->spill) return open;
        /* The open member is busy: new requests go to another that is open below the
         * threshold, else one loading, else one that comes on without displacing busy work. */
        for (Entry* p : pool)
            if (p != open && p->state == State::Open && load(p) < e->spill) return p;
        if (loading) return loading;
        for (Entry* p : pool)
            if ((p->state == State::Cold || p->state == State::Parked) && p->room && !held(p))
                return p;
        return open;
    }
    if (loading) return loading;
    /* Nothing serves it yet: demand asks the first member with room, else a parked one, else the
     * first preference failure does not hold; when all are within their retry window, name the
     * first anyway, so the refusal can carry its Retry-After. */
    if (!a.low)
        for (Entry* p : pool)
            if (p->room && !held(p)) return p;
    if (parked) return parked;
    for (Entry* p : pool)
        if (!held(p)) return p;
    return pool.empty() ? nullptr : pool.front();
}

Front::Got Front::lease(const std::string& model, const std::string& path, int64_t wait_ms,
                        uint64_t* until_ns, Entry** out, std::shared_ptr<void>* held,
                        HttpResponse* refusal, bool operator_ok, bool* via_virtual,
                        const std::function<bool()>& peer_gone, const Ask* ask,
                        uint64_t* began_ns) {
    std::unique_lock<std::mutex> lk(mu_);
    *out = nullptr;
    if (via_virtual) *via_virtual = false;
    Entry* e = resolve(model);
    if (!e) {
        std::string serving;
        for (auto& p : entries_)
            if (!p->removed) serving += (serving.empty() ? "" : ", ") + p->name;
        *refusal = model.empty()
            ? refuse(path, 400, "invalid_request_error",
                     "this server serves several models (" + serving + "); name one with `model`")
            : refuse(path, 404, "not_found_error",
                     "no model '" + model + "' is served here (serving: " + serving + ")");
        return Got::Refused;
    }
    /* A model not open: ask for it and wait (docs/MULTIMODEL.md §8.2). The entry's own timeout
     * bounds the whole wait; `wait_ms` only a slice of it, for the keepalive. A virtual name is
     * not a server: it routes to a member (docs/MULTIMODEL.md §8.5), and re-routes on every
     * wake-up, so a handover to a sibling is followed rather than waited through. */
    Entry* virt = e->members.empty() ? nullptr : e;
    if (via_virtual) *via_virtual = virt != nullptr;
    Entry* t = routed_locked(e, ask);
    if (!t) {
        *refusal = refuse(path, 503, "service_unavailable",
                          "model '" + e->name + "' is virtual and names no member it could serve");
        return Got::Refused;
    }
    const uint64_t t0 = rad_mono_ns();
    uint64_t own = 0, own_began = 0;
    if (!until_ns) until_ns = &own;
    if (!began_ns) began_ns = &own_began;
    if (*until_ns == 0) {
        *began_ns = t0;
        *until_ns = t0 + (uint64_t)std::max<int64_t>(t->wait_ms, 0) * 1000000ull;
    } else if (*began_ns == 0) {
        *began_ns = t0;
    }
    const auto now = std::chrono::steady_clock::now();
    const auto limit = now + std::chrono::nanoseconds(*until_ns > t0 ? *until_ns - t0 : 0);
    const auto slice = wait_ms < 0 ? limit : std::min(limit, now + std::chrono::milliseconds(wait_ms));
    /* What a refusal names: the member, and for a virtual name the name the request carried. */
    auto named = [&](const Entry* x) {
        return virt ? virt->name + "' routes to '" + x->name : x->name;
    };
    ++t->waiting;
    /* The virtual name the request came through is counted as waited on too: removing it (a
     * reload that drops the id) then drains behind this wait, which keeps reading its members. */
    if (virt) ++virt->waiting;
    /* Out of memory for now: the request waits for the load to be asked for again, when that
     * comes before its own wait ends. */
    auto waits_out = [&](const Entry* x) {
        return x->code == "insufficient_memory" && x->retry_ns < *until_ns;
    };
    for (;;) {
        if (t->removed || (virt && virt->removed && virt->abort_waiters)) break;
        if (t->state == State::Open) break;
        if (peer_gone && peer_gone()) break;
        if (t->state == State::Failed) {
            if (rad_mono_ns() >= t->retry_ns) t->state = State::Cold;
            else if (!waits_out(t)) break;
        }
        if ((t->state == State::Cold || t->state == State::Parked) && demand_) demand_(t->name);
        if (stopping()) break;
        auto wake_at = peer_gone
            ? std::min(slice, std::chrono::steady_clock::now() + std::chrono::milliseconds(100))
            : slice;
        if (t->state == State::Failed) {
            const uint64_t tn = rad_mono_ns();
            wake_at = std::min(wake_at, std::chrono::steady_clock::now() +
                                            std::chrono::nanoseconds(t->retry_ns > tn ? t->retry_ns - tn : 0));
        }
        const std::cv_status woke = changed_.wait_until(lk, wake_at);
        if (!virt && !t->members.empty()) {
            /* A hot reload converted this ordinary model into a virtual pool while we waited.
             * Promote to virtual routing: t's existing waiting count becomes virt->waiting. */
            virt = t;
            if (via_virtual) *via_virtual = true;
            Entry* n = routed_locked(virt, ask);
            if (!n || n == virt || n->removed) {
                --virt->waiting;
                changed_.notify_all();
                *refusal = refuse(path, 503, "service_unavailable",
                                  "model '" + virt->name +
                                      "' is virtual and names no member it could serve");
                return Got::Refused;
            }
            t = n;
            ++t->waiting;
            changed_.notify_all();
        } else if (virt && virt->members.empty()) {
            /* A hot reload converted this virtual pool into an ordinary model while we waited.
             * Release the old member's wait count; virt->waiting becomes t->waiting. */
            --t->waiting;
            t = virt;
            virt = nullptr;
            if (via_virtual) *via_virtual = false;
            changed_.notify_all();
        } else if (virt) {
            /* Followed only onto a member that serves sooner: a choice between members not
             * yet loading stays made, so two loads never start for one request. */
            Entry* n = routed_locked(virt, ask);
            if (n && n != t && !n->removed &&
                (n->state == State::Open || n->state == State::Loading)) {
                --t->waiting;
                t = n;
                ++t->waiting;
                changed_.notify_all();
            }
        }
        if (woke == std::cv_status::timeout && std::chrono::steady_clock::now() >= slice) break;
    }
    --t->waiting;
    if (virt) --virt->waiting;
    changed_.notify_all();
    if (t->state != State::Open && peer_gone && peer_gone()) {
        if (t->waiting == 0) t->wait_grace_ns = 0;
        *refusal = HttpResponse::json_body(499, "{\"error\":{\"message\":\"client disconnected\"}}");
        return Got::Refused;
    }
    if (t->removed || (virt && virt->removed && virt->abort_waiters)) {
        const std::string gone = virt && virt->removed ? virt->name : named(t);
        *refusal = refuse(path, 404, "not_found_error",
                          "model '" + gone + "' is no longer served here");
        return Got::Refused;
    }
    if (t->state == State::Failed && waits_out(t) && std::chrono::steady_clock::now() < limit &&
        !stopping()) {
        t->wait_grace_ns = rad_mono_ns() + 2000000000ull;
        return Got::Waiting;
    }
    if (t->state == State::Failed) {
        /* The failure prose quotes fetch errors and filesystem paths: operator-facing. A
         * stranger learns the model failed -- that is public anyway -- never why. */
        const bool again = t->code != "weights_unavailable" && t->code != "unsupported";
        *refusal = refuse(path, again ? 503 : 500, again ? "service_unavailable" : "server_error",
                          "model '" + named(t) + "' could not be loaded" +
                              (operator_ok ? ": " + t->why : std::string()),
                          t->code.c_str());
        const uint64_t tr = rad_mono_ns();
        if (again)
            refusal->set_header("Retry-After", std::to_string(t->retry_ns > tr
                                                                  ? (t->retry_ns - tr) / 1000000000ull + 1
                                                                  : 1));
        return Got::Refused;
    }
    if (t->state != State::Open) {
        if (std::chrono::steady_clock::now() < limit && !stopping()) {
            t->wait_grace_ns = rad_mono_ns() + 2000000000ull;
            return Got::Waiting;
        }
        *refusal = refuse(path, 503, "service_unavailable",
                          "model '" + named(t) + "' is " + state_name(t->state) +
                              " and did not open within the load timeout; try again",
                          "load_timeout");
        refusal->set_header("Retry-After", "5");
        return Got::Refused;
    }
    t->wait_grace_ns = 0;
    *out = t;
    /* A request may name an adapter within the model's name (`base:adapter`): the base's server
     * runs it and the base's lease covers it, but what is running is the named tail. A model's
     * own name carries no colon (the fleet's config reserves it), so a name that resolved
     * through the colon rule carries the adapter as what stands after it. A virtual name carries
     * no adapters of its own; the tail of `virtual:tail` reaches the routed member's server the
     * way a base's tail reaches its own. */
    std::string adapter;
    {
        const size_t colon = model.find(':');
        if (colon != std::string::npos && colon + 1 < model.size()) {
            const std::string base = model.substr(0, colon);
            /* An alias of either an ordinary model or a virtual id carries a member's adapter
             * exactly as the canonical name itself does. */
            if (e->name == base ||
                std::find(e->aliases.begin(), e->aliases.end(), base) != e->aliases.end() ||
                (virt && std::find(virt->aliases.begin(), virt->aliases.end(), base) !=
                             virt->aliases.end()))
                adapter = model.substr(colon + 1);
        }
    }
    *held = lease_entry(t, adapter);
    const uint64_t done_ns = rad_mono_ns();
    const double waited = (double)(done_ns > *began_ns ? done_ns - *began_ns : 0) * 1e-9;
    ++t->waits;
    t->wait_s += waited;
    for (size_t k = 0; k < kWaitLe.size(); ++k)
        if (waited <= kWaitLe[k]) ++t->wait_le[k];
    return Got::Leased;
}

/* A request reaches its server naming it the way a process of one model spells it: `base:adapter`
 * arrives as the adapter's own name, and a request that came through a virtual id (§8.5) as the
 * member's own name -- or, with an adapter tail, as that tail. In place: the query, the form
 * field, or the body's top-level string. `via_virtual` is the lease's verdict under the lock;
 * this reads no entry, so a reload that flips the name afterward cannot redecide the request. */
void Front::serve_as(HttpRequest* q, const std::string& model, const std::string& target,
                     bool via_virtual) const {
    const size_t colon = model.find(':');
    const std::string tail = colon == std::string::npos ? std::string() : model.substr(colon + 1);
    if (!via_virtual && colon == std::string::npos) return;
    const std::string want = via_virtual && tail.empty() ? target : tail;
    auto it = q->query.find("model");
    if (it != q->query.end()) { it->second = want; return; }
    for (FormPart& p : q->form)
        if (p.name == "model") { p.data = want; return; }
    size_t b = 0, e = 0;
    if (!json_top_string(q->body, "model", &b, &e)) return;
    if (!via_virtual) {
        /* The splice as it has always worked: the body's own bytes after a raw colon, escapes
         * and all -- a name spelled with an escape where the colon would be is left alone. */
        const std::string raw = q->body.substr(b, e - b);
        const size_t c = raw.find(':');
        if (c != std::string::npos) q->body.replace(b, e - b, raw.substr(c + 1));
        return;
    }
    /* The virtual name was matched on decoded text; write the member's name (or the adapter
     * tail) back escaped for the JSON string it stands in. */
    const std::string esc = json(want).dump(-1, ' ', false, json::error_handler_t::replace);
    q->body.replace(b, e - b, esc.substr(1, esc.size() - 2));
}

/* The body asks for a streamed answer: its top-level `stream` is true. */
static bool wants_stream(const HttpRequest& q) {
    size_t b = 0, e = 0;
    return !q.body.empty() && json_top_value(q.body, "stream", &b, &e) &&
           q.body.compare(b, e - b, "true") == 0;
}

std::vector<std::pair<Front::Entry*, std::shared_ptr<void>>> Front::hold_open(bool include_draining_jobs) {
    std::vector<std::pair<Entry*, std::shared_ptr<void>>> held;
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& p : entries_)
        if (!p->removed && p->server &&
            (p->state == State::Open || (include_draining_jobs && p->state == State::Closing)))
            held.emplace_back(p.get(), lease_quiet(p.get()));
    return held;
}

/* The path Router::match actually dispatches on: split_path (http.cpp) drops empty segments,
 * so "//stats" and "/stats/" ARE the route "/stats". Every guard that compares path text must
 * read the canonical form, or a slash turns any exact match into a bypass. */
static std::string path_canonical(const std::string& p) {
    std::string out;
    out.reserve(p.size());
    for (const char c : p)
        if (c != '/' || out.empty() || out.back() != '/') out += c;
    if (out.size() > 1 && out.back() == '/') out.pop_back();
    return out;
}

void Front::fill_member_defaults(HttpRequest* q, const std::string& model, const Entry* member) {
    if (model.find(':') != std::string::npos) return;
    std::string defaults;
    {
        std::lock_guard<std::mutex> lk(mu_);
        defaults = member->request_defaults;
    }
    fill_defaults(q, path_canonical(q->path), defaults);
}

bool Front::dashboard_read(const HttpRequest& q) {
    if (q.method != "GET") return false;
    const std::string p = path_canonical(q.path);
    return p == "/stats" || p == "/sessions" || p == "/graph" ||
           p == "/server_info" || p == "/admin/control-vector" || p == "/admin/control-vectors";
}

std::optional<HttpResponse> Front::cold_loras(const std::string& model) {
    LoraConfig lora;
    {
        std::lock_guard<std::mutex> lk(mu_);
        const Entry* r = routed_locked(resolve(model));
        if (!r || r->state == State::Open || !r->lora.enabled()) return std::nullopt;
        /* A loaded text model answers 404 here: only a generator lists adapters, and that is
         * known once the model has opened or the fleet file declares it. */
        const json caps = json::parse(r->card_caps().empty() ? "{}" : r->card_caps(), nullptr, false);
        bool generator = false;
        for (const char* k : {"image_generation", "video_generation", "audio_generation", "shape_generation"})
            generator = generator ||
                (caps.is_object() && caps.contains(k) && caps.at(k).is_boolean() &&
                 caps.at(k).get<bool>());
        if (!generator) return std::nullopt;
        lora = r->lora;
    }
    /* What Engine::gen_loras answers after a fresh load: the files under --lora-dir and the
     * adapters --lora names. Runtime loads and unloads (/v1/load_lora_adapter) are not seen. */
    std::map<std::string, std::string> adapters = lora::discovered_adapters(lora.dir);
    for (const auto& [name, path] : lora.adapters) adapters[name] = path;
    return HttpResponse::json_body(
        200, json{{"object", "list"}, {"data", lora::listing(adapters)}}.dump());
}

/* The routes Server::count_tokens answers. */
static bool counts_tokens(const std::string& path) {
    return path == "/v1/chat/completions/input_tokens" ||
           path == "/chat/completions/input_tokens" || path == "/v1/messages/count_tokens" ||
           path == "/v1/responses/input_tokens" || path == "/responses/input_tokens";
}

std::optional<HttpResponse> Front::cold_count(const HttpRequest& q, const std::string& model) {
    if (!counter_) return std::nullopt;
    std::string name;
    {
        std::lock_guard<std::mutex> lk(mu_);
        /* A virtual id's members may count differently; the lease decides which one answers. */
        const Entry* r = resolve(model);
        if (!r || !r->members.empty() || r->state == State::Open || r->state == State::Failed)
            return std::nullopt;
        const json caps =
            json::parse(r->card_caps().empty() ? "{}" : r->card_caps(), nullptr, false);
        if (!caps.is_object() || !caps.contains("chat") || !caps.at("chat").is_boolean() ||
            !caps.at("chat").get<bool>())
            return std::nullopt;
        name = r->name;
    }
    const std::shared_ptr<Server> s = counter_(name);
    if (!s) return std::nullopt;
    HttpRequest c = q;
    serve_as(&c, model, name, false);
    HttpResponse r = s->router().dispatch(std::move(c));
    if (r.status != 200) return std::nullopt;
    return r;
}

/* A re-tune or deletion of a control vector. Uploads die with the model, so a model that is not
 * open holds nothing of the caller's to change, and loading it to find that out would be paid for
 * nothing. An upload (POST on the collection) does bring it back. */
static bool control_vector_change(const HttpRequest& q) {
    return (q.method == "POST" || q.method == "DELETE") &&
           path_canonical(q.path).starts_with("/admin/control-vectors/");
}

/* The routes Server::register_routes marks guarded are the ones whose handlers answer the local
 * operator only keyless. The front reads that mark back off its own copied routes (each guarded
 * at registration in server.cpp) rather than re-listing it: one source, and the match is the
 * router's -- so slash forms and the DELETE /sessions/:label shape decide exactly as the handler
 * is reached, and a route cannot be guarded in one place and not the other. */
bool Front::guarded_route(const HttpRequest& q) const {
    return router_.guarded(q.method, q.path);
}

void Front::keep_job(const std::string& id, int64_t expires_at, int64_t max_kept, Handler answer,
                     std::string prefix) {
    std::lock_guard<std::mutex> lk(jobs_mu_);
    const int64_t now = (int64_t)std::time(nullptr);
    jobs_.erase(std::remove_if(jobs_.begin(), jobs_.end(),
                               [&](const KeptJob& j) { return j.expires_at <= now || j.id == id; }),
                jobs_.end());
    jobs_.push_back(KeptJob{ id, expires_at, std::move(answer), std::move(prefix) });
    const size_t cap = (size_t)std::max<int64_t>(max_kept, 1);
    if (jobs_.size() > cap) jobs_.erase(jobs_.begin(), jobs_.end() - (std::ptrdiff_t)cap);
}

std::shared_ptr<void> Front::hold_active_job(const Server* server) {
    if (!server) return {};
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& p : entries_)
        if (!p->removed && p->server == server &&
            (p->state == State::Open || p->state == State::Closing))
            return lease_quiet(p.get());
    return {};
}

Handler Front::kept_job(const HttpRequest& q) {
    const std::string path = path_canonical(q.path);
    if (!id_route(path)) return nullptr;
    const std::string id = route_id(path);
    const size_t pfx_len = path.starts_with("/status/") ? 8 : 11;
    const std::string tail = path.size() > pfx_len + id.size() ? path.substr(pfx_len + id.size()) : "";
    const bool is_status = path.starts_with("/status/");
    if (is_status) {
        if (q.method != "GET" || !tail.empty()) return nullptr;
    } else {
        const bool ok_get = q.method == "GET" && (tail.empty() || tail == "/content");
        const bool ok_del = q.method == "DELETE" && tail.empty();
        if (!ok_get && !ok_del) return nullptr;
    }
    const int64_t now = (int64_t)std::time(nullptr);
    std::lock_guard<std::mutex> lk(jobs_mu_);
    for (size_t i = 0; i < jobs_.size(); ++i) {
        if (jobs_[i].id != id) continue;
        if (jobs_[i].expires_at <= now) {
            jobs_.erase(jobs_.begin() + (std::ptrdiff_t)i);
            return nullptr;
        }
        if (!jobs_[i].prefix.empty() && !path.starts_with(jobs_[i].prefix)) continue;
        Handler h = jobs_[i].answer;
        if (q.method == "DELETE" && !is_status && tail.empty())
            jobs_.erase(jobs_.begin() + (std::ptrdiff_t)i);
        return h;
    }
    return nullptr;
}

Server* Front::partner(const std::string& model, std::shared_ptr<void>* held,
                       const std::function<bool()>& cancel) {
    Entry* e = nullptr;
    HttpResponse refusal;
    if (model.empty() ||
        lease(model, "", -1, nullptr, &e, held, &refusal, /*operator_ok=*/false, nullptr,
              cancel) != Got::Leased)
        return nullptr;
    return e->server;
}

void Front::partner_candidates(const std::string& model, std::vector<PartnerCandidate>* out,
                               const std::function<bool()>& cancel) {
    if (!out) return;
    out->clear();
    if (model.empty()) return;
    {
        std::lock_guard<std::mutex> lk(mu_);
        Entry* r = resolve(model);
        if (r && !r->members.empty()) {
            for (const std::string& m : r->members) {
                Entry* me = resolve(m);
                if (!me || !me->members.empty() || me->state != State::Open || !me->server)
                    continue;
                std::shared_ptr<void> h = lease_quiet(me);
                PartnerCandidate c;
                c.name = me->name;
                c.server = me->server;
                /* Count only active non-quiet leases so temporary quiet holds (/metrics, /health,
                 * or concurrent candidate probes) never skew DP prefill load balancing. */
                c.busy = std::max<int64_t>(0, me->leases - me->quiet_leases);
                c.held = std::move(h);
                out->push_back(std::move(c));
            }
            if (!out->empty()) return;
        }
    }
    /* Non-virtual model, or cold virtual pool: wake via partner(). */
    Entry* e = nullptr;
    std::shared_ptr<void> held;
    HttpResponse refusal;
    if (lease(model, "", -1, nullptr, &e, &held, &refusal, /*operator_ok=*/false, nullptr,
              cancel) == Got::Leased &&
        e && e->server) {
        PartnerCandidate c;
        c.name = e->name;
        c.server = e->server;
        c.busy = 0;
        c.held = std::move(held);
        out->push_back(std::move(c));
    }
}

void Front::note_partner_use(const std::string& name) {
    if (name.empty()) return;
    std::lock_guard<std::mutex> lk(mu_);
    Entry* e = resolve(name);
    if (!e || e->removed) return;
    ++e->uses;
    e->last_used_ns = rad_mono_ns();
}

HttpResponse Front::forward(HttpRequest q) {
    const std::string canonical = path_canonical(q.path);
    const bool names_job = id_route(canonical);
    if (names_job) q.path = canonical;
    if (Handler kept = kept_job(q)) return kept(q);
    const bool validation = q.method == "POST" && canonical == "/v1/loras/validate";
    std::string model;
    if (validation) {
        bool over = false, deep = false;
        const json body = parse_json_bounded(q.body, 0, &over, &deep);
        if (!body.is_object() || !body.contains("model") || !body["model"].is_string() ||
            body["model"] == "")
            return refuse(q.path, 400, "invalid_request_error", "expected a nonempty model ID");
        model = body["model"].get<std::string>();
        if (auto it = q.query.find("model"); it != q.query.end() && it->second != model)
            return refuse(q.path, 400, "invalid_request_error", "query and body name different models");
    } else {
        model = requested_model(q);
    }
    if (model.empty() && names_job) {
        /* The default model is irrelevant to a job id. Polling must never start a cold model. */
        const std::string id = route_id(q.path);
        const bool shape = q.path.starts_with("/status/");
        for (auto& [entry, hold] : hold_open(/*include_draining_jobs=*/true)) {
            if (!(shape ? entry->server->holds_shape(id) : entry->server->holds_video(id))) continue;
            HttpResponse response = entry->server->router().dispatch(q);
            if (response.status == 404 || response.status == 501) continue;
            hold_until_close(response, hold);
            return response;
        }
        /* The worker may have finished and its model closed after the first lookup. */
        if (Handler kept = kept_job(q)) return kept(q);
        return refuse(q.path, 404, "not_found_error", "no model holds " + q.path);
    }
    if (q.method == "GET" && canonical == "/v1/loras")
        if (std::optional<HttpResponse> listed = cold_loras(model)) return std::move(*listed);
    if (q.method == "POST" && counts_tokens(canonical))
        if (std::optional<HttpResponse> counted = cold_count(q, model)) return std::move(*counted);
    /* A dashboard read is not a use of the model: it does not bring one back, and it does not
     * keep one that nobody asks anything of from going idle. */
    const bool cvec_change = control_vector_change(q);
    const bool pcache_save = q.method == "POST" && canonical == "/admin/prefix-cache/save";
    if (dashboard_read(q) || validation || cvec_change || pcache_save) {
        Entry* r = nullptr;
        bool via_virtual = false;
        std::shared_ptr<void> hold;
        {
            std::lock_guard<std::mutex> lk(mu_);
            Entry* a = resolve(model);
            if (validation && (!a || (a->name != model &&
                std::find(a->aliases.begin(), a->aliases.end(), model) == a->aliases.end())))
                return refuse(q.path, 404, "not_found_error", "unknown model");
            via_virtual = a && !a->members.empty();
            r = routed_locked(a);
            if (r && r->state != State::Open)
                return refuse(q.path, 409, "model_not_open",
                              "model '" +
                                  (via_virtual ? a->name + "' routes to '" + r->name : r->name) +
                                  "' is " + state_name(r->state) +
                                  (cvec_change ? "; a re-tune or deletion does not bring it back "
                                                 "(an upload does)"
                                               : "; this read does not bring it back"));
            if (r && r->server) hold = lease_quiet(r);
        }
        if (hold) {
            const bool sessions = canonical == "/sessions";
            const std::string name = r->name;
            const bool priv = q.authenticated || (r->server && r->server->local_operator(q));
            const uint64_t now = rad_mono_ns();
            if (sessions) {
                std::lock_guard<std::mutex> lk(sessions_mu_);
                const auto it = sessions_read_.find({ name, priv });
                if (it != sessions_read_.end() && now - it->second.first < kSessionsKeepNs) {
                    HttpResponse kept;
                    kept.status = 200;
                    kept.content_type = "application/json";
                    kept.body = it->second.second;
                    kept.set_header("Cache-Control", "no-store");
                    return kept;
                }
            }
            /* The member's server is asked by the name it serves: a plain name keeps base's
             * spelling exactly, `base:adapter` strip included (skipped for validation), and a name
             * that came through a virtual id arrives as the member. */
            if (!validation || via_virtual) serve_as(&q, model, r->name, via_virtual);
            HttpResponse resp = r->server->router().dispatch(std::move(q));
            if (sessions && resp.status == 200) {
                std::lock_guard<std::mutex> lk(sessions_mu_);
                sessions_read_[{ name, priv }] = { now, resp.body };
            }
            hold_until_close(resp, hold);
            return resp;
        }
    }
    Entry* e = nullptr;
    std::shared_ptr<void> l;
    HttpResponse refusal;
    /* A guarded route asked by someone the handler will refuse brings its model back for a
     * 403 alone: the wake fetched, evicted, and charged for nothing. Answer the not-open
     * state here and the stranger's request never touches the scheduler. An open model still
     * dispatches -- its handler is the guard that answers -- and so does everything once the
     * operator asks, rule or no rule. */
    if (guarded_route(q) && operator_rule_ && !operator_rule_(q)) {
        std::lock_guard<std::mutex> lk(mu_);
        Entry* a = resolve(model);
        Entry* r = routed_locked(a);
        if (r && r->state != State::Open) {
            const bool via_virtual = a && !a->members.empty();
            return refuse(q.path, 409, "model_not_open",
                          "model '" +
                              (via_virtual ? a->name + "' routes to '" + r->name : r->name) +
                              "' is " + state_name(r->state) +
                              "; this request does not bring it back");
        }
    }
    /* The name's request defaults, before a pool reads what the request asks; the member's own
     * follow once it is chosen (fill_member_defaults). An adapter's name is another model's. */
    if (model.find(':') == std::string::npos) {
        std::string defaults;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (const Entry* a = resolve(model)) defaults = a->request_defaults;
        }
        fill_defaults(&q, canonical, defaults);
    }
    /* A request through a virtual id is read for what it asks of the members (§8.5). */
    std::optional<Ask> ask;
    {
        std::lock_guard<std::mutex> lk(mu_);
        const Entry* a = resolve(model);
        if (a && !a->members.empty()) ask.emplace();
    }
    if (ask) {
        *ask = read_ask(q);
        /* A request no member fits is refused here when the pool's card refuses it too, so the
         * refusal names the pool's limit rather than the member's routing chose. */
        std::lock_guard<std::mutex> lk(mu_);
        if (Entry* a = resolve(model); a && !a->members.empty()) {
            bool any = false;
            for (const std::string& m : a->members)
                for (auto& p : entries_)
                    if (!p->removed && p->name == m) {
                        any |= fits(p->card_caps(), *ask);
                        break;
                    }
            const std::string why =
                any ? std::string() : misfit(pool_caps_locked(a, routed_locked(a)), *ask);
            if (!why.empty())
                return refuse(q.path, 400, "invalid_request_error", "model '" + model + "' " + why);
        }
    }
    bool open = false, cvec_names = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        Entry* r = routed_locked(resolve(model), ask ? &*ask : nullptr);
        open = !r || r->state == State::Open;
        cvec_names = r && r->cvec_names;
    }
    /* A request for a model that is not open is checked before the wait: its server would refuse
     * the same fields once loaded, inside a stream already answered 200, and the load would be
     * paid for a refusal. */
    if (!open) {
        ApiError err;
        if (!precheck_route(q, cvec_names, &err)) return HttpResponse::json_body(err.status, err.dump());
    }
    /* A streaming request for a model that is not open gets its event stream at once. */
    const bool stream = keepalive_ms_ > 0 && wants_stream(q);
    if (stream && !open) return forward_waiting(std::move(q), model, ask);
    bool via_virtual = false;
    const Got g = lease(model, q.path, -1, nullptr, &e, &l, &refusal, caller_is_operator(q),
                        &via_virtual, q.closed, ask ? &*ask : nullptr);
    if (g != Got::Leased) return refusal;
    if (via_virtual) fill_member_defaults(&q, model, e);
    serve_as(&q, model, e->name, via_virtual);
    const bool mutates_sessions =
        (q.method == "DELETE" && (canonical == "/sessions" || canonical.starts_with("/sessions/"))) ||
        (q.method == "POST" && canonical == "/reset_prefix_cache");
    const std::string target_name = e->name;
    HttpResponse r = e->server->router().dispatch(std::move(q));
    if (mutates_sessions) invalidate_sessions_cache(target_name);
    if (keepalive_ms_ > 0) keep_alive(r, keepalive_ms_);
    hold_until_close(r, l);
    return r;
}

HttpResponse Front::forward_waiting(HttpRequest q, const std::string& model,
                                    const std::optional<Ask>& ask) {
    struct Wait {
        HttpRequest           q;
        std::string           model;
        std::optional<Ask>    ask;
        std::shared_ptr<void> lease;
        HttpResponse          inner;
        bool                  relaying = false;
        bool                  done = false;
        uint64_t              until = 0;   /* the whole wait's end, set by the first lease() */
        uint64_t              began = 0;   /* when the wait started, stable across member switches */
    };
    auto w = std::make_shared<Wait>();
    w->q = std::move(q);
    w->model = model;
    w->ask = ask;
    HttpResponse r;
    r.status = 200;
    r.content_type = "text/event-stream";
    r.set_header("Cache-Control", "no-cache");
    r.next = [this, w](std::string& chunk) -> bool {
        chunk.clear();
        if (w->done) return false;
        if (w->relaying) {
            if (!w->inner.next) { w->done = true; return false; }
            const bool more = w->inner.next(chunk);
            if (!more) w->done = true;
            return more || !chunk.empty();
        }
        Entry* e = nullptr;
        HttpResponse refusal;
        bool via_virtual = false;
        const Got g = lease(w->model, w->q.path, keepalive_ms_, &w->until, &e, &w->lease, &refusal,
                            caller_is_operator(w->q), &via_virtual, w->q.closed,
                            w->ask ? &*w->ask : nullptr, &w->began);
        if (g == Got::Waiting) {
            chunk = ": loading model " + log_sanitize(w->model) + "\n\n";
            return true;
        }
        if (g == Got::Refused) {
            chunk = stream_refusal(w->q.path, refusal.body);
            w->done = true;
            return true;
        }
        const std::string path = w->q.path;
        if (via_virtual) fill_member_defaults(&w->q, w->model, e);
        serve_as(&w->q, w->model, e->name, via_virtual);
        w->inner = e->server->router().dispatch(std::move(w->q));
        if (!w->inner.streaming()) {
            /* The model answered whole (a refusal, most likely): one event carrying it. */
            chunk = w->inner.status >= 400 ? stream_refusal(path, w->inner.body)
                                           : "data: " + w->inner.body + "\n\n";
            w->done = true;
            return true;
        }
        keep_alive(w->inner, keepalive_ms_);
        w->relaying = true;
        return true;
    };
    r.on_close = [w](bool ok) {
        w->inner.next = nullptr;
        if (w->inner.on_close) w->inner.on_close(ok);
        w->inner.on_close = nullptr;
        w->lease.reset();
    };
    return r;
}

void Front::forward_socket(const HttpRequest& q, WsConn& c) {
    const std::string model = requested_model(q);
    Entry* e = nullptr;
    std::shared_ptr<void> l;
    HttpResponse refusal;
    bool via_virtual = false;
    if (lease(model, q.path, -1, nullptr, &e, &l, &refusal, caller_is_operator(q),
             &via_virtual, q.closed) != Got::Leased) {
        c.close(1008, model.empty() ? "name a model with ?model=" : "model '" + model + "' is not served here");
        return;
    }
    /* A virtual id must ask its member for the socket by the member's own name; every other
     * name reaches the server spelled as it arrived, exactly as before virtual ids existed. */
    if (!via_virtual) {
        const SocketHandler* h = e->server->router().socket_for(q.path);
        if (!h) { c.close(1008, "this model serves no " + q.path); return; }
        (*h)(q, c);
        return;
    }
    HttpRequest named = q;
    serve_as(&named, model, e->name, true);
    const SocketHandler* h = e->server->router().socket_for(named.path);
    if (!h) { c.close(1008, "this model serves no " + named.path); return; }
    (*h)(named, c);
}

/* The operator's metadata (add) on a card; nothing when there is none. */
static void put_metadata(json* card, const std::string& metadata) {
    if (!metadata.empty()) (*card)["metadata"] = json::parse(metadata, nullptr, false);
}

/* The request defaults a virtual id serves with: its own over its routed member's. */
static std::string pool_defaults(const std::string& own, const std::string& member) {
    if (own.empty() || member.empty()) return own.empty() ? member : own;
    json d = json::parse(member, nullptr, false);
    const json o = json::parse(own, nullptr, false);
    if (!d.is_object() || !o.is_object()) return own;
    for (const auto& [k, v] : o.items()) d[k] = v;
    return d.dump();
}

HttpResponse Front::models(const HttpRequest& q) {
    /* Discovery holds the server alive without marking it used: polling cards must not
     * restart the idle TTL or keep a warm-up model resident. */
    /* One model's card: asked of the model it names, under its own id. A model not loaded is
     * described without loading it. */
    const std::string canonical = path_canonical(q.path);
    if (canonical.starts_with("/v1/models/") && canonical.size() > 11) {
        const std::string id = canonical.substr(11);
        Entry* e = nullptr;
        std::shared_ptr<void> l;
        bool isv = false;
        /* An adapter's card (base:adapter) is another model's: the base's metadata stays off it. */
        const size_t colon = id.find(':');
        std::string metadata, defaults;
        std::vector<std::string> pool;
        std::string widened;
        {
            std::lock_guard<std::mutex> lk(mu_);
            Entry* r = resolve(id);
            if (!r)
                return refuse(q.path, 404, "not_found_error", "no model '" + id + "' is served here");
            isv = !r->members.empty();
            pool = r->members;
            Entry* rt = routed_locked(r);
            if (colon == std::string::npos) {
                metadata = r->metadata;
                defaults = isv ? pool_defaults(r->request_defaults, rt ? rt->request_defaults : "")
                               : r->request_defaults;
            }
            if (!rt || rt->state != State::Open) {
                /* A virtual card is addressed by the name asked, alias included (the open
                 * member's rewritten answer below does the same); a plain card keeps its id. */
                json card = {{"id", isv ? id : r->name}, {"object", "model"}, {"owned_by", "radiance"},
                             {"state", state_name(rt ? shown(rt) : State::Cold)}};
                if (rt && rt->max_model_len > 0) card["max_model_len"] = rt->max_model_len;
                const std::string caps = isv ? pool_caps_locked(r, rt)
                                             : (rt ? rt->card_caps() : std::string());
                if (id.find(':') == std::string::npos && !caps.empty()) {
                    const json j = json::parse(caps, nullptr, false);
                    if (!j.is_discarded()) card["capabilities"] = j;
                }
                if (isv) {
                    card["virtual"] = true;
                    card["pool"] = pool;
                    if (rt) card["routes_to"] = rt->name;
                }
                put_metadata(&card, metadata);
                show_defaults(&card, defaults);
                return HttpResponse::json_body(200, card.dump());
            }
            e = rt;
            l = lease_quiet(rt);
            if (isv) widened = pool_caps_locked(r, rt);
        }
        HttpRequest one = q;
        /* `base:adapter` asks the adapter by its own name; a plain name asks the member that
         * answers, which for a virtual name is not the name that was used. */
        const std::string proxied = colon != std::string::npos ? id.substr(colon + 1) : e->name;
        one.path = "/v1/models/" + proxied;
        HttpResponse resp = e->server->router().dispatch(std::move(one));
        if ((isv || !metadata.empty() || !defaults.empty()) && resp.status == 200) {
            /* The card stays addressed by the name that was asked, and keeps §8.5's markers
             * whether or not a member happened to be open when it was fetched. */
            json card = json::parse(resp.body, nullptr, false);
            if (!card.is_discarded() && card.is_object() && card.value("id", std::string()) == proxied) {
                if (isv) {
                    card["id"] = id;
                    card["virtual"] = true;
                    card["pool"] = pool;
                    card["routes_to"] = e->name;
                    if (card.contains("capabilities") && !widened.empty()) {
                        const json j = json::parse(widened, nullptr, false);
                        if (!j.is_discarded()) card["capabilities"] = j;
                    }
                }
                put_metadata(&card, metadata);
                show_defaults(&card, defaults);
                resp.body = card.dump();
            }
        }
        return resp;
    }
    struct Row { Entry* e; std::shared_ptr<void> hold; std::string name; std::vector<std::string> aliases;
                 State st; bool virt = false; std::string routes, caps, metadata, defaults;
                 int64_t ctx = 0; };
    std::vector<Row> rows;
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto& p : entries_) {
            if (p->removed) continue;
            Row r{p.get(), nullptr, p->name, p->aliases, shown(p.get())};
            r.ctx = p->max_model_len;
            r.metadata = p->metadata;
            r.defaults = p->request_defaults;
            if (!p->members.empty()) {
                /* A virtual name's card describes the member it currently routes to, with its
                 * capability limits widened across all known pool members. */
                r.virt = true;
                r.ctx = 0;
                if (Entry* t = routed_locked(p.get())) {
                    r.st = shown(t);
                    r.routes = t->name;
                    r.caps = pool_caps_locked(p.get(), t);
                    r.ctx = t->max_model_len;
                    r.defaults = pool_defaults(p->request_defaults, t->request_defaults);
                } else
                    r.st = State::Cold;
            } else if (p->state == State::Open)
                r.hold = lease_quiet(p.get());
            else
                r.caps = p->card_caps();
            rows.push_back(std::move(r));
        }
    }
    json data = json::array();
    for (Row& row : rows) {
        json extra = json::object();
        if (describe_) {
            const json j = json::parse(describe_(row.name), nullptr, false);
            if (j.is_object()) extra = j;
        }
        std::vector<json> cards;
        if (row.hold) {
            HttpRequest one = q;
            one.path = "/v1/models";
            const HttpResponse r = row.e->server->router().dispatch(std::move(one));
            const json j = r.status == 200 ? json::parse(r.body, nullptr, false) : json();
            if (!j.is_discarded() && j.is_object() && j.contains("data"))
                for (json card : j["data"]) {
                    /* An adapter's card is addressed base:adapter in a process of several models. */
                    if (card.contains("parent") && card.value("id", "") != row.name) {
                        card["id"] = row.name + ":" + card.value("id", "");
                        card["parent"] = row.name;
                    }
                    cards.push_back(card);
                }
        }
        if (cards.empty())
            cards.push_back({{"id", row.name}, {"object", "model"}, {"owned_by", "radiance"}});
        for (json& card : cards) {
            const bool own = card.value("id", "") == row.name;
            if (own) {
                card["state"] = state_name(row.st);
                if (!row.caps.empty()) {
                    const json j = json::parse(row.caps, nullptr, false);
                    if (!j.is_discarded()) card["capabilities"] = j;
                }
                /* The open engine's own card says what it serves; without one, the configured
                 * context stands in, so a client can size a session without loading the model. */
                if (row.ctx > 0 && !card.contains("max_model_len")) card["max_model_len"] = row.ctx;
                if (row.virt) {
                    card["virtual"] = true;
                    card["pool"] = virtual_members(row.name);
                    if (!row.routes.empty()) card["routes_to"] = row.routes;
                }
                for (const auto& [k, v] : extra.items()) card[k] = v;
                put_metadata(&card, row.metadata);
                show_defaults(&card, row.defaults);
            }
            data.push_back(card);
            if (own)
                for (const std::string& a : row.aliases) {
                    json alias = card;
                    alias["id"] = a;
                    alias["parent"] = row.name;
                    data.push_back(alias);
                }
        }
    }
    json out;
    out["object"] = "list";
    out["data"] = data;
    return HttpResponse::json_body(200, out.dump());
}

HttpResponse Front::health(const HttpRequest& q) {
    /* One model: its own answer when loaded, its state when not; asking does not load it. */
    if (auto it = q.query.find("model"); it != q.query.end()) {
        Entry* e = nullptr;
        std::shared_ptr<void> l;
        bool via_virtual = false;
        std::string asked;
        {
            std::lock_guard<std::mutex> lk(mu_);
            Entry* r = resolve(it->second);
            if (!r) return refuse(q.path, 404, "not_found_error", "no model '" + it->second + "' is served here");
            via_virtual = !r->members.empty();
            asked = it->second;   /* the spelling asked for, alias included: §8.5 ties `via` to it */
            e = routed_locked(r);
            if (!e || e->state != State::Open) {
                json j = {{"status", state_name(e ? shown(e) : State::Cold)},
                          {"model", e ? e->name : r->name}};
                if (via_virtual) j["via"] = asked;
                if (e && e->state == State::Failed && caller_is_operator(q)) j["error"] = e->why;
                return HttpResponse::json_body(503, j.dump());
            }
            l = lease_quiet(e);
        }
        HttpRequest named = q;
        if (!via_virtual) return e->server->router().dispatch(named);
        serve_as(&named, it->second, e->name, true);
        HttpResponse resp = e->server->router().dispatch(named);
        /* The answer came through a virtual route: say which id was asked, whatever the
         * member's own answer holds. */
        json j = json::parse(resp.body, nullptr, false);
        if (resp.status == 200 && !j.is_discarded() && j.is_object()) {
            j["via"] = asked;
            resp.body = j.dump();
        }
        return resp;
    }
    /* The process: healthy once every model that must be loaded (pinned or preloaded) is, and
     * each of those says so. */
    std::vector<std::pair<Entry*, std::shared_ptr<void>>> held;
    json states = json::object();
    std::string missing;
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto& p : entries_) {
            if (p->removed) continue;
            if (!p->members.empty()) {
                /* A virtual name reports the member it routes to; it is never required. */
                Entry* t = routed_locked(p.get());
                states[p->name] = state_name(t ? shown(t) : State::Cold);
                continue;
            }
            states[p->name] = state_name(shown(p.get()));
            if (!p->required) continue;
            if (p->state == State::Open) held.emplace_back(p.get(), lease_quiet(p.get()));
            else missing += (missing.empty() ? "" : ", ") + p->name;
        }
    }
    if (!missing.empty()) {
        json j = {{"status", "loading"}, {"waiting_for", missing}, {"models", states}};
        return HttpResponse::json_body(503, j.dump());
    }
    for (auto& [e, hold] : held) {
        HttpResponse r = e->server->router().dispatch(q);
        if (r.status != 200) return r;
    }
    json j = {{"status", "ok"}, {"models", states}};
    return HttpResponse::json_body(200, j.dump());
}

HttpResponse Front::metrics(const HttpRequest& q) {
    std::vector<std::string> texts;
    std::string type;
    for (auto& [e, hold] : hold_open()) {
        HttpResponse r = e->server->router().dispatch(q);
        if (r.status != 200) continue;
        if (type.empty()) type = r.content_type;
        texts.push_back(std::move(r.body));
    }
    if (fleet_metrics_) texts.push_back(fleet_metrics_());
    HttpResponse r = HttpResponse::text(200, merge_metrics(texts));
    r.content_type = type.empty() ? "text/plain; version=0.0.4; charset=utf-8" : type;
    return r;
}

int Front::run() { return transport_.serve(router_, topts_); }

void Front::begin_stop() {
    stopping_.store(true, std::memory_order_release);
    std::lock_guard<std::mutex> lk(mu_);
    changed_.notify_all();
}

void Front::stop() {
    begin_stop();
    transport_.stop();
}

}  /* namespace server */
}  /* namespace rad */
