#include "http.h"
#include "transport_scope.h"
#include "rad_internal.h"
#include "text/tokenizer.h"
#include "trace_context.h"

/* httplib pulls in <thread>, <sys/socket.h> and much else; only this unit includes it. */
#include "cpp-httplib/httplib.h"

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <sys/socket.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <list>
#include <mutex>
#include <system_error>
#include <thread>
#include <vector>

namespace rad {
namespace server {

bool CiLess::operator()(const std::string& a, const std::string& b) const {
    return std::lexicographical_compare(
        a.begin(), a.end(), b.begin(), b.end(),
        [](unsigned char x, unsigned char y) { return std::tolower(x) < std::tolower(y); });
}

std::string HttpRequest::header(const std::string& k, const std::string& def) const {
    auto it = headers.find(k);
    return it == headers.end() ? def : it->second;
}

const FormPart* HttpRequest::part(const std::string& k) const {
    for (const FormPart& p : form)
        if (p.name == k) return &p;
    return nullptr;
}

std::string HttpRequest::param(const std::string& k, const std::string& def) const {
    auto it = params.find(k);
    if (it != params.end()) return it->second;
    auto q = query.find(k);
    return q == query.end() ? def : q->second;
}

bool HttpRequest::peer_is_loopback() const {
    /* The socket, never the attributed peer: `peer` is whatever a vouched proxy said, and a
     * guard that read it would let a proxy hand out loopback to the world. */
    if (raw_peer.empty()) return true;
    /* "addr:port", where an IPv6 address carries colons of its own: the port is after the last. */
    const size_t colon = raw_peer.rfind(':');
    std::string addr = colon == std::string::npos ? raw_peer : raw_peer.substr(0, colon);
    if (addr.size() >= 2 && addr.front() == '[' && addr.back() == ']')
        addr = addr.substr(1, addr.size() - 2);
    in_addr v4{};
    if (inet_pton(AF_INET, addr.c_str(), &v4) == 1) return (ntohl(v4.s_addr) >> 24) == 127;
    in6_addr v6{};
    if (inet_pton(AF_INET6, addr.c_str(), &v6) != 1) return false;
    if (IN6_IS_ADDR_LOOPBACK(&v6)) return true;
    return IN6_IS_ADDR_V4MAPPED(&v6) && v6.s6_addr[12] == 127;
}

/* The parsed form of one "--trusted-proxy CIDR": network, prefix length, family. */
namespace {
struct Cidr {
    bool      ok = false;
    bool      v6 = false;
    uint8_t   net[16] = {};
    int       bits = 0;
};

Cidr parse_cidr(const std::string& cidr) {
    Cidr c;
    const size_t slash = cidr.find('/');
    if (slash == std::string::npos || slash == 0 || slash + 1 >= cidr.size()) return c;
    const std::string net = cidr.substr(0, slash);
    const std::string pfx = cidr.substr(slash + 1);
    if (pfx.find_first_not_of("0123456789") != std::string::npos || pfx.size() > 3) return c;
    const long bits = std::strtol(pfx.c_str(), nullptr, 10);
    in_addr v4{};
    in6_addr v6{};
    if (inet_pton(AF_INET, net.c_str(), &v4) == 1) {
        if (bits < 0 || bits > 32) return c;
        c.ok = true; c.v6 = false; c.bits = (int)bits;
        std::memcpy(c.net, &v4, 4);
        return c;
    }
    if (inet_pton(AF_INET6, net.c_str(), &v6) == 1) {
        if (bits < 0 || bits > 128) return c;
        c.ok = true; c.v6 = true; c.bits = (int)bits;
        std::memcpy(c.net, &v6, 16);
    }
    return c;
}

/* Numeric address (no port, no zone) into its bytes; false if it is anything else. */
bool parse_addr(const std::string& addr, bool* v6, uint8_t* out) {
    in_addr a4{};
    if (inet_pton(AF_INET, addr.c_str(), &a4) == 1) {
        *v6 = false;
        std::memcpy(out, &a4, 4);
        return true;
    }
    in6_addr a6{};
    if (inet_pton(AF_INET6, addr.c_str(), &a6) == 1) {
        *v6 = true;
        std::memcpy(out, &a6, 16);
        return true;
    }
    return false;
}
bool addr_in_cidr(const uint8_t a[16], bool v6, const Cidr& c) {
    /* Families must agree. inet_pton does not map: an IPv4 socket is not inside an IPv6
     * network that happens to embed the same bytes, so a vouched ::ffff:0:0/96 does not
     * vouch for 1.2.3.4 -- an operator who means both writes both. */
    if (!c.ok || v6 != c.v6) return false;
    int left = c.bits;
    const int len = v6 ? 16 : 4;
    for (int i = 0; i < len && left > 0; ++i) {
        const int b = left >= 8 ? 8 : left;
        const unsigned mask = (0xffu << (8 - b)) & 0xffu;
        if (((a[i] ^ c.net[i]) & mask) != 0) return false;
        left -= b;
    }
    return true;
}

bool ip_in_cidrs(const std::string& addr, const std::vector<Cidr>& cidrs) {
    uint8_t a[16];
    bool v6 = false;
    if (!parse_addr(addr, &v6, a)) return false;
    for (const Cidr& c : cidrs)
        if (addr_in_cidr(a, v6, c)) return true;
    return false;
}

std::vector<Cidr> parse_cidrs(const std::vector<std::string>& trusted) {
    std::vector<Cidr> out;
    out.reserve(trusted.size());
    for (const std::string& s : trusted) {
        const Cidr c = parse_cidr(s);
        if (c.ok) out.push_back(c);
    }
    return out;
}

std::string attributed_client_cidrs(const std::string& raw_addr, const std::string& xff,
                                    const std::vector<Cidr>& trusted) {
    if (xff.empty() || trusted.empty()) return raw_addr;
    /* The socket first: a peer no operator vouched for gets no say in who it claims to be. */
    if (!ip_in_cidrs(raw_addr, trusted)) return raw_addr;

    /* Split the comma-separated chain (all X-Forwarded-For header lines joined in wire order). */
    std::vector<std::string> hops;
    size_t i = 0;
    while (i <= xff.size()) {
        size_t comma = xff.find(',', i);
        if (comma == std::string::npos) comma = xff.size();
        size_t b = xff.find_first_not_of(" \t", i);
        size_t e = xff.find_last_not_of(" \t", comma ? comma - 1 : 0);
        if (b != std::string::npos && e != std::string::npos && b < comma)
            hops.push_back(xff.substr(b, e - b + 1));
        i = comma + 1;
    }
    if (hops.empty()) return raw_addr;

    /* Right to left: each vouched hop is one more proxy the operator named, and its neighbour
     * to the left is who that proxy saw. The first name no vouched CIDR covers is the caller;
     * a chain of only vouched hops bottoms out at the leftmost, the original client as the
     * outermost proxy saw it. */
    for (size_t h = hops.size(); h-- > 0;) {
        if (!ip_in_cidrs(hops[h], trusted)) return hops[h];
    }
    return hops.front();
}
}  // namespace

bool cidr_valid(const std::string& cidr) { return parse_cidr(cidr).ok; }

bool ip_in_cidr(const std::string& addr, const std::string& cidr) {
    const Cidr c = parse_cidr(cidr);
    uint8_t a[16];
    bool v6 = false;
    if (!c.ok || !parse_addr(addr, &v6, a)) return false;
    return addr_in_cidr(a, v6, c);
}

std::string attributed_client(const std::string& raw_addr, const std::string& xff,
                              const std::vector<std::string>& trusted) {
    if (xff.empty() || trusted.empty()) return raw_addr;
    return attributed_client_cidrs(raw_addr, xff, parse_cidrs(trusted));
}

int idle_workers(int n_threads) {
    const int n = n_threads > 0 ? n_threads : (int)std::thread::hardware_concurrency();
    return std::max(n, 4);
}

HttpResponse HttpResponse::json_body(int status, std::string body) {
    HttpResponse r;
    r.status = status;
    r.body = std::move(body);
    return r;
}

HttpResponse HttpResponse::text(int status, std::string body) {
    HttpResponse r;
    r.status = status;
    r.content_type = "text/plain; charset=utf-8";
    r.body = std::move(body);
    return r;
}

/* ------------------------------------------------------------------ target parsing */

/* `+` is a space in a query string and a plus sign in a path: the form encoding
 * (application/x-www-form-urlencoded) applies to a query only. Decoding a path the query's way
 * would turn /v1/models/gpt+4 into a request for "gpt 4". */
std::string url_decode(const std::string& s, bool plus_is_space) {
    std::string out;
    out.reserve(s.size());
    auto hex = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '%' && i + 2 < s.size()) {
            int h = hex(s[i + 1]), l = hex(s[i + 2]);
            if (h >= 0 && l >= 0) { out.push_back((char)(h * 16 + l)); i += 2; continue; }
        }
        out.push_back(plus_is_space && s[i] == '+' ? ' ' : s[i]);
    }
    return out;
}

void parse_target(const std::string& target, std::string* path,
                  std::map<std::string, std::string>* query) {
    size_t q = target.find('?');
    if (path) *path = url_decode(target.substr(0, q), /*plus_is_space=*/false);
    if (!query || q == std::string::npos) return;
    size_t i = q + 1;
    while (i < target.size()) {
        size_t amp = target.find('&', i);
        if (amp == std::string::npos) amp = target.size();
        std::string kv = target.substr(i, amp - i);
        size_t eq = kv.find('=');
        if (eq == std::string::npos) (*query)[url_decode(kv)] = "";
        else (*query)[url_decode(kv.substr(0, eq))] = url_decode(kv.substr(eq + 1));
        i = amp + 1;
    }
}

/* ------------------------------------------------------------------ routing */

static std::vector<std::string> split_path(const std::string& p) {
    std::vector<std::string> out;
    size_t i = 0;
    while (i < p.size()) {
        while (i < p.size() && p[i] == '/') ++i;
        size_t j = i;
        while (j < p.size() && p[j] != '/') ++j;
        if (j > i) out.push_back(p.substr(i, j - i));
        i = j;
    }
    return out;
}

void Router::add(std::string method, std::string path, Handler h, bool guarded) {
    routes_.push_back(Route{std::move(method), split_path(path), std::move(h), guarded});
}

void Router::socket(std::string path, SocketHandler h) {
    sockets_.emplace_back(std::move(path), std::move(h));
}

const SocketHandler* Router::socket_for(const std::string& path) const {
    for (const auto& s : sockets_)
        if (s.first == path) return &s.second;
    return nullptr;
}

std::vector<std::string> Router::socket_routes() const {
    std::vector<std::string> out;
    for (const auto& s : sockets_) out.push_back(s.first);
    return out;
}

std::vector<std::string> Router::routes() const {
    std::vector<std::string> out;
    for (auto& r : routes_) {
        std::string p;
        for (auto& s : r.segs) { p += '/'; p += s; }
        out.push_back(r.method + " " + (p.empty() ? "/" : p));
    }
    return out;
}

static bool anthropic_path(const std::string& path) {
    return path == "/v1/messages" || path.starts_with("/v1/messages/");
}

const char* anthropic_error_type(int status) {
    return status == 401 ? "authentication_error"
         : status == 403 ? "permission_error"
         : status == 404 ? "not_found_error"
         : status == 413 ? "request_too_large"
         : status == 429 ? "rate_limit_error"
         : status >= 500 ? "api_error"
                         : "invalid_request_error";
}

/* A refusal the transport or the router writes itself. `type` is OpenAI's; on an Anthropic path
 * the status picks Anthropic's instead. Hand-rolled, no DOM: this error path must work even
 * if the JSON layer failed. The message can quote a request's decoded path, so bytes that are not
 * UTF-8 become U+FFFD; a JSON body must be UTF-8 for a client to parse it. */
std::string error_body(const std::string& path, int status, const char* type,
                       const std::string& msg, const char* code) {
    std::string esc;
    for (char c : utf8_sanitize(msg)) {
        if (c == '"' || c == '\\') { esc.push_back('\\'); esc.push_back(c); }
        else if (c == '\n') esc += "\\n";
        else if ((unsigned char)c < 0x20) esc += "?";
        else esc.push_back(c);
    }
    if (anthropic_path(path))
        return std::string("{\"type\":\"error\",\"error\":{\"type\":\"") +
               anthropic_error_type(status) + "\",\"message\":\"" + esc + "\"}}";
    return std::string("{\"error\":{\"message\":\"") + esc + "\",\"type\":\"" + type +
           "\",\"param\":null,\"code\":" + (code ? std::string("\"") + code + "\"" : "null") + "}}";
}

const Router::Route* Router::match(const std::string& method, const std::vector<std::string>& segs,
                                   std::map<std::string, std::string>* caps,
                                   bool* path_matched) const {
    *path_matched = false;
    for (const auto& r : routes_) {
        const bool rest = !r.segs.empty() && r.segs.back()[0] == '*';
        if (rest ? segs.size() < r.segs.size() : segs.size() != r.segs.size()) continue;
        const size_t fixed = rest ? r.segs.size() - 1 : r.segs.size();
        std::map<std::string, std::string> c;
        bool ok = true;
        for (size_t i = 0; i < fixed; ++i) {
            if (!r.segs[i].empty() && r.segs[i][0] == ':') c[r.segs[i].substr(1)] = segs[i];
            else if (r.segs[i] != segs[i]) { ok = false; break; }
        }
        if (!ok) continue;
        if (rest) {
            std::string& v = c[r.segs.back().substr(1)];
            for (size_t i = fixed; i < segs.size(); ++i) v += (i > fixed ? "/" : "") + segs[i];
        }
        *path_matched = true;
        if (r.method != method) continue;
        if (caps) *caps = std::move(c);
        return &r;
    }
    return nullptr;
}

bool Router::allows(const std::string& method, const std::string& path) const {
    bool path_matched = false;
    return match(method, split_path(path), nullptr, &path_matched) != nullptr;
}

bool Router::guarded(const std::string& method, const std::string& path) const {
    bool path_matched = false;
    const Route* r = match(method, split_path(path), nullptr, &path_matched);
    return r && r->guarded;
}

HttpResponse Router::dispatch(HttpRequest req) const {
    TraceScope trace_scope(parse_traceparent(req.header("traceparent")));
    bool path_matched = false;
    std::map<std::string, std::string> caps;
    if (const Route* r = match(req.method, split_path(req.path), &caps, &path_matched)) {
        /* The captures of the route that matched replace any of the same name the request already
         * carries. The front matches a request once and hands it to the model's router with the
         * path rewritten -- `base:adapter` as `adapter`, an alias as the model's name -- and the
         * model must read what its own route captured: kept, the front's `id` made
         * /v1/models/base:adapter and /v1/models/ALIAS a 404. */
        for (auto& [k, v] : caps) req.params[k] = std::move(v);
        return r->h(req);
    }

    if (path_matched)
        return HttpResponse::json_body(
            405, error_body(req.path, 405, "invalid_request_error",
                            req.method + " is not allowed on " + req.path));
    return HttpResponse::json_body(
        404, error_body(req.path, 404, "not_found_error",
                        "no route for " + req.method + " " + req.path));
}

HttpResponse Router::call(const std::string& method, const std::string& path,
                          const std::string& body) const {
    HttpRequest r;
    r.method = method;
    parse_target(path, &r.path, &r.query);
    r.body = body;
    if (!body.empty()) r.headers["Content-Type"] = "application/json";
    return dispatch(std::move(r));
}

/* ------------------------------------------------------------------ the worker pool */

/* A worker for every connection, up to a bound, started as soon as a connection has none.
 *
 * httplib's ThreadPool counts a worker as idle from its wake-up until it takes its job, so two
 * connections arriving in that window leave the second queued with no new worker, possibly for
 * minutes behind a generation. This pool compares the queue with the workers free to take from
 * it, so a connection waits only once the pool is at its bound.
 *
 * `keep` workers stay up; the rest exit after kIdleExit idle. Past `most` workers, `queued`
 * connections may wait (0: any number) and further ones are refused, which httplib answers by
 * closing the socket. */
class ConnectionPool final : public httplib::TaskQueue {
public:
    ConnectionPool(size_t keep, size_t most, size_t queued)
        : keep_(keep), most_(std::max(most, keep)), queued_(queued) {
        std::lock_guard<std::mutex> lk(m_);
        for (size_t i = 0; i < keep_; ++i) start();
    }
    ~ConnectionPool() override { shutdown(); }

    bool enqueue(std::function<void()> fn) override {
        struct JoinGuard {
            std::vector<std::thread> threads;
            ~JoinGuard() {
                for (auto& t : threads)
                    if (t.joinable()) t.join();
            }
        } to_join;
        {
            std::lock_guard<std::mutex> lk(m_);
            if (stop_) return false;
            if (!finished_.empty()) to_join.threads.swap(finished_);
            if (jobs_.size() >= free_) {       /* no free worker is left for this job */
                const bool started = threads_.size() < most_ && start();
                if (!started && queued_ && jobs_.size() - free_ >= queued_) return false;
            }
            jobs_.push_back(std::move(fn));
        }
        cv_.notify_one();
        return true;
    }

    /* Runs what is queued, then joins every worker. Idempotent: httplib calls it, then the
     * destructor calls it again. */
    void shutdown() override {
        std::list<std::thread> live;
        {
            std::lock_guard<std::mutex> lk(m_);
            stop_ = true;
            live.swap(threads_);
        }
        cv_.notify_all();
        for (auto& t : live) t.join();
        std::vector<std::thread> done;
        {
            std::lock_guard<std::mutex> lk(m_);
            done.swap(finished_);
        }
        for (auto& t : done)
            if (t.joinable()) t.join();
    }

private:
    static constexpr std::chrono::seconds kIdleExit{5};

    /* With m_ held. False when no thread can be created; the job then waits. */
    bool start() {
        reap();
        try {
            threads_.emplace_back([this] { work(); });
        } catch (const std::system_error& e) {
            /* An OS message carries no socket bytes, but it is still text this log must not
             * pass through unsanitized -- every other catch here reads it through log_sanitize. */
            RAD_WARN("server: cannot start an HTTP worker (%s); the connection waits",
                     log_sanitize(e.what()).c_str());
            return false;
        }
        ++free_;
        return true;
    }

    /* With m_ held: join the workers that exited idle. They released m_ before exiting, so the
     * join is short. */
    void reap() {
        for (auto& t : finished_) t.join();
        finished_.clear();
    }

    void work() {
        std::unique_lock<std::mutex> lk(m_);
        for (;;) {
            while (jobs_.empty() && !stop_) {
                if (threads_.size() <= keep_) { cv_.wait(lk); continue; }
                if (cv_.wait_for(lk, kIdleExit) == std::cv_status::timeout && jobs_.empty() &&
                    !stop_ && threads_.size() > keep_) {
                    /* Hand this thread's handle to finished_, for the next start() to join. */
                    for (auto it = threads_.begin(); it != threads_.end(); ++it) {
                        if (it->get_id() != std::this_thread::get_id()) continue;
                        finished_.push_back(std::move(*it));
                        threads_.erase(it);
                        break;
                    }
                    --free_;
                    return;
                }
            }
            if (jobs_.empty()) { --free_; return; }    /* stopping, and nothing is left to run */
            std::function<void()> fn = std::move(jobs_.front());
            jobs_.pop_front();
            --free_;
            lk.unlock();
            ds41vision::Connection socket_scope;
            fn();
            lk.lock();
            ++free_;
        }
    }

    const size_t keep_, most_, queued_;
    std::mutex m_;
    std::condition_variable cv_;
    std::list<std::function<void()>> jobs_;
    std::list<std::thread> threads_;       /* every worker not yet exited */
    std::vector<std::thread> finished_;    /* exited idle, not yet joined */
    size_t free_ = 0;                      /* workers not running a job */
    bool stop_ = false;
};

/* ------------------------------------------------------------------ the httplib binding */

struct HttpTransport::Impl {
    httplib::Server   svr;
    std::atomic<int>  port{0};
    std::atomic<bool> stopped{false};   /* stop() was called; ends serve()'s wait for the port */
};

HttpTransport::HttpTransport() : impl_(new Impl) {}
HttpTransport::~HttpTransport() { stop(); }

void HttpTransport::stop() {
    if (!impl_) return;
    impl_->stopped.store(true);
    impl_->svr.stop();
}

/* 0 until the accept loop runs: before that httplib's stop() is a no-op, and a caller that
 * stopped a server it believed up would wait forever. */
int HttpTransport::port() const {
    return impl_ && impl_->svr.is_running() ? impl_->port.load() : 0;
}

/* Compares a credential with the key in constant time (both byte values and length), using a
 * volatile accumulator so the compiler cannot turn the loop into an early-exit branch. */
static bool same_secret(const std::string& got, const std::string& key) {
    if (key.empty()) return false;
    volatile unsigned char d = (got.size() != key.size()) ? 1u : 0u;
    const size_t n = key.size();
    for (size_t i = 0; i < n; ++i) {
        const unsigned char a = (i < got.size()) ? (unsigned char)got[i] : 0u;
        const unsigned char b = (unsigned char)key[i];
        d = (unsigned char)(d | (unsigned char)(a ^ b));
    }
    return d == 0;
}

static void apply(const HttpResponse& r, httplib::Response& res) {
    res.status = r.status;
    for (auto& h : r.headers) res.set_header(h.first, h.second);
}

/* httplib's WebSocket as a WsConn. Sending from another thread is httplib's own practice -- its
 * writes are under a mutex and its heartbeat pings from a thread of its own -- and so is closing
 * from one: its heartbeat closes on a pong timeout while the route's thread is reading. */
class HttplibConn final : public WsConn {
public:
    explicit HttplibConn(httplib::ws::WebSocket& ws) : ws_(ws) {}
    bool read(std::string* msg, bool* binary) override {
        const httplib::ws::ReadResult r = ws_.read(*msg);
        if (r == httplib::ws::Fail) return false;
        *binary = r == httplib::ws::Binary;
        return true;
    }
    bool send(const std::string& text) override { return ws_.send(text); }
    bool send_binary(const std::string& bytes) override {
        return ws_.send(bytes.data(), bytes.size());
    }
    void close(int code, const std::string& reason) override {
        ws_.close((httplib::ws::CloseStatus)code, reason);
    }

private:
    httplib::ws::WebSocket& ws_;
};

bool HttpRequest::is_cross_origin() const {
    const std::string origin = header("Origin");
    if (origin.empty()) return false;
    const size_t at = origin.find("://");
    const std::string auth = at == std::string::npos ? origin : origin.substr(at + 3);
    return ascii_lower(auth) != ascii_lower(header("Host"));
}

std::string HttpRequest::host_authority() const {
    std::string h = ascii_lower(header("Host"));
    if (h.empty()) return h;
    if (h.front() == '[') {
        /* "[::1]:8000": the address is what the brackets hold. */
        const size_t close = h.find(']');
        return close == std::string::npos ? h.substr(1) : h.substr(1, close - 1);
    }
    const size_t colon = h.rfind(':');
    if (colon != std::string::npos && h.find(':') == colon &&
        h.find_first_not_of("0123456789", colon + 1) == std::string::npos)
        h.erase(colon);   /* "localhost:8000" -> "localhost"; a bare "::1" keeps its colons */
    return h;
}

bool HttpRequest::host_is_loopback() const {
    const std::string h = host_authority();
    if (h.empty()) return peer.empty();   /* no Host: an in-process dispatch, never a socket */
    if (h == "localhost" || h == "ip6-localhost" || h == "ip6-loopback") return true;
    in_addr v4{};
    if (inet_pton(AF_INET, h.c_str(), &v4) == 1) return (ntohl(v4.s_addr) >> 24) == 127;
    in6_addr v6{};
    return inet_pton(AF_INET6, h.c_str(), &v6) == 1 && IN6_IS_ADDR_LOOPBACK(&v6);
}

/* The identity the keyless "loopback only" guards accept: the socket is loopback, the request
 * carries no foreign Origin, and the Host names the loopback, one of `local_hosts` (--allow-host),
 * or the address `bind_host` names. Two ways forge the socket alone: a DNS-rebinding page is
 * same-origin with the server and its victim's browser *is* the loopback peer -- only the Host
 * still tells which page asked for it -- and a localhost TLS proxy puts every remote client
 * behind the loopback socket, carrying the public Host. An attacker at the console of this
 * machine is a local user either way, and stays admitted. Server::local_operator is the member
 * form; the fleet's front calls this one directly (fleet.cpp).
 * With `keyless_remote_access` the socket and Host legs are skipped for read-only (GET/HEAD)
 * dashboard and status routes only (a trusted LAN, no key): mutating endpoints (POST/PUT/DELETE)
 * still require loopback or an API key, and the foreign-Origin refusal is kept on every route. */
bool local_operator(const HttpRequest& req, const std::string& bind_host,
                    const std::vector<std::string>& local_hosts, bool keyless_remote_access) {
    if (req.is_cross_origin()) return false;
    if (keyless_remote_access && (req.method == "GET" || req.method == "HEAD")) return true;
    if (!req.peer_is_loopback()) return false;
    if (req.host_is_loopback()) return true;
    const std::string host = req.host_authority();
    if (host.empty()) return false;   /* a socket always carries a Host; the in-process case
                                         passed host_is_loopback on its empty peer */
    for (const std::string& a : local_hosts) {
        if (ascii_lower(a) == host) return true;
    }
    /* Bound to one concrete address, the box answers to that name on itself. */
    std::string bind = ascii_lower(bind_host);
    if (!bind.empty() && bind.front() == '[' && bind.back() == ']')
        bind = bind.substr(1, bind.size() - 2);
    if (!bind.empty() && bind != "0.0.0.0" && bind != "::" && bind != "*")
        return bind == host;
    return false;
}

void warn_keyless_remote_access(const std::string& host, int port) {
    const bool wide = host.empty() || host == "0.0.0.0" || host == "::" || host == "*";
    const char* const h = host.c_str();
    RAD_WARN("server: WARNING ==================================================================");
    RAD_WARN("server: WARNING DO_NOT_USE_UNLESS_YOU_KNOW_WHAT_YOU_ARE_DOING_enable_remote_dashboard_access_without_apikey is ON");
    RAD_WARN("server: WARNING Read-only dashboard and status routes are open WITHOUT AUTHENTICATION to any client that can reach port %d.", port);
    if (wide)
        RAD_WARN("server: WARNING The server listens on %s: every network this machine is attached to can reach it.",
                 host.empty() ? "every address" : h);
    else
        RAD_WARN("server: WARNING The server listens on %s: any client that can reach that address can use it.", h);
    RAD_WARN("server: WARNING This must NEVER face the public internet. Use it only on a network you trust.");
    RAD_WARN("server: WARNING What any client can read:");
    RAD_WARN("server: WARNING  - this host's diagnostics (kernel, boot parameters, PCI layout, memory limits);");
    RAD_WARN("server: WARNING  - fleet status, history, model filesystem paths, and control-vector state.");
    RAD_WARN("server: WARNING Still restricted to loopback (or --api-key): mutating admin endpoints (POST/DELETE /admin/*,");
    RAD_WARN("server: WARNING  /reset_prefix_cache, LoRA load/unload, session delete) and any foreign Origin request.");
    RAD_WARN("server: WARNING Remove the option, or set server.api-key, to close this.");
    RAD_WARN("server: WARNING ==================================================================");
}

/* The API key a browser's socket carries. A browser cannot set a header on a WebSocket, so
 * OpenAI's browser clients offer it as a subprotocol, `openai-insecure-api-key.<key>`, beside
 * `realtime`; the subprotocol chosen is never that one. Compared in constant time, as the header
 * key is. */
static bool offers_key(const std::string& protocols, const std::string& key) {
    static const std::string kPrefix = "openai-insecure-api-key.";
    size_t i = 0;
    while (i <= protocols.size()) {
        size_t j = protocols.find(',', i);
        if (j == std::string::npos) j = protocols.size();
        size_t a = i, b = j;
        while (a < b && protocols[a] == ' ') ++a;
        while (b > a && protocols[b - 1] == ' ') --b;
        if (b - a >= kPrefix.size() && protocols.compare(a, kPrefix.size(), kPrefix) == 0 &&
            same_secret(protocols.substr(a + kPrefix.size(), b - a - kPrefix.size()), key))
            return true;
        i = j + 1;
    }
    return false;
}

static bool has_header_token(const httplib::Request& q, const char* name,
                             const std::string& want_lower) {
    const auto range = q.headers.equal_range(name);
    for (auto it = range.first; it != range.second; ++it) {
        const std::string& v = it->second;
        size_t i = 0;
        while (i < v.size()) {
            size_t j = v.find(',', i);
            if (j == std::string::npos) j = v.size();
            size_t a = i, b = j;
            while (a < b && (v[a] == ' ' || v[a] == '\t')) ++a;
            while (b > a && (v[b - 1] == ' ' || v[b - 1] == '\t')) --b;
            if (ascii_lower(v.substr(a, b - a)) == want_lower) return true;
            i = j + 1;
        }
    }
    return false;
}

/* httplib's own test for a WebSocket upgrade (RFC 6455 §4.2.1), which it applies before the
 * pre-routing handler and does not export. A request it rejects is routed as a plain GET, so the
 * pre-routing handler must not leave such a request to httplib either. */
static bool is_socket_upgrade(const httplib::Request& q) {
    if (q.method != "GET" || !has_header_token(q, "Upgrade", "websocket"))
        return false;
    if (!has_header_token(q, "Connection", "upgrade"))
        return false;
    const std::string key = q.get_header_value("Sec-WebSocket-Key");
    if (key.size() != 24 || key[22] != '=' || key[23] != '=') return false;
    static const std::string b64 =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for (size_t i = 0; i < 22; ++i)
        if (b64.find(key[i]) == std::string::npos) return false;
    return q.get_header_value("Sec-WebSocket-Version") == "13";
}

/* Whether binding `a` conflicts with a listener on `b`, both in IPv6 form (IPv4 as
 * ::ffff:a.b.c.d). A listener on :: is taken to accept IPv4 too: the kernel's table does not say
 * when one is IPv6 only. */
static bool addresses_overlap(const in6_addr& a, const in6_addr& b) {
    if (IN6_IS_ADDR_UNSPECIFIED(&a) || IN6_IS_ADDR_UNSPECIFIED(&b)) return true;
    if (IN6_IS_ADDR_V4MAPPED(&a) && IN6_IS_ADDR_V4MAPPED(&b)) {
        static const uint8_t any[4] = {};
        if (!memcmp(a.s6_addr + 12, any, 4) || !memcmp(b.s6_addr + 12, any, 4)) return true;
    }
    return IN6_ARE_ADDR_EQUAL(&a, &b);
}

/* For a port whose bind failed with EADDRINUSE: true when no socket listens on it at an address
 * of `host`, so what holds it are connections of a server that has ended. Reads Linux's socket
 * tables, which list every user's sockets in this network namespace. False where they cannot be
 * read. A connect() would not do: it reaches one address of a wildcard, and takes a connection
 * of the server it finds. */
static bool only_leftovers_hold(const std::string& host, int port) {
    std::vector<in6_addr> ours;
    addrinfo hints{};
    hints.ai_socktype = SOCK_STREAM;
    addrinfo* found = nullptr;
    if (getaddrinfo(host.empty() ? nullptr : host.c_str(), "0", &hints, &found) != 0) return false;
    auto mapped = [](const void* v4) {
        in6_addr a{};
        a.s6_addr[10] = a.s6_addr[11] = 0xff;
        memcpy(a.s6_addr + 12, v4, 4);
        return a;
    };
    for (const addrinfo* i = found; i; i = i->ai_next) {
        if (i->ai_family == AF_INET)
            ours.push_back(mapped(&((const sockaddr_in*)i->ai_addr)->sin_addr));
        else if (i->ai_family == AF_INET6)
            ours.push_back(((const sockaddr_in6*)i->ai_addr)->sin6_addr);
    }
    freeaddrinfo(found);
    if (ours.empty()) return false;

    for (const char* table : {"/proc/net/tcp", "/proc/net/tcp6"}) {
        std::ifstream f(table);
        std::string line;
        if (!std::getline(f, line)) {   /* the column titles */
            if (!strcmp(table, "/proc/net/tcp6")) continue;   /* a kernel without IPv6 */
            return false;
        }
        while (std::getline(f, line)) {
            /* "sl: local:port remote:port state ...": hex, an address as words in host order. */
            char addr[33];
            unsigned p = 0, state = 0;
            if (sscanf(line.c_str(), " %*[0-9]: %32[0-9A-Fa-f]:%x %*[0-9A-Fa-f]:%*x %x", addr, &p,
                       &state) != 3)
                return false;
            if (state != 0x0A /* TCP_LISTEN */ || (int)p != port) continue;
            unsigned w[4] = {};
            const int words = sscanf(addr, "%8x%8x%8x%8x", &w[0], &w[1], &w[2], &w[3]);
            in6_addr theirs{};
            if (words == 4) memcpy(theirs.s6_addr, w, sizeof w);
            else if (words == 1) theirs = mapped(w);
            else return false;
            for (const in6_addr& a : ours)
                if (addresses_overlap(a, theirs)) return false;
        }
    }
    return true;
}

/* How long serve() waits for the connections a server left on its port: Linux holds one in
 * TIME_WAIT for 60 s, plus up to about 4 s of timer rounding. */
static constexpr std::chrono::seconds kLeftoverWait{70};

int HttpTransport::serve(const Router& router, const TransportOptions& o) {
    auto& svr = impl_->svr;

    /* A request line longer than CPPHTTPLIB_MAX_LINE_LENGTH is closed with no status: httplib's
     * line reader gives up before any handler, error handler or logger runs. The build sets
     * CPPHTTPLIB_REQUEST_URI_MAX_LENGTH to the same limit, so httplib's own 414 never fires. */
    svr.set_read_timeout(o.read_timeout_s, 0);
    svr.set_write_timeout(o.write_timeout_s, 0);
    svr.set_keep_alive_timeout(o.keep_alive_timeout_s);
    svr.set_payload_max_length(o.max_body_bytes);
    /* Streamed replies are one small write per token; Nagle would hold a chunk (the final one
     * included) for a delayed ACK, which is latency on every token for no throughput gain at
     * these write sizes. */
    svr.set_tcp_nodelay(true);
    /* httplib's default socket option is SO_REUSEPORT where the platform has it. With it, a
     * second server of the same user binds the port this one listens on without an error, and
     * the kernel splits the connections between the two. SO_REUSEADDR alone refuses the bind of
     * a port with a live listener, and lets a restart bind over the last run's TIME_WAIT
     * connections if that run set SO_REUSEADDR as well. A server that set SO_REUSEPORT alone
     * leaves connections that refuse the bind until they expire; the bind below waits for them.
     * Setting both options would bind over them at once, but would also let a later server that
     * sets SO_REUSEPORT share the port. */
    svr.set_socket_options([](socket_t sock) {
        httplib::set_socket_opt(sock, SOL_SOCKET, SO_REUSEADDR, 1);
    });

    const int nt = idle_workers(o.n_threads);
    const size_t most = (size_t)std::max<int64_t>(o.max_threads, nt);
    const size_t queued = (size_t)std::max<int64_t>(o.max_queued, 0);
    svr.new_task_queue = [nt, most, queued] { return new ConnectionPool((size_t)nt, most, queued); };

    /* Every response, refusals and preflights included: no browser may second-guess the type.
     * The JSON routes answer only the dashboard's own fetch, and a body sniffed as HTML would
     * otherwise execute where it was only meant to be read. */
    svr.set_default_headers({{"X-Content-Type-Options", "nosniff"}});

    /* An exception escaping a handler would close the connection with no body; answer 500 with
     * an error object instead. */
    svr.set_exception_handler([](const httplib::Request& req, httplib::Response& res,
                                 std::exception_ptr ep) {
        std::string what = "unhandled exception in handler";
        try { std::rethrow_exception(ep); }
        catch (const std::exception& e) { what = e.what(); }
        catch (...) {}
        /* e.what() can carry request text (a path, a header): keep it off the log as an
         * escape-sequence vector, and off the wire entirely -- the message a 500 carries back
         * must not echo the request or name how the server broke; that is what the log is for. */
        RAD_ERR("server: %s", log_sanitize(what).c_str());
        res.status = 500;
        res.set_content(error_body(req.path, 500, "internal_server_error",
                                   "the server faulted on this request; the reason is in its log"),
                        "application/json");
    });

    const std::string api_key = o.api_key;
    const bool cors = o.cors;
    const std::vector<Cidr> trusted = parse_cidrs(o.trusted_proxies);
    /* Combine all X-Forwarded-For header lines in wire order so proxies that append a separate
     * header line rather than comma-extending an existing one are not masked by a client-forged
     * first line. `peer` is sanitized and log-facing only; guards read `raw_peer`. */
    auto xff_all = [](const httplib::Request& q) -> std::string {
        auto [it, end] = q.headers.equal_range("X-Forwarded-For");
        if (it == end) return {};
        std::string out = it->second;
        for (++it; it != end; ++it) {
            out += ", ";
            out += it->second;
        }
        return out;
    };
    auto fill_peers = [trusted, xff_all](HttpRequest& req, const httplib::Request& hreq) {
        req.raw_peer = hreq.remote_addr + ":" + std::to_string(hreq.remote_port);
        req.peer = log_sanitize(attributed_client_cidrs(hreq.remote_addr, xff_all(hreq), trusted))
                   + ":" + std::to_string(hreq.remote_port);
    };
    /* The same identity for refusals answered before any HttpRequest exists (the key gate, the
     * duplicated security header): one audit trail, whoever the socket belongs to. */
    auto who = [trusted, xff_all](const httplib::Request& q) {
        return log_sanitize(attributed_client_cidrs(q.remote_addr, xff_all(q), trusted))
               + ":" + std::to_string(q.remote_port);
    };
    /* The headers a cross-origin client sends: the body type, either form of the API key, and the
     * anthropic-version and anthropic-beta headers of Anthropic's clients, which nothing reads. */
    static const char* const kCorsHeaders =
        "Content-Type, Authorization, X-Api-Key, anthropic-version, anthropic-beta";
    static const char* const kCorsMethods = "GET, POST, DELETE, OPTIONS";

    /* Whether a request carries the API key: `Authorization: Bearer` (OpenAI; the scheme is
     * case-insensitive, RFC 9110) or `X-Api-Key` (Anthropic, also accepted by llama-server). */
    auto key_ok = [api_key](const httplib::Request& hreq) -> bool {
        const std::string auth = hreq.get_header_value("Authorization");
        const size_t sp = auth.find(' ');
        const size_t cred = sp == std::string::npos ? sp : auth.find_first_not_of(' ', sp);
        const bool bearer = cred != std::string::npos && sp == 6 &&
                            std::equal(auth.begin(), auth.begin() + 6, "bearer",
                                       [](char a, char b) {
                                           return std::tolower((unsigned char)a) == b;
                                       });
        return (bearer && same_secret(auth.substr(cred), api_key)) ||
               same_secret(hreq.get_header_value("X-Api-Key"), api_key);
    };

    /* What a request must pass before its body is read, so a refused one never has it buffered. */
    auto gate = [api_key, cors, key_ok, who](const httplib::Request& hreq,
                                             httplib::Response& hres) -> bool {
        if (cors) {
            hres.set_header("Access-Control-Allow-Origin", "*");
            hres.set_header("Access-Control-Allow-Headers", kCorsHeaders);
            hres.set_header("Access-Control-Allow-Methods", kCorsMethods);
        }
        /* The probe paths and the dashboard page are exempt. A load balancer cannot send a
         * bearer token, and a browser opening the page cannot send a header; the page holds no
         * data and sends the key on every data fetch. Everything else is guarded, including
         * /tokenize, which vLLM leaves open (it only guards /v1).
         *
         * The exemption follows the methods those paths actually answer -- reads, plus the POST
         * /ping of the health-check convention -- so it cannot ride a method the router might
         * one day put behind one of these paths. */
        const std::string& p = hreq.path;
        const std::string& m = hreq.method;
        const bool reads  = m == "GET" || m == "HEAD";
        const bool probe  = p == "/health" || p == "/v1/health" || p == "/" || p == "/dashboard";
        const bool exempt = (reads && (probe || p == "/ping")) || (p == "/ping" && m == "POST");
        if (!api_key.empty() && !exempt) {
            if (!key_ok(hreq)) {
                /* Logged in Server::error_response's format; the gate answers before the router. */
                RAD_INFO("req refused from %s -> 401 authentication_error: invalid api key",
                         who(hreq).c_str());
                hres.status = 401;
                hres.set_content(error_body(p, 401, "authentication_error", "invalid api key"),
                                 "application/json");
                /* Close over it: a credential-guessing client should pay a fresh TLS/TCP setup
                 * per try, not one keep-alive for a thousand. */
                hres.set_header("Connection", "close");
                return false;
            }
        }
        return true;
    };

    auto bridge = [&router, fill_peers, api_key, key_ok](const httplib::Request& hreq, std::string body,
                            httplib::Response& hres, std::vector<FormPart> form = {}) {
        HttpRequest req;
        /* HEAD is GET without the body, which httplib leaves off the wire. */
        req.method = hreq.method == "HEAD" ? "GET" : hreq.method;
        req.path = hreq.path;
        req.body = std::move(body);
        req.form = std::move(form);
        fill_peers(req, hreq);
        req.authenticated = !api_key.empty() && key_ok(hreq);
        req.t_received_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now().time_since_epoch()).count();
        for (auto& h : hreq.headers) req.headers[h.first] = h.second;
        for (auto& p : hreq.params) req.query[p.first] = p.second;
        req.closed = [&hreq] { return hreq.is_connection_closed(); };

        HttpResponse res = router.dispatch(std::move(req));
        apply(res, hres);

        if (!res.streaming()) {
            hres.set_content(std::move(res.body), res.content_type);
            if (res.on_close) res.on_close(true);
            return;
        }

        /* Streaming. The shared_ptr keeps the handler's state alive, because httplib calls the
         * provider after this function returns. The releaser reports whether the peer went away
         * and is where cancellation hooks in. */
        auto st = std::make_shared<HttpResponse>(std::move(res));
        hres.set_chunked_content_provider(
            st->content_type,
            [st](size_t /*offset*/, httplib::DataSink& sink) -> bool {
                /* httplib guards this side of the socket, but a stream that dies by exception
                 * must still be logged here. */
                std::string chunk;
                bool more = true;
                try {
                    more = st->next(chunk);
                } catch (const std::exception& e) {
                    RAD_ERR("server: stream provider threw: %s", log_sanitize(e.what()).c_str());
                    sink.done();
                    return true;
                } catch (...) {
                    RAD_ERR("server: stream provider threw a non-standard exception");
                    sink.done();
                    return true;
                }
                if (!chunk.empty()) {
                    if (!sink.write(chunk.data(), chunk.size())) return false;  /* peer gone */
                }
                /* The end is done() and true: false cancels the response, and httplib closes a
                 * connection the client would reuse for its next request. */
                if (!more) sink.done();
                return true;
            },
            [st](bool ok) {
                st->next = nullptr;
                if (st->on_close) st->on_close(ok);
            });
    };

    /* The sum of buffered bodies across all connections, and its budget. Bodies are buffered
     * whole before parse, admission or any accounting sees them, so the per-request cap alone
     * bounds none of the total: a few hundred concurrent large POSTs is an OOM that reaches the
     * engine before any 429 does. Over budget, the body is refused mid-read with a 429. */
    const size_t inflight_limit =
        o.max_inflight_body_bytes ? o.max_inflight_body_bytes : 8 * o.max_body_bytes;
    auto inflight = std::make_shared<std::atomic<size_t>>(0);

    /* A body is read straight into the string the handler parses. httplib's own Request hands
     * it out only const, so it would be copied and held twice. A multipart body (an image
     * upload) is read part by part, each into its own string, under the same limit. */
    auto read_and_bridge = [bridge, inflight, inflight_limit](const httplib::Request& q,
                                                              httplib::Response& s,
                                                              const httplib::ContentReader& read) {
        std::string body;
        std::vector<FormPart> form;
        /* Every byte appended is held against the budget until the handler is done with the
         * body it belongs to; the guard releases the whole reservation on any exit. */
        size_t held = 0;
        struct Releaser {
            std::shared_ptr<std::atomic<size_t>> n;
            size_t* held;
            ~Releaser() { n->fetch_sub(*held); }
        } releaser{inflight, &held};
        bool over = false;
        auto room = [&](size_t n) {
            held += n;
            if (inflight->fetch_add(n) + n <= inflight_limit) return true;
            over = true;
            return false;
        };
        constexpr size_t kMaxFormParts = 1024;
        const bool ok = q.is_multipart_form_data()
            ? read([&form, &room](const httplib::FormData& f) {
                       if (form.size() >= kMaxFormParts) return false;
                       const size_t overhead =
                           sizeof(FormPart) + f.name.size() + f.filename.size() + f.content_type.size();
                       if (!room(overhead)) return false;
                       form.push_back(FormPart{ f.name, f.filename, f.content_type, {} });
                       return true;
                   },
                   [&form, &room](const char* p, size_t n) {
                       if (!room(n)) return false;
                       if (!form.empty()) form.back().data.append(p, n);
                       return true;
                   })
            : read([&body, &room](const char* p, size_t n) {
                       if (!room(n)) return false;
                       body.append(p, n);
                       return true;
                   });
        if (!ok) {
            if (over) {
                /* The summed budget, not the per-request cap: name it so the client reads the
                 * retry for what it is, not as its own file having grown too large. */
                s.status = 429;
                s.set_header("Retry-After", "5");
                s.set_content(error_body(q.path, 429, "rate_limit_error",
                                         "the server is holding more request bodies than its "
                                         "total buffering budget allows; retry shortly"),
                              "application/json");
                return;
            }
            /* httplib has already set 413 for a body over the limit; anything else is a peer
             * that stopped sending partway. */
            if (s.status < 0) {
                s.status = 400;
                s.set_content(error_body(q.path, 400, "invalid_request_error",
                                         "the request body could not be read"),
                              "application/json");
            }
            return;
        }
        bridge(q, std::move(body), s, std::move(form));
    };

    /* The preflight allows whatever headers it is asked about. Browser clients send more than
     * the two this server reads (the OpenAI SDK adds x-stainless-*), and an unlisted one fails
     * the request. `*` cannot stand for Authorization in CORS, so the requested list is echoed. */
    auto preflight = [cors](const httplib::Request& req, httplib::Response& res) {
        if (cors) {
            const std::string asked = req.get_header_value("Access-Control-Request-Headers");
            res.set_header("Access-Control-Allow-Origin", "*");
            res.set_header("Access-Control-Allow-Headers", asked.empty() ? kCorsHeaders : asked);
            res.set_header("Access-Control-Allow-Methods", kCorsMethods);
            res.set_header("Access-Control-Max-Age", "86400");
        }
        res.status = 204;
    };

    /* Socket routes. An upgrade is gated before httplib answers 101 by the same key, carried the
     * ways a socket client can carry it, and, with CORS off, by its Origin: a browser lets any
     * page open a socket to any host, and CORS is what would otherwise keep another site's page
     * out. True when the upgrade may proceed; false with the refusal in `s`. */
    auto socket_gate = [api_key, cors, key_ok, who](const httplib::Request& q,
                                                    httplib::Response& s) -> bool {
        auto refuse = [&](int status, const char* type, const std::string& why) {
            RAD_INFO("req refused from %s -> %d %s: %s", who(q).c_str(),
                     status, type, why.c_str());
            s.status = status;
            if (status == 401) s.set_header("Connection", "close");
            s.set_content(error_body(q.path, status, type, why), "application/json");
            return false;
        };
        if ((!cors || api_key.empty()) && q.has_header("Origin")) {
            std::string origin = q.get_header_value("Origin");
            const size_t at = origin.find("://");
            if (at != std::string::npos) origin = origin.substr(at + 3);
            if (ascii_lower(origin) != ascii_lower(q.get_header_value("Host")))
                return refuse(403, "permission_error",
                              !cors
                                  ? "a page on another origin may not open this socket (--no-cors)"
                                  : "a page on another origin may not open this socket without --api-key");
        }
        bool proto_key_ok = false;
        if (!api_key.empty() && !key_ok(q)) {
            const auto range = q.headers.equal_range("Sec-WebSocket-Protocol");
            for (auto it = range.first; it != range.second && !proto_key_ok; ++it)
                proto_key_ok = offers_key(it->second, api_key);
        }
        if (!api_key.empty() && !key_ok(q) && !proto_key_ok)
            return refuse(401, "authentication_error", "invalid api key");
        return true;
    };
    for (const std::string& path : router.socket_routes()) {
        const SocketHandler h = *router.socket_for(path);
        svr.WebSocket(
            path,
            [h, fill_peers, api_key](const httplib::Request& hreq, httplib::ws::WebSocket& ws) {
                HttpRequest req;
                req.method = hreq.method;
                req.path = hreq.path;
                req.authenticated = !api_key.empty();
                fill_peers(req, hreq);
                for (auto& hd : hreq.headers) req.headers[hd.first] = hd.second;
                for (auto& p : hreq.params) req.query[p.first] = p.second;
                req.closed = [&hreq] { return hreq.is_connection_closed(); };
                HttplibConn conn(ws);
                try {
                    h(req, conn);
                } catch (const std::exception& e) {
                    /* The path is client text and e.what() can carry some: both are log
                     * vectors until sanitized, exactly as in the exception handler above. */
                    RAD_ERR("server: %s on %s", log_sanitize(e.what()).c_str(),
                            log_sanitize(req.path).c_str());
                    conn.close(1011, "internal error");
                }
            },
            /* `realtime` when it is offered, as OpenAI's server answers; otherwise none. */
            [](const std::vector<std::string>& offered) -> std::string {
                for (const auto& p : offered)
                    if (p == "realtime") return p;
                return std::string();
            });
    }

    /* The router routes every request, not httplib: registered under its own method, a route
     * would make httplib answer the same path under another method 404, where the router answers
     * 405 (http.h). So a request is answered here, before httplib routes it, unless a route takes
     * it with a body to read: httplib hands its body reader only to a route's handler, so those
     * routes are registered below and left to it. A request no route takes is answered without
     * its body being read. */
    svr.set_pre_routing_handler([&router, gate, socket_gate, bridge, who,
                                 preflight](const httplib::Request& q, httplib::Response& s) {
        /* A security-relevant header sent twice is a request built to be read two ways: this
         * server reads the first copy, a proxy in front may read the last or join them, and any
         * disagreement over a key, an Origin or the Host the keyless routes pin to depends on
         * which reader you ask. Refuse the whole request rather than pick a reader.
         * (Duplicated Content-Length is httplib's own rejection, in read_headers.) The lookup
         * is case-insensitive, so `Authorization` beside `authorization` counts as two. */
        for (const char* h : {"Host", "Authorization", "X-Api-Key", "Origin"}) {
            if (q.get_header_value_count(h) > 1) {
                RAD_INFO("req refused from %s -> 400 invalid_request_error: duplicate %s header",
                         who(q).c_str(), h);
                s.status = 400;
                s.set_content(error_body(q.path, 400, "invalid_request_error",
                                         std::string("the ") + h + " header was sent twice"),
                              "application/json");
                return httplib::Server::HandlerResponse::Handled;
            }
        }
        /* A WebSocket upgrade to a socket route is left to httplib, which then answers 101 and
         * runs the route's socket handler. */
        if (is_socket_upgrade(q) && router.socket_for(q.path))
            return socket_gate(q, s) ? httplib::Server::HandlerResponse::Unhandled
                                     : httplib::Server::HandlerResponse::Handled;
        if (q.method == "OPTIONS") {
            preflight(q, s);
            return httplib::Server::HandlerResponse::Handled;
        }
        if (!gate(q, s)) return httplib::Server::HandlerResponse::Handled;
        /* POST /ping is auth-exempt and ignores any body: answer directly here (closing the
         * socket if an unauthenticated client sent a framed body) so it never buffers up to
         * max_body_bytes or consumes the global inflight body budget. */
        if (q.method == "POST" && q.path == "/ping") {
            if (q.has_header("Transfer-Encoding") ||
                (q.has_header("Content-Length") && q.get_header_value("Content-Length") != "0"))
                s.set_header("Connection", "close");
            bridge(q, std::string(), s);
            return httplib::Server::HandlerResponse::Handled;
        }
        if (q.method != "GET" && q.method != "HEAD" && router.allows(q.method, q.path))
            return httplib::Server::HandlerResponse::Unhandled;
        bridge(q, std::string(), s);
        return httplib::Server::HandlerResponse::Handled;
    });
    for (const auto& sig : router.routes()) {
        const size_t sp = sig.find(' ');
        const std::string method = sig.substr(0, sp), path = sig.substr(sp + 1);
        if (method == "POST") svr.Post(path, read_and_bridge);
        else if (method == "PUT") svr.Put(path, read_and_bridge);
        else if (method == "PATCH") svr.Patch(path, read_and_bridge);
        else if (method == "DELETE") svr.Delete(path, read_and_bridge);
    }

    /* What httplib answers itself (a malformed request, a body over the limit, a body sent to a
     * path its route pattern does not spell) has no body. Give such errors an OpenAI error object
     * like every other refusal; a response that already has a body (the router's 404 and 405,
     * the gate's 401) is left as it is. */
    svr.set_error_handler([cors](const httplib::Request& req, httplib::Response& res) {
        if (!res.body.empty()) return httplib::Server::HandlerResponse::Unhandled;
        if (cors) res.set_header("Access-Control-Allow-Origin", "*");
        const std::string type = res.status == 404 ? "not_found_error"
                               : res.status >= 500 ? "internal_server_error"
                                                   : "invalid_request_error";
        const std::string what = res.status == 404 ? "no route for " + req.method + " " + req.path
                                                   : httplib::status_message(res.status);
        res.set_content(error_body(req.path, res.status, type.c_str(), what),
                        "application/json");
        return httplib::Server::HandlerResponse::Handled;
    });

    /* Bind once: binding a named port and then any port would leave the first socket bound and
     * unused. */
    int port = -1;
    bool waited = false;
    const auto give_up = std::chrono::steady_clock::now() + kLeftoverWait;
    for (;;) {
        /* httplib reports only that it failed; errno is still that of its bind() or listen(). */
        errno = 0;
        port = o.port == 0 ? svr.bind_to_any_port(o.host.c_str())
               : svr.bind_to_port(o.host.c_str(), o.port) ? o.port : -1;
        /* A stop() from here on closes the socket and listen_after_bind() returns; one that came
         * before the bind found no socket to close. */
        if (impl_->stopped.load()) { svr.stop(); return RAD_OK; }
        if (port > 0) break;
        if (errno != EADDRINUSE || o.port <= 0) {
            RAD_ERR("server: cannot bind %s:%d", o.host.c_str(), o.port);
            return RAD_E_IO;
        }
        if (!only_leftovers_hold(o.host, o.port)) {
            RAD_ERR("server: cannot bind %s:%d: the port is in use", o.host.c_str(), o.port);
            return RAD_E_IO;
        }
        if (std::chrono::steady_clock::now() >= give_up) {
            RAD_ERR("server: cannot bind %s:%d: nothing listens on the port, but connections an "
                    "earlier server left on it still hold it", o.host.c_str(), o.port);
            return RAD_E_IO;
        }
        if (!waited)
            RAD_WARN("server: nothing listens on %s:%d, but connections an earlier server left on "
                     "it still hold it; waiting up to %d s for them to expire", o.host.c_str(),
                     o.port, (int)kLeftoverWait.count());
        waited = true;
        /* A failed bind marks httplib's server as ended, and only its stop() lifts that. */
        svr.stop();
        std::this_thread::sleep_for(std::chrono::milliseconds(250));
    }
    impl_->port.store(port);
    RAD_INFO("server: listening on http://%s:%d (%d threads, up to %zu)", o.host.c_str(), port,
             nt, most);
    if (o.keyless_remote_access) warn_keyless_remote_access(o.host, port);
    return svr.listen_after_bind() ? RAD_OK : RAD_E_IO;
}

}  /* namespace server */
}  /* namespace rad */
