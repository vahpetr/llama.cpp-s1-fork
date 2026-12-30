/* front.h -- the process's one listener in front of every model's server (docs/MULTIMODEL.md §5).
 *
 * Each engine builds its own Server, as a process serving one model always has: its routes, its
 * limits, its tokenizer and template, its metrics. The Front owns the socket. It registers the
 * routes every model server registers, reads which model a request names, and hands the request
 * to that model's router. The model servers never listen.
 *
 * A request picks its model by, in order: a `model` query parameter, a `model` form field, the
 * body's top-level `model` string. `base:adapter` names an adapter of the model `base`; the server
 * then sees the adapter's own name, as a one-model process would. A request naming no model goes
 * to the model named or aliased `default`, or to the only model when there is one. A request that
 * names a job by id (a video, a shape) and no model asks every loaded model, and the one that knows
 * the id answers.
 *
 * Every model the configuration names is known to the Front from the start, loaded or not (§8.1):
 *
 *   Cold     not loaded. A request for it asks the fleet to load it (the demand callback) and
 *            waits.
 *   Loading  the fleet is loading it; requests wait.
 *   Open     its server takes requests.
 *   Closing  it is leaving (an eviction, an unload, a reload); new requests wait for it to come
 *            back, the responses already handed out finish.
 *   Failed   its last load failed; requests are refused with the reason until the retry time,
 *            and the first request after that asks for a load again.
 *   Parked   loaded but out of VRAM (§7): its memory waits in host RAM. A request asks the fleet
 *            to bring it back, as for a Cold model, and waits.
 *
 * A request naming a finished job by id is answered here, whatever state its model is in
 * (keep_job).
 *
 * A waiting request waits at most its model's load timeout, then gets 503 with Retry-After. A
 * streaming request (`"stream": true`) is answered at once with an event stream that carries an
 * SSE comment every keepalive interval while it waits, so proxies and clients keep the connection;
 * the model's own stream follows on the same connection (§8.2), and a refusal comes as the error
 * event that stream would end in. A stream that waits inside its model (queued, or in line for an
 * adapter slot) gets a comment each interval it sends nothing, too.
 *
 * The Front answers itself for the routes that describe the whole process: /v1/models (every model
 * and alias, with its state), /health, /metrics (every loaded model's series, each family once,
 * plus the fleet's).
 *
 * Lifetime: a model attaches once its server is ready and detaches before the server goes away.
 * detach() waits for every response handed out for that model to be finished with (the response
 * object, and so its stream, holds a lease), so a server is never destroyed under a stream.
 */
#pragma once
#include "lora/config.h"
#include "server/http.h"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace rad {
namespace server {

class Server;

class Front {
public:
    enum class State { Cold, Loading, Open, Closing, Failed, Parked };
    static const char* state_name(State s);

    /* Upper bounds, in seconds, of the buckets of a request's wait for its model to open
     * (Activity::wait_le; the last bucket, +Inf, is `waits`). */
    static constexpr std::array<double, 9> kWaitLe = { 0.01, 0.1, 0.5, 1, 2, 5, 10, 30, 60 };

    /* What the fleet reads to schedule (docs/MULTIMODEL.md §8.3) and reports. */
    struct Activity {
        State    state = State::Cold;
        int64_t  leases = 0;        /* responses handed out and not yet finished */
        int64_t  waiting = 0;       /* requests waiting for it to open */
        uint64_t last_used_ns = 0;  /* rad_mono_ns of the last lease taken or returned */
        uint64_t uses = 0;          /* leases taken since it was added */
        /* How long the leased requests waited for the model to open (a load or a restore; 0 for
         * one that found it open): how many, their sum, and the cumulative count at or under each
         * bound. */
        uint64_t waits = 0;
        double   wait_s = 0;
        std::array<uint64_t, kWaitLe.size()> wait_le{};
    };

    /* `keepalive_ms` is the SSE comment interval for streaming requests that wait; 0 sends none. */
    Front(TransportOptions t, int64_t keepalive_ms);
    ~Front();
    Front(const Front&) = delete;
    Front& operator=(const Front&) = delete;

    /* A model the process serves, Cold. A request for it waits at most `wait_ms` for it to open.
     * `required` models must be open for /health to answer 200 (pinned and preloaded ones).
     * Non-empty `members` instead makes the name a virtual id (docs/MULTIMODEL.md §8.5): it
     * configures no engine and is never open, loaded or leased itself. Requests naming it route
     * to whichever member is open, in the order listed -- or, with `balance`, to the open member
     * with the fewest responses in flight, the earlier listed on a tie; while none is, they join
     * a member already loading, or ask the first member that failure is not holding to load, and
     * wait, exactly as if that member had been named. Its card in /v1/models reports the member it
     * currently routes to. Members are looked up when a request routes, so they may be added
     * after the virtual name; the list may also clear again (a reload that turned the name back
     * into a model passes empty members), in the same lock hold as the registration.
     * `cvec_names`: it has control-vector slots, so a request waking it may name one.
     * `max_model_len`: its configured context, which its card reports while no engine can
     * (0: not configured, and the card says nothing until the model opens).
     * `request_defaults`: a JSON object of request fields (fill_defaults), or empty. */
    void add(const std::string& name, const std::vector<std::string>& aliases, int64_t wait_ms,
             bool required, const std::vector<std::string>& members = {}, bool cvec_names = false,
             int64_t max_model_len = 0, bool balance = false,
             const std::string& declared_caps = {}, const LoraConfig& lora = {},
             const std::string& metadata = {}, const std::string& request_defaults = {});
    /* True for a virtual name (which no fleet command -- load, park, unload, pin, unpin --
     * addresses). */
    bool is_virtual(const std::string& name) const;
    /* The members a virtual name routes among, in order; empty for a name that is not virtual. */
    std::vector<std::string> virtual_members(const std::string& name) const;
    /* The fleet's verdict that a model not open could come onto its cards now without
     * displacing a busy model: what a virtual id's routing prefers among its members. */
    void set_room(const std::string& name, bool room);
    /* A virtual name's `pool-spill`: an open member holding `spill` requests or more sends new
     * ones to another member that is open below it, loading, or has room. 0 never spills. */
    void set_spill(const std::string& name, int64_t spill);
    /* What a request asks of a virtual id's members (read_ask), for the routing's fit and
     * priority rules. Zero or false is not asked. */
    struct Ask {
        int64_t width = 0, height = 0;   /* the output picture or frame */
        int64_t refs = 0;                /* pictures sent with it */
        int64_t n = 0;                   /* images asked for */
        double  seconds = 0;             /* a video's length */
        bool    loras = false;
        bool    low = false;             /* `priority` below 0 */
    };
    static Ask read_ask(const HttpRequest& q);
    /* Whether a model would accept `a`, by the limits its card (`caps`, capabilities()) states;
     * a limit not stated, or a card not known yet, accepts. */
    static bool fits(const std::string& caps, const Ask& a);
    /* Why a card refuses `a`, or empty when it fits. */
    static std::string misfit(const std::string& caps, const Ask& a);
    /* A virtual id's card capabilities: the routed member's, with the limits fits() reads widened
     * to the widest among the members whose cards are known (`members`). */
    static std::string pool_caps(const std::string& routed, const std::vector<std::string>& members);
    /* A name's request defaults (docs/MULTIMODEL.md, Request Defaults): each field of the JSON
     * object `defaults` that an image or video request on `path` leaves out or null is set in
     * place, in the JSON body or as a form field. A request through a virtual id is filled from
     * the id, then from the member that serves it, so the id's fields win. Fields the endpoint
     * does not take are skipped: size on an edit, which keeps its picture's size, and each API's
     * own; a request that names its size, guidance or adapters in another of its fields keeps
     * them (`width`, `true_cfg_scale`, `target`, <lora:...> tags), and `loras: []` asks for none.
     * The recommended ranges are the card's alone. */
    static void fill_defaults(HttpRequest* q, const std::string& path, const std::string& defaults);
    /* Forgets a model (hot reload removed it): requests for it are 404 from now on. Waits for its
     * leases like detach(). */
    void remove(const std::string& name, bool abort_waiters = false);
    /* The model's aliases, wait, health requirement, slots and context change (hot reload). */
    void update(const std::string& name, const std::vector<std::string>& aliases, int64_t wait_ms,
                bool required, bool cvec_names = false, int64_t max_model_len = 0,
                const std::string& declared_caps = {}, bool reconfigured = false,
                const LoraConfig& lora = {}, const std::string& metadata = {},
                const std::string& request_defaults = {});
    /* Called when a request needs a Cold or Parked model, or a Failed one past its retry time, and
     * again on every wake-up while the request waits for it. It runs under the Front's lock, so it
     * must not block or call back into the Front; the fleet queues a load. */
    void set_demand(std::function<void(const std::string&)> f) { demand_ = std::move(f); }
    /* Extra JSON members for a model's /v1/models card (state detail, cards), and extra metrics
     * text; both from the fleet. */
    void set_describe(std::function<std::string(const std::string&)> f) { describe_ = std::move(f); }
    void set_metrics(std::function<std::string()> f) { fleet_metrics_ = std::move(f); }
    /* Told each time a model opens with what it does, after the Front's lock is released; the
     * fleet keeps it so a restart can describe the model before it loads again. */
    void set_caps_learnt(std::function<void(const std::string&, const std::string&)> f) {
        caps_learnt_ = std::move(f);
    }
    /* What the model did when it last opened in an earlier process with the same configuration
     * and file; below the fleet file's declaration and the live answer. Empty forgets it. */
    void seed_caps(const std::string& name, const std::string& caps);

    /* What the model does (Server::capabilities_json), from when it last opened: it stays known
     * after unload. Before the first load, return any capabilities declared in the fleet file,
     * else those remembered from an earlier process (seed_caps). */
    std::string capabilities(const std::string& name) const;

    /* The fleet is loading it. */
    void loading(const std::string& name);
    /* A load nobody asked for gave up (the fleet's warm-up): a loading model is cold again, and
     * any request that came meanwhile asks for it anew. */
    void abandon(const std::string& name);
    /* An operator's load request ends a failed model's retry wait: it is Cold again, so the
     * request that follows reads the new load's outcome, not the last one's. */
    void retry(const std::string& name);
    /* A Cold model is parked (its memory waits in host RAM), or no longer is. */
    void set_parked(const std::string& name, bool parked);
    /* The load failed: requests waiting get `why` and `code` as their refusal, and so do new ones
     * until `retry_ms` from now; after that a request asks for a load again. The code says what
     * kind of failure it was: insufficient_memory or load_failed (503 with Retry-After: asking
     * again may succeed), weights_unavailable or unsupported (500: it will not, until the
     * operator acts). A request refused insufficient_memory that may wait past `retry_ms` waits
     * instead, and asks for the load again then. */
    void fail(const std::string& name, const std::string& why, const char* code, int64_t retry_ms);
    /* `s` serves the model `name` from now on. */
    void attach(const std::string& name, const std::vector<std::string>& aliases, Server* s);
    /* No new request reaches `name` (they wait for it to come back); returns once every response
     * handed out for it is gone, or after `wait_ms`, whichever is first. False when responses were
     * still held at the deadline, and the model stays Closing; a later call waits again. On true
     * the model is Cold. */
    bool detach(const std::string& name, int wait_ms);

    Activity activity(const std::string& name) const;
    /* The leases a model's name now holds under the name `name:adapter` (the tail a request put
     * after the colon). 0 when nothing runs under that suffix and 0 for a model that serves no
     * adapter of that name: the Front counts names, and an unasked name has none. */
    int64_t adapter_leases(const std::string& name, const std::string& adapter) const;
    /* Every model's name, in the order added. */
    std::vector<std::string> names() const;

    /* A job accepted on a leased server outlives the create response. Retain the model until
     * the job finishes and keep_job owns its response. A leased server may be draining. */
    std::shared_ptr<void> hold_active_job(const Server* server);

    /* A finished job of a model (a video, a shape), named by its id in the path (/v1/videos/{id},
     * /status/{id}). The model's memory may go at any moment after it finishes, and with it the
     * server that made the job, so from here on `answer` serves every request naming that id, and
     * a client polling for its result is no reason to bring the model back. Kept until `expires_at`
     * (unix seconds) and among the newest `max_kept`; a DELETE is answered and forgets it. */
    void keep_job(const std::string& id, int64_t expires_at, int64_t max_kept, Handler answer,
                  std::string prefix = {});
    /* What answers the kept job a request's path names; empty when there is none. */
    Handler kept_job(const HttpRequest& q);

    /* A route the Front answers itself (the fleet's /admin routes). Before run(). */
    void route(const std::string& method, const std::string& path, Handler h);

    /* A dashboard read of an open model made in-process (the fleet's history reads /stats this
     * way): the body of `path` as the model's server answers it, or empty when the model is not
     * open or does not answer 200. Like a dashboard read from the socket it is not a use: it
     * neither brings a model back nor keeps one from going idle. */
    std::string peek(const std::string& model, const std::string& path);

    /* One model's call of another (disaggregated prefill: a decode end's prompt on its prefill
     * end, Server::handoff_prefill): `model`'s server, open for as long as `*held` lives, waited
     * for as a request for it would be. Null when there is no such model or it did not open. */
    Server* partner(const std::string& model, std::shared_ptr<void>* held,
                    const std::function<bool()>& cancel = {});
    struct PartnerCandidate {
        std::string           name;
        Server*               server = nullptr;
        int64_t               busy = 0;   /* other active leases on this replica */
        std::shared_ptr<void> held;
    };
    /* All currently open partner replicas for `model` (supporting data-parallel prefill pools
     * defined as a virtual id with `pool: [pre0, pre1, ...]`). When `model` is a virtual pool and
     * one or more members are Open, returns a quiet lease on every Open member with its current
     * busy lease count; otherwise falls back to partner() to wake a single model or member. */
    void partner_candidates(const std::string& model, std::vector<PartnerCandidate>* out,
                            const std::function<bool()>& cancel = {});
    /* Record a real handoff use on a partner chosen from `partner_candidates`, updating `uses`
     * and `last_used_ns` so active DP prefill replicas do not appear idle to LRU/park logic. */
    void note_partner_use(const std::string& name);

    /* Blocks serving until stop(). */
    int  run();
    int  port() const { return transport_.port(); }
    /* Signal waiters in lease() to unblock without stopping the HTTP listener yet. */
    void begin_stop();
    void stop();
    bool stopping() const { return stopping_.load(std::memory_order_acquire); }

    /* Forward a per-model HTTP request through the same dispatch path as the listener. */
    HttpResponse forward(HttpRequest q);

    /* The model a request names, as read before any parsing (see the file header), or "". */
    static std::string requested_model(const HttpRequest& q);
    /* A read the dashboard polls. It reports on a model and is no reason to bring one back, so it
     * is refused while that model is not open, where a request for work would wait for it. */
    static bool dashboard_read(const HttpRequest& q);
    /* GET /v1/loras for a generator that is not open, from its adapter files; none when the
     * model is open, takes no adapters, or is not yet known to be a generator. */
    std::optional<HttpResponse> cold_loras(const std::string& model);
    /* A chat prompt's token count (the input_tokens and count_tokens routes) for a model that is
     * not open and whose card says it chats, from `counter_`'s server; none when there is no such
     * server or it refuses the request, which then loads the model as before. Not a use. */
    std::optional<HttpResponse> cold_count(const HttpRequest& q, const std::string& model);
    /* What counts a prompt's tokens for a model that is not open (Engine::prompt_server), by its
     * name, or null. Called outside the Front's lock. */
    void set_counter(std::function<std::shared_ptr<Server>(const std::string&)> f) {
        counter_ = std::move(f);
    }
    /* Whether the front's route for this request was registered guarded -- i.e. its handler
     * answers the local operator only keyless -- so a stranger's call does not wake a parked
     * model just to be refused. Derived from the router's own guarded marks (set at each route's
     * registration in Server::register_routes), so the front and the handler cannot drift: the
     * matcher that decides here is the one that reaches the handler. */
    bool guarded_route(const HttpRequest& q) const;
    /* Which requests speak for the machine's operator -- the fleet sets this to its admin
     * guard's predicate. Set, the guarded routes above bring a cold or parked model back only
     * for those callers; unset, they wake as any request does (no fleet, no guards to precede). */
    void set_operator_rule(std::function<bool(const HttpRequest&)> f) { operator_rule_ = std::move(f); }
    /* The caller-side view of the rule: a wired rule decides; no rule at all (the front used
     * without fleet wiring, as in its own tests) trusts the caller. */
    bool caller_is_operator(const HttpRequest& q) const { return !operator_rule_ || operator_rule_(q); }

private:
    struct Entry;
    static State shown(const Entry* e);
    struct Entry {
        std::string              name;
        std::vector<std::string> aliases;
        Server*                  server = nullptr;
        State                    state = State::Cold;
        /* A virtual name (add with members): the pool it routes among, in preference order (the
         * front is preferred). Empty members means an ordinary model. The entry keeps no
         * server, state or lease of its own -- routing reads the members. */
        std::vector<std::string> members;
        bool                     balance = false;   /* virtual: open members share by load */
        int64_t                  spill = 0;         /* virtual: set_spill */
        bool                     room = false;      /* set_room */
        std::string              why;               /* State::Failed: the reason */
        std::string              code;              /* State::Failed: its kind (fail) */
        std::string              caps;              /* what it does, from when it last opened */
        std::string              declared_caps;     /* capabilities configured before first load */
        std::string              cached_caps;       /* remembered from an earlier process */
        /* What its card says: the open engine's, else the cached ones with the declared ones
         * over them. */
        std::string card_caps() const;
        LoraConfig               lora;              /* --lora, --lora-dir: listed while not open */
        std::string              metadata;          /* add's metadata */
        std::string              request_defaults;  /* add's request_defaults */
        uint64_t                 retry_ns = 0;      /* State::Failed: when a request may ask again */
        int64_t                  wait_ms = 0;
        bool                     required = false;
        bool                     removed = false;
        bool                     abort_waiters = false;
        bool                     cvec_names = false;
        int64_t                  max_model_len = 0; /* --max-model-len, shown while no engine is open */
        int64_t                  leases = 0;
        int64_t                  quiet_leases = 0;
        int64_t                  waiting = 0;
        uint64_t                 wait_grace_ns = 0; /* bridges SSE keepalive slices between lease() calls */
        /* Leases taken under the name `name:adapter`, keyed by what the request put after the
         * colon. The Front knows no adapters -- it counts the name a request asked by, so the
         * suffix is just the name's tail. Only lease() fills this in; card reads, health reads
         * and broadcast holds name no adapter. */
        std::map<std::string, int64_t> adapter_leases;
        uint64_t                 last_used_ns = 0;
        uint64_t                 uses = 0;
        uint64_t                 waits = 0;
        double                   wait_s = 0;
        std::array<uint64_t, kWaitLe.size()> wait_le{};
    };
    struct KeptJob {
        std::string id;
        int64_t     expires_at = 0;
        Handler     answer;
        std::string prefix;
    };
    enum class Got { Leased, Refused, Waiting };

    /* The entry `model` resolves to (a name, an alias, or `base` of base:adapter), under mu_. */
    Entry* resolve(const std::string& model);
    /* The member a virtual entry currently routes to (caller holds mu_), by add's rules for
     * `ask` (none: a request that asks nothing). Null when the pool names nothing the Front can
     * serve. `e` itself when ordinary. */
    Entry* routed_locked(Entry* e, const Ask* ask = nullptr) const;
    /* fill_defaults from the member a request through a virtual id reached, after the id's own;
     * not under mu_. */
    void fill_member_defaults(HttpRequest* q, const std::string& model, const Entry* member);
    /* pool_caps() of a virtual id, from its members' cards as known now; under mu_. */
    std::string pool_caps_locked(const Entry* virt, const Entry* routed) const;
    /* Makes a leased request name the server it reached: `base:adapter` becomes the adapter's
     * own name and a virtual id (§8.5) becomes the member's name (its adapter tail kept).
     * `via_virtual` is the lease's verdict, taken under the lock, that the name the request
     * carried was a virtual id: a reload that flips the name afterward must not redecide how
     * an already-leased request spells itself. */
    void serve_as(HttpRequest* q, const std::string& model, const std::string& target,
                  bool via_virtual) const;
    /* A lease on the entry `model` resolves to, waiting for it to open for at most `wait_ms`
     * (-1: until the whole wait's end). *until_ns (rad_mono_ns) is the end of the whole wait; a
     * zero there, or a null `until_ns`, starts the wait now with the entry's load timeout, and the
     * end is written back so later calls continue the same wait. Refused with *refusal set when
     * there is no such model, it failed, or the whole wait passed; Waiting when only `wait_ms`
     * passed. `*via_virtual`, when given, says whether the name the request carried was a virtual
     * id -- decided under the lock, so a later reload cannot redecide the request's spelling. */
    /* `operator_ok` is the caller's verdict of operator_rule_ on its request: a Failed model's
     * refusal prose (the last load error, which names paths and fetch URLs) goes to operators
     * only; a stranger gets the state without the story. */
    Got lease(const std::string& model, const std::string& path, int64_t wait_ms,
              uint64_t* until_ns, Entry** out, std::shared_ptr<void>* held, HttpResponse* refusal,
              bool operator_ok, bool* via_virtual = nullptr,
              const std::function<bool()>& peer_gone = {}, const Ask* ask = nullptr,
              uint64_t* began_ns = nullptr);
    /* `adapter` is the tail of the requested name after the colon, empty when the request named
     * the model itself: the lease then marks no adapter. */
    std::shared_ptr<void> lease_entry(Entry* e, const std::string& adapter = "");
    std::shared_ptr<void> lease_quiet(Entry* e);
    HttpResponse forward_waiting(HttpRequest q, const std::string& model,
                                 const std::optional<Ask>& ask);
    void         forward_socket(const HttpRequest& q, WsConn& c);
    HttpResponse models(const HttpRequest& q);
    HttpResponse health(const HttpRequest& q);
    HttpResponse metrics(const HttpRequest& q);
    void         install_routes(const Router& model_router);
    /* Quiet leases (not a use of the model, so a scrape or a probe does not hold off an idle TTL)
     * on every Open entry, and with `include_draining_jobs` on Closing ones too, for the
     * fleet-wide routes. */
    std::vector<std::pair<Entry*, std::shared_ptr<void>>> hold_open(bool include_draining_jobs = false);

    TransportOptions      topts_;
    int64_t               keepalive_ms_ = 0;
    Router                router_;
    HttpTransport         transport_;
    std::atomic<bool>     stopping_{false};
    std::function<void(const std::string&)>        demand_;
    std::function<void(const std::string&, const std::string&)> caps_learnt_;
    std::function<bool(const HttpRequest&)>        operator_rule_;
    std::function<std::string(const std::string&)> describe_;
    std::function<std::string()>                   fleet_metrics_;
    std::function<std::shared_ptr<Server>(const std::string&)> counter_;

    mutable std::mutex      mu_;
    /* Finished jobs, oldest first; their own lock, since one is answered without a model. */
    std::mutex              jobs_mu_;
    void invalidate_sessions_cache(const std::string& name);
    /* A model's last /sessions answer and when it was read, keyed by (model, privileged) so
     * privileged local/keyed listings never leak into unprivileged remote responses. Times are
     * rad_mono_ns. */
    static constexpr uint64_t kSessionsKeepNs = 5ull * 1000 * 1000 * 1000;
    std::mutex sessions_mu_;
    std::map<std::pair<std::string, bool>, std::pair<uint64_t, std::string>> sessions_read_;
    std::vector<KeptJob>    jobs_;
    std::condition_variable changed_;
    std::vector<std::unique_ptr<Entry>> entries_;
};

/* The top-level string member `key` of the JSON object `body`: true with its raw (still escaped)
 * text in [*begin, *end) of `body`, false when absent or not a string. Reads only as far as the
 * key, skipping nested values, so a body of hundreds of MB costs no parse. */
bool json_top_string(const std::string& body, const char* key, size_t* begin, size_t* end);
/* The same for any value: its raw text, e.g. `true` or `{...}`. */
bool json_top_value(const std::string& body, const char* key, size_t* begin, size_t* end);

/* Prometheus text from several sources as one exposition: each family's HELP and TYPE once, its
 * samples together. */
std::string merge_metrics(const std::vector<std::string>& texts);

}  /* namespace server */
}  /* namespace rad */
