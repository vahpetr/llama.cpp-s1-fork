/* core/server/server.h -- the OpenAI-compatible server (spec §14).
 *
 * Threading (spec §1): HTTP threads feed a request queue and one scheduler thread runs the steps.
 * This object owns the HTTP thread pool and the admission queue, never the step loop. Output
 * returns per request through a Sink (sink.h) that `Request::sink` points at.
 *
 * Backpressure is admission control, not buffering: a full queue answers 429 with Retry-After.
 * Accepting everything would turn a load spike into a later out-of-memory kill of every in-flight
 * request instead of refusing the marginal ones.
 *
 * Cancellation is the normal case for agent clients. A dropped connection, seen on the streaming
 * path as a failed write or a closed socket, becomes IScheduler::cancel, which frees the request's
 * KV blocks immediately.
 */
#pragma once
#include "mem/parcel.h"

#include <functional>
#include "cvec.h"
#include "http.h"
#include "iface.h"
#include "adapters/laya.h"
#include "adapters/readout.h"
#include "adapters/mica.h"
#include "adapters/decider.h"
#include "adapters/d1set.h"
#include "liveview.h"
#include "metrics.h"
#include "oai.h"
#include "documents.h"
#include "sink.h"

#include <atomic>
#include <condition_variable>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace rad {
namespace server {

/* A speech response's pieces (audio_gen.cpp): a long input cut where the model asks, each piece
 * its own generation, one after the other. */
struct SpeechPlan;
/* A clip to use as a request's reference without decoding a file: samples mono at the model's
 * reference rate, and what they say. */
struct SpeechRef {
    std::vector<float> samples;
    std::string        text;
    bool               from_library = false;
};

struct Deps {
    IScheduler*       sched   = nullptr;   /* required */
    /* Counts the jobs running with no open request (a video, an async shape), which the holder of
     * this model's memory must see: they would otherwise look like an idle model. May be null. */
    std::atomic<int64_t>* background = nullptr;
    /* The listener this server sits behind, which keeps finished jobs past the server's end. May
     * be null: a server that owns its socket lives as long as the process. */
    class Front*      front   = nullptr;
    ITokenizer*       tok     = nullptr;   /* required */
    IChatTemplate*    chat    = nullptr;   /* absent -> /v1/chat/completions is 501 */
    IGrammarCompiler* grammar = nullptr;   /* absent -> response_format is 501 */
    IEmbedder*        embed   = nullptr;   /* absent -> /v1/embeddings is 501 */
    IMultimodal*      mm      = nullptr;   /* absent -> image and audio parts are 501 */
    IImageGen*        images  = nullptr;   /* absent -> the images endpoints are 501 */
    IAudioGen*        audio   = nullptr;   /* absent -> /v1/audio/speech is 501 */
    IVideoGen*        videos  = nullptr;   /* absent -> /v1/videos is 501 */
    IShapeGen*        shapes  = nullptr;   /* absent -> /generate is 501 */
    IImageFilter*     filter  = nullptr;   /* an upscaler: /v1/images/edits filters the picture */
    IRestorationGen*  restoration = nullptr;   /* a restoration model's clips: /v1/videos upscales them */
    const SpeechFormat* speech = nullptr;  /* absent -> /v1/audio/transcriptions is 501 */
    /* How the architecture plugin cuts a transcript into the words its alignment heads time
     * (rad_arch_align_words). Absent: every whitespace-separated piece is a word. */
    std::function<int(const std::string&, const std::string&)> align_rule;

    /* Engine-side state the server cannot see (per-card VRAM, the expert plane), as a snapshot
     * function since the server holds no device handle. The same function feeds the live view
     * (liveview.h), so the terminal and the web page agree. Absent, the dashboard shows only the
     * scheduler's metrics and omits the cards. */
    LiveView::Source  live;

    /* How long the device has been stuck, in ms (dev_stuck_ms): a hung queue or a faulted one.
     * Past a minute (kStuckMs, admin.cpp) /health answers 503, so a supervisor can restart a server
     * whose every request would fail. Absent, the device never counts as stuck. */
    std::function<int64_t()> stuck_ms;

    /* On-demand prefix-cache dump (`POST /admin/prefix-cache/save`). Always saves to the
     * operator-configured `--prefix-cache-save` path (`path` must be empty; client-supplied paths
     * are refused). Returns RAD_OK on success (filling `out`), RAD_E_UNSUPPORTED without a host
     * prefix tier or `.rad` container, RAD_E_INVAL when `--prefix-cache-save` is not set or a
     * non-empty `path` is supplied, or RAD_E_IO on write failure (reason in `why`). */
    struct PrefixCacheSaveResult {
        std::string path;
        int64_t     entries   = 0;
        int64_t     tokens    = 0;
        int64_t     snapshots = 0;
        int64_t     sessions  = 0;
        int64_t     bytes     = 0;
    };
    std::function<int(const std::string& path, PrefixCacheSaveResult* out, std::string* why)>
        save_prefix_cache;

    /* The control vector (core/cvec.h), as the server sees it: whether the engine found one for
     * this container, the runtime default for requests that name no choice, and the switch the
     * admin endpoint flips. Absent (the function members null) means the feature does not exist on
     * this deployment: a request that asks for it is refused by name, and the dashboard shows no
     * control. Nothing here reloads the model. */
    struct ControlVectorSwitch {
        std::function<bool()>        available;
        std::function<bool()>        get_default;
        std::function<void(bool)>    set_default;
        std::function<bool()>        is_add;
        std::function<std::string()> json;
        /* --control-vector-slots (core/cvec.h, CvecSlots); all null without it, and the single
         * vector above is the whole feature. With it a request's `control_vector` may name a
         * slot, `acquire` claims the one a request runs with, and the rest serve
         * /admin/control-vectors. Their results are CvecSlots' (RAD_E_*), the error text in the
         * last argument. */
        std::function<int(const std::string&, CvecSlots::Lease*, std::string*)> acquire;
        /* Turns the runtime default on if the `default` slot is ready (CvecSlots). */
        std::function<int(std::string*)> enable_default;
        std::function<std::string()> list;
        std::function<int(const std::string&, std::vector<uint8_t>, const CvecTune&,
                          std::string*)> upload;
        std::function<int(const std::string&, const std::string&, const CvecTune&,
                          std::string*)> upload_path;
        std::function<int(const std::string&, const CvecTune&, std::string*)> retune;
        std::function<int(const std::string&, std::string*)> remove;
    };
    ControlVectorSwitch control_vector;

    /* Disaggregated prefill (docs/DISAGG.md), as the server sees its engine's part in it. A
     * decode end names the model that computes its prompts and says what it wants brought for a
     * prompt (`range`: the blocks of [from, to), false for "not this one"); a prefill end hands
     * out parcels (`take`); `layout` is what a parcel must be to be this engine's blocks, which
     * the decode end passes to the prefill end's `take` so a mismatch is refused before anything
     * is computed. All null or empty on a model that takes no part. */
    struct Handoff {
        std::string prefill_model;
        std::function<bool(const std::vector<int32_t>& prompt, int64_t* from, int64_t* to)> range;
        std::function<ParcelLayout()> layout;
        std::function<std::shared_ptr<KVParcel>(int64_t from, int64_t to,
                                                const ParcelLayout& want)> take;
        /* Optional prefill-side prefix-cache hit probe (tokens matched) used by DP prefill pool
         * routing to send multi-turn follow-ups to the replica that already caches the prefix. */
        std::function<int64_t(const std::vector<int32_t>& prompt)> probe_prefix;
        /* For /metrics, either end. */
        std::function<HandoffCounters()> stats;
    };
    Handoff handoff;
};

struct ServerOptions {
    std::string model_id = "radiance";
    /* An embedding model (rad_declare_pooled) generates nothing: /v1/chat/completions and
     * /v1/completions answer 501 naming /v1/embeddings. */
    bool        embedding_model = false;
    /* An image generator (rad_declare_generator) generates no text: the text endpoints answer
     * 501 naming /v1/images/generations and /v1/images/edits. */
    bool        image_model = false;
    /* An audio generator (rad_declare_audio_generator) generates no text either: the text
     * endpoints answer 501 naming /v1/audio/speech. */
    bool        audio_model = false;
    /* --voice-dir: the voice library of a model that clones a voice (audio_gen.cpp). Empty: none. */
    std::string voice_dir;
    /* --aligner: the fleet model asked for word times (audio_gen.cpp). Empty: none. */
    std::string aligner;
    /* A video generator (rad_declare_video_generator) generates no text either: the text
     * endpoints answer 501 naming /v1/videos. */
    bool        video_model = false;
    /* How long a finished video's file is kept for /v1/videos/{id}/content, in seconds, and how
     * many finished videos are kept at most (the oldest go first). */
    int64_t     video_ttl_s = 3600;
    int64_t     max_videos = 32;
    /* A shape generator (rad_declare_shape_generator) generates no text either: the text
     * endpoints answer 501 naming /generate. A shape made through /send is kept for /status for
     * as long as a video, as many at most. */
    bool        shape_model = false;
    bool        filter_model = false;
    /* The decision protocol from the container's `decision.type`: "d1" serves /v1/systemone
     * (systemone.h), "clef" serves it through the head on the card (clef.h), "laya" through the
     * Laya plugin's option logits (laya.h), "mica" through Mica's label logits (mica.h),
     * "readout" through a readout plugin's 255 values (readout.h), "hsdecide" through
     * hs-decide-1-flash's one prompt read at each colon (hsdecide.h); empty answers it 501. Never
     * inferred from a name. */
    std::string decision_type;
    /* clef: the head's learned scalars from the container header (decision.clef.*, written by
     * rad-convert from joint_head.safetensors), and whether the header carried them. */
    double      clef_prior_logit_scale = 0.0, clef_joint_logit_scale = 0.0, clef_residual_gate = 0.0;
    bool        clef_scalars = false;
    /* laya: the sequence lengths, special tokens and fitted temperatures from the container
     * header (decision.laya.*, written by rad-convert). */
    LayaSettings laya;
    /* mica: the calibration from the container header (decision.mica.*). */
    MicaSettings mica;
    /* readout: the template, temperature and answer codes from the container header
     * (decision.readout.*, written by rad-convert from decision_config.json). */
    ReadoutSettings readout;
    /* decider (roudone Decider-4B): the pointer head's biases and temperature (decision.decider.*). */
    DeciderSettings decider;
    /* d1set (LiquidAI d1-2B): its prompt settings and calibration (decision.d1set.*). */
    D1SetSettings d1set;
    /* hsdecide: the release's request limit, from the container header
     * (decision.hsdecide.max_request_tokens, written by rad-convert from decision.json). */
    int64_t     hsdecide_max_request_tokens = 131072;
    /* The most words one request may hand the plugin (Program::plugin_words). */
    int64_t     plugin_words = 0;
    /* What --model named, reported as the model entry's `root` as vLLM reports its loaded path
     * (the served name says nothing about the file behind it). Empty omits the field. */
    std::string model_path;
    std::string host = "0.0.0.0";
    int         port = 8000;
    int         n_threads = 0;

    /* Requests that may be admitted and unfinished at once; beyond it, 429. Defaults to 8 x
     * max_seqs: enough for a full batch plus a prefill queue, while bounding the memory waiting
     * requests hold. */
    int64_t     queue_depth = 0;
    int64_t     max_seqs = 256;
    int         retry_after_s = 1;

    int64_t     max_ctx = 0;
    /* The KV cache's settings, for /metrics (vllm:cache_config_info): its dtype (empty: no such
     * line, as for a generator), the paged groups' block size, and the prefix cache. */
    std::string kv_cache_dtype;
    int64_t     kv_block_size = 0;
    bool        prefix_cache = false;
    int64_t     prefix_cache_mib = 0;
    int64_t     default_max_tokens = 0;     /* 0: what the context leaves (OaiLimits) */
    int64_t     max_tokens_cap = 0;         /* 0: none */
    int         max_n = 8;
    int64_t     max_stops = 64;
    int64_t     max_stop_bytes = 4096;

    bool        supports_logprobs = false;
    /* Deployment default for `reasoning_effort`; empty for the template's own. See
     * OaiLimits::default_reasoning_effort. */
    std::string default_reasoning_effort;
    /* Deployment default for `thinking_token_budget`, -1 for none. See
     * OaiLimits::default_thinking_budget. */
    int64_t     default_thinking_budget = -1;
    /* Per-effective-effort minimum and maximum reasoning body tokens. */
    std::map<std::string, ThinkingTokenRange> reasoning_effort_budgets;
    /* Sampling for a request that sends no sampler fields; only the sampler knobs are read. See
     * OaiLimits::default_sampling. */
    SamplingParams default_sampling;
    bool        default_dry_breakers_set = false;
    /* The deployment's chat template variables and reply format. See OaiLimits. */
    std::map<std::string, std::string> default_template_kwargs;
    /* --reasoning-effort-map. See OaiLimits::reasoning_effort_map. */
    std::map<std::string, std::string> reasoning_effort_map;
    std::string reasoning_format = "auto";
    bool        allow_image = false;
    bool        allow_video = false;
    bool        allow_audio = false;
    /* --documents and its settings: files in a chat message (documents.h). */
    DocOptions  docs;

    /* What /server_info and /version report about the engine. `engine_info` is a JSON object as
     * text, spliced in verbatim under "engine": the server knows nothing of the device layer,
     * container or placement plan, and an opaque blob need not grow with every new engine fact. */
    std::string version = RAD_VERSION;
    std::string engine_info;
    /* The declared compute graph as JSON, for the Model view. A provider called per request, not
     * a string rendered once: the dump includes `OpInfo::issued`, which a pre-first-step snapshot
     * would report as false for every op, hiding dead declarations.
     *
     * Regenerating reads the Program on the HTTP thread while the step path writes that field;
     * both sides go through std::atomic_ref (Ctx::flush_issued, rad_graph.cpp), so the pairing is
     * a relaxed exchange rather than a data race. Registry::select is called with record = false
     * and mutates nothing else. */
    std::function<std::string()> graph_json;
    /* The startup report as JSON (core/diag/diag.h): options in force, the machine as it is now
     * (the provider may reuse a reading for a second), and what on it costs speed. Without an API
     * key, loopback clients only (Server::handle_diagnostics). A provider because link speed and
     * clock only mean something under load: queried during a long prefill, it tells a link parked
     * below its maximum from one at rest. */
    std::function<std::string()> diagnostics_json;
    /* Runtime LoRA (Engine::lora_acquire): a request's `model` naming a loaded adapter gets that
     * adapter's slot, load uid and a hold on it. Unset with LoRA off, and then any `model` is
     * served by the base. `lora_names` lists the adapters a request may name (not the draining
     * ones). */
    std::function<int(const std::string&, int32_t*, uint64_t*, std::shared_ptr<void>*)> lora_acquire;
    std::function<std::vector<std::string>()>                  lora_names;
    /* POST /v1/load_lora_adapter and /v1/unload_lora_adapter (vLLM's names and bodies). An unload
     * of an adapter requests still use drains it: RAD_OK with *in_flight > 0 (Engine::lora_unload). */
    std::function<int(const std::string&, const std::string&, std::string*)> lora_load;
    std::function<int(const std::string&, std::string*, int*)>              lora_unload;
    /* --control-vector-variant: the name whose requests run with the control vector on, as the
     * server sees it (the front strips `base:` from it as from an adapter's). Empty: no such
     * name. */
    std::string control_vector_variant;
    /* A generator's adapters (Engine::gen_lora_acquire): the images and videos endpoints' `loras`
     * and <lora:...> tags get a slot holding that combination, a hold on it and a note on what was
     * left out; `gen_loras` (name to file) is GET /v1/loras. Unset without adapters. */
    std::function<int(const std::vector<std::pair<std::string, double>>&, int32_t*,
                      std::shared_ptr<void>*, std::string*, std::string*)> gen_lora_acquire;
    std::function<std::map<std::string, std::string>()> gen_loras;
    /* The generator's slots and their rank (--max-loras, --max-lora-rank), stated on its card as
     * max_loras and max_lora_rank. */
    int gen_max_loras = 0, gen_max_lora_rank = 0;
    std::function<int(const std::vector<std::pair<std::string, double>>&, std::string*)> gen_lora_validate;
    /* --lora-merge: the weights hold one combination at a time, so a request with no adapters
     * also goes through gen_lora_acquire (with none) and waits its turn for the base. */
    bool gen_lora_merge = false;
    /* --edit-lora: the adapter every /v1/images/edits request runs with, alone. Empty: none. */
    std::vector<std::pair<std::string, double>> gen_edit_loras;

    std::string api_key;
    /* Extra Host authorities the keyless "loopback only" guards accept (--allow-host): names an
     * operator reaches the box by that the loopback IP check cannot know. Case-insensitive. */
    std::vector<std::string> local_hosts;
    /* Config::keyless_remote_access: local_operator drops its loopback socket and Host legs. */
    bool        keyless_remote_access = false;
    /* --trusted-proxy: CIDRs whose sockets may name the client behind them via X-Forwarded-For.
     * Attribution for the log; no guard reads it. See TransportOptions::trusted_proxies. */
    std::vector<std::string> trusted_proxies;
    bool        cors = true;

    /* The transport's timeouts and body bound. See TransportOptions. */
    int         read_timeout_s = 30;
    int         write_timeout_s = 600;
    int         keep_alive_timeout_s = 5;
    size_t      max_body_bytes = 512ull << 20;
    /* The sum of in-flight request bodies across connections; 0 takes the transport's default
     * (eight bodies at the per-request cap). See TransportOptions. */
    size_t      max_inflight_body_bytes = 0;
};

/* The dashboard's page: fixed markup that asks this origin for everything it shows, so it needs no
 * model. A process serving several models answers `/` with it directly (Front). */
HttpResponse dashboard_page();

class Server {
public:
    Server(const Deps& d, const ServerOptions& o);
    /* Stop the scheduler before destroying the Server: `Request::sink` is a raw pointer into
     * storage this object owns, and an unfinished request still writes into it. The destructor
     * waits a bounded time for cancelled requests, then leaks the rest rather than free memory a
     * running step may touch. */
    ~Server();

    /* Every endpoint. Tests drive this directly: same handlers, no socket. */
    const Router& router() const { return router_; }
    /* What this server was built on, for the one call a model's server makes of another's: a
     * decode end's prompt on its prefill end (handoff_prefill). */
    const Deps& deps() const { return deps_; }

    int  run();            /* binds, serves, blocks. RAD_OK or negative. */

    /* Renders the deployment's template defaults once at startup, since a default the template
     * refuses would 400 every request relying on it. A one-message chat is parsed as a request
     * would be: with no defaults, then with --chat-template-kwargs, then also --reasoning-effort.
     * A failure at the first stage is not about the defaults and is not reported. `kwargs_why` /
     * `effort_why` stay empty or hold the template's refusal at that stage. */
    void check_template_defaults(std::string* kwargs_why, std::string* effort_why) const;
    /* Checks the deployment's thinking_token_budget with a one-message chat, as a request would
     * send it. Empty when the model's reasoning block can take one; otherwise the 400 message a
     * request naming the budget would get. */
    std::string check_thinking_budget() const;
    /* The reasoning efforts the chat template takes, found by parsing a one-message chat with each
     * known word (low, medium, high, xhigh, max), with no deployment defaults. If the template
     * also takes a nonsense word it takes any word, and the result is empty. Used to refuse words
     * outside the set and for /server_info; called once, before run(). Also settles how "none"
     * and "minimal" reach this template (probe_off_efforts). */
    std::vector<std::string> probe_reasoning_efforts();
    /* The effort the template applies to a request that names none, found by the probe above as
     * the one whose render is the same; "" when none matches or the probe found no set. */
    const std::string& template_default_effort() const { return template_default_effort_; }
    /* Which of "none" and "minimal" the probe above found the template takes as levels of its
     * own (OaiLimits::template_off_efforts); empty when they turn thinking off. */
    const std::vector<std::string>& template_off_efforts() const {
        return lim_.template_off_efforts;
    }
    /* And what enable_thinking = false does on it (OaiLimits::off_switch). */
    const OffSwitch& off_switch() const { return lim_.off_switch; }
    /* Renders each --reasoning-effort-map target as a request's effort. Empty when the template
     * takes all of them; otherwise the first refusal, naming the target. */
    std::string check_reasoning_effort_map() const;
    /* The identity the keyless "loopback only" guards accept: loopback socket, no foreign
     * Origin, and a Host that names this box (server::local_operator, http.cpp). */
    bool local_operator(const HttpRequest& req) const;
    void stop();
    /* stop() without the transport: for a server behind a Front (front.h), which owns the socket.
     * Ends video and shape jobs and drains finished generations. */
    void retire();
    /* Ends every stream and long poll in flight (they see the server stopping) while `on`; off
     * again, the server takes requests as before. For a model being parked (Engine::park), whose
     * server lives on. Video and shape jobs are left alone. */
    void end_streams(bool on) { stopping_.store(on); }
    int  port() const { return transport_.port(); }   /* 0 until run() is accepting */

    int64_t  in_flight() const { return in_flight_.load(std::memory_order_relaxed); }
    /* Whether this server holds the video or shape job `id`, for the front asking without a
     * model: a server that does not would refuse the request and log it. */
    bool holds_video(const std::string& id);
    bool holds_shape(const std::string& uid);
    /* What this model does, as /server_info reports it, in JSON. */
    std::string capabilities_json() const;
    /* The admission ceiling as resolved: ServerOptions::queue_depth, or 8 x max_seqs for 0. */
    int64_t  queue_cap() const { return queue_depth_; }

    /* Records how long bringup took, called by Engine::serve just before it starts listening
     * (the same moment the startup watch ends). `begin_ns` is rad_mono_ns from the top of
     * Engine::start(); 0 leaves the figure unset. run() blocks serving forever, so the value is
     * handed in rather than taken inside it. */
    void note_ready(uint64_t begin_ns);

private:
    std::string template_default_effort_;
    struct Generation;
    struct TranscriptionJob;   /* speech.cpp */
    struct RealtimeSession;    /* realtime.cpp */
    struct SpeechSession;      /* speech_stream.cpp */
    struct VideoJob;           /* videos.cpp */
    struct ShapeJob;           /* shapes.cpp */
    struct StreamState;

    static UsageOut usage_of(const OaiRequest& r, const std::vector<Generation>& gens);
    static TimingsOut timings_of(const Sink* const* sinks, size_t n, int64_t received_ns);
    static TimingsOut timings_of(const std::vector<Generation>& gens, int64_t received_ns);

    void register_routes();

    /* ------------------------------------------------------------------ server.cpp */
    HttpResponse handle_chat(const HttpRequest& req);
    HttpResponse handle_completion(const HttpRequest& req);
    HttpResponse handle_messages(const HttpRequest& req);
    HttpResponse handle_responses(const HttpRequest& req);
    HttpResponse handle_native_completion(const HttpRequest& req);
    HttpResponse handle_infill(const HttpRequest& req);
    HttpResponse handle_embeddings(const HttpRequest& req);
    HttpResponse handle_rerank(const HttpRequest& req);
    HttpResponse handle_classify(const HttpRequest& req);
    /* What a pooled row answers: an embedding, a rerank score, or a classifier's label logits. */
    enum class Pooled { Embed, Rerank, Classify };
    HttpResponse serve_pooled(const HttpRequest& req, Pooled kind);
    HttpResponse handle_systemone(const HttpRequest& req);
    HttpResponse handle_clef(const HttpRequest& req);
    HttpResponse handle_laya(const HttpRequest& req);
    HttpResponse handle_readout(const HttpRequest& req);
    HttpResponse handle_decider(const HttpRequest& req);
    HttpResponse handle_d1set(const HttpRequest& req);
    HttpResponse handle_mica(const HttpRequest& req);
    HttpResponse handle_hsdecide(const HttpRequest& req);
    std::optional<HttpResponse> run_scoring_requests(
        const HttpRequest& req, std::vector<Request>& rqs, const std::vector<std::string>& names,
        bool two_stage, const std::function<void(const std::vector<Generation>&)>& extract = nullptr);
    std::optional<HttpResponse> score_prompts(
        const HttpRequest& req, const char* label, const std::vector<std::vector<int32_t>>& prompts,
        const std::vector<std::vector<int32_t>>& candidates, const std::vector<std::string>& names,
        int32_t trunk, const std::shared_ptr<mm::PromptMedia>& media, int64_t input_tokens,
        std::vector<std::vector<float>>* logits);
    HttpResponse handle_apply_template(const HttpRequest& req);
    using ToChat = int (*)(const json& body, const OaiLimits& lim, json* chat,
                           std::string* extra, ApiError* err);
    HttpResponse count_tokens(const HttpRequest& req, ToChat to_chat, ApiShape shape,
                              const char* object);
    /* OpenAI's /v1/audio/transcriptions, from the model's own RadAudioFormat (speech.cpp). */
    HttpResponse handle_transcription(const HttpRequest& req);
    /* Where each word of a known transcript is spoken, from an aligner's RadAudioFormat
     * (speech_align.cpp). */
    HttpResponse handle_align(const HttpRequest& req);
    /* OpenAI's realtime transcription session over a WebSocket at /v1/realtime: audio streamed
     * in, the transcript streamed out while it is spoken (realtime.cpp). */
    void handle_realtime(const HttpRequest& req, WsConn& ws);
    /* The session's thread: realtime_loop, an exception turned into an error event and a close,
     * and the pass in flight cancelled however the loop ends. The loop returns true when the
     * server ended the session, false when the peer left. */
    void realtime_run(RealtimeSession& s, WsConn& ws);
    bool realtime_loop(RealtimeSession& s, WsConn& ws);
    HttpResponse handle_models(const HttpRequest& req);
    HttpResponse handle_validate_loras(const HttpRequest& req);
    HttpResponse handle_loras(const HttpRequest& req);
    HttpResponse handle_metrics(const HttpRequest& req);
    std::optional<HttpResponse> refuse_text(const std::string& peer,
                                            ApiShape shape = ApiShape::OpenAI);
    /* A parsed generation request, in any API's shape: admitted, run, answered in `r.shape`.
     * `parsed_body`, when non-null, is the already-parsed original request JSON object so
     * optional vision-cache scoping does not re-parse `req.body`. */
    HttpResponse serve(const HttpRequest& req, OaiRequest& r, const json* parsed_body = nullptr);
    json native_result(const OaiRequest& r, const Generation& g, const std::string& content);

    /* ------------------------------------------------------------------ images.cpp */
    HttpResponse handle_images(const HttpRequest& req, bool edit);
    HttpResponse handle_filter(const HttpRequest& req, bool edit);
    HttpResponse handle_mask(const HttpRequest& req);

    /* ------------------------------------------------------------------ audio_gen.cpp */
    HttpResponse handle_speech(const HttpRequest& req);
    /* An audio model's capabilities. */
    void audio_caps(json& caps) const;
    /* GET /v1/audio/voices: the voice library's names and the model's own. */
    HttpResponse handle_voices(const HttpRequest& req);
    /* The library's clip a request's `voice` names, for a model that clones a voice and a request
     * without references of its own; empty when it names none. */
    std::string library_voice(const json& body) const;
    /* The audio a speech request describes, `text` its input, as the generator's request; -1 with
     * `err` naming the field. Shared by the route and the realtime session. `held`, for a request
     * without references of its own: up to `n_held` pre-decoded clips to use as its references. */
    int speech_request(const json& body, const std::string& text,
                       std::unique_ptr<gen::AudioRequest>* out, ApiError* err,
                       const SpeechRef* held = nullptr, size_t n_held = 1);
    /* Decode the request's references (or library voice) once for reuse across pieces/sentences. */
    int speech_load_refs(const json& body, std::vector<SpeechRef>* out, ApiError* err) const;
    /* The plan's next piece submitted, its ticket at *t: 1, 0 when none is left, or the
     * generator's refusal (< 0, with *why). */
    int speech_next(SpeechPlan& p, std::shared_ptr<gen::AudioTicket>* t, std::string* why);
    /* timestamp_granularities: the words of piece `piece` (whose samples the plan holds), timed
     * by the fleet's aligner and placed in the whole response, appended to *out. */
    int speech_words(SpeechPlan& p, size_t piece, int64_t rate, int64_t channels,
                     const std::function<bool()>& closed, json* out, std::string* why);
    HttpResponse stream_speech(std::shared_ptr<SpeechPlan> plan,
                               std::shared_ptr<gen::AudioTicket> ticket, const AudioGenInfo& info,
                               uint64_t seed, bool sse, bool wav);

    /* ------------------------------------------------------------------ videos.cpp
     * OpenAI's video jobs: created by POST, made in the background, polled and downloaded. */
    HttpResponse handle_video_create(const HttpRequest& req);
    HttpResponse handle_video_list(const HttpRequest& req);
    HttpResponse handle_video_get(const HttpRequest& req);
    HttpResponse handle_video_delete(const HttpRequest& req);
    HttpResponse handle_video_content(const HttpRequest& req);
    /* A job's thread: the ticket's events into progress and an MP4 file. */
    void video_work(std::shared_ptr<VideoJob> j);
    HttpResponse handle_restoration_video(const HttpRequest& req);
    void restoration_video_work(std::shared_ptr<VideoJob> j, int fps_num, int fps_den,
                                std::shared_ptr<mm::AacTrack> audio);
    /* Drops expired and surplus finished jobs; under videos_m_. Returns retired threads to join
     * after releasing videos_m_. */
    std::vector<std::thread> sweep_videos_locked(int64_t now);
    /* Cancels every job and joins its thread; at stop(). */
    void stop_videos();
    static json video_json(const VideoJob& j);
    /* A finished or running job's file: *res, or false with *err. */
    static bool video_content(const VideoJob& j, const HttpRequest& req, HttpResponse* res, ApiError* err);
    static HttpResponse video_deleted(const std::string& id);

    /* ------------------------------------------------------------------ speech_stream.cpp */
    /* vLLM-Omni's realtime speech session over a WebSocket at /v1/audio/speech/stream: text
     * streamed in, each sentence's audio streamed out as soon as the sentence is complete. */
    void handle_speech_stream(const HttpRequest& req, WsConn& ws);
    void speech_stream_run(SpeechSession& s, WsConn& ws);
    bool speech_stream_loop(SpeechSession& s, WsConn& ws);

    /* ------------------------------------------------------------------ admin.cpp
     * vLLM's non-generation surface, answered on the HTTP thread without the step path, the
     * admission queue or a Sink. */
    HttpResponse handle_health(const HttpRequest& req);
    HttpResponse handle_ping(const HttpRequest& req);
    HttpResponse handle_version(const HttpRequest& req);
    HttpResponse handle_props(const HttpRequest& req);
    HttpResponse handle_load(const HttpRequest& req);
    HttpResponse handle_tokenize(const HttpRequest& req);
    HttpResponse handle_detokenize(const HttpRequest& req);
    HttpResponse handle_tokenizer_info(const HttpRequest& req);
    HttpResponse handle_server_info(const HttpRequest& req);
    HttpResponse handle_diagnostics(const HttpRequest& req);
    HttpResponse handle_lora_admin(const HttpRequest& req, bool load);
    /* What this deployment can do (chat, tools, reasoning, grammar, media, logprobs, reasoning
     * efforts), shared by /server_info's `capabilities` and the model entry so they agree. */
    json capabilities() const;
    /* ------------------------------------------------------------------ shapes.cpp
     * Hunyuan3D-2's own API: a shape from a picture, made at once (/generate) or in the
     * background (/send) and collected (/status/{uid}). */
    HttpResponse handle_shape_generate(const HttpRequest& req);
    HttpResponse handle_shape_send(const HttpRequest& req);
    HttpResponse handle_shape_status(const HttpRequest& req);
    void shape_work(std::shared_ptr<ShapeJob> j);
    std::vector<std::thread> sweep_shapes_locked(int64_t now);
    static json shape_status(const ShapeJob& j);
    void stop_shapes();
    static void shape_caps(json& caps, const IShapeGen* gen);

    /* A video model's capabilities (videos.cpp). */
    static void video_caps(json& caps, const IVideoGen* gen);
    /* `kind`_recommended_steps and _guidance, from what the plugin stated. */
    static void recommended_caps(json& caps, const char* kind, const Program::GenRecommended& r);
    HttpResponse handle_reset_prefix_cache(const HttpRequest& req);
    HttpResponse handle_max_in_flight(const HttpRequest& req);
    HttpResponse handle_prefix_cache_save(const HttpRequest& req);

    /* ------------------------------------------------------------------ dashboard.cpp */
    HttpResponse handle_dashboard(const HttpRequest& req);
    HttpResponse handle_stats(const HttpRequest& req);
    HttpResponse handle_graph(const HttpRequest& req);
    HttpResponse handle_sessions(const HttpRequest& req);
    /* The control vector's runtime switch (dashboard.cpp): GET reports the state, POST
     * {"enabled": bool} sets the default for requests that name no choice. Guarded by the API key
     * like every other route but the health probes and the page; without a key, POST answers
     * loopback clients only. */
    HttpResponse handle_control_vector(const HttpRequest& req);
    /* The control-vector slots (dashboard.cpp), guarded as the switch above: GET and POST
     * /admin/control-vectors list and upload, POST and DELETE /admin/control-vectors/:name
     * re-tune and delete. A change to a slot a request holds is a 409. */
    HttpResponse handle_control_vectors(const HttpRequest& req);
    HttpResponse handle_session_release(const HttpRequest& req);

    HttpResponse error_response(const ApiError& e, const std::string& peer,
                                ApiShape shape = ApiShape::OpenAI);
    /* The 499 answer for a request whose client hung up, counted in the HTTP metrics. */
    HttpResponse client_closed();
    /* Request log: one info line at admission and one from record() at the end (who asked what,
     * how long, how it ended). The debug level adds the opening of the last user message. */
    void log_admitted(const OaiRequest& r) const;

    /* Disaggregated prefill, the decode end (docs/DISAGG.md): prompt `p` of `r` up to its handoff
     * point is computed by the prefill model while this thread waits, and comes back as a parcel
     * for Request::parcel_in. Null when the prompt is not handed over (too short, media, no room
     * in the prefill end's pool, the prefill model not there) or the prefill failed: the prompt is
     * then computed here, as without the feature. `gone` is the request's HttpRequest::closed,
     * polled while this thread waits: a client that left cancels the prefill, as it cancels a
     * prompt computed here. */
    std::shared_ptr<KVParcel> handoff_prefill(const OaiRequest& r, size_t p,
                                              const std::function<bool()>* gone);
    int64_t handoff_inflight() const { return handoff_inflight_.load(std::memory_order_acquire); }
    std::atomic<uint64_t> handoff_rr_{0};
    std::atomic<int64_t>  handoff_inflight_{0};
    std::mutex            handoff_pick_mu_;

    /* Admission: reserves `n` places in the queue, or returns the 429 to answer when it is full.
     * More places than the queue has can never be admitted, so that is a 400 under `field` (the
     * request field that multiplied them) naming the bound, not a 429 retried forever. Sweeps the
     * graveyard first. */
    std::optional<HttpResponse> admit(int64_t n, const std::string& peer,
                                      ApiShape shape = ApiShape::OpenAI, const char* field = "n");
    void  release(int64_t n);
    /* RAII guard for admitted queue places; call release() to hand ownership off to a streaming
     * response or background worker. */
    struct AdmissionGuard {
        Server* s = nullptr;
        int64_t n = 1;
        explicit AdmissionGuard(Server* srv, int64_t places = 1) : s(srv), n(places) {}
        ~AdmissionGuard() { if (s) s->release(n); }
        AdmissionGuard(const AdmissionGuard&) = delete;
        AdmissionGuard& operator=(const AdmissionGuard&) = delete;
        void release() { s = nullptr; }
    };
    void  sweep_abandoned();
    /* Wait, bounded, for the scheduler to finish everything it was told to cancel. */
    void  drain_graveyard(int timeout_ms);

    /* Turn a parsed request into `n_choices` submitted engine requests. */
    int   submit_all(const OaiRequest& r, std::vector<Generation>* gens, ApiError* err,
                     const HttpRequest* http = nullptr, const json* parsed_body = nullptr);
    void  cancel_all(std::vector<Generation>& gens, bool count_disconnect);
    /* While `gens` run: once the client has left (499) or the server is stopping, every
     * generation is cancelled and retired, `n` queue places are released, and the answer is
     * returned. Nothing otherwise. A generation request (`r`) is recorded as an abort, as a
     * dropped stream is. */
    std::optional<HttpResponse> abandoned(const HttpRequest& req, std::vector<Generation>& gens,
                                          int64_t n, ApiShape shape = ApiShape::OpenAI,
                                          const OaiRequest* r = nullptr);
    void  retire(std::vector<Generation>& gens);

    /* Drain sinks into decoded text. Returns true if anything new arrived. */
    bool  pump(std::vector<Generation>& gens, const OaiRequest& r);
    bool  all_done(const std::vector<Generation>& gens) const;

    HttpResponse blocking_completion(const HttpRequest& req, OaiRequest& r,
                                     const json* parsed_body = nullptr);
    HttpResponse streaming_completion(const HttpRequest& req, OaiRequest& r,
                                      const json* parsed_body = nullptr);

    /* `quiet` says the request's line at the debug level: one of the many small passes a
     * realtime session makes, which its own lines account for. */
    void  record(const OaiRequest& r, const std::vector<Generation>& gens, Finish overall,
                 bool quiet = false);

    Deps           deps_;
    ServerOptions  opt_;
    OaiLimits      lim_;
    std::unique_ptr<DocReader> docs_;   /* with --documents; odeps_.docs */
    OaiDeps        odeps_;
    Router         router_;
    Metrics        metrics_;
    HttpTransport  transport_;

    // HTTP admission bounds this queue. Only the front waiter tries the GPU adapter slots.
    std::mutex image_adapter_mutex_;
    std::condition_variable image_adapter_turn_;
    std::list<int> image_adapter_waiters_;
    std::atomic<int64_t> in_flight_{0};
    /* Generation jobs (an image, a shape, speech): they do not pass through the scheduler, so
     * its figures say nothing about them. A job ends when its response has been sent. */
    struct JobStats {
        std::atomic<int64_t> running{0}, done{0}, failed{0}, total_ms{0}, last_ms{0};
    } jobs_;
    HttpResponse run_job(const HttpRequest& q, HttpResponse (Server::*fn)(const HttpRequest&));
    HttpResponse handle_image_generate(const HttpRequest& q) { return handle_images(q, false); }
    HttpResponse handle_image_edit(const HttpRequest& q) { return handle_images(q, true); }
    int64_t              queue_depth_ = 0;
    /* hs-decide-1-flash's 255 answer codes (server/hsdecide.h), tokenised once against this
     * container's tokenizer, and what that tokenising returned. */
    std::once_flag         hsdecide_once_;
    std::vector<std::string> hsdecide_codes_;
    int                    hsdecide_codes_rc_ = RAD_OK;
    std::atomic<int64_t> realtime_sessions_{0};
    std::atomic<int64_t> speech_sessions_{0};
    std::atomic<bool>    stopping_{false};
    std::atomic<bool>    stuck_told_{false};   /* the stuck device's E line is out (handle_ping) */
    int64_t              started_at_ = 0;
    /* Seconds from the top of Engine::start() to the moment the server began listening; 0 until
     * note_ready(). */
    int64_t              startup_s_ = 0;

    /* Sinks whose HTTP side is gone but whose engine side may still be mid-step. Held until the
     * scheduler reports the request terminal, because Request::sink is a raw pointer and freeing
     * it under a running step is a use-after-free. */
    std::mutex                          grave_m_;
    std::vector<std::shared_ptr<Sink>>  grave_;

    /* The video jobs, oldest first, and the threads that make them (videos.cpp); deleted jobs
     * wait in `videos_gone_` until their threads are done. */
    std::mutex                              videos_m_;
    std::vector<std::shared_ptr<VideoJob>>  videos_;
    std::vector<std::shared_ptr<VideoJob>>  videos_gone_;
    /* The background shapes (/send), oldest first, and their threads (shapes.cpp). */
    std::mutex                              shapes_m_;
    std::vector<std::shared_ptr<ShapeJob>>  shapes_;
};

}  /* namespace server */
}  /* namespace rad */
