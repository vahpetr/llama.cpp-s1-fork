/* core/server/admin.cpp -- vLLM's and llama-server's non-generation endpoints.
 *
 * /version /ping /load /tokenize /detokenize /get_tokenizer_info /server_info /reset_prefix_cache
 * /props /diagnostics.
 *
 * None of these touch the step path (no admission, no Sink, no cancellation); each is answered on
 * the HTTP thread before it returns, so they are kept out of server.cpp.
 *
 * Deliberately absent, answering 404: vLLM's /pooling and /score,
 * /sleep, /wake_up and /is_sleeping (no sleep mode; weights
 * are placed once, spec §5), /invocations (a SageMaker envelope), stored Responses-API responses
 * (would need a conversation store), and llama-server's /slots and /lora-adapters (a runtime LoRA
 * adapter is chosen per request by `model`; vLLM's load and unload routes are in server.cpp).
 */
#include "server.h"
#include "gen/filter.h"
#include "gen/restoration_driver.h"
#include "mm/media.h"

#include "rad_internal.h"
#include "text/tokenizer.h"

#include "util/json.h"

namespace rad {
namespace server {

namespace {

/* The body /health and /ping share. vLLM answers both, and neither redirects to the other, so a
 * probe never measures a redirect.
 *
 * `queue_cap` is the admission ceiling (`opt_.queue_depth` or max_seqs * 8), fixed while the
 * server runs. It is not called `queue_depth` because `radiance:http_queue_depth` is the occupancy;
 * the occupancy appears here as `in_flight` (and as `server_load` on /load). */
json health_body(const std::string& model, const char* status, int64_t in_flight,
                 int64_t depth) {
    json o;
    o["status"]      = status;
    o["model"]       = model;
    o["in_flight"]   = in_flight;
    o["queue_cap"]   = depth;
    return o;
}

/* Parses a body that must be a JSON object (an empty body is {}, so every field takes its
 * default). Bounded like a generation body (parse_request_object), since /detokenize takes a
 * token array of any length. */
bool parse_object(const std::string& body, const OaiLimits& lim, json* out, ApiError* err) {
    if (body.empty()) {
        *out = json::object();
        return true;
    }
    return parse_request_object(body, lim, out, err) == RAD_OK;
}

bool get_bool_or(const json& b, const char* key, bool def) {
    auto it = b.find(key);
    return it != b.end() && it->is_boolean() ? it->get<bool>() : def;
}

}  /* namespace */

/* ================================================================== /version */
/* vLLM's {"version": "..."}, which compatibility checks read, plus the engine name and kernel ABI
 * version so a client need not fetch the whole /server_info for them. */
HttpResponse Server::handle_version(const HttpRequest&) {
    json o;
    o["version"]     = opt_.version;
    o["engine"]      = "radiance";
    o["abi_version"] = (int)RAD_ABI_VERSION;
    metrics_.observe_http(200);
    return HttpResponse::json_body(200, json_dump(o));
}

/* ================================================================== /load */
/* vLLM's `server_load`: requests admitted and not yet finished, i.e. `in_flight`, which admission
 * control refuses on. `queue_cap` is included so a load balancer can tell how much room is left. */
HttpResponse Server::handle_load(const HttpRequest&) {
    json o;
    o["server_load"] = in_flight_.load(std::memory_order_relaxed);
    o["queue_cap"]   = queue_depth_;
    if (deps_.sched) {
        const SchedMetrics m = deps_.sched->metrics();
        o["running"] = m.running;
        o["waiting"] = m.waiting;
    }
    metrics_.observe_http(200);
    return HttpResponse::json_body(200, json_dump(o));
}

/* ================================================================== /tokenize */
/* vLLM's two request shapes: `prompt` (completion form) and `messages` (chat form, rendered
 * through the template, then tokenised), plus llama-server's `content`.
 *
 * `add_special_tokens` defaults to true for `prompt` and false for `messages`, as in vLLM: a raw
 * prompt needs BOS prepended, while a rendered template already contains the model's opening.
 * `parse_special` is not the caller's choice: each form tokenises exactly as /v1/completions or
 * /v1/chat/completions would, so the count matches what that endpoint sees. */
HttpResponse Server::handle_tokenize(const HttpRequest& req) {
    if (!deps_.tok)
        return error_response(err_not_implemented("the server has no tokenizer attached"),
                              req.peer);

    json b;
    ApiError err;
    if (!parse_object(req.body, lim_, &b, &err)) return error_response(err, req.peer);

    const bool want_strs = get_bool_or(b, "return_token_strs", false);
    std::vector<int32_t> toks;

    auto msgs = b.find("messages");
    auto prom = b.find("prompt");
    auto cont = b.find("content");
    if ((msgs != b.end()) + (prom != b.end()) + (cont != b.end()) > 1)
        return error_response(err_bad("prompt", "send one of `prompt`, `messages` or `content`"),
                              req.peer);

    /* llama-server's shape: `content` is a string, or strings and token ids mixed (as its
     * /completion prompt), with its own flags and defaults (no BOS, control tokens recognised).
     * Answered as `tokens`: ids, or with `with_pieces` {id, piece} objects. */
    if (cont != b.end()) {
        const bool add_special   = get_bool_or(b, "add_special", false);
        const bool parse_special = get_bool_or(b, "parse_special", true);
        const bool with_pieces   = get_bool_or(b, "with_pieces", false);
        auto take = [&](const json& v, bool first) -> bool {
            if (v.is_string()) {
                const std::vector<int32_t> t =
                    deps_.tok->encode(v.get<std::string>(), first && add_special, parse_special);
                toks.insert(toks.end(), t.begin(), t.end());
                return true;
            }
            int32_t id = 0;
            if (!v.is_number_integer() || !token_id(v, &id)) return false;
            toks.push_back(id);
            return true;
        };
        bool ok = true;
        if (cont->is_array()) {
            bool first = true;
            for (const json& v : *cont) { ok = ok && take(v, first); first = false; }
        } else {
            ok = cont->is_string() && take(*cont, true);
        }
        if (!ok)
            return error_response(err_bad("content", "must be a string, or an array of strings "
                                                     "and token ids"), req.peer);
        json arr = json::array();
        for (int32_t t : toks) {
            if (!with_pieces) { arr.push_back(t); continue; }
            const std::string piece = deps_.tok->token_bytes(t);
            json e;
            e["id"] = t;
            /* A piece that is not whole UTF-8 goes as its bytes, 0-255, as llama-server sends it. */
            if (utf8_valid_prefix(piece) == piece.size()) e["piece"] = piece;
            else e["piece"] = std::vector<int>((const unsigned char*)piece.data(),
                                               (const unsigned char*)piece.data() + piece.size());
            arr.push_back(std::move(e));
        }
        json o;
        o["tokens"]        = std::move(arr);
        o["count"]         = (int64_t)toks.size();
        o["max_model_len"] = opt_.max_ctx;
        metrics_.observe_http(200);
        return HttpResponse::json_body(200, json_dump(o));
    }

    if (msgs != b.end()) {
        if (!deps_.chat)
            return error_response(err_not_implemented(
                "tokenising `messages` requires a chat template; this model was not loaded with "
                "one. Send `prompt` with the text you want tokenised"), req.peer);
        if (!msgs->is_array() || msgs->empty())
            return error_response(err_bad("messages", "must be a non-empty array"), req.peer);
        for (const auto& m : *msgs) {
            if (!m.is_object()) continue;
            std::string role;
            auto rit = m.find("role");
            if (rit != m.end() && rit->is_string()) role = rit->get<std::string>();
            ApiError terr;
            if (check_template_json(m, role, &terr) < 0)
                return error_response(terr, req.peer);
        }

        ChatRenderOptions opt;
        opt.add_generation_prompt = get_bool_or(b, "add_generation_prompt", true);
        opt.split_media = false;
        apply_template_defaults(b, lim_, &opt);
        auto kw = b.find("chat_template_kwargs");
        if (kw != b.end() && kw->is_object()) {
            for (auto it = kw->begin(); it != kw->end(); ++it) {
                const std::string& k = it.key();
                if (k == "messages" || k == "tools" || k == "bos_token" || k == "eos_token" ||
                    k == "strftime_now" || k == "raise_exception")
                    return error_response(
                        err_bad("chat_template_kwargs." + k,
                                "reserved template variable cannot be overridden"),
                        req.peer);
                opt.template_kwargs[k] = json_dump(it.value());
            }
        }
        map_reasoning_effort(lim_, &opt);

        json tools = json::array();
        auto t = b.find("tools");
        if (t != b.end() && t->is_array()) tools = *t;

        ChatRender render;
        std::string why;
        if (const int rs = deps_.chat->apply(*msgs, tools, opt, &render, &why); rs < 0)
            return error_response(template_refusal(opt, lim_, rs, why), req.peer);
        toks = deps_.tok->encode_no_special_spans(render.prompt,
                                                  get_bool_or(b, "add_special_tokens", false),
                                                  render.input_spans);
    } else {
        if (prom == b.end() || !prom->is_string())
            return error_response(err_bad("prompt", "must be a string, or send `messages`"),
                                  req.peer);
        /* Encoded as /v1/completions encodes it, so the count is the count that endpoint sees. */
        toks = deps_.tok->encode(prom->get<std::string>(),
                                 get_bool_or(b, "add_special_tokens", true),
                                 /*parse_special=*/true);
    }

    json o;
    o["count"]         = (int64_t)toks.size();
    o["max_model_len"] = opt_.max_ctx;
    o["tokens"]        = toks;
    if (want_strs) {
        json strs = json::array();
        for (int32_t t : toks) strs.push_back(deps_.tok->piece(t));
        o["token_strs"] = std::move(strs);
    } else {
        o["token_strs"] = nullptr;
    }
    metrics_.observe_http(200);
    return HttpResponse::json_body(200, json_dump(o));
}

/* ================================================================== /detokenize */
/* vLLM's response key is `prompt`, not `text` (the text a token array would arrive as); clients
 * read that name. */
HttpResponse Server::handle_detokenize(const HttpRequest& req) {
    if (!deps_.tok)
        return error_response(err_not_implemented("the server has no tokenizer attached"),
                              req.peer);

    json b;
    ApiError err;
    if (!parse_object(req.body, lim_, &b, &err)) return error_response(err, req.peer);

    auto t = b.find("tokens");
    if (t == b.end() || !t->is_array())
        return error_response(err_bad("tokens", "must be an array of integers"), req.peer);

    std::vector<int32_t> toks;
    toks.reserve(t->size());
    for (const auto& v : *t) {
        if (!v.is_number_integer())
            return error_response(err_bad("tokens", "must be an array of integers"), req.peer);
        int32_t id = 0;
        if (!token_id(v, &id))
            return error_response(err_bad("tokens", "a token id must be in [0, 2147483647], "
                                                    "got " + v.dump()), req.peer);
        toks.push_back(id);
    }

    /* `prompt` is vLLM's key and `content` llama-server's, for the same text. (Through a
     * named copy: o["content"] = o["prompt"] reads through a member reference that inserting
     * the second member may have just invalidated.) */
    const std::string text = deps_.tok->decode(toks);
    json o;
    o["prompt"] = text;
    o["content"] = text;
    metrics_.observe_http(200);
    return HttpResponse::json_body(200, json_dump(o));
}

/* ================================================================== /props */
/* llama-server's /props, for clients built against it: front-ends size their context from
 * default_generation_settings.n_ctx, show an image button for modalities.vision, and read the
 * default sampler settings. /server_info has all of it, but llama-server clients do not ask there.
 *
 * Only what this server can fill honestly, under llama-server's names: no GGUF metadata, no
 * per-slot state. n_ctx is the context one request may use (llama-server's per-slot n_ctx);
 * omitted when the context length is unknown. */
HttpResponse Server::handle_props(const HttpRequest& req) {
    const SamplingParams& sp = opt_.default_sampling;
    /* Every field llama-server's `params` carries, so no client finds one missing. Samplers this
     * server does not run are reported at their off values, which is what it serves. */
    const int64_t n_predict = opt_.default_max_tokens > 0 ? opt_.default_max_tokens : -1;
    json params;
    params["n_predict"]           = n_predict;
    params["max_tokens"]          = n_predict;
    params["seed"]                = -1;
    params["temperature"]         = sp.temp;
    params["dynatemp_range"]      = 0.0;
    params["dynatemp_exponent"]   = 1.0;
    params["top_k"]               = sp.top_k;
    params["top_p"]               = sp.top_p;
    params["min_p"]               = sp.min_p;
    params["top_n_sigma"]         = -1.0;
    params["typical_p"]           = sp.typical_p;
    params["typ_p"]               = sp.typical_p;
    params["xtc_probability"]     = sp.xtc_probability;
    params["xtc_threshold"]       = sp.xtc_threshold;
    params["repeat_last_n"]       = sp.penalty_last_n;
    params["repeat_penalty"]      = sp.rep_penalty;
    params["presence_penalty"]    = sp.pres_penalty;
    params["frequency_penalty"]   = sp.freq_penalty;
    params["dry_multiplier"]      = sp.dry_multiplier;
    params["dry_base"]            = sp.dry_base;
    params["dry_allowed_length"]  = sp.dry_allowed_length;
    params["dry_penalty_last_n"]  = sp.dry_penalty_last_n;
    params["dry_sequence_breakers"] = dry_breakers(sp.dry_seq_breakers,
                                                   opt_.default_dry_breakers_set);
    params["mirostat"]            = 0;
    params["mirostat_tau"]        = 5.0;
    params["mirostat_eta"]        = 0.1;
    params["stop"]                = json::array();
    params["n_keep"]              = 0;
    params["n_discard"]           = 0;
    params["ignore_eos"]          = false;
    params["stream"]              = true;
    params["logit_bias"]          = json::array();
    params["n_probs"]             = 0;
    params["min_keep"]            = 0;
    params["grammar"]             = "";
    params["grammar_lazy"]        = false;
    params["grammar_triggers"]    = json::array();
    params["preserved_tokens"]    = json::array();
    params["chat_format"]         = "";
    params["reasoning_format"]    = "auto";
    params["reasoning_in_content"] = false;
    params["generation_prompt"]   = "";
    params["samplers"] = { "penalties", "dry", "temperature", "top_k", "top_p", "min_p", "typ_p",
                           "xtc" };
    params["backend_sampling"]    = false;
    params["timings_per_token"]   = false;
    params["post_sampling_probs"] = false;
    /* The adapters a request runs with when it names none: never any, since an adapter is chosen
     * by `model` (they are listed on /v1/models). */
    params["lora"]                = json::array();

    json gen;
    if (opt_.max_ctx > 0) gen["n_ctx"] = opt_.max_ctx;
    gen["params"] = std::move(params);

    json modal;
    modal["vision"] = deps_.mm && deps_.mm->accepts(MediaKind::Image);
    modal["video"]  = deps_.mm && deps_.mm->accepts(MediaKind::Video);
    modal["audio"]  = deps_.mm && deps_.mm->accepts(MediaKind::Audio);

    json o;
    o["default_generation_settings"] = std::move(gen);
    o["total_slots"] = opt_.max_seqs;
    o["model_alias"] = opt_.model_id;
    /* A path on this machine: it travels the way /v1/models' `root` does -- keyless it belongs
     * to the operator alone, with a key it rides with the key. The compatibility shape keeps
     * the field; a stranger sees it empty, which is also what a --model stdin read is. */
    o["model_path"] = (!opt_.api_key.empty() || local_operator(req)) ? opt_.model_path
                                                                     : std::string();
    o["modalities"]  = std::move(modal);
    o["endpoint_slots"]   = false;
    o["endpoint_props"]   = false;
    o["endpoint_metrics"] = true;
    /* The template's source text is the container's own bytes, gated like model_path above;
     * a keyless stranger has no reader for it anyway. The capability flags stay -- a client
     * needs them to build a request, and they name no path and quote no source. */
    o["chat_template"]      = (deps_.chat && (!opt_.api_key.empty() || local_operator(req)))
                                  ? deps_.chat->source()
                                  : std::string();
    o["chat_template_caps"] = json::parse(deps_.chat ? deps_.chat->caps() : std::string("{}"),
                                          nullptr, false);
    std::string bos, eos;
    if (deps_.tok) {
        const ITokenizer::VocabInfo v = deps_.tok->vocab_info();
        if (v.bos >= 0) bos = deps_.tok->piece(v.bos);
        if (v.eos >= 0) eos = deps_.tok->piece(v.eos);
    }
    o["bos_token"]   = bos;
    o["eos_token"]   = eos;
    o["build_info"]  = "radiance " + opt_.version;
    o["role"]        = "model";
    o["is_sleeping"] = false;
    metrics_.observe_http(200);
    return HttpResponse::json_body(200, json_dump(o));
}

/* ================================================================== /get_tokenizer_info */
/* vLLM returns the HuggingFace tokenizer config verbatim, which a .rad container does not carry
 * (it holds a normalised vocabulary). This answers what that config is read for: vocabulary size,
 * the special ids, and whether a chat template is available. */
HttpResponse Server::handle_tokenizer_info(const HttpRequest& req) {
    if (!deps_.tok)
        return error_response(err_not_implemented("the server has no tokenizer attached"),
                              req.peer);

    const ITokenizer::VocabInfo v = deps_.tok->vocab_info();
    json o;
    o["tokenizer_class"]      = v.kind;
    o["vocab_size"]           = v.n_tokens;
    o["model_max_length"]     = opt_.max_ctx;
    o["bos_token_id"]         = v.bos >= 0 ? json(v.bos) : json(nullptr);
    o["eos_token_id"]         = v.eos >= 0 ? json(v.eos) : json(nullptr);
    o["eot_token_id"]         = v.eot >= 0 ? json(v.eot) : json(nullptr);
    o["unk_token_id"]         = v.unk >= 0 ? json(v.unk) : json(nullptr);
    o["pad_token_id"]         = v.pad >= 0 ? json(v.pad) : json(nullptr);
    o["add_bos_token"]        = v.add_bos;
    o["add_eos_token"]        = v.add_eos;
    o["chat_template"]        = deps_.chat != nullptr;
    o["supports_tools"]       = deps_.chat && deps_.chat->supports_tools();
    o["supports_reasoning"]   = deps_.chat && deps_.chat->supports_reasoning();
    metrics_.observe_http(200);
    return HttpResponse::json_body(200, json_dump(o));
}

/* ================================================================== capabilities */
std::string Server::capabilities_json() const { return capabilities().dump(); }

void Server::recommended_caps(json& caps, const char* kind, const Program::GenRecommended& r) {
    const std::string k(kind);
    if (r.min_steps > 0) caps[k + "_recommended_steps"] = { r.min_steps, r.max_steps };
    if (r.min_cfg >= 0) caps[k + "_recommended_guidance"] = { r.min_cfg, r.max_cfg };
}

json Server::capabilities() const {
    json caps;
    const bool rerank = is_reranker(deps_.embed);
    caps["chat"]      = !rerank && deps_.chat != nullptr;
    caps["tools"]     = !rerank && deps_.chat && deps_.chat->supports_tools();
    caps["reasoning"] = !rerank && deps_.chat && deps_.chat->supports_reasoning();
    /* An image model reads pictures only for edits and writes no text a grammar could constrain,
     * whatever its conditioning network's processor would take. */
    const bool img = opt_.image_model || opt_.video_model || opt_.shape_model || opt_.filter_model;
    caps["grammar"]   = !img && !rerank && deps_.grammar != nullptr;
    /* Laya and the readout models run on the embedding path, but answer /v1/systemone, not
     * /v1/embeddings. */
    caps["embedding"] = deps_.embed != nullptr && !rerank && opt_.decision_type != "laya" &&
                        opt_.decision_type != "readout" && opt_.decision_type != "d1set" &&
                        !(deps_.speech && deps_.speech->aligns());
    if (rerank) caps["rerank"] = true;
    if (is_classifier(deps_.embed)) caps["classify"] = true;
    caps["image"]     = deps_.mm && deps_.mm->accepts(MediaKind::Image);
    caps["video"]     = !img && deps_.mm && deps_.mm->accepts(MediaKind::Video);
    caps["audio"]     = !img && deps_.mm && deps_.mm->accepts(MediaKind::Audio);
    caps["logprobs"]  = opt_.supports_logprobs;
    caps["documents"] = !rerank && deps_.chat && docs_ != nullptr;
    /* An image or video request may name adapters in `loras`, and GET /v1/loras lists them. */
    caps["loras"]     = opt_.gen_lora_acquire != nullptr;
    /* How many adapter combinations it holds at once and the rank each is sized for. */
    if (opt_.gen_lora_acquire) {
        caps["max_loras"]     = opt_.gen_max_loras;
        caps["max_lora_rank"] = opt_.gen_max_lora_rank;
    }
    caps["image_generation"] = deps_.images != nullptr;
    caps["image_edit"]       = deps_.images != nullptr && deps_.images->info().max_refs > 0;
    caps["image_edit_mask"]  = deps_.images != nullptr && deps_.images->info().max_refs > 0 &&
                               (deps_.images->info().cond_opts & RAD_GEN_COND_INPAINT);
    caps["image_edit_mask_feather"] = caps["image_edit_mask"].get<bool>();
    caps["image_edit_mask_crop"] = caps["image_edit_mask"].get<bool>();
    caps["image_edit_strength"] = deps_.images != nullptr && deps_.images->info().max_refs > 0 &&
                                  (deps_.images->info().cond_opts & RAD_GEN_COND_INIT);
    if (deps_.images) {
        const ImageGenInfo& info = deps_.images->info();
        caps["image_max_batch"] = info.max_lanes;
        caps["image_max_ref_images"] = info.max_refs;
        caps["image_max_output_pixels"] = info.max_output_pixels();
        caps["image_size_multiple"] = info.size_multiple;
        caps["image_transparent"] = info.pixel_channels >= 4;
        /* A negative prompt counts only under guidance: true when the model runs guided by
         * default (its card's scale past the off value, image_guidance_off). A request may still
         * raise the scale. */
        const bool guided = info.default_cfg > info.cfg_off();
        caps["image_negative_prompt"] = guided;
        if (guided) caps["image_default_guidance"] = info.default_cfg;
        caps["image_guidance_off"] = info.cfg_off();
        caps["image_default_size"] = std::to_string(info.default_width) + "x" +
                                     std::to_string(info.default_height);
        if (info.fixed_schedule) {
            caps["image_fixed_steps"] = info.fixed_steps;
        } else {
            caps["image_default_steps"] = info.default_steps;
            caps["image_max_steps"] = ImageGenInfo::max_steps;
        }
        recommended_caps(caps, "image", info.recommended);
        /* The values `rebalance` takes, where the model has it. */
        if (info.cond_opts & RAD_GEN_COND_REBALANCE) {
            json rb = { false, true, kRebalancePresets[0] };
            if (info.cond_opts & RAD_GEN_COND_REBALANCE_PRESET)
                for (size_t i = 1; i < std::size(kRebalancePresets); ++i) rb.push_back(kRebalancePresets[i]);
            caps["image_rebalance"] = rb;
        }
    }
    caps["audio_generation"] = deps_.audio != nullptr;
    caps["video_generation"] = deps_.videos != nullptr;
    caps["shape_generation"] = deps_.shapes != nullptr;
    const bool mask = deps_.filter && deps_.filter->info().mask();
    caps["image_upscale"]    = deps_.filter != nullptr && !mask;
    caps["image_mask"]       = mask;
    /* A restoration model that declares clips upscales them on /v1/videos, which a build that
     * cannot decode and encode H.264 refuses. */
    const bool clips = deps_.restoration && mm::h264_roundtrip_available();
    caps["video_upscale"]    = clips;
    /* The decision protocol /v1/systemone serves (ServerOptions::decision_type), so a proxy can
     * route to a decision model without trying a generation; null when it serves none. */
    caps["decision"] = opt_.decision_type.empty() ? json(nullptr) : json(opt_.decision_type);
    if (deps_.audio) audio_caps(caps);
    /* What a video request may carry. */
    if (deps_.videos) video_caps(caps, deps_.videos);
    if (deps_.shapes) shape_caps(caps, deps_.shapes);
    if (deps_.filter && !mask) {
        /* What an upscale request may carry: the scales and strength levels the model serves, and
         * whether it takes a `strength`, on a clip too. */
        const gen::FilterInfo& fi = deps_.filter->info();
        json sc = json::array();
        for (int32_t v : { 1, 2, 4, 8 }) if (fi.serves(v)) sc.push_back(v);
        caps["upscale_scales"] = sc;
        caps["upscale_scale"] = fi.scale;
        caps["upscale_levels"] = fi.levels;
        if (fi.levels) caps["upscale_default_level"] = fi.default_level;
        caps["upscale_strength"] = fi.strength;
    }
    if (clips) {
        /* What a clip may be: up to upscale_max_frames frames, upscaled to at most
         * upscale_max_clip_side a side and a multiple of upscale_clip_size_multiple. */
        const RadRestorationDecl& info = deps_.restoration->info();
        caps["upscale_max_frames"] = gen::restoration_max_frames(info);
        caps["upscale_max_clip_side"] = gen::restoration_max_clip_side(info);
        caps["upscale_clip_size_multiple"] = info.latent_scale;
    }
    /* The efforts a chat request may send, probed from the template at startup; null when it
     * takes any word. "none" and "minimal" are always served: as enable_thinking = false, as the
     * template's own levels where it has them (OaiLimits::template_off_efforts), or as its lowest
     * where it cannot turn thinking off (OaiLimits::off_switch). */
    if (lim_.reasoning_efforts.empty()) {
        caps["reasoning_efforts"] = nullptr;
    } else {
        std::vector<std::string> e = { "none", "minimal" };
        e.insert(e.end(), lim_.reasoning_efforts.begin(), lim_.reasoning_efforts.end());
        caps["reasoning_efforts"] = e;
    }
    return caps;
}

/* ================================================================== /server_info */
/* vLLM returns the repr() of its config; this returns the information as JSON: the server's own
 * state, plus the engine's, pre-rendered because the server knows nothing about devices,
 * containers or placement (ServerOptions::engine_info). `endpoints` is the router's own table, so
 * it cannot go stale. */
HttpResponse Server::handle_server_info(const HttpRequest& req) {
    json srv;
    srv["model"]              = opt_.model_id;
    srv["version"]            = opt_.version;
    srv["max_model_len"]      = opt_.max_ctx;
    srv["max_num_seqs"]       = opt_.max_seqs;
    const int64_t live_mif    = deps_.sched ? deps_.sched->max_in_flight() : 0;
    srv["max_in_flight"]      = live_mif > 0 ? live_mif : opt_.max_seqs;
    srv["queue_cap"]          = queue_depth_;
    /* null is `--default-max-tokens auto`: what the context leaves after the prompt. */
    srv["default_max_tokens"] = opt_.default_max_tokens > 0 ? json(opt_.default_max_tokens)
                                                            : json(nullptr);
    srv["max_tokens_cap"]     = opt_.max_tokens_cap > 0 ? json(opt_.max_tokens_cap) : json(nullptr);
    srv["max_n"]              = opt_.max_n;
    srv["max_stop_strings"]   = opt_.max_stops;
    srv["max_stop_bytes"]     = opt_.max_stop_bytes;
    srv["uptime_s"]           = unix_now() - started_at_;
    srv["in_flight"]          = in_flight_.load(std::memory_order_relaxed);

    json caps = capabilities();

    /* What a request that omits a field gets, under the request's own field names. */
    const SamplingParams& sp = opt_.default_sampling;
    json defs;
    defs["temperature"]        = sp.temp;
    defs["top_k"]              = sp.top_k;
    defs["top_p"]              = sp.top_p;
    defs["min_p"]              = sp.min_p;
    defs["typical_p"]          = sp.typical_p;
    defs["presence_penalty"]   = sp.pres_penalty;
    defs["frequency_penalty"]  = sp.freq_penalty;
    defs["repetition_penalty"] = sp.rep_penalty;
    defs["repeat_last_n"]      = sp.penalty_last_n;
    defs["dry_multiplier"]     = sp.dry_multiplier;
    defs["dry_base"]           = sp.dry_base;
    defs["dry_allowed_length"] = sp.dry_allowed_length;
    defs["dry_penalty_last_n"] = sp.dry_penalty_last_n;
    defs["dry_sequence_breakers"] = dry_breakers(sp.dry_seq_breakers,
                                                 opt_.default_dry_breakers_set);
    defs["xtc_probability"]    = sp.xtc_probability;
    defs["xtc_threshold"]      = sp.xtc_threshold;
    defs["max_tokens"]         = srv["default_max_tokens"];
    defs["reasoning_effort"]   = opt_.default_reasoning_effort.empty()
                                     ? json(nullptr) : json(opt_.default_reasoning_effort);
    json emap = json::object();
    for (const auto& [from, to] : lim_.reasoning_effort_map) emap[from] = to;
    defs["reasoning_effort_map"] = std::move(emap);
    defs["thinking_token_budget"] = opt_.default_thinking_budget < 0
                                        ? json(nullptr) : json(opt_.default_thinking_budget);
    json budgets = json::object();
    for (const auto& [effort, r] : lim_.reasoning_effort_budgets)
        budgets[effort] = { { "min_tokens", r.min_tokens }, { "max_tokens", r.max_tokens } };
    defs["reasoning_effort_budgets"] = std::move(budgets);
    json kw = json::object();
    for (const auto& [k, v] : opt_.default_template_kwargs) {
        json parsed = json::parse(v, nullptr, false);
        kw[k] = parsed.is_discarded() ? json(v) : std::move(parsed);
    }
    defs["chat_template_kwargs"] = std::move(kw);
    defs["reasoning_format"]     = opt_.reasoning_format;

    json o;
    o["server"]           = std::move(srv);
    o["request_defaults"] = std::move(defs);
    o["capabilities"]     = std::move(caps);
    o["endpoints"]    = router_.routes();

    /* Spliced in whole; the engine owns its contents. A blob that is not a JSON object is dropped
     * with a warning rather than corrupting the response. */
    if (!opt_.engine_info.empty()) {
        json e = json::parse(opt_.engine_info, nullptr, false);
        if (e.is_discarded() || !e.is_object())
            RAD_WARN("server: engine_info is not a JSON object; /server_info omits it");
        else {
            /* One member names a file on this machine -- expert_stats.file, the xstats output,
             * the same path the model card strips for strangers (server.cpp). /server_info
             * answers keyless by the dashboard-data posture, but a filesystem path is not
             * dashboard data: a stranger gets the interval, never the path. */
            if (opt_.api_key.empty() && !local_operator(req) && e.contains("expert_stats") &&
                e["expert_stats"].is_object())
                e["expert_stats"].erase("file");
            o["engine"] = std::move(e);
        }
    }
    metrics_.observe_http(200);
    return HttpResponse::json_body(200, json_dump(o));
}

/* ================================================================== /diagnostics */
/* The startup report, regenerated per request (ServerOptions::diagnostics_json), behind the API
 * key like /server_info. Without a key it is served to loopback clients only: it describes the
 * host (kernel, boot parameters, PCI layout, memory limits), which a keyless server bound to
 * 0.0.0.0 would otherwise hand to anyone who can reach the port. */
HttpResponse Server::handle_diagnostics(const HttpRequest& req) {
    if (!opt_.diagnostics_json)
        return error_response(err_not_implemented(
            "the server was not given a diagnostics provider; this build has no engine attached"),
                req.peer);
    if (opt_.api_key.empty() && !local_operator(req)) {
        /* A cross-origin browser is not a loopback client even when the victim's own machine
         * serves this port, and under rebinding or a localhost proxy the socket alone says
         * loopback for anyone: the Host is what still names who the client asked. */
        ApiError e;
        e.status = 403;
        e.type = "permission_error";
        e.message = "without --api-key, /diagnostics answers only a loopback client naming this "
                    "machine; start the server with --api-key to read it from elsewhere";
        return error_response(e, req.peer);
    }
    metrics_.observe_http(200);
    return HttpResponse::json_body(200, opt_.diagnostics_json());
}

/* ================================================================== /reset_prefix_cache */
/* 501 when there is no prefix cache to reset (vLLM answers 200 regardless, so a benchmark cannot
 * tell whether it started cold). Reports how many entries were dropped. */
HttpResponse Server::handle_reset_prefix_cache(const HttpRequest& req) {
    if (!deps_.sched)
        return error_response(err_not_implemented("the server has no engine attached"), req.peer);

    /* Wiping every client's cached prefix is an operator act: keyless, it belongs to the
     * machine, not to whichever browser or page can reach the port. */
    if (opt_.api_key.empty() && !local_operator(req))
        return error_response(
            err_forbidden("without --api-key, /reset_prefix_cache runs only from a loopback "
                          "client naming this machine; start the server with --api-key to run "
                          "it from elsewhere"),
            req.peer);

    const int64_t n = deps_.sched->reset_prefix_cache();
    if (n < 0)
        return error_response(err_not_implemented(
            "this engine has no prefix cache (started with --no-prefix-cache, or the model "
            "declares no cacheable KV group)"), req.peer);

    json o;
    o["entries_dropped"] = n;
    metrics_.observe_http(200);
    return HttpResponse::json_body(200, json_dump(o));
}

HttpResponse Server::handle_max_in_flight(const HttpRequest& req) {
    if (!deps_.sched)
        return error_response(err_not_implemented("the server has no engine attached"), req.peer);
    if (opt_.api_key.empty() && !local_operator(req))
        return error_response(
            err_forbidden("without --api-key, /admin/max-in-flight runs only from a loopback "
                          "client naming this machine; start the server with --api-key to run "
                          "it from elsewhere"),
            req.peer);

    bool over = false, deep = false;
    const json body = parse_json_bounded(req.body, 0, &over, &deep);
    if (over || deep || body.is_discarded() || !body.is_object() ||
        !body.contains("max_in_flight") || !body["max_in_flight"].is_number_integer()) {
        return error_response(
            err_bad("max_in_flight", "body must be a JSON object with an integer `max_in_flight`"),
            req.peer);
    }
    const int64_t want = body["max_in_flight"].get<int64_t>();
    if (want < 1 || want > opt_.max_seqs) {
        return error_response(
            err_bad("max_in_flight",
                    fmt("max_in_flight must be between 1 and max_num_seqs (%lld)",
                        (long long)opt_.max_seqs)),
            req.peer);
    }
    const int rc = deps_.sched->set_max_in_flight(want);
    if (rc == RAD_E_UNSUPPORTED)
        return error_response(err_not_implemented("this scheduler does not support max_in_flight"), req.peer);
    if (rc < 0)
        return error_response(
            err_bad("max_in_flight",
                    fmt("max_in_flight must be between 1 and max_num_seqs (%lld)",
                        (long long)opt_.max_seqs)),
            req.peer);

    const SchedMetrics sm = deps_.sched->metrics();
    json o;
    o["max_in_flight"] = want;
    o["max_num_seqs"]  = opt_.max_seqs;
    o["running"]       = sm.running;
    o["waiting"]       = sm.waiting;
    metrics_.observe_http(200);
    return HttpResponse::json_body(200, json_dump(o));
}

HttpResponse Server::handle_prefix_cache_save(const HttpRequest& req) {
    if (!deps_.save_prefix_cache)
        return error_response(
            err_not_implemented("this server does not support saving the prefix cache"), req.peer);
    if (opt_.api_key.empty() && !local_operator(req))
        return error_response(
            err_forbidden("without --api-key, /admin/prefix-cache/save runs only from a loopback "
                          "client naming this machine; start the server with --api-key to run "
                          "it from elsewhere"),
            req.peer);

    if (!req.body.empty()) {
        bool over = false, deep = false;
        const json body = parse_json_bounded(req.body, 0, &over, &deep);
        if (over || deep || body.is_discarded() || !body.is_object()) {
            return error_response(
                err_bad("body", "body must be a JSON object (optional `model` field)"),
                req.peer);
        }
        if (const auto it = body.find("path"); it != body.end() && !it->is_null()) {
            return error_response(
                err_bad("path", "client-supplied `path` is not allowed; configure "
                                "--prefix-cache-save on the server"),
                req.peer);
        }
    }

    Deps::PrefixCacheSaveResult res;
    std::string why;
    const int rc = deps_.save_prefix_cache(std::string(), &res, &why);
    if (rc == RAD_E_UNSUPPORTED)
        return error_response(
            err_not_implemented(why.empty() ? "prefix cache save requires a host tier "
                                              "(--prefix-cache-mib) and a .rad container"
                                            : why),
            req.peer);
    if (rc == RAD_E_INVAL)
        return error_response(
            err_bad("path", why.empty() ? "--prefix-cache-save is not configured" : why),
            req.peer);
    if (rc == RAD_E_STATE)
        return error_response(
            err_overloaded(why.empty() ? "a prefix cache save is already in progress" : why),
            req.peer);
    if (rc < 0)
        return error_response(
            err_internal(why.empty() ? "saving the prefix cache failed" : why), req.peer);

    json o;
    o["path"]      = res.path;
    o["entries"]   = res.entries;
    o["tokens"]    = res.tokens;
    o["snapshots"] = res.snapshots;
    o["sessions"]  = res.sessions;
    o["bytes"]     = res.bytes;
    metrics_.observe_http(200);
    return HttpResponse::json_body(200, json_dump(o));
}

/* ================================================================== /health, /ping */
/* Not counted in the HTTP status metrics (nor is /metrics): a load balancer probing every second
 * would dominate the 2xx/5xx ratio. */
HttpResponse Server::handle_health(const HttpRequest& req) { return handle_ping(req); }

/* How long an engine's queues may be stuck (Deps::stuck_ms) before /health answers 503. The stall
 * watch counts the drive reads of the file tier as progress, so a slow drive is not a stuck device,
 * and a minute of nothing advancing on a busy engine is a hang a restart clears even if other
 * models in the process keep serving. */
constexpr int64_t kStuckMs = 60000;

HttpResponse Server::handle_ping(const HttpRequest&) {
    const bool stopping = stopping_.load();
    const int64_t stuck = deps_.stuck_ms ? deps_.stuck_ms() : 0;
    const bool wedged = stuck >= kStuckMs;
    if (!wedged) {
        stuck_told_.store(false, std::memory_order_relaxed);
    } else if (!stuck_told_.exchange(true, std::memory_order_relaxed)) {
        RAD_ERR("server: the device has advanced nothing for %lld s (the queue dump above names the "
                "packet it is stuck on); /health answers 503 until it does, so a supervisor can "
                "restart the server", (long long)(stuck / 1000));
    }
    json o = health_body(opt_.model_id, stopping ? "stopping" : wedged ? "stuck" : "ok",
                         in_flight_.load(std::memory_order_relaxed), queue_depth_);
    if (wedged) o["stuck_s"] = stuck / 1000;
    return HttpResponse::json_body(stopping || wedged ? 503 : 200, json_dump(o));
}

}  /* namespace server */
}  /* namespace rad */
