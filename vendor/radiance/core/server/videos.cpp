/* videos.cpp -- OpenAI's video endpoints over a video generator (core/gen/video_driver.h): a video
 * and its soundtrack from a prompt.
 *
 * A video takes minutes, so it is a job, as OpenAI's API has it: POST /v1/videos queues one and
 * answers with the video object at once, GET /v1/videos/{id} reports its status and progress, and
 * GET /v1/videos/{id}/content downloads the MP4 once it is completed (`variant` thumbnail gives
 * the first frame as WebP). GET /v1/videos lists the jobs, newest first, and DELETE removes one,
 * cancelling it when it is still running. A finished video is kept for `video_ttl_s` seconds
 * (`expires_at`), at most `max_videos` of them.
 *
 * The request takes OpenAI's fields (`prompt`, `model`, `seconds`, `size`) as JSON or as a
 * multipart form, and SGLang's for the same model: `task` (t2va), `target` {`short_edge`,
 * `aspect_ratio`, `duration_seconds`}, `conditions` (empty), `seed`, and `num_inference_steps`.
 * `size` is the frame's width x height, multiples of the model's size multiple; `aspect_ratio`
 * (`w:h`) instead lays the model's own canvas over that ratio: the short edge (the model's, or
 * `short_edge`), the area capped at the model's largest, both sides rounded to the multiple.
 * A video's length is a whole number of the model's chunks: `seconds` is rounded up to the next.
 * A model with the VAEs' encoders also takes keyframes, form file parts `first_frame` and
 * `last_frame` (tasks i2va, l2va, fl2va), or reference media (task ref2va): `ref_image_N` (at
 * most 9), `ref_video_N` (3) with a soundtrack `ref_video_audio_N` and `ref_audio_N` (3), N from 1
 * without gaps within each kind. The parts carry the bytes: `input_reference` (but for i2va on a
 * model that starts from a picture) and non-empty `conditions` are refused.
 * A model with the audio VAE's encoder also takes a song guide (ComfyUI's MiniMaxH3AddGuide): a
 * file part `guide_audio` pinned as the soundtrack from frame `guide_frame` on (0 by default,
 * negative from the end) and cut where the video ends, with any task. It is not named in the
 * prompt. Keyframes and reference media still exclude each other.
 * A model with a length head (LTX-2.5's duration head) chooses the length of a request that names
 * none, or says `"seconds": "auto"`; the video object reports it once chosen. A model with more
 * than one decoder takes `decoder`, one of their names (LTX-2.5: `vae`, the default, or
 * `diffusion`).
 * A model that can start from a picture takes OpenAI's `input_reference`, a file in the form or a
 * data URL (a string or {image_url}) in JSON, as the video's first frame, prepared as the model's
 * pipeline prepares it: an H.264 round trip at the model's quality, then a bilinear resize to the
 * size the first steps run at. Non-empty `conditions` are refused.
 *
 * A guided model takes `negative_prompt` and its guidance terms, each the model's default when
 * absent: `guidance_scale`, `stg_scale`, `modality_scale` and `guidance_rescale` for the video,
 * the same with `audio_` in front for the soundtrack. A scale of 1 turns that modality's
 * unconditional branch off; the negative prompt is the model's own unless named.
 *
 * A model with a latent upscaler also takes `latent_upscale`, a factor from 1 to its largest: the
 * first steps run at `size` divided by it and the latent is enlarged to `size` for the last
 * `upscale_refine_steps` (the model's default when absent; abi/rad_builder.h, RadVideoGenDecl).
 * The video object of an upscaled video says how it was made: the factor, the refine steps and the
 * small size (`upscale_from`). Keyframes ride it: each is prepared at both sizes and pinned at the
 * one the steps run at.
 *
 * The prompt is the model's template with `{prompt}` filled; the template is tokenised with its
 * special tokens and the prompt without, so a caller cannot write control tokens into it.
 */
#include "front.h"
#include "server.h"
#include "loras.h"
#include "text/tokenizer.h"
#include "media_req.h"
#include "oai.h"

#include "gen/restoration_driver.h"
#include "gen/video.h"
#include "mm/imaging.h"
#include "mm/media.h"
#include "mm/mp4.h"
#include "rad_internal.h"

#include "util/json.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <random>
#include <thread>
#include <vector>

namespace rad {
namespace server {

struct Server::VideoJob {
    std::string id, model, prompt, seconds, size;
    int64_t     created_at = 0;
    uint64_t    seed = 0;
    int32_t     sampler = 0;   /* the request's RAD_SAMPLER_* */
    int32_t     scheduler = 0;   /* gen::VIDEO_SCHED_* */
    double      shift_video = 0, shift_audio = 0;   /* 0: the model's */
    std::shared_ptr<gen::VideoTicket> ticket;
    std::thread worker;
    /* Under Server::videos_m_ from here on. */
    std::string status = "queued";
    int         progress = 0;
    /* The steps done of the total (0 before the first), and the first one's steady-clock time in
     * ns, which the per-step log line measures its rate from. */
    int         steps_done = 0, steps_total = 0;
    int64_t     step_ns0 = 0;
    /* What an in-progress job is doing: "sampling" its steps, "decoding" the frames after the
     * last (each is encoded as it arrives), or "encoding" the file once all are in. */
    std::string phase;
    int64_t     completed_at = 0, expires_at = 0;
    bool        failed = false;
    std::string err_code, err_message;
    std::shared_ptr<const std::string> mp4;
    std::shared_ptr<const std::vector<uint8_t>> first;   /* the first frame, RGB, for the thumbnail */
    std::shared_ptr<const std::vector<uint8_t>> thumb_webp;
    /* A job with reference media or keyframes: its task and its parts in conditioning order. */
    std::string task;
    std::vector<std::string> refs;
    /* Latent upscaling, as the generator resolved it: the factor, the evaluations after it and the
     * small size; refine 0 when the video is not upscaled. */
    double      upscale = 0.0;
    int32_t     refine = 0;
    std::string upscale_from;
    /* A guided model's terms as resolved against its defaults, the negative prompt when a scale
     * used it, and whether the video started from a picture. */
    bool        guided = false;
    bool        has_soundtrack = false;
    bool        cfg_only = false;
    double      guidance[8] = {};
    std::string negative;
    bool        has_negative = false;
    bool        from_image = false;
    std::string decoder;          /* a decoder the request named other than the default */
    int32_t     w = 0, h = 0;
    bool        worker_done = false;   /* its thread has nothing left to do but return */
    /* Deleted, by the server or through the Front: nothing answers for it from here on. */
    std::atomic<bool> deleted{false};
};

namespace {

/* The frames a clip of `chunks` chunks holds: the length check and the card count the same way. */
int64_t frame_count(const VideoGenInfo& info, int64_t chunks) {
    return chunks * info.frames_per_chunk + info.frames_tail;
}

/* The guidance field names in request/job order (video first, then soundtrack). */
constexpr const char* kGuideFields[8] = {
    "guidance_scale", "stg_scale", "modality_scale", "guidance_rescale",
    "audio_guidance_scale", "audio_stg_scale", "audio_modality_scale", "audio_guidance_rescale",
};

/* 53-bit random seed so values round-trip cleanly through JavaScript JSON numbers. */
uint64_t random_seed_53() {
    std::random_device rd;
    return (((uint64_t)rd() << 32) ^ rd()) & (((uint64_t)1 << 53) - 1);
}

/* Wait boundedly for a cancelled or failed ticket's driver thread to finish its current GPU pass
 * before releasing background counts and model leases. */
void drain_cancelled_ticket(gen::VideoTicket& t, int timeout_ms) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    gen::VideoEvent e;
    bool to = false;
    for (;;) {
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) break;
        const int rem = (int)std::chrono::duration_cast<std::chrono::milliseconds>(
                            deadline - now).count();
        if (!t.next(&e, std::max(1, rem), &to) && !to) break;
    }
}

struct ThreadJoiner {
    std::vector<std::thread> threads;
    ThreadJoiner() = default;
    ThreadJoiner(const ThreadJoiner&) = delete;
    ThreadJoiner& operator=(const ThreadJoiner&) = delete;
    ThreadJoiner(ThreadJoiner&&) = default;
    ThreadJoiner& operator=(ThreadJoiner&&) = default;
    ~ThreadJoiner() { join(); }
    void join() {
        for (auto& th : threads)
            if (th.joinable()) th.join();
        threads.clear();
    }
};

/* "16:9" -> 16/9 as two positives; false for anything else. */
bool parse_ratio(const std::string& s, double* a, double* b) {
    const size_t c = s.find(':');
    if (c == std::string::npos) return false;
    char* e = nullptr;
    *a = std::strtod(s.c_str(), &e);
    if (e != s.c_str() + c) return false;
    *b = std::strtod(s.c_str() + c + 1, &e);
    return *e == '\0' && std::isfinite(*a) && std::isfinite(*b) && *a > 0 && *b > 0;
}

/* The model's canvas for a ratio: the short edge, the area capped, both sides rounded to the
 * multiple (ties to even, as the reference's float round). */
void canvas_for(double rw, double rh, int64_t short_edge, int64_t max_area, int64_t mult,
                int64_t* w, int64_t* h) {
    const double ratio = rw / rh;
    double W = ratio >= 1.0 ? short_edge * ratio : (double)short_edge;
    double H = ratio >= 1.0 ? (double)short_edge : short_edge / ratio;
    if (W * H > (double)max_area) {
        const double sc = std::sqrt((double)max_area / (W * H));
        W *= sc;
        H *= sc;
    }
    *w = std::max<int64_t>(mult, (int64_t)std::nearbyint(W / mult) * mult);
    *h = std::max<int64_t>(mult, (int64_t)std::nearbyint(H / mult) * mult);
}

/* The most reference media of each kind a request carries, ComfyUI's ref2va workflow's; a model
 * may take fewer. */
constexpr int32_t kMaxRefImages = 9, kMaxRefVideos = 3, kMaxRefAudios = 3;

/* A reference part's kind and number from its name; false for any other name. `ref_video_audio_`
 * is tried before `ref_video_`, which it starts with. */
bool parse_ref_name(const std::string& name, gen::VideoRefMedia::Kind* kind, int32_t* index) {
    static const struct { const char* pfx; gen::VideoRefMedia::Kind kind; } kKinds[] = {
        { "ref_image_",       gen::VideoRefMedia::IMAGE       },
        { "ref_video_audio_", gen::VideoRefMedia::VIDEO_AUDIO },
        { "ref_video_",       gen::VideoRefMedia::VIDEO       },
        { "ref_audio_",       gen::VideoRefMedia::AUDIO       },
    };
    for (const auto& k : kKinds) {
        const size_t n = std::strlen(k.pfx);
        if (name.compare(0, n, k.pfx) != 0 || name.size() == n) continue;
        char* e = nullptr;
        const long v = std::strtol(name.c_str() + n, &e, 10);
        if (*e == '\0' && v >= 1 && v <= 99) { *kind = k.kind; *index = (int32_t)v; return true; }
    }
    return false;
}

/* A ref2va request's parts, refused naming the part when one is empty, over its kind's count,
 * numbered with a gap or twice, or a soundtrack with no video of its number. On return `refs` is
 * sorted by (kind, number), the order of the conditioning. */
int validate_refs(std::vector<gen::VideoRefMedia>& refs, const VideoGenInfo& info, ApiError* err) {
    if (refs.empty()) {
        *err = err_bad("task", "ref2va takes at least one reference part: ref_image_N, "
                               "ref_video_N, ref_video_audio_N or ref_audio_N");
        return -1;
    }
    const struct {
        const char* pfx;
        gen::VideoRefMedia::Kind kind;
        int32_t cap;
    } kinds[] = {
        { "ref_image",       gen::VideoRefMedia::IMAGE,
          std::min(kMaxRefImages, (int32_t)info.max_ref_images) },
        { "ref_video",       gen::VideoRefMedia::VIDEO,
          std::min(kMaxRefVideos, (int32_t)info.max_ref_videos) },
        { "ref_video_audio", gen::VideoRefMedia::VIDEO_AUDIO,
          (info.sample_rate > 0 && info.channels > 0 && info.max_enc_samples > 0)
              ? std::min(kMaxRefVideos, (int32_t)info.max_ref_videos) : 0 },
        { "ref_audio",       gen::VideoRefMedia::AUDIO,
          std::min(kMaxRefAudios, (int32_t)info.max_ref_audios) },
    };
    for (const auto& k : kinds) {
        std::vector<bool> got(k.cap + 1, false);
        int n = 0;
        for (const gen::VideoRefMedia& m : refs) {
            if (m.kind != k.kind) continue;
            ++n;
            if (m.data.empty())
                return *err = err_bad(m.name, "'" + m.name + "' carries an empty file"), -1;
            if (m.index > k.cap)
                return *err = err_bad(m.name, k.cap == 0
                                                  ? "this model takes no parts named " +
                                                    std::string(k.pfx) + "_N"
                                                  : "this model takes at most " +
                                                    std::to_string(k.cap) + " parts named " +
                                                    std::string(k.pfx) + "_N"), -1;
            if (got[m.index])
                return *err = err_bad(m.name, "two parts are numbered " + std::string(k.pfx) +
                                                  "_" + std::to_string(m.index)), -1;
            got[m.index] = true;
        }
        for (int i = 1; i <= n; ++i)
            if (!got[i])
                return *err = err_bad(std::string(k.pfx) + "_" + std::to_string(i),
                                      "the " + std::string(k.pfx) + "_N parts must be numbered 1 "
                                      "to " + std::to_string(n) + " without gaps or repeats"), -1;
    }
    for (const gen::VideoRefMedia& m : refs) {
        if (m.kind != gen::VideoRefMedia::VIDEO_AUDIO) continue;
        bool paired = false;
        for (const gen::VideoRefMedia& v : refs)
            paired = paired || (v.kind == gen::VideoRefMedia::VIDEO && v.index == m.index);
        if (!paired)
            return *err = err_bad(m.name, "'" + m.name + "' is the soundtrack of a reference "
                                          "video; give ref_video_" + std::to_string(m.index) +
                                          " with it"), -1;
    }
    std::stable_sort(refs.begin(), refs.end(),
                     [](const gen::VideoRefMedia& a, const gen::VideoRefMedia& b) {
                         return a.kind != b.kind ? a.kind < b.kind : a.index < b.index;
                     });
    return 0;
}

std::vector<std::string> sampler_names(const VideoGenInfo& info) {
    if (info.unipc_only) return { "unipc" };
    std::vector<std::string> out;
    for (int32_t i = 0; i < RAD_SAMPLER_COUNT; ++i)
        if (info.samplers & (1u << i)) out.push_back(gen::video_sampler_name(i));
    return out;
}
std::vector<std::string> scheduler_names() {
    std::vector<std::string> out;
    for (int32_t i = 0; i < gen::VIDEO_SCHED_COUNT; ++i) out.push_back(gen::video_scheduler_name(i));
    return out;
}

}  /* namespace */

/* A video model's capabilities on /v1/models and /server_info: the counts validate_refs applies,
 * its frame limits, cadence and default size, image and keyframe inputs, whether it takes a song
 * guide, the steps num_inference_steps takes and the recommended ones, a latent upscaler's largest
 * factor and its default refine steps, the samplers and the shifts. */
void Server::video_caps(json& caps, const IVideoGen* gen) {
    const VideoGenInfo& info = gen->info();
    const int64_t max_frames = frame_count(info, info.max_chunks);
    caps["video_min_frames"]     = frame_count(info, info.min_chunks);
    caps["video_max_frames"]     = max_frames;
    if (info.max_long_chunks > info.max_chunks) {
        const int64_t max_long = frame_count(info, info.max_long_chunks);
        if (max_long > max_frames) caps["video_max_long_frames"] = max_long;
    }
    caps["video_frame_step"]     = info.frames_per_chunk;
    caps["video_fps_num"]        = info.fps_num;
    caps["video_fps_den"]        = info.fps_den;
    caps["video_default_size"]   = std::to_string(info.default_width) + "x" +
                                   std::to_string(info.default_height);
    caps["video_max_text"]       = info.max_text;
    caps["video_image_cond"]     = info.image_cond;
    caps["video_keyframes"]      = info.max_enc_side > 0;
    if (info.keyframes_with_refs) caps["video_keyframes_with_refs"] = true;
    caps["video_max_ref_images"] = std::min(kMaxRefImages, (int32_t)info.max_ref_images);
    caps["video_max_ref_videos"] = std::min(kMaxRefVideos, (int32_t)info.max_ref_videos);
    caps["video_max_ref_audios"] = std::min(kMaxRefAudios, (int32_t)info.max_ref_audios);
    caps["video_guide_audio"]    = info.max_enc_samples > 0;
    if (info.fixed_steps) {
        caps["video_fixed_steps"] = info.max_steps;
    } else {
        caps["video_default_steps"] = info.default_steps;
        caps["video_max_steps"] = info.max_steps;
    }
    recommended_caps(caps, "video", info.recommended);
    if (info.upscale_max > 0.0) {
        caps["video_latent_upscale_max"] = info.upscale_max;
        caps["video_upscale_refine_steps"] = info.upscale_refine;
    }
    caps["video_samplers"] = sampler_names(info);
    if (info.schedulers) caps["video_schedulers"] = scheduler_names();
    caps["video_shift"]       = info.shift_video;
    if (info.channels > 0) caps["video_audio_shift"] = info.shift_audio;
}

HttpResponse Server::handle_video_create(const HttpRequest& req) {
    if (deps_.restoration) return handle_restoration_video(req);
    if (!deps_.videos || !deps_.tok)
        return error_response(err_not_implemented(
            "/v1/videos requires a video generation model; this one does not make video"),
                              req.peer);
    const VideoGenInfo& info = deps_.videos->info();

    const bool takes_refs = info.max_ref_images > 0 || info.max_ref_videos > 0 ||
                            info.max_ref_audios > 0;
    /* JSON, or a form whose fields are strings (OpenAI's clients send the create call as a form,
     * since it may carry a file). Reference media and keyframes are file parts, collected here and
     * checked once the task is known. */
    std::vector<gen::VideoRefMedia> refs;
    /* The keyframes, `first_frame` and `last_frame`, and the song guide, `guide_audio`. */
    std::vector<gen::VideoRefMedia> keys, guides;
    json body = json::object();
    std::vector<uint8_t> ref_bytes;
    bool has_ref = false;
    if (!req.form.empty()) {
        for (const FormPart& p : req.form) {
            if (p.name == "input_reference" && !p.filename.empty()) {
                ref_bytes.assign(p.data.begin(), p.data.end());
                has_ref = true;
                continue;
            }
            if (p.name == "guide_audio") {
                if (p.filename.empty())
                    return error_response(err_bad(p.name, "'guide_audio' must carry an audio "
                                                          "file"), req.peer);
                if (!guides.empty())
                    return error_response(err_bad(p.name, "at most one guide_audio part"),
                                          req.peer);
                gen::VideoRefMedia m;
                m.kind = gen::VideoRefMedia::GUIDE_AUDIO;
                m.index = 1;
                m.name = p.name;
                m.filename = p.filename;
                m.content_type = p.content_type;
                m.data = p.data;
                guides.push_back(std::move(m));
                continue;
            }
            if (p.name == "first_frame" || p.name == "last_frame") {
                if (p.filename.empty())
                    return error_response(err_bad(p.name, "'" + p.name + "' must carry an image "
                                                          "file"), req.peer);
                gen::VideoRefMedia m;
                m.kind = p.name == "first_frame" ? gen::VideoRefMedia::FIRST_FRAME
                                                 : gen::VideoRefMedia::LAST_FRAME;
                m.name = p.name;
                m.filename = p.filename;
                m.content_type = p.content_type;
                m.data = p.data;
                keys.push_back(std::move(m));
                continue;
            }
            if (!p.filename.empty()) {
                gen::VideoRefMedia m;
                if (!parse_ref_name(p.name, &m.kind, &m.index))
                    return error_response(err_bad(p.name, "'" + p.name + "' takes text, not a "
                                                          "file"), req.peer);
                m.name = p.name;
                m.filename = p.filename;
                m.content_type = p.content_type;
                m.data = p.data;
                refs.push_back(std::move(m));
                continue;
            }
            if (utf8_valid_prefix(p.data) != p.data.size())
                return error_response(err_bad(p.name, "expected valid UTF-8"), req.peer);
            json v = p.data;
            if (p.name == "target" || p.name == "conditions" ||
                ((p.name == "loras" || p.name == "lora") && !p.data.empty() &&
                 (p.data[0] == '[' || p.data[0] == '{'))) {
                if (!parse_form_json(p.data, &v))
                    return error_response(err_bad(p.name, "expected JSON"), req.peer);
            }
            body[p.name] = v;
        }
    } else {
        ApiError err;
        if (parse_request_object(req.body, lim_, &body, &err) < 0)
            return error_response(err, req.peer);
    }
    if (ApiError verr; !vet_known_fields(body, {
            "model", "prompt", "seconds", "size", "input_reference", "seed", "num_inference_steps",
            "task", "target", "conditions", "user", "latent_upscale", "upscale_refine_steps",
            "sampler", "scheduler", "shift", "audio_shift", "first_frame_mode",
            "negative_prompt", "decoder", "loras", "lora", "guide_frame",
            "guidance_scale", "stg_scale", "modality_scale", "guidance_rescale",
            "audio_guidance_scale", "audio_stg_scale", "audio_modality_scale",
            "audio_guidance_rescale", "priority" }, "/v1/videos", &verr))
        return error_response(verr, req.peer);
    auto bad = [&](const char* k, const std::string& why) { return error_response(err_bad(k, why), req.peer); };
    auto has = [](const json& o, const char* k) { return has_nonnull(o, k); };
    auto number = [](const json& v, double* out) { return json_or_str_num(v, out); };

    if (!has(body, "prompt") || !body["prompt"].is_string() ||
        body["prompt"].get<std::string>().find_first_not_of(" \t\r\n") == std::string::npos)
        return bad("prompt", "the prompt is required, as a non-empty string");
    std::string prompt = body["prompt"].get<std::string>();
    /* Runtime LoRA adapters: `loras` and <lora:...> tags, which leave the prompt. */
    std::vector<std::pair<std::string, double>> loras;
    {
        std::string field, why;
        if (parse_loras(body, &prompt, &loras, &field, &why) < 0) return bad(field.c_str(), why);
        if (!loras.empty() && !opt_.gen_lora_acquire)
            return error_response(err_unsupported(field.c_str(), "this server was started without "
                                                                 "adapters (--lora, --lora-dir)"),
                                  req.peer);
    }
    if (has(body, "input_reference")) {
        /* JSON: a data URL, as a string or an image_url object. */
        std::string u;
        if (!extract_image_url(body["input_reference"], &u))
            return bad("input_reference", "a picture is a file, a data: URL, or an object with an "
                                          "image_url");
        ApiError err;
        if (decode_media_url(u, "input_reference", &ref_bytes, &err) < 0)
            return error_response(err, req.peer);
        has_ref = true;
    }
    if (has_ref && !info.image_cond)
        return error_response(err_unsupported("input_reference", takes_refs
                                              ? "this server reads reference media as ref_image_N "
                                                "file parts"
                                              : "this model makes video from text only"), req.peer);
    /* With `input_reference` the task is i2va. */
    if (has_ref && has(body, "task") && (!body["task"].is_string() ||
                                         body["task"].get<std::string>() != "i2va")) {
        ApiError e = err_unsupported("task", "a video from a picture is i2va");
        e.supported = { "i2va" };
        return error_response(e, req.peer);
    }
    /* Otherwise t2va, or what the model takes: ref2va with reference media, the keyframe tasks
     * with a video encoder. */
    bool ref2va = false;
    std::string kf_task;   /* a keyframe task named */
    if (!has_ref && has(body, "task")) {
        const std::string task = str_or(body, "task");
        if (task == "ref2va" && takes_refs) ref2va = true;
        /* The parts say which frames there are; a named task is checked against them below. */
        else if (info.max_enc_side > 0 && (task == "i2va" || task == "l2va" || task == "fl2va"))
            kf_task = task;
        else if (task != "t2va") {
            std::string what = "this server makes video from text";
            std::vector<std::string> sup{ "t2va" };
            if (info.image_cond) { what += ", from a picture"; sup.push_back("i2va"); }
            if (info.max_enc_side > 0) {
                what += ", or between keyframes";
                for (const char* k : { "i2va", "l2va", "fl2va" })
                    if (std::find(sup.begin(), sup.end(), std::string(k)) == sup.end())
                        sup.push_back(k);
            }
            if (takes_refs) { what += ", from reference media"; sup.push_back("ref2va"); }
            what += ": ";
            for (size_t i = 0; i < sup.size(); ++i) what += (i ? ", " : "") + sup[i];
            ApiError e = err_unsupported("task", what);
            e.supported = sup;
            return error_response(e, req.peer);
        }
    }
    if (has(body, "conditions") && (!body["conditions"].is_array() || !body["conditions"].empty()))
        return error_response(err_unsupported("conditions", takes_refs
                                              ? "reference media arrive as ref_* file parts; "
                                                "conditions must be empty"
                                              : "this server makes video from text only; "
                                                "conditions must be empty"), req.peer);
    /* Reference parts without task ref2va are a mistake about the task. */
    if (!refs.empty() && !ref2va)
        return bad("task", "reference files are given: send them with task ref2va, or send "
                           "none");
    if (ref2va) {
        ApiError e;
        if (validate_refs(refs, info, &e) < 0) return error_response(e, req.peer);
    }
    /* At most one keyframe of each, only with a video encoder, and with reference media only when
     * the model advertises keyframes_with_refs. */
    {
        int n_first = 0, n_last = 0;
        for (const gen::VideoRefMedia& m : keys)
            if (m.kind == gen::VideoRefMedia::FIRST_FRAME) ++n_first; else ++n_last;
        if (n_first > 1) return bad("first_frame", "at most one first_frame part");
        if (n_last > 1) return bad("last_frame", "at most one last_frame part");
        /* A keyframe's <Picture N> continues after any ref_image_1..M parts so user prompt
         * references to <Picture 1..M> stay bound to ref_image_1..M, and first_frame / last_frame
         * take <Picture M+1> / <Picture M+2> (or <Picture 1> / <Picture 2> when no ref_image_N
         * is present, with a last frame alone taking <Picture 1>). */
        int32_t n_ref_images = 0;
        for (const gen::VideoRefMedia& m : refs)
            if (m.kind == gen::VideoRefMedia::IMAGE) ++n_ref_images;
        for (gen::VideoRefMedia& m : keys)
            m.index = n_ref_images + (m.kind == gen::VideoRefMedia::LAST_FRAME && n_first ? 2 : 1);
        if (!keys.empty()) {
            if (info.max_enc_side <= 0)
                return bad("first_frame", "this model has no video encoder, so it cannot pin a "
                                          "keyframe");
            if (!refs.empty() && !info.keyframes_with_refs)
                return bad("first_frame", "a keyframe completion conditions on its pinned frames, "
                                          "not on reference media: give first_frame/last_frame or "
                                          "the ref_* parts, not both");
        }
        /* A named keyframe task carries its frames. */
        if (!kf_task.empty()) {
            if ((kf_task == "i2va" || kf_task == "fl2va") && n_first < 1)
                return bad("first_frame", "task '" + kf_task + "' pins a first frame: give a "
                                          "first_frame part");
            if ((kf_task == "l2va" || kf_task == "fl2va") && n_last < 1)
                return bad("last_frame", "task '" + kf_task + "' pins a last frame: give a "
                                         "last_frame part");
        }
    }
    /* The song guide needs the audio VAE's encoder; it goes with keyframes or reference media. */
    if (has(body, "guide_frame") && guides.empty())
        return bad("guide_frame", "guide_frame places a song guide: give a guide_audio part "
                                  "with it");
    if (!guides.empty()) {
        if (info.max_enc_samples <= 0)
            return bad("guide_audio", "this model has no audio encoder, so it cannot pin a song "
                                      "guide");
        if (guides[0].data.empty()) return bad("guide_audio", "'guide_audio' carries an empty file");
    }
    /* How the first frame is fitted to the video: stretched, as ComfyUI does, or `center`, scaled
     * to cover it and cropped. The last frame is always cropped, as ComfyUI does. */
    bool first_center = false;
    if (has(body, "first_frame_mode")) {
        if (!body["first_frame_mode"].is_string())
            return bad("first_frame_mode", "expected \"stretch\" (the reference's own resize) "
                                           "or \"center\" (keep the anchor's aspect, crop the "
                                           "canvas)");
        const std::string fm = body["first_frame_mode"].get<std::string>();
        if (fm.empty() || fm == "stretch")
            ;
        else if (fm == "center")
            first_center = true;
        else
            return bad("first_frame_mode", "expected \"stretch\" (the reference's own resize) "
                                           "or \"center\" (keep the anchor's aspect, crop the "
                                           "canvas)");
    }
    json target = json::object();
    if (has(body, "target")) {
        if (!body["target"].is_object()) return bad("target", "expected an object");
        target = body["target"];
        for (auto it = target.begin(); it != target.end(); ++it)
            if (it.key() != "short_edge" && it.key() != "aspect_ratio" &&
                it.key() != "duration_seconds")
                return bad("target", "'" + it.key() + "' is not a field of target");
    }

    /* ---- the size */
    int64_t W = info.default_width, H = info.default_height;
    const int64_t short_def = std::min(info.default_width, info.default_height);
    if (has(body, "size")) {
        if (!body["size"].is_string() || !parse_size(body["size"].get<std::string>(), &W, &H))
            return bad("size", "expected WIDTHxHEIGHT, e.g. " + std::to_string(info.default_width) +
                                   "x" + std::to_string(info.default_height));
        if (has(target, "aspect_ratio") || has(target, "short_edge"))
            return bad("size", "give size or target's aspect_ratio and short_edge, not both");
    } else if (has(target, "aspect_ratio") || has(target, "short_edge")) {
        double rw = (double)info.default_width, rh = (double)info.default_height;
        if (has(target, "aspect_ratio")) {
            if (!target["aspect_ratio"].is_string())
                return bad("target", "aspect_ratio is a string, w:h or auto");
            const std::string ar = target["aspect_ratio"].get<std::string>();
            if (ar != "auto" && !parse_ratio(ar, &rw, &rh))
                return bad("target", "aspect_ratio must be w:h (16:9) or auto");
        }
        int64_t se = short_def;
        if (has(target, "short_edge")) {
            double v = 0;
            if (!number(target["short_edge"], &v) || v < 1 || v != std::floor(v))
                return bad("target", "short_edge must be a positive whole number of pixels");
            /* Past this the area cap decides the canvas whatever the edge is; the clamp keeps the
             * cast defined. */
            se = (int64_t)std::min(v, 1e15);
        }
        if (!(std::max(rw, rh) <= (double)info.max_aspect * std::min(rw, rh)))
            return bad("target", "the aspect ratio may be at most " +
                                     std::to_string(info.max_aspect) + ":1 either way");
        canvas_for(rw, rh, se, info.max_area, info.size_multiple, &W, &H);
    }
    if (W % info.size_multiple || H % info.size_multiple || W < info.min_side ||
        H < info.min_side || W > info.max_area || H > info.max_area || W * H > info.max_area ||
        std::max(W, H) > info.max_aspect * std::min(W, H)) {
        int64_t sw = 0, sh = 0;
        canvas_for((double)W, (double)H, short_def, info.max_area, info.size_multiple, &sw, &sh);
        return bad("size", std::to_string(W) + "x" + std::to_string(H) + " is not a size this "
                   "model makes: sides are multiples of " + std::to_string(info.size_multiple) +
                   " from " + std::to_string(info.min_side) + ", at most " +
                   std::to_string(info.max_area) + " pixels and " +
                   std::to_string(info.max_aspect) + ":1; its canvas at that ratio is " +
                   std::to_string(sw) + "x" + std::to_string(sh));
    }

    /* ---- the length, in whole chunks */
    const double fps = (double)info.fps_num / (double)info.fps_den;
    const int64_t max_chunks = std::max(info.max_chunks, info.max_long_chunks);
    const double min_s = (double)frame_count(info, info.min_chunks) / fps;
    const double max_s = (double)frame_count(info, max_chunks) / fps;
    int64_t chunks = info.default_chunks;
    const bool has_sec = has(body, "seconds"), has_dur = has(target, "duration_seconds");
    if (has_sec && has_dur)
        return bad("seconds", "give seconds or target's duration_seconds, not both");
    /* A model with a length head chooses the length of a request that names none, or `auto`. */
    const bool auto_len = info.length_head &&
        (!(has_sec || has_dur) ||
         (has_sec && body["seconds"].is_string() && body["seconds"].get<std::string>() == "auto"));
    if (auto_len) {
        chunks = 0;
    } else if (has_sec || has_dur) {
        double sec = 0;
        if (!number(has_sec ? body["seconds"] : target["duration_seconds"], &sec) || !(sec > 0))
            return bad(has_sec ? "seconds" : "target", "the length is a positive number of seconds");
        /* Clamped so a huge request reads as past the model's longest, not as an overflow. */
        const int64_t want = (int64_t)std::min(std::ceil(sec * fps - 1e-9), 1e15);
        chunks = std::max<int64_t>(info.min_chunks,
                                   (want - info.frames_tail + info.frames_per_chunk - 1) /
                                       info.frames_per_chunk);
        if (chunks > max_chunks)
            return bad(has_sec ? "seconds" : "target",
                       "this model makes " + rad::fmt("%.2f", min_s) + " to " +
                           rad::fmt("%.2f", max_s) + " seconds");
    }
    /* The length the job reports until the model has chosen one. */
    const int64_t frames =
        frame_count(info, chunks > 0 ? chunks : info.default_chunks);
    const int64_t max_frames = frame_count(info, max_chunks);
    /* The song guide's first frame, a negative one counted from the end, as ComfyUI's frame_idx. */
    if (!guides.empty() && has(body, "guide_frame")) {
        double v = 0;
        if (!number(body["guide_frame"], &v) || v != std::floor(v) || std::fabs(v) > 1e9)
            return bad("guide_frame", "expected an integer, the video's frame the song starts at");
        if (auto_len && v < 0)
            return bad("guide_frame", "a negative guide_frame counts from the end and requires an "
                                      "explicit length (seconds)");
        const int64_t bound = auto_len ? max_frames : frames;
        const int64_t at = v < 0 ? bound + (int64_t)v : (int64_t)v;
        if (at < 0 || at >= bound)
            return bad("guide_frame", "frame " + std::to_string((int64_t)v) + " is outside the "
                                      "video's " + std::to_string(bound) + " frames: 0 to " +
                                      std::to_string(bound - 1) +
                                      (auto_len ? std::string()
                                                : ", or -1 to -" + std::to_string(bound) +
                                                      " from the end"));
        guides[0].frame = (int32_t)at;
    }

    std::unique_ptr<gen::VideoRequest> r = std::make_unique<gen::VideoRequest>();
    r->width = (int32_t)W;
    r->height = (int32_t)H;
    r->chunks = (int32_t)chunks;
    /* ---- the decoder, by name, the model's first when absent */
    std::string decoder;
    if (has(body, "decoder")) {
        if (!body["decoder"].is_string())
            return bad("decoder", "the decoder is a name");
        decoder = body["decoder"].get<std::string>();
        std::string names;
        int32_t idx = -1;
        for (size_t i = 0; i < info.decoders.size(); ++i) {
            names += (i ? ", " : "") + info.decoders[i];
            if (info.decoders[i] == decoder) idx = (int32_t)i;
        }
        if (idx < 0)
            return bad("decoder", info.decoders.empty()
                                      ? std::string("this model has one decoder and takes no name")
                                      : "this model decodes with " + names);
        if (W * H > info.decoder_max_area[(size_t)idx])
            return bad("decoder", "the " + decoder + " decoder makes frames of " +
                                      std::to_string(info.decoder_max_area[(size_t)idx]) +
                                      " pixels at most");
        r->decoder = idx;
        if (idx == 0) decoder.clear();
    }
    if (has(body, "num_inference_steps")) {
        double v = 0;
        const char* unit = info.step_evals ? " model evaluations"
                                           : " sigma grid points, the last one 0";
        const int64_t lo = info.step_evals ? 1 : 2;
        if (info.fixed_steps && (!number(body["num_inference_steps"], &v) ||
                                 v != (double)info.max_steps))
            return bad("num_inference_steps",
                       "this model runs the schedule it was trained on: " +
                           std::to_string(info.max_steps) + unit);
        if (!number(body["num_inference_steps"], &v) || v != std::floor(v) || v < lo ||
            v > (double)info.max_steps)
            return bad("num_inference_steps", "expected an integer in " + std::to_string(lo) +
                                                  ".." + std::to_string(info.max_steps) + " (" +
                                                  (unit + 1) + ")");
        r->steps = (int32_t)v;
    }
    r->sampler = info.unipc_only ? RAD_SAMPLER_UNIPC : RAD_SAMPLER_EULER;
    if (has(body, "sampler")) {
        if (!body["sampler"].is_string()) return bad("sampler", "expected a string");
        const std::string sm = body["sampler"].get<std::string>();
        if (info.unipc_only) {
            if (sm != "unipc") {
                ApiError e = err_unsupported("sampler", "this model uses the UniPC sampler");
                e.supported = { "unipc" };
                return error_response(e, req.peer);
            }
        } else if (!sm.empty()) {
            const int32_t id = gen::video_sampler_id(sm);
            if (id < 0 || !(info.samplers & (1u << id))) {
                ApiError e = err_unsupported("sampler", "'" + sm + "' is not a sampler this model "
                                                        "serves");
                e.supported = sampler_names(info);
                return error_response(e, req.peer);
            }
            r->sampler = id;
        }
    }
    if (has(body, "scheduler")) {
        if (!body["scheduler"].is_string())
            return bad("scheduler", "scheduler must be a string");
        const std::string sc = body["scheduler"].get<std::string>();
        const int32_t id = sc.empty() ? gen::VIDEO_SCHED_NORMAL : gen::video_scheduler_id(sc);
        if (id < 0 || (id != gen::VIDEO_SCHED_NORMAL && !info.schedulers)) {
            ApiError e = err_unsupported("scheduler", "'" + sc + "' is not a scheduler this model "
                                                      "serves");
            e.supported = info.schedulers ? scheduler_names() : std::vector<std::string>{ "normal" };
            return error_response(e, req.peer);
        }
        r->scheduler = id;
    }
    /* Each stream's schedule shift; any positive shift is safe, and (0, 100] refuses typos. */
    if (has(body, "shift")) {
        double v = 0;
        if (!number(body["shift"], &v) || !(v > 0.0) || v > 100.0)
            return bad("shift", "the video schedule shift: a number in (0, 100], or omit it to run "
                                "the model's trained shift " + rad::fmt("%g", info.shift_video));
        r->shift_video = v;
    }
    if (has(body, "audio_shift")) {
        if (info.channels == 0)
            return error_response(err_unsupported("audio_shift", "this model has no soundtrack"),
                                  req.peer);
        double v = 0;
        if (!number(body["audio_shift"], &v) || !(v > 0.0) || v > 100.0)
            return bad("audio_shift", "the soundtrack schedule shift: a number in (0, 100], or "
                                      "omit it to run the model's trained shift " +
                                      rad::fmt("%g", info.shift_audio));
        r->shift_audio = v;
    }
    /* ---- guidance */
    for (int i = 0; i < 8; ++i) {
        if (!has(body, kGuideFields[i])) continue;
        if (i >= 4 && info.channels == 0)
            return error_response(err_unsupported(kGuideFields[i], "this model has no soundtrack"),
                                  req.peer);
        if (!info.guidance)
            return error_response(err_unsupported(kGuideFields[i], "this model takes no guidance"),
                                  req.peer);
        if (info.guidance_cfg_only && i % 4 != 0)
            return error_response(err_unsupported(kGuideFields[i], "this model supports only classifier-free guidance"),
                                  req.peer);
        double v = 0;
        const bool rescale = i % 4 == 3;
        if (!number(body[kGuideFields[i]], &v) || !(v >= 0.0) || v > (rescale ? 1.0 : 100.0))
            return bad(kGuideFields[i], rescale ? "expected a number from 0 to 1"
                                                : "expected a number from 0 to 100");
        r->guidance[i] = v;
    }
    std::string negative = info.default_negative;
    if (has(body, "negative_prompt")) {
        if (!info.guidance)
            return error_response(err_unsupported("negative_prompt", "this model takes no "
                                                  "guidance"), req.peer);
        if (!body["negative_prompt"].is_string())
            return bad("negative_prompt", "expected a string");
        negative = body["negative_prompt"].get<std::string>();
        r->has_neg = true;
    }
    if (has(body, "latent_upscale")) {
        double v = 0;
        if (!(info.upscale_max > 0.0))
            return error_response(err_unsupported("latent_upscale", "this model has no latent "
                                                  "upscaler"), req.peer);
        if (!number(body["latent_upscale"], &v) || !(v >= 1.0) || v > info.upscale_max)
            return bad("latent_upscale", "expected a factor from 1 to " +
                                             rad::fmt("%g", info.upscale_max));
        r->upscale = v > 1.0 ? v : 0.0;
    }
    if (has(body, "upscale_refine_steps")) {
        double v = 0;
        if (r->upscale <= 1.0)
            return bad("upscale_refine_steps", "counts the steps after a latent upscale; give "
                                               "latent_upscale above 1 with it");
        if (!number(body["upscale_refine_steps"], &v) || v != std::floor(v) || v < 1 || v > 1e6)
            return bad("upscale_refine_steps", "expected a positive integer");
        r->refine = (int32_t)v;
    }
    bool seed_given = false;
    if (has(body, "seed")) {
        double v = 0;
        if (!number(body["seed"], &v) || v != std::floor(v) || std::fabs(v) >= 9.2e18)
            return bad("seed", "expected an integer");
        r->seed = (uint64_t)(int64_t)v;
        seed_given = v != -1;
    }
    if (!seed_given) r->seed = random_seed_53();
    if (has(body, "priority")) {
        double v = 0;
        if (!number(body["priority"], &v) || v != std::floor(v) || v < INT32_MIN || v > INT32_MAX)
            return bad("priority", "expected a 32-bit signed integer");
        r->priority = (int32_t)v;
    }
    r->refs = std::move(refs);
    /* The keyframes after the references, the first before the last. */
    std::stable_sort(keys.begin(), keys.end(), [](const gen::VideoRefMedia& a,
                                                  const gen::VideoRefMedia& b) {
        return a.kind < b.kind;
    });
    r->refs.insert(r->refs.end(), keys.begin(), keys.end());
    const bool has_keys = !keys.empty();
    /* The song guide last, as its kind sorts. */
    r->refs.insert(r->refs.end(), guides.begin(), guides.end());

    /* Pixels as the VAE encoders take them: RGB in 0..255, frame after frame. */
    auto pixels = [](gen::VideoRefMedia& m, const std::vector<mm::Frame>& fr) {
        m.enc_frames = (int32_t)fr.size();
        m.enc_h = fr.front().h;
        m.enc_w = fr.front().w;
        m.enc_pixels.clear();
        for (const mm::Frame& f : fr) m.enc_pixels.insert(m.enc_pixels.end(), f.rgb.begin(),
                                                          f.rgb.end());
    };

    /* A keyframe is decoded once, onto the output canvas, and that frame serves both the VAE pin
     * and the vision tower, as in ComfyUI: the tower sees the pixels that are pinned, not the file
     * at its own size. The first frame is stretched unless first_frame_mode=center, the last is
     * centre-cropped. `canvas` parallels r->refs. */
    std::vector<mm::Frame> canvas;
    if (has_keys && deps_.mm) {
        canvas.resize(r->refs.size());
        for (size_t i = 0; i < r->refs.size(); ++i) {
            gen::VideoRefMedia& m = r->refs[i];
            if (m.kind != gen::VideoRefMedia::FIRST_FRAME &&
                m.kind != gen::VideoRefMedia::LAST_FRAME)
                continue;
            std::string why;
            if (deps_.mm->encoder_image_canvas((const uint8_t*)m.data.data(), m.data.size(),
                                               (int32_t)W, (int32_t)H,
                                               m.kind == gen::VideoRefMedia::LAST_FRAME ||
                                                   first_center,
                                               &canvas[i], &why) < 0)
                return bad(m.name.c_str(), "'" + m.name + "' could not be decoded: " + why);
            pixels(m, { canvas[i] });
            /* A latent upscale's first steps pin it at their own size, prepared the same way. */
            if (r->upscale > 1.0) {
                RadVideoGenDecl geo{};   /* video_small_size reads the size multiple only */
                geo.size_multiple = info.size_multiple;
                int32_t sw = 0, sh = 0;
                gen::video_small_size(geo, r->width, r->height, r->upscale, &sw, &sh);
                mm::Frame small;
                if (deps_.mm->encoder_image_canvas((const uint8_t*)m.data.data(), m.data.size(),
                                                   sw, sh,
                                                   m.kind == gen::VideoRefMedia::LAST_FRAME ||
                                                       first_center,
                                                   &small, &why) < 0)
                    return bad(m.name.c_str(), "'" + m.name + "' could not be decoded: " + why);
                m.small_h = small.h;
                m.small_w = small.w;
                m.small_pixels.assign(small.rgb.begin(), small.rgb.end());
            }
        }
    }

    /* ---- the prompt: the template's text with special tokens, the media in ComfyUI's order, the
     * prompt without. A picture is its `<Picture N>: ` label, encoded on its own, then its
     * tokens; a video its soundtrack's `<Audio N>: ` label if it has one, then its `<Video N>: `;
     * a soundtrack its `<Audio N>: `, numbered with the videos' soundtracks. Only the pictures are
     * shown to the text encoder: videos and soundtracks reach the model through the VAEs. */
    {
        static const std::string kSlot = "{prompt}";
        const std::string& t = info.tmpl;
        const size_t p = t.find(kSlot);
        if (p == std::string::npos)
            return error_response(err_internal("the model's prompt template has no {prompt} slot"),
                                  req.peer);
        auto put = [&](std::vector<int32_t>* out, const std::string& s, bool special) {
            if (s.empty()) return;
            const auto ids = deps_.tok->encode(s, false, special);
            out->insert(out->end(), ids.begin(), ids.end());
        };
        auto render = [&](const std::string& text, std::vector<int32_t>* out) {
            put(out, t.substr(0, p), true);
            put(out, text, false);
            put(out, t.substr(p + kSlot.size()), true);
        };
        if ((ref2va || has_keys) && deps_.mm && deps_.mm->accepts(MediaKind::Image)) {
            /* Every picture (and every reference video when the tower accepts video, at 2 fps
             * with `<T.T seconds>` timestamps as ComfyUI does) is processed before any token is
             * laid down. */
            std::vector<std::shared_ptr<mm::Item>> pics;
            std::vector<std::shared_ptr<mm::Item>> vids;
            MediaOpts mo;
            mo.max_pixels = (int64_t)W * (int64_t)H;   /* scaled to the video's area */
            MediaOpts mo_vid;
            mo_vid.max_pixels = info.max_enc_side > 0
                                    ? (int64_t)info.max_enc_side * (int64_t)info.max_enc_side
                                    : (int64_t)W * (int64_t)H;
            /* A keyframe is shown to the tower as well as pinned, as its canvas frame. */
            auto anchor = [](const gen::VideoRefMedia& m) {
                return m.kind == gen::VideoRefMedia::IMAGE ||
                       m.kind == gen::VideoRefMedia::FIRST_FRAME ||
                       m.kind == gen::VideoRefMedia::LAST_FRAME;
            };
            auto keyframe = [](const gen::VideoRefMedia& m) {
                return m.kind == gen::VideoRefMedia::FIRST_FRAME ||
                       m.kind == gen::VideoRefMedia::LAST_FRAME;
            };
            const bool want_vids = ref2va && deps_.mm->accepts(MediaKind::Video);
            for (size_t i = 0; i < r->refs.size(); ++i) {
                const gen::VideoRefMedia& m = r->refs[i];
                if (anchor(m)) {
                    std::shared_ptr<mm::Item> it;
                    std::string why;
                    int rc;
                    if (keyframe(m) && !canvas.empty() && canvas[i].w > 0)
                        rc = deps_.mm->prepare_frame(canvas[i], &it, &why);
                    else {
                        const std::vector<uint8_t> bytes(m.data.begin(), m.data.end());
                        rc = deps_.mm->prepare(MediaKind::Image, bytes, mo, &it, &why);
                    }
                    if (rc < 0 || !it)
                        return bad(m.name.c_str(), "'" + m.name + "' could not be used: " + why);
                    pics.push_back(std::move(it));
                } else if (want_vids && m.kind == gen::VideoRefMedia::VIDEO) {
                    std::shared_ptr<mm::Item> it;
                    std::string why;
                    const std::vector<uint8_t> bytes(m.data.begin(), m.data.end());
                    const int rc = deps_.mm->prepare(MediaKind::Video, bytes, mo_vid, &it, &why);
                    if (rc < 0 || !it)
                        return bad(m.name.c_str(), "'" + m.name + "' could not be used: " + why);
                    vids.push_back(std::move(it));
                }
            }
            auto has_soundtrack = [&](int32_t idx) {
                for (const gen::VideoRefMedia& m : r->refs)
                    if (m.kind == gen::VideoRefMedia::VIDEO_AUDIO && m.index == idx) return true;
                return false;
            };
            put(&r->tokens, t.substr(0, p), true);
            std::shared_ptr<mm::PromptMedia> media;
            if (!pics.empty() || !vids.empty()) media = std::make_shared<mm::PromptMedia>();
            size_t i = 0;
            for (const gen::VideoRefMedia& m : r->refs) {
                if (!anchor(m)) continue;
                put(&r->tokens, "<Picture " + std::to_string(m.index) + ">: ", false);
                mm::Placed pl;
                pl.item = pics[i++];
                pl.tok = (int32_t)r->tokens.size();
                r->tokens.insert(r->tokens.end(), pl.item->expand.begin(),
                                 pl.item->expand.end());
                media->items.push_back(std::move(pl));
            }
            int audio_ord = 0;
            size_t vi = 0;
            for (const gen::VideoRefMedia& m : r->refs) {
                if (m.kind != gen::VideoRefMedia::VIDEO) continue;
                if (has_soundtrack(m.index))
                    put(&r->tokens, "<Audio " + std::to_string(++audio_ord) + ">: ", false);
                put(&r->tokens, "<Video " + std::to_string(m.index) + ">: ", false);
                if (vi < vids.size()) {
                    mm::Placed pl;
                    pl.item = vids[vi++];
                    pl.tok = (int32_t)r->tokens.size();
                    r->tokens.insert(r->tokens.end(), pl.item->expand.begin(),
                                     pl.item->expand.end());
                    media->items.push_back(std::move(pl));
                }
            }
            for (const gen::VideoRefMedia& m : r->refs) {
                if (m.kind != gen::VideoRefMedia::AUDIO) continue;
                put(&r->tokens, "<Audio " + std::to_string(++audio_ord) + ">: ", false);
            }
            if (media) { media->layout(); r->media = std::move(media); }
            put(&r->tokens, prompt, false);
            put(&r->tokens, t.substr(p + kSlot.size()), true);
        } else {
            render(prompt, &r->tokens);
        }
        if ((int64_t)r->tokens.size() > info.max_text)
            return bad("prompt", "the prompt" + std::string((ref2va || has_keys)
                                                                ? " with its media" : "") +
                                     " is " + std::to_string(r->tokens.size()) +
                                     " tokens; this model takes at most " +
                                     std::to_string(info.max_text));
        if (info.guidance) {
            render(negative, &r->neg_tokens);
            if ((int64_t)r->neg_tokens.size() > info.max_text)
                return bad("negative_prompt", "the negative prompt is " +
                                                  std::to_string(r->neg_tokens.size()) +
                                                  " tokens; this model takes at most " +
                                                  std::to_string(info.max_text));
        }
    }

    /* ---- the first frame, at the size the first steps run at */
    if (has_ref) {
        int32_t fw = r->width, fh = r->height;
        if (r->upscale > 1.0) {
            RadVideoGenDecl geo{};   /* video_small_size reads the size multiple only */
            geo.size_multiple = info.size_multiple;
            gen::video_small_size(geo, r->width, r->height, r->upscale, &fw, &fh);
        }
        mm::Frame f;
        std::string why;
        if (mm::decode_image(ref_bytes.data(), ref_bytes.size(), kMaxSourcePixels, &f, &why) < 0)
            return bad("input_reference", "the picture could not be read: " + why);
        if (info.image_crf > 0) {
            mm::Frame rt;
            const int e = mm::h264_roundtrip(f, info.image_crf, &rt, &why);
            if (e < 0) {
                ApiError err = err_bad("input_reference", "the picture could not be prepared: " + why);
                /* A build without an H.264 codec cannot prepare one at all: 501, not a transient 503. */
                if (e != RAD_E_INVAL) { err.status = e == RAD_E_UNSUPPORTED ? 501 : 503; err.type = "server_error"; }
                return error_response(err, req.peer);
            }
            f = std::move(rt);
        }
        mm::FrameRGBA a, sized;
        a.w = f.w;
        a.h = f.h;
        a.rgba.resize((size_t)f.w * f.h * 4);
        for (size_t i = 0, n = (size_t)f.w * f.h; i < n; ++i) {
            std::memcpy(&a.rgba[4 * i], &f.rgb[3 * i], 3);
            a.rgba[4 * i + 3] = 255;
        }
        mm::resize_bilinear_rgba(a, fw, fh, &sized);
        r->image.resize((size_t)fw * fh * 3);
        for (size_t i = 0, n = (size_t)fw * fh; i < n; ++i)
            std::memcpy(&r->image[3 * i], &sized.rgba[4 * i], 3);
    }

    /* ---- every reference as its VAE encoder takes it (the keyframes are done above): pictures and
     * video frames fitted to the encoder's bounds, soundtracks at the model's rate, at most the
     * encoder's: the song guide in stereo as ComfyUI's guide takes it (a mono song copied to both
     * channels), the reference soundtracks mono, one copy a channel. The driver pads both to the
     * encoders' clips and hops. */
    if ((ref2va || !keys.empty() || !guides.empty()) && deps_.mm) {
        for (gen::VideoRefMedia& m : r->refs) {
            std::string why;
            const uint8_t* p = (const uint8_t*)m.data.data();
            const size_t   n = m.data.size();
            std::vector<mm::Frame> fr(1);
            int st = 0;
            if (m.kind == gen::VideoRefMedia::FIRST_FRAME || m.kind == gen::VideoRefMedia::LAST_FRAME)
                continue;
            const int32_t enc_align = (int32_t)std::max(info.enc_ratio, info.size_multiple);
            const int64_t img_enc_side = info.max_enc_image_side > 0
                                             ? info.max_enc_image_side
                                             : info.max_enc_side;
            if (m.kind == gen::VideoRefMedia::IMAGE)
                st = deps_.mm->encoder_image(p, n, enc_align,
                                             (int32_t)img_enc_side, &fr[0], &why);
            else if (m.kind == gen::VideoRefMedia::VIDEO)
                st = deps_.mm->encoder_video(p, n, enc_align,
                                             (int32_t)info.max_enc_side,
                                             (int32_t)info.max_enc_frames, &fr, &why);
            else {
                const int32_t ch = (int32_t)info.channels;
                const int32_t got =
                    m.kind == gen::VideoRefMedia::GUIDE_AUDIO ? std::max(ch, 1) : 1;
                int64_t max_samples = info.max_enc_samples;
                if (m.kind == gen::VideoRefMedia::GUIDE_AUDIO &&
                    info.max_long_chunks > info.max_chunks &&
                    info.fps_num > 0 && info.sample_rate > 0) {
                    const int64_t guide_frames = auto_len ? max_frames : frames;
                    const int64_t need =
                        (guide_frames * info.fps_den * info.sample_rate + info.fps_num - 1) /
                        info.fps_num;
                    if (need > max_samples) max_samples = need;
                }
                std::vector<float> s;
                if (deps_.mm->encoder_audio(p, n, (int32_t)info.sample_rate, got,
                                            max_samples, &s, &why) < 0 || s.empty())
                    return bad(m.name.c_str(), "'" + m.name + "' could not be decoded: " + why);
                m.enc_channels = ch;
                m.enc_n = (int64_t)s.size() / got;
                m.enc_samples.clear();
                for (int32_t c = 0; c < ch; c += got)   /* `got` channels a copy */
                    m.enc_samples.insert(m.enc_samples.end(), s.begin(), s.end());
                continue;
            }
            if (st < 0 || fr.empty())
                return bad(m.name.c_str(), "'" + m.name + "' could not be decoded: " + why);
            pixels(m, fr);
        }
    }

    /* ---- admitted and queued: the job holds its place until its file is written */
    if (!loras.empty() || opt_.gen_lora_merge) {
        std::string why, note;
        int s = RAD_E_FULL;
        if (opt_.gen_lora_merge) {
            /* --lora-merge: queue waiters by priority on a condvar instead of polling blindly. */
            struct AdapterTurn {
                Server* s;
                std::list<int>::iterator at;
                AdapterTurn(Server* srv, int priority) : s(srv) {
                    std::lock_guard lock(s->image_adapter_mutex_);
                    auto pos = s->image_adapter_waiters_.begin();
                    while (pos != s->image_adapter_waiters_.end() && *pos >= priority) ++pos;
                    at = s->image_adapter_waiters_.insert(pos, priority);
                }
                ~AdapterTurn() {
                    std::lock_guard lock(s->image_adapter_mutex_);
                    s->image_adapter_waiters_.erase(at);
                    s->image_adapter_turn_.notify_all();
                }
                int take(const std::vector<std::pair<std::string, double>>& req_loras,
                         gen::VideoRequest* vr, std::string* note_out, std::string* why_out) {
                    std::unique_lock lock(s->image_adapter_mutex_);
                    if (at == s->image_adapter_waiters_.begin()) {
                        lock.unlock();
                        const int st = s->opt_.gen_lora_acquire(req_loras, &vr->lora_slot,
                                                                &vr->lora_hold, note_out, why_out);
                        if (st != RAD_E_FULL) return st;
                        lock.lock();
                    }
                    s->image_adapter_turn_.wait_for(lock, std::chrono::milliseconds(50));
                    return RAD_E_FULL;
                }
            };
            AdapterTurn turn(this, r->priority);
            do {
                if (req.peer_gone()) return client_closed();
                if (stopping_.load())
                    return error_response(err_overloaded("server stopping"), req.peer);
                s = turn.take(loras, r.get(), &note, &why);
            } while (s == RAD_E_FULL);
        } else {
            s = opt_.gen_lora_acquire(loras, &r->lora_slot, &r->lora_hold, &note, &why);
        }
        if (s < 0) return error_response(err_lora_acquire(s, why), req.peer);
    }
    if (auto no = admit(1, req.peer)) return *no;
    AdmissionGuard admission(this);
    auto j = std::make_shared<VideoJob>();
    j->id = random_id("video_");
    j->model = opt_.model_id;
    j->prompt = prompt;
    j->seconds = auto_len ? std::string("auto") : rad::fmt("%.2f", (double)frames / fps);
    j->size = std::to_string(W) + "x" + std::to_string(H);
    j->created_at = unix_now();
    j->seed = r->seed;
    j->sampler = r->sampler;
    j->scheduler = r->scheduler;
    j->shift_video = r->shift_video;
    j->shift_audio = r->shift_audio;
    for (const gen::VideoRefMedia& m : r->refs) j->refs.push_back(m.name);
    if (ref2va) j->task = "ref2va";
    else if (keys.size() == 2) j->task = "fl2va";
    else if (!keys.empty())
        j->task = keys[0].kind == gen::VideoRefMedia::FIRST_FRAME ? "i2va" : "l2va";
    else if (!guides.empty()) j->task = "t2va";
    j->ticket = std::make_shared<gen::VideoTicket>();
    r->ticket = j->ticket;
    const int64_t n_tok = (int64_t)r->tokens.size();
    const int32_t steps = r->steps;
    j->guided = info.guidance;
    j->cfg_only = info.guidance_cfg_only;
    j->has_soundtrack = info.channels > 0;
    for (int i = 0; i < 8; ++i)
        j->guidance[i] = std::isnan(r->guidance[i]) ? info.guidance_default[i] : r->guidance[i];
    j->has_negative = info.guidance && (j->guidance[0] != 1.0 || (j->has_soundtrack && j->guidance[4] != 1.0));
    if (j->has_negative) j->negative = negative;
    j->from_image = !r->image.empty();
    j->decoder = decoder;
    const double upscale = r->upscale;
    auto model_lease = deps_.front ? deps_.front->hold_active_job(this) : nullptr;
    {
        std::string w;
        const int s = deps_.videos->submit(std::move(r), &w);
        if (s < 0) {
            ApiError e = err_bad("", w.empty() ? std::string(rad_strerror(s)) : w);
            if (s != RAD_E_INVAL) { e.status = 503; e.type = "server_error"; }
            return error_response(e, req.peer);
        }
    }
    const gen::VideoTicket& tk = *j->ticket;
    const int32_t tk_refine = tk.refine.load(std::memory_order_acquire);
    const int32_t tk_sw     = tk.small_width.load(std::memory_order_acquire);
    const int32_t tk_sh     = tk.small_height.load(std::memory_order_acquire);
    const int32_t tk_steps  = tk.steps.load(std::memory_order_acquire);
    const int32_t tk_wins   = tk.windows.load(std::memory_order_acquire);
    if (tk_refine > 0) {
        j->upscale = upscale;
        j->refine = tk_refine;
        j->upscale_from = std::to_string(tk_sw) + "x" + std::to_string(tk_sh);
    }
    RAD_INFO("video %s: %s, %s, %lld prompt tokens, %d steps%s%s, seed=%llu",
             j->id.c_str(), j->size.c_str(),
             auto_len ? "the length the model chooses"
                      : rad::fmt("%lld frames (%s s)", (long long)frames, j->seconds.c_str()).c_str(),
             (long long)n_tok, steps > 0 ? steps : (int)tk_steps,
             tk_wins > 1
                 ? rad::fmt(" over %d windows, %d in all%s", (int)tk_wins, (int)tk_steps,
                            tk_refine > 0 ? rad::fmt(" (the first window upscaled from %dx%d for "
                                                     "its last %d)", (int)tk_sw, (int)tk_sh,
                                                     (int)tk_refine).c_str()
                                          : "").c_str()
             : tk_refine > 0 ? rad::fmt(" (the first %d at %dx%d, upscaled for the last %d)",
                                        (int)(tk_steps - tk_refine), (int)tk_sw,
                                        (int)tk_sh, (int)tk_refine).c_str()
                             : "",
             j->refs.empty() ? "" : rad::fmt(", %zu reference parts", j->refs.size()).c_str(),
             (unsigned long long)j->seed);
    ThreadJoiner to_join;
    json reply;
    {
        std::unique_lock<std::mutex> lk(videos_m_);
        to_join.threads = sweep_videos_locked(unix_now());
        videos_.push_back(j);
        if (deps_.background) deps_.background->fetch_add(1);
        try {
            j->worker = std::thread([this, j, model_lease = std::move(model_lease)]() mutable {
                video_work(j);
                if (deps_.background) deps_.background->fetch_sub(1);
                model_lease.reset();
            });
        } catch (const std::exception& e) {
            /* No worker will ever finish the job: take it back out, as it was never queued. */
            j->ticket->cancel.store(true);
            videos_.pop_back();
            if (deps_.background) deps_.background->fetch_sub(1);
            lk.unlock();
            to_join.join();
            return error_response(err_overloaded(std::string("the job's thread could not be "
                                                             "started: ") + e.what()), req.peer);
        }
        reply = video_json(*j);
    }
    admission.release();
    to_join.join();
    return HttpResponse::json_body(200, json_dump(reply));
}

/* The job's thread. Progress is the steps' share of 90, then the frames' of the last 10. */
void Server::video_work(std::shared_ptr<VideoJob> j) {
    gen::VideoTicket& t = *j->ticket;
    const VideoGenInfo& info = deps_.videos->info();
    mm::Mp4Writer mp4;
    std::string why;
    int st = mp4.open(t.width, t.height, info.fps_num, info.fps_den, t.sample_rate, t.channels,
                      &why);
    int32_t frames = 0;
    bool aborted = false;
    while (st >= 0) {
        gen::VideoEvent e;
        bool to = false;
        if (!t.next(&e, 500, &to)) {
            if (!to) break;
            if (stopping_.load()) {
                t.cancel.store(true);
                aborted = true;
                break;
            }
            continue;
        }
        if (e.kind == gen::VideoEvent::STEP) {
            const int64_t now = std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
            const int32_t steps_total = t.steps.load(std::memory_order_acquire);
            const int32_t frames_total = t.frames.load(std::memory_order_acquire);
            std::lock_guard<std::mutex> lk(videos_m_);
            j->status = "in_progress";
            j->steps_done = e.steps_done;
            j->steps_total = steps_total;
            j->phase = e.steps_done < steps_total ? "sampling" : "decoding";
            const int sp = steps_total > 0 ? (int)(90LL * e.steps_done / steps_total) : 0;
            const int fp = frames_total > 0 ? (int)(10LL * frames / frames_total) : 0;
            j->progress = std::min(99, sp + fp);
            if (!j->step_ns0) j->step_ns0 = now;
            /* A line a step, its rate the mean since the first step, so the eta of an upscaled
             * video, whose small steps are faster, is an estimate. */
            const double el = (double)(now - j->step_ns0) / 1e9;
            const double per = e.steps_done > 1 ? el / (e.steps_done - 1) : 0.0;
            if (per > 0)
                RAD_INFO("video %s: step %d/%d, %.2f s/step, eta %.0f s",
                         j->id.c_str(), e.steps_done, steps_total, per,
                         per * (double)(steps_total - e.steps_done));
            else
                RAD_INFO("video %s: step %d/%d", j->id.c_str(), e.steps_done, steps_total);
        } else if (e.kind == gen::VideoEvent::LENGTH) {
            std::lock_guard<std::mutex> lk(videos_m_);
            j->seconds = rad::fmt("%.2f", (double)e.n * info.fps_den / info.fps_num);
        } else if (e.kind == gen::VideoEvent::AUDIO) {
            if (t.channels > 0)
                st = mp4.add_audio(e.samples.data(), (int64_t)e.samples.size() / t.channels, &why);
        } else if (e.kind == gen::VideoEvent::FRAMES) {
            if (e.first == 0 && e.n > 0) {
                auto first_frame = std::make_shared<std::vector<uint8_t>>(
                    e.rgb.begin(), e.rgb.begin() + (size_t)t.width * t.height * 3);
                std::shared_ptr<const std::vector<uint8_t>> thumb;
                if (!first_frame->empty() && t.width > 0 && t.height > 0) {
                    auto enc = std::make_shared<std::vector<uint8_t>>();
                    std::string tw;
                    if (mm::encode_image(first_frame->data(), t.width, t.height, 3, "webp", 90,
                                         enc.get(), &tw) >= 0)
                        thumb = std::move(enc);
                }
                std::lock_guard<std::mutex> lk(videos_m_);
                j->first = std::move(first_frame);
                j->thumb_webp = std::move(thumb);
                j->w = t.width;
                j->h = t.height;
            }
            st = mp4.add_frames(e.rgb.data(), e.n, &why);
            frames += e.n;
            const int32_t steps_total = t.steps.load(std::memory_order_acquire);
            const int32_t frames_total = t.frames.load(std::memory_order_acquire);
            std::lock_guard<std::mutex> lk(videos_m_);
            const int sp = steps_total > 0 ? (int)(90LL * j->steps_done / steps_total) : 90;
            const int fp = frames_total > 0 ? (int)(10LL * frames / frames_total) : 0;
            j->progress = std::min(99, sp + fp);
        }
    }
    if (st < 0) t.cancel.store(true);
    if (aborted || st < 0) drain_cancelled_ticket(t, 60000);
    std::string file;
    if (st >= 0 && !aborted && t.status() >= 0 && frames == t.frames) {
        {
            std::lock_guard<std::mutex> lk(videos_m_);
            j->phase = "encoding";
        }
        st = mp4.finish(&file, &why);
    }
    std::shared_ptr<const std::string> mp4_out;
    if (st >= 0 && !aborted && t.status() >= 0 && frames == t.frames)
        mp4_out = std::make_shared<const std::string>(std::move(file));
    release(1);

    std::lock_guard<std::mutex> lk(videos_m_);
    const int64_t now = unix_now();
    j->phase.clear();
    if (mp4_out) {
        j->status = "completed";
        j->progress = 100;
        j->completed_at = now;
        j->expires_at = now + opt_.video_ttl_s;
        j->mp4 = std::move(mp4_out);
        auto sec = [](int64_t a, int64_t b) { return (double)(b - a) / 1e9; };
        const std::string steps = t.t_upscaled_ns > 0
            ? rad::fmt("small steps %.1f s, upscale %.2f s, full steps %.1f s",
                       sec(t.t_cond_ns, t.t_small_ns), sec(t.t_small_ns, t.t_upscaled_ns),
                       sec(t.t_upscaled_ns, t.t_denoised_ns))
            : rad::fmt("steps %.1f s", sec(t.t_cond_ns, t.t_denoised_ns));
        RAD_INFO("video %s: completed, %.1f MB (%s), %.1f s: queue and prompt %.1f s, %s, "
                 "decode %.1f s", j->id.c_str(), (double)j->mp4->size() / 1e6,
                 mp4.video_encoder().c_str(), sec(t.t_submit_ns, t.t_done_ns),
                 sec(t.t_submit_ns, t.t_cond_ns), steps.c_str(), sec(t.t_denoised_ns, t.t_done_ns));
    } else {
        j->status = "failed";
        j->failed = true;
        j->completed_at = now;
        if (st < 0) {
            j->err_code = "encoding_failed";
            j->err_message = "the video could not be written: " + why;
        } else if (aborted || t.status() == RAD_E_CANCELLED) {
            j->err_code = "cancelled";
            j->err_message = aborted ? "this model is stopping" : "the video was cancelled";
        } else {
            j->err_code = t.status() == RAD_E_INVAL ? "invalid_request" : "generation_failed";
            j->err_message = t.why().empty() ? std::string(rad_strerror(t.status())) : t.why();
        }
        RAD_WARN("video %s: failed: %s", j->id.c_str(), j->err_message.c_str());
    }
    j->worker_done = true;
    /* A finished job no longer changes, so it can be read without this server, which may be gone
     * by the time its client comes for it. */
    if (deps_.front && !j->deleted.load())
        deps_.front->keep_job(j->id, j->expires_at ? j->expires_at : now + opt_.video_ttl_s,
                              opt_.max_videos, [j](const HttpRequest& q) -> HttpResponse {
            if (q.method == "DELETE") {
                j->deleted.store(true);
                return video_deleted(j->id);
            }
            if (q.path.size() > 8 && q.path.compare(q.path.size() - 8, 8, "/content") == 0) {
                HttpResponse res;
                ApiError e;
                if (video_content(*j, q, &res, &e)) return res;
                return HttpResponse::json_body(e.status, error_body(q.path, e.status, e.type.c_str(), e.message));
            }
            return HttpResponse::json_body(200, json_dump(video_json(*j)));
        }, "/v1/videos/");
}

std::vector<std::thread> Server::sweep_videos_locked(int64_t now) {
    std::vector<std::thread> to_join;
    /* Deleted jobs whose threads are done are collected for joining outside videos_m_. */
    for (size_t i = 0; i < videos_gone_.size();) {
        if (!videos_gone_[i]->worker_done) { ++i; continue; }
        if (videos_gone_[i]->worker.joinable())
            to_join.push_back(std::move(videos_gone_[i]->worker));
        videos_gone_.erase(videos_gone_.begin() + (std::ptrdiff_t)i);
    }
    /* Expired files go first, then the oldest finished jobs past the count. A running job is
     * never dropped here: it holds an admission place and its thread. */
    auto drop = [&](size_t i) {
        if (videos_[i]->worker.joinable()) to_join.push_back(std::move(videos_[i]->worker));
        videos_.erase(videos_.begin() + (std::ptrdiff_t)i);
    };
    for (size_t i = 0; i < videos_.size();) {
        const VideoJob& j = *videos_[i];
        const bool done = j.status == "completed" || j.status == "failed";
        const bool expired = (j.expires_at > 0 && j.expires_at <= now) ||
                             (j.failed && j.completed_at + opt_.video_ttl_s <= now);
        if (done && (j.deleted.load() || expired)) drop(i);
        else ++i;
    }
    int64_t finished = 0;
    for (const auto& j : videos_) finished += j->status == "completed" || j->status == "failed";
    for (size_t i = 0; i < videos_.size() && finished > opt_.max_videos;) {
        const VideoJob& j = *videos_[i];
        if (j.status == "completed" || j.status == "failed") {
            drop(i);
            --finished;
        } else {
            ++i;
        }
    }
    return to_join;
}

void Server::stop_videos() {
    std::vector<std::shared_ptr<VideoJob>> all;
    ThreadJoiner to_join;
    {
        std::lock_guard<std::mutex> lk(videos_m_);
        all = videos_;
        all.insert(all.end(), videos_gone_.begin(), videos_gone_.end());
        for (auto& j : all) {
            j->ticket->cancel.store(true);
            if (j->worker.joinable()) to_join.threads.push_back(std::move(j->worker));
        }
    }
    to_join.join();
}

/* The video object, OpenAI's shape. */
json Server::video_json(const VideoJob& j) {
    json o;
    o["id"] = j.id;
    o["object"] = "video";
    o["model"] = j.model;
    o["status"] = j.status;
    o["progress"] = j.progress;
    if (j.steps_total > 0) {
        o["steps_done"] = j.steps_done;
        o["steps_total"] = j.steps_total;
    }
    if (!j.phase.empty()) o["phase"] = j.phase;
    o["created_at"] = j.created_at;
    o["completed_at"] = j.completed_at ? json(j.completed_at) : json(nullptr);
    o["expires_at"] = j.expires_at ? json(j.expires_at) : json(nullptr);
    o["prompt"] = j.prompt;
    o["seconds"] = j.seconds;
    o["size"] = j.size;
    o["seed"] = j.seed;
    o["sampler"] = gen::video_sampler_name(j.sampler);
    if (j.scheduler != gen::VIDEO_SCHED_NORMAL)
        o["scheduler"] = gen::video_scheduler_name(j.scheduler);
    if (j.shift_video > 0.0) o["shift"] = j.shift_video;
    if (j.shift_audio > 0.0) o["audio_shift"] = j.shift_audio;
    if (j.refine > 0) {
        o["latent_upscale"] = j.upscale;
        o["upscale_refine_steps"] = j.refine;
        o["upscale_from"] = j.upscale_from;
    }
    if (!j.refs.empty()) {
        o["task"] = j.task;
        o["refs"] = j.refs;
    }
    if (j.guided) {
        for (int i = 0; i < (j.has_soundtrack ? 8 : 4); ++i)
            if (!j.cfg_only || i % 4 == 0) o[kGuideFields[i]] = j.guidance[i];
        if (j.has_negative) o["negative_prompt"] = j.negative;
    }
    if (j.from_image) o["input_reference"] = true;
    if (!j.decoder.empty()) o["decoder"] = j.decoder;
    o["remixed_from_video_id"] = nullptr;
    if (j.failed) {
        json e;
        e["code"] = j.err_code;
        e["message"] = j.err_message;
        o["error"] = e;
    } else {
        o["error"] = nullptr;
    }
    return o;
}

HttpResponse Server::handle_video_get(const HttpRequest& req) {
    if (!deps_.videos && !deps_.restoration)
        return error_response(err_not_implemented("/v1/videos requires a video generation model"),
                              req.peer);
    const std::string id = req.param("id");
    ThreadJoiner to_join;
    std::optional<json> found;
    {
        std::lock_guard<std::mutex> lk(videos_m_);
        to_join.threads = sweep_videos_locked(unix_now());
        for (const auto& j : videos_)
            if (j->id == id && !j->deleted.load()) {
                found = video_json(*j);
                break;
            }
    }
    to_join.join();
    if (found) return HttpResponse::json_body(200, json_dump(*found));
    return error_response(err_not_found("id", "no video '" + id + "'; it may have expired"),
                          req.peer);
}

bool Server::holds_video(const std::string& id) {
    ThreadJoiner to_join;
    bool held = false;
    {
        std::lock_guard<std::mutex> lk(videos_m_);
        to_join.threads = sweep_videos_locked(unix_now());
        for (const auto& j : videos_)
            if (j->id == id && !j->deleted.load()) { held = true; break; }
    }
    to_join.join();
    return held;
}

HttpResponse Server::handle_video_list(const HttpRequest& req) {
    if (!deps_.videos && !deps_.restoration)
        return error_response(err_not_implemented("/v1/videos requires a video generation model"),
                              req.peer);
    int64_t limit = 20;
    if (auto it = req.query.find("limit"); it != req.query.end()) {
        char* e = nullptr;
        limit = std::strtoll(it->second.c_str(), &e, 10);
        if (*e || limit < 1 || limit > 100)
            return error_response(err_bad("limit", "expected an integer in 1..100"), req.peer);
    }
    const auto ord = req.query.find("order");
    const bool asc = ord != req.query.end() && ord->second == "asc";
    if (ord != req.query.end() && ord->second != "asc" && ord->second != "desc")
        return error_response(err_bad("order", "expected asc or desc"), req.peer);
    const auto after = req.query.find("after");
    ThreadJoiner to_join;
    json o;
    bool bad_after = false;
    {
        std::lock_guard<std::mutex> lk(videos_m_);
        to_join.threads = sweep_videos_locked(unix_now());
        std::vector<std::shared_ptr<VideoJob>> v = videos_;
        if (!asc) std::reverse(v.begin(), v.end());
        size_t at = 0;
        if (after != req.query.end()) {
            while (at < v.size() && v[at]->id != after->second) ++at;
            if (at == v.size()) bad_after = true;
            else ++at;
        }
        if (!bad_after) {
            json data = json::array();
            for (size_t i = at; i < v.size() && (int64_t)data.size() < limit; ++i)
                data.push_back(video_json(*v[i]));
            o["object"] = "list";
            o["data"] = std::move(data);
            o["first_id"] = o["data"].empty() ? json(nullptr) : o["data"].front()["id"];
            o["last_id"] = o["data"].empty() ? json(nullptr) : o["data"].back()["id"];
            o["has_more"] = at + o["data"].size() < v.size();
        }
    }
    to_join.join();
    if (bad_after)
        return error_response(err_bad("after", "no video '" + after->second + "'"), req.peer);
    return HttpResponse::json_body(200, json_dump(o));
}

HttpResponse Server::handle_video_delete(const HttpRequest& req) {
    if (!deps_.videos && !deps_.restoration)
        return error_response(err_not_implemented("/v1/videos requires a video generation model"),
                              req.peer);
    const std::string id = req.param("id");
    ThreadJoiner to_join;
    bool found = false;
    {
        std::lock_guard<std::mutex> lk(videos_m_);
        std::shared_ptr<VideoJob> j;
        for (size_t i = 0; i < videos_.size(); ++i)
            if (videos_[i]->id == id && !videos_[i]->deleted.load()) {
                j = videos_[i];
                videos_.erase(videos_.begin() + (std::ptrdiff_t)i);
                break;
            }
        if (j) {
            found = true;
            /* A running job is cancelled, and its thread ends once the driver has seen that (at its next
             * pass, which may be seconds away); it is joined then. */
            j->ticket->cancel.store(true);
            j->deleted.store(true);
            videos_gone_.push_back(j);
            to_join.threads = sweep_videos_locked(unix_now());
        }
    }
    to_join.join();
    if (!found) return error_response(err_not_found("id", "no video '" + id + "'"), req.peer);
    return video_deleted(id);
}

HttpResponse Server::video_deleted(const std::string& id) {
    json o;
    o["id"] = id;
    o["object"] = "video.deleted";
    o["deleted"] = true;
    return HttpResponse::json_body(200, json_dump(o));
}

bool Server::video_content(const VideoJob& j, const HttpRequest& req, HttpResponse* res, ApiError* err) {
    std::string variant = "video";
    if (auto it = req.query.find("variant"); it != req.query.end()) variant = it->second;
    if (variant != "video" && variant != "thumbnail") {
        *err = err_unsupported("variant", "this server gives the video or its thumbnail");
        err->supported = { "video", "thumbnail" };
        return false;
    }
    if (variant == "thumbnail") {
        if (j.thumb_webp && !j.thumb_webp->empty()) {
            res->content_type = "image/webp";
            res->body.assign((const char*)j.thumb_webp->data(), j.thumb_webp->size());
            return true;
        }
        if (!j.first || j.first->empty()) {
            *err = err_bad("id", "video '" + j.id + "' has no frames yet");
            return false;
        }
        std::vector<uint8_t> file;
        std::string why;
        if (mm::encode_image(j.first->data(), j.w, j.h, 3, "webp", 90, &file, &why) < 0) {
            *err = err_internal("the thumbnail could not be encoded: " + why);
            return false;
        }
        res->content_type = "image/webp";
        res->body.assign((const char*)file.data(), file.size());
        return true;
    }
    if (j.status != "completed" || !j.mp4) {
        *err = err_bad("id", "video '" + j.id + "' is " + j.status +
                                 (j.failed ? ": " + j.err_message : ""));
        return false;
    }
    res->content_type = "video/mp4";
    res->body = *j.mp4;
    return true;
}

HttpResponse Server::handle_video_content(const HttpRequest& req) {
    if (!deps_.videos && !deps_.restoration)
        return error_response(err_not_implemented("/v1/videos requires a video generation model"),
                              req.peer);
    const std::string id = req.param("id");
    std::string variant = "video";
    if (auto it = req.query.find("variant"); it != req.query.end()) variant = it->second;
    if (variant != "video" && variant != "thumbnail") {
        ApiError e = err_unsupported("variant", "this server gives the video or its thumbnail");
        e.supported = { "video", "thumbnail" };
        return error_response(e, req.peer);
    }
    ThreadJoiner to_join;
    std::shared_ptr<VideoJob> job;
    std::string status, err_message;
    bool failed = false;
    std::shared_ptr<const std::string> mp4;
    std::shared_ptr<const std::vector<uint8_t>> first, thumb;
    int32_t w = 0, h = 0;
    {
        std::lock_guard<std::mutex> lk(videos_m_);
        to_join.threads = sweep_videos_locked(unix_now());
        for (const auto& j : videos_)
            if (j->id == id && !j->deleted.load()) {
                job = j;
                status = j->status;
                failed = j->failed;
                err_message = j->err_message;
                mp4 = j->mp4;
                first = j->first;
                thumb = j->thumb_webp;
                w = j->w;
                h = j->h;
                break;
            }
    }
    to_join.join();
    if (!job)
        return error_response(err_not_found("id", "no video '" + id + "'; it may have expired"),
                              req.peer);
    if (variant == "thumbnail") {
        if (thumb && !thumb->empty()) {
            HttpResponse res;
            res.content_type = "image/webp";
            res.body.assign((const char*)thumb->data(), thumb->size());
            return res;
        }
        if (!first || first->empty())
            return error_response(err_bad("id", "video '" + id + "' has no frames yet"), req.peer);
        std::vector<uint8_t> file;
        std::string why;
        if (mm::encode_image(first->data(), w, h, 3, "webp", 90, &file, &why) < 0)
            return error_response(err_internal("the thumbnail could not be encoded: " + why),
                                  req.peer);
        HttpResponse res;
        res.content_type = "image/webp";
        res.body.assign((const char*)file.data(), file.size());
        return res;
    }
    if (status != "completed" || !mp4)
        return error_response(err_bad("id", "video '" + id + "' is " + status +
                                                (failed ? ": " + err_message : "")), req.peer);
    HttpResponse res;
    res.content_type = "video/mp4";
    res.body = *mp4;
    return res;
}

/* POST /v1/videos on a restoration model that declares clips: the clip in `input_reference` (a
 * constant-rate MP4 or MOV, a file part or a data: URL), upscaled by `scale` (1, 2 or 4, default
 * 4) or to `size` (the clip's size times one of them), as a job the other video routes serve. Its
 * AAC-LC soundtrack is copied. `strength` is the restored frames' share over the resized clip's, 0..1
 * (default 1). `seed` is the restoration noise's (absent or -1: one is picked); a
 * prompt is accepted and ignored. A clip sent while the engine is busy is refused (429). */
HttpResponse Server::handle_restoration_video(const HttpRequest& req) {
    const RadRestorationDecl& info = deps_.restoration->info();
    if (!mm::h264_roundtrip_available())
        return error_response(err_not_implemented("this build cannot encode an H.264 video"), req.peer);
    json body = json::object();
    std::vector<uint8_t> clip_bytes;
    if (!req.form.empty()) {
        for (const FormPart& p : req.form) {
            if (p.name == "input_reference") {
                clip_bytes.assign(p.data.begin(), p.data.end());
            } else {
                if (utf8_valid_prefix(p.name) != p.name.size() ||
                    utf8_valid_prefix(p.data) != p.data.size())
                    return error_response(err_bad(p.name, "expected valid UTF-8 text"), req.peer);
                body[p.name] = p.data;
            }
        }
    } else {
        ApiError err;
        if (parse_request_object(req.body, lim_, &body, &err) < 0) return error_response(err, req.peer);
        std::string u;
        if (has_nonnull(body, "input_reference") &&
            (!extract_image_url(body["input_reference"], &u) ||
             decode_media_url(u, "input_reference", &clip_bytes, &err) < 0))
            return error_response(err.message.empty() ? err_bad("input_reference", "expected a data: URL")
                                                      : err, req.peer);
    }
    if (clip_bytes.empty())
        return error_response(err_bad("input_reference", "an upscale takes one clip"), req.peer);
    if (ApiError verr; !vet_known_fields(body, {
            "model", "prompt", "input_reference", "scale", "outscale", "strength", "size", "seed",
            "user" },
            "/v1/videos", &verr))
        return error_response(verr, req.peer);
    if (has_nonnull(body, "prompt") && !body["prompt"].is_string())
        return error_response(err_bad("prompt", "expected a string"), req.peer);
    double scale_d = 0.0, seed_d = -1.0;
    if (has_nonnull(body, "scale") && (!json_or_str_num(body["scale"], &scale_d) ||
                                       (scale_d != 1.0 && scale_d != 2.0 && scale_d != 4.0)))
        return error_response(err_bad("scale", "not a scale this model serves (1, 2, 4)"), req.peer);
    if (has_nonnull(body, "outscale"))
        return error_response(err_unsupported("outscale", "a clip is upscaled by `scale` only"), req.peer);
    double strength = 1.0;
    if (has_nonnull(body, "strength") && (!json_or_str_num(body["strength"], &strength) ||
                                          !(strength >= 0.0 && strength <= 1.0)))
        return error_response(err_bad("strength", "expected a number in [0, 1]"), req.peer);
    int64_t width = 0, height = 0;
    if (has_nonnull(body, "size") && (!body["size"].is_string() ||
                                      !parse_size(body["size"].get<std::string>(), &width, &height)))
        return error_response(err_bad("size", "expected WIDTHxHEIGHT"), req.peer);
    uint64_t seed = 0;
    if (has_nonnull(body, "seed") && (!json_or_str_num(body["seed"], &seed_d) ||
                                      seed_d != std::floor(seed_d) ||
                                      !(seed_d >= -1.0 && seed_d < 18446744073709551616.0)))
        return error_response(err_bad("seed", "expected an integer"), req.peer);
    if (seed_d >= 0.0) seed = (uint64_t)seed_d;
    else seed = random_seed_53();

    int scale = int(scale_d) ? int(scale_d) : 4;
    gen::ClipRestorationRequest r;
    std::shared_ptr<mm::AacTrack> audio;
    int fps_num = 0, fps_den = 0;
    std::string why;
    /* Decoded within the largest side any scale allows; the scale is checked against it below. */
    const int max_side = gen::restoration_max_clip_side(info);
    if (mm::open_restoration_clip(std::move(clip_bytes), gen::restoration_max_frames(info), max_side,
                                  gen::restoration_max_pixels, &r.source, &fps_num, &fps_den, &why,
                                  &audio) < 0)
        return error_response(err_bad("input_reference", why), req.peer);
    const int w = r.source->width, h = r.source->height;
    if (width && !int(scale_d))
        for (const int candidate : {1, 2, 4})
            if (w * candidate == width && h * candidate == height) scale = candidate;
    if ((width && (width != w * scale || height != h * scale)) || w * scale > max_side ||
        h * scale > max_side || (w * scale) % info.latent_scale || (h * scale) % info.latent_scale)
        return error_response(err_bad(width ? "size" : "scale",
                                      "the upscaled clip must be the clip's size times 1, 2 or 4, at most " +
                                          std::to_string(max_side) + " pixels a side and a multiple of " +
                                          std::to_string(info.latent_scale)), req.peer);
    r.factor = scale;
    r.seed = seed;
    r.strength = strength;
    r.fps = double(fps_num) / fps_den;
    r.ticket = std::make_shared<gen::VideoTicket>();

    if (auto no = admit(1, req.peer)) return *no;
    AdmissionGuard admission(this);
    auto j = std::make_shared<VideoJob>();
    j->id = random_id("video_");
    j->model = opt_.model_id;
    j->prompt = has_nonnull(body, "prompt") ? body["prompt"].get<std::string>() : "";
    j->seconds = rad::fmt("%.2f", double(r.source->frames) * fps_den / fps_num);
    j->size = std::to_string(w * scale) + "x" + std::to_string(h * scale);
    j->created_at = unix_now();
    j->seed = seed;
    j->ticket = r.ticket;
    j->status = "in_progress";
    auto model_lease = deps_.front ? deps_.front->hold_active_job(this) : nullptr;
    if (const int s = deps_.restoration->submit(std::move(r), &why); s < 0)
        return error_response(s == RAD_E_FULL || s == RAD_E_STATE ? err_overloaded(why) : err_bad("input_reference", why), req.peer);
    ThreadJoiner to_join;
    json reply;
    {
        std::unique_lock<std::mutex> lk(videos_m_);
        to_join.threads = sweep_videos_locked(unix_now());
        videos_.push_back(j);
        if (deps_.background) deps_.background->fetch_add(1);
        try {
            j->worker = std::thread([this, j, fps_num, fps_den, audio = std::move(audio),
                                     model_lease = std::move(model_lease)]() mutable {
                restoration_video_work(j, fps_num, fps_den, std::move(audio));
                if (deps_.background) deps_.background->fetch_sub(1);
                model_lease.reset();
            });
        } catch (const std::exception& e) {
            j->ticket->cancel.store(true);
            videos_.pop_back();
            if (deps_.background) deps_.background->fetch_sub(1);
            lk.unlock();
            to_join.join();
            return error_response(err_overloaded(std::string("the job's thread could not be started: ") +
                                                 e.what()), req.peer);
        }
        reply = video_json(*j);
    }
    admission.release();
    to_join.join();
    return HttpResponse::json_body(200, json_dump(reply));
}

void Server::restoration_video_work(std::shared_ptr<VideoJob> j, int fps_num, int fps_den,
                                    std::shared_ptr<mm::AacTrack> audio) {
    gen::VideoTicket& t = *j->ticket;
    gen::VideoEvent e;
    bool timed_out = false, got = false;
    std::string file, why;
    int32_t frames = 0;
    std::vector<uint8_t> first;
    mm::Mp4Writer mp4(std::move(audio));
    int st = mp4.open(t.width, t.height, fps_num, fps_den, 0, 0, &why);
    while (st >= 0) {
        got = t.next(&e, 500, &timed_out);
        if (got && e.kind == gen::VideoEvent::STEP) {
            const int32_t steps_total = t.steps.load(std::memory_order_acquire);
            std::lock_guard<std::mutex> lk(videos_m_);
            j->progress = steps_total > 0 ? int(90LL * e.steps_done / steps_total) : 0;
            j->steps_done = e.steps_done;
            j->steps_total = steps_total;
            j->phase = steps_total > 0 && e.steps_done < steps_total ? "sampling" : "decoding";
            continue;
        }
        if (got && e.kind == gen::VideoEvent::FRAMES) {
            const size_t one = (t.width > 0 && t.height > 0) ? (size_t)t.width * t.height * 3 : 0;
            if (!frames && e.n > 0 && one > 0 && e.rgb.size() >= one)
                first.assign(e.rgb.begin(), e.rgb.begin() + one);
            frames += e.n;
            st = mp4.add_frames(e.rgb.data(), e.n, &why);
            continue;
        }
        if (!timed_out || stopping_.load()) break;
    }
    const bool stopped = st >= 0 && timed_out;
    if (st < 0 || stopped) t.cancel.store(true);
    if (!t.finished()) drain_cancelled_ticket(t, 60000);
    const bool whole = st >= 0 && !stopped && t.status() >= 0 && frames == t.frames;
    if (whole) {
        {
            std::lock_guard<std::mutex> lk(videos_m_);
            j->phase = "encoding";
        }
        st = mp4.finish(&file, &why);
    }
    std::shared_ptr<const std::string> mp4_out;
    std::shared_ptr<const std::vector<uint8_t>> first_out;
    std::shared_ptr<const std::vector<uint8_t>> thumb_out;
    if (whole && st >= 0) {
        mp4_out = std::make_shared<const std::string>(std::move(file));
        first_out = std::make_shared<const std::vector<uint8_t>>(std::move(first));
        if (!first_out->empty() && t.width > 0 && t.height > 0) {
            auto enc = std::make_shared<std::vector<uint8_t>>();
            std::string tw;
            if (mm::encode_image(first_out->data(), t.width, t.height, 3, "webp", 90, enc.get(),
                                 &tw) >= 0)
                thumb_out = std::move(enc);
        }
    }
    release(1);

    std::lock_guard<std::mutex> lk(videos_m_);
    const int64_t now = unix_now();
    j->completed_at = now;
    j->phase.clear();
    if (mp4_out) {
        j->status = "completed";
        j->progress = 100;
        j->expires_at = now + opt_.video_ttl_s;
        j->mp4 = std::move(mp4_out);
        j->first = std::move(first_out);
        j->thumb_webp = std::move(thumb_out);
        j->w = t.width;
        j->h = t.height;
    } else {
        j->status = "failed";
        j->failed = true;
        if (st < 0) {
            j->err_code = "encoding_failed";
            j->err_message = "the video could not be written: " + why;
        } else if (t.status() == RAD_E_CANCELLED || stopped) {
            j->err_code = "cancelled";
            j->err_message = "the upscale was cancelled";
        } else {
            j->err_code = "generation_failed";
            j->err_message = t.why().empty() ? "the restoration engine returned an incomplete clip" : t.why();
        }
        RAD_WARN("video %s: failed: %s", j->id.c_str(), j->err_message.c_str());
    }
    j->worker_done = true;
    if (deps_.front && !j->deleted.load())
        deps_.front->keep_job(j->id, j->expires_at ? j->expires_at : now + opt_.video_ttl_s,
                              opt_.max_videos, [j](const HttpRequest& q) -> HttpResponse {
            if (q.method == "DELETE") {
                j->deleted.store(true);
                return video_deleted(j->id);
            }
            if (q.path.size() > 8 && q.path.compare(q.path.size() - 8, 8, "/content") == 0) {
                HttpResponse res;
                ApiError e;
                if (video_content(*j, q, &res, &e)) return res;
                return HttpResponse::json_body(e.status, error_body(q.path, e.status, e.type.c_str(), e.message));
            }
            return HttpResponse::json_body(200, json_dump(video_json(*j)));
        }, "/v1/videos/");
}

}  /* namespace server */
}  /* namespace rad */
