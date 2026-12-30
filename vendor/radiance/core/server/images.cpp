/* images.cpp -- OpenAI's images API over an image generator (core/gen): /v1/images/generations
 * and /v1/images/edits.
 *
 * Request: the prompt goes into the model's own template (ImageGenInfo), including the fixed
 * system turn the generator drops; a transparent background is requested in the model's trained
 * wording. Each edit picture is resized to the model's reference area at its own aspect (PIL's
 * premultiplied Lanczos, as diffusers does) and read twice: as RGBA by the generator's encoder,
 * and composited on white by the conditioning network's; a model may size each copy by its short
 * edge instead. A model with a minimum generation area makes a smaller image on a canvas of that
 * area at its aspect and resizes it back. With a mask, the first picture is repainted where the
 * mask is transparent; the rest is restored exactly after decoding. `mask_feather` blurs the
 * mask's edge by that many of the picture's pixels, and the seam is blended over it instead.
 * `mask_crop` makes only the mask's bounding box (grown by `mask_crop_padding`) at the model's
 * area and puts it back into the picture at its own size, so pixels outside the box are exact.
 *
 * Extensions, under vLLM-Omni's names: `seed`, `negative_prompt` with `true_cfg_scale`
 * (guidance, in the model card's terms; `guidance_scale` is the same field under diffusers' name),
 * `num_inference_steps`, and `width` / `height` instead of `size`. A fixed-schedule (distilled)
 * model accepts only its own step count. A model whose card guides by default does so with its
 * own negative prompt unless the request names one or turns guidance off. `strength` below 1 on
 * an edit starts the image from the first picture (masked or not), as ComfyUI's denoise.
 *
 * Refused: `response_format: url`, since no image is stored to serve later; only b64_json.
 *
 * Streaming follows OpenAI: `image_generation.partial_image` (`image_edit.partial_image`) events
 * for the `partial_images` previews (each step's decoded estimate of the final latent), and one
 * `.completed` event per image.
 */
#include "server.h"
#include "loras.h"
#include "media_req.h"
#include "oai.h"

#include "gen/gen.h"
#include "mm/imaging.h"
#include "mm/media.h"
#include "text/tokenizer.h"
#include "mm/processor.h"
#include "rad_internal.h"
#include "rad_plugin.h"

#include "util/json.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <ctime>
#include <random>

namespace rad {
namespace server {

namespace {

/* Reference image pixel cap is shared in media_req.h (kMaxSourcePixels). */
/* Post-scaling ceiling for reference images (16 Mi pixels = 4096x4096, 64 MiB RGBA). */
constexpr int32_t kMaxScaledRefSide   = 16384;
constexpr int64_t kMaxScaledRefPixels = 16LL << 20;

bool ref_dims_ok(int64_t w, int64_t h) {
    return w >= 1 && h >= 1 && w <= kMaxScaledRefSide && h <= kMaxScaledRefSide &&
           w * h <= kMaxScaledRefPixels;
}

/* Below this alpha a pixel counts as transparent, both in a mask and when deciding whether a
 * picture has transparency. A threshold, not 255, because a decoder's alpha on an opaque picture is
 * not exactly 255, so this model's own output stays opaque when edited. */
constexpr uint8_t kTransparentBelow = 128;

/* Per pixel of a mask, how much of it is repainted, 0..255: 255 where its alpha is below
 * kTransparentBelow, else 0; with `feather`, box-blurred at that radius, so a straight edge fades
 * linearly over 2 * feather + 1 pixels and a pixel farther than that from the mask stays 0. */
std::vector<uint8_t> repaint_weights(const mm::FrameRGBA& m, int32_t feather) {
    std::vector<uint8_t> out((size_t)m.w * m.h);
    for (size_t i = 0; i < out.size(); ++i)
        out[i] = m.rgba[i * 4 + 3] < kTransparentBelow ? 255 : 0;
    if (feather <= 0) return out;
    std::vector<uint32_t> sum((size_t)std::max(m.w, m.h) + 1);
    /* One direction: `lines` lines of `n` pixels, `step` apart within a line. The window shrinks
     * at the picture's edge rather than reading past it. */
    auto blur = [&](int32_t n, int32_t lines, size_t step, size_t line_step) {
        for (int32_t l = 0; l < lines; ++l) {
            uint8_t* p = out.data() + (size_t)l * line_step;
            for (int32_t i = 0; i < n; ++i) sum[(size_t)i + 1] = sum[(size_t)i] + p[(size_t)i * step];
            for (int32_t i = 0; i < n; ++i) {
                const int32_t a = std::max(0, i - feather), b = std::min(n, i + feather + 1);
                p[(size_t)i * step] = (uint8_t)((sum[(size_t)b] - sum[(size_t)a] +
                                                 (uint32_t)(b - a) / 2) / (uint32_t)(b - a));
            }
        }
    };
    blur(m.w, m.h, 1, (size_t)m.w);
    blur(m.h, m.w, (size_t)m.w, 1);
    return out;
}

struct ImgReq {
    bool        edit = false;
    std::string prompt, negative;
    bool        has_neg = false;
    double      cfg = 1.0;
    int32_t     w = 0, h = 0, n = 1, steps = 0, previews = 0;
    int32_t     sampler = 0, scheduler = 0;
    double      shift_terminal = -1.0;   /* gen::Request::shift_terminal */
    bool        seed_given = false;
    uint64_t    seed = 0;
    int32_t     priority = 0;
    std::string background = "auto", format = "png", quality = "auto";
    int32_t     compression = -1;
    bool        stream = false;
    int32_t     rebalance = 0;   /* RadGenBatch::cond_opts: RAD_GEN_COND_REBALANCE and its preset */
    std::vector<mm::FrameRGBA> images;
    bool        has_mask = false;
    mm::FrameRGBA mask;
    int64_t     mask_feather = 0;   /* the blur radius, in the first picture's pixels */
    bool        mask_crop = false;
    int64_t     mask_crop_padding = 32;
    /* With mask_crop: the window of the first picture made, and the picture and mask uncut. */
    struct { int32_t x = 0, y = 0, w = 0, h = 0; } crop;
    mm::FrameRGBA full, full_mask;
    double      strength = 1.0;   /* gen::Request::strength */
};

/* A multipart field's text as the JSON value the same field takes in a JSON body. */
json form_value(const std::string& key, const std::string& v) {
    static const char* ints[] = { "n", "seed", "num_inference_steps", "partial_images",
                                  "output_compression", "width", "height", "priority",
                                  "mask_feather", "mask_crop_padding" };
    for (const char* k : ints) if (key == k) return form_to_int(v);
    if (key == "true_cfg_scale" || key == "guidance_scale" || key == "ref_boost" ||
        key == "strength" || key == "shift_terminal")
        return form_to_double(v);
    if (key == "stream" || key == "rebalance" || key == "mask_crop") return form_to_bool(v);
    if ((key == "loras" || key == "lora" || key == "outfill") && !v.empty() &&
        (v[0] == '[' || v[0] == '{')) {
        json j;
        if (parse_form_json(v, &j)) return j;
    }
    return json(v);
}

/* diffusers' calculate_dimensions: a target area at an aspect, each side rounded to `mult`. */
void dims_for(double area, double ratio, int32_t mult, int32_t* w, int32_t* h) {
    const double wd = std::sqrt(area * ratio);
    const double hd = wd / ratio;
    const double rw = std::round(wd / mult) * mult;
    const double rh = std::round(hd / mult) * mult;
    const int64_t iw = std::isfinite(rw) ? (int64_t)std::clamp(rw, (double)mult, (double)INT32_MAX) : mult;
    const int64_t ih = std::isfinite(rh) ? (int64_t)std::clamp(rh, (double)mult, (double)INT32_MAX) : mult;
    *w = (int32_t)iw;
    *h = (int32_t)ih;
}

/* A request under `min_area` pixels on a canvas scaled up at its aspect, each side rounded to the
 * nearest multiple and at least one (MiniMax-H3-Image's get_canvas_size; Python rounds half to
 * even, as nearbyint does). */
void canvas_for_area(int32_t w, int32_t h, int64_t min_area, int32_t mult, int32_t* cw,
                     int32_t* ch) {
    const double k = std::max(1.0, std::sqrt((double)min_area / ((double)w * h)));
    *cw = std::max(mult, (int32_t)std::nearbyint(w * k / mult) * mult);
    *ch = std::max(mult, (int32_t)std::nearbyint(h * k / mult) * mult);
}

/* A picture whose short edge is outside [lo, hi] resized at its aspect so the short edge lands on
 * the nearer bound, each side rounded as canvas_for_area rounds; the picture's own size when it
 * is inside (MiniMax-H3-Image's resize_reference_image). False when the scaled size exceeds the
 * reference pixel or side ceiling. */
bool short_edge_dims(int32_t w, int32_t h, int64_t lo, int64_t hi, int32_t mult, int32_t* ow,
                     int32_t* oh) {
    const int32_t s = std::min(w, h);
    if (s <= 0) return false;
    int64_t nw = w, nh = h;
    if (s < lo || s > hi) {
        const double k = (double)(s < lo ? lo : hi) / (double)s;
        const double wd = std::nearbyint((double)w * k / mult) * mult;
        const double hd = std::nearbyint((double)h * k / mult) * mult;
        if (!std::isfinite(wd) || !std::isfinite(hd) || wd > (double)kMaxScaledRefSide ||
            hd > (double)kMaxScaledRefSide)
            return false;
        nw = std::max<int64_t>(mult, (int64_t)wd);
        nh = std::max<int64_t>(mult, (int64_t)hd);
    }
    if (!ref_dims_ok(nw, nh)) return false;
    *ow = (int32_t)nw;
    *oh = (int32_t)nh;
    return true;
}

/* An image made on a canvas, resized back to the request's w x h (PIL's LANCZOS). */
void resize_back(gen::Image* im, int32_t w, int32_t h) {
    if (im->ch == 3) {
        const mm::Frame src{ im->w, im->h, std::move(im->px) };
        mm::Frame out;
        mm::resize_lanczos_rgb(src, w, h, &out);
        im->px = std::move(out.rgb);
    } else {
        const mm::FrameRGBA src{ im->w, im->h, std::move(im->px) };
        mm::FrameRGBA out;
        mm::resize_lanczos_rgba(src, w, h, &out);
        im->px = std::move(out.rgba);
    }
    im->w = w;
    im->h = h;
}

/* A picture as the generator's encoder reads it: each channel u -> 2 * (u / 255) - 1 in f32, then
 * bf16 (VaeImageProcessor's preprocess, cast to the VAE's dtype). An RGB model reads the colour
 * channels and not the alpha, as PIL's convert("RGB") drops it. */
gen::Pixels to_pixels(const mm::FrameRGBA& f, int ch) {
    gen::Pixels p;
    p.w = f.w;
    p.h = f.h;
    p.ch = ch;
    p.bf16.resize((size_t)f.w * f.h * ch);
    for (size_t px = 0; px < (size_t)f.w * f.h; ++px)
        for (int c = 0; c < ch; ++c)
            p.bf16[px * ch + c] =
                rad_f32_to_bf16(2.0f * ((float)f.rgba[px * 4 + c] / 255.0f) - 1.0f);
    return p;
}

/* The w x h window of a picture at (x0, y0). */
mm::FrameRGBA crop_at(const mm::FrameRGBA& f, int32_t x0, int32_t y0, int32_t w, int32_t h) {
    mm::FrameRGBA o;
    o.w = w;
    o.h = h;
    o.rgba.resize((size_t)w * h * 4);
    for (int32_t y = 0; y < h; ++y)
        std::memcpy(&o.rgba[(size_t)y * w * 4], &f.rgba[((size_t)(y0 + y) * f.w + x0) * 4],
                    (size_t)w * 4);
    return o;
}

/* The centred w x h window of a picture (diffusers' resize_mode "crop" after its resize), or with
 * `top_left` the window at its top-left corner. */
mm::FrameRGBA crop_centre(const mm::FrameRGBA& f, int32_t w, int32_t h, bool top_left = false) {
    return top_left ? crop_at(f, 0, 0, w, h) : crop_at(f, (f.w - w) / 2, (f.h - h) / 2, w, h);
}

/* The decoded RGBA flattened on white (no alpha), for a jpeg or an opaque background. */
std::vector<uint8_t> on_white(std::vector<uint8_t>&& rgba, int32_t w, int32_t h) {
    mm::FrameRGBA f;
    f.w = w;
    f.h = h;
    f.rgba = std::move(rgba);
    mm::Frame o;
    mm::composite_white(f, &o);
    return std::move(o.rgb);
}

}  /* namespace */

HttpResponse Server::handle_images(const HttpRequest& req, bool edit) {
    if (deps_.filter) return handle_filter(req, edit);
    if (!deps_.images || !deps_.tok)
        return error_response(err_not_implemented(
            "the images API requires an image generation model; this one generates text"),
            req.peer);
    const ImageGenInfo& info = deps_.images->info();
    const char* ep = edit ? "/v1/images/edits" : "/v1/images/generations";
    if (edit && info.max_refs <= 0)
        return error_response(err_not_implemented("this model makes images from text only"),
                              req.peer);

    /* ---- the body, JSON or (an edit's usual form) multipart, as one JSON object */
    json body = json::object();
    std::vector<std::vector<uint8_t>> files;
    std::vector<uint8_t> mask_bytes;
    bool have_mask = false;
    if (!req.form.empty()) {
        for (const FormPart& p : req.form) {
            if (p.name == "image" || p.name == "image[]") {
                if (!edit)
                    return error_response(err_bad("image", "pictures go to /v1/images/edits"),
                                          req.peer);
                if ((int64_t)files.size() >= info.max_refs)
                    return error_response(err_bad("image", "at most " + std::to_string(info.max_refs) +
                                                               " pictures"), req.peer);
                files.emplace_back(p.data.begin(), p.data.end());
            } else if (p.name == "mask") {
                if (!edit)
                    return error_response(err_bad("image", "pictures go to /v1/images/edits"),
                                          req.peer);
                mask_bytes.assign(p.data.begin(), p.data.end());
                have_mask = true;
            } else {
                if (utf8_valid_prefix(p.data) != p.data.size())
                    return error_response(err_bad(p.name, "expected valid UTF-8"), req.peer);
                body[p.name] = form_value(p.name, p.data);
            }
        }
    } else {
        ApiError err;
        if (parse_request_object(req.body, lim_, &body, &err) < 0)
            return error_response(err, req.peer);
        if (!edit && (has_nonnull(body, "images") || has_nonnull(body, "image") ||
                      has_nonnull(body, "mask")))
            return error_response(err_bad("image", "pictures go to /v1/images/edits"), req.peer);
        /* An edit's pictures as JSON: `images: [{image_url: "data:..."}]` and `mask: {image_url}`
         * (the newer API form), or `image` as one data URL or a list. */
        for (const char* key : { "images", "image" }) {
            auto it = body.find(key);
            if (it == body.end()) continue;
            if (it->is_null()) {
                body.erase(it);
                continue;
            }
            const json& v = *it;
            const size_t count = v.is_array() ? v.size() : 1;
            if ((int64_t)(files.size() + count) > info.max_refs)
                return error_response(err_bad("image", "at most " + std::to_string(info.max_refs) +
                                                           " pictures"), req.peer);
            auto decode_one = [&](const json& e) -> bool {
                std::string u;
                if (!extract_image_url(e, &u)) {
                    err = err_bad(key, "a picture is a data: URL, or an object with an image_url");
                    return false;
                }
                std::vector<uint8_t> bytes;
                if (decode_media_url(u, key, &bytes, &err) < 0) return false;
                files.push_back(std::move(bytes));
                return true;
            };
            if (v.is_array()) {
                for (const json& e : v)
                    if (!decode_one(e)) return error_response(err, req.peer);
            } else {
                if (!decode_one(v)) return error_response(err, req.peer);
            }
            body.erase(it);
        }
        if (auto mit = body.find("mask"); mit != body.end()) {
            if (mit->is_null()) {
                body.erase(mit);
            } else {
                std::string u;
                if (!extract_image_url(*mit, &u))
                    return error_response(err_bad("mask", "the mask is a data: URL, or an object with "
                                                          "an image_url"), req.peer);
                body.erase(mit);
                if (decode_media_url(u, "mask", &mask_bytes, &err) < 0)
                    return error_response(err, req.peer);
                have_mask = true;
            }
        }
    }

    /* ---- the fields */
    ImgReq r;
    r.edit = edit;
    if (ApiError verr; !vet_known_fields(body, {
            "prompt", "model", "n", "size", "quality", "background", "output_format",
            "output_compression", "response_format", "stream", "partial_images", "moderation",
            "style", "user", "input_fidelity", "seed", "negative_prompt", "true_cfg_scale",
            "guidance_scale", "num_inference_steps", "width", "height", "loras", "lora",
            "sampler", "scheduler", "shift_terminal", "rebalance", "ref_boost", "outfill",
            "priority", "strength", "mask_feather", "mask_crop", "mask_crop_padding" }, ep, &verr))
        return error_response(verr, req.peer);
    auto str = [&](const char* k, std::string* out) -> int { return opt_media_str(body, k, out); };
    auto num = [&](const char* k, int64_t lo, int64_t hi, int64_t* out) -> int {
        if (!body.contains(k) || body[k].is_null()) return 0;
        if (!body[k].is_number_integer()) return -1;
        const int64_t v = body[k].get<int64_t>();
        if (v < lo || v > hi) return -1;
        *out = v;
        return 1;
    };
    if (str("prompt", &r.prompt) < 0)
        return error_response(err_bad("prompt", "expected a string"), req.peer);
    if (!body.contains("prompt"))
        return error_response(err_bad("prompt", "the prompt is required"), req.peer);
    /* Runtime LoRA adapters: `loras` and <lora:...> tags, which leave the prompt. */
    std::vector<std::pair<std::string, double>> loras;
    {
        std::string field, why;
        if (parse_loras(body, &r.prompt, &loras, &field, &why) < 0)
            return error_response(err_bad(field.c_str(), why), req.peer);
        if (!loras.empty() && !opt_.gen_lora_acquire)
            return error_response(err_unsupported(field.c_str(), "this server was started without "
                                                                 "adapters (--lora, --lora-dir)"),
                                  req.peer);
        if (edit && !opt_.gen_edit_loras.empty()) {
            if (!loras.empty())
                return error_response(err_unsupported(field.c_str(),
                                                      "edits run with the server's edit adapter "
                                                      "(--edit-lora) alone"),
                                      req.peer);
            loras = opt_.gen_edit_loras;
        }
    }
    /* An empty prompt becomes " ", as in the diffusers pipelines, unless the model pads a short
     * prompt itself (ImageGenInfo::min_tokens), as ComfyUI's tokenizers do. */
    if (r.prompt.empty() && info.min_tokens == 0) r.prompt = " ";
    std::string rf;
    if (str("response_format", &rf) < 0 || (!rf.empty() && rf != "b64_json" && rf != "url"))
        return error_response(err_bad("response_format", "expected b64_json"), req.peer);
    if (rf == "url") {
        ApiError e = err_unsupported("response_format",
                                     "url is not served: this server keeps no image to serve "
                                     "later; ask for b64_json");
        e.supported = { "b64_json" };
        return error_response(e, req.peer);
    }
    int64_t v = 0;
    if (const int c = num("n", 1, info.max_lanes, &v); c < 0)
        return error_response(
            err_bad("n", "expected an integer in 1.." + std::to_string(info.max_lanes)), req.peer);
    else if (c > 0) r.n = (int32_t)v;
    if (str("background", &r.background) < 0 ||
        (r.background != "auto" && r.background != "transparent" && r.background != "opaque")) {
        ApiError e = err_bad("background", "expected auto, transparent or opaque");
        e.supported = { "auto", "transparent", "opaque" };
        return error_response(e, req.peer);
    }
    if (str("output_format", &r.format) < 0 ||
        (r.format != "png" && r.format != "jpeg" && r.format != "webp")) {
        ApiError e = err_bad("output_format", "expected png, jpeg or webp");
        e.supported = { "png", "jpeg", "webp" };
        return error_response(e, req.peer);
    }
    if (r.background == "transparent" && r.format == "jpeg")
        return error_response(err_bad("background", "jpeg has no transparency; ask for png or "
                                                    "webp"), req.peer);
    if (r.background == "transparent" && info.pixel_channels < 4)
        return error_response(err_bad("background", "this model makes opaque images"), req.peer);
    if (const int c = num("output_compression", 0, 100, &v); c < 0)
        return error_response(err_bad("output_compression", "expected an integer in 0..100"),
                              req.peer);
    else if (c > 0) r.compression = (int32_t)v;
    if (body.contains("stream") && !body["stream"].is_null()) {
        if (!body["stream"].is_boolean())
            return error_response(err_bad("stream", "expected a boolean"), req.peer);
        r.stream = body["stream"].get<bool>();
    }
    if (const int c = num("partial_images", 0, 3, &v); c < 0)
        return error_response(err_bad("partial_images", "expected an integer in 0..3"), req.peer);
    else if (c > 0) r.previews = (int32_t)v;
    if (r.previews > 0 && !r.stream)
        return error_response(err_bad("partial_images", "partial images are sent on a stream; "
                                                        "set stream"), req.peer);
    if (str("quality", &r.quality) < 0 ||
        (r.quality != "auto" && r.quality != "low" && r.quality != "medium" &&
         r.quality != "high" && r.quality != "standard" && r.quality != "hd")) {
        ApiError e = err_bad("quality", "expected auto, low, medium or high (or standard, hd)");
        e.supported = { "auto", "low", "medium", "high", "standard", "hd" };
        return error_response(e, req.peer);
    }
    /* The step count: the request's, or what its quality asks for, or the model's. */
    int64_t steps = 0;
    if (num("num_inference_steps", 1, ImageGenInfo::max_steps, &steps) < 0)
        return error_response(err_bad("num_inference_steps",
                                      "expected an integer in 1.." +
                                          std::to_string(ImageGenInfo::max_steps)),
                              req.peer);
    if (info.fixed_schedule) {
        if (steps != 0 && steps != info.fixed_steps)
            return error_response(err_unsupported("num_inference_steps",
                                                  "this model samples on its own " +
                                                      std::to_string(info.fixed_steps) +
                                                      "-step schedule and takes no other"),
                                  req.peer);
        steps = 0;
    } else if (steps == 0) {
        if (r.quality == "low") steps = std::max<int64_t>(1, info.default_steps / 2);
        else if (r.quality == "medium") steps = std::max<int64_t>(1, info.default_steps * 3 / 4);
    }
    r.steps = (int32_t)steps;
    /* A discrete-time model's sampler and scheduler, by ComfyUI's names. */
    {
        std::string sname, kname;
        if (str("sampler", &sname) < 0)
            return error_response(err_bad("sampler", "expected a string"), req.peer);
        if (str("scheduler", &kname) < 0)
            return error_response(err_bad("scheduler", "expected a string"), req.peer);
        if (!info.samplers && (!sname.empty() || !kname.empty()))
            return error_response(err_unsupported(sname.empty() ? "scheduler" : "sampler",
                                                  "this model samples with flow-matching Euler "
                                                  "on its own schedule"), req.peer);
        r.sampler = info.default_sampler;
        r.scheduler = info.default_scheduler;
        if (!sname.empty()) {
            r.sampler = gen::sampler_id(sname);
            if (r.sampler < 0 || !(info.samplers & (1u << r.sampler))) {
                ApiError e = err_bad("sampler", "'" + sname + "' is not a sampler this model serves");
                for (int32_t i = 0; i < RAD_GEN_SAMPLER_COUNT; ++i)
                    if (info.samplers & (1u << i)) e.supported.push_back(gen::sampler_name(i));
                return error_response(e, req.peer);
            }
        }
        /* Membership in the global table only. Which schedulers a model serves is the driver's
         * policy (a flow-matching model that declares samplers takes `simple`, `beta` or its
         * default, and a discrete model never `beta`; core/gen/driver.cpp), so a name in the table
         * but not served by this model passes here and is refused at submit, without this list. */
        if (!kname.empty()) {
            r.scheduler = gen::scheduler_id(kname);
            if (r.scheduler < 0) {
                ApiError e = err_bad("scheduler", "'" + kname + "' is not a scheduler this model "
                                                  "serves");
                for (int32_t i = 0; i < RAD_GEN_SCHED_COUNT; ++i)
                    e.supported.push_back(gen::scheduler_name(i));
                return error_response(e, req.peer);
            }
        }
    }
    /* A flow-matching schedule's terminal (diffusers' shift_terminal), 0 for none: for an adapter
     * distilled on the base's shift without its terminal stretch. The driver refuses it where the
     * schedule is not shifted. */
    if (body.contains("shift_terminal") && !body["shift_terminal"].is_null()) {
        const json& t = body["shift_terminal"];
        if (!t.is_number() || !(t.get<double>() >= 0.0 && t.get<double>() < 1.0))
            return error_response(err_bad("shift_terminal", "expected a number in [0, 1)"),
                                  req.peer);
        r.shift_terminal = t.get<double>();
    }
    /* -1 asks for a random seed, as llama-server and the chat endpoints read it. */
    if (body.contains("seed") && !body["seed"].is_null()) {
        if (!body["seed"].is_number_integer())
            return error_response(err_bad("seed", "expected an integer"), req.peer);
        r.seed = (uint64_t)body["seed"].get<int64_t>();
        r.seed_given = body["seed"].is_number_unsigned() || body["seed"].get<int64_t>() != -1;
    }
    v = 0;
    if (num("priority", INT32_MIN, INT32_MAX, &v) < 0)
        return error_response(err_bad("priority", "expected a 32-bit signed integer"), req.peer);
    r.priority = (int32_t)v;
    /* The conditioning at the plugin's fixed rebalance gains (Krea 2: its text taps). true or
     * "legacy" ConditioningKrea2Rebalance's defaults; "balanced", "detail", "subtle" the
     * comfyui-krea2-conditioning presets at the taps' RMS, on a model that declares presets
     * (RAD_GEN_COND_REBALANCE_PRESET). `false` is accepted everywhere. */
    if (body.contains("rebalance") && !body["rebalance"].is_null()) {
        const json& rb = body["rebalance"];
        bool ok = rb.is_boolean();
        if (ok) r.rebalance = rb.get<bool>() ? RAD_GEN_COND_REBALANCE : 0;
        else if (rb.is_string())
            for (int i = 0; i < (int)std::size(kRebalancePresets); ++i)
                if (rb.get<std::string>() == kRebalancePresets[i]) {
                    r.rebalance = RAD_GEN_COND_REBALANCE | (i << RAD_GEN_COND_REBALANCE_PRESET_SHIFT);
                    ok = true;
                }
        if (!ok)
            return error_response(err_bad("rebalance", "expected true, false, \"legacy\", "
                                                       "\"balanced\", \"detail\" or \"subtle\""),
                                  req.peer);
        if (r.rebalance && !(info.cond_opts & RAD_GEN_COND_REBALANCE))
            return error_response(err_unsupported("rebalance", "this model has no rebalance"),
                                  req.peer);
        if ((r.rebalance & RAD_GEN_COND_REBALANCE_PRESET) &&
            !(info.cond_opts & RAD_GEN_COND_REBALANCE_PRESET))
            return error_response(err_unsupported("rebalance", "this model's rebalance has no "
                                                               "presets; use true"),
                                  req.peer);
    }
    /* An edit's first picture as the start of the image, noised to `strength` of the way. */
    if (body.contains("strength") && !body["strength"].is_null()) {
        const json& st = body["strength"];
        if (!st.is_number() || !(st.get<double>() > 0.0 && st.get<double>() <= 1.0))
            return error_response(err_bad("strength", "expected a number in (0, 1]"), req.peer);
        r.strength = st.get<double>();
        if (r.strength < 1.0 && !edit)
            return error_response(err_bad("strength", "a picture to start from goes to "
                                                      "/v1/images/edits"), req.peer);
        if (r.strength < 1.0 && !(info.cond_opts & RAD_GEN_COND_INIT))
            return error_response(err_unsupported("strength", "this model does not start an "
                                                              "image from a picture"), req.peer);
    }
    if (str("negative_prompt", &r.negative) < 0)
        return error_response(err_bad("negative_prompt", "expected a string"), req.peer);
    const double cfg_off = info.cfg_off();
    const char* cfg_key = body.contains("guidance_scale") && !body["guidance_scale"].is_null()
                              ? "guidance_scale" : "true_cfg_scale";
    const bool cfg_given = body.contains(cfg_key) && !body[cfg_key].is_null();
    if (cfg_given && body.contains("true_cfg_scale") && body.contains("guidance_scale") &&
        !body["true_cfg_scale"].is_null())
        return error_response(err_bad("guidance_scale", "true_cfg_scale and guidance_scale are "
                                                        "the same field; name one"), req.peer);
    r.cfg = info.default_cfg;
    if (cfg_given) {
        if (!body[cfg_key].is_number())
            return error_response(err_bad(cfg_key, "expected a number"), req.peer);
        r.cfg = body[cfg_key].get<double>();
        if (!(r.cfg >= cfg_off && r.cfg <= 30.0))
            return error_response(err_bad(cfg_key, "expected a number in " +
                                                       std::string(cfg_off > 0 ? "1" : "0") +
                                                       "..30"), req.peer);
    }
    /* Guidance needs a scale past its off value and a negative prompt: the request's (empty
     * becomes " " as the prompt does), or the model's own. */
    const bool guided = r.cfg > cfg_off;
    const bool named_neg = body.contains("negative_prompt") && !body["negative_prompt"].is_null();
    r.has_neg = guided && (named_neg || info.has_default_negative);
    if (r.has_neg && !named_neg) r.negative = info.default_negative;
    else if (r.has_neg && r.negative.empty() && info.min_tokens == 0) r.negative = " ";
    if (guided && !r.has_neg)
        return error_response(err_bad(cfg_key, "guidance needs a negative_prompt"), req.peer);

    /* ---- the pictures */
    if (edit) {
        if (files.empty())
            return error_response(err_bad("image", "an edit needs at least one picture"), req.peer);
        if ((int64_t)files.size() > info.max_refs)
            return error_response(err_bad("image", "at most " + std::to_string(info.max_refs) +
                                                       " pictures"), req.peer);
        for (size_t i = 0; i < files.size(); ++i) {
            mm::FrameRGBA f;
            std::string why;
            if (mm::decode_image_rgba(files[i].data(), files[i].size(), kMaxSourcePixels, &f,
                                      &why) < 0)
                return error_response(err_bad("image", "picture " + std::to_string(i + 1) +
                                                           ": " + why), req.peer);
            if (f.w <= 0 || f.h <= 0 ||
                (double)std::max(f.w, f.h) / (double)std::min(f.w, f.h) > 200.0)
                return error_response(err_bad("image", "picture " + std::to_string(i + 1) +
                                                           ": aspect ratio exceeds 200:1"),
                                      req.peer);
            r.images.push_back(std::move(f));
        }
        if (have_mask) {
            if (!(info.cond_opts & RAD_GEN_COND_INPAINT))
                return error_response(err_unsupported("mask", info.refs_fit_output || info.vit_ref_area > 0 ||
                                                                  info.vit_short_max > 0
                    ? "masks are not supported for instruction edits"
                    : "this model does not support masked edits"), req.peer);
            std::string why;
            if (mm::decode_image_rgba(mask_bytes.data(), mask_bytes.size(), kMaxSourcePixels,
                                      &r.mask, &why) < 0)
                return error_response(err_bad("mask", why), req.peer);
            if (r.mask.w != r.images[0].w || r.mask.h != r.images[0].h)
                return error_response(err_bad("mask", "the mask must be the first picture's "
                                                      "size"), req.peer);
            r.has_mask = true;
        }
    } else if (!files.empty() || have_mask) {
        return error_response(err_bad("image", "pictures go to /v1/images/edits"), req.peer);
    }
    if (num("mask_feather", 0, 1024, &r.mask_feather) < 0)
        return error_response(err_bad("mask_feather", "expected an integer in 0..1024"), req.peer);
    if (r.mask_feather > 0 && !r.has_mask)
        return error_response(err_bad("mask_feather", "a feather needs a mask"), req.peer);
    /* `mask_crop`: the window is the box around the mask's transparent pixels, grown by the
     * padding and the feather and kept inside the picture; it stands in for the first picture. */
    if (body.contains("mask_crop") && !body["mask_crop"].is_null()) {
        if (!body["mask_crop"].is_boolean())
            return error_response(err_bad("mask_crop", "expected a boolean"), req.peer);
        r.mask_crop = body["mask_crop"].get<bool>();
    }
    if (num("mask_crop_padding", 0, 4096, &r.mask_crop_padding) < 0)
        return error_response(err_bad("mask_crop_padding", "expected an integer in 0..4096"),
                              req.peer);
    if (body.contains("mask_crop_padding") && !body["mask_crop_padding"].is_null() &&
        !r.mask_crop)
        return error_response(err_bad("mask_crop_padding", "goes with mask_crop"), req.peer);
    if (r.mask_crop) {
        if (!r.has_mask)
            return error_response(err_bad("mask_crop", "a crop needs a mask"), req.peer);
        int32_t x0 = r.mask.w, y0 = r.mask.h, x1 = -1, y1 = -1;
        for (int32_t y = 0; y < r.mask.h; ++y)
            for (int32_t x = 0; x < r.mask.w; ++x)
                if (r.mask.rgba[((size_t)y * r.mask.w + x) * 4 + 3] < kTransparentBelow) {
                    x0 = std::min(x0, x);
                    y0 = std::min(y0, y);
                    x1 = std::max(x1, x);
                    y1 = std::max(y1, y);
                }
        if (x1 < 0)
            return error_response(err_bad("mask", "nothing is transparent to crop to"), req.peer);
        const int64_t pad = r.mask_crop_padding + r.mask_feather;
        r.crop.x = (int32_t)std::max<int64_t>(0, x0 - pad);
        r.crop.y = (int32_t)std::max<int64_t>(0, y0 - pad);
        r.crop.w = (int32_t)std::min<int64_t>(r.mask.w, x1 + 1 + pad) - r.crop.x;
        r.crop.h = (int32_t)std::min<int64_t>(r.mask.h, y1 + 1 + pad) - r.crop.y;
        r.full = std::move(r.images[0]);
        r.full_mask = std::move(r.mask);
        r.images[0] = crop_at(r.full, r.crop.x, r.crop.y, r.crop.w, r.crop.h);
        r.mask = crop_at(r.full_mask, r.crop.x, r.crop.y, r.crop.w, r.crop.h);
    }
    /* `auto`: an edit of a picture with transparency keeps it; anything else is opaque, since an
     * image generated without transparency has only decoder noise in its alpha. */
    if (r.background == "auto") {
        bool alpha = false;
        if (r.format != "jpeg" && info.pixel_channels >= 4)
            for (const mm::FrameRGBA& f : r.images)
                for (size_t i = 3; i < f.rgba.size() && !alpha; i += 4)
                    alpha = f.rgba[i] < kTransparentBelow;
        r.background = alpha ? "transparent" : "opaque";
    }

    /* ---- the size: `width`/`height`, `size` "WxH", or auto (the native area, at the last
     * picture's aspect for an edit). Sides are rounded down to the model's multiple. */
    const int32_t mult = (int32_t)info.size_multiple;
    std::string size = "auto";
    if (str("size", &size) < 0)
        return error_response(err_bad("size", "expected \"WxH\" or \"auto\""), req.peer);
    int64_t bw = 0, bh = 0;
    if (num("width", 1, 16384, &bw) < 0)
        return error_response(err_bad("width", "expected an integer in 1..16384"), req.peer);
    if (num("height", 1, 16384, &bh) < 0)
        return error_response(err_bad("height", "expected an integer in 1..16384"), req.peer);
    if ((bw > 0) != (bh > 0))
        return error_response(err_bad(bw ? "height" : "width", "width and height go together"),
                              req.peer);
    if (r.mask_crop && (bw > 0 || size != "auto"))
        return error_response(err_bad("mask_crop", "a cropped edit comes back at the picture's "
                                                   "own size; leave the size out"), req.peer);
    if (bw > 0) {
        r.w = (int32_t)bw;
        r.h = (int32_t)bh;
    } else if (size != "auto") {
        int64_t a = 0, b = 0;
        if (size.find('X') != std::string::npos || !parse_size(size, &a, &b) ||
            a < 1 || a > 16384 || b < 1 || b > 16384)
            return error_response(err_bad("size", "expected \"WxH\" (each side 1..16384) or \"auto\""),
                                  req.peer);
        r.w = (int32_t)a;
        r.h = (int32_t)b;
    } else if (edit) {
        const mm::FrameRGBA& last = r.mask_crop ? r.images[0] : r.images.back();
        dims_for((double)info.default_width * info.default_height,
                 (double)last.w / (double)last.h, mult, &r.w, &r.h);
        /* Rounding the aspect-preserving size to the nearest grid can cross a tight
         * deployment limit. Trim the longer side by grid units so auto remains usable. */
        const int64_t max_pixels = info.max_output_pixels();
        if ((int64_t)r.w * r.h > max_pixels) {
            int32_t& longer = r.w >= r.h ? r.w : r.h;
            const int32_t shorter = std::min(r.w, r.h);
            longer = (int32_t)(max_pixels / shorter / mult * mult);
        }
    } else {
        r.w = (int32_t)info.default_width;
        r.h = (int32_t)info.default_height;
    }
    r.w = r.w / mult * mult;
    r.h = r.h / mult * mult;
    if (r.w <= 0 || r.h <= 0)
        return error_response(err_bad("size", "each side at least " + std::to_string(mult) +
                                                  " pixels"), req.peer);
    const int64_t ls = info.latent_scale;
    if ((r.w / ls) * (r.h / ls) > info.max_tokens)
        return error_response(err_bad("size", std::to_string(r.w) + "x" + std::to_string(r.h) +
                                                  " is larger than this model makes (" +
                                                  std::to_string(info.max_output_pixels()) +
                                                  " pixels)"), req.peer);
    /* A small request is made on a larger canvas and resized back. */
    int32_t gw = r.w, gh = r.h;
    if (info.min_gen_area > 0 && (int64_t)r.w * r.h < info.min_gen_area) {
        canvas_for_area(r.w, r.h, info.min_gen_area, mult, &gw, &gh);
        if ((gw / ls) * (gh / ls) > info.max_tokens)
            return error_response(err_bad("size", std::to_string(r.w) + "x" +
                                                      std::to_string(r.h) + " is made on a " +
                                                      std::to_string(gw) + "x" +
                                                      std::to_string(gh) + " canvas, larger "
                                                      "than this model makes (" +
                                                      std::to_string(info.max_output_pixels()) +
                                                      " pixels)"), req.peer);
    }
    if (!r.seed_given) {
        /* 53 bits: the seed is returned for reuse, and JavaScript reads JSON numbers as doubles,
         * so a wider seed would not round-trip. */
        std::random_device rd;
        r.seed = (((uint64_t)rd() << 32) ^ rd()) & (((uint64_t)1 << 53) - 1);
    }

    /* ---- the request: prompts rendered and tokenised, pictures resized */
    auto g = std::make_unique<gen::Request>();
    g->width = gw;
    g->height = gh;
    g->n = r.n;
    g->steps = r.steps;
    g->sampler = r.sampler;
    g->scheduler = r.scheduler;
    g->shift_terminal = r.shift_terminal;
    g->seed = r.seed;
    g->priority = r.priority;
    g->previews = r.previews;
    g->cond_opts = r.rebalance | (r.has_mask ? RAD_GEN_COND_INPAINT : 0) |
                   (r.strength < 1.0 ? RAD_GEN_COND_INPAINT | RAD_GEN_COND_INIT : 0);
    g->strength = r.strength;
    if (body.contains("ref_boost")) {
        if (!edit || !info.refs_fit_output)
            return error_response(err_unsupported("ref_boost", "this model has no reference boost"),
                                  req.peer);
        const double boost = body["ref_boost"].is_number() ? body["ref_boost"].get<double>() : 0.0;
        if (!(boost >= 0.0001 && boost <= 16.0))
            return error_response(err_bad("ref_boost", "expected a number in 0.0001..16"), req.peer);
        g->ref_log_bias = (float)std::log(boost);
    }
    /* The driver guides as uncond + cfg (cond - uncond); a card's cond + s (cond - uncond) is
     * that at s + 1. */
    g->cfg = (float)(info.cfg_original ? r.cfg + 1.0 : r.cfg);
    g->has_neg = r.has_neg;
    g->ticket = std::make_shared<gen::Ticket>();

    std::vector<std::shared_ptr<mm::Item>> items;
    const int pch = (int)info.pixel_channels;
    mm::Frame outfill_source;
    if (body.contains("outfill")) {
        if (!edit || !info.refs_fit_output)
            return error_response(err_unsupported("outfill", "this model has no registered outfill"), req.peer);
        if (r.images.size() != 1 || r.has_mask || r.strength < 1.0 ||
            body.contains("ref_boost"))
            return error_response(err_bad("outfill", "expected one reference and no mask or ref_boost"),
                                  req.peer);
        if (r.w != 1024 || r.h != 1024 || (size == "auto" && !bw))
            return error_response(err_bad("size", "registered outfill requires an explicit 1024x1024 canvas"),
                                  req.peer);
        const json& options = body["outfill"];
        if (!options.is_object())
            return error_response(err_bad("outfill", "expected an object"), req.peer);
        for (auto it = options.begin(); it != options.end(); ++it)
            if (it.key() != "horizontal" && it.key() != "vertical")
                return error_response(err_bad("outfill", "expected horizontal and vertical placement"), req.peer);
        const auto& f = r.images.front();
        auto& box = g->outfill;
        const double scale = 1024.0 / std::max(f.w, f.h);
        box.w = std::max(1, (int32_t)std::lround(f.w * scale));
        box.h = std::max(1, (int32_t)std::lround(f.h * scale));
        if (box.w == r.w && box.h == r.h)
            return error_response(err_bad("image", "the scaled source already fills the canvas"), req.peer);
        auto place = [&](const char* key, const char* first, const char* last, int32_t free, int32_t& offset) {
            if (!options.contains(key)) return true;
            const json& mode = options[key];
            if (mode == first) offset = 0;
            else if (mode == "center") offset = free / 2;
            else if (mode == last) offset = free;
            else return false;
            return true;
        };
        if (!place("horizontal", "left", "right", r.w - box.w, box.x) ||
            !place("vertical", "top", "bottom", r.h - box.h, box.y))
            return error_response(err_bad("outfill", "horizontal is left/center/right and vertical is top/center/bottom"),
                                  req.peer);
        mm::Frame source;
        mm::composite_white(f, &source);
        mm::resize_lanczos_rgb(source, box.w, box.h, &outfill_source);
    }
    const auto outfill = g->outfill;
    for (const mm::FrameRGBA& f : r.images) {
        int32_t rw = 0, rh = 0;
        mm::FrameRGBA rs;
        if (outfill.w) {
            constexpr double reference_area = 384.0 * 384.0;
            const double scale = std::min(1.0, std::sqrt(reference_area / (outfill.w * outfill.h)));
            rw = std::max(mult, (int32_t)std::lround(outfill.w * scale / mult) * mult);
            rh = std::max(mult, (int32_t)std::lround(outfill.h * scale / mult) * mult);
            mm::FrameRGBA placed{outfill.w, outfill.h,
                                 std::vector<uint8_t>((size_t)outfill.w * outfill.h * 4, 255)};
            for (size_t i = 0; i < (size_t)outfill.w * outfill.h; ++i)
                std::memcpy(placed.rgba.data() + 4 * i, outfill_source.rgb.data() + 3 * i, 3);
            mm::resize_bilinear_rgba(placed, rw, rh, &rs);
        } else if (info.refs_fit_output) {
            const double sx = (double)gw / f.w, sy = (double)gh / f.h;
            const double fit = std::min(sx, sy);
            const bool near_match = f.w * fit >= gw * 0.92 && f.h * fit >= gh * 0.92;
            const double scale = near_match ? std::max(sx, sy) : fit;
            rw = near_match ? gw : std::clamp((int32_t)(f.w * fit) / mult * mult, (int32_t)mult, gw);
            rh = near_match ? gh : std::clamp((int32_t)(f.h * fit) / mult * mult, (int32_t)mult, gh);
            /* Crop the small remainder before resizing so snapping to the grid does not
             * stretch reference content. Near-matched aspects fill the target grid. */
            const int32_t cw = std::clamp((int32_t)std::lround(rw / scale), 1, f.w);
            const int32_t ch = std::clamp((int32_t)std::lround(rh / scale), 1, f.h);
            if (cw == f.w && ch == f.h) mm::resize_lanczos_rgba(f, rw, rh, &rs);
            else mm::resize_lanczos_rgba(crop_centre(f, cw, ch), rw, rh, &rs);
        } else if (info.ref_short_max > 0 || info.ref_shrink_only) {
            /* Sized by its short edge, or shrunk to the reference area only when larger; then cut
             * to the multiple. */
            const int32_t rm = info.ref_multiple > 0 ? (int32_t)info.ref_multiple : mult;
            const double area = (double)f.w * f.h;
            rw = f.w;
            rh = f.h;
            if (info.ref_short_max > 0) {
                if (!short_edge_dims(f.w, f.h, info.ref_short_min, info.ref_short_max, rm, &rw, &rh))
                    return error_response(err_bad("image", "scaled reference picture exceeds the "
                                                           "server's size limit"), req.peer);
            } else if (area > (double)info.ref_area) {
                const double k = std::sqrt((double)info.ref_area / area);
                rw = std::max<int32_t>(1, (int32_t)(f.w * k));
                rh = std::max<int32_t>(1, (int32_t)(f.h * k));
            }
            if (rw != f.w || rh != f.h) mm::resize_lanczos_rgba(f, rw, rh, &rs);
            else rs = f;
            const int32_t cw = rs.w / rm * rm, ch = rs.h / rm * rm;
            if (cw <= 0 || ch <= 0)
                return error_response(err_bad("image", "a picture must be at least " +
                                                           std::to_string(rm) + " pixels a side"),
                                      req.peer);
            if (cw != rs.w || ch != rs.h) rs = crop_centre(rs, cw, ch, info.ref_crop_top_left);
        } else {
            dims_for((double)info.ref_area, (double)f.w / (double)f.h, mult, &rw, &rh);
            if (!ref_dims_ok(rw, rh))
                return error_response(err_bad("image", "scaled reference picture exceeds the "
                                                       "server's size limit"), req.peer);
            mm::resize_lanczos_rgba(f, rw, rh, &rs);
        }
        g->refs.push_back(to_pixels(rs, pch));
        if (info.refs_encoder_only || outfill.w) continue;
        mm::Frame rgb;
        if (info.refs_fit_output && std::max(f.w, f.h) > 768) {
            const double scale = 768.0 / std::max(f.w, f.h);
            mm::FrameRGBA ground;
            mm::resize_bilinear_rgba(f, std::max(1, (int32_t)std::lround(f.w * scale)),
                                    std::max(1, (int32_t)std::lround(f.h * scale)), &ground);
            mm::composite_white(ground, &rgb);
        } else if (info.vit_short_max > 0) {
            int32_t vw = 0, vh = 0;
            if (!short_edge_dims(f.w, f.h, info.vit_short_min, info.vit_short_max, mult, &vw, &vh))
                return error_response(err_bad("image", "scaled reference picture exceeds the "
                                                       "server's size limit"), req.peer);
            mm::FrameRGBA vrs;
            if (vw != f.w || vh != f.h) mm::resize_lanczos_rgba(f, vw, vh, &vrs);
            else vrs = f;
            mm::composite_white(vrs, &rgb);
        } else if (info.vit_ref_area > 0) {
            int32_t vw = 0, vh = 0;
            dims_for((double)info.vit_ref_area, (double)f.w / (double)f.h, mult, &vw, &vh);
            if (!ref_dims_ok(vw, vh))
                return error_response(err_bad("image", "scaled reference picture exceeds the "
                                                       "server's size limit"), req.peer);
            mm::FrameRGBA vrs;
            mm::resize_lanczos_rgba(f, vw, vh, &vrs);
            mm::composite_white(vrs, &rgb);
        } else {
            mm::composite_white(info.refs_fit_output ? f : rs, &rgb);
        }
        std::shared_ptr<mm::Item> it;
        std::string why;
        if (deps_.images->picture(rgb, &it, &why) < 0 || !it)
            return error_response(err_bad("image", "the picture could not be used: " + why),
                                  req.peer);
        items.push_back(std::move(it));
    }
    /* Repainting: the first picture at the generation canvas size (gw x gh), and per latent token
     * the mean of its ls x ls pixels' repaint weights (repaint_weights). Paste-back uses the
     * output size (r.w x r.h, or the full uncut picture under mask_crop). */
    std::vector<uint8_t> paint_px, src_px;
    if (r.has_mask) {
        mm::FrameRGBA g_src, g_msk;
        mm::resize_lanczos_rgba(r.images[0], gw, gh, &g_src);
        mm::resize_lanczos_rgba(r.mask, gw, gh, &g_msk);
        g->inpaint = true;
        g->inp_src = to_pixels(g_src, pch);
        const int32_t lw = gw / (int32_t)ls, lh = gh / (int32_t)ls;
        g->inp_mask.assign((size_t)lw * lh, 0.0f);
        std::vector<uint8_t> g_paint =
            repaint_weights(g_msk, (int32_t)std::lround((double)r.mask_feather * gw / r.mask.w));
        for (int32_t y = 0; y < gh; ++y)
            for (int32_t x = 0; x < gw; ++x)
                g->inp_mask[(size_t)(y / ls) * lw + x / ls] +=
                    g_paint[(size_t)y * gw + x] / 255.0f;
        for (float& m : g->inp_mask) m /= (float)(ls * ls);
        if (r.mask_crop) {
            /* Cropped, the paste-back is into the whole picture, at its own size. */
            paint_px = repaint_weights(r.full_mask, (int32_t)r.mask_feather);
            src_px = std::move(r.full.rgba);
        } else if (gw == r.w && gh == r.h) {
            paint_px = std::move(g_paint);
            src_px = std::move(g_src.rgba);
        } else {
            mm::FrameRGBA o_src, o_msk;
            mm::resize_lanczos_rgba(r.images[0], r.w, r.h, &o_src);
            mm::resize_lanczos_rgba(r.mask, r.w, r.h, &o_msk);
            paint_px = repaint_weights(o_msk, (int32_t)std::lround((double)r.mask_feather * r.w /
                                                                   r.mask.w));
            src_px = std::move(o_src.rgba);
        }
    } else if (r.strength < 1.0) {
        /* No mask: the whole picture is the start, nothing pasted back. */
        mm::FrameRGBA src;
        mm::resize_lanczos_rgba(r.images[0], gw, gh, &src);
        g->inpaint = true;
        g->inp_src = to_pixels(src, pch);
        g->inp_mask.assign((size_t)(gw / ls) * (gh / ls), 1.0f);
    }

    /* `cut`: the tokens the model's max_text_tokens drops from the end of the prompt. */
    auto render = [&](const std::string& prompt, const char* field, gen::Branch* out,
                      int64_t* cut, ApiError* err) -> int {
        /* A prompt spelling the media marker would be scanned for pictures this request never
         * uploaded, and the scan would walk off the item list: refuse the text, as the chat and
         * embeddings paths refuse marker text (oai.cpp). */
        if (prompt.find(RAD_MEDIA_MARKER) != std::string::npos) {
            *err = err_bad(field, std::string("contains \"") + RAD_MEDIA_MARKER +
                                        "\": it names a picture this request did not upload");
            return RAD_E_INVAL;
        }
        std::string tmpl = edit && !outfill.w ? info.tmpl_edit : info.tmpl_text;
        if (edit) {
            std::string imgs;
            for (size_t i = 0; i < items.size(); ++i) {
                if (i) imgs += info.tmpl_image_sep;
                imgs += replace_all(replace_all(info.tmpl_image, "{n}", std::to_string(i + 1)),
                                    "{image}", RAD_MEDIA_MARKER);
            }
            tmpl = replace_all(tmpl, "{images}", imgs);
        }
        if (r.background == "transparent" && !info.tmpl_transparent.empty())
            tmpl = replace_all(tmpl, "{prompt}", info.tmpl_transparent);
        /* Tokenised around the media markers, each marker replaced by its picture's token run.
         * User prompt spans substituted for {prompt} are recorded in `no_special_spans` so
         * control tokens inside prompt/negative_prompt are encoded literally while preserving
         * exact tokenization across template boundaries. */
        auto pm = std::make_shared<mm::PromptMedia>();
        static constexpr char kPromptSlot[] = "{prompt}";
        static constexpr size_t kPromptSlotLen = sizeof(kPromptSlot) - 1;
        const size_t kMarkerLen = std::strlen(RAD_MEDIA_MARKER);
        size_t pos = 0, mi = 0;
        for (;;) {
            const size_t at = tmpl.find(RAD_MEDIA_MARKER, pos);
            const std::string raw = tmpl.substr(pos, at == std::string::npos ? std::string::npos
                                                                             : at - pos);
            if (!raw.empty()) {
                std::string seg;
                seg.reserve(raw.size() + prompt.size());
                std::vector<std::pair<size_t, size_t>> spans;
                size_t p = 0;
                for (;;) {
                    const size_t hp = raw.find(kPromptSlot, p);
                    if (hp == std::string::npos) {
                        seg.append(raw, p, std::string::npos);
                        break;
                    }
                    seg.append(raw, p, hp - p);
                    if (!prompt.empty()) {
                        const size_t s0 = seg.size();
                        seg.append(prompt);
                        spans.emplace_back(s0, seg.size());
                    }
                    p = hp + kPromptSlotLen;
                }
                if (!seg.empty()) {
                    auto ids = spans.empty()
                        ? deps_.tok->encode(seg, false, /*parse_special=*/true)
                        : deps_.tok->encode_no_special_spans(seg, false, spans);
                    out->tokens.insert(out->tokens.end(), ids.begin(), ids.end());
                }
            }
            if (at == std::string::npos) break;
            if (mi >= items.size()) {
                /* Unreachable for any request: the prompt text is refused above, so only a model
                 * template that spells the marker past its pictures could reach it. Belt for the
                 * day one does. */
                *err = err_internal("the render template spells the media marker more times "
                                    "than the request has pictures");
                return RAD_E_STATE;
            }
            mm::Placed pl;
            pl.item = items[mi++];
            pl.tok = (int32_t)out->tokens.size();
            out->tokens.insert(out->tokens.end(), pl.item->expand.begin(), pl.item->expand.end());
            pm->items.push_back(std::move(pl));
            pos = at + kMarkerLen;
        }
        if (!pm->items.empty()) {
            pm->layout();
            out->media = std::move(pm);
        }
        /* The fixed turn the generator drops; the prompt must start with it. */
        const std::string& dp = (edit && !outfill.w && !info.drop_prefix_edit.empty())
                                    ? info.drop_prefix_edit
                                    : info.drop_prefix;
        const auto drop = deps_.tok->encode(dp, false, true);
        if (drop.size() > out->tokens.size() ||
            !std::equal(drop.begin(), drop.end(), out->tokens.begin())) {
            /* The model's own templates disagree; nothing the request did. */
            *err = err_internal("the prompt does not start with the model's fixed turn");
            return RAD_E_STATE;
        }
        out->n_drop = (int32_t)drop.size();
        /* The reference tokenizer's minimum length: an empty prompt is padding the model reads. */
        while ((int64_t)out->tokens.size() - out->n_drop < info.min_tokens)
            out->tokens.push_back(info.pad_token);
        /* The reference tokenizer's truncation, before any length check reads the prompt (the
         * generator cuts again at submit, for a request that does not come through here). */
        if (info.max_text_tokens > 0 &&
            (int64_t)out->tokens.size() - out->n_drop > info.max_text_tokens) {
            const size_t keep = (size_t)out->n_drop + (size_t)info.max_text_tokens;
            if (out->media) {
                for (const mm::Placed& pl : out->media->items) {
                    if ((size_t)pl.tok + pl.item->expand.size() > keep) {
                        *err = err_bad(field, "the prompt with its pictures exceeds this model's "
                                              "text token limit");
                        return RAD_E_INVAL;
                    }
                }
            }
            *cut = (int64_t)out->tokens.size() - (int64_t)keep;
            out->tokens.resize(keep);
        }
        if (info.aux_tokens) {
            if (deps_.images->encode_aux(prompt, &out->aux) < 0) {
                *err = err_internal("the prompt could not be read by the model's second "
                                    "tokenizer");
                return RAD_E_STATE;
            }
            if ((int64_t)out->aux.size() > info.aux_max_tokens) {
                *err = err_bad("prompt", "the prompt is " + std::to_string(out->aux.size()) +
                                             " tokens to this model's second tokenizer, which "
                                             "reads at most " +
                                             std::to_string(info.aux_max_tokens));
                return RAD_E_INVAL;
            }
        }
        /* A prompt read in windows: runs of at most chunk_tokens after the prefix, each between
         * its markers and padded to the window. */
        if (info.chunk_tokens > 0) {
            if (out->media && !out->media->items.empty()) {
                *err = err_internal("chunked text conditioning cannot be combined with inline "
                                    "media tokens");
                return RAD_E_STATE;
            }
            const size_t W = (size_t)info.chunk_tokens;
            std::vector<int32_t> win(out->tokens.begin(), out->tokens.begin() + out->n_drop);
            const size_t n_body = out->tokens.size() - (size_t)out->n_drop;
            size_t at = 0;
            do {
                const size_t take = std::min(W, n_body - at);
                win.push_back(info.chunk_bos);
                win.insert(win.end(), out->tokens.begin() + out->n_drop + (std::ptrdiff_t)at,
                           out->tokens.begin() + out->n_drop + (std::ptrdiff_t)(at + take));
                win.push_back(info.chunk_eos);
                win.resize(win.size() + (W - take), info.chunk_pad);
                at += take;
            } while (at < n_body);
            out->tokens = std::move(win);
        }
        if ((int64_t)out->tokens.size() > info.max_cond_tokens) {
            *err = err_bad("prompt", "the prompt is " + std::to_string(out->tokens.size()) +
                                         " tokens with its pictures; this deployment conditions on "
                                         "at most " + std::to_string(info.max_cond_tokens));
            return RAD_E_INVAL;
        }
        return RAD_OK;
    };
    int64_t cut_pos = 0, cut_neg = 0;
    {
        ApiError err;
        if (render(r.prompt, "prompt", &g->pos, &cut_pos, &err) < 0)
            return error_response(err, req.peer);
        if (r.has_neg && render(r.negative, "negative_prompt", &g->neg, &cut_neg, &err) < 0)
            return error_response(err, req.peer);
    }

    if (auto no = admit(1, req.peer)) return *no;
    AdmissionGuard admission(this);

    std::shared_ptr<gen::Ticket> ticket = g->ticket;

    /* ---- the adapters' slot, held until the request is done */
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
        /* The slot, tried by the head of the line only; RAD_E_FULL after a short wait otherwise. */
        int take(const std::vector<std::pair<std::string, double>>& loras, gen::Request* g,
                 std::string* why) {
            std::unique_lock lock(s->image_adapter_mutex_);
            if (at == s->image_adapter_waiters_.begin()) {
                lock.unlock();
                std::string note;
                const int st = s->opt_.gen_lora_acquire(loras, &g->lora_slot, &g->lora_hold, &note, why);
                if (st != RAD_E_FULL) return st;
                lock.lock();
            }
            // Slot retirement happens in the generator, independently of the HTTP response.
            s->image_adapter_turn_.wait_for(lock, std::chrono::milliseconds(50));
            return RAD_E_FULL;
        }
    };
    /* A streamed request still in line when its stream would start waits in the stream. */
    struct Pending {
        std::unique_ptr<AdapterTurn>    turn;
        std::unique_ptr<gen::Request>   g;
    };
    auto pending = std::make_shared<Pending>();
    if (!loras.empty() || opt_.gen_lora_merge) {   /* --lora-merge: the weights may hold another combination */
        auto turn = std::make_unique<AdapterTurn>(this, r.priority);
        std::string why;
        int s;
        do {
            if (req.peer_gone()) return client_closed();
            if (stopping_.load()) return error_response(err_overloaded("server stopping"), req.peer);
            s = turn->take(loras, g.get(), &why);
        } while (s == RAD_E_FULL && !r.stream);
        if (s == RAD_E_FULL) *pending = { std::move(turn), std::move(g) };
        else if (s < 0) return error_response(err_lora_acquire(s, why), req.peer);
    }

    /* ---- queued */
    if (!pending->g) {
        std::string why;
        const int s = deps_.images->submit(std::move(g), &why);
        if (s < 0) {
            ApiError e = err_bad("", why.empty() ? std::string(rad_strerror(s)) : why);
            if (s != RAD_E_INVAL) { e.status = 503; e.type = "server_error"; }
            return error_response(e, req.peer);
        }
    }
    admission.release(); // The response now owns the admission count.
    std::string lora_s;
    for (const auto& [n, w] : loras) lora_s += (lora_s.empty() ? " loras=" : ",") + n + fmt(":%g", w);
    /* true and "legacy" are the same gains. */
    const std::string rebalance_s =
        r.rebalance ? std::string(" rebalance=") +
                          kRebalancePresets[(r.rebalance & RAD_GEN_COND_REBALANCE_PRESET) >>
                                            RAD_GEN_COND_REBALANCE_PRESET_SHIFT]
                    : std::string();
    RAD_INFO("images: %s %dx%d n=%d steps=%d guidance=%g seed=%llu%s%s%s%s%s",
             edit ? "edit" : "generation", r.w, r.h, r.n,
             r.steps > 0 ? r.steps : (int)info.default_steps, r.cfg, (unsigned long long)r.seed,
             r.has_neg ? " guided" : "", r.has_mask ? " masked" : "", r.stream ? " streamed" : "",
             rebalance_s.c_str(), lora_s.c_str());

    /* ---- one finished picture to a file */
    const int32_t out_w = r.mask_crop ? r.full.w : r.w, out_h = r.mask_crop ? r.full.h : r.h;
    const std::string size_s = std::to_string(out_w) + "x" + std::to_string(out_h);
    const bool flatten = r.format == "jpeg" || r.background == "opaque";
    const std::string fmt = r.format;
    const int32_t comp = r.compression;
    struct PostPx {
        std::vector<uint8_t> paint_px, src_px;
        mm::Frame outfill_source;
    };
    auto post = std::make_shared<PostPx>(PostPx{ std::move(paint_px), std::move(src_px),
                                                 std::move(outfill_source) });
    auto encode = [fmt, comp, post = std::move(post), flatten, outfill, crop = r.crop, out_w,
                   out_h](gen::Image& im, std::string* b64, std::string* why) -> int {
        const std::vector<uint8_t>& paint_px = post->paint_px;
        const std::vector<uint8_t>& src_px = post->src_px;
        const mm::Frame& outfill_source = post->outfill_source;
        const size_t ch = (size_t)im.ch;
        if (crop.w) {
            /* The window at its own size, into the picture's pixels. */
            if (im.w != crop.w || im.h != crop.h) resize_back(&im, crop.w, crop.h);
            std::vector<uint8_t> whole((size_t)out_w * out_h * ch);
            for (size_t i = 0; i < (size_t)out_w * out_h; ++i)
                std::memcpy(&whole[i * ch], &src_px[i * 4], ch);
            for (int32_t y = 0; y < crop.h; ++y)
                std::memcpy(&whole[((size_t)(crop.y + y) * out_w + crop.x) * ch],
                            &im.px[(size_t)y * crop.w * ch], (size_t)crop.w * ch);
            im.px = std::move(whole);
            im.w = out_w;
            im.h = out_h;
        } else if (im.w != out_w || im.h != out_h) {
            resize_back(&im, out_w, out_h);
        }
        std::vector<uint8_t>& px = im.px;
        if (!paint_px.empty() && !im.preview)
            for (size_t i = 0; i < paint_px.size(); ++i) {
                const uint32_t a = paint_px[i];
                if (a == 0) std::memcpy(&px[i * ch], &src_px[i * 4], ch);
                else if (a < 255)
                    for (size_t c = 0; c < ch; ++c)
                        px[i * ch + c] = (uint8_t)((px[i * ch + c] * a +
                                                    src_px[i * 4 + c] * (255 - a) + 127) / 255);
            }
        if (outfill.w && !im.preview) {
            /* Fade only across sides that border generated area; a side on the canvas boundary
             * keeps the source pixels as they are. */
            const bool gl = outfill.x > 0, gt = outfill.y > 0;
            const bool gr = outfill.x + outfill.w < im.w, gb = outfill.y + outfill.h < im.h;
            for (int32_t y = 0; y < outfill.h; ++y)
                for (int32_t x = 0; x < outfill.w; ++x) {
                    int32_t edge = 32;
                    if (gl) edge = std::min(edge, x);
                    if (gt) edge = std::min(edge, y);
                    if (gr) edge = std::min(edge, outfill.w - 1 - x);
                    if (gb) edge = std::min(edge, outfill.h - 1 - y);
                    uint8_t* dst = px.data() + ((size_t)(outfill.y + y) * im.w + outfill.x + x) * ch;
                    const uint8_t* src = outfill_source.rgb.data() + ((size_t)y * outfill.w + x) * 3;
                    for (int c = 0; c < 3; ++c)
                        dst[c] = (uint8_t)((dst[c] * (32 - edge) + src[c] * edge + 16) / 32);
                }
        }
        std::vector<uint8_t> file;
        int s;
        if (ch == 3) {
            s = mm::encode_image(px.data(), im.w, im.h, 3, fmt, comp, &file, why);
        } else if (flatten) {
            const std::vector<uint8_t> rgb = on_white(std::move(px), im.w, im.h);
            s = mm::encode_image(rgb.data(), im.w, im.h, 3, fmt, comp, &file, why);
        } else {
            s = mm::encode_image(px.data(), im.w, im.h, 4, fmt, comp, &file, why);
        }
        if (s < 0) return s;
        *b64 = encode_b64_output(file);
        return RAD_OK;
    };
    const std::string bg_out = flatten ? "opaque" : "transparent";
    /* The pictures' share of the input: their token runs, in every branch that carries them. */
    int64_t image_tok = 0;
    for (const auto& it : items) image_tok += (int64_t)it->expand.size();
    if (r.has_neg) image_tok *= 2;
    auto usage = [ticket, image_tok]() {
        json u;
        const int64_t in = ticket->in_tokens, out = ticket->out_tokens;
        u["total_tokens"] = in + out;
        u["input_tokens"] = in;
        u["output_tokens"] = out;
        u["input_tokens_details"] = json{ { "text_tokens", in - image_tok },
                                          { "image_tokens", image_tok } };
        return u;
    };
    /* A prompt the model read only the start of says how many tokens it did not read. */
    auto truncated = [cut_pos, cut_neg](json& j) {
        if (cut_pos > 0) j["prompt_truncated_tokens"] = cut_pos;
        if (cut_neg > 0) j["negative_prompt_truncated_tokens"] = cut_neg;
    };
    const int64_t created = (int64_t)std::time(nullptr);

    auto log_stages = [ticket, edit, w = r.w, h = r.h, n = r.n, steps = r.steps > 0 ? r.steps : (int)info.default_steps]() {
        if (ticket->t_submit_ns > 0 && ticket->t_cond_ns >= ticket->t_submit_ns &&
            ticket->t_denoised_ns >= ticket->t_cond_ns &&
            ticket->t_done_ns >= ticket->t_denoised_ns) {
            auto sec = [](int64_t a, int64_t b) { return (double)(b - a) / 1e9; };
            RAD_INFO("images: %s %dx%d n=%d steps=%d completed %.3f s: COND %.3f s, "
                     "DENOISE %.3f s, DECODE %.3f s",
                     edit ? "edit" : "generation", w, h, n, steps,
                     sec(ticket->t_submit_ns, ticket->t_done_ns),
                     sec(ticket->t_submit_ns, ticket->t_cond_ns),
                     sec(ticket->t_cond_ns, ticket->t_denoised_ns),
                     sec(ticket->t_denoised_ns, ticket->t_done_ns));
        }
    };

    if (!r.stream) {
        std::vector<gen::Image> done;
        for (;;) {
            gen::Image im;
            bool to = false;
            if (ticket->next(&im, 200, &to)) {
                if (!im.preview) done.push_back(std::move(im));
                continue;
            }
            if (!to) break;
            if (req.peer_gone()) {
                ticket->cancel.store(true);
                release(1);
                return client_closed();
            }
            if (stopping_.load()) {
                ticket->cancel.store(true);
                release(1);
                return error_response(err_overloaded("the server is shutting down"), req.peer);
            }
        }
        release(1);
        if (ticket->status() < 0 || (int32_t)done.size() != r.n) {
            /* RAD_E_INVAL is the driver's admission refusal (a request this deployment can never
             * serve, e.g. conditioning longer than the cache), so a 400; anything else failed
             * while running. */
            ApiError e;
            const bool client = ticket->status() == RAD_E_INVAL;
            e.status = client ? 400 : 500;
            e.type = client ? "invalid_request_error" : "server_error";
            e.message = ticket->why().empty() ? "the image generator failed" : ticket->why();
            return error_response(e, req.peer);
        }
        std::sort(done.begin(), done.end(),
                  [](const gen::Image& a, const gen::Image& b) { return a.index < b.index; });
        json out;
        out["created"] = created;
        /* The model that made them, spelled as chat's `model` is: the name the request reached
         * this server by (a pool's member, §8.5), else the server's own. */
        const auto named = body.find("model");
        out["model"] = named != body.end() && named->is_string() && *named != ""
                           ? named->get<std::string>() : opt_.model_id;
        json data = json::array();
        for (gen::Image& im : done) {
            std::string b64, why;
            if (encode(im, &b64, &why) < 0) {
                ApiError e;
                e.status = 500;
                e.type = "server_error";
                e.message = "the picture could not be encoded: " + why;
                return error_response(e, req.peer);
            }
            data.push_back(json{ { "b64_json", std::move(b64) }, { "revised_prompt", r.prompt },
                                 { "seed", im.seed } });
        }
        out["data"] = std::move(data);
        out["background"] = bg_out;
        out["output_format"] = r.format;
        out["quality"] = r.quality;
        out["size"] = size_s;
        out["usage"] = usage();
        truncated(out);
        log_stages();
        metrics_.observe_http(200);
        return HttpResponse::json_body(200, json_dump(out));
    }

    /* ---- streamed: partial images as previews arrive, one completed event per image */
    HttpResponse res;
    init_sse_response(&res);
    const std::string kind = edit ? "image_edit" : "image_generation";
    auto finished = std::make_shared<bool>(false);
    auto released = std::make_shared<bool>(false);
    const std::string quality = r.quality;
    auto closed = req.closed;
    res.next = [this, ticket, kind, encode = std::move(encode), created, size_s, bg_out, fmt,
                quality, usage, truncated, log_stages, finished, released, pending, loras,
                closed](std::string& chunk) mutable -> bool {
        if (*finished) return false;
        if (pending->g) {
            chunk.clear();
            if (closed && closed()) {
                pending->turn.reset();
                pending->g.reset();
                *finished = true;
                if (!*released) { *released = true; release(1); }
                return false;
            }
            std::string why;
            int s = RAD_E_STATE;
            if (stopping_.load()) why = "the server is shutting down";
            else s = pending->turn->take(loras, pending->g.get(), &why);
            if (s == RAD_E_FULL) return true;
            pending->turn.reset();
            if (s >= 0) s = deps_.images->submit(std::move(pending->g), &why);
            if (s >= 0) return true;
            *finished = true;
            if (!*released) { *released = true; release(1); }
            chunk = sse_error_event("error", s, why, rad_strerror(s));
            return true;
        }
        gen::Image im;
        bool to = false;
        if (ticket->next(&im, 100, &to)) {
            std::string b64, why;
            json ev;
            if (encode(im, &b64, &why) < 0) {
                ev["type"] = "error";
                ev["error"] = json{ { "message", "the picture could not be encoded: " + why } };
            } else {
                ev["type"] = kind + (im.preview ? ".partial_image" : ".completed");
                ev["b64_json"] = std::move(b64);
                ev["created_at"] = created;
                ev["size"] = size_s;
                ev["quality"] = quality;
                ev["background"] = bg_out;
                ev["output_format"] = fmt;
                ev["index"] = im.index;
                if (im.preview) ev["partial_image_index"] = im.preview_no;
                else { ev["usage"] = usage(); ev["seed"] = im.seed; truncated(ev); }
            }
            chunk = sse_typed_event(ev);
            return true;
        }
        if (to) {
            chunk.clear();
            if (!stopping_.load()) return true;
            ticket->cancel.store(true);
            *finished = true;
            if (!*released) { *released = true; release(1); }
            chunk = sse_error_event("error", RAD_E_STATE, "the server is shutting down");
            return true;
        }
        *finished = true;
        if (!*released) { *released = true; release(1); }
        if (ticket->status() < 0) {
            chunk = sse_error_event("error", ticket->status(), ticket->why());
            return true;
        }
        log_stages();
        chunk.clear();
        return false;
    };
    res.on_close = [this, ticket, released, finished, pending](bool ok) {
        pending->turn.reset();
        if (!ok || !*finished) ticket->cancel.store(true);
        if (!*released) { *released = true; release(1); }
    };
    metrics_.observe_http(200);
    return res;
}

}  /* namespace server */
}  /* namespace rad */
