/* filter.cpp -- an image filter's endpoints (core/gen/filter_driver.h): /v1/images/edits over an
 * upscaler, one picture in and the same picture `scale` times larger out (an ESRGAN-style
 * upscaler), and /v1/images/mask over a mask model, one picture in and its subject's mask out.
 *
 * Both take the picture as an edit does: a multipart `image` part, or in JSON `image` (a data: URL
 * or a list of one) or `images: [{image_url}]`. A prompt is accepted and ignored, so a client
 * written for the edits API needs no change. An upscale's fields of our own:
 *
 *   scale          the network's factor, for a model serving several (Kandinsky ImageSR: 1, 2 or
 *                  4); default the smallest that reaches `outscale` or `size` (the largest when
 *                  none does), else the model's own
 *   creativity     the strength level, 0..levels-1, for a model with levels (`level` the same);
 *                  default the model's
 *   strength       the restored picture's share over the resized input's, 0..1 (default 1), for a
 *                  restoration model
 *   outscale       the result's side over the picture's (default: `scale`), e.g. 2 from a 4x
 *                  model; the network's result is resized to it (Lanczos)
 *   size           WIDTHxHEIGHT at the picture's aspect, the result's size when `outscale` is
 *                  absent
 *
 * A mask's: `background` transparent answers the picture with the mask as its alpha (the subject
 * cut out) instead of the mask, a grey picture of the picture's size (white the subject);
 * response_format b64_json only.
 *
 * Both: output_format png (default), jpeg or webp; output_compression 0..100 for jpeg and webp.
 * The answer is the images API's: `data: [{b64_json}]` with the model and the result's size.
 */
#include "server.h"
#include "media_req.h"
#include "oai.h"

#include "gen/filter.h"
#include "mm/media.h"
#include "rad_internal.h"
#include "text/tokenizer.h"

#include "util/json.h"

#include <cmath>
#include <ctime>

namespace rad {
namespace server {

namespace {

/* The largest picture decoded before the model's own limit is checked. */
constexpr int64_t kMaxDecodePixels = (int64_t)16384 * 16384;

/* The request's one picture, undecoded, and its other fields as one JSON object: multipart
 * `image` parts (a `mask` part passed over) or JSON `image` / `images`. `what` names the request
 * in a refusal. */
int read_picture(const HttpRequest& req, const OaiLimits& lim, const char* what, json* body,
                 std::vector<uint8_t>* file, ApiError* err) {
    const std::string one = std::string(what) + " takes exactly one picture";
    std::vector<std::vector<uint8_t>> files;
    if (!req.form.empty()) {
        for (const FormPart& p : req.form) {
            if (p.name == "image" || p.name == "image[]") {
                if (files.size() >= 1) { *err = err_bad("image", one); return -1; }
                files.emplace_back(p.data.begin(), p.data.end());
            } else if (p.name != "mask") {
                if (utf8_valid_prefix(p.data) != p.data.size()) {
                    *err = err_bad(p.name, "expected valid UTF-8");
                    return -1;
                }
                (*body)[p.name] = std::string(p.data.begin(), p.data.end());
            }
        }
    } else {
        if (parse_request_object(req.body, lim, body, err) < 0) return -1;
        for (const char* key : { "images", "image" }) {
            auto it = body->find(key);
            if (it == body->end()) continue;
            const json& v = *it;
            const size_t count = v.is_array() ? v.size() : 1;
            if (files.size() + count > 1) { *err = err_bad("image", one); return -1; }
            auto decode_one = [&](const json& e) -> bool {
                std::string u;
                if (!extract_image_url(e, &u)) {
                    *err = err_bad(key, "a picture is a data: URL, or an object with an image_url");
                    return false;
                }
                std::vector<uint8_t> bytes;
                if (decode_media_url(u, key, &bytes, err) < 0) return false;
                files.push_back(std::move(bytes));
                return true;
            };
            if (v.is_array()) {
                for (const json& e : v)
                    if (!decode_one(e)) return -1;
            } else if (!decode_one(v)) {
                return -1;
            }
        }
    }
    if (files.size() != 1) { *err = err_bad("image", one); return -1; }
    *file = std::move(files[0]);
    return 0;
}

/* output_format and output_compression, as the images API reads them; `alpha` refuses jpeg. */
int read_output(json& body, bool alpha, std::string* format, int32_t* comp, ApiError* err) {
    *format = "png";
    if (has_nonnull(body, "output_format")) {
        if (!body["output_format"].is_string()) {
            *err = err_bad("output_format", "expected png, jpeg or webp");
            err->supported = { "png", "jpeg", "webp" };
            return -1;
        }
        *format = body["output_format"].get<std::string>();
    }
    if (*format != "png" && *format != "jpeg" && *format != "webp") {
        *err = err_bad("output_format", "expected png, jpeg or webp");
        err->supported = { "png", "jpeg", "webp" };
        return -1;
    }
    if (alpha && *format == "jpeg") {
        *err = err_bad("background", "jpeg has no transparency; ask for png or webp");
        return -1;
    }
    double c = 100.0;
    if (has_nonnull(body, "output_compression") &&
        (!json_or_str_num(body["output_compression"], &c) || c != std::floor(c) ||
         !(c >= 0.0 && c <= 100.0))) {
        *err = err_bad("output_compression", "an integer 0..100");
        return -1;
    }
    *comp = (int32_t)c;
    return 0;
}

/* The ticket's end: waited for while the client stays, then its status as an error, or none. */
std::optional<ApiError> wait_for(const std::shared_ptr<gen::FilterTicket>& ticket,
                                 const HttpRequest& req, const std::atomic<bool>& stopping,
                                 const char* what, bool* gone) {
    while (!ticket->wait(200)) {
        if (req.peer_gone()) {
            ticket->cancel.store(true);
            *gone = true;
            return ApiError{};
        }
        if (stopping.load()) {
            ticket->cancel.store(true);
            return err_overloaded("the server is shutting down");
        }
    }
    if (ticket->status() >= 0) return std::nullopt;
    ApiError e;
    const bool client = ticket->status() == RAD_E_INVAL;
    e.status = client ? 400 : 500;
    e.type = client ? "invalid_request_error" : "server_error";
    e.message = ticket->why().empty() ? std::string(what) + " failed" : ticket->why();
    return e;
}

ApiError submit_error(int s, const std::string& why) {
    ApiError e = err_bad("", why.empty() ? std::string(rad_strerror(s)) : why);
    if (s != RAD_E_INVAL) { e.status = 503; e.type = "server_error"; }
    return e;
}

ApiError encode_error(const std::string& why) {
    ApiError e;
    e.status = 500;
    e.type = "server_error";
    e.message = "the picture could not be encoded: " + why;
    return e;
}

std::string response_model(const json& body, const std::string& fallback) {
    const auto named = body.find("model");
    return named != body.end() && named->is_string() && *named != ""
               ? named->get<std::string>() : fallback;
}

}  /* namespace */

HttpResponse Server::handle_filter(const HttpRequest& req, bool edit) {
    const gen::FilterInfo& info = deps_.filter->info();
    if (info.mask())
        return error_response(err_not_implemented(
            "this model masks a picture's subject: send one to /v1/images/mask"), req.peer);
    if (!edit)
        return error_response(err_not_implemented(
            "this model upscales pictures: send one to /v1/images/edits"), req.peer);

    json body = json::object();
    std::vector<uint8_t> file;
    {
        ApiError err;
        if (read_picture(req, lim_, "an upscale", &body, &file, &err) < 0)
            return error_response(err, req.peer);
    }

    /* ---- the fields: numbers may arrive as strings from a form */
    auto num = [&](const char* k, double* out) -> int {
        if (!has_nonnull(body, k)) return 0;
        return json_or_str_num(body[k], out) ? 1 : -1;
    };
    double outscale = 0.0;
    const int outscale_set = num("outscale", &outscale);
    if (outscale_set < 0 || (outscale_set > 0 && !(outscale > 0.0 && outscale <= 16.0)))
        return error_response(err_bad("outscale", "a number in (0, 16], the result's side over "
                                                   "the picture's"), req.peer);
    double sc_d = 0.0, lv_d = -1.0;
    const int sc_set = num("scale", &sc_d);
    if (sc_set < 0 || (sc_set > 0 && (sc_d != std::floor(sc_d) || sc_d < 1.0 || sc_d > 8.0)))
        return error_response(err_bad("scale", "an integer: 1, 2, 4 or 8, one the model serves"),
                              req.peer);
    const char* lk = has_nonnull(body, "creativity") ? "creativity" : "level";
    const int lv_set = num(lk, &lv_d);
    if (lv_set < 0 || (lv_set > 0 && (lv_d != std::floor(lv_d) || lv_d < 0.0 || lv_d > 64.0)))
        return error_response(err_bad(lk, info.levels ? "an integer 0.." +
                                          std::to_string(info.levels - 1)
                                                      : std::string("this model has no levels")),
                              req.peer);
    double strength = 1.0;
    if (const int set = num("strength", &strength);
        set < 0 || (set > 0 && (!info.strength || !(strength >= 0.0 && strength <= 1.0))))
        return error_response(err_bad("strength", info.strength ? "a number in [0, 1]"
                                                                : "this model has no strength"),
                              req.peer);
    std::string format;
    int32_t comp = 100;
    {
        ApiError e;
        if (read_output(body, false, &format, &comp, &e) < 0) return error_response(e, req.peer);
    }
    int64_t width = 0, height = 0;
    if (outscale == 0.0 && has_nonnull(body, "size")) {
        if (!body["size"].is_string() ||
            (body["size"] != "auto" && !parse_size(body["size"].get<std::string>(), &width, &height)))
            return error_response(err_bad("size", "expected WIDTHxHEIGHT"), req.peer);
    }

    /* ---- the picture */
    auto r = std::make_unique<gen::FilterRequest>();
    {
        std::string why;
        if (mm::decode_image_rgba(file.data(), file.size(), kMaxDecodePixels, &r->picture,
                                  &why) < 0)
            return error_response(err_bad("image", why), req.peer);
    }
    const int32_t pw = r->picture.w, ph = r->picture.h;
    if (width > 16 * (int64_t)pw || height > 16 * (int64_t)ph)
        return error_response(err_bad("size", "at most 16 times the picture's size"), req.peer);
    /* round(k w) x round(k h) leaves |W h - H w| <= (w + h) / 2. */
    if (width && 2 * std::llabs(width * ph - height * pw) > (int64_t)pw + ph)
        return error_response(err_bad("size", "the size must keep the picture's aspect ratio"),
                              req.peer);
    if (sc_d == 0.0 && (outscale > 0.0 || width)) {
        const int64_t tw = width ? width : gen::filter_out_side(pw, 1, outscale);
        const int64_t th = width ? height : gen::filter_out_side(ph, 1, outscale);
        for (int32_t v : { 1, 2, 4, 8 })
            if (info.serves(v)) {
                sc_d = v;
                if ((int64_t)pw * v >= tw && (int64_t)ph * v >= th) break;
            }
    }
    r->outscale = outscale;
    r->width = (int32_t)width;
    r->height = (int32_t)height;
    r->scale = (int32_t)sc_d;
    r->level = (int32_t)lv_d;
    r->strength = strength;
    r->ticket = std::make_shared<gen::FilterTicket>();
    std::shared_ptr<gen::FilterTicket> ticket = r->ticket;
    const int32_t in_w = r->picture.w, in_h = r->picture.h;
    const int32_t r_scale = r->scale, r_level = r->level;

    if (auto no = admit(1, req.peer)) return *no;
    AdmissionGuard admission(this);
    {
        std::string why;
        const int s = deps_.filter->submit(std::move(r), &why);
        if (s < 0) return error_response(submit_error(s, why), req.peer);
    }
    const int32_t run_scale = r_scale ? r_scale : info.scale;
    RAD_INFO("images: upscale %dx%d by %s with '%s' (x%d%s, %lld tiles)", in_w, in_h,
             outscale > 0.0 ? fmt("%g", outscale).c_str() : fmt("%d", run_scale).c_str(),
             info.name.c_str(), (int)run_scale,
             info.levels ? fmt(", level %d", r_level >= 0 ? (int)r_level : (int)info.default_level)
                               .c_str() : "",
             (long long)ticket->tiles);

    {
        bool gone = false;
        if (auto e = wait_for(ticket, req, stopping_, "the upscaler", &gone))
            return gone ? client_closed() : error_response(*e, req.peer);
    }
    mm::FrameRGBA pic = ticket->take_picture();
    bool alpha = false;
    for (size_t i = 3; i < pic.rgba.size(); i += 4)
        if (pic.rgba[i] != 255) { alpha = true; break; }
    std::vector<uint8_t> enc;
    std::string why;
    int s;
    if (alpha && format != "jpeg") {
        s = mm::encode_image(pic.rgba.data(), pic.w, pic.h, 4, format, comp, &enc, &why);
    } else {
        std::vector<uint8_t> rgb((size_t)pic.w * pic.h * 3);
        for (size_t i = 0, n = (size_t)pic.w * pic.h; i < n; ++i)
            for (int c = 0; c < 3; ++c) rgb[3 * i + c] = pic.rgba[4 * i + c];
        s = mm::encode_image(rgb.data(), pic.w, pic.h, 3, format, comp, &enc, &why);
    }
    if (s < 0) return error_response(encode_error(why), req.peer);
    const double secs = (double)(ticket->t_done_ns - ticket->t_start_ns) * 1e-9;
    RAD_INFO("images: upscaled to %dx%d in %.2f s", pic.w, pic.h, secs);
    json out;
    out["created"] = (int64_t)std::time(nullptr);
    /* The model that made it, as an image generator's response names it: the name the request
     * reached this server by (a pool's member), else the server's own. */
    out["model"] = response_model(body, opt_.model_id);
    out["data"] = json::array({ json{ { "b64_json", base64_encode(enc.data(), enc.size()) } } });
    out["output_format"] = format;
    out["size"] = std::to_string(pic.w) + "x" + std::to_string(pic.h);
    out["scale"] = run_scale;
    if (info.levels) out["creativity"] = r_level >= 0 ? r_level : info.default_level;
    if (info.strength) out["strength"] = strength;
    out["usage"] = json{ { "tiles", ticket->tiles }, { "seconds", secs } };
    metrics_.observe_http(200);
    return HttpResponse::json_body(200, json_dump(out));
}


HttpResponse Server::handle_mask(const HttpRequest& req) {
    if (!deps_.filter || !deps_.filter->info().mask())
        return error_response(err_not_implemented(
            deps_.filter ? "this model upscales pictures: /v1/images/mask requires a mask model"
                         : "/v1/images/mask requires a mask model (U^2-Net, BEN2)"), req.peer);
    const gen::FilterInfo& info = deps_.filter->info();
    json body = json::object();
    std::vector<uint8_t> file;
    {
        ApiError err;
        if (read_picture(req, lim_, "a mask", &body, &file, &err) < 0)
            return error_response(err, req.peer);
    }
    std::string bg = "auto";
    if (has_nonnull(body, "background")) {
        if (!body["background"].is_string()) {
            ApiError e = err_bad("background", "auto answers the mask, transparent the subject cut out");
            e.supported = { "auto", "transparent" };
            return error_response(e, req.peer);
        }
        bg = body["background"].get<std::string>();
    }
    if (bg != "auto" && bg != "transparent") {
        ApiError e = err_bad("background", "auto answers the mask, transparent the subject cut out");
        e.supported = { "auto", "transparent" };
        return error_response(e, req.peer);
    }
    const bool cut = bg == "transparent";
    if (has_nonnull(body, "response_format") &&
        (!body["response_format"].is_string() || body["response_format"] != "b64_json")) {
        ApiError e = err_unsupported("response_format", "this server keeps no image to serve "
                                                        "later; ask for b64_json");
        e.supported = { "b64_json" };
        return error_response(e, req.peer);
    }
    std::string format;
    int32_t comp = 100;
    {
        ApiError e;
        if (read_output(body, cut, &format, &comp, &e) < 0) return error_response(e, req.peer);
    }

    auto r = std::make_unique<gen::FilterRequest>();
    {
        std::string why;
        if (mm::decode_image_rgba(file.data(), file.size(), kMaxDecodePixels, &r->picture,
                                  &why) < 0)
            return error_response(err_bad("image", why), req.peer);
    }
    /* The cut-out's colour, kept while the request travels without it. */
    std::vector<uint8_t> rgba = cut ? r->picture.rgba : std::vector<uint8_t>{};
    r->ticket = std::make_shared<gen::FilterTicket>();
    std::shared_ptr<gen::FilterTicket> ticket = r->ticket;
    const int32_t in_w = r->picture.w, in_h = r->picture.h;

    if (auto no = admit(1, req.peer)) return *no;
    AdmissionGuard admission(this);
    {
        std::string why;
        const int s = deps_.filter->submit(std::move(r), &why);
        if (s < 0) return error_response(submit_error(s, why), req.peer);
    }
    RAD_INFO("images: mask %dx%d with '%s'%s", in_w, in_h, info.name.c_str(),
             cut ? ", cut out" : "");
    {
        bool gone = false;
        if (auto e = wait_for(ticket, req, stopping_, "the mask model", &gone))
            return gone ? client_closed() : error_response(*e, req.peer);
    }
    const mm::FrameRGBA pic = ticket->take_picture();
    const size_t n = (size_t)pic.w * pic.h;
    std::vector<uint8_t> px(n * (cut ? 4 : 1));
    for (size_t i = 0; i < n; ++i) {
        if (cut) {
            for (int c = 0; c < 3; ++c) px[4 * i + c] = rgba[4 * i + c];
            px[4 * i + 3] = (uint8_t)((rgba[4 * i + 3] * pic.rgba[4 * i] + 127) / 255);
        } else {
            px[i] = pic.rgba[4 * i];
        }
    }
    std::vector<uint8_t> enc;
    std::string why;
    if (mm::encode_image(px.data(), pic.w, pic.h, cut ? 4 : 1, format, comp, &enc, &why) < 0)
        return error_response(encode_error(why), req.peer);
    const double secs = (double)(ticket->t_done_ns - ticket->t_start_ns) * 1e-9;
    RAD_INFO("images: masked in %.2f s", secs);
    json out;
    out["created"] = (int64_t)std::time(nullptr);
    out["model"] = response_model(body, opt_.model_id);
    out["data"] = json::array({ json{ { "b64_json", base64_encode(enc.data(), enc.size()) } } });
    out["output_format"] = format;
    out["background"] = bg;
    out["size"] = std::to_string(pic.w) + "x" + std::to_string(pic.h);
    out["usage"] = json{ { "seconds", secs } };
    metrics_.observe_http(200);
    return HttpResponse::json_body(200, json_dump(out));
}

}  /* namespace server */
}  /* namespace rad */
