/* readout.cpp -- the readout models' requests and answers (readout.h): the checks every
 * template shares, each question's prompt by the container's template (readout_template.h), and
 * the softmax at the temperature.
 */
#include "readout.h"
#include "readout_template.h"
#include "systemone.h"

#include "util/json.h"
#include "mm/processor.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <utility>

namespace rad {
namespace server {

namespace {

constexpr size_t kReadoutOptions = 255;

/* Function-local, so a template's static initialiser in another file finds it built. */
std::vector<const ReadoutTemplate*>& templates() {
    static std::vector<const ReadoutTemplate*> t;
    return t;
}

const ReadoutTemplate* find_template(const std::string& name) {
    for (const ReadoutTemplate* t : templates())
        if (name == t->name) return t;
    return nullptr;
}

/* A softmax over the first n values at the release's temperature. */
std::vector<double> softmax_first(const std::vector<float>& row, size_t n, double temperature) {
    std::vector<double> p(n);
    double peak = -std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < n; ++i) peak = std::max(peak, p[i] = (double)row[i] / temperature);
    double z = 0.0;
    for (double& v : p) z += (v = std::exp(v - peak));
    for (double& v : p) v /= z;
    return p;
}

/* GLiDE's split_state: a state that is a list holding image parts becomes the text of its other
 * parts (one as it is, several joined by newlines; a part that is neither text nor a string as
 * JSON) and the parts' pictures. */
int split_state(json* state, std::vector<std::string>* urls, ApiError* err) {
    auto is_image = [](const json& p) {
        return p.is_object() && p.contains("type") && p["type"].is_string() &&
               (p["type"] == "image_url" || p["type"] == "image" || p["type"] == "input_image");
    };
    if (!state->is_array() || std::none_of(state->begin(), state->end(), is_image)) return RAD_OK;
    std::vector<std::string> texts;
    for (const json& p : *state) {
        if (is_image(p)) {
            json u = p.contains("image_url") ? p["image_url"]
                   : p.contains("url") ? p["url"] : p.contains("data") ? p["data"]
                   : p.contains("image") ? p["image"] : json();
            if (u.is_object()) u = u.contains("url") ? u["url"] : json();
            if (!u.is_string()) { *err = err_bad("state", "an image part names no data: URL"); return RAD_E_INVAL; }
            urls->push_back(u.get<std::string>());
        } else if (p.is_object() && p.contains("type") && (p["type"] == "text" || p["type"] == "input_text")) {
            const json tx = p.contains("text") ? p["text"] : json("");
            texts.push_back(tx.is_string() ? tx.get<std::string>() : py_json_dumps(tx));
        } else if (p.is_string()) {
            texts.push_back(p.get<std::string>());
        } else {
            texts.push_back(py_json_dumps(p));
        }
    }
    std::string joined;
    for (size_t i = 0; i < texts.size(); ++i) joined += (i ? "\n" : "") + texts[i];
    *state = json(joined);
    return RAD_OK;
}

/* The request's pictures, where its template's release takes them, decoded. A state's image parts
 * are pictures only to GLiDE; to the other releases they are JSON like the rest of the state. */
int readout_pictures(const json& b, const ReadoutTemplate& t, const OaiDeps& d, json* state,
                     std::vector<std::pair<MediaKind, std::vector<uint8_t>>>* media,
                     ApiError* err) {
    std::vector<std::string> urls;
    std::string field = "images";
    if (t.images == ReadoutTemplate::kImagesInState) {
        RAD_TRY(split_state(state, &urls, err));
        field = "state";
    }
    if (b.contains("images") && !b["images"].is_null()) {
        const json& im = b["images"];
        if (!im.is_array()) { *err = err_bad("images", "must be an array of data: URLs"); return RAD_E_INVAL; }
        if (!im.empty() && t.images != ReadoutTemplate::kImagesArray) {
            *err = err_not_implemented("this release takes no `images` array (" +
                                       std::string(t.images == ReadoutTemplate::kNoImages
                                                       ? "it reads text only)"
                                                       : "its pictures are parts of the state)"));
            return RAD_E_UNSUPPORTED;
        }
        for (const json& u : im) {
            if (!u.is_string()) { *err = err_bad("images", "must be an array of data: URLs"); return RAD_E_INVAL; }
            urls.push_back(u.get<std::string>());
        }
    }
    if (urls.empty()) return RAD_OK;
    if (urls.size() > t.max_images) {
        *err = err_bad(field, "at most " + std::to_string(t.max_images) + " pictures a request");
        return RAD_E_INVAL;
    }
    if (!d.mm || !d.mm->accepts(MediaKind::Image)) {
        *err = err_not_implemented("pictures need the model's vision tower, and this deployment has "
                                   "none loaded");
        return RAD_E_UNSUPPORTED;
    }
    for (size_t i = 0; i < urls.size(); ++i) {
        std::vector<uint8_t> bytes;
        RAD_TRY(decode_media_url(urls[i], field + "[" + std::to_string(i) + "]", &bytes, err));
        media->push_back({ MediaKind::Image, std::move(bytes) });
    }
    return RAD_OK;
}

/* Byte spans overlapping [lo, hi), shifted into segment-local coordinates. */
std::vector<std::pair<size_t, size_t>> slice_spans(
    const std::vector<std::pair<size_t, size_t>>& spans, size_t lo, size_t hi) {
    std::vector<std::pair<size_t, size_t>> out;
    for (const auto& s : spans) {
        if (s.second <= lo) continue;
        if (s.first >= hi) break;
        out.emplace_back(s.first > lo ? s.first - lo : 0, std::min(s.second, hi) - lo);
    }
    return out;
}

/* Clone a prepared Item so each concurrent readout question owns independent scheduler/encoder
 * lifecycle flags (encoded, queued, prefix_covered, cancelled, seg_done) without re-decoding or
 * re-patching the raw image bytes. */
std::shared_ptr<mm::Item> clone_prepared_item(const mm::Item& src) {
    auto dst = std::make_shared<mm::Item>();
    dst->kind = src.kind;
    dst->grid_t = src.grid_t;
    dst->grid_h = src.grid_h;
    dst->grid_w = src.grid_w;
    dst->n_patch = src.n_patch;
    dst->patch_dim = src.patch_dim;
    dst->pixels = src.pixels;
    dst->n_seg = src.n_seg;
    dst->seg_rows = src.seg_rows;
    dst->rows_w = src.rows_w;
    dst->rows_h = src.rows_h;
    dst->valid = src.valid;
    dst->chunk_staged = src.chunk_staged;
    dst->chunk_read = src.chunk_read;
    dst->segments = src.segments;
    dst->rope_1d = src.rope_1d;
    dst->patch_raster = src.patch_raster;
    dst->seg_prefix = src.seg_prefix;
    dst->prefix_at_origin = src.prefix_at_origin;
    dst->expand = src.expand;
    dst->seg_at = src.seg_at;
    dst->row_tokens = src.row_tokens;
    dst->types = src.types;
    dst->span_rows = src.span_rows;
    dst->key_hi = src.key_hi;
    dst->key_lo = src.key_lo;
    dst->embd = src.embd;
    dst->aux_embd = src.aux_embd;
    dst->align = src.align;
    dst->bound = src.bound;
    dst->align_dim = src.align_dim;
    dst->bound_dim = src.bound_dim;
    dst->encoded = src.encoded;
    return dst;
}

}  /* namespace */

bool readout_template_add(const ReadoutTemplate* t) {
    templates().push_back(t);
    return true;
}

int parse_readout_request(const std::string& body, const OaiDeps& d, const OaiLimits& lim,
                          const std::string& model_id, const ReadoutSettings& s,
                          int64_t max_tokens, ReadoutRequest* out, ApiError* err) {
    *out = ReadoutRequest{};
    const ReadoutTemplate* t = find_template(s.tmpl);
    if (!t) {
        *err = err_not_implemented("this container's readout template '" + s.tmpl +
                                   "' is not one this server builds prompts for");
        return RAD_E_UNSUPPORTED;
    }
    json b;
    RAD_TRY(parse_request_object(body, lim, &b, err));
    if (!only_keys(b, { "model", "state", "questions", "images" }, "", err)) return RAD_E_INVAL;
    if (!names_loaded_model(b, model_id, err)) return RAD_E_INVAL;
    if (!b.contains("state")) {
        *err = err_bad("state", "state is required");
        return RAD_E_INVAL;
    }
    const json& qs = b.contains("questions") ? b["questions"] : json();
    if (!qs.is_object() || qs.empty()) {
        *err = err_bad("questions", "questions must be an object mapping keys to questions");
        return RAD_E_INVAL;
    }
    if (qs.size() > kMaxDecisionQuestions) {
        *err = err_bad("questions", "at most " + std::to_string(kMaxDecisionQuestions) +
                                    " questions a request");
        return RAD_E_INVAL;
    }
    /* The pictures, where the template's release takes them, as their bytes. */
    json state = b["state"];
    std::vector<std::pair<MediaKind, std::vector<uint8_t>>> media;
    RAD_TRY(readout_pictures(b, *t, d, &state, &media, err));
    const int64_t cap = std::min<int64_t>(t->max_tokens, max_tokens);
    std::vector<std::shared_ptr<mm::Item>> prepared_items;
    const size_t n_qs = qs.size();
    size_t qi = 0;
    for (const auto& kv : qs.items()) {
        const bool last_q = qi + 1 == n_qs;
        ++qi;
        const std::string path = "questions." + kv.key();
        const json& q = kv.value();
        if (!q.is_object()) { *err = err_bad(path, "each question must be an object"); return RAD_E_INVAL; }
        const json ty = q.contains("type") ? q["type"] : json();
        if (!ty.is_string() || (ty != "choice" && ty != "noul" && ty != "score")) {
            *err = err_bad(path + ".type", "unsupported question type (expected choice, noul or score)");
            return RAD_E_INVAL;
        }
        ReadoutQuestion rq;
        rq.name = kv.key();
        rq.type = ty.get<std::string>();
        ReadoutOptions o;
        RAD_TRY(t->options(path, rq.type, q, &o, err));
        if (o.keys.empty() || o.keys.size() > kReadoutOptions) {
            *err = err_bad(path + ".criteria", "1 to 255 options a question (" +
                                               std::to_string(o.keys.size()) + " given)");
            return RAD_E_INVAL;
        }
        if (s.codes.size() < o.keys.size()) {
            *err = err_internal("the container carries fewer readout answer codes than options");
            return RAD_E_STATE;
        }
        /* Each chunk tokenized on its own with untrusted user spans protected against special
         * token injection; pictures are decoded/prepared once across all questions and cloned
         * per question so concurrent requests keep independent encoder lifecycle state. */
        bool placed_media = false;
        const std::string marker = RAD_MEDIA_MARKER;
        for (const ReadoutChunk& chunk : t->prompt(state, q, o, s.codes, media.size())) {
            if (!media.empty() && chunk.text.find(marker) != std::string::npos) {
                size_t marks = 0;
                for (size_t at = chunk.text.find(marker); at != std::string::npos;
                     at = chunk.text.find(marker, at + 1))
                    ++marks;
                if (placed_media || !rq.tokens.empty() || marks != media.size()) {
                    *err = err_bad(path, "the request's text contains \"" + marker +
                                         "\", which this server reserves");
                    return RAD_E_INVAL;
                }
                if (prepared_items.empty()) {
                    MediaOpts mo;
                    mo.several_pictures = media.size() > 1;
                    prepared_items.reserve(media.size());
                    for (size_t mi = 0; mi < media.size(); ++mi) {
                        std::shared_ptr<mm::Item> item;
                        std::string why;
                        const int st = d.mm->prepare(media[mi].first, media[mi].second, mo,
                                                     &item, &why);
                        if (st < 0 || !item) {
                            *err = err_bad("messages[].content[]",
                                           "the media could not be used: " +
                                           (why.empty() ? std::string(rad_strerror(st)) : why));
                            return st < 0 ? st : RAD_E_INVAL;
                        }
                        media[mi].second.clear();
                        media[mi].second.shrink_to_fit();
                        prepared_items.push_back(std::move(item));
                    }
                }
                auto pm = std::make_shared<mm::PromptMedia>();
                size_t pos = 0, mi = 0;
                for (;;) {
                    const size_t at = chunk.text.find(marker, pos);
                    const std::string seg =
                        chunk.text.substr(pos, at == std::string::npos ? std::string::npos
                                                                       : at - pos);
                    if (!seg.empty()) {
                        const auto seg_spans = slice_spans(chunk.input_spans, pos, pos + seg.size());
                        const std::vector<int32_t> ids =
                            seg_spans.empty()
                                ? d.tok->encode(seg, false, true)
                                : d.tok->encode_no_special_spans(seg, false, seg_spans);
                        rq.tokens.insert(rq.tokens.end(), ids.begin(), ids.end());
                    }
                    if (at == std::string::npos) break;
                    std::shared_ptr<mm::Item> item =
                        last_q ? std::move(prepared_items[mi])
                               : clone_prepared_item(*prepared_items[mi]);
                    mm::Placed pl;
                    pl.item = std::move(item);
                    pl.tok = (int32_t)rq.tokens.size();
                    rq.tokens.insert(rq.tokens.end(), pl.item->expand.begin(),
                                     pl.item->expand.end());
                    pm->items.push_back(std::move(pl));
                    ++mi;
                    pos = at + marker.size();
                }
                pm->layout();
                rq.media = std::move(pm);
                placed_media = true;
            } else {
                const std::vector<int32_t> ids =
                    chunk.input_spans.empty()
                        ? d.tok->encode(chunk.text, false, true)
                        : d.tok->encode_no_special_spans(chunk.text, false, chunk.input_spans);
                rq.tokens.insert(rq.tokens.end(), ids.begin(), ids.end());
            }
        }
        if ((int64_t)rq.tokens.size() > cap) {
            ApiError e = err_bad(path, "the prompt is " + std::to_string(rq.tokens.size()) +
                                       " tokens; at most " + std::to_string(cap) +
                                       " are read, and nothing is cut");
            e.code = "context_length_exceeded";
            e.n_prompt_tokens = (int64_t)rq.tokens.size();
            e.n_ctx = cap;
            *err = e;
            return RAD_E_INVAL;
        }
        rq.legend = std::move(o.legend);
        rq.keys = std::move(o.keys);
        out->input_tokens += (int64_t)rq.tokens.size();
        out->questions.push_back(std::move(rq));
    }
    return RAD_OK;
}

int readout_answer(const ReadoutQuestion& q, const std::vector<float>& row,
                   const ReadoutSettings& s, json* out, ApiError* err) {
    const ReadoutTemplate* t = find_template(s.tmpl);
    const size_t n = q.keys.size();
    if (!t || row.size() < n || n == 0 || !(s.temperature > 0.0) || !std::isfinite(s.temperature)) {
        *err = err_internal("the engine returned no readout for question " + q.name);
        return RAD_E_STATE;
    }
    for (size_t i = 0; i < n; ++i)
        if (!std::isfinite(row[i])) {
            *err = err_internal("question " + q.name + " scored a non-finite readout value");
            return RAD_E_STATE;
        }
    *out = t->answer(q, softmax_first(row, n, s.temperature));
    return RAD_OK;
}

}  /* namespace server */
}  /* namespace rad */
