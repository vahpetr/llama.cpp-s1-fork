/* filter_driver.cpp -- the image filter's pass driver (filter_driver.h) and the tiling (filter.h). */
#include "filter_driver.h"
#include "mm/imaging.h"
#include "rad_internal.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <new>

namespace rad {
namespace gen {

/* ================================================================== the tiling */
FilterInfo filter_info(const RadImageFilterDecl& d, const std::string& name) {
    FilterInfo i;
    i.name = name;
    i.scale = d.scale;
    i.tile = d.tile;
    i.halo = d.halo;
    i.scales = d.scales ? d.scales : (1u << d.scale);
    i.input = d.input;
    i.blend = d.blend;
    i.overlap = d.overlap;
    i.levels = d.levels;
    i.default_level = d.default_level;
    i.output = d.output;
    i.max_pixels = d.max_pixels > 0 ? d.max_pixels : (int64_t)16384 * 16384;
    return i;
}

FilterGrid filter_grid(int32_t w, int32_t h, int32_t in_t, int32_t halo) {
    FilterGrid g;
    g.w = w;
    g.h = h;
    g.in_t = in_t;
    g.halo = halo;
    g.core = in_t - 2 * halo;
    if (w <= 0 || h <= 0 || g.core <= 0) return g;
    for (int32_t x = 0; x < w; x += g.core) g.xs.push_back(x - halo);
    for (int32_t y = 0; y < h; y += g.core) g.ys.push_back(y - halo);
    return g;
}

/* Kandinsky ImageSR's tile_positions: every `stride` while a tile fits short of the end, then one
 * flush with it. */
static std::vector<int32_t> hann_positions(int32_t length, int32_t tile, int32_t stride) {
    std::vector<int32_t> p;
    if (length <= tile) return { 0 };
    for (int32_t x = 0; x < length - tile; x += stride) p.push_back(x);
    if (p.back() + tile < length) p.push_back(length - tile);
    return p;
}

FilterGrid filter_grid_hann(int32_t w, int32_t h, int32_t in_t, int32_t overlap_pct) {
    FilterGrid g;
    g.w = w;
    g.h = h;
    g.in_t = in_t;
    g.hann = true;
    if (w <= 0 || h <= 0 || in_t <= 0) return g;
    g.pw = std::max(w, in_t);
    g.ph = std::max(h, in_t);
    /* int(in_t * (1 - overlap)), as the pipeline truncates it */
    const int32_t stride = std::max(1, (int32_t)((double)in_t * (1.0 - overlap_pct / 100.0)));
    g.core = stride;
    g.xs = hann_positions(g.pw, in_t, stride);
    g.ys = hann_positions(g.ph, in_t, stride);
    return g;
}

int32_t filter_out_side(int32_t side, int32_t scale, double outscale) {
    const double f = outscale > 0.0 ? outscale : (double)scale;
    const double raw = (double)side * f;
    if (!std::isfinite(raw) || raw <= 1.0) return 1;
    if (raw >= (double)INT32_MAX) return INT32_MAX;
    return (int32_t)std::llround(raw);
}

/* Keys's cubic convolution at a = -0.75, torch's upsample_bicubic2d weights. */
static void cubic_weights(float t, float w[4]) {
    const float A = -0.75f;
    auto near = [&](float x) { return ((A + 2.0f) * x - (A + 3.0f)) * x * x + 1.0f; };
    auto far = [&](float x) { return ((A * x - 5.0f * A) * x + 8.0f * A) * x - 4.0f * A; };
    w[0] = far(t + 1.0f);
    w[1] = near(t);
    w[2] = near(1.0f - t);
    w[3] = far(2.0f - t);
}

void bicubic_resize_rgb(const float* src, int32_t sw, int32_t sh, float* dst, int32_t dw,
                        int32_t dh) {
    struct Tap { int32_t i[4]; float w[4]; };
    auto taps = [](int32_t in, int32_t out) {
        std::vector<Tap> v((size_t)out);
        const float sc = (float)in / (float)out;
        for (int32_t o = 0; o < out; ++o) {
            const float x = ((float)o + 0.5f) * sc - 0.5f;
            const float f = std::floor(x);
            const int32_t i0 = (int32_t)f;
            cubic_weights(x - f, v[(size_t)o].w);
            for (int k = 0; k < 4; ++k) v[(size_t)o].i[k] = std::clamp(i0 - 1 + k, 0, in - 1);
        }
        return v;
    };
    const std::vector<Tap> tx = taps(sw, dw), ty = taps(sh, dh);
    /* Rows first, into [sh, dw, 3], then columns. */
    std::vector<float> mid((size_t)sh * dw * 3);
    for (int32_t y = 0; y < sh; ++y) {
        const float* r = src + (size_t)y * sw * 3;
        float* m = mid.data() + (size_t)y * dw * 3;
        for (int32_t x = 0; x < dw; ++x) {
            const Tap& t = tx[(size_t)x];
            for (int c = 0; c < 3; ++c) {
                float v = 0.0f;
                for (int k = 0; k < 4; ++k) v += t.w[k] * r[(size_t)t.i[k] * 3 + c];
                m[(size_t)x * 3 + c] = v;
            }
        }
    }
    for (int32_t y = 0; y < dh; ++y) {
        const Tap& t = ty[(size_t)y];
        float* d = dst + (size_t)y * dw * 3;
        const float* m0 = mid.data() + (size_t)t.i[0] * dw * 3;
        const float* m1 = mid.data() + (size_t)t.i[1] * dw * 3;
        const float* m2 = mid.data() + (size_t)t.i[2] * dw * 3;
        const float* m3 = mid.data() + (size_t)t.i[3] * dw * 3;
        for (int32_t i = 0; i < dw * 3; ++i)
            d[i] = t.w[0] * m0[i] + t.w[1] * m1[i] + t.w[2] * m2[i] + t.w[3] * m3[i];
    }
}

/* ================================================================== the ticket */
void FilterTicket::progress(int64_t tiles_done, int64_t tiles_total) {
    std::lock_guard<std::mutex> lk(mu_);
    done_tiles_ = tiles_done;
    total_tiles_ = tiles_total;
}

void FilterTicket::set_picture(mm::FrameRGBA&& pic) {
    std::lock_guard<std::mutex> lk(mu_);
    pic_ = std::move(pic);
}

void FilterTicket::finish(int status, const std::string& why) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (done_) return;
        done_ = true;
        status_ = status;
        why_ = why;
    }
    cv_.notify_all();
}

bool FilterTicket::wait(int ms) {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait_for(lk, std::chrono::milliseconds(ms), [this] { return done_; });
    return done_;
}

bool FilterTicket::finished() const {
    std::lock_guard<std::mutex> lk(mu_);
    return done_;
}

int FilterTicket::status() const {
    std::lock_guard<std::mutex> lk(mu_);
    return status_;
}

std::string FilterTicket::why() const {
    std::lock_guard<std::mutex> lk(mu_);
    return why_;
}

mm::FrameRGBA FilterTicket::take_picture() {
    std::lock_guard<std::mutex> lk(mu_);
    return std::move(pic_);
}

void FilterTicket::progress_of(int64_t* tiles_done, int64_t* tiles_total) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (tiles_done) *tiles_done = done_tiles_;
    if (tiles_total) *tiles_total = total_tiles_;
}

/* ================================================================== the driver */
int64_t FilterDriver::device_bytes(const Program& prog) {
    if (!prog.is_image_filter()) return 0;
    return (int64_t)prog.filter.tile * prog.filter.tile * 3 * 4;   /* a pass's input */
}

int FilterDriver::init(const Program& prog, const std::vector<RankIO>& ranks) {
    fini();
    if (!prog.is_image_filter()) return RAD_E_STATE;
    decl_ = prog.filter;
    info_ = filter_info(decl_, prog.filt_name);
    ranks_ = ranks;
    in_bytes_ = (int64_t)decl_.tile * decl_.tile * 3 * 4;
    int64_t os = 0;
    for (int32_t sc : { 1, 2, 4, 8 })
        if (info_.serves(sc)) os = std::max<int64_t>(os, info_.out_tile(sc));
    out_n_ = os * os * (info_.mask() ? 1 : 3);
    in_host_ = static_cast<float*>(rad_dev_alloc(in_bytes_, RAD_MEM_HOST_PINNED));
    out_host_ = static_cast<float*>(rad_dev_alloc(out_n_ * 4, RAD_MEM_HOST_PINNED));
    if (!in_host_ || !out_host_) {
        RAD_ERR("image filter: no pinned host memory for a tile and its result (%lld + %lld bytes)",
                (long long)in_bytes_, (long long)(out_n_ * 4));
        fini();
        return RAD_E_NOMEM;
    }
    dev_.assign(ranks_.size(), nullptr);
    for (size_t r = 0; r < ranks_.size(); ++r) {
        const int st = rad_dev_set(ranks_[r].device);
        if (st < 0) {
            fini();
            return st;
        }
        dev_[r] = rad_dev_alloc(in_bytes_, RAD_MEM_DEVICE);
        if (!dev_[r]) {
            RAD_ERR("image filter: rank %zu has no room for a tile (%lld bytes)", r,
                    (long long)in_bytes_);
            fini();
            return RAD_E_NOMEM;
        }
    }
    if (!ranks_.empty()) {
        const int st = rad_dev_set(ranks_[0].device);
        if (st < 0) {
            fini();
            return st;
        }
    }
    hann_cache_n_ = 0;
    hann_cache_.clear();
    out_.assign(ranks_.size(), RadBatch{});
    fout_.assign(ranks_.size(), RadFilterBatch{});
    return RAD_OK;
}

void FilterDriver::fini() {
    for (size_t r = 0; r < dev_.size(); ++r)
        if (dev_[r]) {
            if (r < ranks_.size()) rad_dev_set(ranks_[r].device);
            rad_dev_free(dev_[r], RAD_MEM_DEVICE);
        }
    dev_.clear();
    if (!ranks_.empty()) rad_dev_set(ranks_[0].device);
    if (in_host_) rad_dev_free(in_host_, RAD_MEM_HOST_PINNED);
    if (out_host_) rad_dev_free(out_host_, RAD_MEM_HOST_PINNED);
    in_host_ = nullptr;
    out_host_ = nullptr;
}

int FilterDriver::submit(std::unique_ptr<FilterRequest> r, std::string* why) {
    if (!r || !r->ticket) return RAD_E_INVAL;
    auto no = [&](const std::string& w) {
        if (why) *why = w;
        return RAD_E_INVAL;
    };
    const mm::FrameRGBA& p = r->picture;
    if (p.w <= 0 || p.h <= 0 || p.rgba.size() != (size_t)p.w * p.h * 4)
        return no("the picture is empty or not decoded");
    if ((int64_t)p.w * p.h > info_.max_pixels)
        return no("the picture is " + std::to_string(p.w) + "x" + std::to_string(p.h) +
                  "; this model takes at most " + std::to_string(info_.max_pixels) + " pixels");
    if (!(r->outscale >= 0.0) || !std::isfinite(r->outscale) || r->outscale > 16.0)
        return no("outscale must be in (0, 16], or 0 for the scale itself");
    const int32_t sc = r->scale ? r->scale : decl_.scale;
    if (!info_.serves(sc)) {
        std::string list;
        for (int32_t v : { 1, 2, 4, 8 })
            if (info_.serves(v)) list += (list.empty() ? "" : ", ") + std::to_string(v);
        return no("scale " + std::to_string(r->scale) + " is not one this model serves (" + list +
                  ")");
    }
    if (r->level >= 0 && (info_.levels <= 0 || r->level >= info_.levels))
        return no(info_.levels ? "level must be 0.." + std::to_string(info_.levels - 1)
                               : std::string("this model has no strength levels"));
    if (r->width < 0 || r->height < 0 || (r->width == 0) != (r->height == 0))
        return no("the output size must name both sides");
    constexpr int64_t kMaxFilterSide = 32768;
    constexpr int64_t kMaxFilterArea = kMaxFilterSide * kMaxFilterSide;
    constexpr int64_t kMaxHannPixels = 16384LL * 16384LL;  /* 4 GiB for float3 acc + float wsum */
    const double fscale = r->outscale > 0.0 ? r->outscale : (double)sc;
    const double ow_d = r->width ? (double)r->width : std::round((double)p.w * fscale);
    const double oh_d = r->width ? (double)r->height : std::round((double)p.h * fscale);
    if (p.w > kMaxFilterSide || p.h > kMaxFilterSide ||
        (int64_t)p.w * sc > kMaxFilterSide || (int64_t)p.h * sc > kMaxFilterSide ||
        !std::isfinite(ow_d) || !std::isfinite(oh_d) ||
        ow_d > (double)kMaxFilterSide || oh_d > (double)kMaxFilterSide)
        return no("the picture or result side would be past 32768 pixels");
    int32_t ow = 0, oh = 0;
    filter_out_size(*r, sc, &ow, &oh);
    if ((int64_t)ow * oh > kMaxFilterArea ||
        (int64_t)p.w * sc * (int64_t)p.h * sc > kMaxFilterArea)
        return no("the result would be past 32768 x 32768 pixels");

    auto j = std::make_unique<Job>();
    j->scale = sc;
    j->level = r->level >= 0 ? r->level : info_.default_level;
    if (info_.input == RAD_FILTER_INPUT_RESIZE) {
        /* One tile, the whole picture. */
        j->grid.w = p.w;
        j->grid.h = p.h;
        j->grid.in_t = j->grid.core = info_.tile;
        j->grid.xs = { 0 };
        j->grid.ys = { 0 };
    } else {
        j->grid = info_.blend == RAD_FILTER_BLEND_HANN
                      ? filter_grid_hann(p.w, p.h, info_.in_tile(sc), info_.overlap)
                      : filter_grid(p.w, p.h, info_.in_tile(sc), info_.halo);
    }
    if (j->grid.tiles() <= 0 || j->grid.nx() <= 0 || j->grid.ny() <= 0)
        return no("invalid filter tile geometry");
    if (j->grid.hann) {
        const int64_t pw_s = (int64_t)j->grid.pw * sc;
        const int64_t ph_s = (int64_t)j->grid.ph * sc;
        if (pw_s > kMaxFilterSide || ph_s > kMaxFilterSide || pw_s * ph_s > kMaxHannPixels)
            return no("the padded HANN blend canvas exceeds the server's memory limit");
    }
    FilterTicket& t = *r->ticket;
    t.tiles = j->grid.tiles();
    t.t_submit_ns = (int64_t)rad_mono_ns();
    t.progress(0, j->grid.tiles());
    std::lock_guard<std::mutex> lk(mu_);
    if (closed_) {
        if (why) *why = closed_why_;
        return closed_status_;
    }
    j->id = next_id_++;
    j->req = std::move(r);
    jobs_.push_back(std::move(j));
    return RAD_OK;
}

void FilterDriver::shutdown(const char* why, int status) {
    std::lock_guard<std::mutex> lk(mu_);
    closed_ = true;
    closed_why_ = why ? why : "the engine stopped";
    closed_status_ = status;
    for (auto& j : jobs_) j->req->ticket->finish(status, closed_why_);
    jobs_.clear();
    pass_ = Pass{};
    rb_.clear();
}

void FilterDriver::fail_oom_locked(Job& j, const char* why) {
    std::vector<uint8_t>().swap(j.out);
    std::vector<float>().swap(j.acc);
    std::vector<float>().swap(j.wsum);
    std::vector<float>().swap(j.whole);
    j.finished = true;
    j.req->ticket->finish(RAD_E_NOMEM, why);
}

int64_t FilterDriver::queued() const {
    std::lock_guard<std::mutex> lk(mu_);
    int64_t n = 0;
    for (const auto& j : jobs_) if (!j->started) ++n;
    return n;
}

int64_t FilterDriver::running() const {
    std::lock_guard<std::mutex> lk(mu_);
    int64_t n = 0;
    for (const auto& j : jobs_) if (j->started) ++n;
    return n;
}

const RadBatch* FilterDriver::batch_for(int rank) const {
    if (rank < 0 || (size_t)rank >= out_.size() || pass_.tile < 0) return nullptr;
    return &out_[(size_t)rank];
}

/* Tile `j.next_tile` of the picture: its in_t x in_t pixels from the tile's origin, the picture's
 * edge repeated past its bounds, as 0..1 RGB; for a PRESCALED filter resized up to `tile` (bicubic,
 * clamped to 0..1 after, as the pipeline clamps its prepared tiles); for a RESIZE filter the whole
 * picture resized to `tile` (Lanczos). */
const RadBatch* FilterDriver::build(Job& j, int step) {
    const FilterGrid& g = j.grid;
    const int32_t T = decl_.tile, in_t = g.in_t;
    const int64_t t = j.next_tile;
    const int32_t x0 = g.xs[(size_t)(t % g.nx())], y0 = g.ys[(size_t)(t / g.nx())];
    mm::FrameRGBA small;
    if (info_.input == RAD_FILTER_INPUT_RESIZE) mm::resize_lanczos_rgba(j.req->picture, T, T, &small);
    const mm::FrameRGBA& p = info_.input == RAD_FILTER_INPUT_RESIZE ? small : j.req->picture;
    const bool pre = info_.input == RAD_FILTER_INPUT_PRESCALED && in_t != T;
    float* stage = in_host_;
    if (pre) {
        lq_.resize((size_t)in_t * in_t * 3);
        stage = lq_.data();
    }
    const float k = 1.0f / 255.0f;
    for (int32_t y = 0; y < in_t; ++y) {
        const int32_t sy = std::clamp(y0 + y, 0, p.h - 1);
        const uint8_t* src = p.rgba.data() + (size_t)sy * p.w * 4;
        float* dst = stage + (size_t)y * in_t * 3;
        for (int32_t x = 0; x < in_t; ++x) {
            const int32_t sx = std::clamp(x0 + x, 0, p.w - 1);
            dst[3 * x]     = (float)src[4 * sx] * k;
            dst[3 * x + 1] = (float)src[4 * sx + 1] * k;
            dst[3 * x + 2] = (float)src[4 * sx + 2] * k;
        }
    }
    if (pre) {
        bicubic_resize_rgb(lq_.data(), in_t, in_t, in_host_, T, T);
        for (size_t i = 0, n = (size_t)T * T * 3; i < n; ++i)
            in_host_[i] = std::clamp(in_host_[i], 0.0f, 1.0f);
    }
    for (size_t r = 0; r < ranks_.size(); ++r) {
        const int st = rad_memcpy_async(dev_[r], in_host_, in_bytes_, ranks_[r].stream);
        if (st < 0) { fatal_ = st; return nullptr; }
        RadBatch& B = out_[r];
        RadFilterBatch& F = fout_[r];
        B = RadBatch{};
        B.step = step;
        B.phase = RAD_PHASE_PREFILL;
        B.n_tok = (int64_t)T * T;
        B.n_seq = 1;
        B.max_q_len = T * T;
        B.max_q_len_prefill = T * T;
        B.gen = RAD_GEN_PASS_FILTER;
        F = RadFilterBatch{};
        F.pixels = static_cast<const float*>(dev_[r]);
        F.tile = T;
        F.scale = j.scale;
        F.level = j.level;
        B.filt_b = &F;
    }
    pass_.job = j.id;
    pass_.tile = t;
    const int64_t os = info_.out_tile(j.scale);
    rb_.assign(1, Readback{ decl_.image_out, os * os * (info_.mask() ? 1 : 3) * 4, out_host_ });
    return &out_[0];
}

const RadBatch* FilterDriver::next(int step) {
    std::lock_guard<std::mutex> lk(mu_);
    pass_ = Pass{};
    rb_.clear();
    if (closed_) return nullptr;
    for (auto it = jobs_.begin(); it != jobs_.end();) {
        Job& j = **it;
        const bool cancelled = j.req->ticket->cancel.load(std::memory_order_acquire);
        if (!(cancelled || j.finished)) { ++it; continue; }
        if (cancelled && !j.finished)
            j.req->ticket->finish(RAD_E_CANCELLED, "the request was cancelled");
        it = jobs_.erase(it);
    }
    if (jobs_.empty()) return nullptr;
    Job& j = *jobs_.front();
    try {
        if (!j.started) {
            j.started = true;
            j.req->ticket->t_start_ns = (int64_t)rad_mono_ns();
            const int64_t sc = j.scale;
            if (info_.input == RAD_FILTER_INPUT_RESIZE) {
                /* done() keeps the pass's result whole. */
            } else if (j.grid.hann) {
                const size_t n_px = (size_t)((int64_t)j.grid.pw * sc) * (size_t)((int64_t)j.grid.ph * sc);
                j.acc.assign(n_px * 3, 0.0f);
                j.wsum.assign(n_px, 0.0f);
            } else {
                const size_t n_px = (size_t)((int64_t)j.grid.w * sc) * (size_t)((int64_t)j.grid.h * sc);
                j.out.assign(n_px * 3, 0);
            }
        }
        return build(j, step);
    } catch (const std::bad_alloc&) {
        fail_oom_locked(j, "image filter workspace allocation failed");
        return nullptr;
    }
}

/* A RESIZE filter's result: the pass's tile as 8-bit RGB, or a mask (its range stretched to 0..1
 * first when the model asks) in R, G and B, opaque; resized back to the picture's size. */
static mm::FrameRGBA whole_picture(const FilterInfo& info, const std::vector<float>& v, int32_t w,
                                   int32_t h) {
    const int32_t T = info.tile;
    const size_t n = (size_t)T * T;
    float lo = 0.0f, hi = 1.0f;
    if (info.output == RAD_FILTER_OUTPUT_MASK_STRETCH) {
        const auto [mn, mx] = std::minmax_element(v.begin(), v.begin() + (ptrdiff_t)n);
        lo = *mn;
        hi = *mx > *mn ? *mx : *mn + 1.0f;
    }
    mm::FrameRGBA tile;
    tile.w = tile.h = T;
    tile.rgba.resize(n * 4);
    auto u8 = [&](float x) {
        return (uint8_t)std::lround(std::clamp((x - lo) / (hi - lo), 0.0f, 1.0f) * 255.0f);
    };
    for (size_t i = 0; i < n; ++i) {
        for (int c = 0; c < 3; ++c) tile.rgba[4 * i + c] = u8(info.mask() ? v[i] : v[3 * i + c]);
        tile.rgba[4 * i + 3] = 255;
    }
    mm::FrameRGBA out;
    mm::resize_lanczos_rgba(tile, w, h, &out);
    return out;
}

/* The finished output, resized to the request's factor when that is not the model's, with the
 * picture's alpha (resized alike) or opaque. A mask is the picture's size and opaque. */
void FilterDriver::finish_locked(Job& j) {
    const int32_t s = j.scale;
    const mm::FrameRGBA& in = j.req->picture;
    FilterTicket& t = *j.req->ticket;
    if (info_.mask()) {
        t.set_picture(whole_picture(info_, j.whole, in.w, in.h));
        std::vector<float>().swap(j.whole);
        t.t_done_ns = (int64_t)rad_mono_ns();
        j.finished = true;
        t.finish(RAD_OK);
        return;
    }
    mm::FrameRGBA up;
    if (info_.input == RAD_FILTER_INPUT_RESIZE) {
        up = whole_picture(info_, j.whole, in.w, in.h);
        std::vector<float>().swap(j.whole);
    } else if (j.grid.hann) {
        up.w = in.w * s;
        up.h = in.h * s;
        up.rgba.resize((size_t)up.w * up.h * 4);
        /* The weighted mean, cropped to the picture (the padding dropped). */
        const int64_t PW = (int64_t)j.grid.pw * s;
        for (int32_t y = 0; y < up.h; ++y)
            for (int32_t x = 0; x < up.w; ++x) {
                const size_t o = (size_t)y * (size_t)PW + (size_t)x, i = (size_t)y * (size_t)up.w + (size_t)x;
                const float inv = 1.0f / std::max(j.wsum[o], 1e-6f);
                for (int c = 0; c < 3; ++c) {
                    const float v = std::clamp(j.acc[3 * o + c] * inv, 0.0f, 1.0f);
                    up.rgba[4 * i + c] = (uint8_t)std::lround(v * 255.0f);
                }
                up.rgba[4 * i + 3] = 255;
            }
        std::vector<float>().swap(j.acc);
        std::vector<float>().swap(j.wsum);
    } else {
        up.w = in.w * s;
        up.h = in.h * s;
        up.rgba.resize((size_t)up.w * up.h * 4);
        for (size_t i = 0, n = (size_t)up.w * up.h; i < n; ++i) {
            up.rgba[4 * i]     = j.out[3 * i];
            up.rgba[4 * i + 1] = j.out[3 * i + 1];
            up.rgba[4 * i + 2] = j.out[3 * i + 2];
            up.rgba[4 * i + 3] = 255;
        }
    }
    std::vector<uint8_t>().swap(j.out);
    bool alpha = false;
    for (size_t i = 3; i < in.rgba.size(); i += 4)
        if (in.rgba[i] != 255) { alpha = true; break; }
    if (alpha) {
        mm::FrameRGBA a;
        mm::resize_lanczos_rgba(in, up.w, up.h, &a);
        for (size_t i = 3; i < up.rgba.size(); i += 4) up.rgba[i] = a.rgba[i];
    }
    int32_t ow = 0, oh = 0;
    filter_out_size(*j.req, s, &ow, &oh);
    if (ow != up.w || oh != up.h) {
        mm::FrameRGBA r;
        mm::resize_lanczos_rgba(up, ow, oh, &r);
        t.set_picture(std::move(r));
    } else {
        t.set_picture(std::move(up));
    }
    t.t_done_ns = (int64_t)rad_mono_ns();
    j.finished = true;
    t.finish(RAD_OK);
}

/* The tile's result into the output. CROP: its centre, (core * scale)^2 pixels from (halo * scale,
 * halo * scale), clipped at the picture's right and bottom edges, each value clamp(x, 0, 1) * 255
 * rounded to nearest. HANN: all of it, clamped to 0..1 and weighted by the tile's window (flat over
 * the half facing a picture edge), into the sums finish_locked() divides. RESIZE: all of it, kept
 * for finish_locked(). */
int FilterDriver::done() {
    std::lock_guard<std::mutex> lk(mu_);
    Job* jp = nullptr;
    for (auto& j : jobs_) if (j->id == pass_.job) jp = j.get();
    if (jp && pass_.tile >= 0) {
        Job& j = *jp;
        const FilterGrid& g = j.grid;
        const int32_t s = j.scale, T = info_.out_tile(s);
        const int32_t tx = (int32_t)(pass_.tile % g.nx()), ty = (int32_t)(pass_.tile / g.nx());
        try {
            if (info_.input == RAD_FILTER_INPUT_RESIZE) {
                j.whole.assign(out_host_, out_host_ + (size_t)T * T * (info_.mask() ? 1 : 3));
            } else if (g.hann) {
                auto fill_window = [&](std::vector<float>& w, int32_t n, bool lo, bool hi) {
                    w.resize((size_t)n);
                    if (info_.overlap <= 0 || n <= 1) {
                        std::fill(w.begin(), w.end(), 1.0f);
                        return;
                    }
                    if (hann_cache_n_ != n) {
                        hann_cache_.resize((size_t)n);
                        const double pi = 3.14159265358979323846;
                        for (int32_t i = 0; i < n; ++i)
                            hann_cache_[(size_t)i] = (float)(0.5 - 0.5 * std::cos(2.0 * pi * i / n));
                        hann_cache_n_ = n;
                    }
                    std::copy(hann_cache_.begin(), hann_cache_.end(), w.begin());
                    if (lo) for (int32_t i = 0; i < n / 2; ++i) w[(size_t)i] = 1.0f;
                    if (hi) for (int32_t i = n / 2; i < n; ++i) w[(size_t)i] = 1.0f;
                };
                fill_window(hann_wy_, T, ty == 0, ty == g.ny() - 1);
                fill_window(hann_wx_, T, tx == 0, tx == g.nx() - 1);
                const int64_t PW = (int64_t)g.pw * s;
                const int64_t ox = (int64_t)g.xs[(size_t)tx] * s, oy = (int64_t)g.ys[(size_t)ty] * s;
                for (int32_t y = 0; y < T; ++y) {
                    const float* src = out_host_ + (size_t)y * T * 3;
                    const size_t row = (size_t)(oy + y) * (size_t)PW + (size_t)ox;
                    const float wy = hann_wy_[(size_t)y];
                    for (int32_t x = 0; x < T; ++x) {
                        const float w = wy * hann_wx_[(size_t)x];
                        float* a = j.acc.data() + (row + x) * 3;
                        /* Each tile clamped before it blends, as the pipeline clamps its decode. */
                        a[0] += std::clamp(src[3 * x], 0.0f, 1.0f) * w;
                        a[1] += std::clamp(src[3 * x + 1], 0.0f, 1.0f) * w;
                        a[2] += std::clamp(src[3 * x + 2], 0.0f, 1.0f) * w;
                        j.wsum[row + x] += w;
                    }
                }
            } else {
                const int64_t H = (int64_t)g.halo * s;
                const int64_t W = (int64_t)g.w * s, Hh = (int64_t)g.h * s, C = (int64_t)g.core * s;
                const int64_t ox = (int64_t)tx * C, oy = (int64_t)ty * C;
                const int64_t cw = std::min(C, W - ox), ch = std::min(C, Hh - oy);
                for (int64_t y = 0; y < ch; ++y) {
                    const float* src = out_host_ + ((size_t)(H + y) * T + (size_t)H) * 3;
                    uint8_t* dst = j.out.data() + ((size_t)(oy + y) * (size_t)W + (size_t)ox) * 3;
                    for (int64_t i = 0; i < cw * 3; ++i) {
                        const float v = std::clamp(src[i], 0.0f, 1.0f);
                        dst[i] = (uint8_t)std::lround(v * 255.0f);
                    }
                }
            }
            ++j.next_tile;
            j.req->ticket->progress(j.next_tile, g.tiles());
            if (j.next_tile >= g.tiles()) finish_locked(j);
        } catch (const std::bad_alloc&) {
            fail_oom_locked(j, "image filter output allocation failed");
        }
    }
    pass_ = Pass{};
    rb_.clear();
    return RAD_OK;
}

}  /* namespace gen */
}  /* namespace rad */
