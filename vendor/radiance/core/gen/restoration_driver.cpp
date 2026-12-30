// SPDX-License-Identifier: Apache-2.0
#include "restoration_driver.h"

#include "device/device.h"
#include "mm/imaging.h"
#include "rad_internal.h"
#include "rad_plugin.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <new>
#include <numeric>
#include <numbers>
#include <span>

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

namespace rad::gen {
namespace {

constexpr int64_t channels = 3;

int64_t tile_bytes(const RadRestorationDecl& d) {
    return channels * d.tile_side * d.tile_side * sizeof(uint16_t);
}

// Windows of `size` frames spread evenly over the clip, overlapping by at least a quarter as
// RestorationTiles' tiles do; a streaming model's are consecutive and start `history` frames early.
std::vector<int> window_starts(int frames, const RadRestorationDecl& d) {
    const int size = std::min(frames, d.clip_frames);
    if (d.clip_history) {
        std::vector<int> starts((frames + d.clip_delay + d.clip_frames - 1) / d.clip_frames);
        for (size_t w = 0; w < starts.size(); ++w) starts[w] = int(w) * d.clip_frames - d.clip_history;
        return starts;
    }
    if (frames <= size) return {0};
    const int span = frames - size, stride = std::max(1, 3 * size / 4);
    const int count = (span + stride - 1) / stride + 1;
    std::vector<int> starts(count);
    for (int i = 0; i < count; ++i) starts[i] = int(int64_t(span) * i / (count - 1));
    return starts;
}

// `bytes` of an unlinked temporary file, reserved on its disk and mapped, so the kernel pages them
// out; null when they do not fit.
std::shared_ptr<uint8_t> map_temporary(size_t bytes) {
    if (bytes == 0) return nullptr;
    std::error_code error;
    std::string path = (std::filesystem::temp_directory_path(error) / "radiance-clip-XXXXXX").string();
    const int fd = error ? -1 : mkstemp(path.data());
    if (fd < 0) return nullptr;
    unlink(path.c_str());
    void* data = MAP_FAILED;
    if (posix_fallocate(fd, 0, off_t(bytes)) == 0)
        data = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (data == MAP_FAILED) return nullptr;
    return {static_cast<uint8_t*>(data), [bytes](uint8_t* p) { munmap(p, bytes); }};
}

} // namespace

RestorationDriver::~RestorationDriver() { fini(); }

void RestorationDriver::fini() {
    if (stream_) rad_stream_sync(stream_);
    if (staged_) {
        rad_dev_set(device_);
        rad_dev_free(staged_, RAD_MEM_DEVICE);
        staged_ = nullptr;
    }
    if (input_) {
        rad_dev_free(input_, RAD_MEM_HOST_PINNED);
        input_ = nullptr;
    }
    if (output_) {
        rad_dev_free(output_, RAD_MEM_HOST_PINNED);
        output_ = nullptr;
    }
    input_in_flight_ = false;
    bytes_ = 0;
    cu_off_ = 0;
    clip_capacity_ = 0;
}

int64_t RestorationDriver::device_bytes(const Program& prog, EncodeGeometry geometry) {
    const int64_t still = align_up(tile_bytes(prog.restoration), 16) + 2 * sizeof(int32_t);
    const int64_t frames = prog.restoration.clip_frames;
    if (frames == 0) return still;
    const int side = prog.restoration.tile_side;
    const int64_t shape[] = {frames, side, side, channels};
    std::array<int32_t, 25> dims{};
    if (!geometry ||
        geometry(RAD_GEN_PASS_VENCODE, shape, dims.data(), dims.size()) != dims.size() ||
        dims[23] < frames || int64_t(dims[23]) * side * side > INT32_MAX) return RAD_E_SHAPE;
    return std::max<int64_t>(still, int64_t(dims[23]) * side * side * channels * sizeof(float)
                                    + 4 * sizeof(uint32_t) + sizeof(dims));
}

int RestorationDriver::init(const Program& prog, int device, RadStream stream, EncodeGeometry geometry) {
    fini();
    decl_ = prog.restoration;
    device_ = device;
    stream_ = stream;
    bytes_ = tile_bytes(decl_);
    cu_off_ = align_up(bytes_, 16);
    const auto bytes = device_bytes(prog, geometry);
    if (bytes < 0) return bytes;
    if (decl_.clip_frames) {
        clip_geometry_ = geometry;
        clip_capacity_ = bytes - 4 * sizeof(uint32_t) - sizeof(clip_dims_);
    }
    input_ = static_cast<uint16_t*>(rad_dev_alloc(bytes, RAD_MEM_HOST_PINNED));
    output_ = static_cast<uint16_t*>(rad_dev_alloc(bytes_, RAD_MEM_HOST_PINNED));
    const int status = rad_dev_set(device_);
    if (status < 0) {
        fini();
        return status;
    }
    staged_ = static_cast<uint16_t*>(rad_dev_alloc(bytes, RAD_MEM_DEVICE));
    if (!input_ || !output_ || !staged_) {
        fini();
        return RAD_E_NOMEM;
    }

    const int side = decl_.tile_side;
    info_.name = "restoration";
    info_.scale = 4;
    info_.scales = (1u << 1) | (1u << 2) | (1u << 4);
    info_.tile = side;
    info_.input = RAD_FILTER_INPUT_PRESCALED;
    info_.blend = RAD_FILTER_BLEND_HANN;
    info_.overlap = 25;
    info_.max_pixels = restoration_max_pixels;
    info_.strength = true;
    geometry_[1] = geometry_[2] = side;
    const int32_t rows = (side / decl_.latent_scale) * (side / decl_.latent_scale);
    const auto* cu_device = reinterpret_cast<int32_t*>(reinterpret_cast<char*>(staged_) + cu_off_);
    tile_.n_px = 1;
    tile_.px = staged_;
    tile_.px_h = geometry_;
    tile_.px_cu = cu_device;
    tile_.img_cu = cu_device;
    tile_.dec_width = tile_.dec_height = side;
    batch_.gen_b = &tile_;
    batch_.n_tok = rows;
    batch_.n_seq = 1;
    batch_.cu_seqlens = cu_device;
    batch_.n_plugin_words = 1;
    return RAD_OK;
}

int RestorationDriver::submit(std::unique_ptr<FilterRequest> r, std::string* why) {
    if (!r || !r->ticket) return RAD_E_INVAL;
    auto no = [&](const std::string& w) {
        if (why) *why = w;
        return RAD_E_INVAL;
    };
    const mm::FrameRGBA& p = r->picture;
    if (p.w <= 0 || p.h <= 0 || p.rgba.size() != size_t(p.w) * p.h * 4)
        return no("the picture is empty or not decoded");
    const int32_t scale = r->scale ? r->scale : info_.scale;
    if (!info_.serves(scale)) return no("scale " + std::to_string(r->scale) + " is not one this model serves (1, 2, 4)");
    if (r->level >= 0) return no("this model has no strength levels");
    if (!(r->strength >= 0.0 && r->strength <= 1.0)) return no("strength must be in [0, 1]");
    if (!(r->outscale >= 0.0) || !std::isfinite(r->outscale) || r->outscale > 16.0)
        return no("outscale must be in (0, 16], or 0 for the scale itself");
    if (r->width < 0 || r->height < 0 || (r->width == 0) != (r->height == 0))
        return no("the output size must name both sides");
    int32_t ow = 0, oh = 0;
    filter_out_size(*r, scale, &ow, &oh);
    if (int64_t(p.w) * p.h * scale * scale > restoration_max_pixels ||
        int64_t(ow) * oh > restoration_max_pixels)
        return no("the result would be past " + std::to_string(restoration_max_pixels) + " pixels");
    FilterTicket& t = *r->ticket;
    t.tiles = int64_t(RestorationTiles::count(p.w, p.h, scale, decl_.tile_side));
    t.t_submit_ns = int64_t(rad_mono_ns());
    t.progress(0, t.tiles);
    std::lock_guard lock(mutex_);
    if (closed_) {
        if (why) *why = "the restoration engine stopped";
        return RAD_E_STATE;
    }
    waiting_.push_back(std::move(r));
    return RAD_OK;
}

int RestorationDriver::submit(ClipRestorationRequest request, std::string* why) {
    auto no = [&](int rc, const char* msg) {
        if (why) *why = msg;
        return rc;
    };
    if (!decl_.clip_frames) return no(RAD_E_UNSUPPORTED, "this restoration model does not accept fresh clips");
    if (!request.ticket || !request.source || request.source->frames < 1 ||
        request.source->frames > restoration_max_frames(decl_) || !info_.serves(request.factor) ||
        !std::isfinite(request.fps) || request.fps <= 0 || !(request.strength >= 0 && request.strength <= 1))
        return no(RAD_E_INVAL, "invalid restoration frame count, frame rate, factor, strength or ticket");
    const auto& source = *request.source;
    const int side = restoration_max_clip_side(decl_) / request.factor;
    if (source.width < 1 || source.height < 1 || source.width > side || source.height > side)
        return no(RAD_E_SHAPE, "the clip's sides are not ones this model upscales");
    const int width = source.width * request.factor, height = source.height * request.factor;
    if (width % decl_.latent_scale || height % decl_.latent_scale)
        return no(RAD_E_SHAPE, "scaled clip does not fit the encoder geometry");
    // Every tile has the same sides; tiles start at multiples of the factor, so each stages from a
    // crop of its source frames.
    std::optional<ClipTiles> tiles;
    tiles.emplace(width, height, decl_.tile_side, std::lcm(decl_.latent_scale, request.factor));
    const auto& tile = tiles->tiles().front();
    const int frames = source.frames;
    const int count = decl_.clip_history ? decl_.clip_frames : std::min(frames, decl_.clip_frames);
    const int64_t shape[] = {count, tile.height, tile.width, channels};
    decltype(clip_dims_) dims{};
    if (clip_geometry_(RAD_GEN_PASS_VENCODE, shape, dims.data(), dims.size()) != dims.size() ||
        dims[0] != count || dims[1] <= 0 || dims[2] <= 0 || dims[3] < 0 || dims[23] < count || dims[24] <= 0 ||
        int64_t(dims[23]) * tile.width * tile.height * channels * sizeof(float) > uint64_t(clip_capacity_))
        return no(RAD_E_SHAPE, "scaled clip does not fit the encoder geometry");
    std::lock_guard lock(mutex_);
    if (closed_ || request_ || !waiting_.empty() || clip_)
        return no(closed_ ? RAD_E_STATE : RAD_E_FULL,
                  closed_ ? "the restoration engine stopped" : "the restoration engine is busy");
    if (decl_.clip_history && tiles->tiles().size() > 1) {
        clip_file_ = map_temporary(size_t(channels) * size_t(width) * size_t(height) * size_t(frames));
        if (!clip_file_) return no(RAD_E_NOMEM, "the temporary directory has no room for the upscaled clip");
    }
    clip_dims_ = dims;
    clip_starts_ = window_starts(frames, decl_);
    clip_window_ = 0;
    clip_tiles_ = std::move(tiles);
    clip_tile_ = 0;
    clip_source_.clear();
    clip_source_first_ = 0;
    clip_pending_.assign(clip_tiles_->tiles().size(), {});
    request.ticket->frames = frames;
    request.ticket->width = width;
    request.ticket->height = height;
    // Progress is counted in the passes of every tile of every window: encode, step and decode.
    request.ticket->steps = int32_t(3 * clip_starts_.size() * clip_tiles_->tiles().size());
    request.ticket->fps = request.fps;
    video_ = {};
    video_.enc_kind = RAD_ENC_VIDEO;
    video_.enc_height = tile.height;
    video_.enc_width = tile.width;
    video_.enc_frames = dims[23];
    video_.geom.frames = video_.n_frames_out = count;
    video_.geom.lat_h = dims[1];
    video_.geom.lat_w = dims[2];
    video_.geom.n_text = dims[3];
    video_.geom.lat_frames = dims[24];
    video_.n_steps = 1;
    video_.n_chunks = int32_t(clip_starts_.size());
    clip_batch_ = {};
    clip_batch_.n_seq = 1;
    clip_batch_.phase = RAD_PHASE_PREFILL;
    clip_batch_.vgen_b = &video_;
    clip_.emplace(std::move(request));
    pass_ = RAD_GEN_PASS_VENCODE;
    return RAD_OK;
}

/* Holds the source frames [first, last], both within the clip, and drops those before. */
int RestorationDriver::read_source(int first, int last, std::string* why) {
    if (first < clip_source_first_) {
        RAD_TRY(clip_->source->rewind(why));
        clip_source_.clear();
        clip_source_first_ = 0;
    }
    while (clip_source_first_ + int(clip_source_.size()) <= last) {
        RAD_TRY(clip_->source->next(&clip_source_.emplace_back(), why));
        if (clip_source_first_ < first) {
            clip_source_.pop_front();
            ++clip_source_first_;
        }
    }
    for (; clip_source_first_ < first; ++clip_source_first_) clip_source_.pop_front();
    return RAD_OK;
}

const RadBatch* RestorationDriver::next_clip(int step) {
    const int w = video_.enc_width, h = video_.enc_height;
    const int64_t plane = int64_t(w) * h * channels;
    if (pass_ == RAD_GEN_PASS_VENCODE) {
        // Wait for the caller to take the upscaled frames rather than queue the clip's.
        if (clip_->ticket->count([](const VideoEvent& e) { return e.kind == VideoEvent::FRAMES; }) > 1)
            return nullptr;
        if (input_in_flight_ && stream_) {
            rad_stream_sync(stream_);
            input_in_flight_ = false;
        }
        auto* pixels = reinterpret_cast<float*>(input_);
        const auto& tile = clip_tiles_->tiles()[clip_tile_];
        const int last = clip_->ticket->frames - 1, start = clip_starts_[clip_window_];
        const int staged = decl_.clip_history ? video_.enc_frames : video_.geom.frames;
        // The frames the decoder writes are read too, for their blend with the source.
        const int written = window_first(clip_window_);
        std::string why;
        if (const int status = read_source(
                std::clamp(std::min(start, written), 0, last),
                std::clamp(std::max(start + staged, written + video_.n_frames_out) - 1, 0, last), &why);
            status < 0) {
            finish(status, why.c_str());
            return nullptr;
        }
        for (int i = 0; i < staged; ++i, pixels += plane) {
            const auto& frame = clip_source_[std::clamp(start + i, 0, last) - clip_source_first_];
            ClipTiles::stage(frame.rgb, frame.w, frame.h, clip_->factor, tile, pixels);
        }
        for (int i = staged; i < video_.enc_frames; ++i)
            pixels = std::copy_n(pixels - plane, plane, pixels);
        const auto samples = plane * video_.enc_frames;
        const uint64_t noise = clip_->seed + (decl_.clip_history ? clip_window_ : 0);
        auto* seed = reinterpret_cast<uint32_t*>(pixels);
        seed[0] = uint32_t(noise);
        seed[1] = uint32_t(noise >> 32);
        seed[2] = seed[0];
        seed[3] = seed[1] ^ 0x80000000u;
        // As in VideoDriver, host-side encoder ops also read this pinned table.
        auto* geom = reinterpret_cast<int32_t*>(seed + 4);
        std::copy(clip_dims_.begin(), clip_dims_.end(), geom);
        video_.enc_geom_d = geom;
        video_.enc_pixels = reinterpret_cast<float*>(staged_);
        video_.seed = reinterpret_cast<uint32_t*>(staged_) + samples;
        fatal_ = rad_memcpy_async(staged_, input_, samples * sizeof(float) + 4 * sizeof(uint32_t), stream_);
        if (fatal_ < 0) return nullptr;
        input_in_flight_ = true;
    }
    video_.chunk = int32_t(clip_window_);
    clip_batch_.n_tok = 0;
    if (pass_ == RAD_GEN_PASS_VSTEP)
        clip_batch_.n_tok = int64_t(video_.geom.lat_frames) * (h / decl_.latent_scale) *
                            (w / decl_.latent_scale) + video_.geom.n_text;
    if (pass_ == RAD_GEN_PASS_VDECODE)
        readbacks_.push_back({decl_.clip_output, plane * video_.n_frames_out, input_});
    clip_batch_.step = step;
    clip_batch_.gen = pass_;
    return &clip_batch_;
}

/* The clip frame a window's decoder writes first; a streaming model's trail its staged frames. */
int RestorationDriver::window_first(size_t window) const {
    return decl_.clip_history ? int(window) * decl_.clip_frames - decl_.clip_delay : clip_starts_[window];
}

int RestorationDriver::done_clip() {
    if (clip_->ticket->cancel.load()) {
        finish(RAD_E_CANCELLED, "the restoration was cancelled");
        return RAD_OK;
    }
    const int pass = pass_ == RAD_GEN_PASS_VENCODE ? 1 : pass_ == RAD_GEN_PASS_VSTEP ? 2 : 3;
    VideoEvent step;
    step.kind = VideoEvent::STEP;
    const size_t tiles = clip_tiles_->tiles().size();
    step.steps_done = int32_t(3 * (clip_file_ ? clip_tile_ * clip_starts_.size() + clip_window_
                                              : clip_window_ * tiles + clip_tile_) + pass);
    clip_->ticket->push(std::move(step));
    if (pass_ == RAD_GEN_PASS_VENCODE) {
        pass_ = RAD_GEN_PASS_VSTEP;
        return RAD_OK;
    }
    if (pass_ == RAD_GEN_PASS_VSTEP) {
        pass_ = RAD_GEN_PASS_VDECODE;
        return RAD_OK;
    }
    const auto& tile = clip_tiles_->tiles()[clip_tile_];
    const int64_t plane = int64_t(channels) * tile.width * tile.height, width = clip_->ticket->width;
    const int64_t frame_bytes = int64_t(channels) * width * clip_->ticket->height;
    const int n = video_.n_frames_out, first = window_first(clip_window_);
    const int next = clip_window_ + 1 < clip_starts_.size() ? window_first(clip_window_ + 1) : first + n;
    auto* rgb = reinterpret_cast<uint8_t*>(input_);
    // Each window cross-fades from the one before over the frames they share; a streaming
    // model's windows share none.
    auto& pending = clip_pending_[clip_tile_];
    const int shared = int(pending.size() / size_t(plane));
    const uint8_t* before = pending.data();
    for (int f = 0; f < shared; ++f) {
        const float a = 0.5f - 0.5f * std::cos(std::numbers::pi_v<float> * (f + 1) / (shared + 1));
        for (int64_t i = 0; i < plane; ++i, ++before)
            rgb[int64_t(f) * plane + i] = static_cast<uint8_t>(std::lround(*before + a * (rgb[int64_t(f) * plane + i] - *before)));
    }
    // The frames no later window reaches are the tile's own, blended in over the tiles before it.
    const int own = std::clamp(next - first, 0, n);
    const int begin = std::max(first, 0), end = std::min<int>(first + own, clip_->ticket->frames);
    const size_t bytes = size_t(std::max(end - begin, 0)) * size_t(frame_bytes);
    if (!clip_file_) clip_rgb_.resize(bytes);
    uint8_t* frames = clip_file_ ? clip_file_.get() + int64_t(begin) * frame_bytes : clip_rgb_.data();
    const auto shares = clip_tiles_->shares(clip_tile_);
    const float strength = float(clip_->strength);
    std::vector<float> source(strength < 1 ? size_t(plane) : 0);
    for (int f = begin; f < end; ++f) {
        if (strength < 1) {
            const auto& from = clip_source_[f - clip_source_first_];
            ClipTiles::stage(from.rgb, from.w, from.h, clip_->factor, tile, source.data());
        }
        const float* resized = source.data();
        const uint8_t* in = rgb + int64_t(f - first) * plane;
        const float* share = shares.data();
        uint8_t* frame = frames + int64_t(f - begin) * frame_bytes;
        for (int y = 0; y < tile.height; ++y) {
            uint8_t* out = frame + (int64_t(tile.y + y) * width + tile.x) * channels;
            for (int x = 0; x < tile.width; ++x, ++share)
                for (int c = 0; c < channels; ++c, ++out, ++in) {
                    float v = *in;
                    if (strength < 1) v = std::lerp(*resized++, v, strength);
                    *out = static_cast<uint8_t>(std::lround(*out + *share * (v - *out)));
                }
        }
    }
    pending.assign(rgb + int64_t(own) * plane, rgb + int64_t(n) * plane);
    // The last tile completes them.
    if (clip_tile_ + 1 == tiles && bytes) {
        VideoEvent event;
        event.kind = VideoEvent::FRAMES;
        event.first = begin;
        event.n = end - begin;
        if (clip_file_) event.rgb.assign(frames, frames + bytes);
        else event.rgb = std::move(clip_rgb_);
        clip_->ticket->push(std::move(event));
    }
    next_window();
    return RAD_OK;
}

/* Moves to the window's next tile and then the next window, or over a file to the tile's next
 * window and then the next tile; ends the clip after the last. */
void RestorationDriver::next_window() {
    readbacks_.clear();
    const size_t windows = clip_starts_.size(), tiles = clip_tiles_->tiles().size();
    if (clip_file_) {
        if (++clip_window_ == windows && ++clip_tile_ < tiles) clip_window_ = 0;
    } else if (++clip_tile_ == tiles && ++clip_window_ < windows) {
        clip_tile_ = 0;
    }
    if (clip_window_ < windows && clip_tile_ < tiles) pass_ = RAD_GEN_PASS_VENCODE;
    else finish(RAD_OK);
}

int64_t RestorationDriver::queued() const {
    std::lock_guard lock(mutex_);
    return closed_ ? 0 : int64_t(waiting_.size()) + (clip_ && !clip_batch_.gen);
}

int64_t RestorationDriver::running() const {
    std::lock_guard lock(mutex_);
    return !closed_ && (request_ || (clip_ && clip_batch_.gen));
}

void RestorationDriver::finish(int status, const char* why) {
    if (clip_) {
        clip_->ticket->finish(status, why);
        clip_.reset();
        clip_tiles_.reset();
        clip_source_ = {};
        clip_pending_ = {};
        clip_rgb_ = {};
        clip_file_ = {};
        pass_ = RAD_GEN_PASS_COND;
        readbacks_.clear();
        return;
    }
    request_->ticket->t_done_ns = int64_t(rad_mono_ns());
    request_->ticket->finish(status, why);
    tiles_.reset();
    request_.reset();
    rgb_ = {};
    tile_index_ = 0;
    pass_ = RAD_GEN_PASS_COND;
    readbacks_.clear();
}

void RestorationDriver::shutdown(const char* why, int status) {
    std::lock_guard lock(mutex_);
    closed_ = true;
    const auto* reason = why ? why : "the restoration engine stopped";
    if (request_) request_->ticket->finish(status, reason);
    if (clip_) clip_->ticket->finish(status, reason);
    for (auto& r : waiting_) r->ticket->finish(status, reason);
    waiting_.clear();
    tiles_.reset();
    request_.reset();
    rgb_ = {};
    clip_.reset();
    clip_starts_.clear();
    clip_tiles_.reset();
    clip_source_ = {};
    clip_pending_ = {};
    clip_rgb_ = {};
    clip_file_ = {};
    readbacks_.clear();
    tile_index_ = 0;
    pass_ = RAD_GEN_PASS_COND;
}

const RadBatch* RestorationDriver::next(int step) {
    std::lock_guard lock(mutex_);
    if (closed_) return nullptr;
    if (clip_) {
        if (clip_->ticket->cancel.load()) {
            finish(RAD_E_CANCELLED, "the restoration was cancelled");
            return nullptr;
        }
        try {
            return next_clip(step);
        } catch (const std::bad_alloc&) {
            finish(RAD_E_NOMEM, "restoration workspace allocation failed");
            return nullptr;
        }
    }
    while (!request_ && !waiting_.empty()) {
        request_ = std::move(waiting_.front());
        waiting_.pop_front();
        if (request_->ticket->cancel.load()) finish(RAD_E_CANCELLED, "the restoration was cancelled");
    }
    if (!request_) return nullptr;
    if (request_->ticket->cancel.load()) {
        finish(RAD_E_CANCELLED, "the restoration was cancelled");
        return nullptr;
    }
    try {
        if (!tiles_) {
            const mm::FrameRGBA& p = request_->picture;
            factor_ = request_->scale ? request_->scale : info_.scale;
            rgb_.resize(size_t(p.w) * p.h * channels);
            for (size_t i = 0, n = size_t(p.w) * p.h; i < n; ++i)
                std::copy_n(&p.rgba[4 * i], channels, &rgb_[channels * i]);
            tiles_ = std::make_unique<RestorationTiles>(p.w, p.h, factor_, decl_.tile_side);
            request_->ticket->t_start_ns = int64_t(rad_mono_ns());
        }
        if (pass_ == RAD_GEN_PASS_COND) {
            if (input_in_flight_ && stream_) {
                rad_stream_sync(stream_);
                input_in_flight_ = false;
            }
            const auto pixels = tiles_->prepare(rgb_, tile_index_);
            std::transform(pixels.begin(), pixels.end(), input_,
                           [](float v) { return rad_f32_to_bf16(2 * v - 1); });
            auto* cu = reinterpret_cast<int32_t*>(reinterpret_cast<char*>(input_) + cu_off_);
            cu[0] = 0;
            cu[1] = batch_.n_tok;
            fatal_ = rad_memcpy_async(staged_, input_, cu_off_ + 2 * sizeof(int32_t), stream_);
            if (fatal_ < 0) return nullptr;
            input_in_flight_ = true;
        }
        if (pass_ == RAD_GEN_PASS_DECODE)
            readbacks_.push_back({decl_.output, bytes_, output_});
        batch_.step = step;
        batch_.gen = pass_;
        batch_.plugin_words_h = &factor_;
        return &batch_;
    } catch (const std::bad_alloc&) {
        finish(RAD_E_NOMEM, "restoration workspace allocation failed");
        return nullptr;
    }
}

/* The stitched tiles, with the picture's alpha resized alike, at the request's size. */
void RestorationDriver::publish() {
    const mm::FrameRGBA& in = request_->picture;
    mm::FrameRGBA up;
    up.w = tiles_->width();
    up.h = tiles_->height();
    const auto merged = std::move(*tiles_).finish();
    up.rgba.resize(size_t(up.w) * up.h * 4);
    for (size_t i = 0, n = size_t(up.w) * up.h; i < n; ++i) {
        for (int c = 0; c < channels; ++c)
            up.rgba[4 * i + c] = static_cast<uint8_t>(
                std::nearbyint(255 * std::clamp(merged[channels * i + c], 0.0f, 1.0f)));
        up.rgba[4 * i + 3] = 255;
    }
    bool alpha = false;
    for (size_t i = 3; i < in.rgba.size() && !alpha; i += 4) alpha = in.rgba[i] != 255;
    if (alpha) {
        mm::FrameRGBA alpha_img;
        mm::resize_lanczos_rgba(in, up.w, up.h, &alpha_img);
        for (size_t i = 3; i < up.rgba.size(); i += 4) up.rgba[i] = alpha_img.rgba[i];
    }
    int32_t ow = 0, oh = 0;
    filter_out_size(*request_, factor_, &ow, &oh);
    if (ow != up.w || oh != up.h) {
        mm::FrameRGBA resized;
        mm::resize_lanczos_rgba(up, ow, oh, &resized);
        up = std::move(resized);
    }
    request_->ticket->set_picture(std::move(up));
    finish(RAD_OK);
}

int RestorationDriver::done() {
    std::lock_guard lock(mutex_);
    if (closed_) return RAD_OK;
    if (clip_) {
        try {
            return done_clip();
        } catch (const std::bad_alloc&) {
            finish(RAD_E_NOMEM, "could not return restored frames");
            return RAD_OK;
        }
    }
    if (!request_) return RAD_OK;
    if (request_->ticket->cancel.load()) {
        finish(RAD_E_CANCELLED, "the restoration was cancelled");
        return RAD_OK;
    }
    if (pass_ == RAD_GEN_PASS_COND) {
        pass_ = RAD_GEN_PASS_DENOISE;
    } else if (pass_ == RAD_GEN_PASS_DENOISE) {
        pass_ = RAD_GEN_PASS_DECODE;
    } else {
        try {
            if (request_->strength < 1.0) {
                std::vector<float> pixels(static_cast<size_t>(bytes_) / sizeof(uint16_t));
                std::transform(output_, output_ + pixels.size(), pixels.begin(), [](uint16_t v) {
                    return std::clamp(rad_bf16_to_f32(v) * 0.5f + 0.5f, 0.0f, 1.0f);
                });
                const auto source = tiles_->prepare(rgb_, tile_index_);
                for (size_t i = 0; i < pixels.size(); ++i)
                    pixels[i] = std::lerp(source[i], pixels[i], float(request_->strength));
                tiles_->blend(pixels);
            } else {
                tiles_->blend_bf16({output_, static_cast<size_t>(bytes_) / sizeof(uint16_t)});
            }
            ++tile_index_;
            request_->ticket->progress(int64_t(tile_index_), int64_t(tiles_->tile_count()));
            if (tile_index_ == tiles_->tile_count()) publish();
            else pass_ = RAD_GEN_PASS_COND;
        } catch (const std::bad_alloc&) {
            finish(RAD_E_NOMEM, "restoration output allocation failed");
        }
        readbacks_.clear();
    }
    return RAD_OK;
}

} // namespace rad::gen
