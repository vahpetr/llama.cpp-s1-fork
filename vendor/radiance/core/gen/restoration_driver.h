// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "filter.h"
#include "pass.h"
#include "restoration_tiles.h"
#include "video.h"

#include <algorithm>
#include <array>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>

namespace rad::gen {

/* The most output pixels a restored picture may have. */
inline constexpr int64_t restoration_max_pixels = 16 * 1024 * 1024;
/* A clip's upscaled frames are at most this many pixels a side, in tiles (ClipTiles) where they
 * are larger than a tile. */
inline int32_t restoration_max_clip_side(const RadRestorationDecl& d) { return std::max(d.tile_side, 3072); }
/* The most frames a clip may have, a minute at 60 a second: it is read, upscaled and handed back a
 * window at a time, so its length does not bound the host memory it takes. */
inline int32_t restoration_max_frames(const RadRestorationDecl& d) { return d.clip_frames ? 3600 : 0; }

/* A clip to upscale (/v1/videos): its frames, the factor, the noise seed and the frame rate, out
 * through a video ticket as FRAMES events in order. */
struct ClipRestorationRequest {
    std::unique_ptr<mm::FrameSource> source;
    int factor = 1;
    uint64_t seed = 0;
    double strength = 1.0;   /* the restored pixels' share over the resized source's, 0..1 */
    double fps = 0;
    std::shared_ptr<VideoTicket> ticket;
};

/* A native restoration engine (rad_declare_restoration) served as an image filter: requests in
 * through submit() as the filter's, run one at a time in tiles of RadRestorationDecl::tile_side
 * through the COND, DENOISE and DECODE passes, and out through their FilterTicket. A model that
 * declares clips also takes one through submit(ClipRestorationRequest), in windows of
 * RadRestorationDecl::clip_frames through the video passes, consecutive for a model that streams.
 * A clip larger than a tile runs every tile of one window before the next window, holding only the
 * window's frames; a model that streams keeps one tile's state from window to window, so its clip
 * runs every window of one tile before the next tile, over frames kept in a temporary file. */
class RestorationDriver final : public IPassDriver {
public:
    ~RestorationDriver() override;
    using EncodeGeometry = decltype(&rad_arch_encode_geom);
    static int64_t device_bytes(const Program&, EncodeGeometry = nullptr);
    int init(const Program&, int device, RadStream, EncodeGeometry = nullptr);
    void fini();

    int submit(std::unique_ptr<FilterRequest>, std::string* why);
    int submit(ClipRestorationRequest, std::string* why);
    /* As an image filter states it: scales 1, 2 and 4, the default 4, no levels, a strength. */
    const FilterInfo& info() const { return info_; }
    const RadRestorationDecl& decl() const { return decl_; }
    void shutdown(const char* why, int status) override;
    const RadBatch* next(int step) override;
    const RadBatch* batch_for(int) const override { return clip_ ? &clip_batch_ : &batch_; }
    const std::vector<Readback>& readbacks() const override { return readbacks_; }
    int done() override;
    int64_t queued() const override;
    int64_t running() const override;

private:
    void finish(int status, const char* why = "");
    void publish();
    const RadBatch* next_clip(int step);
    int done_clip();
    void next_window();
    int window_first(size_t window) const;
    int read_source(int first, int last, std::string* why);

    EncodeGeometry clip_geometry_ = nullptr;
    int64_t clip_capacity_ = 0;
    std::optional<ClipRestorationRequest> clip_;
    std::vector<int> clip_starts_;
    size_t clip_window_ = 0;
    std::optional<ClipTiles> clip_tiles_;
    size_t clip_tile_ = 0;
    /* The source frames the window reads, from clip frame clip_source_first_. */
    std::deque<mm::Frame> clip_source_;
    int clip_source_first_ = 0;
    /* Each tile's frames from the window before that the next window shares, cross-faded into it. */
    std::vector<std::vector<uint8_t>> clip_pending_;
    /* The upscaled frames the tiles blend into: the window's, or the whole clip's in a file. */
    std::vector<uint8_t> clip_rgb_;
    std::shared_ptr<uint8_t> clip_file_;
    std::array<int32_t, 25> clip_dims_{};
    VideoGenPass video_pass_{};   /* rad_video_gen_cont reads beside video_ */
    RadVideoGenBatch& video_ = video_pass_.v;
    RadBatch clip_batch_{};

    int device_ = 0;
    RadStream stream_ = nullptr;
    int64_t bytes_ = 0;
    int64_t cu_off_ = 0;
    uint16_t* input_ = nullptr;
    uint16_t* output_ = nullptr;
    uint16_t* staged_ = nullptr;

    int geometry_[3]{};
    RadGenBatch tile_{};
    RadBatch batch_{};
    std::vector<Readback> readbacks_;

    RadRestorationDecl decl_{};
    FilterInfo info_;
    mutable std::mutex mutex_;
    std::deque<std::unique_ptr<FilterRequest>> waiting_;
    std::unique_ptr<FilterRequest> request_;
    std::vector<uint8_t> rgb_;
    int factor_ = 1;
    std::unique_ptr<RestorationTiles> tiles_;
    size_t tile_index_ = 0;
    int pass_ = RAD_GEN_PASS_COND;
    bool input_in_flight_ = false;
    bool closed_ = false;
};

} // namespace rad::gen
