/* filter.h -- the image filter: the request, the channel its picture comes back on, and the tiling
 * around the model's passes.
 *
 * An image filter (abi/rad_builder.h, rad_declare_image_filter) turns a picture into another,
 * `scale` times its size a side: a super-resolution network that reads and writes pixels, or one
 * that reads the picture whole and writes the subject's mask.
 * core/gen/filter_driver.h turns a request into one pass a tile; this is what a caller hands it
 * (the decoded picture and the factor it wants), what it hands back (progress tile by tile, then
 * the picture), and the tiling both sides share.
 */
#pragma once
#include "rad_core.h"
#include "mm/media.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace rad {
namespace gen {

/* What the driver knows of the declaration, for the server. */
struct FilterInfo {
    std::string name;
    int32_t  scale = 0, tile = 0, halo = 0;
    uint32_t scales = 0;             /* bit s: scale s is served */
    int32_t  input = RAD_FILTER_INPUT_NATIVE, blend = RAD_FILTER_BLEND_CROP, overlap = 0;
    int32_t  levels = 0, default_level = 0;
    bool     strength = false;       /* serves FilterRequest::strength */
    int32_t  output = RAD_FILTER_OUTPUT_RGB;
    int64_t  max_pixels = 0;         /* the largest input picture, in pixels */
    bool serves(int32_t s) const { return s >= 1 && s <= 8 && (scales & (1u << s)); }
    bool mask() const { return output != RAD_FILTER_OUTPUT_RGB; }
    /* A pass's input tile and its result's side at scale s, in input and output pixels. */
    int32_t in_tile(int32_t s) const { return input == RAD_FILTER_INPUT_PRESCALED ? tile / s : tile; }
    int32_t out_tile(int32_t s) const { return in_tile(s) * s; }
};
FilterInfo filter_info(const RadImageFilterDecl& d, const std::string& name);

/* The tiling of a w x h picture by input tiles of `in_t` pixels a side.
 *
 *   CROP  tiles overlap by `halo` and each contributes its centre of `in_t - 2 halo` (the last in a
 *         row or column what is left): tile (i, j) starts at (i core - halo, j core - halo).
 *   HANN  the picture padded at its right and bottom to at least one tile (the edge repeated);
 *         tiles start every `stride` = in_t (1 - overlap) pixels, the last flush with the edge,
 *         and overlap and blend (Kandinsky ImageSR's tile_positions). */
struct FilterGrid {
    int32_t w = 0, h = 0, in_t = 0, core = 0, halo = 0;
    bool    hann = false;
    int32_t pw = 0, ph = 0;          /* HANN: the padded picture */
    std::vector<int32_t> xs, ys;     /* each column's and row's tile origin, input pixels */
    int32_t nx() const { return (int32_t)xs.size(); }
    int32_t ny() const { return (int32_t)ys.size(); }
    int64_t tiles() const { return (int64_t)xs.size() * (int64_t)ys.size(); }
};
FilterGrid filter_grid(int32_t w, int32_t h, int32_t in_t, int32_t halo);
FilterGrid filter_grid_hann(int32_t w, int32_t h, int32_t in_t, int32_t overlap_pct);

/* The output side for a request's factor: the input side times `outscale` (the request's scale
 * when outscale is 0), rounded to the nearest pixel and at least 1. */
int32_t filter_out_side(int32_t side, int32_t scale, double outscale);

/* torch's bicubic resize (F.interpolate mode "bicubic", align_corners False, a = -0.75, indices
 * clamped to the source): src [sh, sw, 3] f32 to dst [dh, dw, 3]. */
void bicubic_resize_rgb(const float* src, int32_t sw, int32_t sh, float* dst, int32_t dw,
                        int32_t dh);

/* ================================================================== the request */
class FilterTicket {
public:
    /* driver side: a mask comes back as a grey picture, its value in R, G and B */
    void progress(int64_t tiles_done, int64_t tiles_total);
    void set_picture(mm::FrameRGBA&& pic);
    void finish(int status, const std::string& why = std::string());

    /* caller side: waits at most `ms` milliseconds for the end; true once it came. */
    bool wait(int ms);
    bool finished() const;
    int  status() const;
    std::string why() const;
    /* The picture, once finished with RAD_OK; moved out. */
    mm::FrameRGBA take_picture();
    void progress_of(int64_t* tiles_done, int64_t* tiles_total) const;

    std::atomic<bool> cancel{false};

    /* Usage, written by the driver before finish(): the tiles and per-phase times. */
    int64_t tiles = 0;
    int64_t t_submit_ns = 0, t_start_ns = 0, t_done_ns = 0;

private:
    mutable std::mutex      mu_;
    std::condition_variable cv_;
    bool                    done_ = false;
    int                     status_ = RAD_OK;
    std::string             why_;
    int64_t                 done_tiles_ = 0, total_tiles_ = 0;
    mm::FrameRGBA           pic_;
};

struct FilterRequest {
    mm::FrameRGBA picture;           /* the input, decoded */
    int32_t       scale = 0;         /* the network's factor, one the model serves; 0: its default */
    int32_t       level = -1;        /* the strength level, 0..levels-1; -1: the default */
    /* The result's share over the resized picture's, 0..1, for a model that serves it. */
    double        strength = 1.0;
    double        outscale = 0.0;    /* the output's side over the input's; 0: `scale` */
    int32_t       width = 0, height = 0;   /* the output's size, over `outscale`; 0: none */
    std::shared_ptr<FilterTicket> ticket;
};

/* A request's output size when its network runs at `scale`: its width x height when it names one,
 * else each side by filter_out_side. */
inline void filter_out_size(const FilterRequest& r, int32_t scale, int32_t* w, int32_t* h) {
    *w = r.width ? r.width : filter_out_side(r.picture.w, scale, r.outscale);
    *h = r.width ? r.height : filter_out_side(r.picture.h, scale, r.outscale);
}

}  /* namespace gen */
}  /* namespace rad */
