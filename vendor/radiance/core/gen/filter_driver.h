/* filter_driver.h -- the image filter's pass driver (filter.h; abi/rad_builder.h's
 * RadImageFilterDecl describes the pass).
 *
 * Driven by the engine thread like the other drivers (pass.h): `next()` picks and stages a pass,
 * `done()` folds its result back once every rank has run it. Requests arrive from HTTP threads
 * through `submit()` and leave through their FilterTicket.
 *
 * One request at a time, in arrival order, one tile a pass: the driver cuts the picture into
 * overlapping tiles (filter_grid, filter_grid_hann), stages each with its edges repeated where it
 * overhangs the picture (resized up first for a PRESCALED filter), and copies the centre of each
 * result into the output (CROP) or blends it in under a window (HANN). After the last tile it
 * resizes the output to the request's factor when that is not the network's (Lanczos), and
 * finishes. The alpha channel, when the picture has one, is resized the same way rather than
 * filtered.
 *
 * A RESIZE filter runs one pass on the whole picture resized to its tile, and its result is resized
 * back to the picture's size. A mask comes back as a grey picture, opaque.
 */
#pragma once
#include "filter.h"
#include "pass.h"
#include "device/device.h"

#include <deque>
#include <mutex>

namespace rad {
namespace gen {

class FilterDriver final : public IPassDriver {
public:
    struct RankIO {
        int       device = 0;
        RadStream stream = nullptr;
    };

    int  init(const Program& prog, const std::vector<RankIO>& ranks);
    void fini();
    ~FilterDriver() override { fini(); }

    /* The bytes init() allocates on each rank's card, for the VRAM budget. */
    static int64_t device_bytes(const Program& prog);

    /* ---------------------------------------------------------- HTTP threads */
    /* Queue a request, refused at once with `why` when it can never run. */
    int  submit(std::unique_ptr<FilterRequest> r, std::string* why);
    const FilterInfo& info() const { return info_; }
    void shutdown(const char* why, int status) override;

    /* ---------------------------------------------------------- the engine thread */
    const RadBatch* next(int step) override;
    const RadBatch* batch_for(int rank) const override;
    const std::vector<Readback>& readbacks() const override { return rb_; }
    int  done() override;
    int64_t queued() const override;
    int64_t running() const override;

private:
    struct Job {
        uint64_t id = 0;
        std::unique_ptr<FilterRequest> req;
        FilterGrid grid;
        int32_t  scale = 1, level = 0;   /* resolved from the request */
        int64_t  next_tile = 0;          /* tiles done */
        bool     started = false;
        bool     finished = false;
        std::vector<uint8_t> out;        /* CROP: [h * scale, w * scale, 3] */
        std::vector<float>   acc, wsum;  /* HANN: [ph * scale, pw * scale, 3] and [.., ..] */
        std::vector<float>   whole;      /* RESIZE: the pass's result, [tile, tile, channels] */
    };

    void finish_locked(Job& j);
    void fail_oom_locked(Job& j, const char* why);
    const RadBatch* build(Job& j, int step);

    RadImageFilterDecl  decl_{};
    FilterInfo          info_;
    std::vector<RankIO> ranks_;
    int64_t             in_bytes_ = 0, out_n_ = 0;
    float*              in_host_ = nullptr;   /* pinned, a tile's input */
    std::vector<float>  lq_;                  /* PRESCALED: the tile before its resize */
    int32_t             hann_cache_n_ = 0;    /* cached 1D periodic Hann cosine table size */
    std::vector<float>  hann_cache_, hann_wy_, hann_wx_;
    float*              out_host_ = nullptr;  /* pinned, a tile's result */
    std::vector<void*>  dev_;                 /* each rank's copy of the input */
    std::vector<RadBatch>       out_;
    std::vector<RadFilterBatch> fout_;
    std::vector<Readback>       rb_;

    struct Pass { uint64_t job = 0; int64_t tile = -1; } pass_;

    mutable std::mutex              mu_;
    std::deque<std::unique_ptr<Job>> jobs_;
    uint64_t    next_id_ = 1;
    bool        closed_ = false;
    std::string closed_why_;
    int         closed_status_ = RAD_OK;
};

}  /* namespace gen */
}  /* namespace rad */
