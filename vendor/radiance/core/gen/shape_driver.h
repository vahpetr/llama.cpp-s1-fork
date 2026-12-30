/* shape_driver.h -- the shape generator's pass driver (shape.h; abi/rad_builder.h's
 * RadShapeGenDecl describes the passes).
 *
 * Driven by the engine thread like the other drivers (pass.h): `next()` picks and stages a pass,
 * `done()` folds its result back once every rank has run it. Requests arrive from HTTP threads
 * through `submit()` and leave through their ShapeTicket.
 *
 * A request holds a lane from admission to its last query. Its picture is prepared and its
 * schedule fixed at submit; between passes the driver only stages, except when a level of the
 * grid is complete, when it works out the points of the next (shape_refine).
 *
 * Pass priority, one pass at a time:
 *
 *   1. SLATENT, then the SQUERY passes level by level, of a lane whose denoising is done: they
 *      finish a request and free its lane.
 *   2. SCOND of an admitted request, so its steps can follow the current request's without a gap.
 *   3. SSTEP of the oldest lane with steps left. Requests are denoised one after another, not in
 *      turns: a pass is one request's, so taking turns would only delay the first.
 */
#pragma once
#include "shape.h"
#include "driver_base.h"

namespace rad {
namespace gen {

namespace detail {
enum { S_PATCH, S_SIGMA, S_SNEXT, S_CFG, S_PAIR, S_LANES, S_FLAGS, S_SEED, S_LATCU, S_QUERY,
       S_QCU, S_REG_N };

struct ShapeJob {
    uint64_t id = 0;
    std::unique_ptr<ShapeRequest> req;
    std::vector<float> sigmas;       /* the request's grid points */
    float    cfg = 0.0f;
    int32_t  evals = 0;              /* steps the request takes: grid points less one */
    int32_t  lane = -1;
    bool     admitted = false;
    bool     cond_done = false;
    int32_t  step = 0;               /* steps done */
    bool     latent_done = false;
    /* The grid: its levels, the one being sampled, its field (NaN where not sampled) and
     * the points it samples, all of them when `all` (the coarsest level, and dense
     * sampling); `next` is the first not yet queried. */
    std::vector<int32_t>  levels;
    size_t                level = 0;
    std::vector<float>    field;
    std::vector<float>    axis;
    std::vector<uint32_t> pts;
    bool                  all = false;
    int64_t               n_pts = 0, next = 0;
    int64_t               points = 0;     /* every level's, for the usage */
    bool     failed = false;
    bool     finished = false;
};

struct ShapePass {
    int      kind = 0;
    uint64_t job = 0;
    int64_t  n_query = 0;
};
}  /* namespace detail */

class ShapeDriver final
    : public DriverBase<ShapeDriver, detail::ShapeJob, ShapeRequest, detail::ShapePass, detail::S_REG_N> {
    using Base = DriverBase<ShapeDriver, detail::ShapeJob, ShapeRequest, detail::ShapePass, detail::S_REG_N>;
    friend Base;

public:
    int  init(const Program& prog, const std::vector<RankIO>& ranks);
    ~ShapeDriver() override { fini(); }

    /* The bytes init() allocates on each rank's card, for the VRAM budget. */
    static int64_t device_bytes(const Program& prog);

    /* Queue a request, refused at once with `why` when it can never run. */
    int  submit(std::unique_ptr<ShapeRequest> r, std::string* why);
    const ShapeGenInfo& info() const { return info_; }

private:
    using Job = detail::ShapeJob;
    using Pass = detail::ShapePass;
    enum { R_PATCH = detail::S_PATCH, R_SIGMA = detail::S_SIGMA, R_SNEXT = detail::S_SNEXT,
           R_CFG = detail::S_CFG, R_PAIR = detail::S_PAIR, R_LANES = detail::S_LANES,
           R_FLAGS = detail::S_FLAGS, R_SEED = detail::S_SEED, R_LATCU = detail::S_LATCU,
           R_QUERY = detail::S_QUERY, R_QCU = detail::S_QCU, R_N = detail::S_REG_N };

    void fini_extra();
    const RadBatch* pick_pass_locked(int step);
    void finish_pass_locked(int64_t now);

    /* What every pass carries: the lane twice (the step's two entries) and the latents' bounds. */
    void stage_common(const Job& j);
    void base_batches(const Job& j, int64_t n_tok, int kind, int step);
    void start_level(Job& j, size_t level, std::vector<uint32_t>&& pts, bool all);

    const RadBatch* build_cond(Job& j, int step);
    const RadBatch* build_step(Job& j, int step);
    const RadBatch* build_latent(Job& j, int step);
    const RadBatch* build_query(Job& j, int step);

    RadShapeGenDecl     decl_{};
    ShapeGenInfo        info_;
    int64_t             n_patch_ = 0, patch_dim_ = 0;

    float*              field_host_ = nullptr;
    std::vector<RadShapeGenBatch> sout_;
};

}  /* namespace gen */
}  /* namespace rad */
