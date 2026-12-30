/* driver.h -- the image generator's pass driver (gen.h describes the passes).
 *
 * Driven by the engine thread: `next()` picks and stages a pass, `done()` folds its result back
 * once every rank has run it. Requests arrive from HTTP threads through `submit()` and leave
 * through their Ticket; the job queue is the only shared state, behind one mutex.
 *
 * Pass priority, one pass at a time:
 *
 *   1. DECODE an image is owed: a finished image, or a preview its last step marked. Goes first
 *      because a finished image frees its lane and answers its caller, and a preview must be read
 *      before the lane's next step overwrites the preview latent.
 *   2. COND an admitted request is owed, so its images can join the next denoise pass.
 *   3. DENOISE over as many in-flight images as fit the step's rows, oldest request first, each
 *      at its own step.
 *
 * A request is admitted once it can get lanes for every image and KV for every conditioning
 * sequence. Admission is in order, higher `priority` first and then by arrival: a request that does
 * not fit blocks those behind it, so a large request is not starved by a stream of small ones.
 *
 * Staging is one device region per rank plus one pinned host region with the same layout. Every
 * pass is synchronised before the next is built (Engine::gen_loop), so one host region suffices:
 * a pass takes tens of milliseconds, the host work between passes microseconds.
 */
#pragma once
#include "gen.h"
#include "driver_base.h"

namespace rad {
namespace gen {

namespace detail {
enum { I_TOK, I_POS, I_ROPE, I_CU, I_MMROW, I_ENCPIX, I_ENCCRD, I_ENCCU, I_SRC, I_GROPE,
       I_SEG, I_SLOT, I_PX, I_MASK, I_SIG, I_SIGN, I_CFG, I_PAIR, I_LANE, I_FLAGS, I_SEED,
       I_BT, I_USED, I_ROPEF, I_ICU, I_IROWS, I_MCU, I_VCU, I_MROWS, I_MSRC, I_MCCU, I_MROPE,
       I_AUX, I_SIGP, I_TSTEP, I_SAMP, I_STEPI, I_SIZE, I_REF_BIAS, I_MODE_SIGMA, I_SIGP2,
       I_REG_N };

struct ImageCond {
    Layout   lay;
    uint64_t seq = 0;          /* the KV manager's key */
    bool     have_kv = false;
    bool     encoded = false;
    std::vector<int32_t> rope_img;   /* [3, image tokens]: the image's rows at this sequence */
    std::vector<float>   rope_img_f; /* JOINT_STEP: [4, image tokens] */
};

struct ImageJob {
    uint64_t id = 0;
    std::unique_ptr<Request> req;
    int      n_branch = 1;
    ImageCond cond[2];
    int32_t  h_lat = 0, w_lat = 0;
    int64_t  tokens = 0;
    std::vector<float> sigmas;
    /* A discrete-time model's: each step's timestep, beside `sigmas`. */
    std::vector<float> tsteps;
    std::vector<int32_t> lanes;
    std::vector<std::pair<int32_t, int32_t>> ref_hw;
    int32_t  images_done = 0;
    bool     admitted = false;
    bool     failed = false;
};

struct ImagePass {
    int      kind = 0;
    uint64_t job = 0;
    int      branch = 0;
    int32_t  lane = -1;
    bool     preview = false;
    std::vector<int32_t> lanes;   /* DENOISE: the lanes it stepped, one per image */
    std::vector<char>    marks;   /* ... and whether each was marked for a preview */
    int32_t  lora_slot = -1;      /* every image of a pass runs with the same adapters */
};
}  /* namespace detail */

/* The reference pictures a request at the model's own guidance can bring within --max-model-len
 * `max_ctx`, at most `d.max_refs`. A request's conditioning branches hold the KV cache at once,
 * which keeps two --max-model-len sequences for them (Engine's KV floor for a generator); each
 * picture takes up to its `ref_area` in rows, beside 1024 rows of prompt. The joint layout keeps
 * no cache, so its bound stays the declared one. */
int64_t refs_within(const RadGeneratorDecl& d, int64_t max_ctx);

class Driver final
    : public DriverBase<Driver, detail::ImageJob, Request, detail::ImagePass, detail::I_REG_N> {
    using Base = DriverBase<Driver, detail::ImageJob, Request, detail::ImagePass, detail::I_REG_N>;
    friend Base;

public:
    /* `kv` is rank 0's KV manager: one block table serves every rank. */
    int  init(const Program& prog, IKVManager* kv, const std::vector<RankIO>& ranks);
    ~Driver() override { fini(); }

    /* The bytes init() allocates on each rank's card, for the VRAM budget. */
    static int64_t device_bytes(const Program& prog);

    /* Queue a request. Refused at once, with `why`, when it can never run: a size past the
     * largest image, more pictures than the model takes, a conditioning longer than a pass. */
    int  submit(std::unique_ptr<Request> r, std::string* why);
    /* The model's limits, for the server to check before the expensive part of preparing a
     * request. */
    const RadGeneratorDecl&    decl() const { return decl_; }
    int64_t max_cond_tokens() const { return max_tok_; }
    int32_t lora_slot() const override { return pass_.lora_slot; }

private:
    using Cond = detail::ImageCond;
    using Job = detail::ImageJob;
    using Pass = detail::ImagePass;
    struct Lane {
        bool     busy = false;      /* held by request job_id */
        uint64_t job_id = 0;
        int32_t  index = 0;
        int32_t  step = 0;
        uint64_t seed = 0;
        std::vector<int32_t> preview_at;   /* the steps after which a preview is decoded */
        int32_t  previews_done = 0;
        bool     preview_due = false;
        bool     final_due = false;
        bool     finished = false;
    };
    enum { R_TOK = detail::I_TOK, R_POS = detail::I_POS, R_ROPE = detail::I_ROPE,
           R_CU = detail::I_CU, R_MMROW = detail::I_MMROW, R_ENCPIX = detail::I_ENCPIX,
           R_ENCCRD = detail::I_ENCCRD, R_ENCCU = detail::I_ENCCU, R_SRC = detail::I_SRC,
           R_GROPE = detail::I_GROPE, R_SEG = detail::I_SEG, R_SLOT = detail::I_SLOT,
           R_PX = detail::I_PX, R_MASK = detail::I_MASK, R_SIG = detail::I_SIG,
           R_SIGN = detail::I_SIGN, R_CFG = detail::I_CFG, R_PAIR = detail::I_PAIR,
           R_LANE = detail::I_LANE, R_FLAGS = detail::I_FLAGS, R_SEED = detail::I_SEED,
           R_BT = detail::I_BT, R_USED = detail::I_USED, R_ROPEF = detail::I_ROPEF,
           R_ICU = detail::I_ICU, R_IROWS = detail::I_IROWS, R_MCU = detail::I_MCU,
           R_VCU = detail::I_VCU, R_MROWS = detail::I_MROWS, R_MSRC = detail::I_MSRC,
           R_MCCU = detail::I_MCCU, R_MROPE = detail::I_MROPE, R_AUX = detail::I_AUX,
           R_SIGP = detail::I_SIGP, R_TSTEP = detail::I_TSTEP, R_SAMP = detail::I_SAMP,
           R_STEPI = detail::I_STEPI, R_SIZE = detail::I_SIZE, R_REF_BIAS = detail::I_REF_BIAS,
           R_MODE_SIGMA = detail::I_MODE_SIGMA, R_SIGP2 = detail::I_SIGP2,
           R_N = detail::I_REG_N };

    void fini_extra();
    void on_next_reset() { dec_bytes_ = 0; }
    bool job_finished(const Job& j) const { return j.admitted && j.images_done >= j.req->n; }
    int  admit_locked();
    void release_kv_locked(Job& j);
    void release_locked(Job& j);
    const RadBatch* pick_pass_locked(int step);
    void finish_pass_locked(int64_t now);

    void finish_batches(int64_t n_tok, int64_t n_seq, int32_t max_q, int step);

    /* The JOINT_STEP layout: the conditioning rides in every denoising entry, and no KV. */
    bool joint() const { return decl_.layout == RAD_GEN_LAYOUT_JOINT_STEP; }
    /* An entry's rows in a denoising pass. */
    int64_t entry_rows(const Job& j, int branch) const {
        return j.tokens + (joint() ? j.cond[branch].lay.rows : 0);
    }

    const RadBatch* build_cond(Job& j, int branch, int step);
    const RadBatch* build_denoise(const std::vector<int32_t>& lanes, int step);
    const RadBatch* build_decode(int32_t lane, bool preview, int step);

    RadGeneratorDecl      decl_{};
    bool                  grounded_joint_ = false;
    std::vector<double>   fixed_;
    /* A discrete-time model's sigma table (RadGeneratorDecl::train_steps), empty otherwise. */
    DiscreteTable         table_;
    bool discrete() const { return decl_.train_steps > 0; }
    int64_t               max_tok_ = 0, max_seqs_ = 0, max_enc_ = 0, patch_dim_ = 0;
    int64_t               max_rows_ = 0;     /* the longest conditioning sequence */
    int64_t               max_px_ = 0;       /* pixels the staging holds */
    int64_t               block_size_ = 0, max_blocks_ = 0;
    int32_t               kv_group_ = 0;
    IKVManager*           kv_ = nullptr;

    void*                 img_host_ = nullptr;
    int64_t               img_bytes_ = 0;
    int64_t               dec_bytes_ = 0;

    std::vector<RadGenBatch>     gout_;
    std::vector<RadKVGroupBatch> kout_;
    /* Host arrays a COND pass's plugin reads on the host (RadGenBatch's _h fields) and RadBatch::enc_seg_*. */
    std::vector<int32_t>         host_bidi_, host_px_, host_lanes_, host_enc_seg_h_, host_enc_seg_w_;
    /* A DENOISE pass's per-entry host array (RadGenBatch::entry_h). */
    std::vector<int32_t>         host_entry_;
    int64_t                      host_nmode_[3] = { 0, 0, 0 };

    std::vector<Lane>            lanes_;
    uint64_t                     next_seq_ = 1;
};

}  /* namespace gen */
}  /* namespace rad */
