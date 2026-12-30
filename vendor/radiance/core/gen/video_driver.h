/* video_driver.h -- the video generator's pass driver (video.h; abi/rad_builder.h's
 * RadVideoGenDecl describes the passes).
 *
 * Driven by the engine thread like the other drivers (driver.h): `next()` picks and stages a
 * pass, `done()` folds its result back once every rank has run it. Requests arrive from HTTP
 * threads through `submit()` and leave through their VideoTicket.
 *
 * A request holds a lane from admission to its last chunk. Its geometry, schedule and rotary
 * positions are fixed at submit, so nothing is computed between passes but the staging; a request
 * whose length the model predicts is shaped again once, after its VCOND pass.
 *
 * Pass priority, one pass at a time:
 *
 *   1. ADECODE, then each VDECODE chunk in order, of a lane whose denoising is done: they finish
 *      a request and free its lane.
 *   2. VENCODE or AENCODE of an admitted request's reference media, one per reference, so the
 *      video and audio VAE latents are in the encoder's slots before its prompt runs. The
 *      encoder's persistent slots are shared across lanes, so a later request with media waits
 *      until every older request with media has finished denoising.
 *   3. VCOND of an admitted request whose pre-prompt encodes are done, so its steps can follow
 *      the current request's without a gap.
 *   4. VSTEP of the oldest lane with steps left, or its VUPSCALE once its small steps are done,
 *      then its keyframes' VENCODEs at the full size (an upscaled request's keyframes are encoded
 *      at the small size in 2). Requests are denoised one after another, not in turns: a pass is
 *      one request's whole sequence, so taking turns would only delay the first.
 */
#pragma once
#include "video.h"
#include "driver_base.h"

namespace rad {
namespace gen {

namespace detail {
enum { V_TOK, V_POS, V_CU, V_ROPE, V_GEOM, V_SCHED, V_TV, V_TA, V_SEED, V_LANE, V_FIRST,
       V_SEG, V_MOD, V_LAT, V_UP, V_MMROW, V_ENCPIX, V_ENCCRD, V_ENCCU, V_ENCPX, V_ENCSM,
       V_ENCG, V_IMG, V_GUIDE, V_CONTW, V_REG_N };

/* A step's packed sequence with references in (rad_arch_video_pack). */
struct VideoPack {
    int64_t              rows = 0;
    std::vector<int32_t> seg;        /* segment boundaries */
    std::vector<int32_t> mod;        /* modulation-group boundaries, then a cell a group */
    std::vector<float>   pos;        /* [3, rows] */
};

struct VideoJob {
    uint64_t id = 0;
    std::unique_ptr<VideoRequest> req;
    RadVideoGeom  geom{};
    int64_t       rows = 0, dec_rows = 0;
    int32_t       n_chunks = 0;
    int64_t       n_samples = 0;     /* the soundtrack's samples a channel */
    VideoSchedule sched;
    std::vector<float> pos;          /* [3, rows] */
    std::vector<int32_t> ref_tab;
    VideoPack            pack, pack_small;
    /* RAD_ENC_*, its number, its req->refs, and whether it is the media's small_pixels. */
    struct EncItem { int32_t kind, slot, ref; bool small = false; };
    std::vector<EncItem> enc_q;
    size_t               enc_next = 0, enc_pre = 0;
    /* Latent upscaling: the evaluations at the small size (0: none), its geometry, rows and
     * positions, the factor the network is told, and whether the upscale has run. */
    int32_t       split = 0;
    RadVideoGeom  geom_small{};
    int64_t       rows_small = 0;
    std::vector<float> pos_small;
    float         factor = 0.0f;
    bool          upscaled = false;
    float         guidance[8] = {};
    int32_t       n_neg = 0;
    bool          auto_len = false;
    int32_t  lane = -1;
    bool     admitted = false;
    bool     cond_done = false;
    int32_t  step = 0;               /* steps done */
    bool     audio_done = false;
    int32_t  chunk = 0;              /* chunks decoded in current window */
    int32_t  emit_chunks = 0;        /* chunks to decode & emit in current window */
    int32_t  frames_out = 0;         /* frames handed to the caller */
    /* Rolling-window long video: windows[0..K-1], K == 1 for single-window requests. */
    struct Window {
        int32_t start_chunk = 0;
        int32_t n_chunks = 0;
        int32_t overlap_chunks = 0;  /* overlap with previous window (0 for window 0) */
        int32_t emit_chunks = 0;     /* chunks emitted by this window */
    };
    std::vector<Window> windows;
    int32_t  win = 0;
    int32_t  total_chunks = 0;
    int32_t  total_frames = 0;
    int32_t  steps_done_total = 0;
    int32_t  req_steps = 0;          /* request's resolved step parameter */
    int32_t  prev_n_audio = 0;
    int32_t  prev_step_chunks = 0;
    int32_t  prev_ov_lat = 0, prev_ov_aud = 0;
    bool     need_cont_copy = false;
    bool     prompt_done = false;
    std::vector<float> audio_tail;   /* previous window's overlap PCM, interleaved */
    int64_t            samples_out = 0;
    std::vector<float> win_guide_samples;
    int64_t            win_guide_n = 0;
    int32_t            win_guide_ch = 0;
    bool     failed = false;
    bool     finished = false;
};

struct VideoPass {
    int      kind = 0;
    uint64_t job = 0;
    int32_t  n_frames = 0;
    int32_t  lora_slot = -1;
};
}  /* namespace detail */

class VideoDriver final
    : public DriverBase<VideoDriver, detail::VideoJob, VideoRequest, detail::VideoPass, detail::V_REG_N> {
    using Base = DriverBase<VideoDriver, detail::VideoJob, VideoRequest, detail::VideoPass, detail::V_REG_N>;
    friend Base;

public:
    using PositionsFn = int64_t (*)(int, const RadVideoGeom*, float*, int64_t);
    using PackFn = int64_t (*)(const RadVideoGeom*, const int32_t*, int32_t*, int32_t*, int32_t*,
                               int32_t*, float*, int64_t);
    using EncodeGeomFn = int64_t (*)(int32_t, const int64_t*, int32_t*, int64_t);

    /* The plugin's rad_arch_video_positions, and its rad_arch_video_pack and rad_arch_encode_geom
     * (null without reference conditioning, which then refuses every reference). */
    int  init(const Program& prog, PositionsFn positions, const std::vector<RankIO>& ranks,
              PackFn pack = nullptr, EncodeGeomFn enc_geom = nullptr);
    ~VideoDriver() override { fini(); }

    /* The bytes init() allocates on each rank's card, for the VRAM budget. */
    static int64_t device_bytes(const Program& prog);

    /* Queue a request, refused at once with `why` when it can never run. */
    int  submit(std::unique_ptr<VideoRequest> r, std::string* why);
    const RadVideoGenDecl& decl() const { return decl_; }
    int32_t lora_slot() const override { return pass_.lora_slot; }

private:
    using Pack = detail::VideoPack;
    using Job = detail::VideoJob;
    using Pass = detail::VideoPass;
    enum { R_TOK = detail::V_TOK, R_POS = detail::V_POS, R_CU = detail::V_CU,
           R_ROPE = detail::V_ROPE, R_GEOM = detail::V_GEOM, R_SCHED = detail::V_SCHED,
           R_TV = detail::V_TV, R_TA = detail::V_TA, R_SEED = detail::V_SEED,
           R_LANE = detail::V_LANE, R_FIRST = detail::V_FIRST, R_SEG = detail::V_SEG,
           R_MOD = detail::V_MOD, R_LAT = detail::V_LAT, R_UP = detail::V_UP,
           R_MMROW = detail::V_MMROW, R_ENCPIX = detail::V_ENCPIX, R_ENCCRD = detail::V_ENCCRD,
           R_ENCCU = detail::V_ENCCU, R_ENCPX = detail::V_ENCPX, R_ENCSM = detail::V_ENCSM,
           R_ENCG = detail::V_ENCG, R_IMG = detail::V_IMG, R_GUIDE = detail::V_GUIDE,
           R_CONTW = detail::V_CONTW, R_N = detail::V_REG_N };

    void fini_extra();
    const RadBatch* pick_pass_locked(int step);
    void finish_pass_locked(int64_t now);

    /* The geometry and rows of the job's next step: the small ones before its upscale. */
    bool small_now(const Job& j) const { return j.split > 0 && !j.upscaled; }
    int  shape_job(Job& j, const VideoRequest& r, int32_t chunks, int32_t steps, std::string* why);
    int  shape_window(Job& j, const VideoRequest& r, int32_t win_idx, int32_t steps,
                      bool update_ticket, std::string* why, bool* row_overflow = nullptr);
    int  plan_windows(Job& j, const VideoRequest& r, int32_t total_chunks, int32_t steps,
                      std::string* why);
    int  plan_refs(Job& j, const VideoRequest& r, int32_t frames, int32_t win_idx,
                   std::string* why) const;
    int  advance_window_locked(Job& j);
    int  plan_small_keys(Job& j, const VideoRequest& r, std::string* why) const;
    int  lay_out(const RadVideoGeom& g, const std::vector<int32_t>& tab, Pack* out,
                 std::string* why, bool* row_overflow = nullptr) const;
    int32_t predicted_chunks(double log_seconds, std::string* note) const;
    void base_batches(const Job& j, const RadVideoGeom& g, int64_t n_tok, int step);
    void stage_geom(const Job& j, const RadVideoGeom& g, int64_t rows, int32_t chunk,
                    const Pack* pack = nullptr);
    void stage_sched(const Job& j, int32_t i, bool to_clean);
    void stage_seed(const Job& j);
    void stage_step_noise(const Job& j);

    const RadBatch* build_cond(Job& j, int step);
    const RadBatch* build_step(Job& j, int step);
    const RadBatch* build_upscale(Job& j, int step);
    const RadBatch* build_audio(Job& j, int step);
    const RadBatch* build_chunk(Job& j, int step);
    const RadBatch* build_encode(Job& j, int step);

    RadVideoGenDecl     decl_{};
    std::vector<double> rungs_;        /* decl_.rungs points here */
    std::vector<double> refine_rungs_; /* decl_.refine_rungs */
    std::string         default_negative_;
    std::vector<std::string> decoder_names_;   /* RadVideoGenDecl::decoders */
    std::vector<int64_t>     decoder_area_;    /* each one's largest frame */
    std::string         name_;
    PositionsFn         positions_ = nullptr;
    PackFn              pack_ = nullptr;
    EncodeGeomFn        enc_geom_ = nullptr;
    int64_t             max_tok_ = 0;
    /* The vision tower's patch width and the patches a pass carries; 0 without a tower. */
    int64_t             patch_dim_ = 0, max_enc_ = 0;

    uint8_t*            frames_host_ = nullptr;
    int64_t             frames_bytes_ = 0;
    float*              audio_host_ = nullptr;
    int64_t             audio_bytes_ = 0;
    float*              duration_host_ = nullptr;   /* duration_out's readback, f32 [1] */
    std::vector<int32_t> host_enc_seg_h_, host_enc_seg_w_;
    std::vector<VideoGenPass> vout_;
    Program::VideoLong        long_{};
    uint32_t                  samplers_ = 0;       /* video_samplers */
    bool                      schedulers_ = false; /* video_schedulers */
};

}  /* namespace gen */
}  /* namespace rad */
