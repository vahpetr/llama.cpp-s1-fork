/* video_driver.cpp -- the video generator's pass driver (video_driver.h) and a request's shape
 * and schedule (video.h). */
#include "video_driver.h"
#include "gen.h"
#include "rad_internal.h"
#include "rad_plugin.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>

namespace rad {
namespace gen {

namespace {
/* Round-half-to-even integer division (num / den), for exact frame-to-audio rounding. */
int64_t round_half_even_ratio(int64_t num, int64_t den) {
    int64_t q = num / den;
    const int64_t r2 = 2 * (num % den);
    if (r2 > den || (r2 == den && (q & 1))) ++q;
    return q;
}
}  /* namespace */

/* ================================================================== shape and schedule */
VideoShape video_shape(const RadVideoGenDecl& d, int32_t width, int32_t height, int32_t chunks) {
    VideoShape s;
    s.frames = (int32_t)(d.frames_per_chunk * chunks + d.frames_tail);
    s.lat_frames = (int32_t)(d.latents_per_chunk * chunks + d.latents_tail);
    s.lat_h = (int32_t)(height / d.latent_scale);
    s.lat_w = (int32_t)(width / d.latent_scale);
    /* round(frames / fps * audio_rate), ties to even as the reference's float round; with an
     * integer numerator and denominator a tie is exact. */
    const int64_t num = (int64_t)s.frames * d.fps_den * d.audio_rate;
    s.n_audio = (int32_t)round_half_even_ratio(num, d.fps_num);
    s.video_rows = (int64_t)s.lat_frames * (s.lat_h / d.patch) * (s.lat_w / d.patch);
    s.audio_rows = (d.audio_streams > 0 ? d.audio_streams : d.audio_channels) * (int64_t)s.n_audio;
    return s;
}

void video_small_size(const RadVideoGenDecl& d, int32_t width, int32_t height, double factor,
                      int32_t* small_w, int32_t* small_h) {
    const int64_t m = d.size_multiple;
    auto side = [&](int32_t full) {
        const int64_t k = (int64_t)std::floor((double)full / factor / (double)m + 0.5);
        return (int32_t)(std::min<int64_t>(std::max<int64_t>(k, 1), full / m) * m);
    };
    *small_w = side(width);
    *small_h = side(height);
}

/* The shift of one base time, in f32 as the reference's tensor arithmetic. */
static float shift_sigma(double shift, float b) {
    const float sh = (float)shift, sh1 = (float)(shift - 1.0);
    return (sh * b) / (1.0f + sh1 * b);
}

/* torch.linspace(1, 0, n) in f32, which computes the first half up from the start and the
 * second half down from the end, then the exponential shift, consecutive duplicates dropped. */
static std::vector<float> shifted_sigmas(double shift, int64_t n) {
    std::vector<float> s;
    if (n < 2) return s;
    const float start = 1.0f, end = 0.0f;
    const float step = (end - start) / (float)(n - 1);
    const int64_t half = n / 2;
    for (int64_t i = 0; i < n; ++i) {
        const float b = i < half ? start + step * (float)i : end - step * (float)(n - i - 1);
        const float v = shift_sigma(shift, b);
        if (s.empty() || v != s.back()) s.push_back(v);
    }
    return s;
}

/* `n` evaluations of a ComfyUI scheduler over its flow table's 1000 base times (k + 1) / 1000, each
 * shifted, then the terminal 0. The entries are picked before the shift, so both streams keep the
 * same steps. */
static std::vector<float> table_sigmas(double shift, int32_t n, int32_t scheduler) {
    constexpr int64_t N = 1000;
    std::vector<int64_t> ts;
    if (scheduler == VIDEO_SCHED_SIMPLE)
        for (int32_t i = 0; i < n; ++i) ts.push_back(N - 1 - (int64_t)(i * ((double)N / n)));
    else
        ts = scheduler == VIDEO_SCHED_BETA ? beta_timesteps(n, N, 0.6, 0.6)
                                           : beta_timesteps(n, N, 0.5, 0.7);
    std::vector<float> s;
    for (const int64_t t : ts) s.push_back(shift_sigma(shift, (float)(t + 1) / (float)N));
    s.push_back(0.0f);
    return s;
}

/* A trained schedule: each rung taken to f32 and shifted, then the terminal 0. */
static std::vector<float> rung_sigmas(double shift, const double* rungs, int32_t n) {
    std::vector<float> s;
    for (int32_t i = 0; i < n; ++i) s.push_back(shift_sigma(shift, (float)rungs[i]));
    s.push_back(0.0f);
    return s;
}

/* Form 1 (RadVideoGenDecl::sched_kind): FlowMatchEulerDiscreteScheduler.set_timesteps with
 * LTX-2's sigmas. numpy's linspace in f64 (i * step + start, the last exactly the stop) taken to
 * f32; the shift and the terminal stretch in f32, as numpy computes on an f32 array with Python
 * scalars. */
static std::vector<float> flow_sigmas(const RadVideoGenDecl& d, int32_t n, int64_t tokens) {
    std::vector<float> s((size_t)n);
    const double stop = 1.0 / n, step = n > 1 ? (stop - 1.0) / (n - 1) : 0.0;
    for (int32_t i = 0; i < n; ++i) s[(size_t)i] = (float)(i == n - 1 && n > 1 ? stop : i * step + 1.0);
    if (d.dyn_shift) {
        const double m = (d.max_shift - d.base_shift) / (double)(d.max_seq - d.base_seq);
        const double mu = (double)tokens * m + (d.base_shift - m * (double)d.base_seq);
        const float e = (float)std::exp(mu);
        for (float& v : s) v = e / (e + (1.0f / v - 1.0f));
    }
    if (d.shift_terminal > 0.0 && d.shift_terminal < 1.0 && !s.empty() && s.back() < 1.0f) {
        const float sf = (1.0f - s.back()) / (float)(1.0 - d.shift_terminal);
        for (float& v : s) v = 1.0f - (1.0f - v) / sf;
    }
    s.push_back(0.0f);
    return s;
}

VideoSchedule video_schedule(const RadVideoGenDecl& d, int32_t steps, int64_t video_tokens,
                             bool refine, double shift_video, double shift_audio,
                             int32_t scheduler) {
    /* A request's shift replaces the declaration's for form 0 and UniPC. */
    const double sv = shift_video > 0.0 ? shift_video : d.shift_video;
    const double sa = d.audio_channels == 0 ? sv
                    : shift_audio > 0.0 ? shift_audio : d.shift_audio;
    VideoSchedule v;
    if (d.sched_kind == RAD_VIDEO_SCHEDULE_UNIPC) {
        v.unipc = wan::unipc_plan(steps, sv);
        v.steps = static_cast<int32_t>(v.unipc.size());
        for (const auto& step : v.unipc) v.sig_v.push_back(step.sigma);
        if (v.steps > 0) v.sig_v.push_back(0.0f);
        return v;
    }
    if (d.sched_kind == 1) {
        if (d.n_rungs > 0) {
            if (steps != d.n_rungs) return v;
            for (int32_t i = 0; i < d.n_rungs; ++i) v.sig_v.push_back((float)d.rungs[i]);
            if (refine)
                for (int32_t i = 0; i < d.n_refine_rungs; ++i)
                    v.sig_v.push_back((float)d.refine_rungs[i]);
            v.sig_v.push_back(0.0f);
        } else {
            if (steps < 1) return v;
            v.sig_v = flow_sigmas(d, steps, video_tokens);
        }
        v.sig_a = v.sig_v;
        v.steps = (int32_t)v.sig_v.size() - 1;
        return v;
    }
    if (d.n_rungs > 0) {
        if (steps != d.n_rungs + 1) return v;
        v.sig_v = rung_sigmas(sv, d.rungs, d.n_rungs);
        v.sig_a = rung_sigmas(sa, d.rungs, d.n_rungs);
        v.steps = d.n_rungs;
        return v;
    }
    if (scheduler != VIDEO_SCHED_NORMAL) {
        if (steps < 2) return v;
        v.sig_v = table_sigmas(sv, steps - 1, scheduler);
        v.sig_a = table_sigmas(sa, steps - 1, scheduler);
        v.steps = (int32_t)v.sig_v.size() - 1;
        return v;
    }
    v.sig_v = shifted_sigmas(sv, steps);
    v.sig_a = shifted_sigmas(sa, steps);
    const size_t n = std::min(v.sig_v.size(), v.sig_a.size());
    v.steps = n > 0 ? (int32_t)(n - 1) : 0;
    return v;
}

/* ================================================================== samplers */
static const char* const kVideoSamplers[RAD_SAMPLER_COUNT] = { "euler", "res_multistep", "unipc",
                                                               "lcm", "dpmpp_2m", "er_sde" };
static const char* const kVideoScheds[VIDEO_SCHED_COUNT] = { "normal", "simple", "beta",
                                                             "beta_57" };

const char* video_sampler_name(int32_t id) {
    return id >= 0 && id < RAD_SAMPLER_COUNT ? kVideoSamplers[id] : "";
}
int32_t video_sampler_id(const std::string& name) {
    for (int32_t i = 0; i < RAD_SAMPLER_COUNT; ++i) if (name == kVideoSamplers[i]) return i;
    return -1;
}
const char* video_scheduler_name(int32_t id) {
    return id >= 0 && id < VIDEO_SCHED_COUNT ? kVideoScheds[id] : "";
}
int32_t video_scheduler_id(const std::string& name) {
    for (int32_t i = 0; i < VIDEO_SCHED_COUNT; ++i) if (name == kVideoScheds[i]) return i;
    return -1;
}

uint32_t video_samplers(const RadVideoGenDecl& d, uint32_t stated) {
    if (d.sched_kind == RAD_VIDEO_SCHEDULE_UNIPC) return 1u << RAD_SAMPLER_UNIPC;
    return stated ? stated : (1u << RAD_SAMPLER_EULER) | (1u << RAD_SAMPLER_RES_MULTISTEP);
}
bool video_schedulers(const RadVideoGenDecl& d, uint32_t stated) {
    return stated != 0 && d.n_rungs == 0;
}

/* ================================================================== sizing */
namespace {

/* The segment boundaries a step with references may have: text (split by picture and 2 fps video
 * vision blocks), keyframes, references, the two latents, and the end. */
constexpr int64_t kSegCap = 128;
/* An encode pass's geometry, rad_arch_encode_geom's int32s at most. */
constexpr int64_t kEncGeomCap = 32;
/* Continuation blend weight table capacity in f32s: {0.0, 2.0} plus (w, 1-w) pairs for video
 * overlap frames and audio overlap segments. */
constexpr int64_t kContWeightsCap = 256;
constexpr double kPi = 3.14159265358979323846;

int32_t audio_latents_of(const RadVideoGenDecl& d, int64_t frames) {
    if (d.audio_channels <= 0 || d.fps_num <= 0) return 0;
    return (int32_t)round_half_even_ratio(frames * d.fps_den * d.audio_rate, d.fps_num);
}

int64_t exact_audio_samples(const RadVideoGenDecl& d, int64_t frames) {
    if (d.audio_channels <= 0 || d.fps_num <= 0 || d.fps_den <= 0 || frames <= 0 ||
        d.sample_rate <= 0)
        return 0;
    return round_half_even_ratio(frames * d.fps_den * d.sample_rate, d.fps_num);
}

/* Region offsets and sizes, in the enum's order (video_driver.h), and the total; shared by the
 * allocation and the VRAM budget. `ep` and `pd` are the vision tower's patches a pass and patch
 * width, 0 without one. */
int64_t carve_video(const RadVideoGenDecl& d, int64_t max_tok, int64_t ep, int64_t pd,
                    int64_t enc_image_side, int64_t (*bytes)[2], int n) {
    /* A guided model's VCOND carries the negative prompt after the positive. */
    const int64_t prompts = d.guidance ? 2 : 1;
    /* A schedule's steps: a request's, at most max_steps, plus the refinement rungs an upscaling
     * request appends after them (video_schedule). */
    const int64_t sched_cap = (int64_t)d.max_steps + std::max<int32_t>(d.n_refine_rungs, 0);
    const int64_t enc_img_px = enc_image_side > 0 ? enc_image_side * enc_image_side : 0;
    const int64_t enc_px = std::max(d.max_enc_frames * d.max_enc_side * d.max_enc_side, enc_img_px);
    const int64_t want[] = {
        prompts * d.max_text * 4,   /* R_TOK */
        prompts * d.max_text * 4,   /* R_POS */
        3 * 4,                   /* R_CU */
        3 * max_tok * 4,         /* R_ROPE: a step's positions, or the prompt's M-RoPE */
        RAD_VGEOM_N * 4,         /* R_GEOM */
        16 * 4,                  /* R_SCHED */
        sched_cap * 4,           /* R_TV */
        sched_cap * 4,           /* R_TA */
        12 * 4,                  /* R_SEED: the request's, a step's own, er_sde's integers */
        4,                       /* R_LANE */
        4,                       /* R_FIRST */
        kSegCap * 4,             /* R_SEG */
        2 * kSegCap * 4,         /* R_MOD: the boundaries, then a cell a group */
        4 * 4,                   /* R_LAT */
        4,                       /* R_UP */
        d.max_text * 4,          /* R_MMROW: a row a placeholder token */
        ep * pd * 2,             /* R_ENCPIX: [ep, pd] bf16 */
        4 * ep * 4,              /* R_ENCCRD: [4, ep] i32 */
        (ep + 2) * 4,            /* R_ENCCU */
        enc_px * 3 * 4,                                               /* R_ENCPX: f32 */
        d.max_enc_samples * d.audio_channels * 4,                     /* R_ENCSM: f32 */
        kEncGeomCap * 4,         /* R_ENCG */
        d.image_cond ? d.max_area * 3 * 2 : 0,   /* R_IMG: a first frame, bf16 */
        8 * 4,                   /* R_GUIDE */
        kContWeightsCap * 4,     /* R_CONTW: rolling-window overlap blend weights */
    };
    return carve_regions(want, bytes, n);
}

int64_t frames_bytes_of(const RadVideoGenDecl& d) {
    return (d.frames_per_chunk + (d.max_chunks == 1 ? d.frames_tail : std::max<int64_t>(0, d.frames_tail))) * d.max_area * 3;
}

/* The samples a channel of a soundtrack under `frames` frames: its latents rounded up, which
 * bounds the rounding video_shape does. */
int64_t samples_of(const RadVideoGenDecl& d, int32_t frames) {
    if (d.audio_channels == 0) return 0;
    const int64_t num = (int64_t)frames * d.fps_den * d.audio_rate;
    return (num / d.fps_num + 1) * (d.sample_rate / d.audio_rate);
}

/* The vision tower's patches a pass and patch width, 0 without a tower. */
void encoder_bounds(const Program& prog, int64_t* ep, int64_t* pd) {
    *ep = prog.encoder.modalities != 0 ? prog.ctx.max_enc_patches : 0;
    *pd = prog.encoder.modalities != 0 ? prog.encoder.patch_dim : 0;
}
}  /* namespace */

int64_t VideoDriver::device_bytes(const Program& prog) {
    if (!prog.is_video_generator()) return 0;
    int64_t ep = 0, pd = 0;
    encoder_bounds(prog, &ep, &pd);
    int64_t b[R_N][2];
    return carve_video(prog.video_gen, prog.ctx.max_tok, ep, pd, prog.video_enc_image_side, b, R_N);
}

int VideoDriver::init(const Program& prog, PositionsFn positions,
                      const std::vector<RankIO>& ranks, PackFn pack, EncodeGeomFn enc_geom) {
    fini();
    if (!prog.is_video_generator()) return RAD_E_STATE;
    decl_  = prog.video_gen;
    long_  = prog.video_long;
    samplers_ = video_samplers(decl_, prog.video_samplers);
    schedulers_ = video_schedulers(decl_, prog.video_samplers);
    rungs_ = prog.vgen_str.rungs;
    decl_.rungs = rungs_.empty() ? nullptr : rungs_.data();
    name_  = prog.vgen_str.name;
    positions_ = positions;
    pack_ = pack;
    enc_geom_ = enc_geom;
    max_tok_ = prog.ctx.max_tok;
    encoder_bounds(prog, &max_enc_, &patch_dim_);
    if (!positions_) {
        RAD_ERR("video generator '%s': the plugin exports no rad_arch_video_positions, which a "
                "video generator must", name_.c_str());
        return RAD_E_UNSUPPORTED;
    }
    decoder_names_ = prog.vgen_str.decoders;
    decoder_area_ = prog.vgen_str.decoder_max_area;
    refine_rungs_ = prog.vgen_str.refine_rungs;
    decl_.refine_rungs = refine_rungs_.empty() ? nullptr : refine_rungs_.data();
    default_negative_ = prog.vgen_str.default_negative;
    decl_.default_negative = default_negative_.c_str();
    const int64_t prompts = decl_.guidance ? 2 : 1;
    if (max_tok_ < prompts * decl_.max_text) {
        RAD_ERR("video generator '%s': a pass carries %lld rows and %s may be %lld tokens",
                name_.c_str(), (long long)max_tok_, prompts == 2 ? "a prompt and its negative" :
                "a prompt", (long long)(prompts * decl_.max_text));
        return RAD_E_UNSUPPORTED;
    }
    int64_t b[R_N][2];
    const int64_t total = carve_video(decl_, max_tok_, max_enc_, patch_dim_,
                                      prog.video_enc_image_side, b, R_N);
    RAD_TRY(init_staging(b, total, ranks, "video generator"));
    frames_bytes_ = frames_bytes_of(decl_);
    audio_bytes_ = samples_of(decl_, (int32_t)(decl_.frames_per_chunk * decl_.max_chunks +
                                               decl_.frames_tail)) *
                   decl_.audio_channels * 4;
    frames_host_ = static_cast<uint8_t*>(rad_dev_alloc(frames_bytes_, RAD_MEM_HOST_PINNED));
    if (audio_bytes_ > 0)
        audio_host_ = static_cast<float*>(rad_dev_alloc(audio_bytes_, RAD_MEM_HOST_PINNED));
    duration_host_ = static_cast<float*>(rad_dev_alloc(64, RAD_MEM_HOST_PINNED));
    if (!frames_host_ || (audio_bytes_ > 0 && !audio_host_) || !duration_host_) {
        RAD_ERR("video generator: no pinned host memory for the outputs (%lld + %lld bytes)",
                (long long)frames_bytes_, (long long)audio_bytes_);
        fini();
        return RAD_E_NOMEM;
    }
    vout_.assign(ranks_.size(), VideoGenPass{});
    init_lanes(decl_.max_lanes);
    return RAD_OK;
}

void VideoDriver::fini_extra() {
    if (frames_host_) rad_dev_free(frames_host_, RAD_MEM_HOST_PINNED);
    if (audio_host_) rad_dev_free(audio_host_, RAD_MEM_HOST_PINNED);
    if (duration_host_) rad_dev_free(duration_host_, RAD_MEM_HOST_PINNED);
    duration_host_ = nullptr;
    frames_host_ = nullptr;
    audio_host_ = nullptr;
}

/* ================================================================== requests */
/* A length head's prediction (RadVideoGenDecl::duration_out) in chunks: diffusers'
 * LTX2DurationHead.predict_num_frames on the chunk grid -- the seconds clamped to the declared
 * bounds, rounded to frames, floored to the grid and lifted one chunk when that falls under the
 * minimum -- then held to min_chunks..max_chunks. `note` says what was clamped. */
int32_t VideoDriver::predicted_chunks(double log_seconds, std::string* note) const {
    const RadVideoGenDecl& d = decl_;
    const double fps = (double)d.fps_num / (double)d.fps_den;
    float e = std::exp((float)log_seconds);
    if (d.duration_dtype == RAD_BF16) e = rad_bf16_to_f32(rad_f32_to_bf16(e));
    const double sec = e;
    auto round_even = [](double v) { return (int64_t)std::nearbyint(v); };
    const int64_t lo = std::max<int64_t>(1, round_even(d.duration_min * fps));
    const int64_t hi = round_even(d.duration_max * fps);
    const int64_t want = (!std::isfinite(sec) || sec >= d.duration_max) ? hi
                       : (sec <= d.duration_min)                        ? lo
                       : round_even(sec * fps);
    const int64_t frames = std::max(lo, std::min(want, hi));
    int64_t n = std::max<int64_t>(0, (frames - d.frames_tail) / d.frames_per_chunk);
    if (d.frames_per_chunk * n + d.frames_tail < lo &&
        d.frames_per_chunk * (n + 1) + d.frames_tail <= hi)
        ++n;
    std::string what = fmt(": %.3f s predicted", sec);
    if (!(sec >= d.duration_min && sec <= d.duration_max))
        what += fmt(", held to %g..%g s", d.duration_min, d.duration_max);
    if (n < d.min_chunks || n > d.max_chunks) {
        n = std::max<int64_t>(d.min_chunks, std::min<int64_t>(n, d.max_chunks));
        what += fmt(", within the %lld..%lld frames this model makes",
                    (long long)(d.frames_per_chunk * d.min_chunks + d.frames_tail),
                    (long long)(d.frames_per_chunk * d.max_chunks + d.frames_tail));
    }
    if (note) *note = what;
    return (int32_t)n;
}

/* The encode passes and the reference table (RadVideoGenBatch::ref_tab) of window `win_idx`'s
 * media, in the order of `refs`. For multi-window rolling continuation:
 *   - reference media (IMAGE / VIDEO / VIDEO_AUDIO / AUDIO) stay in ref_tab on every window and
 *     are encoded once before window 0;
 *   - first_frame is pinned on window 0 only; last_frame is pinned on the final window only;
 *   - windows > 0 prepend a frame-0 continuation keyframe carrying the previous window's tail
 *     latents directly in latent space (read from the lane's continuation buffers, not encoded);
 *   - guide_audio is sliced onto each window's frame range and encoded per window. */
int VideoDriver::plan_refs(Job& j, const VideoRequest& r, int32_t frames, int32_t win_idx,
                           std::string* why) const {
    const RadVideoGenDecl& d = decl_;
    auto no = [&](const std::string& w) {
        if (why) *why = w;
        return RAD_E_INVAL;
    };
    const bool multi = j.windows.size() > 1;
    const bool is_first_win = win_idx == 0;
    const bool is_last_win = !multi || win_idx + 1 == (int32_t)j.windows.size();
    j.ref_tab.clear();
    j.enc_q.clear();
    j.enc_pre = 0;
    j.win_guide_samples.clear();
    j.win_guide_n = 0;
    j.win_guide_ch = 0;
    if (r.refs.empty() && is_first_win) return RAD_OK;
    if (!pack_ || (!r.refs.empty() && !enc_geom_))
        return no("this model conditions on no reference media");
    int32_t eg[kEncGeomCap];
    auto is_audio = [](const VideoRefMedia& m) {
        return m.kind == VideoRefMedia::AUDIO || m.kind == VideoRefMedia::VIDEO_AUDIO ||
               m.kind == VideoRefMedia::GUIDE_AUDIO;
    };
    auto valid_audio_buf = [&](const VideoRefMedia& m) -> bool {
        if (m.enc_n < 1 || m.enc_channels < 1) return false;
        if (d.audio_channels > 0 && m.enc_channels > d.audio_channels) return false;
        if (m.enc_n > std::numeric_limits<int64_t>::max() / m.enc_channels) return false;
        return m.enc_samples.size() == (size_t)(m.enc_n * m.enc_channels);
    };
    auto valid_video_buf = [&](const VideoRefMedia& m) -> bool {
        if (m.enc_frames < 1 || m.enc_h < 1 || m.enc_w < 1) return false;
        const int64_t area = (int64_t)m.enc_h * m.enc_w;
        if (area <= 0 || area > std::numeric_limits<int64_t>::max() / 3) return false;
        if (m.enc_frames > std::numeric_limits<int64_t>::max() / (area * 3)) return false;
        return m.enc_pixels.size() == (size_t)(m.enc_frames * area * 3);
    };
    /* A picture's or video's latent frames or a soundtrack's latents, -1 for media refused. */
    auto latents_for_audio = [&](int64_t n_samples, int32_t ch) -> int64_t {
        if (d.max_enc_samples <= 0 || n_samples < 1 || ch < 1 ||
            (d.audio_channels > 0 && ch > d.audio_channels)) return -1;
        const int64_t in[4] = { n_samples, 0, 0, ch };
        if (enc_geom_(RAD_GEN_PASS_AENCODE, in, eg, kEncGeomCap) < 0) return -1;
        return eg[12];
    };
    auto latents = [&](const VideoRefMedia& m) -> int64_t {
        const bool audio = is_audio(m);
        if (audio ? d.max_enc_samples <= 0 : d.max_enc_side <= 0) return -1;
        if (audio ? !valid_audio_buf(m) : !valid_video_buf(m)) return -1;
        const int64_t in[4] = { audio ? m.enc_n : m.enc_frames, audio ? 0 : m.enc_h,
                                audio ? 0 : m.enc_w, audio ? m.enc_channels : 3 };
        const int32_t kind = audio ? RAD_GEN_PASS_AENCODE : RAD_GEN_PASS_VENCODE;
        if (enc_geom_(kind, in, eg, kEncGeomCap) < 0) return -1;
        return audio ? eg[12] : eg[24];
    };
    auto refused = [&](const VideoRefMedia& m) {
        return no("'" + m.name + "' is not media this model's encoders take (" +
                  (is_audio(m)
                       ? std::to_string(m.enc_n) + " samples"
                       : std::to_string(m.enc_w) + "x" + std::to_string(m.enc_h) + ", " +
                             std::to_string(m.enc_frames) + " frames") + ")");
    };
    auto grid = [&](const VideoRefMedia& m, int32_t* lh, int32_t* lw) {
        if (d.enc_ratio < 1 || m.enc_h % d.enc_ratio || m.enc_w % d.enc_ratio) return false;
        *lh = m.enc_h / d.enc_ratio;
        *lw = m.enc_w / d.enc_ratio;
        return true;
    };
    std::vector<int32_t> keys, guide;
    j.ref_tab.assign(2, 0);

    /* Rolling-window continuation keyframe at frame 0 for windows > 0. */
    int32_t cont_ov_frames = 0;
    if (!is_first_win) {
        const int32_t ov_c = j.windows[(size_t)win_idx].overlap_chunks;
        const int32_t ov_lat = (int32_t)(d.latents_per_chunk * ov_c + d.latents_tail);
        cont_ov_frames = (int32_t)(d.frames_per_chunk * ov_c + d.frames_tail);
        const VideoShape prev_s =
            video_shape(d, r.width, r.height, j.windows[(size_t)win_idx - 1].n_chunks);
        const int64_t prev_step_f =
            (int64_t)j.windows[(size_t)win_idx - 1].emit_chunks * d.frames_per_chunk;
        const int32_t ov_aud = d.audio_channels > 0
            ? std::max<int32_t>(0, prev_s.n_audio - audio_latents_of(d, prev_step_f)) : 0;
        keys.insert(keys.end(), { 0, ov_lat, ov_aud });
    }

    const int32_t win_f0 = multi ? j.windows[(size_t)win_idx].start_chunk * (int32_t)d.frames_per_chunk
                                 : 0;
    const int32_t total_f = multi ? j.total_frames : frames;
    bool seen_guide = false;
    int32_t user_kf_slot = 0;
    for (size_t i = 0; i < r.refs.size(); ++i) {
        const VideoRefMedia& m = r.refs[i];
        if (m.kind == VideoRefMedia::VIDEO_AUDIO) continue;
        if (m.kind == VideoRefMedia::GUIDE_AUDIO) {
            if (seen_guide) return no("a request carries one song guide");
            seen_guide = true;
            if (d.max_enc_samples <= 0 || !valid_audio_buf(m)) return refused(m);
            const double per_frame = (double)d.audio_rate * (double)d.fps_den / (double)d.fps_num;
            if (m.frame < 0 || m.frame >= total_f)
                return no("'" + m.name + "' starts at frame " + std::to_string(m.frame) +
                          ", outside the video's " + std::to_string(total_f) + " frames");
            if (!multi) {
                const int64_t t = latents(m);
                if (t < 1) return refused(m);
                const double room = std::floor((double)j.geom.n_audio - per_frame * m.frame);
                if (room < 1.0)
                    return no("'" + m.name + "' starts at frame " + std::to_string(m.frame) +
                              ", outside the video's " + std::to_string(frames) + " frames");
                j.enc_q.push_back({ RAD_ENC_GUIDE, 1, (int32_t)i });
                guide = { m.frame, 0, (int32_t)std::min<double>((double)t, room) };
                continue;
            }
            /* Multi-window: slice the song guide onto [win_f0, win_f0 + frames). */
            const int32_t win_f1 = win_f0 + frames;
            if (m.frame >= win_f1) continue;
            const double spf = (double)d.sample_rate * (double)d.fps_den / (double)d.fps_num;
            const int32_t local_f = m.frame >= win_f0 ? (m.frame - win_f0) : 0;
            const int64_t src_off = m.frame >= win_f0
                ? 0 : (int64_t)std::llround((double)(win_f0 - m.frame) * spf);
            if (src_off >= m.enc_n) continue;
            const int64_t need = (int64_t)std::ceil((double)(frames - local_f) * spf);
            const int64_t slice_n =
                std::min<int64_t>({ m.enc_n - src_off, std::max<int64_t>(1, need),
                                    d.max_enc_samples });
            const int64_t t = latents_for_audio(slice_n, m.enc_channels);
            if (t < 1) return refused(m);
            const double room = std::floor((double)j.geom.n_audio - per_frame * local_f);
            if (room < 1.0) continue;
            j.win_guide_ch = m.enc_channels;
            j.win_guide_n = slice_n;
            j.win_guide_samples.resize((size_t)(slice_n * m.enc_channels));
            for (int32_t c = 0; c < m.enc_channels; ++c)
                std::memcpy(j.win_guide_samples.data() + (size_t)c * (size_t)slice_n,
                            m.enc_samples.data() + (size_t)c * (size_t)m.enc_n + (size_t)src_off,
                            (size_t)slice_n * sizeof(float));
            j.enc_q.push_back({ RAD_ENC_GUIDE, 1, (int32_t)i });
            guide = { local_f, 0, (int32_t)std::min<double>((double)t, room) };
            /* Avoid overlapping continuation audio and guide_audio on the same timestamps. */
            if (!is_first_win && !keys.empty() && local_f < cont_ov_frames) {
                const int32_t keep_a = local_f == 0 ? 0 : (int32_t)std::floor(per_frame * local_f);
                keys[2] = std::min(keys[2], keep_a);
            }
            continue;
        }
        const int64_t t = latents(m);
        int32_t lh = 0, lw = 0;
        if (t < 1 || (!is_audio(m) && !grid(m, &lh, &lw))) return refused(m);
        if (m.kind == VideoRefMedia::FIRST_FRAME || m.kind == VideoRefMedia::LAST_FRAME) {
            if (lh != j.geom.lat_h || lw != j.geom.lat_w)
                return no("'" + m.name + "' is not the video's size");
            const bool active = m.kind == VideoRefMedia::FIRST_FRAME ? is_first_win : is_last_win;
            if (!active) continue;
            const int32_t n = ++user_kf_slot;
            j.enc_q.push_back({ RAD_ENC_KEYFRAME, n, (int32_t)i });
            keys.insert(keys.end(), { m.kind == VideoRefMedia::FIRST_FRAME ? 0 : frames - 1,
                                      (int32_t)t, 0 });
            continue;
        }
        int32_t kind = RAD_VREF_PICTURE, enc = RAD_ENC_IMAGE, sound = 0;
        int64_t cap = d.max_ref_images;
        if (m.kind == VideoRefMedia::AUDIO) {
            kind = RAD_VREF_AUDIO;
            enc = RAD_ENC_AUDIO;
            cap = d.max_ref_audios;
        } else if (m.kind == VideoRefMedia::VIDEO) {
            kind = RAD_VREF_VIDEO;
            enc = RAD_ENC_VIDEO;
            cap = d.max_ref_videos;
            for (size_t k = 0; k < r.refs.size(); ++k) {
                const VideoRefMedia& a = r.refs[k];
                if (a.kind != VideoRefMedia::VIDEO_AUDIO || a.index != m.index) continue;
                const int64_t at = latents(a);
                if (at < 1) return refused(a);
                sound = (int32_t)at;
                if (is_first_win) j.enc_q.push_back({ RAD_ENC_VAUDIO, m.index, (int32_t)k });
            }
        }
        if (m.index < 1 || m.index > cap)
            return no("'" + m.name + "' is reference " + std::to_string(m.index) + " of its kind "
                      "and this model takes " + std::to_string(cap));
        if (is_first_win) j.enc_q.push_back({ enc, m.index, (int32_t)i });
        ++j.ref_tab[0];
        j.ref_tab.insert(j.ref_tab.end(),
                         { kind, m.index, lh, lw, kind == RAD_VREF_AUDIO ? 0 : (int32_t)t,
                           kind == RAD_VREF_AUDIO ? (int32_t)t : sound });
    }
    /* The guide is the last keyframe, as ComfyUI appends it after the first and last frames. */
    keys.insert(keys.end(), guide.begin(), guide.end());
    j.ref_tab[1] = (int32_t)keys.size() / 3;
    j.ref_tab.insert(j.ref_tab.end(), keys.begin(), keys.end());
    j.enc_pre = j.enc_q.size();
    /* The prompt's vision pads: each picture's tokens, and each temporal block of a video
     * (including its flanking vision markers, leaving `<T.T seconds>` timestamp text as text),
     * which ComfyUI modulates as video (modality 0). */
    const size_t at = j.ref_tab.size();
    j.ref_tab.push_back(0);
    if (r.media)
        for (const mm::Placed& pl : r.media->items) {
            if (!pl.item) continue;
            if (pl.item->kind == mm::Kind::Image) {
                const int64_t n = (int64_t)pl.item->expand.size();
                if (pl.tok < 0 || n < 1 || pl.tok + n > j.geom.n_text) continue;
                ++j.ref_tab[at];
                j.ref_tab.insert(j.ref_tab.end(), { pl.tok, (int32_t)n });
            } else if (pl.item->kind == mm::Kind::Video) {
                if (!pl.item->seg_at.empty() && pl.item->seg_rows > 0) {
                    const int64_t esz = (int64_t)pl.item->expand.size();
                    for (int32_t off : pl.item->seg_at) {
                        const int64_t s0 = std::max<int64_t>(0, (int64_t)off - 1);
                        const int64_t s1 = std::min<int64_t>(esz, (int64_t)off + pl.item->seg_rows + 1);
                        const int64_t start = (int64_t)pl.tok + s0;
                        const int64_t len = s1 - s0;
                        if (start < 0 || len < 1 || start + len > j.geom.n_text) continue;
                        ++j.ref_tab[at];
                        j.ref_tab.insert(j.ref_tab.end(), { (int32_t)start, (int32_t)len });
                    }
                } else {
                    const int64_t n = (int64_t)pl.item->expand.size();
                    if (pl.tok < 0 || n < 1 || pl.tok + n > j.geom.n_text) continue;
                    ++j.ref_tab[at];
                    j.ref_tab.insert(j.ref_tab.end(), { pl.tok, (int32_t)n });
                }
            }
        }
    return RAD_OK;
}

/* A step's packed sequence with the request's references in, at geometry `g`. */
int VideoDriver::lay_out(const RadVideoGeom& g, const std::vector<int32_t>& tab, Pack* out,
                         std::string* why, bool* row_overflow) const {
    auto no = [&](const std::string& w) {
        if (why) *why = w;
        return RAD_E_INVAL;
    };
    int32_t n_seg = 0, n_mod = 0;
    const int64_t rows = pack_(&g, tab.data(), nullptr, &n_seg, nullptr, &n_mod, nullptr, 0);
    if (rows <= 0 || n_seg < 2 || n_mod < 3 || n_mod % 2 == 0 || n_seg > kSegCap ||
        n_mod > 2 * kSegCap)
        return no("the model cannot lay these references out");
    if (rows > max_tok_) {
        if (row_overflow) *row_overflow = true;
        return no("a step with these references is " + std::to_string(rows) + " rows and a pass "
                  "carries " + std::to_string(max_tok_) + "; ask for a shorter or smaller video, "
                  "or fewer references");
    }
    out->rows = rows;
    out->seg.assign((size_t)n_seg, 0);
    out->mod.assign((size_t)n_mod, 0);
    out->pos.assign((size_t)(3 * rows), 0.0f);
    if (pack_(&g, tab.data(), out->seg.data(), &n_seg, out->mod.data(), &n_mod, out->pos.data(),
              3 * rows) != rows)
        return no("the model cannot lay these references out");
    const int32_t cells = 1 + *std::max_element(out->mod.begin() + (n_mod + 1) / 2, out->mod.end());
    if (decl_.max_mod_cells > 0 && cells > decl_.max_mod_cells)
        return no("these references read " + std::to_string(cells) + " modulations and this "
                  "model's table holds " + std::to_string(decl_.max_mod_cells));
    return RAD_OK;
}

/* An upscaled request's keyframes, pinned on the grid its steps run on: encoded at the small size
 * before the prompt, then at the full size into the same slots once the upscale is done. */
int VideoDriver::plan_small_keys(Job& j, const VideoRequest& r, std::string* why) const {
    const RadVideoGenDecl& d = decl_;
    std::vector<Job::EncItem> q;
    int32_t eg[kEncGeomCap];
    for (const Job::EncItem& it : j.enc_q) {
        if (it.kind != RAD_ENC_KEYFRAME) continue;
        const VideoRefMedia& m = r.refs[(size_t)it.ref];
        const int64_t in[4] = { m.enc_frames, m.small_h, m.small_w, 3 };
        if (m.enc_frames < 1 || m.small_h < 1 || m.small_w < 1 ||
            (int64_t)m.small_h * m.small_w > std::numeric_limits<int64_t>::max() / 3 ||
            m.enc_frames > std::numeric_limits<int64_t>::max() / ((int64_t)m.small_h * m.small_w * 3) ||
            m.small_pixels.size() != (size_t)((int64_t)m.enc_frames * m.small_h * m.small_w * 3) ||
            d.enc_ratio < 1 || m.small_h % d.enc_ratio || m.small_w % d.enc_ratio ||
            m.small_h / d.enc_ratio != j.geom_small.lat_h ||
            m.small_w / d.enc_ratio != j.geom_small.lat_w ||
            enc_geom_(RAD_GEN_PASS_VENCODE, in, eg, kEncGeomCap) < 0) {
            if (why) *why = "'" + m.name + "' has no picture at the latent upscale's small size "
                            "the model's encoder takes";
            return RAD_E_INVAL;
        }
        q.push_back({ it.kind, it.slot, it.ref, true });
    }
    /* The references and the song guide do not depend on the size: once, before the prompt. */
    for (const Job::EncItem& it : j.enc_q)
        if (it.kind != RAD_ENC_KEYFRAME) q.push_back(it);
    j.enc_pre = q.size();
    for (const Job::EncItem& it : j.enc_q)
        if (it.kind == RAD_ENC_KEYFRAME) q.push_back(it);
    j.enc_q = std::move(q);
    return RAD_OK;
}

/* Window `win_idx`'s shape: geometry, rows, positions, packed refs, schedule and upscale split. */
int VideoDriver::shape_window(Job& j, const VideoRequest& r, int32_t win_idx, int32_t steps,
                              bool update_ticket, std::string* why, bool* row_overflow) {
    const RadVideoGenDecl& d = decl_;
    auto no = [&](const std::string& w) {
        if (why) *why = w;
        return RAD_E_INVAL;
    };
    const int32_t chunks = j.windows[(size_t)win_idx].n_chunks;
    const int64_t T = (int64_t)r.tokens.size();
    const VideoShape s = video_shape(d, r.width, r.height, chunks);
    j.geom.n_text = (int32_t)(d.step_text_rows > 0 ? d.step_text_rows : T);
    j.geom.frames = s.frames;
    j.geom.lat_frames = s.lat_frames;
    j.geom.lat_h = s.lat_h;
    j.geom.lat_w = s.lat_w;
    j.geom.n_audio = s.n_audio;
    j.rows = j.geom.n_text + s.audio_rows + s.video_rows;
    if (j.rows > max_tok_) {
        if (row_overflow) *row_overflow = true;
        return no("a step of this video is " + std::to_string(j.rows) + " rows and a pass "
                  "carries " + std::to_string(max_tok_) + "; ask for a shorter or smaller video");
    }
    const int64_t nr = positions_(RAD_VPOS_STEP, &j.geom, nullptr, 0);
    const int64_t nd = positions_(RAD_VPOS_DECODE, &j.geom, nullptr, 0);
    if (nr != j.rows || nd <= 0 || nd > max_tok_) {
        if (nd > max_tok_ && row_overflow) *row_overflow = true;
        return no("the model lays this video out in " + std::to_string(nr) + " step rows and " +
                  std::to_string(nd) + " decoder rows, which this server cannot run");
    }
    j.dec_rows = nd;
    j.pos.assign((size_t)(3 * nr), 0.0f);
    if (positions_(RAD_VPOS_STEP, &j.geom, j.pos.data(), nr) != nr)
        return no("the model could not lay this video out");
    RAD_TRY(plan_refs(j, r, s.frames, win_idx, why));
    j.pack = Pack{};
    j.pack_small = Pack{};
    if (!j.ref_tab.empty()) RAD_TRY(lay_out(j.geom, j.ref_tab, &j.pack, why, row_overflow));
    /* The schedule follows the upscale's split, which needs the small size first. A continuation
     * window runs at the full size throughout: its small steps could only be conditioned on the
     * previous window's small latents, which the refine moves away from the final ones the
     * overlap holds, so its own frames would cut from the overlap's. */
    const bool upscaling = r.upscale > 1.0 && win_idx == 0;
    const bool own_refine = upscaling && d.n_refine_rungs > 0;
    int64_t first_tokens = s.video_rows;
    if (upscaling) {
        int32_t sw = 0, sh = 0;
        video_small_size(d, r.width, r.height, r.upscale, &sw, &sh);
        first_tokens = video_shape(d, sw, sh, chunks).video_rows;
    }
    j.sched = video_schedule(d, steps, first_tokens, own_refine, r.shift_video, r.shift_audio,
                             r.scheduler);
    if (j.sched.steps < 1) return no("the schedule has no steps");
    /* er_sde's log SNR is infinite at sigma 1: ComfyUI's offset_first_sigma_for_snr, at each
     * stream's shift. */
    if (r.sampler == RAD_SAMPLER_ER_SDE) {
        auto offset = [&](std::vector<float>& sig, double asked, double own) {
            if (sig[0] >= 1.0f)
                sig[0] = flow_percent_to_sigma(asked > 0.0 ? asked : own, 1.0e-4);
        };
        offset(j.sched.sig_v, r.shift_video, d.shift_video);
        if (d.audio_channels > 0) offset(j.sched.sig_a, r.shift_audio, d.shift_audio);
    }
    int32_t first_w = r.width, first_h = r.height;
    int32_t tk_small_w = 0, tk_small_h = 0, tk_refine = 0;
    bool has_upscale_ticket = false;
    j.split = 0;
    j.factor = 0.0f;
    if (upscaling) {
        if (!(d.upscale_max > 1.0)) return no("this model has no latent upscaler");
        if (d.upscale_exact) {
            const int64_t m = (int64_t)std::llround(d.size_multiple * d.upscale_max);
            if (r.upscale != d.upscale_max || r.width % m || r.height % m)
                return no("this model's latent upscaler enlarges by exactly " +
                          fmt("%g", d.upscale_max) + ": latent_upscale must be that, and both "
                          "sides multiples of " + std::to_string(m));
        }
        if (r.upscale > d.upscale_max)
            return no("latent_upscale is at most " + fmt("%g", d.upscale_max) + " for this model");
        int32_t sw = 0, sh = 0;
        video_small_size(d, r.width, r.height, r.upscale, &sw, &sh);
        if (sw == r.width && sh == r.height)
            return no("latent_upscale " + fmt("%g", r.upscale) + " leaves " +
                      std::to_string(r.width) + "x" + std::to_string(r.height) + " as it is: "
                      "the small size is each side over the factor, rounded to a multiple of " +
                      std::to_string(d.size_multiple));
        const int32_t evals = j.sched.steps;
        int32_t refine = r.refine;
        if (own_refine) {
            if (refine != 0 && refine != d.n_refine_rungs)
                return no("upscale_refine_steps must be " + std::to_string(d.n_refine_rungs) +
                          ": this model refines the upscaled video over the schedule it was "
                          "trained on");
            refine = d.n_refine_rungs;
        }
        if (refine == 0) refine = std::min<int32_t>(d.upscale_refine, evals - 1);
        if (refine < 1 || refine >= evals)
            return no("upscale_refine_steps must be 1.." + std::to_string(evals - 1) + ": the "
                      "schedule takes " + std::to_string(evals) + " evaluations and the small "
                      "size at least one of them");
        const VideoShape ss = video_shape(d, sw, sh, chunks);
        j.geom_small = j.geom;
        j.geom_small.lat_h = ss.lat_h;
        j.geom_small.lat_w = ss.lat_w;
        j.rows_small = j.geom.n_text + ss.audio_rows + ss.video_rows;
        const int64_t ns = positions_(RAD_VPOS_STEP, &j.geom_small, nullptr, 0);
        if (ns != j.rows_small)
            return no("the model lays the small size " + std::to_string(sw) + "x" +
                      std::to_string(sh) + " out in " + std::to_string(ns) + " step rows, which "
                      "this server cannot run");
        j.pos_small.assign((size_t)(3 * ns), 0.0f);
        if (positions_(RAD_VPOS_STEP, &j.geom_small, j.pos_small.data(), ns) != ns)
            return no("the model could not lay the small size out");
        if (!j.ref_tab.empty()) RAD_TRY(lay_out(j.geom_small, j.ref_tab, &j.pack_small, why, row_overflow));
        if (!j.ref_tab.empty() && j.ref_tab[1] > 0) RAD_TRY(plan_small_keys(j, r, why));
        j.split = evals - refine;
        j.factor = (float)(((double)r.width / sw + (double)r.height / sh) / 2.0);
        tk_small_w = sw;
        tk_small_h = sh;
        tk_refine = refine;
        has_upscale_ticket = true;
        first_w = sw;
        first_h = sh;
    }
    if (!r.image.empty()) {
        if (!d.image_cond) return no("this model cannot start from a picture");
        if (win_idx == 0 && r.image.size() != (size_t)first_w * first_h * 3)
            return no("the first frame is not " + std::to_string(first_w) + "x" +
                      std::to_string(first_h) + " RGB");
    }
    j.n_chunks = chunks;
    j.emit_chunks = j.windows[(size_t)win_idx].emit_chunks;
    j.n_samples = d.audio_channels > 0 ? (int64_t)s.n_audio * (d.sample_rate / d.audio_rate) : 0;
    if (update_ticket) {
        VideoTicket& t = *r.ticket;
        if (has_upscale_ticket) {
            t.small_width.store(tk_small_w, std::memory_order_release);
            t.small_height.store(tk_small_h, std::memory_order_release);
            t.refine.store(tk_refine, std::memory_order_release);
        }
        t.frames.store(s.frames, std::memory_order_release);
        t.steps.store(j.sched.steps, std::memory_order_release);
        t.windows.store(1, std::memory_order_release);
        t.rows.store(j.pack.rows > 0 ? j.pack.rows : j.rows, std::memory_order_release);
    }
    return RAD_OK;
}

/* Partition total_chunks > max_chunks into overlapping rolling windows of [min_chunks, win_cap],
 * shrinking win_cap if needed so every window's packed sequence (including overlap + refs) fits
 * max_tok_, and preferring chunk advances that land on exact integer audio-latent boundaries. */
int VideoDriver::plan_windows(Job& j, const VideoRequest& r, int32_t total_chunks, int32_t steps,
                              std::string* why) {
    const RadVideoGenDecl& d = decl_;
    auto no = [&](const std::string& w) {
        if (why) *why = w;
        return RAD_E_INVAL;
    };
    if (!pack_) return no("this model does not support rolling-window continuation");
    const int32_t min_c = (int32_t)d.min_chunks, max_c = (int32_t)d.max_chunks;
    const int32_t ov = long_.long_overlap_chunks > 0
        ? long_.long_overlap_chunks : std::min<int32_t>(2, max_c - 1);
    if (ov < 1 || ov >= max_c) return no("invalid rolling-window overlap");

    int32_t align_c = 1;
    if (d.audio_channels > 0 && d.fps_num > 0) {
        const int64_t g = std::gcd<int64_t>(d.frames_per_chunk * d.fps_den * d.audio_rate,
                                            d.fps_num);
        if (g > 0) align_c = (int32_t)(d.fps_num / g);
    }

    auto round_up = [](int32_t v, int32_t a) { return v <= 0 ? 0 : ((v + a - 1) / a) * a; };
    auto round_dn = [](int32_t v, int32_t a) { return v < 0 ? -1 : (v / a) * a; };

    auto partition_for = [&](int32_t win_cap, std::vector<Job::Window>* out) -> bool {
        out->clear();
        const int32_t max_step = win_cap - ov;
        if (max_step < 1) return false;
        const int32_t k_min = std::max<int32_t>(2, (total_chunks - ov + max_step - 1) / max_step);
        for (const int32_t a : { align_c, 1 }) {
            const int32_t lo_s = round_up(std::max<int32_t>(1, min_c - ov), a);
            const int32_t hi_s = round_dn(max_step, a);
            if (lo_s <= 0 || lo_s > hi_s) continue;
            for (int32_t K = k_min; K <= total_chunks; ++K) {
                const int32_t lo_sum = round_up(std::max((K - 1) * lo_s, total_chunks - win_cap), a);
                const int32_t hi_sum = round_dn(std::min((K - 1) * hi_s, total_chunks - min_c), a);
                if (lo_sum > hi_sum) continue;
                const int32_t ideal = ((int32_t)std::llround((double)(K - 1) *
                                                             (total_chunks - ov) / (double)K / a)) * a;
                const int32_t sum_s = std::max(lo_sum, std::min(ideal, hi_sum));
                const int32_t units = sum_s / a;
                const int32_t q = units / (K - 1), rem = units % (K - 1);
                int32_t cur = 0;
                for (int32_t i = 0; i < K - 1; ++i) {
                    const int32_t st = (q + (i < rem ? 1 : 0)) * a;
                    out->push_back({ cur, st + ov, i == 0 ? 0 : ov, st });
                    cur += st;
                }
                const int32_t last_n = total_chunks - cur;
                out->push_back({ cur, last_n, ov, last_n });
                return true;
            }
        }
        /* Constrained fallback when total_chunks + ov < 2 * min_c (tiny win_cap). */
        if (total_chunks < 2 * min_c && min_c <= win_cap) {
            const int32_t extra_ov = 2 * min_c - total_chunks;
            if (extra_ov >= ov && extra_ov < min_c) {
                const int32_t st = total_chunks - min_c;
                out->push_back({ 0, min_c, 0, st });
                out->push_back({ st, min_c, extra_ov, min_c });
                return true;
            }
        }
        return false;
    };

    j.total_chunks = total_chunks;
    j.total_frames = (int32_t)(d.frames_per_chunk * total_chunks + d.frames_tail);
    j.req_steps = steps;
    std::string last_why;
    const int32_t min_cap = std::max<int32_t>(min_c, ov + 1);
    for (int32_t win_cap = max_c; win_cap >= min_cap; --win_cap) {
        std::vector<Job::Window> cand;
        if (!partition_for(win_cap, &cand)) continue;
        j.windows = std::move(cand);
        int32_t total_steps = 0;
        int64_t peak_rows = 0;
        bool ok = true;
        bool row_overflow = false;
        for (int32_t w = (int32_t)j.windows.size() - 1; w >= 0; --w) {
            std::string w_why;
            if (shape_window(j, r, w, steps, false, &w_why, &row_overflow) < 0) {
                ok = false;
                last_why = w_why;
                break;
            }
            total_steps += j.sched.steps;
            peak_rows = std::max(peak_rows, j.pack.rows > 0 ? j.pack.rows : j.rows);
        }
        if (ok) {
            /* Reverse loop ended on w == 0, so j is already shaped for window 0. */
            j.win = 0;
            VideoTicket& t = *r.ticket;
            if (j.split > 0) {
                int32_t sw = 0, sh = 0;
                video_small_size(d, r.width, r.height, r.upscale, &sw, &sh);
                t.small_width.store(sw, std::memory_order_release);
                t.small_height.store(sh, std::memory_order_release);
                t.refine.store(j.sched.steps - j.split, std::memory_order_release);
            }
            t.frames.store(j.total_frames, std::memory_order_release);
            t.steps.store(total_steps, std::memory_order_release);
            t.windows.store((int32_t)j.windows.size(), std::memory_order_release);
            t.rows.store(peak_rows, std::memory_order_release);
            return RAD_OK;
        }
        if (!row_overflow) return no(last_why);
    }
    return no(last_why.empty() ? "cannot partition rolling windows within pass capacity" : last_why);
}

/* The request's shape at `chunks` long: single window when chunks <= max_chunks, or rolling
 * windows when chunks <= max_long_chunks. Run at submit, and again for a request whose length
 * the model predicts once its VCOND pass has written the prediction. */
int VideoDriver::shape_job(Job& j, const VideoRequest& r, int32_t chunks, int32_t steps,
                           std::string* why) {
    const RadVideoGenDecl& d = decl_;
    j.req_steps = steps;
    if (chunks > d.max_chunks) return plan_windows(j, r, chunks, steps, why);
    j.windows = { { 0, chunks, 0, chunks } };
    j.win = 0;
    j.total_chunks = chunks;
    j.total_frames = (int32_t)(d.frames_per_chunk * chunks + d.frames_tail);
    return shape_window(j, r, 0, steps, true, why);
}

int VideoDriver::submit(std::unique_ptr<VideoRequest> r, std::string* why) {
    if (!r || !r->ticket) return RAD_E_INVAL;
    const RadVideoGenDecl& d = decl_;
    auto no = [&](const std::string& w) {
        if (why) *why = w;
        return RAD_E_INVAL;
    };
    const int64_t T = (int64_t)r->tokens.size();
    if (T < 1 || T > d.max_text)
        return no("the prompt is " + std::to_string(T) + " tokens; this model takes 1.." +
                  std::to_string(d.max_text));
    /* A reference picture is shown to the text encoder too: `media` places it in the prompt. */
    for (const VideoRefMedia& m : r->refs)
        if (m.kind == VideoRefMedia::IMAGE && !r->media)
            return no("'" + m.name + "' is a reference picture and the prompt does not show it");
    if (r->media) {
        int64_t n_patch = 0, n_seg = 0, n_rows = 0;
        for (const mm::Placed& p : r->media->items) {
            if (!p.item) return no("a prompt media entry is missing its item");
            if (p.tok < 0 || (int64_t)p.tok + (int64_t)p.item->expand.size() > T)
                return no("a reference's placeholder run is placed past the end of the prompt");
            n_patch += p.item->n_patch;
            n_seg += p.item->n_seg;
        }
        for (const mm::RopeLayout::Run& run : r->media->rope.runs) {
            if (run.n < 0 || run.tok < 0 || (int64_t)run.tok + run.n > T)
                return no("a reference's rotary run falls outside the prompt");
            n_rows += run.n;
        }
        if (n_patch > max_enc_)
            return no("the pictures are " + std::to_string(n_patch) + " patches; this model "
                      "encodes at most " + std::to_string(max_enc_) + " in one pass");
        if (n_seg > max_enc_ + 1)
            return no("the pictures have " + std::to_string(n_seg) + " encoder segments; this "
                      "model stages at most " + std::to_string(max_enc_ + 1));
        if (n_rows > d.max_text)
            return no("the prompt's media rows exceed the prompt staging limit");
    }
    const int64_t max_chunks = std::max(d.max_chunks, long_.max_long_chunks);
    if (r->chunks != 0 && (r->chunks < d.min_chunks || r->chunks > max_chunks))
        return no("the length must be " + std::to_string(d.min_chunks) + ".." +
                  std::to_string(max_chunks) + " chunks");
    const int64_t W = r->width, H = r->height;
    if (W % d.size_multiple || H % d.size_multiple || W < d.min_side || H < d.min_side ||
        W * H > d.max_area || std::max(W, H) > d.max_aspect * std::min(W, H))
        return no("the size " + std::to_string(W) + "x" + std::to_string(H) + " is not one this "
                  "model makes: sides multiples of " + std::to_string(d.size_multiple) + " from " +
                  std::to_string(d.min_side) + ", at most " + std::to_string(d.max_area) +
                  " pixels, the long side at most " + std::to_string(d.max_aspect) +
                  " times the short");
    const int32_t steps = r->steps > 0 ? r->steps : (int32_t)d.default_steps;
    const bool evals = d.sched_kind != 0;   /* form 0 counts grid points */
    const int32_t rung_steps = evals ? d.n_rungs : d.n_rungs + 1;
    if (d.n_rungs > 0 && steps != rung_steps)
        return no("num_inference_steps must be " + std::to_string(rung_steps) + ": this model "
                  "runs the schedule it was trained on, " + std::to_string(d.n_rungs) +
                  " evaluations");
    if (steps < (evals ? 1 : 2) || steps > d.max_steps)
        return no("num_inference_steps must be " + std::to_string(evals ? 1 : 2) + ".." +
                  std::to_string(d.max_steps) + (evals ? " (model evaluations)" :
                  " (sigma grid points, the last one 0)"));

    const bool unipc = d.sched_kind == RAD_VIDEO_SCHEDULE_UNIPC;
    if (r->sampler == -1) r->sampler = unipc ? RAD_SAMPLER_UNIPC : RAD_SAMPLER_EULER;
    if (r->sampler < 0 || r->sampler >= RAD_SAMPLER_COUNT || !(samplers_ & (1u << r->sampler)))
        return no("this model does not support the requested sampler");
    if (r->scheduler < 0 || r->scheduler >= VIDEO_SCHED_COUNT ||
        (r->scheduler != VIDEO_SCHED_NORMAL && !schedulers_))
        return no("this model does not support the requested scheduler");
    auto j = std::make_unique<Job>();
    if (d.audio_channels == 0 && r->shift_audio != 0.0)
        return no("this model has no soundtrack schedule");
    auto valid_shift = [](double v) {
        return v == 0.0 || (std::isfinite(v) && v > 0.0 && v <= 100.0);
    };
    if (!valid_shift(r->shift_video) || !valid_shift(r->shift_audio))
        return no("schedule shift must be 0 (model default) or finite in (0, 100]");
    /* Guidance: the request's terms over the model's defaults; a negative prompt only when a
     * scale asks for the unconditional branch. */
    bool named = r->has_neg;
    for (int i = 0; i < 8; ++i) {
        if (i >= 4 && d.audio_channels == 0 && !std::isnan(r->guidance[i]))
            return no("this model has no soundtrack guidance");
        if (d.guidance == RAD_VIDEO_GUIDANCE_CFG && i % 4 != 0 && !std::isnan(r->guidance[i]))
            return no("this model supports only classifier-free guidance");
        named = named || !std::isnan(r->guidance[i]);
        j->guidance[i] = (float)(std::isnan(r->guidance[i]) ? d.guidance_default[i] : r->guidance[i]);
        if (!(j->guidance[i] >= 0.0f) || !std::isfinite(j->guidance[i]))
            return no("guidance terms must be finite and not negative");
    }
    if (!d.guidance && named)
        return no("this model takes no guidance or negative prompt");
    j->n_neg = 0;
    if (d.guidance && (j->guidance[0] != 1.0f ||
                       (d.audio_channels > 0 && j->guidance[4] != 1.0f))) {
        const int64_t N = (int64_t)r->neg_tokens.size();
        if (N < 1 || N > d.max_text)
            return no("the negative prompt is " + std::to_string(N) + " tokens; this model takes "
                      "1.." + std::to_string(d.max_text));
        j->n_neg = (int32_t)N;
    }
    if (r->decoder < 0 || (r->decoder > 0 && (size_t)r->decoder >= decoder_area_.size()))
        return no("this model has no decoder " + std::to_string(r->decoder));
    if (r->decoder > 0 && W * H > decoder_area_[(size_t)r->decoder])
        return no("the " + decoder_names_[(size_t)r->decoder] + " decoder makes frames of " +
                  std::to_string(decoder_area_[(size_t)r->decoder]) + " pixels at most");
    j->auto_len = r->chunks == 0 && d.duration_out != RAD_NULL_HANDLE;
    const int32_t chunks = r->chunks == 0 ? (int32_t)d.default_chunks : r->chunks;
    if (shape_job(*j, *r, chunks, steps, why) < 0) return RAD_E_INVAL;

    VideoTicket& t = *r->ticket;
    t.width = r->width;
    t.height = r->height;
    t.sample_rate = d.sample_rate;
    t.channels = d.audio_channels;
    t.fps = (double)d.fps_num / (double)d.fps_den;
    t.in_tokens = T;
    t.t_submit_ns = (int64_t)rad_mono_ns();
    return enqueue(std::move(j), std::move(r), why);
}

/* ================================================================== staging */
/* The geometry a pass's ops read off the device (RAD_VGEOM_*) for a pass at geometry `g` of
 * `rows` step rows, with chunk `chunk`'s span when it is a decode's and both grids when the job
 * upscales. */
void VideoDriver::stage_geom(const Job& j, const RadVideoGeom& g0, int64_t rows, int32_t chunk,
                             const Pack* pack) {
    int32_t* g = hptr<int32_t>(R_GEOM);
    std::memset(g, 0, RAD_VGEOM_N * 4);
    g[RAD_VGEOM_LAT_FRAMES] = g0.lat_frames;
    g[RAD_VGEOM_LAT_H] = g0.lat_h;
    g[RAD_VGEOM_LAT_W] = g0.lat_w;
    g[RAD_VGEOM_N_TEXT] = g0.n_text;
    g[RAD_VGEOM_N_AUDIO] = g0.n_audio;
    g[RAD_VGEOM_CHUNK_LAT0] = (int32_t)(decl_.latents_per_chunk * chunk);
    g[RAD_VGEOM_CHUNK_FRAMES] = (int32_t)decl_.dec_latents;
    g[RAD_VGEOM_CHUNK_H] = g0.lat_h;
    g[RAD_VGEOM_CHUNK_W] = g0.lat_w;
    g[RAD_VGEOM_CHUNK_FIRST] = (j.win == 0 && chunk == 0) ? 1 : 0;
    g[RAD_VGEOM_CHUNK_LAST] =
        (j.win + 1 >= (int32_t)j.windows.size() && chunk == j.emit_chunks - 1) ? 1 : 0;
    g[RAD_VGEOM_PATCH_FRAMES] = (int32_t)decl_.dec_latents;
    g[RAD_VGEOM_PATCH_H] = (int32_t)(g0.lat_h / decl_.patch);
    g[RAD_VGEOM_PATCH_W] = (int32_t)(g0.lat_w / decl_.patch);
    if (j.split > 0) {
        const RadVideoGeom& a = j.geom_small;
        const RadVideoGeom& b = j.geom;
        const int32_t p = (int32_t)decl_.patch;
        const int32_t up[] = { a.lat_frames, a.lat_h, a.lat_w, b.lat_h, b.lat_w,
                               b.lat_frames, b.lat_h, b.lat_w,
                               a.lat_frames, a.lat_h / p, a.lat_w / p,
                               b.lat_frames, b.lat_h / p, b.lat_w / p };
        std::memcpy(g + RAD_VGEOM_UP_SRC, up, sizeof up);
    }
    g[RAD_VGEOM_AUDIO_VOL] = g0.n_audio;
    g[RAD_VGEOM_AUDIO_VOL + 1] = 1;
    g[RAD_VGEOM_AUDIO_VOL + 2] = 1;
    const int32_t ppf = (int32_t)((g0.lat_h / decl_.patch) * (g0.lat_w / decl_.patch));
    g[RAD_VGEOM_FIRST_CU] = 0;
    g[RAD_VGEOM_FIRST_CU + 1] = ppf;
    g[RAD_VGEOM_FIRST_CU + 2] = ppf * g0.lat_frames;
    reg_[R_GEOM].used = RAD_VGEOM_N * 4;
    const int64_t audio_rows =
        (decl_.audio_streams > 0 ? decl_.audio_streams : decl_.audio_channels) * (int64_t)g0.n_audio;
    const int64_t video_rows = rows - g0.n_text - audio_rows;
    *hptr<int32_t>(R_LANE) = j.lane;
    *hptr<int32_t>(R_FIRST) = j.step == 0;
    /* A step with references takes the plugin's segments and modulation groups; every other pass
     * the plain sequence's segments, which are its modulation groups as well. */
    const std::vector<int32_t> plain = { 0, g0.n_text, (int32_t)(g0.n_text + audio_rows),
                                         (int32_t)rows };
    const std::vector<int32_t>& seg = pack ? pack->seg : plain;
    const std::vector<int32_t>& mod = pack ? pack->mod : plain;
    std::memcpy(hptr<int32_t>(R_SEG), seg.data(), seg.size() * 4);
    std::memcpy(hptr<int32_t>(R_MOD), mod.data(), mod.size() * 4);
    reg_[R_SEG].used = (int64_t)seg.size() * 4;
    reg_[R_MOD].used = (int64_t)mod.size() * 4;
    int32_t* lat = hptr<int32_t>(R_LAT);
    lat[0] = 0;
    lat[1] = (int32_t)video_rows;
    lat[2] = 0;
    lat[3] = (int32_t)audio_rows;
    std::memcpy(hptr<float>(R_GUIDE), j.guidance, sizeof j.guidance);
    reg_[R_GUIDE].used = sizeof j.guidance;
    reg_[R_LANE].used = 4;
    reg_[R_FIRST].used = 4;
    reg_[R_LAT].used = 4 * 4;
}

void VideoDriver::base_batches(const Job& j, const RadVideoGeom& g, int64_t n_tok, int step) {
    for (size_t r = 0; r < ranks_.size(); ++r) {
        RadBatch& B = out_[r];
        RadVideoGenBatch& V = vout_[r].v;
        const int ri = (int)r;
        B = RadBatch{};
        B.step = step;
        B.phase = RAD_PHASE_PREFILL;
        B.n_tok = n_tok;
        B.n_seq = 1;
        B.max_q_len = (int32_t)n_tok;
        B.max_q_len_prefill = (int32_t)n_tok;
        B.token_ids = dptr<int32_t>(ri, R_TOK);
        B.positions = dptr<int32_t>(ri, R_POS);
        B.cu_seqlens = dptr<int32_t>(ri, R_CU);
        V = RadVideoGenBatch{};
        vout_[r].cont = RadVideoGenCont{};
        V.lane = j.lane;
        V.geom = g;
        V.geom_from = j.geom_small;
        V.geom_d = dptr<int32_t>(ri, R_GEOM);
        V.lane_d = dptr<int32_t>(ri, R_LANE);
        V.first_d = dptr<int32_t>(ri, R_FIRST);
        V.seg_cu = dptr<int32_t>(ri, R_SEG);
        V.mod_cu = dptr<int32_t>(ri, R_MOD);
        V.lat_cu = dptr<int32_t>(ri, R_LAT);
        V.n_steps = j.sched.steps;
        V.t_video = dptr<float>(ri, R_TV);
        V.t_audio = dptr<float>(ri, R_TA);
        V.step = j.step;
        V.sampler = j.req->sampler == RAD_SAMPLER_DPMPP_2M ? RAD_SAMPLER_RES_MULTISTEP
                                                           : j.req->sampler;
        V.sched = dptr<float>(ri, R_SCHED);
        V.pos = dptr<float>(ri, R_ROPE);
        V.seed = dptr<uint32_t>(ri, R_SEED);
        V.chunk = j.chunk;
        V.n_chunks = j.n_chunks;
        V.dec_rows = j.dec_rows;
        V.n_samples = j.n_samples;
        V.upscale = dptr<float>(ri, R_UP);
        V.ref_tab = j.ref_tab.empty() ? nullptr : j.ref_tab.data();
        V.guidance_h = j.guidance;
        V.guidance = dptr<float>(ri, R_GUIDE);
        V.has_image = j.win == 0 && !j.req->image.empty();
        V.decoder = j.req->decoder;
        B.vgen_b = &V;
    }
}

/* ================================================================== the passes */
const RadBatch* VideoDriver::pick_pass_locked(int step) {
    /* 1. The decodes of a denoised window: the soundtrack, then the chunks to emit in order. */
    for (auto& jp : jobs_) {
        Job& j = *jp;
        if (!j.admitted || j.failed || j.step < j.sched.steps) continue;
        if (decl_.audio_channels > 0 && !j.audio_done) return build_audio(j, step);
        if (j.chunk < j.emit_chunks) return build_chunk(j, step);
    }
    /* 2. The encodes of an admitted request's media, before its prompt (or before a later window
     * that carries last_frame or a sliced song guide). The VAE encoders write to shared persistent
     * slots (not per-lane), so a younger request with media waits until every older request with
     * media has finished denoising its final window. */
    bool enc_busy = false;
    for (auto& jp : jobs_) {
        Job& j = *jp;
        if (!j.admitted || j.failed) continue;
        const bool still_denoising =
            j.step < j.sched.steps || j.win + 1 < (int32_t)j.windows.size();
        if (!j.cond_done && j.enc_next < j.enc_pre) {
            if (!enc_busy) return build_encode(j, step);
        }
        if ((!j.enc_q.empty() || !j.req->refs.empty()) && still_denoising) enc_busy = true;
    }
    /* 3. A prompt (or tables-only re-conditioning for a continuation window), once pre-window
     * media encodes are done. */
    for (auto& jp : jobs_) {
        Job& j = *jp;
        if (j.admitted && !j.failed && !j.cond_done && j.enc_next >= j.enc_pre)
            return build_cond(j, step);
    }
    /* 4. The oldest lane's next step, or its upscale once its small steps are done, and after it
     * the keyframes again at the full size. */
    for (auto& jp : jobs_) {
        Job& j = *jp;
        if (!j.admitted || j.failed || !j.cond_done || j.step >= j.sched.steps) continue;
        if (small_now(j) && j.step == j.split) return build_upscale(j, step);
        if (!small_now(j) && j.enc_next < j.enc_q.size()) return build_encode(j, step);
        return build_step(j, step);
    }
    return nullptr;
}

const RadBatch* VideoDriver::build_cond(Job& j, int step) {
    clear_regions();
    /* The prompt, then the negative prompt when the request is guided against one, each its own
     * sequence from position 0. */
    const int64_t T = (int64_t)j.req->tokens.size(), N = j.n_neg;
    int32_t* tok = hptr<int32_t>(R_TOK);
    int32_t* pos = hptr<int32_t>(R_POS);
    std::memcpy(tok, j.req->tokens.data(), (size_t)T * 4);
    if (N > 0) std::memcpy(tok + T, j.req->neg_tokens.data(), (size_t)N * 4);
    /* A left-padded encoder's prompt ends at text_left_pad - 1. */
    const int64_t lp = decl_.text_left_pad;
    for (int64_t i = 0; i < T; ++i) pos[i] = (int32_t)(lp > 0 ? lp - T + i : i);
    for (int64_t i = 0; i < N; ++i) pos[T + i] = (int32_t)(lp > 0 ? lp - N + i : i);
    int32_t* cu = hptr<int32_t>(R_CU);
    cu[0] = 0;
    cu[1] = (int32_t)T;
    cu[2] = (int32_t)(T + N);
    /* The first frame as the reference's image processor hands it to the VAE: x / 255 * 2 - 1 in
     * f32, then bf16 (window 0 only; continuation windows start from the previous window's overlap). */
    const bool tables_only = j.prompt_done;
    const std::vector<uint8_t>& img = j.req->image;
    const bool stage_img = j.win == 0 && !tables_only && !img.empty();
    if (stage_img) {
        uint16_t* px = hptr<uint16_t>(R_IMG);
        for (size_t i = 0; i < img.size(); ++i)
            px[i] = rad_f32_to_bf16(2.0f * ((float)img[i] / 255.0f) - 1.0f);
        reg_[R_IMG].used = (int64_t)img.size() * 2;
    }
    if ((int64_t)j.sched.steps * 4 > reg_[R_TV].bytes) {
        fail_locked(j, RAD_E_STATE, "the schedule's " + std::to_string(j.sched.steps) +
                                        " steps are more than the timestep regions hold");
        return nullptr;
    }
    float* tv = hptr<float>(R_TV);
    float* ta = hptr<float>(R_TA);
    for (int32_t i = 0; i < j.sched.steps; ++i) {
        if (j.sched.unipc.empty()) {
            tv[i] = 1.0f - j.sched.sig_v[(size_t)i];
            ta[i] = 1.0f - j.sched.sig_a[(size_t)i];
        } else {
            tv[i] = static_cast<float>(j.sched.unipc[i].timestep);
            ta[i] = 0.0f;
        }
    }
    reg_[R_TOK].used = (T + N) * 4;
    reg_[R_POS].used = (T + N) * 4;
    reg_[R_CU].used = (N > 0 ? 3 : 2) * 4;
    reg_[R_TV].used = j.sched.steps * 4;
    reg_[R_TA].used = j.sched.steps * 4;
    const RadVideoGeom& g = small_now(j) ? j.geom_small : j.geom;
    stage_geom(j, g, small_now(j) ? j.rows_small : j.rows, 0);

    /* The prompt's pictures for the vision tower, and its M-RoPE in R_ROPE (skipped on
     * tables-only continuation VCOND passes, which reuse window 0's prompt rows). */
    StagedMedia sm;
    if (j.req->media && !tables_only) {
        const mm::PromptMedia& pm = *j.req->media;
        const int64_t TN = T + N;
        int32_t* rope = hptr<int32_t>(R_ROPE);
        for (int64_t i = 0; i < T; ++i) {
            int32_t p3[3] = { (int32_t)i, (int32_t)i, (int32_t)i };
            pm.rope.at(i, p3);
            rope[i] = p3[0];
            rope[TN + i] = p3[1];
            rope[2 * TN + i] = p3[2];
        }
        for (int64_t i = 0; i < N; ++i) {
            const int32_t p = pos[T + i];
            rope[T + i] = p;
            rope[TN + T + i] = p;
            rope[2 * TN + T + i] = p;
        }
        reg_[R_ROPE].used = 3 * TN * 4;
        sm = stage_media(pm, patch_dim_, hptr<uint16_t>(R_ENCPIX), hptr<int32_t>(R_ENCCRD),
                         hptr<int32_t>(R_ENCCU), hptr<int32_t>(R_MMROW));
        reg_[R_ENCPIX].used = sm.n_patch * patch_dim_ * 2;
        reg_[R_ENCCRD].used = 4 * sm.n_patch * 4;
        reg_[R_ENCCU].used = (sm.n_seg + 1) * 4;
        reg_[R_MMROW].used = sm.n_rows * 4;
        host_enc_seg_h_ = std::move(sm.seg_h);
        host_enc_seg_w_ = std::move(sm.seg_w);
    } else {
        host_enc_seg_h_.clear();
        host_enc_seg_w_.clear();
    }
    if (upload() < 0) return nullptr;
    base_batches(j, g, T + N, step);
    if (j.req->media && !tables_only)
        for (size_t r = 0; r < ranks_.size(); ++r) {
            RadBatch& B = out_[r];
            const int ri = (int)r;
            B.rope_pos = dptr<int32_t>(ri, R_ROPE);
            B.rope_mixed = 1;
            B.n_mm_rows = sm.n_rows;
            B.mm_rows = sm.n_rows ? dptr<int32_t>(ri, R_MMROW) : nullptr;
            B.enc = 0;
            B.enc_n_patch = sm.n_patch;
            B.enc_pixels = sm.n_patch ? dptr<uint16_t>(ri, R_ENCPIX) : nullptr;
            B.enc_coord = sm.n_patch ? dptr<int32_t>(ri, R_ENCCRD) : nullptr;
            B.enc_n_seg = sm.n_seg;
            B.enc_cu = sm.n_seg ? dptr<int32_t>(ri, R_ENCCU) : nullptr;
            B.enc_max_seg = sm.max_seg;
            B.enc_seg_h = sm.n_seg ? host_enc_seg_h_.data() : nullptr;
            B.enc_seg_w = sm.n_seg ? host_enc_seg_w_.data() : nullptr;
        }
    for (size_t r = 0; r < out_.size(); ++r) {
        RadBatch& B = out_[r];
        B.gen = RAD_GEN_PASS_VCOND;
        B.n_seq = N > 0 ? 2 : 1;
        B.max_q_len = B.max_q_len_prefill = (int32_t)std::max(T, N);
        vout_[r].v.n_neg = (int32_t)N;
        vout_[r].cont.cond_tables_only = tables_only ? 1 : 0;
        vout_[r].cont.cont_has_cond = j.win > 0 ? 1 : 0;
        if (stage_img) vout_[r].v.image = dptr<uint16_t>((int)r, R_IMG);
    }
    if (j.auto_len) rb_.assign(1, Readback{ decl_.duration_out, 4, duration_host_ });
    pass_.kind = RAD_GEN_PASS_VCOND;
    pass_.job = j.id;
    pass_.lora_slot = j.req->lora_slot;
    return &out_[0];
}

/* Evaluation i counted from the first on its size's grid: an upscale starts the history again. */
static int32_t grid_step(int32_t split, int32_t i) {
    return split > 0 && i >= split ? i - split : i;
}

/* Step i's timesteps, sigmas and res_multistep scalars (RadVideoGenBatch::sched). With
 * `to_clean` the next sigmas are 0, so the step lands on its clean estimate. res_multistep is
 * k-diffusion's at eta 0 (DPM-Solver++ 2M): with h = log(sigma / sigma_next) and
 * rs = log(sigma_prev / sigma) / h,
 *
 *   hb1 = (1 - r) (1 + 1 / (2 rs)),  hb2 = -(1 - r) / (2 rs),  order 2,
 *
 * and order 1 (Euler) on a step with no last estimate on its grid: the first, the first after an
 * upscale (i == split) and one to sigma 0. */
void VideoDriver::stage_sched(const Job& j, int32_t i, bool to_clean) {
    float* s = hptr<float>(R_SCHED);
    if (!j.sched.unipc.empty()) {
        const auto& step = j.sched.unipc[i];
        std::fill_n(s, 16, 0.0f);
        s[0] = static_cast<float>(step.timestep);
        s[1] = step.sigma;
        s[2] = j.sched.sig_v[i + 1];
        static_assert((int)RAD_VIDEO_UNIPC_COEFF_OFFSET + (int)rad_unipc::COUNT <= 16);
        step.coefficients(s + RAD_VIDEO_UNIPC_COEFF_OFFSET);
        reg_[R_SCHED].used = 16 * 4;
        return;
    }
    s[0] = 1.0f - j.sched.sig_v[(size_t)i];
    s[1] = j.sched.sig_v[(size_t)i];
    s[2] = to_clean ? 0.0f : j.sched.sig_v[(size_t)i + 1];
    s[3] = 1.0f - j.sched.sig_a[(size_t)i];
    s[4] = j.sched.sig_a[(size_t)i];
    s[5] = to_clean ? 0.0f : j.sched.sig_a[(size_t)i + 1];
    /* A stream's five: sigma, r, hb1, hb2, order. */
    auto coeffs = [&](const std::vector<float>& sig, float* out) {
        const float sg = sig[(size_t)i];
        const float sgn = to_clean ? 0.0f : sig[(size_t)i + 1];
        const float r = sg > 0.0f ? sgn / sg : 0.0f;
        float hb1 = 1.0f - r, hb2 = 0.0f, order = 1.0f;
        const bool two = sgn > 0.0f && i > 0 && !(j.split > 0 && i == j.split) &&
                         sg > sgn && sig[(size_t)i - 1] > sg;
        if (two) {
            const float h = std::log(sg / sgn);
            const float h_last = std::log(sig[(size_t)i - 1] / sg);
            const float rs = h_last / h;
            hb1 = (1.0f - r) * (1.0f + 1.0f / (2.0f * rs));
            hb2 = -(1.0f - r) / (2.0f * rs);
            order = 2.0f;
        }
        out[0] = sg;
        out[1] = r;
        out[2] = hb1;
        out[3] = hb2;
        out[4] = order;
    };
    coeffs(j.sched.sig_v, s + 6);
    coeffs(j.sched.sig_a, s + 11);
    if (j.req->sampler == RAD_SAMPLER_LCM) {
        s[6] = s[2];
        s[11] = s[5];
        s[2] = s[5] = 0.0f;
    } else if (j.req->sampler == RAD_SAMPLER_ER_SDE) {
        const int32_t k = grid_step(j.split, i);
        s[6] = k > 0 ? j.sched.sig_v[(size_t)i - 1] : 0.0f;
        s[7] = k > 1 ? j.sched.sig_v[(size_t)i - 2] : 0.0f;
        s[8] = k > 0 ? j.sched.sig_a[(size_t)i - 1] : 0.0f;
        s[9] = k > 1 ? j.sched.sig_a[(size_t)i - 2] : 0.0f;
        s[10] = 1.0f;
    }
    reg_[R_SCHED].used = 16 * 4;
}

/* The video's noise seed is the request's advanced deterministically per rolling window; the
 * soundtrack's is the same with its top bit flipped, so the two streams never coincide. */
void VideoDriver::stage_seed(const Job& j) {
    uint32_t* sd = hptr<uint32_t>(R_SEED);
    const uint64_t seed = j.req->seed + (uint64_t)j.win;
    sd[0] = (uint32_t)seed;
    sd[1] = (uint32_t)(seed >> 32);
    sd[2] = (uint32_t)seed;
    sd[3] = (uint32_t)(seed >> 32) ^ 0x80000000u;
    reg_[R_SEED].used = 4 * 4;
}

/* After stage_seed: the noise of a step that draws its own (lcm, er_sde), keyed by the window's seed
 * and the step through SplitMix64 so that it is none of the request's other streams, and
 * flow_sampler's integers. */
void VideoDriver::stage_step_noise(const Job& j) {
    uint32_t* w = hptr<uint32_t>(R_SEED);
    for (int s = 0; s < 2; ++s) {
        const uint64_t seed = (uint64_t)w[2 * s] | ((uint64_t)w[2 * s + 1] << 32);
        uint64_t z = seed + 0x9E3779B97F4A7C15ull * (uint64_t)(j.step + 1);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        z ^= z >> 31;
        w[4 + 2 * s] = (uint32_t)z;
        w[5 + 2 * s] = (uint32_t)(z >> 32);
    }
    int32_t* e = hptr<int32_t>(R_SEED) + 8;
    e[0] = -1;
    e[1] = 0;
    e[2] = RAD_GEN_SAMPLER_ER_SDE;
    e[3] = grid_step(j.split, j.step);
    reg_[R_SEED].used = 12 * 4;
}

const RadBatch* VideoDriver::build_step(Job& j, int step) {
    clear_regions();
    const bool small = small_now(j);
    const RadVideoGeom& g = small ? j.geom_small : j.geom;
    /* With references the step is the plugin's packed sequence at this size. */
    const Pack* pack = small ? &j.pack_small : &j.pack;
    if (pack->rows == 0) pack = nullptr;
    const int64_t plain = small ? j.rows_small : j.rows, rows = pack ? pack->rows : plain;
    const std::vector<float>& pos = pack ? pack->pos : small ? j.pos_small : j.pos;
    stage_sched(j, j.step, small && j.step == j.split - 1);
    std::memcpy(hptr<float>(R_ROPE), pos.data(), pos.size() * 4);
    reg_[R_ROPE].used = (int64_t)pos.size() * 4;
    stage_seed(j);
    stage_step_noise(j);
    /* The packed sequence is one attention document. */
    int32_t* cu = hptr<int32_t>(R_CU);
    cu[0] = 0;
    cu[1] = (int32_t)rows;
    reg_[R_CU].used = 2 * 4;
    stage_geom(j, g, plain, 0, pack);
    /* Final step of a continuation window: stage raised-cosine blend weights for the overlap. */
    int32_t blend_v = 0, blend_a = 0, blend_a_step = 0, blend_a_tot = 0;
    if (j.win > 0 && j.step == j.sched.steps - 1 && !small) {
        blend_v = j.prev_ov_lat;
        if (decl_.audio_channels > 0 && j.prev_ov_aud > 0) {
            blend_a_tot = j.prev_ov_aud;
            blend_a = std::min<int32_t>(blend_a_tot, 16);
            blend_a_step = blend_a_tot / blend_a;
        }
        const int64_t nw = 2 + 2 * (int64_t)blend_v + 2 * (int64_t)blend_a;
        if (nw <= kContWeightsCap) {
            float* cw = hptr<float>(R_CONTW);
            cw[0] = 0.0f;
            cw[1] = 2.0f;
            for (int32_t f = 0; f < blend_v; ++f) {
                const double u = blend_v > 1 ? (double)f / (double)(blend_v - 1) : 0.5;
                const float w = (float)(0.5 * (1.0 - std::cos(kPi * u)));
                cw[2 + 2 * f] = w;
                cw[3 + 2 * f] = 1.0f - w;
            }
            for (int32_t s = 0; s < blend_a; ++s) {
                const double u = blend_a > 1 ? (double)s / (double)(blend_a - 1) : 0.5;
                const float w = (float)(0.5 * (1.0 - std::cos(kPi * u)));
                cw[2 + 2 * blend_v + 2 * s] = w;
                cw[3 + 2 * blend_v + 2 * s] = 1.0f - w;
            }
            reg_[R_CONTW].used = nw * 4;
        } else {
            blend_v = blend_a = blend_a_step = blend_a_tot = 0;
        }
    }
    if (upload() < 0) return nullptr;
    base_batches(j, g, rows, step);
    const int32_t ppf = (j.geom.lat_h / (int32_t)decl_.patch) *
                        (j.geom.lat_w / (int32_t)decl_.patch);
    for (size_t r = 0; r < out_.size(); ++r) {
        out_[r].gen = RAD_GEN_PASS_VSTEP;
        vout_[r].v.step_seed = dptr<uint32_t>((int)r, R_SEED) + 4;
        vout_[r].v.er_sde = dptr<int32_t>((int)r, R_SEED) + 8;
        RadVideoGenCont& C = vout_[r].cont;
        C.cont_has_cond = j.win > 0 ? 1 : 0;
        if (j.step == 0 && j.need_cont_copy) {
            C.cont_src_v = (int32_t)(decl_.latents_per_chunk * j.prev_step_chunks) * ppf;
            C.cont_copy_v = j.prev_ov_lat * ppf;
            C.cont_src_a = j.prev_n_audio - j.prev_ov_aud;
            C.cont_copy_a = j.prev_ov_aud;
            C.cont_prev_audio = j.prev_n_audio;
        }
        if (blend_v > 0 || blend_a > 0) {
            C.cont_blend_v = blend_v;
            C.cont_blend_a = blend_a;
            C.cont_blend_a_step = blend_a_step;
            C.cont_blend_a_total = blend_a_tot;
            C.cont_weights = dptr<float>((int)r, R_CONTW);
        }
    }
    pass_.kind = RAD_GEN_PASS_VSTEP;
    pass_.job = j.id;
    pass_.lora_slot = j.req->lora_slot;
    return &out_[0];
}

/* The small latent to the full size, both latents re-noised to the first full-size step's
 * sigmas. */
const RadBatch* VideoDriver::build_upscale(Job& j, int step) {
    clear_regions();
    stage_sched(j, j.split, false);
    stage_seed(j);
    *hptr<float>(R_UP) = j.factor;
    reg_[R_UP].used = 4;
    stage_geom(j, j.geom, j.rows, 0);
    if (upload() < 0) return nullptr;
    base_batches(j, j.geom, 0, step);
    for (auto& B : out_) B.gen = RAD_GEN_PASS_VUPSCALE;
    pass_.kind = RAD_GEN_PASS_VUPSCALE;
    pass_.job = j.id;
    return &out_[0];
}

const RadBatch* VideoDriver::build_audio(Job& j, int step) {
    clear_regions();
    stage_geom(j, j.geom, j.rows, 0);
    if (upload() < 0) return nullptr;
    base_batches(j, j.geom, 0, step);
    for (auto& B : out_) B.gen = RAD_GEN_PASS_ADECODE;
    rb_.assign(1, Readback{ decl_.audio_out, j.n_samples * decl_.audio_channels * 4, audio_host_ });
    pass_.kind = RAD_GEN_PASS_ADECODE;
    pass_.job = j.id;
    return &out_[0];
}

const RadBatch* VideoDriver::build_chunk(Job& j, int step) {
    clear_regions();
    stage_geom(j, j.geom, j.rows, j.chunk);
    stage_seed(j);   /* a decoder that denoises draws from the request's seed */
    if (upload() < 0) return nullptr;
    base_batches(j, j.geom, j.dec_rows, step);
    const bool boundary = decl_.frames_tail < 0
        ? (j.win == 0 && j.chunk == 0)
        : (j.win + 1 >= (int32_t)j.windows.size() && j.chunk == j.emit_chunks - 1);
    const int32_t n = (int32_t)(decl_.frames_per_chunk + (boundary ? decl_.frames_tail : 0));
    for (size_t r = 0; r < out_.size(); ++r) {
        out_[r].gen = RAD_GEN_PASS_VDECODE;
        vout_[r].v.n_frames_out = n;
    }
    const int64_t bytes = (int64_t)n * j.req->height * j.req->width * 3;
    rb_.assign(1, Readback{ decl_.frames_out, bytes, frames_host_ });
    pass_.kind = RAD_GEN_PASS_VDECODE;
    pass_.job = j.id;
    pass_.n_frames = n;
    return &out_[0];
}

/* The job's next media through its encoder: its frames padded to whole clips by repeating the
 * last, or its samples padded with zeros to the hop, as the plugin's geometry says. */
const RadBatch* VideoDriver::build_encode(Job& j, int step) {
    clear_regions();
    const Job::EncItem& it = j.enc_q[j.enc_next];
    const VideoRefMedia& m = j.req->refs[(size_t)it.ref];
    const bool audio = it.kind == RAD_ENC_VAUDIO || it.kind == RAD_ENC_AUDIO ||
                       it.kind == RAD_ENC_GUIDE;
    /* A keyframe at an upscale's small size is the media's second picture. */
    const std::vector<float>& pix = it.small ? m.small_pixels : m.enc_pixels;
    const int32_t eh = it.small ? m.small_h : m.enc_h, ew = it.small ? m.small_w : m.enc_w;
    const bool sliced_guide =
        it.kind == RAD_ENC_GUIDE && j.windows.size() > 1 && j.win_guide_n > 0;
    const int64_t a_n = sliced_guide ? j.win_guide_n : m.enc_n;
    const int32_t a_ch = sliced_guide ? j.win_guide_ch : m.enc_channels;
    const float* a_src = sliced_guide ? j.win_guide_samples.data() : m.enc_samples.data();
    int32_t* gd = hptr<int32_t>(R_ENCG);
    const int64_t in[4] = { audio ? a_n : m.enc_frames, audio ? 0 : eh, audio ? 0 : ew,
                            audio ? a_ch : 3 };
    const int64_t ng = enc_geom_(audio ? RAD_GEN_PASS_AENCODE : RAD_GEN_PASS_VENCODE, in, gd,
                                 kEncGeomCap);
    if (ng <= 0 || ng > kEncGeomCap) {
        fail_locked(j, RAD_E_STATE, "'" + m.name + "' returned invalid encoder geometry");
        return nullptr;
    }
    int64_t stage_frames = 0, stage_samples = 0;
    if (audio) {
        const int64_t n = a_n, ch = a_ch;
        stage_samples = gd[0];
        if (ch < 1 || stage_samples < n || stage_samples > reg_[R_ENCSM].bytes / (ch * 4)) {
            fail_locked(j, RAD_E_STATE, "'" + m.name + "' does not fit an encode pass");
            return nullptr;
        }
        float* sm = hptr<float>(R_ENCSM);
        std::memset(sm, 0, (size_t)(stage_samples * ch) * 4);
        for (int64_t c = 0; c < ch; ++c)
            std::memcpy(sm + c * stage_samples, a_src + c * n, (size_t)n * 4);
        reg_[R_ENCSM].used = stage_samples * ch * 4;
    } else {
        const int64_t nf = m.enc_frames, area = (int64_t)eh * ew * 3;
        stage_frames = ng > 23 ? gd[23] : 0;
        if (nf < 1 || area < 1 || stage_frames < nf ||
            stage_frames > reg_[R_ENCPX].bytes / (area * 4)) {
            fail_locked(j, RAD_E_STATE, "'" + m.name + "' does not fit an encode pass");
            return nullptr;
        }
        float* px = hptr<float>(R_ENCPX);
        std::memcpy(px, pix.data(), (size_t)(nf * area) * 4);
        for (int64_t f = nf; f < stage_frames; ++f)
            std::memcpy(px + f * area, px + (nf - 1) * area, (size_t)area * 4);
        reg_[R_ENCPX].used = stage_frames * area * 4;
    }
    /* V.enc_geom_d points directly to pinned host memory (hptr(R_ENCG)), so R_ENCG needs no H2D copy. */
    stage_seed(j);   /* the condition noise draws from the request's seed */
    stage_geom(j, j.geom, j.rows, 0);
    if (upload() < 0) return nullptr;
    base_batches(j, j.geom, 0, step);
    for (size_t r = 0; r < ranks_.size(); ++r) {
        const int ri = (int)r;
        RadVideoGenBatch& V = vout_[(size_t)r].v;
        /* The encoder mixes device kernels with host-only k=1 convolutions and snake
         * activations. Those host ops dereference their raw geometry operand directly;
         * a rank's VRAM copy segfaults on discrete GPUs. The pinned staging table is
         * readable by both execution sites and lives until this pass has completed. */
        V.enc_geom_d = hptr<int32_t>(R_ENCG);
        V.enc_kind = it.kind;
        V.enc_slot = it.slot;
        if (audio) {
            V.enc_samples = dptr<float>(ri, R_ENCSM);
            V.enc_n_samples = stage_samples;
            V.enc_channels = a_ch;
        } else {
            V.enc_pixels = dptr<float>(ri, R_ENCPX);
            V.enc_frames = (int32_t)stage_frames;
            V.enc_height = eh;
            V.enc_width = ew;
        }
    }
    const int32_t kind = audio ? RAD_GEN_PASS_AENCODE : RAD_GEN_PASS_VENCODE;
    for (auto& B : out_) B.gen = kind;
    pass_.kind = kind;
    pass_.job = j.id;
    return &out_[0];
}

int VideoDriver::advance_window_locked(Job& j) {
    const int32_t next_win = j.win + 1;
    const int32_t ov_c = j.windows[(size_t)next_win].overlap_chunks;
    j.prev_n_audio = j.geom.n_audio;
    j.prev_step_chunks = j.emit_chunks;
    j.prev_ov_lat = (int32_t)(decl_.latents_per_chunk * ov_c + decl_.latents_tail);
    const int64_t step_f = (int64_t)j.emit_chunks * decl_.frames_per_chunk;
    j.prev_ov_aud = decl_.audio_channels > 0
        ? std::max<int32_t>(0, j.geom.n_audio - audio_latents_of(decl_, step_f)) : 0;
    j.win = next_win;
    j.step = 0;
    j.upscaled = false;
    j.audio_done = false;
    j.chunk = 0;
    j.cond_done = false;
    j.enc_next = 0;
    j.need_cont_copy = true;
    std::string why;
    if (shape_window(j, *j.req, next_win, j.req_steps, false, &why) < 0) {
        fail_locked(j, RAD_E_STATE, why);
        return RAD_E_STATE;
    }
    return RAD_OK;
}

void VideoDriver::finish_pass_locked(int64_t now) {
    Job* j = job_locked(pass_.job);
    switch (j ? pass_.kind : 0) {
    case RAD_GEN_PASS_VCOND:
        j->cond_done = true;
        if (!j->prompt_done) {
            j->prompt_done = true;
            j->req->ticket->t_cond_ns = now;
        }
        if (j->auto_len) {
            j->auto_len = false;
            std::string note, why;
            int32_t n = predicted_chunks((double)duration_host_[0], &note);
            /* Shaped as at submit, which passed at default_chunks; a longer video than a pass
             * can carry is shortened until it fits. */
            const int32_t steps = j->req->steps > 0 ? j->req->steps : (int32_t)decl_.default_steps;
            const int32_t at_submit = j->n_chunks;
            while (n > at_submit && shape_job(*j, *j->req, n, steps, &why) < 0) --n;
            if (n <= at_submit && shape_job(*j, *j->req, n, steps, &why) < 0) {
                fail_locked(*j, RAD_E_INVAL, why);
                break;
            }
            RAD_INFO("video: the model gives the prompt %d frames (%.2f s)%s", j->geom.frames,
                     (double)j->geom.frames * decl_.fps_den / decl_.fps_num, note.c_str());
            VideoEvent e;
            e.kind = VideoEvent::LENGTH;
            e.n = j->geom.frames;
            j->req->ticket->push(std::move(e));
        }
        break;
    case RAD_GEN_PASS_VENCODE:
    case RAD_GEN_PASS_AENCODE:
        ++j->enc_next;
        break;
    case RAD_GEN_PASS_VSTEP: {
        j->need_cont_copy = false;
        ++j->step;
        ++j->steps_done_total;
        VideoEvent e;
        e.kind = VideoEvent::STEP;
        e.steps_done = j->steps_done_total;
        j->req->ticket->push(std::move(e));
        if (j->win == 0 && j->split > 0 && j->step == j->split)
            j->req->ticket->t_small_ns = now;
        if (j->win + 1 == (int32_t)j->windows.size() && j->step >= j->sched.steps)
            j->req->ticket->t_denoised_ns = now;
        break;
    }
    case RAD_GEN_PASS_VUPSCALE:
        j->upscaled = true;
        if (j->win == 0) j->req->ticket->t_upscaled_ns = now;
        break;
    case RAD_GEN_PASS_ADECODE: {
        const int64_t ch = decl_.audio_channels;
        const int64_t hop = decl_.audio_rate > 0 ? (decl_.sample_rate / decl_.audio_rate) : 0;
        const bool multi = j->windows.size() > 1;
        const bool last_win = j->win + 1 >= (int32_t)j->windows.size();
        if (!multi) {
            VideoEvent e;
            e.kind = VideoEvent::AUDIO;
            /* Trim decoded audio to the exact video duration (round(frames / fps * sample_rate),
             * ties to even) so an audio latent rounding up past the final video frame does not
             * append an audible edge overhang/click after the video ends. */
            int64_t emit_samples = j->n_samples;
            const int64_t q = exact_audio_samples(decl_, j->geom.frames);
            if (q > 0 && q < emit_samples) emit_samples = q;
            e.samples.assign(audio_host_, audio_host_ + emit_samples * ch);
            j->req->ticket->push(std::move(e));
            j->audio_done = true;
            break;
        }
        /* Multi-window audio: crossfade the previous window's held overlap tail into the start of
         * this window's decoded PCM over the middle half of the overlap (away from both BigVGAN
         * edges), emit up to the next window's audio-latent boundary, and hold the new tail. */
        std::vector<float> cur(audio_host_, audio_host_ + j->n_samples * ch);
        if (!j->audio_tail.empty()) {
            const int64_t tail_frames = (int64_t)j->audio_tail.size() / ch;
            const int64_t ov_frames = std::min(tail_frames, j->n_samples);
            const int64_t q1 = ov_frames / 4;
            const int64_t q3 = ov_frames - q1;
            for (int64_t i = 0; i < q1; ++i)
                for (int64_t c = 0; c < ch; ++c)
                    cur[(size_t)(i * ch + c)] = j->audio_tail[(size_t)(i * ch + c)];
            const double span = (double)std::max<int64_t>(1, q3 - q1);
            for (int64_t i = q1; i < q3; ++i) {
                const double u = (double)(i - q1) / span;
                const float a = (float)(0.5 * (1.0 - std::cos(kPi * u)));
                const float oma = 1.0f - a;
                for (int64_t c = 0; c < ch; ++c) {
                    const size_t idx = (size_t)(i * ch + c);
                    cur[idx] = oma * j->audio_tail[idx] + a * cur[idx];
                }
            }
            j->audio_tail.clear();
        }
        int64_t emit_samples = j->n_samples;
        if (!last_win) {
            const int64_t step_f = (int64_t)j->emit_chunks * decl_.frames_per_chunk;
            const int64_t a_off = audio_latents_of(decl_, step_f);
            emit_samples = std::min<int64_t>(j->n_samples, a_off * hop);
            if (emit_samples < j->n_samples)
                j->audio_tail.assign(cur.begin() + (size_t)(emit_samples * ch), cur.end());
        } else {
            const int64_t total_exact = exact_audio_samples(decl_, j->total_frames);
            if (total_exact > 0) {
                const int64_t want = std::max<int64_t>(0, total_exact - j->samples_out);
                if (want < emit_samples) emit_samples = want;
            }
        }
        if (emit_samples > 0) {
            VideoEvent e;
            e.kind = VideoEvent::AUDIO;
            e.samples.assign(cur.begin(), cur.begin() + (size_t)(emit_samples * ch));
            j->req->ticket->push(std::move(e));
            j->samples_out += emit_samples;
        }
        j->audio_done = true;
        break;
    }
    case RAD_GEN_PASS_VDECODE: {
        VideoEvent e;
        e.kind = VideoEvent::FRAMES;
        e.first = j->frames_out;
        e.n = pass_.n_frames;
        const size_t bytes = (size_t)pass_.n_frames * j->req->height * j->req->width * 3;
        e.rgb.assign(frames_host_, frames_host_ + bytes);
        j->req->ticket->push(std::move(e));
        j->frames_out += pass_.n_frames;
        if (++j->chunk == j->emit_chunks) {
            if (j->win + 1 < (int32_t)j->windows.size()) {
                advance_window_locked(*j);
            } else {
                j->finished = true;
                j->req->ticket->t_done_ns = now;
                j->req->ticket->finish(RAD_OK);
            }
        }
        break;
    }
    default:
        break;
    }
}

}  /* namespace gen */
}  /* namespace rad */
