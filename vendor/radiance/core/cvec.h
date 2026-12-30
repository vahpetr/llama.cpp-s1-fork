/* cvec.h -- control vectors: one GGUF direction per layer, projected out of the residual stream.
 *
 * The format is llama.cpp's `controlvector` GGUF: `direction.<l>` tensors of f32, n_embd wide. The
 * operation is llama.cpp's `--cvec-mode project`
 *
 *     h <- h - s_l (h . v_l) v_l          v_l = d_l / |d_l|,  s_l = |d_l| * package scale
 *
 * applied by an architecture plugin that declares RadArchProbe::control_vector_ok (qwen4exp_fp8
 * issues `hc_project` on every stream of its gated residual). The layer range and scale come from
 * the package's JSON beside the file; without one, every direction the file carries steers at
 * scale 1.
 *
 * The vectors shipped in data/vectors/ are refusal-direction projections — Qwen3.8-Flash-Next's,
 * Qwen4-35B-A3B's and Inkling-2-Mini's, each named and keyed by its model's fingerprint — that
 * make the models decline far fewer requests. They are loaded only with --control-vector, and
 * each request can name its own choice.
 *
 * With --control-vector-slots N the deployment holds N directions tables on each card instead of
 * one, filled and replaced while it serves (CvecSlots below), and a request names the slot it
 * wants. Without the flag nothing here but the loader runs.
 *
 * A file is refused unless
 *
 *   - `general.architecture` is `controlvector`,
 *   - `controlvector.model_hint`, when present, is this model's architecture id,
 *   - every tensor is `direction.<l>`, F32, one dimension, exactly the model's `n_embd`, and
 *     1 <= l < the model's layer count (an upload's `<l>` written in plain decimal),
 *   - every direction has a finite, nonzero length,
 *   - the layer range lies inside the model and every layer in it has a direction.
 */
#pragma once
#include "rad_internal.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace rad {

/* The largest vector file an admin upload may be, and the largest strength an upload or a re-tune
 * may state (a file the deployment found at startup keeps its own). The published vector is under
 * half a MiB; a strength past a handful destroys the model. */
inline constexpr int64_t kCvecUploadMaxBytes = 8ll << 20;
inline constexpr float   kCvecMaxStrength    = 16.0f;
inline constexpr int     kCvecMaxSlots       = 64;
/* The slot a request that says `true`, the runtime default and --control-vector-variant use. */
inline constexpr const char* kCvecDefaultSlot = "default";
/* How long a request waits for the slot it names to finish being written. */
inline constexpr std::chrono::milliseconds kCvecBusyWait{2000};

/* How a control vector modifies each residual stream:
 *   Project: h <- h - s_l (h . v_l) v_l   (directional ablation; strength > 0)
 *   Add:     h <- h + s_l v_l             (additive steering; strength != 0, sign steers toward/away)
 *   Cast:    sequence-latched CAST v3 conditional activation steering and/or per-token gates */
enum class CvecMode : uint8_t { Project = 0, Add = 1, Cast = 2 };

inline constexpr int64_t kControlVectorMaxRank = RAD_CONTROL_VECTOR_MAX_RANK;
inline constexpr int64_t kCastMaxSlots         = 256;
inline constexpr int64_t kMaxTokenGates        = RAD_CONTROL_VECTOR_MAX_TOKEN_GATES;

/* Sampler logit-bias exit for </think>. Operates on sampler logits while
 * `in_think && t_think >= min_think_tokens`, never mutating hidden states,
 * KV cache, or non-finite grammar masks. */
struct CastThinkExitConfig {
    bool    enabled               = false;
    int32_t think_close_token     = -1;     /* < 0 => use request's reasoning.close */
    int32_t min_think_tokens      = 2048;
    int32_t pid_gate_index        = -1;     /* optional PID gate index, -1 disables PID trigger */
    float   pid_threshold         = 0.15f;
    float   pid_full              = 1.0f;
    int32_t max_think_tokens      = 0;      /* optional absolute ceiling (0 = disabled) */
    int32_t reserve_output_tokens = 0;      /* optional reserve relative to request max_tokens */
    int32_t ramp_tokens           = 256;    /* linear ramp width (>= 1) */
    float   bias_start            = 2.0f;
    float   bias_max              = 15.0f;

    void sanitize() {
        if (min_think_tokens < 0) min_think_tokens = 0;
        if (pid_gate_index < -1 || pid_gate_index >= (int32_t) kMaxTokenGates) pid_gate_index = -1;
        if (!std::isfinite(pid_threshold) || pid_threshold < 0.0f) pid_threshold = 0.0f;
        if (!std::isfinite(pid_full) || pid_full <= pid_threshold) pid_full = pid_threshold + 1.0f;
        if (max_think_tokens < 0) max_think_tokens = 0;
        if (reserve_output_tokens < 0) reserve_output_tokens = 0;
        if (ramp_tokens < 1) ramp_tokens = 1;
        if (!std::isfinite(bias_start) || bias_start < 0.0f) bias_start = 0.0f;
        if (!std::isfinite(bias_max) || bias_max < bias_start) bias_max = bias_start;
    }
};

inline constexpr float kCastThinkExitHardCloseBias = 10000.0f;

inline float cast_think_exit_boost(const CastThinkExitConfig& cfg, bool in_think, int64_t t_think,
                                   float pid_u, float pid_u_max = 1.0f,
                                   int64_t t_generated = -1, int64_t req_max_tokens = 0) {
    if (!cfg.enabled || !in_think || cfg.bias_max <= 0.0f) return 0.0f;
    const int64_t gen = (t_generated >= 0) ? t_generated : t_think;
    const int64_t eff_reserve =
        (cfg.reserve_output_tokens > 0 && req_max_tokens > 1)
            ? std::min<int64_t>((int64_t) cfg.reserve_output_tokens,
                                std::max<int64_t>(1, req_max_tokens / 2))
            : 0;
    /* Hard-close fallback: once remaining output budget hits eff_reserve while still
     * inside <think>, force an overwhelming close-token bias so hard loops cannot exhaust
     * req_max_tokens with an empty final answer (still respects -inf grammar masks). */
    if (eff_reserve > 0 && gen >= req_max_tokens - eff_reserve) {
        return std::max(cfg.bias_max, kCastThinkExitHardCloseBias);
    }
    if (t_think < (int64_t) cfg.min_think_tokens) return 0.0f;
    bool triggered = false;
    float progress = 0.0f;
    const float ramp_denom = (float) std::max<int32_t>(1, cfg.ramp_tokens);
    if (cfg.pid_gate_index >= 0 && std::isfinite(pid_u) && pid_u >= cfg.pid_threshold) {
        triggered = true;
        const float hi = (cfg.pid_full > cfg.pid_threshold)
                             ? cfg.pid_full
                             : std::max(pid_u_max, cfg.pid_threshold + 1.0f);
        const float denom = std::max(1e-6f, hi - cfg.pid_threshold);
        const float p_pid = std::clamp((pid_u - cfg.pid_threshold) / denom, 0.0f, 1.0f);
        if (p_pid > progress) progress = p_pid;
    }
    if (cfg.max_think_tokens > 0 && t_think >= (int64_t) cfg.max_think_tokens) {
        triggered = true;
        const float p_tok =
            std::clamp((float) (t_think - (int64_t) cfg.max_think_tokens) / ramp_denom, 0.0f, 1.0f);
        if (p_tok > progress) progress = p_tok;
    }
    if (eff_reserve > 0) {
        const int64_t rstart = std::max<int64_t>(
            0, req_max_tokens - eff_reserve - (int64_t) std::max<int32_t>(1, cfg.ramp_tokens));
        if (gen >= rstart) {
            triggered = true;
            const float p_res = std::clamp((float) (gen - rstart) / ramp_denom, 0.0f, 1.0f);
            if (p_res > progress) progress = p_res;
        }
    }
    if (!triggered) return 0.0f;
    return cfg.bias_start + progress * (cfg.bias_max - cfg.bias_start);
}

inline bool cast_think_exit_apply_logit(float* row_logits, int64_t n_vocab_local,
                                        int64_t vocab_off, int32_t think_close_tok, float boost) {
    if (!row_logits || boost <= 0.0f || !std::isfinite(boost) || n_vocab_local <= 0) return false;
    if ((int64_t) think_close_tok < vocab_off ||
        (int64_t) think_close_tok >= vocab_off + n_vocab_local)
        return false;
    const int64_t loc = (int64_t) think_close_tok - vocab_off;
    if (!std::isfinite(row_logits[loc])) return false;
    row_logits[loc] += boost;
    return true;
}

const char* control_vector_mode_name(CvecMode m);
bool        control_vector_mode_parse(const std::string& s, CvecMode* out);

/* A caller's own layer range, strength and mode, each in place of the package JSON's where given. */
struct CvecTune {
    std::optional<int>      first, last;
    std::optional<float>    strength;
    std::optional<CvecMode> mode;
    bool empty() const { return !first && !last && !strength && !mode; }
};

/* What a loaded vector keeps on the host, before it is uploaded per rank. `dir` is
 * [n_layers * n_embd] f32, unit rows, row 0 unused (the format has no direction for layer 0);
 * `scales[l]` is |d_l| * user scale, or 0 where the layer is outside the loaded range. */
class Program;

struct ControlVector {
    std::vector<float> dir;
    std::vector<float> scales;
    std::vector<float> norms;         /* |d_l| for every direction carried, 0 where none */
    int64_t n_embd = 0;
    int64_t n_layers = 0;
    int64_t n_dirs = 0;               /* directions the file carried (47 for the published one) */
    int64_t rank = 1;                 /* direction rows per layer */
    int64_t per_stream = 0;           /* 1: each group holds one direction per residual stream */
    int64_t hc_streams = 4;           /* residual streams per group (1 or 4) */
    int     first = -1, last = -1;    /* inclusive layer range */
    float   user_scale = 1.0f;
    CvecMode mode = CvecMode::Project;
    std::string path;

    /* CAST sequence-latched routing (populated when mode == CvecMode::Cast && cast_n_routes > 0). */
    std::vector<float>       cast_router;
    std::vector<int32_t>     cast_rmap;
    int64_t                  cast_router_layer = 0;
    int64_t                  cast_n_routes     = 0;
    int64_t                  cast_n_experts    = 0;
    int64_t                  cast_think_after  = 24;
    float                    cast_min_margin   = 0.0f;
    bool                     cast_skip_answer_on_tools = false;
    std::vector<std::string> cast_route_names;

    /* CAST expert geometry and OOD router fields (empty / 0 when unused). */
    std::vector<int32_t>     cast_expert_mode;     /* [cast_n_experts] RAD_STEER_* */
    std::vector<float>       cast_expert_target;   /* [n_layers, cast_n_experts, 4] pre-packed */
    std::vector<float>       cast_ood_basis;       /* [cast_ood_rank, hc_streams * n_embd] f32 */
    std::vector<float>       cast_ood_whiten;      /* [hc_streams * n_embd] f32 diag inv_std */
    int64_t                  cast_ood_rank        = 0;
    int64_t                  cast_ood_whiten_mode = 0;
    float                    cast_ood_max_dist    = 0.0f;

    /* Per-token soft-ramp gates (populated when tgate_n_gates > 0). */
    std::vector<float>       tgate_tbl;
    std::vector<float>       tgate_cfg;
    std::vector<float>       tgate_dir;
    int64_t                  tgate_gate_layer = 0;
    int                      tgate_first      = -1;
    int                      tgate_last       = -1;
    int64_t                  tgate_n_gates    = 0;
    float                    tgate_scale      = 1.0f;
    std::vector<std::string> tgate_names;

    /* Per-gate layer ranges, steering geometry, and PID configuration. */
    std::vector<int32_t>     tgate_steer_mode;  /* [tgate_n_gates] RAD_STEER_* */
    std::vector<float>       tgate_target;      /* [n_layers, tgate_n_gates, 4] pre-packed */
    std::vector<float>       tgate_pid_cfg;     /* [tgate_n_gates, 5] {kp, ki, kd, gamma, i_max} */
    int64_t                  tgate_has_pid    = 0;
    std::vector<int32_t>     tgate_gate_layers; /* [tgate_n_gates] per-gate eval layer */
    std::vector<int32_t>     tgate_gate_first;  /* [tgate_n_gates] per-gate first layer */
    std::vector<int32_t>     tgate_gate_last;   /* [tgate_n_gates] per-gate last layer */

    /* Sampler </think> logit-bias exit (default off). */
    CastThinkExitConfig                        cast_think_exit;
    std::map<std::string, CastThinkExitConfig> cast_think_exit_by_effort;

    bool loaded() const { return n_layers > 0 && n_embd > 0; }
    bool is_cast() const { return loaded() && mode == CvecMode::Cast && cast_n_routes > 0; }
    bool has_token_gates() const { return loaded() && tgate_n_gates > 0; }
    bool has_think_exit() const {
        if (!loaded()) return false;
        if (cast_think_exit.enabled) return true;
        for (const auto& kv : cast_think_exit_by_effort)
            if (kv.second.enabled) return true;
        return false;
    }
    const CastThinkExitConfig& think_exit_for_effort(const std::string& effort) const {
        if (!effort.empty() && !cast_think_exit_by_effort.empty()) {
            const std::string lo = ascii_lower(effort);
            const auto it = cast_think_exit_by_effort.find(lo);
            if (it != cast_think_exit_by_effort.end()) return it->second;
            if (lo == "xhigh" || lo == "max") {
                const auto hi = cast_think_exit_by_effort.find("high");
                if (hi != cast_think_exit_by_effort.end()) return hi->second;
            } else if (lo == "minimal") {
                const auto mi = cast_think_exit_by_effort.find("low");
                if (mi != cast_think_exit_by_effort.end()) return mi->second;
            }
        }
        return cast_think_exit;
    }
    /* Whether layer `l` is steered, i.e. a kernel has something to project. Mirror of the loader's
     * range check, used by the architecture plugin at declare. */
    bool covers(int64_t l) const {
        return loaded() && l >= first && l <= last && l < (int64_t) scales.size() &&
               scales[(size_t) l] != 0.0f;
    }
};

/* Read and validate `path` against a model of `n_embd` and `n_model_layers`. `path`'s own
 * `<stem>.json` supplies `layer_range` and `scale`; one that is not JSON or names a mode other than
 * `project` is refused. Without it, every layer the file carries steers at scale 1. With `glp`
 * (RadArchProbe::control_vector_glp) only a GLP file for the `hc_fold_pre_engram` site loads, its
 * directions kept as stored and every layer's scale its alpha (core/cvec.cpp, read_glp); `model`,
 * the loaded model's name, is compared with the file's glp.base_model and a mismatch warns. */
int control_vector_load(const std::string& path, const std::string& arch, int64_t n_embd,
                        int64_t n_model_layers, ControlVector* out, std::string* err,
                        const CvecTune& tune = {}, const char* glp = nullptr,
                        const char* model = nullptr);

/* The same checks over a file's bytes, which have no JSON beside them: `tune` states the range and
 * strength, else every direction carried at strength 1. This and the path upload below also refuse
 * a tensor name that is not plain decimal, a length f32 cannot normalise and a strength past
 * kCvecMaxStrength. */
int control_vector_load_bytes(std::vector<uint8_t> bytes, const std::string& label,
                              const std::string& arch, int64_t n_embd, int64_t n_model_layers,
                              ControlVector* out, std::string* err, const CvecTune& tune = {});

/* The admin path upload: `path` must be a regular file no larger than kCvecUploadMaxBytes. It is
 * read into memory once, so what is validated is what is installed; its `<stem>.json` applies,
 * under `tune`. */
int control_vector_load_upload(const std::string& path, const std::string& arch, int64_t n_embd,
                               int64_t n_model_layers, ControlVector* out, std::string* err,
                               const CvecTune& tune = {});

/* Where a vector for `model_path` is looked for:
 * the container's sidecar, then one generic name in the container's directory, then each
 * $RADIANCE_HOME's `vectors/` directory. Mirrors gen_sidecar_path's naming so an operator who
 * already knows the generation-config convention knows this one. */
std::string control_vector_sidecar_path(const std::string& model_path);

/* Sets *found to the first candidate that exists and is non-empty, or to "" when none does.
 * `n_embd`/`n_layers` complete the model's structural identity (`arch` alone names a family,
 * and one family can hold models of different widths — qwen4exp ships 2560 and 2048 wide);
 * the shipped home is searched for regular files ending
 * `<arch>-<n_embd>-<n_layers>-control-vector.gguf` — optionally with the model's name in front
 * of that key, which is only for the person browsing vectors/. All matches are offered as
 * candidates in name order. A dimension of 0 or less (a container that never recorded one)
 * simply produces no home candidate. The key is exactly what the engine READS from the
 * container itself, and nothing here knows or parses model names or filenames, so a renamed
 * `puppy.rad` that is a Qwen4-35B-A3B asks for what it IS.
 * *tried receives the candidates, for the log line that says why the feature is unavailable on
 * this deployment. Discovery is a filesystem test only; whether the file is compatible is
 * control_vector_load's answer. */
int control_vector_discover(const std::string& model_path, const std::string& arch,
                            const std::string& radiance_home, std::string* found,
                            std::string* tried, int64_t n_embd, int64_t n_layers,
                            const std::string& extra_dir = std::string());

/* Build the ABI view for one rank. `dir_device` is that rank's [n_layers, n_embd] f32 copy. */
RadControlVector control_vector_view(const ControlVector& cv, const float* dir_device);

/* Upload the host table to a fresh device buffer on rank `rank`, or null on failure. The caller
 * owns the buffer and frees it with rad_dev_free. */
const float* control_vector_upload(const ControlVector& cv, int rank);

/* Total device bytes allocated per rank by `control_vector_upload(cv, rank)` (for VRAM planning). */
int64_t control_vector_device_bytes(const ControlVector& cv);

/* True when RADIANCE_CAST_TRACE is set to a non-zero value. */
bool control_vector_cast_trace_enabled();

/* The layer salt a cache uses so that blocks and linear-state snapshots computed with the mode on
 * are never handed to a request with it off (or to another vector's). 0 for "off", which is also
 * the value the engine uses with no vector loaded, so a deployment without the feature hashes
 * exactly as it did before it existed. */
uint64_t control_vector_salt(const ControlVector& cv);

/* Order-sensitive cache salt for a two-slot stack (`first` applied before `second`). */
uint64_t control_vector_combine_salt(uint64_t first, uint64_t second);

/* RAD_E_UNSUPPORTED (*why names the kernel and its library) unless every kernel resolved for
 * every `hc_project` op of `p`, in every band and domain, advertises every capability bit in
 * `required` (default: RAD_KERNEL_CAP_CVEC_ROW_OFFSET). */
int control_vector_check_kernels(const Program& p, std::string* why,
                                 uint64_t required = RAD_KERNEL_CAP_CVEC_ROW_OFFSET);

/* ------------------------------------------------------------------ slots */
/* The scale a slot table declares for each layer (row 0: 0): that of `cv`, the vector found at
 * startup, where it steers, else 1. */
std::vector<float> control_vector_base_scales(const ControlVector& cv);

/* One slot's block of the table as the card holds it, [n_layers, n_embd]: row l is
 * v_l * sqrt(|d_l| * strength / base_l) for l in the range and zero outside it, so that a kernel
 * applying the table's scale base_l (`base`, else 1) removes |d_l| * strength * (h . v_l) v_l, and
 * nothing at all on a layer outside the range. `strength` is cv.user_scale. Folded against its own
 * base scales, a vector's rows in its range are its unit directions bit for bit, so the default
 * slot computes what the single vector computes. RAD_E_INVAL (*err) for a strength that is not a
 * positive number, an empty range or a layer in it with no direction. */
int control_vector_fold(const ControlVector& cv, std::vector<float>* rows, std::string* err,
                        const std::vector<float>* base = nullptr);

/* A slot name: 1..64 of [A-Za-z0-9._-], and none of true, false, on, off (what a client that
 * meant the boolean would send as a string). */
bool control_vector_name_ok(const std::string& name);
inline constexpr const char* kCvecNameRule =
    "a control vector name is 1..64 of [A-Za-z0-9._-], and not true, false, on or off";

/* Which vector each of a deployment's N slots holds, who is using it, and when it may be written.
 * Host bookkeeping only: the caller's Writer copies the bytes to the cards.
 *
 * A request holds its slot from the moment it is resolved until the scheduler closes it, so a
 * waiting, running or preempted request all count, and a slot with a holder is never written,
 * re-tuned or removed (RAD_E_STATE). A slot being written is busy: a request naming it waits for
 * the write, bounded. Both rules are decided under one mutex, so no request can see two versions
 * of a slot. The salt is a hash of the block's bytes, so a prefix cached under one version is
 * never matched under another, and a version loaded again finds its own.
 *
 * A write that fails part way leaves the slot `failed`: named, unusable, until it is uploaded
 * again or removed. Thread-safe; changes are serialised among themselves. */
class CvecSlots {
public:
    /* Copies `rows` (n_layers * n_embd f32) into slot `slot` on every rank, at a point where no
     * step is on the card. RAD_OK; RAD_E_STATE when it declined and wrote nothing; any other
     * error means the slot's bytes are unknown. */
    using Writer = std::function<int(int slot, const std::vector<float>& rows, std::string* err)>;

    /* A request's claim on a slot. `offset` is the block's first element in the table. */
    struct Lease {
        int                   slot = -1;
        int32_t               offset = 0;
        uint64_t              salt = 0;
        CvecMode              mode = CvecMode::Project;
        std::shared_ptr<void> hold;
    };

    /* Whether an [n, n_layers, n_embd] table can be addressed by a row's int32 switch. */
    static bool fits(int n, int64_t n_layers, int64_t n_embd);

    /* `base_scales`: the scale per layer the table is declared with; empty means 1.
     * `allow_add`: whether the resolved `hc_project` kernels advertise RAD_KERNEL_CAP_CVEC_ADD. */
    CvecSlots(int n, const std::string& arch, int64_t n_embd, int64_t n_layers,
              std::vector<float> base_scales = {}, bool allow_add = true);

    int     size() const;
    int64_t block_elems() const;
    int64_t n_embd() const;
    int64_t n_layers() const;
    const std::string& arch() const;
    void    set_allow_add(bool ok);
    bool    allow_add() const;

    /* Fill slot 0 before anything is served, the card already holding `rows`. */
    int seed(const std::string& name, const ControlVector& cv, std::string* err);

    /* RAD_OK; RAD_E_NOTFOUND, no vector of that name; RAD_E_STATE, its last upload failed, it is
     * still being written after `wait`, or the table is closed. */
    int acquire(const std::string& name, Lease* out, std::string* err,
                std::chrono::milliseconds wait = kCvecBusyWait);

    /* Upload `cv` as `name`, replacing that name's vector or taking a free slot. RAD_E_INVAL
     * (nothing touched), RAD_E_STATE (in use), RAD_E_FULL (no free slot), else the writer's. */
    int install(const std::string& name, const ControlVector& cv, const Writer& write,
                std::string* err);
    /* Change a loaded vector's range or strength from its kept directions. RAD_E_NOTFOUND, and
     * otherwise as install. */
    int retune(const std::string& name, const CvecTune& tune, const Writer& write,
               std::string* err);
    /* Free the slot. The card is not written: no request can name the block, and the next upload
     * overwrites it. RAD_E_NOTFOUND or RAD_E_STATE, the latter also for the default slot while
     * *default_on, the runtime default, is set. */
    int remove(const std::string& name, std::string* err,
               const std::atomic<bool>* default_on = nullptr);
    /* Set *flag, the runtime default, if the default slot is ready: neither empty, being written
     * nor failed. Otherwise RAD_E_STATE and *flag as it was. */
    int enable_default(std::atomic<bool>* flag, std::string* err);

    /* Whether `name` names a usable or loading vector. */
    bool has(const std::string& name) const;
    int  in_use(const std::string& name) const;
    /* The range, strength, source and optional mode of a ready vector; false for none of that
     * name. */
    bool info(const std::string& name, int* first, int* last, float* strength,
              std::string* source, CvecMode* mode = nullptr) const;
    /* The listing GET /admin/control-vectors returns. */
    std::string json() const;
    /* Wake and refuse every waiter, and refuse what follows: the engine is stopping. */
    void close();

private:
    struct State;
    /* Held by the leases too, so one that outlives the engine releases into live memory. */
    std::shared_ptr<State> s_;
};

}  /* namespace rad */
