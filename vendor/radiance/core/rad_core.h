/* rad_core.h -- the data model shared between core components. Each component owns a header for
 * its own methods; this file owns the structs that cross a component boundary (weights, bands,
 * requests, config), so components cannot disagree about them.
 *
 * Adding a field is fine. Changing one affects other readers; flag it in review.
 */
#pragma once
#include "rad_internal.h"
#include "lora/config.h"
#include "plugin/options.h"

#include <cstddef>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace rad {

/* The widest conventional op is gdn_conv_prep at sixteen operands (docs/OPS.md). Thirty-two leaves
 * room for an architecture plugin's private ops without a variable-length array on the hot path.
 * The plugin loader refuses a schema with more, so no issue carries more. */
constexpr int MAX_OPERANDS = 32;

namespace mm { struct Item; struct PromptMedia; }

class Registry;
class Builder;
class Program;
class Ctx;
class Arena;
class Pools;
class KVManager;
class PrefixCache;
class Scheduler;
class Planner;
class Mover;
class HeatEngine;
class Sampler;
struct GbnfProgram;
class Tokenizer;
class ChatTemplate;
class RadFile;
class Engine;

/* ================================================================== plugin layer */

/* One kernel row plus its origin. The hierarchy is absolute: the first plugin with any matching
 * kernel supplies it, and a lower-priority plugin never outbids a higher one, however specialised
 * (spec §2.1). `plugin_order` is the hierarchy position. */
struct KernelRow {
    const RadKernelInfo* info = nullptr;
    std::string          plugin;
    int                  plugin_order = 0;   /* 0 is highest priority */
    int                  index = 0;          /* declaration order within the plugin */
    /* rad_kernel_concurrent: launches touch only their operands and scratch, so one may run beside
     * another that shares none of those bytes. False when the plugin does not say. */
    bool                 concurrent = false;
    /* rad_kernel_collective: launches exchange data with other ranks' cards; `releases_link` means
     * they end the engine's hold on the link themselves, through `link_gate`. False when unsaid. */
    bool                 collective = false;
    bool                 releases_link = false;
    /* The row's plugin declared itself a reference implementation (RadPluginReferenceFn). */
    bool                 reference = false;
    /* rad_kernel_chain: its launches can wait in the kernel instead of behind the barrier bit. */
    bool                 chain = false;
    /* rad_kernel_chain said 2: its chained forms' acquire covers their scalar loads too, so their
     * packets need no acquire from the packet processor. */
    bool                 chain_fenced = false;
    /* rad_kernel_fetches_rows: a row-gathering kernel reads the container's rows itself (its own
     * row cache), so the page cache is not asked to prefetch them. False when unsaid. */
    bool                 fetches_rows = false;
};

/* A kernel bound to one geometry, one domain and one variant, with init() already run. */
struct Resolved {
    const KernelRow* row = nullptr;
    void*            instance = nullptr;
    /* The frozen geometry, including the tuned axes, so RadArgs.p carries them and the kernel
     * reads `sk` with rad_args_geti() like `M`. There is no variant index. */
    Geometry         geom;
    int64_t          scratch_bytes = 0;
    /* The geometry without the tuned axes, in tunecache.h's canonical spelling. It is the cache
     * key, so it is captured before the choices are folded into `geom`. */
    std::string      geom_key;
    /* The chosen axes as sorted `key=value,...` (the cache's `choice` column), and their source:
     * "axis defaults", "tuned <timestamp>" or "RADIANCE_TUNE" (spec §15). Both empty for a kernel
     * with nothing to tune. */
    std::string      choice;
    std::string      tune_source;
    /* The row's DIV on the op's ranged parameter (the least common multiple of several), 0 when
     * it has none. Selection checked it at the band's upper bound only, so the issue path refuses
     * a value in the band it does not divide (Registry::build_bands). */
    int64_t          ranged_div = 0;

    explicit operator bool() const { return row != nullptr; }
};

/* One row of a bucket table: a band of the ranged parameter, resolved per domain. The band
 * boundaries are the union of the LE, GE and EQ values candidate kernels place on the ranged
 * parameter; there is no chosen policy (spec §2.2). */
struct Band {
    int64_t  hi = 0;                          /* inclusive upper bound */
    Resolved dom[RAD_N_DOMAINS];              /* [RAD_DOMAIN_DEVICE], [RAD_DOMAIN_HOST] */
    std::string miss[RAD_N_DOMAINS];          /* why nothing resolved, for the report */

    /* Display form: "M <= 64", "M in (64, 512]", "any shape". Stored here because the exclusive
     * lower bound is the previous band's hi, which only the table's builder has. */
    std::string span;
};

/* ================================================================== the declared program */

/* Weight tiers. HostPinned and HostPageable copy the weight into an arena at load, and SSD preads
 * it a slot at a time. Mapped is not host memory but the container's own mmap
 * (core/format/radfile.cpp): never copied, in no pool, and the OS page cache decides residency.
 *
 * Mapped is for tables of tens of gigabytes read a few rows a token, such as an n-gram embedding.
 * A copying tier would stage the whole table for a few kilobytes, pin it on a host with RAM of
 * the same order, or keep a second copy beside the mapping; a sparse Zipfian gather suits a page
 * cache.
 *
 * Only a host kernel can read the mapping (pageable, no device address), so the planner assigns
 * it where no device kernel exists for the op, and where --ngram-placement keeps an n-gram table
 * off the card (embed_lookup_q, libavx/avx_ngram.cpp). Under `ram` the load phase publishes a
 * copy instead: locked memory for the host gather, or pinned memory a device kernel reads over
 * the link (the zero-copy site). */
enum class Tier { VRAM = 0, HostPinned = 1, HostPageable = 2, SSD = 3, Mapped = 4 };

/* Where a lookup table lives: the token embedding (--embedding-placement) or an n-gram embedding
 * (--ngram-placement). Only a row lookup reads them, so a step touches M rows, never the whole
 * table, which makes every tier below the card usable.
 *
 *   Vram   resident on the card, like any other weight.
 *   Ram    host memory the card or a host kernel reads in place: the embedding pinned beside the
 *          host pool and read over the link; an n-gram table as a copy made at load.
 *   Disk   read from the container on demand; n-gram table only.
 *   Auto   the fastest of the three with room once every other weight is placed; n-gram table
 *          only. Engine::plan resolves it into Config so every rank plans from one choice. The
 *          embedding takes Ram or Vram. */
enum class TablePlacement { Auto = 0, Vram = 1, Ram = 2, Disk = 3 };
const char* table_placement_name(TablePlacement p);
/* --draft-window: how many drafts a step verifies per sequence (core/sched/draft.h).
 *   Fixed     every sequence drafts --num-speculative-tokens.
 *   Adaptive  that is the ceiling; head depth per step and each sequence's stop follow measured
 *             acceptance and step cost. Serial drafters only.
 * The default is kDraftWindowDefault; the help text and startup line read it from there.
 *
 * Fixed is the default because adaptive loses on a busy server. Qwen3.8-Flash-Next, TP2 on two
 * R9700, distinct prompts, throughput against fixed depth 3:
 *
 *      concurrent sequences        1        2        4        8
 *      adaptive, ceiling 3       +0.4%    -0.1%    +1.7%    -0.3%
 *      adaptive, ceiling 5       +7.1%    -2.3%    +7.4%   -11.9%
 *
 * At eight sequences depth 5 costs 1.18x the step time (43.0 vs 36.3 ms) for 1.04x the tokens
 * (23.3 vs 22.3). The cost model's prior puts depth 5 at 1.10x depth 3, and a depth not yet timed
 * at a load is priced on the prior. */
enum class DraftWindow { Fixed = 0, Adaptive = 1 };
constexpr DraftWindow kDraftWindowDefault = DraftWindow::Fixed;
inline const char* draft_window_name(DraftWindow w) {
    return w == DraftWindow::Adaptive ? "adaptive" : "fixed";
}
enum class Site { Device = 0, DeviceStaged = 1, DeviceZeroCopy = 2, Host = 3 };

/* Size of every Tier-indexed array (report, live view, planner totals). Use it rather than a
 * literal, so a new tier cannot silently write out of bounds. */
constexpr int kTierCount = 5;

const char* tier_name(Tier t);
const char* site_name(Site s);

struct WeightInfo {
    std::string    name;
    RadWeightDecl  decl{};
    int64_t        logical_bytes = 0;   /* from the declared dtype and shape */
    /* An uneven shard's slice of the split dimension (rad_weight_shard_span); hi 0 is the even
     * split. */
    int64_t        shard_lo = 0, shard_hi = 0;
    /* rad_weight_shard_span_parts: a span per stacked part and each part's rows in the
     * container; n_part_spans 0 is shard_lo/hi (one span for every part) or the even share. */
    int            n_part_spans = 0;
    int64_t        part_lo[RAD_MAX_ROW_PARTS] = {0}, part_hi[RAD_MAX_ROW_PARTS] = {0};
    int64_t        part_total[RAD_MAX_ROW_PARTS] = {0};
    /* rad_weight_row_order: declared row i is the entry's row row_order[i]; empty is stored
     * order. */
    std::vector<int32_t> row_order;
    /* A whole single-plane view declared with fewer rows than its source's plane: a row selection
     * to come (rad_weight_row_order), and the plane's rows it chooses among. 0: none. */
    int64_t        select_of = 0;
    /* rad_weight_alias: logical zero-copy slice of `alias_of` at `alias_row_off` along dim 0.
     * finish_layouts() verifies layout compatibility and sets `alias_byte_off`. */
    rad_weight     alias_of = 0;
    int64_t        alias_row_off = 0;
    int64_t        alias_byte_off = 0;

    /* The view's source (RadWeightDecl::source and ::planes, spec §4.3). `enc` is the source's
     * encoding as the model holds it, or plain in the declared dtype when nothing is behind the
     * builder; `sel` lists the planes this declaration takes, in order. `sel_rows`/`sel_cols` are
     * each plane's extents for this rank, which is what a layout hook is shown. */
    std::string    source;
    RadEncoding    enc{};
    bool           enc_known = false;
    int32_t        n_sel = 0;
    int32_t        sel[RAD_ENC_MAX_PLANES] = {0};
    int64_t        sel_rows[RAD_ENC_MAX_PLANES] = {0};
    int64_t        sel_cols[RAD_ENC_MAX_PLANES] = {0};

    /* Filled by the layout pass: what the resolved kernel stores. `identity` is the selected
     * plane's bytes unchanged, the only form the file and mapped tiers can serve since they read
     * the container in place; `widen` is identity plus an exact widening (a bf16 norm read as
     * f32) done by the loader, and `narrow` an exact narrowing (an f32 readout head served as
     * bf16). Otherwise the kernel at (lay_op, lay_band, lay_dom) relayouts it at
     * load, as operand `lay_operand`. */
    std::string    layout_tag;
    bool           identity = true;
    bool           widen = false;
    bool           narrow = false;
    int32_t        lay_op = -1, lay_band = -1, lay_dom = -1, lay_operand = -1;
    uint32_t       stored_dtype = RAD_DT_INVALID;
    uint32_t       stored_rank = 0;
    int64_t        stored_shape[RAD_MAX_RANK] = {0};   /* the shape the kernel receives, which a
                                       * layout hook may change (WMMA fragment order is not the
                                       * declared shape) */
    int64_t        stored_bytes = 0;
    int64_t        align = RAD_ALIGN_UNIT;

    /* Filled by the planner (spec §5.3). */
    Tier           tier = Tier::VRAM;
    Site           site = Site::Device;
    int32_t        slab_slot = -1;      /* -1 = not slab-resident */

    /* Filled at load. Under TP this is this rank's shard, not the whole weight. */
    void*          ptr = nullptr;
    void*          host_ptr = nullptr;
    uint64_t       file_offset = 0;
    /* Each selected plane's offset in the container (file_offset is plane_offset[0]), for a
     * file-tier weight the loader relayouts on every read (weight_file_relaid). */
    uint64_t       file_plane_offset[RAD_ENC_MAX_PLANES] = {0};

    /* First and last op index that read the weight. Prefetch runs off these, so layer offload is
     * scheduling rather than prediction (spec §5). */
    int32_t        first_use_op = -1;
    int32_t        last_use_op  = -1;
};

/* This rank's selected planes as a layout hook sees them: dense rank-2 geometry, `data` null
 * unless the caller fills it. Shared by the builder at declare and the runtime before moving an
 * op to another domain, so both ask the hook the same question. */
inline void weight_planes(const WeightInfo& w, RadTensor* t) {
    for (int k = 0; k < w.n_sel; ++k) {
        t[k] = RadTensor{};
        t[k].dtype = w.enc.plane[w.sel[k]].dtype;
        t[k].rank = 2;
        t[k].shape[0] = w.sel_rows[k];
        t[k].shape[1] = w.sel_cols[k];
        t[k].stride[0] = w.sel_cols[k];
        t[k].stride[1] = 1;
    }
}

/* Container byte size of selected plane `k` (0 <= k < w.n_sel) when held whole. */
inline int64_t weight_plane_bytes(const WeightInfo& w, int k) {
    if (k < 0 || k >= w.n_sel || w.sel[k] < 0 || w.sel[k] >= RAD_ENC_MAX_PLANES) return 0;
    return w.sel_rows[k] * rad_enc_row_bytes(w.enc.plane[w.sel[k]].dtype, w.sel_cols[k]);
}

/* Whether the bytes can be read where they lie in the container (the file tier's O_DIRECT stage,
 * the mapped tier's pointer): only when they are the selected plane unchanged and this rank holds
 * all of it. A relayout is not in the file, and a column shard is not one contiguous range. */
inline bool weight_file_direct(const WeightInfo& w, int world_size) {
    return w.identity && !w.widen && !w.narrow && w.row_order.empty() &&
           (w.decl.shard == RAD_SHARD_NONE || world_size <= 1);
}


struct BufferInfo {
    std::string name;
    RadBufDecl  decl{};
    int64_t     bytes = 0;

    /* From the buffer plan: liveness over the declared op list, and the assigned arena offset.
     * Two transients whose lives do not overlap share storage (spec §3.1). */
    int32_t     first_def = -1;
    int32_t     last_use  = -1;
    int64_t     arena_offset = -1;
    void*       ptr = nullptr;
};

struct OpInfo {
    std::string           op;
    Geometry              base;         /* the declared params, ranges NOT collapsed */
    std::string           ranged_key;   /* "" if none */
    int64_t               range_lo = 0, range_hi = 0;
    std::vector<Band>     bands;
    std::vector<rad_weight> weights;
    /* The schema operand position each declared weight belongs to, parallel to `weights`. Not the
     * index: RAD_OPD_WTAB lets one operand consume a run of declared weights (a MoE layer's
     * experts), so the mapping is many-to-one. Recorded once at declare so call sites cannot
     * disagree. */
    std::vector<int32_t>  weight_opd;
    const RadOpSchema*    schema = nullptr;
    int32_t               index = 0;    /* position in the declared order */
    bool                  issued = false;   /* did the run phase ever issue it */
    /* Runtime LoRA (core/lora/). `anchor`: the op a core-appended op is issued inside of; its
     * buffers are that op's, so their liveness is judged at the anchor's position rather than this
     * op's own (past every plugin op). -1 for a plugin op. `lora_site`: a targeted gemm's row in
     * Program::lora_sites, -1 otherwise. */
    int32_t               anchor = -1;
    int32_t               lora_site = -1;
    /* Declined at declare because runtime LoRA targets its weight (a fused GEMM no delta can
     * follow): recorded unresolved and never handed to the plugin, so it is never issued and the
     * reference-kernel gate does not count it. */
    bool                  lora_declined = false;
    /* Declined at declare because an optional op probe (rad_decl_op_optional / RAD_OP_OPT) did not
     * resolve cleanly on the active device: recorded unresolved and never handed to the plugin, so
     * it is never issued and the reference-kernel gate does not count it. */
    bool                  optional_declined = false;
    /* Any declared buffer read or written by this op lives in RAD_DOMAIN_DEVICE (the card's
     * arena). On a GPU, a RAD_DOMAIN_HOST kernel cannot dereference device pointers, so the
     * planner must not place this op's weights on Site::Host. */
    bool                  device_bufs = false;
};

struct KVGroupInfo {
    std::string     name;
    RadKVGroupDecl  decl{};
    int64_t         block_size = 0;     /* taken off the resolved attention kernel, not chosen */
    int64_t         bytes_per_block = 0;
    int64_t         bytes_per_state = 0;   /* linear/conv: per sequence */
    std::vector<int> layers;
    bool            zero = false;       /* rad_kv_group_zero: declared for position, nothing carved */
    /* rad_kv_group_dense_read: read over the whole history every step (an indexer's block keys), so
     * it cannot stream and must hold every sequence's context while a sibling streams. */
    bool            dense_read = false;
    bool            replicated = false; /* rad_kv_group_replicated: the same bytes on every rank */
    /* rad_kv_group_head_span: this rank's logical head offset inside `n_head_all` global heads
     * (-1 when not declared by an older arch plugin; falls back to monotonic prefix-sum). */
    int64_t         head_off = -1;
    int64_t         n_head_all = -1;
    /* Bound only at meta.n_layers and above: the drafter's own cache, which no trunk layer reads.
     * Set at declare (Builder::finish_kv_groups). */
    bool            drafter = false;
};

/* A RAD_KV_CONV group's window in entries: conv_width - 1 of history plus one per speculative
 * position. It is the last extent of the state tensor, and kernels derive the layout from it: a
 * slot is `entries` consecutive entries per channel, and libr4d's conv update derives the verify
 * query length as entries - (conv_width - 2). The allocation, the KV manager's slot view (clear on
 * hand-out, checkpoint save and restore) and conv_state_index's cursor must all use this number;
 * a larger manager-side slot overlaps the next sequence's window. */
inline int64_t conv_window_entries(const RadKVGroupDecl& d, int64_t n_spec) {
    return (d.conv_width > 0 ? d.conv_width - 1 : 0) + (n_spec > 0 ? n_spec : 0);
}

/* One targeted GEMM of a runtime-LoRA program (core/lora/), as the issue path needs it: the two ops
 * the core appended for it, where the gemm's activation and output are in its operand list, and
 * the buffers the appended ops read. Built once at declare. */
struct LoraIssueSite {
    uint32_t gemm = 0, shrink = 0, expand = 0;     /* op handles */
    int8_t   opd_a = -1, opd_a_scale = -1, opd_y = -1;   /* positions in the GEMM's schema */
    uint32_t a_dtype = 0, y_dtype = 0;             /* what the appended ops were declared for */
    int32_t  pool = -1;                            /* index into Program::lora_pools */
    int32_t  t = -1;                               /* index into Program::lora_t */
    int64_t  R = 0, K = 0, N = 0;
    /* A generator's narrower pairs: the same pools read to rank R_v[i] < R, the pass taking the
     * narrowest that holds its slot's ranks (Program::lora_rused). */
    uint32_t shrink_v[2] = { 0, 0 }, expand_v[2] = { 0, 0 };
    int64_t  R_v[2] = { 0, 0 };
    int8_t   n_v = 0;
};
/* One targeted weight's adapter slots: A [S, R, K], B [S, N, R] bf16 and the per-column scale
 * [S, N] f32, persistent buffers, so the arena plan (and with it the KV budget) holds them. */
struct LoraPool {
    std::string weight;
    rad_buf     a = 0, b = 0, scale = 0, r_scale = 0;
    int64_t     R = 0, K = 0, N = 0, S = 0;
};
/* The f32 intermediate t = A.x of one rank capacity R, one per lane (lane 1 runs beside lane 0). */
struct LoraScratch {
    int64_t R = 0;
    rad_buf lane[2] = { 0, 0 };
};
/* A generator's adapter key names (rad_lora_root, rad_lora_alias in rad_builder.h). */
struct LoraRoot {
    std::string              native;      /* checkpoint prefix of the network's tensors */
    std::vector<std::string> spellings;   /* adapter-side prefixes; "" is a bare key */
};
struct LoraAlias {
    std::string root;                     /* LoraRoot::native it is relative to */
    std::string from, to;                 /* module paths, '#' a decimal index */
    int64_t     from_lo = 0, from_hi = 0, to_lo = 0;
};

/* Every RadVideoGenBatch the core hands a plugin (RadBatch::vgen_b) is the first member of one of
 * these, so rad_video_gen_cont finds the pass's continuation state beside it. */
struct VideoGenPass {
    RadVideoGenBatch v{};
    RadVideoGenCont  cont{};
    static const VideoGenPass* of(const RadVideoGenBatch* b) {
        return reinterpret_cast<const VideoGenPass*>(b);
    }
};
static_assert(std::is_standard_layout_v<VideoGenPass> && offsetof(VideoGenPass, v) == 0);

/* Everything declare produced. The core owns it; the plugin only ever sees handles into it. */
class Program {
public:
    std::vector<WeightInfo>  weights;    /* index 0 is a sentinel: handles are 1-based */
    std::vector<BufferInfo>  buffers;
    std::vector<OpInfo>      ops;
    std::vector<KVGroupInfo> kv_groups;
    std::vector<RadNameMap>  name_map;
    std::vector<std::string> notes;

    RadBuildCtx  ctx{};
    RadModelMeta meta{};

    /* --control-vector-slots: hc_project's switch carries direction offsets, which the op oracle
     * cannot follow (Ctx::oracle_before). Set by the engine after declare. */
    bool cvec_slots = false;

    /* The step's logits buffer (rad_declare_logits). Zero when the plugin declared none, as an
     * encoder-only or embedding-only plugin does; the engine refuses to serve such a program at
     * startup. */
    rad_buf logits_buf = 0;
    /* Scored steps (rad_declare_scores): the final-normed hidden rows and the bf16 head table.
     * Zero when the plugin declared none. */
    rad_buf    score_hidden = 0;
    rad_weight score_table  = 0;
    /* The step's pooled vectors (rad_declare_pooled): set only by an embedding program, which has
     * no logits buffer. */
    rad_buf pooled_buf = 0;
    /* The most words one request hands the plugin (rad_declare_plugin_words,
     * RadBatch::plugin_words); 0 when the plugin reads none. */
    int64_t plugin_words = 0;

    /* Runtime LoRA (core/lora/), empty unless the engine was started with adapters enabled. */
    std::vector<LoraIssueSite> lora_sites;
    std::vector<LoraPool>      lora_pools;
    std::vector<LoraScratch>   lora_t;
    /* A generator's adapter key names: declared by the plugin whether or not adapters are on. A
     * generator that declares no root carries no adapters. */
    std::vector<LoraRoot>      lora_roots;
    std::vector<LoraAlias>     lora_aliases;
    /* A generator's pass runs with one adapter in every row: `lora_rows` is [S * lora_rows_n]
     * i32, run s all s, so a pass's slot operand is run s of it. 0 on a token-step program. */
    rad_buf                    lora_rows = 0;
    int64_t                    lora_rows_n = 0;
    /* A generator's slots pack each combination's ranks from j = 0: the ranks pool p takes in
     * slot s at [p * S + s], 0 for a pool the combination does not reach (no adapter op runs). */
    std::vector<int32_t>       lora_rused;
    struct LoraReplacement {
        rad_buf slots = 0;
        int64_t rows = 0;
        bool row_mixer = false;
        std::vector<int64_t> source_rows;
        std::string module;
    };
    std::map<rad_weight, LoraReplacement> lora_replacements;
    /* A generator's targeted modules (key) with a resolved reader on this rank that cannot apply
     * the adapter's delta, and why (value). Captured once at the end of declaration, so
     * POST /v1/loras/validate refuses a combination that would leave such a reader on the base
     * weights; a module with no reader on this rank is not listed. */
    std::map<std::string, std::string> lora_placement_issues;

    /* The declared draft head (rad_declare_drafter). `kind == RAD_DRAFT_NONE` when none, the
     * normal case: the engine then speculates with the scheduler's prompt-lookup drafter or not at
     * all. `drafter_name` is a copy because RadDrafterDecl::name points into plugin storage. */
    RadDrafterDecl drafter{};
    std::string    drafter_name;
    /* A serial head with no cache of its own (rad_drafter_shared_kv): it reads the trunk's K and V
     * and writes none, so the driver owes it no history and runs every round at the committed
     * position. `drafter_pos_offset` (0 or 1) is where those rows sit for the rotary. False and 0
     * for drafters that did not ask. */
    bool           drafter_shared_kv = false;
    int32_t        drafter_pos_offset = 0;
    /* A block drafter's shorter block (rad_drafter_short_block), 0 when it serves only its own. */
    int64_t        drafter_short_block = 0;
    /* A block drafter that proposes a tree (rad_drafter_tree): `drafter_parents` holds each
     * proposal's parent node, at the proposal's pitch. False and 0 for a chain drafter. */
    bool           drafter_tree = false;
    rad_buf        drafter_parents = 0;

    /* The plugin's buffer for the routing counts (rad_route_table), [layers, n_expert] i32 in the
     * arena's fixed region; 0 when the core keeps the rows itself. */
    rad_buf        route_table = 0;

    /* The declared media encoder (rad_declare_encoder). `modalities == 0` when none: every
     * text-only program, and every deployment with RadBuildCtx::max_enc_patches 0.
     * `encoder_name` is a copy, as `drafter_name` is. */
    RadEncoderDecl encoder{};
    std::string    encoder_name;
    /* The audio encoder, the second a program may declare (RAD_MM_AUDIO). */
    RadEncoderDecl audio_encoder{};
    std::string    audio_encoder_name;
    /* The declared image generator (rad_declare_generator); `layout` 0 when none. Its strings and
     * fixed schedule point at the copies in `gen_str`, not plugin storage. A generator program has
     * no logits and no pooled vectors. */
    RadGeneratorDecl generator{};
    struct GenStrings {
        std::string name, tmpl_text, tmpl_edit, tmpl_image, tmpl_image_sep, drop_prefix,
                    drop_prefix_edit, tmpl_transparent, default_negative;
        bool        has_default_negative = false;
        std::vector<double> sigmas;
    } gen_str;
    bool is_generator() const { return generator.layout != 0; }
    /* The declared audio generator (rad_declare_audio_generator); `max_lanes` 0 when none. Its
     * strings point at `agen_str`, as the image generator's do at `gen_str`. */
    RadAudioGenDecl audio_gen{};
    struct AudioGenStrings {
        /* "" for an absent template; tmpl_ref and ref_item RadAudioGenDecl's references */
        std::string name, tmpl, tmpl_plain, neg_tmpl, tmpl_ref, ref_item;
        std::string tmpl_ref_instruct, neg_tmpl_ref;
        std::vector<std::string> voices;    /* rad_audio_voices */
    } agen_str;
    bool is_audio_generator() const { return audio_gen.max_lanes != 0; }
    /* What it makes (rad_audio_kind): RAD_AUDIO_SPEECH or RAD_AUDIO_MUSIC, 0 when not stated. */
    int32_t audio_kind = 0;
    /* rad_audio_voices: 1 when names beyond agen_str.voices are taken too. */
    int32_t audio_voice_free = 0;
    /* The declared video generator (rad_declare_video_generator); `max_lanes` 0 when none. */
    RadVideoGenDecl video_gen{};
    struct VideoGenStrings {
        std::string name, tmpl;
        std::vector<double> rungs;   /* RadVideoGenDecl::rungs; the declaration's pointer is null */
        std::vector<double> refine_rungs;
        std::string default_negative;
        /* RadVideoGenDecl::decoders, one name each, and their largest frames (0: max_area). */
        std::vector<std::string> decoders;
        std::vector<int64_t>     decoder_max_area;
    } vgen_str;
    bool is_video_generator() const { return video_gen.max_lanes != 0; }
    /* rad_video_long: all zero when not stated. */
    struct VideoLong {
        int64_t max_long_chunks = 0;
        int32_t long_overlap_chunks = 0;
        int32_t keyframes_with_refs = 0;
    } video_long;
    /* rad_video_enc_image_side: 0 when not stated (use video_gen.max_enc_side). */
    int64_t video_enc_image_side = 0;
    uint32_t video_samplers = 0;   /* rad_video_samplers: 0 when not stated */
    /* The image or video generator's recommended ranges (rad_gen_recommend): min_steps 0 when
     * none were stated, the guidance pair negative when none was. */
    struct GenRecommended {
        int64_t min_steps = 0, max_steps = 0;
        double  min_cfg = -1.0, max_cfg = -1.0;
    } gen_recommended;
    /* The declared shape generator (rad_declare_shape_generator); `max_lanes` 0 when none. Its
     * name points at `sgen_name`. */
    RadShapeGenDecl shape_gen{};
    std::string     sgen_name;
    bool is_shape_generator() const { return shape_gen.max_lanes != 0; }
    /* The declared image filter (rad_declare_image_filter); `scale` 0 when none. Its name points
     * at `filt_name`. */
    RadImageFilterDecl filter{};
    std::string        filt_name;
    bool is_image_filter() const { return filter.scale != 0; }
    /* A native restoration engine (rad_declare_restoration), served as an image filter. */
    RadRestorationDecl restoration{};
    bool is_restoration() const { return restoration.output != RAD_NULL_HANDLE; }
    /* Driven by passes, not token steps: any generator, the image filter and restoration. */
    bool is_pass_driven() const {
        return is_generator() || is_audio_generator() || is_video_generator() ||
               is_shape_generator() || is_image_filter() || is_restoration();
    }

    /* Two arenas, because a host-site activation cannot index device memory. The buffer plan
     * colours each domain separately (transients share storage only within a domain), so each is
     * a high-water mark in its own offset space and BufferInfo::arena_offset is relative to the
     * arena of the buffer's declared domain. Both are sized for max_tok, the worst step (spec
     * §3.1). */
    int64_t arena_bytes = 0;         /* RAD_DOMAIN_DEVICE */
    /* Start of the device arena's transients. PERSIST and DERIVED buffers sit below, at the same
     * offset at every step size; above is what a smaller step packs smaller
     * (core/build/rad_bufplan.cpp, plan_level). */
    int64_t arena_fixed_bytes = 0;
    /* The prefill staging region, above every planned buffer: where a full-size step copies a
     * routed layer's non-resident experts ahead of the layer (core/place/stager.h). Sized by the
     * VRAM budget and appended by the engine; part of the arena top that smaller levels lend to
     * the expert slab. -1 / 0 when absent. */
    int64_t arena_stage_off = -1;
    int64_t arena_stage_bytes = 0;
    int64_t host_arena_bytes = 0;    /* RAD_DOMAIN_HOST */
    int64_t scratch_bytes = 0;       /* the largest single kernel scratch requirement */
    /* Scratch regions of that size in the arena, one per lane. Kernels on one stream share a
     * region safely through in-order launch; a second lane is a second stream and needs its own.
     * Two when the architecture declared a buffer rad_buf_concurrent. */
    int32_t scratch_regions = 1;
    /* Region 1's size when there are two: the largest device scratch of an op the second lane may
     * issue. By Ctx::lane1_'s rule 3 such an op touches only rad_buf_concurrent buffers, so an op
     * with any other transient buffer never runs there; one naming no transient buffer counts.
     * At most scratch_bytes; -1 (a program not built by the Builder) means scratch_bytes. */
    int64_t scratch_bytes_lane1 = -1;
    /* The second lane's window (rad_lane1_window_begin): the first and last op handle lane 1 may run;
     * -1 when the architecture declared none (concurrent buffers then live for the whole program). */
    int32_t lane1_w0 = -1, lane1_w1 = -1;

    /* Everything that resolved to nothing, reported whole rather than stopping at the first
     * failure (spec §3.1). Structured because the domains are reported differently: a device miss
     * is a hole a request can hit and gets its own line; a host miss only removes a placement
     * option and gets one line per op, not per band. Otherwise a deep model at tp2 prints
     * thousands of expected lines that hide a real device hole. */
    struct Miss {
        std::string op;
        std::string geom;         /* the band's display geometry */
        std::string span;         /* the band, as Band::span */
        std::string why;
        int         domain = 0;   /* RAD_DOMAIN_DEVICE | RAD_DOMAIN_HOST */
        int32_t     index = 0;    /* the instance that missed (OpInfo::index): bands are its own */
        std::string line() const; /* "op  geometry  [domain] -> why", the full-detail rendering */
    };
    std::vector<Miss> misses;
    /* The device misses a request can hit, in `misses` order: device bands no kernel serves and no
     * host kernel stands in for. On the host backend a host kernel for the band stands in, since
     * every op without a device row runs on the host (Ctx::bind_ops). On a card it stands in only
     * for an op with weights and no buffer in the card's arena, because the planner moves an op
     * to the host by placing its weights there and a host kernel cannot read VRAM; attention over
     * a VRAM cache and an image filter's convolution over its arena are the cases that matter.
     * Shared by the engine's startup refusal and the tools that count holes. */
    std::vector<const Miss*> device_holes(bool host_backend) const;

    /* One per kernel instantiation that rad-tune would benchmark (spec §15). `info` is the
     * kernel's row, so the tuner can read the RadTunable axes, their legal values and the validity
     * predicate; plugins outlive the Program, so the pointer stays valid. `geom` is what a launch
     * receives and carries the selector's axis defaults, which the tuner overrides per candidate
     * with set_i. `geom_key` is the instantiation without them (tunecache.h's spelling) and is the
     * cache key, because the selector looks up before it knows the choice. */
    struct TuneRequest {
        std::string          kernel, plugin;
        Geometry             geom;
        std::string          geom_key;
        const RadKernelInfo* info = nullptr;
        /* The instance init() made for this instantiation, null for a kernel with no init. A
         * collective's launch reaches its peer bundle (scratch, flags, sequence counters) only
         * through it. It belongs to the rank this Program was declared for, and the Registry that
         * made it must outlive the launch (spec §1, §15). */
        void*                instance = nullptr;
    };
    std::vector<TuneRequest> tune_requests;

    WeightInfo* weight(rad_weight h) { return h && h < weights.size() ? &weights[h] : nullptr; }
    BufferInfo* buffer(rad_buf h)    { return h && h < buffers.size() ? &buffers[h] : nullptr; }
    OpInfo*     op(rad_op h)         { return h && h < ops.size()     ? &ops[h] : nullptr; }

};

/* The kernel whose layout hook settled `w`'s stored form, or null when it is stored as is or
 * widened. */
inline const RadKernelInfo* weight_layout_kernel(const Program& prog, const WeightInfo& w) {
    if (w.identity || w.widen || w.lay_op < 0 || (size_t)w.lay_op >= prog.ops.size()) return nullptr;
    const OpInfo& op = prog.ops[(size_t)w.lay_op];
    if (w.lay_band < 0 || (size_t)w.lay_band >= op.bands.size() || w.lay_dom < 0 ||
        w.lay_dom >= RAD_N_DOMAINS)
        return nullptr;
    const KernelRow* row = op.bands[(size_t)w.lay_band].dom[w.lay_dom].row;
    return row ? row->info : nullptr;
}

/* Whether the file tier can serve `w` by relayouting it on every read, as the loader does once
 * for a resident weight: whole planes (no shard at a world above one, so each plane is one range
 * of the container), not widened/narrowed/reordered, and a kernel that relayouts. */
inline bool weight_file_relaid(const Program& prog, const WeightInfo& w, int world_size) {
    if (w.identity || w.widen || w.narrow || !w.row_order.empty()) return false;
    if (w.decl.shard != RAD_SHARD_NONE && world_size > 1) return false;
    if (w.n_sel <= 0 || w.n_sel > RAD_ENC_MAX_PLANES) return false;
    const RadKernelInfo* ki = weight_layout_kernel(prog, w);
    return ki && ki->relayout;
}

/* ================================================================== requests */

/* Where prefix-cache KV went when the cache gave it up, and why (PrefixCache::Stats::drop,
 * radiance:kv_dropped_tokens_total). kDropVram and kDropHost lose the KV; kDropToHost only moves
 * it off the card. */
enum DropFrom : int { kDropVram = 0, kDropToHost, kDropHost, kDropFroms };
enum DropWhy  : int { kDropPressure = 0, kDropReserve, kDropTtl, kDropRelease, kDropDead,
                      kDropReset, kDropWhys };
inline const char* drop_from_name(int f) {
    static const char* const n[] = { "vram", "vram_to_host", "host" };
    return f >= 0 && f < kDropFroms ? n[f] : "?";
}
inline const char* drop_why_name(int w) {
    static const char* const n[] = { "pressure", "reserve", "ttl", "release", "dead", "reset" };
    return w >= 0 && w < kDropWhys ? n[w] : "?";
}

enum class ReqState { Waiting, Running, Preempted, Finished, Failed, Cancelled };

/* A chat reply's reasoning block by token id, so the engine can count and close it without
 * detokenising; the reply parser reads the same block as text (core/text/chatparse.h). It exists
 * when the parser's markers fit the token sequences below.
 * Without a known close the reasoning is still split out as text, but is not
 * counted and cannot carry a budget.
 *
 * The block starts the reply: open from the first token when the generation prompt opened it
 * (`starts_open`), or opened by `open` as the first token; the first `close` ends it. A reply that
 * starts any other way has no block. */
struct ReasoningSpan {
    static constexpr int kMaxSeq = 8;
    int32_t open = -1;            /* the token a reply opens its own block with; -1 for none */
    int32_t close = -1;           /* the token that ends the block; -1: no countable block */
    bool    starts_open = false;  /* the generation prompt left the reply inside the block */
    /* A message header the reply writes before `open` (Inkling 2's <|message_model|>): passed
     * over, not counted, while the reply has not yet opened its block; -1 for none. */
    int32_t frame = -1;
    /* Optional multi-token BPE sequences (for tokenizers where <think>/</think> are multiple BPE
     * tokens). When n_close > 1, open_seq/close_seq govern matching and sequential force-close;
     * open_alt_last / close_alt_last match the newline-merged final token (e.g. ">\n"). */
    int32_t open_seq[kMaxSeq]  = {};
    int32_t close_seq[kMaxSeq] = {};
    uint8_t n_open  = 0;
    uint8_t n_close = 0;
    int32_t open_alt_first = -1;  /* leading space merged into the first opener token */
    int32_t open_alt_last  = -1;
    int32_t close_alt_last = -1;
    bool known() const { return close >= 0 || n_close > 0; }
};

/* Bounds on a reasoning block's body. A negative maximum is unbounded. */
struct ThinkingTokenRange {
    int32_t min_tokens = 0;
    int32_t max_tokens = -1;
};

/* A reply's position relative to its ReasoningSpan, advanced one emitted token at a time. Shared
 * by the server's count and the sampler's budget so both agree where the block ends. */
struct ReasoningCount {
    enum State : uint8_t { Lead, Think, Done };
    State   st = Lead;
    int64_t tokens = 0;           /* reasoning tokens: the markers the reply wrote, and the body */
    int64_t body = 0;             /* the tokens between the markers, which a budget limits */
    uint8_t open_pos = 0;
    uint8_t close_pos = 0;

    void start(const ReasoningSpan& s) {
        st = !s.known() ? Done : s.starts_open ? Think : Lead;
        tokens = body = 0;
        open_pos = close_pos = 0;
    }
    void push(const ReasoningSpan& s, int32_t tok) {
        if (st == Lead) {
            if (s.n_open > 1) {
                if (open_pos == 0 && s.frame >= 0 && tok == s.frame) return;
                const bool last = (open_pos + 1 == s.n_open);
                const bool match = (tok == s.open_seq[open_pos]) ||
                                   (open_pos == 0 && s.open_alt_first >= 0 && tok == s.open_alt_first) ||
                                   (last && s.open_alt_last >= 0 && tok == s.open_alt_last);
                if (match) {
                    ++open_pos;
                    if (open_pos == s.n_open) {
                        tokens += s.n_open;
                        st = Think;
                    }
                } else {
                    open_pos = 0;
                    st = Done;
                }
            } else {
                if (s.open >= 0 && tok == s.open) { st = Think; ++tokens; }
                else if (s.frame >= 0 && tok == s.frame) {}   /* the header before the opener */
                else st = Done;
            }
        } else if (st == Think) {
            ++tokens;
            if (s.n_close > 1) {
                const bool last = (close_pos + 1 == s.n_close);
                const bool match = (tok == s.close_seq[close_pos]) ||
                                   (last && s.close_alt_last >= 0 && tok == s.close_alt_last);
                if (match) {
                    ++close_pos;
                    if (close_pos == s.n_close) {
                        st = Done;
                    }
                } else {
                    uint8_t next_pos = 0;
                    for (uint8_t len = close_pos; len >= 1; --len) {
                        if (s.close_seq[len - 1] != tok) continue;
                        bool prefix_ok = true;
                        for (uint8_t j = 0; j + 1 < len; ++j) {
                            if (s.close_seq[j] != s.close_seq[close_pos - len + 1 + j]) {
                                prefix_ok = false;
                                break;
                            }
                        }
                        if (prefix_ok) { next_pos = len; break; }
                    }
                    body += (int64_t)(close_pos + 1) - (int64_t)next_pos;
                    close_pos = next_pos;
                }
            } else {
                if (tok == s.close) st = Done;
                else ++body;
            }
        }
    }
    int32_t next_close(const ReasoningSpan& s) const {
        if (s.n_close > 1) {
            const uint8_t k = close_pos < s.n_close ? close_pos : 0;
            if (k + 1 == s.n_close && s.close_alt_last >= 0) return s.close_alt_last;
            return s.close_seq[k];
        }
        return s.close;
    }
    bool inside() const { return st == Think; }
    bool opening() const { return st == Lead && open_pos > 0; }
};

/* Most alternatives one token's logprobs may carry: OpenAI's top_logprobs bound; larger requests
 * are refused. The sampler's `sample_logprobs` is one wider (Sampler::kLpK) for the
 * split-vocabulary gather; the extra pair is never reported. */
static constexpr int RAD_MAX_LOGPROBS = 20;

/* One emitted token's log-probability under the raw distribution (logits before any penalty,
 * temperature, mask or cut), and its `n_top` most likely alternatives in descending order, ties to
 * the lower id. This is OpenAI's `logprobs` and llama-server's `n_probs`. `token` -1 means the
 * logprobs could not be computed (no finite logit in the row); the scheduler fails the request. */
struct TokenLogprobs {
    int32_t token = -1;
    float   logprob = 0.0f;
    int32_t n_top = 0;
    int32_t top_id[RAD_MAX_LOGPROBS] = {};
    float   top_lp[RAD_MAX_LOGPROBS] = {};
};

struct SamplingParams {
    float  temp = 1.0f;
    int    top_k = 0;                /* 0 = the 1024-candidate width */
    float  top_p = 1.0f;
    float  min_p = 0.0f;
    float  typical_p = 1.0f;
    float  rep_penalty = 1.0f;
    float  freq_penalty = 0.0f;
    float  pres_penalty = 0.0f;
    int    penalty_last_n = 64;
    float  dry_multiplier = 0.0f;
    float  dry_base = 1.75f;
    int    dry_allowed_length = 2;
    int    dry_penalty_last_n = -1;
    float  xtc_probability = 0.0f;
    float  xtc_threshold = 0.1f;
    /* Temperature after the cuts: top-p, min-p, typical and XTC read the distribution at
     * temperature 1 and the pick draws at `temp`. This is llama.cpp's order; the default is
     * vLLM's (temperature first). A request selects it with `samplers`. */
    bool   temp_last = false;
    /* Logprobs: -1 is none; 0..RAD_MAX_LOGPROBS returns every emitted token's logprob and that
     * many alternatives. Works under speculation: each verified position is its own row, and an
     * accepted draft is the token the target drew there. */
    int    n_probs = -1;
    uint64_t seed = 0;
    bool   greedy() const { return top_k == 1 || temp <= 0.0f; }
    std::string grammar;             /* GBNF, or "" */
    std::vector<std::string> dry_seq_breakers;

    /* Bounds on the reasoning block's body. Before the minimum the close token is suppressed; at
     * the maximum the sampler masks every position still inside the block to `reasoning.close`.
     * Bounds need a known span; the server refuses them otherwise. */
    ReasoningSpan reasoning;
    int32_t       thinking_min_tokens = 0;
    int32_t       thinking_budget = -1;

    /* A lazy grammar constrains nothing until a trigger fires. That is the only way to enforce a
     * tool-calling template: free prose until the model starts a call, grammar-shaped after. Treat
     * a lazy grammar as non-lazy and a request with `tools` can only emit a tool call. Trigger
     * types are common_grammar_trigger_type's, as ints because this header does not include the
     * lift: 0 token, 1 word, 2 pattern, 3 pattern-full. The sampler resolves words and tokens to
     * vocabulary ids. */
    struct GrammarTrigger { int type = 0; std::string value; };
    bool                        grammar_lazy = false;
    std::vector<GrammarTrigger> grammar_triggers;
    /* A lazy grammar does not see the reply while its reasoning block (`reasoning`) is open, so a
     * trigger word written while thinking (a call quoted in the reasoning) arms nothing, as in
     * llama.cpp's sampler. Set by the server for a reply format that holds a call opener in an
     * open block until the block's fate is known (ReplyParser::holds_calls_in_reasoning). */
    bool                        grammar_after_reasoning = false;

    /* Text the grammar has already seen: a chat template's grammar describes the whole assistant
     * turn, generation prompt included, but those bytes are in the prompt rather than in what is
     * about to be sampled. See GrammarSpec::prefix in core/sample/grammar.h. */
    std::string                 grammar_prefix;

    /* `grammar` compiled by the admitting thread (core/sample/gbnf.h, gbnf_compile). Building the
     * mask plan takes tens to hundreds of milliseconds, and the sampler starts requests on the
     * scheduler thread where every other request's step waits; held here, starting is a lookup.
     * Null for a request not admitted through the server; the sampler then compiles. */
    std::shared_ptr<const GbnfProgram> grammar_program;

    /* The control vector (core/cvec.h): whether this request's steps project the vector found for
     * this deployment out of the residual stream. The server sets it from the request's
     * `control_vector` field, or from the deployment's runtime default when the request names
     * none. A deployment with no vector refuses `true` at admission. */
    bool   use_control_vector = false;
    /* The windowed no-repeat-ngram ban (core/sample/sampler.h, `sample_ngram_ban`): a token that
     * would complete an `ngram_ban_n`-gram already present in the last `ngram_window` tokens of
     * the sequence is banned. `ngram_ban_n` 0 is off, the default; `ngram_window` <= 0 searches
     * the whole staged history (the un-windowed processor). Unlimited-OCR's generation_config
     * asks for 35 and 128 (the model card's document mode uses 1024). */
    int    ngram_ban_n = 0;
    int    ngram_window = 0;
    /* The ids exempt from that ban: the reference processor's whitelist
     * (SlidingWindowNoRepeatNgramProcessor's `whitelist_token_ids`, whose set is removed from
     * the banned set after it is built -- modeling_unlimitedocr.py:359,379). Global token ids,
     * duplicates ignored. Empty (the default) is off: the ban is then bit-identical to the
     * no-whitelist form. */
    std::vector<int32_t> ngram_whitelist;
    /* Token ids this request never samples (generation_config.json's suppress_tokens: Gemma 4's
     * end-of-image and end-of-audio markers). Global ids, duplicates ignored; empty is off. The
     * sampler takes them out of the row as it does a grammar's mask. */
    std::vector<int32_t> suppress_tokens;
};

/* Raw logits at chosen vocabulary ids at the prompt's last position, for a caller that answers
 * from a distribution over a few tokens (/v1/systemone). The caller fills `tokens` before
 * submission; the engine writes `logits` in the same order, from the row before the sampler
 * touches it, before the sink finishes. Read only after a successful finish. Shared so the result
 * outlives a caller that left mid-step. */
struct TokenScores {
    std::vector<int32_t> tokens;
    std::vector<float>   logits;
};

struct KVParcel;   /* core/mem/parcel.h */

struct Request {
    uint64_t             id = 0;
    /* The runtime LoRA adapter this request runs with (core/lora/): its slot in the adapter pools,
     * -1 for the base model, and the uid of the load that slot held at admission. The prefix cache
     * keys on the uid, so a reload under the same name starts cold. */
    int32_t              lora_slot = -1;
    uint64_t             lora_uid = 0;
    /* With --control-vector-slots, which slot's directions a projected request
     * (SamplingParams::use_control_vector) takes (core/cvec.h, CvecSlots::Lease): the first
     * element of its block in the table, the hash of the block's bytes, which keys its
     * prefix-cache blocks, and the claim that keeps the block from being written. The scheduler
     * drops the claim when it closes the request; the salt stays. All zero without slots. */
    int32_t              cvec_offset = 0;
    uint64_t             cvec_salt = 0;
    bool                 cvec_add = false;
    std::shared_ptr<void> cvec_hold;
    /* Optional second stacked control-vector slot (applied right after pass 1 on every steered
     * layer, e.g. project refusal then add style). Only valid with --control-vector-slots. */
    bool                 cvec_on2 = false;
    int32_t              cvec_offset2 = 0;
    bool                 cvec_add2 = false;
    std::shared_ptr<void> cvec_hold2;
    /* Per-request reasoning_effort (e.g. "low", "medium", "high") for think_exit_by_effort;
     * empty falls back to server-global Config::reasoning_effort. */
    std::string          reasoning_effort;
    /* True when the request supplied non-empty `tools`; used by CAST to bypass Answer-phase
     * (phase 4) expert steering while keeping <think>-phase (phase 2/3) steering active. */
    bool                 has_tools = false;
    std::vector<int32_t> prompt;
    std::vector<int32_t> output;
    SamplingParams       sp;

    /* Incremental ReasoningCount watermark over output[0..rc_synced_), avoiding O(L) per-step
     * output rescans in CAST and think-exit staging. */
    mutable ReasoningCount rc_cache_{};
    mutable size_t         rc_synced_ = 0;
    mutable bool           rc_valid_ = false;
    mutable ReasoningSpan  rc_span_{};
    mutable int32_t        rc_tok0_ = 0;
    mutable int32_t        rc_tok_last_ = 0;

    ReasoningCount reasoning_at(size_t upto) const {
        if (upto > output.size()) upto = output.size();
        auto span_same = [](const ReasoningSpan& a, const ReasoningSpan& b) {
            if (a.open != b.open || a.close != b.close || a.frame != b.frame ||
                a.starts_open != b.starts_open || a.n_open != b.n_open ||
                a.n_close != b.n_close || a.open_alt_first != b.open_alt_first ||
                a.open_alt_last != b.open_alt_last || a.close_alt_last != b.close_alt_last)
                return false;
            for (uint8_t i = 0; i < a.n_open && i < ReasoningSpan::kMaxSeq; ++i)
                if (a.open_seq[i] != b.open_seq[i]) return false;
            for (uint8_t i = 0; i < a.n_close && i < ReasoningSpan::kMaxSeq; ++i)
                if (a.close_seq[i] != b.close_seq[i]) return false;
            return true;
        };
        const bool same_span = rc_valid_ && span_same(rc_span_, sp.reasoning);
        if (same_span && rc_synced_ <= upto &&
            (rc_synced_ == 0 ||
             (output[0] == rc_tok0_ && output[rc_synced_ - 1] == rc_tok_last_))) {
            if (rc_cache_.st != ReasoningCount::Done) {
                for (size_t i = rc_synced_; i < upto; ++i) {
                    rc_cache_.push(sp.reasoning, output[i]);
                    if (rc_cache_.st == ReasoningCount::Done) break;
                }
            }
            rc_synced_ = upto;
            if (upto > 0) {
                rc_tok0_ = output[0];
                rc_tok_last_ = output[upto - 1];
            }
            return rc_cache_;
        }
        ReasoningCount rc;
        rc.start(sp.reasoning);
        for (size_t i = 0; i < upto; ++i) {
            rc.push(sp.reasoning, output[i]);
            if (rc.st == ReasoningCount::Done) break;
        }
        if (!same_span || output.size() < rc_synced_ || upto >= rc_synced_) {
            rc_cache_ = rc;
            rc_synced_ = upto;
            rc_span_ = sp.reasoning;
            rc_valid_ = true;
            if (upto > 0) {
                rc_tok0_ = output[0];
                rc_tok_last_ = output[upto - 1];
            }
        }
        return rc;
    }
    int32_t              max_tokens = 0;
    std::vector<std::string> stop;
    /* Generate past the end-of-text token, up to max_tokens, so the output length is fixed (for
     * example in a steady-state decode measurement). Only the EOS token is ignored: `stop` strings
     * and max_tokens still end the request, as in vLLM. */
    bool                 ignore_eos = false;
    int                  priority = 0;
    bool                 stream = false;

    ReqState             state = ReqState::Waiting;
    int32_t              n_computed = 0;      /* prompt tokens already in the KV */
    int32_t              n_cached = 0;        /* of those, how many came from the prefix cache */
    std::vector<int32_t> blocks;              /* per KV group, flattened by group offset */
    int32_t              state_slot = -1;     /* linear/conv state slot */

    /* The prompt's media, null for text (core/mm): each item's patches, where its token run sits
     * in `prompt`, the rotary layout those runs give, and after the encoder runs, the rows that
     * replace the placeholders' embeddings. */
    std::shared_ptr<mm::PromptMedia> media;

    int32_t              n_draft = 0;         /* speculative window this step */
    /* The proposal itself: Sampler::build_step walks a constraining grammar over these tokens to
     * mask each draft position, then rewinds. Points into the scheduler's array for this request
     * (SchedReq owns this Request, so it outlives it) and is written alongside n_draft. Null when
     * n_draft is 0. */
    const int32_t*       draft = nullptr;
    /* A tree drafter's parents for `draft` (StepEntry::draft_parent): draft[j]'s parent node,
     * 0 the bonus token. Null for a chain. The sampler reads each row's ancestors from it. */
    const int32_t*       draft_parent = nullptr;
    /* The draft is a SuffixDecoding chain (--draft-suffix, sched/suffix.h): copied from the
     * sequence's own history, not drawn from the head's law. The coupled sampler binds no state to
     * its rows, whatever stale states the head's own draft for the same positions left. */
    bool                 draft_suffix = false;
    bool                 draft_ngram  = false;
    int32_t              n_accepted = 0;      /* from the previous verify */

    /* Whether this request may be speculated on. Written by the engine after every step, read by
     * the scheduler when sizing the next. Only a currently constraining grammar clears it: the
     * mask at draft position i depends on which of 0..i-1 were accepted, which the host automaton
     * cannot know before the verify. A lazy grammar clears it only once its trigger fires.
     *
     * Temperature does not clear it: acceptance compares against the token the target itself
     * drew, and each verified position has its own RNG coordinate (Engine::collect_step).
     *
     * A flag rather than a call because two drafters and an n-gram fallback inside step() must all
     * obey it; the fallback fills any proposal the others left empty. */
    bool                 may_speculate = true;
    /* Whether may_speculate can change at a commit, which only a non-rewindable grammar causes. A
     * step issued ahead is sized before the preceding commit, so the scheduler issues ahead only
     * when this is set. Written when the sampler starts the request
     * (Sampler::speculation_fixed); false until then. */
    bool                 speculation_fixed = false;

    /* A logits row at every prompt position, not only the last: each trunk step carrying this
     * prompt names all its tokens in `out_ids` after the sampler's rows, and the engine hands them
     * to the KL scorer (core/kld.h). Set only in --kld mode, which sizes the logits buffer for
     * it. */
    bool                 score = false;

    /* End of a prefix other requests will start from, in prompt tokens; 0 for none. With linear
     * state, a prefix hit resumes from a state checkpoint, written only on the checkpoint interval
     * and at a long prompt's tail. The scheduler ends a prefill chunk here (rounded down to its
     * quantum) and writes a checkpoint (Scheduler::plan_chunk), so following requests reuse the
     * whole head. /v1/systemone sets it on the first of several questions over one state. */
    int64_t              checkpoint_at = 0;
    /* Where this prompt's rendered chat history ends, in prompt tokens: the template's generation
     * prompt (the assistant prefix, and whatever a template puts before it, such as a reasoning
     * effort block) follows it. 0 when unknown. The next turn of the conversation renders the same
     * history and replaces the generation prompt with the reply, so it diverges from this prompt
     * exactly here. Under --prefix-resume nearest the scheduler snapshots the linear state here
     * (rounded down to its quantum) in place of the prompt's tail snapshot, which lies past that
     * point (Scheduler::plan_chunk). Set by the server for a chat request
     * (oai.cpp chat_history_end). */
    int64_t              history_end = 0;

    /* Non-null: read the raw logits at these ids at the prompt's last position (TokenScores).
     * The request still samples the one token max_tokens allows; the caller discards it. */
    std::shared_ptr<TokenScores> token_scores;

    /* Words the plugin reads on the step that samples the prompt's first token
     * (RadBatch::plugin_words): word 0 is the engine's, the rest the caller's. At most
     * Program::plugin_words of them, which the server checks before submission; clef's are laid
     * out by abi/rad_clef.h. Empty for every other request. */
    std::vector<int32_t> plugin_words;

    /* An embedding request: the whole prompt in one step, never split (a bidirectional encoder
     * cannot take half its input), finished at that step with its pooled vector in the sink
     * (Sink::embedding). Nothing is generated. Only an embedding program (rad_declare_pooled)
     * serves these, and it serves nothing else. */
    bool                 embed = false;

    /* The client's conversation id (OpenRouter's `session_id`), "" when absent. A label for the
     * prefix cache's session on /sessions and the dashboard; it does not affect serving. */
    std::string          session_label;

    /* Disaggregated prefill (docs/DISAGG.md): a prompt computed by one engine and generated from
     * by another engine of the same model, the KV crossing in a parcel (core/mem/parcel.h).
     *
     * `parcel_out`: this request only prefills. Its prompt is the prefix to hand over, a whole
     * number of cache entries. Once computed, the request keeps its blocks while the engine copies
     * them and the state behind them into the parcel (Engine::export_tick), and then finishes
     * with reason "handoff" and nothing generated: the token its last step samples is dropped,
     * and no step is issued ahead of it, which would advance the state the parcel must hold.
     *
     * `parcel_in`: the first parcel_in->n_tokens tokens of this prompt are in the parcel. The
     * admission scatters them into this engine's pool and indexes them in its prefix cache, so
     * the lookup that follows finds a hit ending there. A parcel that cannot be used (another
     * layout, no room) is ignored and the prompt is computed here. */
    std::shared_ptr<KVParcel> parcel_out;
    std::shared_ptr<KVParcel> parcel_in;

    std::string          finish_reason;
    void*                sink = nullptr;      /* the server's per-request stream sink */
};

/* ================================================================== engine config */

/* --p2p: whether the collectives use the cards' peer access. */
enum { RAD_P2P_AUTO = 0, RAD_P2P_ON = 1, RAD_P2P_OFF = 2 };

struct Config {
    std::string model;                 /* path to the .rad, or a Hugging Face repo id (hf_model.h) */
    LoraConfig  lora;                  /* --lora, --max-loras, --max-lora-rank, --lora-target-modules */
    std::string download_dir;          /* where a repo id is fetched to; empty = the XDG cache */
    std::string model_revision;        /* --model-revision: the hub revision a repo id fetches;
                                          empty = the repo's moving default branch */
    std::string radiance_home;
    std::vector<std::string> kernel_hierarchy;   /* ordered; first wins */

    int   tp = 1;
    /* The tensor-parallel wire, a deployment choice. 1 is the exact bf16 all-reduce. 0 accepts a
     * lossy wire: at two ranks libr4d sends a Walsh-Hadamard-rotated 6-bit payload (6 bits per
     * element plus a bf16 scale per 64) instead of 16 bits per element, 2.4x fewer bytes over
     * PCIe. The received sum then differs undetectably, hence a named flag, not a heuristic. */
    int   tp_wire_exact = 1;          /* --tp-wire exact|wht6 */
    int   shard_trunk = 0;            /* --shard-trunk auto|on|off: 0 auto, 1 on, -1 off */
    int   shard_attn = 0;             /* --shard-attn auto|on|off: 0 auto, 1 on, -1 off */
    /* --tp-attn-split heads|rows: 1 runs a prefill-sized step's attention by rows over the ranks
     * (RadBuildCtx::tp_attn_rows). Not bit-identical to the head split, so heads is the default. */
    int   tp_attn_rows = 0;
    /* --weight-prefetch on|off: off declares none of the plugin's weight reads beside the
     * collectives (RadBuildCtx::weight_prefetch_off), for an engine that shares its cards with
     * another server, where the second lane's read costs a queue switch every decode step. */
    bool  weight_prefetch = true;
    /* --prefill-staging on|off: on (default) copies a prefill step's pooled experts into the
     * arena's ring before the GEMMs that read them; off reads them in place over the link instead
     * and returns the staging ring VRAM to resident experts. */
    bool  prefill_staging = true;
    /* --row-prefetch: read a host gather's table rows on the mapped tier ahead of or beside its
     * kernel (runtime/rowprefetch.h); CtxDesc::row_prefetch. */
    bool  row_prefetch = true;
    /* Smallest all-reduce message, in KiB, that the lossy wire compresses; smaller ones are sent
     * exact. Compression pays only when the transfer is bandwidth-bound: a decode step's handful
     * of residual rows costs more to rotate than it saves, while a prefill chunk is far larger.
     * Decode message size scales with batch size; 128 KiB is the smallest floor that compresses
     * every message that benefits while keeping single-sequence decode exact. */
    int64_t tp_wire_min_kb = 128;     /* --tp-wire-min-kb */
    /* How the collectives reach the other cards. Auto takes the P2P kernels only if the driver
     * reports peer access for every ordered pair of the ranks' cards. `off` forces the
     * host-mailbox collectives, for boards where the driver says yes but peer traffic is broken or
     * slower. `on` forces P2P and stops startup naming the refused pairs instead of falling
     * back. */
    int   p2p = RAD_P2P_AUTO;         /* --p2p auto|on|off */
    int64_t max_tok = 2048;            /* --max-num-batched-tokens */
    /* --busy-prefill-chunk: how much of a step a prefill chunk may take when other work is
     * pending in it (decode rows, another prefill, a request waiting for admission). -1 = auto:
     * leave those their rows plus a share for admission, but keep at least the smallest pass the
     * prefill stager arms for. 0 = off: the chunk takes every token the step has left. N > 0: cap
     * the chunk at N tokens on such a step. See Scheduler::step, docs/GUIDE.md. */
    int64_t busy_prefill_chunk = -1;
    double  prefill_interleave_share = 0.25;   /* --prefill-interleave auto[:SHARE] */
    /* Whether --prefill-interleave was given. Not given, engine bring-up serves auto:0.25
     * (decode-only steps for a quarter of a chunk step's time) except under --deterministic,
     * in KL mode and for a generator; the Config default 0 is what a Scheduler built directly
     * (tests) gets. */
    bool    prefill_interleave_set = false;
    /* Optional cap on a long prefill's chunk at N tokens while other requests exist. The
     * effective cap is max(N, token budget / eligible requests), so a lone prefill still gets
     * the whole budget. 0 is off; internal tuning only. */
    int64_t long_prefill_token_threshold = 0;
    int64_t prefill_interleave = 0;    /* decode-only steps between chunks;
                                        * -1 auto (Scheduler::interleave_steps) */
    /* Optional soft duration target for a mixed prefill/decode step. The scheduler learns an
     * aggregate prefill-row cap from completed mixed steps; 0 keeps the fixed policy. Internal
     * tuning only. */
    int64_t mixed_step_target_ms = 0;
    /* Optional admission gate: a fresh prefill starts only when its whole prompt plus one
     * decode position fits beside every runner. Off admits the first chunk alone, which can
     * fill the pool and be preempted back to zero at the first decode step. Internal tuning. */
    bool prefill_room_gate = false;
    /* --preempt-wait-ms: how long a preempted prefill may wait for the whole-recompute gate
     * before the scheduler evicts cache blocks and preempts a lower-priority running request to
     * make room for it. 0 = fall back on the next step; default 5000 ms. */
    int64_t preempt_wait_ms = 5000;
    /* Admission order within one request priority. Serving defaults to Throughput, which takes
     * the request with the least prefill to do first (its prompt less what the prefix cache
     * holds, a host-tier restore counted at a fraction of a prefill), so cached sessions keep
     * decoding before cold ones evict them. Latency is arrival order (kept for Scheduler unit
     * tests). --sched-max-wait-ms bounds every request's wait; the wait restarts on preemption. */
    enum class SchedPolicy : uint8_t { Latency, Throughput };
    SchedPolicy sched_policy = SchedPolicy::Throughput;
    int64_t     sched_max_wait_ms = 120000;
    int64_t max_seqs = 256;
    int64_t max_ctx = 0;               /* 0 = the model's training context */
    /* --rope-scaling: "yarn:FACTOR[:ORIG]" writes YaRN over the checkpoint's own rotary keys (the
     * model card's extension past its trained context, no reconvert); "none" takes a checkpoint's
     * YaRN off; empty serves what the checkpoint says. Engine::apply_rope_scaling. */
    std::string rope_scaling;

    /* VRAM budget, derived from the card and printed in full before anything is allocated.
     * Spec §6 forbids a budget derived from free VRAM at startup, which moves with other
     * processes. This one is arithmetic on known numbers: the fixed card total, every non-pool
     * allocation computed from the program beforehand, and what the driver already holds,
     * measured. core/mem/vram_budget.cpp writes the result into the two fields below, so the
     * planner, KV manager and pool report read one number. Engine::plan derives each rank's copy
     * (rank_cfg_, docs/TP3.md §1), which that rank's pools and planner both read.
     *
     * No flag sets them; zero until the resolver runs. */
    int64_t vram_weights_mib = 0;
    int64_t vram_kv_mib = 0;
    int64_t gpu_headroom_mib = 96;     /* --gpu-headroom-mib, left unclaimed on every card */
    /* memory.card-headroom-mib, by card index: what that card keeps free in place of
     * gpu_headroom_mib (a card that drives a display). Set by the fleet; no flag sets it. */
    std::map<int, int64_t> card_headroom_mib;
    /* --gpu-memory-mib: claim this much of every card; 0 uses gpu_headroom_mib. Inverse of
     * headroom: N + headroom = the card, in MiB. Not with --gpu-headroom-mib. */
    int64_t gpu_memory_mib = 0;
    /* --kv-cache-dtype bf16|i8|i6r|i4r|fp8. i8 keeps K and V as int8 codes with one f16 scale each
     * per (token, head) (abi/rad_builder.h); it halves the per-token cost, most of the KV pool at
     * production context. i6r/i4r keep them rotated (a signed Hadamard) at 6 or 4 bits with one f16
     * scale each (abi/rad_kv_i4r.h), 1.5 head_dim + 4 and head_dim + 4 bytes a token and head; only
     * a plugin that asks for them serves them (rad_kv_cache_dtype_i4r), every other refuses them at
     * declare. fp8 is an E4M3 cache, served only where the plugin's probe says so
     * (RadArchProbe::kv_fp8_ok: GLM-5.3's latent attention; DeepSeek-V4.1's compressed latent
     * and index keys, which E4M3 entries hold exactly). i8, i6r, i4r and GLM-5.3's fp8 change the
     * model's output slightly, so the dtype is explicit and bf16 is the default. No "auto": it
     * would always resolve to bf16 and only add another name. */
    std::string kv_cache_dtype = "bf16";
    std::string state_cache_dtype = "f32";   /* --state-cache-dtype: f32 | f16 */
    /* --kv-resident N: tokens of the sparse attention group's context its VRAM ring holds
     * (docs/KV-STREAMING.md). 0 is off; a ring that covers `max_seqs x max_ctx` streams nothing; a
     * ring below kStreamFloorTokens or one decode step's selection is raised to it. */
    int64_t kv_resident = 0;
    /* --kv-host-tokens N: with --kv-resident, the tokens every sequence together keeps in the
     * streamed group's host mirror; its block ids, mirror, maps and stage, and the dense-read
     * floor beside it, are sized for N instead of max_seqs x max_ctx (kvstream_id_blocks). 0 is
     * that product. Refused below max_ctx plus one step; ignored without --kv-resident. */
    int64_t kv_host_tokens = 0;
    /* Derived: whether a group streams, set by kvstream_cap_probe before the pool is sized (a
     * streamed group's ceiling is its ring and stage, not its cache); the KV MiB rounding reads it. */
    bool kv_streams = false;
    /* A rank's pinned host pool for weights. --host-pool-mib states all the ranks' together and
     * config_parse divides it by --tp. */
    int64_t host_pool_mib = 0;
    int64_t host_headroom_mib = 4096; /* --host-headroom-mib: RAM left free for the system at startup */
    /* File tier for weights: what fits in neither the VRAM slab nor the pinned host pool is read
     * from the container with O_DIRECT ahead of the ops that read it (a scheduled unit by the
     * exact prefetch, a routed expert a routed layer at a time). Off by default because disk
     * paces the step, so an accidental spill makes the server orders of magnitude slower. */
    bool    weights_disk_tier = false;

    /* Copyless-resident experts: every movable expert keeps a host copy (a pool slot) for life,
     * seeded from the slab at load if resident, so a demotion is a copyless drop -- no D2H. The
     * planner charges both the slab and the host copy; the mover keeps the pool slot on promotion.
     * Off by default (the classic overflow pool). --copyless-residents. */
    bool    copyless_residents = false;

    std::string placement = "auto";    /* all_vram | layer_offload | expert_tiered | auto */
    /* --embedding-placement and --ngram-placement as given (see TablePlacement), and their
     * resolved values from Engine::plan before any rank plans (never Auto). The embedding defaults
     * to Ram; `embedding_placement_given` records whether the operator named it, because a named
     * tier that cannot be honoured stops the server, while the default falls back to the card with
     * the reason. */
    TablePlacement embedding_placement = TablePlacement::Ram;
    bool           embedding_placement_given = false;
    TablePlacement ngram_placement     = TablePlacement::Auto;
    /* --ngram-placement ram=DIR: the pinned n-gram copy is the file DIR/ngram-<id>.tab (a tmpfs),
     * mapped shared, so engines on separate cards hold one table. Empty: a private copy. */
    std::string    ngram_share_dir;
    /* --ngram-placement disk=DIR: the table is read from its own file, DIR/ngram-<id>.bin, filled
     * from the container at the first start, instead of from the container (a faster drive than
     * the model's). Empty: from the container. */
    std::string    ngram_disk_dir;
    TablePlacement embedding_resolved  = TablePlacement::Vram;
    TablePlacement ngram_resolved      = TablePlacement::Disk;
    /* Set by the resolver: pinned host MiB per rank for the token embedding when it resolves to
     * Ram, on top of host_pool_mib, so it never takes the experts' share and a dense model with no
     * pool still has room for it. */
    int64_t embedding_host_mib = 0;
    /* --vision-tower-placement: where encoder towers live. A tower is every weight declared
     * RAD_ACCESS_PER_REQUEST (the vision tower, and an audio encoder where present). Vram, the
     * default, keeps it on the card. Ram pins it in its own host memory, `tower_host_mib` per rank
     * on top of host_pool_mib like the embedding; the encoder reads it over the link once per
     * image, and its VRAM goes to the KV cache. Disk keeps them in the container: an encode reads
     * them into one pinned buffer every rank reads, and releases it afterwards (`tower_disk_mib`
     * is what that read needs, reported and never allocated at startup). */
    TablePlacement tower_placement = TablePlacement::Vram;
    TablePlacement tower_resolved  = TablePlacement::Vram;
    int64_t        tower_host_mib  = 0;
    int64_t        tower_disk_mib  = 0;
    /* The part of tower_host_mib whose units are replicated across TP ranks and read-only: rank 0
     * pins one shared copy and ranks 1..tp-1 reuse its device-mapped pointer. Each rank still pins
     * its own shard of a sharded tower unit. */
    int64_t        tower_shared_mib = 0;
    /* The pinned host pool one rank allocates: --host-pool-mib and the tables placed beside it. */
    int64_t host_pool_total_mib() const { return host_pool_mib + embedding_host_mib + tower_host_mib; }
    int64_t host_pool_total_mib_for_rank(int rank) const {
        return host_pool_mib + embedding_host_mib +
               (rank == 0 ? tower_host_mib : tower_host_mib - tower_shared_mib);
    }
    /* What every rank's encoder towers pin together. */
    int64_t tower_host_mib_all() const {
        return tower_host_mib + (int64_t)(tp - 1) * (tower_host_mib - tower_shared_mib);
    }
    bool    deterministic = false;
    /* --control-vector off|on. Without the flag (`disabled`) no vector is loaded: the program
     * declares no projection op, an off request costs the stock model's launches, and a request
     * that asks for one is refused by name. `off` loads the vector found for this container -- the
     * op is declared for its layers -- and starts requests off; `on` does the same with the request
     * default on. The graph is declared once, so this flag is the deployment's only decision about
     * whether the op exists at all; the value names the startup switch. */
    std::string control_vector = "disabled";
    /* --control-vector was given: without it, --control-vector-slots turns the feature on with
     * the default off. */
    bool control_vector_given = false;
    /* --control-vector-file PATH: load a model's control vector at this exact file, instead
     * of the one discovery finds for the container (sidecar, model dir, $RADIANCE_HOME/vectors).
     * An empty value reverts to auto-discovery. A file that does not load is refused at startup. */
    std::string control_vector_file;
    /* --control-vector-slots: 0 is the one vector found at startup; N holds N vectors on each
     * card, uploaded and replaced while serving (core/cvec.h, CvecSlots). */
    int control_vector_slots = 0;
    /* --control-vector-variant NAME: a second name for this model, listed as MODEL:NAME the way an
     * adapter is, whose requests run with the vector on whatever the default; the model's own name
     * keeps the default. Empty -- the default -- lists nothing, so a deployment that does not pick
     * the vector by name sees no extra entry. A client that can only choose a model sends nothing
     * else, and a gateway can allow or refuse the name. Needs --control-vector off or on. */
    std::string control_vector_variant;
    int64_t checkpoint_interval = 2048;   /* linear-state checkpoints (spec §7.3) */
    /* Checkpoint intervals one step may carry of a prefill alone in its step, from an interval
     * boundary past the first (--prefill-span; 1 splits at every interval). The step's rows stay
     * on the interval-sized pieces a span of 1 cuts, so an architecture that runs row-local work a
     * piece at a time computes them identically and can overlap one piece's collectives with the
     * next piece's work. Every other step is planned at ChunkGeometry::shared_tok. Checkpoints
     * inside a span are not written; those at its end and at a prompt's tail are, where a span of
     * 1 writes them. */
    int64_t prefill_span = 1;
    /* --prefill-span-pass piece|step. `step`: where the architecture runs a spanned step serially
     * (it pipelines none of it), its routed block takes the whole step in one pass instead of one
     * pass an interval (RadBuildCtx::span_pass_step), so the step sorts its slots once and each
     * expert's weight is read -- and a trellis expert decoded -- once for all its rows. The expert
     * planes are then a step tall (on Qwen3.8-Flash-Next at a 4096 budget 165 MiB more arena a
     * rank), and the output differs from piece passes at tie level, as a spanned step's at one or
     * two ranks already does. Off (piece): a routed pass a piece. */
    bool    prefill_span_step = true;
    /* --prefill-span-min auto|N: the shortest prompt, in tokens, a lone prefill spans for
     * (Scheduler::set_span_min). -1 is auto, which Engine::serve resolves: eight intervals where
     * routed experts are staged from host memory (a spanned step runs at the full plan, which lends
     * the expert slab nothing), 0 elsewhere. 0 spans every lone prefill from its second interval
     * on. */
    int64_t prefill_span_min = -1;
    /* --prefill-tail-snapshot on|off: whether a prompt's last chunk is cut where the linear state
     * is snapshotted for the next turn under --prefix-resume nearest (Scheduler::plan_chunk): at
     * the last quantum boundary (Scheduler::tail_checkpoint), or, a spanned last chunk, at the last
     * interval boundary it crosses. The cut leaves the prompt's last few tokens (up to a quantum,
     * or a quarter interval) a step of their own, which on a routed model reads most of the
     * experts once more (some 60 ms a prompt on Flash-Next at two ranks). Off ends the last chunk
     * at the prompt's end: the next turn resumes from the deepest snapshot a chunk end left (the
     * last interval or span boundary) and recomputes up to an interval more. On (the default):
     * the tail snapshot at its own boundary. Output of a cold prompt differs only as another
     * chunking does. */
    bool    prefill_tail_snapshot = true;
    /* --prefill-tail-64: checkpoint linear state just before a short editable suffix. */
    bool    prefill_tail_64 = false;
    /* --prefill-span-first on|off: whether a span may start at a prompt's first token (on, the
     * default: from its first token; off starts at its second interval, Scheduler::plan_chunk). On, the first interval is no
     * step of its own: its rows read the indexer's selection where the dense pass served them,
     * the same keys below QSA's exactness bound summed in another order, and on routed models the
     * first interval's experts are read once with the span's rows. */
    bool    prefill_span_first = true;
    /* Cap on linear-state (or sliding-window) snapshots held at once, for the whole server. The
     * slots are pinned host memory, all allocated at startup and never on the card (spec §7.3).
     * A slot is a sizeable fraction of a gigabyte on a linear-attention model, so raising the cap
     * trades host RAM for retained checkpoints. -1 is `auto`, resolved by the engine when the
     * store is opened (checkpoint_slots_auto in core/mem/prefix.h). */
    int64_t checkpoint_slots = -1;
    /* --checkpoint-dtype f32|bf16|f16: the precision a snapshot stores an f32 recurrent state in.
     * f32 (the default) stores it as it is; bf16 and f16 halve a slot's bytes for that state, so
     * the same pinned memory holds about twice the snapshots, at one rounding of the state per
     * resume. Only the stored copy changes (KVManager::checkpoint_dtype): the live state keeps its
     * declared dtype, and a group already narrower (a bf16 conv window) is stored as it is. */
    std::string checkpoint_dtype = "f32";
    bool    prefix_cache = true;
    /* Engine-internal, not a flag: plan a checkpoint stage on the card (KVManager::ckpt_stage).
     * The engine sets it at startup where the plugin can cut a step at a tail snapshot and
     * --prefix-resume is nearest; a KVManager planned without it (a test, a tool) carves none. */
    bool    ckpt_stage = false;
    /* --prefix-resume exact|nearest.
     * - exact (the default): a prefix hit resumes only on the grid an idle server's cold prefill
     *   chunks the same prompt on (ChunkGeometry::grid), and a prompt's tail snapshot is taken
     *   where its last chunk starts. The hit recomputes the cold run's own chunks, so its output
     *   is the cold run's bit for bit even where a kernel rounds a row differently at another
     *   chunk length.
     * - nearest: a hit resumes at the deepest snapshot or block, and a prompt's tail snapshot is
     *   at its last quantum boundary. Up to a chunk less is re-prefilled a turn, and a hit can
     *   differ from a cold run in the last bits (a near-tie in greedy text). */
    bool    prefix_exact = true;
    /* --reply-snapshot: also snapshot the sliding window where a reply ends (Scheduler::
     * close_request), so that a next turn that carries the reply resumes there rather than at the
     * end of the prompt before it. Needs --prefix-resume nearest and a model whose slots hold a
     * window and no linear state (Engine::reply_snapshot_open). */
    bool    reply_snapshot = false;
    /* --checkpoint-draft-window: a block drafter's window KV group (a windowed DFlash/DSpark block,
     * such as Inkling 2's DFlash2) also rides in the checkpoint slots of a model WITH
     * linear state, so a prefix hit restores it instead of capping the hit for draft refill. Costs one
     * drafter window of pinned host memory per slot (auto sizing then holds fewer slots). Off by
     * default. Needs the prefix cache and --checkpoint-interval > 0. */
    bool    checkpoint_draft_window = false;
    /* geometric-backoff | tip-only | keep-all. §19.1 records the default as unmeasured;
     * core/mem/prefix.h ships the two extremes so they can be compared. */
    std::string checkpoint_policy = "geometric-backoff";

    /* ---------------- IDLE SESSION TIERS (spec §7.3) ----------------
     *
     * A finished turn's prefix holds KV blocks in the cache, making the next turn cheap. With a
     * host tier, a finished conversation is copied to host memory at once and its VRAM released
     * as soon as something needs it (the expert slab's loan, or a request), so no threshold
     * decides eviction. A full host tier drops its least recently used entries. Nothing is
     * written to disk. Restoring a 200K-token turn costs a PCIe copy; recomputing it takes
     * minutes.
     *
     * The tier is off until it has a size. */
    int64_t prefix_cache_mib = 0;             /* the host tier's size. 0 is off */
    /* Seconds an unused conversation is kept in any tier (VRAM, host memory, its snapshots). 0
     * keeps everything until the memory is needed. */
    int64_t prefix_cache_ttl = 3600;
    /* Older expired conversations are discarded as usual; when the last cached conversation would
     * be discarded by the prefix-cache TTL, the idle model is unloaded gracefully instead (draining
     * it and saving with --prefix-cache-save), so the next request loads the cache back. Off by
     * default. Needs --prefix-cache-save and a --prefix-cache-ttl above 0. */
    bool    prefix_cache_ttl_stop = false;
    /* A file the host tier and the snapshot store are written to at a graceful stop and read back
     * from (then unlinked) at the next start, so a restart keeps the cache. Empty is off. Nothing
     * touches it while the server runs (PrefixCache::save). */
    std::string prefix_cache_save;

    /* Disaggregated prefill (docs/DISAGG.md): two engines of one model on disjoint cards, one
     * computing prompts and one generating, the computed prefix crossing in pinned host memory.
     *
     * `handoff_pool_mib` makes this engine a prefill end: that much pinned host memory holds the
     * prefixes on their way out (core/mem/parcel.h). 0 is off.
     * `prefill_model` makes it a decode end: the fleet model whose engine computes its prompts.
     * `handoff_min_tokens` is the shortest prefix worth the trip; a shorter prompt is computed
     * where it is generated.
     *
     * Both ends need the host tier's transfer (--prefix-cache-mib): a handoff is the tiers'
     * gather on one engine and scatter on the other. */
    int64_t     handoff_pool_mib = 0;
    int64_t     handoff_p2p_mib = 0;
    std::string prefill_model;
    int64_t     handoff_min_tokens = 1024;
    bool        handoff_mixed_quant = false;

    /* The cache always lends; there is no flag. It keeps the blocks in use plus a derived buffer
     * and lends the rest to the expert plane at addresses it already owns (core/mem/kv.h). The
     * buffer's size depends on the workload (a prefill chunk, the largest recent shortfall), so it
     * is derived.
     *
     * The loan allocates nothing, so --gpu-headroom-mib is unaffected. That reserve covers what
     * this engine does not allocate, mainly kernel code objects: HIP loads one on the kernel's
     * first launch, not at startup, and faults inside the runtime rather than returning an error
     * when there is no room. */

    /* The speculative window: the depth, or under --draft-window adaptive its ceiling
     * (core/sched/draft.h). -1 is auto: engine_bringup asks rad_arch_probe for the depth this
     * container's drafter was trained at; a container without a draft head resolves to 0 with a
     * log line. Auto is the default because a merged drafter states the intent, and rad-kbench
     * and rad-tune read the same operating point; defaulting to off would pay for the head in
     * VRAM and still decode one token a step. */
    int     n_spec = -1;                /* --num-speculative-tokens; -1 = auto, 0 = off */
    /* --spec-ngram K: speculate by prompt lookup alone, K drafts a step (core/sched/ngram.h), each
     * proposal verified only when it pays for its verify rows (core/sched/lookup.h).
     * Sets the window to K; a container that declares a draft head is refused at startup, since
     * the head would draft in lookup's place. 0 (the
     * default) is off: a deployment that speculates still uses prompt lookup for any sequence its
     * head declines, and a container without a head speculates by prompt lookup at
     * --num-speculative-tokens N. */
    int     spec_ngram = 0;
    /* The pattern lengths prompt lookup tries, longest first (--spec-ngram-min/--spec-ngram-max),
     * wherever it runs. */
    int     spec_ngram_min = 2;
    int     spec_ngram_max = 4;
    int     spec_ngram_cost = 0;   /* a draft row's cost in % of a plain step; 0: measured online */
    DraftWindow draft_window = kDraftWindowDefault;   /* --draft-window */
    /* A block drafter's short block (rad_drafter_short_block) from this many decoding sequences in
     * the step just run; 0 never. -1, auto: never for a chain, and from two for a tree
     * (rad_drafter_tree), whose nodes are verify rows every drafting sequence pays for. Ignored
     * without a drafter that declares a short block. */
    int64_t draft_short_from = -1;      /* --draft-short-from */
    /* --draft-max-lanes K: a block drafter drafts only while at most K sequences decode; above K
     * the step is the plain target step (no query pass, no drafts proposed) and drafting resumes
     * when the load falls back. The context pass still runs, so the drafter's KV stays whole. 0
     * (the default) never gates. Ignored without a block drafter. */
    int64_t draft_max_lanes = 0;        /* --draft-max-lanes */
    /* --draft-min-accept X: a block drafter stops proposing for a sequence whose smoothed tokens
     * per verify step (1 + accepted drafts) is below X, resumes above X + 0.4, and while stopped
     * proposes one block after 128 generated tokens to measure again (doubling after a failed
     * probe, up to 1024). 0 (default) never gates. */
    double  draft_min_accept = 0.0;     /* --draft-min-accept */
    /* --draft-depth0: under --draft-window adaptive the window may also choose depth 0 (no query
     * pass, no verify row) where the measured plain step emits more tokens a millisecond than the
     * drafting depth (DraftController). --draft-probe N: a step at the drafting depth every N cycles
     * at 0 keeps that estimate measured; --draft-probe-backoff N doubles the interval after each
     * probe that leaves 0 in place, up to N doublings. Off by default. */
    bool    draft_depth0 = false;
    int     draft_probe = 16;
    int     draft_probe_backoff = 0;
    /* Beside a chain draft head, a sequence whose prompt lookup matches at least
     * draft_hybrid_match tokens back verifies the lookup's proposal instead of the head's (the
     * scheduler's hybrid_). On by default; a deployment without a chain head turns it off. */
    bool    draft_hybrid = true;
    int     draft_hybrid_match = 8;
    /* --dspark-walk: DeepSeek-V4.1's DSpark drafter walks its Markov tables over the whole
     * vocabulary (RadBuildCtx::dspark_walk). Off by default: the walk re-ranks the head's top
     * candidates. */
    bool    dspark_walk = false;

    /* --draft-coupling off|on: a linear serial drafter (or DFlash2's block walk) samples its
     * proposals and the sampler applies the maximal coupling at the verify
     * (RadBuildCtx::draft_coupling, abi/rad_spechub.h).
     * Off by default; on changes which tokens a fixed seed yields, not their law. */
    bool        draft_coupling = false;
    /* --draft-verify token|block|traversal: how a coupled draft chain is verified. token (default):
     * each row's maximal coupling (above). block: Block Verification (arXiv 2403.10444,
     * abi/rad_spechub.h), the chain's drafts accepted jointly; the same output law, at least as
     * many accepted tokens. block switches --draft-coupling on (the drafting half is shared).
     * traversal: Traversal Verification (arXiv 2505.12398, abi/rad_spechub.h) walks the
     * chain from its last draft back to its first; the same output law, never fewer accepted
     * tokens than token-wise, and it needs --draft-coupling on. */
    bool        draft_verify_block = false;
    bool        draft_verify_traversal = false;
    /* --draft-depth fixed|adaptive (core/sched/draft_depth.h): adaptive stops a coupled serial
     * chain within the step as soon as the head's own laws make the next draft unlikely, so a step
     * drafts 1 .. draft_depth_max tokens (0: num-speculative-tokens) and its verify carries that
     * many rows. The chain goes on while the product of the rounds' statistic (stat 0: the largest
     * mass of each round's law, 1: the mass of the token it drew) stays >= draft_depth_stop; the
     * decision trails the chain by draft_depth_lag rounds (0 or 1; 1 hides the host's readback
     * behind a running round), draft_depth_min rounds always run. Switches --draft-coupling on
     * and needs a serial head's chain and --draft-window fixed. Lossless: the rule reads draft-side
     * quantities only. Off by default: the fixed chain. */
    bool        draft_depth_adaptive = false;
    int         draft_depth_max = 0;
    int         draft_depth_min = 1;
    int         draft_depth_lag = 1;
    int         draft_depth_stat = 0;
    double      draft_depth_stop = 0.85;
    /* --draft-depth-lawless N: on a coupled block drafter under --draft-depth adaptive, cap the
     * verified drafts of a row with no law (such as a greedy row) via draft_depth_block_cut.
     * 0 (default): off (verify all drafts produced by the block). */
    int         draft_depth_lawless = 0;
    /* --draft-depth-load on|off (core/sched/draft_depth.h): the load-aware depth rule. A step that
     * drafts for draft_depth_load_from sequences or more runs round j only for the rows whose
     * expected accepted drafts pay their verify rows, the kernel tile those rows open and the
     * round, at the throughput the engine has; and, with draft_depth_load_late, chooses each
     * row's verified prefix again when the next verify is issued, from the laws read by then.
     * draft_depth_load_min rounds always run. The tables (acceptance by confidence, tokens a
     * millisecond, a row's, a round's and a tile's milliseconds) start from built-in ones -- or
     * the comma lists below, by drafting rows 1 .. 8 (jumps: past 16, 32, 48, 64 verify rows) --
     * and with draft_depth_load_online follow the running server. Needs --draft-depth adaptive
     * with --draft-depth-stat top. A step with fewer sequences is the stop rule's, bit for bit.
     * Lossless: the rule reads draft-side laws of the step and tables fixed before it. */
    bool        draft_depth_load = false;
    int         draft_depth_load_from = 5;
    int         draft_depth_load_min = 2;
    bool        draft_depth_load_late = true;
    bool        draft_depth_load_online = true;
    std::string draft_depth_load_tok_ms;
    std::string draft_depth_load_row_ms;
    std::string draft_depth_load_round_ms;
    std::string draft_depth_load_jump_ms;
    /* --draft-suffix on (core/sched/suffix.h): SuffixDecoding as a step SELECTOR on a serial head's
     * chain. On a host-built step, when the sequence's own history (prompt ++ output) ends in a
     * pattern of at least `draft_suffix_min_match` tokens that occurred before, the step verifies
     * that earlier occurrence's continuation (a chain of at most `draft_suffix_max` rows (7: the
     * delta-net fold's register window serves 8 query rows, so a Flash-Next verify window past 7
     * drafts leaves its kernels unsupported), cut where the path score falls under
     * `draft_suffix_min_score`) in place of the head's draft. Lossless: the proposal's rows are never
     * coupled. Off by default: every step is the head's. */
    bool        draft_suffix = false;
    int         draft_suffix_min_match = 6;
    int         draft_suffix_max = 7;
    float       draft_suffix_min_score = 0.3f;
    /* The head's own rounds when --draft-suffix raised `n_spec` (the verify window) past them; 0 =
     * `n_spec` (set by the engine, not a flag). */
    int         n_spec_head = 0;

    /* ---------------- KL DIVERGENCE AGAINST A REFERENCE (core/kld.h) ----------------
     *
     * A mode, like --debug-graph: the engine starts as for serving, then runs a fixed corpus
     * through prefill with a full-vocabulary logits row at every scored position instead of
     * listening. `--kld-record DIR` writes this model's log-probabilities to DIR as the reference;
     * `--kld-ref DIR` scores this model against them, computing only its own logits. Exactly one
     * of the two. */
    std::string kld_record;             /* --kld-record DIR */
    std::string kld_ref;                /* --kld-ref DIR */
    std::string kld_lora;               /* --kld-lora NAME: score through this --lora adapter */
    std::string kld_lora_sources;       /* --kld-lora-sources PREFIX: only documents whose source starts so */
    std::string kld_corpus;             /* --kld-corpus FILE, read by --kld-record only */
    int         kld_top = 0;            /* --kld-top N: record the N most likely tokens and the tail; 0 the whole vocabulary */

    /* ---------------- CALIBRATION (GPTQ Hessians) ----------------
     * `--calib-corpus FILE` replaces the server like the KL mode: every document of a JSONL corpus
     * goes through prefill once, nothing is scored, and a plugin that keeps calibration statistics
     * records them into --calib-dir (RadBuildCtx::calib_dir) for --calib-layers. */
    std::string calib_corpus;           /* --calib-corpus FILE */
    std::string calib_dir;              /* --calib-dir DIR */
    int32_t     calib_layer_lo = 0;     /* --calib-layers LO:HI, HI exclusive; 0:0 every layer */
    int32_t     calib_layer_hi = 0;
    bool calib() const { return !calib_corpus.empty(); }
    std::string kld_out;                /* --kld-out FILE: the report as JSON, rows beside it */
    std::string kld_progress;           /* --kld-progress FILE: a line a document as it finishes */
    bool kld() const { return !kld_record.empty() || !kld_ref.empty(); }

    /* ---------------- DIAGNOSIS (core/diag/diagnose.h, core/engine_diagnose.cpp) ----------------
     *
     * A mode, like the KL mode: the engine starts as it would to serve, then runs a fixed workload
     * on itself -- decode by prompt category, a concurrency sweep, a prefill sweep with decode at
     * each depth, a prompt arriving into running streams -- and writes DIR/diagnose.json and
     * DIR/diagnose.md instead of listening. Every point is run once unmeasured and then
     * `diagnose_runs` times. */
    std::string diagnose;               /* --diagnose DIR */
    int diagnose_tokens = 256;          /* --diagnose-tokens N: tokens a decode stream generates */
    int diagnose_runs = 3;              /* --diagnose-runs N: measured runs a point */
    std::vector<int> diagnose_concurrency = { 1, 2, 4, 8 };          /* --diagnose-concurrency */
    std::vector<int> diagnose_prefill = { 1024, 4096, 16384, 65536 }; /* --diagnose-prefill */
    std::string diagnose_corpus;        /* --diagnose-corpus FILE; empty is the built-in one */
    std::string diagnose_baseline;      /* --diagnose-baseline FILE: an earlier diagnose.json to compare outputs with */
    bool diagnose_mode() const { return !diagnose.empty(); }
    /* --autodiagnose: run automated correctness checks (greedy determinism, op-repeat, op-oracle
     * vs libref, prefix-cache consistency) on short forward passes and exit. */
    bool autodiagnose = false;
    bool autodiagnose_mode() const { return autodiagnose; }

    /* --mm-max-patches: the most patches one encoder pass carries, which bounds the largest image
     * (one image is one pass) and sizes the encoder's activations. -1 is `auto`: the default below
     * when the container carries a vision tower and 0 when it does not. 0 serves text only and
     * keeps a tower the container carries off the card. */
    int64_t mm_max_patches = -1;
    /* An image generator's bounds (RadBuildCtx::gen_max_pixels, gen_max_refs): the largest image it
     * makes, in pixels, and the reference pictures a request. 0: the model's own. A smaller image
     * shrinks the buffers the generator sizes for it, the activation arena with them. */
    int64_t image_gen_max_pixels = 0;
    int64_t image_gen_max_refs = 0;
    /* --video-gen-max-frames (RadBuildCtx::gen_max_frames): the most frames one video of a video
     * generator may run; the step-sized activation buffers, and the arena with them, are sized for
     * it. 0: the model's own (its longest video). */
    int64_t video_gen_max_frames = 0;
    /* --video-gen-max-steps (RadBuildCtx::gen_max_steps): the most denoising steps one video of a
     * video generator may run; the step-sized persistent buffers (the modulation table above all),
     * and the arena with them, are sized for it. 0: the model's own (its trained schedule, else
     * the plugin's maximum). A request asking for more steps than the bound is refused. */
    int64_t video_gen_max_steps = 0;
    /* The audio encoder's pass in frames, resolved at bring-up from the plugin's probe when the
     * container carries an audio encoder; --mm-max-patches 0 (text only) turns it off too. */
    int64_t mm_audio_frames = -1;

    std::string host = "0.0.0.0";
    /* The chat endpoint's default `reasoning_effort`, empty for the template's own default.
     * Passed through verbatim: the legal set belongs to the template. */
    std::string reasoning_effort;
    /* --reasoning-effort-map FROM=TO,...: an effort a request sends, replaced before the template
     * sees it. */
    std::map<std::string, std::string> reasoning_effort_map;
    /* --thinking-token-budget: the chat endpoint's default maximum, -1 for none. */
    int64_t     thinking_token_budget = -1;
    /* --reasoning-effort-budgets: body-token ranges selected after reasoning-effort-map. */
    std::map<std::string, ThinkingTokenRange> reasoning_effort_budgets;
    int         port = 8000;
    /* --api-key: the bearer key every request but the probes and the dashboard page must carry.
     * Empty serves without one. */
    std::string api_key;
    /* --api-key-env: the environment variable api_key was read from, recorded so the config
     * report can say where the key came from. Empty when the key came from the command line. */
    std::string api_key_env;
    /* --allow-host, repeatable: Host names the keyless loopback-only routes accept beside the
     * loopback names themselves, for operators who reach the box by another name. */
    std::vector<std::string> allow_hosts;
    /* The DO_NOT_USE_UNLESS_YOU_KNOW_WHAT_YOU_ARE_DOING_enable_remote_dashboard_access_without_apikey
     * switch: the keyless "loopback only" guards stop asking for a loopback socket and a loopback
     * Host (the foreign-Origin refusal stays). Refused together with an API key. */
    bool keyless_remote_access = false;
    /* --trusted-proxy, repeatable: CIDRs whose sockets may vouch for the caller behind them
     * through X-Forwarded-For. The vouched address names who the log and audit talk about --
     * it grants nothing: loopback, the Host name and the key stay the guards' whole world. */
    std::vector<std::string> trusted_proxies;
    /* --served-model-name: the id /v1/models lists, a response names when its request named none,
     * and the metrics carry. Empty takes the container's own name. A request may still name any
     * model: one model is loaded and every request is served by it. */
    std::string served_model_name;
    /* The cards this engine's ranks run on, rank i on devices[i]: chosen by the fleet
     * (docs/MULTIMODEL.md §8.4), not by a key. Empty takes the usable cards from the first. */
    std::vector<int> devices;
    /* Bytes of each card the fleet granted this engine (docs/MULTIMODEL.md §6.3), set by the
     * engine from its VramBroker before the split: the split treats the grant as the card, with
     * nothing already held and no headroom. 0 splits the card as a process of one model does. */
    int64_t vram_claim = 0;
    /* Bytes of address space the KV pool reserves when its cache is flex (docs/MULTIMODEL.md §6):
     * the most it may grow to, of which only vram_kv_mib is backed at start. 0: the pool is
     * vram_kv_mib, backed whole. Set by the engine from its broker. */
    int64_t kv_reserve = 0;
    /* A model the fleet loads again: its startup report printed at its first load, so a load
     * after an eviction prints only its ready line. Set by the fleet. */
    bool    report_once = false;

    /* Sampler defaults for a request that sends none. Unset, they resolve from the container and
     * the `generation_config.json` beside it (resolve_sampling_defaults in engine.cpp), since a
     * checkpoint is tuned for its stated sampling; set, they override both. -1 means unset,
     * because 0 is a legal value for each (greedy temperature, top_k at the candidate width, min_p
     * off). */
    float   sample_temp  = -1.0f;
    int     sample_top_k = -1;
    float   sample_top_p = -1.0f;
    float   sample_min_p = -1.0f;
    /* The remaining sampler defaults for requests that omit the field. Optional, because -1 is a
     * legal value for some (presence penalty, DRY multiplier). Unset, SamplingParams' own value
     * applies. */
    std::optional<float> sample_typical_p, sample_rep_penalty, sample_pres_penalty,
                         sample_freq_penalty, sample_dry_multiplier, sample_dry_base,
                         sample_xtc_probability, sample_xtc_threshold;
    std::optional<int>   sample_penalty_last_n, sample_dry_allowed_length,
                         sample_dry_penalty_last_n;
    std::optional<std::vector<std::string>> sample_dry_seq_breakers;

    /* --default-max-tokens: what a request that names no max_tokens may generate. -1 is unset,
     * which is the server's default, `auto`; 0 is `auto` stated (whatever the context leaves after
     * the prompt). */
    int64_t default_max_tokens = -1;
    /* --max-tokens-cap: the most any request may generate. A larger max_tokens is clamped to it,
     * the way the context clamps one, and the reply ends with finish_reason "length". 0 is none. */
    int64_t max_tokens_cap = 0;
    /* --max-n: the largest `n` a request may ask for. 0 is the larger of 8 and --max-num-seqs. */
    int64_t max_n = 0;
    /* --max-queued-requests: requests admitted and unfinished at once, beyond which the answer is
     * 429. 0 is 8 x --max-num-seqs. */
    int64_t max_queued_requests = 0;
    /* --max-stop-strings / --max-stop-bytes: count and length limits on a request's stop strings.
     * Every stop string is searched in all generated text, so these bound that scan's cost. */
    int64_t max_stop_strings = 64;
    int64_t max_stop_bytes = 4096;

    /* --chat-template-kwargs: variables handed to the chat template for every chat request, as
     * key -> JSON text (a string arrives still quoted, as the template context wants it). A key
     * the request's own chat_template_kwargs names is the request's. */
    std::map<std::string, std::string> chat_template_kwargs;
    /* --keep-token, repeatable: control tokens a chat reply keeps as text instead of dropping
     * them (HuggingFace's skip_special_tokens=False for just these). For a model whose output
     * format is built from control tokens, e.g. Unlimited-OCR's <td>/<tr> table cells. */
    std::vector<std::string> keep_tokens;
    /* --grammar-mask-mib: the most host memory one compiled grammar's token masks may take. A
     * grammar that needs more is refused; compile work and the grammar cache scale with it. */
    int64_t     grammar_mask_mib = 64;
    /* --reasoning-format auto|none: `auto` returns a reasoning block as reasoning_content, `none`
     * leaves it inline in content for a client that reads it there. */
    std::string reasoning_format = "auto";

    /* ---------------- THE HTTP TRANSPORT ----------------
     * See TransportOptions (server/http.h). */
    int     http_threads = 0;                /* 0: one per core, at least 4 */
    int     http_read_timeout_s = 30;
    int     http_write_timeout_s = 600;
    int     http_keep_alive_timeout_s = 5;
    int64_t http_max_body_mib = 512;
    int     retry_after_s = 1;
    bool    cors = true;

    /* ---------------- MEDIA PREPROCESSING ----------------
     * Each one replaces what the container's preprocessor configuration states (mm::VisionConfig).
     * Unset, the container's value is served. */
    std::optional<int64_t> image_min_pixels, image_max_pixels, video_min_pixels, video_max_pixels;
    std::optional<double>  video_fps;
    std::optional<int32_t> video_min_frames, video_max_frames, video_max_frame_tokens;
    std::optional<int64_t> max_source_pixels;
    /* A token-budget processor's (Gemma 4's) soft tokens an image. */
    std::optional<int32_t> image_tokens;
    bool media_flags_set() const {
        return image_min_pixels || image_max_pixels || video_min_pixels || video_max_pixels ||
               video_fps || video_min_frames || video_max_frames || video_max_frame_tokens ||
               max_source_pixels || image_tokens;
    }

    /* ---------------- FILES IN A CHAT MESSAGE ----------------
     * See DocOptions (server/documents.h). Off by default: a file part is refused. */
    bool        documents = false;
    std::string document_layers = "both";    /* both | image | text */
    std::string document_text_order = "layout";   /* layout | stream */
    int64_t     document_max_pages = 100;
    int64_t     document_max_mib = 50;
    int32_t     document_page_tokens = 1568;
    int32_t     document_timeout_s = 60;
    int64_t     document_cache_mib = 512;

    /* An operator-supplied generation_config.json, overriding the search described above. */
    std::string generation_config;
    /* --override-chat-template: a Jinja file replacing the template the container (or checkpoint
     * directory) carries, for chat rendering and for the reply format derived from it (reasoning
     * markers, tool calls). Empty serves the container's. */
    std::string override_chat_template;
    /* --voice-dir: a speech model's voice library, audio.cpp's layout: `<name>.wav` clips and a
     * `prompt_text` file of `<name>|<transcript>` lines. A request's `voice` naming one clips the
     * voice from it (server/audio_gen.cpp). Empty: none. */
    std::string voice_dir;
    /* --aligner: the fleet model that aligns this speech model's audio with its input
     * (RadAudioFormat::align_prompt), asked through the Front when a request sets
     * `timestamp_granularities` (server/audio_gen.cpp). Empty: such a request is refused. */
    std::string aligner;

    bool    debug_graph = false;
    bool    debug_selection = false;
    bool    debug_placement = false;
    /* --debug-draft-oracle FILE: prompt lookup proposes from these token ids, 30% of its drafts
     * corrupted -- the verify path's test harness (Scheduler::draft_ngram). Empty is off. */
    std::string debug_draft_oracle;
    bool    profile_ops = false;
    /* --expert-stats FILE: count the routed experts every layer selects, by step kind, and write
     * the counts to FILE as JSON every 30 s and at shutdown (place/xstats.h). Empty is off. */
    std::string expert_stats;
    /* --expert-profile FILE: a radiance-expert-stats JSON (place/xstats.h) whose `decode` counts
     * rank the expert plane, instead of the container's activation profile. Empty serves the
     * container's profile. */
    std::string expert_profile;
    /* --expert-split LIST: the routed experts a layer each rank holds, in rank order
     * (RadBuildCtx::expert_split, rad_expert_split.h); empty is the even split. */
    std::string expert_split;
    /* --per-card-budget on|off: under an uneven --expert-split on cards of different capacity,
     * `on` sizes each card by its own memory, moving a larger card's surplus to its weights pool
     * (core/mem/vram_budget.h, VramBudget::per_card); `off` (the default) keeps the smallest card's
     * budget for every rank. Equal cards are unaffected either way. */
    std::string per_card_budget = "off";
    /* --weight-sidecar FILE: a container whose entries replace the model container's of the same
     * name and logical shape in another encoding (Engine::open_weight_sidecar); empty is none. */
    std::string weight_sidecar;
    /* --expert-pin-top F: pin the hottest F of the routed experts (0 < F <= 1) by the profile's
     * share, keeping them resident: heat never demotes them. 0 is off. */
    float   expert_pin_top = 0.0f;
    /* --draft-expert-placement auto|host. `host` pins a draft head's (MTP/DSpark) routed experts
     * in the host pool before any strategy runs, read in place like a pooled expert, so they fit
     * beside a trunk that already fills the card. `auto` (the default) leaves them to the
     * strategy. */
    std::string draft_expert_placement = "auto";
    bool    draft_expert_placement_given = false;
    /* --live: the live view (spec §16). Off by default like everything else in that section. */
    bool    live_view = false;

    /* libref is the oracle and last resort, not a deployment: an op falling back to it runs orders
     * of magnitude slower with no visible sign. It is refused unless this debug flag is set
     * (startup.h, rad_gate_reference_kernels). */
    bool    accept_reference_kernels = false;

    /* A machine setting known to break radiance (compute wave save/restore off where cards serve)
     * stops startup with what to change (core/diag/checks.cpp, incompatible()). This starts anyway:
     * unsupported, with a banner at the top of the log and of the startup report. */
    bool    proceed_incompatible = false;

    /* Where each operator-set option came from, keyed by the option table's spelling: "command
     * line" or the supplying environment variable. Absent means default or resolved at startup;
     * the startup report (core/diag/diag.h) prints this beside every value. */
    std::map<std::string, std::string> given;

    /* plugin-options: from the YAML file (docs/GUIDE.md): the server-wide level with this model's
     * laid over it, unchecked until the plugins are known (plugin/options.h). Empty from the
     * command-line tools, whose plugins then run on their declared defaults. */
    PluginOptionSettings plugin_options;
};

}  /* namespace rad */

/* Declared here because config.cpp is owned by the engine, and every tool parses the same flags,
 * so `rad-info --model X` and `radiance --model X` agree on what a flag means. */
namespace rad {
int  config_parse(int argc, char** argv, Config* c, bool dry_run = false);
void config_usage(const char* argv0);

/* One entry of the option table: the flag with its dashes, the argument's placeholder (null for a
 * switch) and the help text. The YAML loader (fleet/config.h) reads the table for its key names,
 * so a key exists exactly when its flag does. */
struct ConfigFlag {
    const char* name;
    const char* arg;
    const char* help;
    const char* alias = nullptr;
};
/* The table in order; *n is its length. */
const ConfigFlag* config_flags(size_t* n);
}
