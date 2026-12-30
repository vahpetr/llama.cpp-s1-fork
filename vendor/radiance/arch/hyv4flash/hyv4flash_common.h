/* hyv4flash_common.h -- what every block of the Hy4-flash graph shares: the geometry read from the
 * config, the op and weight helpers, the debug taps and the independent hyper-connection.
 *
 * Included by hyv4flash.cpp only (the blocks are header-only, in one translation unit). */
#ifndef HYV4FLASH_COMMON_H
#define HYV4FLASH_COMMON_H

#include <arch/rad_arch.h>
#include <arch/rad_linear.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace hyv4flash {
using namespace rad::arch;

/* One attention geometry: the sparse layers', the sliding layers', or the drafter's. */
struct AttnGeom {
    int64_t heads = 0, qk_nope = 0, qk_rope = 0, v = 0;
    int64_t q_width() const { return heads * (qk_nope + qk_rope); }
    int64_t kv_width() const { return heads * (qk_nope + v); }
    int64_t v_width() const { return heads * v; }
    int64_t qk() const { return qk_nope + qk_rope; }
};

struct Shape {
    int64_t n_layer = 0, n_embd = 0, n_vocab = 0, hc = 0;
    int64_t q_lora = 0, kv_lora = 0;
    AttnGeom sparse{}, sliding{};
    std::vector<int> is_sliding;   /* per layer */
    std::vector<int> is_moe;       /* per layer */
    /* feed-forward */
    int64_t n_ff = 0, n_expert = 0, n_ff_exp = 0, latent = 0, n_ff_shared = 0, top_k = 0;
    double route_scale = 1.0, swiglu_limit = 0.0;
    int norm_topk = 1;
    /* the compressed indexer: heads x dim, the pooling ratio, the groups a query recalls
     * (group_topk - 1 closed ones plus its own), and the context at or below which a sparse
     * layer attends densely (group_topk * ratio, HF's `candidate_topk`) */
    int64_t ix_heads = 0, ix_dim = 0, ix_pool = 0, ix_group_topk = 0, dense_limit = 0;
    /* RADIANCE_HY4_INDEXER=fp8 or int8: the group keys and queries on GLM's packed page, quantised
     * (fp8: E4M3 at a power-of-two scale, vLLM's IndexPool; int8: symmetric, f32 scale amax / 127)
     * instead of HF's bf16 keys and f32 scores (the default, `exact`). ix_fp8 is the packed wiring
     * and is set for both; ix_i8 selects the int8 codes. */
    bool ix_fp8 = false;
    bool ix_i8 = false;
    /* Engram: `layers` are layer indices (the config's ids are one above them) */
    std::vector<int> engram_layers;
    std::vector<int64_t> engram_rows;   /* each layer's table, the sum of its head moduli */
    int64_t engram_ngram = 0, engram_heads = 0, engram_head_dim = 0, engram_map = 0;
    int64_t engram_pad = 0, image_token = -1, video_token = -1;
    bool engram_fp8 = false;
    /* hyper-connections, rotary, window */
    double hc_eps = 1e-6, hc_mag = 2.0, eps = 1e-6;
    double theta_sparse = 1e7, theta_sliding = 1e4;
    int64_t window = 0;   /* keys a sliding row sees, its own token included */
    /* DFly2 and the tower */
    int64_t dfly_layers = 0;
    int64_t v_layers = 0, v_embd = 0, v_ff = 0, v_patch = 0, v_chan = 0, v_merge = 0, v_pos = 0;
    int64_t v_heads = 0, v_side = 0;   /* v_side: the position grid's side, max_image_size / patch */
    double v_eps = 1e-5;
    /* M-RoPE: the layer kinds' `mrope_section` ("12 10 10"), and whether this program
     * rotates at the three-component positions (`mrope`: set when the tower is served, so every
     * rope reads RadBatch::rope_pos; a text-only program keeps gptj, the same rotation at equal
     * components). */
    std::string mrope_sparse, mrope_sliding;
    bool mrope = false;
    /* --kv-cache-dtype i8: the sparse latent cache holds the rotated int8 row
     * (r4d_row_i8.h, 656 B at L 512 / R 64); the sliding, indexer, tail and Engram groups stay bf16. */
    bool kv_i8 = false;

    /* This rank's share (set by split_ranks; at one rank the whole). The attention's
     * heads are whole and contiguous a rank (q_nope, q_rope, kv_b, attn_gate and the sinks by
     * rows, attn_output by columns); the dense MLP and the shared expert split their width evenly;
     * the routed experts are either whole a rank (`experts_whole`: experts [expert_base,
     * expert_base + n_expert_r), for bf16 experts and calibration) or a slice of every expert's
     * width (n_ff_exp_r, the quantised serving form). Everything else is replicated. The geometry
     * above stays the model's: the drafter and the tower are declared whole. */
    int world = 1, rank = 0;
    /* --calib-layers (RadBuildCtx::calib_layer_lo .. calib_layer_hi, hi exclusive; both 0: every layer). */
    int calib_lo = 0, calib_hi = 0;
    AttnGeom sparse_r{}, sliding_r{};
    int64_t n_ff_r = 0, n_ff_shared_r = 0, n_expert_r = 0, expert_base = 0, n_ff_exp_r = 0;
    bool experts_whole = true;
    const AttnGeom& local(bool sliding_layer) const { return sliding_layer ? sliding_r : sparse_r; }
};

inline int refuse(const char* what) {
    fprintf(stderr, "radiance: hyv4flash: %s\n", what);
    return RAD_E_UNSUPPORTED;
}

/* An op with its liveness, from lists: the RAD_OP macros take fixed arrays, and most ops here are
 * declared from a loop. Returns 0 where no library serves it. */
inline rad_op mk(RadBuilder* b, const char* name, std::initializer_list<RadParam> ps,
                 std::initializer_list<rad_weight> ws, std::initializer_list<rad_buf> reads,
                 std::initializer_list<rad_buf> writes) {
    const rad_op h = rad_decl_op(b, name, ps.begin(), (int)ps.size(),
                                 ws.size() ? ws.begin() : nullptr, (int)ws.size());
    return rw(b, h, reads, writes);
}
/* Optional fused op with its liveness: returns 0 without recording a miss when unresolved. */
inline rad_op mk_opt(RadBuilder* b, const char* name, std::initializer_list<RadParam> ps,
                     std::initializer_list<rad_weight> ws, std::initializer_list<rad_buf> reads,
                     std::initializer_list<rad_buf> writes) {
    const rad_op h = rad_decl_op_optional(b, name, ps.begin(), (int)ps.size(),
                                          ws.size() ? ws.begin() : nullptr, (int)ws.size());
    return h ? rw(b, h, reads, writes) : RAD_NULL_HANDLE;
}
/* mk with the params assembled at run time: an op whose optional parameters exist only on some of
 * its instances (the latent sinks' folded rotary) cannot write them in an initializer list. */
inline rad_op mk_list(RadBuilder* b, const char* name, const std::vector<RadParam>& ps,
                      std::initializer_list<rad_weight> ws, std::initializer_list<rad_buf> reads,
                      std::initializer_list<rad_buf> writes) {
    const rad_op h = rad_decl_op(b, name, ps.data(), (int)ps.size(),
                                 ws.size() ? ws.begin() : nullptr, (int)ws.size());
    return rw(b, h, reads, writes);
}

/* An op that must resolve: a graph with a hole would look servable. */
#define HY4_NEED(h, what)                                                                      \
    do {                                                                                       \
        if (!(h)) {                                                                            \
            fprintf(stderr, "radiance: hyv4flash: no loaded library serves %s\n", (what));     \
            return RAD_E_INVAL;                                                                \
        }                                                                                      \
    } while (0)

/* A weight the reference keeps in f32 (a norm's gain, a hyper-connection table, a sink, the
 * indexer's pooling, the router's correction): widened from bf16 at load where the checkpoint
 * stores it so. A recipe that quantised one is refused by name: nothing here reads its codes. */
inline rad_weight decl_f32(RadBuilder* b, const char* name, const char* src,
                           std::initializer_list<int64_t> shape, RadWeightGroup grp,
                           int access = RAD_ACCESS_PER_TOKEN, int shard = RAD_SHARD_NONE) {
    if (map_copy(b, name, src) != RAD_OK) return 0;
    RadEncoding e{};
    if (weight_enc(b, name, &e) && !(rad_enc_is(&e, "plain") && e.n_planes == 1)) {
        char en[256];
        rad_enc_format(&e, en, sizeof en);
        fprintf(stderr, "radiance: hyv4flash: '%s' is %s; it is a parameter the model applies "
                        "in f32, which this plugin reads only as stored (bf16 or f32). Convert it "
                        "without a recipe rule.\n", name, en);
        return 0;
    }
    return decl_w(b, name, RAD_F32, shape, access, shard, grp);
}

/* The all-reduce of a rank's partial [rows, n] in place, before a norm that needs the full sum:
 * exact bf16 (summed in f32 in rank order, rounded once), whatever wire the deployment allows,
 * because the norm behind it and the calibration read the sum. 0 at one rank. At more ranks a
 * library that serves no exact reduction is a refusal, returned in `*rc`. */
inline rad_op decl_all_reduce(RadBuilder* b, const Geom& g, int64_t n, rad_buf x, int* rc,
                              int overlap = 0) {
    *rc = RAD_OK;
    if (g.world <= 1) return 0;
    /* `overlap` 1 declares the twin the second lane may issue: the library picks a launch narrow
     * enough that the GEMM beside it loses nothing (docs/TP4.md, the pipelined prefill). It is a
     * separate op because the row a step resolves to is the whole launch's shape. */
    const rad_op h = overlap
        ? mk(b, "all_reduce",
             { RAD_INT("world_size", g.world), RAD_RANGE("numel", n, g.max_tok * n),
               RAD_STR("dtype", "bf16"), RAD_INT("exact", 1),
               RAD_INT("min_bytes", g.wire_min_bytes), RAD_INT("overlap", overlap) },
             {}, { x }, { x })
        : mk(b, "all_reduce",
             { RAD_INT("world_size", g.world), RAD_RANGE("numel", n, g.max_tok * n),
               RAD_STR("dtype", "bf16"), RAD_INT("exact", 1),
               RAD_INT("min_bytes", g.wire_min_bytes) },
             {}, { x }, { x });
    if (!h) {
        fprintf(stderr, "radiance: hyv4flash: no loaded library serves an exact bf16 all_reduce "
                        "over %d ranks; the tensor-parallel graph needs one before each sandwich "
                        "norm\n", g.world);
        *rc = RAD_E_UNSUPPORTED;
    }
    return h;
}
inline void issue_all_reduce(RadCtx* c, rad_op op, rad_buf x, int64_t rows, int64_t n) {
    if (op && rows > 0) RAD_ISSUE_N(c, op, rows * n, brows(x, rows), RAD_NONE);
}

/* A plain bf16 weight that an op other than a linear reads (kv_b, the Engram table's bf16 form). */
inline bool is_plain_bf16(RadBuilder* b, const char* name) {
    RadEncoding e{};
    if (!weight_enc(b, name, &e)) return true;   /* no model behind the builder: as declared */
    return rad_enc_is(&e, "plain") && e.n_planes == 1 && e.plane[0].dtype == RAD_BF16;
}

/* `rmsnorm` over `n` columns with an f32 gain. */
inline rad_op decl_rmsnorm(RadBuilder* b, int64_t rows, int64_t n, double eps, rad_weight gain,
                           rad_buf in, rad_buf out) {
    return mk(b, "rmsnorm",
              { RAD_RANGE("M", 1, rows), RAD_INT("n", n), RAD_F64("eps", eps),
                RAD_STR("dtype", "bf16") },
              { gain }, { in }, { out });
}

/* A copy, `cast` to the same dtype: views to and from strided column slices. */
inline const char* dt_name(uint32_t dt) {
    return dt == RAD_F32 ? "f32" : dt == RAD_I32 ? "i32" : "bf16";
}
inline rad_op decl_copy(RadBuilder* b, int64_t rows, int64_t n, uint32_t dt, rad_buf in,
                        rad_buf out) {
    return mk(b, "cast",
              { RAD_RANGE("M", 1, rows), RAD_INT("n", n), RAD_STR("from", dt_name(dt)),
                RAD_STR("to", dt_name(dt)) },
              {}, { in }, { out });
}

/* rope (interleaved pairs, `gptj`) over `heads` heads of `dim`, all of them rotated, in place.
 * The text trunk's M-RoPE with equal components is this rotation (plan D6). With `sections`
 * (a program that serves pictures, Shape::mrope) it is `imrope_gptj`, the reference's interleaved
 * M-RoPE over the same pairs, issued with the step's [3, T] rotary positions (rope_pos_of).
 *
 * `op` names the op to declare: "rope", or "rope_rows", the same op under its row-form name.
 * The row form is one thread per (token, pair) looping the heads -- one `sincosf` a (token, pair)
 * instead of one a (token, head, pair) -- and the kernel's launch takes it at 64+ rows and 4+ heads
 * (r4d_model_bf16.hip:1530-1541), so the same declaration keeps the per-(head, pair) launch at
 * decode and for a narrow rope. Both names are byte-identical, and every kernel library carries
 * both rows, so the name is the opt-in: "rope_rows" goes on a rope that rotates the query heads of
 * a whole prefill chunk, which is where the `sincosf` count is `heads` times what it needs to be. */
inline rad_op decl_rope_gptj(RadBuilder* b, int64_t rows, int64_t heads, int64_t dim,
                             double theta, rad_buf x, const char* sections = nullptr,
                             const char* op = "rope") {
    if (sections && *sections)
        return mk(b, op,
                  { RAD_RANGE("M", 1, rows), RAD_INT("head_dim", dim), RAD_INT("n_head", heads),
                    RAD_INT("n_head_kv", 0), RAD_F64("theta", theta), RAD_F64("scale", 1.0),
                    RAD_STR("mode", "imrope_gptj"), RAD_INT("rotary_dim", dim),
                    RAD_STR("sections", sections) },
                  {}, { x }, { x });
    return mk(b, op,
              { RAD_RANGE("M", 1, rows), RAD_INT("head_dim", dim), RAD_INT("n_head", heads),
                RAD_INT("n_head_kv", 0), RAD_F64("theta", theta), RAD_F64("scale", 1.0),
                RAD_STR("mode", "gptj"), RAD_INT("rotary_dim", dim) },
              {}, { x }, { x });
}
/* The positions a rope of this program reads: the step's [3, T] rotary planes under M-RoPE (the
 * core carries them whenever the program declares an encoder), else the token positions. */
inline RadOperand rope_pos_of(const Shape& s, const RadBatch* batch, int64_t T) {
    if (s.mrope && batch->rope_pos) return praw2(batch->rope_pos, RAD_I32, 3, T);
    return praw(batch->positions, RAD_I32, T);
}

/* ------------------------------------------------------------------ quantised trunk linears
 * The trunk is bf16 wherever a recipe left it so; a linear a recipe made int8 (`i8*bf16[1x128]`,
 * rotated `/fwht128` or not, IQ8R) or one of the forms an i8a8h GEMM decodes (the IQR trellis at
 * u5 and its kin, the rotated four- and five-bit asymmetric ones) reads int8 activation codes,
 * which it writes itself from its input's bf16 plane (LinearQ's op_q: quant_act_i8g, or
 * had_quant_act_i8g for a rotated weight) right in front of its GEMM. No producer of this graph
 * writes codes, so one scratch pair a width K serves every such linear of the rank: [max_tok, K]
 * int8 and its f32 scales, declared at the first one of that K (`Codes`, one a builder; a pair is
 * read at its declared width, so linears of different K cannot share one). Each linear decides
 * by its own encoding (`Lin`), so a bf16 container declares exactly what it did before and any
 * mix of bf16 and int8 linears is served. A block-fp8 linear (fp8_e4m3*bf16[128x128], as
 * Hy4.1-flash-INT4 ships its gates, output projections and q_b) reads E4M3 codes the same way: a
 * pair of their own a width (`Pair::fp8`), written by quant_act_fp8 in front of each GEMM and fed
 * to no other linear. MXFP4 is refused by name. */
struct Codes {
    RadBuilder* b = nullptr;
    Names* nm = nullptr;
    int64_t rows = 0;
    struct Pair { int64_t k = 0, g8 = 0; std::string tag; rad_buf q8 = 0, s8 = 0; bool fp8 = false; };
    std::vector<Pair> pairs;
    int n_linear = 0;              /* int8 linears reading a pair */
    int n_fed = 0;                 /* of them, those reading codes another op wrote (Lin::feed) */
    int n_fp8 = 0;                 /* block-fp8 linears, each behind its own quantiser */
    /* The pair at width `k` and scale group `g8` (128, IQ8R 256), declared on first use. A `tag`
     * names a pair of its own, which only the linears and producers of that role write: the codes
     * of a shared input must survive until its last reader (Lin::feed), whatever other linear of
     * the same width runs between. */
    const Pair* get(int64_t k, int64_t g8, const char* tag = "") {
        for (const Pair& p : pairs)
            if (!p.fp8 && p.k == k && p.g8 == g8 && p.tag == tag) return &p;
        Pair p;
        p.k = k;
        p.g8 = g8;
        p.tag = tag;
        const char* sep = *tag ? "." : "";
        p.q8 = decl_b(b, nm->f("trunk_codes%s%s.%lld.%lld.q8", sep, tag, (long long)k, (long long)g8),
                      RAD_I8, { rows, k });
        p.s8 = decl_b(b, nm->f("trunk_codes%s%s.%lld.%lld.s8", sep, tag, (long long)k, (long long)g8),
                      RAD_F32, { rows, (k + g8 - 1) / g8 });
        if (!p.q8 || !p.s8) return nullptr;
        pairs.push_back(p);
        return &pairs.back();
    }
    /* The E4M3 pair at width `k` for the block-fp8 linears, a scale per (row, 128). */
    const Pair* get_fp8(int64_t k) {
        for (const Pair& p : pairs)
            if (p.fp8 && p.k == k) return &p;
        Pair p;
        p.k = k;
        p.g8 = RAD_SCALE_GROUP;
        p.fp8 = true;
        p.q8 = decl_b(b, nm->f("trunk_codes.e4m3.%lld.q", (long long)k), RAD_F8E4M3, { rows, k });
        p.s8 = decl_b(b, nm->f("trunk_codes.e4m3.%lld.s", (long long)k), RAD_F32,
                      { rows, (k + RAD_SCALE_GROUP - 1) / RAD_SCALE_GROUP });
        if (!p.q8 || !p.s8) return nullptr;
        pairs.push_back(p);
        return &pairs.back();
    }
};
/* Block fp8: E4M3 codes under one bf16 (or f32) scale a 128x128 block, unrotated. */
inline bool linear_is_fp8_block(const RadEncoding& e) {
    const char* r = linear_retired(e);
    return r && std::strcmp(r, "block fp8") == 0;
}
inline std::mutex& codes_mu() {
    static std::mutex m;
    return m;
}
inline std::vector<Codes*>& codes_reg() {
    static std::vector<Codes*> v;
    return v;
}
/* Registers a rank's pair for the duration of its declare (several ranks declare at once). */
struct CodesScope {
    Codes* c;
    explicit CodesScope(Codes* codes) : c(codes) {
        std::lock_guard<std::mutex> g(codes_mu());
        codes_reg().push_back(c);
    }
    ~CodesScope() {
        std::lock_guard<std::mutex> g(codes_mu());
        auto& v = codes_reg();
        for (size_t i = 0; i < v.size(); ++i)
            if (v[i] == c) { v.erase(v.begin() + (long)i); break; }
    }
};
inline Codes* codes_of(RadBuilder* b) {
    std::lock_guard<std::mutex> g(codes_mu());
    for (Codes* c : codes_reg())
        if (c->b == b) return c;
    return nullptr;
}

inline bool gated_fold_iqr_ok(const LinearQ& gu, const ActQ& in, const ActQ& out, bool in_fed) {
    if (!gu.iqr) return false;
    if (!out.q8 || !out.s8 || !out.q8_fed || !out.q8_rot || out.g8 != RAD_SCALE_GROUP) return false;
    if (!in.q8 || !in.s8 || in.g8 != out.g8) return false;
    return in_fed ? (in.q8_fed && in.q8_rot) : true;
}

/* The int8 codes a stored linear reads: none for a plain bf16 (or unknown) weight, else its K-wise
 * scale group and whether they are in the rotated (Hadamard) domain. */
struct CodeForm {
    bool i8 = false, rot = false;
    int64_t g8 = 0;
    bool same(const CodeForm& o) const { return i8 && o.i8 && rot == o.rot && g8 == o.g8; }
};
inline CodeForm code_form(RadBuilder* b, const char* wn) {
    CodeForm f;
    RadEncoding e{};
    if (!weight_enc(b, wn, &e)) return f;
    if (rad_enc_is(&e, "plain") && e.n_planes == 1 && e.plane[0].dtype == RAD_BF16) return f;
    const bool rot = linear_is_w8h(e) || linear_is_wnh(e);
    if (!rot && !linear_is_w8(e)) return f;
    f.i8 = true;
    f.rot = rot;
    f.g8 = linear_w8h_group(e);
    return f;
}

/* A trunk linear: LinearQ at the encoding its weight is stored in (a plain bf16 GEMM, or the
 * int8 or block-fp8 forms above over the rank's scratch pair), with LinearQ's declare and step. */
struct Lin : LinearQ {
    /* A block-fp8 weight: its E4M3 code pair and the quantiser that writes it, issued by every step
     * right in front of the GEMM. `own_rows` (set before declare) gives this linear a persistent
     * pair of its own of that many rows, for an op issued out of its declaration's order. */
    bool fp8 = false;
    rad_buf qf = 0, sf = 0;
    rad_op op_qf = 0;
    int64_t own_rows = 0;
    rad_buf q8 = 0, s8 = 0;
    int64_t g8 = RAD_SCALE_GROUP;
    CodeForm form{};
    /* Set before declare. `lead`: this linear opens a shared input (a tag naming the role, e.g.
     * "attn_in"), quantising into that role's own pair. `feed`: it reads the codes `feed` wrote
     * (declared and issued before it, over the same input), when their forms match. `fed_codes`:
     * it reads the codes a producer writes in its own pass (`q8`, `s8`, `g8`, `q8_rot`), which the
     * caller declared after checking the form (code_form). */
    const char* lead = nullptr;
    const Lin* feed = nullptr;
    const ActQ* fed_codes = nullptr;
    bool fed = false;   /* declared without a quantiser: its codes come from `feed` or `fed_codes` */
    ActQ with_codes(const ActQ& a) const {
        ActQ r = a;
        if (q8 && !r.q8) {
            r.q8 = q8;
            r.s8 = s8;
            r.g8 = g8;
        }
        if (fed) {
            r.q8 = q8;
            r.s8 = s8;
            r.g8 = g8;
            r.q8_fed = true;
            r.q8_rot = form.rot;
        }
        if (fp8) {
            r.q = qf;
            r.s = sf;
            r.group = RAD_SCALE_GROUP;
        }
        return r;
    }
    int declare(RadBuilder* b, Names& nm, const Geom& g, const char* base, int64_t n_out,
                int64_t n_in, int shard, RadWeightGroup grp,
                std::initializer_list<const char*> src, const ActQ& a, rad_buf y,
                int64_t max_rows = 0, std::initializer_list<int64_t> row_parts = {},
                int64_t span_lo = 0, int64_t span_hi = 0) {
        const char* wn = nm.f("%s.weight", base);
        if (!mapped) RAD_ARCH_TRY(map_linear(b, wn, src));   /* a row map is the caller's */
        mapped = true;
        RadEncoding e{};
        const bool known = weight_enc(b, wn, &e);
        const bool plain = !known || (rad_enc_is(&e, "plain") && e.n_planes == 1 &&
                                      e.plane[0].dtype == RAD_BF16);
        Geom gl = g;
        gl.w_bf16 = plain;
        fed = false;
        fp8 = !plain && linear_is_fp8_block(e);
        if (fp8) {
            Codes* c = codes_of(b);
            if (!c || !a.x) return RAD_E_INVAL;
            gl.native_fp = true;
            if (own_rows > 0) {
                qf = decl_b(b, nm.f("%s.act_q", base), RAD_F8E4M3, { own_rows, n_in }, RAD_BUF_PERSIST);
                sf = decl_b(b, nm.f("%s.act_s", base), RAD_F32,
                            { own_rows, (n_in + RAD_SCALE_GROUP - 1) / RAD_SCALE_GROUP },
                            RAD_BUF_PERSIST);
            } else if (const Codes::Pair* pr = c->get_fp8(n_in)) {
                qf = pr->q8;
                sf = pr->s8;
            }
            if (!qf || !sf) return RAD_E_INVAL;
            op_qf = decl_quant_act(b, "quant_act_fp8", max_rows > 0 ? max_rows : g.max_tok, n_in,
                                   RAD_SCALE_GROUP, a.x, qf, sf);
            HY4_NEED(op_qf, "quant_act_fp8");
            ++c->n_fp8;
        } else if (!plain) {
            if (!linear_is_w8(e) && !linear_is_w8h(e) && !linear_is_wnh(e)) {
                char en[256];
                rad_enc_format(&e, en, sizeof en);
                fprintf(stderr, "radiance: hyv4flash: '%s' is %s; a trunk linear is served bf16, "
                                "int8 (i8*bf16[1x128], optionally /fwht128, or IQ8R), block fp8 "
                                "(fp8_e4m3*bf16[128x128]) or in a form "
                                "the rotated int8 GEMM decodes (the IQR trellis, rotated u4/u5 "
                                "with a zero point)\n", wn, en);
                return RAD_E_DTYPE;
            }
            form = code_form(b, wn);
            Codes* c = codes_of(b);
            if (!c) return RAD_E_INVAL;
            if (a.q8 && a.s8) {
                q8 = a.q8;
                s8 = a.s8;
                g8 = a.g8;
                fed = a.q8_fed;
            } else if (fed_codes && fed_codes->q8 && fed_codes->s8 && fed_codes->g8 == form.g8 &&
                fed_codes->q8_rot == form.rot) {
                q8 = fed_codes->q8;
                s8 = fed_codes->s8;
                g8 = fed_codes->g8;
                fed = true;
            } else if (feed && feed->lead && feed->q8 && !feed->fed && feed->form.same(form) &&
                       feed->K == n_in) {
                q8 = feed->q8;
                s8 = feed->s8;
                g8 = feed->g8;
                fed = true;
            } else {
                const Codes::Pair* pr = c->get(n_in, form.g8, lead ? lead : "");
                if (!pr) return RAD_E_INVAL;
                q8 = pr->q8;
                s8 = pr->s8;
                g8 = pr->g8;
            }
            ++c->n_linear;
            if (fed) ++c->n_fed;
        }
        return LinearQ::declare(b, nm, gl, base, n_out, n_in, shard, grp, src, with_codes(a), y,
                                  max_rows, row_parts, span_lo, span_hi);
    }
    void step(RadCtx* c, const ActQ& a, rad_buf y, int64_t T, int64_t r0 = 0, int64_t rows = 0,
              int64_t y0 = -1, bool codes_ready = false) const {
        const ActQ in = with_codes(a);
        if (fp8) {
            const int64_t n = rows > 0 ? rows : T - r0;
            RAD_ISSUE_N(c, op_qf, n, brow_slice(a.x, r0, n, K), brow_slice(qf, r0, n, K),
                        brow_slice(sf, r0, n, (K + RAD_SCALE_GROUP - 1) / RAD_SCALE_GROUP));
        }
        LinearQ::step(c, in, y, T, r0, rows, y0, codes_ready);
    }
    /* The input's codes alone, for a caller whose epilogue reads them (the gated GEMM of a gated
     * MLP): issued when this linear quantises its own input, nothing when they are fed. */
    void quantise(RadCtx* c, const ActQ& a, int64_t T, int64_t r0 = 0, int64_t rows = 0) const {
        if (rows <= 0) rows = T - r0;
        if (!i8 || !op_q || rows <= 0 || !a.q8 || !a.s8 || a.g8 <= 0) return;
        RAD_ISSUE_N(c, op_q, rows, brow_slice(a.x, r0, rows, K), brow_slice(a.q8, r0, rows, K),
                    brow_slice(a.s8, r0, rows, K / a.g8));
    }
};

/* ------------------------------------------------------------------ debug taps
 * RADIANCE_HY4_TAPS=1 (the harness): a PERSIST buffer
 * `dbg.<key>.<l>` (`dbg.<key>` for a global key) a tap, [max_tok, width] at the producer's dtype,
 * and a copy into it behind the producing op. Read back through the engine's buffer probe
 * (RADIANCE_DUMP_BUF / RADIANCE_DUMP_DIR). Off, nothing is declared. */
inline bool taps_on() {
    const char* e = std::getenv("RADIANCE_HY4_TAPS");
    return e && *e && std::strcmp(e, "0") != 0;
}

/* RADIANCE_HY4_CVEC_TAPS=1: only the control-vector derivation tap (dbg.cvec.<l>), without the
 * rest of the harness tap set. That set is a PERSIST buffer a feature, and at 2048 rows it costs
 * a ~12.4 GiB activation arena -- more than the cards have left after the weights. The cvec tap
 * is shallow (one scroll of 192 rows) and costs ~4.7 MiB a layer. */
inline bool cvec_taps_on() {
    const char* e = std::getenv("RADIANCE_HY4_CVEC_TAPS");
    return e && *e && std::strcmp(e, "0") != 0;
}

struct Tap {
    rad_buf buf = 0;
    rad_op op = 0;
    int64_t width = 0;
    int64_t rows = 0;      /* rows the buffer holds; a step may copy fewer */
    explicit operator bool() const { return op != 0; }
    /* `src` read [rows, width]; `width` 0 takes the tap's. `force` declares the tap even with
     * RADIANCE_HY4_TAPS off (the cvec tap uses RADIANCE_HY4_CVEC_TAPS instead). */
    int declare(RadBuilder* b, Names& nm, int64_t max_rows, const char* key, int layer,
                uint32_t dt, int64_t w, rad_buf src, bool force = false) {
        if (!taps_on() && !force) return RAD_OK;
        width = w;
        rows = max_rows;
        const char* name = layer < 0 ? nm.f("dbg.%s", key) : nm.f("dbg.%s.%d", key, layer);
        buf = decl_b(b, name, dt, { max_rows, w }, RAD_BUF_PERSIST);
        if (!buf) return RAD_E_INVAL;
        op = decl_copy(b, max_rows, w, dt, src, buf);
        HY4_NEED(op, "the debug taps' copy (cast)");
        return RAD_OK;
    }
    void step(RadCtx* c, RadOperand src, int64_t nrows) const {
        if (op && nrows > 0) RAD_ISSUE_N(c, op, rows > 0 && nrows > rows ? rows : nrows, src,
                                        brows(buf, rows > 0 && nrows > rows ? rows : nrows));
    }
};

/* ------------------------------------------------------------------ hyper-connections
 * The independent hyper-connection (HYV4FlashHyperConnection): `fn` scores the flattened streams
 * into 2 * hc logits (the read gate's hc, then the write gate's), `base` their biases, `scale` one
 * factor for each half; ihc_pre collapses the streams into the block's input and gives the write
 * weights, ihc_post adds the block's output back into every stream. f32 in the checkpoint and in
 * the reference. `head` is the final collapse (hc rows, one scale, no write gate). */
struct Hyper {
    rad_weight fn = 0, base = 0, scale = 0;
    rad_op op_pre = 0, op_post = 0;
    bool head = false;
    /* Row strides of the three buffers ihc_post reads, for the row-range form. */
    int64_t hc = 0, n_embd = 0;
    int declare(RadBuilder* b, Names& nm, const Shape& s, int64_t max_tok, const char* scope,
                const char* fn_src, const char* base_src, const char* scale_src,
                RadWeightGroup grp, bool is_head, rad_buf h, rad_buf x, rad_buf post) {
        head = is_head;
        const int64_t rows = head ? s.hc : 2 * s.hc;
        fn = decl_f32(b, nm.f("%s.fn", scope), fn_src, { rows, s.hc * s.n_embd }, grp);
        base = decl_f32(b, nm.f("%s.base", scope), base_src, { rows }, grp);
        scale = decl_f32(b, nm.f("%s.scale", scope), scale_src, { head ? 1 : 2 }, grp);
        if (!fn || !base || !scale) return RAD_E_INVAL;
        if (head) {
            op_pre = mk(b, "ihc_pre",
                        { RAD_RANGE("M", 1, max_tok), RAD_INT("n", s.n_embd), RAD_INT("hc", s.hc),
                          RAD_INT("rows", rows), RAD_F64("eps", s.eps), RAD_F64("hc_eps", s.hc_eps),
                          RAD_STR("dtype", "bf16") },
                        { fn, scale, base }, { h }, { x });
        } else {
            op_pre = mk(b, "ihc_pre",
                        { RAD_RANGE("M", 1, max_tok), RAD_INT("n", s.n_embd), RAD_INT("hc", s.hc),
                          RAD_INT("rows", rows), RAD_F64("eps", s.eps), RAD_F64("hc_eps", s.hc_eps),
                          RAD_F64("post_mag", s.hc_mag), RAD_STR("dtype", "bf16") },
                        { fn, scale, base }, { h }, { x, post });
        }
        HY4_NEED(op_pre, "ihc_pre");
        return RAD_OK;
    }
    /* The write, declared where it is issued (declaration order is liveness): behind the block. */
    int declare_post(RadBuilder* b, const Shape& s, int64_t max_tok, rad_buf h, rad_buf post,
                     rad_buf y) {
        hc = s.hc;
        n_embd = s.n_embd;
        op_post = mk(b, "ihc_post",
                     { RAD_RANGE("M", 1, max_tok), RAD_INT("n", s.n_embd), RAD_INT("hc", s.hc),
                       RAD_STR("dtype", "bf16") },
                     {}, { y, post, h }, { h });
        HY4_NEED(op_post, "ihc_post");
        return RAD_OK;
    }
    void pre(RadCtx* c, rad_buf h, rad_buf x, rad_buf post, int64_t T) const {
        if (head)
            RAD_ISSUE_N(c, op_pre, T, brows(h, T), RAD_W(fn), RAD_W(scale), RAD_W(base),
                        brows(x, T), RAD_NONE);
        else
            RAD_ISSUE_N(c, op_pre, T, brows(h, T), RAD_W(fn), RAD_W(scale), RAD_W(base),
                        brows(x, T), brows(post, T));
    }
    void post_add(RadCtx* c, rad_buf y, rad_buf post, rad_buf h, int64_t T) const {
        RAD_ISSUE_N(c, op_post, T, brows(y, T), brows(post, T), brows(h, T));
    }
    /* Rows [r0, r0 + n): the pipelined prefill writes the connection a piece at a time. */
    void post_add(RadCtx* c, rad_buf y, rad_buf post, rad_buf h, int64_t r0, int64_t n) const {
        RAD_ISSUE_N(c, op_post, n, brow_slice(y, r0, n, n_embd), brow_slice(post, r0, n, hc),
                    brow_slice(h, r0, n, hc * n_embd));
    }
};

/* The buffers every layer shares: the streams, the blocks' inputs and outputs. */
struct Trunk {
    rad_buf h = 0;        /* [T, hc*n] the streams */
    rad_buf x = 0;        /* [T, n] a connection's collapse */
    rad_buf post = 0;     /* [T, hc] f32 its write weights */
    rad_buf xn = 0;       /* [T, n] the block's normed input */
    rad_buf y = 0;        /* [T, n] the block's normed output */
};

/* ------------------------------------------------------------------ fused iHC junction
 * Fuses `[add ->] rmsnorm(post) -> ihc_post -> ihc_pre(next) -> rmsnorm(next)` into one
 * `rmsnorm_ihc_junction` launch when supported. `tail` false stops behind ihc_post (an Engram sits
 * in front of the next layer and writes h between); `next` the head's collapse makes the last one
 * end in the final norm. Disabled during calibration runs (hooks inspect intermediates). */
/* The four-rank twin (ar_rmsnorm_ihc_junction_4rank) fuses [add_bf16 +] exact all_reduce +
 * rmsnorm_ihc_junction into one chained kernel at decode heights (kjRows4 = 8 keeps single-stream
 * depth-5..7 verify fused without hurting multi-sequence c=2..16). */
enum { kjRows4 = 8 };
inline int64_t junction_ar_rows(int world, int64_t max_tok) {
    if (world != 4) return 0;
    return (int64_t)kjRows4 < max_tok ? (int64_t)kjRows4 : max_tok;
}

struct Junction {
    rad_op op = 0, op_ar = 0;
    rad_op op_add = 0, op_reduce = 0;   /* the chain's add and all_reduce, for TP > 1 */
    int64_t ar_rows = 0, n = 0, hc = 0, hc_n = 0;
    int world = 1;
    bool tail = true;
    rad_buf a = 0, b = 0, post = 0, h = 0, xn = 0, y = 0, x = 0;
    rad_weight w_post = 0, fn = 0, scale = 0, base = 0, w_next = 0;
    ActQ codes{};
    explicit operator bool() const { return op != 0; }
    const ActQ* codes_if() const { return op && codes.q8 ? &codes : nullptr; }

    int declare(RadBuilder* bl, const Shape& s, const Geom& g, int64_t T, const Trunk& tr,
                rad_buf a_, rad_buf b_, rad_weight w_post_, const Hyper* next, rad_weight w_next_,
                rad_buf xn_, rad_op add_, rad_op reduce_, const Codes::Pair* pair = nullptr) {
        *this = Junction{};
        if (calib_dir() != nullptr || s.n_embd % 8) return RAD_OK;
        n = s.n_embd;
        hc = s.hc;
        hc_n = s.hc * s.n_embd;
        world = g.world;
        tail = next != nullptr;
        a = a_; b = b_; post = tr.post; h = tr.h;
        w_post = w_post_;
        if (tail) { fn = next->fn; scale = next->scale; base = next->base; w_next = w_next_; xn = xn_; }
        if (taps_on()) { y = tr.y; x = tail ? tr.x : 0; }
        op_add = add_;
        op_reduce = reduce_;
        const int64_t rows = tail && next->head ? s.hc : 2 * s.hc;
        std::vector<RadParam> ps = { RAD_RANGE("M", 1, T), RAD_INT("n", n), RAD_INT("hc", s.hc),
                                     RAD_INT("rows", rows), RAD_F64("eps", s.eps),
                                     RAD_F64("ihc_eps", s.eps), RAD_F64("hc_eps", s.hc_eps),
                                     RAD_INT("tail", tail ? 1 : 0), RAD_STR("dtype", "bf16") };
        if (tail && rows == 2 * s.hc) ps.push_back(RAD_F64("post_mag", s.hc_mag));
        std::vector<rad_weight> ws = { w_post };
        if (tail) ws.insert(ws.end(), { fn, scale, base, w_next });
        std::vector<rad_buf> rd = { a, post, h }, wr = { a, post, h };
        if (b) rd.push_back(b);
        if (xn) wr.push_back(xn);
        const bool qc = tail && pair && pair->q8 && pair->s8 && n % 128 == 0 && pair->g8 == 128;
        if (qc) {
            ps.push_back(RAD_INT("group", 128));
            wr.push_back(pair->q8);
            wr.push_back(pair->s8);
        }
        if (y) wr.push_back(y);
        if (x) wr.push_back(x);
        const int64_t jrows = junction_ar_rows(world, T);
        if (jrows > 0 && rad_op_declared(bl, "ar_rmsnorm_ihc_junction")) {
            ar_rows = jrows;
            std::vector<RadParam> pa = ps;
            pa[0] = RAD_RANGE("M", 1, ar_rows);
            pa.push_back(RAD_INT("world_size", world));
            const rad_op oa = rad_decl_op_optional(bl, "ar_rmsnorm_ihc_junction", pa.data(),
                                                   (int)pa.size(), ws.data(), (int)ws.size());
            if (oa) {
                rad_op_reads(bl, oa, rd.data(), (int)rd.size());
                rad_op_writes(bl, oa, wr.data(), (int)wr.size());
                op_ar = oa;
            }
        }
        if (rad_op_declared(bl, "rmsnorm_ihc_junction")) {
            const rad_op o = rad_decl_op_optional(bl, "rmsnorm_ihc_junction", ps.data(),
                                                  (int)ps.size(), ws.data(), (int)ws.size());
            if (o) {
                rad_op_reads(bl, o, rd.data(), (int)rd.size());
                rad_op_writes(bl, o, wr.data(), (int)wr.size());
                op = o;
            }
        }
        if (!op) op_ar = 0;
        if (world > 1 && !op_ar && !op_reduce) op = 0;
        if (op && qc) {
            codes.q8 = pair->q8;
            codes.s8 = pair->s8;
            codes.g8 = 128;
            codes.q8_fed = codes.q8_rot = true;
        }
        return RAD_OK;
    }
    void step(RadCtx* c, int64_t T) const {
        const RadOperand B = b ? brows(b, T) : RAD_NONE;
        auto issue = [&](rad_op o, RadOperand bb) {
            RAD_ISSUE_N(c, o, T, brows(a, T), bb, RAD_W(w_post), brows(post, T), brows(h, T),
                        tail ? RAD_W(fn) : RAD_NONE, tail ? RAD_W(scale) : RAD_NONE,
                        tail ? RAD_W(base) : RAD_NONE, tail ? RAD_W(w_next) : RAD_NONE,
                        xn ? brows(xn, T) : RAD_NONE, y ? brows(y, T) : RAD_NONE,
                        x ? brows(x, T) : RAD_NONE, codes.q8 ? brows(codes.q8, T) : RAD_NONE,
                        codes.s8 ? brows(codes.s8, T) : RAD_NONE);
        };
        if (op_ar && T <= ar_rows) { issue(op_ar, B); return; }
        if (world > 1) {
            if (b) RAD_ISSUE_N(c, op_add, T, brows(a, T), brows(b, T), brows(a, T));
            issue_all_reduce(c, op_reduce, a, T, n);
            issue(op, RAD_NONE);
            return;
        }
        issue(op, B);
    }
};

}  // namespace hyv4flash
#endif
