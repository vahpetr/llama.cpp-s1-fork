/* gen_shapes.cpp -- operand shape hooks for libgeneric's hardware-neutral GPU kernels. */
#include "gen_plugin.h"
#include "rad_plugin.h"
#include "rad_sample.h"

#include <cstdlib>
#include <cstring>

namespace {

constexpr uint32_t kF32  = (uint32_t)RAD_F32;
constexpr uint32_t kF16  = (uint32_t)RAD_F16;
constexpr uint32_t kBF16 = (uint32_t)RAD_BF16;
constexpr uint32_t kI32  = (uint32_t)RAD_I32;
constexpr uint32_t kI8   = (uint32_t)RAD_I8;
constexpr uint32_t kU8   = (uint32_t)RAD_U8;
constexpr uint32_t kI4   = (uint32_t)RAD_I4;
constexpr uint32_t kFP8  = (uint32_t)RAD_F8E4M3;

int64_t pi(const RadParam* p, int n_p, const char* k, int64_t dflt = 0) {
    return rad_param_geti(p, n_p, k, dflt);
}

uint32_t dt_par(const RadParam* p, int n_p, const char* k) {
    const char* s = rad_param_gets(p, n_p, k, nullptr);
    if (!s) return (uint32_t)RAD_DT_INVALID;
    if (!std::strcmp(s, "f32"))  return kF32;
    if (!std::strcmp(s, "f16"))  return kF16;
    if (!std::strcmp(s, "bf16")) return kBF16;
    if (!std::strcmp(s, "i32"))  return kI32;
    if (!std::strcmp(s, "i64"))  return (uint32_t)RAD_I64;
    if (!std::strcmp(s, "i8"))   return kI8;
    if (!std::strcmp(s, "u8"))   return kU8;
    if (!std::strcmp(s, "fp8") || !std::strcmp(s, "e4m3") || !std::strcmp(s, "f8e4m3"))
        return (uint32_t)RAD_F8E4M3;
    return (uint32_t)RAD_DT_INVALID;
}

uint32_t dt_act(const RadParam* p, int n_p, const char* k) {
    const uint32_t dt = dt_par(p, n_p, k);
    return dt == (uint32_t)RAD_DT_INVALID ? kBF16 : dt;
}

int64_t mhc_part_stride(int64_t hc) { return (hc * (hc + 2) + 1 + 3) / 4 * 4; }

int64_t scale_groups(int64_t n, int64_t group) {
    int64_t g = group;
    if (g <= 0 || g > n) g = n;
    return g > 0 ? (n + g - 1) / g : 0;
}

RadOpdDesc opd(uint32_t dt, int64_t d0, int64_t d1 = 0, int64_t d2 = 0, int64_t d3 = 0) {
    RadOpdDesc d{};
    d.dtype     = dt;
    d.fill      = RAD_FILL_NORMAL;
    d.idx_const = -1;
    const int64_t e[4] = { d0, d1, d2, d3 };
    for (int i = 0; i < 4 && e[i] != 0; ++i) d.shape[d.rank++] = e[i];
    return d;
}

RadOpdDesc opd_idx(int64_t d0, int64_t d1, int64_t idx_max, int64_t konst = -1,
                   uint32_t flags = 0) {
    RadOpdDesc d = opd(kI32, d0, d1);
    d.fill      = RAD_FILL_INDEX;
    d.idx_max   = idx_max;
    d.idx_const = konst;
    d.flags     = flags;
    return d;
}

RadOpdDesc opd_none(void) {
    RadOpdDesc d{};
    d.idx_const = -1;
    d.flags     = RAD_OPD_F_ABSENT;
    return d;
}

RadOpdDesc opd_sample_params(int64_t M) {
    return opd(kF32, M, (int64_t)(sizeof(RadSampleParams) / 4));
}

int pick(RadOpdDesc* out, int operand, const RadOpdDesc* list, int n) {
    if (!out || !list || n <= 0) return RAD_E_INVAL;
    for (int i = 0; i < n; ++i) {
        if (list[i].flags & RAD_OPD_F_ABSENT) continue;
        if (list[i].rank == 0 || list[i].rank > RAD_MAX_RANK) return RAD_E_UNSUPPORTED;
        for (uint32_t d = 0; d < list[i].rank; ++d)
            if (list[i].shape[d] <= 0) return RAD_E_UNSUPPORTED;
    }
    if (operand < 0 || operand >= n) return RAD_E_SHAPE;
    *out = list[operand];
    return RAD_OK;
}

#define PI(k)      pi(p, n_p, (k))
#define PID(k, d)  pi(p, n_p, (k), (d))
#define PS(k, d)   rad_param_gets(p, n_p, (k), (d))
#define DT(k)      dt_act(p, n_p, (k))
#define GEN_PICK(list) return pick(out, operand, (list), (int)(sizeof(list) / sizeof((list)[0])))
#define GEN_RET(...)                                                                               \
    do {                                                                                           \
        const RadOpdDesc _l[] = { __VA_ARGS__ };                                                   \
        return pick(out, operand, _l, (int)(sizeof(_l) / sizeof(_l[0])));                          \
    } while (0)

int shape_gather_rows(const RadParam* p, int n_p, int operand, RadOpdDesc* out, uint32_t dt) {
    const int64_t M = PI("M"), n = PI("n");
    GEN_RET(opd(dt, 4 * M, n), opd_idx(M, 0, 4 * M), opd(dt, M, n));
}

int shape_scatter_rows(const RadParam* p, int n_p, int operand, RadOpdDesc* out, uint32_t dt) {
    const int64_t M = PI("M"), n = PI("n");
    GEN_RET(opd(dt, M, n), opd_idx(M, 0, 4 * M, -1, RAD_OPD_F_IDX_UNIQUE), opd(dt, 4 * M, n));
}

enum { GEN_CONV_W_OPERAND = 1 };

void fill_layout(RadLayout* o, const char* tag, uint32_t dtype, long long r0, long long r1,
                 long long bytes) {
    std::memset(o, 0, sizeof(*o));
    o->tag = tag;
    o->dtype = dtype;
    o->rank = 2;
    o->shape[0] = r0;
    o->shape[1] = r1;
    o->align = 256;
    o->bytes = bytes;
}

int conv1d_geom_f32(const RadParam* p, int n_p, const RadTensor* pl, int n, long long* cout,
                    long long* cin, long long* k) {
    *cout = PI("cout");
    *cin  = PI("cin");
    *k    = PI("k");
    if (n != 1 || !pl || *cout <= 0 || *cin <= 0 || *k <= 0) return RAD_E_SHAPE;
    if (pl[0].dtype != RAD_F32 || rad_tensor_numel(&pl[0]) != *cout * *cin * *k) return RAD_E_SHAPE;
    return RAD_OK;
}

int convt_geom_f32(const RadParam* p, int n_p, const RadTensor* pl, int n, long long* cout,
                   long long* cin, long long* s, long long* k, long long* taps) {
    *cout = PI("cout");
    *cin  = PI("cin");
    *s    = PI("stride");
    *k    = PID("k", 2 * *s);
    if (n != 1 || !pl || *cout <= 0 || *cin <= 0 || *s <= 0 || *k < *s) return RAD_E_SHAPE;
    *taps = (*k + *s - 1) / *s;
    if (pl[0].dtype != RAD_F32 || rad_tensor_numel(&pl[0]) != *cin * *cout * *k) return RAD_E_SHAPE;
    return RAD_OK;
}

}  /* namespace */

extern "C" int gen_shape_dflash_markov(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = PI("M"), steps = PI("steps"), R = PI("rank"), V = PI("n_vocab");
    const int64_t astr = PID("anchor_stride", 1);
    const uint32_t D = DT("dtype");
    if (M <= 0 || steps <= 0 || R <= 0 || V <= 0 || astr < 1) return RAD_E_UNSUPPORTED;
    const int64_t tiles = (V + 63) / 64, rows = M * steps;
    GEN_RET(opd(D, rows, V), opd_idx((M - 1) * astr + 1, 0, V), opd(D, V, R), opd(D, V, R),
            opd(kF32, M, tiles), opd(kI32, M, tiles), opd(kI32, M, steps));
}

extern "C" int gen_shape_dflash_markov_f32(const RadParam* p, int n_p, int operand,
                                           RadOpdDesc* out) {
    const int rc = gen_shape_dflash_markov(p, n_p, operand, out);
    if (rc == RAD_OK && operand == 0) out->dtype = RAD_F32;
    return rc;
}

extern "C" int gen_shape_kv_len_trim(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t n = PI("max_seqs"), trim = PI("trim");
    GEN_RET(opd(kI32, n, 1), opd(kI32, trim, 1), opd(kI32, n, 1));
}

extern "C" int gen_shape_ssd_update(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    if (!std::strcmp(PS("state_form", ""), "anchor")) return RAD_E_UNSUPPORTED;
    const int64_t M = PI("M"), H = PI("heads"), P = PI("head_dim");
    const int64_t N = PI("d_state"), G = PI("groups");
    if (G < 1 || H % G) return RAD_E_UNSUPPORTED;
    const uint32_t D = DT("dtype");
    const int64_t history = !std::strcmp(PS("mode", ""), "verify") ? M : 1;
    GEN_RET(opd(D, M, H, P), opd(D, M, G, N), opd(D, M, G, N), opd(D, M, H),
            opd(kF32, H), opd(kF32, H), opd(kF32, H), opd(kF32, history + 1, H, P, N),
            opd_idx(1, history, history + 1, -1, RAD_OPD_F_IDX_UNIQUE),
            opd_idx(2, 0, M, -1, RAD_OPD_F_IDX_CU),
            opd_idx(1, 0, 0, 1), opd_idx(1, 0, 0, 1), opd(D, M, H, P));
}

extern "C" int gen_shape_sample_chain(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = PI("M"), nv = PI("n_vocab");
    RadOpdDesc u = opd(kF32, 2 * M);
    u.fill = RAD_FILL_SIGMOID;
    GEN_RET(opd(kF32, M, nv), opd_idx(M, 0, nv), u, opd(kI32, M, 3));
}

extern "C" int gen_shape_gdn_gated_rmsnorm(const RadParam* p, int n_p, int operand,
                                           RadOpdDesc* out) {
    const int64_t M = PI("M"), ch = PI("channels");
    GEN_RET(opd(kBF16, M, ch), opd(kBF16, M, ch), opd(kF32, ch), opd(kBF16, M, ch));
}

extern "C" int gen_shape_dequant_w4(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t N = PI("N"), K = PI("K"), g = PID("group", 128);
    if (N <= 0 || K <= 0 || g <= 0 || N % 16 || K % g) return RAD_E_UNSUPPORTED;
    GEN_RET(opd(kI4, N, K), opd(kI32, N / 16, (K / g) * 16), opd(kBF16, N, K));
}

extern "C" int gen_shape_had_quant_act_i8(const RadParam* p, int n_p, int operand,
                                          RadOpdDesc* out) {
    const int64_t M = PI("M"), n = PI("n");
    const uint32_t D = DT("dtype");
    GEN_RET(opd(D, M, n), opd(kI8, M, n), opd(kF32, M, 1));
}

/* libref's ref_had_rotate_shape: x, the signs (one i8 a column), y. */
extern "C" int gen_shape_had_rotate(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = PI("M"), n = PI("n"), blk = PI("block");
    if (M <= 0 || n <= 0 || blk < 2 || (blk & (blk - 1)) || n % blk) return RAD_E_UNSUPPORTED;
    const uint32_t D = DT("dtype");
    GEN_RET(opd(D, M, n), opd(kI8, 1, n), opd(D, M, n));
}

extern "C" int gen_shape_rmsnorm_had_quant_i8(const RadParam* p, int n_p, int operand,
                                              RadOpdDesc* out) {
    const int64_t M = PI("M"), n = PI("n");
    const uint32_t D = DT("dtype");
    GEN_RET(opd(D, M, n), opd(D, M, n), opd(kBF16, n), opd(kI8, M, n), opd(kF32, M, 1),
            opd(D, M, n));
}

extern "C" int gen_shape_gated_had_quant_i8(const RadParam* p, int n_p, int operand,
                                            RadOpdDesc* out) {
    const int64_t M = PI("M"), n = PI("n");
    const uint32_t D = DT("dtype");
    GEN_RET(opd(D, M, 2 * n), opd_none(), opd(kI8, M, n), opd(kF32, M, 1));
}

extern "C" int gen_shape_gdn_gated_norm_had_quant_i8(const RadParam* p, int n_p, int operand,
                                                     RadOpdDesc* out) {
    const int64_t M = PI("M"), n = PI("n"), hd = PI("head_dim");
    if (PI("zgrp") != 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = DT("dtype");
    GEN_RET(opd(D, M, n), opd(D, M, n), opd(kF32, hd), opd(kI8, M, n), opd(kF32, M, 1));
}

extern "C" int gen_shape_qsa_work(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = PI("M"), n = PI("n"), r = PID("ratio", 4), g = PID("ring", r);
    const int64_t s = PID("seqs", 1), W = PID("work", 1);
    if (n <= 0 || r <= 0 || g < r || s <= 0 || W <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = DT("dtype");
    GEN_RET(opd(D, M, n), opd_idx(M, 1, M * r), opd_idx(s + 1, 1, M + 1), opd(D, s, 1, g, n),
            opd_idx(s, 1, s), opd_idx(s, W, W), opd_none(), opd(D, W * r, n),
            opd(kI32, W), opd(kI32, W), opd(kI32, s));
}

extern "C" int gen_shape_qsa_tail_store(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = PI("M"), n = PI("n"), r = PID("ratio", 4), g = PID("ring", r);
    const int64_t s = PID("seqs", 1);
    if (n <= 0 || r <= 0 || g < r || s <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = DT("dtype");
    GEN_RET(opd(D, M, n), opd_idx(M, 1, M * r), opd_idx(s + 1, 1, M + 1), opd(D, s, 1, g, n),
            opd_idx(s, 1, s));
}

extern "C" int gen_shape_qsa_block_key(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = PI("M"), n = PI("n"), r = PID("ratio", 4);
    if (n <= 0 || r <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = DT("dtype");
    GEN_RET(opd(D, M * r, n), opd(kF32, n), opd_idx(M, 1, M), opd_idx(M, 1, M * r), opd(D, M, n));
}

extern "C" int gen_shape_quant_act_i8(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = PI("M"), n = PI("n"), g = PI("group");
    const uint32_t D = DT("dtype");
    GEN_RET(opd(D, M, n), opd(kI8, M, n), opd(kF32, M, 1),
            g > 0 && n % g == 0 ? opd(kF32, n / g, (M + 15) / 16 * 16) : opd_none());
}

extern "C" int gen_shape_dflash_conv(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t T = PI("T"), H = PI("hidden_size");
    const int64_t taps = PI("taps"), NG = PI("NG"), grp = PI("group_size");
    if (H <= 0 || grp <= 0 || NG <= 0 || taps <= 0 || H % (grp * 8) || NG != H / grp)
        return RAD_E_UNSUPPORTED;
    const uint32_t D = DT("dtype");
    GEN_RET(opd(D, T, H), opd(D, T, 2, taps, NG), opd(D, taps, H), opd(D, T, H));
}

extern "C" int gen_shape_dflash_select(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = PI("M"), steps = PI("steps"), K = PI("top_k");
    const int64_t R = PI("rank"), V = PI("n_vocab"), astr = PID("anchor_stride", 1);
    if (M <= 0 || astr < 1) return RAD_E_UNSUPPORTED;
    const uint32_t D = DT("dtype");
    const int64_t rows = M * steps;
    GEN_RET(opd_idx(rows, K, V), opd(kF32, rows, K), opd(D, rows, R),
            opd_idx((M - 1) * astr + 1, 0, V), opd(D, V, R), opd(D, V, R), opd(kI32, M, steps));
}

extern "C" int gen_shape_cast(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = PI("M"), n = PI("n");
    const uint32_t f = dt_par(p, n_p, "from"), t = dt_par(p, n_p, "to");
    if (!(f == kBF16 && (t == kBF16 || t == kF32 || t == kF16)) &&
        !(f == kF32 && (t == kBF16 || t == kF32)))
        return RAD_E_UNSUPPORTED;
    GEN_RET(opd(f, M, n), opd(t, M, n));
}

extern "C" int gen_shape_grid_embed(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = PI("M"), n = PI("n"), side = PI("side");
    const uint32_t D = DT("dtype");
    GEN_RET(opd(D, M, n), opd(D, side * side, n), opd_idx(4, M, side));
}

extern "C" int gen_shape_grid_embed_pad(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    return gen_shape_grid_embed(p, n_p, operand, out);
}

extern "C" int gen_shape_window_order(const RadParam*, int, int, RadOpdDesc*) {
    return RAD_E_UNSUPPORTED;
}

extern "C" int gen_shape_kda_update(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    if (!std::strcmp(PS("state_form", ""), "anchor")) return RAD_E_UNSUPPORTED;
    const int64_t M = PI("M"), H = PI("heads"), K = PI("head_k"), V = PI("head_v");
    const uint32_t D = DT("dtype");
    const uint32_t S = PI("state_fp16") ? (uint32_t)RAD_F16 : kF32;
    const int64_t history = !std::strcmp(PS("mode", ""), "verify") ? M : 1;
    GEN_RET(opd(D, M, H, K), opd(D, M, H, K), opd(D, M, H, V), opd(D, M, H, K), opd(D, M, H),
            opd(kF32, H), opd(kF32, H * K), opd(S, history + 1, H, V, K),
            opd_idx(1, history, history + 1, -1, RAD_OPD_F_IDX_UNIQUE),
            opd_idx(2, 0, M, -1, RAD_OPD_F_IDX_CU),
            opd_idx(1, 0, 0, 1), opd_idx(1, 0, 0, 1), opd(D, M, H, V));
}

extern "C" int gen_shape_raon_mhc_route(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = PI("M"), n = PI("n"), s = PI("streams");
    const uint32_t D = DT("dtype");
    const int64_t sel = 2 * s + (s - 1) * (s - 1);
    GEN_RET(opd(D, M, n * s), opd(D, sel, n * s), opd(kF32, 4), opd(kF32, sel),
            opd(kF32, M, s), opd(kF32, M, s), opd(kF32, M, s * s));
}

extern "C" int gen_shape_raon_mhc_agg(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = PI("M"), n = PI("n"), s = PI("streams");
    const uint32_t D = DT("dtype");
    GEN_RET(opd(D, M, n * s), opd(kF32, M, s), opd(D, M, n));
}

extern "C" int gen_shape_raon_mhc_mix(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = PI("M"), n = PI("n"), s = PI("streams");
    const uint32_t D = DT("dtype");
    GEN_RET(opd(D, M, n * s), opd(D, M, n), opd(kF32, M, s), opd(kF32, M, s * s), opd(D, M, n * s));
}

extern "C" int gen_shape_rda_v_scale(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = PI("M"), H = PI("heads"), D = PI("head_v");
    const uint32_t V = DT("dtype");
    GEN_RET(opd(V, M, H * D), opd(kF32, M, H), opd(kF32, M, H), opd(V, M, H * D));
}

extern "C" int gen_shape_mhc_pre(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = PI("M"), n = PI("n"), hc = PI("hc");
    const uint32_t D = DT("dtype");
    GEN_RET(opd(D, M, hc * n), opd(kF32, hc * (hc + 2), hc * n), opd(kF32, 3),
            opd(kF32, hc * (hc + 2)), opd(D, M, n), opd(kF32, M, hc), opd(kF32, M, hc * hc));
}

extern "C" int gen_shape_mhc_pre_rmsnorm_had_quant_i8g(const RadParam* p, int n_p, int operand,
                                                       RadOpdDesc* out) {
    const int64_t M = PI("M"), n = PI("n"), hc = PI("hc"), g = PID("group", 256);
    const uint32_t D = DT("dtype");
    if (n != 4096 || hc != 4 || (g != 128 && g != 256)) return RAD_E_UNSUPPORTED;
    GEN_RET(opd(D, M, hc * n), opd(kF32, hc * (hc + 2), hc * n), opd(kF32, 3),
            opd(kF32, hc * (hc + 2)), opd(kF32, n), opd(D, M, n), opd(kF32, M, hc),
            opd(kF32, M, hc * hc), opd(kI8, M, n), opd(kF32, M, n / g), opd(D, M, n));
}

extern "C" int gen_shape_mhc_pre_partial(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = PI("M"), n = PI("n"), hc = PI("hc"), chunks = PI("chunks");
    const uint32_t D = DT("dtype");
    GEN_RET(opd(D, M, hc * n), opd(kF32, hc * (hc + 2), hc * n),
            opd(kF32, M, chunks * mhc_part_stride(hc)));
}

extern "C" int gen_shape_mhc_pre_finish(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = PI("M"), n = PI("n"), hc = PI("hc"), chunk = PI("chunk");
    const int64_t chunks = chunk > 0 ? hc * n / chunk : 0;
    const uint32_t D = DT("dtype");
    GEN_RET(opd(kF32, M, chunks * mhc_part_stride(hc)), opd(D, M, hc * n), opd(kF32, 3),
            opd(kF32, hc * (hc + 2)), opd(D, M, n), opd(kF32, M, hc), opd(kF32, M, hc * hc));
}

extern "C" int gen_shape_mhc_post(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = PI("M"), n = PI("n"), hc = PI("hc");
    const uint32_t D = DT("dtype");
    GEN_RET(opd(D, M, n), opd(D, M, hc * n), opd(kF32, M, hc), opd(kF32, M, hc * hc),
            opd(D, M, hc * n));
}

extern "C" int gen_shape_mhc_contract(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = PI("M"), n = PI("n"), hc = PI("hc");
    const uint32_t D = DT("dtype");
    GEN_RET(opd(D, M, hc * n), opd(D, M, n));
}

extern "C" int gen_shape_mhc_head(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = PI("M"), n = PI("n"), hc = PI("hc");
    if (M <= 0 || n <= 0 || hc < 2 || hc > 8) return RAD_E_UNSUPPORTED;
    const uint32_t D = DT("dtype");
    GEN_RET(opd(D, M, hc * n), opd(kF32, hc, hc * n), opd(kF32, hc), opd(kF32, hc), opd(D, M, n));
}

extern "C" int gen_shape_binary(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = PI("M"), n = PI("n");
    const uint32_t D = DT("dtype");
    GEN_RET(opd(D, M, n), opd(D, M, n), opd(D, M, n));
}

extern "C" int gen_shape_unary(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = PI("M"), n = PI("n");
    const uint32_t D = DT("dtype");
    GEN_RET(opd(D, M, n), opd(D, M, n));
}

extern "C" int gen_shape_pair_argmax(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = PI("M"), n = PI("n");
    if (M <= 0 || n <= 0) return RAD_E_UNSUPPORTED;
    GEN_RET(opd(kF32, M, n, 2), opd(kI32, M), opd(kF32, M));
}

extern "C" int gen_shape_kv_resolve(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = PI("M"), blocks = PI("blocks"), slots = PI("slots");
    const int64_t pitch = PI("sel_pitch"), bbytes = PI("block_bytes");
    if (M <= 0 || blocks <= 0 || slots <= 0 || pitch <= 0 || bbytes <= 0) return RAD_E_UNSUPPORTED;
    GEN_RET(opd_idx(M, pitch, blocks), opd_idx(M, 0, pitch + 1), opd_idx(blocks, 0, slots, 0),
            opd_idx(slots, 0, blocks, 0), opd_idx(slots, 2, 2, 0), opd_idx(16, 0, 2, 0),
            opd(kU8, blocks, bbytes), opd(kU8, slots, bbytes));
}

extern "C" int gen_shape_silu_mul(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = PI("M"), n = PI("n");
    const uint32_t D = DT("dtype");
    GEN_RET(opd(D, M, 2 * n), opd(D, M, n));
}

extern "C" int gen_shape_attn_res_mix(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = PI("M"), n = PI("n"), nS = PI("n_state"), nQ = PI("n_query");
    if (M <= 0 || n <= 0 || nS < 0 || nQ <= 0) return RAD_E_UNSUPPORTED;
    GEN_RET(nS > 0 ? opd(kBF16, nS, M, n) : opd_none(), opd(kBF16, M, n), opd(kBF16, M, n),
            opd(kF32, nQ, n), opd(kF32, nQ, n), opd(kBF16, nQ, M, n));
}

extern "C" int gen_shape_lili_cand(const RadParam*, int, int, RadOpdDesc*) {
    return RAD_E_UNSUPPORTED;
}

extern "C" int gen_shape_lili_attn(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = PI("M"), S = PI("steps"), k = PI("k");
    const int64_t nh = PI("n_head"), hd = PI("head_dim");
    if (M <= 0 || S <= 0 || k <= 0 || nh <= 0 || hd <= 0) return RAD_E_UNSUPPORTED;
    const int64_t rows = (M + S * k - 1) / (S * k) * (S * k);
    GEN_RET(opd(kBF16, rows, 3 * nh * hd), opd(kF32, nh, 2 * S + 1), opd(kF32, nh),
            opd(kBF16, rows, nh * hd));
}

extern "C" int gen_shape_lili_factor(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = PI("M"), L = PI("L"), n = PI("n");
    if (M <= 0 || L <= 0 || n <= 0) return RAD_E_UNSUPPORTED;
    const int64_t rows = (M + L - 1) / L * L;
    GEN_RET(opd(kBF16, rows, n), opd(kBF16, rows / L, n), opd(kBF16, rows, 3 * n));
}

extern "C" int gen_shape_lili_walk(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = PI("M"), S = PI("steps"), k = PI("k"), n = PI("n");
    if (M <= 0 || S <= 0 || k <= 0 || n <= 0) return RAD_E_UNSUPPORTED;
    GEN_RET(opd(kBF16, M * S * k, 2 * n), opd(kBF16, M, n), opd_idx(M * S, k, 1000),
            opd(kI32, M, S), opd(kF32, M, S, k, k));
}

extern "C" int gen_shape_gemm_nt_bias(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = PI("M"), N = PI("N"), K = PI("K");
    const uint32_t D = DT("dtype");
    GEN_RET(opd(D, M, K), opd(D, N, K), opd(D, N), opd(D, M, N), opd(D, M, N));
}

extern "C" int gen_shape_gemm_nt(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = PI("M"), N = PI("N"), K = PI("K");
    const uint32_t D = DT("dtype");
    GEN_RET(opd(D, M, K), opd(D, N, K), opd(D, M, N));
}

extern "C" int gen_shape_sample_penalties(const RadParam* p, int n_p, int operand,
                                          RadOpdDesc* out) {
    const int64_t M = PI("M"), nv = PI("n_vocab");
    GEN_RET(opd(kF32, M, nv), opd_sample_params(M), opd_idx(M, 64, nv));
}

extern "C" int gen_shape_sample_dry(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = PI("M"), nv = PI("n_vocab");
    GEN_RET(opd(kF32, M, nv), opd_sample_params(M), opd_idx(M, 64, nv), opd_none());
}

extern "C" int gen_shape_sample_temp(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = PI("M"), nv = PI("n_vocab");
    GEN_RET(opd(kF32, M, nv), opd_sample_params(M));
}

extern "C" int gen_shape_sample_mask(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = PI("M"), nv = PI("n_vocab");
    if (nv <= 0) return RAD_E_UNSUPPORTED;
    GEN_RET(opd(kF32, M, nv), opd_sample_params(M), opd(kI32, M, (nv + 31) / 32));
}

extern "C" int gen_shape_sample_logit_bias(const RadParam* p, int n_p, int operand,
                                           RadOpdDesc* out) {
    const int64_t M = PI("M"), nv = PI("n_vocab");
    if (M <= 0 || nv <= 0) return RAD_E_UNSUPPORTED;
    GEN_RET(opd(kF32, M, nv), opd_idx(M, 0, nv, -1), opd(kF32, M));
}

extern "C" int gen_shape_sample_topk(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = PI("M"), nv = PI("n_vocab"), nc = 64;
    GEN_RET(opd(kF32, M, nv), opd_sample_params(M), opd(kI32, M, nc), opd(kF32, M, nc),
            opd(kI32, M, 2 * nc));
}

extern "C" int gen_shape_sample_argmax(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = PI("M"), nv = PI("n_vocab");
    GEN_RET(opd(kF32, M, nv), opd_sample_params(M), opd(kI32, M));
}

extern "C" int gen_shape_sample_logprobs(const RadParam* p, int n_p, int operand,
                                         RadOpdDesc* out) {
    const int64_t M = PI("M"), nv = PI("n_vocab"), k = PI("k");
    GEN_RET(opd(kF32, M, nv), opd_sample_params(M), opd(kF32, M, 2 + 2 * k));
}

extern "C" int gen_shape_sample_narrow(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = PI("M"), nc = PI("n_cand");
    GEN_RET(opd_idx(M, nc, nc), opd(kF32, M, nc), opd_sample_params(M));
}

extern "C" int gen_shape_sample_pick(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = PI("M"), nc = PI("n_cand");
    GEN_RET(opd_idx(M, nc, nc), opd(kF32, M, nc), opd_sample_params(M), opd(kI32, M));
}

extern "C" int gen_shape_layernorm(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = PI("M"), n = PI("n");
    const uint32_t D = DT("dtype");
    GEN_RET(opd(D, M, n), opd(D, n), opd(D, n), opd(D, M, n));
}

extern "C" int gen_shape_vq_euclidean(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = PI("M"), n = PI("n"), bins = PI("bins");
    if (M <= 0 || n <= 0 || bins <= 0) return RAD_E_UNSUPPORTED;
    GEN_RET(opd(kF32, M, n), opd(kF32, bins, n), opd(kI32, 1, M));
}

extern "C" int gen_rad_layout_conv1d_tap_f32(const RadParam* p, int n_p, int operand,
                                             const RadEncoding* enc, const int* sel,
                                             const RadTensor* pl, int n, RadLayout* out) {
    (void)sel;
    if (!out) return RAD_E_INVAL;
    if (operand != GEN_CONV_W_OPERAND) return RAD_E_UNSUPPORTED;
    if (!enc || !rad_enc_is(enc, "plain")) return RAD_E_DTYPE;
    long long co, ci, k;
    const int rc = conv1d_geom_f32(p, n_p, pl, n, &co, &ci, &k);
    if (rc != RAD_OK) return rc;
    fill_layout(out, "gen.conv1d.tap_major.f32", RAD_F32, co, k * ci, co * k * ci * 4);
    return RAD_OK;
}

extern "C" int gen_rad_layout_convt_phase_f32(const RadParam* p, int n_p, int operand,
                                              const RadEncoding* enc, const int* sel,
                                              const RadTensor* pl, int n, RadLayout* out) {
    (void)sel;
    if (!out) return RAD_E_INVAL;
    if (operand != GEN_CONV_W_OPERAND) return RAD_E_UNSUPPORTED;
    if (!enc || !rad_enc_is(enc, "plain")) return RAD_E_DTYPE;
    long long co, ci, st, k, tp;
    const int rc = convt_geom_f32(p, n_p, pl, n, &co, &ci, &st, &k, &tp);
    if (rc != RAD_OK) return rc;
    fill_layout(out, "gen.convt1d.phase_major.f32", RAD_F32, st * co, tp * ci,
                st * co * tp * ci * 4);
    return RAD_OK;
}

namespace {

int conv1d_tap_xfer(bool to_packed, const RadParam* p, int n_p, int operand,
                    const RadEncoding* enc, const int* sel, const RadTensor* pl, int n,
                    void* buf, int64_t bytes) {
    RadLayout L;
    const int rc = gen_rad_layout_conv1d_tap_f32(p, n_p, operand, enc, sel, pl, n, &L);
    if (rc != RAD_OK) return rc;
    if (bytes != L.bytes || !pl[0].data) return RAD_E_SHAPE;
    long long co, ci, k;
    conv1d_geom_f32(p, n_p, pl, n, &co, &ci, &k);
    float* plain = (float*)pl[0].data;
    float* packed = (float*)buf;
    for (long long o = 0; o < co; ++o)
        for (long long c = 0; c < ci; ++c)
            for (long long t = 0; t < k; ++t) {
                const long long pi_idx = (o * ci + c) * k + t;
                const long long pk_idx = (o * k + t) * ci + c;
                if (to_packed) packed[pk_idx] = plain[pi_idx];
                else           plain[pi_idx]  = packed[pk_idx];
            }
    return RAD_OK;
}

int convt_phase_xfer(bool to_packed, const RadParam* p, int n_p, int operand,
                     const RadEncoding* enc, const int* sel, const RadTensor* pl, int n,
                     void* buf, int64_t bytes) {
    RadLayout L;
    const int rc = gen_rad_layout_convt_phase_f32(p, n_p, operand, enc, sel, pl, n, &L);
    if (rc != RAD_OK) return rc;
    if (bytes != L.bytes || !pl[0].data) return RAD_E_SHAPE;
    long long co, ci, st, k, tp;
    convt_geom_f32(p, n_p, pl, n, &co, &ci, &st, &k, &tp);
    float* plain = (float*)pl[0].data;
    float* packed = (float*)buf;
    for (long long r = 0; r < st; ++r)
        for (long long o = 0; o < co; ++o)
            for (long long t = 0; t < tp; ++t)
                for (long long c = 0; c < ci; ++c) {
                    const long long tap = r + t * st;
                    const long long pk_idx = ((r * co + o) * tp + t) * ci + c;
                    if (to_packed)
                        packed[pk_idx] = tap < k ? plain[(c * co + o) * k + tap] : 0.0f;
                    else if (tap < k)
                        plain[(c * co + o) * k + tap] = packed[pk_idx];
                }
    return RAD_OK;
}

}  /* namespace */

extern "C" int gen_rad_relayout_conv1d_tap_f32(const RadParam* p, int n_p, int operand,
                                               const RadEncoding* enc, const int* sel,
                                               const RadTensor* pl, int n, void* dst,
                                               int64_t dst_bytes) {
    return conv1d_tap_xfer(true, p, n_p, operand, enc, sel, pl, n, dst, dst_bytes);
}

extern "C" int gen_rad_unrelayout_conv1d_tap_f32(const RadParam* p, int n_p, int operand,
                                                 const RadEncoding* enc, const int* sel,
                                                 const void* src, int64_t src_bytes,
                                                 const RadTensor* pl, int n) {
    return conv1d_tap_xfer(false, p, n_p, operand, enc, sel, pl, n, (void*)src, src_bytes);
}

extern "C" int gen_rad_relayout_convt_phase_f32(const RadParam* p, int n_p, int operand,
                                                const RadEncoding* enc, const int* sel,
                                                const RadTensor* pl, int n, void* dst,
                                                int64_t dst_bytes) {
    return convt_phase_xfer(true, p, n_p, operand, enc, sel, pl, n, dst, dst_bytes);
}

extern "C" int gen_rad_unrelayout_convt_phase_f32(const RadParam* p, int n_p, int operand,
                                                  const RadEncoding* enc, const int* sel,
                                                  const void* src, int64_t src_bytes,
                                                  const RadTensor* pl, int n) {
    return convt_phase_xfer(false, p, n_p, operand, enc, sel, pl, n, (void*)src, src_bytes);
}

extern "C" int gen_shape_qsa_select(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = PI("M"), nb = PI("blocks"), k = PI("topk");
    const int64_t r = PID("ratio", 4), s = PID("seqs", 1);
    if (nb <= 0 || k <= 0 || s <= 0) return RAD_E_UNSUPPORTED;
    GEN_RET(opd(kF32, M, nb), opd_idx(s, nb, nb), opd_idx(s, 1, nb + 1), opd_idx(M, 1, nb * r),
            opd_idx(s + 1, 1, M + 1, -1, RAD_OPD_F_IDX_CU), opd(kI32, M, k + 1),
            opd(kI32, M), opd(kI32, M));
}

extern "C" int gen_shape_row_topk(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = PI("M"), N = PI("N"), R = PI("R");
    if (R > 32) return RAD_E_UNSUPPORTED;
    const uint32_t D = DT("dtype");
    GEN_RET(opd(D, M, N), opd(kI32, M, R), opd(kF32, M, R), opd(kF32, M, R, 2), opd_none());
}

extern "C" int gen_shape_row_topk_merge(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = PI("M"), R = PI("R"), W = PI("world_size");
    if (R > 32) return RAD_E_UNSUPPORTED;
    GEN_RET(opd(kF32, M, W * R, 2), opd(kI32, M, R), opd(kF32, M, R));
}

extern "C" int gen_shape_dsa_query(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = PI("M"), n = PI("n");
    GEN_RET(opd(kBF16, M, n), opd(kFP8, M, n), opd(kF32, M, 1));
}

extern "C" int gen_shape_dsa_pool(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = PI("M"), n = PI("n"), ratio = PI("ratio");
    GEN_RET(opd(kBF16, M * ratio, 2 * n), opd(kF32, ratio, n), opd(kFP8, M, n), opd(kF32, M, 1),
            opd_none(), opd_none());
}

/* ---- Round 8 Bucket 1: shape hooks for migrated hardware-neutral ops ---- */

extern "C" int gen_shape_add_rmsnorm(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = PI("M"), n = PI("n");
    const uint32_t D = DT("dtype");
    GEN_RET(opd(D, M, n), opd(D, M, n), opd(kF32, n), opd(D, M, n));
}

extern "C" int gen_shape_embed_lookup(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = PI("M"), ne = PI("n_embd"), nv = PI("n_vocab"), vo = PI("vocab_offset");
    const uint32_t D = DT("dtype");
    GEN_RET(opd_idx(M, 0, vo + nv), opd(D, nv, ne), opd(D, M, ne));
}

extern "C" int gen_shape_embed_lookup_q(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = PI("M"), ne = PI("n_embd"), nv = PI("n_vocab"), vo = PI("vocab_offset");
    const uint32_t D = DT("dtype");
    GEN_RET(opd_idx(M, 0, vo + nv), opd(kFP8, nv, ne), opd(D, 1), opd(D, M, ne), opd_none());
}

extern "C" int gen_shape_fill(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = PI("M"), n = PI("n");
    GEN_RET(opd(DT("dtype"), M, n));
}

extern "C" int gen_shape_gated_quant_fp8(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = PI("M"), n = PI("n"), g = PID("group", GEN_I8_GROUP);
    if (g != GEN_I8_GROUP) return RAD_E_UNSUPPORTED;
    const uint32_t D = DT("dtype");
    GEN_RET(opd(D, M, 2 * n), opd(kFP8, M, n), opd(kF32, M, (n + g - 1) / g), opd(D, M, n));
}

extern "C" int gen_shape_gather_rows(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    return shape_gather_rows(p, n_p, operand, out, DT("dtype"));
}

extern "C" int gen_shape_gather_rows_u8(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    return shape_gather_rows(p, n_p, operand, out, kU8);
}

extern "C" int gen_shape_gather_rows_f32(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    return shape_gather_rows(p, n_p, operand, out, kF32);
}

extern "C" int gen_shape_gemm_nt_f32(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = PI("M"), N = PI("N"), K = PI("K");
    const char* wd = PS("w_dtype", "f32");
    uint32_t wdt = kF32;
    if (!std::strcmp(wd, "bf16")) wdt = kBF16;
    else if (std::strcmp(wd, "f32")) return RAD_E_UNSUPPORTED;
    GEN_RET(opd(kBF16, M, K), opd(wdt, N, K), opd(kF32, M, N));
}

extern "C" int gen_shape_gram_accum(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = PI("M"), n = PI("n"), g = PID("group", GEN_I8_GROUP);
    const char* dt = PS("dtype", nullptr);
    if (dt && !std::strcmp(dt, "bf16"))
        GEN_RET(opd(kBF16, M, n), opd_none(), opd(kF32, n, n));
    if (g != GEN_I8_GROUP) return RAD_E_UNSUPPORTED;
    const uint32_t q = dt && !std::strcmp(dt, "i8a8") ? kI8 : kFP8;
    GEN_RET(opd(q, M, n), opd(kF32, M, (n + g - 1) / g), opd(kF32, n, n));
}

extern "C" int gen_shape_grid_embed_cpe(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = PI("M"), n = PI("n"), side = PI("side"), npre = PID("n_prefix", 1);
    const uint32_t D = DT("dtype");
    GEN_RET(opd(D, M, n), opd(D, side * side, n), opd_idx(4, M, side),
            opd(D, npre > 0 ? npre : 1, n));
}

extern "C" int gen_shape_kv_store(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = PI("M"), hd = PI("head_dim"), kvh = PI("n_head_kv"), bs = PI("block_size");
    const uint32_t KV = DT("kv_dtype");
    if (M <= 0 || bs <= 0) return RAD_E_UNSUPPORTED;
    const int64_t nb = (M + bs - 1) / bs + 2;
    GEN_RET(opd(kBF16, M, kvh, hd), opd(kBF16, M, kvh, hd),
            opd_idx(M, 0, nb * bs, -1, RAD_OPD_F_IDX_UNIQUE), opd(KV, nb, kvh, bs, 2 * hd));
}

extern "C" int gen_shape_kv_store_streamed(const RadParam* p, int n_p, int operand,
                                           RadOpdDesc* out) {
    const int64_t M = PI("M"), hd = PI("head_dim"), kvh = PI("n_head_kv"), bs = PI("block_size");
    const uint32_t KV = DT("kv_dtype");
    if (M <= 0 || hd <= 0 || kvh <= 0 || bs <= 0 || M > bs) return RAD_E_UNSUPPORTED;
    if (KV != kFP8 && KV != kBF16) return RAD_E_UNSUPPORTED;
    const int64_t row = kvh * bs * 2 * hd * (KV == kBF16 ? 2 : 1);
    GEN_RET(opd(kBF16, M, kvh, hd), opd(kBF16, M, kvh, hd),
            opd_idx(M, 0, bs, -1, RAD_OPD_F_IDX_UNIQUE), opd(KV, 1, kvh, bs, 2 * hd),
            opd_idx(1, 0, 1, 0), opd(kU8, 1, row), opd_idx(1, 0, 1, 0));
}

extern "C" int gen_shape_mul_weight(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = PI("M"), n = PI("n"), wn = PI("scalar") ? 1 : n;
    const uint32_t D = DT("dtype");
    GEN_RET(opd(D, M, n), opd(D, 1, wn), opd(D, M, n));
}

extern "C" int gen_shape_multimax(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = PI("M"), n = PI("n");
    if (M <= 0 || n <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = DT("dtype");
    GEN_RET(opd(D, M, n), opd(kF32, 4), opd(kF32, 4), opd(D, M, n));
}

extern "C" int gen_shape_posemb_resample(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t Sh = PI("S_h"), Sw = PI("S_w"), Th = PI("T_h"), Tw = PI("T_w"), n = PI("n");
    const uint32_t D = DT("dtype");
    GEN_RET(opd(D, Sh * Sw, n), opd(D, Th * Tw, n));
}

extern "C" int gen_shape_qk_norm_rope_gate(const RadParam* p, int n_p, int operand,
                                           RadOpdDesc* out) {
    const int64_t M = PI("M"), hd = PI("head_dim"), nq = PI("n_head");
    const int64_t nkv = PI("n_head_kv"), rot = PI("rot");
    const bool no_norm = PID("no_norm", 0) != 0;
    const uint32_t Q = DT("q_dtype"), CS = PI("cs_f32") ? kF32 : kBF16;
    GEN_RET(nq ? opd(Q, M, nq * 2 * hd) : opd_none(), opd(Q, M, nkv * hd), opd(CS, M, rot),
            opd_idx(M, 0, M), (!no_norm && nq) ? opd(kF32, hd) : opd_none(),
            no_norm ? opd_none() : opd(kF32, hd),
            nq ? opd(Q, M, nq * hd) : opd_none(), opd(Q, M, nkv * hd), opd_none());
}

extern "C" int gen_shape_qk_norm_rope_gate_kv_store(const RadParam* p, int n_p, int operand,
                                                    RadOpdDesc* out) {
    return operand < 9 ? gen_shape_qk_norm_rope_gate(p, n_p, operand, out)
                       : gen_shape_kv_store(p, n_p, operand - 8, out);
}

extern "C" int gen_shape_qk_norm_rope_gate_kv_store_streamed(const RadParam* p, int n_p,
                                                             int operand, RadOpdDesc* out) {
    return operand < 9 ? gen_shape_qk_norm_rope_gate(p, n_p, operand, out)
                       : gen_shape_kv_store_streamed(p, n_p, operand - 8, out);
}

extern "C" int gen_shape_qkv_norm_rope(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = PI("M"), hd = PI("head_dim"), nq = PI("n_head"), nkv = PI("n_head_kv");
    GEN_RET(opd(kBF16, M, (nq ? nq : nkv) * hd), opd(kBF16, M, nkv * hd), opd(kBF16, M, nkv * hd),
            opd_idx(M, 0, 32768), opd(kF32, hd), opd(kF32, hd));
}

extern "C" int gen_shape_qkv_norm_rope_kv_store(const RadParam* p, int n_p, int operand,
                                                RadOpdDesc* out) {
    return operand < 6 ? gen_shape_qkv_norm_rope(p, n_p, operand, out)
                       : gen_shape_kv_store(p, n_p, operand - 4, out);
}

extern "C" int gen_shape_rope(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = PI("M"), hd = PI("head_dim"), nq = PI("n_head"), nkv = PI("n_head_kv");
    const int64_t row = (nq + 2 * nkv) * hd;
    const char* mode = PS("mode", "neox");
    const char* sec  = PS("sections", nullptr);
    int64_t nc = 0;
    for (const char* q = sec; q && *q;) {
        char* e = nullptr;
        (void)std::strtoll(q, &e, 10);
        if (e == q) break;
        ++nc;
        q = e;
    }
    const bool im = !std::strcmp(mode, "imrope") || !std::strcmp(mode, "imrope_gptj");
    const bool multi = nc > 0 && (!std::strcmp(mode, "mrope") || im ||
                                  !std::strcmp(mode, "axial"));
    if (multi && im) nc = 3;
    GEN_RET(opd(kBF16, M, row), multi ? opd_idx(nc, M, M) : opd_idx(M, 0, M));
}

extern "C" int gen_shape_rope_table(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = PI("M"), rot = PI("rot");
    GEN_RET(opd_idx(M, 0, M), opd(DT("dtype"), M, rot));
}

extern "C" int gen_shape_router_ernie_topk(const RadParam* p, int n_p, int operand,
                                           RadOpdDesc* out) {
    const int64_t M = PI("M"), ne = PI("n_expert"), k = PI("top_k");
    if (ne <= 0 || ne > 512 || k <= 0 || k > 32 || k > ne) return RAD_E_UNSUPPORTED;
    const uint32_t D = DT("dtype");
    GEN_RET(opd(D, M, 2 * ne), opd(kF32, ne), opd(kF32, ne), opd_idx(M, k, ne), opd(D, M, k));
}

extern "C" int gen_shape_router_sigmoid_topk(const RadParam* p, int n_p, int operand,
                                             RadOpdDesc* out) {
    const int64_t M = PI("M"), ne = PI("n_expert"), k = PI("top_k");
    const uint32_t D = DT("dtype");
    GEN_RET(opd(D, M, ne), opd(kF32, ne), opd_idx(M, k, ne), opd(D, M, k));
}

extern "C" int gen_shape_router_sigmoid_group_topk(const RadParam* p, int n_p, int operand,
                                                   RadOpdDesc* out) {
    const int64_t ne = PI("n_expert"), k = PI("top_k");
    const int64_t ng = PI("n_group"), kg = PI("topk_group");
    if (ne <= 0 || ne > 512 || k <= 0 || ng <= 0 || ng > 32 || ne % ng || ne / ng < 2 || kg <= 0 ||
        kg > ng || k > kg * (ne / ng))
        return RAD_E_UNSUPPORTED;
    return gen_shape_router_sigmoid_topk(p, n_p, operand, out);
}

extern "C" int gen_shape_router_sigmoid_topk_scatter(const RadParam* p, int n_p, int operand,
                                                     RadOpdDesc* out) {
    const int64_t M = PI("M"), ne = PI("n_expert"), k = PI("top_k"), nl = PID("n_local", ne);
    if (ne <= 0 || ne > 512 || k <= 0 || k > ne || nl <= 0 || nl > ne || M * k > 1024)
        return RAD_E_UNSUPPORTED;
    const uint32_t D = DT("dtype");
    GEN_RET(opd(D, M, ne), opd(kF32, ne), opd_idx(M, k, ne), opd(D, M, k), opd(kI32, M * k),
            opd(kI32, nl + 1), opd(kI32, nl), opd(kBF16, M, 1), opd(kI32, M * k));
}

extern "C" int gen_shape_router_sigmoid_group_topk_scatter(const RadParam* p, int n_p, int operand,
                                                           RadOpdDesc* out) {
    const int64_t ne = PI("n_expert"), k = PI("top_k");
    const int64_t ng = PI("n_group"), kg = PI("topk_group");
    if (ne <= 0 || ne > 512 || k <= 0 || ng <= 0 || ng > 32 || ne % ng || ne / ng < 2 || kg <= 0 ||
        kg > ng || k > kg * (ne / ng))
        return RAD_E_UNSUPPORTED;
    return gen_shape_router_sigmoid_topk_scatter(p, n_p, operand, out);
}

extern "C" int gen_shape_router_ernie_topk_scatter(const RadParam* p, int n_p, int operand,
                                                   RadOpdDesc* out) {
    const int64_t M = PI("M"), ne = PI("n_expert"), k = PI("top_k"), nl = PID("n_local", ne);
    if (ne <= 0 || ne > 512 || k <= 0 || k > ne || nl <= 0 || nl > ne || M * k > 1024)
        return RAD_E_UNSUPPORTED;
    const uint32_t D = DT("dtype");
    GEN_RET(opd(D, M, 2 * ne), opd(kF32, ne), opd(kF32, ne), opd_idx(M, k, ne), opd(D, M, k),
            opd(kI32, M * k), opd(kI32, nl + 1), opd(kI32, nl), opd(kI32, M * k));
}

extern "C" int gen_shape_router_topk(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = PI("M"), ne = PI("n_expert"), k = PI("top_k");
    if (ne <= 0 || ne > 256 || k <= 0 || k > ne) return RAD_E_UNSUPPORTED;
    const uint32_t D = DT("dtype");
    GEN_RET(opd(D, M, ne), opd(kI32, M, k), opd(D, M, k));
}

extern "C" int gen_shape_router_topk_scatter(const RadParam* p, int n_p, int operand,
                                             RadOpdDesc* out) {
    const int64_t M = PI("M"), ne = PI("n_expert"), k = PI("top_k"), nl = PID("n_local", ne);
    if (ne <= 0 || ne > 256 || k <= 0 || k > ne || M * k > 1024 || nl <= 0 || nl > ne)
        return RAD_E_UNSUPPORTED;
    const uint32_t D = DT("dtype");
    GEN_RET(opd(D, M, ne), opd(kI32, M, k), opd(D, M, k), opd(kI32, M * k), opd(kI32, nl + 1),
            opd(kI32, nl));
}

extern "C" int gen_shape_scale(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = PI("M"), n = PI("n");
    if (M <= 0 || n <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = DT("dtype");
    GEN_RET(opd(D, M, n), opd(D, 1), opd(D, M, n));
}

extern "C" int gen_shape_scatter_rows_bf16(const RadParam* p, int n_p, int operand,
                                           RadOpdDesc* out) {
    return shape_scatter_rows(p, n_p, operand, out, kBF16);
}

extern "C" int gen_shape_scatter_rows_u8(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    return shape_scatter_rows(p, n_p, operand, out, kU8);
}

extern "C" int gen_shape_rmsnorm(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = PI("M"), n = PI("n");
    const uint32_t D = DT("dtype");
    GEN_RET(opd(D, M, n), opd(kF32, n), opd(D, M, n));
}

extern "C" int gen_shape_norm_add_norm_route(const RadParam* p, int n_p, int operand,
                                             RadOpdDesc* out) {
    const uint32_t D = DT("dtype"), F = kF32;
    const int64_t M = PI("M"), n = PI("n");
    const int64_t ng = scale_groups(n, PID("group", 0));
    GEN_RET(opd(D, M, n), opd(F, n), opd(D, M, n), opd(F, n), opd(D, M, n), opd(F, n),
            opd(D, M, n), opd(F, n), opd(kI8, M, n), opd(F, M, ng));
}

extern "C" int gen_shape_join_add_scale(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = DT("dtype"), F = kF32;
    const int64_t M = PI("M"), n = PI("n");
    GEN_RET(opd(D, M, n), opd(F, n), opd(D, M, n), opd(F, n), opd(F, n), opd(D, M, n),
            opd(kBF16, 1), opd(F, n), opd(D, M, n));
}

extern "C" int gen_shape_moe_bias_add(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = PI("M"), N = PI("N"), ne = PI("n_expert"), k = PI("top_k");
    if (M <= 0 || N <= 0 || ne <= 0 || k <= 0) return RAD_E_UNSUPPORTED;
    GEN_RET(opd(DT("dtype"), M * k, N), opd(kF32, ne, N),
            opd_idx(ne + 1, 0, M * k + 1, -1, (uint32_t)RAD_OPD_F_IDX_PREFIX));
}
