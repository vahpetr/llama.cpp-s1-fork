/* halo_shapes.cpp -- libhalo RadShapeFn hooks.
 * Shared host implementation lives in kernelcommon/rad_gpu_shapes.h. */

#include <algorithm>
#include <cstdlib>
#include <cstring>

#include "halo_plugin.h"
#include "rad_sample.h"

#define RAD_SHAPES_PFX     halo
#define RAD_SHAPES_UPFX    HALO
#define RAD_SHAPES_IS_R4D  0
#define RAD_SHAPES_IS_HALO 1

#include "rad_gpu_shapes.h"

/* plane_copy: src, ref and dst at [M, n] (dst may be one plane of a larger buffer at issue). */
extern "C" int halo_shape_plane_copy(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n");
    if (M <= 0 || n <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t dt = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = { opd(dt, M, n), opd(dt, M, n), opd(dt, M, n) };
    RAD_SHAPE_PICK(l);
}

extern "C" int halo_shape_dflash_conv_had_quant_i8g(const RadParam* p, int n_p, int operand,
                                                    RadOpdDesc* out) {
    const int64_t T    = pi(p, n_p, "T");
    const int64_t H    = pi(p, n_p, "hidden_size");
    const int64_t taps = pi(p, n_p, "taps");
    const int64_t NG   = pi(p, n_p, "NG");
    const int64_t grp  = pi(p, n_p, "group", 128);
    if (T <= 0 || H <= 0 || taps <= 0 || NG <= 0 || grp <= 0 || (H % grp) != 0)
        return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc list[] = {
        opd(D, T, H),
        opd(D, T, taps * NG),
        opd(D, taps, H),
        opd((uint32_t)RAD_I8, T, H),
        opd((uint32_t)RAD_F32, T, H / grp),
    };
    RAD_SHAPE_PICK(list);
}

extern "C" int halo_shape_dflash_conv_add_rmsnorm(const RadParam* p, int n_p, int operand,
                                                  RadOpdDesc* out) {
    const int64_t T    = pi(p, n_p, "T");
    const int64_t H    = pi(p, n_p, "hidden_size");
    const int64_t taps = pi(p, n_p, "taps");
    const int64_t NG   = pi(p, n_p, "NG");
    if (T <= 0 || H <= 0 || taps <= 0 || NG <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc list[] = {
        opd(D, T, H),
        opd(D, T, taps * NG),
        opd(D, taps, H),
        opd(D, T, H),
        opd((uint32_t)RAD_F32, H),
        opd(D, T, H),
    };
    RAD_SHAPE_PICK(list);
}

extern "C" int halo_shape_wres_read(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), s = pi(p, n_p, "streams", 3);
    if (M <= 0 || n <= 0 || s <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = { opd(D, M, s * n), opd((uint32_t)RAD_F32, s), opd(D, M, n) };
    RAD_SHAPE_PICK(l);
}

extern "C" int halo_shape_relu2_clamped_quant_fp8(const RadParam* p, int n_p, int operand,
                                                  RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), g = pi(p, n_p, "group", 32);
    if (M <= 0 || n <= 0 || g <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const int64_t ng = (n + g - 1) / g;
    const RadOpdDesc l[] = { opd(D, M, n), opd((uint32_t)RAD_F8E4M3, M, n),
                             opd((uint32_t)RAD_F32, M, ng), opd(D, M, n),
                             opd((uint32_t)RAD_I32, 1) };
    RAD_SHAPE_PICK(l);
}

extern "C" int halo_shape_relu2_clamped_had_quant_i8g(const RadParam* p, int n_p, int operand,
                                                      RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), g = pi(p, n_p, "group", 128);
    if (M <= 0 || n <= 0 || g <= 0 || (n % g) != 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const int64_t ng = n / g;
    const RadOpdDesc l[] = { opd(D, M, n), opd((uint32_t)RAD_I8, M, n),
                             opd((uint32_t)RAD_F32, M, ng), opd(D, M, n) };
    RAD_SHAPE_PICK(l);
}

extern "C" int halo_shape_wres_read_had_quant_i8g(const RadParam* p, int n_p, int operand,
                                                  RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), s = pi(p, n_p, "streams"),
                  g = pi(p, n_p, "group", 128);
    if (M <= 0 || n <= 0 || s <= 0 || g <= 0 || (n % g) != 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const int64_t ng = n / g;
    const RadOpdDesc l[] = { opd(D, M, s * n), opd((uint32_t)RAD_F32, s), opd((uint32_t)RAD_F32, n),
                             opd((uint32_t)RAD_I8, M, n), opd((uint32_t)RAD_F32, M, ng),
                             opd(D, M, n) };
    RAD_SHAPE_PICK(l);
}

extern "C" int halo_shape_wres_read_had_quant_i8g_dual(const RadParam* p, int n_p, int operand,
                                                       RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), s = pi(p, n_p, "streams"),
                  g = pi(p, n_p, "group", 128);
    if (M <= 0 || n <= 0 || s <= 0 || g <= 0 || (n % g) != 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const int64_t ng = n / g;
    const RadOpdDesc l[] = {
        opd(D, M, s * n),
        opd((uint32_t)RAD_F32, s), opd((uint32_t)RAD_F32, n),
        opd((uint32_t)RAD_F32, s), opd((uint32_t)RAD_F32, n),
        opd((uint32_t)RAD_I8, M, n), opd((uint32_t)RAD_F32, M, ng), opd(D, M, n),
        opd((uint32_t)RAD_I8, M, n), opd((uint32_t)RAD_F32, M, ng), opd(D, M, n),
    };
    RAD_SHAPE_PICK(l);
}

extern "C" int halo_shape_gdp_gate_norm_had_quant_i8g(const RadParam* p, int n_p, int operand,
                                                      RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), g = pi(p, n_p, "group", 128);
    if (M <= 0 || n <= 0 || g <= 0 || (n % g) != 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const int64_t ng = n / g;
    const RadOpdDesc l[] = { opd(D, M, n), opd(D, M, n), opd((uint32_t)RAD_F32, n),
                             opd((uint32_t)RAD_I8, M, n), opd((uint32_t)RAD_F32, M, ng),
                             opd(D, M, n) };
    RAD_SHAPE_PICK(l);
}

extern "C" int halo_shape_wres_write(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), s = pi(p, n_p, "streams", 3);
    if (M <= 0 || n <= 0 || s <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = { opd(D, M, n), opd(D, M, n), opd((uint32_t)RAD_F32, s),
                             opd((uint32_t)RAD_F32, s), opd(D, M, s * n) };
    RAD_SHAPE_PICK(l);
}

extern "C" int halo_shape_dsa_index_store(const RadParam* p, int n_p, int operand,
                                          RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), bs = pi(p, n_p, "block_size");
    if (M < 1 || n < 4 || (n % 4) != 0 || bs < 1) return RAD_E_UNSUPPORTED;
    const int64_t pages = (M + bs - 1) / bs + 2;
    const RadOpdDesc list[] = {
        opd((uint32_t)RAD_F8E4M3, M, n),
        opd((uint32_t)RAD_F32, M),
        opd_idx(M, 0, pages * bs, -1, (uint32_t)RAD_OPD_F_IDX_UNIQUE),
        opd((uint32_t)RAD_U8, pages, 1, bs, n + 4),
        opd_none(),
        opd_none(),
        opd_none(),
        opd_none(),
    };
    RAD_SHAPE_PICK(list);
}

extern "C" int halo_shape_dsa_token_score(const RadParam* p, int n_p, int operand,
                                          RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), H = pi(p, n_p, "heads");
    const int64_t win = pi(p, n_p, "window"), bs = pi(p, n_p, "block_size"),
                  S = pi(p, n_p, "seqs");
    if (M < 1 || n < 4 || (n % 4) != 0 || H < 1 || H > 64 || win < 0 || bs < 1 || S < 1)
        return RAD_E_UNSUPPORTED;
    const int64_t ctx = std::max<int64_t>(M, win + bs + 16);
    const int64_t blocks = (ctx + bs - 1) / bs, cols = blocks * bs,
                  pages = std::max<int64_t>(1, S * blocks);
    const RadOpdDesc list[] = {
        opd((uint32_t)RAD_F8E4M3, M, H, n),
        in_unit(opd((uint32_t)RAD_F32, M, H)),
        opd((uint32_t)RAD_F32, M, H),
        opd((uint32_t)RAD_U8, pages, 1, bs, n + 4),
        opd_idx(S, blocks, pages),
        opd_idx(M, 0, cols),
        opd_idx(S + 1, 0, M, -1, (uint32_t)RAD_OPD_F_IDX_CU),
        opd((uint32_t)RAD_F32, M, cols),
        opd_none(),
    };
    RAD_SHAPE_PICK(list);
}

extern "C" int halo_shape_dsa_token_select(const RadParam* p, int n_p, int operand,
                                           RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), topk = pi(p, n_p, "topk");
    const int64_t win = pi(p, n_p, "window"), bs = pi(p, n_p, "block_size"),
                  S = pi(p, n_p, "seqs");
    if (M < 1 || topk < 1 || win < 0 || bs < 1 || S < 1) return RAD_E_UNSUPPORTED;
    const int64_t ctx = std::max<int64_t>(M, topk + win + bs);
    const int64_t blocks = (ctx + bs - 1) / bs, cols = blocks * bs,
                  pages = std::max<int64_t>(1, S * blocks);
    const RadOpdDesc list[] = {
        opd((uint32_t)RAD_F32, M, cols),
        opd_idx(S, blocks, pages),
        opd_idx(M, 0, cols),
        opd_idx(S + 1, 0, M, -1, (uint32_t)RAD_OPD_F_IDX_CU),
        opd((uint32_t)RAD_I32, M, topk + win),
        opd((uint32_t)RAD_I32, M),
    };
    RAD_SHAPE_PICK(list);
}

extern "C" int halo_shape_router_sigmoid_gemm_topk_scatter(const RadParam* p, int n_p, int operand,
                                                           RadOpdDesc* out) {
    const int64_t M  = pi(p, n_p, "M");
    const int64_t K  = pi(p, n_p, "K");
    const int64_t ne = pi(p, n_p, "n_expert");
    const int64_t k  = pi(p, n_p, "top_k");
    if (M <= 0 || M > 64 || K <= 0 || (K % 16) != 0 || ne <= 0 || ne > 512 || k <= 0 || k > 32 ||
        k > ne || M * k > 1024)
        return RAD_E_UNSUPPORTED;
    const int64_t nl = pi(p, n_p, "n_local", ne);
    if (nl <= 0 || nl > ne) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc list[] = {
        opd(D, M, K),
        opd(D, ne, K),
        opd((uint32_t)RAD_F32, ne),
        opd((uint32_t)RAD_F32, M, ne),
        opd((uint32_t)RAD_I32, M, k),
        opd((uint32_t)RAD_F32, M, k),
        opd((uint32_t)RAD_I32, M * k),
        opd((uint32_t)RAD_I32, nl + 1),
        opd((uint32_t)RAD_I32, nl),
        opd((uint32_t)RAD_I32, M * k),
    };
    RAD_SHAPE_PICK(list);
}
