#pragma once

#include "r3d_plugin.h"
#include <iterator>

namespace r3d_i8_gemm {

inline constexpr RadParamSpec params[]{
    {"M", RAD_P_INT, RAD_REQUIRED}, {"N", RAD_P_INT, RAD_REQUIRED}, {"K", RAD_P_INT, RAD_REQUIRED},
    {"group", RAD_P_INT, RAD_REQUIRED}, {"dtype", RAD_P_STR, RAD_REQUIRED}, {"pb1", RAD_P_INT, RAD_OPTIONAL},
    {"pb2", RAD_P_INT, RAD_OPTIONAL}, {"split_n", RAD_P_INT, RAD_OPTIONAL}, {"w_rb", RAD_P_INT, RAD_OPTIONAL}};
inline constexpr RadOperandSpec operands[]{
    {"a", RAD_OPD_IN, 0}, {"a_scale", RAD_OPD_IN, 1}, {"b", RAD_OPD_WEIGHT, 0}, {"b_scale", RAD_OPD_WEIGHT, 0},
    {"y", RAD_OPD_OUT, 0}, {"a_sum", RAD_OPD_IN, 1}, {"b_ref", RAD_OPD_WEIGHT, 1}};

inline constexpr RadConstraint native_constraints[]{
    {"dtype", RAD_C_IN, 0, "i8a8 i8a8h"}, {"group", RAD_C_EQ, R3D_W8_GROUP}, {"M", RAD_C_GE, 1},
    {"K", RAD_C_DIV, 128}, {"N", RAD_C_GE, 1}};
inline constexpr RadKernelInfo native{
    "gemm_nt_q_i8a8", "gemm_nt_q", "gemm",
    "the int8 trunk grid (i8a8, and i8a8h, its rotated twin): signed int8 codes against row-major "
    "int8 activations, the group's integer sub-sum scaled by the activation's (row, group) scale "
    "and the weight's (row, group) scale",
    "group 128, K a multiple of it, every M; below M = 128 a wave is a 16-column tile over one "
    "16-row tile (M <= 16) or two, the weight read from global at each step; from M = 128 a block "
    "is a 128x128 output tile with a group of both operands staged in LDS, so a prefill chunk "
    "reads the weight once per 128 rows",
    "I8 a row-major with an f32 scale per (row, 128 of K) -- quant_act_i8g's output, or "
    "had_quant_act_i8g's at i8a8h; I8 codes b with a bf16 scale per (row, 128 of K), bf16 y, fp32 "
    "accumulation in ascending group order; the sub-sums are exact integers under 2^24, and the "
    "store is the only narrowing; each group term rounds as quant_dot's (two multiplies, an add, "
    "none fused), so the row is bit-identical to the reference; no zero point, so both sums are absent",
    RAD_DOMAIN_DEVICE, R3D_PRIO_GEMM_FP8, native_constraints, std::size(native_constraints), nullptr, 0, nullptr,
    nullptr, nullptr, r3d_rad_gemm_nt_q_i8a8, nullptr, nullptr, nullptr, r3d_shape_gemm_nt_q_i8a8};


/* ---- libhalo's IQ8R rows (r3dh_gemm_i8a8.hip, r3dh_i8_layout.cpp) -------------------------------------
 *
 * The same int8 kernels at IQ8R's group, over the weight in libhalo's stored form: codes in the
 * 64-byte fragment order (tag r4d.i8h.w.frag64), one bf16 scale per (row, 256 of K) in tile-major
 * order (r4d.iq8r.s.t16; the product of IQ8R's two scale levels, rounded once). They are the only IQ8R rows (the earlier
 * adapted libr3d rows were dropped: they served no shape these two do not), so one weight has one stored
 * form in every band. The hooks write and read BOTH weight operands (b, b_scale); no unrelayout and no
 * operand description (the selftest's generic cases feed canonical planes, these rows read the stored
 * form: gemm_nt_q is checked by value through rad-kbench, which runs the layout hooks). */
extern "C" int r3dh_rad_gemm_i8a8_m16(const RadArgs*, RadStream);
extern "C" int64_t r3dh_rad_gemm_i8a8_m16_scratch(const RadArgs*);
extern "C" int r3dh_rad_gemm_i8a8_tiled(const RadArgs*, RadStream);
extern "C" int halo_rad_layout_i8_block(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, RadLayout*);
extern "C" int halo_rad_relayout_i8_block(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, void*, int64_t);
/* The container-form row (gemm_i8a8_row): the prefill tile over the weight's own row-major bytes,
 * named by w_rb 1. Its layout hook is the identity (halo_rad_layout_i8_rowmajor, kernelcommon's
 * rad_gpu_fp8_layout.h via libhalo/halo_fp8_layout.cpp): the stored plane IS the container's
 * row-major form, so there is no relayout and no unrelayout. */
extern "C" int r3dh_rad_gemm_i8a8_row(const RadArgs*, RadStream);
extern "C" int halo_rad_layout_i8_rowmajor(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, RadLayout*);
/* The K-parallel multi-slice row (gemm_i8a8_multi_m16): up to five int8 linears in one launch. Its
 * weight hooks are the i8_multi wrappers (libhalo/halo_fp8_layout.cpp) over the i8_block hooks --
 * each slice's weight in gemm_nt_q's stored form at that slice's N. */
extern "C" int r3dh_rad_gemm_i8a8_multi(const RadArgs*, RadStream);
extern "C" int halo_rad_layout_i8_multi(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, RadLayout*);
extern "C" int halo_rad_relayout_i8_multi(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, void*, int64_t);
extern "C" int halo_rad_unrelayout_i8_multi(const RadParam*, int, int, const RadEncoding*, const int*, const void*, int64_t, const RadTensor*, int);

inline constexpr RadConstraint halo_iq8r_m16_constraints[]{
    {"dtype", RAD_C_IN, 0, "i8a8h"}, {"group", RAD_C_EQ, 256}, {"M", RAD_C_GE, 1}, {"M", RAD_C_LE, 64},
    {"K", RAD_C_GE, 256}, {"K", RAD_C_DIV, 256}, {"N", RAD_C_GE, 16}, {"N", RAD_C_DIV, 16}};
inline constexpr RadKernelInfo halo_iq8r_m16{
    "gemm_nt_q_iq8r_halo_m16", "gemm_nt_q", "gemm",
    "libhalo's gemm_iq8r_nt_m16: a wave a 16-column tile over up to four 16-row tiles, the iu8 wave matrix "
    "accumulating in int32 over a 256-K scale block (two 128-K units) and folding once; at one row tile a "
    "GEMV with its own split law",
    "group 256, dtype i8a8h, M <= 64, K a multiple of 256, N a multiple of 16; the weight in the stored form "
    "this row's relayout hook writes",
    "I8 a row-major with an f32 scale per (row, 256 of K) (had_quant_act_i8g's at group 256), the rotated I8 "
    "weight in the 64-byte fragment order with a bf16 scale per (row, 256 of K) tile-major (the product of "
    "IQ8R's two levels), bf16 y; the 256-K sub-sum is an exact int32, folded once as quant_dot's",
    RAD_DOMAIN_DEVICE, R3D_PRIO_GEMM_FP8 + 10, halo_iq8r_m16_constraints, std::size(halo_iq8r_m16_constraints), nullptr, 0, nullptr,
    nullptr, nullptr, r3dh_rad_gemm_i8a8_m16, r3dh_rad_gemm_i8a8_m16_scratch, halo_rad_layout_i8_block, halo_rad_relayout_i8_block};

inline constexpr RadConstraint halo_iq8r_tiled_constraints[]{
    {"dtype", RAD_C_IN, 0, "i8a8h"}, {"group", RAD_C_EQ, 256}, {"M", RAD_C_GE, 1},
    {"K", RAD_C_GE, 256}, {"K", RAD_C_DIV, 256}, {"N", RAD_C_GE, 128}, {"N", RAD_C_DIV, 128}};
inline constexpr RadKernelInfo halo_iq8r_tiled{
    "gemm_nt_q_iq8r_halo_tiled", "gemm_nt_q", "gemm",
    "libhalo's gemm_iq8r_tiled: the 128x128 (or 64x128) LDS tile over int8 operands staged as bytes, four 64-K "
    "tiles a 256-K scale block and one fold per block; up to 64 rows the narrow kernel, as libhalo's launch",
    "group 256, dtype i8a8h, any M, K a multiple of 256, N a multiple of 128; the weight in the stored form "
    "this row's relayout hook writes; ranks below gemm_nt_q_iq8r_halo_m16 (65 against 70) so M <= 64 runs "
    "there",
    "as gemm_nt_q_iq8r_halo_m16: I8 a with an f32 scale per (row, 256 of K), the weight in libhalo's stored "
    "form, bf16 y",
    RAD_DOMAIN_DEVICE, R3D_PRIO_GEMM_FP8 + 5, halo_iq8r_tiled_constraints, std::size(halo_iq8r_tiled_constraints), nullptr, 0, nullptr,
    nullptr, nullptr, r3dh_rad_gemm_i8a8_tiled, nullptr, halo_rad_layout_i8_block, halo_rad_relayout_i8_block};

/* ---- libhalo's group-128 int8 rows (the same r3dh_gemm_i8a8.hip and hooks as the IQ8R pair above) --------
 *
 * libhalo's gemm_i8a8_nt_m16 and gemm_i8a8_tiled at the trunk grid (i8a8, i8a8h; one scale per 128 of K on
 * both sides), over the weight in libhalo's stored form (the same halo_rad_layout_i8_block / relayout_i8_block
 * as the IQ8R rows: one stored form per weight). Above the native row, which stays as the fallback for the
 * shapes these two refuse (N not a multiple of 16, or of 128 above 64 rows). No unrelayout and no operand
 * description, as the IQ8R rows: checked by value through rad-kbench. */
inline constexpr RadConstraint halo_i8a8_m16_constraints[]{
    {"dtype", RAD_C_IN, 0, "i8a8 i8a8h"}, {"group", RAD_C_EQ, 128}, {"M", RAD_C_GE, 1}, {"M", RAD_C_LE, 64},
    {"K", RAD_C_GE, 128}, {"K", RAD_C_DIV, 128}, {"N", RAD_C_GE, 16}, {"N", RAD_C_DIV, 16}};
inline constexpr RadKernelInfo halo_i8a8_m16{
    "gemm_nt_q_i8a8_halo_m16", "gemm_nt_q", "gemm",
    "libhalo's gemm_i8a8_nt_m16: a wave a 16-column tile over up to four 16-row tiles, the iu8 wave matrix "
    "accumulating in int32 over a 128-K block and folding once; at one row tile a GEMV with its own split law",
    "group 128, dtype i8a8 or i8a8h, M <= 64, K a multiple of 128, N a multiple of 16; the weight in the stored "
    "form this row's relayout hook writes",
    "I8 a row-major with an f32 scale per (row, 128 of K) (had_quant_act_i8g's at i8a8h), the I8 weight in the "
    "64-byte fragment order with a bf16 scale per (row, 128 of K) tile-major, bf16 y; the 128-K sub-sum is an "
    "exact int32, folded once as quant_dot's",
    RAD_DOMAIN_DEVICE, R3D_PRIO_GEMM_FP8 + 10, halo_i8a8_m16_constraints, std::size(halo_i8a8_m16_constraints), nullptr, 0, nullptr,
    nullptr, nullptr, r3dh_rad_gemm_i8a8_m16, r3dh_rad_gemm_i8a8_m16_scratch, halo_rad_layout_i8_block, halo_rad_relayout_i8_block};

inline constexpr RadConstraint halo_i8a8_tiled_constraints[]{
    {"dtype", RAD_C_IN, 0, "i8a8 i8a8h"}, {"group", RAD_C_EQ, 128}, {"M", RAD_C_GE, 1},
    {"K", RAD_C_GE, 128}, {"K", RAD_C_DIV, 128}, {"N", RAD_C_GE, 128}, {"N", RAD_C_DIV, 128}};
inline constexpr RadKernelInfo halo_i8a8_tiled{
    "gemm_nt_q_i8a8_halo_tiled", "gemm_nt_q", "gemm",
    "libhalo's gemm_i8a8_tiled: the 128x128 (or 64x128) LDS tile over int8 operands staged as bytes, one fold per "
    "128-K block; up to 64 rows the narrow kernel, as libhalo's launch",
    "group 128, dtype i8a8 or i8a8h, any M, K a multiple of 128, N a multiple of 128; the weight in the stored form "
    "this row's relayout hook writes; ranks below gemm_nt_q_i8a8_halo_m16 (65 against 70) so M <= 64 runs there",
    "as gemm_nt_q_i8a8_halo_m16: I8 a with an f32 scale per (row, 128 of K), the weight in libhalo's stored form, bf16 y",
    RAD_DOMAIN_DEVICE, R3D_PRIO_GEMM_FP8 + 5, halo_i8a8_tiled_constraints, std::size(halo_i8a8_tiled_constraints), nullptr, 0, nullptr,
    nullptr, nullptr, r3dh_rad_gemm_i8a8_tiled, nullptr, halo_rad_layout_i8_block, halo_rad_relayout_i8_block};

/* libhalo's group-128 rows at a weight scale constant over 8 or 32 rows (w_rb): the plane holds
 * each row's block value, so the per-row tile's launch reads it as it is. They rank above the tiled
 * row (66 and 67 against 65) so a band that carries w_rb runs here; libr4d's distinct rb kernels
 * fold one scale a lane or a wave to save registers on gfx1201, which this tile does not need. */
extern "C" int r3dh_rad_gemm_i8a8_rb8_tiled(const RadArgs*, RadStream);
extern "C" int r3dh_rad_gemm_i8a8_rb32_tiled(const RadArgs*, RadStream);

inline constexpr RadConstraint halo_i8a8_rb8_constraints[]{
    {"dtype", RAD_C_IN, 0, "i8a8 i8a8h"}, {"group", RAD_C_EQ, 128}, {"M", RAD_C_GE, 1},
    {"K", RAD_C_GE, 128}, {"K", RAD_C_DIV, 128}, {"N", RAD_C_GE, 128}, {"N", RAD_C_DIV, 128},
    {"w_rb", RAD_C_GE, 8}, {"w_rb", RAD_C_DIV, 8}};
inline constexpr RadKernelInfo halo_i8a8_rb8{
    "gemm_i8a8_rb8_tiled", "gemm_nt_q", "gemm",
    "gemm_i8a8_tiled at a weight scale constant over 8 rows: the plane holds each row's block value, "
    "so the per-row tile's launch serves it unchanged",
    "group 128, dtype i8a8 or i8a8h, any M, K and N a multiple of 128, w_rb a multiple of 8; the "
    "weight in the stored form this row's relayout hook writes; ranks above gemm_nt_q_i8a8_halo_tiled "
    "(66 against 65) so a w_rb band runs here",
    "i8 A with an f32 scale per (row, 128 K), i8 W with a bf16 scale per 8 ROWS per 128 K (each row "
    "of the plane holding its block's), bf16 y",
    RAD_DOMAIN_DEVICE, R3D_PRIO_GEMM_FP8 + 6, halo_i8a8_rb8_constraints, std::size(halo_i8a8_rb8_constraints), nullptr, 0, nullptr,
    nullptr, nullptr, r3dh_rad_gemm_i8a8_rb8_tiled, nullptr, halo_rad_layout_i8_block, halo_rad_relayout_i8_block};

inline constexpr RadConstraint halo_i8a8_rb32_constraints[]{
    {"dtype", RAD_C_IN, 0, "i8a8 i8a8h"}, {"group", RAD_C_EQ, 128}, {"M", RAD_C_GE, 1},
    {"K", RAD_C_GE, 128}, {"K", RAD_C_DIV, 128}, {"N", RAD_C_GE, 128}, {"N", RAD_C_DIV, 128},
    {"w_rb", RAD_C_GE, 32}, {"w_rb", RAD_C_DIV, 32}};
inline constexpr RadKernelInfo halo_i8a8_rb32{
    "gemm_i8a8_rb32_tiled", "gemm_nt_q", "gemm",
    "gemm_i8a8_rb8_tiled at a weight scale per 32 rows: the per-row tile's launch, as rb8",
    "group 128, dtype i8a8 or i8a8h, any M, K and N a multiple of 128, w_rb a multiple of 32; the "
    "weight in the stored form this row's relayout hook writes; ranks above gemm_i8a8_rb8_tiled "
    "(67 against 66) so a w_rb band of 32 runs here",
    "i8 A with an f32 scale per (row, 128 K), i8 W with a bf16 scale per 32 ROWS per 128 K (each row "
    "of the plane holding its block's), bf16 y",
    RAD_DOMAIN_DEVICE, R3D_PRIO_GEMM_FP8 + 7, halo_i8a8_rb32_constraints, std::size(halo_i8a8_rb32_constraints), nullptr, 0, nullptr,
    nullptr, nullptr, r3dh_rad_gemm_i8a8_rb32_tiled, nullptr, halo_rad_layout_i8_block, halo_rad_relayout_i8_block};
/* ---- the container-form row (gemm_i8a8_row, libr4d's): the same prefill tile over the weight's
 * own row-major bytes. libr4d ranks it at GEMM_I8_M16 + 1, above the fragment rows it competes with
 * at w_rb 1; here that is GEMM_FP8 + 11, above the halo m16 (+ 10) and tiled (+ 5). Its layout hook
 * is the identity -- the stored plane IS the container's row-major form -- so it carries no relayout
 * and no unrelayout, and check_table names it for that. */
inline constexpr RadConstraint container_row_constraints[]{
    {"dtype", RAD_C_IN, 0, "i8a8"}, {"group", RAD_C_EQ, 128}, {"M", RAD_C_GE, 1},
    {"K", RAD_C_GE, 128}, {"K", RAD_C_DIV, 128}, {"N", RAD_C_GE, 128}, {"N", RAD_C_DIV, 128},
    {"w_rb", RAD_C_EQ, 1}};
inline constexpr RadKernelInfo container_row{
    "gemm_i8a8_row", "gemm_nt_q", "gemm",
    "libr4d's gemm_i8a8_row: gemm_nt_q_i8a8_halo_tiled over the container's own bytes -- row-major int8 "
    "codes and a bf16 scale per (row, 128 of K), the prefill tile's MMA and fold. Named by w_rb 1, which "
    "the fragment rows do not read, so a text linear is unchanged. A per-request tower (vision-tower "
    "placement ram) reads the weight where it lies; a fragment relayout cannot",
    "any M; K and N multiples of 128; group 128; w_rb 1; dtype i8a8; the weight in the container's own "
    "row-major form (this row's identity layout hook)",
    "i8 A with an f32 scale per (row, 128 K), i8 W row-major with a bf16 scale per row per 128 K, bf16 C; "
    "the 128-K sub-sum is an exact int32 folded as quant_dot's, so the bytes are gemm_nt_q_i8a8_halo_tiled's "
    "over the same weight",
    RAD_DOMAIN_DEVICE, R3D_PRIO_GEMM_FP8 + 11, container_row_constraints, std::size(container_row_constraints), nullptr, 0, nullptr,
    nullptr, nullptr, r3dh_rad_gemm_i8a8_row, nullptr, halo_rad_layout_i8_rowmajor, nullptr};

/* ---- the K-parallel multi-slice row (gemm_i8a8_multi_m16, libr4d's): up to five int8 linears in
 * one launch, a block a 16-row tile of one slice's weight. libr4d ranks it R4D_PRIO_ONLY; its weight
 * hooks are the i8_multi wrappers over the i8_block hooks, so it carries the full layout/relayout/
 * unrelayout trio and joins kChained (libr4d chains it). M <= 16 is one token tile, so the kpar
 * body runs at NT = 1. */
inline constexpr RadConstraint multi_constraints[]{
    {"M", RAD_C_GE, 1}, {"M", RAD_C_LE, 16}, {"K", RAD_C_DIV, 128}, {"N0", RAD_C_DIV, 16},
    {"group", RAD_C_EQ, 128}, {"dtype", RAD_C_IN, 0, "i8a8 i8a8h"}};
inline constexpr RadKernelInfo multi_m16{
    "gemm_i8a8_multi_m16", "gemm_nt_q_multi", "gemm",
    "libr4d's gemm_i8a8_multi_m16: up to five gemm_nt_q_i8a8_halo_m16 K-parallel tiles in one launch, "
    "a block a 16-row tile of one slice's weight; each slice's output is that linear's K-parallel bytes",
    "M <= 16; K a multiple of 128; each N a multiple of 16; every y 16-byte aligned; the weights in "
    "gemm_nt_q's stored form at each slice's N (this row's i8_multi hooks)",
    "gemm_nt_q_i8a8_halo_m16's: i8 A with an f32 scale per (row, 128 K), i8 W with a bf16 scale per "
    "ROW per 128 K, bf16 C; the K-parallel tile's fold is within f32 rounding of the product",
    RAD_DOMAIN_DEVICE, R3D_PRIO_ONLY, multi_constraints, std::size(multi_constraints), nullptr, 0, nullptr,
    nullptr, nullptr, r3dh_rad_gemm_i8a8_multi, nullptr, halo_rad_layout_i8_multi,
    halo_rad_relayout_i8_multi, nullptr, halo_rad_unrelayout_i8_multi};
#ifdef R3D_DENSE_IQR
extern "C" int r3d_rad_gemm_iqr(const RadArgs*, RadStream);
extern "C" int r3d_shape_gemm_iqr(const RadParam*, int, int, RadOpdDesc*);
extern "C" int r3d_rad_layout_iqr(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, RadLayout*);
extern "C" int r3d_rad_relayout_iqr(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, void*, int64_t);
extern "C" int r3d_rad_unrelayout_iqr(const RadParam*, int, int, const RadEncoding*, const int*, const void*, int64_t, const RadTensor*, int);
inline constexpr RadConstraint packed_constraints[]{
    {"dtype", RAD_C_IN, 0, "i8a8h"}, {"group", RAD_C_EQ, 128}, {"M", RAD_C_GE, 1}, {"M", RAD_C_LE, 2048},
    {"N", RAD_C_GE, 128}, {"N", RAD_C_DIV, 128}, {"K", RAD_C_GE, 128}, {"K", RAD_C_DIV, 128}};
inline constexpr RadKernelInfo packed{
    "gemm_nt_q_iqr", "gemm_nt_q", "gemm", "Computed-trellis IQR with exact integer group sums",
    "u3/u4/u5, L16, run 128 or 256, BF16 group scales or factored F32 scales",
    "rotated int8 activations against packed weights, bf16 output",
    RAD_DOMAIN_DEVICE, 1, packed_constraints, std::size(packed_constraints), nullptr, 0, nullptr,
    nullptr, nullptr, r3d_rad_gemm_iqr, nullptr, r3d_rad_layout_iqr, r3d_rad_relayout_iqr,
    r3d_shape_gemm_iqr, r3d_rad_unrelayout_iqr};
extern "C" int r3dh_rad_gemm_iqr_m64(const RadArgs*, RadStream);
extern "C" int64_t r3dh_rad_gemm_iqr_scratch(const RadArgs*);
extern "C" int r3dh_rad_layout_iqr(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, RadLayout*);
extern "C" int r3dh_rad_relayout_iqr(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, void*, int64_t);
extern "C" int r3dh_rad_unrelayout_iqr(const RadParam*, int, int, const RadEncoding*, const int*, const void*, int64_t, const RadTensor*, int);
inline constexpr int64_t kIqrKw[] = {0, 4, 8};
inline constexpr int64_t kIqrVgpr[] = {0, 128, 192};
inline constexpr RadTunable tIqrGemv[] = {
    {"kw", kIqrKw, 3, 0, "K-wave count a block: 0 = 4 at N >= 2048, else 8"},
    {"vgpr", kIqrVgpr, 3, 0, "per-wave VGPR budget (the occupancy knob): 0 = the target's unconstrained allocation, 128 and 192 are caps (12 and 8 waves)"}};
inline constexpr RadConstraint iqr_m64_constraints[]{
    {"dtype", RAD_C_IN, 0, "i8a8h"}, {"group", RAD_C_EQ, 128}, {"M", RAD_C_GE, 1}, {"M", RAD_C_LE, 64},
    {"K", RAD_C_GE, 256}, {"K", RAD_C_DIV, 256}, {"N", RAD_C_GE, 128}, {"N", RAD_C_DIV, 128}};
inline constexpr RadKernelInfo iqr_m64{
    "gemm_nt_q_iqr_m64", "gemm_nt_q", "gemm",
    "gemm_nt_q over an IQR weight kept at its codes' width in libhalo's lane-segment layout: at one token (two at 2 and 3 bits) a GEMV, each lane's decoded "
    "values one sudot4 against the activation; above, a 16-row weight tile decoded a 128-K unit at a time into int8 wave-matrix fragments through the "
    "wave's LDS, against up to four 16-token tiles",
    "M <= 64, K a multiple of 256, N a multiple of 128 (and of the trellis run), dtype i8a8h, group 128; the computed trellis at u2..u7 under one f32 "
    "scale a row and a factor a 128-K block, or u4..u7 under a bf16 scale a (row, 128); wins over gemm_nt_q_iqr, which stays the fallback",
    "i8 A with an f32 scale per (row, 128 K) (had_quant_act_i8g's), the weight in the stored form this row's relayout hook writes (tag r3dh.iqr.w), bf16 C; "
    "the product is within f32 rounding of quant_dot, not bit-identical to it as gemm_nt_q_iqr is",
    RAD_DOMAIN_DEVICE, R3D_PRIO_GEMM_FP8, iqr_m64_constraints, std::size(iqr_m64_constraints), tIqrGemv, 2, nullptr,
    nullptr, nullptr, r3dh_rad_gemm_iqr_m64, r3dh_rad_gemm_iqr_scratch, r3dh_rad_layout_iqr, r3dh_rad_relayout_iqr,
    r3d_shape_gemm_iqr, r3dh_rad_unrelayout_iqr};
extern "C" int r3dh_rad_gemm_iqr_tiled(const RadArgs*, RadStream);
inline constexpr RadConstraint iqr_tiled_constraints[]{
    {"dtype", RAD_C_IN, 0, "i8a8h"}, {"group", RAD_C_EQ, 128}, {"M", RAD_C_GE, 1},
    {"K", RAD_C_GE, 256}, {"K", RAD_C_DIV, 256}, {"N", RAD_C_GE, 128}, {"N", RAD_C_DIV, 128}};
inline constexpr RadKernelInfo iqr_tiled{
    "gemm_nt_q_iqr_tiled", "gemm_nt_q", "gemm",
    "the prefill GEMM over an IQR weight in libhalo's lane-segment layout: gemm_nt_q_iqr_m64's 16-token tiles, up to eight a block (128 tokens), over every group of "
    "tokens, each group decoding the weight unit again",
    "any M, K a multiple of 256, N a multiple of 128 (and of the trellis run), dtype i8a8h, group 128; the weight forms of gemm_nt_q_iqr_m64; ranks below it (40 against 60) "
    "so M <= 64 runs there, and above the scalar gemm_nt_q_iqr (1), which stays the fallback",
    "as gemm_nt_q_iqr_m64: i8 A with an f32 scale per (row, 128 K), the weight in the stored form tagged r3dh.iqr.w, bf16 C; the product within f32 rounding of quant_dot",
    RAD_DOMAIN_DEVICE, R3D_PRIO_GEMM_TILED, iqr_tiled_constraints, std::size(iqr_tiled_constraints), nullptr, 0, nullptr,
    nullptr, nullptr, r3dh_rad_gemm_iqr_tiled, r3dh_rad_gemm_iqr_scratch, r3dh_rad_layout_iqr, r3dh_rad_relayout_iqr,
    r3d_shape_gemm_iqr, r3dh_rad_unrelayout_iqr};
extern "C" int r3dh_rad_gemm_iqr_gated(const RadArgs*, RadStream);
extern "C" int64_t r3dh_rad_gemm_iqr_gated_scratch(const RadArgs*);
extern "C" int r3d_shape_gemm_iqr_gated(const RadParam*, int, int, RadOpdDesc*);
inline constexpr RadConstraint iqr_gated_m16_constraints[]{
    {"dtype", RAD_C_IN, 0, "i8a8h"}, {"group", RAD_C_EQ, 128}, {"M", RAD_C_GE, 1}, {"M", RAD_C_LE, 16},
    {"K", RAD_C_GE, 256}, {"K", RAD_C_DIV, 256}, {"N", RAD_C_GE, 256}, {"N", RAD_C_DIV, 256},
    {"act", RAD_C_IN, 0, "silu"}};
inline constexpr RadKernelInfo iqr_gated_m16{
    "gemm_nt_q_gated_iqr_m16", "gemm_nt_q_gated", "gemm",
    "TWO LAUNCHES behind one op, as libhalo's gemm_iqr_gated: gemm_nt_q_iqr_m64's kernel over a gate_up weight in the lane-segment layout into the op's scratch ([M, N] bf16), then "
    "gated_had_quant_i8g over the product (libhalo's group-128 kernel at any n = N/2); libr4d folds the quantiser into the GEMM epilogue, neither libhalo nor libr3d has a fused kernel",
    "M <= 16, K a multiple of 256, N (gate rows then up rows) a multiple of 256 and of the trellis run, dtype i8a8h, group 128, act silu",
    "the IQR GEMM row's operands (i8 A with an f32 scale per (row, 128 K), the weight in the stored form tagged r3dh.iqr.w), an i8 q [M, N/2] with an f32 scale per (row, 128) and an optional bf16 "
    "product; the pair's bytes by construction",
    RAD_DOMAIN_DEVICE, R3D_PRIO_ONLY, iqr_gated_m16_constraints, std::size(iqr_gated_m16_constraints), tIqrGemv, 2, nullptr,
    nullptr, nullptr, r3dh_rad_gemm_iqr_gated, r3dh_rad_gemm_iqr_gated_scratch, r3dh_rad_layout_iqr, r3dh_rad_relayout_iqr,
    r3d_shape_gemm_iqr_gated, r3dh_rad_unrelayout_iqr};
#endif
}
