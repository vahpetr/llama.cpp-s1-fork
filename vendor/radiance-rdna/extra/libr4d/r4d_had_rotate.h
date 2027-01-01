/* r4d_had_rotate.h -- which operands libr4d's had_rotate (r4d_had_rotate.hip) takes, host-side.
 *
 * Every refusal the launch makes is decided here, from the operands and parameters alone, before
 * anything is emitted: so a test with no card holds each had_rotate a model's plan issues to the
 * rule the card applies (tests/arch_fakes.h, lint_step). Nothing here includes HIP. */
#ifndef R4D_HAD_ROTATE_H
#define R4D_HAD_ROTATE_H

#include "r4d_args.h"

#include <climits>

/* Eight waves a workgroup, each on its own (row, block). */
enum { R4D_HR_THREADS = 256, R4D_HR_WAVES = R4D_HR_THREADS / 32 };

/* One launch: `rows` rows of `n`, read and written `x_ld` and `y_ld` elements apart. */
struct R4dHadRotate {
    long long n = 0, block = 0, rows = 0, x_ld = 0, y_ld = 0, tasks = 0, wgs = 0;
    int inverse = 0;
};

/* The row pitch in elements of an operand read as [rows, n] (its row count in *rows), or -1.
 *   - The last axis n at a unit stride, the leading axes folding to one pitch: a buffer's rows, a
 *     row slice of them, a pitched view.
 *   - Otherwise as libr4d's row kernels and gemm_nt_ggml read an operand (r4d_rows_pitch): dense,
 *     or trailing axes that hold one dense row of n under the leading axis's pitch. That is the
 *     gated delta net's per-head output [T, heads, head_v], which its out projection (ssm_out)
 *     reads whole as [T, heads * head_v]. A column slice of it has no single pitch: refused. */
static inline long long r4d_had_rotate_pitch(const RadTensor* t, long long n, long long* rows) {
    if (!t || t->rank < 1 || n <= 0) return -1;
    const long long nel = (long long)rad_tensor_numel(t);
    if (nel % n) return -1;
    *rows = nel / n;
    if (t->rank == 1) return t->stride[0] == 1 ? n : -1;
    const int last = (int)t->rank - 1;
    if (t->shape[last] != n) return r4d_rows_pitch(t, n, rows);
    if (t->stride[last] != 1) return -1;
    if (t->rank == 2) return t->stride[0];
    int lead = -1;
    for (int i = last - 1; i >= 0; --i)
        if (t->shape[i] != 1) { lead = i; break; }
    if (lead < 0) return n;
    long long acc = t->stride[lead];
    for (int i = lead; i >= 0; --i) {
        if (t->shape[i] != 1 && t->stride[i] != acc) return -1;
        acc *= t->shape[i];
    }
    return t->stride[lead];
}

/* Operands: x, signs (optional), y. `block` 128, 256, 512 or 1024 dividing n; x and y bf16 with
 * any row pitch r4d_had_rotate_pitch reads (y may be x), the signs i8 [1, n] or [n], dense.
 * RAD_OK and the launch in *g, or the refusal. */
static inline int r4d_had_rotate_args(const RadArgs* a, R4dHadRotate* g) {
    const RadTensor* x = rad_arg_in(a, 0);
    const RadTensor* sg = rad_arg_in(a, 1);
    const RadTensor* y = rad_arg_in(a, 2);
    if (!x || !y) return R4D_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16 || y->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    if (sg && sg->dtype != RAD_I8) return R4D_NO(RAD_E_DTYPE);
    const long long n = r4d_geti_or(a, "n", 0), blk = r4d_geti_or(a, "block", 0);
    const long long inv = r4d_geti_or(a, "inverse", 0);
    if (blk != 128 && blk != 256 && blk != 512 && blk != 1024) return R4D_NO(RAD_E_SHAPE);
    if (n <= 0 || n % blk || n > INT_MAX) return R4D_NO(RAD_E_SHAPE);
    if (inv != 0 && inv != 1) return R4D_NO(RAD_E_INVAL);
    long long rx = 0, ry = 0;
    const long long x_ld = r4d_had_rotate_pitch(x, n, &rx), y_ld = r4d_had_rotate_pitch(y, n, &ry);
    if (x_ld < 0 || y_ld < 0) return R4D_NO(RAD_E_STRIDE);
    if (ry <= 0 || rx < ry) return R4D_NO(RAD_E_SHAPE);
    long long sr = 0;
    if (sg && (rad_tensor_numel(sg) != n || r4d_had_rotate_pitch(sg, n, &sr) < 0))
        return R4D_NO(RAD_E_SHAPE);
    const long long tasks = ry * (n / blk);
    const long long wgs = (tasks + R4D_HR_WAVES - 1) / R4D_HR_WAVES;
    if (wgs <= 0 || (uint64_t)wgs > 0xFFFFFFFFull / (R4D_HR_WAVES * 32u)) return R4D_NO(RAD_E_SHAPE);
    g->n = n;
    g->block = blk;
    g->inverse = (int)inv;
    g->rows = ry;
    g->x_ld = x_ld;
    g->y_ld = y_ld;
    g->tasks = tasks;
    g->wgs = wgs;
    return RAD_OK;
}

#endif
