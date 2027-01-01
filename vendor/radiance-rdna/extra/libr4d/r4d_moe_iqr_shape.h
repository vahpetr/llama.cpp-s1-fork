#pragma once
#include "r4d_iqr.h"

namespace r4d_iqr {

/* A class's parts must be whole tiles and normally whole trellis runs. DeepSeek
 * stores gate and up together as nine continuous runs. The second part starts
 * at row 2304, whose predecessor is row 2303. moe_iqr_kernel's tile() numbers
 * weight tiles across the entire class, so the midpoint needs no new seam. */
constexpr bool moe_parts_fit(long long n, long long k, long long parts, long long run,
                             long long experts, long long top_k) {
    if (parts <= 0 || parts > 255 || n <= 0 || run <= 0 || n % (16 * parts)) return false;
    if ((n / parts) % run == 0) return true;
    const bool main = top_k == 6 && experts <= 384;
    const bool draft = top_k == 3 && experts <= 128;
    return parts == 2 && n == 4608 && k == 5120 && run == 512 && (main || draft);
}

/* The low-rate packed map shares one weight decode across eight 16-row tiles.
 * Keep the run map for small chunks and other projections. Rows are routed
 * slots across all six choices, including slots outside the current cohort. */
constexpr bool low_pack_form(unsigned bits, unsigned L) {
    return (bits == 1 && L == 15) || (bits == 2 && (L == 15 || L == 16));
}

/* The trunk's two projection shapes at top six: the fused gate/up as two parts over nine
 * continuous trellis runs, and the down projection as one. The expert count is a rank's own
 * window -- 64 on six ranks, 96 on four, 384 on one -- and none of the paths this gates cares:
 * the run search walks the cohort's cumulative offsets and the packed map's entry bound is
 * pack_cap(T, n_expert), both sized from the count they are handed, the launcher already refuses
 * above r4d_moesort::kMaxExpert, and the row thresholds are routed slots (T = rows * top_k), not
 * experts. What bounds the count is the model's own trunk width, as in moe_parts_fit. */
constexpr bool ds41_projection(long long n, long long k, long long parts,
                               long long experts, long long top_k) {
    return top_k == 6 && experts >= 1 && experts <= 384 &&
           ((n == 4608 && k == 5120 && parts == 2) || (n == 5120 && k == 2304 && parts == 1));
}

constexpr bool low_pack_shape(long long n, long long k, long long parts,
                              long long experts, long long top_k, long long rows) {
    return rows >= 6 * 4096 && ds41_projection(n, k, parts, experts, top_k);
}

/* An expert cohort is a window of cumulative offsets. At most one nonempty
 * run starts per live row of a tile. Always issue slot zero for the tail. */
R4D_IQR_HD constexpr unsigned moe_run_slots(unsigned first, unsigned live,
                                            unsigned r0, unsigned rN) {
    const unsigned lo = first > r0 ? first : r0;
    const unsigned hi = live < rN ? live : rN;
    return hi > lo ? hi - lo : 1u;
}

}  // namespace r4d_iqr
