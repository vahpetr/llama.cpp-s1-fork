// R4D attention dispatch for Muse Glimmer 1.5's sliding-window layers at decode and verify heights:
// head_dim 128, 16 queries per KV head (32 query heads over 2), window 2048. The h256/gqa6 decode
// templates with WIN = 1, as r4d_attn_paged_h128_gqa8w.hip, at gqa 16 and up to sixteen waves.
//
// Decode only (q_len * gqa <= 256: a plain decode and a DFlash2 verify of 15 drafts). Longer
// queries keep the windowed kernel of r4d_attn_paged_window.hip, whose WMMA form takes them from
// 64 rows. Here one workgroup holds all sixteen positions of one KV head on the matrix cores, as
// the full layers' gqa-16 decode (r4d_attn_paged_h128_gqa16.hip) does, and the window bounds the
// tiles it walks.
//
// window >= 1 only; the rows say so. Same masking as the windowed kernel: causal row i at position
// p sees keys p - window + 1 .. p; non-causal, |p - j| < window. The walk starts at the tile
// holding row 0's first window key, so it never reads a recycled block below the window.
#include "r4d.h"
#include "r4d_common.h"
#include <cmath>
#include <algorithm>
using std::max;
// The decode kernel uses helpers from the prefill unit, so prefill is included first. Nothing here
// instantiates r4d_attn_prefill_kernel.
#include "r4d_attn_prefill_h256_gqa6.hip"
#include "r4d_attn_decode_h256_gqa6.hip"

#define B_HEAD_DIM   128
#define B_GQA         16
#define B_TILE        16            // decode: r4d_decode_launch_win (r4d_attn_decode_h256_gqa6.hip)
#define B_MAX_ROWS   256            // sixteen waves: q_len <= 16
// The full layers' gqa-16 decode set (r4d_attn_paged_gqa8.hip, G8_D_OPT) plus O_KRAW for the bf16
// cache: the DFlash2 drafter's windowed set (r4d_attn_paged_h128_gqa4.hip, B_OPT). The int8 cache
// drops O_KRAW (K is widened a fragment at a time), which leaves exactly the full layers' set.
#define B_OPT  20207163

// Split law at sixteen waves (a verify of 9 to 16 rows): about 64 workgroups, one round at two
// sixteen-wave workgroups a WGP on a 32-WGP card. Fewer rows keep the windowed legs' law
// (r4d_decode_splits_win). A tuned `splits` still wins.
static constexpr int kG16wMaxSplits = 64;   // the vectorised merge's limit

static inline int r4d_decode_splits_g16w(const R4DArgs* a) {
    if (a->splits > 0) return a->splits;
    if (a->q_len * B_GQA <= 128) return r4d_decode_splits_win(a, B_TILE);
    const int span  = (a->window > 0 && a->window + a->q_len < a->max_ctx)
                    ? a->window + a->q_len : a->max_ctx;
    const int tiles = (span + B_TILE - 1) / B_TILE;
    const int units = std::max(1, a->kv_heads * a->num_seqs);
    int s = std::max(1, 64 / units);
    if (s > tiles / 2) s = tiles / 2;
    if (s > kG16wMaxSplits) s = kG16wMaxSplits;
    return s < 1 ? 1 : s;
}

// The launch with the law's count in R4DArgs::splits, which r4d_decode_launch_win's own law
// returns as given.
template <int OPT, int KVP>
static int g16w_launch(const R4DArgs* a, hipStream_t s) {
    R4DArgs r = *a;
    r.splits = r4d_decode_splits_g16w(a);
    return r4d_decode_launch_win<B_HEAD_DIM, B_GQA, OPT, KVP, B_MAX_ROWS>(&r, s);
}

extern "C" long r4d_attn_decode_h128_gqa16w_scratch_bytes(const R4DArgs* a) {
    return r4d_decode_scratch(a, r4d_decode_splits_g16w(a), B_OPT);
}

// The int8 cache: K is widened from the paged cache a fragment at a time, so without the one-round
// raw K loads.
extern "C" int r4d_attn_decode_h128_gqa16w_i8kv(const R4DArgs* a, hipStream_t s) {
    return g16w_launch<(B_OPT & ~O_KRAW) | O_KVI8, 0>(a, s);
}
extern "C" int r4d_attn_decode_h128_gqa16w_bf16kv(const R4DArgs* a, hipStream_t s) {
    return g16w_launch<B_OPT, 1>(a, s);
}
