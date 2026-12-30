/* rad_prefill_split.h -- host-pure live-KV prefill split law shared by libr4d launchers and
 * architecture pass-key callbacks. Keep this independent of HIP so callbacks can run before tape
 * lookup without a device copy or launch.
 */
#ifndef RAD_PREFILL_SPLIT_H
#define RAD_PREFILL_SPLIT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* `bq` query positions per workgroup, `tile` keys per KV tile. `units` counts the workgroups that
 * do work: a ragged batch's grid is sized from its longest sequence, but a shorter sequence's
 * tiles past its end exit at once. Each split keeps at least eight tiles of the supplied context.
 */
static inline int rad_prefill_splits_law(int bq, int tile, int q_len, int total_q, int num_seqs,
                                         int kv_heads, int max_ctx, int wgps) {
    const long n = num_seqs > 1 ? (long)num_seqs : 1L;
    const int ql = q_len > 1 ? q_len : 1;
    const int tq = total_q > 1 ? total_q : 1;
    const long qt1 = n * ((ql + bq - 1) / bq);
    const long qt2 = (tq + (long)(bq - 1) * n) / bq;
    const long qt = qt1 < qt2 ? qt1 : qt2;
    const long kh = kv_heads > 1 ? (long)kv_heads : 1L;
    const long units = kh * (qt > 1L ? qt : 1L);
    if (units >= wgps) return 1;
    const int s1 = (int)(wgps / units), s2 = (int)(2L * wgps / units);
    int sp = s2 > 2 * s1 ? s2 : s1;
    const int cap = ((max_ctx > 0 ? max_ctx : (1 << 30) - 1) + tile - 1) / tile / 8;
    const int cap1 = cap > 1 ? cap : 1;
    if (sp > cap1) sp = cap1;
    if (sp > 64) sp = 64;
    return sp > 1 ? sp : 1;
}

/* Whether attn_paged_rel takes its WMMA prefill path (libr4d/r4d_attn_rel.hip, launch_rel): a
 * longest query `q_max` of 32 rows or more and at least 16 rows a sequence. That grid holds every
 * (sequence, 128-row tile) and no KV split, so it does not follow the live KV maximum, and a pass
 * key can key a prefill or mixed pass whose attention takes it (arch/inkling2). */
static inline bool rad_rel_wmma_prefill(long long q_max, long long rows, long long n_seq) {
    return q_max >= 32 && rows >= n_seq * 16;
}

/* The launcher's live-context refinement of the initial model-bound law. */
static inline int rad_prefill_splits_for_live(int bq, int tile, int q_len, int total_q,
                                              int num_seqs, int kv_heads, int max_ctx,
                                              int used_ctx, int wgps) {
    int splits = rad_prefill_splits_law(bq, tile, q_len, total_q, num_seqs, kv_heads, max_ctx,
                                        wgps);
    if (splits > 1 && used_ctx > 0 && (max_ctx <= 0 || used_ctx < max_ctx))
        splits = rad_prefill_splits_law(bq, tile, q_len, total_q, num_seqs, kv_heads, used_ctx,
                                        wgps);
    return splits;
}

/* Fingerprint one actual launch tuple in packet-global sizes. Use this instead of the raw context
 * so equal split grids share a recording key as live context advances. */
static inline uint64_t rad_prefill_grid_key(int q_len, int bq, int splits, int kv_heads,
                                            int num_seqs, int threads) {
    const int ql = q_len > 1 ? q_len : 1;
    const int sp = splits > 1 ? splits : 1;
    const uint64_t gx = (uint64_t)((ql + bq - 1) / bq) *
                        (uint64_t)sp * (uint64_t)threads;
    const uint64_t gy = (uint64_t)(kv_heads > 1 ? kv_heads : 1);
    const uint64_t gz = (uint64_t)(num_seqs > 1 ? num_seqs : 1);
    uint64_t h = 0x9e3779b97f4a7c15ull;
    const uint64_t grid[3] = {gx, gy, gz};
    for (size_t i = 0; i < 3; ++i) {
        const uint64_t v = grid[i];
        h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        h *= 0xbf58476d1ce4e5b9ull;
    }
    return h | 1;
}

#ifdef __cplusplus
}
#endif
#endif  /* RAD_PREFILL_SPLIT_H */
