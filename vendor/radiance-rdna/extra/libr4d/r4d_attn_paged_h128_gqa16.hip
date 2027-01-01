// R4D attention at sixteen queries per KV head, head_dim 128: Nemotron-H's attention layers (32
// query heads over 2 KV heads) at one and two ranks. Geometry only; r4d_attn_paged_gqa8.hip is the
// body. The ratio changes two bounds, both stated in the row table:
//
//   decode verify width   256 / gqa = 16 (a workgroup of up to sixteen waves holds 256 (query, head) rows).
//   prefill block width   384 / gqa = 24 query positions.
//
// The verify width covers both LiLiCorr (7 drafted tokens -> 8 verify rows) and Muse Glimmer 1.5's
// DFlash2 drafter (15 drafted tokens -> 16 verify rows). At 64 rows (q_len <= 4) or 128 rows
// (q_len <= 8) wider verify steps fell through to the query-tiled prefill kernel (NWARPS=24,
// 33% idle waves at q_len=16, coarse prefill split law) while a plain decode runs this split-KV
// kernel. A wave holds one query's 16 heads in both launches.
//
// No head_dim 256 leg (R4D_ATTN_H256 0): nothing in scope is gqa 16 at 256. Page size 16.
#define R4D_ATTN_GQA  16
#define G8_MAX_DECODE_ROWS 256
#define R4D_ATTN_H128 1
#define R4D_ATTN_H128_SPLIT 1
#define R4D_ATTN_H256 0

#include "r4d_attn_paged_gqa8.hip"
