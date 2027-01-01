// R4D attention at six queries per KV head, head_dim 128: Nanbeige4.3-3B (48 query heads over
// 8 KV heads) and its DFlash2 drafter. Geometry only; r4d_attn_paged_gqa8.hip is the body.
//
//   decode verify width   60 / gqa = 10 query positions (60 rows of q_len * gqa)
//   prefill block width   384 / gqa = 64 query positions (24 warps)
//
// Six divides 384 cleanly so prefill keeps the full 24 warps; for decode, 60 is the largest
// multiple of 6 within 64 rows, holding up to 10 query positions (covering DFlash2's 8-row
// verify and query blocks).
#define R4D_ATTN_GQA         6
#define R4D_ATTN_H128        1
#define R4D_ATTN_H256        0
#define G8_MAX_DECODE_ROWS   60
#define G8_P_NWARPS          24

#include "r4d_attn_paged_gqa8.hip"
