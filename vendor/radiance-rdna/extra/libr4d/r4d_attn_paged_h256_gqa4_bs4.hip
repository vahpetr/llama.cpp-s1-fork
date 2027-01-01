// R4D attention at 4 queries per KV head, head_dim 256, KV page of 4 tokens: Qwen4-35B-A3B's QSA layers at four ranks (16 query heads over 2: each KV head replicated across a
// rank pair, so a rank serves 4 queries for its one KV head).
// Geometry only; r4d_attn_paged_gqa8.hip is the body, as r4d_attn_paged_h256_gqa6_bs4.hip for
// Qwen3.8-Flash-Next. The page is the QSA indexer's block size (docs/QSA.md). The ratio sets the
// row table's bounds: decode verify width 64 / gqa = 16, prefill block width 384 / gqa = 96.
//
// r4d_attn_paged_h256_gqa4.hip instantiates the same ratio at the 16-token page, so this unit tags its
// entry points `_bs4` (G8_SYM_TAG) and the rows name them so.
#define R4D_ATTN_GQA  4
#define R4D_ATTN_H128 0
#define R4D_ATTN_H64  0
#define G8_BLOCK_SIZE 4
#define G8_SYM_TAG    _bs4

#include "r4d_attn_paged_gqa8.hip"
