// Halo attention at 8 queries per KV head, head_dim 256, KV page of 4 tokens: Qwen4-35B-A3B's QSA
// layers at one or two ranks (16 query heads over 2). Geometry only; halo_attn_paged_gqa8.hip is
// the body, as halo_attn_paged_h256_gqa6_bs4.hip for Qwen3.8-Flash-Next at four ranks. The page is
// the QSA indexer's block size (docs/QSA.md), so the rows say C_EQ("block_size", 4). The ratio
// sets the row table's bounds: decode verify width 64 / gqa = 8, prefill block width 384 / gqa = 48.
//
// halo_attn_paged_gqa8.hip instantiates the same ratio at the 16-token page (Qwen3.6-35B-A3B), so
// this unit tags its entry points `_bs4` (G8_SYM_TAG) and the rows name them so.
//
// gfx1151: both bands -- the split-KV decode leg comes from the generic body too. The bf16 and
// int8 caches only (no fp8_v4 / k6_v4: Qwen4's plugin offers neither). The fused gate+quantise
// rows beside their unfused pair (attn_paged_gate_quant, attn_paged_gate_had_quant), and the QSA
// prefill form over groups of query rows (G8_UNION, g8_union_launch) on both caches: seven rows a
// group, 56 of the 64-row workgroup (eight rows' selections could outgrow its LDS hash).
#define HALO_ATTN_GQA  8
#define HALO_ATTN_H128 0
#define HALO_ATTN_H64  0
#define G8_BLOCK_SIZE  4
#define G8_SYM_TAG     _bs4
#define HALO_ATTN_GQ   1
#define G8_UNION       1
#define G8_UNION_R     7

#include "halo_attn_paged_gqa8.hip"
