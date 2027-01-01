/* r4d_ds41_elem.inc -- DeepSeek-V4.1's elem ops in r4d_rows.cpp, included three times:
 * R4D_DS41_SPECS (parameter/operand specs and constraints, file scope), R4D_DS41_SCHEMAS (entries of
 * kSchemas) and R4D_DS41_ROWS (entries of kKernels). No include guard, on purpose.
 *
 * The specs and docs are libref's (libref/ref_registry.cpp) field for field. The constraints are
 * what each launch in r4d_ds41_elem.hip accepts; a condition between parameters (n % block,
 * off + rot <= head_dim) is refused there and by libref alike. */
#if defined(R4D_DS41_SPECS)

static const RadConstraint cDs41TokenMap[] = { C_GE("M", 1), C_GE("n_vocab", 1) };

static const RadConstraint cDs41StreamGate[] = {
    C_GE("M", 1), C_GE("n", 1), C_GE("hc", 1), C_LE("hc", 16), C_IN("dtype", "bf16"),
};

static const RadConstraint cDs41RopeRows[] = {
    C_GE("M", 1),       C_GE("n_head", 1),   C_GE("head_dim", 2), C_GE("rot", 2),
    C_DIV("rot", 2),    C_GE("off", 0),      C_GE("inverse", 0),  C_LE("inverse", 1),
    C_IN("mode", "gptj neox"), C_IN("dtype", "bf16"),
};

/* One row a format, so each states the scales that format takes. */
static const RadConstraint cDs41QuantFp8[] = {
    C_GE("M", 1), C_GE("n", 1), C_GE("block", 1), C_IN("format", "fp8_e4m3"),
    C_IN("scale", "ue8m0 f32"), C_IN("dtype", "bf16"),
};
static const RadConstraint cDs41QuantFp4[] = {
    C_GE("M", 1), C_GE("n", 1), C_GE("block", 1), C_IN("format", "fp4_e2m1"),
    C_IN("scale", "ue8m0 e4m3"), C_IN("dtype", "bf16"),
};

static const RadConstraint cDs41MhcMix[] = {
    C_GE("M", 1),          C_GE("n", 1),           C_GE("hc", 2), C_LE("hc", 8),
    C_GE("iterations", 1), C_LE("iterations", 256), C_IN("dtype", "bf16"),
};

static const RadConstraint cDs41MhcCollapse[] = {
    C_GE("M", 1), C_GE("n", 1), C_GE("hc", 2), C_LE("hc", 8), C_IN("dtype", "bf16"),
};

static const RadConstraint cDs41SoftmaxPool[] = {
    C_GE("M", 1), C_GE("n", 1), C_GE("ratio", 1), C_LE("ratio", 64), C_IN("dtype", "bf16"),
};

static const RadConstraint cDs41EntryStore[] = {
    C_GE("M", 1), C_GE("n", 1), C_GE("block_size", 1), C_IN("dtype", "bf16"),
};

/* top_k <= 32: round j parks its pick on lane j of the row's wave. */
static const RadConstraint cDs41RouterScored[] = {
    C_GE("M", 1),     C_GE("n_expert", 1), C_LE("n_expert", 512),
    C_GE("top_k", 1), C_LE("top_k", 32),   C_IN("score", "sigmoid sigmoid_logit sqrtsoftplus softmax"),
    C_IN("dtype", "f32"),
};

/* router_scored_topk_vl: HF's gate swaps its correction bias for bias_vl on image-span rows (the
 * `mask`). Same limits; selection moves, weights don't. */
static const RadConstraint cDs41RouterScoredVL[] = {
    C_GE("M", 1),     C_GE("n_expert", 1), C_LE("n_expert", 512),
    C_GE("top_k", 1), C_LE("top_k", 32),   C_IN("score", "sigmoid sigmoid_logit sqrtsoftplus softmax"),
    C_IN("dtype", "f32"),
};

/* ds41_vit_rope2d / ds41_pack3x3: DeepSeek-V4.1's tower geometry -- both rotary axes on one ladder,
 * and the aligner's 3x3 zero-padded pack. */
static const RadConstraint cDs41VitRope[] = {
    C_GE("M", 1), C_GE("head_dim", 4), C_GE("n_head", 1), C_IN("dtype", "bf16 f32"),
};
static const RadConstraint cDs41Pack[] = {
    C_GE("M", 1), C_GE("n", 1), C_GE("merge", 2), C_IN("dtype", "bf16 f32"),
};
/* ds41_span_rows: the learned rows a typed image span takes -- row 0 start, 2 newline, 3 end;
 * row 1 is the encoder's own rows and is not written. A copy, no arithmetic. */
static const RadConstraint cDs41SpanRows[] = {
    C_GE("n", 1), C_IN("dtype", "bf16"),
};

static const RadConstraint cDs41EmbedPlanes[] = {
    C_GE("M", 1), C_GE("n_embd", 1), C_GE("n_vocab", 1), C_GE("group", 1), C_IN("dtype", "bf16"),
};

/* The fused chains. n <= 16384: the norm's row passes between the steps in LDS. One row a
 * quant_roundtrip format, as there. */
#define C_DS41_ROPE                                                                                \
    C_GE("M", 1), C_GE("n_head", 1), C_GE("head_dim", 2), C_GE("rot", 2), C_DIV("rot", 2),         \
        C_GE("off", 0), C_GE("inverse", 0), C_LE("inverse", 1), C_IN("mode", "gptj neox"),          \
        C_GE("block", 1), C_IN("dtype", "bf16")
static const RadConstraint cDs41NormRopeRtFp8[] = {
    C_DS41_ROPE, C_GE("n", 1), C_LE("n", 16384), C_IN("format", "fp8_e4m3"),
    C_IN("scale", "ue8m0 f32"),
};
static const RadConstraint cDs41NormRopeRtFp4[] = {
    C_DS41_ROPE, C_GE("n", 1), C_LE("n", 16384), C_IN("format", "fp4_e2m1"),
    C_IN("scale", "ue8m0 e4m3"),
};

static const RadConstraint cDs41RopeRtFp8[] = {
    C_DS41_ROPE, C_IN("format", "fp8_e4m3"), C_IN("scale", "ue8m0 f32"),
};
static const RadConstraint cDs41RopeRtFp4[] = {
    C_DS41_ROPE, C_IN("format", "fp4_e2m1"), C_IN("scale", "ue8m0 e4m3"),
};
#undef C_DS41_ROPE

static const RadConstraint cDs41CollapseNorm[] = {
    C_GE("M", 1), C_GE("n", 1), C_GE("hc", 2), C_LE("hc", 8), C_IN("dtype", "bf16"),
};
/* mhc_post_bf16's range (cMhcPlain). */
static const RadConstraint cDs41PostCollapseNorm[] = {
    C_GE("M", 1),  C_LE("M", 65535), C_GE("n", 1),          C_LE("n", 16384),
    C_GE("hc", 2), C_LE("hc", 8),    C_IN("dtype", "bf16"),
};

#elif defined(R4D_DS41_ROWS)

/* ---------------------------------- DeepSeek-V4.1's elem ops (r4d_ds41_elem.hip) -------------
 * R4D_PRIO_ONLY throughout: nothing else in this plugin implements them. */
{ "token_map_i32", "token_map", "embed",
  "ids through an id table, -1 outside [0, n_vocab)", "any M; one thread an id",
  "i32 ids, table and mapped", RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, ROW(cDs41TokenMap), NOTUNE,
  nullptr, nullptr, r4d_rad_token_map, nullptr, nullptr, nullptr, r4d_shape_token_map },
{ "stream_gate_add_bf16", "stream_gate_add", "norm",
  "Engram's normalised-dot sigmoid gate, out = h + gate v per stream",
  "any M and n, hc 1..16; one workgroup a (row, stream)",
  "bf16 h, k, v and out (rows may be pitched column slices), f32 w and arithmetic",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, ROW(cDs41StreamGate), NOTUNE,
  nullptr, nullptr, r4d_rad_stream_gate_add, nullptr, nullptr, nullptr,
  r4d_shape_stream_gate_add },
{ "ds41_rope_rows_bf16", "ds41_rope_rows", "attn",
  "rotary from a rope_table plane over columns [off, off+rot) of each head, in place",
  "any M, heads and head_dim, gptj or neox, inverse 0/1; one thread a pair",
  "bf16 x, f32 cos_sin, i32 positions", RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, ROW(cDs41RopeRows),
  NOTUNE, nullptr, nullptr, r4d_rad_ds41_rope_rows, nullptr, nullptr, nullptr, r4d_shape_rope_rows },
{ "quant_roundtrip_fp8_bf16", "quant_roundtrip", "quant",
  "block-scaled E4M3 quantise-dequantise in place, ue8m0 or f32 scale",
  "any M, n a multiple of block; a lane group a block up to 32 (powers of two), else a thread",
  "bf16 x, f32 arithmetic", RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, ROW(cDs41QuantFp8), NOTUNE,
  nullptr, nullptr, r4d_rad_quant_roundtrip, nullptr, nullptr, nullptr,
  r4d_shape_quant_roundtrip },
{ "quant_roundtrip_fp4_bf16", "quant_roundtrip", "quant",
  "block-scaled e2m1 quantise-dequantise in place, ue8m0 or e4m3 scale",
  "any M, n a multiple of block; a lane group a block up to 32 (powers of two), else a thread",
  "bf16 x, f32 arithmetic", RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, ROW(cDs41QuantFp4), NOTUNE,
  nullptr, nullptr, r4d_rad_quant_roundtrip, nullptr, nullptr, nullptr,
  r4d_shape_quant_roundtrip },
{ "mhc_mix_bf16", "mhc_mix", "norm",
  "mHC RMS-scaled projection, gates and Sinkhorn mixing, pre gates out",
  "any M and n, hc 2..8, iterations 1..256; 1024-column chunk partials in scratch, then a wave a "
  "row (one wave a row walking the chunks without scratch, the same bits)",
  "bf16 h, f32 fn, scale, base, pre, post and comb", RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
  ROW(cDs41MhcMix), NOTUNE, nullptr, nullptr, r4d_rad_mhc_mix, r4d_rad_mhc_mix_scratch, nullptr,
  nullptr, r4d_shape_mhc_mix },
{ "mhc_collapse_bf16", "mhc_collapse", "norm", "x = sum over streams of pre[j] h[j]",
  "any M and n, hc 2..8; eight columns a thread on 16-byte rows", "bf16 h and x, f32 pre",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, ROW(cDs41MhcCollapse), NOTUNE,
  nullptr, nullptr, r4d_rad_mhc_collapse, nullptr, nullptr, nullptr, r4d_shape_mhc_collapse },
{ "softmax_pool_bf16", "softmax_pool", "attn",
  "channel-wise softmax pooling of ratio rows into one entry",
  "any M and n, ratio 1..64; one thread a (entry, channel)", "f32 stage, bf16 out, i32 page",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, ROW(cDs41SoftmaxPool), NOTUNE,
  nullptr, nullptr, r4d_rad_softmax_pool, nullptr, nullptr, nullptr, r4d_shape_softmax_pool },
{ "entry_store_bf16", "entry_store", "attn", "one entry a block into a paged cache",
  "any M, n and block_size; one thread an element (format e4m3_*: a block of an entry, packed by "
  "rad_kv_fp8.h, libref's bytes)", "bf16 x, bf16 or E4M3 cache, i32 page",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, ROW(cDs41EntryStore), NOTUNE,
  nullptr, nullptr, r4d_rad_entry_store, nullptr, nullptr, nullptr, r4d_shape_entry_store },
{ "router_scored_topk_f32", "router_scored_topk", "moe",
  "correction-bias routing over sigmoid, sqrt(softplus) or softmax scores",
  "single group, experts <= 512, top_k <= 32; one wave a row",
  "f32 logits, bias and weights; i32 ids", RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
  ROW(cDs41RouterScored), NOTUNE, nullptr, nullptr, r4d_rad_router_scored_topk, nullptr, nullptr,
  nullptr, r4d_shape_router_scored_topk },
{ "router_scored_topk_vl_f32", "router_scored_topk_vl", "moe",
  "correction-bias routing with a second bias for image-span rows",
  "single group, experts <= 512, top_k <= 32; one wave a row",
  "f32 logits, bias and bias_vl and weights; i32 mask and ids", RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
  ROW(cDs41RouterScoredVL), NOTUNE, nullptr, nullptr, r4d_rad_router_scored_topk_vl, nullptr,
  nullptr, nullptr, r4d_shape_router_scored_topk_vl },
{ "ds41_vit_rope2d_bf16", "ds41_vit_rope2d", "attn",
  "DeepSeek-V4.1 tower shared-ladder 2-D rotary, q and k of a fused qkv",
  "one workgroup a row; head_dim a multiple of 4",
  "bf16 or f32 qkv in place; i32 coordinates", RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
  ROW(cDs41VitRope), NOTUNE, nullptr, nullptr, r4d_rad_ds41_vit_rope2d, nullptr, nullptr, nullptr,
  r4d_shape_ds41_vit_rope2d },
{ "ds41_pack3x3_bf16", "ds41_pack3x3", "vision",
  "3x3 zero-padded pack of complete raster patch grids",
  "one workgroup an output row; merge 2 or 3",
  "bf16 or f32 x and y; i32 coordinates", RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
  ROW(cDs41Pack), NOTUNE, nullptr, nullptr, r4d_rad_ds41_pack3x3, nullptr, nullptr, nullptr,
  r4d_shape_ds41_pack3x3 },
{ "ds41_span_rows_bf16", "ds41_span_rows", "vision",
  "learned span rows into the typed-row table",
  "n <= 16384; one thread an element",
  "bf16 weights and table", RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
  ROW(cDs41SpanRows), NOTUNE, nullptr, nullptr, r4d_rad_ds41_span_rows, nullptr, nullptr, nullptr,
  r4d_shape_ds41_span_rows },
{ "embed_lookup_planes_bf16", "embed_lookup_planes", "vocab",
  "embedding gather from a table's affine planes, read in place (no layout hook)",
  "any M, n_embd a multiple of group; one thread an element of a gathered row",
  "i8 u8 i4 u4 fp8_e4m3 codes; f32 f16 bf16 fp8_e4m3 e8m0 scale; optional i8 u8 f32 f16 bf16 "
  "fp8_e4m3 table (not with fp8_e4m3 codes); i32 tokens; bf16 x",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, ROW(cDs41EmbedPlanes), NOTUNE,
  nullptr, nullptr, r4d_rad_embed_lookup_planes, nullptr, nullptr, nullptr,
  r4d_shape_embed_lookup_planes },
/* The fused chains: one launch for two or three of the rows above (and rmsnorm_bf16), the same
 * bytes (`replaces`, r4d_fuse.cpp). */
{ "rmsnorm_rope_roundtrip_fp8_bf16", "rmsnorm_rope_roundtrip", "norm",
  "rmsnorm, rope_rows and an E4M3 quant_roundtrip of a row in one pass",
  "any M, n <= 16384; rmsnorm_bf16's workgroup a row (r4d_act_threads), the row in LDS between steps",
  "bf16 x and y, f32 or bf16 w, f32 cos_sin, i32 positions", RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
  ROW(cDs41NormRopeRtFp8), NOTUNE, nullptr, nullptr, r4d_rad_rmsnorm_rope_roundtrip, nullptr,
  nullptr, nullptr, r4d_shape_rmsnorm_rope_roundtrip, nullptr, r4d_fuse_rmsnorm_rope_roundtrip },
{ "rmsnorm_rope_roundtrip_fp4_bf16", "rmsnorm_rope_roundtrip", "norm",
  "rmsnorm, rope_rows and an e2m1 quant_roundtrip of a row in one pass",
  "any M, n <= 16384; rmsnorm_bf16's workgroup a row (r4d_act_threads), the row in LDS between steps",
  "bf16 x and y, f32 or bf16 w, f32 cos_sin, i32 positions", RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
  ROW(cDs41NormRopeRtFp4), NOTUNE, nullptr, nullptr, r4d_rad_rmsnorm_rope_roundtrip, nullptr,
  nullptr, nullptr, r4d_shape_rmsnorm_rope_roundtrip, nullptr, r4d_fuse_rmsnorm_rope_roundtrip },
{ "rope_rows_roundtrip_fp8_bf16", "rope_rows_roundtrip", "attn",
  "rope_rows then an E4M3 quant_roundtrip, in place, in one pass",
  "any M; a thread a column, the gptj partner by a lane shuffle (head_dim and off even, block a "
  "power of two <= 32); else rope_rows and quant_roundtrip as two launches",
  "bf16 x, f32 cos_sin, i32 positions", RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, ROW(cDs41RopeRtFp8),
  NOTUNE, nullptr, nullptr, r4d_rad_rope_rows_roundtrip, nullptr, nullptr, nullptr,
  r4d_shape_rope_rows_roundtrip, nullptr, r4d_fuse_rope_rows_roundtrip },
{ "rope_rows_roundtrip_fp4_bf16", "rope_rows_roundtrip", "attn",
  "rope_rows then an e2m1 quant_roundtrip, in place, in one pass",
  "any M; a thread a column, the gptj partner by a lane shuffle (head_dim and off even, block a "
  "power of two <= 32); else rope_rows and quant_roundtrip as two launches",
  "bf16 x, f32 cos_sin, i32 positions", RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, ROW(cDs41RopeRtFp4),
  NOTUNE, nullptr, nullptr, r4d_rad_rope_rows_roundtrip, nullptr, nullptr, nullptr,
  r4d_shape_rope_rows_roundtrip, nullptr, r4d_fuse_rope_rows_roundtrip },
{ "mhc_collapse_rmsnorm_bf16", "mhc_collapse_rmsnorm", "norm",
  "x = sum over streams of pre[j] h[j], then y = rmsnorm(x), in one pass",
  "any M and n, hc 2..8; rmsnorm_bf16's workgroup a row (r4d_act_threads)",
  "bf16 h, x and y, f32 pre, f32 or bf16 w", RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
  ROW(cDs41CollapseNorm), NOTUNE, nullptr, nullptr, r4d_rad_mhc_collapse_rmsnorm, nullptr,
  nullptr, nullptr, r4d_shape_mhc_collapse_rmsnorm, nullptr, r4d_fuse_mhc_collapse_rmsnorm },
{ "mhc_post_collapse_rmsnorm_bf16", "mhc_post_collapse_rmsnorm", "norm",
  "out = post[k] x + sum_j comb[j,k] h[j], xc = sum_k pre[k] out[k], y = rmsnorm(xc), in one pass",
  "M 1..65535, n 1..16384, hc 2..8; rmsnorm_bf16's workgroup a row (r4d_act_threads)",
  "bf16 x, h, out, xc and y, f32 post, comb and pre, f32 or bf16 w", RAD_DOMAIN_DEVICE,
  R4D_PRIO_ONLY, ROW(cDs41PostCollapseNorm), NOTUNE, nullptr, nullptr,
  r4d_rad_mhc_post_collapse_rmsnorm, nullptr, nullptr, nullptr,
  r4d_shape_mhc_post_collapse_rmsnorm, nullptr, r4d_fuse_mhc_post_collapse_rmsnorm },

#endif
