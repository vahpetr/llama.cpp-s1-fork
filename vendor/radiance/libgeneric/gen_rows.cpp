/* gen_rows.cpp -- kernel table, schemas, and plugin exports for libgeneric. */
#include "gen_plugin.h"
#include <cstdlib>
#include "rad_abi_layout.h"
#include "rad_op_schemas.h"
#include "rad_plugin.h"
#include "rad_row_macros.h"

#include <stddef.h>
#include <string.h>

#ifndef GEN_BUILD_TARGET
#  define GEN_BUILD_TARGET "gfx"
#endif

static constexpr int GEN_PRIO_ONLY = 100;

static const RadConstraint cSampleVoc[]      = { C_GE("n_vocab", 1) };
static const RadConstraint cSampleCand[]     = { C_GE("n_cand", 1), C_LE("n_cand", 4096) };
static const RadConstraint cSampleLogprobs[] = { C_GE("n_vocab", 1), C_GE("k", 1), C_LE("k", 64) };
static const RadConstraint cEncoderNorm[]    = { C_IN("dtype", "f32"), C_GE("n", 1), C_LE("n", 4096) };
static const RadConstraint cEncoderAttn[]    = {
    C_IN("dtype", "f32"), C_EQ("head_dim", 64), C_EQ("gqa", 1), C_EQ("causal", 1),
    C_GE("M", 1), C_LE("M", 512),
};
static const RadConstraint cVqEncode[]       = { C_IN("dtype", "bf16 f32"), C_LE("dim", 32) };
static const RadConstraint cAttnDenseSmallH256[] = {
    C_EQ("head_dim", 256), C_EQ("gqa", 1), C_IN("dtype", "bf16"), C_LE("max_seqlen", 32),
};
static const RadConstraint cAttnCrossBf16[] = {
    C_IN("dtype", "bf16"), C_GE("head_dim", 32), C_LE("head_dim", 256), C_DIV("head_dim", 32),
    C_GE("gqa", 1), C_GE("causal", 0), C_LE("causal", 1),
};
static const RadConstraint cLoraExpand[] = {
    C_GE("R", 1), C_LE("R", 65536), C_GE("S", 1), C_LE("S", 1048576), C_IN("dtype", "bf16 f16 f32"),
};
/* Qwen4-Exp's ops on a card with no library of its own that serves them (Vega 20, RDNA2): the
 * gated residual, the routing sort and gather, the QSA block score, the vision tower's head_dim 72
 * attention and the IQR-V4 expert GEMM. The bounds are the kernels'. */
static const RadConstraint cAttnDenseBf16[] = {
    C_IN("dtype", "bf16"), C_GE("head_dim", 32), C_LE("head_dim", 256), C_DIV("head_dim", 32),
    C_GE("gqa", 1), C_GE("causal", 0), C_LE("causal", 1),
};
static const RadConstraint cAttnDenseH72Bf16[] = {
    C_IN("dtype", "bf16"), C_EQ("head_dim", 72), C_GE("gqa", 1), C_GE("causal", 0), C_LE("causal", 1),
};
static const RadConstraint cAttnDenseH80Bf16[] = {
    C_IN("dtype", "bf16"), C_EQ("head_dim", 80), C_GE("gqa", 1), C_GE("causal", 0), C_LE("causal", 1),
};
static const RadConstraint cHcRows[] = {
    C_GE("M", 1), C_GE("n", 1), C_GE("hc", 2), C_LE("hc", 8), C_IN("dtype", "bf16"),
};
static const RadConstraint cHcReadBf16[] = {
    C_GE("M", 1), C_DIV("n", 128), C_GE("n", 128), C_LE("n", 65536), C_GE("hc", 2), C_LE("hc", 8),
    C_DIV("lowrank", 4), C_GE("lowrank", 4), C_LE("lowrank", 512), C_LE("group", 128),
    C_LE("inject", 1), C_IN("dtype", "bf16"), C_IN("mix", "bf16"),
};
static const RadConstraint cHcReadE4m3[] = {
    C_GE("M", 1), C_DIV("n", 128), C_GE("n", 128), C_LE("n", 65536), C_GE("hc", 2), C_LE("hc", 8),
    C_DIV("lowrank", 64), C_GE("lowrank", 64), C_LE("lowrank", 512), C_LE("group", 128),
    C_LE("inject", 1), C_IN("dtype", "bf16"), C_IN("mix", "e4m3"),
};
static const RadConstraint cMoeScatterI32[] = {
    C_GE("M", 1), C_GE("n_expert", 1), C_LE("n_expert", 512), C_GE("top_k", 1),
};
static const RadConstraint cMoeGatherBf16[] = {
    C_IN("dtype", "bf16"), C_GE("M", 1), C_GE("n", 1), C_GE("top_k", 1), C_LE("top_k", 64),
};
static const RadConstraint cQsaScoreBf16[] = {
    C_DIV("n", 32), C_GE("n", 32), C_LE("n", 256), C_GE("heads", 1), C_LE("heads", 8),
    C_GE("blocks", 1), C_IN("dtype", "bf16"),
};
static const RadConstraint cMoeGemmIqrGen[] = {
    C_GE("M", 1), C_DIV("N", 16), C_DIV("K", 128), C_GE("n_expert", 1), C_LE("n_expert", 4096),
    C_GE("top_k", 1), C_EQ("group", 128), C_IN("dtype", "i8a8h"), C_IN("a_group", "128 256"),
};
static const RadConstraint cKvLenTrim[] = { C_GE("trim", 0) };
static const RadConstraint cDflashMarkov[] = {
    C_GE("steps", 1), C_DIV("rank", 32), C_LE("rank", 512),
    C_GE("n_vocab", 1), C_IN("dtype", "bf16"),
};
static const RadConstraint cSsdUpdate[] = {
    C_GE("M", 1),          C_GE("heads", 1),     C_LE("heads", 65535),
    C_EQ("d_state", 128),  C_GE("head_dim", 16), C_LE("head_dim", 256),
    C_DIV("head_dim", 16), C_IN("mode", "prefill verify"), C_IN("dtype", "bf16"),
};
static const RadConstraint cGdnGatedRmsNorm[] = { C_EQ("channels", 128) };
static const RadConstraint cGdnConvPrep[] = {
    C_EQ("conv_width", 4), C_EQ("head_k", 128), C_EQ("head_v", 128), C_EQ("chunk", 64),
};
static const RadConstraint cGdnConvUpdate[] = {
    C_EQ("conv_width", 4), C_EQ("head_k", 128), C_EQ("head_v", 128),
};
static const RadConstraint cDequantW4Bf16[] = {
    C_DIV("N", 16), C_DIV("K", 64), C_IN("dtype", "w4"),
};
static const RadConstraint cHadRotate[] = {
    C_IN("block", "128 256 512 1024"), C_DIV("n", 128), C_IN("dtype", "bf16"),
};
static const RadConstraint cHadQuantActI8[] = {
    C_DIV("n", 16), C_DIV("n", 128), C_LE("group", 512), C_IN("dtype", "bf16"),
};
static const RadConstraint cGdnGatedNormHadQuantI8[] = {
    C_DIV("n", 128), C_LE("group", 512), C_EQ("head_dim", 128), C_IN("dtype", "bf16"),
};
static const RadConstraint cPleGate[] = {
    C_IN("dtype", "bf16"), C_GE("n", 1), C_LE("n", 4096), C_GE("hc", 2),
};
static const RadConstraint cNgramIds[] = {
    C_GE("ngram", 2), C_LE("ngram", 8), C_GE("heads", 1),
};
static const RadConstraint cQsaWork[] = {
    C_GE("n", 1), C_GE("ratio", 1), C_GE("seqs", 1), C_GE("work", 1), C_IN("dtype", "bf16"),
};
static const RadConstraint cQsaWorkF32[] = {
    C_GE("n", 1), C_GE("ratio", 1), C_GE("seqs", 1), C_GE("work", 1), C_IN("dtype", "f32"),
};
static const RadConstraint cQsaTailStore[] = {
    C_GE("n", 1), C_GE("ratio", 1), C_GE("seqs", 1), C_IN("dtype", "bf16"),
};
static const RadConstraint cQsaTailStoreF32[] = {
    C_GE("n", 1), C_GE("ratio", 1), C_GE("seqs", 1), C_IN("dtype", "f32"),
};
static const RadConstraint cQsaBlockKey[] = {
    C_GE("n", 32), C_LE("n", 256), C_DIV("n", 32), C_GE("ratio", 1),
    C_GE("rotary_dim", 0), C_IN("dtype", "bf16"),
};
static const RadConstraint cQsaSelect[] = {
    C_GE("blocks", 1), C_GE("topk", 1), C_GE("ratio", 1),
};
static const RadConstraint cRowTopK[] = {
    C_DIV("N", 8), C_GE("M", 1), C_GE("R", 1), C_LE("R", 32), C_IN("dtype", "bf16"),
};
static const RadConstraint cRowTopKF32[] = {
    C_GE("N", 1), C_GE("M", 1), C_LE("M", 65535), C_GE("R", 1), C_LE("R", 32),
    C_IN("dtype", "f32"),
};
static const RadConstraint cRowTopKMerge[] = {
    C_GE("M", 1), C_GE("R", 1), C_LE("R", 32), C_GE("world_size", 1), C_IN("dtype", "bf16 f32"),
};
static const int64_t kTopkNch[] = { 0, 1024, 2048, 4096 };
static const int64_t kTopkPt1[] = { 2, 4, 8, 16 };
static const RadTunable tTopk[] = {
    { "nch", kTopkNch, NELEM(kTopkNch), 0, "requested chunk width in columns. 0 = derive from R and N at issue" },
    { "pt1", kTopkPt1, NELEM(kTopkPt1), 8, "stage-1 partial depth in waves" },
};
static const RadConstraint cDsaQuery[] = {
    C_GE("M", 1), C_LE("M", 2147483644), C_EQ("n", 128), C_IN("dtype", "bf16"),
};
static const RadConstraint cDsaPool[] = {
    C_GE("M", 1), C_EQ("n", 128), C_EQ("ratio", 4), C_IN("dtype", "bf16"),
};
static const RadConstraint cQuantActI8[] = {
    C_DIV("n", 16), C_IN("dtype", "bf16"),
};
static const RadConstraint cDflashConv[] = {
    C_EQ("taps", 2), C_EQ("group_size", 16), C_DIV("hidden_size", 128), C_IN("dtype", "bf16"),
};
static const RadConstraint cDflashConvT4[] = {
    C_EQ("taps", 4), C_EQ("group_size", 16), C_DIV("hidden_size", 128), C_IN("dtype", "bf16"),
};
static const RadConstraint cDflashSelect[] = {
    C_GE("steps", 1), C_GE("top_k", 1), C_LE("top_k", 32),
    C_DIV("rank", 32), C_LE("rank", 512), C_IN("dtype", "bf16"),
};
static const RadConstraint cDflashTree[] = {
    C_GE("steps", 1), C_LE("steps", 63), C_GE("top_k", 1), C_LE("top_k", 32),
    C_DIV("rank", 32), C_LE("rank", 512), C_GE("nodes", 1), C_LE("nodes", 63),
    C_IN("dtype", "bf16"),
};

static const RadConstraint cAttnLocalRel[] = {
    C_IN("dtype", "bf16"), C_LE("left", 63), C_EQ("right", 0),
};
static const RadConstraint cAttnNa3d[] = { C_EQ("head_dim", 64), C_IN("dtype", "bf16 f32") };
static const RadConstraint cAttnNa3d128[] = { C_EQ("head_dim", 128), C_IN("dtype", "bf16 f32") };
static const RadConstraint cAttnUmt5[] = { C_IN("dtype", "bf16") };
static const RadConstraint cBlockSelect[] = { C_LE("head_dim", 256) };
static const RadConstraint cPoolRows[] = { C_IN("dtype", "bf16 f32") };
static const RadConstraint cBlockSparse[] = { C_EQ("head_dim", 128), C_IN("dtype", "bf16") };
/* The flow sampler: a bf16 lane as the DiT plugins declare, or an f32 one (a latent kept in f32). */
static const RadConstraint cFlowSampler[]    = { C_IN("dtype", "bf16") };
static const RadConstraint cFlowSamplerF32[] = { C_IN("dtype", "f32") };
static const RadConstraint cMoeBiasAdd[] = {
    C_GE("M", 1), C_GE("N", 1), C_GE("n_expert", 1), C_LE("n_expert", 65536),
    C_GE("top_k", 1), C_IN("dtype", "bf16"),
};
static const RadConstraint cAudioAny[] = { C_IN("dtype", "bf16 f32") };
static const RadConstraint cCastF16[] = {
    C_IN("from", "bf16"), C_IN("to", "f16"),
};
static const RadConstraint cCastNarrow[] = {
    C_IN("from", "f32"), C_IN("to", "bf16"),
};
static const RadConstraint cCastWiden[] = {
    C_IN("from", "bf16"), C_IN("to", "f32"),
};
static const RadConstraint cCausalConv[] = { C_IN("dtype", "bf16"), C_GE("width", 2),
                                             C_LE("width", 8) };
static const RadConstraint cF32Row[]    = { C_IN("dtype", "f32") };
static const RadConstraint cGemmBiasF32[] = { C_GE("M", 1), C_IN("dtype", "f32") };
static const RadConstraint cGemmBiasBf16[] = { C_GE("M", 1), C_IN("dtype", "bf16") };
static const RadConstraint cRmsMod[] = { C_IN("dtype", "bf16"), C_DIV("n", 8), C_LE("n", 8192) };
static const RadConstraint cRmsModQ[] = { C_IN("dtype", "bf16"), C_DIV("n", 128), C_LE("n", 8192),
                                          C_EQ("group", 128) };
static const RadConstraint cRmsModHq[] = { C_IN("dtype", "bf16"), C_DIV("n", 128), C_LE("n", 8192),
                                           C_GE("group", 128), C_LE("group", 256),
                                           C_DIV("group", 128) };
static const RadConstraint cPatchUnfold[] = { C_IN("dtype", "f32"), C_LE("C", 64) };
static const RadConstraint cSnakeAa[] = { C_IN("dtype", "f32"), C_LE("k", 32) };
static const RadConstraint cGenRows8[] = { C_IN("dtype", "bf16"), C_DIV("n", 8) };
static const RadConstraint cGenAffine[] = { C_IN("dtype", "bf16"), C_LE("n", 64) };
static const RadConstraint cGenAffineF32[] = { C_IN("dtype", "f32"), C_LE("n", 64) };
static const RadConstraint cGridEmbed[] = { C_GE("n", 1), C_GE("side", 1), C_IN("dtype", "bf16") };
static const RadConstraint cKdaUpdate[] = {
    C_GE("M", 1),          C_GE("heads", 1),    C_LE("heads", 65535),
    C_EQ("head_k", 128),   C_EQ("head_v", 128), C_IN("mode", "prefill verify"),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cRaonMhc[] = {
    C_GE("M", 1), C_GE("n", 1), C_GE("streams", 2), C_LE("streams", 8), C_IN("dtype", "bf16"),
};
static const RadConstraint cRdaVScale[] = {
    C_GE("M", 1), C_GE("heads", 1), C_LE("heads", 65535),
    C_GE("head_v", 1), C_LE("head_v", 65535), C_IN("dtype", "bf16"),
};
static const RadConstraint cKvResolve[] = {
    C_GE("blocks", 1), C_GE("slots", 1), C_GE("sel_pitch", 1), C_GE("block_bytes", 1),
};
static const RadConstraint cL2Clip[] = { C_IN("dtype", "bf16"), C_GE("group", 1) };
static const RadConstraint cMhcPlain[] = {
    C_GE("M", 1),  C_LE("M", 65535), C_GE("n", 1),          C_LE("n", 16384),
    C_GE("hc", 2), C_LE("hc", 8),    C_IN("dtype", "bf16"),
};
static const RadConstraint cMhcPre[] = {
    C_GE("M", 1),          C_LE("M", 65535),      C_GE("n", 1),
    C_LE("n", 16384),      C_GE("hc", 2),         C_LE("hc", 8),
    C_IN("dtype", "bf16"), C_GE("iterations", 1), C_LE("iterations", 256),
};
static const RadConstraint cMhcPreNq[] = {
    C_GE("M", 1),          C_LE("M", 65535),      C_EQ("n", 4096),
    C_EQ("hc", 4),         C_IN("dtype", "bf16"), C_GE("iterations", 1),
    C_LE("iterations", 256),
};
static const RadConstraint cMhcPreFinish[] = {
    C_GE("M", 1),        C_LE("M", 65535),      C_EQ("n", 4096),       C_EQ("hc", 4),
    C_EQ("chunk", 2048), C_IN("dtype", "bf16"), C_GE("iterations", 1), C_LE("iterations", 256),
};
static const RadConstraint cMhcPrePartial[] = {
    C_GE("M", 1),     C_LE("M", 65535), C_EQ("n", 4096),   C_EQ("hc", 4),     C_EQ("chunk", 2048),
    C_GE("first", 0), C_LE("first", 7), C_GE("chunks", 1), C_LE("chunks", 8), C_IN("dtype", "bf16"),
};
static const RadConstraint cPairArgmax[] = {
    C_GE("n", 1), C_IN("dtype", "f32 fp32"),
};
static const RadConstraint cPleConv[]   = { C_IN("dtype", "bf16"), C_GE("width", 1),
                                            C_LE("width", 5), C_GE("dilation", 1),
                                            C_LE("dilation", 4) };
static const RadConstraint cQkNormRope[] = {
    C_LE("head_dim", 1024), C_DIV("head_dim", 2),
};
static const RadConstraint cRmsNormQuantI8[] = {
    C_DIV("n", 16), C_LE("n", 30720), C_IN("dtype", "bf16"),
};
static const RadConstraint cRmsNormQuantI8g[] = {
    C_DIV("n", 128), C_LE("n", 30720), C_IN("dtype", "bf16"),
};
static const int64_t kRmsQ8Reg[] = { 1, 0 };
static const RadTunable tRmsQ8[] = {
    { "reg", kRmsQ8Reg, NELEM(kRmsQ8Reg), 1,
      "decode heights: 1 = the row's operands loaded before the reductions, 0 = re-read each pass" },
};
static const RadConstraint cSconvRes[] = { C_IN("dtype", "bf16"), C_GE("width", 2),
                                           C_LE("width", 8), C_GE("heads", 0) };
static const RadConstraint cWindowOrder[] = { C_GE("M", 1) };

static const RadConstraint cAttnResMix[] = {
    C_GE("n_state", 0), C_LE("n_state", 15), C_GE("n_query", 1), C_LE("n_query", 4),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cExpertScale[] = {
    C_GE("top_k", 1), C_LE("top_k", 64), C_GE("n_expert", 1), C_IN("dtype", "bf16"),
};
static const RadConstraint cLiliAttn[] = {
    C_GE("head_dim", 1), C_LE("head_dim", 128), C_IN("dtype", "bf16"),
};
static const RadConstraint cLiliCand[] = {
    C_GE("k", 2), C_LE("k", 64), C_GE("world", 1), C_LE("world", 16), C_IN("dtype", "bf16"),
};
static const RadConstraint cLiliWalk[] = { C_GE("k", 1), C_LE("k", 64), C_IN("dtype", "bf16") };


/* ---- Round 8 Bucket 1 constraints ---- */
static const RadConstraint cBf16Row2[]  = { C_IN("dtype", "bf16"), C_DIV("n", 2) };
static const RadConstraint cCastBf16[] = {
    C_IN("from", "bf16"), C_IN("to", "bf16"),
};
static const RadConstraint cCastF32[] = {
    C_IN("from", "f32"), C_IN("to", "f32"),
};
static const RadConstraint cCastI32[] = {
    C_IN("from", "i32"), C_IN("to", "i32"),
};
static const RadConstraint cConv3dPointwise[] = { C_IN("dtype", "bf16"), C_EQ("stride", 1), C_EQ("stride_t", 1), C_IN("pad", "same"), C_IN("tpad", "zero"), C_EQ("tpre", 0), C_GE("cout", 1), C_LE("cout", 16384), C_EQ("k", 1), C_EQ("kt", 1),
    C_GE("cin", 1), C_LE("cin", 16384), C_EQ("causal", 0), C_EQ("reflect", 0) };
static const RadConstraint cConv3dRgb[] = { C_IN("dtype", "bf16"), C_EQ("stride", 1), C_EQ("stride_t", 1), C_IN("pad", "same"), C_IN("tpad", "zero"), C_EQ("tpre", 0), C_GE("cout", 1), C_LE("cout", 16384), C_EQ("k", 3), C_EQ("kt", 3),
                                           C_EQ("cin", 3), C_EQ("causal", 1), C_EQ("reflect", 1) };
static const RadConstraint cGemmNtF32[] = { C_GE("M", 1),         C_LE("M", 65535),
                                            C_GE("N", 1),         C_LE("N", 65536),
                                            C_GE("K", 1),         C_LE("K", 16384),
                                            C_IN("dtype", "bf16") };
static const RadConstraint cGramAccum[] = {
    C_DIV("n", 4), C_EQ("group", GEN_I8_GROUP), C_IN("dtype", "fp8a8 i8a8"),
};
static const RadConstraint cGramAccumBf16[] = {
    C_DIV("n", 4), C_IN("dtype", "bf16"),
};
static const RadConstraint cGroupNorm[] = { C_IN("dtype", "bf16 f32"), C_DIV("n", 8),
                                            C_LE("n", 8192), C_LE("groups", 256) };
static const RadConstraint cI32Row[]    = { C_IN("dtype", "i32") };
static const RadConstraint cKvF16[]  = { C_IN("kv_dtype", "f16"), C_DIV("head_dim", 2),
                                         C_DIV("block_size", 16) };
static const RadConstraint cKvFp8[]  = { C_IN("kv_dtype", "fp8_e4m3"), C_DIV("head_dim", 2),
                                         C_DIV("block_size", 16) };
static const RadConstraint cKvStore[]   = { C_GE("block_size", 1), C_IN("kv_dtype", "bf16") };
static const RadConstraint cKvStoreStreamedI8[] = { C_GE("block_size", 1), C_DIV("head_dim", 4),
                                                    C_LE("head_dim", 1024),
                                                    C_IN("kv_dtype", "i8") };
static const RadConstraint cLogitRerank[] = {
    C_GE("M", 1), C_GE("R", 1), C_LE("R", 32), C_GE("n_vocab", 1), C_GE("n_embd", 1),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cLoopCtlBlend[] = {
    C_GE("n", 1), C_IN("dtype", "bf16"),
};
static const RadConstraint cMusePatch[] = { C_IN("dtype","bf16"), C_EQ("K",1176), C_GE("M",1), C_LE("M",2147483647), C_GE("N",1), C_LE("N",2147483647) };
static const RadConstraint cNemotron[] = { C_IN("dtype", "bf16"), C_GE("M", 1), C_LE("M", 2147483647) };
static const RadConstraint cNemotronMerge[] = { C_IN("dtype", "bf16"), C_GE("M", 1), C_LE("M", 2147483647), C_EQ("merge",2) };
static const RadConstraint cNemotronRope128[] = { C_IN("dtype", "bf16"), C_GE("M", 1), C_LE("M", 2147483647), C_EQ("head_dim",128) };
static const RadConstraint cNemotronRope64[] = { C_IN("dtype", "bf16"), C_GE("M", 1), C_LE("M", 2147483647), C_EQ("head_dim",64) };
static const RadConstraint cPatchFold[] = { C_IN("dtype", "bf16 f32"), C_LE("C", 64) };
static const RadConstraint cPixtralPatch[] = { C_IN("dtype","bf16"), C_EQ("K",588), C_GE("M",1), C_LE("M",2147483647), C_GE("N",1), C_LE("N",2147483647) };
static const RadConstraint cPosembResample[] = { C_GE("S_h", 1), C_GE("S_w", 1), C_GE("T_h", 1),
                                                C_GE("T_w", 1), C_GE("n", 1), C_IN("dtype", "bf16 f32") };
static const RadConstraint cQkNormRopeGate[] = {
    C_IN("q_dtype", "bf16"), C_LE("head_dim", 256), C_DIV("head_dim", 32),
};
static const RadConstraint cQkNormRopeGateKv[] = {
    C_IN("q_dtype", "bf16"), C_LE("head_dim", 256), C_DIV("head_dim", 32),
    C_GE("block_size", 1), C_IN("kv_dtype", "fp8_e4m3"),
};
static const RadConstraint cQkNormRopeGateKvStreamedBf16[] = {
    C_IN("q_dtype", "bf16"), C_LE("head_dim", 256), C_DIV("head_dim", 32),
    C_GE("block_size", 1), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cQkNormRopeGateKvStreamedI8[] = {
    C_IN("q_dtype", "bf16"), C_LE("head_dim", 256), C_DIV("head_dim", 32),
    C_GE("block_size", 1), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cQkvNormRope[] = {
    C_GE("head_dim", 256), C_LE("head_dim", 512), C_DIV("head_dim", 256), C_IN("dtype", "bf16"),
};
static const RadConstraint cQkvNormRopeH128[] = {
    C_EQ("head_dim", 128), C_IN("dtype", "bf16"),
};
static const RadConstraint cQkvNormRopeKv[] = {
    C_GE("head_dim", 128), C_LE("head_dim", 512), C_DIV("head_dim", 128), C_IN("dtype", "bf16"),
    C_GE("block_size", 1), C_IN("kv_dtype", "fp8_e4m3"),
};
static const RadConstraint cQkvNormRopeKvBf16[] = {
    C_GE("head_dim", 256), C_LE("head_dim", 512), C_DIV("head_dim", 256), C_IN("dtype", "bf16"),
    C_GE("block_size", 1), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cQkvNormRopeKvH128Bf16[] = {
    C_EQ("head_dim", 128), C_IN("dtype", "bf16"),
    C_GE("block_size", 1), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cQkvNormRopeKvI8[] = {
    C_GE("head_dim", 128), C_LE("head_dim", 512), C_DIV("head_dim", 128), C_IN("dtype", "bf16"),
    C_GE("block_size", 1), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cResizeBil[] = { C_IN("dtype", "bf16 f32"), C_DIV("n", 8) };
static const RadConstraint cRopeRow[]   = { C_GE("head_dim", 1),
                                            C_IN("mode", "neox mrope gptj imrope axial imrope_gptj") };
static const RadConstraint cRopeTable[] = {
    C_GE("M", 1), C_GE("rot", 2), C_DIV("rot", 2), C_IN("dtype", "f32 bf16"),
};
static const RadConstraint cRouterSigmoid[] = { C_GE("M", 1),        C_LE("M", 65535),
                                                C_GE("n_expert", 1), C_LE("n_expert", 512),
                                                C_GE("top_k", 1),    C_LE("top_k", 32),
                                                C_IN("dtype", "f32") };
static const RadConstraint cRouterSigmoidGroup[] = { C_GE("M", 1),        C_LE("M", 65535),
                                                     C_GE("n_expert", 1), C_LE("n_expert", 512),
                                                     C_GE("top_k", 1),    C_LE("top_k", 32),
                                                     C_GE("n_group", 1),  C_LE("n_group", 32),
                                                     C_IN("dtype", "f32") };
static const RadConstraint cRouterSigmoidGroupScatter[] = {
    C_GE("M", 1),        C_LE("M", 1024),
    C_GE("n_expert", 1), C_LE("n_expert", 512),
    C_GE("top_k", 1),    C_LE("top_k", 32),
    C_GE("n_group", 1),  C_LE("n_group", 32),
    C_IN("dtype", "f32")
};
static const RadConstraint cRouterSigmoidScatter[] = { C_GE("M", 1),        C_LE("M", 1024),
                                                       C_GE("n_expert", 1), C_LE("n_expert", 512),
                                                       C_GE("top_k", 1),    C_LE("top_k", 32),
                                                       C_IN("dtype", "f32") };
static const RadConstraint cRouterTopK[] = {
    C_GE("M", 1), C_GE("n_expert", 1), C_LE("n_expert", 512), C_GE("top_k", 1),
    C_LE("top_k", 32), C_IN("dtype", "bf16"),
};
static const RadConstraint cSoftmax2[] = { C_IN("dtype", "f32"), C_EQ("n", 2) };
static const RadConstraint cSwigluClampedQuant[] = {
    C_GE("M", 1), C_LE("M", 65535), C_DIV("n", 4), C_EQ("group", GEN_FP8_BLOCK),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cTconvDw[] = { C_IN("dtype", "bf16"), C_EQ("k", 5), C_DIV("n", 8) };
static const RadConstraint cU8Row4[]    = { C_IN("dtype", "u8"), C_DIV("n", 4) };
/* The image filters' ops (gen_filter.hip). */
static const RadConstraint cFiltElem[]  = { C_IN("dtype", "bf16 f32"), C_GE("n", 1) };
static const RadConstraint cUnshuffle[] = { C_IN("dtype", "bf16 f32"), C_GE("C", 1), C_GE("r", 1) };
static const RadConstraint cWaveletBlur[] = { C_IN("dtype", "bf16 f32"), C_GE("n", 1) };
static const RadConstraint cConv2dDw[]  = { C_IN("dtype", "bf16"), C_GE("n", 1), C_GE("width", 1),
                                            C_GE("k", 1), C_IN("act", "none gelu") };
static const RadConstraint cAttnSwin[]  = { C_IN("dtype", "bf16"), C_GE("head_dim", 1),
                                            C_LE("head_dim", 64), C_GE("n_head", 1) };
static const RadConstraint cXca[]       = { C_IN("dtype", "bf16"), C_GE("head_dim", 1),
                                            C_LE("head_dim", 64), C_GE("n_head", 1) };
static const RadConstraint cGateMix[]   = { C_IN("dtype", "bf16"), C_GE("n", 1) };
static const RadConstraint cPoolWide[]  = { C_IN("dtype", "bf16"), C_GE("n", 1), C_GE("k", 1024) };

static const RadConstraint cNormJoin[] = {
    C_GE("n", 1), C_LE("n", 6144), C_IN("dtype", "bf16"),
};
static const RadConstraint cNormJoinRoute[] = {
    C_GE("n", 128), C_LE("n", 6144), C_DIV("n", 128), C_EQ("group", 128), C_IN("dtype", "bf16"),
};

/* Compact row-definition macros (100% identical RadKernelInfo expansion). */
#define D_0 "qk_norm_rope_gate, and kv_store_streamed (host mirror always, resident ring slot too) from the same launch"
#define D_1 "bf16 x, bf16 or f32 table, i32 coord, f32 taps"
#define D_2 "any M and n; both row pitches are read off the operands"
#define D_3 "any n and side; coord [4, M] dense; one workgroup a row"
#define D_4 "bf16 in, f32 values + i32 ids out, ties to the lower id"
#define D_5 "any n; both row pitches read off the operands"
#define D_6 "i32 cand_id, f32 cand_val, RadSampleParams"
#define D_7 "any M and vocabulary; one workgroup a row"
#define D_8 "any M, row pitches honoured; n a multiple of 8"

static const RadConstraint cRmsStore[] = {
    C_GE("M", 1), C_GE("n", 1), C_GE("head_dim", 1), C_GE("n_head_kv", 1),
    C_GE("block_size", 1), C_IN("dtype", "bf16"),
    C_IN("kv_dtype", "bf16 fp8_e4m3 i8"),
};

/* rmsnorm into y, then kv_store of y's two halves, in one launch. */
static int gen_rad_rmsnorm_kv_store(const RadArgs* a, RadStream s) {
    if (!a || !a->t || a->n_t < 5) return RAD_E_INVAL;
    const int64_t n = rad_args_geti_or(a, "n", 0), hd = rad_args_geti_or(a, "head_dim", 0);
    const int64_t kvh = rad_args_geti_or(a, "n_head_kv", 1);
    const RadTensor& y = a->t[2];
    if (y.rank != 2 || y.shape[0] <= 0) return RAD_E_SHAPE;
    const int64_t M = y.shape[0];
    if (n <= 0 || hd <= 0 || kvh <= 0 || n != 2 * hd * kvh || y.shape[1] != n) return RAD_E_SHAPE;
    if (y.stride[1] != 1 || y.stride[0] < n) return RAD_E_STRIDE;
    for (int i = 0; i < 5; ++i)
        if (!rad_arg_in(a, i)) return RAD_E_INVAL;
    const char* dt = rad_args_gets(a, "kv_dtype");
    if (!dt) return RAD_E_INVAL;
    const bool i8 = !strcmp(dt, "i8");
    const bool fp8 = !strcmp(dt, "fp8_e4m3") || !strcmp(dt, "fp8_e5m2");
    if (!i8 && !fp8 && strcmp(dt, "bf16")) return RAD_E_UNSUPPORTED;

    const RadParam np[] = { RAD_INT("M", M), RAD_INT("n", n),
                            RAD_F64("eps", rad_args_getf_or(a, "eps", 1e-6)),
                            RAD_F64("wadd", rad_args_getf_or(a, "wadd", 0.0)),
                            RAD_STR("dtype", "bf16") };
    const RadTensor nt[] = { a->t[0], a->t[1], a->t[2] };
    RadArgs na = *a;
    na.t = nt; na.n_t = 3; na.p = np; na.n_p = NELEM(np);
    const int rc = gen_rad_rmsnorm(&na, s);
    if (rc < 0) return rc;

    RadTensor k = y, v = y;
    k.rank = v.rank = 2;
    k.shape[0] = v.shape[0] = M;
    k.shape[1] = v.shape[1] = kvh * hd;
    k.stride[0] = v.stride[0] = y.stride[0];
    k.stride[1] = v.stride[1] = 1;
    v.data = (uint8_t*)y.data + rad_dtype_bytes(y.dtype, kvh * hd);

    const RadParam sp[] = { RAD_INT("M", M), RAD_INT("head_dim", hd),
                            RAD_INT("n_head_kv", kvh),
                            RAD_INT("block_size", rad_args_geti_or(a, "block_size", 0)),
                            RAD_STR("kv_dtype", dt),
                            RAD_F64("k_scale", rad_args_getf_or(a, "k_scale", 1.0)),
                            RAD_F64("v_scale", rad_args_getf_or(a, "v_scale", 1.0)) };
    const RadTensor st[] = { k, v, a->t[3], a->t[4] };
    RadArgs sa = *a;
    sa.t = st; sa.n_t = 4; sa.p = sp; sa.n_p = NELEM(sp);
    return (i8 ? gen_rad_kv_store_i8 : gen_rad_kv_store)(&sa, s);
}

static const RadKernelInfo kRows[] = {
ROW_DEV_NOTUNE("sample_ngram_ban_f32", "sample_ngram_ban", "sample",
    "the windowed no-repeat-ngram ban (SlidingWindowNoRepeatNgramProcessor): every token that would complete an n-gram the last `window` tokens of the row's history contain is set to -infinity",
    "any vocabulary; one block a row, hardware-neutral HIP",
    "f32 logits in place, i32 history, i32 {n, window} per-row pair",
    GEN_PRIO_ONLY, cSampleVoc, gen_rad_sample_ngram_ban, nullptr, nullptr, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("kv_len_trim", "kv_len_trim", "misc",
    "a batch's per-sequence context lengths less a runtime trim",
    "any sequence count; the trim is the extent of `tail`",
    "int32 in, int32 out, clamped at zero",
    GEN_PRIO_ONLY, cKvLenTrim, gen_rad_kv_len_trim, nullptr, nullptr, nullptr, gen_shape_kv_len_trim, nullptr),

ROW_DEV_NOTUNE("dflash_markov_greedy_bf16", "dflash_markov_greedy", "dflash",
    "Full-vocabulary DSpark Markov bias and serial greedy argmax; dependent positions each follow a complete scan of the draft-head vocabulary",
    "steps >= 1, rank a multiple of 32 and <= 512, 64 vocabulary ids per scratch tile",
    "bf16 logits and codebooks, i32 anchor, f32/i32 tile winners, i32 tokens out",
    GEN_PRIO_ONLY, cDflashMarkov, gen_rad_dflash_markov_greedy, nullptr, nullptr, nullptr, gen_shape_dflash_markov, nullptr),

ROW_DEV_NOTUNE("dflash_markov_greedy_f32", "dflash_markov_greedy_f32", "dflash",
    "Full-vocabulary DSpark greedy walk with F32 base logits",
    "steps >= 1, rank a multiple of 32 and <= 512, 64 vocabulary ids per scratch tile",
    "f32 logits, bf16 codebooks, i32 anchor, f32/i32 tile winners, i32 tokens out",
    GEN_PRIO_ONLY, cDflashMarkov, gen_rad_dflash_markov_greedy_f32, nullptr, nullptr, nullptr, gen_shape_dflash_markov_f32, nullptr),

ROW_DEV_NOTUNE("ssd_update_n128_bf16", "ssd_update", "gdn",
    "Mamba-2 recurrence and candidate states",
    "heads 1..65535, d_state 128, head_dim a multiple of 16 up to 256, prefill and verify",
    "bf16 activations, f32 A_log, dt_bias, D and state",
    GEN_PRIO_ONLY, cSsdUpdate, gen_rad_ssd_update, nullptr, nullptr, nullptr, gen_shape_ssd_update, nullptr),

ROW_DEV_NOTUNE("sample_chain_f32", "sample_chain", "sample",
    "temperature, softmax, top_k, top_p, min_p, renormalise and draw in one workgroup a position",
    "any vocabulary and any M; hardware-neutral HIP",
    "f32 logits, f32 uniforms, u32 query tokens or absent, {u32 tok, u32 tok_excl, f32 p_query} out",
    GEN_PRIO_ONLY, cSampleVoc, gen_rad_sample_chain, nullptr, nullptr, nullptr, gen_shape_sample_chain, nullptr),

ROW_DEV_NOTUNE("sample_penalties_f32", "sample_penalties", "sample",
    "repetition, frequency and presence penalties over a token-id history window, in place",
    D_7,
    "f32 logits, RadSampleParams, i32 history",
    GEN_PRIO_ONLY, cSampleVoc, gen_rad_sample_penalties, nullptr, nullptr, nullptr, gen_shape_sample_penalties, nullptr),

ROW_DEV_NOTUNE("sample_dry_f32", "sample_dry", "sample",
    "DRY repetition penalty over a token-id history window, in place",
    D_7,
    "f32 logits, RadSampleParams, i32 history, optional i32 breakers",
    GEN_PRIO_ONLY, cSampleVoc, gen_rad_sample_dry, nullptr, nullptr, nullptr, gen_shape_sample_dry, nullptr),

ROW_DEV_NOTUNE("sample_temp_f32", "sample_temp", "sample",
    "in-place temperature division over a logits row; temp <= 0 leaves the row alone",
    "any M and vocabulary; chained at M <= 64",
    "f32 logits, RadSampleParams",
    GEN_PRIO_ONLY, cSampleVoc, gen_rad_sample_temp, nullptr, nullptr, nullptr, gen_shape_sample_temp, nullptr),

ROW_DEV_NOTUNE("sample_mask_f32", "sample_mask", "sample",
    "grammar bitmask applied to logits in place; cleared bits become -infinity",
    D_7,
    "f32 logits, RadSampleParams, i32 bitmask",
    GEN_PRIO_ONLY, cSampleVoc, gen_rad_sample_mask, nullptr, nullptr, nullptr, gen_shape_sample_mask, nullptr),

ROW_DEV_NOTUNE("sample_logit_bias_f32", "sample_logit_bias", "sample",
    "per-row single-token additive logit bias",
    D_7,
    "f32 logits, i32 cols, f32 boosts",
    GEN_PRIO_ONLY, cSampleVoc, gen_rad_sample_logit_bias, nullptr, nullptr, nullptr, gen_shape_sample_logit_bias, nullptr),

ROW_DEV_NOTUNE("sample_topk_f32", "sample_topk", "sample",
    "exact radix top-k over a logits row with bitonic sort descending, optional vocab-parallel pairs",
    "any M and vocabulary, n_cand <= 4096; chained at M <= 64",
    "f32 logits, RadSampleParams, i32 cand_id, f32 cand_val, optional i32 pairs",
    GEN_PRIO_ONLY, cSampleVoc, gen_rad_sample_topk, nullptr, nullptr, nullptr, gen_shape_sample_topk, nullptr),

ROW_DEV_NOTUNE("sample_argmax_f32", "sample_argmax", "sample",
    "greedy argmax over a logits row, lowest id wins ties",
    D_7,
    "f32 logits, RadSampleParams, i32 tokens out",
    GEN_PRIO_ONLY, cSampleVoc, gen_rad_sample_argmax, nullptr, nullptr, nullptr, gen_shape_sample_argmax, nullptr),

ROW_DEV_NOTUNE("sample_logprobs_f32", "sample_logprobs", "sample",
    "row logsumexp, max, and top-k logprobs in one pass over the logits row",
    "any M and vocabulary, k in [1, 64]",
    "f32 logits, RadSampleParams, f32 out [M, 2 + 2*k]",
    GEN_PRIO_ONLY, cSampleLogprobs, gen_rad_sample_logprobs, nullptr, nullptr, nullptr, gen_shape_sample_logprobs, nullptr),

ROW_DEV_NOTUNE("sample_topp_f32", "sample_topp", "sample",
    "nucleus (top-p) narrowing over a sorted candidate set, in place",
    "n_cand in [1, 4096]",
    D_6,
    GEN_PRIO_ONLY, cSampleCand, gen_rad_sample_topp, nullptr, nullptr, nullptr, gen_shape_sample_narrow, nullptr),

ROW_DEV_NOTUNE("sample_minp_f32", "sample_minp", "sample",
    "min-p narrowing over a sorted candidate set, in place",
    "n_cand in [1, 4096]",
    D_6,
    GEN_PRIO_ONLY, cSampleCand, gen_rad_sample_minp, nullptr, nullptr, nullptr, gen_shape_sample_narrow, nullptr),

ROW_DEV_NOTUNE("sample_typical_f32", "sample_typical", "sample",
    "locally-typical narrowing over a sorted candidate set, in place",
    "n_cand in [1, 4096]",
    D_6,
    GEN_PRIO_ONLY, cSampleCand, gen_rad_sample_typical, nullptr, nullptr, nullptr, gen_shape_sample_narrow, nullptr),

ROW_DEV_NOTUNE("sample_xtc_f32", "sample_xtc", "sample",
    "exclude-top-choices (XTC) narrowing over a sorted candidate set, in place",
    "n_cand in [1, 4096]",
    D_6,
    GEN_PRIO_ONLY, cSampleCand, gen_rad_sample_xtc, nullptr, nullptr, nullptr, gen_shape_sample_narrow, nullptr),

ROW_DEV_NOTUNE("sample_pick_f32", "sample_pick", "sample",
    "softmax inverse-CDF draw from a sorted candidate set using splitmix64",
    "n_cand in [1, 4096]; chained at M <= 64",
    "i32 cand_id, f32 cand_val, RadSampleParams, i32 tokens out",
    GEN_PRIO_ONLY, cSampleCand, gen_rad_sample_pick, nullptr, nullptr, nullptr, gen_shape_sample_pick, nullptr),

ROW_DEV_NOTUNE("sample_merge_topk_f32", "sample_merge_topk", "sample",
    "vocab-parallel merge of gathered (u32 global id, f32 logit) pairs into sorted top-k candidates",
    "n_cand in [1, 4096]; chained at M <= 64",
    "i32 gathered pairs, RadSampleParams, i32 cand_id, f32 cand_val",
    GEN_PRIO_ONLY, cSampleCand, gen_rad_sample_merge_topk, nullptr, nullptr, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("gdn_gated_rmsnorm_h128_bf16", "gdn_gated_rmsnorm", "gdn",
    "gated rms norm over a row: out = rms(x) . w . act(z), for the prefill path",
    "128 channels per row, one 32-lane sub-warp per row; silu or sigmoid gate",
    "bf16 x / z / out, fp32 weight",
    GEN_PRIO_ONLY, cGdnGatedRmsNorm, gen_rad_gdn_gated_rmsnorm, nullptr, nullptr, nullptr, gen_shape_gdn_gated_rmsnorm, nullptr),

ROW_DEV_NOTUNE("dequant_w4_bf16", "dequant_w4", "gemm",
    "packed 4-bit weight back to row-major bf16, undoing the fragment order",
    "N a multiple of 16, K a multiple of 64; group must divide K",
    "4-bit in with f16 scale+zero, bf16 out",
    GEN_PRIO_ONLY, cDequantW4Bf16, gen_rad_dequant_w4, nullptr, nullptr, nullptr, gen_shape_dequant_w4, nullptr),

ROW_DEV_NOTUNE("had_quant_act_i8", "had_quant_act_i8", "quant",
    "block Hadamard along K then per-row symmetric int8 quantisation",
    "K a multiple of 128; rotation width 128/256/512 dividing K; K*4 bytes must fit LDS",
    "bf16 in, int8 out with f32 per-row scale carrying 1/sqrt(had)",
    GEN_PRIO_ONLY, cHadQuantActI8, gen_rad_had_quant_act_i8, nullptr, nullptr, nullptr, gen_shape_had_quant_act_i8, nullptr),

ROW_DEV_NOTUNE("had_rotate_bf16", "had_rotate", "quant",
    "the orthonormal Walsh-Hadamard rotation of prism-ml's basis, the signs before it (or after "
    "it, inverse); libref's bits",
    "any M; block 128/256/512/1024 dividing n; a 32-lane group a (row, block); y may be x",
    "bf16 x and y (row pitches read off the operands), i8 signs, f32 inside",
    GEN_PRIO_ONLY, cHadRotate, gen_rad_had_rotate, nullptr, nullptr, nullptr, gen_shape_had_rotate, nullptr),

ROW_DEV_NOTUNE("rmsnorm_had_quant_i8", "rmsnorm_had_quant_i8", "quant",
    "residual add, RMS norm, block Hadamard and per-row int8 quantisation in one pass",
    "K a multiple of 128; rotation width 128/256/512 dividing K; residual and out_bf16 optional",
    "bf16 in, int8 out with f32 per-row scale carrying 1/sqrt(had), optional bf16 out",
    GEN_PRIO_ONLY, cHadQuantActI8, gen_rad_rmsnorm_had_quant_i8, nullptr, nullptr, nullptr, gen_shape_rmsnorm_had_quant_i8, nullptr),

ROW_DEV_NOTUNE("gated_had_quant_i8", "gated_had_quant_i8", "quant",
    "gated product (silu, sigmoid, or situ), block Hadamard and per-row int8 quantisation",
    "K a multiple of 128; rotation width 128/256/512 dividing K; K*4 bytes must fit LDS",
    "bf16 in, int8 out with f32 per-row scale carrying 1/sqrt(had)",
    GEN_PRIO_ONLY, cHadQuantActI8, gen_rad_gated_had_quant_i8, nullptr, nullptr, nullptr, gen_shape_gated_had_quant_i8, nullptr),

ROW_DEV_NOTUNE("gdn_gated_norm_had_quant_i8", "gdn_gated_norm_had_quant_i8", "quant",
    "GDN gated RMS norm over 128-wide heads, block Hadamard and per-row int8 quantisation",
    "head 128; K a multiple of 128 and of rotation width 128/256/512",
    "bf16 x and z, f32 norm weight, int8 out with f32 per-row scale carrying 1/sqrt(had)",
    GEN_PRIO_ONLY, cGdnGatedNormHadQuantI8, gen_rad_gdn_gated_norm_hq_i8, nullptr, nullptr, nullptr, gen_shape_gdn_gated_norm_had_quant_i8, nullptr),

ROW_DEV_NOTUNE("ple_gate_bf16", "ple_gate", "norm",
    "PLE's dot-product gate, one workgroup a (row, stream) pair",
    "n up to 4096 -- every reduction is over one stream's n and lives in a workgroup",
    "bf16 activations, F32 norm gains",
    GEN_PRIO_ONLY, cPleGate, gen_rad_ple_gate, nullptr, nullptr, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("ngram_ids_i32", "ngram_ids", "vocab",
    "PLE's hashed n-gram row ids, one thread a token",
    "any heads and n-gram size up to 8; heads must divide into ngram-1 equal blocks",
    "i32 tokens and state, i64 multipliers and per-head vocab sizes and offsets",
    GEN_PRIO_ONLY, cNgramIds, gen_rad_ngram_ids, nullptr, nullptr, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("ngram_hint_i32", "ngram_hint", "vocab",
    "the n-gram row ids of each sequence's newest token on a draft pass, one thread a sequence",
    "any heads and n-gram size up to 8; heads must divide into ngram-1 equal blocks",
    "i32 tokens, positions, tail and ids, i64 multipliers and per-head vocab sizes and offsets",
    GEN_PRIO_ONLY, cNgramIds, gen_rad_ngram_hint, nullptr, nullptr, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("qsa_work_bf16", "qsa_work", "attn",
    "gather the blocks completing this step into the flat list qsa_block_key reads",
    "any declared sequence maximum; any token count, any ratio",
    "bf16 keys and tail in, i32 position/cu_seqlens/block table; bf16 staging plane and i32 pages out",
    GEN_PRIO_ONLY, cQsaWork, gen_rad_qsa_work, nullptr, nullptr, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("qsa_tail_store_bf16", "qsa_tail_store", "attn",
    "park the raw index keys of the tokens that have not completed a block, one slot a position",
    "any token count, any width, any ratio",
    "bf16 keys in, i32 position and cu_seqlens; bf16 tail written in place",
    GEN_PRIO_ONLY, cQsaTailStore, gen_rad_qsa_tail_store, nullptr, nullptr, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("qsa_work_f32", "qsa_work", "attn",
    "qsa_work_bf16's gather over f32 planes: the same kernel at 32-bit elements",
    "as qsa_work_bf16",
    "f32 keys and tail in; f32 staging plane out",
    GEN_PRIO_ONLY, cQsaWorkF32, gen_rad_qsa_work, nullptr, nullptr, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("qsa_tail_store_f32", "qsa_tail_store", "attn",
    "qsa_tail_store_bf16's store over f32 planes: the same kernel at 32-bit elements",
    "as qsa_tail_store_bf16",
    "f32 keys in, f32 tail written in place",
    GEN_PRIO_ONLY, cQsaTailStoreF32, gen_rad_qsa_tail_store, nullptr, nullptr, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("qsa_block_key_bf16", "qsa_block_key", "attn",
    "QSA indexer compressed key: mean of ratio raw keys, RMS-normed, rotated at block's first position",
    "n a multiple of 32 up to 256, even rotary_dim <= n, any ratio and M",
    "bf16 keys in with f32 gain; bf16 out, one row a block",
    GEN_PRIO_ONLY, cQsaBlockKey, gen_rad_qsa_block_key, nullptr, nullptr, nullptr, gen_shape_qsa_block_key, nullptr),

ROW_DEV_NOTUNE("quant_act_i8", "quant_act_i8", "quant",
    "per-row symmetric int8 quantisation of a bf16 activation in WMMA A-fragment byte order",
    "K a multiple of 16; one workgroup per row",
    "bf16 in, int8 out with f32 per-row scale, optional per-group row sums",
    GEN_PRIO_ONLY, cQuantActI8, gen_rad_quant_act_i8, nullptr, nullptr, nullptr, gen_shape_quant_act_i8, nullptr),

ROW_DEV_NOTUNE("dflash_conv_t2_g16_bf16", "dflash_conv", "dflash",
    "DFlash2 grouped dynamic depthwise conv: coefficient add, both taps and block-position mask",
    "taps 2, group_size 16, hidden_size divisible by 128, block_size power of two",
    "bf16 x / delta / base / out, fp32 accumulate",
    GEN_PRIO_ONLY, cDflashConv, gen_rad_dflash_conv, nullptr, nullptr, nullptr, gen_shape_dflash_conv, nullptr),

ROW_DEV_NOTUNE("dflash_conv_t4_g16_bf16", "dflash_conv", "dflash",
    "DFlash2 grouped dynamic depthwise conv: coefficient add, four taps and block-position mask",
    "taps 4, group_size 16, hidden_size divisible by 128, block_size power of two",
    "bf16 x / delta / base / out, fp32 accumulate",
    GEN_PRIO_ONLY, cDflashConvT4, gen_rad_dflash_conv, nullptr, nullptr, nullptr, gen_shape_dflash_conv, nullptr),

ROW_DEV_NOTUNE("dflash_select_bf16", "dflash_select", "dflash",
    "DFlash2 candidate selector: low-rank edge scores and greedy walk, one workgroup a sequence",
    "top_k <= 32 and rank a multiple of 32 and <= 512",
    "i32 candidate ids, f32 unary logits, bf16 hp and codebooks, i32 tokens out",
    GEN_PRIO_ONLY, cDflashSelect, gen_rad_dflash_select, nullptr, nullptr, nullptr, gen_shape_dflash_select, nullptr),

ROW_DEV_NOTUNE("dflash_tree_bf16", "dflash_tree", "dflash",
    "DFlash2 candidate lattice grown best-first into a tree, one workgroup a sequence",
    "top_k <= 32, rank a multiple of 32 and <= 512, steps and nodes <= 63",
    "i32 candidate ids, f32 unary logits, bf16 hp and codebooks, i32 tokens and parents out",
    GEN_PRIO_ONLY, cDflashTree, gen_rad_dflash_tree, nullptr, nullptr, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("ple_conv_bf16", "ple_conv", "norm",
    "PLE's dilated depthwise conv, silu and residual add; one thread a channel",
    "width up to 5 and dilation up to 4 -- (width-1)*dilation is a register window",
    "bf16 activations, weights and conv state; i32 cu, slots, has_init and num_accepted",
    GEN_PRIO_ONLY, cPleConv, gen_rad_ple_conv),
ROW_DEV_NOTUNE("ple_conv_bias_bf16", "ple_conv_bias", "norm",
    "ple_conv with a per-channel bias inside the silu (Mamba-2's conv1d); one thread a channel",
    "width up to 5 and dilation up to 4 -- (width-1)*dilation is a register window",
    "bf16 activations, weights, bias and conv state; i32 cu, slots, has_init and num_accepted",
    GEN_PRIO_ONLY, cPleConv, gen_rad_ple_conv_bias),
ROW_DEV_NOTUNE("causal_conv1d_bf16", "causal_conv1d", "conv",
    "depthwise causal conv with no activation (ple_conv's kernel); one thread a channel",
    "width 2 to 8, undilated",
    "bf16 activations, weights and conv state; i32 cu, slots, has_init and num_accepted",
    GEN_PRIO_ONLY, cCausalConv, gen_rad_causal_conv1d),
ROW_DEV_NOTUNE("sconv_res_bf16", "sconv_res", "conv",
    "Inkling 2's short convolution with its residual and dynamic taps; one thread a channel",
    "width up to 8, undilated; heads 0 or a count dividing n",
    "bf16 activations, weights, dyn and conv state; i32 cu, slots, has_init and num_accepted",
    GEN_PRIO_ONLY, cSconvRes, gen_rad_sconv_res),
ROW_DEV_NOTUNE("sconv_res_add_bf16", "sconv_res_add", "conv",
    "Inkling 2's short convolution with stream residual add (`y = add_resid + sconv_res(x)`)",
    "width up to 8, undilated; heads 0 or a count dividing n",
    "bf16 activations, weights, add_resid, dyn and conv state; i32 cu, slots, has_init and num_accepted",
    GEN_PRIO_ONLY, cSconvRes, gen_rad_sconv_res_add),
ROW_DEV_NOTUNE("l2_clip_bf16", "l2_clip", "elem",
    "Inkling 2's per-group L2 clip with an optional scale and a position tau; one wave a (row, group)",
    "any group size dividing n",
    "bf16 activations and scale, i32 positions; pitched x and y, y may alias x",
    GEN_PRIO_ONLY, cL2Clip, gen_rad_l2_clip),
ROW_DEV_NOTUNE("cast_bf16_f32", "cast", "elem",
    "y = x, bf16 widened to f32",
    D_2,
    "bf16 in, f32 out, exact",
    GEN_PRIO_ONLY, cCastWiden, gen_rad_cast_widen, nullptr, nullptr, nullptr, gen_shape_cast),
ROW_DEV_NOTUNE("cast_bf16_f16", "cast", "elem",
    "y = x, bf16 narrowed to f16",
    D_2,
    "bf16 in, f16 out, rounded to nearest even (a value past f16's range becomes an infinity)",
    GEN_PRIO_ONLY, cCastF16, gen_rad_cast_f16, nullptr, nullptr, nullptr, gen_shape_cast),
ROW_DEV_NOTUNE("cast_f32_bf16", "cast", "elem",
    "y = x, f32 narrowed to bf16",
    D_2,
    "f32 in, bf16 out, rounded to nearest even",
    GEN_PRIO_ONLY, cCastNarrow, gen_rad_cast_bf16, nullptr, nullptr, nullptr, gen_shape_cast),
ROW_DEV_NOTUNE("act_mul_bf16", "act_mul", "elem",
    "gated activation over two operands: act(a) rounded, times b",
    "any n; a, b and y each at their own row pitch, so both may be column slices of one buffer",
    "bf16 in and out, f32 arithmetic, libm silu / erf / tanh",
    GEN_PRIO_ONLY, cAttnUmt5, gen_rad_act_mul, nullptr, nullptr, nullptr, gen_shape_binary),
ROW_DEV_NOTUNE("seg_mean_bf16", "seg_mean", "elem",
    "mean pooling: one row a cu_seqlens segment",
    "any n; 32 columns by 8 row lanes a workgroup, one workgroup row a segment",
    "bf16 in and out, f64 sum, one rounding",
    GEN_PRIO_ONLY, cAttnUmt5, gen_rad_seg_mean),
ROW_DEV_NOTUNE("subframe_expand_bf16", "subframe_expand", "elem",
    "one encoder row's projection over the frames it covers, each with its own learned embedding",
    "any n and mult; a thread an output column, the row axis grid-strided",
    "bf16 x / w / y, f32 sum, one rounding",
    GEN_PRIO_ONLY, cAttnUmt5, gen_rad_subframe_expand),
ROW_DEV_NOTUNE("seg_groupnorm_bf16", "seg_groupnorm", "norm",
    "one group over the whole segment: a clip-wide GroupNorm whose statistics leave the masked rows out",
    "any n; one block a segment for the statistics, the apply grid-strided over rows",
    "bf16 x / w / b / y, i32 cu_seqlens and mask, f64 statistics, one rounding",
    GEN_PRIO_ONLY, cAttnUmt5, gen_rad_seg_groupnorm, gen_rad_seg_groupnorm_scratch),
ROW_DEV_NOTUNE("seg_softmax_pool_bf16", "seg_softmax_pool", "elem",
    "a segment's rows summed with the softmax of their scores as weights: one row a cu_seqlens segment",
    "any n; a thread an output column, one workgroup row a segment, the softmax formed in f32 by every thread",
    "bf16 scores, rows and out, f32 weights and sum, one rounding",
    GEN_PRIO_ONLY, cAttnUmt5, gen_rad_seg_softmax_pool),
ROW_DEV_NOTUNE("qk_norm_rope_bf16", "qk_norm_rope", "attn",
    "per-head RMS norm of q and k (and optionally v, unit gain) with rotary on q and k, in place",
    "head_dim up to 1024, a multiple of 32 for neox (rotary_dim / 2 a multiple of 32) and gptj; blocks at any even head_dim and section size (sections of 16 or a multiple of 32 pairs, each on a 32-channel slice, in registers; others a lane a pair); one workgroup a token and a wave a head, sin/cos computed once for all its heads",
    "bf16 qkv, bf16 or f32 gains, i32 positions, f32 arithmetic, the norm rounded before the rotation",
    GEN_PRIO_ONLY, cQkNormRope, gen_rad_qk_norm_rope),
ROW_DEV_NOTUNE("relu_bf16", "relu", "elem",
    "max(x, 0)",
    D_5,
    "bf16 in and out",
    GEN_PRIO_ONLY, cAttnUmt5, gen_rad_relu, nullptr, nullptr, nullptr, gen_shape_unary),
ROW_DEV_NOTUNE("silu_bf16", "silu", "elem",
    "x * sigmoid(x), the sigmoid rounded nowhere: libref's act_silu",
    D_5,
    "bf16 in and out, fp32 arithmetic",
    GEN_PRIO_ONLY, cAttnUmt5, gen_rad_silu, nullptr, nullptr, nullptr, gen_shape_unary),
ROW_DEV_NOTUNE("silu_f32", "silu", "elem",
    "x * sigmoid(x) over f32 rows, flat over the extent",
    D_5,
    "f32 in, f32 out or bf16 rounded once",
    GEN_PRIO_ONLY, cF32Row, gen_rad_silu, nullptr, nullptr, nullptr, gen_shape_unary),
ROW_DEV_NOTUNE("gelu_bf16", "gelu", "elem",
    "0.5 x (1 + erf(x / sqrt 2)), the exact form: libref's act_gelu",
    D_5,
    "bf16 in and out, fp32 arithmetic",
    GEN_PRIO_ONLY, cAttnUmt5, gen_rad_gelu, nullptr, nullptr, nullptr, gen_shape_unary),
ROW_DEV_NOTUNE("clamp_bf16", "clamp", "elem",
    "x clamped to two one-element weights: a clipped linear's range",
    "any n; bf16 or f32 bounds",
    "bf16 in and out",
    GEN_PRIO_ONLY, cAttnUmt5, gen_rad_clamp),
ROW_DEV_NOTUNE("conv2d_bf16", "conv2d", "elem",
    "segment-wise 2-D convolution over (time, width), channels innermost, optional row mask, bias and gelu, either kernel layout",
    "any geometry and any groups that divide cin and cout, depthwise included; a workgroup an output time row, a thread an output element; sized for an audio subsampler (a few thousand frames, kernels of 3)",
    "bf16 x / w / y, i32 cu_seqlens and mask, f32 accumulate",
    GEN_PRIO_ONLY, cAttnUmt5, gen_rad_conv2d),
ROW_DEV_NOTUNE("conv2d_unfold_bf16", "conv2d_unfold", "elem",
    "a convolution's receptive fields as rows, for a GEMM against its weight",
    "any geometry; a workgroup an output time row, a thread an unfolded element",
    "bf16 x / y, i32 cu_seqlens and mask",
    GEN_PRIO_ONLY, cAttnUmt5, gen_rad_conv2d_unfold, nullptr, nullptr, nullptr),
ROW_DEV_NOTUNE("conv1d_dw_bf16", "conv1d_dw", "elem",
    "segment-wise depthwise convolution over time, causal or symmetric, with optional dilation",
    "any channels, taps and dilation; a thread a (row, channel); the window clipped to its segment",
    "bf16 x / w / y, i32 cu_seqlens, f32 accumulate",
    GEN_PRIO_ONLY, cAttnUmt5, gen_rad_conv1d_dw),
ROW_DEV_NOTUNE("conv1d_dw_f32", "conv1d_dw", "elem",
    "segment-wise causal depthwise convolution over f32 rows with optional dilation",
    "any channels, taps and dilation; a thread a (row, channel)",
    "f32 x / w / y, i32 cu_seqlens, f32 accumulate",
    GEN_PRIO_ONLY, cF32Row, gen_rad_conv1d_dw),
ROW_DEV_NOTUNE("rel_sinusoid_bf16", "rel_sinusoid", "elem",
    "the sinusoidal relative-position table",
    "any rows and even width; a workgroup a row",
    "bf16 out, f32 libm sin / cos / exp",
    GEN_PRIO_ONLY, cAttnUmt5, gen_rad_rel_sinusoid),
ROW_DEV_NOTUNE("seg_sinusoid_bf16", "seg_sinusoid", "elem",
    "sinusoidal absolute positions restarting every `period` rows of a segment (Whisper-style chunk positions)",
    "any rows and even width; a workgroup a row, its segment by a scan over cu_seqlens",
    "bf16 out, i32 cu_seqlens, f32 libm sin / cos / exp",
    GEN_PRIO_ONLY, cAttnUmt5, gen_rad_seg_sinusoid, nullptr, nullptr, nullptr),
ROW_DEV_NOTUNE("attn_local_rel_bf16", "attn_local_rel", "attn",
    "local attention with a relative-position term and a softcap (Gemma 4's audio)",
    "any head_dim and heads, left <= 63, right 0; a workgroup a (row, head), each logit a workgroup sum",
    "bf16 q / k / v / relk / out, bf16 or f32 per-dim scale, f32 softmax",
    GEN_PRIO_ONLY, cAttnLocalRel, gen_rad_attn_local_rel),
/* Before pool_rows_bf16: where both match (k >= 1024) the row declared first is chosen. */
ROW_DEV_NOTUNE("pool_rows_wide_bf16", "pool_rows", "elem",
    "mean over few long windows (DAT's global pool)",
    "k >= 1024: 32 columns a block, 32 lanes of rows a column, an LDS tree over the lanes",
    "bf16 in and out, f32 sum (tree order: within rounding of libref's), two roundings",
    GEN_PRIO_ONLY, cPoolWide, gen_rad_pool_rows_wide),
ROW_DEV_NOTUNE("pool_rows_bf16", "pool_rows", "elem",
    "mean of every k consecutive rows, then a multiplier: a vision pooler over windows its processor laid out consecutively",
    "any n and k; a workgroup an output row, a thread a column",
    "bf16 in, bf16 or f32 out (dtype), f32 sum, two roundings",
    GEN_PRIO_ONLY, cPoolRows, gen_rad_pool_rows),
ROW_DEV_NOTUNE("pool_cols_bf16", "pool_cols", "elem",
    "mean of every k consecutive columns within a row, then a multiplier: an encoder posterior's adaptive-average pooling over the feature axis",
    "any n and k with n % k == 0; a thread an output column",
    "bf16 in and out, f32 sum, two roundings",
    GEN_PRIO_ONLY, cAttnUmt5, gen_rad_pool_cols),
ROW_DEV_NOTUNE("point_fourier_f32", "point_fourier", "elem",
    "a point's Fourier features: x, then its sines and cosines at octaves (a shape decoder's query embedding)",
    "any n and freqs up to 30; a thread an output column",
    "f32 in and out, the device's sinf and cosf",
    GEN_PRIO_ONLY, cF32Row, gen_rad_point_fourier),
ROW_DEV_NOTUNE("grid_embed_pad_bf16", "grid_embed_pad", "elem",
    "the position grid resampled half-pixel bilinear with zero-padded off-table taps and added in (Muse's)",
    D_3,
    D_1,
    GEN_PRIO_ONLY, cGridEmbed, gen_rad_grid_embed_pad, nullptr, nullptr, nullptr, gen_shape_grid_embed_pad),
ROW_DEV_NOTUNE("window_order_i32", "window_order", "elem",
    "the window-attention permutation of one pass from its coordinate planes: idx, its inverse, the swapped one-offset rope positions and the cumulative window boundaries",
    "M in [1, P); one workgroup the pass",
    "i32 coord [4, P] and cu [S+1]; i32 idx, inv, pos [2, P] and cuw [P+1]",
    GEN_PRIO_ONLY, cWindowOrder, gen_rad_window_order, nullptr, nullptr, nullptr, gen_shape_window_order),
ROW_DEV_NOTUNE("kda_update_k128_v128_bf16", "kda_update", "gdn",
    "per-channel KDA recurrence and candidate rollback",
    "heads 1..65535, K=V=128, prefill and verify",
    "bf16 activations, f32 gates; the state cache f32 or f16 (state_fp16)",
    GEN_PRIO_ONLY, cKdaUpdate, gen_rad_kda_update, nullptr, nullptr, nullptr, gen_shape_kda_update),
ROW_DEV_NOTUNE("mhc_pre_bf16", "mhc_pre", "norm",
    "manifold residual gates and Sinkhorn mixing",
    "M 1..65535, n 1..16384, hc 2..8, iterations 1..256",
    "bf16 activation, f32 weights and coefficients",
    GEN_PRIO_ONLY, cMhcPre, gen_rad_mhc_pre, nullptr, nullptr, nullptr, gen_shape_mhc_pre),
ROW_DEV_NOTUNE("mhc_pre_rmsnorm_had_quant_i8g", "mhc_pre_rmsnorm_had_quant_i8g", "norm",
    "fused mhc_pre + rmsnorm_had_quant_i8g (LDS collapse, RMSNorm, FWHT128, int8)",
    "M 1..65535, n 4096, hc 4, group 128 or 256, iterations 1..256",
    "bf16 activation, f32 weights/coefficients/scales, i8 rotated codes",
    GEN_PRIO_ONLY, cMhcPreNq, gen_rad_mhc_pre_rmsnorm_had_quant_i8g, nullptr, nullptr, nullptr, gen_shape_mhc_pre_rmsnorm_had_quant_i8g),
ROW_DEV_NOTUNE("mhc_pre_partial_bf16", "mhc_pre_partial", "norm",
    "mHC projection partials of a chunk range",
    "n 4096, hc 4, chunk 2048 (GLM)",
    "bf16 activation, f32 weights and partials",
    GEN_PRIO_ONLY, cMhcPrePartial, gen_rad_mhc_pre_partial, nullptr, nullptr, nullptr, gen_shape_mhc_pre_partial),
ROW_DEV_NOTUNE("mhc_pre_finish_bf16", "mhc_pre_finish", "norm",
    "mHC gates and Sinkhorn mixing from gathered partials",
    "n 4096, hc 4, chunk 2048 (GLM), iterations 1..256",
    "bf16 activation, f32 partials and coefficients",
    GEN_PRIO_ONLY, cMhcPreFinish, gen_rad_mhc_pre_finish, nullptr, nullptr, nullptr, gen_shape_mhc_pre_finish),
ROW_DEV_NOTUNE("mhc_post_bf16", "mhc_post", "norm",
    "source-to-destination manifold residual update",
    "M 1..65535, n 1..16384, hc 2..8",
    "bf16 activation, f32 coefficients",
    GEN_PRIO_ONLY, cMhcPlain, gen_rad_mhc_post, nullptr, nullptr, nullptr, gen_shape_mhc_post),
ROW_DEV_NOTUNE("mhc_contract_bf16", "mhc_contract", "norm",
    "mean over manifold residual streams",
    "M 1..65535, n 1..16384, hc 2..8",
    "bf16",
    GEN_PRIO_ONLY, cMhcPlain, gen_rad_mhc_contract, nullptr, nullptr, nullptr, gen_shape_mhc_contract),
ROW_DEV_NOTUNE("mhc_head_bf16", "mhc_head", "norm",
    "learned mHC contraction over manifold residual streams",
    "M 1..65535, n 1..16384, hc 2..8",
    "bf16 activation, f32 weights",
    GEN_PRIO_ONLY, cMhcPlain, gen_rad_mhc_head, nullptr, nullptr, nullptr, gen_shape_mhc_head),
ROW_DEV_NOTUNE("kv_resolve_i32", "kv_resolve", "attn",
    "turn selected KV block ids into ring slots, evict by CLOCK and copy misses in from the host",
    "any block count, ring depth and block byte extent; the mirror and the ring are read by byte pitch, so every cache layout is the same launch",
    "i32 selection and residency maps, u8 host mirror, the group's KV cache; the selection and both maps are rewritten in place. A call that needs more distinct blocks than slots latches ctl[3] and leaves those entries naming blocks, never a fabricated slot",
    GEN_PRIO_ONLY, cKvResolve, gen_rad_kv_resolve, gen_rad_kv_resolve_scratch, nullptr, nullptr, gen_shape_kv_resolve),
ROW_DEV_NOTUNE("gelu_mul_quant_i8", "gelu_mul_quant_i8", "quant",
    "gelu(gate) * up, the tanh form, and quant_act_i8's quantiser in one pass over the row",
    "n a multiple of 16 and n*2 bytes within LDS; one workgroup per row",
    "bf16 gate_up in, int8 out in the w4a8 GEMM's fragment order with an f32 per-row scale, optional bf16 out; the codes taken over the bf16-rounded product",
    GEN_PRIO_ONLY, cRmsNormQuantI8, gen_rad_gelu_mul_quant_i8),
ROW_DEV_NOTUNE("gelu_mul_quant_i8g", "gelu_mul_quant_i8g", "quant",
    "gelu(gate) * up, the tanh form, and quant_act_i8g's quantiser in one pass over the row",
    "n a multiple of 128 and n*2 bytes within LDS; one workgroup per row",
    "bf16 gate_up in, int8 out row-major with an f32 scale per (row, 128 columns), optional bf16 out; the codes taken over the bf16-rounded product",
    GEN_PRIO_ONLY, cRmsNormQuantI8g, gen_rad_gelu_mul_quant_i8g),
ROW_DEV("rmsnorm_quant_i8", "rmsnorm_quant_i8", "quant",
    "RMS norm and quant_act_i8's quantiser in one pass over the row; optionally the residual junction in front of it -- a post-norm on x, the add into the residual and a scalar on the sum",
    "n a multiple of 16 and n*2 bytes within LDS; one workgroup per row at rmsnorm_bf16's width; the gains f32 or bf16, read off the operand; w_post and scalar need the residual",
    "bf16 in, int8 out in the w4a8 GEMM's fragment order with an f32 per-row scale, optional bf16 out; every stored intermediate rounded to bf16 as the unfused chain stores it",
    GEN_PRIO_ONLY, cRmsNormQuantI8, ROW(tRmsQ8), nullptr, nullptr, nullptr, gen_rad_rmsnorm_quant_i8),
ROW_DEV("rmsnorm_quant_i8g", "rmsnorm_quant_i8g", "quant",
    "RMS norm and quant_act_i8g's quantiser in one pass over the row; optionally the residual junction in front of it -- a post-norm on x, the add into the residual and a scalar on the sum",
    "n a multiple of 128 and n*2 bytes within LDS; one workgroup per row at rmsnorm_bf16's width; the gains f32 or bf16, read off the operand; w_post and scalar need the residual; out_bf16 may be x's own buffer",
    "bf16 in, int8 out row-major with an f32 scale per (row, 128 columns), optional bf16 out; every stored intermediate rounded to bf16 as the unfused chain stores it",
    GEN_PRIO_ONLY, cRmsNormQuantI8g, ROW(tRmsQ8), nullptr, nullptr, nullptr, gen_rad_rmsnorm_quant_i8g),
ROW_DEV_NOTUNE("pair_argmax_f32", "pair_argmax", "select",
    "the top-1 of a row of (id, value) pairs, ties to the lower id, negative ids skipped",
    "any M and n; one wave a row; the outputs one element a row at their own pitch",
    "f32 pairs (int32 id bits, f32 value), i32 idx, f32 val",
    GEN_PRIO_ONLY, cPairArgmax, gen_rad_pair_argmax_f32, nullptr, nullptr, nullptr, gen_shape_pair_argmax),
ROW_DEV_NOTUNE("attn_na3d_h64", "attn_na3d", "attn",
    "3-D neighborhood attention: a thread a (query, head), the window's keys streamed through the caches, libref's two passes",
    "head_dim 64, any window, row pitches honoured",
    "bf16 or f32 q / k / v / out, fp32 accumulate",
    GEN_PRIO_ONLY, cAttnNa3d, gen_rad_attn_na3d),
ROW_DEV_NOTUNE("attn_na3d_h128", "attn_na3d", "attn",
    "3-D neighborhood attention at head_dim 128: two threads per (query, head), tiled online softmax over the window",
    "head_dim 128, any window, row pitches honoured",
    "bf16 or f32 q / k / v / out, fp32 accumulate",
    GEN_PRIO_ONLY, cAttnNa3d128, gen_rad_attn_na3d),
ROW_DEV_NOTUNE("attn_block_select_f32", "attn_block_select", "attn",
    "FlashVSR's block selection: a workgroup a (query block, head) for the probabilities, then a radix select and the mask a workgroup a head",
    "head_dim <= 256, row pitches honoured",
    "f32 pooled blocks and probabilities, u8 mask",
    GEN_PRIO_ONLY, cBlockSelect, gen_rad_attn_block_select),
ROW_DEV_NOTUNE("attn_block_sparse_h128_bf16", "attn_block_sparse", "attn",
    "block-sparse flash attention: a workgroup a (64 query rows, head), the kept keys staged through LDS 32 at a time",
    "head_dim 128, block a multiple of 64 with a mask, row pitches a multiple of 8",
    "bf16 q / k / v / out, fp32 accumulate",
    GEN_PRIO_ONLY, cBlockSparse, gen_rad_attn_block_sparse),
ROW_DEV_NOTUNE("rope_split", "rope_split", "elem",
    "LTX-2's rotary: a workgroup a (head, 64 rows), the head's ladder in LDS, sincosf a pair",
    "any M, row pitches honoured; head_dim / 2 dividing 256; up to four axes",
    "bf16 or f32 x, f32 or i32 positions",
    GEN_PRIO_ONLY, cAudioAny, gen_rad_rope_split),
ROW_DEV_NOTUNE("head_gate", "head_gate", "elem",
    "each head times 2 sigmoid of its logit: a thread a value",
    "any M, row pitches honoured",
    "bf16 logits, bf16 or f32 x",
    GEN_PRIO_ONLY, cAudioAny, gen_rad_head_gate),
ROW_DEV_NOTUNE("ltx_guide", "ltx_guide", "elem",
    "LTX-2's guided step: f64 deviation sums in up to 1024 parts, then the step in place",
    "any M and n, row pitches honoured",
    "f32 latent, bf16 or f32 velocities",
    GEN_PRIO_ONLY, cAudioAny, gen_rad_ltx_guide),
ROW_DEV_NOTUNE("pixel_norm", "pixel_norm", "norm",
    "an RMS norm as bf16 tensors compute it: a wave a row, its sum of squares a wave reduction",
    "any M and n, row pitches honoured",
    "bf16 or f32 x and y",
    GEN_PRIO_ONLY, cAudioAny, gen_rad_pixel_norm),
ROW_DEV_NOTUNE("d2s3d", "d2s3d", "elem",
    "depth to space over voxel rows: a thread a value, the volume off the device",
    "any C and factors, row pitches honoured",
    "bf16 or f32 x and y, i32 geom",
    GEN_PRIO_ONLY, cAudioAny, gen_rad_d2s3d),
ROW_DEV_NOTUNE("s2d3d", "s2d3d", "elem",
    "space to depth over voxel rows, copy or group mean, optionally added: a thread a value",
    "any C and factors, row pitches honoured",
    "bf16 or f32 x and y, i32 geom",
    GEN_PRIO_ONLY, cAudioAny, gen_rad_s2d3d),
ROW_DEV_NOTUNE("pix_patch", "pix_patch", "elem",
    "an image to patch rows: a thread a value",
    "dense 2-D operands, row pitches honoured",
    "bf16 or f32 x and y",
    GEN_PRIO_ONLY, cAudioAny, gen_rad_pix_patch),
{ "vol_index", "vol_index", "elem",
  "a volume's voxel coordinates: a thread a voxel", "i32, a dense [3, n]", "i32",
  RAD_DOMAIN_DEVICE, GEN_PRIO_ONLY,
  nullptr, 0, NOTUNE,
  nullptr, nullptr, gen_rad_vol_index },
{ "tile_grid", "tile_grid", "elem",
  "a tiled decode's boxes off a device volume: a thread a row", "contiguous i32", "i32",
  RAD_DOMAIN_DEVICE, GEN_PRIO_ONLY,
  nullptr, 0, NOTUNE,
  nullptr, nullptr, gen_rad_tile_grid },
ROW_DEV_NOTUNE("tile_crop", "tile_crop", "elem",
    "a tile's voxels out of a volume: a thread a value, the box read on the device",
    "row pitches honoured",
    "bf16 or f32 x and y, i32 geom and box",
    GEN_PRIO_ONLY, cAudioAny, gen_rad_tile_crop),
ROW_DEV_NOTUNE("tile_stitch", "tile_stitch", "elem",
    "decoded tiles blended to RGB bytes: a thread a byte, up to four tiles read",
    "dense 2-D operands, row pitches honoured",
    "bf16 or f32 x, u8 y, i32 geom and first",
    GEN_PRIO_ONLY, cAudioAny, gen_rad_tile_stitch),
ROW_DEV_NOTUNE("stft_logmel", "stft_logmel", "elem",
    "a causal log-mel spectrogram: a workgroup a (frame, channel), the frame in LDS",
    "nfft up to 4096, row pitches honoured",
    "bf16 or f32 operands",
    GEN_PRIO_ONLY, cAudioAny, gen_rad_stft_logmel),
ROW_DEV_NOTUNE("bwe_up", "bwe_up", "elem",
    "a sinc-resampled waveform plus a residual, clamped: a thread a value, the taps by value",
    "ratio up to 9, row pitches honoured",
    "bf16 or f32 operands",
    GEN_PRIO_ONLY, cAudioAny, gen_rad_bwe_up),

ROW_DEV_NOTUNE("situ_mul_bf16", "situ_mul", "elem",
    "SiTU gated product over a fused [M, 2n] gate_up, Inkling 2's expert activation",
    "any n; the gate is the first half; a cap of 0 is no softcap",
    "bf16 in and out, fp32 arithmetic",
    GEN_PRIO_ONLY, cAttnUmt5, gen_rad_situ_mul, nullptr, nullptr, nullptr, gen_shape_silu_mul),
ROW_DEV_NOTUNE("raon_mhc_route_bf16", "raon_mhc_route", "norm",
    "the selector: the RMS-scaled GEMM over the wide row, the gates and the Helmert chart point",
    "any M, any n, streams 2..8",
    "bf16 stream and selector, f32 scale and base, f32 gates and chart",
    GEN_PRIO_ONLY, cRaonMhc, gen_rad_raon_mhc_route, nullptr, nullptr, nullptr,
    gen_shape_raon_mhc_route),
ROW_DEV_NOTUNE("raon_mhc_agg_bf16", "raon_mhc_agg", "norm",
    "the block input: the h_pre-weighted sum of the streams, one rounding at the store",
    "any M, any n, streams 2..8",
    "bf16 stream and output, f32 gates",
    GEN_PRIO_ONLY, cRaonMhc, gen_rad_raon_mhc_agg, nullptr, nullptr, nullptr,
    gen_shape_raon_mhc_agg),
ROW_DEV_NOTUNE("raon_mhc_mix_bf16", "raon_mhc_mix", "norm",
    "the write-back: chart mixing plus the branch into every stream, one rounding at the store",
    "any M, any n, streams 2..8",
    "bf16 stream, branch and output, f32 coefficients",
    GEN_PRIO_ONLY, cRaonMhc, gen_rad_raon_mhc_mix, nullptr, nullptr, nullptr,
    gen_shape_raon_mhc_mix),
ROW_DEV_NOTUNE("rda_v_scale_bf16", "rda_v_scale", "rda",
    "the erase/write fold: v times the write-over-erase sigmoid ratio, per (row, head)",
    "any M, heads 1..65535, head_v 1..65535",
    "bf16 v and output, f32 beta and delta",
    GEN_PRIO_ONLY, cRdaVScale, gen_rad_rda_v_scale, nullptr, nullptr, nullptr,
    gen_shape_rda_v_scale),
ROW_DEV_NOTUNE("lili_cand_bf16", "lili_cand", "draft",
    "LiLiCorr candidates: the ranks' logprob rows merged, five rank features through layernorm, the up projection and silu, and the lattice rows' additive part",
    "k <= 64, world <= 16; one workgroup a draft position",
    "f32 stats, layernorm and up projection; bf16 activations, slot and rank tables; i32 cand",
    GEN_PRIO_ONLY, cLiliCand, gen_rad_lili_cand, nullptr, nullptr, nullptr, gen_shape_lili_cand),
ROW_DEV_NOTUNE("attn_res_mix_bf16", "attn_res_mix", "norm",
    "block attention residuals over bf16 states, cur and addend, f32 query and gain",
    "any M and n; one workgroup a row; depth at most 16, queries at most 4",
    "bf16 states, cur, addend and y; f32 query and w",
    GEN_PRIO_ONLY, cAttnResMix, gen_rad_attn_res_mix, nullptr, nullptr, nullptr, gen_shape_attn_res_mix),
ROW_DEV_NOTUNE("lili_attn_bf16", "lili_attn", "draft",
    "LiLiCorr lattice attention with learned slot biases, no mask",
    "steps * k <= 64, head_dim <= 128; one workgroup a (sequence, head)",
    "bf16 qkv and out, f32 biases",
    GEN_PRIO_ONLY, cLiliAttn, gen_rad_lili_attn, nullptr, nullptr, nullptr, gen_shape_lili_attn),
ROW_DEV_NOTUNE("lili_factor_bf16", "lili_factor", "draft",
    "LiLiCorr factor input [h | a | h * a]",
    "any M and n; one workgroup a row",
    "bf16",
    GEN_PRIO_ONLY, cAttnUmt5, gen_rad_lili_factor, nullptr, nullptr, nullptr, gen_shape_lili_factor),
ROW_DEV_NOTUNE("lili_walk_bf16", "lili_walk", "draft",
    "LiLiCorr normalised edge scores and their greedy walk",
    "k <= 64, steps * k * k <= 512; one workgroup a sequence",
    "bf16 edges and anchor, i32 cand and tokens, f32 scores",
    GEN_PRIO_ONLY, cLiliWalk, gen_rad_lili_walk, nullptr, nullptr, nullptr, gen_shape_lili_walk),
ROW_DEV_NOTUNE("expert_scale_bf16", "expert_scale", "moe",
    "routing weight times its expert's scale, in place: one thread an element",
    "any M, top_k <= 64, row pitches honoured",
    "i32 ids, bf16 table and weights",
    GEN_PRIO_ONLY, cExpertScale, gen_rad_expert_scale_bf16),
ROW_DEV_NOTUNE("gemm_f32_nt_bias", "gemm_nt_bias", "gemm",
    "biased f32 GEMM C = res + act(A @ W^T + bias): a register-blocked FMA tile of 128 rows by 128, 96, 64 or 32 columns over LDS-staged 16-deep K slabs, the activation and residual in the store",
    "any M, N and K; A and C at their own row pitches; `res` may be the output itself",
    "f32 A / W, f32 or bf16 bias, f32 accumulate, C f32 or bf16 with res in C's dtype (each epilogue step rounded to C's dtype)",
    GEN_PRIO_ONLY, cGemmBiasF32, gen_rad_gemm_f32_nt_bias, nullptr, nullptr, nullptr, gen_shape_gemm_nt_bias),
ROW_DEV_NOTUNE("gemm_bf16_nt_bias", "gemm_nt_bias", "gemm",
    "biased bf16 GEMM C = res + act(A @ W^T + bias) for the K the chip libraries refuse: a 64x64 tile of 4x4 outputs a thread over LDS-staged 16-deep K slabs of f32",
    "any M, N and K; A, C and res at their own row pitches; `res` may be the output itself",
    "bf16 A / W / C / res, bf16 or f32 bias, f32 accumulate over ascending k (libref's sum), three RNE roundings in the store",
    GEN_PRIO_ONLY, cGemmBiasBf16, gen_rad_gemm_bf16_nt_bias, nullptr, nullptr, nullptr, gen_shape_gemm_nt_bias),
ROW_DEV_NOTUNE("gemm_f32_nt", "gemm_nt", "gemm",
    "unbiased f32 GEMM on the shared FMA tile",
    "pitched A and Y, contiguous W",
    "f32",
    GEN_PRIO_ONLY, cF32Row, gen_rad_gemm_f32_nt, nullptr, nullptr, nullptr, gen_shape_gemm_nt),
ROW_DEV_NOTUNE("gdn_conv_prep_w4_h128_bf16", "gdn_conv_prep", "gdn",
    "gdn prefill preamble: causal conv + qkv split + qk l2norm + gating + per-chunk cumsum",
    "conv width 4, head_k/head_v 128, chunk 64, varlen, conv state read and rewritten in place",
    "bf16 x / conv state / q,k,v out, bf16 or f32 weights, fp32 a,b and gate/beta out",
    GEN_PRIO_ONLY, cGdnConvPrep, gen_rad_gdn_conv_prep),
ROW_DEV_NOTUNE("gdn_conv_update_w4_h128_bf16", "gdn_conv_update", "gdn",
    "gdn decode conv: rolling speculative window over the conv state cache, writes q/k/v",
    "conv width 4, head_k/head_v 128, state cache width-1 + num_spec, read at accepted offset",
    "bf16 x / conv state / q,k,v out, bf16 or f32 weights",
    GEN_PRIO_ONLY, cGdnConvUpdate, gen_rad_gdn_conv_update),
ROW_DEV_NOTUNE("flow_unipc_step_f32", "flow_unipc_step", "elem",
    "flow-prediction UniPC BH2 corrector and predictor",
    "any M, row pitches honoured",
    "f32 state, history and coefficients, f32 or bf16 velocity",
    GEN_PRIO_ONLY, cF32Row, gen_rad_flow_unipc_step),
ROW_DEV_NOTUNE("wan_rope_f32", "wan_rope", "elem",
    "Wan rotary on queries and keys",
    "128-wide heads, pitched rows",
    "f32 Q/K and coefficients",
    GEN_PRIO_ONLY, cF32Row, gen_rad_wan_rope),
ROW_DEV_NOTUNE("wan_rope_bf16", "wan_rope", "elem",
    "Wan rotary on queries and keys",
    "128-wide heads, pitched rows",
    "bf16 Q/K, f32 coefficients",
    GEN_PRIO_ONLY, cAttnUmt5, gen_rad_wan_rope),
ROW_DEV_NOTUNE("wan_rope_table_f32", "wan_rope_table", "elem",
    "Wan rotary coefficients",
    "[3] grid geometry and [M, 128] coefficients",
    "i32 and f32",
    GEN_PRIO_ONLY, cF32Row, gen_rad_wan_rope_table),
ROW_DEV_NOTUNE("wan_gated_add", "wan_gated_add", "elem",
    "Wan FP32 residual update",
    "pitched rows, n <= 4096",
    "f32 state and bf16 update",
    GEN_PRIO_ONLY, cF32Row, gen_rad_wan_gated_add),
{ "wan_mod_norm", "wan_mod_norm", "norm",
  "Wan's timestep-modulated layer normalization", "pitched rows, n <= 4096", "f32 input",
  RAD_DOMAIN_DEVICE, GEN_PRIO_ONLY, nullptr, 0, NOTUNE,
  nullptr, nullptr, gen_rad_wan_mod_norm },
{ "wan_unpatch", "wan_unpatch", "elem",
  "Wan patch velocity to voxel velocity", "1 x 2 x 2 patches, pitched rows", "bf16 or f32 to f32",
  RAD_DOMAIN_DEVICE, GEN_PRIO_ONLY, nullptr, 0, NOTUNE,
  nullptr, nullptr, gen_rad_wan_unpatch },
ROW_DEV_NOTUNE("wan_vae_expand_bf16", "wan_vae_expand", "elem",
    "Wan VAE temporal shuffle and shortcut upsample",
    "x1 or x2 factors, pitched rows",
    "bf16",
    GEN_PRIO_ONLY, cAttnUmt5, gen_rad_wan_vae_expand),
ROW_DEV_NOTUNE("wan_vae_history_bf16", "wan_vae_history", "elem",
    "Wan VAE causal history and temporal taps",
    "positive chunk/frame size, pitched rows",
    "bf16",
    GEN_PRIO_ONLY, cAttnUmt5, gen_rad_wan_vae_history),
{ "wan_vae_frame_cu", "wan_vae_frame_cu", "elem",
  "Wan VAE per-frame attention offsets.", "bounded frame count", "i32",
  RAD_DOMAIN_DEVICE, GEN_PRIO_ONLY, nullptr, 0, NOTUNE,
  nullptr, nullptr, gen_rad_wan_vae_frame_cu },
ROW_DEV_NOTUNE("rms_mod_bf16", "rms_mod", "norm",
    "gated residual and modulated RMS norm in one pass: a workgroup a row",
    "n % 8 == 0, n <= 8192; s a column slice at its own pitch",
    "bf16 rows, gain and table, fp32 sum of squares",
    GEN_PRIO_ONLY, cRmsMod, gen_rad_rms_mod),
ROW_DEV_NOTUNE("rms_mod_quant_fp8_bf16", "rms_mod_quant_fp8", "norm",
    "gated residual, modulated RMS norm and quant_act_fp8 in one pass: a workgroup a row",
    "n % 128 == 0, n <= 8192, group 128; s a column slice at its own pitch",
    "bf16 rows, gain and table, E4M3 codes and f32 scales",
    GEN_PRIO_ONLY, cRmsModQ, gen_rad_rms_mod_quant_fp8),
ROW_DEV_NOTUNE("rms_mod_quant_i8_bf16", "rms_mod_quant_i8", "norm",
    "gated residual, modulated RMS norm and quant_act_i8g in one pass: a workgroup a row",
    "n % 128 == 0, n <= 8192, group 128; s a column slice at its own pitch",
    "bf16 rows, gain and table, int8 codes and f32 scales",
    GEN_PRIO_ONLY, cRmsModQ, gen_rad_rms_mod_quant_i8),
ROW_DEV_NOTUNE("rms_mod_had_quant_i8g_bf16", "rms_mod_had_quant_i8g", "norm",
    "gated residual, modulated RMS norm and had_quant_act_i8g in one pass: a workgroup a row",
    "n a multiple of the group up to 8192, group 128 or 256; s a column slice at its own pitch",
    "bf16 rows, gain and table, rotated int8 codes and f32 scales",
    GEN_PRIO_ONLY, cRmsModHq, gen_rad_rms_mod_had_quant_i8g),
ROW_DEV_NOTUNE("flow_x0_step_f32", "flow_x0_step", "elem",
    "a sampler step toward the clean estimate",
    "any M, row pitches honoured",
    "f32 state, f32 or bf16 velocity",
    GEN_PRIO_ONLY, cF32Row, gen_rad_flow_x0_step),
ROW_DEV_NOTUNE("flow_res_multistep_f32", "flow_res_multistep", "elem",
    "a second-order sampler step on the clean estimate",
    "any M, row pitches honoured",
    "f32 state and estimate history, f32 or bf16 velocity",
    GEN_PRIO_ONLY, cF32Row, gen_rad_flow_res_multistep),
ROW_DEV_NOTUNE("patch_unfold_f32", "patch_unfold", "elem",
    "patch rows to denormalised voxel rows, the geometry read on the device",
    "C <= 64, row pitches honoured",
    "f32",
    GEN_PRIO_ONLY, cPatchUnfold, gen_rad_patch_unfold),
ROW_DEV_NOTUNE("vtile_gather", "vtile_gather", "elem",
    "a video decoder's tiles out of the latent, the tile layout from the device geometry: a workgroup a tile row",
    "row pitches honoured",
    "bf16 or f32 rows and registers",
    GEN_PRIO_ONLY, cAudioAny, gen_rad_vtile_gather),
{ "vtile_stitch", "vtile_stitch", "elem",
  "decoded tiles blended into frames and the chunk overlap: a thread a (pixel, colour) over the "
  "chunk's frames",
  "row pitches honoured", "bf16 or f32 tiles and overlap, u8 out",
  RAD_DOMAIN_DEVICE, GEN_PRIO_ONLY,
  nullptr, 0, NOTUNE,
  nullptr, nullptr, gen_rad_vtile_stitch },
{ "vtile_plan", "vtile_plan", "elem",
  "the tiled encoder's per-tile geometry table: a thread a (tile, entry)",
  "any M; the split reads geom on the device", "i32 table, i32 geom",
  RAD_DOMAIN_DEVICE, GEN_PRIO_ONLY,
  nullptr, 0, NOTUNE,
  nullptr, nullptr, gen_rad_vtile_plan },
{ "vtile_crop", "vtile_crop", "elem",
  "a frame's pixel plane cut into the encode tiles: a thread a tile pixel row",
  "row pitches honoured", "f32 or bf16 plane and tiles",
  RAD_DOMAIN_DEVICE, GEN_PRIO_ONLY,
  nullptr, 0, NOTUNE,
  nullptr, nullptr, gen_rad_vtile_crop },
{ "vtile_join", "vtile_join", "elem",
  "the encode tiles' moments blended into the latent canvas: a thread a canvas row",
  "row pitches honoured", "f32 or bf16 moments and canvas",
  RAD_DOMAIN_DEVICE, GEN_PRIO_ONLY,
  nullptr, 0, NOTUNE,
  nullptr, nullptr, gen_rad_vtile_join },
{ "grid_pos3", "grid_pos3", "elem",
  "a video decoder's rotary positions over its tiles", "a [3, M] view at its own pitch", "f32",
  RAD_DOMAIN_DEVICE, GEN_PRIO_ONLY,
  nullptr, 0, NOTUNE,
  nullptr, nullptr, gen_rad_grid_pos3 },
ROW_DEV_NOTUNE("sol_gather", "sol_gather", "elem",
    "a Sol block's voxel rows with its global tokens, the block from the device geometry",
    "row pitches honoured",
    "bf16 or f32 rows and registers",
    GEN_PRIO_ONLY, cAudioAny, gen_rad_sol_gather),
{ "sol_pos3", "sol_pos3", "elem",
  "a Sol block's window-local rotary positions", "a [3, M] view at its own pitch", "f32",
  RAD_DOMAIN_DEVICE, GEN_PRIO_ONLY,
  nullptr, 0, NOTUNE,
  nullptr, nullptr, gen_rad_sol_pos3 },
{ "sol_cu", "sol_cu", "elem",
  "a Sol block's single attention segment", "i32 geom and out", "i32",
  RAD_DOMAIN_DEVICE, GEN_PRIO_ONLY,
  nullptr, 0, NOTUNE,
  nullptr, nullptr, gen_rad_sol_cu },
{ "sol_stitch", "sol_stitch", "elem",
  "a Sol block's decoded rows unpatchified, first 3 frames trimmed: a thread a (pixel, colour)",
  "row pitches honoured", "bf16 or f32 rows, u8 out",
  RAD_DOMAIN_DEVICE, GEN_PRIO_ONLY,
  nullptr, 0, NOTUNE,
  nullptr, nullptr, gen_rad_sol_stitch },
ROW_DEV_NOTUNE("sol_perm", "sol_perm", "elem",
    "a Sol block's tokens into window-major order: a workgroup a row",
    "row pitches honoured", "bf16 or f32 rows",
    GEN_PRIO_ONLY, cAudioAny, gen_rad_sol_perm),
ROW_DEV_NOTUNE("sol_unperm", "sol_unperm", "elem",
    "window-major token rows back to (t, h, w) order: a workgroup a row",
    "row pitches honoured", "bf16 or f32 rows",
    GEN_PRIO_ONLY, cAudioAny, gen_rad_sol_unperm),
{ "sol_wcu", "sol_wcu", "elem",
  "a Sol block's window attention segment boundaries", "i32 geom and out", "i32",
  RAD_DOMAIN_DEVICE, GEN_PRIO_ONLY,
  nullptr, 0, NOTUNE,
  nullptr, nullptr, gen_rad_sol_wcu },
{ "sol_qkv_perm", "sol_qkv_perm", "elem",
  "a fused qkv row from per-head [q|k|v] triples to global thirds [q;k;v]: a workgroup a row",
  "row pitches honoured", "bf16 or f32 rows",
  RAD_DOMAIN_DEVICE, GEN_PRIO_ONLY,
  nullptr, 0, NOTUNE,
  nullptr, nullptr, gen_rad_sol_qkv_perm },
ROW_DEV_NOTUNE("snake_aa_f32", "snake_aa", "elem",
    "the alias-free SnakeBeta: a thread an output, its activations recomputed per output",
    "k <= 32, row pitches honoured",
    "f32 rows, filters, alpha and beta",
    GEN_PRIO_ONLY, cSnakeAa, gen_rad_snake_aa),
ROW_DEV_NOTUNE("timestep_embed_f64", "timestep_embed_f64", "elem",
    "sinusoidal timestep embedding with f64 frequencies and trigonometry",
    "any M, row pitches honoured",
    "f32 t and out",
    GEN_PRIO_ONLY, cF32Row, gen_rad_timestep_embed_f64),
ROW_DEV_NOTUNE("gelu_umt5_bf16", "gelu_umt5", "elem",
    "Wan UMT5 tanh GELU rounded at each BF16 intermediate",
    "row width and pitches aligned to eight elements",
    "bf16",
    GEN_PRIO_ONLY, cGenRows8, gen_rad_gelu_umt5),
ROW_DEV_NOTUNE("ln_mod_quant_fp8_bf16", "ln_mod_quant_fp8", "norm",
    "gate_add, ln_mod and quant_act_fp8 in one pass: a workgroup a row",
    "any M, n a multiple of 128 up to 8192, group 128",
    "bf16 in, E4M3 codes with f32 scales out",
    GEN_PRIO_ONLY, cRmsModQ, gen_rad_ln_mod_quant_fp8),
ROW_DEV_NOTUNE("ln_mod_had_quant_i8g_bf16", "ln_mod_had_quant_i8g", "norm",
    "gate_add, ln_mod and had_quant_act_i8g in one pass: a workgroup a row",
    "any M, n a multiple of the group up to 8192, group 128 or 256",
    "bf16 in, rotated int8 codes with f32 scales out",
    GEN_PRIO_ONLY, cRmsModHq, gen_rad_ln_mod_had_quant_i8g),
ROW_DEV_NOTUNE("ln_mod_bf16", "ln_mod", "norm",
    "gainless layer norm times (1 + a sequence's scale row): a workgroup a row",
    "any M, row pitches honoured",
    "bf16",
    GEN_PRIO_ONLY, cGenRows8, gen_rad_ln_mod),
ROW_DEV_NOTUNE("table_add_bf16", "table_add", "elem",
    "a shared modulation row plus each block's learned table row, every block in one launch",
    D_8,
    "bf16",
    GEN_PRIO_ONLY, cGenRows8, gen_rad_table_add),
ROW_DEV_NOTUNE("chan_stats_bf16", "chan_stats", "elem",
    "a VAE latent through its per-channel statistics (running mean and variance, or mean and std)",
    D_8,
    "bf16",
    GEN_PRIO_ONLY, cGenRows8, gen_rad_chan_stats),
ROW_DEV_NOTUNE("chan_stats_f32", "chan_stats", "elem",
    "a latent kept in f32 through its VAE's per-channel statistics",
    "any M, row pitches honoured",
    "f32 x and y, bf16 or f32 statistics, every step rounded to f32",
    GEN_PRIO_ONLY, cF32Row, gen_rad_chan_stats),
ROW_DEV_NOTUNE("mix_rows_bf16", "mix_rows", "elem",
    "a learned weighted sum of k consecutive rows (a Linear(k, 1) over a stacked axis)",
    D_8,
    "bf16",
    GEN_PRIO_ONLY, cGenRows8, gen_rad_mix_rows),
ROW_DEV_NOTUNE("gate_add_bf16", "gate_add", "elem",
    "x += tanh(gate row) * y, the reference's three roundings; with `act` none the gate as it is",
    "any M, row pitches honoured",
    "bf16",
    GEN_PRIO_ONLY, cGenRows8, gen_rad_gate_add),
ROW_DEV_NOTUNE("timestep_embed_bf16", "timestep_embed", "elem",
    "sinusoidal timestep embedding, f32 angles",
    "any M, row pitches honoured",
    "bf16",
    GEN_PRIO_ONLY, cAttnUmt5, gen_rad_timestep_embed),
ROW_DEV_NOTUNE("timestep_embed_f32", "timestep_embed", "elem",
    "sinusoidal timestep embedding into f32 rows (a timestep MLP kept in f32)",
    "any M, row pitches honoured",
    "f32 t and out, f32 angles",
    GEN_PRIO_ONLY, cF32Row, gen_rad_timestep_embed),
ROW_DEV_NOTUNE("gather_rows2_bf16", "gather_rows2", "elem",
    "rows from two sources by a signed index",
    "any M, row pitches honoured",
    "bf16",
    GEN_PRIO_ONLY, cGenRows8, gen_rad_gather_rows2),
ROW_DEV_NOTUNE("lane_gather_w32", "lane_gather", "elem",
    "each entry's rows out of its lane",
    "any M, row pitches honoured",
    "bf16",
    GEN_PRIO_ONLY, cAudioAny, gen_rad_lane_gather),
ROW_DEV_NOTUNE("lane_store_w32", "lane_store", "elem",
    "one source's rows into several lanes",
    "any M, row pitches honoured",
    "bf16",
    GEN_PRIO_ONLY, cAudioAny, gen_rad_lane_store),
ROW_DEV_NOTUNE("randn_lanes_bf16", "randn_lanes", "elem",
    "a lane's rows from its seed's Philox normal stream",
    "any M, row pitches honoured",
    "bf16",
    GEN_PRIO_ONLY, cAttnUmt5, gen_rad_randn_lanes),
ROW_DEV_NOTUNE("randn_lanes_f32", "randn_lanes", "elem",
    "a lane's rows from its seed's Philox normal stream, kept in f32 (a sampler's f32 latents)",
    "any M, row pitches honoured",
    "f32",
    GEN_PRIO_ONLY, cF32Row, gen_rad_randn_lanes),
ROW_DEV_NOTUNE("flow_euler_bf16", "flow_euler", "elem",
    "a flow-matching Euler step with guidance, preview and repaint",
    "any M, row pitches honoured",
    "bf16",
    GEN_PRIO_ONLY, cAttnUmt5, gen_rad_flow_euler),
ROW_DEV_NOTUNE("flow_sampler_bf16", "flow_sampler", "elem",
    "a flow-matching sampler step: Euler, Euler ancestral or er_sde",
    "any M, row pitches honoured; a thread an element of an entry",
    "bf16",
    GEN_PRIO_ONLY, cFlowSampler, gen_rad_flow_sampler),
ROW_DEV_NOTUNE("flow_sampler_f32", "flow_sampler", "elem",
    "a flow-matching sampler step over f32 lanes",
    "any M, row pitches honoured; a thread an element of an entry",
    "f32",
    GEN_PRIO_ONLY, cFlowSamplerF32, gen_rad_flow_sampler),
ROW_DEV_NOTUNE("kd_input_bf16", "kd_input", "elem",
    "a k-diffusion sampler's model input: a first step's noise into the f32 lane, c_in x out",
    "any M, row pitches honoured; a thread an element of an entry",
    "f32 lanes, bf16 y",
    GEN_PRIO_ONLY, cAttnUmt5, gen_rad_kd_input),
ROW_DEV_NOTUNE("kd_step_bf16", "kd_step", "elem",
    "a k-diffusion sampler step with guidance and preview: Euler, Euler ancestral or DPM++ 2M",
    "any M, row pitches honoured; a thread an element of an entry",
    "bf16 model output, f32 lanes, history and preview, f32 arithmetic",
    GEN_PRIO_ONLY, cAttnUmt5, gen_rad_kd_step),
ROW_DEV_NOTUNE("chan_affine_bf16", "chan_affine", "elem",
    "a per-channel affine from parameter lists; `round` 0 keeps the lists and arithmetic f32",
    "any M, row pitches honoured",
    "bf16",
    GEN_PRIO_ONLY, cGenAffine, gen_rad_chan_affine),
ROW_DEV_NOTUNE("chan_affine_f32", "chan_affine", "elem",
    "a per-channel affine from parameter lists over f32 rows (an f32 latent denormalised)",
    "any M, row pitches honoured",
    "f32",
    GEN_PRIO_ONLY, cGenAffineF32, gen_rad_chan_affine),
ROW_DEV_NOTUNE("l2norm_chan_bf16", "l2norm_chan", "norm",
    "unit-L2 channel norm, scaled, optional silu: a wave a pixel",
    "any M, row pitches honoured",
    "bf16",
    GEN_PRIO_ONLY, cGenRows8, gen_rad_l2norm_chan),
ROW_DEV_NOTUNE("d2s_add_bf16", "d2s_add", "elem",
    "an upsampling shortcut added in",
    "any M, row pitches honoured",
    "bf16",
    GEN_PRIO_ONLY, cAttnUmt5, gen_rad_d2s_add),
ROW_DEV_NOTUNE("s2d_avg_add_bf16", "s2d_avg_add", "elem",
    "a downsampling shortcut added in",
    "any M, row pitches honoured",
    "bf16",
    GEN_PRIO_ONLY, cAttnUmt5, gen_rad_s2d_avg_add),
ROW_DEV_NOTUNE("to_rgba8_bf16", "to_rgba8", "elem",
    "decoded pixels to bytes",
    "any M, row pitches honoured",
    "bf16",
    GEN_PRIO_ONLY, cAttnUmt5, gen_rad_to_rgba8),
ROW_DEV_NOTUNE("gelu_tanh_bf16", "gelu_tanh", "elem",
    "tanh gelu",
    "any M, row pitches honoured",
    "bf16",
    GEN_PRIO_ONLY, cGenRows8, gen_rad_gelu_tanh),
ROW_DEV_NOTUNE("gelu_quick_bf16", "gelu_quick", "elem",
    "CLIP's quick_gelu, libref's three roundings",
    "any M and n, row pitches honoured",
    "bf16 or f32 in and out (one dtype), f32 arithmetic",
    GEN_PRIO_ONLY, cAudioAny, gen_rad_gelu_quick),
ROW_DEV_NOTUNE("scatter_add_rows_bf16", "scatter_add_rows", "elem",
    "x[idx[i]] += v[i]",
    "any M, row pitches honoured",
    "bf16",
    GEN_PRIO_ONLY, cGenRows8, gen_rad_scatter_add_rows),
ROW_DEV_NOTUNE("im2col_nhwc_bf16", "im2col_nhwc", "elem",
    "a convolution's receptive fields as GEMM rows in the weight's (cin, kh, kw) order: 32 output pixels by 64 channels a block, the input rows staged in LDS, coalesced loads and stores",
    "k <= 7, stride and up 1 or 2; x rows at their own pitch; y exactly Ho * Wo rows at its pitch",
    "bf16 in and out, copied bit for bit",
    GEN_PRIO_ONLY, cAttnUmt5, gen_rad_im2col_nhwc),

ROW_DEV_NOTUNE("layernorm_f32", "layernorm", "norm",
    "two-pass f32 layer norm",
    "n <= 4096, pitched rows",
    "f32 rows, gain and bias",
    GEN_PRIO_ONLY, cEncoderNorm, gen_rad_encoder_layernorm, nullptr, nullptr, nullptr, gen_shape_layernorm),

ROW_DEV_NOTUNE("gelu_f32", "gelu", "elem",
    "exact erf GELU",
    "pitched rows",
    "f32",
    GEN_PRIO_ONLY, cF32Row, gen_rad_encoder_gelu, nullptr, nullptr, nullptr, gen_shape_unary),

ROW_DEV_NOTUNE("attn_dense_h64_f32", "attn_dense", "attn",
    "f32 causal encoder attention without a global score plane",
    "M <= 512, head_dim 64, gqa 1",
    "f32",
    GEN_PRIO_ONLY, cEncoderAttn, gen_rad_encoder_attn),

ROW_DEV_NOTUNE("conv1d_f32", "conv1d", "audio",
    "sequenced 1-D convolution over f32 rows and tap-major weights",
    "any M and channels; direct below 16 channels, tiled above",
    "f32",
    GEN_PRIO_ONLY, cF32Row, gen_rad_conv1d_f32, nullptr, gen_rad_layout_conv1d_tap_f32, gen_rad_relayout_conv1d_tap_f32, nullptr, gen_rad_unrelayout_conv1d_tap_f32),

ROW_DEV_NOTUNE("conv_t1d_f32", "conv_t1d", "audio",
    "sequenced 1-D transposed convolution over f32 rows and phase-major weights",
    "any M and channels; tiled f32 implicit GEMM",
    "f32",
    GEN_PRIO_ONLY, cF32Row, gen_rad_conv_t1d_f32, nullptr, gen_rad_layout_convt_phase_f32, gen_rad_relayout_convt_phase_f32, nullptr, gen_rad_unrelayout_convt_phase_f32),

ROW_DEV_NOTUNE("snake_bf16", "snake", "audio",
    "the snake activation per channel",
    "any M, row pitches honoured",
    "bf16 rows, f32 alpha",
    GEN_PRIO_ONLY, cAttnUmt5, gen_rad_snake),
ROW_DEV_NOTUNE("snake_f32", "snake", "audio",
    "the snake activation per channel over f32 rows",
    "any M, row pitches honoured",
    "f32 rows, f32 alpha",
    GEN_PRIO_ONLY, cF32Row, gen_rad_snake),
ROW_DEV_NOTUNE("fsq_tanh_round_bf16", "fsq_tanh_round", "elem",
    "finite scalar quantisation round(tanh(x) * scale) / scale over bf16 rows",
    "any M and n, row pitches honoured, y may alias x",
    "bf16 in and out, f32 arithmetic",
    GEN_PRIO_ONLY, cAttnUmt5, gen_rad_fsq_tanh_round),
ROW_DEV_NOTUNE("fsq_tanh_round_f32", "fsq_tanh_round", "elem",
    "finite scalar quantisation round(tanh(x) * scale) / scale over f32 rows",
    "any M and n, row pitches honoured, y may alias x",
    "f32 in and out",
    GEN_PRIO_ONLY, cF32Row, gen_rad_fsq_tanh_round),
ROW_DEV_NOTUNE("cfg_zero_euler_bf16", "cfg_zero_euler", "elem",
    "CFG-Zero* flow-matching Euler step per lane over bf16 rows",
    "any M and n; one wave a lane, y may alias x",
    "bf16 x / vel / y, f32 cfg and dt",
    GEN_PRIO_ONLY, cAttnUmt5, gen_rad_cfg_zero_euler),
ROW_DEV_NOTUNE("cfg_zero_euler_f32", "cfg_zero_euler", "elem",
    "CFG-Zero* flow-matching Euler step per lane over f32 rows",
    "any M and n; one wave a lane, y may alias x",
    "f32 x / vel / y, f32 cfg and dt",
    GEN_PRIO_ONLY, cF32Row, gen_rad_cfg_zero_euler),

ROW_DEV_NOTUNE("cfg_topk_sample", "cfg_topk_sample", "audio",
    "classifier-free guided top-k sample per lane",
    "a workgroup a lane, k <= 256, rep 1 or 2",
    "f32 or bf16 logits, i32 picks",
    GEN_PRIO_ONLY, cAudioAny, gen_rad_cfg_topk_sample),

ROW_DEV_NOTUNE("rvq_embed_bf16", "rvq_embed", "audio",
    "a frame's embedding from its residual codes",
    "a workgroup a row",
    "bf16 tables and rows",
    GEN_PRIO_ONLY, cAttnUmt5, gen_rad_rvq_embed),

ROW_DEV_NOTUNE("vq_encode", "vq_encode", "audio",
    "project and quantise rows to nearest codebook entry",
    "dim <= 32",
    "bf16 or f32 rows and weights, f32 arithmetic, the row rounded once",
    GEN_PRIO_ONLY, cVqEncode, gen_rad_vq_encode),

ROW_DEV_NOTUNE("vq_euclidean_f32", "vq_euclidean", "audio",
    "nearest Euclidean centroid",
    "one workgroup a row",
    "f32 rows and centroids, i32 codes",
    GEN_PRIO_ONLY, cF32Row, gen_rad_vq_euclidean, nullptr, nullptr, nullptr, gen_shape_vq_euclidean),

ROW_DEV_NOTUNE("elu_f32", "elu", "elem",
    "ELU, alpha 1",
    "row pitches honoured",
    "f32 rows",
    GEN_PRIO_ONLY, cF32Row, gen_rad_elu, nullptr, nullptr, nullptr, gen_shape_unary),

ROW_DEV_NOTUNE("frame_mix_store_bf16", "frame_mix_store", "audio",
    "mix and store a frame's embeddings",
    "a workgroup a row",
    "bf16 planes and rows, f32 logits and scale",
    GEN_PRIO_ONLY, cAttnUmt5, gen_rad_frame_mix_store),

{ "end_status", "end_status", "audio",
  "a frame's status from its first pick", "a thread a lane", "i32",
  RAD_DOMAIN_DEVICE, GEN_PRIO_ONLY,
  nullptr, 0, NOTUNE,
  nullptr, nullptr, gen_rad_end_status },

{ "stop_status", "stop_status", "audio",
  "a frame's status from a two-way stop head, the stop frame kept", "a thread a lane",
  "bf16 or f32 logits, i32 lanes, frames, positions and state",
  RAD_DOMAIN_DEVICE, GEN_PRIO_ONLY,
  nullptr, 0, NOTUNE,
  nullptr, nullptr, gen_rad_stop_status },

ROW_DEV_NOTUNE("spec_polar", "spec_polar", "audio",
    "a spectrum from [log-magnitude | phase] rows: a thread a bin",
    "row pitches honoured, up to 65535 rows",
    "bf16 or f32 x, f32 y",
    GEN_PRIO_ONLY, cAudioAny, gen_rad_spec_polar),
{ "irfft", "irfft", "audio",
  "an inverse real DFT a row, windowed: a workgroup a row, a mixed-radix Stockham inverse FFT in LDS",
  "n_fft even, at most 4000, factoring over 2, 3, 5 and 7; the rows' pitches honoured, w contiguous",
  "f32, twiddles reduced exactly in integers: within f32 FFT error of libref's f64 sum (rel_l2 ~1e-7), not its bits",
  RAD_DOMAIN_DEVICE, GEN_PRIO_ONLY,
  nullptr, 0, NOTUNE,
  nullptr, nullptr, gen_rad_irfft },
{ "istft_ola", "istft_ola", "audio",
  "an inverse STFT's overlap-add over the window envelope: a thread an output sample",
  "contiguous w and y, the frames' row pitch honoured", "f32",
  RAD_DOMAIN_DEVICE, GEN_PRIO_ONLY,
  nullptr, 0, NOTUNE,
  nullptr, nullptr, gen_rad_istft_ola },
ROW_DEV_NOTUNE("kaldi_fbank", "kaldi_fbank", "audio",
    "Kaldi log-mel frames through a folded basis: a workgroup a frame, its power in LDS; the "
    "column means off in a second pass",
    "contiguous operands; frames and bins up to 1024, up to 65535 frames", "f32",
    GEN_PRIO_ONLY, cAudioAny, gen_rad_kaldi_fbank),
ROW_DEV_NOTUNE("gauss_sample", "gauss_sample", "audio",
    "a diagonal Gaussian's sample from the seed's philox stream: a thread an element",
    "row pitches honoured", "bf16 or f32 x and y, i32 or u32 seed",
    GEN_PRIO_ONLY, cAudioAny, gen_rad_gauss_sample),
ROW_DEV_NOTUNE("stats_pool", "stats_pool", "audio",
    "statistics pooling, f64 sums: a thread a (segment, column)",
    "row pitches honoured, up to 65535 segments", "bf16 or f32 x and y, i32 cu",
    GEN_PRIO_ONLY, cAudioAny, gen_rad_stats_pool),

{ "ras_pick", "ras_pick", "audio",
  "a repetition-aware choice between two draws a lane", "a thread a lane", "i32",
  RAD_DOMAIN_DEVICE, GEN_PRIO_ONLY,
  nullptr, 0, NOTUNE,
  nullptr, nullptr, gen_rad_ras_pick },

{ "frame_store", "frame_store", "audio",
  "a frame's codes into its lane's history", "a thread a (lane, code); dst contiguous", "i32",
  RAD_DOMAIN_DEVICE, GEN_PRIO_ONLY,
  nullptr, 0, NOTUNE,
  nullptr, nullptr, gen_rad_frame_store },

ROW_DEV_NOTUNE("resample_nearest_bf16", "resample_nearest", "elem",
    "rows resampled nearest-neighbour",
    "a workgroup an output row",
    "bf16",
    GEN_PRIO_ONLY, cAttnUmt5, gen_rad_resample_nearest),

ROW_DEV_NOTUNE("fourier_embed_bf16", "fourier_embed", "audio",
    "random Fourier features of a time",
    "a workgroup a row",
    "f32 time and w, bf16 out",
    GEN_PRIO_ONLY, cAttnUmt5, gen_rad_fourier_embed),

ROW_DEV_NOTUNE("win_input_bf16", "win_input", "audio",
    "a denoiser's input rows from the window states",
    "a workgroup a row",
    "bf16",
    GEN_PRIO_ONLY, cAttnUmt5, gen_rad_win_input),

ROW_DEV_NOTUNE("win_prep_bf16", "win_prep", "audio",
    "a window step's noise and overlap binding",
    "a grid slice an entry",
    "bf16 states, f32 t",
    GEN_PRIO_ONLY, cAttnUmt5, gen_rad_win_prep),

ROW_DEV_NOTUNE("win_finish_bf16", "win_finish", "audio",
    "finish a denoiser window step",
    "a workgroup a row",
    "bf16 states",
    GEN_PRIO_ONLY, cAttnUmt5, gen_rad_win_finish),

ROW_DEV_NOTUNE("chan_split_bf16", "chan_split", "audio",
    "channel groups to sequences",
    "any M, row pitches honoured",
    "bf16",
    GEN_PRIO_ONLY, cAttnUmt5, gen_rad_chan_split),

ROW_DEV_NOTUNE("interleave2_bf16", "interleave2", "audio",
    "two streams interleaved into stereo samples",
    "contiguous",
    "bf16 or f32 in, f32 out",
    GEN_PRIO_ONLY, cAudioAny, gen_rad_interleave2),

{ "iota", "iota", "elem",
  "an arithmetic index sequence", "contiguous i32", "i32",
  RAD_DOMAIN_DEVICE, GEN_PRIO_ONLY,
  nullptr, 0, NOTUNE,
  nullptr, nullptr, gen_rad_iota },

{ "sub_i32", "sub_i32", "elem",
  "a device int32 vector less a device scalar", "contiguous i32", "i32",
  RAD_DOMAIN_DEVICE, GEN_PRIO_ONLY,
  nullptr, 0, NOTUNE,
  nullptr, nullptr, gen_rad_sub_i32 },

{ "cu_repeat", "cu_repeat", "elem",
  "bounds of equal sequences from a device length", "contiguous i32", "i32",
  RAD_DOMAIN_DEVICE, GEN_PRIO_ONLY,
  nullptr, 0, NOTUNE,
  nullptr, nullptr, gen_rad_cu_repeat },

{ "int_affine", "int_affine", "elem",
  "per-element integer affine transform", "contiguous i32", "i32",
  RAD_DOMAIN_DEVICE, GEN_PRIO_ONLY,
  nullptr, 0, NOTUNE,
  nullptr, nullptr, gen_rad_int_affine },

ROW_DEV_NOTUNE("attn_dense_small_h256_bf16", "attn_dense", "attn",
    "dense attention over short sequences (max_seqlen <= 32, head_dim 256, gqa 1)",
    "max_seqlen <= 32, head_dim 256, gqa 1",
    "bf16 query / key / value / out, fp32 scores and accumulate",
    GEN_PRIO_ONLY, cAttnDenseSmallH256, gen_rad_attn_dense_small_h256),

/* The two ops libv20 (gfx906), libr3d (gfx11) and libr2d (gfx1030..1036) lack for d1set; behind
 * every chip library, so libr4d's, libhalo's and libcdna's own rows still win where they exist. */
ROW_DEV_NOTUNE("gen_attn_cross_bf16", "attn_cross", "attn",
    "dense varlen attention, keys a run of their own per entry (cu_k): a workgroup a (row, KV head), 32-lane groups a query head, 32-key LDS tiles, online softmax",
    "head_dim 32..256 (a multiple of 32), any gqa, causal or not (from each run's start)",
    "bf16 q, k, v and out, i32 cu_seqlens and cu_k, f32 scores, softmax and accumulate",
    GEN_PRIO_ONLY, cAttnCrossBf16, gen_rad_attn_cross),

ROW_DEV_NOTUNE("gen_lora_expand_scalar", "lora_expand", "gemm",
    "y += scale * (t B[slot]^T) per row, base rows neither read nor written: one thread an output, j in order (libref's bytes)",
    "any M and N, 1 <= R <= 65536, 1 <= S <= 2^20; row and column strides of t and y honoured",
    "f32 t and scale; bf16 lora_b; i32 slot; bf16 / f16 / f32 y",
    GEN_PRIO_ONLY, cLoraExpand, gen_rad_lora_expand),

/* ------------------------------------------------ Qwen4-Exp on any AMD GPU (gen_hc.hip, ...) */
ROW_DEV_NOTUNE("gen_attn_dense_bf16", "attn_dense", "attn",
    "dense varlen self-attention: attn_cross_bf16's kernel with each entry's keys its own rows; up to eight query rows a workgroup at gqa 1",
    "head_dim 32..256 (a multiple of 32), any gqa, causal or not; window / window_right, block mask and cu_div as libref applies them",
    "bf16 q, k, v and out, i32 cu_seqlens, f32 scores, softmax and accumulate",
    GEN_PRIO_ONLY, cAttnDenseBf16, gen_rad_attn_dense),

ROW_DEV_NOTUNE("gen_attn_dense_h72_bf16", "attn_dense", "attn",
    "attn_dense_bf16 at head_dim 72 (a vision tower's): the lanes past 72 of the third 32-wide slice masked",
    "head_dim 72, any gqa, causal or not; window / window_right, block mask and cu_div as libref applies them",
    "bf16 q, k, v and out, i32 cu_seqlens, f32 scores, softmax and accumulate",
    GEN_PRIO_ONLY, cAttnDenseH72Bf16, gen_rad_attn_dense),

ROW_DEV_NOTUNE("gen_attn_dense_h80_bf16", "attn_dense", "attn",
    "attn_dense_bf16 at head_dim 80",
    "head_dim 80, any gqa, causal or not; window / window_right, block mask and cu_div as libref applies them",
    "bf16 q, k, v and out, i32 cu_seqlens, f32 scores, softmax and accumulate",
    GEN_PRIO_ONLY, cAttnDenseH80Bf16, gen_rad_attn_dense),

ROW_DEV_NOTUNE("gen_hc_enter_bf16", "hc_enter", "norm",
    "the wide residual's entry: hc copies of each row, one thread an element",
    "any M and n, hc 2..8",
    "bf16 x and h",
    GEN_PRIO_ONLY, cHcRows, gen_rad_hc_enter),

ROW_DEV_NOTUNE("gen_hc_write_bf16", "hc_write", "norm",
    "h[s] += inj[s] * y, in place, one thread an element of y",
    "any M and n, hc 2..8",
    "bf16 y, inj and h",
    GEN_PRIO_ONLY, cHcRows, gen_rad_hc_write),

ROW_DEV_NOTUNE("gen_hc_read_bf16", "hc_read", "norm",
    "the gated residual's read in three launches: a row's grouped norm (double sum of squares) and inject gates, the down product a 32-lane group an output, the up product, gated mean and the plain and rotated 8-bit twins a 128-channel group",
    "any M; n a multiple of 128; hc 2..8; lowrank a multiple of 4 up to 512; a twin's group 128",
    "bf16 stream and mixing matrices, f32 gain, bf16 out and gates; int8 or E4M3 codes with an f32 scale for the twins",
    GEN_PRIO_ONLY, cHcReadBf16, gen_rad_hc_read, gen_rad_hc_read_scratch),

ROW_DEV_NOTUNE("gen_hc_read_e4m3", "hc_read", "norm",
    "hc_read_bf16 over the mixing matrices stored as E4M3 rows with their f32 group scales in each row's tail (libr4d's stored form)",
    "any M; n a multiple of 128; hc 2..8; lowrank a multiple of 64 up to 512; a twin's group 128",
    "bf16 stream, E4M3 mixing matrices (128-column groups for mix_down, a quarter row for mix_up), f32 gain, bf16 out and gates; int8 or E4M3 twins",
    GEN_PRIO_ONLY, cHcReadE4m3, gen_rad_hc_read, gen_rad_hc_read_scratch,
    gen_rad_layout_hc_e4m3, gen_rad_relayout_hc_e4m3, nullptr, gen_rad_unrelayout_hc_e4m3),

ROW_DEV_NOTUNE("gen_hc_write_read_bf16", "hc_write_read", "norm",
    "the previous connection's write folded into hc_read_bf16's norm launch",
    "as hc_read_bf16",
    "as hc_read_bf16, plus bf16 inj_prev",
    GEN_PRIO_ONLY, cHcReadBf16, gen_rad_hc_write_read, gen_rad_hc_read_scratch),

ROW_DEV_NOTUNE("gen_hc_write_read_e4m3", "hc_write_read", "norm",
    "the previous connection's write folded into hc_read_e4m3's norm launch",
    "as hc_read_e4m3",
    "as hc_read_e4m3, plus bf16 inj_prev",
    GEN_PRIO_ONLY, cHcReadE4m3, gen_rad_hc_write_read, gen_rad_hc_read_scratch,
    gen_rad_layout_hc_e4m3, gen_rad_relayout_hc_e4m3, nullptr, gen_rad_unrelayout_hc_e4m3),

ROW_DEV_NOTUNE("gen_moe_scatter_i32", "moe_scatter", "moe",
    "stable counting sort of the routing slots by expert: one workgroup in LDS up to 2048 slots, three tiled launches above, no atomic deciding a slot's row (libr2d's, 32-lane groups)",
    "any M and top_k, n_expert <= 512, expert_base any non-negative slice, protect up to eight local experts",
    "i32 expert_ids -> i32 sorted_tok, expert_offset, expert_count",
    GEN_PRIO_ONLY, cMoeScatterI32, gen_rad_moe_scatter, gen_rad_moe_scatter_scratch),

ROW_DEV_NOTUNE("gen_moe_gather_bf16", "moe_gather", "moe",
    "weighted scatter back to token order: a lane carries each output element through the token's slots in ascending slot order, f32 with one bf16 rounding at the store (libr2d's)",
    "dtype=bf16, i32 sorted_tok a permutation of [0, M*top_k) with its tail -1 past the live slots, top_k <= 64, any M and n, act none/sigmoid",
    "bf16 y_expert, route weights, shared row and gate -> bf16 y",
    GEN_PRIO_ONLY, cMoeGatherBf16, gen_rad_moe_gather),

ROW_DEV_NOTUNE("gen_qsa_score_bf16", "qsa_score", "attn",
    "the QSA indexer's block score: relu per (block, head), summed over heads, over sqrt(n); a 32-lane group a block, the queries in registers, the grid striding over the history",
    "n a multiple of 32 up to 256, at most 8 heads, any block count and any M",
    "bf16 queries and block keys, i32 page-id table, cu_seqlens and block counts, f32 scores; a negative page id scores -inf",
    GEN_PRIO_ONLY, cQsaScoreBf16, gen_rad_qsa_score),

ROW_DEV_NOTUNE("gen_moe_gemm_iqr", "moe_gemm_q", "moe",
    "moe_gemm_q over IQR-V4 experts (the computed trellis, tcq_code=mad) decoded where they are read with 32-bit integer arithmetic only: a 32-lane group a 16-row weight tile, up to four sorted rows of one expert sharing each decoded 128-K unit",
    "N a multiple of 16 a part and of the trellis's run, K a multiple of 128, group 128, a_group 128 or 256, at most 4096 experts; two to seven bits, L <= 16, one f32 scale a row and a factor a 128-K block",
    "i8 activation with an f32 scale per (row, a_group), each expert an IQR weight and its scales in libr4d's stored form, /fwht128 against had_quant_act_i8g's activation; bf16 out, the product within f32 rounding",
    GEN_PRIO_ONLY, cMoeGemmIqrGen, gen_rad_moe_gemm_iqr, nullptr,
    geniq_rad_layout_moe_iqr, geniq_rad_relayout_moe_iqr, nullptr, geniq_rad_unrelayout_moe_iqr),

ROW_DEV_NOTUNE("gen_moe_gemm_iqr_mod4", "moe_gemm_q_mod4", "moe",
    "gen_moe_gemm_iqr over four classes of experts by number mod 4 (a four-rank split): the same kernel, each run reading its class's table",
    "as gen_moe_gemm_iqr, every class",
    "as gen_moe_gemm_iqr",
    GEN_PRIO_ONLY, cMoeGemmIqrGen, gen_rad_moe_gemm_iqr_mod4, nullptr,
    geniq_rad_layout_moe_iqr_mod4, geniq_rad_relayout_moe_iqr_mod4, nullptr, geniq_rad_unrelayout_moe_iqr_mod4),

ROW_DEV_NOTUNE("qsa_select_i32", "qsa_select", "attn",
    "the topk highest-scoring blocks as a page-id table, with the partial page appended last",
    "any M, any block count, any topk; a decode-shaped launch splits the block list across the device and merges, and falls back to one workgroup a query when the scratch is absent",
    "f32 scores and an i32 page table in; an i32 [M, topk+1] table and a live count out",
    GEN_PRIO_ONLY, cQsaSelect, gen_rad_qsa_select, gen_rad_qsa_select_scratch, nullptr, nullptr, gen_shape_qsa_select),

ROW_DEV("rowtopk_bf16", "row_topk", "select",
    "exact per-row top-R of a bf16 matrix, descending, ties to the lower column",
    "any M, N a multiple of 8, R <= 32; two launches, caller-sized partial buffer",
    "bf16 in, f32 values + i32 columns out",
    GEN_PRIO_ONLY, cRowTopK, ROW(tTopk), nullptr, nullptr, nullptr, gen_rad_rowtopk, gen_rad_rowtopk_scratch, nullptr, nullptr, gen_shape_row_topk),

ROW_DEV_NOTUNE("rowtopk_f32", "row_topk", "select",
    "exact per-row top-R of an f32 matrix, descending, ties to the lower column",
    "any M <= 65535, any N >= 1, R <= 32; two launches, caller-sized partial buffer",
    "f32 in, f32 values + i32 columns out",
    GEN_PRIO_ONLY, cRowTopKF32, gen_rad_rowtopk_f32, gen_rad_rowtopk_f32_scratch, nullptr, nullptr, gen_shape_row_topk),

ROW_DEV_NOTUNE("rowtopk_merge", "row_topk_merge", "select",
    "merge all-gathered per-rank top-R candidate sets into global top-R",
    "any M, R <= 32, world_size >= 1; one wave a row",
    "f32 pairs [M, world_size * R, 2] in, i32 ids + f32 values out",
    GEN_PRIO_ONLY, cRowTopKMerge, gen_rad_rowtopk_merge, nullptr, nullptr, nullptr, gen_shape_row_topk_merge),

ROW_DEV_NOTUNE("dsa_query_fp8", "dsa_query", "attn",
    "normalized index queries in wave-local registers",
    "n 128, M <= 2147483644",
    "bf16 in, fp8 e4m3 + f32 scale out",
    GEN_PRIO_ONLY, cDsaQuery, gen_rad_dsa_query, nullptr, nullptr, nullptr, gen_shape_dsa_query),

ROW_DEV_NOTUNE("dsa_pool_fp8", "dsa_pool", "attn",
    "learned compressed index keys in wave-local registers",
    "n 128, ratio 4, block_size 4",
    "bf16 kg + f32 ape in, fp8 e4m3 + f32 scale out",
    GEN_PRIO_ONLY, cDsaPool, gen_rad_dsa_pool, nullptr, nullptr, nullptr, gen_shape_dsa_pool),

/* ---- Round 8 Bucket 1: migrated hardware-neutral GPU ops ---- */
ROW_DEV_NOTUNE("conv3d_ndhwc_rgb", "conv3d_ndhwc", "conv",
    "3 x 3 x 3 RGB convolution with causal temporal padding and spatial reflection",
    "one thread per output value, device geometry and unit strides",
    "bf16 voxels with plain f32 weights and bias",
    GEN_PRIO_ONLY, cConv3dRgb, gen_rad_conv3d_plain, nullptr),

ROW_DEV_NOTUNE("conv3d_ndhwc_pointwise", "conv3d_ndhwc", "conv",
    "1 x 1 x 1 convolution over device geometry",
    "one thread per output value, unit strides",
    "bf16 voxels with plain f32 weights and bias",
    GEN_PRIO_ONLY, cConv3dPointwise, gen_rad_conv3d_plain, nullptr),

ROW_DEV_NOTUNE("gemm_bf16_pixtral_patch", "gemm_nt", "gemm",
    "RGB 14x14 patch projection with ordered f32 dots",
    "K=588, M<=INT_MAX, N<=INT_MAX, pitched bf16 rows",
    "bf16",
    10, cPixtralPatch, gen_rad_pixtral_patch),

ROW_DEV_NOTUNE("gemm_bf16_muse_patch", "gemm_nt", "gemm",
    "Muse Glimmer RGB 14x14x2 patch projection",
    "K=1176, M<=INT_MAX, N<=INT_MAX, pitched bf16 rows",
    "bf16",
    10, cMusePatch, gen_rad_pixtral_patch),

ROW_DEV_NOTUNE("position_scale_bf16", "position_scale", "attn",
    "Ministral rounded query scale",
    "pitched active rows, nonnegative i32 positions",
    "bf16",
    50, cNemotron, gen_rad_position_scale, gen_nemotron_scratch),

ROW_DEV_NOTUNE("pixtral_merge_bf16", "pixtral_merge", "vision",
    "Channel-major complete raster-grid merger",
    "merge 2, pitched active rows",
    "bf16",
    50, cNemotronMerge, gen_rad_pixtral_merge, gen_nemotron_scratch),

ROW_DEV("ministral_rope_h64_bf16", "ministral_rope", "attn",
    "Ministral rotary with separately rounded products",
    "head_dim 64, pitched active rows",
    "bf16",
    50, cNemotronRope64, NOTUNE, gen_ministral_init, gen_rotary_fini, gen_rad_ministral_rope, gen_nemotron_scratch),

ROW_DEV("ministral_rope_h128_bf16", "ministral_rope", "attn",
    "Ministral rotary with separately rounded products",
    "head_dim 128, pitched active rows",
    "bf16",
    50, cNemotronRope128, NOTUNE, gen_ministral_init, gen_rotary_fini, gen_rad_ministral_rope, gen_nemotron_scratch),

ROW_DEV("pixtral_rope_h64_bf16", "pixtral_rope", "attn",
    "Pixtral axial rotary with BF16 product seams",
    "head_dim 64, pitched active rows",
    "bf16",
    50, cNemotronRope64, NOTUNE, gen_pixtral_init, gen_rotary_fini, gen_rad_pixtral_rope, gen_nemotron_scratch),

ROW_DEV("pixtral_rope_h128_bf16", "pixtral_rope", "attn",
    "Pixtral axial rotary with BF16 product seams",
    "head_dim 128, pitched active rows",
    "bf16",
    50, cNemotronRope128, NOTUNE, gen_pixtral_init, gen_rotary_fini, gen_rad_pixtral_rope, gen_nemotron_scratch),

ROW_DEV_NOTUNE("embed_lookup_bf16", "embed_lookup", "vocab",
    "embedding gather, one workgroup a token",
    "any n_embd and n_vocab; a negative or out-of-range id writes a zero row",
    "i32 tokens, a plain bf16 table and bf16 output",
    GEN_PRIO_ONLY, cAttnUmt5, gen_rad_embed_lookup, nullptr, gen_rad_layout_embed_bf16, nullptr, gen_shape_embed_lookup),

ROW_DEV_NOTUNE("embed_lookup_iqr", "embed_lookup", "vocab",
    "embedding gather over an IQR table kept at its codes' width: a workgroup a token and 128 columns, each thread a value decoded from its codes, the 128-wide Hadamard of a rotated table undone in LDS",
    "n_embd a multiple of 128; a negative or out-of-range id writes a zero row",
    "i32 tokens, an IQR table (r4d_iqr.h: uB codes under a table or a zero, or a 4096-state trellis, rotated or not), bf16 output; each value the form's int8 times its row's scale, the rotation undone in f32 and rounded once, as the table widened to bf16 would hold it",
    GEN_PRIO_ONLY, cAttnUmt5, gen_rad_embed_lookup_iqr, nullptr, gen_rad_layout_iqr_embed, gen_rad_relayout_iqr_embed, gen_shape_embed_lookup),

ROW_DEV_NOTUNE("embed_lookup_q_bf16", "embed_lookup_q", "vocab",
    "quantised embedding gather, four entries a thread",
    "any n_embd and n_vocab; a negative or out-of-range id writes a zero row",
    "i32 tokens, an E4M3 table with a bf16 or f32 scale or a plain bf16 one, bf16 output",
    GEN_PRIO_ONLY, cAttnUmt5, gen_rad_embed_lookup_q, nullptr, gen_rad_layout_embed_q, nullptr, gen_shape_embed_lookup_q),

ROW_DEV_NOTUNE("gather_rows_bf16", "gather_rows", "elem",
    "y[i, :] = x[idx[i], :], one workgroup a row",
    "any n; source and destination row pitches are read off the operands",
    "i32 indices, bf16 rows",
    GEN_PRIO_ONLY, cAttnUmt5, gen_rad_gather_rows, nullptr, nullptr, nullptr, gen_shape_gather_rows),

ROW_DEV_NOTUNE("gather_rows_u8", "gather_rows", "elem",
    "y[i, :] = x[idx[i], :] over opaque bytes, one workgroup a row, 4 bytes a thread",
    "n a multiple of 4; source and destination row pitches are read off the operands",
    "i32 indices, u8 rows",
    GEN_PRIO_ONLY, cU8Row4, gen_rad_gather_rows_u8, nullptr, nullptr, nullptr, gen_shape_gather_rows_u8),

ROW_DEV_NOTUNE("gather_rows_f32", "gather_rows", "elem",
    "y[i, :] = x[idx[i], :] for f32 rows -- the u8 row's byte copy at four times the width",
    "any n; source and destination row pitches are read off the operands",
    "i32 indices, f32 rows",
    GEN_PRIO_ONLY, cF32Row, gen_rad_gather_rows_f32, nullptr, nullptr, nullptr, gen_shape_gather_rows_f32),
ROW_DEV_NOTUNE("scatter_rows_u8", "scatter_rows", "elem",
    "x[idx[i], :] = v[i, :] over opaque bytes, one workgroup a row, 4 bytes a thread",
    "n a multiple of 4; distinct indices; the destination pitch is read off the operand",
    "i32 indices, u8 rows",
    GEN_PRIO_ONLY, cU8Row4, gen_rad_scatter_rows_u8, nullptr, nullptr, nullptr, gen_shape_scatter_rows_u8),

ROW_DEV_NOTUNE("scatter_rows_bf16", "scatter_rows", "elem",
    "x[idx[i], :] = v[i, :] for bf16 rows -- the u8 row's byte copy at twice the width",
    "any n; distinct indices; the destination pitch is read off the operand",
    "i32 indices, bf16 rows",
    GEN_PRIO_ONLY, cBf16Row2, gen_rad_scatter_rows_bf16, nullptr, nullptr, nullptr, gen_shape_scatter_rows_bf16),

ROW_DEV_NOTUNE("cast_bf16_bf16", "cast", "elem",
    "y = x, bf16 to bf16 -- a strided row copy through libr4d's 2D copy",
    "any M and n; both row pitches are read off the operands, so a COLUMN SLICE of a wider destination is expressible and is what an intermediate-hidden-state tap writes into",
    "bf16 in, bf16 out, byte-for-byte",
    GEN_PRIO_ONLY, cCastBf16, gen_rad_cast, nullptr, nullptr, nullptr, gen_shape_cast),

ROW_DEV_NOTUNE("cast_f32_f32", "cast", "elem",
    "y = x, f32 to f32 -- a strided row copy through libr4d's 2D copy",
    D_2,
    "f32 in, f32 out, byte-for-byte",
    GEN_PRIO_ONLY, cCastF32, gen_rad_cast, nullptr, nullptr, nullptr, gen_shape_cast),

ROW_DEV_NOTUNE("cast_i32_i32", "cast", "elem",
    "y = x, i32 to i32 -- a strided row copy through 2D copy",
    D_2,
    "i32 in, i32 out, byte-for-byte",
    GEN_PRIO_ONLY, cCastI32, gen_rad_cast, nullptr, nullptr, nullptr, gen_shape_cast),

ROW_DEV_NOTUNE("seg_mean_bf16_sum", "seg_mean_bf16_sum", "elem",
    "native BF16 sum/division mean pooling over whole nonempty segments",
    "M and segment count fit int32; pitched BF16 rows and int32 cumulative lengths",
    "f32 sum, BF16 sum rounding, BF16 quotient",
    GEN_PRIO_ONLY, cAttnUmt5, gen_rad_seg_mean_bf16_sum, gen_nemotron_scratch),

ROW_DEV_NOTUNE("rmsnorm_bf16", "rmsnorm", "norm",
    "root-mean-square norm with a gain, two passes over the row",
    "any n; the sum of squares accumulates in f32 and only the store narrows",
    "bf16 y, x bf16 or (with a gain) f32, bf16 or f32 gain, fp32 reduction",
    GEN_PRIO_ONLY, cAttnUmt5, gen_rad_rmsnorm, nullptr, nullptr, nullptr, gen_shape_rmsnorm),

ROW_DEV_NOTUNE("rmsnorm_rows_bf16", "rmsnorm_rows", "norm",
    "root-mean-square norm with a gain, two passes over the row, a wave a short row at prefill row counts",
    "any n; the short-row form needs n <= 256 and 1024 or more rows; byte-identical to rmsnorm",
    "bf16 y, x bf16 or (with a gain) f32, bf16 or f32 gain, fp32 reduction",
    GEN_PRIO_ONLY, cAttnUmt5, gen_rad_rmsnorm_rows, nullptr, nullptr, nullptr, gen_shape_rmsnorm),

ROW_DEV_NOTUNE("rmsnorm_p_bf16", "rmsnorm_p", "norm",
    "weightless root-mean-square norm (no gain), two passes over the row",
    "any n; the sum of squares accumulates in f32 and only the store narrows",
    "bf16 x / y, fp32 reduction",
    GEN_PRIO_ONLY, cAttnUmt5, gen_rad_rmsnorm_p, nullptr, nullptr, nullptr, gen_shape_unary),

ROW_DEV_NOTUNE("layernorm_bf16", "layernorm", "norm",
    "layer norm with a gain and an optional bias, two passes over the row",
    "any n; mean and variance accumulate in f32 and only the store narrows",
    "bf16 or f32 x, bf16 y, f32 or bf16 gain and bias",
    GEN_PRIO_ONLY, cLoopCtlBlend, gen_rad_layernorm, nullptr, nullptr, nullptr, gen_shape_layernorm),

ROW_DEV_NOTUNE("grid_embed_bf16", "grid_embed", "elem",
    "a learned position grid resampled bilinearly to each row's grid and added in",
    D_3,
    D_1,
    GEN_PRIO_ONLY, cGridEmbed, gen_rad_grid_embed, nullptr, nullptr, nullptr, gen_shape_grid_embed),

ROW_DEV_NOTUNE("grid_embed_aa_bf16", "grid_embed_aa", "elem",
    "a learned position grid resampled as torch's antialiased bilinear and added in (SigLIP2)",
    "side up to 1024, any n; coord [4, M] dense; one workgroup a row, its taps in LDS",
    D_1,
    GEN_PRIO_ONLY, cGridEmbed, gen_rad_grid_embed_aa, nullptr, nullptr, nullptr, gen_shape_grid_embed),

ROW_DEV_NOTUNE("grid_embed_cpe_bf16", "grid_embed_cpe", "elem",
    "a learned position grid resampled half-pixel bilinear onto a square and cropped (RADIO's CPE)",
    D_3,
    D_1,
    GEN_PRIO_ONLY, cGridEmbed, gen_rad_grid_embed_cpe, nullptr, nullptr, nullptr, gen_shape_grid_embed_cpe),

ROW_DEV_NOTUNE("grid_embed_hw_bf16", "grid_embed_hw", "elem",
    "a learned position grid resampled half-pixel bilinear onto the grid's own height and width (Inkling 2)",
    D_3,
    D_1,
    GEN_PRIO_ONLY, cGridEmbed, gen_rad_grid_embed_hw, nullptr, nullptr, nullptr, gen_shape_grid_embed_cpe),

ROW_DEV_NOTUNE("grid_embed_sf_bf16", "grid_embed_sf", "elem",
    "a learned position grid resampled half-pixel bilinear at scale_factor (size + offset) / side (Hy4-Flash)",
    D_3,
    D_1,
    GEN_PRIO_ONLY, cGridEmbed, gen_rad_grid_embed_sf, nullptr, nullptr, nullptr, gen_shape_grid_embed),

ROW_DEV_NOTUNE("posemb_resample", "posemb_resample", "elem",
    "a learned position table resampled bilinearly to a T_h x T_w grid, written as a table",
    "any S, T and n; table [S_h * S_w, n] and y contiguous",
    "bf16 or f32 table, bf16 or f32 y, f32 taps",
    GEN_PRIO_ONLY, cPosembResample, gen_rad_posemb_resample, nullptr, nullptr, nullptr, gen_shape_posemb_resample),

ROW_DEV_NOTUNE("add_bf16", "add", "elem",
    "elementwise sum, with the one row-broadcast form; `div` divides the rounded sum",
    "any n; `b` with exactly n elements broadcasts along rows and nothing else does",
    "bf16 in and out, fp32 arithmetic",
    GEN_PRIO_ONLY, cAttnUmt5, gen_rad_add, nullptr, nullptr, nullptr, gen_shape_binary),

ROW_DEV_NOTUNE("add_f32", "add", "elem",
    "elementwise f32 sum, the same broadcast rule and `div`, flat over the extent so a narrow row over a million rows keeps every lane busy",
    "any M and n; `y` may be `a` (an in-place residual)",
    "f32 `a` and `y`; `b` f32 or bf16 (a bf16 projection into an f32 stream), widened exactly",
    GEN_PRIO_ONLY, cF32Row, gen_rad_add, nullptr, nullptr, nullptr, gen_shape_binary),

ROW_DEV_NOTUNE("add_i32", "add", "elem",
    "elementwise int32 sum (a drafter's ids and positions) as libref computes it: operands read as f32, the f32 sum rounded to nearest and saturated into int32; `div` divides the rounded sum",
    "any M and n, the same one row-broadcast form, flat over the extent; equal to a wrapping int32 add while |a|, |b|, |a + b| < 2^24",
    "i32 in and out",
    GEN_PRIO_ONLY, cI32Row, gen_rad_add, nullptr, nullptr, nullptr, gen_shape_binary),

ROW_DEV_NOTUNE("mul_bf16", "mul", "elem",
    "elementwise product, with the one row-broadcast form",
    "any n; the same broadcast rule as add",
    "bf16 a / y, bf16 or f32 b, fp32 arithmetic",
    GEN_PRIO_ONLY, cAttnUmt5, gen_rad_mul, nullptr, nullptr, nullptr, gen_shape_binary),

ROW_DEV_NOTUNE("mul_weight_bf16", "mul_weight", "elem",
    "activation times a learned scalar or one-row gain",
    "any n; the weight is one element or exactly n",
    "bf16 in and out, a bf16 or f32 weight, fp32 arithmetic",
    GEN_PRIO_ONLY, cAttnUmt5, gen_rad_mul_weight, nullptr, nullptr, nullptr, gen_shape_mul_weight),

ROW_DEV_NOTUNE("mul_weight_f32", "mul_weight", "elem",
    "activation times a learned scalar or one-row gain into an f32 output (a layer scale on a branch joining an f32 residual)",
    "any n; the weight is one element or exactly n",
    "bf16 or f32 in, a bf16 or f32 weight, f32 out, the product rounded once",
    GEN_PRIO_ONLY, cF32Row, gen_rad_mul_weight, nullptr, nullptr, nullptr, gen_shape_mul_weight),

ROW_DEV_NOTUNE("fill_bf16", "fill", "elem",
    "constant fill, a row a workgroup",
    "any M, n; a row pitch is honoured",
    "bf16 out; the value rounds to nearest even once",
    GEN_PRIO_ONLY, cAttnUmt5, gen_rad_fill, nullptr, nullptr, nullptr, gen_shape_fill),

ROW_DEV_NOTUNE("fill_f32", "fill", "elem",
    "constant fill, a row a workgroup",
    "any M, n; a row pitch is honoured",
    "f32 out, the value exactly",
    GEN_PRIO_ONLY, cF32Row, gen_rad_fill, nullptr, nullptr, nullptr, gen_shape_fill),

ROW_DEV_NOTUNE("fill_i32", "fill", "elem",
    "constant fill, a row a workgroup",
    "any M, n; a row pitch is honoured",
    "i32 out; the value rounds to nearest even and saturates as libref's integer store",
    GEN_PRIO_ONLY, cI32Row, gen_rad_fill, nullptr, nullptr, nullptr, gen_shape_fill),

ROW_DEV_NOTUNE("softmax2_f32", "softmax", "elem",
    "Max-subtracted softmax over two scores",
    "One thread per pitched row",
    "f32 in and out",
    GEN_PRIO_ONLY, cSoftmax2, gen_rad_softmax2, nullptr, nullptr, nullptr, gen_shape_unary),

ROW_DEV_NOTUNE("sigmoid_bf16", "sigmoid", "elem",
    "logistic sigmoid, grid-strided over the whole extent",
    "any extent; contiguous in and out",
    "bf16 in, bf16 or f32 out, fp32 arithmetic",
    GEN_PRIO_ONLY, cAttnUmt5, gen_rad_sigmoid, nullptr, nullptr, nullptr, gen_shape_unary),

ROW_DEV_NOTUNE("logit_softcap_bf16", "logit_softcap", "elem",
    "cap * tanh(x / cap), the final-logit softcap, a row spread over up to 64 blocks",
    "any extent; contiguous in and out",
    "bf16 in and out, fp32 arithmetic",
    GEN_PRIO_ONLY, cAttnUmt5, gen_rad_logit_softcap, nullptr, nullptr, nullptr, gen_shape_unary),

ROW_DEV_NOTUNE("logit_softcap_f32", "logit_softcap", "elem",
    "cap * tanh(x / cap), the final-logit softcap, a row spread over up to 64 blocks",
    "any extent; contiguous in and out",
    "f32 in and out — the 1.3.0 sampling chain carries the logits as f32 from the gemm",
    GEN_PRIO_ONLY, cF32Row, gen_rad_logit_softcap, nullptr, nullptr, nullptr, gen_shape_unary),

ROW_DEV_NOTUNE("multimax_f32", "multimax", "elem",
    "ERNIE-5.5 piecewise polynomial logit activation, a row spread over up to 64 blocks",
    "any extent; pitched rows, in-place safe",
    "f32 in and out, r/t f32 or bf16 [4]",
    GEN_PRIO_ONLY, cF32Row, gen_rad_multimax, nullptr, nullptr, nullptr, gen_shape_multimax),

ROW_DEV_NOTUNE("multimax_bf16", "multimax", "elem",
    "ERNIE-5.5 piecewise polynomial logit activation, a row spread over up to 64 blocks",
    "any extent; pitched rows, in-place safe",
    "bf16 in and out, fp32 arithmetic, r/t f32 or bf16 [4]",
    GEN_PRIO_ONLY, cAttnUmt5, gen_rad_multimax, nullptr, nullptr, nullptr, gen_shape_multimax),

ROW_DEV_NOTUNE("scale_bf16", "scale", "elem",
    "x * s, s a [1] weight broadcast over the whole extent, grid-strided",
    "any extent; contiguous in and out",
    "bf16 in and out, fp32 arithmetic, s f32 or bf16",
    GEN_PRIO_ONLY, cAttnUmt5, gen_rad_scale, nullptr, nullptr, nullptr, gen_shape_scale),

ROW_DEV_NOTUNE("gemm_nt_f32_bf16", "gemm_nt_f32", "gemm",
    "F32 routing and index gate projection",
    "N<=65536, K<=16384; pitched rows",
    "bf16 input, f32 or bf16 weights, f32 output",
    GEN_PRIO_ONLY, cGemmNtF32, gen_rad_gemm_nt_f32, nullptr, nullptr, nullptr, gen_shape_gemm_nt_f32),

ROW_DEV_NOTUNE("swiglu_step_bf16", "swiglu_step", "elem",
    "SwiGLU clipped after the SiLU",
    "positive finite limit; pitched rows",
    "bf16 in and out, fp32 arithmetic",
    GEN_PRIO_ONLY, cAttnUmt5, gen_rad_swiglu_step, nullptr, nullptr, nullptr, gen_shape_silu_mul),

ROW_DEV_NOTUNE("swiglu_oss_bf16", "swiglu_oss", "elem",
    "GPT-OSS clamped SwiGLU with alpha and up+1",
    "positive finite alpha and limit; pitched rows",
    "bf16 in and out, fp32 arithmetic",
    GEN_PRIO_ONLY, cAttnUmt5, gen_rad_swiglu_oss, nullptr, nullptr, nullptr, gen_shape_silu_mul),

ROW_DEV_NOTUNE("moe_bias_add_bf16", "moe_bias_add", "moe",
    "per-expert bias add over expert-sorted rows",
    "n_expert <= 65536; pitched rows",
    "bf16 y inout, f32 or bf16 bias, i32 expert_offset",
    GEN_PRIO_ONLY, cMoeBiasAdd, gen_rad_moe_bias_add, nullptr, nullptr, nullptr, gen_shape_moe_bias_add),

ROW_DEV_NOTUNE("swiglu_clamped_bf16", "swiglu_clamped", "elem",
    "asymmetrically clipped SwiGLU",
    "positive finite limit; pitched rows",
    "bf16 in and out, fp32 arithmetic",
    GEN_PRIO_ONLY, cAttnUmt5, gen_rad_swiglu_clamped, nullptr, nullptr, nullptr, gen_shape_silu_mul),

ROW_DEV_NOTUNE("silu_mul_bf16", "silu_mul", "elem",
    "silu-gated product over a fused [M, 2n] gate_up",
    "any n; the gate is the first half",
    "bf16 in and out, fp32 arithmetic",
    GEN_PRIO_ONLY, cAttnUmt5, gen_rad_silu_mul, nullptr, nullptr, nullptr, gen_shape_silu_mul),

ROW_DEV_NOTUNE("gelu_mul_bf16", "gelu_mul", "elem",
    "gelu-gated product over a fused [M, 2n] gate_up",
    "any n; the gate is the first half",
    "bf16 in and out, fp32 arithmetic",
    GEN_PRIO_ONLY, cAttnUmt5, gen_rad_gelu_mul, nullptr, nullptr, nullptr, gen_shape_silu_mul),

ROW_DEV_NOTUNE("rope_bf16", "rope", "attn",
    "rotary embedding in place, one thread a rotated pair",
    "any head_dim; rotary_dim even and no wider than head_dim -- the frequency exponent divides by rotary_dim, so a partial rotary is a complete rotation of its own width; neox, mrope (which is neox over one position component) and gptj pairings",
    "bf16 qkv, i32 positions, fp32 angles through the accurate sincosf",
    GEN_PRIO_ONLY, cRopeRow, gen_rad_rope, nullptr, nullptr, nullptr, gen_shape_rope),

ROW_DEV_NOTUNE("rope_rows_bf16", "rope_rows", "attn",
    "rotary embedding in place, one thread a (token, pair) angle, every head turned with it",
    "the rope row's geometry; the per-angle form needs 64 or more rows and 4 or more heads",
    "bf16 qkv, i32 positions, fp32 angles through the accurate sincosf; byte-identical to rope",
    GEN_PRIO_ONLY, cRopeRow, gen_rad_rope_rows, nullptr, nullptr, nullptr, gen_shape_rope),

ROW_DEV_NOTUNE("kv_store_bf16", "kv_store", "attn",
    "scatter k and v into the paged cache, one workgroup a token",
    "cache exactly [n_blocks, kv_heads, block_size, 2*head_dim]; a negative or out-of-range slot stores nothing",
    "bf16 k / v / cache, i32 slot mapping",
    GEN_PRIO_ONLY, cKvStore, gen_rad_kv_store, nullptr, nullptr, nullptr, gen_shape_kv_store),

ROW_DEV_NOTUNE("kv_store_i8", "kv_store", "attn",
    "scatter k and v into a paged int8 cache, one workgroup a token and head",
    "cache exactly [n_blocks, kv_heads, block_size, 2*head_dim+4]; head_dim a multiple of 4, at most 1024; a negative or out-of-range slot stores nothing",
    "bf16 k / v, int8 K and V with one f16 scale each per token and head (the head's absmax / 127), i32 slot mapping",
    GEN_PRIO_ONLY, cKvStoreStreamedI8, gen_rad_kv_store_i8, nullptr, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("kv_store_streamed_i8", "kv_store_streamed", "attn",
    "scatter k and v into the host mirror always and into the ring slot the residency map names",
    "cache exactly [slots, kv_heads, block_size, 2*head_dim+4], mirror [blocks, the same row pitch]; head_dim a multiple of 4, at most 1024; a negative slot stores nothing",
    "bf16 k / v, int8 mirror and ring (kv_store_i8's bytes), i32 slot mapping and residency map",
    GEN_PRIO_ONLY, cKvStoreStreamedI8, gen_rad_kv_store_streamed, nullptr, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("kv_store_streamed_bf16", "kv_store_streamed", "attn",
    "scatter k and v into the host mirror always and into the ring slot the residency map names",
    "cache exactly [slots, kv_heads, block_size, 2*head_dim], mirror [blocks, the same row pitch as bytes]; a negative slot stores nothing",
    "bf16 k / v, bf16 mirror and ring, i32 slot mapping and residency map",
    GEN_PRIO_ONLY, cKvStore, gen_rad_kv_store_streamed, nullptr, nullptr, nullptr, gen_shape_kv_store_streamed),

ROW_DEV_NOTUNE("rmsnorm_kv_store_bf16", "rmsnorm_kv_store", "attn",
    "rmsnorm into y, then scatter its two halves into the paged cache",
    "M >= 1; n = 2*head_dim*n_head_kv; bf16 x/y and f32 gain; bf16, fp8_e4m3 or int8 cache",
    "bf16 x/y, f32 gain, f32 norm reduction; the store row's cache bytes",
    GEN_PRIO_ONLY, cRmsStore, gen_rad_rmsnorm_kv_store, nullptr, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("router_sigmoid_group_topk_f32", "router_sigmoid_group_topk", "moe",
    "group-limited sigmoid correction-bias routing, one wave a row",
    "experts <=512, groups <=32, top_k<=32",
    "f32 logits, bias and weights; i32 ids",
    GEN_PRIO_ONLY, cRouterSigmoidGroup, gen_rad_router_sigmoid_group_topk, nullptr, nullptr, nullptr, gen_shape_router_sigmoid_group_topk),

ROW_DEV_NOTUNE("router_sigmoid_group_topk_scatter_f32", "router_sigmoid_group_topk_scatter", "moe",
    "group-limited sigmoid correction-bias routing, the stable counting sort and the ungated shared gate in one launch",
    "experts <=512, groups <=32, top_k<=32, M*top_k<=1024",
    "f32 logits, bias and weights; i32 ids, sorted slots, offsets and counts; bf16 gate",
    GEN_PRIO_ONLY, cRouterSigmoidGroupScatter, gen_rad_router_sigmoid_group_topk_scatter, nullptr, nullptr, nullptr, gen_shape_router_sigmoid_group_topk_scatter, nullptr, gen_fuse_router_sigmoid_group_topk_scatter),

ROW_DEV_NOTUNE("router_sigmoid_topk_f32", "router_sigmoid_topk", "moe",
    "sigmoid correction-bias routing",
    "single group, experts <=512, top_k<=32",
    "f32 logits, bias and weights; i32 ids",
    GEN_PRIO_ONLY, cRouterSigmoid, gen_rad_router_sigmoid_topk, nullptr, nullptr, nullptr, gen_shape_router_sigmoid_topk),

ROW_DEV_NOTUNE("router_ernie_topk_f32", "router_ernie_topk", "moe",
    "ERNIE-5.5 dual-sigmoid split-feature routing with per-expert F32 scales",
    "experts <=512, top_k<=32",
    "f32 logits [M, 2*n_expert], f32 bias/scale [n_expert] and weights [M, k]; i32 ids",
    GEN_PRIO_ONLY, cRouterSigmoid, gen_rad_router_ernie_topk, nullptr, nullptr, nullptr, gen_shape_router_ernie_topk),

ROW_DEV_NOTUNE("router_ernie_topk_scatter_f32", "router_ernie_topk_scatter", "moe",
    "ERNIE-5.5 dual-sigmoid routing and stable counting sort in one launch",
    "experts <=512, top_k<=32, M*top_k<=1024",
    "f32 logits/bias/scale/weights; i32 ids, sorted slots, offsets and counts",
    GEN_PRIO_ONLY, cRouterSigmoidScatter, gen_rad_router_ernie_topk_scatter, nullptr, nullptr, nullptr, gen_shape_router_ernie_topk_scatter, nullptr, gen_fuse_router_ernie_topk_scatter),

ROW_DEV_NOTUNE("router_sigmoid_topk_scatter_f32", "router_sigmoid_topk_scatter", "moe",
    "sigmoid correction-bias routing, the stable counting sort and the ungated shared gate in one launch",
    "single group, experts <=512, top_k<=32, M*top_k<=1024",
    "f32 logits, bias and weights; i32 ids, sorted slots, offsets and counts; bf16 gate",
    GEN_PRIO_ONLY, cRouterSigmoidScatter, gen_rad_router_sigmoid_topk_scatter, nullptr, nullptr, nullptr, gen_shape_router_sigmoid_topk_scatter, nullptr, gen_fuse_router_sigmoid_topk_scatter),

ROW_DEV_NOTUNE("router_topk_bf16", "router_topk", "moe",
    "softmax over a row of expert logits and the exact top-k of it, one wave a row",
    "n_expert <= 512, top_k <= min(n_expert, 32); bf16 logits and weights, i32 ids",
    "bf16 in, bf16 weights + i32 expert ids out",
    GEN_PRIO_ONLY, cRouterTopK, gen_rad_router_topk, nullptr, nullptr, nullptr, gen_shape_router_topk),

ROW_DEV_NOTUNE("router_topk_scatter_bf16", "router_topk_scatter", "moe",
    "the router's top-k and the stable counting sort that follows it, in one launch",
    "n_expert <= 512, top_k <= min(n_expert, 32), and M*top_k <= 1024 so the sort is the single-workgroup form; bf16 logits and weights, i32 everything else",
    "bf16 in, bf16 weights + i32 ids, sorted slots, offsets and counts out",
    GEN_PRIO_ONLY, cRouterTopK, gen_rad_router_topk_scatter, nullptr, nullptr, nullptr, gen_shape_router_topk_scatter),

ROW_DEV_NOTUNE("logit_rerank_i8", "logit_rerank", "select",
    "logit_rerank over an INT8 head: the same candidates rescored against logits_gemm_i8's rows",
    "logit_rerank's: any M, R <= 32, bf16 x and the i8 lm_head plane logits_gemm_i8 stores",
    D_4,
    GEN_PRIO_ONLY, cLogitRerank, gen_rad_logit_rerank_i8, nullptr, gen_rad_layout_i8_logits, gen_rad_relayout_i8_logits, nullptr, gen_rad_unrelayout_i8_logits),

ROW_DEV_NOTUNE("logit_rerank_iqr", "logit_rerank", "select",
    "logit_rerank over an IQR head: the same candidates rescored against logits_gemm_iqr's rows",
    "logit_rerank's: any M, R <= 32, bf16 x and the IQR lm_head rows logits_gemm_iqr stores",
    D_4,
    GEN_PRIO_ONLY, cLogitRerank, gen_rad_logit_rerank_iqr, nullptr, gen_rad_layout_iqr_logits, gen_rad_relayout_iqr_logits, nullptr, gen_rad_unrelayout_iqr_logits),

ROW_DEV_NOTUNE("logit_rerank_bf16", "logit_rerank", "select",
    "logit_rerank over a plain bf16 head: the same candidates rescored against logits_gemm_bf16's rows",
    "logit_rerank's: any M, R <= 32, bf16 x and the bf16 lm_head as stored, [n_vocab][n_embd]",
    D_4,
    GEN_PRIO_ONLY, cLogitRerank, gen_rad_logit_rerank_bf16, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("gram_accum", "gram_accum", "quant",
    "h += x^T x over an E4M3 or int8 activation, in f32 -- the Gram matrix a GPTQ packer needs",
    "n a multiple of 4 and group 128, because a 64-wide output tile must lie inside one scale group; any M, and the accumulator is READ as well as written",
    "E4M3 (dtype fp8a8) or int8 (i8a8) plus an f32 scale per (row, 128 columns) in; an f32 [n][n] accumulator in and out",
    GEN_PRIO_ONLY, cGramAccum, gen_rad_gram_accum, nullptr, nullptr, nullptr, gen_shape_gram_accum),

ROW_DEV_NOTUNE("qkv_norm_rope_bf16", "qkv_norm_rope", "attn",
    "per-head RMS norms of separate q and k projections, the weightless norm of v (or of the raw k), and the rotary of q and k, in place, in one dispatch",
    "head_dim 256 or 512; neox, `rotary` or `head` ladder, one position component, no YaRN; one workgroup a (token, head), a thread a channel",
    "bf16 q/k/v and gains (or f32 gains), i32 positions; byte-identical to rmsnorm_p + rmsnorm x2 + rope x2, each norm taken by its standalone kernel's partition",
    GEN_PRIO_ONLY, cQkvNormRope, gen_rad_qkv_norm_rope, nullptr, nullptr, nullptr, gen_shape_qkv_norm_rope),

ROW_DEV_NOTUNE("qkv_norm_rope_h128_bf16", "qkv_norm_rope", "attn",
    "per-head RMS norms of separate q and k projections, the weightless norm of v unless v_norm is 0, and the rotary of q and k, in place, in one dispatch",
    "head_dim 128; neox, `rotary` or `head` ladder, one position component, no YaRN; one workgroup a (token, head), a thread a channel",
    "bf16 q/k/v and gains (or f32 gains), i32 positions; byte-identical to [rmsnorm_p +] rmsnorm x2 + rope x2, each norm taken by its standalone kernel's partition",
    GEN_PRIO_ONLY, cQkvNormRopeH128, gen_rad_qkv_norm_rope),

ROW_DEV_NOTUNE("qkv_norm_rope_kv_store_i8", "qkv_norm_rope_kv_store", "attn",
    "qkv_norm_rope, and kv_store into an int8 paged cache from the same launch",
    "qkv_norm_rope's shapes at head_dim 128, 256 or 512; cache exactly [n_blocks, n_head_kv, block_size, 2*head_dim+4], one slot a row; a negative or out-of-range slot stores nothing",
    "bf16 q/k/v and gains (or f32 gains), i32 positions and slots, int8 K and V with one f16 scale each per token and head; byte-identical to qkv_norm_rope + kv_store_i8",
    GEN_PRIO_ONLY, cQkvNormRopeKvI8, gen_rad_qkv_norm_rope_kv_store, nullptr, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("qkv_norm_rope_kv_store_bf16", "qkv_norm_rope_kv_store", "attn",
    "qkv_norm_rope, and kv_store into a bf16 paged cache from the same launch",
    "qkv_norm_rope's shapes; cache exactly [n_blocks, n_head_kv, block_size, 2*head_dim], one slot a row; a negative or out-of-range slot stores nothing",
    "bf16 q/k/v, gains, cache; i32 positions and slots; byte-identical to qkv_norm_rope + kv_store_bf16",
    GEN_PRIO_ONLY, cQkvNormRopeKvBf16, gen_rad_qkv_norm_rope_kv_store, nullptr, nullptr, nullptr, gen_shape_qkv_norm_rope_kv_store, nullptr, gen_fuse_qkv_norm_rope_kv_store),

ROW_DEV_NOTUNE("qkv_norm_rope_kv_store_h128_bf16", "qkv_norm_rope_kv_store", "attn",
    "per-head q/k RMS norms, NeoX rotary and BF16 paged KV store in one dispatch",
    "head_dim 128; separate bf16 q/k/v, v_norm 0 or 1, optional weightless gains, q_mult, YaRN; cache [n_blocks, n_head_kv, block_size, 256]",
    "bf16 activations and cache, optional bf16 or f32 gains, i32 positions and slots; byte-identical to qkv_norm_rope + kv_store_bf16, with each norm rounded before rotary",
    GEN_PRIO_ONLY, cQkvNormRopeKvH128Bf16, gen_rad_qkv_norm_rope_kv_store, nullptr, nullptr, nullptr, gen_shape_qkv_norm_rope_kv_store, nullptr, gen_fuse_qkv_norm_rope_kv_store),

ROW_DEV_NOTUNE("add_rmsnorm_bf16", "add_rmsnorm", "norm",
    "x += a, then the root-mean-square norm of the x written, one workgroup a row as rmsnorm_bf16",
    "any n; rmsnorm_bf16's width and column partition, so the sum of squares folds as it does",
    "bf16 x / a / y, f32 or bf16 gain, fp32 reduction; byte-identical to add_bf16 + rmsnorm_bf16",
    GEN_PRIO_ONLY, cLoopCtlBlend, gen_rad_add_rmsnorm, nullptr, nullptr, nullptr, gen_shape_add_rmsnorm, nullptr, gen_fuse_add_rmsnorm),

ROW_DEV_NOTUNE("qk_norm_rope_gate", "qk_norm_rope_gate", "attn",
    "the gated-attention QKV preamble in one pass: split [q|gate] per head, QK RMS norm over the head, partial NeoX RoPE and the gate copy",
    "head_dim 64, 128 or 256; rotary_dim even and <= head_dim, with rotary_dim/2 a power-of-two multiple of head_dim/32 so the RoPE pair is one shuffle; NeoX style; bf16; n_head may be 0, which is the K-only form and serves an input with no gate interleaved",
    "bf16 in and out; the norm output is rounded to bf16 before the rotation, as the unfused reference does by storing it",
    GEN_PRIO_ONLY, cQkNormRopeGate, gen_rad_qk_norm_rope_gate, nullptr, nullptr, nullptr, gen_shape_qk_norm_rope_gate),

ROW_DEV_NOTUNE("qk_norm_rope_gate_kv_store_streamed_i8", "qk_norm_rope_gate_kv_store_streamed", "attn",
    D_0,
    "qk_norm_rope_gate's shapes; cache exactly [slots, kv_heads, block_size, 2*head_dim+4], mirror [blocks, the same row pitch], one slot a row; a negative slot stores nothing",
    "bf16 in and out, int8 mirror and ring (kv_store_i8's bytes), i32 slot mapping and residency map",
    GEN_PRIO_ONLY, cQkNormRopeGateKvStreamedI8, gen_rad_qk_norm_rope_gate_kv_store_streamed, nullptr, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("qk_norm_rope_gate_kv_store_streamed_bf16", "qk_norm_rope_gate_kv_store_streamed", "attn",
    D_0,
    "qk_norm_rope_gate's shapes; cache exactly [slots, kv_heads, block_size, 2*head_dim], mirror [blocks, the same row pitch as bytes], one slot a row; a negative slot stores nothing",
    "bf16 in and out, bf16 mirror and ring, i32 slot mapping and residency map",
    GEN_PRIO_ONLY, cQkNormRopeGateKvStreamedBf16, gen_rad_qk_norm_rope_gate_kv_store_streamed, nullptr, nullptr, nullptr, gen_shape_qk_norm_rope_gate_kv_store_streamed, nullptr, gen_fuse_qk_norm_rope_gate_kv_store_streamed),

ROW_DEV_NOTUNE("qk_norm_rope_gate_kv_store_i8", "qk_norm_rope_gate_kv_store", "attn",
    "qk_norm_rope_gate, and kv_store into an int8 paged cache from the same launch",
    "qk_norm_rope_gate's shapes; cache exactly [n_blocks, kv_heads, block_size, 2*head_dim+4], one slot a row; a negative or out-of-range slot stores nothing",
    "bf16 in and out, int8 K and V with f16 scales, i32 slot mapping; kv_store_i8's bytes",
    GEN_PRIO_ONLY, cQkNormRopeGateKvStreamedI8, gen_rad_qk_norm_rope_gate_kv_store, nullptr, nullptr, nullptr, nullptr),

ROW_DEV_NOTUNE("qk_norm_rope_gate_kv_store_bf16", "qk_norm_rope_gate_kv_store", "attn",
    "qk_norm_rope_gate, and kv_store into a bf16 paged cache from the same launch",
    "qk_norm_rope_gate's shapes; cache exactly [n_blocks, kv_heads, block_size, 2*head_dim] and one slot a row; a negative or out-of-range slot stores nothing",
    "bf16 in and out, bf16 cache, i32 slot mapping",
    GEN_PRIO_ONLY, cQkNormRopeGateKvStreamedBf16, gen_rad_qk_norm_rope_gate_kv_store, nullptr, nullptr, nullptr, gen_shape_qk_norm_rope_gate_kv_store, nullptr, gen_fuse_qk_norm_rope_gate_kv_store),

ROW_DEV_NOTUNE("rope_table_f32", "rope_table", "attn",
    "the cos/sin plane the fused prologue reads, at each position's own row",
    "rot even and >= 2; the table is [max_ctx, rot] and only the rows `positions` names are written, so a row nothing addresses keeps whatever it held; a negative position writes nothing",
    "f32 or bf16 table, i32 or i64 positions; the angles are rope_bf16's exactly",
    GEN_PRIO_ONLY, cRopeTable, gen_rad_rope_table, nullptr, nullptr, nullptr, gen_shape_rope_table),

ROW_DEV_NOTUNE("group_norm", "group_norm", "norm",
    "GroupNorm over all rows in three launches: per-part (count, mean, M2), their merge to mean and rstd, then the affine, modulation and SiLU a thread an 8-, 4-, 2- or 1-channel chunk",
    "n % 8 == 0 up to 8192, groups <= 256, M n / groups < 2^31; row pitches honoured, y may alias x",
    "bf16 or f32 rows, bf16 or f32 gain, bias and modulation, f32 statistics",
    GEN_PRIO_ONLY, cGroupNorm, gen_rad_group_norm),

ROW_DEV_NOTUNE("tconv_dw_bf16", "tconv_dw", "conv",
    "a depthwise convolution along the frames: a thread an 8-channel chunk of a frame position, the 5-frame window in registers over every frame",
    "k = 5, n % 8 == 0, row pitches honoured",
    "bf16 voxels, weight and bias, fp32 accumulate",
    GEN_PRIO_ONLY, cTconvDw, gen_rad_tconv_dw),

ROW_DEV_NOTUNE("resize_bilinear", "resize_bilinear", "elem",
    "torch's per-frame bilinear resize at a size: a thread an 8-channel chunk of an output voxel",
    "n % 8 == 0, any sizes, row pitches honoured",
    "bf16 or f32 voxels, f32 arithmetic",
    GEN_PRIO_ONLY, cResizeBil, gen_rad_resize_bilinear),

ROW_DEV_NOTUNE("patch_fold_f32", "patch_fold", "elem",
    "voxel rows folded to normalised patch rows, the geometry read on the device",
    "C <= 64, row pitches honoured",
    "bf16 or f32 voxels, f32 patch rows",
    GEN_PRIO_ONLY, cPatchFold, gen_rad_patch_fold),

ROW_DEV_NOTUNE("flow_renoise_f32", "flow_renoise", "elem",
    "a clean latent re-noised to sigma from a fresh normal stream: a thread a value",
    "any M and n, row pitches honoured",
    "f32 latent and sigma, u32 seed words",
    GEN_PRIO_ONLY, cF32Row, gen_rad_flow_renoise),

ROW_DEV_NOTUNE("cond_aug_f32", "cond_aug", "elem",
    "condition rows blended with fresh noise at the declared aug: a thread a value",
    "any M and n, row pitches honoured",
    "f32 rows, u32 seed words",
    GEN_PRIO_ONLY, cF32Row, gen_rad_cond_aug),

/* ---- the image filters' (upscalers') ops, gen_filter.hip */
ROW_DEV_NOTUNE("add_scaled", "add_scaled", "elem",
    "a + alpha b, one rounding (ESRGAN's residuals)",
    "any M and n, row pitches honoured",
    "bf16 a, b and y, or f32 all three",
    GEN_PRIO_ONLY, cFiltElem, gen_rad_add_scaled),
ROW_DEV_NOTUNE("max_pool_nhwc", "max_pool_nhwc", "elem",
    "ceil-mode k x k window maxima of an image, a thread an output element",
    "any cin, k and stride, x's and y's row pitches honoured",
    "bf16 or f32 x and y (one dtype)",
    GEN_PRIO_ONLY, cPoolRows, gen_rad_max_pool_nhwc),
ROW_DEV_NOTUNE("pixel_unshuffle", "pixel_unshuffle", "elem",
    "space to depth in torch's channel order",
    "any C and r dividing the image, x's row pitch honoured",
    "bf16 or f32 x and y",
    GEN_PRIO_ONLY, cUnshuffle, gen_rad_pixel_unshuffle),
ROW_DEV_NOTUNE("pixel_shuffle", "pixel_shuffle", "elem",
    "depth to space in torch's order, + a residual",
    "any C and r, x's and res's row pitches honoured",
    "bf16 or f32 x, res and y",
    GEN_PRIO_ONLY, cUnshuffle, gen_rad_pixel_shuffle),
ROW_DEV_NOTUNE("wavelet_blur", "wavelet_blur", "conv",
    "one level of StableSR's wavelet blur (SeedVR2's colour fix)",
    "any n and frame size, row pitches honoured, geom read on the card",
    "bf16 or f32 x and y",
    GEN_PRIO_ONLY, cWaveletBlur, gen_rad_wavelet_blur),
ROW_DEV_NOTUNE("conv2d_dw_bf16", "conv2d_dw", "conv",
    "depthwise k x k over row-held pixels, gelu, gate (DAT)",
    "any n, width and odd k; x's, g's and y's row pitches honoured",
    "bf16 x, g and y; bf16 or f32 w and b",
    GEN_PRIO_ONLY, cConv2dDw, gen_rad_conv2d_dw),
ROW_DEV_NOTUNE("attn_swin_bf16", "attn_swin", "attn",
    "shifted-window attention, position-bias table (DAT): a workgroup a (window, head), a thread a query",
    "head_dim <= 64, the window's K and V within 64 KiB of LDS; row pitches honoured",
    "bf16 q, k, v and out; bf16 or f32 bias",
    GEN_PRIO_ONLY, cAttnSwin, gen_rad_attn_swin),
ROW_DEV_NOTUNE("attn_xca_map_bf16", "attn_xca_map", "attn",
    "channel attention's map, a workgroup a channel row, 32-lane sums met in LDS",
    "head_dim <= 64; q's and k's row pitches honoured",
    "bf16 q and k; bf16 or f32 temp; f32 A",
    GEN_PRIO_ONLY, cXca, gen_rad_attn_xca_map),
ROW_DEV_NOTUNE("attn_xca_apply_bf16", "attn_xca_apply", "attn",
    "channel attention's map applied",
    "n_head head_dim^2 <= 16384; row pitches honoured",
    "f32 A; bf16 v and out",
    GEN_PRIO_ONLY, cXca, gen_rad_attn_xca_apply),
ROW_DEV_NOTUNE("gate_mix_bf16", "gate_mix", "elem",
    "a gc[col] + b gr[row], one rounding (DAT)",
    "any M and n, row pitches honoured",
    "bf16 throughout",
    GEN_PRIO_ONLY, cGateMix, gen_rad_gate_mix),

ROW_DEV_NOTUNE("swiglu_clamped_quant_fp8", "swiglu_clamped_quant_fp8", "quant",
    "asymmetrically clipped SwiGLU and the fp8 activation quantiser in one pass",
    "positive finite limit; n a multiple of 4; the gated operand is [M][2n], gate then up; group 128; pitched rows",
    "bf16 in, E4M3 out with an f32 scale per (row, 128 columns) and an optional bf16 out; the codes are taken over the BF16-ROUNDED product",
    GEN_PRIO_ONLY, cSwigluClampedQuant, gen_rad_swiglu_clamped_quant_fp8, nullptr, nullptr, nullptr, gen_shape_gated_quant_fp8, nullptr, gen_fuse_swiglu_clamped_quant_fp8),

ROW_DEV_NOTUNE("logit_rerank", "logit_rerank", "select",
    "R candidates a row rescored exactly against the full-precision head",
    "any M, R <= 32, bf16 x and the E4M3 lm_head plane logits_gemm_fp8 stores; one block a row with the waves spread over the candidates, one launch, no scratch",
    D_4,
    GEN_PRIO_ONLY, cLogitRerank, gen_rad_logit_rerank, nullptr, gen_rad_layout_fp8_logits, gen_rad_relayout_fp8_logits, nullptr, gen_rad_unrelayout_fp8_logits),

ROW_DEV_NOTUNE("gram_accum_bf16", "gram_accum", "quant",
    "h += x^T x over a plain bf16 activation, in f32 -- the Gram matrix of an unquantised GEMM's input, which a model served at bf16 records",
    "n a multiple of 4; any M, and the accumulator is READ as well as written",
    "bf16 in, no scale operand; an f32 [n][n] accumulator in and out",
    GEN_PRIO_ONLY, cGramAccumBf16, gen_rad_gram_accum_bf16, nullptr, nullptr, nullptr, gen_shape_gram_accum),

ROW_DEV_NOTUNE("qkv_norm_rope_kv_store_fp8", "qkv_norm_rope_kv_store", "attn",
    "qkv_norm_rope, and kv_store into an E4M3 paged cache from the same launch",
    "qkv_norm_rope's shapes; cache exactly [n_blocks, n_head_kv, block_size, 2*head_dim], one slot a row; a negative or out-of-range slot stores nothing",
    "bf16 q/k/v and gains (or f32 gains), i32 positions and slots, fp8-e4m3 cache, scalar k_scale / v_scale descales; byte-identical to qkv_norm_rope + kv_store_fp8",
    GEN_PRIO_ONLY, cQkvNormRopeKv, gen_rad_qkv_norm_rope_kv_store, nullptr, nullptr, nullptr, gen_shape_qkv_norm_rope_kv_store, nullptr, gen_fuse_qkv_norm_rope_kv_store),

ROW_DEV_NOTUNE("qk_norm_rope_gate_kv_store_fp8", "qk_norm_rope_gate_kv_store", "attn",
    "qk_norm_rope_gate, and kv_store into an E4M3 paged cache from the same launch",
    "qk_norm_rope_gate's shapes; cache exactly [n_blocks, kv_heads, block_size, 2*head_dim] and one slot a row; a negative or out-of-range slot stores nothing",
    "bf16 in and out, fp8-e4m3 cache, i32 slot mapping, scalar k_scale / v_scale descales",
    GEN_PRIO_ONLY, cQkNormRopeGateKv, gen_rad_qk_norm_rope_gate_kv_store, nullptr, nullptr, nullptr, gen_shape_qk_norm_rope_gate_kv_store, nullptr, gen_fuse_qk_norm_rope_gate_kv_store),

ROW_DEV_NOTUNE("qk_norm_rope_gate_kv_store_streamed_fp8", "qk_norm_rope_gate_kv_store_streamed", "attn",
    D_0,
    "qk_norm_rope_gate's shapes; cache exactly [slots, kv_heads, block_size, 2*head_dim], mirror [blocks, the same row pitch], one slot a row; a negative slot stores nothing",
    "bf16 in and out, E4M3 mirror and ring, i32 slot mapping and residency map, scalar descales",
    GEN_PRIO_ONLY, cQkNormRopeGateKv, gen_rad_qk_norm_rope_gate_kv_store_streamed, nullptr, nullptr, nullptr, gen_shape_qk_norm_rope_gate_kv_store_streamed, nullptr, gen_fuse_qk_norm_rope_gate_kv_store_streamed),

ROW_DEV_NOTUNE("kv_store_f16", "kv_store", "attn",
    "K and V into a paged cache at the slot mapping, bf16 to f16",
    "any head_dim and block size; a wave a (token, head) pair",
    "bf16 k and v, i32 slot mapping, f16 cache",
    GEN_PRIO_ONLY, cKvF16, gen_rad_kv_store, nullptr, nullptr, nullptr, gen_shape_kv_store),

ROW_DEV_NOTUNE("kv_store_fp8", "kv_store", "attn",
    "K and V into a paged cache at the slot mapping, encoding E4M3 with the store's scale",
    "any head_dim and block size; a wave a (token, head) pair; the scale divides before the encode",
    "bf16 k and v, i32 slot mapping, fp8_e4m3 cache",
    GEN_PRIO_ONLY, cKvFp8, gen_rad_kv_store, nullptr, nullptr, nullptr, gen_shape_kv_store),

ROW_DEV_NOTUNE("norm_add_norm_bf16", "norm_add_norm", "norm",
    "post-norm, residual add, next pre-norm: one block a row, rounding where the chain rounds",
    "n <= 6144, any M, row pitches honoured",
    "bf16 activations, f32 gains",
    GEN_PRIO_ONLY, cNormJoin, gen_rad_norm_add_norm_bf16),

ROW_DEV_NOTUNE("norm_add_norm_route_bf16", "norm_add_norm_route", "norm",
    "norm_add_norm, and the routed arm's router input and fp8 expert input from the same norm",
    "n <= 6144 in whole 128-column groups, any M, row pitches honoured",
    "bf16 activations, f32 gains; E4M3 codes with an f32 scale a 128 columns",
    GEN_PRIO_ONLY, cNormJoinRoute, gen_rad_norm_add_norm_route_bf16),

ROW_DEV_NOTUNE("norm_add_norm_route_i8g_bf16", "norm_add_norm_route_i8g", "norm",
    "norm_add_norm, and the routed arm's router input and rotated int8 expert input from the same norm",
    "n <= 6144 in whole 128-column groups, any M, row pitches honoured",
    "bf16 activations, f32 gains; int8 codes in the 128-wide Hadamard domain with an f32 scale a 128 columns",
    GEN_PRIO_ONLY, cNormJoinRoute, gen_rad_norm_add_norm_route_i8g_bf16),

ROW_DEV_NOTUNE("join_add_scale_bf16", "join_add_scale", "norm",
    "two arms' post-norms, sum, norm, residual add, layer scalar: one block a row",
    "n <= 6144, any M, row pitches honoured",
    "bf16 activations, f32 gains, bf16 scalar",
    GEN_PRIO_ONLY, cNormJoin, gen_rad_join_add_scale_bf16),
};
#undef ROW_DEV_NOTUNE
#undef ROW_DEV
#undef D_0
#undef D_1
#undef D_2
#undef D_3
#undef D_4
#undef D_5
#undef D_6
#undef D_7
#undef D_8


static const RadPluginInfo kInfo = {
    RAD_PLUGIN_KERNEL,
    "libgeneric",
    "0.1.0",
    "hardware-neutral GPU kernels shared across AMD GPU architectures",
    GEN_BUILD_TARGET,
};

static const RadKernelSchemaSubset& gen_schemas(void) {
    static const RadKernelSchemaSubset sub =
        rad_build_kernel_schema_subset(kRows, NELEM(kRows));
    return sub;
}

extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) { return &kInfo; }
extern "C" int rad_plugin_generic(void) { return 1; }
extern "C" int rad_kernel_count(void) { return NELEM(kRows); }
extern "C" const RadKernelInfo* rad_kernel_at(int i) {
    return (i >= 0 && i < NELEM(kRows)) ? &kRows[i] : nullptr;
}
extern "C" int rad_kernel_schema_count(void) { return gen_schemas().count; }
extern "C" const RadOpSchema* rad_kernel_schema_at(int i) {
    const RadKernelSchemaSubset& sub = gen_schemas();
    return (i >= 0 && i < sub.count) ? sub.items[i] : nullptr;
}

extern "C" int rad_kernel_chain(int i) {
    if (i < 0 || i >= NELEM(kRows)) return 0;
    const char* n = kRows[i].name;
    static const char* const kChained[] = {
        "ple_gate_bf16",
        "ngram_ids_i32",
        "ngram_hint_i32",
        "qsa_work_bf16",
        "qsa_tail_store_bf16",
        "qsa_block_key_bf16",
        "quant_act_i8",
        "dflash_conv_t2_g16_bf16",
        "dflash_conv_t4_g16_bf16",
        "dflash_select_bf16",
        "dflash_tree_bf16",
        "situ_mul_bf16",
        "attn_res_mix_bf16",
        "ple_conv_bf16",
        "ple_conv_bias_bf16",
        "sconv_res_bf16",
        "sconv_res_add_bf16",
        "l2_clip_bf16",
        "fsq_tanh_round_bf16",
        "fsq_tanh_round_f32",
        "cfg_zero_euler_bf16",
        "cfg_zero_euler_f32",
        "act_mul_bf16",
        "gelu_mul_quant_i8",
        "gelu_mul_quant_i8g",
        "sample_temp_f32",
        "sample_topk_f32",
        "sample_merge_topk_f32",
        "sample_pick_f32",
        "qsa_select_i32",
        "rowtopk_bf16",
        "rowtopk_merge",
        "add_bf16",
        "add_f32",
        "add_rmsnorm_bf16",
        "cast_bf16",
        "cast_bf16_f32",
        "cast_f32_bf16",
        "embed_lookup_bf16",
        "embed_lookup_q_bf16",
        "gather_rows_bf16",
        "gdn_gated_rmsnorm_h128_bf16",
        "gelu_mul_bf16",
        "gemm_nt_f32_bf16",
        "kda_update_k128_v128_bf16",
        "kv_store_bf16",
        "kv_store_i8",
        "layernorm_bf16",
        "logit_rerank_i8",
        "logit_rerank_iqr",
        "logit_softcap_bf16",
        "logit_softcap_f32",
        "mhc_pre_bf16",
        "mhc_pre_rmsnorm_had_quant_i8g",
        "mhc_post_bf16",
        "mul_bf16",
        "mul_weight_bf16",
        "multimax_bf16",
        "multimax_f32",
        "qk_norm_rope_gate",
        "qk_norm_rope_gate_kv_store_bf16",
        "qk_norm_rope_gate_kv_store_i8",
        "qkv_norm_rope_bf16",
        "qkv_norm_rope_h128_bf16",
        "qkv_norm_rope_kv_store_bf16",
        "qkv_norm_rope_kv_store_fp8",
        "qkv_norm_rope_kv_store_h128_bf16",
        "qkv_norm_rope_kv_store_i8",
        "rmsnorm_bf16",
        "rmsnorm_p_bf16",
        "rope_bf16",
        "rope_table_f32",
        "router_ernie_topk_f32",
        "router_ernie_topk_scatter_f32",
        "router_sigmoid_group_topk_scatter_f32",
        "router_sigmoid_topk_f32",
        "router_sigmoid_topk_scatter_f32",
        "router_topk_bf16",
        "router_topk_scatter_bf16",
        "gdn_conv_update_w4_h128_bf16",
        "norm_add_norm_bf16",
        "norm_add_norm_route_bf16",
        "norm_add_norm_route_i8g_bf16",
        "join_add_scale_bf16",
        "dsa_query_fp8",
        "dsa_pool_fp8",
        "sigmoid_bf16",
        "silu_mul_bf16",
        "ssd_update_n128_bf16",
        "swiglu_clamped_quant_fp8",
    };
    for (int k = 0; k < NELEM(kChained); ++k)
        if (!strcmp(n, kChained[k])) return 2;
    /* DeepSeek V4.1's decode pass, behind its opt-in (RADIANCE_DS41_CHAIN=1, deepseek41.cpp), as
     * libr4d's kChainedDs41Shared: rows other plugins issue too, not yet measured chained in their steps.
     * shortcut: an environment gate, move the rows into kChained once every plugin issuing them is measured. */
    static const bool ds41 = [] {
        const char* s = std::getenv("RADIANCE_DS41_CHAIN");
        return s && !strcmp(s, "1");
    }();
    if (ds41 && (!strcmp(n, "mhc_contract_bf16") || !strcmp(n, "swiglu_clamped_bf16"))) return 2;
    return 0;
}
