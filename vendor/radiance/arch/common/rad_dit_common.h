/* Shared declaration and issue helpers for image/video DiT generator plugins. */
#pragma once

#include "rad_arch.h"
#include "rad_linear.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <initializer_list>

namespace rad {
namespace arch {

/* A bf16 linear without a bias, read whole on every rank. */
inline rad_op dit_dense(RadBuilder* b, Names& nm, const char* dn, const char* src,
                        int64_t N, int64_t K, int64_t rows, rad_buf in, rad_buf out,
                        rad_weight* w, int access, int group) {
    *w = wcopy(b, nm.f("%s.weight", dn), nm.ckpt("%s.weight", src), RAD_BF16, { N, K },
               access, group);
    if (!*w) return 0;
    return gemm_op(b, rows, N, K, *w, in, out);
}

/* A bf16 linear with a bias, read whole on every rank. */
inline rad_op dit_dense_bias(RadBuilder* b, Names& nm, const char* dn, const char* src,
                             int64_t N, int64_t K, int64_t rows, rad_buf in, rad_buf out,
                             rad_weight* w, rad_weight* bias, int access, int group) {
    *w = wcopy(b, nm.f("%s.weight", dn), nm.ckpt("%s.weight", src), RAD_BF16, { N, K },
               access, group);
    *bias = wcopy(b, nm.f("%s.bias", dn), nm.ckpt("%s.bias", src), RAD_BF16, { N },
                  access, group);
    if (!*w || !*bias) return 0;
    return gemm_bias_op(b, rows, N, K, *w, *bias, in, out);
}

/* Constant bf16 fill of `rows` x `n` into `out`. */
inline rad_op dit_fill(RadBuilder* b, int64_t rows, int64_t n, double value, rad_buf out) {
    return rw(b, RAD_OP(b, "fill",
                        RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n),
                                   RAD_STR("dtype", "bf16"), RAD_F64("value", value)),
                        RAD_NOWEIGHTS),
              {}, { out });
}

/* RMSNorm over `rows` rows of `n`, bf16, with optional zero-centred gain offset `wadd`. */
inline rad_op dit_rmsnorm(RadBuilder* b, int64_t rows, int64_t n, double eps, rad_weight w,
                          rad_buf in, rad_buf out, double wadd = 0.0) {
    rad_op op = wadd != 0.0
        ? RAD_OP(b, "rmsnorm",
                 RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n), RAD_F64("eps", eps),
                            RAD_STR("dtype", "bf16"), RAD_F64("wadd", wadd)),
                 RAD_WEIGHTS(w))
        : RAD_OP(b, "rmsnorm",
                 RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n), RAD_F64("eps", eps),
                            RAD_STR("dtype", "bf16")),
                 RAD_WEIGHTS(w));
    return rw(b, op, { in }, { out });
}

/* Gated residual add (`gate_add`), bf16, with optional `act` ("none" or nullptr for default). */
inline rad_op dit_gate_add(RadBuilder* b, int64_t rows, int64_t n, const char* act,
                           std::initializer_list<rad_buf> reads, rad_buf out) {
    rad_op op = act
        ? RAD_OP(b, "gate_add",
                 RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n),
                            RAD_STR("dtype", "bf16"), RAD_STR("act", act)),
                 RAD_NOWEIGHTS)
        : RAD_OP(b, "gate_add",
                 RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n),
                            RAD_STR("dtype", "bf16")),
                 RAD_NOWEIGHTS);
    return rw(b, op, reads, { out });
}

inline rad_op dit_cu_repeat(RadBuilder* b, int64_t mult, rad_buf out) {
    return rw(b, RAD_OP(b, "cu_repeat",
                        RAD_PARAMS(RAD_RANGE("M", 1, 2), RAD_INT("mult", mult)),
                        RAD_NOWEIGHTS),
              {}, { out });
}

inline rad_op dit_to_rgba8(RadBuilder* b, int64_t px, int64_t ch, rad_buf in, rad_buf out) {
    return rw(b, RAD_OP(b, "to_rgba8",
                        RAD_PARAMS(RAD_RANGE("M", 1, px), RAD_INT("n", ch),
                                   RAD_STR("dtype", "bf16")),
                        RAD_NOWEIGHTS),
              { in }, { out });
}

inline rad_op dit_d2s_unpack(RadBuilder* b, int64_t rows, int64_t cin, int64_t cout,
                             rad_buf in, rad_buf out) {
    return rw(b, RAD_OP(b, "d2s_add",
                        RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("cin", cin),
                                   RAD_INT("cout", cout), RAD_INT("ft", 1),
                                   RAD_STR("dtype", "bf16")),
                        RAD_NOWEIGHTS),
              { in, out }, { out });
}

inline rad_op dit_s2d_pack(RadBuilder* b, int64_t rows, int64_t cin, int64_t cout,
                           rad_buf in, rad_buf out) {
    return rw(b, RAD_OP(b, "s2d_avg_add",
                        RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("cin", cin),
                                   RAD_INT("cout", cout), RAD_INT("ft", 1),
                                   RAD_STR("dtype", "bf16")),
                        RAD_NOWEIGHTS),
              { in, out }, { out });
}

/* `b_inp`, the lanes' picture latents (RAD_GEN_COND_INIT), starts an image from its picture. */
inline rad_op dit_randn_lanes(RadBuilder* b, int64_t rows, int64_t C, int64_t stride,
                              rad_buf b_state, rad_buf b_inp = 0, const char* dtype = "bf16") {
    rad_op op = RAD_OP(b, "randn_lanes",
                       RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", C),
                                  RAD_INT("stride", stride), RAD_STR("dtype", dtype)),
                       RAD_NOWEIGHTS);
    return b_inp ? rw(b, op, { b_state, b_inp }, { b_state }) : rw(b, op, { b_state }, { b_state });
}

inline rad_op dit_lane_gather(RadBuilder* b, int64_t rows, int64_t C, int64_t stride,
                              rad_buf b_state, rad_buf b_lat, const char* dtype = "bf16") {
    return rw(b, RAD_OP(b, "lane_gather",
                        RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", C),
                                   RAD_INT("stride", stride), RAD_STR("dtype", dtype)),
                        RAD_NOWEIGHTS),
              { b_state }, { b_lat });
}

inline rad_op dit_lane_store(RadBuilder* b, int64_t rows, int64_t n, int64_t stride,
                             const char* dtype, rad_buf src, rad_buf dst) {
    rad_op op = RAD_OP(b, "lane_store",
                       RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n),
                                  RAD_INT("stride", stride), RAD_STR("dtype", dtype)),
                       RAD_NOWEIGHTS);
    return src ? rw(b, op, { src, dst }, { dst }) : rw(b, op, { dst }, { dst });
}

inline rad_op dit_flow_euler(RadBuilder* b, int64_t rows, int64_t C, int64_t stride,
                             rad_buf b_v, rad_buf b_state, rad_buf b_prev,
                             rad_buf b_inp = 0, rad_buf b_mask = 0, int renorm = 0) {
    rad_op op = renorm
        ? RAD_OP(b, "flow_euler",
                 RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", C),
                            RAD_INT("stride", stride), RAD_STR("dtype", "bf16"),
                            RAD_INT("renorm", renorm)),
                 RAD_NOWEIGHTS)
        : RAD_OP(b, "flow_euler",
                 RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", C),
                            RAD_INT("stride", stride), RAD_STR("dtype", "bf16")),
                 RAD_NOWEIGHTS);
    return b_inp ? rw(b, op, { b_v, b_inp, b_mask, b_state, b_prev }, { b_state, b_prev })
                 : rw(b, op, { b_v, b_state, b_prev }, { b_state, b_prev });
}

inline rad_op dit_attn_dense(RadBuilder* b, const char* op_name, int64_t rows, int64_t hd,
                             int64_t gqa, int causal, std::initializer_list<rad_buf> reads,
                             rad_buf out, int64_t max_seqlen = 0) {
    const double scale = 1.0 / std::sqrt((double)hd);
    rad_op op = max_seqlen > 0
        ? RAD_OP(b, op_name,
                 RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("head_dim", hd),
                            RAD_INT("gqa", gqa), RAD_INT("causal", causal),
                            RAD_STR("dtype", "bf16"), RAD_F64("scale", scale),
                            RAD_INT("max_seqlen", max_seqlen)),
                 RAD_NOWEIGHTS)
        : RAD_OP(b, op_name,
                 RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("head_dim", hd),
                            RAD_INT("gqa", gqa), RAD_INT("causal", causal),
                            RAD_STR("dtype", "bf16"), RAD_F64("scale", scale)),
                 RAD_NOWEIGHTS);
    return rw(b, op, reads, { out });
}

/* Probe one LinearQ projection to determine plain bf16 vs block-fp8 vs rotated int8 (IQ8R). */
inline int dit_probe_quant(RadBuilder* b, Names& nm, const Geom& g, LinearQ& probe,
                           const char* name, std::initializer_list<const char*> srcs,
                           bool* out_plain, bool* out_i8 = nullptr, int64_t* out_g8 = nullptr) {
    RAD_ARCH_TRY(probe.probe(b, nm, g, name, srcs));
    RadEncoding e{};
    const bool known = weight_enc(b, nm.f("%s.weight", name), &e);
    *out_plain = known && rad_enc_is(&e, "plain");
    if (out_i8) {
        *out_i8 = known && (linear_is_w8h(e) || linear_is_wnh(e));
        if (*out_i8 && out_g8) *out_g8 = linear_w8h_group(e);
    }
    return RAD_OK;
}

/* Populate scheduler metadata fields on RadGeneratorDecl from model metadata. */
inline void dit_fill_scheduler(RadGeneratorDecl& d, const RadModelMeta* meta,
                               double dflt_shift, int64_t dflt_dyn,
                               double dflt_base_shift, double dflt_max_shift,
                               int64_t dflt_base_seq, int64_t dflt_max_seq) {
    d.shift          = rad_meta_getf(meta, "scheduler.shift", dflt_shift);
    d.dyn_shift      = (int32_t)rad_meta_geti(meta, "scheduler.use_dynamic_shifting", dflt_dyn);
    d.shift_exp      = std::strcmp(rad_meta_gets(meta, "scheduler.time_shift_type", "exponential"),
                                   "exponential") == 0;
    d.base_shift     = rad_meta_getf(meta, "scheduler.base_shift", dflt_base_shift);
    d.max_shift      = rad_meta_getf(meta, "scheduler.max_shift", dflt_max_shift);
    d.base_seq       = rad_meta_geti(meta, "scheduler.base_image_seq_len", dflt_base_seq);
    d.max_seq        = rad_meta_geti(meta, "scheduler.max_image_seq_len", dflt_max_seq);
    d.shift_terminal = rad_meta_getf(meta, "scheduler.shift_terminal", 0.0);
}

/* Issue randn_lanes + lane_gather at the start of a denoising step. */
inline void dit_issue_randn_gather(RadCtx* c, rad_op op_randn, rad_op op_lgather, int64_t rows,
                                   int64_t S, const RadGenBatch* G, const RadOperand& lanes,
                                   const RadOperand& cu, rad_buf b_state, int64_t LR,
                                   rad_buf b_lat, rad_buf b_inp = 0) {
    if (b_inp)
        RAD_ISSUE_N(c, op_randn, rows, praw(G->flags, RAD_I32, S),
                    praw(G->seed, RAD_U32, 2 * S), lanes, cu, brows(b_state, LR),
                    praw(G->sigma, RAD_F32, S), brows(b_inp, LR));
    else
        RAD_ISSUE_N(c, op_randn, rows, praw(G->flags, RAD_I32, S),
                    praw(G->seed, RAD_U32, 2 * S), lanes, cu, brows(b_state, LR));
    RAD_ISSUE_N(c, op_lgather, rows, brows(b_state, LR), lanes, cu, brows(b_lat, rows));
}

/* Issue flow_euler at the end of a denoising step. */
inline void dit_issue_flow_euler(RadCtx* c, rad_op op_euler, int64_t rows, int64_t S,
                                 const RadGenBatch* G, const RadOperand& lanes,
                                 const RadOperand& cu, rad_buf b_v, rad_buf b_state,
                                 rad_buf b_prev, int64_t LR,
                                 rad_buf b_inp = 0, rad_buf b_mask = 0) {
    RAD_ISSUE_N(c, op_euler, rows, brows(b_v, rows), praw(G->sigma, RAD_F32, S),
                praw(G->sigma_next, RAD_F32, S), praw(G->cfg, RAD_F32, S),
                praw(G->pair, RAD_I32, S), lanes, praw(G->flags, RAD_I32, S),
                praw(G->seed, RAD_U32, 2 * S), cu,
                b_inp ? brows(b_inp, LR) : RAD_NONE, b_mask ? brows(b_mask, LR) : RAD_NONE,
                brows(b_state, LR), brows(b_prev, LR));
}

/* Dispatch a generator step (COND / DENOISE / DECODE) with standard error reporting. */
template <class FnCond, class FnDenoise, class FnDecode>
inline void dit_step_dispatch(RadCtx* c, const RadBatch* batch, const char* plugin_name,
                              FnCond&& on_cond, FnDenoise&& on_denoise, FnDecode&& on_decode) {
    if (!batch->gen || !batch->gen_b) {
        char msg[128];
        std::snprintf(msg, sizeof msg,
                      "%s is an image generator and runs generator passes only", plugin_name);
        rad_step_fail(c, msg);
        return;
    }
    switch (batch->gen) {
    case RAD_GEN_PASS_COND:    on_cond(); return;
    case RAD_GEN_PASS_DENOISE: on_denoise(); return;
    case RAD_GEN_PASS_DECODE:  on_decode(); return;
    default: {
        char msg[128];
        std::snprintf(msg, sizeof msg,
                      "%s: a generator pass of a kind this plugin does not know", plugin_name);
        rad_step_fail(c, msg);
    }
    }
}

}  /* namespace arch */
}  /* namespace rad */
