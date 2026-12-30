/* rad_block_audio_codec.h -- shared audio codec / vocoder building blocks for breeze, fishomni
 * and minimaxmusic3:
 *
 *   CodecLayer / CtSet   -- WindowLimitedTransformer layer (pre-norm RMSNorm, fused QKV + RoPE,
 *                           windowed causal attention, SwiGLU MLP, residual layer scales).
 *   Upsample             -- 2x transposed conv1d + ConvNeXt block (dwconv7 -> LN -> pw1 -> GELU
 *                           -> pw2 -> gamma -> residual add).
 *   VConv / VRes / VBlock -- Snake / SnakeBeta + causal or non-causal conv1d (plain or weight-
 *                           normalised) + 3 dilated residual units (dilations 1, 3, 9) +
 *                           transposed conv1d upsample stage.
 */
#pragma once

#include "rad_arch.h"

#include <cmath>
#include <initializer_list>
#include <vector>

namespace rad { namespace arch { namespace audio_codec {

enum class WNorm {
    None,   /* plain %s.weight */
    Old,    /* %s.weight_g + %s.weight_v */
    Param,  /* %s.parametrizations.weight.original0 + original1 */
};

/* ================================================================== internal weight helpers */

/* `access` is the RAD_ACCESS_* class every weight of the group is declared with; the default reads
 * them every forward pass. A deployment that runs the codec once per request (a video model's
 * audio decoder, at the end of each chunk) passes RAD_ACCESS_PER_REQUEST: a movement unit takes
 * its strongest class, so every weight of the group -- the conv weights, the biases, the
 * activation filters -- must carry it for placement to keep the group in the pinned host pool. */
inline rad_weight ac_wcopy(RadBuilder* b, const char* dn, const char* src, uint32_t dtype,
                           std::initializer_list<int64_t> shape, int group,
                           int access = RAD_ACCESS_PER_TOKEN) {
    return wcopy(b, dn, src, dtype, shape, access, group);
}

inline rad_weight ac_wcat(RadBuilder* b, const char* dn, std::initializer_list<const char*> src,
                          std::initializer_list<int64_t> shape, int group) {
    return wcat(b, dn, src, shape, group);
}

inline rad_op ac_norm_op(RadBuilder* b, int64_t rows, int64_t n, double eps, rad_weight w,
                         rad_buf x, rad_buf y) {
    return rmsnorm_op(b, rows, n, eps, w, x, y);
}

/* ================================================================== CodecLayer (transformer) */

struct CodecLayer {
    rad_weight w_n1 = 0, w_n2 = 0, w_qkv = 0, w_o = 0, w_gu = 0, w_down = 0, w_ls1 = 0, w_ls2 = 0;
    rad_op     op_n1 = 0, op_qkv = 0, op_rope = 0, op_attn = 0, op_o = 0, op_ls1 = 0, op_add1 = 0;
    rad_op     op_n2 = 0, op_gu = 0, op_act = 0, op_down = 0, op_ls2 = 0, op_add2 = 0;
};

struct CtSet {
    rad_buf x = 0, h = 0, qkv = 0, attn = 0, o = 0, gu = 0, ff = 0;
};

struct CodecTransformerCfg {
    int64_t     hidden    = 0;
    int64_t     heads     = 0;
    int64_t     head_dim  = 0;
    int64_t     ff        = 0;
    int64_t     rows      = 0;
    int64_t     win       = 0;
    int64_t     cdiv      = 1;
    double      eps       = 1e-5;
    double      theta     = 10000.0;
    const char* rope_mode = "neox";
    int         grp       = 0;
    /* false: Qwen3-TTS / breeze naming (input_layernorm, self_attn.{q,k,v,o}_proj, mlp.{gate,up,down});
     * true:  modded_dac / fishomni naming (attention_norm, attention.wqkv/wo, feed_forward.w{1,2,3}). */
    bool        dac_names = false;
};

inline int declare_codec_transformer(RadBuilder* b, Names& nm, std::vector<CodecLayer>& ls,
                                     const char* dn, const char* src, int n,
                                     const CodecTransformerCfg& cfg, const CtSet& B,
                                     rad_buf cu, rad_buf pos = 0) {
    const int64_t D = cfg.hidden, hd = cfg.head_dim, qd = cfg.heads * hd, ff = cfg.ff;
    const int64_t rows = cfg.rows;
    ls.assign((size_t)n, CodecLayer{});
    for (int l = 0; l < n; ++l) {
        CodecLayer& L = ls[(size_t)l];
        auto sr = [&](const char* x) { return nm.ckpt("%s.layers.%d.%s", src, l, x); };
        auto d  = [&](const char* x) { return nm.f("%s.%d.%s", dn, l, x); };
        if (cfg.dac_names) {
            L.w_n1   = ac_wcopy(b, d("n1.weight"), sr("attention_norm.weight"), RAD_F32, { D },
                                cfg.grp);
            L.w_n2   = ac_wcopy(b, d("n2.weight"), sr("ffn_norm.weight"), RAD_F32, { D }, cfg.grp);
            L.w_ls1  = ac_wcopy(b, d("ls1.weight"), sr("attention_layer_scale.gamma"), RAD_F32,
                                { D }, cfg.grp);
            L.w_ls2  = ac_wcopy(b, d("ls2.weight"), sr("ffn_layer_scale.gamma"), RAD_F32, { D },
                                cfg.grp);
            L.w_qkv  = ac_wcopy(b, d("qkv.weight"), sr("attention.wqkv.weight"), RAD_BF16,
                                { 3 * qd, D }, cfg.grp);
            L.w_o    = ac_wcopy(b, d("o.weight"), sr("attention.wo.weight"), RAD_BF16, { D, qd },
                                cfg.grp);
            L.w_gu   = ac_wcat(b, d("gate_up.weight"),
                               { sr("feed_forward.w1.weight"), sr("feed_forward.w3.weight") },
                               { 2 * ff, D }, cfg.grp);
            L.w_down = ac_wcopy(b, d("down.weight"), sr("feed_forward.w2.weight"), RAD_BF16,
                                { D, ff }, cfg.grp);
        } else {
            L.w_n1   = ac_wcopy(b, d("n1.weight"), sr("input_layernorm.weight"), RAD_F32, { D },
                                cfg.grp);
            L.w_n2   = ac_wcopy(b, d("n2.weight"), sr("post_attention_layernorm.weight"), RAD_F32,
                                { D }, cfg.grp);
            L.w_ls1  = ac_wcopy(b, d("ls1.weight"), sr("self_attn_layer_scale.scale"), RAD_F32,
                                { D }, cfg.grp);
            L.w_ls2  = ac_wcopy(b, d("ls2.weight"), sr("mlp_layer_scale.scale"), RAD_F32, { D },
                                cfg.grp);
            L.w_qkv  = ac_wcat(b, d("qkv.weight"),
                               { sr("self_attn.q_proj.weight"), sr("self_attn.k_proj.weight"),
                                 sr("self_attn.v_proj.weight") },
                               { 3 * qd, D }, cfg.grp);
            L.w_o    = ac_wcopy(b, d("o.weight"), sr("self_attn.o_proj.weight"), RAD_BF16,
                                { D, qd }, cfg.grp);
            L.w_gu   = ac_wcat(b, d("gate_up.weight"),
                               { sr("mlp.gate_proj.weight"), sr("mlp.up_proj.weight") },
                               { 2 * ff, D }, cfg.grp);
            L.w_down = ac_wcopy(b, d("down.weight"), sr("mlp.down_proj.weight"), RAD_BF16,
                                { D, ff }, cfg.grp);
        }
        L.op_n1   = ac_norm_op(b, rows, D, cfg.eps, L.w_n1, B.x, B.h);
        L.op_qkv  = gemm_op(b, rows, 3 * qd, D, L.w_qkv, B.h, B.qkv);
        L.op_rope = rw(b, RAD_OP(b, "rope",
                                 RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("head_dim", hd),
                                            RAD_INT("n_head", cfg.heads),
                                            RAD_INT("n_head_kv", cfg.heads),
                                            RAD_F64("theta", cfg.theta), RAD_F64("scale", 1.0),
                                            RAD_STR("mode", cfg.rope_mode)),
                                 RAD_NOWEIGHTS),
                       { B.qkv }, { B.qkv });
        const RadParam ap[] = { RAD_RANGE("M", 1, rows), RAD_INT("head_dim", hd),
                                RAD_INT("gqa", 1), RAD_INT("causal", 1), RAD_STR("dtype", "bf16"),
                                RAD_F64("scale", 1.0 / std::sqrt((double)hd)),
                                RAD_INT("max_seqlen", rows), RAD_INT("window", cfg.win),
                                RAD_INT("cu_div", cfg.cdiv) };
        L.op_attn = rw(b, rad_decl_op(b, "attn_dense", ap, cfg.cdiv > 1 ? 9 : 8, nullptr, 0),
                       { B.qkv }, { B.attn });
        L.op_o    = gemm_op(b, rows, D, qd, L.w_o, B.attn, B.o);
        L.op_ls1  = mulw_op(b, rows, D, L.w_ls1, B.o, B.o);
        L.op_add1 = add_op(b, rows, D, B.x, B.o, B.x);
        L.op_n2   = ac_norm_op(b, rows, D, cfg.eps, L.w_n2, B.x, B.h);
        L.op_gu   = gemm_op(b, rows, 2 * ff, D, L.w_gu, B.h, B.gu);
        L.op_act  = rows_op(b, "silu_mul", rows, ff, { B.gu }, { B.ff });
        L.op_down = gemm_op(b, rows, D, ff, L.w_down, B.ff, B.o);
        L.op_ls2  = mulw_op(b, rows, D, L.w_ls2, B.o, B.o);
        L.op_add2 = add_op(b, rows, D, B.x, B.o, B.x);
        if (!L.w_n1 || !L.w_n2 || !L.w_ls1 || !L.w_ls2 || !L.w_qkv || !L.w_o || !L.w_gu ||
            !L.w_down || !L.op_n1 || !L.op_qkv || !L.op_rope || !L.op_attn || !L.op_o ||
            !L.op_ls1 || !L.op_add1 || !L.op_n2 || !L.op_gu || !L.op_act || !L.op_down ||
            !L.op_ls2 || !L.op_add2)
            return RAD_E_INVAL;
        if (cu)  RAD_ARCH_TRY(rad_op_reads(b, L.op_attn, &cu, 1));
        if (pos) RAD_ARCH_TRY(rad_op_reads(b, L.op_rope, &pos, 1));
    }
    return RAD_OK;
}

inline void step_codec_transformer(RadCtx* c, const std::vector<CodecLayer>& ls, int64_t R,
                                   int64_t qd, const CtSet& B, RadOperand pos, RadOperand cu) {
    for (const CodecLayer& Ly : ls) {
        RAD_ISSUE_N(c, Ly.op_n1, R, brows(B.x, R), RAD_W(Ly.w_n1), brows(B.h, R));
        RAD_ISSUE_N(c, Ly.op_qkv, R, brows(B.h, R), RAD_W(Ly.w_qkv), brows(B.qkv, R));
        RAD_ISSUE_N(c, Ly.op_rope, R, brows(B.qkv, R), pos);
        RAD_ISSUE_N(c, Ly.op_attn, R, bcol(B.qkv, 0, qd, R), bcol(B.qkv, qd, qd, R),
                    bcol(B.qkv, 2 * qd, qd, R), cu, brows(B.attn, R));
        RAD_ISSUE_N(c, Ly.op_o, R, brows(B.attn, R), RAD_W(Ly.w_o), brows(B.o, R));
        RAD_ISSUE_N(c, Ly.op_ls1, R, brows(B.o, R), RAD_W(Ly.w_ls1), brows(B.o, R));
        RAD_ISSUE_N(c, Ly.op_add1, R, brows(B.x, R), brows(B.o, R), brows(B.x, R));
        RAD_ISSUE_N(c, Ly.op_n2, R, brows(B.x, R), RAD_W(Ly.w_n2), brows(B.h, R));
        RAD_ISSUE_N(c, Ly.op_gu, R, brows(B.h, R), RAD_W(Ly.w_gu), brows(B.gu, R));
        RAD_ISSUE_N(c, Ly.op_act, R, brows(B.gu, R), brows(B.ff, R));
        RAD_ISSUE_N(c, Ly.op_down, R, brows(B.ff, R), RAD_W(Ly.w_down), brows(B.o, R));
        RAD_ISSUE_N(c, Ly.op_ls2, R, brows(B.o, R), RAD_W(Ly.w_ls2), brows(B.o, R));
        RAD_ISSUE_N(c, Ly.op_add2, R, brows(B.x, R), brows(B.o, R), brows(B.x, R));
    }
}

/* ================================================================== Upsample (2x + ConvNeXt) */

struct Upsample {
    rad_weight w_t = 0, b_t = 0, w_dw = 0, b_dw = 0, w_ln = 0, b_ln = 0, w_p1 = 0, b_p1 = 0;
    rad_weight w_p2 = 0, b_p2 = 0, w_g = 0;
    rad_op     op_t = 0, op_dw = 0, op_ln = 0, op_p1 = 0, op_gelu = 0, op_p2 = 0, op_g = 0;
    rad_op     op_add = 0;
};

struct UpsampleBufs {
    rad_buf ux_in = 0, ux_out = 0;
    rad_buf ua = 0, ub = 0, uh = 0, ug = 0;
    rad_buf cu_in = 0, cu_out = 0;
};

inline int declare_upsample(RadBuilder* b, Names& nm, Upsample& U, const char* dn, const char* us,
                            int64_t lat, int64_t rin, int64_t rout, int grp,
                            const UpsampleBufs& bufs) {
    auto w = [&](const char* suffix, const char* s, uint32_t dt,
                 std::initializer_list<int64_t> sh) {
        return ac_wcopy(b, nm.f("%s.%s", dn, suffix), nm.ckpt("%s.%s", us, s), dt, sh, grp);
    };
    U.w_t  = w("t.weight", "0.conv.weight", RAD_BF16, { lat, lat, 2 });
    U.b_t  = w("t.bias", "0.conv.bias", RAD_BF16, { lat });
    U.w_dw = w("dw.weight", "1.dwconv.conv.weight", RAD_BF16, { lat, 1, 7 });
    U.b_dw = w("dw.bias", "1.dwconv.conv.bias", RAD_BF16, { lat });
    U.w_ln = w("ln.weight", "1.norm.weight", RAD_F32, { lat });
    U.b_ln = w("ln.bias", "1.norm.bias", RAD_F32, { lat });
    U.w_p1 = w("p1.weight", "1.pwconv1.weight", RAD_BF16, { 4 * lat, lat });
    U.b_p1 = w("p1.bias", "1.pwconv1.bias", RAD_BF16, { 4 * lat });
    U.w_p2 = w("p2.weight", "1.pwconv2.weight", RAD_BF16, { lat, 4 * lat });
    U.b_p2 = w("p2.bias", "1.pwconv2.bias", RAD_BF16, { lat });
    U.w_g  = w("gamma", "1.gamma", RAD_F32, { lat });
    U.op_t = rw(b, RAD_OP(b, "conv_t1d",
                          RAD_PARAMS(RAD_RANGE("M", 1, rin), RAD_INT("cin", lat),
                                     RAD_INT("cout", lat), RAD_INT("stride", 2),
                                     RAD_STR("dtype", "bf16"), RAD_INT("pad", 0), RAD_INT("k", 2)),
                          RAD_WEIGHTS(U.w_t, U.b_t)),
                { bufs.ux_in, bufs.cu_in }, { bufs.ux_out });
    U.op_dw = rw(b, RAD_OP(b, "conv1d_dw",
                           RAD_PARAMS(RAD_RANGE("M", 1, rout), RAD_INT("n", lat), RAD_INT("k", 7),
                                      RAD_STR("dtype", "bf16")),
                           RAD_WEIGHTS(U.w_dw, U.b_dw)),
                 { bufs.ux_out, bufs.cu_out }, { bufs.ua });
    U.op_ln = rw(b, RAD_OP(b, "layernorm",
                           RAD_PARAMS(RAD_RANGE("M", 1, rout), RAD_INT("n", lat),
                                      RAD_F64("eps", 1e-6), RAD_STR("dtype", "bf16")),
                           RAD_WEIGHTS(U.w_ln, U.b_ln)),
                 { bufs.ua }, { bufs.ub });
    U.op_p1   = gemm_bias_op(b, rout, 4 * lat, lat, U.w_p1, U.b_p1, bufs.ub, bufs.uh);
    U.op_gelu = rows_op(b, "gelu", rout, 4 * lat, { bufs.uh }, { bufs.ug });
    U.op_p2   = gemm_bias_op(b, rout, lat, 4 * lat, U.w_p2, U.b_p2, bufs.ug, bufs.ua);
    U.op_g    = mulw_op(b, rout, lat, U.w_g, bufs.ua, bufs.ua);
    U.op_add  = add_op(b, rout, lat, bufs.ux_out, bufs.ua, bufs.ux_out);
    if (!U.w_t || !U.b_t || !U.w_dw || !U.b_dw || !U.w_ln || !U.b_ln || !U.w_p1 || !U.b_p1 ||
        !U.w_p2 || !U.b_p2 || !U.w_g || !U.op_t || !U.op_dw || !U.op_ln || !U.op_p1 ||
        !U.op_gelu || !U.op_p2 || !U.op_g || !U.op_add)
        return RAD_E_INVAL;
    return RAD_OK;
}

inline void step_upsample(RadCtx* c, const Upsample& U, int64_t rin, int64_t rout,
                          const UpsampleBufs& bufs) {
    RAD_ISSUE_N(c, U.op_t, rin, brows(bufs.ux_in, rin), RAD_W(U.w_t), RAD_W(U.b_t),
                brows(bufs.cu_in, 2), brows(bufs.ux_out, rout));
    RAD_ISSUE_N(c, U.op_dw, rout, brows(bufs.ux_out, rout), RAD_W(U.w_dw),
                brows(bufs.cu_out, 2), brows(bufs.ua, rout), RAD_W(U.b_dw));
    RAD_ISSUE_N(c, U.op_ln, rout, brows(bufs.ua, rout), RAD_W(U.w_ln), RAD_W(U.b_ln),
                brows(bufs.ub, rout));
    RAD_ISSUE_N(c, U.op_p1, rout, brows(bufs.ub, rout), RAD_W(U.w_p1), RAD_W(U.b_p1), RAD_NONE,
                brows(bufs.uh, rout));
    RAD_ISSUE_N(c, U.op_gelu, rout, brows(bufs.uh, rout), brows(bufs.ug, rout));
    RAD_ISSUE_N(c, U.op_p2, rout, brows(bufs.ug, rout), RAD_W(U.w_p2), RAD_W(U.b_p2), RAD_NONE,
                brows(bufs.ua, rout));
    RAD_ISSUE_N(c, U.op_g, rout, brows(bufs.ua, rout), RAD_W(U.w_g), brows(bufs.ua, rout));
    RAD_ISSUE_N(c, U.op_add, rout, brows(bufs.ux_out, rout), brows(bufs.ua, rout),
                brows(bufs.ux_out, rout));
}

/* ================================================================== VConv / VRes / VBlock */

struct VConv {
    rad_weight w = 0, b = 0;
    rad_op     op = 0;
};

struct VRes {
    rad_weight a1 = 0, b1 = 0, a2 = 0, b2 = 0;
    rad_op     op_s1 = 0, op_s2 = 0;
    VConv      c1{}, c2{};
};

struct VBlock {
    rad_weight a = 0, b = 0, wt = 0, bt = 0;
    rad_op     op_s = 0, op_t = 0;
    int64_t    cin = 0, cout = 0, stride = 1;
    VRes       res[3];
    rad_op     op_cu = 0;   /* optional per-stage cu_seqlens op (minimaxmusic3) */
};

inline int declare_vconv(RadBuilder* b, Names& nm, VConv& v, const char* dn, const char* src,
                         int64_t cin, int64_t cout, int64_t k, int64_t dil, int64_t rows,
                         rad_buf x, rad_buf res, rad_buf y, rad_buf cu, int grp,
                         WNorm wnorm = WNorm::None, bool causal = true, const char* act = "none") {
    const char* wn = nm.f("%s.weight", dn);
    if (wnorm == WNorm::Old) {
        RAD_ARCH_TRY(map_wnorm(b, wn, nm.ckpt("%s.weight_g", src), nm.ckpt("%s.weight_v", src)));
    } else if (wnorm == WNorm::Param) {
        RAD_ARCH_TRY(map_wnorm(b, wn, nm.ckpt("%s.parametrizations.weight.original0", src),
                               nm.ckpt("%s.parametrizations.weight.original1", src)));
    } else {
        RAD_ARCH_TRY(map_copy(b, wn, nm.ckpt("%s.weight", src)));
    }
    v.w = decl_w(b, wn, RAD_BF16, { cout, cin, k }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                 grp_layer(grp));
    v.b = ac_wcopy(b, nm.f("%s.bias", dn), nm.ckpt("%s.bias", src), RAD_BF16, { cout }, grp);
    if (!v.w || !v.b) return RAD_E_INVAL;
    const RadParam ps[] = { RAD_RANGE("M", 1, rows), RAD_INT("cin", cin), RAD_INT("cout", cout),
                            RAD_INT("k", k), RAD_INT("dil", dil), RAD_STR("act", act),
                            RAD_STR("dtype", "bf16"), RAD_INT("causal", 1) };
    const int np = causal ? 8 : 7;
    const rad_weight ws[] = { v.w, v.b };
    v.op = res ? rw(b, rad_decl_op(b, "conv1d", ps, np, ws, 2), { x, cu, res }, { y })
               : rw(b, rad_decl_op(b, "conv1d", ps, np, ws, 2), { x, cu }, { y });
    return v.op ? RAD_OK : RAD_E_INVAL;
}

inline void step_vconv(RadCtx* c, const VConv& v, rad_buf x, rad_buf res, rad_buf y, int64_t R,
                       rad_buf cu, int64_t cu_len = 2) {
    RAD_ISSUE_N(c, v.op, R, brows(x, R), RAD_W(v.w), brows(cu, cu_len),
                res ? brows(res, R) : RAD_NONE, brows(y, R), RAD_W(v.b));
}

inline int declare_snake(RadBuilder* b, Names& nm, const char* dn, const char* src, int64_t n,
                         int grp, bool snake_beta, rad_weight* a, rad_weight* be) {
    if (snake_beta) {
        *a  = ac_wcopy(b, nm.f("%s.alpha", dn), nm.ckpt("%s.alpha", src), RAD_F32, { n }, grp);
        *be = ac_wcopy(b, nm.f("%s.beta", dn), nm.ckpt("%s.beta", src), RAD_F32, { n }, grp);
        return (*a && *be) ? RAD_OK : RAD_E_INVAL;
    }
    *a  = ac_wcopy(b, nm.f("%s.alpha", dn), nm.ckpt("%s.alpha", src), RAD_F32, { 1, n, 1 }, grp);
    *be = 0;
    return *a ? RAD_OK : RAD_E_INVAL;
}

inline rad_op decl_snake_op(RadBuilder* b, int64_t rows, int64_t n, rad_weight a, rad_weight be,
                            rad_buf x, rad_buf y) {
    if (be)
        return rw(b, RAD_OP(b, "snake",
                            RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n),
                                       RAD_STR("dtype", "bf16"), RAD_INT("log", 1)),
                            RAD_WEIGHTS(a, be)),
                  { x }, { y });
    return rw(b, RAD_OP(b, "snake",
                        RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n),
                                   RAD_STR("dtype", "bf16")),
                        RAD_WEIGHTS(a)),
              { x }, { y });
}

inline void step_snake(RadCtx* c, rad_op op, int64_t R, rad_buf x, rad_weight a, rad_weight be,
                       rad_buf y) {
    RAD_ISSUE_N(c, op, R, brows(x, R), RAD_W(a), brows(y, R), be ? RAD_W(be) : RAD_NONE);
}

struct VBlockLayout {
    WNorm       wnorm       = WNorm::None;
    bool        snake_beta  = false;
    bool        causal      = true;
    bool        tconv_pad_k = true;
    const char* snake_src   = "0";
    const char* t_dn        = "t";
    const char* t_src       = "1.conv";
    const char* res_src_fmt = "%s.%d";
    int         res_src_base = 2;
    const char* res_a1_dn   = "act1";
    const char* res_a1_src  = "act1";
    const char* res_a2_dn   = "act2";
    const char* res_a2_src  = "act2";
    const char* res_c1_src  = "conv1.conv";
    const char* res_c2_src  = "conv2.conv";
};

inline int declare_vblock(RadBuilder* b, Names& nm, VBlock& B, const char* bn, const char* bs,
                          int64_t ci, int64_t co, int64_t stride, int64_t r0, int64_t r1, int grp,
                          const VBlockLayout& lay, rad_buf vs_in, rad_buf vt_in, rad_buf vs_out,
                          rad_buf vt_out, rad_buf va_out, rad_buf vb_out, rad_buf cu_in,
                          rad_buf cu_out) {
    B.cin = ci;
    B.cout = co;
    B.stride = stride;
    RAD_ARCH_TRY(declare_snake(b, nm, nm.f("%s.snake", bn), nm.ckpt("%s.%s", bs, lay.snake_src),
                               ci, grp, lay.snake_beta, &B.a, &B.b));
    B.op_s = decl_snake_op(b, r0, ci, B.a, B.b, vs_in, vt_in);
    const char* wn = nm.f("%s.%s.weight", bn, lay.t_dn);
    const char* tsrc = nm.ckpt("%s.%s", bs, lay.t_src);
    if (lay.wnorm == WNorm::Old) {
        RAD_ARCH_TRY(map_wnorm(b, wn, nm.ckpt("%s.weight_g", tsrc), nm.ckpt("%s.weight_v", tsrc)));
    } else if (lay.wnorm == WNorm::Param) {
        RAD_ARCH_TRY(map_wnorm(b, wn, nm.ckpt("%s.parametrizations.weight.original0", tsrc),
                               nm.ckpt("%s.parametrizations.weight.original1", tsrc)));
    } else {
        RAD_ARCH_TRY(map_copy(b, wn, nm.ckpt("%s.weight", tsrc)));
    }
    B.wt = decl_w(b, wn, RAD_BF16, { ci, co, 2 * stride }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                  grp_layer(grp));
    B.bt = ac_wcopy(b, nm.f("%s.%s.bias", bn, lay.t_dn), nm.ckpt("%s.bias", tsrc), RAD_BF16,
                    { co }, grp);
    const RadParam tp[] = { RAD_RANGE("M", 1, r0), RAD_INT("cin", ci), RAD_INT("cout", co),
                            RAD_INT("stride", stride), RAD_STR("dtype", "bf16"),
                            RAD_INT("pad", 0), RAD_INT("k", 2 * stride) };
    const rad_weight tws[] = { B.wt, B.bt };
    B.op_t = rw(b, rad_decl_op(b, "conv_t1d", tp, lay.tconv_pad_k ? 7 : 5, tws, 2),
                { vt_in, cu_in }, { vs_out });
    if (!B.wt || !B.bt || !B.op_t || !B.op_s) return RAD_E_INVAL;

    static const int64_t kDil[3] = { 1, 3, 9 };
    for (int r = 0; r < 3; ++r) {
        VRes& U = B.res[r];
        const char* un = nm.f("%s.res%d", bn, r);
        const char* us = nm.ckpt(lay.res_src_fmt, bs, r + lay.res_src_base);
        RAD_ARCH_TRY(declare_snake(b, nm, nm.f("%s.%s", un, lay.res_a1_dn),
                                   nm.ckpt("%s.%s", us, lay.res_a1_src), co, grp, lay.snake_beta,
                                   &U.a1, &U.b1));
        RAD_ARCH_TRY(declare_snake(b, nm, nm.f("%s.%s", un, lay.res_a2_dn),
                                   nm.ckpt("%s.%s", us, lay.res_a2_src), co, grp, lay.snake_beta,
                                   &U.a2, &U.b2));
        U.op_s1 = decl_snake_op(b, r1, co, U.a1, U.b1, vs_out, vt_out);
        RAD_ARCH_TRY(declare_vconv(b, nm, U.c1, nm.f("%s.conv1", un),
                                   nm.ckpt("%s.%s", us, lay.res_c1_src), co, co, 7, kDil[r], r1,
                                   vt_out, 0, va_out, cu_out, grp, lay.wnorm, lay.causal));
        U.op_s2 = decl_snake_op(b, r1, co, U.a2, U.b2, va_out, vb_out);
        RAD_ARCH_TRY(declare_vconv(b, nm, U.c2, nm.f("%s.conv2", un),
                                   nm.ckpt("%s.%s", us, lay.res_c2_src), co, co, 1, 1, r1,
                                   vb_out, vs_out, vs_out, cu_out, grp, lay.wnorm, lay.causal));
        if (!U.op_s1 || !U.op_s2) return RAD_E_INVAL;
    }
    return RAD_OK;
}

inline void step_vblock(RadCtx* c, const VBlock& B, int64_t r0, int64_t r1, rad_buf vs_in,
                        rad_buf vt_in, rad_buf vs_out, rad_buf vt_out, rad_buf va_out,
                        rad_buf vb_out, rad_buf cu_in, rad_buf cu_out, int64_t cu_len = 2) {
    step_snake(c, B.op_s, r0, vs_in, B.a, B.b, vt_in);
    RAD_ISSUE_N(c, B.op_t, r0, brows(vt_in, r0), RAD_W(B.wt), RAD_W(B.bt), brows(cu_in, cu_len),
                brows(vs_out, r1));
    for (int r = 0; r < 3; ++r) {
        const VRes& U = B.res[r];
        step_snake(c, U.op_s1, r1, vs_out, U.a1, U.b1, vt_out);
        step_vconv(c, U.c1, vt_out, 0, va_out, r1, cu_out, cu_len);
        step_snake(c, U.op_s2, r1, va_out, U.a2, U.b2, vb_out);
        step_vconv(c, U.c2, vb_out, vs_out, vs_out, r1, cu_out, cu_len);
    }
}

/* ================================================================== BigVGAN (f32, anti-aliased) */

struct BigVganConv {
    rad_weight w = 0, b = 0;
    rad_op     op = 0;
};

struct BigVganAct {
    rad_weight alpha = 0, beta = 0, up = 0, down = 0;
    rad_op     op = 0;
};

struct BigVganUnit {
    BigVganAct  a1{}, a2{};
    BigVganConv c1{}, c2{};
};

struct BigVganStage {
    int64_t     ch = 0, rate = 0, k = 0;
    BigVganConv up{};
    BigVganUnit u[3][3];               /* resnet j, dilation d */
    rad_op      op_sum = 0, op_avg = 0;
};

struct BigVganLayout {
    bool        wnorm       = false;   /* true: weight_g/weight_v; false: plain .weight */
    const char* in_name     = "conv_in";
    const char* out_name    = "conv_out";
    const char* act_out     = "act_out";
    const char* act_decl    = nullptr;  /* the declared name's suffix when it differs from
                                         * act_out; null: the declared name follows act_out */
    const char* out_act     = "none";  /* "none" or "clamp" */
    const char* out_buf     = "wav";
    const char* down_filter = "downsample.filter";
    const char* up_src_fmt  = "%s.upsamplers.%zu";
    const char* res_src_fmt = "%s.resnets.%d";
    bool        interleaved_acts = false;  /* true: activations.(2*d / 2*d+1); false: acts1/acts2 */
    bool        src_names   = false;   /* true: each weight is declared under its checkpoint name, `src`
                                         * replaced by `dn`; false: the block's names */
};

inline int declare_bigvgan_conv(RadBuilder* b, Names& nm, BigVganConv& K, const char* dn,
                                const char* src, int64_t ci, int64_t co, int64_t k, int64_t dil,
                                bool wnorm, bool bias, int64_t rows, rad_buf x, rad_buf cu,
                                rad_buf res, rad_buf y, int grp, const char* act = "none",
                                int access = RAD_ACCESS_PER_TOKEN) {
    const char* wn = nm.f("%s.weight", dn);
    if (wnorm) RAD_ARCH_TRY(map_wnorm(b, wn, nm.ckpt("%s.weight_g", src), nm.ckpt("%s.weight_v", src)));
    else       RAD_ARCH_TRY(map_copy(b, wn, nm.ckpt("%s.weight", src)));
    K.w = decl_w(b, wn, RAD_F32, { co, ci, k }, access, RAD_SHARD_NONE, grp_layer(grp));
    if (bias)
        K.b = ac_wcopy(b, nm.f("%s.bias", dn), nm.ckpt("%s.bias", src), RAD_F32, { co }, grp,
                       access);
    if (!K.w || (bias && !K.b)) return RAD_E_INVAL;
    rad_op op = bias ? RAD_OP(b, "conv1d",
                              RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("cin", ci),
                                         RAD_INT("cout", co), RAD_INT("k", k), RAD_INT("dil", dil),
                                         RAD_STR("act", act), RAD_STR("dtype", "f32")),
                              RAD_WEIGHTS(K.w, K.b))
                     : RAD_OP(b, "conv1d",
                              RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("cin", ci),
                                         RAD_INT("cout", co), RAD_INT("k", k), RAD_INT("dil", dil),
                                         RAD_STR("act", act), RAD_STR("dtype", "f32")),
                              RAD_WEIGHTS(K.w));
    K.op = res ? rw(b, op, { x, cu, res }, { y }) : rw(b, op, { x, cu }, { y });
    return K.op ? RAD_OK : RAD_E_INVAL;
}

inline int declare_bigvgan_act(RadBuilder* b, Names& nm, BigVganAct& a, const char* dn,
                               const char* src, const char* down_filter, int64_t ch, int64_t rows,
                               rad_buf x, rad_buf cu, rad_buf y, int grp, bool src_names = false,
                               int access = RAD_ACCESS_PER_TOKEN) {
    /* An activation's declared leaves: the block's, or under src_names the checkpoint's own. */
    const char* alpha = src_names ? "act.alpha" : "alpha";
    const char* beta  = src_names ? "act.beta"  : "beta";
    const char* up    = src_names ? "upsample.filter" : "up";
    const char* down  = src_names ? down_filter : "down";
    a.alpha = ac_wcopy(b, nm.f("%s.%s", dn, alpha), nm.ckpt("%s.act.alpha", src), RAD_F32, { ch },
                       grp, access);
    a.beta  = ac_wcopy(b, nm.f("%s.%s", dn, beta),  nm.ckpt("%s.act.beta",  src), RAD_F32, { ch },
                       grp, access);
    a.up    = ac_wcopy(b, nm.f("%s.%s", dn, up),    nm.ckpt("%s.upsample.filter", src), RAD_F32,
                       { 1, 1, 12 }, grp, access);
    a.down  = ac_wcopy(b, nm.f("%s.%s", dn, down),  nm.ckpt("%s.%s", src, down_filter), RAD_F32,
                       { 1, 1, 12 }, grp, access);
    if (!a.alpha || !a.beta || !a.up || !a.down) return RAD_E_INVAL;
    a.op = rw(b, RAD_OP(b, "snake_aa",
                        RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", ch), RAD_INT("ratio", 2),
                                   RAD_INT("k", 12), RAD_INT("log", 1), RAD_STR("dtype", "f32")),
                        RAD_WEIGHTS(a.alpha, a.beta, a.up, a.down)),
              { x, cu }, { y });
    return a.op ? RAD_OK : RAD_E_INVAL;
}

inline void step_bigvgan_conv(RadCtx* c, const BigVganConv& k, rad_buf x, rad_buf res, rad_buf y,
                              int64_t R, rad_buf cu, int64_t cu_len) {
    RAD_ISSUE_N(c, k.op, R, brows(x, R), RAD_W(k.w), brows(cu, cu_len),
                res ? brows(res, R) : RAD_NONE, brows(y, R), k.b ? RAD_W(k.b) : RAD_NONE);
}

inline void step_bigvgan_act(RadCtx* c, const BigVganAct& a, rad_buf x, rad_buf y, int64_t R,
                             rad_buf cu, int64_t cu_len) {
    RAD_ISSUE_N(c, a.op, R, brows(x, R), RAD_W(a.alpha), RAD_W(a.beta), RAD_W(a.up), RAD_W(a.down),
                brows(cu, cu_len), brows(y, R));
}

struct BigVgan {
    int64_t              in = 0, hidden = 0, out = 0;
    std::vector<int64_t> rates, ks, rk;
    BigVganConv          cin{}, cout{};
    BigVganAct           act{};
    std::vector<BigVganStage> st;
    rad_buf              in_buf = 0, wav = 0;
    std::vector<rad_buf> cu, h, avg, t1, t2, amp[3];

    int declare(RadBuilder* b, Names& nm, const BigVganLayout& lay, const char* dn, const char* src,
                int64_t in_ch, int64_t hid_ch, int64_t out_ch, int64_t rows0,
                const std::vector<int64_t>& up_rates, const std::vector<int64_t>& up_ks,
                const std::vector<int64_t>& res_ks, rad_buf in_b,
                const std::vector<rad_buf>& cu_bufs, int grp,
                int access = RAD_ACCESS_PER_TOKEN) {
        static const int64_t kDil[3] = { 1, 3, 5 };
        in = in_ch; hidden = hid_ch; out = out_ch; in_buf = in_b;
        rates = up_rates; ks = up_ks; rk = res_ks; cu = cu_bufs;
        const size_t ns = rates.size();
        if (ns == 0 || ks.size() != ns || rk.size() != 3 || cu.size() != ns + 1)
            return RAD_E_INVAL;
        std::vector<int64_t> rows(ns + 1);
        rows[0] = rows0;
        for (size_t s = 0; s < ns; ++s) rows[s + 1] = rows[s] * rates[s];

        h.resize(ns + 1); avg.resize(ns + 1); t1.resize(ns + 1); t2.resize(ns + 1);
        for (int j = 0; j < 3; ++j) amp[j].resize(ns + 1);
        avg[0] = decl_b(b, nm.f("%s.h0", dn), RAD_F32, { rows[0], hidden });
        RAD_ARCH_TRY(declare_bigvgan_conv(b, nm, cin, nm.f("%s.%s", dn, lay.in_name),
                                          nm.ckpt("%s.%s", src, lay.in_name), in, hidden, 7, 1,
                                          lay.wnorm, true, rows[0], in_buf, cu[0], 0, avg[0], grp,
                                          "none", access));
        st.resize(ns);
        for (size_t s = 0; s < ns; ++s) {
            BigVganStage& St = st[s];
            const int64_t ci = hidden >> s, co = hidden >> (s + 1), R = rows[s + 1];
            St.ch = co; St.rate = rates[s]; St.k = ks[s];
            h[s + 1]  = decl_b(b, nm.f("%s.s%zu.in", dn, s), RAD_F32, { R, co });
            t1[s + 1] = decl_b(b, nm.f("%s.s%zu.t1", dn, s), RAD_F32, { R, co });
            t2[s + 1] = decl_b(b, nm.f("%s.s%zu.t2", dn, s), RAD_F32, { R, co });
            for (int j = 0; j < 3; ++j)
                amp[j][s + 1] = decl_b(b, nm.f("%s.s%zu.amp%d", dn, s, j), RAD_F32, { R, co });

            /* The upsampler's declared name: the block's own, or under src_names the checkpoint's
             * path from `dn`. */
            const char* udn  = lay.src_names ? nm.f(lay.up_src_fmt, dn, s)
                                              : nm.f("%s.s%zu.up", dn, s);
            const char* uwn  = nm.f("%s.weight", udn);
            const char* usrc = nm.ckpt(lay.up_src_fmt, src, s);
            if (lay.wnorm)
                RAD_ARCH_TRY(map_wnorm(b, uwn, nm.ckpt("%s.weight_g", usrc),
                                       nm.ckpt("%s.weight_v", usrc)));
            else
                RAD_ARCH_TRY(map_copy(b, uwn, nm.ckpt("%s.weight", usrc)));
            St.up.w = decl_w(b, uwn, RAD_F32, { ci, co, St.k }, access,
                             RAD_SHARD_NONE, grp_layer(grp));
            St.up.b = ac_wcopy(b, nm.f("%s.bias", udn), nm.ckpt("%s.bias", usrc),
                               RAD_F32, { co }, grp, access);
            if (!St.up.w || !St.up.b) return RAD_E_INVAL;
            St.up.op = rw(b, RAD_OP(b, "conv_t1d",
                                    RAD_PARAMS(RAD_RANGE("M", 1, rows[s]), RAD_INT("cin", ci),
                                               RAD_INT("cout", co), RAD_INT("stride", St.rate),
                                               RAD_INT("k", St.k),
                                               RAD_INT("pad", (St.k - St.rate) / 2),
                                               RAD_STR("dtype", "f32")),
                                    RAD_WEIGHTS(St.up.w, St.up.b)),
                          { avg[s], cu[s] }, { h[s + 1] });
            if (!St.up.op) return RAD_E_INVAL;

            for (int j = 0; j < 3; ++j) {
                const int ri = (int)(s * 3) + j;
                const char* rs = nm.ckpt(lay.res_src_fmt, src, ri);
                /* Under src_names a unit's weights are declared as the checkpoint's paths from the
                 * resnet's own name from `dn` (`rd`); else as the block's from the unit's (`bn`). */
                const char* rd = lay.src_names ? nm.f(lay.res_src_fmt, dn, ri) : nullptr;
                for (int d = 0; d < 3; ++d) {
                    BigVganUnit& U = St.u[j][d];
                    const rad_buf x = d == 0 ? h[s + 1] : amp[j][s + 1];
                    const char* a1f = lay.interleaved_acts ? "%s.activations.%d" : "%s.acts1.%d";
                    const char* a2f = lay.interleaved_acts ? "%s.activations.%d" : "%s.acts2.%d";
                    const int i1 = lay.interleaved_acts ? 2 * d : d;
                    const int i2 = lay.interleaved_acts ? 2 * d + 1 : d;
                    /* Each weight's checkpoint name, then its declared one. */
                    const char* a1s = nm.ckpt(a1f, rs, i1), *a2s = nm.ckpt(a2f, rs, i2);
                    const char* c1s = nm.ckpt("%s.convs1.%d", rs, d);
                    const char* c2s = nm.ckpt("%s.convs2.%d", rs, d);
                    const char* bn = rd ? rd : nm.f("%s.s%zu.amp%d.d%d", dn, s, j, d);
                    const char* a1d = rd ? nm.f(a1f, bn, i1) : nm.f("%s.act1", bn);
                    const char* a2d = rd ? nm.f(a2f, bn, i2) : nm.f("%s.act2", bn);
                    const char* c1d = rd ? nm.f("%s.convs1.%d", bn, d) : nm.f("%s.conv1", bn);
                    const char* c2d = rd ? nm.f("%s.convs2.%d", bn, d) : nm.f("%s.conv2", bn);
                    RAD_ARCH_TRY(declare_bigvgan_act(b, nm, U.a1, a1d, a1s, lay.down_filter, co, R,
                                                     x, cu[s + 1], t1[s + 1], grp, lay.src_names,
                                                     access));
                    RAD_ARCH_TRY(declare_bigvgan_conv(b, nm, U.c1, c1d, c1s, co, co, rk[(size_t)j],
                                                      kDil[d], lay.wnorm, true, R, t1[s + 1],
                                                      cu[s + 1], 0, t2[s + 1], grp, "none",
                                                      access));
                    RAD_ARCH_TRY(declare_bigvgan_act(b, nm, U.a2, a2d, a2s, lay.down_filter, co, R,
                                                     t2[s + 1], cu[s + 1], t1[s + 1], grp,
                                                     lay.src_names, access));
                    RAD_ARCH_TRY(declare_bigvgan_conv(b, nm, U.c2, c2d, c2s, co, co, rk[(size_t)j], 1,
                                                      lay.wnorm, true, R, t1[s + 1], cu[s + 1], x,
                                                      amp[j][s + 1], grp, "none", access));
                }
            }
            avg[s + 1] = decl_b(b, nm.f("%s.s%zu.out", dn, s), RAD_F32, { R, co });
            St.op_sum = add_op(b, R, co, "f32", amp[0][s + 1], amp[1][s + 1], avg[s + 1]);
            St.op_avg = rw(b, RAD_OP(b, "add",
                                     RAD_PARAMS(RAD_RANGE("M", 1, R), RAD_INT("n", co),
                                                RAD_STR("dtype", "f32"), RAD_F64("div", 3.0)),
                                     RAD_NOWEIGHTS),
                           { avg[s + 1], amp[2][s + 1] }, { avg[s + 1] });
            if (!St.op_sum || !St.op_avg) return RAD_E_INVAL;
        }
        const int64_t Rn = rows[ns], cn = hidden >> ns;
        wav = decl_b(b, nm.f("%s.%s", dn, lay.out_buf), RAD_F32, { Rn, out });
        const char* act_dn = lay.act_decl ? lay.act_decl : lay.act_out;
        RAD_ARCH_TRY(declare_bigvgan_act(b, nm, act, nm.f("%s.%s", dn, act_dn),
                                         nm.ckpt("%s.%s", src, lay.act_out), lay.down_filter,
                                         cn, Rn, avg[ns], cu[ns], t1[ns], grp, lay.src_names,
                                         access));
        return declare_bigvgan_conv(b, nm, cout, nm.f("%s.%s", dn, lay.out_name),
                                    nm.ckpt("%s.%s", src, lay.out_name), cn, out, 7, 1, lay.wnorm,
                                    false, Rn, t1[ns], cu[ns], 0, wav, grp, lay.out_act, access);
    }

    template <typename EmitCu>
    void step(RadCtx* c, int64_t rows0, int64_t cu_len, EmitCu&& emit_cu) const {
        emit_cu(0);
        step_bigvgan_conv(c, cin, in_buf, 0, avg[0], rows0, cu[0], cu_len);
        int64_t rows = rows0;
        for (size_t s = 0; s < st.size(); ++s) {
            const BigVganStage& St = st[s];
            const int64_t R = rows * St.rate;
            emit_cu(s + 1);
            RAD_ISSUE_N(c, St.up.op, rows, brows(avg[s], rows), RAD_W(St.up.w), RAD_W(St.up.b),
                        brows(cu[s], cu_len), brows(h[s + 1], R));
            for (int j = 0; j < 3; ++j)
                for (int d = 0; d < 3; ++d) {
                    const BigVganUnit& U = St.u[j][d];
                    const rad_buf x = d == 0 ? h[s + 1] : amp[j][s + 1];
                    step_bigvgan_act(c, U.a1, x, t1[s + 1], R, cu[s + 1], cu_len);
                    step_bigvgan_conv(c, U.c1, t1[s + 1], 0, t2[s + 1], R, cu[s + 1], cu_len);
                    step_bigvgan_act(c, U.a2, t2[s + 1], t1[s + 1], R, cu[s + 1], cu_len);
                    step_bigvgan_conv(c, U.c2, t1[s + 1], x, amp[j][s + 1], R, cu[s + 1], cu_len);
                }
            RAD_ISSUE_N(c, St.op_sum, R, brows(amp[0][s + 1], R), brows(amp[1][s + 1], R),
                        brows(avg[s + 1], R));
            RAD_ISSUE_N(c, St.op_avg, R, brows(avg[s + 1], R), brows(amp[2][s + 1], R),
                        brows(avg[s + 1], R));
            rows = R;
        }
        const size_t ns = st.size();
        step_bigvgan_act(c, act, avg[ns], t1[ns], rows, cu[ns], cu_len);
        step_bigvgan_conv(c, cout, t1[ns], 0, wav, rows, cu[ns], cu_len);
    }
};

} } }  /* namespace rad::arch::audio_codec */
