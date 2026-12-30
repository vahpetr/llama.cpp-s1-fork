/* rad_sr_conv.h -- shared im2col_nhwc + gemm_nt_bias convolution declaration helper for
 * image super-resolution filter plugins (esrgan, realplksr, dat). */
#pragma once

#include <arch/rad_arch.h>

namespace rad {
namespace arch {

struct SrConv {
    rad_weight w = 0, b = 0;
    rad_op     col = 0, gemm = 0;
    int64_t    cin = 0, cout = 0, k = 3, side = 0;
};

/* Declare a k x k BF16 NHWC convolution (`cin` -> `cout`, optional 2x nearest upsample `up`,
 * optional epilogue activation `act`, optional residual `res`) over `P = side * side` pixels. */
inline int sr_decl_conv(RadBuilder* b, Names& nm, SrConv& c, const char* src, int64_t cin,
                        int64_t cout, int64_t k, int64_t side, int64_t up, rad_buf x,
                        rad_buf col, const char* act, rad_buf y, rad_buf res = 0,
                        bool im2col = true) {
    const char* wn = nm.f("%s.weight", src);
    const char* bn = nm.f("%s.bias", src);
    if (map_copy(b, wn, nm.ckpt("%s.weight", src)) < 0) return RAD_E_INVAL;
    if (map_copy(b, bn, nm.ckpt("%s.bias", src)) < 0) return RAD_E_INVAL;
    c.cin = cin;
    c.cout = cout;
    c.k = k;
    c.side = side;
    const int64_t K = cin * k * k;
    c.w = decl_w(b, wn, RAD_BF16, { cout, K }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(0));
    c.b = decl_w(b, bn, RAD_BF16, { cout }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(0));
    if (!c.w || !c.b) return RAD_E_INVAL;
    const int64_t P = side * side;
    if (k > 1 && im2col) {
        c.col = RAD_OP(b, "im2col_nhwc",
                       RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("cin", cin), RAD_INT("k", k),
                                  RAD_INT("stride", 1), RAD_STR("pad", "same"), RAD_INT("up", up),
                                  RAD_STR("dtype", "bf16")),
                       RAD_NOWEIGHTS);
        if (!c.col) return RAD_E_INVAL;
        if (x) rw(b, c.col, { x }, { col });
        else   rw(b, c.col, {}, { col });
    }
    c.gemm = RAD_OP(b, "gemm_nt_bias",
                    RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("N", cout), RAD_INT("K", K),
                               RAD_STR("dtype", "bf16"), RAD_STR("act", act)),
                    RAD_WEIGHTS(c.w, c.b));
    if (!c.gemm) return RAD_E_INVAL;
    const rad_buf in = k > 1 ? col : x;
    if (res) rw(b, c.gemm, { in, res }, { y });
    else     rw(b, c.gemm, { in }, { y });
    return RAD_OK;
}

}  /* namespace arch */
}  /* namespace rad */
