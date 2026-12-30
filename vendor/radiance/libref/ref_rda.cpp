/* Raon Delta Attention (RDA): the ops specific to the Raon1MiniRDA block
 * (arch/common/rad_block_raon_rda.h). The recurrence itself is kda_update's, with the oracle's
 * bounded-sigmoid decay branch; what RDA adds over KDA is the erase/write gate, which the HF
 * oracle (modeling_raon1_mini.py, Raon1MiniRDA) realises as a fp32 scale of v before the
 * recurrence, and that is this file's op. */
#include "ref_common.h"
#include "ref_ops.h"

using namespace ref;

namespace {
/* The log-sigmoid in the two-sided stable form: -log1p(e^-x) for x >= 0, x - log1p(e^x) for
 * x < 0, so neither side ever logs the sum of a large exp. The same formula, in the same order,
 * in libavx/avx_rda.cpp: every transcendental is a double call rounded once to float and no
 * product-sum pattern exists to contract, so the two plugins give the same bits in f32. */
static inline float logsig(float x) {
    return x >= 0.0f ? -ref_log1p(ref_exp(-x)) : x - ref_log1p(ref_exp(x));
}
}

/* rda_v_scale: o = v * exp(logsigmoid(beta + delta) - logsigmoid(beta)).
 *
 * The erase/write pair: the write gate is sigmoid(beta + delta), the erase gate sigmoid(beta),
 * and the ratio of the two is the scale of v the recurrence reads. It is computed in the
 * oracle's log-domain form, all fp32: one scale per (row, head), a scalar, since one value heads
 * a run of head_v columns; the elementwise product is the only per-element work. The rounding to
 * the activation dtype is the store's, once. */
int ref_rda_v_scale(const RadArgs* a, RadStream) {
    if (!have(a, 4)) return RAD_E_INVAL;
    const RadTensor *v = &a->t[0], *beta = &a->t[1], *delta = &a->t[2], *o = &a->t[3];
    const int64_t H = p_int(a, "heads", 0), D = p_int(a, "head_v", 0);
    if (H <= 0 || D <= 0) return RAD_E_SHAPE;
    const int64_t W = H * D;
    const int64_t rows = numel(v) / W;
    if (rows <= 0 || numel(o) < rows * W || numel(beta) < rows * H || numel(delta) < rows * H)
        return RAD_E_SHAPE;

    REF_PAR_FOR(rows * W)
    for (int64_t r = 0; r < rows; ++r) {
        const int64_t vb = rowoff(v, r, W), bb = rowoff(beta, r, H),
                      db = rowoff(delta, r, H), ob = rowoff(o, r, W);
        const int64_t vs = laststride(v), bs = laststride(beta), ds = laststride(delta),
                      os = laststride(o);
        for (int64_t h = 0; h < H; ++h) {
            const float b = ldt(beta, bb + h * bs);
            const float d = ldt(delta, db + h * ds);
            const float scale = ref_exp(logsig(b + d) - logsig(b));
            const int64_t i0 = h * D;
            for (int64_t i = 0; i < D; ++i)
                stt(o, ob + (i0 + i) * os, ldt(v, vb + (i0 + i) * vs) * scale);
        }
    }
    return RAD_OK;
}
