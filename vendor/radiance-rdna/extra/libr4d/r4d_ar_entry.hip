/* r4d_ar_entry.hip -- libr4d all-reduce host shims and init/fini.
 * Shared host implementation lives in kernelcommon/rad_ar_entry.h. */

#include "r4d_args.h"
#include "r4d_ar_gather_admit.h"
#include "r4d.h"
#include "r4d_ar_coded_w.h"
#include "r4d_ar_shards.h"
#include "r4d_ar_links.h"
#include "r4d_chain.h"
#include "r4d_ihc.h"
#include "r4d_ar_wres_i8g.h"

#define RAD_AR_PFX      r4d
#define RAD_AR_UPFX     R4D
#define RAD_AR_TAG      "r4d"
#define RAD_AR_LINK_T   R4DArLink
#define RAD_AR_AR8SET_T R4DAr8Settings
#define RAD_AR_CFG_T    R4dArCfg
#define RAD_AR_EXTENDED 1

#include "rad_ar_entry.h"

int r4d_ihc_junction_args(const RadArgs* a, r4d_ihc::R4dIhcJunction* o);

extern "C" int r4d_rad_ar_rmsnorm_ihc_junction_4rank(const RadArgs* a, RadStream s) {
    const ArInst* in = (const ArInst*)(a ? a->instance : nullptr);
    if (!in) return RAD_E_STATE;
    if (in->world != 4) return RAD_E_SHAPE;
    if (in->dtype != 0) return RAD_E_DTYPE;
    r4d_ihc::R4dIhcJunction j;
    const int rc = r4d_ihc_junction_args(a, &j);
    if (rc != RAD_OK) return rc;
    if (j.hc != 2 && j.hc != 4 && j.hc != 8) return RAD_E_UNSUPPORTED;
    if (j.ap != (long long)j.r.n) return RAD_E_STRIDE;
    if (j.M * (long long)j.r.n > in->max_numel) return RAD_E_SHAPE;
    R4dArCfg cfgv;
    r4d_cfg_ar(a, &cfgv);
    int nb = cfgv.nblocks > 0 ? cfgv.nblocks : (int)j.M;
    if (nb > (int)j.M) nb = (int)j.M;
    if (nb > 256) nb = 256;
    if (nb > in->max_blocks) nb = in->max_blocks;
    if (nb < 1) nb = 1;
    const int chain = r4d_geti_or(a, "chain", 0) != 0 && j.M <= 64 ? 1 : 0;
    const long gate = link_gate(a), early = in->host ? 0L : gate;
    const int e = r4d_ar_ihc_junction_4rank(
        in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2], in->peer_flags[0],
        in->peer_flags[1], in->peer_flags[2], in->my_scratch, in->my_flags, in->my_seq,
        in->slot16, &j, (int)in->rank, (long)(uintptr_t)s, nb, cfgv.drain, cfgv.acq,
        cfgv.pub, chain, early, early ? in->gate_ctr : 0L);
    if (e != 0) return RAD_E_SHAPE;
    return early ? RAD_LINK_ENDED : RAD_OK;
}

/* ------------------------------------------------------------------ six ranks
 * Six-rank entry points over rad_ar_entry.h's shared helpers. No link gate except the fused
 * writes' early release, as at three ranks. */
extern "C" int r4d_rad_ar_gather_6rank(const RadArgs* a, RadStream s) {
    const ArInst* in = nullptr;
    ArCall c;
    long long row = 0, dpitch = 0, spitch = 0;
    int rc = ar_gather_wide_setup(a, 6, &in, &c, &row, &dpitch, &spitch);
    if (rc != RAD_OK) return rc;
    RAD_AR_TRY("ar_gather_6rank",
        r4d_ar_gather_6rank(in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2], in->peer_scratch[3], in->peer_scratch[4],
                            in->peer_flags[0], in->peer_flags[1], in->peer_flags[2], in->peer_flags[3], in->peer_flags[4],
                            in->my_scratch, in->my_flags, in->my_seq, in->slot16,
                            c.inp, c.out, c.numel, in->dtype, in->rank, (long)row,
                            (long)(uintptr_t)s, c.nblocks, c.nthreads, c.drain, c.acq, c.pub,
                            (long)dpitch, (long)spitch));
    return RAD_OK;
}

extern "C" int r4d_rad_ar_oneshot_6rank_exact(const RadArgs* a, RadStream s) {
    ArCall c;
    int rc = ar_setup(a, &c, 0);
    if (rc != RAD_OK) return rc;
    if (c.in->world != 6) return RAD_E_SHAPE;
    const ArInst* in = c.in;
    RAD_AR_TRY("ar_oneshot_6rank_exact",
        r4d_ar_oneshot_6rank_exact(in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2], in->peer_scratch[3], in->peer_scratch[4],
                                   in->peer_flags[0], in->peer_flags[1], in->peer_flags[2], in->peer_flags[3], in->peer_flags[4],
                                   in->my_scratch, in->my_flags, in->my_seq, in->slot16,
                                   c.inp, c.out, c.numel, in->dtype, in->rank,
                                   (long)(uintptr_t)s, c.nblocks, c.nthreads, c.drain, c.acq,
                                   c.pub));
    return RAD_OK;
}

extern "C" int r4d_rad_ar_twoshot_6rank_exact(const RadArgs* a, RadStream s) {
    ArCall c;
    int rc = ar_setup(a, &c, 1);
    if (rc != RAD_OK) return rc;
    if (c.in->world != 6) return RAD_E_SHAPE;
    if (c.numel > R4D_AR_TWOSHOT_WIDE_MAX_ELEMS) return RAD_E_SHAPE;
    const long words16 = c.numel * c.in->esize / 16;
    if (words16 < c.in->world) return RAD_E_SHAPE;
    const long sh_max = (words16 + c.in->world - 1) / c.in->world;
    if (2 * sh_max * 16 > c.in->slot_bytes) return RAD_E_SCRATCH;
    const ArInst* in = c.in;
    RAD_AR_TRY("ar_twoshot_6rank_exact",
        r4d_ar_twoshot_6rank_exact(in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2], in->peer_scratch[3], in->peer_scratch[4],
                                   in->peer_flags[0], in->peer_flags[1], in->peer_flags[2], in->peer_flags[3], in->peer_flags[4],
                                   in->my_scratch, in->my_flags, in->my_seq, in->slot16,
                                   c.inp, c.out, c.numel, in->dtype, in->rank,
                                   (long)(uintptr_t)s, c.nblocks, c.nthreads, c.drain, c.acq,
                                   c.pub));
    return RAD_OK;
}

extern "C" int r4d_rad_ar_gather_hc_write_6rank(const RadArgs* a, RadStream s) {
    const ArInst* in = (const ArInst*)(a ? a->instance : nullptr);
    if (!in) return RAD_E_STATE;
    if (in->world != 6) return RAD_E_SHAPE;
    if (in->dtype != 0) return RAD_E_DTYPE;

    GatherHcWriteArgs g;
    const int arc = ar_gather_hc_write_args(a, in, &g);
    if (arc != RAD_OK) return arc;
    if (g.wire != 0) return RAD_E_UNSUPPORTED;

    R4dArCfg cfgv;
    r4d_cfg_ar(a, &cfgv);
    const long words16 = (long)(g.M * g.n * 2 / 16);
    int nblocks = cfgv.nblocks > 0 ? cfgv.nblocks : nb_for(words16, in->nb_cap);
    if (nblocks > in->max_blocks) nblocks = in->max_blocks;
    const long gate = link_gate(a), early = in->host ? 0L : gate;

    RAD_AR_TRY("ar_gather_hc_write_6rank",
        r4d_ar_gather_hc_write_6rank(
            in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2], in->peer_scratch[3], in->peer_scratch[4],
            in->peer_flags[0], in->peer_flags[1], in->peer_flags[2], in->peer_flags[3], in->peer_flags[4],
            in->my_scratch, in->my_flags, in->my_seq, in->slot16,
            r4d_addr(g.y), r4d_addr(g.inj), r4d_addr(g.h), (long)g.M, (long)g.n, (long)g.hc,
            (long)g.irow, (long)g.hrow, r4d_addr(g.ye), r4d_addr(g.ew), r4d_addr(g.so),
            g.sh ? r4d_addr(g.sh) : 0L, g.sh ? r4d_addr(g.sg) : 0L, (long)g.ye_ld,
            (long)g.ew_ld, (long)g.sh_ld, (long)g.sg_ld, (long)g.top_k, (long)g.sig,
            (long)in->rank, (long)(uintptr_t)s, nblocks, cfgv.nthreads, cfgv.drain, cfgv.acq,
            cfgv.pub, g.has_inv ? (long)(uintptr_t)a->scratch : 0L, early,
            early ? in->gate_ctr : 0L));
    return early ? RAD_LINK_ENDED : RAD_OK;
}

extern "C" int r4d_rad_ar_hc_write_6rank(const RadArgs* a, RadStream s) {
    const ArInst* in = (const ArInst*)(a ? a->instance : nullptr);
    if (!in) return RAD_E_STATE;
    if (in->world != 6) return RAD_E_SHAPE;
    if (in->dtype != 0) return RAD_E_DTYPE;

    HcWriteArgs w;
    const int arc = ar_hc_write_args(a, in, &w);
    if (arc != RAD_OK) return arc;
    if (w.wire != 0) return RAD_E_UNSUPPORTED;

    R4dArCfg cfgv;
    r4d_cfg_ar(a, &cfgv);
    const long words16 = (long)(w.M * w.n * 2 / 16);
    int nblocks = cfgv.nblocks > 0 ? cfgv.nblocks : nb_for(words16, in->nb_cap);
    if (nblocks > in->max_blocks) nblocks = in->max_blocks;
    /* The two-rank fused write's release, at width: the reduce and the write behind the
     * handshake are local VRAM traffic, so the kernel ends the hold once the pushes land. */
    const long gate = link_gate(a), early = in->host ? 0L : gate;

    RAD_AR_TRY("ar_hc_write_6rank",
        r4d_ar_hc_write_6rank(in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2], in->peer_scratch[3], in->peer_scratch[4],
                              in->peer_flags[0], in->peer_flags[1], in->peer_flags[2], in->peer_flags[3], in->peer_flags[4],
                              in->my_scratch, in->my_flags, in->my_seq, in->slot16,
                              r4d_addr(w.y), r4d_addr(w.inj), r4d_addr(w.h),
                              (long)w.M, (long)w.n, (long)w.hc, (long)w.irow, (long)w.hrow,
                              (long)in->rank, (long)(uintptr_t)s, nblocks, cfgv.nthreads,
                              cfgv.drain, cfgv.acq, cfgv.pub, early,
                              early ? in->gate_ctr : 0L));
    return early ? RAD_LINK_ENDED : RAD_OK;
}

extern "C" void r4d_ar_wres_write_4rank_coded(
    long peer_scratch0, long peer_scratch1, long peer_scratch2,
    long peer_flags0, long peer_flags1, long peer_flags2,
    long my_scratch, long my_flags, long seq_ctrs, long slot_stride16,
    long u, long u2, long wl, long rl, long s_buf,
    long M, long n, long ns, long sld, long wbf16, long wst, long rbf16, long rst,
    double mf, long rank, long stream, long nblocks, long nthreads,
    long drain, long acq, long pub, long gate, long gate_ctr, long chain);

extern "C" int r4d_rad_ar_wres_write_4rank(const RadArgs* a, RadStream s) {
    const ArInst* in = (const ArInst*)(a ? a->instance : nullptr);
    if (!in) return RAD_E_STATE;
    if (in->world != 4) return RAD_E_SHAPE;
    if (in->dtype != 0) return RAD_E_DTYPE;
    if (!a || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor* u  = r4d_opt(a, 0);
    const RadTensor* u2 = r4d_opt(a, 1);
    const RadTensor* wl = r4d_opt(a, 2);
    const RadTensor* rl = r4d_opt(a, 3);
    const RadTensor* st = r4d_opt(a, 4);
    if (!u || !wl || !rl || !st || !u->data || !wl->data || !rl->data || !st->data)
        return RAD_E_INVAL;
    if (u2 && !u2->data) u2 = nullptr;
    if (u->dtype != RAD_BF16 || st->dtype != RAD_BF16 || (u2 && u2->dtype != RAD_BF16))
        return RAD_E_DTYPE;
    if ((wl->dtype != RAD_F32 && wl->dtype != RAD_BF16) ||
        (rl->dtype != RAD_F32 && rl->dtype != RAD_BF16))
        return RAD_E_DTYPE;
    const long long n = r4d_geti_or(a, "n", 0), ns = r4d_geti_or(a, "streams", 0);
    const double mf = r4d_getf(a, "max_forget", -1.0);
    if (n <= 0 || (n & 63) || ns < 1 || ns > 8 || !(mf >= 0.0 && mf <= 1.0)) return RAD_E_SHAPE;
    if (r4d_numel(wl) < ns || r4d_numel(rl) < ns) return RAD_E_SHAPE;
    const long wst = wl->rank >= 1 && wl->stride[wl->rank - 1] > 0 ? (long)wl->stride[wl->rank - 1] : 1;
    const long rst = rl->rank >= 1 && rl->stride[rl->rank - 1] > 0 ? (long)rl->stride[rl->rank - 1] : 1;
    long long M = 0, urows = 0, u2rows = 0;
    const long long sld = r4d_rows_pitch(st, ns * n, &M);
    const long long uld = r4d_rows_pitch(u, n, &urows);
    const long long u2ld = u2 ? r4d_rows_pitch(u2, n, &u2rows) : n;
    if (sld < 0 || uld < 0 || u2ld < 0) return RAD_E_STRIDE;
    if (M <= 0 || urows < M || (u2 && u2rows < M)) return RAD_E_SHAPE;
    if (uld != n || u2ld != n || (sld & 7)) return RAD_E_STRIDE;
    if (((uintptr_t)u->data & 15u) || ((uintptr_t)st->data & 15u) ||
        (u2 && ((uintptr_t)u2->data & 15u)))
        return RAD_E_ALIGN;
    if (u->data == st->data || (u2 && u2->data == st->data)) return RAD_E_INVAL;
    const long wcap = in->window;
    if (wcap <= 0) return RAD_E_SHAPE;
    long rows_w = M;
    if (M * n > wcap) {
        rows_w = wcap / n;
        if (rows_w < 1) return RAD_E_SHAPE;
    }
    R4dArCfg cfgv;
    r4d_cfg_ar(a, &cfgv);
    const long chain = (long)r4d_geti_or(a, "chain", 0);
    int nb = cfgv.nblocks > 0 ? cfgv.nblocks : 32;
    if (nb > in->max_blocks) nb = in->max_blocks;
    if (nb < 1) nb = 1;
    const long gate = link_gate(a), early = in->host ? 0L : gate;
    for (long r0 = 0; r0 < M; r0 += rows_w) {
        const long mm = (M - r0 < rows_w) ? (M - r0) : rows_w;
        const long ew = (r0 + mm < M) ? 0L : early;
        traffic_uncounted_rank();
        RAD_AR_TRY("ar_wres_write_4rank",
            r4d_ar_wres_write_4rank_coded(
                in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2],
                in->peer_flags[0], in->peer_flags[1], in->peer_flags[2],
                in->my_scratch, in->my_flags, in->my_seq, in->slot16,
                r4d_addr(u) + r0 * n * 2,
                u2 ? r4d_addr(u2) + r0 * n * 2 : 0L,
                r4d_addr(wl), r4d_addr(rl),
                r4d_addr(st) + r0 * sld * 2,
                mm, (long)n, (long)ns, (long)sld,
                wl->dtype == RAD_BF16 ? 1L : 0L, wst,
                rl->dtype == RAD_BF16 ? 1L : 0L, rst,
                mf, in->rank, (long)(uintptr_t)s, nb, 256L,
                cfgv.drain, cfgv.acq, cfgv.pub, ew,
                ew ? in->gate_ctr : 0L, chain));
        if (ew) return RAD_LINK_ENDED;
    }
    return RAD_OK;
}

extern "C" int r4d_rad_ar_wres_write(const RadArgs* a, RadStream s) {
    const ArInst* in = (const ArInst*)(a ? a->instance : nullptr);
    if (!in) return RAD_E_STATE;
    if (in->world != 2) return RAD_E_SHAPE;
    if (in->dtype != 0) return RAD_E_DTYPE;
    if (!a || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor* u  = r4d_opt(a, 0);
    const RadTensor* u2 = r4d_opt(a, 1);
    const RadTensor* wl = r4d_opt(a, 2);
    const RadTensor* rl = r4d_opt(a, 3);
    const RadTensor* st = r4d_opt(a, 4);
    if (!u || !wl || !rl || !st || !u->data || !wl->data || !rl->data || !st->data)
        return RAD_E_INVAL;
    if (u2 && !u2->data) u2 = nullptr;
    if (u->dtype != RAD_BF16 || st->dtype != RAD_BF16 || (u2 && u2->dtype != RAD_BF16))
        return RAD_E_DTYPE;
    if ((wl->dtype != RAD_F32 && wl->dtype != RAD_BF16) ||
        (rl->dtype != RAD_F32 && rl->dtype != RAD_BF16))
        return RAD_E_DTYPE;
    const long long n = r4d_geti_or(a, "n", 0), ns = r4d_geti_or(a, "streams", 0);
    const double mf = r4d_getf(a, "max_forget", -1.0);
    if (n <= 0 || (n & 7) || ns < 1 || ns > 8 || !(mf >= 0.0 && mf <= 1.0)) return RAD_E_SHAPE;
    if (r4d_numel(wl) < ns || r4d_numel(rl) < ns) return RAD_E_SHAPE;
    const long wst = wl->rank >= 1 && wl->stride[wl->rank - 1] > 0 ? (long)wl->stride[wl->rank - 1] : 1;
    const long rst = rl->rank >= 1 && rl->stride[rl->rank - 1] > 0 ? (long)rl->stride[rl->rank - 1] : 1;
    long long M = 0, urows = 0, u2rows = 0;
    const long long sld = r4d_rows_pitch(st, ns * n, &M);
    const long long uld = r4d_rows_pitch(u, n, &urows);
    const long long u2ld = u2 ? r4d_rows_pitch(u2, n, &u2rows) : n;
    if (sld < 0 || uld < 0 || u2ld < 0) return RAD_E_STRIDE;
    if (M <= 0 || urows < M || (u2 && u2rows < M)) return RAD_E_SHAPE;
    if (uld != n || u2ld != n || (sld & 7)) return RAD_E_STRIDE;
    if (((uintptr_t)u->data & 15u) || ((uintptr_t)st->data & 15u) ||
        (u2 && ((uintptr_t)u2->data & 15u)))
        return RAD_E_ALIGN;
    if (u->data == st->data || (u2 && u2->data == st->data)) return RAD_E_INVAL;
    const long words16 = (long)(M * n * 2 / 16);
    if (words16 > in->slot16) return RAD_E_SCRATCH;

    R4dArCfg cfgv;
    r4d_cfg_ar(a, &cfgv);
    const long coded = ar_coded(a, in, words16);
    const long chain = (long)r4d_geti_or(a, "chain", 0);
    int nblocks = cfgv.nblocks > 0 ? cfgv.nblocks
                                   : nb_for(words16, coded ? R4D_AR_CODED_NB_CAP : in->nb_cap);
    if (cfgv.nblocks <= 0 && !coded && chain && !in->host)
        nblocks = ar_hc_reg_nb(nblocks, words16, cfgv.nthreads, ns, in->nb_cap);
    if (nblocks > in->max_blocks) nblocks = in->max_blocks;
    const long gate = link_gate(a), early = in->host ? 0L : gate;
    traffic_uncounted_rank();
    RAD_AR_TRY("ar_wres_write",
        r4d_ar_wres_write(in->peer_scratch[0], in->my_scratch, in->peer_flags[0], in->my_flags,
                          in->my_seq, in->slot16, r4d_addr(u), u2 ? r4d_addr(u2) : 0L,
                          r4d_addr(wl), r4d_addr(rl), r4d_addr(st), (long)M, (long)n, (long)ns,
                          (long)sld, wl->dtype == RAD_BF16 ? 1L : 0L, wst,
                          rl->dtype == RAD_BF16 ? 1L : 0L, rst, mf, (long)(uintptr_t)s, nblocks,
                          coded ? R4D_AR_CODED_THREADS : cfgv.nthreads, cfgv.drain, cfgv.acq,
                          early, early ? in->gate_ctr : 0L, in->my_stage, chain, coded));
    return early ? RAD_LINK_ENDED : RAD_OK;
}

/* ------------------------------------------------ fused gather + ar + rmsnorm + had + quant_i8g
 * Operands:
 *   [0] y_expert (BF16)  [1] expert_w (F32/BF16)  [2] sorted_tok (I32; inv when inv_given != 0)
 *   [3] w (F32/BF16)     [4] q (I8)               [5] scale (F32)
 *   [6] out_bf16 (BF16, opt)                      [7] x_out (BF16, opt)
 * Exact wire only, two ranks, shares the ar_ln_init / ar_ln_win_init instance. */
enum {
    AGQ_YE = 0, AGQ_EW, AGQ_SORTED, AGQ_W, AGQ_Q, AGQ_SCALE, AGQ_OUTBF16, AGQ_XOUT
};

extern "C" int64_t r4d_rad_ar_gather_rmsnorm_had_quant_i8g_scratch(const RadArgs* a) {
    if (!a) return 0;
    if (pgeti_hi(a->p, a->n_p, "wire", 0) != 0) return 0;
    const long long M = pgeti_hi(a->p, a->n_p, "M", 0);
    const long long n = pgeti_hi(a->p, a->n_p, "n", 0);
    const long long k = pgeti_hi(a->p, a->n_p, "top_k", 0);
    const long long inv_given = pgeti_hi(a->p, a->n_p, "inv_given", 0);
    if (M <= 0 || n <= 0 || k <= 0) return 0;
    const int64_t inv_bytes = inv_given ? 0 : (int64_t)align16((long)(M * k * (long long)sizeof(int)));
    int64_t ring_bytes = 0;
    /* Two-stage per-block ring buffer for the row-staged coded prefill kernel (up to
     * R4D_AR_CODED_NB_CAP blocks, S=8 for M >= nb*8 and S=1 for smaller M). Decode bands
     * (M <= 32, n <= 1024) stay in registers and need no ring buffer. */
    if ((n % 256) == 0 && (M > 64 || n > 1024)) {
        const long long nb_cap = R4D_AR_CODED_NB_CAP;
        const long long s1_rows = (M < nb_cap * 4 ? M : nb_cap * 4) + nb_cap;
        const long long s4_rows = (M + 1) / 2 + 2 * nb_cap;
        const long long ring_rows = s1_rows > s4_rows ? s1_rows : s4_rows;
        ring_bytes = (int64_t)align16((long)(ring_rows * n * 2));
    }
    return inv_bytes + ring_bytes;
}

extern "C" int r4d_rad_ar_gather_rmsnorm_had_quant_i8g(const RadArgs* a, RadStream s) {
    traffic_uncounted_rank();
    const ArInst* in = (const ArInst*)(a ? a->instance : nullptr);
    if (!in) return RAD_E_STATE;
    if (in->world != 2) return RAD_E_SHAPE;
    if (in->dtype != 0) return RAD_E_DTYPE;

    const RadTensor* ye = r4d_opt(a, AGQ_YE);
    const RadTensor* ew = r4d_opt(a, AGQ_EW);
    const RadTensor* so = r4d_opt(a, AGQ_SORTED);
    const RadTensor* w  = r4d_opt(a, AGQ_W);
    const RadTensor* q  = r4d_opt(a, AGQ_Q);
    const RadTensor* sc = r4d_opt(a, AGQ_SCALE);
    const RadTensor* ob = r4d_opt(a, AGQ_OUTBF16);
    const RadTensor* xo = r4d_opt(a, AGQ_XOUT);
    if (!ye || !ew || !so || !w || !q || !sc) return RAD_E_INVAL;
    if (ye->dtype != RAD_BF16 || q->dtype != RAD_I8 || sc->dtype != RAD_F32 ||
        so->dtype != RAD_I32)
        return RAD_E_DTYPE;
    if (ew->dtype != RAD_F32 && ew->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (w->dtype != RAD_F32 && w->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (ob && ob->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (xo && xo->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (!r4d_contig(w) || !r4d_contig(so)) return RAD_E_STRIDE;

    if (q->rank != 2 || sc->rank != 2) return RAD_E_SHAPE;
    if (ob && ob->rank != 2) return RAD_E_SHAPE;
    if (xo && xo->rank != 2) return RAD_E_SHAPE;
    const long long M = q->shape[0], K = q->shape[1];
    if (M < 1 || K < 1 || M * K > in->max_numel || (K % 8)) return RAD_E_SHAPE;
    if (r4d_geti_or(a, "n", K) != K) return RAD_E_SHAPE;
    if (r4d_geti_or(a, "world_size", in->world) != in->world) return RAD_E_SHAPE;
    if (const char* dt = r4d_gets(a, "dtype"))
        if (std::strcmp(dt, "bf16") != 0) return RAD_E_DTYPE;
    if (r4d_geti_or(a, "wire", 0) != 0) return RAD_E_UNSUPPORTED;

    const long long top_k = r4d_geti_or(a, "top_k", 0);
    if (top_k < 1 || top_k > 64) return RAD_E_SHAPE;
    const long long grp = r4d_geti_or(a, "group", R4D_I8_GROUP);
    if ((grp != R4D_I8_GROUP && grp != R4D_I8_GROUP_WIDE) || (K % grp)) return RAD_E_SHAPE;
    const long long nkb = K / grp;
    if (r4d_numel(w) != K) return RAD_E_SHAPE;
    if (sc->shape[0] != M || sc->shape[1] != nkb) return RAD_E_SHAPE;
    if (ob && (ob->shape[0] != M || ob->shape[1] != K)) return RAD_E_SHAPE;
    if (xo && (xo->shape[0] != M || xo->shape[1] != K)) return RAD_E_SHAPE;

    const long long T = M * top_k;
    long long Te = 0, Mw = 0;
    const long long ye_ld = r4d_rows_pitch(ye, K, &Te);
    const long long ew_ld = r4d_rows_pitch(ew, top_k, &Mw);
    if (ye_ld < 0 || ew_ld < 0 || Te < T || Mw < M) return RAD_E_STRIDE;
    if ((ye_ld % 8) || !r4d_aligned(ye->data, 16)) return RAD_E_ALIGN;
    if (r4d_numel(so) < T) return RAD_E_SHAPE;

    const long long qp = r4d_row_pitch(q), sp = r4d_row_pitch(sc);
    const long long yp = ob ? r4d_row_pitch(ob) : 0;
    const long long xp = xo ? r4d_row_pitch(xo) : 0;
    if (qp < 0 || sp < 0 || yp < 0 || xp < 0) return RAD_E_STRIDE;
    if (xo && ((xp % 8) || !r4d_aligned(xo->data, 16))) return RAD_E_ALIGN;

    const float eps  = (float)r4d_getf(a, "eps", 1e-6);
    const float wadd = (float)r4d_getf(a, "wadd", 0.0);
    const int w_f32  = (w->dtype == RAD_F32) ? 1 : 0;
    const int ew_f32 = (ew->dtype == RAD_F32) ? 1 : 0;
    const int inv_given = r4d_geti_or(a, "inv_given", 0) != 0 ? 1 : 0;
    const int chain = r4d_geti_or(a, "chain", 0) != 0 ? 1 : 0;

    const long wcap = ar_window_elems(in);
    if (wcap <= 0) return RAD_E_SHAPE;
    long rows_w = (long)M;
    if (M * K > wcap) { rows_w = wcap / (long)K; if (rows_w < 1) return RAD_E_SHAPE; }

    const long long inv_bytes = inv_given ? 0 : (long long)align16((long)(T * (long long)sizeof(int)));
    const long inv_scratch = (!inv_given && a->scratch && a->scratch_bytes >= inv_bytes)
                                 ? (long)(uintptr_t)a->scratch
                                 : 0L;
    long ring_scratch = (a->scratch && a->scratch_bytes > inv_bytes)
                            ? ((long)(uintptr_t)a->scratch + (long)inv_bytes)
                            : 0L;
    long ring_bytes = ring_scratch ? (long)(a->scratch_bytes - inv_bytes) : 0L;
    if (ring_scratch && !r4d_aligned((const void*)ring_scratch, 16)) {
        ring_scratch = 0L;
        ring_bytes = 0L;
    }

    int win_inv_given = inv_given;
    long win_so_base = r4d_addr(so);
    if (rows_w < M && !inv_given) {
        /* sorted_tok holds global [0, M*top_k) indices; build the inverse table once before
         * windowing so each window reads its own [r0*top_k, (r0+mm)*top_k) slice. */
        if (!inv_scratch) return RAD_E_SCRATCH;
        if (r4d_ar_gather_inv(inv_scratch, r4d_addr(so), (long)T, (long)(uintptr_t)s) != 0)
            return RAD_E_DEVICE;
        win_inv_given = 1;
        win_so_base = inv_scratch;
    }

    R4dArCfg cfgv;
    r4d_cfg_ar(a, &cfgv);
    const long gate = link_gate(a), early = in->host ? 0L : gate;
    const long ew_esize = ew_f32 ? 4L : 2L;

    const int overlap = r4d_geti_or(a, "overlap", 0) != 0 ? 1 : 0;
    for (long r0 = 0; r0 < M; r0 += rows_w) {
        const long long mm = M - r0 < rows_w ? M - r0 : rows_w;
        const long words16 = (long)(mm * K * 2 / 16);
        const int coded = ((K % 256) == 0) ? (int)ar_coded(a, in, words16) : 0;
        int nbw = 1;
        if (cfgv.nblocks > 0) {
            nbw = cfgv.nblocks < (int)mm ? cfgv.nblocks : (int)mm;
        } else if (coded) {
            const int nbc = nb_for(words16, R4D_AR_CODED_NB_CAP);
            nbw = nbc < (int)mm ? nbc : (int)mm;
        } else if (!in->host && K <= 1024 && mm <= 64) {
            nbw = (mm <= 32) ? (int)mm : 32;
        } else {
            const int nbp = nb_for(words16, in->nb_cap);
            nbw = nbp < (int)mm ? nbp : (int)mm;
        }
        if (overlap && cfgv.nblocks <= 0 && mm > 64 && nbw > 8) nbw = 8;
        if (nbw > in->max_blocks) nbw = in->max_blocks;
        if (nbw < 1) nbw = 1;
        const long ew_gate = (r0 + mm < M) ? 0L : early;
        const long so_ptr = win_inv_given ? (win_so_base + r0 * (long)top_k * 4L) : win_so_base;
        const int e = r4d_ar_gather_rmsnorm_had_quant_i8g(
            in->peer_scratch[0], in->my_scratch, in->peer_flags[0], in->my_flags, in->my_seq,
            in->slot16, r4d_addr(ye), r4d_addr(ew) + r0 * (long)ew_ld * ew_esize, so_ptr,
            r4d_addr(w), r4d_addr(q) + r0 * (long)qp, r4d_addr(sc) + r0 * (long)sp * 4L,
            ob ? r4d_addr(ob) + r0 * (long)yp * 2L : 0L,
            xo ? r4d_addr(xo) + r0 * (long)xp * 2L : 0L,
            (int)mm, (int)K, (int)top_k, eps, wadd, w_f32, ew_f32, win_inv_given,
            (int)ye_ld, (int)ew_ld, (int)yp, (int)xp, (int)qp, (int)sp,
            (long)(uintptr_t)s, nbw, 0, cfgv.drain, cfgv.acq,
            win_inv_given ? 0L : inv_scratch, ring_scratch, ring_bytes,
            in->my_stage, (int)grp, (rows_w < M) ? 0 : chain,
            ew_gate, ew_gate ? in->gate_ctr : 0L, coded);
        if (e != 0) return RAD_E_SHAPE;
    }
    return early ? RAD_LINK_ENDED : RAD_OK;
}

/* ------------------------------------------------ fused ar + wres_write + 1/2-port read_had_i8g
 * Operands:
 *   [0] u (BF16)       [1] u2 (BF16, opt)  [2] w (F32/BF16)    [3] ret (F32/BF16)  [4] s (BF16 io)
 *   [5] r0 (F32/BF16)  [6] w0 (F32/BF16)   [7] q0 (I8)         [8] s0 (F32)        [9] y0 (BF16, opt)
 *   [10] r1 (opt)      [11] w1 (opt)       [12] q1 (I8, opt)   [13] s1 (F32, opt)  [14] y1 (BF16, opt)
 * Exact wire only, two ranks, shares the r4d_rad_ar_ln_init instance. */
extern "C" int r4d_rad_ar_wres_write_read_had_quant_i8g(const RadArgs* a, RadStream s) {
    const ArInst* in = (const ArInst*)(a ? a->instance : nullptr);
    if (!in) return RAD_E_STATE;
    if (in->world != 2) return RAD_E_SHAPE;
    if (in->dtype != 0) return RAD_E_DTYPE;
    if (!a || a->n_t < 9) return RAD_E_INVAL;

    const RadTensor* u  = r4d_opt(a, 0);
    const RadTensor* u2 = r4d_opt(a, 1);
    const RadTensor* wl = r4d_opt(a, 2);
    const RadTensor* rl = r4d_opt(a, 3);
    const RadTensor* st = r4d_opt(a, 4);
    const RadTensor* rp[2] = { r4d_opt(a, 5), a->n_t > 10 ? r4d_opt(a, 10) : nullptr };
    const RadTensor* wp[2] = { r4d_opt(a, 6), a->n_t > 11 ? r4d_opt(a, 11) : nullptr };
    const RadTensor* qp[2] = { r4d_opt(a, 7), a->n_t > 12 ? r4d_opt(a, 12) : nullptr };
    const RadTensor* sp[2] = { r4d_opt(a, 8), a->n_t > 13 ? r4d_opt(a, 13) : nullptr };
    const RadTensor* yp[2] = { a->n_t > 9 ? r4d_opt(a, 9) : nullptr,
                               a->n_t > 14 ? r4d_opt(a, 14) : nullptr };
    if (u2 && !u2->data) u2 = nullptr;
    for (int p = 0; p < 2; ++p) {
        if (yp[p] && !yp[p]->data) yp[p] = nullptr;
    }
    if (rp[1] && !rp[1]->data) rp[1] = nullptr;
    if (wp[1] && !wp[1]->data) wp[1] = nullptr;
    if (qp[1] && !qp[1]->data) qp[1] = nullptr;
    if (sp[1] && !sp[1]->data) sp[1] = nullptr;

    if (!u || !wl || !rl || !st || !rp[0] || !wp[0] || !qp[0] || !sp[0] ||
        !u->data || !wl->data || !rl->data || !st->data ||
        !rp[0]->data || !wp[0]->data || !qp[0]->data || !sp[0]->data)
        return RAD_E_INVAL;
    if ((rp[1] != nullptr) != (wp[1] != nullptr) ||
        (rp[1] != nullptr) != (qp[1] != nullptr) ||
        (rp[1] != nullptr) != (sp[1] != nullptr) ||
        (yp[1] && !rp[1]))
        return RAD_E_INVAL;
    const int ports = rp[1] ? 2 : 1;

    if (u->dtype != RAD_BF16 || st->dtype != RAD_BF16 || (u2 && u2->dtype != RAD_BF16))
        return RAD_E_DTYPE;
    if ((wl->dtype != RAD_F32 && wl->dtype != RAD_BF16) ||
        (rl->dtype != RAD_F32 && rl->dtype != RAD_BF16))
        return RAD_E_DTYPE;
    if (wp[0]->dtype != RAD_F32 && wp[0]->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (ports == 2 && wp[1]->dtype != wp[0]->dtype) return RAD_E_DTYPE;

    const long long n = r4d_geti_or(a, "n", 0);
    const long long ns = r4d_geti_or(a, "streams", 0);
    const long long grp = r4d_geti_or(a, "group", R4D_I8_GROUP);
    const double mf = r4d_getf(a, "max_forget", -1.0);
    const double eps = r4d_getf(a, "eps", -1.0);
    const double wadd = r4d_getf(a, "wadd", 0.0);
    if (r4d_geti_or(a, "world_size", in->world) != in->world) return RAD_E_SHAPE;
    if (const char* dt = r4d_gets(a, "dtype"))
        if (std::strcmp(dt, "bf16") != 0) return RAD_E_DTYPE;
    if (grp != R4D_I8_GROUP && grp != R4D_I8_GROUP_WIDE) return RAD_E_SHAPE;
    if (n <= 0 || n > 24576 || (n % grp) != 0 || ns < 1 || ns > 8) return RAD_E_SHAPE;
    if (!(mf >= 0.0 && mf <= 1.0) || !(eps >= 0.0)) return RAD_E_INVAL;
    if (r4d_numel(wl) < ns || r4d_numel(rl) < ns) return RAD_E_SHAPE;
    if (u->data == st->data || (u2 && u2->data == st->data)) return RAD_E_INVAL;

    const long long nkb = n / grp;
    long long M = 0, urows = 0, u2rows = 0;
    const long long sld = r4d_rows_pitch(st, ns * n, &M);
    const long long uld = r4d_rows_pitch(u, n, &urows);
    const long long u2ld = u2 ? r4d_rows_pitch(u2, n, &u2rows) : n;
    if (sld < 0 || uld < 0 || u2ld < 0) return RAD_E_STRIDE;
    if (M <= 0 || M > 0x7fffffffLL || urows < M || (u2 && u2rows < M)) return RAD_E_SHAPE;
    if (uld != n || u2ld != n || (sld & 7)) return RAD_E_STRIDE;
    if (((uintptr_t)u->data & 15u) || ((uintptr_t)st->data & 15u) ||
        (u2 && ((uintptr_t)u2->data & 15u)))
        return RAD_E_ALIGN;

    if (u->data == st->data || (u2 && u2->data == st->data)) return RAD_E_INVAL;
    const long words16 = (long)(M * n * 2 / 16);
    if (words16 > in->slot16) return RAD_E_SCRATCH;

    R4dArWresI8gArgs A;
    std::memset(&A, 0, sizeof(A));
    A.u = u->data;
    A.u2 = u2 ? u2->data : nullptr;
    A.wl = wl->data;
    A.rl = rl->data;
    A.s_buf = (uint16_t*)st->data;
    A.sld = (long)sld;
    A.wst = wl->rank >= 1 && wl->stride[wl->rank - 1] > 0 ? (long)wl->stride[wl->rank - 1] : 1;
    A.rst = rl->rank >= 1 && rl->stride[rl->rank - 1] > 0 ? (long)rl->stride[rl->rank - 1] : 1;
    A.M = (int)M;
    A.n = (int)n;
    A.ns = (int)ns;
    A.nkb = (int)nkb;
    A.wbf16 = wl->dtype == RAD_BF16 ? 1 : 0;
    A.rbf16 = rl->dtype == RAD_BF16 ? 1 : 0;
    A.wf32 = wp[0]->dtype == RAD_F32 ? 1 : 0;
    A.mf = (float)mf;
    A.eps = (float)eps;
    A.wadd = (float)wadd;

    for (int p = 0; p < ports; ++p) {
        if ((rp[p]->dtype != RAD_F32 && rp[p]->dtype != RAD_BF16) ||
            qp[p]->dtype != RAD_I8 || sp[p]->dtype != RAD_F32 ||
            (yp[p] && yp[p]->dtype != RAD_BF16))
            return RAD_E_DTYPE;
        if (r4d_numel(rp[p]) < ns || r4d_numel(wp[p]) < n) return RAD_E_SHAPE;
        if (!r4d_contig(wp[p])) return RAD_E_STRIDE;
        long long qrows = 0, scrows = 0, yrows = 0;
        const long long qld = r4d_rows_pitch(qp[p], n, &qrows);
        const long long scld = r4d_rows_pitch(sp[p], nkb, &scrows);
        const long long yld = yp[p] ? r4d_rows_pitch(yp[p], n, &yrows) : 0;
        if (qld < 0 || scld < 0 || yld < 0) return RAD_E_STRIDE;
        if (qrows < M || scrows < M || (yp[p] && yrows < M)) return RAD_E_SHAPE;
        if ((qld & 3) || ((uintptr_t)qp[p]->data & 3u)) return RAD_E_STRIDE;
        A.r[p] = rp[p]->data;
        A.w[p] = wp[p]->data;
        A.q[p] = (uint8_t*)qp[p]->data;
        A.sc[p] = (float*)sp[p]->data;
        A.y[p] = yp[p] ? (uint16_t*)yp[p]->data : nullptr;
        A.rst_p[p] = rp[p]->rank >= 1 && rp[p]->stride[rp[p]->rank - 1] > 0
                         ? (long)rp[p]->stride[rp[p]->rank - 1] : 1;
        A.qld[p] = (long)qld;
        A.scld[p] = (long)scld;
        A.yld[p] = (long)yld;
        A.pbf16[p] = rp[p]->dtype == RAD_BF16 ? 1 : 0;
        A.yvec[p] = (yp[p] && (yld & 3) == 0 && ((uintptr_t)yp[p]->data & 7u) == 0) ? 1 : 0;
    }

    R4dArCfg cfgv;
    r4d_cfg_ar(a, &cfgv);
    const int coded = ((n % 256) == 0) ? (int)ar_coded(a, in, words16) : 0;
    const int chain = (r4d_geti_or(a, "chain", 0) != 0 && M <= 64) ? 1 : 0;
    const int overlap = r4d_geti_or(a, "overlap", 0) != 0 ? 1 : 0;
    int nblocks = 1;
    if (cfgv.nblocks > 0) {
        nblocks = cfgv.nblocks < (int)M ? cfgv.nblocks : (int)M;
    } else if (coded) {
        /* For n <= 4096 the direct-in-register coded path runs 1 block/WGP across all 32 WGPs
         * (nb = 32, unlocking S = 16 stages within nbw = 512 with zero WGP imbalance). Wider rows
         * keep the 48-block LDS-batched cap. */
        const int coded_cap = (n <= 4096) ? 32 : R4D_AR_CODED_NB_CAP;
        const int nbc = nb_for(words16, coded_cap);
        nblocks = nbc < (int)M ? nbc : (int)M;
    } else if (!in->host && M <= 64) {
        /* Cap chained wide-row decode grids at 16 blocks for M <= 32 so nb * (n / 256) stays
         * inside the AQL unbarred occupancy budget (<= 192 waves vs 384-wave chain_room on 64 CUs)
         * while keeping <= 2 rows/block with S preloaded in registers. For M > 32, spread across
         * 32 blocks so wpt_d stays <= 2 with S preloaded across all 32 WGPs. */
        const int nb_dec_cap = (chain && M <= 32 && n > 2048 && n <= 4096 && (n % 256) == 0) ? 16 : 32;
        nblocks = (M <= nb_dec_cap) ? (int)M : nb_dec_cap;
    } else {
        const int nbp = nb_for(words16, in->nb_cap);
        nblocks = nbp < (int)M ? nbp : (int)M;
    }
    /* Keep overlapped lane-1 prefill capped at 4 blocks (12.5% of WGPs) so lane-0 router/MoE
     * kernels retain 87.5% of WGPs and HBM bandwidth while the direct-in-register path still
     * finishes well inside the concurrent MoE window. */
    if (overlap && cfgv.nblocks <= 0 && M > 64 && nblocks > 4) nblocks = 4;
    if (nblocks > in->max_blocks) nblocks = in->max_blocks;
    if (nblocks < 1) nblocks = 1;

    const long gate = link_gate(a), early = in->host ? 0L : gate;
    traffic_uncounted_rank();
    const int rc = r4d_ar_wres_write_read_had_quant_i8g(
        &A, in->peer_scratch[0], in->my_scratch, in->peer_flags[0], in->my_flags, in->my_seq,
        in->slot16, nblocks, cfgv.drain, cfgv.acq, in->my_stage, early, early ? in->gate_ctr : 0L,
        ports, (int)grp, chain, coded, (long)(uintptr_t)s);
    if (rc != 0) return rc == -1 ? RAD_E_INVAL : rc == -2 ? RAD_E_SHAPE : RAD_E_DEVICE;
    return early ? RAD_LINK_ENDED : RAD_OK;
}
