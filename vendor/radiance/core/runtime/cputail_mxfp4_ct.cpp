/* cputail_mxfp4_ct.cpp -- RAD_CPU_TAIL_FMT_MXFP4_RELU2 in the tail's format tables (cputail_state.h):
 * a routed expert of NemoChonk-Nano, MXFP4 codes (e2m1 nibbles, one E8M0 a 32 of K) under an
 * ungated, clamped relu^2 (limit 16, bf16-rounded), the card's activation E4M3 under an E8M0 a 32.
 * The arithmetic is cputail_mxfp4.cpp's; this file only fits it to the worker's calls.
 *
 * A prepared activation row is two int16 planes (lo, then hi, K entries each) in the row's slot of
 * a_q / q_q (act_mul 4 bytes an element); its scales are f32 powers of two, one a 32 of K. The AVX2
 * entry on a CPU at that level keeps one f32 plane in the same slot instead (ctmx::prep_f32, the same
 * 4 bytes an element) and gets the same bits from it faster. */
#include "cputail_state.h"

#include "cputail_mxfp4.h"

#include "rad_core.h"
#include "rad_internal.h"
#include "rad_plugin.h"

#include <cstdint>
#include <string>

namespace rad {
namespace {

using ctmx::Planes;
using ctmx::Wt;

/* Whether level LV's rows are the f32 plane: the AVX2 entry, when the CPU runs ctmx's AVX2 level. */
inline bool mx_f32(int lv) { return lv == ctmx::kAvx2 && ctmx::detect_level() >= ctmx::kAvx2; }

/* Columns [c0, c0 + n) of a row of K columns (c0 and n multiples of 32) into its slot `dst`. */
void mx_prep_cols(int lv, const uint8_t* q, int64_t c0, int n, int64_t K, int8_t* dst) {
    if (mx_f32(lv)) {
        (void)ctmx::prep_f32(q, n, (float*)dst + c0);
        return;
    }
    int16_t* lo = (int16_t*)dst;
    (void)ctmx::prep_planes(q, n, lo + c0, lo + K + c0);
}

template <int LV>
void mx_prep(const int8_t* q, int n, int8_t* dst, int32_t*) {
    mx_prep_cols(LV, (const uint8_t*)q, 0, n, n, dst);
}

template <int LV>
void mx_rows(const CtJob& jb, bool gate_up, int64_t n0, int64_t n1, int64_t N, int64_t K,
             const CtRows& a, float* out) {
    Wt w;
    w.codes = (const uint8_t*)(uintptr_t)(gate_up ? jb.gu : jb.dn);
    w.e8m0 = (const uint8_t*)(uintptr_t)(gate_up ? jb.gus : jb.dns);
    w.code_pitch = K / 2;
    w.scale_pitch = K / ctmx::kGroup;
    w.N = (int)N;
    w.K = (int)K;
    /* Every row of `a`, kMaxRows at a time: the worker reads all a.nr rows' outputs (cputail.cpp
     * phases A and C). A job has more than kMaxRows rows only when tokens whose router scores are
     * all NaN take expert 0 for their missing picks (the sigmoid router's fallback). */
    if (mx_f32(LV)) {
        const float* pf[ctmx::kMaxRows];
        for (int r0 = 0; r0 < a.nr; r0 += ctmx::kMaxRows) {
            const int nr = a.nr - r0 < ctmx::kMaxRows ? a.nr - r0 : ctmx::kMaxRows;
            for (int r = 0; r < nr; ++r) pf[r] = (const float*)a.aq[r0 + r];
            ctmx::dot_rows_f32(w, (int)n0, (int)n1, nr, pf, a.asc + r0, out + (size_t)r0 * kCtChunkMax,
                               kCtChunkMax);
        }
        return;
    }
    Planes pl[ctmx::kMaxRows];
    for (int r0 = 0; r0 < a.nr; r0 += ctmx::kMaxRows) {
        const int nr = a.nr - r0 < ctmx::kMaxRows ? a.nr - r0 : ctmx::kMaxRows;
        for (int r = 0; r < nr; ++r) {
            const int16_t* lo = (const int16_t*)a.aq[r0 + r];
            pl[r] = Planes{ lo, lo + K, a.asc[r0 + r] };
        }
        ctmx::dot_rows(LV, w, (int)n0, (int)n1, nr, pl, out + (size_t)r0 * kCtChunkMax, kCtChunkMax);
    }
}
template <int LV>
void mx_gu(const CtJob& jb, int64_t n0, int64_t n1, int64_t N, int64_t K, const CtRows& a,
           const CtFmtParams&, float* out) {
    mx_rows<LV>(jb, true, n0, n1, N, K, a, out);
}
template <int LV>
void mx_dn(const CtJob& jb, int64_t n0, int64_t n1, int64_t N, int64_t K, const CtRows& a,
           const CtFmtParams&, float* out) {
    mx_rows<LV>(jb, false, n0, n1, N, K, a, out);
}

/* Between the projections: the clamped relu^2 (limit 16, rounded) and the card's E4M3 / E8M0
 * quantiser a 32, then the planes the second projection reads. Every step is local to a 32 of
 * columns, so the workers take a tail row kMxEpiCols columns at a time (CtFormat::epi_part) and any
 * split gives the same bits; the row was one worker's before, about a third of the layer's time
 * with the other workers waiting. */
constexpr int kMxEpiCols = 256;
void mx_epi_part(CtState& x, int64_t ti, int64_t fc, int64_t c0, int64_t c1) {
    const float* h = x.gbuf.data() + (size_t)ti * (size_t)x.g_str + c0;
    /* fc is a multiple of 128 (ct_post_refusal 10) and so is c0, so [c0, c1) is whole 32s, at most
     * kMxEpiCols: the quantiser sets q on [0, c1 - c0), 32 at a time, before prep reads it. */
    RAD_NOINIT uint8_t q[kMxEpiCols];
    const int n = (int)(c1 - c0);
    ctmx::relu2_quant_row(h, n, ctmx::Relu2{}, q,
                          x.q_sc.data() + (size_t)ti * (size_t)x.q_sc_str + c0 / ctmx::kGroup);
    mx_prep_cols(x.kern->level == kCtLvScalar ? ctmx::kScalar : ctmx::kAvx2, q, c0, n, fc,
                 x.q_q.data() + (size_t)ti * (size_t)x.q_str);
}
void mx_epi(CtState& x, int64_t ti, int64_t fc) {
    for (int64_t c0 = 0; c0 < fc; c0 += kMxEpiCols)
        mx_epi_part(x, ti, fc, c0, c0 + kMxEpiCols < fc ? c0 + kMxEpiCols : fc);
}

/* An E4M3 NaN code (S1111111) in the activation is NaN in the card's matrix unit (the fp8 WMMA at
 * libr4d/r4d_moe_mxfp4.hip:353-354 reads the codes as they are), and NaN times any weight, zero
 * included, is NaN, so every output of the row is NaN there. The CPU's planes read the code as 0
 * (cputail_mxfp4.h prep_planes); a NaN scale on its group makes every dot product NaN too. */
int mx_scan(const int8_t* q, int n, float* sc) {
    int bad = 0;
    for (int k = 0; k < n; ++k)
        if (((uint8_t)q[k] & 0x7f) == 0x7f) {
            ++bad;
            sc[k / ctmx::kGroup] = __builtin_nanf("");
        }
    return bad;
}

int64_t mx_bytes(int64_t fc, int64_t embd) { return fc * embd * 17 / 16; }   /* both projections: half a byte and an E8M0 a 32 each */

/* The pool's own bytes: codes [N][K/2] and E8M0 [N][K/32], no relayout. */
int mx_bind_part(const WeightInfo& wi, int k, int64_t fc, int64_t embd, CtFmtParams*,
                 std::string* why) {
    const bool codes = (k == 0 || k == 2);
    const uint32_t want_dt = codes ? (uint32_t)RAD_FP4E2M1 : (uint32_t)RAD_E8M0;
    const int64_t elems = fc * embd;   /* a projection's weights; gate_up is ungated */
    const int64_t want_b = codes ? elems / 2 : elems / ctmx::kGroup;
    const int64_t got_b = wi.stored_bytes > 0 ? wi.stored_bytes : wi.logical_bytes;
    if (!wi.layout_tag.empty()) {
        *why = fmt("laid out for its kernel ('%s'); the CPU reads plain row-major e2m1 nibbles and "
                   "E8M0 bytes", wi.layout_tag.c_str());
        return 2;
    }
    if (wi.decl.dtype != want_dt) {
        *why = fmt("%s, the CPU reads %s", rad_dtype_name(wi.decl.dtype), rad_dtype_name(want_dt));
        return 3;
    }
    if (got_b != want_b) {
        *why = fmt("%lld bytes, the CPU reads %lld", (long long)got_b, (long long)want_b);
        return 4;
    }
    return 0;
}

const CtKernel kMxKernels[] = {
    { RAD_CPU_TAIL_FMT_MXFP4_RELU2, 3, "MXFP4 AVX2", mx_prep<ctmx::kAvx2>, mx_gu<ctmx::kAvx2>,
      mx_dn<ctmx::kAvx2> },
    { RAD_CPU_TAIL_FMT_MXFP4_RELU2, kCtLvScalar, "MXFP4 scalar reference", mx_prep<ctmx::kScalar>,
      mx_gu<ctmx::kScalar>, mx_dn<ctmx::kScalar> },
};

/* No on-card recompute (K8: kCtFbEmbd / kCtFbFf are too small for it): served with
 * RADIANCE_CPU_TAIL_RESCUE=1 only. Gate_up is 4096 rows of 768, down 768 rows of 4096. */
const CtFormat kMxFormat = {
    RAD_CPU_TAIL_FMT_MXFP4_RELU2, "MXFP4, ungated clamped relu^2", false, kCtWideFf, 0, 64, 48,
    mx_bind_part, ctmx::kGroup, ctmx::kGroup, 1, 4, mx_epi, mx_bytes, mx_scan, kMxEpiCols, mx_epi_part,
};

}  // namespace

const CtKernel* ct_mxfp4_kernels(int* n) {
    *n = (int)(sizeof kMxKernels / sizeof kMxKernels[0]);
    return kMxKernels;
}

const CtFormat* ct_mxfp4_format(int format) {
    return format == RAD_CPU_TAIL_FMT_MXFP4_RELU2 ? &kMxFormat : nullptr;
}

}  // namespace rad
