/* halo_fp8_layout.cpp -- libhalo FP8 / I8 / HC weight layout hooks.
 * Shared host implementation lives in kernelcommon/rad_gpu_fp8_layout.h. */

#include "halo_plugin.h"
#include "halo_fp8_frag.h"
#include "halo_fp8_lm.h"
#include "halo_hc_fp8.h"
#include "halo_enc.h"

#define RAD_FP8L_PFX    halo
#define RAD_FP8L_UPFX   HALO
#define RAD_FP8L_IS_R4D 0

#include "rad_gpu_fp8_layout.h"

/* gemm_nt_q_multi's weights: operand 6 + 2 i is slice i's codes and 7 + 2 i its scale, each in
 * gemm_nt_q's stored form at that slice's N, so a weight the single linear also reads is stored
 * once. The kernelcommon hooks gate on RAD_FP8L_IS_R4D, so libhalo hand-ports the thin wrapper
 * here (the batch-7 lesson): rewrite N to the slice's Ni and forward to the i8_block hooks above.
 * libr3d's gemm_i8a8_multi row reads these; libhalo's own rows do not. */
namespace {
int i8_multi_args(const RadParam* p, int n_p, int operand, std::vector<RadParam>* pp, int* opd) {
    static const char* const kN[5] = { "N0", "N1", "N2", "N3", "N4" };
    const int i = (operand - 6) / 2;
    if (operand < 6 || i >= 5) return RAD_E_UNSUPPORTED;
    const long long Ni = halo_pgeti_or(p, n_p, kN[i], 0);
    if (Ni <= 0) return RAD_E_SHAPE;
    pp->assign(p, p + n_p);
    bool set = false;
    for (RadParam& q : *pp)
        if (q.key && std::strcmp(q.key, "N") == 0) { q.kind = RAD_P_INT; q.ival = Ni; set = true; }
    if (!set) {
        RadParam q{};
        q.key = "N";
        q.kind = RAD_P_INT;
        q.ival = Ni;
        pp->push_back(q);
    }
    *opd = (operand - 6) % 2 ? FL_BSCALE : FL_B;
    return RAD_OK;
}
}  /* namespace */

extern "C" int halo_rad_layout_i8_multi(const RadParam* p, int n_p, int operand,
                                        const RadEncoding* enc, const int* sel,
                                        const RadTensor* pl, int n, RadLayout* out) {
    std::vector<RadParam> pp;
    int opd = 0;
    const int rc = i8_multi_args(p, n_p, operand, &pp, &opd);
    if (rc != RAD_OK) return rc;
    return halo_rad_layout_i8_block(pp.data(), (int)pp.size(), opd, enc, sel, pl, n, out);
}

extern "C" int halo_rad_relayout_i8_multi(const RadParam* p, int n_p, int operand,
                                          const RadEncoding* enc, const int* sel,
                                          const RadTensor* pl, int n, void* dst,
                                          int64_t dst_bytes) {
    std::vector<RadParam> pp;
    int opd = 0;
    const int rc = i8_multi_args(p, n_p, operand, &pp, &opd);
    if (rc != RAD_OK) return rc;
    return halo_rad_relayout_i8_block(pp.data(), (int)pp.size(), opd, enc, sel, pl, n, dst,
                                      dst_bytes);
}

extern "C" int halo_rad_unrelayout_i8_multi(const RadParam* p, int n_p, int operand,
                                            const RadEncoding* enc, const int* sel,
                                            const void* src, int64_t src_bytes,
                                            const RadTensor* pl, int n) {
    std::vector<RadParam> pp;
    int opd = 0;
    const int rc = i8_multi_args(p, n_p, operand, &pp, &opd);
    if (rc != RAD_OK) return rc;
    return halo_rad_unrelayout_i8_block(pp.data(), (int)pp.size(), opd, enc, sel, src, src_bytes,
                                        pl, n);
}
