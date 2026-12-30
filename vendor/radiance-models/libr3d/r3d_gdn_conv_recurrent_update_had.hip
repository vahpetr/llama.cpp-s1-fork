/* r3d_gdn_conv_recurrent_update_had.hip -- the gated-delta-net decode / tree-verify step with
 * rotated int8 codes of its output: gdn_conv_recurrent_update(_tree) then had_quant_act_i8g over
 * `o`, as the two libr3d rows behind one op.
 *
 * Group 128, or 256 for IQ8R: one scale per two value heads, each head still rotated on its own.
 * At 256 the quantiser is given `o` as a [tokens, n_head_v * head_v] view.
 */
#include "r3d.h"
#include "r3d_args.h"
#include "r3d_plugin.h"
extern "C" int halo_rad_had_quant_act_i8g(const RadArgs*, RadStream);

namespace {

enum { OPD_HAD_X = 0, OPD_HAD_CW, OPD_HAD_CB, OPD_HAD_CSTATE, OPD_HAD_CIDX, OPD_HAD_A, OPD_HAD_B,
       OPD_HAD_ALOG, OPD_HAD_DTB, OPD_HAD_STATE, OPD_HAD_SIDX, OPD_HAD_NACC, OPD_HAD_CU,
       OPD_HAD_Z, OPD_HAD_NORMW, OPD_HAD_O, OPD_HAD_OQ, OPD_HAD_OS, OPD_HAD_PAR };

int64_t gdn_conv_had_scratch_impl(const RadArgs* a)
{
    if (!a) return 0;
    const RadTensor* o = r3d_opt(a, OPD_HAD_O);
    if (r3d_p(o) && o->dtype == RAD_BF16) return 0;
    const long long T = r3d_geti_or(a, "q_len", 0);
    const long long H = r3d_geti_or(a, "n_head_v", 0);
    const long long V = r3d_geti_or(a, "head_v", 0);
    if (T <= 0 || H <= 0 || V <= 0) return 0;
    return T * H * V * 2;
}

template <bool Tree>
int gdn_conv_had_impl(const RadArgs* a, RadStream s)
{
    constexpr int kLastOpd = Tree ? OPD_HAD_PAR : OPD_HAD_OS;
    if (!a || a->n_t < kLastOpd + 1) return R3D_NO(RAD_E_INVAL);
    const long long grp = r3d_geti_or(a, "group", 128);
    if (grp != 128 && grp != 256) return R3D_NO(RAD_E_SHAPE);
    const RadTensor* o  = r3d_opt(a, OPD_HAD_O);
    const RadTensor* oq = r3d_opt(a, OPD_HAD_OQ);
    const RadTensor* os = r3d_opt(a, OPD_HAD_OS);
    if (!r3d_wp(oq) || !r3d_wp(os)) return R3D_NO(RAD_E_INVAL);
    if (oq->dtype != RAD_I8) return R3D_NO(RAD_E_DTYPE);
    if (os->dtype != RAD_F32) return R3D_NO(RAD_E_DTYPE);

    RadTensor t[kLastOpd + 1];
    for (int i = 0; i <= kLastOpd; ++i) t[i] = a->t[i];
    if constexpr (Tree) {
        t[OPD_HAD_OQ] = RadTensor{};
        t[OPD_HAD_OS] = RadTensor{};
    }

    RadArgs u = *a;
    u.t = t;
    u.n_t = Tree ? (OPD_HAD_PAR + 1) : (OPD_HAD_O + 1);
    if (!r3d_p(o) || o->dtype != RAD_BF16) {
        const long long T = r3d_geti_or(a, "q_len", 0);
        const long long H = r3d_geti_or(a, "n_head_v", 0);
        const long long V = r3d_geti_or(a, "head_v", 0);
        if (T <= 0 || H <= 0 || V <= 0) return R3D_NO(RAD_E_INVAL);
        const int64_t need = T * H * V * 2;
        if (!a->scratch || a->scratch_bytes < (size_t)need) return R3D_NO(RAD_E_SCRATCH);
        RadTensor sc{};
        sc.data = a->scratch;
        sc.dtype = RAD_BF16;
        sc.rank = 3;
        sc.shape[0] = T; sc.shape[1] = H; sc.shape[2] = V;
        sc.stride[0] = H * V; sc.stride[1] = V; sc.stride[2] = 1;
        t[OPD_HAD_O] = sc;
    }

    const int rc = Tree ? r3d_rad_gdn_conv_recurrent_update_tree(&u, s)
                        : r3dh_rad_gdn_conv_recurrent_update(&u, s);
    if (rc != RAD_OK) return rc;

    RadTensor ot = t[OPD_HAD_O];
    if (grp == 256) {
        if (ot.rank == 3) {
            if (!r3d_contig(&ot)) return R3D_NO(RAD_E_STRIDE);
            ot.shape[1] = ot.shape[1] * ot.shape[2]; ot.shape[2] = 0;
            ot.stride[1] = 1; ot.stride[2] = 0; ot.stride[0] = ot.shape[1];
            ot.rank = 2;
        }
        if (ot.rank != 2 || ot.shape[1] % 256) return R3D_NO(RAD_E_SHAPE);
    }
    if (!r3d_contig(&ot) || !r3d_contig(oq) || !r3d_contig(os)) return R3D_NO(RAD_E_STRIDE);
    const long long qT = ot.shape[0];
    long long qK = 1;
    for (uint32_t i = 1; i < ot.rank; ++i) qK *= ot.shape[i];
    if (qT <= 0 || qK <= 0 || qK % grp) return R3D_NO(RAD_E_SHAPE);
    if (r3d_numel(oq) < qT * qK || r3d_numel(os) < qT * (qK / grp)) return R3D_NO(RAD_E_SHAPE);
    auto flat2 = [](RadTensor v, long long rows, long long cols) {
        v.rank = 2; v.shape[0] = rows; v.shape[1] = cols; v.shape[2] = 0;
        v.stride[0] = cols; v.stride[1] = 1; v.stride[2] = 0;
        return v;
    };
    const RadTensor qt[3] = { flat2(ot, qT, qK), flat2(*oq, qT, qK), flat2(*os, qT, qK / grp) };
    RadArgs q{};
    q.t = qt;
    q.n_t = 3;
    q.p = a->p;
    q.n_p = a->n_p;
    q.rank = a->rank;
    q.world_size = a->world_size;
    q.kv_used_max_h = -1;
    q.wgp_count = a->wgp_count;
    return halo_rad_had_quant_act_i8g(&q, s);
}

}  // namespace

extern "C" int64_t r3d_gdn_conv_recurrent_update_had_scratch(const RadArgs* a)
{
    return gdn_conv_had_scratch_impl(a);
}

extern "C" int r3d_rad_gdn_conv_recurrent_update_had(const RadArgs* a, RadStream s)
{
    return gdn_conv_had_impl<false>(a, s);
}

extern "C" int64_t r3d_gdn_conv_recurrent_update_had_tree_scratch(const RadArgs* a)
{
    return gdn_conv_had_scratch_impl(a);
}

extern "C" int r3d_rad_gdn_conv_recurrent_update_had_tree(const RadArgs* a, RadStream s)
{
    return gdn_conv_had_impl<true>(a, s);
}
