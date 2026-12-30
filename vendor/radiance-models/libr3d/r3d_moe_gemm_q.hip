/* r3d_moe_gemm_q.hip -- grouped E4M3 MoE GEMM (2-class mod2 and 4-class mod4):
 *   - r3d_rad_moe_gemm_q       (even/odd 2-class; impl 0 table, impl 1 ALU, impl 2 fp8_f32scale)
 *   - r3d_rad_moe_gemm_q_alu   (even/odd 2-class, ALU decode)
 *   - r3d_rad_moe_gemm_q_mod4  (4-class e%4 routing)
 *
 * Both 2-class and 4-class share one templated kernel parameterized by NCls (2 or 4), ALU (0 or 1),
 * MR (8 or 16), and WV (4 or 8).
 */
#include "r3d_moe_gemm_common.h"
#include "r3d_fp8_dequant.h"

namespace {

constexpr int kGroup = r3d_moe::kGroup;
constexpr int kPitch = r3d_moe::kPitch;

template <int NCls>
struct MoeTabPack {
    R3dTab w[NCls];
    R3dTab s[NCls];
};

template <int NCls, int ALU, int MR, int WV>
__global__ __launch_bounds__(WV * kWave) R3D_WAVES(WV) void moe_q_e4m3_kernel(
    const uint8_t* __restrict__ a, const float* __restrict__ a_scale,
    const int32_t* __restrict__ sorted, const int32_t* __restrict__ off, MoeTabPack<NCls> tp,
    uint16_t* __restrict__ y, int T, int N, int K, int a_ld, int as_ld, int y_ld,
    int n_expert, int top_k, int a_sorted)
{
    __shared__ __align__(16) uint32_t s_a[MR * kPitch];
    __shared__ __align__(16) uint32_t s_w[(WV * 16) * kPitch];
    __shared__ __align__(16) uint16_t s_tbl[R3D_E4M3_TBL];
    __shared__ int32_t s_tok[MR];
    __shared__ int32_t s_nruns;
    __shared__ int32_t s_rs[MR], s_re[MR], s_e[MR];

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & (kWave - 1);
    const uint32_t wv   = tid / kWave;
    const uint32_t r    = lane & 15;

    if constexpr (!ALU) r3d_e4m3_f16_init(s_tbl, (int)tid, WV * kWave);

    const uint32_t r0 = (uint32_t)blockIdx.y * MR;
    const uint32_t n0 = (uint32_t)blockIdx.x * (WV * 16);
    const uint32_t r1 = (r0 + MR < (uint32_t)T) ? r0 + MR : (uint32_t)T;

    r3d_moe::setup_runs(sorted, off, r0, r1, tid, MR, T, n_expert, top_k, a_sorted,
                        s_tok, &s_nruns, s_rs, s_re, s_e);
    const int nruns = s_nruns;

    const uint32_t nc = n0 + wv * 16 + r;
    const int n_real = (int)(nc < (uint32_t)N ? nc : (uint32_t)N - 1);

    for (int run = 0; run < nruns; ++run) {
        const int rs = s_rs[run], re = s_re[run], e = s_e[run];
        v8float acc = v8float{ 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
        if (e >= 0) {
            const int cls  = e & (NCls - 1);
            const int eidx = e >> (NCls == 4 ? 2 : 1);
            const uint8_t* wbase = r3d_tab_at(tp.w[cls], eidx);
            const int w_ld_b = tp.w[cls].ld;
            const float* wsb = (const float*)r3d_tab_at(tp.s[cls], eidx);
            const int ws_ld = tp.s[cls].ld;

            for (int b = 0; b < K / kGroup; ++b) {
                const int kt = b * kGroup;
                for (int i = (int)tid; i < MR * (kGroup / 4); i += (WV * kWave)) {
                    const int row = i / (kGroup / 4), d = i % (kGroup / 4);
                    const int src = (rs <= (int)(r0 + row) && (int)(r0 + row) < re)
                                    ? s_tok[row] : s_tok[rs - (int)r0];
                    const int rr = (src < 0) ? 0 : src;
                    s_a[(size_t)row * kPitch + d] =
                        *(const uint32_t*)(a + (size_t)rr * a_ld + kt + 4 * d);
                }
                for (int i = (int)tid; i < (WV * 16) * (kGroup / 4); i += (WV * kWave)) {
                    const int col = i / (kGroup / 4), d = i % (kGroup / 4);
                    const int nn = (int)(n0 + col < (uint32_t)N ? n0 + col : (uint32_t)N - 1);
                    s_w[(size_t)col * kPitch + d] =
                        *(const uint32_t*)(wbase + (size_t)nn * w_ld_b + kt + 4 * d);
                }
                group_barrier();

                const uint32_t ar = (r < (uint32_t)MR) ? r : 0u;
                const uint32_t* ap = s_a + (size_t)ar * kPitch;
                const uint32_t* wp = s_w + (size_t)(wv * 16 + r) * kPitch;
                v8float blk = v8float{ 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
#pragma unroll
                for (int k = 0; k < kGroup; k += 16) {
                    uint32_t ain[4], af[8], bin[4], bf[8];
#pragma unroll
                    for (int g = 0; g < 4; ++g) ain[g] = ap[k / 4 + g];
                    r3d_e4m3x16_decode<ALU>(s_tbl, ain, af);
#pragma unroll
                    for (int g = 0; g < 4; ++g) bin[g] = wp[k / 4 + g];
                    r3d_e4m3x16_decode<ALU>(s_tbl, bin, bf);
                    v16half fa, fb;
#pragma unroll
                    for (int g = 0; g < 8; ++g) {
                        fa[2 * g]     = r3d_moe::h16(af[g] & 0xffffu);
                        fa[2 * g + 1] = r3d_moe::h16(af[g] >> 16);
                    }
#pragma unroll
                    for (int g = 0; g < 8; ++g) {
                        fb[2 * g]     = r3d_moe::h16(bf[g] & 0xffffu);
                        fb[2 * g + 1] = r3d_moe::h16(bf[g] >> 16);
                    }
                    blk = wmma_f16(fa, fb, blk);
                }
                group_barrier();

                const float sw = wsb[(size_t)(n_real / kGroup) * ws_ld + b];
                r3d_moe::fold_scales(acc, blk, a_scale, sw, s_tok, r0, rs, re, as_ld, b, lane);
            }
        }
        r3d_moe::store_run(y, acc, r0, rs, re, nc, N, y_ld, lane);
    }
}

int r3d_moe_gemm_q_dispatch(const RadArgs* a, RadStream s, int alu)
{
    R3dMoeCall c;
    int rc = r3d_moe_call(a, true, &c);
    if (rc != RAD_OK) return rc;
    if (!c.a_scale) return R3D_NO(RAD_E_INVAL);
    if (c.a->dtype != RAD_F8E4M3 || c.a_scale->dtype != RAD_F32 || c.y->dtype != RAD_BF16)
        return R3D_NO(RAD_E_DTYPE);
    if (c.K % kGroup) return R3D_NO(RAD_E_SHAPE);
    R3dMoeTabs tw;
    rc = r3d_moe_q_tabs(c, RAD_F8E4M3, 8, RAD_F32, 32, (c.N + kGroup - 1) / kGroup, c.K / kGroup,
                        &tw);
    if (rc != RAD_OK) return rc;
    MoeTabPack<2> tp;
    tp.w[0] = tw.w[0]; tp.w[1] = tw.w[1];
    tp.s[0] = tw.s[0]; tp.s[1] = tw.s[1];

    const int a_ld = (int)c.a->stride[0], as_ld = (int)c.a_scale->stride[0];
    const int y_ld = (int)c.y->stride[0];
    dim3 grid((unsigned)((c.N + 127) / 128), (unsigned)((c.T + 15) / 16)), blk(256);
    const uint8_t* pa = (const uint8_t*)r3d_p(c.a);
    const float* psa  = (const float*)r3d_p(c.a_scale);
    const int32_t* ps = (const int32_t*)r3d_p(c.sorted);
    const int32_t* po = (const int32_t*)r3d_p(c.off);
    uint16_t* py      = (uint16_t*)r3d_wp(c.y);
    if (alu)
        moe_q_e4m3_kernel<2, 1, 16, 8><<<grid, blk, 0, (hipStream_t)s>>>(
            pa, psa, ps, po, tp, py, (int)c.T, (int)c.N, (int)c.K, a_ld, as_ld, y_ld,
            (int)c.n_expert, (int)c.top_k, c.a_sorted);
    else
        moe_q_e4m3_kernel<2, 0, 16, 8><<<grid, blk, 0, (hipStream_t)s>>>(
            pa, psa, ps, po, tp, py, (int)c.T, (int)c.N, (int)c.K, a_ld, as_ld, y_ld,
            (int)c.n_expert, (int)c.top_k, c.a_sorted);
    return hipGetLastError() == hipSuccess ? RAD_OK : R3D_NO(RAD_E_DEVICE);
}

}  // namespace

extern "C" {

int r3d_rad_moe_gemm_q(const RadArgs* a, RadStream s)
{
    R3dMoeQCfg cfg;
    r3d_cfg_moe_q(a, &cfg);
    if (cfg.impl == 2) return r3d_moe_gemm_fp8_f32scale_run(a, s, cfg.vgpr, cfg.acc);
    return r3d_moe_gemm_q_dispatch(a, s, cfg.impl == 1);
}

int r3d_rad_moe_gemm_q_mod4(const RadArgs* a, RadStream s)
{
    enum { O_A = 0, O_AS, O_W0, O_W0S, O_SORTED, O_OFF, O_W1, O_W1S,
           O_W2, O_W2S, O_W3, O_W3S, O_Y };
    const RadTensor* Aq     = r3d_opt(a, O_A);
    const RadTensor* As     = r3d_opt(a, O_AS);
    const RadTensor* W0     = r3d_opt(a, O_W0);
    const RadTensor* W0S    = r3d_opt(a, O_W0S);
    const RadTensor* sorted = r3d_opt(a, O_SORTED);
    const RadTensor* off    = r3d_opt(a, O_OFF);
    const RadTensor* W1     = r3d_opt(a, O_W1);
    const RadTensor* W1S    = r3d_opt(a, O_W1S);
    const RadTensor* W2     = r3d_opt(a, O_W2);
    const RadTensor* W2S    = r3d_opt(a, O_W2S);
    const RadTensor* W3     = r3d_opt(a, O_W3);
    const RadTensor* W3S    = r3d_opt(a, O_W3S);
    const RadTensor* Y      = r3d_opt(a, O_Y);
    if (!Aq || !As || !sorted || !off || !Y) return R3D_NO(RAD_E_INVAL);
    if (!W0 || !W0S || !W1 || !W1S || !W2 || !W2S || !W3 || !W3S) return R3D_NO(RAD_E_INVAL);
    if (!Aq->data || !As->data || !sorted->data || !off->data || !Y->data)
        return R3D_NO(RAD_E_INVAL);

    const long long N = r3d_geti_or(a, "N", 0);
    const long long K = r3d_geti_or(a, "K", 0);
    const long long n_expert = r3d_geti_or(a, "n_expert", 0);
    const long long top_k = r3d_geti_or(a, "top_k", 0);
    const long long group = r3d_geti_or(a, "group", 0);
    if (N <= 0 || K <= 0 || n_expert <= 0 || top_k <= 0) return R3D_NO(RAD_E_SHAPE);
    if (group != kGroup || K % kGroup) return R3D_NO(RAD_E_SHAPE);

    static const char* const kNk[3][2] = { { "N_1", "K_1" }, { "N_2", "K_2" }, { "N_3", "K_3" } };
    for (int q = 0; q < 3; ++q)
        if (r3d_geti_or(a, kNk[q][0], N) != N || r3d_geti_or(a, kNk[q][1], K) != K)
            return R3D_NO(RAD_E_UNSUPPORTED);
    const long long parts = r3d_geti_or(a, "parts", 1);
    if (parts < 1 || N % parts) return R3D_NO(RAD_E_SHAPE);

    const char* ord = r3d_gets(a, "a_order");
    const int a_sorted = ord && std::strcmp(ord, "sorted") == 0;
    if (ord && !a_sorted && std::strcmp(ord, "token") != 0) return R3D_NO(RAD_E_UNSUPPORTED);

    if (Aq->dtype != RAD_F8E4M3 || As->dtype != RAD_F32 || Y->dtype != RAD_BF16)
        return R3D_NO(RAD_E_DTYPE);
    if (sorted->dtype != RAD_I32 || off->dtype != RAD_I32) return R3D_NO(RAD_E_DTYPE);

    long long T = 0, yc = 0;
    if (r3d_rows_of(Y, &T, &yc) != RAD_OK || yc < N) return R3D_NO(RAD_E_SHAPE);
    long long ar = 0, ak = 0;
    if (r3d_rows_of(Aq, &ar, &ak) != RAD_OK || ak < K) return R3D_NO(RAD_E_SHAPE);
    if (ar < (a_sorted ? T : T / top_k)) return R3D_NO(RAD_E_SHAPE);
    if (r3d_numel(sorted) < T || r3d_numel(off) < n_expert + 1) return R3D_NO(RAD_E_SHAPE);

    const int a_ld  = (Aq->rank >= 2) ? (int)Aq->stride[0] : (int)K;
    const int as_ld = (As->rank >= 2) ? (int)As->stride[0] : (int)(K / kGroup);
    const int y_ld  = (Y->rank >= 2)  ? (int)Y->stride[0]  : (int)N;

    MoeTabPack<4> tp;
    const RadTensor* wts[4] = { W0, W1, W2, W3 };
    const RadTensor* wss[4] = { W0S, W1S, W2S, W3S };
    for (int q = 0; q < 4; ++q) {
        int rc_w = r3d_tab_of(wts[q], RAD_F8E4M3, 8, n_expert / 4, N, K, &tp.w[q]);
        if (rc_w != RAD_OK) return rc_w;
        int rc_s = r3d_tab_of(wss[q], RAD_F32, 32, n_expert / 4, (N + kGroup - 1) / kGroup,
                              K / kGroup, &tp.s[q]);
        if (rc_s != RAD_OK) return rc_s;
    }

    const uint8_t* pa = (const uint8_t*)r3d_p(Aq);
    const float* psa  = (const float*)r3d_p(As);
    const int32_t* ps = (const int32_t*)r3d_p(sorted);
    const int32_t* po = (const int32_t*)r3d_p(off);
    uint16_t* py      = (uint16_t*)r3d_wp(Y);

    const int mrows = (int)r3d_geti_or(a, "mrows", 16);
    const int wv    = (int)r3d_geti_or(a, "wv", 8);
    const int ctile = wv * 16;
    dim3 grid((unsigned)((N + ctile - 1) / ctile), (unsigned)((T + mrows - 1) / mrows));
    dim3 blk(wv * kWave);
    if (mrows == 8 && wv == 4)
        moe_q_e4m3_kernel<4, 0, 8, 4><<<grid, blk, 0, (hipStream_t)s>>>(
            pa, psa, ps, po, tp, py, (int)T, (int)N, (int)K, a_ld, as_ld, y_ld,
            (int)n_expert, (int)top_k, a_sorted);
    else if (mrows == 8)
        moe_q_e4m3_kernel<4, 0, 8, 8><<<grid, blk, 0, (hipStream_t)s>>>(
            pa, psa, ps, po, tp, py, (int)T, (int)N, (int)K, a_ld, as_ld, y_ld,
            (int)n_expert, (int)top_k, a_sorted);
    else if (wv == 4)
        moe_q_e4m3_kernel<4, 0, 16, 4><<<grid, blk, 0, (hipStream_t)s>>>(
            pa, psa, ps, po, tp, py, (int)T, (int)N, (int)K, a_ld, as_ld, y_ld,
            (int)n_expert, (int)top_k, a_sorted);
    else
        moe_q_e4m3_kernel<4, 0, 16, 8><<<grid, blk, 0, (hipStream_t)s>>>(
            pa, psa, ps, po, tp, py, (int)T, (int)N, (int)K, a_ld, as_ld, y_ld,
            (int)n_expert, (int)top_k, a_sorted);
    return hipGetLastError() == hipSuccess ? RAD_OK : R3D_NO(RAD_E_DEVICE);
}

}  // extern "C"
