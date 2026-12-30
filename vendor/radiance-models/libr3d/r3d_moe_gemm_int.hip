/* r3d_moe_gemm_int.hip -- grouped integer MoE GEMMs over expert-sorted rows:
 *   - r3d_rad_moe_gemm_w4a4  (i4 x i4 -> i8 WMMA, i32 accumulate)
 *   - r3d_rad_moe_gemm_w4a8  (i8 x i4 -> i8 WMMA; E4M3 x i4 -> f16 WMMA)
 *   - r3d_rad_moe_gemm_i8a8  (i8 x i8 -> i8 WMMA, i32 accumulate)
 *
 * All three i8-WMMA paths share one templated kernel parameterized by a compile-time codec policy
 * (A staging + B fragment load), preserving identical ISA, launch bounds, and scale-fold order.
 */
#include "r3d_moe_gemm_common.h"
#include "r3d_fp8_dequant.h"

namespace {

constexpr int kThreads = 256;
constexpr int kWaves   = kThreads / kWave;
constexpr int kGroup   = r3d_moe::kGroup;
constexpr int kPitch   = r3d_moe::kPitch;

struct PolicyW4A4 {
    using APtr = const uint8_t*;
    static __device__ __forceinline__ const uint8_t* wrow_at(const R3dTab& tab, int e2, int n_real)
    {
        return r3d_tab_at(tab, e2) + (size_t)n_real * tab.ld / 2;
    }
    static __device__ __forceinline__ uint32_t stage_a_dword(const uint8_t* a, int rr, int a_ld,
                                                             int kt, int d)
    {
        const uint32_t w = *(const uint16_t*)(a + (size_t)rr * a_ld + (kt + 4 * d) / 2);
        int32_t v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t byte = (w >> (8 * (j / 2))) & 0xFFu;
            v[j] = r3d_moe::nib_i8((j & 1) ? (byte >> 4) : (byte & 0xFu));
        }
        return (uint32_t)(v[0] & 0xFF) | (uint32_t)(v[1] & 0xFF) << 8 |
               (uint32_t)(v[2] & 0xFF) << 16 | (uint32_t)(v[3] & 0xFF) << 24;
    }
    static __device__ __forceinline__ v4int load_b_frag(const uint8_t* wrow, int kt, int k)
    {
        return r3d_moe::unpack_i4x16(*(const uint2*)(wrow + (kt + k) / 2));
    }
};

struct PolicyW4A8I8 {
    using APtr = const int8_t*;
    static __device__ __forceinline__ const uint8_t* wrow_at(const R3dTab& tab, int e2, int n_real)
    {
        return r3d_tab_at(tab, e2) + (size_t)n_real * tab.ld / 2;
    }
    static __device__ __forceinline__ uint32_t stage_a_dword(const int8_t* a, int rr, int a_ld,
                                                             int kt, int d)
    {
        return *(const uint32_t*)(a + (size_t)rr * a_ld + kt + 4 * d);
    }
    static __device__ __forceinline__ v4int load_b_frag(const uint8_t* wrow, int kt, int k)
    {
        return r3d_moe::unpack_i4x16(*(const uint2*)(wrow + (kt + k) / 2));
    }
};

struct PolicyI8A8 {
    using APtr = const int8_t*;
    static __device__ __forceinline__ const uint8_t* wrow_at(const R3dTab& tab, int e2, int n_real)
    {
        return r3d_tab_at(tab, e2) + (size_t)n_real * tab.ld;
    }
    static __device__ __forceinline__ uint32_t stage_a_dword(const int8_t* a, int rr, int a_ld,
                                                             int kt, int d)
    {
        return *(const uint32_t*)(a + (size_t)rr * a_ld + kt + 4 * d);
    }
    static __device__ __forceinline__ v4int load_b_frag(const uint8_t* wrow, int kt, int k)
    {
        const r3d_u32x4 wq = *(const r3d_u32x4*)(wrow + kt + k);
        return v4int{ (int)wq.x, (int)wq.y, (int)wq.z, (int)wq.w };
    }
};

template <typename Policy, int MR, int WV>
__global__ __launch_bounds__(WV * kWave) R3D_WAVES(WV) void moe_int_i8_kernel(
    typename Policy::APtr __restrict__ a, const float* __restrict__ a_scale,
    const int32_t* __restrict__ sorted, const int32_t* __restrict__ off, R3dMoeTabs tw,
    uint16_t* __restrict__ y, int T, int N, int K, int a_ld, int as_ld, int y_ld,
    int n_expert, int top_k, int a_sorted, int agsh)
{
    __shared__ __align__(16) uint32_t s_a[MR * kPitch];
    __shared__ int32_t s_tok[MR];
    __shared__ int32_t s_nruns;
    __shared__ int32_t s_rs[MR], s_re[MR], s_e[MR];

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & (kWave - 1);
    const uint32_t wave = tid / kWave;
    const uint32_t r    = lane & 15;

    const uint32_t r0   = (uint32_t)blockIdx.y * MR;
    const uint32_t ncol = ((uint32_t)blockIdx.x * WV + wave) * 16;
    const uint32_t r1   = (r0 + MR < (uint32_t)T) ? r0 + MR : (uint32_t)T;

    r3d_moe::setup_runs(sorted, off, r0, r1, tid, MR, T, n_expert, top_k, a_sorted,
                        s_tok, &s_nruns, s_rs, s_re, s_e);
    const int nruns = s_nruns;

    const uint32_t nc = ncol + r;
    const int n_real = (int)(nc < (uint32_t)N ? nc : (uint32_t)N - 1);

    for (int run = 0; run < nruns; ++run) {
        const int rs = s_rs[run], re = s_re[run], e = s_e[run];
        v8float acc = v8float{ 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
        if (e >= 0) {
            const int cls = e & 1, e2 = e >> 1;
            const uint8_t* wrow = Policy::wrow_at(tw.w[cls], e2, n_real);
            const uint16_t* wsb = (const uint16_t*)r3d_tab_at(tw.s[cls], e2);
            const int ws_ld = tw.s[cls].ld;

            for (int b = 0; b < K / kGroup; ++b) {
                const int kt = b * kGroup;
                for (int i = (int)tid; i < MR * (kGroup / 4); i += (WV * kWave)) {
                    const int row = i / (kGroup / 4), d = i % (kGroup / 4);
                    const int src = (rs <= (int)(r0 + row) && (int)(r0 + row) < re)
                                    ? s_tok[row] : s_tok[rs - (int)r0];
                    const int rr = (src < 0) ? 0 : src;
                    s_a[(size_t)row * kPitch + d] = Policy::stage_a_dword(a, rr, a_ld, kt, d);
                }
                group_barrier();

                const uint32_t ar = (r < (uint32_t)MR) ? r : 0u;
                const uint32_t* ap = s_a + (size_t)ar * kPitch;
                v8int sub = v8int{ 0, 0, 0, 0, 0, 0, 0, 0 };
#pragma unroll
                for (int k = 0; k < kGroup; k += 16) {
                    const r3d_u32x4 aq = *(const r3d_u32x4*)(ap + k / 4);
                    const v4int bf = Policy::load_b_frag(wrow, kt, k);
                    sub = wmma_i8(v4int{ (int)aq.x, (int)aq.y, (int)aq.z, (int)aq.w }, bf, sub);
                }

                const float sw = r3d_moe::bf16_f32(wsb[(size_t)n_real * ws_ld + b]);
                /* agsh 1: one activation scale per 256 of K (a_group 256, IQ8R's activation),
                 * so 128-block b reads scale b / 2; the weight's scale stays per 128 */
                r3d_moe::fold_scales(acc, sub, a_scale, sw, s_tok, r0, rs, re, as_ld, b >> agsh,
                                     lane);
                group_barrier();
            }
        }
        r3d_moe::store_run(y, acc, r0, rs, re, nc, N, y_ld, lane);
    }
}

/* E4M3 activation x int4 weight arm (f16 wave-matrix). */
template <int MR, int WV>
__global__ __launch_bounds__(WV * kWave) R3D_WAVES(WV) void moe_w4a8_e4m3_kernel(
    const uint8_t* __restrict__ a, const float* __restrict__ a_scale,
    const int32_t* __restrict__ sorted, const int32_t* __restrict__ off, R3dMoeTabs tw,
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
    const uint32_t wave = tid / kWave;
    const uint32_t r    = lane & 15;

    r3d_e4m3_f16_init(s_tbl, (int)tid, WV * kWave);

    const uint32_t r0 = (uint32_t)blockIdx.y * MR;
    const uint32_t n0 = (uint32_t)blockIdx.x * (WV * 16);
    const uint32_t r1 = (r0 + MR < (uint32_t)T) ? r0 + MR : (uint32_t)T;

    r3d_moe::setup_runs(sorted, off, r0, r1, tid, MR, T, n_expert, top_k, a_sorted,
                        s_tok, &s_nruns, s_rs, s_re, s_e);
    const int nruns = s_nruns;

    const uint32_t nc = n0 + wave * 16 + r;
    const int n_real = (int)(nc < (uint32_t)N ? nc : (uint32_t)N - 1);

    for (int run = 0; run < nruns; ++run) {
        const int rs = s_rs[run], re = s_re[run], e = s_e[run];
        v8float acc = v8float{ 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
        if (e >= 0) {
            const int cls = e & 1, e2 = e >> 1;
            const uint8_t* wbase = r3d_tab_at(tw.w[cls], e2);
            const int w_ld = tw.w[cls].ld;
            const uint16_t* wsb = (const uint16_t*)r3d_tab_at(tw.s[cls], e2);
            const int ws_ld = tw.s[cls].ld;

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
                for (int i = (int)tid; i < (WV * 16) * (kGroup / 8); i += (WV * kWave)) {
                    const int col = i / (kGroup / 8), d = i % (kGroup / 8);
                    const int nn = (int)(n0 + col < (uint32_t)N ? n0 + col : (uint32_t)N - 1);
                    s_w[(size_t)col * kPitch + d] =
                        *(const uint32_t*)(wbase + (size_t)nn * w_ld / 2 + kt / 2 + 4 * d);
                }
                group_barrier();

                const uint32_t ar = (r < (uint32_t)MR) ? r : 0u;
                const uint32_t* ap = s_a + (size_t)ar * kPitch;
                const uint32_t* wp = s_w + (size_t)(wave * 16 + r) * kPitch;
                v8float blk = v8float{ 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
#pragma unroll
                for (int k = 0; k < kGroup; k += 16) {
                    uint32_t ain[4], af[8], bf[8];
#pragma unroll
                    for (int g = 0; g < 4; ++g) ain[g] = ap[k / 4 + g];
                    r3d_e4m3x16_decode<0>(s_tbl, ain, af);
                    const uint2 wq = *(const uint2*)(wp + k / 8);
#pragma unroll
                    for (int g = 0; g < 8; ++g) {
                        const uint32_t byte = (g < 4) ? ((wq.x >> (8 * g)) & 0xFFu)
                                                      : ((wq.y >> (8 * (g - 4))) & 0xFFu);
                        const _Float16 h0 = (_Float16)(float)r3d_moe::nib_i8(byte & 0xFu);
                        const _Float16 h1 = (_Float16)(float)r3d_moe::nib_i8((byte >> 4) & 0xFu);
                        bf[g] = (uint32_t)__builtin_bit_cast(uint16_t, h0)
                              | ((uint32_t)__builtin_bit_cast(uint16_t, h1) << 16);
                    }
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

                const float sw = r3d_moe::bf16_f32(wsb[(size_t)n_real * ws_ld + b]);
                r3d_moe::fold_scales(acc, blk, a_scale, sw, s_tok, r0, rs, re, as_ld, b, lane);
            }
        }
        r3d_moe::store_run(y, acc, r0, rs, re, nc, N, y_ld, lane);
    }
}

template <typename Policy>
int launch_int_i8(const RadArgs* a, const R3dMoeCall& c, const R3dMoeTabs& tw, int a_ld,
                  RadStream s, int agsh = 0)
{
    const int as_ld = (int)c.a_scale->stride[0], y_ld = (int)c.y->stride[0];
    const int mrows = (int)r3d_geti_or(a, "mrows", 16);
    const int wv    = (int)r3d_geti_or(a, "wv", 8);
    const int ctile = wv * 16;
    dim3 grid((unsigned)((c.N + ctile - 1) / ctile), (unsigned)((c.T + mrows - 1) / mrows));
    dim3 blk(wv * kWave);
    auto pa = (typename Policy::APtr)r3d_p(c.a);
    const float* psa  = (const float*)r3d_p(c.a_scale);
    const int32_t* ps = (const int32_t*)r3d_p(c.sorted);
    const int32_t* po = (const int32_t*)r3d_p(c.off);
    uint16_t* py      = (uint16_t*)r3d_wp(c.y);
    if (mrows == 8 && wv == 4)
        moe_int_i8_kernel<Policy, 8, 4><<<grid, blk, 0, (hipStream_t)s>>>(
            pa, psa, ps, po, tw, py, (int)c.T, (int)c.N, (int)c.K, a_ld, as_ld, y_ld,
            (int)c.n_expert, (int)c.top_k, c.a_sorted, agsh);
    else if (mrows == 8)
        moe_int_i8_kernel<Policy, 8, 8><<<grid, blk, 0, (hipStream_t)s>>>(
            pa, psa, ps, po, tw, py, (int)c.T, (int)c.N, (int)c.K, a_ld, as_ld, y_ld,
            (int)c.n_expert, (int)c.top_k, c.a_sorted, agsh);
    else if (wv == 4)
        moe_int_i8_kernel<Policy, 16, 4><<<grid, blk, 0, (hipStream_t)s>>>(
            pa, psa, ps, po, tw, py, (int)c.T, (int)c.N, (int)c.K, a_ld, as_ld, y_ld,
            (int)c.n_expert, (int)c.top_k, c.a_sorted, agsh);
    else
        moe_int_i8_kernel<Policy, 16, 8><<<grid, blk, 0, (hipStream_t)s>>>(
            pa, psa, ps, po, tw, py, (int)c.T, (int)c.N, (int)c.K, a_ld, as_ld, y_ld,
            (int)c.n_expert, (int)c.top_k, c.a_sorted, agsh);
    return hipGetLastError() == hipSuccess ? RAD_OK : R3D_NO(RAD_E_DEVICE);
}

}  // namespace

extern "C" {

int r3d_rad_moe_gemm_w4a4(const RadArgs* a, RadStream s)
{
    R3dMoeCall c;
    int rc = r3d_moe_call(a, true, &c);
    if (rc != RAD_OK) return rc;
    if (!c.a_scale) return R3D_NO(RAD_E_INVAL);
    if (c.a->dtype != RAD_I4) return R3D_NO(RAD_E_DTYPE);
    if (c.a_scale->dtype != RAD_F32 || c.y->dtype != RAD_BF16) return R3D_NO(RAD_E_DTYPE);
    if (c.K % kGroup) return R3D_NO(RAD_E_SHAPE);

    R3dMoeTabs tw;
    rc = r3d_moe_q_tabs(c, RAD_I4, 4, RAD_BF16, 16, c.N, c.K / kGroup, &tw);
    if (rc != RAD_OK) return rc;
    return launch_int_i8<PolicyW4A4>(a, c, tw, (int)c.a->stride[0] / 2, s);
}

int r3d_rad_moe_gemm_w4a8(const RadArgs* a, RadStream s)
{
    R3dMoeCall c;
    int rc = r3d_moe_call(a, true, &c);
    if (rc != RAD_OK) return rc;
    if (!c.a_scale) return R3D_NO(RAD_E_INVAL);
    if (c.a->dtype != RAD_I8 && c.a->dtype != RAD_F8E4M3) return R3D_NO(RAD_E_DTYPE);
    if (c.a_scale->dtype != RAD_F32 || c.y->dtype != RAD_BF16) return R3D_NO(RAD_E_DTYPE);
    if (c.K % kGroup) return R3D_NO(RAD_E_SHAPE);

    R3dMoeTabs tw;
    rc = r3d_moe_q_tabs(c, RAD_I4, 4, RAD_BF16, 16, c.N, c.K / kGroup, &tw);
    if (rc != RAD_OK) return rc;
    if (c.a->dtype == RAD_I8)
        return launch_int_i8<PolicyW4A8I8>(a, c, tw, (int)c.a->stride[0], s);

    const int a_ld = (int)c.a->stride[0], as_ld = (int)c.a_scale->stride[0];
    const int y_ld = (int)c.y->stride[0];
    const int mrows = (int)r3d_geti_or(a, "mrows", 16);
    const int wv    = (int)r3d_geti_or(a, "wv", 8);
    const int ctile = wv * 16;
    dim3 grid((unsigned)((c.N + ctile - 1) / ctile), (unsigned)((c.T + mrows - 1) / mrows));
    dim3 blk(wv * kWave);
    R3D_MOE_LAUNCH_MR_WV(moe_w4a8_e4m3_kernel, grid, blk, s, mrows, wv,
                         (const uint8_t*)r3d_p(c.a), (const float*)r3d_p(c.a_scale),
                         (const int32_t*)r3d_p(c.sorted), (const int32_t*)r3d_p(c.off), tw,
                         (uint16_t*)r3d_wp(c.y), (int)c.T, (int)c.N, (int)c.K, a_ld, as_ld, y_ld,
                         (int)c.n_expert, (int)c.top_k, c.a_sorted);
    return hipGetLastError() == hipSuccess ? RAD_OK : R3D_NO(RAD_E_DEVICE);
}

int r3d_rad_moe_gemm_i8a8(const RadArgs* a, RadStream s)
{
    R3dMoeCall c;
    int rc = r3d_moe_call(a, true, &c);
    if (rc != RAD_OK) return rc;
    if (!c.a_scale) return R3D_NO(RAD_E_INVAL);
    if (c.a->dtype != RAD_I8 || c.a_scale->dtype != RAD_F32 || c.y->dtype != RAD_BF16)
        return R3D_NO(RAD_E_DTYPE);
    const char* wdt = r3d_gets(a, "dtype");
    if (!wdt || (std::strcmp(wdt, "i8a8") && std::strcmp(wdt, "i8a8h")))
        return R3D_NO(RAD_E_DTYPE);
    /* a_group: the K one activation scale covers, 128 or 256 (an activation quantised as
     * IQ8R's are; libhalo's and libr4d's rows take both) */
    const long long a_group = r3d_geti_or(a, "a_group", kGroup);
    if (a_group != kGroup && a_group != 2 * kGroup) return R3D_NO(RAD_E_UNSUPPORTED);
    if (c.K % a_group || c.N % 64) return R3D_NO(RAD_E_SHAPE);

    R3dMoeTabs tw;
    rc = r3d_moe_q_tabs(c, RAD_I8, 8, RAD_BF16, 16, c.N, c.K / kGroup, &tw);
    if (rc != RAD_OK) return rc;
    for (int i = 0; i < 2; ++i)
        if ((tw.w[i].ld & 15) || (tw.w[i].s0 & 15)) return R3D_NO(RAD_E_STRIDE);
    return launch_int_i8<PolicyI8A8>(a, c, tw, (int)c.a->stride[0], s, a_group != kGroup);
}

}  // extern "C"
