/* gen_qsa_score.hip -- the QSA indexer's block score on any AMD GPU (qsa_score).
 *
 *   score[m][b] = ( sum over heads h of relu( q[m][h] . bk[bt[seq(m)][b]] ) ) / sqrt(n)
 *
 * for b below min(nc[seq], the table's width, the score plane's width); a negative page id scores
 * -inf, and rows no sequence of `cu` holds are not written (libref/ref_qsa.cpp). A page id at or
 * past the key store's end also scores -inf rather than reading outside it.
 *
 * One 32-lane group a block: the row's queries sit in LDS for the workgroup, each lane reads its
 * n/32 of the block key once for all heads, and a head's dot is one 32-lane reduction. The groups
 * of a workgroup take consecutive blocks of one query row, and the grid strides over the rest, so
 * a long history is not one workgroup a block. Nothing depends on the hardware wave width: the
 * reductions are gen_wave_sum32's xor steps inside a 32-lane group.
 */
#include "gen_plugin.h"
#include "gen_common.h"

#include <cmath>
#include <cstdint>

namespace {

constexpr int kThr = 256;
constexpr int kGroups = kThr / 32;
constexpr int kMaxH = 8;
constexpr int kMaxGridX = 128;

struct ScoreP {
    const uint16_t* q; long q_rs;
    const uint16_t* bk; long bk_rs; long pages;
    const int32_t* bt; long bt_rs, bt_cs;
    const int32_t* cu; int n_seq;
    const int32_t* nc; long nc_s;
    float* o; long o_rs, o_cs;
    long M, nb;
    int heads;
    float rn;
};

template <int V>
__global__ __launch_bounds__(kThr) void qsa_score_kernel(ScoreP P) {
    __shared__ float qs[kMaxH * 256];
    const long m = blockIdx.y;
    const int lane = threadIdx.x & 31, grp = threadIdx.x >> 5;
    /* The sequence holding row m: cu is ascending, so the last start at or below m. Uniform
     * across the workgroup, so the exit is before the barrier for every thread or none. */
    if (m < P.cu[0] || m >= P.cu[P.n_seq]) return;
    int lo = 0, hi = P.n_seq;              /* invariant: cu[lo] <= m, answer in [lo, hi) */
    while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if (P.cu[mid] <= m) lo = mid; else hi = mid;
    }
    const int s = lo;
    long nbs = P.nc[s * P.nc_s];
    if (nbs > P.nb) nbs = P.nb;
    if (nbs <= 0) return;

    /* The row's queries, every head, in LDS: lane l of a group reads element v * 32 + l. */
    const uint16_t* qr = P.q + m * P.q_rs;
    for (int i = threadIdx.x; i < P.heads * V * 32; i += kThr) qs[i] = gen_bf2f(qr[i]);
    __syncthreads();

    const long stride = (long)gridDim.x * kGroups;
    for (long b = (long)blockIdx.x * kGroups + grp; b < nbs; b += stride) {
        const long pg = P.bt[s * P.bt_rs + b * P.bt_cs];
        float* out = P.o + m * P.o_rs + b * P.o_cs;
        if (pg < 0 || pg >= P.pages) {
            if (lane == 0) *out = -INFINITY;
            continue;
        }
        const uint16_t* kr = P.bk + pg * P.bk_rs;
        float kv[V];
#pragma unroll
        for (int v = 0; v < V; ++v) kv[v] = gen_bf2f(kr[v * 32 + lane]);
        float sum = 0.0f;
        for (int h = 0; h < P.heads; ++h) {
            const float* qh = qs + h * (V * 32);
            float d = 0.0f;
#pragma unroll
            for (int v = 0; v < V; ++v) d = __fadd_rn(d, __fmul_rn(qh[v * 32 + lane], kv[v]));
            d = gen_wave_sum32(d);
            sum = __fadd_rn(sum, fmaxf(d, 0.0f));
        }
        if (lane == 0) *out = __fdiv_rn(sum, P.rn);
    }
}

bool rows_dense(const RadTensor* t) {
    long long acc = 1;
    for (int i = (int)t->rank - 1; i >= 1; --i) {
        if (t->shape[i] != 1 && t->stride[i] != acc) return false;
        acc *= t->shape[i];
    }
    return true;
}

}  // namespace

extern "C" int gen_rad_qsa_score(const RadArgs* a, RadStream stream) {
    if (a->n_t < 6) return GEN_NO(RAD_E_INVAL);
    const RadTensor *q = &a->t[0], *bk = &a->t[1], *bt = &a->t[2], *cu = &a->t[3];
    const RadTensor *nc = &a->t[4], *o = &a->t[5];
    for (int i = 0; i < 6; ++i)
        if (!a->t[i].data) return GEN_NO(RAD_E_INVAL);
    const long long n = gen_geti_or(a, "n", 0), heads = gen_geti_or(a, "heads", 0);
    if (n <= 0 || n % 32 || n > 256 || heads <= 0 || heads > kMaxH) return GEN_NO(RAD_E_SHAPE);
    if (q->dtype != RAD_BF16 || bk->dtype != RAD_BF16 || o->dtype != RAD_F32 ||
        bt->dtype != RAD_I32 || cu->dtype != RAD_I32 || nc->dtype != RAD_I32)
        return GEN_NO(RAD_E_DTYPE);
    if (bt->rank != 2 || o->rank != 2 || bk->rank < 2) return GEN_NO(RAD_E_SHAPE);
    const long long M = o->shape[0];
    const long long nb = bt->shape[1] < o->shape[1] ? bt->shape[1] : o->shape[1];
    const long long n_seq = gen_numel(cu) - 1, pages = bk->shape[0];
    if (M <= 0 || nb <= 0 || n_seq <= 0 || pages <= 0) return GEN_NO(RAD_E_SHAPE);
    if (bt->shape[0] < n_seq || gen_numel(nc) < n_seq || gen_numel(bk) / pages != n)
        return GEN_NO(RAD_E_SHAPE);
    if (!rows_dense(bk) || !gen_contig(cu)) return GEN_NO(RAD_E_STRIDE);
    long long qrows = 0;
    const long long q_rs = gen_rows_pitch(q, heads * n, &qrows);
    if (q_rs < 0 || qrows < M) return GEN_NO(RAD_E_STRIDE);
    if (M > 65535 || n_seq > 0x7fffffffLL) return GEN_NO(RAD_E_SHAPE);

    ScoreP P{};
    P.q = (const uint16_t*)q->data; P.q_rs = (long)q_rs;
    P.bk = (const uint16_t*)bk->data; P.bk_rs = (long)bk->stride[0]; P.pages = (long)pages;
    P.bt = (const int32_t*)bt->data; P.bt_rs = (long)bt->stride[0]; P.bt_cs = (long)bt->stride[1];
    P.cu = (const int32_t*)cu->data; P.n_seq = (int)n_seq;
    P.nc = (const int32_t*)nc->data; P.nc_s = nc->rank >= 1 ? (long)nc->stride[nc->rank - 1] : 1;
    P.o = (float*)o->data; P.o_rs = (long)o->stride[0]; P.o_cs = (long)o->stride[1];
    P.M = (long)M; P.nb = (long)nb; P.heads = (int)heads;
    P.rn = std::sqrt((float)n);

    long long gx = (nb + kGroups - 1) / kGroups;
    if (gx > kMaxGridX) gx = kMaxGridX;
    const dim3 grid((unsigned)gx, (unsigned)M);
    hipStream_t st = (hipStream_t)stream;
    switch (n / 32) {
        case 1: GEN_KLAUNCH(GEN_KNAME(qsa_score_kernel<1>), grid, dim3(kThr), st, P); break;
        case 2: GEN_KLAUNCH(GEN_KNAME(qsa_score_kernel<2>), grid, dim3(kThr), st, P); break;
        case 3: GEN_KLAUNCH(GEN_KNAME(qsa_score_kernel<3>), grid, dim3(kThr), st, P); break;
        case 4: GEN_KLAUNCH(GEN_KNAME(qsa_score_kernel<4>), grid, dim3(kThr), st, P); break;
        case 5: GEN_KLAUNCH(GEN_KNAME(qsa_score_kernel<5>), grid, dim3(kThr), st, P); break;
        case 6: GEN_KLAUNCH(GEN_KNAME(qsa_score_kernel<6>), grid, dim3(kThr), st, P); break;
        case 7: GEN_KLAUNCH(GEN_KNAME(qsa_score_kernel<7>), grid, dim3(kThr), st, P); break;
        default: GEN_KLAUNCH(GEN_KNAME(qsa_score_kernel<8>), grid, dim3(kThr), st, P); break;
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : GEN_NO(RAD_E_DEVICE);
}
