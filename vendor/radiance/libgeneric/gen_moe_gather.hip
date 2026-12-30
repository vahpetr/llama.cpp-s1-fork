/* gen_moe_gather.hip -- moe_gather on any AMD GPU (libr2d's r2d_moe_gather.hip, unchanged but for
 * its helpers' names; no lane talks to another): the sorted expert output weighted and scattered back
 * to token order, dtype="bf16".
 *
 *   y[t, c] = bf16( sum over the token's slots, ASCENDING j, of w[t, j] * y_expert[row(t, j), c] )
 *
 * with the optional shared expert folded in as the unfused pair of tensors rounds it
 * (`scale_rows` then `add`):
 *
 *   y[t, c] = bf16( bf16(shared[t, c] * gate(t)) + bf16(gathered) )
 *
 * where `gate(t)` is `shared_gate[t]`, through a sigmoid when `act="sigmoid"`.
 *
 * ============================== why the answer is libref's ==============================
 *
 * A token's slots are summed in ascending slot order, in f32, one rounding an add, and narrowed to
 * bf16 once at the store. One lane carries each output element through the whole sum -- there is no
 * cross-lane reduction here, unlike the GEMMs -- so the sum is libref's expression element for
 * element: `acc = acc + w * v` with -ffp-contract=off (rad_hipify sets it on every unit), bf16
 * widened by a 16-bit shift, nothing reassociated. A dropped slot -- one no entry of `sorted_tok`
 * names, its tail being -1 past the live slots -- is skipped and contributes nothing, as in the
 * reference.
 *
 * `row(t, j)` is the slot table: `sorted_tok[i]` is `token * top_k + slot`, so the block rebuilds
 * the inverse permutation by scanning the sort -- exactly what libref does per block of tokens, and
 * the same table, since a full permutation of [0, M * top_k) claims every entry once.
 *
 * ============================== shape of the launch ==============================
 *
 * One launch, no scratch and no prepass: a block owns `tb` tokens and 256 columns (a column a
 * thread, so a wave's 32 lanes read the 64 contiguous bytes of one slot's row -- two 32-byte
 * sectors, nothing wasted), and builds its own table for those tokens in LDS before the column
 * pass. The grid's y walks the token chunks and its x the column strips.
 *
 * `tb` is the launcher's answer to the one cost this structure has, the scan: every block re-reads
 * all T entries of `sorted_tok` to find the ones it owns, T dwords against tb * top_k * 256 outputs.
 * At tb = ceil(M / 64) the scan is about half the block's own load count, and it reads out of L2 --
 * `sorted_tok` is a few tens of KiB -- while the column pass streams `y_expert` from memory. Decode
 * gets tb = 1 (T is 8 or 10 slots then) and prefill a chunk big enough to make the scan cheap, both
 * without a second kernel or a scratch allocation, which is why this row claims no scratch and so
 * stays concurrent.
 *
 * The tables are sized by the launch (dynamic LDS): 8 B a (token, slot) pair for the row index and
 * the widened weight, 4 B a token for the gate, and `kGatherPairs` caps them at 16 KiB. The route
 * weights are hoisted beside the table because `w[t, j]` does not depend on the column and, read
 * inside the column loop, each load would serialise the `y_expert` load behind it.
 *
 * ============================== the shared arm's gate ==============================
 *
 * libref's sigmoid is `1.0f / (1.0f + (float)std::exp((double)(-x)))`, and there is one of these a
 * TOKEN, not an element: M calls a launch, and 16 M for a 4096-token chunk is still under a
 * microsecond of fp64 at this family's 1/16 rate. That is worth the one instruction that makes the
 * gate libref's value rather than an ulp away from it -- the device `expf` is a ~1-ulp polynomial,
 * and an f32 ulp in the gate moves `bf16(shared * gate)` by a whole bf16 step on the elements whose
 * product sits near a rounding boundary. The division is IEEE: HIP compiles `-prec-div=true`.
 *
 * ============================== what the launcher refuses ==============================
 *
 * An operand that is not bf16 (the plane libref reads and the schema derives from `dtype`), a
 * `sorted_tok` that is not contiguous i32, a shared arm with one tensor of its pair, an `act` other
 * than "none" or "sigmoid" where the arm is handed (and nowhere else: the reference ignores it when
 * it is not), `top_k` over kGatherTopK, and a row or slot count past int32. The route weights are
 * the one operand read at its own dtype rather than at `dtype`: the schema draws them bf16, and the
 * f32 plane a router that keeps its scores wide would hand over is the same op one arm over.
 */
#include "gen_moe_sort.h"

#include <cstring>

namespace {

/* Threads a block: a column a thread, so a block covers 256 consecutive columns of its chunk's
 * tokens, and `tb` bounds its LDS footprint (below). */
constexpr int kGatherThreads = 256;
/* The slots a token may have. The row declares it; the tables are sized by the launch, so this is
 * a ceiling and not a stride. */
constexpr int kGatherTopK = 64;
/* The LDS budget in (token, slot) pairs: 16 KiB of tables, plus the gates. */
constexpr int kGatherPairs = 2048;
/* Tokens a scan pass is worth: the divisor of the launcher's `tb` (see the header), and the most
 * a chunk holds however wide the geometry is. */
constexpr int kGatherScanTok = 64;
constexpr int kGatherMaxTb   = 64;

/* A routing weight, at the dtype the tensor itself declares. */
template <bool W32>
__device__ __forceinline__ float gather_w(const void* ew, size_t i) {
    if constexpr (W32) return ((const float*)ew)[i];
    else return bf16_to_f32((uint16_t)((const uint16_t*)ew)[i]);
}

/* libref's `act_sigmoid`, through fp64: see the header. */
__device__ __forceinline__ float gather_sigmoid(float x) {
    return 1.0f / (1.0f + (float)exp(-(double)x));
}

/* SHARED: the optional shared expert's row is folded in. W32: the route weights are f32 rather
 * than the checkpoint's bf16. */
template <bool SHARED, bool W32>
__global__ __launch_bounds__(kGatherThreads) void gather_kernel(
    const uint16_t* __restrict__ ye, const void* __restrict__ ew,
    const int32_t* __restrict__ sorted, const uint16_t* __restrict__ sh,
    const uint16_t* __restrict__ sg, uint16_t* __restrict__ y,
    int M, int n, int top_k, int T, int tb, int ye_ld, int ew_ld, int y_ld, int sh_ld, int sg_ld,
    int sig) {
    /* inv[tt * top_k + j], then w[tt * top_k + j], then the chunk's gates. */
    extern __shared__ __align__(16) uint32_t smem[];
    int32_t* __restrict__ s_inv = (int32_t*)smem;
    float* __restrict__ s_w = (float*)(s_inv + tb * top_k);
    float* __restrict__ s_g = s_w + tb * top_k;

    const int tid = (int)threadIdx.x;
    const int t0  = (int)blockIdx.y * tb;
    const int nt  = min(tb, M - t0);                 /* the tokens this chunk holds */
    const int lo  = t0 * top_k, hi = lo + nt * top_k;

    /* Every slot starts unclaimed and the route weights are widened once here, so the column pass
     * reads both from LDS and a slot nobody claims reads -1 from the fill. */
    for (int tt = 0; tt < nt; ++tt) {
        const size_t wrow = (size_t)(t0 + tt) * ew_ld;
        for (int j = tid; j < top_k; j += kGatherThreads) {
            s_inv[tt * top_k + j] = -1;
            s_w[tt * top_k + j] = gather_w<W32>(ew, wrow + (size_t)j);
        }
    }
    if constexpr (SHARED) {
        if (tid < nt) {
            const float v0 = bf16_to_f32((uint16_t)ldg_u16(sg + (size_t)(t0 + tid) * sg_ld));
            s_g[tid] = sig ? gather_sigmoid(v0) : v0;
        }
    }
    /* Fill and scan are separated: the fill writes every entry and the scan only the claimed ones,
     * so a barrier is what keeps a claimed entry's row from being overwritten by the -1. */
    __syncthreads();

    /* The chunk's inverse permutation, out of the sort. Entries of other chunks -- and the -1 of a
     * dropped slot -- fall outside [lo, hi) and are ignored, as in the reference's block scan. */
    for (int i = tid; i < T; i += kGatherThreads) {
        const int32_t f = sorted[i];
        if (f >= lo && f < hi) s_inv[f - lo] = i;
    }
    __syncthreads();

    const int c = (int)blockIdx.x * kGatherThreads + tid;
    if (c >= n) return;

    for (int tt = 0; tt < nt; ++tt) {
        const int32_t* __restrict__ inv = s_inv + tt * top_k;
        const float* __restrict__ w = s_w + tt * top_k;
        float acc = 0.0f;
        for (int j = 0; j < top_k; ++j) {
            const int32_t i = inv[j];
            if (i < 0) continue;
            acc = acc + w[j] * bf16_to_f32((uint16_t)ldg_u16(&ye[(size_t)i * ye_ld + c]));
        }
        const int t = t0 + tt;
        uint16_t v = f32_to_bf16(acc);
        if constexpr (SHARED) {
            /* The pair's two narrows: the shared row's scaled value is rounded, then the sum. */
            const float p = bf16_to_f32((uint16_t)ldg_u16(&sh[(size_t)t * sh_ld + c])) * s_g[tt];
            v = f32_to_bf16(bf16_to_f32(f32_to_bf16(p)) + bf16_to_f32(v));
        }
        y[(size_t)t * y_ld + c] = v;
    }
}

}  /* namespace */

/* 6-operand moe_gather schema: [y_expert, expert_w, sorted_tok, shared?, shared_gate?, y]. */
extern "C" int gen_rad_moe_gather(const RadArgs* a, RadStream stream) {
    if (!a) return GEN_NO(RAD_E_INVAL);
    const char* dt = gen_gets(a, "dtype");
    if (dt && std::strcmp(dt, "bf16") != 0) return GEN_NO(RAD_E_DTYPE);

    const RadTensor* ye = gen_opt(a, 0);
    const RadTensor* ew = gen_opt(a, 1);
    const RadTensor* st = gen_opt(a, 2);
    const RadTensor* sh = gen_opt(a, 3);
    const RadTensor* sg = gen_opt(a, 4);
    const RadTensor* Y  = gen_opt(a, 5);
    if (!ye || !ew || !st || !Y) return GEN_NO(RAD_E_INVAL);
    if (!gen_p(ye) || !gen_p(ew) || !gen_p(st) || !gen_wp(Y)) return GEN_NO(RAD_E_INVAL);
    if (!gen_is_bf16(ye) || !gen_is_bf16(Y)) return GEN_NO(RAD_E_DTYPE);
    if (ew->dtype != RAD_BF16 && ew->dtype != RAD_F32) return GEN_NO(RAD_E_DTYPE);
    if (st->dtype != RAD_I32 || !rad_tensor_is_contiguous(st)) return GEN_NO(RAD_E_STRIDE);
    /* The shared arm is a pair or neither, and its `act` is read only where the arm is handed, as
     * the reference reads it: an unknown activation is refused there and nowhere else. */
    if ((sh != nullptr) != (sg != nullptr)) return GEN_NO(RAD_E_INVAL);
    int sig = 0;
    if (sh) {
        if (!gen_is_bf16(sh) || !gen_is_bf16(sg)) return GEN_NO(RAD_E_DTYPE);
        const char* act = gen_gets(a, "act");
        if (act && !std::strcmp(act, "sigmoid")) sig = 1;
        else if (act && std::strcmp(act, "none") != 0) return GEN_NO(RAD_E_INVAL);
    }

    const long long n = gen_geti_or(a, "n", 0);
    const long long top_k = gen_geti_or(a, "top_k", 0);
    if (n <= 0 || top_k <= 0) return GEN_NO(RAD_E_SHAPE);
    if (top_k > kGatherTopK) return GEN_NO(RAD_E_UNSUPPORTED);
    const long long ynel = gen_numel(Y);
    if (ynel <= 0 || (ynel % n) != 0) return GEN_NO(RAD_E_SHAPE);
    const long long M = ynel / n;
    const long long T = M * top_k;
    if (gen_numel(st) < T || gen_numel(ew) < T || gen_numel(ye) < T * n) return GEN_NO(RAD_E_SHAPE);
    if (n > 0x7fffffffLL || M > 0x7fffffffLL || T > 0x7fffffffLL) return GEN_NO(RAD_E_UNSUPPORTED);

    long long yerows = 0, yrows = 0, wrows = 0;
    const long long ye_ld = gen_r2d_rows_pitch(ye, n, &yerows);
    const long long y_ld  = gen_r2d_rows_pitch(Y, n, &yrows);
    const long long ew_ld = gen_r2d_rows_pitch(ew, top_k, &wrows);
    if (ye_ld < n || y_ld < n || ew_ld < top_k) return GEN_NO(RAD_E_STRIDE);
    if (yerows < T || yrows < M || wrows < M) return GEN_NO(RAD_E_SHAPE);
    long long sh_ld = 0, sg_ld = 0;
    if (sh) {
        long long shrows = 0, sgrows = 0;
        sh_ld = gen_r2d_rows_pitch(sh, n, &shrows);
        sg_ld = gen_r2d_rows_pitch(sg, 1, &sgrows);
        if (sh_ld < n || sg_ld < 1) return GEN_NO(RAD_E_STRIDE);
        if (shrows < M || sgrows < M) return GEN_NO(RAD_E_SHAPE);
    }

    /* The chunk: enough tokens that the block's scan of the sort stays under its own column pass,
     * never more than the LDS budget holds. */
    long long tb = (M + kGatherScanTok - 1) / kGatherScanTok;
    if (tb > kGatherMaxTb) tb = kGatherMaxTb;
    if (tb * top_k > kGatherPairs) tb = kGatherPairs / top_k;
    if (tb < 1) tb = 1;
    const size_t smem = (size_t)(tb * top_k) * (sizeof(int32_t) + sizeof(float)) +
                        (size_t)tb * sizeof(float);

    const dim3 grid((unsigned)((n + kGatherThreads - 1) / kGatherThreads),
                    (unsigned)((M + tb - 1) / tb));
    const dim3 block((unsigned)kGatherThreads);
    const hipStream_t st_stream = (hipStream_t)stream;
    const bool w32 = ew->dtype == RAD_F32;

    const uint16_t* yep = (const uint16_t*)gen_p(ye);
    const void*     ewp = gen_p(ew);
    const int32_t*  stp = (const int32_t*)gen_p(st);
    const uint16_t* shp = sh ? (const uint16_t*)gen_p(sh) : nullptr;
    const uint16_t* sgp = sg ? (const uint16_t*)gen_p(sg) : nullptr;
    uint16_t*       yp  = (uint16_t*)gen_wp(Y);

#define GEN_GATHER(SH, WIDE)                                                                     \
    do {                                                                                         \
        gather_kernel<SH, WIDE><<<grid, block, smem, st_stream>>>(                                \
            yep, ewp, stp, shp, sgp, yp, (int)M, (int)n, (int)top_k, (int)T, (int)tb, (int)ye_ld,  \
            (int)ew_ld, (int)y_ld, (int)sh_ld, (int)sg_ld, sig);                                  \
    } while (0)
    if (sh) {
        if (w32) GEN_GATHER(true, true);
        else     GEN_GATHER(true, false);
    } else {
        if (w32) GEN_GATHER(false, true);
        else     GEN_GATHER(false, false);
    }
#undef GEN_GATHER

    return hipGetLastError() == hipSuccess ? RAD_OK : GEN_NO(RAD_E_DEVICE);
}
