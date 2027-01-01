// r4d_ar_ihc_junction.hip -- ar_rmsnorm_ihc_junction: the exact all-reduce of a block's output with
// Hy4-flash's iHC junction (rmsnorm_ihc_junction, r4d_ihc.h's junction_row) as its epilogue, at two
// ranks and at four. Byte-identical to `[add_bf16 ->] all_reduce (exact) ->
// rmsnorm_ihc_junction`, which is itself the five unfused ops' bytes.
//
//   * A block owns whole rows (the junction's norms close over a row), the partition of
//     ar_rmsnorm_quant_i8 (r4d_rmsnorm_quant_i8.hip), whose transport this copies: at two ranks the
//     one-shot's per-block handshake, the double-buffered slot, the device-resident sequence and the
//     push check (r4d_ar_seq.h), so the instance (r4d_rad_ar_ln_init's, keyed {M_hi * n}) is shared
//     with the standalone all_reduce of the same bound; at four the wide family's one-shot
//     (r4d_ar_wide.h), as ar_rmsnorm_quant_i8_4rank and ar_hc_write_4rank ride it.
//   * With `b` (the MoE join) each block first forms its rows' a = bf16(a + b) and stores it, as
//     add_bf16 does, and that is the message.
//   * The fold is the standalone exact all-reduce's arithmetic: two ranks, the f32 sum of the two
//     bf16 values rounded once as (__hip_bfloat16) rounds (r4d_ar_oneshot_2rank_exact.hip's vadd);
//     four ranks, fp32 from 0.0f in ascending rank, one rounding (fold_word8, as the four-rank
//     one-shot's ar_vsum). The sum is stored back into `a` (the all-reduce is in place) and the
//     junction then reads it.
//
// The fold reads every source of a word before it stores it, by the thread that pushed it; no peer
// reads this rank's `a`, so in place is safe. 512 threads a block; LDS n bf16 + about 1 KiB.
#include "r4d.h"
#include "r4d_args.h"
#include "r4d_emit.h"
#include <type_traits>
#include "r4d_chain.h"
#include "r4d_ar_seq.h"
#include "r4d_ar_wide.h"
#include "r4d_ihc.h"
#include "r4d_launch.h"
#include <hip/hip_bf16.h>
#include <cstdint>
#include <cstring>

using namespace r4d_ihc;

namespace {

#define R4D_ARIJ_SPIN_MAX 4000000000ULL
#define R4D_ARIJ_FLAG_DEADLINE 3000000000ULL

__device__ __forceinline__ bool r4d_ar_spin_late(unsigned long long z, unsigned long long& t0) {
    if ((z & 0xffffull) != 0ull) return false;
    const unsigned long long now = wall_clock64();
    if (t0 == 0ull) { t0 = now; return false; }
    return now - t0 > R4D_ARIJ_FLAG_DEADLINE;
}

__device__ __forceinline__ void arij_store_rel(unsigned int* p, unsigned int v) {
    __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ unsigned int arij_load_acq(const unsigned int* p) {
    return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}
/* the split junction's two words are this rank's own memory, so agent scope is enough (the
 * wire's flags above cross cards and stay system wide). */
__device__ __forceinline__ void arij_store_rel_ag(unsigned int* p, unsigned int v) {
    __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}
__device__ __forceinline__ unsigned int arij_load_acq_ag(const unsigned int* p) {
    return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
}

// The two-rank fold of a word: mine + peer in f32, rounded as (__hip_bfloat16) rounds.
__device__ __forceinline__ int4 arij_fold2(const int4 a, const int4 b) {
    const uint32_t wa[4] = { (uint32_t)a.x, (uint32_t)a.y, (uint32_t)a.z, (uint32_t)a.w };
    const uint32_t wb[4] = { (uint32_t)b.x, (uint32_t)b.y, (uint32_t)b.z, (uint32_t)b.w };
    uint32_t o[4];
#pragma unroll
    for (int k = 0; k < 4; ++k)
        o[k] = bf16_pack_hi(bf16_hi_rne_nan(bf16w_lo(wa[k]) + bf16w_lo(wb[k])),
                            bf16_hi_rne_nan(bf16w_hi(wa[k]) + bf16w_hi(wb[k])));
    return make_int4((int)o[0], (int)o[1], (int)o[2], (int)o[3]);
}

// The four-rank fold of a word (fold_word8, r4d_rmsnorm_quant_i8.hip): fp32 from 0.0f, the sources
// in ascending rank, one rounding through bf16_hi_rne_nan.
template <int WS>
__device__ __forceinline__ int4 arij_foldN(const int4* const* src4, size_t k) {
    int4 v[WS];
#pragma unroll
    for (int r = 0; r < WS; ++r) v[r] = src4[r][k];
    float acc[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = 0.0f;
#pragma unroll
    for (int r = 0; r < WS; ++r) {
        const uint16_t* pv = reinterpret_cast<const uint16_t*>(&v[r]);
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] += bf16_to_f32(pv[j]);
    }
    int4 a;
    uint16_t* pa = reinterpret_cast<uint16_t*>(&a);
#pragma unroll
    for (int j = 0; j < 8; ++j) pa[j] = (uint16_t)(bf16_hi_rne_nan(acc[j]) >> 16);
    return a;
}

// add_bf16's word: bf16(f32(a) + f32(b)).
__device__ __forceinline__ int4 arij_add(const int4 a, const uint16_t* b) {
    float u[8], v[8];
    unpack8(make_uint4((uint32_t)a.x, (uint32_t)a.y, (uint32_t)a.z, (uint32_t)a.w), u);
    unpack8(*(const uint4*)b, v);
    uint16_t o[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) o[e] = f32_to_bf16(u[e] + v[e]);
    const uint4 w = pack8(o);
    return make_int4((int)w.x, (int)w.y, (int)w.z, (int)w.w);
}

// The rows [r0, r1) of `a`, reduced, through the junction.
// when TAIL && lds_rows >= B, process B rows per pass so each float4 load of the 384 KiB
// `fn` matrix is shared across B rows (75% less L2 traffic at B=4). Per-row arithmetic is identical.
template <int HC, bool POST, bool TAIL>
__device__ __forceinline__ void arij_rows(JuncLds<HC, POST>& L, uint16_t* ybuf, uint16_t* a,
                                          JuncRow r, int r0, int r1, uint64_t pp, uint64_t hp,
                                          uint64_t xnp, uint64_t yp, uint64_t xp, int lds_rows) {
    const uint32_t n = r.n, wpr = n / 8u, t = threadIdx.x;
    int row = r0;
    if constexpr (TAIL) {
        constexpr int B = (HC <= 4) ? 4 : 2;
        constexpr int R = POST ? 2 * HC : HC;
        if (lds_rows >= B) {
            __shared__ float pv_b[B][HC];
            const uint32_t pieces = (uint32_t)HC * n / 8u;
            for (; row + B <= r1; row += B) {
#pragma unroll
                for (int b = 0; b < B; ++b) {
                    const uint4* ar = (const uint4*)(a + (size_t)(row + b) * n);
                    uint16_t* yb = ybuf + (size_t)b * n;
                    for (uint32_t q = t; q < wpr; q += kThreads) ((uint4*)yb)[q] = ar[q];
                    if (t < (uint32_t)HC) pv_b[b][t] = (r.post_row + (size_t)(row + b) * pp)[t];
                }
                __syncthreads();
#pragma unroll
                for (int b = 0; b < B; ++b) {
                    uint16_t* yb = ybuf + (size_t)b * n;
                    uint16_t* yrb = r.yr ? r.yr + (size_t)(row + b) * yp : nullptr;
                    norm_row(yb, r.w_post, n, r.eps, r.wadd, r.mult, L.red1,
                             [&](uint32_t q, uint4 w) {
                                 *(uint4*)(yb + 8u * q) = w;
                                 if (yrb) *(uint4*)(yrb + 8u * q) = w;
                             });
                    __syncthreads();
                }
                float acc[B][R + 1];
#pragma unroll
                for (int b = 0; b < B; ++b)
#pragma unroll
                    for (int k = 0; k <= R; ++k) acc[b][k] = 0.0f;
                for (uint32_t p = t; p < pieces; p += kThreads) {
                    const uint32_t c0 = 8u * p, j = c0 / n, i0 = c0 - j * n;
                    float f[B][8];
#pragma unroll
                    for (int b = 0; b < B; ++b) {
                        uint16_t* hrb = r.hr + (size_t)(row + b) * hp;
                        const uint16_t* yb = ybuf + (size_t)b * n;
                        float hf[8], yf[8];
                        unpack8(*(const uint4*)(hrb + c0), hf);
                        unpack8(*(const uint4*)(yb + i0), yf);
                        const float pj = pv_b[b][j];
                        uint16_t bb[8];
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            bb[e] = f32_to_bf16(__fadd_rn(__fmul_rn(pj, yf[e]), hf[e]));
                            f[b][e] = bf16_to_f32(bb[e]);
                        }
                        *(uint4*)(hrb + c0) = pack8(bb);
                    }
                    acc_piece_batch<R, B>(acc, f, r.fn, r.fp, c0);
                }
#pragma unroll
                for (int b = 0; b < B; ++b) {
                    JuncRow tr = r;
                    tr.post_row += (size_t)(row + b) * pp;
                    tr.hr += (size_t)(row + b) * hp;
                    tr.xnr += (size_t)(row + b) * xnp;
                    if (tr.cq) {
                        tr.cq += (size_t)(row + b) * tr.cqp;
                        tr.cs += (size_t)(row + b) * tr.csp;
                    }
                    if (tr.yr) tr.yr += (size_t)(row + b) * yp;
                    if (tr.xr) tr.xr += (size_t)(row + b) * xp;
                    uint16_t* yb = ybuf + (size_t)b * n;
                    finish<HC, POST>(acc[b], L.part, L.gate, tr.scale, tr.base, tr.post_row,
                                     (uint32_t)HC * n, tr.ieps, tr.heps, tr.pmag);
                    junction_tail<HC, POST>(L, yb, tr);
                    __syncthreads();
                }
            }
        }
    }
    for (; row < r1; ++row) {
        const uint4* ar = (const uint4*)(a + (size_t)row * n);
        for (uint32_t q = t; q < wpr; q += kThreads) ((uint4*)ybuf)[q] = ar[q];
        JuncRow tr = r;
        tr.post_row += (size_t)row * pp;
        tr.hr += (size_t)row * hp;
        if (TAIL) tr.xnr += (size_t)row * xnp;
        if (tr.cq) { tr.cq += (size_t)row * tr.cqp; tr.cs += (size_t)row * tr.csp; }
        if (tr.yr) tr.yr += (size_t)row * yp;
        if (tr.xr) tr.xr += (size_t)row * xp;
        junction_row<HC, POST, TAIL>(L, ybuf, tr);
        __syncthreads();   /* ybuf and L are the next row's */
    }
}

// one row over the blocks of its split, the operands and offsets of arij_rows' row.
template <int HC, bool POST, bool TAIL>
__device__ __forceinline__ void arij_row_split(JuncLds<HC, POST>& L, uint16_t* ybuf, uint16_t* a,
                                               JuncRow r, int row, int wlo, int whi, uint64_t pp,
                                               uint64_t hp, uint64_t xnp, uint64_t yp, uint64_t xp,
                                               int parts, float* part, unsigned int* arrive,
                                               unsigned int* folded) {
    const uint32_t n = r.n, wpr = n / 8u;
    const uint4* ar = (const uint4*)(a + (size_t)row * n);
    for (uint32_t q = threadIdx.x; q < wpr; q += kThreads) ((uint4*)ybuf)[q] = ar[q];
    JuncRow t = r;
    t.post_row += (size_t)row * pp;
    t.hr += (size_t)row * hp;
    if (TAIL) t.xnr += (size_t)row * xnp;
    if (t.cq) { t.cq += (size_t)row * t.cqp; t.cs += (size_t)row * t.csp; }
    if (t.yr) t.yr += (size_t)row * yp;
    if (t.xr) t.xr += (size_t)row * xp;
    junction_row_split<HC, POST, TAIL>(L, ybuf, t, wlo, whi, parts, part, arrive, folded);
}

#define R4D_ARIJ_ROWPARAMS                                                                         \
    uint16_t* __restrict__ a, const uint16_t* __restrict__ b, JuncRow r, uint64_t bp, uint64_t pp, \
    uint64_t hp, uint64_t xnp, uint64_t yp, uint64_t xp, int64_t M

// ---- four ranks: the wide family's exact one-shot (r4d_ar_oneshot_Nrank_exact.hip), as
// ar_rmsnorm_quant_i8_wide_kernel rides it, with the junction as its epilogue.
// The peers as a kernel argument without the padding R4DArWidePeers<int4, 3> has behind its three
// ranks (a recorded pass's audit compares argument bytes); rebuilt as one in the kernel.
struct ArijPeers {
    int4* scratch[3];
    unsigned int* flags[3];
    int rank[4];
};
static_assert(sizeof(ArijPeers) == sizeof(R4DArWidePeers<int4, 3>) &&
                  std::has_unique_object_representations_v<ArijPeers>,
              "ArijPeers is a kernel argument by value and carries no padding");
template <int HC, bool POST, bool TAIL, bool ADD, class CH>
__global__ __launch_bounds__(kThreads) void ar_ihc_junction_4rank_kernel(
    R4D_ARIJ_ROWPARAMS, ArijPeers pa, const int4* __restrict__ my_base,
    unsigned int* __restrict__ my_flags, unsigned int* __restrict__ seq_ctrs, int slot_stride16,
    int rank, int drain, int acq, int pub, long long* gate, unsigned int* gate_ctr, int lds_rows) {
    constexpr int WS = 4, NPEERS = WS - 1;
    if (CH::on) r4d_chain_wait();
    R4DArWidePeers<int4, NPEERS> peers;
#pragma unroll
    for (int p = 0; p < NPEERS; ++p) {
        peers.scratch[p] = pa.scratch[p];
        peers.flags[p] = pa.flags[p];
        peers.rank[p] = pa.rank[p];
    }
    R4D_DYN_LDS(uint4, jbuf);
    __shared__ JuncLds<HC, POST> L;
    __shared__ unsigned int s_seq, s_slot;
    const int bk = (int)blockIdx.x, nb = (int)gridDim.x, tid = (int)threadIdx.x;
    const int r0 = (int)(((long)bk * M) / nb), r1 = (int)(((long)(bk + 1) * M) / nb);
    const int wpr = (int)(r.n >> 3);
    const int k0 = r0 * wpr, k1 = r1 * wpr;
    int4* const a4 = (int4*)a;

    const long long gate_word = r4d_ar_link_word(gate, (unsigned int)tid);
    r4d_ar_seq_take(seq_ctrs, R4D_AR_WIDE_MAX_BLOCKS, s_seq, s_slot);
    const unsigned int s = s_seq;
    const int parity = (int)s_slot;
    int4* ps[NPEERS];
#pragma unroll
    for (int p = 0; p < NPEERS; ++p)
        ps[p] = peers.scratch[p] + ((size_t)parity * WS + rank) * (size_t)slot_stride16;
    for (int k = k0 + tid; k < k1; k += kThreads) {
        int4 v = a4[k];
        if (ADD) {
            const int row = k / wpr, q = k - row * wpr;
            v = arij_add(v, b + (size_t)row * bp + 8 * q);
            a4[k] = v;
        }
#pragma unroll
        for (int p = 0; p < NPEERS; ++p) ps[p][k] = v;
    }
    r4d_ar_handshake<WS>(peers, my_flags, bk, rank, 2u * s, drain, acq, pub);
    r4d_ar_link_landed(gate, gate_word, gate_ctr, (unsigned int)nb, (unsigned int)tid);

    const int4* src4[WS];
#pragma unroll
    for (int q = 0; q < WS; ++q)
        src4[q] = q == rank ? (const int4*)a4
                            : my_base + ((size_t)parity * WS + q) * (size_t)slot_stride16;
    for (int k = k0 + tid; k < k1; k += kThreads) a4[k] = arij_foldN<WS>(src4, (size_t)k);
    __syncthreads();
    arij_rows<HC, POST, TAIL>(L, (uint16_t*)jbuf, a, r, r0, r1, pp, hp, xnp, yp, xp, lds_rows);
    if (CH::on) r4d_chain_done();
}

// A block count off the full-card cliff (r4d_cliff_rows): one block fewer where the grid's waves
// would land on it. Blocks own whole rows by an even split, so the bytes do not depend on the count,
// and every rank derives the same count from the same M.
inline int arij_off_cliff(int nb) {
    while (nb > 1 && r4d_cliff_rows((uint32_t)nb, 1, kWaves) != (uint32_t)nb) --nb;
    return nb;
}

}  // namespace

// The four-rank launch: r4d_ar_rmsnorm_quant_i8_4rank's IPC arguments and checks, one-shot only.
extern "C" int r4d_ar_ihc_junction_4rank(long peer_scratch0, long peer_scratch1,
                                         long peer_scratch2, long peer_flags0, long peer_flags1,
                                         long peer_flags2, long my_scratch, long my_flags,
                                         long seq_ctrs, long slot_stride16, const void* jv,
                                         int rank, long stream, int nblocks, int drain, int acq,
                                         int pub, int chain, long gate, long gate_ctr) {
    constexpr int WS = 4, NPEERS = WS - 1;
    const R4dIhcJunction& j = *(const R4dIhcJunction*)jv;
    const long ps[NPEERS] = { peer_scratch0, peer_scratch1, peer_scratch2 };
    const long pf[NPEERS] = { peer_flags0, peer_flags1, peer_flags2 };
    if (!my_scratch || !my_flags || !seq_ctrs) return -1;
    if (rank < 0 || rank >= WS) return -1;
    if (j.ap != (long long)j.r.n) return -2;
    if ((long)j.M * j.r.n / 8 > slot_stride16) return -7;
    const int M = (int)j.M;
    ArijPeers peers;
    std::memset(&peers, 0, sizeof peers);
    for (int i = 0; i < NPEERS; ++i) {
        if (!ps[i] || !pf[i]) return -1;
        peers.scratch[i] = (int4*)ps[i];
        peers.flags[i] = (unsigned int*)pf[i];
        peers.rank[i] = i < rank ? i : i + 1;
    }
    int nb = nblocks < 1 ? 1 : nblocks;
    if (nb > M) nb = M;
    if (nb > R4D_AR_WIDE_MAX_BLOCKS) nb = R4D_AR_WIDE_MAX_BLOCKS;
    nb = arij_off_cliff(nb);
    try {
        const long slot_bytes = 2L * WS * slot_stride16 * 16;
        const long flag_bytes = (long)nb * WS * (long)sizeof(unsigned int);
        r4d_ar_check_extent(my_scratch, slot_bytes, "ar_rmsnorm_ihc_junction", "my_scratch");
        r4d_ar_check_extent(my_flags, flag_bytes, "ar_rmsnorm_ihc_junction", "my_flags");
        r4d_ar_check_extent(seq_ctrs, 2L * R4D_AR_WIDE_MAX_BLOCKS * (long)sizeof(unsigned int),
                            "ar_rmsnorm_ihc_junction", "seq_ctrs");
        for (int i = 0; i < NPEERS; ++i) {
            r4d_ar_check_extent(ps[i], slot_bytes, "ar_rmsnorm_ihc_junction", "peer scratch");
            r4d_ar_check_extent(pf[i], flag_bytes, "ar_rmsnorm_ihc_junction", "peer flags");
        }
    } catch (...) {
        return -8;
    }
    const bool ch = chain != 0;
    const bool add = j.b != nullptr;
    const int want_b = (j.hc <= 4) ? 4 : 2;
    const int lds_rows = (j.tail && M >= nb * want_b && j.r.n <= 6144u) ? want_b : 1;
    const uint32_t lds = j.r.n * 2u * (uint32_t)lds_rows;
#define R4D_ARIJ4_K(HC_, PO_, TA_, AD_, CH_)                                                       \
    R4D_EMIT((RadStream)stream, (ar_ihc_junction_4rank_kernel<HC_, PO_, TA_, AD_, CH_>),          \
             dim3((uint32_t)nb), dim3(kThreads), lds, j.a, j.b, j.r, (uint64_t)j.bp,               \
             (uint64_t)j.pp, (uint64_t)j.hp, (uint64_t)j.xnp, (uint64_t)j.yp, (uint64_t)j.xp,       \
             (int64_t)M, peers, (const int4*)my_scratch, (unsigned int*)my_flags, (unsigned int*)seq_ctrs,     \
             (int)slot_stride16, rank, drain, acq, pub, (long long*)gate, (unsigned int*)gate_ctr, \
             lds_rows)
#define R4D_ARIJ4_C(HC_, PO_, TA_, AD_)                                                            \
    (ch ? R4D_ARIJ4_K(HC_, PO_, TA_, AD_, r4dchain) : R4D_ARIJ4_K(HC_, PO_, TA_, AD_, R4dUnchained))
#define R4D_ARIJ4_A(HC_, PO_, TA_)                                                                 \
    (add ? R4D_ARIJ4_C(HC_, PO_, TA_, true) : R4D_ARIJ4_C(HC_, PO_, TA_, false))
#define R4D_ARIJ4_HC(HC_)                                                                          \
    rc = !j.tail ? R4D_ARIJ4_A(HC_, false, false)                                                  \
                 : j.post ? R4D_ARIJ4_A(HC_, true, true) : R4D_ARIJ4_A(HC_, false, true)
    int rc;
    switch (j.hc) {
        case 2: R4D_ARIJ4_HC(2); break;
        case 4: R4D_ARIJ4_HC(4); break;
        case 8: R4D_ARIJ4_HC(8); break;
        default: return -5;
    }
#undef R4D_ARIJ4_HC
#undef R4D_ARIJ4_A
#undef R4D_ARIJ4_C
#undef R4D_ARIJ4_K
    return rc == RAD_OK ? 0 : -4;
}
