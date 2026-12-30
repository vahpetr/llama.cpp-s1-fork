/* opshapes.cpp -- operand shapes, dtype widening and the seeded fill (opshapes.h).
 *
 * Shared by rad-kbench and rad-tune so the tuner and the checker generate identical bytes.
 */
#include "opshapes.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <mutex>
#include <thread>

namespace rad {

int rad_operand_shapes_hook(const RadKernelInfo* k, const Geometry& g, int n_opd,
                            std::vector<OpdShape>* out) {
    if (!k || !k->opd_shape || n_opd <= 0) return RAD_E_UNSUPPORTED;
    out->assign((size_t)n_opd, OpdShape{});
    for (int i = 0; i < n_opd; ++i) {
        RadOpdDesc d{};
        d.idx_const = -1;   /* the ABI's "draw" default */
        const int st = k->opd_shape(g.params(), g.n_params(), i, &d);
        if (st < 0) return st;
        /* An inexpressible rank is a hook bug, not a decline; it must not become a zero-extent
         * buffer that passes every comparison vacuously. */
        if (d.rank == 0 || d.rank > RAD_MAX_RANK) {
            if (!(d.flags & RAD_OPD_F_ABSENT)) return RAD_E_SHAPE;
        }
        OpdShape& o = (*out)[(size_t)i];
        o.dtype = d.dtype;
        o.shape.assign(d.shape, d.shape + (d.rank <= RAD_MAX_RANK ? d.rank : 0));
        o.absent     = (d.flags & RAD_OPD_F_ABSENT)     != 0;
        o.idx_unique = (d.flags & RAD_OPD_F_IDX_UNIQUE) != 0;
        o.idx_cu     = (d.flags & RAD_OPD_F_IDX_CU)     != 0;
        o.idx_prefix = (d.flags & RAD_OPD_F_IDX_PREFIX) != 0;
        o.idx_history = (d.flags & RAD_OPD_F_IDX_HISTORY) != 0;
        o.is_index   = d.fill == RAD_FILL_INDEX;
        o.idx_max    = d.idx_max;
        o.idx_const  = d.idx_const;
        o.fill_chunk = d.fill_chunk;
        switch (d.fill) {
            case RAD_FILL_SIGMOID:       o.fill = OpdShape::FillSigmoid;      break;
            case RAD_FILL_GATE_CUMSUM:   o.fill = OpdShape::FillGateCumsum;   break;
            case RAD_FILL_TRI_LOWER:     o.fill = OpdShape::FillTriLower;     break;
            case RAD_FILL_UNIT_ROW:      o.fill = OpdShape::FillUnitRow;      break;
            case RAD_FILL_SAMPLE_PARAMS: o.fill = OpdShape::FillSampleParams; break;
            case RAD_FILL_KV_SCALES:     o.fill = OpdShape::FillKvScales;     break;
            default:                     o.fill = OpdShape::FillNormal;       break;
        }
        for (int64_t e : o.shape) if (e <= 0 && !o.absent) return RAD_E_SHAPE;
    }
    return RAD_OK;
}

int rad_operand_shapes(const std::string& op, const Geometry& g, int n_opd, int64_t M,
                       std::vector<OpdShape>* out, const ShapeCtx* ctx) {
    (void)ctx;
    if (op != "gemm_nt_q") return RAD_E_UNSUPPORTED;

    auto gi = [&](const char* k, int64_t dflt) {
        long long v = 0;
        return g.get_i(k, &v) ? (int64_t)v : dflt;
    };
    const int64_t N     = gi("N", 0);
    const int64_t K     = gi("K", 0);
    const int64_t group = gi("group", 128);
    const char* q = g.get_s("dtype");

    out->clear();
    auto add = [&](uint32_t d, std::vector<int64_t> s) {
        OpdShape o;
        o.dtype = d; o.shape = std::move(s);
        out->push_back(std::move(o));
    };
    auto skip_opd = [&]() { OpdShape o; o.absent = true; out->push_back(std::move(o)); };

    /* Packed-weight gemm_nt_q grids. All other ops and gemm_nt_q grids are described by libref's
     * RadKernelInfo::opd_shape hook (ref_shapes.cpp). `b` is the codes as declared and stored,
     * [N, K] of the sub-byte code dtype: the reference reads that tensor, and a kernel's own
     * arrangement (fragments, tiles) comes from its layout hooks, not from this description. */
    if (q && std::strcmp(q, "mxfp4a8") == 0) {
        if (N <= 0 || K <= 0 || group != 32) return RAD_E_UNSUPPORTED;
        add((uint32_t)RAD_F8E4M3, {M, K});
        add((uint32_t)RAD_F32,    {M, (K + 127) / 128});
        add((uint32_t)RAD_FP4E2M1, {N, K});        /* b       -- e2m1 codes */
        add((uint32_t)RAD_U8,     {K / 32, N});    /* b_scale -- E8M0, [K/32][N] */
        add((uint32_t)RAD_BF16,   {M, N});         /* y */
        skip_opd();                                /* a_sum */
        add((uint32_t)RAD_U8,     {N});            /* b_ref   -- the per-row reference */
    } else if (q && std::strcmp(q, "w2a8") == 0) {
        if (N <= 0 || K <= 0 || group != 128 || (K % 128) || (N % 16))
            return RAD_E_UNSUPPORTED;
        add((uint32_t)RAD_I8,   {M, K});                /* a       -- int8 codes */
        add((uint32_t)RAD_F32,  {M, 1});                /* a_scale -- one f32 per row */
        add((uint32_t)RAD_U2,   {N, K});                /* b       -- u2 codes */
        add((uint32_t)RAD_U32,  {N, K / group});        /* b_scale -- scale+zero dwords */
        add((uint32_t)RAD_BF16, {M, N});                /* y */
        add((uint32_t)RAD_F32,  {K / group, (M + 15) / 16 * 16});  /* a_sum, group-major */
        skip_opd();                                     /* b_ref */
    } else if (q && (std::strcmp(q, "w5a8i8") == 0 || std::strcmp(q, "w4a8i8_asym") == 0)) {
        if (N <= 0 || K <= 0 || group != 128 || (K % 128) || (N % 16))
            return RAD_E_UNSUPPORTED;
        const int64_t pb1 = gi("pb1", 0), pb2 = gi("pb2", 0);
        const int64_t e1 = pb1 > 0 && pb1 < N ? pb1 : N;
        int64_t e2 = pb2 > 0 && pb2 < N ? pb2 : N;
        if (e2 < e1) e2 = e1;
        const int64_t parts = e2 < N ? 3 : (e1 < N ? 2 : 1);
        const bool five = std::strcmp(q, "w5a8i8") == 0;
        add((uint32_t)RAD_I8,   {M, parts * K});                         /* a       */
        add((uint32_t)RAD_F32,  {M, parts * (K / 128)});                 /* a_scale */
        add((uint32_t)(five ? RAD_U5 : RAD_U4), {N, K});                 /* b       */
        add((uint32_t)RAD_U32,  {N, K / group});                         /* b_scale */
        add((uint32_t)RAD_BF16, {M, N});                                 /* y       */
        skip_opd();                                                      /* a_sum   */
        skip_opd();                                                      /* b_ref   */
    } else {
        return RAD_E_UNSUPPORTED;
    }

    if ((int)out->size() != n_opd) {
        RAD_DEBUG("%s: shape recipe produces %zu operands, the schema declares %d",
                  op.c_str(), out->size(), n_opd);
        return RAD_E_UNSUPPORTED;
    }
    for (const OpdShape& s : *out)
        for (int64_t d : s.shape)
            if (d <= 0) return RAD_E_UNSUPPORTED;
    return RAD_OK;
}

void rad_widen_into(const void* src, uint32_t dtype, int64_t n, float* dst) {
    if (n <= 0) return;
    switch (dtype) {
        case RAD_F32:
            std::memcpy(dst, src, (size_t)n * 4);
            break;
        case RAD_BF16:
            for (int64_t i = 0; i < n; ++i) {
                const uint32_t b = (uint32_t)((const uint16_t*)src)[i] << 16;
                float f;
                std::memcpy(&f, &b, 4);
                dst[i] = f;
            }
            break;
        case RAD_F16:
            for (int64_t i = 0; i < n; ++i) {
                const uint16_t h = ((const uint16_t*)src)[i];
                const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
                const uint32_t e = (h >> 10) & 0x1F, m = h & 0x3FF;
                uint32_t bits;
                if (e == 0) {
                    /* Subnormal: renormalise rather than flush; a flushed value would pass a
                     * norm-based tolerance while wrong. */
                    if (m == 0) bits = sign;
                    else {
                        int sh = -1;
                        uint32_t mm = m;
                        do { mm <<= 1; ++sh; } while ((mm & 0x400) == 0);
                        bits = sign | ((uint32_t)(112 - sh) << 23) | ((mm & 0x3FF) << 13);
                    }
                } else if (e == 0x1F) {
                    bits = sign | 0x7F800000u | (m << 13);
                } else {
                    bits = sign | ((e + 112) << 23) | (m << 13);
                }
                float f;
                std::memcpy(&f, &bits, 4);
                dst[i] = f;
            }
            break;
        /* OCP fp8. Without these the fp8 family would pass vacuously: inputs and outputs would
         * all read as zero. e4m3 has no infinity and S1111111 is its only NaN; e5m2 is
         * IEEE-shaped. */
        case RAD_F8E4M3:
            for (int64_t i = 0; i < n; ++i) {
                const uint8_t b = ((const uint8_t*)src)[i];
                const uint32_t sign = (uint32_t)(b & 0x80u) << 24;
                const uint32_t e = (b >> 3) & 0xFu, m = b & 0x7u;
                uint32_t bits;
                if (e == 0) {
                    if (m == 0) bits = sign;
                    else {                                  /* subnormal: m * 2^-9 */
                        int sh = -1;
                        uint32_t mm = m;
                        do { mm <<= 1; ++sh; } while ((mm & 0x8u) == 0);
                        bits = sign | ((uint32_t)(127 - 6 - sh) << 23) | ((mm & 0x7u) << 20);
                    }
                } else if (e == 0xFu && m == 0x7u) {
                    bits = sign | 0x7FC00000u;              /* the one NaN encoding */
                } else {
                    bits = sign | ((e + 127 - 7) << 23) | (m << 20);
                }
                float f;
                std::memcpy(&f, &bits, 4);
                dst[i] = f;
            }
            break;
        case RAD_F8E5M2:
            for (int64_t i = 0; i < n; ++i) {
                const uint8_t b = ((const uint8_t*)src)[i];
                const uint32_t sign = (uint32_t)(b & 0x80u) << 24;
                const uint32_t e = (b >> 2) & 0x1Fu, m = b & 0x3u;
                uint32_t bits;
                if (e == 0) {
                    if (m == 0) bits = sign;
                    else {
                        int sh = -1;
                        uint32_t mm = m;
                        do { mm <<= 1; ++sh; } while ((mm & 0x4u) == 0);
                        bits = sign | ((uint32_t)(127 - 14 - sh) << 23) | ((mm & 0x3u) << 21);
                    }
                } else if (e == 0x1Fu) {
                    bits = sign | 0x7F800000u | (m << 21);
                } else {
                    bits = sign | ((e + 127 - 15) << 23) | (m << 21);
                }
                float f;
                std::memcpy(&f, &bits, 4);
                dst[i] = f;
            }
            break;
        case RAD_I8:
            for (int64_t i = 0; i < n; ++i) dst[i] = (float)((const int8_t*)src)[i];
            break;
        case RAD_U8:
            for (int64_t i = 0; i < n; ++i) dst[i] = (float)((const uint8_t*)src)[i];
            break;
        case RAD_I32:
            for (int64_t i = 0; i < n; ++i) dst[i] = (float)((const int32_t*)src)[i];
            break;
        /* Integer types must be readable here: an unhandled dtype widens to zeros on both the
         * recorder's and the reader's side, so any output would pass. The set matches what
         * libref's element accessor reads. i64 is exact only up to 2^24 in float, enough for
         * what these operands carry (sizes, offsets, token ids). */
        case RAD_I16:
            for (int64_t i = 0; i < n; ++i) dst[i] = (float)((const int16_t*)src)[i];
            break;
        case RAD_I64:
            for (int64_t i = 0; i < n; ++i) dst[i] = (float)((const int64_t*)src)[i];
            break;
        case RAD_U32:
            for (int64_t i = 0; i < n; ++i) dst[i] = (float)((const uint32_t*)src)[i];
            break;
        case RAD_BOOL:
            for (int64_t i = 0; i < n; ++i)
                dst[i] = ((const uint8_t*)src)[i] ? 1.0f : 0.0f;
            break;
        default:
            /* Plugin-private dtype: left zeroed; the caller reports a zero reference as such. */
            std::memset(dst, 0, (size_t)n * sizeof(float));
            break;
    }
}

void rad_widen(const void* src, uint32_t dtype, int64_t n, std::vector<float>* out) {
    out->resize((size_t)std::max<int64_t>(n, 0));
    rad_widen_into(src, dtype, n, out->data());
}

/* Fixture inputs are redrawn from recorded seeds (kfixture.h), so every rounding below is part of
 * the recorded contract: changing one invalidates the recorded cases of that dtype. */
void rad_narrow(const float* src, uint32_t dtype, int64_t n, void* dst) {
    switch (dtype) {
        case RAD_F32:
            std::memcpy(dst, src, (size_t)n * 4);
            break;
        case RAD_BF16:
            /* Round-to-nearest-even, as rad-convert does; truncation would bias inputs toward
             * zero. */
            for (int64_t i = 0; i < n; ++i) {
                uint32_t b;
                std::memcpy(&b, &src[i], 4);
                ((uint16_t*)dst)[i] = (uint16_t)((b + 0x7FFFu + ((b >> 16) & 1u)) >> 16);
            }
            break;
        /* f16 and e5m2 truncate and flush subnormals to zero. */
        case RAD_F16:
            for (int64_t i = 0; i < n; ++i) {
                uint32_t x;
                std::memcpy(&x, &src[i], 4);
                const uint32_t sign = (x >> 16) & 0x8000u;
                int32_t e = (int32_t)((x >> 23) & 0xFF) - 127 + 15;
                const uint32_t m = x & 0x7FFFFF;
                uint16_t h;
                if (e >= 0x1F)      h = (uint16_t)(sign | 0x7C00u);
                else if (e <= 0)    h = (uint16_t)sign;
                else                h = (uint16_t)(sign | ((uint32_t)e << 10) | (m >> 13));
                ((uint16_t*)dst)[i] = h;
            }
            break;
        /* Unit normals fit E4M3 (max 448) unscaled. Round-to-nearest-even on the 3-bit mantissa
         * with a subnormal path, matching libref/ref_common.h. */
        case RAD_F8E4M3:
            for (int64_t i = 0; i < n; ++i) {
                float a = src[i] < 0 ? -src[i] : src[i];
                uint32_t sb;
                std::memcpy(&sb, &src[i], 4);
                const uint8_t sign = (uint8_t)((sb >> 24) & 0x80u);
                if (!(a > 0.0f)) { ((uint8_t*)dst)[i] = sign; continue; }
                if (a > 448.0f) a = 448.0f;
                if (a >= 0x1p-6f) {
                    uint32_t u;
                    std::memcpy(&u, &a, 4);
                    int e = (int)((u >> 23) & 0xFFu) - 127;
                    uint32_t mm = (u & 0x7FFFFFu) >> 20;
                    const uint32_t rem = u & 0xFFFFFu, half = 1u << 19;
                    if (rem > half || (rem == half && (mm & 1u))) {
                        if (++mm == 8u) { mm = 0; ++e; }
                    }
                    if (e > 8) { e = 8; mm = 7; }
                    ((uint8_t*)dst)[i] = (uint8_t)(sign | ((uint32_t)(e + 7) << 3) | mm);
                } else {
                    const float scaled = a * 512.0f;
                    uint32_t m = (uint32_t)(scaled + 0.5f);
                    if ((float)m - scaled == 0.5f && (m & 1u)) --m;
                    ((uint8_t*)dst)[i] = m > 7u ? (uint8_t)(sign | (1u << 3)) : (uint8_t)(sign | m);
                }
            }
            break;
        case RAD_F8E5M2:
            for (int64_t i = 0; i < n; ++i) {
                uint32_t x;
                std::memcpy(&x, &src[i], 4);
                const uint32_t sign = (x >> 24) & 0x80u;
                int32_t e = (int32_t)((x >> 23) & 0xFF) - 127 + 15;
                const uint32_t m = x & 0x7FFFFF;
                uint8_t h;
                if (e >= 0x1F)      h = (uint8_t)(sign | 0x7Cu);
                else if (e <= 0)    h = (uint8_t)sign;
                else                h = (uint8_t)(sign | ((uint32_t)e << 2) | (m >> 21));
                ((uint8_t*)dst)[i] = h;
            }
            break;
        /* Unit normals scaled by 32 to spread over the int8 range. */
        case RAD_I8:
            for (int64_t i = 0; i < n; ++i) {
                float v = src[i] * 32.0f;
                v = v < -127.f ? -127.f : (v > 127.f ? 127.f : v);
                ((int8_t*)dst)[i] = (int8_t)std::lrintf(v);
            }
            break;
        case RAD_U8:
            for (int64_t i = 0; i < n; ++i) {
                float v = src[i];
                v = v < 0.f ? 0.f : (v > 255.f ? 255.f : v);
                ((uint8_t*)dst)[i] = (uint8_t)std::lrintf(v);
            }
            break;
        case RAD_I32:
            for (int64_t i = 0; i < n; ++i) {
                const double v = !std::isnan(src[i]) ? (double)src[i] : 0.0;
                const double c = v < -2147483648.0 ? -2147483648.0
                               : (v > 2147483647.0 ? 2147483647.0 : v);
                ((int32_t*)dst)[i] = (int32_t)std::llrint(c);
            }
            break;
        /* Integer types must be handled here, since `default` zeroes silently; e.g. ngram_ids
         * refuses `vocab_size <= 0`, so zeroed sizes would skip it at every geometry. Keep this
         * set in step with rad_widen.
         *
         * Values past 2^24 do not round-trip through float; shapes needing a large exact value
         * use idx_const. Clamp before conversion to avoid float-to-integer UB on NaN/Inf. */
        case RAD_I64:
            for (int64_t i = 0; i < n; ++i) {
                const double v = !std::isnan(src[i]) ? (double)src[i] : 0.0;
                const double c = v < -9.223372036854775e18 ? -9.223372036854775e18
                               : (v > 9.223372036854774e18 ? 9.223372036854774e18 : v);
                ((int64_t*)dst)[i] = (int64_t)std::llrint(c);
            }
            break;
        case RAD_I16:
            for (int64_t i = 0; i < n; ++i) {
                const double v = !std::isnan(src[i]) ? (double)src[i] : 0.0;
                const double c = v < -32768.0 ? -32768.0 : (v > 32767.0 ? 32767.0 : v);
                ((int16_t*)dst)[i] = (int16_t)std::lrint(c);
            }
            break;
        case RAD_U32:
            for (int64_t i = 0; i < n; ++i) {
                const double v = (!std::isnan(src[i]) && src[i] > 0.f) ? (double)src[i] : 0.0;
                const double c = v > 4294967295.0 ? 4294967295.0 : v;
                ((uint32_t*)dst)[i] = (uint32_t)std::llrint(c);
            }
            break;
        case RAD_BOOL:
            for (int64_t i = 0; i < n; ++i) ((uint8_t*)dst)[i] = src[i] != 0.0f ? 1u : 0u;
            break;
        default:
            std::memset(dst, 0, (size_t)rad_dtype_bytes(dtype, n));
            break;
    }
}

uint64_t rad_case_seed(uint64_t base, std::string_view op, int band, int domain, int operand) {
    uint64_t h = base ^ 0xCBF29CE484222325ull;
    for (char c : op) { h ^= (unsigned char)c; h *= 0x100000001B3ull; }
    h ^= (uint64_t)band * 0x9E37u;      h *= 0x100000001B3ull;
    h ^= (uint64_t)domain * 0x85EBu;    h *= 0x100000001B3ull;
    h ^= (uint64_t)operand * 0xC2B2u;   h *= 0x100000001B3ull;
    return h ? h : 1;
}

/* Standard normals by Box-Muller: transformer activations are roughly Gaussian, and the tails
 * (outliers that break a per-row scale) matter, which a uniform fill lacks.
 *
 * This is the replay's hot loop (an fp8 GEMM weight at N=34816 K=5120 is 178M elements), so it is
 * threaded. One splitmix chain cannot be split, so the stream is cut into fixed blocks, each seeded
 * from (seed, block index). Values are then independent of thread count, which the contract
 * requires: fixtures recorded on one machine are replayed on another. */
const int64_t RAD_FILL_BLOCK = 1 << 16;

static void fill_block(float* p, int64_t n, uint64_t seed, float sigma) {
    uint64_t s = seed;
    for (int64_t i = 0; i < n; i += 2) {
        const double u1 = ((double)(rad_splitmix(s) >> 11) + 1.0) * (1.0 / 9007199254740992.0);
        const double u2 = ((double)(rad_splitmix(s) >> 11)) * (1.0 / 9007199254740992.0);
        const double r = std::sqrt(-2.0 * std::log(u1)), t = 6.283185307179586 * u2;
        p[i] = (float)((double)sigma * r * std::cos(t));
        if (i + 1 < n) p[i + 1] = (float)((double)sigma * r * std::sin(t));
    }
}

static uint64_t block_seed(uint64_t seed, int64_t b) {
    uint64_t s = seed ^ (0x9E3779B97F4A7C15ull * (uint64_t)(b + 1));
    return rad_splitmix(s);
}

/* One block of that stream, for callers drawing a large operand block by block to bound the float
 * intermediate. Same seed and block index give the same bytes. */
void rad_fill_normal_block(float* p, int64_t n, uint64_t seed, int64_t block, float sigma) {
    fill_block(p, n, block_seed(seed, block), sigma);
}

void rad_fill_normal(float* p, int64_t n, uint64_t seed, float sigma) {
    if (n <= 0) return;
    rad_for_blocks((n + RAD_FILL_BLOCK - 1) / RAD_FILL_BLOCK, [&](int64_t b) {
        const int64_t lo = b * RAD_FILL_BLOCK;
        fill_block(p + lo, std::min<int64_t>(RAD_FILL_BLOCK, n - lo), block_seed(seed, b), sigma);
    });
}

namespace {

thread_local bool g_in_block_worker = false;

struct BlockWorkerScope {
    bool prev;
    BlockWorkerScope() : prev(g_in_block_worker) { g_in_block_worker = true; }
    ~BlockWorkerScope() { g_in_block_worker = prev; }
};

/* Persistent worker pool for rad_for_blocks: avoids spawning and joining OS threads on every
 * draw, hash, reduce and sketch block loop during fixture replay. */
class BlockPool {
public:
    BlockPool() {
        const unsigned hw = std::thread::hardware_concurrency();
        cap_ = (int)std::min(31u, hw > 1 ? hw - 1 : 0u);
    }

    void run(int64_t nb, const std::function<void(int64_t)>& fn) {
        if (nb <= 1 || cap_ <= 0 || g_in_block_worker) {
            for (int64_t b = 0; b < nb; ++b) fn(b);
            return;
        }
        std::unique_lock<std::mutex> run_lk(run_mu_);
        const int want = (int)std::min<int64_t>(nb - 1, cap_);
        start(want);
        const int active = std::min(want, started_);
        if (active <= 0) {
            run_lk.unlock();
            for (int64_t b = 0; b < nb; ++b) fn(b);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            fn_ = &fn;
            nb_ = nb;
            next_.store(0, std::memory_order_relaxed);
            err_ = nullptr;
            wake_left_ = active;
            busy_ = active;
            ++gen_;
        }
        if (active >= started_) {
            cv_.notify_all();
        } else {
            for (int i = 0; i < active; ++i) cv_.notify_one();
        }
        try {
            BlockWorkerScope scope;
            for (int64_t b; (b = next_.fetch_add(1, std::memory_order_relaxed)) < nb;) fn(b);
        } catch (...) {
            std::lock_guard<std::mutex> lk(mu_);
            if (!err_) err_ = std::current_exception();
        }
        std::unique_lock<std::mutex> lk(mu_);
        done_cv_.wait(lk, [&] { return busy_ == 0; });
        std::exception_ptr ex = err_;
        fn_ = nullptr;
        lk.unlock();
        if (ex) std::rethrow_exception(ex);
    }

private:
    void start(int want) {
        while (started_ < want) {
            try {
                std::thread([this]() { worker(); }).detach();
                ++started_;
            } catch (...) {
                cap_ = started_;
                return;
            }
        }
    }

    void worker() {
        BlockWorkerScope scope;
        uint64_t seen = 0;
        for (;;) {
            const std::function<void(int64_t)>* fn = nullptr;
            int64_t nb = 0;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return gen_ != seen && wake_left_ > 0; });
                seen = gen_;
                --wake_left_;
                fn = fn_;
                nb = nb_;
            }
            std::exception_ptr ex;
            try {
                for (int64_t b; (b = next_.fetch_add(1, std::memory_order_relaxed)) < nb;) (*fn)(b);
            } catch (...) {
                ex = std::current_exception();
            }
            std::lock_guard<std::mutex> lk(mu_);
            if (ex && !err_) err_ = ex;
            if (--busy_ == 0) done_cv_.notify_one();
        }
    }

    int cap_ = 0;
    int started_ = 0;
    std::mutex run_mu_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable done_cv_;
    uint64_t gen_ = 0;
    int wake_left_ = 0;
    int busy_ = 0;
    const std::function<void(int64_t)>* fn_ = nullptr;
    int64_t nb_ = 0;
    std::atomic<int64_t> next_{0};
    std::exception_ptr err_;
};

BlockPool& block_pool() {
    static BlockPool* p = new BlockPool();
    return *p;
}

}  /* namespace */

void rad_for_blocks(int64_t nb, const std::function<void(int64_t)>& fn) {
    block_pool().run(nb, fn);
}

}  /* namespace rad */
