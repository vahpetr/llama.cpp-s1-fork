#include "gen_chain.h"
#include "gen_common.h"
/* Exact recurrent baseline for GLM KDA, including speculative candidate snapshots.
 * One wave owns four value rows and keeps each row's 128-wide state in four registers per lane.
 * Prefill uses the same recurrence and commits only its final state. */
#include <hip/hip_runtime.h>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace {
struct KdaMeta {
    int row[5], head[5];
    long os0, os1, ss0, ss1, ss2;
    long is0, is1, cs0, as0, hs0;
    int tokens, slots, width, verify, anchor;
    float lower, eps, scale;
};
struct KdaJob : KdaMeta {
    const uint16_t* input[5];
    const float *alog, *bias;
    void* state;
    uint16_t* out;
    const int *idx, *cu, *accepted, *init;
};

/* SDT is the state cache's element type (0 = f32, 1 = f16); arithmetic stays f32 either way. */
template <int SDT>
__device__ __forceinline__ float kda_get(const void* p, long i) {
    if constexpr (SDT) return (float)((const _Float16*)p)[i];
    return ((const float*)p)[i];
}
template <int SDT>
__device__ __forceinline__ void kda_set(void* p, long i, float v) {
    if constexpr (SDT) ((_Float16*)p)[i] = (_Float16)v;
    else ((float*)p)[i] = v;
}
/* gfx1151/gfx11: two adjacent 16-bit stores in one thread are merged into a dword that gfx11
 * cannot encode. Pack the four contiguous factor values of a value row into one 64-bit store. */
template <int SDT>
__device__ __forceinline__ void kda_set_run4(void* p, long base, const float* v) {
    if constexpr (SDT) {
        typedef float    f4 __attribute__((ext_vector_type(4)));
        typedef _Float16 h4 __attribute__((ext_vector_type(4)));
        f4 f;
#pragma unroll
        for (int r = 0; r < 4; ++r) f[r] = v[r];
        *(h4*)((_Float16*)p + base) = __builtin_convertvector(f, h4);
    } else {
#pragma unroll
        for (int r = 0; r < 4; ++r) ((float*)p)[base + r] = v[r];
    }
}

__device__ long factor_offset(long base, int logical, long pitch) {
    return base + (logical / 128) * pitch + (logical % 128);
}
/* Separate dispatch: all old factor reads finish before the next window overwrites them. */
template <int SDT>
__device__ __forceinline__ void kda_replay_body(void* state, const int* idx, const int* cu,
                                                const int* accepted, const int* init, KdaMeta m) {
    const int lane = threadIdx.x & 31, e = blockIdx.x * 4 + (threadIdx.x >> 5), head = blockIdx.y,
              seq = blockIdx.z;
    /* A sequence without tokens this step leaves its slots as they are. */
    if (cu[(long)seq * m.cs0] == cu[(long)(seq + 1) * m.cs0]) return;
    const int anchor = idx[(long)seq * m.is0],
              scratch = idx[(long)seq * m.is0 + (m.width / 2) * m.is1];
    if (anchor < 0 || anchor >= m.slots || scratch < 0 || scratch >= m.slots || anchor == scratch)
        return;
    const long fb = (long)scratch * m.ss0 + (long)head * m.ss1;
    const long sb = (long)anchor * m.ss0 + (long)head * m.ss1 + (long)e * m.ss2;
    if (init && !init[(long)seq * m.hs0]) {
#pragma unroll
        for (int d = 0; d < 4; ++d) kda_set<SDT>(state, sb + lane + d * 32, 0);
        return;
    }
    const float count = kda_get<SDT>(state, fb);
    const int na = accepted ? accepted[(long)seq * m.as0] : 1;
    if (!(count >= 0 && count <= 32) || count != floorf(count) || na < 1 || na > 32 ||
        (count > 0 && na > count))
        return;
    float s[4];
#pragma unroll
    for (int d = 0; d < 4; ++d) s[d] = kda_get<SDT>(state, sb + lane + d * 32);
    for (int t = 0; t < (count > 0 ? na : 0); ++t) {
        const int f = 1 + t * 385;
        float k[4], prediction = 0;
#pragma unroll
        for (int d = 0; d < 4; ++d) {
            const int c = lane + d * 32;
            k[d] = kda_get<SDT>(state, factor_offset(fb, f + c, m.ss2));
            s[d] *= kda_get<SDT>(state, factor_offset(fb, f + 256 + c, m.ss2));
            prediction += s[d] * k[d];
        }
        const float delta =
            kda_get<SDT>(state, factor_offset(fb, f + 384, m.ss2)) *
            (kda_get<SDT>(state, factor_offset(fb, f + 128 + e, m.ss2)) -
             gen_wave_sum32(prediction));
#pragma unroll
        for (int d = 0; d < 4; ++d) s[d] += delta * k[d];
    }
#pragma unroll
    for (int d = 0; d < 4; ++d) kda_set<SDT>(state, sb + lane + d * 32, s[d]);
}

template <int SDT, class CH = GenUnchained>
__global__ __launch_bounds__(128) void kda_replay_kernel(void* state, const int* idx,
                                                         const int* cu, const int* accepted,
                                                         const int* init, KdaMeta m) {
    if constexpr (CH::on) gen_chain_wait();
    kda_replay_body<SDT>(state, idx, cu, accepted, init, m);
    if constexpr (CH::on) gen_chain_done();
}
/* R value rows a wave: the loads, norms and decay exponentials, which do not depend on the state,
 * are formed once for R rows, and the rows' reductions interleave. The next token's operands are
 * loaded while this one is reduced. */
template <int R, int SDT>
__device__ __forceinline__ void kda_rows_body(const uint16_t* q, const uint16_t* k,
                                              const uint16_t* v, const uint16_t* g,
                                              const uint16_t* beta, const float* alog,
                                              const float* bias, void* state_ptr, uint16_t* out,
                                              const int* idx, const int* cu,
                                              const int* accepted_ptr, const int* init,
                                              KdaMeta meta) {
    static_assert(32 % R == 0, "the 128 value rows split evenly over the waves");
    KdaJob j{};
    static_cast<KdaMeta&>(j) = meta;
    j.input[0] = q;
    j.input[1] = k;
    j.input[2] = v;
    j.input[3] = g;
    j.input[4] = beta;
    j.alog = alog;
    j.bias = bias;
    j.state = state_ptr;
    j.out = out;
    j.idx = idx;
    j.cu = cu;
    j.accepted = accepted_ptr;
    j.init = init;
    const int lane = threadIdx.x & 31, e0 = (blockIdx.x * 4 + (threadIdx.x >> 5)) * R;
    const int head = blockIdx.y, seq = blockIdx.z;
    const int begin = j.cu[(long)seq * j.cs0], end = j.cu[(long)(seq + 1) * j.cs0];
    const int accepted = j.accepted ? j.accepted[(long)seq * j.as0] : 1;
    if (begin < 0 || end <= begin || end > j.tokens || accepted < 1 ||
        accepted > (j.anchor ? 32 : j.width) ||
        (j.verify && end - begin > (j.anchor ? 32 : j.width)))
        return;
    const int read = j.idx[(long)seq * j.is0 + (j.verify && !j.anchor ? accepted - 1 : 0) * j.is1];
    if (read >= j.slots) return;
    uint16_t* const out_row = j.out + (long)head * j.os1 + e0;
    if (read < 0) {
        if (lane < R)
            for (int t = begin; t < end; ++t) out_row[(long)t * j.os0 + lane] = 0;
        return;
    }
    const bool initialized = !j.init || j.init[(long)seq * j.hs0] != 0;
    const int scratch = j.anchor ? j.idx[(long)seq * j.is0 + (j.width / 2) * j.is1] : 0;
    if (j.anchor && (scratch < 0 || scratch >= j.slots || scratch == read)) return;
    const long fb = (long)scratch * j.ss0 + (long)head * j.ss1;
    const long initial = (long)read * j.ss0 + (long)head * j.ss1 + (long)e0 * j.ss2;
    float state[R][4];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int d = 0; d < 4; ++d)
            state[r][d] = initialized
                              ? kda_get<SDT>(j.state, initial + r * j.ss2 + lane + 32 * d)
                              : 0;
    const float gain = expf(j.alog[head]);
    float shift[4];
#pragma unroll
    for (int d = 0; d < 4; ++d) shift[d] = j.bias[head * 128 + lane + 32 * d];
    const uint16_t* const qb = j.input[0] + (long)head * j.head[0] + lane;
    const uint16_t* const kb = j.input[1] + (long)head * j.head[1] + lane;
    const uint16_t* const vb = j.input[2] + (long)head * j.head[2] + e0;
    const uint16_t* const gb = j.input[3] + (long)head * j.head[3] + lane;
    const uint16_t* const bb = j.input[4] + (long)head * j.head[4];
    struct Token {
        uint32_t q[4], k[4], g[4], beta, value[R];
    };
    auto fetch = [&](int t, Token& o) {
#pragma unroll
        for (int d = 0; d < 4; ++d) {
            o.q[d] = ldg_u16(qb + (long)t * j.row[0] + 32 * d);
            o.k[d] = ldg_u16(kb + (long)t * j.row[1] + 32 * d);
            o.g[d] = ldg_u16(gb + (long)t * j.row[3] + 32 * d);
        }
        o.beta = ldg_u16(bb + (long)t * j.row[4]);
#pragma unroll
        for (int r = 0; r < R; ++r) o.value[r] = ldg_u16(vb + (long)t * j.row[2] + r);
    };
    Token cur;
    if (begin < end) fetch(begin, cur);
    for (int t = begin; t < end; ++t) {
        Token next;
        /* The last token loads itself again rather than a row past `end`. */
        fetch(t + 1 < end ? t + 1 : t, next);
        float qv[4], kv[4], decay[4], sq = 0, sk = 0;
#pragma unroll
        for (int d = 0; d < 4; ++d) {
            qv[d] = bf16w_lo(cur.q[d]);
            kv[d] = bf16w_lo(cur.k[d]);
            sq += qv[d] * qv[d];
            sk += kv[d] * kv[d];
            const float raw = bf16w_lo(cur.g[d]);
            decay[d] = expf(j.lower / (1.0f + expf(-gain * (raw + shift[d]))));
        }
        const float qi = j.scale * rsqrtf(gen_wave_sum32(sq) + j.eps),
                    ki = rsqrtf(gen_wave_sum32(sk) + j.eps);
        const float b = 1.0f / (1.0f + expf(-bf16w_lo(cur.beta)));
        float predicted[R];
#pragma unroll
        for (int r = 0; r < R; ++r) predicted[r] = 0;
#pragma unroll
        for (int d = 0; d < 4; ++d) {
            qv[d] *= qi;
            kv[d] *= ki;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                state[r][d] *= decay[d];
                predicted[r] += state[r][d] * kv[d];
            }
        }
        float value[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            predicted[r] = gen_wave_sum32(predicted[r]);
            value[r] = bf16w_lo(cur.value[r]);
        }
        if (j.anchor && j.verify) {
            const int f = 1 + (t - begin) * 385;
            if (e0 == 0) {
#pragma unroll
                for (int d = 0; d < 4; ++d) {
                    const int c = lane + 32 * d;
                    kda_set<SDT>(j.state, factor_offset(fb, f + c, j.ss2), kv[d]);
                    kda_set<SDT>(j.state, factor_offset(fb, f + 256 + c, j.ss2), decay[d]);
                }
                if (!lane) kda_set<SDT>(j.state, factor_offset(fb, f + 384, j.ss2), b);
            }
            if (!lane) {
                static_assert(R == 4, "the packed factor store is the four-row wave's");
                const int vb0 = f + 128 + e0;
                const long vbase = factor_offset(fb, vb0, j.ss2);
                if ((vb0 % 128) + R <= 128 && vbase % 4 == 0)
                    kda_set_run4<SDT>(j.state, vbase, value);
                else
#pragma unroll
                    for (int r = 0; r < R; ++r)
                        kda_set<SDT>(j.state, factor_offset(fb, vb0 + r, j.ss2), value[r]);
            }
        }
        float result[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float delta = b * (value[r] - predicted[r]);
            result[r] = 0;
#pragma unroll
            for (int d = 0; d < 4; ++d) {
                state[r][d] += delta * kv[d];
                result[r] += state[r][d] * qv[d];
            }
        }
        float mine = 0;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            result[r] = gen_wave_sum32(result[r]);
            if (lane == r) mine = result[r];
        }
        if (lane < R) out_row[(long)t * j.os0 + lane] = f32_to_bf16(mine);
        if ((!j.anchor && j.verify) || (!j.verify && t + 1 == end)) {
            const int write = j.idx[(long)seq * j.is0 + (j.verify ? t - begin : 0) * j.is1];
            if (write >= 0 && write < j.slots) {
                const long target = (long)write * j.ss0 + (long)head * j.ss1 + (long)e0 * j.ss2;
#pragma unroll
                for (int r = 0; r < R; ++r)
#pragma unroll
                    for (int d = 0; d < 4; ++d)
                        kda_set<SDT>(j.state, target + r * j.ss2 + lane + 32 * d, state[r][d]);
            }
        }
        cur = next;
    }
    if (j.anchor && e0 == 0 && !lane)
        kda_set<SDT>(j.state, fb, j.verify ? (float)(end - begin) : 0.0f);
}

template <int R, int SDT, class CH = GenUnchained>
__global__ __launch_bounds__(128) void kda_rows_kernel(
    const uint16_t* q, const uint16_t* k, const uint16_t* v, const uint16_t* g,
    const uint16_t* beta, const float* alog, const float* bias, void* state_ptr, uint16_t* out,
    const int* idx, const int* cu, const int* accepted_ptr, const int* init, KdaMeta meta) {
    if constexpr (CH::on) gen_chain_wait();
    kda_rows_body<R, SDT>(q, k, v, g, beta, alog, bias, state_ptr, out, idx, cu, accepted_ptr,
                          init, meta);
    if constexpr (CH::on) gen_chain_done();
}

template <class Pitch>
bool headed(const RadTensor& t, long tokens, long heads, long dim, Pitch* row, Pitch* head) {
    if (!t.data || t.dtype != RAD_BF16 || t.shape[0] != tokens || t.stride[0] > INT_MAX ||
        (t.rank == 3 && t.stride[1] > INT_MAX))
        return false;
    if (t.rank == 3 && t.shape[1] == heads && t.shape[2] == dim && t.stride[2] == 1 &&
        t.stride[1] >= dim && t.stride[0] >= heads * t.stride[1]) {
        *row = t.stride[0];
        *head = t.stride[1];
        return true;
    }
    if (t.rank == 2 && t.shape[1] == heads * dim && t.stride[1] == 1 &&
        t.stride[0] >= heads * dim) {
        *row = t.stride[0];
        *head = dim;
        return true;
    }
    return false;
}
bool vector(const RadTensor& t, uint32_t dt, long n) {
    return t.data && t.dtype == dt && t.rank == 1 && t.shape[0] >= n && t.stride[0] == 1;
}
int body(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 13) return RAD_E_INVAL;
    const long H = gen_geti_or(a, "heads", 0);
    if (H < 1 || H > 65535 || gen_geti_or(a, "head_k", 0) != 128 ||
        gen_geti_or(a, "head_v", 0) != 128)
        return RAD_E_SHAPE;
    KdaJob j{};
    const auto &state = a->t[7], &idx = a->t[8], &cu = a->t[9];
    const long tokens = a->t[0].shape[0];
    if (tokens < 1 || tokens > INT_MAX || state.rank != 4 ||
        (state.dtype != RAD_F32 && state.dtype != RAD_F16) || !state.data ||
        state.shape[0] < 1 || state.shape[0] > INT_MAX || state.shape[1] != H ||
        state.shape[2] != 128 || state.shape[3] != 128 || state.stride[3] != 1 ||
        state.stride[2] < 128 || state.stride[1] < 128 * state.stride[2] ||
        state.stride[0] < H * state.stride[1] || cu.rank != 1 || cu.dtype != RAD_I32 || !cu.data ||
        cu.shape[0] < 2 || cu.shape[0] > 65536 || cu.stride[0] < 1 || idx.rank != 2 ||
        idx.dtype != RAD_I32 || !idx.data || idx.shape[0] < cu.shape[0] - 1 || idx.shape[1] < 1 ||
        idx.shape[1] > INT_MAX || idx.stride[1] < 1 || idx.stride[0] < idx.shape[1] * idx.stride[1])
        return RAD_E_SHAPE;
    for (int i = 0; i < 5; ++i) {
        if (!headed(a->t[i], tokens, H, i == 4 ? 1 : 128, &j.row[i], &j.head[i]))
            return RAD_E_SHAPE;
        j.input[i] = (const uint16_t*)a->t[i].data;
    }
    if (!headed(a->t[12], tokens, H, 128, &j.os0, &j.os1) || !vector(a->t[5], RAD_F32, H) ||
        !vector(a->t[6], RAD_F32, H * 128))
        return RAD_E_SHAPE;
    const RadTensor *accepted = rad_arg_in(a, 10), *init = rad_arg_in(a, 11);
    if ((accepted && !vector(*accepted, RAD_I32, cu.shape[0] - 1)) ||
        (init && !vector(*init, RAD_I32, cu.shape[0] - 1)))
        return RAD_E_SHAPE;
    const char* mode = gen_gets(a, "mode");
    if (!mode || (std::strcmp(mode, "verify") && std::strcmp(mode, "prefill"))) return RAD_E_INVAL;
    j.verify = !std::strcmp(mode, "verify");
    const char* form = gen_gets(a, "state_form");
    j.anchor = form && !std::strcmp(form, "anchor");
    if (form && !j.anchor && std::strcmp(form, "per_candidate")) return RAD_E_INVAL;
    if (j.anchor && idx.shape[1] < 2) return RAD_E_SHAPE;
    j.lower = (float)gen_getf(a, "lower_bound", 0);
    j.eps = (float)gen_getf(a, "l2_eps", 0);
    j.scale = (float)gen_getf(a, "scale", 1);
    if (!std::isfinite(j.lower) || j.lower >= 0 || !std::isfinite(j.eps) || j.eps <= 0 ||
        !std::isfinite(j.scale))
        return RAD_E_SHAPE;
    j.tokens = (int)tokens;
    j.slots = (int)state.shape[0];
    j.width = (int)idx.shape[1];
    j.alog = (const float*)a->t[5].data;
    j.bias = (const float*)a->t[6].data;
    j.state = state.data;
    j.out = (uint16_t*)a->t[12].data;
    j.ss0 = state.stride[0];
    j.ss1 = state.stride[1];
    j.ss2 = state.stride[2];
    j.idx = (const int*)idx.data;
    j.is0 = idx.stride[0];
    j.is1 = idx.stride[1];
    j.cu = (const int*)cu.data;
    j.cs0 = cu.stride[0];
    if (accepted) {
        j.accepted = (const int*)accepted->data;
        j.as0 = accepted->stride[0];
    }
    if (init) {
        j.init = (const int*)init->data;
        j.hs0 = init->stride[0];
    }
    const unsigned seqs = (unsigned)(cu.shape[0] - 1);
    const bool fp16 = state.dtype == RAD_F16;
    const bool chain = gen_geti_or(a, "chain", 0) != 0 && tokens <= 64;
    auto emit = [&](auto sdt) {
        constexpr int SDT = decltype(sdt)::value;
        if (j.anchor && j.verify) {
            auto* rkern = chain ? kda_replay_kernel<SDT, r4dchain>
                                : kda_replay_kernel<SDT, GenUnchained>;
            const int rc =
                GEN_EMIT(stream, rkern, dim3(32, (unsigned)H, seqs), dim3(128),
                         0, j.state, j.idx, j.cu, j.accepted, j.init, static_cast<KdaMeta>(j));
            if (rc != RAD_OK) return rc;
        }
        constexpr int kRows = 4;
        auto* kkern = chain ? kda_rows_kernel<kRows, SDT, r4dchain>
                            : kda_rows_kernel<kRows, SDT, GenUnchained>;
        return GEN_EMIT(stream, kkern,
                        dim3(32 / kRows, (unsigned)H, seqs), dim3(128), 0, j.input[0], j.input[1],
                        j.input[2], j.input[3], j.input[4], j.alog, j.bias, j.state, j.out, j.idx,
                        j.cu, j.accepted, j.init, static_cast<KdaMeta>(j));
    };
    return fp16 ? emit(std::integral_constant<int, 1>{}) : emit(std::integral_constant<int, 0>{});
}
}
extern "C" int gen_rad_kda_update(const RadArgs* a, RadStream stream) { return body(a, stream); }
