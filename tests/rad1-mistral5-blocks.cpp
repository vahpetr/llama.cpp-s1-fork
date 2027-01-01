// [TAG_RAD1_BLOCKS] SPDX-License-Identifier: Apache-2.0
// Adapted from Radiance 9de96b5faed138c869a36611e8f269d229454c4c,
// Copyright 2026 Deadcode and the radiance contributors.
// arch/mistrallarge5/{mistrallarge5.cpp,rad_block_*.h}, abi/rad_plugin.h,
// libavx/avx_support.cpp, libref/ref_{common,gemm}.h and ref_{wres,elementwise,gdp,sdsa,ernie_dsa,
// glm,moe,quant,gemm}.cpp. Changes: one causal token at a time, independent
// GGML CPU graphs, bounded RAD1 plane reads and a fixed Nano (TP1) geometry.

#include "rad1-mistral5-blocks.h"
#include "rad1-graph.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>

#if defined(__x86_64__) && !defined(_MSC_VER) && (defined(__clang__) || __GNUC__ >= 9)
#include <immintrin.h>
#define M5_BLOCK_VNNI
#endif

#ifdef RAD1_M5_BLOCK_REFERENCE
#include "rad1-mistral5-block-oracle.h"
#endif

namespace rad1_m5 {
namespace {

using row = std::vector<float>;
using bytes = std::vector<uint8_t>;
using std::string;
constexpr size_t width = 3072;
constexpr size_t streams = 3;
constexpr size_t wide = width*streams;
constexpr size_t channels = 16896;
constexpr size_t experts = 512;
constexpr size_t top = 10;
constexpr size_t top_tokens = 2048;
constexpr char pattern[] = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

void require(bool ok, const string & what) {
    if (!ok) {
        throw std::runtime_error("Mistral 5 Nano: " + what);
    }
}

float from_bits(uint32_t u) {
    float x;
    std::memcpy(&x, &u, 4);
    return x;
}

uint32_t bits(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return u;
}

float bf(float x) {
    const uint32_t b = bits(x);
    return from_bits(((b & 0x7fffffffu) > 0x7f800000u ?
        b | 0x00400000u : b + 0x7fffu + ((b >> 16) & 1u)) & 0xffff0000u);
}

float bf_at(const uint8_t * data, size_t i) {
    return from_bits(uint32_t(data[2*i]) << 16 | uint32_t(data[2*i+1]) << 24);
}

void finite(const row & v) {
    require(std::all_of(v.begin(), v.end(), [](float x) { return std::isfinite(x); }), "non-finite row");
}

float sigmoid(float x) {
    return 1.0f/(1.0f + float(std::exp(-double(x))));
}

float softplus(float x) {
    if (x > 20.0f) {
        return x;
    }
    const float e = float(std::exp(-std::abs(double(x))));
    return std::max(x, 0.0f) + float(std::log1p(double(e)));
}

float dot(const float * x, const float * y, size_t n) {
    float v = 0;
    for (size_t j = 0; j < n; ++j) {
        v += x[j]*y[j];
    }
    return v;
}

row norm(row x, const row & gain, const row & bias = {}) {
#ifdef RAD1_M5_BLOCK_REFERENCE
    const auto before = x;
#endif
    const size_t n = x.size();
    require(gain.size() == n && (bias.empty() || bias.size() == n), "norm shape");
    const float mean = bias.empty() ? 0 : std::accumulate(x.begin(), x.end(), 0.0f)/float(n);
    float ss = 0;
    for (float & v : x) {
        v -= mean;
        ss += v*v;
    }
    const float inv = 1.0f/std::sqrt(ss/float(n) + (bias.empty() ? 1e-5f : 1e-6f));
    for (size_t i = 0; i < n; ++i) {
        const float z = x[i]*inv*gain[i];
        x[i] = bf(bias.empty() ? z : z+bias[i]);
    }
#ifdef RAD1_M5_BLOCK_REFERENCE
    oracle::norm(before,gain,bias,x);
#endif
    return x;
}

row wide_read(const row & s, const row & r) {
    row x(width);
    for (size_t k = 0; k < streams; ++k) {
        const float gain = bf(sigmoid(r[k]));
        for (size_t j = 0; j < width; ++j) {
            x[j] += s[k*width+j]*gain;
        }
    }
    for (float & v : x) {
        v = bf(v);
    }
#ifdef RAD1_M5_BLOCK_REFERENCE
    oracle::read(s, r, x);
#endif
    return x;
}

void wide_write(row & s, const row & x, const row & w, const row & r) {
#ifdef RAD1_M5_BLOCK_REFERENCE
    const auto old = s;
#endif
    for (size_t k = 0; k < streams; ++k) {
        const float gain = bf(2.0f*sigmoid(w[k]));
        const float keep = bf(1.0f-0.1f*sigmoid(-r[k]));
        for (size_t j = 0; j < width; ++j) {
            float & v = s[k*width+j];
            v = bf(bf(v*keep)+gain*x[j]);
        }
    }
#ifdef RAD1_M5_BLOCK_REFERENCE
    oracle::write(old, x, w, r, s);
#endif
}

void relu2(row & x, bool routed) {
#ifdef RAD1_M5_BLOCK_REFERENCE
    const auto before = x;
#endif
    for (float & v : x) {
        const float a = 16.0f*std::tanh(v/16.0f);
        const float t = std::max(routed ? bf(a) : a, 0.0f);
        v = bf(t*t);
    }
#ifdef RAD1_M5_BLOCK_REFERENCE
    oracle::activation(before,routed,x);
#endif
}

// One scale per 128 columns. The stored scale embeds the 1/128 factor.
struct fwht_input {
    std::vector<int8_t> q;
    row scales;
    std::vector<int> correction;
    explicit fwht_input(const row & x) : q(x.size()), scales(x.size()/128), correction(x.size()/128) {
        for (size_t b = 0; b < scales.size(); ++b) {
            float v[128];
            std::copy_n(x.data()+128*b, 128, v);
            for (size_t h = 1; h < 128; h *= 2) {
                for (size_t i = 0; i < 128; i += 2*h) {
                    for (size_t j = i; j < i+h; ++j) {
                        const float a = v[j], c = v[j+h];
                        v[j] = a+c;
                        v[j+h] = a-c;
                    }
                }
            }
            float peak = 0;
            for (float f : v) {
                if (!std::isfinite(f)) {
                    throw std::domain_error("non-finite FWHT value");
                }
                peak = std::max(peak, std::abs(f));
            }
            scales[b] = peak > 0 ? peak*(1.0f/127.0f) : 1.0f;
            float inv = 1.0f/scales[b];
            if (!std::isfinite(inv)) {
                inv = 0;
                scales[b] = 1;
            }
            for (size_t j = 0; j < 128; ++j) {
                const float value = std::clamp(v[j]*inv, -127.0f, 127.0f);
                const auto code = int8_t(std::nearbyint(value));
                q[b*128+j] = code;
                correction[b] -= 128*int(code);
            }
        }
    }
};

float i8_row(const fwht_input & a, const uint8_t * w, const uint8_t * sw) {
    float sum = 0;
    for (size_t b = 0; b < a.scales.size(); ++b) {
        int sub = 0;
        for (size_t j = b*128; j < b*128+128; ++j) {
            sub += int(a.q[j])*(int(w[j]^128)-128);
        }
        sum += (float(sub)*a.scales[b])*bf_at(sw, b);
    }
    return bf(sum);
}

#ifdef M5_BLOCK_VNNI
// Unlike the reusable packed projection, read each raw RAD1 row just once.
__attribute__((target("avx512f,avx512vnni")))
float i8_vnni(const fwht_input & a, const uint8_t * w, const uint8_t * sw) {
    float sum = 0;
    const auto bias = _mm512_set1_epi32(int32_t(0x80808080u));
    for (size_t b = 0; b < a.scales.size(); ++b) {
        auto z = _mm512_setzero_si512();
        for (size_t j = b*128; j < b*128+128; j += 64) {
            const auto v = _mm512_xor_si512(_mm512_loadu_si512(w+j), bias);
            z = _mm512_dpbusd_epi32(z, v, _mm512_loadu_si512(a.q.data()+j));
        }
        const int sub = _mm512_reduce_add_epi32(z) + a.correction[b];
        sum += (float(sub)*a.scales[b])*bf_at(sw, b);
    }
    return bf(sum);
}
#endif

row had_linear(const row & x, const bytes & w, const bytes & sw, size_t n) {
    const fwht_input a(x);
    auto kernel = i8_row;
#ifdef M5_BLOCK_VNNI
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512vnni")) {
        kernel = i8_vnni;
    }
#endif
    row y(n);
    for (size_t i = 0; i < n; ++i) {
        y[i] = kernel(a, w.data()+i*x.size(), sw.data()+i*a.scales.size()*2);
    }
#ifdef RAD1_M5_BLOCK_REFERENCE
    oracle::linear(x, w, sw, y, false);
#endif
    return y;
}

// E4M3FN bytes. Round to nearest even including the subnormal range.
uint8_t e4(float x) {
    const uint32_t b = bits(x);
    const int sign = int(b >> 24) & 128;
    const uint32_t a = b & 0x7fffffffu;
    if (a >= 0x43e00000u) {
        return uint8_t(sign | 126);
    }
    const int exp = int(a >> 23)-127;
    if (exp < -10) {
        return uint8_t(sign);
    }
    const int shift = 20 + std::max(0, -6-exp);
    const uint32_t m = (a & 0x7fffffu) | (exp < -6 ? 0x800000u : 0u);
    const uint32_t rounded = (m + ((1u << (shift-1))-1u) + ((m >> shift) & 1u)) >> shift;
    return uint8_t(sign | (std::max(0, exp+7)*8 + int(rounded)));
}

float decode(uint8_t q) {
    const int exp = (q >> 3) & 15;
    const float x = from_bits(uint32_t(exp ? exp+120 : 121) << 23) *
                    (float(q & 7)*0.125f + (exp ? 1.0f : 0.0f));
    return q & 128 ? -x : x;
}

template<size_t group>
struct fp8 {
    std::array<uint8_t, group> q;
    float scale;

    // SDSA's scale uses division and keeps zero. MXFP8 uses a reciprocal
    // multiply, returns 1 for zero and clamps to normal exponent bounds.
    void put(const float * x) {
        float peak = 0;
        for (size_t j = 0; j < group; ++j) {
            peak = std::max(peak, std::abs(x[j]));
        }
        const float raw = group == 32 ? peak*(1.0f/448.0f) : peak/448.0f;
        uint32_t b = (bits(raw)+0x7fffffu) & 0x7f800000u;
        if (group == 32) {
            b = peak > 0 ? std::clamp(b, 0x00800000u, 0x7f000000u) : bits(1.0f);
        }
        scale = from_bits(b);
        const float inv = scale > 0 ? 1.0f/scale : 0.0f;
        for (size_t j = 0; j < group; ++j) {
            q[j] = e4(x[j]*inv);
        }
    }
};

constexpr float mx_table[16] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6, -0.0f, -0.5f, -1, -1.5f, -2, -3, -4, -6};

float mx_scale(uint8_t s) {
    if (s == 255) {
        throw std::runtime_error("invalid E8M0 weight scale");
    }
    return from_bits(s ? uint32_t(s)<<23 : 0x00400000u);
}

bool simd_available() {
#ifdef M5_BLOCK_VNNI
    return __builtin_cpu_supports("avx512f");
#else
    return false;
#endif
}

void mx_rows(const row & a, const row & scale, const bytes & w, const bytes & sw, row & out) {
    const size_t groups = scale.size();
    for (size_t i = 0; i < out.size(); ++i) {
        float sum = 0;
        for (size_t b = 0; b < groups; ++b) {
            const size_t at = i*groups+b;
            const float ws = mx_scale(sw[at]);
            const uint8_t * weight = w.data()+16*at;
            float sub = 0;
            for (size_t j = 0; j < 16; ++j) {
                sub += a[b*32+2*j]*mx_table[weight[j]&15];
                sub += a[b*32+2*j+1]*mx_table[weight[j]>>4];
            }
            sum += (sub*scale[b])*ws;
        }
        out[i] = sum;
    }
}

#ifdef M5_BLOCK_VNNI
// AVX-512 register lookup as in Radiance libavx/avx_support.cpp, fp4_to_f32.
// Here each lane owns a row, preserving the scalar order of all 32 additions.
__attribute__((target("avx512f")))
void mx_rows16(const row & a, const row & scale, const bytes & w, const bytes & sw, row & out) {
    const size_t groups = scale.size();
    const auto stride = _mm512_mullo_epi32(_mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15),
                                           _mm512_set1_epi32(int(groups*16)));
    const auto grid = _mm512_loadu_ps(mx_table);
    for (size_t i = 0; i < out.size(); i += 16) {
        auto sum = _mm512_setzero_ps();
        for (size_t b = 0; b < groups; ++b) {
            const size_t at = i*groups+b;
            alignas(64) float ws[16];
            for (size_t j = 0; j < 16; ++j) {
                ws[j] = mx_scale(sw[at+j*groups]);
            }
            auto sub = _mm512_setzero_ps();
            for (size_t j = 0; j < 32; j += 8) {
                auto codes = _mm512_i32gather_epi32(stride,w.data()+16*at+j/2,1);
                for (size_t k = 0; k < 8; ++k) {
                    const auto v = _mm512_permutexvar_ps(codes,grid);
                    sub = _mm512_add_ps(sub,_mm512_mul_ps(_mm512_set1_ps(a[32*b+j+k]),v));
                    codes = _mm512_srli_epi32(codes,4);
                }
            }
            const auto part = _mm512_mul_ps(sub,_mm512_set1_ps(scale[b]));
            sum = _mm512_add_ps(sum,_mm512_mul_ps(part,_mm512_load_ps(ws)));
        }
        _mm512_storeu_ps(out.data()+i,sum);
    }
}
#endif

row mx_linear(const row & x, const bytes & w, const bytes & sw, size_t n, bool simd = false) {
    const size_t groups = x.size()/32;
    row a(x.size()), scale(groups), out(n);
    for (size_t b = 0; b < groups; ++b) {
        fp8<32> v;
        v.put(x.data()+b*32);
        scale[b] = v.scale;
        for (size_t j = 0; j < 32; ++j) {
            a[b*32+j] = decode(v.q[j]);
        }
    }
    if (simd) {
        require(simd_available() && n%16 == 0, "MXFP4 SIMD requires AVX-512F and full row tiles");
#ifdef M5_BLOCK_VNNI
        mx_rows16(a,scale,w,sw,out);
#endif
    } else {
        mx_rows(a,scale,w,sw,out);
    }
    for (auto & value : out) {
        value = bf(value);
    }
#ifdef RAD1_M5_BLOCK_REFERENCE
    oracle::linear(x, w, sw, out, true);
#endif
    return out;
}

// The four-tap convolution stores pre-activation inputs. Householder steps
// share one decayed state per head and update it in j order before readout.
struct recurrent {
    row conv, state;

    row step(const row & in, const row & ab, const row & kernel, const row & alog,
             const row & bias, const row & gain) {
        if (state.empty()) {
            state.resize(24*64*128);
            conv.resize(channels*3);
        }
#ifdef RAD1_M5_BLOCK_REFERENCE
        auto before = *this;
#endif
        row qkv(channels);
        for (size_t j = 0; j < channels; ++j) {
            float * h = conv.data()+3*j;
            const float * w = kernel.data()+4*j;
            const float z = h[0]*w[0]+h[1]*w[1]+h[2]*w[2]+in[j]*w[3];
            qkv[j] = bf(z*sigmoid(z));
            h[0] = h[1];
            h[1] = h[2];
            h[2] = in[j];
        }
        auto normalize = [](float * v, float scale) {
            const float r = scale/std::sqrt(dot(v, v, 128)+1e-6f);
            for (size_t i = 0; i < 128; ++i) {
                v[i] *= r;
            }
        };
        row out(1536);
        for (size_t h = 0; h < 24; ++h) {
            float * S = state.data()+h*64*128;
            const float decay = -float(std::exp(double(alog[h])))*softplus(ab[h]+bias[h]);
            const float alpha = float(std::exp(double(decay)));
            for (size_t i = 0; i < 64*128; ++i) {
                S[i] *= alpha;
            }
            for (size_t j = 0; j < 3; ++j) {
                const size_t p = h*3+j;
                float * key = qkv.data()+3072+p*128;
                const float * v = qkv.data()+12288+p*64;
                normalize(key, 1);
                const float beta = sigmoid(ab[24+p]);
                for (size_t e = 0; e < 64; ++e) {
                    float * r = S+e*128;
                    const float u = beta*(v[e]-dot(r,key,128));
                    for (size_t d = 0; d < 128; ++d) {
                        r[d] += u*key[d];
                    }
                }
            }
            float * q = qkv.data()+128*h;
            normalize(q, float(1.0/std::sqrt(128.0)));
            float * u = out.data()+h*64;
            for (size_t e = 0; e < 64; ++e) {
                const float z = in[channels+64*h+e];
                u[e] = (z*sigmoid(z))*bf(dot(S+e*128,q,128));
            }
            const float inv = 1.0f/std::sqrt(dot(u,u,64)/64.0f+1e-5f);
            for (size_t e = 0; e < 64; ++e) {
                u[e] = bf(u[e]*inv*gain[h*64+e]);
            }
        }
#ifdef RAD1_M5_BLOCK_REFERENCE
        oracle::gdp(in, ab, kernel, alog, bias, gain, before.conv, before.state, conv, state, out);
#endif
        return out;
    }
};

using selection = std::vector<int32_t>;

selection slots(row scores) {
    finite(scores);
    selection out;
    const size_t n = scores.size();
    if (n <= top_tokens) {
        out.resize(n);
        std::iota(out.begin(), out.end(), 0);
#ifdef RAD1_M5_BLOCK_REFERENCE
        oracle::selected(scores,out);
#endif
        return out;
    }
    // Preserve libref's scan order above the threshold, then fill ties by
    // earliest causal position. Sorting all picked slots changes FP32 sums.
    row keys = scores;
    std::nth_element(keys.begin(), keys.begin()+top_tokens-1, keys.end(), std::greater<float>());
    const float limit = keys[top_tokens-1];
    for (size_t i = 0; i < n; ++i) {
        if (scores[i] > limit) {
            out.push_back(int32_t(i));
        }
    }
    for (size_t i = 0; i < n && out.size() < top_tokens; ++i) {
        if (scores[i] == limit) {
            out.push_back(int32_t(i));
        }
    }
#ifdef RAD1_M5_BLOCK_REFERENCE
    oracle::selected(scores,out);
#endif
    return out;
}

struct sparse {
    // Core row is serialized with the four float scales following all
    // 512 codes, exactly like the pinned fp8_ds path.
    struct kv {
        uint8_t q[512];
        float s[4];
    };
    static_assert(sizeof(kv) == 528 && sizeof(fp8<128>) == 132);
    std::vector<kv> cache;
    std::vector<fp8<128>> index;
#ifdef RAD1_M5_GPU
    row latest_scores;
#endif

    row step(const row & qkv, const row & iq, const row & ik, const float * gate) {
        kv item;
        for (size_t g = 0; g < 4; ++g) {
            fp8<128> a;
            a.put(qkv.data()+4096+128*g);
            std::copy(a.q.begin(), a.q.end(), item.q+128*g);
            item.s[g] = a.scale;
        }
        cache.push_back(item);
        index.emplace_back().put(ik.data());

        row scores(index.size());
        for (size_t h = 0; h < 4; ++h) {
            fp8<128> q;
            q.put(iq.data()+h*128);
            for (size_t t = 0; t < index.size(); ++t) {
                float v = 0;
                for (size_t j = 0; j < 128; ++j) {
                    v += decode(q.q[j])*decode(index[t].q[j]);
                }
                scores[t] += std::max(v,0.0f)*q.scale*gate[h];
            }
        }
        for (size_t i = 0; i < scores.size(); ++i) {
            scores[i] *= index[i].scale;
            scores[i] *= 1.0f/std::sqrt(512.0f);
        }
#ifdef RAD1_M5_BLOCK_REFERENCE
        oracle::indexer(iq,ik,gate,index.data(),scores);
#endif
#ifdef RAD1_M5_GPU
        latest_scores = scores;
#endif
        const auto ids = slots(std::move(scores));
        row out(4096);
        row logits(ids.size());
        for (size_t h = 0; h < 16; ++h) {
            for (size_t t = 0; t < ids.size(); ++t) {
                const kv & v = cache[ids[t]];
                float score = 0;
                for (size_t j = 0; j < 256; ++j) {
                    score += qkv[h*256+j]*(decode(v.q[j])*v.s[j/128]);
                }
                logits[t] = score*(1.0f/16.0f);
            }
            const float mx = *std::max_element(logits.begin(), logits.end());
            float den = 0;
            for (size_t t = 0; t < ids.size(); ++t) {
                const float a = float(std::exp(double(logits[t]-mx)));
                den += a;
                const kv & v = cache[ids[t]];
                const float p = bf(a);
                for (size_t j = 0; j < 256; ++j) {
                    out[h*256+j] += p*(decode(v.q[256+j])*v.s[2+j/128]);
                }
            }
            const float inv = 1.0f/den;
            for (size_t j = 0; j < 256; ++j) {
                out[h*256+j] = bf(out[h*256+j]*inv);
            }
        }
#ifdef RAD1_M5_BLOCK_REFERENCE
        oracle::sdsa(qkv, ids, cache.data(), cache.size(), out);
#endif
        return out;
    }
};

struct route {
    std::array<int32_t, top> id;
    std::array<float, top> weight;
};

route select(const row & logits, const row & correction) {
    row score(experts), rank(experts);
    for (size_t j = 0; j < experts; ++j) {
        score[j] = sigmoid(logits[j]);
        rank[j] = score[j]+correction[j];
    }
    finite(rank);
    route out;
    float sum = 0;
    for (size_t j = 0; j < top; ++j) {
        auto at = std::max_element(rank.begin(), rank.end());
        out.id[j] = int32_t(at-rank.begin());
        sum += score[out.id[j]];
        *at = -std::numeric_limits<float>::infinity();
    }
    for (size_t j = 0; j < top; ++j) {
        out.weight[j] = score[out.id[j]]*(3.16f/(sum+1e-20f));
    }
#ifdef RAD1_M5_BLOCK_REFERENCE
    oracle::router(logits, correction, out.id.data(), out.weight.data());
#endif
    return out;
}

// No activation quantization at the untied head. Decode affine I8 * BF16
// into the FP32 product at each column, not once per group.
float logit(const float * x, const uint8_t * w, const uint8_t * scale) {
    float sum = 0;
    for (size_t b = 0; b < width/128; ++b) {
        const float s = bf_at(scale,b);
        for (size_t j = b*128; j < (b+1)*128; ++j) {
            const int code = int(w[j]^128)-128;
            sum += x[j]*(float(code)*s);
        }
    }
    return sum;
}

// Optional fixed 780 MiB resident head. Compact groups of 16 vocabulary
// rows into K-major fragments as each slice first arrives. Both code and
// scale planes stay in the original precision. The K fold stays serial.
struct packed_head {
    static constexpr size_t lanes = 16;
    static constexpr size_t groups = width/128;
    bytes codes;
    std::vector<uint16_t> scales;

    explicit packed_head(size_t n) : codes(n*width), scales(n*groups) {}

    void store(size_t first, const bytes & w, const bytes & sw) {
        const size_t n = w.size()/width;
        require(first%lanes == 0 && n%lanes == 0 && first+n <= codes.size()/width &&
                sw.size() == n*groups*2, "head pack shape");
        for (size_t r = 0; r < n; r += lanes) {
            auto * dst = codes.data()+(first+r)*width;
            auto * sc = scales.data()+(first+r)*groups;
            for (size_t j = 0; j < width; ++j) {
                for (size_t i = 0; i < lanes; ++i) {
                    dst[j*lanes+i] = w[(r+i)*width+j];
                }
            }
            for (size_t b = 0; b < groups; ++b) {
                for (size_t i = 0; i < lanes; ++i) {
                    const size_t at = ((r+i)*groups+b)*2;
                    sc[b*lanes+i] = uint16_t(sw[at]) | uint16_t(sw[at+1])<<8;
                }
            }
        }
    }

#ifdef M5_BLOCK_VNNI
    __attribute__((target("avx512f")))
    void vectorized(const float * x, float * dst) const {
        for (size_t r = 0; r < codes.size()/width; r += lanes) {
            auto sum = _mm512_setzero_ps();
            const uint8_t * p = codes.data()+r*width;
            for (size_t b = 0; b < groups; ++b) {
                const auto * sp = reinterpret_cast<const __m256i *>(scales.data()+r*groups+b*lanes);
                const auto s = _mm512_cvtepu16_epi32(_mm256_loadu_si256(sp));
                const auto scale = _mm512_castsi512_ps(_mm512_slli_epi32(s,16));
                for (size_t j = b*128; j < b*128+128; ++j) {
                    const auto * cp = reinterpret_cast<const __m128i *>(p+j*lanes);
                    const auto c = _mm512_cvtepi8_epi32(_mm_loadu_si128(cp));
                    const auto v = _mm512_mul_ps(_mm512_cvtepi32_ps(c),scale);
                    sum = _mm512_add_ps(sum,_mm512_mul_ps(_mm512_set1_ps(x[j]),v));
                }
            }
            _mm512_storeu_ps(dst+r,sum);
        }
    }
#endif

    void run(const float * x, float * dst) const {
#ifdef M5_BLOCK_VNNI
        if (__builtin_cpu_supports("avx512f")) {
            vectorized(x,dst);
            return;
        }
#endif
        for (size_t r = 0; r < codes.size()/width; r += lanes) {
            std::fill_n(dst+r,lanes,0.0f);
            for (size_t j = 0; j < width; ++j) {
                for (size_t i = 0; i < lanes; ++i) {
                    const auto code = codes[r*width+j*lanes+i];
                    const auto scale = scales[r*groups+j/128*lanes+i];
                    dst[r+i] += x[j]*(float(int(code^128)-128)*from_bits(uint32_t(scale)<<16));
                }
            }
        }
    }
};

struct weights {
    const rad1_reader & file;
    bool cache_head;
    trunk_cache cache;
    bool simd_mxfp4;
    std::unique_ptr<packed_head> packed;
    std::map<string,rad1_matrix> retained;
    uint64_t bytes_read = 0;
    size_t expert_calls = 0;
#ifdef RAD1_M5_GPU
    route latest_route{};
#endif

    // The catalog has already checked bounds and plane sizes. Require the
    // exact model-specific encoding before interpreting any byte.
    enum format { plain, f32, had, mx, head };
    void check(const string & name, format fmt, size_t n, size_t k = 0) const {
        const auto & m = file.info(name);
        const std::vector<uint64_t> shape = k ? std::vector<uint64_t>{n,k} : std::vector<uint64_t>{n};
        const bool block = fmt == had || fmt == mx || fmt == head;
        auto plane = [&](size_t p, const char * role, uint32_t type, uint64_t cols) {
            const auto & v = m.planes[p];
            return v.role == role && v.dtype == type && v.kind == 0 && v.br == 1 && v.bc == cols &&
                   v.er == 0 && v.ec == 0;
        };
        require(m.shape == shape && m.scheme == (block ? "affine" : "plain") &&
                m.transform == (fmt == had ? "fwht128" : "") && m.planes.size() == (block ? 2 : 1) &&
                plane(0, "codes", fmt == plain ? 3 : fmt == f32 ? 1 : fmt == mx ? 18 : 8, 1) &&
                (!block || (fmt == mx ? plane(1, "scale", 21, 32) : plane(1, "scale", 3, 128))),
                "unsupported tensor " + name);
    }

    rad1_matrix get(const string & name, format fmt, size_t n, size_t k = 0) {
        check(name,fmt,n,k);
        auto m = file.load(name);
        for (const auto & p : m.planes) {
            bytes_read += p.bytes;
        }
        return m;
    }

    bytes slice(const string & name, size_t plane, size_t at, size_t count) {
        auto data = file.slice(name, plane, at, count);
        bytes_read += count;
        return data;
    }

    row vector(const string & name, size_t n, size_t k = 0, format fmt = plain) {
        const auto m = get(name,fmt,n,k);
        const auto * data = m.planes[0].data.data();
        row z(n*(k ? k : 1));
        for (size_t j = 0; j < z.size(); ++j) {
            if (fmt == f32) {
                z[j] = from_bits(uint32_t(data[4*j]) | uint32_t(data[4*j+1])<<8 |
                    uint32_t(data[4*j+2])<<16 | uint32_t(data[4*j+3])<<24);
            } else {
                z[j] = bf_at(data,j);
            }
        }
        finite(z);
        return z;
    }

    row linear(const string & name, const row & x, size_t n, format fmt = had, bool logits = false) {
        // All FWHT projections have fixed names and shapes. Leave routed
        // MXFP4 pairs transient even in the larger cache mode.
        const bool keep = fmt == had && (cache == trunk_cache::all_fwht ||
            (cache == trunk_cache::gdp && name.find(".gdp_") != string::npos));
        rad1_matrix temp{};
        auto & m = keep ? retained[name] : temp;
        if (m.planes.empty()) {
            m = get(name+".weight",fmt,n,x.size());
        }
        const auto & w = m.planes[0].data;
        row y(n);
        if (fmt == plain) {
            for (size_t i = 0; i < n; ++i) {
                float v = 0;
                for (size_t j = 0; j < x.size(); ++j) {
                    v += x[j]*bf_at(w.data(), i*x.size()+j);
                }
                y[i] = logits ? v : bf(v);
            }
#ifdef RAD1_M5_BLOCK_REFERENCE
            oracle::plain(x,w,y,logits);
#endif
        } else {
            const auto & sw = m.planes[1].data;
            y = fmt == had ? had_linear(x, w, sw, n) : mx_linear(x, w, sw, n, simd_mxfp4);
        }
        finite(y);
        return y;
    }

    row read(const string & stem, const row & s) {
        return norm(wide_read(s, vector(stem+".logit", streams)), vector(stem+"_norm.weight", width));
    }

    void write(const string & stem, row & s, const row & x) {
        wide_write(s, x, vector(stem+".write_logit", streams), vector(stem+".retention_logit", streams));
    }

    row ffn(const string & base, const row & x, bool shared) {
        auto a = linear(base+"ffn_up"+(shared ? "_shexp" : ""), x, shared ? 4096 : 12288);
        relu2(a, false);
        return linear(base+"ffn_down"+(shared ? "_shexp" : ""), a, width);
    }

    row routed(const string & base, const row & x) {
        const auto router = linear(base+"glm_router", x, experts, plain, true);
        const auto route = select(router, vector(base+"glm_router.correction",experts,0,f32));
#ifdef RAD1_M5_GPU
        latest_route = route;
#endif
        const auto latent = linear(base+"ffn_latent_in", x, 768);
        row sum(768);
#ifdef RAD1_M5_BLOCK_REFERENCE
        row outputs;
#endif
        for (size_t j = 0; j < top; ++j) {
            const string id = std::to_string(route.id[j]);
            auto up = linear(base+"ffn_gate_up_exps."+id, latent, 4096, mx);
            relu2(up, true);
            const auto down = linear(base+"ffn_down_exps."+id, up, 768, mx);
#ifdef RAD1_M5_BLOCK_REFERENCE
            outputs.insert(outputs.end(),down.begin(),down.end());
#endif
            for (size_t i = 0; i < sum.size(); ++i) {
                sum[i] += down[i]*route.weight[j];
            }
            ++expert_calls;
        }
        for (float & v : sum) {
            v = bf(v);
        }
#ifdef RAD1_M5_BLOCK_REFERENCE
        oracle::gather(outputs,route.weight.data(),sum);
#endif
        const auto ln = norm(std::move(sum), vector(base+"ffn_latent_norm.weight",768));
        return linear(base+"ffn_latent_out", ln, width);
    }

    void output(const float * s, float * dst) {
        const auto x = norm(wide_read(row(s,s+wide),vector("output_read.logit",streams)),
                            vector("output_norm.weight",width));
        constexpr size_t chunk = 4096;
        if (cache_head && !packed) {
            auto next = std::make_unique<packed_head>(vocabulary_size);
            for (size_t first = 0; first < vocabulary_size; first += chunk) {
                const auto w = slice("output.weight",0,first*width,chunk*width);
                const auto sw = slice("output.weight",1,first*width/64,chunk*width/64);
                next->store(first,w,sw);
            }
            packed = std::move(next);
        }
        if (packed) {
            packed->run(x.data(),dst);
#ifndef RAD1_M5_BLOCK_REFERENCE
            return;
#endif
        }
        // The optional comparator always validates against the raw planes.
        for (size_t first = 0; first < vocabulary_size; first += chunk) {
            const auto w = slice("output.weight",0,first*width,chunk*width);
            const auto sw = slice("output.weight",1,first*width/64,chunk*width/64);
            if (!packed) {
                for (size_t j = 0; j < chunk; ++j) {
                    dst[first+j] = logit(x.data(), w.data()+j*width, sw.data()+j*width/64);
                }
            }
#ifdef RAD1_M5_BLOCK_REFERENCE
            oracle::head(x,w,sw,dst+first);
#endif
        }
    }
};

struct block {
    weights & w;
    const size_t layer;
    const char mixer;
    const char ffn;
    recurrent gdp;
    sparse sdsa;
    rad1_graph graph;

    block(weights & weights, size_t i) : w(weights), layer(i), mixer(pattern[i]), ffn(pattern[i+1]),
             graph(wide, wide, 1, [this](const float * in, float * out, size_t) {
                 const auto z = run(row(in,in+wide));
                 std::copy(z.begin(), z.end(), out);
             }) {}

    row run(row s) {
        const string b = "blk."+std::to_string(layer)+".";
        const auto x = w.read(b+"attn_read",s);
        // Both readers see the same incoming streams, even though the
        // shared expert runs on the updated streams.
        const auto shortcut = ffn == 'E' ? w.read(b+"route_read",s) : row{};
        if (mixer == 'M') {
            const auto v = gdp.step(w.linear(b+"gdp_in",x,18432),
                                    w.linear(b+"gdp_ab",x,96,weights::plain),
                                    w.vector(b+"gdp_conv1d.weight",channels,4),
                                    w.vector(b+"gdp_a_log",24), w.vector(b+"gdp_dt.bias",24),
                                    w.vector(b+"gdp_norm.weight",1536));
            w.write(b+"attn_write",s,w.linear(b+"gdp_out",v,width));
        } else {
            const auto q = norm(x, w.vector(b+"attn_idx_qnorm.weight",width),
                                w.vector(b+"attn_idx_qnorm.bias",width));
            const auto kw = w.linear(b+"attn_idx_wkw",x,132,weights::plain);
            const auto key = norm(row(kw.begin(),kw.begin()+128), w.vector(b+"attn_idx_knorm.weight",128),
                                  w.vector(b+"attn_idx_knorm.bias",128));
            const auto v = sdsa.step(w.linear(b+"attn_qkv",x,4608), w.linear(b+"attn_idx_wq_b",q,512),
                                     key, kw.data()+128);
            w.write(b+"attn_write",s,w.linear(b+"attn_output",v,width));
        }
        if (ffn == '-' || ffn == 'E') {
            const string f = ffn == '-' ? "blk."+std::to_string(layer+1)+"." : b;
            auto z = w.ffn(f,w.read(f+"ffn_read",s),ffn == 'E');
            if (ffn == 'E') {
                const auto arm = w.routed(b, shortcut);
                for (size_t j = 0; j < width; ++j) {
                    z[j] = bf(arm[j]+z[j]);
                }
            }
            w.write(f+"ffn_write",s,z);
        }
        finite(s);
        return s;
    }
};

void contract(const rad1_reader & f) {
    require(f.integer("n_layers") == 72 && f.integer("n_embd") == width && f.integer("n_head") == 16 &&
            f.integer("n_head_kv") == 1 && f.integer("head_dim") == 256 && f.integer("n_ff") == 12288 &&
            f.integer("n_expert") == experts && f.integer("n_expert_used") == top &&
            f.integer("n_vocab") == vocabulary_size && f.tokens().size() == vocabulary_size &&
            float(f.real("rms_eps")) == 1e-5f && f.str("hybrid_layer_pattern") == pattern, "trunk geometry");
    require(f.str("residual.wide_residual.num_residuals") == "3" &&
            f.str("residual.wide_residual.retention.max_forget") == "0.10000000000000001" &&
            f.str("residual.wide_residual.wide_embedding") == "0" &&
            f.str("moe.router_bias_space") == "score" && f.str("moe.routed_scale") == "3.1600000000000001" &&
            f.str("moe.expert_latent_dim") == "768" && f.str("moe.expert_hidden_dim") == "4096" &&
            f.str("moe.num_shared_experts") == "1" &&
            f.str("moe.expert_latent_rms_norm") == "1" && f.str("moe.use_load_balancing_bias") == "1" &&
            f.str("moe.renorm_strategy") == "NORMALIZED_SIGMOID" && f.str("moe.shortcut_moe_pos1") == "1" &&
            f.str("ffn_type") == "squared_relu" && f.str("squared_relu_tanh_clamp_scale") == "16",
            "residual or MoE format");
    // The pinned implementation defaults to ungrouped routing on every MoE layer.
    for (const char * key : {"moe.route_every_n", "moe.num_expert_groups", "moe.num_expert_groups_per_tok"}) {
        require(!f.has_metadata(key) || f.str(key) == "1", "expected ungrouped routing every layer");
    }
    require(!f.has_metadata("gdp.decay.lower_bound"), "GDP decay lower bound unsupported on Nano");
    require(f.str("dsa.topk") == "2048" && f.str("dsa.n_heads") == "4" && f.str("dsa.head_dim") == "128" &&
            f.str("dsa.rope_head_dim") == "0" && f.str("dsa.norm_eps") == "9.9999999999999995e-07" &&
            f.str("dsa.fp8_kv_cache") == "1" && f.str("dsa.fp8_indexer") == "1" && f.str("nope") == "nope" &&
            f.str("gdp.n_qk_heads") == "24" && f.str("gdp.n_v_heads") == "24" &&
            f.str("gdp.output_gate") == "mamba2" && f.str("gdp.decay.activation") == "softplus" &&
            f.str("gdp.qk_head_dim") == "128" && f.str("gdp.v_head_dim") == "64" &&
            f.str("gdp.conv_kernel_size") == "4" && f.str("gdp.num_householder") == "3", "mixer format");
}

} // namespace

#ifdef RAD1_M5_GGML
// [TAG_RAD1_M5_ROUTE] Reuse the pre-attention reader and FWHT projection
// that feed the first MoE layer in block::step, before the streams change.
void route_inputs(const rad1_reader & reader, const row & incoming, row & shortcut, row & latent) {
    require(incoming.size() == wide, "route input shape");
    weights w{reader,false,trunk_cache::none,false,nullptr,{}};
    shortcut = w.read("blk.5.route_read", incoming);
    latent = w.linear("blk.5.ffn_latent_in", shortcut, 768);
}

row mx4_reference(const row & x, const rad1_matrix & w) {
    require(w.cols == x.size() && w.cols % 32 == 0 && w.planes.size() == 2 &&
            w.planes[0].data.size() == w.rows*w.cols/2 && w.planes[1].data.size() == w.rows*w.cols/32,
            "MXFP4 reference dimensions");
    return mx_linear(x,w.planes[0].data,w.planes[1].data,size_t(w.rows));
}
#endif

#ifdef RAD1_M5_GPU
// [TAG_RAD1_GPU] Use exactly the CPU geometry and encoding checks before
// allocating device memory. Only the optional diagnostic builds this bridge.
const char * gpu_pattern(const rad1_reader & reader) {
    contract(reader);
    return pattern;
}

void gpu_validate(const rad1_reader & reader, const string & name, encoding fmt, size_t n, size_t k) {
    const weights w{reader,false,trunk_cache::none,false,nullptr,{}};
    switch (fmt) {
        case encoding::bf16: return w.check(name,weights::plain,n,k);
        case encoding::f32: return w.check(name,weights::f32,n,k);
        case encoding::fwht: return w.check(name,weights::had,n,k);
        case encoding::mx4: return w.check(name,weights::mx,n,k);
        case encoding::logits: return w.check(name,weights::head,n,k);
    }
    throw std::invalid_argument("invalid Mistral GPU encoding");
}

// BF16 input and BF16 output allow an exact lookup of the CPU libm clamp.
row gpu_activation_table() {
    row table;
    for (bool routed : {false,true}) {
        row x(65536);
        for (size_t j = 0; j < x.size(); ++j) {
            x[j] = from_bits(uint32_t(j)<<16);
        }
        relu2(x,routed);
        table.insert(table.end(),x.begin(),x.end());
    }
    return table;
}
#endif

struct session::impl {
    weights w;
    std::vector<std::unique_ptr<block>> layers;
    rad1_graph head;
    size_t position = 0;

    impl(const rad1_reader & f, size_t depth, bool cache_head, trunk_cache cache, bool simd_mxfp4)
        : w{f,cache_head,cache,simd_mxfp4,nullptr,{}},
        head(wide,vocabulary_size,1,[this](const float * in, float * out, size_t) { w.output(in,out); }) {
        contract(f);
        require(!simd_mxfp4 || simd_available(), "--simd-mxfp4 requires an AVX-512F build and CPU");
        require(depth >= 1 && depth <= full_depth, "invalid depth");
        w.check("token_embd.weight",weights::plain,vocabulary_size,width);
        w.check("output.weight",weights::head,vocabulary_size,width);
        for (size_t i = 0; i < sizeof(pattern)-1 && layers.size() < depth; ++i) {
            if (pattern[i] == 'M' || pattern[i] == '*') {
                layers.emplace_back(std::make_unique<block>(w,i));
            }
        }
        require(layers.size() == depth, "bad pattern");
    }

    result step(uint32_t token, bool emit) {
        require(token < vocabulary_size, "invalid token ID");
        require(!emit || layers.size() == full_depth, "truncated logits not supported");
        w.bytes_read = 0;
        w.expert_calls = 0;
        const auto embedding = w.slice("token_embd.weight",0,token*width*2,width*2);
        row s(wide);
        for (size_t j = 0; j < wide; ++j) {
            s[j] = bf_at(embedding.data(),j%width);
        }
        finite(s);
        const float * current = s.data();
        result r;
        for (const auto & l : layers) {
            current = l->graph.run(current);
#ifdef RAD1_M5_GPU
            r.trace.emplace_back();
            auto & t = r.trace.back();
            t.streams.assign(current,current+wide);
            if (l->ffn == 'E') {
                t.routes.assign(w.latest_route.id.begin(),w.latest_route.id.end());
                t.probabilities.assign(w.latest_route.weight.begin(),w.latest_route.weight.end());
            }
            if (l->mixer == 'M') {
                t.state = l->gdp.state;
                t.conv = l->gdp.conv;
            } else {
                t.scores = l->sdsa.latest_scores;
                const auto * a = reinterpret_cast<const uint8_t *>(l->sdsa.cache.data());
                const auto * b = reinterpret_cast<const uint8_t *>(l->sdsa.index.data());
                t.kv.assign(a,a+l->sdsa.cache.size()*528);
                t.index.assign(b,b+l->sdsa.index.size()*132);
            }
#endif
            if (l->mixer == 'M') {
                ++r.states;
            } else {
                require(l->sdsa.cache.size() == position+1, "cache append");
                r.kv_rows += l->sdsa.cache.size();
            }
        }
        if (emit) {
            const auto start = std::chrono::steady_clock::now();
            const auto * y = head.run(current);
            r.logits.assign(y,y+vocabulary_size);
            finite(r.logits);
            r.head_ms = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        }
        r.digest = 14695981039346656037ull;
        for (size_t i = 0; i < wide; ++i) {
            r.digest = (r.digest ^ bits(current[i]))*1099511628211ull;
        }
        r.bytes = w.bytes_read;
        r.expert_calls = w.expert_calls;
        ++position;
        return r;
    }
};

session::session(const rad1_reader & reader, size_t depth, bool cache_head, trunk_cache cache, bool simd_mxfp4)
    : data(std::make_unique<impl>(reader,depth,cache_head,cache,simd_mxfp4)) {}
session::~session() = default;
result session::step(uint32_t id, bool emit) { return data->step(id,emit); }

void block_selftest() {
    // All supported finite FP8 bytes, including -0. Ties at 1.0625 and
    // 1.1875 round to the even E4M3 significand.
    for (unsigned i = 0; i < 256; ++i) {
        if ((i & 127) != 127) {
            require(e4(decode(uint8_t(i))) == i, "E4M3 round trip");
        }
    }
    require(decode(e4(1.0625f)) == 1 && decode(e4(1.1875f)) == 1.25f, "E4M3 ties");
    row x(128);
    x[0] = 1;
    bytes w(128*16,1), sw(16*2);
    for (size_t i = 0; i < 16; ++i) {
        sw[i*2] = 128;
        sw[i*2+1] = 63;
    }
    const auto had = had_linear(x,w,sw,16);
    require(had == row(16,128), "FWHT impulse");
    // NaN used to evade the peak comparison. Check overflow from finite
    // inputs too. Both must fail before rounding to an integer.
    for (const float v : {std::numeric_limits<float>::quiet_NaN(),std::numeric_limits<float>::max()}) {
        row bad(128);
        bad[0] = bad[1] = v;
        bool rejected = false;
        try {
            const fwht_input q_bad(bad);
        } catch (const std::domain_error &) {
            rejected = true;
        }
        require(rejected,"non-finite FWHT accepted");
    }
    for (size_t i = 0; i < 128; ++i) {
        x[i] = float(int(i%11)-5)*0.25f;
    }
    for (size_t i = 0; i < w.size(); ++i) {
        w[i] = uint8_t(i*137);
    }
    const auto accelerated = had_linear(x,w,sw,16);
    fwht_input q(x);
    for (size_t i = 0; i < 16; ++i) {
        require(i8_row(q,w.data()+128*i,sw.data()+2*i) == accelerated[i], "signed integer dot");
    }
    // A one-sided activation disambiguates RAD1 adjacent low/high nibbles
    // from GGML's first/second half layout.
    row a(32);
    a[0] = 2;
    a[1] = 1;
    const auto mx = mx_linear(a,bytes(16*16,0xba),bytes(16,128),16);
    require(mx == row(16,-7), "MXFP4 nibble and scale");
#ifdef M5_BLOCK_VNNI
    if (simd_available()) {
        // Check the full FP32 sums before BF16 rounding, including adjacent
        // groups with different scales, negative zeros and both row tiles.
        row decoded(96), factors{0.25f,1.0f,0.5f}, scalar(32), lanes(32);
        bytes codes(32*48), exponents(32*3);
        for (size_t j = 0; j < decoded.size(); ++j) {
            decoded[j] = decode(uint8_t((j*79)%127 | ((j&1)<<7)));
        }
        for (size_t j = 0; j < codes.size(); ++j) {
            codes[j] = uint8_t(137*j+j/48);
        }
        for (size_t j = 0; j < exponents.size(); ++j) {
            exponents[j] = uint8_t(120+j%13);
        }
        mx_rows(decoded,factors,codes,exponents,scalar);
        mx_rows16(decoded,factors,codes,exponents,lanes);
        require(!std::memcmp(scalar.data(),lanes.data(),scalar.size()*sizeof(float)), "MXFP4 SIMD sum changed");
        exponents.back() = 255;
        bool rejected = false;
        try {
            mx_rows16(decoded,factors,codes,exponents,lanes);
        } catch (const std::runtime_error &) {
            rejected = true;
        }
        require(rejected,"MXFP4 SIMD invalid scale accepted");
    }
#endif

    bytes head(32*width), scales(32*width/64);
    row input(width), logits(32);
    for (size_t j = 0; j < head.size(); ++j) {
        head[j] = uint8_t(137*j+j/width);
    }
    for (size_t j = 0; j < scales.size()/2; ++j) {
        scales[2*j] = uint8_t(19*j);
        scales[2*j+1] = uint8_t(58+j%7);
    }
    packed_head cached(32);
    cached.store(0,head,scales);
    for (int step = 0; step < 2; ++step) {
        for (size_t j = 0; j < width; ++j) {
            input[j] = float(int((13*j+step)%25)-12)*0.125f;
        }
        cached.run(input.data(),logits.data());
        for (size_t i = 0; i < 32; ++i) {
            require(logits[i] == logit(input.data(),head.data()+i*width,scales.data()+i*width/64),
                    "head packing changed a logit");
        }
#ifdef RAD1_M5_BLOCK_REFERENCE
        oracle::head(input,head,scales,logits.data());
#endif
    }

    row correction(experts);
    correction.back() = 1;
    const auto r = select(row(experts),correction);
    require(r.id[0] == 511 && r.id[1] == 0 && r.id[9] == 8 &&
            std::abs(r.weight[0]-0.316f)<1e-6f, "router bias or ties");

    recurrent g;
    row v(18432,0.25f), ab(96), kernel(channels*4,1), bias(24), gain(1536,1);
    const auto first = g.step(v,ab,kernel,bias,bias,gain);
    const auto next = g.step(v,ab,kernel,bias,bias,gain);
    require(g.conv[0] == 0 && g.conv[1] == 0.25f && first != next && first[0] > 0, "GDP recurrence");

    row scores(top_tokens,1);
    require(slots(scores).size() == top_tokens, "dense boundary");
    scores.push_back(2);
    const auto picked = slots(scores);
    require(picked.size() == top_tokens && picked.front() == 2048 &&
            picked[1] == 0 && picked.back() == 2046, "sparse threshold or ties");
    sparse attn;
    row qkv(4608), iq(512), ik(128), gate(4);
    std::fill(qkv.begin()+4352, qkv.end(), 1);
    require(attn.step(qkv,iq,ik,gate.data()) == row(4096,1), "causal own KV");
    std::fill(qkv.begin()+4352, qkv.end(), 3);
    require(attn.step(qkv,iq,ik,gate.data()) == row(4096,2), "causal history");
    // Run an actual GGML node with the stream packing used by the blocks.
    rad1_graph graph(wide,wide,1,[](const float * in, float * out, size_t) {
        row s(in,in+wide), z(3);
        wide_write(s,wide_read(s,z),z,z);
        std::copy(s.begin(),s.end(),out);
    });
    row stream(wide,1);
    const float * y = graph.run(stream.data());
    require(std::all_of(y,y+wide,[](float f){ return f == bf(bf(0.95f)+1.5f); }), "stream rounding");
}

} // namespace rad1_m5
