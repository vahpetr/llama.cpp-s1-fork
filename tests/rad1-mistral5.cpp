// [TAG_RAD1_CPU] SPDX-License-Identifier: Apache-2.0
// Adapted from Radiance 9de96b5faed138c869a36611e8f269d229454c4c.
// Copyright 2026 Deadcode and the radiance contributors
// core/runtime/cputail.cpp (FWHT128, VNNI bias), abi/rad_plugin.h (BF16 RNE),
// libref/ref_common.h, ref_quant.cpp and ref_gemm.h (i8a8h arithmetic).
// Changes: fixed GDP projection, 16 output rows per VNNI vector, one correction
// per group, explicit libref scale order, standalone GGML CPU test callback.

#include "rad1-mistral5.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

#if defined(__x86_64__) && !defined(_MSC_VER) && (defined(__clang__) || __GNUC__ >= 9)
#include <immintrin.h>
#define M5_VNNI
#endif

namespace rad1_m5 {

static float bf16(float x) {
    uint32_t bits;
    std::memcpy(&bits, &x, sizeof(bits));
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        bits |= 0x00400000u;
    } else {
        bits += 0x7fffu + ((bits >> 16) & 1u);
    }
    bits &= 0xffff0000u;
    std::memcpy(&x, &bits, sizeof(x));
    return x;
}

static bool plane(const rad1_plane & p, const char * role, uint32_t dtype, size_t width, size_t bytes) {
    return p.role == role && p.dtype == dtype && p.kind == 0 && p.br == 1 && p.bc == width &&
           p.er == 0 && p.ec == 0 && p.data.size() == bytes;
}

projection::projection(const rad1_matrix & w, size_t batch, bool accelerate) {
    if (w.name != weight_name || w.rows != n || w.cols != k ||
        w.scheme != "affine" || w.transform != "fwht128" || w.planes.size() != 2 ||
        !plane(w.planes[0], "codes", 8, 1, n*k) || !plane(w.planes[1], "scale", 3, group, n*groups*2)) {
        throw std::invalid_argument("unsupported Mistral 5 Nano GDP output plane geometry");
    }
    if (batch == 0 || batch > SIZE_MAX/n) {
        throw std::invalid_argument("invalid GDP batch");
    }
#ifdef M5_VNNI
    vnni = accelerate && __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512vnni");
#else
    (void) accelerate;
#endif
    codes.resize(batch*k);
    scales.resize(batch*groups);
    correction.resize(batch*groups);
    sums.resize(batch*n);

    // Pack once at load. Lane j reads four adjacent signed weight bytes from row base+j.
    const auto & raw = w.planes[0].data;
    weights.resize(n*k);
    if (!vnni) {
        weights = raw;
    } else {
        for (size_t base = 0; base < n; base += 16) {
            for (size_t col = 0; col < k; col += 4) {
                for (size_t lane = 0; lane < 16; ++lane) {
                    uint32_t word;
                    std::memcpy(&word, &raw[(base+lane)*k + col], 4);
                    word ^= 0x80808080u;
                    std::memcpy(&weights[base*k + col*16 + lane*4], &word, 4);
                }
            }
        }
    }
    const auto & src = w.planes[1].data;
    weight_scales.resize(n*groups);
    for (size_t r = 0; r < n; ++r) {
        for (size_t b = 0; b < groups; ++b) {
            const size_t j = (r*groups + b)*2;
            uint32_t bits = (uint32_t(src[j]) << 16) | (uint32_t(src[j+1]) << 24);
            float scale;
            std::memcpy(&scale, &bits, 4);
            if (!std::isfinite(scale)) {
                throw std::invalid_argument("nonfinite GDP weight scale");
            }
            const size_t offset = vnni ? (r/16*groups + b)*16 + r%16 : r*groups + b;
            weight_scales[offset] = scale;
        }
    }
}

void projection::quantize(const float * x, size_t batch) {
    for (size_t b = 0; b < batch*groups; ++b) {
        float v[group];
        for (size_t i = 0; i < group; ++i) {
            v[i] = bf16(x[b*group + i]);
        }
        // Unnormalized. Each stored weight scale already includes 1/128.
        for (size_t h = 1; h < group; h *= 2) {
            for (size_t j = 0; j < group; j += 2*h) {
                for (size_t i = j; i < j+h; ++i) {
                    const float a = v[i], c = v[i+h];
                    v[i] = a + c;
                    v[i+h] = a - c;
                }
            }
        }
        float peak = 0;
        for (float f : v) {
            peak = std::max(peak, std::abs(f));
        }
        float scale = peak > 0 ? peak*(1.0f/127.0f) : 1.0f;
        float inv = scale > 0 && std::isfinite(scale) ? 1.0f/scale : 0.0f;
        if (!std::isfinite(inv)) {
            scale = 1;
            inv = 0;
        }
        scales[b] = scale;
        int32_t sum = 0;
        for (size_t i = 0; i < group; ++i) {
            const float q = std::clamp(v[i]*inv, -127.0f, 127.0f);
            const int8_t c = std::isnan(q) ? 0 : int8_t(std::nearbyint(q));
            codes[b*group + i] = c;
            sum += c;
        }
        correction[b] = -128*sum;
    }
}

void projection::scalar(size_t batch) {
    for (size_t m = 0; m < batch; ++m) {
        for (size_t r = 0; r < n; ++r) {
            float acc = 0;
            for (size_t b = 0; b < groups; ++b) {
                int32_t dot = 0;
                for (size_t j = 0; j < group; ++j) {
                    int8_t w;
                    std::memcpy(&w, &weights[r*k + b*group + j], 1);
                    dot += int32_t(codes[m*k + b*group + j])*w;
                }
                acc += (float(dot)*scales[m*groups + b])*weight_scales[r*groups + b];
            }
            sums[m*n + r] = acc;
        }
    }
}

#ifdef M5_VNNI
template<int rows>
__attribute__((target("avx512f,avx512vnni")))
void projection::tile(size_t first) {
    for (size_t base = 0; base < n; base += 16) {
        __m512 totals[rows] = {};
        for (size_t b = 0; b < groups; ++b) {
            __m512i dots[rows];
            for (int i = 0; i < rows; ++i) {
                dots[i] = _mm512_set1_epi32(correction[(first+i)*groups + b]);
            }
            for (size_t j = 0; j < group; j += 4) {
                const auto w = _mm512_loadu_si512(&weights[base*k + (b*group+j)*16]);
                for (int i = 0; i < rows; ++i) {
                    int32_t q;
                    std::memcpy(&q, &codes[(first+i)*k + b*group + j], 4);
                    dots[i] = _mm512_dpbusd_epi32(dots[i], w, _mm512_set1_epi32(q));
                }
            }
            const auto sw = _mm512_loadu_ps(&weight_scales[base*groups + b*16]);
            for (int i = 0; i < rows; ++i) {
                const auto sx = _mm512_set1_ps(scales[(first+i)*groups + b]);
                const auto term = _mm512_mul_ps(_mm512_cvtepi32_ps(dots[i]), sx);
                totals[i] = _mm512_add_ps(totals[i], _mm512_mul_ps(term, sw));
            }
        }
        for (int i = 0; i < rows; ++i) {
            _mm512_storeu_ps(&sums[(first+i)*n + base], totals[i]);
        }
    }
}
#endif

void projection::run(const float * x, float * y, size_t batch) {
    if (batch != sums.size()/n) {
        throw std::invalid_argument("unexpected GDP batch");
    }
    quantize(x, batch);
#ifdef M5_VNNI
    if (vnni) {
        size_t m = 0;
        for (; m+8 <= batch; m += 8) { tile<8>(m); }
        for (; m+4 <= batch; m += 4) { tile<4>(m); }
        for (; m+2 <= batch; m += 2) { tile<2>(m); }
        for (; m   <  batch; ++m)    { tile<1>(m); }
    } else
#endif
    {
        scalar(batch);
    }
    for (size_t i = 0; i < batch*n; ++i) {
        y[i] = bf16(sums[i]);
    }
}

} // namespace rad1_m5
