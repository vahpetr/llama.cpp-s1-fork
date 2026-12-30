// [TAG_RAD1_CPU] Optional cache for a repeatedly selected expert.
// Native 16-output VNNI tiles. Keep the original row-major copy only as
// a test oracle. A production cache would need an explicit byte ceiling.
#pragma once
#include "rad1-qwen38.h"

#include <cstring>
#if defined(__x86_64__) && ((__GNUC__ >= 11) || (defined(__clang__) && __clang_major__ >= 14))
#include <immintrin.h>
#define Q38_VNNI
#endif

namespace q38 {

struct tiled_weights {
    std::vector<uint32_t> operands;
    std::vector<int32_t> bias;
    floats scales;
    const weights & ref;
    static bool available() {
#ifdef Q38_VNNI
        return __builtin_cpu_supports("avx512vnni") && __builtin_cpu_supports("avx512f");
#else
        return false;
#endif
    }

    explicit tiled_weights(const weights & w) : ref(w) {
        if (!available()) {
            return;
        }
        const size_t step = w.gate ? 128 : 64;
        const size_t pack = w.wide.empty() ? 4 : 2;
        operands.resize(w.rows*w.cols/pack);
        if (w.wide.empty()) {
            bias.resize(w.rows*w.cols/step);
        }
        scales.resize(w.scales.size());
        for (size_t r = 0; r < w.rows; ++r) {
            for (size_t c = 0; c < w.cols; c += step) {
                const size_t group = (r/16*w.cols+c)/step*16 + r%16;
                if (!w.gate) {
                    scales[group] = w.scales[(r*w.cols+c)/step];
                }
                for (size_t j = c; j < c+step; j += pack) {
                    const size_t tile = (r/16*w.cols+j)/pack*16 + r%16;
                    if (w.wide.empty()) {
                        const int8_t * p = w.narrow.data()+r*w.cols+j;
                        std::memcpy(&operands[tile], p, 4);
                        // VPDPBUSD multiplies unsigned activations by signed weights.
                        bias[group] -= 128 * (p[0]+p[1]+p[2]+p[3]);
                    } else {
                        std::memcpy(&operands[tile], w.wide.data()+r*w.cols+j, 4);
                    }
                }
            }
        }
        if (w.gate) {
            scales = w.scales;
        }
    }

    size_t size() const {
        return available() ? 4*(operands.size()+bias.size()+scales.size()) : ref.size();
    }

#ifdef Q38_VNNI
    template<bool wide, size_t nr>
    __attribute__((target("avx512f,avx512vnni")))
    void multiply(const activations & a, float * out, size_t batch, bool verify) const {
        const size_t n = ref.rows, k = ref.cols, step = ref.gate ? 128 : 64;
        constexpr size_t pack = wide ? 2 : 4;
        for (size_t r = 0; r < n; r += 16) {
            for (size_t b = 0; b < batch; b += nr) {
                __m512 sum[nr]{};
                for (size_t c = 0; c < k; c += step) {
                    const size_t group = (r/16*k+c)/step*16;
                    __m512i dot[nr];
                    for (size_t i = 0; i < nr; ++i) {
                        dot[i] = wide ? _mm512_setzero_si512() : _mm512_loadu_si512(bias.data()+group);
                    }
                    for (size_t j = c; j < c+step; j += pack) {
                        const __m512i w = _mm512_loadu_si512(operands.data()+(r/16*k+j)/pack*16);
                        for (size_t i = 0; i < nr; ++i) {
                            const int8_t * x = a.codes.data()+(b+i)*k+j;
                            uint32_t v;
                            if (wide) {
                                const int16_t pair[] = {x[0], x[1]};
                                std::memcpy(&v, pair, 4);
                                dot[i] = _mm512_dpwssd_epi32(dot[i], _mm512_set1_epi32(v), w);
                            } else {
                                std::memcpy(&v, x, 4);
                                dot[i] = _mm512_dpbusd_epi32(dot[i], _mm512_set1_epi32(v ^ 0x80808080u), w);
                            }
                        }
                    }
                    const __m512 sc = ref.gate ? _mm512_set1_ps(scales[n+c/128])
                                               : _mm512_loadu_ps(scales.data()+group);
                    for (size_t i = 0; i < nr; ++i) {
                        const size_t offset = (b+i)*k+c;
                        if (verify) {
                            int32_t values[16];
                            _mm512_storeu_si512(values, dot[i]);
                            for (size_t t = 0; t < 16; ++t) {
                                int check = 0;
                                for (size_t j = 0; j < step; ++j) {
                                    const size_t p = (r+t)*k+c+j;
                                    check += (wide ? ref.wide[p] : ref.narrow[p]) * a.codes[offset+j];
                                }
                                require(values[t] == check, "VNNI integer dot mismatch");
                            }
                        }
                        const __m512 s = _mm512_mul_ps(sc, _mm512_set1_ps(a.scales[offset/128]));
                        sum[i] = _mm512_add_ps(sum[i], _mm512_mul_ps(s, _mm512_cvtepi32_ps(dot[i])));
                    }
                }
                for (size_t i = 0; i < nr; ++i) {
                    const __m512 value = ref.gate ? _mm512_mul_ps(sum[i], _mm512_loadu_ps(scales.data()+r)) : sum[i];
                    _mm512_storeu_ps(out+(b+i)*n+r, value);
                }
            }
        }
    }
#endif

    void project(const activations & a, float * out, size_t batch, bool verify = false) const {
#ifdef Q38_VNNI
        if (available()) {
            require(a.codes.size() == ref.cols*batch && a.scales.size() == ref.cols*batch/128, "input shape");
            if (ref.wide.empty()) {
                return batch%4 ? multiply<false, 1>(a, out, batch, verify) : multiply<false, 4>(a, out, batch, verify);
            }
            return batch%4 ? multiply<true, 1>(a, out, batch, verify) : multiply<true, 4>(a, out, batch, verify);
        }
#endif
        ref.project(a, out, batch, true, verify);
    }
};

} // namespace q38
