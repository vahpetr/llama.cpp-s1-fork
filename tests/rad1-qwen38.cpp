// [TAG_RAD1_CPU] Adapted from Radiance 9de96b5f, libquant/lq_grid.cpp,
// core/runtime/{cputail.cpp,cputail_trellis.cpp} and kernelcommon/rad_gpu_iqr.h.
// Copyright 2026 Deadcode and the radiance contributors, Apache-2.0.
// Standalone fixed-format pack, cached integer dots and a synthetic fixture.
#include "rad1-qwen38.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <type_traits>

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define Q38_AVX2
#endif

namespace q38 {

void require(bool ok, const char * why) {
    if (!ok) {
        throw std::runtime_error(why);
    }
}

namespace {
constexpr int16_t levels[] = {9, 26, 44, 64, 88, 112, 144, 176}; // W4NL times 8
constexpr int8_t approx[] = {6, 17, 29, 42, 58, 74, 95, 116}; // CPU tail

int mad(uint32_t state, uint32_t a, uint32_t b) {
    const uint32_t h = (state * (a & 0xFFFFFF) + b) & 0x3f3f3f3f;
    return int((h & 255) + (h >> 8 & 255) + (h >> 16 & 255) + (h >> 24)) - 126;
}

float fp8(uint8_t v) {
    require(v < 127, "invalid E4M3 scale");
    const int e = v >> 3, m = v & 7;
    return std::ldexp(float(e ? 8 + m : m), e ? e - 10 : -9);
}

float bf16(float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, 4);
    bits = (bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000;
    std::memcpy(&v, &bits, 4);
    return v;
}

unsigned nibble(const bytes & codes, size_t i) {
    return codes[i >> 1] >> ((i & 1) * 4) & 15;
}

struct spec {
    const char * role;
    uint32_t dtype, kind;
    size_t br, bc, er, ec, size;
};

void prepare(rad1_matrix & m, bool gate, bool fixture, bool trunk = false) {
    const size_t n = trunk ? m.rows : fixture ? (gate ? 256 : 128) : (gate ? 1280 : 2560);
    const size_t k = fixture ? 128 : (gate ? 2560 : 640);
    const char * scheme = gate ? "trellis" : "affine";
    require(!trunk || (gate && (n == 12288 || n == 16384)), "unsupported U5 shape");
    std::vector<spec> layout{{"codes", trunk ? 26u : 19u, 0, 1, 1, 0, 0, n*k*(trunk ? 5 : 4)/8}};
    if (gate) {
        layout.insert(layout.end(), {
            {"scale",        1, 0,   1,   0,     0, 0, n*4},
            {"trellis",      8, 1, trunk ? 256u : 128u, 1, 65536, 1, 65536},
            {"trellis.mad", 13, 1,   0,   0,     2, 1, 8},
            {"scale.col",    1, 0,   0, 128,     0, 0, k/128*4},
        });
    } else {
        layout.insert(layout.end(), {
            {"scale",   4, 0, 1, 64, 0,  0, n*k/64},
            {"scale.1", 1, 0, 0,  0, 0,  0, 4},
            {"table",   1, 1, 0,  0, 1, 16, 64},
        });
    }
    auto & p = m.planes;
    if (fixture) {
        m.scheme = scheme;
        m.transform = "fwht128";
        m.rows = n;
        m.cols = k;
        m.slot = gate ? 0 : 1;
        for (auto s : layout) {
            p.push_back({s.role, s.dtype, s.kind, s.br, s.bc, s.er, s.ec, 0, bytes(s.size)});
        }
        uint32_t seed = 0x142;
        for (auto & b : p[0].data) {
            seed = seed * 1664525u + 1013904223u;
            b = uint8_t(seed >> 24);
        }
        if (gate) {
            const uint32_t ab[] = {2030437, 40431337};
            std::memcpy(p[3].data.data(), ab, 8);
            for (size_t s = 0; s < 65536; ++s) {
                p[2].data[s] = uint8_t(mad(s, ab[0], ab[1]));
            }
            for (size_t r = 0; r < n; ++r) {
                const float f = float(1 + r % 3) * 0x1p-14f;
                std::memcpy(p[1].data.data() + r*4, &f, 4);
            }
            const float factor = 0.75f;
            std::memcpy(p[4].data.data(), &factor, 4);
        } else {
            for (size_t i = 0; i < p[1].data.size(); ++i) {
                p[1].data[i] = uint8_t(i % 127);
            }
            const float subscale = 0x1p-13f;
            std::memcpy(p[2].data.data(), &subscale, 4);
            for (int i = 0; i < 16; ++i) {
                const float f = levels[i & 7] * (i < 8 ? 0.125f : -0.125f);
                std::memcpy(p[3].data.data() + i*4, &f, 4);
            }
        }
    }

    require(m.slot == (gate ? 0 : 1) &&
            m.scheme == scheme && m.transform == "fwht128" && m.rows == n && m.cols == k &&
            p.size() == layout.size(), "unsupported Qwen3.8 matrix");
    for (size_t i = 0; i < p.size(); ++i) {
        const auto & a = p[i];
        const auto & s = layout[i];
        require(a.role == s.role && a.dtype == s.dtype && a.kind == s.kind && a.br == s.br &&
                a.bc == s.bc && a.er == s.er && a.ec == s.ec && a.data.size() == s.size,
                "unsupported Qwen3.8 plane");
    }
    if (gate) {
        uint32_t ab[2];
        std::memcpy(ab, p[3].data.data(), 8);
        for (uint32_t s = 0; s < 65536; ++s) {
            require(p[2].data[s] == uint8_t(mad(s, ab[0], ab[1])), "MAD table mismatch");
        }
        for (int i : {1, 4}) {
            for (size_t j = 0; j < p[i].data.size(); j += 4) {
                float v;
                std::memcpy(&v, p[i].data.data() + j, 4);
                require(std::isfinite(v) && v >= 0, "invalid trellis scale");
            }
        }
    } else {
        float subscale, table[16];
        std::memcpy(&subscale, p[2].data.data(), 4);
        std::memcpy(table, p[3].data.data(), 64);
        require(subscale == 0x1p-13f, "wrong W4NL subscale");
        for (int i = 0; i < 16; ++i) {
            require(table[i] == levels[i & 7] * (i < 8 ? 0.125f : -0.125f), "wrong W4NL table");
        }
        for (uint8_t v : p[1].data) {
            require(v < 127, "invalid W4NL scale");
        }
    }
}

template<typename W>
int scalar_dot(const W * w, const int8_t * x, size_t n) {
    int sum = 0;
    for (size_t i = 0; i < n; ++i) {
        sum += w[i] * x[i];
    }
    return sum;
}

#ifdef Q38_AVX2
template<typename W>
__attribute__((target("avx2"))) int avx_dot(const W * w, const int8_t * x, size_t n) {
    __m256i sums = _mm256_setzero_si256();
    for (size_t i = 0; i < n; i += 16) {
        const __m256i a = sizeof(W) == 1
            ? _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(w + i)))
            : _mm256_loadu_si256((const __m256i *)(w + i));
        const __m256i b = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(x + i)));
        sums = _mm256_add_epi32(sums, _mm256_madd_epi16(a, b));
    }
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(sums), _mm256_extracti128_si256(sums, 1));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
    return _mm_cvtsi128_si32(_mm_add_epi32(s, _mm_srli_si128(s, 4)));
}
#endif
} // namespace

void validate_projection(rad1_matrix & m, bool down, bool trunk) {
    prepare(m, !down, false, trunk);
}

std::vector<rad1_matrix> load(const char * path) {
    const uint32_t endian = 1;
    require(*reinterpret_cast<const uint8_t *>(&endian) == 1, "little endian required");
    std::vector<rad1_matrix> m(2);
    if (path) {
        std::ifstream f(path, std::ios::binary);
        require(bool(f), "cannot open model");
        m = load_rad1(f, "qwen4exp", {"blk.0.ffn_gate_up_exps.0.weight", "blk.0.ffn_down_exps.0.weight"});
        for (const auto & matrix : m) {
            require(matrix.layer == 0 && matrix.expert == 0, "wrong routed expert");
        }
    }
    prepare(m[0], true, !path);
    prepare(m[1], false, !path);
    return m;
}

void fwht(float * v) {
    for (int h = 1; h < 128; h *= 2) {
        for (int i = 0; i < 128; i += 2*h) {
            for (int j = i; j < i+h; ++j) {
                const float x = v[j], y = v[j+h];
                v[j] = x + y;
                v[j+h] = x - y;
            }
        }
    }
}

void silu_up(const float * gu, float * mid, size_t width, size_t batch) {
    for (size_t b = 0; b < batch; ++b) {
        for (size_t j = 0; j < width; ++j) {
            const float g = bf16(gu[j]), u = bf16(gu[width+j]);
            mid[j] = bf16(g / (1 + std::exp(-g)) * u);
        }
        gu += width*2;
        mid += width;
    }
}

void round_bf16(floats & x) {
    for (auto & v : x) {
        v = bf16(v);
    }
}

floats hip_input(size_t cols, int test) {
    floats x(cols);
    uint32_t state = 0x3801;
    for (size_t j = 0; j < cols; ++j) {
        state = state * 1664525u + 1013904223u;
        x[j] = test == 1 ? (j%2 ? 3.f : -3.f) : test == 2 ? float(j%128 == 127)
             : float(int(state >> 16)-32768) / 32768;
    }
    return x;
}

// Reproduce Radiance 9de96b5f libhalo/halo_moe_iqr.hip dot_run<...,4,1>
// on CPU using decoded weights. Each lane contributes four signed products.
// The donor adds 0x4b400000 to the integer dot and bitcasts to FP32. Every
// possible dot here lies in the range where this equals 12582912.f + dot.
floats trellis_wave(const weights & w, const activations & a, bool donor_bias) {
    require(w.gate && w.cols <= 2560 && a.codes.size() == w.cols, "trellis wave input shape");
    const float bias = donor_bias ? 12582912.f : 0.f;
    floats y(w.rows);
    for (size_t r = 0; r < w.rows; ++r) {
        float sum = 0;
        for (size_t wave = 0; wave < 4; ++wave) {
            float lane[32]{}, scale_sum = 0;
            for (size_t kb = wave; kb < w.cols/128; kb += 4) {
                const float scale = w.scales[w.rows+kb] * a.scales[kb];
                scale_sum += scale;
                for (int l = 0; l < 32; ++l) {
                    const size_t j = kb*128 + l*4;
                    const int dot = scalar_dot(w.narrow.data()+r*w.cols+j, a.codes.data()+j, 4);
                    lane[l] = std::fma(bias + dot, scale, lane[l]);
                }
            }
            for (float & v : lane) {
                v = std::fma(-bias, scale_sum, v);
            }
            for (int d = 1; d < 32; d *= 2) {
                for (int l = 0; l < 32; l += 2*d) {
                    lane[l] += lane[l+d];
                }
            }
            sum += lane[0];
        }
        y[r] = sum * w.scales[r];
    }
    return y;
}

void activations::quantize(const float * x, size_t count) {
    require(count % 128 == 0, "partial activation group");
    codes.resize(count);
    scales.resize(count/128);
    for (size_t i = 0; i < count; i += 128) {
        float a[128];
        std::copy_n(x+i, 128, a);
        fwht(a);
        float peak = 0;
        for (float v : a) {
            require(std::isfinite(v), "invalid activation");
            peak = std::max(peak, std::abs(v));
        }
        const float sc = peak > 0 ? peak * (1.f/127) : 1.f;
        const float inv = 1.f / sc;
        require(std::isfinite(inv), "activation scale underflow");
        scales[i/128] = sc;
        for (size_t j = 0; j < 128; ++j) {
            codes[i+j] = int8_t(std::nearbyint(std::max(-127.f, std::min(127.f, a[j]*inv))));
        }
    }
}

floats activations::logical() const {
    floats x(codes.size());
    for (size_t i = 0; i < x.size(); i += 128) {
        for (size_t j = i; j < i+128; ++j) {
            x[j] = codes[j] * (scales[i/128] / 128);
        }
        fwht(x.data() + i);
    }
    return x;
}

weights::weights(const rad1_matrix & m, bool tail) : rows(m.rows), cols(m.cols), gate(m.slot == 0) {
    const auto & p = m.planes;
    const auto & src = p[0].data;
    if (gate) {
        scales.resize(rows + cols/128);
        std::memcpy(scales.data(), p[1].data.data(), rows*4);
        std::memcpy(scales.data()+rows, p[4].data.data(), cols/128*4);
        narrow.resize(rows*cols);
        std::vector<uint16_t> state(cols);
        // [TAG_RAD1_BLOCKS] U5 uses a 256-row run. Five-byte groups hold
        // eight columns in little-endian bit order, with no trailing read.
        const bool u5 = p[0].dtype == 26;
        const size_t run = u5 ? 256 : 128;
        auto advance = [&](size_t i, uint16_t old) {
            if (!u5) {
                return uint16_t((old << 4) | nibble(src, i));
            }
            const size_t byte = (5*i)/8;
            const unsigned shift = 5*i % 8;
            const unsigned word = src[byte] | (shift > 3 ? unsigned(src[byte+1]) << 8 : 0);
            return uint16_t((old << 5) | ((word >> shift) & 31));
        };
        for (size_t first = 0; first < rows; first += run) {
            // Prime the cyclic predecessor stream from the last three rows.
            for (size_t r = first+run-3; r < first+run; ++r) {
                for (size_t c = 0; c < cols; ++c) {
                    state[c] = advance(r*cols+c, state[c]);
                }
            }
            for (size_t r = first; r < first+run; ++r) {
                for (size_t c = 0; c < cols; ++c) {
                    state[c] = advance(r*cols+c, state[c]);
                    narrow[r*cols+c] = int8_t(p[2].data[state[c]]);
                }
            }
        }
    } else {
        scales.resize(rows*cols/64);
        for (size_t i = 0; i < scales.size(); ++i) {
            scales[i] = fp8(p[1].data[i]) * (0x1p-13f * (tail ? 0.18965f : 0.125f));
        }
        if (tail) {
            narrow.resize(rows*cols);
        } else {
            wide.resize(rows*cols);
        }
        for (size_t i = 0; i < rows*cols; ++i) {
            const int d = int(nibble(src, i));
            const int sign = d < 8 ? 1 : -1;
            if (tail) {
                narrow[i] = int8_t(sign * approx[d & 7]);
            } else {
                wide[i] = int16_t(sign * levels[d & 7]);
            }
        }
    }
}

bool avx2() {
#ifdef Q38_AVX2
    return __builtin_cpu_supports("avx2");
#else
    return false;
#endif
}

void weights::project(const activations & a, float * out, size_t batch, bool fast, bool verify) const {
    require(a.codes.size() == cols*batch && a.scales.size() == cols*batch/128, "input shape");
    auto run = [&](auto w) {
        using W = typename std::remove_cv<typename std::remove_pointer<decltype(w)>::type>::type;
        auto dot = scalar_dot<W>;
#ifdef Q38_AVX2
        if (fast && avx2()) {
            dot = avx_dot<W>;
        }
#else
        (void)fast;
#endif
        const size_t step = gate ? 128 : 64;
        for (size_t r = 0; r < rows; ++r) {
            for (size_t b = 0; b < batch; ++b) {
                float sum = 0;
                for (size_t c = 0; c < cols; c += step) {
                    const size_t i = r*cols+c, j = b*cols+c;
                    const int value = dot(w+i, a.codes.data()+j, step);
                    if (verify) {
                        require(value == scalar_dot(w+i, a.codes.data()+j, step), "integer dot mismatch");
                    }
                    const float sc = gate ? scales[rows+c/128] : scales[i/64];
                    sum += float(value) * (a.scales[j/128] * sc);
                }
                out[b*rows+r] = gate ? sum * scales[r] : sum;
            }
        }
    };
    if (wide.empty()) {
        run(narrow.data());
    } else {
        run(wide.data());
    }
}

device_weights::device_weights(const rad1_matrix & m) {
    const auto & p = m.planes;
    const auto & src = p[0].data;
    const bool gate = m.slot == 0;
    codes.resize(src.size() + (gate ? 256 : 0));
    scales = p[1].data;
    if (gate) {
        // Both admitted row counts have 256-byte aligned scale arrays.
        codes.insert(codes.end(), p[3].data.begin(), p[3].data.end());
        codes.resize(src.size() + 512);
        scales.resize(m.rows*4 + 256);
        std::memcpy(scales.data()+m.rows*4, p[4].data.data(), m.cols/128*4);
    }
    for (size_t i = 0; i < m.rows*m.cols; ++i) {
        const size_t r = i / m.cols, c = i % m.cols;
        const size_t dst = gate ? (r/16*m.cols+c)*16 + 15-r%16 : (i/8)*8 + (i%4)*2 + (i/4)%2;
        codes[dst/2] |= uint8_t(nibble(src, i) << ((dst & 1)*4));
    }
}

} // namespace q38
