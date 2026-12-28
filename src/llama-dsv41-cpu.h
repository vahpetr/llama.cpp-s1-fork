#pragma once

// CPU reference for post-RoPE rows. All conversions are scalar and independent of GGML quantizers.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace dsv41_cpu {
inline uint32_t bits(float v) {
    uint32_t u;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

inline float bf16(float v) {
    uint32_t u = bits(v);
    u = (u + 0x7fff + ((u >> 16) & 1)) & 0xffff0000u;
    std::memcpy(&v, &u, sizeof(u));
    return v;
}

inline float e4m3(int i) {
    return i < 8 ? float(i)/512 : std::ldexp(float(8 + i%8), i/8 - 10);
}

inline float e2m1(int i) {
    constexpr float table[] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
    return std::copysign(table[i & 7], (i & 8) ? -1.0f : 1.0f);
}

template<float (*decode)(int), int last>
inline uint8_t nearest(float a) {
    int lo = 0, hi = last;
    while (lo < hi) {
        const int i = (hi + lo)/2;
        const float mid = (decode(i) + decode(i + 1))*0.5f;
        if (a > mid || (a == mid && (i & 1))) {
            lo = i + 1;
        } else {
            hi = i;
        }
    }
    return uint8_t(lo);
}

inline uint8_t scale_code(float a, bool index) {
    if (!index) {
        return nearest<e4m3, 126>(std::max(a, 6.0f/512)/6);
    }
    const uint32_t u = bits(std::max(a, 6.0f*0x1p-126f)*(1.0f/6));
    return uint8_t((u >> 23) + ((u & 0x7fffff) != 0));
}

inline float scale(uint8_t b, bool index) {
    return index ? std::ldexp(1.0f, int(b) - 127) : e4m3(b);
}

inline size_t bytes(int width) {
    return size_t(width/64)*36 + 68;
}

// One 64-coordinate NV block or one 32-coordinate MX block.
// Pack the two halves of each group in the low and high nibbles.
inline bool pack(const float * x, uint8_t * out, bool index) {
    const int groups = index ? 1 : 4;
    const int n = index ? 32 : 16;
    for (int j = 0; j < groups; ++j) {
        float a = 0;
        float v[32];
        for (int i = 0; i < n; ++i) {
            if (!std::isfinite(x[i])) {
                return false;
            }
            v[i] = bf16(x[i]);
            if (!std::isfinite(v[i])) {
                return false;
            }
            a = std::max(a, std::fabs(v[i]));
        }
        out[j] = scale_code(a, index);
        const float step = scale(out[j], index);
        uint8_t * payload = out + groups + j*n/2;
        for (int i = 0; i < n; ++i) {
            const int id = nearest<e2m1, 7>(std::fabs(v[i])/step) | (std::signbit(v[i]) ? 8 : 0);
            if (!std::isfinite(step*e2m1(id))) {
                return false;
            }
            if (i < n/2) {
                payload[i] = uint8_t(id);
            } else {
                payload[i - n/2] |= uint8_t(id << 4);
            }
        }
        x += n;
    }
    return true;
}

inline bool unpack(const uint8_t * in, float * x, bool index) {
    const int groups = index ? 1 : 4;
    const int n = index ? 32 : 16;
    for (int j = 0; j < groups; ++j) {
        if (!in[j] || in[j] > (index ? 254 : 126)) {
            return false;
        }
        const float step = scale(in[j], index);
        const uint8_t * payload = in + groups + j*n/2;
        for (int i = 0; i < n; ++i) {
            const int id = payload[i % (n/2)] >> (i < n/2 ? 0 : 4);
            const float v = e2m1(id)*step;
            if (!std::isfinite(v)) {
                return false;
            }
            x[i] = bf16(v);
        }
        x += n;
    }
    return true;
}

// The index is 128 coordinates. A zero width denotes the index alone.
inline bool encode(const float * x, int width, uint8_t * out) {
    if (width != 64 && width != 512 && width != 0) {
        return false;
    }
    for (int i = 0; i < width; i += 64, out += 36) {
        if (!pack(x + i, out, false)) {
            return false;
        }
    }
    for (int i = 0; i < 128; i += 32, out += 17) {
        if (!pack(x + width + i, out, true)) {
            return false;
        }
    }
    return true;
}

inline bool decode(const uint8_t * in, int width, float * x) {
    if (width != 64 && width != 512 && width != 0) {
        return false;
    }
    for (int i = 0; i < width; i += 64, in += 36) {
        if (!unpack(in, x + i, false)) {
            return false;
        }
    }
    for (int i = 0; i < 128; i += 32, in += 17) {
        if (!unpack(in, x + width + i, true)) {
            return false;
        }
    }
    return true;
}
} // namespace dsv41_cpu
