// [TAG_RAD1_CPU] SPDX-License-Identifier: Apache-2.0
// Mistral 5 Nano GDP projection, standalone gfx1151 benchmark.
// Adapted from Radiance 9de96b5faed138c869a36611e8f269d229454c4c,
// Copyright 2026 Deadcode and the radiance contributors.
// libhalo/halo_q8.h, kernelcommon/rad_gpu_fwht_gfx11.h, libhalo/halo_gemm_fp8a8.hip.
// Changes: fixed 3072 x 1536 geometry, contiguous 16-byte fragments for dot and
// WMMA, exact ordered split-K reduction, no chained launch. Optional original
// libhalo functions below run in the control arm only. No inference server.

#include "rad1-mistral5-fixture.h"

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>

#ifdef RAD1_M5_HALO
#include "rad_abi.h"
#include "rad_encoding.h"
extern "C" int halo_rad_had_quant_act_i8g(const RadArgs *, RadStream);
extern "C" int halo_rad_gemm_i8a8_m16(const RadArgs *, RadStream);
extern "C" int halo_rad_gemm_i8a8_tiled(const RadArgs *, RadStream);
extern "C" int halo_rad_relayout_i8_block(const RadParam *, int, int, const RadEncoding *, const int *,
                                           const RadTensor *, int, void *, int64_t);
#endif

namespace {

using namespace rad1_m5;
using bf = __hip_bfloat16;
using i4 = int __attribute__((ext_vector_type(4)));
using i8 = int __attribute__((ext_vector_type(8)));
constexpr int copies = 8;

// Four consecutive BF16 columns per lane, one wave per independent group.
__global__ void rotate(const bf * x, int8_t * q, float * scales) {
    const int lane = threadIdx.x % 32;
    const int b = blockIdx.x * 4 + threadIdx.x / 32;
    const int pos = b*128 + 4*lane;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = float(x[pos+j]);
    }
#pragma unroll
    for (int h = 1; h < 4; h *= 2) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (!(j & h)) {
                const float a = v[j], c = v[j+h];
                v[j] = a + c;
                v[j+h] = a - c;
            }
        }
    }
#pragma unroll
    for (int h = 1; h < 32; h *= 2) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float other = __shfl_xor(v[j], h, 32);
            v[j] = lane & h ? other - v[j] : v[j] + other;
        }
    }
    float peak = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
    for (int h = 1; h < 32; h *= 2) {
        peak = fmaxf(peak, __shfl_xor(peak, h, 32));
    }
    const float s = peak > 0 ? peak*(1.0f/127.0f) : 1.0f;
    if (!lane) {
        scales[b] = s;
    }
    const float inv = 1.0f/s;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        q[pos+j] = int8_t(rintf(fminf(127.0f, fmaxf(-127.0f, v[j]*inv))));
    }
}

// halo_gemm_i8v_body / i8v_sk at this N and K use two waves per tile.
// Each wave issues four contiguous 512-byte reads per group. Stagger the
// groups by tile for DRAM channel balance. Materialize individual terms in
// LDS instead of rounding a partial sum for each split as in libhalo.
template<int rows>
__global__ void decode(const i4 * __restrict__ q, const float * sx,
                       const i4 * __restrict__ w, const bf * sw, bf * y) {
    constexpr int half = groups/2;
    constexpr int count = rows*k/16;
    constexpr int loads = (count+127)/128;
    __shared__ i4 act[count];
    __shared__ float terms[rows][groups][32];

    const int tid = threadIdx.x;
    const int tile = blockIdx.x*2 + tid/64;
    const int c = tid%16;
    const int part = (tid/16)%2;
    const int split = (tid/32)%2;
    const int rot = tile%half;
    struct slot {
        i4 wb[4];
        float ws, as[rows];
        int b;
    };
    auto fetch = [&](slot & v, int g) {
        const int b = split*half + (g+rot < half ? g+rot : g+rot-half);
        v.b = b;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v.wb[j] = w[((tile*groups+b)*8+2*j+part)*16+c];
        }
        v.ws = float(sw[(tile*groups+b)*16+c]);
#pragma unroll
        for (int r = 0; r < rows; ++r) {
            v.as[r] = sx[r*groups+b];
        }
    };
    i4 a[loads];
#pragma unroll
    for (int j = 0; j < loads; ++j) {
        const int pos = tid + j*128;
        a[j] = q[pos < count ? pos : count-1];
    }
    slot ring[2];
    fetch(ring[0], 0);
    fetch(ring[1], 1);
#pragma unroll
    for (int j = 0; j < loads; ++j) {
        const int pos = tid + j*128;
        if (pos < count) {
            act[pos] = a[j];
        }
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#pragma unroll
    for (int g = 0; g < half; ++g) {
        slot & v = ring[g%2];
#pragma unroll
        for (int r = 0; r < rows; ++r) {
            int dot = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const i4 x = act[(r*groups+v.b)*8+2*j+part];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    dot = __builtin_amdgcn_sudot4(true, v.wb[j][i], true, x[i], dot, false);
                }
            }
            const int sum = dot + __shfl_xor(dot, 16, 32);
            if (!part) {
                terms[r][v.b][tid/64*16+c] = (float(sum)*v.as[r])*v.ws;
            }
        }
        if (g+2 < half) {
            fetch(v, g+2);
        }
    }
    __syncthreads();
    if (tid < rows*32) {
        const int r = tid/32;
        float acc = 0;
#pragma unroll
        for (int b = 0; b < int(groups); ++b) {
            acc += terms[r][b][tid%32];
        }
        y[r*n + blockIdx.x*32 + tid%32] = bf(acc);
    }
}

// gfx11 WMMA uses matching 16-byte inputs in the two half-waves. The
// accumulator rows in a half-wave have that half-wave's parity.
__global__ void prefill(const i4 * __restrict__ q, const float * sx,
                        const i4 * __restrict__ w, const bf * sw, bf * y) {
    const int tile = blockIdx.x*4 + threadIdx.x/32;
    const int c = threadIdx.x % 16;
    const int first = blockIdx.y*16;
    const int parity = (threadIdx.x / 16) % 2;
    float acc[8] = {};
#pragma unroll 2
    for (int b = 0; b < int(groups); ++b) {
        i8 dot = {};
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const i4 wb = w[((tile*groups + b)*8 + t)*16 + c];
            const i4 a = q[((first+c)*groups + b)*8 + t];
            dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, wb, dot, false);
        }
        const float scale = float(sw[(tile*groups + b)*16+c]);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] += (float(dot[i])*sx[(first+2*i+parity)*groups + b])*scale;
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        y[(first+2*i+parity)*n + tile*16+c] = bf(acc[i]);
    }
}

// i8_tiled_block<2,1> for full 64 x 64 panels, M bands consecutive in
// launch order. Native 16-byte weight fragments need no byte reshuffle.
// Stage one 64-wide K slice while prefetching the next. Permute only the
// two slices of an integer product, never the order of the scale groups.
__global__ __launch_bounds__(256) void prefill_tiled(
        const i4 * __restrict__ q, const float * sx, const i4 * __restrict__ w, const bf * sw, bf * y) {
    __shared__ i4 act[64][5];
    __shared__ i4 weight[4][4][16];
    __shared__ float scales[64];
    const int tid = threadIdx.x;
    const int wm = tid/128, wn = tid/32%4;
    const int c = tid%16, parity = tid/16%2;
    const int first = blockIdx.x*64;
    const int tile = blockIdx.y*4;
    i4 a, wb;
    float scale = 0;
    auto fetch = [&](int t) {
        const int part = t ^ (blockIdx.y%2);
        a = q[((first+tid/4)*groups*2+part)*4+tid%4];
        wb = w[((tile+tid/64)*groups*2+part)*64+tid%64];
        if (t%2 == 0 && tid < 64) {
            scale = sx[(first+tid)*groups+t/2];
        }
    };
    fetch(0);
    float acc[2][8] = {};
    i8 dot[2] = {};
#pragma unroll 2
    for (int t = 0; t < int(groups)*2; ++t) {
        __syncthreads();
        act[tid/4][tid%4] = a;
        weight[tid/64][tid/16%4][tid%16] = wb;
        if (t%2 == 0 && tid < 64) {
            scales[tid] = scale;
        }
        __syncthreads();
        if (t+1 < int(groups)*2) {
            fetch(t+1);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const i4 wt = weight[wn][j][c];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const i4 x = act[wm*32+r*16+c][j];
                dot[r] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, x, true, wt, dot[r], false);
            }
            __builtin_amdgcn_sched_group_barrier(0x100, 3, 0); // LDS reads
            __builtin_amdgcn_sched_group_barrier(0x008, 2, 0); // WMMA
        }
        if (t%2) {
            const float ws = float(sw[((tile+wn)*groups+t/2)*16+c]);
#pragma unroll
            for (int r = 0; r < 2; ++r) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float sa = scales[wm*32+r*16+2*i+parity];
                    acc[r][i] += (float(dot[r][i])*sa)*ws;
                }
                dot[r] = {};
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            y[(first+wm*32+r*16+2*i+parity)*n+(tile+wn)*16+c] = bf(acc[r][i]);
        }
    }
}

void check(bool ok, const char * why) {
    if (!ok) {
        throw std::runtime_error(why);
    }
}

void hip_check(hipError_t code) {
    if (code != hipSuccess) {
        throw std::runtime_error(hipGetErrorString(code));
    }
}

template<typename T>
struct gpu_buffer {
    T * p = nullptr;
    explicit gpu_buffer(size_t count) { hip_check(hipMalloc(&p, sizeof(T)*count)); }
    gpu_buffer(const gpu_buffer &) = delete;
    ~gpu_buffer() { (void) hipFree(p); }

    void put(const T * host, size_t count, size_t offset = 0) {
        hip_check(hipMemcpy(p+offset, host, sizeof(T)*count, hipMemcpyHostToDevice));
    }
    std::vector<T> get(size_t count) {
        std::vector<T> v(count);
        hip_check(hipMemcpy(v.data(), p, sizeof(T)*count, hipMemcpyDeviceToHost));
        return v;
    }
};

struct buffers {
    gpu_buffer<bf> x, y;
    gpu_buffer<int8_t> codes;
    gpu_buffer<float> scales;

    explicit buffers(size_t m) : x(m*k), y(m*n), codes(m*k), scales(m*groups) {}
};

struct gpu_weights {
    gpu_buffer<uint8_t> codes{copies*n*k};
    gpu_buffer<uint16_t> scales{copies*n*groups};
    void upload(const uint8_t * packed, const uint16_t * sw) {
        for (int i = 0; i < copies; ++i) {
            codes.put(packed, n*k, i*n*k);
            scales.put(sw, n*groups, i*n*groups);
        }
    }
};

using clock_type = std::chrono::steady_clock;

struct native {
    buffers & io;
    gpu_weights w;
    int m;

    native(buffers & io, rad1_matrix & src, int rows) : io(io), m(rows) {
        std::vector<uint8_t> packed(n*k);
        std::vector<uint16_t> sw(n*groups);
        const auto start = clock_type::now();
        for (size_t r = 0; r < n; ++r) {
            for (size_t b = 0; b < groups; ++b) {
                const size_t dst = (r/16*groups + b)*16 + r%16;
                std::memcpy(&sw[dst], &src.planes[1].data[(r*groups+b)*2], 2);
                for (size_t t = 0; t < 8; ++t) {
                    const size_t at = ((r/16*groups + b)*8 + t)*16 + r%16;
                    std::memcpy(&packed[at*16], &src.planes[0].data[r*k + b*128 + t*16], 16);
                }
            }
        }
        std::printf("native_pack_us=%.2f ", std::chrono::duration<double, std::micro>(clock_type::now()-start).count());
        w.upload(packed.data(), sw.data());
    }

    void run(int index, hipStream_t stream) {
        const auto * a = reinterpret_cast<const i4 *>(io.codes.p);
        const auto * b = reinterpret_cast<const i4 *>(w.codes.p + index*n*k);
        const auto * sw = reinterpret_cast<const bf *>(w.scales.p + index*n*groups);
        rotate<<<m*groups/4, 128, 0, stream>>>(io.x.p, io.codes.p, io.scales.p);
        if (m == 1) {
            decode<1><<<n/32, 128, 0, stream>>>(a, io.scales.p, b, sw, io.y.p);
        } else if (m == 2) {
            decode<2><<<n/32, 128, 0, stream>>>(a, io.scales.p, b, sw, io.y.p);
        } else if (m >= 128 && m%64 == 0) {
            prefill_tiled<<<dim3(m/64, n/64), 256, 0, stream>>>(a, io.scales.p, b, sw, io.y.p);
        } else {
            prefill<<<dim3(n/64, m/16), 128, 0, stream>>>(a, io.scales.p, b, sw, io.y.p);
        }
        hip_check(hipGetLastError());
    }
};

#ifdef RAD1_M5_HALO
RadTensor tensor(void * data, uint32_t type, int rows, int cols) {
    RadTensor t{};
    t.data = data;
    t.dtype = type;
    t.rank = 2;
    t.shape[0] = rows;
    t.shape[1] = cols;
    rad_tensor_pack(&t);
    return t;
}

struct control {
    buffers & io;
    gpu_weights w;
    RadParam p[6];
    RadTensor q[3], g[5];
    RadArgs quant{}, gemm{};
    int m;

    control(buffers & io, rad1_matrix & src, int rows) : io(io), m(rows) {
        p[0] = RAD_INT("M", m);
        p[1] = RAD_INT("N", n);
        p[2] = RAD_INT("K", k);
        p[3] = RAD_INT("group", group);
        p[4] = RAD_STR("dtype", "i8a8h");
        p[5] = RAD_INT("n", k);

        RadEncoding enc{};
        rad_enc_copy_str(enc.scheme, "affine");
        rad_enc_copy_str(enc.transform, "fwht128");
        rad_enc_add_plane(&enc, "codes", RAD_I8, 1, 1);
        rad_enc_add_plane(&enc, "scale", RAD_BF16, 1, 128);
        std::vector<uint8_t> packed(n*k);
        std::vector<uint16_t> sw(n*groups);
        const auto start = clock_type::now();
        for (int i = 0; i < 2; ++i) {
            RadTensor t = tensor(src.planes[i].data.data(), i ? RAD_BF16 : RAD_I8, n, i ? groups : k);
            void * dst = i ? static_cast<void *>(sw.data()) : static_cast<void *>(packed.data());
            check(halo_rad_relayout_i8_block(p, 5, 2+i, &enc, &i, &t, 1, dst, src.planes[i].data.size()) == 0,
                  "libhalo relayout failed");
        }
        std::printf("libhalo_pack_us=%.2f ", std::chrono::duration<double, std::micro>(clock_type::now()-start).count());
        w.upload(packed.data(), sw.data());

        q[0] = tensor(io.x.p, RAD_BF16, m, k);
        g[0] = q[1] = tensor(io.codes.p, RAD_I8, m, k);
        g[1] = q[2] = tensor(io.scales.p, RAD_F32, m, groups);
        g[2] = tensor(w.codes.p, RAD_I8, n, k);
        g[3] = tensor(w.scales.p, RAD_BF16, n, groups);
        g[4] = tensor(io.y.p, RAD_BF16, m, n);
        quant.p = gemm.p = p;
        quant.n_p = 6;
        gemm.n_p = 5;
        quant.t = q;
        gemm.t = g;
        quant.n_t = 3;
        gemm.n_t = 5;
        quant.world_size = gemm.world_size = 1;
    }

    void run(int index, hipStream_t stream) {
        g[2].data = w.codes.p + index*n*k;
        g[3].data = w.scales.p + index*n*groups;
        check(halo_rad_had_quant_act_i8g(&quant, stream) == 0, "libhalo quant");
        const int rc = m <= 64 ? halo_rad_gemm_i8a8_m16(&gemm, stream) : halo_rad_gemm_i8a8_tiled(&gemm, stream);
        check(rc == 0, "libhalo gemm");
        hip_check(hipGetLastError());
    }
};
#endif

template<typename Arm>
void validate(Arm & arm, const projection & cpu, const std::vector<float> & expected, hipStream_t stream, bool strict) {
    auto & io = arm.io;
    hip_check(hipMemsetAsync(io.y.p, 0xff, expected.size()*sizeof(bf), stream));
    hip_check(hipMemsetAsync(io.codes.p, 0x80, cpu.codes.size(), stream));
    hip_check(hipMemsetAsync(io.scales.p, 0xff, cpu.scales.size()*sizeof(float), stream));
    arm.run(0, stream);
    hip_check(hipStreamSynchronize(stream));
    auto codes = io.codes.get(cpu.codes.size());
    auto scales = io.scales.get(cpu.scales.size());
    auto y = io.y.get(expected.size());
    size_t bad = 0, qdiff = 0, sdiff = 0;
    for (size_t i = 0; i < codes.size(); ++i) {
        qdiff += codes[i] != cpu.codes[i];
    }
    for (size_t i = 0; i < scales.size(); ++i) {
        sdiff += scales[i] != cpu.scales[i];
    }
    double err = 0, norm = 0;
    for (size_t i = 0; i < y.size(); ++i) {
        const double delta = float(y[i])-expected[i];
        bad += delta != 0;
        err += delta*delta;
        norm += double(expected[i])*expected[i];
    }
    const double rel = std::sqrt(err/std::max(norm, 1e-30));
    std::printf("%s M=%d qdiff=%zu sdiff=%zu bf16diff=%zu/%zu rel_l2=%.9g\n",
                strict ? "native" : "libhalo", arm.m, qdiff, sdiff, bad, y.size(), rel);
    check(qdiff == 0 && sdiff == 0, "quantization mismatch");
    check(strict ? bad == 0 : rel <= 0.01, "projection mismatch");
}

#ifdef RAD1_M5_HALO
double median(std::vector<double> & v) {
    std::sort(v.begin(), v.end());
    return (v[v.size()/2-1] + v[v.size()/2])/2;
}

void benchmark(native & candidate, control & original, hipStream_t stream, int count) {
    hipEvent_t start{}, stop{};
    hip_check(hipEventCreate(&start));
    hip_check(hipEventCreate(&stop));
    constexpr int launches = 32;
    auto time = [&](auto & arm) {
        hip_check(hipEventRecord(start, stream));
        for (int j = 0; j < launches; ++j) {
            arm.run(j%count, stream);
        }
        hip_check(hipEventRecord(stop, stream));
        hip_check(hipEventSynchronize(stop));
        float ms = 0;
        hip_check(hipEventElapsedTime(&ms, start, stop));
        check(ms > 0, "unresolved device time");
        return 1000.0*ms/launches;
    };
    std::vector<double> a, b, ratio;
    for (int i = 0; i < 14; ++i) {
        double ta, tb;
        if (i%2 == 0) { ta = time(original); tb = time(candidate); }
        else          { tb = time(candidate); ta = time(original); }
        if (i >= 2) {
            a.push_back(ta);
            b.push_back(tb);
            ratio.push_back(ta/tb);
        }
    }
    hip_check(hipEventDestroy(start));
    hip_check(hipEventDestroy(stop));
    const auto middle = median(ratio);
    std::printf("HIP M=%d copies=%d launches=%d pairs=%zu libhalo_us=%.3f native_us=%.3f paired_ratio=%.3f min=%.3f max=%.3f\n",
                candidate.m, count, launches, a.size(), median(a), median(b), middle, ratio.front(), ratio.back());
}
#endif

void exercise(rad1_matrix & src, int m, hipStream_t stream) {
    check(m == 1 || m == 2 || (m > 0 && m%16 == 0), "unsupported GPU batch");
    const auto x = activations(m);
    std::vector<float> expected(m*n);
    projection cpu(src, m);
    cpu.run(x.data(), expected.data(), m);
    std::vector<bf> input(x.size());
    std::transform(x.begin(), x.end(), input.begin(), [](float v) { return bf(v); });
    buffers io(m);
    io.x.put(input.data(), input.size());
    native candidate(io, src, m);
    validate(candidate, cpu, expected, stream, true);
#ifdef RAD1_M5_HALO
    control original(io, src, m);
    validate(original, cpu, expected, stream, false);
    benchmark(candidate, original, stream, 1);
    benchmark(candidate, original, stream, copies);
#endif
}

} // namespace

int main(int argc, char ** argv) {
    try {
        check(argc == 2, "usage: test-rad1-mistral5-hip MODEL.rad");
        auto w = load(argv[1]);
        hipDeviceProp_t props{};
        hip_check(hipGetDeviceProperties(&props, 0));
        check(std::strncmp(props.gcnArchName, "gfx1151", 7) == 0 && props.warpSize == 32, "requires gfx1151 wave32");
        std::printf("RAD1 %s %s N=%zu K=%zu\n", w.name.c_str(), props.gcnArchName, n, k);
        hipStream_t stream{};
        hip_check(hipStreamCreate(&stream));
        for (int m : {1, 2, 16, 64, 128}) {
            exercise(w, m, stream);
        }
        hip_check(hipStreamDestroy(stream));
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "rad1-mistral5-hip: %s\n", e.what());
        return 1;
    }
}
