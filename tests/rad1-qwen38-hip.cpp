// [TAG_RAD1_CPU] Test-only HIP harness. One selected expert, no server.
#include "rad1-qwen38.h"
#include "rad1-qwen38-hip.h"

#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace {
using namespace q38;
using launch = void (*)(q38_args);

void ok(hipError_t status) {
    if (status != hipSuccess) {
        throw std::runtime_error(hipGetErrorString(status));
    }
}

struct buffers {
    std::vector<void *> ptrs;
    template<class T> T * upload(const T * data, size_t count) {
        void * p = nullptr;
        ok(hipMalloc(&p, count*sizeof(T)));
        ptrs.push_back(p);
        ok(hipMemcpy(p, data, count*sizeof(T), hipMemcpyHostToDevice));
        return static_cast<T *>(p);
    }
    ~buffers() {
        for (void * p : ptrs) {
            (void)hipFree(p);
        }
    }
};

struct events {
    hipEvent_t begin{}, end{};
    events() {
        ok(hipEventCreate(&begin));
        ok(hipEventCreate(&end));
    }
    ~events() {
        (void)hipEventDestroy(begin);
        (void)hipEventDestroy(end);
    }
    double measure(launch fn, q38_args v) {
        ok(hipEventRecord(begin));
        for (int i = 0; i < 128; ++i) {
            fn(v);
        }
        ok(hipGetLastError());
        ok(hipEventRecord(end));
        ok(hipEventSynchronize(end));
        float ms;
        ok(hipEventElapsedTime(&ms, begin, end));
        return 1000.*ms/128;
    }
};

void bench(launch native, launch donor, q38_args v) {
    events timer;
    timer.measure(native, v);
    timer.measure(donor, v);
    double x[7], y[7], ratio[7];
    for (int i = 0; i < 7; ++i) {
        if (i%2) {
            y[i] = timer.measure(native, v);
            x[i] = timer.measure(donor, v);
        } else {
            x[i] = timer.measure(donor, v);
            y[i] = timer.measure(native, v);
        }
        ratio[i] = x[i]/y[i];
    }
    std::sort(x, x+7);
    std::sort(y, y+7);
    std::sort(ratio, ratio+7);
    std::printf("HIP donor/native median_us=%.4f/%.4f ratio=%.4f min=%.4f max=%.4f\n",
                x[3], y[3], ratio[3], ratio[0], ratio[6]);
}

double relative_rms(const floats & out, const floats & ref) {
    double d = 0, s = 0;
    for (size_t i = 0; i < out.size(); ++i) {
        d += (out[i]-ref[i]) * (out[i]-ref[i]);
        s += ref[i] * ref[i];
    }
    return std::sqrt(d/std::max(s, 1.e-30));
}

floats exercise(const weights & w, const device_weights & d, const floats & x, int test, bool control) {
    buffers buf;
    activations a;
    a.quantize(x.data(), x.size());
    const auto * codes = buf.upload(d.codes.data(), d.codes.size());
    const auto * scales = buf.upload(d.scales.data(), d.scales.size());
    const void * tables[] = {codes, scales};
    const int32_t route[] = {0, 0, 1};
    std::vector<uint16_t> result(w.rows, 0xffff);
    const q38_args v{codes, scales, buf.upload(a.codes.data(), a.codes.size()),
                     buf.upload(a.scales.data(), a.scales.size()), buf.upload(result.data(), w.rows),
                     buf.upload(tables, 2), buf.upload(route, 3)};
    const launch native = w.gate ? (control ? q38_gu_control : q38_gu) : q38_dn;
    auto run = [&](launch fn, std::vector<uint16_t> & dst) {
        ok(hipMemset(v.y, 0xff, w.rows*2));
        fn(v);
        ok(hipGetLastError());
        ok(hipMemcpy(dst.data(), v.y, w.rows*2, hipMemcpyDeviceToHost));
    };
    run(native, result);
    floats cpu(w.rows), out(w.rows);
    w.project(a, cpu.data(), 1, true);
    for (size_t i = 0; i < w.rows; ++i) {
        const uint32_t bits = uint32_t(result[i]) << 16;
        std::memcpy(&out[i], &bits, 4);
        require(std::isfinite(out[i]), "HIP output nonfinite or unwritten");
    }
    const double rms = relative_rms(out, cpu);
    const double limit = w.gate ? 0.02 : 0.005;
    std::printf("case=%d %s mode=%s cpu_f32_rel_rms=%.8g rows=%zu original_f32_gate=%s\n",
                test, w.gate ? "gate_up" : "down", control ? "control" : "direct", rms, w.rows,
                rms <= limit ? "PASS" : "FAIL");
    if (w.gate) {
        auto expected = trellis_wave(w, a, control);
        const double wave_rms = relative_rms(out, expected);
        round_bf16(expected);
        require(!std::memcmp(expected.data(), out.data(), w.rows*4), "CPU wave BF16 mismatch");
        std::printf("cpu_wave_rel_rms=%.8g cpu_wave_bf16_mismatches=0\n", wave_rms);
        require(wave_rms <= limit, "wave F32 arithmetic drift");
    }
#ifdef Q38_HALO
    const launch donor = w.gate ? q38_donor_gu : q38_donor_dn;
    std::vector<uint16_t> other(w.rows);
    run(donor, other);
    size_t errors = 0;
    for (size_t i = 0; i < w.rows; ++i) {
        errors += result[i] != other[i];
    }
    if (w.gate && !control) {
        // The corrected arithmetic must agree with the unbiased CPU waveform.
        // Count its differences from libhalo separately from the parity test.
        std::printf("direct_vs_donor_bf16_differences=%zu\n", errors);
    } else {
        std::printf("donor_bf16_mismatches=%zu\n", errors);
        require(!errors, "libhalo BF16 mismatch");
    }
#endif
    // The biased control is a reproducer of a known donor error, never a
    // candidate. Evaluate the original thresholds on every candidate result.
    if (!w.gate || !control) {
        require(rms <= limit, "CPU reference drift");
    }
#ifdef Q38_HALO
    bench(native, donor, v);
#endif
    return out;
}

void run(const char * path) {
    const auto m = load(path);
    hipDeviceProp_t prop{};
    ok(hipGetDeviceProperties(&prop, 0));
    require(!std::strncmp(prop.gcnArchName, "gfx1151", 7) && prop.warpSize == 32, "need gfx1151 wave32");
    const weights gu(m[0]), dn(m[1]);
    const device_weights gd(m[0]), dd(m[1]);
    for (int i = 0; i < 3; ++i) {
        const auto x = hip_input(gu.cols, i);
        floats mid(dn.cols);
        for (bool control : {true, false}) {
            const auto g = exercise(gu, gd, x, i, control);
            silu_up(g.data(), mid.data(), dn.cols, 1);
            exercise(dn, dd, mid, i, control);
        }
    }
}
} // namespace

int main(int argc, char ** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: test-rad1-qwen38-hip MODEL\n");
        return 2;
    }
    try {
        run(argv[1]);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "Qwen3.8 HIP expert: %s\n", e.what());
        return 1;
    }
}
