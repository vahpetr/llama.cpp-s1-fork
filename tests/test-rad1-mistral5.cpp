// [TAG_RAD1_CPU] Mistral 5 Nano, one GDP output projection. No inference service.
#include "rad1-graph.h"
#include "rad1-mistral5-fixture.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <optional>

#ifdef RAD1_M5_REFERENCE
#include "avx_isa.h"
#include "rad_plugin.h"
#include "ref_ops.h"
extern "C" int avx_had_quant_act_i8g_v3(const RadArgs *, RadStream);
extern "C" int avx_gemm_nt_q_v3(const RadArgs *, RadStream);
#endif

namespace {

using namespace rad1_m5;

void check(bool ok, const char * reason) {
    if (!ok) {
        throw std::runtime_error(reason);
    }
}

template<typename F>
double us(F fn) {
    const auto start = std::chrono::steady_clock::now();
    fn();
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now()-start).count();
}

template<typename T>
void exact(const T * expected, const T * got, size_t count, const char * what) {
    for (size_t i = 0; i < count; ++i) {
        if (std::memcmp(&expected[i], &got[i], sizeof(T)) != 0) {
            std::fprintf(stderr, "%s[%zu] expected %.9g, got %.9g\n", what, i, double(expected[i]), double(got[i]));
            throw std::runtime_error("GDP bit mismatch");
        }
    }
}

#ifdef RAD1_M5_REFERENCE
// Optional offline oracle. Only the comparison script links pinned, unmodified
// Radiance functions. The CMake target has no Radiance dependency.
struct upstream {
    std::vector<uint16_t> x, y;
    std::vector<int8_t> codes;
    std::vector<float> scales, sums;
    RadTensor q[3], g[5];
    RadParam qp[2], gp[5];
    RadArgs quant{}, gemm{};

    static RadTensor tensor(void * ptr, uint32_t type, size_t rows, size_t cols) {
        RadTensor t{};
        t.data = ptr;
        t.dtype = type;
        t.rank = 2;
        t.shape[0] = rows;
        t.shape[1] = cols;
        rad_tensor_pack(&t);
        return t;
    }

    upstream(rad1_matrix & w, const float * in, size_t m)
        : x(m*k), y(m*n), codes(m*k), scales(m*groups), sums(m*n) {
        std::transform(in, in + x.size(), x.begin(), rad_f32_to_bf16);
        q[0] = tensor(x.data(), RAD_BF16, m, k);
        q[1] = tensor(codes.data(), RAD_I8, m, k);
        q[2] = tensor(scales.data(), RAD_F32, m, groups);
        qp[0] = RAD_INT("n", k);
        qp[1] = RAD_INT("group", group);
        quant.t = q;
        quant.n_t = 3;
        quant.p = qp;
        quant.n_p = 2;
        quant.world_size = 1;
        g[0] = q[1];
        g[1] = q[2];
        g[2] = tensor(w.planes[0].data.data(), RAD_I8, n, k);
        g[3] = tensor(w.planes[1].data.data(), RAD_BF16, n, groups);
        g[4] = tensor(y.data(), RAD_BF16, m, n);
        gp[0] = RAD_INT("M", m);
        gp[1] = RAD_INT("N", n);
        gp[2] = RAD_INT("K", k);
        gp[3] = RAD_INT("group", group);
        gp[4] = RAD_STR("dtype", "i8a8h");
        gemm.t = g;
        gemm.n_t = 5;
        gemm.p = gp;
        gemm.n_p = 5;
        gemm.world_size = 1;
    }

    void reference() {
        check(ref_had_quant_act_i8g(&quant, nullptr) == 0, "libref quant");
        check(ref_gemm_nt_q(&gemm, nullptr) == 0, "libref BF16");
        const auto out = g[4];
        g[4] = tensor(sums.data(), RAD_F32, x.size()/k, n);
        check(ref_gemm_nt_q(&gemm, nullptr) == 0, "libref FP32");
        g[4] = out;
    }

    void fast() {
        check(avx_had_quant_act_i8g_v3(&quant, nullptr) == 0, "libavx quant");
        check(avx_gemm_nt_q_v3(&gemm, nullptr) == 0, "libavx BF16");
    }
};

double median(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    return (samples[(samples.size()-1)/2] + samples[samples.size()/2])/2;
}

void compare(rad1_matrix & w, projection & cpu, rad1_graph & graph, const float * x, size_t m) {
    upstream rad(w, x, m);
    rad.reference();
    const float * out = graph.run(x);
    exact(rad.codes.data(), cpu.codes.data(), m*k, "libref codes");
    exact(rad.scales.data(), cpu.scales.data(), m*groups, "libref scales");
    exact(rad.sums.data(), cpu.sums.data(), m*n, "libref FP32");
    std::vector<float> expected(rad.y.size());
    std::transform(rad.y.begin(), rad.y.end(), expected.begin(), rad_bf16_to_f32);
    exact(expected.data(), out, m*n, "libref BF16");
    std::printf("libref M=%zu exact codes=%zu scales=%zu FP32=%zu BF16=%zu\n", m, m*k, m*groups, m*n, m*n);

    if (avx_isa_detect() != AVX_LEVEL_AVX512) {
        std::puts("libavx v3 unavailable, performance comparison skipped");
        return;
    }
    rad.fast();
    exact(rad.codes.data(), cpu.codes.data(), m*k, "libavx codes");
    exact(rad.scales.data(), cpu.scales.data(), m*groups, "libavx scales");
    // Upstream libavx is built with contraction permitted. It is the timing
    // comparator. The independent libref check above must stay bit-exact.
    double err = 0, norm = 0;
    size_t differences = 0;
    for (size_t i = 0; i < m*n; ++i) {
        const double delta = rad_bf16_to_f32(rad.y[i])-expected[i];
        differences += delta != 0;
        err += delta*delta;
        norm += double(expected[i])*expected[i];
    }
    const double rel = std::sqrt(err/std::max(norm, 1e-30));
    std::printf("libavx v3 BF16 differences=%zu rel_l2=%.9g\n", differences, rel);
    check(rel <= 0.01, "libavx relative L2 over 1%");
    // Both arms start with resident memory. libavx owns any repacking it does
    // internally. Also time a new native pack on every run to expose the cost
    // of a projection without weight reuse. Both GGML plans are built once.
    std::optional<projection> fresh;
    rad1_graph cold(k, n, m, [&](const float * in, float * dst, size_t rows) {
        fresh.emplace(w, rows);
        fresh->run(in, dst, rows);
    });
    std::vector<double> avx, ggml, ratios, repack, full_ratios;
    for (int i = 0; i < 14; ++i) {
        const auto a = [&] { return us([&] { rad.fast(); }); };
        const auto b = [&] { return us([&] { graph.run(x); }); };
        const auto c = [&] { return us([&] { cold.run(x); }); };
        double ta, tb, tc;
        if (i%2 == 0) { ta = a(); tb = b(); tc = c(); }
        else          { tc = c(); tb = b(); ta = a(); }
        if (i >= 2) {
            avx.push_back(ta);
            ggml.push_back(tb);
            ratios.push_back(ta/tb);
            repack.push_back(tc);
            full_ratios.push_back(ta/tc);
        }
    }
    exact(expected.data(), graph.run(x), m*n, "post-benchmark output");
    exact(expected.data(), cold.run(x), m*n, "post-repack output");
    std::printf("M=%zu pairs=%zu libavx_us=%.2f ggml_us=%.2f paired_ratio=%.3f min=%.3f max=%.3f\n",
                m, ratios.size(), median(avx), median(ggml), median(ratios),
                *std::min_element(ratios.begin(), ratios.end()), *std::max_element(ratios.begin(), ratios.end()));
    std::printf("M=%zu ggml_including_repack_us=%.2f paired_ratio_including_repack=%.3f\n",
                m, median(repack), median(full_ratios));
}
#endif

void exercise(rad1_matrix & w, size_t m) {
    const auto x = activations(m);
    std::vector<float> y(m*n);
    const auto start = std::chrono::steady_clock::now();
    projection cpu(w, m);
    const double pack = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now()-start).count();
    rad1_graph graph(k, n, m, [&](const float * in, float * out, size_t rows) {
        cpu.run(in, out, rows);
    });
    const float * result = nullptr;
    const double first = us([&] { result = graph.run(x.data()); });
    projection scalar(w, m, false);
    scalar.run(x.data(), y.data(), m);
    exact(scalar.sums.data(), cpu.sums.data(), m*n, "scalar FP32");
    exact(y.data(), result, m*n, "scalar BF16");
    check(cpu.scales[0] == 1 && cpu.scales[1] == 1 && cpu.scales[2] == 1.0f/127, "wrong rotation scale");
    for (size_t j = 0; j < group; ++j) {
        check(cpu.codes[j] == (j%2 == 0 ? 127 : 0), "round-to-even error");
        check(cpu.codes[group+j] == 0 && cpu.codes[2*group+j] == -127, "group boundary error");
    }
    for (float v : y) {
        check(std::isfinite(v), "nonfinite GDP result");
    }
    std::printf("M=%zu N=%zu K=%zu cpu=%s pack_us=%.2f first_graph_us=%.2f scalar_check=pass\n",
                m, n, k, cpu.vnni ? "avx512vnni" : "scalar", pack, first);
#ifdef RAD1_M5_REFERENCE
    compare(w, cpu, graph, x.data(), m);
#endif
}

void synthetic() {
    rad1_matrix w{};
    w.name = weight_name;
    w.rows = n;
    w.cols = k;
    w.scheme = "affine";
    w.transform = "fwht128";
    w.planes = {{"codes", 8, 0, 1, 1, 0, 0, 0, {}}, {"scale", 3, 0, 1, group, 0, 0, 0, {}}};
    auto & bytes = w.planes[0].data;
    auto & scales = w.planes[1].data;
    bytes.resize(n*k);
    scales.resize(n*groups*2);
    for (size_t i = 0; i < bytes.size(); ++i) {
        bytes[i] = uint8_t(i*73 + i/k);
    }
    for (size_t i = 0; i < n*groups; ++i) {
        scales[2*i] = uint8_t(i*7);
        scales[2*i+1] = 0x39;
    }
    // A known signed extremum: one weight at the negative impulse.
    std::fill_n(bytes.begin(), k, 0);
    bytes[2*group] = 128;
    scales[4] = 0x80;
    scales[5] = 0x3f;
    exercise(w, 1);
    exercise(w, 15); // 8+4+2+1 tiles
    projection p(w, 1);
    std::vector<float> y(n);
    p.run(activations(1).data(), y.data(), 1);
    check(y[0] == 128, "signed -128 weight");
    auto reject = [&] {
        try {
            projection invalid(w, 1);
        } catch (const std::invalid_argument &) {
            return;
        }
        throw std::runtime_error("invalid fixture accepted");
    };
    w.transform.clear();
    reject();
    w.transform = "fwht128";
    w.planes[1].bc = 256;
    reject();
    w.planes[1].bc = group;
    scales.pop_back();
    reject();
}

} // namespace

int main(int argc, char ** argv) {
    try {
        if (argc == 1) {
            synthetic();
        } else if (argc == 2) {
            auto w = load(argv[1]);
            std::printf("RAD1 %s enc=%u codes_off=%llu scales_off=%llu\n", w.name.c_str(), w.enc,
                        (unsigned long long) w.planes.at(0).offset, (unsigned long long) w.planes.at(1).offset);
            for (size_t batch : {1, 2, 16, 64}) {
                exercise(w, batch);
            }
        } else {
            throw std::runtime_error("usage: test-rad1-mistral5 [MODEL.rad]");
        }
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "rad1-mistral5: %s\n", e.what());
        return 1;
    }
}
