// [TAG_RAD1_CPU] DIAG. One Qwen3.8 Flash-Next expert. No routing or inference.
#include "rad1-qwen38.h"
#include "rad1-qwen38-vnni.h"
#include "rad1-graph.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace {
using namespace q38;

// Independent indexing: reconstruct every four-nibble window directly from
// the canonical bytes and compare to the device stream across tile/run seams.
floats decode(const rad1_matrix & m, const weights & w, const device_weights & d) {
    auto code = [](const bytes & p, size_t i) { return unsigned((p[i/2] >> (4*(i%2))) & 15); };
    const size_t n = w.rows, k = w.cols;
    const auto & src = m.planes[0].data;
    floats logical(n*k);
    for (size_t r = 0; r < n; ++r) {
        for (size_t c = 0; c < k; ++c) {
            const size_t i = r*k+c;
            if (w.gate) {
                unsigned direct = 0, stored = 0;
                for (unsigned j = 0; j < 4; ++j) {
                    const size_t row = (r/128)*128 + (r+128-j)%128;
                    direct |= code(src, row*k+c) << (j*4);
                    const size_t bit = (row/16*k+c)*16 + 15-row%16;
                    stored |= code(d.codes, bit) << (j*4);
                }
                require(direct == stored, "trellis state mismatch");
                require(uint8_t(w.narrow[i]) == m.planes[2].data[direct], "trellis lookup mismatch");
                logical[i] = w.narrow[i] * (w.scales[r] * w.scales[n+c/128]);
            } else {
                const unsigned nib = code(src, i);
                require(nib == ((d.codes[(i/8)*4+i%4] >> (i%8 < 4 ? 0 : 4)) & 15u), "down code mismatch");
                float table;
                std::memcpy(&table, m.planes[3].data.data()+nib*4, 4);
                require(w.wide[i] == table*8, "down level mismatch");
                logical[i] = w.wide[i] * w.scales[i/64];
            }
        }
        for (size_t c = 0; c < k; c += 128) {
            fwht(logical.data() + r*k+c);
        }
    }
#ifdef RAD1_QWEN38_UPSTREAM
    const auto donor = upstream_decode(m);
    require(!std::memcmp(donor.data(), logical.data(), logical.size()*4), "decoded FP32 weights differ");
    std::printf("donor-decoder weight_bits_equal=%zu ", logical.size());
#endif
    std::printf("codes_equal=%zu plane=%s\n", logical.size(), w.gate ? "gate_up" : "down");
    return logical;
}

double rel(const float * a, const float * b, size_t n) {
    double ref = 0, err = 0;
    for (size_t i = 0; i < n; ++i) {
        const double delta = double(a[i]) - b[i];
        ref += double(b[i])*b[i];
        err += delta*delta;
    }
    return std::sqrt(err / std::max(ref, 1.e-30));
}

// Exercise the exact same inputs as the HIP probe, even on a CPU-only host.
void check_wave(const weights & w) {
    for (int test = 0; test < 3; ++test) {
        const auto x = hip_input(w.cols, test);
        activations a;
        a.quantize(x.data(), x.size());
        floats cpu(w.rows);
        w.project(a, cpu.data(), 1, false);
        auto folded = trellis_wave(w, a, true);
        auto direct = trellis_wave(w, a, false);
        const double before = rel(folded.data(), cpu.data(), w.rows);
        const double after = rel(direct.data(), cpu.data(), w.rows);
        round_bf16(folded);
        round_bf16(direct);
        const double old_bf = rel(folded.data(), cpu.data(), w.rows);
        const double new_bf = rel(direct.data(), cpu.data(), w.rows);
        std::printf("wave case=%d control/direct fp32_rel_rms=%.8g/%.8g bf16_rel_rms=%.8g/%.8g "
                    "control_vs_f32_gate=%s\n", test, before, after, old_bf, new_bf, old_bf <= 0.02 ? "PASS" : "FAIL");
        require(after <= 1.e-4 && new_bf <= 0.02, "unbiased trellis CPU drift");
    }
}

void check(const weights & w, const floats & logical, const activations & a,
           const float * y, size_t batch) {
    const auto x = a.logical();
    floats expected(w.rows*batch);
    double max_err = 0;
    for (size_t i = 0; i < expected.size(); ++i) {
        const auto * row = logical.data() + i%w.rows*w.cols;
        const auto * act = x.data() + i/w.rows*w.cols;
        double dot = 0, abs_sum = 0;
        for (size_t j = 0; j < w.cols; ++j) {
            const double term = double(row[j])*act[j];
            dot += term;
            abs_sum += std::abs(term);
        }
        expected[i] = float(dot);
        const double err = std::abs(y[i]-dot);
        require(err <= 1.e-5 + 2.e-5*abs_sum, "logical FP32 dot mismatch");
        max_err = std::max(max_err, err);
    }
    const double rms = rel(y, expected.data(), expected.size());
    require(rms <= 1.e-4, "logical projection RMS");
    std::printf("%s batch=%zu logical_max_abs=%.8g logical_rel_rms=%.8g\n",
                w.gate ? "gate_up" : "down", batch, max_err, rms);
}

template<class A, class B>
void paired(const char * title, A a, B b, int repeats = 4) {
    auto us = [=](auto fn) {
        const auto t = std::chrono::steady_clock::now();
        for (int i = 0; i < repeats; ++i) {
            fn();
        }
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now()-t).count()/repeats;
    };
    double x[7], y[7], ratio[7];
    a();
    b();
    for (int i = 0; i < 7; ++i) {
        if (i%2) {
            y[i] = us(b);
            x[i] = us(a);
        } else {
            x[i] = us(a);
            y[i] = us(b);
        }
        ratio[i] = x[i]/y[i];
    }
    std::sort(x, x+7);
    std::sort(y, y+7);
    std::sort(ratio, ratio+7);
    std::printf("%s median_us=%.2f/%.2f ratio=%.3f min=%.3f max=%.3f\n",
                title, x[3], y[3], ratio[3], ratio[0], ratio[6]);
}

void run(const char * path, bool bench) {
    const auto m = load(path);
    const weights gu(m[0]), dn(m[1]), tail(m[1], true);
    const tiled_weights fast_gu(gu), fast_dn(dn), fast_tail(tail);
    const device_weights gd(m[0]), dd(m[1]);
    const auto gl = decode(m[0], gu, gd), dl = decode(m[1], dn, dd);
    check_wave(gu);
    std::printf("avx2=%d exact_bytes=%zu tail_bytes=%zu device_bytes=%zu\n", avx2(), gu.size()+dn.size(),
                gu.size()+tail.size(), gd.codes.size()+gd.scales.size()+dd.codes.size()+dd.scales.size());
    std::printf("vnni=%d cached_exact_bytes=%zu cached_tail_bytes=%zu\n", tiled_weights::available(),
                fast_gu.size()+fast_dn.size(), fast_gu.size()+fast_tail.size());
    std::puts("Hot projections, one expert. Tail uses approximate W4NL, exact uses the original levels.");
    if (bench) {
        paired("pack_device/pack_cached_tail", [&] { device_weights g(m[0]), d(m[1]); },
               [&] { weights g(m[0]), d(m[1], true); tiled_weights tg(g), td(d); }, 1);
        paired("pack_row_exact/pack_cached_exact", [&] { weights g(m[0]), d(m[1]); },
               [&] { weights g(m[0]), d(m[1]); tiled_weights tg(g), td(d); }, 1);
    }
    for (size_t batch : {1, 4, 16}) {
        floats x(gu.cols*batch), mid(dn.cols*batch), y(dn.rows*batch), scratch(gu.rows*batch);
        uint32_t seed = 0x3801;
        for (size_t i = 0; i < x.size(); ++i) {
            seed = seed * 1664525u + 1013904223u;
            // Pseudorandom, zero, signed extremes, seam impulse, then random again.
            const size_t b = i/gu.cols;
            x[i] = b == 1 ? 0 : b == 2 ? (i%2 ? 3.f : -3.f) : b == 3 ? float(i%128 == 127)
                 : float(int(seed >> 16)-32768) / 32768;
        }
        activations a, t;
        rad1_graph gate(gu.cols, gu.rows, batch, [&](const float * in, float * out, size_t b) {
            a.quantize(in, b*gu.cols);
            fast_gu.project(a, out, b);
        });
        rad1_graph down(dn.cols, dn.rows, batch, [&](const float * in, float * out, size_t b) {
            t.quantize(in, b*dn.cols);
            fast_dn.project(t, out, b);
        });
        const float * g = gate.run(x.data());
        silu_up(g, mid.data(), dn.cols, batch);
        const float * d = down.run(mid.data());
        fast_gu.project(a, scratch.data(), batch, true);
        fast_dn.project(t, y.data(), batch, true);
        gu.project(a, scratch.data(), batch, true, true);
        dn.project(t, y.data(), batch, true, true);
        require(std::equal(scratch.begin(), scratch.end(), g) && std::equal(y.begin(), y.end(), d),
                "GGML projection mismatch");
        check(gu, gl, a, g, batch);
        check(dn, dl, t, d, batch);
        fast_tail.project(t, y.data(), batch, true);
        std::printf("tail_vs_exact_rel_rms=%.8g\n", rel(y.data(), d, y.size()));
#ifdef RAD1_QWEN38_UPSTREAM
        floats rg(scratch.size()), rd(y.size());
        auto ref_gu = [&] { upstream_project(gd, true, gu.rows, gu.cols, a, rg.data(), batch); };
        auto ref_dn = [&] { upstream_project(dd, false, dn.rows, dn.cols, t, rd.data(), batch); };
        ref_gu();
        ref_dn();
        const double eg = rel(g, rg.data(), rg.size()), ed = rel(y.data(), rd.data(), rd.size());
        std::printf("donor_avx2_rel_rms gu=%.8g down=%.8g\n", eg, ed);
        require(eg <= 1.e-4 && ed <= 1.e-4, "CPU tail projection mismatch");
        if (bench) {
            paired("donor_gu/cached_gu", ref_gu, [&] { fast_gu.project(a, scratch.data(), batch); });
            paired("donor_dn/cached_tail_dn", ref_dn, [&] { fast_tail.project(t, y.data(), batch); });
        }
#endif
        if (bench) {
            paired("generic_gu/fast_gu", [&] { gu.project(a, scratch.data(), batch, false); },
                   [&] { fast_gu.project(a, scratch.data(), batch); });
            paired("generic_dn/fast_dn_exact", [&] { dn.project(t, y.data(), batch, false); },
                   [&] { fast_dn.project(t, y.data(), batch); });
            paired("cached_projections/ggml_exact_with_activation", [&] {
                fast_gu.project(a, scratch.data(), batch);
                fast_dn.project(t, y.data(), batch);
            }, [&] {
                silu_up(gate.run(x.data()), mid.data(), dn.cols, batch);
                down.run(mid.data());
            });
        }
    }
}
} // namespace

int main(int argc, char ** argv) {
    try {
        const bool bench = argc > 1 && !std::strcmp(argv[1], "--bench");
        if (argc > 2+int(bench)) {
            std::fprintf(stderr, "usage: test-rad1-qwen38 [--bench] [FILE]\n");
            return 2;
        }
        run(argc > 1+int(bench) ? argv[1+int(bench)] : nullptr, bench);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "Qwen3.8 expert: %s\n", e.what());
        return 1;
    }
}
