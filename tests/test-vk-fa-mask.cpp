// [TAG_VK_FA_FORCE_SCALAR] Change masked values while keeping the graph and all visible rows fixed.
#include "ggml-cpp.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {
constexpr int dim = 512;
constexpr int heads = 64;
constexpr int rows = 256;

void check(bool ok, const char * reason) {
    if (!ok) {
        throw std::runtime_error(reason);
    }
}

float sample(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return (int(x % 257) - 128)/128.0f;
}

template<class T>
void upload(ggml_tensor * t, const std::vector<T> & values) {
    const size_t size = values.size()*sizeof(T);
    check(ggml_nbytes(t) == size, "tensor size");
    ggml_backend_tensor_set(t, values.data(), 0, size);
    std::vector<T> copy(values.size());
    ggml_backend_tensor_get(t, copy.data(), 0, size);
    check(std::memcmp(copy.data(), values.data(), size) == 0, "input readback");
}

bool run(ggml_backend_t backend, int nt, bool alias) {
    ggml_context_ptr ctx(ggml_init({4u << 20, nullptr, true}));
    check(ctx != nullptr, "context");
    auto * q = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, dim, heads, nt, 1);
    auto * k = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, dim, 1, rows, 1);
    auto * v = alias ? k : ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, dim, 1, rows, 1);
    auto * m = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, rows, nt, 1, 1);
    auto * s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, heads);
    auto view = [&](ggml_tensor * t) { return ggml_permute(ctx.get(), t, 0, 2, 1, 3); };
    auto * out = ggml_flash_attn_ext(ctx.get(), view(q), view(k), view(v), m, 1.0f/std::sqrt(float(dim)), 0, 0);
    ggml_flash_attn_ext_set_sinks(out, s);
    ggml_flash_attn_ext_set_n_kv_max(out, 0);
    ggml_prec_set_acc(out, GGML_PREC_F32);
    check(ggml_backend_supports_op(backend, out), "unsupported attention");
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, out);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    check(buf && (out->src[1]->data == out->src[2]->data) == alias, "K/V allocation");

    const int visible = nt == 1 ? 9 : nt;
    std::vector<float> query(nt*heads*dim), sink(heads);
    std::vector<ggml_fp16_t> kv(rows*dim), mask(nt*rows, 0xfc00);
    for (size_t i = 0; i < query.size(); ++i) {
        query[i] = sample(uint32_t(i) + 73);
    }
    for (int h = 0; h < heads; ++h) {
        sink[h] = (h % 17 - 8)/8.0f;
    }
    for (int i = 0; i < visible*dim; ++i) {
        kv[i] = ggml_fp32_to_fp16(sample(0x100000u + i));
    }
    for (int t = 0; t < nt; ++t) {
        std::fill_n(mask.begin() + t*rows, nt == 1 ? visible : t + 1, 0);
    }
    upload(q, query);
    upload(s, sink);
    upload(m, mask);
    if (!alias) {
        upload(k, kv);
    }

    std::vector<float> output(query.size()), baseline;
    const size_t bytes = output.size()*sizeof(float);
    check(out->type == GGML_TYPE_F32 && ggml_nbytes(out) == bytes, "output size");
    auto compute = [&] {
        upload(v, kv);
        std::fill(output.begin(), output.end(), NAN);
        ggml_backend_tensor_set(out, output.data(), 0, bytes);
        check(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "compute");
        ggml_backend_synchronize(backend);
        ggml_backend_tensor_get(out, output.data(), 0, bytes);
        for (auto it = output.begin(); it != output.end(); it += dim) {
            check(std::all_of(it, it + dim, [](float x) { return std::isfinite(x); }) &&
                  *std::min_element(it, it + dim) < *std::max_element(it, it + dim), "invalid output");
        }
    };

    // The last +0 repeats the baseline. Only the unused part of the first 16 rows changes.
    constexpr std::array<ggml_fp16_t, 5> tail = { 0x0000, 0x8000, 0x3c00, 0xbc00, 0x0000 };
    bool ok = true;
    for (ggml_fp16_t bits : tail) {
        std::fill(kv.begin() + visible*dim, kv.begin() + 16*dim, bits);
        compute();
        if (baseline.empty()) {
            baseline = output;
            continue;
        }
        size_t changed = 0;
        float max_abs = 0;
        for (size_t i = 0; i < output.size(); ++i) {
            changed += std::memcmp(&output[i], &baseline[i], sizeof(float)) != 0;
            max_abs = std::max(max_abs, std::abs(output[i] - baseline[i]));
        }
        std::printf("queries=%d alias=%d tail=%04x changed=%zu max_abs=%.9g\n", nt, int(alias), unsigned(bits), changed, max_abs);
        ok &= changed == 0;
    }
    kv[0] = ggml_fp32_to_fp16(2.0f);
    compute();
    check(output != baseline, "visible row had no effect");
    return ok;
}
} // namespace

int main(int argc, char ** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s <backend name>\n", argc > 0 ? argv[0] : "test-vk-fa-mask");
        return 2;
    }
    try {
        ggml_backend_load_all();
        ggml_backend_ptr backend(ggml_backend_init_by_name(argv[1], nullptr));
        check(backend && std::strcmp(ggml_backend_dev_name(ggml_backend_get_device(backend.get())), argv[1]) == 0,
              "requested backend unavailable");
        bool ok = true;
        for (int nt : {8, 1}) {
            for (bool alias : {true, false}) {
                ok &= run(backend.get(), nt, alias);
            }
        }
        std::printf("%s backend=%s cases=4 checks=20\n", ok ? "PASS" : "FAIL", argv[1]);
        return ok ? 0 : 1;
    } catch (const std::exception & exc) {
        std::fprintf(stderr, "%s failed: %s\n", argv[0], exc.what());
        return 1;
    }
}
