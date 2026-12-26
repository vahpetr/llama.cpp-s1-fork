#include "../src/llama-moe-banks.h"
#include "ggml-cpp.h"

#include <array>
#include <cstdio>
#include <numeric>

using namespace llama_moe_banks;

static void check(bool valid) {
    if (!valid) {
        throw std::runtime_error("unexpected bank result");
    }
}

template<typename F>
static void rejects(F f) {
    try {
        f();
    } catch (const std::runtime_error &) {
        return;
    }
    throw std::runtime_error("failure was expected");
}

static void test_layout() {
    check(parse_limit(nullptr) == 0 && parse_limit("0") == 0 && parse_limit("4294967292") == 4294967292ull);
    for (const char * bad : { "-1", "+1", " 4", "4096MiB", "18446744073709551616" }) {
        rejects([&] { parse_limit(bad); });
    }
    layout g = { 40, 384, 6, 0, 128, 4294967292ull, 88544638976ull, 0, { 5068800, 5068800, 6266880 } };
    check(cost(g, 684) == 11237068800ull && !cost(g, 685));
    auto p = plan(g);
    check(p.size() == 8);
    int slots = 0;
    uint64_t bytes = 0;
    for (int i = 0; i < 8; ++i) {
        check(p[i].first == i*5 && p[i].count == 5 && p[i].slots == 673 + (i < 5));
        slots += p[i].slots;
        bytes += cost(g, p[i].slots);
    }
    check(slots == 5389 && bytes <= g.budget);
    g.n_zero = 6;
    check(cost(g, 678) && !cost(g, 679));
    g.n_zero = 0;
    g.budget = cost(g, 684);
    p = plan(g);
    check(p.size() == 1 && p[0].slots == 684);
    g.limit = 4292812800ull - 1;
    check(!cost(g, 684) && cost(g, 683));
    g.limit = 4292812800ull;
    check(cost(g, 684) > 0);
    g.n_scalar = 1;
    check(plan(g).front().slots == 683);
    g.limit = UINT64_MAX;
    g.strides.push_back(UINT64_MAX);
    rejects([&] { plan(g); });
    g = { 3, 16, 6, 0, 128, 25*128, 49*3*128, 0, { 128, 128, 128 } };
    p = plan(g);
    check(p.size() == 3 && p[0].slots == 16 && p[1].slots == 15 && p[2].slots == 15);
    g = { 2, 8, 2, 0, 128, 384, 384*3, 0, { 128, 33, 100, sizeof(float) } };
    check(cost(g, 2) == 1024 && plan(g).front().slots == 2);
    g.budget = 1023;
    rejects([&] { plan(g); });
    g.budget = 1024;
    g.alignment = 127;
    rejects([&] { plan(g); });
    g.alignment = 128;
    g.n_layer = INT32_MAX;
    rejects([&] { plan(g); });
    g.n_layer = 1;
    g.n_scalar = UINT64_MAX;
    rejects([&] { plan(g); });
    printf("plans: 684/685, 5389 slots, spare and zero rows, scale padding, uneven split, errors OK\n");
}

// Real CPU buffers, no model. Route the same rows through a full tensor and
// the bank views. Write at both ends, overwrite, and leave the spare untouched.
static void test_data_path() {
    ggml_backend_load_all();
    auto * dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    check(dev != nullptr);
    rejects([&] { limit_for(dev, 4096); });
    ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
    check(backend != nullptr);
    auto reg = ggml_backend_dev_backend_reg(dev);
    auto set_threads = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
    if (set_threads) {
        set_threads(backend.get(), 1);
    }
    constexpr int width = 64, height = 16, experts = 8, active = 2, layers = 6;
    constexpr int stride = width*height*sizeof(float);
    const auto p = plan({ layers, experts, active, 0, 128, stride*6, stride*6*3*3, 0, { stride, stride, stride } });
    check(p.size() == 3);

    ggml_context_ptr ctx(ggml_init({ 2*1024*1024, nullptr, true }));
    check(ctx != nullptr);
    std::array<ggml_tensor *, layers> weights;
    std::array<ggml_tensor *, 3> banks;
    std::array<ggml_tensor *, 3> views;
    for (auto & t : weights) {
        t = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, width, height, experts);
    }
    for (size_t i = 0; i < p.size(); ++i) {
        check(p[i].slots == 5 && p[i].count == 2);
        banks[i] = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, width, height, p[i].slots + 1);
        views[i] = view(ctx.get(), banks[i]);
        check(views[i]->ne[2] == 5 && views[i]->nb[2] == stride);
    }
    auto * src_ids = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, active, 1);
    auto * dst_ids = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, active, 1);
    auto * x = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, width, 1, 1);
    std::array<ggml_tensor *, layers> ref;
    std::array<ggml_tensor *, 3> cached;
    auto * graph = ggml_new_graph_custom(ctx.get(), 64, false);
    for (int i = 0; i < layers; ++i) {
        ref[i] = ggml_mul_mat_id(ctx.get(), weights[i], x, src_ids);
        ggml_build_forward_expand(graph, ref[i]);
    }
    for (size_t i = 0; i < p.size(); ++i) {
        cached[i] = ggml_mul_mat_id(ctx.get(), views[i], x, dst_ids);
        check(ggml_backend_supports_op(backend.get(), cached[i]));
        ggml_build_forward_expand(graph, cached[i]);
    }
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()));
    check(buf != nullptr);
    ggml_backend_buffer_clear(buf.get(), 0);
    std::fill_n((float *) x->data, width, 1.0f);
    for (int il = 0; il < layers; ++il) {
        for (int e = 0; e < experts; ++e) {
            std::fill_n((float *) weights[il]->data + e*width*height, width*height, float(1 + il*experts + e));
        }
    }
    for (int rep : { 0, 1, 0 }) {
        const int32_t first = rep ? 0 : 6;
        const int32_t slot = rep ? 0 : 3;
        const int32_t src[] = { first + 1, first };
        const int32_t dst[] = { slot + 1, slot };
        ggml_backend_tensor_set(src_ids, src, 0, sizeof(src));
        ggml_backend_tensor_set(dst_ids, dst, 0, sizeof(dst));
        for (size_t i = 0; i < p.size(); ++i) {
            upload(backend.get(), banks[i], weights[p[i].first + rep], first, slot, active);
        }
        check(ggml_backend_graph_compute(backend.get(), graph) == GGML_STATUS_SUCCESS);
        for (size_t i = 0; i < p.size(); ++i) {
            const int il = p[i].first + rep;
            check(!std::memcmp(ref[il]->data, cached[i]->data, ggml_nbytes(cached[i])));
            check(((float *) cached[i]->data)[0] == width*(1 + il*experts + src[0]));
            const auto * spare = (float *) banks[i]->data + width*height*p[i].slots;
            check(std::all_of(spare, spare + width*height, [](float v) { return v == 0; }));
        }
    }
    puts("CPU: 3 banks, 6 layers, real uploads and MUL_MAT_ID at both ends OK");
}

int main() {
    test_layout();
    test_data_path();
}
