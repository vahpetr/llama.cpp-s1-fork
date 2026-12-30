#pragma once

// [TAG_RAD1_CPU] A single CPU-only custom node for exercising a projection.
// Input and output are contiguous GGML F32 tensors. The callback owns or
// borrows the prepared weights for this test. Never serialize this graph.
#include "ggml-cpu.h"

#include <cstring>
#include <exception>
#include <functional>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

class rad1_graph {
    using operation = std::function<void(const float *, float *, size_t)>;
    operation kernel;
    std::exception_ptr failure;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx{nullptr, ggml_free};
    ggml_tensor * input;
    ggml_tensor * output;
    ggml_cgraph * graph;
    ggml_cplan plan;
    std::vector<uint8_t> work;

    static void compute(ggml_tensor * dst, int, int, void * userdata) noexcept {
        auto & self = *static_cast<rad1_graph *>(userdata);
        try {
            self.kernel(static_cast<const float *>(dst->src[0]->data),
                        static_cast<float *>(dst->data), size_t(dst->ne[1]));
        } catch (...) {
            self.failure = std::current_exception();
        }
    }

public:
    rad1_graph(size_t cols, size_t rows, size_t batch, operation op) : kernel(std::move(op)) {
        constexpr size_t limit = (64u << 20) / sizeof(float);
        if (!kernel || !batch || !cols || !rows || cols > limit / batch || rows > limit / batch) {
            throw std::invalid_argument("invalid RAD1 test graph dimensions or callback");
        }
        constexpr size_t nodes = 4;
        const size_t bytes = ggml_graph_overhead_custom(nodes, false) + 2 * ggml_tensor_overhead()
                           + (cols + rows) * batch * sizeof(float) + 2 * GGML_MEM_ALIGN;
        ctx.reset(ggml_init({bytes, nullptr, false}));
        if (!ctx) {
            throw std::bad_alloc();
        }
        input = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, int64_t(cols), int64_t(batch));
        output = ggml_custom_4d(ctx.get(), GGML_TYPE_F32, int64_t(rows), int64_t(batch), 1, 1,
                                &input, 1, compute, 1, this);
        graph = ggml_new_graph_custom(ctx.get(), nodes, false);
        ggml_build_forward_expand(graph, output);
        plan = ggml_graph_plan(graph, 1, nullptr);
        work.resize(plan.work_size);
        plan.work_data = work.data();
    }

    // The node's userdata points to this instance.
    rad1_graph(const rad1_graph &) = delete;
    rad1_graph & operator=(const rad1_graph &) = delete;

    // The returned buffer is overwritten on the next call.
    const float * run(const float * x) {
        if (!x) {
            throw std::invalid_argument("null RAD1 test input");
        }
        std::memcpy(input->data, x, ggml_nbytes(input));
        failure = nullptr;
        if (ggml_graph_compute(graph, &plan) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("GGML RAD1 CPU computation failed");
        }
        if (failure) {
            std::rethrow_exception(failure);
        }
        return static_cast<const float *>(output->data);
    }
};
