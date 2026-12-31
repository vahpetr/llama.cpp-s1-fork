// [TAG_RAD1_MX4] The CPU test uses synthetic bytes. Real planes and GPU execution
// require explicit arguments. --plan validates the file without opening a device.
#include "ggml-cpp.h"
#include "ggml-cpu.h"
#ifdef RAD1_M5_HIP
#include "ggml-cuda.h"
#endif
#include "rad1-mistral5-blocks.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using row = std::vector<float>;
using std::string;
constexpr size_t graph_cap = 8u << 20;
constexpr size_t weight_bytes = 768*4096/32*17;

void require(bool ok, const string & what) {
    if (!ok) {
        throw std::runtime_error(what);
    }
}

row activations(size_t k, size_t batch) {
    row x(k*batch);
    for (size_t j = 0; j < x.size(); ++j) {
        x[j] = float(int((j*37 + j/3 + 13*(j/k))%227)-113)/128;
    }
    // A zero block and E4M3FN ties, including the subnormal/normal boundary.
    std::fill_n(x.begin(), 32, 0.f);
    x[32] = 448;
    x[33] = -1.0625f;
    x[34] = 1.1875f;
    x[35] = 15.f/1024;
    x[36] = -1.f/1024;
    return x;
}

row reference(const rad1_matrix & w, const row & x) {
    row result;
    for (size_t at = 0; at < x.size(); at += w.cols) {
        const auto one = rad1_m5::mx4_reference(row(x.begin()+at, x.begin()+at+w.cols), w);
        result.insert(result.end(), one.begin(), one.end());
    }
    return result;
}

void check_graph(ggml_backend_t be, ggml_backend_t cpu, bool scheduled,
                 const rad1_matrix & w, const row & x, const row & expected) {
    ggml_context_ptr weights(ggml_init({2*ggml_tensor_overhead(), nullptr, true}));
    ggml_context_ptr ctx(ggml_init({4*ggml_tensor_overhead()+ggml_graph_overhead_custom(16,false), nullptr, true}));
    require(weights && ctx, "context");
    auto * codes = ggml_new_tensor_2d(weights.get(), GGML_TYPE_I8, w.cols/2, w.rows);
    auto * scales = ggml_new_tensor_2d(weights.get(), GGML_TYPE_I8, w.cols/32, w.rows);
    ggml_backend_buffer_ptr planes(ggml_backend_alloc_ctx_tensors(weights.get(), be));
    require(planes && ggml_backend_buffer_get_size(planes.get()) <= graph_cap, "plane allocation");
    ggml_backend_buffer_set_usage(planes.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_tensor_set(codes, w.planes[0].data.data(), 0, ggml_nbytes(codes));
    ggml_backend_tensor_set(scales, w.planes[1].data.data(), 0, ggml_nbytes(scales));

    auto * input = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, w.cols, x.size()/w.cols);
    ggml_set_input(input);
    auto * y = ggml_rad1_mx4_mul_mat(ctx.get(), codes, scales, input);
    require(y && ggml_backend_supports_op(be, y) && ggml_nbytes(y) == expected.size()*sizeof(float),
            "unsupported RAD1 projection");
    ggml_tensor bad = *y;
    bad.ne[0]--;
    require(!ggml_backend_supports_op(be, &bad), "accepted malformed output");
    auto * neg = ggml_scale(ctx.get(), y, -1.0f);
    require(ggml_backend_supports_op(be, neg), "cannot compose with scale");
    ggml_set_output(y);
    ggml_set_output(neg);
    auto * graph = ggml_new_graph_custom(ctx.get(), 16, false);
    ggml_build_forward_expand(graph, neg);

    ggml_backend_sched_ptr sched;
    ggml_backend_buffer_ptr buffer;
    size_t bytes = ggml_backend_buffer_get_size(planes.get());
    if (scheduled) {
        // Only the two plane tensors have assigned storage. Let the scheduler
        // place both nodes and transfer the host input if necessary.
        ggml_backend_t backends[] = {be, cpu};
        sched.reset(ggml_backend_sched_new(backends, nullptr, be == cpu ? 1 : 2, 64, false, false));
        require(sched && ggml_backend_sched_alloc_graph(sched.get(), graph), "scheduler allocation");
        require(ggml_backend_sched_get_tensor_backend(sched.get(), y) == be &&
                ggml_backend_sched_get_tensor_backend(sched.get(), neg) == be, "unexpected backend fallback");
        bytes += ggml_backend_sched_get_buffer_size(sched.get(), be);
        if (be != cpu) {
            bytes += ggml_backend_sched_get_buffer_size(sched.get(), cpu);
        }
    } else {
        buffer.reset(ggml_backend_alloc_ctx_tensors(ctx.get(), be));
        require(buffer != nullptr, "graph allocation");
        bytes += ggml_backend_buffer_get_size(buffer.get());
    }
    require(bytes <= graph_cap, "graph storage cap");
    ggml_backend_tensor_set(input, x.data(), 0, ggml_nbytes(input));
    const auto status = scheduled ? ggml_backend_sched_graph_compute(sched.get(), graph) :
                                    ggml_backend_graph_compute(be, graph);
    require(status == GGML_STATUS_SUCCESS, "graph compute");

    row actual(expected.size()), composed(expected.size());
    ggml_backend_tensor_get(y, actual.data(), 0, ggml_nbytes(y));
    ggml_backend_tensor_get(neg, composed.data(), 0, ggml_nbytes(neg));
    for (size_t i = 0; i < expected.size(); ++i) {
        if (std::isnan(expected[i])) {
            require(std::isnan(actual[i]) && std::isnan(composed[i]), "missing NaN");
        } else if (std::memcmp(&actual[i], &expected[i], sizeof(float)) || composed[i] != -expected[i]) {
            throw std::runtime_error(w.name + (scheduled ? " scheduled" : " direct") + " mismatch at " +
                std::to_string(i) + " expected " + std::to_string(expected[i]) + " got " + std::to_string(actual[i]));
        }
    }
}

void synthetic(ggml_backend_t be, ggml_backend_t cpu) {
    ggml_context_ptr c(ggml_init({16*ggml_tensor_overhead(), nullptr, true}));
    require(c != nullptr, "test context");
    auto * codes = ggml_new_tensor_2d(c.get(), GGML_TYPE_I8, 384, 4096);
    auto * scales = ggml_new_tensor_2d(c.get(), GGML_TYPE_I8, 24, 4096);
    auto * x = ggml_new_tensor_2d(c.get(), GGML_TYPE_F32, 768, 1);
    auto * too_many = ggml_new_tensor_2d(c.get(), GGML_TYPE_F32, 768, 17);
    auto * wrong_type = ggml_new_tensor_2d(c.get(), GGML_TYPE_F16, 768, 1);
    ggml_tensor bad = *codes;
    bad.view_offs = 1;
    require(!ggml_rad1_mx4_mul_mat(c.get(), &bad, scales, x) &&
            !ggml_rad1_mx4_mul_mat(c.get(), codes, codes, x) &&
            !ggml_rad1_mx4_mul_mat(c.get(), codes, scales, too_many) &&
            !ggml_rad1_mx4_mul_mat(c.get(), codes, scales, wrong_type) &&
            !ggml_rad1_mx4_mul_mat(c.get(), codes, nullptr, x), "invalid layout accepted");
    bad = *codes;
    bad.nb[1]++;
    require(!ggml_rad1_mx4_mul_mat(c.get(), &bad, scales, x), "strided codes accepted");

    for (bool down : {false,true}) {
        rad1_matrix w{};
        w.name = down ? "synthetic down" : "synthetic up";
        w.rows = down ? 768 : 4096;
        w.cols = down ? 4096 : 768;
        w.planes.resize(2);
        auto & q = w.planes[0].data;
        auto & s = w.planes[1].data;
        q.resize(w.rows*w.cols/2);
        s.resize(w.rows*w.cols/32);
        for (size_t i = 0; i < q.size(); ++i) {
            q[i] = uint8_t(i*131 + i/71);
        }
        for (size_t i = 0; i < s.size(); ++i) {
            s[i] = uint8_t(114 + i%13);
        }
        s[2] = 0;
        auto a = activations(w.cols, down ? 1 : 16);
        auto expected = reference(w, a);
        check_graph(be, cpu, false, w, a, expected);
        check_graph(be, cpu, true, w, a, expected);
        if (down) {
            // Callers reject malformed scale bytes. A corrupt device row must
            // also fail visibly, as must an invalid runtime activation.
            s[2] = 255;
            expected[0] = std::numeric_limits<float>::quiet_NaN();
            check_graph(be, cpu, false, w, a, expected);
            s[2] = 0;
            a[7] = std::numeric_limits<float>::infinity();
            std::fill(expected.begin(), expected.end(), std::numeric_limits<float>::quiet_NaN());
            check_graph(be, cpu, true, w, a, expected);
        }
    }
}

std::vector<rad1_matrix> read_expert(const char * path) {
    std::ifstream input(path, std::ios::binary);
    require(input.good(), "cannot open RAD1 model");
    const rad1_reader reader(input, "mistrallarge5");
    rad1_m5::gpu_pattern(reader);
    std::vector<rad1_matrix> weights;
    for (bool down : {false,true}) {
        const string name = down ? "blk.5.ffn_down_exps.0.weight" : "blk.5.ffn_gate_up_exps.0.weight";
        rad1_m5::gpu_validate(reader, name, rad1_m5::encoding::mx4, down ? 768 : 4096, down ? 4096 : 768);
        weights.push_back(reader.load(name));
        const auto & w = weights.back();
        const auto & scales = w.planes[1].data;
        require(w.planes[0].data.size()+scales.size() == weight_bytes &&
                std::find(scales.begin(), scales.end(), 255) == scales.end(), "invalid MXFP4 planes");
    }
    return weights;
}

void run(const string & mode, const char * path) {
    const auto weights = path ? read_expert(path) : std::vector<rad1_matrix>{};
    ggml_backend_ptr cpu, gpu;
    if (mode != "plan") {
        cpu.reset(ggml_backend_cpu_init());
        require(cpu != nullptr, "CPU initialization");
        ggml_backend_cpu_set_n_threads(cpu.get(), 2);
#ifdef RAD1_M5_HIP
        if (mode == "gpu") {
            require(ggml_backend_cuda_get_device_count() == 1, "expected exactly one visible device");
            gpu.reset(ggml_backend_cuda_init(0));
            require(gpu && ggml_backend_is_cuda(gpu.get()), "HIP initialization");
        }
#endif
    }
    ggml_backend_t be = gpu ? gpu.get() : cpu.get();
    if (!path || gpu) {
        synthetic(be, cpu.get());
        if (!path) {
            return;
        }
    }
    uint64_t hash = 14695981039346656037ull;
    size_t cases = 0, outputs = 0;
    for (const auto & w : weights) {
        for (size_t batch : {1,3}) {
            const auto x = activations(w.cols, batch);
            const auto expected = reference(w, x);
            for (float v : expected) {
                require(std::isfinite(v), "non-finite reference");
                uint32_t bits;
                std::memcpy(&bits, &v, sizeof(bits));
                for (int j = 0; j < 32; j += 8) {
                    hash = (hash ^ uint8_t(bits >> j))*1099511628211ull;
                }
            }
            if (be) {
                check_graph(be, cpu.get(), false, w, x, expected);
                check_graph(be, cpu.get(), true, w, x, expected);
                cases++;
                outputs += 2*expected.size();
            }
        }
    }
    std::cout << "rad1_ggml={\"status\":\"ok\",\"mode\":\"" << mode << "\",\"backend\":\""
              << (gpu ? "gfx1151" : cpu ? "cpu" : "none")
              << "\",\"model\":\"mistral5\",\"op\":\"RAD1_MX4_MUL_MAT\",\"layer\":5,\"expert\":0"
              << ",\"weights_bytes\":" << 2*weight_bytes << ",\"graph_cap_bytes\":" << graph_cap
              << ",\"direct\":" << cases << ",\"scheduled\":" << cases << ",\"outputs\":" << outputs
              << ",\"hash\":\"" << std::hex << std::setw(16) << std::setfill('0') << hash << "\"}\n";
}

} // namespace

int main(int argc, char ** argv) try {
    if (argc == 1) {
        run("cpu", nullptr);
    } else if (argc == 3 && (string(argv[1]) == "--plan" || string(argv[1]) == "--cpu"
#ifdef RAD1_M5_HIP
                             || string(argv[1]) == "--gpu"
#endif
                             )) {
        run(argv[1]+2, argv[2]);
    } else {
        throw std::invalid_argument("expected no arguments or --plan/--cpu MODEL (HIP build also accepts --gpu MODEL)");
    }
    return 0;
} catch (const std::exception & e) {
    std::cerr << "test-rad1-ggml: " << e.what() << '\n';
    return 1;
}
