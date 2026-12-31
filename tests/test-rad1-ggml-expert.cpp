// [TAG_RAD1_EXPERT] One expert, direct and automatically scheduled.
// CTest uses synthetic CPU fixtures. Only --gpu in the HIP target opens a device.
#include "../src/models/rad1-mistral5-expert.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"
#ifdef RAD1_M5_HIP
#include "ggml-cuda.h"
#endif
#include "rad1-mistral5-blocks.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using row = std::vector<float>;
using matrices = std::array<rad1_matrix, 2>;
using std::string;
namespace m5 = llm_rad1_mistral5;
constexpr size_t graph_cap = 8u << 20;
constexpr size_t weight_bytes = 2*768*4096/32*17;

void require(bool ok, const string & what) {
    if (!ok) {
        throw std::runtime_error(what);
    }
}

uint32_t bits(float x) {
    uint32_t v;
    std::memcpy(&v, &x, sizeof(v));
    return v;
}

ggml_context_ptr context() {
    ggml_context_ptr ctx(ggml_init({16*ggml_tensor_overhead()+ggml_graph_overhead_custom(32,false), nullptr, true}));
    require(ctx != nullptr, "graph context");
    return ctx;
}

ggml_cgraph * graph_for(ggml_context * ctx, ggml_backend_t be, ggml_tensor * result, int nodes) {
    auto * graph = ggml_new_graph_custom(ctx, 32, false);
    ggml_set_output(result);
    ggml_build_forward_expand(graph, result);
    require(ggml_graph_n_nodes(graph) == nodes, "unexpected graph topology");
    for (int i = 0; i < nodes; ++i) {
        require(ggml_backend_supports_op(be, ggml_graph_node(graph,i)), "unsupported node "+std::to_string(i));
    }
    return graph;
}

// The diagnostic never assumes that CPU libm and HIP tanhf have the same
// last bit. Test the final rounded activation for every finite BF16 input,
// both with normal fusion eligibility and with all intermediate nodes kept.
void check_activation(ggml_backend_t be, const row & table, bool split) {
    const auto ctx = context();
    auto * input = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 4096, 16);
    auto * result = m5::routed_activation(ctx.get(), input);
    require(result && !m5::routed_activation(ctx.get(), ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 4096, 17)),
            "activation shape");
    auto * graph = graph_for(ctx.get(), be, result, 9);
    if (split) {
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            ggml_set_output(ggml_graph_node(graph,i));
        }
    }
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), be));
    require(buffer && ggml_backend_buffer_get_size(buffer.get()) <= graph_cap, "activation allocation");
    row values(65536), actual(65536);
    for (uint32_t i = 0; i < values.size(); ++i) {
        const uint32_t b = (i & 0x7f80u) == 0x7f80u ? 0u : i << 16;
        std::memcpy(&values[i], &b, sizeof(b));
    }
    ggml_backend_tensor_set(input, values.data(), 0, ggml_nbytes(input));
    require(ggml_backend_graph_compute(be, graph) == GGML_STATUS_SUCCESS, "activation compute");
    ggml_backend_tensor_get(result, actual.data(), 0, ggml_nbytes(result));
    for (size_t i = 0; i < values.size(); ++i) {
        const float expected = table[65536+(bits(values[i]) >> 16)];
        if (bits(actual[i]) != bits(expected)) {
            std::ostringstream error;
            error << (split ? "split" : "default") << " activation BF16 input 0x" << std::hex << (bits(values[i]) >> 16);
            // Nodes 2 and 6 are the respective fusion outputs, 4 and 8 the
            // values after the two BF16 round trips. All have F32 storage.
            for (int node : {2,4,6,8}) {
                float v;
                ggml_backend_tensor_get(ggml_graph_node(graph,node), &v, i*sizeof(float), sizeof(float));
                error << " node " << node << "=0x" << bits(v);
            }
            error << " expected 0x" << bits(expected);
            throw std::runtime_error(error.str());
        }
    }
}

matrices load_expert(const char * path) {
    matrices w{};
    if (path) {
        std::ifstream input(path, std::ios::binary);
        require(input.good(), "cannot open RAD1 model");
        const rad1_reader reader(input, "mistrallarge5");
        rad1_m5::gpu_pattern(reader);
        for (size_t i = 0; i < w.size(); ++i) {
            const string name = i ? "blk.5.ffn_down_exps.0.weight" : "blk.5.ffn_gate_up_exps.0.weight";
            rad1_m5::gpu_validate(reader, name, rad1_m5::encoding::mx4, i ? 768 : 4096, i ? 4096 : 768);
            w[i] = reader.load(name);
            const auto & scales = w[i].planes[1].data;
            require(w[i].planes[0].data.size() == 768*4096/2 && scales.size() == 768*4096/32 &&
                    std::find(scales.begin(), scales.end(), 255) == scales.end(), "invalid MXFP4 planes");
        }
    } else {
        for (size_t i = 0; i < w.size(); ++i) {
            w[i].rows = i ? 768 : 4096;
            w[i].cols = i ? 4096 : 768;
            w[i].planes.resize(2);
            auto & codes = w[i].planes[0].data;
            auto & scales = w[i].planes[1].data;
            codes.resize(768*4096/2);
            scales.resize(768*4096/32);
            for (size_t j = 0; j < codes.size(); ++j) {
                codes[j] = uint8_t(137*j + j/79 + i*11);
            }
            for (size_t j = 0; j < scales.size(); ++j) {
                scales[j] = uint8_t(114 + j%10);
            }
        }
    }
    return w;
}

struct resident {
    ggml_context_ptr ctx;
    ggml_backend_buffer_ptr buffer;
    m5::mx4_planes planes[2]{};

    resident(ggml_backend_t be, const matrices & w) {
        if (!be) {
            return;
        }
        ctx = context();
        for (size_t i = 0; i < w.size(); ++i) {
            planes[i].codes  = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I8, w[i].cols/2,  w[i].rows);
            planes[i].scales = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I8, w[i].cols/32, w[i].rows);
        }
        buffer.reset(ggml_backend_alloc_ctx_tensors(ctx.get(), be));
        require(buffer && ggml_backend_buffer_get_size(buffer.get()) <= graph_cap, "weight allocation");
        ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for (size_t i = 0; i < w.size(); ++i) {
            ggml_backend_tensor_set(planes[i].codes, w[i].planes[0].data.data(), 0, w[i].planes[0].data.size());
            ggml_backend_tensor_set(planes[i].scales, w[i].planes[1].data.data(), 0, w[i].planes[1].data.size());
        }
    }
};

struct fixture {
    row x, up, activated, down;

    fixture(const matrices & w, const row & table, int batch) {
        for (int b = 0; b < batch; ++b) {
            // Deterministic BF16 latent rows at several amplitudes. Keep
            // a fully zero 32-channel group in the first row.
            row latent(768);
            for (int j = b ? 0 : 32; j < 768; ++j) {
                latent[j] = std::ldexp(float((j*37+j/3+b*13)%227-113), b%5-7);
            }
            x.insert(x.end(), latent.begin(), latent.end());
            auto hidden = rad1_m5::mx4_reference(latent,w[0]);
            up.insert(up.end(), hidden.begin(), hidden.end());
            for (float & v : hidden) {
                require(std::isfinite(v) && !(bits(v) & 0xffffu), "invalid reference projection");
                v = table[65536+(bits(v) >> 16)];
            }
            activated.insert(activated.end(), hidden.begin(), hidden.end());
            auto output = rad1_m5::mx4_reference(hidden,w[1]);
            down.insert(down.end(), output.begin(), output.end());
        }
        require(*std::min_element(up.begin(), up.end()) < 0 && *std::max_element(up.begin(), up.end()) > 0 &&
                std::any_of(down.begin(), down.end(), [](float v) { return v != 0; }), "degenerate expert fixture");
    }
};

void check_graph(ggml_backend_t be, ggml_backend_t cpu, const resident & w, const fixture & f, bool scheduled) {
    const auto ctx = context();
    auto * x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 768, f.x.size()/768);
    ggml_set_input(x);
    require(!m5::build_expert(ctx.get(), w.planes[1], w.planes[0], x).down, "reversed weights accepted");
    auto y = m5::build_expert(ctx.get(), w.planes[0], w.planes[1], x);
    require(y.down != nullptr, "expert layout");
    ggml_set_output(y.up);
    ggml_set_output(y.activated);
    auto * graph = graph_for(ctx.get(), be, y.down, 11);
    size_t bytes = ggml_backend_buffer_get_size(w.buffer.get());
    ggml_backend_sched_ptr sched;
    ggml_backend_buffer_ptr buffer;
    if (scheduled) {
        ggml_backend_t backends[] = {be,cpu};
        sched.reset(ggml_backend_sched_new(backends, nullptr, be == cpu ? 1 : 2, 64, false, false));
        require(sched && ggml_backend_sched_alloc_graph(sched.get(), graph), "scheduler allocation");
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            require(ggml_backend_sched_get_tensor_backend(sched.get(), ggml_graph_node(graph,i)) == be,
                    "backend fallback at node "+std::to_string(i));
        }
        bytes += ggml_backend_sched_get_buffer_size(sched.get(), be);
        if (be != cpu) {
            bytes += ggml_backend_sched_get_buffer_size(sched.get(), cpu);
        }
    } else {
        buffer.reset(ggml_backend_alloc_ctx_tensors(ctx.get(), be));
        require(buffer != nullptr, "direct allocation");
        bytes += ggml_backend_buffer_get_size(buffer.get());
    }
    require(bytes <= graph_cap, "graph storage cap");
    ggml_backend_tensor_set(x, f.x.data(), 0, ggml_nbytes(x));
    const auto rc = scheduled ? ggml_backend_sched_graph_compute(sched.get(), graph) : ggml_backend_graph_compute(be, graph);
    require(rc == GGML_STATUS_SUCCESS, "expert compute");
    auto compare = [&](ggml_tensor * t, const row & expected, const char * name) {
        row actual(expected.size());
        require(ggml_nbytes(t) == actual.size()*sizeof(float), "output shape");
        ggml_backend_tensor_get(t, actual.data(), 0, ggml_nbytes(t));
        for (size_t i = 0; i < actual.size(); ++i) {
            if (bits(actual[i]) != bits(expected[i])) {
                std::ostringstream error;
                error << (scheduled ? "scheduled " : "direct ") << name << " B=" << x->ne[1] << " at " << i
                      << " got 0x" << std::hex << bits(actual[i]) << " expected 0x" << bits(expected[i]);
                throw std::runtime_error(error.str());
            }
        }
    };
    compare(y.up, f.up, "up");
    compare(y.activated, f.activated, "activation");
    compare(y.down, f.down, "down");
}

void run(const string & mode, const char * path) {
    const auto w = load_expert(path);
    const auto table = rad1_m5::gpu_activation_table();
    require(table.size() == 2*65536, "activation table");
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
    const auto be = gpu ? gpu.get() : cpu.get();
    if (be) {
        check_activation(be, table, true);
        check_activation(be, table, false);
    }
    const resident weights(be, w);
    uint64_t hash = 14695981039346656037ull;
    size_t cases = 0, outputs = 0, intermediates = 0;
    for (int batch : {1,3,16}) {
        const fixture f(w, table, batch);
        for (const row * r : {&f.up, &f.activated, &f.down}) {
            for (float v : *r) {
                require(std::isfinite(v), "non-finite reference");
                for (int shift = 0; shift < 32; shift += 8) {
                    hash = (hash ^ uint8_t(bits(v) >> shift))*1099511628211ull;
                }
            }
        }
        if (be) {
            check_graph(be, cpu.get(), weights, f, false);
            check_graph(be, cpu.get(), weights, f, true);
            cases++;
            outputs += 2*f.down.size();
            intermediates += 2*(f.up.size()+f.activated.size());
        }
    }
    if (path) {
        std::cout << "rad1_ggml={\"status\":\"ok\",\"mode\":\"" << mode << "\",\"backend\":\""
                  << (gpu ? "gfx1151" : cpu ? "cpu" : "none")
                  << "\",\"model\":\"mistral5\",\"op\":\"M5_MX4_EXPERT\",\"layer\":5,\"expert\":0"
                  << ",\"weights_bytes\":" << weight_bytes << ",\"graph_cap_bytes\":" << graph_cap
                  << ",\"direct\":" << cases << ",\"scheduled\":" << cases << ",\"activation_inputs\":" << (be ? 65280 : 0)
                  << ",\"outputs\":" << outputs << ",\"intermediates\":" << intermediates
                  << ",\"hash\":\"" << std::hex << std::setw(16) << std::setfill('0') << hash << "\"}\n";
    }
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
    std::cerr << "test-rad1-ggml-expert: " << e.what() << '\n';
    return 1;
}
