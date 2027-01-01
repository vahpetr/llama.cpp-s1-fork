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

ggml_context_ptr context(size_t tensors = 16, size_t nodes = 32) {
    ggml_context_ptr ctx(ggml_init({tensors*ggml_tensor_overhead()+ggml_graph_overhead_custom(nodes,false), nullptr, true}));
    require(ctx != nullptr, "graph context");
    return ctx;
}

ggml_cgraph * graph_for(ggml_context * ctx, ggml_backend_t be, ggml_tensor * result, int nodes, size_t cap = 32) {
    auto * graph = ggml_new_graph_custom(ctx, cap, false);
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

matrices load_expert(const char * path, int id = 0) {
    matrices w{};
    if (path) {
        std::ifstream input(path, std::ios::binary);
        require(input.good(), "cannot open RAD1 model");
        const rad1_reader reader(input, "mistrallarge5");
        rad1_m5::gpu_pattern(reader);
        for (size_t i = 0; i < w.size(); ++i) {
            const string name = (i ? "blk.5.ffn_down_exps." : "blk.5.ffn_gate_up_exps.") +
                                std::to_string(id) + ".weight";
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
                codes[j] = uint8_t(137*j + j/79 + i*11 + id*19);
            }
            for (size_t j = 0; j < scales.size(); ++j) {
                scales[j] = uint8_t(114 + (j+id)%10);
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

// [TAG_RAD1_M5_GATHER] Exercise the complete selected graph and both gather
// boundaries. These are forced slots, not the result of a router evaluation.
constexpr std::array<int, 10> selected_ids = {0, 1, 7, 31, 63, 127, 255, 256, 383, 511};
using selected = std::array<m5::selected_expert, 10>;
using projections = std::array<row, 10>;
constexpr size_t selected_cap = 64u << 20;

// Independent nearest-even rounding directly from FP64, without converting
// to F32 first (which may double-round at the BF16 halfway point).
float round_bf(double x) {
    int exponent = 0;
    std::frexp(x, &exponent);
    const int shift = 8 - std::max(exponent, -125);
    return float(std::ldexp(std::nearbyint(std::ldexp(x, shift)), -shift));
}

struct reduction {
    row partial, sum;
    size_t separate_diff = 0, fp64_diff = 0;

    reduction(const projections & down, const row & weights) {
        for (size_t i = 0; i < down[0].size(); ++i) {
            double exact = 0;
            float fused = 0, separate = 0;
            for (size_t j = 0; j < 10; ++j) {
                const float v = down[j][i], w = weights[i/768*10 + j];
                require(std::isfinite(v) && !(bits(v) & 0xffffu), "down must be rounded BF16");
                exact += double(w)*double(v);
                const volatile float product = w*v;
                separate += product;
                fused = std::fma(w,v,fused); // libhalo/halo_moe_gather.h, F32 weights
                if (j == 7) {
                    partial.push_back(fused);
                }
            }
            const float expected = round_bf(fused);
            require(std::isfinite(expected), "invalid reference reduction");
            sum.push_back(expected);
            separate_diff += bits(round_bf(separate)) != bits(expected);
            fp64_diff += bits(round_bf(exact)) != bits(expected);
        }
    }
};

void compare_tensor(ggml_tensor * t, const row & ref, const char * name) {
    row actual(ref.size());
    require(ggml_nbytes(t) == actual.size()*sizeof(float), "selected output shape");
    ggml_backend_tensor_get(t, actual.data(), 0, ggml_nbytes(t));
    for (size_t i = 0; i < actual.size(); ++i) {
        if (bits(actual[i]) != bits(ref[i])) {
            std::ostringstream error;
            error << name << " at " << i << " got 0x" << std::hex << bits(actual[i])
                  << " expected 0x" << bits(ref[i]);
            throw std::runtime_error(error.str());
        }
    }
}

void cancellation(ggml_backend_t be) {
    const auto ctx = context();
    auto * weights = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 10, 3);
    auto * wrong = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 10, 2);
    row ew(30);
    projections down;
    ggml_tensor * rows[10];
    for (int j = 0; j < 10; ++j) {
        rows[j] = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 768, 3);
        down[j].resize(768*3);
    }
    // Row 0 distinguishes FMA from separate mul/add. Row 1 catches early
    // BF16 rounding of the first eight slots. Row 2 exposes a change of order.
    ew[0] = 0.3f; ew[1] = 0.1f;
    ew[10] = 1; ew[11] = 0.1f; ew[18] = 1;
    ew[20] = 1; ew[21] = 1; ew[28] = 1;
    for (int i = 0; i < 768; ++i) {
        down[0][i] = -1; down[1][i] = 3;
        down[0][768+i] = 1; down[1][768+i] = 1; down[8][768+i] = -1;
        down[0][1536+i] = 0x1p30f; down[1][1536+i] = 1; down[8][1536+i] = -0x1p30f;
    }
    require(!ggml_rad1_m5_gather(ctx.get(), weights, rows, 9) &&
            !ggml_rad1_m5_gather(ctx.get(), wrong, rows, 10) &&
            !ggml_rad1_m5_gather(ctx.get(), weights, nullptr, 10), "unsafe gather accepted");
    auto * out = ggml_rad1_m5_gather(ctx.get(), weights, rows, 10);
    require(out && out->src[3], "two-stage gather");
    auto * graph = graph_for(ctx.get(), be, out, 2);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), be));
    require(buffer && ggml_backend_buffer_get_size(buffer.get()) <= graph_cap, "gather allocation");
    for (int j = 0; j < 10; ++j) {
        ggml_backend_tensor_set(rows[j], down[j].data(), 0, ggml_nbytes(rows[j]));
    }
    ggml_backend_tensor_set(weights, ew.data(), 0, ggml_nbytes(weights));
    require(ggml_backend_graph_compute(be, graph) == GGML_STATUS_SUCCESS, "gather compute");
    const reduction ref(down, ew);
    require(ref.separate_diff == 768 && ref.fp64_diff == 768 &&
            ref.sum[0] == -0x1p-27f && ref.sum[768] == round_bf(0.1) && ref.sum[1536] == 0,
            "cancellation oracle");
    compare_tensor(out->src[3], ref.partial, "cancellation partial");
    compare_tensor(out, ref.sum, "cancellation output");
}

size_t check_selected(ggml_backend_t be, ggml_backend_t cpu, const selected & slots, const row & latent,
                      const row & ew, const projections & down, const reduction & ref,
                      size_t bytes, bool scheduled) {
    const auto ctx = context(160, 256);
    const int64_t batch = latent.size()/768;
    auto * x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 768, batch);
    auto * weights = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 10, batch);
    ggml_set_input(x);
    ggml_set_input(weights);
    auto bad = slots;
    bad[0].id = bad[1].id;
    require(!m5::build_selected(ctx.get(), bad, x, weights).sum, "duplicate ID");
    bad[0].id = 512;
    require(!m5::build_selected(ctx.get(), bad, x, weights).sum, "out-of-range ID");
    const auto y = m5::build_selected(ctx.get(), slots, x, weights);
    require(y.sum && y.sum->src[3] && y.sum->src[3]->op == GGML_OP_RAD1_M5_GATHER, "selected graph");
    ggml_set_output(y.sum->src[3]);
    for (const auto & slot : y.slots) {
        ggml_set_output(slot.down);
    }
    auto * graph = graph_for(ctx.get(), be, y.sum, 112, 256);
    ggml_backend_sched_ptr sched;
    ggml_backend_buffer_ptr buffer;
    if (scheduled) {
        ggml_backend_t backends[] = {be,cpu};
        sched.reset(ggml_backend_sched_new(backends, nullptr, be == cpu ? 1 : 2, 512, false, false));
        require(sched && ggml_backend_sched_alloc_graph(sched.get(), graph), "selected scheduler allocation");
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            require(ggml_backend_sched_get_tensor_backend(sched.get(), ggml_graph_node(graph,i)) == be,
                    "selected graph backend fallback at "+std::to_string(i));
        }
        bytes += ggml_backend_sched_get_buffer_size(sched.get(), be);
        if (be != cpu) {
            bytes += ggml_backend_sched_get_buffer_size(sched.get(), cpu);
        }
    } else {
        buffer.reset(ggml_backend_alloc_ctx_tensors(ctx.get(), be));
        require(buffer != nullptr, "selected direct allocation");
        bytes += ggml_backend_buffer_get_size(buffer.get());
    }
    require(bytes <= selected_cap, "selected graph storage cap");
    ggml_backend_tensor_set(x, latent.data(), 0, ggml_nbytes(x));
    ggml_backend_tensor_set(weights, ew.data(), 0, ggml_nbytes(weights));
    const auto rc = scheduled ? ggml_backend_sched_graph_compute(sched.get(), graph) : ggml_backend_graph_compute(be, graph);
    require(rc == GGML_STATUS_SUCCESS, "selected graph compute");
    for (size_t j = 0; j < 10; ++j) {
        compare_tensor(y.slots[j].down, down[j], "selected down");
    }
    compare_tensor(y.sum->src[3], ref.partial, "selected partial");
    compare_tensor(y.sum, ref.sum, "selected sum");
    return bytes;
}

void run_selected(const string & mode, const char * path, bool report) {
    ggml_backend_ptr cpu(ggml_backend_cpu_init()), gpu;
    require(cpu != nullptr, "CPU initialization");
    ggml_backend_cpu_set_n_threads(cpu.get(), 2);
#ifdef RAD1_M5_HIP
    if (mode == "gpu") {
        require(ggml_backend_cuda_get_device_count() == 1, "expected exactly one visible device");
        gpu.reset(ggml_backend_cuda_init(0));
        require(gpu && ggml_backend_is_cuda(gpu.get()), "HIP initialization");
    }
#endif
    auto be = gpu ? gpu.get() : cpu.get();
    cancellation(be);
    const auto table = rad1_m5::gpu_activation_table();
    selected slots{};
    std::vector<resident> storage;
    std::array<matrices, 10> planes;
    size_t bytes = 0;
    for (int j = 0; j < 10; ++j) {
        planes[j] = load_expert(path, selected_ids[j]);
        storage.emplace_back(be, planes[j]);
        const auto & e = storage.back();
        slots[j] = {selected_ids[j], e.planes[0], e.planes[1]};
        bytes += ggml_backend_buffer_get_size(e.buffer.get());
    }
    size_t peak = 0, separate_diff = 0, fp64_diff = 0, outputs = 0, cases = 0;
    uint64_t hash = 14695981039346656037ull;
    for (int batch : {1, 3}) {
        projections down;
        row x, ew(10*batch);
        for (int j = 0; j < 10; ++j) {
            fixture f(planes[j], table, batch);
            if (!j) { x = f.x; }
            require(x == f.x, "shared latent");
            down[j] = std::move(f.down);
        }
        for (int b = 0; b < batch; ++b) {
            float total = 0;
            for (int j = 0; j < 10; ++j) {
                const float score = float(1+(j*5+b*7)%23)/32;
                ew[b*10+j] = score;
                total += score;
            }
            for (int j = 0; j < 10; ++j) {
                ew[b*10+j] *= 3.16f/(total + 1e-20f);
            }
        }
        auto ordered = slots;
        for (int pass = 0; pass < 2; ++pass) {
            if (pass) {
                std::reverse(ordered.begin(),ordered.end());
                std::reverse(down.begin(),down.end());
                for (int b = 0; b < batch; ++b) {
                    std::reverse(ew.begin()+10*b, ew.begin()+10*(b+1));
                }
            }
            const reduction ref(down, ew);
            separate_diff += ref.separate_diff;
            fp64_diff += ref.fp64_diff;
            for (const auto & values : {&ref.partial, &ref.sum}) {
                for (float v : *values) {
                    for (int shift = 0; shift < 32; shift += 8) {
                        hash = (hash ^ uint8_t(bits(v) >> shift))*1099511628211ull;
                    }
                }
            }
            for (bool scheduled : {false,true}) {
                peak = std::max(peak, check_selected(be,cpu.get(),ordered,x,ew,down,ref,bytes,scheduled));
                outputs += ref.sum.size();
            }
            ++cases;
        }
    }
    if (report) {
        std::cout << "rad1_ggml={\"status\":\"ok\",\"mode\":\"" << mode << "\",\"backend\":\""
                  << (gpu ? "gfx1151" : "cpu") << "\",\"model\":\"mistral5\",\"op\":\"M5_MX4_SELECTED\""
                  << ",\"layer\":5,\"real\":" << (path ? "true" : "false") << ",\"experts\":[";
        for (size_t j = 0; j < 10; ++j) { std::cout << (j ? "," : "") << selected_ids[j]; }
        std::cout << "],\"weights_bytes\":" << 10*weight_bytes << ",\"graph_cap_bytes\":" << selected_cap
                  << ",\"graph_peak_bytes\":" << peak << ",\"direct\":" << cases << ",\"scheduled\":" << cases
                  << ",\"outputs\":" << outputs << ",\"partial\":" << outputs << ",\"down\":" << 10*outputs
                  << ",\"fma_vs_separate\":" << separate_diff << ",\"fma_vs_fp64\":" << fp64_diff
                  << ",\"hash\":\"" << std::hex << std::setw(16) << std::setfill('0') << hash << "\"}\n";
    }
}

} // namespace

int main(int argc, char ** argv) try {
    if (argc == 1) {
        run("cpu", nullptr);
        run_selected("cpu", nullptr, false);
    } else if ((argc == 2 || argc == 3) && (string(argv[1]) == "--moe-cpu"
#ifdef RAD1_M5_HIP
               || string(argv[1]) == "--moe-gpu"
#endif
               )) {
        run_selected(argv[1]+6, argc == 3 ? argv[2] : nullptr, true);
    } else if (argc == 3 && (string(argv[1]) == "--plan" || string(argv[1]) == "--cpu"
#ifdef RAD1_M5_HIP
                             || string(argv[1]) == "--gpu"
#endif
                             )) {
        run(argv[1]+2, argv[2]);
    } else {
        throw std::invalid_argument("expected --plan/--cpu MODEL or --moe-cpu [MODEL] (HIP also accepts --gpu/--moe-gpu)");
    }
    return 0;
} catch (const std::exception & e) {
    std::cerr << "test-rad1-ggml-expert: " << e.what() << '\n';
    return 1;
}
