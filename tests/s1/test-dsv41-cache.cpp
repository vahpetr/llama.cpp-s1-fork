// [TAG_DSV41_KV_NATIVE] No checkpoint. Build once as a scalar consistency
// test and again against the actual optional backend, isolated to Lavapipe.
#include "llama-dsv41-cpu.h"
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>
#include <limits>
#include <array>
#ifdef DSV41_CACHE_GRAPH
#include "ggml-cpp.h"
#include "ggml-vulkan.h"
#include "ggml-dsv41-kv.h"
#endif

namespace {
template<class T> void check(T condition, const char * label) {
    if (!condition) throw std::runtime_error(label);
}

constexpr int heads = 32, picks = 4;
struct sample {
    int cells, padded, nt, nw, stride, count;
    std::vector<uint8_t> before, after;
    std::vector<float> rows, query, rounded, weights, score, selected;
    std::vector<uint16_t> mask;
    std::vector<int64_t> write;
    std::vector<int32_t> select;

    sample(int ratio, int prefix, int tokens, bool packed) :
        cells(8192/ratio), padded(((prefix/ratio + 255)/256)*256), nt(tokens),
        nw((nt + ratio-1)/ratio), stride(packed ? 356 : 2560), count(prefix/ratio),
        before(cells*stride, 255), after(before), rows(nw*640), query(128*heads*nt),
        rounded(query.size()), weights(heads*nt), score(padded*nt), selected(512*picks*nt),
        mask(padded*nt), write(nw), select(picks*nt) {
        const int past = (prefix-nt)/ratio;
        check(count >= 4 && count <= padded && padded <= cells && nt <= 32, "bounds");
        std::vector<float> expected(size_t(count)*640);
        for (int j = 0; j < past+nw; ++j) {
            const int id = j < count ? j : cells-1; // dummy CSA store
            std::array<float,640> x, y;
            std::array<uint8_t,356> buf;
            for (int i = 0; i < 512; ++i) {
                x[i] = float((i*73+j*97)%257 - 128)/31;
            }
            // Exactly representable sums in both fp16 and fp32 Lightning.
            for (int i = 0; i < 128; ++i) {
                x[512+i] = float((j+i)%7 - 3)/16;
            }
            check(dsv41_cpu::encode(x.data(), 512, buf.data()), "encode");
            check(dsv41_cpu::decode(buf.data(), 512, y.data()), "decode");
            if (j < count) std::copy(y.begin(), y.end(), &expected[j*640]);
            auto * out = &after[id*stride];
            std::memcpy(out, packed ? (void *) buf.data() : (void *) y.data(), stride);
            if (j < past) {
                std::memcpy(&before[id*stride], out, stride);
            } else {
                write[j-past] = id;
                std::copy(x.begin(), x.end(), &rows[(j-past)*640]);
            }
        }
        for (int th = 0; th < nt*heads; ++th) {
            uint8_t tmp[68];
            for (int i = 0; i < 128; ++i) query[128*th+i] = float((i+th)%9-4)/16;
            check(dsv41_cpu::encode(&query[128*th], 0, tmp), "query pack");
            check(dsv41_cpu::decode(tmp, 0, &rounded[128*th]), "query decode");
            weights[th] = (th % 7 == 1 ? -1.f : 1.f)/64;
        }
        for (int t = 0; t < nt; ++t) {
            const int end = (prefix-nt+t+1)/ratio;
            for (int r = 0; r < padded; ++r) {
                float sum = 0;
                if (r >= end) {
                    mask[t*padded+r] = 0xfc00;
                    sum = -std::numeric_limits<float>::infinity();
                } else {
                    for (int h = 0; h < heads; ++h) {
                        float dot = 0;
                        for (int i = 0; i < 128; ++i) {
                            dot += expected[r*640+512+i]*rounded[(t*heads+h)*128+i];
                        }
                        sum += std::max(dot, 0.f)*weights[t*heads+h];
                    }
                }
                score[t*padded+r] = sum;
            }
            const int ids[] = {0, 3, end-1, padded-1};
            for (int p = 0; p < picks; ++p) {
                int id = ids[p], k = t*picks+p;
                select[k] = id;
                if (id >= end) continue;
                float restored[640];
                auto * in = &after[id*stride];
                if (packed) check(dsv41_cpu::decode(in, 512, restored), "selected");
                else std::memcpy(restored, in, stride);
                check(!std::memcmp(restored, &expected[id*640], 640*sizeof(float)), "QDQ mismatch");
                std::copy_n(restored,512,&selected[k*512]);
            }
        }
    }
};

#ifdef DSV41_CACHE_GRAPH
template<class T>
void upload(ggml_tensor * t, const std::vector<T> & values) {
    check(values.size()*sizeof(T) == ggml_nbytes(t), "upload shape");
    ggml_backend_tensor_set(t, values.data(), 0, ggml_nbytes(t));
}

template<class T>
void same(ggml_tensor * t, const std::vector<T> & expected, const char * label) {
    check(expected.size()*sizeof(T) == ggml_nbytes(t), "result shape");
    std::vector<T> got(expected.size());
    ggml_backend_tensor_get(t, got.data(), 0, ggml_nbytes(t));
    check(!std::memcmp(got.data(), expected.data(), ggml_nbytes(t)), label);
}

void execute(ggml_backend_t backend, sample & s, int reject = 0) {
    ggml_context_ptr holder(ggml_init({32*ggml_tensor_overhead()+ggml_graph_overhead(),nullptr,true}));
    auto * ctx = holder.get();
    auto * device = ggml_backend_get_device(backend);
    auto * reg = ggml_backend_dev_backend_reg(device);
    ggml_dsv41::graph ops;
    ops.op = (ggml_custom_op_t) ggml_backend_reg_get_proc_address(reg, ggml_dsv41::callback);
    check(ops.op, "registry");
    ops.status = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, ggml_dsv41::counters);
    auto * k = ggml_new_tensor_3d(ctx, s.stride==356 ? GGML_TYPE_I32 : GGML_TYPE_F32, s.stride/4, s.cells, 1);
    auto * rows = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 640, 1, s.nw);
    auto * writes = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, s.nw);
    auto * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 128, heads, s.nt);
    auto * weights = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, heads, s.nt);
    auto * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, s.padded, s.nt);
    auto * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, picks, s.nt);
    auto view = [&](ggml_tensor * t) {
        return ggml_view_4d(ctx, t, s.stride/4, 1, s.padded, 1, s.stride, s.stride, s.stride*s.padded, 0);
    };
    auto * update = ops.write(ctx, view(k), rows, writes);
    auto * iq = ops.round_query(ctx, q);
    auto * active_k = view(update);
    auto * scores = ops.index(ctx, iq, active_k, weights, mask);
    auto * gathered = ops.selected(ctx, active_k, ids, mask);
    ggml_cgraph * g = ggml_new_graph(ctx);
    ggml_build_forward_expand(g, scores);
    ggml_build_forward_expand(g, gathered);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_get_default_buffer_type(backend)));
    check(buf.get(), "allocation");
    ggml_backend_buffer_clear(buf.get(), 0);
    for (auto * op : {update,iq,scores,gathered}) check(ggml_backend_supports_op(backend, op), "unsupported node");
    if (reject == 1) s.rows[0] = std::numeric_limits<float>::infinity();
    if (reject == 2) s.write[0] = s.cells;
    if (reject == 3) s.select[0] = -1;
    if (reject == 4) s.before[288] = 0;
    if (reject == 5) s.mask[0] = 0x3c00;
    upload(k, s.before);
    upload(rows, s.rows);
    upload(writes, s.write);
    upload(q, s.query);
    upload(weights, s.weights);
    upload(mask, s.mask);
    upload(ids, s.select);
    check(ggml_backend_graph_compute(backend, g) == GGML_STATUS_SUCCESS && !ops.refused, "dispatch");
    uint32_t status[ggml_dsv41::counters] = {};
    ggml_backend_tensor_get(ops.status, status, 0, sizeof(status));
    check(status[1]==1 && status[2]==1 && status[3]==1 && status[4]==1, "dispatch counts");
    if (reject) {
        static constexpr uint32_t masks[] = {0,1,2,8,64,16};
        check((status[0] & masks[reject]) != 0, "missing refusal");
        return;
    }
    check(!status[0], "sticky status");
    same(k, s.after, "K bytes");
    same(iq, s.rounded, "index query");
    same(scores, s.score, "scores");
    same(gathered, s.selected, "gather");
}
#endif
} // namespace

int main(int argc, char ** argv) {
    try {
        bool graph = false;
#ifdef DSV41_CACHE_GRAPH
        ggml_backend_ptr backend;
        graph = argc == 2 && !std::strcmp(argv[1], "--lavapipe");
        if (graph) {
            const char * driver = std::getenv("VK_DRIVER_FILES");
            check(driver && !std::strcmp(driver,"/usr/share/vulkan/icd.d/lvp_icd.json"), "driver");
            backend.reset(ggml_backend_vk_init(0));
            check(backend && std::strstr(ggml_backend_dev_description(ggml_backend_get_device(backend.get())), "llvmpipe"),
                  "device");
        }
#endif
        check(graph || (argc == 2 && !std::strcmp(argv[1], "--cpu")), "mode");
        int cases = 0;
        for (int ratio : {1,2}) {
            for (const auto & a : {std::array<int,2>{128,32}, {129,1}, {514,2}, {1024,32}}) {
                sample packed(ratio, a[0], a[1], true);
                sample qdq(ratio, a[0], a[1], false);
                check(packed.score == qdq.score && packed.selected == qdq.selected, "controls");
#ifdef DSV41_CACHE_GRAPH
                if (graph) {
                    execute(backend.get(), qdq);
                    execute(backend.get(), packed);
                }
#endif
                cases += 2;
            }
        }
#ifdef DSV41_CACHE_GRAPH
        if (graph) {
            for (int i = 1; i <= 5; ++i) {
                sample s(2, 128, 2, true);
                execute(backend.get(), s, i);
            }
        }
#endif
        std::printf("cache=%s cases=%d rejected=%d cpu_fallback=0\n", graph ? "lavapipe" : "scalar", cases, graph ? 5 : 0);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "cache test failed: %s\n", e.what());
        return 1;
    }
}
