// [TAG_DSV41_KV_NATIVE] No checkpoint. Build once as a scalar consistency
// test and again against the actual optional backend, isolated to Lavapipe.
#include "llama-dsv41-cpu.h"
#include "llama-dsv41-reserve.h"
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
#ifdef DSV41_CACHE_SCHED
#include "ggml-cpu.h"
#endif
#endif

namespace {
template<class T> void check(T condition, const char * label) {
    if (!condition) throw std::runtime_error(label);
}

void reserve_bounds() {
    // All non-empty contiguous prefixes, including an odd incoming position.
    // CSA pads the last group with a dummy write if necessary.
    for (unsigned nt = 1; nt <= 32; ++nt) {
        for (unsigned ratio : {1u, 2u}) {
            const size_t legacy = size_t(nt)/ratio + 1;
            const size_t n = dsv4_reserve_blocks(nt, ratio, 1, 1, true);
            check(n == (ratio == 1 ? nt : legacy) && n <= 32, "native rows");
            check(dsv4_reserve_blocks(nt, ratio, 1, 1, false) == legacy, "generic rows");
            for (unsigned offset = 0; offset < ratio; ++offset) {
                unsigned completed = 0;
                for (unsigned i = 1; i <= nt; ++i) {
                    completed += (offset + i)%ratio == 0;
                }
                const unsigned count = (nt + ratio-1)/ratio;
                check(completed <= count && count - completed <= 1 && count <= n, "reserve bound");
                check(ratio == 2 || completed == n, "HCA count");
            }
        }
    }
    check(dsv4_reserve_blocks(32, 1, 1, 1, false) == 33, "old HCA");
    for (unsigned nt : {2u, 31u, 32u}) {
        for (unsigned ratio : {1u, 2u}) {
            for (unsigned left = 1; left < nt; ++left) {
                const unsigned right = nt - left;
                const size_t rows = (left+ratio-1)/ratio + (right+ratio-1)/ratio;
                check(rows <= dsv4_reserve_blocks(nt, ratio, 2, 2, false), "two sequences");
            }
        }
    }
    const auto rejects = [](unsigned n, unsigned r, unsigned seq, unsigned streams) {
        try {
            (void) dsv4_reserve_blocks(n, r, seq, streams, true);
            return false;
        } catch (const std::invalid_argument &) {
            return true;
        }
    };
    for (unsigned ratio : {1u, 2u}) {
        check(rejects(33, ratio, 1, 1), "oversize ubatch");
        check(rejects(32, ratio, 2, 1) && rejects(32, ratio, 2, 2) &&
              rejects(32, ratio, 1, 2), "multiple sequences");
    }
    check(rejects(32, 4, 1, 1), "unsupported compression");
}

#ifdef DSV41_CACHE_SCHED
void reserve_one(ggml_backend_t vk, ggml_backend_t cpu, int nt, int ratio, bool packed) {
    // Match graph::build_attention41. The cache and status belong to a
    // persistent Vulkan allocation. The scheduler owns the temporary graph.
    ggml_context_ptr storage(ggml_init({4*ggml_tensor_overhead(), nullptr, true}));
    auto * mem = storage.get();
    auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(vk));
    ggml_dsv41::graph ops;
    ops.op = (ggml_custom_op_t) ggml_backend_reg_get_proc_address(reg, ggml_dsv41::callback);
    check(mem && ops.op, "reserve context");
    const int width = packed ? ggml_dsv41::packed_words : ggml_dsv41::restored_width;
    const int cells = 8192/ratio;
    const int stride = width*4;
    ops.status = ggml_new_tensor_1d(mem, GGML_TYPE_I32, ggml_dsv41::counters);
    auto * k = ggml_new_tensor_3d(mem, packed ? GGML_TYPE_I32 : GGML_TYPE_F32, width, cells, 1);
    ggml_backend_buffer_ptr state(ggml_backend_alloc_ctx_tensors_from_buft(mem, ggml_backend_get_default_buffer_type(vk)));
    check(state && k->buffer && ops.status->buffer, "preallocated cache");

    ggml_context_ptr holder(ggml_init({96*ggml_tensor_overhead()+ggml_graph_overhead(), nullptr, true}));
    auto * ctx = holder.get();
    auto * g = ggml_new_graph(ctx);
    const auto view = [&](ggml_tensor * t) {
        return ggml_view_4d(ctx, t, width, 1, cells, 1, stride, stride, stride*cells, 0);
    };
    const auto writer = [&](size_t rows) {
        auto * r = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 640, 1, rows);
        auto * i = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, rows);
        return ops.write(ctx, view(k), r, i);
    };
    if (ratio == 1 && nt == 32) {
        auto * old = writer(dsv4_reserve_blocks(nt, ratio, 1, 1, false));
        // A negative supports_op result for this preallocated view would
        // abort the scheduler. Test that branch without invoking abort().
        check(old->view_src == k && old->src[1]->ne[2] == 33 &&
              !ggml_backend_supports_op(vk, old), "unsupported old reservation");
    }
    auto * update = writer(dsv4_reserve_blocks(nt, ratio, 1, 1, true));
    ggml_build_forward_expand(g, update);
    auto * cache = view(update);
    // Exercise the indexer and the real sorted top-k path in the same graph.
    constexpr int n_head = 64;
    constexpr int top_k = 2048;
    auto * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 128, n_head, nt);
    auto * rounded = ops.round_query(ctx, q);
    auto * iq = ggml_view_4d(ctx, rounded, 128, n_head, nt, 1, rounded->nb[1], rounded->nb[2], rounded->nb[3], 0);
    auto * weights = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_head, nt);
    auto * mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, cells, nt, 1, 1);
    auto * scores = ops.index(ctx, iq, cache, weights, mask);
    auto * ids = ggml_reshape_2d(ctx, ggml_top_k(ctx, scores, top_k), top_k, nt);
    auto * ord = ggml_argsort(ctx, ggml_cast(ctx, ids, GGML_TYPE_F32), GGML_SORT_ORDER_ASC);
    auto * sel = ggml_reshape_2d(ctx, ggml_get_rows(ctx, ggml_reshape_3d(ctx, ids, 1, top_k, nt), ord), top_k, nt);
    auto * gathered = ops.selected(ctx, cache, sel, mask);
    ggml_build_forward_expand(g, ggml_cast(ctx, gathered, GGML_TYPE_F16));
    auto * sel_mask = ggml_get_rows(ctx, ggml_reshape_3d(ctx, mask, 1, cells, nt), sel);
    ggml_build_forward_expand(g, sel_mask);

    for (auto * op : {update, rounded, scores, gathered}) {
        check(ggml_backend_supports_op(vk, op), "reserve operator");
    }
    const auto reject = [&](ggml_tensor * t, int index, ggml_tensor * bad) {
        auto * saved = t->src[index];
        t->src[index] = bad;
        check(!ggml_backend_supports_op(vk, t), "invalid reserve input");
        t->src[index] = saved;
    };
    auto * wrong_mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cells, nt);
    reject(update, 2, ggml_new_tensor_1d(ctx, GGML_TYPE_I32, update->src[1]->ne[2]));
    reject(rounded, 0, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 127, n_head, nt));
    reject(scores, 3, wrong_mask);
    reject(gathered, 2, wrong_mask);
    reject(gathered, 1, ggml_new_tensor_2d(ctx, GGML_TYPE_I64, top_k, nt));

    ggml_backend_t backends[] = {vk, cpu};
    std::unique_ptr<struct ggml_backend_sched, decltype(&ggml_backend_sched_free)> sched(
            ggml_backend_sched_new(backends, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, true),
            ggml_backend_sched_free);
    check(sched && ggml_backend_sched_reserve(sched.get(), g), "scheduler reserve");
    check(ggml_backend_sched_get_buffer_size(sched.get(), vk) > 0 && !ops.refused, "Vulkan reserve");
}

void reserve_test(ggml_backend_t vk) {
    ggml_backend_ptr cpu(ggml_backend_cpu_init());
    check(cpu.get(), "CPU backend");
    for (int nt : {1, 2, 31, 32}) {
        for (int ratio : {1, 2}) {
            for (bool packed : {false, true}) {
                reserve_one(vk, cpu.get(), nt, ratio, packed);
            }
        }
    }
    std::puts("reserve=lavapipe graphs=16 old_33_rejected=2 invalid_inputs=80");
}
#endif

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
        reserve_bounds();
        bool graph = false;
#ifdef DSV41_CACHE_GRAPH
        ggml_backend_ptr backend;
        graph = argc == 2 && !std::strcmp(argv[1], "--lavapipe");
#ifdef DSV41_CACHE_SCHED
        const bool reserve = argc == 2 && !std::strcmp(argv[1], "--reserve");
        graph = graph || reserve;
#endif
        if (graph) {
            const char * driver = std::getenv("VK_DRIVER_FILES");
            check(driver && !std::strcmp(driver,"/usr/share/vulkan/icd.d/lvp_icd.json"), "driver");
            backend.reset(ggml_backend_vk_init(0));
            check(backend && std::strstr(ggml_backend_dev_description(ggml_backend_get_device(backend.get())), "llvmpipe"),
                  "device");
#ifdef DSV41_CACHE_SCHED
            if (reserve) {
                reserve_test(backend.get());
                return 0;
            }
#endif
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
