// [TAG_DSV41_KV_CPU] Only run in an empty directory with the six-layer test-llama-archs export.
#include "llama.h"
#include "gguf.h"
#include "llama-ext.h"
#include "llama-model.h"
#include "llama-kv-cache-dsv4.h"
#include "llama-dsv41-cpu.h"
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {

void check(bool yes, const char * why) {
    if (!yes) {
        throw std::runtime_error(why);
    }
}

struct output {
    std::vector<uint8_t> data;
    void append(const void * src, size_t n) {
        const auto * a = static_cast<const uint8_t *>(src);
        data.insert(data.end(), a, a+n);
    }
    void save(std::string path) const {
        FILE * f = fopen(path.c_str(), "wbx");
        check(f != nullptr, "open");
        check(fwrite(data.data(), 1, data.size(), f) == data.size() && fclose(f) == 0, "write");
    }
};

size_t alloc(llama_memory_i * m) {
    size_t r = 0;
    for (auto v : m->memory_breakdown()) r += v.second;
    return r;
}

// Each run records the last vocabulary row for each step, the selected masks and
// the synthetic post-rotation rows needed to verify the packed buffer independently.
struct run {
    output logits, ix, mask, block, valid, rows, iq;
    size_t tmp = 0, iqtmp = 0, model = 0, ctx = 0, compute = 0;
    int dummy = 0, nw = 0, niq = 0, nv = 0, nh = 0, sliced = 0, na = 0, base = 0;
    int width = 64;
    bool packed = false, poison = false;
    void mem(llama_context * c) {
        llama_memory_breakdown_data b;
        for (auto & v : llama_get_memory_breakdown(c)) {
            b.model += v.second.model;
            b.context += v.second.context;
            b.compute += v.second.compute;
        }
        ctx = std::max(ctx, b.context);
        model = std::max(model, b.model);
        compute = std::max(compute, b.compute);
    }
    static bool eval(ggml_tensor * t, bool ask, void * data) {
        run & r = *static_cast<run *>(data);
        std::string name = t->name;
        auto at = [&](const char * key){return name.rfind(key, 0) == 0;};
        if (r.poison) return true;
        if (ask) return name.find(' ') == std::string::npos && (at("kv_cpu_") || at("idx_top_k-") || at("comp_kq_mask-"));
        check(ggml_is_contiguous(t), "noncontiguous probe");
        const int stride = r.width + 128;
        const size_t row_size = dsv41_cpu::bytes(r.width);
        if (at("kv_cpu_write-")) {
            ggml_tensor * src = t->src[1];
            ggml_tensor * ix = t->src[2];
            check(src->type == GGML_TYPE_F32 && ix->type == GGML_TYPE_I64 && src->ne[0] == stride, "shape");
            for (int64_t j = 0; j<src->ne[2]; ++j) {
                auto i = static_cast<int64_t *>(ix->data)[j];
                check(i >= 0 && i<256, "slot");
                r.dummy += i == 255;
                ++r.nw;
                if (r.packed) {
                    check(t->type == GGML_TYPE_I8 && t->nb[2] == row_size, "packed bytes");
                    auto * x = static_cast<const float *>(src->data)+j*stride;
                    auto * y = static_cast<const uint8_t *>(t->data)+i*row_size;
                    uint8_t raw[356];
                    check(dsv41_cpu::encode(x, r.width, raw) && !memcmp(y, raw, row_size), "actual write");
                    r.rows.append(x, stride*sizeof(float));
                    r.rows.append(y, row_size);
                }
            }
        } else if (at("kv_cpu_read-")) {
            check(t->type == GGML_TYPE_F32 && t->ne[0] == stride && t->ne[2] == 256, "read shape");
            const auto * m = static_cast<const float *>(t->src[1]->data);
            r.tmp = std::max(r.tmp, ggml_nbytes(t));
            for (int i = 0; i<256; ++i) {
                bool live = false;
                for (int j = 0; j<t->src[1]->ne[1]; ++j) live |= m[j*256+i] == 0;
                const auto * vw = static_cast<const float *>(t->data)+i*stride;
                if (live) {
                    ++r.nv;
                    r.valid.append(vw, stride*sizeof(float));
                    if (r.packed) {
                        float restored[640];
                        check(dsv41_cpu::decode(static_cast<const uint8_t *>(t->src[0]->data)+i*row_size, r.width, restored)
                                && !memcmp(vw, restored, stride*sizeof(float)), "actual restore");
                    }
                } else {
                    ++r.nh;
                    for (int k = 0; k<stride; ++k) check(dsv41_cpu::bits(vw[k]) == 0, "padding");
                }
            }
        } else if (at("kv_cpu_iq-")) {
            check(t->type == GGML_TYPE_F32 && t->ne[0] == 128, "query shape");
            r.iqtmp = std::max(r.iqtmp, ggml_nbytes(t));
            for (int i = 0; i<ggml_nelements(t); i += 128) {
                ++r.niq;
                auto * x = static_cast<const float *>(t->src[0]->data)+i;
                auto * y = static_cast<const float *>(t->data)+i;
                float restored[128];
                uint8_t raw[68];
                check(dsv41_cpu::encode(x, 0, raw) && dsv41_cpu::decode(raw, 0, restored) &&
                        !memcmp(y, restored, 512), "query restore");
                // Retain every head for independent verification.
                if (r.packed) {
                    r.iq.append(x, 512);
                    r.iq.append(y, 512);
                }
            }
        } else if (at("idx_top_k-") || at("kv_cpu_blocks-")) {
            bool top = at("idx_top_k-");
            check(t->type == GGML_TYPE_I32 && t->ne[0] == (top ? 8:4), "top-k override");
            (top ? r.ix:r.block).append(t->data, ggml_nbytes(t));
        } else if (at("comp_kq_mask-")) {
            check(t->type == GGML_TYPE_F32 && t->ne[0] >= 256 && t->ne[3] == 1, "mask");
            for (int j = 0; j<t->ne[1]; ++j) {
                auto * m = static_cast<const float *>(t->data)+(j+1)*t->ne[0]-256;
                int visible = (r.base+j+1)/(name.back()<'4' ? 2 : 1);
                int kept = 0;
                for (int i = 0; i<256; ++i) {
                    if (m[i] == 0) {
                        check(i<visible, "future token");
                        ++kept;
                    } else check(m[i] == -INFINITY, "invalid mask");
                }
                check(kept <= 8 && (visible == 0 || kept>0), "top-k mask");
                r.sliced += visible>kept;
                ++r.na;
                r.mask.append(m, 1024);
            }
        }
        return true;
    }
};

int step(llama_context * c, int a, int b, run & r) {
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(llama_batch_ext_init(c), llama_batch_ext_free);
    check(batch != nullptr, "batch");
    r.base = a;
    for (int i = a; i<b; ++i) {
        const llama_pos pos = i;
        int j = llama_batch_ext_add_token(batch.get(), 0, (i*37+i*i+17)%128);
        check(j >= 0 && llama_batch_ext_set_pos(batch.get(), j, &pos) &&
                llama_batch_ext_set_output_logits(batch.get(), j, i == b-1), "token");
    }
    int res = llama_process(c, LLAMA_PROCESS_TYPE_DECODE, batch.get());
    if (res) return res;
    auto * logits = llama_get_logits_ith(c, -1);
    check(logits && std::all_of(logits, logits+128, [](float x){return std::isfinite(x);}), "logits");
    r.logits.append(logits, 512);
    r.mem(c);
    return 0;
}

void guard_files(llama_context * c) {
    char path[] = "guard.XXXXXX";
    int fd = mkstemp(path);
    check(fd >= 0 && write(fd, "retain", 6) == 6 && close(fd) == 0, "file sentinel");
    llama_token token = 42;
    size_t cnt = 98;
    uint8_t bytes[64] = {12};
    uint8_t copy[64] = {12};
    check(!llama_state_save_file(c, path, &token, 1) && !llama_state_seq_save_file(c, path, 0, &token, 1), "save");
    check(!llama_state_load_file(c, path, &token, 1, &cnt) && !llama_state_seq_load_file(c, path, 0, &token, 1, &cnt) &&
            cnt == 98 && token == 42, "load");
    check(!llama_state_get_size(c) && !llama_state_get_data(c, bytes, sizeof(bytes)) &&
          !llama_state_seq_get_data(c, bytes, sizeof(bytes), 0) && !memcmp(copy, bytes, 64) &&
          !llama_state_set_data(c, bytes, sizeof(bytes)) && !llama_state_seq_set_data(c, bytes, sizeof(bytes), 0), "memory");
    auto * f = fopen(path, "rb");
    check(f && fread(bytes, 1, 7, f) == 6 && !memcmp(bytes, "retain", 6) && !fclose(f) && !unlink(path), "file changed");
}

void exercise(llama_model * model, std::string mode, std::string name, int threads) {
    if (mode == "default") unsetenv("LLAMA_DSV41_KV_CPU");
    else setenv("LLAMA_DSV41_KV_CPU", mode.c_str(), 1);
    auto cp = llama_context_default_params();
    cp.n_ctx = 256;
    cp.n_batch = 128;
    cp.n_ubatch = 64;
    cp.n_threads = cp.n_threads_batch = threads;
    cp.type_k = cp.type_v = GGML_TYPE_F16;
    cp.offload_kqv = cp.op_offload = false;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.no_perf = false;
    cp.n_seq_max = 1;
    run r;
    r.width = int(model->hparams.n_embd_head_k());
    r.packed = mode == "packed";
    cp.cb_eval = run::eval;
    cp.cb_eval_user_data = &r;
    if (r.packed) {
        for (int i = 0; i<10; ++i) {
            auto bad = cp;
            switch(i) {
                case 0:bad.n_ctx = 128; break;
                case 1:bad.n_ctx = 512; break;
                case 2:bad.n_seq_max = 2; break;
                case 3:bad.n_ubatch = 128; break;
                case 4:bad.type_k = GGML_TYPE_BF16; break;
                case 5:bad.offload_kqv = true; break;
                case 6:bad.op_offload = true; break;
                case 7:bad.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO; break;
                case 8:bad.n_rs_seq = 1; break;
                case 9:setenv("LLAMA_DSV41_KV_CPU", "bad", 1); break;
            }
            check(!llama_init_from_model(model, bad), "unsupported mode accepted");
        }
        setenv("LLAMA_DSV41_KV_CPU", "packed", 1);
    }
    std::unique_ptr<llama_context, decltype(&llama_free)> c(llama_init_from_model(model, cp), llama_free);
    check(c != nullptr, "init");
    auto * kv = dynamic_cast<llama_kv_cache_dsv4 *>(llama_get_memory(c.get()));
    check(kv, "missing kv");
    auto * csa = kv->get_csa()->get_k_storage(2);
    auto * hca = kv->get_hca()->get_k_storage(4);
    size_t comp = ggml_nbytes(csa)+ggml_nbytes(hca);
    const size_t expected = r.packed ? dsv41_cpu::bytes(r.width) : (r.width + 128)*(mode == "default" ? 2 : 4);
    check(ggml_nbytes(csa) == 256*expected && ggml_nbytes(hca) == 256*expected, "cache bytes");
    r.mem(c.get());
    auto id = llama_state_seq_compat_id(c.get());
    std::vector<int> ends{1, 3, 7, 18, 31, 63};
    for (int i = 64; i<76; ++i) ends.push_back(i);
    std::string prefix = name+"."+mode;
    auto forward = [&](){
        int a = 0;
        for (int b:ends) {
            check(!step(c.get(), a, b, r), "decode");
            a = b;
        }
    };
    forward();
    size_t state = llama_state_seq_get_size(c.get(), 0);
    check((state>0) == (mode == "default"), "state guard");
    if (mode != "default") guard_files(c.get());
    check(r.sliced>0 && !r.ix.data.empty(), "no selection");
    if (mode != "default") {
        check(r.nv>0 && r.nh>0 && r.dummy>0 && r.niq>0 && !r.block.data.empty(), "incomplete coverage");
    }
    int reused = llama_perf_context(c.get()).n_reused;
    check(reused>0, "no reuse");
    r.logits.save(prefix+".logits");
    r.ix.save(prefix+".ix");
    r.mask.save(prefix+".mask");
    if (mode != "default") {
        r.valid.save(prefix+".valid");
        r.block.save(prefix+".block");
    }
    if (r.packed) {
        r.rows.save(prefix+".rows");
        r.iq.save(prefix+".iq");
    }
    printf("%s model=%zu context=%zu compute=%zu comp=%zu comp_alloc=%zu raw=%zu tmp=%zu iqtmp=%zu"
           " writes=%d dummy=%d queries=%d visible=%d hidden=%d selections=%d sliced=%d reused=%d state=%zu layout=%llu\n",
           prefix.c_str(), r.model, r.ctx, r.compute, comp, alloc(kv->get_csa())+alloc(kv->get_hca()),
           alloc(kv->get_raw()), r.tmp, r.iqtmp, r.nw, r.dummy, r.niq, r.nv, r.nh, r.na, r.sliced,
           reused, state, (unsigned long long) id);
    fflush(stdout);
    run first = std::move(r);
    r = run{};
    r.width = first.width;
    r.packed = first.packed;
    llama_memory_clear(kv, true);
    forward();
    check(first.logits.data == r.logits.data && first.ix.data == r.ix.data && first.mask.data == r.mask.data &&
            first.block.data == r.block.data && first.valid.data == r.valid.data && first.rows.data == r.rows.data &&
            first.iq.data == r.iq.data, "clear replay");
    if (r.packed) {
        r.poison = true;
        static_cast<uint8_t *>(hca->data)[0] = 0;
        check(step(c.get(), 75, 76, r) != 0, "malformed visible slot");
        llama_memory_clear(kv, true);
        check(step(c.get(), 0, 1, r) != 0, "failed context reused");
    }
}

// Create a mixed-weight control directly from the generated F32 inputs.
using meta_ptr = std::unique_ptr<gguf_context, decltype(&gguf_free)>;

void hybrid(const char * src, const char * dst) {
    ggml_context * data = nullptr;
    meta_ptr meta(gguf_init_from_file(src, {false, &data}), gguf_free);
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(data, ggml_free);
    check(meta && data, "fixture data");
    // The reader assigns data pointers to GGML tensors only. Populate a
    // writer explicitly, including the tensors which stay in F32.
    meta_ptr writer(gguf_init_empty(), gguf_free);
    check(bool(writer), "fixture writer");
    gguf_set_kv(writer.get(), meta.get());
    std::vector<std::vector<uint8_t>> storage;
    size_t n_gate = 0, n_down = 0, n_ple = 0, n_kv = 0;
    for (int64_t i = 0; i < gguf_get_n_tensors(meta.get()); ++i) {
        const std::string name = gguf_get_tensor_name(meta.get(), i);
        ggml_type type;
        auto * t = ggml_get_tensor(data, name.c_str());
        check(t && t->data && t->type == GGML_TYPE_F32, "expected synthetic F32 tensors");
        gguf_add_tensor(writer.get(), t);
        if (name == "per_layer_token_embd.weight") {
            check(t->ne[0] == 256 && t->ne[1] == 5040, "table shape");
            type = GGML_TYPE_Q4_K;
            ++n_ple;
        } else if (name.find(".engram_kv.weight") != std::string::npos) {
            check(t->ne[0] == 6144 && t->ne[1] == 2560, "Engram projection");
            type = GGML_TYPE_Q8_0;
            ++n_kv;
        } else if (name.find(".ffn_down_exps.weight") != std::string::npos) {
            check(t->ne[0] == 256 && t->ne[1] == 512 && t->ne[2] == 8, "down shape");
            type = GGML_TYPE_MXFP4;
            ++n_down;
        } else if (name.find(".ffn_gate_exps.weight") != std::string::npos ||
                   name.find(".ffn_up_exps.weight") != std::string::npos) {
            check(t->ne[0] == 512 && t->ne[1] == 256 && t->ne[2] == 8, "gate / up shape");
            type = GGML_TYPE_Q3_K;
            ++n_gate;
        } else {
            continue;
        }
        const auto rows = ggml_nrows(t);
        storage.emplace_back(ggml_row_size(type, t->ne[0])*rows);
        auto & buf = storage.back();
        check(ggml_quantize_chunk(type, static_cast<const float *>(t->data), buf.data(), 0, rows,
                                  t->ne[0], nullptr) == buf.size(), "quantization length");
        gguf_set_tensor_type(writer.get(), name.c_str(), type);
        gguf_set_tensor_data(writer.get(), name.c_str(), buf.data());
    }
    check(n_gate == 12 && n_down == 6 && n_ple == 1 && n_kv == 2, "mixed inventory");
    check(gguf_write_to_file(writer.get(), dst, false), "write mixed fixture");
}

} // namespace

int main(int argc, char ** argv) {
    try {
        const bool wide = argc == 4 && (!strcmp(argv[3], "--dsv41-kv-d512") || !strcmp(argv[3], "--s1-kv-d512"));
        check(argc == 3 || wide, "args");
        check(!strcmp(argv[2], "1") || !strcmp(argv[2], "2"), "threads");
        const int threads = argv[2][0] - '0';
        std::string name = argv[1];
        check(name == "s1" || name == "quant", "fixture");
        const std::string path = name + "/deepseek41-moe.gguf";
        struct stat st{};
        check(lstat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode) &&
                st.st_size > 0 && st.st_size < 384*1024*1024, "fixture size");
        llama_backend_init();
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        mp.load_mode = LLAMA_LOAD_MODE_MMAP;
        mp.lazy_mode = LLAMA_LAZY_MODE_OFF;
        llama_model_kv_override kv[3] = {};
        strcpy(kv[0].key, "deepseek41.attention.indexer.top_k");
        strcpy(kv[1].key, "deepseek41.attention.indexer.candidate_top_k_blocks");
        kv[0].tag = kv[1].tag = LLAMA_KV_OVERRIDE_TYPE_INT;
        kv[0].val_i64 = 8;
        kv[1].val_i64 = 4;
        mp.kv_overrides = kv;
        std::unique_ptr<llama_model, decltype(&llama_model_free)> m(llama_model_load_from_file(path.c_str(), mp), llama_model_free);
        check(m && llama_model_n_layer(m.get()) == 6 && llama_vocab_n_tokens(llama_model_get_vocab(m.get())) == 128, "model");
        const auto & h = m->hparams;
        check(m->arch == LLM_ARCH_DEEPSEEK41 && h.n_swa == (wide ? 128u : 32u) && h.dsv4_o_group_count == 8 &&
                h.indexer_n_head == (wide ? 32u : 64u) && h.indexer_head_size == 128 && h.indexer_top_k == 8 &&
                h.dsv41_cand_block_size == (wide ? 8u : 4u) && h.dsv41_cand_topk_blocks == 4, "fixture profile");
        for (uint32_t i = 0; i < h.n_layer(); ++i) {
            check(h.n_head(i) == (wide ? 64u : 8u) && h.n_head_kv(i) == 1 && h.n_rot(i) == (wide ? 64u : 32u) &&
                  h.n_embd_head_k(i) == (wide ? 512u : 64u) && h.n_embd_head_v(i) == h.n_embd_head_k(i), "head shape");
        }
        for (auto mode : {"default", "qdq", "packed"}) {
            exercise(m.get(), mode, threads == 1 ? name : name+"2", threads);
        }
        m.reset();
        if (threads == 1 && name == "s1") {
            const char * out = "quant/deepseek41-moe.gguf";
            check(lstat(out, &st) != 0 && errno == ENOENT, "expected fresh fixture directory");
            hybrid(path.c_str(), out);
        }
        llama_backend_free();
    } catch (std::exception & e) {
        fprintf(stderr, "FAIL %s\n", e.what());
        return 1;
    }
    return 0;
}
