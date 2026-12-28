#pragma once

// [TAG_DSV41_KV_GGML] Reuse the standalone oracle, including each single-stage negative case.
#include "ggml-vulkan-dsv41.h"
#include "ggml-alloc.h"

#include <cerrno>
#include <unistd.h>

#ifdef DSV41_KV_TEST_GRAPH_RADV
#include "ggml-vulkan-dsv41-radv.h"
#endif

struct runner {
    ggml_backend_t backend = nullptr;
    uint calls[5]{}, rejected[5]{};
    unsigned long long elapsed[5]{};
    uint cpu_refused = 0;

    runner() {
#ifdef DSV41_KV_TEST_GRAPH_RADV
        if (!dsv41_vk::radv_environment()) dsv41_vk::refuse_radv("environment");
        REQUIRE(ggml_backend_vk_get_device_count() == 1);
        backend = ggml_backend_vk_init(0);
        uint32_t counts[5];
        REQUIRE(dsv41_vk::radv_counts(backend,counts));
        for (auto v : counts) REQUIRE(v == 0);
        std::puts("backend=ggml-vulkan hardware=radv");
#else
#line 17
        const auto env_is = [](const char * name, const char * value) {
            const char * p = std::getenv(name);
            return p && std::strcmp(p,value) == 0;
        };
        REQUIRE(env_is("VK_DRIVER_FILES","/usr/share/vulkan/icd.d/lvp_icd.json"));
        REQUIRE(env_is("GGML_VK_VISIBLE_DEVICES","0"));
        REQUIRE(!std::getenv("VK_ICD_FILENAMES") && !std::getenv("VK_ADD_DRIVER_FILES"));
        for (auto path : {"/dev/dri","/dev/kfd","/dev/nvidiactl"}) {
            REQUIRE(access(path,F_OK) != 0 && errno == ENOENT);
        }
        REQUIRE(ggml_backend_vk_get_device_count() == 1);
        char name[256]{};
        ggml_backend_vk_get_device_description(0,name,sizeof(name));
        REQUIRE(!std::strncmp(name,"llvmpipe",8));
        backend = ggml_backend_vk_init(0);
        REQUIRE(backend && ggml_backend_is_vk(backend));
        std::puts("backend=ggml-vulkan software=llvmpipe");
#endif
    }

#line 36
    static uint16_t checked(size_t size) {
        REQUIRE(size <= capacity);
        return static_cast<uint16_t>(size);
    }

    static dsv41_vk::probe descriptor(uint mode, const params & p, const buffers & b) {
        return {checked(p.width), checked(p.rows), checked(p.heads), checked(p.tokens),
                checked(p.in_k), checked(p.in_q), checked(p.out_k), checked(p.out_q),
                checked(p.picks), checked(p.step_k), checked(p.step_score), checked(mode),
                checked(b.src.size()), checked(b.cache.size()), checked(b.aux.size()), checked(b.dst.size())};
    }

    // Only the Vulkan backend sees this graph. No registry, scheduler, CPU backend or intermediate transfer.
    uint run(uint mode, const params & p, buffers & b) {
        const auto cfg = descriptor(mode,p,b);
        REQUIRE(cfg.valid());
        const auto push = cfg.params();
        REQUIRE(!std::memcmp(&push,&p,sizeof(p)));
        ggml_context * ctx = ggml_init({256*1024,nullptr,true});
        REQUIRE(ctx);
        auto * work = ggml_new_tensor_1d(ctx,GGML_TYPE_I32,cfg.work_words());
        auto * input = ggml_new_tensor_1d(ctx,GGML_TYPE_F32,cfg.input_words());
        auto * node = dsv41_vk::make_probe(ctx,work,input,cfg,&cpu_refused);
        REQUIRE(node && node->op == GGML_OP_CUSTOM && node->view_src == work);
        // Exercise the refusal callback before allocation, with a different flag from the execution guard.
        ggml_custom_op_t refuse{};
        std::memcpy(&refuse,node->op_params,sizeof(refuse));
        REQUIRE(refuse);
        uint trial = 0;
        refuse(node,1,2,&trial);
        REQUIRE(!trial);
        refuse(node,0,2,&trial);
        REQUIRE(trial == 1 && !cpu_refused);
        auto * other = ggml_custom_inplace(ctx,work,&input,1,[](ggml_tensor *,int,int,void *){},1,&cpu_refused);
        std::memcpy(other->op_params+GGML_INTERNAL_OP_PARAMS,&cfg,sizeof(cfg));
        auto * graph = ggml_new_graph_custom(ctx,8,false);
        ggml_build_forward_expand(graph,node);
        REQUIRE(ggml_graph_n_nodes(graph) == 1 && ggml_graph_node(graph,0) == node);
        auto buffer = ggml_backend_alloc_ctx_tensors(ctx,backend);
        REQUIRE(buffer && ggml_backend_buffer_get_type(buffer) == ggml_backend_vk_buffer_type(0));
        REQUIRE(!ggml_backend_supports_op(backend,other));
        auto bad = cfg;
        bad.mode = 5;
        REQUIRE(!dsv41_vk::make_probe(ctx,work,input,bad,&cpu_refused));
        bad = cfg;
        --bad.input;
        std::memcpy(node->op_params+GGML_INTERNAL_OP_PARAMS,&bad,sizeof(bad));
        REQUIRE(!ggml_backend_supports_op(backend,node));
        std::memcpy(node->op_params+GGML_INTERNAL_OP_PARAMS,&cfg,sizeof(cfg));
        node->src[2] = input;
        REQUIRE(!ggml_backend_supports_op(backend,node));
        node->src[2] = nullptr;
        void * saved = input->data;
        input->data = work->data;
        REQUIRE(!ggml_backend_supports_op(backend,node));
        input->data = saved;
        input->view_offs = 4;
        REQUIRE(!ggml_backend_supports_op(backend,node));
        input->view_offs = 0;
        REQUIRE(ggml_backend_supports_op(backend,node));

        words src(cfg.input_words(),guard), out(cfg.work_words(),guard);
        std::copy(b.src.begin(),b.src.end(),src.begin()+dsv41_vk::margin);
        std::copy(b.cache.begin(),b.cache.end(),out.begin()+cfg.cache_begin());
        std::copy(b.aux.begin(),b.aux.end(),out.begin()+cfg.aux_begin());
        std::copy(b.dst.begin(),b.dst.end(),out.begin()+cfg.result_begin());
        ggml_backend_tensor_set(input,src.data(),0,src.size()*4);
        ggml_backend_tensor_set(work,out.data(),0,out.size()*4);
        auto start = std::chrono::steady_clock::now();
        REQUIRE(ggml_backend_graph_compute(backend,graph) == GGML_STATUS_SUCCESS);
        elapsed[mode] += std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now()-start).count();
        REQUIRE(!cpu_refused);
        ++calls[mode];

        words got(out.size()), reread(src.size());
        ggml_backend_tensor_get(node,got.data(),0,got.size()*4);
        ggml_backend_tensor_get(input,reread.data(),0,reread.size()*4);
        REQUIRE(src == reread);
        const uint status = got[cfg.result_begin()];
        rejected[mode] += status != 0;
        auto consume = [&](uint at, words & dst) {
            const auto first = got.begin()+at;
            std::copy_n(first,dst.size(),out.begin()+at);
            if (mode != dsv41_vk::chain || !status) {
                std::copy_n(first,dst.size(),dst.begin());
            }
        };
        if (mode == PACK || mode == dsv41_vk::chain) consume(cfg.cache_begin(),b.cache);
        if (mode == TOPK || mode == dsv41_vk::chain) consume(cfg.aux_begin(),b.aux);
        consume(cfg.result_begin(),b.dst);
        REQUIRE(out == got); // includes outer canaries, alignment gaps and all read-only ranges
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        return status;
    }

    void submit(op which, const params & p, buffers & b) {
        run(which,p,b);
    }

    void integrated(const example & e) {
        constexpr uint chain = dsv41_vk::chain;
        auto b = e.b;
        auto p = descriptor(chain,e.p,b);
        REQUIRE(p.valid());
        auto bad = p; bad.rows = 65; REQUIRE(!bad.valid());
        bad = p; --bad.result; REQUIRE(!bad.valid());
        bad = p; --bad.cache; REQUIRE(!bad.valid());
        bad = p; --bad.aux; REQUIRE(!bad.valid());
        bad = p; bad.out_k = 1; REQUIRE(!bad.valid());
        std::fill(b.cache.begin(),b.cache.end(),guard);
        std::fill(b.aux.begin()+e.pick_start,b.aux.end(),guard);
        REQUIRE(run(chain,e.p,b) == 0);
        REQUIRE(b.cache == e.b.cache && b.aux == e.b.aux && b.dst == e.expected);

        // A bad pack sees a previously valid cache. Later dispatches cannot clear the sticky error.
        b = e.b;
        b.src[4] = 0x7fc00000u;
        REQUIRE(run(chain,e.p,b) == 2);
        REQUIRE(b.cache == e.b.cache && b.aux == e.b.aux && b.dst == e.b.dst);
        std::printf("chain_width=%u stride=%u input=%u work=%u rejected=1\n",
                    e.p.width,e.p.step_k,4*p.input_words(),4*p.work_words());
    }

    void finish() {
        const uint expected[] = {32,28,24,16,8};
        const uint invalid[] = {28,24,16,8,4};
        for (uint j=0; j<5; ++j) {
            REQUIRE(calls[j] == expected[j] && rejected[j] == invalid[j]);
            std::printf("op=%u graphs=%u rejected=%u compute_ns=%llu\n",j,calls[j],rejected[j],elapsed[j]);
        }
        REQUIRE(cpu_refused == 0);
        std::puts("single=100 chain=8 cpu_fallback=0");
#ifdef DSV41_KV_TEST_GRAPH_RADV
        uint32_t counts[5];
        REQUIRE(dsv41_vk::radv_counts(backend,counts));
        uint32_t total = 0;
        for (unsigned j = 0; j < 4; ++j) {
            REQUIRE(counts[j] == expected[j] + expected[4]);
            total += counts[j];
        }
        REQUIRE(total == 132 && counts[4] == 24);
        std::printf("dispatch=%u pack=%u score=%u gather=%u rank=%u barriers=%u\n",
                    total,counts[0],counts[1],counts[2],counts[3],counts[4]);
#endif
        ggml_backend_free(backend);
    }
};
