// SPDX-License-Identifier: Apache-2.0
// Deterministic fixtures shared by the CPU reference and the optional HIP runner.
// Never opens a checkpoint, creates a socket, or reads a production request.
#include "rad_plugin.h"
#include "ref_ops.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <numeric>
#include <set>
#include <string>
#include <vector>
#include <unistd.h>
#ifdef DEVICE_TEST
#include <hip/hip_runtime_api.h>
#endif

extern "C" int rad_plugin_open();
using namespace std;
using Bytes=vector<uint8_t>;
using Shape=initializer_list<int64_t>;
using Params=initializer_list<RadParam>;
constexpr size_t guard=256, cap=64u<<20;
static size_t peak=0, elements=0;
static int cases=0;
static bool small=false, bench=false;
static set<string> covered;
static const char* current="";
[[noreturn]] static void die(const char* err, int rc=0) {
    fprintf(stderr,"FAIL %s %s rc=%d\n",current,err,rc); exit(1);
}
static void check(bool ok, const char* err) { if (!ok) die(err); }
#ifdef DEVICE_TEST
static void hip_check(hipError_t err) {
    if (err!=hipSuccess) die(hipGetErrorName(err),err);
}
#endif
struct Case {
    const char* op;
    RadLaunchFn ref;
    vector<RadParam> p;
    vector<RadTensor> t;
    vector<Bytes> cpu;
    uint32_t state=1246;
    explicit Case(const char* op,RadLaunchFn ref, Params params): op(op),ref(ref),p(params) {
        current=op;
        p.push_back(RAD_STR("dtype","bf16"));
    }
    float sample() {
        state=state*1664525u+1013904223u;
        return (int(state>>16)-32768)*(1.f/131072);
    }
    void add(uint32_t dt,Shape dims) {
        auto& m=t.emplace_back();
        m.dtype=dt; m.rank=dims.size();
        copy(dims.begin(),dims.end(),m.shape);
        rad_tensor_pack(&m);
        int64_t n=rad_tensor_numel(&m), bytes=rad_dtype_bytes(dt,n);
        check(bytes>0 && bytes<=cap,"size");
        auto& b=cpu.emplace_back(bytes+2*guard,0xa5);
        m.data=b.data()+guard;
        if (dt==RAD_BF16 || dt==RAD_F32)
            for(int64_t i=0;i<n;++i) rad_store_f32(m.data,dt,i,sample());
        else memset(m.data,0,bytes);
    }
    void bf(Shape s) { add(RAD_BF16,s); }
    void fp(Shape s) { add(RAD_F32,s); }
    void i32(Shape dims,initializer_list<int32_t> vals={}) {
        add(RAD_I32,dims);
        check(vals.size()<=size_t(rad_tensor_numel(&t.back())),"i32 overflow");
        copy(vals.begin(),vals.end(),ptr<int32_t>());
    }
    template<class T> T* ptr(){ return static_cast<T*>(t.back().data); }
    static void intact(const Bytes& b) {
        for(size_t j=0;j<guard;++j)
            check(b[j]==0xa5 && b[b.size()-1-j]==0xa5,"guard overwritten");
    }
    void run(initializer_list<int> outputs,const char* label,bool time=false) {
        const RadKernelInfo* k=nullptr;
        for(int i=0;i<rad_kernel_count();++i)
            if(!strcmp(rad_kernel_at(i)->op,op)) k=rad_kernel_at(i);
        check(k && k->domain==RAD_DOMAIN_DEVICE && k->launch && !k->init,"kernel row");
        RadArgs args{t.data(),int(t.size()),p.data(),int(p.size())};
        args.world_size=1; args.kv_used_max_h=-1; args.wgp_count=20;
        int64_t scratch=k->scratch ? k->scratch(&args) : 0;
        check(scratch>=0 && scratch<=cap,"scratch");
        size_t bytes=(scratch ? scratch+guard*2 : 0);
        for(const auto& b:cpu) bytes+=b.size();
        check(bytes<=(small ? size_t(8<<20) : cap),"budget");
        peak=max(bytes,peak);
        vector<Bytes> initial=cpu;
        int rc=ref(&args,nullptr);
        if(rc) die("libref",rc);
        for(size_t i=0;i<t.size();++i) {
            intact(cpu[i]);
            if(find(outputs.begin(),outputs.end(),i)==outputs.end())
                check(cpu[i]==initial[i],"ref wrote input");
        }
        vector<Bytes> got;
        double us=-1;
#ifdef DEVICE_TEST
        got=initial;
        vector<RadTensor> dt=t;
        args.t=dt.data();
        if(scratch) got.emplace_back(scratch+2*guard,0xa5);
        vector<uint8_t*> device(got.size());
        for(size_t i=0;i<got.size();++i) {
            auto& b=got[i];
            hip_check(hipMalloc(reinterpret_cast<void**>(&device[i]),b.size()));
            hip_check(hipMemcpy(device[i],b.data(),b.size(),hipMemcpyHostToDevice));
            if(i<t.size()) dt[i].data=device[i]+guard;
            else { args.scratch=device[i]+guard; args.scratch_bytes=scratch; }
        }
        auto launch=[&](){
            int status=k->launch(&args,nullptr);
            if(status) die("launch",status);
            hip_check(hipGetLastError());
        };
        launch();
        hip_check(hipDeviceSynchronize());
        if(time && bench) {
            hipEvent_t start,end;
            hip_check(hipEventCreate(&start)); hip_check(hipEventCreate(&end));
            array<float,9> timings{};
            for(float& ms:timings){
                hip_check(hipEventRecord(start,nullptr));
                launch();
                hip_check(hipEventRecord(end,nullptr));
                hip_check(hipEventSynchronize(end));
                hip_check(hipEventElapsedTime(&ms,start,end));
            }
            hip_check(hipEventDestroy(start)); hip_check(hipEventDestroy(end));
            sort(timings.begin(),timings.end());
            us=1000*timings[timings.size()/2];
        }
        for(size_t i=0;i<got.size();++i) {
            auto& b=got[i];
            hip_check(hipMemcpy(b.data(),device[i],b.size(),hipMemcpyDeviceToHost));
            intact(b);
            if(i<t.size() && find(outputs.begin(),outputs.end(),i)==outputs.end())
                check(b==initial[i],"device wrote input");
            hip_check(hipFree(device[i]));
        }
#else
        // The host run checks fixture completeness and finite CPU outputs. It never
        // treats a libref self-comparison as evidence about hardware arithmetic.
        got=cpu;
#endif
        size_t nout=0;
        float max_delta=0;
        for(int i:outputs) {
            auto& x=t.at(i);
            check(initial[i]!=cpu[i],"fixture unchanged");
            const auto dt=x.dtype;
            const auto n=rad_tensor_numel(&x);
            nout+=n;
            if(dt==RAD_I32 || dt==RAD_I64 || !strcmp(op,"mla_kv_split")) {
                check(got[i]==cpu[i],"exact mismatch");
                continue;
            }
            for(int64_t j=0;j<n;++j) {
                float a=rad_load_f32(x.data,dt,j);
                float b=rad_load_f32(got[i].data()+guard,dt,j);
                if(!strcmp(op,"idx_score") && a==-INFINITY && a==b) continue;
                check(isfinite(a) && isfinite(b),"nonfinite");
                float delta=fabsf(a-b);
                max_delta=max(max_delta,delta);
                if(delta>(dt==RAD_F32 ? 3.e-5f+2.e-4f*fabsf(a) : 8.e-4f+0.013f*fabsf(a))) {
                    fprintf(stderr,"%s t%d[%lld] libref=%g got=%g\n",label,i,(long long)j,a,b);
                    die("tolerance");
                }
            }
        }
        covered.insert(op);
        elements+=nout; ++cases;
        printf("PASS %s %s n=%zu bytes=%zu scratch=%lld max_abs=%.8g median_us=%.4f\n",
               op,label,nout,bytes,(long long)scratch,max_delta,us);
        fflush(stdout);
    }
};
#define TEST(OP,...) Case c(#OP,ref_##OP,{__VA_ARGS__})

static void residuals() {
    const int M=3,n=3072,hc=4;
    {
        TEST(gate_mul,RAD_INT("M",M),RAD_INT("n",8192));
        c.bf({M,8192}); c.bf({M,8192}); c.bf({M,8192}); c.run({2},"h32");
    }
    {
        TEST(ihc_pre,RAD_INT("M",M),RAD_INT("n",n),RAD_INT("hc",hc),RAD_INT("rows",hc*2),
             RAD_F64("eps",1e-6),RAD_F64("hc_eps",1e-6),RAD_F64("post_mag",2));
        c.bf({M,n*hc}); c.fp({hc*2,n*hc}); c.fp({2}); c.fp({hc*2});
        c.bf({M,n}); c.fp({M,hc}); c.run({4,5},"fn8");
    }
    {
        TEST(ihc_post,RAD_INT("M",M),RAD_INT("n",n),RAD_INT("hc",hc));
        c.bf({M,n}); c.fp({M,hc}); c.bf({M,n*hc}); c.run({2},"inplace");
    }
    {
        TEST(engram_norm,RAD_INT("M",M),RAD_INT("heads",16),RAD_INT("n",96),RAD_F64("eps",1e-6));
        c.bf({M,16*96}); c.bf({16*96}); c.bf({M,16*96}); c.run({2},"embedding");
    }
    {
        TEST(engram_gate,RAD_INT("M",M),RAD_INT("n",n),RAD_INT("hc",hc),RAD_F64("eps",1e-6));
        c.bf({M,n*hc}); c.bf({M,n}); c.i32({M},{1,0,1});
        c.bf({n*hc}); c.bf({n*hc}); c.bf({n}); c.bf({n*hc}); c.bf({M,n*hc});
        c.run({7},"masked");
    }
    for(int l:{1,4}) {
        Case c(l==1?"engram_ids":"engram_ids_multi",l==1?ref_engram_ids:ref_engram_ids_multi,
               {RAD_INT("M",M),RAD_INT("heads",16),RAD_INT("ngram",3),RAD_INT("n_layers",l),
                RAD_INT("pad",0),RAD_INT("map_size",64),RAD_INT("advance",1)});
        c.i32({M},{31,0,7}); c.i32({1,M+1},{9,2,17,5}); c.i32({2},{0,M});
        c.i32({M},{3,4,5});
        c.i32({l,64}); for(int j=0;j<l*64;++j) c.ptr<int32_t>()[j]=(j*7+1)%63;
        c.add(RAD_I64,{l,3}); for(int j=0;j<l*3;++j) c.ptr<int64_t>()[j]=19+j*2;
        c.add(RAD_I64,{l,16}); fill_n(c.ptr<int64_t>(),l*16,997);
        c.add(RAD_I64,{l,16}); for(int j=0;j<l*16;++j) c.ptr<int64_t>()[j]=997*j;
        c.i32({1},{M}); c.i32({1},{0}); c.i32({l*M,16}); c.i32({M});
        c.run({1,10,11},"ngram3");
    }
}
static void indexer() {
    const int M=3,B=139;
    {
        TEST(idx_score,RAD_INT("n",128),RAD_INT("heads",16),RAD_INT("M",M),RAD_INT("blocks",B));
        c.bf({M,16,128}); c.bf({M,16}); c.bf({B,1,4,32});
        c.i32({2,B});
        for(int i=0;i<2*B;++i) c.ptr<int>()[i]=i%29==0 ? -1 : (i*13)%B;
        c.i32({3},{0,1,M}); c.i32({2},{B-1,33}); c.fp({M,B});
        c.run({6},"ragged-mask",true);
    }
    {
        TEST(idx_pool_gated,RAD_INT("M",M),RAD_INT("W",M),RAD_INT("n",128),RAD_INT("ratio",4),
             RAD_INT("rotary_dim",64),RAD_STR("mode","gptj"),RAD_F64("theta",10000),RAD_F64("eps",1e-6));
        c.bf({M*4,128}); c.fp({128,128}); c.fp({128,128}); c.fp({4,128}); c.fp({128});
        c.i32({M},{0,4,8}); c.i32({M},{2,1,3}); c.bf({4,1,4,32}); c.bf({M,128});
        c.run({7,8},"exact-scatter");
    }
    {
        TEST(dfly_sel,RAD_INT("M",4),RAD_INT("ratio",4),RAD_INT("blocks",8),
             RAD_INT("blocks_in",4),RAD_INT("seqs",1));
        c.i32({1,4},{3,6,5,-1}); c.i32({1},{3}); c.i32({1},{0});
        c.i32({1,8},{3,2,6,5,0,1,7,4}); c.i32({4},{14,15,16,17}); c.i32({2},{0,4});
        c.i32({4,8}); c.i32({4}); c.i32({4}); c.run({6,7,8},"page-cross");
    }
}
static void project(int M,int H,bool absorb,bool rot) {
    TEST(mla_project_kv,RAD_INT("M",M),RAD_INT("heads",H),RAD_INT("k_dim",192),
         RAD_INT("v_dim",256),RAD_INT("latent_dim",512),RAD_STR("mode",absorb?"absorb":"expand"),
         RAD_STR("kv_rot",rot?"wht128":"none"));
    c.bf({M,H,absorb?192:512}); c.bf({H*448,512}); c.bf({M,H,absorb?512:256});
    string label=string(absorb?"absorb":"expand")+(rot?"-rot":"")+"-m"+to_string(M)+"h"+to_string(H);
    c.run({2},label.c_str(),true);
}
static void dense(int bq) {
    const int M=small?5:69,N=M+7,H=small?8:4;
    TEST(attn_kv_sink,RAD_INT("M",M),RAD_INT("N",N),RAD_INT("heads",H),RAD_INT("head_dim",256),
         RAD_INT("window",33),RAD_INT("bq",bq),RAD_F64("scale",0.0625));
    c.bf({M,H,256}); c.bf({N,H,256}); c.bf({N,H,256});
    c.i32({3},{0,2,M}); c.i32({3},{0,7,N}); c.fp({H}); c.bf({M,H,256});
    c.run({6},bq==64?"ragged-bq64":"ragged-bq128",true);
}
static void sink(bool selected,bool quant,int H,int M,int T,int kb,int window,bool stable=true) {
    const int bs=selected ? 4 : 16, B=(T+bs-1)/bs, pages=B+1;
    Case c(selected?"mla_attn_sel_sink":"mla_attn_paged_sink",
           selected?ref_mla_attn_sel_sink:ref_mla_attn_paged_sink,
           {RAD_INT("M",M),RAD_INT("heads",H),RAD_INT("latent_dim",512),RAD_INT("rope_dim",64),
            RAD_INT("block_size",bs),RAD_INT("blocks",B),RAD_INT("window",window),
            RAD_INT("stable",stable),RAD_INT("kb",kb),RAD_INT("hg",1),RAD_F64("scale",0.0625),
            RAD_STR("kv_dtype",quant?"i8":"bf16"),RAD_STR("kv_rot",quant?"wht128":"none")});
    c.bf({M,H,512}); c.bf({M,H,64});
    if(!quant) c.bf({pages,1,bs,576});
    else {
        c.add(RAD_I8,{pages,1,bs,656});
        for(int i=0;i<pages*bs;++i) {
            uint8_t* row=c.ptr<uint8_t>()+i*656;
            for(int j=0;j<512;++j) row[j]=int8_t(c.sample()*480);
            for(int j=0;j<4;++j) rad_store_f32(row+512,RAD_F32,j,0.001f+0.0004f*j);
            for(int j=0;j<64;++j) rad_store_f32(row+528,RAD_BF16,j,c.sample());
        }
    }
    c.i32({selected?M:1,B});
    for(int j=0;j<(selected?M:1)*B;++j) c.ptr<int>()[j]=(pages-1-j%pages);
    if(selected) {
        c.i32({M});
        for(int j=0;j<M;++j) c.ptr<int>()[j]=M>1 && j==0 ? 0 : T-(j%3);
    } else {
        c.i32({1},{T}); c.i32({2},{0,M});
    }
    c.fp({H}); c.bf({M,H,512});
    string label=string(quant?"i8rot":"bf16")+"-h"+to_string(H)+"m"+to_string(M)+"t"+to_string(T)
                 +"-kb"+to_string(kb)+(stable?"":"-fast");
    c.run({selected?6:7},label.c_str(),true);
}
int main(int argc,char** argv) {
    if(argc!=2) return 2;
    small=!strcmp(argv[1],"--small");
    bench=!strcmp(argv[1],"--bench");
    check(small || bench,"expected --small or --bench");
    check(rad_plugin_abi_version()==54 && rad_kernel_count()==15 && rad_kernel_schema_count()==15
          && !rad_kernel_at(-1) && !rad_kernel_at(15),"ABI");
#ifdef DEVICE_TEST
    check(getuid()==65532 && getgid()==65532,"private container user");
    check(rad_plugin_open()==RAD_OK,"visible gfx1151");
    int count=0; hip_check(hipGetDeviceCount(&count)); check(count==1,"visible devices");
    hipDeviceProp_t prop{}; hip_check(hipGetDeviceProperties(&prop,0));
    check(!strcmp(prop.gcnArchName,"gfx1151") && prop.warpSize==32,"architecture");
    printf("test=device gfx=%s wave=%d\n",prop.gcnArchName,prop.warpSize);
#else
    check(access("/dev/kfd",F_OK)!=0 && access("/dev/dri",F_OK)!=0,"host sandbox");
    check(rad_plugin_open()==RAD_E_UNSUPPORTED,"plugin open host refusal");
    printf("test=host no_device=1\n");
#endif
    residuals(); indexer();
    {
        TEST(mla_kv_split,RAD_INT("M",3),RAD_INT("heads",32),RAD_INT("k_dim",192),
             RAD_INT("v_dim",256),RAD_INT("rope_dim",64));
        c.bf({3,32*448}); c.bf({3,64}); c.bf({3,32,256}); c.bf({3,32,256});
        c.run({2,3},"rope-broadcast");
    }
    project(1,8,true,false); project(1,8,false,false);
    dense(64);
    sink(true,true,8,2,129,2,0);
    sink(false,false,8,2,133,2,67);
    if(!small) {
        dense(128);
        project(17,8,true,true); project(17,8,false,false);
        project(1,64,true,false); project(1,64,false,false);
        for(int kb:{1,2}) {
            sink(false,false,64,1,513,kb,512);
            sink(false,false,32,4,257,kb,0);
            sink(true,true,32,3,259,kb,0);
        }
        sink(true,false,32,2,131,2,0,false);
        sink(true,true,8,49,128,2,0);
    }
    check(covered.size()==15,"coverage");
    printf("RESULT mode=%s ops=%zu cases=%d outputs=%zu peak_request_bytes=%zu\n",
           argv[1],covered.size(),cases,elements,peak);
}
