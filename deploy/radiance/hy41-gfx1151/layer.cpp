// SPDX-License-Identifier: Apache-2.0
// T2 block-zero attention fixtures. Weights and dimensions come from t2.py.
// Every HIP op gets the same BF16 activation as the corresponding libref call.
// Linear projections are computed on the host. This is not a serving engine.
#include "probe-common.inc"
#include "layer-weights.inc"
#include <cerrno>

using Bf=uint16_t;
using BF=vector<Bf>;
constexpr int M=4,H=32,L=512,D=256,R=64,N=3072,V=8192,HC=4;
static float f32(Bf x){ return rad_bf16_to_f32(x); }
static Bf bf16(float x){ return rad_f32_to_bf16(x); }
template<class T> vector<T> read_tensor(const string& name,size_t count) {
    for(const auto& w:weights) if(name==w.name) {
        check(w.bytes==count*sizeof(T),"fixture dtype/shape");
        FILE *file=fopen(w.file,"rb");
        check(file && !fseek(file,w.offset,SEEK_SET),"fixture offset");
        vector<T> out(count);
        check(fread(out.data(),sizeof(T),count,file)==count,"fixture body");
        check(!fclose(file),"close");
        return out;
    }
    die("unknown tensor");
}
template<class T> static void put(Case& c,const vector<T>& src,Shape dims) {
    constexpr int dt=sizeof(T)==2?RAD_BF16:RAD_F32;
    c.add(dt,dims);
    check((size_t)rad_tensor_numel(&c.t.back())==src.size(),"activation dimension");
    memcpy(c.t.back().data,src.data(),src.size()*sizeof(T));
}
template<class T> static vector<T> output(Case& c,int i) {
    auto t=c.t.at(i);
    check((sizeof(T)==2 && t.dtype==RAD_BF16) || (sizeof(T)==4 && t.dtype==RAD_F32),"dtype");
    auto p=static_cast<T*>(t.data);
    return vector<T>(p,p+rad_tensor_numel(&t));
}
static BF project_cpu(const BF& x,const string& name,int out,int width) {
    check(x.size()==M*width,"projection input");
    auto w=read_tensor<Bf>(name+".weight",out*width);
    BF y(M*out);
    for(int i=0;i<out;++i){
        float acc[M]{};
        for(int j=0;j<width;++j) {
            float weight=f32(w[i*width+j]);
            for(int m=0;m<M;++m) acc[m]+=weight*f32(x[m*width+j]);
        }
        for(int m=0;m<M;++m) y[m*out+i]=bf16(acc[m]);
    }
    return y;
}
static void norm(BF& x,const string& name,int n,int stride) {
    check(x.size()==M*stride && stride>=n,"norm input");
    const auto gain=read_tensor<Bf>(name+".weight",n);
    for(int m=0;m<M;++m) {
        double ss=0;
        auto y=x.data()+m*stride;
        for(int i=0;i<n;++i) ss+=f32(y[i])*f32(y[i]);
        float inv=1/sqrtf(float(ss/n)+1.e-5f);
        for(int i=0;i<n;++i) y[i]=bf16((f32(y[i])*inv)*f32(gain[i]));
    }
}
static void rotate(BF& z,int h,int pitch,int offset,int width) {
    for(int m=0;m<M;++m) for(int j=0;j<h;++j) for(int i=0;i<R/2;++i){
        const int col=m*pitch+j*width+offset+2*i;
        const float arg=m*powf(1e7f,-2.f*i/R);
        float a=f32(z.at(col)), b=f32(z.at(col+1));
        z[col]=bf16(a*cosf(arg)-b*sinf(arg));
        z[col+1]=bf16(b*cosf(arg)+a*sinf(arg));
    }
}
static void layer() {
    // All four streams start from the same deterministic BF16 "embedding" row.
    // These are synthetic inputs, not tokenizer output.
    BF hidden(M*N*HC), x;
    vector<float> post;
    for(int m=0;m<M;++m) for(int j=0;j<N;++j) {
        uint32_t v=uint32_t(m*10363+j+7)*2654435761u;
        v=(v^(v>>16))*2246822519u;
        auto y=bf16((int(v>>16)-32768)*(1.f/1048576));
        for(int h=0;h<HC;++h) hidden[(m*HC+h)*N+j]=y;
    }
    {
        TEST(ihc_pre,RAD_INT("M",M),RAD_INT("n",N),RAD_INT("hc",HC),RAD_INT("rows",8),
             RAD_F64("eps",1e-5),RAD_F64("hc_eps",1e-6),RAD_F64("post_mag",2));
        put(c,hidden,{M,N*HC});
        put(c,read_tensor<float>("hc_attn.fn",8*N*HC),{8,N*HC});
        put(c,read_tensor<float>("hc_attn.scale",2),{2});
        put(c,read_tensor<float>("hc_attn.base",8),{8});
        c.bf({M,N}); c.fp({M,HC}); c.run({4,5},"t2");
        x=output<Bf>(c,4); post=output<float>(c,5);
    }
    norm(x,"attn_norm",N,N);
    BF qa=project_cpu(x,"attn_q_a",1024,N);
    norm(qa,"attn_q_a_norm",1024,1024);
    BF qn=project_cpu(qa,"attn_q_nope",H*192,1024);
    BF qr=project_cpu(qa,"attn_q_rope",H*R,1024);
    rotate(qr,H,H*R,0,R);
    BF kv=project_cpu(x,"attn_kv_a",L+R,N);
    norm(kv,"attn_kv_a_norm",L,L+R);
    rotate(kv,1,L+R,L,R);
    BF gate=project_cpu(x,"attn_gate",V,N);
    BF kvb=read_tensor<Bf>("attn_kv_b.weight",H*448*L);
    auto sinks=read_tensor<float>("attn_sinks.weight",H);
    // One closed group of four actual projected keys and rotated queries.
    {
        BF key=project_cpu(x,"index_key",128,N);
        norm(key,"index_key_norm",128,128);
        TEST(idx_pool_gated,RAD_INT("M",1),RAD_INT("W",1),RAD_INT("n",128),RAD_INT("ratio",4),
             RAD_INT("rotary_dim",R),RAD_STR("mode","imrope_gptj"),RAD_STR("sections","12 10 10"),
             RAD_F64("theta",1e7),RAD_F64("eps",1e-5));
        put(c,key,{M,128});
        put(c,read_tensor<float>("index_pool_value.weight",128*128),{128,128});
        put(c,read_tensor<float>("index_pool_gate.weight",128*128),{128,128});
        put(c,read_tensor<float>("index_ape",M*128),{M,128});
        put(c,read_tensor<float>("index_pool_norm.weight",128),{128});
        c.i32({1,3},{0,0,0}); c.i32({1},{0}); c.bf({1,1,4,32}); c.bf({1,128});
        c.run({7,8},"t2");
        BF iqn=project_cpu(qa,"index_query_nope",16*R,1024);
        BF iqr=project_cpu(qa,"index_query_rope",16*R,1024);
        rotate(iqr,16,16*R,0,R);
        BF iq(M*16*128);
        for(int i=0;i<M*16;++i) {
            copy_n(iqn.data()+i*R,R,iq.data()+i*128);
            copy_n(iqr.data()+i*R,R,iq.data()+i*128+R);
        }
        Case s("idx_score",ref_idx_score,{RAD_INT("n",128),RAD_INT("heads",16),RAD_INT("M",M),RAD_INT("blocks",1)});
        put(s,iq,{M,16,128}); put(s,project_cpu(x,"index_head",16,N),{M,16});
        put(s,output<Bf>(c,7),{1,1,4,32}); s.i32({1,1},{0}); s.i32({2},{0,M});
        s.i32({1},{1}); s.fp({M,1}); s.run({6},"t2");
    }
    auto latent=[&](bool absorb,const BF& z) {
        TEST(mla_project_kv,RAD_INT("M",M),RAD_INT("heads",H),RAD_INT("k_dim",192),
             RAD_INT("v_dim",D),RAD_INT("latent_dim",L),RAD_STR("mode",absorb?"absorb":"expand"),
             RAD_STR("kv_rot","none"));
        put(c,z,{M,H,absorb?192:L}); put(c,kvb,{H*448,L}); c.bf({M,H,absorb?L:D});
        c.run({2},absorb?"t2-absorb":"t2-expand",true);
        return output<Bf>(c,2);
    };
    BF absorbed=latent(true,qn), ao;
    for(bool sel:{false,true}) {
        Case c(sel?"mla_attn_sel_sink":"mla_attn_paged_sink",
               sel?ref_mla_attn_sel_sink:ref_mla_attn_paged_sink,
               {RAD_INT("M",M),RAD_INT("heads",H),RAD_INT("latent_dim",L),RAD_INT("rope_dim",R),
                RAD_INT("block_size",4),RAD_INT("blocks",1),RAD_INT("window",0),RAD_INT("stable",1),
                RAD_INT("kb",2),RAD_INT("hg",1),RAD_F64("scale",0.0625),RAD_STR("kv_dtype","bf16")});
        put(c,absorbed,{M,H,L}); put(c,qr,{M,H,R}); put(c,kv,{1,1,M,L+R});
        if(sel){ c.i32({M,1}); c.i32({M},{1,2,3,4}); }
        else { c.i32({1,1}); c.i32({1},{M}); c.i32({2},{0,M}); }
        put(c,sinks,{H}); c.bf({M,H,L});
        c.run({sel?6:7},"t2",true);
        if(!sel) ao=output<Bf>(c,7);
        else check(ao==output<Bf>(c,6),"CPU mismatch on same causal keys");
    }
    BF expanded=latent(false,ao);
    {
        TEST(gate_mul,RAD_INT("M",M),RAD_INT("n",V));
        put(c,expanded,{M,V}); put(c,gate,{M,V}); c.bf({M,V});
        c.run({2},"t2");
        x=project_cpu(output<Bf>(c,2),"attn_output",N,V);
    }
    norm(x,"attn_post_norm",N,N);
    {
        TEST(ihc_post,RAD_INT("M",M),RAD_INT("n",N),RAD_INT("hc",HC));
        put(c,x,{M,N}); put(c,post,{M,HC}); put(c,hidden,{M,HC*N});
        c.run({2},"t2");
    }
}
int main(int argc,char** argv){
    if(argc!=2 || strcmp(argv[1],"--layer0")) return 2;
    check(rad_plugin_abi_version()==54 && rad_kernel_count()==15 && rad_kernel_schema_count()==15,"ABI");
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
    bench=true;
    layer();
    check(covered.size()==8 && cases==9,"coverage");
    printf("RESULT mode=--layer0 ops=%zu cases=%d outputs=%zu peak_request_bytes=%zu\n",
           covered.size(),cases,elements,peak);
}
