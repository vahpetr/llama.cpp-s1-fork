// [TAG_RAD1_BLOCKS] Optional direct checks against pinned, unmodified
// Radiance libref. See rad1-mistral5-block-reference.sh. Not in CMake.
#pragma once

#include "rad_plugin.h"
#include "ref_ops.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace rad1_m5 {
namespace oracle {

using row = std::vector<float>;
using bytes = std::vector<uint8_t>;
using bvec = std::vector<uint16_t>;
using ivec = std::vector<int32_t>;

inline bvec narrow(const row & x) {
    bvec b(x.size());
    std::transform(x.begin(),x.end(),b.begin(),rad_f32_to_bf16);
    return b;
}

inline RadTensor t(const void * data, uint32_t type, std::initializer_list<size_t> shape) {
    RadTensor u{};
    u.data = const_cast<void *>(data);
    u.dtype = type;
    u.rank = uint32_t(shape.size());
    std::copy(shape.begin(),shape.end(),u.shape);
    rad_tensor_pack(&u);
    return u;
}

inline void call(const char * name, int (*fn)(const RadArgs *, RadStream),
                 std::vector<RadParam> p, std::vector<RadTensor> operands) {
    RadArgs a{};
    a.t = operands.data();
    a.n_t = int(operands.size());
    a.p = p.data();
    a.n_p = int(p.size());
    a.world_size = 1;
    const int rc = fn(&a,nullptr);
    if (rc) {
        throw std::runtime_error(std::string("libref ")+name+" error "+std::to_string(rc));
    }
}

template<typename T>
void exact(const T * expected, const T * got, size_t n, const char * what) {
    for (size_t i = 0; i < n; ++i) {
        if (std::memcmp(expected+i,got+i,sizeof(T))) {
            throw std::runtime_error(std::string(what)+" mismatch at "+std::to_string(i)+
                                     " expected "+std::to_string(expected[i])+" got "+std::to_string(got[i]));
        }
    }
}

inline void checked(const bvec & expected, const row & got, const char * what) {
    row f(expected.size());
    std::transform(expected.begin(),expected.end(),f.begin(),rad_bf16_to_f32);
    exact(f.data(),got.data(),got.size(),what);
}

inline void norm(const row & in, const row & w, const row & bias, const row & got) {
    const auto x = narrow(in);
    const size_t n = in.size();
    bvec y(n);
    const auto a = t(x.data(),RAD_BF16,{1,n});
    const auto g = t(w.data(),RAD_F32,{n});
    const auto out = t(y.data(),RAD_BF16,{1,n});
    if (bias.empty()) {
        call("rmsnorm",ref_rmsnorm,{RAD_INT("n",n),RAD_F64("eps",1e-5)},{a,g,out});
    } else {
        call("layernorm",ref_layernorm,{RAD_INT("n",n),RAD_F64("eps",1e-6)},
             {a,g,t(bias.data(),RAD_F32,{n}),out});
    }
    checked(y,got,"norm");
}

inline void activation(const row & x, bool routed, const row & got) {
    const auto b = narrow(x);
    bvec out(x.size());
    call("relu2",ref_relu2_clamped,{RAD_INT("n",x.size()),RAD_INT("round",routed),RAD_F64("limit",16)},
         {t(b.data(),RAD_BF16,{1,x.size()}),t(out.data(),RAD_BF16,{1,x.size()})});
    checked(out,got,"relu2");
}

inline void plain(const row & x, const bytes & w, const row & y, bool logits) {
    const auto a = narrow(x);
    const auto k = x.size(), n = y.size();
    row out(n);
    call("gemm_nt",ref_gemm_nt,{RAD_INT("N",n),RAD_INT("K",k)},
         {t(a.data(),RAD_BF16,{1,k}),t(w.data(),RAD_BF16,{n,k}),t(out.data(),RAD_F32,{1,n})});
    if (logits) {
        exact(out.data(),y.data(),n,"router logits");
    } else {
        checked(narrow(out),y,"bf16 linear");
    }
}

inline void head(const row & x, const bytes & w, const bytes & scale, const float * logits) {
    const auto a = narrow(x);
    const size_t k = x.size(), n = w.size()/k;
    row decoded(w.size()), y(n);
    for (size_t j = 0; j < w.size(); ++j) {
        uint16_t b;
        std::memcpy(&b,scale.data()+2*(j/128),2);
        decoded[j] = float(int8_t(w[j]))*rad_bf16_to_f32(b);
    }
    call("logits_gemm",ref_logits_gemm,{RAD_INT("n_vocab",n),RAD_INT("n_embd",k)},
         {t(a.data(),RAD_BF16,{1,k}),t(decoded.data(),RAD_F32,{n,k}),t(y.data(),RAD_F32,{1,n})});
    exact(y.data(),logits,n,"head");
}

inline void read(const row & s, const row & r, const row & x) {
    const auto b = narrow(s);
    bvec out(3072);
    call("wres_read",ref_wres_read,{RAD_INT("n",3072),RAD_INT("streams",3)},
         {t(b.data(),RAD_BF16,{1,9216}),t(r.data(),RAD_F32,{3}),t(out.data(),RAD_BF16,{1,3072})});
    checked(out,x,"wres_read");
}

inline void write(const row & old, const row & x, const row & w, const row & r, const row & s) {
    auto out = narrow(old);
    const auto b = narrow(x);
    call("wres_write",ref_wres_write,{RAD_INT("n",3072),RAD_INT("streams",3),RAD_F64("max_forget",0.1)},
         {t(b.data(),RAD_BF16,{1,3072}),{},t(w.data(),RAD_F32,{3}),t(r.data(),RAD_F32,{3}),
          t(out.data(),RAD_BF16,{1,9216})});
    checked(out,s,"wres_write");
}

inline void linear(const row & x, const bytes & w, const bytes & sw, const row & y, bool mx) {
    const size_t n = y.size(), k = x.size(), g = mx ? 32 : 128;
    const auto b = narrow(x);
    bvec z(n);
    bytes codes(k);
    row scale(k/g);
    const auto a = t(codes.data(),mx ? RAD_F8E4M3 : RAD_I8,{1,k});
    const auto s = t(scale.data(),RAD_F32,{1,k/g});
    call("quant",mx ? ref_quant_act_fp8 : ref_had_quant_act_i8g,
         {RAD_INT("n",k),RAD_INT("group",g),RAD_INT("ue8m0",1)},
         {t(b.data(),RAD_BF16,{1,k}),a,s});
    call("gemm_nt_q",ref_gemm_nt_q,
         {RAD_INT("M",1),RAD_INT("N",n),RAD_INT("K",k),RAD_INT("group",g),RAD_STR("dtype",mx?"mxfp4a8":"i8a8h")},
         {a,s,t(w.data(),mx ? RAD_FP4E2M1 : RAD_I8,{n,k}),t(sw.data(),mx ? RAD_E8M0 : RAD_BF16,{n,k/g}),
          t(z.data(),RAD_BF16,{1,n})});
    checked(z,y,mx ? "mxfp4a8" : "i8a8h");
}

inline void router(const row & logits, const row & corr, const int32_t * id, const float * weight) {
    ivec ids(10);
    row weights(10);
    call("router",ref_router_sigmoid_topk,
         {RAD_INT("n_expert",512),RAD_INT("top_k",10),RAD_INT("norm",1),RAD_F64("route_scale",3.16)},
         {t(logits.data(),RAD_F32,{1,512}),t(corr.data(),RAD_F32,{512}),
          t(ids.data(),RAD_I32,{1,10}),t(weights.data(),RAD_F32,{1,10})});
    exact(ids.data(),id,10,"router ID");
    exact(weights.data(),weight,10,"router weight");
}

inline void gather(const row & outputs, const float * weight, const row & sum) {
    const auto b = narrow(outputs);
    bvec y(768);
    ivec sorted(10);
    std::iota(sorted.begin(),sorted.end(),0);
    call("moe_gather",ref_moe_gather,{RAD_INT("n",768),RAD_INT("top_k",10)},
         {t(b.data(),RAD_BF16,{10,768}),t(weight,RAD_F32,{1,10}),t(sorted.data(),RAD_I32,{10}),
          {},{},t(y.data(),RAD_BF16,{1,768})});
    checked(y,sum,"moe_gather");
}

inline void indexer(const row & iq, const row & ik, const float * gate, const void * index, const row & scores) {
    const auto q = narrow(iq), k = narrow(ik);
    const size_t n = scores.size();
    bytes qc(512), kc(128);
    row qs(4), ks(1), z(n);
    const auto codes = t(qc.data(),RAD_F8E4M3,{4,128});
    const auto scales = t(qs.data(),RAD_F32,{4,1});
    call("dsa_quant q",ref_dsa_quant,{RAD_INT("n",128)},{t(q.data(),RAD_BF16,{4,128}),codes,scales});
    call("dsa_quant k",ref_dsa_quant,{RAD_INT("n",128)},
         {t(k.data(),RAD_BF16,{1,128}),t(kc.data(),RAD_F8E4M3,{1,128}),t(ks.data(),RAD_F32,{1,1})});
    const auto * last = static_cast<const uint8_t *>(index)+(n-1)*132;
    exact(kc.data(),last,128,"index cache");
    exact(reinterpret_cast<const uint8_t *>(ks.data()),last+128,4,"index scale");
    int32_t page = 0, pos = int32_t(n-1), cu[2] = {0,1};
    call("dsa_token_score",ref_dsa_token_score,
         {RAD_INT("n",128),RAD_INT("heads",4),RAD_INT("window",0),RAD_INT("block_size",n),RAD_INT("seqs",1)},
         {codes,scales,t(gate,RAD_F32,{1,4}),t(index,RAD_U8,{1,1,n,132}),t(&page,RAD_I32,{1,1}),
          t(&pos,RAD_I32,{1}),t(cu,RAD_I32,{2}),t(z.data(),RAD_F32,{1,n})});
    exact(z.data(),scores.data(),n,"index scores");
}

inline void selected(const row & scores, const ivec & ids) {
    const size_t n = scores.size();
    int32_t page = 0, pos = int32_t(n-1), cu[2] = {0,1}, len = 0;
    ivec out(2048);
    call("dsa_token_select",ref_dsa_token_select,
         {RAD_INT("topk",2048),RAD_INT("window",0),RAD_INT("block_size",n),RAD_INT("seqs",1)},
         {t(scores.data(),RAD_F32,{1,n}),t(&page,RAD_I32,{1,1}),t(&pos,RAD_I32,{1}),t(cu,RAD_I32,{2}),
          t(out.data(),RAD_I32,{1,2048}),t(&len,RAD_I32,{1})});
    if (size_t(len) != ids.size()) {
        throw std::runtime_error("index selection count");
    }
    exact(out.data(),ids.data(),ids.size(),"index selection");
}

inline void gdp(const row & in, const row & ab, const row & kernel, const row & alog,
                const row & bias, const row & gain, const row & history, row & state,
                const row & updated_conv, const row & updated_state, const row & y) {
    const auto b = narrow(in), c = narrow(ab);
    auto h = narrow(history);
    bvec out(1536);
    int32_t slot = 0, cu[2] = {0,1};
    call("gdp_update",ref_gdp_update,
         {RAD_INT("heads",24),RAD_INT("head_k",128),RAD_INT("head_v",64),RAD_INT("householder",3),
          RAD_F64("scale",1.0/std::sqrt(128.0)),RAD_STR("mode","prefill")},
         {t(b.data(),RAD_BF16,{1,3072}),t(b.data()+3072,RAD_BF16,{1,9216}),
          t(b.data()+12288,RAD_BF16,{1,4608}),t(c.data(),RAD_BF16,{1,24}),t(c.data()+24,RAD_BF16,{1,72}),
          t(alog.data(),RAD_F32,{24}),t(bias.data(),RAD_F32,{24}),t(state.data(),RAD_F32,{1,24,64,128}),
          t(&slot,RAD_I32,{1,1}),t(cu,RAD_I32,{2}),{},{},t(out.data(),RAD_BF16,{1,1536}),
          t(kernel.data(),RAD_F32,{16896,4}),t(h.data(),RAD_BF16,{1,16896,3}),{},{},{},
          t(b.data()+16896,RAD_BF16,{1,1536}),t(gain.data(),RAD_F32,{1536})});
    checked(out,y,"gdp_gate");
    checked(h,updated_conv,"conv cache");
    exact(state.data(),updated_state.data(),state.size(),"gdp state");
}

inline void sdsa(const row & qkv, const ivec & ids, const void * cache, size_t n, const row & y) {
    const auto b = narrow(qkv);
    bytes kv(528);
    bvec out(4096);
    int32_t slot = 0, len = int32_t(ids.size());
    call("kv_store",ref_kv_store_fp8ds,{RAD_INT("head_dim",256),RAD_INT("block_size",1)},
         {t(b.data()+4096,RAD_BF16,{1,256}),t(b.data()+4352,RAD_BF16,{1,256}),
          t(&slot,RAD_I32,{1}),t(kv.data(),RAD_U8,{1,1,1,528})});
    exact(kv.data(),static_cast<const uint8_t *>(cache)+528*(n-1),528,"kv_store");
    call("mqa_attn_sparse",ref_mqa_attn_sparse,
         {RAD_INT("heads",16),RAD_INT("head_dim",256),RAD_INT("block_size",1),
          RAD_F64("scale",0.0625),RAD_STR("kv_dtype","fp8_ds")},
         {t(b.data(),RAD_BF16,{1,4096}),t(cache,RAD_U8,{n,1,1,528}),t(ids.data(),RAD_I32,{1,ids.size()}),
          t(&len,RAD_I32,{1}),t(out.data(),RAD_BF16,{1,4096})});
    checked(out,y,"sdsa");
}

} // namespace oracle
} // namespace rad1_m5
