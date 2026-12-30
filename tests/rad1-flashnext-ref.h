// [TAG_RAD1_BLOCKS] Optional bridge to unmodified Radiance 9de96b5f.
// Checks individual operations on the same inputs, not donor end-to-end equivalence.
#pragma once

#include "ref_ops.h"
#include "rad_planes.h"

namespace q38 {
namespace oracle {

using bf16 = std::vector<uint16_t>;
using ints = std::vector<uint64_t>;

inline RadTensor tensor(const void * data, uint32_t type, std::initializer_list<int64_t> shape) {
    RadTensor t{};
    t.data = const_cast<void *>(data);
    t.dtype = type;
    t.rank = shape.size();
    std::copy(shape.begin(), shape.end(), t.shape);
    rad_tensor_pack(&t);
    return t;
}

inline RadTensor bf(const bf16 & x) {
    return tensor(x.data(), RAD_BF16, {1, int64_t(x.size())});
}

inline bf16 narrow(const floats & x) {
    bf16 result;
    result.reserve(x.size());
    for (float v : x) {
        uint32_t bits;
        std::memcpy(&bits, &v, 4);
        require((bits & 65535) == 0, "oracle expected an already rounded BF16 input");
        result.push_back(uint16_t(bits >> 16));
    }
    return result;
}

inline void call(RadLaunchFn ref, std::initializer_list<RadTensor> t, std::initializer_list<RadParam> p) {
    RadArgs a{};
    a.t = t.begin();
    a.n_t = int(t.size());
    a.p = p.begin();
    a.n_p = int(p.size());
    a.world_size = 1;
    const int rc = ref(&a, nullptr);
    if (rc != RAD_OK) {
        throw std::runtime_error("libref rejected inputs: "+std::to_string(rc));
    }
}

inline double max_rms = 0;
inline size_t checks = 0;

inline void projection(const rad1_matrix & m, const floats & input, const activations & a, const floats & y) {
    std::vector<int8_t> codes(input.size());
    floats scales(input.size()/128);
    call(ref_had_quant_act_i8g, {tensor(input.data(), RAD_F32, {1, int64_t(input.size())}),
                               tensor(codes.data(), RAD_I8, {1, int64_t(codes.size())}),
                               tensor(scales.data(), RAD_F32, {1, int64_t(scales.size())})},
         {RAD_INT("n", input.size()), RAD_INT("group", 128)});
    require(codes == a.codes && scales == a.scales, "libref FWHT128 activation codes or scales");
    // Decode the canonical matrix all the way to logical FP32, independently
    // of the GGML test's bitstream unpacking, lookup and grouped integer dots.
    const auto w = upstream_decode(m);
    const auto x = a.logical();
    double ss = 0, err = 0;
    for (size_t r = 0; r < m.rows; ++r) {
        double dot = 0, sum_abs = 0;
        for (size_t i = 0; i < m.cols; ++i) {
            const double term = double(w[r*m.cols+i])*x[i];
            dot += term;
            sum_abs += std::abs(term);
        }
        const double diff = dot-y[r];
        if (!(std::abs(diff) <= 2.e-5*sum_abs+1.e-5)) {
            throw std::runtime_error(m.name+" FP32 mismatch row "+std::to_string(r));
        }
        err += diff*diff;
        ss += dot*dot;
    }
    const double rms = std::sqrt(err/std::max(ss, 1.e-30));
    require(rms <= 1.e-4, "projection relative RMS drift");
    max_rms = std::max(max_rms, rms);
    ++checks;
}

inline bytes join(const rad1_matrix & m) {
    RadEncoding enc{};
    RadTensor p[2];
    int sel[] = {0, 1};
    enc.n_planes = 2;
    for (int i = 0; i < 2; ++i) {
        const auto & plane = m.planes[i];
        auto & e = enc.plane[i];
        rad_enc_copy_str(e.role, plane.role.c_str());
        e.block[0] = plane.br;
        e.block[1] = plane.bc;
        e.dtype = plane.dtype;
        e.kind = plane.kind;
        p[i] = tensor(plane.data.data(), e.dtype, {int64_t(m.rows), int64_t(m.cols/plane.bc)});
    }
    RadLayout layout{};
    require(rad_planes_layout(&enc, sel, p, 2, &layout) == RAD_OK, "HC plane layout");
    bytes buf(layout.bytes);
    require(rad_planes_relayout(&enc, sel, p, 2, buf.data(), layout.bytes) == RAD_OK, "HC join");
    return buf;
}

inline void dense(const rad1_matrix & m, const floats & x, const floats & result) {
    floats y(m.rows);
    call(ref_gemm_nt, {tensor(x.data(), RAD_F32, {1, int64_t(x.size())}),
                       tensor(m.planes[0].data.data(), RAD_BF16, {int64_t(m.rows), int64_t(m.cols)}),
                       tensor(y.data(), RAD_F32, {1, int64_t(m.rows)})}, {});
    require(y == result, "libref dense projection");
}

inline void head(const floats & x, rad1_matrix m, const bytes & codes, const bytes & scales,
                 size_t n, const float * output) {
    m.rows = n;
    m.planes[0].data = codes;
    m.planes[1].data = scales;
    auto b = join(m);
    floats y(n);
    call(ref_logits_gemm, {bf(narrow(x)), tensor(b.data(), RAD_I8, {int64_t(n), int64_t(x.size())}),
                          tensor(y.data(), RAD_F32, {1, int64_t(n)})}, {});
    require(std::equal(y.begin(), y.end(), output), "libref logits");
}

inline void hc_read(const floats & h, const floats & gain, const rad1_matrix & dn, const rad1_matrix & up,
                    const rad1_matrix * iw, const floats & x, const floats * inj) {
    const auto down = join(dn), upper = join(up);
    const auto inp = narrow(h), w = narrow(gain);
    bf16 y(2560), inject(4);
    call(ref_hc_read, {bf(inp), bf(w), tensor(down.data(), RAD_F8E4M3, {320, 10240}),
                       tensor(upper.data(), RAD_F8E4M3, {10240, 320}),
                       iw ? tensor(iw->planes[0].data.data(), RAD_BF16, {4, 10240}) : RadTensor{},
                       bf(y), inj ? bf(inject) : RadTensor{}},
         {RAD_INT("n", 2560), RAD_INT("hc", 4), RAD_INT("lowrank", 320), RAD_F64("wadd", 1.0)});
    require(y == narrow(x) && (!inj || inject == narrow(*inj)), "libref HC output");
}

inline void router(const floats & logits, const std::array<int, 10> & ids, const std::array<float, 10> & w) {
    std::array<int, 10> rid{};
    bf16 rw(10);
    const auto x = narrow(logits);
    call(ref_router_topk, {bf(x), tensor(rid.data(), RAD_I32, {1, 10}), bf(rw)},
         {RAD_INT("n_expert", 512), RAD_INT("top_k", 10), RAD_INT("norm", 1)});
    require(rid == ids && rw == narrow(floats(w.begin(), w.end())), "libref top-10 IDs or probabilities");
}

inline void ngram(const std::vector<int> & ids, size_t pos, const ints & mult, const ints & sizes,
                  const ints & offsets, const ints & result) {
    int window[] = {pos >= 2 ? ids[pos-2] : eos_id, pos ? ids[pos-1] : eos_id};
    int cu[] = {0, 1};
    ints rows(16);
    call(ref_ngram_ids,
         {tensor(&ids[pos], RAD_I32, {1}), tensor(window, RAD_I32, {1, 2}), tensor(cu, RAD_I32, {2}),
          tensor(mult.data(), RAD_I64, {3}), tensor(sizes.data(), RAD_I64, {16}),
          tensor(offsets.data(), RAD_I64, {16}), {}, {}, {}, tensor(rows.data(), RAD_I64, {1, 16})},
         {RAD_INT("ngram", 3), RAD_INT("heads", 16), RAD_INT("eos", eos_id)});
    require(rows == result, "libref ngram hashes");
}

inline void ple(const floats & k, const floats & q, const floats & v, const floats & wk,
                const floats & wq, const floats & wc, const floats & gv, const floats & gvn) {
    bf16 a(10240), b(10240);
    call(ref_ple_gate,
         {bf(narrow(k)), bf(narrow(q)), bf(narrow(v)), bf(narrow(wk)),
          bf(narrow(wq)), bf(narrow(wc)), bf(a), bf(b)},
         {RAD_INT("n", 2560), RAD_INT("hc", 4), RAD_F64("wadd", 1.0)});
    require(a == narrow(gv) && b == narrow(gvn), "libref PLE gate");
}

inline void gdn(floats state, const floats & qkv, const floats & inz, const floats & ab, const floats & alog,
                const floats & dt, const floats & w, const floats & next, const floats & y) {
    int cu[] = {0, 1};
    auto matrix = tensor(state.data(), RAD_F32, {1, 48, 128, 128});
    std::swap(matrix.stride[2], matrix.stride[3]);
    bf16 o(y.size());
    call(ref_gdn_recurrent_update,
         {tensor(qkv.data(), RAD_F32, {1, 16, 128}), tensor(qkv.data()+2048, RAD_F32, {1, 16, 128}),
          tensor(qkv.data()+4096, RAD_F32, {1, 48, 128}), tensor(ab.data(), RAD_F32, {1, 48}),
          tensor(ab.data()+48, RAD_F32, {1, 48}), bf(narrow(alog)), bf(narrow(dt)), matrix, {}, {},
          tensor(cu, RAD_I32, {2}), tensor(inz.data()+10240, RAD_F32, {1, 48, 128}),
          bf(narrow(w)), tensor(o.data(), RAD_BF16, {1, 48, 128})},
         {RAD_INT("head_k", 128), RAD_INT("head_v", 128), RAD_STR("act", "sigmoid"),
          RAD_F64("scale", 1./std::sqrt(128.))});
    require(next == state, "libref GDN FP32 state");
    require(narrow(y) == o, "libref GDN BF16 output");
}

inline void conv(floats history, const floats & x, const floats & taps, int dil, const floats * residual,
                 const floats & next, const floats & out) {
    const int64_t n = int64_t(out.size());
    const auto inp = tensor(x.data(), RAD_F32, {1, n});
    const auto w = tensor(taps.data(), RAD_F32, {n, 4});
    auto st = tensor(history.data(), RAD_F32, {1, n, 3*dil});
    st.stride[1] = 1;
    st.stride[2] = n;
    int cu[] = {0, 1};
    bf16 y(n);
    if (dil == 1) {
        require(n == 10240, "GDN conv input");
        call(ref_gdn_conv_update,
             {inp, w, {}, st, {}, {}, tensor(cu, RAD_I32, {2}),
              tensor(y.data(), RAD_BF16, {1, 16, 128}), tensor(y.data()+2048, RAD_BF16, {1, 16, 128}),
              tensor(y.data()+4096, RAD_BF16, {1, 48, 128})},
             {RAD_INT("head_k", 128), RAD_INT("head_v", 128), RAD_INT("conv_width", 4)});
    } else {
        call(ref_ple_conv, {inp, w, st, tensor(cu, RAD_I32, {2}), residual ? bf(narrow(*residual)) : RadTensor{},
                            {}, {}, {}, bf(y)},
             {RAD_INT("n", n), RAD_INT("width", 4), RAD_INT("dilation", dil)});
    }
    require(y == narrow(out) && history == next, "libref conv output or history");
}

inline void attention(const layer_state & s, size_t pos, const floats & pre_qg, const floats & pre_k,
                      const floats & qw, const floats & kw, const floats & qg, const floats & k,
                      const floats & out) {
    floats qkv(28*256);
    for (int h = 0; h < 24; ++h) {
        std::copy_n(pre_qg.begin()+512*h, 256, qkv.begin()+256*h);
    }
    std::copy(pre_k.begin(), pre_k.end(), qkv.begin()+24*256);
    auto rot = narrow(qkv);
    int position = int(pos);
    call(ref_qk_norm_rope, {bf(rot), tensor(&position, RAD_I32, {1}), bf(narrow(qw)), bf(narrow(kw))},
         {RAD_INT("head_dim", 256), RAD_INT("n_head", 24), RAD_INT("n_head_kv", 2),
          RAD_INT("rotary_dim", 64), RAD_F64("theta", 1.e7), RAD_F64("wadd", 1.)});
    for (int h = 0; h < 24; ++h) {
        std::copy_n(qg.begin()+512*h, 256, qkv.begin()+256*h);
    }
    std::copy(k.begin(), k.end(), qkv.begin()+24*256);
    require(rot == narrow(qkv), "libref QK normalization or RoPE");
    const int64_t count = int64_t(pos)+1;
    int cu[] = {0, 1}, kv[] = {0, int(count)};
    auto query = tensor(qg.data(), RAD_F32, {1, 24, 256});
    query.stride[1] = 512;
    query.stride[0] = 24*512;
    bf16 result(24*256);
    call(ref_attn_cross,
         {query, tensor(s.keys.data(), RAD_F32, {count, 2, 256}),
          tensor(s.values.data(), RAD_F32, {count, 2, 256}), tensor(cu, RAD_I32, {2}),
          tensor(kv, RAD_I32, {2}), tensor(result.data(), RAD_BF16, {1, 24, 256})},
         {RAD_INT("head_dim", 256), RAD_INT("gqa", 12)});
    for (size_t i = 0; i < result.size(); ++i) {
        uint32_t bits = uint32_t(result[i]) << 16;
        float value;
        std::memcpy(&value, &bits, 4);
        const float gate = qg[(i/256)*512+256+i%256];
        value *= 1.f/(1.f+float(std::exp(-double(gate))));
        std::memcpy(&bits, &value, 4);
        result[i] = uint16_t((bits+0x7fff+((bits >> 16)&1)) >> 16);
    }
    require(result == narrow(out), "libref dense QSA output");
}

} // namespace oracle
} // namespace q38
