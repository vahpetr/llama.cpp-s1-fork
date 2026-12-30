// [TAG_RAD1_BLOCKS] DIAG 0614. Adapted from Radiance 9de96b5f,
// arch/qwen4exp_fp8/qwen4exp_fp8.cpp and libref/ref_{hc,moe,gdn,ngram,ple,attn}.cpp.
// Copyright 2026 Deadcode and the radiance contributors, Apache-2.0.
// Diagnostic only. GGML custom nodes use a single CPU task and one sequence.
// By default each layer is shared by the prompt rows, then released. Optional
// session caches keep U5, HC and LM projections. Experts and PLE stay lazy.
#include "rad1-flashnext.h"
#include "rad1-graph.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define FLASHNEXT_AVX2
#endif

#ifdef RAD1_FLASHNEXT_REF
#include "rad1-flashnext-ref.h"
#endif

namespace q38 {
namespace {

using std::string;
constexpr int hidden = 2560, streams = 4, width = hidden*streams;
constexpr int top = 10, experts = 512, head = 128, vheads = 48, kheads = 16;
constexpr int qhead = 256, heads = 24, kv = 2;
constexpr float eps = 1.e-6f;

template<typename T>
T read(const bytes & b, size_t i) {
    T value;
    std::memcpy(&value, b.data()+i*sizeof(T), sizeof(T));
    return value;
}

float from_bf(const bytes & b, size_t i) {
    const uint32_t v = uint32_t(read<uint16_t>(b, i)) << 16;
    float f;
    std::memcpy(&f, &v, 4);
    return f;
}

float bf(float x) {
    uint32_t v;
    std::memcpy(&v, &x, 4);
    v = (v + 0x7fffu + ((v >> 16) & 1u)) & 0xffff0000u;
    std::memcpy(&x, &v, 4);
    return x;
}

void finite(const floats & x) {
    for (float v : x) {
        require(std::isfinite(v), "non-finite Flash-Next activation");
    }
}

float exp32(float x) { return float(std::exp(double(x))); }
float sigmoid(float x) { return 1.f/(1.f + exp32(-x)); }
float silu(float x) { return x * sigmoid(x); }

float fp8(uint8_t b) {
    static const auto lut = [] {
        std::array<float, 256> table{};
        for (int i = 0; i < 256; ++i) {
            const int e = i >> 3 & 15, m = i & 7;
            table[i] = std::ldexp(float(e ? 8 + m : m), e ? e-10 : -9) * (i < 128 ? 1 : -1);
        }
        table[127] = table[255] = NAN;
        return table;
    }();
    return lut[b];
}

void shape(const rad1_matrix & m, std::initializer_list<uint64_t> dims) {
    if (m.shape != std::vector<uint64_t>(dims)) {
        throw std::runtime_error("wrong Flash-Next shape for " + m.name);
    }
}

void plane(const rad1_matrix & m, size_t i, uint32_t type, uint64_t br, uint64_t bc, uint64_t n) {
    const auto & p = m.planes.at(i);
    if (p.role != (i == 0 ? "codes" : "scale") || p.dtype != type || p.kind != 0 ||
        p.br != br || p.bc != bc || p.er || p.ec || p.bytes != n) {
        throw std::runtime_error("wrong Flash-Next encoding for " + m.name);
    }
}

void plain(const rad1_matrix & m, uint32_t dtype = 3) {
    require(m.scheme == "plain" && m.transform.empty() && m.planes.size() == 1, "expected plain tensor");
    plane(m, 0, dtype, 1, 1, m.rows*m.cols*(dtype == 3 ? 2 : 8));
}

void affine(const rad1_matrix & m, uint32_t dtype, size_t group, bool rotate) {
    require(m.scheme == "affine" && m.transform == (rotate ? "fwht128" : "") &&
            m.planes.size() == 2, "expected affine tensor");
    plane(m, 0, dtype, 1, 1, m.rows*m.cols);
    if (group == 0) {
        plane(m, 1, 3, 0, 0, 2);
    } else {
        const bool hc = dtype == 4;
        plane(m, 1, hc ? 1 : 3, 1, group, m.rows*m.cols/group*(hc ? 4 : 2));
    }
}

// Read little-endian BF16 without creating an expanded copy of a matrix.
floats dense(const rad1_matrix & m, const floats & x) {
    plain(m);
    const auto & b = m.planes[0].data;
    floats y(m.rows);
    for (size_t r = 0; r < m.rows; ++r) {
        float sum = 0;
        for (size_t c = 0; c < m.cols; ++c) {
            sum += x[c]*from_bf(b, r*m.cols+c);
        }
        y[r] = sum;
    }
    finite(y);
#ifdef RAD1_FLASHNEXT_REF
    oracle::dense(m, x, y);
#endif
    return y;
}

floats mix(const rad1_matrix & m, const floats & x, size_t group) {
    affine(m, 4, group, false);
    const auto & c = m.planes[0].data;
    const auto & s = m.planes[1].data;
    floats y(m.rows);
    for (size_t r = 0; r < m.rows; ++r) {
        float sum = 0;
        for (size_t j = 0; j < m.cols; j += group) {
            const size_t i = r*m.cols+j;
            const float scale = read<float>(s, i/group);
            require(std::isfinite(scale), "invalid HC scale");
            for (size_t k = 0; k < group; ++k) {
                sum += x[j+k] * (fp8(c[i+k])*scale);
            }
        }
        y[r] = sum;
    }
    return y;
}

void i8_tiles(const activations & a, const bytes & codes, const bytes & scales,
              size_t rows, float * result) {
    const size_t cols = a.codes.size();
    require(codes.size() == rows*cols && scales.size() == rows*cols/64, "invalid I8 slice");
    for (size_t r = 0; r < rows; ++r) {
        float sum = 0;
        for (size_t c = 0; c < cols; c += 128) {
            const size_t i = r*cols+c;
            int dot = 0;
            for (size_t j = 0; j < 128; ++j) {
                dot += int(int8_t(codes[i+j])) * a.codes[c+j];
            }
            sum += float(dot) * (a.scales[c/128] * from_bf(scales, i/128));
        }
        result[r] = sum;
    }
}

struct bank {
    const rad1_reader & reader;
    const string prefix;
    std::unordered_map<string, rad1_matrix> matrices;
    // Exactly one U5 projection per layer (inz or qg). Default lifetime is
    // one prompt chunk. --cache-trunk retains this packed form per session.
    std::unique_ptr<weights> local;
    std::unique_ptr<weights> * packed = &local;
    mixer_cache * mixers = nullptr;
    double packing_seconds = 0;
    double mixer_pack_seconds = 0;

    bank(const rad1_reader & r, const string & p) : reader(r), prefix(p) {}

    const rad1_matrix & get(const string & key, std::initializer_list<uint64_t> dims) {
        auto it = matrices.find(key);
        if (it == matrices.end()) {
            shape(reader.info(prefix+key), dims);
            it = matrices.emplace(key, reader.load(prefix+key)).first;
        }
        shape(it->second, dims);
        return it->second;
    }

    floats vector(const string & key, size_t count, bool conv = false) {
        const auto & m = conv ? get(key, {count, 1, 4}) : get(key, {count});
        plain(m);
        floats w(count*(conv ? 4 : 1));
        for (size_t i = 0; i < w.size(); ++i) {
            w[i] = from_bf(m.planes[0].data, i);
        }
        finite(w);
        return w;
    }

    floats project(const string & key, const floats & x, size_t rows, bool u5 = false) {
        floats y(rows);
        activations a;
        a.quantize(x.data(), x.size());
        if (u5) {
            if (!*packed) {
                get(key, {rows, x.size()});
                auto & w = matrices.at(key);
                const auto t = std::chrono::steady_clock::now();
                validate_projection(w, false, true);
                *packed = std::make_unique<weights>(w);
                packing_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count();
            }
            require((*packed)->rows == rows && (*packed)->cols == x.size(), "wrong U5 cache shape");
            (*packed)->project(a, y.data(), 1, true);
        } else {
            const auto & m = get(key, {rows, x.size()});
            affine(m, 8, 128, true);
            i8_tiles(a, m.planes[0].data, m.planes[1].data, rows, y.data());
        }
#ifdef RAD1_FLASHNEXT_REF
        oracle::projection(get(key, {rows, x.size()}), x, a, y);
#endif
        round_bf16(y);
        finite(y);
        return y;
    }
};

floats norm(const floats & x, const floats & w, size_t group, bool ple = false) {
    floats y(x.size());
    for (size_t j = 0; j < x.size(); j += group) {
        double ss = 0;
        for (size_t i = 0; i < group; ++i) {
            ss += double(x[j+i])*x[j+i];
        }
        const float sc = ple ? float(1./std::sqrt(ss/group + eps)) : 1.f/std::sqrt(float(ss/group) + eps);
        for (size_t i = 0; i < group; ++i) {
            y[j+i] = bf(x[j+i] * sc * (w[j+i] + 1.f));
        }
    }
    return y;
}

floats mix_projection(bank & b, const string & key, const floats & x, bool up);

floats hc_read(bank & b, const string & key, const floats & h, floats * inject) {
    const auto gain = b.vector(key+"norm.weight", width);
    const auto n = norm(h, gain, hidden);
    auto d = mix_projection(b, key, n, false);
    for (auto & v : d) {
        v = bf(silu(v/streams));
    }
    const auto gate = mix_projection(b, key, d, true);
    floats x(hidden);
    for (int i = 0; i < width; ++i) {
        x[i%hidden] += bf(sigmoid(gate[i]))*n[i];
    }
    for (auto & v : x) {
        v = bf(v/streams);
    }
    const rad1_matrix * iw = nullptr;
    if (inject) {
        iw = &b.get(key+"inject.weight", {streams, width});
        *inject = dense(*iw, n);
        for (auto & v : *inject) {
            v = bf(2.f*sigmoid(v/streams));
        }
    }
#ifdef RAD1_FLASHNEXT_REF
    const auto & dn = b.get(key+"down.weight", {320, width});
    const auto & up = b.get(key+"up.weight", {width, 320});
    oracle::hc_read(h, gain, dn, up, iw, x, inject);
#endif
    finite(x);
    return x;
}

void hc_write(floats & h, const floats & inject, const floats & y) {
    for (int j = 0; j < width; ++j) {
        h[j] = bf(h[j] + inject[j/hidden]*y[j%hidden]);
    }
    finite(h);
}

// History is time-major, oldest first. GDN uses dilation 1 and PLE uses 3.
floats convolution(floats & history, const floats & x, const floats & kernel, int dilation,
                   const floats * residual = nullptr) {
    const size_t n = kernel.size()/4;
    history.resize(3*dilation*n);
#ifdef RAD1_FLASHNEXT_REF
    const auto previous = history;
#endif
    floats y(n);
    for (size_t i = 0; i < n; ++i) {
        float s = 0;
        for (size_t t = 0; t < 3; ++t) {
            s += history[t*dilation*n+i]*kernel[4*i+t];
        }
        s += x[i]*kernel[4*i+3];
        y[i] = bf(silu(s) + (residual ? (*residual)[i] : 0.f));
    }
    std::move(history.begin()+n, history.end(), history.begin());
    std::copy_n(x.begin(), n, history.end()-n);
#ifdef RAD1_FLASHNEXT_REF
    oracle::conv(previous, x, kernel, dilation, residual, history, y);
#endif
    return y;
}

floats recurrent(floats & state, const floats & qkv, const floats & inz, const floats & ab,
                 const floats & alog, const floats & dt, const floats & w) {
    state.resize(vheads*head*head);
#ifdef RAD1_FLASHNEXT_REF
    const auto previous = state;
#endif
    floats out(vheads*head);
    for (int h = 0; h < vheads; ++h) {
        float * s = state.data()+h*head*head;
        const float * q = qkv.data() + (h/(vheads/kheads))*head;
        const float * k = q + kheads*head;
        const float * v = qkv.data() + (2*kheads+h)*head;
        const float * z = inz.data() + width + h*head;
        const float a = ab[h] + dt[h];
        const float sp = a > 20.f ? a : std::max(a, 0.f) + float(std::log1p(double(exp32(-std::abs(a)))));
        const float decay = exp32(-exp32(alog[h])*sp);
        const float beta = sigmoid(ab[vheads+h]);
        float sq = 0, sk = 0;
        for (int d = 0; d < head; ++d) {
            sq += q[d]*q[d];
            sk += k[d]*k[d];
        }
        const float qs = (1.f/std::sqrt(sq+eps)) * float(1./std::sqrt(double(head)));
        const float ks = 1.f/std::sqrt(sk+eps);
        float prediction[head]{}, o[head]{};
        for (int d = 0; d < head; ++d) {
            for (int i = 0; i < head; ++i) {
                auto & p = s[d*head+i];
                p *= decay;
                prediction[i] += p*(k[d]*ks);
            }
        }
        for (int i = 0; i < head; ++i) {
            prediction[i] = beta*(v[i]-prediction[i]);
        }
        for (int d = 0; d < head; ++d) {
            for (int i = 0; i < head; ++i) {
                auto & p = s[d*head+i];
                p += prediction[i]*(k[d]*ks);
                o[i] += p*(q[d]*qs);
            }
        }
        float ss = 0;
        for (float val : o) {
            ss += val*val;
        }
        const float scale = 1.f/std::sqrt(ss/head+eps);
        for (int i = 0; i < head; ++i) {
            out[h*head+i] = bf(o[i]*scale*w[i]*sigmoid(z[i]));
        }
    }
#ifdef RAD1_FLASHNEXT_REF
    oracle::gdn(previous, qkv, inz, ab, alog, dt, w, state, out);
#endif
    return out;
}

floats gdn(bank & b, const floats & x, layer_state & s) {
    auto ab = dense(b.get("ssm_ab.weight", {2*vheads, hidden}), x);
    round_bf16(ab);
    const auto inz = b.project("ssm_inz.weight", x, width+vheads*head, true);
    const auto qkv = convolution(s.convolution, inz, b.vector("ssm_conv1d.weight", width, true), 1);
    auto out = recurrent(s.recurrent, qkv, inz, ab, b.vector("ssm_a_log", vheads),
                         b.vector("ssm_dt.bias", vheads), b.vector("ssm_norm.weight", head));
    return b.project("ssm_out.weight", out, hidden);
}

void qk_norm_rope(float * x, const floats & gain, size_t pos) {
    float ss = 0;
    for (int i = 0; i < qhead; ++i) {
        ss += x[i]*x[i];
    }
    const float sc = 1.f/std::sqrt(ss/qhead+eps);
    for (int i = 0; i < qhead; ++i) {
        x[i] = bf(x[i]*sc*(gain[i]+1.f));
    }
    for (int i = 0; i < 32; ++i) {
        const float angle = float(pos)*(1.f/float(std::pow(1.e7, double(i)/32)));
        const float c = float(std::cos(double(angle))), s = float(std::sin(double(angle)));
        const float a = x[i], b = x[i+32];
        x[i] = bf(a*c - b*s);
        x[i+32] = bf(a*s + b*c);
    }
}

// Short QSA steps have a full causal selection (the donor's qsa_within
// branch). No indexer state is retained, so reject longer steps up front.
floats attention(layer_state & s, size_t pos, floats qg, floats k, const floats & v,
                 const floats & qw, const floats & kw) {
    require(s.keys.size() == pos*kv*qhead && s.values.size() == s.keys.size(), "invalid KV state");
#ifdef RAD1_FLASHNEXT_REF
    const auto pre_qg = qg, pre_k = k;
#endif
    for (int h = 0; h < kv; ++h) {
        qk_norm_rope(k.data()+h*qhead, kw, pos);
    }
    s.keys.insert(s.keys.end(), k.begin(), k.end());
    s.values.insert(s.values.end(), v.begin(), v.end());
    floats out(heads*qhead), score(pos+1);
    for (int h = 0; h < heads; ++h) {
        float * q = qg.data()+2*h*qhead;
        qk_norm_rope(q, qw, pos);
        const int group = h/(heads/kv);
        for (size_t j = 0; j <= pos; ++j) {
            float dot = 0;
            for (int d = 0; d < qhead; ++d) {
                dot += q[d]*s.keys[(j*kv+group)*qhead+d];
            }
            score[j] = dot/16.f;
        }
        const float mx = *std::max_element(score.begin(), score.end());
        float sum = 0;
        float * o = out.data()+h*qhead;
        for (size_t j = 0; j <= pos; ++j) {
            const float p = exp32(score[j]-mx);
            sum += p;
            for (int d = 0; d < qhead; ++d) {
                o[d] += p*s.values[(j*kv+group)*qhead+d];
            }
        }
        for (int d = 0; d < qhead; ++d) {
            o[d] = bf(bf(o[d]*(1.f/sum))*sigmoid(q[qhead+d]));
        }
    }
#ifdef RAD1_FLASHNEXT_REF
    oracle::attention(s, pos, pre_qg, pre_k, qw, kw, qg, k, out);
#endif
    return out;
}

floats qsa(bank & b, const floats & x, layer_state & s, size_t pos) {
    auto out = attention(s, pos, b.project("attn_qg.weight", x, 2*heads*qhead, true),
                         b.project("attn_k.weight", x, kv*qhead),
                         b.project("attn_v.weight", x, kv*qhead),
                         b.vector("attn_q_norm.weight", qhead), b.vector("attn_k_norm.weight", qhead));
    return b.project("attn_output.weight", out, hidden);
}

using integers = std::vector<uint64_t>;

integers parameters(bank & b, const string & name, size_t count) {
    const auto & m = b.get(name, {count});
    plain(m, 12);
    integers result(count);
    std::memcpy(result.data(), m.planes[0].data.data(), count*8);
    return result;
}

integers addresses(const std::vector<int> & ids, size_t pos, const integers & mult,
                   const integers & sizes, const integers & offsets) {
    const int t0 = ids[pos];
    const int t1 = pos && t0 != eos_id ? ids[pos-1] : eos_id;
    const int t2 = pos >= 2 && t1 != eos_id ? ids[pos-2] : eos_id;
    uint64_t mix = t0*mult[0] ^ t1*mult[1];
    integers rows(16);
    for (int h = 0; h < 16; ++h) {
        if (h == 8) {
            mix ^= t2*mult[2];
        }
        // Real checkpoint multipliers keep every term within INT64_MAX.
        require(mix <= INT64_MAX && sizes[h] && offsets[h] < 320001536 &&
                sizes[h] <= 320001536-offsets[h], "invalid PLE hash parameters");
        rows[h] = offsets[h] + mix%sizes[h];
    }
#ifdef RAD1_FLASHNEXT_REF
    oracle::ngram(ids, pos, mult, sizes, offsets, rows);
#endif
    return rows;
}

floats ple_embedding(bank & b, const std::vector<int> & ids, size_t pos) {
    const auto rows = addresses(ids, pos, parameters(b, "ple_mult", 3),
                               parameters(b, "ple_vocab_sizes", 16), parameters(b, "ple_offsets", 16));
    const string name = b.prefix+"ple_ngram.weight";
    const auto & m = b.reader.info(name);
    shape(m, {320001536, 160});
    affine(m, 4, 0, false);
    const float scale = from_bf(b.reader.slice(name, 1, 0, 2), 0);
    floats x(hidden);
    for (int i = 0; i < 16; ++i) {
        const auto row = b.reader.slice(name, 0, rows[i]*160, 160);
        for (int j = 0; j < 160; ++j) {
            x[i*160+j] = bf(fp8(row[j])*scale);
        }
    }
    return x;
}

void ple(bank & b, floats & h, floats & history, const std::vector<int> & ids, size_t pos) {
    const auto x = ple_embedding(b, ids, pos);
    const auto k = b.project("ple_key.weight", x, width);
    const auto v = b.project("ple_value.weight", x, hidden);
    const auto wk = b.vector("ple_norm_key.weight", width);
    const auto wq = b.vector("ple_norm_query.weight", width);
    const auto wc = b.vector("ple_norm_conv.weight", width);
    const auto kn = norm(k, wk, hidden, true);
    const auto qn = norm(h, wq, hidden, true);
    floats gv(width);
    for (int i = 0; i < width; i += hidden) {
        double dot = 0;
        for (int j = 0; j < hidden; ++j) {
            dot += double(kn[i+j])*qn[i+j];
        }
        const float s = float(dot/std::sqrt(double(hidden)));
        const float gate = sigmoid(s == 0 ? 0.f : std::copysign(std::sqrt(std::max(eps, std::abs(s))), s));
        for (int j = 0; j < hidden; ++j) {
            gv[i+j] = bf(gate*v[j]);
        }
    }
    const auto gvn = norm(gv, wc, hidden, true);
#ifdef RAD1_FLASHNEXT_REF
    oracle::ple(k, h, v, wk, wq, wc, gv, gvn);
#endif
    auto residual = convolution(history, gvn, b.vector("ple_conv.weight", width, true), 3, &gv);
    for (int i = 0; i < width; ++i) {
        h[i] = bf(h[i]+residual[i]);
    }
    finite(h);
}

struct routing {
    std::array<int, top> id;
    std::array<float, top> weight;
};

routing router(const floats & logits) {
    finite(logits);
    std::array<int, experts> order;
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin()+top, order.end(), [&](int a, int b) {
        return logits[a] == logits[b] ? a < b : logits[a] > logits[b];
    });
    const float mx = logits[order[0]];
    float den = 0, kept = 0;
    for (float v : logits) {
        den += exp32(v-mx);
    }
    routing r;
    for (int i = 0; i < top; ++i) {
        r.id[i] = order[i];
        const float p = exp32(logits[order[i]]-mx)*(1.f/den);
        r.weight[i] = bf(p);
        kept += p;
    }
    for (auto & w : r.weight) {
        w = bf(w*(1.f/kept));
    }
#ifdef RAD1_FLASHNEXT_REF
    oracle::router(logits, r.id, r.weight);
#endif
    return r;
}

string expert_name(const string & prefix, int id, bool down) {
    return prefix+(down ? "ffn_down_exps." : "ffn_gate_up_exps.")+std::to_string(id)+".weight";
}

floats expert(bank & b, const floats & x, int layer, int id, bool down) {
    const string name = expert_name(b.prefix, id, down);
    const size_t rows = down ? hidden : 1280;
    shape(b.reader.info(name), {rows, x.size()});
    auto m = b.reader.load(name);
    floats y(rows);
    // Protected experts are BF16 tensors outside the contiguous expert slots.
    if (m.scheme == "plain") {
        require(m.expert == -1, "invalid BF16 expert");
        y = dense(m, x);
    } else {
        // check_model validates the compacted wire indices. The router and
        // both names always use the uncompressed logical ID.
        require(m.expert >= 0 && m.layer == layer, "wrong expert identity");
        validate_projection(m, down, false);
        activations a;
        a.quantize(x.data(), x.size());
        weights(m).project(a, y.data(), 1, true);
#ifdef RAD1_FLASHNEXT_REF
        oracle::projection(m, x, a, y);
#endif
    }
    round_bf16(y);
    finite(y);
    return y;
}

floats activate(const floats & x) {
    floats out(640);
    for (int i = 0; i < 640; ++i) {
        out[i] = bf(silu(x[i])*x[i+640]);
    }
    return out;
}

floats moe(bank & b, const floats & x, int layer, layer_state & state) {
    auto lg = dense(b.get("ffn_gate_inp.weight", {experts, hidden}), x);
    round_bf16(lg);
    const auto r = router(lg);
    const auto sh = b.project("ffn_gate_up_shexp.weight", x, 1280);
    const auto shared = b.project("ffn_down_shexp.weight", activate(sh), hidden);
    const float gate = sigmoid(bf(dense(b.get("ffn_gate_shexp.weight", {1, hidden}), x)[0]));
    floats y(hidden);
    for (int i = 0; i < top; ++i) {
        state.routed.push_back(uint16_t(r.id[i]));
        state.routes = state.routes*521u+uint64_t(r.id[i]+1);
        const auto gu = expert(b, x, layer, r.id[i], false);
        const auto dn = expert(b, activate(gu), layer, r.id[i], true);
        for (int j = 0; j < hidden; ++j) {
            y[j] += r.weight[i]*dn[j];
        }
    }
    for (int j = 0; j < hidden; ++j) {
        y[j] = bf(bf(y[j])+bf(gate*shared[j]));
    }
    return y;
}

// [TAG_RAD1_BLOCKS] Keep exactly 32 output rows together. The SIMD lanes
// own distinct logits, so each one still adds in ascending K order. Keep
// signed I8 codes (head), or exact BF16 expansions of the E4M3 codes
// (hyper-connections). Both use F32 scales and compile without FMA.
constexpr size_t lanes = 32;

float widen(uint16_t code) {
    uint32_t bits = uint32_t(code) << 16;
    float v;
    std::memcpy(&v, &bits, 4);
    return v;
}

uint16_t fp8_to_bf16(uint8_t code) {
    static const auto lut = [] {
        std::array<uint16_t, 256> table{};
        for (size_t i = 0; i < table.size(); ++i) {
            const float value = fp8(uint8_t(i));
            uint32_t bits;
            std::memcpy(&bits, &value, 4);
            table[i] = uint16_t(bits >> 16);
        }
        return table;
    }();
    return lut[code];
}

template<typename Code>
void pack_rows(packed_rows<Code> & dst, const bytes & codes, const bytes & scales,
               size_t start, size_t count, size_t cols, size_t group) {
    constexpr bool lm = std::is_same<Code, int8_t>::value;
    require(count%lanes == 0 && cols%group == 0 && codes.size() == count*cols &&
            scales.size() == count*cols/group*(lm ? 2 : 4) && dst.codes.size() >= (start+count)*cols &&
            dst.scales.size() >= (start+count)*cols/group, "invalid projection tile");
    for (size_t r = 0; r < count; r += lanes) {
        for (size_t c = 0; c < cols; c += group) {
            const size_t base = (start+r)*cols+c*lanes;
            for (size_t l = 0; l < lanes; ++l) {
                const size_t src = (r+l)*cols+c;
                const float f = lm ? from_bf(scales, src/group) : read<float>(scales, src/group);
                require(std::isfinite(f), "non-finite packed scale");
                dst.scales[base/group+l] = f;
                for (size_t k = 0; k < group; ++k) {
                    if constexpr (lm) {
                        dst.codes[base+k*lanes+l] = int8_t(codes[src+k]);
                    } else {
                        dst.codes[base+k*lanes+l] = fp8_to_bf16(codes[src+k]);
                    }
                }
            }
        }
    }
}

#ifdef FLASHNEXT_AVX2
template<typename Code>
__attribute__((target("avx2"))) void rows_avx2(const Code * codes, const float * scales,
                                               const float * x, size_t cols, size_t group, float * result) {
    __m256 acc[4]{};
    for (size_t c = 0; c < cols; c += group) {
        __m256 factor[4];
        for (int v = 0; v < 4; ++v) {
            factor[v] = _mm256_loadu_ps(scales+v*8);
        }
        for (size_t k = 0; k < group; ++k) {
            const auto a = _mm256_set1_ps(x[c+k]);
            for (int v = 0; v < 4; ++v) {
                const auto ptr = reinterpret_cast<const __m128i *>(codes+v*8);
                __m256 f;
                if constexpr (std::is_same<Code, int8_t>::value) {
                    f = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(ptr)));
                } else {
                    const auto q = _mm256_cvtepu16_epi32(_mm_loadu_si128(ptr));
                    f = _mm256_castsi256_ps(_mm256_slli_epi32(q, 16));
                }
                acc[v] = _mm256_add_ps(acc[v], _mm256_mul_ps(a, _mm256_mul_ps(f, factor[v])));
            }
            codes += lanes;
        }
        scales += lanes;
    }
    for (int v = 0; v < 4; ++v) {
        _mm256_storeu_ps(result+v*8, acc[v]);
    }
}
#endif

template<typename Code>
void project_rows(const packed_rows<Code> & src, const floats & x, size_t start, size_t n,
                  size_t group, float * y) {
    require(n%lanes == 0 && x.size()%group == 0 && src.codes.size() >= (start+n)*x.size() &&
            src.scales.size() >= (start+n)*x.size()/group, "wrong packed projection shape");
    for (size_t r = 0; r < n; r += lanes) {
        const auto * codes = src.codes.data()+(start+r)*x.size();
        const auto * scales = src.scales.data()+(start+r)*x.size()/group;
#ifdef FLASHNEXT_AVX2
        if (avx2()) {
            rows_avx2(codes, scales, x.data(), x.size(), group, y+r);
            continue;
        }
#endif
        for (size_t l = 0; l < lanes; ++l) {
            float s = 0;
            for (size_t c = 0; c < x.size(); ++c) {
                const auto code = codes[c*lanes+l];
                const float f = std::is_same<Code, int8_t>::value ? float(code) : widen(uint16_t(code));
                s += x[c]*(f*scales[(c/group)*lanes+l]);
            }
            y[r+l] = s;
        }
    }
}

floats mix_projection(bank & b, const string & key, const floats & x, bool up) {
    const string name = key+(up ? "up.weight" : "down.weight");
    const size_t n = up ? width : 320, group = up ? 80 : 128;
    if (!b.mixers) {
        return mix(b.get(name, {n, x.size()}), x, group);
    }
    auto & cache = b.mixers[key == "ffn_hc_" ? 1 : 0][up ? 1 : 0];
    if (cache.codes.empty()) {
        const auto & m = b.get(name, {n, x.size()});
        affine(m, 4, group, false);
        const auto t = std::chrono::steady_clock::now();
        cache.codes.resize(n*x.size());
        cache.scales.resize(n*x.size()/group);
        pack_rows(cache, m.planes[0].data, m.planes[1].data, 0, n, x.size(), group);
        b.mixer_pack_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count();
    }
    floats y(n);
    project_rows(cache, x, 0, n, group, y.data());
    return y;
}

floats logits(session & live, const floats & h) {
    const auto & reader = live.reader;
    auto * cache = live.lm.get();
    auto & packing = live.head_pack_seconds;
    bank b(reader, "output_hc_");
    if (!live.mixers.empty()) {
        b.mixers = &live.mixers.back();
    }
    const auto x = hc_read(b, "", h, nullptr);
    live.mixer_pack_seconds += b.mixer_pack_seconds;
    const auto & m = reader.info("output.weight");
    shape(m, {vocabulary, hidden});
    affine(m, 8, 128, false);
    floats y(vocabulary);
    packing = 0;
    const bool pack = cache && cache->codes.empty();
    if (pack) {
        const auto t = std::chrono::steady_clock::now();
        cache->codes.resize(vocabulary*hidden);
        cache->scales.resize(vocabulary*hidden/128);
        packing += std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count();
    }
    constexpr size_t tile = 8192;
    for (size_t r = 0; r < vocabulary; r += tile) {
        const size_t n = std::min(tile, vocabulary-r);
        bytes codes, scales;
        bool read = !cache || pack;
#ifdef RAD1_FLASHNEXT_REF
        read = true; // independent checks always read the original planes
#endif
        if (read) {
            codes = reader.slice(m.name, 0, r*hidden, n*hidden);
            scales = reader.slice(m.name, 1, r*hidden/64, n*hidden/64);
        }
        if (pack) {
            const auto t = std::chrono::steady_clock::now();
            pack_rows(*cache, codes, scales, r, n, hidden, 128);
            packing += std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count();
        }
        // ref_logits_gemm reads BF16 hidden states directly. The joined
        // I8 head has no FWHT and no activation quantizer.
        if (cache) {
            project_rows(*cache, x, r, n, 128, y.data()+r);
        } else {
            for (size_t j = 0; j < n; ++j) {
                float dot = 0;
                for (size_t c = 0; c < hidden; c += 128) {
                    const size_t offset = j*hidden+c;
                    const float scale = from_bf(scales, offset/128);
                    for (int k = 0; k < 128; ++k) {
                        dot += x[c+k]*(float(int8_t(codes[offset+k]))*scale);
                    }
                }
                y[r+j] = dot;
            }
        }
#ifdef RAD1_FLASHNEXT_REF
        oracle::head(x, m, codes, scales, n, y.data()+r);
#endif
    }
    finite(y);
    return y;
}

} // namespace

#ifdef RAD1_FLASHNEXT_HIP
// [TAG_RAD1_GPU] HIP staging uses the CPU reader's exact shape, recipe and
// bounded row checks. Do not copy the full token or n-gram embedding table.
void validate_plain(const rad1_matrix & m, std::initializer_list<uint64_t> dims) {
    shape(m, dims);
    plain(m);
}

void validate_affine(const rad1_matrix & m, std::initializer_list<uint64_t> dims,
                     uint32_t type, size_t group, bool rotate) {
    shape(m, dims);
    affine(m, type, group, rotate);
}

floats ple_row(const rad1_reader & reader, const std::vector<int> & ids, size_t pos) {
    bank b(reader, "blk.1.");
    return ple_embedding(b, ids, pos);
}

head_cache head_tile(const rad1_reader & reader, size_t start, size_t n) {
    require(n && n <= 8192 && start <= vocabulary-n, "invalid head window");
    const auto codes = reader.slice("output.weight", 0, start*hidden, n*hidden);
    const auto scales = reader.slice("output.weight", 1, start*hidden/64, n*hidden/64);
    head_cache cache{std::vector<int8_t>(n*hidden), floats(n*hidden/128)};
    pack_rows(cache, codes, scales, 0, n, hidden, 128);
    return cache;
}
#endif

uint64_t fingerprint(const floats & v) {
    uint64_t hash = 14695981039346656037ull;
    for (float f : v) {
        uint32_t bits;
        std::memcpy(&bits, &f, 4);
        hash = (hash^bits)*1099511628211ull;
    }
    return hash;
}

void check_model(const rad1_reader & reader) {
    const uint32_t endian = 1;
    require(*reinterpret_cast<const uint8_t *>(&endian) == 1, "little endian required");
    // Pinned IQR V4 stores the schedule and QSA/PLE geometry as text.
    // Dilation equals ngram_size. No explicit router override (default true).
    string schedule;
    for (int l = 0; l < layers; ++l) {
        if (l) {
            schedule += ' ';
        }
        schedule += l%4 == 3 ? "full_attention" : "linear_attention";
    }
    require(reader.str("text_config.layer_types") == schedule &&
            reader.str("text_config.full_attention_interval") == "4" &&
            reader.str("text_config.indexer_budget") == "2048" &&
            reader.str("text_config.indexer_compress_ratio") == "4" &&
            reader.str("text_config.indexer_n_heads") == "4" &&
            reader.str("text_config.indexer_head_dim") == "128" &&
            reader.str("text_config.ngram_size") == "3" &&
            reader.str("text_config.heads_per_ngram") == "8" &&
            reader.str("text_config.ple_conv_kernel_size") == "4" &&
            reader.str("text_config.linear_conv_kernel_dim") == "4", "unsupported QSA/GDN/PLE layout");
    require(!reader.has_metadata("norm_topk_prob") && !reader.has_metadata("text_config.norm_topk_prob") &&
            !reader.has_metadata("qwen4exp.expert_weights_norm"), "expected IQR V4 default router normalization");
    // Radiance checks the nested RoPE parameters before the flat aliases.
    // Every supplied alias must agree with this model's 64/256 rotary span.
    for (const char * key : {"text_config.rope_parameters.partial_rotary_factor",
                             "rope_parameters.partial_rotary_factor", "partial_rotary_factor"}) {
        require(!reader.has_metadata(key) || reader.str(key) == "0.25", "conflicting partial rotary factor");
    }
    require(reader.integer("n_embd") == hidden && reader.integer("n_vocab") == vocabulary &&
            reader.integer("n_layers") == layers && reader.integer("n_expert") == experts &&
            reader.integer("n_expert_used") == top && reader.integer("n_expert_shared") == 1 &&
            reader.integer("n_head") == heads && reader.integer("n_head_kv") == kv &&
            reader.integer("head_dim") == qhead && reader.real("rms_eps") == double(eps) &&
            reader.real("rope_theta") == 1.e7 && reader.str("text_config.partial_rotary_factor") == "0.25" &&
            reader.str("text_config.eos_token_id") == "248044" && reader.str("text_config.hc_count") == "4" &&
            reader.str("text_config.output_gate_type") == "sigmoid" &&
            reader.str("text_config.ple_layer_ids") == "2" &&
            reader.str("text_config.linear_num_key_heads") == "16" &&
            reader.str("text_config.linear_num_value_heads") == "48" &&
            reader.str("text_config.linear_key_head_dim") == "128" &&
            reader.str("text_config.linear_value_head_dim") == "128", "unsupported Flash-Next geometry");
    // The head is padded to 248320 rows. Only the first 248077 have a BPE entry.
    require(reader.tokens().size() == 248077 && reader.tokens()[9419] == "Hello" &&
            reader.tokens()[eos_id] == "<|endoftext|>", "unsupported Flash-Next vocabulary");
    const auto & e = reader.info("token_embd.weight");
    shape(e, {vocabulary, hidden});
    plain(e);
    for (int l = 0; l < layers; ++l) {
        const string prefix = "blk."+std::to_string(l)+".";
        int wire = 0;
        for (int id = 0; id < experts; ++id) {
            const auto & gu = reader.info(expert_name(prefix, id, false));
            const auto & dn = reader.info(expert_name(prefix, id, true));
            shape(gu, {1280, hidden});
            shape(dn, {hidden, 640});
            require(gu.layer == l && dn.layer == l, "wrong expert layer");
            if (gu.scheme == "plain") {
                plain(gu);
                plain(dn);
                require(gu.expert == -1 && dn.expert == -1, "invalid protected pair");
            } else {
                require(gu.scheme == "trellis" && dn.scheme == "affine" &&
                        gu.expert == wire && dn.expert == wire && gu.slot == 0 && dn.slot == 1,
                        "wrong compacted expert index");
                ++wire;
            }
        }
    }
}

void check_protected(const rad1_reader & reader) {
    // Regression: a logical router ID following one or more BF16 pairs
    // differs from both its physical index and its protected neighbours.
    const auto x = hip_input(hidden, 0);
    for (int l : {34, 44, 46, 47}) {
        const std::vector<int> protected_ids = l == 34 ? std::vector<int>{407, 496} :
                l == 44 ? std::vector<int>{292, 350} : l == 46 ? std::vector<int>{290, 392} :
                std::vector<int>{122, 143, 399, 445};
        bank b(reader, "blk."+std::to_string(l)+".");
        int removed = 0;
        for (int id : protected_ids) {
            ++removed;
            for (bool down : {false, true}) {
                const auto & p = reader.info(expert_name(b.prefix, id, down));
                const auto & n = reader.info(expert_name(b.prefix, id+1, down));
                require(p.scheme == "plain" && n.expert == id+1-removed, "protected expert mapping");
            }
            const auto gu = expert(b, x, l, id, false);
            const auto dn = expert(b, activate(gu), l, id, true);
            require(std::any_of(dn.begin(), dn.end(), [](float v) { return v != 0; }), "empty BF16 output");
        }
    }
}

int greedy(const floats & logits, size_t valid) {
    require(valid && valid <= logits.size(), "invalid vocabulary length");
    return int(std::max_element(logits.begin(), logits.begin()+valid)-logits.begin());
}

session::session(const rad1_reader & r, int depth, bool cache_trunk, bool cache_head, bool cache_hc) : reader(r) {
    require(depth > 0 && depth <= layers, "invalid layer count");
    state.resize(depth);
    if (cache_trunk) {
        cache.resize(depth);
    }
    if (cache_head) {
        require(depth == layers, "--cache-head requires 48 layers");
        lm = std::make_unique<head_cache>();
    }
    if (cache_hc) {
        mixers.resize(depth*2 + (depth == layers));
    }
}

size_t session::mixer_bytes() const {
    size_t bytes = 0;
    for (const auto & pair : mixers) {
        bytes += pair[0].size()+pair[1].size();
    }
    return bytes;
}

bool session::same_state(const session & other) const {
    if (tokens != other.tokens || state.size() != other.state.size() || ple != other.ple) {
        return false;
    }
    for (size_t i = 0; i < state.size(); ++i) {
        const auto & a = state[i];
        const auto & b = other.state[i];
        if (a.routed != b.routed || a.keys != b.keys || a.values != b.values ||
            a.convolution != b.convolution || a.recurrent != b.recurrent) {
            return false;
        }
    }
    return true;
}

floats session::forward(const std::vector<int> & ids, bool trace) {
    const size_t start = tokens.size(), batch = ids.size();
    require(batch && batch <= 64 && start+batch <= max_context, "unsupported QSA context or batch");
    floats input(batch*width);
    for (size_t i = 0; i < batch; ++i) {
        require(ids[i] >= 0 && size_t(ids[i]) < reader.tokens().size(), "bad token ID");
        const auto row = reader.slice("token_embd.weight", 0, size_t(ids[i])*hidden*2, hidden*2);
        for (int j = 0; j < width; ++j) {
            input[i*width+j] = from_bf(row, j%hidden);
        }
    }
    finite(input);
    tokens.insert(tokens.end(), ids.begin(), ids.end());
    // Each graph invocation owns one real transformer layer, including the
    // causal updates of all its prompt rows. Never expose mutable cache state
    // to parallel GGML tasks. A failed stream must be discarded.
    int l = 0;
    rad1_graph graph(width, width, batch, [&](const float * src, float * dst, size_t count) {
        bank b(reader, "blk."+std::to_string(l)+".");
        if (!cache.empty()) {
            b.packed = &cache[l];
        }
        if (!mixers.empty()) {
            b.mixers = &mixers[2*l];
        }
        auto & s = state[l];
        for (size_t t = 0; t < count; ++t) {
            floats h(src+t*width, src+(t+1)*width), inject;
            if (l == 1) {
                q38::ple(b, h, ple, tokens, start+t);
            }
            auto read_connection = [&](const char * key) {
                const auto t0 = std::chrono::steady_clock::now();
                auto result = hc_read(b, key, h, &inject);
                mixer_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
                return result;
            };
            const auto x = read_connection("attn_hc_");
            hc_write(h, inject, l%4 == 3 ? qsa(b, x, s, start+t) : gdn(b, x, s));
            const auto z = read_connection("ffn_hc_");
            hc_write(h, inject, moe(b, z, l, s));
            std::copy(h.begin(), h.end(), dst+t*width);
        }
        packed_seconds += b.packing_seconds;
        mixer_pack_seconds += b.mixer_pack_seconds;
        if (!cache.empty()) {
            cache_bytes += cache[l]->size();
        }
    });
    const float * h = input.data();
    route_hash = 0;
    cache_bytes = 0;
    packed_seconds = 0;
    mixer_seconds = 0;
    mixer_pack_seconds = 0;
    for (; l < int(state.size()); ++l) {
        h = graph.run(h);
#ifdef RAD1_FLASHNEXT_HIP
        checkpoints.resize(state.size());
        checkpoints[l].assign(h+(batch-1)*width, h+batch*width);
#endif
        route_hash = route_hash*521u+state[l].routes;
        if (trace) {
            std::printf("layer=%d %s pos=%zu residual=%016llx routes=%016llx\n", l,
                        l%4 == 3 ? "qsa_dense" : "gdn", tokens.size()-1,
                        (unsigned long long)fingerprint(floats(h+(batch-1)*width, h+batch*width)),
                        (unsigned long long)state[l].routes);
            std::fflush(stdout);
        }
    }
    const floats last(h+(batch-1)*width, h+batch*width);
#ifdef RAD1_FLASHNEXT_REF
    std::printf("oracle_projections=%zu max_rel_rms=%.8g\n", oracle::checks, oracle::max_rms);
#endif
    if (state.size() < layers) {
        return last;
    }
    const auto begin = std::chrono::steady_clock::now();
    auto scores = logits(*this, last);
    head_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count();
    return scores;
}

string piece(const string & token) {
    // Invert the byte-to-Unicode mapping used by the checkpoint's BPE.
    std::array<int, 512> bytes_for;
    bytes_for.fill(-1);
    int next = 256;
    for (int b = 0; b < 256; ++b) {
        const bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
        bytes_for[direct ? b : next++] = b;
    }
    string out;
    for (size_t i = 0; i < token.size(); ++i) {
        unsigned c = uint8_t(token[i]);
        if (c >= 128) {
            if ((c & 224) != 192 || ++i >= token.size() || (token[i] & 192) != 128) {
                return token;
            }
            c = ((c & 31) << 6) | (token[i] & 63);
        }
        if (c >= bytes_for.size() || bytes_for[c] < 0) {
            return token;
        }
        out.push_back(char(bytes_for[c]));
    }
    return out;
}

void flashnext_fixture() {
    constexpr size_t n = 64, cols = 256;
    bytes codes(n*cols), scales(n*cols/64);
    for (size_t i = 0; i < codes.size(); ++i) {
        codes[i] = uint8_t(i*177+i/cols);
    }
    for (size_t i = 0; i < scales.size()/2; ++i) {
        scales[2*i] = uint8_t(i);
        scales[2*i+1] = 62;
    }
    head_cache cache{std::vector<int8_t>(n*cols), floats(n*cols/128)};
    pack_rows(cache, codes, scales, 0, n, cols, 128);
    const auto x0 = hip_input(cols, 0);
    floats scores(n);
    project_rows(cache, x0, 0, n, 128, scores.data());
    for (size_t r = 0; r < n; ++r) {
        float s = 0;
        for (size_t i = 0; i < cols; ++i) {
            const size_t k = r*cols+i;
            s += x0[i]*(int8_t(codes[k])*from_bf(scales, k/128));
        }
        require(scores[r] == s, "packed LM head");
    }
    // Both HC gain geometries and every finite E4M3 code, including -0.
    for (size_t group : {80, 128}) {
        const size_t k = 2*group;
        bytes b(n*k), s(n*8);
        for (size_t j = 0; j < b.size(); ++j) {
            b[j] = uint8_t(j%127 + (j/127%2)*128);
        }
        for (size_t j = 0; j < 2*n; ++j) {
            const float scale = float(j+1)*0.0007f;
            std::memcpy(s.data()+4*j, &scale, 4);
        }
        const auto input = hip_input(k, 0);
        packed_rows<uint16_t> p{std::vector<uint16_t>(n*k), floats(n*2)};
        pack_rows(p, b, s, 0, n, k, group);
        project_rows(p, input, 0, n, group, scores.data());
        for (size_t r = 0; r < n; ++r) {
            float sum = 0;
            for (size_t i = 0; i < k; ++i) {
                sum += input[i]*(fp8(b[r*k+i])*read<float>(s, 2*r+i/group));
            }
            require(scores[r] == sum, "packed HC mixer");
        }
    }
    require(greedy({-2.f, -1.f, 4.f}, 2) == 1, "padded head row selected");
    // Nonzero taps check the causal conv order and the full 9-row PLE window.
    floats history;
    for (int i = 1; i <= 10; ++i) {
        auto y = convolution(history, {float(i)}, {1.f, 2.f, 4.f, 8.f}, 3);
        if (i == 10) {
            require(y[0] == bf(silu(117.f)), "dilated convolution");
        }
    }
    const auto addr = addresses({1, eos_id, 10}, 2, {3, 5, 7}, integers(16, 97), integers(16, 0));
    require(addr[0] == ((30^eos_id*5)%97) && addr[15] == ((30^eos_id*5^eos_id*7)%97), "PLE EOS");
    const auto r = router(floats(experts, 1));
    for (int i = 0; i < top; ++i) {
        require(r.id[i] == i && r.weight[i] == bf(0.1f), "router ties");
    }
    floats st, qkv(width, 1), x(width+vheads*head), ab(2*vheads), bias(vheads), gain(head, 1);
    const auto y = recurrent(st, qkv, x, ab, bias, bias, gain);
    require(y.front() == .5f && y.back() == .5f && st.front() > 0, "GDN update");
    layer_state s;
    floats q(2*heads*qhead), k(kv*qhead), norm_gain(qhead);
    attention(s, 0, q, k, floats(kv*qhead, 2), norm_gain, norm_gain);
    const auto z = attention(s, 1, q, k, floats(kv*qhead, 4), norm_gain, norm_gain);
    require(z.front() == 1.5f && z.back() == 1.5f, "dense QSA cache");
    require(piece("\xc4\xa0Hello") == " Hello", "byte BPE");
}

} // namespace q38
