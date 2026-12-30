// [TAG_RAD1_GPU] DIAG 0615. SPDX-License-Identifier: Apache-2.0
// Mistral 5 Nano, one causal sequence, CPU-scheduled GGML nodes with HIP math.
// Adapted from the Radiance schedule at 9de96b5faed138c869a36611e8f269d229454c4c,
// Copyright 2026 Deadcode and the radiance contributors, arch/mistrallarge5.
// Changes: checked 0614 RAD1 planes, bounded device residency, raw MXFP4
// addresses and strict comparisons against the independent CPU graph.
#include "rad1-mistral5-blocks.h"
#include "rad1-graph.h"
#include "rad1-hip-runtime.h"
#include "rad1-mistral5-device.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>

namespace m5gpu {

using rad1_m5::encoding;
using rad1_m5::gpu_validate;
using rad1_m5::vocabulary_size;
using rad1_m5::full_depth;
using radgpu::check;
using radgpu::runtime;
using std::string;
using clock_type = std::chrono::steady_clock;
constexpr size_t mib = 1u<<20, gib = 1024*mib;

void require(bool ok, const string & why) {
    if (!ok) {
        throw std::runtime_error(why);
    }
}

double seconds(clock_type::time_point begin) {
    return std::chrono::duration<double>(clock_type::now()-begin).count();
}

uint64_t digest(const float * x, size_t n) {
    uint64_t hash = 14695981039346656037ull;
    for (size_t i = 0; i < n; ++i) {
        uint32_t bits;
        std::memcpy(&bits,x+i,sizeof(bits));
        hash = (hash^bits)*1099511628211ull;
    }
    return hash;
}

template<class T>
void exact(const T * a, const T * b, size_t n, const string & what) {
    if (std::memcmp(a,b,n*sizeof(T))) {
        size_t i = 0;
        while (i < n && !std::memcmp(a+i,b+i,sizeof(T))) {
            ++i;
        }
        throw std::runtime_error(what+" mismatch at "+std::to_string(i)+
                                 " cpu="+std::to_string(a[i])+" hip="+std::to_string(b[i]));
    }
}

struct options {
    bool verify = false, resident = false, plan = false;
    size_t repeats = 1, cache_mib = 768, count = 2, depth = full_depth;
    string path;
    std::vector<uint32_t> ids{1};
    size_t length() const { return ids.size()+count-1; }
};

uint32_t number(const string & s, uint32_t lo, uint32_t hi) {
    uint32_t n;
    const auto * end = s.data()+s.size();
    const auto r = std::from_chars(s.data(),end,n);
    require(r.ec == std::errc{} && r.ptr == end && n>=lo && n<=hi,"invalid number");
    return n;
}

options parse(int argc, char ** argv) {
    options o;
    bool cache_set = false;
    int i = 1;
    while (i < argc && !std::strncmp(argv[i],"--",2)) {
        const string arg(argv[i++]);
        if (arg == "--check") {
            o.verify = true;
        } else if (arg == "--plan") {
            o.plan = true;
        } else if (arg == "--resident") {
            o.resident = true;
        } else if (arg == "--repeat" && i < argc) {
            o.repeats = number(argv[i++],1,32);
        } else if (arg == "--cache-mib" && i < argc) {
            cache_set = true;
            o.cache_mib = number(argv[i++],32,10240);
        } else {
            throw std::invalid_argument("unrecognized option "+arg);
        }
    }
    require(i < argc && i+4 >= argc && !(o.resident && cache_set),
            "usage: [--plan] [--check] [--resident|--cache-mib N] [--repeat N] MODEL [IDS [COUNT [DEPTH]]]");
    o.path = argv[i++];
    if (i < argc) {
        const string s(argv[i++]);
        o.ids.clear();
        size_t pos = 0;
        for (;;) {
            const size_t j = s.find(',',pos);
            o.ids.push_back(number(s.substr(pos,j-pos),0,vocabulary_size-1));
            require(o.ids.size()<=max_steps,"excessive prompt");
            if (j == string::npos) {
                break;
            }
            pos = j+1;
        }
    }
    if (i < argc) {
        o.count = number(argv[i++],1,max_steps);
    }
    if (i < argc) {
        o.depth = number(argv[i++],1,full_depth);
    }
    require(o.length() <= max_steps,"SDSA supports only the dense prefix");
    require(o.depth == full_depth || (o.count == 1 && !o.resident),
            "partial stack requires COUNT=1 without --resident");
    return o;
}

struct matrix {
    const uint8_t * codes = nullptr;
    const uint16_t * scales = nullptr;
    int n = 0, k = 0;
    const uint16_t * bf16() const { return reinterpret_cast<const uint16_t *>(codes); }
};

struct read_set { matrix logits, gain; };
struct write_set { matrix logits, keep; };

struct layer {
    string prefix;
    bool gdp = false, dense = false, routed = false;
    read_set attn, ffn, shortcut;
    write_set attn_out, ffn_out;
    matrix input, output, ab, kernel, alog, bias, gain;
    matrix qn, qb, kn, kb, index_w, index_q;
    matrix up, down, router, correction, latent_in, latent_out, latent_norm;
    recurrent * rec = nullptr;
    kv_row * kv = nullptr;
    index_row * index = nullptr;
    uint8_t * resident = nullptr;
    int moe = -1;
};

// One token, shared across every layer. The largest affine input is the
// 12288-wide dense FFN. Routed rows always use 10 x [768,4096,768].
struct work {
    float streams[wide], x[width], shortcut[width], tmp[18432], mix[4096], proj[width];
    float qkv[channels], ab[96], q[width], iq[512], kw[132], scores[max_steps];
    index_row iq_rows[4];
    alignas(16) int8_t codes[12288];
    float scales[12288/128];
    float router[experts], latent_x[latent], sum[latent], arm[width];
    float up[top*hidden], down[top*latent], mx[top*hidden], factors[top*hidden/32];
    route picked;
    int32_t slots[top];
    unsigned fault;
};

string expert_name(const layer & l, int id, bool down) {
    return l.prefix+(down ? "ffn_down_exps." : "ffn_gate_up_exps.")+std::to_string(id)+".weight";
}

// Complete the shape and budget pass before the first HIP call. Only fixed
// tensor names from the pinned 40-block schedule are admitted.
struct layout {
    struct binding {
        matrix * target;
        string name;
    };
    const options & opt;
    const rad1_reader & file;
    std::vector<layer> layers;
    read_set lm;
    std::vector<binding> entries;
    size_t fixed = 0, states = 0, expert_layers = 0, slots = 0, total = 0, cap = 0;

    void bind(matrix & m, const string & name, encoding fmt, int n, int k = 0) {
        gpu_validate(file,name,fmt,n,k);
        m.n = n;
        m.k = k;
        entries.push_back({&m,name});
        for (const auto & p : file.info(name).planes) {
            fixed += p.bytes;
        }
    }
    void read_weights(read_set & s, const string & base) {
        bind(s.logits,base+".logit",encoding::bf16,3);
        bind(s.gain,base+"_norm.weight",encoding::bf16,width);
    }
    void write_weights(write_set & s, const string & base) {
        bind(s.logits,base+".write_logit",encoding::bf16,3);
        bind(s.keep,base+".retention_logit",encoding::bf16,3);
    }

    layout(const options & o, const rad1_reader & f) : opt(o),file(f),layers(o.depth) {
        const string pattern = rad1_m5::gpu_pattern(file);
        gpu_validate(file,"token_embd.weight",encoding::bf16,vocabulary_size,width);
        gpu_validate(file,"output.weight",encoding::logits,vocabulary_size,width);
        size_t n = 0;
        for (size_t i = 0; i < pattern.size() && n < opt.depth; ++i) {
            if (pattern[i] != 'M' && pattern[i] != '*') {
                continue;
            }
            auto & l = layers[n++];
            l.gdp = pattern[i] == 'M';
            l.dense = pattern[i+1] == '-';
            l.routed = pattern[i+1] == 'E';
            const auto & b = l.prefix = "blk."+std::to_string(i)+".";
            read_weights(l.attn,b+"attn_read");
            write_weights(l.attn_out,b+"attn_write");
            if (l.gdp) {
                bind(l.input,b+"gdp_in.weight",encoding::fwht,18432,width);
                bind(l.ab,b+"gdp_ab.weight",encoding::bf16,96,width);
                bind(l.kernel,b+"gdp_conv1d.weight",encoding::bf16,channels,4);
                bind(l.alog,b+"gdp_a_log",encoding::bf16,24);
                bind(l.bias,b+"gdp_dt.bias",encoding::bf16,24);
                bind(l.gain,b+"gdp_norm.weight",encoding::bf16,1536);
                bind(l.output,b+"gdp_out.weight",encoding::fwht,width,1536);
                states += sizeof(recurrent);
            } else {
                bind(l.input,b+"attn_qkv.weight",encoding::fwht,4608,width);
                bind(l.output,b+"attn_output.weight",encoding::fwht,width,4096);
                bind(l.qn,b+"attn_idx_qnorm.weight",encoding::bf16,width);
                bind(l.qb,b+"attn_idx_qnorm.bias",encoding::bf16,width);
                bind(l.kn,b+"attn_idx_knorm.weight",encoding::bf16,128);
                bind(l.kb,b+"attn_idx_knorm.bias",encoding::bf16,128);
                bind(l.index_w,b+"attn_idx_wkw.weight",encoding::bf16,132,width);
                bind(l.index_q,b+"attn_idx_wq_b.weight",encoding::fwht,512,width);
                states += opt.length()*(sizeof(kv_row)+sizeof(index_row));
            }
            if (l.dense || l.routed) {
                const auto base = l.dense ? "blk."+std::to_string(i+1)+"." : b;
                const string suffix = l.dense ? ".weight" : "_shexp.weight";
                const int size = l.dense ? 12288 : 4096;
                read_weights(l.ffn,base+"ffn_read");
                write_weights(l.ffn_out,base+"ffn_write");
                bind(l.up,base+"ffn_up"+suffix,encoding::fwht,size,width);
                bind(l.down,base+"ffn_down"+suffix,encoding::fwht,width,size);
            }
            if (l.routed) {
                l.moe = int(expert_layers++);
                read_weights(l.shortcut,b+"route_read");
                bind(l.router,b+"glm_router.weight",encoding::bf16,experts,width);
                bind(l.correction,b+"glm_router.correction",encoding::f32,experts);
                bind(l.latent_in,b+"ffn_latent_in.weight",encoding::fwht,latent,width);
                bind(l.latent_out,b+"ffn_latent_out.weight",encoding::fwht,width,latent);
                bind(l.latent_norm,b+"ffn_latent_norm.weight",encoding::bf16,latent);
                for (int j = 0; j < experts; ++j) {
                    gpu_validate(file,expert_name(l,j,false),encoding::mx4,hidden,latent);
                    gpu_validate(file,expert_name(l,j,true),encoding::mx4,latent,hidden);
                }
            }
        }
        require(n == opt.depth,"incomplete schedule");
        if (opt.depth == full_depth) {
            require(expert_layers == 28,"unexpected routed layer count");
            bind(lm.logits,"output_read.logit",encoding::bf16,3);
            bind(lm.gain,"output_norm.weight",encoding::bf16,width);
            // Packed I8 with expanded scales + one vocabulary of output.
            fixed += vocabulary_size*(width+width/128*4+4);
        }
        fixed += (opt.resident ? vocabulary_size : 1)*width*2;
        fixed += sizeof(work)+2*65536*sizeof(float);
        slots = expert_layers*experts;
        if (!opt.resident && slots) {
            slots = std::min(slots,opt.cache_mib*mib/pair_bytes);
            require(slots >= top,"expert cache must hold at least ten pairs");
        }
        total = fixed+states+slots*pair_bytes;
        cap = opt.depth == 1 ? 256*mib : opt.resident ? 58*gib : opt.cache_mib <= 768 ? 5400*mib : 15*gib;
        require(total <= cap,"model exceeds HIP diagnostic budget");
    }
    layout(const layout &) = delete;
};

struct machine {
    layout & plan;
    runtime & rt;
    hipStream_t stream;
    work * w;
    uint16_t * embedding;
    float * table;
    int8_t * head_codes = nullptr;
    float * head_scales = nullptr;
    float * logits = nullptr;
    uint8_t * pool = nullptr;
    std::vector<uint8_t> pair;
    std::vector<int32_t> cached;
    size_t kept = 0, hits = 0, misses = 0, read_bytes = 0, position = 0;
    const rad1_m5::result * reference = nullptr;
    rad1_graph trunk_graph, head_graph;

    template<class T>
    T * array(size_t n) {
        return static_cast<T *>(rt.alloc(n*sizeof(T)));
    }

    machine(layout & p, runtime & device) : plan(p),rt(device),stream(device.stream),
        w(array<work>(1)), embedding(array<uint16_t>((p.opt.resident ? vocabulary_size : 1)*width)),
        table(array<float>(2*65536)), pair(pair_bytes), cached(p.expert_layers*experts,-1),
        trunk_graph(1,wide,1,[this](const float * x, float * dst, size_t) {
            const size_t token = size_t(*x);
            require(token < vocabulary_size,"invalid token");
            if (!plan.opt.resident) {
                const auto row = slice("token_embd.weight",0,token*width*2,width*2);
                rt.upload(embedding,row.data(),row.size());
            }
            const auto * src = embedding+(plan.opt.resident ? token*width : 0);
            embed<<<wide/256,256,0,stream>>>(src,w->streams);
            check(hipGetLastError());
            // One GGML node from token ID to the final wide residual.
            // Only the comparator downloads each intermediate layer.
            for (size_t i = 0; i < plan.layers.size(); ++i) {
                block(plan.layers[i]);
                if (reference) {
                    rt.download(dst,w->streams,wide*4);
                    validate(plan.layers[i],reference->trace[i],dst);
                }
            }
            if (!reference) {
                rt.download(dst,w->streams,wide*4);
            }
            require(std::all_of(dst,dst+wide,[](float v) { return std::isfinite(v); }),"non-finite HIP residual");
        }),
        head_graph(wide,vocabulary_size,1,[this](const float * x, float * dst, size_t) {
            rt.upload(w->streams,x,wide*4);
            read_stream(plan.lm,w->x);
            radgpu::launch_head(head_codes,head_scales,w->x,logits,vocabulary_size,width,stream);
            rt.download(dst,logits,vocabulary_size*4);
        }) {
        const auto clamp = rad1_m5::gpu_activation_table();
        rt.upload(table,clamp.data(),clamp.size()*4);
        for (auto & b : p.entries) {
            auto & m = *b.target;
            const auto host = plan.file.load(b.name);
            auto copy = [&](size_t i) {
                const auto & src = host.planes[i].data;
                read_bytes += src.size();
                auto * ptr = array<uint8_t>(src.size());
                rt.upload(ptr,src.data(),src.size());
                return ptr;
            };
            m.codes = copy(0);
            if (host.planes.size() == 2) {
                m.scales = reinterpret_cast<const uint16_t *>(copy(1));
            }
        }
        for (auto & l : plan.layers) {
            if (l.gdp) {
                l.rec = array<recurrent>(1);
            } else {
                l.kv = array<kv_row>(p.opt.length());
                l.index = array<index_row>(p.opt.length());
            }
            if (l.routed && p.opt.resident) {
                l.resident = array<uint8_t>(size_t(experts)*pair_bytes);
                for (int id = 0; id < experts; ++id) {
                    load_pair(l,id,l.resident+size_t(id)*pair_bytes);
                }
            }
        }
        if (!p.opt.resident && p.slots) {
            pool = array<uint8_t>(p.slots*pair_bytes);
        }
        if (p.opt.depth == full_depth) {
            load_head();
        }
        require(rt.allocated == p.total,"device footprint differs from plan");
    }

    std::vector<uint8_t> slice(const string & name, size_t i, size_t off, size_t n) {
        auto src = plan.file.slice(name,i,off,n);
        read_bytes += n;
        return src;
    }

    void load_head() {
        constexpr size_t rows = 4096, groups = width/128;
        head_codes = array<int8_t>(vocabulary_size*width);
        head_scales = array<float>(vocabulary_size*groups);
        logits = array<float>(vocabulary_size);
        std::vector<uint8_t> codes(rows*width);
        std::vector<float> scales(rows*groups);
        for (size_t first = 0; first < vocabulary_size; first += rows) {
            if (plan.opt.resident) {
                const auto x = slice("token_embd.weight",0,first*width*2,rows*width*2);
                rt.upload(embedding+first*width,x.data(),x.size());
            }
            const auto raw = slice("output.weight",0,first*width,rows*width);
            const auto sw = slice("output.weight",1,first*groups*2,rows*groups*2);
            for (size_t r = 0; r < rows; r += 32) {
                for (size_t j = 0; j < width; ++j) {
                    for (size_t i = 0; i < 32; ++i) {
                        codes[r*width+j*32+i] = raw[(r+i)*width+j];
                    }
                }
                for (size_t j = 0; j < groups; ++j) {
                    for (size_t i = 0; i < 32; ++i) {
                        const size_t at = ((r+i)*groups+j)*2;
                        const uint32_t v = uint32_t(sw[at])<<16 | uint32_t(sw[at+1])<<24;
                        std::memcpy(&scales[r*groups+j*32+i],&v,4);
                    }
                }
            }
            rt.upload(head_codes+first*width,codes.data(),codes.size());
            rt.upload(head_scales+first*groups,scales.data(),scales.size()*4);
        }
    }

    void load_pair(const layer & l, int id, uint8_t * dst) {
        for (int j = 0; j < 2; ++j) {
            const auto m = plan.file.load(expert_name(l,id,j != 0));
            auto * ptr = pair.data()+j*mx_bytes;
            std::memcpy(ptr,m.planes[0].data.data(),mx_codes);
            std::memcpy(ptr+mx_codes,m.planes[1].data.data(),mx_scales);
        }
        read_bytes += pair.size();
        rt.upload(dst,pair.data(),pair.size());
    }

    void reset() {
        position = 0;
        check(hipMemsetAsync(w,0,sizeof(work),stream));
        for (const auto & l : plan.layers) {
            if (l.gdp) {
                check(hipMemsetAsync(l.rec,0,sizeof(recurrent),stream));
            } else {
                check(hipMemsetAsync(l.kv,0,plan.opt.length()*sizeof(kv_row),stream));
                check(hipMemsetAsync(l.index,0,plan.opt.length()*sizeof(index_row),stream));
            }
        }
        check(hipStreamSynchronize(stream));
    }

    const int32_t * resolve(const layer & l) {
        if (l.resident) {
            hits += top;
            return w->picked.id;
        }
        // Keep the first distinct pairs in arrival order. The last ten
        // slots stream misses once full. Never evict a pair used by this
        // launch or allocate a second cache when a new prompt starts.
        std::array<int32_t,top> ids;
        rt.download(ids.data(),w->picked.id,sizeof(ids));
        for (int i = 0; i < top; ++i) {
            require(ids[i]>=0 && ids[i]<experts,"expert ID out of bounds");
            auto & slot = cached[l.moe*experts+ids[i]];
            if (slot >= 0) {
                ++hits;
                ids[i] = slot;
            } else {
                ++misses;
                const size_t at = kept < plan.slots-top ? size_t(slot=int32_t(kept++)) : plan.slots-top+i;
                load_pair(l,ids[i],pool+at*pair_bytes);
                ids[i] = int32_t(at);
            }
        }
        rt.upload(w->slots,ids.data(),sizeof(ids));
        return w->slots;
    }

    void read_stream(const read_set & s, float * out) {
        normalize<<<1,256,0,stream>>>(w->streams,out,width,s.gain.bf16(),nullptr,s.logits.bf16());
    }

    void write_stream(const write_set & s, const float * arm = nullptr) {
        residual<<<wide/256,256,0,stream>>>(w->streams,w->proj,arm,s.logits.bf16(),s.keep.bf16(),&w->fault);
    }

    void project(const matrix & m, const float * x, float * out) {
        const int groups = m.k/128;
        rotate<<<groups,32,0,stream>>>(x,w->codes,w->scales,&w->fault);
        affine<<<m.n/16,128,0,stream>>>(w->codes,w->scales,m.codes,m.scales,out,groups);
    }

    void recurrent_step(const layer & l) {
        plain<<<1,128,0,stream>>>(w->x,l.ab.bf16(),w->ab,96,false);
        conv<<<channels/256,256,0,stream>>>(w->tmp,l.kernel.bf16(),l.rec,w->qkv);
        gdp<<<heads,64,0,stream>>>(w->tmp,w->ab,w->qkv,l.alog.bf16(),l.bias.bf16(),l.gain.bf16(),l.rec,w->mix);
    }

    void attention(const layer & l) {
        normalize<<<1,256,0,stream>>>(w->x,w->q,width,l.qn.bf16(),l.qb.bf16(),nullptr);
        plain<<<2,128,0,stream>>>(w->x,l.index_w.bf16(),w->kw,132,false);
        normalize<<<1,128,0,stream>>>(w->kw,w->kw,128,l.kn.bf16(),l.kb.bf16(),nullptr);
        project(l.index_q,w->q,w->iq);
        store_sparse<<<9,32,0,stream>>>(w->tmp,w->kw,w->iq,l.kv+position,l.index+position,w->iq_rows,&w->fault);
        const int n = int(position+1);
        indexer<<<(n+63)/64,64,0,stream>>>(w->iq_rows,l.index,w->kw+128,n,w->scores);
        sdsa<<<16,256,0,stream>>>(w->tmp,l.kv,n,w->mix);
    }

    void routed(const layer & l) {
        plain<<<4,128,0,stream>>>(w->shortcut,l.router.bf16(),w->router,experts,true);
        select<<<1,experts,0,stream>>>(w->router,reinterpret_cast<const float *>(l.correction.codes),
                                      &w->picked,&w->fault);
        const auto * slots = resolve(l);
        const auto * base = l.resident ? l.resident : pool;
        project(l.latent_in,w->shortcut,w->latent_x);
        mx_quant<<<latent/128,128,0,stream>>>(w->latent_x,w->mx,w->factors,&w->fault);
        mx_project<false><<<dim3(hidden/16,top),128,0,stream>>>(w->mx,w->factors,base,slots,w->up,&w->fault);
        activation<<<top*hidden/256,256,0,stream>>>(w->up,table+65536,top*hidden);
        mx_quant<<<top*hidden/128,128,0,stream>>>(w->up,w->mx,w->factors,&w->fault);
        mx_project<true><<<dim3(latent/16,top),128,0,stream>>>(w->mx,w->factors,base,slots,w->down,&w->fault);
        combine<<<latent/128,128,0,stream>>>(w->down,&w->picked,w->sum);
        normalize<<<1,256,0,stream>>>(w->sum,w->sum,latent,l.latent_norm.bf16(),nullptr,nullptr);
        project(l.latent_out,w->sum,w->arm);
    }

    void block(const layer & l) {
        read_stream(l.attn,w->x);
        if (l.routed) {
            read_stream(l.shortcut,w->shortcut);
        }
        project(l.input,w->x,w->tmp);
        if (l.gdp) {
            recurrent_step(l);
        } else {
            attention(l);
        }
        project(l.output,w->mix,w->proj);
        write_stream(l.attn_out);
        if (l.dense || l.routed) {
            read_stream(l.ffn,w->x);
            project(l.up,w->x,w->tmp);
            activation<<<l.up.n/256,256,0,stream>>>(w->tmp,table,l.up.n);
            project(l.down,w->tmp,w->proj);
            if (l.routed) {
                routed(l);
            }
            write_stream(l.ffn_out,l.routed ? w->arm : nullptr);
        }
        check(hipGetLastError());
    }

    template<class T>
    void compare(const T * src, const std::vector<T> & expected, const string & what) {
        std::vector<T> row(expected.size());
        rt.download(row.data(),src,row.size()*sizeof(T));
        exact(expected.data(),row.data(),row.size(),what);
    }

    void validate(const layer & l, const rad1_m5::layer_trace & t, const float * out) {
        const auto key = "position "+std::to_string(position)+" "+l.prefix;
        if (l.gdp) {
            compare(l.rec->history,t.conv,key+"history");
            compare(l.rec->state,t.state,key+"GDP");
        } else {
            compare(reinterpret_cast<const uint8_t *>(l.kv),t.kv,key+"SDSA KV");
            compare(reinterpret_cast<const uint8_t *>(l.index),t.index,key+"SDSA index");
            compare(w->scores,t.scores,key+"SDSA scores");
        }
        if (l.routed) {
            compare(w->picked.id,t.routes,key+"route IDs");
            compare(w->picked.weight,t.probabilities,key+"route weights");
        }
        exact(t.streams.data(),out,wide,key+"streams");
    }

    std::vector<uint64_t> run(size_t run_id) {
        const options & opt = plan.opt;
        const auto start = clock_type::now();
        reset();
        const double reset_s = seconds(start);
        const size_t h2d = rt.h2d, d2h = rt.d2h, bytes = read_bytes, hit = hits, miss = misses;
        std::unique_ptr<rad1_m5::session> cpu;
        if (opt.verify) {
            cpu = std::make_unique<rad1_m5::session>(plan.file,opt.depth);
        }
        double pp = 0, ttft = 0, tg = 0;
        size_t emitted = 0, gdp_count = 0, sdsa_count = 0, route_count = 0;
        uint32_t next = 0;
        std::vector<uint64_t> hashes;
        while (position < opt.length()) {
            const bool prompt = position < opt.ids.size();
            const bool emit = opt.depth == full_depth && position+1 >= opt.ids.size();
            const uint32_t token = prompt ? opt.ids[position] : next;
            rad1_m5::result control;
            if (cpu) {
                control = cpu->step(token,emit);
                require(control.trace.size() == opt.depth,"incomplete CPU trace");
            }
            const auto begin = clock_type::now();
            const float id = float(token);
            reference = cpu ? &control : nullptr;
            const float * x = trunk_graph.run(&id);
            reference = nullptr;
            for (const auto & l : plan.layers) {
                gdp_count += l.gdp;
                sdsa_count += !l.gdp;
                route_count += l.routed ? top : 0;
            }
            unsigned fault;
            rt.download(&fault,&w->fault,sizeof(fault));
            require(!fault,"invalid HIP activation or MXFP4 scale");
            if (prompt) {
                pp += seconds(begin);
            }
            const float * scores = nullptr;
            if (emit) {
                scores = head_graph.run(x);
                require(std::all_of(scores,scores+vocabulary_size,[](float v) { return std::isfinite(v); }),
                        "non-finite HIP output");
                next = uint32_t(std::max_element(scores,scores+vocabulary_size)-scores);
                if (prompt) {
                    ttft += seconds(begin);
                } else {
                    tg += seconds(begin);
                }
                if (cpu) {
                    require(control.logits.size() == vocabulary_size,"incomplete CPU logits");
                    exact(control.logits.data(),scores,vocabulary_size,"output logits");
                }
            } else if (opt.depth == full_depth) {
                ttft += seconds(begin);
            }
            hashes.push_back(digest(x,wide));
            ++position;
            if (emit) {
                hashes.push_back(digest(scores,vocabulary_size));
                std::printf("run=%zu index=%zu next=%u logits=%016llx\n",run_id,emitted,next,
                            (unsigned long long)hashes.back());
                std::fflush(stdout);
                ++emitted;
                if (next == 2 && plan.file.tokens()[next] == "</s>") {
                    break;
                }
            }
        }
        const size_t generated = emitted ? emitted-1 : 0;
        require(hits-hit+misses-miss == route_count,"expert accounting mismatch");
        std::printf("run=%zu prompt=%zu ttft_s=%.6f pp_s=%.6f pp_tps=%.6f tg_steps=%zu tg_s=%.6f tg_tps=%.6f "
                    "blocks=%zu steps=%zu h2d_bytes=%zu d2h_bytes=%zu read_bytes=%zu hits=%zu misses=%zu "
                    "digest=%016llx reset_s=%.6f kept=%zu\n",run_id,opt.ids.size(),ttft,pp,opt.ids.size()/pp,
                    generated,tg,generated ? generated/tg : 0.0,opt.depth,position,rt.h2d-h2d,rt.d2h-d2h,
                    read_bytes-bytes,hits-hit,misses-miss,(unsigned long long)hashes.back(),reset_s,kept);
        if (cpu) {
            std::printf("check=exact layers=%zu logits=%zu routes=%zu gdp=%zu sdsa=%zu\n",
                        position*opt.depth,emitted*vocabulary_size,route_count,gdp_count,sdsa_count);
        }
        std::fflush(stdout);
        return hashes;
    }
};

void synthetic() {
    rad1_m5::block_selftest();
    runtime rt(8*mib);
    auto * w = static_cast<work *>(rt.alloc(sizeof(work)));
    auto * d = static_cast<uint8_t *>(rt.alloc(pair_bytes));
    check(hipMemsetAsync(w,0,sizeof(work),rt.stream));
    std::vector<uint8_t> bytes(pair_bytes,1);
    std::vector<uint16_t> scales(16,0x3f80);
    rt.upload(d,bytes.data(),16*128);
    rt.upload(d+2048,scales.data(),32);
    float x[2] = {1,0};
    rt.upload(w->x,x,sizeof(x));
    rotate<<<1,32,0,rt.stream>>>(w->x,w->codes,w->scales,&w->fault);
    affine<<<1,128,0,rt.stream>>>(w->codes,w->scales,d,reinterpret_cast<uint16_t *>(d+2048),w->proj,1);
    check(hipGetLastError());
    std::vector<float> y(16);
    rt.download(y.data(),w->proj,16*4);
    require(y == std::vector<float>(16,128.0f),"FWHT impulse failed");

    std::fill_n(bytes.begin(),mx_codes,0xba);
    std::fill_n(bytes.begin()+mx_codes,mx_scales,128);
    rt.upload(d,bytes.data(),mx_bytes);
    x[0] = 2;
    x[1] = 1;
    rt.upload(w->x,x,sizeof(x));
    mx_quant<<<latent/128,128,0,rt.stream>>>(w->x,w->mx,w->factors,&w->fault);
    mx_project<false><<<dim3(hidden/16,top),128,0,rt.stream>>>(w->mx,w->factors,d,w->slots,w->up,&w->fault);
    check(hipGetLastError());
    y.resize(hidden*top);
    rt.download(y.data(),w->up,y.size()*4);
    require(y == std::vector<float>(hidden*top,-7.0f),"MXFP4 nibble or scale mismatch");

    // Cover every byte value at each of the four positions in a packed
    // dword, including the sign bit on each low and high nibble.
    constexpr float grid[16] = {0,0.5f,1,1.5f,2,3,4,6,-0.0f,-0.5f,-1,-1.5f,-2,-3,-4,-6};
    for (int i = 0; i < hidden; ++i) {
        for (int j = 0; j < 4; ++j) {
            bytes[i*latent/2+j] = uint8_t(i+71*j);
        }
    }
    rt.upload(d,bytes.data(),mx_codes);
    const float a[8] = {1,2,4,8,-1,-2,-4,-8};
    rt.upload(w->x,a,sizeof(a));
    mx_quant<<<latent/128,128,0,rt.stream>>>(w->x,w->mx,w->factors,&w->fault);
    mx_project<false><<<dim3(hidden/16,top),128,0,rt.stream>>>(w->mx,w->factors,d,w->slots,w->up,&w->fault);
    check(hipGetLastError());
    rt.download(y.data(),w->up,y.size()*4);
    for (int i = 0; i < hidden; ++i) {
        float expected = 0;
        for (int j = 0; j < 8; ++j) {
            expected += a[j]*grid[(bytes[i*latent/2+j/2]>>(4*(j%2)))&15];
        }
        require(y[i] == 2*expected,"MXFP4 register lookup mismatch");
    }
    check(hipMemsetAsync(w->x,0,sizeof(w->x),rt.stream));
    rt.upload(w->x,x,sizeof(x));
    std::fill_n(bytes.begin(),32*128,1);
    rt.upload(d,bytes.data(),32*128);
    std::vector<float> s(32,1);
    rt.upload(w->scales,s.data(),32*4);
    radgpu::launch_head(reinterpret_cast<const int8_t *>(d),w->scales,w->x,w->proj,32,128,rt.stream);
    y.resize(32);
    rt.download(y.data(),w->proj,y.size()*4);
    require(y == std::vector<float>(32,3.0f),"affine head mismatch");
    unsigned fault;
    rt.download(&fault,&w->fault,sizeof(fault));
    require(!fault,"synthetic device fault");
    std::printf("synthetic=exact device_bytes=%zu\n",rt.allocated);
}

void execute(const options & o) {
    const auto start = clock_type::now();
    std::ifstream input(o.path,std::ios::binary);
    require(bool(input),"failed to open Mistral RAD1 file");
    const rad1_reader file(input,"mistrallarge5");
    layout plan(o,file);
    std::printf("planned_bytes=%zu cap_bytes=%zu fixed_bytes=%zu state_bytes=%zu expert_slots=%zu resident=%d\n",
                plan.total,plan.cap,plan.fixed,plan.states,plan.slots,int(o.resident));
    std::fflush(stdout);
    if (o.plan) {
        return;
    }
    runtime rt(plan.total);
    machine model(plan,rt);
    std::printf("setup_s=%.6f device_bytes=%zu h2d_bytes=%zu d2h_bytes=%zu read_bytes=%zu verify=%d\n",
                seconds(start),rt.allocated,rt.h2d,rt.d2h,model.read_bytes,int(o.verify));
    std::fflush(stdout);
    std::vector<uint64_t> first;
    for (size_t r = 1; r <= o.repeats; ++r) {
        auto actual = model.run(r);
        if (r == 1) {
            first = std::move(actual);
        } else {
            require(first == actual,"repeat changed activation or logit hashes");
        }
    }
}

} // namespace m5gpu

int main(int argc, char ** argv) try {
    if (argc == 1) {
        m5gpu::synthetic();
    } else {
        const auto opt = m5gpu::parse(argc,argv);
        m5gpu::execute(opt);
        if (opt.plan) {
            return 0;
        }
    }
    std::puts("Mistral 5 Nano HIP PASS");
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr,"Mistral 5 Nano HIP: %s\n",e.what());
    return 1;
}
