// [TAG_RAD1_GPU] DIAG 0615. SPDX-License-Identifier: Apache-2.0
// Mistral 5 Nano, one causal sequence, CPU-scheduled GGML nodes with HIP math.
// Adapted from the Radiance schedule at 9de96b5faed138c869a36611e8f269d229454c4c,
// Copyright 2026 Deadcode and the radiance contributors, arch/mistrallarge5.
// Changes: checked 0614 RAD1 planes, bounded device residency, raw MXFP4
// addresses and strict comparisons against the independent CPU graph.
#include "rad1-mistral5-blocks.h"
#include "rad1-graph.h"
#include "rad1-hip-runtime.h"
#include "rad1-hip-profile.h"
#include "rad1-mistral5-device.h"
#include "rad1-text-hip.h" // [TAG_RAD1_TEXT] DIAG 0618

#include <algorithm>
#include <array>
#include <bitset>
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
constexpr size_t tile_rows = 16;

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
    bool verify = false, resident = false, plan = false, profile = false;
    bool pair_batches = false, audit = false;
    size_t prefill = 0;
    size_t repeats = 1, cache_mib = 768, count = 2, depth = full_depth;
    string path;
    std::vector<uint32_t> ids{1}, alt;
    rad1_cli::prompt text;
    size_t length() const { return ids.size()+count-1; }
    bool tracked() const { return profile || !alt.empty() || prefill; }
    size_t rows() const { return prefill == tile_rows || pair_batches ? tile_rows : 1; }
    size_t batch(size_t run) const {
        // [TAG_RAD1_GPU_BATCH] ABBAAB or its inverse, one loaded instance.
        return pair_batches && (run == 2 || run == 3 || run == 6) ?
            (prefill == 1 ? tile_rows : 1) : (prefill ? prefill : 1);
    }
};

uint32_t number(const string & s, uint32_t lo, uint32_t hi) {
    uint32_t n;
    const auto * end = s.data()+s.size();
    const auto r = std::from_chars(s.data(),end,n);
    require(r.ec == std::errc{} && r.ptr == end && n>=lo && n<=hi,"invalid number");
    return n;
}

std::vector<uint32_t> parse_ids(const string & s) {
    std::vector<uint32_t> ids;
    size_t pos = 0;
    for (;;) {
        const size_t j = s.find(',',pos);
        ids.push_back(number(s.substr(pos,j-pos),0,vocabulary_size-1));
        require(ids.size()<=max_steps,"excessive prompt");
        if (j == string::npos) {
            return ids;
        }
        pos = j+1;
    }
}

options parse(int argc, char ** argv) {
    options o;
    bool cache_set = false, named_count = false;
    int i = 1;
    while (i < argc && !std::strncmp(argv[i],"--",2)) {
        const string arg(argv[i++]);
        if (arg == "--check") {
            o.verify = true;
        } else if (arg == "--prompt" && i < argc) {
            o.text.set(argv[i++]);
        } else if (arg.rfind("--prompt=",0) == 0) {
            o.text.set(argv[i-1]+9,true);
        } else if (arg == "--generate" && i < argc) {
            require(!named_count,"duplicate --generate");
            named_count = true;
            o.count = number(argv[i++],1,max_steps);
        } else if (arg == "--plan") {
            o.plan = true;
        } else if (arg == "--profile") {
            o.profile = true;
        } else if (arg == "--prefill-batch" && i < argc) {
            o.prefill = number(argv[i++],1,tile_rows);
            require(o.prefill == 1 || o.prefill == tile_rows,"--prefill-batch requires 1 or 16");
        } else if (arg == "--pair-batches") {
            o.pair_batches = true;
        } else if (arg == "--audit-states") {
            o.audit = true;
        } else if (arg == "--alt-ids" && i < argc) {
            o.alt = parse_ids(argv[i++]);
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
            "usage: [--plan] [--check] [--resident|--cache-mib N] [--repeat N] "
            "[--profile|--alt-ids IDS] [--prefill-batch 1|16 [--pair-batches [--audit-states]]] "
            "(--prompt TEXT [--generate COUNT] MODEL | MODEL [IDS [COUNT [DEPTH]]])");
    o.path = argv[i++];
    require(!named_count || !o.text.input.empty(),"--generate requires --prompt");
    require(o.text.input.empty() || (i == argc && o.alt.empty()),
            "--prompt conflicts with positional IDs or --alt-ids");
    if (i < argc) {
        o.ids = parse_ids(argv[i++]);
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
    // [TAG_RAD1_GPU_TUNE] The bounded path already reads route IDs. Never
    // add per-layer synchronizations to the resident path just for counters.
    require(!o.tracked() || (!o.resident && (o.depth == full_depth || (o.prefill && !o.profile && o.alt.empty()))),
            "route tracking requires a bounded full stack");
    require(!o.profile || (o.repeats == 5 && o.count >= 2 && !o.verify && o.alt.empty()),
            "--profile requires --repeat 5, COUNT >= 2, no --check or --alt-ids");
    require(o.alt.empty() || (o.alt.size() == o.ids.size() && o.alt != o.ids && o.repeats >= 3),
            "--alt-ids requires a different same-length prompt and --repeat >= 3");
    require(!o.pair_batches || (o.prefill && o.depth == full_depth && !o.profile && o.alt.empty() &&
            (o.repeats == 6 || o.repeats == 2)),
            "--pair-batches needs --prefill-batch, full depth, --repeat 2 or 6 and a single prompt");
    require(!o.audit || (o.pair_batches && o.repeats == 2 && o.count == 2 && !o.verify),
            "--audit-states requires --pair-batches --repeat 2, COUNT=2 and no --check");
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

// One workspace per active row, reused across layers. The largest affine input is the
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
        fixed += opt.rows()*sizeof(work)+2*65536*sizeof(float);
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

// [TAG_RAD1_GPU_TUNE] The 4096 and 12288-wide down projections alias
// DRAM channels in row-major order. Repack once, in the final buffers.
void pack(uint8_t * codes, uint16_t * scales, int n, int k, hipStream_t stream) {
    if (k == 4096 || k == 12288) {
        require(n%32 == 0,"invalid packed projection shape");
        auto * w = reinterpret_cast<i4 *>(codes);
        if (k == 4096) {
            pack_affine<32><<<n/16,512,0,stream>>>(w,scales);
        } else {
            pack_affine<96><<<n/16,512,0,stream>>>(w,scales);
        }
        check(hipGetLastError());
    }
}

void launch_affine(const matrix & m, work * w, float * out, hipStream_t stream) {
    const auto * a = reinterpret_cast<const i4 *>(w->codes);
    const auto * b = reinterpret_cast<const i4 *>(m.codes);
    if (m.k == 4096) {
        packed_affine<32><<<m.n/32,128,0,stream>>>(a,w->scales,b,m.scales,out);
    } else if (m.k == 12288) {
        packed_affine<96><<<m.n/32,128,0,stream>>>(a,w->scales,b,m.scales,out);
    } else {
        affine<<<m.n/16,128,0,stream>>>(w->codes,w->scales,m.codes,m.scales,out,m.k/128);
    }
}

// [TAG_RAD1_GPU_BATCH] 0617. Adapt the 0612 M16 kernel and Radiance
// 9de96b5f libhalo/halo_gemm_fp8a8.hip (Apache-2.0) to v2's two layouts.
// One wave owns 16x16 products. Stage raw rows in LDS, read packed rows
// directly. Dot products are exact integers. Fold groups in CPU order.
// Duplicate row zero inside the WMMA fragment only. Never write a pad row.
using i8 = int __attribute__((ext_vector_type(8)));
template<bool packed>
__global__ void wmma16(work * rows, int active, const i4 * weights, const uint16_t * scales,
                       int groups, bool output) {
    __shared__ i4 raw[2][16][9];
    const int wave = threadIdx.x/32, lane = threadIdx.x%32;
    const int tile = blockIdx.x*2+wave, c = lane%16, parity = lane/16;
    const int col = tile*16+c;
    const auto * a = reinterpret_cast<const i4 *>(rows[c < active ? c : 0].codes);
    float acc[8] = {};
    for (int b = 0; b < groups; ++b) {
        if constexpr (!packed) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r = lane/8+4*j;
                raw[wave][r][lane%8] = weights[((tile*16+r)*groups+b)*8+lane%8];
            }
            __syncthreads();
        }
        i8 dot = {};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const i4 w = packed ? weights[((tile*groups+b)*8+j)*16+c] : raw[wave][c][j];
            dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true,a[b*8+j],true,w,dot,false);
        }
        if constexpr (!packed) {
            __syncthreads();
        }
        const float sw = read(scales,packed ? (tile*groups+b)*16+c : col*groups+b);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = 2*i+parity;
            if (r < active) {
                acc[i] += (float(dot[i])*rows[r].scales[b])*sw;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r = 2*i+parity;
        if (r < active) {
            (output ? rows[r].proj : rows[r].tmp)[col] = bf(acc[i]);
        }
    }
}

void launch_tile(const matrix & m, work * rows, size_t active, bool output, hipStream_t stream) {
    require(active && active <= tile_rows && m.n > 0 && m.n%32 == 0 &&
            m.n <= (output ? width : 18432) && m.k > 0 && m.k%128 == 0 && m.k <= 12288,
            "invalid WMMA panel");
    const auto * codes = reinterpret_cast<const i4 *>(m.codes);
    if (m.k == 4096 || m.k == 12288) {
        wmma16<true><<<m.n/32,64,0,stream>>>(rows,int(active),codes,m.scales,m.k/128,output);
    } else {
        wmma16<false><<<m.n/32,64,0,stream>>>(rows,int(active),codes,m.scales,m.k/128,output);
    }
    check(hipGetLastError());
}

// Caller provides zeroed work, at least 399360 writable scratch bytes.
void tune_selftest(runtime & rt, work * w, uint8_t * d) {
    // Both packed strides against the original raw-plane kernel. Exercise
    // distinct scales, signed codes and wrap-around in the rotated groups.
    for (const int k : {4096,12288}) {
        constexpr int n = 32;
        static_assert(n*12288*65/64 <= 2*65536*sizeof(float), "table scratch too small");
        const int groups = k/128;
        std::vector<int8_t> codes(n*k);
        std::vector<uint16_t> sw(n*groups);
        std::vector<float> sx(groups);
        for (size_t i = 0; i < codes.size(); ++i) {
            codes[i] = int8_t(int((i*127+i/131)%255)-127);
        }
        for (int i = 0; i < n*groups; ++i) {
            sw[i] = uint16_t(0x3900+i%1531);
        }
        for (int i = 0; i < groups; ++i) {
            sx[i] = 0.0007f*(i+1);
        }
        auto * weights = reinterpret_cast<uint16_t *>(d+n*k);
        rt.upload(w->codes,codes.data(),k);
        rt.upload(w->scales,sx.data(),groups*4);
        rt.upload(d,codes.data(),codes.size());
        rt.upload(weights,sw.data(),sw.size()*2);
        affine<<<n/16,128,0,rt.stream>>>(w->codes,w->scales,d,weights,w->proj,groups);
        check(hipGetLastError());
        pack(d,weights,n,k,rt.stream);
        launch_affine({d,weights,n,k},w,w->mix,rt.stream);
        check(hipGetLastError());
        std::array<float,n> raw, packed;
        rt.download(raw.data(),w->proj,n*4);
        rt.download(packed.data(),w->mix,n*4);
        exact(raw.data(),packed.data(),n,"packed affine");
    }
    // Equal scores across and within lanes must preserve smallest-ID ties.
    std::array<float,experts> correction{};
    for (const int i : {511,32,31,255,0}) {
        correction[i] = 1;
    }
    correction[96] = 2;
    rt.upload(w->tmp,correction.data(),sizeof(correction));
    select<<<1,experts,0,rt.stream>>>(w->router,w->tmp,&w->picked,&w->fault);
    check(hipGetLastError());
    route picked;
    rt.download(&picked,&w->picked,sizeof(picked));
    const int32_t expected_route[top] = {96,0,31,32,255,511,1,2,3,4};
    exact(expected_route,picked.id,top,"route ties");
    unsigned fault;
    rt.download(&fault,&w->fault,sizeof(fault));
    require(!fault,"packed affine or route fault");
}

// [TAG_RAD1_GPU_BATCH] Direct WMMA vs the original row-major affine at
// each deployed K. The one-block smoke borrows the same table storage as
// tune_selftest. Poisoned output slots must survive each partial panel.
void panel_selftest(runtime & rt, work * rows, uint8_t * d) {
    constexpr int n = 32;
    std::array<float,n> poison;
    poison.fill(-1234567.0f);
    for (const int k : {1536,3072,4096,12288}) {
        const int groups = k/128;
        std::vector<int8_t> codes(n*k);
        std::vector<uint16_t> sw(n*groups);
        for (size_t i = 0; i < codes.size(); ++i) {
            codes[i] = int8_t(int((i*97+i/113)%255)-127);
        }
        for (int i = 0; i < n*groups; ++i) {
            sw[i] = uint16_t(0x3900+i%1531);
        }
        auto * weights = reinterpret_cast<uint16_t *>(d+n*k);
        rt.upload(d,codes.data(),codes.size());
        rt.upload(weights,sw.data(),sw.size()*2);
        std::array<std::array<float,n>,tile_rows> expected;
        for (size_t r = 0; r < tile_rows; ++r) {
            std::vector<float> sx(groups);
            for (int i = 0; i < groups; ++i) {
                sx[i] = 0.0007f*(i+1+r);
            }
            rt.upload(rows[r].codes,codes.data()+r*k,k);
            rt.upload(rows[r].scales,sx.data(),groups*4);
            affine<<<n/16,128,0,rt.stream>>>(rows[r].codes,rows[r].scales,d,weights,rows[r].mix,groups);
            check(hipGetLastError());
            rt.download(expected[r].data(),rows[r].mix,n*4);
        }
        pack(d,weights,n,k,rt.stream);
        for (const size_t length : {1,2,5,6,7,15,16,17,32,64}) {
            for (size_t first = 0; first < length; first += tile_rows) {
                const size_t active = std::min(tile_rows,length-first);
                for (size_t r = 0; r < tile_rows; ++r) {
                    rt.upload(rows[r].proj,poison.data(),n*4);
                }
                launch_tile({d,weights,n,k},rows,active,true,rt.stream);
                for (size_t r = 0; r < tile_rows; ++r) {
                    std::array<float,n> dst;
                    rt.download(dst.data(),rows[r].proj,n*4);
                    exact((r < active ? expected[r] : poison).data(),dst.data(),n,"WMMA panel");
                }
            }
        }
    }
    std::puts("synthetic=exact wmma_rows=1,2,5,6,7,15,16,17,32,64");
}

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
    // [TAG_RAD1_GPU_TUNE] Logical pairs before the cache slot remap.
    std::bitset<full_depth*experts> seen, all_seen;
    uint64_t route_hash = 0;
    radgpu::profile timing;
    size_t kept = 0, hits = 0, misses = 0, read_bytes = 0, position = 0;
    const rad1_m5::result * reference = nullptr;
    rad1_graph trunk_graph, head_graph;
    std::unique_ptr<rad1_graph> panel_graph;
    size_t active = 1, row = 0;
    std::array<uint32_t,tile_rows*full_depth*top> route_keys{};

    template<class T>
    T * array(size_t n) {
        return static_cast<T *>(rt.alloc(n*sizeof(T)));
    }

    machine(layout & p, runtime & device) : plan(p),rt(device),stream(device.stream),
        w(array<work>(p.opt.rows())), embedding(array<uint16_t>((p.opt.resident ? vocabulary_size : 1)*width)),
        table(array<float>(2*65536)), pair(pair_bytes), cached(p.expert_layers*experts,-1),
        trunk_graph(1,wide,1,[this](const float * x, float * dst, size_t) {
            load_token(size_t(*x));
            // One GGML node from token ID to the final wide residual.
            // Only the comparator downloads each intermediate layer.
            for (size_t i = 0; i < plan.layers.size(); ++i) {
                block(plan.layers[i]);
                if (reference) {
                    rt.download(dst,w->streams,wide*4);
                    validate_state(plan.layers[i],reference->trace[i]);
                    validate_output(plan.layers[i],reference->trace[i],dst);
                }
            }
            if (!reference) {
                rt.download(dst,w->streams,wide*4);
            }
            require(std::all_of(dst,dst+wide,[](float v) { return std::isfinite(v); }),"non-finite HIP residual");
        }),
        head_graph(wide,vocabulary_size,1,[this](const float * x, float * dst, size_t) {
            rt.upload(w->streams,x,wide*4);
            timing.mark(nullptr); // Skip trunk readback and GGML head input.
            read_stream(plan.lm,w->x);
            radgpu::launch_head(head_codes,head_scales,w->x,logits,vocabulary_size,width,stream);
            timing.mark("head");
            rt.download(dst,logits,vocabulary_size*4);
        }) {
        if (p.opt.rows() == tile_rows) {
            panel_graph = std::make_unique<rad1_graph>(1,wide,tile_rows,
                [this](const float * x, float * dst, size_t) { panel(x,dst); });
        }
        if (p.opt.verify && p.opt.depth == 1) {
            // The one-block smoke otherwise never reaches the router.
            // Reuse the activation table allocation before its first upload.
            check(hipMemsetAsync(w,0,sizeof(work),stream));
            tune_selftest(rt,w,reinterpret_cast<uint8_t *>(table));
            std::puts("synthetic=exact packed_k=4096,12288 route_ties=10");
            if (panel_graph) {
                panel_selftest(rt,w,reinterpret_cast<uint8_t *>(table));
            }
        }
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
            auto * codes = copy(0);
            m.codes = codes;
            if (host.planes.size() == 2) {
                auto * scales = reinterpret_cast<uint16_t *>(copy(1));
                m.scales = scales;
                pack(codes,scales,m.n,m.k,stream);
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
        check(hipMemsetAsync(w,0,plan.opt.rows()*sizeof(work),stream));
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

    void load_token(size_t token) {
        require(token < vocabulary_size,"invalid token");
        if (!plan.opt.resident) {
            const auto data = slice("token_embd.weight",0,token*width*2,width*2);
            rt.upload(embedding,data.data(),data.size());
        }
        const auto * src = embedding+(plan.opt.resident ? token*width : 0);
        timing.start();
        embed<<<wide/256,256,0,stream>>>(src,w->streams);
        timing.mark("embed");
        check(hipGetLastError());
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
            const int key = l.moe*experts+ids[i];
            if (plan.opt.tracked()) {
                seen.set(key);
                // Admission is layer-major inside a panel. Audit the same
                // logical token/layer/rank order in both arms, before remap.
                route_keys[(row*plan.expert_layers+l.moe)*top+i] = uint32_t(key);
            }
            auto & slot = cached[key];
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

    void quantize(const matrix & m, const float * x) {
        const int groups = m.k/128;
        rotate<<<groups,32,0,stream>>>(x,w->codes,w->scales,&w->fault);
    }

    void project(const matrix & m, const float * x, float * out) {
        quantize(m,x);
        launch_affine(m,w,out,stream);
    }

    void recurrent_step(const layer & l) {
        plain<<<1,128,0,stream>>>(w->x,l.ab.bf16(),w->ab,96,false);
        timing.mark("gdp_ab");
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
        timing.mark("router");
        select<<<1,experts,0,stream>>>(w->router,reinterpret_cast<const float *>(l.correction.codes),
                                      &w->picked,&w->fault);
        timing.mark("select");
        const auto * slots = resolve(l);
        const auto * base = l.resident ? l.resident : pool;
        timing.mark(nullptr); // Skip synchronous route IDs and weights.
        project(l.latent_in,w->shortcut,w->latent_x);
        timing.mark("latent_in");
        mx_quant<<<latent/128,128,0,stream>>>(w->latent_x,w->mx,w->factors,&w->fault);
        mx_project<false><<<dim3(hidden/16,top),128,0,stream>>>(w->mx,w->factors,base,slots,w->up,&w->fault);
        timing.mark("mx_up");
        activation<<<top*hidden/256,256,0,stream>>>(w->up,table+65536,top*hidden);
        mx_quant<<<top*hidden/128,128,0,stream>>>(w->up,w->mx,w->factors,&w->fault);
        mx_project<true><<<dim3(latent/16,top),128,0,stream>>>(w->mx,w->factors,base,slots,w->down,&w->fault);
        timing.mark("mx_down");
        combine<<<latent/128,128,0,stream>>>(w->down,&w->picked,w->sum);
        normalize<<<1,256,0,stream>>>(w->sum,w->sum,latent,l.latent_norm.bf16(),nullptr,nullptr);
        project(l.latent_out,w->sum,w->arm);
        timing.mark("latent_out");
    }

    void block(const layer & l) {
        read_stream(l.attn,w->x);
        if (l.routed) {
            read_stream(l.shortcut,w->shortcut);
        }
        timing.mark("attn_read");
        project(l.input,w->x,w->tmp);
        timing.mark(l.gdp ? "gdp_in" : "sdsa_in");
        if (l.gdp) {
            recurrent_step(l);
        } else {
            attention(l);
        }
        timing.mark(l.gdp ? "gdp_state" : "sdsa");
        project(l.output,w->mix,w->proj);
        timing.mark(l.gdp ? "gdp_out" : "sdsa_out");
        write_stream(l.attn_out);
        timing.mark("attn_write");
        if (l.dense || l.routed) {
            read_stream(l.ffn,w->x);
            timing.mark("ffn_read");
            project(l.up,w->x,w->tmp);
            activation<<<l.up.n/256,256,0,stream>>>(w->tmp,table,l.up.n);
            project(l.down,w->tmp,w->proj);
            timing.mark(l.routed ? "shared" : "dense");
            if (l.routed) {
                routed(l);
            }
            write_stream(l.ffn_out,l.routed ? w->arm : nullptr);
            timing.mark("ffn_write");
        }
        check(hipGetLastError());
    }

    // [TAG_RAD1_GPU_BATCH] Mixers, KV writes and expert resolution still
    // advance one real token at a time in each layer. Only independent
    // projections see a 16-row fragment. No padded token touches state.
    void panel(const float * ids, float * dst) {
        work * const base = w;
        const size_t first = position;
        auto each = [&](auto fn) {
            for (row = 0; row < active; ++row) {
                w = base+row;
                position = first+row;
                fn();
            }
            row = 0;
            w = base;
            position = first;
        };
        each([&] { load_token(size_t(ids[row])); });
        for (size_t i = 0; i < plan.layers.size(); ++i) {
            const auto & l = plan.layers[i];
            const bool ffn = l.dense || l.routed;
            each([&] {
                read_stream(l.attn,w->x);
                if (l.routed) {
                    read_stream(l.shortcut,w->shortcut);
                }
                quantize(l.input,w->x);
            });
            launch_tile(l.input,w,active,false,stream);
            each([&] {
                if (l.gdp) {
                    recurrent_step(l);
                } else {
                    attention(l);
                }
                // Check recurrent state before the next row mutates it.
                if (reference) {
                    validate_state(l,reference[row].trace[i]);
                }
                quantize(l.output,w->mix);
            });
            launch_tile(l.output,w,active,true,stream);
            each([&] {
                write_stream(l.attn_out);
                if (ffn) {
                    read_stream(l.ffn,w->x);
                    quantize(l.up,w->x);
                }
            });
            if (ffn) {
                launch_tile(l.up,w,active,false,stream);
                each([&] {
                    activation<<<l.up.n/256,256,0,stream>>>(w->tmp,table,l.up.n);
                    quantize(l.down,w->tmp);
                });
                launch_tile(l.down,w,active,true,stream);
            }
            each([&] {
                if (l.routed) {
                    routed(l);
                }
                if (ffn) {
                    write_stream(l.ffn_out,l.routed ? w->arm : nullptr);
                }
                check(hipGetLastError());
                if (reference || i+1 == plan.layers.size()) {
                    rt.download(dst+row*wide,w->streams,wide*4);
                }
                if (reference) {
                    validate_output(l,reference[row].trace[i],dst+row*wide);
                }
            });
        }
        require(std::all_of(dst,dst+active*wide,[](float v) { return std::isfinite(v); }),
                "non-finite HIP panel residual");
    }

    template<class T>
    void compare(const T * src, const std::vector<T> & expected, const string & what) {
        std::vector<T> row(expected.size());
        rt.download(row.data(),src,row.size()*sizeof(T));
        exact(expected.data(),row.data(),row.size(),what);
    }

    void validate_state(const layer & l, const rad1_m5::layer_trace & t) {
        const auto key = "position "+std::to_string(position)+" "+l.prefix;
        if (l.gdp) {
            compare(l.rec->history,t.conv,key+"history");
            compare(l.rec->state,t.state,key+"GDP");
        } else {
            compare(reinterpret_cast<const uint8_t *>(l.kv),t.kv,key+"SDSA KV");
            compare(reinterpret_cast<const uint8_t *>(l.index),t.index,key+"SDSA index");
            compare(w->scores,t.scores,key+"SDSA scores");
        }
    }

    void validate_output(const layer & l, const rad1_m5::layer_trace & t, const float * out) {
        const auto key = "position "+std::to_string(position)+" "+l.prefix;
        if (l.routed) {
            compare(w->picked.id,t.routes,key+"route IDs");
            compare(w->picked.weight,t.probabilities,key+"route weights");
        }
        exact(t.streams.data(),out,wide,key+"streams");
    }

    // Outside timed comparisons, capture all live causal state after
    // prefill and again after consuming the first greedy prediction.
    void snapshot(std::vector<uint8_t> & out) {
        auto copy = [&](const void * src, size_t n) {
            const size_t off = out.size();
            out.resize(off+n);
            rt.download(out.data()+off,src,n);
        };
        for (const auto & l : plan.layers) {
            if (l.gdp) {
                copy(l.rec,sizeof(recurrent));
            } else {
                copy(l.kv,position*sizeof(kv_row));
                copy(l.index,position*sizeof(index_row));
            }
        }
    }

    std::vector<uint64_t> run(size_t run_id, bool alternate, bool verify, std::vector<uint8_t> & audit) {
        const options & opt = plan.opt;
        const auto & ids = alternate ? opt.alt : opt.ids;
        const size_t batch = opt.batch(run_id);
        const char label = alternate ? 'B' : 'A';
        const bool profiled = opt.profile && run_id == 5;
        if (opt.audit) {
            audit.reserve(2*(plan.states+vocabulary_size*4)+opt.length()*(wide+plan.expert_layers*top)*4);
        }
        auto save = [&](const void * src, size_t n) {
            const auto * bytes = static_cast<const uint8_t *>(src);
            audit.insert(audit.end(),bytes,bytes+n);
        };
        seen.reset();
        route_hash = 14695981039346656037ull;
        const auto start = clock_type::now();
        reset();
        const double reset_s = seconds(start);
        const size_t h2d = rt.h2d, d2h = rt.d2h, bytes = read_bytes, hit = hits, miss = misses;
        std::unique_ptr<rad1_m5::session> cpu;
        if (verify) {
            cpu = std::make_unique<rad1_m5::session>(plan.file,opt.depth);
        }
        double pp = 0, ttft = 0, tg = 0;
        size_t emitted = 0, gdp_count = 0, sdsa_count = 0, route_count = 0;
        uint32_t next = 0;
        rad1_cli::response answer(opt.text);
        std::vector<uint64_t> hashes;
        while (position < opt.length()) {
            const bool prompt = position < ids.size();
            const bool tile = prompt && batch == tile_rows;
            active = tile ? std::min(tile_rows,ids.size()-position) : 1;
            const bool emit = opt.depth == full_depth && position+active >= ids.size();
            std::array<float,tile_rows> panel_ids{};
            std::vector<rad1_m5::result> control;
            for (size_t r = 0; r < active; ++r) {
                const uint32_t token = prompt ? ids[position+r] : next;
                panel_ids[r] = float(token);
                if (cpu) {
                    control.emplace_back(cpu->step(token,emit && r+1 == active));
                    require(control.back().trace.size() == opt.depth,"incomplete CPU trace");
                }
            }
            if (profiled && position+1 == opt.length()) {
                timing.prepare(1024,stream);
            }
            const auto begin = clock_type::now();
            reference = cpu ? control.data() : nullptr;
            const float * x = (tile ? *panel_graph : trunk_graph).run(panel_ids.data());
            reference = nullptr;
            for (const auto & l : plan.layers) {
                gdp_count += l.gdp ? active : 0;
                sdsa_count += l.gdp ? 0 : active;
                route_count += l.routed ? active*top : 0;
            }
            const size_t routes = plan.expert_layers*top;
            if (opt.tracked()) {
                for (size_t j = 0; j < active*routes; ++j) {
                    route_hash = (route_hash^route_keys[j])*1099511628211ull;
                }
            }
            for (size_t r = 0; r < active; ++r) {
                unsigned fault;
                rt.download(&fault,&w[r].fault,sizeof(fault));
                require(!fault,"invalid HIP activation or MXFP4 scale");
            }
            if (prompt) {
                pp += seconds(begin);
            }
            const float * scores = nullptr;
            if (emit) {
                scores = head_graph.run(x+(active-1)*wide);
                require(std::all_of(scores,scores+vocabulary_size,[](float v) { return std::isfinite(v); }),
                        "non-finite HIP output");
                next = uint32_t(std::max_element(scores,scores+vocabulary_size)-scores);
                if (prompt) {
                    ttft += seconds(begin);
                } else {
                    tg += seconds(begin);
                }
                if (cpu) {
                    const auto & expected = control.back().logits;
                    require(expected.size() == vocabulary_size,"incomplete CPU logits");
                    exact(expected.data(),scores,vocabulary_size,"output logits");
                }
            } else if (opt.depth == full_depth) {
                ttft += seconds(begin);
            }
            for (size_t r = 0; r < active; ++r) {
                hashes.push_back(digest(x+r*wide,wide));
                if (opt.audit) {
                    save(x+r*wide,wide*4);
                    save(route_keys.data()+r*routes,routes*4);
                }
            }
            position += active;
            if (emit) {
                if (opt.audit) {
                    save(scores,vocabulary_size*4);
                    snapshot(audit);
                }
                hashes.push_back(next);
                hashes.push_back(digest(scores,vocabulary_size));
                std::printf("run=%zu index=%zu next=%u logits=%016llx\n",run_id,emitted,next,
                            (unsigned long long)hashes.back());
                std::fflush(stdout);
                ++emitted;
                if (answer.decoder ? answer.push(next) : next == 2 && plan.file.tokens()[next] == "</s>") {
                    break;
                }
            }
        }
        const size_t generated = emitted ? emitted-1 : 0;
        require(!opt.audit || emitted == 2,"EOS before state audit");
        require(hits-hit+misses-miss == route_count,"expert accounting mismatch");
        if (profiled) {
            require(emitted == opt.count,"EOS before profiling step");
            timing.report(run_id,generated);
        }
        std::printf("run=%zu prompt=%zu ttft_s=%.6f pp_s=%.6f pp_tps=%.6f tg_steps=%zu tg_s=%.6f tg_tps=%.6f "
                    "blocks=%zu steps=%zu h2d_bytes=%zu d2h_bytes=%zu read_bytes=%zu hits=%zu misses=%zu "
                    "digest=%016llx reset_s=%.6f kept=%zu",run_id,ids.size(),ttft,pp,ids.size()/pp,
                    generated,tg,generated ? generated/tg : 0.0,opt.depth,position,rt.h2d-h2d,rt.d2h-d2h,
                    read_bytes-bytes,hits-hit,misses-miss,(unsigned long long)hashes.back(),reset_s,kept);
        if (opt.tracked()) {
            all_seen |= seen;
            std::printf(" case=%c unique_pairs=%zu union_pairs=%zu route_hash=%016llx",
                        label,seen.count(),all_seen.count(),(unsigned long long)route_hash);
            hashes.push_back(route_hash);
        }
        if (opt.prefill) {
            std::printf(" prefill_batch=%zu",batch);
        }
        std::putchar('\n');
        if (cpu) {
            std::printf("check=exact layers=%zu logits=%zu routes=%zu gdp=%zu sdsa=%zu",
                        position*opt.depth,emitted*vocabulary_size,route_count,gdp_count,sdsa_count);
            if (!opt.alt.empty()) {
                std::printf(" case=%c",label);
            }
            std::putchar('\n');
        }
        answer.report(run_id);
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

    tune_selftest(rt,w,d);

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

void execute(options o) {
    const auto start = clock_type::now();
    std::ifstream input(o.path,std::ios::binary);
    require(bool(input),"failed to open Mistral RAD1 file");
    const rad1_reader file(input,"mistrallarge5");
    o.text.encode(file,o.ids,max_steps+1-o.count);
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
    std::array<std::vector<uint64_t>,2> first;
    std::array<std::vector<uint8_t>,2> audit;
    for (size_t r = 1; r <= o.repeats; ++r) {
        // [TAG_RAD1_GPU_TUNE] AAB repeated, one machine. Clear sequence
        // state per response but preserve the exact same expert cache.
        const bool alternate = !o.alt.empty() && r%3 == 0;
        auto & expected = first[alternate];
        const bool verify = o.verify && (o.pair_batches ? r <= 2 : o.alt.empty() || expected.empty());
        auto actual = model.run(r,alternate,verify,audit[o.audit && r == 2]);
        if (expected.empty()) {
            expected = std::move(actual);
        } else {
            require(expected == actual,"repeat changed greedy IDs, activation, logit or route hashes");
        }
    }
    if (o.audit) {
        require(!audit[0].empty() && audit[0] == audit[1],"prefill state audit mismatch");
        std::printf("audit=exact checkpoints=2 bytes=%zu\n",audit[0].size());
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
