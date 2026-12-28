// [TAG_DSV41_KV_SHADER] Standalone CPU oracle and optional software Vulkan test.
// The separate [TAG_DSV41_KV_RADV] build requires an explicit physical-device argument.
#include "llama-dsv41-cpu.h"
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <vector>

#define REQUIRE(x) do { if (!(x)) { std::fprintf(stderr, "refused line %d\n", __LINE__); std::_Exit(3); } } while (0)
using uint = uint32_t;
using words = std::vector<uint>;
using dsv41_cpu::bits;
static float fp(uint b) {
    float x;
    std::memcpy(&x, &b, sizeof(x));
    return x;
}

namespace shader {
using std::max;
static int findMSB(uint i) { return 31 - __builtin_clz(i); }
static uint floatBitsToUint(float f) { return bits(f); }
static float uintBitsToFloat(uint b) { return fp(b); }
#include "dsv41-kv.glsl"
} // namespace shader

static void verify_math() {
    using namespace dsv41_cpu;
    using namespace shader;
    // All nonnegative finite BF16 magnitudes as peaks, including subnormals.
    for (uint i = 0; i < 0x7f80u; ++i) {
        uint u = i << 16;
        for (uint edge : {0u, 0x7fffu, 0x8000u, 0x8001u}) {
            REQUIRE(dsv_bf16(u+edge) == bits(bf16(fp(u+edge))));
        }
        for (bool mx : {false,true}) {
            uint scale_id = scale_code(fp(u), mx);
            REQUIRE(dsv_scale(u, mx) == scale_id);
            for (uint s : {scale_id, 1u, mx ? 127u : 56u, mx ? 253u : 126u}) {
                uint ref = nearest<e2m1,7>(fp(u)/scale(s, mx));
                REQUIRE(dsv_id(u, s, mx) == ref);
                REQUIRE(dsv_id(u|0x80000000u, s, mx) == (ref|8u));
            }
        }
    }
    for (bool mx : {false,true}) {
        for (uint s = 0; s <= 255; ++s) {
            for (uint id = 0; id < 16; ++id) {
                uint actual = dsv_value(id, s, mx);
                if (s == 0 || s > (mx ? 254u : 126u)) REQUIRE(!std::isfinite(fp(actual)));
                else REQUIRE(actual == bits(bf16(e2m1(id)*scale(s, mx))));
            }
        }
    }
}

// Buffer order and strides match the push block. All counts below are in 32-bit words.
struct params {
    uint width, rows, heads, tokens, in_k, in_q, out_k, out_q, picks, step_k, step_score;
};
static_assert(sizeof(params) == 44);
constexpr uint capacity = 17*1024;
constexpr uint guard = 0x7f800123u, neg_inf = 0xff800000u;
enum op { PACK, SCORE, GATHER, TOPK };
struct buffers { words src, cache, aux, dst; };
struct example {
    params p;
    buffers b;
    words expected;
    uint mask_words, pick_start, first_pick;
    example(uint width, uint pad) :
        p{width,13,32,2,width+128+pad,128+pad,width/64*9+17+pad,17+pad,4,width+pad,13+pad},
        mask_words(p.rows*p.tokens), pick_start(mask_words + p.heads*p.tokens),
        first_pick(1+p.tokens*p.step_score) {
        b.src.resize(p.rows*p.in_k+p.tokens*p.heads*p.in_q,guard);
        b.cache.resize(p.rows*p.out_k+p.tokens*p.heads*p.out_q,guard);
        b.aux.resize(pick_start+p.picks*p.tokens,~0u);
        b.dst.resize(first_pick+p.tokens*p.picks*p.step_k,guard);
        REQUIRE(std::max({b.src.size(), b.cache.size(), b.aux.size(), b.dst.size()}) <= capacity);
        b.dst[0] = 0;
        std::vector<std::vector<float>> values(p.rows+p.tokens*p.heads);
        uint seed = 1214;
        for (uint i = 0; i < values.size(); ++i) {
            const bool q = i >= p.rows;
            const uint w = q ? 0u : width;
            const uint src = q ? p.rows*p.in_k + (i-p.rows)*p.in_q : i*p.in_k;
            const uint out = q ? p.rows*p.out_k + (i-p.rows)*p.out_q : i*p.out_k;
            std::vector<float> x(w+128);
            for (uint j = 0; j < x.size(); ++j) {
                seed = seed*1664525u+1013904223u;
                x[j] = float(int(seed >> 22)-512)/256;
            }
            // Matrix of exact ties, signed zeros, small and saturated scales.
            if (i == 0 || i == p.rows) {
                const float edge[] = {6,-6,0,-0.0f,.25f,-.25f,.75f,-.75f,1.25f,1.75f,2.5f,3.5f,5,-5,1.5f,-3};
                for (uint j = 0; j < x.size(); ++j) x[j] = edge[j%16];
            }
            if (i == 1) {
                for (uint j = 0; j < w; ++j) x[j] = (j%2 ? -1 : 1)*(j<16 ? 9.0f/512 : 2688.0f);
                std::fill_n(x.data()+w,32,0.0f);
                x[w+1] = -0.0f;
                x[w+2] = 6*0x1p-126f;
                x[w+3] = 0x1p-127f;
            }
            if (i == 2) {
                for (uint j = 0; j < w; ++j) x[j] = fp((0x3f808000u+j%3)-1);
                x[19] = -1.e8f;
            }
            if (i == 3) std::fill(x.begin(),x.end(),-0.0f);
            for (uint j = 0; j < x.size(); ++j) b.src[src+j] = bits(x[j]);
            values[i].resize(x.size());
            auto * row = reinterpret_cast<uint8_t *>(b.cache.data()+out);
            REQUIRE(dsv41_cpu::encode(x.data(),w,row));
            REQUIRE(dsv41_cpu::decode(row,w,values[i].data()));
        }
        expected = b.dst;
        for (uint t = 0; t < p.tokens; ++t) {
            const uint visible = t ? p.rows-1 : p.rows-4;
            std::vector<uint> ids(visible);
            std::iota(ids.begin(),ids.end(),0u);
            for (uint i = 0; i < p.rows; ++i) {
                uint & result = expected[1+t*p.step_score+i];
                b.aux[t*p.rows+i] = i < visible ? 0u : neg_inf;
                if (i >= visible) { result = neg_inf; continue; }
                float total = 0;
                for (uint h = 0; h < p.heads; ++h) {
                    const uint head = t*p.heads+h;
                    const float weight = float(int((head*7u)%19u)-9)/64;
                    b.aux[mask_words+head] = bits(weight);
                    float sum = 0;
                    for (uint j = 0; j < 128; ++j) sum += values[i][width+j]*values[p.rows+head][j];
                    total += std::max(sum,0.0f)*weight;
                }
                REQUIRE(std::isfinite(total));
                result = bits(total);
            }
            auto at = [&](uint i){ return fp(expected[1+t*p.step_score+i]); };
            std::stable_sort(ids.begin(),ids.end(),[&](uint a,uint c){ return at(a) > at(c); });
            for (uint j = 0; j < p.picks; ++j) {
                const uint slot = t*p.picks+j;
                b.aux[pick_start+slot] = ids[j];
                for (uint k = 0; k < width; ++k)
                    expected[first_pick+slot*p.step_k+k] = bits(values[ids[j]][k]);
            }
        }
        REQUIRE(p.picks < p.rows);
    }
};

// Map existing standalone compiler invocations before selecting a runner.
#if defined(S1_KV_GGML_RADV)
#if defined(DSV41_KV_TEST_GRAPH_RADV) && (DSV41_KV_TEST_GRAPH_RADV + 0) != (S1_KV_GGML_RADV + 0)
#error "Conflicting definitions for DSV41_KV_TEST_GRAPH_RADV"
#elif !defined(DSV41_KV_TEST_GRAPH_RADV)
#define DSV41_KV_TEST_GRAPH_RADV S1_KV_GGML_RADV
#endif
#endif
#if defined(S1_KV_GGML)
#if defined(DSV41_KV_TEST_GRAPH) && (DSV41_KV_TEST_GRAPH + 0) != (S1_KV_GGML + 0)
#error "Conflicting definitions for DSV41_KV_TEST_GRAPH"
#elif !defined(DSV41_KV_TEST_GRAPH)
#define DSV41_KV_TEST_GRAPH S1_KV_GGML
#endif
#endif
#if defined(S1_DSV41_KV_RADV)
#if defined(DSV41_KV_TEST_RADV) && (DSV41_KV_TEST_RADV + 0) != (S1_DSV41_KV_RADV + 0)
#error "Conflicting definitions for DSV41_KV_TEST_RADV"
#elif !defined(DSV41_KV_TEST_RADV)
#define DSV41_KV_TEST_RADV S1_DSV41_KV_RADV
#endif
#endif
#if defined(S1_LVP)
#if defined(DSV41_KV_TEST_LAVAPIPE) && (DSV41_KV_TEST_LAVAPIPE + 0) != (S1_LVP + 0)
#error "Conflicting definitions for DSV41_KV_TEST_LAVAPIPE"
#elif !defined(DSV41_KV_TEST_LAVAPIPE)
#define DSV41_KV_TEST_LAVAPIPE S1_LVP
#endif
#endif

#if defined(DSV41_KV_TEST_GRAPH) && defined(DSV41_KV_TEST_LAVAPIPE)
#error "Choose one standalone or GGML graph runner"
#endif
#if defined(DSV41_KV_TEST_RADV) && (DSV41_KV_TEST_RADV != 1 || defined(DSV41_KV_TEST_GRAPH) || defined(DSV41_KV_TEST_LAVAPIPE))
#error "The physical diagnostic requires its own build"
#endif
#if defined(DSV41_KV_TEST_GRAPH_RADV) && (DSV41_KV_TEST_GRAPH_RADV != 1 || !defined(DSV41_KV_TEST_GRAPH) || defined(DSV41_KV_TEST_LAVAPIPE))
#error "The RADV graph diagnostic requires its own GGML runner"
#endif
// Keep existing refusal diagnostics stable for the software builds.
#line 152
#if defined(DSV41_KV_TEST_GRAPH)
#include "dsv41-kv-ggml.h"
#elif defined(DSV41_KV_TEST_LAVAPIPE) || defined(DSV41_KV_TEST_RADV)
#include "dsv41-kv-lvp.h"
#endif

#if defined(DSV41_KV_TEST_LAVAPIPE) || defined(DSV41_KV_TEST_GRAPH) || defined(DSV41_KV_TEST_RADV)

static void check_case(runner & vk, const example & e) {
    const auto & p = e.p;
    buffers b = e.b;
    auto packed = b.cache;
    std::fill(b.cache.begin(),b.cache.end(),guard);
    vk.submit(PACK,p,b);
    REQUIRE(!b.dst[0] && b.cache == packed && b.dst == e.b.dst);
    // Invalid last row is invisible to each query. Corrupt *all* unselected
    // main keys too, so no dense reconstruction can pass by accident.
    std::fill_n(b.cache.begin()+(p.rows-1)*p.out_k, p.width/64*9+17,0u);
    for (uint i = 0; i < p.rows; ++i) {
        if (std::find(b.aux.begin()+e.pick_start,b.aux.end(),i)==b.aux.end()) b.cache[i*p.out_k] = 0;
    }
    vk.submit(SCORE,p,b);
    REQUIRE(!b.dst[0] && std::equal(b.dst.begin(),b.dst.begin()+e.first_pick,e.expected.begin()));
    REQUIRE(std::equal(b.dst.begin()+e.first_pick,b.dst.end(),e.b.dst.begin()+e.first_pick));
    std::fill(b.aux.begin()+e.pick_start,b.aux.end(),guard);
    vk.submit(TOPK,p,b);
    REQUIRE(b.aux == e.b.aux && !b.dst[0]);
    vk.submit(GATHER,p,b);
    REQUIRE(b.dst == e.expected);

    // Independent tie and short-list case. Scores include two equal negatives.
    b = e.b;
    b.dst=e.expected;
    std::fill(b.aux.begin()+e.pick_start,b.aux.end(),guard);
    for (uint i=0; i<p.rows; ++i) {
        b.aux[i]=i<3 ? 0u : neg_inf;
        b.dst[1+i]=i<3 ? bits(i==1 ? +0.5f : -0.5f) : neg_inf;
    }
    vk.submit(TOPK,p,b);
    const uint tie[]={1,0,2,~0u};
    REQUIRE(!b.dst[0] && std::equal(tie,tie+4,b.aux.begin()+e.pick_start));
    // Include a duplicated key, signed zeros and an explicit sentinel.
    b.aux[e.pick_start+2]=1;
    auto reference=b.dst;
    std::fill(b.dst.begin()+e.first_pick,b.dst.end(),guard);
    for (uint i=0; i<4; ++i) {
        const auto id=b.aux[e.pick_start+i];
        float restored[640]{};
        if (id!=~0u) REQUIRE(dsv41_cpu::decode(
            reinterpret_cast<const uint8_t *>(b.cache.data()+id*p.out_k),p.width,restored));
        std::memcpy(reference.data()+e.first_pick+i*p.step_k,restored,p.width*sizeof(float));
    }
    vk.submit(GATHER,p,b);
    REQUIRE(b.dst==reference);

    // Independent corruptions. The status invalidates the entire dispatch.
    // Previously validated rows and all guard/stride words must remain untouched.
    auto reject = [&](op which, uint flags, auto change) {
        params x=p;
        buffers bad=e.b;
        if (which == SCORE) std::copy_n(e.expected.begin(),e.first_pick,bad.dst.begin());
        if (which == GATHER || which == TOPK) bad.dst = e.expected;
        change(x,bad);
        auto before=bad;
        vk.submit(which,x,bad);
        before.dst[0]=flags;
        REQUIRE(bad.cache==before.cache && bad.aux==before.aux && bad.dst==before.dst);
    };
    reject(PACK,1,[](params & x,buffers &){ x.width=256; });
    reject(PACK,1,[](params & x,buffers &){ x.out_k=x.width/64*9+16; });
    reject(PACK,1,[](params &,buffers & y){ y.src.pop_back(); });
    reject(SCORE,1,[](params &,buffers & y){ y.aux.pop_back(); });
    reject(GATHER,1,[](params &,buffers & y){ y.dst.pop_back(); });
    for (uint value : {0x7fc00000u,0x7f800000u,0x7f7fffffu}) {
        reject(PACK,2,[&](params & x,buffers & y){
            y.src[x.in_k+4]=value;
            std::fill_n(y.cache.begin()+x.out_k,x.out_k,guard);
        });
    }
    reject(PACK,2,[](params & x,buffers & y){
        y.src[x.rows*x.in_k+1]=0xff800000u;
        std::fill_n(y.cache.begin()+x.rows*x.out_k,x.out_q,guard);
    });
    reject(SCORE,4,[](params & x,buffers & y){ y.cache[x.width/64*9] &= 0xffffff00u; });
    reject(SCORE,4,[](params & x,buffers & y){ y.cache[x.rows*x.out_k] |= 255u; });
    reject(SCORE,4,[](params & x,buffers & y){
        // E8M0 exponent 254 and magnitude six overflow when reconstructed.
        // Clear only the first 16 payload bytes to isolate SCALE_BAD from MATH_BAD.
        auto * block = reinterpret_cast<uint8_t *>(y.cache.data()+x.rows*x.out_k);
        std::fill_n(block+1,16,0u);
        block[0]=254;
        block[1]=7;
    });
    reject(SCORE,8,[](params &,buffers & y){ y.aux[0]=0x3f800000u; });
    reject(SCORE,32,[&](params &,buffers & y){ y.aux[e.mask_words]=0x7fc00000u; });
    reject(TOPK,32,[](params &,buffers & y){ y.dst[1]=0x7fc00000u; });
    reject(TOPK,8,[](params & x,buffers & y){ y.dst[x.rows]=0u; });
    reject(GATHER,4,[&](params & x,buffers & y){ y.cache[y.aux[e.pick_start]*x.out_k]=0; });
    reject(GATHER,16,[&](params & x,buffers & y){ y.aux[e.pick_start]=x.rows; });
    reject(GATHER,8,[&](params & x,buffers & y){ y.aux[e.pick_start]=x.rows-1; });
}
#endif

int main(int argc, char ** argv) {
    const uint one = 1u;
    REQUIRE(argc == 2 && bits(1.0f) == 0x3f800000u && *reinterpret_cast<const unsigned char *>(&one)==1);
    verify_math();
#if defined(DSV41_KV_TEST_GRAPH_RADV)
    REQUIRE(!std::strcmp(argv[1],"--ggml-radv"));
    runner vk;
#elif defined(DSV41_KV_TEST_GRAPH)
#line 260
    REQUIRE(!std::strcmp(argv[1],"--ggml-lavapipe"));
    runner vk;
#elif defined(DSV41_KV_TEST_RADV)
#line 263
    REQUIRE(!std::strcmp(argv[1],"--physical"));
    runner vk;
#elif defined(DSV41_KV_TEST_LAVAPIPE)
#line 263
    REQUIRE(!std::strcmp(argv[1],"--lavapipe"));
    runner vk;
#else
#line 266
    REQUIRE(!std::strcmp(argv[1],"--cpu"));
#endif
    for (uint w : {64u,512u}) for (uint pad : {0u,3u}) {
        example e(w,pad);
#if defined(DSV41_KV_TEST_LAVAPIPE) || defined(DSV41_KV_TEST_GRAPH) || defined(DSV41_KV_TEST_RADV)
        check_case(vk,e);
#endif
#ifdef DSV41_KV_TEST_GRAPH
        vk.integrated(e);
#endif
        std::printf("width=%u pad=%u keys=%u queries=%u scores=%u selected=%u cache=%zu result=%zu\n",
                    w,pad,e.p.rows,e.p.tokens*e.p.heads,e.mask_words,e.p.tokens*e.p.picks,
                    e.b.cache.size()*4,e.b.dst.size()*4);
    }
#if defined(DSV41_KV_TEST_LAVAPIPE) || defined(DSV41_KV_TEST_GRAPH) || defined(DSV41_KV_TEST_RADV)
    vk.finish();
#endif
    std::puts("verified");
}
