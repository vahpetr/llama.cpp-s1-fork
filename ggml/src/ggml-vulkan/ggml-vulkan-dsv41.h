#pragma once

// [TAG_DSV41_KV_GGML] Private graph fixture. No installed backend API.
#include "ggml-vulkan.h"

#include <cstdint>

namespace dsv41_vk {
enum stage : uint16_t { pack, score, gather, rank64, chain };
constexpr uint32_t margin = 64; // words, at least 256 bytes between descriptors
constexpr uint32_t max_words = 17*1024;

struct push {
    uint32_t width, rows, heads, tokens, in_k, in_q, out_k, out_q, picks, step_k, step_score;
};
static_assert(sizeof(push) == 44, "dsv41-kv.comp ABI");

struct probe {
    uint16_t width, rows, heads, tokens, in_k, in_q, out_k, out_q, picks, step_k, step_score;
    uint16_t mode, input, cache, aux, result;

    push params() const {
        return {width, rows, heads, tokens, in_k, in_q, out_k, out_q, picks, step_k, step_score};
    }

    static uint32_t next(uint32_t n) { return (n + 2*margin-1) / margin * margin; }
    uint32_t input_words()  const { return input + 2*margin; }
    uint32_t cache_begin()  const { return margin; }
    uint32_t aux_begin()    const { return next(cache_begin() + cache); }
    uint32_t result_begin() const { return next(aux_begin() + aux); }
    uint32_t work_words()   const { return result_begin() + result + margin; }

    bool valid() const {
        if (mode > chain || !rows || rows > 64 || !heads || heads > 64 || !tokens || tokens > 64 ||
            !picks || picks > rows || !input || !cache || !aux || !result ||
            input > max_words || cache > max_words || aux > max_words || result > max_words) {
            return false;
        }
        // Single stages include malformed shape and short-range tests of the shader's own guards.
        if (mode != chain) {
            return true;
        }
        return (width == 64 || width == 512) &&
               in_k >= width+128 && in_k <= 1024 && in_q >= 128 && in_q <= 256 &&
               out_k >= width/64*9+17 && out_k <= 128 && out_q >= 17 && out_q <= 32 &&
               step_k >= width && step_k <= 1024 && step_score >= rows && step_score <= rows+64 &&
               input == rows*in_k + tokens*heads*in_q && cache == rows*out_k + tokens*heads*out_q &&
               aux == tokens*(rows+heads+picks) && result == 1+tokens*(step_score+picks*step_k);
    }
};
static_assert(sizeof(probe) == 32 && GGML_INTERNAL_OP_PARAMS*4 + sizeof(probe) <= GGML_MAX_OP_PARAMS,
              "GGML custom op parameters");

// The caller owns cpu_refused until graph completion. Any invocation of the CPU callback invalidates the run.
GGML_BACKEND_API ggml_tensor * make_probe(ggml_context * ctx, ggml_tensor * work, ggml_tensor * input,
                                         const probe & p, uint32_t * cpu_refused);
} // namespace dsv41_vk
