#pragma once

// [TAG_RAD1_EXPERT] One selected Mistral 5 Nano expert. The caller owns
// the four validated plane tensors, finite F32 latent rows and the graph.
// Routing, the weighted reduction across experts and latent RMSNorm are
// outside this subgraph. No CPU callbacks or device-specific storage.
#include "ggml.h"

namespace llm_rad1_mistral5 {

struct mx4_planes {
    ggml_tensor * codes;
    ggml_tensor * scales;
};

struct expert_graph {
    ggml_tensor * up;
    ggml_tensor * activated;
    ggml_tensor * down;
};

// The routed activation rounds twice. Keep both boundaries visible even
// when a backend fuses scale/tanh/scale or the rectifier and square.
inline ggml_tensor * routed_activation(ggml_context * ctx, ggml_tensor * up) {
    if (!ctx || !up || up->type != GGML_TYPE_F32 || !ggml_is_matrix(up) || !ggml_is_contiguous(up) ||
        up->ne[0] != 4096 || up->ne[1] < 1 || up->ne[1] > 16) {
        return nullptr;
    }
    const auto bf = [ctx](ggml_tensor * v) {
        return ggml_cast(ctx, ggml_cast(ctx, v, GGML_TYPE_BF16), GGML_TYPE_F32);
    };
    auto * clamped = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, up, 1.0f/16)), 16.0f);
    return bf(ggml_sqr(ctx, ggml_relu(ctx, bf(clamped))));
}

inline expert_graph build_expert(ggml_context * ctx, mx4_planes gate_up, mx4_planes down, ggml_tensor * latent) {
    if (!latent || latent->ne[0] != 768) {
        return {};
    }
    auto * up = ggml_rad1_mx4_mul_mat(ctx, gate_up.codes, gate_up.scales, latent);
    if (!up) {
        return {};
    }
    auto * activated = routed_activation(ctx, up);
    auto * result = ggml_rad1_mx4_mul_mat(ctx, down.codes, down.scales, activated);
    return result ? expert_graph{up, activated, result} : expert_graph{};
}

} // namespace llm_rad1_mistral5
