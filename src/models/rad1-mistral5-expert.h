#pragma once

// [TAG_RAD1_EXPERT] One selected Mistral 5 Nano expert. The caller owns
// the four validated plane tensors, finite F32 latent rows and the graph.
// The caller provides the shortcut and latent input. Latent RMSNorm follows the sum.
// No CPU callbacks or device-specific storage.
#include "ggml.h"
#include <array>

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
    const bool routed = up && up->op == GGML_OP_RAD1_MX4_MUL_MAT_ID && up->ne[2] == 10 && up->ne[3] == 1;
    if (!ctx || !up || up->type != GGML_TYPE_F32 || !(routed || ggml_is_matrix(up)) || !ggml_is_contiguous(up) ||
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

// [TAG_RAD1_M5_GATHER] The caller selects the same ten experts in the
// same router slot order for this batch. The weights can vary by row.
struct selected_expert {
    int id;
    mx4_planes gate_up;
    mx4_planes down;
};

struct selected_graph {
    std::array<expert_graph, 10> slots;
    ggml_tensor * sum;
};

inline selected_graph build_selected(ggml_context * ctx, const std::array<selected_expert, 10> & selected,
                                     ggml_tensor * latent, ggml_tensor * weights) {
    if (!ctx || !latent || !weights || weights->type != GGML_TYPE_F32 || !ggml_is_matrix(weights) ||
        !ggml_is_contiguous(weights) || weights->ne[0] != 10 || weights->ne[1] != latent->ne[1]) {
        return {};
    }
    bool seen[512] = {};
    for (const auto & e : selected) {
        if (e.id < 0 || e.id >= 512 || seen[e.id]) {
            return {};
        }
        seen[e.id] = true;
    }
    selected_graph graph{};
    ggml_tensor * rows[10];
    for (int j = 0; j < 10; ++j) {
        const auto & e = selected[j];
        graph.slots[j] = build_expert(ctx, e.gate_up, e.down, latent);
        rows[j] = graph.slots[j].down;
        if (!rows[j]) {
            return {};
        }
    }
    graph.sum = ggml_rad1_m5_gather(ctx, weights, rows, 10);
    return graph.sum ? graph : selected_graph{};
}

// [TAG_RAD1_M5_ROUTE] A per-token top-ten route and two indexed MXFP4
// projections. Both banks use the same logical-ID -> plane mapping. The
// scheduler sees all dependencies, including the two final gather nodes.
struct routed_graph {
    ggml_tensor * route;
    ggml_tensor * weights;
    ggml_tensor * ids;
    ggml_tensor * up;
    ggml_tensor * activated;
    ggml_tensor * down;
    ggml_tensor * sum;
};

inline routed_graph build_routed(ggml_context * ctx, ggml_tensor * shortcut, ggml_tensor * gate,
                                 ggml_tensor * correction, ggml_tensor * latent, mx4_planes gate_up,
                                 mx4_planes down, ggml_tensor * mapping) {
    if (!shortcut || !latent || latent->ne[0] != 768 || latent->ne[1] != shortcut->ne[1] ||
        !gate_up.codes || !down.codes || gate_up.codes->ne[2] != down.codes->ne[2]) {
        return {};
    }
    routed_graph g{};
    g.route = ggml_rad1_m5_route(ctx, shortcut, gate, correction);
    if (!g.route) {
        return {};
    }
    const int64_t batch = shortcut->ne[1];
    g.weights = ggml_view_2d(ctx, g.route, 10, batch, 10*sizeof(float), 0);
    g.ids = ggml_view_2d(ctx, g.route, 10, batch, 10*sizeof(float), batch*10*sizeof(float));
    g.up = ggml_rad1_mx4_mul_mat_id(ctx, gate_up.codes, gate_up.scales, latent, g.ids, mapping);
    g.activated = routed_activation(ctx, g.up);
    g.down = ggml_rad1_mx4_mul_mat_id(ctx, down.codes, down.scales, g.activated, g.ids, mapping);
    if (!g.down) {
        return {};
    }
    ggml_tensor * rows[10];
    for (int j = 0; j < 10; ++j) {
        rows[j] = ggml_view_2d(ctx, g.down, 768, batch, 768*sizeof(float), j*batch*768*sizeof(float));
    }
    g.sum = ggml_rad1_m5_gather(ctx, g.weights, rows, 10);
    return g.sum ? g : routed_graph{};
}

} // namespace llm_rad1_mistral5
