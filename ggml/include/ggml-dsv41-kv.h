#pragma once

// Internal ABI negotiated with the Vulkan backend. One decoder stream,
// 512 post-RoPE K coordinates and 128 index coordinates per compressed row.
#include "ggml.h"
#include <cstdint>

namespace ggml_dsv41 {
constexpr const char * callback = "ggml_backend_vk_dsv41_kv_v1";
constexpr int packed_words = 89;
constexpr int restored_width = 640;
enum stage : int32_t { store = 1, query, score, gather, counters };

struct graph {
    ggml_custom_op_t op = nullptr;
    ggml_tensor * status = nullptr;
    uint32_t refused = 0;

    static ggml_tensor * tag(ggml_tensor * t, stage id) {
        t->op_params[GGML_INTERNAL_OP_PARAMS] = id;
        return t;
    }

    ggml_tensor * write(ggml_context * ctx, ggml_tensor * k, ggml_tensor * rows, ggml_tensor * ids) {
        // get_k() can be a short view. The dummy write is always to the
        // final physical cell, outside that view on a short prefix.
        auto * full = k->view_src;
        GGML_ASSERT(full && !k->view_offs && full->ne[0] == k->ne[0] && full->ne[2] == 1 && full->ne[3] == 1);
        ggml_tensor * args[] = {rows, ids, status};
        return tag(ggml_custom_inplace(ctx, full, args, 3, op, 1, &refused), store);
    }

    ggml_tensor * round_query(ggml_context * ctx, ggml_tensor * iq) {
        ggml_tensor * args[] = {iq, status};
        return tag(ggml_custom_4d(ctx, GGML_TYPE_F32, 128, iq->ne[1], iq->ne[2], 1,
                    args, 2, op, 1, &refused), query);
    }

    ggml_tensor * index(ggml_context * ctx, ggml_tensor * iq, ggml_tensor * k,
                         ggml_tensor * weights, ggml_tensor * mask) {
        ggml_tensor * args[] = {iq, k, weights, mask, status};
        return tag(ggml_custom_4d(ctx, GGML_TYPE_F32, k->ne[2], iq->ne[2], 1, 1,
                    args, 5, op, 1, &refused), score);
    }

    ggml_tensor * selected(ggml_context * ctx, ggml_tensor * k, ggml_tensor * ids, ggml_tensor * mask) {
        ggml_tensor * args[] = {k, ids, mask, status};
        return tag(ggml_custom_4d(ctx, GGML_TYPE_F32, 512, 1, ids->ne[0], ids->ne[1],
                    args, 4, op, 1, &refused), gather);
    }
};
} // namespace ggml_dsv41
