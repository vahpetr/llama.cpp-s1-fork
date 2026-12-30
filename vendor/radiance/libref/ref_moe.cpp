/* ref_moe.cpp -- routing, the scatter/gather pair, the grouped GEMM, and the exact row top-k.
 *
 * ============================== What sorted_tok carries ==============================
 *
 * The flattened (token, slot) index, token * top_k + slot, grouped by expert; not the bare token
 * id, with which moe_gather could not find which of a token's routing weights applies to a row.
 * This is vLLM's `sorted_token_ids` convention.
 *
 * A slot whose expert id is outside [0, n_expert) is dropped: not counted, and the tail of
 * sorted_tok from expert_offset[n_expert] to M*top_k is filled with -1. A negative id marks a
 * padded batch row.
 *
 * The resulting histogram is what rad_route_report hands the heat engine; it is read back
 * asynchronously and consumed on the next step, without blocking the compute stream (spec §5.5).
 */
#include "ref_common.h"
#include "ref_gemm.h"
#include "ref_ops.h"
#include "rad_host_planes.h"
#include <cstring>

#include <algorithm>
#include <vector>

using namespace ref;
using namespace rad_host_planes;

/* ------------------------------------------------------------------ router_topk */
/* Softmax over all n_expert logits, then the top_k by probability, then (with `norm`) renormalise
 * the kept weights to sum to one. Softmax-then-select is the order Mixtral, Qwen3 and every
 * model in scope use; selecting first would be a different router. */
int ref_router_topk(const RadArgs* a, RadStream) {
    if (!have(a, 3)) return RAD_E_INVAL;
    const RadTensor *lg = &a->t[0], *ids = &a->t[1], *w = &a->t[2];
    const int64_t n_expert = p_int(a, "n_expert", lg->rank >= 2 ? lg->shape[lg->rank - 1] : 0);
    const int64_t top_k    = p_int(a, "top_k", 1);
    const int     norm     = (int)p_int(a, "norm", 0);
    if (n_expert <= 0 || top_k <= 0 || top_k > n_expert) return RAD_E_SHAPE;
    const int64_t M = numel(lg) / n_expert;
    if (M <= 0 || numel(ids) < M * top_k || numel(w) < M * top_k) return RAD_E_SHAPE;

    REF_PAR_FOR(M * n_expert * (top_k + 2))
    for (int64_t m = 0; m < M; ++m) {
        const int64_t lb = rowoff(lg, m, n_expert), ls = laststride(lg);
        float mx = -INFINITY;
        for (int64_t e = 0; e < n_expert; ++e) {
            const float v = ldt(lg, lb + e * ls);
            if (std::isnan(v) || v > mx) mx = v;
        }
        auto wt = [mx](float x) -> float {
            if (std::isnan(mx)) return mx;
            if (x == -INFINITY) return 0.0f;
            if (std::isinf(mx)) return x == mx ? 1.0f : 0.0f;
            return ref_exp(x - mx);
        };
        float sum = 0.0f;
        for (int64_t e = 0; e < n_expert; ++e) sum += wt(ldt(lg, lb + e * ls));
        const float inv = sum == 0.0f ? 0.0f : 1.0f / sum;

        /* Select on the logits: softmax is monotone, so the order is the same and the comparison
         * avoids an exp. */
        float pv = INFINITY;
        int64_t pi = -1, kept = 0;
        float wsum = 0.0f;
        for (int64_t r = 0; r < top_k; ++r) {
            if (!topk_next(lg, lb, ls, n_expert, &pv, &pi)) break;
            const float p = wt(pv) * inv;
            st_int(ids->dtype, ids->data, rowoff(ids, m, top_k) + r * laststride(ids), pi);
            stt(w, rowoff(w, m, top_k) + r * laststride(w), p);
            wsum += p;
            ++kept;
        }
        for (int64_t r = kept; r < top_k; ++r) {
            st_int(ids->dtype, ids->data, rowoff(ids, m, top_k) + r * laststride(ids), -1);
            stt(w, rowoff(w, m, top_k) + r * laststride(w), 0.0f);
        }
        if (norm && wsum != 0.0f) {
            const float n2 = 1.0f / wsum;
            for (int64_t r = 0; r < kept; ++r) {
                const int64_t off = rowoff(w, m, top_k) + r * laststride(w);
                stt(w, off, ldt(w, off) * n2);
            }
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ moe_scatter */
/* `protect`: local experts the sort places last, in the order listed, the rest closed up; the
 * layout a layer serving a few experts with a second grouped GEMM needs (libr4d's sort_place).
 * Returns false unless the list is strictly ascending within [0, n). */
static bool sort_places(const char* s, int64_t n, std::vector<int64_t>* place) {
    std::vector<int64_t> prot;
    for (const char* c = s ? s : ""; *c;) {
        char* end = nullptr;
        const long long v = std::strtoll(c, &end, 10);
        if (end == c || v < 0 || v >= n || (!prot.empty() && v <= prot.back())) return false;
        prot.push_back(v);
        c = end;
        if (*c == ',') ++c;
        else if (*c) return false;
    }
    place->assign((size_t)n, 0);
    int64_t next = 0;
    for (int64_t e = 0; e < n; ++e)
        if (!std::binary_search(prot.begin(), prot.end(), e)) (*place)[(size_t)e] = next++;
    for (size_t j = 0; j < prot.size(); ++j) (*place)[(size_t)prot[j]] = next++;
    return true;
}

/* A stable counting sort of the (token, slot) pairs by expert id. Serial: a parallel stable version
 * would need per-thread histograms and a prefix pass, more code than the work it saves. */
int ref_moe_scatter(const RadArgs* a, RadStream) {
    if (!have(a, 4)) return RAD_E_INVAL;
    const RadTensor *ids = &a->t[0], *sorted = &a->t[1], *off = &a->t[2], *cnt = &a->t[3];
    const int64_t n_expert = p_int(a, "n_expert", 0);
    const int64_t top_k    = p_int(a, "top_k", 1);
    /* This rank's first expert, subtracted from every routed id so the sort runs over local
     * indices, as the weight table, offsets and downstream GEMM expect. */
    const int64_t base     = p_int(a, "expert_base", 0);
    if (n_expert <= 0 || top_k <= 0 || base < 0) return RAD_E_SHAPE;
    const int64_t M = numel(ids) / top_k;
    const int64_t T = M * top_k;
    if (M <= 0 || numel(sorted) < T) return RAD_E_SHAPE;
    if (numel(off) < n_expert + 1 || numel(cnt) < n_expert) return RAD_E_SHAPE;
    std::vector<int64_t> place;
    if (!sort_places(p_str(a, "protect", nullptr), n_expert, &place)) return RAD_E_SHAPE;
    /* A slot's place in the sort, or -1 for an expert outside this call's slice. */
    auto at = [&](int64_t i) -> int64_t {
        const int64_t e = ld_int(ids->dtype, ids->data, offlin(ids, i)) - base;
        return (e < 0 || e >= n_expert) ? -1 : place[(size_t)e];
    };

    for (int64_t e = 0; e < n_expert; ++e) st_int(cnt->dtype, cnt->data, offlin(cnt, e), 0);
    for (int64_t i = 0; i < T; ++i) {
        const int64_t e = at(i);
        if (e < 0) continue;
        const int64_t o = offlin(cnt, e);
        st_int(cnt->dtype, cnt->data, o, ld_int(cnt->dtype, cnt->data, o) + 1);
    }
    int64_t run = 0;
    for (int64_t e = 0; e < n_expert; ++e) {
        st_int(off->dtype, off->data, offlin(off, e), run);
        run += ld_int(cnt->dtype, cnt->data, offlin(cnt, e));
    }
    st_int(off->dtype, off->data, offlin(off, n_expert), run);

    /* Each slot goes to its expert's cursor, in ascending slot order. The cursors are a copy, so
     * the offsets (an output) are never mutated. */
    for (int64_t i = run; i < T; ++i) st_int(sorted->dtype, sorted->data, offlin(sorted, i), -1);
    std::vector<int64_t> cur((size_t)n_expert);
    for (int64_t e = 0; e < n_expert; ++e)
        cur[(size_t)e] = ld_int(off->dtype, off->data, offlin(off, e));
    for (int64_t i = 0; i < T; ++i) {
        const int64_t e = at(i);
        if (e >= 0) st_int(sorted->dtype, sorted->data, offlin(sorted, cur[(size_t)e]++), i);
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ router_topk_scatter */
/* The pair as one op, and the reference is the pair: the fused device kernel must be
 * byte-identical to these two launches, in order, over the operands the fused op carries. The
 * selection runs over the whole router's `n_expert` logits; the sort runs over this rank's slice,
 * the fused op's `n_local` standing where `moe_scatter`'s `n_expert` names the slice it owns. */
int ref_router_topk_scatter(const RadArgs* a, RadStream s) {
    if (!have(a, 6)) return RAD_E_INVAL;
    const int64_t ne = p_int(a, "n_expert", 0);
    const int64_t nl = p_int(a, "n_local", ne);
    const int64_t k  = p_int(a, "top_k", 1);
    if (ne <= 0 || k <= 0 || k > ne || nl <= 0 || nl > ne) return RAD_E_SHAPE;

    const RadParam rp[] = { RAD_INT("n_expert", ne), RAD_INT("top_k", k),
                            RAD_INT("norm", p_int(a, "norm", 0)),
                            RAD_STR("dtype", p_str(a, "dtype", "bf16")) };
    const RadArgs ra{ a->t, 3, rp, 4, nullptr, 0, nullptr, a->rank, a->world_size };
    const int rc = ref_router_topk(&ra, s);
    if (rc != RAD_OK) return rc;

    /* The fused op's operands with `expert_w` removed -- the sort's input is the selection's
     * output, named once, and `moe_scatter` takes it in operand slot 0. RadArgs reads a
     * contiguous tensor array, so the four descriptors are laid out here, by value. */
    const RadTensor t2[] = { a->t[1], a->t[3], a->t[4], a->t[5] };
    const RadParam sp[]   = { RAD_INT("n_expert", nl), RAD_INT("top_k", k),
                              RAD_INT("expert_base", p_int(a, "expert_base", 0)),
                              RAD_STR("protect", p_str(a, "protect", nullptr)) };
    const RadArgs sa{ t2, 4, sp, 4, nullptr, 0, nullptr, a->rank, a->world_size };
    return ref_moe_scatter(&sa, s);
}

/* ------------------------------------------------------------------ router_gemm_topk_scatter */
/* The router GEMM in front of the pair, and with `gate_b`/`gate` present the shared expert's
 * one-column gate over the same input. The reference is the launches it stands in for, and the
 * fused kernel must be byte-identical to them: the router's `gemm_nt`, the gate's `gemm_nt` at
 * N = 1, then `router_topk_scatter` over the logits. `gate_b` and `gate` come together or not at
 * all, and the operand count says which. */
int ref_router_gemm_topk_scatter(const RadArgs* a, RadStream s) {
    /* NOT `have`: the required operands are not a prefix -- `gate_b` sits between the router's
     * weight and the outputs, and it and `gate` are null slots in the gate-absent form. The nine
     * required slots are checked by name; the pair is checked to come together or not at all. */
    if (!a || !a->t || a->n_t < 9) return RAD_E_INVAL;
    const bool gate_b = a->n_t > 2 && a->t[2].data != nullptr;
    const bool gate   = a->n_t > 9 && a->t[9].data != nullptr;
    if (gate_b != gate) return RAD_E_INVAL;
    for (int i : {0, 1, 3, 4, 5, 6, 7, 8})
        if (!a->t[i].data) return RAD_E_INVAL;
    const int64_t ne = p_int(a, "n_expert", 0);
    const int64_t nl = p_int(a, "n_local", ne);
    const int64_t k  = p_int(a, "top_k", 1);
    const int64_t K  = p_int(a, "K", 0);
    if (ne <= 0 || k <= 0 || k > ne || nl <= 0 || nl > ne || K <= 0) return RAD_E_SHAPE;
    const char* dt = p_str(a, "dtype", "bf16");

    /* The router: a [M, K] x b [n_expert, K]^T -> logits. gemm_nt takes a, b, y contiguously. */
    const RadTensor g3[] = { a->t[0], a->t[1], a->t[3] };
    const RadParam  gp[] = { RAD_INT("N", ne), RAD_INT("K", K), RAD_STR("dtype", dt) };
    const RadArgs   ga{ g3, 3, gp, 3, nullptr, 0, nullptr, a->rank, a->world_size };
    const int gc = ref_gemm_nt(&ga, s);
    if (gc != RAD_OK) return gc;

    /* The shared expert's gate: the same arithmetic at N = 1, beside the router, over the same
     * `a`. The pair was checked to come together. */
    if (gate) {
        const RadTensor p3[] = { a->t[0], a->t[2], a->t[9] };
        const RadParam  pp[] = { RAD_INT("N", 1), RAD_INT("K", K), RAD_STR("dtype", dt) };
        const RadArgs   pa{ p3, 3, pp, 3, nullptr, 0, nullptr, a->rank, a->world_size };
        const int pc = ref_gemm_nt(&pa, s);
        if (pc != RAD_OK) return pc;
    }

    /* The pair over the logits the GEMM just wrote. Every parameter the pair reads is a parameter
     * of this op, under the same name -- the fused lists are unions, so `a`'s list passes
     * through. */
    const RadTensor t6[] = { a->t[3], a->t[4], a->t[5], a->t[6], a->t[7], a->t[8] };
    const RadArgs   fa{ t6, 6, a->p, a->n_p, nullptr, 0, nullptr, a->rank, a->world_size };
    return ref_router_topk_scatter(&fa, s);
}

/* ------------------------------------------------------ router_sigmoid_gemm_topk_scatter */
/* BF16/F32 router GEMM producing F32 logits, followed by sigmoid correction-bias top-k selection,
 * stable counting sort and optional inverse permutation table in one op. */
int ref_router_sigmoid_gemm_topk_scatter(const RadArgs* a, RadStream s) {
    if (!a || !a->t || a->n_t < 9) return RAD_E_INVAL;
    for (int i : {0, 1, 3, 4, 5, 6, 7, 8})
        if (!a->t[i].data) return RAD_E_INVAL;
    const bool has_bias = a->t[2].data != nullptr;
    const bool has_inv  = a->n_t > 9 && a->t[9].data != nullptr;

    const int64_t ne   = p_int(a, "n_expert", 0);
    const int64_t nl   = p_int(a, "n_local", ne);
    const int64_t k    = p_int(a, "top_k", 1);
    const int64_t K    = p_int(a, "K", 0);
    const int64_t norm = p_int(a, "norm", 0);
    const int64_t base = p_int(a, "expert_base", 0);
    const float scale  = p_f32(a, "route_scale", 0.0f);
    if (ne <= 0 || k <= 0 || k > ne || nl <= 0 || nl > ne || K <= 0 || base < 0 ||
        base + nl > ne || !std::isfinite(scale) || scale <= 0.0f)
        return RAD_E_SHAPE;

    const RadTensor &x = a->t[0], &w = a->t[1], &lg = a->t[3], &ids = a->t[4], &ew = a->t[5];
    const RadTensor &sorted = a->t[6], &off = a->t[7], &cnt = a->t[8];
    if (x.rank != 2 || w.rank != 2 || lg.rank != 2 || ids.rank != 2 || ew.rank != 2)
        return RAD_E_SHAPE;
    const int64_t M = x.shape[0];
    if (M <= 0 || x.shape[1] != K || w.shape[0] != ne || w.shape[1] != K ||
        lg.shape[0] != M || lg.shape[1] != ne || ids.shape[0] != M || ids.shape[1] != k ||
        ew.shape[0] != M || ew.shape[1] != k)
        return RAD_E_SHAPE;
    if (has_bias && (a->t[2].rank != 1 || a->t[2].shape[0] != ne)) return RAD_E_SHAPE;
    const int64_t T = M * k;
    if (numel(&sorted) < T || numel(&off) < nl + 1 || numel(&cnt) < nl) return RAD_E_SHAPE;
    if (has_inv && numel(&a->t[9]) < T) return RAD_E_SHAPE;
    if (lg.dtype != RAD_F32 || ew.dtype != RAD_F32 || ids.dtype != RAD_I32 ||
        sorted.dtype != RAD_I32 || off.dtype != RAD_I32 || cnt.dtype != RAD_I32 ||
        (has_bias && a->t[2].dtype != RAD_F32) || (has_inv && a->t[9].dtype != RAD_I32))
        return RAD_E_DTYPE;

#pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < M; ++r)
        for (int64_t col = 0; col < ne; ++col) {
            float sum = 0.0f;
            for (int64_t j = 0; j < K; ++j)
                sum += ldt(&x, r * x.stride[0] + j * x.stride[1]) *
                       ldt(&w, col * w.stride[0] + j * w.stride[1]);
            stt(&lg, r * lg.stride[0] + col * lg.stride[1], sum);
        }

    std::vector<float> zero_bias;
    RadTensor bias_t{};
    if (has_bias) {
        bias_t = a->t[2];
    } else {
        zero_bias.assign((size_t)ne, 0.0f);
        bias_t.data = zero_bias.data();
        bias_t.dtype = RAD_F32;
        bias_t.rank = 1;
        bias_t.shape[0] = ne;
        bias_t.stride[0] = 1;
    }
    const int64_t logit_bias = p_int(a, "logit_bias", 0);
    const RadTensor st[] = { lg, bias_t, ids, ew };
    int rc = RAD_OK;
    if (logit_bias) {
        const RadParam sp[] = { RAD_INT("n_expert", ne), RAD_INT("top_k", k),
                                RAD_INT("norm", norm), RAD_F64("route_scale", (double)scale),
                                RAD_STR("score", "sigmoid_logit"), RAD_STR("dtype", "f32") };
        const RadArgs  sa{ st, 4, sp, 6, nullptr, 0, nullptr, a->rank, a->world_size };
        rc = ref_router_scored_topk(&sa, s);
    } else {
        const RadParam sp[] = { RAD_INT("n_expert", ne), RAD_INT("top_k", k),
                                RAD_INT("norm", norm), RAD_F64("route_scale", (double)scale),
                                RAD_STR("dtype", "f32") };
        const RadArgs  sa{ st, 4, sp, 5, nullptr, 0, nullptr, a->rank, a->world_size };
        rc = ref_router_sigmoid_topk(&sa, s);
    }
    if (rc != RAD_OK) return rc;

    const RadTensor sc_t[] = { ids, sorted, off, cnt };
    const RadParam  sc_p[] = { RAD_INT("n_expert", nl), RAD_INT("top_k", k),
                               RAD_INT("expert_base", base),
                               RAD_STR("protect", p_str(a, "protect", nullptr)) };
    const RadArgs   sc_a{ sc_t, 4, sc_p, 4, nullptr, 0, nullptr, a->rank, a->world_size };
    const int sc_rc = ref_moe_scatter(&sc_a, s);
    if (sc_rc != RAD_OK) return sc_rc;

    if (has_inv) {
        const RadTensor& inv = a->t[9];
        for (int64_t i = 0; i < T; ++i) st_int(inv.dtype, inv.data, offlin(&inv, i), -1);
        const int64_t total = ld_int(off.dtype, off.data, offlin(&off, nl));
        for (int64_t p = 0; p < total; ++p) {
            const int64_t slot = ld_int(sorted.dtype, sorted.data, offlin(&sorted, p));
            if (slot >= 0 && slot < T) st_int(inv.dtype, inv.data, offlin(&inv, slot), p);
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ moe_gemm, moe_gemm_q */
/* y[i, :] = a[row(i), :] @ w[e]^T, e the expert whose offset range contains i. `a_order` picks
 * row(i): `sorted_tok[i] / top_k` for one activation row per token, i itself for one per
 * (token, slot). The output is in sorted order (one row per (token, slot), grouped as moe_scatter
 * left them) so the expert loop is contiguous; moe_gather restores token order.
 *
 * The weight operand is a table (RAD_OPD_WTAB), read through ref_gemm.h's expert_entry(): experts
 * are separate movement units, so one may be in VRAM while the next is streamed. The stacked form
 * is also accepted for callers without an engine (rad-kbench fixtures).
 *
 * The quantised arm uses ref_gemm.h's Scales and quant_dot, accumulating raw codes and scaling once
 * per group exactly as gemm_nt_q does. Only the weight scale grid is block-shaped (one scale per
 * 128x128 tile); the activation's is per row per K group (rblk = 1), which make_scales derives from
 * the extents. */
/* quant_tile with the loaders resolved at compile time for the grouped GEMM's dtype pairs (the
 * same floats as Dyn, which serves the rest). */
typedef float* (*TileFn)(const Mat&, const Mat&, const Scales&, const Scales&, const int64_t*,
                         int64_t, int64_t, int64_t, int64_t, float*);

#define REF_TILE_ROW(DA)                                                   \
    case DA:                                                               \
        switch (db) {                                                      \
            case RAD_F8E4M3:  return &quant_tile<Fix<DA>, Fix<RAD_F8E4M3>>; \
            case RAD_I4:      return &quant_tile<Fix<DA>, Fix<RAD_I4>>;     \
            case RAD_I8:      return &quant_tile<Fix<DA>, Fix<RAD_I8>>;     \
            case RAD_BF16:    return &quant_tile<Fix<DA>, Fix<RAD_BF16>>;   \
            case RAD_F32:     return &quant_tile<Fix<DA>, Fix<RAD_F32>>;    \
            default:          return &quant_tile<Dyn, Dyn>;                 \
        }

static TileFn pick_tile(uint32_t da, uint32_t db) {
    switch (da) {
        REF_TILE_ROW(RAD_F8E4M3)
        REF_TILE_ROW(RAD_BF16)
        REF_TILE_ROW(RAD_F32)
        REF_TILE_ROW(RAD_I8)
        default: return &quant_tile<Dyn, Dyn>;
    }
}
#undef REF_TILE_ROW

/* ------------------------------------------------------------------ the codebook experts
 *
 * Qwen3.8-Flash-Next's experts (docs/MOE-W4.md) are u4, u5 or u6 codes indexing a table of 16, 32
 * or 64 f32 levels, with a scale per (row, group of K): bf16 per 128 (`w4nla8h`), or E4M3 per 64
 * or 32 times one fixed f32 (`w4nl64a8h`, `w4nl32a8h`, `w5nl64a8h`, `w6nl64a8h`). Element (n, k)
 * of an expert is table[code(n, k)] * scale(n, k / group), times `scale.1` where there is one. The
 * codes view takes the planes `codes,table` and the two-level forms' scale view `scale,scale.1`;
 * such a weight is stored in the joined form of abi/rad_planes.h, which these rows' layout hooks
 * ask for. A view of one plane (w4nla8h's bf16 scale, every view of the other dtypes) is stored as
 * it is.
 *
 * The arithmetic is quant_dot's: per weight group, the sub-sum of table values times activation
 * codes, then `(sub * sa) * sb` with sb the scale times its level in f32. The logical form the
 * oracle and rad-kbench pass (enc_selection_logical: table entries for codes, scale products for
 * scales) goes through the same chain, so the two readings agree bit for bit wherever the logical
 * operands hold the values exactly, as E4M3 and bf16 do for the shipped tables and scales. libr4d
 * folds each 64- or 32-wide group's sum under its scale first and the activation's scale per 128
 * after (`(sub0 * sb0 + sub1 * sb1) * sa`), which differs in the last bits. */

/* The joined form's header when weight entry `t` holds one. An entry smaller than a header is a
 * plain plane, and is not read past its end. */
static const RadPlanesHeader* cb_joined(const RadTensor& t) {
    int64_t n = 1;
    for (uint32_t i = 0; i < t.rank; ++i) n *= t.shape[i];
    if (!t.data || rad_dtype_bytes(t.dtype, n) < (int64_t)sizeof(RadPlanesHeader)) return nullptr;
    return rad_planes_header(t.data);
}

/* A codebook expert's codes, which LdCb reads as table values. The RadTensor comes first, so a Mat
 * over `t` reaches the rest: element i is (i / cols, i % cols) of a plane whose rows start
 * `row_bytes` apart, the layout rad_planes.h keeps. */
struct CbTensor {
    RadTensor t;              /* `data`: the codes plane, from the tile's first weight row */
    float     tab[64];
    int64_t   cols = 0, row_bytes = 0;
    int       bits = 0;
};
struct LdCb {
    static inline float ld(const RadTensor* t, int64_t i) {
        const CbTensor* c = reinterpret_cast<const CbTensor*>(t);
        const int64_t r = i / c->cols, k = i - r * c->cols;
        return c->tab[rad_load_bits((const uint8_t*)c->t.data + r * c->row_bytes, c->bits, k)];
    }
};

/* An expert's codes when its entry is the joined form: 1 with `out` filled, 0 for a plain plane
 * (any dtype but u4, u5 and u6), RAD_E_DTYPE for a form these kernels do not read and RAD_E_SHAPE
 * for codes not covering [n, k]. A u4, u5 or u6 entry is always joined: only its table says what a
 * code means. */
static int cb_codes(const RadTensor& w, int64_t n, int64_t k, CbTensor* out) {
    if (w.dtype != RAD_U4 && w.dtype != RAD_U5 && w.dtype != RAD_U6) return 0;
    const RadPlanesHeader* h = rad_planes_header(w.data);
    const RadPlanesEntry *ec = nullptr, *et = nullptr;
    const void* codes = h ? rad_planes_find(w.data, "codes", &ec) : nullptr;
    const void* tab = h ? rad_planes_find(w.data, "table", &et) : nullptr;
    if (!codes || !tab || h->n_planes != 2) return RAD_E_DTYPE;
    const int bits = ec->dtype == RAD_U4 ? 4 : ec->dtype == RAD_U5 ? 5 : ec->dtype == RAD_U6 ? 6
        : 0;
    if (!bits || ec->kind != RAD_PLANE_TILED || ec->block[0] != 1 || ec->block[1] != 1 ||
        et->kind != RAD_PLANE_TABLE || et->dtype != RAD_F32 ||
        et->rows * et->cols != ((int64_t)1 << bits))
        return RAD_E_DTYPE;
    if (ec->rows < n || ec->cols < k) return RAD_E_SHAPE;
    out->t = w;
    out->t.data = const_cast<void*>(codes);
    std::memcpy(out->tab, tab, sizeof(float) << bits);
    out->cols = ec->cols;
    out->row_bytes = ec->row_bytes;
    out->bits = bits;
    return 1;
}

/* An expert's scales beside joined codes: the scale times the level above it. */
struct CbScale {
    Scales s;
    float  mul = 1.0f;
    inline float at(int64_t row, int64_t g) const { return (s.p ? s.grp(row, g) : 1.0f) * mul; }
};

/* From the joined `scale,scale.1` form when the entry holds one, else the plane as make_scales
 * reads it (w4nla8h's bf16 scale, or none). RAD_E_DTYPE for a joined form of other planes. */
static int cb_scale(const RadTensor* ws, int64_t n, int64_t k, CbScale* out) {
    out->mul = 1.0f;
    const RadPlanesHeader* h = ws ? cb_joined(*ws) : nullptr;
    if (!h) {
        out->s = make_scales(ws, n, k, false);
        return RAD_OK;
    }
    const RadPlanesEntry *es = nullptr, *e1 = nullptr;
    const void* sp = rad_planes_find(ws->data, "scale", &es);
    const void* lp = rad_planes_find(ws->data, "scale.1", &e1);
    if (!sp || !lp || h->n_planes != 2) return RAD_E_DTYPE;
    const uint32_t dt = es->dtype;
    if (es->kind != RAD_PLANE_TILED || es->block[0] < 1 || es->block[1] < 1 ||
        (dt != RAD_F8E4M3 && dt != RAD_BF16 && dt != RAD_F16 && dt != RAD_F32) ||
        e1->kind != RAD_PLANE_TILED || e1->dtype != RAD_F32 || e1->block[0] != 0 ||
        e1->block[1] != 0 || e1->rows != 1 || e1->cols != 1)
        return RAD_E_DTYPE;
    if ((n + es->block[0] - 1) / es->block[0] > es->rows ||
        (k + es->block[1] - 1) / es->block[1] > es->cols)
        return RAD_E_SHAPE;
    Scales s{};
    s.p = sp;
    s.dt = dt;
    s.rs = es->cols;
    s.cs = 1;
    s.group = es->block[1];
    s.rblk = es->block[0];
    s.e8m0 = false;
    out->s = s;
    std::memcpy(&out->mul, lp, sizeof out->mul);
    return 1;
}

static TileFn pick_cb_tile(uint32_t da) {
    switch (da) {
        case RAD_F8E4M3: return &quant_tile<Fix<RAD_F8E4M3>, LdCb>;
        case RAD_BF16:   return &quant_tile<Fix<RAD_BF16>, LdCb>;
        case RAD_F32:    return &quant_tile<Fix<RAD_F32>, LdCb>;
        default:         return &quant_tile<Dyn, LdCb>;
    }
}

static int moe_gemm_impl(const RadArgs* a, bool quant, int ncls = 2) {
    const int n_opd = quant ? (ncls == 4 ? 13 : ncls == 1 ? 7 : 9) : 5;
    if (!a || !a->t || a->n_t < n_opd) return RAD_E_INVAL;
    const RadTensor* A      = &a->t[0];
    const RadTensor* as_    = quant ? t_in(a, 1) : nullptr;
    const RadTensor* W      = &a->t[quant ? 2 : 1];
    const RadTensor* ws_    = quant ? t_in(a, 3) : nullptr;
    const RadTensor* sorted = &a->t[quant ? 4 : 2];
    const RadTensor* off    = &a->t[quant ? 5 : 3];
    const RadTensor* Y      = &a->t[quant ? (ncls == 4 ? 12 : ncls == 1 ? 6 : 8) : 4];
    /* The quantised arm's experts are two tables by parity (see ref_registry.cpp), or four by
     * expert number mod 4 for `moe_gemm_q_mod4`; the plain arm has one, every expert in class 0. */
    const RadTensor* W1     = quant && ncls != 1 ? &a->t[6] : W;
    const RadTensor* ws1_   = quant && ncls != 1 ? t_in(a, 7) : nullptr;
    const bool two = quant;
    const int  nc  = quant ? ncls : 1;
    const int skip = quant && ncls == 1 ? (int)p_int(a, "skip_mod6", -1) : -1;
    if (quant && ncls == 1 && (skip < 0 || skip > 5)) return RAD_E_SHAPE;
    const RadTensor* Wq[4]  = { W, W1, quant && nc == 4 ? &a->t[8] : W,
                                quant && nc == 4 ? &a->t[10] : W };
    const RadTensor* wsq[4] = { ws_, ws1_, quant && nc == 4 ? t_in(a, 9) : nullptr,
                                quant && nc == 4 ? t_in(a, 11) : nullptr };
    if (!A->data || !W->data || !sorted->data || !off->data || !Y->data) return RAD_E_INVAL;
    for (int q = 1; q < nc; ++q)
        if (!Wq[q]->data) return RAD_E_INVAL;

    /* "sorted": `a` has one row per (token, slot) in scatter order (the down projection, reading
     * the first projection's output). "token" (default, gate_up): one row per token, gathered
     * through sorted_tok. See ref_registry.cpp for why this is stated, not derived. */
    const char* ord = p_str(a, "a_order", "token");
    const bool  sorted_a = ord && std::strcmp(ord, "sorted") == 0;
    if (ord && !sorted_a && std::strcmp(ord, "token") != 0) return RAD_E_UNSUPPORTED;

    const int64_t N0 = p_int(a, "N", W->rank >= 3 ? W->shape[1] : 0);
    const int64_t K0 = p_int(a, "K", W->rank >= 3 ? W->shape[2] : 0);
    /* Each class's geometry, defaulting to class 0's: N_odd/K_odd at two classes, N_q/K_q at
     * four. */
    static const char* const kN4[4] = { "N", "N_1", "N_2", "N_3" };
    static const char* const kK4[4] = { "K", "K_1", "K_2", "K_3" };
    int64_t Nq[4] = { N0, N0, N0, N0 }, Kq[4] = { K0, K0, K0, K0 };
    for (int q = 1; q < nc; ++q) {
        Nq[q] = p_int(a, nc == 4 ? kN4[q] : "N_odd", N0);
        Kq[q] = p_int(a, nc == 4 ? kK4[q] : "K_odd", K0);
    }
    const int64_t parts = two ? p_int(a, "parts", 1) : 1;
    const int64_t n_expert = p_int(a, "n_expert", W->rank >= 3 ? W->shape[0] : 0);
    const int64_t top_k = p_int(a, "top_k", 1);
    if (parts <= 0 || n_expert <= 0 || top_k <= 0) return RAD_E_SHAPE;
    /* The output is the widest class's N and the activation the longest class's K. Class q holds
     * ceil((n - q) / nc) experts. */
    int64_t N = 0, K = 0;
    for (int q = 0; q < nc; ++q) {
        if (Nq[q] <= 0 || Kq[q] <= 0 || Nq[q] % parts) return RAD_E_SHAPE;
        if (Nq[q] > N) N = Nq[q];
        if (Kq[q] > K) K = Kq[q];
        const int64_t neq = skip >= 0 ? n_expert - (n_expert + 5 - skip) / 6
                                      : (n_expert + nc - 1 - q) / nc;
        if (neq > 0 && (Wq[q]->rank < 3 || Wq[q]->shape[0] < neq)) return RAD_E_SHAPE;
    }
    const int64_t T = numel(Y) / N;
    if (T <= 0 || numel(sorted) < T || numel(off) < n_expert + 1) return RAD_E_SHAPE;

    /* `y` has one row per (token, slot); `a` has T rows under "sorted" and M = T / top_k under
     * "token", checked against the matching count (M rows under "sorted" means the down projection
     * was handed gate_up's input buffer). */
    const int64_t M  = T / top_k;
    const int64_t AR = sorted_a ? T : M;
    if (M <= 0 || numel(A) < AR * K) return RAD_E_SHAPE;

    const Mat ma = as_mat(A, K);
    const Scales SA = make_scales(as_, AR, K, false);
    /* The activation's scales are per `a_group` of K where the caller states one (an int8
     * activation at one scale per 256 against experts scaled per 128), else per `group`. */
    const int64_t gp = p_int(a, "a_group", p_int(a, "group", 0));
    if (quant && gp > 0 && SA.p) {
        const int64_t sg = SA.group > 0 ? SA.group : K;
        if ((K + sg - 1) / sg != (K + gp - 1) / gp) return RAD_E_SHAPE;
    }

    const int64_t y_rs = row_stride(Y, N);
    const int64_t y_cs = Y->rank >= 2 ? Y->stride[Y->rank - 1] : 1;

    /* Per-expert views, built once outside the row loop (and validated there, since an OpenMP body
     * cannot return). Expert e is entry e / nc of class e % nc. */
    std::vector<RadTensor> we((size_t)n_expert), wse((size_t)n_expert);
    std::vector<Mat>       mw((size_t)n_expert);
    std::vector<Scales>    SW((size_t)n_expert);
    std::vector<int64_t>   en((size_t)n_expert), ek((size_t)n_expert);
    /* Codebook experts (joined codes): every expert of the call, or none. */
    std::vector<CbTensor>  cbt;
    std::vector<CbScale>   cbs;
    bool codebook = false;
    for (int64_t e = 0; e < n_expert; ++e) {
        if (skip >= 0 && e % 6 == skip) continue;
        const int q = (int)(e % nc);
        const RadTensor* tw = Wq[q];
        const RadTensor* ts = wsq[q];
        const int64_t ix = skip >= 0 ? e - (e + 5 - skip) / 6 : e / nc;
        const int64_t n = Nq[q], k = Kq[q];
        en[(size_t)e] = n;
        ek[(size_t)e] = k;
        we[(size_t)e] = expert_entry(tw, ix);
        if (!we[(size_t)e].data) return RAD_E_STRIDE;
        if (we[(size_t)e].rank < 2 || we[(size_t)e].shape[0] < n ||
            we[(size_t)e].shape[1] < k) return RAD_E_SHAPE;
        if (quant && ts) {
            wse[(size_t)e] = expert_entry(ts, ix);
            if (!wse[(size_t)e].data) return RAD_E_STRIDE;
        }
        if (quant) {
            CbTensor ct;
            const int jc = cb_codes(we[(size_t)e], n, k, &ct);
            if (jc < 0) return jc;
            if (e == (skip == 0 ? 1 : 0) && jc > 0) {
                codebook = true;
                cbt.resize((size_t)n_expert);
                cbs.resize((size_t)n_expert);
            }
            if (codebook != (jc > 0)) return RAD_E_DTYPE;
            if (codebook) {
                cbt[(size_t)e] = ct;
                const int js = cb_scale(ts ? &wse[(size_t)e] : nullptr, n, k, &cbs[(size_t)e]);
                if (js < 0) return js;
                continue;
            }
            /* A joined scale is read only beside joined codes. */
            if (ts && cb_joined(wse[(size_t)e])) return RAD_E_DTYPE;
        }
        mw[(size_t)e] = as_mat(&we[(size_t)e], k);
        SW[(size_t)e] = make_scales(quant && ts ? &wse[(size_t)e] : nullptr, n, k,
                                    we[(size_t)e].dtype == RAD_FP4E2M1);
    }

    const int64_t fy = N / parts;

    /* Each row's expert (the binary search over the offsets) and activation row, or -1 for a row
     * that is all zeros: a dropped slot, or a token past `a`. Zeros are written, never stale
     * arena bytes, and so are each part's columns past a narrower class's width. Rows below
     * `off[0]` belong to an earlier split call (e.g. non-protected experts before a protected
     * bf16 slice) and are left untouched; rows at or past `off[n_expert]` are outside this call's
     * live range and zeroed, matching the device MoE kernels. */
    const bool no_zero_tail = p_int(a, "no_zero_tail", 0) != 0;
    const int64_t row_lo = ld_int(off->dtype, off->data, offlin(off, 0));
    const int64_t row_hi = ld_int(off->dtype, off->data, offlin(off, n_expert));
    if (row_lo < 0) return RAD_E_SHAPE;
    std::vector<int64_t> ex((size_t)T, -1), tk((size_t)T, 0);
    REF_PAR_FOR(T * N)
    for (int64_t i = 0; i < T; ++i) {
        if (i < row_lo || (no_zero_tail && i >= row_hi)) continue;
        const int64_t flat = ld_int(sorted->dtype, sorted->data, offlin(sorted, i));
        int64_t e = -1;
        if (flat >= 0 && i < row_hi) {
            int64_t lo = 0, hi = n_expert;
            while (lo + 1 < hi) {
                const int64_t mid = (lo + hi) / 2;
                if (ld_int(off->dtype, off->data, offlin(off, mid)) <= i) lo = mid; else hi = mid;
            }
            const int64_t tok = sorted_a ? i : flat / top_k;
            if (tok < AR && !(skip >= 0 && lo % 6 == skip)) { e = lo; tk[(size_t)i] = tok; }
        }
        ex[(size_t)i] = e;
        const int64_t fc = e >= 0 ? en[(size_t)e] / parts : 0;
        for (int64_t n = 0; n < N; ++n)
            if (n - (n / fy) * fy >= fc) stt(Y, i * y_rs + n * y_cs, 0.0f);
    }

    /* The live rows grouped by expert, ascending within one, and the tiles over them: one per
     * (expert, part, column block, row group). Output column pp * fy + j is weight row
     * pp * fc + j of the expert's [N_e, K_e] plane. */
    std::vector<int64_t> start((size_t)n_expert + 1, 0), order((size_t)T), arow((size_t)T);
    for (int64_t i = 0; i < T; ++i)
        if (ex[(size_t)i] >= 0) ++start[(size_t)ex[(size_t)i] + 1];
    for (int64_t e = 0; e < n_expert; ++e) start[(size_t)e + 1] += start[(size_t)e];
    {
        std::vector<int64_t> cur(start.begin(), start.end() - 1);
        for (int64_t i = 0; i < T; ++i) {
            const int64_t e = ex[(size_t)i];
            if (e < 0) continue;
            const int64_t at = cur[(size_t)e]++;
            order[(size_t)at] = i;
            arow[(size_t)at] = tk[(size_t)i];
        }
    }
    struct Item { int64_t e, pp, j0, r0, R; };
    std::vector<Item> items;
    int64_t rg_max = 1;
    for (int64_t e = 0; e < n_expert; ++e) {
        const int64_t cnt = start[(size_t)e + 1] - start[(size_t)e];
        if (cnt <= 0) continue;
        const int64_t fc = en[(size_t)e] / parts;
        const TileGrid tg = tile_grid(cnt, fc * parts);
        if (tg.rg > rg_max) rg_max = tg.rg;
        for (int64_t pp = 0; pp < parts; ++pp)
            for (int64_t j0 = 0; j0 < fc; j0 += REF_NB)
                for (int64_t r0 = 0; r0 < cnt; r0 += tg.rg)
                    items.push_back({ e, pp, j0, r0, (r0 + tg.rg < cnt) ? tg.rg : cnt - r0 });
    }
    std::vector<TileFn> tile((size_t)n_expert);
    for (int64_t e = 0; e < n_expert; ++e)
        tile[(size_t)e] = codebook ? pick_cb_tile(A->dtype)
                                   : pick_tile(A->dtype, we[(size_t)e].dtype);

    REF_PAR_REGION(T * N * K)
    {
        /* A codebook tile's scales are its REF_NB weight rows' groups, at most K of them. */
        const size_t wsf = tile_ws_floats(rg_max);
        float* const ws = ws_get(wsf + (codebook ? (size_t)(REF_NB * K) : 0));
        REF_FOR_DYN
        for (int64_t it = 0; it < (int64_t)items.size(); ++it) {
            const Item& w = items[(size_t)it];
            const int64_t e = w.e, fc = en[(size_t)e] / parts, ke = ek[(size_t)e];
            const int64_t nb = (w.j0 + REF_NB < fc) ? REF_NB : fc - w.j0;
            const int64_t base = start[(size_t)e] + w.r0;
            if (codebook) {
                /* The tile's weight rows as their own [nb, ke] operand: codes from its first row,
                 * and its scales, each times its level, as an f32 [nb, ngrp] stream. */
                const int64_t wr0 = w.pp * fc + w.j0;
                CbTensor lt = cbt[(size_t)e];
                lt.t.data = (uint8_t*)lt.t.data + wr0 * lt.row_bytes;
                const Mat B{ &lt.t, lt.cols, 1 };
                const CbScale& cs = cbs[(size_t)e];
                const int64_t g = cs.s.p && cs.s.group > 0 ? cs.s.group : ke;
                const int64_t ngrp = (ke + g - 1) / g;
                float* const sb = ws + wsf;
                for (int64_t j = 0; j < nb; ++j)
                    for (int64_t gi = 0; gi < ngrp; ++gi) sb[j * ngrp + gi] = cs.at(wr0 + j, gi);
                Scales SB{};
                SB.p = cs.s.p || cs.mul != 1.0f ? sb : nullptr;
                SB.dt = RAD_F32;
                SB.rs = ngrp;
                SB.cs = 1;
                SB.group = g;
                SB.rblk = 1;
                if (SA.p && SA.group < g) {
                    for (int64_t r = 0; r < w.R; ++r)
                        for (int64_t j = 0; j < nb; ++j)
                            stt(Y, order[(size_t)(base + r)] * y_rs + (w.pp * fy + w.j0 + j) * y_cs,
                                quant_dot<Dyn, LdCb>(ma, B, SA, SB, arow[(size_t)(base + r)], j,
                                                     ke));
                    continue;
                }
                const float* acc = tile[(size_t)e](ma, B, SA, SB, arow.data() + base, w.R, 0, nb,
                                                   ke, ws);
                for (int64_t r = 0; r < w.R; ++r) {
                    const int64_t i = order[(size_t)(base + r)];
                    for (int64_t j = 0; j < nb; ++j)
                        stt(Y, i * y_rs + (w.pp * fy + w.j0 + j) * y_cs, acc[r * REF_NB + j]);
                }
                continue;
            }
            const Mat&    B  = mw[(size_t)e];
            const Scales& SB = SW[(size_t)e];
            const int64_t g  = SB.group > 0 ? SB.group : ke;
            if (SA.p && SA.group < g) {
                /* An activation grid finer than the weight's: quant_dot per element. */
                for (int64_t r = 0; r < w.R; ++r)
                    for (int64_t j = 0; j < nb; ++j)
                        stt(Y, order[(size_t)(base + r)] * y_rs + (w.pp * fy + w.j0 + j) * y_cs,
                            quant_dot(ma, B, SA, SB, arow[(size_t)(base + r)],
                                      w.pp * fc + w.j0 + j, ke));
                continue;
            }
            const float* acc = tile[(size_t)e](ma, B, SA, SB, arow.data() + base, w.R,
                                               w.pp * fc + w.j0, nb, ke, ws);
            for (int64_t r = 0; r < w.R; ++r) {
                const int64_t i = order[(size_t)(base + r)];
                for (int64_t j = 0; j < nb; ++j)
                    stt(Y, i * y_rs + (w.pp * fy + w.j0 + j) * y_cs, acc[r * REF_NB + j]);
            }
        }
    }
    return RAD_OK;
}

int ref_moe_gemm(const RadArgs* a, RadStream)   { return moe_gemm_impl(a, false); }
int ref_moe_gemm_q(const RadArgs* a, RadStream s) {
    const char* dt = p_str(a, "dtype", "");
    if (dt && std::strcmp(dt, "w4a4") == 0) return ref_moe_gemm_w4a4(a, s);
    /* w4a8 over bf16 scales has its own body, summed in the order libr3d's kernel sums. Any other
     * four-bit expert (f16 scales, a code plane with a zero point) is a form that body does not
     * read, and the general one does. */
    if (dt && std::strcmp(dt, "w4a8") == 0) {
        const int rc = ref_moe_gemm_w4a8(a, s);
        if (rc != RAD_E_DTYPE) return rc;
    }
    return moe_gemm_impl(a, true);
}
int ref_moe_gemm_q_mod4(const RadArgs* a, RadStream) { return moe_gemm_impl(a, true, 4); }

/* ------------------------------------------------------------- moe_gemm_q_relu2_fp8 */
/* Fused moe_gemm_q (parts = 1) + relu2_clamped + per-group E4M3 activation quantisation.
 * Each GEMM output element is rounded to BF16, passed through max(limit * tanh(x / limit), 0)^2
 * (with `round` 1 rounding the clamp to BF16 before squaring) and rounded to BF16 again, then
 * quantised per `out_group` columns into E4M3 codes `q` and f32 scales `q_scale` (power-of-two
 * ceil scales when `ue8m0` is nonzero). When `no_zero_tail` is nonzero, rows at or past
 * expert_offset[n_expert] are left untouched; otherwise they receive zero codes and unit scales. */
int ref_moe_gemm_q_relu2_fp8(const RadArgs* a, RadStream s) {
    if (!a || !a->t || a->n_t < 10) return RAD_E_INVAL;
    for (int i : { 0, 2, 3, 4, 5, 6, 7, 8, 9 })
        if (!a->t[i].data) return RAD_E_INVAL;
    const RadTensor* W   = &a->t[2];
    const RadTensor* off = &a->t[5];
    const RadTensor* q   = &a->t[8];
    const RadTensor* qs  = &a->t[9];
    if (q->dtype != RAD_F8E4M3 || qs->dtype != RAD_F32) return RAD_E_DTYPE;

    const int64_t N0 = p_int(a, "N", W->rank >= 3 ? W->shape[1] : 0);
    const int64_t N1 = p_int(a, "N_odd", N0);
    const int64_t parts = p_int(a, "parts", 1);
    const int64_t n_expert = p_int(a, "n_expert", W->rank >= 3 ? W->shape[0] : 0);
    const float limit = p_f32(a, "limit", 0.0f);
    const bool round = p_int(a, "round", 1) != 0;
    const int64_t og_in = p_int(a, "out_group", 32);
    const bool ue8m0 = p_int(a, "ue8m0", 1) != 0;
    const bool no_zero_tail = p_int(a, "no_zero_tail", 0) != 0;
    const int64_t N = N0 > N1 ? N0 : N1;
    if (parts != 1 || N <= 0 || n_expert <= 0 || !std::isfinite(limit) || !(limit > 0.0f) ||
        og_in <= 0)
        return RAD_E_SHAPE;
    const int64_t og = og_in > N ? N : og_in;
    const int64_t ngrp = (N + og - 1) / og;
    const int64_t T = numel(q) / N;
    if (T <= 0 || numel(q) < T * N || numel(qs) < T * ngrp || numel(off) < n_expert + 1)
        return RAD_E_SHAPE;

    std::vector<uint16_t> y_buf((size_t)T * (size_t)N, 0);
    RadTensor yt{};
    yt.data = y_buf.data();
    yt.dtype = RAD_BF16;
    yt.rank = 2;
    yt.shape[0] = T;
    yt.shape[1] = N;
    yt.stride[0] = N;
    yt.stride[1] = 1;

    RadTensor gt[9] = { a->t[0], a->t[1], a->t[2], a->t[3], a->t[4],
                        a->t[5], a->t[6], a->t[7], yt };
    RadArgs ga{ gt, 9, a->p, a->n_p, nullptr, 0, nullptr, a->rank, a->world_size };
    const int rc = ref_moe_gemm_q(&ga, s);
    if (rc != RAD_OK) return rc;

    const int64_t row_lo = std::max<int64_t>(0, ld_int(off->dtype, off->data, offlin(off, 0)));
    const int64_t row_hi = ld_int(off->dtype, off->data, offlin(off, n_expert));
    const int64_t row_end = no_zero_tail ? std::min<int64_t>(std::max<int64_t>(row_lo, row_hi), T)
                                         : T;

    REF_PAR_REGION((row_end - row_lo) * N)
    {
        float* const v = ws_get((size_t)N);
        REF_FOR
        for (int64_t r = row_lo; r < row_end; ++r) {
            const uint16_t* yr = y_buf.data() + (size_t)r * (size_t)N;
            for (int64_t j = 0; j < N; ++j) {
                const float x = bf16_to_f32(yr[(size_t)j]);
                float t = limit * ref_tanh(x / limit);
                if (round) t = bf16_to_f32(f32_to_bf16(t));
                if (!(t >= 0.0f) && !std::isnan(t)) t = 0.0f;
                v[j] = bf16_to_f32(f32_to_bf16(t * t));
            }
            const int64_t qb = rowoff(q, r, N), qst = laststride(q);
            const int64_t sb = rowoff(qs, r, ngrp), sst = laststride(qs);
            for (int64_t gi = 0; gi < ngrp; ++gi) {
                const int64_t k0 = gi * og, k1 = (k0 + og < N) ? k0 + og : N;
                const float sc = q8_group([&](int64_t i) { return v[k0 + i]; },
                                          k1 - k0, 448.0f, q, qb + k0 * qst, qst, ue8m0);
                stt(qs, sb + gi * sst, sc);
            }
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ moe_gemm_w4a8, moe_gemm_w4a4 */
/* moe_gemm_q dtypes w4a8 and w4a4: y[i, :] = a[sorted_tok[i] / top_k, :] @ w[e(i)]^T. The
 * two's-complement int4 experts (nibbles, -8..7) carry one bf16 scale per (row, 128 of K); the
 * output is bf16 in sorted order. The experts are two tables by parity (the even in `w` /
 * `w_scale`, the odd in `w_odd` / `w_odd_scale`, expert e at entry e/2 of class e%2). Three
 * activation arms:
 *   * int8 a (w4a8) or packed int4 a (w4a4): each 128-block accumulates its raw product sum in
 *     i32 (exact), then folds (sub * a_scale) * w_scale in f32 in ascending block order -- the
 *     exact arithmetic and order the libr3d kernel runs, so the two agree bit for bit.
 *   * E4M3 a (w4a8): the a and w codes decode exactly to f32 and the 128-block dot is summed in
 *     f32, the scales folded the same way; the kernel's f16 wave-matrix arm matches this to the
 *     f16 store ulp.
 * A row no expert owns (a dropped slot) is left as the caller set it. */
static int moe_gemm_w4_impl(const RadArgs* a, bool w4a4) {
    if (!have(a, 9)) return RAD_E_INVAL;
    const RadTensor* A   = &a->t[0];
    const RadTensor* AS  = &a->t[1];
    const RadTensor* W   = &a->t[2];
    const RadTensor* WS  = &a->t[3];
    const RadTensor* ST  = &a->t[4];
    const RadTensor* OF  = &a->t[5];
    const RadTensor* WO  = &a->t[6];
    const RadTensor* WOS = &a->t[7];
    const RadTensor* Y   = &a->t[8];
    const bool e4m3 = !w4a4 && (A->dtype == RAD_F8E4M3);
    if (w4a4 ? (A->dtype != RAD_I4) : (A->dtype != RAD_I8 && !e4m3)) return RAD_E_DTYPE;
    if (AS->dtype != RAD_F32 || W->dtype != RAD_I4 || WS->dtype != RAD_BF16 || Y->dtype != RAD_BF16)
        return RAD_E_DTYPE;

    const char* ord = p_str(a, "a_order", "token");
    const bool sorted_a = ord && std::strcmp(ord, "sorted") == 0;
    if (ord && !sorted_a && std::strcmp(ord, "token") != 0) return RAD_E_UNSUPPORTED;

    const int64_t n_expert = p_int(a, "n_expert", W->rank >= 3 ? W->shape[0] * 2 : 0);
    const int64_t top_k    = p_int(a, "top_k", 1);
    const int64_t parts    = p_int(a, "parts", 1);
    const bool no_zero_tail = p_int(a, "no_zero_tail", 0) != 0;
    if (n_expert <= 0 || top_k <= 0 || parts <= 0) return RAD_E_SHAPE;
    const int64_t n_even = (n_expert + 1) / 2, n_odd = n_expert / 2;
    if (n_odd > 0 && (WO->dtype != RAD_I4 || WOS->dtype != RAD_BF16)) return RAD_E_DTYPE;

    const int64_t N0 = p_int(a, "N", W->rank >= 3 ? W->shape[1] : 0);
    const int64_t K0 = p_int(a, "K", W->rank >= 3 ? W->shape[2] : 0);
    const int64_t N1 = p_int(a, "N_odd", N0);
    const int64_t K1 = p_int(a, "K_odd", K0);
    const int64_t N = std::max(N0, N1);
    const int64_t K = std::max(K0, K1);
    if (N0 <= 0 || K0 <= 0 || N1 <= 0 || K1 <= 0 || (K0 % 128) || (K1 % 128) ||
        (N0 % parts) || (N1 % parts))
        return RAD_E_SHAPE;
    const int64_t T = numel(Y) / N;
    if (T <= 0 || numel(ST) < T || numel(OF) < n_expert + 1) return RAD_E_SHAPE;

    if (W->rank < 3 || W->shape[0] < n_even || WS->rank < 3 || WS->shape[0] < n_even)
        return RAD_E_SHAPE;
    if (n_odd > 0 &&
        (WO->rank < 3 || WO->shape[0] < n_odd || WOS->rank < 3 || WOS->shape[0] < n_odd))
        return RAD_E_SHAPE;

    const int64_t M = T / top_k;
    const int64_t ar = sorted_a ? T : M;
    if (M <= 0 || numel(A) < ar * K || numel(AS) < ar * (K / 128)) return RAD_E_SHAPE;
    if (laststride(A) != 1 || laststride(AS) != 1 || laststride(Y) != 1) return RAD_E_STRIDE;
    const int64_t a_rs = row_stride(A, K);
    if (w4a4 && (a_rs & 1)) return RAD_E_STRIDE;

    std::vector<RadTensor> we((size_t)n_expert), wse((size_t)n_expert);
    std::vector<int64_t> en((size_t)n_expert), ek((size_t)n_expert);
    for (int64_t e = 0; e < n_expert; ++e) {
        const bool odd = (e & 1) != 0;
        const int64_t ne = odd ? N1 : N0, ke = odd ? K1 : K0;
        en[(size_t)e] = ne;
        ek[(size_t)e] = ke;
        we[(size_t)e]  = expert_entry(odd ? WO : W, e >> 1);
        wse[(size_t)e] = expert_entry(odd ? WOS : WS, e >> 1);
        if (!we[(size_t)e].data || !wse[(size_t)e].data) return RAD_E_STRIDE;
        if (we[(size_t)e].rank < 2 || we[(size_t)e].shape[0] < ne ||
            we[(size_t)e].shape[1] < ke)
            return RAD_E_SHAPE;
        if (wse[(size_t)e].rank < 2 || wse[(size_t)e].shape[0] < ne ||
            wse[(size_t)e].shape[1] < ke / 128)
            return RAD_E_SHAPE;
        if (we[(size_t)e].stride[1] != 1 || (we[(size_t)e].stride[0] & 1) ||
            wse[(size_t)e].stride[1] != 1)
            return RAD_E_STRIDE;
    }

    std::vector<int64_t> of_v((size_t)n_expert + 1);
    for (int64_t e = 0; e <= n_expert; ++e)
        of_v[(size_t)e] = ld_int(OF->dtype, OF->data, offlin(OF, e));
    const int64_t row_lo = of_v[0], row_hi = of_v[(size_t)n_expert];
    if (row_lo < 0) return RAD_E_SHAPE;
    for (int64_t e = 0; e < n_expert; ++e)
        if (of_v[(size_t)e] > of_v[(size_t)e + 1]) return RAD_E_SHAPE;

    std::vector<int64_t> ex((size_t)T, -1), tk((size_t)T, -1);
    {
        int64_t e = 0;
        for (int64_t i = row_lo; i < T; ++i) {
            if (i >= row_hi) break;
            while (e + 1 < n_expert && of_v[(size_t)e + 1] <= i) ++e;
            const int64_t f = ld_int(ST->dtype, ST->data, offlin(ST, i));
            if (f < 0) continue;
            const int64_t src = sorted_a ? i : f / top_k;
            if (src < 0 || src >= ar) continue;
            ex[(size_t)i] = e;
            tk[(size_t)i] = src;
        }
    }

    // Bytes per activation row (for w4a4: K int4 = K / 2 bytes).
    const int64_t a_ld  = w4a4 ? a_rs / 2 : a_rs;
    const int64_t as_ld = row_stride(AS, K / 128);
    const int64_t y_ld  = row_stride(Y, N);
    const int64_t fy    = N / parts;
    const int8_t*  ap   = (const int8_t*)A->data;
    const uint8_t* ap8  = (const uint8_t*)A->data;
    const float*   asp  = (const float*)AS->data;
    uint16_t*      yp   = (uint16_t*)Y->data;
    const int64_t row_end = no_zero_tail ? std::min<int64_t>(std::max<int64_t>(row_lo, row_hi), T)
                                         : T;

    REF_PAR_FOR((row_end - row_lo) * N * K)
    for (int64_t i = row_lo; i < row_end; ++i) {
        const int64_t e = ex[(size_t)i];
        const int64_t src = tk[(size_t)i];
        uint16_t* const yrow = yp + i * y_ld;
        if (e < 0 || src < 0) {
            for (int64_t n = 0; n < N; ++n) yrow[n] = 0;
            continue;
        }
        const int64_t ne = en[(size_t)e], ke = ek[(size_t)e], fc = ne / parts;
        const uint8_t*  const wt    = (const uint8_t*)we[(size_t)e].data;
        const uint16_t* const wst   = (const uint16_t*)wse[(size_t)e].data;
        const int64_t         w_ld  = we[(size_t)e].stride[0];
        const int64_t         ws_ld = wse[(size_t)e].stride[0];
        const float*    const asr   = asp + src * as_ld;
        const int64_t         nblk  = ke / 128;
        for (int64_t pp = 0; pp < parts; ++pp) {
            for (int64_t j = 0; j < fc; ++j) {
                const int64_t wr = pp * fc + j;
                const uint8_t*  const wrow  = wt + (size_t)wr * (size_t)(w_ld / 2);
                const uint16_t* const wsrow = wst + (size_t)wr * (size_t)ws_ld;
                float acc = 0.f;
                for (int64_t b = 0; b < nblk; ++b) {
                    const int64_t k0 = b * 128;
                    float term;
                    float wscale;
                    const uint32_t ws_bits = (uint32_t)wsrow[b] << 16;
                    std::memcpy(&wscale, &ws_bits, 4);
                    if (w4a4) {
                        int32_t sub = 0;
                        for (int64_t k = 0; k < 128; ++k)
                            sub += (int32_t)w4_code(ap8 + (size_t)src * (size_t)a_ld, k0 + k)
                                 * (int32_t)w4_code(wrow, k0 + k);
                        term = (float)sub * asr[b] * wscale;
                    } else if (e4m3) {
                        float dot = 0.f;
                        const uint8_t* const arow8 = ap8 + (size_t)src * (size_t)a_ld + k0;
                        for (int64_t k = 0; k < 128; ++k)
                            dot += fp8e4m3_lut(arow8[k]) * w4_code(wrow, k0 + k);
                        term = dot * asr[b] * wscale;
                    } else {
                        int32_t sub = 0;
                        const int8_t* const arow8 = ap + (size_t)src * (size_t)a_ld + k0;
                        for (int64_t k = 0; k < 128; ++k)
                            sub += (int32_t)arow8[k] * (int32_t)w4_code(wrow, k0 + k);
                        term = (float)sub * asr[b] * wscale;
                    }
                    acc += term;
                }
                yrow[pp * fy + j] = f32_to_bf16(acc);
            }
            for (int64_t j = fc; j < fy; ++j) yrow[pp * fy + j] = 0;
        }
    }
    return RAD_OK;
}

int ref_moe_gemm_w4a8(const RadArgs* a, RadStream) { return moe_gemm_w4_impl(a, false); }
int ref_moe_gemm_w4a4(const RadArgs* a, RadStream) { return moe_gemm_w4_impl(a, true); }

/* ------------------------------------------------------------------ moe_gather */
/* y[t] = sum over the token's slots of expert_w[t, j] * y_expert[position of (t, j)].
 *
 * Summation is in ascending slot j; walking the expert-sorted rows would sum in expert-id order and
 * differ in the last bits.
 *
 * The inverse permutation is rebuilt per block of tokens into a fixed stack array, one pass over
 * sorted_tok per block, so the op needs no scratch or allocation. */
int ref_moe_gather(const RadArgs* a, RadStream) {
    /* Operands are positional: an absent shared pair is two null slots, which `have` would
     * refuse. */
    if (!a || !a->t || a->n_t < 6) return RAD_E_INVAL;
    const RadTensor *ye = &a->t[0], *ew = &a->t[1], *sorted = &a->t[2], *Y = &a->t[5];
    if (!ye->data || !ew->data || !sorted->data || !Y->data) return RAD_E_INVAL;
    /* The shared arm, folded: y = bf16(shared * act(gate)) + bf16(gathered). A pair or neither. */
    const RadTensor *sh = t_in(a, 3), *sg = t_in(a, 4);
    if ((sh != nullptr) != (sg != nullptr)) return RAD_E_INVAL;
    const char* const act = p_str(a, "act", "none");
    const bool sig = act && !std::strcmp(act, "sigmoid");
    if (sh && act && std::strcmp(act, "sigmoid") && std::strcmp(act, "none")) return RAD_E_INVAL;
    const int64_t n = p_int(a, "n", 0);
    const int64_t top_k = p_int(a, "top_k", 1);
    if (n <= 0 || top_k <= 0) return RAD_E_SHAPE;
    const int64_t M = numel(Y) / n;
    const int64_t T = M * top_k;
    if (M <= 0 || numel(sorted) < T || numel(ew) < T || numel(ye) < T * n) return RAD_E_SHAPE;
    if (sh && (numel(sh) < M * n || numel(sg) < M)) return RAD_E_SHAPE;

    std::vector<int32_t> inv((size_t)T, -1);
    for (int64_t i = 0; i < T; ++i) {
        const int64_t f = ld_int(sorted->dtype, sorted->data, offlin(sorted, i));
        if (f >= 0 && f < T) inv[(size_t)f] = (int32_t)i;
    }

    const int64_t ye_rs = row_stride(ye, n);
    const int64_t ye_cs = laststride(ye);
    const int64_t y_rs  = row_stride(Y, n);
    const int64_t y_cs  = laststride(Y);

    REF_PAR_FOR(T * n)
    for (int64_t t = 0; t < M; ++t) {
        float gate = 0.0f;
        if (sh) {
            const float v0 = ldt(sg, offlin(sg, t));
            gate = sig ? act_sigmoid(v0) : v0;
        }
        for (int64_t c = 0; c < n; ++c) {
            float acc = 0.0f;
            for (int64_t j = 0; j < top_k; ++j) {
                const int32_t i = inv[(size_t)(t * top_k + j)];
                if (i < 0) continue;
                acc += ldt(ew, rowoff(ew, t, top_k) + j * laststride(ew)) *
                       ldt(ye, (int64_t)i * ye_rs + c * ye_cs);
            }
            const int64_t yo = t * y_rs + c * y_cs;
            /* The stores round as the unfused pair does: the gather's result and scale_rows'
             * product are each rounded, then their sum. */
            stt(Y, yo, acc);
            if (!sh) continue;
            const float g = ldt(Y, yo);
            stt(Y, yo, ldt(sh, rowoff(sh, t, n) + c * laststride(sh)) * gate);
            stt(Y, yo, ldt(Y, yo) + g);
        }
    }
    return RAD_OK;
}

/* One step of a selection sort over `n` candidates: the unused one with the largest value, ties to
 * the lower id, skipping pads (id < 0) and NaNs. Returns its index, or -1 when none is left. */
template <class Id, class Val>
static int64_t next_best(int64_t n, const Id& id, const Val& val,
                         const std::vector<unsigned char>& used) {
    int64_t best = -1;
    for (int64_t c = 0; c < n; ++c) {
        if (used[(size_t)c] || id(c) < 0) continue;
        const float v = val(c);
        if (std::isnan(v)) continue;
        if (best < 0 || v > val(best) || (v == val(best) && id(c) < id(best))) best = c;
    }
    return best;
}

/* ------------------------------------------------------------------ row_topk */
/* Exact per-row top-R, descending, ties to the lower column: the router's selection without the
 * softmax, for drafter candidate sets and speculative trees. */
int ref_row_topk(const RadArgs* a, RadStream) {
    if (!have(a, 3)) return RAD_E_INVAL;
    const RadTensor *x = &a->t[0], *idx = &a->t[1], *val = &a->t[2];
    /* Vocab-parallel form: `vocab_off` shifts reported columns to global ids; `pairs` is the
     * [M, R, 2] plane an all_gather moves (int32 id bits in the first float slot, then the value).
     * Both absent is the single-rank top-R. */
    const RadTensor* pairs = t_in(a, 3);
    /* `ids`: column c reports ids[c] (a shortlist head's token ids) in place of c + vocab_off. */
    const RadTensor* ids = t_in(a, 4);
    const int64_t off = p_int(a, "vocab_off", 0);
    const int64_t N = p_int(a, "N", x->rank >= 2 ? x->shape[x->rank - 1] : 0);
    const int64_t R = p_int(a, "R", 1);
    if (N <= 0 || R <= 0) return RAD_E_SHAPE;
    const int64_t M = numel(x) / N;
    if (M <= 0 || numel(idx) < M * R || numel(val) < M * R) return RAD_E_SHAPE;
    if (pairs && (pairs->dtype != RAD_F32 || numel(pairs) < M * R * 2)) return RAD_E_SHAPE;
    if (ids && (ids->dtype != RAD_I32 || numel(ids) < N || laststride(ids) != 1))
        return RAD_E_SHAPE;
    const int32_t* const tab = ids ? (const int32_t*)ids->data : nullptr;

    REF_PAR_FOR(M * N * R)
    for (int64_t m = 0; m < M; ++m) {
        const int64_t xb = rowoff(x, m, N), xs = laststride(x);
        float pv = INFINITY;
        int64_t pi = -1;
        for (int64_t r = 0; r < R; ++r) {
            const bool ok = topk_next(x, xb, xs, N, &pv, &pi);
            const int64_t id = !ok ? -1 : tab ? (int64_t)tab[pi] : pi + off;
            st_int(idx->dtype, idx->data, rowoff(idx, m, R) + r * laststride(idx), id);
            stt(val, rowoff(val, m, R) + r * laststride(val), ok ? pv : -INFINITY);
            if (pairs) {
                float* const q = (float*)pairs->data + (m * R + r) * 2;
                const int32_t i32 = (int32_t)id;
                std::memcpy(q, &i32, sizeof i32);
                q[1] = ok ? pv : -INFINITY;
            }
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ row_topk_merge */
/* The other half of the vocab-parallel top-R: the R largest of world_size gathered per-rank
 * candidate sets, in the single-rank path's descending (idx, val) form.
 *
 * Ties break on the lower id, matching a dense top-R over the whole vocabulary; rank order would
 * disagree when two shards hold the same logit.
 *
 * An unfilled slot carries id -1 and is dropped; -inf cannot be the sentinel, since masked logits
 * legitimately take it. */
int ref_row_topk_merge(const RadArgs* a, RadStream) {
    if (!have(a, 3)) return RAD_E_INVAL;
    const RadTensor *g = &a->t[0], *idx = &a->t[1], *val = &a->t[2];
    const int64_t R = p_int(a, "R", 1);
    const int64_t W = p_int(a, "world_size", 1);
    if (R <= 0 || W <= 0) return RAD_E_SHAPE;
    /* Rows come from the operand; `M` is a band ceiling (see band_rows). */
    const int64_t M = numel(g) / (W * R * 2);
    if (M <= 0) return RAD_E_SHAPE;
    if (g->dtype != RAD_F32 || numel(g) < M * W * R * 2) return RAD_E_SHAPE;
    if (numel(idx) < M * R || numel(val) < M * R) return RAD_E_SHAPE;

    REF_PAR_FOR(M * W * R * R)
    for (int64_t m = 0; m < M; ++m) {
        const float* const row = (const float*)g->data + m * W * R * 2;
        auto id = [&](int64_t c) {
            int32_t v;
            std::memcpy(&v, row + c * 2, sizeof v);
            return v;
        };
        auto value = [&](int64_t c) { return row[c * 2 + 1]; };
        /* Selection sort over W*R entries (32 at world 2, R 16). */
        std::vector<unsigned char> used((size_t)(W * R), 0);
        for (int64_t r = 0; r < R; ++r) {
            const int64_t best = next_best(W * R, id, value, used);
            if (best >= 0) used[(size_t)best] = 1;
            st_int(idx->dtype, idx->data, rowoff(idx, m, R) + r * laststride(idx),
                   best >= 0 ? (int64_t)id(best) : -1);
            stt(val, rowoff(val, m, R) + r * laststride(val), best >= 0 ? value(best) : -INFINITY);
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ pair_argmax */
/* The top-1 of a gathered pair plane as a proposal: one id per row at the output's pitch, so a
 * block drafter's per-position picks land contiguous in the token buffer it verifies. `pairs` holds
 * `n` (int32 id, f32 value) pairs per row, a negative id being a pad; largest value wins, ties to
 * the lower id, matching an argmax over the unsharded row.
 *
 * Not row_topk_merge with R = 1: a rank sending R = 1 sends 8 bytes, which a row-interleaved
 * all_gather of 16-byte words cannot carry, so ranks send R >= 2 and this takes the top-1 of all
 * `n`. A row with no valid pair writes -1 and -inf. `val` is optional. */
int ref_pair_argmax(const RadArgs* a, RadStream) {
    if (!have(a, 2)) return RAD_E_INVAL;
    const RadTensor *p = &a->t[0], *idx = &a->t[1];
    const RadTensor* val = t_in(a, 2);
    const int64_t n = p_int(a, "n", 0);
    if (n <= 0) return RAD_E_SHAPE;
    if (p->dtype != RAD_F32) return RAD_E_DTYPE;   /* the id is carried by bit pattern */
    /* Rows come from the operand; `M` is a band ceiling. */
    const int64_t M = numel(p) / (n * 2);
    if (M <= 0 || numel(idx) < M || (val && numel(val) < M)) return RAD_E_SHAPE;
    const float* const pf = (const float*)p->data;

    REF_PAR_FOR(M * n)
    for (int64_t m = 0; m < M; ++m) {
        int32_t bid = -1;
        float   bv  = -INFINITY;
        for (int64_t j = 0; j < n; ++j) {
            int32_t id;
            std::memcpy(&id, pf + offlin(p, (m * n + j) * 2), sizeof id);
            if (id < 0) continue;                          /* a pad, not a candidate */
            const float v = pf[offlin(p, (m * n + j) * 2 + 1)];
            if (std::isnan(v)) continue;
            if (bid < 0 || v > bv || (v == bv && id < bid)) { bid = id; bv = v; }
        }
        st_int(idx->dtype, idx->data, offlin(idx, m), bid);
        if (val) stt(val, offlin(val, m), bv);
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ logit_rerank */
/* Rescore R candidates per row exactly against the full-precision head.
 *
 * A speculative draft head may be coarse (the target verifies every proposal, so a worse draft
 * costs only acceptance), but a heavily quantised head often disagrees with the exact one on the
 * top-1. Rescoring its top few candidates against the exact weight recovers most of that, reading
 * R rows of the head instead of all of it.
 *
 * `vocab_off` is the shard's first column; ids are global, as row_topk reports and row_topk_merge
 * consumes them. A candidate outside this rank's rows becomes a pad.
 *
 * Output order matches row_topk: descending value, ties to the lower id, so the downstream merge
 * resolves ties consistently. Pads sort last with id -1. */
int ref_logit_rerank(const RadArgs* a, RadStream) {
    if (!have(a, 5)) return RAD_E_INVAL;
    const RadTensor *x = &a->t[0], *w = &a->t[1], *in = &a->t[2];
    const RadTensor *idx = &a->t[3], *val = &a->t[4];
    const RadTensor *pairs = (a->n_t > 5 && a->t[5].data) ? &a->t[5] : nullptr;
    const int64_t R    = p_int(a, "R", 1);
    const int64_t K    = p_int(a, "n_embd", 0);
    const int64_t NV   = p_int(a, "n_vocab", 0);
    const int64_t voff = p_int(a, "vocab_off", 0);
    if (R <= 0 || K <= 0 || NV <= 0) return RAD_E_SHAPE;
    /* Rows come from the operand; `M` is a band ceiling. */
    const int64_t M = numel(x) / K;
    if (M <= 0 || numel(in) < M * R) return RAD_E_SHAPE;
    if (numel(idx) < M * R || numel(val) < M * R) return RAD_E_SHAPE;
    /* A head of codes and scale (ref_planes.h) is read element by element as the core's decoder
     * gives it, so its scores are those of the decoded f32 head. */
    ScaledRows sr;
    const bool joined = is_joined(w);
    if (joined) RAD_REF_TRY(scaled_rows(w, NV, K, &sr));
    else if (numel(w) < NV * K) return RAD_E_SHAPE;
    /* The pair plane is f32 words, ids carried by bit pattern, as row_topk writes it. */
    if (pairs && (pairs->dtype != RAD_F32 || numel(pairs) < M * R * 2)) return RAD_E_SHAPE;
    const int64_t ws = laststride(w);

    REF_PAR_FOR(M * R * K)
    for (int64_t m = 0; m < M; ++m) {
        std::vector<int32_t> id((size_t)R);
        std::vector<float>   sc((size_t)R);
        for (int64_t r = 0; r < R; ++r) {
            const int64_t g = ld_int(in->dtype, in->data, rowoff(in, m, R) + r * laststride(in));
            const int64_t local = g - voff;
            if (g < 0 || local < 0 || local >= NV) {
                id[(size_t)r] = -1;
                sc[(size_t)r] = -INFINITY;
                continue;
            }
            double acc = 0.0;                       /* summed in double, in k order */
            const int64_t wb = joined ? 0 : rowoff(w, local, K);
            for (int64_t k = 0; k < K; ++k)
                acc += (double)ldt(x, rowoff(x, m, K) + k * laststride(x)) *
                       (double)(joined ? sr.at(local, k) : ldt(w, wb + k * ws));
            id[(size_t)r] = (int32_t)g;
            sc[(size_t)r] = (float)acc;
        }
        std::vector<unsigned char> used((size_t)R, 0);
        for (int64_t o = 0; o < R; ++o) {
            const int64_t best = next_best(R, [&](int64_t c) { return id[(size_t)c]; },
                                           [&](int64_t c) { return sc[(size_t)c]; }, used);
            const int32_t oid = best >= 0 ? id[(size_t)best] : -1;
            const float   ov  = best >= 0 ? sc[(size_t)best] : -INFINITY;
            if (best >= 0) used[(size_t)best] = 1;
            st_int(idx->dtype, idx->data, rowoff(idx, m, R) + o * laststride(idx), (int64_t)oid);
            stt(val, rowoff(val, m, R) + o * laststride(val), ov);
            if (pairs) {
                float* p = (float*)pairs->data + (m * R + o) * 2;
                std::memcpy(p, &oid, sizeof oid);
                p[1] = ov;
            }
        }
    }
    return RAD_OK;
}

int ref_moe_gemm_q_sparse6(const RadArgs* a, RadStream) { return moe_gemm_impl(a, true, 1); }
