/* rad_block_vision.h -- NemoChonk's Pixtral vision tower and projector, Mistral-native names, BF16.
 *
 * The math is the MistralLarge5 specification(vLLM's pixtral.py, the ML5/Pixtral path); the
 * structure is arch/nemotron35_embed/pixtral.h's (), re-spelt for the
 * consolidated checkpoint:
 *
 *   x   = patches @ patch_conv^T                         [N, 3*14*14] -> [N, 2048], no bias
 *   x   = RMSNorm(x; ln_pre, 1e-5)
 *   30 x  h = x + wo . attn(rope2d(wq . n), rope2d(wk . n), wv . n),  n = RMSNorm(x; attention_norm)
 *         x = h + w2 . (silu(w1 . m) * (w3 . m)),                      m = RMSNorm(h; ffn_norm)
 *   z   = RMSNorm(x; pre_mm_projector_norm, text rms_norm_eps)
 *   c   = pixtral_merge(z)                               each 2 x 2 block, (channel, dy, dx) columns
 *   M   = patch_merger.merging_layer . c                 8192 -> 2048, no bias
 *   E   = w_out . gelu_tanh(w_in . M)                    2048 -> 3072 -> 3072, no bias
 *
 * Attention is bidirectional within one image, 16 heads x 128, scale 1/sqrt(128).
 *
 * THE ROTARY'S PAIRS. Mistral's consolidated wq/wk pair adjacent head dimensions (2i, 2i + 1) and
 * turn pair i by angle[i]: i < 32 by the patch row at theta^(-4i/128), i >= 32 by the column at
 * theta^(-(4(i-32)+2)/128) (pix:964-1020). The `pixtral_rope` op is Transformers' rotate-half form:
 * it pairs (i, i + 64) at exactly those angles. So q's and k's rows are permuted within each head
 * at convert time -- dimension 2i goes to i, 2i + 1 to i + 64 -- one RAD_MAP_ROWS piece a row (the
 * permutation HF's convert_pixtral script applies). Applied to both q and k it leaves every q . k
 * unchanged; v is stored as is. The rotation itself rounds as the op does (bf16 cos/sin and
 * products, Transformers' arithmetic) rather than vLLM's single fp32 rounding; that is within bf16
 * noise and is what tests/mistrallarge5_vision_test.cpp measures against the fp32 reference.
 *
 * WHAT IT READS FROM THE METADATA. params.json's `vision_encoder` block, flattened by
 * meta_from_params_json (core/format/checkpoint.cpp): hidden_size, num_hidden_layers,
 * num_attention_heads, intermediate_size, patch_size, image_size, num_channels, rope_theta,
 * spatial_merge_size, mm_projector_id, add_pre_mm_projector_layer_norm, adapter_bias and
 * projector_gelu_tanh_approximate. The SiLU FFN, no biases and RMSNorm are the Pixtral encoder's
 * fixed form (pix:1078-1210); anything else the block refuses by name. */
#pragma once
#include <arch/rad_arch.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace mistrallarge5 {
using namespace rad::arch;

struct PixtralNative {
    struct Norm {
        rad_weight w = 0;
        rad_op rms = 0, gain = 0;
    };
    struct Layer {
        Norm n1, n2;
        rad_weight qkv = 0, out = 0, gu = 0, down = 0;
        rad_op project = 0, rope = 0, attn = 0, output = 0, add1 = 0;
        rad_op gate = 0, act = 0, gate_mul = 0, ffn = 0, add2 = 0;
    };
    bool on = false, gelu_tanh = true;
    int64_t P = 0, width = 0, heads = 0, hd = 0, ff = 0, depth = 0, patch_dim = 0;
    int64_t merge = 0, embd = 0, max_grid = 0;
    rad_buf x = 0, h = 0, qkv = 0, att = 0, o = 0, gu = 0, ffn = 0, packed = 0, merged = 0,
            proj = 0, out = 0;
    rad_weight patch = 0, merger = 0, linear1 = 0, linear2 = 0;
    rad_op stem = 0, pack = 0, merge_op = 0, project1 = 0, act = 0, project2 = 0;
    Norm pre, post;
    std::vector<Layer> layers;

    /* Does the checkpoint carry a tower (params.json's `vision_encoder` block)? */
    static bool present(const RadModelMeta* meta) {
        return rad_meta_geti(meta, "vision_encoder.hidden_size", 0) > 0;
    }

    /* Where q/k row `r` of the checkpoint lands: within its head, 2i -> i and 2i + 1 -> i + hd/2. */
    static int64_t rope_dst(int64_t r, int64_t head_dim) {
        const int64_t h = r / head_dim, d = r % head_dim;
        return h * head_dim + (d % 2 == 0 ? d / 2 : d / 2 + head_dim / 2);
    }

    /* The params.json contract; prints what differs. */
    static int check(const RadModelMeta* meta) {
        auto vi = [&](const char* k) {
            return rad_meta_geti(meta, (std::string("vision_encoder.") + k).c_str(), 0);
        };
        auto vs = [&](const char* k) {
            return rad_meta_gets(meta, (std::string("vision_encoder.") + k).c_str(), "");
        };
        auto truthy = [&](const char* k) {
            const char* v = vs(k);
            return !std::strcmp(v, "1") || !std::strcmp(v, "true") || !std::strcmp(v, "True");
        };
        auto falsy = [&](const char* k) {
            const char* v = vs(k);
            return !*v || !std::strcmp(v, "0") || !std::strcmp(v, "false") ||
                   !std::strcmp(v, "False");
        };
        const int64_t w = vi("hidden_size"), nh = vi("num_attention_heads");
        const double theta = rad_meta_getf(meta, "vision_encoder.rope_theta", 0.0);
        const struct {
            const char* what;
            bool ok;
        } need[] = {
            { "a patch_merge projector (vision_encoder.mm_projector_id)",
              !std::strcmp(vs("mm_projector_id"), "patch_merge") },
            { "the pre-projector RMSNorm (add_pre_mm_projector_layer_norm true)",
              truthy("add_pre_mm_projector_layer_norm") },
            { "no adapter bias", falsy("adapter_bias") },
            { "a 2 x 2 spatial merge", vi("spatial_merge_size") == 2 },
            { "3 channels", vi("num_channels") == 3 },
            { "heads of a width divisible by 4",
              w > 0 && nh > 0 && w % nh == 0 && (w / nh) % 4 == 0 },
            { "positive depth, FFN width and patch size",
              vi("num_hidden_layers") > 0 && vi("intermediate_size") > 0 && vi("patch_size") > 0 },
            { "an image_size of at least one patch", vi("image_size") >= vi("patch_size") },
            { "a finite positive rope_theta", theta > 0 && std::isfinite(theta) },
        };
        for (const auto& n : need)
            if (!n.ok) {
                fprintf(stderr, "radiance: mistrallarge5: the vision tower is served with %s, and "
                                "the checkpoint differs\n", n.what);
                return RAD_E_UNSUPPORTED;
            }
        return RAD_OK;
    }

    int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx, Names& nm,
                int64_t output_width, int first_group) {
        on = false;
        if (ctx->max_enc_patches <= 0 || !present(meta)) return RAD_OK;
        RAD_ARCH_TRY(check(meta));
        auto vi = [&](const char* k) {
            return rad_meta_geti(meta, (std::string("vision_encoder.") + k).c_str(), 0);
        };
        width = vi("hidden_size");
        heads = vi("num_attention_heads");
        ff = vi("intermediate_size");
        depth = vi("num_hidden_layers");
        const int64_t ps = vi("patch_size"), channels = vi("num_channels");
        /* max_image_size bounds the processor; image_size sizes the rotary table (pix:1288). */
        const int64_t image_size = vi("image_size");
        merge = vi("spatial_merge_size");
        embd = output_width;
        {
            const char* g = rad_meta_gets(meta, "vision_encoder.projector_gelu_tanh_approximate", "");
            gelu_tanh = !std::strcmp(g, "1") || !std::strcmp(g, "true") || !std::strcmp(g, "True");
        }
        const double theta = rad_meta_getf(meta, "vision_encoder.rope_theta", 0.0);
        /* pre_mm_projector_norm takes the text model's eps (ml5/model:1249-1252); the tower's own
         * norms are the literal 1e-5 (pix:1189-1190, 1269). */
        const double eps = meta->rms_eps;
        if (embd <= 0 || !(eps > 0) || !std::isfinite(eps)) return RAD_E_INVAL;
        hd = width / heads;
        patch_dim = channels * ps * ps;
        max_grid = image_size / ps;
        const int64_t mm = merge * merge, max_seg = ctx->max_enc_patches;
        P = max_seg;
        if (P % mm) return RAD_E_SHAPE;
        if (ctx->shape_probe) P = std::max(mm, std::min(P, ctx->max_tok) / mm * mm);
        if (P < mm) return RAD_E_INVAL;
        const int64_t R = P / mm;
        auto buf = [&](const char* name, int64_t rows, int64_t cols, uint32_t flags = 0) {
            return decl_b(b, nm.f("v.%s", name), RAD_BF16, {rows, cols}, flags);
        };
        x = buf("x", P, width);
        h = buf("h", P, width);
        qkv = buf("qkv", P, 3 * width);
        att = buf("attn", P, width);
        o = buf("o", P, width);
        gu = buf("gate_up", P, 2 * ff);
        ffn = buf("ff", P, ff);
        packed = buf("packed", R, mm * width);
        merged = buf("merged", R, width);
        proj = buf("proj", R, embd);
        out = buf("out", R, embd, RAD_BUF_PERSIST);
        auto weight = [&](const char* dest, const char* src, std::initializer_list<int64_t> shape,
                          RadWeightGroup group) {
            if (map_copy(b, dest, src) < 0) return rad_weight(0);
            return decl_w(b, dest, RAD_BF16, shape, RAD_ACCESS_PER_REQUEST, RAD_SHARD_NONE, group);
        };
        auto gemm = [&](int64_t rows, int64_t N, int64_t K, rad_weight w) {
            return RAD_OP(b, "gemm_nt",
                          RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("N", N), RAD_INT("K", K),
                                     RAD_STR("dtype", "bf16")),
                          RAD_WEIGHTS(w));
        };
        auto norm = [&](Norm& n, const char* dest, const char* src, RadWeightGroup group, double e,
                        rad_buf from, rad_buf to) {
            n.w = weight(dest, src, {width}, group);
            n.rms = rw(b,
                       RAD_OP(b, "rmsnorm_p",
                              RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("n", width),
                                         RAD_F64("eps", e), RAD_STR("dtype", "bf16")),
                              RAD_NOWEIGHTS),
                       {from}, {to});
            n.gain = rw(b,
                        RAD_OP(b, "mul_weight",
                               RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("n", width),
                                          RAD_STR("dtype", "bf16")),
                               RAD_WEIGHTS(n.w)),
                        {to}, {to});
        };
        auto add = [&] {
            return RAD_OP(
                b, "add",
                RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("n", width), RAD_STR("dtype", "bf16")),
                RAD_NOWEIGHTS);
        };
        /* q's and k's rows in the rotary's pairing (see the header), then v whole: one fused
         * [3 width, width] projection. Successive ROWS maps for one name extend it in call order. */
        std::vector<int64_t> src_row((size_t)width);
        for (int64_t r = 0; r < width; ++r) src_row[(size_t)rope_dst(r, hd)] = r;
        auto qkv_map = [&](const char* dn, const char* qn, const char* kn, const char* vn) -> int {
            for (const char* srcn : {qn, kn})
                for (int64_t r = 0; r < width; r += 8) {
                    RadNameMap mp = map_base(dn, RAD_MAP_ROWS);
                    for (int64_t k = r; k < std::min<int64_t>(r + 8, width); ++k) {
                        mp.src[mp.n_src] = srcn;
                        mp.src_index[mp.n_src] = (int)src_row[(size_t)k];
                        mp.src_rows[mp.n_src] = 1;
                        ++mp.n_src;
                    }
                    if (rad_decl_name_map(b, &mp) < 0) return RAD_E_INVAL;
                }
            return map_rows(b, dn, {{vn, 0, width}});
        };

        patch = weight(nm.f("v.patch.weight"), nm.ckpt("vision_encoder.patch_conv.weight"),
                       {width, patch_dim}, grp_model());
        stem = rw(b, gemm(P, width, patch_dim, patch), {}, {x});
        norm(pre, nm.f("v.pre.weight"), nm.ckpt("vision_encoder.ln_pre.weight"), grp_model(), 1e-5,
             x, x);
        layers.assign((size_t)depth, Layer{});
        for (int64_t i = 0; i < depth; ++i) {
            auto& l = layers[(size_t)i];
            const long long li = i;
            const auto group = grp_layer(first_group + (int)i);
            auto src = [&](const char* s) {
                return nm.ckpt("vision_encoder.transformer.layers.%lld.%s", li, s);
            };
            norm(l.n1, nm.f("v.blk.%lld.n1.weight", li), src("attention_norm.weight"), group,
                 1e-5, x, h);
            norm(l.n2, nm.f("v.blk.%lld.n2.weight", li), src("ffn_norm.weight"), group, 1e-5, x,
                 h);
            const char* qkv_name = nm.f("v.blk.%lld.qkv.weight", li);
            RAD_ARCH_TRY(qkv_map(qkv_name, src("attention.wq.weight"), src("attention.wk.weight"),
                                 src("attention.wv.weight")));
            l.qkv = decl_w(b, qkv_name, RAD_BF16, {3 * width, width}, RAD_ACCESS_PER_REQUEST,
                           RAD_SHARD_NONE, group);
            l.out = weight(nm.f("v.blk.%lld.out.weight", li), src("attention.wo.weight"),
                           {width, width}, group);
            /* w1 is the SiLU gate, w3 the up (pix:806-827: w1 -> shard 0 of gate_up_proj). */
            const char* gu_name = nm.f("v.blk.%lld.gate_up.weight", li);
            RAD_ARCH_TRY(map_concat(b, gu_name,
                                    {src("feed_forward.w1.weight"), src("feed_forward.w3.weight")},
                                    0));
            l.gu = decl_w(b, gu_name, RAD_BF16, {2 * ff, width}, RAD_ACCESS_PER_REQUEST,
                          RAD_SHARD_NONE, group);
            l.down = weight(nm.f("v.blk.%lld.down.weight", li), src("feed_forward.w2.weight"),
                            {width, ff}, group);
            if (!l.qkv || !l.out || !l.gu || !l.down) return RAD_E_INVAL;
            l.project = rw(b, gemm(P, 3 * width, width, l.qkv), {h}, {qkv});
            l.rope = rw(b,
                        RAD_OP(b, "pixtral_rope",
                               RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("head_dim", hd),
                                          RAD_INT("n_head", heads), RAD_F64("theta", theta),
                                          RAD_STR("dtype", "bf16")),
                               RAD_NOWEIGHTS),
                        {qkv}, {qkv});
            l.attn = rw(
                b,
                RAD_OP(b, "embed_attn",
                       RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("head_dim", hd), RAD_INT("gqa", 1),
                                  RAD_INT("causal", 0), RAD_INT("max_seqlen", max_seg),
                                  RAD_F64("scale", 1 / std::sqrt((double)hd)),
                                  RAD_STR("dtype", "bf16")),
                       RAD_NOWEIGHTS),
                {qkv}, {att});
            l.output = rw(b, gemm(P, width, width, l.out), {att}, {o});
            l.add1 = rw(b, add(), {x, o}, {x});
            l.gate = rw(b, gemm(P, 2 * ff, width, l.gu), {h}, {gu});
            l.act = rw(
                b,
                RAD_OP(b, "silu",
                       RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("n", ff), RAD_STR("dtype", "bf16")),
                       RAD_NOWEIGHTS),
                {gu}, {gu});
            l.gate_mul = rw(
                b,
                RAD_OP(b, "mul",
                       RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("n", ff), RAD_STR("dtype", "bf16")),
                       RAD_NOWEIGHTS),
                {gu}, {ffn});
            l.ffn = rw(b, gemm(P, width, ff, l.down), {ffn}, {o});
            l.add2 = rw(b, add(), {x, o}, {x});
        }
        norm(post, nm.f("v.post.weight"), nm.ckpt("pre_mm_projector_norm.weight"), grp_model(),
             eps, x, h);
        merger = weight(nm.f("v.merger.weight"), nm.ckpt("patch_merger.merging_layer.weight"),
                        {width, mm * width}, grp_model());
        linear1 = weight(nm.f("v.linear1.weight"), nm.ckpt("vision_language_adapter.w_in.weight"),
                         {embd, width}, grp_model());
        linear2 = weight(nm.f("v.linear2.weight"), nm.ckpt("vision_language_adapter.w_out.weight"),
                         {embd, embd}, grp_model());
        if (!patch || !pre.w || !post.w || !merger || !linear1 || !linear2) return RAD_E_INVAL;
        /* pixtral_merge's (channel, dy, dx) columns are F.unfold's order (pix:1496-1522). */
        pack = rw(b,
                  RAD_OP(b, "pixtral_merge",
                         RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("n", width),
                                    RAD_INT("merge", merge), RAD_STR("dtype", "bf16")),
                         RAD_NOWEIGHTS),
                  {h}, {packed});
        merge_op = rw(b, gemm(R, width, mm * width, merger), {packed}, {merged});
        project1 = rw(b, gemm(R, embd, width, linear1), {merged}, {proj});
        act = rw(b,
                 RAD_OP(b, gelu_tanh ? "gelu_tanh" : "gelu",
                        RAD_PARAMS(RAD_RANGE("M", 1, R), RAD_INT("n", embd),
                                   RAD_STR("dtype", "bf16")),
                        RAD_NOWEIGHTS),
                 {proj}, {proj});
        project2 = rw(b, gemm(R, embd, embd, linear2), {proj}, {out});
        /* The tower is served as stored (BF16); a recipe that re-encodes it is refused. */
        const RadEncoding plain = rad_enc_plain(RAD_BF16);
        auto bf16_only = [&](const char* name) -> int {
            RadEncoding enc{};
            const int rc = rad_weight_encoding(b, name, &enc, nullptr, nullptr);
            if (rc == RAD_E_NOTFOUND) return RAD_OK;
            if (rc < 0) return rc;
            if (rad_enc_equal(&enc, &plain)) return RAD_OK;
            fprintf(stderr, "radiance: mistrallarge5: the vision tower is served as stored "
                            "(BF16); '%s' is re-encoded\n", name);
            return RAD_E_UNSUPPORTED;
        };
        for (const char* name : {"patch", "pre", "post", "merger", "linear1", "linear2"})
            RAD_ARCH_TRY(bf16_only(nm.f("v.%s.weight", name)));
        for (int64_t i = 0; i < depth; ++i)
            for (const char* name : {"n1", "n2", "qkv", "out", "gate_up", "down"})
                RAD_ARCH_TRY(bf16_only(nm.f("v.blk.%lld.%s.weight", (long long)i, name)));
        if (!ctx->shape_probe) {
            RadEncoderDecl e{};
            e.name = "vision";
            e.modalities = RAD_MM_IMAGE;
            e.patch_dim = patch_dim;
            e.merge = mm;
            e.max_patches = P;
            e.n_embd = embd;
            e.out = out;
            RAD_ARCH_TRY(rad_declare_encoder(b, &e));
        }
        on = true;
        return RAD_OK;
    }

    void step(RadCtx* c, const RadBatch* batch) const {
        const int64_t n = batch->enc_n_patch, s = batch->enc_n_seg, mm = merge * merge;
        if (!on || batch->enc != RAD_MM_IMAGE || n <= 0 || n > P || n % mm || s <= 0 ||
            s > n / mm || batch->enc_max_seg <= 0 || batch->enc_max_seg > P || !batch->enc_pixels ||
            !batch->enc_coord || !batch->enc_cu || !batch->enc_seg_h || !batch->enc_seg_w) {
            rad_step_fail(c, "mistrallarge5: invalid Pixtral encoder pass");
            return;
        }
        int64_t total = 0;
        for (int64_t i = 0; i < s; ++i) {
            const int64_t hh = batch->enc_seg_h[i], ww = batch->enc_seg_w[i];
            if (hh <= 0 || ww <= 0 || hh % merge || ww % merge || hh > max_grid || ww > max_grid ||
                hh * ww > batch->enc_max_seg || hh * ww > n - total) {
                rad_step_fail(c, "mistrallarge5: Pixtral expects complete even raster grids");
                return;
            }
            total += hh * ww;
        }
        if (total != n) {
            rad_step_fail(c, "mistrallarge5: Pixtral grid sizes disagree with patches");
            return;
        }
        const int64_t r = n / mm;
        const auto coord = praw2(batch->enc_coord, RAD_I32, 2, n),
                   cu = praw(batch->enc_cu, RAD_I32, s + 1);
        auto norm = [&](const Norm& nrm, rad_buf from, rad_buf to) {
            RAD_ISSUE_N(c, nrm.rms, n, brows(from, n), brows(to, n));
            RAD_ISSUE_N(c, nrm.gain, n, brows(to, n), RAD_W(nrm.w), brows(to, n));
        };
        RAD_ISSUE_N(c, stem, n, praw2(batch->enc_pixels, RAD_BF16, n, patch_dim), RAD_W(patch),
                    brows(x, n));
        norm(pre, x, x);
        for (const auto& l : layers) {
            norm(l.n1, x, h);
            RAD_ISSUE_N(c, l.project, n, brows(h, n), RAD_W(l.qkv), brows(qkv, n));
            RAD_ISSUE_N(c, l.rope, n, brows(qkv, n), coord);
            RAD_ISSUE_N(c, l.attn, n, bcol(qkv, 0, width, n), bcol(qkv, width, width, n),
                        bcol(qkv, 2 * width, width, n), cu, brows(att, n));
            RAD_ISSUE_N(c, l.output, n, brows(att, n), RAD_W(l.out), brows(o, n));
            RAD_ISSUE_N(c, l.add1, n, brows(x, n), brows(o, n), brows(x, n));
            norm(l.n2, x, h);
            RAD_ISSUE_N(c, l.gate, n, brows(h, n), RAD_W(l.gu), brows(gu, n));
            RAD_ISSUE_N(c, l.act, n, bcol(gu, 0, ff, n), bcol(gu, 0, ff, n));
            RAD_ISSUE_N(c, l.gate_mul, n, bcol(gu, 0, ff, n), bcol(gu, ff, ff, n), brows(ffn, n));
            RAD_ISSUE_N(c, l.ffn, n, brows(ffn, n), RAD_W(l.down), brows(o, n));
            RAD_ISSUE_N(c, l.add2, n, brows(x, n), brows(o, n), brows(x, n));
        }
        norm(post, x, h);
        RAD_ISSUE_N(c, pack, n, brows(h, n), praw2(batch->enc_coord, RAD_I32, 4, n),
                    brows(packed, r));
        RAD_ISSUE_N(c, merge_op, r, brows(packed, r), RAD_W(merger), brows(merged, r));
        RAD_ISSUE_N(c, project1, r, brows(merged, r), RAD_W(linear1), brows(proj, r));
        RAD_ISSUE_N(c, act, r, brows(proj, r), brows(proj, r));
        RAD_ISSUE_N(c, project2, r, brows(proj, r), RAD_W(linear2), brows(out, r));
    }
};

/* The scatter of a pass's image rows (RadBatch::mm_rows/mm_embd) over the [IMG] placeholders'
 * embeddings in `dst`, issued after the lookup and before its exact all-reduce (rank 0 carries
 * the rows, the others zeros). One per embedding lookup: the trunk's, and the MTP head's, which
 * the reference also merges (nvidia/mtp.py:375-387 `_merge_multimodal_embeddings`); a draft
 * history pass gets its rows shifted with its tokens (rad_runtime.h, n_mm_rows). */
struct ImageRows {
    rad_op  op = 0;
    rad_buf dst = 0;

    int declare(RadBuilder* b, int64_t max_tok, int64_t width, rad_buf into) {
        dst = into;
        op = rw(b,
                RAD_OP(b, "scatter_rows",
                       RAD_PARAMS(RAD_RANGE("M", 1, max_tok), RAD_INT("n", width),
                                  RAD_STR("dtype", "bf16")),
                       RAD_NOWEIGHTS),
                { dst }, { dst });
        return op ? RAD_OK : RAD_E_INVAL;
    }
    /* Whether this pass's rows can be served: a count in [0, T], and data when non-zero. */
    bool ok(const RadBatch* batch, int64_t T) const {
        const int64_t n = batch->n_mm_rows;
        return n >= 0 && n <= T && (!n || (op && batch->mm_rows && batch->mm_embd));
    }
    void step(RadCtx* c, const RadBatch* batch, int64_t T, int64_t width) const {
        const int64_t n = batch->n_mm_rows;
        if (!n) return;
        RAD_ISSUE_N(c, op, n, praw2(batch->mm_embd, RAD_BF16, n, width),
                    praw(batch->mm_rows, RAD_I32, n), brows(dst, T));
    }
};
}  // namespace mistrallarge5
