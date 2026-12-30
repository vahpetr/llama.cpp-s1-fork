/* rad_vae2d.h -- an image VAE (encoder or decoder) as a recorded list of ops over NHWC images.
 *
 * Image size varies per request, so a VAE's ops are declared once for the largest image and issued
 * with each pass's extents (`Vae::issue`). Qwen-Image 2.1's residual Wan-2.2 VAE, Qwen-Image's
 * and Krea 2's Wan-2.1 one and FLUX's GroupNorm one are each a few lines of `conv`, `norm`,
 * `resblock` and `attention` calls in their plugin.
 */
#pragma once
#include <arch/rad_arch.h>
#include <arch/rad_dit_common.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <utility>
#include <vector>

namespace rad {
namespace arch {

/* ================================================================== the VAE as a recorded graph
 *
 * Image size varies per request, so the VAE's ops are declared once for the largest image and
 * issued with the actual extents: every image operand is a raw [height, width * channels] view of
 * its buffer (docs/OPS.md, "Image generation"), with extents from the pass's picture size and the
 * stage's scale. `Vae` records each op with what it needs to rebuild its operands, so declare()
 * and step() walk the same list.
 *
 * Every output is its own buffer, sized for its stage; the planner shares storage between those
 * whose lives do not overlap, and no buffer is reused by hand. This is sound because ops are issued
 * in declaration order. */
struct VImg {
    rad_buf buf = 0;
    int64_t ch = 0;
    int     lvl = 0;   /* the side is the pass's base side times 2^lvl (decoder) or / 2^lvl (encoder) */
};

struct VOp {
    enum Kind { CONV, NORM, ADD, D2S, S2D, ATTN, GNORM, LIN } kind = CONV;
    rad_op     op = 0;
    VImg       x{}, y{}, z{};     /* inputs x (and z for ADD), output y */
    rad_weight w = 0, b = 0;
    int        k = 1, up = 1, stride = 1;
    int64_t    qkv_ch = 0;        /* ATTN: x is the [*, 3C] qkv rows, y the [*, C] output */
};

/* What a checkpoint stores a VAE's convolutions as. */
enum VaeConvForm {
    VAE_CONV_2D,       /* [cout, cin, k, k] */
    VAE_CONV_CAUSAL,   /* a causal 3-D convolution [cout, cin, kt, k, k], run on one frame: its
                        * last temporal tap (RAD_MAP_TAP) */
};

struct Vae {
    std::vector<VOp> ops;
    Names*      nm = nullptr;
    RadBuilder* b = nullptr;
    const char* scope = "";      /* "dec" or "enc" */
    bool        down = false;    /* an encoder: a level halves the side */
    int64_t     base_px = 0;     /* pixels at level 0, the largest any pass hands it */
    int         n_buf = 0;
    int         first_group = 0;
    /* The banded tail. From op `band_from` on, every output pixel reads a bounded window of rows
     * (3x3 convolutions, nearest upsampling, per-pixel norms and adds, depth-to-space shortcuts),
     * so a rank can run the tail on its band of level-0 rows plus `halo` rows per side and get its
     * band's pixels bit for bit: rows spoiled by a conv's zero padding at the band edge never reach
     * the band. The ops before it include the mid-block's attention, which reads every pixel, and
     * run whole; `whole` holds their outputs, read by the tail at the band's row offset. -1: no
     * tail. */
    int                  band_from = -1;
    int64_t              halo = 0;
    std::vector<rad_buf> whole;
    VaeConvForm          form = VAE_CONV_2D;
    bool                 round_norm_length = false;
    /* group_norm's statistics scratch, one for every GroupNorm op (they run one after another). */
    rad_buf              gn_stats = 0;
    /* The declared name of the weight read from checkpoint tensor `src`, for a plugin whose
     * containers already hold these weights under names of its own; unset, the declared name is
     * the checkpoint's. */
    std::function<const char*(const char* src)> declared_as;

    int64_t px_at(int lvl) const {
        int64_t p = base_px;
        for (int i = 0; i < lvl; ++i) p = down ? (p + 3) / 4 : p * 4;
        return p;
    }
    VImg img(int64_t ch, int lvl) {
        VImg v;
        v.ch = ch;
        v.lvl = lvl;
        v.buf = decl_b(b, nm->f("%s.t%d", scope, n_buf++), RAD_BF16, { px_at(lvl), ch });
        return v;
    }
    rad_weight wt(const char* name, const char* src, std::initializer_list<int64_t> shape,
                  bool tap = false) {
        if (declared_as) name = declared_as(src);
        if (!name) return 0;
        if ((tap ? map_tap(b, name, src, 2, -1) : map_copy(b, name, src)) < 0) return 0;
        return decl_w(b, name, RAD_BF16, shape, RAD_ACCESS_PER_REQUEST, RAD_SHARD_NONE,
                      grp_layer(first_group));
    }

    /* y = conv(x): k x k, stride, `up` 2 reads x upsampled, `pad` same or down.
     * A spatial weight has no time dimension, even in a causal VAE. */
    VImg conv(const VImg& x, int64_t cout, int k, int stride, int up, const char* pad,
              const char* ckpt, bool spatial_weight = false) {
        VOp o;
        o.kind = VOp::CONV;
        o.x = x;
        o.up = up;
        o.stride = stride;
        int lvl = x.lvl;
        if (up == 2) lvl = down ? lvl - 1 : lvl + 1;
        if (stride == 2) lvl = down ? lvl + 1 : lvl - 1;
        o.y = img(cout, lvl);
        o.k = k;
        o.w = wt(nm->f("%s.weight", ckpt), nm->ckpt("%s.weight", ckpt), { cout, x.ch, k, k },
                 form == VAE_CONV_CAUSAL && !spatial_weight);
        o.b = wt(nm->f("%s.bias", ckpt), nm->ckpt("%s.bias", ckpt), { cout });
        o.op = RAD_OP(b, "conv2d_nhwc",
                      RAD_PARAMS(RAD_RANGE("M", 1, px_at(lvl)), RAD_INT("cin", x.ch),
                                 RAD_INT("cout", cout), RAD_INT("k", k),
                                 RAD_INT("stride", stride), RAD_STR("pad", pad),
                                 RAD_INT("up", up), RAD_STR("dtype", "bf16")),
                      RAD_WEIGHTS(o.w, o.b));
        /* An input with no buffer is the picture the pass staged, read where it lies. */
        if (x.buf) rw(b, o.op, { x.buf }, { o.y.buf });
        else       rw(b, o.op, {}, { o.y.buf });
        ops.push_back(o);
        return o.y;
    }
    /* The channel norm, `silu` or not. `gamma` is [C, 1, 1(, 1)] in the checkpoint. */
    VImg norm(const VImg& x, bool silu, const char* ckpt, int gamma_rank) {
        VOp o;
        o.kind = VOp::NORM;
        o.x = x;
        o.y = img(x.ch, x.lvl);
        const char* dn = nm->f("%s.gamma", ckpt);
        if (map_copy(b, dn, nm->ckpt("%s.gamma", ckpt)) < 0) return VImg{};
        o.w = gamma_rank == 4
                ? decl_w(b, dn, RAD_BF16, { x.ch, 1, 1, 1 }, RAD_ACCESS_PER_REQUEST, RAD_SHARD_NONE, grp_layer(first_group))
                : decl_w(b, dn, RAD_BF16, { x.ch, 1, 1 }, RAD_ACCESS_PER_REQUEST, RAD_SHARD_NONE, grp_layer(first_group));
        o.op = rw(b, RAD_OP(b, "l2norm_chan",
                            RAD_PARAMS(RAD_RANGE("M", 1, px_at(x.lvl)), RAD_INT("n", x.ch),
                                       RAD_STR("act", silu ? "silu" : "none"),
                                       RAD_INT("round_length", round_norm_length), RAD_STR("dtype", "bf16")),
                            RAD_WEIGHTS(o.w)),
                  { x.buf }, { o.y.buf });
        ops.push_back(o);
        return o.y;
    }
    VImg add(const VImg& x, const VImg& z) {
        VOp o;
        o.kind = VOp::ADD;
        o.x = x;
        o.z = z;
        o.y = img(x.ch, x.lvl);
        o.op = rw(b, RAD_OP(b, "add",
                            RAD_PARAMS(RAD_RANGE("M", 1, px_at(x.lvl)), RAD_INT("n", x.ch),
                                       RAD_STR("dtype", "bf16")),
                            RAD_NOWEIGHTS),
                  { x.buf, z.buf }, { o.y.buf });
        ops.push_back(o);
        return o.y;
    }
    /* y += the resampling shortcut of x (in place on y). */
    void shortcut(const VImg& x, const VImg& y, int ft) {
        VOp o;
        o.kind = down ? VOp::S2D : VOp::D2S;
        o.x = x;
        o.y = y;
        o.up = ft;
        o.op = rw(b, RAD_OP(b, down ? "s2d_avg_add" : "d2s_add",
                            RAD_PARAMS(RAD_RANGE("M", 1, px_at(y.lvl)), RAD_INT("cin", x.ch),
                                       RAD_INT("cout", y.ch), RAD_INT("ft", ft),
                                       RAD_STR("dtype", "bf16")),
                            RAD_NOWEIGHTS),
                  { x.buf, y.buf }, { y.buf });
        ops.push_back(o);
    }
    /* A residual block, in -> out channels. */
    VImg resblock(const VImg& x, int64_t out, const char* ckpt) {
        VImg h = x;
        if (x.ch != out) h = conv(x, out, 1, 1, 1, "same", nm->ckpt("%s.conv_shortcut", ckpt));
        VImg t = norm(x, true, nm->ckpt("%s.norm1", ckpt), 4);
        t = conv(t, out, 3, 1, 1, "same", nm->ckpt("%s.conv1", ckpt));
        t = norm(t, true, nm->ckpt("%s.norm2", ckpt), 4);
        t = conv(t, out, 3, 1, 1, "same", nm->ckpt("%s.conv2", ckpt));
        return add(t, h);
    }
    /* The mid-block's single-head attention over every pixel. */
    VImg attention(const VImg& x, const char* ckpt, bool spatial_weights = false) {
        const int64_t C = x.ch;
        VImg t = norm(x, false, nm->ckpt("%s.norm", ckpt), 3);
        VImg qkv = conv(t, 3 * C, 1, 1, 1, "same", nm->ckpt("%s.to_qkv", ckpt), spatial_weights);
        VOp o;
        o.kind = VOp::ATTN;
        o.x = qkv;
        o.y = img(C, x.lvl);
        o.qkv_ch = 3 * C;
        o.op = rw(b, RAD_OP(b, "attn_dense",
                            RAD_PARAMS(RAD_RANGE("M", 1, px_at(x.lvl)), RAD_INT("head_dim", C),
                                       RAD_INT("gqa", 1), RAD_INT("causal", 0),
                                       RAD_STR("dtype", "bf16"),
                                       RAD_F64("scale", 1.0 / std::sqrt((double)C))),
                            RAD_NOWEIGHTS),
                  { qkv.buf }, { o.y.buf });
        ops.push_back(o);
        VImg p = conv(o.y, C, 1, 1, 1, "same", nm->ckpt("%s.proj", ckpt), spatial_weights);
        return add(p, x);
    }

    /* PyTorch's GroupNorm over the whole picture, `silu` or not (FLUX's VAE). Not row-local, so a
     * VAE that has one runs whole (no banded tail). */
    VImg gnorm(const VImg& x, bool silu, const char* ckpt, int64_t groups, double eps) {
        VOp o;
        o.kind = VOp::GNORM;
        o.x = x;
        o.y = img(x.ch, x.lvl);
        o.w = wt(nm->f("%s.weight", ckpt), nm->ckpt("%s.weight", ckpt), { x.ch });
        o.b = wt(nm->f("%s.bias", ckpt), nm->ckpt("%s.bias", ckpt), { x.ch });
        if (!gn_stats)
            gn_stats = decl_b(b, nm->f("%s.gn_stats", scope), RAD_F32, { 64 * (2 + 3 * 1024) });
        o.k = (int)groups;
        o.op = RAD_OP(b, "group_norm",
                      RAD_PARAMS(RAD_RANGE("M", 1, px_at(x.lvl)), RAD_INT("n", x.ch),
                                 RAD_INT("groups", groups), RAD_F64("eps", eps),
                                 RAD_STR("act", silu ? "silu" : "none"), RAD_STR("dtype", "bf16")),
                      RAD_WEIGHTS(o.w, o.b));
        /* The statistics are the op's workspace, written before it reads them. */
        rw(b, o.op, { x.buf }, { o.y.buf, gn_stats });
        ops.push_back(o);
        return o.y;
    }
    /* A per-pixel linear with a bias (a 1x1 convolution kept as a Linear): `cout` from x's
     * channels. */
    VImg lin(const VImg& x, int64_t cout, const char* ckpt) {
        VOp o;
        o.kind = VOp::LIN;
        o.x = x;
        o.y = img(cout, x.lvl);
        o.w = wt(nm->f("%s.weight", ckpt), nm->ckpt("%s.weight", ckpt), { cout, x.ch });
        o.b = wt(nm->f("%s.bias", ckpt), nm->ckpt("%s.bias", ckpt), { cout });
        o.op = rw(b, RAD_OP(b, "gemm_nt_bias",
                            RAD_PARAMS(RAD_RANGE("M", 1, px_at(x.lvl)), RAD_INT("N", cout),
                                       RAD_INT("K", x.ch), RAD_STR("dtype", "bf16")),
                            RAD_WEIGHTS(o.w, o.b)),
                  { x.buf }, { o.y.buf });
        ops.push_back(o);
        return o.y;
    }
    /* A GroupNorm residual block (FLUX's VAE, diffusers' ResnetBlock2D): norm1, silu, conv1,
     * norm2, silu, conv2, plus the input or its 1x1 `conv_shortcut`. */
    VImg resblock_gn(const VImg& x, int64_t out, const char* ckpt, int64_t groups, double eps) {
        VImg h = x;
        if (x.ch != out) h = conv(x, out, 1, 1, 1, "same", nm->ckpt("%s.conv_shortcut", ckpt));
        VImg t = gnorm(x, true, nm->ckpt("%s.norm1", ckpt), groups, eps);
        t = conv(t, out, 3, 1, 1, "same", nm->ckpt("%s.conv1", ckpt));
        t = gnorm(t, true, nm->ckpt("%s.norm2", ckpt), groups, eps);
        t = conv(t, out, 3, 1, 1, "same", nm->ckpt("%s.conv2", ckpt));
        return add(t, h);
    }
    /* diffusers' single-head VAE attention: GroupNorm, to_q / to_k / to_v linears with biases,
     * attention over every pixel, to_out.0, plus the input. */
    VImg attention_gn(const VImg& x, const char* ckpt, int64_t groups, double eps) {
        const int64_t C = x.ch;
        VImg t = gnorm(x, false, nm->ckpt("%s.group_norm", ckpt), groups, eps);
        VImg q = lin(t, C, nm->ckpt("%s.to_q", ckpt));
        VImg k = lin(t, C, nm->ckpt("%s.to_k", ckpt));
        VImg v = lin(t, C, nm->ckpt("%s.to_v", ckpt));
        VOp o;
        o.kind = VOp::ATTN;
        o.x = q;
        o.y = img(C, x.lvl);
        o.z = k;
        o.w = 0;
        o.qkv_ch = 0;
        o.k = 0;
        o.op = rw(b, RAD_OP(b, "attn_dense",
                            RAD_PARAMS(RAD_RANGE("M", 1, px_at(x.lvl)), RAD_INT("head_dim", C),
                                       RAD_INT("gqa", 1), RAD_INT("causal", 0),
                                       RAD_STR("dtype", "bf16"),
                                       RAD_F64("scale", 1.0 / std::sqrt((double)C))),
                            RAD_NOWEIGHTS),
                  { q.buf, k.buf, v.buf }, { o.y.buf });
        attn_v.push_back({ ops.size(), v });
        ops.push_back(o);
        VImg p = lin(o.y, C, nm->ckpt("%s.to_out.0", ckpt));
        return add(p, x);
    }
    /* The value image of each separate-projection attention, by op index. */
    std::vector<std::pair<size_t, VImg>> attn_v;
    const VImg* value_of(size_t i) const {
        for (const auto& e : attn_v) if (e.first == i) return &e.second;
        return nullptr;
    }

    /* The operands of op `o` for a pass whose level-0 picture is H0 x W0 pixels (or latent tokens,
     * for the decoder), in the op's schema order, and its ranged value. */
    static int64_t side(int64_t s0, int lvl, bool dn) {
        int64_t s = s0;
        for (int i = 0; i < lvl; ++i) s = dn ? s / 2 : s * 2;
        return s;
    }
    /* Declares `cu`, a buffer of the plugin's, as read by every attention: issue() hands it to
     * them. */
    int attn_reads(rad_buf cu) const {
        for (const VOp& o : ops)
            if (o.kind == VOp::ATTN) RAD_ARCH_TRY(rad_op_reads(b, o.op, &cu, 1));
        return RAD_OK;
    }
    /* `cu` is {0, pixels} at the attention's level -- the pass's latent tokens -- and `input` the
     * level-0 picture when the first op reads one the pass staged. Ops [from, to) are issued; with
     * `row0`, H0 is a band's rows and a `whole` buffer is read from its level-0 row `row0`. */
    void issue(RadCtx* c, int64_t H0, int64_t W0, const RadOperand& cu, const void* input,
               size_t from = 0, size_t to = (size_t)-1, int64_t row0 = 0) const;

    bool is_whole(rad_buf v) const {
        for (rad_buf w : whole) if (w == v) return true;
        return false;
    }
    /* The tail's halo in level-0 rows: walked back from the last op, a buffer's margin is the most
     * any reader of it needs, in its own rows -- a k x k conv adds k/2, reading through a 2x
     * upsample halves it rounding up, and the depth-to-space shortcut halves it. -1 when the tail
     * holds an op that is not row-local, or reads a whole buffer above level 0. */
    int64_t band_halo() const {
        if (band_from < 0 || ops.empty()) return -1;
        std::vector<std::pair<rad_buf, int64_t>> need{ { ops.back().y.buf, 0 } };
        auto get = [&](rad_buf v) -> int64_t {
            for (const auto& e : need) if (e.first == v) return e.second;
            return 0;
        };
        auto want = [&](rad_buf v, int64_t m) {
            for (auto& e : need) if (e.first == v) { e.second = std::max(e.second, m); return; }
            need.push_back({ v, m });
        };
        for (size_t i = ops.size(); i-- > (size_t)band_from;) {
            const VOp& o = ops[i];
            const int64_t my = get(o.y.buf);
            switch (o.kind) {
            case VOp::CONV: {
                if (o.stride != 1) return -1;
                const int64_t m = my + o.k / 2;
                want(o.x.buf, o.up == 2 ? (m + 1) / 2 : m);
                break;
            }
            case VOp::NORM: want(o.x.buf, my); break;
            case VOp::LIN:  want(o.x.buf, my); break;
            case VOp::ADD:  want(o.x.buf, my); want(o.z.buf, my); break;
            case VOp::D2S:  want(o.x.buf, (my + 1) / 2); break;
            default: return -1;
            }
        }
        int64_t h = 0;
        for (size_t i = (size_t)band_from; i < ops.size(); ++i) {
            const VOp& o = ops[i];
            for (const VImg* v : { &o.x, &o.z })
                if (v->buf && is_whole(v->buf)) {
                    if (v->lvl != 0) return -1;
                    h = std::max(h, get(v->buf));
                }
        }
        return h;
    }
};

inline void Vae::issue(RadCtx* c, int64_t H0, int64_t W0, const RadOperand& cu,
                       const void* input, size_t from, size_t to, int64_t row0) const {
    auto ptr = [&](const VImg& v) -> const void* {
        if (!v.buf) return input;
        const char* p = (const char*)rad_buf_ptr(c, v.buf);
        return row0 && is_whole(v.buf) ? p + row0 * W0 * v.ch * (int64_t)sizeof(uint16_t) : p;
    };
    auto view = [&](const VImg& v, int64_t* H, int64_t* W) {
        *H = side(H0, v.lvl, down);
        *W = side(W0, v.lvl, down);
        return RAD_P_T2(ptr(v), RAD_BF16, *H, *W * v.ch);
    };
    auto rows = [&](const VImg& v, int64_t cols) {
        const int64_t H = side(H0, v.lvl, down), W = side(W0, v.lvl, down);
        return RAD_P_T2(ptr(v), RAD_BF16, H * W * v.ch / cols, cols);
    };
    for (size_t i = from; i < to && i < ops.size(); ++i) {
        const VOp& o = ops[i];
        int64_t Hx, Wx, Hy, Wy;
        switch (o.kind) {
        case VOp::CONV: {
            const RadOperand x = view(o.x, &Hx, &Wx), y = view(o.y, &Hy, &Wy);
            RAD_ISSUE_N(c, o.op, Hy * Wy, x, RAD_W(o.w), RAD_W(o.b), y);
            break;
        }
        case VOp::NORM: {
            const int64_t H = side(H0, o.x.lvl, down), W = side(W0, o.x.lvl, down);
            RAD_ISSUE_N(c, o.op, H * W, rows(o.x, o.x.ch), RAD_W(o.w), rows(o.y, o.y.ch));
            break;
        }
        case VOp::ADD: {
            const int64_t H = side(H0, o.x.lvl, down), W = side(W0, o.x.lvl, down);
            RAD_ISSUE_N(c, o.op, H * W, rows(o.x, o.x.ch), rows(o.z, o.z.ch), rows(o.y, o.y.ch));
            break;
        }
        case VOp::D2S:
        case VOp::S2D: {
            const RadOperand x = view(o.x, &Hx, &Wx), y = view(o.y, &Hy, &Wy);
            RAD_ISSUE_N(c, o.op, Hy * Wy, x, y);
            break;
        }
        case VOp::ATTN: {
            const int64_t H = side(H0, o.x.lvl, down), W = side(W0, o.x.lvl, down);
            const int64_t C = o.y.ch, n = H * W;
            if (const VImg* v = value_of(i)) {
                /* Separate q, k and v images. */
                RAD_ISSUE_N(c, o.op, n, rows(o.x, C), rows(o.z, C), rows(*v, C), cu,
                            brows(o.y.buf, n));
            } else {
                /* q, k and v are column slices of the qkv rows, at its 3C pitch. */
                RAD_ISSUE_N(c, o.op, n, bcol(o.x.buf, 0, C, n), bcol(o.x.buf, C, C, n),
                            bcol(o.x.buf, 2 * C, C, n), cu, brows(o.y.buf, n));
            }
            break;
        }
        case VOp::GNORM: {
            const int64_t H = side(H0, o.x.lvl, down), W = side(W0, o.x.lvl, down);
            RAD_ISSUE_N(c, o.op, H * W, rows(o.x, o.x.ch), RAD_W(o.w), RAD_W(o.b), RAD_NONE,
                        RAD_P_T2(rad_buf_ptr(c, gn_stats), RAD_F32, 1, 64 * (2 + 3 * 1024)),
                        rows(o.y, o.y.ch));
            break;
        }
        case VOp::LIN: {
            const int64_t H = side(H0, o.x.lvl, down), W = side(W0, o.x.lvl, down);
            RAD_ISSUE_N(c, o.op, H * W, rows(o.x, o.x.ch), RAD_W(o.w), RAD_W(o.b), RAD_NONE,
                        rows(o.y, o.y.ch));
            break;
        }
        }
    }
}

/* Shared Wan 2.1 16-channel causal VAE encoder graph (krea2, qwenimageeditplus). */
inline int declare_wan21_encoder(Vae& v, const RadModelMeta* meta, int64_t expected_packed_c,
                                 const char* err_tag, rad_buf* b_cu_out, rad_op* op_cu_out,
                                 VImg* enc_out, bool default_mult = false) {
    Names& nm = *v.nm;
    RadBuilder* b = v.b;
    const int64_t base     = rad_meta_geti(meta, "vae.base_dim", 96);
    const int64_t channels = rad_meta_geti(meta, "vae.z_dim", 16);
    const int64_t blocks   = rad_meta_geti(meta, "vae.num_res_blocks", 2);
    auto mult              = meta_list(meta, "vae.dim_mult");
    if (default_mult && mult.empty()) mult = { 1, 2, 4, 4 };
    if (mult.size() != 4 || blocks != 2 || channels * 4 != expected_packed_c) {
        std::fprintf(stderr, "radiance: %s: encoder requires Wan 2.1 16ch VAE\n", err_tag);
        return RAD_E_UNSUPPORTED;
    }
    *b_cu_out = decl_b(b, nm.f("venc.cu"), RAD_I32, { 2 });
    if (!*b_cu_out) return RAD_E_INVAL;
    *op_cu_out = rw(b, RAD_OP(b, "cu_repeat",
                              RAD_PARAMS(RAD_RANGE("M", 1, 2), RAD_INT("mult", 4)),
                              RAD_NOWEIGHTS),
                    {}, { *b_cu_out });
    if (!*op_cu_out) return RAD_E_INVAL;

    const VImg input{ 0, rad_meta_geti(meta, "vae.input_channels", 3), 0 };
    VImg x = v.conv(input, base, 3, 1, 1, "same", "vae.encoder.conv_in");
    int index = 0;
    for (size_t level = 0; level < mult.size(); ++level) {
        const int64_t width = base * (int64_t)mult[level];
        for (int64_t block = 0; block < blocks; ++block)
            x = v.resblock(x, width, nm.ckpt("vae.encoder.down_blocks.%d", index++));
        if (level + 1 == mult.size()) break;
        v.form = VAE_CONV_2D;
        x = v.conv(x, width, 3, 2, 1, "down",
                   nm.ckpt("vae.encoder.down_blocks.%d.resample.1", index++));
        v.form = VAE_CONV_CAUSAL;
    }
    x = v.resblock(x, x.ch, "vae.encoder.mid_block.resnets.0");
    v.form = VAE_CONV_2D;
    x = v.attention(x, "vae.encoder.mid_block.attentions.0");
    v.form = VAE_CONV_CAUSAL;
    x = v.resblock(x, x.ch, "vae.encoder.mid_block.resnets.1");
    x = v.norm(x, true, "vae.encoder.norm_out", 4);
    x = v.conv(x, 2 * channels, 3, 1, 1, "same", "vae.encoder.conv_out");
    *enc_out = v.conv(x, 2 * channels, 1, 1, 1, "same", "vae.quant_conv");
    if (!enc_out->buf) return RAD_E_INVAL;
    return v.attn_reads(*b_cu_out);
}

/* Shared Wan 2.1 16-channel causal VAE decoder state, declaration, and banded TP decode pass
 * (krea2, qwenimageeditplus). */
struct Wan21Dec {
    Vae         vae{};
    VImg        out{};
    rad_buf     b_dl = 0, b_dl2 = 0, b_decin = 0, b_cu4 = 0, b_img = 0, b_rgbf = 0;
    rad_op      op_dinv = 0, op_dadd = 0, op_dzero = 0, op_unpack = 0, op_cu4 = 0, op_rgb = 0;
    rad_op      op_bands = 0, op_rgb_bands = 0;
    std::string inv_std, mean, ones, zeros;
};

inline int declare_wan21_decoder(RadBuilder* b, const RadModelMeta* meta, Names& nm, Wan21Dec& d,
                                 int64_t max_image_tokens, int first_group, int world,
                                 rad_buf b_state, rad_buf b_prev, const char* err_tag,
                                 int64_t expected_packed_c = 0) {
    Vae& v = d.vae;
    v.nm = &nm;
    v.b = b;
    v.scope = "vdec";
    v.down = false;
    v.first_group = first_group;
    v.base_px = max_image_tokens * 4;
    v.form = VAE_CONV_CAUSAL;
    const int64_t base = rad_meta_geti(meta, "vae.base_dim", 96);
    const int64_t zd   = rad_meta_geti(meta, "vae.z_dim", 16);
    const int64_t nres = rad_meta_geti(meta, "vae.num_res_blocks", 2);
    std::vector<double> mult = meta_list(meta, "vae.dim_mult");
    if (mult.empty()) mult = { 1, 2, 4, 4 };
    const std::vector<double> mean = meta_list(meta, "vae.latents_mean");
    const std::vector<double> sd   = meta_list(meta, "vae.latents_std");
    if ((int64_t)mean.size() != zd || (int64_t)sd.size() != zd || mult.size() != 4 ||
        (expected_packed_c > 0 && 4 * zd != expected_packed_c)) {
        std::fprintf(stderr, "radiance: %s: decoder requires Wan 2.1 16ch VAE\n", err_tag);
        return RAD_E_INVAL;
    }
    for (int64_t k = 0; k < 4 * zd; ++k) {
        char t[64];
        std::snprintf(t, sizeof t, "%s%.9g", k ? " " : "", 1.0 / sd[(size_t)(k / 4)]);
        d.inv_std += t;
        std::snprintf(t, sizeof t, "%s%.9g", k ? " " : "", mean[(size_t)(k / 4)]);
        d.mean += t;
        d.ones += k ? " 1" : "1";
        d.zeros += k ? " 0" : "0";
    }
    const int64_t NT = max_image_tokens;
    d.b_dl    = decl_b(b, nm.f("vdec.lat"), RAD_BF16, { NT, 4 * zd });
    d.b_dl2   = decl_b(b, nm.f("vdec.lat2"), RAD_BF16, { NT, 4 * zd });
    d.b_decin = decl_b(b, nm.f("vdec.in"), RAD_BF16, { 4 * NT, zd });
    d.b_cu4   = decl_b(b, nm.f("vdec.cu"), RAD_I32, { 2 });
    d.op_dinv = rw(b, RAD_OP(b, "chan_affine",
                             RAD_PARAMS(RAD_RANGE("M", 1, NT), RAD_INT("n", 4 * zd),
                                        RAD_STR("mul", d.inv_std.c_str()),
                                        RAD_STR("add", d.zeros.c_str()),
                                        RAD_STR("mode", "inv"), RAD_STR("dtype", "bf16")),
                             RAD_NOWEIGHTS),
                   { b_state, b_prev }, { d.b_dl });
    d.op_dadd = rw(b, RAD_OP(b, "chan_affine",
                             RAD_PARAMS(RAD_RANGE("M", 1, NT), RAD_INT("n", 4 * zd),
                                        RAD_STR("mul", d.ones.c_str()),
                                        RAD_STR("add", d.mean.c_str()),
                                        RAD_STR("mode", "fma"), RAD_STR("dtype", "bf16")),
                             RAD_NOWEIGHTS),
                   { d.b_dl }, { d.b_dl2 });
    d.op_dzero  = dit_fill(b, 4 * NT, zd, 0.0, d.b_decin);
    d.op_unpack = dit_d2s_unpack(b, 4 * NT, 4 * zd, zd, d.b_dl2, d.b_decin);
    d.op_cu4    = dit_cu_repeat(b, 4, d.b_cu4);
    if (!d.op_dinv || !d.op_dadd || !d.op_dzero || !d.op_unpack || !d.op_cu4) return RAD_E_INVAL;

    std::vector<int64_t> dims{ base * (int64_t)mult.back() };
    for (int i = 3; i >= 0; --i) dims.push_back(base * (int64_t)mult[(size_t)i]);
    VImg x{ d.b_decin, zd, 0 };
    x = v.conv(x, zd, 1, 1, 1, "same", "vae.post_quant_conv");
    x = v.conv(x, dims[0], 3, 1, 1, "same", "vae.decoder.conv_in");
    x = v.resblock(x, dims[0], "vae.decoder.mid_block.resnets.0");
    v.form = VAE_CONV_2D;
    x = v.attention(x, "vae.decoder.mid_block.attentions.0");
    v.form = VAE_CONV_CAUSAL;
    x = v.resblock(x, dims[0], "vae.decoder.mid_block.resnets.1");
    v.band_from = (int)v.ops.size();
    v.whole.push_back(d.b_decin);
    for (const VOp& o : v.ops) v.whole.push_back(o.y.buf);
    for (int i = 0; i < 4; ++i) {
        for (int r = 0; r < nres + 1; ++r)
            x = v.resblock(x, dims[(size_t)i + 1],
                           nm.ckpt("vae.decoder.up_blocks.%d.resnets.%d", i, r));
        if (i != 3) {
            v.form = VAE_CONV_2D;
            x = v.conv(x, dims[(size_t)i + 1] / 2, 3, 1, 2, "same",
                       nm.ckpt("vae.decoder.up_blocks.%d.upsamplers.0.resample.1", i));
            v.form = VAE_CONV_CAUSAL;
        }
    }
    x = v.norm(x, true, "vae.decoder.norm_out", 4);
    d.out = v.conv(x, 3, 3, 1, 1, "same", "vae.decoder.conv_out");
    if (!d.out.buf) return RAD_E_INVAL;
    RAD_ARCH_TRY(v.attn_reads(d.b_cu4));

    const int64_t px = max_image_tokens * 256;
    d.b_img  = decl_b(b, nm.f("image_out"), RAD_U8, { px * 3 }, RAD_BUF_PERSIST);
    d.op_rgb = dit_to_rgba8(b, px, 3, d.out.buf, d.b_img);
    if (!d.op_rgb) return RAD_E_INVAL;
    v.halo = v.band_halo();
    if (v.halo <= 0) {
        std::fprintf(stderr, "radiance: %s: decoder tail is not row-local\n", err_tag);
        return RAD_E_INVAL;
    }
    if (world > 1) {
        const int64_t H0 = 4 * max_image_tokens;
        const int64_t bpx = (H0 / world + H0 / (2 * v.halo) + 1) * 64;
        d.b_rgbf   = decl_b(b, nm.f("vdec.bands"), RAD_BF16, { world * bpx, 3 });
        d.op_bands = rw(b, RAD_OP(b, "all_gather",
                                  RAD_PARAMS(RAD_INT("world_size", world),
                                             RAD_RANGE("numel", 1, bpx * 3),
                                             RAD_STR("dtype", "bf16")),
                                  RAD_NOWEIGHTS),
                        { d.out.buf }, { d.b_rgbf });
        d.op_rgb_bands = dit_to_rgba8(b, px, 3, d.b_rgbf, d.b_img);
        if (!d.op_bands || !d.op_rgb_bands) return RAD_E_INVAL;
    }
    return RAD_OK;
}

inline void step_wan21_decode(RadCtx* c, const RadBatch* batch, const Wan21Dec& d,
                              int64_t C, int64_t max_image_tokens, rad_buf b_state,
                              rad_buf b_prev, int world, int rank) {
    const RadGenBatch* G = batch->gen_b;
    const int64_t H = G->dec_height / 16, W = G->dec_width / 16, n = H * W;
    const rad_buf src = G->dec_preview ? b_prev : b_state;
    RAD_ISSUE_N(c, d.op_dinv, n, brow_slice(src, (int64_t)G->dec_lane * max_image_tokens, n, C),
                brows(d.b_dl, n));
    RAD_ISSUE_N(c, d.op_dadd, n, brows(d.b_dl, n), brows(d.b_dl2, n));
    const int64_t zd = C / 4, H0 = 2 * H, W0 = 2 * W;
    RAD_ISSUE_N(c, d.op_dzero, H0 * W0, brows(d.b_decin, H0 * W0));
    RAD_ISSUE_N(c, d.op_unpack, H0 * W0,
                RAD_P_T2(rad_buf_ptr(c, d.b_dl2), RAD_BF16, H, W * C),
                RAD_P_T2(rad_buf_ptr(c, d.b_decin), RAD_BF16, H0, W0 * zd));
    RAD_ISSUE_N(c, d.op_cu4, 2, praw(batch->cu_seqlens + 1, RAD_I32, 1), brows(d.b_cu4, 2));
    const RadOperand cu = brows(d.b_cu4, 2);
    const int64_t npx = (int64_t)G->dec_height * G->dec_width;
    const int64_t band = (H0 + world - 1) / world, halo = d.vae.halo;
    if (!d.op_bands || band + 2 * halo >= H0) {
        d.vae.issue(c, H0, W0, cu, nullptr);
        RAD_ISSUE_N(c, d.op_rgb, npx, RAD_P_T2(rad_buf_ptr(c, d.out.buf), RAD_BF16, npx, 3),
                    RAD_P_T2(rad_buf_ptr(c, d.b_img), RAD_U8, npx, 3));
        return;
    }
    d.vae.issue(c, H0, W0, cu, nullptr, 0, (size_t)d.vae.band_from);
    const int64_t a = rank * band;
    const int64_t lo = std::max<int64_t>(0, a - halo), hi = std::min<int64_t>(H0, a + band + halo);
    d.vae.issue(c, hi - lo, W0, cu, nullptr, (size_t)d.vae.band_from, (size_t)-1, lo);
    const int64_t bpx = band * 8 * W0 * 8;
    const char* out = (const char*)rad_buf_ptr(c, d.out.buf) +
                      (a - lo) * 8 * W0 * 8 * 3 * (int64_t)sizeof(uint16_t);
    RAD_ISSUE_N(c, d.op_bands, bpx * 3, RAD_P_T2(out, RAD_BF16, bpx, 3),
                RAD_P_T2(rad_buf_ptr(c, d.b_rgbf), RAD_BF16, world * bpx, 3));
    RAD_ISSUE_N(c, d.op_rgb_bands, npx, RAD_P_T2(rad_buf_ptr(c, d.b_rgbf), RAD_BF16, npx, 3),
                RAD_P_T2(rad_buf_ptr(c, d.b_img), RAD_U8, npx, 3));
}

}  /* namespace arch */
}  /* namespace rad */
