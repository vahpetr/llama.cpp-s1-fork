/* imaging.cpp -- PIL's Lanczos resize and alpha paste (imaging.h). The constants and the order of
 * every operation are Pillow's (src/libImaging/Resample.c, Convert.c, Paste.c). */
#include "mm/imaging.h"
#include "util/rowpool.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <vector>

namespace rad {
namespace mm {

namespace {

constexpr int kPrecision = 32 - 8 - 2;

double sinc(double x) {
    if (x == 0.0) return 1.0;
    x *= M_PI;
    return std::sin(x) / x;
}

double lanczos(double x) { return (-3.0 <= x && x < 3.0) ? sinc(x) * sinc(x / 3.0) : 0.0; }

/* PIL's BILINEAR filter: a triangle of support 1. */
double triangle(double x) {
    if (x < 0.0) x = -x;
    return x < 1.0 ? 1.0 - x : 0.0;
}

/* One axis: for each output index its first input index, its tap count, and `ksize` fixed-point
 * coefficients. */
struct Axis {
    int ksize = 0;
    std::vector<int> bounds;   /* [out, 2]: xmin, count */
    std::vector<int> kk;       /* [out, ksize] */
};

Axis coeffs(int in_size, int out_size, bool bilinear) {
    Axis a;
    const double scale = (double)in_size / (double)out_size;
    double filterscale = scale < 1.0 ? 1.0 : scale;
    const double support = (bilinear ? 1.0 : 3.0) * filterscale;
    a.ksize = (int)std::ceil(support) * 2 + 1;
    a.bounds.assign((size_t)out_size * 2, 0);
    a.kk.assign((size_t)out_size * a.ksize, 0);
    std::vector<double> k((size_t)a.ksize);
    for (int xx = 0; xx < out_size; ++xx) {
        const double center = (xx + 0.5) * scale;
        double ww = 0.0;
        const double ss = 1.0 / filterscale;
        int xmin = (int)(center - support + 0.5);
        if (xmin < 0) xmin = 0;
        int xmax = (int)(center + support + 0.5);
        if (xmax > in_size) xmax = in_size;
        xmax -= xmin;
        int x = 0;
        for (; x < xmax; ++x) {
            const double t = (x + xmin - center + 0.5) * ss;
            const double w = bilinear ? triangle(t) : lanczos(t);
            k[(size_t)x] = w;
            ww += w;
        }
        for (x = 0; x < xmax; ++x)
            if (ww != 0.0) k[(size_t)x] /= ww;
        for (; x < a.ksize; ++x) k[(size_t)x] = 0.0;
        a.bounds[(size_t)xx * 2] = xmin;
        a.bounds[(size_t)xx * 2 + 1] = xmax;
        for (x = 0; x < a.ksize; ++x) {
            const double v = k[(size_t)x] * (double)(1 << kPrecision);
            a.kk[(size_t)xx * a.ksize + x] = v < 0 ? (int)(-0.5 + v) : (int)(0.5 + v);
        }
    }
    return a;
}

inline uint8_t clip8(int v) {
    if (v >= (1 << kPrecision << 8)) return 255;
    if (v <= 0) return 0;
    return (uint8_t)(v >> kPrecision);
}

inline unsigned muldiv255(unsigned a, unsigned b) {
    const unsigned t = a * b + 128;
    return ((t >> 8) + t) >> 8;
}

/* Every pass below is row-independent: an output row reads only its own input rows and
 * writes only itself, each pixel accumulated in Pillow's tap order whichever thread runs
 * it, so splitting rows across threads is bit-exact (processor.cpp's run_rows states the
 * same for its resize, and mm_test's Pillow goldens pin this one's bytes). Rows under the
 * threshold run inline: handing them out costs more than the row. */
void run_rows(int rows, const std::function<void(int)>& row) {
    row_pool_run(rows, 8, [&row](int64_t y) { row((int)y); }, 32);
}

template <int C>
void resize_packed(const uint8_t* src, int iw, int ih, int w, int h, bool bilinear,
                   std::vector<uint8_t>* out) {
    const bool horiz = w != iw, vert = h != ih;
    const Axis ax = horiz ? coeffs(iw, w, bilinear) : Axis{};
    const Axis ay = vert ? coeffs(ih, h, bilinear) : Axis{};
    /* Pick the smaller intermediate buffer when both axes resize (e.g., 16x65536 -> 65536x16),
     * matching processor.cpp's resize_bicubic_aa_f32. */
    const int y_first = vert ? ay.bounds[0] : 0;
    const int y_last = vert ? (ay.bounds[(size_t)(h - 1) * 2] + ay.bounds[(size_t)(h - 1) * 2 + 1])
                            : ih;
    const int th = vert ? y_last - y_first : ih;
    /* Keep Pillow's exact H-then-V pass order for all normal images (bit-for-bit parity); switch
     * to V-then-H only when H-then-V would allocate an oversized (>64 MiB) intermediate that
     * V-then-H shrinks (blocking tall->wide OOM amplification). */
    const bool h_first = !vert || !horiz ||
                         (int64_t)w * th * C <= (64ll << 20) ||
                         (int64_t)w * th <= (int64_t)iw * h;
    auto hpass = [&](const uint8_t* in_px, int in_w, int y_off, int rows,
                     std::vector<uint8_t>* dst) {
        dst->resize((size_t)w * (size_t)rows * C);
        run_rows(rows, [&](int yy) {
            for (int xx = 0; xx < w; ++xx) {
                const int xmin = ax.bounds[(size_t)xx * 2], xn = ax.bounds[(size_t)xx * 2 + 1];
                const int* k = &ax.kk[(size_t)xx * ax.ksize];
                int s[C];
                for (int c = 0; c < C; ++c) s[c] = 1 << (kPrecision - 1);
                const uint8_t* p = in_px + ((size_t)(yy + y_off) * (size_t)in_w + xmin) * C;
                for (int x = 0; x < xn; ++x)
                    for (int c = 0; c < C; ++c) s[c] += (int)p[(size_t)x * C + c] * k[x];
                uint8_t* o = dst->data() + ((size_t)yy * (size_t)w + xx) * C;
                for (int c = 0; c < C; ++c) o[c] = clip8(s[c]);
            }
        });
    };
    auto vpass = [&](const uint8_t* in_px, int rw, int row0, std::vector<uint8_t>* dst) {
        dst->resize((size_t)rw * (size_t)h * C);
        run_rows(h, [&](int yy) {
            const int ymin = ay.bounds[(size_t)yy * 2] - row0, yn = ay.bounds[(size_t)yy * 2 + 1];
            const int* k = &ay.kk[(size_t)yy * ay.ksize];
            for (int xx = 0; xx < rw; ++xx) {
                int s[C];
                for (int c = 0; c < C; ++c) s[c] = 1 << (kPrecision - 1);
                for (int y = 0; y < yn; ++y) {
                    const uint8_t* p = in_px + ((size_t)(y + ymin) * (size_t)rw + xx) * C;
                    for (int c = 0; c < C; ++c) s[c] += (int)p[c] * k[y];
                }
                uint8_t* o = dst->data() + ((size_t)yy * (size_t)rw + xx) * C;
                for (int c = 0; c < C; ++c) o[c] = clip8(s[c]);
            }
        });
    };
    if (h_first) {
        if (horiz && vert) {
            std::vector<uint8_t> tmp;
            hpass(src, iw, y_first, th, &tmp);
            vpass(tmp.data(), w, y_first, out);
        } else if (horiz) {
            hpass(src, iw, 0, ih, out);
        } else {
            vpass(src, iw, 0, out);
        }
    } else {
        /* Vertical pass first: intermediate is [h, iw] instead of [th, w]. */
        std::vector<uint8_t> tmp;
        vpass(src, iw, 0, &tmp);
        hpass(tmp.data(), iw, 0, h, out);
    }
}

void resize_rgba(const FrameRGBA& src, int32_t w, int32_t h, bool bilinear, FrameRGBA* out) {
    if (!out) return;
    const int iw = src.w, ih = src.h;
    if (w <= 0 || h <= 0 || iw <= 0 || ih <= 0 ||
        src.rgba.size() < (size_t)iw * (size_t)ih * 4) {
        out->w = 0; out->h = 0; out->rgba.clear();
        return;
    }
    /* Image.resize returns a copy at the same size. The premultiplied round trip below is not
     * lossless where alpha is below 255. */
    if (w == iw && h == ih) {
        if (out != &src) *out = src;
        return;
    }
    /* RGBA -> RGBa: the colour premultiplied by the alpha */
    std::vector<uint8_t> pre((size_t)iw * (size_t)ih * 4);
    run_rows(ih, [&](int y) {
        for (int x = 0; x < iw; ++x) {
            const size_t i = (size_t)y * (size_t)iw + x;
            const unsigned al = src.rgba[i * 4 + 3];
            for (int c = 0; c < 3; ++c) pre[i * 4 + c] = (uint8_t)muldiv255(src.rgba[i * 4 + c], al);
            pre[i * 4 + 3] = (uint8_t)al;
        }
    });
    std::vector<uint8_t> res;
    resize_packed<4>(pre.data(), iw, ih, w, h, bilinear, &res);
    /* RGBa -> RGBA */
    out->w = w;
    out->h = h;
    out->rgba.resize((size_t)w * (size_t)h * 4);
    run_rows(h, [&](int y) {
        for (int x = 0; x < w; ++x) {
            const size_t i = (size_t)y * (size_t)w + x;
            const unsigned al = res[i * 4 + 3];
            for (int c = 0; c < 3; ++c) {
                const unsigned v = res[i * 4 + c];
                out->rgba[i * 4 + c] =
                    (al == 255 || al == 0) ? (uint8_t)v : (uint8_t)std::min(255u, (255u * v) / al);
            }
            out->rgba[i * 4 + 3] = (uint8_t)al;
        }
    });
}

}  /* namespace */

void resize_lanczos_rgba(const FrameRGBA& src, int32_t w, int32_t h, FrameRGBA* out) {
    resize_rgba(src, w, h, false, out);
}

void resize_bilinear_rgba(const FrameRGBA& src, int32_t w, int32_t h, FrameRGBA* out) {
    resize_rgba(src, w, h, true, out);
}

void resize_lanczos_rgb(const Frame& src, int32_t w, int32_t h, Frame* out) {
    if (!out) return;
    if (out == &src) {
        Frame tmp;
        resize_lanczos_rgb(src, w, h, &tmp);
        *out = std::move(tmp);
        return;
    }
    const int iw = src.w, ih = src.h;
    if (w <= 0 || h <= 0 || iw <= 0 || ih <= 0 ||
        src.rgb.size() < (size_t)iw * (size_t)ih * 3) {
        out->w = 0; out->h = 0; out->rgb.clear();
        return;
    }
    if (w == iw && h == ih) {
        *out = src;
        return;
    }
    /* At alpha 255 the premultiply and divide-back are the identity, so Lanczos runs directly on
     * packed 3-channel RGB without an RGBA round-trip. */
    out->w = w;
    out->h = h;
    resize_packed<3>(src.rgb.data(), iw, ih, w, h, false, &out->rgb);
}

void composite_white(const FrameRGBA& src, Frame* out) {
    if (!out) return;
    if (src.w <= 0 || src.h <= 0 || src.rgba.size() < (size_t)src.w * (size_t)src.h * 4) {
        out->w = 0; out->h = 0; out->rgb.clear();
        return;
    }
    out->w = src.w;
    out->h = src.h;
    out->rgb.resize((size_t)src.w * (size_t)src.h * 3);
    for (size_t i = 0; i < (size_t)src.w * (size_t)src.h; ++i) {
        const unsigned a = src.rgba[i * 4 + 3];
        for (int c = 0; c < 3; ++c) {
            const unsigned t = src.rgba[i * 4 + c] * a + 255u * (255u - a) + 128u;
            out->rgb[i * 3 + c] = (uint8_t)(((t >> 8) + t) >> 8);
        }
    }
}

/* transformers' Inkling2ImageProcessor.convert_to_rgb: alpha onto an 8-pixel checkerboard of 204
 * and 153, ((rgb a + bg (255 - a) + 127) // 255) in integers. */
void composite_checkerboard(const FrameRGBA& src, Frame* out) {
    if (!out) return;
    if (src.w <= 0 || src.h <= 0 || src.rgba.size() < (size_t)src.w * (size_t)src.h * 4) {
        out->w = 0; out->h = 0; out->rgb.clear();
        return;
    }
    out->w = src.w;
    out->h = src.h;
    out->rgb.resize((size_t)src.w * (size_t)src.h * 3);
    for (int32_t y = 0; y < src.h; ++y)
        for (int32_t x = 0; x < src.w; ++x) {
            const size_t i = (size_t)y * (size_t)src.w + x;
            const int a = src.rgba[i * 4 + 3];
            const int bg = ((y / 8 + x / 8) % 2 == 0) ? 204 : 153;
            for (int c = 0; c < 3; ++c)
                out->rgb[i * 3 + c] =
                    (uint8_t)((src.rgba[i * 4 + c] * a + bg * (255 - a) + 127) / 255);
        }
}

}  /* namespace mm */
}  /* namespace rad */
