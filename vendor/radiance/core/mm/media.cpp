/* media.cpp -- image, video and audio decoding and image encoding through libavformat,
 * libavcodec, libswscale and libswresample. */
#include "mm/media.h"

#include "rad_internal.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <optional>

#ifdef RAD_HAVE_FFMPEG
#include "mm/aac_track.h"
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/channel_layout.h>
#include <libavutil/intreadwrite.h>
#include <libavutil/opt.h>
#include <libavutil/pixdesc.h>
#include <libswresample/swresample.h>
#include <libswscale/swscale.h>
}
#endif

namespace rad {
namespace mm {

#ifndef RAD_HAVE_FFMPEG

bool decoder_available() { return false; }

std::string decoder_version() { return "absent (built without libav*)"; }

static int no_decoder(std::string* why) {
    if (why) *why = "this build has no media decoder: it was configured without libavformat / "
                    "libavcodec / libswscale (RAD_WITH_FFMPEG)";
    return RAD_E_UNSUPPORTED;
}

int decode_image(const uint8_t*, size_t, int64_t, Frame*, std::string* why) {
    return no_decoder(why);
}
int decode_image_rgba(const uint8_t*, size_t, int64_t, FrameRGBA*, std::string* why) {
    return no_decoder(why);
}
int encode_image(const uint8_t*, int32_t, int32_t, int32_t, const std::string&, int32_t,
                 std::vector<uint8_t>*, std::string* why) {
    return no_decoder(why);
}
int decode_video(const uint8_t*, size_t, SampleFn, const void*, int64_t, Video*,
                 std::string* why) {
    return no_decoder(why);
}
int open_restoration_clip(std::vector<uint8_t>, int, int, int64_t, std::unique_ptr<FrameSource>*,
                          int*, int*, std::string* why, std::shared_ptr<AacTrack>*) { return no_decoder(why); }
int h264_roundtrip(const Frame&, int32_t, Frame*, std::string* why) { return no_decoder(why); }
bool h264_roundtrip_available() { return false; }
int decode_audio(const uint8_t*, size_t, int32_t, int64_t, std::vector<float>*,
                 std::string* why, int32_t) {
    return no_decoder(why);
}

#else

bool decoder_available() { return true; }

std::string decoder_version() {
    const unsigned v = avformat_version();
    char b[48];
    std::snprintf(b, sizeof(b), "libavformat %u.%u.%u", AV_VERSION_MAJOR(v), AV_VERSION_MINOR(v),
                  AV_VERSION_MICRO(v));
    return b;
}

namespace {

/* The only demuxers a request may reach. A format that can name another file (a playlist, a
 * concat script, an image-sequence pattern) would let a request make the server open a path of
 * its choosing. The empty protocol whitelist also stops these from opening anything. */
constexpr const char* kFormats =
    "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi,mpegts,ogg,gif,apng,image2pipe,png_pipe,"
    "jpeg_pipe,jpegls_pipe,jpegxl_pipe,webp_pipe,bmp_pipe,tiff_pipe,qoi_pipe,pgm_pipe,ppm_pipe,"
    "pbm_pipe,pam_pipe,gif_pipe,avif,heif";

/* Image-only subset (no mpegts, avi, ogg, matroska, webm): keeps valid JPEGs with
 * incidental 0x47 bytes at 188-byte intervals from being misprobed as MPEG-TS. */
constexpr const char* kImageFormats =
    "mov,mp4,m4a,3gp,3g2,mj2,gif,apng,image2pipe,png_pipe,jpeg_pipe,jpegls_pipe,jpegxl_pipe,"
    "webp_pipe,bmp_pipe,tiff_pipe,qoi_pipe,pgm_pipe,ppm_pipe,pbm_pipe,pam_pipe,gif_pipe,avif,heif";

/* Explicit demuxer hint for JPEG / JPEG-LS streams starting with SOI (FF D8) so DQT-first JPEGs
 * bypass container probing; walks markers to distinguish SOF55 (FF F7, JPEG-LS) from JPEG. */
const AVInputFormat* jpeg_format_hint(const uint8_t* p, size_t n) {
    if (n < 4 || p[0] != 0xff || p[1] != 0xd8) return nullptr;
    size_t at = 2;
    while (at + 2 <= n) {
        if (p[at] != 0xff) break;
        const uint8_t m = p[at + 1];
        if (m == 0xff) { ++at; continue; }
        if (m == 0x01 || (m >= 0xd0 && m <= 0xd7)) { at += 2; continue; }
        if (m == 0xf7) return av_find_input_format("jpegls_pipe");
        if (m == 0xd9 || m == 0xda) break;
        if (m >= 0xc0 && m <= 0xcf && m != 0xc4 && m != 0xc8 && m != 0xcc)
            return av_find_input_format("jpeg_pipe");
        if (at + 4 > n) break;
        const uint32_t len = ((uint32_t)p[at + 2] << 8) | p[at + 3];
        if (len < 2 || at + 2 + len > n) break;
        at += 2 + len;
    }
    return av_find_input_format("jpeg_pipe");
}

/* The size a PNG or JPEG states in its header, read from the bytes: such a picture needs no
 * stream probe. avformat_find_stream_info decodes the whole picture once to learn its size and the
 * decode then runs it again (a 1024x1024 PNG 8.8 -> 19.9 ms). False for any other format, or a
 * header it cannot read, which are probed as before. */
uint32_t be16(const uint8_t* p) { return (uint32_t)p[0] << 8 | p[1]; }
uint32_t be32(const uint8_t* p) { return be16(p) << 16 | be16(p + 2); }

bool still_size(const AVInputFormat* f, const uint8_t* p, size_t n, int* w, int* h) {
    if (!f || !f->name) return false;
    if (std::strcmp(f->name, "png_pipe") == 0) {
        /* Signature, then IHDR first: length 13, type, width, height. */
        static const uint8_t kSig[8] = { 0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a };
        if (n < 24 || std::memcmp(p, kSig, 8) != 0 || be32(p + 8) != 13 ||
            std::memcmp(p + 12, "IHDR", 4) != 0)
            return false;
        const uint32_t pw = be32(p + 16), ph = be32(p + 20);
        if (pw == 0 || ph == 0 || pw > INT32_MAX || ph > INT32_MAX) return false;
        *w = (int)pw;
        *h = (int)ph;
        return true;
    }
    if (std::strcmp(f->name, "jpeg_pipe") == 0) {
        /* Segments from SOI to the first start of frame (SOF0..SOF15 bar DHT, JPG and DAC):
         * precision, then height, then width. */
        if (n < 4 || p[0] != 0xff || p[1] != 0xd8) return false;
        size_t at = 2;
        while (at + 4 <= n) {
            if (p[at] != 0xff) return false;
            const uint8_t m = p[at + 1];
            if (m == 0xff) { ++at; continue; }                       /* fill byte */
            if (m == 0x01 || (m >= 0xd0 && m <= 0xd7)) { at += 2; continue; }   /* no length */
            if (m == 0xd9 || m == 0xda) return false;               /* EOI or scan before a frame */
            const uint32_t len = be16(p + at + 2);
            if (len < 2) return false;
            if (m >= 0xc0 && m <= 0xcf && m != 0xc4 && m != 0xc8 && m != 0xcc) {
                if (len < 7 || at + 9 > n) return false;
                const uint32_t ph = be16(p + at + 5), pw = be16(p + at + 7);
                if (pw == 0 || ph == 0) return false;
                *w = (int)pw;
                *h = (int)ph;
                return true;
            }
            at += 2 + len;
        }
        return false;
    }
    return false;
}

struct MemIO {
    const uint8_t* p = nullptr;
    size_t         n = 0;
    size_t         at = 0;
};

int mem_read(void* opaque, uint8_t* buf, int size) {
    MemIO* m = static_cast<MemIO*>(opaque);
    const size_t left = m->n - m->at;
    if (left == 0) return AVERROR_EOF;
    const size_t k = std::min(left, (size_t)size);
    std::memcpy(buf, m->p + m->at, k);
    m->at += k;
    return (int)k;
}

int64_t mem_seek(void* opaque, int64_t off, int whence) {
    MemIO* m = static_cast<MemIO*>(opaque);
    if (whence & AVSEEK_SIZE) return (int64_t)m->n;
    int64_t base = 0;
    switch (whence & ~AVSEEK_FORCE) {
        case SEEK_SET: base = 0; break;
        case SEEK_CUR: base = (int64_t)m->at; break;
        case SEEK_END: base = (int64_t)m->n; break;
        default: return AVERROR(EINVAL);
    }
    int64_t to = 0;
    if (__builtin_add_overflow(base, off, &to) || to < 0 || to > (int64_t)m->n)
        return AVERROR(EINVAL);
    m->at = (size_t)to;
    return to;
}

std::string averr(int e) {
    char b[AV_ERROR_MAX_STRING_SIZE] = {};
    av_strerror(e, b, sizeof b);
    return b;
}

/* Open a demuxer over an in-memory buffer with format whitelist and empty protocol whitelist. */
int open_mem_format(MemIO* io, AVIOContext** avio, AVFormatContext** fmt, const uint8_t* data,
                    size_t n, const char* formats, const AVInputFormat* hint, const char* bad_msg,
                    std::string* why) {
    io->p = data;
    io->n = n;
    io->at = 0;
    constexpr int kBuf = 64 * 1024;
    uint8_t* buf = static_cast<uint8_t*>(av_malloc(kBuf));
    if (!buf) { *why = "out of memory"; return RAD_E_NOMEM; }
    *avio = avio_alloc_context(buf, kBuf, 0, io, mem_read, nullptr, mem_seek);
    if (!*avio) { av_free(buf); *why = "out of memory"; return RAD_E_NOMEM; }
    *fmt = avformat_alloc_context();
    if (!*fmt) { *why = "out of memory"; return RAD_E_NOMEM; }
    (*fmt)->pb = *avio;
    (*fmt)->flags |= AVFMT_FLAG_CUSTOM_IO;
    (*fmt)->max_streams = 64;
    AVDictionary* opts = nullptr;
    av_dict_set(&opts, "format_whitelist", formats, 0);
    av_dict_set(&opts, "protocol_whitelist", "", 0);
    const int e = avformat_open_input(fmt, nullptr, hint, &opts);
    av_dict_free(&opts);
    if (e < 0) {
        *fmt = nullptr;   /* freed by a failed open */
        *why = std::string(bad_msg) + " (" + averr(e) + ")";
        return RAD_E_INVAL;
    }
    return RAD_OK;
}

/* One opened input over a memory buffer: the demuxer, its best video stream and a decoder for it.
 * Every libav object is released in the destructor, so an early return anywhere leaks nothing. */
struct Input {
    MemIO            io;
    AVIOContext*     avio = nullptr;
    AVFormatContext* fmt = nullptr;
    AVCodecContext*  dec = nullptr;
    int              stream = -1;
    /* A PNG or JPEG opened for decoding: the stream was not probed, and these are the size its
     * header states (still_size). */
    bool             still = false;
    int              still_w = 0, still_h = 0;

    ~Input() {
        if (dec) avcodec_free_context(&dec);
        if (fmt) avformat_close_input(&fmt);
        if (avio) {
            av_freep(&avio->buffer);
            avio_context_free(&avio);
        }
    }

    /* `max_pixels` > 0 makes the decoder refuse a larger picture itself. */
    int open(const uint8_t* data, size_t n, bool want_decoder, std::string* why,
             int64_t max_pixels = 0, bool image_only = false) {
        const AVInputFormat* hint = image_only ? jpeg_format_hint(data, n) : nullptr;
        RAD_TRY(open_mem_format(&io, &avio, &fmt, data, n, image_only ? kImageFormats : kFormats,
                                hint, "not a recognised image or video format", why));
        int e = 0;
        still = want_decoder && still_size(fmt->iformat, data, n, &still_w, &still_h);
        if (!still) {
            /* Header-based containers must declare streams up front; lock max_streams to the
             * header count so probing cannot dynamically add uncapped streams. Headerless
             * containers (AVFMTCTX_NOHEADER, e.g., late-PMT MPEG-TS) discover streams during
             * avformat_find_stream_info under the 64-stream ceiling set in open_mem_format. */
            const bool no_header = (fmt->ctx_flags & AVFMTCTX_NOHEADER) != 0;
            if (!no_header) {
                if (fmt->nb_streams == 0) {
                    *why = "the media declares no streams in its header";
                    return RAD_E_INVAL;
                }
                fmt->max_streams = (int)fmt->nb_streams;
            }
            /* Bound the internal decoder avformat_find_stream_info opens so decompression bombs
             * in non-PNG/JPEG formats (APNG, GIF, WebP, TIFF, MP4, WebM) cannot allocate GiBs
             * before max_pixels is enforced, and keep probing single-threaded (avoiding
             * FF_THREAD_FRAME teardown races on short or fuzzed streams). */
            std::vector<AVDictionary*> sopts(fmt->nb_streams, nullptr);
            const std::string mp = max_pixels > 0 ? std::to_string(max_pixels) : std::string();
            for (unsigned i = 0; i < fmt->nb_streams; ++i) {
                if (!mp.empty()) av_dict_set(&sopts[i], "max_pixels", mp.c_str(), 0);
                av_dict_set(&sopts[i], "threads", "1", 0);
            }
            e = avformat_find_stream_info(fmt, sopts.empty() ? nullptr : sopts.data());
            for (AVDictionary* d : sopts) av_dict_free(&d);
            if (e < 0) { *why = "could not read the stream headers (" + averr(e) + ")"; return RAD_E_INVAL; }
            if (fmt->nb_streams == 0) {
                *why = "the media holds no streams";
                return RAD_E_INVAL;
            }
        }
        const AVCodec* codec = nullptr;
        stream = av_find_best_stream(fmt, AVMEDIA_TYPE_VIDEO, -1, -1, &codec, 0);
        if (stream < 0 || !codec) { *why = "no picture in it: the media holds no video stream"; return RAD_E_INVAL; }
        if (!want_decoder) return RAD_OK;
        dec = avcodec_alloc_context3(codec);
        if (!dec) { *why = "out of memory"; return RAD_E_NOMEM; }
        e = avcodec_parameters_to_context(dec, fmt->streams[stream]->codecpar);
        if (e < 0) { *why = "decoder setup failed (" + averr(e) + ")"; return RAD_E_INVAL; }
        /* Decodes run on server workers, one per request in flight. Never enable FF_THREAD_FRAME
         * here: frame-level worker teardown in avcodec_free_context (ff_frame_thread_free) can
         * deadlock on early-stopped or short H.264 streams under concurrent load, pinning an HTTP
         * worker and model lease indefinitely. Slice threading avoids the frame-thread pool while
         * still accelerating large multi-slice video frames. */
        dec->thread_type = FF_THREAD_SLICE;
        const int64_t fpix = (int64_t)dec->width * dec->height;
        dec->thread_count = (still || fpix < 512LL * 512LL) ? 1 : 4;
        if (max_pixels > 0) dec->max_pixels = max_pixels;
        e = avcodec_open2(dec, codec, nullptr);
        if (e < 0) { *why = std::string("no decoder for ") + codec->name + " (" + averr(e) + ")"; return RAD_E_UNSUPPORTED; }
        return RAD_OK;
    }
};

/* Reusable colour-conversion state across video frames: caches the SwsContext, colorspace setup,
 * and padded FFmpeg-owned destination AVFrame (av_frame_get_buffer pads every line and tail for
 * swscale SIMD stores). */
struct SwsScratch {
    SwsContext*   sws = nullptr;
    AVFrame*      dst = nullptr;
    int           w = 0, h = 0;
    AVPixelFormat src = AV_PIX_FMT_NONE, dst_fmt = AV_PIX_FMT_NONE;
    int           cs = -1, src_full = -1;

    ~SwsScratch() {
        av_frame_free(&dst);
        sws_freeContext(sws);
    }
};

/* One decoded frame to packed `fmt` (RGB24 or RGBA, `ch` bytes a pixel) at its own size, rows
 * tight. The YUV coefficients and range are the frame's own, so a BT.709 video and a full-range
 * JPEG keep the colours they were encoded with.
 *
 * The scaler flags match the reference pipeline: transformers decodes video through PyAV
 * (`to_ndarray(format="rgb24")`), which converts with plain SWS_BILINEAR. The flags decide chroma
 * upsampling, which can differ by up to 70 levels at a sharp colour edge; with these flags every
 * patch lands within one level of the reference. */
int to_packed(const AVFrame* f, SwsScratch* sc, AVPixelFormat fmt, size_t ch,
              std::vector<uint8_t>* out, std::string* why) {
    const AVPixelFormat src = (AVPixelFormat)f->format;
    const size_t row = (size_t)f->width * ch;
    const int64_t abs_ls = f->linesize[0] < 0 ? -(int64_t)f->linesize[0] : (int64_t)f->linesize[0];
    /* Same packed RGB/RGBA format needs no swscale pass; copy rows directly (ptrdiff_t stride
     * preserves negative-linesize bottom-up frames). */
    if (src == fmt && f->data[0] && f->width > 0 && f->height > 0 && abs_ls >= (int64_t)row) {
        out->resize(row * (size_t)f->height);
        for (int y = 0; y < f->height; ++y)
            std::memcpy(out->data() + (size_t)y * row,
                        f->data[0] + (ptrdiff_t)y * f->linesize[0], row);
        return RAD_OK;
    }
    const bool changed = !sc->sws || sc->w != f->width || sc->h != f->height ||
                         sc->src != src || sc->dst_fmt != fmt;
    if (changed) {
        sc->sws = sws_getCachedContext(sc->sws, f->width, f->height, src, f->width, f->height, fmt,
                                       SWS_BILINEAR, nullptr, nullptr, nullptr);
        if (!sc->sws) {
            sc->w = sc->h = 0;
            sc->src = sc->dst_fmt = AV_PIX_FMT_NONE;
            sc->cs = sc->src_full = -1;
            *why = "no colour conversion from this pixel format";
            return RAD_E_UNSUPPORTED;
        }
        sc->w = f->width;
        sc->h = f->height;
        sc->src = src;
        sc->dst_fmt = fmt;
        sc->cs = -1;
        sc->src_full = -1;
    }
    int cs = f->colorspace;
    if (cs == AVCOL_SPC_UNSPECIFIED || cs == AVCOL_SPC_RGB) cs = AVCOL_SPC_BT470BG;
    const int src_full = f->color_range == AVCOL_RANGE_JPEG ||
                         src == AV_PIX_FMT_YUVJ420P || src == AV_PIX_FMT_YUVJ422P ||
                         src == AV_PIX_FMT_YUVJ444P || src == AV_PIX_FMT_YUVJ440P;
    if (sc->cs != cs || sc->src_full != src_full) {
        sws_setColorspaceDetails(sc->sws, sws_getCoefficients(cs), src_full,
                                 sws_getCoefficients(SWS_CS_DEFAULT), 1, 0, 1 << 16, 1 << 16);
        sc->cs = cs;
        sc->src_full = src_full;
    }
    /* Convert into an FFmpeg-allocated frame, then copy the rows out. The scaler's SIMD paths
     * store whole vectors and overrun a tight row (a 4:2:0 or 4:2:2 picture 1788 wide writes
     * 12 bytes past 1788 x 3), which corrupts the heap in a buffer of exactly w x h x 3.
     * av_frame_get_buffer pads every line and the end as the scaler expects. */
    if (!sc->dst || sc->dst->width != f->width || sc->dst->height != f->height ||
        sc->dst->format != fmt) {
        av_frame_free(&sc->dst);
        sc->dst = av_frame_alloc();
        if (!sc->dst) { *why = "out of memory"; return RAD_E_NOMEM; }
        sc->dst->format = fmt;
        sc->dst->width = f->width;
        sc->dst->height = f->height;
        if (av_frame_get_buffer(sc->dst, 0) < 0) {
            av_frame_free(&sc->dst);
            *why = "out of memory";
            return RAD_E_NOMEM;
        }
    }
    const int e = sws_scale(sc->sws, f->data, f->linesize, 0, f->height,
                            sc->dst->data, sc->dst->linesize);
    if (e != f->height) {
        *why = "colour conversion failed";
        return RAD_E_INVAL;
    }
    out->resize(row * (size_t)f->height);
    for (int y = 0; y < f->height; ++y)
        std::memcpy(out->data() + (size_t)y * row,
                    sc->dst->data[0] + (ptrdiff_t)y * sc->dst->linesize[0], row);
    return RAD_OK;
}

int to_rgb(const AVFrame* f, SwsScratch* sc, Frame* out, std::string* why) {
    out->w = f->width;
    out->h = f->height;
    return to_packed(f, sc, AV_PIX_FMT_RGB24, 3, &out->rgb, why);
}

/* As to_rgb, to packed RGBA, for a picture whose alpha is kept. */
int to_rgba(const AVFrame* f, SwsScratch* sc, FrameRGBA* out, std::string* why) {
    out->w = f->width;
    out->h = f->height;
    return to_packed(f, sc, AV_PIX_FMT_RGBA, 4, &out->rgba, why);
}

constexpr int kMaxAacPackets = 4096;
constexpr int64_t kMaxVideoPackets = 2000000;
constexpr int64_t kMaxDecodedFrames = 500000;

int keep_aac_packet(AacTrack& track, AVPacket* pkt, std::string* why) {
    constexpr size_t max_bytes = 8 * 1024 * 1024;
    if (pkt->size <= 0 || size_t(pkt->size) > max_bytes - track.bytes ||
        track.packets.size() >= kMaxAacPackets) {
        *why = "AAC packet count or payload exceeds the clip limit";
        return RAD_E_SHAPE;
    }
    const bool first = track.packets.empty();
    const auto expected = first ? pkt->pts : track.packets.back()->pts + track.packets.back()->duration;
    bool has_skip_sd = false;
    uint32_t sd_skip = 0, sd_discard = 0;
    for (int i = 0; i < pkt->side_data_elems; ++i) {
        const auto& sd = pkt->side_data[i];
        if (sd.type != AV_PKT_DATA_SKIP_SAMPLES || sd.size != 10 || has_skip_sd) {
            *why = "unsupported AAC packet side data or edit";
            return RAD_E_INVAL;
        }
        has_skip_sd = true;
        sd_skip = AV_RL32(sd.data);
        sd_discard = AV_RL32(sd.data + 4);
    }
    if ((first && expected != 0 && expected != -1024) || pkt->pts != expected || pkt->dts != expected ||
        pkt->duration < 1 || pkt->duration > 1024 ||
        (pkt->flags & AV_PKT_FLAG_CORRUPT) || ((pkt->flags & AV_PKT_FLAG_DISCARD) && expected >= 0)) {
        *why = "AAC requires contiguous sample timestamps with standard priming and end trim";
        return RAD_E_INVAL;
    }
    const int64_t kept = (pkt->duration == 1024 && has_skip_sd && sd_discard > 0 && sd_discard < 1024 &&
                          expected > track.samples - 1024)
                             ? (1024 - int64_t(sd_discard))
                             : pkt->duration;
    if (kept < 1 || kept > 1024 || expected > track.samples - kept ||
        (kept != 1024 && expected + kept != track.samples)) {
        *why = "AAC requires contiguous sample timestamps with standard priming and end trim";
        return RAD_E_INVAL;
    }
    if (has_skip_sd && (sd_skip != uint32_t(expected < 0 ? -expected : 0) || sd_discard != uint32_t(1024 - kept))) {
        *why = "unsupported AAC packet side data or edit";
        return RAD_E_INVAL;
    }
    auto* saved = av_packet_alloc();
    if (!saved) return RAD_E_NOMEM;
    track.bytes += pkt->size;
    av_packet_move_ref(saved, pkt);
    saved->duration = kept;
    track.packets.push_back(saved);
    return RAD_OK;
}

/* The decode loop for images and video: every frame in presentation order goes to
 * `keep(i, frame)`, which returns < 0 to fail, > 0 to stop and 0 to continue.
 *
 * An empty packet repeats the previous frame (Ogg Theora stores an unchanged frame this way).
 * The decoder would read it as end of stream, so it is passed to `keep` as another copy of the
 * last frame instead, keeping indices and length consistent with the stated frame count. */
template <class Keep>
int decode_frames(Input& in, Keep&& keep, std::string* why, AacTrack* audio = nullptr) {
    AVPacket* pkt = av_packet_alloc();
    AVFrame*  frm = av_frame_alloc();
    AVFrame*  last = av_frame_alloc();
    if (!pkt || !frm || !last) {
        av_packet_free(&pkt);
        av_frame_free(&frm);
        av_frame_free(&last);
        *why = "out of memory";
        return RAD_E_NOMEM;
    }
    int64_t idx = 0;
    int64_t pkts = 0;
    int st = RAD_OK;
    bool done = false, flushing = false;
    bool pending_pkt = false;
    bool pending_flush = false;
    while (!done && st >= 0) {
        if (!flushing) {
            int r = 0;
            if (!pending_pkt && !pending_flush) r = av_read_frame(in.fmt, pkt);
            if (pending_flush || (!pending_pkt && r == AVERROR_EOF)) {
                const int s = avcodec_send_packet(in.dec, nullptr);
                if (s == AVERROR(EAGAIN)) {
                    pending_flush = true;
                } else {
                    pending_flush = false;
                    flushing = true;
                    if (s < 0 && s != AVERROR_EOF) {
                        *why = "decoding failed (" + averr(s) + ")";
                        st = RAD_E_INVAL;
                        break;
                    }
                }
            } else if (!pending_pkt && r < 0) {
                *why = "demuxing failed (" + averr(r) + ")";
                st = RAD_E_INVAL;
                break;
            } else {
                if (!pending_pkt && ++pkts > kMaxVideoPackets) {
                    av_packet_unref(pkt);
                    *why = "the media exceeds the server's packet limit";
                    st = RAD_E_INVAL;
                    break;
                }
                if (!pending_pkt && pkt->stream_index != in.stream) {
                    if (audio && pkt->stream_index == audio->index)
                        st = keep_aac_packet(*audio, pkt, why);
                    av_packet_unref(pkt);
                    continue;
                }
                if (!pending_pkt && pkt->size == 0) {
                    av_packet_unref(pkt);
                    if (!last->buf[0]) continue;
                    if (idx >= kMaxDecodedFrames) {
                        *why = "the media exceeds the server's frame limit";
                        st = RAD_E_INVAL;
                        break;
                    }
                    const int k = keep(idx++, last);
                    if (k < 0) { st = k; break; }
                    if (k > 0) done = true;
                    continue;
                }
                const int s = avcodec_send_packet(in.dec, pkt);
                if (s == AVERROR(EAGAIN)) {
                    /* Decoder output buffer is full: drain frames below and retry this packet. */
                    pending_pkt = true;
                } else {
                    pending_pkt = false;
                    av_packet_unref(pkt);
                    if (s < 0) {
                        *why = "decoding failed (" + averr(s) + ")";
                        st = RAD_E_INVAL;
                        break;
                    }
                }
            }
        }
        int64_t drained = 0;
        for (;;) {
            const int r = avcodec_receive_frame(in.dec, frm);
            if (r == AVERROR(EAGAIN)) {
                if (flushing) done = true;
                else if ((pending_pkt || pending_flush) && drained == 0) {
                    *why = "decoding stalled on malformed input";
                    st = RAD_E_INVAL;
                }
                break;
            }
            if (r == AVERROR_EOF) { done = true; break; }
            if (r < 0) {
                *why = "decoding failed (" + averr(r) + ")";
                st = RAD_E_INVAL;
                break;
            }
            ++drained;
            if (idx >= kMaxDecodedFrames) {
                av_frame_unref(frm);
                *why = "the media exceeds the server's frame limit";
                st = RAD_E_INVAL;
                break;
            }
            const int k = keep(idx++, frm);
            av_frame_unref(last);
            av_frame_move_ref(last, frm);
            if (k < 0) { st = k; break; }
            if (k > 0) { done = true; break; }
        }
    }
    av_packet_free(&pkt);
    av_frame_free(&frm);
    av_frame_free(&last);
    return st;
}

constexpr int kMaxSourceSide = 32768;

template <class Out, class ConvertFn>
int decode_image_impl(const uint8_t* data, size_t n, int64_t max_pixels, Out* out,
                      std::string* why, ConvertFn&& convert) {
    std::string w;
    if (!why) why = &w;
    if (!out) { *why = "null output buffer"; return RAD_E_INVAL; }
    if (!data || n == 0) { *why = "empty"; return RAD_E_INVAL; }
    Input in;
    RAD_TRY(in.open(data, n, true, why, max_pixels, /*image_only=*/true));
    const AVCodecParameters* cp = in.fmt->streams[in.stream]->codecpar;
    const int hw = in.still ? in.still_w : cp->width, hh = in.still ? in.still_h : cp->height;
    if (hw <= 0 || hh <= 0) { *why = "the image has no size"; return RAD_E_INVAL; }
    if (hw > kMaxSourceSide || hh > kMaxSourceSide) {
        *why = "the image is " + std::to_string(hw) + "x" + std::to_string(hh) +
               ", over the server's " + std::to_string(kMaxSourceSide) + "-pixel side limit";
        return RAD_E_INVAL;
    }
    if ((int64_t)hw * hh > max_pixels) {
        *why = "the image is " + std::to_string(hw) + "x" + std::to_string(hh) +
               ", over the server's " + std::to_string(max_pixels) + "-pixel limit for a source";
        return RAD_E_INVAL;
    }
    SwsScratch sws;
    bool got = false;
    const int s = decode_frames(in, [&](int64_t, const AVFrame* f) -> int {
        /* Re-check the decoded frame against the cap: the bitstream, not the header, decides
         * what the converter allocates. */
        if (f->width <= 0 || f->height <= 0 || f->width > kMaxSourceSide ||
            f->height > kMaxSourceSide || (int64_t)f->width * f->height > max_pixels) {
            *why = "the decoded image is larger than the server's pixel limit";
            return RAD_E_INVAL;
        }
        const int c = convert(f, &sws, out, why);
        if (c < 0) return c;
        got = true;
        return 1;
    }, why);
    if (s < 0) return s;
    if (!got) { *why = "the image decoded to no frame"; return RAD_E_INVAL; }
    return RAD_OK;
}

}  /* namespace */

int decode_image(const uint8_t* data, size_t n, int64_t max_pixels, Frame* out, std::string* why) {
    return decode_image_impl(data, n, max_pixels, out, why, to_rgb);
}

int decode_image_rgba(const uint8_t* data, size_t n, int64_t max_pixels, FrameRGBA* out,
                      std::string* why) {
    return decode_image_impl(data, n, max_pixels, out, why, to_rgba);
}

/* One picture through one encoder: convert to the encoder's pixel format (swscale; full-range
 * BT.601 for jpeg's YUV, as PIL writes it) and send one frame. png, mjpeg and libwebp each write
 * a complete image file per packet, so the packet that comes back is the file. */
int encode_image(const uint8_t* px, int32_t w, int32_t h, int32_t ch, const std::string& format,
                 int32_t quality, std::vector<uint8_t>* out, std::string* why) {
    std::string wy;
    if (!why) why = &wy;
    if (!px || w <= 0 || h <= 0 || (ch != 1 && ch != 3 && ch != 4) || !out) {
        *why = "no picture to encode";
        return RAD_E_INVAL;
    }
    const AVCodec* codec = nullptr;
    AVPixelFormat pf = AV_PIX_FMT_NONE;
    if (format == "png") {
        codec = avcodec_find_encoder(AV_CODEC_ID_PNG);
        pf = ch == 4 ? AV_PIX_FMT_RGBA : ch == 1 ? AV_PIX_FMT_GRAY8 : AV_PIX_FMT_RGB24;
    } else if (format == "jpeg") {
        if (ch == 4) { *why = "jpeg carries no alpha"; return RAD_E_INVAL; }
        codec = avcodec_find_encoder(AV_CODEC_ID_MJPEG);
        pf = AV_PIX_FMT_YUVJ420P;
    } else if (format == "webp") {
        codec = avcodec_find_encoder_by_name("libwebp");
        pf = AV_PIX_FMT_BGRA;
    } else {
        *why = "'" + format + "' is not an image format this server writes (png, jpeg, webp)";
        return RAD_E_INVAL;
    }
    if (!codec) {
        *why = "this build has no " + format + " encoder";
        return RAD_E_UNSUPPORTED;
    }
    AVCodecContext* cx = avcodec_alloc_context3(codec);
    AVFrame* fr = av_frame_alloc();
    AVPacket* pk = av_packet_alloc();
    SwsContext* sws = nullptr;
    int st = RAD_OK;
    auto fail = [&](const std::string& m, int code) { *why = m; st = code; };
    do {
        if (!cx || !fr || !pk) { fail("out of memory", RAD_E_NOMEM); break; }
        cx->width = w;
        cx->height = h;
        cx->pix_fmt = pf;
        cx->time_base = AVRational{ 1, 25 };
        cx->color_range = format == "jpeg" ? AVCOL_RANGE_JPEG : AVCOL_RANGE_UNSPECIFIED;
        if (format == "jpeg") {
            const int q = quality > 0 && quality <= 100 ? quality : 90;
            /* qscale 2 (best) .. 31 (worst), linear in the quality */
            const int qs = 2 + (100 - q) * 29 / 100;
            cx->flags |= AV_CODEC_FLAG_QSCALE;
            cx->global_quality = FF_QP2LAMBDA * qs;
        }
        /* zlib level 1 with per-row prediction: a 2048^2 picture takes 0.16 s for 5.9 MB, against
         * 1.0 s for 5.3 MB at the default level 6, on one core. */
        if (format == "png") {
            cx->compression_level = 1;
            av_opt_set(cx->priv_data, "pred", "mixed", 0);
        }
        if (format == "webp") {
            const int q = quality > 0 && quality <= 100 ? quality : 90;
            if (q >= 100) av_opt_set_int(cx->priv_data, "lossless", 1, 0);
            else          av_opt_set_double(cx->priv_data, "quality", (double)q, 0);
        }
        int r = avcodec_open2(cx, codec, nullptr);
        if (r < 0) { fail("the " + format + " encoder would not open (" + averr(r) + ")", RAD_E_INVAL); break; }
        fr->format = pf;
        fr->width = w;
        fr->height = h;
        if (av_frame_get_buffer(fr, 0) < 0) { fail("out of memory", RAD_E_NOMEM); break; }
        const AVPixelFormat src = ch == 4 ? AV_PIX_FMT_RGBA : ch == 1 ? AV_PIX_FMT_GRAY8
                                                                        : AV_PIX_FMT_RGB24;
        const size_t row_bytes = (size_t)w * (size_t)ch;
        if (src == pf) {
            for (int y = 0; y < h; ++y)
                std::memcpy(fr->data[0] + (ptrdiff_t)y * fr->linesize[0],
                            px + (size_t)y * row_bytes, row_bytes);
        } else {
            sws = sws_getContext(w, h, src, w, h, pf, SWS_BILINEAR | SWS_ACCURATE_RND, nullptr,
                                 nullptr, nullptr);
            if (!sws) { fail("no colour conversion to the encoder's format", RAD_E_UNSUPPORTED); break; }
            if (format == "jpeg")
                sws_setColorspaceDetails(sws, sws_getCoefficients(SWS_CS_DEFAULT), 1,
                                         sws_getCoefficients(SWS_CS_ITU601), 1, 0, 1 << 16, 1 << 16);
            AVFrame* sfr = av_frame_alloc();
            if (!sfr) { fail("out of memory", RAD_E_NOMEM); break; }
            sfr->format = src;
            sfr->width = w;
            sfr->height = h;
            if (av_frame_get_buffer(sfr, 0) < 0) { av_frame_free(&sfr); fail("out of memory", RAD_E_NOMEM); break; }
            for (int y = 0; y < h; ++y)
                std::memcpy(sfr->data[0] + (ptrdiff_t)y * sfr->linesize[0],
                            px + (size_t)y * row_bytes, row_bytes);
            const int scaled = sws_scale(sws, sfr->data, sfr->linesize, 0, h, fr->data, fr->linesize);
            av_frame_free(&sfr);
            if (scaled != h) {
                fail("colour conversion failed", RAD_E_INVAL);
                break;
            }
        }
        fr->pts = 0;
        r = avcodec_send_frame(cx, fr);
        if (r >= 0) r = avcodec_send_frame(cx, nullptr);
        if (r < 0) { fail("encoding failed (" + averr(r) + ")", RAD_E_INVAL); break; }
        out->clear();
        for (;;) {
            r = avcodec_receive_packet(cx, pk);
            if (r == AVERROR_EOF || r == AVERROR(EAGAIN)) break;
            if (r < 0) { fail("encoding failed (" + averr(r) + ")", RAD_E_INVAL); break; }
            out->insert(out->end(), pk->data, pk->data + pk->size);
            av_packet_unref(pk);
        }
        if (st == RAD_OK && out->empty()) fail("the encoder wrote nothing", RAD_E_INVAL);
    } while (false);
    sws_freeContext(sws);
    av_packet_free(&pk);
    av_frame_free(&fr);
    avcodec_free_context(&cx);
    return st;
}

int decode_video(const uint8_t* data, size_t n, SampleFn sample, const void* user,
                 int64_t max_pixels, Video* out, std::string* why) {
    std::string w;
    if (!why) why = &w;
    if (!out || !sample) { *why = "null output buffer or frame sampler"; return RAD_E_INVAL; }
    if (!data || n == 0) { *why = "empty"; return RAD_E_INVAL; }

    /* Frame count first, since the sample choice depends on it. A container that does not state
     * it is demuxed once without decoding to count packets (one per frame for the codecs requests
     * send), at the cost of reading the bytes twice. */
    VideoInfo info;
    {
        Input probe;
        RAD_TRY(probe.open(data, n, false, why, max_pixels));
        const AVStream* st = probe.fmt->streams[probe.stream];
        info.w = st->codecpar->width;
        info.h = st->codecpar->height;
        AVRational r = st->avg_frame_rate;
        if (r.num <= 0 || r.den <= 0) r = st->r_frame_rate;
        info.fps = (r.num > 0 && r.den > 0) ? av_q2d(r) : 0.0;
        info.n_frames = st->nb_frames;
        if (info.n_frames <= 0) {
            AVPacket* pkt = av_packet_alloc();
            if (!pkt) { *why = "out of memory"; return RAD_E_NOMEM; }
            int64_t c = 0, total_pkts = 0;
            while (av_read_frame(probe.fmt, pkt) >= 0) {
                if (++total_pkts > kMaxVideoPackets) {
                    av_packet_unref(pkt);
                    av_packet_free(&pkt);
                    *why = "the video exceeds the server's packet limit";
                    return RAD_E_INVAL;
                }
                if (pkt->stream_index == probe.stream && ++c > kMaxDecodedFrames) {
                    av_packet_unref(pkt);
                    av_packet_free(&pkt);
                    *why = "the video exceeds the server's frame limit";
                    return RAD_E_INVAL;
                }
                av_packet_unref(pkt);
            }
            av_packet_free(&pkt);
            info.n_frames = c;
        }
    }
    if (info.w <= 0 || info.h <= 0) { *why = "the video has no size"; return RAD_E_INVAL; }
    if (info.w > kMaxSourceSide || info.h > kMaxSourceSide) {
        *why = "the video is " + std::to_string(info.w) + "x" + std::to_string(info.h) +
               ", over the server's " + std::to_string(kMaxSourceSide) + "-pixel side limit";
        return RAD_E_INVAL;
    }
    if ((int64_t)info.w * info.h > max_pixels) {
        *why = "the video is " + std::to_string(info.w) + "x" + std::to_string(info.h) +
               ", over the server's " + std::to_string(max_pixels) + "-pixel limit for a frame";
        return RAD_E_INVAL;
    }
    if (info.n_frames <= 0) { *why = "the video holds no frames"; return RAD_E_INVAL; }

    out->info = info;
    out->index = sample(info, user);
    if (out->index.empty()) { *why = "no frames were sampled"; return RAD_E_INVAL; }
    /* Bound cumulative decoded RGB24 memory across all sampled frames so a high-resolution video
     * (or a short stream with a forged nb_frames header) cannot amplify into tens of GiB. */
    constexpr int64_t kMaxVideoTotalBytes = 2LL << 30;
    const int64_t est_frame_bytes = (int64_t)info.w * info.h * 3;
    if (est_frame_bytes > 0 && (int64_t)out->index.size() > kMaxVideoTotalBytes / est_frame_bytes) {
        *why = "the video's " + std::to_string(out->index.size()) + " sampled " +
               std::to_string(info.w) + "x" + std::to_string(info.h) +
               " frames exceed the server's 2 GiB decoded video memory limit";
        return RAD_E_INVAL;
    }
    out->frames.assign(out->index.size(), Frame{});

    Input in;
    RAD_TRY(in.open(data, n, true, why, max_pixels));
    SwsScratch sws;
    size_t next = 0;
    int64_t last_kept = -1;
    int64_t total_rgb_bytes = 0;
    const int s = decode_frames(in, [&](int64_t i, const AVFrame* f) -> int {
        if (f->width <= 0 || f->height <= 0 || f->width > kMaxSourceSide ||
            f->height > kMaxSourceSide || (int64_t)f->width * f->height > max_pixels) {
            *why = "a frame is larger than the server's pixel limit";
            return RAD_E_INVAL;
        }
        /* A frame may be sampled twice when the stream is shorter than its header says; each
         * slot naming this index takes a copy. */
        bool converted = false;
        const int64_t fbytes = (int64_t)f->width * f->height * 3;
        while (next < out->index.size() && out->index[next] == i) {
            if (total_rgb_bytes + fbytes > kMaxVideoTotalBytes) {
                *why = "decoded video frames exceed the server's 2 GiB memory limit";
                return RAD_E_INVAL;
            }
            if (!converted) {
                const int c = to_rgb(f, &sws, &out->frames[next], why);
                if (c < 0) return c;
                converted = true;
            } else {
                out->frames[next] = out->frames[next - 1];
            }
            total_rgb_bytes += fbytes;
            last_kept = (int64_t)next;
            ++next;
        }
        return next >= out->index.size() ? 1 : 0;
    }, why);
    if (s < 0) return s;
    if (last_kept < 0) { *why = "the video decoded to no frame"; return RAD_E_INVAL; }
    /* A stream shorter than its header leaves the last sampled indices unreached. They take the
     * last decoded frame, as a reader that clamps an index past the end would. */
    const int64_t tail_fbytes = (int64_t)out->frames[(size_t)last_kept].rgb.size();
    for (size_t k = next; k < out->index.size(); ++k) {
        if (total_rgb_bytes + tail_fbytes > kMaxVideoTotalBytes) {
            *why = "decoded video frames exceed the server's 2 GiB memory limit";
            return RAD_E_INVAL;
        }
        out->frames[k] = out->frames[(size_t)last_kept];
        total_rgb_bytes += tail_fbytes;
    }
    return RAD_OK;
}

namespace {

/* The frames of a clip open_restoration_clip has checked. */
class ClipReader final : public FrameSource {
public:
    ClipReader(std::vector<uint8_t> data, int64_t max_pixels)
        : data_(std::move(data)), max_pixels_(max_pixels) {}
    ~ClipReader() override {
        av_packet_free(&pkt_);
        av_frame_free(&frame_);
        av_frame_free(&last_);
    }
    int rewind(std::string* why) override {
        std::string w_buf;
        if (!why) why = &w_buf;
        if (!pkt_) pkt_ = av_packet_alloc();
        if (!frame_) frame_ = av_frame_alloc();
        if (!last_) last_ = av_frame_alloc();
        if (!pkt_ || !frame_ || !last_) { *why = "out of memory"; return RAD_E_NOMEM; }
        av_frame_unref(last_);
        return in_.emplace().open(data_.data(), data_.size(), true, why, max_pixels_);
    }
    int next(Frame* out, std::string* why) override {
        std::string w_buf;
        if (!why) why = &w_buf;
        for (;;) {
            int r = avcodec_receive_frame(in_->dec, frame_);
            if (r >= 0) {
                av_frame_unref(last_);
                if (av_frame_ref(last_, frame_) < 0) {
                    av_frame_unref(frame_);
                    *why = "out of memory";
                    return RAD_E_NOMEM;
                }
                const int status = to_rgb(frame_, &sws_, out, why);
                av_frame_unref(frame_);
                return status;
            }
            if (r == AVERROR(EAGAIN)) {
                /* An empty packet repeats the last decoded frame (matching decode_frames). */
                for (;;) {
                    av_packet_unref(pkt_);
                    r = av_read_frame(in_->fmt, pkt_);
                    if (r < 0) break;
                    if (pkt_->stream_index != in_->stream) continue;
                    if (pkt_->size == 0) {
                        av_packet_unref(pkt_);
                        if (!last_->buf[0]) continue;
                        return to_rgb(last_, &sws_, out, why);
                    }
                    break;
                }
                if (r >= 0 || r == AVERROR_EOF) r = avcodec_send_packet(in_->dec, r < 0 ? nullptr : pkt_);
                av_packet_unref(pkt_);
                if (r >= 0) continue;
            }
            *why = "decoding failed (" + averr(r) + ")";
            return RAD_E_INVAL;
        }
    }

private:
    std::vector<uint8_t> data_;
    int64_t              max_pixels_;
    std::optional<Input> in_;
    AVPacket*            pkt_ = nullptr;
    AVFrame*             frame_ = nullptr;
    AVFrame*             last_ = nullptr;
    SwsScratch           sws_;
};

}  /* namespace */

int open_restoration_clip(std::vector<uint8_t> data, int max_frames, int max_side,
                          int64_t decoder_pixel_limit, std::unique_ptr<FrameSource>* clip,
                          int* fps_num, int* fps_den, std::string* why, std::shared_ptr<AacTrack>* audio) {
    std::string w_buf;
    if (!why) why = &w_buf;
    if (data.empty() || !clip || !fps_num || !fps_den || max_frames <= 0 || max_side <= 0) {
        *why = "empty or invalid restoration clip arguments";
        return RAD_E_INVAL;
    }
    Input in;
    RAD_TRY(in.open(data.data(), data.size(), true, why, decoder_pixel_limit));
    std::shared_ptr<AacTrack> track;
    if (in.fmt->nb_streams > 1) {
        if (!audio || in.fmt->nb_streams != 2) {
            *why = "clip requires one video track and at most one AAC audio track";
            return RAD_E_INVAL;
        }
        const auto* stream = in.fmt->streams[1 - in.stream];
        const auto* cp = stream->codecpar;
#ifdef AV_PROFILE_AAC_LOW
        constexpr int lc = AV_PROFILE_AAC_LOW;
#else
        constexpr int lc = FF_PROFILE_AAC_LOW;
#endif
        if (cp->codec_type != AVMEDIA_TYPE_AUDIO || cp->codec_id != AV_CODEC_ID_AAC || cp->profile != lc ||
            cp->codec_tag != MKTAG('m', 'p', '4', 'a') || cp->extradata_size < 2 || cp->extradata_size > 64 ||
            (cp->extradata[0] >> 3) != 2 || (cp->extradata[1] & 4) ||
            (cp->sample_rate != 48000 && cp->sample_rate != 44100 && cp->sample_rate != 32000) ||
            (cp->ch_layout.nb_channels != 1 && cp->ch_layout.nb_channels != 2) ||
            av_cmp_q(stream->time_base, {1, cp->sample_rate}) || stream->start_time != 0 ||
            stream->duration <= 0 || stream->nb_frames < 1 || stream->nb_frames > kMaxAacPackets) {
            *why = "audio requires a bounded zero-based mono or stereo AAC-LC track at 32, 44.1 or 48 kHz";
            return RAD_E_INVAL;
        }
        track = std::make_shared<AacTrack>();
        if (!track->codec || avcodec_parameters_copy(track->codec, cp) < 0 ||
            av_dict_copy(&track->metadata, stream->metadata, 0) < 0) return RAD_E_NOMEM;
        track->index = stream->index;
        track->disposition = stream->disposition;
        track->samples = stream->duration;
        track->packets.reserve(stream->nb_frames);
    }
    const AVStream* st = in.fmt->streams[in.stream];
    const int w = st->codecpar->width, h = st->codecpar->height;
    if (w < 1 || h < 1 || w > max_side || h > max_side || st->nb_frames > max_frames) {
        *why = "source dimensions or frame count exceed the restoration model limit";
        return RAD_E_SHAPE;
    }
    const auto rate = st->avg_frame_rate, tb = st->time_base;
    if (rate.num <= 0 || rate.den <= 0 || tb.num <= 0 || tb.den <= 0) {
        *why = "video upscaling requires a known constant frame rate";
        return RAD_E_INVAL;
    }
    if (track) {
        // Edit-list durations must represent both frame periods and individual AAC samples.
        const auto scale = std::lcm(int64_t(rate.num), int64_t(track->codec->sample_rate));
        if (scale > INT32_MAX) {
            *why = "video and AAC clocks exceed the MP4 time scale";
            return RAD_E_INVAL;
        }
        track->movie_timescale = static_cast<int>(scale);
    }
    const auto period = av_inv_q(rate);
#if LIBAVFORMAT_VERSION_MAJOR >= 61
    const auto* matrix = av_packet_side_data_get(st->codecpar->coded_side_data,
                                                 st->codecpar->nb_coded_side_data, AV_PKT_DATA_DISPLAYMATRIX);
#else
    const auto* matrix = av_stream_get_side_data(st, AV_PKT_DATA_DISPLAYMATRIX, nullptr);
#endif
    if (matrix) {
        *why = "display transforms are unsupported for video upscaling";
        return RAD_E_INVAL;
    }
    int decoded = 0;
    int64_t end = 0;
    bool last_duration_known = false;
    const int status = decode_frames(in, [&](int64_t i, const AVFrame* f) -> int {
        if (i >= max_frames || f->width != w || f->height != h) {
            *why = "video exceeds the frame limit or changes dimensions";
            return RAD_E_SHAPE;
        }
        const int64_t next = av_rescale_q(i + 1, period, tb);
#if LIBAVUTIL_VERSION_MAJOR >= 58
        const auto duration = f->duration;
#else
        const auto duration = f->pkt_duration;
#endif
        if (f->pts == AV_NOPTS_VALUE || f->pts != end || next <= end ||
            (track && av_compare_ts(next, tb, i + 1, period) != 0) ||
            (duration > 0 && duration != next - end)) {
            *why = "variable, offset or missing presentation timing is unsupported for video upscaling";
            return RAD_E_INVAL;
        }
        if (f->sample_aspect_ratio.num > 0 && f->sample_aspect_ratio.num != f->sample_aspect_ratio.den) {
            *why = "video upscaling requires square pixels";
            return RAD_E_INVAL;
        }
        const auto* pixel_format = av_pix_fmt_desc_get(static_cast<AVPixelFormat>(f->format));
        if (!pixel_format || (pixel_format->flags & AV_PIX_FMT_FLAG_ALPHA) ||
            f->color_trc == AVCOL_TRC_SMPTE2084 || f->color_trc == AVCOL_TRC_ARIB_STD_B67) {
            *why = "video upscaling requires SDR frames without an alpha channel";
            return RAD_E_INVAL;
        }
        end = next;
        last_duration_known = duration > 0;
        ++decoded;
        return RAD_OK;
    }, why, track.get());
    if (status < 0) return status;
    if (!decoded || (st->nb_frames > 0 && st->nb_frames != decoded) ||
        (st->duration != AV_NOPTS_VALUE ? st->duration != end : !last_duration_known)) {
        *why = "source frame count or duration does not match a complete constant-rate clip";
        return RAD_E_INVAL;
    }
    if (track && (track->packets.empty() ||
        track->packets.size() != size_t(in.fmt->streams[track->index]->nb_frames) ||
        track->packets.back()->pts + track->packets.back()->duration != track->samples)) {
        *why = "AAC packet timeline does not cover the declared soundtrack";
        return RAD_E_INVAL;
    }
    if (audio) *audio = std::move(track);
    *fps_num = rate.num;
    *fps_den = rate.den;
    auto reader = std::make_unique<ClipReader>(std::move(data), decoder_pixel_limit);
    RAD_TRY(reader->rewind(why));
    reader->width = w;
    reader->height = h;
    reader->frames = decoded;
    *clip = std::move(reader);
    return RAD_OK;
}

/* ================================================================== audio */

namespace {

/* The only audio demuxers a request may reach, chosen as kFormats is: formats that hold one
 * stream of samples and cannot name another file. */
constexpr const char* kAudioFormats = "wav,w64,mp3,flac,ogg,mov,mp4,m4a,matroska,webm,aac,aiff";

struct AudioIn {
    MemIO            io;
    AVIOContext*     avio = nullptr;
    AVFormatContext* fmt = nullptr;
    AVCodecContext*  dec = nullptr;
    SwrContext*      swr = nullptr;
    int              stream = -1;

    ~AudioIn() {
        if (swr) swr_free(&swr);
        if (dec) avcodec_free_context(&dec);
        if (fmt) avformat_close_input(&fmt);
        if (avio) {
            av_freep(&avio->buffer);
            avio_context_free(&avio);
        }
    }

    int open(const uint8_t* data, size_t n, std::string* why) {
        RAD_TRY(open_mem_format(&io, &avio, &fmt, data, n, kAudioFormats, nullptr,
                                "not a recognised audio format", why));
        int e = 0;
        const bool no_header = (fmt->ctx_flags & AVFMTCTX_NOHEADER) != 0;
        if (!no_header) {
            if (fmt->nb_streams == 0) {
                *why = "the audio media declares no streams in its header";
                return RAD_E_INVAL;
            }
            fmt->max_streams = (int)fmt->nb_streams;
        }
        /* Discard non-audio tracks and keep stream probing single-threaded with a minimal pixel
         * cap so a multimedia container (MP4/MKV/WebM) carrying a huge or fuzzed video track
         * cannot trigger an OOM bomb or FF_THREAD_FRAME teardown deadlock on audio endpoints. */
        std::vector<AVDictionary*> sopts(fmt->nb_streams, nullptr);
        for (unsigned i = 0; i < fmt->nb_streams; ++i) {
            if (!fmt->streams[i]->codecpar ||
                fmt->streams[i]->codecpar->codec_type != AVMEDIA_TYPE_AUDIO) {
                fmt->streams[i]->discard = AVDISCARD_ALL;
                av_dict_set(&sopts[i], "max_pixels", "1", 0);
            }
            av_dict_set(&sopts[i], "threads", "1", 0);
        }
        e = avformat_find_stream_info(fmt, sopts.empty() ? nullptr : sopts.data());
        for (AVDictionary* d : sopts) av_dict_free(&d);
        if (e < 0) { *why = "could not read the stream headers (" + averr(e) + ")"; return RAD_E_INVAL; }
        if (fmt->nb_streams == 0) {
            *why = "the audio media holds no streams";
            return RAD_E_INVAL;
        }
        if (no_header) {
            for (unsigned i = 0; i < fmt->nb_streams; ++i) {
                if (!fmt->streams[i]->codecpar ||
                    fmt->streams[i]->codecpar->codec_type != AVMEDIA_TYPE_AUDIO)
                    fmt->streams[i]->discard = AVDISCARD_ALL;
            }
        }
        const AVCodec* codec = nullptr;
        stream = av_find_best_stream(fmt, AVMEDIA_TYPE_AUDIO, -1, -1, &codec, 0);
        if (stream < 0 || !codec) { *why = "no sound in it: the media holds no audio stream"; return RAD_E_INVAL; }
        dec = avcodec_alloc_context3(codec);
        if (!dec) { *why = "out of memory"; return RAD_E_NOMEM; }
        e = avcodec_parameters_to_context(dec, fmt->streams[stream]->codecpar);
        if (e < 0) { *why = "decoder setup failed (" + averr(e) + ")"; return RAD_E_INVAL; }
        dec->thread_count = 1;
        e = avcodec_open2(dec, codec, nullptr);
        if (e < 0) { *why = std::string("no decoder for ") + codec->name + " (" + averr(e) + ")"; return RAD_E_UNSUPPORTED; }
        return RAD_OK;
    }
};

}  /* namespace */

int decode_audio(const uint8_t* data, size_t n, int32_t rate, int64_t max_samples,
                 std::vector<float>* out, std::string* why, int32_t out_channels) {
    std::string w;
    if (!why) why = &w;
    if (!out) { *why = "null output buffer"; return RAD_E_INVAL; }
    out->clear();
    if (!data || n == 0) { *why = "empty"; return RAD_E_INVAL; }
    if (rate <= 0 || max_samples <= 0 || out_channels <= 0 || out_channels > 64) {
        *why = "no sample rate, channel count, or length to decode to";
        return RAD_E_INVAL;
    }
    AudioIn in;
    RAD_TRY(in.open(data, n, why));
    AVCodecContext* dec = in.dec;
    const int channels = dec->ch_layout.nb_channels > 0 ? dec->ch_layout.nb_channels : 1;
    if (channels < 1 || channels > 64) {
        *why = "the audio stream states an unsupported channel count (" +
               std::to_string(channels) + ")";
        return RAD_E_INVAL;
    }
    if (dec->sample_rate < 100 || dec->sample_rate > 384000) {
        *why = "the audio stream states an unsupported sample rate (" +
               std::to_string(dec->sample_rate) + " Hz)";
        return RAD_E_INVAL;
    }
    /* Kept channels are gathered interleaved and laid channel-major at the end. */
    const bool keep = out_channels > 1 && channels == out_channels;
    std::vector<float> il;
    auto frames = [&] { return keep ? (int64_t)(il.size() / channels) : (int64_t)out->size(); };

    /* Resampled at the source's own layout, float interleaved; the mono mean is taken after. A
     * layout the stream does not state is taken as `channels` unordered channels. */
    AVChannelLayout layout{};
    if (av_channel_layout_check(&dec->ch_layout)) av_channel_layout_copy(&layout, &dec->ch_layout);
    else av_channel_layout_default(&layout, channels);
    int e = swr_alloc_set_opts2(&in.swr, &layout, AV_SAMPLE_FMT_FLT, rate, &layout,
                                (AVSampleFormat)dec->sample_fmt, dec->sample_rate, 0, nullptr);
    av_channel_layout_uninit(&layout);
    if (e >= 0 && !in.swr) e = AVERROR(ENOMEM);
    if (e >= 0) e = swr_init(in.swr);
    if (e < 0) {
        *why = "no resampler for this audio (" + averr(e) + ")";
        return RAD_E_UNSUPPORTED;
    }

    std::vector<float> buf;
    constexpr int kResampleChunk = 65536;
    const int chunk_frames = std::max(1, kResampleChunk / channels);
    auto take = [&](const uint8_t** src, int n_in) -> int {
        const uint8_t** cur_src = src;
        int cur_in = n_in;
        while (frames() < max_samples) {
            const int64_t remain = max_samples - frames();
            const int want = (int)std::min<int64_t>(remain, chunk_frames);
            if (want <= 0) break;
            buf.resize((size_t)want * (size_t)channels);
            uint8_t* dst = reinterpret_cast<uint8_t*>(buf.data());
            const int got = swr_convert(in.swr, &dst, want, cur_src, cur_in);
            if (got < 0) { *why = "resampling failed (" + averr(got) + ")"; return RAD_E_INVAL; }
            cur_src = nullptr;
            cur_in = 0;
            if (got == 0) break;
            for (int i = 0; i < got && frames() < max_samples; ++i) {
                if (keep) {
                    il.insert(il.end(), buf.begin() + (size_t)i * channels,
                              buf.begin() + (size_t)(i + 1) * channels);
                    continue;
                }
                float s = 0.0f;
                for (int c = 0; c < channels; ++c) s += buf[(size_t)i * channels + c];
                out->push_back(channels == 1 ? s : s / (float)channels);
            }
            if (got < want) break;
        }
        return 0;
    };

    AVPacket* pkt = av_packet_alloc();
    AVFrame* f = av_frame_alloc();
    if (!pkt || !f) {
        av_packet_free(&pkt);
        av_frame_free(&f);
        *why = "out of memory";
        return RAD_E_NOMEM;
    }
    constexpr int64_t kMaxAudioPackets = 2000000;
    constexpr int64_t kMaxZeroSampleFrames = 4096;
    int st = RAD_OK;
    int64_t pkts = 0, zero_frames = 0;
    bool done = false, pending_pkt = false;
    while (!done && frames() < max_samples) {
        if (!pending_pkt) {
            e = av_read_frame(in.fmt, pkt);
            if (e == AVERROR_EOF) {
                avcodec_send_packet(dec, nullptr);   /* drain */
                done = true;
            } else if (e < 0) {
                *why = "demuxing failed (" + averr(e) + ")";
                st = RAD_E_INVAL;
                break;
            } else if (++pkts > kMaxAudioPackets) {
                av_packet_unref(pkt);
                *why = "the audio media exceeds the server's packet limit";
                st = RAD_E_INVAL;
                break;
            }
        }
        if (!done) {
            if (pkt->stream_index != in.stream) {
                av_packet_unref(pkt);
                pending_pkt = false;
                continue;
            }
            e = avcodec_send_packet(dec, pkt);
            if (e == AVERROR(EAGAIN)) {
                pending_pkt = true;
            } else {
                pending_pkt = false;
                av_packet_unref(pkt);
                if (e < 0) { *why = "the audio would not decode (" + averr(e) + ")"; st = RAD_E_INVAL; break; }
            }
        }
        int64_t drained = 0;
        while ((e = avcodec_receive_frame(dec, f)) >= 0) {
            ++drained;
            const int f_ch = f->ch_layout.nb_channels > 0 ? f->ch_layout.nb_channels : 1;
            if (f->format != dec->sample_fmt || f_ch != channels ||
                (f->sample_rate > 0 && f->sample_rate != dec->sample_rate)) {
                *why = "audio stream changed format, channels, or sample rate mid-stream";
                st = RAD_E_INVAL;
                av_frame_unref(f);
                break;
            }
            if (f->nb_samples <= 0) {
                av_frame_unref(f);
                if (++zero_frames > kMaxZeroSampleFrames) {
                    *why = "the audio stream produced too many empty frames";
                    st = RAD_E_INVAL;
                    break;
                }
                continue;
            }
            zero_frames = 0;
            if ((st = take(const_cast<const uint8_t**>(f->extended_data), f->nb_samples)) < 0) {
                av_frame_unref(f);
                break;
            }
            av_frame_unref(f);
        }
        if (st < 0) break;
        if (e == AVERROR(EAGAIN) && pending_pkt && drained == 0) {
            *why = "audio decoding stalled on malformed input";
            st = RAD_E_INVAL;
            break;
        }
        if (e != AVERROR(EAGAIN) && e != AVERROR_EOF) { *why = "the audio would not decode (" + averr(e) + ")"; st = RAD_E_INVAL; break; }
    }
    /* Flush what the resampler still holds. */
    if (st == RAD_OK && frames() < max_samples) st = take(nullptr, 0);
    av_packet_free(&pkt);
    av_frame_free(&f);
    if (st < 0) return st;
    if (keep) {
        const size_t m = il.size() / channels;
        out->resize(il.size());
        for (size_t i = 0; i < m; ++i)
            for (int c = 0; c < channels; ++c) (*out)[c * m + i] = il[i * channels + c];
    } else if (out_channels > 1) {
        const size_t m = out->size();
        out->resize(m * out_channels);
        for (int32_t c = 1; c < out_channels; ++c) std::copy_n(out->begin(), m, out->begin() + c * m);
    }
    if (out->empty()) { *why = "the audio decoded to no samples"; return RAD_E_INVAL; }
    return RAD_OK;
}

namespace {

/* The H.264 encoder the round trip uses: libx264, the reference's, else libopenh264 (the published
 * image carries libopenh264 and no libx264). Not any H.264 encoder: the hardware ones need a device
 * context this path does not set up. */
const AVCodec* h264_encoder() {
    for (const char* name : { "libx264", "libopenh264" })
        if (const AVCodec* c = avcodec_find_encoder_by_name(name)) return c;
    return nullptr;
}

}  /* namespace */

bool h264_roundtrip_available() {
    return h264_encoder() && avcodec_find_decoder(AV_CODEC_ID_H264);
}

/* PyAV's single-frame round trip: VideoFrame.from_ndarray(rgb24).reformat("yuv420p") (plain
 * SWS_BILINEAR, BT.601 coefficients, limited-range output), libx264 with the given crf, then the
 * decoded frame's to_ndarray("rgb24"), which to_rgb reproduces. Without libx264, libopenh264 takes
 * the frame at a quantiser held at the crf, about the compression libx264's crf gives a single intra
 * frame, so the first frame is close to the reference's but not exact. libopenh264 takes no side
 * under 16, so a smaller picture is encoded with its last row and column repeated out to 16 and
 * the decoded frame cut back. */
int h264_roundtrip(const Frame& in, int32_t crf, Frame* out, std::string* why) {
    std::string w;
    if (!why) why = &w;
    const int W = in.w & ~1, H = in.h & ~1;
    if (W <= 0 || H <= 0) { *why = "the picture is smaller than 2x2"; return RAD_E_INVAL; }
    const AVCodec* enc = h264_encoder();
    const AVCodec* dcd = avcodec_find_decoder(AV_CODEC_ID_H264);
    if (!enc) { *why = "this libavcodec has no H.264 encoder"; return RAD_E_UNSUPPORTED; }
    if (!dcd) { *why = "this libavcodec has no H.264 decoder"; return RAD_E_UNSUPPORTED; }
    const bool x264 = !std::strcmp(enc->name, "libx264");
    const int EW = x264 ? W : std::max(W, 16), EH = x264 ? H : std::max(H, 16);
    AVCodecContext* ec = avcodec_alloc_context3(enc);
    AVCodecContext* dc = avcodec_alloc_context3(dcd);
    AVFrame* yuv = av_frame_alloc();
    AVFrame* dec = av_frame_alloc();
    AVPacket* pkt = av_packet_alloc();
    SwsContext* sws = nullptr;
    int st = RAD_OK;
    auto fail = [&](const char* what, int e) {
        *why = std::string(what) + (e < 0 ? " (" + averr(e) + ")" : std::string());
        st = e == AVERROR(ENOMEM) ? RAD_E_NOMEM : RAD_E_INVAL;
    };
    bool got = false;
    if (!ec || !dc || !yuv || !dec || !pkt) {
        *why = "out of memory";
        st = RAD_E_NOMEM;
    } else {
        ec->width = EW;
        ec->height = EH;
        ec->pix_fmt = AV_PIX_FMT_YUV420P;
        ec->time_base = AVRational{ 1, 1 };
        ec->framerate = AVRational{ 1, 1 };
        /* PyAV's codec defaults: as many threads as the machine has, splitting each frame into
         * that many slices, which shapes the bitstream. */
        ec->thread_count = 0;
        ec->thread_type = FF_THREAD_SLICE;
        if (x264) {
            av_opt_set(ec->priv_data, "preset", "veryfast", 0);
            av_opt_set(ec->priv_data, "crf", std::to_string(crf).c_str(), 0);
        } else {
            /* libopenh264's rate control held between qmin and qmax: its "off" mode encodes at the
             * layer quantiser FFmpeg leaves at the library's default and ignores both. */
            ec->qmin = ec->qmax = std::clamp(crf, 1, 51);
            av_opt_set(ec->priv_data, "rc_mode", "quality", 0);
        }
        int e = avcodec_open2(ec, enc, nullptr);
        if (e < 0) fail(x264 ? "opening libx264" : "opening the H.264 encoder", e);
        if (st == RAD_OK && (e = avcodec_open2(dc, dcd, nullptr)) < 0) fail("opening the H.264 decoder", e);
        if (st == RAD_OK) {
            yuv->format = AV_PIX_FMT_YUV420P;
            yuv->width = EW;
            yuv->height = EH;
            if ((e = av_frame_get_buffer(yuv, 0)) < 0) fail("allocating a frame", e);
        }
        if (st == RAD_OK) {
            sws = sws_getContext(EW, EH, AV_PIX_FMT_RGB24, EW, EH, AV_PIX_FMT_YUV420P, SWS_BILINEAR,
                                 nullptr, nullptr, nullptr);
            if (!sws) fail("no RGB to yuv420p conversion", 0);
        }
        if (st == RAD_OK) {
            /* The source rows into a padded RGB frame: the scaler reads whole vectors past a tight
             * row's end. */
            AVFrame* rgb = av_frame_alloc();
            if (!rgb) fail("out of memory", AVERROR(ENOMEM));
            else {
                rgb->format = AV_PIX_FMT_RGB24;
                rgb->width = EW;
                rgb->height = EH;
                if ((e = av_frame_get_buffer(rgb, 0)) < 0) fail("allocating a frame", e);
                else {
                    for (int y = 0; y < EH; ++y) {
                        uint8_t* row = rgb->data[0] + (ptrdiff_t)y * rgb->linesize[0];
                        std::memcpy(row, in.rgb.data() + (size_t)std::min(y, H - 1) * in.w * 3,
                                    (size_t)W * 3);
                        for (int x = W; x < EW; ++x) std::memcpy(row + x * 3, row + (W - 1) * 3, 3);
                    }
                    if (sws_scale(sws, rgb->data, rgb->linesize, 0, EH, yuv->data, yuv->linesize) != EH)
                        fail("colour conversion failed", 0);
                }
                av_frame_free(&rgb);
            }
        }
        /* Encode the frame and flush; every packet goes straight to the decoder. */
        for (int pass = 0; st == RAD_OK && pass < 2; ++pass) {
            yuv->pts = 0;
            if ((e = avcodec_send_frame(ec, pass == 0 ? yuv : nullptr)) < 0) { fail("encoding", e); break; }
            while (st == RAD_OK && (e = avcodec_receive_packet(ec, pkt)) >= 0) {
                if ((e = avcodec_send_packet(dc, pkt)) < 0) fail("decoding", e);
                av_packet_unref(pkt);
            }
            if (st == RAD_OK && e != AVERROR(EAGAIN) && e != AVERROR_EOF) fail("encoding", e);
        }
        if (st == RAD_OK) avcodec_send_packet(dc, nullptr);
        while (st == RAD_OK && (e = avcodec_receive_frame(dc, dec)) >= 0) {
            if (!got) {
                SwsScratch back;
                st = to_rgb(dec, &back, out, why);
                got = st == RAD_OK;
                if (got && (out->w != W || out->h != H)) {
                    if (out->w < W || out->h < H) {
                        fail("the round trip decoded to a smaller frame", 0);
                        got = false;
                    } else {
                        for (int y = 0; y < H; ++y)
                            std::memmove(out->rgb.data() + (size_t)y * W * 3,
                                         out->rgb.data() + (size_t)y * out->w * 3, (size_t)W * 3);
                        out->rgb.resize((size_t)W * H * 3);
                        out->w = W;
                        out->h = H;
                    }
                }
            }
            av_frame_unref(dec);
        }
        if (st == RAD_OK && !got) fail("the round trip decoded to no frame", 0);
    }
    sws_freeContext(sws);
    av_packet_free(&pkt);
    av_frame_free(&yuv);
    av_frame_free(&dec);
    avcodec_free_context(&ec);
    avcodec_free_context(&dc);
    return st;
}

#endif  /* RAD_HAVE_FFMPEG */

}  /* namespace mm */
}  /* namespace rad */
