// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <vector>

extern "C" {
#include <libavformat/avformat.h>
}

namespace rad::mm {

// Owned compressed packets from one MP4 track, in its original sample clock.
struct AacTrack {
    AVCodecParameters* codec = avcodec_parameters_alloc();
    AVDictionary* metadata = nullptr;
    int index = 0, disposition = 0, movie_timescale = 0;
    int64_t samples = 0;
    std::vector<AVPacket*> packets;
    size_t bytes = 0;

    AacTrack() = default;
    AacTrack(const AacTrack&) = delete;
    AacTrack& operator=(const AacTrack&) = delete;
    ~AacTrack() {
        for (auto* packet : packets) av_packet_free(&packet);
        avcodec_parameters_free(&codec);
        av_dict_free(&metadata);
    }
};

} // namespace rad::mm
