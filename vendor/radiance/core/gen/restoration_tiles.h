// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace rad::gen {

class RestorationTiles {
public:
    RestorationTiles(int source_width, int source_height, int factor, int tile_side = 1024);
    /* The tiles a picture takes, without allocating its sums. */
    static size_t count(int source_width, int source_height, int factor, int tile_side);

    int width() const { return width_; }
    int height() const { return height_; }
    size_t tile_count() const { return tiles_.size(); }

    // RGB, interleaved. The VAE input and the decoded tiles use [0, 1] before stitching.
    std::vector<float> prepare(std::span<const uint8_t> source, size_t tile) const;
    void blend(std::span<const float> decoded);
    // Decoded bf16 samples in [-1, 1], mapped to [0, 1] and clamped inline without a temporary tile.
    void blend_bf16(std::span<const uint16_t> decoded);
    std::vector<float> finish() &&;

private:
    struct Tile {
        int x, y;
        bool left, right, top, bottom;
    };
    struct Cubic {
        std::array<int, 4> offset;
        std::array<float, 4> weight;
    };

    int source_width_, source_height_, factor_, side_, width_, height_;
    std::vector<Tile> tiles_;
    std::vector<Cubic> cubic_;
    std::vector<float> window_, sum_, weights_;
    size_t next_tile_ = 0;
};

/* A clip's upscaled frames cut alike into tiles of at most `tile_side` a side, overlapping by at
 * least a quarter as RestorationTiles' do and placed at multiples of `multiple`: the same tiles,
 * Hann weights and seams in every frame and window. The tiles run one after another, each blended
 * in place over those before it by its share of each pixel, its weight over the weights of itself
 * and the tiles before it, so the frames hold the weighted mean without sums. */
class ClipTiles {
public:
    struct Tile {
        int x, y, width, height;
    };
    ClipTiles(int width, int height, int tile_side, int multiple);
    const std::vector<Tile>& tiles() const { return tiles_; }
    /* Tile `index`'s shares of its pixels, [height, width]: 1 where no tile before it reaches. */
    std::vector<float> shares(size_t index) const;
    /* Copies `source`'s pixels under `tile`, resized `factor` times as mm::resize_lanczos_rgb
     * resizes the whole frame, to `out` as RGB floats in [0, 255]; the tile's place and sides are
     * multiples of the factor. */
    static void stage(std::span<const uint8_t> source, int source_width, int source_height, int factor,
                      const Tile& tile, float* out);

private:
    struct Axis {
        Axis(int length, int tile_side, int multiple);
        /* The weight of the tile at starts[tile] at pixel p of the frame, and the sum of the
         * weights there of the tiles before `end`. */
        float weight(size_t tile, int p) const;
        float sum(size_t end, int p) const;
        std::vector<int> starts;
        int size;
        std::vector<float> window;
    };
    Axis columns_, rows_;
    std::vector<Tile> tiles_;
};

} // namespace rad::gen
