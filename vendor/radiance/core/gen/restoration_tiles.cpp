// SPDX-License-Identifier: Apache-2.0
#include "restoration_tiles.h"
#include "mm/imaging.h"
#include "rad_plugin.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <utility>

namespace rad::gen {
namespace {

constexpr int channels = 3;

std::vector<int> positions(int length, int size) {
    const int end = std::max(0, length - size);
    const int stride = std::max(1, static_cast<int>(3LL * size / 4));
    std::vector<int> result;
    for (int p = 0; p < end; p += std::min(stride, end - p))
        result.push_back(p);
    result.push_back(end);
    return result;
}

int scaled_side(int side, int factor) {
    if ((factor != 1 && factor != 2 && factor != 4) || side <= 0 ||
        side > std::numeric_limits<int>::max() / factor)
        throw std::invalid_argument("invalid restoration geometry");
    return side * factor;
}

float cubic_inner(float x) {
    constexpr float a = -0.75f;
    return ((a + 2) * x - (a + 3)) * x * x + 1;
}

float cubic_outer(float x) {
    constexpr float a = -0.75f;
    return ((a * x - 5 * a) * x + 8 * a) * x - 4 * a;
}

float window_weight(const std::vector<float>& window, int p, bool first, bool last) {
    return (p < static_cast<int>(window.size()) / 2 ? first : last) ? 1.0f : window[p];
}

std::vector<float> hann(int size) {
    std::vector<float> window(size);
    if (size == 1) {
        window[0] = 1.0f;
    } else {
        for (int p = 0; p < size; ++p)
            window[p] = 0.5f - 0.5f * std::cos(2 * std::numbers::pi_v<float> * p / size);
    }
    return window;
}

} // namespace

size_t RestorationTiles::count(int source_width, int source_height, int factor, int tile_side) {
    return positions(source_width, tile_side / factor).size() *
           positions(source_height, tile_side / factor).size();
}

RestorationTiles::RestorationTiles(int source_width, int source_height, int factor, int tile_side)
    : source_width_(source_width), source_height_(source_height), factor_(factor), side_(tile_side),
      width_(scaled_side(source_width, factor)), height_(scaled_side(source_height, factor)) {
    if (side_ <= 0 || side_ % factor_)
        throw std::invalid_argument("restoration tile must be divisible by the scale");
    const int input_side = side_ / factor_;
    const auto xs = positions(source_width_, input_side);
    const auto ys = positions(source_height_, input_side);
    for (size_t row = 0; row < ys.size(); ++row) {
        for (size_t col = 0; col < xs.size(); ++col) {
            tiles_.push_back({xs[col], ys[row], col == 0, col + 1 == xs.size(),
                              row == 0, row + 1 == ys.size()});
        }
    }
    window_ = hann(side_);

    if (factor_ > 1) {
        cubic_.resize(side_);
        for (int p = 0; p < side_; ++p) {
            const float src = (p + 0.5f) / factor_ - 0.5f;
            const int base = static_cast<int>(std::floor(src));
            const float frac = src - base;
            cubic_[p].weight = {cubic_outer(frac + 1), cubic_inner(frac),
                                cubic_inner(1 - frac), cubic_outer(2 - frac)};
            for (int tap = 0; tap < 4; ++tap)
                cubic_[p].offset[tap] = std::clamp(base + tap - 1, 0, input_side - 1);
        }
    }
    const auto pixels = static_cast<size_t>(width_) * height_;
    sum_.resize(pixels * channels);
    weights_.resize(pixels);
}

std::vector<float> RestorationTiles::prepare(std::span<const uint8_t> source, size_t index) const {
    if (source.size() != static_cast<size_t>(source_width_) * source_height_ * channels)
        throw std::invalid_argument("restoration source size does not match its geometry");
    const Tile& tile = tiles_.at(index);
    const auto input = [&](int x, int y, int c) {
        x = std::min(x + tile.x, source_width_ - 1);
        y = std::min(y + tile.y, source_height_ - 1);
        return static_cast<float>(source[(static_cast<size_t>(y) * source_width_ + x) * channels + c]) / 255.0f;
    };
    std::vector<float> prepared(static_cast<size_t>(side_) * side_ * channels);
    if (factor_ == 1) {
        for (int y = 0; y < side_; ++y)
            for (int x = 0; x < side_; ++x)
                for (int c = 0; c < channels; ++c)
                    prepared[(static_cast<size_t>(y) * side_ + x) * channels + c] = input(x, y, c);
        return prepared;
    }

    const int source_rows = side_ / factor_;
    std::vector<float> horizontal(static_cast<size_t>(source_rows) * side_ * channels);
    for (int y = 0; y < source_rows; ++y) {
        for (int x = 0; x < side_; ++x) {
            const auto& k = cubic_[x];
            for (int c = 0; c < channels; ++c) {
                float v = 0;
                for (int tap = 0; tap < 4; ++tap)
                    v += input(k.offset[tap], y, c) * k.weight[tap];
                horizontal[(static_cast<size_t>(y) * side_ + x) * channels + c] = v;
            }
        }
    }
    for (int y = 0; y < side_; ++y) {
        const auto& k = cubic_[y];
        for (int x = 0; x < side_; ++x) {
            for (int c = 0; c < channels; ++c) {
                float v = 0;
                for (int tap = 0; tap < 4; ++tap)
                    v += horizontal[(static_cast<size_t>(k.offset[tap]) * side_ + x) * channels + c] * k.weight[tap];
                prepared[(static_cast<size_t>(y) * side_ + x) * channels + c] = std::clamp(v, 0.0f, 1.0f);
            }
        }
    }
    return prepared;
}

void RestorationTiles::blend(std::span<const float> decoded) {
    if (decoded.size() != static_cast<size_t>(side_) * side_ * channels)
        throw std::invalid_argument("restoration tile size does not match its geometry");
    const Tile& tile = tiles_.at(next_tile_);
    const int x0 = tile.x * factor_, y0 = tile.y * factor_;
    const int rows = std::min(side_, height_ - y0), cols = std::min(side_, width_ - x0);
    for (int y = 0; y < rows; ++y) {
        const float wy = window_weight(window_, y, tile.top, tile.bottom);
        for (int x = 0; x < cols; ++x) {
            const float w = wy * window_weight(window_, x, tile.left, tile.right);
            const size_t dst = static_cast<size_t>(y0 + y) * width_ + x0 + x;
            const size_t src = static_cast<size_t>(y) * side_ + x;
            weights_[dst] += w;
            for (int c = 0; c < channels; ++c)
                sum_[dst * channels + c] += w * decoded[src * channels + c];
        }
    }
    ++next_tile_;
}

void RestorationTiles::blend_bf16(std::span<const uint16_t> decoded) {
    if (decoded.size() != static_cast<size_t>(side_) * side_ * channels)
        throw std::invalid_argument("restoration tile size does not match its geometry");
    const Tile& tile = tiles_.at(next_tile_);
    const int x0 = tile.x * factor_, y0 = tile.y * factor_;
    const int rows = std::min(side_, height_ - y0), cols = std::min(side_, width_ - x0);
    for (int y = 0; y < rows; ++y) {
        const float wy = window_weight(window_, y, tile.top, tile.bottom);
        for (int x = 0; x < cols; ++x) {
            const float w = wy * window_weight(window_, x, tile.left, tile.right);
            const size_t dst = static_cast<size_t>(y0 + y) * width_ + x0 + x;
            const size_t src = static_cast<size_t>(y) * side_ + x;
            weights_[dst] += w;
            for (int c = 0; c < channels; ++c) {
                const float v = std::clamp(rad_bf16_to_f32(decoded[src * channels + c]) * 0.5f + 0.5f,
                                           0.0f, 1.0f);
                sum_[dst * channels + c] += w * v;
            }
        }
    }
    ++next_tile_;
}

std::vector<float> RestorationTiles::finish() && {
    if (next_tile_ != tiles_.size())
        throw std::logic_error("restoration tiles are incomplete");
    for (size_t i = 0; i < weights_.size(); ++i) {
        const float w = std::max(weights_[i], 1e-6f);
        for (int c = 0; c < channels; ++c)
            sum_[i * channels + c] /= w;
    }
    return std::move(sum_);
}

ClipTiles::Axis::Axis(int length, int tile_side, int multiple)
    : size(std::min(length, tile_side)), window(hann(size)) {
    if (multiple <= 0 || length <= 0 || length % multiple || size % multiple)
        throw std::invalid_argument("invalid restoration clip geometry");
    starts = positions(length / multiple, size / multiple);
    for (int& p : starts) p *= multiple;
}

float ClipTiles::Axis::weight(size_t tile, int p) const {
    return window_weight(window, p - starts[tile], tile == 0, tile + 1 == starts.size());
}

float ClipTiles::Axis::sum(size_t end, int p) const {
    float total = 0;
    for (size_t t = 0; t < end; ++t)
        if (p >= starts[t] && p < starts[t] + size) total += weight(t, p);
    return total;
}

ClipTiles::ClipTiles(int width, int height, int tile_side, int multiple)
    : columns_(width, tile_side, multiple), rows_(height, tile_side, multiple) {
    for (const int y : rows_.starts)
        for (const int x : columns_.starts)
            tiles_.push_back({x, y, columns_.size, rows_.size});
}

std::vector<float> ClipTiles::shares(size_t index) const {
    const size_t row = index / columns_.starts.size(), col = index % columns_.starts.size();
    const Tile& tile = tiles_.at(index);
    // A tile's weight is its row's times its column's, so the weights of the tiles before it are
    // the rows above it over every column plus its own row over the columns left of it.
    std::vector<float> above(tile.height), own(tile.height), left(tile.width), all(tile.width), mine(tile.width);
    for (int y = 0; y < tile.height; ++y) {
        above[y] = rows_.sum(row, tile.y + y);
        own[y] = rows_.weight(row, tile.y + y);
    }
    for (int x = 0; x < tile.width; ++x) {
        left[x] = columns_.sum(col, tile.x + x);
        all[x] = columns_.sum(columns_.starts.size(), tile.x + x);
        mine[x] = columns_.weight(col, tile.x + x);
    }
    std::vector<float> shares(static_cast<size_t>(tile.width) * tile.height);
    for (int y = 0; y < tile.height; ++y) {
        for (int x = 0; x < tile.width; ++x) {
            const float weight = own[y] * mine[x], before = above[y] * all[x] + own[y] * left[x];
            shares[static_cast<size_t>(y) * tile.width + x] = before > 0 ? weight / (before + weight) : 1.0f;
        }
    }
    return shares;
}

void ClipTiles::stage(std::span<const uint8_t> source, int source_width, int source_height, int factor,
                      const Tile& tile, float* out) {
    if (source.size() != static_cast<size_t>(source_width) * source_height * channels || tile.x % factor ||
        tile.y % factor || tile.width % factor || tile.height % factor ||
        (tile.x + tile.width) / factor > source_width || (tile.y + tile.height) / factor > source_height)
        throw std::invalid_argument("restoration clip tile does not match its frame");
    // Lanczos reads 3 source pixels each side when upscaling, so a crop this much wider resizes
    // to the same pixels under the tile as the whole frame does.
    constexpr int margin = 4;
    const int x0 = std::max(0, tile.x / factor - margin), y0 = std::max(0, tile.y / factor - margin);
    const int x1 = std::min(source_width, (tile.x + tile.width) / factor + margin);
    const int y1 = std::min(source_height, (tile.y + tile.height) / factor + margin);
    mm::Frame crop{x1 - x0, y1 - y0, {}};
    crop.rgb.resize(static_cast<size_t>(crop.w) * crop.h * channels);
    for (int y = 0; y < crop.h; ++y)
        std::copy_n(source.data() + ((static_cast<size_t>(y0 + y) * source_width + x0) * channels),
                    static_cast<size_t>(crop.w) * channels, crop.rgb.data() + static_cast<size_t>(y) * crop.w * channels);
    mm::Frame resized;
    if (factor != 1) mm::resize_lanczos_rgb(crop, crop.w * factor, crop.h * factor, &resized);
    const mm::Frame& scaled = factor != 1 ? resized : crop;
    const int dx = tile.x - x0 * factor, dy = tile.y - y0 * factor;
    for (int y = 0; y < tile.height; ++y)
        out = std::copy_n(scaled.rgb.data() + ((static_cast<size_t>(dy + y) * scaled.w + dx) * channels),
                          static_cast<size_t>(tile.width) * channels, out);
}

} // namespace rad::gen
