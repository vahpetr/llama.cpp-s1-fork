/* rad_row_reservoir.h -- the calibration tap's row sample: RADIANCE_CALIB_ROWS=N keeps a uniform sample
 * of up to N activation rows of every tapped input, beside the Grams.
 *
 * The Gram (rad_arch.h, rad_calib_full.h) keeps the second moment of an input and nothing else. A
 * consumer that needs the activations themselves -- a scale fit on held-out rows, a clipping
 * search, a check that a Gaussian drawn from the Gram stands in for the real rows -- has no source
 * there. The same taps can keep the rows: a reservoir (Vitter's algorithm R) of N rows per tap over
 * the whole calibration run, written when the Gram is.
 *
 * Off unless RADIANCE_CALIB_ROWS is a positive count: unset, a tap costs one cached environment
 * read per step. On, a tap copies only the rows the reservoir keeps (all of them for the first N,
 * then about N * T / seen of a T-row step) into pinned host staging and waits for that copy (one
 * stream wait per tap per step; measured +4 to +30 % of calibration time, more with more taps and
 * a larger N). The host holds at most N * K * 2 bytes per tap (4 for a quantised input's f32
 * rows, below); the store grows with the rows seen (never past that bound), so a run shorter than
 * N rows holds the rows it saw.
 *
 * Which rows: row i of a tap's stream (0-based over every row the tap was stepped on, steps in
 * issue order) is kept in slot i while i < N, and after that replaces slot j when
 * j = hash(seed, i) mod (i + 1) is below N. The choice depends on the row's index and the seed
 * only, so it does not change with how the corpus is cut into steps, a run is repeatable at a
 * seed, and every tap that sees the same rows picks the same ones: layer 3's sample and layer 40's
 * are the same tokens. RADIANCE_CALIB_ROWS_SEED sets the seed (default 0).
 *
 * File, <dir>/rows.r<rank>.<stem>.bin, written as `<path>.tmp` and renamed like a Gram, with the
 * stem of the Gram's file (gram.r<rank>.<stem>.bin): the plugin writes a tap's rows under the stem
 * it gives that tap's Gram, once per stem when one input has several Grams (attn_q / attn_k /
 * attn_v). A column-split input (o_proj, down_proj under TP; stem `...part`) holds this rank's
 * columns only, as its Gram does; the rank is in the name and in the header. A 64-byte header,
 * then `stored` rows of k elements, row-major, in slot order (the order is not the corpus's):
 *
 *   char     magic[8] = "RADROWS1"
 *   uint32_t k          the row width
 *   uint32_t rank       which rank wrote it
 *   uint64_t stored     rows in the file: min(seen, N)
 *   uint64_t seen       rows the tap was stepped on, the whole run
 *   uint32_t domain     as RADGRAM2: 0 the model's own activation; N that activation rotated by
 *                       the unnormalised Hadamard of width N, block by block
 *   uint32_t dtype      0 f16, 1 bf16, 2 f32
 *   uint64_t seed
 *   uint8_t  pad[16]
 *
 * An input a rank holds only a column part of (a column-split o_proj / down_proj under TP in the
 * CalibTap plugins) has that rank's columns, as its Gram's `.part` does; --calib-dir taps gather
 * the input whole first. A bf16 input is stored as it is; an int8 trunk's input (site_i8) is stored
 * f32, the codes times their scales, exactly the values its Gram sums. For an unbiased Gram,
 * (sum over the stored rows of x x^T) * seen / stored estimates the Gram of the run. */
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <cstring>
#include <memory>
#include <new>
#include <unordered_map>
#include <vector>

namespace rad::arch {

/* RADIANCE_CALIB_ROWS: rows kept per tap; 0 (unset, empty, not positive) is off. */
inline long long calib_rows_cap() {
    static const long long n = [] {
        const char* s = std::getenv("RADIANCE_CALIB_ROWS");
        const long long v = s && *s ? std::atoll(s) : 0;
        return v > 0 ? v : 0LL;
    }();
    return n;
}

/* RADIANCE_CALIB_ROWS_EXPERT: rows kept per routed expert (an expert tap's reservoir is over the rows routed
 * to that expert only). Unset: min(RADIANCE_CALIB_ROWS, 128); 0 turns the per-expert samples off; a master
 * switch of 0 turns everything off. */
inline long long calib_rows_expert_cap() {
    static const long long n = [] {
        if (calib_rows_cap() <= 0) return 0LL;
        const char* s = std::getenv("RADIANCE_CALIB_ROWS_EXPERT");
        if (s && *s) { const long long v = std::atoll(s); return v > 0 ? v : 0LL; }
        return std::min<long long>(calib_rows_cap(), 128);
    }();
    return n;
}

/* RADIANCE_CALIB_ROWS_DOWN=0: no per-expert sample of the down projection's input, whose rows are the
 * expert's own width (7168 on NemoChonk-Flash, 4.7 times its gate_up input's): they follow from the
 * gate_up rows and the expert's first matrix, which is how rad-convert --calib-rows makes them. */
inline bool calib_rows_expert_down() {
    static const bool on = [] {
        const char* s = std::getenv("RADIANCE_CALIB_ROWS_DOWN");
        return !(s && *s == '0' && !s[1]);
    }();
    return on;
}

inline uint64_t calib_rows_seed() {
    static const uint64_t s = [] {
        const char* e = std::getenv("RADIANCE_CALIB_ROWS_SEED");
        return e && *e ? (uint64_t)std::strtoull(e, nullptr, 10) : 0ULL;
    }();
    return s;
}

enum : uint32_t { RAD_ROWS_F16 = 0, RAD_ROWS_BF16 = 1, RAD_ROWS_F32 = 2 };

inline int64_t calib_rows_elt_bytes(uint32_t dtype) { return dtype == RAD_ROWS_F32 ? 4 : 2; }

/* The host side: which rows of a stream the reservoir keeps, where they live, and the file. No
 * device in it, so it is tested alone. */
class RowReservoir {
public:
    struct Pick {
        int64_t row;    /* the row's index within the batch passed to plan() */
        int64_t slot;   /* the reservoir slot it takes */
    };

    void init(int64_t k, int64_t cap, uint32_t dtype, uint64_t seed) {
        k_ = k; cap_ = cap; dtype_ = dtype; seed_ = seed; seen_ = 0;
        data_.clear();
        data_.shrink_to_fit();
        ready_ = k > 0 && cap > 0;
    }
    bool ready() const { return ready_; }
    int64_t k() const { return k_; }
    int64_t seen() const { return seen_; }
    int64_t stored() const { return seen_ < cap_ ? seen_ : cap_; }
    uint32_t dtype() const { return dtype_; }
    int64_t row_bytes() const { return k_ * calib_rows_elt_bytes(dtype_); }

    /* The slot row `index` (over the whole stream) takes, or -1 when it is not kept. */
    int64_t slot_of(int64_t index) const {
        if (index < cap_) return index;
        uint64_t z = seed_ + (uint64_t)index * 0x9E3779B97F4A7C15ULL;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z ^= z >> 31;
        const uint64_t j = (uint64_t)(((unsigned __int128)z * (uint64_t)(index + 1)) >> 64);
        return j < (uint64_t)cap_ ? (int64_t)j : -1;
    }

    /* The next `n` rows of the stream arrive: the ones kept, ascending by row, and `seen` moves
     * past them. Two rows of one batch that take the same slot keep the later one only. */
    void plan(int64_t n, std::vector<Pick>* picks) {
        picks->clear();
        const int64_t first = seen_;
        for (int64_t r = 0; r < n; ++r) {
            const int64_t s = slot_of(first + r);
            if (s >= 0) picks->push_back({ r, s });
        }
        seen_ = first + n;
        if (first + n <= cap_ || picks->size() < 2) return;
        std::unordered_map<int64_t, size_t> last;
        for (size_t i = 0; i < picks->size(); ++i) last[(*picks)[i].slot] = i;
        if (last.size() == picks->size()) return;
        std::vector<Pick> kept;
        for (size_t i = 0; i < picks->size(); ++i)
            if (last[(*picks)[i].slot] == i) kept.push_back((*picks)[i]);
        picks->swap(kept);
    }

    /* The bytes of slot `s` (< the cap), or null when the host cannot hold the reservoir. The
     * store grows with the slots used (doubling, up to the cap), so a reservoir that sees fewer rows
     * than its cap holds only those: a per-expert cap of thousands rows over hundreds of experts
     * costs what the routed rows cost. The pointer is good until the next call. */
    uint8_t* slot(int64_t s) {
        const size_t need = (size_t)((s + 1) * row_bytes());
        if (data_.size() < need) {
            const size_t full = (size_t)(cap_ * row_bytes());
            size_t to = std::min(full, std::max(need, data_.size() * 2));
            /* reserve first: resize alone grows the capacity geometrically past `to` (1.7x the full store at some caps) */
            try { data_.reserve(to); data_.resize(to); } catch (const std::bad_alloc&) { return nullptr; }
        }
        return data_.data() + (size_t)(s * row_bytes());
    }
    /* Host bytes the store holds (its capacity): at most cap * row_bytes(). */
    size_t capacity_bytes() const { return data_.capacity(); }
    const uint8_t* slot(int64_t s) const {
        return (size_t)((s + 1) * row_bytes()) <= data_.size() ? data_.data() + (size_t)(s * row_bytes()) : nullptr;
    }

    /* <dir>/rows.r<rank>.<what>.bin (the file comment). */
    bool write(const char* dir, const char* what, int rank, uint32_t domain) const {
        if (!dir || !*dir || !ready() || seen_ <= 0) return false;
        if (data_.size() < (size_t)(stored() * row_bytes())) {
            std::fprintf(stderr, "radiance: calibration rows: the sample of %s was not stored whole; not written\n", what);
            return false;
        }
        char path[512], stage[520];
        std::snprintf(path, sizeof path, "%s/rows.r%d.%s.bin", dir, rank, what);
        std::snprintf(stage, sizeof stage, "%s.tmp", path);
        FILE* f = std::fopen(stage, "wb");
        if (!f) {
            std::fprintf(stderr, "radiance: calibration cannot write %s\n", stage);
            return false;
        }
        unsigned char hdr[64] = {};
        std::memcpy(hdr, "RADROWS1", 8);
        const uint32_t kk = (uint32_t)k_, rk = (uint32_t)rank;
        const uint64_t st = (uint64_t)stored(), sn = (uint64_t)seen_, sd = seed_;
        std::memcpy(hdr + 8, &kk, 4);
        std::memcpy(hdr + 12, &rk, 4);
        std::memcpy(hdr + 16, &st, 8);
        std::memcpy(hdr + 24, &sn, 8);
        std::memcpy(hdr + 32, &domain, 4);
        std::memcpy(hdr + 36, &dtype_, 4);
        std::memcpy(hdr + 40, &sd, 8);
        const size_t bytes = (size_t)(stored() * row_bytes());
        const bool okw = std::fwrite(hdr, 1, sizeof hdr, f) == sizeof hdr &&
                         std::fwrite(data_.data(), 1, bytes, f) == bytes;
        const bool okc = std::fclose(f) == 0;
        if (!okw || !okc || std::rename(stage, path) != 0) {
            std::remove(stage);
            std::fprintf(stderr, "radiance: calibration write to %s %s\n", path,
                         okw && okc ? "could not be placed" : "was short");
            return false;
        }
        return true;
    }

private:
    int64_t k_ = 0, cap_ = 0, seen_ = 0;
    uint32_t dtype_ = RAD_ROWS_BF16;
    uint64_t seed_ = 0;
    bool ready_ = false;
    std::vector<uint8_t> data_;
};

}  /* namespace rad::arch */
