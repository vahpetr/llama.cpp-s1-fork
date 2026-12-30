/* rad_calib_rows.h -- the device side of the calibration row sample: a tap copies the rows its
 * reservoir keeps (rad_row_reservoir.h, which also says what RADIANCE_CALIB_ROWS does and what the
 * file holds) from the activation buffer to the host.
 *
 * CalibRows is one tap's reservoir; RowStager does the copying. A tap with one input offers it
 * through CalibRows::offer_*, which stages and waits at once. A pass that feeds many reservoirs
 * (a routed layer's experts) queues them all on one RowStager and waits once. */
#pragma once

#include "rad_arch.h"
#include "rad_plugin.h"
#include "rad_row_reservoir.h"

#include <functional>
#include <map>
#include <mutex>
#include <utility>

namespace rad::arch {

/* The codes of a quantised activation: the E4M3 or int8 values `gram_accum` multiplies by their scales. */
enum class RowCodes { I8, FP8E4M3 };

class RowStager;

/* One tap's reservoir. Cheap to hold when off. */
struct CalibRows {
    RowReservoir res;
    bool failed = false;
    /* This tap's own row count; -1 is RADIANCE_CALIB_ROWS (a routed expert's tap sets
     * calib_rows_expert_cap()). */
    int64_t cap = -1;

    int64_t limit() const { return cap >= 0 ? cap : calib_rows_cap(); }
    bool on() const { return limit() > 0 && !failed; }

    /* Rows [first, first + n) of a bf16 buffer whose rows are `pitch` elements apart, k wide, starting
     * at column `col0` of each (a slice of a wider buffer). */
    inline void offer_bf16(RadCtx* c, rad_buf a, int64_t first, int64_t n, int64_t k, int64_t pitch,
                           int64_t col0 = 0);
    /* The same from an address: `stream` orders the copy, (`slot`, `rank`) name the staging. */
    inline void offer_bf16_at(RadStream stream, int slot, int rank, const uint8_t* base, int64_t first,
                              int64_t n, int64_t k, int64_t pitch);
    /* The first `n` rows (from row `first`) of a quantised input's codes `q` [.., k] and f32 scales `s`
     * [.., k / group], stored as the f32 values q * s (what the input's Gram sums). */
    inline void offer_q8(RadCtx* c, rad_buf q, rad_buf s, int64_t n, int64_t k, int64_t group,
                         RowCodes codes = RowCodes::I8, int64_t first = 0);
    void offer_i8(RadCtx* c, rad_buf q, rad_buf s, int64_t n, int64_t k, int64_t group) {
        offer_q8(c, q, s, n, k, group, RowCodes::I8);
    }
    inline void offer_q8_at(RadStream stream, int slot, int rank, const int8_t* qb, const uint8_t* sb,
                            int64_t first, int64_t n, int64_t k, int64_t group, RowCodes codes);

    /* The file, when the tap saw any row. */
    bool write(const char* dir, const char* what, int rank, uint32_t domain) const {
        if (!on() || !res.ready() || res.seen() <= 0) return true;
        return res.write(dir, what, rank, domain);
    }

    /* The sample is on the host and written: let go of it (a Gram's host sum is released the same way). */
    void release() { res = RowReservoir{}; }

    bool start(int64_t k, uint32_t dtype) {
        if (res.ready()) return true;
        if (k <= 0) { failed = true; return false; }
        res.init(k, limit(), dtype, calib_rows_seed());
        return true;
    }
    void fail(int rank, const char* why) {
        failed = true;
        std::fprintf(stderr, "radiance: calibration rows (rank %d): %s; the row sample stops\n",
                     rank, why);
    }
};

/* Copies the rows several taps keep into one pinned staging buffer and waits for them once. Queue
 * with bf16() / q8(), then flush() (the destructor flushes). A queued batch plans its picks at once
 * (the reservoir's `seen` moves), so a tap's batches are queued in stream order. One live stager
 * per (slot, rank): they share that rank's staging buffer, each filling it from offset 0. */
class RowStager {
public:
    RowStager(RadStream stream, int slot, int rank) : stream_(stream), slot_(slot), rank_(rank) {}
    RowStager(RadCtx* c) : RowStager(rad_stream(c), rad_slot(c), rad_rank(c)) {}
    RowStager(const RowStager&) = delete;
    RowStager& operator=(const RowStager&) = delete;
    ~RowStager() { flush(); }

    /* Rows of a bf16 buffer: row r of the batch is row `src[r]` of the buffer when `src` is given,
     * else `first + r`; rows are `pitch` elements apart, k wide. */
    void bf16(CalibRows& t, const uint8_t* base, int64_t first, int64_t n, int64_t k, int64_t pitch,
              const int64_t* src = nullptr) {
        if (!t.on() || n <= 0 || !t.start(k, RAD_ROWS_BF16)) return;
        std::vector<RowReservoir::Pick> picks;
        t.res.plan(n, &picks);
        if (picks.empty()) return;
        const int64_t rb = t.res.row_bytes();
        std::vector<int64_t> from = sources(picks, first, src);
        int64_t lo = 0, span = 0;
        const bool whole = block(from, rb, &lo, &span);
        if (whole) {
            /* many scattered picks: one copy of the rows between the first and the last, picked on the host */
            queue(t, std::move(picks), rb, std::move(from),
                  [=, this](const std::vector<int64_t>&, size_t, size_t, uint8_t* dst) {
                      return rad_memcpy_2d_async(dst, rb, base + (size_t)(lo * pitch * 2), pitch * 2, rb, span, stream_) >= 0;
                  },
                  [&t, rb, lo](const std::vector<RowReservoir::Pick>& picks, const std::vector<int64_t>& from, size_t b,
                               size_t e, const uint8_t* s) {
                      for (size_t i = b; i < e; ++i) {
                          uint8_t* d = t.res.slot(picks[i].slot);
                          if (!d) return false;
                          std::memcpy(d, s + (size_t)((from[i] - lo) * rb), (size_t)rb);
                      }
                      return true;
                  },
                  (size_t)(span * rb));
            return;
        }
        queue(t, std::move(picks), rb, std::move(from),
              [=, this](const std::vector<int64_t>& from, size_t b, size_t e, uint8_t* dst) {
                  for (size_t i = b; i < e;) {      /* one copy per run of consecutive source rows */
                      size_t j = i + 1;
                      while (j < e && from[j] == from[j - 1] + 1) ++j;
                      if (rad_memcpy_2d_async(dst + (i - b) * (size_t)rb, rb, base + (size_t)(from[i] * pitch * 2),
                                              pitch * 2, rb, (int64_t)(j - i), stream_) < 0)
                          return false;
                      i = j;
                  }
                  return true;
              },
              [&t, rb](const std::vector<RowReservoir::Pick>& picks, const std::vector<int64_t>&, size_t b, size_t e,
                       const uint8_t* s) {
                  for (size_t i = b; i < e; ++i) {
                      uint8_t* d = t.res.slot(picks[i].slot);
                      if (!d) return false;
                      std::memcpy(d, s + (i - b) * (size_t)rb, (size_t)rb);
                  }
                  return true;
              });
    }

    /* Rows of quantised codes [.., k] and f32 scales [.., k / group], stored as f32 q * s. */
    void q8(CalibRows& t, const int8_t* qb, const uint8_t* sb, int64_t first, int64_t n, int64_t k,
            int64_t group, RowCodes codes, const int64_t* src = nullptr) {
        if (!t.on() || n <= 0 || group <= 0 || !t.start(k, RAD_ROWS_F32)) return;
        std::vector<RowReservoir::Pick> picks;
        t.res.plan(n, &picks);
        if (picks.empty()) return;
        const int64_t qrow = k, srow = ((k + group - 1) / group) * 4;
        std::vector<int64_t> from = sources(picks, first, src);
        auto decode = [k, group, codes](float* d, const uint8_t* cq, const uint8_t* cs) {
            for (int64_t x = 0; x < k; ++x) {
                float sc;
                std::memcpy(&sc, cs + (x / group) * 4, 4);
                const float v = codes == RowCodes::FP8E4M3 ? rad_fp8e4m3_to_f32(cq[x]) : (float)(int8_t)cq[x];
                d[x] = v * sc;
            }
        };
        int64_t lo = 0, span = 0;
        if (block(from, qrow + srow, &lo, &span)) {
            queue(t, std::move(picks), qrow + srow, std::move(from),
                  [=, this](const std::vector<int64_t>&, size_t, size_t, uint8_t* dst) {
                      return rad_memcpy_2d_async(dst, qrow, qb + lo * qrow, qrow, qrow, span, stream_) >= 0 &&
                             rad_memcpy_2d_async(dst + (size_t)(span * qrow), srow, sb + lo * srow, srow, srow, span, stream_) >= 0;
                  },
                  [&t, qrow, srow, lo, span, decode](const std::vector<RowReservoir::Pick>& picks, const std::vector<int64_t>& from,
                                                    size_t b, size_t e, const uint8_t* s) {
                      for (size_t i = b; i < e; ++i) {
                          float* d = reinterpret_cast<float*>(t.res.slot(picks[i].slot));
                          if (!d) return false;
                          const int64_t r = from[i] - lo;
                          decode(d, s + (size_t)(r * qrow), s + (size_t)(span * qrow + r * srow));
                      }
                      return true;
                  },
                  (size_t)(span * (qrow + srow)));
            return;
        }
        queue(t, std::move(picks), qrow + srow, std::move(from),
              [=, this](const std::vector<int64_t>& from, size_t b, size_t e, uint8_t* dst) {
                  const size_t cnt = e - b;
                  uint8_t* sq = dst;
                  uint8_t* ss = dst + cnt * (size_t)qrow;
                  for (size_t i = b; i < e;) {
                      size_t j = i + 1;
                      while (j < e && from[j] == from[j - 1] + 1) ++j;
                      const int64_t r = from[i], h = (int64_t)(j - i);
                      if (rad_memcpy_2d_async(sq + (i - b) * (size_t)qrow, qrow, qb + r * qrow, qrow, qrow, h, stream_) < 0 ||
                          rad_memcpy_2d_async(ss + (i - b) * (size_t)srow, srow, sb + r * srow, srow, srow, h, stream_) < 0)
                          return false;
                      i = j;
                  }
                  return true;
              },
              [&t, qrow, srow, decode](const std::vector<RowReservoir::Pick>& picks, const std::vector<int64_t>&, size_t b,
                                       size_t e, const uint8_t* s) {
                  const size_t cnt = e - b;
                  for (size_t i = b; i < e; ++i) {
                      float* d = reinterpret_cast<float*>(t.res.slot(picks[i].slot));
                      if (!d) return false;
                      decode(d, s + (i - b) * (size_t)qrow, s + cnt * (size_t)qrow + (i - b) * (size_t)srow);
                  }
                  return true;
              });
    }

    /* Waits for the queued copies and stores the rows; false if one failed (that tap stops). */
    bool flush() {
        if (pend_.empty()) return true;
        bool ok = rad_stream_sync(stream_) >= 0;
        if (!ok) {
            for (Pending& p : pend_) p.tap->fail(rank_, "waiting for the rows failed");
            pend_.clear();
            used_ = 0;
            return false;
        }
        for (Pending& p : pend_) {
            if (!p.scatter(*p.picks, *p.from, p.b, p.e, stage_ + p.off)) {
                p.tap->fail(rank_, "the host cannot hold the reservoir");
                ok = false;
            }
        }
        pend_.clear();
        used_ = 0;
        return ok;
    }

private:
    static constexpr int64_t kStageBytes = 64LL << 20;
    /* block(): taken when the picks fall in more than this many runs of consecutive rows, and a separate copy
     * costs about as much as moving this many bytes (so the rows between the runs are cheaper than the copies). */
    static constexpr size_t  kBlockMinRuns = 8;
    static constexpr int64_t kCopyCostBytes = 64 << 10;
    using Issue = std::function<bool(const std::vector<int64_t>&, size_t, size_t, uint8_t*)>;
    using Scatter = std::function<bool(const std::vector<RowReservoir::Pick>&, const std::vector<int64_t>&, size_t, size_t,
                                        const uint8_t*)>;
    struct Pending {
        CalibRows* tap;
        std::shared_ptr<std::vector<RowReservoir::Pick>> picks;
        std::shared_ptr<std::vector<int64_t>> from;
        size_t b, e, off;
        Scatter scatter;
    };

    static std::vector<int64_t> sources(const std::vector<RowReservoir::Pick>& picks, int64_t first,
                                        const int64_t* src) {
        std::vector<int64_t> v(picks.size());
        for (size_t i = 0; i < picks.size(); ++i) v[i] = src ? src[picks[i].row] : first + picks[i].row;
        return v;
    }

    /* Whether to copy the rows between the first and the last source row in one piece and pick on the
     * host: when the picks fall in many runs, so many small copies would cost more than the rows between. */
    static bool block(const std::vector<int64_t>& from, int64_t stage_row, int64_t* lo, int64_t* span) {
        if (from.size() <= kBlockMinRuns) return false;
        size_t runs = 1;
        int64_t mn = from[0], mx = from[0];
        for (size_t i = 1; i < from.size(); ++i) {
            if (from[i] != from[i - 1] + 1) ++runs;
            mn = std::min(mn, from[i]);
            mx = std::max(mx, from[i]);
        }
        *lo = mn;
        *span = mx - mn + 1;
        return runs > kBlockMinRuns && (int64_t)runs * kCopyCostBytes > *span * stage_row && *span * stage_row <= kStageBytes;
    }

    /* `bytes_total` != 0: the whole batch is one piece of that many bytes (block mode). */
    void queue(CalibRows& t, std::vector<RowReservoir::Pick> picks, int64_t stage_row,
               std::vector<int64_t> from, Issue issue, Scatter scatter, size_t bytes_total = 0) {
        auto pk = std::make_shared<std::vector<RowReservoir::Pick>>(std::move(picks));
        auto fr = std::make_shared<std::vector<int64_t>>(std::move(from));
        const size_t per = bytes_total ? pk->size()
                                       : (size_t)std::max<int64_t>(1, kStageBytes / std::max<int64_t>(1, stage_row));
        for (size_t b = 0; b < pk->size() && !t.failed; b += per) {
            const size_t e = std::min(pk->size(), b + per);
            const size_t bytes = bytes_total ? bytes_total : (e - b) * (size_t)stage_row;
            if (used_ + bytes > (size_t)kStageBytes && !flush()) {
                t.fail(rank_, "the earlier rows of this pass could not be stored");   /* t's batch is planned: its slots would stay empty */
                return;
            }
            if (!stage_ && !(stage_ = staging(slot_, rank_, kStageBytes))) {
                t.fail(rank_, "no pinned staging");
                return;
            }
            if (!issue(*fr, b, e, stage_ + used_)) {
                t.fail(rank_, "copying rows back failed");
                return;
            }
            pend_.push_back({ &t, pk, fr, b, e, used_, scatter });
            used_ += (bytes + 15) & ~(size_t)15;
        }
    }

    /* A pinned buffer of at least `bytes` for this rank, released cleanly at process exit. */
    static uint8_t* staging(int slot, int rank, int64_t bytes) {
        struct StagingSlot {
            void* ptr = nullptr;
            int64_t bytes = 0;
            StagingSlot() = default;
            StagingSlot(const StagingSlot&) = delete;
            StagingSlot& operator=(const StagingSlot&) = delete;
            ~StagingSlot() { if (ptr) rad_dev_free(ptr, RAD_MEM_HOST_PINNED); }
        };
        static std::mutex mu;
        std::lock_guard<std::mutex> lk(mu);
        static const bool dev_ready = [] {
            if (void* p = rad_dev_alloc(64, RAD_MEM_HOST_PINNED))
                rad_dev_free(p, RAD_MEM_HOST_PINNED);
            return true;
        }();
        (void)dev_ready;
        static std::map<std::pair<int, int>, StagingSlot> per_rank;
        StagingSlot& s = per_rank[{ slot, rank }];
        if (s.bytes >= bytes) return static_cast<uint8_t*>(s.ptr);
        if (s.ptr) {
            rad_dev_free(s.ptr, RAD_MEM_HOST_PINNED);
            s.ptr = nullptr;
            s.bytes = 0;
        }
        s.ptr = rad_dev_alloc(bytes, RAD_MEM_HOST_PINNED);
        s.bytes = s.ptr ? bytes : 0;
        return static_cast<uint8_t*>(s.ptr);
    }

    RadStream stream_;
    int slot_, rank_;
    uint8_t* stage_ = nullptr;
    size_t used_ = 0;
    std::vector<Pending> pend_;
};

inline void CalibRows::offer_bf16(RadCtx* c, rad_buf a, int64_t first, int64_t n, int64_t k, int64_t pitch,
                                  int64_t col0) {
    if (!on() || n <= 0 || !a) return;
    const uint8_t* base = static_cast<const uint8_t*>(rad_buf_ptr(c, a));
    if (!base) { fail(rad_rank(c), "the activation buffer has no address"); return; }
    offer_bf16_at(rad_stream(c), rad_slot(c), rad_rank(c), base + col0 * 2, first, n, k, pitch);
}
inline void CalibRows::offer_bf16_at(RadStream stream, int slot, int rank, const uint8_t* base, int64_t first,
                                     int64_t n, int64_t k, int64_t pitch) {
    RowStager st(stream, slot, rank);
    st.bf16(*this, base, first, n, k, pitch);
}
inline void CalibRows::offer_q8(RadCtx* c, rad_buf q, rad_buf s, int64_t n, int64_t k, int64_t group,
                                RowCodes codes, int64_t first) {
    if (!on() || n <= 0 || !q || !s) return;
    const int8_t* qb = static_cast<const int8_t*>(rad_buf_ptr(c, q));
    const uint8_t* sb = static_cast<const uint8_t*>(rad_buf_ptr(c, s));
    if (!qb || !sb) { fail(rad_rank(c), "the activation buffers have no address"); return; }
    offer_q8_at(rad_stream(c), rad_slot(c), rad_rank(c), qb, sb, first, n, k, group, codes);
}
inline void CalibRows::offer_q8_at(RadStream stream, int slot, int rank, const int8_t* qb, const uint8_t* sb,
                                   int64_t first, int64_t n, int64_t k, int64_t group, RowCodes codes) {
    RowStager st(stream, slot, rank);
    st.q8(*this, qb, sb, first, n, k, group, codes);
}

}  /* namespace rad::arch */
