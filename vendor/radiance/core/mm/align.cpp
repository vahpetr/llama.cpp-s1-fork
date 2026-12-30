/* align.cpp -- see align.h. The reference is CohereAsrV2Processor.align_word_timestamps with
 * torchaudio's forced_align and merge_tokens behind it.
 *
 * Everything here is host-side and single-threaded: a clip's alignment is a few thousand dynamic
 * program cells over a vocabulary of fifteen thousand, run once per request.
 */
#include "align.h"

#include "rad_plugin.h"
#include "text/tokenizer.h"
#include "text/unicode_norm.h"
#include "llama/src/unicode.h"
#include "mm/processor.h"
#include "rad_internal.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <iterator>

namespace rad {
namespace mm {

namespace {

/* One word with the alignment vocabulary's labels for it. A word with no labels (punctuation
 * only) is kept, so the output can say it went untimed, and carries an empty label list. */
struct Word {
    std::string text;
    std::vector<int32_t> labels;
};

/* Log-sum-exp of one bf16 logit row in double, so log_softmax(col) = (double)bf16(row[col]) - lse
 * can be materialized for only the blank and target columns that forced_align reads. */
double row_lse(const uint16_t* row, int64_t n) {
    if (n <= 0) return 0.0;
    double m = -INFINITY;
    for (int64_t i = 0; i < n; ++i) m = std::max(m, (double)rad_bf16_to_f32(row[i]));
    double s = 0.0;
    for (int64_t i = 0; i < n; ++i) s += std::exp((double)rad_bf16_to_f32(row[i]) - m);
    return std::log(s) + m;
}

/* torchaudio's forced_align (src/libtorchaudio/forced_align/cpu/compute.cpp), cell for cell.
 *
 * The lattice is the target with a blank between every pair of labels and at both ends, so state i
 * is a blank when i is even and target[i / 2] when it is odd, and S = 2L + 1. Two things are not
 * the textbook form and are why this is a port rather than a rewrite:
 *
 *   - The band. Only the states a path of T frames can reach are computed, and the band widens by
 *     one state per frame from {blank, target[0]} to everything; a state outside it keeps -inf, so
 *     the unreachable corners cost nothing. `start` and `end` are mutated as it widens, exactly as
 *     the port does, including the two parity tests that let a band edge land on a blank skip.
 *   - The blank skip. State i may be reached from i - 2 only when i is a label other than the
 *     first and its label differs from the one before it: a blank between two DIFFERENT labels is
 *     optional, and between two equal ones it is required.
 *
 * `lp` holds `rows` rows of `C` columns and is indexed at `t / spl`, avoiding duplicating the
 * emission matrix when `spl > 1`. The end is the better of the last two states, not the final
 * blank. `paths` comes back with the label each frame emitted. */
constexpr int64_t kMaxAlignBackBytes = 64LL << 20;

void forced_align(const std::vector<float>& lp, int64_t rows, int64_t spl, int64_t C,
                  const std::vector<int32_t>& targets, int32_t blank, std::vector<int32_t>* paths) {
    int64_t T = 0;
    if (rows <= 0 || spl <= 0 || __builtin_mul_overflow(rows, spl, &T) || T <= 0) {
        paths->clear();
        return;
    }
    const int64_t L = (int64_t)targets.size();
    const int64_t S = 2 * L + 1;
    paths->assign((size_t)T, blank);
    if (L <= 0 || C <= 0 || blank < 0 || blank >= C || S <= 0) return;
    if (T > kMaxAlignBackBytes / S) return;
    /* The number of adjacent repeats, which is how many extra frames the text needs. */
    int64_t R = 0;
    for (int64_t i = 1; i < L; ++i)
        if (targets[(size_t)i] == targets[(size_t) i - 1]) ++R;
    if (T < L + R) return;
    const auto label_of = [&](int64_t i) {
        return (i % 2 == 0) ? blank : targets[(size_t)(i / 2)];
    };
    const auto emit_at = [&](int64_t t, int32_t lab) {
        return lp[(size_t)((t / spl) * C + lab)];
    };
    /* A ping-pong pair of alpha rows, as torchaudio's: row t % 2 is the current frame's. */
    std::vector<float> alpha((size_t)(2 * S), (float)-INFINITY);
    std::vector<int8_t> back((size_t)(T * S), 0);
    int64_t start = (T - (L + R) > 0) ? 0 : 1;
    int64_t end   = (S == 1) ? 1 : 2;
    for (int64_t i = start; i < end; ++i) alpha[(size_t)i] = emit_at(0, label_of(i));
    for (int64_t t = 1; t < T; ++t) {
        if (T - t <= L + R) {
            if ((start % 2 == 1) && L > 1 && targets[(size_t)(start / 2)] !=
                                           targets[(size_t)(start / 2 + 1)])
                ++start;
            ++start;
        }
        if (t <= L + R) {
            if ((end % 2 == 0) && end < 2 * L && targets[(size_t)(end / 2 - 1)] !=
                                                    targets[(size_t)(end / 2)])
                ++end;
            ++end;
        }
        /* The band cannot leave the lattice: torchaudio's kernel lets `end` run past 2L + 1 when
         * the target has repeats, which writes into the other alpha row and turns the last frames
         * to NaN. Clamping is what the mathematics wants anyway. */
        if (start > S) start = S;
        if (end > S) end = S;
        int64_t loop = start;
        const int64_t cur = (t % 2) * S, prev = ((t - 1) % 2) * S;
        for (int64_t j = 0; j < S; ++j) alpha[(size_t)(cur + j)] = (float)-INFINITY;
        if (start == 0) {
            /* A blank before any label: it can only follow a blank. */
            alpha[(size_t)cur] = alpha[(size_t)prev] + emit_at(t, blank);
            back[(size_t)(t * S)] = 0;
            ++loop;
        }
        for (int64_t i = loop; i < end; ++i) {
            const float x0 = alpha[(size_t)(prev + i)];
            const float x1 = (i > 0) ? alpha[(size_t)(prev + i - 1)] : (float)-INFINITY;
            float x2 = (float)-INFINITY;
            if ((i % 2 != 0) && i != 1 && L > 1 &&
                targets[(size_t)(i / 2)] != targets[(size_t)(i / 2 - 1)])
                x2 = alpha[(size_t)(prev + i - 2)];
            float result = x0;
            int8_t from = 0;
            if (x1 > result) { result = x1; from = 1; }
            if (x2 > result) { result = x2; from = 2; }
            alpha[(size_t)(cur + i)] = result + emit_at(t, label_of(i));
            back[(size_t)(t * S + i)] = from;
        }
    }
    const int64_t last = ((T - 1) % 2) * S;
    int64_t j = (alpha[(size_t)(last + S - 1)] > alpha[(size_t)(last + S - 2)]) ? S - 1 : S - 2;
    for (int64_t t = T - 1; t >= 0; --t) {
        (*paths)[(size_t)t] = label_of(j);
        if (t > 0) {
            j -= back[(size_t)(t * S + j)];
            if (j < 0) j = 0;
            if (j >= S) j = S - 1;
        }
    }
}

/* merge_tokens: one span per run of equal labels, blanks dropped, in emission frames. */
void merge_tokens(const std::vector<int32_t>& path, int32_t blank,
                  std::vector<std::pair<int64_t, int64_t>>* spans) {
    spans->clear();
    int64_t i = 0;
    while (i < (int64_t)path.size()) {
        int64_t j = i;
        while (j < (int64_t)path.size() && path[(size_t)j] == path[(size_t)i]) ++j;
        if (path[(size_t)i] != blank) spans->emplace_back(i, j);
        i = j;
    }
}

/* The reference's _place_word_boundaries: a dynamic program over the 2N boundaries of N words,
 * each within `window` frames of its CTC anchor, every word at least `min_duration` frames long,
 * maximising the sum of the boundary scores minus `penalty` per frame away from the anchor.
 *
 * The running maxima are what makes each boundary linear: `best` is the best value reachable at or
 * before a position and `bidx` the position that achieved it (the latest on a tie), so the
 * constraint "an end comes at least `min_duration` frames after its start" reads as "a position may
 * only be reached from at most `position - gap` of the previous boundary", which the running
 * maximum answers in one lookup. The backpointers record, per boundary, where the previous band
 * started and how to map a position into it. Returns false when no placement satisfies the
 * constraints, which is very fast speech. */
bool place_boundaries(const double* start_scores, const double* end_scores, int64_t n_pos,
                      const std::vector<std::pair<double, double>>& anchors, double window,
                      double penalty, int64_t min_duration,
                      std::vector<std::pair<int64_t, int64_t>>* out) {
    out->clear();
    if (anchors.empty()) return true;
    const int64_t nb = (int64_t)anchors.size();
    const double unreachable = -1e18;
    std::vector<double> values;                 /* the previous boundary's band */
    std::vector<double> best, best_at;          /* its running maxima and where they are */
    std::vector<int64_t> latest;                /* each position's source in that band */
    int64_t prev_start = 0;
    struct Back { int64_t start = 0; std::vector<int64_t> index; };
    std::vector<Back> back;
    for (int64_t b = 0; b < 2 * nb; ++b) {
        const double anchor = (b % 2 == 0) ? anchors[(size_t)(b / 2)].first
                                       : anchors[(size_t)(b / 2)].second;
        const int64_t lo = std::max<int64_t>(0, (int64_t)std::floor(anchor - window));
        const int64_t hi = std::min<int64_t>(n_pos - 1, (int64_t)std::ceil(anchor + window));
        if (lo > hi) return false;
        const int64_t n = hi - lo + 1;
        const double* sc = (b % 2 == 0) ? start_scores : end_scores;
        std::vector<double> score((size_t)n);
        for (int64_t i = 0; i < n; ++i)
            score[(size_t)i] = sc[lo + i] - penalty * std::fabs((double)(lo + i) - anchor);
        Back bk;
        if (values.empty()) {
            values = score;
        } else {
            const int64_t gap = (b % 2 == 1) ? min_duration : 0;
            const int64_t reach = prev_start + (int64_t)values.size() - 1;
            values.assign((size_t)n, unreachable);
            latest.assign((size_t)n, 0);
            for (int64_t i = 0; i < n; ++i) {
                const int64_t room = std::min<int64_t>(lo + i - gap, reach) - prev_start;
                if (room < 0) continue;
                latest[(size_t)i] = room;
                if (best[(size_t)room] > unreachable / 2)
                    values[(size_t)i] = score[(size_t)i] + best[(size_t)room];
            }
            bk.start = prev_start;
            bk.index.assign((size_t)n, 0);
            for (int64_t i = 0; i < n; ++i) bk.index[(size_t)i] = latest[(size_t)i] >= 0
                ? (int64_t)best_at[(size_t)latest[(size_t)i]] : 0;
        }
        back.push_back(std::move(bk));
        best.assign((size_t)n, -INFINITY);
        best_at.assign((size_t)n, 0);
        /* numpy, in order:
             previous_best      = np.maximum.accumulate(values)
             previous_best_index = np.maximum.accumulate(np.where(values >= previous_best,
                                                                  arange, 0))
           So the index at i is the LATEST position attaining the running maximum, and BOTH
           accumulate over `values` -- the cumulative score, which carries the boundaries already
           placed -- and not over this boundary's local `score`. The comparison is against the
           running maximum, and `values[i] >= max(values[0..i])` holds exactly when `values[i]`
           attains it, so one pass over a running pair is the same computation. */
        double run = -INFINITY;
        int64_t at = 0;
        for (int64_t i = 0; i < n; ++i) {
            const bool attains = values[(size_t)i] >= run;
            if (attains) { run = values[(size_t)i]; at = i; }
            best[(size_t)i] = run;
            best_at[(size_t)i] = at;
        }
        double top = -INFINITY;
        for (int64_t i = 0; i < n; ++i) top = std::max(top, values[(size_t)i]);
        if (top < unreachable / 2) return false;
        prev_start = lo;
    }
    int64_t position = prev_start;
    int64_t arg = 0;
    for (int64_t i = 1; i < (int64_t)values.size(); ++i)
        if (values[(size_t)i] > values[(size_t)arg]) arg = i;
    position += arg;
    std::vector<int64_t> path;
    path.push_back(position);
    int64_t window_start = prev_start;
    for (int64_t b = 2 * nb - 1; b > 0; --b) {
        const Back& bk = back[(size_t)b];
        const int64_t idx = (position - window_start >= 0 &&
                             position - window_start < (int64_t)bk.index.size())
                                ? bk.index[(size_t)(position - window_start)] : 0;
        position = bk.start + idx;
        window_start = bk.start;
        path.push_back(position);
    }
    std::reverse(path.begin(), path.end());
    for (int64_t w = 0; w < nb; ++w)
        out->emplace_back(path[(size_t)(2 * w)], path[(size_t)(2 * w + 1)]);
    return true;
}

void append_utf8(std::string& o, uint32_t f) {
    if (f < 0x80) {
        o += (char)f;
    } else if (f < 0x800) {
        o += (char)(0xC0 | (f >> 6));
        o += (char)(0x80 | (f & 0x3F));
    } else if (f < 0x10000) {
        o += (char)(0xE0 | (f >> 12));
        o += (char)(0x80 | ((f >> 6) & 0x3F));
        o += (char)(0x80 | (f & 0x3F));
    } else {
        o += (char)(0xF0 | (f >> 18));
        o += (char)(0x80 | ((f >> 12) & 0x3F));
        o += (char)(0x80 | ((f >> 6) & 0x3F));
        o += (char)(0x80 | (f & 0x3F));
    }
}

/* Full Unicode CaseFolding (C + F) on top of unicode_tolower(): contiguous single-codepoint
 * overrides where CaseFolding differs from simple Lowercase (or extends beyond llama's table),
 * plus all multi-codepoint full casefold expansions. Matches Python str.casefold() across all
 * Unicode scalar values. */
struct FoldRun {
    uint32_t lo, hi, dst;
};
constexpr FoldRun kSingleFoldOverrides[] = {
    { 0x00B5, 0x00B5, 0x03BC },
    { 0x017F, 0x017F, 0x0073 },
    { 0x0345, 0x0345, 0x03B9 },
    { 0x03C2, 0x03C2, 0x03C3 },
    { 0x03D0, 0x03D0, 0x03B2 },
    { 0x03D1, 0x03D1, 0x03B8 },
    { 0x03D5, 0x03D5, 0x03C6 },
    { 0x03D6, 0x03D6, 0x03C0 },
    { 0x03F0, 0x03F0, 0x03BA },
    { 0x03F1, 0x03F1, 0x03C1 },
    { 0x03F5, 0x03F5, 0x03B5 },
    { 0x13A0, 0x13F5, 0x13A0 },
    { 0x13F8, 0x13FD, 0x13F0 },
    { 0x1C80, 0x1C80, 0x0432 },
    { 0x1C81, 0x1C81, 0x0434 },
    { 0x1C82, 0x1C82, 0x043E },
    { 0x1C83, 0x1C84, 0x0441 },
    { 0x1C85, 0x1C85, 0x0442 },
    { 0x1C86, 0x1C86, 0x044A },
    { 0x1C87, 0x1C87, 0x0463 },
    { 0x1C88, 0x1C88, 0xA64B },
    { 0x1C89, 0x1C89, 0x1C8A },
    { 0x1E9B, 0x1E9B, 0x1E61 },
    { 0x1FBE, 0x1FBE, 0x03B9 },
    { 0xA7CB, 0xA7CB, 0x0264 },
    { 0xA7CC, 0xA7CC, 0xA7CD },
    { 0xA7DA, 0xA7DA, 0xA7DB },
    { 0xA7DC, 0xA7DC, 0x019B },
    { 0xAB70, 0xABBF, 0x13A0 },
    { 0x10D50, 0x10D65, 0x10D70 },
};

struct MultiFold {
    uint32_t cp;
    uint32_t out[3];
    uint8_t  len;
};
constexpr MultiFold kMultiFolds[] = {
    { 0x00DF, { 0x0073, 0x0073, 0 }, 2 },
    { 0x0130, { 0x0069, 0x0307, 0 }, 2 },
    { 0x0149, { 0x02BC, 0x006E, 0 }, 2 },
    { 0x01F0, { 0x006A, 0x030C, 0 }, 2 },
    { 0x0390, { 0x03B9, 0x0308, 0x0301 }, 3 },
    { 0x03B0, { 0x03C5, 0x0308, 0x0301 }, 3 },
    { 0x0587, { 0x0565, 0x0582, 0 }, 2 },
    { 0x1E96, { 0x0068, 0x0331, 0 }, 2 },
    { 0x1E97, { 0x0074, 0x0308, 0 }, 2 },
    { 0x1E98, { 0x0077, 0x030A, 0 }, 2 },
    { 0x1E99, { 0x0079, 0x030A, 0 }, 2 },
    { 0x1E9A, { 0x0061, 0x02BE, 0 }, 2 },
    { 0x1E9E, { 0x0073, 0x0073, 0 }, 2 },
    { 0x1F50, { 0x03C5, 0x0313, 0 }, 2 },
    { 0x1F52, { 0x03C5, 0x0313, 0x0300 }, 3 },
    { 0x1F54, { 0x03C5, 0x0313, 0x0301 }, 3 },
    { 0x1F56, { 0x03C5, 0x0313, 0x0342 }, 3 },
    { 0x1FB2, { 0x1F70, 0x03B9, 0 }, 2 },
    { 0x1FB3, { 0x03B1, 0x03B9, 0 }, 2 },
    { 0x1FB4, { 0x03AC, 0x03B9, 0 }, 2 },
    { 0x1FB6, { 0x03B1, 0x0342, 0 }, 2 },
    { 0x1FB7, { 0x03B1, 0x0342, 0x03B9 }, 3 },
    { 0x1FBC, { 0x03B1, 0x03B9, 0 }, 2 },
    { 0x1FC2, { 0x1F74, 0x03B9, 0 }, 2 },
    { 0x1FC3, { 0x03B7, 0x03B9, 0 }, 2 },
    { 0x1FC4, { 0x03AE, 0x03B9, 0 }, 2 },
    { 0x1FC6, { 0x03B7, 0x0342, 0 }, 2 },
    { 0x1FC7, { 0x03B7, 0x0342, 0x03B9 }, 3 },
    { 0x1FCC, { 0x03B7, 0x03B9, 0 }, 2 },
    { 0x1FD2, { 0x03B9, 0x0308, 0x0300 }, 3 },
    { 0x1FD3, { 0x03B9, 0x0308, 0x0301 }, 3 },
    { 0x1FD6, { 0x03B9, 0x0342, 0 }, 2 },
    { 0x1FD7, { 0x03B9, 0x0308, 0x0342 }, 3 },
    { 0x1FE2, { 0x03C5, 0x0308, 0x0300 }, 3 },
    { 0x1FE3, { 0x03C5, 0x0308, 0x0301 }, 3 },
    { 0x1FE4, { 0x03C1, 0x0313, 0 }, 2 },
    { 0x1FE6, { 0x03C5, 0x0342, 0 }, 2 },
    { 0x1FE7, { 0x03C5, 0x0308, 0x0342 }, 3 },
    { 0x1FF2, { 0x1F7C, 0x03B9, 0 }, 2 },
    { 0x1FF3, { 0x03C9, 0x03B9, 0 }, 2 },
    { 0x1FF4, { 0x03CE, 0x03B9, 0 }, 2 },
    { 0x1FF6, { 0x03C9, 0x0342, 0 }, 2 },
    { 0x1FF7, { 0x03C9, 0x0342, 0x03B9 }, 3 },
    { 0x1FFC, { 0x03C9, 0x03B9, 0 }, 2 },
    { 0xFB00, { 0x0066, 0x0066, 0 }, 2 },
    { 0xFB01, { 0x0066, 0x0069, 0 }, 2 },
    { 0xFB02, { 0x0066, 0x006C, 0 }, 2 },
    { 0xFB03, { 0x0066, 0x0066, 0x0069 }, 3 },
    { 0xFB04, { 0x0066, 0x0066, 0x006C }, 3 },
    { 0xFB05, { 0x0073, 0x0074, 0 }, 2 },
    { 0xFB06, { 0x0073, 0x0074, 0 }, 2 },
    { 0xFB13, { 0x0574, 0x0576, 0 }, 2 },
    { 0xFB14, { 0x0574, 0x0565, 0 }, 2 },
    { 0xFB15, { 0x0574, 0x056B, 0 }, 2 },
    { 0xFB16, { 0x057E, 0x0576, 0 }, 2 },
    { 0xFB17, { 0x0574, 0x056D, 0 }, 2 },
};

void casefold_append(std::string& o, uint32_t cp) {
    /* Greek polytonic ypogegrammeni/prosgegrammeni blocks U+1F80..U+1FAF. */
    if (cp >= 0x1F80 && cp <= 0x1FAF) {
        static constexpr uint32_t kBases[3] = { 0x1F00, 0x1F20, 0x1F60 };
        append_utf8(o, kBases[(cp - 0x1F80) >> 4] + (cp & 7u));
        append_utf8(o, 0x03B9);
        return;
    }
    const auto* mb = std::begin(kMultiFolds);
    const auto* me = std::end(kMultiFolds);
    const auto* mit = std::lower_bound(mb, me, cp,
                                       [](const MultiFold& e, uint32_t v) { return e.cp < v; });
    if (mit != me && mit->cp == cp) {
        for (uint8_t k = 0; k < mit->len; ++k) append_utf8(o, mit->out[k]);
        return;
    }
    const auto* sb = std::begin(kSingleFoldOverrides);
    const auto* se = std::end(kSingleFoldOverrides);
    const auto* sit = std::lower_bound(sb, se, cp,
                                       [](const FoldRun& r, uint32_t v) { return r.hi < v; });
    if (sit != se && cp >= sit->lo) {
        append_utf8(o, sit->dst + (cp - sit->lo));
        return;
    }
    append_utf8(o, unicode_tolower(cp));
}

/* NFKC then full Unicode casefold, matching the reference's
 * `unicodedata.normalize("NFKC", word).casefold()`. */
std::string label_form(const std::string& word) {
    const std::string nfkc = unorm_utf8(word, /*compat=*/true, /*compose=*/true);
    const std::vector<uint32_t> cps = unicode_cpts_from_utf8(nfkc);
    std::string o;
    o.reserve(nfkc.size());
    for (uint32_t cp : cps) casefold_append(o, cp);
    return o;
}

std::vector<Word> split_words(const std::string& text, int split, const Tokenizer* tok) {
    std::vector<Word> words;
    if (split == RAD_ALIGN_WORDS_TOKEN && tok) {
        std::vector<int32_t> ids;
        tok->encode(text, ids, /*add_special=*/false, /*parse_special=*/false);
        for (int32_t id : ids) {
            Word w;
            w.text = tok->piece(id);
            words.push_back(std::move(w));
        }
        return words;
    }
    size_t i = 0;
    while (i < text.size()) {
        while (i < text.size() && std::isspace((unsigned char)text[i])) ++i;
        const size_t a = i;
        while (i < text.size() && !std::isspace((unsigned char)text[i])) ++i;
        if (i > a) words.push_back(Word{ text.substr(a, i - a), {} });
    }
    return words;
}

}  /* namespace */

int align_words(const Item& item, const std::string& text, int split,
                int64_t frames, const AlignConfig& cfg, const Tokenizer* at, const Tokenizer* tok,
                std::vector<AlignWord>* out, std::string* why) {
    if (!out) return RAD_E_INVAL;
    out->clear();
    if (why) why->clear();
    if (!cfg.alignable()) {
        if (why) *why = "this encoder leaves no alignment logits behind";
        return RAD_E_UNSUPPORTED;
    }
    if (!at) {
        if (why) *why = "the container carries no alignment vocabulary";
        return RAD_E_NOTFOUND;
    }
    if (item.align_dim <= 0 || item.align.empty()) {
        if (why) *why = "the clip's encoder pass left no word-timestamp logits";
        return RAD_E_STATE;
    }
    if (cfg.blank >= item.align_dim) {
        if (why) *why = "alignment blank id is out of range for the alignment logits";
        return RAD_E_SHAPE;
    }
    /* The rows the reference aligns over: `ceil(mask.sum() / merge)`, not the encoder's row count.
     * The encoder returns `ceil((real + 1) / merge)` rows, and the two differ whenever
     * `real % merge == 0`, where the extra row would let the last label extend past the reference
     * span. `frames` is that mask's sum. */
    if (cfg.merge <= 0) {
        if (why) *why = "invalid alignment merge factor";
        return RAD_E_SHAPE;
    }
    const int64_t rows = (frames + cfg.merge - 1) / cfg.merge;
    if (rows <= 0) return RAD_OK;
    const int64_t max_rows = (int64_t)(item.align.size() / (size_t)item.align_dim);
    if (rows > max_rows) {
        if (why) *why = "alignment logits have fewer rows than spectrogram frames require";
        return RAD_E_SHAPE;
    }

    /* ---- the words and their labels */
    std::vector<Word> words = split_words(text, split, tok);
    std::vector<int32_t> labels;
    for (Word& w : words) {
        std::vector<int32_t> ids;
        at->encode(label_form(w.text), ids, /*add_special=*/false, /*parse_special=*/false);
        w.labels.clear();
        for (int32_t id : ids)
            if (id != cfg.blank && id >= 0 && id < item.align_dim) w.labels.push_back(id);
        for (int32_t id : w.labels) labels.push_back(id);
    }
    if (labels.empty()) {
        if (why) *why = "no word of the transcript has an alignment label (" +
                        std::to_string(words.size()) + " words, " +
                        std::to_string(words.empty() ? 0 : words[0].labels.size()) +
                        " labels on the first)";
        return RAD_OK;
    }
    int64_t repeats = 0;
    for (size_t i = 1; i < labels.size(); ++i)
        if (labels[i] == labels[i - 1]) ++repeats;

    /* ---- the CTC alignment: a frame carries one label, or two when the same one repeats, so a
     * text too long for the clip's rows is aligned with every frame split in two. */
    int64_t spl = 0;
    for (int64_t p : {1, 2})
        if (rows * p >= (int64_t)labels.size() + repeats) { spl = p; break; }
    if (spl == 0) {
        if (why) *why = std::to_string(rows) + " frames are too few for " +
                        std::to_string(labels.size()) + " labels with " +
                        std::to_string(repeats) + " adjacent repeats, even with each frame split "
                        "in two";
        return RAD_OK;
    }
    int64_t T_align = 0;
    const int64_t S_align = 2 * (int64_t)labels.size() + 1;
    if (__builtin_mul_overflow(rows, spl, &T_align) || S_align <= 0 ||
        T_align > kMaxAlignBackBytes / S_align) {
        if (why) *why = "alignment lattice exceeds memory limit";
        return RAD_E_INVAL;
    }
    /* Materialize log-softmax only for blank (compact id 0) and the unique target labels
     * (compact ids 1..U-1), indexing row t / spl directly in forced_align. */
    std::vector<int32_t> uniq = labels;
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
    uniq.insert(uniq.begin(), cfg.blank);
    const int64_t U = (int64_t)uniq.size();
    std::vector<int32_t> compact_labels(labels.size());
    for (size_t i = 0; i < labels.size(); ++i) {
        const auto it = std::lower_bound(uniq.begin() + 1, uniq.end(), labels[i]);
        compact_labels[i] = (int32_t)(it - uniq.begin());
    }
    std::vector<float> lp((size_t)(rows * U));
    for (int64_t r = 0; r < rows; ++r) {
        const uint16_t* row = item.align.data() + (size_t)(r * item.align_dim);
        const double l = row_lse(row, item.align_dim);
        float* dst = lp.data() + (size_t)(r * U);
        for (int64_t u = 0; u < U; ++u)
            dst[u] = (float)((double)rad_bf16_to_f32(row[uniq[(size_t)u]]) - l);
    }
    std::vector<int32_t> path;
    forced_align(lp, rows, spl, U, compact_labels, 0, &path);
    std::vector<std::pair<int64_t, int64_t>> spans;
    merge_tokens(path, 0, &spans);

    /* ---- one span per word, on the spectrogram frames: the first label's start and the last
     * label's end, `merge / spl` frames an emission frame. */
    const int64_t step = cfg.merge / spl;
    std::vector<std::pair<int64_t, int64_t>> word_spans;
    size_t next = 0;
    for (const Word& w : words) {
        if (w.labels.empty()) continue;
        const int64_t a = (next < spans.size()) ? spans[next].first : 0;
        const int64_t b = (next + w.labels.size() - 1 < spans.size())
                              ? spans[next + w.labels.size() - 1].second : a;
        next += w.labels.size();
        word_spans.emplace_back(a * step, b * step);
    }
    if (word_spans.empty()) return RAD_OK;
    const double hop = (double)cfg.hop / (double)cfg.rate;
    /* One timed word per word that has labels, in the transcript's order: `word_spans` was built
     * by skipping the words that have none, so the two lists line up by construction. */
    std::vector<AlignWord> timed;
    size_t si = 0;
    for (const Word& w : words) {
        if (w.labels.empty()) continue;
        AlignWord aw;
        aw.text = w.text;
        if (si >= word_spans.size()) break;
        aw.start = (double)word_spans[si].first * hop;
        aw.end = (double)std::min<int64_t>(word_spans[si].second, frames) * hop;
        ++si;
        timed.push_back(std::move(aw));
    }
    out->swap(timed);
    /* ---- the word-boundary head refines every boundary, or the CTC times stand. */
    if (item.bound_dim >= 2 && !item.bound.empty() && frames > 0) {
        const int64_t n = std::min<int64_t>(frames, (int64_t)(item.bound.size() / item.bound_dim));
        if (n > 0) {
            auto logsigmoid = [](double x) {
                return x >= 0.0 ? -std::log1p(std::exp(-x)) : x - std::log1p(std::exp(x));
            };
            std::vector<double> ss((size_t)n), es((size_t)n);
            for (int64_t i = 0; i < n; ++i) {
                const uint16_t* row = item.bound.data() + (size_t)i * item.bound_dim;
                /* logsigmoid, as the reference: -log(1 + exp(-x)) for a start and an end score. */
                ss[(size_t)i] = logsigmoid((double)rad_bf16_to_f32(row[0]));
                es[(size_t)i] = logsigmoid((double)rad_bf16_to_f32(row[1]));
            }
            ss.push_back(ss.back());
            es.push_back(es.back());
            std::vector<std::pair<double, double>> anchors;
            for (const auto& ws : word_spans) anchors.emplace_back((double)ws.first, (double)ws.second);
            std::vector<std::pair<int64_t, int64_t>> bounds;
            const bool placed = place_boundaries(ss.data(), es.data(), n + 1, anchors, cfg.window,
                                                 cfg.penalty, cfg.min_duration, &bounds);
            if (!placed) {
                if (why) *why = "no placement of the word boundaries keeps the words in order within " +
                                std::to_string(cfg.window) + " frames of their CTC anchors and at least " +
                                std::to_string(cfg.min_duration) + " frames long; the words keep the word "
                                "timestamp head's times";
            } else {
                for (size_t i = 0; i < out->size() && i < bounds.size(); ++i) {
                    out->at(i).start = (double)bounds[i].first * hop;
                    out->at(i).end = (double)bounds[i].second * hop;
                }
            }
        }
    }
    /* Rounded once, and for both paths: a word the boundary head could not place keeps the word
     * timestamp head's times, which are the same kind of number, so a caller reading `words` must
     * not have to know which path produced it. */
    for (AlignWord& aw : *out) {
        aw.start = std::round(aw.start * 100.0) / 100.0;
        aw.end = std::round(aw.end * 100.0) / 100.0;
    }
    return RAD_OK;
}

}  /* namespace mm */
}  /* namespace rad */
