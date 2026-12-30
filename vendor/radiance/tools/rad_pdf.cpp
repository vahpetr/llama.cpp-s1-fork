/* rad-pdf -- reads one PDF for the server's document parts (core/server/documents.h).
 *
 * The server starts one per document and talks to it over pipes: the PDF on stdin, its pages on
 * stdout. It runs apart from the server for two reasons. PDF parsing is the classic memory-safety
 * hazard (Chromium runs this same library only in sandboxed child processes), so a crash or a hang
 * here must fail one request and nothing else. And pdfium is not thread-safe ("None of the PDFium
 * APIs are thread-safe", fpdfview.h), so one process a document is also what lets several
 * documents be read at once.
 *
 *   rad-pdf --max-pages N [--page-pixels P --step S --min-pixels A --max-pixels B]
 *           [--text-order stream|layout] [--max-mem-mib M] [--max-cpu-s C]
 *
 * Each page's text, and with --page-pixels a picture of it: the page drawn white-backed, with its
 * annotations and filled-in form fields, at the size whose area is at most P pixels and whose sides
 * are multiples of S, its aspect kept (then raised to A pixels if smaller; B caps it), so a vision
 * processor that sizes pictures the same way leaves it as drawn. The text comes in the order the
 * page draws it (stream, the default) or line by line down the page (layout; see layout_text).
 *
 * Output on success (exit 0), every integer a little-endian u32:
 *   "RADPDF1\n", n_pages, then per page: text_len, text (UTF-8), w, h, w*h*3 bytes of RGB
 *   (w = h = 0 without --page-pixels).
 * On failure a nonzero exit and one line on stderr:
 *   2 password        the document needs a password
 *   3 security        its encryption is a scheme pdfium does not read
 *   4 format <why>    not a PDF, or damaged past reading
 *   5 pages <n>       it has n pages, more than --max-pages
 *   6 page <i> <why>  page i (1-based) could not be read
 *   1 <why>           usage, memory or I/O
 */
#include <fpdf_edit.h>
#include <fpdf_formfill.h>
#include <fpdf_text.h>
#include <fpdfview.h>

#include <sys/prctl.h>
#include <sys/resource.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace {

[[noreturn]] void die(int code, const std::string& why) {
    std::fprintf(stderr, "%s\n", why.c_str());
    std::fflush(stderr);
    std::_Exit(code);
}

void put_u32(std::string* out, uint32_t v) {
    const char b[4] = { (char)(v & 0xff), (char)((v >> 8) & 0xff), (char)((v >> 16) & 0xff),
                        (char)((v >> 24) & 0xff) };
    out->append(b, 4);
}

void write_all(const void* p, size_t n) {
    const char* c = (const char*)p;
    while (n > 0) {
        const ssize_t w = ::write(1, c, n);
        if (w < 0) {
            if (errno == EINTR) continue;
            die(1, "write failed");   // the server went away; nothing to tell it
        }
        if (w == 0) die(1, "short write");
        c += w;
        n -= (size_t)w;
    }
}

void utf8(std::string* s, uint32_t cp) {
    if (cp < 0x80) {
        s->push_back((char)cp);
    } else if (cp < 0x800) {
        s->push_back((char)(0xc0 | (cp >> 6)));
        s->push_back((char)(0x80 | (cp & 0x3f)));
    } else if (cp < 0x10000) {
        s->push_back((char)(0xe0 | (cp >> 12)));
        s->push_back((char)(0x80 | ((cp >> 6) & 0x3f)));
        s->push_back((char)(0x80 | (cp & 0x3f)));
    } else {
        s->push_back((char)(0xf0 | (cp >> 18)));
        s->push_back((char)(0x80 | ((cp >> 12) & 0x3f)));
        s->push_back((char)(0x80 | ((cp >> 6) & 0x3f)));
        s->push_back((char)(0x80 | (cp & 0x3f)));
    }
}

/* A page character: its code point and pdfium's index of it (of its first half, for a pair). */
struct Ch {
    uint32_t u;
    int i;
};

/* A page's characters in drawing order, without what reads as noise to a model: pdfium's generated
 * CR of each CRLF, control characters but newline and tab, unmapped characters (0), noncharacters
 * and lone surrogates. A line-end hyphen stays a hyphen: no de-hyphenation, the picture shows
 * layout. */
std::vector<Ch> page_chars(FPDF_TEXTPAGE tp) {
    std::vector<Ch> cs;
    const int n = FPDFText_CountChars(tp);
    for (int i = 0; i < n; ++i) {
        const int first = i;
        uint32_t u = FPDFText_GetUnicode(tp, i);
        if (u >= 0xd800 && u <= 0xdbff && i + 1 < n) {   // a pair split across two indices
            const uint32_t lo = FPDFText_GetUnicode(tp, i + 1);
            if (lo >= 0xdc00 && lo <= 0xdfff) {
                u = 0x10000 + ((u - 0xd800) << 10) + (lo - 0xdc00);
                ++i;
            }
        }
        if (FPDFText_IsHyphen(tp, i) == 1) u = '-';
        if (u == 0 || u == '\r' || (u >= 0xd800 && u <= 0xdfff) || u == 0xfffe || u == 0xffff ||
            u > 0x10ffff)
            continue;
        if (u < 0x20 && u != '\n' && u != '\t') continue;
        if (u >= 0x7f && u < 0xa0) continue;
        cs.push_back(Ch{ u, first });
    }
    return cs;
}

bool right_to_left(uint32_t u) {
    return (u >= 0x0590 && u <= 0x08ff) || (u >= 0xfb1d && u <= 0xfdff) ||
           (u >= 0xfe70 && u <= 0xfeff) || (u >= 0x10800 && u <= 0x10fff) ||
           (u >= 0x1e800 && u <= 0x1efff);
}

/* Text of one line in drawing order, and the box it covers in page space (y up). */
struct Run {
    std::string text;
    double l = 0, r = 0, b = 0, t = 0;
    int n = 0;   // characters with a box
    bool turned = false;   // sideways
};

using Line = std::vector<const Run*>;   // left to right

/* Whether a gap on a line parts two cells rather than two words: wider than one and a half times
 * the glyphs' full height. A justified line's stretched spaces stay under it. */
bool far(double gap, double height) { return gap > 1.5 * height; }

/* Runs gathered into lines, the highest first: a run shares the line of the first run whose middle
 * lies within half a height of its own. */
std::vector<Line> lines_of(std::vector<const Run*> rs) {
    std::stable_sort(rs.begin(), rs.end(),
                     [](const Run* a, const Run* b) { return a->t + a->b > b->t + b->b; });
    std::vector<Line> ls;
    for (size_t i = 0; i < rs.size();) {
        const double mid = (rs[i]->t + rs[i]->b) / 2, h = rs[i]->t - rs[i]->b;
        size_t j = i + 1;
        while (j < rs.size() &&
               std::fabs((rs[j]->t + rs[j]->b) / 2 - mid) <= std::max(h, rs[j]->t - rs[j]->b) / 2)
            ++j;
        Line l(rs.begin() + i, rs.begin() + j);
        std::stable_sort(l.begin(), l.end(), [](const Run* a, const Run* b) { return a->l < b->l; });
        ls.push_back(std::move(l));
        i = j;
    }
    return ls;
}

/* Whether a line's text starts with a lowercase letter (Latin, Greek, Cyrillic). */
bool starts_lower(const std::string& s) {
    const unsigned char c0 = s.empty() ? 0 : (unsigned char)s[0];
    if (c0 < 0x80) return c0 >= 'a' && c0 <= 'z';
    if ((c0 & 0xe0) != 0xc0 || s.size() < 2) return false;
    const uint32_t u = ((c0 & 0x1fu) << 6) | ((unsigned char)s[1] & 0x3fu);
    return (u >= 0xdf && u <= 0xff && u != 0xf7) || (u >= 0x3b1 && u <= 0x3c9) ||
           (u >= 0x430 && u <= 0x44f);
}

/* The run of a line next to a gutter, on one side. */
struct Part {
    size_t chars = 0;
    bool lower = false;   // it starts with a lowercase letter
};

/* Whether the runs next to a gutter on one side read as prose: three or more, the typical one 15
 * characters or more, and wrapped: at least a fifth start lowercase. Only the run next to the
 * gutter counts, so a heading beside a column does not hide it, and a table's many cells do not add
 * up to a long line. A table's cells are short or start with a capital, a digit or a sign, so a
 * table keeps its rows; so does prose in a script without case, read across like a table. */
bool prose(std::vector<Part> parts) {
    if (parts.size() < 3) return false;
    size_t lower = 0;
    for (const Part& p : parts) lower += p.lower;
    std::nth_element(parts.begin(), parts.begin() + parts.size() / 2, parts.end(),
                     [](const Part& a, const Part& b) { return a.chars < b.chars; });
    return parts[parts.size() / 2].chars >= 15 && lower * 5 >= parts.size();
}

bool crosses(const Line& l, double x) {
    for (const Run* r : l)
        if (r->l < x && r->r > x) return true;
    return false;
}

size_t utf8_codepoints(const std::string& s) {
    size_t n = 0;
    for (unsigned char c : s) n += (c & 0xc0u) != 0x80u;
    return n;
}

/* How many of the lines [a, b), none crossing x, have text on both sides of x, when those are
 * three or more and a quarter of them and both sides read as prose; else 0. */
size_t columns_at(const std::vector<Line>& ls, size_t a, size_t b, double x) {
    size_t gaps = 0;
    std::vector<Part> left, right;
    for (size_t i = a; i < b; ++i) {
        const Run *lr = nullptr, *rr = nullptr;   // the runs next to x
        for (const Run* r : ls[i])
            if (r->r <= x) lr = r;
            else if (!rr) rr = r;
        gaps += lr && rr;
        if (lr) left.push_back({ utf8_codepoints(lr->text), starts_lower(lr->text) });
        if (rr) right.push_back({ utf8_codepoints(rr->text), starts_lower(rr->text) });
    }
    if (gaps < 3 || gaps * 4 < b - a || !prose(std::move(left)) || !prose(std::move(right))) return 0;
    return gaps;
}

void put_line(const Line& l, std::string* out) {
    for (size_t k = 0; k < l.size(); ++k) {
        if (k > 0) *out += far(l[k]->l - l[k - 1]->r, l[k - 1]->t - l[k - 1]->b) ? '\t' : ' ';
        *out += l[k]->text;
    }
    *out += '\n';
}

/* Lines top to bottom, except where columns of prose stand side by side: there each column top to
 * bottom, left first. The gutter is the x (the middle of a gap between pieces of some line) where
 * the most lines stand in columns, counted stretch by stretch between the lines that cross it (a
 * heading over both columns, a box with columns of its own), so a page may hold columns in one
 * part and a table in another. Each column may hold columns of its own. */
void read_columns(std::vector<const Run*> rs, std::string* out, int depth) {
    const std::vector<Line> ls = lines_of(std::move(rs));
    double x = 0;
    size_t best = 0;
    if (depth < 4 && ls.size() <= 4000) {
        std::vector<double> xs;
        for (const Line& l : ls)
            for (size_t k = 1; k < l.size(); ++k)
                if (l[k]->l > l[k - 1]->r) xs.push_back(std::round((l[k - 1]->r + l[k]->l) / 2));
        std::sort(xs.begin(), xs.end());
        /* Cap gutter candidates to top-64 most frequent rounded gap centers to prevent O(R^2) DoS. */
        std::vector<std::pair<size_t, double>> freqs;
        for (size_t i = 0; i < xs.size(); ) {
            size_t j = i + 1;
            while (j < xs.size() && xs[j] == xs[i]) ++j;
            freqs.emplace_back(j - i, xs[i]);
            i = j;
        }
        if (freqs.size() > 64) {
            std::nth_element(freqs.begin(), freqs.begin() + 64, freqs.end(),
                             [](const auto& a, const auto& b) { return a.first > b.first; });
            freqs.resize(64);
        }
        for (const auto& [cnt, c] : freqs) {
            (void)cnt;
            size_t n = 0, a = 0;
            for (size_t i = 0; i <= ls.size(); ++i) {
                if (i < ls.size() && !crosses(ls[i], c)) continue;
                n += columns_at(ls, a, i, c);
                a = i + 1;
            }
            if (n > best) best = n, x = c;
        }
    }
    size_t a = 0;
    for (size_t i = 0; i <= ls.size(); ++i) {
        if (i < ls.size() && best > 0 && !crosses(ls[i], x)) continue;
        if (best > 0 && columns_at(ls, a, i, x) > 0) {
            std::vector<const Run*> left, right;
            for (size_t k = a; k < i; ++k)
                for (const Run* r : ls[k]) (r->r <= x ? left : right).push_back(r);
            read_columns(std::move(left), out, depth + 1);
            read_columns(std::move(right), out, depth + 1);
        } else {
            for (size_t k = a; k < i; ++k) put_line(ls[k], out);
        }
        if (i < ls.size()) put_line(ls[i], out);
        a = i + 1;
    }
}

/* The page's text in reading order, worked out from where it sits (--text-order layout). For a
 * page whose drawing order is not its reading order: a web page printed to PDF can draw a table a
 * column at a time, so in drawing order the cells of one row land lines apart.
 * pdfium's own lines are cut where the text steps back, leaves the line, turns, or jumps ahead
 * more than one and a half times its height; sideways pieces come first, each on its own line; the
 * rest are gathered into lines by height, columns of prose are read one after another
 * (read_columns), and every other line is read left to right with a tab between pieces that far
 * apart, so a table keeps its rows. A ligature's letters share one box, so
 * stepping back means stepping left of the last glyph's left edge, not of the run's right one.
 * Right-to-left text steps back by nature, so it is never cut for that. */
std::string layout_text(FPDF_TEXTPAGE tp, const std::vector<Ch>& cs) {
    std::vector<Run> runs;
    Run cur;
    bool prev_rtl = false;
    double prev_l = 0;   // the last glyph's left edge: a ligature's letters share one box
    auto close = [&] {
        while (!cur.text.empty() && cur.text.back() == ' ') cur.text.pop_back();
        if (!cur.text.empty()) runs.push_back(std::move(cur));
        cur = Run{};
    };
    for (const Ch& c : cs) {
        if (c.u == '\n') {
            close();
            continue;
        }
        if (c.u == ' ' || c.u == '\t' || FPDFText_IsGenerated(tp, c.i) == 1) {
            if (!cur.text.empty()) cur.text += ' ';
            continue;
        }
        FS_RECTF bx;   // the glyph's full height, so a period sits on the line like its letters
        const bool boxed = FPDFText_GetLooseCharBox(tp, c.i, &bx) &&
                           std::isfinite(bx.left) && std::isfinite(bx.right) &&
                           std::isfinite(bx.bottom) && std::isfinite(bx.top) &&
                           bx.right > bx.left && bx.top > bx.bottom;
        const bool rtl = right_to_left(c.u);
        /* Sideways text (a spine, a margin label) is one piece in drawing order. */
        const float a = FPDFText_GetCharAngle(tp, c.i);
        const bool turned = a > 0.1f && a < 6.18f;
        if (boxed && cur.n > 0 && turned != cur.turned) {
            close();
        } else if (boxed && cur.n > 0 && !turned) {
            const double h = std::max<double>(bx.top - bx.bottom, cur.t - cur.b);
            const double dy = std::fabs((bx.top + bx.bottom) - (cur.t + cur.b)) / 2;
            const bool back = bx.left < prev_l - h / 4 && !rtl && !prev_rtl;
            if (dy > h / 2 || back || far(bx.left - cur.r, h)) close();
        }
        if (cur.text.empty()) cur.turned = turned;
        prev_rtl = rtl;
        if (boxed) prev_l = bx.left;
        if (!boxed) {   // no place on the page: it stays with the text drawn before it
            if (cur.text.empty() && !runs.empty()) {
                cur.l = cur.r = runs.back().r;
                cur.b = runs.back().b;
                cur.t = runs.back().t;
            }
        } else if (cur.n == 0) {
            cur.l = bx.left, cur.r = bx.right, cur.b = bx.bottom, cur.t = bx.top;
            ++cur.n;
        } else {
            cur.l = std::min<double>(cur.l, bx.left), cur.r = std::max<double>(cur.r, bx.right);
            cur.b = std::min<double>(cur.b, bx.bottom), cur.t = std::max<double>(cur.t, bx.top);
            ++cur.n;
        }
        utf8(&cur.text, c.u);
    }
    close();
    /* Sideways pieces first, each on a line of its own: their boxes stand across many lines. */
    std::string raw;
    std::vector<const Run*> flat;
    for (const Run& r : runs) {
        if (r.turned) raw += r.text + '\n';
        else flat.push_back(&r);
    }
    read_columns(std::move(flat), &raw, 0);
    return raw;
}

/* The page's text: trailing blanks off each line, at most one empty line in a row, none at either
 * end. A turned page (/Rotate) reads in drawing order, as its boxes are in the unturned page. */
std::string page_text(FPDF_PAGE page, FPDF_TEXTPAGE tp, bool layout) {
    const std::vector<Ch> cs = page_chars(tp);
    std::string raw;
    if (layout && FPDFPage_GetRotation(page) == 0) {
        raw = layout_text(tp, cs);
    } else {
        for (const Ch& c : cs) utf8(&raw, c.u);
    }
    std::string out;
    size_t pos = 0;
    int empties = 0;
    while (pos <= raw.size()) {
        size_t nl = raw.find('\n', pos);
        if (nl == std::string::npos) nl = raw.size();
        std::string line = raw.substr(pos, nl - pos);
        while (!line.empty() && (line.back() == ' ' || line.back() == '\t')) line.pop_back();
        if (line.empty()) {
            if (!out.empty() && ++empties == 1) out += '\n';
        } else {
            empties = 0;
            out += line;
            out += '\n';
        }
        pos = nl + 1;
    }
    while (!out.empty() && out.back() == '\n') out.pop_back();
    return out;
}

/* The picture's sides: area at most `px` (then at least `min_px`), multiples of `step`, the page's
 * aspect kept, as a smart_resize would size it. */
void picture_size(double wpt, double hpt, int64_t px, int64_t step, int64_t min_px, int64_t max_px,
                  int32_t* w, int32_t* h) {
    if (max_px > 0) px = std::min(px, max_px);
    step = std::max<int64_t>(1, step);
    const int64_t max_side = std::max<int64_t>(step, std::min<int64_t>(INT32_MAX, px / step) / step * step);
    auto clamp_side = [&](double v, bool up) -> int64_t {
        if (!std::isfinite(v) || v <= (double)step) return step;
        const double rounded = (up ? std::ceil(v / (double)step) : std::floor(v / (double)step)) * (double)step;
        if (!std::isfinite(rounded) || rounded >= (double)max_side) return max_side;
        return std::max<int64_t>(step, (int64_t)rounded);
    };
    const double area = wpt * hpt;
    const double beta = area > 0.0 ? std::sqrt(area / (double)px) : 1.0;   // points a pixel
    int64_t ww = clamp_side(wpt / beta, false);
    int64_t hh = clamp_side(hpt / beta, false);
    auto cap_area = [&]() {
        if (ww > px / hh) {
            if (ww > hh) ww = std::max<int64_t>(step, px / hh / step * step);
            else         hh = std::max<int64_t>(step, px / ww / step * step);
        }
    };
    /* A sliver of a page rounds its short side up to one step; the long side then gives way. */
    cap_area();
    if (min_px > 0 && ww < min_px / hh && min_px <= px) {
        const double up = area > 0.0 ? std::sqrt((double)min_px / area) : 1.0;
        ww = clamp_side(wpt * up, true);
        hh = clamp_side(hpt * up, true);
        cap_area();
    }
    *w = (int32_t)ww;
    *h = (int32_t)hh;
}

int64_t arg_int(int argc, char** argv, int* i) {
    if (*i + 1 >= argc) die(1, std::string("missing value for ") + argv[*i]);
    const char* s = argv[++*i];
    if (!s || !*s) die(1, std::string("bad value for ") + argv[*i - 1]);
    errno = 0;
    char* end = nullptr;
    const long long v = std::strtoll(s, &end, 10);
    if (errno == ERANGE || !end || *end || v < 0)
        die(1, std::string("bad value for ") + argv[*i - 1]);
    return v;
}

void apply_rlimit(int res, rlim_t soft, rlim_t hard, const char* name) {
    struct rlimit cur{};
    if (::getrlimit(res, &cur) == 0 && cur.rlim_max != RLIM_INFINITY) {
        if (hard > cur.rlim_max) hard = cur.rlim_max;
        if (soft > hard) soft = hard;
    }
    const struct rlimit rl = { soft, hard };
    if (::setrlimit(res, &rl) != 0)
        die(1, std::string("setrlimit(") + name + ") failed: " + std::strerror(errno));
}

}  // namespace

int main(int argc, char** argv) {
    int64_t max_pages = 0, page_px = 0, step = 1, min_px = 0, max_px = 0, mem_mib = 2048, cpu_s = 120;
    bool layout = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--max-pages") max_pages = arg_int(argc, argv, &i);
        else if (a == "--text-order") {
            const std::string v = i + 1 < argc ? argv[++i] : "";
            if (v != "stream" && v != "layout") die(1, "bad value for --text-order");
            layout = v == "layout";
        }
        else if (a == "--page-pixels") page_px = arg_int(argc, argv, &i);
        else if (a == "--step") step = std::max<int64_t>(1, arg_int(argc, argv, &i));
        else if (a == "--min-pixels") min_px = arg_int(argc, argv, &i);
        else if (a == "--max-pixels") max_px = arg_int(argc, argv, &i);
        else if (a == "--max-mem-mib") mem_mib = arg_int(argc, argv, &i);
        else if (a == "--max-cpu-s") cpu_s = arg_int(argc, argv, &i);
        else die(1, "unknown option " + a);
    }
    if (max_pages <= 0) die(1, "--max-pages is required");

    /* The limits go on before a byte of the document is read. */
    if (::prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0)
        die(1, std::string("prctl(PR_SET_NO_NEW_PRIVS) failed: ") + std::strerror(errno));
    if (::prctl(PR_SET_PDEATHSIG, 9 /* SIGKILL */, 0, 0, 0) != 0)
        die(1, std::string("prctl(PR_SET_PDEATHSIG) failed: ") + std::strerror(errno));
    if (mem_mib > 0) {
        if ((uint64_t)mem_mib > (uint64_t)std::numeric_limits<rlim_t>::max() >> 20)
            die(1, "--max-mem-mib overflows rlim_t");
        const rlim_t bytes = (rlim_t)mem_mib << 20;
        apply_rlimit(RLIMIT_AS, bytes, bytes, "RLIMIT_AS");
    }
    if (cpu_s > 0) {
        if ((uint64_t)cpu_s > (uint64_t)std::numeric_limits<rlim_t>::max() - 2)
            die(1, "--max-cpu-s overflows rlim_t");
        /* Soft limit delivers SIGXCPU so parent reports Timeout; hard limit backstops with SIGKILL. */
        apply_rlimit(RLIMIT_CPU, (rlim_t)cpu_s, (rlim_t)(cpu_s + 2), "RLIMIT_CPU");
    }
    apply_rlimit(RLIMIT_FSIZE, 0, 0, "RLIMIT_FSIZE");

    constexpr size_t kMaxPdfCap = 512u << 20;
    const size_t max_pdf_bytes =
        mem_mib > 0 ? std::min<size_t>(kMaxPdfCap, (size_t)std::max<int64_t>(1, mem_mib / 2) << 20)
                    : kMaxPdfCap;
    std::vector<uint8_t> pdf;
    {
        uint8_t buf[1 << 16];
        for (;;) {
            const ssize_t r = ::read(0, buf, sizeof buf);
            if (r < 0) {
                if (errno == EINTR) continue;
                die(1, "read failed");
            }
            if (r == 0) break;
            if ((size_t)r > max_pdf_bytes - pdf.size())
                die(4, "format PDF exceeds input byte limit");
            pdf.insert(pdf.end(), buf, buf + r);
        }
    }

    FPDF_LIBRARY_CONFIG cfg;
    std::memset(&cfg, 0, sizeof cfg);
    cfg.version = 2;
    FPDF_InitLibraryWithConfig(&cfg);

    FPDF_DOCUMENT doc = FPDF_LoadMemDocument64(pdf.data(), pdf.size(), nullptr);
    if (!doc) {
        const unsigned long e = FPDF_GetLastError();
        if (e == FPDF_ERR_PASSWORD) die(2, "password");
        if (e == FPDF_ERR_SECURITY) die(3, "security");
        die(4, e == FPDF_ERR_FILE || e == FPDF_ERR_FORMAT ? "format not a PDF, or damaged past reading"
                                                          : "format unreadable (pdfium error " +
                                                                std::to_string(e) + ")");
    }
    const int n = FPDF_GetPageCount(doc);
    if (n < 0) die(4, "format no page tree");
    if (n > max_pages) die(5, "pages " + std::to_string(n));

    FPDF_FORMFILLINFO ffi;
    std::memset(&ffi, 0, sizeof ffi);
    ffi.version = 1;   // no XFA; the plain build has no JavaScript either
    FPDF_FORMHANDLE form = FPDFDOC_InitFormFillEnvironment(doc, &ffi);

    std::string out = "RADPDF1\n";
    put_u32(&out, (uint32_t)n);
    write_all(out.data(), out.size());
    std::vector<uint8_t> rgb;
    for (int i = 0; i < n; ++i) {
        FPDF_PAGE page = FPDF_LoadPage(doc, i);
        if (!page) die(6, "page " + std::to_string(i + 1) + " could not be loaded");
        if (form) FORM_OnAfterLoadPage(page, form);

        std::string text;
        if (FPDF_TEXTPAGE tp = FPDFText_LoadPage(page)) {
            text = page_text(page, tp, layout);
            FPDFText_ClosePage(tp);
        }
        int32_t w = 0, h = 0;
        if (page_px > 0) {
            const double wpt = FPDF_GetPageWidthF(page), hpt = FPDF_GetPageHeightF(page);
            if (!(wpt > 0) || !(hpt > 0) || !std::isfinite(wpt) || !std::isfinite(hpt))
                die(6, "page " + std::to_string(i + 1) + " has no size");
            picture_size(wpt, hpt, page_px, step, min_px, max_px, &w, &h);
            FPDF_BITMAP bmp = FPDFBitmap_Create(w, h, 0);   // BGRx
            if (!bmp) die(1, "page " + std::to_string(i + 1) + ": no memory for a " +
                                 std::to_string(w) + "x" + std::to_string(h) + " picture");
            FPDFBitmap_FillRect(bmp, 0, 0, w, h, 0xffffffff);
            FPDF_RenderPageBitmap(bmp, page, 0, 0, w, h, 0, FPDF_ANNOT);
            if (form) FPDF_FFLDraw(form, bmp, page, 0, 0, w, h, 0, FPDF_ANNOT);
            const uint8_t* src = (const uint8_t*)FPDFBitmap_GetBuffer(bmp);
            const int stride = FPDFBitmap_GetStride(bmp);
            if (!src || stride <= 0 || (int64_t)stride < (int64_t)w * 4 ||
                (uint64_t)w > (uint64_t)SIZE_MAX / 3 / std::max<uint64_t>(1, (uint64_t)h))
                die(1, "page " + std::to_string(i + 1) + ": invalid bitmap buffer or stride");
            rgb.resize((size_t)w * (size_t)h * 3);
            for (int32_t y = 0; y < h; ++y) {
                const uint8_t* s = src + (size_t)y * (size_t)stride;
                uint8_t* d = rgb.data() + (size_t)y * (size_t)w * 3;
                for (int32_t x = 0; x < w; ++x, s += 4, d += 3) {
                    d[0] = s[2];
                    d[1] = s[1];
                    d[2] = s[0];
                }
            }
            FPDFBitmap_Destroy(bmp);
        }
        if (form) FORM_OnBeforeClosePage(page, form);
        FPDF_ClosePage(page);

        std::string head;
        put_u32(&head, (uint32_t)text.size());
        write_all(head.data(), head.size());
        write_all(text.data(), text.size());
        head.clear();
        put_u32(&head, (uint32_t)w);
        put_u32(&head, (uint32_t)h);
        write_all(head.data(), head.size());
        if (w > 0) write_all(rgb.data(), rgb.size());
    }
    if (form) FPDFDOC_ExitFormFillEnvironment(form);
    FPDF_CloseDocument(doc);
    FPDF_DestroyLibrary();
    return 0;
}
