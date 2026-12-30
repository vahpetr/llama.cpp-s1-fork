/* lq_hess.cpp -- reading the calibration Hessians, and D . H. See lq_hess.h. */
#include "lq_hess.h"
#include "lq_common.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <set>

#ifdef RAD_LQ_LAPACK
extern "C" void ssyrk_(const char* uplo, const char* trans, const int* n, const int* k,
                       const float* alpha, const float* a, const int* lda, const float* beta, float* c,
                       const int* ldc);
#endif

namespace lq {

namespace {

/* "RADGRAM2", k, rank, rows, domain, a pad word, then k*k f32 row-major: the file the engine's
 * calibration tap writes (arch/common/rad_arch.h, calib_write). The header is 32 bytes. */
constexpr int kHdr = 32;

/* One file per rank, ranks 0 .. kMaxRanks - 1. */
constexpr int kMaxRanks = 16;

std::string gram_path(const char* dir, int rank, const std::string& stem) {
    return std::string(dir) + "/gram.r" + std::to_string(rank) + "." + stem + ".bin";
}

/* The unnormalised Hadamard of width `n` over every n-wide block of a length-k row, in place. */
void fwht_row(double* v, int64_t k, int64_t n) {
    for (int64_t b0 = 0; b0 < k; b0 += n) fwht_inplace(v + b0, n);
}

/* H -> F H F for the block-diagonal Hadamard F of width `n`: every row, then every column.
 * Rounded FP addition is non-associative, so the upper and lower triangles can differ by 1 ULP;
 * mirror the lower triangle (which OpenBLAS dpotrf_("L") reads in column-major layout) onto the
 * upper triangle so both LAPACK and fallback Cholesky see identical symmetric inputs. */
void rotate_gram(std::vector<double>& h, int64_t k, int64_t n) {
    double* d = h.data();
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int64_t r = 0; r < k; ++r) fwht_row(d + r * k, k, n);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int64_t b0 = 0; b0 < k; b0 += n)
        for (int64_t s = 1; s < n; s <<= 1)
            for (int64_t i = b0; i < b0 + n; i += s << 1)
                for (int64_t j = i; j < i + s; ++j) {
                    double* x = d + j * k;
                    double* y = d + (j + s) * k;
                    for (int64_t c = 0; c < k; ++c) {
                        const double a = x[c], b = y[c];
                        x[c] = a + b;
                        y[c] = a - b;
                    }
                }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int64_t r = 0; r < k; ++r)
        for (int64_t c = r + 1; c < k; ++c) d[r * k + c] = d[c * k + r];
}

bool read_gram(const std::string& path, int64_t k, int64_t domain, std::vector<double>* acc) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    char hdr[kHdr];
    if (std::fread(hdr, 1, kHdr, f) != (size_t)kHdr || std::memcmp(hdr, "RADGRAM2", 8) != 0) {
        std::fprintf(stderr, "libquant: %s is not a RADGRAM2 file\n", path.c_str());
        std::fclose(f);
        return false;
    }
    uint32_t kk = 0, dom = 0;
    std::memcpy(&kk, hdr + 8, 4);
    std::memcpy(&dom, hdr + 24, 4);
    if ((int64_t)kk != k) {
        std::fprintf(stderr, "libquant: %s holds a %u-wide Hessian and this weight's K is %lld\n",
                     path.c_str(), kk, (long long)k);
        std::fclose(f);
        return false;
    }
    /* Domains convert only through the model's own (domain 0): a file rotated at one width is
     * rotated back before rotating to another. Both widths must tile K. */
    const int64_t from = (int64_t)dom;
    auto tiles = [k](int64_t n) { return n == 0 || (n >= 2 && (n & (n - 1)) == 0 && k % n == 0); };
    if (!tiles(from) || !tiles(domain)) {
        std::fprintf(stderr, "libquant: %s is in domain %lld and the weight wants %lld, which do "
                             "not both tile K=%lld\n", path.c_str(), (long long)from,
                     (long long)domain, (long long)k);
        std::fclose(f);
        return false;
    }
    std::vector<float> buf((size_t)(k * k));
    const bool okr = std::fread(buf.data(), 4, buf.size(), f) == buf.size();
    std::fclose(f);
    if (!okr) {
        std::fprintf(stderr, "libquant: %s is short\n", path.c_str());
        return false;
    }
    std::vector<double> h(buf.begin(), buf.end());
    if (from != domain) {
        if (from != 0) {
            rotate_gram(h, k, from);
            const double inv = 1.0 / ((double)from * (double)from);
            for (double& x : h) x *= inv;
        }
        if (domain != 0) rotate_gram(h, k, domain);
        /* Round to f32, as a tap in that domain would have stored it, so a converted Hessian
         * matches one summed there and a bf16 model's calibration and a rotated container's
         * quantise a weight identically. */
        for (double& x : h) x = (double)(float)x;
    }
    if (acc->empty()) acc->assign(h.size(), 0.0);
    for (size_t i = 0; i < h.size(); ++i) (*acc)[i] += h[i];
    return true;
}

/* The total rows summed by every rank's file for `stem` of width `K`, or -1 when `dir` holds none
 * usable. Checks monolithic `gram.r<r>.<stem>.bin` files first (requiring kk == K), then TP-split
 * `gram.r<r>.<stem>.part.bin` files (requiring domain 0 and total column width == K; all ranks see
 * the same rows, so the minimum part row count is returned). */
int64_t calib_rows(const char* dir, const std::string& stem, int64_t K) {
    int64_t total = -1;
    for (int r = 0; r < kMaxRanks; ++r) {
        FILE* f = std::fopen(gram_path(dir, r, stem).c_str(), "rb");
        if (!f) continue;
        char hdr[kHdr];
        if (std::fread(hdr, 1, kHdr, f) == (size_t)kHdr && std::memcmp(hdr, "RADGRAM2", 8) == 0) {
            uint32_t kk = 0;
            uint64_t n = 0;
            std::memcpy(&kk, hdr + 8, 4);
            std::memcpy(&n, hdr + 16, 8);
            if ((int64_t)kk == K) total = (total < 0 ? 0 : total) + (int64_t)n;
        }
        std::fclose(f);
    }
    if (total >= 0) return total;

    int64_t col_sum = 0, part_rows = -1;
    bool ok = true;
    for (int r = 0; r < kMaxRanks; ++r) {
        FILE* f = std::fopen(gram_path(dir, r, stem + ".part").c_str(), "rb");
        if (!f) break;
        char hdr[kHdr];
        uint32_t kk = 0, dom = 0;
        uint64_t n = 0;
        const bool good = std::fread(hdr, 1, kHdr, f) == (size_t)kHdr &&
                          std::memcmp(hdr, "RADGRAM2", 8) == 0;
        std::fclose(f);
        if (!good) { ok = false; break; }
        std::memcpy(&kk, hdr + 8, 4);
        std::memcpy(&n, hdr + 16, 8);
        std::memcpy(&dom, hdr + 24, 4);
        if (dom != 0 || kk == 0 || col_sum + (int64_t)kk > K) { ok = false; break; }
        col_sum += (int64_t)kk;
        part_rows = part_rows < 0 ? (int64_t)n : std::min(part_rows, (int64_t)n);
    }
    return (ok && col_sum == K) ? part_rows : -1;
}

/* The name less a `.weight` or `.scale` tail. */
std::string own_stem(const char* name) {
    std::string s = name ? name : "";
    const char* tails[] = { ".weight", ".scale" };
    for (const char* t : tails) {
        const size_t n = std::strlen(t);
        if (s.size() > n && s.compare(s.size() - n, n, t) == 0) { s.resize(s.size() - n); break; }
    }
    return s;
}

/* A few layers' Grams, the oldest dropped first: a MoE layer's experts read their layer's again
 * and again, a dense model reads each once, and keeping every layer's at once outgrows host RAM
 * (all layers of a large dense model total ~100 GB). */
constexpr size_t kGrams = 4;

/* One cached layer Gram: built by the first caller under its own lock so concurrent workers
 * loading different layers run disk I/O and Hadamard rotation in parallel. */
struct GramSlot {
    std::mutex mu;
    bool done = false;
    Gram g;                          /* null = looked and found nothing */
};

struct GramCache {
    std::mutex mu;                   /* the map, held only to find or add a slot */
    std::map<std::string, std::shared_ptr<GramSlot>> g;
    std::deque<std::string> order;   /* g's keys, oldest first */
};

GramCache& gram_cache() {
    static GramCache c;
    return c;
}

/* Every weight a calibrated fit found no Hessian for, once per name in insertion order: the fit
 * became round-to-nearest, and rad-convert reports the total at the end of a convert (lq_hess.h,
 * calib_miss_count). A deque keeps earlier names' bytes stable as later ones arrive; the lock is
 * needed because rad-convert quantises several weights at once. */
struct MissRecord {
    std::mutex mu;
    std::deque<std::string> names;
    std::set<std::string> seen;      /* gptq misses the same weight in up to three phases */
};

MissRecord& misses() {
    static MissRecord m;
    return m;
}

void note_miss(const char* name) {
    const char* key = name ? name : "";
    MissRecord& m = misses();
    std::lock_guard<std::mutex> lk(m.mu);
    if (!m.seen.insert(key).second) return;
    m.names.emplace_back(key);
}

/* The Grams calib_put_rows made, by the weight's own stem. */
struct RowGrams {
    std::mutex mu;
    std::map<std::string, Gram> g;
};

RowGrams& row_grams() {
    static RowGrams r;
    return r;
}

Gram row_gram(const std::string& stem) {
    RowGrams& r = row_grams();
    std::lock_guard<std::mutex> lk(r.mu);
    const auto it = r.g.find(stem);
    return it == r.g.end() ? nullptr : it->second;
}

/* S = X^T X / n, both triangles. */
void mean_gram(const float* x, int64_t n, int64_t K, float* s) {
    std::memset(s, 0, (size_t)(K * K) * sizeof(float));
    const float inv = 1.0f / (float)n;
#ifdef RAD_LQ_LAPACK
    /* Column-major X^T: its column i is row i of x, so "N" forms X^T X; the upper triangle of the
     * row-major result is LAPACK's lower. */
    const int k = (int)K, m = (int)n;
    const float zero = 0.0f;
    ssyrk_("L", "N", &k, &m, &inv, x, &k, &zero, s, &k);
#else
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 16)
#endif
    for (int64_t i = 0; i < K; ++i)
        for (int64_t r = 0; r < n; ++r) {
            const float a = x[r * K + i] * inv;
            const float* xr = x + r * K;
            float* si = s + i * K;
#ifdef _OPENMP
#pragma omp simd
#endif
            for (int64_t j = i; j < K; ++j) si[j] += a * xr[j];
        }
#endif
    constexpr int64_t B = 64;
    for (int64_t i0 = 0; i0 < K; i0 += B)
        for (int64_t j0 = i0; j0 < K; j0 += B)
            for (int64_t i = i0; i < std::min(K, i0 + B); ++i)
                for (int64_t j = std::max(j0, i + 1); j < std::min(K, j0 + B); ++j)
                    s[j * K + i] = s[i * K + j];
}

/* A panel is CB columns of H over all K rows, packed into a K x CB buffer so each k step reads one
 * contiguous line instead of striding K floats; this keeps the product compute-bound (3-5x faster
 * than unpacked). A row block is RB rows of D held as RB*CB register accumulators: 8 x 32 under
 * AVX-512 and 4 x 16 under AVX2 use sixteen and eight vector registers. Each accumulator sums k in
 * ascending order and is stored once, so panel, block and instruction set change the schedule, not
 * any sum. Both functions are forced inline so each compiles under its caller's target ISA. */
template <int RB, int CB>
__attribute__((always_inline)) inline void panel(const float* D, int64_t K, const float* P,
                                                 float* G) {
    float acc[RB][CB];
    for (int r = 0; r < RB; ++r)
        for (int c = 0; c < CB; ++c) acc[r][c] = 0.0f;
    for (int64_t k = 0; k < K; ++k) {
        const float* h = P + k * CB;
        for (int r = 0; r < RB; ++r) {
            const float d = D[r * K + k];
#pragma omp simd
            for (int c = 0; c < CB; ++c) acc[r][c] += d * h[c];
        }
    }
    for (int r = 0; r < RB; ++r)
        for (int c = 0; c < CB; ++c) G[r * K + c] = acc[r][c];
}

/* A task: one panel of H packed, then a run of row blocks against it. */
template <int RB, int CB>
__attribute__((always_inline)) inline void task(const float* D, int64_t K, const float* H,
                                                int64_t j0, float* G, int64_t b0, int64_t b1,
                                                float* pack) {
    for (int64_t k = 0; k < K; ++k) std::memcpy(pack + k * CB, H + k * K + j0, CB * sizeof(float));
    for (int64_t b = b0; b < b1; ++b) panel<RB, CB>(D + b * RB * K, K, pack, G + b * RB * K + j0);
}

/* The edges the blocks leave, one element at a time in the same k order. */
void edge(const float* D, int64_t K, const float* H, int64_t r0, int64_t r1, int64_t j0,
          int64_t j1, float* G) {
    for (int64_t r = r0; r < r1; ++r)
        for (int64_t j = j0; j < j1; ++j) {
            float s = 0.0f;
            for (int64_t k = 0; k < K; ++k) s += D[r * K + k] * H[k * K + j];
            G[r * K + j] = s;
        }
}

/* The blocked part at one shape, threaded over (panel, run of row blocks). Returns the rows and
 * columns it covered. */
template <int RB, int CB>
void blocked(const float* D, int64_t R, int64_t K, const float* H, float* G,
             void (*run)(const float*, int64_t, const float*, int64_t, float*, int64_t, int64_t,
                         float*),
             int64_t* rf, int64_t* cf) {
    const int64_t nrb = R / RB, ncb = K / CB;
    *rf = nrb * RB;
    *cf = ncb * CB;
    if (nrb == 0 || ncb == 0) { *rf = *cf = 0; return; }
    const int64_t chunk = 64;                       /* row blocks a task */
    const int64_t nch = (nrb + chunk - 1) / chunk;
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        std::vector<float> pack((size_t)(K * CB));
#ifdef _OPENMP
#pragma omp for collapse(2) schedule(dynamic, 1)
#endif
        for (int64_t cb = 0; cb < ncb; ++cb)
            for (int64_t ch = 0; ch < nch; ++ch)
                run(D, K, H, cb * CB, G, ch * chunk, std::min(nrb, (ch + 1) * chunk), pack.data());
    }
}

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx512f")))
void run_avx512(const float* D, int64_t K, const float* H, int64_t j0, float* G, int64_t b0,
                int64_t b1, float* pack) {
    task<8, 32>(D, K, H, j0, G, b0, b1, pack);
}
__attribute__((target("avx2")))
void run_avx2(const float* D, int64_t K, const float* H, int64_t j0, float* G, int64_t b0,
              int64_t b1, float* pack) {
    task<4, 16>(D, K, H, j0, G, b0, b1, pack);
}
#endif
void run_base(const float* D, int64_t K, const float* H, int64_t j0, float* G, int64_t b0,
              int64_t b1, float* pack) {
    task<4, 8>(D, K, H, j0, G, b0, b1, pack);
}

}  /* namespace */

std::string calib_stem(const char* name) {
    std::string s = own_stem(name);
    const size_t dot = s.rfind('.');
    if (dot != std::string::npos && dot + 1 < s.size()) {
        bool all_digits = true;
        for (size_t i = dot + 1; i < s.size(); ++i)
            if (s[i] < '0' || s[i] > '9') { all_digits = false; break; }
        if (all_digits) s.resize(dot);
    }
    /* An expert named by an `e<index>` component before its projection (Inkling 2's
     * `blk.7.e12.dn`) pools to the name without it, `blk.7.dn`. */
    const size_t leaf = s.rfind('.');
    if (leaf != std::string::npos && leaf > 0) {
        const size_t prev = s.rfind('.', leaf - 1);
        if (prev != std::string::npos && leaf - prev > 2 && s[prev + 1] == 'e' &&
            s.find_first_not_of("0123456789", prev + 2) == leaf)
            s.erase(prev, leaf - prev);
    }
    /* A vocabulary-weighted lm_head's width classes (output.k<B>) are rows of one weight: they
     * read the head's input Gram. */
    if (s.size() > 8 && s.compare(0, 8, "output.k") == 0 &&
        s.find_first_not_of("0123456789", 8) == std::string::npos)
        s.resize(6);
    return s;
}

/* The rank parts of `stem` (see calib_sum), block diagonal into `acc`; the number read. */
int calib_sum_parts(const char* dir, const std::string& stem, int64_t K, int64_t domain,
                    std::vector<double>* acc) {
    std::vector<std::vector<float>> parts;
    int64_t total = 0;
    for (int r = 0; r < kMaxRanks; ++r) {
        const std::string path = gram_path(dir, r, stem + ".part");
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) break;
        char hdr[kHdr];
        uint32_t kk = 0, dom = 0;
        bool ok = std::fread(hdr, 1, kHdr, f) == (size_t)kHdr && std::memcmp(hdr, "RADGRAM2", 8) == 0;
        if (ok) { std::memcpy(&kk, hdr + 8, 4); std::memcpy(&dom, hdr + 24, 4); }
        ok = ok && dom == 0 && kk > 0 && total + kk <= K;
        std::vector<float> h;
        if (ok) {
            h.resize((size_t)kk * kk);
            ok = std::fread(h.data(), 4, h.size(), f) == h.size();
        }
        std::fclose(f);
        if (!ok) {
            std::fprintf(stderr, "libquant: %s is not a usable part of the %lld-wide '%s' (a domain-0 "
                                 "RADGRAM2 within K)\n", path.c_str(), (long long)K, stem.c_str());
            return 0;
        }
        total += kk;
        parts.push_back(std::move(h));
    }
    if (parts.empty()) return 0;
    if (total != K) {
        std::fprintf(stderr, "libquant: the %zu part(s) of '%s' cover %lld of K=%lld columns\n",
                     parts.size(), stem.c_str(), (long long)total, (long long)K);
        return 0;
    }
    std::vector<double> h((size_t)(K * K), 0.0);
    int64_t off = 0;
    for (const auto& p : parts) {
        const int64_t k = (int64_t)std::llround(std::sqrt((double)p.size()));
        for (int64_t i = 0; i < k; ++i)
            for (int64_t j = 0; j < k; ++j)
                h[(size_t)((off + i) * K + off + j)] = p[(size_t)(i * k + j)];
        off += k;
    }
    if (domain != 0) {
        rotate_gram(h, K, domain);
        for (double& x : h) x = (double)(float)x;
    }
    if (acc->empty()) acc->assign(h.size(), 0.0);
    for (size_t i = 0; i < h.size(); ++i) (*acc)[i] += h[i];
    return (int)parts.size();
}

double gram_shrinkage(const float* x, int64_t n, int64_t K, const float* s) {
    if (n < 2) return 1.0;
    /* Sum over all (i, j) of sum_r (x_ri x_rj)^2 is sum_r |x_r|^4, and the diagonal's part
     * sum_r sum_i x_ri^4, so the off-diagonal variances need no K x K pass over the rows. */
    double quad = 0, quad_d = 0;
    for (int64_t r = 0; r < n; ++r) {
        double q = 0, d = 0;
        const float* xr = x + r * K;
#ifdef _OPENMP
#pragma omp simd reduction(+ : q, d)
#endif
        for (int64_t i = 0; i < K; ++i) {
            const double v = (double)xr[i] * xr[i];
            q += v;
            d += v * v;
        }
        quad += q * q;
        quad_d += d;
    }
    double sq = 0;
    for (int64_t i = 0; i < K; ++i) {
        double q = 0;
        const float* si = s + i * K;
#ifdef _OPENMP
#pragma omp simd reduction(+ : q)
#endif
        for (int64_t j = 0; j < K; ++j) q += (double)si[j] * si[j];
        sq += q - (double)si[i] * si[i];
    }
    if (!(sq > 0)) return 1.0;
    const double var = ((quad - quad_d) / (double)n - sq) / (double)(n - 1);
    return std::min(1.0, std::max(0.0, var / sq));
}

bool calib_has_rows(const char* name) { return name && *name && row_gram(own_stem(name)); }

int calib_put_rows(const char* name, int64_t K, int64_t n, const float* rows) {
    if (!name || !*name || n < 0) return RAD_E_INVAL;
    const std::string stem = own_stem(name);
    RowGrams& r = row_grams();
    if (n == 0) {                        /* a release, whatever K it names */
        std::lock_guard<std::mutex> lk(r.mu);
        r.g.erase(stem);
        return RAD_OK;
    }
    if (K <= 0 || !rows || K > INT32_MAX || n > INT32_MAX) return RAD_E_INVAL;
    auto h = std::make_shared<std::vector<float>>((size_t)(K * K));
    float* s = h->data();
    mean_gram(rows, n, K, s);
    const float keep = (float)(1.0 - gram_shrinkage(rows, n, K, s));
    double trace = 0;
    for (int64_t i = 0; i < K; ++i) trace += s[i * K + i];
    if (!std::isfinite(trace) || !(trace > 0)) return RAD_E_INVAL;
    for (int64_t i = 0; i < K; ++i) {
        const float d = s[i * K + i];
#ifdef _OPENMP
#pragma omp simd
#endif
        for (int64_t j = 0; j < K; ++j) s[i * K + j] *= keep;
        s[i * K + i] = d;
    }
    std::lock_guard<std::mutex> lk(r.mu);
    r.g[stem] = std::move(h);
    return RAD_OK;
}

int calib_sum(const char* dir, const std::string& stem, int64_t K, int64_t domain,
              std::vector<double>* acc) {
    if (const Gram own = row_gram(stem)) {
        const bool tiles = domain == 0 ||
                           (domain >= 2 && (domain & (domain - 1)) == 0 && K % domain == 0);
        if ((int64_t)own->size() != K * K || !tiles) {
            std::fprintf(stderr, "libquant: the calibration rows given for '%s' do not fit K=%lld in "
                                 "domain %lld\n", stem.c_str(), (long long)K, (long long)domain);
            return 0;
        }
        std::vector<double> h(own->begin(), own->end());
        if (domain != 0) {
            rotate_gram(h, K, domain);
            for (double& x : h) x = (double)(float)x;
        }
        if (acc->empty()) acc->swap(h);
        else for (size_t i = 0; i < h.size(); ++i) (*acc)[i] += h[i];
        return 1;
    }
    /* Sum every rank's file. Under expert parallelism a rank's `down` Hessian covers only tokens
     * routed to its own experts, so no single file holds the layer's distribution. The gate_up
     * files are duplicated across ranks; summing them scales H by the rank count, which every
     * algorithm here is invariant to. */
    int found = 0;
    for (int r = 0; r < kMaxRanks; ++r)
        if (read_gram(gram_path(dir, r, stem), K, domain, acc)) ++found;
    if (!found && (domain == 0 || (domain >= 2 && (domain & (domain - 1)) == 0 && K % domain == 0)))
        found = calib_sum_parts(dir, stem, K, domain, acc);
    return found;
}

std::string calib_resolve(const char* dir, const char* name, int64_t K) {
    const std::string pooled = calib_stem(name);
    const std::string own = own_stem(name);
    if (own != pooled && row_gram(own)) return own;
    if (!dir || !*dir || own == pooled) return pooled;
    const int64_t rows = calib_rows(dir, own, K);
    if (rows >= kOwnRowsPerK * K) return own;
    if (rows >= 0)
        std::fprintf(stderr, "libquant: '%s' was routed %lld calibration rows, fewer than %lld; it "
                             "reads the layer's Hessian '%s'\n", own.c_str(), (long long)rows,
                     (long long)(kOwnRowsPerK * K), pooled.c_str());
    return pooled;
}

Gram calib_gram(const char* dir, const char* name, int64_t K, int64_t domain, const char* who) {
    if (!name || !*name || K <= 0) return nullptr;
    if (!dir) dir = "";
    if (!*dir && !row_gram(own_stem(name))) return nullptr;
    const std::string stem = calib_resolve(dir, name, K);
    int found = 0;
    auto read = [&]() -> Gram {
        std::vector<double> acc;
        found = calib_sum(dir, stem, K, domain, &acc);
        if (!found) {
            note_miss(name);
            std::fprintf(stderr, "libquant: no calibration for '%s' in %s (looked for "
                                 "gram.r*.%s.bin); %s rounds it to nearest\n", name, dir,
                         stem.c_str(), who);
            return nullptr;
        }
        auto h = std::make_shared<std::vector<float>>(acc.size());
        for (size_t i = 0; i < acc.size(); ++i) (*h)[i] = (float)acc[i];
        return h;
    };
    if (stem != calib_stem(name) || row_gram(own_stem(name))) return read();

    const std::string key = std::string(dir) + "|" + stem + "|" + std::to_string(K) + "|" +
                            std::to_string(domain);
    GramCache& c = gram_cache();
    std::shared_ptr<GramSlot> slot;
    {
        std::lock_guard<std::mutex> lk(c.mu);
        auto it = c.g.find(key);
        if (it == c.g.end()) {
            while (c.order.size() >= kGrams) {
                c.g.erase(c.order.front());
                c.order.pop_front();
            }
            it = c.g.emplace(key, std::make_shared<GramSlot>()).first;
            c.order.push_back(key);
        }
        slot = it->second;
    }
    std::lock_guard<std::mutex> slk(slot->mu);
    if (slot->done) {
        if (!slot->g) note_miss(name);   /* the stderr line was written once per stem; this
                                            weight's fit is missing too, per weight */
        return slot->g;
    }
    Gram h = read();
    if (h)
        std::fprintf(stderr, "libquant: %s reads '%s' against %d calibration file(s), K=%lld\n",
                     who, stem.c_str(), found, (long long)K);
    slot->g = h;
    slot->done = true;
    return h;
}

void calib_note_missing(const char* name) { note_miss(name); }

size_t calib_miss_count() {
    MissRecord& m = misses();
    std::lock_guard<std::mutex> lk(m.mu);
    return m.names.size();
}

size_t calib_miss_names(const char** out, size_t n) {
    if (!out || !n) return 0;
    MissRecord& m = misses();
    std::lock_guard<std::mutex> lk(m.mu);
    size_t i = 0;
    for (const std::string& s : m.names) {
        if (i == n) break;
        out[i++] = s.c_str();
    }
    return i;
}

void mat_hess(const float* D, int64_t R, int64_t K, const float* H, float* G) {
    if (R <= 0 || K <= 0) return;
    int64_t rf = 0, cf = 0;
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
    if (__builtin_cpu_supports("avx512f")) blocked<8, 32>(D, R, K, H, G, run_avx512, &rf, &cf);
    else if (__builtin_cpu_supports("avx2")) blocked<4, 16>(D, R, K, H, G, run_avx2, &rf, &cf);
    else blocked<4, 8>(D, R, K, H, G, run_base, &rf, &cf);
#else
    blocked<4, 8>(D, R, K, H, G, run_base, &rf, &cf);
#endif
    /* The column edge of the blocked rows, then the row edge across every column. */
    if (cf < K && rf > 0) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int64_t r = 0; r < rf; ++r) edge(D, K, H, r, r + 1, cf, K, G);
    }
    if (rf < R) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int64_t j = 0; j < K; ++j) edge(D, K, H, rf, R, j, j + 1, G);
    }
}

void row_dots(const float* D, const float* G, int64_t R, int64_t K, double* out) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int64_t r = 0; r < R; ++r) {
        double s = 0.0;
        for (int64_t k = 0; k < K; ++k) s += (double)D[r * K + k] * (double)G[r * K + k];
        out[r] = s;
    }
}

}  /* namespace lq */
