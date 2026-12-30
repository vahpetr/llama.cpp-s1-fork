/* rad: expert_units.cpp -- see expert_units.h. */
#include "format/expert_units.h"

#include "rad_plugin.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace rad {

namespace {
constexpr const char* kUp = ".ffn_gate_up_exps.";
constexpr const char* kDown = ".ffn_down_exps.";
constexpr const char* kTail = ".weight";

/* Sixteen running sums, so the compiler may use vector registers without reordering one sum. */
#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
__attribute__((target_clones("default", "avx2,fma")))
#endif
float dot(const float* a, const float* b, int64_t n) {
    float acc[16] = {};
    int64_t i = 0;
    for (; i + 16 <= n; i += 16)
        for (int j = 0; j < 16; ++j) acc[j] += a[i + j] * b[i + j];
    float s = 0;
    for (; i < n; ++i) s += a[i] * b[i];
    for (int j = 0; j < 16; ++j) s += acc[j];
    return s;
}
}  /* namespace */

bool expert_weight_name(const std::string& name, std::string* prefix, int64_t* e, int* dim) {
    for (int d = 0; d < 2; ++d) {
        const char* mid = d ? kDown : kUp;
        const size_t at = name.find(mid), n = std::strlen(mid), t = std::strlen(kTail);
        if (at == std::string::npos || at == 0 || name.size() <= at + n + t) continue;
        const size_t end = name.size() - t;
        if (name.compare(end, t, kTail) != 0 || end - (at + n) > 9) continue;
        int64_t v = 0;
        bool ok = true;
        for (size_t i = at + n; i < end && ok; ++i) {
            ok = name[i] >= '0' && name[i] <= '9';
            v = v * 10 + (name[i] - '0');
        }
        if (!ok) continue;
        if (prefix) *prefix = name.substr(0, at);
        if (e) *e = v;
        if (dim) *dim = d;
        return true;
    }
    return false;
}

std::string expert_weight(const std::string& prefix, int64_t e, int dim) {
    return prefix + (dim ? kDown : kUp) + std::to_string(e) + kTail;
}

int ExpertWidths::load(const std::string& path, std::string* why) {
    std::ifstream f(path);
    if (!f) { *why = path + ": cannot be read"; return RAD_E_IO; }
    std::string line;
    for (int64_t no = 1; std::getline(f, line); ++no) {
        line = line.substr(0, line.find('#'));
        std::istringstream is(line);
        std::string prefix, rest;
        int64_t e = -1, w = 0;
        if (!(is >> prefix)) continue;
        if (!(is >> e >> w) || e < 0 || w <= 0 || (is >> rest) ||
            !width.emplace(std::make_pair(prefix, e), w).second) {
            *why = path + ":" + std::to_string(no) +
                   ": wants `<layer prefix> <expert> <width>`, each expert once";
            return RAD_E_FORMAT;
        }
    }
    if (f.bad()) { *why = path + ": read failed"; return RAD_E_IO; }
    if (width.empty()) { *why = path + ": names no expert"; return RAD_E_FORMAT; }
    return RAD_OK;
}

int64_t ExpertWidths::of(const std::string& name, int* dim) const {
    std::string prefix;
    int64_t e = 0;
    if (width.empty() || !expert_weight_name(name, &prefix, &e, dim)) return 0;
    const auto it = width.find({ prefix, e });
    return it == width.end() ? 0 : it->second;
}

int expert_live_units(const CkptWeight& down, int64_t width, std::vector<int32_t>* keep,
                      int64_t* live, std::string* why) {
    constexpr int64_t kStep = 64;
    const int64_t C = down.cols;
    std::vector<float> buf((size_t)(std::min(down.rows, kStep) * C));
    std::vector<uint8_t> on((size_t)C, 0);
    for (int64_t r = 0; r < down.rows; r += kStep) {
        const int64_t n = std::min(kStep, down.rows - r);
        const int rc = ckpt_rows_f32(down, r, n, buf.data(), why);
        if (rc != RAD_OK) return rc;
        for (int64_t i = 0; i < n; ++i) {
            const float* x = buf.data() + i * C;
            for (int64_t c = 0; c < C; ++c) on[(size_t)c] |= (uint8_t)(x[c] != 0.0f);
        }
    }
    keep->clear();
    for (int64_t c = 0; c < C; ++c) if (on[(size_t)c]) keep->push_back((int32_t)c);
    *live = (int64_t)keep->size();
    if (*live > width) {
        *why = "'" + down.name + "' has " + std::to_string(*live) + " live units and " +
               std::to_string(width) + " are asked for";
        return RAD_E_SHAPE;
    }
    /* Whole: each unit stays where it is. Narrower: the zero units left are spread evenly. A
     * trellis runs over the units, and the bits of a zero one are its neighbours' to use, which at
     * the end they are nobody's. */
    std::vector<int32_t> at((size_t)width, -1);
    for (int64_t i = 0; i < *live; ++i) {
        const int32_t c = (*keep)[(size_t)i];
        at[(size_t)(width == C ? c : i * width / *live)] = c;
    }
    keep->swap(at);
    return RAD_OK;
}

bool expert_units_moved(const std::vector<int32_t>& keep, int64_t full) {
    if (keep.empty()) return false;
    if ((int64_t)keep.size() != full) return true;
    for (size_t i = 0; i < keep.size(); ++i)
        if (keep[i] >= 0 && keep[i] != (int32_t)i) return true;
    return false;
}

int CalibRowFiles::open(const std::string& dir, std::string* why) {
    std::error_code ec;
    for (const auto& d : std::filesystem::directory_iterator(dir, ec)) {
        const std::string f = d.path().filename().string();
        /* rows.r<rank>.<stem>.bin */
        if (f.rfind("rows.r", 0) != 0 || f.size() < 12 || f.compare(f.size() - 4, 4, ".bin") != 0)
            continue;
        const size_t dot = f.find('.', 6);
        if (dot == std::string::npos || dot + 1 >= f.size() - 4) continue;
        files[f.substr(dot + 1, f.size() - 4 - dot - 1)].push_back(d.path().string());
    }
    if (ec) { *why = dir + ": " + ec.message(); return RAD_E_IO; }
    if (files.empty()) { *why = dir + " holds no rows.r<rank>.<name>.bin"; return RAD_E_NOTFOUND; }
    for (auto& [k, v] : files) std::sort(v.begin(), v.end());
    return RAD_OK;
}

int CalibRowFiles::read(const std::string& stem, int64_t K, std::vector<float>* x, int64_t* n,
                        std::string* why) const {
    x->clear();
    *n = 0;
    const auto it = files.find(stem);
    if (it == files.end()) return RAD_OK;
    for (const std::string& path : it->second) {
        std::ifstream f(path, std::ios::binary);
        unsigned char h[64];
        if (!f.read((char*)h, sizeof h) || std::memcmp(h, "RADROWS1", 8) != 0) {
            *why = path + " is not a RADROWS1 file";
            return RAD_E_FORMAT;
        }
        uint32_t k = 0, domain = 0, dtype = 0;
        uint64_t st = 0;
        std::memcpy(&k, h + 8, 4);
        std::memcpy(&st, h + 16, 8);
        std::memcpy(&domain, h + 32, 4);
        std::memcpy(&dtype, h + 36, 4);
        if ((int64_t)k != K || domain != 0 || dtype > 2 || st == 0 || st > (1u << 24)) {
            *why = path + ": K=" + std::to_string(k) + ", domain " + std::to_string(domain) +
                   ", dtype " + std::to_string(dtype) + ", " + std::to_string(st) +
                   " rows; wants K=" + std::to_string(K) + " in the model's own domain";
            return RAD_E_FORMAT;
        }
        const size_t cnt = (size_t)st * (size_t)K, was = x->size(), eb = dtype == 2 ? 4 : 2;
        std::vector<uint8_t> raw(cnt * eb);
        if (!f.read((char*)raw.data(), (std::streamsize)raw.size()) ||
            f.peek() != std::ifstream::traits_type::eof()) {
            *why = path + ": its size is not its header's";
            return RAD_E_FORMAT;
        }
        x->resize(was + cnt);
        float* out = x->data() + was;
        if (dtype == 2) std::memcpy(out, raw.data(), raw.size());
        else if (dtype == 1)
            for (size_t i = 0; i < cnt; ++i) {
                uint16_t v;
                std::memcpy(&v, raw.data() + 2 * i, 2);
                const uint32_t b = (uint32_t)v << 16;
                std::memcpy(out + i, &b, 4);
            }
        else
            for (size_t i = 0; i < cnt; ++i) {
                uint16_t v;
                std::memcpy(&v, raw.data() + 2 * i, 2);
                out[i] = rad_f16_to_f32(v);
            }
        for (size_t i = 0; i < cnt; ++i)
            if (!std::isfinite(out[i])) { *why = path + " holds a value that is not finite"; return RAD_E_FORMAT; }
        *n += (int64_t)st;
    }
    return RAD_OK;
}

int CalibRowFiles::read_expert(const std::string& stem, int64_t K, int64_t least,
                               std::vector<float>* x, int64_t* n, int64_t* own,
                               std::string* why) const {
    int rc = read(stem, K, x, n, why);
    *own = *n;
    const int64_t want = least - *n;
    if (rc != RAD_OK || want <= 0) return rc;
    std::vector<float> layer;
    int64_t have = 0;
    rc = read(stem.substr(0, stem.rfind('.')), K, &layer, &have, why);
    if (rc != RAD_OK || have == 0) return rc;
    const int64_t add = std::min(have, want);
    x->reserve((size_t)((*n + add) * K));
    for (int64_t i = 0; i < add; ++i) {
        const float* r = layer.data() + (i * have / add) * K;
        x->insert(x->end(), r, r + K);
    }
    *n += add;
    return RAD_OK;
}

std::string CalibRowFiles::fingerprint() const {
    std::string s;
    for (const auto& [stem, paths] : files)
        for (const std::string& p : paths) {
            std::error_code a, b;
            const auto bytes = std::filesystem::file_size(p, a);
            const auto at = std::filesystem::last_write_time(p, b).time_since_epoch().count();
            s += std::filesystem::path(p).filename().string() + " " +
                 std::to_string(a ? 0 : (unsigned long long)bytes) + " " +
                 std::to_string(b ? 0 : (long long)at) + ",";
        }
    return s;
}

int expert_down_rows(const CkptWeight& up, const float* x, int64_t n, double c,
                     std::vector<float>* h, std::string* why) {
    if (!(c > 0)) { *why = "the activation's tanh clamp is not known"; return RAD_E_INVAL; }
    const int64_t U = up.rows, K = up.cols;
    constexpr int64_t kStep = 32;          /* rows of the first matrix held at once: in L2 */
    h->assign((size_t)(n * U), 0.0f);
    std::vector<float> w((size_t)(std::min(U, kStep) * K));
    const float cf = (float)c, inv = (float)(1.0 / c);
    for (int64_t u0 = 0; u0 < U; u0 += kStep) {
        const int64_t m = std::min(kStep, U - u0);
        const int rc = ckpt_rows_f32(up, u0, m, w.data(), why);
        if (rc != RAD_OK) return rc;
        for (int64_t r = 0; r < n; ++r) {
            const float* xr = x + r * K;
            float* out = h->data() + r * U + u0;
            for (int64_t u = 0; u < m; ++u) {
                const float s = dot(xr, w.data() + u * K, K);
                const float a = s > 0 ? cf * std::tanh(s * inv) : 0.0f;
                out[u] = a * a;
            }
        }
    }
    return RAD_OK;
}

}  /* namespace rad */
