/* cvec.cpp -- loading and validating a GGUF control vector (core/cvec.h). The reader is
 * core/text/gguf.cpp, which maps the file and sizes its tensors. */
#include "cvec.h"
#include "rad_core.h"

#include "text/gguf.h"

#include "rad_plugin.h"   /* rad_f16_to_f32, for f16 direction rows */

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fcntl.h>
#include <fstream>
#include <sys/stat.h>
#include <unistd.h>

#include "util/json.h"

namespace rad {
namespace {

/* FNV-1a over the table, so two different vectors never share a cache partition.
 * Uses the legacy 19-digit offset basis so existing control-vector salts stay stable
 * (see tests/cvec_test.cpp: the_single_vector_salt_is_unchanged). */
inline constexpr uint64_t kCvecFnvBasis = 1469598103934665603ull;
uint64_t hash_table(const ControlVector& cv) {
    uint64_t h = fnv1a64(cv.dir.data(), cv.dir.size() * sizeof(float), kCvecFnvBasis);
    h = fnv1a64(cv.scales.data(), cv.scales.size() * sizeof(float), h);
    return h ? h : 1ull;
}

}  /* namespace */

std::string control_vector_sidecar_path(const std::string& model_path) {
    const size_t slash = model_path.find_last_of("/\\");
    const size_t dot   = model_path.find_last_of('.');
    const bool has_ext = dot != std::string::npos && (slash == std::string::npos || dot > slash);
    return (has_ext ? model_path.substr(0, dot) : model_path) + ".control-vector.gguf";
}

namespace {

bool file_present(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return false;
    f.seekg(0, std::ios::end);
    return f.tellg() > 0;
}

}  /* namespace */

int control_vector_discover(const std::string& model_path, const std::string& arch,
                            const std::string& radiance_home, std::string* found,
                            std::string* tried, int64_t n_embd, int64_t n_layers,
                            const std::string& extra_dir) {
    if (!found) return RAD_E_INVAL;
    found->clear();
    if (tried) tried->clear();

    std::vector<std::string> cand;
    const size_t slash = model_path.find_last_of("/\\");
    const std::string dir = slash == std::string::npos ? std::string(".") : model_path.substr(0, slash);
    if (!model_path.empty()) {
        cand.push_back(control_vector_sidecar_path(model_path));
        /* One file for a directory of containers: each quant of the family shares the directions,
         * since the file names the architecture and its width, not the quantisation. */
        cand.push_back(dir + "/control-vector.gguf");
    }
    /* The published default is keyed by what the engine reads from the container itself: the
     * architecture id, width, and depth. Files lead with the model's name for readability
     * (`qwen4-35b-a3b-qwen4exp-2048-40-control-vector.gguf`), never as a lookup input, so the
     * engine searches each vector directory for `<anything>-<key>-control-vector.gguf` or bare
     * `<key>-control-vector.gguf`. Every match is offered as a candidate in name order so an empty
     * or partial file falls through to the next match. */
    if (!arch.empty() && n_embd > 0 && n_layers > 0) {
        const std::string key = arch + "-" + std::to_string(n_embd) + "-" + std::to_string(n_layers);
        const std::string suffix = "-" + key + "-control-vector.gguf";
        const std::string plain = key + "-control-vector.gguf";
        auto scan_dir = [&](const std::string& vdir) {
            std::vector<std::string> hits;
            std::error_code ec;
            for (std::filesystem::directory_iterator it(vdir, ec), end; !ec && it != end;
                 it.increment(ec)) {
                if (!it->is_regular_file(ec)) continue;
                const std::string name = it->path().filename().string();
                if (name == plain ||
                    (name.size() > suffix.size() &&
                     name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0))
                    hits.push_back(it->path().string());
            }
            std::sort(hits.begin(), hits.end());
            cand.insert(cand.end(), hits.begin(), hits.end());
            if (hits.empty()) cand.push_back(vdir + "/<model>-" + plain);
        };
        if (!radiance_home.empty()) {
            size_t at = 0;
            while (at <= radiance_home.size()) {
                const size_t colon = radiance_home.find(':', at);
                const std::string home = radiance_home.substr(
                    at, colon == std::string::npos ? std::string::npos : colon - at);
                if (!home.empty()) scan_dir(home + "/vectors");
                if (colon == std::string::npos) break;
                at = colon + 1;
            }
        }
        if (!extra_dir.empty()) scan_dir(extra_dir);
    }

    for (const std::string& p : cand) {
        if (tried) {
            if (!tried->empty()) *tried += ", ";
            *tried += p;
        }
        if (file_present(p)) { *found = p; return RAD_OK; }
    }
    return RAD_OK;
}


const char* control_vector_mode_name(CvecMode m) {
    if (m == CvecMode::Add)  return "add";
    if (m == CvecMode::Cast) return "cast";
    return "project";
}

bool control_vector_mode_parse(const std::string& s, CvecMode* out) {
    if (s == "project") { if (out) *out = CvecMode::Project; return true; }
    if (s == "add")     { if (out) *out = CvecMode::Add;     return true; }
    if (s == "cast")    { if (out) *out = CvecMode::Cast;    return true; }
    return false;
}

/* The package's own JSON beside the vector (`<stem>.json`), the only place the operation's
 * parameters are stated: `{"mode": "project", "scale": 1.0, "layer_range": [4, 44]}` for the
 * published Flash-Next vector. Absent, the defaults apply. A file that is not JSON or names a mode
 * other than `project` or `add` is refused. */
namespace {

struct PackageJson {
    int      first = 0, last = -1;   /* -1: not stated */
    float    scale = 1.0f;
    bool     has_scale = false;      /* a GLP file's alpha is its own unless this is set */
    CvecMode mode  = CvecMode::Project;
};

std::string companion_json_path(const std::string& gguf_path) {
    std::string stem = gguf_path;
    const size_t dot = stem.find_last_of('.');
    const size_t slash = stem.find_last_of("/\\");
    if (dot != std::string::npos && (slash == std::string::npos || dot > slash))
        stem = stem.substr(0, dot);
    return stem + ".json";
}

/* Returns 0 when read into *raw_out, 1 when absent (ENOENT), or a negative status with *why set. */
int read_companion_json_file(const std::string& gguf_path, std::string* path_out,
                             std::string* raw_out, std::string* why) {
    *path_out = companion_json_path(gguf_path);
    const std::string& path = *path_out;
    const int fd = ::open(path.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) return errno == ENOENT ? 1 : RAD_E_IO;
    struct stat st{};
    constexpr int64_t kMaxPackageJsonBytes = 256 * 1024;
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0 ||
        st.st_size > kMaxPackageJsonBytes) {
        ::close(fd);
        *why = "control vector " + path + ": companion JSON must be a regular file <= 256 KiB";
        return RAD_E_INVAL;
    }
    raw_out->assign((size_t)st.st_size, '\0');
    size_t at = 0;
    while (at < raw_out->size()) {
        const ssize_t n = ::read(fd, raw_out->data() + at, raw_out->size() - at);
        if (n < 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            *why = "control vector " + path + ": read failed";
            return RAD_E_IO;
        }
        if (n == 0) break;
        at += (size_t)n;
    }
    ::close(fd);
    raw_out->resize(at);
    return RAD_OK;
}

bool parse_strict_i64(const std::string& s, int64_t* out) {
    if (s.empty() || std::isspace((unsigned char)s[0])) return false;
    try {
        size_t pos = 0;
        const long long v = std::stoll(s, &pos);
        if (pos != s.size()) return false;
        *out = (int64_t)v;
        return true;
    } catch (...) {
        return false;
    }
}

int parse_layer_range(const Json& j, const std::string& path, int* first, int* last,
                      std::string* why) {
    const auto r = j.find("layer_range");
    if (r == j.end()) return RAD_OK;
    if (!r->is_array() || r->size() != 2 ||
        !(*r)[0].is_number_integer() || !(*r)[1].is_number_integer()) {
        *why = "control vector " + path + ": 'layer_range' must be a 2-element integer array";
        return RAD_E_FORMAT;
    }
    const int64_t r0 = (*r)[0].get<int64_t>();
    const int64_t r1 = (*r)[1].get<int64_t>();
    if (r0 < INT_MIN || r0 > INT_MAX || r1 < INT_MIN || r1 > INT_MAX) {
        *why = "control vector " + path + ": 'layer_range' values out of range";
        return RAD_E_FORMAT;
    }
    *first = (int) r0;
    *last  = (int) r1;
    return RAD_OK;
}

int read_package_json(const std::string& gguf_path, PackageJson* out, std::string* why) {
    *out = PackageJson{};
    std::string path, raw;
    const int frc = read_companion_json_file(gguf_path, &path, &raw, why);
    if (frc != RAD_OK) return frc > 0 ? RAD_OK : frc;
    try {
        const Json j = Json::parse_container(raw);
        if (j.is_discarded() || !j.is_object()) {
            *why = "control vector " + path + ": invalid JSON";
            return RAD_E_FORMAT;
        }
        if (const auto m = j.find("mode"); m != j.end()) {
            if (!m->is_string() || !control_vector_mode_parse(m->get<std::string>(), &out->mode) ||
                out->mode == CvecMode::Cast) {
                *why = "control vector " + path + ": mode '" +
                       (m->is_string() ? m->get<std::string>() : m->dump()) +
                       "'; only 'project' and 'add' are implemented";
                return RAD_E_UNSUPPORTED;
            }
        }
        RAD_TRY(parse_layer_range(j, path, &out->first, &out->last, why));
        if (const auto s = j.find("scale"); s != j.end()) {
            if (!s->is_number()) {
                *why = "control vector " + path + ": 'scale' must be a finite number";
                return RAD_E_FORMAT;
            }
            const double sv = s->get<double>();
            const float sf = (float) sv;
            if (!std::isfinite(sv) || !std::isfinite(sf)) {
                *why = "control vector " + path + ": 'scale' must be a finite number";
                return RAD_E_FORMAT;
            }
            out->scale = sf;
            out->has_scale = true;
        }
    } catch (const std::exception& e) {
        *why = "control vector " + path + ": not readable JSON (" + e.what() + ")";
        return RAD_E_INVAL;
    }
    return RAD_OK;
}

}  /* namespace */

namespace {

/* A direction row may be F32 or F16. Published direction packages consist primarily of direction
 * rows (e.g. 42 x [4096, 8] = 5.5 MB in F32), so F16 halves file size while preserving direction
 * precision well below evaluation noise (relative L2 error <= 2.2e-4, 1-cos <= 2.4e-8 after
 * renormalization; per-layer scale is recovered from the decoded row). Metadata tensors such as
 * router.* and tgate.* remain F32 (`f32_rows`) because they are small and consumed raw. */
int64_t dir_rows(const GgufTensor& t, int64_t n_embd) {
    const uint32_t dt = gguf_to_rad_dtype(t.ggml_type);
    if (dt != RAD_F32 && dt != RAD_F16) return 0;
    if (t.n_dims == 1 && t.ne[0] == n_embd) return 1;
    if (t.n_dims == 2 && t.ne[0] == n_embd && t.ne[1] >= 1) return t.ne[1];
    return 0;
}

/* Decode a direction tensor to f32: an F32 one is copied verbatim, an F16 one through
 * rad_f16_to_f32(), which is exact (subnormals renormalised, inf/NaN preserved -- the finite
 * checks on the normalised rows then catch a NaN exactly where an f32 file's would). */
bool decode_dir(const GgufFile& f, const GgufTensor& t, size_t want, std::vector<float>* out) {
    const void* raw = f.tensor_data(t);
    if (!raw) return false;
    const size_t n = (size_t) t.ne[0] * (size_t) (t.n_dims >= 2 ? t.ne[1] : 1);
    if (n != want) return false;
    out->resize(n);
    if (gguf_to_rad_dtype(t.ggml_type) == RAD_F16) {
        const uint16_t* h = (const uint16_t*) raw;
        for (size_t i = 0; i < n; ++i) (*out)[i] = rad_f16_to_f32(h[i]);
    } else {
        std::memcpy(out->data(), raw, n * sizeof (float));
    }
    return true;
}

/* GLP (weightless's docs/spec/GLP.md) states its operation in the vector file's own `glp.*` keys.
 * A plugin that applies GLP's `hc_fold_pre_engram` site (RadArchProbe::control_vector_glp) takes
 * these files and no others, held to the reader rules that site needs: the `project` mode, format
 * version 3 (the version that defines the site), one direction a layer at one alpha. The keys that
 * change the operation in other versions -- version 2's per-direction and per-layer scales, version
 * 4's clamps, stream conventions, biases and oblique probes -- are refused rather than skipped, as
 * the format requires: a reader that ignores one steers differently from what the file was tuned
 * on. Keys that only describe the file, such as glp.content_sha256 and glp.layer_ids_zero_based,
 * are not read. Sets `*alpha` to the package JSON's `scale` when it states one, else
 * `glp.alpha_default`. */
int read_glp(const GgufFile& f, const std::string& path, const PackageJson& pj, float* alpha,
             std::string* err, const char* model) {
    const auto fail = [err, &path](const std::string& why) {
        if (err) *err = "control vector " + path + ": " + why;
        return RAD_E_INVAL;
    };
    std::string hook, mode, derived;
    int64_t version = 0, rank = 1;
    f.get_str("glp.hook_point", &hook);
    if (hook != "hc_fold_pre_engram")
        return fail("this model applies GLP files at hc_fold_pre_engram only, and the file's "
                    "glp.hook_point is '" + hook + "'");
    if (!f.get_str("glp.mode", &mode) || mode != "project")
        return fail("glp.mode is '" + (mode.empty() ? std::string("add") : mode) +
                    "'; only 'project' is implemented at the fold site");
    if (!f.get_i64("glp.spec_version", &version) || version != 3)
        return fail("glp.spec_version is " + std::to_string(version) + "; this reader implements "
                    "version 3, the one that defines hc_fold_pre_engram");
    if (f.get_i64("glp.rank", &rank) && rank != 1)
        return fail("glp.rank is " + std::to_string(rank) + "; only rank 1 is implemented");
    for (const char* k : {"glp.dir_scales", "glp.layer_scales", "glp.clamp", "glp.clamp_tau",
                          "glp.layer_taus", "glp.stream_convention", "glp.layer_biases",
                          "glp.orientation_margin", "glp.probe_sha256"})
        if (f.find(k))
            return fail(std::string(k) + " is not implemented by this reader");
    double a = 1.0;
    f.get_f64("glp.alpha_default", &a);
    *alpha = pj.has_scale ? pj.scale : (float) a;
    if (!std::isfinite(*alpha) || *alpha < 0.0f)
        return fail("its alpha is not a finite number >= 0");
    if (f.get_str("glp.derived_at", &derived) && derived != hook)
        RAD_WARN("control vector: %s: derived at %s and applied at %s", path.c_str(),
                 derived.c_str(), hook.c_str());
    /* A direction belongs to the checkpoint it was derived on (glp.base_model at
     * glp.base_revision). A .rad carries its model's name and no revision, so a name that is
     * clearly another model's -- neither one's letters and digits, after any "org/", contain the
     * other's -- is a loud warning rather than a refusal (GLP.md leaves that to the reader). */
    std::string base, rev;
    if (f.get_str("glp.base_model", &base) && model && *model) {
        const auto key = [](const std::string& s) {
            std::string k;
            for (unsigned char ch : s.substr(s.rfind('/') + 1))
                if (std::isalnum(ch)) k += (char) std::tolower(ch);
            return k;
        };
        const std::string fk = key(base), mk = key(model);
        if (!fk.empty() && !mk.empty() && fk.find(mk) == std::string::npos &&
            mk.find(fk) == std::string::npos) {
            f.get_str("glp.base_revision", &rev);
            RAD_WARN("control vector: %s: derived on %s%s%s, and this model is '%s' -- applied "
                     "to another checkpoint, its directions are undefined", path.c_str(),
                     base.c_str(), rev.empty() ? "" : " at ", rev.c_str(), model);
        }
    }
    return RAD_OK;
}

/* Validate an open container and keep its directions. `path` names it in messages; `pj` is the
 * package's JSON, or its defaults, and `pj_why` why it was refused ("" when it was not). `upload`
 * adds the checks for bytes an admin request brought: plain-decimal tensor names, and lengths
 * that stay finite in f32. A file the deployment found for itself is read as it always was. `glp`
 * is the plugin's RadArchProbe::control_vector_glp: non-null, only GLP fold-site files load. */
int read_vector(const GgufFile& f, const std::string& path, const PackageJson& pj,
                const std::string& pj_why, bool upload, const std::string& arch, int64_t n_embd,
                int64_t n_model_layers, const CvecTune& tune, ControlVector* out,
                std::string* err, const char* glp = nullptr, const char* model = nullptr) {
    const auto fail = [err](const std::string& why) {
        if (err) *err = why;
        return RAD_E_INVAL;
    };
    std::string a;
    if (!f.get_str("general.architecture", &a) || a != "controlvector")
        return fail("control vector " + path + ": general.architecture is '" + a +
                    "', not 'controlvector' -- this is not a control vector");

    /* The hint is optional in llama.cpp's generator, but when a file states one it must be this
     * model's architecture: a direction is a basis vector inferred from that architecture's
     * residual stream, and nothing else. A GLP file may name it in GLP's words instead: the
     * plugin's GLP name, alone or followed by a release ("dsv41-flash-1214"). */
    std::string hint;
    const bool glp_named = glp && f.get_str("controlvector.model_hint", &hint) &&
                           (hint == glp || hint.rfind(std::string(glp) + "-", 0) == 0);
    if (!glp_named && f.get_str("controlvector.model_hint", &hint) && !hint.empty() &&
        !arch.empty() && hint != arch)
        return fail("control vector " + path + ": the vector is for architecture '" + hint +
                    "', this container is '" + arch + "' -- a direction from another model's "
                    "residual basis would move hidden states along a meaningless axis");

    /* The file's directions: direction.<l>, one dimensional, F32, n_embd wide. Anything else is
     * refused rather than skipped, because a quietly missing layer is a differently steered model. */
    int64_t n_dir = 0, dir_first = -1, dir_last = -1;
    for (const GgufTensor& t : f.tensors()) {
        if (t.name.rfind("direction.", 0) != 0)
            return fail("control vector " + path + ": tensor '" + t.name +
                        "' is not a direction.<layer> entry");
        /* An upload's names are plain decimal and nothing else: "direction.07" or "direction.7x"
         * would be counted as layer 7 here and never found by that name below. So are a GLP
         * file's: "direction.7.1" is a rank-k row, which this reader does not apply. */
        const std::string num = t.name.substr(std::min<size_t>(10, t.name.size()));
        const bool plain = !num.empty() && num.size() <= 9 && !(num.size() > 1 && num[0] == '0') &&
                           num.find_first_not_of("0123456789") == std::string::npos;
        int64_t layer = 0;
        bool numbered = false;
        if (upload || glp) {
            numbered = plain && parse_strict_i64(num, &layer);
        } else {
            try {
                size_t pos = 0;
                layer = std::stoll(num, &pos);
                numbered = pos > 0;
            } catch (...) {
                numbered = false;
            }
        }
        if (!numbered)
            return fail("control vector " + path + ": tensor name '" + t.name +
                        "' does not end in a layer number");
        /* 1 .. n_layers-1: the table is indexed by layer (row 0 is unused, the format carrying no
         * direction for it), so direction.<n_layers> would write one row past it. */
        if (layer < 1 || layer >= n_model_layers)
            return fail("control vector " + path + ": direction." + std::to_string(layer) +
                        " is outside this model's " + std::to_string(n_model_layers) + " layers");
        if (t.n_dims != 1 || t.ne[0] != n_embd)
            return fail("control vector " + path + ": " + t.name + " is shape [" +
                        std::to_string(t.ne[0]) + "] with rank " + std::to_string(t.n_dims) +
                        "; this model's residual streams are " + std::to_string(n_embd) +
                        " wide and a direction is one row of that");
        if (gguf_to_rad_dtype(t.ggml_type) != RAD_F32 && gguf_to_rad_dtype(t.ggml_type) != RAD_F16)
            return fail("control vector " + path + ": " + t.name +
                        " is neither F32 nor F16 -- directions are stored as f32 or f16");
        if (glp && gguf_to_rad_dtype(t.ggml_type) != RAD_F32)
            return fail("control vector " + path + ": " + t.name + " is not F32, as GLP requires");
        if (dir_first < 0 || layer < dir_first) dir_first = layer;
        if (layer > dir_last)                  dir_last  = layer;
        ++n_dir;
    }
    if (n_dir == 0) return fail("control vector " + path + ": the file holds no directions");

    /* The package's parameters: its JSON, else every direction the file carries at scale 1, as
     * llama.cpp applies a control vector given no layer range. The caller's own come first. */
    if (!pj_why.empty()) return fail(pj_why);
    float alpha = 0.0f;
    /* A .rad names no checkpoint: its model name is then the arch id, with nothing to compare. */
    if (glp) RAD_TRY(read_glp(f, path, pj, &alpha, err, model && arch != model ? model : nullptr));
    int first = pj.first, last = pj.last;
    float scale = glp ? alpha : pj.scale;
    CvecMode mode = pj.mode;
    if (last < 0) { first = (int) dir_first; last = (int) dir_last; }
    if (tune.first) first = *tune.first;
    if (tune.last) last = *tune.last;
    if (tune.strength) scale = *tune.strength;
    if (tune.mode) mode = *tune.mode;
    if (first < 1 || last < first)
        return fail("control vector " + path + ": the layer range " + std::to_string(first) + ":" +
                    std::to_string(last) + " is empty");
    if (last >= n_model_layers)
        return fail("control vector " + path + ": the layer range " + std::to_string(first) + ":" +
                    std::to_string(last) + " runs past this model's " +
                    std::to_string(n_model_layers) + " layers");
    if (mode == CvecMode::Cast)
        return fail("control vector " + path + ": mode 'cast' is not supported for direction files");
    if (glp) {
        if (mode != CvecMode::Project)
            return fail("control vector " + path + ": a GLP fold-site file only projects");
        if (!(scale >= 0.0f) || !std::isfinite(scale))
            return fail("control vector " + path + ": its alpha is not a finite number >= 0");
    } else if (mode == CvecMode::Project) {
        if (!(scale > 0.0f) || !std::isfinite(scale))
            return fail("control vector " + path + ": its scale is not a positive number");
    } else {
        if (scale == 0.0f || !std::isfinite(scale))
            return fail("control vector " + path + ": its scale must be a finite nonzero number");
    }

    out->n_embd = n_embd;
    /* Indexed by layer: rows 0..n_layers-1. Row 0 stays zero, the format carrying no direction
     * for layer 0, and every row a model can name exists. */
    out->n_layers = n_model_layers;
    out->n_dirs = n_dir;
    out->first = first;
    out->last = last;
    out->user_scale = scale;
    out->mode = mode;
    out->path = path;
    out->dir.assign((size_t) (out->n_layers * n_embd), 0.0f);
    out->scales.assign((size_t) out->n_layers, 0.0f);
    out->norms.assign((size_t) out->n_layers, 0.0f);

    double worst = 0.0;
    for (int64_t l = 1; l < n_model_layers; ++l) {
        const GgufTensor* t = f.tensor("direction." + std::to_string(l));
        if (!t) continue;
        std::vector<float> row;
        if (!decode_dir(f, *t, (size_t) n_embd, &row))
            return fail("control vector " + path + ": " + t->name + " lies outside the file");
        double nn = 0.0;
        for (int64_t i = 0; i < n_embd; ++i)
            nn += (double) row[(size_t) i] * (double) row[(size_t) i];
        const double norm = std::sqrt(nn);
        if (!(norm > 0.0) || !std::isfinite(norm))
            return fail("control vector " + path + ": " + t->name + " has no direction");

        float* dst = &out->dir[(size_t) (l * n_embd)];
        /* GLP's directions are applied as stored, with alpha as the layer's scale: the format
         * ships them unit and forbids folding alpha into the data, so one that is not unit is
         * refused rather than renormalised. */
        if (glp) {
            if (std::fabs(norm - 1.0) > 1e-4)
                return fail("control vector " + path + ": " + t->name + " has length " +
                            std::to_string(norm) + "; GLP directions are unit");
            std::memcpy(dst, row.data(), (size_t) n_embd * sizeof(float));
            out->norms[(size_t) l] = (float) norm;
            out->scales[(size_t) l] = (l >= first && l <= last) ? scale : 0.0f;
            continue;
        }
        const float inv = (float) (1.0 / norm);
        bool finite = std::isfinite(inv) && std::isfinite((float) norm) &&
                      std::isfinite((float) norm * scale);
        for (int64_t i = 0; i < n_embd; ++i) {
            dst[i] = row[(size_t) i] * inv;
            finite = finite && std::isfinite(dst[i]);
        }
        if (!finite)
            return fail("control vector " + path + ": " + t->name +
                        " has a length this format's f32 cannot normalise");
        out->norms[(size_t) l] = (float) norm;
        /* Zero outside the range: a layer is steered exactly when its scale is nonzero
         * (abi/rad_builder.h, RadControlVector), and a file carries directions for layers the
         * package's JSON leaves out. The row is kept so a range change needs no new upload. */
        out->scales[(size_t) l] = (l >= first && l <= last) ? (float) norm * scale : 0.0f;

        /* A layer inside the range with no direction would silently be unsteered. */
        if (l >= first && l <= last) worst = std::max(worst, std::fabs(norm - 1.0));
    }
    for (int64_t l = first; l <= last; ++l)
        if (out->norms[(size_t) l] == 0.0f)
            return fail("control vector " + path + ": the range " + std::to_string(first) + ":" +
                        std::to_string(last) + " includes layer " + std::to_string(l) +
                        ", which has no direction in the file");

    if (mode == CvecMode::Project && worst > 1e-2)
        RAD_WARN("control vector: %s: the directions are not unit-normalised (worst |norm - 1| "
                 "= %.4f); each is divided by its own norm, so the operation is unchanged",
                 path.c_str(), worst);
    return RAD_OK;
}

}  /* namespace */

namespace {

struct PidSpec {
    float kp    = 1.0f;
    float ki    = 0.0f;
    float kd    = 0.0f;
    float gamma = 0.0f;
    float i_max = 0.0f;
};

struct TokenGateSpec {
    std::string        name;
    float              tau_lo     = 0.0f;
    float              tau_hi     = 0.0f;
    float              scale      = 1.0f;
    float              sign       = 1.0f;
    int32_t            phase_mask = 7;
    int32_t            steer_mode      = RAD_STEER_ADDITIVE;
    bool               has_target_proj = false;
    bool               has_target_cos  = false;
    std::vector<float> target_vals;
    int64_t            gate_layer      = 0; /* 0 -> inherit token_gates.gate_layer */
    bool               has_gate_layer  = false;
    bool               has_layer_range = false;
    int                first           = 0;
    int                last            = -1;
    PidSpec            pid{};
};

struct CastPackageJson {
    CvecMode mode  = CvecMode::Project;
    int      first = 0, last = -1;
    float    scale = 1.0f;
    /* CAST routing metadata (optional in cast mode when token_gates is present). */
    bool                     has_cast_obj      = false;
    int64_t                  cast_router_layer = 0;
    int64_t                  cast_n_routes     = 0;
    int64_t                  cast_n_experts    = 0;
    int64_t                  cast_think_after  = 24;
    float                    cast_min_margin   = 0.0f;
    bool                     cast_skip_answer_on_tools = false;
    std::vector<float>       cast_bias;
    std::vector<int32_t>     cast_rmap;
    std::vector<std::string> cast_route_names;
    /* Expert steering geometry and OOD router metadata (optional). */
    std::vector<int32_t>            cast_expert_mode;
    std::vector<bool>               cast_expert_has_proj;
    std::vector<bool>               cast_expert_has_cos;
    std::vector<std::vector<float>> cast_expert_targets;
    int64_t                         cast_ood_rank        = 0;
    int64_t                         cast_ood_whiten_mode = 0;
    bool                            has_ood_whiten_mode  = false;
    float                           cast_ood_max_dist    = 0.0f;
    /* Sampler </think> logit-bias exit (optional). */
    CastThinkExitConfig                        cast_think_exit;
    std::map<std::string, CastThinkExitConfig> cast_think_exit_by_effort;
    /* Per-token soft-ramp gate metadata (optional). */
    bool                       has_token_gates      = false;
    bool                       has_tgate_gate_layer = false;
    int64_t                    tgate_gate_layer     = 0;
    int                        tgate_first          = 0;
    int                        tgate_last           = -1;
    float                      tgate_scale          = 1.0f;
    int64_t                    tgate_think_after    = -1;
    std::vector<TokenGateSpec> tgate_specs;
};

bool parse_steer_mode_str(const std::string& s, int32_t* out) {
    if (s == "additive")                { *out = RAD_STEER_ADDITIVE;          return true; }
    if (s == "norm_preserving")         { *out = RAD_STEER_NORM_PRESERVING;   return true; }
    if (s == "clamped_norm_preserving") { *out = RAD_STEER_CLAMPED_NORM_PROJ; return true; }
    if (s == "geodesic_cosine_clamp")   { *out = RAD_STEER_GEODESIC_COS;      return true; }
    return false;
}

bool parse_target_entry(const Json& jv, std::vector<float>* out, const std::string& label,
                        std::string* why) {
    out->clear();
    if (jv.is_number()) {
        const float v = (float) jv.get<double>();
        if (!std::isfinite(v)) {
            *why = label + " must be finite";
            return false;
        }
        out->push_back(v);
        return true;
    }
    if (jv.is_array() && !jv.empty()) {
        for (const auto& elem : jv) {
            if (!elem.is_number()) {
                *why = label + " array entries must be numbers";
                return false;
            }
            const float v = (float) elem.get<double>();
            if (!std::isfinite(v)) {
                *why = label + " contains a non-finite entry";
                return false;
            }
            out->push_back(v);
        }
        return true;
    }
    *why = label + " must be a number or non-empty array of numbers";
    return false;
}

float resolve_layer_target(const std::vector<float>& vals, int64_t l, int first, int last,
                           int64_t n_model_layers, const std::string& label, std::string* why,
                           bool* ok) {
    *ok = true;
    if (vals.empty()) return 0.0f;
    if (vals.size() == 1) return vals[0];
    if ((int64_t) vals.size() == n_model_layers) return vals[(size_t) l];
    const int64_t span = (int64_t) last - (int64_t) first + 1;
    if (span > 0 && (int64_t) vals.size() == span && l >= first && l <= last)
        return vals[(size_t) (l - first)];
    *ok = false;
    *why = label + ": array length " + std::to_string(vals.size()) +
           " must be 1, layer_range span (" + std::to_string(span) + "), or n_layers (" +
           std::to_string(n_model_layers) + ")";
    return 0.0f;
}

int read_cast_package_json(const std::string& gguf_path, CastPackageJson* out, std::string* why) {
    *out = CastPackageJson{};
    std::string path, raw;
    const int frc = read_companion_json_file(gguf_path, &path, &raw, why);
    if (frc != RAD_OK) return frc > 0 ? RAD_OK : frc;
    try {
        const Json j = Json::parse_container(raw);
        if (j.is_discarded() || !j.is_object()) {
            *why = "control vector " + path + ": invalid JSON";
            return RAD_E_FORMAT;
        }
        if (const auto m = j.find("mode"); m != j.end()) {
            if (!m->is_string()) {
                *why = "control vector " + path + ": 'mode' must be a string ('project', 'add', or 'cast')";
                return RAD_E_INVAL;
            }
            const std::string mode_s = m->get<std::string>();
            if (!control_vector_mode_parse(mode_s, &out->mode)) {
                *why = "control vector " + path + ": mode '" + mode_s +
                       "'; only 'project', 'add', and 'cast' are implemented";
                return RAD_E_UNSUPPORTED;
            }
        }
        RAD_TRY(parse_layer_range(j, path, &out->first, &out->last, why));
        if (const auto s = j.find("scale"); s != j.end()) {
            if (!s->is_number()) {
                *why = "control vector " + path + ": 'scale' must be a finite number";
                return RAD_E_FORMAT;
            }
            const double sv = s->get<double>();
            if (!std::isfinite(sv)) {
                *why = "control vector " + path + ": 'scale' must be a finite number";
                return RAD_E_FORMAT;
            }
            out->scale = (float) sv;
        }

        if (const auto tgj = j.find("token_gates"); tgj != j.end()) {
            if (!tgj->is_object()) {
                *why = "control vector " + path + ": 'token_gates' must be a JSON object";
                return RAD_E_INVAL;
            }
            if (out->mode != CvecMode::Cast) {
                *why = "control vector " + path + ": 'token_gates' requires mode 'cast'";
                return RAD_E_INVAL;
            }
            out->has_token_gates = true;
            if (const auto glj = tgj->find("gate_layer"); glj != tgj->end() && !glj->is_null()) {
                if (!glj->is_number_integer()) {
                    *why = "control vector " + path + ": token_gates.gate_layer must be an integer";
                    return RAD_E_INVAL;
                }
                const int64_t gl = glj->get<int64_t>();
                if (gl < 1) {
                    *why = "control vector " + path + ": token_gates.gate_layer must be >= 1";
                    return RAD_E_INVAL;
                }
                out->has_tgate_gate_layer = true;
                out->tgate_gate_layer = gl;
            }
            if (tgj->contains("layer_range"))
                RAD_TRY(parse_layer_range(*tgj, path + " (token_gates)", &out->tgate_first,
                                          &out->tgate_last, why));
            if (const auto sc = tgj->find("scale"); sc != tgj->end()) {
                if (!sc->is_number()) {
                    *why = "control vector " + path + ": token_gates.scale must be a number";
                    return RAD_E_INVAL;
                }
                out->tgate_scale = (float) sc->get<double>();
            }
            if (const auto ta = tgj->find("think_after"); ta != tgj->end()) {
                if (!ta->is_number_integer()) {
                    *why = "control vector " + path + ": token_gates.think_after must be an integer";
                    return RAD_E_INVAL;
                }
                out->tgate_think_after = ta->get<int64_t>();
            }
            const auto gs = tgj->find("gates");
            if (gs == tgj->end() || !gs->is_array() || gs->empty()) {
                *why = "control vector " + path + ": token_gates.gates must be a non-empty array";
                return RAD_E_INVAL;
            }
            if ((int64_t) gs->size() > kMaxTokenGates) {
                *why = "control vector " + path + ": token_gates carries " +
                       std::to_string(gs->size()) + " gates; at most " +
                       std::to_string(kMaxTokenGates) + " are supported";
                return RAD_E_INVAL;
            }
            for (size_t gi = 0; gi < gs->size(); ++gi) {
                const auto& g = (*gs)[gi];
                if (!g.is_object()) {
                    *why = "control vector " + path + ": each token_gates.gates entry must be an object";
                    return RAD_E_INVAL;
                }
                TokenGateSpec spec{};
                spec.name = g.value("name", "gate_" + std::to_string(gi));
                if (const auto v = g.find("tau_lo"); v != g.end()) {
                    if (!v->is_number()) {
                        *why = "control vector " + path + ": gate '" + spec.name + "' tau_lo must be a number";
                        return RAD_E_INVAL;
                    }
                    spec.tau_lo = (float) v->get<double>();
                }
                if (const auto v = g.find("tau_hi"); v != g.end()) {
                    if (!v->is_number()) {
                        *why = "control vector " + path + ": gate '" + spec.name + "' tau_hi must be a number";
                        return RAD_E_INVAL;
                    }
                    spec.tau_hi = (float) v->get<double>();
                } else {
                    spec.tau_hi = spec.tau_lo;
                }
                if (const auto v = g.find("scale"); v != g.end()) {
                    if (!v->is_number()) {
                        *why = "control vector " + path + ": gate '" + spec.name + "' scale must be a number";
                        return RAD_E_INVAL;
                    }
                    spec.scale = (float) v->get<double>();
                }
                if (const auto v = g.find("sign"); v != g.end()) {
                    if (!v->is_number()) {
                        *why = "control vector " + path + ": gate '" + spec.name + "' sign must be a number";
                        return RAD_E_INVAL;
                    }
                    spec.sign = (float) v->get<double>();
                }
                if (const auto v = g.find("phase_mask"); v != g.end()) {
                    if (!v->is_number_integer()) {
                        *why = "control vector " + path + ": gate '" + spec.name + "' phase_mask must be an integer";
                        return RAD_E_INVAL;
                    }
                    spec.phase_mask = v->get<int32_t>();
                }
                if (const auto v = g.find("inject_mode"); v != g.end()) {
                    if (!v->is_string() || !parse_steer_mode_str(v->get<std::string>(), &spec.steer_mode)) {
                        *why = "control vector " + path + ": gate '" + spec.name +
                               "' inject_mode must be 'additive', 'norm_preserving', "
                               "'clamped_norm_preserving', or 'geodesic_cosine_clamp'";
                        return RAD_E_INVAL;
                    }
                }
                if (const auto v = g.find("target_proj"); v != g.end() && !v->is_null()) {
                    std::string twhy;
                    if (!parse_target_entry(*v, &spec.target_vals,
                                            "control vector " + path + ": gate '" + spec.name + "' target_proj",
                                            &twhy)) {
                        *why = twhy;
                        return RAD_E_INVAL;
                    }
                    spec.has_target_proj = true;
                }
                if (const auto v = g.find("target_cos"); v != g.end() && !v->is_null()) {
                    if (spec.has_target_proj) {
                        *why = "control vector " + path + ": gate '" + spec.name +
                               "' cannot set both target_proj and target_cos";
                        return RAD_E_INVAL;
                    }
                    std::string twhy;
                    if (!parse_target_entry(*v, &spec.target_vals,
                                            "control vector " + path + ": gate '" + spec.name + "' target_cos",
                                            &twhy)) {
                        *why = twhy;
                        return RAD_E_INVAL;
                    }
                    spec.has_target_cos = true;
                }
                if (spec.steer_mode == RAD_STEER_CLAMPED_NORM_PROJ) {
                    if (spec.has_target_cos) spec.steer_mode = RAD_STEER_CLAMPED_NORM_COS;
                    else if (!spec.has_target_proj) {
                        *why = "control vector " + path + ": gate '" + spec.name +
                               "' inject_mode 'clamped_norm_preserving' requires target_proj or target_cos";
                        return RAD_E_INVAL;
                    }
                } else if (spec.steer_mode == RAD_STEER_GEODESIC_COS) {
                    if (!spec.has_target_cos && !spec.has_target_proj) {
                        *why = "control vector " + path + ": gate '" + spec.name +
                               "' inject_mode 'geodesic_cosine_clamp' requires target_cos or target_proj";
                        return RAD_E_INVAL;
                    }
                }
                if (const auto v = g.find("gate_layer"); v != g.end() && !v->is_null()) {
                    if (!v->is_number_integer()) {
                        *why = "control vector " + path + ": gate '" + spec.name + "' gate_layer must be an integer";
                        return RAD_E_INVAL;
                    }
                    const int64_t gl = v->get<int64_t>();
                    if (gl < 1) {
                        *why = "control vector " + path + ": gate '" + spec.name + "' gate_layer must be >= 1";
                        return RAD_E_INVAL;
                    }
                    spec.has_gate_layer = true;
                    spec.gate_layer = gl;
                }
                if (g.contains("layer_range")) {
                    RAD_TRY(parse_layer_range(g, path + " (gate '" + spec.name + "')",
                                              &spec.first, &spec.last, why));
                    spec.has_layer_range = true;
                }
                if (const auto pj = g.find("pid"); pj != g.end()) {
                    if (!pj->is_object()) {
                        *why = "control vector " + path + ": gate '" + spec.name + "' pid must be an object";
                        return RAD_E_INVAL;
                    }
                    auto read_pidf = [&](const char* k, float dflt, float* dst) -> bool {
                        const auto it = pj->find(k);
                        if (it == pj->end()) { *dst = dflt; return true; }
                        if (!it->is_number()) {
                            *why = "control vector " + path + ": gate '" + spec.name + "' pid." + k +
                                   " must be a number";
                            return false;
                        }
                        const float fv = (float) it->get<double>();
                        if (!std::isfinite(fv)) {
                            *why = "control vector " + path + ": gate '" + spec.name + "' pid." + k +
                                   " must be finite";
                            return false;
                        }
                        *dst = fv;
                        return true;
                    };
                    if (!read_pidf("kp", 1.0f, &spec.pid.kp) ||
                        !read_pidf("ki", 0.0f, &spec.pid.ki) ||
                        !read_pidf("kd", 0.0f, &spec.pid.kd) ||
                        !read_pidf("gamma", 0.0f, &spec.pid.gamma) ||
                        !read_pidf("i_max", 0.0f, &spec.pid.i_max))
                        return RAD_E_INVAL;
                    if (spec.pid.kp < 0.0f || spec.pid.ki < 0.0f || spec.pid.kd < 0.0f ||
                        spec.pid.gamma < 0.0f || spec.pid.gamma > 1.0f || spec.pid.i_max < 0.0f) {
                        *why = "control vector " + path + ": gate '" + spec.name +
                               "' pid requires kp,ki,kd,i_max >= 0 and 0 <= gamma <= 1";
                        return RAD_E_INVAL;
                    }
                }
                out->tgate_specs.push_back(std::move(spec));
            }
        }

        if (out->mode == CvecMode::Cast) {
            const auto cj = j.find("cast");
            if (cj != j.end()) {
                if (!cj->is_object()) {
                    *why = "control vector " + path + ": 'cast' must be a JSON object";
                    return RAD_E_INVAL;
                }
                out->has_cast_obj      = true;
                out->cast_router_layer = cj->value("router_layer", (int64_t) 0);
                out->cast_n_routes     = cj->value("n_routes", (int64_t) 0);
                out->cast_n_experts    = cj->value("n_experts", (int64_t) 0);
                out->cast_think_after  = cj->value("think_after", (int64_t) 24);
                out->cast_min_margin   = (float) cj->value("min_margin", 0.0);
                if (!std::isfinite(out->cast_min_margin)) {
                    *why = "control vector " + path + ": cast.min_margin must be finite";
                    return RAD_E_INVAL;
                }
                out->cast_skip_answer_on_tools = cj->value("skip_answer_on_tools", false);
                if (const auto b = cj->find("router_bias"); b != cj->end() && b->is_array()) {
                    for (const auto& v : *b) out->cast_bias.push_back((float) v.get<double>());
                }
                if (const auto rm = cj->find("route_map"); rm != cj->end() && rm->is_array()) {
                    for (const auto& row : *rm) {
                        if (!row.is_array() || row.size() != 3) {
                            *why = "control vector " + path + ": each cast.route_map entry must be [think_early, think_late, output]";
                            return RAD_E_INVAL;
                        }
                        for (int q = 0; q < 3; ++q) out->cast_rmap.push_back(row[q].get<int32_t>());
                    }
                }
                if (const auto rn = cj->find("route_names"); rn != cj->end() && rn->is_array()) {
                    for (const auto& nm : *rn)
                        if (nm.is_string()) out->cast_route_names.push_back(nm.get<std::string>());
                }
                auto parse_think_exit_obj = [&](const Json& te, const std::string& pfx,
                                                CastThinkExitConfig* cfg) -> int {
                    if (!te.is_object()) {
                        *why = "control vector " + path + ": " + pfx + " must be a JSON object";
                        return RAD_E_INVAL;
                    }
                    if (const auto f = te.find("enabled"); f != te.end() && f->is_boolean())
                        cfg->enabled = f->get<bool>();
                    auto read_i = [&](const char* k1, const char* k2, int32_t* dst) {
                        auto f = te.find(k1);
                        if (f == te.end() && k2) f = te.find(k2);
                        if (f != te.end() && f->is_number_integer()) *dst = (int32_t) f->get<int64_t>();
                    };
                    auto read_f = [&](const char* k1, const char* k2, float* dst) {
                        auto f = te.find(k1);
                        if (f == te.end() && k2) f = te.find(k2);
                        if (f != te.end() && f->is_number()) *dst = (float) f->get<double>();
                    };
                    read_i("think_close_token", "think_close_token_id", &cfg->think_close_token);
                    read_i("min_think_tokens", nullptr, &cfg->min_think_tokens);
                    read_i("pid_gate_index", nullptr, &cfg->pid_gate_index);
                    read_f("pid_threshold", "pid_u_threshold", &cfg->pid_threshold);
                    read_f("pid_full", nullptr, &cfg->pid_full);
                    read_i("max_think_tokens", "soft_think_budget", &cfg->max_think_tokens);
                    read_i("reserve_output_tokens", nullptr, &cfg->reserve_output_tokens);
                    read_i("ramp_tokens", nullptr, &cfg->ramp_tokens);
                    read_f("bias_start", "base_boost", &cfg->bias_start);
                    read_f("bias_max", "max_boost", &cfg->bias_max);
                    cfg->sanitize();
                    return RAD_OK;
                };
                if (const auto te = cj->find("think_exit"); te != cj->end())
                    RAD_TRY(parse_think_exit_obj(*te, "cast.think_exit", &out->cast_think_exit));
                if (const auto tebe = cj->find("think_exit_by_effort"); tebe != cj->end() && tebe->is_object()) {
                    for (auto it = tebe->begin(); it != tebe->end(); ++it) {
                        const std::string ek = ascii_lower(it.key());
                        CastThinkExitConfig ec = out->cast_think_exit;
                        RAD_TRY(parse_think_exit_obj(it.value(), "cast.think_exit_by_effort." + ek, &ec));
                        out->cast_think_exit_by_effort[ek] = ec;
                    }
                }
                if (const auto orank = cj->find("ood_rank"); orank != cj->end()) {
                    if (!orank->is_number_integer() || orank->get<int64_t>() < 0) {
                        *why = "control vector " + path + ": cast.ood_rank must be a non-negative integer";
                        return RAD_E_INVAL;
                    }
                    out->cast_ood_rank = orank->get<int64_t>();
                }
                if (const auto omax = cj->find("ood_max_dist"); omax != cj->end() && !omax->is_null()) {
                    if (!omax->is_number()) {
                        *why = "control vector " + path + ": cast.ood_max_dist must be a number";
                        return RAD_E_INVAL;
                    }
                    const double dv = omax->get<double>();
                    if (!std::isfinite(dv) || dv < 0.0) {
                        *why = "control vector " + path + ": cast.ood_max_dist must be finite and >= 0";
                        return RAD_E_INVAL;
                    }
                    out->cast_ood_max_dist = (float) dv;
                }
                if (const auto owm = cj->find("ood_whiten_mode"); owm != cj->end() && !owm->is_null()) {
                    if (!owm->is_string()) {
                        *why = "control vector " + path + ": cast.ood_whiten_mode must be a string";
                        return RAD_E_INVAL;
                    }
                    const std::string ws = owm->get<std::string>();
                    out->has_ood_whiten_mode = true;
                    if (ws == "none") out->cast_ood_whiten_mode = 0;
                    else if (ws == "diag_inv_std") out->cast_ood_whiten_mode = 1;
                    else if (ws == "diag_mahalanobis") out->cast_ood_whiten_mode = 2;
                    else {
                        *why = "control vector " + path + ": cast.ood_whiten_mode '" + ws +
                               "' must be 'none', 'diag_inv_std', or 'diag_mahalanobis'";
                        return RAD_E_INVAL;
                    }
                }
                if (const auto eim = cj->find("expert_inject_mode"); eim != cj->end()) {
                    if (!eim->is_array()) {
                        *why = "control vector " + path + ": cast.expert_inject_mode must be an array";
                        return RAD_E_INVAL;
                    }
                    for (const auto& item : *eim) {
                        int32_t sm = RAD_STEER_ADDITIVE;
                        if (!item.is_string() || !parse_steer_mode_str(item.get<std::string>(), &sm)) {
                            *why = "control vector " + path +
                                   ": cast.expert_inject_mode entries must be 'additive', 'norm_preserving', "
                                   "'clamped_norm_preserving', or 'geodesic_cosine_clamp'";
                            return RAD_E_INVAL;
                        }
                        out->cast_expert_mode.push_back(sm);
                    }
                }
                const int64_t ne = out->cast_n_experts;
                const auto etp = cj->find("expert_target_proj");
                const auto etc = cj->find("expert_target_cos");
                if (etp != cj->end() && !etp->is_null()) {
                    if (!etp->is_array() || (ne > 0 && (int64_t) etp->size() != ne)) {
                        *why = "control vector " + path + ": cast.expert_target_proj must be an array of length n_experts";
                        return RAD_E_INVAL;
                    }
                    out->cast_expert_has_proj.assign(etp->size(), false);
                    out->cast_expert_targets.resize(etp->size());
                    for (size_t ei = 0; ei < etp->size(); ++ei) {
                        if ((*etp)[ei].is_null()) continue;
                        std::string twhy;
                        if (!parse_target_entry((*etp)[ei], &out->cast_expert_targets[ei],
                                                "control vector " + path + ": cast.expert_target_proj[" + std::to_string(ei) + "]",
                                                &twhy)) {
                            *why = twhy;
                            return RAD_E_INVAL;
                        }
                        out->cast_expert_has_proj[ei] = true;
                    }
                }
                if (etc != cj->end() && !etc->is_null()) {
                    if (!etc->is_array() || (ne > 0 && (int64_t) etc->size() != ne)) {
                        *why = "control vector " + path + ": cast.expert_target_cos must be an array of length n_experts";
                        return RAD_E_INVAL;
                    }
                    if (out->cast_expert_has_proj.size() < etc->size())
                        out->cast_expert_has_proj.resize(etc->size(), false);
                    out->cast_expert_has_cos.assign(etc->size(), false);
                    if (out->cast_expert_targets.size() < etc->size())
                        out->cast_expert_targets.resize(etc->size());
                    for (size_t ei = 0; ei < etc->size(); ++ei) {
                        if ((*etc)[ei].is_null()) continue;
                        if (out->cast_expert_has_proj[ei]) {
                            *why = "control vector " + path + ": expert " + std::to_string(ei) +
                                   " cannot set both expert_target_proj and expert_target_cos";
                            return RAD_E_INVAL;
                        }
                        std::string twhy;
                        if (!parse_target_entry((*etc)[ei], &out->cast_expert_targets[ei],
                                                "control vector " + path + ": cast.expert_target_cos[" + std::to_string(ei) + "]",
                                                &twhy)) {
                            *why = twhy;
                            return RAD_E_INVAL;
                        }
                        out->cast_expert_has_cos[ei] = true;
                    }
                }
            }
            if (!out->has_cast_obj && !out->has_token_gates) {
                *why = "control vector " + path + ": mode 'cast' requires a 'cast' or 'token_gates' object in JSON";
                return RAD_E_INVAL;
            }
            if (out->has_cast_obj && out->cast_n_routes == 0 && !out->has_token_gates) {
                *why = "control vector " + path + ": mode 'cast' with n_routes=0 requires 'token_gates'";
                return RAD_E_INVAL;
            }
        }
    } catch (const std::exception& e) {
        *why = "control vector " + path + ": not readable JSON (" + e.what() + ")";
        return RAD_E_INVAL;
    }
    return RAD_OK;
}

/* Return the second dimension of a [n_embd] (1D -> 1) or [n_embd, cols] (2D -> cols) F32 tensor,
 * or 0 on mismatch. */
int64_t f32_rows(const GgufTensor& t, int64_t n_embd) {
    if (gguf_to_rad_dtype(t.ggml_type) != RAD_F32) return 0;
    if (t.n_dims == 1 && t.ne[0] == n_embd) return 1;
    if (t.n_dims == 2 && t.ne[0] == n_embd && t.ne[1] >= 1) return t.ne[1];
    return 0;
}

int control_vector_load_cast(const GgufFile& f, const std::string& path, const std::string& arch,
                             int64_t n_embd, int64_t n_model_layers, ControlVector* out,
                             std::string* err) {
    const auto fail = [err](const std::string& why) {
        if (err) *err = why;
        return RAD_E_INVAL;
    };
    *out = ControlVector{};

    std::string a;
    if (!f.get_str("general.architecture", &a) || a != "controlvector")
        return fail("control vector " + path + ": general.architecture is '" + a +
                    "', not 'controlvector' -- this is not a control vector");

    std::string hint;
    if (f.get_str("controlvector.model_hint", &hint) && !hint.empty() && !arch.empty() &&
        hint != arch)
        return fail("control vector " + path + ": the vector is for architecture '" + hint +
                    "', this container is '" + arch + "' -- a direction from another model's "
                    "residual basis would move hidden states along a meaningless axis");

    /* Scan tensors: direction.<l> ([n_embd] or [n_embd, k]), router.*, tgate.mu, tgate.c,
     * tgate.dir.<l> ([n_embd, hc*K]), or per-gate tgate.dir.g<g>.<l> ([n_embd, hc]). */
    int64_t n_dir = 0, dir_first = -1, dir_last = -1, file_rank = 0;
    int64_t n_tgate_dir = 0, tgate_dir_first = -1, tgate_dir_last = -1, tgate_file_rank = 0;
    int pg_first[kMaxTokenGates], pg_last[kMaxTokenGates];
    for (int64_t g = 0; g < kMaxTokenGates; ++g) { pg_first[g] = -1; pg_last[g] = -1; }

    for (const GgufTensor& t : f.tensors()) {
        if (t.name == "router.mu" || t.name == "router.w" ||
            t.name == "router.ood_basis" || t.name == "router.ood_whiten" ||
            t.name == "router.ood_inv_std" || t.name == "tgate.mu" || t.name == "tgate.c")
            continue;
        if (t.name.rfind("tgate.dir.g", 0) == 0) {
            const std::string rest = t.name.substr(11);
            const size_t dot = rest.find('.');
            if (dot == std::string::npos)
                return fail("control vector " + path + ": tensor name '" + t.name +
                            "' must be tgate.dir.g<gate>.<layer>");
            int64_t gidx = -1, layer = 0;
            if (!parse_strict_i64(rest.substr(0, dot), &gidx) ||
                !parse_strict_i64(rest.substr(dot + 1), &layer)) {
                return fail("control vector " + path + ": tensor name '" + t.name +
                            "' has invalid gate or layer number");
            }
            if (gidx < 0 || gidx >= kMaxTokenGates)
                return fail("control vector " + path + ": " + t.name + " gate index out of range");
            if (layer < 1 || layer >= n_model_layers)
                return fail("control vector " + path + ": " + t.name +
                            " is outside this model's " + std::to_string(n_model_layers) + " layers");
            const int64_t rows = f32_rows(t, n_embd);
            if (rows != 1 && rows != 4)
                return fail("control vector " + path + ": " + t.name +
                            " must be F32 [n_embd, hc] (hc=1 or 4)");
            if (pg_first[gidx] < 0 || layer < pg_first[gidx]) pg_first[gidx] = (int) layer;
            if ((int) layer > pg_last[gidx])                  pg_last[gidx]  = (int) layer;
            ++n_tgate_dir;
            continue;
        }
        if (t.name.rfind("tgate.dir.", 0) == 0) {
            int64_t layer = 0;
            if (!parse_strict_i64(t.name.substr(10), &layer)) {
                return fail("control vector " + path + ": tensor name '" + t.name +
                            "' does not end in a layer number");
            }
            if (layer < 1 || layer >= n_model_layers)
                return fail("control vector " + path + ": " + t.name +
                            " is outside this model's " + std::to_string(n_model_layers) + " layers");
            const int64_t rows = f32_rows(t, n_embd);
            if (rows < 1)
                return fail("control vector " + path + ": " + t.name +
                            " must be F32 [n_embd, hc*n_gates]");
            if (tgate_file_rank == 0) tgate_file_rank = rows;
            else if (rows != tgate_file_rank)
                return fail("control vector " + path + ": " + t.name + " carries " +
                            std::to_string(rows) + " rows and another tgate.dir layer carries " +
                            std::to_string(tgate_file_rank));
            if (tgate_dir_first < 0 || layer < tgate_dir_first) tgate_dir_first = layer;
            if (layer > tgate_dir_last)                         tgate_dir_last  = layer;
            ++n_tgate_dir;
            continue;
        }
        if (t.name.rfind("direction.", 0) != 0)
            return fail("control vector " + path + ": tensor '" + t.name +
                        "' is not a direction.<layer> entry");
        int64_t layer = 0;
        if (!parse_strict_i64(t.name.substr(10), &layer)) {
            return fail("control vector " + path + ": tensor name '" + t.name +
                        "' does not end in a layer number");
        }
        if (layer < 1 || layer >= n_model_layers)
            return fail("control vector " + path + ": direction." + std::to_string(layer) +
                        " is outside this model's " + std::to_string(n_model_layers) + " layers");
        const int64_t k = dir_rows(t, n_embd);
        if (k < 1)
            return fail("control vector " + path + ": " + t.name +
                        " must be F32 or F16 [n_embd] or [n_embd, k]");
        if (k > kControlVectorMaxRank)
            return fail("control vector " + path + ": " + t.name + " carries " +
                        std::to_string(k) + " directions; at most " +
                        std::to_string(kControlVectorMaxRank) + " are supported");
        if (file_rank == 0) file_rank = k;
        else if (k != file_rank)
            return fail("control vector " + path + ": " + t.name + " carries " +
                        std::to_string(k) + " directions and another layer carries " +
                        std::to_string(file_rank) + "; every layer must carry the same count");
        if (dir_first < 0 || layer < dir_first) dir_first = layer;
        if (layer > dir_last)                   dir_last  = layer;
        ++n_dir;
    }

    CastPackageJson pj;
    std::string pj_why;
    if (const int prc = read_cast_package_json(path, &pj, &pj_why); prc != RAD_OK) return fail(pj_why);
    const int64_t mode = (int64_t) pj.mode;
    const bool want_cast_router = (mode == RAD_CVEC_MODE_CAST && pj.has_cast_obj && pj.cast_n_routes > 0);
    const bool want_tgate       = pj.has_token_gates;
    const bool want_base_dirs   = (mode != RAD_CVEC_MODE_CAST) || want_cast_router;
    const bool has_tgate_tensors =
        f.tensor("tgate.mu") != nullptr || f.tensor("tgate.c") != nullptr || n_tgate_dir > 0;
    if (!want_tgate && has_tgate_tensors)
        return fail("control vector " + path + ": tgate.* tensors require 'token_gates' in JSON");
    if (!want_cast_router && (f.tensor("router.mu") || f.tensor("router.w") ||
                              f.tensor("router.ood_basis") || f.tensor("router.ood_whiten") ||
                              f.tensor("router.ood_inv_std")))
        return fail("control vector " + path + ": router tensors require mode 'cast' with n_routes >= 1");
    if (want_base_dirs && n_dir == 0)
        return fail("control vector " + path + ": the file holds no directions");

    int64_t per_stream_kv = 0;
    const bool per_stream = f.get_i64("controlvector.per_stream", &per_stream_kv) && per_stream_kv;
    /* Non-CAST per-stream packages use hc=4; CAST validates file_rank == cast_hc * n_experts below. */
    if (want_base_dirs && per_stream && !want_cast_router && (file_rank % 4) != 0)
        return fail("control vector " + path + ": it is marked per_stream but carries " +
                    std::to_string(file_rank) + " rows per layer, which is not a multiple of 4 "
                    "hyper-connection streams");

    out->n_embd = n_embd;
    out->n_layers = n_model_layers;
    out->per_stream = per_stream ? 1 : 0;
    out->mode = (CvecMode) mode;
    out->path = path;
    out->scales.assign((size_t) out->n_layers, 0.0f);
    if (pj.has_cast_obj) {
        out->cast_think_exit           = pj.cast_think_exit;
        out->cast_think_exit_by_effort = pj.cast_think_exit_by_effort;
    }

    int64_t cast_hc = 0;
    if (want_base_dirs) {
        int first = pj.first, last = pj.last;
        float scale = pj.scale;
        if (last < 0) { first = (int) dir_first; last = (int) dir_last; }
        if (first < 1 || last < first)
            return fail("control vector " + path + ": the layer range " + std::to_string(first) + ":" +
                        std::to_string(last) + " is empty");
        if (last >= n_model_layers)
            return fail("control vector " + path + ": the layer range " + std::to_string(first) + ":" +
                        std::to_string(last) + " runs past this model's " +
                        std::to_string(n_model_layers) + " layers");
        if (mode == RAD_CVEC_MODE_ADD || mode == RAD_CVEC_MODE_CAST) {
            if (scale == 0.0f || !std::isfinite(scale))
                return fail("control vector " + path + ": its scale is not a finite non-zero number");
        } else {
            if (!(scale > 0.0f) || !std::isfinite(scale))
                return fail("control vector " + path + ": its scale is not a positive number");
        }

        out->n_dirs = n_dir;
        out->rank = file_rank;
        out->first = first;
        out->last = last;
        out->user_scale = scale;
        out->dir.assign((size_t) (out->n_layers * file_rank * n_embd), 0.0f);

        if (want_cast_router) {
            if (!per_stream)
                return fail("control vector " + path + ": cast mode requires controlvector.per_stream=1");
            const int64_t n_routes  = pj.cast_n_routes;
            const int64_t n_experts = pj.cast_n_experts;
            const int64_t rlayer    = pj.cast_router_layer;
            if (n_routes < 1 || n_routes > 16 || n_experts < 1 || n_experts > 16)
                return fail("control vector " + path + ": cast n_routes and n_experts must be in 1..16");
            if (rlayer < 1 || rlayer >= n_model_layers)
                return fail("control vector " + path + ": cast router_layer out of range");
            if ((int64_t) pj.cast_bias.size() != n_routes || (int64_t) pj.cast_rmap.size() != n_routes * 3)
                return fail("control vector " + path + ": cast router_bias / route_map size mismatch");
            for (int32_t ex : pj.cast_rmap)
                if (ex < -1 || ex >= n_experts)
                    return fail("control vector " + path + ": cast route_map expert index out of range");

            const GgufTensor* t_mu = f.tensor("router.mu");
            const GgufTensor* t_w  = f.tensor("router.w");
            if (!t_mu || !t_w)
                return fail("control vector " + path + ": cast mode requires 'router.mu' and 'router.w' tensors");
            cast_hc = f32_rows(*t_mu, n_embd);
            if (cast_hc != 1 && cast_hc != 4)
                return fail("control vector " + path + ": router.mu must be F32 [n_embd, hc] (hc=1 or 4)");
            out->hc_streams = cast_hc;
            if (file_rank != cast_hc * n_experts)
                return fail("control vector " + path + ": cast rank must equal hc * n_experts");
            if (f32_rows(*t_w, n_embd) != cast_hc * n_routes)
                return fail("control vector " + path + ": router.w must be F32 [n_embd, hc*n_routes]");
            const float* mu_p = (const float*) f.tensor_data(*t_mu);
            const float* w_p  = (const float*) f.tensor_data(*t_w);
            if (!mu_p || !w_p)
                return fail("control vector " + path + ": router tensors lie outside the file");

            const int64_t hn = cast_hc * n_embd;
            out->cast_router.resize((size_t) ((1 + n_routes) * hn + n_routes));
            for (int64_t i = 0; i < hn; ++i) {
                if (!std::isfinite(mu_p[i])) return fail("control vector " + path + ": non-finite router.mu");
                out->cast_router[(size_t) i] = mu_p[i];
            }
            for (int64_t i = 0; i < n_routes * hn; ++i) {
                if (!std::isfinite(w_p[i])) return fail("control vector " + path + ": non-finite router.w");
                out->cast_router[(size_t) (hn + i)] = w_p[i];
            }
            for (int64_t r = 0; r < n_routes; ++r) {
                if (!std::isfinite(pj.cast_bias[(size_t) r]))
                    return fail("control vector " + path + ": non-finite router_bias");
                out->cast_router[(size_t) ((1 + n_routes) * hn + r)] = pj.cast_bias[(size_t) r];
            }
            out->cast_rmap         = pj.cast_rmap;
            out->cast_router_layer = rlayer;
            out->cast_n_routes     = n_routes;
            out->cast_n_experts    = n_experts;
            out->cast_think_after  = pj.cast_think_after;
            out->cast_min_margin   = pj.cast_min_margin;
            out->cast_skip_answer_on_tools = pj.cast_skip_answer_on_tools;
            out->cast_route_names  = pj.cast_route_names;

            if (!pj.cast_expert_mode.empty()) {
                if ((int64_t) pj.cast_expert_mode.size() != n_experts)
                    return fail("control vector " + path + ": cast.expert_inject_mode length must equal n_experts");
                bool any_non_add = false;
                std::vector<int32_t> emodes((size_t) n_experts, RAD_STEER_ADDITIVE);
                for (int64_t e = 0; e < n_experts; ++e) {
                    int32_t sm = pj.cast_expert_mode[(size_t) e];
                    const bool has_cos  = (size_t) e < pj.cast_expert_has_cos.size() && pj.cast_expert_has_cos[(size_t) e];
                    const bool has_proj = (size_t) e < pj.cast_expert_has_proj.size() && pj.cast_expert_has_proj[(size_t) e];
                    if (sm == RAD_STEER_CLAMPED_NORM_PROJ) {
                        if (has_cos) sm = RAD_STEER_CLAMPED_NORM_COS;
                        else if (!has_proj)
                            return fail("control vector " + path + ": expert " + std::to_string(e) +
                                        " clamped_norm_preserving requires expert_target_proj or expert_target_cos");
                    } else if (sm == RAD_STEER_GEODESIC_COS) {
                        if (!has_cos && !has_proj)
                            return fail("control vector " + path + ": expert " + std::to_string(e) +
                                        " geodesic_cosine_clamp requires expert_target_cos or expert_target_proj");
                    }
                    emodes[(size_t) e] = sm;
                    if (sm != RAD_STEER_ADDITIVE) any_non_add = true;
                }
                if (any_non_add) {
                    out->cast_expert_mode = std::move(emodes);
                    out->cast_expert_target.assign((size_t) (n_model_layers * n_experts * 4), 0.0f);
                    for (int64_t l = 1; l < n_model_layers; ++l) {
                        const bool layer_active = (l >= first && l <= last);
                        for (int64_t e = 0; e < n_experts; ++e) {
                            const int32_t sm = out->cast_expert_mode[(size_t) e];
                            const float mode_f = (sm == RAD_STEER_ADDITIVE)        ? 0.0f
                                               : (sm == RAD_STEER_NORM_PRESERVING) ? 1.0f
                                               : (sm == RAD_STEER_GEODESIC_COS)    ? 3.0f
                                                                                   : 2.0f;
                            const bool has_cos = (size_t) e < pj.cast_expert_has_cos.size() &&
                                                 pj.cast_expert_has_cos[(size_t) e];
                            float tgt = 0.0f;
                            if (layer_active &&
                                (sm == RAD_STEER_CLAMPED_NORM_PROJ || sm == RAD_STEER_CLAMPED_NORM_COS ||
                                 sm == RAD_STEER_GEODESIC_COS)) {
                                bool ok = true;
                                std::string twhy;
                                tgt = resolve_layer_target(pj.cast_expert_targets[(size_t) e],
                                                           l, first, last, n_model_layers,
                                                           "control vector " + path + ": expert " + std::to_string(e) + " target",
                                                           &twhy, &ok);
                                if (!ok) return fail(twhy);
                            }
                            const size_t base_idx = (size_t) ((l * n_experts + e) * 4);
                            out->cast_expert_target[base_idx + 0] = mode_f;
                            out->cast_expert_target[base_idx + 1] = tgt;
                            out->cast_expert_target[base_idx + 2] =
                                (sm == RAD_STEER_CLAMPED_NORM_COS || (sm == RAD_STEER_GEODESIC_COS && has_cos))
                                    ? 1.0f : 0.0f;
                            out->cast_expert_target[base_idx + 3] = layer_active ? 1.0f : 0.0f;
                        }
                    }
                }
            }

            const GgufTensor* t_ood = f.tensor("router.ood_basis");
            const GgufTensor* t_wh  = f.tensor("router.ood_whiten");
            const GgufTensor* t_is  = f.tensor("router.ood_inv_std");
            if (t_wh && t_is)
                return fail("control vector " + path + ": specify only one of router.ood_whiten or router.ood_inv_std");
            const GgufTensor* t_inv = t_wh ? t_wh : t_is;
            if (t_ood) {
                const int64_t ood_rows = f32_rows(*t_ood, n_embd);
                if (ood_rows < cast_hc || (ood_rows % cast_hc) != 0)
                    return fail("control vector " + path + ": router.ood_basis must be F32 [n_embd, hc*R]");
                const int64_t r_file = ood_rows / cast_hc;
                if (pj.cast_ood_rank > 0 && pj.cast_ood_rank != r_file)
                    return fail("control vector " + path + ": cast.ood_rank (" +
                                std::to_string(pj.cast_ood_rank) + ") does not match router.ood_basis rank (" +
                                std::to_string(r_file) + ")");
                const float* op = (const float*) f.tensor_data(*t_ood);
                if (!op) return fail("control vector " + path + ": router.ood_basis lies outside the file");
                out->cast_ood_rank = r_file;
                out->cast_ood_basis.resize((size_t) (r_file * hn));
                for (int64_t i = 0; i < r_file * hn; ++i) {
                    if (!std::isfinite(op[i]))
                        return fail("control vector " + path + ": non-finite router.ood_basis");
                    out->cast_ood_basis[(size_t) i] = op[i];
                }
            } else if (pj.cast_ood_rank > 0) {
                return fail("control vector " + path + ": cast.ood_rank > 0 requires 'router.ood_basis' tensor");
            }
            if (t_inv) {
                const bool ok_2d = (t_inv->n_dims == 2 && t_inv->ne[0] == n_embd && t_inv->ne[1] == cast_hc);
                const bool ok_1d = (t_inv->n_dims == 1 && t_inv->ne[0] == hn);
                if ((!ok_2d && !ok_1d) || gguf_to_rad_dtype(t_inv->ggml_type) != RAD_F32)
                    return fail("control vector " + path + ": " + t_inv->name +
                                " must be F32 [n_embd, hc] or [hc*n_embd]");
                const float* wp = (const float*) f.tensor_data(*t_inv);
                if (!wp) return fail("control vector " + path + ": " + t_inv->name + " lies outside the file");
                out->cast_ood_whiten.resize((size_t) hn);
                for (int64_t i = 0; i < hn; ++i) {
                    if (!std::isfinite(wp[i]) || !(wp[i] > 0.0f))
                        return fail("control vector " + path + ": " + t_inv->name + " must be finite and > 0");
                    out->cast_ood_whiten[(size_t) i] = wp[i];
                }
            }
            out->cast_ood_whiten_mode = pj.has_ood_whiten_mode
                                            ? pj.cast_ood_whiten_mode
                                            : (!out->cast_ood_whiten.empty() ? 1 : 0);
            if (out->cast_ood_whiten_mode > 0 && out->cast_ood_whiten.empty())
                return fail("control vector " + path + ": cast.ood_whiten_mode requires router.ood_whiten / router.ood_inv_std");
            out->cast_ood_max_dist = pj.cast_ood_max_dist;
            if (out->cast_ood_max_dist > 0.0f && out->cast_ood_basis.empty() && out->cast_ood_whiten.empty())
                return fail("control vector " + path + ": cast.ood_max_dist > 0 requires router.ood_basis or router.ood_whiten");
        }

        std::vector<uint8_t> has_dir((size_t) out->n_layers, 0);
        double worst = 0.0, worst_dot = 0.0;
        for (int64_t l = 1; l < n_model_layers; ++l) {
            const GgufTensor* t = f.tensor("direction." + std::to_string(l));
            if (!t) continue;
            std::vector<float> drow;
            if (!decode_dir(f, *t, (size_t) file_rank * (size_t) n_embd, &drow))
                return fail("control vector " + path + ": " + t->name + " lies outside the file");
            const float* d = drow.data();
            has_dir[(size_t) l] = 1;

            if (mode == RAD_CVEC_MODE_ADD || mode == RAD_CVEC_MODE_CAST) {
                for (int64_t k = 0; k < file_rank; ++k) {
                    const float* src = d + (size_t) k * (size_t) n_embd;
                    float* dst = &out->dir[(size_t) ((l * file_rank + k) * n_embd)];
                    for (int64_t i = 0; i < n_embd; ++i) {
                        if (!std::isfinite(src[i]))
                            return fail("control vector " + path + ": " + t->name + " direction " +
                                        std::to_string(k) + " has a non-finite element");
                        dst[i] = src[i];
                    }
                }
                out->scales[(size_t) l] = (l >= first && l <= last) ? scale : 0.0f;
                continue;
            }

            double first_norm = 1.0;
            for (int64_t k = 0; k < file_rank; ++k) {
                const float* src = d + (size_t) k * (size_t) n_embd;
                double nn = 0.0;
                for (int64_t i = 0; i < n_embd; ++i) nn += (double) src[i] * (double) src[i];
                const double norm = std::sqrt(nn);
                if (!(norm > 0.0) || !std::isfinite(norm))
                    return fail("control vector " + path + ": " + t->name + " direction " +
                                std::to_string(k) + " has no direction");
                if (k == 0) first_norm = norm;

                float* dst = &out->dir[(size_t) ((l * file_rank + k) * n_embd)];
                const float inv = (float) (1.0 / norm);
                bool finite = std::isfinite(inv) && std::isfinite((float) norm);
                for (int64_t i = 0; i < n_embd; ++i) {
                    dst[i] = src[i] * inv;
                    finite = finite && std::isfinite(dst[i]);
                }
                if (!finite)
                    return fail("control vector " + path + ": " + t->name + " direction " +
                                std::to_string(k) + " has a length f32 cannot normalise");
                if (l >= first && l <= last) worst = std::max(worst, std::fabs(norm - 1.0));
                const int64_t step = per_stream ? 4 : 1;
                for (int64_t j = k - step; j >= 0; j -= step) {
                    const float* b = &out->dir[(size_t) ((l * file_rank + j) * n_embd)];
                    double dot = 0.0;
                    for (int64_t i = 0; i < n_embd; ++i) dot += (double) dst[i] * (double) b[i];
                    if (l >= first && l <= last) worst_dot = std::max(worst_dot, std::fabs(dot));
                }
            }
            if (l >= first && l <= last) {
                const float sc = file_rank == 1 ? (float) (first_norm * scale) : scale;
                if (!std::isfinite(sc))
                    return fail("control vector " + path + ": layer " + std::to_string(l) +
                                " scale overflows f32");
                out->scales[(size_t) l] = sc;
            } else {
                out->scales[(size_t) l] = 0.0f;
            }
        }
        for (int64_t l = first; l <= last; ++l)
            if (!has_dir[(size_t) l] || out->scales[(size_t) l] == 0.0f)
                return fail("control vector " + path + ": the range " + std::to_string(first) + ":" +
                            std::to_string(last) + " includes layer " + std::to_string(l) +
                            ", which has no direction in the file");

        if (mode == RAD_CVEC_MODE_PROJECT && worst > 1e-2)
            RAD_WARN("control vector: %s: directions are not unit-normalised (worst |norm - 1| = %.4f); "
                     "each is divided by its own norm", path.c_str(), worst);
        if (mode == RAD_CVEC_MODE_PROJECT && worst_dot > 1e-2)
            RAD_WARN("control vector: %s: layer rows are not orthogonal (worst |v_i.v_j| = %.4f)",
                     path.c_str(), worst_dot);
    }

    if (want_tgate) {
        if (!per_stream)
            return fail("control vector " + path + ": token_gates requires controlvector.per_stream=1");
        const int64_t n_gates = (int64_t) pj.tgate_specs.size();
        if (n_gates < 1 || n_gates > kMaxTokenGates)
            return fail("control vector " + path + ": token_gates count must be in 1.." +
                        std::to_string(kMaxTokenGates));
        if (!std::isfinite(pj.tgate_scale) || pj.tgate_scale == 0.0f)
            return fail("control vector " + path + ": token_gates.scale must be finite and non-zero");

        std::vector<int32_t> g_layers((size_t) n_gates, 0);
        std::vector<int32_t> g_first((size_t) n_gates, 0);
        std::vector<int32_t> g_last((size_t) n_gates, 0);
        int64_t min_gate_layer = n_model_layers;
        int     tg_first       = (int) n_model_layers;
        int     tg_last        = -1;

        for (int64_t g = 0; g < n_gates; ++g) {
            const TokenGateSpec& sp = pj.tgate_specs[(size_t) g];
            const int64_t gl = sp.has_gate_layer ? sp.gate_layer : pj.tgate_gate_layer;
            if (gl < 1 || gl >= n_model_layers)
                return fail("control vector " + path + ": token_gates.gate_layer out of range");
            int gf = sp.has_layer_range ? sp.first
                   : (pj.tgate_last >= 0 ? pj.tgate_first
                   : (pg_last[g] >= 0 ? pg_first[g] : (int) tgate_dir_first));
            int gla = sp.has_layer_range ? sp.last
                    : (pj.tgate_last >= 0 ? pj.tgate_last
                    : (pg_last[g] >= 0 ? pg_last[g] : (int) tgate_dir_last));
            if (gf < 1 || gla < gf)
                return fail("control vector " + path + ": token_gates.layer_range " +
                            std::to_string(gf) + ":" + std::to_string(gla) + " is empty");
            if (gf < gl)
                return fail("control vector " + path + ": token_gates.layer_range starts at layer " +
                            std::to_string(gf) + " before gate_layer " + std::to_string(gl));
            if (gla >= n_model_layers)
                return fail("control vector " + path + ": token_gates.layer_range runs past this model's " +
                            std::to_string(n_model_layers) + " layers");
            g_layers[(size_t) g] = (int32_t) gl;
            g_first[(size_t) g]  = (int32_t) gf;
            g_last[(size_t) g]   = (int32_t) gla;
            min_gate_layer = std::min(min_gate_layer, gl);
            tg_first       = std::min(tg_first, gf);
            tg_last        = std::max(tg_last, gla);
        }

        const GgufTensor* t_mu = f.tensor("tgate.mu");
        const GgufTensor* t_c  = f.tensor("tgate.c");
        if (!t_mu || !t_c)
            return fail("control vector " + path + ": token_gates requires 'tgate.mu' and 'tgate.c' tensors");
        const int64_t mu_rows = f32_rows(*t_mu, n_embd);
        if (mu_rows < n_gates || (mu_rows % n_gates) != 0)
            return fail("control vector " + path + ": tgate.mu must be F32 [n_embd, hc*n_gates]");
        const int64_t tgate_hc = mu_rows / n_gates;
        if (tgate_hc != 1 && tgate_hc != 4)
            return fail("control vector " + path + ": tgate.mu stream count must be 1 or 4");
        if (want_cast_router && tgate_hc != cast_hc)
            return fail("control vector " + path + ": router stream count (" + std::to_string(cast_hc) +
                        ") does not match token_gates stream count (" + std::to_string(tgate_hc) + ")");
        out->hc_streams = tgate_hc;
        if (f32_rows(*t_c, n_embd) != tgate_hc * n_gates)
            return fail("control vector " + path + ": tgate.c must be F32 [n_embd, hc*n_gates]");
        const float* mu_p = (const float*) f.tensor_data(*t_mu);
        const float* c_p  = (const float*) f.tensor_data(*t_c);
        if (!mu_p || !c_p)
            return fail("control vector " + path + ": tgate.mu / tgate.c lie outside the file");

        const int64_t hn = tgate_hc * n_embd;
        out->tgate_tbl.resize((size_t) (2 * n_gates * hn));
        double worst_c_norm = 0.0;
        for (int64_t g = 0; g < n_gates; ++g) {
            const float* src_mu = mu_p + (size_t) (g * hn);
            const float* src_c  = c_p  + (size_t) (g * hn);
            float* dst_mu = out->tgate_tbl.data() + (size_t) (g * hn);
            float* dst_c  = out->tgate_tbl.data() + (size_t) ((n_gates + g) * hn);
            double cn = 0.0;
            for (int64_t i = 0; i < hn; ++i) {
                if (!std::isfinite(src_mu[i]))
                    return fail("control vector " + path + ": non-finite tgate.mu");
                if (!std::isfinite(src_c[i]))
                    return fail("control vector " + path + ": non-finite tgate.c");
                dst_mu[i] = src_mu[i];
                cn += (double) src_c[i] * (double) src_c[i];
            }
            const double norm = std::sqrt(cn);
            if (!(norm > 0.0) || !std::isfinite(norm))
                return fail("control vector " + path + ": tgate.c gate " + std::to_string(g) +
                            " has zero norm");
            const double diff = std::fabs(norm - 1.0);
            worst_c_norm = std::max(worst_c_norm, diff);
            if (diff > 1e-6) {
                const float inv = (float) (1.0 / norm);
                bool finite = std::isfinite(inv);
                for (int64_t i = 0; i < hn; ++i) {
                    dst_c[i] = src_c[i] * inv;
                    finite = finite && std::isfinite(dst_c[i]);
                }
                if (!finite)
                    return fail("control vector " + path + ": tgate.c gate " + std::to_string(g) +
                                " has a length f32 cannot normalise");
            } else {
                std::memcpy(dst_c, src_c, (size_t) hn * sizeof(float));
            }
        }
        if (worst_c_norm > 1e-2)
            RAD_WARN("control vector: %s: tgate.c condition vectors are not unit-normalised "
                     "(worst |norm - 1| = %.4f); normalised on load",
                     path.c_str(), worst_c_norm);

        out->tgate_cfg.resize((size_t) (n_gates * 5));
        out->tgate_names.clear();
        bool any_pid = false;
        bool any_non_add = false;
        for (int64_t g = 0; g < n_gates; ++g) {
            const TokenGateSpec& sp = pj.tgate_specs[(size_t) g];
            if (!std::isfinite(sp.tau_lo) || !std::isfinite(sp.tau_hi) ||
                !std::isfinite(sp.scale) || !std::isfinite(sp.sign))
                return fail("control vector " + path + ": gate '" + sp.name + "' has non-finite parameter");
            if (sp.tau_hi < sp.tau_lo)
                return fail("control vector " + path + ": gate '" + sp.name + "' has tau_hi < tau_lo");
            if (sp.phase_mask < 0 || sp.phase_mask > 7)
                return fail("control vector " + path + ": gate '" + sp.name +
                            "' phase_mask must be in 0..7");
            out->tgate_cfg[(size_t) (g * 5 + 0)] = sp.tau_lo;
            out->tgate_cfg[(size_t) (g * 5 + 1)] = sp.tau_hi;
            out->tgate_cfg[(size_t) (g * 5 + 2)] = sp.scale;
            out->tgate_cfg[(size_t) (g * 5 + 3)] = sp.sign;
            out->tgate_cfg[(size_t) (g * 5 + 4)] = (float) sp.phase_mask;
            out->tgate_names.push_back(sp.name);
            if (sp.pid.kp != 1.0f || sp.pid.ki != 0.0f || sp.pid.kd != 0.0f ||
                sp.pid.gamma != 0.0f || sp.pid.i_max != 0.0f)
                any_pid = true;
            if (sp.steer_mode != RAD_STEER_ADDITIVE)
                any_non_add = true;
        }

        if (any_pid) {
            out->tgate_has_pid = 1;
            out->tgate_pid_cfg.resize((size_t) (n_gates * 5));
            for (int64_t g = 0; g < n_gates; ++g) {
                const PidSpec& p = pj.tgate_specs[(size_t) g].pid;
                out->tgate_pid_cfg[(size_t) (g * 5 + 0)] = p.kp;
                out->tgate_pid_cfg[(size_t) (g * 5 + 1)] = p.ki;
                out->tgate_pid_cfg[(size_t) (g * 5 + 2)] = p.kd;
                out->tgate_pid_cfg[(size_t) (g * 5 + 3)] = p.gamma;
                out->tgate_pid_cfg[(size_t) (g * 5 + 4)] = p.i_max;
            }
        }

        if (any_non_add) {
            out->tgate_steer_mode.resize((size_t) n_gates);
            out->tgate_target.assign((size_t) (n_model_layers * n_gates * 4), 0.0f);
            for (int64_t g = 0; g < n_gates; ++g)
                out->tgate_steer_mode[(size_t) g] = pj.tgate_specs[(size_t) g].steer_mode;
            for (int64_t l = 1; l < n_model_layers; ++l) {
                for (int64_t g = 0; g < n_gates; ++g) {
                    const TokenGateSpec& sp = pj.tgate_specs[(size_t) g];
                    const int32_t sm = sp.steer_mode;
                    const float mode_f = (sm == RAD_STEER_ADDITIVE)        ? 0.0f
                                       : (sm == RAD_STEER_NORM_PRESERVING) ? 1.0f
                                       : (sm == RAD_STEER_GEODESIC_COS)    ? 3.0f
                                                                           : 2.0f;
                    const float active = (l >= g_first[(size_t) g] && l <= g_last[(size_t) g]) ? 1.0f : 0.0f;
                    float tgt = 0.0f;
                    if (active > 0.0f &&
                        (sm == RAD_STEER_CLAMPED_NORM_PROJ || sm == RAD_STEER_CLAMPED_NORM_COS ||
                         sm == RAD_STEER_GEODESIC_COS)) {
                        bool ok = true;
                        std::string twhy;
                        tgt = resolve_layer_target(sp.target_vals, l,
                                                   g_first[(size_t) g], g_last[(size_t) g],
                                                   n_model_layers,
                                                   "control vector " + path + ": gate '" + sp.name + "' target",
                                                   &twhy, &ok);
                        if (!ok) return fail(twhy);
                    }
                    const size_t base_idx = (size_t) ((l * n_gates + g) * 4);
                    out->tgate_target[base_idx + 0] = active;
                    out->tgate_target[base_idx + 1] = mode_f;
                    out->tgate_target[base_idx + 2] = tgt;
                    out->tgate_target[base_idx + 3] =
                        (sm == RAD_STEER_CLAMPED_NORM_COS || (sm == RAD_STEER_GEODESIC_COS && sp.has_target_cos))
                            ? 1.0f : 0.0f;
                }
            }
        }

        const int64_t tg_layers = (int64_t) (tg_last - tg_first + 1);
        const int64_t layer_elems = n_gates * hn;
        out->tgate_dir.assign((size_t) (tg_layers * layer_elems), 0.0f);
        for (int64_t l = tg_first; l <= tg_last; ++l) {
            const GgufTensor* td = f.tensor("tgate.dir." + std::to_string(l));
            const float* combined_src = nullptr;
            if (td) {
                if (f32_rows(*td, n_embd) != tgate_hc * n_gates)
                    return fail("control vector " + path + ": " + td->name +
                                " must be F32 [n_embd, hc*n_gates]");
                combined_src = (const float*) f.tensor_data(*td);
                if (!combined_src)
                    return fail("control vector " + path + ": " + td->name + " lies outside the file");
            }
            for (int64_t g = 0; g < n_gates; ++g) {
                if (l < g_first[(size_t) g] || l > g_last[(size_t) g]) continue;
                const GgufTensor* pg = f.tensor("tgate.dir.g" + std::to_string(g) + "." + std::to_string(l));
                const float* src = nullptr;
                std::string tname;
                if (pg) {
                    if (f32_rows(*pg, n_embd) != tgate_hc)
                        return fail("control vector " + path + ": " + pg->name +
                                    " must be F32 [n_embd, hc]");
                    src = (const float*) f.tensor_data(*pg);
                    tname = pg->name;
                    if (!src)
                        return fail("control vector " + path + ": " + tname + " lies outside the file");
                } else if (combined_src) {
                    src = combined_src + (size_t) (g * hn);
                    tname = td->name;
                } else {
                    return fail("control vector " + path + ": token_gates.layer_range includes layer " +
                                std::to_string(l) + ", which has no tgate.dir." + std::to_string(l));
                }
                float* dst = out->tgate_dir.data() + (size_t) ((l - tg_first) * layer_elems + g * hn);
                for (int64_t i = 0; i < hn; ++i) {
                    if (!std::isfinite(src[i]))
                        return fail("control vector " + path + ": " + tname + " has a non-finite element");
                    dst[i] = src[i];
                }
            }
        }

        out->tgate_gate_layer  = min_gate_layer;
        out->tgate_first       = tg_first;
        out->tgate_last        = tg_last;
        out->tgate_n_gates     = n_gates;
        out->tgate_scale       = pj.tgate_scale;
        out->tgate_gate_layers = std::move(g_layers);
        out->tgate_gate_first  = std::move(g_first);
        out->tgate_gate_last   = std::move(g_last);

        if (!want_cast_router) {
            out->n_dirs           = 0;
            out->rank             = 0;
            out->first            = tg_first;
            out->last             = tg_last;
            out->user_scale       = pj.tgate_scale;
            out->cast_think_after = (pj.tgate_think_after >= 0) ? pj.tgate_think_after
                                  : (pj.has_cast_obj ? pj.cast_think_after : 24);
        }
    }
    return RAD_OK;
}

bool gguf_or_json_needs_cast_loader(const GgufFile& f, const std::string& path) {
    int64_t ps = 0;
    if (f.get_i64("controlvector.per_stream", &ps) && ps != 0) return true;
    for (const GgufTensor& t : f.tensors()) {
        if (t.name.rfind("router.", 0) == 0 || t.name.rfind("tgate.", 0) == 0) return true;
        if (t.name.rfind("direction.", 0) == 0 && t.n_dims == 2 && t.ne[1] > 1) return true;
    }
    std::string jpath, raw, why;
    if (read_companion_json_file(path, &jpath, &raw, &why) != RAD_OK) return false;
    bool over = false, deep = false;
    const Json j = Json::parse_container(raw, &over, &deep);
    if (over || deep || j.is_discarded() || !j.is_object()) return false;
    if (j.contains("cast") || j.contains("token_gates")) return true;
    if (const auto m = j.find("mode"); m != j.end() && m->is_string() && m->get<std::string>() == "cast")
        return true;
    return false;
}

}  /* namespace */

int control_vector_load(const std::string& path, const std::string& arch, int64_t n_embd,
                        int64_t n_model_layers, ControlVector* out, std::string* err,
                        const CvecTune& tune, const char* glp, const char* model) {
    if (!out) return RAD_E_INVAL;
    *out = ControlVector{};
    GgufFile f;
    if (f.open(path.c_str()) != RAD_OK) {
        if (err) *err = "control vector " + path + ": cannot read it as a GGUF container";
        return RAD_E_INVAL;
    }
    if (!glp && gguf_or_json_needs_cast_loader(f, path)) {
        if (!tune.empty()) {
            if (err) *err = "control vector " + path +
                            ": tune overrides are not supported for CAST, per-stream, or multi-rank packages";
            return RAD_E_UNSUPPORTED;
        }
        return control_vector_load_cast(f, path, arch, n_embd, n_model_layers, out, err);
    }
    PackageJson pj;
    std::string why;
    if (read_package_json(path, &pj, &why) == RAD_OK) why.clear();
    return read_vector(f, path, pj, why, false, arch, n_embd, n_model_layers, tune, out, err,
                       glp, model);
}

namespace {

std::string strength_rule(CvecMode mode = CvecMode::Project) {
    const std::string cap = std::to_string((int) kCvecMaxStrength);
    return mode == CvecMode::Add
        ? "an uploaded additive strength must be nonzero and between -" + cap + " and " + cap
        : "an uploaded strength must be above 0 and at most " + cap;
}

int load_buffer(std::vector<uint8_t> bytes, const std::string& label, const PackageJson& pj,
                const std::string& arch, int64_t n_embd, int64_t n_model_layers,
                const CvecTune& tune, ControlVector* out, std::string* err) {
    if ((int64_t) bytes.size() > kCvecUploadMaxBytes) {
        if (err) *err = "control vector " + label + ": larger than " +
                        std::to_string(kCvecUploadMaxBytes >> 20) + " MiB";
        return RAD_E_INVAL;
    }
    GgufFile f;
    if (f.open_memory(std::move(bytes), label) != RAD_OK) {
        if (err) *err = "control vector " + label + ": cannot read it as a GGUF container";
        return RAD_E_INVAL;
    }
    RAD_TRY(read_vector(f, label, pj, std::string(), true, arch, n_embd, n_model_layers, tune, out,
                        err));
    if (!(std::fabs(out->user_scale) <= kCvecMaxStrength)) {
        if (err) *err = "control vector " + label + ": " + strength_rule(out->mode);
        return RAD_E_INVAL;
    }
    return RAD_OK;
}

}  /* namespace */

int control_vector_load_bytes(std::vector<uint8_t> bytes, const std::string& label,
                              const std::string& arch, int64_t n_embd, int64_t n_model_layers,
                              ControlVector* out, std::string* err, const CvecTune& tune) {
    if (!out) return RAD_E_INVAL;
    *out = ControlVector{};
    return load_buffer(std::move(bytes), label, PackageJson{}, arch, n_embd, n_model_layers, tune,
                       out, err);
}

int control_vector_load_upload(const std::string& path, const std::string& arch, int64_t n_embd,
                               int64_t n_model_layers, ControlVector* out, std::string* err,
                               const CvecTune& tune) {
    if (!out) return RAD_E_INVAL;
    *out = ControlVector{};
    const auto fail = [err, &path](const std::string& why) {
        if (err) *err = "control vector " + path + ": " + why;
        return RAD_E_INVAL;
    };
    /* Non-blocking and O_NOFOLLOW, so a FIFO or symlink is refused below rather than waited on or followed. */
    const int fd = ::open(path.c_str(), O_RDONLY | O_NONBLOCK | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return fail("cannot open file");
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        ::close(fd);
        return fail("not a regular file");
    }
    if (st.st_size <= 0 || st.st_size > kCvecUploadMaxBytes) {
        ::close(fd);
        return fail("its size is not between 1 byte and " +
                    std::to_string(kCvecUploadMaxBytes >> 20) + " MiB");
    }
    std::vector<uint8_t> bytes((size_t) st.st_size);
    size_t at = 0;
    while (at < bytes.size()) {
        const ssize_t n = ::read(fd, bytes.data() + at, bytes.size() - at);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        at += (size_t) n;
    }
    ::close(fd);
    if (at != bytes.size()) return fail("it could not be read whole");
    PackageJson pj;
    std::string why;
    if (read_package_json(path, &pj, &why) != RAD_OK) {
        if (err) *err = why.empty() ? "the JSON beside it could not be read" : why;
        return RAD_E_INVAL;
    }
    return load_buffer(std::move(bytes), path, pj, arch, n_embd, n_model_layers, tune, out, err);
}

namespace {

uint64_t hash_table_cast(const ControlVector& cv) {
    uint64_t h = fnv1a64(cv.dir.data(), cv.dir.size() * sizeof(float), kCvecFnvBasis);
    h = fnv1a64(cv.scales.data(), cv.scales.size() * sizeof(float), h);
    const int64_t shape[4] = { cv.rank, cv.per_stream, cv.hc_streams, (int64_t) cv.mode };
    h = fnv1a64(shape, sizeof(shape), h);
    if (cv.is_cast()) {
        h = fnv1a64(cv.cast_router.data(), cv.cast_router.size() * sizeof(float), h);
        h = fnv1a64(cv.cast_rmap.data(), cv.cast_rmap.size() * sizeof(int32_t), h);
        const int64_t cmeta[4] = { cv.cast_router_layer, cv.cast_n_routes, cv.cast_n_experts, cv.cast_think_after };
        h = fnv1a64(cmeta, sizeof(cmeta), h);
        h = fnv1a64(&cv.cast_min_margin, sizeof(cv.cast_min_margin), h);
        if (!cv.cast_expert_mode.empty()) {
            h = fnv1a64(cv.cast_expert_mode.data(), cv.cast_expert_mode.size() * sizeof(int32_t), h);
            h = fnv1a64(cv.cast_expert_target.data(), cv.cast_expert_target.size() * sizeof(float), h);
        }
        if (cv.cast_ood_rank > 0 || !cv.cast_ood_whiten.empty() || cv.cast_ood_max_dist > 0.0f) {
            const int64_t ometa[2] = { cv.cast_ood_rank, cv.cast_ood_whiten_mode };
            h = fnv1a64(ometa, sizeof(ometa), h);
            h = fnv1a64(&cv.cast_ood_max_dist, sizeof(cv.cast_ood_max_dist), h);
            h = fnv1a64(cv.cast_ood_basis.data(), cv.cast_ood_basis.size() * sizeof(float), h);
            h = fnv1a64(cv.cast_ood_whiten.data(), cv.cast_ood_whiten.size() * sizeof(float), h);
        }
    }
    if (cv.has_token_gates()) {
        h = fnv1a64(cv.tgate_tbl.data(), cv.tgate_tbl.size() * sizeof(float), h);
        h = fnv1a64(cv.tgate_cfg.data(), cv.tgate_cfg.size() * sizeof(float), h);
        h = fnv1a64(cv.tgate_dir.data(), cv.tgate_dir.size() * sizeof(float), h);
        const int64_t tgmeta[5] = {
            cv.tgate_gate_layer, (int64_t) cv.tgate_first, (int64_t) cv.tgate_last,
            cv.tgate_n_gates, cv.cast_think_after
        };
        h = fnv1a64(tgmeta, sizeof(tgmeta), h);
        h = fnv1a64(&cv.tgate_scale, sizeof(cv.tgate_scale), h);
        if (!cv.tgate_steer_mode.empty()) {
            h = fnv1a64(cv.tgate_steer_mode.data(), cv.tgate_steer_mode.size() * sizeof(int32_t), h);
            h = fnv1a64(cv.tgate_target.data(), cv.tgate_target.size() * sizeof(float), h);
        }
        if (cv.tgate_has_pid != 0) {
            h = fnv1a64(&cv.tgate_has_pid, sizeof(cv.tgate_has_pid), h);
            h = fnv1a64(cv.tgate_pid_cfg.data(), cv.tgate_pid_cfg.size() * sizeof(float), h);
        }
        bool heterog_ranges = false;
        for (size_t g = 0; g < cv.tgate_gate_layers.size(); ++g) {
            if (cv.tgate_gate_layers[g] != cv.tgate_gate_layer ||
                cv.tgate_gate_first[g] != cv.tgate_first ||
                cv.tgate_gate_last[g] != cv.tgate_last) {
                heterog_ranges = true;
                break;
            }
        }
        if (heterog_ranges) {
            h = fnv1a64(cv.tgate_gate_layers.data(), cv.tgate_gate_layers.size() * sizeof(int32_t), h);
            h = fnv1a64(cv.tgate_gate_first.data(), cv.tgate_gate_first.size() * sizeof(int32_t), h);
            h = fnv1a64(cv.tgate_gate_last.data(), cv.tgate_gate_last.size() * sizeof(int32_t), h);
        }
    }
    return h ? h : 1ull;
}

struct CastDevLayout {
    int64_t off_router       = 0;
    int64_t off_rmap         = 0;
    int64_t off_seq_route    = 0;
    int64_t off_expert_mode  = 0;
    int64_t off_expert_tgt   = 0;
    int64_t off_ood_basis    = 0;
    int64_t off_ood_whiten   = 0;
    int64_t off_route_trace  = 0;
    int64_t off_tgate_tbl    = 0;
    int64_t off_tgate_cfg    = 0;
    int64_t off_tgate_dir    = 0;
    int64_t off_tgate_smode  = 0;
    int64_t off_tgate_tgt    = 0;
    int64_t off_tgate_pidcfg = 0;
    int64_t off_tgate_pidst  = 0;
    int64_t total_bytes      = 0;
};

int64_t align64(int64_t n) { return (n + 63) & ~int64_t(63); }

CastDevLayout cast_dev_layout(const ControlVector& cv) {
    CastDevLayout l{};
    const int64_t dir_bytes = (int64_t) cv.dir.size() * 4;
    if (!cv.is_cast() && !cv.has_token_gates()) {
        l.total_bytes = dir_bytes;
        return l;
    }
    int64_t cur = align64(dir_bytes);
    if (cv.is_cast()) {
        l.off_router    = cur;
        cur             = align64(cur + (int64_t) cv.cast_router.size() * 4);
        l.off_rmap      = cur;
        cur             = align64(cur + (int64_t) cv.cast_rmap.size() * 4);
        l.off_seq_route = cur;
        cur             = align64(cur + kCastMaxSlots * 4);
        if (!cv.cast_expert_mode.empty()) {
            l.off_expert_mode = cur;
            cur               = align64(cur + (int64_t) cv.cast_expert_mode.size() * 4);
            l.off_expert_tgt  = cur;
            cur               = align64(cur + (int64_t) cv.cast_expert_target.size() * 4);
        }
        if (!cv.cast_ood_basis.empty()) {
            l.off_ood_basis = cur;
            cur             = align64(cur + (int64_t) cv.cast_ood_basis.size() * 4);
        }
        if (!cv.cast_ood_whiten.empty()) {
            l.off_ood_whiten = cur;
            cur              = align64(cur + (int64_t) cv.cast_ood_whiten.size() * 4);
        }
        if (control_vector_cast_trace_enabled()) {
            l.off_route_trace = cur;
            cur               = align64(cur + kCastMaxSlots * 6 * 4);
        }
    }
    if (cv.has_token_gates()) {
        l.off_tgate_tbl = cur;
        cur             = align64(cur + (int64_t) cv.tgate_tbl.size() * 4);
        l.off_tgate_cfg = cur;
        cur             = align64(cur + (int64_t) cv.tgate_cfg.size() * 4);
        l.off_tgate_dir = cur;
        cur             = align64(cur + (int64_t) cv.tgate_dir.size() * 4);
        if (!cv.tgate_steer_mode.empty()) {
            l.off_tgate_smode = cur;
            cur               = align64(cur + (int64_t) cv.tgate_steer_mode.size() * 4);
            l.off_tgate_tgt   = cur;
            cur               = align64(cur + (int64_t) cv.tgate_target.size() * 4);
        }
        if (cv.tgate_has_pid != 0) {
            l.off_tgate_pidcfg = cur;
            cur                = align64(cur + (int64_t) cv.tgate_pid_cfg.size() * 4);
            l.off_tgate_pidst  = cur;
            cur                = align64(cur + kCastMaxSlots * cv.tgate_n_gates *
                                            RAD_CONTROL_VECTOR_PID_HIST * 2 * 4);
        }
    }
    l.total_bytes = cur;
    return l;
}

}  /* namespace */

bool control_vector_cast_trace_enabled() {
    const char* e = std::getenv("RADIANCE_CAST_TRACE");
    return e && *e && e[0] != '0';
}

int64_t control_vector_device_bytes(const ControlVector& cv) {
    if (!cv.loaded()) return 0;
    return cast_dev_layout(cv).total_bytes;
}

RadControlVector control_vector_view(const ControlVector& cv, const float* dir_device) {
    RadControlVector v{};
    v.dir = dir_device;
    v.scales = cv.scales.data();
    v.n_embd = cv.n_embd;
    v.n_layers = cv.n_layers;
    v.rank = cv.rank > 0 ? cv.rank : (cv.dir.empty() ? 0 : 1);
    v.per_stream = cv.per_stream ? 1 : 0;
    v.mode = (int64_t) cv.mode;
    if ((cv.is_cast() || cv.has_token_gates()) && dir_device) {
        const CastDevLayout lay = cast_dev_layout(cv);
        const char* base = (const char*) dir_device;
        if (cv.is_cast()) {
            v.cast_router          = (const float*)   (base + lay.off_router);
            v.cast_rmap            = (const int32_t*) (base + lay.off_rmap);
            v.cast_seq_route       = (int32_t*)       (const_cast<char*>(base) + lay.off_seq_route);
            v.cast_router_layer    = cv.cast_router_layer;
            v.cast_n_routes        = cv.cast_n_routes;
            v.cast_n_experts       = cv.cast_n_experts;
            v.cast_think_after     = cv.cast_think_after;
            v.cast_max_slots       = kCastMaxSlots;
            v.cast_min_margin      = cv.cast_min_margin;
            if (!cv.cast_expert_mode.empty()) {
                v.cast_expert_mode   = (const int32_t*) (base + lay.off_expert_mode);
                v.cast_expert_target = (const float*)   (base + lay.off_expert_tgt);
            }
            if (!cv.cast_ood_basis.empty())
                v.cast_ood_basis = (const float*) (base + lay.off_ood_basis);
            if (!cv.cast_ood_whiten.empty())
                v.cast_ood_whiten = (const float*) (base + lay.off_ood_whiten);
            if (lay.off_route_trace > 0)
                v.cast_route_trace = (float*) (const_cast<char*>(base) + lay.off_route_trace);
            v.cast_ood_rank        = cv.cast_ood_rank;
            v.cast_ood_whiten_mode = cv.cast_ood_whiten_mode;
            v.cast_ood_max_dist    = cv.cast_ood_max_dist;
        }
        if (cv.has_token_gates()) {
            v.tgate_tbl        = (const float*) (base + lay.off_tgate_tbl);
            v.tgate_cfg        = (const float*) (base + lay.off_tgate_cfg);
            v.tgate_dir        = (const float*) (base + lay.off_tgate_dir);
            v.tgate_gate_layer = cv.tgate_gate_layer;
            v.tgate_first      = cv.tgate_first;
            v.tgate_last       = cv.tgate_last;
            v.tgate_n_gates    = cv.tgate_n_gates;
            v.tgate_scale      = cv.tgate_scale;
            if (!cv.is_cast()) v.cast_think_after = cv.cast_think_after;
            if (!cv.tgate_steer_mode.empty()) {
                v.tgate_steer_mode = (const int32_t*) (base + lay.off_tgate_smode);
                v.tgate_target     = (const float*)   (base + lay.off_tgate_tgt);
            }
            if (cv.tgate_has_pid != 0) {
                v.tgate_pid_cfg   = (const float*) (base + lay.off_tgate_pidcfg);
                v.tgate_pid_state = (float*) (const_cast<char*>(base) + lay.off_tgate_pidst);
                v.tgate_has_pid   = 1;
                if (v.cast_max_slots <= 0) v.cast_max_slots = kCastMaxSlots;
            }
            for (int64_t g = 0; g < cv.tgate_n_gates && g < kMaxTokenGates; ++g) {
                v.tgate_gate_layers[g] = ((size_t) g < cv.tgate_gate_layers.size())
                                             ? cv.tgate_gate_layers[(size_t) g]
                                             : (int32_t) cv.tgate_gate_layer;
                v.tgate_gate_first[g]  = ((size_t) g < cv.tgate_gate_first.size())
                                             ? cv.tgate_gate_first[(size_t) g]
                                             : (int32_t) cv.tgate_first;
                v.tgate_gate_last[g]   = ((size_t) g < cv.tgate_gate_last.size())
                                             ? cv.tgate_gate_last[(size_t) g]
                                             : (int32_t) cv.tgate_last;
            }
        }
    }
    return v;
}

const float* control_vector_upload(const ControlVector& cv, int rank) {
    if (!cv.loaded()) return nullptr;
    const CastDevLayout lay = cast_dev_layout(cv);
    const int64_t bytes = lay.total_bytes;
    if (bytes <= 0) return nullptr;
    void* d = rad_dev_alloc(bytes, RAD_MEM_DEVICE);
    if (!d) {
        RAD_ERR("control vector: rank %d: could not allocate %.2f MiB on the card for the "
                "directions", rank, (double) bytes / (1024.0 * 1024.0));
        return nullptr;
    }
    RadStream s = nullptr;
    if (rad_stream_create(&s, 0) < 0) {
        rad_dev_free(d, RAD_MEM_DEVICE);
        return nullptr;
    }
    int rc = RAD_OK;
    if (!cv.is_cast() && !cv.has_token_gates()) {
        rc = rad_memcpy_async(d, cv.dir.data(), bytes, s);
    } else {
        std::vector<uint8_t> staging((size_t) bytes, 0);
        if (!cv.dir.empty())
            std::memcpy(staging.data(), cv.dir.data(), cv.dir.size() * sizeof(float));
        if (cv.is_cast()) {
            std::memcpy(staging.data() + lay.off_router, cv.cast_router.data(),
                        cv.cast_router.size() * sizeof(float));
            std::memcpy(staging.data() + lay.off_rmap, cv.cast_rmap.data(),
                        cv.cast_rmap.size() * sizeof(int32_t));
            std::vector<int32_t> init_slots((size_t) kCastMaxSlots, -1);
            std::memcpy(staging.data() + lay.off_seq_route, init_slots.data(),
                        init_slots.size() * sizeof(int32_t));
            if (!cv.cast_expert_mode.empty()) {
                std::memcpy(staging.data() + lay.off_expert_mode, cv.cast_expert_mode.data(),
                            cv.cast_expert_mode.size() * sizeof(int32_t));
                std::memcpy(staging.data() + lay.off_expert_tgt, cv.cast_expert_target.data(),
                            cv.cast_expert_target.size() * sizeof(float));
            }
            if (!cv.cast_ood_basis.empty())
                std::memcpy(staging.data() + lay.off_ood_basis, cv.cast_ood_basis.data(),
                            cv.cast_ood_basis.size() * sizeof(float));
            if (!cv.cast_ood_whiten.empty())
                std::memcpy(staging.data() + lay.off_ood_whiten, cv.cast_ood_whiten.data(),
                            cv.cast_ood_whiten.size() * sizeof(float));
        }
        if (cv.has_token_gates()) {
            std::memcpy(staging.data() + lay.off_tgate_tbl, cv.tgate_tbl.data(),
                        cv.tgate_tbl.size() * sizeof(float));
            std::memcpy(staging.data() + lay.off_tgate_cfg, cv.tgate_cfg.data(),
                        cv.tgate_cfg.size() * sizeof(float));
            std::memcpy(staging.data() + lay.off_tgate_dir, cv.tgate_dir.data(),
                        cv.tgate_dir.size() * sizeof(float));
            if (!cv.tgate_steer_mode.empty()) {
                std::memcpy(staging.data() + lay.off_tgate_smode, cv.tgate_steer_mode.data(),
                            cv.tgate_steer_mode.size() * sizeof(int32_t));
                std::memcpy(staging.data() + lay.off_tgate_tgt, cv.tgate_target.data(),
                            cv.tgate_target.size() * sizeof(float));
            }
            if (cv.tgate_has_pid != 0)
                std::memcpy(staging.data() + lay.off_tgate_pidcfg, cv.tgate_pid_cfg.data(),
                            cv.tgate_pid_cfg.size() * sizeof(float));
        }
        rc = rad_memcpy_async(d, staging.data(), bytes, s);
    }
    const int sync_rc = rad_stream_sync(s);
    rad_stream_destroy(s);
    if (rc < 0 || sync_rc < 0) {
        RAD_ERR("control vector: rank %d: uploading the directions failed: %s", rank,
                rad_dev_last_error());
        rad_dev_free(d, RAD_MEM_DEVICE);
        return nullptr;
    }
    return (const float*) d;
}

uint64_t control_vector_salt(const ControlVector& cv) {
    if (!cv.loaded()) return 0;
    if (cv.is_cast() || cv.has_token_gates() || cv.rank > 1 || cv.per_stream)
        return hash_table_cast(cv) | 1ull;
    uint64_t h = hash_table(cv);
    if (cv.mode == CvecMode::Add) h = fnv1a64("add", 3, h);
    return h | 1ull;
}

uint64_t control_vector_combine_salt(uint64_t first, uint64_t second) {
    if (second == 0) return first;
    uint64_t h = fnv1a64(&first, sizeof(first));
    h = fnv1a64(&second, sizeof(second), h);
    h = fnv1a64("stack2", 6, h);
    return h | 1ull;
}

int control_vector_check_kernels(const Program& p, std::string* why, uint64_t required) {
    for (size_t i = 1; i < p.ops.size(); ++i) {
        const OpInfo& oi = p.ops[i];
        if (oi.op != "hc_project") continue;
        for (const Band& b : oi.bands)
            for (const Resolved& r : b.dom) {
                if (!r.row || !r.row->info ||
                    (r.row->info->capabilities & required) == required)
                    continue;
                if (why) {
                    const uint64_t miss = required & ~r.row->info->capabilities;
                    *why = std::string("kernel '") + r.row->info->name + "' of '" + r.row->plugin +
                           (miss & RAD_KERNEL_CAP_CVEC_ROW_OFFSET
                                ? "' does not take a per-row direction offset, so it would project "
                                  "every slot along slot 0; build the kernel libraries with this "
                                  "engine"
                                : "' does not support additive control-vector steering; build the "
                                  "kernel libraries with this engine");
                }
                return RAD_E_UNSUPPORTED;
            }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ slots */
std::vector<float> control_vector_base_scales(const ControlVector& cv) {
    std::vector<float> base = cv.scales;
    for (float& b : base)
        b = b == 0.0f ? 1.0f : std::fabs(b);
    if (!base.empty()) base[0] = 0.0f;
    return base;
}

int control_vector_fold(const ControlVector& cv, std::vector<float>* rows, std::string* err,
                        const std::vector<float>* base) {
    const auto fail = [err](const std::string& why) {
        if (err) *err = why;
        return RAD_E_INVAL;
    };
    if (!cv.loaded() || (int64_t) cv.norms.size() != cv.n_layers ||
        (int64_t) cv.dir.size() != cv.n_layers * cv.n_embd ||
        (base && (int64_t) base->size() != cv.n_layers))
        return fail("control vector: no directions to fold");
    if (cv.mode == CvecMode::Cast)
        return fail("control vector: mode 'cast' is not supported in control-vector slots");
    const float strength = cv.user_scale;
    if (cv.mode == CvecMode::Project) {
        if (!(strength > 0.0f) || !std::isfinite(strength))
            return fail("control vector: its scale is not a positive number");
    } else {
        if (strength == 0.0f || !std::isfinite(strength))
            return fail("control vector: its scale must be a finite nonzero number");
    }
    if (cv.first < 1 || cv.last < cv.first || cv.last >= cv.n_layers)
        return fail("control vector: the layer range " + std::to_string(cv.first) + ":" +
                    std::to_string(cv.last) + " is empty or outside layers 1.." +
                    std::to_string(cv.n_layers - 1));
    rows->assign(cv.dir.size(), 0.0f);
    for (int64_t l = cv.first; l <= cv.last; ++l) {
        const float norm = cv.norms[(size_t) l];
        if (norm == 0.0f)
            return fail("control vector: the range includes layer " + std::to_string(l) +
                        ", which has no direction in the file");
        const float b = base ? (*base)[(size_t) l] : 1.0f;
        /* Project appears quadratically (sqrt), add appears linearly (signed). */
        const float g = cv.mode == CvecMode::Add ? (norm * strength) / b
                                                 : std::sqrt((norm * strength) / b);
        if (!std::isfinite(g) || (cv.mode == CvecMode::Project ? !(g > 0.0f) : g == 0.0f))
            return fail("control vector: layer " + std::to_string(l) + "'s scale is out of range");
        for (int64_t i = 0; i < cv.n_embd; ++i)
            (*rows)[(size_t) (l * cv.n_embd + i)] = cv.dir[(size_t) (l * cv.n_embd + i)] * g;
    }
    return RAD_OK;
}

bool control_vector_name_ok(const std::string& name) {
    if (name.empty() || name.size() > 64) return false;
    for (const char c : name)
        if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
              c == '.' || c == '_' || c == '-'))
            return false;
    return name != "true" && name != "false" && name != "on" && name != "off";
}

struct CvecSlots::State {
    struct Slot {
        std::string   name;           /* "": free */
        ControlVector cv;             /* the directions kept for a re-tune */
        uint64_t      salt = 0;
        int           refs = 0;
        bool          busy = false;   /* being written */
        bool          failed = false;
    };
    std::mutex              change;   /* one install, re-tune or removal at a time */
    mutable std::mutex      mu;       /* everything below */
    std::condition_variable cv;       /* a slot stopped being busy, or the table closed */
    std::vector<Slot>       slots;
    std::string             arch;
    int64_t                 n_embd = 0, n_layers = 0;
    std::vector<float>      base;             /* the table's scale per layer */
    bool                    allow_add = true; /* kernels advertise RAD_KERNEL_CAP_CVEC_ADD */
    bool                    closed = false;

    int find(const std::string& name) const {
        for (size_t i = 0; i < slots.size(); ++i)
            if (!slots[i].name.empty() && slots[i].name == name) return (int) i;
        return -1;
    }

    /* The write of a validated vector into `slot`, which the caller found free to change and holds
     * `change` for. `lk` holds `mu` on entry and exit. */
    int write_slot(std::unique_lock<std::mutex>& lk, int slot, const std::string& name,
                   const ControlVector& next, const std::vector<float>& rows,
                   const Writer& write, std::string* err) {
        Slot& x = slots[(size_t) slot];
        const bool fresh = x.name.empty();
        x.name = name;
        x.busy = true;                /* from here a request naming it waits */
        lk.unlock();
        int rc = RAD_E_DEVICE;
        try {
            rc = write(slot, rows, err);
        } catch (const std::exception& e) {
            if (err) *err = std::string("control vector: writing the slot failed: ") + e.what();
        }
        ControlVector keep;
        uint64_t salt = 0;
        if (rc == RAD_OK) {
            keep = next;
            salt = fnv1a64(base.data(), base.size() * sizeof(float),
                       fnv1a64(rows.data(), rows.size() * sizeof(float)));
            if (next.mode == CvecMode::Add) salt = fnv1a64("add", 3, salt);
            salt |= 1ull;
        }
        lk.lock();
        x.busy = false;
        if (rc == RAD_OK) {
            x.cv = std::move(keep);
            x.salt = salt;
            x.failed = false;
        } else if (rc == RAD_E_STATE) {
            if (fresh) x = Slot{};    /* nothing was written: as it was */
        } else {
            x.failed = true;
            x.salt = 0;
            RAD_ERR("control vector: slot %d ('%s') could not be written and is unusable until it "
                    "is uploaded again or deleted", slot, name.c_str());
        }
        cv.notify_all();
        return rc;
    }

    /* Why slot `i` may not be changed now, as RAD_E_STATE, else RAD_OK. Under `mu`. */
    int changeable(int i, std::string* err) const {
        const Slot& x = slots[(size_t) i];
        if (closed) {
            if (err) *err = "the engine is stopping";
            return RAD_E_STATE;
        }
        if (x.refs > 0) {
            if (err) *err = "control vector '" + x.name + "' is in use by " +
                            std::to_string(x.refs) + " request" + (x.refs == 1 ? "" : "s") +
                            " (running or queued); retry when they have finished";
            return RAD_E_STATE;
        }
        return RAD_OK;
    }
};

bool CvecSlots::fits(int n, int64_t n_layers, int64_t n_embd) {
    if (n < 1 || n > kCvecMaxSlots || n_layers < 1 || n_embd < 1) return false;
    int64_t block = 0, all = 0;
    if (__builtin_mul_overflow(n_layers, n_embd, &block) ||
        __builtin_mul_overflow(block, (int64_t) n, &all))
        return false;
    return all <= (int64_t) INT32_MAX - 1;
}

CvecSlots::CvecSlots(int n, const std::string& arch, int64_t n_embd, int64_t n_layers,
                     std::vector<float> base_scales, bool allow_add)
    : s_(std::make_shared<State>()) {
    s_->slots.resize(fits(n, n_layers, n_embd) ? (size_t) n : 0);
    s_->arch = arch;
    s_->n_embd = n_embd;
    s_->n_layers = n_layers;
    s_->allow_add = allow_add;
    if (base_scales.empty() && !s_->slots.empty()) {
        base_scales.assign((size_t) n_layers, 1.0f);
        base_scales[0] = 0.0f;
    }
    s_->base = std::move(base_scales);
}

int     CvecSlots::size() const { return (int) s_->slots.size(); }
int64_t CvecSlots::block_elems() const { return s_->n_layers * s_->n_embd; }
int64_t CvecSlots::n_embd() const { return s_->n_embd; }
int64_t CvecSlots::n_layers() const { return s_->n_layers; }
const std::string& CvecSlots::arch() const { return s_->arch; }
void CvecSlots::set_allow_add(bool ok) {
    std::lock_guard<std::mutex> lk(s_->mu);
    s_->allow_add = ok;
}
bool CvecSlots::allow_add() const {
    std::lock_guard<std::mutex> lk(s_->mu);
    return s_->allow_add;
}

int CvecSlots::seed(const std::string& name, const ControlVector& cv, std::string* err) {
    return install(name, cv, [](int, const std::vector<float>&, std::string*) { return RAD_OK; },
                   err);
}

int CvecSlots::acquire(const std::string& name, Lease* out, std::string* err,
                       std::chrono::milliseconds wait) {
    *out = Lease{};
    const auto until = std::chrono::steady_clock::now() + wait;
    std::shared_ptr<State> s = s_;
    int slot = -1;
    uint64_t salt = 0;
    CvecMode mode = CvecMode::Project;
    {
        std::unique_lock<std::mutex> lk(s->mu);
        for (;;) {
            if (s->closed) {
                if (err) *err = "the engine is stopping";
                return RAD_E_STATE;
            }
            slot = s->find(name);
            if (slot < 0) {
                if (err) *err = "no control vector named '" + name + "' is loaded";
                return RAD_E_NOTFOUND;
            }
            const State::Slot& x = s->slots[(size_t) slot];
            if (!x.busy) {
                if (x.failed) {
                    if (err) *err = "control vector '" + name + "' is unusable: its last upload "
                                    "failed; upload it again";
                    return RAD_E_STATE;
                }
                break;
            }
            if (std::chrono::steady_clock::now() >= until) {
                if (err) *err = "control vector '" + name + "' is being changed; retry";
                return RAD_E_STATE;
            }
            s->cv.wait_until(lk, until);
        }
        State::Slot& x = s->slots[(size_t) slot];
        ++x.refs;
        salt = x.salt;
        mode = x.cv.mode;
    }
    out->slot = slot;
    out->offset = (int32_t) ((int64_t) slot * block_elems());
    out->salt = salt;
    out->mode = mode;
    /* Made outside the lock: the deleter takes it, and runs at once if the allocation fails. The
     * pointer is not null, so that a held claim tests true (Scheduler::add_locked asks). */
    out->hold = std::shared_ptr<void>(s.get(), [s, slot](void*) {
        std::lock_guard<std::mutex> lk(s->mu);
        --s->slots[(size_t) slot].refs;
    });
    return RAD_OK;
}

int CvecSlots::install(const std::string& name, const ControlVector& cv, const Writer& write,
                       std::string* err) {
    if (!control_vector_name_ok(name)) {
        if (err) *err = kCvecNameRule;
        return RAD_E_INVAL;
    }
    if (cv.n_embd != s_->n_embd || cv.n_layers != s_->n_layers) {
        if (err) *err = "control vector: its shape is not this model's";
        return RAD_E_INVAL;
    }
    if (cv.mode == CvecMode::Cast) {
        if (err) *err = "mode must be 'project' or 'add'";
        return RAD_E_UNSUPPORTED;
    }
    if (cv.mode == CvecMode::Add && !allow_add()) {
        if (err) *err = "additive control-vector steering is not supported by the loaded kernel "
                        "libraries; rebuild the kernel plugins with this engine";
        return RAD_E_UNSUPPORTED;
    }
    std::vector<float> rows;
    if (const int rc = control_vector_fold(cv, &rows, err, &s_->base); rc != RAD_OK) return rc;
    std::lock_guard<std::mutex> one(s_->change);
    std::unique_lock<std::mutex> lk(s_->mu);
    int slot = s_->find(name);
    if (slot < 0) {
        for (size_t i = 0; i < s_->slots.size() && slot < 0; ++i)
            if (s_->slots[i].name.empty()) slot = (int) i;
        if (slot < 0) {
            if (err) *err = "all " + std::to_string(s_->slots.size()) + " control-vector slots "
                            "are taken (--control-vector-slots); delete one or replace one by name";
            return RAD_E_FULL;
        }
    }
    if (const int rc = s_->changeable(slot, err); rc != RAD_OK) return rc;
    return s_->write_slot(lk, slot, name, cv, rows, write, err);
}

int CvecSlots::retune(const std::string& name, const CvecTune& tune, const Writer& write,
                      std::string* err) {
    std::lock_guard<std::mutex> one(s_->change);
    std::unique_lock<std::mutex> lk(s_->mu);
    const int slot = s_->find(name);
    if (slot < 0) {
        if (err) *err = "no control vector named '" + name + "' is loaded";
        return RAD_E_NOTFOUND;
    }
    if (const int rc = s_->changeable(slot, err); rc != RAD_OK) return rc;
    if (s_->slots[(size_t) slot].failed) {
        if (err) *err = "control vector '" + name + "' is unusable: its last upload failed; "
                        "upload it again";
        return RAD_E_STATE;
    }
    ControlVector next = s_->slots[(size_t) slot].cv;
    if (tune.first) next.first = *tune.first;
    if (tune.last) next.last = *tune.last;
    if (tune.mode) next.mode = *tune.mode;
    if (tune.strength) next.user_scale = *tune.strength;
    if (next.mode == CvecMode::Cast) {
        if (err) *err = "mode must be 'project' or 'add'";
        return RAD_E_UNSUPPORTED;
    }
    if (next.mode == CvecMode::Add && !s_->allow_add) {
        if (err) *err = "additive control-vector steering is not supported by the loaded kernel "
                        "libraries; rebuild the kernel plugins with this engine";
        return RAD_E_UNSUPPORTED;
    }
    if (tune.strength) {
        const float s = *tune.strength;
        const bool ok = next.mode == CvecMode::Add
                            ? (s != 0.0f && std::isfinite(s) && std::fabs(s) <= kCvecMaxStrength)
                            : (s > 0.0f && std::isfinite(s) && s <= kCvecMaxStrength);
        if (!ok) {
            if (err) *err = "control vector '" + name + "': " + strength_rule(next.mode);
            return RAD_E_INVAL;
        }
    }
    std::vector<float> rows;
    if (const int rc = control_vector_fold(next, &rows, err, &s_->base); rc != RAD_OK) return rc;
    for (int64_t l = 0; l < next.n_layers; ++l)
        next.scales[(size_t) l] = (l >= next.first && l <= next.last)
                                      ? next.norms[(size_t) l] * next.user_scale : 0.0f;
    return s_->write_slot(lk, slot, name, next, rows, write, err);
}

int CvecSlots::enable_default(std::atomic<bool>* flag, std::string* err) {
    std::lock_guard<std::mutex> lk(s_->mu);
    const int i = s_->find(kCvecDefaultSlot);
    const char* why = s_->closed                      ? "the engine is stopping"
                      : i < 0                         ? "the default control-vector slot is empty; "
                                                        "upload a vector named 'default' first"
                      : s_->slots[(size_t) i].busy    ? "the default control-vector slot is being "
                                                        "changed; retry"
                      : s_->slots[(size_t) i].failed  ? "the last upload of the default "
                                                        "control-vector slot failed; upload it again"
                                                      : nullptr;
    if (why) {
        if (err) *err = why;
        return RAD_E_STATE;
    }
    flag->store(true);
    return RAD_OK;
}

int CvecSlots::remove(const std::string& name, std::string* err,
                      const std::atomic<bool>* default_on) {
    std::lock_guard<std::mutex> one(s_->change);
    std::lock_guard<std::mutex> lk(s_->mu);
    const int slot = s_->find(name);
    if (slot < 0) {
        if (err) *err = "no control vector named '" + name + "' is loaded";
        return RAD_E_NOTFOUND;
    }
    if (const int rc = s_->changeable(slot, err); rc != RAD_OK) return rc;
    /* Under the mutex enable_default holds, so the default is never on with its slot deleted. */
    if (name == kCvecDefaultSlot && default_on && default_on->load()) {
        if (err) *err = "control vector '" + name + "' serves the runtime default, which is on; "
                        "turn it off (POST /admin/control-vector {\"enabled\": false}) before "
                        "deleting it";
        return RAD_E_STATE;
    }
    s_->slots[(size_t) slot] = State::Slot{};
    s_->cv.notify_all();
    return RAD_OK;
}

bool CvecSlots::has(const std::string& name) const {
    std::lock_guard<std::mutex> lk(s_->mu);
    return s_->find(name) >= 0;
}

int CvecSlots::in_use(const std::string& name) const {
    std::lock_guard<std::mutex> lk(s_->mu);
    const int i = s_->find(name);
    return i < 0 ? 0 : s_->slots[(size_t) i].refs;
}

bool CvecSlots::info(const std::string& name, int* first, int* last, float* strength,
                     std::string* source, CvecMode* mode) const {
    std::lock_guard<std::mutex> lk(s_->mu);
    const int i = s_->find(name);
    if (i < 0 || s_->slots[(size_t) i].failed || !s_->slots[(size_t) i].cv.loaded()) return false;
    const ControlVector& cv = s_->slots[(size_t) i].cv;
    *first = cv.first;
    *last = cv.last;
    *strength = cv.user_scale;
    *source = cv.path;
    if (mode) *mode = cv.mode;
    return true;
}

std::string CvecSlots::json() const {
    std::lock_guard<std::mutex> lk(s_->mu);
    Json o;
    o["slots"] = (int) s_->slots.size();
    o["default_name"] = kCvecDefaultSlot;
    Json list = Json::array();
    for (size_t i = 0; i < s_->slots.size(); ++i) {
        const State::Slot& x = s_->slots[i];
        if (x.name.empty()) continue;
        Json e;
        e["slot"] = (int) i;
        e["name"] = x.name;
        e["state"] = x.busy ? "changing" : x.failed ? "failed" : "ready";
        e["in_use"] = x.refs;
        if (x.cv.loaded() && !x.failed) {
            e["mode"] = control_vector_mode_name(x.cv.mode);
            e["first"] = x.cv.first;
            e["last"] = x.cv.last;
            e["strength"] = x.cv.user_scale;
            e["directions"] = x.cv.n_dirs;
            e["source"] = x.cv.path;
            e["salt"] = fmt("%016llx", (unsigned long long) x.salt);
        }
        list.push_back(std::move(e));
    }
    o["vectors"] = std::move(list);
    return o.dump();
}

void CvecSlots::close() {
    std::lock_guard<std::mutex> lk(s_->mu);
    s_->closed = true;
    s_->cv.notify_all();
}

}  /* namespace rad */
