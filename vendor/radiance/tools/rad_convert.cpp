/* rad-convert -- safetensors or GGUF in, .rad out.
 *
 * A .rad holds each logical weight as the canonical planes of its encoding (spec §4.1, §4.2);
 * kernel layouts are applied at load, not here. A recipe maps logical weight names to quantiser
 * plugins and options (spec §4.4); the first matching rule decides. An unmatched weight keeps the
 * checkpoint's encoding, which must be one the engine serves directly (bf16, f16, f32,
 * block-scaled FP8), or the weight is reported.
 *
 * Declare still runs: the architecture plugin's name map says which checkpoint tensors make each
 * weight (fusions, alternatives, expert slices), and each resolved kernel's layout hook is asked
 * about the planned encoding (via rad_weight_encoding), so an unservable recipe is refused before
 * anything is written, by the same check the engine makes at load.
 *
 * Every quantised weight is measured against its source through the core's decoder, and the worst
 * are reported.
 */
#include "iface.h"
#include "convert_work_queue.h"
#include "device/device.h"
#include "format/checkpoint.h"
#include "format/encoding.h"
#include "format/expert_units.h"
#include "format/imatrix.h"
#include "format/quantise.h"
#include "format/recipe.h"
#include "build/rad_build.h"
#include "place/xstats.h"
#include "plugin/registry.h"
#include "text/tokenizer.h"
#include "rad_plugin.h"
#include "rad_quant.h"

#include <dlfcn.h>

#include <sys/stat.h>
#include <sys/statvfs.h>
#include <fcntl.h>
#include <unistd.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cstdlib>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <thread>
#include <unordered_map>
#include <unordered_set>

using namespace rad;

namespace rad {
int rad_add_vision(const std::string& base_path, const std::string& input,
                         const std::string& config_dir, const std::string& out,
                         const std::string& home, const std::vector<std::string>& hierarchy,
                         bool plan_only);
int rad_replace_draft(const std::string& base_path, const std::string& draft_dir,
                      const std::string& recipe_file, const std::string& out,
                      const std::string& home, const std::vector<std::string>& hierarchy,
                      bool plan_only);
int clef_metadata(const std::string& in, const std::string& config_dir, const Checkpoint& ck,
                  MetaOwn& meta);
int readout_metadata(const std::string& in, const std::string& config_dir, Checkpoint& ck,
                     MetaOwn& meta);
extern const char* const kLayaBf16;
int laya_metadata(const std::string& in, const std::string& config_dir, MetaOwn& meta,
                  std::string* tokjson);
int hsdecide_metadata(const std::string& in, const std::string& config_dir, MetaOwn& meta);
}

namespace {

bool file_exists(const std::string& p) { std::ifstream f(p); return (bool)f; }

/* ---- resumable writes: a journal of finished weights beside the output ---------------
 * Without it a kill throws away every finished expert, because begin() truncates. The journal
 * names each quantised weight after its planes are on disk (small ones in batches), so the next
 * run can keep those and re-quantise only the unfinished remainder. It is deleted when finish()
 * succeeds. */

std::string journal_path(const std::string& out) { return out + ".journal"; }

bool journal_write(const std::string& path, const std::string& text) {
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
    if (fd < 0) return false;
    const char* p = text.data();
    int64_t left = (int64_t)text.size();
    while (left > 0) {
        const ssize_t n = ::write(fd, p, (size_t)left);
        if (n < 0) { if (errno == EINTR) continue; ::close(fd); return false; }
        p += n; left -= n;
    }
    const bool ok = ::fsync(fd) == 0;
    ::close(fd);
    return ok;
}

bool journal_reset(const std::string& path, const std::string& header) {
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) return false;
    const char* p = header.data();
    int64_t left = (int64_t)header.size();
    while (left > 0) {
        const ssize_t n = ::write(fd, p, (size_t)left);
        if (n < 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            return false;
        }
        if (n == 0) { ::close(fd); return false; }
        p += n;
        left -= n;
    }
    const bool ok = ::fsync(fd) == 0;
    ::close(fd);
    return ok;
}

/* FNV-1a over the plan, with explicit field delimiters so adjacent fields cannot alias. */
uint64_t journal_fnv(const std::string& s, uint64_t h) {
    for (unsigned char c : s) { h ^= (uint64_t)c; h *= 1099511628211ull; }
    h ^= 0xffu;
    h *= 1099511628211ull;
    return h;
}

std::string journal_fingerprint(const std::string& in, const std::string& out,
                                const std::string& recipe_text,
                                const std::vector<std::string>& names,
                                const std::vector<int64_t>& bytes,
                                const std::vector<std::string>& encs) {
    uint64_t h = 14695981039346656037ull;
    h = journal_fnv(in, h);
    h = journal_fnv(out, h);
    h = journal_fnv(recipe_text, h);
    for (size_t i = 0; i < names.size(); ++i) {
        h = journal_fnv(names[i], h);
        h = journal_fnv(std::to_string(bytes[i]), h);
        h = journal_fnv(encs[i], h);
    }
    char buf[32];
    std::snprintf(buf, sizeof buf, "%016llx", (unsigned long long)h);
    return buf;
}

bool journal_read(const std::string& path, std::string* fp, std::set<std::string>* done) {
    std::ifstream f(path);
    std::string line;
    if (!std::getline(f, line)) return false;
    std::istringstream h(line);
    std::string magic, tag;
    if (!(h >> magic >> tag >> *fp) || magic != "RADJOURNAL" || tag != "1") return false;
    std::string out_rest;
    std::getline(h >> std::ws, out_rest);
    if (out_rest.empty()) return false;
    while (std::getline(f, line)) {
        if (!line.starts_with("DONE ") || line.size() <= 5) continue;
        done->insert(line.substr(5));
    }
    return true;
}

/* `blk.12.attn_q.weight` -> 12; -1 for a model-level name (GGUF naming, as in an imatrix). */
int32_t layer_from_name(const std::string& n) {
    if (!n.starts_with("blk.")) return -1;
    size_t i = 4, v = 0;
    if (i >= n.size() || n[i] < '0' || n[i] > '9') return -1;
    while (i < n.size() && n[i] >= '0' && n[i] <= '9') v = v * 10 + (size_t)(n[i++] - '0');
    return (int32_t)v;
}

/* ================================================================== the plan */
/* One logical weight this run writes: where it comes from, what decides it, what it becomes. */
struct Logical {
    CkptWeight      src;
    const CompiledRule* rule = nullptr;
    /* The `import` rule that re-expressed it (ckpt_import_form); `rule` is then null. */
    const RecipeRule*   import_rule = nullptr;
    RadEncoding     enc{};
    int             status = RAD_OK;
    std::string     why;
    /* from a --reuse container when its source shard was skipped (not on disk) */
    bool                reused_stub = false;
    const RadFileEntry* reuse_entry = nullptr;
    /* from the declarations that take it */
    bool    declared = false;
    int32_t layer = -1, expert = -1, slot = 0;
    std::string first_decl;
    /* the report */
    double  err = -1, err_imp = -1;
    int64_t bad_src = 0, bad_out = 0;   /* values not finite: the checkpoint's, the decoded */
};

/* The `cast` quantiser: it changes a weight's dtype and none of its values. */
bool is_cast_rule(const CompiledRule* r) {
    return r && r->q && std::strcmp(r->q->name, "cast") == 0;
}

RadQuantWeight quant_weight(const Logical& L, const float* importance) {
    RadQuantWeight qw{};
    qw.name = L.src.name.c_str();
    qw.rank = L.src.rank;
    for (uint32_t i = 0; i < RAD_MAX_RANK; ++i) qw.shape[i] = L.src.shape[i];
    qw.rows = L.src.rows;
    qw.cols = L.src.cols;
    qw.layer = L.layer;
    qw.expert = L.expert;
    qw.importance = importance;
    return qw;
}

/* Movement-unit order: model-level weights, then each layer's own, then its experts in id order
 * with their slots adjacent, so a layer's expert run is contiguous in the directory. */
bool plan_less(const Logical* a, const Logical* b) {
    auto key = [](const Logical* p) {
        return std::make_tuple(p->layer < 0 ? -1 : p->layer, p->expert, p->slot, p->src.name);
    };
    return key(a) < key(b);
}

void usage() {
    std::printf(
        "rad-convert -- safetensors or GGUF in, .rad out\n"
        "\n"
        "usage: rad-convert [options] <input> -o <model.rad>\n"
        "\n"
        "  <input>              a .gguf, a .safetensors, an index.json, or a checkpoint directory\n"
        "  -o, --out FILE       the container to write\n"
        "      --recipe FILE    the quantisation recipe: one rule a line,\n"
        "                         PATTERN  QUANTISER  key=value ...\n"
        "                       the first rule whose glob matches a logical weight name decides\n"
        "                       it; a weight no rule matches keeps the checkpoint's encoding.\n"
        "                       $NAME in a value is the environment's\n"
        "      --quant RULE     'PATTERN=QUANTISER:key=value,...', ahead of the recipe file's\n"
        "                       rules. Repeatable\n"
        "      --expert-stats FILE\n"
        "                       ranks the model's experts for a recipe's rank:LO-HI rules: the\n"
        "                       radiance-expert-stats JSON's `decode` counts summed over layers,\n"
        "                       rank 1 the busiest. Required when a rule names a rank\n"
        "      --expert-widths FILE\n"
        "                       stores each mixture-of-experts expert it lists without the hidden\n"
        "                       units that do nothing (an all-zero column of its second matrix):\n"
        "                       lines `<layer prefix> <expert> <width>`, the width its live units\n"
        "                       rounded up. A recipe rule must quantise both its matrices\n"
        "      --calib-rows DIR calibrates each expert's matrices to its own input, from the rows\n"
        "                       RADIANCE_CALIB_ROWS_EXPERT sampled (rows.r*.bin). Its second\n"
        "                       matrix's input is made from them: ungated tanh-clamped relu^2\n"
        "                       experts only. An expert with no rows reads `calib=` as ever\n"
        "      --list-quantizers  every quantiser loaded and the options each takes, then exit\n"
        "      --arch ID        override the architecture id from the checkpoint\n"
        "      --home DIR       $RADIANCE_HOME (kernels/, architectures/, quantizers/)\n"
        "      --kernels A:B    the kernel libraries to load, first wins. Default "
        "$RADIANCE_KERNELS,\n"
        "                       else every library found\n"
        "                       Declare checks the recipe against the kernels it resolves\n"
        "      --tokenizer F    tokenizer.json; its declared chain is baked instead of being\n"
        "                       reconstructed from a pre-tokenizer name\n"
        "      --tokenizer2 F   a second tokenizer.json, baked as the container's second vocab:\n"
        "                       a generator that reads its prompt through two tokenizers\n"
        "      --add FILE       one more .safetensors or torch.save (.pt, .pth) file merged into\n"
        "                       the checkpoint, its tensor names kept: a release shipped as\n"
        "                       separate single files (a diffusion model, a text encoder and a\n"
        "                       VAE). Repeatable\n"
        "      --config DIR     read config.json, generation_config.json and tokenizer.json from\n"
        "                       DIR, for a single-file checkpoint that ships none of them\n"
        "      --imatrix F      llama.cpp imatrix: the expert-popularity profile, the column\n"
        "                       importances handed to each quantiser, and the weighting of the\n"
        "                       error report\n"
        "      --chat-template F  a jinja template baked as the container's chat template,\n"
        "                       overriding the checkpoint's own (or its absence). A release that\n"
        "                       ships none (DeepSeek's) needs one, or "
        "/v1/chat/completions answers\n"
        "                       501. Trailing newlines are stripped\n"
        "      --set K=V        a metadata key, seen by declare AND written into the container,\n"
        "                       so a convert-time choice that must also hold at serve time is\n"
        "                       stated once. Repeatable\n"
        "      --max-tok N      the max_tok declare is run at (default 8192, or a generator's\n"
        "                       largest pass)\n"
        "      --max-seqs N     the max_seqs declare is run at (default 256), as --max-num-seqs\n"
        "                       is on the engine: a container for a small card served at a few\n"
        "                       sequences need not cover kernels only wider batches resolve to\n"
        "      --max-ctx N      the context bound declare is run at, as --max-model-len is on\n"
        "                       the engine. Default: the checkpoint's training context\n"
        "      --draft-model DIR  a drafter that ships as its own repository (DFlash2), merged\n"
        "                       under `draft.`\n"
        "      --both-drafters  with --draft-model: declare the checkpoint's built-in MTP drafter\n"
        "                       beside the bundled drafter so one container carries both (for\n"
        "                       architectures that choose between them at serve time)\n"
        "      --kv-cache-dtype T  bf16 | i8 | i6r | i4r, the cache width declare is run at. Default: the\n"
        "                       first of bf16, i8 at which every op resolves -- the container\n"
        "                       is the same at either, so this only picks the kernels it checks\n"
        "      --max-spec N     the max_spec declare is run at (default 4, or the block a\n"
        "                       drafter states; a number given here is used as given); 0\n"
        "                       leaves a draft head out\n"
        "      --reuse FILE     a container converted earlier from the SAME checkpoint "
        "(repeatable;\n"
        "                       the first is searched first). A weight\n"
        "                       it holds with the same encoding, quantiser, options and shape is\n"
        "                       copied from it instead of quantised again\n"
        "      --add-vision BASE.rad   add the vision tower to a text-only Gemma 4 "
        "MoE or Inkling 2\n"
        "                       container.\n"
        "                       Input is the vision safetensors with its source config. Copy all\n"
        "                       base weight planes, vocab and metadata to a new output.\n"
        "                       Supports --config, --home, --kernels and --plan-only.\n"
        "      --replace-draft BASE.rad   replace the DFlash2 drafter weights (preserving\n"
        "                       draft_head and all trunk weights) from a safetensors drafter\n"
        "                       directory into a new output container.\n"
        "                       Supports --recipe (at most one), --home, --kernels and --plan-only.\n"
        "      --reuse-only     with --reuse, refuse any weight not found with matching encoding,\n"
        "                       quantiser, options, shape and expert slot; no fresh conversion\n"
        "      --changed FILE   with --reuse: checkpoint tensors (one name a line) "
        "that differ from\n"
        "                       the checkpoint the --reuse container was converted from. Every\n"
        "                       weight that reads one is converted; the rest are copied\n"
        "      --lora FILE|DIR  a PEFT adapter (.safetensors file or directory of them) merged\n"
        "                       into the checkpoint tensors it names before they are converted:\n"
        "                       W + strength * scale * B @ A. The scale is the one the runtime\n"
        "                       loader uses: adapter_config.json's lora_alpha / r (/ sqrt(r) with\n"
        "                       use_rslora; rank_pattern / alpha_pattern per module); without\n"
        "                       one, a .alpha tensor or __metadata__ alpha over r, else 1.\n"
        "                       Any adapter_config.json in a FILE's own directory applies to it,\n"
        "                       an unrelated one too: keep single-file adapters apart from it.\n"
        "                       Repeatable, merged in the order given; each merged tensor joins\n"
        "                       the --changed set, so --reuse never copies an unmerged weight.\n"
        "                       A PEFT adapter on a fused MoE layer's stacked experts (its\n"
        "                       adapter_config.json lists them in target_parameters) merges into\n"
        "                       each expert of that [E, N, K] tensor\n"
        "      --lora-strength F\n"
        "                       the strength of every --lora (default 1), a multiplier on\n"
        "                       the adapter's own scale (1 merges it as PEFT and the runtime\n"
        "                       loader apply it)\n"
        "      --lora-map FILE  with --lora: a JSON map for adapters trained on module names this\n"
        "                       checkpoint does not use. {\"strip\": [\"prefix\", ...], "
        "\"modules\":\n"
        "                       {\"<pat>\": [\"<target>\", ...]}}: a pattern holds at "
        "most one '*',\n"
        "                       which matches one run (the block index) and is substituted into\n"
        "                       every target; several targets mean the module is their concate-\n"
        "                       nation (a fused qkv), and the adapter's rows split along them\n"
        "                       in the order listed\n"
        "      --in-place       with --reuse: EXTEND that container (the first --reuse; further\n"
        "                       ones only supply planes) instead of writing a new one.\n"
        "                       Its weights stay where they are; new ones are written past its\n"
        "                       end and the header last. Refused when a weight it holds would\n"
        "                       change or a new weight is an expert of a layer it holds experts\n"
        "                       of. <file>.pre-append keeps the old header and length\n"
        "      --replace GLOB   with --in-place: a weight the glob matches that the container\n"
        "                       holds under another encoding or rule is written again past its\n"
        "                       end, and the old planes stay behind as unreachable bytes until\n"
        "                       the container is converted to a new file (repeatable). A\n"
        "                       layer's other experts move with one that is written again,\n"
        "                       their planes copied\n"
        "      --defer GLOB     leave every weight the glob matches out of this container, for\n"
        "                       a later --in-place run to add (repeatable). With --in-place a\n"
        "                       weight the container already holds stays. The container loads\n"
        "                       once no weight is left out, so a checkpoint larger than the disk\n"
        "                       converts a layer at a time: the first run defers the layers\n"
        "                       whose tensors are not there yet, each later run adds some\n"
        "      --gpus LIST      the cards (HIP device numbers, comma separated) the quantisers\n"
        "                       may run on, and large weights then run one per card. A\n"
        "                       quantiser writes the same bytes on a card as on the host; with\n"
        "                       no quantiser plugin that has a device path, refused\n"
        "      --gpu-workers N  with --gpus, reserve N OpenMP workers for trellis GPTQ jobs;\n"
        "                       other workers process CPU jobs, either side can steal. N must\n"
        "                       be less than OMP_NUM_THREADS and at most the cards in --gpus. "
        "Default: one shared queue\n"
        "      --cpu            force every quantiser's host path, even when --gpus is given\n"
        "      --large-f32-bytes N  a weight of N f32 bytes or more is quantised across every\n"
        "                       thread (and with --gpus a card each), a smaller one on one\n"
        "                       thread. Default 33554432 (32 MiB)\n"
        "      --plan-only      declare, plan every weight's encoding, print the plan, and stop\n"
        "                       before writing anything\n"
        "      --gen-max-pixels N  a generator container's pixel bound (--image-gen-max-pixels),\n"
        "                       which sizes the generator's step rows and so its activation arena\n"
        "      --gen-max-frames N  a video generator's frame bound (--video-gen-max-frames),\n"
        "                       which shortens the longest video the arena is sized for\n"
        "      --sources FILE   one JSON line a planned weight: its logical shape, the encoding\n"
        "                       planned, how it is stored, and the checkpoint tensors (and rows\n"
        "                       of them) its pieces and scales read -- the name map as resolved\n"
        "      --dump-f32 SPEC:OUT  SPEC lists 'NAME ROW0 NROWS' a line; the f32 rows a quantiser\n"
        "                       is handed for each are appended to OUT in that order (raw\n"
        "                       little-endian), to check a checkpoint's decoding against another\n"
        "                       converter's\n"
        "      --report N       the worst N quantisation errors to print (default 20)\n"
        "      --no-error       skip the error report: no quantised weight is decoded back to\n"
        "                       measure it (the container's bytes are unchanged; an importing\n"
        "                       quantiser, which encodes nothing, spends most of its run there)\n"
        "      --resume         continue a killed or failed write from its journal "
        "(<out>.journal): finished\n"
        "                       large weights are kept, unfinished ones re-quantised. "
        "Default: resume\n"
        "                       when the journal is there\n"
        "      --no-resume      ignore a journal and truncate the output, a fresh write\n"
        "  -v, --verbose\n"
        "  -h, --help\n");
}

/* Runs fn(a, m, &why) over rows [a, a + m) covering [0, n): in about 256 pieces across threads, or
 * as one call when !parallel. Returns RAD_E_FORMAT with the first failure's message in *why. */
template <class F>
int for_row_pieces(int64_t n, bool parallel, std::string* why, F fn) {
    const int64_t piece = parallel ? std::max<int64_t>(1, (n + 255) / 256) : n;
    const int64_t np = (n + piece - 1) / piece;
    int rc = RAD_OK;
#pragma omp parallel for schedule(dynamic, 1) if (parallel)
    for (int64_t p = 0; p < np; ++p) {
        const int64_t a = p * piece, m = std::min(piece, n - a);
        std::string w1;
        if (fn(a, m, &w1) != RAD_OK) {
#pragma omp critical(rad_convert_err)
            if (rc == RAD_OK) { rc = RAD_E_FORMAT; *why = w1; }
        }
    }
    return rc;
}

/* Whether `name` is one of the tensors a quantised checkpoint keeps beside `X.weight`, or a batch
 * norm's step counter: they belong to that weight and are not weights of their own. Any other
 * sibling (`X.bias`) is. The names are those the reader (format/checkpoint.cpp) looks for; one it
 * learns and this list lacks is named in the warning, never dropped unseen. */
bool beside_a_weight(const std::string& name, const Checkpoint& ck) {
    static const char* const kWeight[] = {   /* after the weight's own name */
        "_scale", "_scale_2", "_scale_inv", "_global_scale", "_zero_point", "_packed", "_shape",
        "_g_idx", "_meta", "_amax", "_outer_scale_denominator" };
    static const char* const kLeaf[] = {
        "qweight", "qweight_hi", "qzeros", "qzeros_hi", "scales", "g_idx", "qscale_weight",
        "channel_scales", "comfy_quant", "pairs", "theta", "input_scale", "input_zero_point",
        "input_global_scale", "output_scale", "output_zero_point", "output_global_scale",
        "num_batches_tracked",
        "ssm_a" };   /* a GGUF's, which the reader turns into the delta net's A_log */
    const size_t dot = name.rfind('.');
    const std::string leaf = dot == std::string::npos ? name : name.substr(dot + 1);
    for (const char* s : kLeaf) if (leaf == s) return true;
    for (const char* s : kWeight) if (leaf.ends_with(std::string("weight") + s)) return true;
    /* ParoQuant's rotation, `X.pairs`, `X.theta` and `X.scale`; elsewhere a `scale` is a weight. */
    return leaf == "scale" && dot != std::string::npos && ck.find(name.substr(0, dot) + ".theta");
}

}  /* namespace */

int main(int argc, char** argv) {
    std::string in, out, arch_override, home = rad_home(), tokjson, imat_path, draft_dir, chat_tmpl,
                expert_stats;
    std::string tokjson2, config_dir;
    std::vector<std::string> add_files;
    std::vector<std::string> hierarchy = rad_hierarchy_from_env();
    std::vector<std::string> recipe_files, quant_flags;
    int64_t  max_tok = 8192;
    bool     max_tok_given = false;
    int64_t  max_ctx = 0;            /* 0: the checkpoint's training context */
    int64_t  max_seqs = 256;
    static const int kMaxSpecDefault = 4;
    int      max_spec = kMaxSpecDefault;
    bool     max_spec_given = false;
    int      report_n = 20;
    bool     no_error = false;
    std::string widths_path, rows_dir;
    bool     verbose = false, plan_only = false, list_quant = false;
    bool     both_drafters = false;
    int64_t  gen_max_pixels = 0;     /* --gen-max-pixels: a generator's pixel bound (declare) */
    int64_t  gen_max_frames = 0;     /* --gen-max-frames: a video generator's frame bound */
    int      resume_mode = 0;        /* --resume / --no-resume; 0 = by the journal's presence */
    int64_t  checkpoint_at = -1;     /* --checkpoint-at N: keep the files after N large weights */
    std::string reuse_path, changed_path, vision_base, replace_draft_base, sources_path, dump_spec, dump_out;
    std::vector<std::string> reuse_more;   /* --reuse given again: more containers to copy from */
    std::vector<std::string> defer;        /* --defer: globs of the weights this run leaves out */
    std::vector<std::string> replace;      /* --replace: globs --in-place may rewrite */
    std::vector<std::string> lora_paths;
    double      lora_strength = 1.0;
    std::string lora_map;
    bool        in_place = false, reuse_only = false;
    int         kv_dtype = RAD_DT_INVALID;
    std::vector<std::pair<std::string, std::string>> set_kv;
    std::vector<int> gpus;           /* --gpus: the cards the quantisers may run on */
    int gpu_workers = 0;             /* 0: the original shared OpenMP job queue */
    bool        force_cpu = false;   /* --cpu: the host path, even with --gpus */
    int64_t     large_f32_bytes = (int64_t)32 << 20;   /* --large-f32-bytes */

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&](const char* what) {
            return rad_flag_value("rad-convert", argc, argv, &i, what);
        };
        auto num = [&](const char* what, int64_t lo, int64_t hi) {
            return rad_flag_int("rad-convert", what, next(what), lo, hi);
        };
        if (a == "-h" || a == "--help") { usage(); return 0; }
        else if (a == "-o" || a == "--out") out = next("--out");
        else if (a == "--recipe")    recipe_files.push_back(next("--recipe"));
        else if (a == "--quant")     quant_flags.push_back(next("--quant"));
        else if (a == "--expert-stats") expert_stats = next("--expert-stats");
        else if (a == "--expert-widths") widths_path = next("--expert-widths");
        else if (a == "--calib-rows") rows_dir = next("--calib-rows");
        else if (a == "--list-quantizers") list_quant = true;
        else if (a == "--arch")      arch_override = next("--arch");
        else if (a == "--home")      home = next("--home");
        else if (a == "--kernels")   hierarchy = rad_split_list(next("--kernels"));
        else if (a == "--tokenizer") tokjson = next("--tokenizer");
        else if (a == "--tokenizer2") tokjson2 = next("--tokenizer2");
        else if (a == "--add")       add_files.push_back(next("--add"));
        else if (a == "--config")    config_dir = next("--config");
        else if (a == "--imatrix")   imat_path = next("--imatrix");
        else if (a == "--chat-template") chat_tmpl = next("--chat-template");
        else if (a == "--set") {
            const std::string kv = next("--set");
            const size_t eq = kv.find('=');
            if (eq == std::string::npos || eq == 0) {
                std::fprintf(stderr, "rad-convert: --set wants KEY=VALUE, got '%s'\n", kv.c_str());
                return 2;
            }
            set_kv.emplace_back(kv.substr(0, eq), kv.substr(eq + 1));
        }
        else if (a == "--max-tok")   {
            max_tok = num("--max-tok", 1, INT64_MAX);
            max_tok_given = true;
        }
        else if (a == "--max-ctx")   max_ctx = num("--max-ctx", 0, INT64_MAX);
        else if (a == "--max-seqs")  max_seqs = num("--max-seqs", 1, INT32_MAX);
        else if (a == "--max-spec")  { max_spec = (int)num("--max-spec", 0, INT32_MAX);
                                       max_spec_given = true; }
        else if (a == "--draft-model") draft_dir = next("--draft-model");
        else if (a == "--both-drafters") both_drafters = true;
        else if (a == "--add-vision") {
            const char* path = next("--add-vision");
            if (!*path || !vision_base.empty()) {
                RAD_ERR("--add-vision takes one nonempty base container path");
                return 2;
            }
            vision_base = path;
        }
        else if (a == "--replace-draft") {
            const char* path = next("--replace-draft");
            if (!*path || !replace_draft_base.empty()) {
                RAD_ERR("--replace-draft takes one nonempty base container path");
                return 2;
            }
            replace_draft_base = path;
        }
        else if (a == "--plan-only") plan_only = true;
        else if (a == "--gen-max-pixels") gen_max_pixels = num("--gen-max-pixels", 0, INT64_MAX);
        else if (a == "--gen-max-frames") gen_max_frames = num("--gen-max-frames", 0, INT64_MAX);
        else if (a == "--resume")    resume_mode = 1;
        else if (a == "--no-resume") resume_mode = -1;
        else if (a == "--checkpoint-at") checkpoint_at = num("--checkpoint-at", 1, INT64_MAX);
        else if (a == "--sources")   sources_path = next("--sources");
        else if (a == "--dump-f32") {
            const std::string v = next("--dump-f32");
            const size_t c = v.find(':');
            if (c == std::string::npos || c == 0 || c + 1 == v.size()) {
                std::fprintf(stderr, "rad-convert: --dump-f32 wants SPEC:OUT, got '%s'\n",
                             v.c_str());
                return 2;
            }
            dump_spec = v.substr(0, c);
            dump_out = v.substr(c + 1);
        }
        else if (a == "--report")    report_n = (int)num("--report", 0, INT32_MAX);
        else if (a == "--no-error")  no_error = true;
        else if (a == "--reuse") {
            const std::string r = next("--reuse");
            if (reuse_path.empty()) reuse_path = r;
            else reuse_more.push_back(r);
        }
        else if (a == "--reuse-only") reuse_only = true;
        else if (a == "--changed")   changed_path = next("--changed");
        else if (a == "--lora")      lora_paths.push_back(next("--lora"));
        else if (a == "--lora-strength") {
            const char* v = next("--lora-strength");
            char* end = nullptr;
            lora_strength = std::strtod(v, &end);
            if (!end || *end || end == v) {
                std::fprintf(stderr, "rad-convert: --lora-strength wants a number, got '%s'\n",
                             v);
                return 2;
            }
        }
        else if (a == "--lora-map")  lora_map = next("--lora-map");
        else if (a == "--in-place")  in_place = true;
        else if (a == "--defer")     defer.push_back(next("--defer"));
        else if (a == "--replace")   replace.push_back(next("--replace"));
        else if (a == "--cpu")       force_cpu = true;
        else if (a == "--large-f32-bytes")
            large_f32_bytes = num("--large-f32-bytes", 1, INT64_MAX);
        else if (a == "--gpus") {
            for (const std::string& d : rad_split_list(next("--gpus")))
                gpus.push_back((int)rad_flag_int("rad-convert", "--gpus", d.c_str(), 0, 1023));
        }
        else if (a == "--gpu-workers") gpu_workers = (int)num("--gpu-workers", 1, 1023);
        else if (a == "--kv-cache-dtype") {
            const std::string v = next("--kv-cache-dtype");
            if (v == "i8")        kv_dtype = RAD_I8;
            else if (v == "bf16") kv_dtype = RAD_BF16;
            else if (v == "i6r")  kv_dtype = RAD_I6R;
            else if (v == "i4r")  kv_dtype = RAD_I4R;
            else { std::fprintf(stderr, "rad-convert: --kv-cache-dtype takes bf16, i8, i6r "
                                                         "or i4r, not '%s'\n", v.c_str());
                                    return 2; }
        }
        else if (a == "-v" || a == "--verbose") { verbose = true; log_set_level(Log::Debug); }
        else if (!a.empty() && a[0] == '-') {
            std::fprintf(stderr, "rad-convert: unrecognised argument '%s'. Try --help.\n",
                         a.c_str());
            return 2;
        } else if (in.empty()) in = a;
        else { std::fprintf(stderr, "rad-convert: more than one input given\n"); return 2; }
    }

    if (!vision_base.empty()) {
        if (in.empty() || out.empty() || in_place || list_quant || !reuse_path.empty() ||
            !reuse_more.empty() || reuse_only || !recipe_files.empty() || !quant_flags.empty() ||
            !set_kv.empty() || !expert_stats.empty() || !widths_path.empty() || !rows_dir.empty() ||
            !arch_override.empty() || !tokjson.empty() ||
            !tokjson2.empty() || !chat_tmpl.empty() || !add_files.empty() || !draft_dir.empty() ||
            both_drafters ||
            !imat_path.empty() || !lora_paths.empty() || !lora_map.empty() || lora_strength != 1.0 ||
            !changed_path.empty() || !gpus.empty() || !defer.empty() || !replace.empty() ||
            !sources_path.empty() || !dump_spec.empty() || resume_mode != 0 || checkpoint_at >= 0 ||
            no_error || force_cpu || max_tok_given || max_ctx != 0 || max_seqs != 256 ||
            max_spec_given || kv_dtype != RAD_DT_INVALID || report_n != 20 ||
            gen_max_pixels != 0 || gen_max_frames != 0) {
            RAD_ERR("--add-vision needs an input, a new -o path, and only its supported options "
                    "(see --help)");
            return 2;
        }
        const int rc = rad_add_vision(vision_base, in, config_dir, out, home, hierarchy,
                                             plan_only);
        if (rc < 0) RAD_ERR("--add-vision: %s", rad_strerror(rc));
        return rc < 0 ? 1 : 0;
    }
    if (!replace_draft_base.empty()) {
        if (in.empty() || out.empty() || recipe_files.size() > 1 || in_place || list_quant ||
            !reuse_path.empty() || !reuse_more.empty() || reuse_only || !quant_flags.empty() ||
            !set_kv.empty() || !expert_stats.empty() || !widths_path.empty() || !rows_dir.empty() ||
            !arch_override.empty() ||
            !tokjson.empty() || !tokjson2.empty() || !chat_tmpl.empty() || !add_files.empty() ||
            !draft_dir.empty() || both_drafters || !imat_path.empty() || !lora_paths.empty() || !lora_map.empty() ||
            lora_strength != 1.0 || !changed_path.empty() || !gpus.empty() || !defer.empty() ||
            !replace.empty() || !config_dir.empty() || !sources_path.empty() || !dump_spec.empty() ||
            resume_mode != 0 || checkpoint_at >= 0 || no_error || force_cpu || max_tok_given ||
            max_ctx != 0 || max_seqs != 256 || max_spec_given || kv_dtype != RAD_DT_INVALID ||
            report_n != 20 || gen_max_pixels != 0 || gen_max_frames != 0) {
            RAD_ERR("--replace-draft needs <draft_dir>, a new -o path, at most one --recipe, "
                    "and only its supported options (see --help)");
            return 2;
        }
        const std::string rfile = recipe_files.empty() ? std::string() : recipe_files[0];
        const int rc = rad_replace_draft(replace_draft_base, in, rfile, out, home, hierarchy,
                                         plan_only);
        if (rc < 0) RAD_ERR("--replace-draft: %s", rad_strerror(rc));
        return rc < 0 ? 1 : 0;
    }

    /* ---------------------------------------------------------------- --list-quantizers */
    if (list_quant) {
        Registry& reg = rad_tools_registry();
        if (rad_load_quantizers(reg, home) < 0) return 1;
        for (const auto& qr : reg.quantizers()) {
            if (!qr.info) continue;
            std::printf("%s  (%s)\n    %s\n", qr.info->name, qr.plugin.c_str(), qr.info->doc);
            for (int k = 0; k < qr.info->n_options; ++k) {
                const RadQuantOption& o = qr.info->options[k];
                std::printf("    %-12s %-4s %s%s%s\n", o.key,
                            o.type == RAD_P_INT ? "int" : o.type == RAD_P_F64 ? "num" : "str",
                            o.doc ? o.doc : "", o.deflt ? "  [default " : "",
                            o.deflt ? (std::string(o.deflt) + "]").c_str() : "");
            }
        }
        std::printf("%s  (rad-convert)\n    the numbers the checkpoint ships, in another spelling: "
                    "an imported integer grid or an FP8 weight with a scale per row or per tensor\n"
                    "    codes        str  uN: a symmetric grid's codes unsigned, under a zero "
                    "point of 2^(N-1)\n"
                    "    zero         str  the zero plane's dtype (u4, u8)\n"
                    "    scale        str  the scale plane's dtype (f16, bf16, f32), rounded to "
                    "nearest\n"
                    "    block        str  RxC: an FP8 scale per row or per tensor repeated over "
                    "this block grid\n", kImportRule);
        return 0;
    }

    {
        std::unordered_set<int> listed;
        for (int g : gpus)
            if (!listed.insert(g).second) {
                std::fprintf(stderr, "rad-convert: --gpus lists card %d more than once\n", g);
                return 2;
            }
    }
    if (gpu_workers) {
        if (gpus.empty()) {
            std::fprintf(stderr, "rad-convert: --gpu-workers needs --gpus\n"); return 2;
        }
        if ((size_t)gpu_workers > gpus.size()) {
            std::fprintf(stderr,
                         "rad-convert: --gpu-workers %d exceeds the %zu card(s) in --gpus\n",
                         gpu_workers, gpus.size());
            return 2;
        }
#ifdef _OPENMP
        if (gpu_workers >= omp_get_max_threads()) {
            std::fprintf(stderr, "rad-convert: --gpu-workers must leave at least one of the %d "
                                 "OpenMP workers for host jobs\n", omp_get_max_threads());
            return 2;
        }
#else
        std::fprintf(stderr, "rad-convert: --gpu-workers needs an OpenMP build\n"); return 2;
#endif
    }
    if (reuse_only && (reuse_path.empty() || in_place)) {
        std::fprintf(stderr, "rad-convert: --reuse-only needs --reuse without --in-place\n");
        return 2;
    }
    if (!changed_path.empty() && (reuse_path.empty() || in_place)) {
        std::fprintf(stderr, "rad-convert: --changed says which weights not to copy from the "
                             "container --reuse names, and needs --reuse without --in-place (a "
                             "weight cannot be replaced in place)\n");
        return 2;
    }
    if (!lora_paths.empty() && in_place) {
        std::fprintf(stderr, "rad-convert: --lora merges into the source, whose weights "
                             "--in-place copies from --reuse unchanged; convert to a new file\n");
        return 2;
    }
    if (!lora_map.empty() && lora_paths.empty()) {
        std::fprintf(stderr, "rad-convert: --lora-map renames the modules --lora merges; give "
                             "a --lora to go with it\n");
        return 2;
    }
    if (in_place) {
        if (reuse_path.empty()) {
            std::fprintf(stderr, "rad-convert: --in-place extends the container --reuse names\n");
            return 2;
        }
        if (out.empty()) out = reuse_path;
    }
    if (!replace.empty() && !in_place) {
        std::fprintf(stderr, "rad-convert: --replace names weights --in-place writes again; a "
                             "conversion to a new file writes every changed weight anyway\n");
        return 2;
    }
    if (in.empty() || out.empty()) { usage(); return 2; }
    /* The output is opened with O_TRUNC, so it must not resolve to any mmapped/read input file
     * (except --reuse when --in-place is explicitly requested). */
    {
        struct stat so{};
        const bool out_exists = ::stat(out.c_str(), &so) == 0;
        auto same_file = [&](const std::string& p) -> bool {
            if (!out_exists || p.empty()) return false;
            struct stat sr{};
            return ::stat(p.c_str(), &sr) == 0 && so.st_dev == sr.st_dev && so.st_ino == sr.st_ino;
        };
        if (!reuse_path.empty()) {
            const bool same = same_file(reuse_path);
            if (same != in_place) {
                std::fprintf(stderr, in_place
                    ? "rad-convert: --in-place writes the --reuse container itself; -o names another\n"
                    : "rad-convert: -o is the --reuse container, and writing it would truncate the "
                      "file its weights are read from. Pass --in-place to extend it instead\n");
                return 2;
            }
        }
        if (same_file(in)) {
            std::fprintf(stderr, "rad-convert: -o resolves to the input file '%s'; refusing to "
                                 "truncate it in place\n", in.c_str());
            return 2;
        }
        for (const std::string& p : reuse_more)
            if (same_file(p)) {
                std::fprintf(stderr, "rad-convert: -o resolves to --reuse file '%s'\n", p.c_str());
                return 2;
            }
        for (const std::string& p : add_files)
            if (same_file(p)) {
                std::fprintf(stderr, "rad-convert: -o resolves to --add file '%s'\n", p.c_str());
                return 2;
            }
        for (const std::string& p : lora_paths)
            if (same_file(p)) {
                std::fprintf(stderr, "rad-convert: -o resolves to --lora file '%s'\n", p.c_str());
                return 2;
            }
        if (same_file(imat_path)) {
            std::fprintf(stderr, "rad-convert: -o resolves to --imatrix file '%s'\n",
                         imat_path.c_str());
            return 2;
        }
    }

    /* ---------------------------------------------------------------- the recipe */
    Recipe recipe;
    {
        std::string why;
        for (const std::string& q : quant_flags)
            if (recipe.add_flag(q, &why) < 0) { RAD_ERR("%s", why.c_str()); return 2; }
        for (const std::string& rf : recipe_files) {
            std::string text;
            if (!read_file_bytes(rf, &text)) {
                RAD_ERR("--recipe %s: cannot read it", rf.c_str());
                return 2;
            }
            if (recipe.add_text(text, rf, &why) < 0) { RAD_ERR("%s", why.c_str()); return 2; }
        }
    }

    /* ---------------------------------------------------------------- source */
    Checkpoint ck;
    if (!config_dir.empty()) ck.set_meta_dir(config_dir);
    /* A Laya checkpoint as laya's own loader downloads it carries no config.json of its own, only
     * encoder/config.json beside rl_agent_config.json: the geometry is the encoder's, the
     * architecture laya (laya_metadata reads the rest). */
    struct stat in_st{};
    const bool laya_dir = config_dir.empty() && stat(in.c_str(), &in_st) == 0 &&
                          S_ISDIR(in_st.st_mode) && !file_exists(in + "/config.json") &&
                          file_exists(in + "/rl_agent_config.json") &&
                          file_exists(in + "/encoder/config.json");
    if (laya_dir) ck.set_meta_dir(in + "/encoder");
    /* The metadata keys the plugin reads, for the report of a GGUF's unread keys below. */
    static std::set<std::string> meta_reads;
    meta_record_reads(&meta_reads);
    if (!reuse_path.empty() && !in_place) ck.set_allow_missing_shards(true);
    if (ck.open(in) < 0) return 1;
    if (!ck.missing_shards().empty())
        RAD_INFO("--reuse: %zu shard(s) absent from %s; untouched weights will be copied from %s",
                 ck.missing_shards().size(), in.c_str(), reuse_path.c_str());
    if (laya_dir) ck.meta().arch = "laya";
    for (const std::string& f : add_files) {
        if (ck.add_file(f) < 0) return 1;
        RAD_INFO("added    %s", f.c_str());
    }
    MetaOwn& meta = ck.meta();
    /* Merge the drafter before declare: the architecture plugin declares a draft block only if
     * `draft.architectures` is present. */
    if (!draft_dir.empty()) {
        if (ck.add_draft(draft_dir, "draft.") < 0) return 1;
        RAD_INFO("drafter  %s (%s)", draft_dir.c_str(),
                 rad_meta_gets(&meta.m, "draft.architectures", "?"));
    }
    if (!arch_override.empty()) meta.arch = arch_override;
    /* --set is applied last, so it overrides the checkpoint's and drafter's config. Declare here
     * and in the engine both read RadModelMeta from the container header, so the value holds for
     * both. */
    for (const auto& kv : set_kv) meta.set(kv.first, kv.second);
    if (const char* dt = meta.get("decision.type"); dt && !std::strcmp(dt, "clef") &&
                                                     clef_metadata(in, config_dir, ck, meta) < 0)
        return 1;
    if (const char* dt = meta.get("decision.type"); dt && !std::strcmp(dt, "readout") &&
                                                     readout_metadata(in, config_dir, ck, meta) < 0)
        return 1;
    if (const char* dt = meta.get("decision.type");
        (meta.arch == "laya" || (dt && !std::strcmp(dt, "laya"))) &&
        laya_metadata(in, config_dir, meta, &tokjson) < 0)
        return 1;
    if (const char* dt = meta.get("decision.type"); dt && !std::strcmp(dt, "hsdecide") &&
                                                     hsdecide_metadata(in, config_dir, meta) < 0)
        return 1;
    /* Re-apply explicit --set overrides after decision-model loaders so CLI flags always win. */
    for (const auto& kv : set_kv) meta.set(kv.first, kv.second);
    /* f16 to bf16 rounds, so it is a recipe's rule (spec §4.4). Every Laya checkpoint needs the
     * same rules, so they follow any the caller gave, and the container records them with the
     * rest. */
    if (meta.arch == "laya") {
        std::string why;
        if (recipe.add_text(kLayaBf16, "laya's f16 to bf16 (built in)", &why) < 0) {
            RAD_ERR("%s", why.c_str());
            return 1;
        }
    }
    /* The quantisation descriptor (which selects the plugin pair) is derived from
     * quantization_config, so a --set of it re-derives the descriptor. E.g. a bf16 checkpoint
     * whose recipe writes Qwen's block fp8 targets qwen35_fp8 by setting what that release
     * states. */
    for (const auto& kv : set_kv)
        if (kv.first.starts_with("quantization_config.")) {
            meta.quant = quant_descriptor(meta);
            meta.finish();
            break;
        }

    /* The --reuse container, read with pread, never through its mapping. */
    RadFile reuse;
    if (!reuse_path.empty() && reuse.open(reuse_path.c_str()) != RAD_OK) return 1;
    /* Further --reuse containers supply only weights the first lacks or holds converted otherwise:
     * a container assembled from several converts (a mixed-precision recipe). With --in-place the
     * first is the container extended and the others supply the planes of weights written past
     * its end. */
    std::deque<RadFile> reuse_extra;
    for (const std::string& r : reuse_more) {
        reuse_extra.emplace_back();
        if (reuse_extra.back().open(r.c_str()) != RAD_OK) return 1;
    }
    /* --changed lists the checkpoint tensors that differ from the --reuse container's source
     * (e.g. a partial fine-tune). --reuse matches on how a weight was converted, not on its
     * source bytes, so without the list it would copy the stale weights. */
    std::unordered_set<std::string> changed, changed_read;
    if (!changed_path.empty()) {
        std::ifstream cf(changed_path);
        if (!cf) { RAD_ERR("--changed %s: cannot read it", changed_path.c_str()); return 1; }
        std::string line;
        while (std::getline(cf, line)) {
            const size_t a = line.find_first_not_of(" \t\r");
            const size_t z = line.find_last_not_of(" \t\r");
            if (a == std::string::npos || line[a] == '#') continue;
            changed.insert(line.substr(a, z - a + 1));
        }
        if (changed.empty()) {
            RAD_ERR("--changed %s names no tensor", changed_path.c_str());
            return 1;
        }
    }
    /* Adapters merge before anything reads the source, and a merged tensor joins the changed set:
     * --reuse matches a weight by how it was converted, not by its source bytes. */
    for (const std::string& lp : lora_paths) {
        std::vector<std::string> merged;
        if (ck.add_lora(lp, lora_strength, &merged,
                        lora_map.empty() ? nullptr : &lora_map) < 0)
            return 1;
        for (std::string& m : merged) changed.insert(std::move(m));
    }
    /* --in-place inherits the container's radiance.* keys (the convert-time choices its weights
     * were made under), except `radiance.encoder`, which this run derives. Preserve the original
     * integer/double value types in inherited_kv so writing back does not turn typed keys into
     * strings. */
    int inherited = 0;
    std::unordered_map<std::string, RadFileKV> inherited_kv;
    if (in_place) {
        for (int64_t i = 0; i < reuse.meta_count(); ++i) {
            const RadFileKV& kv = reuse.meta_at(i);
            const std::string k = reuse.str(kv.key);
            if (!k.starts_with("radiance.") || k == "radiance.encoder" || meta.has(k)) continue;
            std::string v;
            if (kv.type == RAD_P_STR)       v = reuse.str(kv.v.s);
            else if (kv.type == RAD_P_INT)  { v = fmt("%lld", (long long)kv.v.i); inherited_kv[k] = kv; }
            else                            { v = fmt("%.17g", kv.v.f);           inherited_kv[k] = kv; }
            meta.kv(k, v);
            ++inherited;
        }
    }
    /* Always re-publish: the merges above may have moved the strings finish() pointed at. */
    meta.finish();
    if (inherited)
        RAD_INFO("--in-place: %d radiance.* key(s) carried over from %s", inherited,
                 reuse_path.c_str());
    if (reuse.is_open() && std::string(reuse.str(reuse.header().arch_id)) != meta.arch) {
        RAD_ERR("--reuse %s is a '%s' container and this run writes '%s'.", reuse_path.c_str(),
                reuse.str(reuse.header().arch_id), meta.arch.c_str());
        return 1;
    }

    RAD_INFO("source   %s (%zu tensors)", ck.path().c_str(), ck.tensors().size());
    RAD_INFO("arch     %s%s%s", meta.m.arch_id, meta.quant.empty() ? "" : ", quant ",
             meta.quant.c_str());

    /* ---------------------------------------------------------------- plugins */
    LoadedPlugins plugins;
    const bool imported = ck.imports() != Checkpoint::Import::None;
    if (!ck.import_refusal().empty())
        RAD_ERR("quantisation '%s' cannot be imported: %s", meta.quant.c_str(),
                ck.import_refusal().c_str());
    /* --cpu: no card list reaches the quantiser plugins, so none enables its device path and every
     * rule, gpu=1 or not, runs the host loop. */
    if (force_cpu) {
        gpus.clear();
        RAD_INFO("--cpu: quantisers run on the host; cards ignored");
    }
    if (rad_tools_load_plugins(home, hierarchy, meta.arch, meta.quant, &plugins, imported) < 0) {
        RAD_ERR("rad-convert runs the architecture plugin's declare: its name map says which "
                "checkpoint tensors make each weight, and the kernels it resolves are what the "
                "recipe is checked against");
        return 1;
    }
    /* An imported quantisation, or block fp8 served by a family that claims no descriptor for it,
     * is recorded as the descriptor of the plugin serving it; the engine selects by exact match,
     * and each weight states its own encoding. */
    if (!plugins.arch_plugin.empty() && plugins.arch_quant != meta.quant) {
        meta.quant = plugins.arch_quant;
        meta.finish();
    }
    Registry& reg = rad_tools_registry();
    /* Filter device kernel plugins to one target GPU when cards are present (preferring --gpus,
     * else the first discrete GPU, else the first non-host GPU), so sibling device plugins built
     * for other architectures (e.g. libr2d alongside libr4d) cannot mix bands during declare. */
    {
        int code_dev = -1;
        if (!gpus.empty()) {
            RadDeviceProps dp{};
            if (rad_dev_props(gpus.front(), &dp) == RAD_OK && !dp.is_host_backend)
                code_dev = gpus.front();
        } else {
            const int nd = rad_dev_count();
            int first_non_host = -1;
            for (int i = 0; i < nd; ++i) {
                RadDeviceProps dp{};
                if (rad_dev_props(i, &dp) < 0 || dp.is_host_backend) continue;
                if (first_non_host < 0) first_non_host = i;
                if (!dev_integrated(i)) { code_dev = i; break; }
            }
            if (code_dev < 0) code_dev = first_non_host;
        }
        if (code_dev >= 0) reg.set_code_device(code_dev);
    }
    if (!gpus.empty()) {
        /* Every quantiser plugin that runs on a card is handed the list (rad_quant.h,
         * RadQuantDevicesFn); a plugin without the hook stays on the host. */
        int taken = 0;
        for (const Plugin& p : reg.plugins()) {
            if (p.kind != RAD_PLUGIN_QUANT || !p.handle) continue;
            const auto fn = (RadQuantDevicesFn)dlsym(p.handle, "rad_quant_devices");
            if (!fn) continue;
            const int st = fn(gpus.data(), (int)gpus.size());
            if (st == RAD_E_UNSUPPORTED) continue;
            if (st < 0) {
                RAD_ERR("--gpus: quantiser plugin '%s' refuses the list: %s", p.name.c_str(),
                        rad_strerror(st));
                return 2;
            }
            ++taken;
        }
        if (!taken) {
            RAD_ERR("--gpus: no quantiser plugin loaded here has a device path (a build without "
                    "ROCm has none)");
            return 2;
        }
    }
    std::deque<CompiledRule> compiled;
    /* A `rank:LO-HI` rule orders the model's experts the way a served model routes them: the
     * radiance-expert-stats JSON's per-layer decode shares, summed per expert -- the operator's
     * "busiest N" and "coldest M" are places in that order, and one expert keeps one width in
     * every layer, so a rate's cohort count is the same count in every layer (serve wants it
     * even; the plan prints what each range decides). */
    bool rank_rules = false;
    for (const RecipeRule& r : recipe.rules())
        if (is_rank_pattern(r.pattern)) rank_rules = true;
    if (rank_rules && expert_stats.empty()) {
        RAD_ERR("the recipe has rank: rules; --expert-stats FILE gives the order they rank in");
        return 2;
    }
    if (!expert_stats.empty()) {
        std::vector<RadFileProfile> prof;
        int32_t n_trunk = -1;
        if (xs_profile_load(expert_stats, &prof, &n_trunk) < 0) return 2;   /* names the file */
        if (!rank_rules) RAD_WARN("--expert-stats is given but the recipe has no rank: rules");
        /* The drafter's layers are not the trunk's traffic, and every expert of the model is
         * in the order the rules cut: what has no rank takes the fallback, which is the
         * HIGHER rate when the ranges price down. */
        int32_t best = -1;
        const size_t n_exp = meta.m.n_expert > 0 ? (size_t)meta.m.n_expert : 0;
        const int64_t n_rank = recipe.set_ranks_from_traffic(prof, n_trunk, n_exp, &best);
        RAD_INFO("ranks    %lld expert(s) by %s, busiest first%s", (long long)n_rank,
                 expert_stats.c_str(), best >= 0 ? fmt(", rank 1 is expert %d", best).c_str() : "");
    }

    std::map<const RecipeRule*, const CompiledRule*> by_rule;
    std::map<const RecipeRule*, ImportForm> import_forms;
    for (const RecipeRule& r : recipe.rules()) {
        std::string why;
        /* rad-convert's own rule: the numbers a checkpoint ships in another spelling
         * (ckpt_import_form) instead of a quantiser's. */
        if (r.quantizer == kImportRule) {
            ImportForm f;
            if (ckpt_import_form_parse(r.options, &f, &why) < 0) {
                RAD_ERR("%s: %s", r.origin.c_str(), why.c_str());
                return 2;
            }
            import_forms[&r] = f;
            continue;
        }
        compiled.emplace_back();
        if (compiled.back().build(r, reg, &why) < 0) { RAD_ERR("%s", why.c_str()); return 2; }
        by_rule[&r] = &compiled.back();
    }
    if (!recipe.empty()) RAD_INFO("recipe   %zu rule(s)", recipe.rules().size());

    ImatrixFile im;
    if (!imat_path.empty() && im.open(imat_path) < 0) return 1;

    if (both_drafters && draft_dir.empty()) {
        RAD_ERR("--both-drafters requires --draft-model");
        return 2;
    }

    /* ---------------------------------------------------------------- declare */
    std::vector<RadParam> convert_opts;
    if (both_drafters) {
        RadParam opt{};
        opt.key = "both-drafters";
        opt.kind = RAD_P_INT;
        opt.ival = 1;
        convert_opts.push_back(opt);
    }
    if (!convert_opts.empty()) {
        meta.m.options = convert_opts.data();
        meta.m.n_options = (int)convert_opts.size();
    }
    RadBuildCtx ctx{};
    ctx.rank = 0;
    ctx.world_size = 1;
    ctx.max_tok = max_tok;
    /* The context bound is a declare input: an architecture whose graph depends on it (e.g.
     * Qwen3.8-Flash-Next's QSA, dense up to its indexer budget) may refuse some values. */
    ctx.max_seqs = max_seqs;
    ctx.max_ctx = max_ctx > 0 ? max_ctx : meta.m.n_ctx_train;
    ctx.gen_max_pixels = gen_max_pixels;
    ctx.gen_max_frames = gen_max_frames;
    ctx.scope = "";
    RadArchProbe probe{};
    (void)rad_tools_probe(plugins, meta.m, &probe, gen_max_pixels, 0, gen_max_frames);
    /* Non-zero on purpose: the container carries every weight any deployment may need, including
     * the draft head. A drafter trained for one fixed depth reports it via rad_arch_probe, which
     * replaces the default but not a depth the command line states. */
    if (!max_spec_given && probe.draft_depth > 0 && probe.draft_depth_fixed) {
        max_spec = probe.draft_depth;
        RAD_INFO("declaring at max_spec %d, the only depth this drafter serves", max_spec);
    }
    ctx.max_spec = max_spec;
    /* A generator sizes its passes itself (RadArchProbe::gen_rows) and may refuse a smaller one;
     * declare at that size unless the command line names one. */
    if (!max_tok_given && probe.gen_rows > ctx.max_tok) ctx.max_tok = probe.gen_rows;
    /* Likewise declare the encoders, the vision tower at the engine's default patch bound. A
     * checkpoint states one either way round: a flat `vision_config.patch_size`, or only the
     * per-width tables with `vision_config.image_size` above them (Unlimited-OCR's DeepEncoder,
     * whose widths each carry their own patch_size). Either means its weights are here to map,
     * and the plugin declares the encoder only when `max_enc_patches` leaves it a whole view. */
    if (rad_meta_geti(&meta.m, "vision_config.patch_size", 0) > 0 ||
        rad_meta_geti(&meta.m, "vision_config.image_size", 0) > 0) {
        ctx.max_enc_patches = 16384;
        if (probe.enc_merge > 1) ctx.max_enc_patches -= ctx.max_enc_patches % probe.enc_merge;
    }
    ctx.max_audio_frames = probe.audio_frames > 0 ? probe.audio_frames : 0;

    ExpertWidths expert_widths;
    CalibRowFiles row_files;
    {
        std::string why;
        if (!widths_path.empty() && expert_widths.load(widths_path, &why) != RAD_OK) {
            RAD_ERR("--expert-widths %s", why.c_str());
            return 2;
        }
        if (!rows_dir.empty() && row_files.open(rows_dir, &why) != RAD_OK) {
            RAD_ERR("--calib-rows %s", why.c_str());
            return 2;
        }
    }
    const double relu2_clamp = rad_meta_getf(&meta.m, "squared_relu_tanh_clamp_scale", 0.0);

    /* Each weight's planned encoding, answered to declare via rad_weight_encoding: the recipe's
     * when a rule matches, else the checkpoint's own when trivial, or a --reuse container's entry
     * when its checkpoint shard was skipped. Answers are memoised, except not-found names, which
     * declare may map later. */
    std::map<std::string, Logical> logical;
    auto norm_calib_opts = [](std::string_view s) {
        std::string out;
        out.reserve(s.size());
        size_t pos = 0;
        while (pos <= s.size()) {
            const size_t comma = s.find(',', pos);
            const std::string_view tok =
                comma == std::string_view::npos ? s.substr(pos) : s.substr(pos, comma - pos);
            if (!out.empty()) out.push_back(',');
            if (tok.size() > 6 && tok.substr(0, 6) == "calib=") out += "calib=*";
            else out.append(tok.data(), tok.size());
            if (comma == std::string_view::npos) break;
            pos = comma + 1;
        }
        return out;
    };
    auto plan_weight = [&](const std::string& name, const Program& prog, bool optional,
                           Logical** out) -> int {
        auto it = logical.find(name);
        if (it != logical.end()) { *out = &it->second; return it->second.status; }
        CkptWeight cw;
        std::string why;
        int rc = ckpt_resolve(ck, prog, name, optional, &cw, &why);
        if (rc == RAD_E_NOTFOUND && reuse.is_open() && !ck.missing_shards().empty()) {
            const RadNameMap* nm_hit = nullptr;
            for (const auto& nm : prog.name_map)
                if (nm.declared && name == nm.declared) { nm_hit = &nm; break; }
            const RadFileEntry* re = nm_hit ? reuse.find(name) : nullptr;
            if (re) {
                bool is_changed = false;
                if (!changed.empty())
                    for (int k = 0; k < nm_hit->n_src; ++k)
                        if (nm_hit->src[k] && changed.count(nm_hit->src[k])) {
                            changed_read.insert(nm_hit->src[k]);
                            is_changed = true;
                        }
                if (!is_changed) {
                    Logical L;
                    L.reused_stub = true;
                    L.reuse_entry = re;
                    L.enc = reuse.encoding(*re);
                    L.src.name = name;
                    L.src.rank = re->rank;
                    for (uint32_t i = 0; i < RAD_MAX_RANK; ++i) L.src.shape[i] = re->shape[i];
                    rad_enc_view(L.src.rank, L.src.shape, &L.src.rows, &L.src.cols);
                    L.src.imported = true;
                    if (const RecipeRule* r = recipe.match(name)) {
                        const std::string rq = reuse.str(re->quantizer);
                        const std::string ro = reuse.str(re->options);
                        if (r->quantizer != rq ||
                            norm_calib_opts(r->options_text()) != norm_calib_opts(ro)) {
                            L.status = RAD_E_NOTFOUND;
                            L.why = "checkpoint shard is absent, and recipe rule '" + r->quantizer +
                                    " " + r->options_text() + "' does not match --reuse entry '" +
                                    rq + " " + ro + "'";
                        } else {
                            L.rule = by_rule[r];
                        }
                    }
                    auto ins = logical.emplace(name, std::move(L)).first;
                    *out = &ins->second;
                    return ins->second.status;
                }
            }
        }
        if (rc == RAD_E_NOTFOUND) return rc;
        int unit_dim = 0;
        const int64_t units = expert_widths.of(name, &unit_dim);
        if (rc >= 0 && units > 0) rc = ckpt_narrow(&cw, unit_dim, units, &why);
        Logical L;
        L.src = std::move(cw);
        const RecipeRule* r = rc < 0 ? nullptr : recipe.match(name);
        if (rc < 0) {
            L.status = rc;
            L.why = why;
        } else if (r && r->quantizer == kImportRule && L.src.full) {
            L.status = RAD_E_UNSUPPORTED;
            L.why = r->origin + " (import): " + L.src.why;
        } else if (r && r->quantizer == kImportRule) {
            std::string w2;
            const int st = ckpt_import_form(&L.src, import_forms[r], &w2);
            if (st == RAD_OK) {
                L.import_rule = r;
                L.enc = L.src.enc;
            } else if (st == RAD_E_UNSUPPORTED && (L.src.trivial || L.src.imported)) {
                L.enc = L.src.enc;        /* declined: a plain weight, kept as it is */
            } else {
                L.status = st;
                L.why = r->origin + " (import): " + w2;
            }
        } else if (r) {
            L.rule = by_rule[r];
            const RadQuantWeight qw = quant_weight(L, nullptr);
            const int st = L.rule->q->encoding(L.rule->params.data(), (int)L.rule->params.size(),
                                               &qw, &L.enc);
            if (st == RAD_E_UNSUPPORTED &&
                (L.src.trivial || (L.src.imported && !L.src.ggml_blocks))) {
                /* declined (e.g. a norm under a matrix pattern): keep as is. Not a GGUF block
                 * tensor: keeping its planes would hide that the rule did not apply. */
                L.rule = nullptr;
                L.enc = L.src.enc;
            } else if (st != RAD_OK) {
                L.status = st;
                L.why = r->origin + " (" + r->quantizer + ") refuses it: " + rad_strerror(st);
            } else if (!rad_enc_valid(&L.enc)) {
                L.status = RAD_E_FORMAT;
                L.why = r->quantizer + " answered with a malformed encoding";
            }
        } else if (!L.src.trivial && !L.src.imported) {
            L.status = RAD_E_UNSUPPORTED;
            L.why = "no recipe rule matches it, and its checkpoint form is not one the engine "
                    "serves as it is: " + L.src.why;
        } else {
            L.enc = L.src.enc;
        }
        auto ins = logical.emplace(name, std::move(L)).first;
        *out = &ins->second;
        return ins->second.status;
    };
    auto provide = [&](const std::string& name, const Program& prog, WeightSource* ws) -> int {
        Logical* L = nullptr;
        const int st = plan_weight(name, prog, false, &L);
        if (st != RAD_OK) return st;
        ws->enc = L->enc;
        ws->rank = L->src.rank;
        for (int i = 0; i < RAD_MAX_RANK; ++i) ws->shape[i] = L->src.shape[i];
        return RAD_OK;
    };
    auto planning_errors = [&]() {
        int n = 0;
        for (const auto& [name, L] : logical)
            if (L.status != RAD_OK) {
                RAD_ERR("  '%s': %s", name.c_str(), L.why.c_str());
                ++n;
            }
        return n;
    };

    /* Ops resolved in no domain: nothing has checked their weights' planned encoding. Device-only
     * holes are placement options, not refusals. */
    auto dead_ops = [](const Program& p) {
        size_t n = 0;
        for (size_t i = 1; i < p.ops.size(); ++i) {
            /* Never handed to the plugin, so never issued (core/build/startup.cpp): an optional
             * probe that did not resolve falls back to the ops declared beside it. */
            if (p.ops[i].lora_declined || p.ops[i].optional_declined) continue;
            bool any = false;
            for (const Band& bd : p.ops[i].bands)
                for (int d = 0; d < RAD_N_DOMAINS && !any; ++d) if (bd.dom[d]) any = true;
            if (!any) ++n;
        }
        return n;
    };
    /* The KV cache width is a serve-time choice the container does not record; only the kernels
     * differ (an int8-cache attention may have no bf16 form). Without --kv-cache-dtype, check
     * against the first width at which every op resolves, else report the one with fewest holes. */
    const std::vector<int> widths = kv_dtype != RAD_DT_INVALID
                                        ? std::vector<int>{ kv_dtype }
                                        : std::vector<int>{ RAD_BF16, RAD_I8 };
    auto width_name = [](int dt) {
        return dt == RAD_I8 ? "i8" : dt == RAD_I6R ? "i6r" : dt == RAD_I4R ? "i4r" : "bf16";
    };
    Program prog;
    size_t dead = 0;
    for (size_t k = 0; k < widths.size(); ++k) {
        Program trial;
        ctx.kv_dtype = widths[k];
        if (rad_tools_declare(plugins, meta.m, ctx, &trial, {}, nullptr, provide,
                              /*instances=*/false) < 0) {
            if (planning_errors())
                RAD_ERR("the weights above could not be planned, and declare saw each of them as "
                        "the plain dtype it was declared at -- fix those first");
            return 1;
        }
        const size_t d = dead_ops(trial);
        if (k > 0 && d == 0)
            RAD_INFO("checked at --kv-cache-dtype %s: at %s, %zu op(s) have no kernel",
                     width_name(widths[k]), width_name(widths[0]), dead);
        if (k == 0 || d < dead) { prog = std::move(trial); dead = d; }
        if (dead == 0) break;
    }
    if (plan_only) {
        /* What a card must hold at this bound: the arena a step-sized buffer plan asks for, its
         * fixed part (the buffers every step carries at one size), and the largest kernel scratch.
         * Printed before the dead-op check below: the arena does not depend on which kernels
         * resolve, and a host-only build may resolve fewer of them than a card's libraries. */
        printf("declared at max_tok %lld: activation arena %.2f GiB (%.2f GiB fixed), scratch "
               "%.2f GiB\n",
               (long long)prog.ctx.max_tok, (double)prog.arena_bytes / (1LL << 30),
               (double)prog.arena_fixed_bytes / (1LL << 30),
               (double)prog.scratch_bytes / (1LL << 30));
    }
    if (dead) {
        RAD_ERR("%zu op(s) resolved to no kernel in any domain at --kv-cache-dtype %s, so nothing "
                "can read the weights they take:", dead, width_name(prog.ctx.kv_dtype));
        for (const auto& m : prog.misses) RAD_ERR("    %s", m.line().c_str());
        return 1;
    }

    /* A trellis whose last run is short: the host kernels read it, so every op resolved, and no
     * card's do. The run is the recipe's choice (tcq_rows), and the quantisers take hours. */
    {
        std::map<std::string, std::string> cut;   /* the weight, why */
        for (const Program::Miss& m : prog.misses) {
            if (m.domain != RAD_DOMAIN_DEVICE || m.index <= 0 ||
                (size_t)m.index >= prog.ops.size()) continue;
            const OpInfo& op = prog.ops[(size_t)m.index];
            if (op.lora_declined || op.optional_declined) continue;
            long long parts = 1;
            (void)op.base.get_i("parts", &parts);
            for (const rad_weight h : op.weights) {
                if (h == 0 || h >= prog.weights.size() || !prog.weights[h].enc_known) continue;
                const WeightInfo& w = prog.weights[h];
                const auto it = logical.find(w.source);
                if (it == logical.end()) continue;
                const std::string why =
                    trellis_run_refusal(w.enc, it->second.src.rows, parts);
                /* Only where it is what a device row answered (weight_refusal). */
                if (!why.empty() && m.why.find(why) != std::string::npos) cut.emplace(w.source, why);
            }
        }
        if (!cut.empty()) {
            std::string list;
            size_t n = 0;
            for (const auto& [name, why] : cut)
                if (n++ < 4) list += fmt("%s'%s': %s", n > 1 ? "; " : "", name.c_str(), why.c_str());
            RAD_WARN("no card kernel loaded here reads %zu weight(s) as this recipe stores them, "
                     "only the host's do: %s%s. Set tcq_rows= in their rules if a card is to serve "
                     "the container", cut.size(), list.c_str(), cut.size() > 4 ? "; ..." : "");
        }
    }

    /* ---------------------------------------------------------------- the plan */
    /* Every logical weight a declaration takes, once, with the group the declarations give it. */
    int bad = 0;
    for (size_t h = 1; h < prog.weights.size(); ++h) {
        const WeightInfo& w = prog.weights[h];
        Logical* L = nullptr;
        const int st = plan_weight(w.source, prog, w.decl.optional != 0, &L);
        if (st == RAD_E_NOTFOUND && w.decl.optional) continue;
        if (st == RAD_E_NOTFOUND) {
            CkptWeight cw;
            std::string why;
            (void)ckpt_resolve(ck, prog, w.source, false, &cw, &why);
            RAD_ERR("'%s' is declared over '%s': %s", w.name.c_str(), w.source.c_str(),
                    why.c_str());
            ++bad;
            continue;
        }
        if (st != RAD_OK) continue;             /* named below, with the others */
        const RadWeightGroup& g = w.decl.group;
        if (!L->declared) {
            L->declared = true;
            L->layer = g.layer;
            L->expert = g.expert;
            L->slot = g.slot;
            L->first_decl = w.name;
        } else if (L->layer != g.layer || L->expert != g.expert || L->slot != g.slot) {
            RAD_ERR("'%s' and '%s' both take '%s' and put it in different movement groups "
                    "((%d, %d, %d) and (%d, %d, %d)); a weight is stored once",
                    L->first_decl.c_str(), w.name.c_str(), w.source.c_str(), L->layer, L->expert,
                    L->slot, g.layer, g.expert, g.slot);
            ++bad;
        }
        /* The encoding declare chose kernels for must be the one written. */
        if (!w.enc_known || !rad_enc_equal(&w.enc, &L->enc)) {
            RAD_ERR("'%s' was declared over an encoding of '%s' other than the one planned for "
                    "it", w.name.c_str(), w.source.c_str());
            ++bad;
        }
    }
    bad += planning_errors();
    if (bad) return 1;

    std::vector<Logical*> plan;
    for (auto& [name, L] : logical)
        if (L.declared && L.status == RAD_OK) plan.push_back(&L);
    std::sort(plan.begin(), plan.end(), plan_less);

    /* The checkpoint tensors no planned weight reads. Only declared weights are written, so a
     * tower or head the plugin does not recognise is left out without an error; this says so. The
     * quantisation tensors beside a read one (`X.weight_scale` beside `X.weight`) count as read. */
    {
        auto stem = [](const std::string& n) { return n.substr(0, n.rfind('.')); };
        std::unordered_set<std::string> read, stems;
        for (const RadNameMap& nm : prog.name_map) {
            const auto it = nm.declared ? logical.find(nm.declared) : logical.end();
            if (it == logical.end() || !it->second.declared || it->second.status != RAD_OK)
                continue;
            for (int k = 0; k < nm.n_src; ++k)
                if (nm.src[k]) { read.insert(nm.src[k]); stems.insert(stem(nm.src[k])); }
        }
        std::vector<std::string> unread;
        for (const SrcTensor& t : ck.tensors())
            if (!read.count(t.name) && !(stems.count(stem(t.name)) && beside_a_weight(t.name, ck)))
                unread.push_back(t.name);
        if (!unread.empty()) {
            std::string list;
            for (size_t i = 0; i < unread.size() && i < 8; ++i) list += (i ? ", " : "") + unread[i];
            RAD_WARN("%zu of %zu checkpoint tensors are read by no declared weight and are not "
                     "written: %s%s", unread.size(), ck.tensors().size(), list.c_str(),
                     unread.size() > 8 ? ", ..." : "");
        }
        /* A family without a drafter, or a drafter of a form its plugin does not take, would
         * otherwise give a container without the one that was asked for. */
        if (!draft_dir.empty() &&
            std::none_of(read.begin(), read.end(),
                         [](const std::string& n) { return n.starts_with("draft."); })) {
            RAD_ERR("the '%s' plugin declares nothing of the drafter %s (%s), so the container would "
                    "not hold it; convert without --draft-model", meta.arch.c_str(),
                    draft_dir.c_str(), rad_meta_gets(&meta.m, "draft.architectures", "?"));
            return 1;
        }
    }

    /* --expert-widths: which units each narrowed pair keeps, read from its second matrix. Before
     * anything is written, so a width too small for its expert is named here. */
    if (!widths_path.empty()) {
        std::vector<std::pair<Logical*, Logical*>> pairs;       /* first and second matrix */
        size_t unused = 0;
        for (const auto& [at, w] : expert_widths.width) {
            const auto up = logical.find(expert_weight(at.first, at.second, 0));
            const auto dn = logical.find(expert_weight(at.first, at.second, 1));
            if (up == logical.end() && dn == logical.end()) { ++unused; continue; }
            if (up == logical.end() || dn == logical.end() || !up->second.declared ||
                !dn->second.declared) {
                RAD_ERR("--expert-widths: '%s' expert %lld is declared without one of its matrices",
                        at.first.c_str(), (long long)at.second);
                return 1;
            }
            pairs.push_back({ &up->second, &dn->second });
        }
        if (unused) {
            RAD_ERR("--expert-widths %s: %zu line(s) name an expert this model does not declare",
                    widths_path.c_str(), unused);
            return 1;
        }
        int64_t n_bad = 0, live = 0, kept = 0, whole = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : n_bad, live, kept, whole)
#endif
        for (size_t i = 0; i < pairs.size(); ++i) {
            CkptWeight &up = pairs[i].first->src, &dn = pairs[i].second->src;
            auto keep = std::make_shared<std::vector<int32_t>>();
            std::string why;
            int64_t n = 0;
            if (up.full->rows != dn.full->cols) why = "'" + up.name + "' and '" + dn.name +
                                                      "' do not hold the same units";
            else if (expert_live_units(*dn.full, dn.cols, keep.get(), &n, &why) == RAD_OK) {
                live += n;
                kept += dn.cols;
                whole += dn.full->cols;
                up.keep = dn.keep = keep;
                continue;
            }
            if (++n_bad <= 4) RAD_ERR("--expert-widths: %s", why.c_str());
        }
        if (n_bad) {
            RAD_ERR("--expert-widths %s: %lld expert(s) cannot be stored as asked",
                    widths_path.c_str(), (long long)n_bad);
            return 1;
        }
        RAD_INFO("widths   %zu expert(s): %lld of %lld hidden units are live, %lld stored "
                 "(%.2f%%)", pairs.size(), (long long)live, (long long)whole, (long long)kept,
                 100.0 * (double)kept / (double)std::max<int64_t>(whole, 1));
    }

    {
        /* A `cast` rule re-types a weight and changes none of its values; counting it with the
         * quantisers' made every recipe that casts a router or a bias report it as quantised. */
        int64_t n_q = 0, n_cast = 0, n_kept = 0, n_imp = 0;
        std::set<std::string> cast_to;
        for (const Logical* L : plan) {
            if (!L->rule) { (L->src.imported ? n_imp : n_kept)++; continue; }
            if (!is_cast_rule(L->rule)) { ++n_q; continue; }
            ++n_cast;
            for (size_t i = 0; i < L->rule->keys.size() && i < L->rule->vals.size(); ++i)
                if (L->rule->keys[i] == "dtype") cast_to.insert(L->rule->vals[i]);
        }
        std::string casts;
        for (const std::string& d : cast_to) casts += (casts.empty() ? "" : ", ") + d;
        RAD_INFO("plan     %zu weight(s): %lld quantised by the recipe, %s%lld kept as the "
                 "checkpoint holds them%s", plan.size(), (long long)n_q,
                 n_cast ? fmt("%lld cast by the recipe (to %s), ", (long long)n_cast,
                              casts.c_str()).c_str() : "",
                 (long long)n_kept,
                 n_imp ? fmt(", %lld imported from its packed codes", (long long)n_imp).c_str()
                       : "");
        for (const auto& c : compiled) {
            int64_t n = 0;
            for (const Logical* L : plan) if (L->rule == &c) ++n;
            if (n == 0) {
                RAD_WARN("%s: rule '%s %s' matches no weight", c.rule->origin.c_str(),
                         c.rule->pattern.c_str(), c.rule->quantizer.c_str());
                continue;
            }
            if (!is_rank_pattern(c.rule->pattern)) continue;
            /* What a rank range decides, in experts: the operator weighing the rates wants
             * these numbers, and serve's parity contract wants each rate's count even. */
            std::set<long long> experts;
            for (const auto& [name, L] : logical)
                if (L.declared && L.status == RAD_OK && L.rule == &c &&
                    recipe_rank_expert(name) >= 0)
                    experts.insert(recipe_rank_expert(name));
            RAD_INFO("plan     '%s' decides %zu expert(s) at %s", c.rule->pattern.c_str(),
                     experts.size(), c.rule->quantizer.c_str());
            if (experts.size() % 2)
                RAD_WARN("'%s' decides an odd expert count: a rate is served as two equal "
                         "tables unless the model runs four classes (ff_lo4); move the range's "
                         "end unless it does", c.rule->pattern.c_str());
        }
        /* What the model's experts ended up at, by rate and by layer: serve's parity contract
         * wants each layer's rate cohorts even, so the layer is part of the count -- a set of
         * expert ids over the whole model would let a uniform draft stage's 512 hide the
         * trunk's 384-at-u4. A rate is the width, not the quantiser family: two rules of one
         * family at different code widths are two rates the layer serves separately (a
         * mixed-rate MoE), and keying by the family alone printed the ERNIE keeper as
         * "512 gptq". */
        {
            std::map<std::string, std::map<int, std::set<long long>>> per_layer;
            for (const auto& [name, L] : logical) {
                if (!L.declared || L.status != RAD_OK) continue;
                const long long e = recipe_rank_expert(name);
                if (e < 0) continue;
                std::string key = L.rule ? L.rule->rule->quantizer : std::string("kept");
                if (L.rule)
                    for (const auto& [k, v] : L.rule->rule->options)
                        if (k == "codes") { key += " codes=" + v; break; }
                /* The layer from the declaration: re-reading it from the name with sscanf would
                 * collapse any prefix it does not spell (draft.blk.*) into -1. */
                per_layer[key][L.layer].insert(e);
            }
            std::string line;
            for (const auto& [rate, layers] : per_layer) {
                /* One entry per distinct per-layer count: 43 layers at 128, 3 at 512. */
                std::map<size_t, int> cohorts;
                for (const auto& [layer, es] : layers) cohorts[es.size()]++;
                for (const auto& [n, layers_at] : cohorts) {
                    if (!line.empty()) line += ", ";
                    line += std::to_string(n) + " " + rate + " in " +
                            std::to_string(layers_at) + " layer(s)";
                }
            }
            if (!line.empty()) RAD_INFO("plan     experts by rate: %s", line.c_str());
        }
        /* The import rules: what each re-expressed, and every scale its dtype rounded. */
        for (const auto& [r, f] : import_forms) {
            int64_t n = 0, n_round = 0, rounded = 0;
            double max_rel = 0;
            for (const Logical* L : plan) {
                if (L->import_rule != r) continue;
                ++n;
                if (L->src.rounded) ++n_round;
                rounded += L->src.rounded;
                max_rel = std::max(max_rel, L->src.max_rel);
            }
            if (n == 0)
                RAD_WARN("%s: rule '%s %s' re-expresses no weight", r->origin.c_str(),
                         r->pattern.c_str(), r->quantizer.c_str());
            else if (rounded == 0)
                RAD_INFO("import   %s: %lld weight(s) re-expressed, every shipped value exact",
                         r->origin.c_str(), (long long)n);
            else
                RAD_INFO("import   %s: %lld weight(s) re-expressed; %lld scale(s) of %lld of them "
                         "rounded to %s, largest relative change %.3e", r->origin.c_str(),
                         (long long)n, (long long)rounded, (long long)n_round,
                         rad_dtype_name(f.scale), max_rel);
        }
    }

    /* ---------------------------------------------------------------- --sources, --dump-f32 */
    if (!sources_path.empty()) {
        std::ofstream so(sources_path);
        if (!so) { RAD_ERR("--sources %s: cannot write it", sources_path.c_str()); return 1; }
        auto jstr = [](const std::string& x) {
            std::string o = "\"";
            for (unsigned char ch : x) {
                if (ch == '"' || ch == '\\') { o += '\\'; o += (char)ch; }
                else if (ch == '\b') o += "\\b";
                else if (ch == '\f') o += "\\f";
                else if (ch == '\n') o += "\\n";
                else if (ch == '\r') o += "\\r";
                else if (ch == '\t') o += "\\t";
                else if (ch < 0x20) {
                    char esc[8];
                    std::snprintf(esc, sizeof esc, "\\u%04x", (unsigned)ch);
                    o += esc;
                } else {
                    o += (char)ch;
                }
            }
            return o + "\"";
        };
        auto jshape = [](const std::vector<int64_t>& sh) {
            std::string o = "[";
            for (size_t i = 0; i < sh.size(); ++i) o += (i ? "," : "") + std::to_string(sh[i]);
            return o + "]";
        };
        auto jtensors = [&](const std::vector<const SrcTensor*>& v) {
            std::string o = "[";
            for (size_t i = 0; i < v.size(); ++i) {
                o += i ? "," : "";
                o += v[i] ? "{\"name\":" + jstr(v[i]->name) + ",\"tensor\":" +
                                jstr(ckpt_tensor_of(*v[i])) + ",\"dtype\":" +
                                jstr(v[i]->rad_dtype == RAD_DT_INVALID
                                         ? std::string("ggml") + std::to_string(v[i]->ggml)
                                         : std::string(rad_dtype_name(v[i]->rad_dtype))) +
                                ",\"shape\":" + jshape(v[i]->shape) + "}"
                          : "null";
            }
            return o + "]";
        };
        for (const Logical* L : plan) {
            const CkptWeight& c = L->src;
            std::vector<int64_t> sh(c.shape, c.shape + c.rank);
            const std::string how = L->rule ? L->rule->rule->quantizer + " " +
                                                  L->rule->rule->options_text()
                                  : L->import_rule ? std::string(kImportRule) + " " +
                                                         L->import_rule->options_text()
                                  : c.imported ? "imported" : "as is";
            so << "{\"name\":" << jstr(c.name) << ",\"shape\":" << jshape(sh)
               << ",\"rows\":" << c.rows << ",\"cols\":" << c.cols << ",\"encoding\":"
               << jstr(enc_name(L->enc)) << ",\"stored\":" << jstr(how)
               << ",\"form\":" << jstr(!c.derived.empty() ? "derived" : c.trivial ? "trivial"
                                        : c.imported ? "imported" : "other")
               << ",\"concat_dim\":" << c.concat_dim << ",\"pieces\":" << jtensors(c.pieces)
               << ",\"scales\":" << jtensors(c.scales) << ",\"layer\":" << L->layer
               << ",\"expert\":" << L->expert << "}\n";
        }
        so.close();
        if (!so) { RAD_ERR("--sources %s: write failed", sources_path.c_str()); return 1; }
        RAD_INFO("--sources: %zu weight(s) written to %s", plan.size(), sources_path.c_str());
    }
    if (!dump_spec.empty()) {
        std::ifstream sf(dump_spec);
        FILE* of = std::fopen(dump_out.c_str(), "wb");
        if (!sf || !of) {
            RAD_ERR("--dump-f32 %s:%s: cannot read the one or write the other", dump_spec.c_str(),
                    dump_out.c_str());
            if (of) std::fclose(of);
            return 1;
        }
        std::string nm;
        int64_t r0 = 0, nr = 0, n_req = 0, n_val = 0;
        std::vector<float> buf;
        while (sf >> nm >> r0 >> nr) {
            auto it = logical.find(nm);
            if (it == logical.end() || it->second.status != RAD_OK) {
                RAD_ERR("--dump-f32: '%s' is not a planned weight", nm.c_str());
                std::fclose(of);
                return 1;
            }
            const CkptWeight& c = it->second.src;
            const uint64_t max_elems =
                std::min<uint64_t>((uint64_t)SIZE_MAX / sizeof(float), (uint64_t)INT64_MAX);
            if (r0 < 0 || nr < 0 || r0 > c.rows || nr > c.rows - r0 ||
                (c.cols > 0 && (uint64_t)nr > max_elems / (uint64_t)c.cols)) {
                RAD_ERR("--dump-f32: '%s' rows [%lld, +%lld) out of range (rows=%lld)",
                        nm.c_str(), (long long)r0, (long long)nr, (long long)c.rows);
                std::fclose(of);
                return 1;
            }
            buf.resize((size_t)(nr * c.cols));
            std::string why;
            if (ckpt_rows_f32(c, r0, nr, buf.data(), &why) != RAD_OK) {
                RAD_ERR("--dump-f32: '%s' rows [%lld, %lld): %s", nm.c_str(), (long long)r0,
                        (long long)(r0 + nr), why.c_str());
                std::fclose(of);
                return 1;
            }
            if (std::fwrite(buf.data(), sizeof(float), buf.size(), of) != buf.size()) {
                RAD_ERR("--dump-f32 %s: write failed", dump_out.c_str());
                std::fclose(of);
                return 1;
            }
            ++n_req;
            n_val += (int64_t)buf.size();
        }
        if (std::fclose(of) != 0) {
            RAD_ERR("--dump-f32 %s: write failed", dump_out.c_str());
            return 1;
        }
        RAD_INFO("--dump-f32: %lld request(s), %lld value(s) to %s", (long long)n_req,
                 (long long)n_val, dump_out.c_str());
    }

    if (plan_only) {
        int64_t bytes = 0;
        for (const Logical* L : plan) {
            int64_t b = 0;
            for (int k = 0; k < L->enc.n_planes; ++k)
                b += rad_enc_plane_bytes(&L->enc.plane[k], L->src.rows, L->src.cols);
            bytes += b;
            if (verbose)
                RAD_DEBUG("  %-52s %-34s %10s  %s%s%s", L->src.name.c_str(),
                          enc_name(L->enc).c_str(), humanb(b).c_str(),
                          L->rule ? L->rule->rule->quantizer.c_str()
                                  : L->import_rule ? kImportRule : "as is",
                          L->rule || L->import_rule ? " " : "",
                          L->rule ? L->rule->rule->options_text().c_str()
                                  : L->import_rule ? L->import_rule->options_text().c_str() : "");
        }
        RAD_INFO("--plan-only: about %s would be written; nothing was written to %s.",
                 humanb(bytes).c_str(), out.c_str());
        return 0;
    }

    /* ---------------------------------------------------------------- write */
    /* Resume when a journal is beside the output. A journal with a killed write means begin() must
     * not truncate the planes it already holds; --no-resume opts out, --resume demands it. */
    const std::string jpath = journal_path(out);
    const bool jfile = file_exists(jpath);
    bool resuming = !in_place && resume_mode != -1 && jfile;
    if (resume_mode == 1 && !jfile && !in_place) {
        RAD_ERR("--resume: no journal at %s; the write is not resumable", jpath.c_str());
        return 1;
    }
    std::string jfp;
    std::set<std::string> jdone;
    RadWriter w;
    if ((in_place ? w.begin_append(out.c_str(), reuse)
                  : resuming ? w.begin_resume(out.c_str()) : w.begin(out.c_str())) < 0)
        return 1;

    w.set_arch(meta.arch);
    /* An extended container keeps its name; this run's checkpoint need not be its original. */
    w.set_model_name(in_place ? std::string(reuse.str(reuse.header().model_name))
                              : (meta.name.empty() ? meta.arch : meta.name));
    w.set_quant(meta.quant);
    w.set_recipe(in_place && recipe.empty() ? std::string(reuse.str(reuse.header().recipe))
                                            : recipe.text());
    /* Record the checkpoint as its last two path components (a Hugging Face repository id), not
     * a machine-local path. */
    std::string ck_id = ck.path();
    while (ck_id.size() > 1 && ck_id.back() == '/') ck_id.pop_back();
    if (const size_t a = ck_id.find_last_of('/'); a != std::string::npos && a > 0)
        if (const size_t b = ck_id.find_last_of('/', a - 1); b != std::string::npos)
            ck_id.erase(0, b + 1);
    w.set_created_by(in_place
        ? fmt("%s; extended in place by rad-convert " __DATE__ " from %s",
              reuse.str(reuse.header().created_by), ck_id.c_str())
        : fmt("rad-convert " __DATE__ " from %s", ck_id.c_str()));

    w.meta_i("n_layers",       meta.m.n_layers);
    w.meta_i("n_embd",         meta.m.n_embd);
    w.meta_i("n_head",         meta.m.n_head);
    w.meta_i("n_head_kv",      meta.m.n_head_kv);
    w.meta_i("head_dim",       meta.m.head_dim);
    w.meta_i("n_ff",           meta.m.n_ff);
    w.meta_i("n_vocab",        meta.m.n_vocab);
    w.meta_i("n_ctx_train",    meta.m.n_ctx_train);
    w.meta_i("n_expert",       meta.m.n_expert);
    w.meta_i("n_expert_used",  meta.m.n_expert_used);
    w.meta_i("n_expert_shared",meta.m.n_expert_shared);
    w.meta_f("rms_eps",        meta.m.rms_eps);
    w.meta_f("rope_theta",     meta.m.rope_theta);
    for (int i = 0; i < meta.m.n_kv; ++i) {
        const char* key = meta.m.kv_key[i];
        const auto it = inherited_kv.find(key);
        if (it != inherited_kv.end() && it->second.type == RAD_P_INT)
            w.meta_i(key, it->second.v.i);
        else if (it != inherited_kv.end() && it->second.type == RAD_KV_F64)
            w.meta_f(key, it->second.v.f);
        else
            w.meta_s(key, meta.m.kv_val[i]);
    }
    /* The encoders the container carries, by name (vision, audio or both); `--mm-max-patches auto`
     * keys on this. */
    {
        std::string enc;
        if (prog.encoder.modalities != 0) enc = prog.encoder_name;
        if (prog.audio_encoder.modalities != 0)
            enc += (enc.empty() ? "" : ",") + prog.audio_encoder_name;
        if (!enc.empty()) w.meta_s("radiance.encoder", enc.c_str());
    }

    /* ---------------------------------------------------------------- the weights
     *
     * All weights are added first in plan order, which fixes their plane offsets; plane writes are
     * then pwrites at their own offsets in any order, so writing is parallel (a Flash-Next
     * checkpoint is 49152 expert slices of a few MB each).
     *
     * Small weights run one per thread, in plan order (roughly file order); nested parallelism is
     * off, so a quantiser's OpenMP region stays on its calling thread. Large weights (n-gram
     * table, lm_head, attention linears) run afterwards one at a time (two with --gpus), with
     * decode, quantise and error each parallel over rows. */
#ifdef _OPENMP
    omp_set_max_active_levels(1);
#endif
    constexpr int64_t kChunk = kQuantBandBytes;     /* copies and joins move this much at once */
    const int64_t kSmall = large_f32_bytes;         /* f32 bytes one thread quantises alone
                                                     * (--large-f32-bytes); an MoE tensor is much
                                                     * wider than the default */

    struct Job {
        Logical*            L = nullptr;
        int64_t             idx = -1;
        const RadFileEntry* re = nullptr;   /* copied from a --reuse container */
        RadFile*            rf = nullptr;   /* that container */
        int64_t             bytes = 0;      /* its planes */
    };
    std::vector<Job> jobs;
    jobs.reserve(plan.size());
    int64_t reused_inplace = 0, n_inplace = 0, n_changed = 0, n_deferred = 0;
    std::vector<int64_t> defer_hits(defer.size(), 0);
    std::vector<int64_t> replace_hits(replace.size(), 0);
    int64_t n_replaced = 0, replaced_dead = 0;

    /* What the writer is told of a logical weight. */
    auto weight_of = [&](const Logical& L) {
        RadWriter::Weight ww;
        ww.name = L.src.name;
        const RecipeRule* rr = L.rule ? L.rule->rule : L.import_rule;
        if (rr) {
            ww.quantizer = rr->quantizer;
            ww.options = rr->options_text();
        } else if (L.reused_stub && L.reuse_entry) {
            ww.quantizer = reuse.str(L.reuse_entry->quantizer);
            ww.options = reuse.str(L.reuse_entry->options);
        }
        ww.enc = L.enc;
        ww.rank = L.src.rank;
        for (uint32_t i = 0; i < RAD_MAX_RANK; ++i) ww.shape[i] = L.src.shape[i];
        ww.layer = L.layer;
        ww.expert = L.expert;
        ww.slot = L.slot;
        return ww;
    };
    /* Whether container R holds `ww` as entry `e` with the planes this run would write: the same
     * encoding, quantiser, options and shape, and for an expert the same place in its layer. */
    auto held_same = [&](const RadFile& R, const RadFileEntry& e, const RadWriter::Weight& ww,
                         bool norm_calib = true) {
        const bool expert = ww.expert >= 0 || e.expert >= 0;
        const std::string_view cur_opt = R.str(e.options);
        const bool opts_same = norm_calib
            ? norm_calib_opts(ww.options) == norm_calib_opts(cur_opt)
            : ww.options == cur_opt;
        bool same = rad_enc_equal(&R.encoding(e), &ww.enc) && ww.quantizer == R.str(e.quantizer) &&
                    opts_same && e.rank == ww.rank &&
                    (!expert || (e.layer == ww.layer && e.expert == ww.expert &&
                                 e.slot == ww.slot));
        for (uint32_t i = 0; same && i < RAD_MAX_RANK; ++i)
            if (e.shape[i] != ww.shape[i]) same = false;
        return same;
    };
    auto replace_names = [&](const std::string& name) {
        for (const std::string& g : replace)
            if (recipe_glob(g.c_str(), name.c_str())) return true;
        return false;
    };
    /* The layers whose experts --replace writes again: a layer is kept whole or written whole, so
     * the ones whose rule did not change move with the ones whose did, their planes copied. */
    std::unordered_set<int32_t> moved_layers;
    if (in_place && !replace.empty())
        for (const Logical* Lp : plan) {
            if (Lp->expert < 0) continue;
            const RadWriter::Weight ww = weight_of(*Lp);
            const RadFileEntry* re = reuse.find(ww.name);
            if (re && replace_names(ww.name) && !held_same(reuse, *re, ww, false))
                moved_layers.insert(ww.layer);
        }
    int64_t n_moved = 0, moved_bytes = 0;
    /* Written past the end of an --in-place container from another --reuse container's planes. */
    int64_t n_from_other = 0, other_bytes = 0;
    /* Whether `a` and `b` are written as the same bytes: the same checkpoint tensors read the same
     * way into the same encoding, kept as they are or cast (which reads nothing but the values).
     * A tied output head and the embedding table are: the head reads the table. A quantiser that
     * may read the name (a Hessian, an imatrix row) is never taken as giving the same bytes. */
    auto same_bytes = [](const Logical& a, const Logical& b) {
        const CkptWeight &x = a.src, &y = b.src;
        if (a.expert >= 0 || b.expert >= 0 || x.pieces.empty()) return false;
        const auto cast = [](const CompiledRule* r) { return is_cast_rule(r); };
        const bool kept = !a.rule && !b.rule;
        const bool cast_alike = cast(a.rule) && cast(b.rule) && a.rule->keys == b.rule->keys &&
                                a.rule->vals == b.rule->vals;
        if ((!kept && !cast_alike) || a.import_rule != b.import_rule ||
            !rad_enc_equal(&a.enc, &b.enc))
            return false;
        if (x.pieces != y.pieces || x.scales != y.scales || x.levels != y.levels ||
            x.concat_dim != y.concat_dim || x.rank != y.rank || x.rows != y.rows ||
            x.cols != y.cols || x.imported != y.imported || x.ggml_blocks != y.ggml_blocks ||
            x.padded != y.padded)
            return false;
        for (uint32_t i = 0; i < RAD_MAX_RANK; ++i)
            if (x.shape[i] != y.shape[i]) return false;
        /* Values computed at resolve, or laid out from tables of their own: not compared. */
        return !(x.paro || y.paro || x.wnorm || y.wnorm || !x.derived.empty() || !y.derived.empty());
    };
    /* Weights reserved with planes of their own, which a later one may share; and the pairs that
     * do (the sharer, the weight it shares). */
    std::vector<std::pair<const Logical*, int64_t>> own_planes;
    std::vector<std::pair<Logical*, const Logical*>> sharers;
    int64_t shared_bytes = 0;

    for (Logical* Lp : plan) {
        Logical& L = *Lp;
        RadWriter::Weight ww = weight_of(L);
        int64_t plane_total = 0;
        for (int k = 0; k < L.enc.n_planes; ++k)
            plane_total += rad_enc_plane_bytes(&L.enc.plane[k], L.src.rows, L.src.cols);

        /* --- Deferred: left for a later --in-place run, unless the container being extended holds
         * it already. Its checkpoint tensors are not read. */
        {
            bool hit = false;
            for (size_t d = 0; d < defer.size(); ++d)
                if (recipe_glob(defer[d].c_str(), ww.name.c_str())) { ++defer_hits[d]; hit = true; }
            if (hit && !(in_place && reuse.find(ww.name))) { ++n_deferred; continue; }
        }

        /* --- Reused: the same encoding, quantiser, options and shape in the --reuse container give
         * the same planes, assuming the same checkpoint (the operator's responsibility; neither
         * container records e.g. a Hessian's contents). */
        const RadFileEntry* re =
            L.reused_stub ? L.reuse_entry : (reuse.is_open() ? reuse.find(ww.name) : nullptr);
        const bool reads_changed =
            !L.reused_stub && !changed.empty() && ckpt_reads_any(L.src, changed, &changed_read);
        if (re && reads_changed) {
            re = nullptr;
            ++n_changed;
        }
        if (L.reused_stub && (!re || !held_same(reuse, *re, ww, true))) {
            RAD_ERR("'%s': source shard is absent and --reuse entry does not match declared "
                    "shape/encoding/group", ww.name.c_str());
            w.abort();
            return 1;
        }
        if (re) {
            bool rep = false;
            if (in_place) {
                /* --replace: the weight is written again past the end and the old planes are
                 * left behind. Every glob that matches counts, as --defer's do. */
                for (size_t d = 0; d < replace.size(); ++d)
                    if (recipe_glob(replace[d].c_str(), ww.name.c_str())) {
                        ++replace_hits[d];
                        rep = true;
                    }
            }
            /* The movement group is the declaration's either way (add_weight and add_existing
             * record ww's), so a plugin that regroups a weight still reuses its planes; only an
             * expert's layer, index and slot say where its planes sit in a stride table. */
            const bool same = held_same(reuse, *re, ww, !(in_place && rep));
            if (in_place) {
                if (!same && !rep) {
                    RAD_ERR("--in-place: '%s' is in %s as %s by '%s %s', and this run would write "
                            "it as %s by '%s %s'. Name it with --replace to write it again past "
                            "the end, or convert to a new file.", ww.name.c_str(),
                            reuse_path.c_str(),
                            enc_name(reuse.encoding(*re)).c_str(), reuse.str(re->quantizer),
                            reuse.str(re->options), enc_name(ww.enc).c_str(),
                            ww.quantizer.c_str(), ww.options.c_str());
                    w.abort();
                    return 1;
                }
                /* An unchanged expert of a layer that is written again goes with it: the same
                 * planes, copied past the end (the job below reads them from the container). */
                const bool moved = same && ww.expert >= 0 && moved_layers.count(ww.layer) != 0;
                if (same && !moved) {
                    ww.options = reuse.str(re->options);
                    if (w.add_existing(ww, reuse, *re) < 0) { w.abort(); return 1; }
                    reused_inplace += (int64_t)re->bytes;
                    ++n_inplace;
                    continue;
                }
                if (moved) { ++n_moved; moved_bytes += (int64_t)re->bytes; }
                else ++n_replaced;
                replaced_dead += (int64_t)re->bytes;
            }
            re = same ? re : nullptr;
        }
        RadFile* rf = re ? &reuse : nullptr;
        for (size_t x = 0; !re && !reads_changed && x < reuse_extra.size(); ++x) {
            RadFile& R = reuse_extra[x];
            const RadFileEntry* e = R.find(ww.name);
            if (!e) continue;
            if (held_same(R, *e, ww)) {
                re = e;
                rf = &R;
                if (in_place) { ++n_from_other; other_bytes += (int64_t)e->bytes; }
            }
        }
        if (re && rf) ww.options = rf->str(re->options);
        /* --- The same bytes as a weight reserved before it: one copy of the planes, named by
         * both entries. */
        if (!re && !in_place) {
            const std::pair<const Logical*, int64_t>* twin = nullptr;
            for (const auto& o : own_planes)
                if (same_bytes(*o.first, L)) { twin = &o; break; }
            if (twin) {
                if (w.add_same_as(ww, twin->second) < 0) { w.abort(); return 1; }
                sharers.emplace_back(Lp, twin->first);
                shared_bytes += plane_total;
                std::string from;
                for (const SrcTensor* t : L.src.pieces) from += (from.empty() ? "" : ", ") + t->name;
                RAD_INFO("'%s' is written as '%s' is, from the same checkpoint tensor (%s), so "
                         "the container holds those %s once and names them twice",
                         ww.name.c_str(), twin->first->src.name.c_str(), from.c_str(),
                         humanb(plane_total).c_str());
                continue;
            }
        }
        if (reuse_only && !re) {
            RAD_ERR("--reuse-only: no matching source for '%s'; refusing fresh conversion",
                    ww.name.c_str());
            w.abort();
            return 1;
        }
        const int64_t idx = w.add_weight(ww);
        if (idx < 0) { w.abort(); return 1; }
        jobs.push_back(Job{ Lp, idx, re, rf, plane_total });
        if (!re && !in_place && ww.expert < 0) own_planes.emplace_back(Lp, idx);
    }
    /* A --replace glob no weight of the container matches is a typo too. */
    for (size_t d = 0; d < replace.size(); ++d)
        if (!replace_hits[d]) {
            RAD_ERR("--replace %s matches no weight %s holds", replace[d].c_str(),
                    reuse_path.c_str());
            w.abort();
            return 1;
        }
    /* A --defer glob no weight matches is a typo; refuse it. */
    for (size_t d = 0; d < defer.size(); ++d)
        if (!defer_hits[d]) {
            RAD_ERR("--defer %s matches no weight of this conversion", defer[d].c_str());
            w.abort();
            return 1;
        }

    /* The journal fingerprint is validated/created right after w.seal() below so it binds the
     * sealed data_off and all weight-affecting CLI inputs (lora/imatrix/add/changed). */
    /* A --changed name no weight reads is a typo or an unconverted tensor; refuse it. */
    if (!changed.empty()) {
        std::vector<std::string> unread;
        for (const std::string& n : changed)
            if (!changed_read.count(n)) unread.push_back(n);
        if (!unread.empty()) {
            std::sort(unread.begin(), unread.end());
            RAD_ERR("the changed set (--changed and merged adapters) names %zu tensor(s) no "
                    "weight of this conversion reads, e.g. '%s'",
                    unread.size(), unread[0].c_str());
            w.abort();
            return 1;
        }
        RAD_INFO("--changed: %zu tensor(s) read by %lld weight(s), which are converted rather "
                 "than copied", changed.size(), (long long)n_changed);
    }

    /* ---------------------------------------------------------------- vocab */
    /* core/text interprets and serialises the declared chain; the writer places it and owns the
     * string blob holding token text. */
    struct WriterSink : StringSink {
        RadWriter* w;
        rad_stroff intern(std::string_view s) override { return w->intern_string(s); }
    } sink;
    sink.w = &w;

    VocabBuild vb;
    const bool use_post_processor_ids = uses_qwen3_embedding_tokenizer(meta.m) ||
                                        uses_modernbert_tokenizer(meta.m);
    if (!tokjson.empty()) {
        if (parse_tokenizer_json(tokjson.c_str(), vb, use_post_processor_ids) < 0) { w.abort(); return 1; }
    } else if (ck.is_gguf()) {
        /* GGUF has no declared chain, only the pre-tokeniser name llama.cpp derived by hashing the
         * original tokenizer.json. core/text reconstructs from the name where it can and refuses
         * otherwise (then pass --tokenizer). */
        if (vocab_from_gguf(ck.gguf(), vb) < 0) {
            RAD_ERR("pass --tokenizer <tokenizer.json> to bake the declared chain instead of the "
                    "one a pre-tokeniser name implies.");
            w.abort();
            return 1;
        }
    } else if (meta_textless(ck.meta().get("radiance.text"))) {
        RAD_INFO("vocab    none: the model reads no text");
        vocab_textless(vb);
    } else if (file_exists(ck.tok_dir() + "/tokenizer.json")) {
        const std::string tj = ck.tok_dir() + "/tokenizer.json";
        RAD_INFO("vocab    %s", tj.c_str());
        if (parse_tokenizer_json(tj.c_str(), vb, use_post_processor_ids) < 0) { w.abort(); return 1; }
    } else if (reuse.is_open() && reuse.vocab()) {
        RAD_INFO("vocab    copied from %s", reuse_path.c_str());
        if (vocab_deserialize(reuse.base(), (uint64_t)reuse.size(), reuse.vocab().h, vb) < 0) {
            w.abort();
            return 1;
        }
    } else {
        RAD_ERR("a safetensors checkpoint carries no vocab and there is no tokenizer.json beside "
                "it. Pass --tokenizer tokenizer.json.");
        w.abort();
        return 1;
    }
    /* The operator's template replaces whatever the checkpoint carried (or lacked), so a release
     * that ships none still bakes a container that serves /v1/chat/completions. */
    if (!chat_tmpl.empty() && read_chat_template_path(chat_tmpl.c_str(), vb) < 0) {
        w.abort();
        return 1;
    }
    /* Serialised at section offset 0; finish() rebases once the string blob is sized. */
    std::vector<uint8_t> vocab_blob;
    if (vocab_serialize(vb, sink, 0, vocab_blob) < 0) { w.abort(); return 1; }
    if (w.set_vocab_section(vocab_blob.data(), (int64_t)vocab_blob.size()) < 0) {
        w.abort();
        return 1;
    }
    if (!tokjson2.empty()) {
        VocabBuild vb2;
        RAD_INFO("vocab 2  %s", tokjson2.c_str());
        /* The second vocab's whole job is the specials the reference stack's encode() adds, and
         * T5-family tokenizer.json files state the rule only in post_processor (TemplateProcessing
         * `<Sequence> <SpecialToken </s>>`). Without use_post_processor_ids the flags are read but
         * the id is not, eos stays -1, and Tokenizer::encode(add_special) drops the trailing </s> --
         * Anima's LLMAdapter amplifies that one missing row into a ~50% conditioning divergence
         * encoder relies on seeing the trailing EOS token. Read the ids too. */
        if (parse_tokenizer_json(tokjson2.c_str(), vb2, /*use_post_processor_ids=*/true) < 0) {
            w.abort();
            return 1;
        }
        std::vector<uint8_t> blob2;
        if (vocab_serialize(vb2, sink, 0, blob2) < 0 ||
            w.set_aux_vocab_section(blob2.data(), (int64_t)blob2.size()) < 0) {
            w.abort();
            return 1;
        }
    } else if (reuse.is_open() && reuse.aux_vocab()) {
        VocabBuild vb2;
        std::vector<uint8_t> blob2;
        if (vocab_deserialize(reuse.base(), (uint64_t)reuse.size(), reuse.aux_vocab().h, vb2) < 0 ||
            vocab_serialize(vb2, sink, 0, blob2) < 0 ||
            w.set_aux_vocab_section(blob2.data(), (int64_t)blob2.size()) < 0) {
            w.abort();
            return 1;
        }
    }
    /* Every key of a GGUF is read by the reader, read by the plugin from the copy the reader
     * passes on, or named here, so a key the conversion has no use for is seen rather than
     * dropped unnoticed. (A key outside tokenizer.* is still kept in the container as stored.) */
    meta_record_reads(nullptr);
    if (ck.is_gguf()) {
        size_t n = 0;
        const std::string unread = ck.gguf().unread_summary(meta_reads, &n);
        if (n)
            RAD_INFO("%s: %zu metadata key(s) read by neither the reader nor the plugin: %s",
                     in.c_str(), n, log_sanitize(unread).c_str());
    }

    /* ---------------------------------------------------------------- expert profile */
    if (im.entries().size()) {
        /* Shares are normalised per layer, so experts are compared within a layer. */
        std::map<int, std::vector<std::pair<int, double>>> per_layer;
        for (const auto& e : im.entries()) {
            if (e.n_expert <= 1 || !e.counts) continue;
            const int32_t layer = layer_from_name(e.name);
            if (layer < 0) continue;
            for (int64_t x = 0; x < e.n_expert; ++x)
                per_layer[layer].emplace_back((int)x, im.count(e.name, x));
        }
        int64_t rows = 0;
        for (auto& [layer, v] : per_layer) {
            double tot = 0;
            for (auto& [e, cnt] : v) tot += cnt;
            if (tot <= 0) continue;
            for (auto& [e, cnt] : v) { w.add_profile(layer, e, (float)(cnt / tot)); ++rows; }
        }
        RAD_INFO("expert profile: %lld row(s) from %s", (long long)rows, imat_path.c_str());
        if (rows == 0)
            RAD_WARN("the imatrix carried no per-expert counts, so the planner will start cold. "
                     "A legacy-format imatrix cannot carry them at all.");
    }
    /* An extended container keeps the profile it had, unless this run brought its own. */
    if (in_place && imat_path.empty())
        for (int64_t i = 0; i < reuse.profile_count(); ++i) {
            const RadFileProfile& pr = reuse.profile()[i];
            w.add_profile(pr.layer, pr.expert, pr.share);
        }

    /* All tables are complete, so seal: the blob is then written in its final place rather than
     * spilled and copied at the end (RadWriter::seal). An extended container already writes in
     * place. */
    /* The count of calibrated weights that found no Hessian is only known after the write, but
     * a key added after seal() changes the layout and finish() discards the container. Reserve
     * it here and set its value below. */
    if (!in_place) w.meta_i("radiance.rtn-without-calib", 0);
    if (!in_place && w.seal() < 0) { w.abort(); return 1; }
    /* A run the machine stopped (a full disk, no memory, a card that failed) keeps the output and
     * its journal once the journal names a finished weight, as a killed run does. Any other failure
     * is the plan's: a corrected plan does not match the journal, so a fresh output is removed. */
    bool jrec = resuming;                          /* the journal can take records */
    std::atomic<bool> journaled{false};            /* this run added one */
    auto abort_write = [&](int st) {
        const bool keep = !in_place && (resuming || (journaled.load() &&
                          (st == RAD_E_IO || st == RAD_E_NOMEM || st == RAD_E_DEVICE)));
        if (keep) w.keep_for_resume();
        w.abort();
        if (keep) {
            RAD_ERR("%s and %s are kept: once the cause is gone, the same command continues after "
                    "the weights already written (--no-resume starts over)", out.c_str(),
                    jpath.c_str());
        } else if (!in_place) {
            ::unlink(out.c_str());
            ::unlink(jpath.c_str());
        }
    };
    if (!in_place) {
        std::vector<std::string> jnames, jencs;
        std::vector<int64_t> jbytes;
        for (const Job& j : jobs) {
            jnames.push_back(j.L->src.name);
            jbytes.push_back(j.bytes);
            jencs.push_back(enc_name(j.L->enc));
        }
        std::string extra_fp = "data_off=" + std::to_string(w.data_offset()) +
                               ";imat=" + imat_path + ";lmap=" + lora_map +
                               ";lstr=" + std::to_string(lora_strength) +
                               (both_drafters ? ";both_drafters=1" : "");
        if (!widths_path.empty()) {
            extra_fp += ";widths=";
            for (const auto& [at, u] : expert_widths.width)
                extra_fp += at.first + " " + std::to_string(at.second) + " " + std::to_string(u) + ",";
        }
        if (!rows_dir.empty()) extra_fp += ";rows=" + rows_dir + ":" + row_files.fingerprint();
        for (const auto& s : add_files) extra_fp += ";add=" + s;
        for (const auto& s : lora_paths) extra_fp += ";lora=" + s;
        std::vector<std::string> sorted_changed(changed.begin(), changed.end());
        std::sort(sorted_changed.begin(), sorted_changed.end());
        for (const auto& s : sorted_changed) extra_fp += ";chg=" + s;
        jfp = journal_fingerprint(in, out, recipe.text() + "\n" + extra_fp, jnames, jbytes, jencs);
        if (resuming) {
            std::string fp;
            if (!journal_read(jpath, &fp, &jdone) || fp != jfp) {
                RAD_ERR("%s: the journal does not describe this plan (fingerprint %s, wanted %s); "
                        "use --no-resume to write it from the start", jpath.c_str(), fp.c_str(),
                        jfp.c_str());
                w.abort();
                return 1;
            }
            RAD_INFO("resume   %zu weight(s) kept from the journal, the rest written",
                     jdone.size());
        } else {
            jrec = journal_reset(jpath, "RADJOURNAL 1 " + jfp + " " + out + "\n");
            if (!jrec)
                RAD_WARN("resume   cannot write %s; a kill will restart from the beginning",
                         jpath.c_str());
        }
        /* The layout is fixed, so the size is exact, and a disk that cannot hold it is known here
         * and not hours into the quantisers. Only a warning: a file system that compresses, or one
         * over a network, may hold more than it reports. A resumed file's own blocks count as
         * free. */
        struct statvfs fs{};
        struct stat st{};
        if (::statvfs(out.c_str(), &fs) == 0 && fs.f_blocks > 0 &&
            ::stat(out.c_str(), &st) == 0 && S_ISREG(st.st_mode)) {
            const uint64_t have = (uint64_t)fs.f_bavail * (uint64_t)fs.f_frsize +
                                  (uint64_t)st.st_blocks * 512u;
            if (w.file_bytes() > have)
                RAD_WARN("%s takes %s and its file system reports %s free for it: %s are missing",
                         out.c_str(), humanb((int64_t)w.file_bytes()).c_str(),
                         humanb((int64_t)have).c_str(),
                         humanb((int64_t)(w.file_bytes() - have)).c_str());
        }
    }

    std::atomic<int64_t> written{0}, reused{reused_inplace}, n_reused{n_inplace};

    /* Read `n` rows from `r0` of a checkpoint weight as f32, the rows split across threads. */
    auto rows_f32 = [](const CkptWeight& src, int64_t r0, int64_t n, float* out,
                       std::string* why) -> int {
        return for_row_pieces(n, true, why, [&](int64_t a, int64_t m, std::string* w1) {
            return ckpt_rows_f32(src, r0 + a, m, out + a * src.cols, w1);
        });
    };

    /* --calib-rows: a weight's own input, handed to every quantiser plugin that takes rows, for as
     * long as the weight is being quantised. */
    std::vector<RadQuantCalibRowsFn> row_takers;
    if (!rows_dir.empty()) {
        for (const Plugin& p : reg.plugins())
            if (p.kind == RAD_PLUGIN_QUANT && p.handle)
                if (const auto fn = (RadQuantCalibRowsFn)dlsym(p.handle, "rad_quant_calib_rows"))
                    row_takers.push_back(fn);
        if (row_takers.empty()) {
            RAD_ERR("--calib-rows: no quantiser plugin loaded here takes rows");
            abort_write(RAD_E_INVAL);
            return 1;
        }
    }
    std::atomic<int64_t> n_rows_fit{0}, n_rows_none{0}, n_rows_few{0}, n_rows_plain{0}, n_rows_min{INT64_MAX};
    constexpr int64_t kLeastRows = 512;
    struct RowsHeld {
        const std::vector<RadQuantCalibRowsFn>* fns = nullptr;
        const char* name = nullptr;
        ~RowsHeld() { if (name) for (const auto fn : *fns) (void)fn(name, 0, 0, nullptr); }
    };
    auto give_rows = [&](const Logical& L, RowsHeld* held, std::string* why) -> int {
        std::string prefix;
        int64_t e = 0, n = 0;
        int dim = 0;
        if (!L.rule || is_cast_rule(L.rule) ||
            !expert_weight_name(L.src.name, &prefix, &e, &dim))
            return RAD_OK;
        const bool wants = std::find(L.rule->keys.begin(), L.rule->keys.end(), "calib") !=
                           L.rule->keys.end();
        if (!wants) return RAD_OK;
        /* The layer's own second moment is in the checkpoint's order of units, so a second matrix
         * whose units moved cannot fall back to it. */
        const bool moved = dim == 1 && L.src.keep && L.src.full &&
                           expert_units_moved(*L.src.keep, L.src.full->cols);
        if (row_takers.empty()) {
            if (!moved) return RAD_OK;
            *why = "its hidden units moved (--expert-widths), so its calib= needs --calib-rows";
            return RAD_E_STATE;
        }
        const auto up = logical.find(expert_weight(prefix, e, 0));
        if (up == logical.end() || up->second.status != RAD_OK) {
            *why = "its expert's first matrix is not planned";
            return RAD_E_STATE;
        }
        const CkptWeight& u = up->second.src;
        std::string stem = expert_weight(prefix, e, 0);
        stem.resize(stem.size() - std::strlen(".weight"));
        std::vector<float> x, h;
        int64_t own = 0;
        int st = row_files.read_expert(stem, u.cols, kLeastRows, &x, &n, &own, why);
        if (st != RAD_OK) return st;
        if (n == 0 && !moved) { ++n_rows_none; return RAD_OK; }
        if (dim == 1 && n > 0) {
            st = expert_down_rows(u, x.data(), n, relu2_clamp, &h, why);
            if (st != RAD_OK) return st;
        }
        const float* rows = dim ? h.data() : x.data();
        if (moved && std::all_of(h.begin(), h.end(), [](float v) { return v == 0.0f; })) {
            /* Nothing is known of its input: every unit counts alike, which is plain rounding. */
            n = L.src.cols;
            h.assign((size_t)(n * n), 0.0f);
            for (int64_t i = 0; i < n; ++i) h[(size_t)(i * n + i)] = 1.0f;
            rows = h.data();
            ++n_rows_plain;
        }
        /* Rows that never wake a unit say nothing about the second matrix. */
        if (std::all_of(rows, rows + n * L.src.cols, [](float v) { return v == 0.0f; })) {
            ++n_rows_none;
            return RAD_OK;
        }
        held->fns = &row_takers;
        held->name = L.src.name.c_str();
        for (const auto fn : row_takers) {
            st = fn(L.src.name.c_str(), L.src.cols, n, rows);
            if (st < 0) { *why = std::string("its calibration rows are refused: ") + rad_strerror(st); return st; }
        }
        ++n_rows_fit;
        if (own < kLeastRows) ++n_rows_few;
        int64_t was = n_rows_min.load();
        while (own < was && !n_rows_min.compare_exchange_weak(was, own)) {}
        return RAD_OK;
    };

    /* One weight, start to finish. Its own buffers, so any thread may run it. */
    auto run_job = [&](const Job& j) -> int {
        Logical& L = *j.L;
        const std::string& name = L.src.name;
        const int64_t idx = j.idx;
        std::vector<uint8_t> stage;

        if (j.re) {
            for (int k = 0; k < L.enc.n_planes; ++k) {
                const RadFilePlane& fp = j.rf->plane(*j.re, k);
                for (int64_t off = 0; off < (int64_t)fp.bytes; off += kChunk) {
                    const int64_t n = std::min<int64_t>(kChunk, (int64_t)fp.bytes - off);
                    stage.resize((size_t)n);
                    if (j.rf->read_at(stage.data(), n, (int64_t)fp.offset + off) != RAD_OK ||
                        w.write_plane(idx, k, off, stage.data(), n) != RAD_OK)
                        return RAD_E_IO;
                }
                j.rf->drop_range((int64_t)fp.offset, (int64_t)fp.bytes);
            }
            written += j.bytes;
            reused += j.bytes;
            ++n_reused;
            if (verbose)
                RAD_DEBUG("  %-52s %-30s %10s reused", name.c_str(), enc_name(L.enc).c_str(),
                          humanb(j.bytes).c_str());
            return RAD_OK;
        }

        /* --- Kept as the checkpoint holds it, joining pieces where the name map does. A row join
         * is the pieces in sequence, written straight from the mapping; other joins are assembled
         * a chunk at a time. */
        if (!L.rule) {
            for (int k = 0; k < L.enc.n_planes; ++k) {
                const std::vector<const SrcTensor*>& src = k == 0 ? L.src.pieces : L.src.scales;
                const int64_t pb = w.plane_bytes(idx, k);
                /* An imported, padded, or LoRA-adapted weight is re-laid / padded / patched row by
                 * row (ckpt_plane_rows); its raw bytes are not the plane's. */
                const bool has_lora =
                    k == 0 && std::any_of(src.begin(), src.end(),
                                          [](const SrcTensor* s) { return s && !s->loras.empty(); });
                if (!L.src.imported && !L.src.padded && !has_lora &&
                    (L.src.concat_dim == 0 || src.size() == 1)) {
                    /* Pieces that share one scale tensor (shards under `X.weight_scale`) have
                     * that one plane, written once. */
                    const bool shared = k > 0 && std::all_of(src.begin(), src.end(),
                                                             [&](const SrcTensor* s) {
                                                                 return s == src[0];
                                                             });
                    int64_t off = 0;
                    for (const SrcTensor* s : src) {
                        if (w.write_plane(idx, k, off, s->data, s->bytes) != RAD_OK)
                            return RAD_E_IO;
                        off += s->bytes;
                        if (shared) break;
                    }
                    if (off != pb) {
                        RAD_ERR("'%s': its sources hold %lld bytes of plane '%s' and the "
                                "encoding sizes it at %lld", name.c_str(), (long long)off,
                                L.enc.plane[k].role, (long long)pb);
                        return RAD_E_SHAPE;
                    }
                } else {
                    int64_t pr = 0, pc = 0;
                    rad_enc_plane_dims(&L.enc.plane[k], L.src.rows, L.src.cols, &pr, &pc);
                    const int64_t rb = rad_enc_row_bytes(L.enc.plane[k].dtype, pc);
                    const int64_t step = std::max<int64_t>(1, kChunk / std::max<int64_t>(rb, 1));
                    for (int64_t r0 = 0; r0 < pr; r0 += step) {
                        const int64_t nr = std::min(step, pr - r0);
                        stage.resize((size_t)(nr * rb));
                        std::string why;
                        if (ckpt_plane_rows(L.src, k, r0, nr, stage.data(), &why) != RAD_OK) {
                            RAD_ERR("'%s': %s", name.c_str(), why.c_str());
                            return RAD_E_FORMAT;
                        }
                        if (w.write_plane(idx, k, r0 * rb, stage.data(), nr * rb) != RAD_OK)
                            return RAD_E_IO;
                    }
                }
            }
            written += j.bytes;
            if (verbose)
                RAD_DEBUG("  %-52s %-30s %10s as is", name.c_str(), enc_name(L.enc).c_str(),
                          humanb(j.bytes).c_str());
            return RAD_OK;
        }

        /* --- Quantised a band of rows at a time, by the loop core/format/quantise.h describes. */
        const CompiledRule& c = *L.rule;
        std::vector<float> imp;
        if (!imat_path.empty()) (void)im.importance_for(name, L.src.cols, &imp);
        const RadQuantWeight qw = quant_weight(L, imp.empty() ? nullptr : imp.data());
        const int64_t C = L.src.cols;
        /* Error is measured through the decoder readers use: the core's for plain and affine, the
         * quantiser's hook for its own scheme (core/format/encoding.h). Quantiser decoders need
         * not be reentrant, so those rows are decoded in one call. */
        bool core_decodes = !no_error;   /* --no-error: io.band returns at once, L.err unset */
        const bool own_scheme = !rad_enc_is(&L.enc, "plain") && !rad_enc_is(&L.enc, "affine");
        std::vector<float> dec;
        double num = 0, den = 0, num_i = 0, den_i = 0;
        int64_t bad_src = 0, bad_out = 0;
        QuantIo io;
        io.read = [&](int64_t r0, int64_t n, float* out, std::string* why) {
            return rows_f32(L.src, r0, n, out, why);
        };
        io.write = [&](int k, int64_t off, const void* data, int64_t bytes) {
            return w.write_plane(idx, k, off, data, bytes);
        };
        /* The error over exactly these rows. */
        io.band = [&](int64_t, int64_t n, const float* ref, const void* const* pd) {
            if (!core_decodes) return;
            EncodedView v;
            std::string why;
            enc_view(L.enc, n, C, pd, &v);
            dec.resize((size_t)(n * C));
            const int drc = for_row_pieces(n, !own_scheme, &why,
                                           [&](int64_t a, int64_t m, std::string* w1) {
                return enc_decode_rows(v, a, m, dec.data() + a * C, w1);
            });
            if (drc != RAD_OK) {
                RAD_WARN("'%s': nothing decodes what %s wrote (%s); its error is not reported",
                         name.c_str(), c.q->name, why.c_str());
                core_decodes = false;
                return;
            }
            const float* pi = imp.empty() ? nullptr : imp.data();
            if (!pi) {
                const int64_t cnt = n * C;
#ifdef _OPENMP
#pragma omp parallel for reduction(+ : num, den, bad_src, bad_out) schedule(static)
#endif
                for (int64_t i = 0; i < cnt; ++i) {
                    const float xf = ref[(size_t)i];
                    const float df = dec[(size_t)i];
                    bad_src += !std::isfinite(xf);
                    bad_out += !std::isfinite(df);
                    const double x = (double)xf;
                    const double d = x - (double)df;
                    num += d * d;
                    den += x * x;
                }
            } else {
#ifdef _OPENMP
#pragma omp parallel for reduction(+ : num, den, num_i, den_i, bad_src, bad_out) schedule(static)
#endif
                for (int64_t r = 0; r < n; ++r) {
                    const float* rr = ref + (size_t)r * (size_t)C;
                    const float* dd = dec.data() + (size_t)r * (size_t)C;
                    double rn = 0.0, rd = 0.0, rni = 0.0, rdi = 0.0;
                    int64_t rbs = 0, rbo = 0;
                    for (int64_t col = 0; col < C; ++col) {
                        const float xf = rr[(size_t)col];
                        const float df = dd[(size_t)col];
                        rbs += !std::isfinite(xf);
                        rbo += !std::isfinite(df);
                        const double x = (double)xf;
                        const double e = x - (double)df;
                        const double e2 = e * e;
                        const double x2 = x * x;
                        const double wj = (double)pi[(size_t)col];
                        rn += e2;
                        rd += x2;
                        rni += wj * e2;
                        rdi += wj * x2;
                    }
                    num += rn;
                    den += rd;
                    num_i += rni;
                    den_i += rdi;
                    bad_src += rbs;
                    bad_out += rbo;
                }
            }
        };
        {
            std::string why;
            RowsHeld held;
            const int rst = give_rows(L, &held, &why);
            if (rst != RAD_OK) {
                RAD_ERR("'%s': %s", name.c_str(), why.c_str());
                return rst;
            }
            const int st = quantise_weight(*c.q, c.params.data(), (int)c.params.size(), qw, L.enc,
                                           kQuantBandBytes, io, &why);
            if (st != RAD_OK) {
                RAD_ERR("'%s': %s", name.c_str(), why.c_str());
                return st;
            }
        }
        L.bad_src = bad_src;
        L.bad_out = bad_out;
        const bool finite = !bad_src && !bad_out;   /* else the sums are not: no error figure */
        if (core_decodes && finite && den > 0) L.err = std::sqrt(num / den);
        if (core_decodes && finite && den_i > 0) L.err_imp = std::sqrt(num_i / den_i);
        written += j.bytes;
        if (verbose)
            RAD_DEBUG("  %-52s %-30s %10s %s rel %.3e", name.c_str(), enc_name(L.enc).c_str(),
                      humanb(j.bytes).c_str(), c.q->name, L.err);
        return RAD_OK;
    };

    std::vector<size_t> small, large;
    for (size_t i = 0; i < jobs.size(); ++i) {
        const Logical& L = *jobs[i].L;
        const bool big = !jobs[i].re && L.rule && L.src.rows * L.src.cols * 4 > kSmall;
        (big ? large : small).push_back(i);
    }
    /* A journaled weight's planes are already at their offsets; mark them so finish()'s
     * completeness check counts them, and skip the trellis for them below. */
    std::vector<size_t> kept_small;
    for (size_t i = 0; i < jobs.size() && !jdone.empty(); ++i)
        if (jobs[i].L->rule && !jobs[i].re && jdone.count(jobs[i].L->src.name)) {
            kept_small.push_back(i);
            if (w.mark_weight_done(jobs[i].idx) != RAD_OK) {
                RAD_ERR("resume: cannot mark '%s' done", jobs[i].L->src.name.c_str());
                w.abort();
                return 1;
            }
            written += jobs[i].bytes;
        }
    if (!kept_small.empty()) {
        const std::set<size_t> k(kept_small.begin(), kept_small.end());
        small.erase(std::remove_if(small.begin(), small.end(),
                                   [&](size_t i) { return k.count(i) > 0; }), small.end());
    }
    std::atomic<int> failed{RAD_OK};
    std::mutex journal_mu;
    bool sync_lost = false;   /* under journal_mu */
    /* Small quantised weights are journaled in batches: one sync covers all that were finished
     * before it, where one each would have thousands of experts wait on the disk. */
    std::mutex small_mu;
    std::vector<std::string> small_done;
    std::atomic<int64_t> done_small{0};
    auto journal_small = [&] {
        std::vector<std::string> names;
        { std::lock_guard<std::mutex> lk(small_mu); names.swap(small_done); }
        if (names.empty() || in_place || !jrec) return;
        std::string text;
        for (const std::string& n : names) text += "DONE " + n + "\n";
        std::lock_guard<std::mutex> lm(journal_mu);
        if (sync_lost) return;
        if (w.sync() < 0) {
            RAD_ERR("%s: sync: %s", out.c_str(), std::strerror(errno));
            sync_lost = true;
            int ok = RAD_OK;
            failed.compare_exchange_strong(ok, RAD_E_IO);
            return;
        }
        if (journal_write(jpath, text))
            journaled.store(true);
        else
            RAD_WARN("resume   %s cannot be written; a kill repeats %zu weight(s)", jpath.c_str(),
                     names.size());
    };
    auto run_small = [&](size_t i) -> int {
        const int st = run_job(jobs[i]);
        if (st >= 0 && jobs[i].L->rule && !jobs[i].re) {
            std::lock_guard<std::mutex> lk(small_mu);
            small_done.push_back(jobs[i].L->src.name);
            ++done_small;
        }
        return st;
    };
    std::atomic<int64_t> done_large{0}, skipped_large{0};
    std::atomic<bool> beat_stop{false};
    const auto beat_t0 = std::chrono::steady_clock::now();
    std::thread beat([&] {
        int tick = 0;
        while (!beat_stop.load(std::memory_order_relaxed)) {
            std::this_thread::sleep_for(std::chrono::seconds(1));
            if (++tick < 30) continue;
            tick = 0;
            const auto sec = (long long)std::chrono::duration<double>(
                                 std::chrono::steady_clock::now() - beat_t0).count();
            std::fprintf(stderr, "rad-convert: progress %lld/%zu large weights complete, %lld "
                                 "resumed, %llds; %lld small\n", (long long)done_large.load(),
                                 large.size(), (long long)skipped_large.load(), sec,
                                 (long long)done_small.load());
            journal_small();
            std::fflush(stderr);
        }
    });
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<size_t> device_small, host_small;
    if (gpu_workers) for (size_t i : small) {
        const Job& j = jobs[i];
        const bool device = !j.re && j.L->rule && j.L->rule->q &&
                            std::strcmp(j.L->rule->q->name, "gptq") == 0 &&
                            rad_enc_is(&j.L->enc, "trellis");
        (device ? device_small : host_small).push_back(i);
    }
    if (gpu_workers && !device_small.empty()) {
        RAD_INFO("gpu pipeline: %zu trellis job(s), %zu other job(s), %d preferred device "
                 "worker(s)", device_small.size(), host_small.size(), gpu_workers);
        if (const int st = convert_run_queues(device_small, host_small, gpu_workers, run_small);
            st < 0) {
            int ok = RAD_OK;
            failed.compare_exchange_strong(ok, st);
        }
    } else {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
        for (size_t i = 0; i < small.size(); ++i) {
            if (failed.load(std::memory_order_relaxed) != RAD_OK) continue;
            const int st = run_small(small[i]);
            if (st < 0) {
                int ok = RAD_OK;
                failed.compare_exchange_strong(ok, st);
            }
        }
    }
    journal_small();
    {
        /* With the quantisers on cards (--gpus), large weights run one per card. A Hessian
         * chunk is one row window of a card's free VRAM, so it is split across cards; each
         * worker pulls a whole weight, the journal keeps the finished ones across a kill. */
        std::atomic<size_t> next{0};
        std::atomic<bool> paused{false};
        auto worker = [&](int omp_threads) {
#ifdef _OPENMP
            if (omp_threads > 0) omp_set_num_threads(omp_threads);
#else
            (void)omp_threads;
#endif
            for (size_t i; failed.load() == RAD_OK && !paused.load() &&
                          (i = next.fetch_add(1)) < large.size();) {
                const Job& j = jobs[large[i]];
                if (jdone.count(j.L->src.name)) { ++done_large; ++skipped_large; continue; }
                const int st = run_job(j);
                if (st < 0) {
                    int ok = RAD_OK;
                    failed.compare_exchange_strong(ok, st);
                    continue;
                }
                ++done_large;
                if (!in_place && jrec) {
                    /* One at a time: the system reports a lost write to one sync only, so one that
                     * succeeds after a failed one, finish()'s among them, proves nothing. */
                    std::lock_guard<std::mutex> lm(journal_mu);
                    if (sync_lost) continue;
                    if (w.sync() < 0) {
                        RAD_ERR("%s: sync: %s", out.c_str(), std::strerror(errno));
                        sync_lost = true;
                        int ok = RAD_OK;
                        failed.compare_exchange_strong(ok, RAD_E_IO);
                        continue;
                    }
                    if (journal_write(jpath, "DONE " + j.L->src.name + "\n")) {
                        journaled.store(true);
                    } else {
                        std::fprintf(stderr, "rad-convert: the journal at %s cannot be written; a "
                                             "resumed run writes '%s' again\n", jpath.c_str(),
                                     j.L->src.name.c_str());
                        std::fflush(stderr);
                    }
                }
                if (checkpoint_at >= 0 && done_large.load() >= checkpoint_at) paused.store(true);
            }
        };
        if (gpus.empty()) {
            worker(0);
        } else {
            const unsigned n = std::max(1u, (unsigned)gpus.size());
#ifdef _OPENMP
            const int prev_threads = omp_get_max_threads();
            const int per_worker = std::max(1, prev_threads / (int)n);
#else
            const int per_worker = 0;
#endif
            std::vector<std::thread> side;
            side.reserve(n > 0 ? n - 1 : 0);
            for (unsigned i = 1; i < n; ++i) side.emplace_back(worker, per_worker);
            worker(per_worker);
            for (std::thread& t : side) t.join();
#ifdef _OPENMP
            omp_set_num_threads(prev_threads);
#endif
        }
        if (paused.load()) {
            beat_stop.store(true);
            beat.join();
            w.abort_keep();
            RAD_INFO("checkpoint  %lld large weight(s) written; resume with the journal at %s",
                     (long long)done_large.load(), jpath.c_str());
            return 3;
        }
    }
    beat_stop.store(true);
    beat.join();
    if (failed.load() != RAD_OK) { abort_write(failed.load()); return 1; }
    RAD_INFO("weights  %zu written in %.0f s: %zu a thread each, %zu across every thread",
             jobs.size(), std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
                              .count(), small.size(), large.size());
    /* A weight that shares another's planes has the error they were written with. */
    for (auto& [sharer, of] : sharers) {
        sharer->err = of->err;
        sharer->err_imp = of->err_imp;
        sharer->bad_src = of->bad_src;
        sharer->bad_out = of->bad_out;
    }

    if (!row_takers.empty())
        RAD_INFO("calib    %lld expert matrices fitted to rows (at least %lld of its own each; "
                 "%lld topped up with their layer's, %lld with no row known), %lld left to calib=",
                 (long long)n_rows_fit.load(), (long long)(n_rows_fit.load() ? n_rows_min.load() : 0),
                 (long long)n_rows_few.load(), (long long)n_rows_plain.load(),
                 (long long)n_rows_none.load());

    /* What the calibratable fits could not calibrate: those weights rounded to nearest, one line
     * per stem somewhere in this run's stderr (rad_quant.h, RadQuantCalibMissesFn). Total and
     * names are reported after the seal and put in the container, so a convert whose log was
     * lost still tells the tale. */
    int64_t rtn_missing = 0;
    std::vector<std::string> rtn_names;
    for (const Plugin& p : reg.plugins()) {
        if (p.kind != RAD_PLUGIN_QUANT || !p.handle) continue;
        const auto fn = (RadQuantCalibMissesFn)dlsym(p.handle, "rad_quant_calib_misses");
        if (!fn) continue;
        const char* nm[16] = {};
        int got = 0;
        const int t = fn(nm, 16, &got);
        if (t < 0) continue;
        rtn_missing += t;
        for (size_t i = 0; i < (size_t)got && rtn_names.size() < sizeof nm / sizeof nm[0]; ++i)
            rtn_names.emplace_back(nm[i]);
    }
    if (rtn_missing) {
        if (in_place) {
            if (w.meta_set_i("radiance.rtn-without-calib", rtn_missing) < 0)
                w.meta_i("radiance.rtn-without-calib", rtn_missing);
        } else if (w.meta_set_i("radiance.rtn-without-calib", rtn_missing) < 0) {
            RAD_ERR("radiance.rtn-without-calib was not reserved before seal()");
            w.abort();
            return 1;
        }
    }

    const auto tf = std::chrono::steady_clock::now();
    if (!in_place && (resuming || journaled.load()))
        w.keep_for_resume();   /* finish() aborts the write itself when it fails */
    if (const int st = w.finish(); st < 0) { abort_write(st); return 1; }
    if (!in_place && !jpath.empty()) ::unlink(jpath.c_str());   /* sealed: no resume is needed */
    RAD_INFO("finish   %.0f s", std::chrono::duration<double>(std::chrono::steady_clock::now() - tf)
                                    .count());

    /* ---------------------------------------------------------------- the report */
    RAD_INFO("wrote %s: %lld weight(s), %s of weights, %u vocab token(s)", out.c_str(),
             (long long)w.weight_count(), humanb(written.load()).c_str(),
             (unsigned)vb.tokens.size());
    if (!sharers.empty())
        RAD_INFO("shared   %zu weight(s) name another's planes, %s not written twice",
                 sharers.size(), humanb(shared_bytes).c_str());
    if (in_place) {
        RAD_INFO("--in-place: %lld weight(s), %s, kept where they were in %s; %lld added past "
                 "its end", (long long)(n_reused.load() - n_moved - n_from_other),
                 humanb(reused.load() - moved_bytes - other_bytes).c_str(), reuse_path.c_str(),
                 (long long)(w.weight_count() - n_reused.load() + n_moved + n_from_other));
        if (n_from_other)
            RAD_INFO("--in-place: %lld of the added weight(s), %s, are another --reuse "
                     "container's planes", (long long)n_from_other, humanb(other_bytes).c_str());
        if (n_replaced)
            RAD_INFO("--replace: %lld of the added weight(s) replace one the container held and "
                     "%lld unchanged expert(s) of their layers moved with them, planes copied; "
                     "%s of old planes are unreachable until it is converted to a new file "
                     "(rad-info --unreferenced lists them)",
                     (long long)n_replaced, (long long)n_moved, humanb(replaced_dead).c_str());
    }
    else if (reuse.is_open())
        RAD_INFO("--reuse: %lld weight(s), %s, copied from %s; the other %lld were written",
                 (long long)n_reused.load(), humanb(reused.load()).c_str(), reuse_path.c_str(),
                 (long long)(w.weight_count() - n_reused.load()));

    if (rtn_missing) {
        std::string listed;
        for (size_t i = 0; i < rtn_names.size(); ++i) {
            if (i) listed += ", ";
            listed += rtn_names[i];
        }
        RAD_WARN("calibration: %lld weight(s) whose quantiser asked for calib= found no Hessian "
                 "and rounded to the nearest value (every stem is named by a 'no calibration "
                 "for' line above; the count is in the container as radiance.rtn-without-calib): "
                 "%s%s",
                 (long long)rtn_missing, listed.c_str(),
                 rtn_missing > (int64_t)rtn_names.size() ? ", ..." : "");
    }

    if (n_deferred)
        RAD_WARN("--defer: %lld weight(s) left out. The container does not load until --in-place "
                 "runs have added them", (long long)n_deferred);

    {
        size_t n = 0;
        std::string list;
        for (const Logical* L : plan) {
            if (!L->bad_src && !L->bad_out) continue;
            if (++n <= 8)
                list += fmt("%s%s (%lld in the checkpoint, %lld as written)", n > 1 ? ", " : "",
                            L->src.name.c_str(), (long long)L->bad_src, (long long)L->bad_out);
        }
        if (n)
            RAD_WARN("%zu weight(s) hold values that are NaN or infinite and have no quantisation "
                     "error below: %s%s", n, list.c_str(), n > 8 ? ", ..." : "");
    }

    std::vector<const Logical*> measured;
    for (const Logical* L : plan) if (L->err >= 0) measured.push_back(L);
    if (!measured.empty()) {
        const bool by_imp = !imat_path.empty();
        auto key = [&](const Logical* L) {
            return by_imp && L->err_imp >= 0 ? L->err_imp : L->err;
        };
        std::sort(measured.begin(), measured.end(),
                  [&](const Logical* a, const Logical* b) { return key(a) > key(b); });
        std::map<std::string, std::pair<int64_t, double>> per_rule;
        for (const Logical* L : measured) {
            auto& pr = per_rule[L->rule->rule->origin];
            ++pr.first;
            pr.second += L->err;
        }
        RAD_INFO("quantisation error, relative Frobenius norm%s:",
                 by_imp ? " (imatrix-weighted where the imatrix covers the weight)" : "");
        for (const auto& [origin, pr] : per_rule)
            RAD_INFO("  %-24s %6lld weight(s), mean %.3e", origin.c_str(), (long long)pr.first,
                     pr.second / (double)pr.first);
        const size_t n = verbose ? measured.size()
                                 : std::min<size_t>(measured.size(), (size_t)std::max(report_n, 0));
        if (n) RAD_INFO("  worst %zu:", n);
        for (size_t i = 0; i < n; ++i) {
            const Logical* L = measured[i];
            if (L->err_imp >= 0)
                RAD_INFO("    %.3e  (%.3e weighted)  %-52s %s", L->err, L->err_imp,
                         L->src.name.c_str(), enc_name(L->enc).c_str());
            else
                RAD_INFO("    %.3e  %-52s %s", L->err, L->src.name.c_str(),
                         enc_name(L->enc).c_str());
        }
    }
    return 0;
}
