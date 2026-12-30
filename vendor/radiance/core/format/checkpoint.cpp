/* checkpoint.cpp -- see checkpoint.h. */
#include "checkpoint.h"
#include "lq_ggml_dequant.h"
#include "lq_ggml_planes.h"
#include "rad_plugin.h"
#include "../rad_internal.h"
#include "../lora/scaling.h"

#include "util/json.h"

#include <algorithm>
#include <filesystem>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <map>
#include <set>
#include <string_view>

namespace rad {

/* ================================================================== metadata */

void MetaOwn::set(const std::string& k, const std::string& v) {
    for (size_t i = 0; i < keys.size(); ++i)
        if (keys[i] == k) { vals[i] = v; return; }
    kv(k, v);
}

bool MetaOwn::has(const std::string& k) const {
    return std::find(keys.begin(), keys.end(), k) != keys.end();
}

const char* MetaOwn::get(const std::string& k) const {
    for (size_t i = 0; i < keys.size(); ++i)
        if (keys[i] == k) return vals[i].c_str();
    return nullptr;
}

void MetaOwn::finish() {
    kp.clear();
    vp.clear();
    for (auto& s : keys) kp.push_back(s.c_str());
    for (auto& s : vals) vp.push_back(s.c_str());
    m.arch_id = arch.c_str();
    m.name    = name.c_str();
    m.quant   = quant.c_str();
    m.n_kv    = (int)keys.size();
    m.kv_key  = kp.data();
    m.kv_val  = vp.data();
}

/* ---------------------------------------------------------------- config.json
 *
 * A safetensors checkpoint's architecture and dimensions live in config.json. The core parses it,
 * since the plugin only sees RadModelMeta, whose typed fields size everything at declare.
 *
 * A text-only model puts its dimensions at the top level; a multimodal one nests them under
 * `text_config` beside `vision_config` (NVIDIA's omni wrappers: `llm_config`). Every key is
 * flattened into the free-form list by dotted path, and typed fields are read from
 * `text_config.X`, then `llm_config.X`, falling back to `X`, so a plugin finds
 * `vision_config.depth` under that name either way.
 */
/* An array's scalars appended to `s` space-separated, nested arrays flattened row-major (a
 * vocoder's per-resnet dilations, [[1, 3, 5], [1, 3, 5]], read as "1 3 5 1 3 5"); false for an
 * array holding an object or a null. */
static bool join_scalars(const Json& v, std::string* s) {
    for (const auto& e : v) {
        if (e.is_array()) {
            if (!join_scalars(e, s)) return false;
            continue;
        }
        if (!s->empty()) *s += ' ';
        if (e.is_number_integer()) *s += fmt("%lld", (long long)e.get<int64_t>());
        else if (e.is_number())    *s += fmt("%.17g", e.get<double>());
        else if (e.is_string())    *s += e.get<std::string>();
        else if (e.is_boolean())   *s += e.get<bool>() ? "1" : "0";
        else return false;
    }
    return true;
}

static void flatten_json(const Json& j, const std::string& prefix, MetaOwn* out) {
    for (auto it = j.begin(); it != j.end(); ++it) {
        const std::string key = prefix.empty() ? it.key() : prefix + "." + it.key();
        const Json& v = it.value();
        /* Retain otherwise invisible Quark weight overrides so import validation can reject
         * null/empty schemes instead of accidentally inheriting global MXFP4 packing. */
        if (key.starts_with("quantization_config.layer_quant_config.") &&
            it.key() == "weight" && (v.is_null() || (v.is_object() && v.empty()))) {
            out->kv(key, v.is_null() ? "null" : "{}");
            continue;
        }
        if (v.is_object())            flatten_json(v, key, out);
        else if (v.is_boolean())      out->kv(key, v.get<bool>() ? "1" : "0");
        else if (v.is_number_integer()) out->kv(key, fmt("%lld", (long long)v.get<int64_t>()));
        else if (v.is_number())       out->kv(key, fmt("%.17g", v.get<double>()));
        else if (v.is_string())       out->kv(key, v.get<std::string>());
        else if (v.is_array()) {
            /* An array of scalars becomes a space-separated string (mrope_section "11 11 10",
             * layer_types "linear_attention full_attention ..."), nested arrays row-major. An
             * array of objects is flattened element by element under its index (Nemotron-H
             * Puzzle's per-layer `block_configs.1.n_routed_experts`); other mixed arrays are
             * skipped. */
            std::string s;
            if (join_scalars(v, &s)) {
                out->kv(key, s);
            } else {
                bool objects = !v.empty();
                for (const auto& e : v) objects = objects && e.is_object();
                if (objects)
                    for (size_t i = 0; i < v.size(); ++i)
                        flatten_json(v[i], key + "." + std::to_string(i), out);
            }
        }
    }
}

/* Read a checkpoint JSON file through the container size and depth bounds so a malformed or
 * oversized file never builds an unbounded DOM. */
static int read_checkpoint_json(const std::string& path, Json* out, std::string* why = nullptr) {
    std::error_code ec;
    if (!std::filesystem::exists(path, ec)) return RAD_E_NOTFOUND;
    std::string text;
    const int rst = read_text_file(path, text, kMaxContainerFile);
    if (rst == RAD_E_FORMAT) {
        if (why) *why = "file exceeds the 256 MiB container JSON limit";
        return RAD_E_FORMAT;
    }
    if (rst != RAD_OK) {
        if (why) *why = "cannot read file";
        return RAD_E_IO;
    }
    bool over = false, deep = false;
    Json j = Json::parse_container(text, &over, &deep);
    if (over || deep) {
        if (why) *why = Json::bound_why(over, deep);
        return RAD_E_FORMAT;
    }
    if (j.is_discarded()) {
        if (why) *why = "invalid JSON";
        return RAD_E_FORMAT;
    }
    *out = std::move(j);
    return RAD_OK;
}

/* A second config.json (a drafter's), flattened under a prefix only. No typed extraction, which
 * would size the trunk from the draft head; the plugin reads `draft.` keys from the free-form
 * table. No `text_config` aliasing either: a drafter is a text model, and aliasing would collide
 * with the target's bare keys. */
int meta_merge_config_json(const std::string& dir, const std::string& prefix, MetaOwn* out) {
    const std::string path = dir + "/config.json";
    Json j;
    std::string why;
    const int rc = read_checkpoint_json(path, &j, &why);
    if (rc == RAD_E_NOTFOUND) {
        RAD_ERR("%s: no config.json. A draft checkpoint carries its own geometry there -- the "
                "block size it was trained for, which trunk layers it reads, the selector's rank "
                "-- and none of it is derivable from the target.", dir.c_str());
        return RAD_E_NOTFOUND;
    }
    if (rc != RAD_OK) {
        RAD_ERR("%s: %s", path.c_str(), why.c_str());
        return rc;
    }
    if (!j.is_object()) {
        RAD_ERR("%s: not a JSON object", path.c_str());
        return RAD_E_FORMAT;
    }
    flatten_json(j, prefix, out);
    return RAD_OK;
}

/* ---------------------------------------------------------------- generation_config.json
 *
 * The checkpoint's sampling defaults, carried into the container so serving does not depend on a
 * separate file. Optional. Without them a model tuned with a truncated tail occasionally samples
 * far down its distribution, including end-of-turn, so replies stop early. Flattened under
 * `generation.` to avoid colliding with architecture keys such as `temperature` or `top_k`. */
static int meta_merge_generation_config(const std::string& dir, MetaOwn* out) {
    const std::string path = dir + "/generation_config.json";
    Json j;
    std::string why;
    const int rc = read_checkpoint_json(path, &j, &why);
    if (rc == RAD_E_NOTFOUND) return RAD_OK;               /* optional */
    if (rc != RAD_OK) {
        RAD_WARN("%s: %s; no sampling defaults are carried", path.c_str(), why.c_str());
        return RAD_OK;
    }
    if (!j.is_object()) {
        RAD_WARN("%s: not a JSON object; no sampling defaults are carried", path.c_str());
        return RAD_OK;
    }
    flatten_json(j, "generation", out);
    return RAD_OK;
}

/* ---------------------------------------------------------------- a GGUF's general.sampling.*
 *
 * The same defaults as a GGUF carries them: llama.cpp's converter copies generation_config.json
 * into `general.sampling.*` (gguf-py's Metadata.load), and llama.cpp serves a request that sends
 * none with them (common_init_sampler_from_model). The four a container's sampling states are
 * written under their generation_config.json names, so the engine reads them in the same place
 * and a sidecar or a flag still overrides them. llama.cpp's temp <= 0 is greedy and top_k <= 0 is
 * off, which this sampler spells 0; any other range check is gen_sampling_parse's. The other keys
 * (penalties, XTC, mirostat, the sampler order) have no generation.* field, so each is named as
 * not applied rather than dropped unseen. */
static void meta_gguf_sampling(const GgufFile& g, MetaOwn* out) {
    static const std::string kPrefix = "general.sampling.";
    static const struct { const char* gguf; const char* gen; } kFields[] = {
        { "temp", "temperature" }, { "top_k", "top_k" }, { "top_p", "top_p" },
        { "min_p", "min_p" } };
    auto stated = [](const GgufKV& kv) {
        return log_sanitize(!kv.s.empty() ? kv.s.front()
                            : !kv.f.empty() ? fmt("%g", kv.f.front())
                            : !kv.i.empty() ? fmt("%lld", (long long)kv.i.front()) : "");
    };
    std::string took;
    for (const auto& f : kFields) {
        const GgufKV* kv = g.find(kPrefix + f.gguf);
        if (!kv) continue;
        const bool is_k = !std::strcmp(f.gguf, "top_k");
        if (kv->is_array || kv->type == GGUF_BOOL || kv->type == GGUF_STR ||
            (is_k && kv->i.empty())) {
            RAD_WARN("%s: %s = %s is not applied: not %s", g.path().c_str(), kv->key.c_str(),
                     stated(*kv).c_str(), is_k ? "an integer" : "a number");
            continue;
        }
        std::string v;
        if (is_k) v = fmt("%lld", (long long)std::max<int64_t>(kv->i.front(), 0));
        else {
            const double x = !kv->f.empty() ? kv->f.front() : (double)kv->i.front();
            v = fmt("%g", !std::strcmp(f.gguf, "temp") && x < 0.0 ? 0.0 : x);
        }
        out->kv(std::string("generation.") + f.gen, v);
        took += fmt("%s%s %s", took.empty() ? "" : ", ", f.gen, v.c_str());
    }
    if (!took.empty())
        RAD_INFO("%s: sampling defaults from its general.sampling.*: %s (carried as generation.*, "
                 "as a checkpoint's generation_config.json is)", g.path().c_str(), took.c_str());
    for (const GgufKV& kv : g.kv()) {
        if (!kv.key.starts_with(kPrefix)) continue;
        bool mapped = false;
        for (const auto& f : kFields) mapped = mapped || kv.key == kPrefix + f.gguf;
        if (!mapped)
            RAD_WARN("%s: %s = %s is not applied: a container's sampling defaults are temperature, "
                     "top_k, top_p and min_p (the server's sampler flags set the others)",
                     g.path().c_str(), log_sanitize(kv.key).c_str(), stated(kv).c_str());
    }
}

/* ---------------------------------------------------------------- the preprocessor configs
 *
 * How images and video become patches, carried into the container like the sampling defaults.
 * core/mm reads pixel bands, normalisation and frame rate from these; the encoder's geometry is
 * in config.json's vision_config. Each file has its own prefix (`size.shortest_edge` differs
 * between them). Optional. */
static int meta_merge_preprocessor_configs(const std::string& dir, MetaOwn* out) {
    /* processor_config.json is the newer single file, one object per sub-processor
     * (`image_processor`, `video_processor`, `feature_extractor`) beside its own keys
     * (EmbeddingGemma 2's image budget and audio token rate are only there). */
    static const struct { const char* file; const char* prefix; } kFiles[] = {
        { "preprocessor_config.json", "preprocessor" },
        { "video_preprocessor_config.json", "video_preprocessor" },
        { "processor_config.json", "processor" },
        /* sentence-transformers: an embedding model's named prompts and default. */
        { "config_sentence_transformers.json", "sentence_transformers" },
    };
    for (const auto& f : kFiles) {
        const std::string path = dir + "/" + f.file;
        Json j;
        std::string why;
        const int rc = read_checkpoint_json(path, &j, &why);
        if (rc == RAD_E_NOTFOUND) continue;
        if (rc != RAD_OK) {
            RAD_WARN("%s: %s; it is not carried", path.c_str(), why.c_str());
            continue;
        }
        if (j.is_object()) flatten_json(j, f.prefix, out);
    }
    return RAD_OK;
}

int meta_from_config_json(const std::string& dir, MetaOwn* out) {
    const std::string path = dir + "/config.json";
    Json j;
    std::string why;
    const int rc = read_checkpoint_json(path, &j, &why);
    if (rc == RAD_E_NOTFOUND) {
        RAD_ERR("%s: no config.json. A safetensors checkpoint carries its architecture and its "
                "dimensions there; without it nothing can be sized.", dir.c_str());
        return RAD_E_NOTFOUND;
    }
    if (rc != RAD_OK) {
        RAD_ERR("%s: %s", path.c_str(), why.c_str());
        return rc;
    }
    if (!j.is_object()) {
        RAD_ERR("%s: not a JSON object", path.c_str());
        return RAD_E_FORMAT;
    }

    flatten_json(j, "", out);

    /* Alias text_config.X (or llm_config.X, lm_config.X, or an encoder-decoder's decoder_config.X)
     * to a bare X where no bare X exists, so plugins read the same free-form keys
     * (e.g. `partial_rotary_factor`) with or without a tower or separate text config. A bare key
     * wins where both exist. */
    {
        const size_t n = out->keys.size();
        for (const char* pre : { "text_config.", "llm_config.", "lm_config.", "decoder_config." }) {
            const size_t len = std::strlen(pre);
            for (size_t i = 0; i < n; ++i) {
                const std::string& k = out->keys[i];
                if (!k.starts_with(pre)) continue;
                const std::string bare = k.substr(len);
                bool have = false;
                for (size_t j2 = 0; j2 < out->keys.size(); ++j2)
                    if (out->keys[j2] == bare) { have = true; break; }
                if (!have) out->kv(bare, out->vals[i]);
            }
        }
    }

    auto gs = [&](const char* k) -> const char* { return out->get(k); };
    /* text_config first, then llm_config, then lm_config, then the top level. */
    auto nested = [&](const char* k) -> const char* {
        const char* v = gs((std::string("text_config.") + k).c_str());
        if (!v) v = gs((std::string("llm_config.") + k).c_str());
        if (!v) v = gs((std::string("lm_config.") + k).c_str());
        return v ? v : gs(k);
    };
    auto gi = [&](const char* k, int64_t dflt) -> int64_t {
        const char* v = nested(k);
        return v ? strtoll(v, nullptr, 10) : dflt;
    };
    auto gf = [&](const char* k, double dflt) -> double {
        const char* v = nested(k);
        return v ? strtod(v, nullptr) : dflt;
    };

    /* HuggingFace's model_type minus underscores is the architecture id, matching GGUF's spelling
     * (`qwen3_5` is `qwen35`). Checkpoints without model_type (VoxCPM2) name it in `architecture`. */
    if (const char* mt = gs("model_type") ? gs("model_type") : gs("architecture")) {
        out->arch.clear();
        for (const char* p = mt; *p; ++p) if (*p != '_') out->arch += *p;
        /* Relic uses Qwen3's config class, but has its own causal attention schedule.
         * Select it before the Qwen3 retrieval metadata pass. */
        if (std::strcmp(mt, "qwen3") == 0) {
            const char* ar = gs("architectures");
            if (ar && std::strcmp(ar, "Y2kSwaForCausalLM") == 0) out->arch = "relicy2k";
        }
        /* LFM2-VL names the wrapper, not the text model; one plugin serves LFM2 with or without
         * its tower. `model_type` stays in the free-form keys. */
        if (out->arch == "lfm2vl") out->arch = "lfm2";
        /* Gemma 4 12B (`gemma4_unified`): its text model is Gemma 4's, served by the gemma4
         * plugins; `model_type` tells them apart. */
        if (out->arch == "gemma4unified") out->arch = "gemma4";
        /* Nemotron-H Omni wraps a Nemotron-H Puzzle text model (`llm_config`) the same way. */
        if (out->arch == "nemotronhomni") out->arch = "nemotronh";
        /* Inkling 2's loop checkpoint (`inkling2_loop`) is the one plugin's model: its loop is
         * read from loop_config, the schedule the rest of the family runs. */
        if (out->arch == "inkling2loop") out->arch = "inkling2";
        /* Mistral Large 5 (NemoChonk Nano and Flash, `MistralLarge5ForCausalLM`) is one plugin, so
         * a config whose model_type is only `mistral` still names it by its architecture. */
        if (out->arch == "mistral") {
            const char* ar = gs("architectures");
            if (ar && std::strcmp(ar, "MistralLarge5ForCausalLM") == 0) out->arch = "mistrallarge5";
        }
        /* ERNIE-5.5 MoE (`ernie5_5_moe`) strips underscores to `ernie55moe`, served by `ernie55`. */
        if (out->arch == "ernie55moe") out->arch = "ernie55";
        /* DeepSeek-V4.1 (`deepseek_v41`) strips underscores to `deepseekv41`, served by
         * `deepseek41`. */
        if (out->arch == "deepseekv41") out->arch = "deepseek41";
        /* Qwen4 MoE (`qwen4_moe`, Qwen4-35B-A3B) is Qwen4-Exp's architecture at other widths: the
         * same tensor names, gated residual, n-gram layer, QSA indexer and MTP head; only the
         * geometry, which the qwen4exp plugins read from the config, differs. */
        if (out->arch == "qwen4moe") out->arch = "qwen4exp";
        /* Matilda Quokka 1 (`quokka`) is Qwen3.5's text model with one f32 affine map on the
         * residual stream after layer `relay_after_layer`, which the qwen35 plugins apply. */
        if (out->arch == "quokka") out->arch = "qwen35";
        /* Ming-3.0-tts (BailingMM's dense form): `dense` names only its talker's kind, a Qwen2.5
         * language model; the flow head's config marks the speech generator around it. */
        if (out->arch == "dense") {
            const char* ar = gs("architectures");
            if (ar && std::strcmp(ar, "BailingMMNativeForConditionalGeneration") == 0 &&
                gs("ditar_config.depth"))
                out->arch = "ming3tts";
        }
    }
    if (const char* nm = gs("_name_or_path")) out->name = nm;

    RadModelMeta& m = out->m;
    // UMT5 is the text encoder in Wan's Diffusers package. Its dimensions use the T5 names.
    const bool umt5 = out->arch == "umt5";
    /* Nomic BERT states its geometry with n_layer, n_embd, n_head, n_inner, n_positions and
     * moe_top_k. They are the last fallbacks in each chain, so a config carrying both spellings
     * reads the HuggingFace one. */
    m.n_layers    = gi("num_hidden_layers", gi("n_layer", umt5 ? gi("num_layers", 0) : 0));
    /* Nemotron-H Puzzle states no count: HF derives it from the per-layer list. */
    if (m.n_layers == 0)
        if (const char* types = nested("layers_block_type"))
            for (const char* p = types; *p;) {
                while (*p == ' ') ++p;
                if (!*p) break;
                ++m.n_layers;
                while (*p && *p != ' ') ++p;
            }
    m.n_embd      = gi("hidden_size", gi("n_embd", umt5 ? gi("d_model", 0) : 0));
    m.n_head      = gi("num_attention_heads", gi("n_head", umt5 ? gi("num_heads", 0) : 0));
    m.n_head_kv   = gi("num_key_value_heads", m.n_head);
    /* Read head_dim; derive it only as a fallback. On qwen35 it is 256 while
     * hidden_size/num_attention_heads is 213. */
    const int64_t inferred_head_dim = m.n_head ? m.n_embd / m.n_head : 0;
    m.head_dim    = gi("head_dim", umt5 ? gi("d_kv", inferred_head_dim) : inferred_head_dim);
    /* A routed config has no `intermediate_size`, only `moe_intermediate_size` (one expert's
     * width, which is what a GEMM sees and what n_ff means) and
     * `shared_expert_intermediate_size` (read by the plugin from the free-form table). Nomic
     * spells the same width n_inner. */
    m.n_ff        = gi("intermediate_size", gi("moe_intermediate_size",
                                              gi("n_inner", umt5 ? gi("d_ff", 0) : 0)));
    m.n_vocab     = gi("vocab_size", 0);
    m.n_ctx_train = gi("max_position_embeddings", gi("n_positions", 0));
    /* The DeepSeek spelling: Unlimited-OCR's decoder is a DeepSeek-V2 MoE and states its expert
     * count as `n_routed_experts`; a routed config names the count under one of the three and
     * never under more than one, so the chain is a rename, not a guess. */
    m.n_expert        = gi("num_experts", gi("num_local_experts", gi("n_routed_experts", 0)));
    m.n_expert_used   = gi("num_experts_per_tok", gi("moe_top_k", 0));
    m.n_expert_shared = gi("n_shared_experts", gi("num_shared_experts",
                           gi("shared_expert_intermediate_size", 0) ? 1 : 0));
    m.rms_eps     = (float)gf("rms_norm_eps", gf("norm_eps", gf("layer_norm_epsilon", 1e-6)));
    m.rope_theta  = (float)gf("rope_parameters.rope_theta",
                              gf("rope_theta", gf("rotary_emb_base", 10000.0)));
    /* Rotary scaling stays in the free-form keys with its type (arch/common/rad_arch.h,
     * yarn_from); a bare factor here would wrongly mean linear scaling. */
    m.rope_scale  = 1.0f;

    out->quant = quant_descriptor(*out);
    out->finish();
    return RAD_OK;
}

/* ---------------------------------------------------------------- params.json
 *
 * Mistral's native release (`consolidated*.safetensors` + `params.json` + `tekken.json`) states
 * its geometry in Mistral's own spelling, with no config.json: `dim`, `n_layers`, `n_heads`,
 * `n_kv_heads`, `head_dim`, `hidden_dim`, `vocab_size`, `norm_eps`, `rope_theta`, and a `moe`
 * block. Every key is flattened by dotted path as config.json's are (`moe.num_experts`,
 * `gdp.num_householder`, `hybrid_layer_pattern`, `vision_encoder.*`, `quantization.*`), and the
 * typed fields are read from the Mistral names (vLLM's own mapping:
 * vllm/transformers_utils/configs/mistral.py, adapt_config_dict). The arch id is not stated; it is
 * recognised from the blocks a family alone carries, and `--arch` overrides it. `quantization` is
 * deliberately not `quantization_config`: the release's MXFP8 block describes the trainer's
 * numerics, while the stored trunk is BF16 (the MistralLarge5 specification), so the descriptor stays
 * "" and each weight states its own encoding (detect_import, Import::MistralMx). */
int meta_from_params_json(const std::string& dir, MetaOwn* out) {
    const std::string path = dir + "/params.json";
    Json j;
    std::string why;
    const int rc = read_checkpoint_json(path, &j, &why);
    if (rc == RAD_E_NOTFOUND) return RAD_E_NOTFOUND;
    if (rc != RAD_OK) {
        RAD_ERR("%s: %s", path.c_str(), why.c_str());
        return rc;
    }
    if (!j.is_object()) {
        RAD_ERR("%s: not a JSON object", path.c_str());
        return RAD_E_FORMAT;
    }
    flatten_json(j, "", out);
    out->set("mistral.params_json", "1");      /* provenance: the meta came from params.json */

    auto gi = [&](const char* k, int64_t dflt) -> int64_t {
        const char* v = out->get(k);
        return v && *v ? strtoll(v, nullptr, 10) : dflt;
    };
    auto gf = [&](const char* k, double dflt) -> double {
        const char* v = out->get(k);
        return v && *v ? strtod(v, nullptr) : dflt;
    };

    /* NemoChonk (Mistral's hybrid: gated delta product `M`, sparse attention `*`, latent MoE `E`,
     * dense `-`, over a 3-stream wide residual). Its params.json is the only place the family is
     * named, by these blocks together (the MistralLarge5 specification). */
    const bool mistrallarge5 = out->has("hybrid_layer_pattern") && out->has("gdp.num_householder") &&
                           out->has("residual.wide_residual.num_residuals");
    out->arch = mistrallarge5 ? "mistrallarge5" : "mistral";
    out->set("model_type", out->arch);
    if (!mistrallarge5)
        RAD_INFO("%s: a Mistral params.json of no family recognised here; arch 'mistral' "
                 "(pass --arch to name the plugin)", path.c_str());

    RadModelMeta& m = out->m;
    m.n_layers  = gi("n_layers", 0);
    m.n_embd    = gi("dim", 0);
    m.n_head    = gi("n_heads", 0);
    m.n_head_kv = gi("n_kv_heads", m.n_head);
    m.head_dim  = gi("head_dim", m.n_head ? m.n_embd / m.n_head : 0);
    /* n_ff is the dense FFN's width: `hidden_dim`, which vLLM's adapt_config_dict maps to
     * intermediate_size (vllm-fork transformers_utils/configs/mistral.py, "hidden_dim":
     * "intermediate_size"), as meta_from_config_json reads it. One routed expert's width
     * (`moe.expert_hidden_dim`, vLLM's moe_intermediate_size) stays in the free-form table, where
     * the mistrallarge5 plugin reads it for ff_exp. NemoChonk-Nano: n_ff 12288, experts 4096. */
    m.n_expert        = gi("moe.num_experts", 0);
    m.n_expert_used   = gi("moe.num_experts_per_tok", 0);
    m.n_expert_shared = m.n_expert ? gi("moe.num_shared_experts", 0) : 0;
    /* Validate optional per-layer routed expert width overrides (`moe.expert_hidden_dim_per_layer.<L>`).
     * The scalar `moe.expert_hidden_dim` stays intact for uniform containers and for shared_ff. */
    {
        static constexpr std::string_view kPfx = "moe.expert_hidden_dim_per_layer.";
        for (size_t i = 0; i < out->keys.size(); ++i) {
            const std::string& k = out->keys[i];
            if (!k.starts_with(kPfx)) continue;
            const char* sfx = k.c_str() + kPfx.size();
            char* ke = nullptr;
            const long long lay = std::strtoll(sfx, &ke, 10);
            if (!*sfx || !ke || *ke || lay < 0) {
                RAD_ERR("%s: invalid per-layer expert width key '%s'", path.c_str(), k.c_str());
                return RAD_E_FORMAT;
            }
            const char* vs = out->vals[i].c_str();
            char* ve = nullptr;
            const long long w = std::strtoll(vs, &ve, 10);
            if (!*vs || !ve || *ve || w <= 0) {
                RAD_ERR("%s: '%s' is '%s'; expected a positive integer", path.c_str(), k.c_str(),
                        vs);
                return RAD_E_FORMAT;
            }
        }
    }
    m.n_ff            = gi("hidden_dim", 0);
    m.n_vocab     = gi("vocab_size", 0);
    m.n_ctx_train = gi("max_position_embeddings", 0);
    m.rms_eps     = (float)gf("norm_eps", 1e-5);
    m.rope_theta  = (float)gf("rope_theta", 10000.0);
    m.rope_scale  = 1.0f;

    /* A Pixtral tower (`vision_encoder`): the core finds a checkpoint's tower by
     * `vision_config.patch_size` / `vision_config.image_size` (rad-convert declares the encoder,
     * the engine sizes its pass), so the two are mirrored under that spelling. The plugin and the
     * processor read the block itself (arch/mistrallarge5/rad_block_vision.h,
     * mm::VisionConfig::from_meta). */
    if (gi("vision_encoder.hidden_size", 0) > 0) {
        if (const char* v = out->get("vision_encoder.patch_size")) out->set("vision_config.patch_size", v);
        if (const char* v = out->get("vision_encoder.image_size")) out->set("vision_config.image_size", v);
    }

    out->quant = quant_descriptor(*out);
    out->finish();
    return RAD_OK;
}

/* The quantisation descriptor, which with the architecture selects the plugin (spec §2.4): the
 * quant_method plus its fmt ("fp8_e4m3"), so the checkpoint, not a flag, distinguishes fp8 from
 * bf16 releases. transformers' fine-grained FP8 states no fmt (Qwen3.8-Flash-Next-FP8's config)
 * and is always E4M3, so a bare "fp8" is "fp8_e4m3", as a release that states it is.
 *
 * A Gemma 4 E2B/E4B checkpoint states no quantization_config: it is a bf16 release that
 * arch/gemma4_bf16 serves under "compressed-tensors", so it needs no
 * `--set quantization_config.quant_method=compressed-tensors`. Its per-layer embeddings or shared
 * KV layers name the E form; arch/gemma4 serves only the 26B-A4B/31B shape and refuses those two
 * keys, so the bare (gemma4, "") descriptor must not win. */
std::string quant_descriptor(const MetaOwn& m) {
    std::string q;
    if (const char* qm = m.get("quantization_config.quant_method")) {
        q = qm;
        const char* fm = m.get("quantization_config.fmt");
        if (!fm && q == "fp8") fm = "e4m3";
        if (fm) { q += "_"; q += fm; }
        return q;
    }
    if (m.arch == "gemma4") {
        auto gi = [&](const char* k) -> int64_t {
            const char* v = m.get(std::string("text_config.") + k);
            if (!v) v = m.get(k);
            return v ? std::strtoll(v, nullptr, 10) : 0;
        };
        if (gi("hidden_size_per_layer_input") > 0 || gi("num_kv_shared_layers") > 0)
            q = "compressed-tensors";
    }
    return q;
}

/* The divisor a qwen4exp n-gram table of `rows` rows was padded to. The reference pads the hashed
 * vocabulary (the last head's offset plus its size) up to a multiple of
 * make_ngram_vocab_size_divisible_by, 512 for Qwen4-35B-A3B, which llama.cpp's GGUF does not
 * carry: the smallest power of two from 128 that pads the total to exactly `rows`. 0 when none
 * does, or the file has no hash arrays. */
static int64_t qwen4exp_table_divisor(const GgufFile& g, int64_t rows) {
    std::vector<int64_t> vsz, off;
    if (!g.get_i64s("qwen4exp.ple.head_vocab_sizes", &vsz) ||
        !g.get_i64s("qwen4exp.ple.head_offsets", &off) || vsz.empty() || vsz.size() != off.size())
        return 0;
    const int64_t total = off.back() + vsz.back();
    for (int64_t d = 128; d <= ((int64_t)1 << 20); d *= 2)
        if (total > 0 && (total + d - 1) / d * d == rows) return d;
    return 0;
}

/* A llama or gemma3 GGUF in llama.cpp's tensor names (it has its embedding or first norm under
 * them), which Checkpoint::llama_cpp_layouts reads under the release's names for the stock
 * arch/llama_fp8 or arch/gemma3. A file in other names is read as it is. `find` looks a name up
 * across a split's parts. */
template <class Find>
static bool gguf_llama_cpp_named(const std::string& arch, Find&& find) {
    return (arch == "llama" || arch == "gemma3") &&
           (find("token_embd.weight") || find("blk.0.attn_norm.weight"));
}

int meta_from_gguf(GgufFile& g, MetaOwn* out, const std::vector<const GgufFile*>& parts) {
    if (!g.get_str("general.architecture", &out->arch)) {
        RAD_ERR("the GGUF has no general.architecture, so no architecture plugin can be chosen");
        return RAD_E_FORMAT;
    }
    g.get_str("general.name", &out->name);

    /* Dimensions come from GGUF's `<arch>.<field>` keys, so one plugin covers a family; other keys
     * pass through in the free-form list. */
    const std::string a = out->arch;
    if (a == "hy_v3") out->arch = "hyv3";
    if (a == "bailingmoe3") out->arch = "bailinghybrid";
    if (a == "muse-glimmer") out->arch = "museglimmer";
    if (a == "nemotron_h_moe") out->arch = "nemotronh";
    auto gi = [&](const char* suffix, int64_t dflt) -> int64_t {
        int64_t v = 0;
        return g.get_i64(a + "." + suffix, &v) ? v : dflt;
    };
    auto gf = [&](const char* suffix, double dflt) -> double {
        double v = 0;
        return g.get_f64(a + "." + suffix, &v) ? v : dflt;
    };
    auto tensor = [&](std::string_view name) -> const GgufTensor* {
        const GgufTensor* t = g.tensor(name);
        for (size_t i = 0; !t && i < parts.size(); ++i) t = parts[i]->tensor(name);
        return t;
    };

    RadModelMeta& m = out->m;
    m.n_layers    = gi("block_count", 0);
    m.n_embd      = gi("embedding_length", 0);
    m.n_head      = gi("attention.head_count", 0);
    m.n_head_kv   = gi("attention.head_count_kv", m.n_head);
    m.head_dim    = gi("attention.key_length", m.n_head ? m.n_embd / m.n_head : 0);
    m.n_ff        = gi("feed_forward_length", 0);
    m.n_ctx_train = gi("context_length", 0);
    m.n_expert       = gi("expert_count", 0);
    m.n_expert_used  = gi("expert_used_count", 0);
    m.n_expert_shared= gi("expert_shared_count", 0);
    m.rms_eps     = (float)gf("attention.layer_norm_rms_epsilon", 1e-6);
    m.rope_theta  = (float)gf("rope.freq_base", 10000.0);
    m.rope_scale  = 1.0f;

    /* Rotary scaling, rewritten as config.json keys so one reader handles both formats
     * (arch/common/rad_arch.h, yarn_from). llama.cpp's YaRN attn_factor, ext_factor and log
     * multiplier have no config.json spelling, so a non-neutral value is refused rather than
     * served as plain YaRN. */
    {
        /* As llama.cpp reads it: type defaults to linear, the factor is rope.scaling.factor or
         * rope.scale_linear, and 0 or 1 means none. */
        std::string type = "linear";
        g.get_str(a + ".rope.scaling.type", &type);
        const double factor = gf("rope.scaling.factor", gf("rope.scale_linear", 0.0));
        const bool none = type == "none" || (type == "linear" && (factor == 0.0 || factor == 1.0));
        if (!none) {
            const struct { const char* key; double neutral; } kOff[] = {
                { "rope.scaling.attn_factor", 1.0 }, { "rope.scaling.yarn_attn_factor", 1.0 },
                { "rope.scaling.yarn_log_multiplier", 0.0 } };
            for (const auto& k : kOff)
                if (gf(k.key, k.neutral) != k.neutral) {
                    RAD_ERR("the GGUF sets %s.%s = %g; that modifier of the rotary's scaling is "
                            "not implemented", a.c_str(), k.key, gf(k.key, k.neutral));
                    return RAD_E_UNSUPPORTED;
                }
            const double ext = gf("rope.scaling.yarn_ext_factor", -1.0);
            if (ext >= 0.0 && ext != 1.0) {
                RAD_ERR("the GGUF sets %s.rope.scaling.yarn_ext_factor = %g; YaRN is implemented "
                        "at extrapolation factor 1", a.c_str(), ext);
                return RAD_E_UNSUPPORTED;
            }
            out->kv("rope_scaling.type", type);
            if (factor != 0.0) out->kv("rope_scaling.factor", fmt("%.17g", factor));
            const int64_t orig = gi("rope.scaling.original_context_length", 0);
            if (orig > 0) out->kv("rope_scaling.original_max_position_embeddings",
                                  fmt("%lld", (long long)orig));
            for (const char* beta : { "beta_fast", "beta_slow" }) {
                const double v = gf((std::string("rope.scaling.yarn_") + beta).c_str(), 0.0);
                if (v != 0.0) out->kv(std::string("rope_scaling.") + beta, fmt("%.17g", v));
            }
        }
    }

    std::vector<std::string> toks;
    if (g.get_strs("tokenizer.ggml.tokens", &toks)) m.n_vocab = (int64_t)toks.size();
    if (m.n_vocab == 0) m.n_vocab = gi("vocab_size", 0);
    if (a == "hy_v3") {
        /* GGUF keeps reserved vocabulary rows beyond the tokenizer string array. The model matrices
         * are authoritative for the row count (Hy-Memory has 120832 rows and 120818 strings). */
        const GgufTensor* emb = tensor("token_embd.weight");
        if (emb && emb->n_dims >= 2) m.n_vocab = emb->ne[1];

        int64_t gating = 0, norm = 0;
        double route_scale = 1.0;
        g.get_i64("hy_v3.expert_gating_func", &gating);
        g.get_i64("hy_v3.expert_weights_norm", &norm);
        g.get_f64("hy_v3.expert_weights_scale", &route_scale);
        const int64_t expert_width = gi("expert_feed_forward_length", 0);
        const int64_t shared_width = gi("expert_shared_feed_forward_length", 0);
        out->kv("qk_norm", tensor("blk.0.attn_q_norm.weight") &&
                             tensor("blk.0.attn_k_norm.weight") ? "1" : "0");
        out->kv("moe_router_use_sigmoid", gating == 2 ? "1" : "0");
        out->kv("moe_router_enable_expert_bias", tensor("blk.1.exp_probs_b") ? "1" : "0");
        out->kv("enable_moe_fp32_combine", shared_width > 0 ? "1" : "0");
        out->kv("route_norm", norm ? "1" : "0");
        out->kv("router_scaling_factor", fmt("%.17g", route_scale));
        out->kv("first_k_dense_replace", tensor("blk.0.ffn_gate.weight") &&
                                           tensor("blk.1.ffn_gate_inp.weight") ? "1" : "0");
        out->kv("num_shared_experts", shared_width > 0 ? "1" : "0");
        out->kv("expert_hidden_dim", fmt("%lld", (long long)expert_width));
        out->kv("moe_intermediate_size", fmt("%lld", (long long)(2 * expert_width)));
        out->kv("num_experts", fmt("%lld", (long long)m.n_expert));
        out->kv("num_experts_per_tok", fmt("%lld", (long long)m.n_expert_used));
        out->kv("attention_bias", "0");
        out->kv("mlp_bias", "0");
    }
    if (a == "qwen4exp") {
        /* Qwen4-Exp's GGUF carries the routed expert width, not a generic feed_forward_length:
         * every layer is an MoE layer and the expert width is the model's FF width. geom_from
         * refuses n_ff = 0, so map it here. The plugin also gets a marker for its GGUF source
         * names. */
        m.n_ff = gi("expert_feed_forward_length", m.n_ff);
        out->kv("gguf_source", "1");
        /* llama.cpp's converter counts the MTP block in block_count: `nextn_predict_layers` blocks
         * after the trunk (blk.40 of Qwen4-35B-A3B's 41). No mtp_num_hidden_layers is spelled
         * here, so the trunk is the blocks before it; counted in, the MTP block would be read as
         * one more trunk layer. One block with the head's projection is the draft head the plugin
         * reads, stated as mtp_num_hidden_layers; anything else is named as unread. */
        if (const int64_t nextn = gi("nextn_predict_layers", 0); nextn != 0) {
            if (nextn < 0 || nextn >= m.n_layers) {
                RAD_ERR("qwen4exp: nextn_predict_layers %lld leaves no trunk of block_count %lld",
                        (long long)nextn, (long long)m.n_layers);
                return RAD_E_FORMAT;
            }
            m.n_layers -= nextn;
            if (nextn == 1 &&
                tensor(fmt("blk.%lld.nextn.eh_proj.weight", (long long)m.n_layers).c_str()))
                out->kv("qwen4exp.mtp_num_hidden_layers", "1");
        }

        /* The plugin reads the checkpoint's Hugging Face config names; llama.cpp spells the same
         * facts under qwen4exp.*. Re-spell them here so one declaration serves both sources. */
        auto alias_i = [&](const char* gguf, const char* kv, int64_t dflt = 0) {
            out->kv(kv, fmt("%lld", (long long)gi(gguf, dflt)));
        };
        alias_i("hyper_connection.count", "qwen4exp.hc_count");
        alias_i("hyper_connection.low_rank", "qwen4exp.hc_lowrank");
        const int64_t ssm_state = gi("ssm.state_size", 0);
        const int64_t ssm_inner = gi("ssm.inner_size", 0);
        const int64_t value_head_dim = gi("ssm.value_head_dim", ssm_state);
        if (ssm_state <= 0 || ssm_inner <= 0 || value_head_dim <= 0) {
            RAD_ERR("qwen4exp: ssm.state_size, ssm.inner_size and ssm.value_head_dim must be "
                    "positive");
            return RAD_E_FORMAT;
        }
        if (ssm_inner % value_head_dim != 0) {
            RAD_ERR("qwen4exp: ssm.inner_size %lld is not a multiple of ssm.value_head_dim %lld",
                    (long long)ssm_inner, (long long)value_head_dim);
            return RAD_E_FORMAT;
        }
        alias_i("ssm.state_size", "qwen4exp.ssm.key_head_dim");
        out->kv("qwen4exp.ssm.value_head_dim", fmt("%lld", (long long)value_head_dim));
        alias_i("ssm.group_count", "qwen4exp.ssm.key_head_count");
        out->kv("qwen4exp.ssm.value_head_count",
                fmt("%lld", (long long)(ssm_inner / value_head_dim)));
        alias_i("ssm.conv_kernel", "qwen4exp.ssm.conv_kernel");
        alias_i("attention.indexer.head_count", "qwen4exp.indexer_n_heads");
        alias_i("attention.indexer.key_length", "qwen4exp.indexer_head_dim");
        alias_i("attention.indexer.top_k", "qwen4exp.indexer_budget");
        /* The GGUF stores one ratio a layer in qwen4exp.attention.compress_ratios; the QSA
         * geometry uses the ratio of the full-attention layers, which are the only entries
         * above 1. */
        const GgufKV* cr = g.find("qwen4exp.attention.compress_ratios");
        int64_t ratio = 0;
        if (cr && cr->is_array)
            for (int64_t v : cr->i) {
                if (v <= 1) continue;
                if (ratio && v != ratio) {
                    RAD_ERR("qwen4exp.attention.compress_ratios has more than one ratio "
                            "(%lld and %lld)", (long long)ratio, (long long)v);
                    return RAD_E_UNSUPPORTED;
                }
                ratio = v;
            }
        if (ratio <= 0) {
            RAD_ERR("qwen4exp.attention.compress_ratios holds no ratio above 1");
            return RAD_E_FORMAT;
        }
        out->kv("qwen4exp.indexer_compress_ratio", fmt("%lld", (long long)ratio));
        /* The GGUF's `embedding_length_per_layer_input` is the table's row width (one head's
         * width), while the plugin's `ple_embed_dim` is the concatenated width of every head the
         * gather reads per token. With `ngram - 1` blocks of `heads_per_ngram`, that is
         * `(ngram - 1) * heads_per_ngram` rows of `embedding_length_per_layer_input` values. */
        const int64_t ple_ngram = gi("ple.ngram_size", 0);
        const int64_t ple_per = gi("ple.heads_per_ngram", 0);
        const int64_t ple_heads = (ple_ngram > 0 ? ple_ngram - 1 : 0) * ple_per;
        const int64_t ple_row = gi("embedding_length_per_layer_input", 0);
        if (ple_heads > 0 && ple_row > 0)
            out->kv("qwen4exp.ple_embed_dim",
                    fmt("%lld", (long long)(ple_heads * ple_row)));
        alias_i("ple.ngram_size", "qwen4exp.ngram_size");
        alias_i("ple.heads_per_ngram", "qwen4exp.heads_per_ngram");
        {
            int64_t eos = -1;
            if (!g.get_i64("qwen4exp.ple.eos_token_id", &eos))
                g.get_i64("tokenizer.ggml.eos_token_id", &eos);
            if (eos >= 0) out->kv("qwen4exp.eos_token_id", fmt("%lld", (long long)eos));
        }
        alias_i("ple.conv_kernel", "qwen4exp.ple_conv_kernel_size");
        /* The hash's table is padded to the divisor the container states; the first head's
         * vocabulary size is the base the prime search starts from. The plugin derives the row
         * count, so check the source table against the stated divisor here. llama.cpp's file
         * states none; its table's row count implies it (qwen4exp_table_divisor), and 128 stands
         * where it does not. */
        int64_t ngram_div = gi("make_ngram_vocab_size_divisible_by", 0);
        if (const GgufTensor* table = tensor("per_layer_token_embd.weight");
            ngram_div == 0 && table && table->n_dims >= 2)
            ngram_div = qwen4exp_table_divisor(g, (int64_t)table->ne[1]);
        if (ngram_div == 0) ngram_div = 128;
        int64_t ngram_base = gi("ngram_vocab_size_base", 0);
        if (ngram_base <= 0) {
            if (const GgufKV* vs = g.find("qwen4exp.ple.head_vocab_sizes"))
                if (!vs->i.empty()) ngram_base = vs->i.front();
        }
        if (ngram_div <= 0) {
            RAD_ERR("qwen4exp.make_ngram_vocab_size_divisible_by must be positive");
            return RAD_E_FORMAT;
        }
        out->kv("qwen4exp.make_ngram_vocab_size_divisible_by", fmt("%lld", (long long)ngram_div));
        if (ngram_base > 0)
            out->kv("qwen4exp.ngram_vocab_size_base", fmt("%lld", (long long)ngram_base));
        if (const GgufTensor* table = tensor("per_layer_token_embd.weight");
            table && table->n_dims >= 2 && table->ne[1] % ngram_div != 0) {
            RAD_ERR("per_layer_token_embd.weight has %lld rows, not a multiple of the PLE "
                    "divisor %lld", (long long)table->ne[1], (long long)ngram_div);
            return RAD_E_FORMAT;
        }
        /* The rotary width is stored as a count, not a fraction of the head. */
        {
            const int64_t rope_dims = gi("rope.dimension_count", 0);
            if (rope_dims > 0 && m.head_dim > 0)
                out->kv("text_config.rope_parameters.partial_rotary_factor",
                        fmt("%.17g", (double)rope_dims / (double)m.head_dim));
        }
        /* M-RoPE: the GGUF's dimension_sections are the four section widths; the last is zero
         * padding for a text-only release. Qwen3.8's rotary is interleaved, so every attention
         * kernel must split the 64 rotary dims into the three planes by these sections. */
        if (const GgufKV* ds = g.find("qwen4exp.rope.dimension_sections");
            ds && ds->i.size() >= 3) {
            std::string s;
            int kept = 0;
            for (const int64_t v : ds->i) {
                if (v <= 0) continue;
                if (kept == 3) break;
                s += fmt("%s%lld", kept ? " " : "", (long long)v);
                ++kept;
            }
            if (kept == 3) {
                out->kv("rope_parameters.mrope_section", s);
                out->kv("text_config.rope_parameters.mrope_section", s);
                out->kv("rope_parameters.mrope_interleaved", "1");
                out->kv("text_config.rope_parameters.mrope_interleaved", "1");
            }
        }
        /* The delta net's output gate is sigmoid in this family (the checkpoint's
         * `output_gate_type`), and the GGUF does not carry the field. */
        out->kv("output_gate_type", "sigmoid");
        /* The GGUF's `ple.layers` is zero-indexed (the shipped file names `blk.1.ple_*`), while
         * the plugin takes the reference's one-indexed `ple_layer_ids` and subtracts one. */
        if (const GgufKV* e = g.find("qwen4exp.ple.layers"); e && e->is_array && !e->i.empty()) {
            std::string s;
            for (size_t j = 0; j < e->i.size(); ++j)
                s += fmt("%s%lld", j ? "," : "", (long long)(e->i[j] + 1));
            out->kv("ple_layer_ids", s);
        }
    }
    if (a == "qwen35") {
        /* Dense Qwen3.5 / 3.6 / 3.8 as llama.cpp converts it (conversion/qwen.py,
         * Qwen3_5TextModel), read for arch/qwen35_fp8 under the release's tensor names
         * (Checkpoint::qwen35_layouts). The plugin reads the geometry from the qwen35.* keys as they
         * are, except what follows. */
        /* llama.cpp undoes a Hadamard folding of the weights in its matrix products
         * (load_hparams_hadamard); the folded weights alone are another model. The version names
         * the form, which qwen35_hadamard checks; keys without one say only that there is a fold. */
        for (const GgufKV& kv : g.kv())
            if (kv.key.starts_with("prism.hadamard.") && !g.find("prism.hadamard.version")) {
                RAD_ERR("qwen35: the GGUF's weights are folded with a Walsh-Hadamard transform "
                        "(%s) and it states no prism.hadamard.version", kv.key.c_str());
                return RAD_E_UNSUPPORTED;
            }
        if (int64_t causal = 1; g.get_i64("qwen35.attention.causal", &causal) && !causal) {
            RAD_ERR("qwen35: attention.causal is false; arch/qwen35_fp8 serves causal attention");
            return RAD_E_UNSUPPORTED;
        }
        /* The token table's rows, which pad the tokenizer's strings. */
        if (const GgufTensor* emb = tensor("token_embd.weight"); emb && emb->n_dims >= 2)
            m.n_vocab = emb->ne[1];
        /* block_count counts the MTP block after the trunk. */
        const int64_t nextn = gi("nextn_predict_layers", 0);
        if (nextn < 0 || nextn > 1 || nextn >= m.n_layers) {
            RAD_ERR("qwen35: nextn_predict_layers %lld of block_count %lld; one MTP block after a "
                    "trunk is read", (long long)nextn, (long long)m.n_layers);
            return RAD_E_FORMAT;
        }
        m.n_layers -= nextn;
        const int64_t hk = gi("ssm.group_count", 0), hv = gi("ssm.time_step_rank", 0);
        const int64_t dk = gi("ssm.state_size", 0), inner = gi("ssm.inner_size", 0);
        if (hk <= 0 || hv <= 0 || hv > 4096 || hv % hk || dk <= 0 || dk > 65536 ||
            inner != hv * dk) {
            RAD_ERR("qwen35: ssm.group_count %lld, time_step_rank %lld, state_size %lld and "
                    "inner_size %lld do not describe whole value heads over whole key groups",
                    (long long)hk, (long long)hv, (long long)dk, (long long)inner);
            return RAD_E_FORMAT;
        }
        /* The rotary is always interleaved M-RoPE; the sections' fourth entry is padding. */
        if (std::vector<int64_t> sec; g.get_i64s("qwen35.rope.dimension_sections", &sec)) {
            std::erase_if(sec, [](int64_t v) { return v <= 0; });
            if (sec.size() != 3) {
                RAD_ERR("qwen35: rope.dimension_sections names %zu sections, not 3", sec.size());
                return RAD_E_FORMAT;
            }
            out->kv("rope_parameters.mrope_section",
                    fmt("%lld %lld %lld", (long long)sec[0], (long long)sec[1], (long long)sec[2]));
            out->kv("rope_parameters.mrope_interleaved", "1");
        }
        /* prism-ml's Ternary Bonsai 2 and 2.5 store every linear, the token table and the head as
         * W diag(s) H, H the normalised Hadamard matrix on blocks of block_size columns and s a
         * +-1 a column. The weights stay as stored and the container says so: this descriptor and
         * the hadamard.signs.<width> tensors (Checkpoint::qwen35_hadamard, which checks both). */
        if (g.find("prism.hadamard.version")) {
            out->kv("quantization_config.quant_method", "w2a8");
            out->kv("quantization_config.fmt", "hadamard");
            int64_t block = 0;
            g.get_i64("prism.hadamard.block_size", &block);
            out->kv("quantization_config.hadamard_block", fmt("%lld", (long long)block));
        }
    }
    if (a == "bailingmoe3") {
        /* Ling 3.0 (the arch alias above): the release GGUF spells the family's keys
         * bailingmoe3.*, and the plugin (arch/bailing_hybrid) reads them as the checkpoint's
         * config.json names, so the reader re-spells them here and one plugin serves both
         * formats. eps and rope_theta take the generic paths above. Four of the family's
         * design choices the GGUF does not carry are Ling 3.0's, stated as constants. */
        /* Bounds on the family gates too (see bailingmoe3_layouts): the layout rebuild's
         * products -- heads * (nope + rope) rows, the fused kv's heads * 256 * latent -- are
         * int64 products of these values handed to sized allocations, so the widths they are
         * built from may not roam free. 128/64 is the shipped geometry. */
        if (gi("kda.head_dim", 0) <= 0 || gi("kda.head_dim", 0) > 512 ||
            gi("rope.dimension_count", 0) <= 0 || gi("rope.dimension_count", 0) > 256 ||
            gi("attention.key_length_mla", 0) <= gi("rope.dimension_count", 0) ||
            gi("attention.key_length_mla", 0) > 65536)
            return RAD_E_FORMAT;
        out->kv("num_attention_heads", fmt("%lld", (long long)m.n_head));
        /* The typed head_dim the generic pass fell back to (the MLA query width) is not the
         * KDA head the plugin asserts; rad-convert publishes the typed fields before the kv
         * table, and lookups take the first row, so the typed field must carry the 128. */
        out->m.head_dim = (int)gi("kda.head_dim", 0);
        out->kv("head_dim", fmt("%lld", (long long)gi("kda.head_dim", 0)));
        /* The GGUF's key_length_mla is the full query (nope + rotary); the plugin's
         * qk_nope_head_dim is the rotary part subtracted. */
        out->kv("qk_nope_head_dim",
                fmt("%lld", (long long)(gi("attention.key_length_mla", 0) - gi("rope.dimension_count", 0))));
        out->kv("qk_rope_head_dim", fmt("%lld", (long long)gi("rope.dimension_count", 0)));
        out->kv("v_head_dim", fmt("%lld", (long long)gi("attention.value_length_mla", 0)));
        out->kv("kv_lora_rank", fmt("%lld", (long long)gi("attention.kv_lora_rank", 0)));
        out->kv("q_lora_rank", fmt("%lld", (long long)gi("attention.q_lora_rank", 0)));
        out->kv("num_experts", fmt("%lld", (long long)m.n_expert));
        out->kv("num_experts_per_tok", fmt("%lld", (long long)m.n_expert_used));
        out->kv("n_group", fmt("%lld", (long long)gi("expert_group_count", 0)));
        out->kv("topk_group", fmt("%lld", (long long)gi("expert_group_used_count", 0)));
        out->kv("moe_intermediate_size", fmt("%lld", (long long)gi("expert_feed_forward_length", 0)));
        out->kv("moe_shared_expert_intermediate_size",
                fmt("%lld", (long long)gi("expert_shared_feed_forward_length", 0)));
        out->kv("num_shared_experts", fmt("%lld", (long long)m.n_expert_shared));
        out->kv("intermediate_size", fmt("%lld", (long long)m.n_ff));
        out->kv("first_k_dense_replace", fmt("%lld", (long long)gi("leading_dense_block_count", 0)));
        out->kv("short_conv_kernel_size", fmt("%lld", (long long)gi("ssm.conv_kernel", 0)));
        out->kv("kda_lower_bound", fmt("%.17g", gf("kda.gate_lower_bound", 0.0)));
        out->kv("routed_scaling_factor", fmt("%.17g", gf("expert_weights_scale", 1.0)));
        out->kv("norm_topk_prob", fmt("%lld", (long long)gi("expert_weights_norm", 0)));
        out->kv("kda_safe_gate", fmt("%lld", (long long)gi("kda.safe_gate", 0)));
        out->kv("layer_group_size", "4");
        out->kv("no_kda_lora", "1");
        out->kv("rope_interleave", "1");
        out->kv("gated_attention_proj_granularity_type", "head_wise");
        out->kv("num_nextn_predict_layers", "0");
        /* The plugin picks its checkpoint names from this: the GGUF spells the family's tensors
         * blk. and ssm. names (and carries the layouts bailingmoe3_layouts rebuilds), the safetensors
         * their config.json spellings. */
        out->kv("gguf_source", "1");
        std::string gating = "sigmoid";
        g.get_str("bailingmoe3.expert_gating_func", &gating);
        out->kv("score_function", gating);
    }

    if (a == "muse-glimmer") {
        /* Muse Glimmer (llama.cpp's conversion/muse_glimmer.py). The plugin (arch/museglimmer)
         * reads the release's config.json names, so the facts the GGUF spells under
         * muse-glimmer.* are re-spelled here; what the converter folded into tensors (the q/k
         * rows' rope order, the norms' +1, qk_scale_factor as a synthesized q norm) is undone in
         * museglimmer_layouts. Each key changes the mathematics, so an absent one is refused
         * rather than given a default: llama.cpp's own defaults (a softcap of 30, for one) are
         * not the family's. */
        double logit_scale = 0.0, softcap = 0.0, eps = 0.0;
        int64_t window = 0;
        auto positive = [&](const char* key, double* v) {
            return g.get_f64(key, v) && *v > 0.0 && std::isfinite(*v);
        };
        if (!positive("muse-glimmer.logit_scale", &logit_scale) ||
            !positive("muse-glimmer.final_logit_softcapping", &softcap) ||
            !positive("muse-glimmer.attention.layer_norm_rms_epsilon", &eps) ||
            !g.get_i64("muse-glimmer.attention.sliding_window", &window) || window <= 0) {
            RAD_ERR("muse-glimmer: logit_scale (%g), final_logit_softcapping (%g), "
                    "attention.layer_norm_rms_epsilon (%g) and attention.sliding_window (%lld) "
                    "must all be stated, positive and finite", logit_scale, softcap, eps,
                    (long long)window);
            return RAD_E_FORMAT;
        }
        if (m.n_layers < 1 || m.n_layers > 4096) {
            RAD_ERR("muse-glimmer: block_count %lld is out of range (1..4096)",
                    (long long)m.n_layers);
            return RAD_E_FORMAT;
        }
        /* Rotary on the whole head, and only on the sliding layers: llama.cpp ropes a layer
         * where it slides (rope_pattern = is_swa) at rope.freq_base_swa, else rope.freq_base;
         * the full layers are NoPE, as layer_rope_theta's zeros say in the release. */
        const int64_t rope_dims = gi("rope.dimension_count", m.head_dim);
        if (rope_dims != m.head_dim) {
            RAD_ERR("muse-glimmer: rope.dimension_count %lld; the family rotates the whole "
                    "%lld-wide head", (long long)rope_dims, (long long)m.head_dim);
            return RAD_E_UNSUPPORTED;
        }
        /* The plugin's one head_dim sizes q, k and v alike. */
        const int64_t v_dim = gi("attention.value_length", m.head_dim);
        if (v_dim != m.head_dim) {
            RAD_ERR("muse-glimmer: attention.value_length %lld differs from key_length %lld; "
                    "the family's v heads are as wide as its k heads", (long long)v_dim,
                    (long long)m.head_dim);
            return RAD_E_UNSUPPORTED;
        }
        const double theta = gf("rope.freq_base_swa", gf("rope.freq_base", 0.0));
        if (!(theta > 0.0)) {
            RAD_ERR("muse-glimmer: no positive rope.freq_base_swa or rope.freq_base");
            return RAD_E_FORMAT;
        }
        /* attention.sliding_window_pattern: one bool a layer (true slides), or, as llama.cpp
         * reads it, a period n whose last layer is full; absent, the period is 4. */
        std::vector<bool> slides((size_t)m.n_layers);
        const GgufKV* pat = g.find("muse-glimmer.attention.sliding_window_pattern");
        if (pat && pat->is_array) {
            if (pat->type != GGUF_BOOL || (int64_t)pat->i.size() != m.n_layers) {
                RAD_ERR("muse-glimmer.attention.sliding_window_pattern holds %zu entries of type "
                        "%u; %lld bools were expected", pat->i.size(), pat->type,
                        (long long)m.n_layers);
                return RAD_E_FORMAT;
            }
            for (int64_t l = 0; l < m.n_layers; ++l) slides[(size_t)l] = pat->i[(size_t)l] != 0;
        } else {
            if (pat && pat->i.size() != 1) {
                RAD_ERR("muse-glimmer.attention.sliding_window_pattern (type %u) is neither one "
                        "bool a layer nor one period", pat->type);
                return RAD_E_FORMAT;
            }
            const int64_t n = pat ? pat->i[0] : 4;
            if (n < 0) {
                RAD_ERR("muse-glimmer.attention.sliding_window_pattern is %lld", (long long)n);
                return RAD_E_FORMAT;
            }
            for (int64_t l = 0; l < m.n_layers; ++l)
                slides[(size_t)l] = n == 0 || l % n < n - 1;
        }
        std::string kinds;
        for (int64_t l = 0; l < m.n_layers; ++l)
            kinds += fmt("%s%s", l ? " " : "",
                         slides[(size_t)l] ? "sliding_attention" : "full_attention");
        out->kv("layer_types", kinds);
        m.rope_theta = (float)theta;   /* the header field says what the key says */
        out->kv("rope_theta", fmt("%.17g", theta));
        out->kv("output_multiplier", fmt("%.17g", logit_scale));
        out->kv("final_logit_softcapping", fmt("%.17g", softcap));
        out->kv("sliding_window", fmt("%lld", (long long)window));
        /* Not in the GGUF: llama.cpp's graph states the post norms' epsilon as a constant
         * (src/models/muse-glimmer.cpp), the release's config.json value. */
        out->kv("post_norm_eps", "1e-08");
        /* qk_scale_factor is museglimmer_layouts' to state: it reads it from the q norms. */
    }

    if (a == "nemotron_h_moe") {
        /* Nemotron-H MoE (Nemotron 3 Nano, Cascade-3), as llama.cpp's converter writes it
         * (convert_hf_to_gguf.py, NemotronHModel). arch/nemotronh reads the release's config.json
         * names, so they are spelled here from the GGUF's keys; nemotronh_layouts spells the
         * tensors. The block of each layer is not stated: llama.cpp gives every attention layer
         * its KV heads and every MLP or MoE layer its width, a zero for the others, and an MoE
         * layer a router. The values llama.cpp fixes for the architecture rather than reading
         * them (the SiLU Mamba activation, relu^2 experts, sigmoid routing) are stated as
         * constants, as its graph applies them. */
        const int64_t n_layer = m.n_layers;
        if (n_layer < 1 || n_layer > 4096) {
            RAD_ERR("nemotron_h_moe: block_count %lld is not a layer count", (long long)n_layer);
            return RAD_E_FORMAT;
        }
        if (m.n_expert < 0 || m.n_expert > 4096) {
            RAD_ERR("nemotron_h_moe: expert_count %lld is out of range (0..4096)",
                    (long long)m.n_expert);
            return RAD_E_FORMAT;
        }
        /* nemotronh_layouts sizes and moves the q and k rows by these. */
        if (m.head_dim < 1 || m.head_dim > 4096 || m.n_head < 0 || m.n_head > 4096) {
            RAD_ERR("nemotron_h_moe: attention.head_count %lld of key_length %lld are not attention "
                    "heads (up to 4096 of 1..4096)", (long long)m.n_head, (long long)m.head_dim);
            return RAD_E_FORMAT;
        }
        int64_t mtp = 0;
        if (g.get_i64(a + ".nextn_predict_layers", &mtp) && mtp != 0) {
            RAD_ERR("nemotron_h_moe: the GGUF carries %lld MTP layer(s) (nextn_predict_layers); "
                    "arch/nemotronh serves none", (long long)mtp);
            return RAD_E_UNSUPPORTED;
        }
        std::vector<int64_t> kv_heads, ff;
        if (!g.get_i64s(a + ".attention.head_count_kv", &kv_heads) ||
            !g.get_i64s(a + ".feed_forward_length", &ff) ||
            (int64_t)kv_heads.size() != n_layer || (int64_t)ff.size() != n_layer) {
            RAD_ERR("nemotron_h_moe: attention.head_count_kv and feed_forward_length must be "
                    "per-layer arrays of block_count (%lld) entries", (long long)n_layer);
            return RAD_E_FORMAT;
        }
        std::string pattern;
        int64_t kv = 0;
        for (int64_t l = 0; l < n_layer; ++l) {
            const bool router = tensor(fmt("blk.%lld.ffn_gate_inp.weight", (long long)l));
            if (kv_heads[(size_t)l] > 0 && ff[(size_t)l] > 0) {
                RAD_ERR("nemotron_h_moe: layer %lld states both KV heads and a feed-forward "
                        "width; a Nemotron-H block is one or the other", (long long)l);
                return RAD_E_FORMAT;
            }
            if (kv_heads[(size_t)l] > 0) {
                if (kv && kv != kv_heads[(size_t)l]) {
                    RAD_ERR("nemotron_h_moe: attention layers with %lld and %lld KV heads; "
                            "arch/nemotronh serves one count", (long long)kv,
                            (long long)kv_heads[(size_t)l]);
                    return RAD_E_UNSUPPORTED;
                }
                kv = kv_heads[(size_t)l];
                pattern += '*';
            } else if (ff[(size_t)l] > 0) {
                /* A dense MLP block ('-') is passed on; the plugin refuses it by name. */
                pattern += router ? 'E' : '-';
            } else {
                pattern += 'M';
            }
        }
        const int64_t expert_ff = gi("expert_feed_forward_length", 0);
        for (int64_t l = 0; l < n_layer; ++l)
            if (pattern[(size_t)l] == 'E' && ff[(size_t)l] != expert_ff) {
                RAD_ERR("nemotron_h_moe: MoE layer %lld is %lld wide and expert_feed_forward_length "
                        "is %lld; per-layer expert widths (Puzzle) are not read from a GGUF",
                        (long long)l, (long long)ff[(size_t)l], (long long)expert_ff);
                return RAD_E_UNSUPPORTED;
            }
        /* llama.cpp reads expert_used_count as one number or as one a layer; the plugin serves one,
         * so a list has to give every MoE layer the same. */
        std::vector<int64_t> used;
        if (g.get_i64s(a + ".expert_used_count", &used) && used.size() > 1) {
            int64_t one = 0;
            for (int64_t l = 0; l < n_layer; ++l) {
                if (pattern[(size_t)l] != 'E') continue;
                const int64_t u = (int64_t)used.size() == n_layer ? used[(size_t)l] : 0;
                if (u < 1 || (one && u != one)) {
                    RAD_ERR("nemotron_h_moe: expert_used_count is a list of %zu that does not give "
                            "every MoE layer one same count; arch/nemotronh serves one",
                            used.size());
                    return RAD_E_UNSUPPORTED;
                }
                one = u;
            }
            if (one) m.n_expert_used = one;
        }
        m.n_head_kv = kv;
        m.n_ff = expert_ff;
        const int64_t d_inner = gi("ssm.inner_size", 0), ssm_heads = gi("ssm.time_step_rank", 0);
        if (ssm_heads <= 0 || d_inner <= 0 || d_inner % ssm_heads) {
            RAD_ERR("nemotron_h_moe: ssm.inner_size %lld is not whole heads of ssm.time_step_rank "
                    "%lld", (long long)d_inner, (long long)ssm_heads);
            return RAD_E_FORMAT;
        }
        const int64_t value_len = gi("attention.value_length", m.head_dim);
        if (value_len != m.head_dim) {
            RAD_ERR("nemotron_h_moe: attention.value_length %lld differs from key_length %lld",
                    (long long)value_len, (long long)m.head_dim);
            return RAD_E_UNSUPPORTED;
        }
        /* The attention is unrotated (NoPE) and llama.cpp scales it by attention.scale when the
         * key is there, else by 1/sqrt(head_dim) as the release and the plugin do. */
        const double scale = gf("attention.scale", 0.0);
        if (scale != 0.0 && m.head_dim > 0 &&
            std::fabs(scale * std::sqrt((double)m.head_dim) - 1.0) > 1e-6) {
            RAD_ERR("nemotron_h_moe: attention.scale %g is not 1/sqrt(head_dim %lld)", scale,
                    (long long)m.head_dim);
            return RAD_E_UNSUPPORTED;
        }
        out->kv("model_type", "nemotron_h");
        out->kv("hybrid_override_pattern", pattern);
        out->kv("num_key_value_heads", fmt("%lld", (long long)kv));
        out->kv("head_dim", fmt("%lld", (long long)m.head_dim));
        out->kv("mamba_num_heads", fmt("%lld", (long long)ssm_heads));
        out->kv("mamba_head_dim", fmt("%lld", (long long)(d_inner / ssm_heads)));
        out->kv("ssm_state_size", fmt("%lld", (long long)gi("ssm.state_size", 0)));
        out->kv("n_groups", fmt("%lld", (long long)gi("ssm.group_count", 0)));
        out->kv("conv_kernel", fmt("%lld", (long long)gi("ssm.conv_kernel", 0)));
        out->kv("mamba_hidden_act", "silu");
        out->kv("mlp_hidden_act", "relu2");
        out->kv("scoring_func", "sigmoid");
        /* Biases llama.cpp would load are tensors; nemotronh_layouts refuses each by name. */
        const GgufTensor* conv0 = nullptr;
        for (int64_t l = 0; l < n_layer && !conv0; ++l)
            if (pattern[(size_t)l] == 'M')
                conv0 = tensor(fmt("blk.%lld.ssm_conv1d.bias", (long long)l));
        out->kv("use_conv_bias", conv0 ? "1" : "0");
        out->kv("n_routed_experts", fmt("%lld", (long long)m.n_expert));
        out->kv("num_experts_per_tok", fmt("%lld", (long long)m.n_expert_used));
        out->kv("moe_intermediate_size", fmt("%lld", (long long)expert_ff));
        out->kv("moe_shared_expert_intermediate_size",
                fmt("%lld", (long long)gi("expert_shared_feed_forward_length", 0)));
        out->kv("n_shared_experts", fmt("%lld", (long long)m.n_expert_shared));
        out->kv("moe_latent_size", fmt("%lld", (long long)gi("moe_latent_size", 0)));
        out->kv("routed_scaling_factor", fmt("%.17g", gf("expert_weights_scale", 1.0)));
        out->kv("norm_topk_prob", fmt("%lld", (long long)gi("expert_weights_norm", 0)));
        out->kv("n_group", fmt("%lld", (long long)gi("expert_group_count", 1)));
        out->kv("topk_group", fmt("%lld", (long long)gi("expert_group_used_count", 1)));
        out->kv("tie_word_embeddings", tensor("output.weight") ? "0" : "1");
    }

    /* LlamaForCausalLM and its kin as llama.cpp converts them (conversion/llama.py, and Mistral's
     * own format through conversion/mistral.py), read for the stock arch/llama_fp8 under the
     * release's tensor names (Checkpoint::llama_cpp_layouts). llama.cpp's graph
     * (src/models/llama.cpp) is the plugin's: RMS norms, SwiGLU, keys, values and the rotary at one
     * head width, an untied head or the embedding as the head. What the plugin would run
     * differently is refused here or, by tensor name, in llama_cpp_layouts. */
    const bool llama_cpp = gguf_llama_cpp_named(a, tensor);
    if (llama_cpp) {
        /* llama.cpp undoes a Hadamard folding of the weights in its matrix products
         * (load_hparams_hadamard); the folded weights alone are another model. */
        for (const GgufKV& kv : g.kv())
            if (kv.key.starts_with("prism.hadamard.")) {
                RAD_ERR("%s: the GGUF's weights are folded with a Walsh-Hadamard transform (%s), "
                        "which llama.cpp undoes at run time and this reader does not", a.c_str(),
                        kv.key.c_str());
                return RAD_E_UNSUPPORTED;
            }
        if (int64_t causal = 1; g.get_i64(a + ".attention.causal", &causal) && !causal) {
            RAD_ERR("%s: attention.causal is false; the plugin serves causal attention", a.c_str());
            return RAD_E_UNSUPPORTED;
        }
        if (m.n_layers < 1 || m.n_layers > 4096) {
            RAD_ERR("%s: block_count %lld is out of range (1..4096)", a.c_str(),
                    (long long)m.n_layers);
            return RAD_E_FORMAT;
        }
    }
    if (llama_cpp && a == "llama") {
        const int64_t vl  = gi("attention.value_length", m.head_dim);
        const int64_t rot = gi("rope.dimension_count", m.head_dim);
        if (m.head_dim <= 0 || (m.head_dim & 1) || vl != m.head_dim || rot != m.head_dim) {
            RAD_ERR("llama: attention.key_length %lld, attention.value_length %lld and "
                    "rope.dimension_count %lld are not one even width; arch/llama_fp8 reads keys "
                    "and values of one width and rotates the whole head", (long long)m.head_dim,
                    (long long)vl, (long long)rot);
            return RAD_E_UNSUPPORTED;
        }
        if (m.n_expert > 0) {
            RAD_ERR("llama: the GGUF states %lld routed experts; arch/llama_fp8 serves the dense "
                    "graph", (long long)m.n_expert);
            return RAD_E_UNSUPPORTED;
        }
        const int64_t sw = gi("attention.sliding_window", 0);
        if (sw > 0 && sw < m.n_ctx_train) {
            out->arch = "mistral";
            out->kv("sliding_window", std::to_string(sw));
        }
        /* conversion/llama.py writes a rope_scaling of rope_type llama3 as rope_freqs.weight, each
         * rotary frequency's divisor, computed from factor, low_freq_factor, high_freq_factor and
         * original_max_position_embeddings, and no keys. The four are recovered from it and stated
         * as rope_scaling, which arch/llama_fp8 reads as a release's config.json; the tensor is then
         * recomputed from them as the converter computes it, entry for entry, and one that does not
         * come back is refused rather than served unscaled. Only the factor and the two ratios
         * original / low and original / high are in the tensor, so the original context is the
         * file's rope.scaling.original_context_length or llama.cpp's default 8192, and low and high
         * are what that context needs: any such triple scales every frequency alike. */
        const GgufTensor* rf = nullptr;
        const GgufFile* rf_file = &g;
        if (!(rf = g.tensor("rope_freqs.weight")))
            for (const GgufFile* p : parts)
                if ((rf = p->tensor("rope_freqs.weight"))) { rf_file = p; break; }
        if (rf) {
            const int64_t half = m.head_dim / 2;
            const float* f = rf->ggml_type == 0 && rf->n_dims == 1 && (int64_t)rf->ne[0] == half
                                 ? (const float*)rf_file->tensor_data(*rf) : nullptr;
            if (!f) {
                RAD_ERR("llama: rope_freqs.weight is not %lld f32 values (head_dim / 2)",
                        (long long)half);
                return RAD_E_FORMAT;
            }
            if (out->has("rope_scaling.type")) {
                RAD_ERR("llama: the GGUF states a rotary scaling (%s) and rope_freqs.weight both",
                        out->get("rope_scaling.type"));
                return RAD_E_UNSUPPORTED;
            }
            double factor = 0.0, least = 0.0;
            for (int64_t i = 0; i < half; ++i) {
                factor = i ? std::max(factor, (double)f[i]) : (double)f[i];
                least  = i ? std::min(least, (double)f[i]) : (double)f[i];
            }
            const double theta = m.rope_theta;
            const double orig = (double)gi("rope.scaling.original_context_length", 8192);
            /* torch's f32 1 / base ** (arange(0, dim, 2) / dim), as the converter computes it */
            auto inv = [&](int64_t i) {
                const float e = (float)(2 * i) / (float)m.head_dim;
                return (double)(1.0f / (float)std::pow(theta, (double)e));
            };
            auto scaled = [&](double lo, double hi, int64_t i) {
                const double wl = 2.0 * M_PI / inv(i);
                if (wl < orig / hi) return 1.0;
                if (wl > orig / lo) return factor;
                const double sm = (orig / wl - lo) / (hi - lo);
                return 1.0 / ((1.0 - sm) / factor + sm);
            };
            auto matches = [&](double lo, double hi) {
                if (!(lo > 0.0) || !(hi > lo)) return false;
                for (int64_t i = 0; i < half; ++i)
                    if (!(std::fabs(scaled(lo, hi, i) - f[i]) <= 1e-5 * f[i])) return false;
                return true;
            };
            if (least == 1.0 && factor == 1.0) {
                RAD_INFO("llama: rope_freqs.weight divides no frequency (every entry 1); the "
                         "rotary is unscaled");
            } else {
                /* Meta's low 1 and high 4 first (Llama 3.1 to 3.3); else the two the blended
                 * entries fix: their smooth s = (1/f - 1/factor) / (1 - 1/factor) is
                 * orig / (2 pi (high - low)) * inv - low / (high - low), linear in inv. */
                double lo = 1.0, hi = 4.0;
                bool ok = least >= 1.0 && factor > 1.0 && matches(lo, hi);
                if (!ok && least >= 1.0 && factor > 1.0) {
                    std::vector<std::pair<double, double>> pts;   /* (inv, s) */
                    for (int64_t i = 0; i < half; ++i)
                        if (f[i] > 1.0f && (double)f[i] < factor)
                            pts.push_back({ inv(i), (1.0 / f[i] - 1.0 / factor) /
                                                    (1.0 - 1.0 / factor) });
                    if (pts.size() >= 2 && pts.front().first != pts.back().first) {
                        const auto& a0 = pts.front();
                        const auto& a1 = pts.back();
                        const double A = (a1.second - a0.second) / (a1.first - a0.first);
                        const double B = a0.second - A * a0.first;
                        const double width = orig / (2.0 * M_PI * A);
                        lo = -B * width;
                        hi = lo + width;
                        ok = std::isfinite(lo) && std::isfinite(hi) && matches(lo, hi);
                    }
                }
                if (!ok) {
                    RAD_ERR("llama: rope_freqs.weight (factors %g to %g) is not the converter's "
                            "llama3 rotary scaling at rope.freq_base %g and original context %g, "
                            "so it is refused rather than served unscaled", least, factor, theta,
                            orig);
                    return RAD_E_UNSUPPORTED;
                }
                out->kv("rope_scaling.rope_type", "llama3");
                out->kv("rope_scaling.factor", fmt("%.9g", factor));
                out->kv("rope_scaling.low_freq_factor", fmt("%.9g", lo));
                out->kv("rope_scaling.high_freq_factor", fmt("%.9g", hi));
                out->kv("rope_scaling.original_max_position_embeddings", fmt("%.9g", orig));
                RAD_INFO("llama: rope_freqs.weight is llama3 rotary scaling: factor %g, "
                         "low_freq_factor %.9g, high_freq_factor %.9g, original context %g (each "
                         "of its %lld entries recomputed within 1e-5)", factor, lo, hi, orig,
                         (long long)half);
            }
        }
        /* llama.cpp's graph takes the embedding as the head where the file has no output.weight;
         * the plugin maps it the same way, and its drafter reads the config key. */
        out->kv("tie_word_embeddings", tensor("output.weight") ? "0" : "1");
    }

    /* Gemma 3's text model as llama.cpp converts it (conversion/gemma.py, Gemma3Model), read for
     * the stock arch/gemma3 under Gemma3ForConditionalGeneration's tensor names
     * (Checkpoint::llama_cpp_layouts). What llama.cpp's graph (src/models/gemma3.cpp) takes as a
     * constant or a default is written as the config key the plugin reads: sliding attention
     * where attention.sliding_window is set, every layer of the pattern but the last
     * (attention.sliding_window_pattern, an array or a period, 6 when absent) at
     * rope.freq_base_swa (10000 when absent) and unscaled, the global layers at rope.freq_base
     * with the file's rotary scaling; queries scaled by 1/sqrt(key_length), or by
     * 1/sqrt(n_embd / n_head) at 62 layers (the 27B), as query_pre_attn_scalar; the final soft
     * cap where the file states one, which the plugin refuses. */
    if (llama_cpp && a == "gemma3") {
        const int64_t vl = gi("attention.value_length", m.head_dim);
        if (m.head_dim <= 0 || (m.head_dim & 1) || vl != m.head_dim) {
            RAD_ERR("gemma3: attention.key_length %lld and attention.value_length %lld are not one "
                    "even width", (long long)m.head_dim, (long long)vl);
            return RAD_E_UNSUPPORTED;
        }
        const int64_t win = gi("attention.sliding_window", 0);
        if (win <= 0) {
            RAD_ERR("gemma3: the GGUF states no attention.sliding_window, so llama.cpp runs every "
                    "layer global; arch/gemma3 serves Gemma 3's sliding and global layers");
            return RAD_E_UNSUPPORTED;
        }
        out->kv("sliding_window", fmt("%lld", (long long)win));
        std::vector<int64_t> pat;
        const GgufKV* const pk = g.find(a + ".attention.sliding_window_pattern");
        const bool listed = g.get_i64s(a + ".attention.sliding_window_pattern", &pat) &&
                            pk->is_array;
        if (pk && pat.empty()) {
            RAD_ERR("gemma3: attention.sliding_window_pattern (type %u) is neither one flag a "
                    "layer nor a period", pk->type);
            return RAD_E_FORMAT;
        }
        const int64_t period = listed ? 0 : gi("attention.sliding_window_pattern", 6);
        if (listed && (int64_t)pat.size() != m.n_layers) {
            RAD_ERR("gemma3: attention.sliding_window_pattern names %zu layers and the GGUF has "
                    "%lld", pat.size(), (long long)m.n_layers);
            return RAD_E_FORMAT;
        }
        if (!listed && period < 0) {
            RAD_ERR("gemma3: attention.sliding_window_pattern %lld is no period",
                    (long long)period);
            return RAD_E_FORMAT;
        }
        /* llama.cpp's set_swa_pattern: layer l slides unless l % period == period - 1; a period
         * of 0 slides every layer. An array names each layer (true: sliding). */
        std::string kinds;
        for (int64_t l = 0; l < m.n_layers; ++l) {
            const bool slides = listed ? pat[(size_t)l] != 0
                                       : period == 0 || l % period < period - 1;
            kinds += std::string(l ? "," : "") + (slides ? "sliding_attention" : "full_attention");
        }
        out->kv("layer_types", kinds);
        out->kv("rope_theta", fmt("%.9g", (double)m.rope_theta));
        out->kv("rope_local_base_freq", fmt("%.9g", gf("rope.freq_base_swa", 10000.0)));
        const int64_t qpas = m.n_layers == 62 && m.n_head > 0 ? m.n_embd / m.n_head : m.head_dim;
        out->kv("query_pre_attn_scalar", fmt("%lld", (long long)qpas));
        if (const double cap = gf("final_logit_softcapping", 0.0); cap != 0.0)
            out->kv("final_logit_softcapping", fmt("%.9g", cap));
    }

    /* Everything else, stringified, for the plugin. Arrays are summarised (small integer arrays
     * spelled out); tokenizer keys are skipped, since the vocab has its own section. */
    for (const GgufKV& kv : g.kv()) {
        if (kv.key.starts_with("tokenizer.")) continue;
        std::string v;
        if (kv.is_array) {
            v = fmt("[%zu values]", kv.type == GGUF_STR ? kv.s.size()
                                  : !kv.i.empty()       ? kv.i.size() : kv.f.size());
            if (kv.type != GGUF_STR && kv.i.size() <= 8 && !kv.i.empty()) {
                v.clear();
                for (size_t j = 0; j < kv.i.size(); ++j)
                    v += fmt("%s%lld", j ? "," : "", (long long)kv.i[j]);
            }
        } else if (!kv.s.empty()) v = kv.s.front();
        else if (!kv.f.empty() && kv.type == GGUF_F32) v = fmt("%g", kv.f.front());
        else if (!kv.f.empty() && kv.type == GGUF_F64) v = fmt("%g", kv.f.front());
        else if (!kv.i.empty()) v = fmt("%lld", (long long)kv.i.front());
        if (v.size() > 240) v.resize(240);
        out->kv(kv.key, v);
    }
    meta_gguf_sampling(g, out);

    /* The descriptor a safetensors release would carry. A float file type (0 all F32, 1 mostly
     * F16, 32 mostly BF16) is unquantised and selects the bf16 plugin; any other names its
     * quantisation, which no plugin serves directly. A llama or gemma3 file in llama.cpp's names
     * takes the unquantised one whatever its blocks: it is read for the stock plugin's dense
     * claim, and the recipe casts or re-quantises what that plugin does not read as stored. */
    int64_t ftype = 0;
    const bool typed = g.get_i64("general.file_type", &ftype);
    out->quant = out->has("quantization_config.quant_method") ? quant_descriptor(*out)
                 : llama_cpp || !typed || ftype == 0 || ftype == 1 || ftype == 32
                     ? std::string() : fmt("gguf_ftype_%lld", (long long)ftype);
    out->finish();
    return RAD_OK;
}

/* ================================================================== the checkpoint */

int Checkpoint::add_gguf_tensors(const GgufFile& g) {
    for (const GgufTensor& t : g.tensors()) {
        /* One file lists a name once (GgufFile refuses it twice); a split's parts must too. */
        if (index_.count(t.name)) {
            const GgufFile* had = &gguf_;
            for (const auto& p : gguf_parts_)
                if (p.get() != &g && p->tensor(t.name)) had = p.get();
            RAD_ERR("%s: '%s' is also in %s; a tensor of a GGUF split is in one part",
                    g.path().c_str(), t.name.c_str(), had->path().c_str());
            return RAD_E_FORMAT;
        }
        SrcTensor s;
        s.name  = t.name;
        s.ggml  = t.ggml_type;
        s.rad_dtype = gguf_to_rad_dtype(t.ggml_type);
        /* GGUF is fastest-first; everything from here on is row-major. */
        for (int d = (int)t.n_dims - 1; d >= 0; --d) s.shape.push_back(t.ne[d]);
        s.data  = g.tensor_data(t);
        s.bytes = (int64_t)t.bytes;
        if (!s.data) {
            RAD_ERR("%s: '%s' has no readable extent", g.path().c_str(), t.name.c_str());
            return RAD_E_FORMAT;
        }
        index_.emplace(s.name, tensors_.size());
        tensors_.push_back(std::move(s));
    }
    return RAD_OK;
}

/* gguf-split writes a model as <prefix>-00001-of-0000M.gguf .. <prefix>-0000M-of-0000M.gguf: the
 * first part holds every metadata key, and each part states split.no (from 0), split.count (M)
 * and split.tensors.count (the tensors of all parts) and holds some of the tensors (the first part
 * may hold none). Given the first part, the others are opened beside it by name and their tensors
 * join the namespace, so open_gguf's metadata and layouts see the whole model. A part other than
 * the first named, a missing part, a part whose split keys disagree with the first's, a tensor in
 * two parts and a total other than split.tensors.count are refused. A file whose split.count is
 * absent or below 2 is read alone, as before. */
int Checkpoint::open_gguf_parts(const std::string& path) {
    int64_t count = 0, no = -1, total = -1;
    if (!gguf_.get_i64("split.count", &count) || count <= 1) return RAD_OK;
    if (!gguf_.get_i64("split.no", &no) || !gguf_.get_i64("split.tensors.count", &total)) {
        RAD_ERR("%s: split.count %lld without split.no and split.tensors.count; a GGUF split's "
                "parts state all three", path.c_str(), (long long)count);
        return RAD_E_FORMAT;
    }
    auto suffix = [&](int64_t part) {
        return fmt("-%05lld-of-%05lld.gguf", (long long)part, (long long)count);
    };
    const std::string mine = suffix(no + 1);
    const bool named = no >= 0 && no < count && path.ends_with(mine);
    const std::string prefix = named ? path.substr(0, path.size() - mine.size()) : "";
    if (no != 0) {
        const std::string first = named ? prefix + suffix(1) : "*" + suffix(1);
        RAD_ERR("%s is part %lld of a %lld-part GGUF split; give its first part, %s, and the "
                "others are read beside it", path.c_str(), (long long)(no + 1), (long long)count,
                first.c_str());
        return RAD_E_INVAL;
    }
    if (!named) {
        RAD_ERR("%s is the first part of a %lld-part GGUF split, but its name does not end in %s, "
                "so its other parts cannot be found", path.c_str(), (long long)count,
                mine.c_str());
        return RAD_E_INVAL;
    }
    size_t n = gguf_.tensors().size();
    std::string parts = fmt("%s (%zu)", std::filesystem::path(path).filename().c_str(), n);
    for (int64_t i = 1; i < count; ++i) {
        const std::string p = prefix + suffix(i + 1);
        std::error_code ec;
        if (!std::filesystem::exists(p, ec)) {
            RAD_ERR("%s: part %lld of this %lld-part GGUF split, %s, is missing", path.c_str(),
                    (long long)(i + 1), (long long)count, p.c_str());
            return RAD_E_NOTFOUND;
        }
        gguf_parts_.push_back(std::make_unique<GgufFile>());
        GgufFile& g = *gguf_parts_.back();
        RAD_TRY(g.open(p.c_str()));
        int64_t g_no = -1, g_count = -1, g_total = total;
        g.get_i64("split.no", &g_no);
        g.get_i64("split.count", &g_count);
        g.get_i64("split.tensors.count", &g_total);
        if (g_no != i || g_count != count || g_total != total) {
            RAD_ERR("%s: split.no %lld, split.count %lld and split.tensors.count %lld, but as part "
                    "%lld of %s's split it should state %lld, %lld and %lld", p.c_str(),
                    (long long)g_no, (long long)g_count, (long long)g_total, (long long)(i + 1),
                    path.c_str(), (long long)i, (long long)count, (long long)total);
            return RAD_E_FORMAT;
        }
        std::string other;
        size_t n_other = 0;
        for (const GgufKV& kv : g.kv())
            if (!kv.key.starts_with("split.")) other += (n_other++ ? ", " : "") + kv.key;
        if (n_other)
            RAD_INFO("%s: %zu key(s) besides split.* are not read (the first part's are): %s",
                     p.c_str(), n_other, other.c_str());
        RAD_TRY(add_gguf_tensors(g));
        n += g.tensors().size();
        parts += fmt(", %s (%zu)", std::filesystem::path(p).filename().c_str(),
                     g.tensors().size());
    }
    if ((int64_t)n != total) {
        RAD_ERR("%s: split.tensors.count is %lld, but the %lld parts of its GGUF split hold %zu "
                "tensors", path.c_str(), (long long)total, (long long)count, n);
        return RAD_E_FORMAT;
    }
    RAD_INFO("%s: a %lld-part GGUF split, read as one checkpoint of %zu tensors: %s",
             path.c_str(), (long long)count, n, parts.c_str());
    return RAD_OK;
}

int Checkpoint::open_gguf(const std::string& path) {
    RAD_TRY(gguf_.open(path.c_str()));
    kind_ = Gguf;
    RAD_TRY(add_gguf_tensors(gguf_));
    RAD_TRY(open_gguf_parts(path));
    std::vector<const GgufFile*> parts;
    for (const auto& p : gguf_parts_) parts.push_back(p.get());
    RAD_TRY(meta_from_gguf(gguf_, &meta_, parts));
    if (meta_.arch == "bailinghybrid") RAD_TRY(bailingmoe3_layouts());
    if (meta_.arch == "qwen4exp") RAD_TRY(qwen4exp_layouts());
    if (meta_.arch == "qwen35") RAD_TRY(qwen35_layouts());
    if (meta_.arch == "museglimmer") RAD_TRY(museglimmer_layouts());
    if (meta_.arch == "nemotronh") RAD_TRY(nemotronh_layouts());
    if (gguf_llama_cpp_named(meta_.arch, [&](const char* n) { return find(n) != nullptr; }))
        RAD_TRY(llama_cpp_layouts());
    return RAD_OK;
}

int Checkpoint::add_shard(const std::string& p, const std::string& prefix,
                          const std::unordered_map<std::string, std::string>* owner) {
    shards_.push_back(std::make_unique<SafeTensorsFile>());
    RAD_TRY(shards_.back()->open(p));
    for (const auto& t : shards_.back()->tensors()) {
        /* The index decides which shard a tensor is read from: a directory merging two
         * checkpoints (a finetune's shards beside links to the base model's) holds some names
         * twice. Match against the relative shard path (which may include a subdirectory). */
        if (owner) {
            auto it = owner->find(t.name);
            if (it != owner->end()) {
                const std::string& want = it->second;
                const bool match = p == want ||
                    (p.size() > want.size() && p[p.size() - want.size() - 1] == '/' &&
                     p.compare(p.size() - want.size(), want.size(), want) == 0);
                if (!match) continue;
            }
        }
        if (index_.count(prefix + t.name)) {
            RAD_ERR("%s: '%s' is also in %s, and no index entry says which copy to read", p.c_str(),
                    t.name.c_str(), shards_[index_shard_[prefix + t.name]]->path().c_str());
            return RAD_E_FORMAT;
        }
        if (t.dtype == RAD_DT_INVALID) {
            RAD_ERR("%s: '%s' has dtype %s, which has no RAD equivalent", p.c_str(),
                    t.name.c_str(), t.dtype_str.c_str());
            return RAD_E_DTYPE;
        }
        SrcTensor s;
        s.name      = prefix + t.name;
        s.rad_dtype = t.dtype;
        s.shape     = t.shape;         /* safetensors is already row-major */
        s.data      = t.data;
        s.bytes     = (int64_t)t.bytes;
        index_shard_.emplace(s.name, shards_.size() - 1);
        index_.emplace(s.name, tensors_.size());
        tensors_.push_back(std::move(s));
    }
    return RAD_OK;
}

namespace {

/* Whether an index may name `f` as a shard. The index is data the checkpoint supplies, and its
 * names are joined under the model directory and opened as the serving user, so a name must stay
 * under that directory: relative, with no empty component, "." or "..". Subdirectories are legal.
 * Only the name is screened. A shard that is a symbolic link is followed like any file the
 * operator points the engine at: a Hugging Face cache snapshot is a directory of links into its
 * blob store. */
bool shard_name_ok(const std::string& f) {
    if (f.empty() || f.front() == '/') return false;
    size_t i = 0;
    while (i < f.size()) {
        size_t j = f.find('/', i);
        if (j == std::string::npos) j = f.size();
        if (j == i) return false;                                  /* empty component, "//" */
        if (j - i == 2 && f.compare(i, 2, "..") == 0) return false;
        if (j - i == 1 && f[i] == '.') return false;
        i = j + 1;
    }
    return true;
}

static bool path_exists(const std::string& p) { std::ifstream f(p); return (bool)f; }

/* Every shard an index names, once each and in name order, or the one model.safetensors; `map`
 * is the index's weight_map, empty without one. */
int shard_list(const std::string& dir, const std::string& index, bool index_given,
               std::vector<std::string>* out, std::unordered_map<std::string, std::string>* map) {
    const int s = st_load_index(index, map);
    if (s == RAD_OK) {
        std::unordered_set<std::string> seen;
        seen.reserve(map->size());
        for (auto& [t, f] : *map)
            if (seen.insert(f).second) out->push_back(f);
        for (const std::string& f : *out)
            if (!shard_name_ok(f)) {
                RAD_ERR("%s: the index names the shard '%s'; shards must live under the model "
                        "directory",
                        index.c_str(), log_sanitize(f).c_str());
                return RAD_E_FORMAT;
            }
        std::sort(out->begin(), out->end());
        for (auto& f : *out) f = dir + "/" + f;
        return RAD_OK;
    }
    if (s != RAD_E_NOTFOUND || index_given) return s;
    out->push_back(dir + "/model.safetensors");
    return RAD_OK;
}

}  /* namespace */


/* A JSON file flattened under `prefix`; absent is not an error when `optional`. */
static int meta_merge_json_file(const std::string& path, const std::string& prefix, bool optional,
                                MetaOwn* out) {
    Json j;
    std::string why;
    const int rc = read_checkpoint_json(path, &j, &why);
    if (rc == RAD_E_NOTFOUND) {
        if (optional) return RAD_OK;
        RAD_ERR("%s: cannot read it", path.c_str());
        return RAD_E_NOTFOUND;
    }
    if (rc != RAD_OK) {
        RAD_ERR("%s: %s", path.c_str(), why.c_str());
        return rc;
    }
    if (!j.is_object()) {
        RAD_ERR("%s: not a JSON object", path.c_str());
        return RAD_E_FORMAT;
    }
    flatten_json(j, prefix, out);
    return RAD_OK;
}

/* Whether an FP8 piece of `rows` rows has one scale for the whole tensor: a rank-0 scale
 * (ModelOpt's) or a one-element [1] (compressed-tensors' tensor strategy). A [1, 1] scale is a
 * block plane. */
static bool per_tensor_scale(const SrcTensor& s, int64_t rows) {
    return s.shape.empty() || (s.shape.size() == 1 && s.shape[0] == 1 && rows > 1);
}

/* "X.weight" -> "X"; false for a name with no such suffix. */
static bool weight_base(const std::string& name, std::string* base) {
    static const std::string suffix = ".weight";
    if (name.size() <= suffix.size() ||
        name.compare(name.size() - suffix.size(), suffix.size(), suffix) != 0)
        return false;
    *base = name.substr(0, name.size() - suffix.size());
    return true;
}

/* A diffusers pipeline: model_index.json (or a modular pipeline's modular_model_index.json) at the
 * top and one folder per component, each with its own config and weights, read as one checkpoint:
 *
 *   text_encoder/ or language_model/   the transformers model: its config.json is the
 *                   container's model config -- the typed dimensions and the bare keys -- and its
 *                   tensors keep their names;
 *   every other folder holding a diffusers model (config.json beside
 *                   diffusion_pytorch_model*.safetensors): tensors under `<folder>.`, config.json
 *                   under `<folder>.` keys (transformer/, vae/; MiniMax-Music3's
 *                   rvq_depth_decoder/, condition_encoder/, vocoder/);
 *   scheduler/      scheduler_config.json under `scheduler.` keys (any folder holding one, under
 *                   its own name);
 *   processor/ (or tokenizer/)  the tokenizer, the chat template and the preprocessor configs;
 *   <name>.json     any other JSON object beside the index under `<name>.` keys (a distilled
 *                   release's inference settings: its trained timesteps, its attention's sparsity).
 *
 * The index goes under `pipeline.` keys, and its `_class_name` names the architecture
 * (`QwenImage21Pipeline` is `qwenimage21`, `MiniMaxMusic3ModularPipeline` is `minimaxmusic3`). A
 * component folder may link to another pipeline's (a distilled release sharing its base's text
 * encoder). */
int Checkpoint::open_diffusers() {
    kind_ = SafeT;
    const bool modular = !path_exists(dir_ + "/model_index.json");
    RAD_TRY(meta_merge_json_file(dir_ + (modular ? "/modular_model_index.json" : "/model_index.json"),
                                 "pipeline", false, &meta_));
    {
        std::vector<std::string> tops;
        std::error_code ec;
        for (const auto& de : std::filesystem::directory_iterator(dir_, ec)) {
            if (!de.is_regular_file(ec) || de.path().extension() != ".json") continue;
            const std::string nm = de.path().filename().string();
            if (nm == "model_index.json" || nm == "modular_model_index.json") continue;
            tops.push_back(nm);
        }
        std::sort(tops.begin(), tops.end());
        for (const std::string& nm : tops)
            RAD_TRY(meta_merge_json_file(dir_ + "/" + nm, nm.substr(0, nm.size() - 5), false,
                                         &meta_));
    }
    std::string lm_dir;
    for (const char* sub : { "text_encoder", "language_model" })
        if (path_exists(dir_ + "/" + sub + "/config.json")) {
            lm_dir = dir_ + "/" + sub;
            break;
        }
    if (!lm_dir.empty()) {
        std::vector<std::string> shards;
        std::unordered_map<std::string, std::string> owner;
        RAD_TRY(shard_list(lm_dir, lm_dir + "/model.safetensors.index.json", false, &shards,
                           &owner));
        for (const auto& sh : shards) {
            if (allow_missing_shards_ && !path_exists(sh)) {
                missing_shards_.push_back(sh);
                continue;
            }
            RAD_TRY(add_shard(sh, "", owner.empty() ? nullptr : &owner));
        }
        RAD_TRY(meta_from_config_json(lm_dir, &meta_));
        RAD_TRY(meta_merge_generation_config(lm_dir, &meta_));
    }
    /* The diffusers models, in name order so the namespace does not depend on the directory's. */
    std::vector<std::string> comps;
    {
        std::error_code ec;
        for (const auto& de : std::filesystem::directory_iterator(dir_, ec)) {
            if (!de.is_directory(ec)) continue;
            const std::string nm = de.path().filename().string();
            const std::string d = dir_ + "/" + nm;
            if (d == lm_dir || !path_exists(d + "/config.json")) continue;
            if (path_exists(d + "/diffusion_pytorch_model.safetensors") ||
                path_exists(d + "/diffusion_pytorch_model.safetensors.index.json"))
                comps.push_back(nm);
        }
        std::sort(comps.begin(), comps.end());
    }
    for (const std::string& comp : comps) {
        const std::string d = dir_ + "/" + comp;
        const std::string idx = d + "/diffusion_pytorch_model.safetensors.index.json";
        std::vector<std::string> shards;
        std::unordered_map<std::string, std::string> owner;
        if (path_exists(idx)) {
            RAD_TRY(shard_list(d, idx, true, &shards, &owner));
        } else {
            shards.push_back(d + "/diffusion_pytorch_model.safetensors");
        }
        for (const auto& sh : shards)
            RAD_TRY(add_shard(sh, comp + ".", owner.empty() ? nullptr : &owner));
        RAD_TRY(meta_merge_json_file(d + "/config.json", comp, false, &meta_));
    }
    /* Every scheduler folder under its own name: scheduler/, and a second schedule's (MiniMax-H3's
     * audio_scheduler/). */
    {
        std::vector<std::string> scheds;
        std::error_code ec;
        for (const auto& de : std::filesystem::directory_iterator(dir_, ec))
            if (de.is_directory(ec) &&
                path_exists(de.path().string() + "/scheduler_config.json"))
                scheds.push_back(de.path().filename().string());
        std::sort(scheds.begin(), scheds.end());
        for (const std::string& sc : scheds)
            RAD_TRY(meta_merge_json_file(dir_ + "/" + sc + "/scheduler_config.json", sc, true,
                                         &meta_));
    }
    /* The tokenizer's own folder, or the text encoder's when the release keeps it there (FLUX.3
     * [klein]'s modular pipeline points its tokenizer at text_encoder/). */
    for (const char* sub : { "processor", "tokenizer", "text_encoder" }) {
        const std::string d = dir_ + "/" + sub;
        if (!path_exists(d + "/tokenizer.json")) continue;
        tok_dir_ = d;
        RAD_TRY(meta_merge_preprocessor_configs(d, &meta_));
        break;
    }
    /* The architecture is the pipeline's, whatever the language model calls itself. */
    if (const char* cn = meta_.get("pipeline._class_name")) {
        std::string a = cn;
        for (const std::string suf : { "ModularPipeline", "Pipeline" })
            if (a.size() > suf.size() && a.compare(a.size() - suf.size(), suf.size(), suf) == 0) {
                a.resize(a.size() - suf.size());
                break;
            }
        meta_.arch = ascii_lower(std::move(a));
    }
    if (tensors_.empty()) {
        RAD_ERR("%s: a diffusers pipeline with no component weights", dir_.c_str());
        return RAD_E_NOTFOUND;
    }
    if (meta_.arch == "kandinskyimagesr") RAD_TRY(finish_kandinsky_sr());
    if (meta_.arch == "kandinsky6sr") RAD_TRY(finish_kandinsky6_sr());
    if (meta_.arch == "ideogram46") RAD_TRY(finish_ideogram46());
    if (meta_.arch == "minimaxh3") RAD_TRY(finish_minimaxh3());
    meta_.finish();
    return RAD_OK;
}

/* MiniMax-H3 ComfyUI single-file denoiser (e.g. Singularity V3, bf16 / int8 ConvRot / pruned
 * curve-form int8), either merged with --add (`model.diffusion_model.*`) or placed in
 * `transformer/`. Records the layout and prefix in metadata, and reads `adaln_t_table`'s grid
 * and embedding width when a curve-form checkpoint replaces the timestep MLP. */
int Checkpoint::finish_minimaxh3() {
    static const char* const kPre[] = {
        "model.diffusion_model.", "diffusion_model.", "",
        "transformer.model.diffusion_model.", "transformer.diffusion_model.", "transformer."
    };
    for (const char* p : kPre) {
        const std::string pre = p;
        if (!find(pre + "condition_proj.weight") ||
            !find(pre + "blocks.0.attn.qkv_proj.weight") ||
            !find(pre + "video_patch_proj.weight"))
            continue;
        meta_.set("minimaxh3.transformer_layout", "comfy");
        meta_.set("minimaxh3.transformer_prefix", pre);
        if (const SrcTensor* tab = find(pre + "adaln_t_table")) {
            if (tab->shape.size() != 2 || tab->shape[0] < 2 || tab->shape[1] <= 0) {
                RAD_ERR("%s: '%s' is not a 2-D [grid, width] curve table", path_.c_str(),
                        tab->name.c_str());
                return RAD_E_SHAPE;
            }
            meta_.set("transformer.adaln_curve_grid", std::to_string(tab->shape[0]));
            meta_.set("transformer.time_embed_dim", std::to_string(tab->shape[1]));
            RAD_INFO("minimaxh3: ComfyUI denoiser under '%s' (curve table [%lld, %lld])",
                     pre.c_str(), (long long)tab->shape[0], (long long)tab->shape[1]);
        } else {
            RAD_INFO("minimaxh3: ComfyUI denoiser under '%s'", pre.c_str());
        }
        return RAD_OK;
    }
    return RAD_OK;
}

/* Ideogram 4.6 (Ideogram46Pipeline): the orders the pipeline lays its values out in, turned into
 * the ones the engine's kernels write, so the plugin needs no gather to undo them. Each tensor keeps
 * its name, type and shape; only its values move (and the output's sign):
 *
 *   transformer.input_proj.weight's 128 columns, transformer.final_layer.linear's rows and bias,
 *       and vae.bn.running_mean / running_var: a latent token's value (i 2 + j) 32 + c (the
 *       pipeline's channel-last 2 x 2 patch) moved to c 4 + 2 i + j, FLUX.2's channel-first one
 *       that space-to-depth writes and depth-to-space reads. The output layer is also negated:
 *       the pipeline steps its scheduler on -v.
 *   transformer.ref_latent_proj.weight's 512 columns: a reference token's (pi 4 + pj) 32 + c
 *       (a channel-last 4 x 4 patch) moved to ((c 4 + 2 i1 + j1) 4 + 2 i2 + j2), pi = 2 i2 + i1 and
 *       pj = 2 j2 + j1: two space-to-depth passes, the BatchNorm between them.
 *   transformer.llm_cond_norm.weight and llm_cond_proj.weight's columns: the text feature e 13 + k
 *       (the 13 tapped hidden states interleaved, the pipeline's stack(..).permute(1, 2, 3, 0))
 *       moved to k E + e, each tap's E values side by side.
 *   transformer.t_embedding.mlp_in.weight's columns: the sinusoid's [sin | cos] halves swapped to
 *       [cos | sin], the order timestep_embed writes.
 *
 * `transformer.radiance_layout` 1 records it; the plugin refuses a container without it. */
int Checkpoint::finish_ideogram46() {
    auto find_t = [&](const std::string& n) -> SrcTensor* {
        auto it = index_.find(n);
        return it == index_.end() ? nullptr : &tensors_[it->second];
    };
    SrcTensor* w_in  = find_t("transformer.input_proj.weight");
    SrcTensor* w_out = find_t("transformer.final_layer.linear.weight");
    SrcTensor* b_out = find_t("transformer.final_layer.linear.bias");
    SrcTensor* bn_m  = find_t("vae.bn.running_mean");
    SrcTensor* bn_v  = find_t("vae.bn.running_var");
    SrcTensor* w_ref = find_t("transformer.ref_latent_proj.weight");
    SrcTensor* w_cn  = find_t("transformer.llm_cond_norm.weight");
    SrcTensor* w_cp  = find_t("transformer.llm_cond_proj.weight");
    SrcTensor* w_ti  = find_t("transformer.t_embedding.mlp_in.weight");
    SrcTensor* emb   = find_t("language_model.embed_tokens.weight");
    if (!emb) emb = find_t("model.language_model.embed_tokens.weight");
    const bool have = w_in && w_out && b_out && bn_m && bn_v && w_ref && w_cn && w_cp && w_ti && emb;
    auto is2 = [](const SrcTensor* t, uint32_t dt) {
        return t->rad_dtype == dt && t->shape.size() == 2;
    };
    if (!have || !is2(w_in, RAD_BF16) || !is2(w_out, RAD_BF16) || !is2(w_ref, RAD_BF16) ||
        !is2(w_cp, RAD_BF16) || !is2(w_ti, RAD_BF16) || emb->shape.size() != 2 ||
        b_out->rad_dtype != RAD_BF16 || w_cn->rad_dtype != RAD_BF16) {
        RAD_ERR("%s: not the Ideogram 4.6 bundle served here (bf16 transformer with input_proj, "
                "final_layer, ref_latent_proj, llm_cond_norm/proj and t_embedding, a VAE with "
                "BatchNorm statistics, a language model)", dir_.c_str());
        return RAD_E_UNSUPPORTED;
    }
    const int64_t D = w_in->shape[0], C = w_in->shape[1], zc = C / 4, R = w_ref->shape[1];
    const int64_t E = emb->shape[1], F = w_cp->shape[1], nt = E > 0 ? F / E : 0;
    if (D <= 0 || C <= 0 || E <= 0 || F <= 0 || C % 4 || R != 4 * C || w_out->shape[0] != C ||
        w_out->shape[1] != D || b_out->numel() != C || bn_m->numel() != C || bn_v->numel() != C ||
        w_ref->shape[0] != D || w_cp->shape[0] != D || w_cn->numel() != F || nt <= 0 ||
        nt * E != F || w_ti->shape[0] != D || w_ti->shape[1] != D || D % 2 ||
        bn_m->rad_dtype != bn_v->rad_dtype || (bn_m->rad_dtype != RAD_F32 && bn_m->rad_dtype != RAD_BF16)) {
        RAD_ERR("%s: Ideogram 4.6's tensors do not agree on their widths (hidden %lld, latent %lld, "
                "reference %lld, text features %lld of a %lld-wide language model)", dir_.c_str(),
                (long long)D, (long long)C, (long long)R, (long long)F, (long long)E);
        return RAD_E_FORMAT;
    }
    /* new index -> old index, for each permuted axis */
    std::vector<int64_t> p_lat((size_t)C), p_ref((size_t)R), p_txt((size_t)F), p_t((size_t)D);
    for (int64_t c = 0; c < zc; ++c)
        for (int64_t i = 0; i < 2; ++i)
            for (int64_t j = 0; j < 2; ++j) p_lat[(size_t)(c * 4 + 2 * i + j)] = (2 * i + j) * zc + c;
    for (int64_t c = 0; c < zc; ++c)
        for (int64_t i1 = 0; i1 < 2; ++i1)
            for (int64_t j1 = 0; j1 < 2; ++j1)
                for (int64_t i2 = 0; i2 < 2; ++i2)
                    for (int64_t j2 = 0; j2 < 2; ++j2) {
                        const int64_t pi = 2 * i2 + i1, pj = 2 * j2 + j1;
                        p_ref[(size_t)(((c * 4 + 2 * i1 + j1) * 4) + 2 * i2 + j2)] =
                            (pi * 4 + pj) * zc + c;
                    }
    for (int64_t k = 0; k < nt; ++k)
        for (int64_t e = 0; e < E; ++e) p_txt[(size_t)(k * E + e)] = e * nt + k;
    for (int64_t j = 0; j < D; ++j) p_t[(size_t)j] = (j + D / 2) % D;
    /* [rows, cols] of `es`-byte values: the columns (cols_axis) or the rows moved by `p`, and with
     * `neg` every bf16 value's sign flipped. */
    auto permute = [&](SrcTensor* t, int64_t rows, int64_t cols, bool cols_axis,
                       const std::vector<int64_t>& p, bool neg) -> int {
        if (rows <= 0 || cols <= 0 || rows > std::numeric_limits<int64_t>::max() / cols)
            return RAD_E_FORMAT;
        const int64_t ne = rows * cols;
        if (t->bytes <= 0 || t->bytes % ne != 0) return RAD_E_FORMAT;
        const int64_t es = t->bytes / ne;
        if (neg && es != 2) return RAD_E_FORMAT;
        const uint8_t* src = (const uint8_t*)t->data;
        std::vector<uint8_t> raw((size_t)t->bytes);
        for (int64_t r = 0; r < rows; ++r)
            for (int64_t c = 0; c < cols; ++c) {
                const int64_t sr = cols_axis ? r : p[(size_t)r], sc = cols_axis ? p[(size_t)c] : c;
                std::memcpy(raw.data() + (r * cols + c) * es, src + (sr * cols + sc) * es,
                            (size_t)es);
            }
        if (neg)
            for (int64_t i = 0; i < ne; ++i) raw[(size_t)(i * 2 + 1)] ^= 0x80;
        t->owned_raw = std::move(raw);
        t->data = t->owned_raw.data();
        return RAD_OK;
    };
    RAD_TRY(permute(w_in, D, C, true, p_lat, false));
    RAD_TRY(permute(w_out, C, D, false, p_lat, true));
    RAD_TRY(permute(b_out, 1, C, true, p_lat, true));
    RAD_TRY(permute(bn_m, 1, C, true, p_lat, false));
    RAD_TRY(permute(bn_v, 1, C, true, p_lat, false));
    RAD_TRY(permute(w_ref, D, R, true, p_ref, false));
    RAD_TRY(permute(w_cn, 1, F, true, p_txt, false));
    RAD_TRY(permute(w_cp, D, F, true, p_txt, false));
    RAD_TRY(permute(w_ti, D, D, true, p_t, false));
    meta_.set("transformer.radiance_layout", "1");
    meta_.set("transformer.text_taps", std::to_string(nt).c_str());
    RAD_INFO("%s: Ideogram 4.6, latent tokens to channel-first order, %lld text taps of %lld "
             "side by side, the output negated", dir_.c_str(), (long long)nt, (long long)E);
    return RAD_OK;
}

/* Kandinsky ImageSR 2.0 (KandinskyImageSRPipeline): a one-step restorer of bicubic-upsampled 1024
 * pixel tiles, its transformer baked for 26 timesteps (no text encoder), the FLUX.1 VAE. The
 * pipeline's constants that are weights here, in f32:
 *
 *   transformer.visual_embeddings.in_layer.weight  its K columns reordered from the patch's
 *       (ph, pw, c) to pixel_unshuffle's (c, ph, pw), and times the VAE's scaling factor: the
 *       plugin feeds the encoder's mode straight in, as mode * scaling is what the pipeline does
 *   transformer.out_layer.mod_table  [timesteps, 2 D], the output layer's modulation of each baked
 *       timestep: out_layer.modulation(silu(time_embed_table)), [shift | scale]
 *   transformer.rope_pos  [3, n]: each latent patch's rotary position (0, row, column), component
 *       major, over the fixed baked_latent_size / patch grid
 *
 * The pixels-in, pixels-out model has no vocabulary; its dimensions are the transformer's. */
int Checkpoint::finish_kandinsky_sr() {
    auto find_t = [&](const std::string& n) -> SrcTensor* {
        auto it = index_.find(n);
        return it == index_.end() ? nullptr : &tensors_[it->second];
    };
    auto f32 = [](const SrcTensor* t) {
        std::vector<float> v((size_t)t->numel());
        for (size_t i = 0; i < v.size(); ++i)
            v[i] = rad_load_f32((const uint8_t*)t->data, t->rad_dtype, (int64_t)i);
        return v;
    };
    auto geti = [&](const std::string& k, int64_t d) {
        const char* v = meta_.get(k);
        return v ? std::atoll(v) : d;
    };
    auto getf = [&](const std::string& k, double d) {
        const char* v = meta_.get(k);
        return v ? std::atof(v) : d;
    };
    SrcTensor* in = find_t("transformer.visual_embeddings.in_layer.weight");
    SrcTensor* te = find_t("transformer.time_embed_table");
    SrcTensor* mw = find_t("transformer.out_layer.modulation.out_layer.weight");
    SrcTensor* mb = find_t("transformer.out_layer.modulation.out_layer.bias");
    const int64_t D = geti("transformer.model_dim", 2560), C = geti("transformer.in_visual_dim", 16);
    const int64_t lat = geti("transformer.baked_latent_size", 128);
    const char* ps = meta_.get("transformer.patch_size");
    const double scaling = getf("vae.scaling_factor", 0.3611);
    if (!in || !te || !mw || !mb || D <= 0 || D > (1LL << 18) || D % 128 != 0 || C <= 0 ||
        C > (1LL << 14) || lat <= 0 || lat > 4096 || lat % 2 != 0 || in->shape.size() != 2 ||
        in->shape[0] != D || in->shape[1] != 4 * C || in->numel() != D * 4 * C ||
        te->shape.size() != 2 || te->shape[0] <= 0 || te->shape[0] > (1LL << 16) ||
        te->shape[1] <= 0 || te->shape[1] > (1LL << 18) ||
        mw->shape.size() != 2 || mw->shape[1] != te->shape[1] ||
        mw->shape[0] != 2 * D || mb->numel() != 2 * D ||
        te->shape[0] > (1LL << 28) / (2 * D) || !ps ||
        std::string(ps).find("1 2 2") == std::string::npos ||
        geti("transformer.visual_cond", 0) != 0 || geti("transformer.baked_visual_modulation", 0) != 1) {
        RAD_ERR("%s: not the Kandinsky ImageSR 2.0 bundle served here (a baked-modulation "
                "transformer of 1 x 2 x 2 patches without visual conditioning)", dir_.c_str());
        return RAD_E_UNSUPPORTED;
    }
    const bool flash = meta_.get("transformer.flash_layout") != nullptr;
    if (flash) {
        SrcTensor* bw = find_t("transformer.bridge.weight");
        SrcTensor* bb = find_t("transformer.bridge_bias");
        if (!bw || !bb || bw->shape.size() != 2 || bw->shape[0] != D || bw->shape[1] != D ||
            bb->numel() != D) {
            RAD_ERR("%s: Kandinsky ImageSR Flash requires transformer.bridge.weight [%lld, %lld] "
                    "and transformer.bridge_bias [%lld]", dir_.c_str(), (long long)D,
                    (long long)D, (long long)D);
            return RAD_E_FORMAT;
        }
    }
    const int64_t n_baked = te->shape[0];
    std::vector<SrcTensor> add;
    auto owned = [&](const std::string& name, std::vector<int64_t> shape, std::vector<float> d) {
        SrcTensor v;
        v.name = name;
        v.rad_dtype = RAD_F32;
        v.shape = std::move(shape);
        v.owned = std::move(d);
        v.bytes = (int64_t)v.owned.size() * 4;
        add.push_back(std::move(v));
    };
    {
        const std::vector<float> W = f32(in);
        std::vector<float> R(W.size());
        for (int64_t o = 0; o < D; ++o)
            for (int64_t p = 0; p < 4; ++p)
                for (int64_t c = 0; c < C; ++c)
                    R[(size_t)(o * 4 * C + c * 4 + p)] =
                        (float)((double)W[(size_t)(o * 4 * C + p * C + c)] * scaling);
        in->data = nullptr;
        owned("transformer.visual_embeddings.in_layer.weight", { D, 4 * C }, std::move(R));
    }
    {
        const std::vector<float> T = f32(te), W = f32(mw), B = f32(mb);
        const int64_t nt = te->shape[0], td = te->shape[1];
        std::vector<float> M((size_t)(nt * 2 * D));
        for (int64_t i = 0; i < nt; ++i) {
            std::vector<double> s((size_t)td);
            for (int64_t k = 0; k < td; ++k) {
                const double x = T[(size_t)(i * td + k)];
                s[(size_t)k] = x / (1.0 + std::exp(-x));
            }
            for (int64_t o = 0; o < 2 * D; ++o) {
                double acc = B[(size_t)o];
                for (int64_t k = 0; k < td; ++k) acc += (double)W[(size_t)(o * td + k)] * s[(size_t)k];
                M[(size_t)(i * 2 * D + o)] = (float)acc;
            }
        }
        owned("transformer.out_layer.mod_table", { nt, 2 * D }, std::move(M));
    }
    {
        const int64_t g = lat / 2, n = g * g;
        std::vector<float> P((size_t)(3 * n), 0.0f);
        for (int64_t i = 0; i < n; ++i) {
            P[(size_t)(n + i)] = (float)(i / g);
            P[(size_t)(2 * n + i)] = (float)(i % g);
        }
        owned("transformer.rope_pos", { 3, n }, std::move(P));
    }
    for (SrcTensor& v : add) {
        auto it = index_.find(v.name);
        if (it != index_.end()) {
            tensors_[it->second] = std::move(v);
        } else {
            index_.emplace(v.name, tensors_.size());
            tensors_.push_back(std::move(v));
        }
    }
    for (SrcTensor& v : tensors_)
        if (!v.owned.empty()) v.data = v.owned.data();
    meta_.set("radiance.text", "none");
    {
        RadModelMeta& m = meta_.m;
        m.n_layers = geti("transformer.num_visual_blocks", 50);
        m.n_embd = D;
        m.head_dim = 128;
        m.n_head = m.n_head_kv = D / 128;
        m.n_ff = geti("transformer.ff_dim", 10240);
        m.n_vocab = 1;
        m.n_ctx_train = (lat / 2) * (lat / 2);
        m.rms_eps = 1e-5f;
        m.rope_theta = 10000.0f;
        m.rope_scale = 1.0f;
    }
    RAD_INFO("%s: Kandinsky ImageSR%s, %lld blocks of %lld, %lld baked timesteps, tiles of %lld "
             "latents", dir_.c_str(), flash ? " Flash" : "",
             (long long)geti("transformer.num_visual_blocks", 50),
             (long long)D, (long long)n_baked, (long long)lat);
    return RAD_OK;
}

/* Kandinsky 6.0 Video SR (Kandinsky6SRPipeline), its distilled PiFlow checkpoints: `scheduler.nfe`
 * transformer evaluations at fixed timesteps, each followed by a policy rollout that is linear in
 * the sample and the n_grid predictions. The pipeline's constants that are weights here, in f32:
 *
 *   transformer.visual_transformer_blocks.N.visual_modulation.table  [nfe, 6 D]: each step's
 *       block modulation, Linear(SiLU(temb)) in bf16 as the pipeline runs it (only `modulation`
 *       components are kept in f32, so `visual_modulation` is not), its values bf16
 *   transformer.out_layer.modulation.table  [nfe, 2 D]: the output layer's [shift | scale], f32
 *   transformer.piflow.S.weight / .bias  [C, D] / [C]: step S's rollout folded into the output
 *       linear. Every substep interpolates the grid's clean estimates x - sigma d_g with weights
 *       that sum to one, so the rollout leaves the sample's own coefficient at one and the step is
 *       x + sum_g B_g d_g = x + (sum_g B_g W_g) z + sum_g B_g b_g, z the modulated output norm
 *
 * temb is the time embedding of sigma 1000 plus the pooled-text bias, in f32. The schedule is
 * PiflowScheduler.set_timesteps(nfe) and its rollout, in f32 as torch computes them. */
int Checkpoint::finish_kandinsky6_sr() {
    auto find_t = [&](const std::string& n) -> SrcTensor* {
        auto it = index_.find(n);
        return it == index_.end() ? nullptr : &tensors_[it->second];
    };
    auto f32 = [](const SrcTensor* t) {
        std::vector<float> v((size_t)t->numel());
        for (size_t i = 0; i < v.size(); ++i)
            v[i] = rad_load_f32((const uint8_t*)t->data, t->rad_dtype, (int64_t)i);
        return v;
    };
    auto geti = [&](const char* k) {
        const char* v = meta_.get(k);
        return v ? std::atoll(v) : 0LL;
    };
    auto getf = [&](const char* k) {
        const char* v = meta_.get(k);
        return v ? std::atof(v) : 0.0;
    };
    auto bf16 = [](double x) { return rad_bf16_to_f32(rad_f32_to_bf16((float)x)); };
    const int64_t D = geti("transformer.model_dim"), td = geti("transformer.time_dim");
    const int64_t C = geti("transformer.in_visual_dim"), blocks = geti("transformer.num_visual_blocks");
    const int64_t n_grid = geti("scheduler.n_grid"), nfe = geti("scheduler.nfe");
    const int64_t substeps = geti("scheduler.num_policy_substeps");
    const float shift = (float)getf("scheduler.shift"), eps = (float)getf("scheduler.eps");
    const double final_scale = getf("scheduler.final_step_size_scale");
    SrcTensor* l1w = find_t("transformer.time_embeddings.timestep_embedder.linear_1.weight");
    SrcTensor* l1b = find_t("transformer.time_embeddings.timestep_embedder.linear_1.bias");
    SrcTensor* l2w = find_t("transformer.time_embeddings.timestep_embedder.linear_2.weight");
    SrcTensor* l2b = find_t("transformer.time_embeddings.timestep_embedder.linear_2.bias");
    SrcTensor* pooled = find_t("transformer.pooled_bias");
    SrcTensor* omw = find_t("transformer.out_layer.modulation.out_layer.weight");
    SrcTensor* omb = find_t("transformer.out_layer.modulation.out_layer.bias");
    SrcTensor* ow = find_t("transformer.out_layer.out_layer.weight");
    SrcTensor* ob = find_t("transformer.out_layer.out_layer.bias");
    if (D <= 0 || D > (1LL << 16) || D % 2 || td <= 0 || td > (1LL << 16) || C <= 0 ||
        C > (1LL << 14) || blocks <= 0 || blocks > 1024 || n_grid < 2 || n_grid > 1024 ||
        nfe < 1 || nfe > 1024 || substeps < 1 || substeps > 4096 ||
        !(shift > 0) || !(eps > 0) || !(final_scale > 0 && final_scale <= 1) || !l1w || !l1b ||
        !l2w || !l2b || !pooled || !omw || !omb || !ow || !ob || l1w->numel() != td * D ||
        l1b->numel() != td || l2w->numel() != td * td || l2b->numel() != td ||
        pooled->numel() != td || omw->numel() != 2 * D * td || omb->numel() != 2 * D ||
        ow->numel() != n_grid * C * D || ob->numel() != n_grid * C ||
        geti("transformer.out_visual_dim") != n_grid * C) {
        RAD_ERR("%s: not a distilled Kandinsky 6 Video SR bundle (a PiFlow transformer with "
                "n_grid x in_visual_dim outputs and a scheduler that names its nfe)", dir_.c_str());
        return RAD_E_UNSUPPORTED;
    }

    /* set_timesteps and the rollout, in torch's f32 arithmetic. */
    auto warp = [&](float t) { return shift * t / (1.0f + (shift - 1.0f) * t); };
    const double segment = 1.0 / ((double)nfe - (1.0 - final_scale));
    std::vector<float> raw((size_t)nfe), sigma((size_t)nfe);
    for (int64_t s = 0; s < nfe; ++s) {
        raw[(size_t)s] = 1.0f - (float)s * (float)segment;
        sigma[(size_t)s] = warp(raw[(size_t)s]);
    }
    std::vector<std::vector<double>> B((size_t)nfe, std::vector<double>((size_t)n_grid, 0.0));
    for (int64_t s = 0; s < nfe; ++s) {
        const float src = raw[(size_t)s], dst = s + 1 < nfe ? raw[(size_t)s + 1] : eps;
        const float seg = std::max(src - dst, 1e-4f), delta = src - dst;
        const int64_t n = std::max<int64_t>(1, (int64_t)std::nearbyint((double)delta * substeps));
        const float step = delta / (float)n;
        float t = src, sg = sigma[(size_t)s];
        auto& b = B[(size_t)s];
        for (int64_t k = 0; k < n; ++k) {
            const float u = std::min(std::max((t - dst) / seg, 0.0f), 1.0f) * (float)(n_grid - 1);
            const int64_t g0 = std::min<int64_t>(std::max<int64_t>((int64_t)std::floor(u), 0), n_grid - 2);
            const float t_next = std::max(t - step, 0.0f), sg_next = warp(t_next);
            const double r = ((double)sg_next - sg) / std::max(sg, eps);
            for (double& v : b) v *= 1.0 + r;
            b[(size_t)g0] += r * sigma[(size_t)s] * ((double)(g0 + 1) - u);
            b[(size_t)g0 + 1] += r * sigma[(size_t)s] * ((double)u - g0);
            t = t_next;
            sg = sg_next;
        }
    }

    /* temb per step: Timesteps(D, flip_sin_to_cos) then linear_1, SiLU, linear_2, plus the bias. */
    std::vector<std::vector<double>> temb((size_t)nfe);
    {
        const std::vector<float> W1 = f32(l1w), b1 = f32(l1b), W2 = f32(l2w), b2 = f32(l2b);
        const std::vector<float> pb = f32(pooled);
        const int64_t half = D / 2;
        for (int64_t s = 0; s < nfe; ++s) {
            const float ts = sigma[(size_t)s] * 1000.0f;
            std::vector<float> e((size_t)D);
            for (int64_t i = 0; i < half; ++i) {
                const float f = std::exp(-(float)std::log(10000.0) * (float)i / (float)half);
                const float a = ts * f;
                e[(size_t)i] = std::cos(a);
                e[(size_t)(half + i)] = std::sin(a);
            }
            std::vector<double> h((size_t)td);
            for (int64_t o = 0; o < td; ++o) {
                double acc = b1[(size_t)o];
                for (int64_t k = 0; k < D; ++k) acc += (double)W1[(size_t)(o * D + k)] * e[(size_t)k];
                h[(size_t)o] = acc / (1.0 + std::exp(-acc));
            }
            auto& out = temb[(size_t)s];
            out.resize((size_t)td);
            for (int64_t o = 0; o < td; ++o) {
                double acc = b2[(size_t)o];
                for (int64_t k = 0; k < td; ++k) acc += (double)W2[(size_t)(o * td + k)] * h[(size_t)k];
                out[(size_t)o] = (float)acc + pb[(size_t)o];
            }
        }
    }

    std::vector<SrcTensor> add;
    auto owned = [&](const std::string& name, std::vector<int64_t> shape, std::vector<float> d) {
        SrcTensor v;
        v.name = name;
        v.rad_dtype = RAD_F32;
        v.shape = std::move(shape);
        v.owned = std::move(d);
        v.bytes = (int64_t)v.owned.size() * 4;
        add.push_back(std::move(v));
    };
    /* Modulation(temb): `round` holds the input, weights and output at bf16, as a bf16 Linear. */
    auto modulation = [&](const SrcTensor* w, const SrcTensor* bias, int64_t n, bool round) {
        const std::vector<float> W = f32(w), b = f32(bias);
        std::vector<float> T((size_t)(nfe * n));
        for (int64_t s = 0; s < nfe; ++s) {
            std::vector<double> x((size_t)td);
            for (int64_t k = 0; k < td; ++k) {
                const double v = round ? bf16(temb[(size_t)s][(size_t)k]) : temb[(size_t)s][(size_t)k];
                x[(size_t)k] = round ? bf16(v / (1.0 + std::exp(-v))) : v / (1.0 + std::exp(-v));
            }
            for (int64_t o = 0; o < n; ++o) {
                double acc = round ? bf16(b[(size_t)o]) : b[(size_t)o];
                for (int64_t k = 0; k < td; ++k) {
                    const double wv = W[(size_t)(o * td + k)];
                    acc += (round ? bf16(wv) : wv) * x[(size_t)k];
                }
                T[(size_t)(s * n + o)] = round ? bf16(acc) : (float)acc;
            }
        }
        return T;
    };
    for (int64_t l = 0; l < blocks; ++l) {
        const std::string pre = "transformer.visual_transformer_blocks." + std::to_string(l) +
                                ".visual_modulation.";
        SrcTensor* w = find_t(pre + "out_layer.weight");
        SrcTensor* b = find_t(pre + "out_layer.bias");
        if (!w || !b || w->numel() != 6 * D * td || b->numel() != 6 * D) {
            RAD_ERR("%s: block %lld's visual modulation is missing or not [6 x %lld, %lld]",
                    dir_.c_str(), (long long)l, (long long)D, (long long)td);
            return RAD_E_UNSUPPORTED;
        }
        owned(pre + "table", { nfe, 6 * D }, modulation(w, b, 6 * D, true));
    }
    owned("transformer.out_layer.modulation.table", { nfe, 2 * D }, modulation(omw, omb, 2 * D, false));
    {
        const std::vector<float> W = f32(ow), b = f32(ob);
        for (int64_t s = 0; s < nfe; ++s) {
            std::vector<float> Wf((size_t)(C * D)), bf((size_t)C);
            for (int64_t c = 0; c < C; ++c) {
                double acc = 0.0;
                for (int64_t g = 0; g < n_grid; ++g) acc += B[(size_t)s][(size_t)g] * b[(size_t)(g * C + c)];
                bf[(size_t)c] = (float)acc;
                for (int64_t k = 0; k < D; ++k) {
                    double w = 0.0;
                    for (int64_t g = 0; g < n_grid; ++g)
                        w += B[(size_t)s][(size_t)g] * W[(size_t)((g * C + c) * D + k)];
                    Wf[(size_t)(c * D + k)] = (float)w;
                }
            }
            const std::string pre = "transformer.piflow." + std::to_string(s) + ".";
            owned(pre + "weight", { C, D }, std::move(Wf));
            owned(pre + "bias", { C }, std::move(bf));
        }
    }
    for (SrcTensor& v : add) {
        auto it = index_.find(v.name);
        if (it != index_.end()) {
            tensors_[it->second] = std::move(v);
        } else {
            index_.emplace(v.name, tensors_.size());
            tensors_.push_back(std::move(v));
        }
    }
    for (SrcTensor& v : tensors_)
        if (!v.owned.empty()) v.data = v.owned.data();
    meta_.set("radiance.text", "none");
    {
        RadModelMeta& m = meta_.m;
        m.n_layers = blocks;
        m.n_embd = D;
        m.head_dim = 64;
        m.n_head = m.n_head_kv = D / 64;
        m.n_ff = geti("transformer.ff_dim");
        m.n_vocab = 1;
        /* The default window's latent tokens: 9 frames of 512-pixel tiles. */
        m.n_ctx_train = 3 * 32 * 32;
        m.rms_eps = 1e-5f;
        m.rope_theta = 10000.0f;
        m.rope_scale = 1.0f;
    }
    RAD_INFO("%s: Kandinsky 6 Video SR, %lld blocks of %lld, %lld PiFlow steps of %lld substeps a "
             "unit", dir_.c_str(), (long long)blocks, (long long)D, (long long)nfe, (long long)substeps);
    return RAD_OK;
}

/* config.yaml's maps of scalars as dotted keys, a list's items space-separated, booleans as 1 and
 * 0 and a trailing comment dropped: the subset Hunyuan3D-2's configs are written in. Anything else
 * (a multi-line value, a list of maps) is refused, not guessed at. */
static int meta_from_yaml(const std::string& path, MetaOwn* out) {
    std::string text;
    const int rrc = read_text_file(path, text, (size_t)16 << 20);
    if (rrc != RAD_OK) {
        RAD_ERR("%s: cannot read", path.c_str());
        return rrc == RAD_E_FORMAT ? RAD_E_FORMAT : RAD_E_IO;
    }
    std::istringstream f(text);
    std::vector<std::pair<size_t, std::string>> stack;   /* indentation, key */
    std::string line;
    int ln = 0;
    auto trim = [](std::string s) {
        const size_t a = s.find_first_not_of(" \t\r"), b = s.find_last_not_of(" \t\r");
        return a == std::string::npos ? std::string() : s.substr(a, b - a + 1);
    };
    while (std::getline(f, line)) {
        if (++ln > 65536) {
            RAD_ERR("%s: exceeds 65536 lines", path.c_str());
            return RAD_E_FORMAT;
        }
        if (const size_t h = line.find(" #"); h != std::string::npos) line.resize(h);
        const std::string body = trim(line);
        if (body.empty() || body[0] == '#') continue;
        const size_t ind = line.find_first_not_of(' ');
        const size_t colon = body.find(':');
        if (colon == std::string::npos || body[0] == '-') {
            RAD_ERR("%s:%d: not a `key: value` line of the YAML this importer reads", path.c_str(), ln);
            return RAD_E_FORMAT;
        }
        while (!stack.empty() && stack.back().first >= ind) stack.pop_back();
        if (stack.size() >= 64) {
            RAD_ERR("%s:%d: YAML nesting exceeds 64 levels", path.c_str(), ln);
            return RAD_E_FORMAT;
        }
        const std::string key = trim(body.substr(0, colon));
        std::string val = trim(body.substr(colon + 1));
        std::string full;
        for (const auto& s : stack) full += s.second + ".";
        full += key;
        if (val.empty()) {
            stack.emplace_back(ind, key);
            continue;
        }
        if (val.front() == '[') {
            if (val.back() != ']') {
                RAD_ERR("%s:%d: a list must close on its line", path.c_str(), ln);
                return RAD_E_FORMAT;
            }
            std::string items;
            for (char& ch : val) if (ch == '[' || ch == ']' || ch == ',') ch = ' ';
            std::istringstream is(val);
            for (std::string it; is >> it;) items += (items.empty() ? "" : " ") + it;
            val = items;
        } else if (val == "True" || val == "true") {
            val = "1";
        } else if (val == "False" || val == "false") {
            val = "0";
        } else if (val.size() >= 2 && (val.front() == '"' || val.front() == '\'') &&
                   val.back() == val.front()) {
            val = val.substr(1, val.size() - 2);
        }
        out->set(full, val);
    }
    return RAD_OK;
}

/* A Hunyuan3D-2 shape model (tencent/Hunyuan3D-2's hunyuan3d-dit-v2-0 and its kin): a folder of
 * config.yaml and one safetensors holding three networks under `model.` (the DiT),
 * `conditioner.` (DINOv2's image encoder) and `vae.` (the shape VAE), the names kept. config.yaml's
 * keys go into the metadata by dotted path (model.params.hidden_size, vae.params.scale_factor,
 * conditioner.params.main_image_encoder.kwargs.config.num_hidden_layers, ...). The architecture
 * is `hunyuan3d2`, and the model reads no text (`radiance.text` none). */
int Checkpoint::open_hy3d(const std::string& weights) {
    kind_ = SafeT;
    RAD_TRY(add_shard(weights));
    RAD_TRY(meta_from_yaml(dir_ + "/config.yaml", &meta_));
    meta_.arch = "hunyuan3d2";
    meta_.set("radiance.text", "none");
    /* The typed dimensions are the denoiser's: its blocks, width and heads, read off its tensors;
     * the vocabulary is the one token of a model that reads no text, and the context a step's
     * rows (both branches of the 1370 conditioning rows and the latent). */
    {
        RadModelMeta& m = meta_.m;
        const SrcTensor* lat = find("model.latent_in.weight");
        const SrcTensor* mlp = find("model.double_blocks.0.img_mlp.0.weight");
        const SrcTensor* qn = find("model.double_blocks.0.img_attn.norm.query_norm.scale");
        const SrcTensor* vae = find("vae.post_kl.weight");
        int64_t layers = 0;
        while (find("model.double_blocks." + std::to_string(layers) + ".img_mod.lin.weight"))
            ++layers;
        for (int64_t s = 0; find("model.single_blocks." + std::to_string(s) + ".linear1.weight"); ++s)
            ++layers;
        if (!lat || lat->shape.size() != 2 || !mlp || mlp->shape.size() != 2 || !qn ||
            qn->shape.size() != 1 || qn->shape[0] <= 0 || !vae || !layers) {
            RAD_ERR("%s: Hunyuan3D-2's DiT or shape VAE is incomplete", weights.c_str());
            return RAD_E_FORMAT;
        }
        m.n_layers = layers;
        m.n_embd = lat->shape[0];
        m.head_dim = qn->shape[0];
        m.n_head = m.n_head_kv = m.n_embd / m.head_dim;
        m.n_ff = mlp->shape[0];
        m.n_vocab = 1;
        m.n_ctx_train = 2 * (1370 + 3072);
        m.rms_eps = 1e-6f;
        m.rope_theta = 10000.0f;
        m.rope_scale = 1.0f;
    }
    meta_.finish();
    return RAD_OK;
}

/* Whether `file` is a Hunyuan3D-2 shape checkpoint: its DiT and image encoder by name. */
static bool hy3d_weights(const std::string& file) {
    SafeTensorsFile probe;
    if (probe.open(file) != RAD_OK) return false;
    bool dit = false, enc = false;
    for (const auto& t : probe.tensors()) {
        dit = dit || t.name == "model.latent_in.weight";
        enc = enc || t.name.starts_with("conditioner.main_image_encoder.");
    }
    return dit && enc;
}

/* A single-file Stable Diffusion XL checkpoint in Stability's (sgm) layout, the form SDXL and its
 * finetunes (Illustrious, NoobAI, Pony and the rest) are published in: one safetensors holding
 *
 *   model.diffusion_model.*                the UNet, under the names it is trained and adapted
 *                                          (LoRA) under, kept as they are;
 *   conditioner.embedders.0.transformer.*  CLIP ViT-L's text model, already in transformers'
 *                                          CLIPTextModel names, kept;
 *   conditioner.embedders.1.model.*        OpenCLIP ViT-bigG's text tower in open_clip's names,
 *                                          read as transformers' CLIPTextModelWithProjection
 *                                          under conditioner.embedders.1.transformer.: each
 *                                          block's fused in_proj split into q/k/v_proj (row
 *                                          views, nothing copied), c_fc / c_proj as fc1 / fc2,
 *                                          ln_1 / ln_2 / ln_final as layer_norm1 / layer_norm2 /
 *                                          final_layer_norm, and the (in, out) text_projection
 *                                          transposed into a linear's (out, in)
 *                                          `text_projection.weight`;
 *   first_stage_model.*                    the VAE, its decoder read in diffusers' AutoencoderKL
 *                                          names under vae. (its 1 x 1 attention convolutions
 *                                          keep their rank-4 shape).
 *
 * A `v_pred` tensor marks a v-prediction model and `ztsnr` one trained to a zero terminal SNR
 * (ComfyUI's convention): they become the `sdxl.prediction` and `sdxl.zero_snr` keys. The
 * architecture is `sdxl`. The checkpoint holds no tokenizer; rad-convert takes CLIP's with
 * --tokenizer. */
int Checkpoint::open_sgm() {
    kind_ = SafeT;
    RAD_TRY(add_shard(path_));
    bool vpred = false, zsnr = false;
    std::vector<SrcTensor> add;
    std::vector<std::string> drop;
    auto rename = [&](const SrcTensor& t, const std::string& name) {
        SrcTensor v = t;
        v.name = name;
        add.push_back(std::move(v));
        drop.push_back(t.name);
    };
    const std::string g_old = "conditioner.embedders.1.model.";
    const std::string g_new = "conditioner.embedders.1.transformer.";
    const std::string tm = g_new + "text_model.";
    const std::string v_old = "first_stage_model.";
    for (const SrcTensor& t : tensors_) {
        const std::string& n = t.name;
        if (n == "v_pred") { vpred = true; continue; }
        if (n == "ztsnr") { zsnr = true; continue; }
        if (n.starts_with(g_old)) {
            const std::string r = n.substr(g_old.size());
            if (r == "token_embedding.weight") {
                rename(t, tm + "embeddings.token_embedding.weight");
            } else if (r == "positional_embedding") {
                rename(t, tm + "embeddings.position_embedding.weight");
            } else if (r.starts_with("ln_final.")) {
                rename(t, tm + "final_layer_norm." + r.substr(std::strlen("ln_final.")));
            } else if (r == "text_projection") {
                /* x @ P in open_clip; a linear's weight is P^T. */
                if (t.shape.size() != 2 || !t.data ||
                    (t.rad_dtype != RAD_F16 && t.rad_dtype != RAD_BF16 && t.rad_dtype != RAD_F32)) {
                    RAD_ERR("%s: '%s' is not a 2-D float matrix", path_.c_str(), n.c_str());
                    return RAD_E_FORMAT;
                }
                const int64_t a = t.shape[0], b = t.shape[1];
                const int64_t es = rad_dtype_bytes(t.rad_dtype, 1);
                const size_t nbytes = (size_t)(a * b * es);
                owned_.push_back(std::make_unique<uint8_t[]>(nbytes));
                owned_bytes_ += nbytes;
                uint8_t* dst = owned_.back().get();
                const uint8_t* src = (const uint8_t*)t.data;
                for (int64_t i = 0; i < a; ++i)
                    for (int64_t j = 0; j < b; ++j)
                        std::memcpy(dst + (size_t)((j * a + i) * es),
                                    src + (size_t)((i * b + j) * es), (size_t)es);
                SrcTensor v = t;
                v.name = g_new + "text_projection.weight";
                v.shape = { b, a };
                v.data = dst;
                add.push_back(std::move(v));
                drop.push_back(n);
            } else if (r.starts_with("transformer.resblocks.")) {
                /* transformer.resblocks.N.<rest> */
                const size_t p0 = std::strlen("transformer.resblocks.");
                const size_t dot = r.find('.', p0);
                if (dot == std::string::npos) continue;
                const std::string layer = tm + "encoder.layers." + r.substr(p0, dot - p0) + ".";
                const std::string rest = r.substr(dot + 1);
                if (rest == "attn.in_proj_weight" || rest == "attn.in_proj_bias") {
                    const bool w = rest == "attn.in_proj_weight";
                    if (t.shape.empty() || t.shape[0] <= 0 || t.shape[0] % 3 || !t.data) {
                        RAD_ERR("%s: '%s' does not split into q, k and v", path_.c_str(),
                                n.c_str());
                        return RAD_E_FORMAT;
                    }
                    const int64_t d = t.shape[0] / 3, rb = t.bytes / t.shape[0];
                    const char* part[3] = { "q_proj", "k_proj", "v_proj" };
                    for (int k = 0; k < 3; ++k) {
                        SrcTensor v = t;
                        v.name = layer + "self_attn." + part[k] + (w ? ".weight" : ".bias");
                        v.shape[0] = d;
                        v.bytes = rb * d;
                        v.data = (const uint8_t*)t.data + (size_t)(k * d * rb);
                        add.push_back(std::move(v));
                    }
                    drop.push_back(n);
                } else {
                    static const std::pair<const char*, const char*> kMap[] = {
                        { "attn.out_proj.", "self_attn.out_proj." }, { "ln_1.", "layer_norm1." },
                        { "ln_2.", "layer_norm2." }, { "mlp.c_fc.", "mlp.fc1." },
                        { "mlp.c_proj.", "mlp.fc2." } };
                    for (const auto& [from, to] : kMap)
                        if (rest.starts_with(from)) {
                            rename(t, layer + to + rest.substr(std::strlen(from)));
                            break;
                        }
                }
            }
            continue;
        }
        if (n.starts_with(v_old + "decoder.") || n.starts_with(v_old + "post_quant_conv.")) {
            /* diffusers' convert_ldm_vae_checkpoint, the decoder's half. */
            std::string r = n.substr(v_old.size());
            auto sub = [&](const std::string& from, const std::string& to) {
                const size_t at = r.find(from);
                if (at != std::string::npos) r.replace(at, from.size(), to);
            };
            sub("decoder.mid.block_1.", "decoder.mid_block.resnets.0.");
            sub("decoder.mid.block_2.", "decoder.mid_block.resnets.1.");
            sub("decoder.mid.attn_1.norm.", "decoder.mid_block.attentions.0.group_norm.");
            sub("decoder.mid.attn_1.q.", "decoder.mid_block.attentions.0.to_q.");
            sub("decoder.mid.attn_1.k.", "decoder.mid_block.attentions.0.to_k.");
            sub("decoder.mid.attn_1.v.", "decoder.mid_block.attentions.0.to_v.");
            sub("decoder.mid.attn_1.proj_out.", "decoder.mid_block.attentions.0.to_out.0.");
            sub("decoder.norm_out.", "decoder.conv_norm_out.");
            if (r.starts_with("decoder.up.")) {
                /* up.i runs at the i-th resolution from the bottom of the encoder's pyramid;
                 * up_blocks count in the order the decoder runs them. */
                const size_t p0 = std::strlen("decoder.up."), dot = r.find('.', p0);
                if (dot == std::string::npos) continue;
                const int i = std::atoi(r.substr(p0, dot - p0).c_str());
                std::string rest = r.substr(dot + 1);
                if (rest.starts_with("block.")) rest = "resnets." + rest.substr(6);
                else if (rest.starts_with("upsample.")) rest = "upsamplers.0." + rest.substr(9);
                r = "decoder.up_blocks." + std::to_string(3 - i) + "." + rest;
            }
            sub(".nin_shortcut.", ".conv_shortcut.");
            rename(t, "vae." + r);
        }
    }
    for (const std::string& n : drop) index_.erase(n);
    for (SrcTensor& v : add) {
        if (index_.count(v.name)) {
            RAD_ERR("%s: '%s' is read from two tensors", path_.c_str(), v.name.c_str());
            return RAD_E_FORMAT;
        }
        index_.emplace(v.name, tensors_.size());
        tensors_.push_back(std::move(v));
    }
    meta_.arch = "sdxl";
    const size_t slash = path_.find_last_of('/');
    meta_.name = slash == std::string::npos ? path_ : path_.substr(slash + 1);
    meta_.kv("sdxl.prediction", vpred ? "v" : "eps");
    meta_.kv("sdxl.zero_snr", zsnr ? "1" : "0");
    /* The typed dimensions are the conditioning network's, OpenCLIP bigG's text tower (as a
     * diffusers pipeline's are its text encoder's), read off its tensors. */
    {
        RadModelMeta& m = meta_.m;
        const SrcTensor* tok = find(tm + "embeddings.token_embedding.weight");
        const SrcTensor* fc1 = find(tm + "encoder.layers.0.mlp.fc1.weight");
        int64_t layers = 0;
        while (find(tm + "encoder.layers." + std::to_string(layers) + ".layer_norm1.weight"))
            ++layers;
        if (!tok || tok->shape.size() != 2 || !fc1 || fc1->shape.size() != 2 || !layers) {
            RAD_ERR("%s: OpenCLIP bigG's text tower is incomplete", path_.c_str());
            return RAD_E_FORMAT;
        }
        m.n_layers = layers;
        m.n_embd = tok->shape[1];
        m.head_dim = 64;
        m.n_head = m.n_head_kv = m.n_embd / 64;
        m.n_ff = fc1->shape[0];
        m.n_vocab = tok->shape[0];
        m.n_ctx_train = 77;
        m.rms_eps = 1e-5f;
        m.rope_theta = 10000.0f;
        m.rope_scale = 1.0f;
    }
    meta_.finish();
    return RAD_OK;
}

/* ESRGAN's RRDBNet, the network behind Real-ESRGAN and most community upscalers (4x-UltraSharp,
 * NMKD, ...), as one safetensors or torch.save file, under either of its two spellings:
 *
 *   BasicSR's   conv_first, body.N.rdb{1,2,3}.conv{1..5}, conv_body, conv_up{1,2,3}, conv_hr,
 *               conv_last (Real-ESRGAN's releases; a `params_ema` or `params` wrapper dropped,
 *               params_ema preferred, as Real-ESRGAN's loader does)
 *   ESRGAN's    model.0, model.1.sub.N.RDB{1,2,3}.conv{1..5}.0, model.1.sub.<blocks> (the trunk's
 *               closing conv), then the remaining model.K convolutions in order: the upsampling
 *               ones, the high-resolution one and the last
 *
 * read as BasicSR's names under esrgan., the layout the `esrgan` plugin declares. The geometry is
 * read off the tensors: the features and growth channels, the blocks, the upsampling steps and
 * the input's channels (3, or 12 or 48 for the x2 and x1 models, which pixel_unshuffle the
 * picture by 2 or 4 first), as esrgan.* keys. */
static bool esrgan_names(const std::vector<std::string>& names) {
    bool a = false, b = false, c = false, d = false;
    for (std::string n : names) {
        for (const char* p : { "params_ema.", "params." })
            if (n.starts_with(p)) { n = n.substr(std::strlen(p)); break; }
        a = a || n == "conv_first.weight";
        b = b || n == "body.0.rdb1.conv1.weight";
        c = c || n == "model.0.weight";
        d = d || n == "model.1.sub.0.RDB1.conv1.0.weight";
    }
    return (a && b) || (c && d);
}

int Checkpoint::load_single_file(bool torch) {
    kind_ = SafeT;
    if (!torch) return add_shard(path_);
    auto tz = std::make_unique<TorchZipFile>();
    std::string why;
    if (tz->open(path_, &why) < 0) {
        RAD_ERR("%s: %s", path_.c_str(), why.c_str());
        return RAD_E_FORMAT;
    }
    for (const TorchTensor& t : tz->tensors()) {
        SrcTensor s;
        s.name = t.name;
        s.rad_dtype = t.dtype;
        s.shape = t.shape;
        s.data = t.data;
        s.bytes = (int64_t)t.bytes;
        index_.emplace(s.name, tensors_.size());
        tensors_.push_back(std::move(s));
    }
    torch_.push_back(std::move(tz));
    return RAD_OK;
}

int Checkpoint::open_esrgan(bool torch) {
    RAD_TRY(load_single_file(torch));
    bool ema = false;
    for (const SrcTensor& t : tensors_) ema = ema || t.name.starts_with("params_ema.");
    /* The wrapper dropped; anything not a convolution's weight or bias is passed over. */
    std::vector<SrcTensor> src;
    for (const SrcTensor& t : tensors_) {
        std::string n = t.name;
        if (n.starts_with("params_ema.")) n = n.substr(11);
        else if (n.starts_with("params.")) { if (ema) continue; n = n.substr(7); }
        if (!(n.ends_with(".weight") || n.ends_with(".bias"))) continue;
        SrcTensor v = t;
        v.name = n;
        src.push_back(std::move(v));
    }
    bool old = false;
    for (const SrcTensor& t : src) old = old || t.name == "model.0.weight";
    std::vector<SrcTensor> out;
    auto put = [&](const SrcTensor& t, const std::string& name) {
        SrcTensor v = t;
        v.name = "esrgan." + name;
        out.push_back(std::move(v));
    };
    int64_t blocks = 0;
    if (old) {
        for (const SrcTensor& t : src)
            if (t.name.starts_with("model.1.sub.") && t.name.find(".RDB1.conv1.0.weight") != std::string::npos)
                ++blocks;
        std::vector<int> tail;     /* model.K, K > 1: the convolutions after the trunk */
        for (const SrcTensor& t : src) {
            const std::string& n = t.name;
            const std::string sub = "model.1.sub.";
            if (n.starts_with(sub)) {
                const size_t d = n.find('.', sub.size());
                if (d == std::string::npos) continue;
                const int i = std::atoi(n.substr(sub.size(), d - sub.size()).c_str());
                const std::string rest = n.substr(d + 1);
                if (i == blocks) { put(t, "conv_body." + rest); continue; }
                /* RDB1.conv1.0.weight -> rdb1.conv1.weight */
                if (rest.size() > 5 && rest.starts_with("RDB")) {
                    std::string r = "rdb" + rest.substr(3);
                    const size_t z = r.find(".0.");
                    if (z == std::string::npos) continue;
                    r.erase(z, 2);
                    put(t, "body." + std::to_string(i) + "." + r);
                }
                continue;
            }
            if (n == "model.0.weight" || n == "model.0.bias") { put(t, "conv_first." + n.substr(8)); continue; }
            if (n.starts_with("model.") && n.ends_with(".weight")) {
                const int k = std::atoi(n.substr(6).c_str());
                if (k > 1) tail.push_back(k);
            }
        }
        std::sort(tail.begin(), tail.end());
        if (tail.size() < 2) {
            RAD_ERR("%s: an ESRGAN checkpoint without its high-resolution and last convolutions",
                    path_.c_str());
            return RAD_E_FORMAT;
        }
        for (size_t i = 0; i < tail.size(); ++i) {
            const std::string to = i + 2 == tail.size() ? "conv_hr"
                                 : i + 1 == tail.size() ? "conv_last"
                                 : "conv_up" + std::to_string(i + 1);
            for (const char* p : { ".weight", ".bias" })
                for (const SrcTensor& t : src)
                    if (t.name == "model." + std::to_string(tail[i]) + p) put(t, to + p);
        }
    } else {
        for (const SrcTensor& t : src) {
            put(t, t.name);
            if (t.name.starts_with("body.") && t.name.ends_with(".rdb1.conv1.weight")) ++blocks;
        }
    }
    tensors_.clear();
    index_.clear();
    for (SrcTensor& v : out) {
        if (index_.count(v.name)) {
            RAD_ERR("%s: '%s' is read from two tensors", path_.c_str(), v.name.c_str());
            return RAD_E_FORMAT;
        }
        index_.emplace(v.name, tensors_.size());
        tensors_.push_back(std::move(v));
    }
    const SrcTensor* first = find("esrgan.conv_first.weight");
    const SrcTensor* c1 = find("esrgan.body.0.rdb1.conv1.weight");
    const SrcTensor* last = find("esrgan.conv_last.weight");
    if (!first || first->shape.size() != 4 || !c1 || c1->shape.size() != 4 || !last ||
        last->shape.size() != 4 || blocks < 1) {
        RAD_ERR("%s: not a complete RRDBNet (conv_first, body.0.rdb1.conv1 and conv_last)",
                path_.c_str());
        return RAD_E_FORMAT;
    }
    int64_t ups = 0;
    while (find("esrgan.conv_up" + std::to_string(ups + 1) + ".weight")) ++ups;
    const int64_t in_ch = first->shape[1];
    const int64_t unshuffle = in_ch == 3 ? 1 : in_ch == 12 ? 2 : in_ch == 48 ? 4 : 0;
    if (!unshuffle || last->shape[0] != 3 || (1ll << ups) < unshuffle) {
        RAD_ERR("%s: an RRDBNet of %lld input and %lld output channels with %lld upsampling "
                "steps; served are RGB in (3, or 12 / 48 pixel-unshuffled) and RGB out",
                path_.c_str(), (long long)in_ch, (long long)last->shape[0], (long long)ups);
        return RAD_E_UNSUPPORTED;
    }
    meta_.arch = "esrgan";
    meta_.set("radiance.text", "none");   /* pixels in, pixels out: no vocab */
    const size_t slash = path_.find_last_of('/');
    meta_.name = slash == std::string::npos ? path_ : path_.substr(slash + 1);
    meta_.kv("esrgan.scale", std::to_string((1ll << ups) / unshuffle));
    meta_.kv("esrgan.unshuffle", std::to_string(unshuffle));
    meta_.kv("esrgan.ups", std::to_string(ups));
    meta_.kv("esrgan.feat", std::to_string(first->shape[0]));
    meta_.kv("esrgan.grow", std::to_string(c1->shape[0]));
    meta_.kv("esrgan.blocks", std::to_string(blocks));
    meta_.kv("esrgan.in_ch", std::to_string(in_ch));
    /* The typed dimensions, which every container carries: the trunk's, read as one "layer" a
     * dense block of nf features in one head. Nothing reads them as a transformer's. */
    {
        RadModelMeta& m = meta_.m;
        m.n_layers = blocks * 3;
        m.n_embd = first->shape[0];
        m.head_dim = m.n_embd;
        m.n_head = m.n_head_kv = 1;
        m.n_ff = c1->shape[0];
        m.n_vocab = 1;
        m.n_ctx_train = 512 * 512;
        m.rms_eps = 1e-6f;
        m.rope_theta = 10000.0f;
        m.rope_scale = 1.0f;
    }
    meta_.finish();
    RAD_INFO("%s: ESRGAN RRDBNet x%lld, %lld blocks of %lld features (growth %lld)%s",
             path_.c_str(), (long long)((1ll << ups) / unshuffle), (long long)blocks,
             (long long)first->shape[0], (long long)c1->shape[0],
             unshuffle > 1 ? fmt(", the picture pixel-unshuffled by %lld first",
                                 (long long)unshuffle).c_str() : "");
    return RAD_OK;
}

/* RealPLKSR (neosr's partial large-kernel network: 4xNomosWebPhoto_RealPLKSR, 4x-UltraSharpV2_Lite,
 * ...) as one safetensors or torch.save file: feats.0 the first 3x3 convolution, feats.1..B the
 * blocks (channel_mixer.0 / .2, lk.conv, attn.f.0, refine, and `norm` a GroupNorm or `layer_norm`
 * a LayerNorm), feats.<B+2> the last convolution (B+1 is a dropout), kept under plk. with their
 * own names. The geometry goes to plk.* keys; the DySample output head (to_img.*) is refused by
 * name, as its grid sampling is not served. */
static bool realplksr_names(const std::vector<std::string>& names) {
    bool a = false, b = false;
    for (std::string n : names) {
        for (const char* p : { "params_ema.", "params." })
            if (n.starts_with(p)) { n = n.substr(std::strlen(p)); break; }
        a = a || n == "feats.0.weight";
        b = b || n == "feats.1.lk.conv.weight";
    }
    return a && b;
}

int Checkpoint::open_realplksr(bool torch) {
    RAD_TRY(load_single_file(torch));
    bool ema = false;
    for (const SrcTensor& t : tensors_) ema = ema || t.name.starts_with("params_ema.");
    std::vector<SrcTensor> out;
    bool dysample = false;
    int64_t last = -1, blocks = 0;
    for (const SrcTensor& t : tensors_) {
        std::string n = t.name;
        if (n.starts_with("params_ema.")) n = n.substr(11);
        else if (n.starts_with("params.")) { if (ema) continue; n = n.substr(7); }
        if (n.starts_with("to_img.")) dysample = true;
        if (!n.starts_with("feats.")) continue;
        const int64_t i = std::atoll(n.substr(6).c_str());
        last = std::max(last, i);
        if (n.ends_with(".lk.conv.weight")) ++blocks;
        SrcTensor v = t;
        v.name = "plk." + n;
        out.push_back(std::move(v));
    }
    if (dysample) {
        RAD_ERR("%s: a RealPLKSR with the DySample output head (to_img.*), which is not served yet; "
                "the pixel-shuffle releases (e.g. 4xNomosWebPhoto_RealPLKSR) are", path_.c_str());
        return RAD_E_UNSUPPORTED;
    }
    tensors_.clear();
    index_.clear();
    for (SrcTensor& v : out) {
        if (index_.count(v.name)) {
            RAD_ERR("%s: '%s' is read from two tensors", path_.c_str(), v.name.c_str());
            return RAD_E_FORMAT;
        }
        index_.emplace(v.name, tensors_.size());
        tensors_.push_back(std::move(v));
    }
    const SrcTensor* first = find("plk.feats.0.weight");
    const SrcTensor* lk = find("plk.feats.1.lk.conv.weight");
    const SrcTensor* mix = find("plk.feats.1.channel_mixer.0.weight");
    const SrcTensor* lastw = find("plk.feats." + std::to_string(last) + ".weight");
    const bool ln = find("plk.feats.1.layer_norm.weight") != nullptr;
    if (!first || first->shape.size() != 4 || !lk || lk->shape.size() != 4 || !mix ||
        mix->shape.size() != 4 || !lastw || lastw->shape.size() != 4 || blocks < 1 ||
        last != blocks + 2 || (!ln && !find("plk.feats.1.norm.weight"))) {
        RAD_ERR("%s: not a complete RealPLKSR (feats.0, %lld blocks with lk / channel_mixer / norm, "
                "the last convolution at feats.%lld)", path_.c_str(), (long long)blocks,
                (long long)(blocks + 2));
        return RAD_E_FORMAT;
    }
    const int64_t out_ch = lastw->shape[0], in_ch = first->shape[1];
    int64_t scale = 1;
    while (scale < 64 && scale * scale * 3 < out_ch) ++scale;
    if (in_ch != 3 || scale * scale * 3 != out_ch || lk->shape[2] != lk->shape[3] ||
        lk->shape[2] % 2 == 0) {
        RAD_ERR("%s: a RealPLKSR of %lld input and %lld output channels and a %lldx%lld large "
                "kernel; served are RGB in, 3 s^2 out and an odd square kernel", path_.c_str(),
                (long long)in_ch, (long long)out_ch, (long long)lk->shape[2], (long long)lk->shape[3]);
        return RAD_E_UNSUPPORTED;
    }
    meta_.arch = "realplksr";
    meta_.set("radiance.text", "none");
    const size_t slash = path_.find_last_of('/');
    meta_.name = slash == std::string::npos ? path_ : path_.substr(slash + 1);
    meta_.kv("plk.scale", std::to_string(scale));
    meta_.kv("plk.blocks", std::to_string(blocks));
    meta_.kv("plk.dim", std::to_string(first->shape[0]));
    meta_.kv("plk.mlp", std::to_string(mix->shape[0]));
    meta_.kv("plk.pdim", std::to_string(lk->shape[0]));
    meta_.kv("plk.kernel", std::to_string(lk->shape[2]));
    meta_.kv("plk.norm", ln ? "layer" : "group");
    meta_.kv("plk.last", std::to_string(last));
    {
        RadModelMeta& m = meta_.m;
        m.n_layers = blocks;
        m.n_embd = first->shape[0];
        m.head_dim = m.n_embd;
        m.n_head = m.n_head_kv = 1;
        m.n_ff = mix->shape[0];
        m.n_vocab = 1;
        m.n_ctx_train = 256 * 256;
        m.rms_eps = 1e-6f;
        m.rope_theta = 10000.0f;
        m.rope_scale = 1.0f;
    }
    meta_.finish();
    RAD_INFO("%s: RealPLKSR x%lld, %lld blocks of %lld features, a %lldx%lld kernel over %lld of "
             "them, %s", path_.c_str(), (long long)scale, (long long)blocks,
             (long long)first->shape[0], (long long)lk->shape[2], (long long)lk->shape[2],
             (long long)lk->shape[0], ln ? "LayerNorm" : "GroupNorm");
    return RAD_OK;
}

/* DAT (the Dual Aggregation Transformer: 4xFaceUpSharpDAT, 4xRealWebPhoto_v4_dat2, 4xNomos2_hq_dat2,
 * ...) as one safetensors or torch.save file, spandrel's / the paper's names kept under dat.
 * Inference-time constants are made here, in f32, so the plugin runs only the network:
 *
 *   every BatchNorm (attn.dwconv.1, channel_interaction.2, spatial_interaction.1) folded into the
 *   convolution before it: attn.dwconv, attn.ci1 / ci2, attn.si1 / si2
 *   each spatial block's two position-bias tables, the DynamicPosBias MLP run over its stored
 *   rpe_biases: attn.rpb0 / rpb1 [(2 h - 1)(2 w - 1), heads / 2] (window h x w, then w x h)
 *   the RGB mean (0.4488, 0.4371, 0.4040) the network subtracts from its input and adds to its
 *   output, folded into conv_first's and the last convolution's biases (exact but at the zero
 *   padding of the first convolution, which lies in a tile's halo)
 *
 * The geometry goes to dat.* keys; relative_position_index, the attention masks and the
 * BatchNorm counters are dropped (the plugin's kernels compute both). */
static bool dat_names(const std::vector<std::string>& names) {
    bool a = false, b = false, c = false;
    for (std::string n : names) {
        for (const char* p : { "params_ema.", "params." })
            if (n.starts_with(p)) { n = n.substr(std::strlen(p)); break; }
        a = a || n == "conv_first.weight";
        b = b || n == "before_RG.1.weight";
        c = c || n == "layers.0.blocks.0.attn.qkv.weight";
    }
    return a && b && c;
}

int Checkpoint::open_dat(bool torch) {
    RAD_TRY(load_single_file(torch));
    bool ema = false;
    for (const SrcTensor& t : tensors_) ema = ema || t.name.starts_with("params_ema.");
    std::unordered_map<std::string, const SrcTensor*> src;
    for (const SrcTensor& t : tensors_) {
        std::string n = t.name;
        if (n.starts_with("params_ema.")) n = n.substr(11);
        else if (n.starts_with("params.")) { if (ema) continue; n = n.substr(7); }
        src[n] = &t;
    }
    auto get = [&](const std::string& n) -> const SrcTensor* {
        auto it = src.find(n);
        return it == src.end() ? nullptr : it->second;
    };
    auto f32 = [](const SrcTensor* t) {
        std::vector<float> v((size_t)(t ? t->numel() : 0));
        for (size_t i = 0; i < v.size(); ++i)
            v[i] = rad_load_f32((const uint8_t*)t->data, t->rad_dtype, (int64_t)i);
        return v;
    };
    const SrcTensor* first = get("conv_first.weight");
    if (!first || first->shape.size() != 4) {
        RAD_ERR("%s: a DAT without conv_first", path_.c_str());
        return RAD_E_FORMAT;
    }
    const int64_t embed = first->shape[0], in_ch = first->shape[1];
    if (in_ch != 3 || embed < 1) {
        RAD_ERR("%s: a DAT with %lld input channels and %lld embed dim; served are RGB with positive embed",
                path_.c_str(), (long long)in_ch, (long long)embed);
        return RAD_E_UNSUPPORTED;
    }
    int64_t layers = 0;
    while (get("layers." + std::to_string(layers) + ".blocks.0.attn.qkv.weight")) ++layers;
    std::vector<int64_t> depth, heads;
    for (int64_t i = 0; i < layers; ++i) {
        const std::string L = "layers." + std::to_string(i) + ".blocks.";
        int64_t d = 0;
        while (get(L + std::to_string(d) + ".attn.qkv.weight")) ++d;
        depth.push_back(d);
        const SrcTensor* t = d >= 2 ? get(L + "1.attn.temperature") : nullptr;
        const SrcTensor* p3 = get(L + "0.attn.attns.0.pos.pos3.2.weight");
        heads.push_back(t && !t->shape.empty() ? t->shape[0]
                                               : p3 && !p3->shape.empty() ? p3->shape[0] * 2 : 0);
    }
    const SrcTensor* rpe = get("layers.0.blocks.0.attn.attns.0.rpe_biases");
    const SrcTensor* fc1 = get("layers.0.blocks.0.ffn.fc1.weight");
    const bool one_conv = get("conv_after_body.weight") != nullptr;
    const bool direct = get("conv_last.weight") == nullptr;
    if (layers < 1 || !rpe || rpe->shape.size() != 2 || rpe->shape[0] < 1 || rpe->shape[1] != 2 ||
        !fc1 || fc1->shape.empty() || (!one_conv && !get("conv_after_body.4.weight"))) {
        RAD_ERR("%s: not a complete DAT (layers.N.blocks.M with spatial attention's rpe_biases, "
                "the FFN, conv_after_body)", path_.c_str());
        return RAD_E_FORMAT;
    }
    /* The window: rpe_biases' last row is (h - 1, w - 1). */
    const std::vector<float> rv = f32(rpe);
    const int64_t split_h = (int64_t)std::lround(rv[rv.size() - 2]) + 1;
    const int64_t split_w = (int64_t)std::lround(rv[rv.size() - 1]) + 1;
    int64_t scale = 0, feat = 0, ups = 0;
    if (direct) {
        const SrcTensor* u = get("upsample.0.weight");
        if (!u || u->shape.size() != 4) {
            RAD_ERR("%s: a DAT with neither conv_last nor upsample.0", path_.c_str());
            return RAD_E_FORMAT;
        }
        feat = u->shape[1];
        while (scale < 64 && (scale + 1) * (scale + 1) * in_ch <= u->shape[0]) ++scale;
        if (scale * scale * in_ch != u->shape[0]) scale = 0;
    } else {
        const SrcTensor* cb = get("conv_before_upsample.0.weight");
        feat = cb && !cb->shape.empty() ? cb->shape[0] : 0;
        while (ups <= 8 && get("upsample." + std::to_string(2 * ups) + ".weight")) ++ups;
        const SrcTensor* u0 = get("upsample.0.weight");
        if (u0 && !u0->shape.empty() && u0->shape[0] == 9 * feat && ups == 1) scale = 3;
        else if (u0 && !u0->shape.empty() && ups >= 1 && ups <= 8 && u0->shape[0] == 4 * feat)
            scale = 1ll << ups;
    }
    bool same_heads = !heads.empty();
    for (int64_t h : heads) same_heads = same_heads && h == heads[0] && h >= 2 && h % 2 == 0;
    if (in_ch != 3 || scale < 2 || feat < 1 || !same_heads || embed % heads[0] ||
        split_h < 1 || split_w < 1) {
        RAD_ERR("%s: a DAT of %lld input channels, scale %lld, heads %lld..; served are RGB, x2/x3/"
                "x4/x8 and one even head count", path_.c_str(), (long long)in_ch, (long long)scale,
                (long long)heads[0]);
        return RAD_E_UNSUPPORTED;
    }

    /* Read before tensors_ is rebuilt below (src and its pointers die with it). */
    const int64_t ffn = fc1->shape[0];
    const bool qkv_bias = get("layers.0.blocks.0.attn.qkv.bias") != nullptr;
    std::vector<SrcTensor> out;
    auto put = [&](const SrcTensor* t, const std::string& name) {
        SrcTensor v = *t;
        v.name = "dat." + name;
        out.push_back(std::move(v));
    };
    auto put_f32 = [&](const std::string& name, std::vector<int64_t> shape, std::vector<float> d) {
        SrcTensor v;
        v.name = "dat." + name;
        v.rad_dtype = RAD_F32;
        v.shape = std::move(shape);
        v.owned = std::move(d);
        v.bytes = (int64_t)v.owned.size() * 4;
        out.push_back(std::move(v));
    };
    /* conv (w [o, ...], b [o]) followed by BatchNorm `bn`: w s, (b - mean) s + beta. */
    auto fold = [&](const std::string& conv, const std::string& bn, const std::string& to) -> int {
        const SrcTensor *w = get(conv + ".weight"), *b = get(conv + ".bias");
        const SrcTensor *g = get(bn + ".weight"), *be = get(bn + ".bias");
        const SrcTensor *mu = get(bn + ".running_mean"), *var = get(bn + ".running_var");
        if (!w || !b || !g || !be || !mu || !var || w->shape.empty() || w->shape[0] <= 0 ||
            b->numel() != w->shape[0] || g->numel() != w->shape[0] || be->numel() != w->shape[0] ||
            mu->numel() != w->shape[0] || var->numel() != w->shape[0]) {
            RAD_ERR("%s: %s and its BatchNorm %s are incomplete", path_.c_str(), conv.c_str(),
                    bn.c_str());
            return RAD_E_FORMAT;
        }
        std::vector<float> W = f32(w), B = f32(b), G = f32(g), BE = f32(be), MU = f32(mu),
                           VAR = f32(var);
        const int64_t o = w->shape[0], per = w->numel() / o;
        for (int64_t i = 0; i < o; ++i) {
            const float sc = (float)((double)G[i] / std::sqrt((double)VAR[i] + 1e-5));
            for (int64_t j = 0; j < per; ++j) W[i * per + j] *= sc;
            B[i] = (B[i] - MU[i]) * sc + BE[i];
        }
        put_f32(to + ".weight", { o, per }, std::move(W));
        put_f32(to + ".bias", { o }, std::move(B));
        return RAD_OK;
    };
    /* DynamicPosBias (residual off) over rpe_biases: pos_proj, then three of LayerNorm, ReLU,
     * Linear; [T, heads / 2]. */
    auto pos_table = [&](const std::string& a, const std::string& to) -> int {
        const SrcTensor* bt = get(a + ".rpe_biases");
        const SrcTensor *pw = get(a + ".pos.pos_proj.weight"), *pb = get(a + ".pos.pos_proj.bias");
        if (!bt || !pw || !pb || bt->shape.size() != 2 || bt->shape[0] <= 0 || bt->shape[1] != 2 ||
            pw->shape.size() != 2 || pw->shape[0] <= 0 || pw->shape[1] != 2 ||
            pb->numel() != pw->shape[0]) {
            RAD_ERR("%s: %s has no position-bias MLP", path_.c_str(), a.c_str());
            return RAD_E_FORMAT;
        }
        const std::vector<float> B = f32(bt);
        const int64_t T = bt->shape[0];
        std::vector<double> x((size_t)(T * pw->shape[0]));
        int64_t d = pw->shape[0];
        {
            const std::vector<float> W = f32(pw), b = f32(pb);
            for (int64_t t = 0; t < T; ++t)
                for (int64_t o = 0; o < d; ++o)
                    x[t * d + o] = (double)W[o * 2] * B[t * 2] + (double)W[o * 2 + 1] * B[t * 2 + 1] +
                                   b[o];
        }
        for (int k = 1; k <= 3; ++k) {
            const std::string P = a + ".pos.pos" + std::to_string(k);
            const SrcTensor *lw = get(P + ".0.weight"), *lb = get(P + ".0.bias");
            const SrcTensor *fw = get(P + ".2.weight"), *fb = get(P + ".2.bias");
            if (!lw || !lb || !fw || !fb || fw->shape.size() != 2 || fw->shape[0] <= 0 ||
                fw->shape[1] != d || lw->numel() != d || lb->numel() != d ||
                fb->numel() != fw->shape[0]) {
                RAD_ERR("%s: %s is incomplete", path_.c_str(), P.c_str());
                return RAD_E_FORMAT;
            }
            const std::vector<float> LW = f32(lw), LB = f32(lb), FW = f32(fw), FB = f32(fb);
            const int64_t od = fw->shape[0];
            std::vector<double> y((size_t)(T * od));
            std::vector<double> h((size_t)d);
            for (int64_t t = 0; t < T; ++t) {
                double mean = 0.0, var = 0.0;
                for (int64_t i = 0; i < d; ++i) mean += x[t * d + i];
                mean /= (double)d;
                for (int64_t i = 0; i < d; ++i) var += (x[t * d + i] - mean) * (x[t * d + i] - mean);
                var /= (double)d;
                const double rs = 1.0 / std::sqrt(var + 1e-5);
                for (int64_t i = 0; i < d; ++i)
                    h[i] = std::max(0.0, (x[t * d + i] - mean) * rs * LW[i] + LB[i]);
                for (int64_t o = 0; o < od; ++o) {
                    double acc = FB[o];
                    for (int64_t i = 0; i < d; ++i) acc += (double)FW[o * d + i] * h[i];
                    y[t * od + o] = acc;
                }
            }
            x = std::move(y);
            d = od;
        }
        std::vector<float> tab(x.size());
        for (size_t i = 0; i < x.size(); ++i) tab[i] = (float)x[i];
        put_f32(to, { T, d }, std::move(tab));
        return RAD_OK;
    };
    static const float kMean[3] = { 0.4488f, 0.4371f, 0.4040f };
    for (const auto& [n, t] : src) {
        if (n.ends_with(".relative_position_index") || n.ends_with(".num_batches_tracked") ||
            n.find(".attn_mask_") != std::string::npos || n.ends_with(".rpe_biases") ||
            n.find(".attn.attns.") != std::string::npos || n.find(".attn.dwconv.") != std::string::npos ||
            n.find(".channel_interaction.") != std::string::npos ||
            n.find(".spatial_interaction.") != std::string::npos || n == "conv_first.bias" ||
            n == (direct ? "upsample.0.bias" : "conv_last.bias"))
            continue;
        put(t, n);
    }
    for (int64_t i = 0; i < layers; ++i)
        for (int64_t j = 0; j < depth[(size_t)i]; ++j) {
            const std::string B = "layers." + std::to_string(i) + ".blocks." + std::to_string(j) + ".attn";
            RAD_TRY(fold(B + ".dwconv.0", B + ".dwconv.1", B + ".dwconv"));
            RAD_TRY(fold(B + ".channel_interaction.1", B + ".channel_interaction.2", B + ".ci1"));
            RAD_TRY(fold(B + ".spatial_interaction.0", B + ".spatial_interaction.1", B + ".si1"));
            for (const auto& [from, to] : { std::pair<std::string, std::string>{ ".channel_interaction.4", ".ci2" },
                                            { ".spatial_interaction.3", ".si2" } }) {
                const SrcTensor *w = get(B + from + ".weight"), *b = get(B + from + ".bias");
                if (!w || !b) {
                    RAD_ERR("%s: %s%s is missing", path_.c_str(), B.c_str(), from.c_str());
                    return RAD_E_FORMAT;
                }
                put(w, B + to + ".weight");
                put(b, B + to + ".bias");
            }
            if (j % 2 == 0) {
                RAD_TRY(pos_table(B + ".attns.0", B + ".rpb0"));
                RAD_TRY(pos_table(B + ".attns.1", B + ".rpb1"));
            }
        }
    {
        /* conv_first(x - mean) = conv_first(x) - sum w mean. */
        const SrcTensor *b = get("conv_first.bias");
        std::vector<float> W = f32(first), Bv = f32(b);
        if ((int64_t)Bv.size() != embed) {
            RAD_ERR("%s: conv_first has no bias", path_.c_str());
            return RAD_E_FORMAT;
        }
        const int64_t kk = first->shape[2] * first->shape[3];
        for (int64_t o = 0; o < embed; ++o)
            for (int64_t c = 0; c < 3; ++c)
                for (int64_t t = 0; t < kk; ++t) Bv[o] -= W[(o * 3 + c) * kk + t] * kMean[c];
        put_f32("conv_first.bias", { embed }, std::move(Bv));
        /* ... and the mean added back at the end: on each output channel's bias, or for the
         * one-step upsampler on its s^2 sub-pixels' (pixel_shuffle's channel c s^2 + i s + j). */
        const std::string ln = direct ? "upsample.0.bias" : "conv_last.bias";
        const SrcTensor* lb = get(ln);
        std::vector<float> L = f32(lb);
        const int64_t per = direct ? scale * scale : 1;
        if ((int64_t)L.size() != 3 * per) {
            RAD_ERR("%s: %s is not 3 x %lld wide", path_.c_str(), ln.c_str(), (long long)per);
            return RAD_E_FORMAT;
        }
        for (int64_t c = 0; c < 3; ++c)
            for (int64_t t = 0; t < per; ++t) L[c * per + t] += kMean[c];
        put_f32(ln, { 3 * per }, std::move(L));
    }
    tensors_.clear();
    index_.clear();
    std::sort(out.begin(), out.end(), [](const SrcTensor& a, const SrcTensor& b) { return a.name < b.name; });
    for (SrcTensor& v : out) {
        index_.emplace(v.name, tensors_.size());
        tensors_.push_back(std::move(v));
    }
    /* Owned payloads are placed: point at them. */
    for (SrcTensor& v : tensors_)
        if (!v.owned.empty()) v.data = v.owned.data();

    meta_.arch = "dat";
    meta_.set("radiance.text", "none");
    const size_t slash = path_.find_last_of('/');
    meta_.name = slash == std::string::npos ? path_ : path_.substr(slash + 1);
    meta_.kv("dat.scale", std::to_string(scale));
    meta_.kv("dat.embed", std::to_string(embed));
    meta_.kv("dat.layers", std::to_string(layers));
    for (int64_t i = 0; i < layers; ++i)
        meta_.kv("dat.depth." + std::to_string(i), std::to_string(depth[(size_t)i]));
    meta_.kv("dat.heads", std::to_string(heads[0]));
    meta_.kv("dat.split_h", std::to_string(split_h));
    meta_.kv("dat.split_w", std::to_string(split_w));
    meta_.kv("dat.ffn", std::to_string(ffn));
    meta_.kv("dat.feat", std::to_string(feat));
    meta_.kv("dat.resi", one_conv ? "1conv" : "3conv");
    meta_.kv("dat.upsampler", direct ? "pixelshuffledirect" : "pixelshuffle");
    meta_.kv("dat.qkv_bias", qkv_bias ? "1" : "0");
    int64_t blocks = 0;
    for (int64_t d : depth) blocks += d;
    {
        RadModelMeta& m = meta_.m;
        m.n_layers = blocks;
        m.n_embd = embed;
        m.n_head = m.n_head_kv = heads[0];
        m.head_dim = embed / heads[0];
        m.n_ff = ffn;
        m.n_vocab = 1;
        m.n_ctx_train = 256 * 256;
        m.rms_eps = 1e-5f;
        m.rope_theta = 10000.0f;
        m.rope_scale = 1.0f;
    }
    meta_.finish();
    RAD_INFO("%s: DAT x%lld, %lld groups (%lld blocks) of %lld features, %lld heads, %lldx%lld "
             "windows, FFN %lld, %s, %s", path_.c_str(), (long long)scale, (long long)layers,
             (long long)blocks, (long long)embed, (long long)heads[0], (long long)split_h,
             (long long)split_w, (long long)ffn, one_conv ? "1conv" : "3conv",
             direct ? "one-step upsampler" : "pixel-shuffle upsampler");
    return RAD_OK;
}

/* U^2-Net (xuebinqin/U-2-Net's u2net.pth, u2netp.pth and their retrainings) or IS-Net
 * (xuebinqin/DIS's isnet.pth, isnet-general-use.pth: the same stages behind a stride-2 conv_in,
 * the mask read from side1 alone) as one torch.save or safetensors file, the module names kept
 * under u2net. Every REBNCONV's BatchNorm is folded into its convolution here, in f32
 * (u2net.<stage>.<rebnconv>.weight [out, in * 9] and .bias); side1..6, outconv and conv_in are kept
 * as they are, flattened the same way (IS-Net's side2..6 are training-only and dropped). A
 * `module.` prefix (a DataParallel save) is dropped. The stages' middle and output channels go to
 * u2net.<stage>.mid / .out, an IS-Net's conv_in width to u2net.conv_in (0 for U^2-Net), and
 * u2net.side, the side the picture is resized to, is the side the model was trained at: 320 for
 * U^2-Net, 1024 for IS-Net (--set u2net.side=N to change it). */
static bool u2net_names(const std::vector<std::string>& names) {
    bool a = false, b = false;
    for (std::string n : names) {
        if (n.starts_with("module.")) n = n.substr(7);
        a = a || n == "stage1.rebnconvin.conv_s1.weight";
        b = b || n == "outconv.weight" || n == "conv_in.weight";
    }
    return a && b;
}

int Checkpoint::open_u2net(bool torch) {
    RAD_TRY(load_single_file(torch));
    std::unordered_map<std::string, const SrcTensor*> src;
    for (const SrcTensor& t : tensors_)
        src[t.name.starts_with("module.") ? t.name.substr(7) : t.name] = &t;
    auto get = [&](const std::string& n) -> const SrcTensor* {
        auto it = src.find(n);
        return it == src.end() ? nullptr : it->second;
    };
    auto f32 = [](const SrcTensor* t) {
        std::vector<float> v((size_t)t->numel());
        for (size_t i = 0; i < v.size(); ++i)
            v[i] = rad_load_f32((const uint8_t*)t->data, t->rad_dtype, (int64_t)i);
        return v;
    };
    std::vector<SrcTensor> out;
    auto put = [&](const std::string& name, std::vector<int64_t> shape, std::vector<float> d) {
        SrcTensor v;
        v.name = "u2net." + name;
        v.rad_dtype = RAD_F32;
        v.shape = std::move(shape);
        v.owned = std::move(d);
        v.bytes = (int64_t)v.owned.size() * 4;
        out.push_back(std::move(v));
    };
    /* A convolution (and its BatchNorm when `bn`): weight [o, ...] flattened to [o, per]. */
    auto conv = [&](const std::string& c, const std::string& to, const char* bn) -> int {
        const SrcTensor *w = get(c + ".weight"), *b = get(c + ".bias");
        if (!w || !b || w->shape.size() != 4 || w->shape[0] <= 0 || b->numel() != w->shape[0]) {
            RAD_ERR("%s: %s is missing or not a biased 2-D convolution", path_.c_str(), c.c_str());
            return RAD_E_FORMAT;
        }
        std::vector<float> W = f32(w), B = f32(b);
        const int64_t o = w->shape[0], per = w->numel() / o;
        if (bn) {
            const std::string n = std::string(bn);
            const SrcTensor *g = get(n + ".weight"), *be = get(n + ".bias");
            const SrcTensor *mu = get(n + ".running_mean"), *var = get(n + ".running_var");
            if (!g || !be || !mu || !var || g->numel() != o || be->numel() != o ||
                mu->numel() != o || var->numel() != o) {
                RAD_ERR("%s: %s's BatchNorm is incomplete", path_.c_str(), c.c_str());
                return RAD_E_FORMAT;
            }
            const std::vector<float> G = f32(g), BE = f32(be), MU = f32(mu), VAR = f32(var);
            for (int64_t i = 0; i < o; ++i) {
                const float sc = (float)((double)G[i] / std::sqrt((double)VAR[i] + 1e-5));
                for (int64_t j = 0; j < per; ++j) W[i * per + j] *= sc;
                B[i] = (B[i] - MU[i]) * sc + BE[i];
            }
        }
        put(to + ".weight", { o, per }, std::move(W));
        put(to + ".bias", { o }, std::move(B));
        return RAD_OK;
    };
    struct Stage { const char* name; int depth; };
    static const Stage kStages[] = { { "stage1", 7 }, { "stage2", 6 }, { "stage3", 5 },
                                     { "stage4", 4 }, { "stage5", 4 }, { "stage6", 4 },
                                     { "stage5d", 4 }, { "stage4d", 4 }, { "stage3d", 5 },
                                     { "stage2d", 6 }, { "stage1d", 7 } };
    std::vector<std::pair<std::string, std::string>> kv;
    for (const Stage& st : kStages) {
        const std::string s = st.name;
        std::vector<std::string> mods = { "rebnconvin" };
        for (int k = 1; k <= st.depth; ++k) mods.push_back("rebnconv" + std::to_string(k));
        for (int k = st.depth - 1; k >= 1; --k)
            mods.push_back("rebnconv" + std::to_string(k) + "d");
        for (const std::string& md : mods) {
            const std::string c = s + "." + md;
            RAD_TRY(conv(c + ".conv_s1", c, (c + ".bn_s1").c_str()));
        }
        kv.emplace_back("u2net." + s + ".mid",
                        std::to_string(get(s + ".rebnconv1.conv_s1.weight")->shape[0]));
        kv.emplace_back("u2net." + s + ".out",
                        std::to_string(get(s + ".rebnconvin.conv_s1.weight")->shape[0]));
    }
    const bool isnet = get("conv_in.weight") != nullptr;
    for (int i = 1; i <= (isnet ? 1 : 6); ++i) {
        const std::string side = "side" + std::to_string(i);
        RAD_TRY(conv(side, side, nullptr));
    }
    RAD_TRY(isnet ? conv("conv_in", "conv_in", nullptr) : conv("outconv", "outconv", nullptr));
    /* Read before tensors_ is rebuilt below (src and its pointers die with it). */
    const SrcTensor* first = get(isnet ? "conv_in.weight" : "stage1.rebnconvin.conv_s1.weight");
    const int64_t in_ch = first->shape[1];
    const int64_t out1 = get("stage1.rebnconvin.conv_s1.weight")->shape[0];
    const int64_t mid1 = get("stage1.rebnconv1.conv_s1.weight")->shape[0];
    const SrcTensor* oc = get(isnet ? "side1.weight" : "outconv.weight");
    const bool one_out = oc->shape[0] == 1 && (isnet || oc->shape[1] == 6);
    const bool conv_in_ok = !isnet || (first->shape[2] == 3 && first->shape[3] == 3 &&
                                       first->shape[0] ==
                                           get("stage1.rebnconvin.conv_s1.weight")->shape[1]);
    if (in_ch != 3 || !one_out || !conv_in_ok) {
        RAD_ERR("%s: a U^2-Net of %lld input channels and %lld outputs; served are RGB in and one "
                "mask out", path_.c_str(), (long long)in_ch, (long long)oc->shape[0]);
        return RAD_E_UNSUPPORTED;
    }
    tensors_.clear();
    index_.clear();
    for (SrcTensor& v : out) {
        index_.emplace(v.name, tensors_.size());
        tensors_.push_back(std::move(v));
    }
    for (SrcTensor& v : tensors_) v.data = v.owned.data();

    meta_.arch = "u2net";
    meta_.set("radiance.text", "none");
    const size_t slash = path_.find_last_of('/');
    meta_.name = slash == std::string::npos ? path_ : path_.substr(slash + 1);
    meta_.kv("u2net.in", "3");
    meta_.kv("u2net.conv_in", isnet ? std::to_string(first->shape[0]) : "0");
    meta_.kv("u2net.side", isnet ? "1024" : "320");
    for (const auto& [k, v] : kv) meta_.kv(k, v);
    {
        RadModelMeta& m = meta_.m;
        m.n_layers = (int64_t)tensors_.size() / 2;
        m.n_embd = out1;
        m.head_dim = m.n_embd;
        m.n_head = m.n_head_kv = 1;
        m.n_ff = mid1;
        m.n_vocab = 1;
        m.n_ctx_train = 320 * 320;
        m.rms_eps = 1e-5f;
        m.rope_theta = 10000.0f;
        m.rope_scale = 1.0f;
    }
    meta_.finish();
    RAD_INFO("%s: U^2-Net, %lld convolutions, stage1 %lld middle and %lld output channels",
             path_.c_str(), (long long)tensors_.size() / 2, (long long)mid1, (long long)out1);
    return RAD_OK;
}

/* BEN2 Base (PramaLLC/BEN2's model.safetensors), the module names kept under ben2. but for what the
 * plugin reads in another form:
 *
 *   ....attn.rpb                  Swin's relative_position_bias_table
 *   ....patch_embed.proj.weight   the 4 x 4 patch convolution flattened, [embed, 48]
 *   ....downsample.*              patch merging's norm and reduction in pixel_unshuffle's channel
 *                                 order, the reduction with a zero bias
 *   ....attention.N.{q,k,v}.*     MultiheadAttention's in_proj, split
 *   in.weight, in.bias            ones and zeros, InstanceNorm's absent gain and bias
 *   pos.<side>.{q,k}              multifieldcrossatt's sine positions over the whole view and over
 *                                 its three pools, one row each, for either side served
 *
 * The sideout heads (training-only) and the relative position indices are dropped. ben2.side, the
 * side the picture is resized to, is the 1024 the model was trained at (--set ben2.side=512). */
static bool ben2_names(const std::vector<std::string>& names) {
    bool a = false, b = false;
    for (const std::string& n : names) {
        a = a || n == "multifieldcrossatt.attention.0.in_proj_weight";
        b = b || n == "insmask_head.0.weight";
    }
    return a && b;
}

int Checkpoint::open_ben2() {
    RAD_TRY(load_single_file(false));
    std::unordered_map<std::string, const SrcTensor*> src;
    for (const SrcTensor& t : tensors_) src[t.name] = &t;
    auto get = [&](const std::string& n, size_t rank) -> const SrcTensor* {
        const auto it = src.find(n);
        if (it != src.end() && it->second->shape.size() == rank && it->second->numel() > 0)
            return it->second;
        RAD_ERR("%s: %s is missing or not of rank %zu", path_.c_str(), n.c_str(), rank);
        return nullptr;
    };
    const SrcTensor* patch = get("backbone.patch_embed.proj.weight", 4);
    const SrcTensor* head = get("insmask_head.0.weight", 4);
    if (!patch || !head) return RAD_E_FORMAT;
    const int64_t embed = patch->shape[0], head_ch = head->shape[0], dim = head->shape[1];
    int64_t depth[4] = {}, heads[4] = {}, table = 0;
    for (int i = 0; i < 4; ++i) {
        const std::string L = "backbone.layers." + std::to_string(i) + ".blocks.";
        while (src.count(L + std::to_string(depth[i]) + ".norm1.weight")) ++depth[i];
        const SrcTensor* t = get(L + "0.attn.relative_position_bias_table", 2);
        if (!t) return RAD_E_FORMAT;
        heads[i] = t->shape[1];
        table = t->shape[0];
    }
    int64_t window = 1;
    while ((2 * window - 1) * (2 * window - 1) < table) ++window;
    if (patch->shape[1] != 3 || patch->shape[2] != 4 || patch->shape[3] != 4 || dim % 4 ||
        (2 * window - 1) * (2 * window - 1) != table) {
        RAD_ERR("%s: not a BEN2 over 4 x 4 RGB patches and square windows", path_.c_str());
        return RAD_E_UNSUPPORTED;
    }

    std::vector<SrcTensor> out;
    auto put = [&](const std::string& name, std::vector<int64_t> shape, std::vector<float> d) {
        SrcTensor v;
        v.name = "ben2." + name;
        v.rad_dtype = RAD_F32;
        v.shape = std::move(shape);
        v.owned = std::move(d);
        v.bytes = (int64_t)v.owned.size() * 4;
        out.push_back(std::move(v));
    };
    for (const SrcTensor& t : tensors_) {
        const std::string& n = t.name;
        if (n.starts_with("sideout") || n.ends_with(".relative_position_index")) continue;
        const size_t down = n.find(".downsample."), in = n.find(".in_proj_");
        if (down == std::string::npos && in == std::string::npos) {
            SrcTensor v = t;
            const std::string rpb = "relative_position_bias_table";
            v.name = "ben2." + (n.ends_with(rpb) ? n.substr(0, n.size() - rpb.size()) + "rpb" : n);
            if (&t == patch) v.shape = { embed, 48 };
            out.push_back(std::move(v));
            continue;
        }
        std::vector<float> d((size_t)t.numel());
        for (size_t i = 0; i < d.size(); ++i)
            d[i] = rad_load_f32((const uint8_t*)t.data, t.rad_dtype, (int64_t)i);
        if (in != std::string::npos) {
            /* [3 dim, dim] and [3 dim], q then k then v. */
            const std::string kind = n.substr(in + 9);
            const size_t third = d.size() / 3;
            std::vector<int64_t> shape = t.shape;
            if (shape[0] != 3 * dim) {
                RAD_ERR("%s: %s is not three projections of %lld", path_.c_str(), n.c_str(),
                        (long long)dim);
                return RAD_E_FORMAT;
            }
            shape[0] = dim;
            for (size_t p = 0; p < 3; ++p)
                put(n.substr(0, in + 1) + "qkv"[p] + "." + kind, shape,
                    std::vector<float>(d.begin() + (ptrdiff_t)(p * third),
                                       d.begin() + (ptrdiff_t)((p + 1) * third)));
            continue;
        }
        /* Swin concatenates the 2 x 2 patches (0, 0), (1, 0), (0, 1), (1, 1) (row, column), a whole
         * patch's channels each; pixel_unshuffle runs c, then row, then column. */
        const int64_t K = t.shape.back(), c4 = K / 4, rows = t.numel() / K;
        std::vector<float> o(d.size());
        for (int64_t r = 0; r < rows; ++r)
            for (int64_t c = 0; c < c4; ++c)
                for (int64_t i = 0; i < 2; ++i)
                    for (int64_t j = 0; j < 2; ++j)
                        o[(size_t)(r * K + (c * 2 + i) * 2 + j)] =
                            d[(size_t)(r * K + (j * 2 + i) * c4 + c)];
        put(n, t.shape, std::move(o));
        if (n.ends_with(".reduction.weight"))
            put(n.substr(0, n.size() - 6) + "bias", { rows }, std::vector<float>((size_t)rows, 0.0f));
    }
    put("in.weight", { dim }, std::vector<float>((size_t)dim, 1.0f));
    put("in.bias", { dim }, std::vector<float>((size_t)dim, 0.0f));
    /* PositionEmbeddingSine(dim / 2, normalize=True) over h x h, appended a row a position: the
     * row's (sin, cos) pairs, then the column's. */
    auto sine = [&](int64_t h, std::vector<float>* to) {
        const int64_t half = dim / 2;
        for (int64_t y = 0; y < h; ++y)
            for (int64_t x = 0; x < h; ++x)
                for (const int64_t at : { y, x })
                    for (int64_t i = 0; i < half; ++i) {
                        const double a = ((double)at + 0.5) / ((double)h + 1e-6) * 2.0 *
                                         3.14159265358979323846 /
                                         std::pow(10000.0, 2.0 * (double)(i / 2) / (double)half);
                        to->push_back((float)(i % 2 ? std::cos(a) : std::sin(a)));
                    }
    };
    for (const int64_t side : { 512, 1024 }) {
        const std::string name = "pos." + std::to_string(side);
        const int64_t h = side / 64;
        std::vector<float> q, k;
        sine(h, &q);
        for (const int64_t p : { h, h / 4, h / 8 }) sine(p, &k);
        const int64_t nq = (int64_t)q.size(), nk = (int64_t)k.size();
        put(name + ".q", { 1, nq }, std::move(q));
        put(name + ".k", { 1, nk }, std::move(k));
    }
    tensors_.clear();
    index_.clear();
    for (SrcTensor& v : out) {
        index_.emplace(v.name, tensors_.size());
        tensors_.push_back(std::move(v));
    }
    /* Owned payloads are placed: point at them. */
    for (SrcTensor& v : tensors_)
        if (!v.owned.empty()) v.data = v.owned.data();

    meta_.arch = "ben2";
    meta_.set("radiance.text", "none");
    const size_t slash = path_.find_last_of('/');
    meta_.name = slash == std::string::npos ? path_ : path_.substr(slash + 1);
    meta_.kv("ben2.side", "1024");
    meta_.kv("ben2.embed", std::to_string(embed));
    meta_.kv("ben2.window", std::to_string(window));
    meta_.kv("ben2.dim", std::to_string(dim));
    meta_.kv("ben2.head", std::to_string(head_ch));
    int64_t blocks = 0;
    for (int i = 0; i < 4; ++i) {
        meta_.kv("ben2.depth." + std::to_string(i), std::to_string(depth[i]));
        meta_.kv("ben2.heads." + std::to_string(i), std::to_string(heads[i]));
        blocks += depth[i];
    }
    {
        RadModelMeta& m = meta_.m;
        m.n_layers = blocks;
        m.n_embd = embed;
        m.n_head = m.n_head_kv = heads[0];
        m.head_dim = embed / heads[0];
        m.n_ff = 4 * embed;
        m.n_vocab = 1;
        m.n_ctx_train = 1024 * 1024;
        m.rms_eps = 1e-5f;
        m.rope_theta = 10000.0f;
        m.rope_scale = 1.0f;
    }
    meta_.finish();
    RAD_INFO("%s: BEN2, %lld Swin blocks from %lld channels at %lldx%lld windows, a decoder of "
             "%lld", path_.c_str(), (long long)blocks, (long long)embed, (long long)window,
             (long long)window, (long long)dim);
    return RAD_OK;
}

/* SeedVR2 (ByteDance-Seed's one-step restorer) as ComfyUI-SeedVR2 ships its DiT: one safetensors of
 * E4M3 values without scales (seedvr2_ema_3b_fp8_e4m3fn.safetensors, seedvr2_ema_7b_fp8_e4m3fn) or
 * of F16 (seedvr2_ema_7b_fp16), the VAE (ema_vae_fp16.safetensors) and the fixed positive prompt (pos_emb.pt) added beside it with
 * --add. The runner's constants become weights here, so the plugin issues no gather or schedule to
 * undo them:
 *
 *   blocks.N.ada.S.{attn,mlp}_{shift,scale,gate} and 3B's vid_out_ada.out_{shift,scale}: plus the
 *       timestep embedding at the one step served, t = 1000 (emb_in over [sin | cos] of the
 *       sinusoid), as AdaSingle adds them, each step rounded to bf16 as the runner's bf16 model
 *       computes it; f32 holding bf16 values.
 *   rope.table: [128, 2 F + 2] f32, (cos, sin) of each of the F frequencies at positions 0..127
 *       (the runner's spatial cap), the angle rounded to bf16 as rotary-embedding-torch forms it
 *       at the model's dtype, pairs interleaved as wan_rope reads them, then (1, 0): the pair a
 *       head's unrotated tail reads. Every block holds the same frequencies, so one table serves
 *       them.
 *       7B rotates by a row's place along its window instead: linspace(-1, 1, L)[i] on an axis of
 *       L rows, times pi linspace(1, 128, F). Row L (L - 1) / 2 + i holds it for L up to 128, and
 *       a last row of (1, 0) pairs is the text's, which 7B leaves unrotated; [8257, 128 - 4 F].
 *       The angles reach 402, where the release's rounded frequencies and a bf16 angle are off by
 *       up to a radian, so they are computed here from the definition.
 *   vid_in.proj.weight: the patch's (dy, dx, c) columns moved to s2d3d's (c, dy, dx), and the
 *       last channel, the restoration condition's mask (always 1), folded into vid_in.proj.bias:
 *       K = 4 (2 C + 1) becomes 4 2 C.
 *   vid_out.proj.weight and bias: rows moved from (dy, dx, c) to d2s3d's (c, dy, dx) and negated,
 *       so the plugin adds the head's output to x_t (x0 = x_t - v).
 *
 * Each is an f32 tensor the recipe stores (data/recipes/seedvr2-*.recipe). 7B is a different network
 * from 3B, told by its head, which has no vid_out_norm or vid_out_ada: seedvr2.dit_7b is set to 1.
 */
static bool seedvr2_names(const std::vector<std::string>& names) {
    bool a = false, b = false, c = false;
    for (const std::string& n : names) {
        a = a || n == "vid_in.proj.weight";
        b = b || n == "emb_in.proj_out.weight";
        c = c || n == "blocks.0.attn.rope.rope.freqs";
    }
    return a && b && c;
}

int Checkpoint::open_seedvr2() {
    RAD_TRY(load_single_file(false));
    auto find_t = [&](const std::string& n) -> SrcTensor* {
        auto it = index_.find(n);
        return it == index_.end() ? nullptr : &tensors_[it->second];
    };
    auto f32 = [](const SrcTensor* t) {
        std::vector<float> v((size_t)t->numel());
        for (size_t i = 0; i < v.size(); ++i)
            v[i] = rad_load_f32((const uint8_t*)t->data, t->rad_dtype, (int64_t)i);
        return v;
    };
    auto bf = [](double v) { return (double)rad_bf16_to_f32(rad_f32_to_bf16((float)v)); };
    SrcTensor* w_in  = find_t("vid_in.proj.weight");
    SrcTensor* b_in  = find_t("vid_in.proj.bias");
    SrcTensor* w_out = find_t("vid_out.proj.weight");
    SrcTensor* b_out = find_t("vid_out.proj.bias");
    SrcTensor* t_in  = find_t("emb_in.proj_in.weight");
    SrcTensor* freqs = find_t("blocks.0.attn.rope.rope.freqs");
    const SrcTensor* txt_in = find_t("txt_in.weight");
    int64_t blocks = 0;
    while (find_t("blocks." + std::to_string(blocks) + ".attn.rope.rope.freqs")) ++blocks;
    const bool have = w_in && b_in && w_out && b_out && t_in && freqs && txt_in &&
                      find_t("emb_in.proj_hid.weight") && find_t("emb_in.proj_out.weight");
    const bool dit_7b = !find_t("vid_out_ada.out_shift") && !find_t("vid_out_ada.out_scale");
    if (!have || w_in->shape.size() != 2 || w_out->shape.size() != 2 ||
        t_in->shape.size() != 2 || txt_in->shape.size() != 2) {
        RAD_ERR("%s: not the SeedVR2 DiT served here (vid_in, txt_in, vid_out, emb_in and the "
                "blocks' rotary frequencies)", path_.c_str());
        return RAD_E_UNSUPPORTED;
    }
    const int64_t D = w_in->shape[0], P = w_in->shape[1] / 4, C = P / 2, td = t_in->shape[1];
    const int64_t F = freqs->numel();
    if (w_in->shape[1] != 4 * P || P != 2 * C + 1 || b_in->numel() != D ||
        w_out->shape[0] != 4 * C || w_out->shape[1] != D || b_out->numel() != 4 * C ||
        t_in->shape[0] != D || txt_in->shape[0] != D || td % 2 || D % 128) {
        RAD_ERR("%s: SeedVR2's tensors do not agree on their widths (hidden %lld, patch input "
                "%lld, output %lld)", path_.c_str(), (long long)D, (long long)w_in->shape[1],
                (long long)w_out->shape[0]);
        return RAD_E_FORMAT;
    }
    for (int64_t i = 1; i < blocks; ++i) {
        const SrcTensor* f = find_t("blocks." + std::to_string(i) + ".attn.rope.rope.freqs");
        if (f->rad_dtype != freqs->rad_dtype || f->bytes != freqs->bytes ||
            std::memcmp(f->data, freqs->data, (size_t)f->bytes) != 0) {
            RAD_ERR("%s: block %lld's rotary frequencies differ from block 0's; one table serves "
                    "every block", path_.c_str(), (long long)i);
            return RAD_E_UNSUPPORTED;
        }
    }

    /* The timestep embedding at t = 1000: [sin | cos] of exp(-ln(10^4) i / half), then
     * proj_in, silu, proj_hid, silu and proj_out, laid out (channel, layer, mode). */
    std::vector<double> x((size_t)td);
    for (int64_t i = 0; i < td / 2; ++i) {
        const float a = 1000.0f * std::exp(-(float)std::log(10000.0) * (float)i / (float)(td / 2));
        x[(size_t)i] = bf(std::sin(a));
        x[(size_t)(i + td / 2)] = bf(std::cos(a));
    }
    auto linear = [&](const char* name, const std::vector<double>& in, bool silu) {
        const SrcTensor* w = find_t(std::string(name) + ".weight");
        const SrcTensor* b = find_t(std::string(name) + ".bias");
        std::vector<double> out;
        const int64_t K = (int64_t)in.size(), N = w ? w->shape[0] : 0;
        if (!w || !b || w->shape.size() != 2 || w->shape[1] != K || b->numel() != N) return out;
        out.resize((size_t)N);
        const std::vector<float> W = f32(w), B = f32(b);
        for (int64_t o = 0; o < N; ++o) {
            double acc = B[(size_t)o];
            for (int64_t k = 0; k < K; ++k) acc += (double)W[(size_t)(o * K + k)] * in[(size_t)k];
            const double y = bf(acc);
            out[(size_t)o] = silu ? bf(y / (1.0 + std::exp(-y))) : y;
        }
        return out;
    };
    const std::vector<double> emb =
        linear("emb_in.proj_out",
               linear("emb_in.proj_hid", linear("emb_in.proj_in", x, true), true), false);
    if ((int64_t)emb.size() != 6 * D) {
        RAD_ERR("%s: SeedVR2's emb_in does not map a %lld-wide sinusoid to six %lld-wide "
                "modulations", path_.c_str(), (long long)td, (long long)D);
        return RAD_E_FORMAT;
    }

    int64_t mm_layers = 0;   // the leading blocks with separate visual and text weights
    while (mm_layers < blocks && find_t("blocks." + std::to_string(mm_layers) + ".ada.vid.attn_shift"))
        ++mm_layers;
    const int64_t text_width = txt_in->shape[1];

    std::vector<SrcTensor> add;
    auto owned = [&](const std::string& name, std::vector<int64_t> shape, std::vector<float> d) {
        SrcTensor v;
        v.name = name;
        v.rad_dtype = RAD_F32;
        v.shape = std::move(shape);
        v.owned = std::move(d);
        v.bytes = (int64_t)v.owned.size() * 4;
        add.push_back(std::move(v));
    };
    /* A modulation: the parameter plus the embedding's (layer, mode) column. */
    auto modulate = [&](const std::string& name, int layer, int mode) {
        const SrcTensor* t = find_t(name);
        if (!t || t->numel() != D) return false;
        const std::vector<float> p = f32(t);
        std::vector<float> v((size_t)D);
        for (int64_t c = 0; c < D; ++c)
            v[(size_t)c] = (float)bf((double)p[(size_t)c] + emb[(size_t)(c * 6 + layer * 3 + mode)]);
        owned(name, { D }, std::move(v));
        return true;
    };
    static const char* const kLayers[] = { "attn", "mlp" };
    static const char* const kModes[] = { "shift", "scale", "gate" };
    for (int64_t i = 0; i < blocks; ++i) {
        const std::string pre = "blocks." + std::to_string(i) + ".ada.";
        const bool split = find_t(pre + "vid.attn_shift") != nullptr;
        for (const char* s : split ? std::vector<const char*>{ "vid", "txt" }
                                   : std::vector<const char*>{ "all" })
            for (int l = 0; l < 2; ++l)
                for (int m = 0; m < 3; ++m) {
                    const std::string n = pre + s + "." + kLayers[l] + "_" + kModes[m];
                    if (!modulate(n, l, m)) {
                        RAD_ERR("%s: '%s' is missing or not %lld wide", path_.c_str(), n.c_str(),
                                (long long)D);
                        return RAD_E_FORMAT;
                    }
                }
    }
    if (!dit_7b && (!modulate("vid_out_ada.out_shift", 0, 0) ||
                    !modulate("vid_out_ada.out_scale", 0, 1))) {
        RAD_ERR("%s: vid_out_ada is not %lld wide", path_.c_str(), (long long)D);
        return RAD_E_FORMAT;
    }
    if (dit_7b) {
        if (F < 2 || F > 21) {
            RAD_ERR("%s: vid_in.pos_emb.freqs has %lld entries (expected 2..21 for 7B)",
                    path_.c_str(), (long long)F);
            return RAD_E_FORMAT;
        }
        const int64_t W = 128 - 4 * F, rows = 128 * 129 / 2 + 1;
        std::vector<float> table((size_t)(rows * W));
        for (int64_t r = 0; r < rows; ++r)
            for (int64_t j = 0; j < W; j += 2) table[(size_t)(r * W + j)] = 1.0f;
        for (int64_t L = 1; L <= 128; ++L)
            for (int64_t i = 0; i < L; ++i)
                for (int64_t j = 0; j < F; ++j) {
                    const double at = L == 1 ? -1.0 : -1.0 + 2.0 * (double)i / (double)(L - 1);
                    const double a = at * M_PI * (1.0 + 127.0 * (double)j / (double)(F - 1));
                    const int64_t k = (L * (L - 1) / 2 + i) * W + 2 * j;
                    table[(size_t)k] = (float)std::cos(a);
                    table[(size_t)(k + 1)] = (float)std::sin(a);
                }
        owned("rope.table", { rows, W }, std::move(table));
    } else {
        const std::vector<float> f = f32(freqs);
        const int64_t W = 2 * F + 2;
        std::vector<float> table((size_t)(128 * W));
        for (int64_t p = 0; p < 128; ++p) {
            for (int64_t j = 0; j < F; ++j) {
                const double a = bf(bf((double)p) * f[(size_t)j]);
                table[(size_t)(p * W + 2 * j)] = (float)std::cos(a);
                table[(size_t)(p * W + 2 * j + 1)] = (float)std::sin(a);
            }
            table[(size_t)(p * W + 2 * F)] = 1.0f;
        }
        owned("rope.table", { 128, W }, std::move(table));
    }
    {
        /* The mask's four columns, summed into the bias; column p P + c moved to c 4 + p. */
        const std::vector<float> B = f32(b_in), W = f32(w_in);
        std::vector<float> bias((size_t)D);
        for (int64_t o = 0; o < D; ++o) {
            double acc = B[(size_t)o];
            for (int64_t p = 0; p < 4; ++p) acc += W[(size_t)(o * 4 * P + p * P + 2 * C)];
            bias[(size_t)o] = (float)acc;
        }
        std::vector<float> w((size_t)(D * 8 * C));
        for (int64_t o = 0; o < D; ++o)
            for (int64_t c = 0; c < 2 * C; ++c)
                for (int64_t p = 0; p < 4; ++p)
                    w[(size_t)(o * 8 * C + c * 4 + p)] = W[(size_t)(o * 4 * P + p * P + c)];
        owned("vid_in.proj.weight", { D, 8 * C }, std::move(w));
        owned("vid_in.proj.bias", { D }, std::move(bias));
    }
    {
        /* Row p C + c moved to c 4 + p, negated. */
        const std::vector<float> W = f32(w_out), B = f32(b_out);
        std::vector<float> w((size_t)(4 * C * D)), b((size_t)(4 * C));
        for (int64_t c = 0; c < C; ++c)
            for (int64_t p = 0; p < 4; ++p) {
                b[(size_t)(c * 4 + p)] = -B[(size_t)(p * C + c)];
                for (int64_t k = 0; k < D; ++k)
                    w[(size_t)((c * 4 + p) * D + k)] = -W[(size_t)((p * C + c) * D + k)];
            }
        owned("vid_out.proj.weight", { 4 * C, D }, std::move(w));
        owned("vid_out.proj.bias", { 4 * C }, std::move(b));
    }
    for (SrcTensor& v : add) {
        auto it = index_.find(v.name);
        if (it != index_.end()) {
            tensors_[it->second] = std::move(v);
        } else {
            index_.emplace(v.name, tensors_.size());
            tensors_.push_back(std::move(v));
        }
    }
    for (SrcTensor& v : tensors_)
        if (!v.owned.empty()) v.data = v.owned.data();

    meta_.arch = "seedvr2";
    meta_.set("radiance.text", "none");
    meta_.set("seedvr2.mm_layers", std::to_string(mm_layers));
    meta_.set("seedvr2.text_width", std::to_string(text_width));
    if (dit_7b) meta_.set("seedvr2.dit_7b", "1");
    const size_t slash = path_.find_last_of('/');
    meta_.name = slash == std::string::npos ? path_ : path_.substr(slash + 1);
    {
        const SrcTensor* ff = find_t("blocks.0.mlp.vid.proj_in.weight");
        RadModelMeta& m = meta_.m;
        m.n_layers = blocks;
        m.n_embd = D;
        m.head_dim = 128;
        m.n_head = m.n_head_kv = D / 128;
        m.n_ff = ff ? ff->shape[0] : 0;
        m.n_vocab = 1;
        m.n_ctx_train = 128 * 128;
        m.rms_eps = 1e-5f;
        m.rope_theta = 10000.0f;
        m.rope_scale = 1.0f;
    }
    meta_.finish();
    RAD_INFO("%s: SeedVR2, %lld blocks of %lld, the timestep embedding at t = 1000 folded into "
             "the modulations", path_.c_str(), (long long)blocks, (long long)D);
    return RAD_OK;
}

/* FlashVSR+ (ruchangyao/FlashVSR_plus, its turbo variant), staged as one directory of four files:
 *
 *   dit.safetensors         the Wan 2.1 1.3B transformer, its names as they are
 *   lq_proj_in.safetensors  the low-quality projection, read under "LQ_proj_in."
 *   TCDecoder.ckpt          the tiny conditional decoder (a torch.save), under "TCDecoder."
 *   posi_prompt.pth         the fixed prompt embedding (the repository's prompt_tensor/), "posi_prompt"
 *
 * Added, in f32: a zero bias for each of the decoder's bias-free convolutions, and "time_freq",
 * the sinusoidal embedding of the one timestep (1000) the turbo model runs: [cos | sin] of
 * 1000 * 10000^(-i / 128). The plugin restores tiles and clips of up to `flashvsr.tile_side`
 * pixels a side. */
int Checkpoint::open_flashvsr() {
    kind_ = SafeT;
    RAD_TRY(add_shard(dir_ + "/dit.safetensors"));
    RAD_TRY(add_shard(dir_ + "/lq_proj_in.safetensors", "LQ_proj_in."));
    auto put = [&](SrcTensor s) {
        if (index_.count(s.name)) {
            RAD_ERR("%s: '%s' is read from two tensors", dir_.c_str(), s.name.c_str());
            return RAD_E_FORMAT;
        }
        index_.emplace(s.name, tensors_.size());
        tensors_.push_back(std::move(s));
        return RAD_OK;
    };
    for (const auto& [file, prefix] : { std::pair{ "TCDecoder.ckpt", "TCDecoder." },
                                        std::pair{ "posi_prompt.pth", "" } }) {
        auto tz = std::make_unique<TorchZipFile>();
        std::string why;
        const std::string path = dir_ + "/" + file;
        if (tz->open(path, &why) < 0) {
            RAD_ERR("%s: %s", path.c_str(), why.c_str());
            return RAD_E_FORMAT;
        }
        RAD_TRY(add_torch(std::move(tz), prefix));
    }
    const SrcTensor* prompt = find("posi_prompt");
    if (!find("patch_embedding.weight") || !find("blocks.29.ffn.2.weight") ||
        !find("LQ_proj_in.conv2.weight") || !find("TCDecoder.decoder.26.weight") || !prompt ||
        prompt->numel() != 512 * 4096) {
        RAD_ERR("%s: not FlashVSR+'s turbo release (dit.safetensors, lq_proj_in.safetensors, "
                "TCDecoder.ckpt and a [512, 4096] posi_prompt.pth)", dir_.c_str());
        return RAD_E_FORMAT;
    }
    std::vector<SrcTensor> add;
    auto owned = [&](const std::string& name, std::vector<int64_t> shape, std::vector<float> d) {
        SrcTensor v;
        v.name = name;
        v.rad_dtype = RAD_F32;
        v.shape = std::move(shape);
        v.owned = std::move(d);
        v.bytes = (int64_t)v.owned.size() * 4;
        add.push_back(std::move(v));
    };
    for (const SrcTensor& t : tensors_) {
        if (!t.name.starts_with("TCDecoder.") || !t.name.ends_with(".weight") || t.shape.size() != 4)
            continue;
        const std::string bias = t.name.substr(0, t.name.size() - 6) + "bias";
        if (!find(bias)) owned(bias, { t.shape[0] }, std::vector<float>((size_t)t.shape[0], 0.0f));
    }
    {
        std::vector<float> f(256);
        for (int i = 0; i < 128; ++i) {
            const double angle = 1000.0 * std::pow(10000.0, -(double)i / 128);
            f[(size_t)i] = (float)std::cos(angle);
            f[(size_t)(128 + i)] = (float)std::sin(angle);
        }
        owned("time_freq", { 256 }, std::move(f));
    }
    for (SrcTensor& v : add) RAD_TRY(put(std::move(v)));
    for (SrcTensor& v : tensors_)
        if (!v.owned.empty()) v.data = v.owned.data();
    meta_.arch = "flashvsr";
    meta_.set("radiance.text", "none");
    const size_t slash = dir_.find_last_of('/');
    meta_.name = slash == std::string::npos ? dir_ : dir_.substr(slash + 1);
    meta_.kv("flashvsr.tile_side", "1024");
    {
        RadModelMeta& m = meta_.m;
        m.n_layers = 30;
        m.n_embd = 1536;
        m.head_dim = 128;
        m.n_head = m.n_head_kv = 12;
        m.n_ff = 8960;
        m.n_vocab = 1;
        m.n_ctx_train = 4 * 64 * 64;
        m.rms_eps = 1e-6f;
        m.rope_theta = 10000.0f;
        m.rope_scale = 1.0f;
    }
    meta_.finish();
    RAD_INFO("%s: FlashVSR+ turbo, %zu tensors", dir_.c_str(), tensors_.size());
    return RAD_OK;
}

int Checkpoint::open_safetensors(const std::string& path) {
    kind_ = SafeT;
    /* One shard, an index, or the directory holding either, as one namespace. */
    std::vector<std::string> shards;
    std::unordered_map<std::string, std::string> owner;
    const bool is_index = path.size() > 10 && path.compare(path.size() - 10, 10, "index.json") == 0;
    const bool is_file = path.size() > 12 &&
                         path.compare(path.size() - 12, 12, ".safetensors") == 0;
    /* A pipeline index at the top: a diffusers pipeline. A modular pipeline may also carry a
     * config.json there (MiniMax-Music3's names its model class), which is not a model's. */
    if (!is_file && !is_index &&
        ((path_exists(dir_ + "/model_index.json") && !path_exists(dir_ + "/config.json")) ||
         path_exists(dir_ + "/modular_model_index.json")))
        return open_diffusers();
    /* A Hunyuan3D-2 shape model: config.yaml beside its one safetensors (the fp16 one when the
     * folder holds both). */
    if (!is_index && path_exists(dir_ + "/config.yaml")) {
        std::string w = path;
        if (!is_file)
            for (const char* f : { "/model.fp16.safetensors", "/model.safetensors" })
                if (path_exists(dir_ + f)) { w = dir_ + f; break; }
        if (w != path || is_file)
            if (hy3d_weights(w)) return open_hy3d(w);
    }
    if (!is_file && !is_index && path_exists(dir_ + "/dit.safetensors") &&
        path_exists(dir_ + "/TCDecoder.ckpt"))
        return open_flashvsr();
    if (is_file) {
        shards.push_back(path);
        /* A single-file Stable Diffusion XL checkpoint, as Stability and every SDXL finetune
         * ship one: read by its own importer. */
        SafeTensorsFile probe;
        if (probe.open(path) == RAD_OK) {
            bool unet = false, bigg = false;
            for (const auto& t : probe.tensors()) {
                unet = unet || t.name == "model.diffusion_model.label_emb.0.0.weight";
                bigg = bigg ||
                       t.name.starts_with("conditioner.embedders.1.model.transformer.resblocks.");
            }
            if (unet && bigg) return open_sgm();
            std::vector<std::string> names;
            for (const auto& t : probe.tensors()) names.push_back(t.name);
            if (dat_names(names)) return open_dat(false);
            if (u2net_names(names)) return open_u2net(false);
            if (ben2_names(names)) return open_ben2();
            if (seedvr2_names(names)) return open_seedvr2();
            if (esrgan_names(names)) return open_esrgan(false);
            if (realplksr_names(names)) return open_realplksr(false);
        }
    } else if (!is_index && !path_exists(dir_ + "/model.safetensors.index.json") &&
               !path_exists(dir_ + "/model.safetensors") &&
               (path_exists(dir_ + "/consolidated.safetensors.index.json") ||
                path_exists(dir_ + "/consolidated.safetensors"))) {
        /* Mistral's native release names its shards `consolidated-0000N-of-0000M.safetensors`
         * under `consolidated.safetensors.index.json` (or one `consolidated.safetensors`). The
         * HF names win where a repo ships both. */
        if (path_exists(dir_ + "/consolidated.safetensors.index.json"))
            RAD_TRY(shard_list(dir_, dir_ + "/consolidated.safetensors.index.json", true, &shards,
                               &owner));
        else
            shards.push_back(dir_ + "/consolidated.safetensors");
    } else {
        RAD_TRY(shard_list(dir_, is_index ? path : dir_ + "/model.safetensors.index.json",
                           is_index, &shards, &owner));
    }
    for (const auto& sh : shards) {
        if (allow_missing_shards_ && !path_exists(sh)) {
            missing_shards_.push_back(sh);
            continue;
        }
        RAD_TRY(add_shard(sh, "", owner.empty() ? nullptr : &owner));
    }

    const std::string& md = meta_dir_.empty() ? dir_ : meta_dir_;
    /* A Mistral-native release states its geometry in params.json and ships no config.json; a
     * config.json, where both exist (an HF conversion beside the native files), wins. */
    if (!path_exists(md + "/config.json") && path_exists(md + "/params.json"))
        RAD_TRY(meta_from_params_json(md, &meta_));
    else
        RAD_TRY(meta_from_config_json(md, &meta_));
    RAD_TRY(meta_merge_generation_config(md, &meta_));
    RAD_TRY(meta_merge_preprocessor_configs(md, &meta_));
    /* Both Qwen3 retrieval releases advertise Qwen3ForCausalLM. Their sentence-transformers
     * modules distinguish the task; preserve those contracts in .rad metadata. Never infer
     * a retrieval task from the directory name or from model_type alone. */
    if (meta_.arch == "qwen3") {
        for (const auto& entry : {std::pair{"1_Pooling", "pooling"},
                                  std::pair{"1_LogitScore", "logit_score"}}) {
            const std::string file = md + "/" + entry.first + "/config.json";
            Json j;
            std::string why;
            const int rc = read_checkpoint_json(file, &j, &why);
            if (rc == RAD_E_NOTFOUND) continue;
            if (rc != RAD_OK) {
                RAD_ERR("%s: %s", file.c_str(), why.c_str());
                return rc;
            }
            if (!j.is_object()) return RAD_E_FORMAT;
            flatten_json(j, entry.second, &meta_);
            const char* role = std::strcmp(entry.second, "pooling") == 0 ? "embedding" : "rerank";
            if (meta_.has("retrieval.type") && std::strcmp(meta_.get("retrieval.type"), role) != 0) {
                RAD_ERR("%s: conflicting retrieval modules", md.c_str());
                return RAD_E_FORMAT;
            }
            meta_.set("retrieval.type", role);
        }
    }
    if (!meta_dir_.empty() && !path_exists(dir_ + "/tokenizer.json")) tok_dir_ = meta_dir_;
    /* Some releases ship a tiktoken tokenizer plus Python encoder alongside a tokenizer-compat/
     * directory carrying tokenizer.json, special tokens and Jinja template. Any model laid out
     * that way is read the same; a tokenizer.json beside the weights still wins. */
    if (meta_.get("model_type")) {
        const std::string compat = tok_dir() + "/tokenizer-compat";
        if (!path_exists(tok_dir() + "/tokenizer.json") && path_exists(compat + "/tokenizer.json"))
            tok_dir_ = compat;
    }
    if (!is_file && !is_index) {
        RAD_TRY(add_companions());
        RAD_TRY(add_torch_files());
        RAD_TRY(add_onnx_files());
    }
    /* HYV3's FP8 release indexes its static per-layer K/V cache descales as scalar F32 tensors in
     * kv_cache_scales.safetensors. They are runtime attention parameters, not model weights; carry
     * them through metadata so the architecture can bake them into kv_store and descale operands. */
    if (meta_.arch == "hyv3") {
        for (int64_t l = 0; l < meta_.m.n_layers; ++l) {
            for (const char* which : {"k", "v"}) {
                const std::string source = "model.layers." + std::to_string(l) +
                                           ".self_attn." + which + "_cache.scale";
                const SrcTensor* t = find(source);
                if (!t) continue;
                if (t->rad_dtype != RAD_F32 || !t->data || t->bytes < 4 ||
                    (!t->shape.empty() && t->numel() != 1)) {
                    RAD_ERR("%s: HYV3 KV cache scale must be a scalar F32", source.c_str());
                    return RAD_E_FORMAT;
                }
                float scale = 0.0f;
                std::memcpy(&scale, t->data, sizeof scale);
                if (!std::isfinite(scale) || scale <= 0.0f) {
                    RAD_ERR("%s: HYV3 KV cache scale must be positive and finite", source.c_str());
                    return RAD_E_FORMAT;
                }
                char value[32];
                std::snprintf(value, sizeof value, "%.9g", (double)scale);
                meta_.set("hyv3.kv_cache." + std::to_string(l) + "." + which + "_scale", value);
            }
        }
    }
    /* FP8's block, where the checkpoint states one. */
    if (const char* bs = meta_.get("quantization_config.weight_block_size")) {
        long long r = 0, c = 0;
        if (std::sscanf(bs, "%lld %lld", &r, &c) == 2 && r > 0 && c > 0) {
            fp8_br_ = r;
            fp8_bc_ = c;
        }
    }
    if (meta_.arch == "inkling2") {
        RAD_TRY(regroup_inkling_w13());
        RAD_TRY(regroup_inkling_static_w());
    }
    if (meta_.arch == "raon1mini") RAD_TRY(raon_mhc_fuse());
    if (meta_.arch == "ming3tts") RAD_TRY(ming3tts_tables());
    /* Matilda Quokka 1 saves the bare text model (`model.layers.*`): read it under the names the
     * qwen35 plugins declare, the multimodal release's. */
    if (const char* type = meta_.get("model_type"); type && std::strcmp(type, "quokka") == 0)
        if (const int n = rename_prefix("model.", "model.language_model."); n < 0) return n;
    if (meta_.arch == "voxcpm2") RAD_TRY(voxcpm2_tables());
    detect_import();
    retag_modelopt_blocks();
    meta_.finish();
    return RAD_OK;
}

/* ModelOpt's GGUF-block layers: `X.weight` is U8 [.., blocks, block_bytes]; read it as the GGUF block
 * tensor of that type, logical [.., blocks * values per block]. */
void Checkpoint::retag_modelopt_blocks() {
    if (import_ != Import::ModelOpt || mo_blocks_.empty()) return;
    for (const auto& kv : mo_blocks_) {
        auto it = index_.find(kv.first + ".weight");
        if (it == index_.end()) continue;
        SrcTensor& t = tensors_[it->second];
        const GgufDtype* gd = gguf_dtype(kv.second);
        if (!gd || t.rad_dtype != RAD_U8 || t.shape.size() < 2 ||
            t.shape.back() != (int64_t)gd->block_bytes)
            continue;
        t.shape.pop_back();
        t.shape.back() *= gd->blck;
        t.ggml = kv.second;
        t.rad_dtype = RAD_DT_INVALID;
    }
}

/* Companion models: a folder beside the model's own weights holding a model of its own (its
 * config.json and safetensors), such as Breeze-TTS-2's audio_tokenizer/ (the codec its frames are
 * played through). Each is read as part of the checkpoint, its tensors under `<folder>.` and its
 * config under `<folder>.` keys, in name order so the namespace does not depend on the
 * directory's; a plugin that has no use for one maps none of it. */
int Checkpoint::add_companions() {
    std::vector<std::string> comps;
    std::error_code ec;
    for (const auto& de : std::filesystem::directory_iterator(dir_, ec)) {
        if (!de.is_directory(ec)) continue;
        const std::string d = de.path().string();
        if (path_exists(d + "/config.json") &&
            (path_exists(d + "/model.safetensors") ||
             path_exists(d + "/model.safetensors.index.json")))
            comps.push_back(de.path().filename().string());
    }
    std::sort(comps.begin(), comps.end());
    for (const std::string& c : comps) {
        const std::string d = dir_ + "/" + c;
        std::vector<std::string> shards;
        std::unordered_map<std::string, std::string> owner;
        RAD_TRY(shard_list(d, d + "/model.safetensors.index.json", false, &shards, &owner));
        for (const auto& sh : shards)
            RAD_TRY(add_shard(sh, c + ".", owner.empty() ? nullptr : &owner));
        RAD_TRY(meta_merge_config_json(d, c, &meta_));
    }
    return RAD_OK;
}

/* PyTorch checkpoints beside the safetensors (torch_zip.h): a model whose part ships only as a
 * torch.save file, such as Fish Audio drama-3's codec.pth, read as data, never unpickled. Each is
 * read under `<stem>.`, in name order. A file the weights-only reader refuses (a pickled training
 * state, an optimiser) is not an error of the checkpoint, only of a plugin that maps its tensors,
 * which then finds them absent; the warning says why. A torch copy of the model's own weights
 * (`pytorch_model*.pth`, `consolidated*.pth`) is passed over, as the safetensors are read. */
int Checkpoint::add_torch_files() {
    std::vector<std::string> files;
    std::error_code ec;
    for (const auto& de : std::filesystem::directory_iterator(dir_, ec)) {
        if (!de.is_regular_file(ec)) continue;
        const std::string f = de.path().filename().string();
        if (f.size() <= 4 || f.compare(f.size() - 4, 4, ".pth") != 0) continue;
        if (f.starts_with("pytorch_model") || f.starts_with("consolidated")) continue;
        files.push_back(f);
    }
    std::sort(files.begin(), files.end());
    for (const std::string& f : files) {
        auto tz = std::make_unique<TorchZipFile>();
        std::string why;
        const std::string path = dir_ + "/" + f;
        if (tz->open(path, &why) < 0) {
            RAD_WARN("%s: not read (%s); a plugin that maps its tensors will not find them",
                     path.c_str(), why.c_str());
            continue;
        }
        RAD_TRY(add_torch(std::move(tz), f.substr(0, f.size() - 4) + "."));
    }
    return RAD_OK;
}

int Checkpoint::add_torch(std::unique_ptr<TorchZipFile> tz, const std::string& prefix) {
    for (const TorchTensor& t : tz->tensors()) {
        if (index_.count(prefix + t.name)) {
            RAD_ERR("%s: '%s%s' is already in the checkpoint", tz->path().c_str(), prefix.c_str(),
                    t.name.c_str());
            return RAD_E_FORMAT;
        }
        SrcTensor s;
        s.name      = prefix + t.name;
        s.rad_dtype = t.dtype;
        s.shape     = t.shape;
        s.data      = t.data;
        s.bytes     = (int64_t)t.bytes;
        index_.emplace(s.name, tensors_.size());
        tensors_.push_back(std::move(s));
    }
    RAD_INFO("%s: %zu tensors under '%s', read from the pickle as data", tz->path().c_str(),
             tz->tensors().size(), prefix.c_str());
    torch_.push_back(std::move(tz));
    return RAD_OK;
}

/* ONNX models beside the safetensors (onnx_file.h): a model part that ships only as ONNX, such as
 * Ming-3.0-tts' CAM++ speaker encoder (campplus.onnx), its initializers read as data under
 * `<stem>.`, in name order. A file the reader refuses is not an error of the checkpoint, only of a
 * plugin that maps its tensors, which then finds them absent; the warning says why. */
int Checkpoint::add_onnx_files() {
    std::vector<std::string> files;
    std::error_code ec;
    for (const auto& de : std::filesystem::directory_iterator(dir_, ec)) {
        if (!de.is_regular_file(ec)) continue;
        const std::string f = de.path().filename().string();
        if (f.size() <= 5 || f.compare(f.size() - 5, 5, ".onnx") != 0) continue;
        files.push_back(f);
    }
    std::sort(files.begin(), files.end());
    for (const std::string& f : files) {
        auto ox = std::make_unique<OnnxFile>();
        std::string why;
        const std::string path = dir_ + "/" + f;
        if (ox->open(path, &why) < 0) {
            RAD_WARN("%s: not read (%s); a plugin that maps its tensors will not find them",
                     path.c_str(), why.c_str());
            continue;
        }
        const std::string prefix = f.substr(0, f.size() - 5) + ".";
        for (const OnnxTensor& t : ox->tensors()) {
            if (index_.count(prefix + t.name)) {
                RAD_ERR("%s: '%s%s' is already in the checkpoint", path.c_str(), prefix.c_str(),
                        t.name.c_str());
                return RAD_E_FORMAT;
            }
            SrcTensor s;
            s.name      = prefix + t.name;
            s.rad_dtype = t.dtype;
            s.shape     = t.shape;
            s.data      = t.data;
            s.bytes     = (int64_t)t.bytes;
            index_.emplace(s.name, tensors_.size());
            tensors_.push_back(std::move(s));
        }
        RAD_INFO("%s: %zu tensors under '%s', read from the protobuf as data", path.c_str(),
                 ox->tensors().size(), prefix.c_str());
        onnx_.push_back(std::move(ox));
    }
    return RAD_OK;
}

/* Which published quantisation this is, from quantization_config alone; import_piece checks the
 * tensors weight by weight, refusing a file at the first weight that disagrees. */
bool Checkpoint::detect_per_tensor() {
    Json j;
    if (read_checkpoint_json(dir_ + "/hf_quant_config.json", &j) != RAD_OK) return false;
    if (!j.is_object() || !j.contains("model") || !j["model"].is_object() ||
        !j["model"].contains("parameter_groups") || !j["model"]["parameter_groups"].is_array())
        return false;
    for (const Json& g : j["model"]["parameter_groups"]) {
        if (!g.is_object() || !g.contains("compute_dtype") || !g["compute_dtype"].is_string())
            continue;
        const std::string cd = g["compute_dtype"].get<std::string>();
        if (cd != "nvfp4" && cd != "mxfp8") continue;   /* every other group reads as shipped */
        if (!g.contains("tensors") || !g["tensors"].is_array()) {
            import_why_ = "hf_quant_config.json's " + cd + " group names no tensors";
            continue;
        }
        for (const Json& t : g["tensors"])
            if (t.is_string()) per_tensor_form_[t.get<std::string>()] = cd;
    }
    import_ = Import::PerTensor;
    return true;
}

/* Inkling 2's routed experts: w13 is [E, 2F, K] with the expert's gate and up rows interleaved
 * (row 2i the gate's i-th row, 2i+1 the up's), and the engine reads [gate; up] (situ_mul takes the
 * gate in the first half). The rows are permuted here, once, in an owned copy, so every reader --
 * the bf16 expert, the NVFP4 and MXFP8 stacks and their scale planes -- sees the regrouped rows.
 * The codes and their scale rows move together; the per-expert level (amax and denominator) is a
 * scalar per expert and stays where it is. Only tensors named `experts.w13_weight` and
 * `experts.w13_weight_scale` are touched, and only in an Inkling 2 checkpoint. */
int Checkpoint::regroup_inkling_w13() {
    for (SrcTensor& t : tensors_) {
        const bool codes = t.name.size() >= 18 &&
                           t.name.compare(t.name.size() - 18, 18, "experts.w13_weight") == 0;
        const bool scale = t.name.size() >= 24 &&
                           t.name.compare(t.name.size() - 24, 24, "experts.w13_weight_scale") == 0;
        if (!codes && !scale) continue;
        if (t.shape.size() != 3 || t.shape[0] <= 0 || t.shape[1] <= 0 || t.shape[1] % 2)
            return RAD_E_SHAPE;
        if (scale && t.rad_dtype != RAD_F8E4M3 && t.rad_dtype != RAD_U8)
            return RAD_E_FORMAT;
        const int64_t E = t.shape[0], N = t.shape[1];
        const int64_t row = t.bytes / (E * N);
        if (row <= 0 || row * E * N != t.bytes || !t.data) return RAD_E_SHAPE;
        auto out = std::make_unique<uint8_t[]>((size_t)t.bytes);
        const uint8_t* src = static_cast<const uint8_t*>(t.data);
        for (int64_t e = 0; e < E; ++e)
            for (int64_t i = 0; i < N / 2; ++i) {
                std::memcpy(out.get() + (size_t)((e * N + i) * row),
                            src + (size_t)((e * N + 2 * i) * row), (size_t)row);
                std::memcpy(out.get() + (size_t)((e * N + N / 2 + i) * row),
                            src + (size_t)((e * N + 2 * i + 1) * row), (size_t)row);
            }
        t.data = out.get();
        owned_bytes_ += (size_t)t.bytes;
        owned_.push_back(std::move(out));
    }
    return RAD_OK;
}

/* Inkling 2's full-attention layers store their K and V short convolutions as `static_w` [k, C]:
 * row `lag` multiplies the input `lag` steps back, so row 0 is the current tap. Every other conv
 * weight is causal_conv1d's `[C, 1, k]` with the current tap last (what the plugin and the tiny
 * model read). The tensor is rewritten here, once, to that layout under the `.weight` name, so the
 * plugin maps it like the rest: w[c][j] = static_w[k - 1 - j][c]. Only `attn.{k,v}_sconv.static_w`
 * in an Inkling 2 checkpoint is touched; the name index follows the rename. */
int Checkpoint::regroup_inkling_static_w() {
    for (SrcTensor& t : tensors_) {
        const std::string sfx = ".static_w";
        const bool conv = t.name.find(".attn.k_sconv.") != std::string::npos ||
                          t.name.find(".attn.v_sconv.") != std::string::npos;
        if (!conv || t.name.size() < sfx.size() ||
            t.name.compare(t.name.size() - sfx.size(), sfx.size(), sfx) != 0)
            continue;
        if (t.shape.size() != 2 || t.shape[0] <= 0 || t.shape[1] <= 0 || !t.data || t.bytes <= 0)
            return RAD_E_SHAPE;
        const int64_t k = t.shape[0], C = t.shape[1];
        if (t.bytes % (k * C)) return RAD_E_SHAPE;
        const int64_t el = t.bytes / (k * C);
        auto out = std::make_unique<uint8_t[]>((size_t)t.bytes);
        const uint8_t* src = static_cast<const uint8_t*>(t.data);
        for (int64_t c = 0; c < C; ++c)
            for (int64_t j = 0; j < k; ++j)
                std::memcpy(out.get() + (size_t)((c * k + j) * el),
                            src + (size_t)(((k - 1 - j) * C + c) * el), (size_t)el);
        const std::string old = t.name;
        const std::string neu = old.substr(0, old.size() - sfx.size()) + ".weight";
        if (index_.count(neu)) return RAD_E_FORMAT;
        index_.erase(old);
        index_.emplace(neu, (size_t)(&t - tensors_.data()));
        if (auto sit = index_shard_.find(old); sit != index_shard_.end()) {
            const size_t sh = sit->second;
            index_shard_.erase(sit);
            index_shard_.emplace(neu, sh);
        }
        t.name = neu;
        t.shape = { C, 1, k };
        t.data = out.get();
        owned_bytes_ += (size_t)t.bytes;
        owned_.push_back(std::move(out));
    }
    return RAD_OK;
}

void Checkpoint::detect_import() {
    /* Inkling 2 publishes its quantisation per tensor (hf_quant_config.json) and states a
     * config.json quantization_config that is not the truth of each tensor; the file governs. */
    if (detect_per_tensor()) return;
    auto qc = [&](const std::string& k) {
        const char* v = meta_.get("quantization_config." + k);
        return v ? std::string(v) : std::string();
    };
    auto any_under = [&](const std::string& prefix) {
        for (const std::string& k : meta_.keys)
            if (k.starts_with("quantization_config." + prefix)) return true;
        return false;
    };
    const std::string qm = qc("quant_method");
    /* Mistral's native release marks its packed experts in params.json's `converted` block, not in
     * a quantization_config (its `quantization` block names the trainer's MXFP8 trunk numerics,
     * while the trunk is stored BF16: the MistralLarge5 specification,). */
    if (qm.empty()) {
        const char* packed = meta_.get("converted.PackMxfp4RoutedExperts");
        if (packed && std::strcmp(packed, "1") == 0) {
            const char* fq = meta_.get("moe.experts_fake_quant");
            if (!fq || std::strcmp(fq, "mxfp4") == 0) import_ = Import::MistralMx;
            else
                import_why_ = std::string("params.json packs the routed experts, but as '") + fq +
                              "', not mxfp4, which is the one this reads";
            return;
        }
    }
    if (qm == "fp8" && qc("expert_dtype") == "mxfp4") {
        /* ERNIE-5.5 mixed-precision checkpoint: MoE routed experts packed as I8 MXFP4 with
         * F8_E8M0 `_scale_inv` (group 32), trunk/MTP weights as 128x128 block F8_E4M3 with
         * F32 `_scale_inv` (exact pow2 in BF16). */
        if (qc("fmt") == "e4m3" && qc("scale_fmt") == "ue8m0" &&
            fp8_br_ == 128 && fp8_bc_ == 128)
            import_ = Import::ErnieMx;
        else
            import_why_ = "fp8+mxfp4 checkpoint is not fmt=e4m3, scale_fmt=ue8m0 with "
                          "128x128 weight_block_size, which ErnieMx reads";
    } else if (qm == "fp8") {
        /* DeepSeek-V4's release: block-FP8 linears under `X.scale` e8m0 planes, and routed
         * experts packed two e2m1 codes a byte under an e8m0 scale per 32 of K. */
        if (qc("scale_fmt") == "ue8m0" && qc("expert_dtype") == "fp4" && fp8_br_ == 32 &&
            fp8_bc_ == 32)
            import_ = Import::Fp8Mx;
        else
            import_why_ = "fp8 here is neither ue8m0 block scales in 32x32 blocks with packed "
                          "FP4 experts, which is the DeepSeek-V4 release form, nor a stock FP8 "
                          "checkpoint";
    } else if (qm == "auto-round") {
        /* AutoRound's GPTQ-compatible export; its own `auto_round` packing is not read. */
        const std::string pf = qc("packing_format");
        if (pf == "auto_round:auto_gptq") import_ = Import::Gptq;
        else import_why_ = "AutoRound's packing_format '" + pf + "' is not one this reads; its "
                           "auto_round:auto_gptq export is";
    } else if (qm == "gptq") {
        /* v1 (auto_gptq's) stores the zero point less one; gptq_v2 does not, and reading it as v1
         * would shift every code by one. */
        const std::string cf = qc("checkpoint_format");
        if (cf.empty() || cf == "gptq") import_ = Import::Gptq;
        else import_why_ = "GPTQ's checkpoint_format '" + cf + "' is not one this reads; 'gptq' is";
    } else if (qm == "quark") {
        const std::string w = "global_quant_config.weight.";
        /* Quark can retain block-FP8 attention/MTP weights alongside MXFP4 experts.
         * Validate every override rather than rejecting every nonempty override map.
         * Keep a lookup here: large exports have tens of thousands of flattened fields. */
        std::map<std::string, std::string> fields;
        for (size_t i = 0; i < meta_.keys.size(); ++i) fields.emplace(meta_.keys[i], meta_.vals[i]);
        const std::string lp = "quantization_config.layer_quant_config.";
        const std::string suffix = ".weight.dtype";
        std::map<std::string, bool> layers;
        for (const auto& [k, v] : fields)
            if (k.starts_with(lp) && k.size() > lp.size() + suffix.size() &&
                k.compare(k.size() - suffix.size(), suffix.size(), suffix) == 0)
                layers.emplace(k.substr(0, k.size() - suffix.size()) + ".", true);
        bool overrides_ok = true;
        for (const auto& [layer, unused] : layers) {
            auto f = [&](const char* key) {
                auto it = fields.find(layer + "weight." + key);
                return it == fields.end() ? std::string() : it->second;
            };
            const bool mx = f("dtype") == "fp4" && f("qscheme") == "per_group" &&
                            f("group_size") == "32" && f("scale_format") == "e8m0";
            const bool fp8 = f("dtype") == "fp8_e4m3" && f("qscheme") == "per_block" &&
                             f("block_size") == "128 128";
            overrides_ok = overrides_ok && (mx || fp8);
        }
        /* A partial/null weight override must not disappear merely because it has no dtype. */
        for (const auto& [k, v] : fields) if (k.starts_with(lp)) {
            bool covered = false;
            for (size_t dot = k.rfind('.'); dot != std::string::npos;
                 dot = dot ? k.rfind('.', dot - 1) : std::string::npos)
                if (layers.count(k.substr(0, dot + 1))) { covered = true; break; }
            overrides_ok = overrides_ok && covered;
        }
        if (qc(w + "dtype") == "fp4" && qc(w + "qscheme") == "per_group" &&
            qc(w + "group_size") == "32" && qc(w + "scale_format") == "e8m0" &&
            overrides_ok && !any_under("layer_type_quant_config."))
            import_ = Import::QuarkMx;
        else
            import_why_ = "Quark requires global MXFP4 (fp4, per_group 32, e8m0 scales), with "
                          "only MXFP4 or 128x128 E4M3 block-FP8 layer overrides";
    } else if (qm == "compressed-tensors") {
        /* compressed-tensors states each scheme as a config group with a format. Three are read:
         *   pack-quantized        grouped int4, symmetric (e.g. Google's Gemma 4 QAT w4a16-ct)
         *                         or asymmetric with an integer zero point per group (W4A16_ASYM,
         *                         as llm-compressor's AWQ writes it); every group must be one,
         *                         and one group-reordering act-order, or a dynamic or activation
         *                         scheme, would change what a code means
         *   nvfp4-pack-quantized  NVFP4: e2m1 codes, an e4m3 scale per 16 of K, an f32 global
         *                         scale per tensor
         *   float-quantized       8-bit float weights, read by the FP8 path
         * Act-order `static` (an alias of `weight`) quantises the columns in activation order but
         * keeps each group's columns contiguous, so the weight reads as one without act-order;
         * `group` (alias `dynamic`) reorders the groups through X.weight_g_idx, which the int4
         * kernels do not follow. NVFP4 and float groups may be mixed (a mixed-precision release
         * ships NVFP4 MLPs beside FP8 linears); the tensors confirm each weight's form at
         * import_piece and ckpt_resolve. */
        std::vector<std::string> groups;
        const std::string cg = "quantization_config.config_groups.";
        for (const std::string& k : meta_.keys)
            if (k.starts_with(cg)) {
                const std::string g = k.substr(cg.size(), k.find('.', cg.size()) - cg.size());
                if (std::find(groups.begin(), groups.end(), g) == groups.end()) groups.push_back(g);
            }
        std::string why;
        int64_t group = 0;
        int n_int4 = 0, n_nvfp4 = 0, n_fp8 = 0, n_asym = 0;
        if (groups.empty()) why = "its quantization_config names no config group";
        for (const std::string& g : groups) {
            if (!why.empty()) break;
            const std::string w = "config_groups." + g + ".weights.";
            /* A config without per-group formats states the one format at the top level. */
            std::string f = qc("config_groups." + g + ".format");
            if (f.empty()) f = qc("format");
            if (f == "nvfp4-pack-quantized") {
                if (qc(w + "num_bits") != "4" || qc(w + "type") != "float" ||
                    qc(w + "group_size") != "16")
                    why = "config group '" + g + "' is nvfp4-pack-quantized but its weights are not "
                          "4-bit floats in groups of 16";
                ++n_nvfp4;
            } else if (f == "float-quantized") {
                if (qc(w + "num_bits") != "8" || qc(w + "type") != "float")
                    why = "config group '" + g + "' is float-quantized but its weights are not "
                          "8-bit floats";
                ++n_fp8;
            } else if (f == "pack-quantized") {
                const std::string gs = qc(w + "group_size");
                const long long gn = gs.empty() ? 0 : std::atoll(gs.c_str());
                const std::string ao = qc(w + "actorder");
                /* A mixed-precision release (Hy4.1-flash-INT4) states 8-bit float activations beside
                 * its int4 weights: the runtime's own quantiser writes those, and they do not
                 * change what a stored code means. */
                const std::string ia = "config_groups." + g + ".input_activations.";
                const bool act_fp8 = qc("format") == "mixed-precision" &&
                                     qc(ia + "num_bits") == "8" && qc(ia + "type") == "float" &&
                                     qc(ia + "dynamic") == "1";
                if (qc("format") != "pack-quantized" && qc("format") != "mixed-precision")
                    why = "its format is '" + qc("format") + "', and an int4 group is read only "
                          "in a pack-quantized or mixed-precision config";
                else if (ao == "group" || ao == "dynamic")
                    why = "config group '" + g + "' has act-order '" + ao + "', which reorders "
                          "the columns' groups through weight_g_idx; the int4 GEMMs read groups "
                          "in column order, so only act-order 'static' or 'weight' (groups kept "
                          "contiguous) or none is read";
                else if (qc(w + "num_bits") != "4" || qc(w + "type") != "int" ||
                         (qc(w + "symmetric") != "1" && qc(w + "symmetric") != "0") ||
                         qc(w + "strategy") != "group" || qc(w + "dynamic") != "0" || gn <= 0 ||
                         (!ao.empty() && ao != "static" && ao != "weight") ||
                         (any_under(ia) && !act_fp8))
                    why = "config group '" + g + "' is not 4-bit int weights in groups, packed, "
                          "with unquantised activations (or dynamic 8-bit float ones in a "
                          "mixed-precision config), which is the one this reads";
                else if (group && gn != group)
                    why = "its config groups state different group sizes";
                else
                    group = gn;
                if (qc(w + "symmetric") == "0") ++n_asym;
                ++n_int4;
            } else {
                why = "config group '" + g + "' is in the format '" + f + "'";
            }
        }
        /* Symmetric int4 beside float-quantized FP8 is one release's two forms: a weight with
         * `_packed` codes is int4 (import_piece), any other reads by the FP8 path. */
        if (why.empty() && n_int4 && (n_nvfp4 || (n_fp8 && (n_asym || qc("format") != "mixed-precision"))))
            why = "it mixes pack-quantized int4 groups with float ones";
        if (why.empty() && n_asym && n_asym != n_int4)
            why = "it mixes symmetric and asymmetric int4 groups";
        if (!why.empty()) {
            import_why_ = "compressed-tensors: " + why + "; the formats read are pack-quantized "
                          "(int4, symmetric or with a zero point), nvfp4-pack-quantized and "
                          "float-quantized (8-bit float)";
        } else if (n_int4) {
            import_ = Import::CtInt4;
            ct_group_ = group;
            ct_asym_ = n_asym > 0;
        } else {
            import_ = n_nvfp4 ? Import::Nvfp4 : Import::CtFp8;
        }
    } else if (qm == "modelopt") {
        /* NVIDIA ModelOpt's export, one algorithm (`quant_algo`) or one per layer
         * (MIXED_PRECISION, `quantized_layers.<layer>.quant_algo`). Two are read:
         *   NVFP4  `X.weight` U8 [N, K/2] e2m1 codes, `X.weight_scale` e4m3 [N, K/16] and
         *          `X.weight_scale_2` f32, one per tensor, a multiplier of the e4m3 scale
         *   FP8    `X.weight` E4M3 [N, K] and `X.weight_scale` f32, one per tensor
         * `X.input_scale` (a static activation scale) is not read: activations are quantised
         * from their own values (the GEMM's activation quantiser). Any other algorithm (an
         * AWQ-scaled one ships a pre_quant_scale this does not apply) is refused by name. */
        std::vector<std::string> algos;
        const std::string ql = "quantization_config.quantized_layers.";
        std::unordered_map<std::string, std::string> l_algo, l_gs;
        for (size_t i = 0; i < meta_.keys.size(); ++i) {
            const std::string& k = meta_.keys[i];
            if (!k.starts_with(ql)) continue;
            for (const char* t : { ".quant_algo", ".group_size" }) {
                const std::string tail = t;
                if (k.size() > ql.size() + tail.size() &&
                    k.compare(k.size() - tail.size(), tail.size(), tail) == 0)
                    (tail == ".quant_algo" ? l_algo : l_gs)[k.substr(ql.size(), k.size() - ql.size() - tail.size())] =
                        meta_.vals[i];
            }
        }
        /* NVIDIA's 24GB release (MIXED_PRECISION): llama.cpp's IQ2_XXS for the experts and Q8_0 for the dense
         * linears and the head, both as ggml blocks [N, K / block, bytes] in U8 (`packing: ggml`), and W4A16_NVFP4
         * (the NVFP4 tensor form above) for the Mamba projections. A block type's group_size is its own (256,
         * 32); only the FP4 layers are read in groups of 16. */
        for (const auto& la : l_algo) {
            algos.push_back(la.second);
            const bool fp4 = la.second == "NVFP4" || la.second == "W4A16_NVFP4";
            auto g = l_gs.find(la.first);
            if (fp4 && g != l_gs.end() && g->second != "16" && import_why_.empty())
                import_why_ = "ModelOpt's '" + la.first + "' has group_size " + g->second +
                              "; NVFP4 is read in groups of 16";
            if (la.second == "IQ2_XXS") mo_blocks_[la.first] = 16;
            else if (la.second == "Q8_0") mo_blocks_[la.first] = 8;
        }
        const std::string top = qc("quant_algo");
        if (top != "MIXED_PRECISION") algos.push_back(top);
        if ((top == "NVFP4" || top == "W4A16_NVFP4") && !qc("group_size").empty() && qc("group_size") != "16" &&
            import_why_.empty())
            import_why_ = "ModelOpt's NVFP4 here has group_size " + qc("group_size") +
                          "; it is read in groups of 16";
        if (algos.empty() && import_why_.empty())
            import_why_ = "ModelOpt's quantization_config names no quant_algo";
        /* W4A16_NVFP4 is the same NVFP4 weight with bf16 activations, which is what this reader
         * serves either way: activations are quantised from their own values, never from a stored
         * input scale. NVIDIA's Muse Glimmer release states it per layer beside FP8. */
        {
            std::set<std::string> seen;
            for (const std::string& a : algos)
                if (a != "NVFP4" && a != "W4A16_NVFP4" && a != "FP8" && a != "IQ2_XXS" && a != "Q8_0" &&
                    seen.insert(a).second && import_why_.empty())
                    import_why_ = "ModelOpt's quant_algo '" + a + "' is not one this reads; NVFP4, "
                                  "W4A16_NVFP4, FP8 (per tensor) and the GGUF blocks IQ2_XXS and Q8_0, "
                                  "alone or per layer, are";
        }
        if (import_why_.empty()) import_ = Import::ModelOpt;
        else import_why_ = "modelopt: " + import_why_;
    } else if (qm == "paroquant") {
        /* z-lab's ParoQuant at integer widths: "int5-bitplane" (AWQ nibbles for the low four bits
         * plus a fifth-bit plane) or AWQ-packed int4, group 128, asymmetric, with the learned
         * rotations beside. */
        if (qc("format") == "int5-bitplane" && qc("bits") == "5" && qc("group_size") == "128")
            import_ = Import::ParoI5;
        else if (qc("format").empty() && qc("bits") == "4" && qc("group_size") == "128")
            import_ = Import::ParoI4;       /* z-lab's own release: AWQ-packed int4, asymmetric */
        else
            import_why_ = "ParoQuant here is neither the int5-bitplane format (5-bit codes) nor z-lab's "
                          "AWQ-packed int4, in groups of 128, which are the ones this reads";
    } else if (qm == "paroquant_mxfp4") {
        /* Quark's MXFP4 planes in a rotated basis (ParoQuant retrained for the MXFP4 grid): e2m1
         * codes, an e8m0 exponent per 32 of K, and per projection the learned Givens rotations
         * (`pairs`, `theta`) and channel scales in groups of 128. */
        if (qc("format") == "mxfp4" && qc("mxfp4_block") == "32" && qc("group_size") == "128")
            import_ = Import::ParoMx;
        else
            import_why_ = "ParoQuant's MXFP4 here is not format mxfp4 with 32-element blocks and "
                          "rotation groups of 128, which is the one this reads";
    } else if (qm == "paroquant_m2xfp4") {
        /* The same rotated planes on libquant's `m2xfp4` grid: e2m1 codes, an e8m0 exponent per 32
         * of K, and one metadata byte a group whose four 2-bit subgroup multipliers refine that
         * exponent to (1 + k/4) . 2^E. `mx_block` states the group the planes are cut in and
         * `subgroup` the columns one multiplier covers. */
        if (qc("format") == "m2xfp4" && qc("mx_block") == "32" && qc("subgroup") == "8" &&
            qc("group_size") == "128")
            import_ = Import::ParoM2;
        else
            import_why_ = "ParoQuant's M2XFP4 here is not format m2xfp4 with 32-element groups, "
                          "8-element subgroups and rotation groups of 128, which is the one this "
                          "reads";
    } else if (qm == "mxfp8") {
        /* The MXFP8 weight form, read by the Fp8Mx reader: `X.weight` E4M3 [N, K] beside
         * `X.weight_scale_inv` U8 [N, K/32], an e8m0 exponent byte per 1x32 group along K.
         * `activation_scheme` states how activations quantise (dynamic here) -- weights only are
         * read. The weight side is only stated in quantization_config, where weight_block_size
         * is the MX group: [1, 32]. */
        if (fp8_br_ == 1 && fp8_bc_ == 32) {
            import_ = Import::Fp8Mx;
            /* No kernel decodes e4m3 against an e8m0 exponent plane, so the engine refuses the
             * checkpoint at startup through import_refusal (engine_bringup's load_plugins). The
             * checkpoint layer keeps the pairs as shipped for rad-convert, which re-quantises
             * them into a served form. */
            import_why_ = "it is MXFP8 (e4m3 codes, an e8m0 exponent per 32 of K), which no "
                          "kernel serves; convert it with rad-convert, which re-quantises it "
                          "into a served form";
        } else
            import_why_ = "mxfp8 without the MX form's [1, 32] weight_block_size is not one "
                          "this reads";
    }
    /* Rename the tool's quantization_config: plugins read that key as the served format
     * (qwen35_fp8 checks quant_method is "fp8"), while an imported checkpoint states each weight's
     * encoding. It stays in the container as provenance. */
    if (import_ != Import::None)
        for (std::string& k : meta_.keys)
            if (k.starts_with("quantization_config.")) k = "imported_" + k;
}

/* Mistral's packed MXFP4 experts (Import::MistralMx): true when element 2j of a row is in a
 * byte's low nibble and 2j+1 in its high one, which is RAD's fp4_e2m1 packing, so the bytes are
 * the plane as shipped. the MistralLarge5 specification
 * bytes without re-encoding (vLLM's dequantize_mxfp4_e8m0 and the FlashInfer EP LUT); Mistral's
 * converter itself is not in the reference. If the golden comparison finds the other order, flip
 * this one constant: import_piece then swaps every byte's nibbles. */
constexpr bool kMistralMxfp4EvenLowNibble = true;

namespace {

/* Descriptor for 2D MXFP4 imported schemes (QuarkMx, ParoMx, ParoM2, ErnieMx I8, Fp8Mx I8):
 * codes [N, K/2] + e8m0 scale [N, K/32], optionally with u8 metadata [N, K/32]. */
struct Mxfp4Desc {
    uint32_t    code_dt;
    uint32_t    scale_dt;
    const char* scale_suffix;
    bool        need_meta;
};

/* Descriptor for NVFP4 imported schemes (ModelOpt and compressed-tensors nvfp4-pack-quantized):
 * U8 [N, K/2] codes + e4m3 [N, K/16] scale + single f32 global scale (multiply or divide). */
struct Nvfp4Desc {
    const char* codes_suffix;   /* nullptr => use tensor name directly */
    const char* scale_suffix;
    const char* global_suffix;
    bool        divide_global;
    bool        check_shape;
    const char* label;
};

const Nvfp4Desc kModelOptNvfp4 = { nullptr, ".weight_scale", ".weight_scale_2",
                                   false, false, "ModelOpt's NVFP4" };
const Nvfp4Desc kCtNvfp4       = { ".weight_packed", ".weight_scale", ".weight_global_scale",
                                   true, true, "NVFP4" };

bool verify_weight_shape_2d(const SrcTensor* ws, int64_t N, int64_t K, std::string* why) {
    if (!ws) return true;
    int64_t dims[2] = { 0, 0 };
    for (int i = 0; i < 2 && i < (int)ws->numel(); ++i)
        dims[i] = (int64_t)rad_load_f32(ws->data, ws->rad_dtype, i);
    if (ws->numel() != 2 || dims[0] != N || dims[1] != K) {
        if (why)
            *why = "'" + ws->name + "' does not state the [" + std::to_string(N) + ", " +
                   std::to_string(K) + "] its codes hold";
        return false;
    }
    return true;
}

}  /* namespace */

int Checkpoint::import_piece(const std::string& name, const SrcTensor** codes,
                             const SrcTensor** scale, std::string* why) {
    auto refuse = [&](int rc, std::string m) {
        if (why) *why = std::move(m);
        return rc;
    };
    auto push_view = [&](SrcTensor v) -> const SrcTensor* {
        sliced_.push_back(std::move(v));
        return &sliced_.back();
    };
    auto commit = [&](const SrcTensor* c, const SrcTensor* s, const SrcTensor* mt = nullptr) {
        *codes = c;
        *scale = s;
        imported_[name] = { c, s };
        if (mt) imported_meta_[name] = mt;
        return RAD_OK;
    };
    auto is_float_dt = [](uint32_t dt) {
        return dt == RAD_F16 || dt == RAD_BF16 || dt == RAD_F32;
    };
    auto check_in_order_gidx = [&](const SrcTensor* gi, int64_t K, int64_t group,
                                   bool allow_i64) -> int {
        if (!gi) return RAD_OK;
        if ((gi->rad_dtype != RAD_I32 && (!allow_i64 || gi->rad_dtype != RAD_I64)) ||
            gi->numel() != K)
            return refuse(RAD_E_FORMAT, "'" + gi->name + "' is not an " +
                                        (allow_i64 ? "integer" : "int32") + " [K] group index");
        for (int64_t k = 0; k < K; ++k) {
            int64_t v = 0;
            if (gi->rad_dtype == RAD_I32) {
                int32_t v32;
                std::memcpy(&v32, (const uint8_t*)gi->data + k * 4, 4);
                v = v32;
            } else {
                v = (int64_t)rad_load_f32(gi->data, gi->rad_dtype, k);
            }
            if (v != k / group)
                return refuse(RAD_E_UNSUPPORTED, "'" + gi->name + "' reorders the columns' groups "
                                                 "(act-order); only an in-order index is read");
        }
        return RAD_OK;
    };
    auto register_mxfp4 = [&](const SrcTensor* w, const SrcTensor* e, const SrcTensor* mt) {
        SrcTensor c = *w;
        c.rad_dtype = RAD_FP4E2M1;
        c.shape = { w->shape[0], w->shape[1] * 2 };
        const SrcTensor* sc = e;
        if (e->rad_dtype != RAD_E8M0) {
            SrcTensor x = *e;
            x.rad_dtype = RAD_E8M0;
            sc = push_view(std::move(x));
        }
        return commit(push_view(std::move(c)), sc, mt);
    };
    auto check_mxfp4_2d = [&](const SrcTensor* w, const SrcTensor* e, uint32_t e_dt,
                              const char* what) -> int {
        if (e->rad_dtype != e_dt || w->shape.size() != 2 || e->shape.size() != 2 ||
            w->shape[0] <= 0 || w->shape[1] <= 0 ||
            e->shape[0] != w->shape[0] || e->shape[1] * 32 != w->shape[1] * 2)
            return refuse(RAD_E_SHAPE, "'" + e->name + "' is not the [N, K/32] " + what + " of '" +
                                       w->name + "'");
        return RAD_OK;
    };
    const Import im = imports_at(name);   /* a drafter's own form under its prefix */
    /* CtFp8 has no imported form: its FP8 weights read stock (ckpt_resolve). */
    if (im == Import::None || im == Import::CtFp8) return RAD_E_NOTFOUND;
    if (auto hit = imported_.find(name); hit != imported_.end()) {
        *codes = hit->second.first;
        *scale = hit->second.second;
        return RAD_OK;
    }

    if (im == Import::PerTensor) {
        /* Inkling 2's stacked experts, as the stack: codes [E, N, K] of e2m1 (NVFP4, two codes a
         * byte, U8 [E, N, K/2] as shipped) or e4m3 (MXFP8), and the scales beside them, checked by
         * shape here. The values (the level, the NaN scan) are per expert, in import_expert. */
        const auto form = per_tensor_form_.find(name);
        if (form == per_tensor_form_.end()) return RAD_E_NOTFOUND;
        const SrcTensor* p = find(name);
        if (!p) return RAD_E_NOTFOUND;
        const SrcTensor* sc = find(name + "_scale");
        const bool nv = form->second == "nvfp4";
        const uint32_t code_dt = nv ? RAD_U8 : RAD_F8E4M3;
        const uint32_t sc_dt   = nv ? RAD_F8E4M3 : RAD_U8;
        const int64_t  k_mul   = nv ? 2 : 1;
        const int64_t  grp     = nv ? 16 : 32;
        if (p->rad_dtype != code_dt || p->shape.size() != 3)
            return refuse(RAD_E_FORMAT, "'" + name + "' is listed " + (nv ? "NVFP4" : "MXFP8") +
                                        " but is not the " + (nv ? "U8 [E, N, K/2]" : "e4m3 [E, N, K]") +
                                        " codes of a stack of experts");
        const int64_t E = p->shape[0], N = p->shape[1], K = p->shape[2] * k_mul;
        if (E <= 0 || N <= 0 || p->shape[2] <= 0)
            return refuse(RAD_E_SHAPE, "'" + name + "' holds no experts");
        if (K % grp)
            return refuse(RAD_E_SHAPE, "'" + name + "' has " + std::to_string(K) + " columns of K, "
                                       "which the " + std::to_string(grp) + "-wide scale does not divide");
        if (!sc || sc->rad_dtype != sc_dt || sc->shape != std::vector<int64_t>{ E, N, K / grp })
            return refuse(RAD_E_SHAPE, "'" + name + "' has no " + (nv ? "e4m3" : "ue8m0") + " [" +
                                       std::to_string(E) + ", " + std::to_string(N) + ", " +
                                       std::to_string(K / grp) + "] scale '" + name +
                                       "_scale' beside its codes");
        if (nv) {
            if (!find(name + "_amax") || !find(name + "_outer_scale_denominator"))
                return refuse(RAD_E_FORMAT, "'" + name + "' has no '_amax' and "
                                            "'_outer_scale_denominator' beside its codes, which is "
                                            "the NVFP4 per-tensor form");
            SrcTensor pv = *p;
            pv.rad_dtype = RAD_FP4E2M1;
            pv.shape     = { E, N, K };
            return commit(push_view(std::move(pv)), sc);
        }
        SrcTensor sv = *sc;
        sv.rad_dtype = RAD_E8M0;
        return commit(p, push_view(std::move(sv)));
    }

    if (im == Import::Fp8Mx) {
        std::string base;
        if (!weight_base(name, &base)) return RAD_E_NOTFOUND;
        const SrcTensor* w = find(base + ".weight");
        if (!w) return RAD_E_NOTFOUND;
        const SrcTensor* e = find(base + ".scale");
        if (!e) {
            const SrcTensor* s = find(base + ".weight_scale_inv");
            if (!s) return RAD_E_NOTFOUND;
            if (s->rad_dtype == RAD_U8 && w->rad_dtype == RAD_F8E4M3) {
                /* The MX plane is an e8m0 exponent byte; read as plain U8 it would
                 * multiply by the exponent's integer (~127x) instead of 2^(s - 127). */
                SrcTensor x = *s;
                x.rad_dtype = RAD_E8M0;
                e = push_view(std::move(x));
            } else
                e = s;
        }
        if (e->rad_dtype != RAD_E8M0 || e->shape.size() != 2)
            return refuse(RAD_E_FORMAT, "'" + e->name + "' is not the e8m0 scale plane of '" +
                                        w->name + "'");
        if (w->rad_dtype == RAD_F8E4M3) {
            if (w->shape.size() != 2)
                return refuse(RAD_E_SHAPE, "'" + w->name + "' must be 2-D for an e8m0 scale plane");
            const bool blk = e->shape[0] == (w->shape[0] + 31) / 32 &&
                             e->shape[1] == (w->shape[1] + 31) / 32;
            const bool rowblk = e->shape[0] == w->shape[0] &&
                                e->shape[1] == (w->shape[1] + 31) / 32;
            if (!(blk || rowblk))
                return refuse(RAD_E_SHAPE, "'" + e->name + "' is not the e8m0 "
                                          "block plane or per-row 32-wide scale plane of '" +
                                          w->name + "'");
            return commit(w, e);
        }
        if (w->rad_dtype != RAD_I8 || w->shape.size() != 2 || w->shape[1] <= 0)
            return RAD_E_NOTFOUND;  /* a bf16/f32 tensor beside the imported ones reads stock */
        RAD_TRY(check_mxfp4_2d(w, e, RAD_E8M0, "e8m0 exponent plane"));
        return register_mxfp4(w, e, nullptr);
    }

    if (im == Import::ParoI5 || im == Import::ParoI4) {
        const bool i5 = im == Import::ParoI5;
        std::string base;
        if (!weight_base(name, &base)) return RAD_E_NOTFOUND;
        const SrcTensor* qw = find(base + ".qweight");
        if (!qw) return RAD_E_NOTFOUND;
        const SrcTensor* hi = i5 ? find(base + ".qweight_hi") : nullptr;
        const SrcTensor* sc = find(base + ".scales");
        const SrcTensor* qz = find(base + ".qzeros");
        const SrcTensor* qzh = i5 ? find(base + ".qzeros_hi") : nullptr;
        if ((i5 && (!hi || !qzh)) || !sc || !qz || qw->rad_dtype != RAD_I32 ||
            qz->rad_dtype != RAD_I32 || sc->rad_dtype != RAD_F16 || qw->shape.size() != 2 ||
            qz->shape.size() != 2 || sc->shape.size() != 2 ||
            (i5 && (hi->rad_dtype != RAD_I32 || qzh->rad_dtype != RAD_I32 ||
                    hi->shape.size() != 2 || qzh->shape.size() != 2)))
            return refuse(RAD_E_FORMAT, "'" + qw->name + "' lacks an int32 " +
                                        (i5 ? "qweight_hi, qzeros_hi, " : "") +
                                        "qzeros and an f16 scales beside it");
        int64_t N = 0;
        const int64_t K = qw->shape[0], G = sc->shape[0];
        if (K <= 0 || qw->shape[1] <= 0 || G <= 0 ||
            __builtin_mul_overflow(qw->shape[1], (int64_t)8, &N) || N <= 0 ||
            N % 32 || K % 128 || G > INT64_MAX / 128 || G * 128 != K || sc->shape[1] != N ||
            qz->shape[0] != G || qz->shape[1] != N / 8 ||
            (i5 && (hi->shape[0] != K || hi->shape[1] != N / 32 || qzh->shape[0] != G ||
                    qzh->shape[1] != N / 32)))
            return refuse(RAD_E_SHAPE, "'" + qw->name + "' planes do not fit a [" +
                                       std::to_string(N) + ", " + std::to_string(K) + "] weight");
        SrcTensor c = *qw;
        c.name = name;
        c.rad_dtype = i5 ? RAD_U5 : RAD_U4;
        c.shape = { N, K };
        c.pbits = i5 ? 5 : 4;
        c.aux[0] = hi; c.aux[1] = qz; c.aux[2] = qzh;
        return commit(push_view(std::move(c)), sc);
    }

    if (im == Import::QuarkMx || im == Import::ParoMx || im == Import::ParoM2) {
        const Mxfp4Desc desc = { RAD_U8, RAD_U8, "_scale", im == Import::ParoM2 };
        const SrcTensor* w = find(name);
        const SrcTensor* e = w ? find(name + desc.scale_suffix) : nullptr;
        if (!w || !e || w->rad_dtype != desc.code_dt) return RAD_E_NOTFOUND;
        RAD_TRY(check_mxfp4_2d(w, e, desc.scale_dt, "exponent plane"));
        const SrcTensor* mt = desc.need_meta ? find(name + "_meta") : nullptr;
        if (desc.need_meta && (!mt || mt->rad_dtype != RAD_U8 || mt->shape != e->shape))
            return refuse(RAD_E_FORMAT, "'" + w->name + "' has no [N, K/32] u8 '" + name +
                                        "_meta' beside its exponent plane, which the checkpoint's "
                                        "m2xfp4 grid stores the subgroup multipliers in");
        return register_mxfp4(w, e, mt);
    }

    if (im == Import::MistralMx) {
        /* Mistral's packed MXFP4 routed experts (the MistralLarge5 specification): `X.weight` U8
         * [N, K/2], codes along K, and `X.weight_scale` U8 [N, K/32], one e8m0 exponent per 32
         * consecutive K of a row. Every other tensor -- the BF16 trunk, its F32 `qscale_weight`
         * MX scales, the F32 router biases -- reads stock. */
        const SrcTensor* w = find(name);
        if (!w) return RAD_E_NOTFOUND;
        if (w->rad_dtype == RAD_F8E4M3 && name.ends_with(".weight") &&
            find(name.substr(0, name.size() - 6) + "qscale_weight"))
            return refuse(RAD_E_UNSUPPORTED, "'" + name + "' is e4m3 beside an MX qscale_weight "
                                             "(an MXFP8 trunk), which no kernel serves; this "
                                             "release form stores the trunk in BF16");
        if (w->rad_dtype != RAD_U8) return RAD_E_NOTFOUND;
        const SrcTensor* e = find(name + "_scale");
        if (!e)
            return refuse(RAD_E_FORMAT, "'" + name + "' is packed U8 with no '" + name +
                                        "_scale' e8m0 plane beside it");
        RAD_TRY(check_mxfp4_2d(w, e, RAD_U8, "e8m0 exponent plane"));
        if (kMistralMxfp4EvenLowNibble) return register_mxfp4(w, e, nullptr);
        /* The other order: RAD's fp4_e2m1 holds element 2j in the low nibble, so swap each byte's
         * nibbles into an owned copy (the whole tensor stays resident for the Checkpoint's life). */
        sliced_.push_back(*w);
        SrcTensor& c = sliced_.back();
        const uint8_t* src = static_cast<const uint8_t*>(w->data);
        c.owned_raw.resize((size_t)w->bytes);
        for (int64_t i = 0; i < w->bytes; ++i)
            c.owned_raw[(size_t)i] = (uint8_t)((src[i] >> 4) | (src[i] << 4));
        c.data = c.owned_raw.data();
        return register_mxfp4(&c, e, nullptr);
    }

    if (im == Import::ErnieMx) {
        const SrcTensor* w = find(name);
        if (!w) return RAD_E_NOTFOUND;
        if (w->rad_dtype == RAD_I8) {
            const SrcTensor* e = find(name + "_scale_inv");
            if (!e) return RAD_E_NOTFOUND;
            RAD_TRY(check_mxfp4_2d(w, e, RAD_E8M0, "e8m0 scale plane"));
            return register_mxfp4(w, e, nullptr);
        }
        if (w->rad_dtype == RAD_F8E4M3) {
            const SrcTensor* e = find(name + "_scale_inv");
            if (!e) return RAD_E_NOTFOUND;
            if (e->rad_dtype == RAD_BF16) return RAD_E_NOTFOUND; /* stock bf16 block scales */
            if (e->rad_dtype != RAD_F32)
                return refuse(RAD_E_FORMAT, "'" + e->name + "' is neither f32 nor bf16 block "
                                            "scales of '" + w->name + "'");
            if (w->shape.size() != 2 || e->shape.size() != 2 ||
                w->shape[0] <= 0 || w->shape[1] <= 0)
                return refuse(RAD_E_SHAPE, "'" + e->name + "' or '" + w->name +
                                           "' is not a non-empty 2D matrix");
            const int64_t want_r = (w->shape[0] + fp8_br_ - 1) / fp8_br_;
            const int64_t want_c = (w->shape[1] + fp8_bc_ - 1) / fp8_bc_;
            if (e->shape[0] != want_r || e->shape[1] != want_c)
                return refuse(RAD_E_SHAPE, "'" + e->name + "' is not the [" +
                                           std::to_string(want_r) + ", " + std::to_string(want_c) +
                                           "] block scale plane of '" + w->name + "'");
            const int64_t nsc = want_r * want_c;
            auto raw = std::make_unique<uint8_t[]>((size_t)nsc * 2);
            for (int64_t i = 0; i < nsc; ++i) {
                float v;
                std::memcpy(&v, (const uint8_t*)e->data + (size_t)i * 4, 4);
                if (!std::isfinite(v))
                    return refuse(RAD_E_FORMAT, "'" + e->name + "' holds a non-finite scale at "
                                                "element " + std::to_string(i));
                rad_store_f32(raw.get(), RAD_BF16, i, v);
                if (rad_load_f32(raw.get(), RAD_BF16, i) != v)
                    return refuse(RAD_E_FORMAT, "'" + e->name + "' holds F32 scale " +
                                                std::to_string(v) + " at element " +
                                                std::to_string(i) + ", which is not exact in bf16");
            }
            owned_bytes_ += (size_t)nsc * 2;
            owned_.push_back(std::move(raw));
            SrcTensor sv = *e;
            sv.rad_dtype = RAD_BF16;
            sv.data      = owned_.back().get();
            sv.bytes     = nsc * 2;
            return commit(w, push_view(std::move(sv)));
        }
        return RAD_E_NOTFOUND;
    }

    if (im == Import::CtInt4) {
        std::string base;
        const SrcTensor* pk = find(name + "_packed");
        if (!pk) return RAD_E_NOTFOUND;
        const SrcTensor* sc = find(name + "_scale");
        /* Stacked experts, `X.experts.<proj>_packed` int32 [E, N, K/8] beside `_scale` float
         * [E, N, K/group]: every expert is a symmetric matrix of the 2-D form below. The stack is
         * registered whole and read one expert at a time (import_expert). */
        if (pk->shape.size() == 3) {
            const std::string what = "'" + pk->name + "'";
            const int64_t X = pk->shape[0], N = pk->shape[1], K = pk->shape[2] * 8;
            if (pk->rad_dtype != RAD_I32 || ct_asym_ || find(name + "_zero_point"))
                return refuse(RAD_E_FORMAT, what + " is not a stack of symmetric int32 [E, N, K/8] "
                                                   "codes");
            if (X <= 0 || N <= 0 || K <= 0 || K % ct_group_)
                return refuse(RAD_E_SHAPE, what + " has " + std::to_string(K) + " columns, not "
                                           "whole groups of " + std::to_string(ct_group_));
            if (!sc || sc->shape.size() != 3 || sc->shape[0] != X || sc->shape[1] != N ||
                sc->shape[2] != K / ct_group_ || !is_float_dt(sc->rad_dtype))
                return refuse(RAD_E_FORMAT, what + " has no float [" + std::to_string(X) + ", " +
                                            std::to_string(N) + ", " +
                                            std::to_string(K / ct_group_) + "] '" + name +
                                            "_scale' beside it");
            SrcTensor c = *pk;
            c.rad_dtype = RAD_I4;
            c.shape = { X, N, K };
            c.ct_group = ct_group_;
            c.ct_zero = nullptr;
            return commit(push_view(std::move(c)), sc);
        }
        if (!weight_base(name, &base)) return RAD_E_NOTFOUND;
        const SrcTensor* zp = find(name + "_zero_point");
        const std::string what = "'" + pk->name + "'";
        if (pk->rad_dtype != RAD_I32 || pk->shape.size() != 2)
            return refuse(RAD_E_FORMAT, what + " is not an int32 [N, K/8] matrix");
        if (zp && !ct_asym_)
            return refuse(RAD_E_FORMAT, what + " has a zero point beside it, which its symmetric "
                                       "config does not state");
        if (!zp && ct_asym_)
            return refuse(RAD_E_FORMAT, what + " has no '" + name + "_zero_point' beside it, "
                                       "which its asymmetric config states");
        int64_t K = 0;
        const int64_t N = pk->shape[0];
        if (N <= 0 || pk->shape[1] <= 0 || ct_group_ <= 0 ||
            __builtin_mul_overflow(pk->shape[1], (int64_t)8, &K) || K <= 0 || K % ct_group_)
            return refuse(RAD_E_SHAPE, what + " has " + std::to_string(K) + " columns, not whole "
                                       "groups of " + std::to_string(ct_group_));
        if (!sc || sc->shape.size() != 2 || sc->shape[0] != N || sc->shape[1] != K / ct_group_ ||
            !is_float_dt(sc->rad_dtype))
            return refuse(RAD_E_FORMAT, what + " has no float [" + std::to_string(N) + ", " +
                                        std::to_string(K / ct_group_) + "] '" + name +
                                        "_scale' beside it");
        const int64_t G = K / ct_group_;
        if (zp && (zp->rad_dtype != RAD_I32 || zp->shape.size() != 2 ||
                   zp->shape[0] != (N + 7) / 8 || zp->shape[1] != G))
            return refuse(RAD_E_FORMAT, "'" + zp->name + "' is not the int32 [" +
                                        std::to_string((N + 7) / 8) + ", " + std::to_string(G) +
                                        "] zero points of " + what + ", packed along its rows");
        RAD_TRY(check_in_order_gidx(find(name + "_g_idx"), K, ct_group_, /*allow_i64=*/true));
        if (!verify_weight_shape_2d(find(name + "_shape"), N, K, why)) return RAD_E_SHAPE;
        SrcTensor c = *pk;
        c.rad_dtype = zp ? RAD_U4 : RAD_I4;
        c.shape = { N, K };
        c.ct_group = ct_group_;
        c.ct_zero = zp;
        return commit(push_view(std::move(c)), sc);
    }

    if (im == Import::ModelOpt || im == Import::Nvfp4) {
        const Nvfp4Desc& dsc = (im == Import::ModelOpt) ? kModelOptNvfp4 : kCtNvfp4;
        std::string base;
        const SrcTensor* p = nullptr;
        if (!dsc.codes_suffix) {
            p = find(name);
            if (!p || p->rad_dtype != RAD_U8) return RAD_E_NOTFOUND;
            if (!weight_base(name, &base) || p->shape.size() != 2)
                return refuse(RAD_E_FORMAT, "'" + name + "' is a U8 tensor and not the [N, K/2] "
                                            "codes of a " + std::string(dsc.label) + " linear");
        } else {
            if (!weight_base(name, &base)) return RAD_E_NOTFOUND;
            p = find(base + dsc.codes_suffix);
            if (!p) return RAD_E_NOTFOUND;
            if (p->rad_dtype != RAD_U8 || p->shape.size() != 2)
                return refuse(RAD_E_FORMAT, "'" + p->name + "' is not the U8 [N, K/2] packed "
                                            "tensor the NVFP4 form ships beside its scales");
        }
        const SrcTensor* s = find(base + dsc.scale_suffix);
        const SrcTensor* g = find(base + dsc.global_suffix);
        const int64_t N = p->shape[0], K = p->shape[1] * 2;
        if (N <= 0 || p->shape[1] <= 0 || K % 16)
            return refuse(RAD_E_SHAPE, "'" + p->name + "' packs " + std::to_string(K) +
                                       " columns of K, which the 16-wide e4m3 scale does not "
                                       "divide");
        if (!s || s->rad_dtype != RAD_F8E4M3 || s->shape.size() != 2 ||
            s->shape[0] != N || s->shape[1] != K / 16)
            return refuse(RAD_E_FORMAT, "'" + name + "' has no e4m3 [" + std::to_string(N) + ", " +
                                        std::to_string(K / 16) + "] weight_scale beside its "
                                        "packed codes, which is " + std::string(dsc.label));
        if (!g || g->rad_dtype != RAD_F32 || g->bytes != 4)
            return refuse(RAD_E_FORMAT, "'" + name + "' has no single f32 " +
                                        std::string(dsc.global_suffix + 1) +
                                        " beside its packed codes, which is " +
                                        std::string(dsc.label));
        if (dsc.check_shape && !verify_weight_shape_2d(find(base + ".weight_shape"), N, K, why))
            return RAD_E_SHAPE;
        float gs;
        std::memcpy(&gs, g->data, 4);
        if (!(gs > 0.0f) || !std::isfinite(gs))
            return refuse(RAD_E_FORMAT, "'" + g->name + "' is not a usable f32 " +
                                        std::string(dsc.divide_global ? "divisor: " : "multiplier: ") +
                                        std::to_string(gs));
        const int64_t nsc = N * (K / 16);
        auto raw = std::make_unique<uint8_t[]>((size_t)nsc * 4);
        float* tab = reinterpret_cast<float*>(raw.get());
        const uint8_t* sb = (const uint8_t*)s->data;
        for (int64_t i = 0; i < nsc; ++i) {
            const float sv = rad_fp8e4m3_to_f32(sb[(size_t)i]);
            tab[i] = dsc.divide_global ? (sv / gs) : (sv * gs);
            if (!std::isfinite(tab[i]))
                return refuse(RAD_E_FORMAT, "'" + s->name + "' holds a scale that is not finite "
                                            "at element " + std::to_string(i));
        }
        owned_bytes_ += (size_t)nsc * 4;
        owned_.push_back(std::move(raw));
        SrcTensor sv = *s;
        sv.rad_dtype = RAD_F32;
        sv.data      = owned_.back().get();
        sv.bytes     = nsc * 4;
        SrcTensor pv = *p;
        pv.rad_dtype = RAD_FP4E2M1;
        pv.shape     = { N, K };
        return commit(push_view(std::move(pv)), push_view(std::move(sv)));
    }

    /* GPTQ-packed: `X.weight` ships as X.qweight, X.scales, X.qzeros and optionally X.g_idx. */
    std::string base;
    if (!weight_base(name, &base)) return RAD_E_NOTFOUND;
    const SrcTensor* qw = find(base + ".qweight");
    if (!qw) return RAD_E_NOTFOUND;
    const SrcTensor* sc = find(base + ".scales");
    const SrcTensor* qz = find(base + ".qzeros");
    const std::string what = "'" + qw->name + "'";
    if (qw->rad_dtype != RAD_I32 || qw->shape.size() != 2)
        return refuse(RAD_E_FORMAT, what + " is not an int32 [K*bits/32, N] matrix");
    if (!sc || sc->shape.size() != 2 || !is_float_dt(sc->rad_dtype))
        return refuse(RAD_E_FORMAT, what + " has no float [groups, N] '" + base + ".scales' beside it");
    if (!qz || qz->rad_dtype != RAD_I32 || qz->shape.size() != 2)
        return refuse(RAD_E_FORMAT, what + " has no int32 '" + base + ".qzeros' beside it");
    const int64_t N = qw->shape[1];
    int64_t qz_bits = 0;
    const int64_t bits = N > 0 && qz->shape[1] > 0 &&
                         !__builtin_mul_overflow(qz->shape[1], (int64_t)32, &qz_bits) &&
                         qz_bits % N == 0 ? qz_bits / N : 0;
    if (bits != 4 && bits != 8)
        return refuse(RAD_E_UNSUPPORTED, what + " packs " + std::to_string(bits) + "-bit codes "
                                         "(from its qzeros' width); 4 and 8 are read");
    int64_t K = 0;
    if (qw->shape[0] <= 0 || __builtin_mul_overflow(qw->shape[0], (int64_t)(32 / bits), &K) ||
        K <= 0)
        return refuse(RAD_E_SHAPE, what + " has invalid row extent " +
                                   std::to_string(qw->shape[0]));
    const int64_t G = sc->shape[0];
    if (sc->shape[1] != N || G <= 0 || K % G)
        return refuse(RAD_E_SHAPE, "'" + sc->name + "' is not a [groups, " + std::to_string(N) +
                                   "] scale tensor for " + std::to_string(K) + " columns");
    const int64_t group = K / G;
    if (group <= 0 || K % 128 || group % 128)
        return refuse(RAD_E_UNSUPPORTED, what + " has groups of " + std::to_string(group) +
                                         " columns; the imported form scales a 128 of K, so the "
                                         "group must be a multiple of 128");
    if (qz->shape[0] != G)
        return refuse(RAD_E_SHAPE, "'" + qz->name + "' has " + std::to_string(qz->shape[0]) +
                                   " rows for " + std::to_string(G) + " groups");
    const uint32_t zero = bits == 4 ? 0x77777777u : 0x7f7f7f7fu;
    for (int64_t i = 0; i < qz->numel(); ++i) {
        uint32_t v;
        std::memcpy(&v, (const uint8_t*)qz->data + i * 4, 4);
        if (v != zero)
            return refuse(RAD_E_UNSUPPORTED, "'" + qz->name + "' holds a zero point other than "
                                             "the symmetric one; an asymmetric weight is not read");
    }
    RAD_TRY(check_in_order_gidx(find(base + ".g_idx"), K, group, /*allow_i64=*/false));
    SrcTensor c = *qw;
    c.rad_dtype = bits == 4 ? RAD_I4 : RAD_I8;
    c.shape = { N, K };
    c.gptq_bits = (int32_t)bits;
    c.gptq_group = group;
    return commit(push_view(std::move(c)), sc);
}

const SrcTensor* Checkpoint::import_meta(const std::string& name) const {
    auto it = imported_meta_.find(name);
    return it == imported_meta_.end() ? nullptr : it->second;
}

int Checkpoint::import_expert(const std::string& name, int index, const SrcTensor** codes,
                              const SrcTensor** scale, const SrcTensor** level, std::string* why) {
    auto refuse = [&](int rc, std::string m) {
        if (why) *why = std::move(m);
        return rc;
    };
    if (level) *level = nullptr;
    if (imports_at(name) == Import::CtInt4) {
        const SrcTensor *C = nullptr, *S = nullptr;
        std::string w;
        const int rc = import_piece(name, &C, &S, &w);
        if (rc != RAD_OK) return refuse(rc, w);
        if (C->shape.size() != 3) return RAD_E_NOTFOUND;
        const SrcTensor* ce = slice(*C, index, name.c_str());
        const SrcTensor* se = slice(*S, index, name.c_str());
        if (!ce || !se)
            return refuse(RAD_E_SHAPE, "expert " + std::to_string(index) + " of '" + name +
                                       "' cannot be sliced");
        *codes = ce;
        *scale = se;
        return RAD_OK;
    }
    if (imports_at(name) != Import::PerTensor) return RAD_E_NOTFOUND;
    const auto form = per_tensor_form_.find(name);
    if (form == per_tensor_form_.end()) return RAD_E_NOTFOUND;
    const SrcTensor *C = nullptr, *S = nullptr;
    std::string w;
    const int rc = import_piece(name, &C, &S, &w);
    if (rc != RAD_OK) return refuse(rc, w);
    if (index < 0 || index >= C->shape[0])
        return refuse(RAD_E_SHAPE, "expert " + std::to_string(index) + " of '" + name + "', which "
                                   "holds " + std::to_string(C->shape[0]));
    const SrcTensor* ce = slice(*C, index, name.c_str());
    const SrcTensor* se = slice(*S, index, name.c_str());
    if (!ce || !se) return refuse(RAD_E_SHAPE, "expert " + std::to_string(index) + " of '" + name +
                                               "' cannot be sliced");
    const bool nv = form->second == "nvfp4";
    /* A NaN scale is refused, not read: e4m3's NaN is 0x7f or 0xff, ue8m0's is 0xff. */
    const uint8_t* sb = (const uint8_t*)se->data;
    for (int64_t i = 0; i < se->numel(); ++i) {
        const bool nan = nv ? (sb[i] & 0x7fu) == 0x7fu : sb[i] == 0xffu;
        if (nan)
            return refuse(RAD_E_FORMAT, "'" + name + "' expert " + std::to_string(index) +
                                        " holds a NaN scale at element " + std::to_string(i));
    }
    *codes = ce;
    *scale = se;
    if (!nv) return RAD_OK;

    /* NVFP4's level: the expert's amax over the file's one divisor, one f32 in owned storage. */
    const SrcTensor* am = find(name + "_amax");
    const SrcTensor* dn = find(name + "_outer_scale_denominator");
    if (!am || !am->data || am->rad_dtype != RAD_F32 ||
        index < 0 || am->bytes < (int64_t)(index + 1) * 4)
        return refuse(RAD_E_FORMAT, "'" + name + "_amax' is missing, wrong dtype, or too short");
    if (!dn || !dn->data || dn->rad_dtype != RAD_F32 || dn->bytes < 4)
        return refuse(RAD_E_FORMAT, "'" + name + "_outer_scale_denominator' is missing, wrong dtype, or too short");
    float a = 0.0f, d = 0.0f;
    std::memcpy(&a, (const uint8_t*)am->data + (size_t)index * 4, 4);
    std::memcpy(&d, dn->data, 4);
    if (!(d > 0.0f) || !std::isfinite(d))
        return refuse(RAD_E_FORMAT, "'" + dn->name + "' is not a usable f32 divisor: " +
                                    std::to_string(d));
    if (!(a >= 0.0f) || !std::isfinite(a))
        return refuse(RAD_E_FORMAT, "'" + am->name + "' holds a NaN, negative or infinite amax at "
                                    "expert " + std::to_string(index));
    const float lv = a / d;
    if (!std::isfinite(lv))
        return refuse(RAD_E_FORMAT, "'" + name + "' expert " + std::to_string(index) + " has a "
                                    "level that is not finite");
    owned_bytes_ += 4;
    owned_.push_back(std::make_unique<uint8_t[]>(4));
    std::memcpy(owned_.back().get(), &lv, 4);
    SrcTensor lt;
    lt.name      = name + "[" + std::to_string(index) + "].level";
    lt.rad_dtype = RAD_F32;
    lt.shape     = { 1 };
    lt.data      = owned_.back().get();
    lt.bytes     = 4;
    sliced_.push_back(std::move(lt));
    if (level) *level = &sliced_.back();
    return RAD_OK;
}

int Checkpoint::open(const std::string& path) {
    path_ = path;
    const bool gguf = path.size() > 5 && path.compare(path.size() - 5, 5, ".gguf") == 0;
    dir_ = path;
    const size_t slash = path.find_last_of('/');
    auto ends = [&](const char* s) {
        const size_t n = std::strlen(s);
        return path.size() > n && path.compare(path.size() - n, n, s) == 0;
    };
    const bool torch = ends(".pth") || ends(".pt");
    const bool is_file = gguf || torch || ends(".safetensors") || ends("index.json");
    if (is_file) dir_ = slash == std::string::npos ? "." : path.substr(0, slash);
    /* A lone torch.save file: image filter checkpoints (ESRGAN, RealPLKSR, DAT, U^2-Net). */
    if (torch) {
        TorchZipFile probe;
        std::string why;
        if (probe.open(path, &why) < 0) {
            RAD_ERR("%s: %s", path.c_str(), why.c_str());
            return RAD_E_FORMAT;
        }
        std::vector<std::string> names;
        for (const TorchTensor& t : probe.tensors()) names.push_back(t.name);
        if (dat_names(names)) return open_dat(true);
        if (realplksr_names(names)) return open_realplksr(true);
        if (u2net_names(names)) return open_u2net(true);
        if (!esrgan_names(names)) {
            RAD_ERR("%s: a torch.save file is read only as an image filter (ESRGAN's RRDBNet, "
                    "RealPLKSR, DAT or U^2-Net), and this one is none of them", path.c_str());
            return RAD_E_UNSUPPORTED;
        }
        return open_esrgan(true);
    }
    return gguf ? open_gguf(path) : open_safetensors(path);
}

int Checkpoint::add_draft(const std::string& dir, const std::string& prefix) {
    if (kind_ == None) {
        kind_ = SafeT;
        path_ = dir;
    }
    /* A GGUF target takes the drafter as a safetensors one does: the drafter's shards join the
     * namespace under `prefix` beside the GGUF's tensors, each read by its own dtype (ckpt_resolve
     * looks at the tensor, not at the checkpoint's format), and its config.json keys join the
     * GGUF's metadata under `prefix`. The target's tensors and keys are left as they are. */
    const std::string mprefix = prefix.empty() || prefix.back() != '.'
                                ? prefix : prefix.substr(0, prefix.size() - 1);
    /* Inkling 2 ships its own DSpark drafter inside the release: `mtp.safetensors` beside the
     * model's shards, its geometry the `mtp_config` object of the model's own config.json. That
     * drafter is not served (arch/inkling2 serves a DFlash2 drafter), and reading the directory as
     * a drafter repository would merge the target's config and shards a second time, so it is
     * refused by name. */
    if (path_exists(dir + "/mtp.safetensors")) {
        Json j;
        std::string why;
        const int rc = read_checkpoint_json(dir + "/config.json", &j, &why);
        if (rc != RAD_OK && rc != RAD_E_NOTFOUND) {
            RAD_ERR("%s/config.json: %s", dir.c_str(), why.c_str());
            return rc;
        }
        if (rc == RAD_OK && j.is_object() && j.contains("mtp_config") &&
            j["mtp_config"].is_object()) {
            RAD_ERR("%s is Inkling 2's release with its DSpark drafter (mtp.safetensors, "
                    "config.json's mtp_config), which is not served; pass incoai's "
                    "Inkling-2-Mini-DFlash2 directory as --draft-model "
                    "(data/recipes/inkling2-mini-iq4r-v4.recipe)", dir.c_str());
            return RAD_E_UNSUPPORTED;
        }
    }
    RAD_TRY(meta_merge_config_json(dir, mprefix, &meta_));
    {
        std::vector<std::string> shards;
        std::unordered_map<std::string, std::string> owner;
        RAD_TRY(shard_list(dir, dir + "/model.safetensors.index.json", false, &shards, &owner));
        for (const auto& sh : shards)
            RAD_TRY(add_shard(sh, prefix, owner.empty() ? nullptr : &owner));
    }
    /* The drafter's own quantisation. One is read: ModelOpt's NVFP4 in groups of 16 (LiLiCorr
     * ships `modelopt_fp4` / `W4A16_NVFP4`: NVFP4 weights, bf16 activations, which a recipe rule
     * decodes like the target's NVFP4). Its names take that form (imports_at); anything else
     * quantised is refused by name rather than read as plain tensors. */
    const std::string dq = prefix + "quantization_config.";
    auto qd = [&](const char* k) {
        const char* v = meta_.get(dq + k);
        return v ? std::string(v) : std::string();
    };
    const std::string qm = qd("quant_method");
    if (!qm.empty()) {
        const std::string qa = qd("quant_algo"), gs = qd("group_size");
        const bool modelopt = qm == "modelopt" || qm == "modelopt_fp4";
        if (!modelopt || (qa != "NVFP4" && qa != "W4A16_NVFP4") || (!gs.empty() && gs != "16")) {
            RAD_ERR("drafter %s: quantization_config %s / %s (group %s) is not one this reads; "
                    "ModelOpt's NVFP4 in groups of 16 is", dir.c_str(), qm.c_str(), qa.c_str(),
                    gs.empty() ? "unstated" : gs.c_str());
            return RAD_E_UNSUPPORTED;
        }
        if (import_ != Import::None && import_ != Import::ModelOpt) {
            RAD_ERR("drafter %s: an NVFP4 drafter beside a target imported in another form is not "
                    "read", dir.c_str());
            return RAD_E_UNSUPPORTED;
        }
        draft_import_ = Import::ModelOpt;
        draft_prefix_ = prefix;
        /* As the target's: the tool's config is provenance, not a served format. */
        for (std::string& k : meta_.keys)
            if (k.starts_with(dq)) k = prefix + "imported_" + k.substr(prefix.size());
    }
    meta_.finish();
    return RAD_OK;
}

/* PEFT/ComfyUI exports wrap HF module paths in the name of the net the adapter trained:
 * longest-first so "model.diffusion_model." wins over "diffusion_model." etc. */
static const char* const kLoraPrefixes[] = {
    "model.diffusion_model.", "base_model.model.", "diffusion_model.", "transformer.", "unet."
};
/* Component prefixes in Checkpoint::open_diffusers / SGM tried when a stripped name is absent. */
static const char* const kLoraCkptPrefixes[] = {
    "transformer.", "model.diffusion_model.", "diffusion_model.", "unet."
};

static std::string underscored_lora(std::string s) {
    for (char& c : s)
        if (c == '.') c = '_';
    return s;
}

/* One `modules` rule of the map: the module pattern split at its single `*`, and the target
 * patterns into which the matched run is substituted, in B-row order. */
struct LoraRule {
    bool                     star = false;
    std::string              pre, suf;
    std::vector<std::string> targets;
    bool match(const std::string& m, std::string* tok) const {
        if (!star) {
            if (m != pre) return false;
            tok->clear();
            return true;
        }
        if (m.size() < pre.size() + suf.size() || m.compare(0, pre.size(), pre) != 0) return false;
        if (m.compare(m.size() - suf.size(), suf.size(), suf) != 0) return false;
        *tok = m.substr(pre.size(), m.size() - pre.size() - suf.size());
        return !tok->empty();
    }
};

/* Read the map file: {"strip": [...], "modules": {"<pat>": ["<t>", ...], ...}}. The module
 * order is preserved (the DOM keeps insertion order), so the first rule whose
 * pattern matches a module wins. */
static int lora_map_read(const std::string& file, std::vector<std::string>* strip,
                         std::vector<LoraRule>* rules) {
    Json j;
    std::string why;
    const int rc = read_checkpoint_json(file, &j, &why);
    if (rc == RAD_E_NOTFOUND) {
        RAD_ERR("lora: --lora-map %s cannot be read", file.c_str());
        return RAD_E_NOTFOUND;
    }
    if (rc != RAD_OK) {
        RAD_ERR("lora: --lora-map %s: %s", file.c_str(), why.c_str());
        return rc;
    }
    if (!j.is_object()) { RAD_ERR("lora: --lora-map %s is not a JSON object", file.c_str());
                          return RAD_E_FORMAT; }
    if (j.contains("strip")) {
        if (!j["strip"].is_array()) { RAD_ERR("lora: --lora-map 'strip' is not a list");
                                      return RAD_E_FORMAT; }
        for (const auto& s : j["strip"]) {
            if (!s.is_string()) { RAD_ERR("lora: --lora-map 'strip' holds a non-string");
                                  return RAD_E_FORMAT; }
            strip->push_back(s.get<std::string>());
        }
    }
    if (!j.contains("modules") || !j["modules"].is_object()) {
        RAD_ERR("lora: --lora-map %s has no 'modules' object", file.c_str());
        return RAD_E_FORMAT;
    }
    for (const auto& [pat, t] : j["modules"].items()) {
        if (!t.is_array() || t.empty()) {
            RAD_ERR("lora: --lora-map rule '%s' is not a non-empty list", pat.c_str());
            return RAD_E_FORMAT;
        }
        const size_t star = pat.find('*');
        LoraRule r;
        r.star = star != std::string::npos;
        r.pre  = r.star ? pat.substr(0, star) : pat;
        r.suf  = r.star ? pat.substr(star + 1) : "";
        for (const auto& x : t) {
            if (!x.is_string()) {
                RAD_ERR("lora: --lora-map rule '%s' holds a non-string target", pat.c_str());
                return RAD_E_FORMAT;
            }
            r.targets.push_back(x.get<std::string>());
        }
        rules->push_back(std::move(r));
    }
    return RAD_OK;
}

int Checkpoint::add_lora(const std::string& path, double strength,
                         std::vector<std::string>* merged, const std::string* map_json) {
    if (kind_ != SafeT) {
        RAD_ERR("lora: an adapter merges into a safetensors source; %s is not one", path_.c_str());
        return RAD_E_UNSUPPORTED;
    }
    if (import_ != Import::None) {
        RAD_ERR("lora: this checkpoint ships its weights packed by a quantiser; an adapter merges "
                "into the plain tensors its training saw, not into the codes");
        return RAD_E_UNSUPPORTED;
    }
    std::vector<std::string> files;
    std::error_code ec;
    if (std::filesystem::is_directory(path, ec)) {
        for (const auto& e : std::filesystem::directory_iterator(path, ec))
            if (e.path().extension() == ".safetensors") files.push_back(e.path().string());
        std::sort(files.begin(), files.end());
    } else
        files.push_back(path);
    if (files.empty()) {
        RAD_ERR("lora: %s holds no .safetensors file", path.c_str());
        return RAD_E_NOTFOUND;
    }

    /* The module lookup strips wrapper prefixes: the map's first, then the builtin ones. */
    std::vector<std::string> strips;
    std::vector<LoraRule>    rules;
    if (map_json && lora_map_read(*map_json, &strips, &rules) < 0) return RAD_E_FORMAT;
    for (const char* pre : kLoraPrefixes) strips.push_back(pre);

    /* PEFT's adapter_config.json beside the adapter. Its `target_parameters` (LoRA on a stacked
     * expert parameter) list the parameters, and the safetensors names only their parent module.
     * Its `lora_alpha` (with `r`, `use_rslora`, `rank_pattern`, `alpha_pattern`) states the scale
     * as the runtime loader reads it (lora::read_adapter_scaling), so a merged adapter runs at the
     * scale a served one does. */
    std::vector<std::string> tparams;
    lora::AdapterScaling cfg_scaling;
    bool has_cfg_scaling = false;
    {
        const std::filesystem::path dir = std::filesystem::is_directory(path, ec)
                                              ? std::filesystem::path(path)
                                              : std::filesystem::path(path).parent_path();
        const std::string cfg = (dir / "adapter_config.json").string();
        if (std::filesystem::exists(cfg, ec)) {
            Json j;
            std::string why;
            if (read_checkpoint_json(cfg, &j, &why) != RAD_OK || !j.is_object()) {
                RAD_ERR("lora: %s: %s", cfg.c_str(), why.empty() ? "not a JSON object" : why.c_str());
                return RAD_E_FORMAT;
            }
            if (j.contains("target_parameters") && j["target_parameters"].is_array())
                for (const auto& t : j["target_parameters"])
                    if (t.is_string()) tparams.push_back(t.get<std::string>());
            if (j.contains("lora_alpha")) {
                if (lora::read_adapter_scaling(j, cfg, &cfg_scaling, &why) != RAD_OK) {
                    RAD_ERR("lora: %s", why.c_str());
                    return RAD_E_FORMAT;
                }
                has_cfg_scaling = true;
                RAD_INFO("lora     %s: lora_alpha %g, r %lld%s%s from adapter_config.json",
                         path.c_str(), cfg_scaling.alpha, (long long)cfg_scaling.r,
                         cfg_scaling.rslora ? ", rsLoRA (alpha / sqrt(r))" : "",
                         cfg_scaling.rank_pattern.empty() && cfg_scaling.alpha_pattern.empty()
                             ? "" : ", with rank_pattern / alpha_pattern");
            }
        }
    }

    /* One pair's A/B/alpha, by module; `module` keeps the wrapper prefix, so the lookup below
     * strips it. */
    struct Pair { std::string module; const StTensor *a = nullptr, *b = nullptr, *al = nullptr; };
    struct StagedPatch { size_t tensor_idx; LoraPatch patch; };

    std::vector<std::unique_ptr<SafeTensorsFile>> opened;
    std::vector<StagedPatch> staged;
    std::vector<std::string> staged_merged;

    bool kohya_built = false;
    std::unordered_map<std::string, const SrcTensor*> kohya_map;
    auto get_kohya_map = [&]() -> const std::unordered_map<std::string, const SrcTensor*>& {
        if (!kohya_built) {
            kohya_built = true;
            auto insert_key = [&](const std::string& k, const SrcTensor* st) {
                auto [it, ins] = kohya_map.emplace(k, st);
                if (!ins && it->second != st) it->second = nullptr; /* ambiguous */
            };
            for (const SrcTensor& st : tensors_) {
                if (st.name.size() <= 7 || !std::string_view(st.name).ends_with(".weight"))
                    continue;
                const std::string stem = st.name.substr(0, st.name.size() - 7);
                insert_key(underscored_lora(stem), &st);
                for (const char* pre : kLoraCkptPrefixes) {
                    const size_t plen = std::strlen(pre);
                    if (stem.size() > plen && stem.compare(0, plen, pre) == 0) {
                        insert_key(underscored_lora(stem.substr(plen)), &st);
                        break;
                    }
                }
            }
        }
        return kohya_map;
    };

    int n_merged = 0;
    for (const std::string& f : files) {
        auto st = std::make_unique<SafeTensorsFile>();
        if (st->open(f) != RAD_OK) return RAD_E_FORMAT;
        std::vector<Pair> pairs;
        std::map<std::string, size_t> by_module;
        auto get_pair = [&](std::string mod) -> Pair& {
            auto [it, ins] = by_module.emplace(mod, pairs.size());
            if (ins) {
                Pair p;
                p.module = std::move(mod);
                pairs.push_back(std::move(p));
            }
            return pairs[it->second];
        };
        auto match_suf = [](std::string_view name, std::string_view suf, std::string* mod) {
            if (name.size() > suf.size() && name.ends_with(suf)) {
                mod->assign(name.substr(0, name.size() - suf.size()));
                return true;
            }
            return false;
        };
        auto assign_slot = [&](std::string mod, const StTensor* Pair::*slot,
                               const StTensor& t, const char* what) -> int {
            Pair& p = get_pair(std::move(mod));
            if (p.*slot) {
                RAD_ERR("lora: '%s' has duplicate %s tensors", p.module.c_str(), what);
                return RAD_E_FORMAT;
            }
            p.*slot = &t;
            return RAD_OK;
        };
        for (const StTensor& t : st->tensors()) {
            const std::string_view nm(t.name);
            for (const std::string_view dora :
                 { std::string_view(".dora.scalar"),
                   std::string_view(".dora_scale"),
                   std::string_view(".lora_magnitude_vector.default.weight"),
                   std::string_view(".lora_magnitude_vector.weight"),
                   std::string_view(".lora_magnitude_vector") }) {
                if (nm.size() > dora.size() && nm.ends_with(dora)) {
                    RAD_ERR("lora: '%s' is a DoRA adapter; only plain LoRA merges (a magnitude vector "
                            "has no place in a weight merge)", t.name.c_str());
                    return RAD_E_UNSUPPORTED;
                }
            }
            std::string mod;
            if (match_suf(nm, ".lora_A.default.weight", &mod) ||
                match_suf(nm, ".lora_A.weight", &mod) ||
                match_suf(nm, ".lora_down.weight", &mod) ||
                match_suf(nm, ".lora_A", &mod)) {
                RAD_TRY(assign_slot(std::move(mod), &Pair::a, t, "A/down"));
            } else if (match_suf(nm, ".lora_B.default.weight", &mod) ||
                       match_suf(nm, ".lora_B.weight", &mod) ||
                       match_suf(nm, ".lora_up.weight", &mod) ||
                       match_suf(nm, ".lora_B", &mod)) {
                RAD_TRY(assign_slot(std::move(mod), &Pair::b, t, "B/up"));
            } else if (match_suf(nm, ".alpha", &mod) || match_suf(nm, ".lora_alpha", &mod)) {
                RAD_TRY(assign_slot(std::move(mod), &Pair::al, t, "alpha"));
            }
        }
        bool any_ab = false;
        for (const Pair& p : pairs)
            if (p.a || p.b) { any_ab = true; break; }
        if (!any_ab) {
            RAD_ERR("lora: %s holds no .lora_A.weight / .lora_A / .lora_down.weight tensors",
                    f.c_str());
            return RAD_E_NOTFOUND;
        }
        /* Single-file adapters without per-module .alpha tensors (e.g. pilot_lora_v1) carry one
         * scalar `alpha` in safetensors __metadata__ (a string per the safetensors spec). */
        bool has_file_alpha = false;
        double file_alpha = 0.0;
        if (!st->metadata().empty()) {
            bool over = false, deep = false;
            Json mj = Json::parse_container(st->metadata(), &over, &deep);
            if (!over && !deep && mj.is_object() && mj.contains("alpha")) {
                const Json& av = mj["alpha"];
                if (av.is_number()) {
                    file_alpha = av.get<double>();
                    has_file_alpha = std::isfinite(file_alpha);
                } else if (av.is_string()) {
                    const std::string s = av.get<std::string>();
                    char* end = nullptr;
                    const double v = std::strtod(s.c_str(), &end);
                    if (end != s.c_str() && *end == '\0' && std::isfinite(v)) {
                        file_alpha = v;
                        has_file_alpha = true;
                    }
                }
                if (!has_file_alpha) {
                    RAD_ERR("lora: %s __metadata__.alpha is not a finite number", f.c_str());
                    return RAD_E_FORMAT;
                }
            }
        }
        /* One pair's scale at its tensors' rank r. adapter_config.json's rules when it states
         * lora_alpha, which a `.alpha` tensor or __metadata__.alpha must then agree with; else
         * the `.alpha` tensor, else __metadata__.alpha, over r; else 1. Times the strength.
         * `param` is the parameter's own ".name" when the config lists it in target_parameters
         * (PEFT matches the patterns against the parameter's full name then), else "". */
        auto pair_scale = [&](const Pair& p, int64_t r, const std::string& param,
                              float* scale) -> int {
            *scale = (float)strength;
            if (p.al) {
                const int64_t n_el = p.al->shape.empty() ? 1 : p.al->numel();
                if (n_el != 1 || !p.al->data ||
                    (p.al->dtype != RAD_F32 && p.al->dtype != RAD_BF16 && p.al->dtype != RAD_F16)) {
                    RAD_ERR("lora: '%s.alpha' is not a single number", p.module.c_str());
                    return RAD_E_FORMAT;
                }
            }
            if (!has_cfg_scaling) {
                if (p.al)
                    *scale *= rad_load_f32(p.al->data, p.al->dtype, 0) / (float)r;
                else if (has_file_alpha)
                    *scale *= (float)(file_alpha / (double)r);
                if (!std::isfinite(*scale)) {
                    RAD_ERR("lora: module %s: non-finite f32 scale at rank %lld (strength %g)",
                            p.module.c_str(), (long long)r, strength);
                    return RAD_E_FORMAT;
                }
                return RAD_OK;
            }
            /* The module as the runtime loader names it: the first base_model.model. removed. */
            std::string mod = p.module;
            if (const size_t at = mod.find("base_model.model."); at != std::string::npos)
                mod.erase(at, 17);
            mod += param;
            const int64_t cr = cfg_scaling.rank_of(mod);
            const double  ca = cfg_scaling.alpha_of(mod);
            if (cr != r) {
                RAD_ERR("lora: '%s' has rank %lld, but adapter_config.json states %lld "
                        "(r / rank_pattern)", p.module.c_str(), (long long)r, (long long)cr);
                return RAD_E_FORMAT;
            }
            /* The config's alpha as the stated one is stored (bf16 / f16 / f32), so an alpha that
             * only rounds differently is not a disagreement. */
            const uint32_t sdt = p.al ? p.al->dtype : (uint32_t)RAD_F32;
            uint8_t cb[4];
            rad_store_f32(cb, sdt, 0, (float)ca);
            const float stated = p.al ? rad_load_f32(p.al->data, p.al->dtype, 0)
                                      : (float)file_alpha;
            if ((p.al || has_file_alpha) && rad_load_f32(cb, sdt, 0) != stated) {
                RAD_ERR("lora: '%s' states alpha %g in %s but %g in adapter_config.json; which "
                        "one the adapter was trained at is not known; correct or remove the wrong one",
                        p.module.c_str(), (double)stated,
                        p.al ? "its .alpha tensor" : "__metadata__", ca);
                return RAD_E_FORMAT;
            }
            *scale *= (float)cfg_scaling.scale(ca, r);
            if (!std::isfinite(*scale)) {
                RAD_ERR("lora: module %s: alpha %g over rank %lld is no finite f32 scale "
                        "(at strength %g)", p.module.c_str(), ca, (long long)r, strength);
                return RAD_E_FORMAT;
            }
            return RAD_OK;
        };
        for (Pair& p : pairs) {
            if (!p.a && !p.b) continue;
            if (!p.b) {
                RAD_ERR("lora: '%s' ships its A but no B", p.module.c_str());
                return RAD_E_FORMAT;
            }
            if (!p.a) {
                RAD_ERR("lora: '%s' ships its B but no A", p.module.c_str());
                return RAD_E_FORMAT;
            }
            /* The targets: `<module>.weight`, else the same with a wrapper prefix stripped, else
             * a checkpoint component prefix prepended to the stripped name, else the tensors the
             * first map rule matches, else Kohya `lora_unet_` fallback. */
            std::string norm = p.module;
            for (const std::string& s : strips)
                if (norm.size() > s.size() && norm.compare(0, s.size(), s) == 0) {
                    norm.erase(0, s.size());
                    break;
                }
            std::string norm2 = norm;
            for (const char* s : kLoraPrefixes) {
                const size_t sl = std::strlen(s);
                if (norm2.size() > sl && norm2.compare(0, sl, s) == 0) {
                    norm2.erase(0, sl);
                    break;
                }
            }
            std::vector<const SrcTensor*> tg;
            auto find_stem = [&](const std::string& stem) -> const SrcTensor* {
                if (const SrcTensor* W = find(stem + ".weight")) return W;
                for (const char* pre : kLoraCkptPrefixes)
                    if (const SrcTensor* W = find(std::string(pre) + stem + ".weight")) return W;
                /* VLM checkpoints nest the text trunk under model.language_model. while text-only
                 * adapters name model.* (or vice versa); mirror core/lora/lora.cpp. */
                if (stem.starts_with("model.") && !stem.starts_with("model.language_model."))
                    if (const SrcTensor* W =
                            find("model.language_model." + stem.substr(6) + ".weight"))
                        return W;
                if (stem.starts_with("model.language_model."))
                    if (const SrcTensor* W = find("model." + stem.substr(21) + ".weight"))
                        return W;
                return nullptr;
            };
            if (const SrcTensor* W = find(p.module + ".weight")) tg.push_back(W);
            if (tg.empty())
                if (const SrcTensor* W = find_stem(norm)) tg.push_back(W);
            if (tg.empty() && norm2 != norm)
                if (const SrcTensor* W = find_stem(norm2)) tg.push_back(W);
            for (const LoraRule& ru : rules) {
                if (!tg.empty()) break;
                std::string tok;
                if (!ru.match(norm, &tok) && (norm2 == norm || !ru.match(norm2, &tok))) continue;
                for (const std::string& pat : ru.targets) {
                    std::string nm = pat;
                    const size_t star = nm.find('*');
                    if (star != std::string::npos) nm.replace(star, 1, tok);
                    const SrcTensor* W = find(nm);
                    if (!W) {
                        RAD_ERR("lora: the map maps '%s' onto '%s', which this checkpoint does "
                                "not ship", p.module.c_str(), nm.c_str());
                        return RAD_E_NOTFOUND;
                    }
                    tg.push_back(W);
                }
                break;
            }
            if (tg.empty() && p.module.rfind("lora_unet_", 0) == 0) {
                const auto& km = get_kohya_map();
                auto it = km.find(p.module.substr(10));
                if (it != km.end() && it->second) tg.push_back(it->second);
            }
            /* A stacked expert parameter: the one `target_parameters` entry under this module,
             * a rank-3 [E, N, K] tensor, A [E r, K] and B [N, E r]. */
            if (tg.empty() && !tparams.empty()) {
                const SrcTensor* X = nullptr;
                std::string param;
                int hits = 0;
                for (const std::string& tp : tparams)
                    for (const std::string* m : { &norm, &norm2 })
                        if (tp.size() > m->size() + 1 && tp.compare(0, m->size(), *m) == 0 &&
                            tp[m->size()] == '.' && tp.find('.', m->size() + 1) == std::string::npos) {
                            const SrcTensor* W = find(tp);
                            if (!W) W = find(tp + ".weight");
                            if (!W)
                                for (const char* pre : kLoraCkptPrefixes)
                                    if ((W = find(std::string(pre) + tp)) != nullptr) break;
                            if (W && W != X) { X = W; param = tp.substr(m->size()); ++hits; }
                            break;
                        }
                if (hits > 1) {
                    RAD_ERR("lora: '%s' targets several parameters of one module; a merge needs "
                            "one A/B pair a parameter", p.module.c_str());
                    return RAD_E_UNSUPPORTED;
                }
                if (X) {
                    const StTensor& A = *p.a;
                    const StTensor& B = *p.b;
                    const auto plain = [](uint32_t d) {
                        return d == RAD_BF16 || d == RAD_F16 || d == RAD_F32;
                    };
                    if (X->shape.size() != 3 || X->gptq_bits || X->ct_group ||
                        X->rad_dtype == RAD_DT_INVALID || !plain(X->rad_dtype)) {
                        RAD_ERR("lora: '%s' is not a plain bf16/f16/f32 stack of expert matrices "
                                "[E, N, K]", X->name.c_str());
                        return RAD_E_UNSUPPORTED;
                    }
                    const int64_t E = X->shape[0], N = X->shape[1], K = X->shape[2];
                    if (E <= 0 || N <= 0 || K <= 0 || A.shape.size() != 2 || B.shape.size() != 2 ||
                        A.shape[0] % E || A.shape[0] <= 0 || A.shape[1] != K || B.shape[0] != N ||
                        B.shape[1] != A.shape[0] || A.shape[0] / E > 64) {
                        RAD_ERR("lora: '%s' [a %lld x %lld, b %lld x %lld] is not an expert-stacked "
                                "pair for '%s' [%lld x %lld x %lld] (a [E r, K], b [N, E r])",
                                p.module.c_str(),
                                A.shape.empty() ? 0LL : (long long)A.shape[0],
                                A.shape.size() > 1 ? (long long)A.shape[1] : 0LL,
                                B.shape.empty() ? 0LL : (long long)B.shape[0],
                                B.shape.size() > 1 ? (long long)B.shape[1] : 0LL,
                                X->name.c_str(), (long long)E, (long long)N, (long long)K);
                        return RAD_E_FORMAT;
                    }
                    if (!plain(A.dtype) || !plain(B.dtype) || !A.data || !B.data) {
                        RAD_ERR("lora: '%s' ships A/B in dtypes the merge cannot read", p.module.c_str());
                        return RAD_E_UNSUPPORTED;
                    }
                    const int64_t r = A.shape[0] / E;
                    float scale = 0.0f;
                    RAD_TRY(pair_scale(p, r, param, &scale));
                    LoraPatch lp{ &A, &B, 0, K, scale };
                    lp.n_expert = E;
                    lp.r = r;
                    lp.expert_rows = N;
                    staged.push_back({ index_[X->name], lp });
                    staged_merged.push_back(X->name);
                    ++n_merged;
                    continue;
                }
            }
            if (tg.empty()) {
                RAD_ERR("lora: '%s' names a module this checkpoint does not ship as "
                        "'<module>.weight' (nor stripped of a known wrapper prefix)%s",
                        p.module.c_str(),
                        map_json ? " and no --lora-map rule matches it" : "");
                return RAD_E_NOTFOUND;
            }
            const StTensor& A = *p.a;
            const StTensor& B = *p.b;
            if (A.shape.size() != 2 || B.shape.size() != 2 || A.shape[0] <= 0 ||
                A.shape[1] <= 0 || B.shape[0] <= 0 || A.shape[0] != B.shape[1]) {
                RAD_ERR("lora: '%s' is not a rank-%lld pair of matrices: [a %lld x %lld, "
                        "b %lld x %lld]",
                        p.module.c_str(),
                        A.shape.empty() ? 0LL : (long long)A.shape[0],
                        A.shape.empty() ? 0LL : (long long)A.shape[0],
                        A.shape.size() > 1 ? (long long)A.shape[1] : 0LL,
                        B.shape.empty() ? 0LL : (long long)B.shape[0],
                        B.shape.size() > 1 ? (long long)B.shape[1] : 0LL);
                return RAD_E_FORMAT;
            }
            const auto plain = [](uint32_t d) {
                return d == RAD_BF16 || d == RAD_F16 || d == RAD_F32;
            };
            if (!plain(A.dtype) || !plain(B.dtype) || !A.data || !B.data) {
                RAD_ERR("lora: '%s' ships A/B in dtypes the merge cannot read", p.module.c_str());
                return RAD_E_UNSUPPORTED;
            }
            const int64_t K = A.shape[1], r = A.shape[0];
            int64_t rows = 0;
            for (const SrcTensor* W : tg) {
                if (W->gptq_bits || W->ct_group || W->rad_dtype == RAD_DT_INVALID ||
                    !plain(W->rad_dtype)) {
                    RAD_ERR("lora: '%s' is not a plain bf16/f16/f32 matrix, so an adapter cannot "
                            "merge into it", W->name.c_str());
                    return RAD_E_UNSUPPORTED;
                }
                if (W->shape.size() != 2 || W->shape[1] != K) {
                    RAD_ERR("lora: '%s' [a %lld x %lld, b %lld x %lld] does not fit '%s' "
                            "[%lld x %lld]",
                            p.module.c_str(), (long long)A.shape[0], (long long)A.shape[1],
                            (long long)B.shape[0], (long long)B.shape[1], W->name.c_str(),
                            W->shape.empty() ? 0LL : (long long)W->shape[0],
                            W->shape.size() > 1 ? (long long)W->shape[1] : 0LL);
                    return RAD_E_FORMAT;
                }
                rows += W->shape[0];
            }
            if (rows != B.shape[0]) {
                RAD_ERR("lora: '%s' merges into %zu target(s) whose rows sum to %lld, but its B "
                        "has %lld", p.module.c_str(), tg.size(), (long long)rows,
                        (long long)B.shape[0]);
                return RAD_E_FORMAT;
            }
            /* target_parameters may also name a plain module's `weight`, in full or by its end. */
            std::string param;
            for (const std::string& tp : tparams)
                if (tp.ends_with(".weight") && ("." + norm2 + ".weight").ends_with("." + tp))
                    param = ".weight";
            float scale = 0.0f;
            RAD_TRY(pair_scale(p, r, param, &scale));
            /* Record lazy LoraPatch descriptors instead of materializing W + scale * B @ A into
             * `owned_`. `piece_f32` / `ckpt_plane_rows` evaluate them on the fly in row bands. */
            int64_t off = 0;
            for (const SrcTensor* W : tg) {
                const int64_t N = W->shape[0];
                staged.push_back({ index_[W->name], LoraPatch{ &A, &B, off, K, scale } });
                staged_merged.push_back(W->name);
                ++n_merged;
                off += N;
            }
        }
        opened.push_back(std::move(st));
    }
    float lo = staged.front().patch.scale, hi = lo;
    for (const StagedPatch& sp : staged) {
        lo = std::min(lo, sp.patch.scale);
        hi = std::max(hi, sp.patch.scale);
    }
    for (auto& st : opened) lora_files_.push_back(std::move(st));
    for (const StagedPatch& sp : staged) tensors_[sp.tensor_idx].loras.push_back(sp.patch);
    if (merged)
        merged->insert(merged->end(), staged_merged.begin(), staged_merged.end());
    RAD_INFO("lora     %s: %d tensor(s) merged at strength %g, effective scale %s", path.c_str(),
             n_merged, strength, lo == hi ? fmt("%g", lo).c_str() : fmt("%g to %g", lo, hi).c_str());
    return RAD_OK;
}

int Checkpoint::add_file(const std::string& path) {
    if (kind_ != SafeT) {
        RAD_ERR("%s is merged into a safetensors checkpoint's namespace; %s is not one",
                path.c_str(), path_.c_str());
        return RAD_E_UNSUPPORTED;
    }
    if (path.ends_with(".pt") || path.ends_with(".pth")) {
        auto tz = std::make_unique<TorchZipFile>();
        std::string why;
        if (tz->open(path, &why) < 0) {
            RAD_ERR("%s: %s", path.c_str(), why.c_str());
            return RAD_E_FORMAT;
        }
        RAD_TRY(add_torch(std::move(tz), ""));
    } else {
        RAD_TRY(add_shard(path));
    }
    if (meta_.arch == "minimaxh3") RAD_TRY(finish_minimaxh3());
    meta_.finish();
    return RAD_OK;
}

int Checkpoint::rename_prefix(const std::string& from, const std::string& to) {
    if (from == to) return 0;
    int n = 0;
    for (size_t i = 0; i < tensors_.size(); ++i) {
        SrcTensor& t = tensors_[i];
        if (t.name.compare(0, from.size(), from) != 0) continue;
        const std::string name = to + t.name.substr(from.size());
        if (index_.count(name)) {
            RAD_ERR("%s: renaming '%s' to '%s', which is already present", path_.c_str(),
                    t.name.c_str(), name.c_str());
            return RAD_E_FORMAT;
        }
        index_.erase(t.name);
        index_.emplace(name, i);
        auto sh = index_shard_.find(t.name);
        if (sh != index_shard_.end()) {
            const size_t shard = sh->second;
            index_shard_.erase(sh);
            index_shard_.emplace(name, shard);
        }
        t.name = name;
        ++n;
    }
    return n;
}

const SrcTensor* Checkpoint::find(const std::string& n) const {
    auto it = index_.find(n);
    return it == index_.end() ? nullptr : &tensors_[it->second];
}

/* One expert's slice of a stacked tensor, as a view: slicing dim 0 of a row-major tensor is an
 * offset and a shorter shape, with nothing copied. It is exact for block-quantised sources too:
 * ggml packs blocks along the row, so a dim-0 slice is whole blocks and `bytes / shape[0]` is the
 * exact byte count. Slicing other dimensions is not offered. */
const SrcTensor* Checkpoint::slice(const SrcTensor& st, int index, const char* declared) {
    if (st.shape.size() < 2) {
        RAD_ERR("'%s' asks for sub-tensor %d of '%s', which has rank %zu. Only a STACKED tensor "
                "-- rank 2 or more, with the stack on dim 0 -- has sub-tensors to take.",
                declared, index, st.name.c_str(), st.shape.size());
        return nullptr;
    }
    const int64_t n = st.shape[0];
    if (index < 0 || index >= n) {
        RAD_ERR("'%s' asks for sub-tensor %d of '%s', which holds %lld of them",
                declared, index, st.name.c_str(), (long long)n);
        return nullptr;
    }
    if (!st.data || st.bytes <= 0 || st.bytes % n != 0) {
        RAD_ERR("'%s': '%s' is %lld byte(s) over %lld sub-tensor(s), which does not divide -- the "
                "slice would straddle two of them",
                declared, st.name.c_str(), (long long)st.bytes, (long long)n);
        return nullptr;
    }
    SrcTensor v;
    /* The name carries the index so diagnostics distinguish the slices. */
    v.name      = st.name + "[" + std::to_string(index) + "]";
    v.ggml      = st.ggml;
    v.rad_dtype = st.rad_dtype;
    v.shape.assign(st.shape.begin() + 1, st.shape.end());
    v.bytes     = st.bytes / n;
    v.data      = (const uint8_t*)st.data + (size_t)index * (size_t)v.bytes;
    v.convrot_group = st.convrot_group;
    v.ct_group  = st.ct_group;   /* one expert of a stacked CT-INT4 tensor is a CT-INT4 matrix */
    if (!st.loras.empty()) {
        v.loras = st.loras;
        const int64_t stride =
            st.shape.size() == 2 ? 1 : st.numel() / (st.shape[0] * st.shape.back());
        for (LoraPatch& lp : v.loras) {
            if (lp.n_expert > 0 && lp.expert_rows > 0) {
                /* the stacked-expert form on its own expert: its rows are that expert's rows */
                lp.expert += index;
                lp.expert_rows = 0;
            } else if (lp.n_expert > 0) {
                RAD_ERR("'%s': a slice of one expert's slice", declared);
                return nullptr;
            } else {
                lp.b_row_off += (int64_t)index * stride;
            }
        }
    }
    sliced_.push_back(std::move(v));
    return &sliced_.back();
}

const SrcTensor* Checkpoint::rows(const SrcTensor& st, int64_t r0, int64_t n, const char* declared) {
    /* A GGUF block tensor's row is whole blocks along its last dimension (llama.cpp quantises a
     * row at a time), so its rows are byte ranges like a plain tensor's. */
    const bool blocks = st.rad_dtype == RAD_DT_INVALID && st.ggml && gguf_dtype(st.ggml) &&
                        gguf_dtype(st.ggml)->blck > 0 && st.shape.size() >= 2 &&
                        st.shape.back() % gguf_dtype(st.ggml)->blck == 0;
    if (st.shape.empty() || (st.rad_dtype == RAD_DT_INVALID && !blocks) || st.gptq_bits ||
        st.ct_group || st.pbits) {
        RAD_ERR("'%s' asks for rows of '%s', which is not a plainly stored tensor of rows",
                declared, st.name.c_str());
        return nullptr;
    }
    const int64_t total = st.shape[0];
    if (total <= 0 || r0 < 0 || n <= 0 || r0 > total || n > total - r0 || !st.data ||
        st.bytes % total != 0) {
        RAD_ERR("'%s' asks for %lld row(s) from %lld of '%s', which holds %lld", declared,
                (long long)n, (long long)r0, st.name.c_str(), (long long)total);
        return nullptr;
    }
    const int64_t rb = st.bytes / total;
    SrcTensor v;
    v.name      = st.name + "[" + std::to_string(r0) + ":" + std::to_string(r0 + n) + "]";
    v.ggml      = st.ggml;
    v.rad_dtype = st.rad_dtype;
    v.shape     = st.shape;
    v.shape[0]  = n;
    v.bytes     = rb * n;
    v.data      = (const uint8_t*)st.data + (size_t)(r0 * rb);
    v.convrot_group = st.convrot_group;
    if (!st.loras.empty()) {
        v.loras = st.loras;
        for (LoraPatch& lp : v.loras) {
            if (lp.n_expert > 0 && lp.expert_rows > 0) lp.expert += r0;
            else lp.b_row_off += r0;
        }
    }
    sliced_.push_back(std::move(v));
    return &sliced_.back();
}

const SrcTensor* Checkpoint::with_convrot(const SrcTensor& st, int32_t group) {
    SrcTensor v = st;
    v.convrot_group = group;
    sliced_.push_back(std::move(v));
    return &sliced_.back();
}

/* ================================================================== logical weights */

std::string ckpt_tensor_of(const SrcTensor& t) {
    const size_t br = t.name.size() && t.name.back() == ']' ? t.name.rfind('[') : std::string::npos;
    return br == std::string::npos ? t.name : t.name.substr(0, br);
}

bool ckpt_reads_any(const CkptWeight& w, const std::unordered_set<std::string>& names,
                    std::unordered_set<std::string>* hit) {
    bool any = false;
    for (const auto* list : { &w.pieces, &w.scales, &w.pq_pairs, &w.pq_theta, &w.pq_scale,
                              &w.pq_meta })
        for (const SrcTensor* t : *list) {
            if (!t) continue;
            const std::string n = ckpt_tensor_of(*t);
            if (names.count(n)) {
                any = true;
                if (hit) hit->insert(n);
            }
        }
    return any;
}

namespace {

/* ParoQuant's rotation group: pairs address columns within a group of 128. */
constexpr int64_t kParoGroup = 128;

/* "model.layers.0.mlp.down_proj.weight" -> "model.layers.0.mlp.down_proj" */
std::string paro_base(const SrcTensor& piece) {
    const std::string n = ckpt_tensor_of(piece);
    std::string base;
    return weight_base(n, &base) ? base : n;
}

}  /* namespace */

/* Stages applied in table order (stage 0 first) as a' = a cos t + b sin t, b' = b cos t - a sin t
 * (libref's loop), in f64 throughout. The error (~1e-15) is far below an f16 step, so the output is
 * the exact composition rounded to f16 via f32 regardless of libm or summation order. */
void paro_compose_dense(int64_t S, const int32_t* ia, const int32_t* ib, const float* th,
                        uint16_t* out) {
    constexpr int64_t G = kParoGroup, H = kParoGroup / 2;
    std::vector<double> cs((size_t)(S * H)), sn((size_t)(S * H)), v((size_t)G);
    for (int64_t o = 0; o < S * H; ++o) {
        cs[(size_t)o] = std::cos((double)th[o]);
        sn[(size_t)o] = std::sin((double)th[o]);
    }
    for (int64_t i = 0; i < G; ++i) {
        std::fill(v.begin(), v.end(), 0.0);
        v[(size_t)i] = 1.0;
        for (int64_t o = 0; o < S * H; ++o) {
            const double va = v[(size_t)ia[o]], vb = v[(size_t)ib[o]];
            v[(size_t)ia[o]] = va * cs[(size_t)o] + vb * sn[(size_t)o];
            v[(size_t)ib[o]] = vb * cs[(size_t)o] - va * sn[(size_t)o];
        }
        for (int64_t j = 0; j < G; ++j) out[j * G + i] = rad_f32_to_f16((float)v[(size_t)j]);
    }
}

namespace {

/* Each piece of a rotated weight has its own rotation: a fused gate_up or q|k|v is several
 * projections with their own pairs, angles and channel scales, so the fused weight has one row
 * part per piece (abi/rad_encoding.h, "givens"). Adds the tables (t.pairs and t.angle stage-major
 * per part, t.scale one row per part, t.part each part's end row, t.dense) and refuses a rotation
 * the kernels cannot read: a pair leaving its group of 128, or a stage that does not use every
 * column of a group exactly once. */
int paro_attach(Checkpoint& ck, CkptWeight* out, std::string* why) {
    auto refuse = [&](std::string m) {
        if (why) *why = std::move(m);
        return (int)RAD_E_FORMAT;
    };
    const int64_t K = out->cols, P = (int64_t)out->pieces.size();
    if (K <= 0 || K % kParoGroup) return refuse("'" + out->name + "' has " + std::to_string(K) +
                                                " columns, which is not whole rotation groups of 128");
    int64_t S = 0;
    out->pq_pairs.clear(); out->pq_theta.clear(); out->pq_scale.clear();
    for (const SrcTensor* piece : out->pieces) {
        const std::string base = paro_base(*piece);
        const SrcTensor* pr = ck.find(base + ".pairs");
        const SrcTensor* th = ck.find(base + ".theta");
        const SrcTensor* cs = ck.find(base + ".channel_scales");
        if (!pr || !th || !cs)
            return refuse("'" + piece->name + "' is a ParoQuant weight and '" + base +
                          "' lacks its pairs, theta or channel_scales");
        if (pr->rad_dtype != RAD_I16 || th->rad_dtype != RAD_F16 || cs->rad_dtype != RAD_F16 ||
            pr->shape.size() != 2 || th->shape.size() != 2 || cs->shape.size() != 2 ||
            pr->shape[1] != K || th->shape[0] != pr->shape[0] || th->shape[1] != K / 2 ||
            cs->shape[0] != 1 || cs->shape[1] != K || pr->shape[0] < 1)
            return refuse("'" + base + "' pairs/theta/channel_scales do not fit a " +
                          std::to_string(K) + "-column weight (int16 [S, K], f16 [S, K/2], f16 [1, K])");
        if (S == 0) S = pr->shape[0];
        if (pr->shape[0] != S)
            return refuse("the pieces of '" + out->name + "' have different numbers of rotation stages");
        /* Every stage must be a perfect matching of each group's 128 columns. */
        const int16_t* pv = (const int16_t*)pr->data;
        for (int64_t st = 0; st < S; ++st)
            for (int64_t g = 0; g < K / kParoGroup; ++g) {
                bool seen[kParoGroup] = {};
                for (int64_t i = 0; i < kParoGroup; ++i) {
                    const int v = pv[st * K + g * kParoGroup + i];
                    if (v < 0 || v >= kParoGroup || seen[v])
                        return refuse("'" + pr->name + "' stage " + std::to_string(st) + " group " +
                                      std::to_string(g) + " is not a pairing of its 128 columns");
                    seen[v] = true;
                }
            }
        out->pq_pairs.push_back(pr);
        out->pq_theta.push_back(th);
        out->pq_scale.push_back(cs);
    }
    RadEncoding& e = out->enc;
    rad_enc_copy_str(e.transform, "givens");
    rad_enc_add_table(&e, "t.pairs", RAD_I32, P * S, K);
    rad_enc_add_table(&e, "t.angle", RAD_F32, P * S, K / 2);
    rad_enc_add_table(&e, "t.scale", RAD_F32, P, K);
    if (P > 1) rad_enc_add_table(&e, "t.part", RAD_I32, 1, P);
    /* The dense matrices are composed and stored here, since the prefill quantiser
     * (givens_dense_quant) applies a (part, group) as one 128 x 128 matrix and a kernel library
     * must not compute weight values at load (abi/rad_abi.h, weight layout). The pairs and angles
     * stay for the 16-bit GEMMs' stage-wise rotation. */
    if (rad_enc_add_table(&e, "t.dense", RAD_F16, P * K / kParoGroup, kParoGroup * kParoGroup) < 0)
        return refuse("'" + out->name + "' has more planes than an encoding holds");
    if (!rad_enc_valid(&e)) return refuse("the rotation tables of '" + out->name + "' are malformed");
    out->imported = true;
    out->paro = true;
    out->trivial = false;
    out->why = "it is ParoQuant MXFP4, which rad-convert imports with its rotation tables -- "
               "serve the container it writes";
    return RAD_OK;
}

}  /* namespace */

namespace {
int piece_f32(const SrcTensor& t, int64_t e, int64_t n, float* out);
}  /* namespace */

/* RAD_MAP_WNORM: src[0] the magnitude g ([d0, 1, ...]), src[1] the direction v ([d0, ...]). The
 * weight is v's shape, and each dim-0 slice's factor g_i / ||v_i|| is computed here, in double,
 * from v as the checkpoint stores it. */
static int resolve_wnorm(Checkpoint& ck, const RadNameMap& m, bool optional, CkptWeight* out,
                         std::string* why) {
    auto refuse = [&](int rc, std::string msg) {
        if (why) *why = std::move(msg);
        return rc;
    };
    if (m.n_src != 2)
        return refuse(RAD_E_INVAL, "a weight-norm map names its magnitude and its direction");
    const SrcTensor* g = ck.find(m.src[0]);
    const SrcTensor* v = ck.find(m.src[1]);
    if (!g || !v) {
        if (optional && !g && !v) return refuse(RAD_E_NOTFOUND, "none of its tensors is there");
        return refuse(RAD_E_NOTFOUND, std::string("it needs checkpoint tensors '") + m.src[0] +
                                      "' and '" + m.src[1] + "', which are not both in " + ck.path());
    }
    if (v->shape.empty() || v->shape.size() > RAD_MAX_RANK || g->shape.empty() ||
        g->shape[0] != v->shape[0])
        return refuse(RAD_E_SHAPE, "'" + g->name + "' and '" + v->name + "' are not a weight "
                                   "norm's magnitude and direction");
    int64_t gn = 1, vn = 1;
    for (int64_t x : g->shape) gn *= x;
    for (int64_t x : v->shape) vn *= x;
    const int64_t d0 = v->shape[0];
    if (d0 <= 0 || gn != d0 || vn <= 0 || vn % d0)
        return refuse(RAD_E_SHAPE, "'" + g->name + "' holds " + std::to_string(gn) + " values for "
                                   "the " + std::to_string(d0) + " slices of '" + v->name + "'");
    const int64_t per = vn / d0;
    std::vector<float> vf((size_t)vn), gf((size_t)d0);
    if (piece_f32(*v, 0, vn, vf.data()) < 0 || piece_f32(*g, 0, d0, gf.data()) < 0)
        return refuse(RAD_E_FORMAT, "'" + v->name + "' or '" + g->name + "' cannot be read as f32");
    out->wnorm_scale.assign((size_t)d0, 0.0f);
    for (int64_t i = 0; i < d0; ++i) {
        double ss = 0;
        for (int64_t k = 0; k < per; ++k) {
            const double x = vf[(size_t)(i * per + k)];
            ss += x * x;
        }
        out->wnorm_scale[(size_t)i] = ss > 0 ? (float)((double)gf[(size_t)i] / std::sqrt(ss)) : 0.0f;
    }
    out->wnorm = true;
    out->pieces.assign(1, v);
    out->scales.assign(1, nullptr);
    out->concat_dim = 0;
    out->rank = (uint32_t)v->shape.size();
    for (uint32_t i = 0; i < out->rank; ++i) out->shape[i] = v->shape[i];
    rad_enc_view(out->rank, out->shape, &out->rows, &out->cols);
    out->trivial = false;
    out->why = "it is weight-normalised ('" + g->name + "' times '" + v->name + "' over its norm), "
               "folded at convert -- a recipe rule stores it";
    return RAD_OK;
}

/* RAD_MAP_TRANSPOSE (src[0] [.., a, b] read as [.., b, a]), RAD_MAP_EMA (src[0] the embedding
 * sums [bins, ...], src[1] the cluster usage [bins]; each row over max(usage, 1e-5)), RAD_MAP_TAP
 * (one index of one dimension of src[0]) and RAD_MAP_COLS (one column range of src[0]), computed in
 * f32 into `derived`. */
static int resolve_derived(Checkpoint& ck, const std::vector<const RadNameMap*>& maps,
                           bool optional, CkptWeight* out, std::string* why) {
    auto refuse = [&](int rc, std::string msg) {
        if (why) *why = std::move(msg);
        return rc;
    };
    /* Stacked EMA codebooks: each map's rows in turn, every one the first's width. */
    if (maps.size() > 1) {
        std::vector<float> all;
        int64_t rows = 0, per = -1;
        std::string names;
        for (const RadNameMap* pm : maps) {
            CkptWeight one;
            const std::vector<const RadNameMap*> single{ pm };
            const int rc = resolve_derived(ck, single, false, &one, why);
            if (rc < 0) return rc;
            if (one.rank == 0 || one.shape[0] <= 0)
                return refuse(RAD_E_SHAPE, "'" + out->name + "' has an empty stacked codebook");
            const int64_t w = (int64_t)one.derived.size() / one.shape[0];
            if (per >= 0 && w != per)
                return refuse(RAD_E_SHAPE, "the codebooks stacked as '" + out->name + "' differ "
                                           "in width");
            per = w;
            rows += one.shape[0];
            all.insert(all.end(), one.derived.begin(), one.derived.end());
            if (out->pieces.empty()) {
                out->pieces = one.pieces;
                out->rank = one.rank;
                for (uint32_t i = 0; i < one.rank; ++i) out->shape[i] = one.shape[i];
            }
            names += (names.empty() ? "'" : ", '") + std::string(pm->src[0]) + "'";
        }
        out->shape[0] = rows;
        out->derived = std::move(all);
        out->scales.assign(1, nullptr);
        out->concat_dim = 0;
        rad_enc_view(out->rank, out->shape, &out->rows, &out->cols);
        out->trivial = false;
        out->why = "it is " + std::to_string(maps.size()) + " EMA codebooks stacked (" + names +
                   "), divided at convert -- a recipe rule stores it";
        return RAD_OK;
    }
    const RadNameMap& m = *maps.front();
    const bool ema = m.mode == RAD_MAP_EMA;
    const bool mul = m.mode == RAD_MAP_MUL;
    const SrcTensor* a = ck.find(m.src[0]);
    const SrcTensor* u = (ema || mul) ? ck.find(m.src[1]) : nullptr;
    if (!a || ((ema || mul) && !u)) {
        if (optional && !a && !u) return refuse(RAD_E_NOTFOUND, "none of its tensors is there");
        return refuse(RAD_E_NOTFOUND, std::string("it needs checkpoint tensor") +
                                      ((ema || mul) ? "s '" + std::string(m.src[0]) + "' and '" +
                                                          m.src[1] + "'"
                                                    : " '" + std::string(m.src[0]) + "'") +
                                      ", not all in " + ck.path());
    }
    /* A transposed expert table is one sub-tensor of a stack, transposed. A stack kept as a
     * rank-3 tensor takes src_index[0] as its dim-0 index. A stack flattened into the rows of a
     * rank-2 tensor takes src_rows[0] as the sub-tensor's row count, with src_index[0] selecting
     * the block: Nomic's experts.mlp.w2 is [n_expert * n_ff, n_embd]. */
    if (m.mode == RAD_MAP_TRANSPOSE && m.src_index[0] >= 0) {
        if (m.src_rows[0] > 0 && a->shape.size() == 2) {
            const int64_t r0 = (int64_t)m.src_index[0] * m.src_rows[0];
            a = ck.rows(*a, r0, m.src_rows[0], out->name.c_str());
        } else {
            a = ck.slice(*a, m.src_index[0], out->name.c_str());
        }
        if (!a) return refuse(RAD_E_SHAPE, "a sub-tensor it names is not there");
    }
    const size_t rank = a->shape.size();
    /* Every mode but a folded batch norm works on a matrix; a batch norm's running mean, variance,
     * gain and bias are vectors over the channels, and folding them leaves a vector. */
    if ((rank < 2 && m.mode != RAD_MAP_BN) || rank > RAD_MAX_RANK)
        return refuse(RAD_E_SHAPE, "'" + a->name + "' has rank " + std::to_string(rank) +
                                   "; the map needs a matrix");
    int64_t n = 1;
    for (int64_t x : a->shape) n *= x;
    std::vector<float> src((size_t)n);
    if (piece_f32(*a, 0, n, src.data()) < 0)
        return refuse(RAD_E_FORMAT, "'" + a->name + "' cannot be read as f32");
    out->rank = (uint32_t)rank;
    for (size_t i = 0; i < rank; ++i) out->shape[i] = a->shape[i];
    if (m.mode == RAD_MAP_MUL) {
        /* A gain shipped as two equal factors: one elementwise product, flattened to the
         * logical vector every model declares it as. */
        if (a->shape.size() != u->shape.size() || a->shape != u->shape)
            return refuse(RAD_E_SHAPE, "'" + a->name + "' and '" + u->name +
                                       "' are not the same shape to multiply");
        std::vector<float> b((size_t)n);
        if (piece_f32(*u, 0, n, b.data()) < 0)
            return refuse(RAD_E_FORMAT, "a gain factor of '" + out->name + "' cannot be read as f32");
        for (int64_t i = 0; i < n; ++i) src[(size_t)i] *= b[(size_t)i];
        out->rank = 1;
        out->shape[0] = n;
        out->derived = std::move(src);
        out->why = "it is the product of '" + a->name + "' and '" + u->name +
                   "', at convert -- a recipe rule stores it";
    } else if (m.mode == RAD_MAP_COLS) {
        const int64_t cb = a->shape[rank - 1], c0 = m.src_index[0], nc = m.src_rows[0];
        if (c0 < 0 || nc <= 0 || c0 + nc > cb)
            return refuse(RAD_E_SHAPE, "columns [" + std::to_string(c0) + ", " +
                                       std::to_string(c0 + nc) + ") of '" + a->name + "', which "
                                       "has " + std::to_string(cb));
        const int64_t outer = n / cb;
        out->derived.resize((size_t)(outer * nc));
        for (int64_t o = 0; o < outer; ++o)
            std::memcpy(&out->derived[(size_t)(o * nc)], &src[(size_t)(o * cb + c0)],
                        (size_t)nc * sizeof(float));
        out->shape[rank - 1] = nc;
        out->why = "it is columns [" + std::to_string(c0) + ", " + std::to_string(c0 + nc) +
                   ") of '" + a->name + "', at convert -- a recipe rule stores it";
    } else if (m.mode == RAD_MAP_BN) {
        /* A batch norm the checkpoint ships in evaluation mode, folded into the per-channel affine
         * it is: (x - mean) / sqrt(var + eps) * gain + bias is (x - mean') / std' with
         * std' = std / gain and mean' = mean - bias * std / gain, so the model serves it with a
         * channel norm and no eps. `concat_dim` picks which half this tensor is: 0 the mean', 1
         * the std'. Every source is a vector over the same channels. */
        const SrcTensor* v = ck.find(m.src[1]);
        const SrcTensor* g = ck.find(m.src[2]);
        const SrcTensor* b = ck.find(m.src[3]);
        if (!v || !g || !b)
            return refuse(RAD_E_NOTFOUND, "a batch norm folded from '" + std::string(m.src[0]) +
                                          "', '" + m.src[1] + "', '" + m.src[2] + "' and '" +
                                          m.src[3] + "', which " + ck.path() + " does not carry "
                                                              "all of");
        if (a->shape.size() != 1 || v->shape.size() != 1 || g->shape.size() != 1 ||
            b->shape.size() != 1 || a->shape[0] != v->shape[0] || a->shape[0] != g->shape[0] ||
            a->shape[0] != b->shape[0])
            return refuse(RAD_E_SHAPE, "a batch norm's running mean, variance, gain and bias are "
                                       "not one vector of the same length each");
        std::vector<float> va((size_t)n), vg((size_t)n), vb((size_t)n);
        if (piece_f32(*v, 0, n, va.data()) < 0 || piece_f32(*g, 0, n, vg.data()) < 0 ||
            piece_f32(*b, 0, n, vb.data()) < 0)
            return refuse(RAD_E_FORMAT, "a batch norm's variance, gain or bias cannot be read");
        /* Zero is what a map written before RAD_MAP_BN had the field carries. */
        const double eps = m.bn_eps > 0.0 ? m.bn_eps : 1e-5;
        out->derived.resize((size_t)n);
        for (int64_t i = 0; i < n; ++i) {
            const double sd = std::sqrt((double)va[(size_t)i] + eps);
            const double gain = (double)vg[(size_t)i];
            if (gain == 0.0)
                return refuse(RAD_E_SHAPE, "a batch norm's gain is zero at channel " +
                                               std::to_string(i) + ", which folds to a division");
            out->derived[(size_t)i] = m.concat_dim == 0
                ? (float)((double)src[(size_t)i] - (double)vb[(size_t)i] * sd / gain)
                : (float)(sd / gain);
        }
        out->rank = 1;
        out->shape[0] = n;
        out->trivial = false;
        out->why = std::string("it is a batch norm folded from ") + m.src[0] + ", " + m.src[1] +
                   ", " + m.src[2] + " and " + m.src[3] + ", at convert -- a recipe rule stores it";
    } else if (m.mode == RAD_MAP_TAP) {
        const int d = m.concat_dim;
        if (d < 0 || (size_t)d >= rank || rank < 3)
            return refuse(RAD_E_SHAPE, "'" + a->name + "' has rank " + std::to_string(rank) +
                                       "; a tap of dimension " + std::to_string(d) +
                                       " leaves no matrix");
        const int64_t k = a->shape[(size_t)d];
        const int64_t t = m.src_index[0] < 0 ? k + m.src_index[0] : m.src_index[0];
        if (t < 0 || t >= k)
            return refuse(RAD_E_SHAPE, "tap " + std::to_string(m.src_index[0]) + " of '" +
                                       a->name + "' dimension " + std::to_string(d) + " of " +
                                       std::to_string(k));
        int64_t outer = 1, inner = 1;
        for (int i = 0; i < d; ++i) outer *= a->shape[(size_t)i];
        for (size_t i = (size_t)d + 1; i < rank; ++i) inner *= a->shape[i];
        out->derived.resize((size_t)(outer * inner));
        for (int64_t o = 0; o < outer; ++o)
            std::memcpy(&out->derived[(size_t)(o * inner)], &src[(size_t)((o * k + t) * inner)],
                        (size_t)inner * sizeof(float));
        out->rank = (uint32_t)(rank - 1);
        for (size_t i = (size_t)d; i + 1 < rank; ++i) out->shape[i] = a->shape[i + 1];
        out->why = "it is tap " + std::to_string(t) + " of '" + a->name + "' dimension " +
                   std::to_string(d) + ", at convert -- a recipe rule stores it";
    } else if (ema) {
        const int64_t bins = a->shape[0];
        if (bins <= 0)
            return refuse(RAD_E_SHAPE, "'" + a->name + "' has no bins");
        const int64_t per = n / bins;
        int64_t un = 1;
        for (int64_t x : u->shape) un *= x;
        if (un != bins)
            return refuse(RAD_E_SHAPE, "'" + u->name + "' holds " + std::to_string(un) +
                                       " usage counts for the " + std::to_string(bins) +
                                       " rows of '" + a->name + "'");
        std::vector<float> uf((size_t)bins);
        if (piece_f32(*u, 0, bins, uf.data()) < 0)
            return refuse(RAD_E_FORMAT, "'" + u->name + "' cannot be read as f32");
        for (int64_t i = 0; i < bins; ++i) {
            const float d = std::max(uf[(size_t)i], 1e-5f);
            for (int64_t k = 0; k < per; ++k) src[(size_t)(i * per + k)] /= d;
        }
        out->derived = std::move(src);
        out->why = "it is an EMA codebook ('" + a->name + "' over '" + u->name + "'), divided at "
                   "convert -- a recipe rule stores it";
    } else {
        const int64_t ra = a->shape[rank - 2], cb = a->shape[rank - 1], per = ra * cb;
        if (ra <= 0 || cb <= 0 || per <= 0)
            return refuse(RAD_E_SHAPE, "'" + a->name + "' has zero-sized transpose dimensions");
        out->shape[rank - 2] = cb;
        out->shape[rank - 1] = ra;
        out->derived.assign((size_t)n, 0.0f);
        for (int64_t s = 0; s < n / per; ++s)
            for (int64_t i = 0; i < ra; ++i)
                for (int64_t j = 0; j < cb; ++j)
                    out->derived[(size_t)(s * per + j * ra + i)] =
                        src[(size_t)(s * per + i * cb + j)];
        out->why = "it is '" + a->name + "' transposed, at convert -- a recipe rule stores it";
    }
    out->pieces.assign(1, a);
    out->scales.assign(1, nullptr);
    out->concat_dim = 0;
    rad_enc_view(out->rank, out->shape, &out->rows, &out->cols);
    out->trivial = false;
    return RAD_OK;
}

static bool ggml_plane_encoding(uint32_t ggml_type, RadEncoding* e) {
    if (ggml_type != lq::ggml::GGML_TYPE_Q8_0 && ggml_type != lq::ggml::GGML_TYPE_Q4_K &&
        ggml_type != lq::ggml::GGML_TYPE_Q5_K && ggml_type != lq::ggml::GGML_TYPE_Q6_K &&
        ggml_type != lq::ggml::GGML_TYPE_IQ2_XXS && ggml_type != lq::ggml::GGML_TYPE_Q5_1)
        return false;
    const lq::ggml::PlaneKind* pk = lq::ggml::plane_kind(ggml_type);
    if (!pk) return false;
    *e = lq::ggml::encoding_of(pk->type);
    return true;
}

static void ggml_plane_row(uint32_t ggml_type, const RadEncoding& enc,
                           const uint8_t* blocks, int64_t cols, uint8_t* const* row) {
    const lq::ggml::PlaneKind* pk = lq::ggml::plane_kind(ggml_type);
    pk->unpack(blocks, cols / pk->block, row);
    void* shared[RAD_ENC_MAX_PLANES] = {};
    for (int i = 0; i < enc.n_planes; ++i) shared[i] = row[i];
    lq::ggml::write_shared(pk->type, enc, shared);
}

/* RAD_MAP_PAD: zero-pads plain unscaled src[0] at the tail of concat_dim up to src_rows[0]. A GGUF
 * block tensor of a type rad-convert imports as its planes is padded with zero blocks (every byte
 * 0: d, and any min, 0, so each value is exactly 0), along its rows or, in whole blocks, along its
 * last dimension; its blocks are never decoded or re-quantised. */
static int resolve_pad(Checkpoint& ck, const RadNameMap& m, bool optional, CkptWeight* out,
                       std::string* why) {
    auto refuse = [&](int rc, std::string msg) {
        if (why) *why = std::move(msg);
        return rc;
    };
    const SrcTensor* a = nullptr;
    for (int k = 0; k < m.n_src && !a; ++k) a = ck.find(m.src[k]);
    if (!a) {
        if (optional) return refuse(RAD_E_NOTFOUND, "none of its tensors is there");
        std::string names;
        for (int k = 0; k < m.n_src; ++k) {
            if (k) names += " or ";
            names += "'" + std::string(m.src[k]) + "'";
        }
        return refuse(RAD_E_NOTFOUND, "it needs checkpoint tensor " + names +
                                      ", which is not in " + ck.path());
    }
    /* An imported checkpoint still ships some tensors plain (the DeepSeek-V4 release's BF16 vision
     * patch weight beside its block-FP8 linears), so only a tensor with an imported form of its own
     * is refused, not every tensor of an imported checkpoint. */
    const SrcTensor* ic = nullptr;
    const SrcTensor* is = nullptr;
    std::string iwhy;
    RadEncoding genc{};
    const bool gblocks = a->rad_dtype == RAD_DT_INVALID && a->ggml &&
                         (ggml_plane_encoding(a->ggml, &genc) || gguf_dtype(a->ggml) != nullptr) &&
                         a->loras.empty();
    if ((a->rad_dtype == RAD_DT_INVALID && !gblocks) || a->gptq_bits || a->ct_group || a->pbits ||
        ck.import_piece(a->name, &ic, &is, &iwhy) != RAD_E_NOTFOUND ||
        ck.find(a->name + "_scale_inv") || ck.find(a->name + "_scale") ||
        a->rad_dtype == RAD_F8E4M3 || a->rad_dtype == RAD_F8E5M2 ||
        (!gblocks && rad_dtype_bits(a->rad_dtype) < 8)) {
        return refuse(RAD_E_UNSUPPORTED, "'" + a->name + "' is not a plain unscaled tensor; "
                                         "RAD_MAP_PAD pads plain >= 8-bit tensors and the GGUF "
                                         "block types rad-convert imports");
    }
    const size_t rank = a->shape.size();
    if (rank < 1 || rank > RAD_MAX_RANK)
        return refuse(RAD_E_SHAPE, "'" + a->name + "' has rank " + std::to_string(rank) +
                                   "; RAD_MAP_PAD requires 1..RAD_MAX_RANK");
    const int d = m.concat_dim;
    if (d < 0 || (size_t)d >= rank)
        return refuse(RAD_E_SHAPE, "pad dimension " + std::to_string(d) + " is out of range for '" +
                                   a->name + "' of rank " + std::to_string(rank));
    const int64_t target = m.src_rows[0];
    if (target <= 0 || target < a->shape[(size_t)d])
        return refuse(RAD_E_SHAPE, "pad target " + std::to_string(target) + " along dim " +
                                   std::to_string(d) + " is smaller than '" + a->name + "' (" +
                                   std::to_string(a->shape[(size_t)d]) + ")");
    if (gblocks) {
        /* Blocks run along the last dimension: padding it adds whole blocks a row, padding any
         * other adds whole rows of them. */
        const int64_t blk = gguf_dtype(a->ggml)->blck;
        if (rank < 2 || a->shape.back() % blk ||
            ((size_t)d == rank - 1 && (target - a->shape[(size_t)d]) % blk))
            return refuse(RAD_E_SHAPE, "'" + a->name + "' is GGUF " + gguf_dtype(a->ggml)->name +
                                       ", whose blocks cover " + std::to_string(blk) +
                                       " values; padding its last dimension from " +
                                       std::to_string(a->shape.back()) + " to " +
                                       std::to_string(target) + " would cut a block");
    }
    out->rank = (uint32_t)rank;
    for (size_t i = 0; i < rank; ++i) out->shape[i] = a->shape[i];
    out->shape[(size_t)d] = target;
    rad_enc_view(out->rank, out->shape, &out->rows, &out->cols);
    out->pieces.assign(1, a);
    out->scales.assign(1, nullptr);
    out->concat_dim = d;
    out->padded = true;
    if (gblocks) {
        out->enc = genc;
        out->imported = true;
        out->ggml_blocks = true;
        out->why = "it is GGUF " + std::string(gguf_dtype(a->ggml)->name) + " zero-padded, which "
                   "rad-convert imports as its planes -- serve the container it writes";
        return RAD_OK;
    }
    out->enc = rad_enc_plain(a->rad_dtype);
    out->trivial = true;
    return RAD_OK;
}

int ckpt_resolve(Checkpoint& ck, const Program& prog, const std::string& name, bool optional,
                 CkptWeight* out, std::string* why) {
    auto refuse = [&](int rc, std::string m) {
        if (why) *why = std::move(m);
        return rc;
    };
    *out = CkptWeight{};
    out->name = name;

    /* Every map for the name in declaration order. Only a CONCAT map may be declared in pieces
     * (declare refused other repeats); the pieces join end to end. */
    std::vector<const RadNameMap*> maps;
    for (const auto& nm : prog.name_map)
        if (nm.declared && name == nm.declared) maps.push_back(&nm);
    if (maps.empty()) return refuse(RAD_E_NOTFOUND, "the name map has no entry for it");
    if (maps.front()->mode == RAD_MAP_PAD)
        return resolve_pad(ck, *maps.front(), optional, out, why);
    if (maps.front()->mode == RAD_MAP_WNORM)
        return resolve_wnorm(ck, *maps.front(), optional, out, why);
    if (maps.front()->mode == RAD_MAP_TRANSPOSE || maps.front()->mode == RAD_MAP_EMA ||
        maps.front()->mode == RAD_MAP_TAP || maps.front()->mode == RAD_MAP_COLS ||
        maps.front()->mode == RAD_MAP_MUL || maps.front()->mode == RAD_MAP_BN)
        return resolve_derived(ck, maps, optional, out, why);
    struct Src1 { const char* name; int index; int64_t rows; };
    std::vector<Src1> srcs;
    const bool row_pieces = maps.front()->mode == RAD_MAP_ROWS;
    for (const RadNameMap* pm : maps)
        for (int k = 0; k < pm->n_src; ++k)
            srcs.push_back({ pm->src[k], pm->src_index[k], pm->src_rows[k] });
    out->concat_dim = row_pieces ? 0 : maps.front()->concat_dim;

    /* The mode decides what several sources mean:
     *
     *   RAD_MAP_CONCAT   all, joined (gate and up into gate_up).
     *   RAD_MAP_COPY     alternatives, first present wins (a tied lm_head is output.weight when
     *                    shipped, else the embedding). */
    const bool alternatives = maps.front()->mode == RAD_MAP_COPY && srcs.size() > 1;
    /* Pieces whose scale is one `X.weight_scale` their shards share (below). */
    bool shard_scaled = false;
    for (const Src1& s1 : srcs) {
        const SrcTensor* st = ck.find(s1.name);
        /* An FP8 weight's scale plane: `X.weight_scale_inv` (block-scaled releases) or
         * `X.weight_scale` (compressed-tensors' and Quark's naming, one per row or per block).
         * Only an FP8 tensor takes `X.weight_scale`, so a float weight beside an unrelated tensor
         * of that name reads plain. An imported weight's planes come from import_piece below. */
        const SrcTensor* sc = st ? ck.find(std::string(s1.name) + "_scale_inv") : nullptr;
        if (!sc && st && (st->rad_dtype == RAD_F8E4M3 || st->rad_dtype == RAD_F8E5M2))
            sc = ck.find(std::string(s1.name) + "_scale");
        /* A table split into shards, `X.shard_<i>.weight`, under one scale for all of them,
         * `X.weight_scale` (Qwen3.8-Flash-Next-FP8's n-gram table). */
        if (!sc && st && (st->rad_dtype == RAD_F8E4M3 || st->rad_dtype == RAD_F8E5M2)) {
            const std::string n = s1.name;
            const size_t at = n.rfind(".shard_");
            const size_t end = n.size() >= 7 ? n.size() - 7 : 0;
            if (at != std::string::npos && end > at + 7 && n.compare(end, 7, ".weight") == 0 &&
                std::all_of(n.begin() + (long)at + 7, n.begin() + (long)end,
                            [](char c) { return c >= '0' && c <= '9'; }))
                if ((sc = ck.find(n.substr(0, at) + ".weight_scale"))) shard_scaled = true;
        }
        /* ComfyUI comfy_quant companion (`X.comfy_quant` UTF-8 JSON U8 tensor beside `X.weight`
         * and `X.weight_scale`): int8_tensorwise, optionally with ConvRot grouped regular
         * Hadamard rotation along K. Decoded to f32 on read so a recipe rule can quantise or cast
         * it; never served raw. */
        if (!sc && st) {
            std::string base;
            if (weight_base(s1.name, &base)) {
                if (const SrcTensor* cq = ck.find(base + ".comfy_quant")) {
                    if (st->rad_dtype != RAD_I8)
                        return refuse(RAD_E_FORMAT, "'" + st->name + "' has a comfy_quant "
                                                    "descriptor beside non-int8 data");
                    if (cq->rad_dtype != RAD_U8 || !cq->data || cq->bytes <= 0)
                        return refuse(RAD_E_FORMAT, "'" + cq->name + "' is not a U8 JSON "
                                                    "descriptor");
                    bool over = false, deep = false;
                    const std::string raw(static_cast<const char*>(cq->data), (size_t)cq->bytes);
                    const Json j = Json::parse_container(raw, &over, &deep);
                    if (over || deep || j.is_discarded() || !j.is_object())
                        return refuse(RAD_E_FORMAT, "'" + cq->name + "' is not a valid JSON object");
                    const auto fit = j.find("format");
                    if (fit == j.end() || !fit->is_string())
                        return refuse(RAD_E_FORMAT, "'" + cq->name + "' names no format");
                    const std::string fmt = fit->get<std::string>();
                    if (fmt != "int8_tensorwise")
                        return refuse(RAD_E_UNSUPPORTED, "'" + cq->name + "' uses comfy_quant "
                                                         "format '" + fmt + "', which this reader "
                                                         "does not decode (int8_tensorwise is "
                                                         "supported)");
                    bool convrot = false;
                    if (const auto cit = j.find("convrot"); cit != j.end()) {
                        if (!cit->is_boolean())
                            return refuse(RAD_E_FORMAT, "'" + cq->name + "': convrot is not a bool");
                        convrot = cit->get<bool>();
                    }
                    int32_t cg = 0;
                    if (convrot) {
                        int64_t gs = 256;
                        if (const auto git = j.find("convrot_groupsize"); git != j.end()) {
                            if (!git->is_number_integer())
                                return refuse(RAD_E_FORMAT, "'" + cq->name + "': convrot_groupsize "
                                                            "is not an integer");
                            gs = git->get<int64_t>();
                        }
                        int64_t p = 4;
                        while (p < gs && p <= (int64_t)INT32_MAX / 4) p *= 4;
                        if (gs < 4 || p != gs)
                            return refuse(RAD_E_FORMAT, "'" + cq->name + "': convrot_groupsize " +
                                                        std::to_string(gs) + " is not a power of 4");
                        if (st->shape.size() != 2 || st->shape[1] <= 0 || st->shape[1] % gs != 0)
                            return refuse(RAD_E_SHAPE, "'" + st->name + "' columns do not divide "
                                                       "by convrot_groupsize " + std::to_string(gs));
                        cg = (int32_t)gs;
                    }
                    sc = ck.find(base + ".weight_scale");
                    if (!sc)
                        return refuse(RAD_E_FORMAT, "'" + st->name + "' has comfy_quant but no '" +
                                                    base + ".weight_scale'");
                    if (cg > 0) st = ck.with_convrot(*st, cg);
                }
            }
        }
        /* A weight shipped in an imported form is read through that form's views. A row piece
         * of an NVFP4 import (e2m1 codes beside an f32 scale plane with one row a weight row, as
         * import_piece makes ModelOpt's and compressed-tensors' NVFP4) takes those rows of both
         * planes: a weight row's values depend on its own rows alone, and the second level is
         * already folded into the f32 scale. Nemotron-H's in_proj, z | x|B|C | dt, is three row
         * pieces of one NVFP4 tensor in NVIDIA's 2-bit release. Any other slice of an imported
         * tensor is read whole. */
        const SrcTensor* lv = nullptr;
        bool per_tensor = false;
        bool imported_rows = false;
        {
            const SrcTensor *ic = nullptr, *is = nullptr;
            std::string iw;
            const int ir = ck.import_piece(s1.name, &ic, &is, &iw);
            const bool ct_stack = ir == RAD_OK && ic->ct_group && ic->shape.size() == 3;
            if (ir == RAD_OK &&
                (ct_stack || ck.imports_at(s1.name) == Checkpoint::Import::PerTensor)) {
                /* A stack of experts is read one expert at a time: the map names the index. */
                if (s1.index < 0)
                    return refuse(RAD_E_SHAPE, "it is the stacked experts '" + std::string(s1.name) +
                                               "', which the map must name one expert of");
                if (row_pieces)
                    return refuse(RAD_E_UNSUPPORTED, "it takes rows of the stacked experts '" +
                                                     std::string(s1.name) + "'");
                const SrcTensor *ec = nullptr, *es = nullptr, *el = nullptr;
                std::string ew;
                const int er = ck.import_expert(s1.name, s1.index, &ec, &es, &el, &ew);
                if (er != RAD_OK) return refuse(er, ew);
                st = ec;
                sc = es;
                lv = el;
                per_tensor = true;
            } else if (ir == RAD_OK) {
                if (s1.index >= 0) {
                    const bool nvfp4_rows = row_pieces && ic->rad_dtype == RAD_FP4E2M1 && is &&
                                            is->rad_dtype == RAD_F32 && ic->shape.size() == 2 &&
                                            is->shape.size() == 2 && is->shape[0] == ic->shape[0];
                    /* Any other row piece takes the codes' rows and the scale rows they cover
                     * below, with a plain tensor's. */
                    if (!nvfp4_rows && !row_pieces)
                        return refuse(RAD_E_UNSUPPORTED, "it is a slice of '" + std::string(s1.name) +
                                                         "', which the checkpoint ships quantised; "
                                                         "an imported tensor is read whole");
                    if (nvfp4_rows) {
                        ic = ck.rows(*ic, s1.index, s1.rows, name.c_str());
                        is = ic ? ck.rows(*is, s1.index, s1.rows, name.c_str()) : nullptr;
                        if (!ic || !is) return refuse(RAD_E_SHAPE, "the rows it names are not there");
                        imported_rows = true;
                    }
                }
                st = ic;
                sc = is;
            } else if (ir != RAD_E_NOTFOUND) {
                return refuse(ir, iw);
            }
        }
        /* A row piece (RAD_MAP_ROWS): rows [first, first + rows) of the codes, and of the
         * scale plane they cover. A block plane's rows are [K/br]-wide blocks, so a cut of
         * the codes must fall on a block boundary there (the last piece may end on a ragged
         * tail at whole_rows, e.g. ERNIE-5.5's [512, 576) DSA kv_a_rope). */
        if (st && row_pieces && !imported_rows) {
            const SrcTensor* whole = st;
            const int64_t r0 = s1.index, nrows = s1.rows;
            if (sc) {
                const int64_t whole_rows = [&] {
                    int64_t wh = 0, wc = 0;
                    rad_enc_view((uint32_t)whole->shape.size(), whole->shape.data(), &wh, &wc);
                    return wh;
                }();
                const int64_t br = ck.fp8_block_rows();
                const int64_t srows = sc->shape.empty() ? 1 : sc->shape[0];
                const int64_t blocks = br > 0 ? (whole_rows + br - 1) / br : 0;
                if (srows == blocks && blocks != whole_rows) {
                    if (r0 < 0 || nrows <= 0 || r0 + nrows > whole_rows ||
                        r0 % br || (nrows % br && r0 + nrows != whole_rows))
                        return refuse(RAD_E_SHAPE, "rows [" + std::to_string(r0) + ", " +
                                                   std::to_string(r0 + nrows) + ") of '" +
                                                   std::string(s1.name) + "' do not fall on "
                                                   + std::to_string(br) + "-row scale blocks");
                    sc = ck.rows(*sc, r0 / br, (nrows + br - 1) / br, name.c_str());
                } else if (srows == whole_rows) {
                    sc = ck.rows(*sc, r0, nrows, name.c_str());
                } else if (per_tensor_scale(*sc, whole_rows)) {
                    /* A single scale covers every row slice as-is. */
                } else {
                    return refuse(RAD_E_SHAPE, "'" + sc->name + "' has " + std::to_string(srows) +
                                               " rows for the " + std::to_string(whole_rows) +
                                               " of '" + std::string(s1.name) + "'");
                }
                if (!sc) return refuse(RAD_E_SHAPE, "its scale rows are not there");
            }
            st = ck.rows(*whole, r0, nrows, name.c_str());
            if (!st) return refuse(RAD_E_SHAPE, "the rows it names are not there");
        }
        /* A sub-tensor index is always applied (ignoring it would give every expert the whole
         * stack). Its scale plane is sliced at the same index. A stack flattened into the rows of
         * a rank-2 tensor takes src_rows as the sub-tensor's row count. A per-tensor expert is
         * already one expert. */
        else if (st && s1.index >= 0 && !per_tensor && !imported_rows) {
            if (s1.rows > 0 && st->shape.size() == 2)
                st = ck.rows(*st, (int64_t)s1.index * s1.rows, s1.rows, name.c_str());
            else
                st = ck.slice(*st, s1.index, name.c_str());
            if (!st) return refuse(RAD_E_SHAPE, "a sub-tensor it names is not there");
            if (sc && !(sc = ck.slice(*sc, s1.index, name.c_str())))
                return refuse(RAD_E_SHAPE, "its scale plane cannot be sliced at the same index");
        }
        if (!st) {
            if (alternatives) continue;
            if (optional) { out->pieces.clear(); break; }
            return refuse(RAD_E_NOTFOUND, std::string("it needs checkpoint tensor '") + s1.name +
                                          "', which is not in " + ck.path());
        }
        out->pieces.push_back(st);
        out->scales.push_back(sc);
        if (per_tensor) out->levels.push_back(lv);
        if (alternatives) break;
    }
    if (out->pieces.empty()) {
        if (optional) return refuse(RAD_E_NOTFOUND, "none of its tensors is in the checkpoint");
        std::string tried;
        for (size_t k = 0; k < srcs.size(); ++k) tried += (k ? " or " : "") + std::string(srcs[k].name);
        return refuse(RAD_E_NOTFOUND, "it needs one of " + tried + ", and " + ck.path() +
                                      " holds none of them");
    }

    /* The logical shape: pieces joined along concat_dim, other extents equal. A rank-0 tensor
     * (safetensors' scalar, e.g. Gemma 4's clipped-linear bounds) reads as shape [1]. */
    const SrcTensor& p0 = *out->pieces[0];
    const int d = out->concat_dim;
    auto shape_of = [](const SrcTensor& t) {
        return t.shape.empty() ? std::vector<int64_t>{ 1 } : t.shape;
    };
    const std::vector<int64_t> s0 = shape_of(p0);
    if (s0.size() > RAD_MAX_RANK || d < 0 || d >= (int)s0.size())
        return refuse(RAD_E_SHAPE, "'" + p0.name + "' cannot be joined along dim " +
                                   std::to_string(d));
    out->rank = (uint32_t)s0.size();
    for (uint32_t i = 0; i < out->rank; ++i) out->shape[i] = s0[i];
    for (size_t k = 1; k < out->pieces.size(); ++k) {
        const SrcTensor& pk = *out->pieces[k];
        const std::vector<int64_t> sk = shape_of(pk);
        bool fits = sk.size() == s0.size();
        for (uint32_t i = 0; fits && i < out->rank; ++i)
            if ((int)i != d && sk[i] != s0[i]) fits = false;
        if (!fits)
            return refuse(RAD_E_SHAPE, "'" + pk.name + "' and '" + p0.name +
                                       "' do not join along dim " + std::to_string(d));
        out->shape[d] += sk[(size_t)d];
    }
    rad_enc_view(out->rank, out->shape, &out->rows, &out->cols);

    /* The pieces' encoding, when trivial (spec §4.3), or imported. */
    const uint32_t dt = p0.rad_dtype;
    bool same = true, scaled = true, unscaled = true;
    for (size_t k = 0; k < out->pieces.size(); ++k) {
        if (out->pieces[k]->rad_dtype != dt) same = false;
        if (out->scales[k]) unscaled = false; else scaled = false;
    }
    auto set_enc = [&](const char* scheme, uint32_t cdt, uint32_t sdt, int64_t sbr, int64_t sbc,
                       const char* third_role = nullptr, uint32_t tdt = 0, int64_t tbr = 0,
                       int64_t tbc = 0) {
        rad_enc_clear(&out->enc);
        rad_enc_copy_str(out->enc.scheme, scheme);
        rad_enc_add_plane(&out->enc, "codes", cdt, 1, 1);
        rad_enc_add_plane(&out->enc, "scale", sdt, sbr, sbc);
        if (third_role) rad_enc_add_plane(&out->enc, third_role, tdt, tbr, tbc);
    };
    if (dt == RAD_DT_INVALID) {
        out->why = std::string("'") + p0.name + "' is a GGUF " +
                   (gguf_dtype(p0.ggml) ? gguf_dtype(p0.ggml)->name : "block") + " tensor";
        /* Q8_0, Q5_1, Q4_K, Q5_K, Q6_K and IQ2_XXS become their planes when every piece is of
         * that type and they join along rows, so each row of the weight is one source row of
         * blocks. rad-convert imports them; the loader refuses them, since the blocks interleave
         * what the planes hold apart. */
        bool one_type = true;
        for (const SrcTensor* pk : out->pieces) one_type = one_type && pk->ggml == p0.ggml;
        RadEncoding enc;
        if (!one_type) {
            out->why = "its GGUF pieces are of different block types";
        } else if (p0.ggml == lq::ggml::TYPE_Q2_0 && out->cols > 0 && out->cols % 128 == 0 &&
                   (out->pieces.size() == 1 || (d == 0 && out->rank == 2))) {
            /* prism-ml's ternary weights. Rows of whole blocks, so gate|up and qkv|z join. */
            set_enc("affine", RAD_U2, RAD_BF16, 1, 128);
            rad_enc_add_table(&out->enc, "table", RAD_I8, 1, 4);
            out->imported = true;
            out->ggml_blocks = true;
            out->why = "it is a GGUF q2_0 tensor, which rad-convert imports as two-bit codes, their "
                       "table and a bf16 scale per 128 -- serve the container it writes";
        } else if (ggml_plane_encoding(p0.ggml, &enc)) {
            if (out->pieces.size() > 1 && (d != 0 || out->rank < 2)) {
                out->why = "its GGUF pieces are joined along a column, across their blocks";
            } else {
                out->imported = true;
                out->ggml_blocks = true;
                out->enc = enc;
                out->why = std::string("it is a GGUF ") + gguf_dtype(p0.ggml)->name +
                           " tensor, which rad-convert imports as its planes -- serve the "
                           "container it writes";
            }
        }
    } else if (!same) {
        out->why = "its pieces are stored in different dtypes";
    } else if (p0.pbits) {
        /* Paro int5-bitplane: u5 codes, an f16 scale and u8 zero point per 128 of K, then the
         * rotation tables. Joined only along rows (gate|up), as every imported form. */
        bool fits = d == 0 || out->pieces.size() == 1;
        for (const SrcTensor* pk : out->pieces) fits = fits && pk->pbits == p0.pbits;
        if (!fits) {
            out->why = "its int5 pieces are joined along a column, across their groups";
        } else {
            set_enc("affine", p0.pbits == 5 ? RAD_U5 : RAD_U4, RAD_F16, 1, 128, "zero", RAD_U8, 1, 128);
            const int rc = paro_attach(ck, out, why);
            if (rc != RAD_OK) return rc;
            out->why = std::string("it is ParoQuant int") + (p0.pbits == 5 ? "5" : "4") +
                       ", which rad-convert imports with its zero points and rotation tables -- "
                       "serve the container it writes";
        }
    } else if (p0.gptq_bits) {
        /* GPTQ-packed: one width and group throughout, joined only along rows (a column join
         * would put two pieces' groups in one scale block). */
        out->imported = true;
        for (size_t k = 1; k < out->pieces.size() && out->imported; ++k)
            if (out->pieces[k]->gptq_bits != p0.gptq_bits ||
                out->pieces[k]->gptq_group != p0.gptq_group) {
                out->imported = false;
                out->why = "its GPTQ-packed pieces differ in width or group";
            }
        if (out->imported && d != 0 && out->pieces.size() > 1) {
            out->imported = false;
            out->why = "its GPTQ-packed pieces are joined along a column, across their groups";
        }
        if (out->imported) {
            set_enc("affine", dt, RAD_BF16, 1, 128);
            out->why = "it is GPTQ-packed int" + std::to_string(p0.gptq_bits) + ", which "
                       "rad-convert imports with its scales rounded to bf16 -- serve the "
                       "container it writes";
        }
    } else if (ck.imports_at(p0.name) == Checkpoint::Import::PerTensor && scaled) {
        /* Inkling 2's per-tensor experts (import_expert): one piece, its codes and scales as the
         * checkpoint ships them, so the planes are the stored bytes. NVFP4 is codes fp4_e2m1, a
         * scale e4m3 per 16 of K and the expert's f32 level; MXFP8 is e4m3 codes and an e8m0
         * exponent per 32 of K. Neither is trivial: a recipe keeps or re-quantises it. */
        if (out->pieces.size() != 1) {
            out->why = "its per-tensor expert pieces are joined";
        } else if (dt == RAD_FP4E2M1) {
            if (out->levels.size() != 1 || !out->levels[0]) {
                out->why = "its NVFP4 expert has no level beside its scales";
            } else {
                out->imported = true;
                set_enc("affine", RAD_FP4E2M1, RAD_F8E4M3, 1, 16, "scale.1", RAD_F32, 0, 0);
                out->why = "it is NVFP4 (e2m1 codes, an e4m3 scale per 16 of K and an f32 level per "
                           "expert), kept as the checkpoint ships it";
            }
        } else if (dt == RAD_F8E4M3 && out->scales[0]->rad_dtype == RAD_E8M0) {
            out->imported = true;
            set_enc("affine", RAD_F8E4M3, RAD_E8M0, 1, 32);
            out->why = "it is MXFP8 (e4m3 codes and an e8m0 exponent per 32 of K), kept as the "
                       "checkpoint ships it";
        } else {
            out->why = "its per-tensor expert is neither NVFP4 nor MXFP8 as the file's groups name it";
        }
    } else if (dt == RAD_FP4E2M1 && scaled &&
               (ck.imports_at(p0.name) == Checkpoint::Import::Nvfp4 ||
                ck.imports_at(p0.name) == Checkpoint::Import::ModelOpt)) {
        /* NVFP4 as import_piece reads it: e2m1 codes beside the f32 scale the e4m3 one and the
         * second level make, one per 16 of K, each piece with its own second level. Not trivial
         * (the scale is derived), so the loader refuses it and rad-convert decodes it for a
         * recipe. Joined only along rows: the planes and the f32 read follow the pieces row by
         * row. */
        bool f32 = true;
        for (const SrcTensor* s : out->scales) f32 = f32 && s->rad_dtype == RAD_F32;
        if (!f32) {
            out->why = "its FP4 pieces are not all NVFP4";
        } else if (d != 0 && out->pieces.size() > 1) {
            out->why = "its NVFP4 pieces are joined along a column, across their global scales";
        } else {
            out->imported = true;
            out->why = "it is NVFP4 (e2m1 codes, an e4m3 scale per 16 of K and an f32 global "
                       "scale per tensor), which no kernel serves; rad-convert decodes it for a "
                       "recipe rule";
            set_enc("affine", RAD_FP4E2M1, RAD_F32, 1, 16);
        }
    } else if (dt == RAD_FP4E2M1 && scaled && ck.imports() == Checkpoint::Import::ParoM2) {
        /* ParoQuant's M2XFP4: the MXFP4 planes byte for byte -- e2m1 codes, an e8m0 exponent per
         * 32 of K -- plus the scheme's metadata byte a group (one per 32, four 2-bit subgroup
         * multipliers), in the rotated basis the checkpoint trained, with the rotation beside them
         * (paro_attach). Joined only along rows: every plane follows the pieces row by row. */
        bool fits = d == 0 || out->pieces.size() == 1;
        for (size_t k = 0; k < out->pieces.size() && fits; ++k) {
            const SrcTensor* mt = ck.import_meta(out->pieces[k]->name);
            fits = mt && out->scales[k] && out->scales[k]->rad_dtype == RAD_E8M0;
            if (fits) out->pq_meta.push_back(mt);
        }
        if (!fits) {
            out->pq_meta.clear();
            out->why = "its M2XFP4 pieces are joined along a column, or a piece has no metadata "
                       "plane beside its exponents";
        } else {
            out->imported = true;
            out->trivial = false;
            set_enc("m2xfp4", RAD_FP4E2M1, RAD_E8M0, 1, 32, "meta", RAD_U8, 1, 32);
            const int rc = paro_attach(ck, out, why);
            if (rc != RAD_OK) return rc;
            out->why = "it is ParoQuant M2XFP4, which rad-convert imports with its rotation tables "
                       "-- serve the container it writes";
        }
    } else if (dt == RAD_FP4E2M1 && scaled) {
        /* Quark's MXFP4 byte for byte: codes and exponents are the planes of
         * `fp4_e2m1*e8m0[1x32]`. Joined only along rows (gate and up). */
        out->trivial = d == 0 || out->pieces.size() == 1;
        if (!out->trivial) out->why = "its MXFP4 pieces are joined along a column";
        if (out->trivial) {
            set_enc("affine", RAD_FP4E2M1, RAD_E8M0, 1, 32);
            if (ck.imports() == Checkpoint::Import::ParoMx) {
                const int rc = paro_attach(ck, out, why);
                if (rc != RAD_OK) return rc;
            }
        }
    } else if ((dt == RAD_F8E4M3 || dt == RAD_F8E5M2) && scaled) {
        /* FP8 codes with a scale plane of one dtype, in one of three shapes per piece:
         *   block       [ceil(N/br), ceil(K/bc)], the checkpoint's block (128x128 unless stated):
         *               `fp8_e4m3*<s>[brxbc]`
         *   per row     [N] or [N, 1] (compressed-tensors' channel strategy, ParoQuant's heads):
         *               `fp8_e4m3*<s>[1x*]`
         *   per tensor  one element (ModelOpt's FP8): read as per row, the scale once a row, so
         *               pieces with their own scales join; not byte for byte, so imported
         * The first two are byte for byte when joined along rows, and a block join only where each
         * piece but the last fills its last row block. A row join that ends inside a block is
         * still read piece by piece, so it keeps its encoding without being trivial. Mixed shapes
         * and column joins state no encoding: ckpt_rows_f32 reads scales along rows only, so it
         * refuses them with `why`. */
        const int64_t br = ck.fp8_block_rows(), bc = ck.fp8_block_cols();
        const uint32_t sdt = out->scales[0]->rad_dtype;
        int n_row = 0, n_blk = 0, n_one = 0, n_rowblk = 0;
        bool bad = false;
        for (size_t k = 0; k < out->pieces.size() && !bad; ++k) {
            const SrcTensor& pk = *out->pieces[k];
            const SrcTensor& sk = *out->scales[k];
            int64_t r = 0, c = 0;
            rad_enc_view((uint32_t)pk.shape.size(), pk.shape.data(), &r, &c);
            const int64_t want_r = (r + br - 1) / br, want_c = (c + bc - 1) / bc;
            int64_t sr = 0, scl = 0;
            rad_enc_view((uint32_t)sk.shape.size(), sk.shape.data(), &sr, &scl);
            /* A rank-1 plane is per row; a wider one is a block plane first, then [N, 1]. One
             * element for a piece of several rows is the whole tensor's. */
            const bool one = per_tensor_scale(sk, r);
            const bool row1 = sk.shape.size() == 1 && sk.shape[0] == r;
            const bool blk = sk.shape.size() >= 2 && sr == want_r && scl == want_c;
            const bool row2 = sk.shape.size() >= 2 && sr == r && scl == 1;
            const bool rowblk = sk.shape.size() >= 2 && sr == r && scl == want_c && !row2;
            if (sk.rad_dtype != sdt) {
                bad = true;
                out->why = "its FP8 pieces' scale planes differ in dtype";
            } else if (one) {
                ++n_row;
                ++n_one;
            } else if (row1) {
                ++n_row;
            } else if (row2) {
                ++n_row;
            } else if (blk) {
                ++n_blk;
                if (out->why.empty() && k + 1 < out->pieces.size() && r % br)
                    out->why = "'" + pk.name + "' ends inside a scale block, so the next piece's "
                               "scales cannot follow it";
            } else if (rowblk) {
                ++n_rowblk;
            } else {
                bad = true;
                out->why = "'" + sk.name + "' is neither the [" + std::to_string(want_r) + ", " +
                           std::to_string(want_c) + "] " + std::to_string(br) + "x" +
                           std::to_string(bc) + " scale plane of '" + pk.name + "' nor one "
                           "scale per row";
            }
        }
        const int n_kind = (n_row ? 1 : 0) + (n_blk ? 1 : 0) + (n_rowblk ? 1 : 0);
        if (!bad && n_kind > 1) {
            bad = true;
            out->why = "its FP8 pieces disagree: some scale per row, some per " +
                       std::to_string(br) + "x" + std::to_string(bc) + " block";
        }
        if (!bad && d != 0 && out->pieces.size() > 1) {
            bad = true;
            out->why = "its FP8 pieces are joined along a column, across their scale planes";
        }
        /* Shards under the one scale they share are one tensor with one scale, byte for byte:
         * `fp8_e4m3*<s>[*x*]`. */
        bool one_scale = !bad && shard_scaled && n_one == (int)out->pieces.size();
        for (size_t k = 1; one_scale && k < out->scales.size(); ++k)
            one_scale = out->scales[k] == out->scales[0];
        if (one_scale) {
            out->trivial = out->why.empty();
            set_enc("affine", dt, sdt, 0, 0);
        } else if (!bad) {
            out->trivial = out->why.empty() && n_one == 0;
            /* A per-tensor scale is written once a row (ckpt_plane_rows). */
            if (n_one) {
                out->imported = true;
                if (out->why.empty())
                    out->why = "it is FP8 with one scale per tensor, which no kernel reads as it "
                               "is; a recipe's import rule (block=128x128 scale=bf16) or a "
                               "quantiser stores it";
            }
            set_enc("affine", dt, sdt, n_row || n_rowblk ? 1 : br,
                    n_row ? 0 : bc);
        }
    } else if (dt == RAD_I8 && scaled) {
        /* ComfyUI int8_tensorwise (with or without ConvRot): signed int8 codes beside a per-row
         * ([N] or [N, 1]) or per-tensor float scale. Never served raw; ckpt_rows_f32 dequantises
         * and un-rotates it for a recipe rule to quantise or cast. */
        const uint32_t sdt = out->scales[0]->rad_dtype;
        bool bad = sdt != RAD_F32 && sdt != RAD_BF16 && sdt != RAD_F16;
        if (bad) out->why = "its int8 scale plane is not f32, bf16 or f16";
        bool any_rot = false;
        for (size_t k = 0; k < out->pieces.size() && !bad; ++k) {
            const SrcTensor& pk = *out->pieces[k];
            const SrcTensor& sk = *out->scales[k];
            if (pk.convrot_group > 0) any_rot = true;
            int64_t r = 0, c = 0;
            rad_enc_view((uint32_t)pk.shape.size(), pk.shape.data(), &r, &c);
            int64_t sr = 0, scl = 0;
            rad_enc_view((uint32_t)sk.shape.size(), sk.shape.data(), &sr, &scl);
            const bool one = per_tensor_scale(sk, r);
            const bool row1 = sk.shape.size() == 1 && sk.shape[0] == r;
            const bool row2 = sk.shape.size() >= 2 && sr == r && scl == 1;
            if (sk.rad_dtype != sdt) {
                bad = true;
                out->why = "its int8 pieces' scale planes differ in dtype";
            } else if (!(one || row1 || row2)) {
                bad = true;
                out->why = "'" + sk.name + "' is neither a per-row nor per-tensor scale of '" +
                           pk.name + "'";
            }
        }
        if (!bad && d != 0 && out->pieces.size() > 1) {
            bad = true;
            out->why = "its int8 pieces are joined along a column, across their scale planes";
        }
        if (!bad) {
            set_enc("affine", RAD_I8, sdt, 1, 0);
            out->why = std::string("it is ComfyUI int8_tensorwise") +
                       (any_rot ? " (convrot)" : "") +
                       ", which no kernel serves as stored; a recipe rule re-quantises or casts it";
        }
    } else if (p0.ct_group) {
        /* CT-INT4: one group throughout, joined only along rows, as GPTQ. A symmetric weight's
         * codes become signed i4 (the offset removed at relayout); an asymmetric one keeps its u4
         * codes and has a u4 zero plane, one per group of K. The scale plane is as shipped. */
        out->imported = true;
        for (size_t k = 1; k < out->pieces.size() && out->imported; ++k)
            if (out->pieces[k]->ct_group != p0.ct_group ||
                out->scales[k]->rad_dtype != out->scales[0]->rad_dtype ||
                !out->pieces[k]->ct_zero != !p0.ct_zero) {
                out->imported = false;
                out->why = "its CT-INT4 pieces differ in group, scale dtype or zero point";
            }
        if (out->imported && d != 0 && out->pieces.size() > 1) {
            out->imported = false;
            out->why = "its CT-INT4 pieces are joined along a column, across their groups";
        }
        if (out->imported) {
            set_enc("affine", p0.ct_zero ? RAD_U4 : RAD_I4, out->scales[0]->rad_dtype, 1,
                    p0.ct_group, p0.ct_zero ? "zero" : nullptr, RAD_U4, 1, p0.ct_group);
            out->why = "it is CT-INT4, which rad-convert imports -- serve the container it writes";
        }
    } else if (!unscaled) {
        out->why = "some of its pieces carry a scale plane and some do not";
    } else if (dt == RAD_F8E4M3 || dt == RAD_F8E5M2) {
        out->why = "it is FP8 with no scale plane beside it";
    } else {
        out->trivial = rad_dtype_bits(dt) >= 8;
        if (out->trivial) out->enc = rad_enc_plain(dt);
        else out->why = std::string("it is ") + rad_dtype_name(dt);
    }
    return RAD_OK;
}

namespace {

/* ---------------------------------------------------------------- GGUF block types
 *
 * ggml block types decodable to f32. Their geometry lives in core/text; decoding lives here, where
 * weights are read. Q4_K, Q5_K and Q6_K are the K-quants the GGUF releases ship, IQ4_NL the
 * non-linear 4-bit, IQ2_XXS the 2-bit grid of NVIDIA's Nemotron-3.5-Bolt release. */
int ggml_rows_f32(uint32_t type, const uint8_t* p, int64_t n, float* dst) {
    lq::ggml::DequantFn dq = lq::ggml::dequant_of(type);
    if (!dq) return RAD_E_UNSUPPORTED;
    dq(p, dst, n);
    return RAD_OK;
}

/* Where flat element `i` of the joined tensor lives: which piece, and the element in it. A join
 * along dim d repeats, for each index of the dims before d, every piece's [d..] extent in turn. */
struct Joined {
    std::vector<int64_t> inner;   /* each piece's elements per outer index */
    int64_t total_inner = 0;
    int     n = 0;
    void init(const std::vector<const SrcTensor*>& pieces, int d) {
        n = (int)pieces.size();
        inner.assign((size_t)n, 1);
        total_inner = 0;
        for (int k = 0; k < n; ++k) {
            for (size_t i = (size_t)d; i < pieces[(size_t)k]->shape.size(); ++i)
                inner[(size_t)k] *= pieces[(size_t)k]->shape[i];
            total_inner += inner[(size_t)k];
        }
    }
    /* Visit [a, b) as runs that lie in one piece: f(piece, element in it, count, at). */
    template <class F> int walk(int64_t a, int64_t b, F f) const {
        while (a < b) {
            const int64_t o = a / total_inner;
            int64_t w = a % total_inner, k = 0;
            while (w >= inner[(size_t)k]) w -= inner[(size_t)k++];
            const int64_t run = std::min<int64_t>(b - a, inner[(size_t)k] - w);
            const int rc = f((int)k, o * inner[(size_t)k] + w, run);
            if (rc < 0) return rc;
            a += run;
        }
        return RAD_OK;
    }
};

/* An unsigned integer code dtype (u1 .. u12, u8, u16). */
bool unsigned_int_dt(uint32_t dt) {
    int sgn = 0;
    return dt == RAD_U8 || dt == RAD_U16 || (rad_dtype_packed_int(dt, &sgn) > 0 && !sgn);
}

/* The stored zero point (the signed one plus 8) of row `n`, group `g` of an asymmetric CT-INT4
 * piece: nibble n % 8 of word [n / 8, g]. */
int ct_zero_at(const SrcTensor& t, int64_t n, int64_t g) {
    const SrcTensor& z = *t.ct_zero;
    uint32_t w;
    std::memcpy(&w, (const uint8_t*)z.data + ((n / 8) * z.shape[1] + g) * 4, 4);
    return (int)((w >> ((n % 8) * 4)) & 0xFu);
}

/* One PEFT stacked-expert patch (LoraPatch's n_expert form) added into elements [e, e + n) of `t`,
 * `out` holding them in f32: each row's expert and its rank-r delta, rounded to the tensor's
 * dtype as the plain form does. */
static int lora_expert_rows(const SrcTensor& t, const LoraPatch& lp, int64_t e, int64_t n,
                            float* out) {
    const int64_t K = lp.K, r = lp.r, E = lp.n_expert;
    if (K <= 0 || r <= 0 || r > 64) return RAD_E_FORMAT;
    float bv[64];
    for (int64_t row = e / K; row <= (e + n - 1) / K; ++row) {
        const int64_t g = lp.b_row_off + row;
        const int64_t ex = lp.expert_rows ? lp.expert + g / lp.expert_rows : lp.expert;
        const int64_t lr = lp.expert_rows ? g % lp.expert_rows : g;
        if (ex < 0 || ex >= E) return RAD_E_SHAPE;
        for (int64_t j = 0; j < r; ++j)
            bv[j] = lp.scale * rad_load_f32(lp.b->data, lp.b->dtype, lr * (E * r) + j * E + ex);
        const int64_t c0 = std::max(e, row * K) - row * K;
        const int64_t c1 = std::min(e + n, (row + 1) * K) - row * K;
        for (int64_t c = c0; c < c1; ++c) {
            float acc = 0.0f;
            for (int64_t j = 0; j < r; ++j)
                if (bv[j] != 0.0f) acc += bv[j] * rad_load_f32(lp.a->data, lp.a->dtype, (ex * r + j) * K + c);
            float& o = out[row * K + c - e];
            const float v = o + acc;
            if (t.rad_dtype == RAD_F32) {
                o = v;
            } else {
                uint8_t tmp[4];
                rad_store_f32(tmp, t.rad_dtype, 0, v);
                o = rad_load_f32(tmp, t.rad_dtype, 0);
            }
        }
    }
    return RAD_OK;
}

/* `n` elements of a stored-dtype piece from element `e`, as f32. */

int piece_f32(const SrcTensor& t, int64_t e, int64_t n, float* out) {
    if (t.ct_group) {
        /* Element (row, k) of the logical [N, K] matrix is nibble k % 8 of word [row, k / 8]: less
         * 8 for a symmetric weight (the signed code), as stored for an asymmetric one (the zero
         * point is subtracted with the scale, ckpt_rows_f32). */
        const int64_t K = t.shape[1];
        const int off = t.ct_zero ? 0 : 8;
        for (int64_t i = 0; i < n; ++i) {
            const int64_t row = (e + i) / K, k = (e + i) % K;
            uint32_t w;
            std::memcpy(&w, (const uint8_t*)t.data + (row * (K / 8) + k / 8) * 4, 4);
            out[i] = (float)((int)((w >> ((k % 8) * 4)) & 0xFu) - off);
        }
        return RAD_OK;
    }
    if (t.gptq_bits) {
        /* Element (row, k) of the logical [N, K] matrix is field k % (32/bits) of word
         * [k / (32/bits), row], less the zero point. */
        const int64_t N = t.shape[0], K = t.shape[1];
        const int64_t per = 32 / t.gptq_bits;
        const uint32_t mask = (1u << t.gptq_bits) - 1u;
        const int zp = 1 << (t.gptq_bits - 1);
        for (int64_t i = 0; i < n; ++i) {
            const int64_t row = (e + i) / K, k = (e + i) % K;
            uint32_t w;
            std::memcpy(&w, (const uint8_t*)t.data + ((k / per) * N + row) * 4, 4);
            out[i] = (float)((int)((w >> ((k % per) * t.gptq_bits)) & mask) - zp);
        }
        return RAD_OK;
    }
    if (t.rad_dtype == RAD_DT_INVALID) {
        /* A GGUF block type: whole rows only (a row is whole blocks). */
        if (t.shape.empty()) return RAD_E_SHAPE;
        const int64_t cols = t.shape.back();
        if (cols <= 0 || e % cols || n % cols) return RAD_E_SHAPE;
        const int64_t rows = t.numel() / cols, rb = t.bytes / (rows ? rows : 1);
        return ggml_rows_f32(t.ggml, (const uint8_t*)t.data + (e / cols) * rb, n, out);
    }
    const uint8_t* p = (const uint8_t*)t.data;
    switch (t.rad_dtype) {
        case RAD_F32:
            if (n <= 0) return RAD_OK;
            std::memcpy(out, p + e * 4, (size_t)n * 4);
            break;
        case RAD_BF16: {
            /* bf16 is the top half of an f32; read via byte pointer + memcpy so unaligned
             * safetensors data sections stay free of alignment UB while still vectorising. */
            const uint8_t* q = p + e * 2;
            for (int64_t i = 0; i < n; ++i) {
                uint16_t h = 0;
                std::memcpy(&h, q + i * 2, 2);
                const uint32_t u = (uint32_t)h << 16;
                std::memcpy(out + i, &u, 4);
            }
            break;
        }
        case RAD_F16: case RAD_F8E4M3: case RAD_F8E5M2: case RAD_FP4E2M1:
        case RAD_I8: case RAD_U8: case RAD_I16: case RAD_I32: case RAD_U32: case RAD_U16:
        case RAD_I64:
            for (int64_t i = 0; i < n; ++i) out[i] = rad_load_f32(p, t.rad_dtype, e + i);
            break;
        default:
            return RAD_E_UNSUPPORTED;
    }
    if (n > 0 && !t.loras.empty()) {
        std::vector<float> Af, acc;
        for (const LoraPatch& lp : t.loras) {
            if (lp.n_expert > 0) {
                RAD_TRY(lora_expert_rows(t, lp, e, n, out));
                continue;
            }
            const int64_t K = lp.K;
            const int64_t r = lp.a->shape[0];
            const int64_t row_lo = e / K;
            const int64_t row_hi = (e + n - 1) / K;
            const int64_t col_lo = (row_lo == row_hi) ? (e % K) : 0;
            const int64_t col_hi = (row_lo == row_hi) ? ((e + n - 1) % K + 1) : K;
            const int64_t cw = col_hi - col_lo;
            Af.resize((size_t)(r * cw));
            for (int64_t j = 0; j < r; ++j)
                for (int64_t c = 0; c < cw; ++c)
                    Af[(size_t)(j * cw + c)] =
                        rad_load_f32(lp.a->data, lp.a->dtype, j * K + col_lo + c);
            acc.assign((size_t)cw, 0.0f);
            for (int64_t row = row_lo; row <= row_hi; ++row) {
                const int64_t r_start = row * K;
                const int64_t e0 = std::max(e, r_start);
                const int64_t e1 = std::min(e + n, r_start + K);
                const int64_t c0 = e0 - r_start;
                const int64_t c1 = e1 - r_start;
                const int64_t cnt = c1 - c0;
                const int64_t out_off = e0 - e;
                for (int64_t j = 0; j < r; ++j) {
                    const float b = lp.scale * rad_load_f32(lp.b->data, lp.b->dtype,
                                                            (lp.b_row_off + row) * r + j);
                    if (b == 0.f) continue;
                    const float* ar = Af.data() + (size_t)j * (size_t)cw + (size_t)(c0 - col_lo);
                    for (int64_t c = 0; c < cnt; ++c) acc[(size_t)c] += b * ar[c];
                }
                for (int64_t c = 0; c < cnt; ++c) {
                    const float v = out[out_off + c] + acc[(size_t)c];
                    if (t.rad_dtype == RAD_F32) {
                        out[out_off + c] = v;
                    } else {
                        uint8_t tmp[4];
                        rad_store_f32(tmp, t.rad_dtype, 0, v);
                        out[out_off + c] = rad_load_f32(tmp, t.rad_dtype, 0);
                    }
                    acc[(size_t)c] = 0.0f;
                }
            }
        }
    }
    return RAD_OK;
}

template <class OnValid, class OnPad>
int walk_padded(const CkptWeight& w, int64_t pos, int64_t end, OnValid&& on_valid, OnPad&& on_pad) {
    const SrcTensor& a = *w.pieces[0];
    const int d = w.concat_dim;
    int64_t inner = 1;
    for (uint32_t i = (uint32_t)d + 1; i < w.rank; ++i) inner *= w.shape[i];
    const int64_t valid_inner = a.shape[(size_t)d] * inner;
    const int64_t total_inner = w.shape[(size_t)d] * inner;
    while (pos < end) {
        const int64_t o = pos / total_inner;
        const int64_t rem = pos % total_inner;
        if (rem < valid_inner) {
            const int64_t run = std::min<int64_t>(end - pos, valid_inner - rem);
            const int rc = on_valid(a, o * valid_inner + rem, run);
            if (rc < 0) return rc;
            pos += run;
        } else {
            const int64_t run = std::min<int64_t>(end - pos, total_inner - rem);
            on_pad(run);
            pos += run;
        }
    }
    return RAD_OK;
}

/* Inverse (and forward: H4 is symmetric and orthogonal) of ComfyUI's ConvRot regular Hadamard
 * transform over one g-element group (g a power of 4): Kronecker product of
 *   1/2 * [[ 1,  1,  1, -1],
 *          [ 1,  1, -1,  1],
 *          [ 1, -1,  1,  1],
 *          [-1,  1,  1,  1]]. */
void convrot_hadamard_inplace(float* v, int64_t g) {
    for (int64_t s = 1; s < g; s *= 4) {
        for (int64_t b = 0; b < g; b += 4 * s) {
            for (int64_t i = 0; i < s; ++i) {
                const double a0 = v[b + i];
                const double a1 = v[b + s + i];
                const double a2 = v[b + 2 * s + i];
                const double a3 = v[b + 3 * s + i];
                v[b + i]         = (float)(0.5 * ( a0 + a1 + a2 - a3));
                v[b + s + i]     = (float)(0.5 * ( a0 + a1 - a2 + a3));
                v[b + 2 * s + i] = (float)(0.5 * ( a0 - a1 + a2 + a3));
                v[b + 3 * s + i] = (float)(0.5 * (-a0 + a1 + a2 + a3));
            }
        }
    }
}

}  /* namespace */

int ckpt_rows_f32(const CkptWeight& w, int64_t r0, int64_t nr, float* out, std::string* why) {
    auto refuse = [&](int rc, std::string m) {
        if (why) *why = std::move(m);
        return rc;
    };
    if (r0 < 0 || nr < 0 || r0 > w.rows || nr > w.rows - r0) return refuse(RAD_E_SHAPE, "rows out of range");
    if (w.full) {
        const CkptWeight& f = *w.full;
        const int64_t kept = w.keep_dim == 0 ? w.rows : w.cols, whole = w.keep_dim == 0 ? f.rows : f.cols;
        if (!w.keep || (int64_t)w.keep->size() != kept)
            return refuse(RAD_E_STATE, "'" + w.name + "' is narrowed and nothing says to which units");
        const int32_t* k = w.keep->data();
        for (int64_t i = 0; i < kept; ++i)
            if (k[i] < -1 || k[i] >= whole)
                return refuse(RAD_E_SHAPE, "'" + w.name + "' does not hold the units it is narrowed to");
        if (w.keep_dim == 0) {
            for (int64_t i = r0; i < r0 + nr;) {      /* one read a run of neighbours */
                int64_t n = 1;
                if (k[i] < 0) {
                    std::memset(out + (i - r0) * w.cols, 0, (size_t)w.cols * sizeof(float));
                    ++i;
                    continue;
                }
                while (i + n < r0 + nr && k[i + n] == k[i] + n) ++n;
                const int rc = ckpt_rows_f32(f, k[i], n, out + (i - r0) * w.cols, why);
                if (rc != RAD_OK) return rc;
                i += n;
            }
            return RAD_OK;
        }
        constexpr int64_t kStep = 256;
        std::vector<float> buf((size_t)(std::min(nr, kStep) * f.cols));
        for (int64_t r = 0; r < nr; r += kStep) {
            const int64_t n = std::min(kStep, nr - r);
            const int rc = ckpt_rows_f32(f, r0 + r, n, buf.data(), why);
            if (rc != RAD_OK) return rc;
            for (int64_t i = 0; i < n; ++i)
                for (int64_t c = 0; c < kept; ++c)
                    out[(r + i) * kept + c] = k[c] < 0 ? 0.0f : buf[(size_t)(i * f.cols + k[c])];
        }
        return RAD_OK;
    }
    /* A rotated weight's codes are in the rotated basis; its f32 value needs the container's tables
     * to decode, and nothing re-quantises it. */
    if (w.paro)
        return refuse(RAD_E_UNSUPPORTED, "'" + w.name + "' is a ParoQuant weight, stored rotated; "
                                         "it is kept as it is and has no f32 view here");
    if (!w.derived.empty()) {
        std::memcpy(out, w.derived.data() + r0 * w.cols, (size_t)(nr * w.cols) * sizeof(float));
        return RAD_OK;
    }
    if (w.padded) {
        int64_t at = 0;
        return walk_padded(
            w, r0 * w.cols, (r0 + nr) * w.cols,
            [&](const SrcTensor& a, int64_t e, int64_t run) {
                if (piece_f32(a, e, run, out + at) < 0)
                    return refuse(RAD_E_FORMAT, "'" + a.name + "' cannot be read as f32");
                at += run;
                return (int)RAD_OK;
            },
            [&](int64_t run) {
                std::fill_n(out + at, (size_t)run, 0.0f);
                at += run;
            });
    }
    if (w.wnorm) {
        const SrcTensor& v = *w.pieces[0];
        if (piece_f32(v, r0 * w.cols, nr * w.cols, out) < 0)
            return refuse(RAD_E_FORMAT, "'" + v.name + "' cannot be read as f32");
        /* View rows per dim-0 slice: the dims between the first and the last. */
        if (w.wnorm_scale.empty())
            return refuse(RAD_E_FORMAT, "'" + w.name + "' has no weight-norm scales");
        const int64_t rps = w.rows / (int64_t)w.wnorm_scale.size();
        if (rps <= 0 || w.rows % (int64_t)w.wnorm_scale.size() != 0)
            return refuse(RAD_E_SHAPE, "'" + w.name + "' has invalid weight-norm rows");
        for (int64_t r = 0; r < nr; ++r) {
            const float f = w.wnorm_scale[(size_t)((r0 + r) / rps)];
            for (int64_t c = 0; c < w.cols; ++c) out[r * w.cols + c] *= f;
        }
        return RAD_OK;
    }
    Joined j;
    j.init(w.pieces, w.concat_dim);
    /* Runs arrive in order, so the cursor is the count already written. */
    int64_t at = 0;
    const int rc = j.walk(r0 * w.cols, (r0 + nr) * w.cols, [&](int k, int64_t e, int64_t n) {
        const int s = piece_f32(*w.pieces[(size_t)k], e, n, out + at);
        at += n;
        return s;
    });
    if (rc < 0)
        return refuse(rc, "'" + w.pieces[0]->name + "' is stored in a form that cannot be read "
                          "as f32 (" + (w.pieces[0]->rad_dtype == RAD_DT_INVALID
                                            ? std::string(gguf_dtype(w.pieces[0]->ggml)
                                                              ? gguf_dtype(w.pieces[0]->ggml)->name
                                                              : "?")
                                            : std::string(rad_dtype_name(w.pieces[0]->rad_dtype))) +
                          ")");
    /* An imported code times its group's shipped scale: GPTQ's scales are [groups, N] (row r's are
     * a column), CT-INT4's are [N, groups] (a row), and an asymmetric CT-INT4 code has its
     * group's zero point subtracted first, (q - zero) * scale. Both factors are small integers
     * times one float, so the f32 value is exact. An NVFP4 import has neither group and takes the
     * scale-plane form below. */
    if (w.imported && (w.pieces[0]->gptq_group || w.pieces[0]->ct_group)) {
        int64_t base = 0;
        for (size_t k = 0; k < w.pieces.size(); ++k) {
            const SrcTensor& pk = *w.pieces[k];
            const SrcTensor& sk = *w.scales[k];
            const int64_t pr = pk.shape[0];
            for (int64_t r = std::max(r0, base); r < std::min(r0 + nr, base + pr); ++r)
                for (int64_t c = 0; c < w.cols; ++c) {
                    float& v = out[(r - r0) * w.cols + c];
                    if (pk.ct_zero) v -= (float)ct_zero_at(pk, r - base, c / pk.ct_group);
                    v *= rad_load_f32(
                        sk.data, sk.rad_dtype,
                        pk.ct_group ? (r - base) * (w.cols / pk.ct_group) + c / pk.ct_group
                                    : (c / pk.gptq_group) * pr + (r - base));
                }
            base += pr;
        }
        return RAD_OK;
    }
    /* A code times its scale-plane element (FP8's block or row scale, MXFP4's exponent, NVFP4's
     * folded scale). Pieces join along rows, so logical row r takes its covering piece's plane.
     * A weight whose planes ckpt_resolve could not state an encoding for (mixed shapes, a
     * column join, a piece without a plane) is refused rather than read with a guessed block. */
    bool has_scale = false;
    for (const SrcTensor* s : w.scales)
        if (s) { has_scale = true; break; }
    if (has_scale) {
        if (w.enc.n_planes < 2)
            return refuse(RAD_E_UNSUPPORTED, "'" + w.name + "' has a scale plane with no stated "
                                             "encoding" + (w.why.empty() ? "" : ": " + w.why));
        /* A block extent of 0 is the whole extent (one scale per row or per column). */
        const int64_t br0 = w.enc.plane[1].block[0], bc0 = w.enc.plane[1].block[1];
        int64_t base = 0;
        for (size_t k = 0; k < w.pieces.size(); ++k) {
            const SrcTensor& pk = *w.pieces[k];
            const SrcTensor& sk = *w.scales[k];
            int64_t pr = 0, pc = 0;
            rad_enc_view((uint32_t)pk.shape.size(), pk.shape.data(), &pr, &pc);
            const int64_t br = br0 > 0 ? br0 : pr, bc = bc0 > 0 ? bc0 : pc;
            const int64_t sc = (pc + bc - 1) / bc;
            /* A piece's single scale (FP8 per tensor) covers every one of its rows. */
            const bool one = per_tensor_scale(sk, pr);
            const float lv = k < w.levels.size() && w.levels[k]
                                 ? rad_load_f32(w.levels[k]->data, RAD_F32, 0) : 1.0f;
            for (int64_t r = std::max(r0, base); r < std::min(r0 + nr, base + pr); ++r)
                for (int64_t c = 0; c < w.cols; ++c) {
                    /* Scale, then level: the order the golden reference multiplies in, so the
                     * product rounds the same way (a combined factor differs in the last bit). */
                    out[(r - r0) * w.cols + c] *=
                        rad_load_f32(sk.data, sk.rad_dtype,
                                     one ? 0 : ((r - base) / br) * sc + c / bc);
                    out[(r - r0) * w.cols + c] *= lv;
                }
            base += pr;
        }
    }
    /* Undo ComfyUI's ConvRot grouped regular Hadamard rotation along K per piece after scaling. */
    {
        int64_t base = 0;
        for (size_t k = 0; k < w.pieces.size(); ++k) {
            const SrcTensor& pk = *w.pieces[k];
            int64_t pr = 0, pc = 0;
            rad_enc_view((uint32_t)pk.shape.size(), pk.shape.data(), &pr, &pc);
            if (pk.convrot_group > 0) {
                const int64_t g = pk.convrot_group;
                if (w.cols % g != 0)
                    return refuse(RAD_E_SHAPE, "'" + pk.name + "' width does not divide by "
                                               "convrot_groupsize " + std::to_string(g));
                for (int64_t r = std::max(r0, base); r < std::min(r0 + nr, base + pr); ++r) {
                    float* row = out + (r - r0) * w.cols;
                    for (int64_t col = 0; col < w.cols; col += g)
                        convrot_hadamard_inplace(row + col, g);
                }
            }
            base += pr;
        }
    }
    return RAD_OK;
}

int ckpt_narrow(CkptWeight* w, int dim, int64_t n, std::string* why) {
    if (!w || w->full || w->rank != 2 || dim < 0 || dim > 1 || n <= 0 || n > w->shape[dim]) {
        if (why) *why = "'" + (w ? w->name : std::string()) + "' cannot be narrowed to " +
                        std::to_string(n) + (dim ? " columns" : " rows");
        return RAD_E_SHAPE;
    }
    auto whole = std::make_shared<const CkptWeight>(*w);
    w->full = std::move(whole);
    w->keep_dim = dim;
    w->shape[dim] = n;
    (dim ? w->cols : w->rows) = n;
    w->trivial = w->imported = false;
    w->enc = RadEncoding{};
    w->why = "it is narrowed to its live units, which only a quantiser rule writes";
    return RAD_OK;
}

int ckpt_import_form_parse(const std::vector<std::pair<std::string, std::string>>& options,
                           ImportForm* f, std::string* why) {
    auto refuse = [&](std::string m) {
        if (why) *why = std::move(m);
        return (int)RAD_E_INVAL;
    };
    for (const auto& [k, v] : options) {
        uint32_t* dt = k == "codes" ? &f->codes : k == "zero" ? &f->zero
                     : k == "scale" ? &f->scale : nullptr;
        if (dt) {
            *dt = rad_dtype_parse(v.c_str());
            if (*dt == RAD_DT_INVALID) return refuse("import's " + k + "=" + v + " is not a dtype");
        } else if (k == "block") {
            long long a = 0, b = 0;
            char x = 0, tail = 0;
            if (std::sscanf(v.c_str(), "%lld%c%lld%c", &a, &x, &b, &tail) != 3 || x != 'x' ||
                a < 1 || b < 1)
                return refuse("import's block=" + v + " is not ROWSxCOLS");
            f->block[0] = a;
            f->block[1] = b;
        } else {
            return refuse("the import rule takes codes=, zero=, scale= and block=, not " + k);
        }
    }
    return RAD_OK;
}

int ckpt_import_form(CkptWeight* w, const ImportForm& f, std::string* why) {
    auto refuse = [&](int rc, std::string m) {
        if (why) *why = std::move(m);
        return rc;
    };
    char en[160];
    rad_enc_format(&w->enc, en, sizeof en);
    if (w->pieces.empty() || w->paro || w->wnorm || !w->derived.empty())
        return refuse(RAD_E_FORMAT, "'" + w->name + "' is " + en + ", which the import rule does "
                                    "not re-express");
    if (rad_enc_is(&w->enc, "plain"))
        return refuse(RAD_E_UNSUPPORTED, "'" + w->name + "' ships as plain " + en +
                                         ", with nothing quantised to re-express");
    const SrcTensor& p0 = *w->pieces[0];
    const RadEncPlane* sp = rad_enc_plane(&w->enc, "scale");
    auto float_dt = [](uint32_t d) { return d == RAD_F16 || d == RAD_BF16 || d == RAD_F32; };
    if (f.scale != RAD_DT_INVALID && !float_dt(f.scale))
        return refuse(RAD_E_INVAL, std::string("the import rule's scale=") +
                                   rad_dtype_name(f.scale) + " is not f16, bf16 or f32");
    const uint32_t sdt = f.scale != RAD_DT_INVALID ? f.scale
                       : sp ? sp->dtype : (uint32_t)RAD_DT_INVALID;

    /* Every shipped scale once, as f32, with whether `sdt` holds it. */
    auto count = [&](const SrcTensor& s) {
        const int64_t n = s.shape.empty() ? 1 : s.numel();
        for (int64_t i = 0; i < n; ++i) {
            const float v = rad_load_f32(s.data, s.rad_dtype, i);
            uint8_t b[4];
            rad_store_f32(b, sdt, 0, v);
            const float r = rad_load_f32(b, sdt, 0);
            if (r != v) {
                ++w->rounded;
                if (v != 0.0f) w->max_rel = std::max(w->max_rel, (double)std::fabs((r - v) / v));
            }
        }
    };
    w->rounded = 0;
    w->max_rel = 0;
    RadEncoding e{};
    rad_enc_copy_str(e.scheme, "affine");

    if (w->imported && (p0.gptq_group || p0.ct_group)) {
        /* An integer grid: GPTQ's or CT-INT4's codes, a scale per group and, when asymmetric, a
         * zero point. */
        const int bits = p0.ct_group ? 4 : p0.gptq_bits;
        const bool asym = p0.ct_zero != nullptr;
        if (f.block[0] || f.block[1])
            return refuse(RAD_E_INVAL, "'" + w->name + "' is an integer grid (" + en + "); the "
                                       "import rule's block= re-grids an FP8 scale, not a group");
        int sgn = 0;
        /* codes=i8 over a symmetric int4 grid: each code sign-extended to a byte under the scale
         * it has, so every value is the one shipped, in the form an int8 GEMM reads. */
        const bool widen = bits == 4 && !asym && f.codes == RAD_I8;
        const bool unsign = !widen && (asym || f.codes != RAD_DT_INVALID);
        if (f.codes != RAD_DT_INVALID && !widen &&
            (rad_dtype_packed_int(f.codes, &sgn) != bits || sgn) && !(bits == 8 && f.codes == RAD_U8))
            return refuse(RAD_E_INVAL, std::string("the import rule's codes=") +
                                       rad_dtype_name(f.codes) + " is not the unsigned " +
                                       std::to_string(bits) + "-bit dtype of '" + w->name + "' (" +
                                       en + ")");
        if (!unsign && f.zero != RAD_DT_INVALID)
            return refuse(RAD_E_INVAL, "'" + w->name + "' is a symmetric grid (" + en + ") and has "
                                       "no zero point for zero= to store; codes=u" +
                                       std::to_string(bits) + " makes one");
        const uint32_t zdt = f.zero != RAD_DT_INVALID ? f.zero
                           : asym ? (uint32_t)RAD_U4 : (uint32_t)RAD_DT_INVALID;
        if (unsign && zdt == RAD_DT_INVALID)
            return refuse(RAD_E_INVAL, "the import rule's codes=" + std::string(rad_dtype_name(f.codes)) +
                                       " makes '" + w->name + "' unsigned and needs zero= for the "
                                       "zero point " + std::to_string(1 << (bits - 1)));
        if (unsign && !(unsigned_int_dt(zdt) && rad_dtype_bits(zdt) >= bits))
            return refuse(RAD_E_INVAL, std::string("the import rule's zero=") + rad_dtype_name(zdt) +
                                       " does not hold the " + std::to_string(bits) +
                                       "-bit zero points of '" + w->name + "'");
        const int64_t gs = sp->block[1];
        const uint32_t cdt = widen ? (uint32_t)RAD_I8
                           : unsign ? (uint32_t)(bits == 4 ? RAD_U4 : RAD_U8) : w->enc.plane[0].dtype;
        rad_enc_add_plane(&e, "codes", cdt, 1, 1);
        rad_enc_add_plane(&e, "scale", sdt, 1, gs);
        if (unsign) rad_enc_add_plane(&e, "zero", zdt, 1, gs);
        for (const SrcTensor* s : w->scales) count(*s);
    } else if ((w->enc.plane[0].dtype == RAD_F8E4M3 || w->enc.plane[0].dtype == RAD_F8E5M2) &&
               sp && sp->block[0] == 1 && sp->block[1] == 0) {
        /* FP8 with a scale per row or per tensor. */
        if (f.codes != RAD_DT_INVALID || f.zero != RAD_DT_INVALID)
            return refuse(RAD_E_INVAL, "'" + w->name + "' is FP8 (" + en + "), with no integer "
                                       "codes or zero point for codes= or zero=");
        const int64_t br = f.block[0] ? f.block[0] : 1, bc = f.block[1];
        if (br < 1 || bc < 0)
            return refuse(RAD_E_INVAL, "the import rule's block= is not rows x columns");
        /* Each block's rows must share one scale: a per-tensor piece's rows all do, and a block
         * may not straddle two pieces; per-row scales must agree within a block. */
        int64_t base = 0;
        for (size_t p = 0; p < w->pieces.size(); ++p) {
            const SrcTensor& s = *w->scales[p];
            int64_t pr = 0, pc_unused = 0;
            rad_enc_view((uint32_t)w->pieces[p]->shape.size(), w->pieces[p]->shape.data(), &pr,
                         &pc_unused);
            const bool one = per_tensor_scale(s, pr);
            if (br > 1 && (base % br || (p + 1 < w->pieces.size() && (base + pr) % br)))
                return refuse(RAD_E_SHAPE, "'" + w->pieces[p]->name + "' starts or ends inside a " +
                                           std::to_string(br) + "-row block of '" + w->name + "'");
            if (!one)
                for (int64_t r = 0; r < pr; ++r)
                    if (rad_load_f32(s.data, s.rad_dtype, r) !=
                        rad_load_f32(s.data, s.rad_dtype, r - r % br))
                        return refuse(RAD_E_FORMAT, "'" + s.name + "' gives rows " +
                                                    std::to_string(r - r % br) + " and " +
                                                    std::to_string(r) + " of one " +
                                                    std::to_string(br) + "-row block different "
                                                    "scales, which one block scale cannot hold");
            count(s);
            base += pr;
        }
        rad_enc_add_plane(&e, "codes", w->enc.plane[0].dtype, 1, 1);
        rad_enc_add_plane(&e, "scale", sdt, br, bc);
    } else {
        return refuse(RAD_E_FORMAT, "'" + w->name + "' is " + en + "; the import rule re-expresses "
                                    "an integer grid (GPTQ, CT-INT4) or an FP8 weight with a scale "
                                    "per row or per tensor");
    }
    if (!rad_enc_valid(&e))
        return refuse(RAD_E_FORMAT, "the import rule's form of '" + w->name + "' is malformed");
    w->enc = e;
    w->form = f;
    w->imported = true;
    w->trivial = false;
    w->why = "it is re-expressed by an import rule";
    return RAD_OK;
}


int Checkpoint::bailingmoe3_layouts() {
    /* The release GGUF keeps layouts the plugin's names cannot spell through the row and slice
     * maps. The MLA layers' latent projections are head-last: k_b [128, 512, heads] and
     * v_b [512, 128, heads] (a 128-row k block and a 128-row v block a head), where the plugin
     * reads one interleaved kv_b [heads * 2 * 128, 512] -- head h's k rows [2 * 128 * h,
     * + 128), its v rows the next 128. The MoE layers' routed stacks are expert-last (gate and
     * up [ff, emb, E], down [emb, ff, E]); the reader's fastest-first flip orients them, and
     * the block's split-stacked source slices one expert off the flipped [E, ...] stack, so
     * they stay where they are. Everything the flip already hands over in the plugin's
     * orientation (the shared expert, the KDA and the norms) needs only a name, which the
     * plugin takes from the gguf_source meta. */
    const int64_t n_layer = meta_.m.n_layers;
    /* A metadata value that is not a whole number refuses the container, like an out-of-range
     * one below (std::stoll would throw out of the open). */
    int64_t group = 0, dense = 0, heads = 0, latent = 0, ff = 0, n_expert = 0;
    auto number = [&](const char* key, int64_t fallback, int64_t* out) {
        const char* v = meta_.get(key);
        if (!v) { *out = fallback; return true; }
        char* end = nullptr;
        errno = 0;
        const long long x = std::strtoll(v, &end, 10);
        if (end == v || *end != '\0' || errno != 0) {
            RAD_ERR("%s: '%s' is not a whole number", key, v);
            return false;
        }
        *out = x;
        return true;
    };
    if (!number("layer_group_size", 4, &group) || !number("first_k_dense_replace", 1, &dense) ||
        !number("num_attention_heads", 16, &heads) || !number("kv_lora_rank", 512, &latent) ||
        !number("moe_intermediate_size", 512, &ff) || !number("num_experts", 0, &n_expert))
        return RAD_E_FORMAT;
    /* The experts' third axis is the embedding width, not the dense feed-forward's. */
    const int64_t emb = meta_.m.n_embd;
    /* Every loop below walks to n_layer on the open path, so the counts must be bounded HERE:
     * a GGUF claiming 2^62 layers would spend centuries in name probes, never answering, never
     * refusing -- a hostile container's hang, not a slow load. No real model of this family is
     * near 4096 layers. And the MoE suffix loop starts at the dense prefix, so the prefix must
     * lie inside the stack: negative opens a walk of twice the range, beyond the end is a
     * container that means nothing by it. The head and rank caps are the same discipline one
     * order down: the rebuild's products (heads * (nope + rope) rows, heads * 256 * latent
     * bytes of fused kv) are computed in int64 and handed to vectors sized through size_t, and
     * a product past that type's range truncates to a small allocation the copy then overruns.
     * No family model is near 4096 heads or ranks; 256 rope dimensions is already
     * far past what the rope kernel addresses. */
    if (n_layer < 1 || n_layer > 4096 || dense < 0 || dense > n_layer ||
        group < 2 || group > n_layer || heads < 1 || heads > 4096 ||
        latent < 1 || latent > 4096 || ff < 1 || emb < 1)
        return RAD_E_FORMAT;

    /* Decode a whole source tensor to f32: a block type row by row, a plain one a copy. */
    auto whole = [&](const SrcTensor* t, std::vector<float>& dst) -> int {
        const int64_t n = t->numel();
        dst.resize((size_t)n);
        return piece_f32(*t, 0, n, dst.data());
    };
    auto add = [&](const std::string& name, std::vector<int64_t> shape,
                   std::vector<float>&& v) -> int {
        if (index_.count(name)) return RAD_OK;   /* the checkpoint already spells it */
        SrcTensor s;
        s.name      = name;
        s.rad_dtype = RAD_F32;
        s.shape     = std::move(shape);
        s.owned     = std::move(v);
        s.data      = s.owned.data();
        s.bytes     = (int64_t)(s.owned.size() * sizeof(float));
        index_.emplace(s.name, tensors_.size());
        tensors_.push_back(std::move(s));
        return RAD_OK;
    };

    /* The exporter's ssm_a is exp(A_log) (llama.cpp's bailingmoe3 modify_tensors); the KDA
     * kernel exponentiates internally, so the container wants the log values back. */
    for (int64_t l = 0; l < n_layer; ++l) {
        if ((l + 1) % group == 0) continue;   /* the MLA layers carry no ssm_a */
        const SrcTensor* sa = find(fmt("blk.%lld.ssm_a", (long long)l));
        if (!sa) continue;
        std::vector<float> a3, raw;
        RAD_TRY(whole(sa, a3));
        raw.resize(a3.size());
        for (size_t i = 0; i < a3.size(); ++i)
            raw[i] = std::log(a3[i] > 0.0f ? a3[i] : 1.0f);
        RAD_TRY(add(fmt("blk.%lld.ssm_a_raw", (long long)l), sa->shape, std::move(raw)));
    }

    for (int64_t l = 1; l < n_layer; ++l) {
        if ((l + 1) % group) continue;   /* the MLA layers */
        const std::string kn = fmt("blk.%lld.attn_k_b.weight", (long long)l);
        const std::string vn = fmt("blk.%lld.attn_v_b.weight", (long long)l);
        const SrcTensor* k = find(kn);
        const SrcTensor* v = find(vn);
        if (!k || !v) continue;
        if (k->shape.size() != 3 || v->shape.size() != 3 || k->shape[0] != heads ||
            k->shape[1] != latent || k->shape[2] != 128 || v->shape[0] != heads ||
            v->shape[1] != 128 || v->shape[2] != latent)
            return RAD_E_SHAPE;
        std::vector<float> k3, v3, fused;
        RAD_TRY(whole(k, k3));
        RAD_TRY(whole(v, v3));
        fused.assign((size_t)(heads * (2 * 128) * latent), 0.0f);
        for (int64_t h = 0; h < heads; ++h)
            for (int64_t d = 0; d < 128; ++d) {
                /* k_b's head block [latent, 128] transposed into the 128 k rows. */
                for (int64_t l2 = 0; l2 < latent; ++l2)
                    fused[((h * 2 + 0) * 128 + d) * latent + l2] = k3[((h * latent + l2) * 128) + d];
                /* v_b's head block [128, latent] already runs its v rows. */
                std::memcpy(&fused[((h * 2 + 1) * 128 + d) * latent],
                            &v3[((h * 128 + d) * latent)], (size_t)latent * sizeof(float));
            }
        RAD_TRY(add(fmt("blk.%lld.attn_kv_b.weight", (long long)l),
                    { heads * 2 * 128, latent }, std::move(fused)));
        /* q_b is one [heads * (nope + rope), q_lora] matrix the plugin row-maps; a quantised
         * source cannot be row-mapped, so split it into the plain nope and rope blocks. The
         * per-head boundary comes from the meta the reader republished, so the split only runs
         * when the geometry is the one the plugin will consume. */
        int64_t qn = 0, qr = 0;
        if (!number("qk_nope_head_dim", 0, &qn) || !number("qk_rope_head_dim", 0, &qr))
            return RAD_E_FORMAT;
        const SrcTensor* qb = find(fmt("blk.%lld.attn_q_b.weight", (long long)l));
        /* The row product is checked, not trusted: heads and the two rope widths arrive from
         * the container, and a wrapped product that happened to equal the tensor's rows would
         * run the split at the wrong per-head boundary. */
        int64_t w = 0, qb_rows = 0;
        if (qb && qb->shape.size() == 2 && qb->shape[1] > 0 && qn > 0 && qr > 0 &&
            !__builtin_add_overflow(qn, qr, &w) && !__builtin_mul_overflow(heads, w, &qb_rows) &&
            qb->shape[0] == qb_rows) {
            const int64_t ql = qb->shape[1];
            std::vector<float> q3, nblk, rblk;
            RAD_TRY(whole(qb, q3));
            nblk.assign((size_t)(heads * qn) * ql, 0.0f);
            rblk.assign((size_t)(heads * qr) * ql, 0.0f);
            for (int64_t h = 0; h < heads; ++h) {
                std::memcpy(&nblk[(h * qn) * ql], &q3[(h * w) * ql], (size_t)(qn * ql) * sizeof(float));
                std::memcpy(&rblk[(h * qr) * ql], &q3[(h * w + qn) * ql], (size_t)(qr * ql) * sizeof(float));
            }
            RAD_TRY(add(fmt("blk.%lld.attn_q_b_nope.weight", (long long)l), { heads * qn, ql }, std::move(nblk)));
            RAD_TRY(add(fmt("blk.%lld.attn_q_b_rope.weight", (long long)l), { heads * qr, ql }, std::move(rblk)));
        }
    }
    for (int64_t l = dense; l < n_layer; ++l) {
        if (n_expert < 1) continue;
        /* The routed stacks stay where they are: the block's split-stacked source
         * (gate, up, down per expert, a dim-0 slice each) slices the reader's flipped
         * [E, ff, emb] / [E, emb, ff] tensors directly. Only the shared expert needs
         * re-spelling under the block's prefix: copies, the reader's flip already
         * orienting them. */
        const char* sh[3] = { "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp" };
        const char* shd[3] = { "mlp.shared_experts.gate_proj.weight",
                               "mlp.shared_experts.up_proj.weight",
                               "mlp.shared_experts.down_proj.weight" };
        for (int q = 0; q < 3; ++q) {
            const SrcTensor* t = find(fmt("blk.%lld.%s.weight", (long long)l, sh[q]));
            if (!t) continue;
            std::vector<float> v;
            RAD_TRY(whole(t, v));
            RAD_TRY(add(fmt("blk.%lld.%s", (long long)l, shd[q]), t->shape, std::move(v)));
        }
    }
    return RAD_OK;
}

int Checkpoint::nemotronh_layouts() {
    /* meta_from_gguf derived the block of each layer (hybrid_override_pattern) from the GGUF's
     * per-layer KV heads, widths and routers; each tensor is placed by the block it is in. */
    const char* pat = meta_.get("hybrid_override_pattern");
    const std::string pattern = pat ? pat : "";
    const int64_t n_layer = meta_.m.n_layers, hd = meta_.m.head_dim;
    const int64_t n_expert = meta_.m.n_expert;
    if ((int64_t)pattern.size() != n_layer || hd <= 0 || hd % 2) return RAD_E_FORMAT;

    std::vector<SrcTensor> out;
    std::vector<std::string> refused;
    out.reserve(tensors_.size());
    /* `t` under `name`, the same bytes; `shape` re-reads them in the release's shape (a vector
     * llama.cpp stores [n, 1], the norm's groups it stores [groups, width]). */
    /* A GGUF may state unit dimensions above a tensor's own (llama-quantize writes the expert
     * stacks at four); they are dropped down to the tensor's rank. */
    auto squeezed = [](std::vector<int64_t> shape, size_t rank) {
        while (shape.size() > rank && shape.front() == 1) shape.erase(shape.begin());
        return shape;
    };
    auto put = [&](const SrcTensor& t, std::string name, std::vector<int64_t> shape = {}) {
        SrcTensor s;
        s.name = std::move(name);
        s.ggml = t.ggml;
        s.rad_dtype = t.rad_dtype;
        s.shape = shape.empty() ? squeezed(t.shape, 2) : std::move(shape);
        s.data = t.data;
        s.bytes = t.bytes;
        out.push_back(std::move(s));
    };
    /* A vector under `name`, [n] as in the release: a rank takes its share of it by element. */
    auto put_vec = [&](const SrcTensor& t, std::string name) {
        put(t, std::move(name), squeezed(t.shape, 1));
    };
    for (const SrcTensor& t : tensors_) {
        const std::string& n = t.name;
        if (n == "token_embd.weight") { put(t, "backbone.embeddings.weight"); continue; }
        if (n == "output_norm.weight") { put_vec(t, "backbone.norm_f.weight"); continue; }
        if (n == "output.weight") { put(t, "lm_head.weight"); continue; }
        long long l = -1;
        int used = 0;
        if (std::sscanf(n.c_str(), "blk.%lld.%n", &l, &used) != 1 || used <= 0 || l < 0 ||
            l >= n_layer) {
            refused.push_back(n);
            continue;
        }
        const std::string rest = n.substr((size_t)used);
        const char kind = pattern[(size_t)l];
        const std::string pre = fmt("backbone.layers.%lld.", l), mx = pre + "mixer.";
        if (rest == "attn_norm.weight") { put_vec(t, pre + "norm.weight"); continue; }
        if (kind == 'M') {
            if (rest == "ssm_in.weight") { put(t, mx + "in_proj.weight"); continue; }
            if (rest == "ssm_conv1d.weight") { put(t, mx + "conv1d.weight"); continue; }
            if (rest == "ssm_conv1d.bias") { put_vec(t, mx + "conv1d.bias"); continue; }
            if (rest == "ssm_dt.bias") { put_vec(t, mx + "dt_bias"); continue; }
            if (rest == "ssm_d") { put(t, mx + "D", { t.numel() }); continue; }
            if (rest == "ssm_norm.weight") { put(t, mx + "norm.weight", { t.numel() }); continue; }
            if (rest == "ssm_out.weight") { put(t, mx + "out_proj.weight"); continue; }
            if (rest == "ssm_a") {
                /* llama.cpp writes -exp(A_log) (NemotronHModel.modify_tensors); the release and
                 * the plugin hold A_log. */
                const int64_t h = t.numel();
                std::vector<float> a((size_t)h);
                if (h <= 0 || piece_f32(t, 0, h, a.data()) != RAD_OK) {
                    RAD_ERR("nemotron_h_moe: '%s' cannot be read as f32", n.c_str());
                    return RAD_E_FORMAT;
                }
                for (int64_t i = 0; i < h; ++i) {
                    if (!(a[(size_t)i] < 0.0f) || !std::isfinite(a[(size_t)i])) {
                        RAD_ERR("nemotron_h_moe: '%s' holds %g at %lld, and llama.cpp writes "
                                "-exp(A_log), which is negative", n.c_str(), (double)a[(size_t)i],
                                (long long)i);
                        return RAD_E_FORMAT;
                    }
                    a[(size_t)i] = std::log(-a[(size_t)i]);
                }
                SrcTensor s;
                s.name = mx + "A_log";
                s.rad_dtype = RAD_F32;
                s.shape = { h };
                s.owned = std::move(a);
                s.data = s.owned.data();
                s.bytes = h * (int64_t)sizeof(float);
                out.push_back(std::move(s));
                continue;
            }
        } else if (kind == 'E') {
            if (rest == "ffn_gate_inp.weight") { put(t, mx + "gate.weight"); continue; }
            if (rest == "exp_probs_b.bias") {
                put_vec(t, mx + "gate.e_score_correction_bias");
                continue;
            }
            if (rest == "ffn_up_shexp.weight") { put(t, mx + "shared_experts.up_proj.weight"); continue; }
            if (rest == "ffn_down_shexp.weight") { put(t, mx + "shared_experts.down_proj.weight"); continue; }
            if (rest == "ffn_latent_down.weight") { put(t, mx + "fc1_latent_proj.weight"); continue; }
            if (rest == "ffn_latent_up.weight") { put(t, mx + "fc2_latent_proj.weight"); continue; }
            if (rest == "ffn_up_exps.weight" || rest == "ffn_down_exps.weight") {
                /* The release stores the experts one by one, which the plugin reads (ungated
                 * experts are padded one by one): one view of the stack an expert. */
                const std::vector<int64_t> st = squeezed(t.shape, 3);
                if (st.size() != 3 || st[0] != n_expert || n_expert <= 0 || t.bytes % n_expert) {
                    std::string dims;
                    for (int64_t d : t.shape) dims += (dims.empty() ? "" : ", ") + std::to_string(d);
                    RAD_ERR("nemotron_h_moe: '%s' is [%s], %lld bytes, which is not a stack of "
                            "expert_count (%lld) experts", n.c_str(), dims.c_str(),
                            (long long)t.bytes, (long long)n_expert);
                    return RAD_E_SHAPE;
                }
                const char* which = rest == "ffn_up_exps.weight" ? "up_proj" : "down_proj";
                const int64_t eb = t.bytes / n_expert;
                for (int64_t e = 0; e < n_expert; ++e) {
                    SrcTensor s;
                    s.name = fmt("%sexperts.%lld.%s.weight", mx.c_str(), (long long)e, which);
                    s.ggml = t.ggml;
                    s.rad_dtype = t.rad_dtype;
                    s.shape.assign(st.begin() + 1, st.end());
                    s.data = (const uint8_t*)t.data + e * eb;
                    s.bytes = eb;
                    out.push_back(std::move(s));
                }
                continue;
            }
        } else if (kind == '-') {
            if (rest == "ffn_up.weight") { put(t, mx + "up_proj.weight"); continue; }
            if (rest == "ffn_down.weight") { put(t, mx + "down_proj.weight"); continue; }
        } else if (kind == '*') {
            if (rest == "attn_v.weight") { put(t, mx + "v_proj.weight"); continue; }
            if (rest == "attn_output.weight") { put(t, mx + "o_proj.weight"); continue; }
            if (rest == "attn_q.weight" || rest == "attn_k.weight") {
                /* llama.cpp permutes q and k rows for its rotary (LlamaModel.permute: within a
                 * head, row 2j + i holds the release's row i * hd/2 + j). Nemotron-H attention is
                 * unrotated, so either order gives the same scores; the release's is restored, a
                 * row (whole blocks) at a time, so the container holds the release's rows. */
                const bool q = rest == "attn_q.weight";
                const int64_t heads = q ? meta_.m.n_head : meta_.m.n_head_kv;
                const std::vector<int64_t> st = squeezed(t.shape, 2);
                const int64_t rows = st.empty() ? 0 : st[0];
                if (st.size() != 2 || heads <= 0 || rows != heads * hd || t.bytes % rows) {
                    RAD_ERR("nemotron_h_moe: '%s' is not %lld heads of %lld rows", n.c_str(),
                            (long long)heads, (long long)hd);
                    return RAD_E_SHAPE;
                }
                const int64_t rb = t.bytes / rows;
                SrcTensor s;
                s.name = mx + (q ? "q_proj.weight" : "k_proj.weight");
                s.ggml = t.ggml;
                s.rad_dtype = t.rad_dtype;
                s.shape = st;
                s.owned_raw.resize((size_t)t.bytes);
                const uint8_t* from = (const uint8_t*)t.data;
                for (int64_t h = 0; h < heads; ++h)
                    for (int64_t i = 0; i < 2; ++i)
                        for (int64_t j = 0; j < hd / 2; ++j)
                            std::memcpy(s.owned_raw.data() + (h * hd + i * (hd / 2) + j) * rb,
                                        from + (h * hd + 2 * j + i) * rb, (size_t)rb);
                s.data = s.owned_raw.data();
                s.bytes = t.bytes;
                out.push_back(std::move(s));
                continue;
            }
        }
        refused.push_back(n + " (in a '" + std::string(1, kind) + "' block)");
    }
    if (!refused.empty()) {
        std::string list;
        for (size_t i = 0; i < refused.size() && i < 8; ++i) list += (i ? ", " : "") + refused[i];
        RAD_ERR("nemotron_h_moe: %zu GGUF tensor(s) have no place in arch/nemotronh's model "
                "(a fused QKV, a projection bias, MTP layers or a tensor this reader does not "
                "know), and none is dropped: %s%s", refused.size(), list.c_str(),
                refused.size() > 8 ? ", ..." : "");
        return RAD_E_UNSUPPORTED;
    }
    tensors_ = std::move(out);
    index_.clear();
    for (size_t i = 0; i < tensors_.size(); ++i) {
        if (!index_.emplace(tensors_[i].name, i).second) {
            RAD_ERR("nemotron_h_moe: two GGUF tensors are spelled '%s'", tensors_[i].name.c_str());
            return RAD_E_FORMAT;
        }
    }
    return RAD_OK;
}

int Checkpoint::qwen4exp_layouts() { return delta_net_layouts("qwen4exp"); }

int Checkpoint::delta_net_layouts(const std::string& arch) {
    const char* an = arch.c_str();
    /* The delta net's value heads. llama.cpp's converter stores them in ggml's tiled order, so that
     * ggml_repeat pairs value head p with key head p % Hk: GGUF head r*Hk + k is the release's
     * head k*R + r (R = Hv / Hk). The kernels pair value head hv with key head hv / R, the
     * release's grouped order, and nothing downstream reorders, so every value-indexed tensor is
     * regrouped here (before A_log is derived from ssm_a below): the value rows of attn_qkv and
     * ssm_conv1d, the rows of attn_gate, ssm_alpha, ssm_beta, ssm_a and ssm_dt.bias (or the same
     * rows of the fused attn_qkv_gate and ssm_beta_alpha), and the columns of ssm_out. A row is whole blocks in any ggml type, so the row moves are byte
     * moves; ssm_out's columns move only where a head's columns are whole blocks (Q8_0 and the
     * other 32-wide types at a 128-wide head), and a type whose block spans heads is refused
     * rather than re-quantised. */
    {
        if (meta_.m.n_layers < 1 || meta_.m.n_layers > 4096) {
            RAD_ERR("%s: block_count %lld is out of range (1..4096)", an,
                    (long long)meta_.m.n_layers);
            return RAD_E_FORMAT;
        }
        int64_t hk = 0, hv = 0, inner = 0;
        const bool have = gguf_.get_i64(arch + ".ssm.group_count", &hk) &&
                          gguf_.get_i64(arch + ".ssm.time_step_rank", &hv) &&
                          gguf_.get_i64(arch + ".ssm.inner_size", &inner);
        if (have && (hk <= 0 || hv <= 0 || hv > 4096 || hv % hk || inner <= 0 ||
                     inner > (1LL << 20) || inner % hv)) {
            RAD_ERR("%s: ssm.group_count %lld, time_step_rank %lld and inner_size %lld do "
                    "not describe whole value heads over whole key groups", an, (long long)hk,
                    (long long)hv, (long long)inner);
            return RAD_E_FORMAT;
        }
        if (have && hv > hk) {
            const int64_t R = hv / hk, dv = inner / hv;
            std::vector<int64_t> P((size_t)hv);           /* GGUF head p -> grouped head P[p] */
            for (int64_t k = 0; k < hk; ++k)
                for (int64_t r = 0; r < R; ++r) P[(size_t)(r * hk + k)] = k * R + r;
            /* Regroup `hv` units of `unit` bytes from byte `base` of each of `outer` stretches
             * `pitch` bytes apart. */
            auto regroup = [&](SrcTensor& t, int64_t outer, int64_t pitch, int64_t base,
                               int64_t unit) -> int {
                if (unit <= 0 || outer <= 0 || pitch < 0 || base < 0 || t.bytes <= 0 ||
                    hv > std::numeric_limits<int64_t>::max() / unit ||
                    base > t.bytes || hv * unit > t.bytes - base ||
                    (outer > 1 && pitch > (t.bytes - base - hv * unit) / (outer - 1))) {
                    RAD_ERR("%s: %lld bytes do not hold %lld value heads of %lld bytes", t.name.c_str(),
                            (long long)t.bytes, (long long)hv, (long long)unit);
                    return RAD_E_FORMAT;
                }
                const uint8_t* src = (const uint8_t*)t.data;
                std::vector<uint8_t> raw(src, src + t.bytes);
                for (int64_t o = 0; o < outer; ++o)
                    for (int64_t p = 0; p < hv; ++p)
                        std::memcpy(raw.data() + o * pitch + base + P[(size_t)p] * unit,
                                    src + o * pitch + base + p * unit, (size_t)unit);
                t.owned_raw = std::move(raw);
                t.data      = t.owned_raw.data();
                return RAD_OK;
            };
            auto tensor = [&](const std::string& name) -> SrcTensor* {
                auto it = index_.find(name);
                return it == index_.end() ? nullptr : &tensors_[it->second];
            };
            /* The value rows [first, first + vrows) of a [rows, ...] tensor; `rows` takes the last
             * `vrows` (all of them for the gate and the per-head vectors, where `inner` is hv rows
             * of one value each). */
            auto rows_at = [&](SrcTensor& t, int64_t first, int64_t vrows) -> int {
                const int64_t n = t.shape.empty() ? 0 : t.shape[0];
                if (vrows <= 0 || vrows % hv != 0 || first < 0 || n <= 0 || first > n ||
                    vrows > n - first || t.bytes <= 0 || t.bytes % n) {
                    RAD_ERR("%s: %lld rows, but %lld value rows were expected from row %lld",
                            t.name.c_str(), (long long)n, (long long)vrows, (long long)first);
                    return RAD_E_FORMAT;
                }
                const int64_t rb = t.bytes / n;
                return regroup(t, 1, t.bytes, first * rb, (vrows / hv) * rb);
            };
            auto rows = [&](SrcTensor& t, int64_t vrows) -> int {
                const int64_t n = t.shape.empty() ? 0 : t.shape[0];
                if (vrows <= 0 || n < vrows) return RAD_E_FORMAT;
                return rows_at(t, n - vrows, vrows);
            };
            for (int64_t l = 0; l < meta_.m.n_layers; ++l) {
                const std::string p = fmt("blk.%lld.", (long long)l);
                SrcTensor* out = tensor(p + "ssm_out.weight");
                if (!out) continue;                          /* a full-attention layer */
                for (const char* n : { "attn_qkv.weight", "ssm_conv1d.weight", "attn_gate.weight" })
                    if (SrcTensor* t = tensor(p + n)) RAD_TRY(rows(*t, inner));
                for (const char* n : { "ssm_alpha.weight", "ssm_beta.weight", "ssm_a", "ssm_dt.bias" })
                    if (SrcTensor* t = tensor(p + n)) RAD_TRY(rows(*t, hv));
                /* Newer files write the projections that read one input as one weight (llama.cpp's
                 * conversion/qwen4exp.py, _SHARED_INPUT_MERGES), rows joined with each part tiled as
                 * the separate tensor is: attn_qkv_gate is [q|k|v|z], so its value rows are the
                 * inner before the last inner and the gate the last, and ssm_beta_alpha is
                 * [beta|alpha], hv rows each. They are split into the separate tensors below. */
                SrcTensor* qkvz = tensor(p + "attn_qkv_gate.weight");
                SrcTensor* ba   = tensor(p + "ssm_beta_alpha.weight");
                if (qkvz) {
                    const int64_t n = qkvz->shape.empty() ? 0 : qkvz->shape[0];
                    if (n < 2 * inner) {
                        RAD_ERR("%s: %lld rows cannot hold 2 * inner (%lld)", qkvz->name.c_str(),
                                (long long)n, (long long)(2 * inner));
                        return RAD_E_FORMAT;
                    }
                    RAD_TRY(rows_at(*qkvz, n - 2 * inner, inner));
                    RAD_TRY(rows_at(*qkvz, n - inner, inner));
                }
                if (ba) {
                    if (ba->shape.empty() || ba->shape[0] != 2 * hv) {
                        RAD_ERR("%s has %lld rows; [beta|alpha] is %lld", ba->name.c_str(),
                                (long long)(ba->shape.empty() ? 0 : ba->shape[0]),
                                (long long)(2 * hv));
                        return RAD_E_FORMAT;
                    }
                    RAD_TRY(rows_at(*ba, 0, hv));
                    RAD_TRY(rows_at(*ba, hv, hv));
                }
                /* A Hadamard-folded ssm_out mixes its columns within each block, so none can move.
                 * The converter leaves it in the grouped order (prism.hadamard.gdn_v_grouped),
                 * which is the one wanted here. */
                if (meta_.has("quantization_config.hadamard_block")) {
                    int64_t grouped = 0;
                    gguf_.get_i64("prism.hadamard.gdn_v_grouped", &grouped);
                    if (grouped) continue;
                    RAD_ERR("%s: %s is Hadamard-folded and prism.hadamard.gdn_v_grouped does not say "
                            "its value heads are grouped; a folded weight's columns cannot be "
                            "regrouped", an, out->name.c_str());
                    return RAD_E_UNSUPPORTED;
                }
                /* ssm_out [n_embd, inner]: each row's head h is its columns [h*dv, (h+1)*dv). */
                const GgufDtype* gd = out->rad_dtype != RAD_DT_INVALID ? nullptr
                                                                        : gguf_dtype(out->ggml);
                const int64_t eb = out->rad_dtype != RAD_DT_INVALID
                                       ? (int64_t)rad_dtype_bits(out->rad_dtype) / 8 : 0;
                const int64_t n = out->shape.size() == 2 ? out->shape[0] : 0;
                if (n > 0 && out->shape[1] == inner && gd && gd->blck > 0 && dv % gd->blck != 0 &&
                    inner % gd->blck == 0 && lq::ggml::dequant_of(out->ggml)) {
                    /* A K-quant's 256-value block spans two 128-wide value heads, so a head's
                     * columns cannot move as bytes. Decode each row exactly (llama.cpp's
                     * dequantize_row, as a recipe reads the type), move the heads in f32, and let
                     * the recipe's rule for the weight encode it, as for any f32 weight. */
                    const int64_t rb = inner / gd->blck * (int64_t)gd->block_bytes;
                    if (out->bytes != n * rb) {
                        RAD_ERR("%s: %lld bytes are not %lld rows of %lld", out->name.c_str(),
                                (long long)out->bytes, (long long)n, (long long)rb);
                        return RAD_E_FORMAT;
                    }
                    std::vector<float> row((size_t)inner), grouped((size_t)(n * inner));
                    for (int64_t r = 0; r < n; ++r) {
                        RAD_TRY(ggml_rows_f32(out->ggml, (const uint8_t*)out->data + r * rb, inner,
                                              row.data()));
                        for (int64_t q = 0; q < hv; ++q)
                            std::memcpy(grouped.data() + r * inner + P[(size_t)q] * dv,
                                        row.data() + q * dv, (size_t)dv * sizeof(float));
                    }
                    out->owned     = std::move(grouped);
                    out->data      = out->owned.data();
                    out->bytes     = (int64_t)(out->owned.size() * sizeof(float));
                    out->ggml      = 0;
                    out->rad_dtype = RAD_F32;
                    out->owned_raw.clear();
                    continue;
                }
                if (n <= 0 || out->shape[1] != inner || (!gd && eb <= 0) ||
                    (gd && (gd->blck <= 0 || dv % gd->blck))) {
                    RAD_ERR("%s is %s; its value heads (%lld columns each) are not whole blocks, so "
                            "regrouping them from llama.cpp's tiled order would need a "
                            "re-quantisation, which rad-convert does not do",
                            out->name.c_str(), gd ? gd->name : "an unexpected shape",
                            (long long)dv);
                    return RAD_E_FORMAT;
                }
                const int64_t head = gd ? dv / gd->blck * (int64_t)gd->block_bytes : dv * eb;
                RAD_TRY(regroup(*out, n, out->bytes / n, 0, head));
            }
        }
    }

    /* Newer llama.cpp files fuse what reads one input into one weight: attn_qkv_gate (the delta
     * net's [q|k|v] and its gate z), ssm_beta_alpha ([beta|alpha]) and each connection's
     * hc_{attn,ffn}_down_inject ([down|inject], `low_rank` and `hc_count` rows). The plugin reads
     * them under the separate names an older file spells, so each is cut at its row boundary into
     * those: the first part keeps the fused tensor's place, the second is a copy of its rows. Rows
     * are whole blocks in any ggml type, so the cut is a byte split and the type is unchanged. A
     * layer that spells a part and the fused weight both is refused. */
    {
        int64_t lowrank = 0, hc = 0;
        gguf_.get_i64("qwen4exp.hyper_connection.low_rank", &lowrank);
        gguf_.get_i64("qwen4exp.hyper_connection.count", &hc);
        int64_t hv = 0, inner = 0;
        gguf_.get_i64(arch + ".ssm.time_step_rank", &hv);
        gguf_.get_i64(arch + ".ssm.inner_size", &inner);
        /* `fused` into `first`, its first `first_rows` rows, and `second`, the rest. */
        auto split = [&](const std::string& fused, int64_t first_rows, const std::string& first,
                         const std::string& second) -> int {
            auto it = index_.find(fused);
            if (it == index_.end()) return RAD_OK;
            if (index_.count(first) || index_.count(second)) {
                RAD_ERR("%s: %s is spelled beside %s or %s", an, fused.c_str(), first.c_str(),
                        second.c_str());
                return RAD_E_FORMAT;
            }
            const size_t at = it->second;
            const int64_t n = tensors_[at].shape.empty() ? 0 : tensors_[at].shape[0];
            if (first_rows <= 0 || first_rows >= n || tensors_[at].bytes % n) {
                RAD_ERR("%s has %lld rows, which do not split at row %lld into %s and %s",
                        fused.c_str(), (long long)n, (long long)first_rows, first.c_str(),
                        second.c_str());
                return RAD_E_FORMAT;
            }
            const int64_t rb = tensors_[at].bytes / n;
            SrcTensor s;
            s.name      = second;
            s.ggml      = tensors_[at].ggml;
            s.rad_dtype = tensors_[at].rad_dtype;
            s.shape     = tensors_[at].shape;
            s.shape[0]  = n - first_rows;
            s.bytes     = (n - first_rows) * rb;
            const uint8_t* from = (const uint8_t*)tensors_[at].data + first_rows * rb;
            s.owned_raw.assign(from, from + s.bytes);
            s.data      = s.owned_raw.data();
            SrcTensor& f = tensors_[at];
            f.name     = first;
            f.shape[0] = first_rows;
            f.bytes    = first_rows * rb;
            index_.erase(fused);
            index_.emplace(first, at);
            index_.emplace(second, tensors_.size());
            tensors_.push_back(std::move(s));
            return RAD_OK;
        };
        /* For qwen4exp, the MTP block follows the trunk (meta.m.n_layers counts the trunk) and its
         * two connections are fused the same way. */
        int64_t nextn = 0;
        if (arch == "qwen4exp") gguf_.get_i64("qwen4exp.nextn_predict_layers", &nextn);
        for (int64_t l = 0; l < meta_.m.n_layers + (nextn == 1 ? 1 : 0); ++l) {
            const std::string p = fmt("blk.%lld.", (long long)l);
            const std::string qkvz = p + "attn_qkv_gate.weight";
            if (const auto it = index_.find(qkvz); it != index_.end() && inner > 0) {
                if (tensors_[it->second].shape.empty()) {
                    RAD_ERR("%s has empty shape", qkvz.c_str());
                    return RAD_E_FORMAT;
                }
                RAD_TRY(split(qkvz, tensors_[it->second].shape[0] - inner, p + "attn_qkv.weight",
                              p + "attn_gate.weight"));
            }
            if (hv > 0)
                RAD_TRY(split(p + "ssm_beta_alpha.weight", hv, p + "ssm_beta.weight",
                              p + "ssm_alpha.weight"));
            for (const char* c : { "attn", "ffn" }) {
                const std::string f = p + "hc_" + c + "_down_inject.weight";
                if (!index_.count(f)) continue;
                const SrcTensor& t = tensors_[index_.at(f)];
                if (lowrank <= 0 || hc <= 0 || t.shape.empty() || t.shape[0] != lowrank + hc) {
                    RAD_ERR("%s has %lld rows; hyper_connection.low_rank %lld + count %lld is %lld",
                            f.c_str(), (long long)(t.shape.empty() ? 0 : t.shape[0]),
                            (long long)lowrank, (long long)hc, (long long)(lowrank + hc));
                    return RAD_E_FORMAT;
                }
                RAD_TRY(split(f, lowrank, p + "hc_" + c + "_down.weight",
                              p + "hc_" + c + "_inject.weight"));
            }
        }

        /* The head's entry is one projection over [embedding ; hidden], the two matrices the
         * release ships joined along columns (llama.cpp's conversion/qwen4exp.py). Cut back into
         * the two, at a block boundary, so the type is unchanged. */
        const std::string eh = fmt("blk.%lld.nextn.eh_proj.weight", (long long)meta_.m.n_layers);
        if (const auto it = index_.find(eh);
            arch == "qwen4exp" && nextn == 1 && it != index_.end()) {
            const std::string p = fmt("blk.%lld.nextn.", (long long)meta_.m.n_layers);
            const size_t at = it->second;
            SrcTensor& t = tensors_[at];
            const GgufDtype* gd = t.rad_dtype != RAD_DT_INVALID ? nullptr : gguf_dtype(t.ggml);
            const int64_t blck = gd ? gd->blck : 1;
            const int64_t size = gd ? (int64_t)gd->block_bytes
                               : t.rad_dtype != RAD_DT_INVALID
                                   ? (int64_t)rad_dtype_bits(t.rad_dtype) / 8 : 0;
            const int64_t n    = t.shape.size() == 2 ? t.shape[0] : 0;
            const int64_t half = t.shape.size() == 2 ? t.shape[1] / 2 : 0;
            const int64_t hb   = blck > 0 ? half / blck * size : 0;
            if (n <= 0 || hb <= 0 || t.shape[1] != 2 * n || half % blck || t.bytes != n * 2 * hb) {
                RAD_ERR("%s is not [n, 2n] in whole blocks, so it does not cut into fc_embedding "
                        "and fc_hidden", eh.c_str());
                return RAD_E_FORMAT;
            }
            const std::string fe = p + "fc_embedding.weight";
            const std::string fh = p + "fc_hidden.weight";
            if (index_.count(fe) || index_.count(fh)) {
                RAD_ERR("%s cannot split: %s or %s already exists in the checkpoint",
                        eh.c_str(), fe.c_str(), fh.c_str());
                return RAD_E_FORMAT;
            }
            std::vector<uint8_t> embedding((size_t)(n * hb)), hidden((size_t)(n * hb));
            const uint8_t* from = (const uint8_t*)t.data;
            for (int64_t r = 0; r < n; ++r) {
                std::memcpy(embedding.data() + r * hb, from + r * 2 * hb, (size_t)hb);
                std::memcpy(hidden.data() + r * hb, from + r * 2 * hb + hb, (size_t)hb);
            }
            SrcTensor h;
            h.name      = fh;
            h.ggml      = t.ggml;
            h.rad_dtype = t.rad_dtype;
            h.shape     = { n, half };
            h.bytes     = n * hb;
            h.owned_raw = std::move(hidden);
            h.data      = h.owned_raw.data();
            t.name      = fe;
            t.shape     = { n, half };
            t.bytes     = n * hb;
            t.owned_raw = std::move(embedding);
            t.data      = t.owned_raw.data();
            index_.erase(eh);
            index_.emplace(t.name, at);
            index_.emplace(h.name, tensors_.size());
            tensors_.push_back(std::move(h));
        }
    }

    /* The PLE hash's three constants are metadata arrays in llama.cpp's GGUF: multipliers (i64,
     * ngram wide), per-head vocabulary sizes (i64, heads wide) and their prefix-sum offsets. The
     * plugin declares them as int64 weights because the hash kernel reads them as weights, so
     * synthesize the tensors here. They are a few hundred bytes and are written into the container
     * like any other plane. A GGUF without them (a stripped conversion, or a test fixture) simply
     * has no PLE layer; the delta net's A_log below is still recovered. */
    std::vector<int64_t> layers, mult, vsz, off;
    if (gguf_.get_i64s("qwen4exp.ple.layers", &layers)) {
        if (!gguf_.get_i64s("qwen4exp.ple.layer_multipliers", &mult) ||
            !gguf_.get_i64s("qwen4exp.ple.head_vocab_sizes", &vsz) ||
            !gguf_.get_i64s("qwen4exp.ple.head_offsets", &off) ||
            mult.empty() || vsz.empty() || off.empty() || vsz.size() != off.size())
            return RAD_E_FORMAT;
        auto add = [&](const std::string& name, std::vector<int64_t> shape,
                       const std::vector<int64_t>& v) {
            if (index_.count(name)) return;
            SrcTensor s;
            s.name      = name;
            s.rad_dtype = RAD_I64;
            s.shape     = std::move(shape);
            s.owned_i64 = v;
            s.data      = s.owned_i64.data();
            s.bytes     = (int64_t)(s.owned_i64.size() * sizeof(int64_t));
            index_.emplace(s.name, tensors_.size());
            tensors_.push_back(std::move(s));
        };
        for (const int64_t l : layers) {
            if (l < 0 || l >= meta_.m.n_layers) return RAD_E_FORMAT;
            add(fmt("blk.%lld.ple_mult", (long long)l), { (int64_t)mult.size() }, mult);
            add(fmt("blk.%lld.ple_vocab_sizes", (long long)l), { (int64_t)vsz.size() }, vsz);
            add(fmt("blk.%lld.ple_offsets", (long long)l), { (int64_t)off.size() }, off);
            /* The arrays are the same for every PLE layer; this family has one. */
            break;
        }
    }

    /* The delta net's A_log: llama.cpp stores `ssm_a = -exp(A_log)`; the kernels form
     * `-exp(A_log) * softplus(a + dt)` from A_log itself. Recover it once per linear layer. */
    auto add_f32 = [&](const std::string& name, std::vector<int64_t> shape,
                       std::vector<float>&& v) {
        if (index_.count(name)) return;
        SrcTensor s;
        s.name      = name;
        s.rad_dtype = RAD_F32;
        s.shape     = std::move(shape);
        s.owned     = std::move(v);
        s.data      = s.owned.data();
        s.bytes     = (int64_t)(s.owned.size() * sizeof(float));
        index_.emplace(s.name, tensors_.size());
        tensors_.push_back(std::move(s));
    };
    for (int64_t l = 0; l < meta_.m.n_layers; ++l) {
        const SrcTensor* sa = find(fmt("blk.%lld.ssm_a", (long long)l));
        if (!sa) continue;
        const int64_t n = sa->numel();
        std::vector<float> a((size_t)n);
        RAD_TRY(piece_f32(*sa, 0, n, a.data()));
        for (float& v : a) {
            if (!(v < 0.0f)) {
                RAD_ERR("blk.%lld.ssm_a holds %g, but the GGUF convention is -exp(A_log) and "
                        "every entry must be negative", (long long)l, (double)v);
                return RAD_E_FORMAT;
            }
            v = std::log(-v);
        }
        add_f32(fmt("blk.%lld.ssm_a_log", (long long)l), sa->shape, std::move(a));
    }
    return RAD_OK;
}

/* prism.hadamard.* (llama.cpp a9d27ac69, load_hparams_hadamard), held to the one form
 * arch/qwen35_fp8 serves: every trunk linear, the head and the token table folded on one block size,
 * with one +-1 vector a width. The vectors become the tensors hadamard.signs.<width>. */
int Checkpoint::qwen35_hadamard() {
    auto refuse = [&](const std::string& m) {
        RAD_ERR("qwen35: prism.hadamard: %s", m.c_str());
        return (int)RAD_E_UNSUPPORTED;
    };
    const std::string P = "prism.hadamard.";
    int64_t version = 0, tied = 0, block = 0;
    gguf_.get_i64(P + "version", &version);
    gguf_.get_i64(P + "tied_output", &tied);
    gguf_.get_i64(P + "block_size", &block);
    if (version != 1 && version != 2) return refuse("version " + std::to_string(version));
    if ((version == 2) != (tied != 0) || (tied != 0) != !find("output.weight"))
        return refuse("version " + std::to_string(version) + ", tied_output and output.weight "
                      "contradict one another (2 ties the head, 1 stores it)");
    if (block < 128 || block > 1024 || (block & (block - 1)))
        return refuse("block_size " + std::to_string(block) + " is not 128, 256, 512 or 1024");
    std::string transform, axis, mode;
    gguf_.get_str(P + "transform", &transform);
    gguf_.get_str(P + "axis", &axis);
    gguf_.get_str(P + "sign_mode", &mode);
    if (transform != "normalized-sylvester-walsh-hadamard" || axis != "input-last-dimension" ||
        (mode != "identity" && mode != "explicit"))
        return refuse("transform '" + transform + "', axis '" + axis + "', sign_mode '" + mode + "'");

    std::vector<std::string> names, inverse;
    gguf_.get_strs(P + "weight_names", &names);
    gguf_.get_strs(P + "inverse_weight_names", &inverse);
    if (inverse != std::vector<std::string>{ "token_embd.weight" })
        return refuse("inverse_weight_names is not token_embd.weight alone");
    std::set<std::string> want;
    if (!tied) want.insert("output.weight");
    for (int64_t l = 0; l < meta_.m.n_layers; ++l)
        for (const char* n : { "attn_qkv", "attn_gate", "ssm_out", "attn_q", "attn_k", "attn_v",
                               "attn_output", "ffn_gate", "ffn_up", "ffn_down" })
            if (const std::string t = fmt("blk.%lld.%s.weight", (long long)l, n); find(t))
                want.insert(t);
    const std::set<std::string> got(names.begin(), names.end());
    std::vector<std::string> odd;
    std::set_symmetric_difference(got.begin(), got.end(), want.begin(), want.end(),
                                  std::back_inserter(odd));
    if (!odd.empty())
        return refuse("weight_names is not the trunk's linears" +
                      std::string(tied ? "" : " and the head") + ": '" + odd[0] + "' differs");

    std::map<int64_t, std::vector<int8_t>> signs;
    std::vector<int64_t> widths, values;
    gguf_.get_i64s(P + "sign_widths", &widths);
    gguf_.get_i64s(P + "sign_values", &values);
    size_t off = 0;
    for (const int64_t w : widths) {
        if (w <= 0 || off + (size_t)w > values.size() || signs.count(w))
            return refuse("sign width " + std::to_string(w) + " repeats or overruns sign_values");
        std::vector<int8_t>& v = signs[w];
        for (size_t i = off; i < off + (size_t)w; ++i) {
            if (values[i] != 1 && values[i] != -1) return refuse("a sign is not 1 or -1");
            v.push_back((int8_t)values[i]);
        }
        off += (size_t)w;
    }
    if (off != values.size()) return refuse("sign_values is longer than sign_widths");
    want.insert("token_embd.weight");
    for (const std::string& n : want) {
        const SrcTensor* t = find(n);
        if (!t) return refuse("the file has no " + n);
        const int64_t w = t->shape.empty() ? 1 : t->shape.back();
        if (w % block) return refuse(n + " is " + std::to_string(w) + " wide, not whole blocks");
        if (signs.count(w)) continue;
        if (mode == "explicit") return refuse("no signs for " + n + ", " + std::to_string(w) + " wide");
        signs[w].assign((size_t)w, 1);
    }
    for (auto& [w, v] : signs) {
        SrcTensor s;
        s.name      = fmt("hadamard.signs.%lld", (long long)w);
        s.rad_dtype = RAD_I8;
        s.shape     = { 1, w };
        s.owned_raw.assign((const uint8_t*)v.data(), (const uint8_t*)v.data() + v.size());
        s.data      = s.owned_raw.data();
        s.bytes     = w;
        index_.emplace(s.name, tensors_.size());
        tensors_.push_back(std::move(s));
    }
    return RAD_OK;
}

int Checkpoint::qwen35_layouts() {
    /* The plugin builds the layers by full_attention_interval; a schedule that differs would run
     * attention layers as delta nets. */
    if (const GgufKV* rl = gguf_.find("qwen35.attention.recurrent_layers"); rl && rl->is_array) {
        int64_t interval = 4;
        gguf_.get_i64("qwen35.full_attention_interval", &interval);
        bool fits = interval > 0 && (int64_t)rl->i.size() >= meta_.m.n_layers;
        for (int64_t l = 0; fits && l < meta_.m.n_layers; ++l)
            fits = (rl->i[(size_t)l] != 0) == ((l + 1) % interval != 0);
        if (!fits) {
            RAD_ERR("qwen35: attention.recurrent_layers is not every layer but each %lldth",
                    (long long)interval);
            return RAD_E_UNSUPPORTED;
        }
    }
    RAD_TRY(delta_net_layouts("qwen35"));
    if (meta_.has("quantization_config.hadamard_block")) RAD_TRY(qwen35_hadamard());

    /* llama.cpp's names to the release's. Its converter adds 1 to every norm but the delta net's
     * own (Qwen3NextModel.modify_tensors), and the plugin's norms add it themselves, so it is taken
     * off again. ssm_a has become ssm_a_log. A tensor of no name here is refused. */
    static const struct { const char* gguf; const char* rel; bool norm; } kTop[] = {
        { "token_embd.weight",  "model.language_model.embed_tokens.weight", false },
        { "output_norm.weight", "model.language_model.norm.weight",         true },
        { "output.weight",      "lm_head.weight",                           false } },
      kLayer[] = {
        { "attn_norm.weight",           "input_layernorm.weight",          true },
        { "attn_q.weight",              "self_attn.q_proj.weight",         false },
        { "attn_k.weight",              "self_attn.k_proj.weight",         false },
        { "attn_v.weight",              "self_attn.v_proj.weight",         false },
        { "attn_output.weight",         "self_attn.o_proj.weight",         false },
        { "attn_q_norm.weight",         "self_attn.q_norm.weight",         true },
        { "attn_k_norm.weight",         "self_attn.k_norm.weight",         true },
        { "attn_qkv.weight",            "linear_attn.in_proj_qkv.weight",  false },
        { "attn_gate.weight",           "linear_attn.in_proj_z.weight",    false },
        { "ssm_alpha.weight",           "linear_attn.in_proj_a.weight",    false },
        { "ssm_beta.weight",            "linear_attn.in_proj_b.weight",    false },
        { "ssm_conv1d.weight",          "linear_attn.conv1d.weight",       false },
        { "ssm_a_log",                  "linear_attn.A_log",               false },
        { "ssm_dt.bias",                "linear_attn.dt_bias",             false },
        { "ssm_norm.weight",            "linear_attn.norm.weight",         false },
        { "ssm_out.weight",             "linear_attn.out_proj.weight",     false },
        { "post_attention_norm.weight", "post_attention_layernorm.weight", true },
        { "ffn_gate.weight",            "mlp.gate_proj.weight",            false },
        { "ffn_up.weight",              "mlp.up_proj.weight",              false },
        { "ffn_down.weight",            "mlp.down_proj.weight",            false } },
      kNextn[] = {
        { "nextn.eh_proj.weight",          "mtp.fc.weight",                    false },
        { "nextn.enorm.weight",            "mtp.pre_fc_norm_embedding.weight", true },
        { "nextn.hnorm.weight",            "mtp.pre_fc_norm_hidden.weight",    true },
        { "nextn.shared_head_norm.weight", "mtp.norm.weight",                  true } };
    int64_t nextn = 0;
    gguf_.get_i64("qwen35.nextn_predict_layers", &nextn);
    std::erase_if(tensors_, [](const SrcTensor& t) { return t.name.ends_with(".ssm_a"); });
    index_.clear();
    for (size_t at = 0; at < tensors_.size(); ++at) {
        SrcTensor& t = tensors_[at];
        std::string to = t.name.starts_with("hadamard.signs.") ? t.name : std::string();
        bool norm = false;
        for (const auto& e : kTop)
            if (t.name == e.gguf) { to = e.rel; norm = e.norm; }
        long long l = -1;
        int used = 0;
        if (std::sscanf(t.name.c_str(), "blk.%lld.%n", &l, &used) == 1 && used > 0 && l >= 0 &&
            l < meta_.m.n_layers + nextn) {
            const bool mtp = l >= meta_.m.n_layers;
            const std::string suffix = t.name.substr((size_t)used);
            for (const auto& e : kLayer)
                if (suffix == e.gguf) {
                    to = (mtp ? std::string("mtp.layers.0.")
                              : fmt("model.language_model.layers.%lld.", l)) + e.rel;
                    norm = e.norm;
                }
            for (const auto& e : kNextn)
                if (mtp && suffix == e.gguf) { to = e.rel; norm = e.norm; }
        }
        if (to.empty() || index_.count(to)) {
            RAD_ERR("qwen35: '%s' is %s", t.name.c_str(), to.empty()
                        ? "no tensor of llama.cpp's qwen35 layout this reader knows"
                        : "a second spelling of one tensor");
            return RAD_E_FORMAT;
        }
        if (norm) {
            std::vector<float> v((size_t)t.numel());
            RAD_TRY(piece_f32(t, 0, t.numel(), v.data()));
            for (float& x : v) x -= 1.0f;
            t.owned     = std::move(v);
            t.data      = t.owned.data();
            t.bytes     = (int64_t)(t.owned.size() * sizeof(float));
            t.ggml      = 0;
            t.rad_dtype = RAD_F32;
            t.owned_raw.clear();
        }
        t.name = to;
        index_.emplace(to, at);
    }
    return RAD_OK;
}

int Checkpoint::museglimmer_layouts() {
    const int64_t n_layer = meta_.m.n_layers, hd = meta_.m.head_dim;
    const int64_t heads[2] = { meta_.m.n_head, meta_.m.n_head_kv };
    if (hd <= 0 || hd > 65536 || hd % 2 || heads[0] <= 0 || heads[1] <= 0 || heads[0] > 4096 ||
        heads[1] > heads[0]) {
        RAD_ERR("muse-glimmer: head_count %lld, head_count_kv %lld and key_length %lld do not "
                "describe whole rotary heads", (long long)heads[0], (long long)heads[1],
                (long long)hd);
        return RAD_E_FORMAT;
    }
    auto tensor = [&](const std::string& name) -> SrcTensor* {
        auto it = index_.find(name);
        return it == index_.end() ? nullptr : &tensors_[it->second];
    };
    auto whole = [&](const SrcTensor& t, std::vector<float>& v) -> int {
        v.resize((size_t)t.numel());
        return piece_f32(t, 0, t.numel(), v.data());
    };

    /* q and k: head row 2i + h of the GGUF is the release's row h * hd/2 + i. */
    auto rows_to_half_split = [&](SrcTensor& t, int64_t n_heads) -> int {
        const int64_t rows = t.shape.empty() ? 0 : t.shape[0];
        if (rows != n_heads * hd || t.bytes % rows) {
            RAD_ERR("%s: %lld rows, but %lld heads of %lld were expected", t.name.c_str(),
                    (long long)rows, (long long)n_heads, (long long)hd);
            return RAD_E_FORMAT;
        }
        const int64_t rb = t.bytes / rows, half = hd / 2;
        const uint8_t* src = (const uint8_t*)t.data;
        std::vector<uint8_t> raw((size_t)t.bytes);
        for (int64_t h = 0; h < n_heads; ++h)
            for (int64_t i = 0; i < half; ++i)
                for (int64_t p = 0; p < 2; ++p)
                    std::memcpy(raw.data() + (h * hd + p * half + i) * rb,
                                src + (h * hd + 2 * i + p) * rb, (size_t)rb);
        t.owned_raw = std::move(raw);
        t.data      = t.owned_raw.data();
        return RAD_OK;
    };

    /* The q norms carry qk_scale_factor, one value broadcast; the k norms are ones. */
    std::unordered_set<std::string> folded;
    float qk = 0.0f;
    int64_t round_trip = 0, norm_values = 0, norms = 0, rows_moved = 0;
    std::vector<float> v;
    for (int64_t l = 0; l < n_layer; ++l) {
        const std::string p = fmt("blk.%lld.", (long long)l);
        for (int k = 0; k < 2; ++k)
            if (SrcTensor* t = tensor(p + (k ? "attn_k.weight" : "attn_q.weight"))) {
                RAD_TRY(rows_to_half_split(*t, heads[k]));
                ++rows_moved;
            }

        for (const bool is_q : { true, false }) {
            const char* const n = is_q ? "attn_q_norm.weight" : "attn_k_norm.weight";
            const SrcTensor* t = tensor(p + n);
            if (!t) {
                RAD_ERR("muse-glimmer: %s%s is missing; llama.cpp's converter writes the q norm "
                        "as qk_scale_factor and the k norm as ones in every layer, and the scale "
                        "is read from them", p.c_str(), n);
                return RAD_E_FORMAT;
            }
            if (t->numel() != hd) {
                RAD_ERR("%s holds %lld values; the head is %lld", t->name.c_str(),
                        (long long)t->numel(), (long long)hd);
                return RAD_E_FORMAT;
            }
            RAD_TRY(whole(*t, v));
            if (is_q && l == 0) qk = v[0];
            const float want = is_q ? qk : 1.0f;
            for (const float x : v)
                if (x != want || !(want > 0.0f) || !std::isfinite(want)) {
                    RAD_ERR("%s holds %.9g where %.9g was expected: llama.cpp's converter "
                            "synthesizes the q norm as qk_scale_factor broadcast and the k norm as "
                            "ones, and another norm here is a model this reader does not know",
                            t->name.c_str(), (double)x, (double)want);
                    return RAD_E_UNSUPPORTED;
                }
            folded.insert(t->name);
        }

        /* The four layer norms are w + 1; the plugin adds the 1 in the kernel (wadd 1). */
        for (const char* n : { "attn_norm.weight", "post_attention_norm.weight",
                               "ffn_norm.weight", "post_ffw_norm.weight" }) {
            SrcTensor* t = tensor(p + n);
            if (!t) continue;
            RAD_TRY(whole(*t, v));
            for (float& x : v) {
                const float w = x - 1.0f;
                round_trip += (w + 1.0f) != x;
                x = w;
            }
            norm_values += (int64_t)v.size();
            ++norms;
            t->owned     = std::move(v);
            t->data      = t->owned.data();
            t->bytes     = (int64_t)(t->owned.size() * sizeof(float));
            t->ggml      = 0;
            t->rad_dtype = RAD_F32;
            t->owned_raw.clear();
            v = {};
        }
    }
    if (round_trip)
        RAD_WARN("muse-glimmer: %lld of %lld layer-norm values do not come back exactly when the "
                 "kernel adds the 1 to (stored - 1) in f32", (long long)round_trip,
                 (long long)norm_values);

    meta_.kv("qk_scale_factor", fmt("%.9g", (double)qk));
    /* The file is read for the stock plugin's dense claim whatever its blocks; a recipe casts or
     * re-quantises what that plugin does not read as stored. */
    meta_.quant.clear();
    meta_.finish();
    /* The folded norms are not weights of the model the plugin declares. The others take the
     * release's names, which arch/museglimmer reads; a tensor of no name this reader knows is
     * refused by name rather than left unread. */
    static const struct { const char* gguf; const char* rel; } kLayer[] = {
        { "attn_norm.weight",           "input_layernorm.weight" },
        { "post_attention_norm.weight", "post_attention_layernorm.weight" },
        { "ffn_norm.weight",            "pre_feedforward_layernorm.weight" },
        { "post_ffw_norm.weight",       "post_feedforward_layernorm.weight" },
        { "attn_q.weight",              "self_attn.q_proj.weight" },
        { "attn_gate.weight",           "self_attn.gate_proj.weight" },
        { "attn_k.weight",              "self_attn.k_proj.weight" },
        { "attn_v.weight",              "self_attn.v_proj.weight" },
        { "attn_output.weight",         "self_attn.o_proj.weight" },
        { "ffn_gate.weight",            "mlp.gate_proj.weight" },
        { "ffn_up.weight",              "mlp.up_proj.weight" },
        { "ffn_down.weight",            "mlp.down_proj.weight" } };
    std::vector<SrcTensor> kept;
    kept.reserve(tensors_.size() - folded.size());
    std::unordered_set<std::string> named;
    for (SrcTensor& t : tensors_) {
        if (folded.count(t.name)) continue;
        std::string to;
        if (t.name == "token_embd.weight") to = "model.language_model.embed_tokens.weight";
        else if (t.name == "output_norm.weight") to = "model.language_model.norm.weight";
        else if (t.name == "output.weight") to = "lm_head.weight";
        long long l = -1;
        int used = 0;
        if (to.empty() && std::sscanf(t.name.c_str(), "blk.%lld.%n", &l, &used) == 1 && used > 0 &&
            l >= 0 && l < n_layer)
            for (const auto& e : kLayer)
                if (t.name.compare((size_t)used, std::string::npos, e.gguf) == 0)
                    to = fmt("model.language_model.layers.%lld.%s", l, e.rel);
        if (to.empty()) {
            RAD_ERR("muse-glimmer: '%s' is no tensor of llama.cpp's muse-glimmer layout this "
                    "reader knows (blocks 0..%lld), so it is refused rather than left unread",
                    t.name.c_str(), (long long)(n_layer - 1));
            return RAD_E_FORMAT;
        }
        if (!named.insert(to).second) {
            RAD_ERR("muse-glimmer: %s would be read as %s, which the checkpoint already holds",
                    t.name.c_str(), to.c_str());
            return RAD_E_FORMAT;
        }
        t.name = to;
        kept.push_back(std::move(t));
    }
    tensors_ = std::move(kept);
    index_.clear();
    for (size_t i = 0; i < tensors_.size(); ++i) index_.emplace(tensors_[i].name, i);
    RAD_INFO("muse-glimmer: %zu GGUF tensors read under the release's names, %lld q and k weights "
             "put back in its rotate_half row order, %lld layer norms read as w (the GGUF stores "
             "w + 1), and the %zu synthesized q and k norms read as qk_scale_factor %.9g and not "
             "kept", tensors_.size(), (long long)rows_moved, (long long)norms, folded.size(),
             (double)qk);
    return RAD_OK;
}

int Checkpoint::llama_cpp_layouts() {
    if (meta_.arch == "gemma3") return llama_cpp_gemma3_layouts();
    /* llama.cpp's llama tensors under the names arch/llama_fp8 reads (LlamaForCausalLM's), with the
     * converter's one change of layout undone. LlamaModel.permute interleaves each q and k head's
     * two rotary halves, so that llama.cpp's rotary (LLAMA_ROPE_TYPE_NORM) pairs dimensions 2j and
     * 2j+1; the plugin rotates the halves j and j + hd/2, as transformers does, so each head's
     * rows are put back: row h*hd + i*hd/2 + j from row h*hd + 2j + i. Whole rows move, so a block
     * type keeps its blocks byte for byte. A file from Mistral's own format (conversion/mistral.py,
     * which does not permute) holds the same interleaved order, which llama.cpp's graph assumes of
     * every llama file. rope_freqs.weight, which meta_from_gguf states as rope_scaling, is left
     * out. A bias, a fused attn_qkv and a tensor of no name this knows are refused by name: the
     * plugin reads none. */
    static const struct { const char* gguf; const char* rel; } kLayer[] = {
        { "attn_norm.weight",   "input_layernorm.weight" },
        { "attn_q.weight",      "self_attn.q_proj.weight" },
        { "attn_k.weight",      "self_attn.k_proj.weight" },
        { "attn_v.weight",      "self_attn.v_proj.weight" },
        { "attn_output.weight", "self_attn.o_proj.weight" },
        { "ffn_norm.weight",    "post_attention_layernorm.weight" },
        { "ffn_gate.weight",    "mlp.gate_proj.weight" },
        { "ffn_up.weight",      "mlp.up_proj.weight" },
        { "ffn_down.weight",    "mlp.down_proj.weight" } };
    const int64_t hd = meta_.m.head_dim, n_layers = meta_.m.n_layers;
    auto unpermute = [&](SrcTensor& t, int64_t heads) -> int {
        const int64_t rows = t.shape.size() == 2 ? t.shape[0] : 0;
        if (heads <= 0 || hd <= 0 || (hd & 1) || rows <= 0 || rows % hd || rows / hd != heads ||
            t.bytes % rows) {
            RAD_ERR("llama: %s is not %lld heads of %lld rows", t.name.c_str(), (long long)heads,
                    (long long)hd);
            return RAD_E_SHAPE;
        }
        const int64_t rb = t.bytes / rows, half = hd / 2;
        const uint8_t* src = (const uint8_t*)t.data;
        std::vector<uint8_t> raw((size_t)t.bytes);
        for (int64_t h = 0; h < heads; ++h)
            for (int64_t i = 0; i < 2; ++i)
                for (int64_t j = 0; j < half; ++j)
                    std::memcpy(raw.data() + (h * hd + i * half + j) * rb,
                                src + (h * hd + 2 * j + i) * rb, (size_t)rb);
        t.owned_raw = std::move(raw);
        t.data = t.owned_raw.data();
        return RAD_OK;
    };
    int64_t n_named = 0, n_permuted = 0;
    auto dropped = tensors_.end();
    for (size_t at = 0; at < tensors_.size(); ++at) {
        SrcTensor& t = tensors_[at];
        const std::string n = t.name;
        if (n == "rope_freqs.weight") {
            dropped = tensors_.begin() + (std::ptrdiff_t)at;
            continue;
        }
        std::string to, suffix;
        if (n == "token_embd.weight") to = "model.embed_tokens.weight";
        else if (n == "output_norm.weight") to = "model.norm.weight";
        else if (n == "output.weight") to = "lm_head.weight";
        long long l = -1;
        int used = 0;
        if (to.empty() && std::sscanf(n.c_str(), "blk.%lld.%n", &l, &used) == 1 && used > 0 &&
            l >= 0 && l < n_layers) {
            suffix = n.substr((size_t)used);
            for (const auto& e : kLayer)
                if (suffix == e.gguf) to = fmt("model.layers.%lld.%s", l, e.rel);
        }
        if (to.empty()) {
            if (n.ends_with(".bias"))
                RAD_ERR("llama: %s is a bias, which arch/llama_fp8 does not add", n.c_str());
            else if (suffix == "attn_qkv.weight")
                RAD_ERR("llama: %s is q|k|v as one tensor (the converter's --fuse-qkv), which "
                        "LlamaForCausalLM's names do not spell; convert the model without it",
                        n.c_str());
            else
                RAD_ERR("llama: '%s' is no tensor of llama.cpp's llama layout this reader knows "
                        "(blocks 0..%lld), so it is refused rather than left unread", n.c_str(),
                        (long long)(n_layers - 1));
            return RAD_E_FORMAT;
        }
        if (index_.count(to)) {
            RAD_ERR("llama: %s would be read as %s, which the checkpoint already holds", n.c_str(),
                    to.c_str());
            return RAD_E_FORMAT;
        }
        if (suffix == "attn_q.weight" || suffix == "attn_k.weight") {
            RAD_TRY(unpermute(t, suffix == "attn_q.weight" ? meta_.m.n_head : meta_.m.n_head_kv));
            ++n_permuted;
        }
        index_.erase(n);
        t.name = to;
        index_.emplace(to, at);
        ++n_named;
    }
    /* rope_freqs.weight is stated as rope_scaling (meta_from_gguf), which the plugin reads. */
    if (dropped != tensors_.end()) {
        tensors_.erase(dropped);
        index_.clear();
        for (size_t i = 0; i < tensors_.size(); ++i) index_.emplace(tensors_[i].name, i);
    }
    RAD_INFO("llama: %lld GGUF tensors read under LlamaForCausalLM's names, the rows of %lld q and "
             "k projections back in its rotary order", (long long)n_named, (long long)n_permuted);
    return RAD_OK;
}

int Checkpoint::llama_cpp_gemma3_layouts() {
    /* llama.cpp's gemma3 tensors under the names arch/gemma3 reads (Gemma3ForConditionalGeneration's
     * language_model.model.*), with the converter's one change of values undone: Gemma3Model adds 1
     * to every norm (norm_shift, in f32 after widening the release's bf16), and the plugin's norms
     * add it themselves (x_hat * (1 + w)), so it is taken off again, in f32. q's and k's rows are
     * as the release has them: llama.cpp rotates gemma3 by halves (LLAMA_ROPE_TYPE_NEOX). A bias, a
     * fused attn_qkv and a tensor of no name this knows are refused by name. */
    const std::string top = "language_model.model.";
    static const struct { const char* gguf; const char* rel; } kLayer[] = {
        { "attn_norm.weight",           "input_layernorm.weight" },
        { "attn_q.weight",              "self_attn.q_proj.weight" },
        { "attn_k.weight",              "self_attn.k_proj.weight" },
        { "attn_v.weight",              "self_attn.v_proj.weight" },
        { "attn_output.weight",         "self_attn.o_proj.weight" },
        { "attn_q_norm.weight",         "self_attn.q_norm.weight" },
        { "attn_k_norm.weight",         "self_attn.k_norm.weight" },
        { "post_attention_norm.weight", "post_attention_layernorm.weight" },
        { "ffn_norm.weight",            "pre_feedforward_layernorm.weight" },
        { "post_ffw_norm.weight",       "post_feedforward_layernorm.weight" },
        { "ffn_gate.weight",            "mlp.gate_proj.weight" },
        { "ffn_up.weight",              "mlp.up_proj.weight" },
        { "ffn_down.weight",            "mlp.down_proj.weight" } };
    const int64_t n_layers = meta_.m.n_layers;
    auto unshift = [&](SrcTensor& t) -> int {
        const int64_t n = t.numel();
        std::vector<float> v((size_t)n);
        if (piece_f32(t, 0, n, v.data()) < 0) {
            RAD_ERR("gemma3: %s cannot be read as f32", t.name.c_str());
            return RAD_E_FORMAT;
        }
        for (float& x : v) x -= 1.0f;
        t.owned = std::move(v);
        t.owned_raw.clear();
        t.data = t.owned.data();
        t.rad_dtype = RAD_F32;
        t.ggml = 0;
        t.bytes = n * (int64_t)sizeof(float);
        return RAD_OK;
    };
    int64_t n_named = 0, n_shifted = 0;
    for (size_t at = 0; at < tensors_.size(); ++at) {
        SrcTensor& t = tensors_[at];
        const std::string n = t.name;
        std::string to, suffix;
        if (n == "token_embd.weight") to = top + "embed_tokens.weight";
        else if (n == "output_norm.weight") to = top + "norm.weight";
        else if (n == "output.weight") to = "lm_head.weight";
        long long l = -1;
        int used = 0;
        if (to.empty() && std::sscanf(n.c_str(), "blk.%lld.%n", &l, &used) == 1 && used > 0 &&
            l >= 0 && l < n_layers) {
            suffix = n.substr((size_t)used);
            for (const auto& e : kLayer)
                if (suffix == e.gguf) to = fmt("%slayers.%lld.%s", top.c_str(), l, e.rel);
        }
        if (to.empty()) {
            if (n.ends_with(".bias"))
                RAD_ERR("gemma3: %s is a bias, which arch/gemma3 does not add", n.c_str());
            else if (suffix == "attn_qkv.weight")
                RAD_ERR("gemma3: %s is q|k|v as one tensor (the converter's --fuse-qkv), which "
                        "Gemma3ForConditionalGeneration's names do not spell; convert the model "
                        "without it", n.c_str());
            else
                RAD_ERR("gemma3: '%s' is no tensor of llama.cpp's gemma3 layout this reader knows "
                        "(blocks 0..%lld), so it is refused rather than left unread", n.c_str(),
                        (long long)(n_layers - 1));
            return RAD_E_FORMAT;
        }
        if (index_.count(to)) {
            RAD_ERR("gemma3: %s would be read as %s, which the checkpoint already holds", n.c_str(),
                    to.c_str());
            return RAD_E_FORMAT;
        }
        if (n.ends_with("norm.weight")) {
            if (t.shape.size() != 1) {
                RAD_ERR("gemma3: %s is not one vector", n.c_str());
                return RAD_E_SHAPE;
            }
            RAD_TRY(unshift(t));
            ++n_shifted;
        }
        index_.erase(n);
        t.name = to;
        index_.emplace(to, at);
        ++n_named;
    }
    RAD_INFO("gemma3: %lld GGUF tensors read under Gemma3ForConditionalGeneration's names, %lld "
             "norms less the 1 llama.cpp's converter adds", (long long)n_named,
             (long long)n_shifted);
    return RAD_OK;
}

/* Ming-3.0-tts (checkpoint.h). Every value is what the reference computes, rounding included:
 *
 *   ming.rope      [4096, 64]  the Qwen2 stacks' (talker, AudioVAE encoder and decoder; head_dim 64,
 *                              theta 1e6): inv_freq bf16, angle f32(inv * p), cos | sin each rounded
 *                              to bf16 (transformers' Qwen2RotaryEmbedding after `.to(bf16)`)
 *   ming.dit_rope  [3, 64]     the flow head's and aggregator's (x_transformers, base 1e4): inv_freq
 *                              bf16, angle bf16(inv * p), cos | sin rounded to bf16
 *   ming.dt        [10]        each step's bf16(t[k + 1] - t[k]) over the ten-step EPSS schedule with
 *                              sway (coefficient -1), every operation in bf16
 *   ming.temb      [10, 1024]  the flow head's timestep embedder at each step's t, the schedule being
 *                              fixed: its sinusoid [sin | cos] of f32(bf16(1000 t) exp(-i ln(1e4) /
 *                              127)) rounded to bf16, then time_mlp (Linear, SiLU, Linear) as a bf16
 *                              torch Linear runs it, each output bf16(f32 sum + bias), SiLU in f32
 *                              rounded to bf16
 *   ming.tok_zero  [V] i32     ids, the speaker slot's <|vision_pad|> (151654) mapped to -1: a zero row
 *   ming.tok_spk   [V] i32     -1 everywhere but the speaker slot (0): the row its embedding goes to
 *
 * With campplus.onnx (CAM++, the speaker encoder a reference's embedding comes from):
 *   campplus.<bn>.scale/.shift [C]  each batch norm as x scale + shift (eval, eps 1e-5)
 *   ming.cam_tdnn  [128, 320, 5] the TDNN's weight, its inputs (frequency, channel) as the front
 *                              end lays them out
 *   ming.resample16k [160, 441, 3] torchaudio's 44.1 -> 16 kHz resampler as a 3-tap convolution
 *                              over rows of 441 samples
 *   ming.fbank_basis [514, 400] Kaldi's frame pipeline (DC, pre-emphasis, Povey window, rfft 512)
 *   ming.fbank_mel [80, 257]   Kaldi's mel triangles, 20 Hz to Nyquist
 *
 * The schedule's eleven bf16 values were checked against the reference sampler (CFM.sample). */
int Checkpoint::ming3tts_tables() {
    auto bf = [](float v) -> float {
        uint32_t u;
        std::memcpy(&u, &v, 4);
        if ((u & 0x7f800000u) != 0x7f800000u) u += 0x7fffu + ((u >> 16) & 1u);
        u &= 0xffff0000u;
        float r;
        std::memcpy(&r, &u, 4);
        return r;
    };
    auto add_f32 = [&](const std::string& name, std::vector<int64_t> shape, std::vector<float>&& v) {
        if (index_.count(name)) return;
        SrcTensor s;
        s.name = name;
        s.rad_dtype = RAD_F32;
        s.shape = std::move(shape);
        s.owned = std::move(v);
        s.data = s.owned.data();
        s.bytes = (int64_t)(s.owned.size() * sizeof(float));
        index_.emplace(s.name, tensors_.size());
        tensors_.push_back(std::move(s));
    };
    auto add_i32 = [&](const std::string& name, const std::vector<int32_t>& v) {
        if (index_.count(name)) return;
        SrcTensor s;
        s.name = name;
        s.rad_dtype = RAD_I32;
        s.shape = { (int64_t)v.size() };
        s.owned_raw.resize(v.size() * 4);
        std::memcpy(s.owned_raw.data(), v.data(), v.size() * 4);
        s.data = s.owned_raw.data();
        s.bytes = (int64_t)s.owned_raw.size();
        index_.emplace(s.name, tensors_.size());
        tensors_.push_back(std::move(s));
    };
    /* Qwen2's rotary: inv_freq = 1 / 1e6^(2i / 64) in f32, then bf16. */
    {
        const int64_t P = 4096, half = 32;
        std::vector<float> t((size_t)(P * 2 * half));
        float inv[32];
        for (int i = 0; i < half; ++i)
            inv[i] = bf(1.0f / (float)std::pow(1000000.0, (double)(2 * i) / 64.0));
        for (int64_t p = 0; p < P; ++p)
            for (int i = 0; i < half; ++i) {
                const float a = inv[i] * (float)p;
                t[(size_t)(p * 2 * half + i)] = bf((float)std::cos((double)a));
                t[(size_t)(p * 2 * half + half + i)] = bf((float)std::sin((double)a));
            }
        add_f32("ming.rope", { P, 2 * half }, std::move(t));
    }
    /* x_transformers' rotary at the flow head's three positions (the aggregator uses two). */
    {
        const int64_t P = 3, half = 32;
        std::vector<float> t((size_t)(P * 2 * half));
        for (int64_t p = 0; p < P; ++p)
            for (int i = 0; i < half; ++i) {
                const float inv = bf((float)(1.0 / std::pow(10000.0, (double)(2 * i) / 64.0)));
                const float a = bf(inv * (float)p);
                t[(size_t)(p * 2 * half + i)] = bf((float)std::cos((double)a));
                t[(size_t)(p * 2 * half + half + i)] = bf((float)std::sin((double)a));
            }
        add_f32("ming.dit_rope", { P, 2 * half }, std::move(t));
    }
    /* The schedule (bf16 throughout) and each step's sinusoid. */
    static const float kSched[11] = { 0.0f, 0.00390625f, 0.01953125f, 0.04296875f, 0.07421875f,
                                      0.16796875f, 0.29296875f, 0.4453125f, 0.6171875f,
                                      0.8046875f, 1.0f };
    {
        std::vector<float> s(10);
        for (int k = 0; k < 10; ++k) s[(size_t)k] = bf(kSched[k + 1] - kSched[k]);
        add_f32("ming.dt", { 10 }, std::move(s));
        const int half = 128;
        const float step = (float)(std::log(10000.0) / (half - 1));
        std::vector<float> f(10 * 2 * half);
        for (int k = 0; k < 10; ++k) {
            const float st = bf(1000.0f * kSched[k]);
            for (int i = 0; i < half; ++i) {
                const float e = (float)std::exp((double)((float)i * -step));
                const float a = st * e;
                f[(size_t)(k * 2 * half + i)] = bf((float)std::sin((double)a));
                f[(size_t)(k * 2 * half + half + i)] = bf((float)std::cos((double)a));
            }
        }
        /* time_mlp over the ten sinusoids, sums in f64 (one bf16 rounding a sum below the
         * f32 accumulation's own error). */
        const char* tm = "flowloss.cfm.model.t_embedder.time_mlp.";
        const SrcTensor *w0 = find(std::string(tm) + "0.weight"), *b0 = find(std::string(tm) + "0.bias");
        const SrcTensor *w2 = find(std::string(tm) + "2.weight"), *b2 = find(std::string(tm) + "2.bias");
        constexpr int64_t F = 2 * half, D = 1024;
        if (!w0 || !b0 || !w2 || !b2 || w0->numel() != D * F || b0->numel() != D ||
            w2->numel() != D * D || b2->numel() != D) {
            RAD_ERR("ming3tts: %s{0,2}.{weight,bias} are missing or not [1024, 256] and [1024, 1024]",
                    tm);
            return RAD_E_FORMAT;
        }
        std::vector<float> W0((size_t)(D * F)), B0((size_t)D), W2((size_t)(D * D)), B2((size_t)D);
        RAD_TRY(piece_f32(*w0, 0, D * F, W0.data()));
        RAD_TRY(piece_f32(*b0, 0, D, B0.data()));
        RAD_TRY(piece_f32(*w2, 0, D * D, W2.data()));
        RAD_TRY(piece_f32(*b2, 0, D, B2.data()));
        std::vector<float> h((size_t)D), e((size_t)(10 * D));
        for (int k = 0; k < 10; ++k) {
            const float* x = &f[(size_t)(k * F)];
            for (int64_t o = 0; o < D; ++o) {
                double acc = 0.0;
                for (int64_t i = 0; i < F; ++i) acc += (double)x[i] * W0[(size_t)(o * F + i)];
                const float t = bf((float)acc + B0[(size_t)o]);
                h[(size_t)o] = bf(t / (1.0f + std::exp(-t)));
            }
            for (int64_t o = 0; o < D; ++o) {
                double acc = 0.0;
                for (int64_t i = 0; i < D; ++i) acc += (double)h[(size_t)i] * W2[(size_t)(o * D + i)];
                e[(size_t)(k * D + o)] = bf((float)acc + B2[(size_t)o]);
            }
        }
        add_f32("ming.temb", { 10, D }, std::move(e));
    }
    /* The speaker slot's token maps. */
    {
        const SrcTensor* emb = find("model.model.embed_tokens.weight");
        constexpr int32_t kPad = 151654;
        if (!emb || emb->shape.size() != 2 || emb->shape[0] <= kPad) {
            RAD_ERR("ming3tts: model.model.embed_tokens.weight is missing or narrower than %d rows",
                    kPad + 1);
            return RAD_E_FORMAT;
        }
        const int64_t V = emb->shape[0];
        std::vector<int32_t> z((size_t)V), sp((size_t)V, -1);
        for (int64_t i = 0; i < V; ++i) z[(size_t)i] = (int32_t)i;
        z[kPad] = -1;
        sp[kPad] = 0;
        add_i32("ming.tok_zero", z);
        add_i32("ming.tok_spk", sp);
    }
    /* The speaker encoder's, when campplus.onnx was read. */
    if (find("campplus.xvector.tdnn.linear.weight")) {
        /* Each batch norm as the per-channel affine x scale + shift (eval mode, eps 1e-5): scale
         * = w / sqrt(var + eps) and shift = b - mean scale, w 1 and b 0 when it has none (the
         * embedding's last). */
        std::vector<std::string> bns;
        const std::string rm = ".running_mean";
        for (const SrcTensor& t : tensors_)
            if (t.name.rfind("campplus.", 0) == 0 && t.name.size() > rm.size() &&
                t.name.compare(t.name.size() - rm.size(), rm.size(), rm) == 0)
                bns.push_back(t.name.substr(0, t.name.size() - rm.size()));
        for (const std::string& p : bns) {
            const SrcTensor *mu = find(p + rm), *var = find(p + ".running_var");
            const SrcTensor *w = find(p + ".weight"), *b = find(p + ".bias");
            const int64_t C = mu->numel();
            if (!var || var->numel() != C || (w && w->numel() != C) || (b && b->numel() != C)) {
                RAD_ERR("ming3tts: %s's statistics do not agree in width", p.c_str());
                return RAD_E_FORMAT;
            }
            std::vector<float> m((size_t)C), v((size_t)C), g((size_t)C, 1.0f), z((size_t)C, 0.0f);
            RAD_TRY(piece_f32(*mu, 0, C, m.data()));
            RAD_TRY(piece_f32(*var, 0, C, v.data()));
            if (w) RAD_TRY(piece_f32(*w, 0, C, g.data()));
            if (b) RAD_TRY(piece_f32(*b, 0, C, z.data()));
            std::vector<float> sc((size_t)C), sh((size_t)C);
            for (int64_t i = 0; i < C; ++i) {
                const double s = (double)g[(size_t)i] / std::sqrt((double)v[(size_t)i] + 1e-5);
                sc[(size_t)i] = (float)s;
                sh[(size_t)i] = (float)((double)z[(size_t)i] - (double)m[(size_t)i] * s);
            }
            add_f32(p + ".scale", { C }, std::move(sc));
            add_f32(p + ".shift", { C }, std::move(sh));
        }
        /* The TDNN's weight with its input channels in the order the front end lays them out:
         * (frequency, channel), where the reshape of [32, 10, T] reads (channel, frequency). */
        {
            constexpr int64_t O = 128, Cc = 32, Fq = 10, K = 5;
            const SrcTensor* td = find("campplus.xvector.tdnn.linear.weight");   /* after adds */
            if (td->shape != std::vector<int64_t>{ O, Cc * Fq, K }) {
                RAD_ERR("ming3tts: campplus.xvector.tdnn.linear.weight is not [128, 320, 5]");
                return RAD_E_FORMAT;
            }
            std::vector<float> in((size_t)(O * Cc * Fq * K)), out(in.size());
            RAD_TRY(piece_f32(*td, 0, (int64_t)in.size(), in.data()));
            for (int64_t o = 0; o < O; ++o)
                for (int64_t c = 0; c < Cc; ++c)
                    for (int64_t f = 0; f < Fq; ++f)
                        for (int64_t k = 0; k < K; ++k)
                            out[(size_t)(((o * Fq + f) * Cc + c) * K + k)] =
                                in[(size_t)(((o * Cc + c) * Fq + f) * K + k)];
            add_f32("ming.cam_tdnn", { O, Cc * Fq, K }, std::move(out));
        }
        /* torchaudio's Resample(44100, 16000) (sinc_interp_hann, lowpass width 6, rolloff 0.99):
         * 441 samples in, 160 out, each output phase o a 475-tap filter reaching 17 samples
         * either side. Laid out as a 1-D convolution of three taps over rows of 441 samples:
         * w[o, i, j] is the filter's tap 441 (j - 1) + i + 17 (zero outside 0..474), so output
         * row r is input rows r - 1, r and r + 1, as the reference's stride-441 convolution over
         * its zero-padded clip reads them. Computed in f64, rounded to f32, as torchaudio does. */
        {
            constexpr int64_t Or = 441, Nw = 160, Wd = 17, Kt = 2 * Wd + Or;
            const double base = 160.0 * 0.99, lw = 6.0;
            std::vector<double> ker((size_t)(Nw * Kt));
            for (int64_t o = 0; o < Nw; ++o)
                for (int64_t k = 0; k < Kt; ++k) {
                    double t = (-(double)o / (double)Nw + (double)(k - Wd) / (double)Or) * base;
                    t = std::min(lw, std::max(-lw, t));
                    const double c = std::cos(t * M_PI / lw / 2.0), win = c * c;
                    t *= M_PI;
                    const double s = t == 0.0 ? 1.0 : std::sin(t) / t;
                    ker[(size_t)(o * Kt + k)] = s * win * (base / (double)Or);
                }
            std::vector<float> w((size_t)(Nw * Or * 3), 0.0f);
            for (int64_t o = 0; o < Nw; ++o)
                for (int64_t i = 0; i < Or; ++i)
                    for (int64_t j = 0; j < 3; ++j) {
                        const int64_t k = Or * (j - 1) + i + Wd;
                        if (k >= 0 && k < Kt)
                            w[(size_t)((o * Or + i) * 3 + j)] = (float)ker[(size_t)(o * Kt + k)];
                    }
            add_f32("ming.resample16k", { Nw, Or, 3 }, std::move(w));
        }
        /* Kaldi's fbank as torchaudio computes it for CAM++ (80 bins at 16 kHz, frames of 400
         * every 160, snip_edges, no dither): each frame's DC removed, pre-emphasis 0.97 (its
         * first sample against itself), the Povey window (Hann, not periodic, to the 0.85), zero
         * padded to 512 and transformed. All of that is linear in the frame, so it is one basis:
         * rows k the real part of bin k, rows 257 + k the imaginary part. The mel matrix is
         * Kaldi's triangles from 20 Hz to Nyquist, zero at bin 256. */
        {
            constexpr int64_t L = 400, Nf = 512, Kb = Nf / 2 + 1, Nm = 80;
            std::vector<double> A((size_t)(L * L), 0.0);   /* window . preemphasis . DC */
            std::vector<double> win((size_t)L);
            for (int64_t j = 0; j < L; ++j)
                win[(size_t)j] = std::pow(0.5 - 0.5 * std::cos(2.0 * M_PI * (double)j / (double)(L - 1)),
                                          0.85);
            for (int64_t j = 0; j < L; ++j)
                for (int64_t n = 0; n < L; ++n) {
                    auto dc = [&](int64_t r) { return (r == n ? 1.0 : 0.0) - 1.0 / (double)L; };
                    const double pre = j == 0 ? dc(0) - 0.97 * dc(0) : dc(j) - 0.97 * dc(j - 1);
                    A[(size_t)(j * L + n)] = win[(size_t)j] * pre;
                }
            std::vector<float> B((size_t)(2 * Kb * L));
            for (int64_t k = 0; k < Kb; ++k)
                for (int64_t n = 0; n < L; ++n) {
                    double re = 0.0, im = 0.0;
                    for (int64_t j = 0; j < L; ++j) {
                        const double a = 2.0 * M_PI * (double)((k * j) % Nf) / (double)Nf;
                        re += std::cos(a) * A[(size_t)(j * L + n)];
                        im -= std::sin(a) * A[(size_t)(j * L + n)];
                    }
                    B[(size_t)(k * L + n)] = (float)re;
                    B[(size_t)((Kb + k) * L + n)] = (float)im;
                }
            add_f32("ming.fbank_basis", { 2 * Kb, L }, std::move(B));
            auto mel = [](double f) { return 1127.0 * std::log(1.0 + f / 700.0); };
            const double lo = mel(20.0), hi = mel(8000.0), d = (hi - lo) / (double)(Nm + 1);
            std::vector<float> M((size_t)(Nm * Kb), 0.0f);
            for (int64_t b = 0; b < Nm; ++b) {
                const double l = lo + (double)b * d, c = lo + (double)(b + 1) * d,
                             r = lo + (double)(b + 2) * d;
                for (int64_t i = 0; i < Nf / 2; ++i) {
                    const double m = mel(16000.0 / (double)Nf * (double)i);
                    const double v = std::min((m - l) / (c - l), (r - m) / (r - c));
                    M[(size_t)(b * Kb + i)] = (float)std::max(0.0, v);
                }
            }
            add_f32("ming.fbank_mel", { Nm, Kb }, std::move(M));
        }
    }
    return RAD_OK;
}

/* VoxCPM2 (checkpoint.h). Every table matches OpenBMB/VoxCPM's reference inference:
 *
 *   voxcpm2.rope       [8192, 128]  MiniCPMLongRoPE cos | sin in f32 using `short_factor` (64
 *                                   floats from lm_config.rope_scaling.short_factor; scaling_factor
 *                                   is 1 because max_position_embeddings == original = 32768)
 *   voxcpm2.dit_rope   [11, 128]    rows 0..10 of the same table, for LocalDiT (11 rows: 2 mu,
 *                                   1 time, 4 cond, 4 x) and LocalEncoder (first 5 rows)
 *   voxcpm2.dt         [9]          sway Euler step sizes bf16(t_span[k + 1] - t_span[k + 2]) for
 *                                   the 9 non-zero CFG-Zero* steps (step 0 is zero-init)
 *   voxcpm2.temb       [9, 1024]    time_mlp(sinusoid(t)) + delta_time_mlp(sinusoid(0)) per step
 *   voxcpm2.sr_scale.I / .sr_bias.I [C] f32  bucket 3 (48 kHz) slice of AudioVAE V2's
 *                                   decoder.sr_cond_model.{2..7}.{scale,bias}_embed.weight */
int Checkpoint::voxcpm2_tables() {
    auto bf = [](float v) -> float {
        uint32_t u;
        std::memcpy(&u, &v, 4);
        if ((u & 0x7f800000u) != 0x7f800000u) u += 0x7fffu + ((u >> 16) & 1u);
        u &= 0xffff0000u;
        float r;
        std::memcpy(&r, &u, 4);
        return r;
    };
    auto add_f32 = [&](const std::string& name, std::vector<int64_t> shape, std::vector<float>&& v) {
        if (index_.count(name)) return;
        SrcTensor s;
        s.name = name;
        s.rad_dtype = RAD_F32;
        s.shape = std::move(shape);
        s.owned = std::move(v);
        s.data = s.owned.data();
        s.bytes = (int64_t)(s.owned.size() * sizeof(float));
        index_.emplace(s.name, tensors_.size());
        tensors_.push_back(std::move(s));
    };

    /* 1. MiniCPMLongRoPE tables (head_dim 128, half 64, theta from config, short_factor[64]). */
    {
        constexpr int64_t P = 8192, half = 64, D = 128;
        const double theta = meta_.m.rope_theta > 0.0f ? (double)meta_.m.rope_theta : 10000.0;
        double sf[half];
        for (int i = 0; i < half; ++i) sf[i] = 1.0;
        if (const char* s = meta_.get("lm_config.rope_scaling.short_factor")) {
            const char* p = s;
            int idx = 0;
            while (*p && idx < half) {
                while (*p == ' ') ++p;
                if (!*p) break;
                char* end = nullptr;
                const double val = std::strtod(p, &end);
                if (end == p || !(val > 0.0)) {
                    RAD_ERR("voxcpm2: lm_config.rope_scaling.short_factor has a bad entry at %d",
                            idx);
                    return RAD_E_FORMAT;
                }
                sf[idx++] = val;
                p = end;
            }
            if (idx != half) {
                RAD_ERR("voxcpm2: lm_config.rope_scaling.short_factor has %d entries, expected %d",
                        idx, (int)half);
                return RAD_E_FORMAT;
            }
        }
        std::vector<float> t((size_t)(P * D));
        double inv[half];
        for (int i = 0; i < half; ++i)
            inv[i] = (1.0 / std::pow(theta, (double)(2 * i) / (double)D)) / sf[i];
        for (int64_t p = 0; p < P; ++p)
            for (int i = 0; i < half; ++i) {
                const double a = (double)p * inv[i];
                t[(size_t)(p * D + i)] = (float)std::cos(a);
                t[(size_t)(p * D + half + i)] = (float)std::sin(a);
            }
        std::vector<float> dt(t.begin(), t.begin() + 11 * D);
        add_f32("voxcpm2.rope", { P, D }, std::move(t));
        add_f32("voxcpm2.dit_rope", { 11, D }, std::move(dt));
    }

    /* 2. LocalDiT 10-step sway Euler schedule (step 0 is CFG-Zero* zero-init; 9 active steps). */
    {
        constexpr int kSteps = 10, kActive = 9;
        constexpr int64_t D = 1024, half = 512;
        const double pi = 3.14159265358979323846;
        float tspan[kSteps + 1];
        for (int k = 0; k <= kSteps; ++k) {
            const float lin = bf(1.0f - (float)k / (float)kSteps);
            const float c = bf((float)std::cos(0.5 * pi * (double)lin));
            tspan[k] = bf(lin + bf(c - 1.0f + lin));
        }
        std::vector<float> dts((size_t)kActive);
        for (int k = 0; k < kActive; ++k) dts[(size_t)k] = bf(tspan[k + 1] - tspan[k + 2]);
        add_f32("voxcpm2.dt", { kActive }, std::move(dts));

        auto run_mlp = [&](const char* pre, const float* x, float* out) -> int {
            const SrcTensor* w1 = find(std::string(pre) + "linear_1.weight");
            const SrcTensor* b1 = find(std::string(pre) + "linear_1.bias");
            const SrcTensor* w2 = find(std::string(pre) + "linear_2.weight");
            const SrcTensor* b2 = find(std::string(pre) + "linear_2.bias");
            if (!w1 || !b1 || !w2 || !b2 || w1->numel() != D * D || b1->numel() != D ||
                w2->numel() != D * D || b2->numel() != D) {
                RAD_ERR("voxcpm2: %slinear_{1,2}.{weight,bias} missing or not [1024, 1024]", pre);
                return RAD_E_FORMAT;
            }
            std::vector<float> W1((size_t)(D * D)), B1((size_t)D);
            std::vector<float> W2((size_t)(D * D)), B2((size_t)D), h((size_t)D);
            RAD_TRY(piece_f32(*w1, 0, D * D, W1.data()));
            RAD_TRY(piece_f32(*b1, 0, D, B1.data()));
            RAD_TRY(piece_f32(*w2, 0, D * D, W2.data()));
            RAD_TRY(piece_f32(*b2, 0, D, B2.data()));
            for (int64_t o = 0; o < D; ++o) {
                double acc = 0.0;
                for (int64_t i = 0; i < D; ++i) acc += (double)x[i] * W1[(size_t)(o * D + i)];
                const float v = bf((float)acc + B1[(size_t)o]);
                h[(size_t)o] = bf(v / (1.0f + std::exp(-v)));
            }
            for (int64_t o = 0; o < D; ++o) {
                double acc = 0.0;
                for (int64_t i = 0; i < D; ++i) acc += (double)h[i] * W2[(size_t)(o * D + i)];
                out[o] = bf((float)acc + B2[(size_t)o]);
            }
            return RAD_OK;
        };
        auto sinusoid = [&](float tv, float* out) {
            const double step = std::log(10000.0) / (double)(half - 1);
            for (int64_t i = 0; i < half; ++i) {
                const double a = 1000.0 * (double)tv * std::exp(-(double)i * step);
                out[i] = bf((float)std::sin(a));
                out[half + i] = bf((float)std::cos(a));
            }
        };

        std::vector<float> z_sin((size_t)D), dt_emb((size_t)D);
        sinusoid(0.0f, z_sin.data());
        RAD_TRY(run_mlp("feat_decoder.estimator.delta_time_mlp.", z_sin.data(), dt_emb.data()));

        std::vector<float> temb((size_t)(kActive * D)), t_sin((size_t)D), t_out((size_t)D);
        for (int k = 0; k < kActive; ++k) {
            sinusoid(tspan[k + 1], t_sin.data());
            RAD_TRY(run_mlp("feat_decoder.estimator.time_mlp.", t_sin.data(), t_out.data()));
            for (int64_t o = 0; o < D; ++o)
                temb[(size_t)(k * D + o)] = bf(t_out[(size_t)o] + dt_emb[(size_t)o]);
        }
        add_f32("voxcpm2.temb", { kActive, D }, std::move(temb));
    }

    /* 3. AudioVAE V2 48 kHz sample-rate conditioning (bucket 3 of [20000, 30000, 40000]). */
    if (find("audiovae.state_dict.decoder.sr_cond_model.2.scale_embed.weight")) {
        static const int kIdx[6] = { 2, 3, 4, 5, 6, 7 };
        for (int idx : kIdx) {
            for (int kind = 0; kind < 2; ++kind) {
                const char* src_k = kind == 0 ? "scale_embed.weight" : "bias_embed.weight";
                const char* dst_k = kind == 0 ? "sr_scale" : "sr_bias";
                const std::string sn = "audiovae.state_dict.decoder.sr_cond_model." +
                                       std::to_string(idx) + "." + src_k;
                const SrcTensor* t = find(sn);
                if (!t || t->shape.size() != 2 || t->shape[0] < 4 || t->shape[1] <= 0) {
                    RAD_ERR("voxcpm2: %s missing or not [>=4, C]", sn.c_str());
                    return RAD_E_FORMAT;
                }
                const int64_t C = t->shape[1];
                std::vector<float> row((size_t)C);
                RAD_TRY(piece_f32(*t, 3 * C, C, row.data()));
                add_f32("voxcpm2." + std::string(dst_k) + "." + std::to_string(idx),
                        { C }, std::move(row));
            }
        }
    }
    return RAD_OK;
}

int Checkpoint::raon_mhc_fuse() {
    /* The Raon-1 release ships each mHC site unfused -- phi_pre [s, s*n], phi_post [s, s*n],
     * res.phi_z [m, s*n] (m = (s-1)^2), the three scalars alpha_pre/alpha_post/res.alpha_z,
     * res.eta, and b_pre [s], b_post [s], res.b_z [m] -- while the plugin declares and the
     * GGUF export ships the fused triple the route op reads: fn [2s+m, s*n] row-stacked
     * pre|post|z, scale(4) f32 = (alpha_pre, alpha_post, alpha_z, eta), base(2s+m) f32 =
     * b_pre|b_post|b_z. */
    const int64_t n_layer = meta_.m.n_layers, n = meta_.m.n_embd;
    int64_t s = 4;
    if (const char* v = meta_.get("raon_mhc_streams")) {
        char* end = nullptr;
        errno = 0;
        const long long x = std::strtoll(v, &end, 10);
        if (end == v || *end != '\0' || errno != 0) {
            RAD_ERR("raon_mhc_streams: '%s' is not a whole number", v);
            return RAD_E_FORMAT;
        }
        s = x;
    }
    if (n_layer < 1 || n_layer > 4096 || n < 1 || s < 1 || s > 16) return RAD_E_FORMAT;
    const int64_t m = (s - 1) * (s - 1), sel = 2 * s + m, sn = s * n;

    auto cat_f32 = [&](const std::initializer_list<const SrcTensor*> parts,
                       std::vector<float>& dst) -> int {
        for (const SrcTensor* t : parts) {
            const size_t off = dst.size(), k = (size_t)t->numel();
            dst.resize(off + k);
            RAD_TRY(piece_f32(*t, 0, t->numel(), dst.data() + off));
        }
        return RAD_OK;
    };
    auto add = [&](const std::string& name, std::vector<int64_t> shape, std::vector<float>&& v) {
        if (index_.count(name)) return RAD_OK;   /* the source already spells it */
        SrcTensor t;
        t.name      = name;
        t.rad_dtype = RAD_F32;
        t.shape     = std::move(shape);
        t.owned     = std::move(v);
        t.data      = t.owned.data();
        t.bytes     = (int64_t)(t.owned.size() * sizeof(float));
        index_.emplace(t.name, tensors_.size());
        tensors_.push_back(std::move(t));
        return RAD_OK;
    };

    for (int64_t l = 0; l < n_layer; ++l) {
        for (const char* site : { "self_attn_raon_mhc", "mlp_raon_mhc" }) {
            const std::string pfx = fmt("model.layers.%lld.%s", (long long)l, site);
            const std::string dst = fmt("blk.%lld.hc_%s", (long long)l,
                                        site[0] == 's' ? "attn" : "ffn");
            const SrcTensor* pp = find(pfx + ".phi_pre");
            if (!pp) continue;                                   /* GGUF: already fused */
            const SrcTensor *qp = find(pfx + ".phi_post"), *pz = find(pfx + ".res.phi_z"),
                            *ap = find(pfx + ".alpha_pre"), *aq = find(pfx + ".alpha_post"),
                            *az = find(pfx + ".res.alpha_z"), *et = find(pfx + ".res.eta"),
                            *bp = find(pfx + ".b_pre"), *bq = find(pfx + ".b_post"),
                            *bz = find(pfx + ".res.b_z");
            if (!qp || !pz || !ap || !aq || !az || !et || !bp || !bq || !bz) return RAD_E_FORMAT;
            auto holds_one = [](const SrcTensor* t) {
                return t->shape.empty() ? t->bytes > 0 : t->numel() >= 1;
            };
            if (pp->shape != std::vector<int64_t>{ s, sn } ||
                qp->shape != std::vector<int64_t>{ s, sn } ||
                pz->shape != std::vector<int64_t>{ m, sn } ||
                bp->shape != std::vector<int64_t>{ s } ||
                bq->shape != std::vector<int64_t>{ s } ||
                bz->shape != std::vector<int64_t>{ m } ||
                !holds_one(ap) || !holds_one(aq) || !holds_one(az) || !holds_one(et))
                return RAD_E_SHAPE;
            /* Materialize all three fused vectors before calling add() (which push_backs into
             * tensors_ and may invalidate the raw SrcTensor* pointers above). */
            std::vector<float> fnv, base;
            fnv.reserve((size_t)(sel * sn));
            RAD_TRY(cat_f32({ pp, qp, pz }, fnv));
            std::vector<float> sc(4, 0.f);
            const SrcTensor* scs[4] = { ap, aq, az, et };
            for (int i = 0; i < 4; ++i) RAD_TRY(piece_f32(*scs[i], 0, 1, &sc[i]));
            base.reserve((size_t)sel);
            RAD_TRY(cat_f32({ bp, bq, bz }, base));
            RAD_TRY(add(dst + "_fn.weight", { sel, sn }, std::move(fnv)));
            RAD_TRY(add(dst + "_scale.weight", { 4 }, std::move(sc)));
            RAD_TRY(add(dst + "_base.weight", { sel }, std::move(base)));
        }
    }
    return RAD_OK;
}

int ckpt_plane_rows(const CkptWeight& w, int k, int64_t r0, int64_t nr, void* dst,
                    std::string* why) {
    if (w.full) {      /* narrowed: its planes are the whole weight's */
        if (why) *why = "'" + w.name + "' " + w.why;
        return RAD_E_UNSUPPORTED;
    }
    auto refuse = [&](int rc, std::string m) {
        if (why) *why = std::move(m);
        return rc;
    };
    if (!(w.trivial || w.imported) || k < 0 || k >= w.enc.n_planes)
        return refuse(RAD_E_STATE, "not a plane of a trivial or imported encoding");
    /* A per-tensor NVFP4 level: one f32 for the piece (the plane's whole extent is one element). */
    if (!w.levels.empty() && !std::strcmp(w.enc.plane[k].role, "scale.1")) {
        if (r0 != 0 || nr != 1 || !w.levels[0])
            return refuse(RAD_E_SHAPE, "the level plane of '" + w.name + "' is one element");
        rad_store_f32(dst, w.enc.plane[k].dtype, 0, rad_load_f32(w.levels[0]->data, RAD_F32, 0));
        return RAD_OK;
    }
    const std::vector<const SrcTensor*>& src = k == 0 ? w.pieces : w.scales;
    int64_t pr = 0, pc = 0;
    rad_enc_plane_dims(&w.enc.plane[k], w.rows, w.cols, &pr, &pc);
    if (r0 < 0 || nr < 0 || r0 + nr > pr) return refuse(RAD_E_SHAPE, "plane rows out of range");
    const uint32_t dt = w.enc.plane[k].dtype;
    const int64_t eb = rad_dtype_bits(dt) / 8;
    uint8_t* o = (uint8_t*)dst;
    if (w.paro && w.pieces[0]->pbits && k <= 2) {
        /* Paro int5-bitplane, re-laid one row of the logical [N, K] matrix at a time. The
         * checkpoint packs along N: qweight [K, N/8] holds eight low nibbles per word in AWQ order
         * (column c of a group of eight is in nibble nib(c)), and qweight_hi [K, N/32] the fifth
         * bit of 32 columns at bit n % 32. Zero points use the same two packings over [G, N]. */
        auto nib = [](int c) { return c % 2 == 0 ? c / 2 : 4 + c / 2; };      /* AWQ order */
        auto u32 = [](const SrcTensor& t, int64_t i) {
            uint32_t v;
            std::memcpy(&v, (const uint8_t*)t.data + i * 4, 4);
            return v;
        };
        int64_t base = 0;
        for (size_t pi = 0; pi < w.pieces.size(); ++pi) {
            const SrcTensor* pc = w.pieces[pi];
            const int64_t Np = pc->shape[0], K = pc->shape[1], G = K / 128;
            const SrcTensor *hip = pc->aux[0], *qzp = pc->aux[1], *qzhp = pc->aux[2];
            const SrcTensor& sc = *w.scales[pi];
            for (int64_t r = std::max(r0, base); r < std::min(r0 + nr, base + Np); ++r) {
                const int64_t n = r - base;
                const int cn = (int)(n % 8);
                if (k == 0) {
                    const int pb = pc->pbits;
                    const int64_t rb = (K * pb + 7) / 8;
                    std::memset(o, 0, (size_t)rb);
                    for (int64_t kk = 0; kk < K; ++kk) {
                        const uint32_t lo = (u32(*pc, kk * (Np / 8) + n / 8) >> (4 * nib(cn))) & 15u;
                        const uint32_t h = pb == 5 ? (u32(*hip, kk * (Np / 32) + n / 32) >> (n % 32)) & 1u : 0u;
                        const uint32_t code = lo | (h << 4);
                        const int64_t bit = kk * pb;
                        const uint32_t sh = (uint32_t)(bit & 7);
                        const uint32_t v = code << sh;
                        o[bit >> 3] |= (uint8_t)(v & 0xFFu);
                        if (sh + pb > 8) o[(bit >> 3) + 1] |= (uint8_t)(v >> 8);
                    }
                    o += rb;
                } else if (k == 1) {
                    for (int64_t g = 0; g < G; ++g) {
                        std::memcpy(o, (const uint8_t*)sc.data + (g * Np + n) * 2, 2);
                        o += 2;
                    }
                } else {
                    for (int64_t g = 0; g < G; ++g) {
                        const uint32_t lo = (u32(*qzp, g * (Np / 8) + n / 8) >> (4 * nib(cn))) & 15u;
                        const uint32_t h = pc->pbits == 5 ? (u32(*qzhp, g * (Np / 32) + n / 32) >> (n % 32)) & 1u : 0u;
                        *o++ = (uint8_t)(lo | (h << 4));
                    }
                }
            }
            base += Np;
        }
        return RAD_OK;
    }
    if (w.paro && std::strncmp(w.enc.plane[k].role, "meta", RAD_ENC_STR) == 0) {
        /* The M2XFP4 grid's metadata byte a group, as stored: [N][K/32], one byte a group, the
         * subgroup multipliers packed in it (subgroup s in bits [2s, 2s+2)). The checkpoint packs
         * along N the way the plane does, so a row is a memcpy. */
        int64_t base = 0;
        for (size_t p = 0; p < w.pieces.size() && p < w.pq_meta.size(); ++p) {
            const SrcTensor& m = *w.pq_meta[p];
            const int64_t Np = w.pieces[p]->shape[0];
            /* The pieces view is the logical [N, K] codes; one metadata byte covers 32 of K. */
            const int64_t ng = w.pieces[p]->shape[1] / 32;
            if (m.shape.size() != 2 || m.shape[0] != Np || m.shape[1] != ng)
                return refuse(RAD_E_SHAPE, "'" + m.name + "' is not the [" + std::to_string(Np) +
                                           ", " + std::to_string(ng) + "] metadata plane of '" +
                                           w.pieces[p]->name + "'; a stacked form it cannot be "
                                           "sliced out of is refused rather than packed");
            const int64_t lo = std::max(r0, base), hi = std::min(r0 + nr, base + Np);
            if (hi > lo) {
                std::memcpy(o, (const uint8_t*)m.data + (lo - base) * ng,
                            (size_t)((hi - lo) * ng));
                o += (hi - lo) * ng;
            }
            base += Np;
        }
        return RAD_OK;
    }
    if (w.paro && std::strncmp(w.enc.plane[k].role, "t.", 2) == 0) {
        /* A rotation table, built a row at a time: pairs converted from group-local to whole-row
         * columns, angles widened, the channel scale inverted (the checkpoint multiplies the
         * activation by it; t.scale is the factor the stored row was multiplied by), and the part
         * ends. */
        const RadEncPlane& pl = w.enc.plane[k];
        const int64_t P = (int64_t)w.pieces.size(), S = w.pq_pairs[0]->shape[0], K = w.cols;
        const std::string role = pl.role;
        for (int64_t r = r0; r < r0 + nr; ++r) {
            if (role == "t.pairs") {
                const int16_t* pv = (const int16_t*)w.pq_pairs[(size_t)(r / S)]->data + (r % S) * K;
                int32_t* d = (int32_t*)o;
                for (int64_t c = 0; c < K; ++c)
                    d[c] = (int32_t)((c / kParoGroup) * kParoGroup + pv[c]);
                o += K * 4;
            } else if (role == "t.angle") {
                const SrcTensor& th = *w.pq_theta[(size_t)(r / S)];
                float* d = (float*)o;
                for (int64_t c = 0; c < K / 2; ++c)
                    d[c] = rad_load_f32(th.data, th.rad_dtype, (r % S) * (K / 2) + c);
                o += K / 2 * 4;
            } else if (role == "t.scale") {
                const SrcTensor& cs = *w.pq_scale[(size_t)r];
                float* d = (float*)o;
                for (int64_t c = 0; c < K; ++c) d[c] = 1.0f / rad_load_f32(cs.data, cs.rad_dtype, c);
                o += K * 4;
            } else if (role == "t.part") {
                int32_t* d = (int32_t*)o;
                int64_t end = 0;
                for (int64_t q = 0; q < P; ++q) {
                    end += w.pieces[(size_t)q]->shape[0];
                    d[q] = (int32_t)end;
                }
                o += P * 4;
            } else if (role == "t.dense") {
                /* Row r is part r / (K/128), group r % (K/128): its group-local stages composed. */
                const int64_t nkb = K / kParoGroup, H = kParoGroup / 2, q = r / nkb, g = r % nkb;
                const int16_t* pv = (const int16_t*)w.pq_pairs[(size_t)q]->data;
                const SrcTensor& th = *w.pq_theta[(size_t)q];
                std::vector<int32_t> ia((size_t)(S * H)), ib((size_t)(S * H));
                std::vector<float> an((size_t)(S * H));
                for (int64_t st = 0; st < S; ++st)
                    for (int64_t j = 0; j < H; ++j) {
                        const int64_t at = st * H + j;
                        ia[(size_t)at] = pv[st * K + g * kParoGroup + 2 * j];
                        ib[(size_t)at] = pv[st * K + g * kParoGroup + 2 * j + 1];
                        an[(size_t)at] = rad_load_f32(th.data, th.rad_dtype, st * (K / 2) + g * H + j);
                    }
                paro_compose_dense(S, ia.data(), ib.data(), an.data(), (uint16_t*)o);
                o += kParoGroup * kParoGroup * 2;
            } else {
                return refuse(RAD_E_STATE, "plane '" + role + "' of a ParoQuant weight is not a table");
            }
        }
        return RAD_OK;
    }
    if (w.imported && !w.paro && (w.pieces[0]->gptq_group || w.pieces[0]->ct_group)) {
        /* GPTQ-packed and CT-INT4, re-laid row by row. Both store each code plus 2^(bits-1)
         * (GPTQ's symmetric zero point, CT's packing offset), so a signed code is the stored field
         * with its top bit flipped and an unsigned one (CT's asymmetric codes, or an `import`
         * rule's codes=uN) is the field as stored.
         *   codes  GPTQ: a column of the qweight, its words' bytes in order (int4: two codes a
         *          byte, low nibble first); CT: a row of the packed words, already in that order
         *   scale  GPTQ: a column of the scale tensor, one per 128 of K; CT: a row of the scale
         *          tensor, one per group. Stored in the plane's dtype, rounded to nearest (bf16
         *          by default for GPTQ, as shipped for CT)
         *   zero   CT's asymmetric zero point as stored, or 2^(bits-1) for a symmetric grid an
         *          `import` rule made unsigned */
        const std::string role = w.enc.plane[k].role;
        const bool unsign = unsigned_int_dt(w.enc.plane[0].dtype);
        int64_t base = 0;
        for (size_t p = 0; p < w.pieces.size(); ++p) {
            const SrcTensor& c = *w.pieces[p];
            const SrcTensor& s = *w.scales[p];
            const int64_t N = c.shape[0], K = c.shape[1];
            const int bits = c.ct_group ? 4 : c.gptq_bits;
            const uint8_t flip = unsign ? 0 : bits == 4 ? 0x88 : 0x80;
            /* Scales a row: one per CT group, or one per 128 of K for GPTQ. */
            const int64_t gs = c.ct_group ? c.ct_group : 128, G = K / gs;
            for (int64_t r = std::max(r0, base); r < std::min(r0 + nr, base + N); ++r) {
                const int64_t n = r - base;
                if (role == "codes" && c.ct_group) {
                    const uint8_t* q = (const uint8_t*)c.data + n * (K / 2);
                    if (w.enc.plane[0].dtype == RAD_I8) {   /* import codes=i8 */
                        for (int64_t i = 0; i < K / 2; ++i) {
                            *o++ = (uint8_t)(int8_t)((int)(q[i] & 0xFu) - 8);
                            *o++ = (uint8_t)(int8_t)((int)(q[i] >> 4) - 8);
                        }
                    } else {
                        for (int64_t i = 0; i < K / 2; ++i) *o++ = q[i] ^ flip;
                    }
                } else if (role == "codes") {
                    const uint8_t* q = (const uint8_t*)c.data;
                    for (int64_t wi = 0; wi < K * c.gptq_bits / 32; ++wi) {
                        uint32_t v;
                        std::memcpy(&v, q + (wi * N + n) * 4, 4);
                        for (int b = 0; b < 4; ++b) *o++ = (uint8_t)(v >> (8 * b)) ^ flip;
                    }
                } else if (role == "scale") {
                    for (int64_t g = 0; g < G; ++g)
                        rad_store_f32(o, dt, g, rad_load_f32(s.data, s.rad_dtype,
                                                             c.ct_group ? n * G + g
                                                                        : ((g * 128) / c.gptq_group) * N + n));
                    o += G * eb;
                } else if (role == "zero") {
                    const int64_t zb = rad_enc_row_bytes(dt, G);
                    std::memset(o, 0, (size_t)zb);
                    for (int64_t g = 0; g < G; ++g)
                        rad_store_code(o, dt, g, c.ct_zero ? ct_zero_at(c, n, g) : 1 << (bits - 1));
                    o += zb;
                } else {
                    return refuse(RAD_E_STATE, "plane '" + role + "' is not one of an integer grid");
                }
            }
            base += N;
        }
        return RAD_OK;
    }
    if (w.ggml_blocks && w.pieces[0]->ggml == lq::ggml::TYPE_Q2_0) {
        /* A Q2_0 block is a half and 16 bytes of codes, value j in bits 2j..2j+1, which is where
         * the u2 plane keeps element j: the codes are the blocks without their scales. */
        if (w.enc.plane[k].kind == RAD_PLANE_TABLE) {
            static const int8_t kLevel[4] = { -1, 0, 1, 2 };
            std::memcpy(o, kLevel, (size_t)(nr * 4));
            return RAD_OK;
        }
        const bool codes = !std::strcmp(w.enc.plane[k].role, "codes");
        const int64_t rb = w.cols / 64 * 18;
        int64_t base = 0;
        for (const SrcTensor* piece : w.pieces) {
            const int64_t prows = piece->numel() / w.cols;
            for (int64_t r = std::max(r0, base); r < std::min(r0 + nr, base + prows); ++r) {
                const uint8_t* b = (const uint8_t*)piece->data + (r - base) * rb;
                for (int64_t g = 0; g < w.cols / 128; ++g, b += 36) {
                    if (codes) {
                        std::memcpy(o, b + 2, 16);
                        std::memcpy(o + 16, b + 20, 16);
                        o += 32;
                        continue;
                    }
                    if (std::memcmp(b, b + 18, 2))
                        return refuse(RAD_E_UNSUPPORTED,
                                      "'" + piece->name + "' row " + std::to_string(r - base) +
                                          " has two scales in columns " + std::to_string(g * 128) +
                                          ".." + std::to_string(g * 128 + 127) + ", and the two-bit "
                                          "form keeps one per 128; give the weight a recipe rule");
                    uint16_t h;
                    std::memcpy(&h, b, 2);
                    rad_store_f32(o, RAD_BF16, 0, lq::ggml::f16_to_f32(h));
                    o += 2;
                }
            }
            base += prows;
        }
        return RAD_OK;
    }
    if (w.ggml_blocks) {
        /* GGUF blocks, split one row at a time into every plane's row: a call pays the whole row
         * for the one plane it keeps, and rad-convert asks plane by plane. A TABLE plane's row
         * buffer holds the whole table (the split fills it on every call); its rows come out of
         * it, so a tensor shorter than the table still yields the table in full. */
        int64_t at[RAD_ENC_MAX_PLANES + 1] = { 0 };
        for (int i = 0; i < w.enc.n_planes; ++i) {
            int64_t qr = 0, qc = 0;
            rad_enc_plane_dims(&w.enc.plane[i], 1, w.cols, &qr, &qc);
            int64_t bytes = rad_enc_row_bytes(w.enc.plane[i].dtype, qc);
            if (w.enc.plane[i].kind == RAD_PLANE_TABLE)
                bytes = rad_enc_plane_bytes(&w.enc.plane[i], 1, w.cols);
            at[i + 1] = at[i] + bytes;
        }
        std::vector<uint8_t> split((size_t)at[w.enc.n_planes]);
        uint8_t* row[RAD_ENC_MAX_PLANES] = { nullptr };
        for (int i = 0; i < w.enc.n_planes; ++i) row[i] = split.data() + at[i];
        const RadEncPlane& pk = w.enc.plane[k];
        /* A zero-padded weight (resolve_pad): each row's blocks assembled from the source's and
         * zero blocks, then split like any row. */
        std::vector<uint8_t> padrow;
        const GgufDtype* pgd = w.padded ? gguf_dtype(w.pieces[0]->ggml) : nullptr;
        if (w.padded) {
            if (!pgd || pgd->blck <= 0 || w.cols <= 0 || w.cols % pgd->blck)
                return refuse(RAD_E_SHAPE, "'" + w.name + "' is padded to " +
                                           std::to_string(w.cols) + " columns, no whole blocks");
            padrow.assign((size_t)(w.cols / pgd->blck * (int64_t)pgd->block_bytes), 0);
        }
        if (pk.kind == RAD_PLANE_TABLE) {
            const SrcTensor& p0 = *w.pieces[0];
            ggml_plane_row(p0.ggml, w.enc, w.padded ? padrow.data() : (const uint8_t*)p0.data,
                           w.cols, row);
            const int64_t trow = rad_enc_row_bytes(pk.dtype, pk.extent[1]);
            for (int64_t r = 0; r < nr; ++r)
                std::memcpy(o + r * trow, row[k] + (r0 + r) * trow, (size_t)trow);
            return RAD_OK;
        }
        if (w.cols <= 0)
            return refuse(RAD_E_SHAPE, "'" + w.name + "' has no columns");
        if (w.padded) {
            const SrcTensor& a = *w.pieces[0];
            const int64_t acols = a.shape.empty() ? 0 : a.shape.back();
            const int64_t bb = (int64_t)pgd->block_bytes;
            if (acols <= 0 || acols % pgd->blck || a.bytes != a.numel() / pgd->blck * bb)
                return refuse(RAD_E_SHAPE, "'" + a.name + "' is not whole rows of " +
                                           pgd->name + " blocks");
            const int64_t arb = acols / pgd->blck * bb;
            for (int64_t r = r0; r < r0 + nr; ++r) {
                uint8_t* dst = padrow.data();
                const int rc = walk_padded(
                    w, r * w.cols, (r + 1) * w.cols,
                    [&](const SrcTensor& src, int64_t e, int64_t run) {
                        if ((e % acols) % pgd->blck || run % pgd->blck) return (int)RAD_E_SHAPE;
                        const int64_t n = run / pgd->blck * bb;
                        std::memcpy(dst, (const uint8_t*)src.data + (e / acols) * arb +
                                             (e % acols) / pgd->blck * bb, (size_t)n);
                        dst += n;
                        return (int)RAD_OK;
                    },
                    [&](int64_t run) {
                        const int64_t n = run / pgd->blck * bb;
                        std::memset(dst, 0, (size_t)n);
                        dst += n;
                    });
                if (rc != RAD_OK)
                    return refuse(RAD_E_SHAPE, "'" + w.name + "': row " + std::to_string(r) +
                                               " does not fall on whole blocks");
                ggml_plane_row(a.ggml, w.enc, padrow.data(), w.cols, row);
                std::memcpy(o, row[k], (size_t)(at[k + 1] - at[k]));
                o += at[k + 1] - at[k];
            }
            return RAD_OK;
        }
        int64_t base = 0;
        for (const SrcTensor* piece : w.pieces) {
            const int64_t prows = piece->numel() / w.cols;
            if (prows <= 0)
                return refuse(RAD_E_SHAPE, "'" + piece->name + "' has no rows");
            const int64_t rb = piece->bytes / prows;
            for (int64_t r = std::max(r0, base); r < std::min(r0 + nr, base + prows); ++r) {
                ggml_plane_row(piece->ggml, w.enc, (const uint8_t*)piece->data + (r - base) * rb,
                               w.cols, row);
                std::memcpy(o, row[k], (size_t)(at[k + 1] - at[k]));
                o += at[k + 1] - at[k];
            }
            base += prows;
        }
        return RAD_OK;
    }
    if (k == 0) {
        const int64_t bits = rad_dtype_bits(dt);
        std::vector<float> fbuf;
        auto copy_run = [&](const SrcTensor& s, int64_t e, int64_t n) -> int {
            if ((e * bits) % 8 || (n * bits) % 8) return RAD_E_SHAPE;
            if (s.loras.empty()) {
                std::memcpy(o, (const uint8_t*)s.data + e * bits / 8, (size_t)(n * bits / 8));
            } else {
                if (s.rad_dtype != dt) return RAD_E_UNSUPPORTED;
                fbuf.resize((size_t)n);
                const int rc = piece_f32(s, e, n, fbuf.data());
                if (rc != RAD_OK) return rc;
                for (int64_t i = 0; i < n; ++i) rad_store_f32(o, dt, i, fbuf[(size_t)i]);
            }
            o += n * bits / 8;
            return RAD_OK;
        };
        if (w.padded) {
            return walk_padded(
                w, r0 * pc, (r0 + nr) * pc,
                [&](const SrcTensor& a, int64_t e, int64_t run) { return copy_run(a, e, run); },
                [&](int64_t run) {
                    std::memset(o, 0, (size_t)(run * eb));
                    o += run * eb;
                });
        }
        /* Codes: the pieces joined, bytes as stored. Sub-byte codes (MXFP4) join along rows of even
         * width, so every run is byte-aligned. */
        Joined j;
        j.init(src, w.concat_dim);
        return j.walk(r0 * pc, (r0 + nr) * pc,
                      [&](int p, int64_t e, int64_t n) { return copy_run(*src[(size_t)p], e, n); });
    }
    /* An FP8 scale shipped once per row or per tensor and written per row (a per-tensor piece's
     * scale repeated), or over the block grid an `import` rule asks for, rounded to the plane's
     * dtype. ckpt_import_form checked that every block's rows share their scale. */
    auto piece_rows = [](const SrcTensor& t) -> int64_t {
        int64_t pr = 0, pc_unused = 0;
        rad_enc_view((uint32_t)t.shape.size(), t.shape.data(), &pr, &pc_unused);
        return pr;
    };
    bool any_one = false;
    for (size_t p = 0; p < src.size() && k > 0; ++p)
        any_one = any_one || per_tensor_scale(*src[p], piece_rows(*w.pieces[p]));
    if (w.imported && k > 0 &&
        (dt != src[0]->rad_dtype || w.enc.plane[k].block[0] != 1 || w.form.block[1] != 0 || any_one)) {
        const int64_t br = w.enc.plane[k].block[0] > 0 ? w.enc.plane[k].block[0] : w.rows;
        for (int64_t i = r0; i < r0 + nr; ++i) {
            /* Logical row i * br's piece, and its scale. */
            int64_t r = i * br, base = 0;
            size_t p = 0;
            while (p + 1 < w.pieces.size() && r >= base + piece_rows(*w.pieces[p]))
                base += piece_rows(*w.pieces[p++]);
            const SrcTensor& s = *src[p];
            const bool one = per_tensor_scale(s, piece_rows(*w.pieces[p]));
            const float v = rad_load_f32(s.data, s.rad_dtype, one ? 0 : r - base);
            for (int64_t j = 0; j < pc; ++j) rad_store_f32(o, dt, j, v);
            o += pc * eb;
        }
        return RAD_OK;
    }
    /* A scale plane: the pieces' scale rows in sequence. */
    int64_t base = 0;
    for (const SrcTensor* s : src) {
        int64_t sr = 0, scl = 0;
        rad_enc_view((uint32_t)s->shape.size(), s->shape.data(), &sr, &scl);
        if (s->shape.size() == 1) { sr = s->shape[0]; scl = 1; }       /* one scale per row */
        const int64_t lo = std::max(r0, base), hi = std::min(r0 + nr, base + sr);
        if (hi > lo) {
            std::memcpy(o, (const uint8_t*)s->data + (lo - base) * scl * eb,
                        (size_t)((hi - lo) * scl * eb));
            o += (hi - lo) * scl * eb;
        }
        base += sr;
    }
    return RAD_OK;
}

}  /* namespace rad */
