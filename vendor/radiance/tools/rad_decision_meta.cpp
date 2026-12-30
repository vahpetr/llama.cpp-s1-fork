/* rad_decision_meta.cpp -- decision-model container metadata loaders (clef, readout, laya,
 * hsdecide) extracted from tools/rad_convert.cpp. */
#include "format/checkpoint.h"
#include "rad_internal.h"
#include "util/json.h"

#include <sys/stat.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace rad {

namespace {
bool file_exists(const std::string& p) { std::ifstream f(p); return (bool)f; }
std::string checkpoint_dir(const std::string& in, const std::string& config_dir) {
    if (!config_dir.empty()) return config_dir;
    struct stat st{};
    if (stat(in.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) return in;
    const size_t sl = in.find_last_of('/');
    return sl == std::string::npos ? std::string(".") : in.substr(0, sl);
}
}  /* namespace */

/* clef (decision.type=clef): the head's geometry from joint_head_config.json beside the
 * checkpoint, and its three learned scalars from the head's own tensors (joint_head.safetensors,
 * merged with --add), into the header. The plugin declares the head from the geometry
 * (arch/common/rad_block_clef.h) and the server applies the scalars (core/server/adapters/clef.h). */
int clef_metadata(const std::string& in, const std::string& config_dir, const Checkpoint& ck,
                  MetaOwn& meta) {
    /* The head lives in the clef plugins, selected by the architecture id. A container that
     * says decision.type=clef but keeps its trunk's id would load the trunk alone and answer
     * /v1/systemone from a head that never ran. clef wraps the qwen35 trunks, clef4 the
     * Qwen4-Exp one (clef-2, a Qwen4-35B-A3B fine-tune). */
    if (meta.arch != "clef" && meta.arch != "clef4") {
        RAD_ERR("%s: decision.type=clef needs a clef plugin: convert with --arch clef (qwen35) "
                "or --arch clef4 (qwen4exp); the container's architecture is '%s'", in.c_str(),
                meta.arch.c_str());
        return -1;
    }
    const std::string dir = checkpoint_dir(in, config_dir);
    const std::string path = dir + "/joint_head_config.json";
    std::ifstream f(path);
    if (!f) {
        RAD_ERR("%s: decision.type=clef needs the head's joint_head_config.json beside the "
                "checkpoint (or under --config)", path.c_str());
        return -1;
    }
    Json c;
    try { f >> c; } catch (const std::exception& e) {
        RAD_ERR("%s: %s", path.c_str(), e.what());
        return -1;
    }
    if (!c.is_object()) {
        RAD_ERR("%s: not a JSON object", path.c_str());
        return -1;
    }
    try {
        for (const char* k :
             { "hidden_size", "width", "routing_layers", "layers", "heads", "feedforward" }) {
            if (!c.contains(k) || !c[k].is_number_integer() || c[k].get<long long>() <= 0) {
                RAD_ERR("%s: `%s` is missing or not a positive integer", path.c_str(), k);
                return -1;
            }
            meta.set(std::string("decision.clef.") + k, std::to_string(c[k].get<long long>()));
        }
    } catch (const std::exception& e) {
        RAD_ERR("%s: %s", path.c_str(), e.what());
        return -1;
    }
    for (const char* k : { "prior_logit_scale", "joint_logit_scale", "residual_gate" }) {
        const SrcTensor* t = ck.find(k);
        if (!t || !t->data || t->bytes < 2) {
            RAD_ERR("the head's `%s` is not in the checkpoint: add joint_head.safetensors with "
                    "--add", k);
            return -1;
        }
        float v = 0.0f;
        if (t->rad_dtype == RAD_BF16 && t->bytes == 2) {
            uint16_t h = 0;
            std::memcpy(&h, t->data, 2);
            const uint32_t u = (uint32_t)h << 16;
            std::memcpy(&v, &u, 4);
        } else if (t->rad_dtype == RAD_F32 && t->bytes == 4) {
            std::memcpy(&v, t->data, 4);
        } else {
            RAD_ERR("the head's `%s` is %s (%lld bytes); scalar bf16 or f32 is read", k,
                    rad_dtype_name(t->rad_dtype), (long long)t->bytes);
            return -1;
        }
        if (!std::isfinite(v)) {
            RAD_ERR("the head's `%s` is not finite", k);
            return -1;
        }
        char s[32];
        std::snprintf(s, sizeof s, "%.9g", (double)v);
        meta.set(std::string("decision.clef.") + k, s);
    }
    RAD_INFO("clef     head %s x %s, %s routing + %s decoder layers; scalars from the checkpoint",
             meta.get("decision.clef.width"), meta.get("decision.clef.heads"),
             meta.get("decision.clef.routing_layers"), meta.get("decision.clef.layers"));
    return 0;
}

/* readout (decision.type=readout): the 255-code decision readout models (GLiDE, PKU-KCL-Meteor,
 * Adjudex, pplx-decider; arch/common/rad_block_readout.h). decision_config.json beside the
 * checkpoint gives the answer codes, the temperature, how the readout is computed and GLiDE's
 * recurrent depth; readout.safetensors' `weight` is added to the checkpoint when --add has not.
 * The prompt is the server's, by `decision.readout.template` (core/server/adapters/readout.h): set it with
 * --set where decision_config.json does not name its prompt. */
int readout_metadata(const std::string& in, const std::string& config_dir, Checkpoint& ck,
                     MetaOwn& meta) {
    if (meta.arch != "readout") {
        RAD_ERR("%s: decision.type=readout needs the readout plugins: convert with --arch readout "
                "(the container's architecture is '%s')", in.c_str(), meta.arch.c_str());
        return -1;
    }
    const std::string dir = checkpoint_dir(in, config_dir);
    const std::string path = dir + "/decision_config.json";
    std::ifstream f(path);
    Json c;
    if (!f) {
        RAD_ERR("%s: decision.type=readout reads the release's decision_config.json", path.c_str());
        return -1;
    }
    try { f >> c; } catch (const std::exception& e) {
        RAD_ERR("%s: %s", path.c_str(), e.what());
        return -1;
    }
    auto bad = [&](const char* why) {
        RAD_ERR("%s: %s", path.c_str(), why);
        return -1;
    };
    if (!c.is_object()) return bad("not an object");
    try {
    const std::string mode = c.value("attention_mode", std::string("causal"));
    if (mode != "noncausal_full_attention") {
        /* block_bidirectional (Adjudex 0.8B v7: the prefix up to the state reads itself both ways,
         * the rest reads everything) needs a per-request prefix length and a masked attention that
         * are not here; causal is no readout mode of these releases. */
        const std::string why = "attention_mode is \"" + mode +
                                "\", not noncausal_full_attention, the one mode served";
        return bad(why.c_str());
    }
    if (c.value("pooling", std::string("last")) != "last")
        return bad("pooling is not `last`, the one pooling served");
    if (c.contains("loop")) return bad("`loop` (question-block looping) is not served");
    const Json& codes = c.contains("codes") ? c["codes"] : Json();
    if (!codes.is_array() || codes.size() != 255) return bad("`codes` is not 255 answer codes");
    std::string cs;
    for (const Json& k : codes) {
        if (!k.is_string() || k.get<std::string>().empty() ||
            k.get<std::string>().find_first_of(" \t\n") != std::string::npos)
            return bad("an answer code is not a word");
        cs += (cs.empty() ? "" : " ") + k.get<std::string>();
    }
    meta.set("decision.readout.codes", cs);
    const double t = c.value("temperature", 1.0);
    if (!(t > 0.0) || !std::isfinite(t)) return bad("`temperature` is not a positive number");
    char num[40];
    std::snprintf(num, sizeof num, "%.17g", t);
    meta.set("decision.readout.temperature", num);
    /* Meteor multiplies in f32 (`readout_dtype`); the others run the Linear in the model's bf16. */
    meta.set("decision.readout.dtype",
             c.value("readout_dtype", std::string("bfloat16")) == "float32" ? "f32" : "bf16");
    if (c.contains("midloop") && !c["midloop"].is_null()) {
        const Json& ml = c["midloop"];
        if (!ml.is_object() || ml.value("strategy", std::string("euler")) != "euler" ||
            ml.value("conv", std::string("A")) != "A" || ml.value("n_gate", 0) != 0 ||
            ml.value("n_lora", 0) != 0)
            return bad("`midloop` is not the parameter-free damped-Euler recurrence served");
        std::vector<std::pair<int, int>> blocks;
        if (ml.contains("blocks")) {
            if (!ml["blocks"].is_array() || ml["blocks"].empty())
                return bad("midloop `blocks` is not a non-empty array");
            for (const Json& bl : ml["blocks"]) {
                if (!bl.is_array() || bl.size() != 2 || !bl[0].is_number_integer() ||
                    !bl[1].is_number_integer())
                    return bad("a midloop block is not [a, b]");
                const int ba = bl[0].get<int>(), bb = bl[1].get<int>();
                if (ba < 0 || bb < ba) return bad("a midloop block has invalid layer bounds");
                blocks.push_back({ ba, bb });
            }
        } else {
            const int ba = ml.value("a", -1), bb = ml.value("b", -1);
            if (ba < 0 || bb < ba) return bad("midloop has invalid [a, b] bounds");
            blocks.push_back({ ba, bb });
        }
        const int passes = ml.value("passes", 1);
        if (passes <= 0) return bad("midloop `passes` must be positive");
        std::sort(blocks.begin(), blocks.end(),
                  [](const auto& x, const auto& y) { return x.second < y.second; });
        std::string bs;
        for (const auto& [a, b] : blocks)
            bs += (bs.empty() ? "" : " ") + std::to_string(a) + "-" + std::to_string(b);
        meta.set("decision.readout.midloop.blocks", bs);
        meta.set("decision.readout.midloop.passes", std::to_string(passes));
    }
    /* GLiDE names its prompt in `prompt_format` and d3 its release in `format_id` (or `prompt`
     * `d3`); another release's template is given with --set. */
    if (!meta.get("decision.readout.template")) {
        const std::string pf = c.value("prompt_format", std::string());
        if (pf == "glide-v1" || pf.rfind("quick-empty-think", 0) == 0)
            meta.set("decision.readout.template", "glide");
        else if (c.value("format_id", std::string()) == "d3-code-readout-v1" ||
                 c.value("prompt", std::string()) == "d3")
            meta.set("decision.readout.template", "d3");
        else
            return bad("names no prompt this converter knows: --set decision.readout.template=NAME, "
                       "a template the server has (core/server/adapters/readout_NAME.cpp)");
    }
    } catch (const std::exception& e) {
        return bad(e.what());
    }
    /* Meteor, Adjudex and pplx-decider save the bare Qwen3_5Model: `language_model.*` and
     * `visual.*` where the qwen35 trunk reads the full model's `model.` names. */
    if (!ck.find("model.language_model.embed_tokens.weight") &&
        ck.find("language_model.embed_tokens.weight")) {
        const int a = ck.rename_prefix("language_model.", "model.language_model.");
        const int v = ck.rename_prefix("visual.", "model.visual.");
        if (a < 0 || v < 0) return -1;
        RAD_INFO("readout  %d tensor(s) read under model.: a bare Qwen3_5Model checkpoint", a + v);
    }
    if (!ck.find("weight")) {
        const std::string ro = dir + "/readout.safetensors";
        if (!file_exists(ro) || ck.add_file(ro) < 0) {
            RAD_ERR("%s: the readout is not in the checkpoint and cannot be added", ro.c_str());
            return -1;
        }
        RAD_INFO("added    %s", ro.c_str());
    }
    RAD_INFO("readout  template %s, temperature %s, %s readout%s%s",
             meta.get("decision.readout.template"), meta.get("decision.readout.temperature"),
             meta.get("decision.readout.dtype"),
             meta.get("decision.readout.midloop.blocks") ? ", midloop " : "",
             meta.get("decision.readout.midloop.blocks") ? meta.get("decision.readout.midloop.blocks")
                                                         : "");
    return 0;
}

/* The rounding every Laya checkpoint needs: the release ships f16 (laya.train saves .half()), and
 * the laya plugin reads its linears and tables in bf16, as the release computes them on a card.
 * Norms and biases are declared f32, an exact widening of f16, so no rule names them. */
extern const char* const kLayaBf16 =
    "token_embd.weight          cast dtype=bf16\n"
    "type_emb.weight            cast dtype=bf16\n"
    "scorer.fc1.weight          cast dtype=bf16\n"
    "scorer.fc2.weight          cast dtype=bf16\n"
    "blk.*.attn_qkv.weight      cast dtype=bf16\n"
    "blk.*.attn_out.weight      cast dtype=bf16\n"
    "blk.*.ffn_in_gate.weight   cast dtype=bf16\n"
    "blk.*.ffn_down.weight      cast dtype=bf16\n"
    "head.*.attn_qkv.weight     cast dtype=bf16\n"
    "head.*.attn_out.weight     cast dtype=bf16\n"
    "head.*.ffn_up.weight       cast dtype=bf16\n"
    "head.*.ffn_down.weight     cast dtype=bf16\n";

/* Laya (a checkpoint whose config.json says model_type laya, or --set decision.type=laya): the
 * release keeps its parts in folders, so the encoder's geometry comes from encoder/config.json,
 * the head's settings from rl_agent_config.json and the vocabulary from tokenizer/. The plugin
 * declares from the geometry (arch/laya); the server builds each question's sequence from the
 * special tokens and lengths and applies the fitted temperatures (core/server/adapters/laya.h). */
int laya_metadata(const std::string& in, const std::string& config_dir, MetaOwn& meta,
                  std::string* tokjson) {
    if (meta.arch != "laya") {
        RAD_ERR("%s: decision.type=laya needs a Laya checkpoint directory, whose config.json says "
                "model_type laya (this one's architecture is '%s')", in.c_str(), meta.arch.c_str());
        return -1;
    }
    const std::string dir = checkpoint_dir(in, config_dir);
    auto read_json = [](const std::string& path, Json* j) {
        std::ifstream f(path);
        if (!f) {
            RAD_ERR("%s: a Laya checkpoint carries it; cannot read it", path.c_str());
            return -1;
        }
        try { f >> *j; } catch (const std::exception& e) {
            RAD_ERR("%s: %s", path.c_str(), e.what());
            return -1;
        }
        return j->is_object() ? 0 : -1;
    };

    /* The encoder's own config: its geometry and free-form keys (layer_types, local_attention,
     * the rotary thetas), keeping the checkpoint's model_type, which named the plugin. */
    MetaOwn enc;
    if (meta_from_config_json(dir + "/encoder", &enc) != RAD_OK) return -1;
    for (size_t i = 0; i < enc.keys.size(); ++i)
        if (enc.keys[i] != "model_type" && enc.keys[i] != "architectures")
            meta.set(enc.keys[i], enc.vals[i]);
    meta.m = enc.m;

    Json rl;
    if (read_json(dir + "/rl_agent_config.json", &rl) < 0) return -1;
    const std::pair<const char*, long long> counts[] = { { "max_len", 1 }, { "head_max_len", 1 },
                                                         { "head_layers", 0 } };
    for (const auto& [k, least] : counts) {
        if (!rl.contains(k) || !rl[k].is_number_integer() || rl[k].get<long long>() < least) {
            RAD_ERR("%s/rl_agent_config.json: `%s` is missing or not a count", dir.c_str(), k);
            return -1;
        }
        meta.set(std::string("decision.laya.") + k, std::to_string(rl[k].get<long long>()));
    }
    if (rl.contains("option_layout") && rl["option_layout"] != "sequential") {
        RAD_ERR("%s/rl_agent_config.json: option_layout '%s'; the sequential layout every "
                "published checkpoint uses is served", dir.c_str(),
                rl["option_layout"].dump().c_str());
        return -1;
    }
    auto num = [](double v) {
        char s[32];
        std::snprintf(s, sizeof s, "%.9g", v);
        return std::string(s);
    };
    try {
    std::string temps = "1 1 1";
    if (rl.contains("temperature")) {
        const Json& t = rl["temperature"];
        if (!t.is_array() || t.size() != 3 || !t[0].is_number() || !t[1].is_number() ||
            !t[2].is_number()) {
            RAD_ERR("%s/rl_agent_config.json: `temperature` is not three numbers (choice, score, "
                    "noul)", dir.c_str());
            return -1;
        }
        const double t0 = t[0].get<double>(), t1 = t[1].get<double>(), t2 = t[2].get<double>();
        if (!(t0 > 0.0 && std::isfinite(t0) && t1 > 0.0 && std::isfinite(t1) &&
              t2 > 0.0 && std::isfinite(t2))) {
            RAD_ERR("%s/rl_agent_config.json: `temperature` values must be positive and finite",
                    dir.c_str());
            return -1;
        }
        temps = num(t0) + " " + num(t1) + " " + num(t2);
    }
    meta.set("decision.laya.temperature", temps);
    if (rl.contains("temperature_by_options") && rl["temperature_by_options"].is_object())
        for (const auto& kv : rl["temperature_by_options"].items()) {
            if (!kv.value().is_number()) continue;
            const double tv = kv.value().get<double>();
            if (!(tv > 0.0 && std::isfinite(tv))) {
                RAD_ERR("%s/rl_agent_config.json: temperature_by_options.%s must be positive and finite",
                        dir.c_str(), kv.key().c_str());
                return -1;
            }
            meta.set("decision.laya.temperature_by_options." + kv.key(), num(tv));
        }

    /* The special tokens by name (tokenizer_config.json), their ids from tokenizer.json. */
    const std::string tdir = dir + "/tokenizer";
    if (tokjson->empty()) *tokjson = tdir + "/tokenizer.json";
    Json tc, tj;
    if (read_json(tdir + "/tokenizer_config.json", &tc) < 0 || read_json(*tokjson, &tj) < 0)
        return -1;
    for (const char* which : { "cls_token", "sep_token", "mask_token" }) {
        const Json* v = tc.contains(which) ? &tc[which] : nullptr;
        if (v && v->is_object() && v->contains("content")) v = &(*v)["content"];
        if (!v || !v->is_string()) {
            RAD_ERR("%s/tokenizer_config.json: no `%s`", tdir.c_str(), which);
            return -1;
        }
        const std::string tok = v->get<std::string>();
        long long id = -1;
        if (tj.contains("added_tokens") && tj["added_tokens"].is_array())
            for (const auto& a : tj["added_tokens"])
                if (a.is_object() && a.contains("content") && a["content"] == tok &&
                    a.contains("id") && a["id"].is_number_integer())
                    id = a["id"].get<long long>();
        if (id < 0 && tj.contains("model") && tj["model"].is_object() &&
            tj["model"].contains("vocab") && tj["model"]["vocab"].is_object() &&
            tj["model"]["vocab"].contains(tok) && tj["model"]["vocab"][tok].is_number_integer())
            id = tj["model"]["vocab"][tok].get<long long>();
        if (id < 0) {
            RAD_ERR("%s: the %s '%s' is not in the vocabulary", tokjson->c_str(), which,
                    tok.c_str());
            return -1;
        }
        const std::string base = std::string(which).substr(0, std::strlen(which) - 6);
        meta.set("decision.laya." + base, std::to_string(id));
        if (base == "mask") meta.set("decision.laya.mask_token", tok);
    }
    } catch (const std::exception& e) {
        RAD_ERR("%s: %s", dir.c_str(), e.what());
        return -1;
    }
    meta.set("decision.type", "laya");
    meta.finish();
    RAD_INFO("laya     %s: encoder %lld x %lld, head %s layers, max_len %s, head_max_len %s",
             dir.c_str(), (long long)meta.m.n_layers, (long long)meta.m.n_embd,
             meta.get("decision.laya.head_layers"), meta.get("decision.laya.max_len"),
             meta.get("decision.laya.head_max_len"));
    return 0;
}

/* hs-decide-1-flash (decision.type=hsdecide): decision.json beside the checkpoint states the one
 * input format the release was trained on; any other is refused here, not answered wrongly later. */
int hsdecide_metadata(const std::string& in, const std::string& config_dir, MetaOwn& meta) {
    if (meta.arch != "qwen35") {
        RAD_ERR("%s: decision.type=hsdecide is a Qwen3.5 checkpoint's (the container's architecture is '%s')",
                in.c_str(), meta.arch.c_str());
        return -1;
    }
    const std::string path = checkpoint_dir(in, config_dir) + "/decision.json";
    std::ifstream f(path);
    Json c;
    if (!f) {
        RAD_ERR("%s: decision.type=hsdecide reads the release's decision.json", path.c_str());
        return -1;
    }
    try { f >> c; } catch (const std::exception& e) {
        RAD_ERR("%s: %s", path.c_str(), e.what());
        return -1;
    }
    try {
        const Json t = c.is_object() && c.contains("typed") ? c["typed"] : Json();
        const bool ok = c.is_object() && c.value("prompt_version", 0) == 2 && t.is_object() &&
                        t.value("codes", std::string()) == "pairs" &&
                        t.value("question_labels", std::string()) == "positions" &&
                        t.contains("truncate") && t["truncate"] == false &&
                        t.contains("plain_text") && t["plain_text"] == true &&
                        t.contains("max_request_tokens") && t["max_request_tokens"].is_number_integer() &&
                        t["max_request_tokens"].get<int64_t>() > 0;
        if (!ok) {
            RAD_ERR("%s: not hs-decide-1-flash's input format (prompt_version 2; typed: codes pairs, "
                    "question_labels positions, truncate false, plain_text true, max_request_tokens)", path.c_str());
            return -1;
        }
        meta.set("decision.hsdecide.max_request_tokens", std::to_string(t["max_request_tokens"].get<int64_t>()));
    } catch (const std::exception& e) {
        RAD_ERR("%s: %s", path.c_str(), e.what());
        return -1;
    }
    RAD_INFO("hsdecide %s: max_request_tokens %s", path.c_str(), meta.get("decision.hsdecide.max_request_tokens"));
    return 0;
}


}  /* namespace rad */
