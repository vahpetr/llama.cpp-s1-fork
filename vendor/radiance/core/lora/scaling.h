/* scaling.h -- the scale a PEFT adapter runs at, from its adapter_config.json: `r`, `lora_alpha`,
 * `use_rslora` and the `rank_pattern` / `alpha_pattern` overrides. load_adapter() (lora.h) packs a
 * served adapter by these rules and rad-convert's --lora (Checkpoint::add_lora) merges by them, so
 * both run one adapter at one scale. */
#pragma once

#include <cstdint>
#include <regex>
#include <string>
#include <vector>

namespace rad {
class Json;
namespace lora {

struct AdapterScaling {
    /* A key matches as PEFT's get_pattern_key does: the end of the name on a dot boundary, the
     * first matching key in the file's order winning. */
    struct Pattern {
        std::string key;
        double      v = 0.0;
        std::regex  re;
    };
    int64_t r = 0;
    double  alpha = 0.0;
    bool    rslora = false;
    std::vector<Pattern> rank_pattern, alpha_pattern;   /* config order */

    /* `name` is what PEFT matches a pattern against: the module path without base_model.model.,
     * and for a `target_parameters` entry the parameter's full name. */
    int64_t rank_of(const std::string& name) const;
    double  alpha_of(const std::string& name) const;
    /* alpha / rank, or alpha / sqrt(rank) with rsLoRA. */
    double  scale(double alpha, int64_t rank) const;
};

/* Reads the rules from a parsed adapter_config.json, which must be an object. A missing or
 * non-positive `r`, a missing `lora_alpha`, or a pattern that is not a number (rank_pattern: a
 * positive integer) or not a regex this engine reads is refused, naming `where` in `err`. */
int read_adapter_scaling(const Json& cfg, const std::string& where, AdapterScaling* out,
                         std::string* err);

}  /* namespace lora */
}  /* namespace rad */
