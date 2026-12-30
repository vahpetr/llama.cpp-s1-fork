/* recipe.h -- which quantiser makes which weight, for rad-convert (spec §4.4).
 *
 * A recipe is ordered rules from a logical weight name to a quantiser and options; the first match
 * decides, and an unmatched weight keeps the checkpoint's encoding. Two spellings:
 *
 *   in a file          PATTERN  QUANTISER  key=value key=value ...      # a comment
 *   on the command     PATTERN=QUANTISER:key=value,key=value
 *
 * A pattern is a glob over the whole name: `*` matches any run (dots included), `?` one
 * character. `$NAME` or `${NAME}` in an option is expanded from the environment when the rule is
 * read, so the container records the actual values.
 *
 * A pattern can also be `rank:LO-HI`: the 1-based ranks of an ordering of the model's experts
 * (Recipe::set_ranks, from a radiance-expert-stats JSON), negatives counted from its end, or
 * `rank:*` for every ranked expert. Such a rule matches a routed expert's weights -- a name with
 * `_exps.<id>.` in it, `blk.7.ffn_gate_up_exps.123.weight` -- when that expert's rank falls in
 * the range, and matches nothing else. A third field, `rank:LO-HI:GLOB`, wants both the place
 * and a name the glob matches: what a projection qualifier is, since one expert's gate_up and
 * down weights share a rank but never their options. An array of these, any number of ranges
 * over any parts of the order, stores one model at several rates; the experts no rule covers
 * are decided by the rules below, as any weight is.
 */
#pragma once
#include "../rad_internal.h"
#include "rad_quant.h"

#include <string>
#include <utility>
#include <vector>

namespace rad {

class Registry;

struct RecipeRule {
    std::string pattern, quantizer;
    std::vector<std::pair<std::string, std::string>> options;   /* in the order written */
    std::string origin;                                         /* "file:12" or "--quant" */

    /* The options as one canonical string (`key=value`, comma-separated, sorted by key), as a
     * container entry records and --reuse compares them. */
    std::string options_text() const;
};

/* Does `name` match glob `pattern`? */
bool recipe_glob(const char* pattern, const char* name);

/* Which model expert's weight a logical name is, by the `_exps.<id>.` every MoE block gives
 * one; -1 for any other weight. The same read a `rank:` rule makes. */
long long recipe_rank_expert(const std::string& name);

/* Is `p` a `rank:` pattern at all — a pattern about an order, not about a weight name? */
bool is_rank_pattern(const std::string& p);

class Recipe {
public:
    /* Rules from a recipe file's text, appended. RAD_OK, or RAD_E_FORMAT with the line in `why`. */
    int add_text(const std::string& text, const std::string& origin, std::string* why);
    /* One rule in the command-line spelling, appended. */
    int add_flag(const std::string& spec, std::string* why);

    /* The rule that decides `name`, or null when none matches. A `rank:` pattern needs the
     * ordering below; without it no rank rule matches. */
    const RecipeRule* match(const std::string& name) const;

    /* The rank of each model expert: rank_of[e] is e's 1-based place in the order, 0 where the
     * order does not rank it. Ranges' negative bounds count from the order's end, so they are
     * read against the highest rank here. */
    void set_ranks(const std::vector<int32_t>& rank_of);

    /* The order, built from traffic: `traffic` entries are (layer, expert, share), and entries
     * at a layer >= n_trunk (when n_trunk > 0) belong to the draft head and are not the trunk's
     * traffic. The order spans max(n_expert, the widest entry): when any traffic exists EVERY
     * expert gets a rank, the coldest last, because an expert the order leaves out matches no
     * `rank:` rule and silently inherits the recipe's fallback — which is the HIGHER rate when
     * the ranges price down. Returns the number ranked; `best`, when given, is the busiest
     * expert, or -1 when the order is empty. */
    int64_t set_ranks_from_traffic(const std::vector<RadFileProfile>& traffic, int32_t n_trunk,
                                   size_t n_expert, int32_t* best = nullptr);

    const std::vector<RecipeRule>& rules() const { return rules_; }
    bool empty() const { return rules_.empty(); }
    /* Every rule in the file spelling, one per line, options expanded, as the container records. */
    std::string text() const;

private:
    std::vector<RecipeRule> rules_;
    std::vector<int32_t> rank_of_;   /* set_ranks; empty until one is given */
    int64_t max_rank_ = 0;
};

/* A rule with its quantiser resolved and its options typed by the quantiser's own option table,
 * so a misspelt key or a value of the wrong type is refused before declare. Integers are decimal
 * (the container records the text, and --reuse compares it, so `010` must mean what it reads as);
 * an empty value or one that is not finite is refused.
 *
 * The RadParam strings point into `keys` and `vals`, so a compiled rule is built in place and never
 * copied or moved. */
struct CompiledRule {
    const RecipeRule*        rule = nullptr;
    const RadQuantizerInfo*  q = nullptr;
    std::vector<std::string> keys, vals;
    std::vector<RadParam>    params;

    CompiledRule() = default;
    CompiledRule(const CompiledRule&) = delete;
    CompiledRule& operator=(const CompiledRule&) = delete;

    /* RAD_OK; RAD_E_NOTFOUND when no loaded quantiser has the rule's name (the message lists the
     * ones that are); RAD_E_INVAL for an option the quantiser does not take or a value its type
     * refuses. The reason, with the rule's origin, is in *why. */
    int build(const RecipeRule& r, const Registry& reg, std::string* why);
};

}  /* namespace rad */
