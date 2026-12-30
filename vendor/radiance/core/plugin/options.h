/* options.h -- plugin options: what a plugin declares (rad_abi.h, RadOptionSpec), what
 * radiance.yaml sets (`plugin-options:`), and the resolved values an engine hands the plugin.
 * docs/GUIDE.md "Plugin options"; spec.md §2.
 *
 * The three steps are separate so each runs where its inputs exist:
 *   parse    the YAML reader keeps every setting as text with where it came from, knowing no plugin
 *            (fleet/config.cpp);
 *   resolve  once the plugins' declarations are known (loaded, or scanned for `--check`), each
 *            setting is checked against its declaration and merged: the model's value, else the
 *            server-wide one, else the plugin's default;
 *   deliver  the engine gives each plugin its resolved values (RadModelMeta::options for an
 *            architecture plugin, `option.<key>` parameters in a kernel's init).
 *
 * Nothing here loads a plugin; plugin/registry.h does that.
 */
#pragma once
#include "rad_internal.h"

#include <map>
#include <memory>
#include <string>
#include <vector>

namespace rad {

/* One declared option, copied out of the plugin's tables (the .so may be unloaded after a scan). */
struct OptionSpec {
    std::string              key;
    int                      type = RAD_OPT_STRING;   /* RAD_OPT_* */
    std::string              deflt;
    std::vector<std::string> values;                  /* RAD_OPT_ENUM */
    std::string              help;
};

/* "bool", "int", "float", "enum" or "string". */
const char* option_type_name(int type);
/* The allowed values as a reader wants them: "true | false", "a whole number", "auto | on | off". */
std::string option_domain(const OptionSpec& s);

/* A value of one option, typed by the declaration: bool and int in `i`, float in `f`, enum and
 * string in `s`. */
struct OptionValue {
    long long   i = 0;
    double      f = 0;
    std::string s;
};

/* Why a plugin's declarations are unusable (a key that is not lower case letters, digits and '-',
 * a key twice, an unknown type, an enum with no values or values on another type, a default that
 * is not a value of its own option), or "". The loader refuses such a plugin by name. */
std::string check_option_specs(const std::vector<OptionSpec>& specs);

/* `text` read as a value of `spec`, as the YAML reader reads scalars (bool: true / false).
 * False with *why set to the reason, which names the allowed values. */
bool parse_option_value(const OptionSpec& spec, const std::string& text, OptionValue* out,
                        std::string* why);

/* ------------------------------------------------------------------ settings (from the file) */

/* One option as the file wrote it. */
struct PluginOptionSetting {
    std::string value;
    std::string where;       /* "radiance.yaml:12" */
    std::string path;        /* "models.qwen.plugin-options.exl3i.int8-verify" */
    bool        per_model = false;
};
/* plugin name -> option key -> setting; the server-wide level with the model's laid over it. */
using PluginOptionSettings = std::map<std::string, std::map<std::string, PluginOptionSetting>>;

/* Whether two sets give the same values (where they came from is not compared, so moving a line
 * does not reconfigure a model). */
bool same_option_values(const PluginOptionSettings& a, const PluginOptionSettings& b);

/* ------------------------------------------------------------------ resolution */

/* One plugin's declared options. */
struct PluginOptionSchema {
    std::string             plugin;
    std::vector<OptionSpec> options;
};

struct ResolvedOption {
    OptionSpec  spec;
    OptionValue value;
    std::string text;        /* the value as written ("auto", "8", "true") */
    /* "default", or where the setting came from: "radiance.yaml:12 (models.qwen.plugin-options...)". */
    std::string source;
    bool        per_model = false;
    bool        set = false; /* false: the plugin's default */
};

/* Every declared option of every plugin that declares any, resolved. Immutable once built and
 * shared by an engine's registry and its meta. */
class ResolvedPluginOptions {
public:
    /* The options of `plugin` in declaration order; null when it declares none. */
    const std::vector<ResolvedOption>* of(const std::string& plugin) const;
    /* The same as RadParams with plain keys, for RadModelMeta::options; null when `plugin`
     * declares none. Valid while this object lives. */
    const Geometry* params(const std::string& plugin) const;
    /* Add `plugin`'s options to a kernel instance's init parameters as RAD_OPTION_PARAM_PREFIX +
     * key. */
    void add_to(const std::string& plugin, Geometry* g) const;
    const std::map<std::string, std::vector<ResolvedOption>>& all() const { return by_plugin_; }

private:
    friend int resolve_plugin_options(const std::vector<PluginOptionSchema>&,
                                      const PluginOptionSettings&, ResolvedPluginOptions*);
    std::map<std::string, std::vector<ResolvedOption>> by_plugin_;
    std::map<std::string, Geometry>                    plain_;
};

/* Check `settings` against `declared` and resolve every declared option (model, else server-wide,
 * else default). RAD_OK, or RAD_E_INVAL after one RAD_ERR line for the first setting that is
 * wrong: it names the setting's file and line, its YAML path and, for an unknown plugin or key,
 * the closest known one and what exists. `*out` is left as it was on failure. */
int resolve_plugin_options(const std::vector<PluginOptionSchema>& declared,
                           const PluginOptionSettings& settings, ResolvedPluginOptions* out);

/* One line per plugin that declares options, `plugin: key=value (source), ...`, for the startup
 * log and `--check`. Empty when none does. */
std::vector<std::string> describe_plugin_options(const ResolvedPluginOptions& r);

}  /* namespace rad */
