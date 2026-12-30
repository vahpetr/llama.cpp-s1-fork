/* optplugin.cc -- test plugins that declare options (rad_abi.h, "plugin options"), for
 * tests/plugin_options_test.cpp. One source, several .so files, selected by -D:
 *
 *   OPT_KERNEL    a kernel plugin declaring one option of every type. Its kernel's init records the
 *                 `option.*` parameters it is handed, so a test reads what reached an instance.
 *   OPT_NOOPEN    the same options in a library whose rad_plugin_open refuses: a load refuses it,
 *                 a scan (which opens nothing) still lists it.
 *   OPT_ARCH      an architecture plugin declaring two options; rad_arch_probe records the
 *                 RadModelMeta::options it is handed.
 *   OPT_BAD       one defect per value of OPT_BAD, each refused at load: 1 a default that is not an
 *                 enum value, 2 a key with an upper case letter, 3 rad_plugin_option_count without
 *                 rad_plugin_option_at, 4 values on a non-enum.
 *
 * Nothing computes: every launch returns RAD_E_UNSUPPORTED, as in testplugin.cc. The extension is
 * .cc for the reason given there.
 */
#include "rad_abi.h"
#include "rad_abi_layout.h"
#include "rad_builder.h"
#include "rad_plugin.h"
#include "rad_runtime.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#define NELEM(a) (int)(sizeof(a) / sizeof((a)[0]))

namespace {

std::string param_text(const RadParam& p) {
    char b[64];
    switch (p.kind) {
        case RAD_P_INT: std::snprintf(b, sizeof b, "%lld", p.ival); return b;
        case RAD_P_F64: std::snprintf(b, sizeof b, "%g", p.dval); return b;
        case RAD_P_STR: return p.sval ? p.sval : "";
        default:        return "?";
    }
}

/* "key=value;key=value" over the params whose key starts with `prefix`, prefix removed. */
[[maybe_unused]] std::string seen_text(const RadParam* p, int n, const char* prefix) {
    std::string s;
    const size_t k = std::strlen(prefix);
    for (int i = 0; i < n; ++i) {
        if (!p[i].key || std::strncmp(p[i].key, prefix, k) != 0) continue;
        s += (s.empty() ? "" : ";") + std::string(p[i].key + k) + "=" + param_text(p[i]);
    }
    return s;
}

}  /* namespace */

#if defined(OPT_KERNEL) || defined(OPT_NOOPEN)
namespace {

struct Seen { char text[512]; };

int o_init(const RadParam* p, int n_p, int rank, int world_size, void** out) {
    (void)rank; (void)world_size;
    Seen* s = (Seen*)std::calloc(1, sizeof(Seen));
    if (!s) return RAD_E_NOMEM;
    std::snprintf(s->text, sizeof s->text, "%s", seen_text(p, n_p, RAD_OPTION_PARAM_PREFIX).c_str());
    *out = s;
    return RAD_OK;
}
void o_fini(void* inst) { std::free(inst); }
int64_t o_scratch(const RadArgs* a) {
    if (!a) return RAD_E_INVAL;
    for (int i = 0; i < a->n_p; ++i) {
        if (a->p[i].key && std::strcmp(a->p[i].key, RAD_OPTION_PARAM_PREFIX "block-rows") == 0 &&
            a->p[i].kind == RAD_P_INT)
            return a->p[i].ival * 16;
    }
    return 0;
}
int o_launch(const RadArgs* a, RadStream s) { (void)a; (void)s; return RAD_E_UNSUPPORTED; }

const char* const kVerifyValues[] = { "auto", "on", "off" };
const RadOptionSpec kOptions[] = {
    { "verify",     RAD_OPT_ENUM,   "auto",  kVerifyValues, NELEM(kVerifyValues),
      "int8 verify pass: auto picks by model" },
    { "enabled",    RAD_OPT_BOOL,   "true",  nullptr, 0, "run the optional pass" },
    { "block-rows", RAD_OPT_INT,    "64",    nullptr, 0, "rows a block holds" },
    { "scale",      RAD_OPT_FLOAT,  "0.5",   nullptr, 0, "a scale applied to the pass" },
    { "label",      RAD_OPT_STRING, "plain", nullptr, 0, "free text copied into the log" },
};

const RadOperandSpec kOpd[] = { { "x", RAD_OPD_IN, 0 } };
const RadParamSpec   kP[]   = { { "M", RAD_P_INT, RAD_REQUIRED } };
const RadOpSchema    kSchemas[] = {
    { "t_opt", kP, NELEM(kP), kOpd, NELEM(kOpd), "an op the option plugins implement" },
};
const RadKernelInfo kKernels[] = {
    { .name = "t_opt_row", .op = "t_opt", .family = "test", .computes = "nothing",
      .shape = "any", .dtypes = "any", .domain = RAD_DOMAIN_DEVICE, .priority = 1,
      .init = o_init, .fini = o_fini, .launch = o_launch, .scratch = o_scratch },
};
#if defined(OPT_NOOPEN)
const RadPluginInfo kInfo = { RAD_PLUGIN_KERNEL, "radtest_opts_noopen", "0.1",
                              "declares options and refuses to open", "host" };
#else
const RadPluginInfo kInfo = { RAD_PLUGIN_KERNEL, "radtest_opts", "0.1",
                              "declares an option of every type", "host" };
#endif

}  /* namespace */

extern "C" {
/* What init was handed, "key=value;..." for the `option.` parameters. */
const char* radtest_opts_seen(void* inst) { return inst ? ((Seen*)inst)->text : ""; }
int                  rad_kernel_schema_count(void) { return NELEM(kSchemas); }
const RadOpSchema*   rad_kernel_schema_at(int i) {
    return (i < 0 || i >= NELEM(kSchemas)) ? nullptr : &kSchemas[i];
}
int                  rad_kernel_count(void) { return NELEM(kKernels); }
const RadKernelInfo* rad_kernel_at(int i) {
    return (i < 0 || i >= NELEM(kKernels)) ? nullptr : &kKernels[i];
}
int                  rad_plugin_option_count(void) { return NELEM(kOptions); }
const RadOptionSpec* rad_plugin_option_at(int i) {
    return (i < 0 || i >= NELEM(kOptions)) ? nullptr : &kOptions[i];
}
#if defined(OPT_NOOPEN)
int rad_plugin_open(void) { return RAD_E_INVAL; }
#endif
}

#elif defined(OPT_ARCH)
namespace {

char g_seen[512];

const char* const kModeValues[] = { "fast", "exact" };
const RadOptionSpec kOptions[] = {
    { "mode",  RAD_OPT_ENUM, "fast", kModeValues, NELEM(kModeValues), "which path declare takes" },
    { "depth", RAD_OPT_INT,  "3",    nullptr, 0, "how deep" },
};
const RadPluginInfo kInfo = { RAD_PLUGIN_ARCH, "radtest_opts_arch", "0.1",
                              "an architecture that declares options", "host" };

}  /* namespace */

extern "C" {
/* What the last rad_arch_probe saw in RadModelMeta::options, "key=value;...". */
const char* radtest_opts_arch_seen(void) { return g_seen; }
const char* rad_arch_id(void) { return "radtest.opts"; }
int  rad_arch_declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    (void)b; (void)meta; (void)ctx;
    return RAD_E_UNSUPPORTED;
}
void rad_arch_step(RadCtx* c, const RadBatch* batch) { (void)c; (void)batch; }
int  rad_arch_probe(const RadModelMeta* meta, RadArchProbe* out) {
    (void)out;
    std::snprintf(g_seen, sizeof g_seen, "%s", seen_text(meta->options, meta->n_options, "").c_str());
    return RAD_OK;
}
int                  rad_plugin_option_count(void) { return NELEM(kOptions); }
const RadOptionSpec* rad_plugin_option_at(int i) {
    return (i < 0 || i >= NELEM(kOptions)) ? nullptr : &kOptions[i];
}
}

#elif defined(OPT_BAD)
namespace {

const char* const kTwo[] = { "a", "b" };
#if OPT_BAD == 1
const RadOptionSpec kOptions[] = { { "mode", RAD_OPT_ENUM, "c", kTwo, 2, "a default that is not a value" } };
#elif OPT_BAD == 2
const RadOptionSpec kOptions[] = { { "Bad_Key", RAD_OPT_INT, "1", nullptr, 0, "not a key" } };
#elif OPT_BAD == 3
const RadOptionSpec kOptions[] = { { "n", RAD_OPT_INT, "1", nullptr, 0, "only a count is exported" } };
#else
const RadOptionSpec kOptions[] = { { "n", RAD_OPT_INT, "1", kTwo, 2, "values on an int" } };
#endif
const RadOperandSpec kOpd[] = { { "x", RAD_OPD_IN, 0 } };
const RadParamSpec   kP[]   = { { "M", RAD_P_INT, RAD_REQUIRED } };
const RadOpSchema    kSchemas[] = { { "t_opt", kP, NELEM(kP), kOpd, NELEM(kOpd), "never registered" } };
int o_launch(const RadArgs* a, RadStream s) { (void)a; (void)s; return RAD_E_UNSUPPORTED; }
const RadKernelInfo kKernels[] = {
    { .name = "t_bad_row", .op = "t_opt", .family = "test", .computes = "nothing", .shape = "any",
      .dtypes = "any", .domain = RAD_DOMAIN_DEVICE, .priority = 1, .launch = o_launch },
};
const RadPluginInfo kInfo = { RAD_PLUGIN_KERNEL, "radtest_badopt", "0.1",
                              "declares options the loader refuses", "host" };

}  /* namespace */

extern "C" {
int                  rad_kernel_schema_count(void) { return NELEM(kSchemas); }
const RadOpSchema*   rad_kernel_schema_at(int i) {
    return (i < 0 || i >= NELEM(kSchemas)) ? nullptr : &kSchemas[i];
}
int                  rad_kernel_count(void) { return NELEM(kKernels); }
const RadKernelInfo* rad_kernel_at(int i) {
    return (i < 0 || i >= NELEM(kKernels)) ? nullptr : &kKernels[i];
}
int                  rad_plugin_option_count(void) { return NELEM(kOptions); }
#if OPT_BAD != 3
const RadOptionSpec* rad_plugin_option_at(int i) {
    return (i < 0 || i >= NELEM(kOptions)) ? nullptr : &kOptions[i];
}
#endif
}
#endif

extern "C" {
uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
const RadPluginInfo* rad_plugin_info(void) { return &kInfo; }
}
