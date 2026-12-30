/* gpu_family.h -- the GPU family a gfx target name belongs to.
 *
 * One engine's ranks may span chips of one family (a 9070 beside a 9060: gfx1201 + gfx1200),
 * because each rank runs the code objects built for its own card and the instruction set is the
 * same. Chips of different families share no kernels at all, so they may not share an engine.
 *
 * The families are the ones the core's generic targets name (core/CMakeLists.txt builds gfx9-,
 * gfx9-4-, gfx10-1-, gfx10-3-, gfx11- and gfx12-generic). "" for a name that is not a gfx target
 * or whose family is unknown; the caller then falls back to exact names.
 */
#pragma once
#include <string>

inline std::string gfx_family(const std::string& arch) {
    std::string a = arch;
    /* d_props strips feature suffixes; a generic name is not a card's, but comparing one to a
     * chip would otherwise find them unrelated. */
    if (size_t c = a.find(':'); c != std::string::npos) a.resize(c);
    static const struct { const char* p, * fam; } kFam[] = {
        { "gfx120",        "gfx120x" },  /* RDNA4 discrete: gfx1200, gfx1201 */
        { "gfx12-generic", "gfx120x" },
        { "gfx115",        "gfx115x" },  /* RDNA3.5 APUs: gfx1150, gfx1151, gfx1152 */
        { "gfx110",        "gfx110x" },  /* RDNA3 discrete: gfx1100, gfx1101, gfx1102, gfx1103 */
        { "gfx11-generic", "gfx110x" },
        { "gfx103",        "gfx103x" },  /* RDNA2: gfx1030..gfx1036 */
        { "gfx10-3-generic", "gfx103x" },
        { "gfx101",        "gfx101x" },  /* RDNA1: gfx1010..gfx1012 */
        { "gfx10-1-generic", "gfx101x" },
        { "gfx94",         "gfx94x"  },  /* CDNA3: gfx940, gfx941, gfx942 */
        { "gfx9-4-generic",  "gfx94x" },
    };
    for (const auto& f : kFam)
        if (a.rfind(f.p, 0) == 0) return f.fam;
    return {};
}

/* The key two cards are compared by: the family when both carry one, else the exact name. */
inline std::string gfx_family_key(const std::string& arch) {
    const std::string f = gfx_family(arch);
    return f.empty() ? arch : f;
}
