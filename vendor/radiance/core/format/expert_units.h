/* rad: expert_units.h -- what rad-convert knows of a mixture-of-experts layer's hidden units.
 *
 * An expert `<prefix>.ffn_gate_up_exps.<e>.weight` [units, in] feeds
 * `<prefix>.ffn_down_exps.<e>.weight` [out, units]. A unit whose column of the second matrix is
 * all zero adds nothing to the output, so the pair may be stored without it: --expert-widths names
 * the width each expert is stored at, and the units kept are its live ones, in order, with zero
 * units (a zero row of the first matrix, a zero column of the second) spread evenly among them up
 * to that width. At its full width an expert keeps every unit in its place.
 *
 * --calib-rows reads the row samples the engine's tap wrote (arch/common/rad_calib_rows.h) of each
 * expert's own input, and makes the second matrix's input from them.
 */
#ifndef RAD_FORMAT_EXPERT_UNITS_H
#define RAD_FORMAT_EXPERT_UNITS_H

#include "format/checkpoint.h"

#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace rad {

/* Splits `<prefix>.ffn_gate_up_exps.<e>.weight` (`dim` 0: its rows are the units) or
 * `<prefix>.ffn_down_exps.<e>.weight` (`dim` 1). False for any other name. */
bool expert_weight_name(const std::string& name, std::string* prefix, int64_t* e, int* dim);
std::string expert_weight(const std::string& prefix, int64_t e, int dim);

/* --expert-widths FILE: lines `<prefix> <expert> <width>`; `#` starts a comment. */
struct ExpertWidths {
    std::map<std::pair<std::string, int64_t>, int64_t> width;
    int load(const std::string& path, std::string* why);
    /* The width stated for a weight, and which of its dimensions it is; 0 when none is. */
    int64_t of(const std::string& name, int* dim) const;
};

/* CkptWeight::keep for an expert stored at `width` units: the live columns of `down` (whole, not
 * narrowed) in order, with -1 for each zero unit between them. `*live` is their count. RAD_E_SHAPE when more
 * are live than `width` holds. */
int expert_live_units(const CkptWeight& down, int64_t width, std::vector<int32_t>* keep,
                      int64_t* live, std::string* why);

/* Whether `keep` moves a unit from its place or drops one, so that a second moment recorded in the
 * checkpoint's order no longer describes the stored matrix. */
bool expert_units_moved(const std::vector<int32_t>& keep, int64_t full);

/* --calib-rows DIR: the `rows.r<rank>.<stem>.bin` files in it, by stem. */
struct CalibRowFiles {
    std::map<std::string, std::vector<std::string>> files;
    int open(const std::string& dir, std::string* why);
    /* `stem`'s rows as f32 [*n, K], every rank's in turn; *n 0 when there is no file. RAD_E_FORMAT
     * for a file of another K, or of rows taken in a rotated domain. */
    int read(const std::string& stem, int64_t K, std::vector<float>* x, int64_t* n,
             std::string* why) const;
    /* An expert's own rows (`<layer>.<e>`), and when they are fewer than `least`, rows of its
     * layer's input (`<layer>`, every token's) spread over that file to make up the number: a unit
     * that a handful of rows never woke would otherwise be fitted as if it never could be.
     * `*own` is how many are the expert's. */
    int read_expert(const std::string& stem, int64_t K, int64_t least,
                    std::vector<float>* x, int64_t* n, int64_t* own, std::string* why) const;
    /* Name, size and time of every file: what a resumed convert must find unchanged. */
    std::string fingerprint() const;
};

/* The input of an ungated expert's second matrix: max(c tanh(x W^T / c), 0)^2 over `n` rows
 * x [n, up.cols], as f32 [n, up.rows]. */
int expert_down_rows(const CkptWeight& up, const float* x, int64_t n, double c,
                     std::vector<float>* h, std::string* why);

}  /* namespace rad */

#endif
