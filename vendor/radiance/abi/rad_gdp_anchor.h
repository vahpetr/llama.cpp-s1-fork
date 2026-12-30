/* rad_gdp_anchor.h -- the size of a gated DeltaProduct factor slot under the `anchor` state form.
 *
 * A speculating sequence keeps one committed state (the anchor) and, in a second slot of the same
 * shape, one replay record per verified row. Inside one head's [head_v, head_k] block a record is
 *
 *     [g | per householder step: the normalised k (head_k), v (head_v), beta]
 *
 * The next step replays the first `num_accepted` records onto the anchor, so a sequence must not
 * verify more rows than the block holds records (Scheduler::init, core/sched/scheduler.cpp). */
#ifndef RAD_GDP_ANCHOR_H
#define RAD_GDP_ANCHOR_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Records a head's block holds: 14 at head_k 128, head_v 64 and 3 householder steps. */
static inline int64_t rad_gdp_anchor_tmax(int64_t head_k, int64_t head_v, int64_t householder) {
    return head_v * head_k / (1 + householder * (head_k + head_v + 1));
}

#ifdef __cplusplus
}
#endif
#endif  /* RAD_GDP_ANCHOR_H */
