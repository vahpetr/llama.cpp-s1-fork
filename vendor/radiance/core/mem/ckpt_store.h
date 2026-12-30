/* ckpt_store.h -- linear-state and sliding-window checkpoint snapshot store.
 *
 * Backs fixed-size checkpoint slots in pinned host RAM via HostArena (zero background threads,
 * single-threaded on the engine thread).
 */
#pragma once
#include "mem/hostarena.h"
#include "rad_core.h"

#include <cstdint>

namespace rad {

class CheckpointStore {
public:
    CheckpointStore() = default;
    ~CheckpointStore();
    CheckpointStore(const CheckpointStore&)            = delete;
    CheckpointStore& operator=(const CheckpointStore&) = delete;

    int  open(int64_t slot_bytes, int64_t cap_bytes);
    void close();

    bool             enabled() const      { return arena_.enabled(); }
    HostArena*       mem_arena()          { return &arena_; }
    const HostArena* mem_arena() const    { return &arena_; }
    int64_t          slot_bytes() const   { return arena_.slot_bytes(); }
    int64_t          capacity() const     { return arena_.capacity(); }
    int64_t          cap_bytes() const    { return arena_.cap_bytes(); }
    int64_t          pinned_bytes() const { return arena_.cap_bytes(); }

    int64_t used_slots() const { return arena_.used_slots(); }
    int64_t free_slots() const { return arena_.free_slots(); }
    bool    full() const       { return used_slots() >= capacity(); }

    int32_t alloc()                   { return arena_.alloc(); }
    void    free(int32_t slot)        { arena_.free(slot); }
    bool    in_use(int32_t slot) const { return arena_.in_use(slot); }
    bool    is_pinned(int32_t slot) const { return arena_.is_pinned(slot); }
    void*   at(int32_t slot) const    { return arena_.at(slot); }

private:
    HostArena arena_;
};

}  /* namespace rad */
