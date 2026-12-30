/* ckpt_store.cpp -- see ckpt_store.h. */
#include "mem/ckpt_store.h"

namespace rad {

CheckpointStore::~CheckpointStore() { close(); }

int CheckpointStore::open(int64_t slot_bytes, int64_t cap_bytes) {
    close();
    return arena_.open(slot_bytes, cap_bytes);
}

void CheckpointStore::close() {
    arena_.close();
}

}  /* namespace rad */
