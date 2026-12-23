#pragma once

#include "server-task.h"

#include <vector>

// [TAG_Q38_CKPT_RECYCLE] Local to one create_checkpoint. Only the target allocation
// may survive eviction, never a checkpoint key, sequence, flag or speculative carry.
struct server_ckpt_buffer {
    std::vector<uint8_t> bytes;

    // The caller has finished deep_spill (synchronous store or no-op) and is about to erase c.
    void take_discarded(common_prompt_checkpoint & c) {
        if (bytes.empty() && c.id_task != SERVER_SLOT_FILE_CKPT_ID_TASK && !c.foreign_unverified &&
            c.flags_tgt == LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY && c.flags_dft == 0 && c.data_dft.empty() &&
            c.data_tgt.size() == c.data_tgt.capacity() && c.data_tgt.size() <= (128u << 20)) {
            bytes.swap(c.data_tgt);
        }
    }

    bool prepare(size_t n) {
        if (n && bytes.size() == n) {
            return true;
        }
        std::vector<uint8_t>().swap(bytes); // free any mismatched allocation before allocating a new one
        bytes.resize(n);
        return false;
    }

    template<class Store, class GetCarry>
    bool capture(common_prompt_checkpoint & out, Store store, GetCarry get_carry) {
        // llama_io_write_host advances by exactly the number of bytes it writes, with no
        // padding. Its deferred tensor reads finish before get_data_ext returns.
        if (bytes.empty() || store(bytes.data(), bytes.size()) != bytes.size()) {
            return false;
        }
        std::vector<uint8_t> carry;
        if (!get_carry(carry) || carry.empty()) {
            return false;
        }
        out.data_tgt.swap(bytes);
        out.data_spec.swap(carry);
        out.flags_tgt = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
        return true;
    }
};
