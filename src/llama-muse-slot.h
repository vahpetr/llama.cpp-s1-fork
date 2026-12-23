#pragma once

#include "llama.h"

#include <string>
#include <vector>

// Server-internal MSWA appendix for a validated single-slot text prefix.
// Restore is conditional on a successful standard target + draft state load.
constexpr size_t LLAMA_MUSE_SLOT_MAX = 192u << 20;
LLAMA_API bool llama_muse_slot_state(llama_context * tgt, llama_context * dft, uint32_t n,
        const std::string & binding, std::vector<uint8_t> & bytes, bool restore);
