#pragma once

// [TAG_RAD1_LOADER] The loader owns the file. The probe preserves its
// position, including nonzero offsets accepted by gguf_init_from_file_ptr.
#include <cstdio>

bool llama_rad1_signature(FILE * file);
void llama_rad1_validate(FILE * file);
