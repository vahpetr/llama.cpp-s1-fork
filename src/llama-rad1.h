#pragma once

// [TAG_RAD1_LOADER] The loader owns the file. The probe preserves its
// position, including nonzero offsets accepted by gguf_init_from_file_ptr.
#include <cstdio>
#include <memory>

class rad1_reader;
struct llama_rad1_catalog;
using llama_rad1_file = std::unique_ptr<FILE, int (*)(FILE *)>;

bool llama_rad1_signature(FILE * file);
// [TAG_RAD1_VOCAB] Hand the probed file to the catalog, without reopening it.
std::shared_ptr<llama_rad1_catalog> llama_rad1_open_file(llama_rad1_file file);
const rad1_reader & llama_rad1_reader(const llama_rad1_catalog & catalog);
