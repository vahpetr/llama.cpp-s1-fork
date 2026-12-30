/* lora/library.h -- a generator's adapter files under --lora-dir: which names a request may use.
 * Read by the engine, which opens them, and by the front, which lists them for a model that is
 * not open. */
#pragma once
#include <map>
#include <string>

#include "util/json.h"

namespace rad {
namespace lora {

/* A file stem under the directory, possibly in a subdirectory, never leaving it. */
bool valid_name(const std::string& name);
/* The canonical path of `name`.safetensors inside `dir`, or empty when there is none. */
std::string discovered_path(const std::string& dir, const std::string& name);
/* Every adapter in `dir` and its subdirectories: name to canonical path. */
std::map<std::string, std::string> discovered_adapters(const std::string& dir);
/* GET /v1/loras's `data` for adapters named to their files, each with its `rank` (the largest
 * among its modules) and, once a background thread has read the file, its `sha256`. An adapter
 * with a JSON object beside it as <stem>.metadata.json (ComfyUI-Lora-Manager's file) carries it
 * untouched as `metadata`; an absent, oversized or malformed one is left out. */
Json listing(const std::map<std::string, std::string>& adapters);

}  /* namespace lora */
}  /* namespace rad */
