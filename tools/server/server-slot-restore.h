#pragma once

#include "server-task.h"

#include <cstdint>
#include <istream>

// [TAG_SLOT_RESTORE_IF_EMPTY] Only the guarded action uses this protocol.
// Old servers reject its distinct action name rather than ignoring a new field.
namespace server_slot_restore {

inline int expected(const json & body) {
    if (!body.is_object() || body.size() != 2 || !body.contains("filename") ||
            !body.at("filename").is_string() || !body.contains("expected_tokens")) {
        return 0;
    }
    const auto & value = body.at("expected_tokens");
    if (!value.is_number_integer()) { return 0; }
    const auto n = value.get<int64_t>();
    return n > 0 && n <= INT32_MAX ? int(n) : 0;
}

// The file header counts packed words. The slot counts tokens, including
// media placeholders. Check the logical count before any device allocation.
// The actual loaded tokens still have to pass deserialize(), size and validate().
inline bool matches_count(std::istream & input, size_t words, size_t expected, bool media) {
    llama_token first;
    if (!words || !expected || !input.read(reinterpret_cast<char *>(&first), sizeof(first))) {
        return false;
    }
    if (first != LLAMA_TOKEN_NULL) { return words == expected; } // legacy plain tokens
    const auto word = [&](uint32_t & v) { return bool(input.read(reinterpret_cast<char *>(&v), sizeof(v))); };
    uint32_t version, count;
    if (words < expected + 4 || !word(version) || !word(count) || version != SERVER_TOKENS_STATE_VERSION ||
            count != expected) { return false; }
    // A projection-capable model also saves plain text. Never let an inflated
    // outer count turn the following KV payload into a huge packed vector.
    uint32_t keys;
    if (!input.seekg(count * sizeof(llama_token), std::ios::cur) || !word(keys) ||
            keys > count || keys > words - expected - 4 || (keys && !media)) { return false; }
    for (uint32_t i = 0; i < keys; ++i) {
        uint32_t index;
        if (!word(index) || index >= count) { return false; }
    }
    size_t remaining = (words - expected - 4 - keys) * sizeof(llama_token);
    for (uint32_t i = 0; i < keys; ++i) {
        uint32_t bytes;
        if (remaining < sizeof(bytes) || !word(bytes) || !bytes || bytes > remaining - sizeof(bytes) ||
                !input.seekg(bytes, std::ios::cur)) { return false; }
        remaining -= sizeof(bytes) + bytes;
    }
    return remaining < sizeof(llama_token); // padding after the last media chunk
}

// This is a terminal result (not server_task_result_error). Otherwise the
// reader would enqueue a CANCEL on rejection and disturb an unrelated hint.
struct refusal final : server_task_result {
    json error;
    json to_json() override { return error; }
};

} // namespace server_slot_restore
