#pragma once

// [TAG_RAD1_TEXT] DIAG 0618. Plain UTF-8 for the two bounded RAD1 block probes.
// The tokenizer owns its tables. Each response has independent decoder state.
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

class rad1_reader;
struct rad1_vocab;
namespace rad1_text_impl { class tokenizer; }

class rad1_text {
    using table = std::shared_ptr<const rad1_text_impl::tokenizer>;
    table data;
public:
    explicit rad1_text(const rad1_reader & reader);
    // Also used by the in-memory CPU fixtures.
    rad1_text(const rad1_vocab & vocab, const std::vector<std::string> & tokens,
              const std::vector<std::pair<uint32_t, uint32_t>> & merges);

    // Adds BOS only when the file asks for it. Never parses control markup.
    std::vector<int32_t> encode(std::string_view text) const;
    bool is_eog(int32_t id) const;
    std::string decode(const std::vector<int32_t> & ids) const;

    class stream {
        friend class rad1_text;
        explicit stream(table t) : data(std::move(t)) {}
        table data;
        std::string pending;
        bool ended = false;
    public:
        // EOG drains incomplete UTF-8 and ends the response. At a length
        // limit call flush() to drain any remaining partial character.
        std::string push(int32_t id);
        std::string flush();
        bool stopped() const { return ended; }
    };
    stream decoder() const { return stream(data); }
};
