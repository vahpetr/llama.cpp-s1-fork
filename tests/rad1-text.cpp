// [TAG_RAD1_TEXT] DIAG 0618. Share the immutable BPE tables across responses.
#include "rad1-text.h"
#include "rad1-catalog.h"
#include "rad1-text/tokenizer.h"

#include <stdexcept>

namespace {

// The classifier uses the vocabulary size, including added tokens. Flash-Next
// has 248320 output rows, but only the first 248077 are valid token IDs.
const rad1_vocab & checked_vocab(const rad1_reader & reader) {
    const auto & v = reader.vocab();
    const auto & t = reader.tokens();
    const size_t pairs = reader.merges().size();
    const bool flash = t.size() == 248077 && pairs == 247587 && v.eos == 248046 && v.pad == 248044 &&
                       !v.add_bos && t[v.eos] == "<|im_end|>" && t[v.pad] == "<|endoftext|>";
    const bool nano = t.size() == 262144 && pairs == 532391 && v.bos == 1 && v.eos == 2 &&
                      v.unk == 0 && v.pad == 11 && v.add_bos && t[1] == "<s>" && t[2] == "</s>";
    if (!flash && !nano) {
        throw std::invalid_argument("unsupported RAD1 text vocabulary");
    }
    return v;
}

} // namespace

rad1_text::rad1_text(const rad1_reader & reader) :
    rad1_text(checked_vocab(reader), reader.tokens(), reader.merges()) {}

rad1_text::rad1_text(const rad1_vocab & vocab, const std::vector<std::string> & tokens,
                     const std::vector<std::pair<uint32_t, uint32_t>> & merges) :
    data(std::make_shared<rad1_text_impl::tokenizer>(vocab, tokens, merges)) {}

std::vector<int32_t> rad1_text::encode(std::string_view text) const {
    return data->encode(text);
}

bool rad1_text::is_eog(int32_t id) const {
    return data->is_eog(id);
}

std::string rad1_text::decode(const std::vector<int32_t> & ids) const {
    auto output = decoder();
    std::string text;
    for (const int32_t id : ids) {
        text += output.push(id);
    }
    return text + output.flush();
}

std::string rad1_text::stream::push(int32_t id) {
    const bool stop = data->is_eog(id);
    if (ended) {
        return {};
    }
    if (stop) {
        ended = true;
        return flush();
    }
    pending += data->piece(id);
    return rad1_text_impl::emit_utf8(pending, false);
}

std::string rad1_text::stream::flush() {
    return rad1_text_impl::emit_utf8(pending, true);
}
