// [TAG_RAD1_TEXT] DIAG 0618. Adapted from Radiance 9de96b5f, core/text/tokenizer_nfc.h.
// Copyright 2026 Deadcode and the radiance contributors, Apache-2.0.
// Private namespace and local includes. See README.md for sources and notices.
/* tokenizer_nfc.h -- NFC for the tokeniser's normaliser chain, applied only where it can change
 * something. The result is byte for byte unorm_utf8(text, false, true); tokenizer_nfc.cpp explains
 * why normalising only the stretches around non-boundary codepoints is equivalent. */
#pragma once
#include <string>

namespace rad1_text_impl {

/* Normalise `text` in place. Returns false when it was already NFC and is untouched. */
bool tok_nfc(std::string& text);

}  /* namespace rad1_text_impl */
