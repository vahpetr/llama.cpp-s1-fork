/* speech_align.cpp -- POST /v1/audio/align: where each word of a known transcript is spoken.
 *
 * Request: multipart/form-data, as the transcription route's: `file` (the recording, required),
 * `text` (its transcript, required), `language` (optional: a code or a name the model knows) and
 * `model`. The recording is one encoder pass, so at most the model's longest clip (five minutes
 * for Qwen3-ForcedAligner); a longer one is refused rather than cut, since a cut would have to
 * split the transcript too.
 *
 * Response: { "text", "language", "duration", "words": [{ "word", "start", "end" }], "usage" },
 * times in seconds; `words` is the shape of OpenAI's verbose_json word timestamps.
 *
 * One engine request: the clip and the words with their markers (speech_align.h), run whole as an
 * embedding request (the aligner declares a pooled output), its words the markers' positions
 * (abi/rad_align.h). Its pooled row is a (class, logit) pair a marker, the class's int32 in the
 * first float's bits; a class is `align_unit_ms` milliseconds.
 *
 * Japanese and Korean are refused by name: the reference splits their words with nagisa and
 * soynlp, which this server does not carry, and a word list that is not the reference's is not
 * its alignment. Without `language` the default splitter runs, as the reference's does.
 */
#include "server/speech_align.h"

#include "server.h"
#include "server_priv.h"
#include "trace_context.h"

#include "mm/processor.h"
#include "rad_align.h"
#include "rad_internal.h"
#include "text/tokenizer.h"
#include "text/utf8_unicode.h"

#include "util/json.h"

#include <cmath>
#include <cstring>

namespace rad {
namespace server {

namespace {

/* The reference's _is_cjk_char: the CJK ideograph blocks. */
bool is_cjk(uint32_t c) {
    return (c >= 0x4E00 && c <= 0x9FFF) || (c >= 0x3400 && c <= 0x4DBF) ||
           (c >= 0x20000 && c <= 0x2A6DF) || (c >= 0x2A700 && c <= 0x2B73F) ||
           (c >= 0x2B740 && c <= 0x2B81F) || (c >= 0x2B820 && c <= 0x2CEAF) ||
           (c >= 0xF900 && c <= 0xFAFF) || (c >= 0x2F800 && c <= 0x2FA1F);
}

/* The longest recording read, before the pass's own limit is applied. */
constexpr int64_t kMaxSeconds = 3600;

}  /* namespace */

std::vector<std::string> align_words(std::string_view text) {
    std::vector<std::string> out;
    std::string word;
    auto flush = [&]() {
        if (!word.empty()) out.push_back(std::move(word));
        word.clear();
    };
    for (const Utf8Cp& c : utf8_codepoints(text)) {
        if (is_cjk(c.cp)) {
            flush();
            out.push_back(c.text);
        } else if (c.space) {
            flush();
        } else if (c.cp == '\'' || c.letter_or_number) {
            word += c.text;
        }
    }
    flush();
    return out;
}

std::vector<int64_t> align_fix_times(const std::vector<int64_t>& raw_ms) {
    const size_t n = raw_ms.size();
    if (n == 0) return {};
    const std::vector<double> data(raw_ms.begin(), raw_ms.end());
    /* The longest non-decreasing subsequence, the reference's O(n^2) one with its tie-breaks:
     * the earliest predecessor that lengthens, and the earliest end among the longest. */
    std::vector<int64_t> dp(n, 1), parent(n, -1);
    for (size_t cur = 1; cur < n; ++cur)
        for (size_t prev = 0; prev < cur; ++prev)
            if (data[prev] <= data[cur] && dp[prev] + 1 > dp[cur]) {
                dp[cur] = dp[prev] + 1;
                parent[cur] = (int64_t)prev;
            }
    size_t best = 0;
    for (size_t i = 1; i < n; ++i)
        if (dp[i] > dp[best]) best = i;
    std::vector<bool> normal(n, false);
    for (int64_t i = (int64_t)best; i != -1; i = parent[(size_t)i]) normal[(size_t)i] = true;

    std::vector<double> result = data;
    /* The nearest standing value on either side of [start, end), if there is one. */
    auto left_of = [&](size_t start, double* v) {
        for (size_t s = start; s-- > 0;)
            if (normal[s]) { *v = result[s]; return true; }
        return false;
    };
    auto right_of = [&](size_t end, double* v) {
        for (size_t s = end; s < n; ++s)
            if (normal[s]) { *v = result[s]; return true; }
        return false;
    };
    size_t start = 0;
    while (start < n) {
        if (normal[start]) { ++start; continue; }
        size_t end = start;
        while (end < n && !normal[end]) ++end;
        const size_t count = end - start;
        double lv = 0.0, rv = 0.0;
        const bool hl = left_of(start, &lv), hr = right_of(end, &rv);
        if (count <= 2) {
            for (size_t p = start; p < end; ++p) {
                if (!hl) result[p] = rv;
                else if (!hr) result[p] = lv;
                else result[p] = (p - (start - 1)) <= (end - p) ? lv : rv;
            }
        } else if (hl && hr) {
            const double step = (rv - lv) / (double)(count + 1);
            for (size_t p = start; p < end; ++p) result[p] = lv + step * (double)(p - start + 1);
        } else if (hl || hr) {
            for (size_t p = start; p < end; ++p) result[p] = hl ? lv : rv;
        }
        start = end;
    }
    std::vector<int64_t> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = (int64_t)result[i];   /* Python's int(): toward 0 */
    return out;
}

int align_prompt(const SpeechFormat& f, ITokenizer& tok, const std::shared_ptr<mm::Item>& item,
                 const std::vector<std::string>& words, PromptInput* out,
                 std::vector<int32_t>* markers) {
    *out = PromptInput{};
    markers->clear();
    if (!item) return RAD_E_INVAL;
    auto pm = std::make_shared<mm::PromptMedia>();
    const std::string& t = f.align_prompt;
    auto add = [&](const std::string& text, bool special) {
        if (text.empty()) return;
        const std::vector<int32_t> ids = tok.encode(text, /*add_special=*/false, special);
        out->tokens.insert(out->tokens.end(), ids.begin(), ids.end());
        out->text += text;
    };
    size_t pos = 0;
    int audio_slots = 0, words_slots = 0;
    while (pos < t.size()) {
        size_t at = t.find('{', pos);
        if (at == std::string::npos) at = t.size();
        add(t.substr(pos, at - pos), true);
        if (at == t.size()) break;
        if (!t.compare(at, 7, "{audio}")) {
            if (++audio_slots > 1) return RAD_E_INVAL;
            mm::Placed pl;
            pl.item = item;
            pl.tok = (int32_t)out->tokens.size();
            out->tokens.insert(out->tokens.end(), item->expand.begin(), item->expand.end());
            out->text += RAD_MEDIA_MARKER;
            pm->items.push_back(std::move(pl));
            pos = at + 7;
        } else if (!t.compare(at, 7, "{words}")) {
            if (++words_slots > 1) return RAD_E_INVAL;
            /* A word is tokenised alone, as the reference's are: its template joins them with
             * the markers, special tokens, which the tokenizer splits at before anything else. */
            for (const std::string& w : words) {
                add(w, false);
                for (int i = 0; i < 2; ++i) {
                    markers->push_back((int32_t)out->tokens.size());
                    out->tokens.push_back(f.align_marker);
                }
            }
            pos = at + 7;
        } else {
            add("{", true);
            pos = at + 1;
        }
    }
    if (audio_slots != 1 || words_slots != 1 || markers->size() != 2 * words.size())
        return RAD_E_INVAL;
    pm->layout();
    out->media = std::move(pm);
    return RAD_OK;
}

HttpResponse Server::handle_align(const HttpRequest& req) {
    if (!deps_.sched || !deps_.tok)
        return error_response(err_not_implemented("the server has no engine attached"), req.peer);
    if (!deps_.speech || !deps_.speech->aligns() || !deps_.embed || !deps_.mm ||
        !deps_.mm->accepts(MediaKind::Audio) || deps_.mm->audio_rate() <= 0)
        return error_response(err_not_implemented(
                                  "this model does not align: its architecture plugin states no "
                                  "alignment prompt (RadAudioFormat::align_prompt), or it was "
                                  "started without its audio encoder"),
                              req.peer);
    const SpeechFormat& f = *deps_.speech;
    if (deps_.embed->dim() < RAD_ALIGN_POOLED || opt_.plugin_words < RAD_ALIGN_MAX_WORDS)
        return error_response(err_internal("the aligner's pooled output or words are narrower "
                                           "than abi/rad_align.h lays out"), req.peer);

    /* ---- the form */
    if (req.form.empty())
        return error_response(err_bad("file", "expected multipart/form-data with a `file` part "
                                              "and a `text` part"), req.peer);
    auto field = [&](const char* k) {
        const FormPart* p = req.part(k);
        return p ? std::string(rad::trim_ws(p->data)) : std::string();
    };
    const FormPart* file = req.part("file");
    if (!file || file->data.empty())
        return error_response(err_bad("file", "the audio file is missing or empty"), req.peer);
    const std::string text = field("text");
    if (text.empty())
        return error_response(err_bad("text", "the transcript to align is required"), req.peer);
    if (utf8_valid_prefix(text) != text.size())
        return error_response(err_bad("text", "expected valid UTF-8 text"), req.peer);
    std::string lang;
    if (const std::string raw_lang = field("language"); !raw_lang.empty()) {
        if (utf8_valid_prefix(raw_lang) != raw_lang.size())
            return error_response(err_bad("language", "expected valid UTF-8 text"), req.peer);
        lang = f.language_name(raw_lang);
        if (lang.empty()) {
            std::string known;
            for (const auto& l : f.languages) known += (known.empty() ? "" : ", ") + l.first;
            return error_response(err_bad("language", "this model aligns no language '" +
                                                          raw_lang + "'; it knows " +
                                                          known),
                                  req.peer);
        }
        if (lang == "Japanese" || lang == "Korean")
            return error_response(err_unsupported("language",
                                                  lang + " words are split by a morphological "
                                                  "analyser this server does not carry"),
                                  req.peer);
    }
    const std::vector<std::string> words = align_words(text);
    if (words.empty())
        return error_response(err_bad("text", "the transcript has no words (letters or numbers) "
                                              "to align"), req.peer);
    if ((int64_t)words.size() * 2 > RAD_ALIGN_MAX_MARKERS)
        return error_response(err_bad("text", "the transcript is " +
                                              std::to_string(words.size()) + " words; at most " +
                                              std::to_string(RAD_ALIGN_MAX_MARKERS / 2) +
                                              " are aligned at once"), req.peer);

    /* ---- the recording, one encoder pass */
    const int32_t rate = deps_.mm->audio_rate();
    const int64_t max_n = deps_.mm->audio_max_samples();
    std::vector<float> samples;
    {
        std::string why;
        const std::vector<uint8_t> bytes(file->data.begin(), file->data.end());
        if (deps_.mm->decode_audio(bytes, kMaxSeconds * rate, &samples, &why) < 0)
            return error_response(err_bad("file", "the audio could not be used: " + why),
                                  req.peer);
    }
    if (samples.empty())
        return error_response(err_bad("file", "the recording holds no audio"), req.peer);
    if (max_n > 0 && (int64_t)samples.size() > max_n)
        return error_response(err_bad("file", "the recording is " +
                                              std::to_string(samples.size() / rate) + " s; this "
                                              "model aligns at most " +
                                              std::to_string(max_n / rate) + " s at once"),
                              req.peer);
    std::shared_ptr<mm::Item> item;
    {
        std::string why;
        if (deps_.mm->prepare_audio(samples, &item, &why) < 0 || !item)
            return error_response(err_bad("file", "the audio could not be used: " + why),
                                  req.peer);
    }
    PromptInput p;
    std::vector<int32_t> markers;
    if (align_prompt(f, *deps_.tok, item, words, &p, &markers) < 0)
        return error_response(err_not_implemented("the model's alignment template must carry "
                                                  "exactly one {audio} and one {words} slot"),
                              req.peer);
    if (markers.size() != 2 * words.size())
        return error_response(err_internal("alignment prompt marker count mismatch"), req.peer);
    if ((int64_t)p.tokens.size() > deps_.embed->max_input())
        return error_response(err_bad("text", "the clip and its words are " +
                                              std::to_string(p.tokens.size()) + " tokens; this "
                                              "deployment runs at most " +
                                              std::to_string(deps_.embed->max_input()) +
                                              " a step (--max-num-batched-tokens)"), req.peer);

    if (auto no = admit(1, req.peer)) return *no;
    const std::string trace = request_trace(req);
    const std::string trace_s = trace.empty() ? std::string() : " trace=" + trace;
    RAD_INFO("align admitted words=%zu audio=%.2fs prompt=%zu tok%s", words.size(),
             (double)samples.size() / rate, p.tokens.size(), trace_s.c_str());
    std::vector<Request> rqs(1);
    rqs[0].prompt = p.tokens;
    rqs[0].media = p.media;
    rqs[0].embed = true;
    rqs[0].plugin_words.assign((size_t)RAD_ALIGN_W_MARKERS, 0);
    rqs[0].plugin_words[RAD_ALIGN_W_N] = (int32_t)p.tokens.size();
    rqs[0].plugin_words[RAD_ALIGN_W_K] = (int32_t)markers.size();
    rqs[0].plugin_words.insert(rqs[0].plugin_words.end(), markers.begin(), markers.end());
    std::vector<float> pooled;
    if (auto no = run_scoring_requests(req, rqs, { "" }, /*two_stage=*/false,
                                       [&](const std::vector<Generation>& gens) {
                                           pooled = gens[0].sink->embedding();
                                       }))
        return std::move(*no);
    if (pooled.size() < 2 * markers.size())
        return error_response(err_internal("the plugin answered fewer markers than were asked"),
                              req.peer);

    /* ---- each marker's class, its first float's bits, in milliseconds */
    std::vector<int64_t> raw(markers.size());
    for (size_t i = 0; i < markers.size(); ++i) {
        int32_t cls = 0;
        std::memcpy(&cls, &pooled[2 * i], sizeof cls);
        if (cls < 0)
            return error_response(err_internal("the plugin answered no class for a marker"),
                                  req.peer);
        raw[i] = (int64_t)cls * f.align_unit_ms;
    }
    const std::vector<int64_t> ms = align_fix_times(raw);
    if (ms.size() != 2 * words.size())
        return error_response(err_internal("alignment timestamp count mismatch"), req.peer);
    /* Seconds rounded to the millisecond, as the reference rounds them. */
    auto sec = [](int64_t v) { return std::round((double)v) / 1000.0; };
    json out_words = json::array();
    for (size_t i = 0; i < words.size(); ++i)
        out_words.push_back(json{ { "word", words[i] }, { "start", sec(ms[2 * i]) },
                                  { "end", sec(ms[2 * i + 1]) } });
    metrics_.observe_http(200);
    json o;
    o["task"] = "align";
    o["language"] = ascii_lower(lang);
    o["duration"] = (double)samples.size() / rate;
    o["text"] = text;
    o["words"] = std::move(out_words);
    o["usage"] = json{ { "type", "tokens" }, { "input_tokens", (int64_t)p.tokens.size() },
                       { "output_tokens", 0 }, { "total_tokens", (int64_t)p.tokens.size() } };
    return HttpResponse::json_body(200, json_dump(o));
}

}  /* namespace server */
}  /* namespace rad */
