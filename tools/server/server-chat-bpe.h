#pragma once

#include <algorithm>
#include <iterator>
#include <string>
#include <vector>

namespace server_chat_bpe {

struct segment {
    std::string text;
    bool is_input;
    bool is_media;
};

// Common non-repeating delimiters rule out embedded, prefix and overlapping
// matches regardless of the order in the tokenizer's special-token table.
// In this byte-BPE family a regex word can never contain an ASCII letter
// followed by punctuation. This rules out both ordinary merges and direct
// word lookup (ignore_merges) recreating a CONTROL inside ordinary text.
inline bool supported(const std::vector<std::string> & controls) {
    if (controls.empty() || controls.front().empty()) {
        return false;
    }
    const char left = controls.front().front(), right = controls.front().back();
    auto letter = [](char c) { return ('A' <= c && c <= 'Z') || ('a' <= c && c <= 'z'); };
    auto punctuation = [&](char c) { return '!' <= c && c <= '~' && !letter(c) && !(c >= '0' && c <= '9'); };
    if (!punctuation(left) || !punctuation(right) || left == right) {
        return false;
    }
    for (const auto & s : controls) {
        if (s.size() < 3 || s.front() != left || s.back() != right || s.find(left, 1) != std::string::npos ||
                s.find(right) != s.size() - 1) {
            return false;
        }
        bool split = false;
        for (size_t i = 1; i < s.size(); ++i) {
            if (s[i] < '!' || s[i] > '~') {
                return false;
            }
            split |= letter(s[i - 1]) && punctuation(s[i]);
        }
        if (!split) {
            return false;
        }
    }
    return true;
}

// Keep the old segments for the entire block on ambiguity. Every CONTROL
// emitted here has exactly the spelling, byte range and order of one token in
// one original trusted part. All merged bytes go through parse_special=false.
inline bool clean_block(const std::vector<std::string> & controls, const std::vector<segment> & parts,
                        size_t first, size_t end, std::vector<segment> & out) {
    if (end - first < 2) {
        return false;
    }
    std::string text;
    for (size_t i = first; i < end; ++i) {
        text += parts[i].text;
    }
    // A trusted CONTROL is a hard pre-tokenizer boundary. Keep the original
    // cuts inside any interval with non-ASCII or non-printing bytes. This also
    // avoids repairing a Unicode sequence across a provenance boundary.
    size_t piece = first, offset = 0;
    auto ordinary = [&](size_t from, size_t to) {
        if (from == to) {
            return;
        }
        if (std::all_of(text.begin() + from, text.begin() + to, [](unsigned char c) {
                return (' ' <= c && c <= '~') || c == '\n' || c == '\r' || c == '\t';
            })) {
            out.push_back({ text.substr(from, to - from), true, false });
            return;
        }
        while (from < to) {
            while (offset + parts[piece].text.size() <= from) {
                offset += parts[piece++].text.size();
            }
            const size_t next = std::min(to, offset + parts[piece].text.size());
            out.push_back({ text.substr(from, next - from), parts[piece].is_input, false });
            from = next;
        }
    };
    size_t owner = first, limit = parts[first].text.size(), start = 0;
    for (size_t pos = 0; (pos = text.find(controls.front().front(), pos)) != std::string::npos; ++pos) {
        const auto match = std::find_if(controls.begin(), controls.end(), [&](const std::string & s) {
            return text.compare(pos, s.size(), s) == 0;
        });
        if (match == controls.end()) {
            continue;
        }
        while (pos >= limit) {
            limit += parts[++owner].text.size();
        }
        if (parts[owner].is_input || match->size() > limit - pos) {
            return false;
        }
        ordinary(start, pos);
        out.push_back({ *match, false, false });
        start = pos + match->size();
    }
    ordinary(start, text.size());
    return true;
}

// Media is already typed here. Never re-scan the user's bytes for a marker.
inline void coalesce(const std::vector<std::string> & controls, std::vector<segment> & parts) {
    if (!supported(controls)) {
        return;
    }
    std::vector<segment> out;
    for (size_t i = 0; i < parts.size();) {
        if (parts[i].is_media) {
            out.push_back(std::move(parts[i++]));
            continue;
        }
        size_t end = i + 1;
        while (end < parts.size() && !parts[end].is_media) {
            ++end;
        }
        const size_t checkpoint = out.size();
        if (!clean_block(controls, parts, i, end, out)) {
            out.resize(checkpoint);
            std::move(parts.begin() + i, parts.begin() + end, std::back_inserter(out));
        }
        i = end;
    }
    parts.swap(out);
}

} // namespace server_chat_bpe
