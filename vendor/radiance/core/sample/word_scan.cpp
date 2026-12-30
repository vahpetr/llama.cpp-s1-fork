/* word_scan.cpp -- the Aho-Corasick build behind word_scan.h. */
#include "word_scan.h"

#include <algorithm>

namespace rad {

int WordScanner::build(const std::vector<std::string>& words, std::string* err) {
    for (size_t i = 0; i < words.size(); ++i) {
        if (words[i].empty()) {
            if (err) *err = "trigger word " + std::to_string(i) + " is empty";
            return RAD_E_INVAL;
        }
    }

    /* Build into locals and commit atomically on success so a failed build leaves the scanner
     * consistent. Byte classes: one per distinct byte the words use, class 0 for every other. */
    uint8_t cls[256] = {};
    uint32_t ncls = 1;
    for (const std::string& w : words)
        for (unsigned char c : w)
            if (cls[c] == 0) {
                if (ncls == 256) {
                    if (err) *err = "the trigger words use more distinct bytes than a class holds";
                    return RAD_E_INVAL;
                }
                cls[c] = (uint8_t)ncls++;
            }

    /* The trie with dense edges; a missing edge is kUnset until the breadth-first pass resolves
     * it through the failure link. Cap the dense transition table at 4 MiB. */
    constexpr uint32_t kUnset = ~0u;
    constexpr size_t kMaxTableBytes = 4u << 20;
    std::vector<uint32_t> next(ncls, kUnset);
    std::vector<uint32_t> out_len(1, 0u);
    uint32_t max_len = 0;
    for (const std::string& w : words) {
        uint32_t s = 0;
        for (unsigned char c : w) {
            uint32_t& e = next[(size_t)s * ncls + cls[c]];
            if (e == kUnset) {
                if ((out_len.size() + 1) * (size_t)ncls * sizeof(uint32_t) > kMaxTableBytes) {
                    if (err)
                        *err = "trigger word table exceeds " +
                               std::to_string(kMaxTableBytes >> 20) + " MiB";
                    return RAD_E_INVAL;
                }
                e = (uint32_t)out_len.size();
                out_len.push_back(0u);
                next.resize(next.size() + ncls, kUnset);
            }
            s = next[(size_t)s * ncls + cls[c]];
        }
        out_len[s] = (uint32_t)w.size();
        max_len    = std::max<uint32_t>(max_len, (uint32_t)w.size());
    }

    /* Failure links in breadth-first order, so a state's link is final before a deeper state
     * reads it. A state's longest match is its own word if it ends one, else its failure
     * state's. */
    const uint32_t n_states = (uint32_t)out_len.size();
    std::vector<uint32_t> fail(n_states, 0u);
    std::vector<uint32_t> queue;
    queue.reserve(n_states);
    for (uint32_t c = 0; c < ncls; ++c) {
        uint32_t& e = next[c];
        if (e == kUnset) { e = 0; continue; }
        fail[e] = 0;
        queue.push_back(e);
    }
    for (size_t qi = 0; qi < queue.size(); ++qi) {
        const uint32_t s = queue[qi];
        if (out_len[s] == 0) out_len[s] = out_len[fail[s]];
        for (uint32_t c = 0; c < ncls; ++c) {
            uint32_t& e = next[(size_t)s * ncls + c];
            const uint32_t via_fail = next[(size_t)fail[s] * ncls + c];
            if (e == kUnset) { e = via_fail; continue; }
            fail[e] = via_fail;
            queue.push_back(e);
        }
    }

    std::copy(cls, cls + 256, cls_);
    ncls_    = ncls;
    max_len_ = max_len;
    next_    = std::move(next);
    out_len_ = std::move(out_len);
    return RAD_OK;
}

}  /* namespace rad */
