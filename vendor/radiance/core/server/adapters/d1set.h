/* d1set.h -- POST /v1/systemone for LiquidAI's d1-2B (d1 over LFM3, `set` attention), served by
 * arch/d1set: the LFM3 trunk with every prompt whole in one pooled step (abi/rad_d1set.h).
 *
 * This file is a C++ rewrite of the release's own prompt and answers, kept to their behaviour,
 * since the model was trained on exactly that text and its calibration was fitted on exactly those
 * readouts:
 *   prompt.py       check_question, as_question, question_block, suffix_layout, marked_suffix,
 *                   prefix_text, plain (the special-token escape), option_codes, aliases,
 *                   readout_ids, number_ids, grid_slot, readouts
 *   attention.py    pack_set (the questions after their state), the `set` mask
 *   runner.py       _sequences (groups of d1_set_size), _padded (the slots and their reads)
 *   api.py          answer (the answer forms), score_level
 *   calibration.py  bucket, through, level (the temperature and the tables)
 *   grid.py         Grid.values, Grid.read
 * Those files are Liquid AI's, under the LFM Open License v1.0 (core/server/adapters/LICENSE.lfm,
 * and NOTICE); this rewrite is modified from them and keeps their strings as they are.
 *
 * Served: noul, choice (and `multiple`), score, and number estimates (`range`). Not served: reads
 * of a span (text, number or date without `range`), boxes, and media, which the release reads
 * through its vision tower; each is refused by name.
 */
#pragma once

#include "server/oai.h"

#include <string>
#include <vector>

namespace rad {
namespace server {

/* The container's d1 settings (decision.d1set.*, written by rad-convert; the engine copies them). */
struct D1SetSettings {
    std::string bos = "<|startoftext|>";   /* tokenizer.bos_token, at the head of every prompt */
    std::string lead = "<think></think>";  /* prompt.LEADS for lfm3: before the answer slot */
    int  codes = 1;                        /* config d1_codes: the option code scheme */
    bool numbers = false;                  /* config d1_numbers: estimates read as numbers */
    int  set_size = 16;                    /* config d1_set_size: questions a sequence */
    std::vector<std::string> specials;     /* the special tokens' strings, longest first (plain) */
    /* calibration.json: the temperatures, and the tables for the typed answers */
    double default_temperature = 1.0;
    json   temperatures = json::object();
    json   tables = json::object();
    int64_t max_tokens = 0;                /* the longest sequence one step reads (max_tok) */
    int64_t max_words = 0;                 /* the words a sequence the plugin declared */
    bool ok() const { return set_size >= 1 && codes >= 1 && max_tokens > 0 && max_words > 0; }
};

/* One answer position: a code slot, read at its candidates, each option scoring its best form. */
struct D1Slot {
    std::vector<int32_t> cands;               /* the distinct ids read */
    std::vector<std::vector<size_t>> forms;   /* each option's forms, as indices into cands */
    double temperature = 1.0;                 /* the served temperature, 1 for a typed answer */
    int32_t row = -1;                         /* its row in the sequence */
    int32_t col = -1;                         /* its first column in the pooled row */
    int32_t seq = -1;                         /* its sequence in the request */
};

struct D1Question {
    std::string name, type;           /* noul | choice | score | number (an estimate) */
    bool multiple = false;            /* a choice with one yes/no slot an option */
    std::vector<std::string> names;   /* choice: the option names; score: the levels' texts */
    json unit;                        /* an estimate's unit, or null */
    std::vector<double> values;       /* an estimate's grid values */
    std::string suffix;               /* the question block and the assistant header */
    std::vector<int32_t> offsets;     /* each slot's token offset from the suffix's last token */
    std::vector<D1Slot> slots;
};

/* One packed sequence: the state, then up to set_size questions. */
struct D1Sequence {
    std::vector<int32_t> ids;
    std::vector<int32_t> words;       /* abi/rad_d1set.h, word 0 left to the engine */
};

struct D1SetRequest {
    std::vector<D1Question> questions;
    std::vector<D1Sequence> sequences;
    std::string score_readout = "median";
    int64_t input_tokens = 0;         /* every sequence's length together (the release's usage) */
};

/* Parse, check, render and pack: every question's slots and every sequence's ids and words. */
int parse_d1set_request(const std::string& body, const ITokenizer& tok, const OaiLimits& lim,
                        const D1SetSettings& s, D1SetRequest* out, ApiError* err);

/* The answers from each sequence's pooled row (the plugin's raw candidate logits), as api.py
 * answers them: {"name": answer, ...}. */
int d1set_answers(const D1SetRequest& r, const std::vector<std::vector<float>>& pooled,
                  const D1SetSettings& s, json* out, ApiError* err);

/* prompt.py's plain(): a zero-width space after the first character of every special token's
 * string in `text`, again until none is left. Exposed for tests. */
std::string d1set_plain(const std::vector<std::string>& specials, const std::string& text);

/* Python's format(x, "g"). Exposed for tests. */
std::string d1set_fmt_g(double x);

}  /* namespace server */
}  /* namespace rad */
