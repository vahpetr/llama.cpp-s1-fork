/* sampler.cpp -- the sampler driver: declare the sampler ops, build the per-sequence parameter
 * array once per step, issue the chain. No sampler is implemented here; see sampler.h.
 */
#include "sampler.h"
#include "../sched/draft.h"   /* RAD_SCHED_MAX_SPEC */
#include "../util/simd.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

namespace rad {

/* ================================================================== grammar triggers
 *
 * Translates a chat template's triggers into the two forms GbnfGrammar checks as tokens arrive:
 * token ids compared against the emitted id, and literal words searched in the emitted bytes.
 * This needs the vocabulary, so it happens here rather than in the server.
 *
 * A word is tokenised with special tokens recognised, since template markers such as
 * `<tool_call>` are usually special tokens. If it is one token it becomes an id trigger;
 * otherwise it is matched as bytes, because the tokeniser may split it differently depending on
 * context. A wrong translation fails silently: the trigger never fires and the call comes out
 * unconstrained.
 *
 * Regular-expression triggers are refused at admission, naming the pattern; their matcher would
 * run over the reply once per token on the scheduler thread. */
static int resolve_triggers(const VocabView& vocab,
                            const std::vector<SamplingParams::GrammarTrigger>& triggers,
                            std::vector<std::string>* words, std::vector<int32_t>* tokens,
                            std::string* err) {
    words->clear();
    tokens->clear();
    for (const auto& t : triggers) {
        if (t.value.empty()) continue;
        std::vector<int32_t> ids;
        switch (t.type) {
            case 0:      /* token: the spelling of exactly one token */
            case 1: {    /* word */
                const int st = vocab.tokenize_special(t.value, &ids);
                if (st < 0) {
                    if (err) *err = "grammar trigger '" + t.value + "' could not be tokenised";
                    return st;
                }
                if (ids.size() == 1) { tokens->push_back(ids[0]); break; }
                if (t.type == 0) {
                    if (err) *err = "grammar trigger token '" + t.value +
                                    "' is not a single token in this vocabulary";
                    return RAD_E_INVAL;
                }
                words->push_back(t.value);
                break;
            }
            case 2:      /* pattern */
            case 3:      /* pattern_full */
                if (err) *err = "this chat template triggers its tool-call grammar on the "
                                "regular expression '" + t.value + "'; only word and token "
                                "triggers are supported";
                return RAD_E_UNSUPPORTED;
            default:
                if (err) *err = "unknown grammar trigger type " + std::to_string(t.type);
                return RAD_E_INVAL;
        }
    }
    return RAD_OK;
}

/* A lazy grammar waits for a trigger before it constrains anything, so one without a trigger
 * would leave the whole reply unconstrained. */
static const char* const kLazyNoTrigger =
    "a lazy grammar needs at least one word or token trigger; without one it never constrains";

/* ================================================================== small helpers */

/* Copy this rank's window out of a whole-vocabulary bitmask. The engine splits the head on a
 * multiple of 32, so `vocab_off` is normally word-aligned; the bitwise path covers any other
 * shard boundary, where a misaligned copy would admit the wrong tokens. */
void Sampler::shard_mask(uint32_t* dst) const {
    const int64_t full = (int64_t)mask_full_.size();
    std::memset(dst, 0, (size_t)mask_words_ * 4);
    if ((cfg_.vocab_off & 31) == 0) {
        const int64_t w0 = cfg_.vocab_off >> 5;
        const int64_t n  = std::min(mask_words_, full - w0);
        if (n > 0) std::memcpy(dst, mask_full_.data() + w0, (size_t)n * 4);
        return;
    }
    /* The window is the full mask's bitstream shifted right by vocab_off: word i of the shard is
     * (full[w0+i] >> sh) | (full[w0+i+1] << (32-sh)), computed vector-wise via simd::bitstream_shr.
     * Bits at or past the last global token in this shard are cleared afterwards, since the shift
     * can pull in trailing bits past n_vocab from mask_full_'s final word. */
    const int64_t w0 = cfg_.vocab_off >> 5;
    const unsigned sh = (unsigned)(cfg_.vocab_off & 31);
    const int64_t have = full - w0;   /* source words at and after w0 */
    const int64_t local = std::min<int64_t>(cfg_.n_vocab_local, cfg_.n_vocab - cfg_.vocab_off);
    if (have <= 0 || local <= 0) return;
    /* bitstream_shr pairs word i with i+1 and reads one past its count as zero. Given words-1, it
     * reads source word words-1 as zero for dst[words-2], so that word's high bits are added
     * after; the last word -- whose high half is a real source word when the shard is narrower
     * than the source -- is finished by hand. */
    const int64_t words = std::min<int64_t>(mask_words_, have);
    if (words > 1) {
        simd::bitstream_shr(dst, mask_full_.data() + w0, (size_t)(words - 1), sh);
        dst[words - 2] |= mask_full_[(size_t)(w0 + words - 1)] << (32 - sh);
    }
    if (words >= 1) {
        const int64_t i = words - 1;
        const uint32_t hi = w0 + i + 1 < full ? mask_full_[(size_t)(w0 + i + 1)] : 0u;
        dst[i] = (mask_full_[(size_t)(w0 + i)] >> sh) | (hi << (32 - sh));
    }
    if (local < words * 32) {
        if (local & 31) dst[local >> 5] &= (1u << (uint32_t)(local & 31)) - 1u;
        for (int64_t i = (local + 31) >> 5; i < words; ++i) dst[i] = 0;
    }
}

/* rad_runtime.h's RAD_B / RAD_W macros are C compound literals, legal C++ only as an extension,
 * and core code builds -Wall -Wextra clean, so operands are built the ordinary way. */
/* Operands are always narrowed to this step's rows. `M` is only the band's upper bound, so
 * kernels take the row count from the operand (arch/common/rad_arch.h); at the declared extent,
 * max_seqs * (max_spec + 1), every stage would do a vocabulary-wide reduction for each empty row.
 *
 * Every buffer here has sampled positions as dim 0, and its strides are products of the trailing
 * dimensions, so shortening dim 0 leaves them correct. */
static RadOperand opd_rows(rad_buf h, int64_t rows) {
    RadOperand o{};
    o.kind = RAD_OPK_BUF;
    o.handle = h;
    o.rows = rows;
    return o;
}

/* An absent optional operand. Operands are positional and the runtime checks an issue against
 * the schema's operand count, so a missing trailing optional must be passed as this. */
static RadOperand opd_none() {
    RadOperand o{};
    o.kind = RAD_OPK_NONE;
    return o;
}

static int64_t rows_for(const SamplerConfig& c) {
    /* One row per sampled position: a verify samples n_spec+1 positions per sequence, each with
     * its own RNG coordinate. Sized for the worst step, as the arena is (spec §3.1). A step
     * carries at most max_tok tokens and samples at most one row per token, so planes are capped
     * at max(max_tok, max_seqs); never below max_seqs, since a drafter's greedy pass stages one
     * row per drafting sequence. */
    const int64_t want = c.max_seqs * (int64_t)(c.max_spec + 1);
    if (c.max_tok <= 0) return want;
    return std::min(want, std::max(c.max_tok, c.max_seqs));
}

/* ================================================================== declare */

int Sampler::declare(RadBuilder* b, const SamplerConfig& cfg) {
    if (!b) return RAD_E_INVAL;
    if (cfg.n_vocab <= 0 || cfg.max_seqs <= 0 || cfg.world_size <= 0 ||
        cfg.rank < 0 || cfg.rank >= cfg.world_size ||
        cfg.max_candidates <= 0 || cfg.max_hist <= 0 || cfg.max_spec < 0 ||
        cfg.vocab_off < 0 || cfg.vocab_off >= cfg.n_vocab) {
        RAD_ERR("sampler: n_vocab=%lld max_seqs=%lld world_size=%d rank=%d max_candidates=%lld "
                "max_hist=%lld max_spec=%d vocab_off=%lld is not a configuration",
                (long long)cfg.n_vocab, (long long)cfg.max_seqs, cfg.world_size, cfg.rank,
                (long long)cfg.max_candidates, (long long)cfg.max_hist, cfg.max_spec,
                (long long)cfg.vocab_off);
        return RAD_E_INVAL;
    }
    const int64_t n_vocab_local = cfg.n_vocab_local > 0 ? cfg.n_vocab_local
                                                        : cfg.n_vocab / cfg.world_size;
    if (n_vocab_local <= 0) {
        RAD_ERR("sampler: n_vocab_local=%lld is not positive", (long long)n_vocab_local);
        return RAD_E_INVAL;
    }

    cfg_ = cfg;
    cfg_.n_vocab_local = n_vocab_local;
    couple_ = cfg.draft_coupling;
    trav_ = cfg.draft_coupling && cfg.draft_verify_traversal;

    /* The staged mask covers this rank's shard; the grammar's covers the whole vocabulary.
     * `sample_mask` indexes its bitmask from bit zero over `n_vocab_local`, so handing rank 1 the
     * full mask would apply rank 0's token admissibility to it. The grammar therefore fills
     * `mask_full_` (where the "nothing admissible anywhere" check belongs) and only this rank's
     * window is staged. */
    mask_words_ = grammar_mask_words(cfg_.n_vocab_local);
    mask_full_.assign((size_t)grammar_mask_words(cfg_.n_vocab), 0u);

    const int64_t rows = rows_for(cfg_);
    const int64_t nv   = cfg_.n_vocab_local;
    if (vocab_parallel() && cfg_.max_candidates * cfg_.world_size > kSampleMergeCandidates) {
        const int64_t cap = kSampleMergeCandidates / cfg_.world_size;
        RAD_INFO("sampler: candidate width %lld a rank -> %lld: the merge of %d ranks' candidate "
                 "sets holds %lld pairs at most (top_k above %lld is refused per request)",
                 (long long)cfg_.max_candidates, (long long)cap, cfg_.world_size,
                 (long long)kSampleMergeCandidates, (long long)cap);
        cfg_.max_candidates = cap;
    }
    const int64_t ncand = cfg_.max_candidates;

    /* ---------------------------------------------------------- buffers */
    /* The staging planes are PERSIST: they are filled by an upload before any op is issued, which
     * the planner's liveness over the op list cannot see, so as TRANSIENT they would be
     * overwritten. */
    auto decl = [&](const char* name, uint32_t dt, int64_t d0, int64_t d1, int kind) -> rad_buf {
        RadBufDecl d{};
        d.dtype = dt;
        d.rank  = 2;
        d.shape[0] = d0;
        d.shape[1] = d1;
        d.kind = kind;
        d.domain = RAD_DOMAIN_DEVICE;
        return rad_decl_buffer(b, name, &d);
    };

    buf_params_ = decl("sampler.params", RAD_U32, rows,
                       (int64_t)(sizeof(DeviceSampleParams) / 4), RAD_BUF_PERSIST);
    buf_params_late_ = decl("sampler.params_late", RAD_U32, rows,
                            (int64_t)(sizeof(DeviceSampleParams) / 4), RAD_BUF_PERSIST);
    buf_hist_   = decl("sampler.history", RAD_I32, rows, cfg_.max_hist, RAD_BUF_PERSIST);
    /* One byte per history token, nonzero where the token is a whole DRY sequence breaker (never
     * penalised). Resolved on the host, which has the vocabulary. */
    buf_brk_    = decl("sampler.dry_breakers", RAD_U8, rows, cfg_.max_hist, RAD_BUF_PERSIST);
    /* The n-gram ban's per-row {n-gram length, window}. Its own tiny plane because the params row
     * is the fixed RadSampleParams wire format every sampler op shares. */
    buf_ngram_  = decl("sampler.ngram", RAD_I32, rows, 2, RAD_BUF_PERSIST);
    /* The ban's whitelist bitmask, this rank's shard, shaped like the mask plane: a SET bit
     * exempts that column. The ban op indexes it by the sampled row, not by mask_row. */
    buf_ngram_wl_ = decl("sampler.ngram_wl", RAD_U32, rows, mask_words_, RAD_BUF_PERSIST);
    buf_mask_   = decl("sampler.mask", RAD_U32, rows, mask_words_, RAD_BUF_PERSIST);
    /* The coupled state plane, one row per sampled position, PERSIST because an upload fills it
     * before the run phase issues anything. A round's state belongs to the verify row that
     * follows it, so it rides the sampler's row array. */
    if (couple_) {
        buf_couple_ = decl("sampler.mtp_couple", RAD_U32, rows, RAD_MTP_COUPLE_STATE_WORDS,
                           RAD_BUF_PERSIST);
        if (!buf_couple_) return RAD_E_NOMEM;
        if (trav_) {
            buf_trav_ = decl("sampler.mtp_trav", RAD_I32, rows, 2, RAD_BUF_PERSIST);
            if (!buf_trav_) return RAD_E_NOMEM;
        }
    }
    buf_cand_i_ = decl("sampler.cand_idx", RAD_I32, rows, ncand, RAD_BUF_TRANSIENT);
    buf_cand_v_ = decl("sampler.cand_val", RAD_F32, rows, ncand, RAD_BUF_TRANSIENT);
    if (vocab_parallel()) {
        /* sample_topk packs this rank's candidates into `pairs` as (u32 global id, f32 logit);
         * the all-gather lays every rank's pairs for a row side by side, so the merge reads one
         * row at a single stride. */
        buf_pairs_  = decl("sampler.cand_pairs", RAD_U32, rows, ncand * 2, RAD_BUF_TRANSIENT);
        buf_gather_ = decl("sampler.cand_gathered", RAD_U32, rows,
                           ncand * cfg_.world_size * 2, RAD_BUF_TRANSIENT);
    }

    /* The logprobs summary is PERSIST too: no declared op reads it (rank 0 copies it to the host
     * behind the pick), so liveness would let the candidate planes reuse its bytes. */
    buf_lp_ = decl("sampler.logprobs", RAD_F32, rows, lp_width(), RAD_BUF_PERSIST);
    if (vocab_parallel())
        buf_lp_g_ = decl("sampler.logprobs_gathered", RAD_F32, rows,
                         lp_width() * cfg_.world_size, RAD_BUF_PERSIST);

    if (!buf_params_ || !buf_params_late_ || !buf_hist_ || !buf_brk_ || !buf_ngram_ ||
        !buf_ngram_wl_ || !buf_mask_ ||
        !buf_cand_i_ || !buf_cand_v_ || !buf_lp_ ||
        (vocab_parallel() && (!buf_pairs_ || !buf_gather_ || !buf_lp_g_))) {
        RAD_ERR("sampler: a staging buffer failed to declare");
        return RAD_E_NOMEM;
    }

    /* ---------------------------------------------------------- ops */
    /* Every op is declared unconditionally and may fail to resolve; check_request refuses the
     * requests that need a missing one. `M` is ranged over sampled positions, so a kernel may
     * specialise for one row versus a batch of 256 (spec §2.2). */
    auto op_vocab = [&](const char* name) -> rad_op {
        RadParam p[2] = {
            RadParam{ "M", RAD_P_RANGE, 1, rows, nullptr },
            RadParam{ "n_vocab", RAD_P_INT, (long long)nv, 0, nullptr },
        };
        return rad_decl_op(b, name, p, 2, nullptr, 0);
    };
    /* `vocab_off` for the three stages that map between token ids and this rank's columns:
     * top-k (column to id), penalties and DRY (history id to column). Declared only when the
     * vocabulary is sharded. */
    auto op_vocab_off = [&](const char* name) -> rad_op {
        if (!vocab_parallel())
            return op_vocab(name);
        RadParam p[3] = {
            RadParam{ "M", RAD_P_RANGE, 1, rows, nullptr },
            RadParam{ "n_vocab", RAD_P_INT, (long long)nv, 0, nullptr },
            RadParam{ "vocab_off", RAD_P_INT, (long long)cfg_.vocab_off, 0, nullptr },
        };
        return rad_decl_op(b, name, p, 3, nullptr, 0);
    };
    /* Stages after top-k work on the candidate set, so their geometry is the candidate width. */
    auto op_cand = [&](const char* name) -> rad_op {
        RadParam p[2] = {
            RadParam{ "M", RAD_P_RANGE, 1, rows, nullptr },
            RadParam{ "n_cand", RAD_P_INT, (long long)ncand, 0, nullptr },
        };
        return rad_decl_op(b, name, p, 2, nullptr, 0);
    };

    op_penalties_ = op_vocab_off("sample_penalties");
    op_dry_       = op_vocab_off("sample_dry");
    op_ngram_ban_ = op_vocab_off("sample_ngram_ban");
    op_temp_      = op_vocab("sample_temp");
    op_mask_      = op_vocab("sample_mask");
    op_topk_      = op_vocab_off("sample_topk");
    op_argmax_    = op_vocab("sample_argmax");

    op_topp_      = op_cand("sample_topp");
    op_minp_      = op_cand("sample_minp");
    op_typical_   = op_cand("sample_typical");
    op_xtc_       = op_cand("sample_xtc");
    op_pick_      = op_cand("sample_pick");
    /* The coupled verify, over the candidate plane the pick read. A row with no bound state keeps
     * the pick's token; a step with no bound row does not issue it. */
    if (couple_) {
        RadParam pc[3] = {
            RadParam{ "M", RAD_P_RANGE, 1, rows, nullptr },
            RadParam{ "n_cand", RAD_P_INT, (long long)ncand, 0, nullptr },
            RadParam{ "n_vocab", RAD_P_INT, (long long)cfg_.n_vocab, 0, nullptr },
        };
        if (trav_) {
            op_trav_ = rad_decl_op(b, "mtp_trav_verify", pc, 3, nullptr, 0);
            if (!op_trav_) return RAD_E_NOKERNEL;
        } else {
            op_couple_ = rad_decl_op(b, "mtp_couple_verify", pc, 3, nullptr, 0);
            if (!op_couple_) return RAD_E_NOKERNEL;
        }
        /* No rad_op_reads: the other sampler ops declare no lists, and a list on this op alone
         * would narrow the candidate planes' lifetime to it and refuse the first sample_topk. */
    }
    /* The temperature kernel again, over the candidate plane: `n_vocab` is only a row length to
     * it, so the candidate width works. */
    {
        RadParam p[2] = {
            RadParam{ "M", RAD_P_RANGE, 1, rows, nullptr },
            RadParam{ "n_vocab", RAD_P_INT, (long long)ncand, 0, nullptr },
        };
        op_temp_late_ = rad_decl_op(b, "sample_temp", p, 2, nullptr, 0);
    }

    if (vocab_parallel()) {
        /* Each rank reduces its own shard and only the candidate sets are gathered: 2 KiB at
         * k=64 and world_size=4, versus ~148 MiB for full logits (spec §9). */
        RadParam ag[4] = {
            RadParam{ "world_size", RAD_P_INT, (long long)cfg_.world_size, 0, nullptr },
            RadParam{ "numel", RAD_P_INT, (long long)(rows * ncand * 2), 0, nullptr },
            RadParam{ "dtype", RAD_P_STR, 0, 0, "f32" },
            /* Row-interleaved, so each position's pairs from every rank are adjacent. */
            RadParam{ "row", RAD_P_INT, (long long)(ncand * 2), 0, nullptr },
        };
        op_allgather_ = rad_decl_op(b, "all_gather", ag, 4, nullptr, 0);
        op_merge_     = op_cand("sample_merge_topk");
    }

    short_ = {};
    if (trav_ && vocab_parallel() && ncand > compact_width) {
        constexpr int64_t width = compact_width;
        const int64_t m = std::min<int64_t>(rows, compact_rows);
        RadParam pc[] = {
            RadParam{ "M", RAD_P_RANGE, 1, m, nullptr },
            RadParam{ "n_cand", RAD_P_INT, width, 0, nullptr },
            RadParam{ "n_vocab", RAD_P_INT, (long long)cfg_.n_vocab, 0, nullptr },
        };
        RadParam ag[] = {
            RadParam{ "world_size", RAD_P_INT, cfg_.world_size, 0, nullptr },
            RadParam{ "numel", RAD_P_INT, m * width * 2, 0, nullptr },
            RadParam{ "dtype", RAD_P_STR, 0, 0, "f32" },
            RadParam{ "row", RAD_P_INT, width * 2, 0, nullptr },
        };
        auto& f = short_;
        f.gather = rad_decl_op(b, "all_gather", ag, 4, nullptr, 0);
        f.merge = rad_decl_op(b, "sample_merge_topk", pc, 2, nullptr, 0);
        f.topp = rad_decl_op(b, "sample_topp", pc, 2, nullptr, 0);
        f.pick = rad_decl_op(b, "sample_pick", pc, 2, nullptr, 0);
        f.verify = rad_decl_op(b, "mtp_trav_verify", pc, 3, nullptr, 0);
        if (f.gather && f.merge && f.topp && f.pick && f.verify) {
            f.ids = decl("sampler.short_idx", RAD_I32, m, width, RAD_BUF_PERSIST);
            f.vals = decl("sampler.short_val", RAD_F32, m, width, RAD_BUF_PERSIST);
            f.pairs = decl("sampler.short_pairs", RAD_U32, m, 2 * width, RAD_BUF_PERSIST);
            f.gathered = decl("sampler.short_gathered", RAD_U32, m, 2 * width * cfg_.world_size,
                              RAD_BUF_PERSIST);
            if (!f.ids || !f.vals || !f.pairs || !f.gathered) return RAD_E_NOMEM;
        }
    }

    /* The raw-distribution summary, at a width that fits every request's top_logprobs. If it
     * does not resolve, check_request refuses only requests that ask for logprobs. */
    {
        RadParam p[4] = {
            RadParam{ "M", RAD_P_RANGE, 1, rows, nullptr },
            RadParam{ "n_vocab", RAD_P_INT, (long long)nv, 0, nullptr },
            RadParam{ "k", RAD_P_INT, (long long)kLpK, 0, nullptr },
            RadParam{ "vocab_off", RAD_P_INT, (long long)cfg_.vocab_off, 0, nullptr },
        };
        op_logprobs_ = rad_decl_op(b, "sample_logprobs", p, vocab_parallel() ? 4 : 3, nullptr, 0);
    }
    if (vocab_parallel()) {
        /* Each rank summarises its own shard; rank 0 merges them on the host. Laid out side by
         * side, like the candidate pairs. */
        RadParam ag[4] = {
            RadParam{ "world_size", RAD_P_INT, (long long)cfg_.world_size, 0, nullptr },
            RadParam{ "numel", RAD_P_INT, (long long)(rows * lp_width()), 0, nullptr },
            RadParam{ "dtype", RAD_P_STR, 0, 0, "f32" },
            RadParam{ "row", RAD_P_INT, (long long)lp_width(), 0, nullptr },
        };
        op_lp_gather_ = rad_decl_op(b, "all_gather", ag, 4, nullptr, 0);
        if (!op_lp_gather_) op_logprobs_ = RAD_NULL_HANDLE;
    }

    RAD_TRY(stage_alloc());
    declared_ = true;

    RAD_INFO("sampler: %lld-token vocabulary (%lld this rank), %lld rows%s, %lld mask words "
             "(%s per row)", (long long)cfg_.n_vocab, (long long)nv, (long long)rows,
             rows < cfg_.max_seqs * (int64_t)(cfg_.max_spec + 1) ? " (the step's token bound)" : "",
             (long long)mask_words_, humanb(mask_words_ * 4).c_str());
    return RAD_OK;
}

int Sampler::stage_alloc() {
    const int64_t rows = rows_for(cfg_);
    /* At most one entry per request; reserved here so a coupled step never allocates. */
    couple_build_.seqs.reserve((size_t)cfg_.max_seqs);

    /* Pinned: uploaded every step, and a pageable source turns the async copy into a staged one
     * with a host bounce (spec §8). */
    params_stage_ = (DeviceSampleParams*)rad_dev_alloc(
        rows * (int64_t)sizeof(DeviceSampleParams), RAD_MEM_HOST_PINNED);
    greedy_stage_ = (DeviceSampleParams*)rad_dev_alloc(
        rows * (int64_t)sizeof(DeviceSampleParams), RAD_MEM_HOST_PINNED);
    late_stage_   = (DeviceSampleParams*)rad_dev_alloc(
        rows * (int64_t)sizeof(DeviceSampleParams), RAD_MEM_HOST_PINNED);
    greedy_ready_ = false;
    hist_stage_   = (int32_t*)rad_dev_alloc(rows * cfg_.max_hist * 4, RAD_MEM_HOST_PINNED);
    brk_stage_    = (uint8_t*)rad_dev_alloc(rows * cfg_.max_hist, RAD_MEM_HOST_PINNED);
    ngram_stage_  = (int32_t*)rad_dev_alloc(rows * 2 * 4, RAD_MEM_HOST_PINNED);
    ngram_wl_stage_ = (uint32_t*)rad_dev_alloc(rows * mask_words_ * 4, RAD_MEM_HOST_PINNED);
    mask_stage_   = (uint32_t*)rad_dev_alloc(rows * mask_words_ * 4, RAD_MEM_HOST_PINNED);
    /* The coupled rows, pinned: uploaded every coupled step, and a pageable source would turn the
     * async copy into a staged one with a host bounce (spec §8). */
    if (couple_)
        couple_stage_ = (RadMtpCoupleState*)rad_dev_alloc(
            rows * (int64_t)sizeof(RadMtpCoupleState), RAD_MEM_HOST_PINNED);
    if (trav_)
        trav_stage_ = (int32_t*)rad_dev_alloc(rows * 2 * (int64_t)sizeof(int32_t), RAD_MEM_HOST_PINNED);

    /* Logprobs readback; only rank 0 reads it. */
    if (cfg_.rank == 0) {
        const int64_t w = lp_width() * (vocab_parallel() ? cfg_.world_size : 1);
        lp_host_    = (float*)rad_dev_alloc(rows * w * 4, RAD_MEM_HOST_PINNED);
        lp_ci_host_ = (int32_t*)rad_dev_alloc(rows * cfg_.max_candidates * 4, RAD_MEM_HOST_PINNED);
        lp_cv_host_ = (float*)rad_dev_alloc(rows * cfg_.max_candidates * 4, RAD_MEM_HOST_PINNED);
        if (!lp_host_ || !lp_ci_host_ || !lp_cv_host_) {
            RAD_ERR("sampler: could not pin %s for the logprobs readback",
                    humanb(rows * (w + 2 * cfg_.max_candidates) * 4).c_str());
            stage_free();
            return RAD_E_NOMEM;
        }
    }

    if (!params_stage_ || !greedy_stage_ || !late_stage_ || !hist_stage_ || !brk_stage_ ||
        !ngram_stage_ || !ngram_wl_stage_ || !mask_stage_ || (couple_ && !couple_stage_) ||
        (trav_ && !trav_stage_)) {
        RAD_ERR("sampler: could not pin %s of staging",
                humanb(rows * (3 * (int64_t)sizeof(DeviceSampleParams) + cfg_.max_hist * 5 +
                               mask_words_ * 8 + 8)).c_str());
        stage_free();
        return RAD_E_NOMEM;
    }
    return RAD_OK;
}

void Sampler::stage_free() {
    auto free_pinned = [](auto*& p) {
        if (p) {
            rad_dev_free(p, RAD_MEM_HOST_PINNED);
            p = nullptr;
        }
    };
    free_pinned(params_stage_);
    free_pinned(greedy_stage_);
    free_pinned(late_stage_);
    free_pinned(hist_stage_);
    free_pinned(brk_stage_);
    free_pinned(ngram_stage_);
    free_pinned(ngram_wl_stage_);
    free_pinned(mask_stage_);
    free_pinned(couple_stage_);
    free_pinned(trav_stage_);
    free_pinned(lp_host_);
    free_pinned(lp_ci_host_);
    free_pinned(lp_cv_host_);
    cur_stage_ = nullptr;
}

Sampler::~Sampler() { stage_free(); }

/* ================================================================== admission */

/* Whether the history stages run, shared by admission, request setup and step staging so they
 * agree. As in llama.cpp, a window of 0 turns a stage off and DRY needs a base >= 1. DRY also
 * requires a positive multiplier; a negative one would reward repetition. */
static bool penalties_on(const SamplingParams& sp) {
    return sp.penalty_last_n != 0 &&
           (sp.rep_penalty != 1.0f || sp.freq_penalty != 0.0f || sp.pres_penalty != 0.0f);
}

static bool dry_on(const SamplingParams& sp) {
    return sp.dry_multiplier > 0.0f && sp.dry_base >= 1.0f && sp.dry_penalty_last_n != 0;
}

/* The windowed no-repeat-ngram ban: n-gram length 0 is off (the request default). A window <= 0
 * is legal and means the whole staged history, the un-windowed processor; it is not a separate
 * switch, because the reference's windowed form is what the model ships and a ban with no window
 * is still a ban. */
static bool ngram_ban_on(const SamplingParams& sp) {
    return sp.ngram_ban_n > 0;
}

int Sampler::check_request(const SamplingParams& sp, std::string* why) const {
    auto refuse = [&](const char* what, int st) {
        if (why) *why = what;
        return st;
    };

    /* Each range is tested as "inside", so a NaN fails it. top_p and typical_p are (0, 1], as
     * the server takes them: the chain reads 0 as off, where llama.cpp keeps one candidate, so
     * 0 has no single meaning to honour. */
    if (sp.top_k < 0)                       return refuse("top_k is negative", RAD_E_INVAL);
    if (!(sp.top_p > 0.0f && sp.top_p <= 1.0f))
        return refuse("top_p is outside (0,1]", RAD_E_INVAL);
    if (!(sp.min_p >= 0.0f && sp.min_p <= 1.0f))
        return refuse("min_p is outside [0,1]", RAD_E_INVAL);
    if (!(sp.typical_p > 0.0f && sp.typical_p <= 1.0f))
        return refuse("typical_p is outside (0,1]", RAD_E_INVAL);
    if (!(sp.temp >= 0.0f) || !std::isfinite(sp.temp) || (sp.temp > 0.0f && sp.temp < 1e-6f))
        return refuse("temperature must be 0 or finite and >= 1e-6", RAD_E_INVAL);
    if (!std::isfinite(sp.freq_penalty) || !std::isfinite(sp.pres_penalty))
        return refuse("frequency_penalty and presence_penalty must be finite", RAD_E_INVAL);
    if (!(sp.xtc_probability >= 0.0f && sp.xtc_probability <= 1.0f))
        return refuse("xtc_probability is outside [0,1]", RAD_E_INVAL);
    if (!(sp.xtc_threshold >= 0.0f && sp.xtc_threshold <= 1.0f))
        return refuse("xtc_threshold is outside [0,1]", RAD_E_INVAL);
    if (sp.top_k > cfg_.max_candidates) {
        if (why)
            *why = "top_k " + std::to_string(sp.top_k) + " is wider than the sampler's candidate "
                   "width of " + std::to_string(cfg_.max_candidates) + " tokens";
        return RAD_E_INVAL;
    }
    /* The penalty divides a positive logit by rep_penalty, so 0 or subnormal would make it infinite. */
    if (penalties_on(sp) && (!(sp.rep_penalty >= 1e-6f && sp.rep_penalty <= 1e6f) ||
                             !std::isfinite(sp.rep_penalty)))
        return refuse("rep_penalty must be finite and in [1e-6, 1e6]", RAD_E_INVAL);
    /* DRY requires a non-negative finite multiplier (0 turns it off); when active, dry_base must
     * be finite in [1, 1e6] and dry_allowed_length >= 1 (the kernels read < 1 as 2; refused rather
     * than rewritten). */
    if (!(sp.dry_multiplier >= 0.0f) || !std::isfinite(sp.dry_multiplier))
        return refuse("dry_multiplier must be finite and >= 0", RAD_E_INVAL);
    const bool dry_active = sp.dry_multiplier > 0.0f && sp.dry_penalty_last_n != 0;
    if (dry_active) {
        if (!std::isfinite(sp.dry_base) || !(sp.dry_base >= 1.0f && sp.dry_base <= 1e6f))
            return refuse("dry_base must be finite and in [1, 1e6]", RAD_E_INVAL);
        if (sp.dry_allowed_length < 1)
            return refuse("dry_allowed_length must be >= 1", RAD_E_INVAL);
    }
    /* The n-gram ban: an n-gram shorter than 2 is a single-token ban, which the reference defines
     * (an empty prefix) and this chain implements, so 1 is accepted. A negative n or window has no
     * meaning; window 0 is the whole staged history. */
    if (sp.ngram_ban_n < 0)  return refuse("ngram_ban_n is negative", RAD_E_INVAL);
    if (sp.ngram_window < 0)
        return refuse("ngram_window is negative (0 searches the whole history)", RAD_E_INVAL);
    if (sp.thinking_min_tokens < 0)
        return refuse("thinking_min_tokens is negative", RAD_E_INVAL);
    if (sp.thinking_budget < -1)
        return refuse("thinking_budget is below -1", RAD_E_INVAL);
    if (sp.thinking_budget >= 0 && sp.thinking_min_tokens > sp.thinking_budget)
        return refuse("thinking_min_tokens is above thinking_budget", RAD_E_INVAL);
    if (sp.n_probs > RAD_MAX_LOGPROBS) {
        if (why) *why = "at most " + std::to_string(RAD_MAX_LOGPROBS) +
                        " logprobs alternatives may be asked for";
        return RAD_E_INVAL;
    }
    /* Each breaker is a full-vocabulary scan (see kDryMaxBreakers). Refused rather than truncated,
     * which would silently change the output. */
    if (dry_on(sp) && sp.dry_seq_breakers.size() > kDryMaxBreakers) {
        if (why)
            *why = "dry_sequence_breakers has " + std::to_string(sp.dry_seq_breakers.size()) +
                   " entries; at most " + std::to_string(kDryMaxBreakers) + " are accepted";
        return RAD_E_INVAL;
    }

    /* An unresolved sampler is a named refusal, never a silent skip. */
    auto need = [&](bool wanted, rad_op h, const char* n) -> const char* {
        return (wanted && !h) ? n : nullptr;
    };
    /* Under a split vocabulary, or when it asks for logprobs, a greedy request is staged as a
     * top-1 chain row (see build_step), so it needs the chain ops (temperature, top-k, pick)
     * rather than the argmax. run() issues the temperature stage only when some chain row has a
     * temperature other than 0 or 1, the two the stage leaves as they are. */
    const bool lp = sp.n_probs >= 0;
    const bool greedy_chain = sp.greedy() && (vocab_parallel() || lp);
    const char* missing = nullptr;
    if (!missing) missing = need(lp, op_logprobs_, "sample_logprobs");
    if (!missing) missing = need(sp.greedy() && !greedy_chain, op_argmax_, "sample_argmax");
    if (!missing) missing = need(!sp.greedy() || greedy_chain, op_temp_, "sample_temp");
    if (!missing) missing = need(!sp.greedy() || greedy_chain, op_pick_, "sample_pick");
    /* Every chain row needs top-k, whatever its top_k: it writes the candidate set the later
     * stages read. top_k = 0 means the whole candidate width (max_candidates). */
    if (!missing) missing = need(!sp.greedy() || greedy_chain, op_topk_, "sample_topk");
    if (!missing) missing = need(vocab_parallel() && (!sp.greedy() || greedy_chain),
                                 op_allgather_, "all_gather");
    if (!missing) missing = need(vocab_parallel() && (!sp.greedy() || greedy_chain),
                                 op_merge_, "sample_merge_topk");
    if (!missing) missing = need(sp.top_p < 1.0f, op_topp_, "sample_topp");
    if (!missing) missing = need(sp.min_p > 0.0f, op_minp_, "sample_minp");
    if (!missing) missing = need(sp.typical_p < 1.0f, op_typical_, "sample_typical");
    if (!missing) missing = need(sp.xtc_probability > 0.0f, op_xtc_, "sample_xtc");
    if (!missing) missing = need(!sp.greedy() && sp.temp_last, op_temp_late_,
                                 "sample_temp (over the candidates, for temperature last)");
    if (!missing) missing = need(dry_on(sp), op_dry_, "sample_dry");
    if (!missing) missing = need(ngram_ban_on(sp), op_ngram_ban_, "sample_ngram_ban");
    if (!missing) missing = need(!sp.grammar.empty() || sp.thinking_min_tokens > 0 ||
                                 sp.thinking_budget >= 0 || !sp.suppress_tokens.empty(),
                                 op_mask_, "sample_mask");
    if (!missing) missing = need(penalties_on(sp), op_penalties_, "sample_penalties");
    if (missing) {
        if (why) *why = std::string("no kernel resolved for '") + missing + "'";
        return RAD_E_NOKERNEL;
    }

    if (!sp.grammar.empty() && !vocab_)
        return refuse("a grammar was requested before the vocabulary was attached", RAD_E_STATE);

    /* Resolved here as well as in begin_request, so unsupported triggers are refused at
     * admission rather than cancelling the request on the scheduler thread. */
    if (!sp.grammar.empty() && (sp.grammar_lazy || !sp.grammar_triggers.empty())) {
        std::vector<std::string> words;
        std::vector<int32_t>     tokens;
        std::string              e;
        const int st = resolve_triggers(*vocab_, sp.grammar_triggers, &words, &tokens, &e);
        if (st < 0) {
            if (why) *why = e;
            return st;
        }
        if (sp.grammar_lazy && words.empty() && tokens.empty())
            return refuse(kLazyNoTrigger, RAD_E_INVAL);
    }

    /* Resolve and cache DRY sequence breakers on the admitting thread so begin_request on the
     * scheduler thread hits the vocabulary cache in O(1) across every TP rank. */
    if (dry_on(sp) && !sp.dry_seq_breakers.empty() && vocab_) {
        std::shared_ptr<const DryBreakers> resolved;
        const int st = dry_prepare_breakers_cached(*vocab_, sp.dry_seq_breakers, &resolved,
                                                   kDryBreakerMaxTail);
        if (st < 0) {
            if (why) *why = "a DRY sequence breaker could not be resolved against the vocabulary";
            return st;
        }
    }

    return RAD_OK;
}

int Sampler::begin_request(uint64_t req_id, const SamplingParams& sp, std::string* err) {
    SeqState st;

    if (!sp.grammar.empty()) {
        if (!vocab_) {
            if (err) *err = "no vocabulary attached";
            return RAD_E_STATE;
        }
        GrammarSpec spec;
        spec.kind = GrammarKind::Gbnf;
        spec.text = sp.grammar;
        spec.root = "root";
        spec.lazy = sp.grammar_lazy;
        /* Only an eager grammar replays the generation prompt prefix: its root describes the
         * whole assistant turn, which opens with text already in the prompt. A lazy grammar's
         * root starts at its trigger (e.g. `<tool_call>`) and would fail on that prefix. */
        spec.prefix = sp.grammar_lazy ? std::string() : sp.grammar_prefix;
        spec.program = sp.grammar_program;
        RAD_TRY(resolve_triggers(*vocab_, sp.grammar_triggers, &spec.trigger_words,
                                 &spec.trigger_tokens, err));
        RAD_TRY(grammar_create(spec, *vocab_, &st.grammar, err));
    }

    /* Breakers are optional; DRY runs without them, as llama.cpp's does. They only cap how far
     * back a repeat is counted and exempt whole-breaker tokens. */
    if (dry_on(sp) && !sp.dry_seq_breakers.empty()) {
        if (!vocab_) {
            if (err) *err = "DRY needs a vocabulary to resolve its sequence breakers";
            return RAD_E_STATE;
        }
        /* Cached on vocab_->dry_cache across requests and TP ranks, warmed at admission. */
        const int s = dry_prepare_breakers_cached(*vocab_, sp.dry_seq_breakers, &st.dry,
                                                  kDryBreakerMaxTail);
        if (s < 0) {
            if (err) *err = "a DRY sequence breaker could not be resolved against the vocabulary";
            return s;
        }
    }

    st.think.start(sp.reasoning);
    st.gate = st.grammar && sp.grammar_lazy && sp.grammar_after_reasoning && sp.reasoning.known();
    st.span = sp.reasoning;
    st.gthink.start(sp.reasoning);
    seqs_[req_id] = std::move(st);
    return RAD_OK;
}

void Sampler::end_request(uint64_t req_id) { seqs_.erase(req_id); }
bool Sampler::has_request(uint64_t req_id) const { return seqs_.find(req_id) != seqs_.end(); }

std::vector<uint64_t> Sampler::take_failed() {
    std::vector<uint64_t> v;
    v.swap(failed_);
    return v;
}

/* Whether `token`, read after `c`, is reasoning a gated lazy grammar does not see: inside the
 * block, its opener or its close. Advances `c`. */
static bool reasoning_token(ReasoningCount& c, const ReasoningSpan& s, int32_t token) {
    const bool before = c.inside();
    c.push(s, token);
    return before || c.inside() || c.opening();
}

int Sampler::accept_token(uint64_t req_id, int32_t token) {
    auto it = seqs_.find(req_id);
    if (it == seqs_.end()) return RAD_OK;      /* no grammar, nothing to advance */
    if (!it->second.grammar) return RAD_OK;
    SeqState& sq = it->second;
    if (sq.gate && reasoning_token(sq.gthink, sq.span, token) && !sq.grammar->constrains())
        return RAD_OK;
    /* Timed at Debug, like build_step: runs once per accepted token per rank on the step thread,
     * so it is wall time on every constrained token. */
    if ((int)log_level() < (int)Log::Debug) return it->second.grammar->accept_token(token);
    const auto t0 = std::chrono::steady_clock::now();
    const int s = it->second.grammar->accept_token(token);
    accept_us_ += std::chrono::duration<double, std::micro>(
                      std::chrono::steady_clock::now() - t0).count();
    if (++accept_n_ == 256) {
        RAD_DEBUG("sampler: grammar accept_token %.3f ms mean over 256", accept_us_ / 256000.0);
        accept_us_ = 0; accept_n_ = 0;
    }
    return s;
}

/* A constraining grammar does not rule out speculation: build_step masks draft position i
 * against the state after drafts 0..i-1 (on a tree, after row i's ancestors) and then rewinds.
 * Only a backend that cannot rewind is refused. */
bool Sampler::allows_speculation(uint64_t req_id) const {
    auto it = seqs_.find(req_id);
    if (it == seqs_.end() || !it->second.grammar) return true;
    return !it->second.grammar->constrains() || it->second.grammar->can_speculate();
}

bool Sampler::speculation_fixed(uint64_t req_id) const {
    auto it = seqs_.find(req_id);
    return it != seqs_.end() && (!it->second.grammar || it->second.grammar->can_speculate());
}

/* ================================================================== the step path */

/* Every state must name this request and its own round: one from another request or round would
 * couple against a Q this step never drew. */
int Sampler::set_mtp_couple(uint64_t req_id, const RadMtpCoupleState* states, int n) {
    if (!couple_ || n < 0 || n > RAD_MTP_COUPLE_MAX_ROUNDS || (n && !states)) return RAD_E_STATE;
    const auto it = seqs_.find(req_id);
    if (it == seqs_.end()) return RAD_E_NOTFOUND;
    for (int i = 0; i < n; ++i)
        if (states[i].draw.seq != req_id || states[i].round != i + 1) return RAD_E_STATE;
    SeqState& s = it->second;
    for (int i = 0; i < n; ++i) s.couple[i] = states[i];
    s.couple_n = n;
    return RAD_OK;
}

int Sampler::build_step(const std::vector<Request*>& reqs, int64_t step) {
    if (!declared_) return RAD_E_STATE;

    const auto t_build = std::chrono::steady_clock::now();
    const int64_t cap = rows_for(cfg_);
    n_seq_ = 0;
    any_brk_ = false;
    any_late_ = false;
    any_ngram_ = false;
    any_ngram_wl_ = false;
    any_couple_ = false;
    cur_stage_ = params_stage_;
    short_.issued = false;
    lp_count_ = 0;
    /* The evidence snapshot this build owns; build_greedy never touches it. */
    couple_build_.step = step;
    couple_build_.rows = 0;
    couple_build_.seqs.clear();

    /* DRY's host half for one row whose history `h[0, take)` is staged. Over the window the
     * kernel uses (the tail of the row, `dry_penalty_last_n` long when positive) it computes the
     * repeat limit from the most recent breaker (llama.cpp's step 1) and marks whole-breaker
     * tokens, which are never penalised.
     *
     * Returns false when a breaker closer to the end than `allowed_length` rules DRY out for the
     * row. A row without breakers still gets zero marks, because the plane is shared by the
     * batch. */
    auto stage_dry = [&](DeviceSampleParams& p, const int32_t* h, int64_t take,
                         const DryBreakers* brk, int64_t row) -> bool {
        const int64_t last_n  = p.dry_penalty_last_n;
        const int64_t win     = last_n > 0 ? std::min<int64_t>(take, last_n) : take;
        const int64_t w0      = take - win;
        const int32_t allowed = p.dry_allowed_length > 0 ? p.dry_allowed_length : 2;
        uint8_t* f = brk_stage_ + row * cfg_.max_hist + w0;
        if (!brk) {
            std::memset(f, 0, (size_t)win);
            return true;
        }
        if (win <= allowed) return true;     /* the kernel takes its own early out */
        const int rep = dry_rep_limit(*brk, h + w0, (int)win);
        if (rep < allowed) return false;
        p.dry_rep_limit = rep < win ? rep : 0;
        /* Marked from the indexed bitset when there is one (dry_prepare_breakers built it);
         * is_single answers the same from the map for a set filled by hand. */
        if (!brk->singles.empty())
            simd::bitmap_marks(f, h + w0, (size_t)win, brk->singles.data(),
                               brk->singles.size());
        else
            for (int64_t i = 0; i < win; ++i) f[i] = brk->is_single(h[w0 + i]) ? 1 : 0;
        any_brk_ = true;
        return true;
    };

    for (Request* r : reqs) {
        if (!r) continue;
        const SamplingParams& sp = r->sp;
        const int n_pos = r->n_draft + 1;

        if (n_pos > 1 && !allows_speculation(r->id)) {
            RAD_ERR("sampler: request %llu has %d draft tokens and a constraining grammar that "
                    "cannot snapshot its state; the scheduler must decode it a token at a time "
                    "(allows_speculation)", (unsigned long long)r->id, r->n_draft);
            return RAD_E_UNSUPPORTED;
        }

        if (n_seq_ + n_pos > cap) {
            RAD_ERR("sampler: %lld sampled positions exceeds the %lld the arena was sized for",
                    (long long)(n_seq_ + n_pos), (long long)cap);
            return RAD_E_FULL;
        }

        const int64_t n_prompt = (int64_t)r->prompt.size();
        const int64_t n_out    = (int64_t)r->output.size();
        const int64_t n_total  = n_prompt + n_out;
        const bool    pen      = penalties_on(sp);
        const bool    dry      = dry_on(sp);
        const bool    ngram    = ngram_ban_on(sp);

        auto it = seqs_.find(r->id);
        SeqState* st = it == seqs_.end() ? nullptr : &it->second;
        const DryBreakers* brk = st && st->dry && !st->dry->empty() ? st->dry.get() : nullptr;

        /* The window is walked, then rewound: position k is masked against the state after
         * accepting drafts 0..k-1. The push happens even when the grammar is not yet
         * constraining, because a draft can fire a lazy grammar's trigger mid-window.
         *
         * `dead` is not a failure: a draft the grammar forbids will be rejected at verification
         * and every later position discarded, so masking stops for the rest of the window. */
        GrammarBackend* gr = st && st->grammar ? st->grammar.get() : nullptr;
        /* A tree (rad_drafter_tree) is walked per row instead: row k's prefix is its ancestors,
         * not drafts 0..k-1, so each row pushes the committed state, advances over its own path,
         * is masked, and rolls back. A refused ancestor kills that row only: verification never
         * reaches it, while a sibling's path may still be admissible. */
        const int32_t* tpar = r->draft_parent;
        const bool walk = gr && n_pos > 1 && !tpar;
        const bool walk_tree = gr && n_pos > 1 && tpar;
        if (walk) RAD_TRY(gr->push_state());
        bool dead = false;
        ReasoningCount gwalk = st ? st->gthink : ReasoningCount{};

        /* The reasoning budget is walked over the window like the grammar: position k is
         * judged by the committed reply plus drafts 0..k-1. */
        const bool bounded = st && (sp.thinking_min_tokens > 0 || sp.thinking_budget >= 0) &&
                             sp.reasoning.known();
        ReasoningCount think;
        if (bounded) {
            if (st->think_seen > (size_t)n_out) {
                st->think.start(sp.reasoning);
                st->think_seen = 0;
            }
            for (; st->think_seen < (size_t)n_out; ++st->think_seen)
                st->think.push(sp.reasoning, r->output[st->think_seen]);
            think = st->think;
        }
        const ReasoningCount think0 = think;
        /* --draft-verify block: the chain rows bound from round 1 on, consecutively, are one block
         * (abi/rad_spechub.h); each carries the block's length in `blk` so the verify's round-1
         * row decides them together. */
        int64_t blk_row0 = -1;
        int     blk_len = 0;

        for (int k = 0; k < n_pos; ++k) {
            /* Row k's drafts before it: 0..k-1 on a chain, its ancestors (root first) on a tree. */
            int32_t anc[RAD_SCHED_MAX_SPEC];
            int32_t dk = 0;
            if (tpar) {
                int32_t chain[RAD_SCHED_MAX_SPEC];
                for (int32_t j = k; j > 0 && dk < RAD_SCHED_MAX_SPEC;) {
                    chain[dk++] = j;
                    int32_t pj = tpar[j - 1];
                    j = (pj < 0 || pj >= j) ? j - 1 : pj;
                }
                for (int32_t t = 0; t < dk; ++t) anc[t] = r->draft[chain[dk - 1 - t] - 1];
            } else {
                for (; dk < k; ++dk) anc[dk] = r->draft[dk];
            }
            /* A gated lazy grammar is offered the drafts as accept_token offers tokens: none of
             * the reasoning, while it waits for its trigger. */
            if (walk && k > 0 && !dead &&
                !(st->gate && reasoning_token(gwalk, st->span, r->draft[k - 1]) &&
                  !gr->constrains()) &&
                gr->accept_token(r->draft[k - 1]) < 0)
                dead = true;
            bool row_dead = false;   /* a tree row whose path the grammar refuses */
            bool pushed   = false;
            if (walk_tree && dk > 0 && !dead) {
                RAD_TRY(gr->push_state());
                pushed = true;
                ReasoningCount gk = st->gthink;
                for (int32_t t = 0; t < dk && !row_dead; ++t) {
                    if (st->gate && reasoning_token(gk, st->span, anc[t]) && !gr->constrains())
                        continue;
                    row_dead = gr->accept_token(anc[t]) < 0;
                }
            }
            if (bounded && tpar) {
                think = think0;
                for (int32_t t = 0; t < dk; ++t) think.push(sp.reasoning, anc[t]);
            } else if (bounded && k > 0) {
                think.push(sp.reasoning, r->draft[k - 1]);
            }
            const int64_t row = n_seq_++;
            /* The traversal verify's tree: this row's parent row in the step (-1 for the
             * request's first row) and its own draft token. A chain's row k hangs off row k - 1. */
            if (trav_) {
                int32_t pk = -1;
                if (k > 0) {
                    pk = k - 1;
                    if (tpar) { const int32_t pj = tpar[k - 1]; if (pj >= 0 && pj < k) pk = pj; }
                }
                trav_stage_[2 * row]     = pk < 0 ? -1 : (int32_t)(row - k + pk);
                trav_stage_[2 * row + 1] = k > 0 && r->draft ? r->draft[k - 1] : 0;
            }
            /* Row k verifies draft k against the state its round left. A row with no bound state
             * (the bonus row, a greedy row, an uncoupled step) gets a zeroed one, and the verify
             * leaves the pick's token alone. */
            if (couple_) {
                couple_stage_[row] = RadMtpCoupleState{};
                /* A suffix or hybrid prompt-lookup chain (Request::draft_suffix / draft_ngram) was
                 * not drawn from the head's law: no row of it binds a state, so each is the
                 * target's plain draw. */
                if (st && !sp.greedy() && r->draft && !r->draft_suffix &&
                    !r->draft_ngram && k + 1 < n_pos && k < st->couple_n) {
                    const RadMtpCoupleState& c = st->couple[k];
                    /* Same request and seed, this row's round, position and proposed token
                     * (rad_mtp_couple_binds); anything else is a stale state from another step. */
                    if (rad_mtp_couple_binds(c, r->id, sp.seed, (uint64_t)n_out, k, r->draft[k],
                                             cfg_.n_vocab)) {
                        couple_stage_[row] = c;
                        couple_stage_[row].blk = 0;
                        couple_stage_[row].pad_ = 0;
                        if (cfg_.draft_verify_block && !tpar) {
                            if (k == 0) { blk_row0 = row; blk_len = 0; }
                            if (blk_row0 >= 0 && k == blk_len) {
                                ++blk_len;
                                for (int64_t j = blk_row0; j <= row; ++j) couple_stage_[j].blk = blk_len;
                            }
                        }
                        any_couple_ = true;
                        ++couple_build_.rows;
                        auto& q = couple_build_.seqs;
                        size_t j = 0;
                        while (j < q.size() && q[j].first != r->id) ++j;
                        if (j == q.size()) q.emplace_back(r->id, 1);
                        else               ++q[j].second;
                    }
                }
            }

            DeviceSampleParams& p = params_stage_[row];
            std::memset(&p, 0, sizeof p);

            p.seed = sp.seed;
            /* Output position: draft position k is token n_out + k, so its draw is the same with
             * or without speculation. On a tree it is the row's depth: siblings share a prefix
             * length, hence a coordinate, hence the target's draw there. */
            p.pos = (uint64_t)(n_out + dk);

            p.temp        = sp.temp;
            p.top_p       = sp.top_p;
            p.min_p       = sp.min_p;
            p.typical_p   = sp.typical_p;
            p.rep_penalty = sp.rep_penalty;
            p.freq_penalty = sp.freq_penalty;
            p.pres_penalty = sp.pres_penalty;
            p.xtc_probability = sp.xtc_probability;
            p.xtc_threshold   = sp.xtc_threshold;
            p.dry_multiplier  = sp.dry_multiplier;
            p.dry_base        = sp.dry_base;
            p.top_k              = sp.top_k;
            p.penalty_last_n     = sp.penalty_last_n;
            p.dry_allowed_length = sp.dry_allowed_length;
            p.dry_penalty_last_n = sp.dry_penalty_last_n;
            p.mask_row = -1;

            /* The n-gram ban's pair, staged for every row so a row that turns it off cannot inherit
             * its predecessor's values. */
            ngram_stage_[2 * row]     = (int32_t)sp.ngram_ban_n;
            ngram_stage_[2 * row + 1] = (int32_t)sp.ngram_window;

            /* The ban's whitelist, cut to this rank's shard like the grammar mask (shard_mask):
             * global ids outside it exempt nothing here. Every row that runs the ban gets its
             * words freshly written -- the plane is uploaded whole with the ban, so a row must
             * never read another request's stale exemptions. */
            if (ngram) {
                uint32_t* w = ngram_wl_stage_ + row * mask_words_;
                std::memset(w, 0, (size_t)mask_words_ * 4);
                for (int32_t id : sp.ngram_whitelist) {
                    const int64_t at = (int64_t)id - cfg_.vocab_off;
                    if (at < 0 || at >= cfg_.n_vocab_local) continue;
                    w[at >> 5] |= 1u << (uint32_t)(at & 31);
                    any_ngram_wl_ = true;
                }
            }

            /* Greedy over a split vocabulary is a top-1 chain row, not an argmax: sample_argmax
             * writes a column of this rank's shard, not a token id. Top-k plus the merge produce
             * global ids, and the pick over one candidate is deterministic. A greedy row asking
             * for logprobs is staged the same way, because logprobs_for reads the drawn value
             * from the candidate plane; the argmax and top-k share a tie rule, so the token is
             * unchanged.
             *
             * Such a row does not carry RAD_SP_GREEDY: candidate stages skip flagged rows, so the
             * pick does not overwrite the argmax's token. */
            const bool want_lp = sp.n_probs >= 0;
            if (sp.greedy()) {
                if (vocab_parallel() || want_lp) { p.top_k = 1; p.temp = 1.0f; }
                else                             p.flags |= RAD_SP_GREEDY;
            }
            if (want_lp) p.flags |= RAD_SP_LOGPROBS;
            if (sp.xtc_probability > 0.0f) p.flags |= RAD_SP_XTC;
            /* Temperature last: the row's temperature goes in the late row and 1 (skipped) in the
             * early one; otherwise the reverse. Every row gets a late row, because the late stage
             * is issued over the whole batch. */
            const bool late = sp.temp_last && !sp.greedy() && sp.temp != 1.0f;
            DeviceSampleParams& lp = late_stage_[row];
            lp = p;
            lp.temp = late ? sp.temp : 1.0f;
            if (late) {
                p.temp = 1.0f;
                any_late_ = true;
            }

            /* History for the penalties, DRY and the n-gram ban, staged only for rows that run one
             * of them: prompt, output so far and, at draft position k, the k drafts before it (they
             * are emitted only if accepted, as one token at a time). Oldest first, truncated to
             * max_hist; penalty_last_n still decides how much counts. Each row owns its row of the
             * plane, so hist_off stays 0. The n-gram ban's own window is `ngram_window`, applied to
             * this span, so the reference's update order holds at a verify: position k sees the
             * drafts before it, as the processor would after emitting them. */
            if (pen || dry || ngram) {
                const int64_t len  = n_total + dk;
                const int64_t take = std::min<int64_t>(len, cfg_.max_hist);
                int32_t* h = hist_stage_ + row * cfg_.max_hist;
                /* The three sources are contiguous runs of one logical sequence, so the tail
                 * `take` long copies with at most three memcpys instead of branching per token. */
                {
                    int64_t i = 0, src = len - take;
                    auto seg = [&](const int32_t* p, int64_t base, int64_t end) {
                        if (src >= end || i >= take) return;
                        const int64_t n = std::min(end - src, take - i);
                        if (n > 0) {
                            std::memcpy(h + i, p + (src - base), (size_t)n * sizeof(int32_t));
                            i += n;
                            src += n;
                        }
                    };
                    seg(r->prompt.data(), 0, n_prompt);
                    seg(r->output.data(), n_prompt, n_total);
                    seg(anc, n_total, len);
                }
                p.hist_len = (int32_t)take;
                if (pen) p.flags |= RAD_SP_PENALTY;
                if (dry && stage_dry(p, h, take, brk, row)) p.flags |= RAD_SP_DRY;
                /* A row whose history is shorter than its n-gram has nothing to ban (the reference
                 * skips it too), so the op is issued only when some row has a full n-gram. */
                if (ngram && take >= sp.ngram_ban_n) any_ngram_ = true;
            }

            if (gr && !dead && !row_dead && gr->constrains()) {
                uint32_t* dst = mask_stage_ + row * mask_words_;
                int s;
                /* Mask cost, reported at Debug per 256 masks (mean and worst). It runs on the
                 * scheduler thread while the rank threads wait at the barrier. */
                const bool   inst = (int)log_level() >= (int)Log::Debug;
                const auto   t0   = std::chrono::steady_clock::now();
                /* Memo hits and computed masks are told apart by the grammar's walk counter, not
                 * by duration: a computed mask can be as fast as a memo hit on a large
                 * vocabulary. */
                const uint64_t w0 = inst ? gr->masks_walked() : 0;
                if (!vocab_parallel()) {
                    s = gr->fill_mask(dst, mask_words_);
                } else {
                    s = gr->fill_mask(mask_full_.data(), (int64_t)mask_full_.size());
                    if (s >= 0) shard_mask(dst);
                }
                if (inst) {
                    const double us = std::chrono::duration<double, std::micro>(
                                          std::chrono::steady_clock::now() - t0).count();
                    mask_us_ += us;
                    mask_worst_us_ = std::max(mask_worst_us_, us);
                    if (gr->masks_walked() != w0) { ++mask_slow_; mask_walk_us_ += us; }
                    else                            ++mask_fast_;
                    if (++mask_us_n_ == 256) {
                        /* Mean per computed mask is what a new state costs; the overall mean
                         * is dominated by memo hits. */
                        RAD_DEBUG("sampler: grammar mask %.2f ms mean, %.2f ms worst over 256; "
                                  "%lld memo hits, %lld computed at %.2f ms mean (%lld vocab, "
                                  "%lld words)",
                                  mask_us_ / 256000.0, mask_worst_us_ / 1000.0,
                                  (long long)mask_fast_, (long long)mask_slow_,
                                  mask_slow_ ? mask_walk_us_ / (1000.0 * (double)mask_slow_) : 0.0,
                                  (long long)cfg_.n_vocab, (long long)mask_words_);
                        mask_us_ = 0; mask_us_n_ = 0; mask_worst_us_ = 0;
                        mask_fast_ = 0; mask_slow_ = 0; mask_walk_us_ = 0.0;
                    }
                }
                if (s < 0 && k > 0) {
                    /* At a draft position this only means a draft is wrong; verification
                     * rejects at or before here, so stop masking the rest of the window. On a
                     * tree only this row's path is wrong; its siblings are masked on. */
                    if (!tpar) dead = true;
                } else if (s < 0) {
                    /* A dead grammar fails its request, not the step: an error status would stop
                     * the step loop for every client. The row stays unmasked, the remaining draft
                     * rows skip grammar work, and the engine cancels the request. */
                    RAD_WARN("sampler: request %llu has no admissible token under its grammar; "
                             "failing that request", (unsigned long long)r->id);
                    failed_.push_back(r->id);
                    dead = true;
                } else {
                    p.mask_row = (int32_t)row;
                    p.flags |= RAD_SP_MASK;
                    if ((int)log_level() >= (int)Log::Trace) {
                        /* Tokens the grammar allows on this rank. Zero is legal under sharding,
                         * when the admissible set lives on another rank. */
                        int64_t bits = 0;
                        for (int64_t w = 0; w < mask_words_; ++w)
                            bits += __builtin_popcount(dst[w]);
                        RAD_TRACE("sampler: req %llu row %lld mask allows %lld of %lld local "
                                  "tokens (vocab_off %lld)", (unsigned long long)r->id,
                                  (long long)row, (long long)bits,
                                  (long long)cfg_.n_vocab_local, (long long)cfg_.vocab_off);
                    }
                }
            }
            if (pushed) RAD_TRY(gr->rollback());   /* back to the committed state for the next row */

            if (bounded && think.inside()) {
                if (think.body < sp.thinking_min_tokens) {
                    if (sp.reasoning.n_close <= 1) {
                        suppress_token(p, row, sp.reasoning.close);
                    } else if (think.close_pos + 1 == sp.reasoning.n_close) {
                        suppress_token(p, row, sp.reasoning.close_seq[sp.reasoning.n_close - 1]);
                        if (sp.reasoning.close_alt_last >= 0)
                            suppress_token(p, row, sp.reasoning.close_alt_last);
                    }
                } else if (sp.thinking_budget >= 0 && think.body >= sp.thinking_budget) {
                    force_close(p, row, think.next_close(sp.reasoning));
                }
            }
            if (!sp.suppress_tokens.empty()) suppress(p, row, sp.suppress_tokens);

            if (want_lp) {
                /* Temperature the candidate value carries: early and late, each counted only
                 * where its kernel applies it (temp > 0 and not 1). Reuse LpRow slots to keep
                 * hist buffer capacities across steps. */
                auto t_of = [](float t) { return t > 0.0f && t != 1.0f ? t : 1.0f; };
                if (lp_count_ == lp_rows_.size()) lp_rows_.emplace_back();
                LpRow& L = lp_rows_[lp_count_++];
                L.row   = row;
                L.n_top = sp.n_probs;
                L.temp  = t_of(p.temp) * t_of(late_stage_[row].temp);
                L.p     = p;
                if (p.hist_len > 0) {
                    const int32_t* h = hist_stage_ + row * cfg_.max_hist;
                    L.hist.assign(h, h + p.hist_len);
                } else {
                    L.hist.clear();
                }
                L.dry = brk;
            }
        }

        /* Rewind the walk; accepted tokens are applied by accept_token after verification. */
        if (walk) RAD_TRY(gr->rollback());
    }

    /* Whole build time, which is what the rank threads wait for at the barrier. */
    if ((int)log_level() >= (int)Log::Debug) {
        build_us_ += std::chrono::duration<double, std::micro>(
                         std::chrono::steady_clock::now() - t_build).count();
        if (++build_n_ == 256) {
            RAD_DEBUG("sampler: build_step %.3f ms mean over 256 (%lld rows)",
                      build_us_ / 256000.0, (long long)n_seq_);
            build_us_ = 0; build_n_ = 0;
        }
    }
    return RAD_OK;
}

void Sampler::force_close(DeviceSampleParams& p, int64_t row, int32_t close) {
    if (close < 0) return;
    uint32_t* dst = mask_stage_ + row * mask_words_;
    const int64_t at = (int64_t)close - cfg_.vocab_off;
    const bool local = at >= 0 && at < cfg_.n_vocab_local;
    if (p.flags & RAD_SP_MASK) {
        /* Check the grammar's mask. Under a split vocabulary use mask_full_, since the close may
         * be another rank's column. */
        const bool admitted =
            vocab_parallel()
                ? close >= 0 && close < (int64_t)mask_full_.size() * 32 &&
                      (mask_full_[(size_t)(close >> 5)] >> (uint32_t)(close & 31)) & 1u
                : local && (dst[at >> 5] >> (uint32_t)(at & 31)) & 1u;
        if (!admitted) return;
    }
    /* One admissible token, on the rank that holds its column. Other ranks mask the whole row,
     * which the candidate merge reads as no candidates from them. */
    std::memset(dst, 0, (size_t)mask_words_ * 4);
    if (local) dst[at >> 5] |= 1u << (uint32_t)(at & 31);
    p.mask_row = (int32_t)row;
    p.flags |= RAD_SP_MASK;
}

void Sampler::suppress_token(DeviceSampleParams& p, int64_t row, int32_t id) {
    uint32_t* dst = mask_stage_ + row * mask_words_;
    if (!(p.flags & RAD_SP_MASK)) {
        std::memset(dst, 0xff, (size_t)mask_words_ * 4);
        p.mask_row = (int32_t)row;
        p.flags |= RAD_SP_MASK;
    }
    const int64_t at = (int64_t)id - cfg_.vocab_off;
    if (at >= 0 && at < cfg_.n_vocab_local) dst[at >> 5] &= ~(1u << (uint32_t)(at & 31));
}

void Sampler::suppress(DeviceSampleParams& p, int64_t row, const std::vector<int32_t>& ids) {
    for (int32_t id : ids) suppress_token(p, row, id);
}

int Sampler::build_greedy(int64_t n) {
    if (!declared_) return RAD_E_STATE;
    if (n < 0) return RAD_E_INVAL;
    const int64_t cap = rows_for(cfg_);
    if (n > cap) {
        RAD_ERR("sampler: %lld greedy rows exceeds the %lld the arena was sized for",
                (long long)n, (long long)cap);
        return RAD_E_FULL;
    }
    n_seq_ = n;
    any_brk_ = false;
    any_late_ = false;
    any_ngram_ = false;
    any_ngram_wl_ = false;
    any_couple_ = false;
    cur_stage_ = greedy_stage_;
    /* Nothing a step's build staged is written here: a drafter's pass is built right after the
     * step's chain was issued, whose uploads read the pinned staging only when the stream reaches
     * them, behind the step's forward. So the n-gram pairs stay untouched and the ban is gated on
     * any_ngram_, which this clears. */
    if (greedy_ready_) return RAD_OK;
    for (int64_t i = 0; i < cap; ++i) {
        DeviceSampleParams& p = greedy_stage_[i];
        std::memset(&p, 0, sizeof p);
        p.top_k    = 1;
        p.mask_row = -1;
        /* Over a split vocabulary a greedy row is an unflagged top-1 chain row (see
         * build_step). */
        p.flags    = vocab_parallel() ? 0 : RAD_SP_GREEDY;
    }
    greedy_ready_ = true;
    return RAD_OK;
}

int Sampler::run(RadCtx* c, rad_buf logits, rad_buf out_tokens) {
    if (!declared_) return RAD_E_STATE;
    if (!c || !logits || !out_tokens) return RAD_E_INVAL;
    if (n_seq_ == 0) return RAD_OK;

    const RadStream s = rad_stream(c);

    bool any_mask = false, any_greedy = false, any_chain = false;
    bool any_penalty = false, any_dry = false, any_xtc = false;
    bool any_topp = false, any_minp = false, any_typ = false, any_temp = false;
    int64_t hist_lo = n_seq_, hist_hi = 0;
    int64_t brk_lo  = n_seq_, brk_hi  = 0;
    int64_t mask_lo = n_seq_, mask_hi = 0;
    for (int64_t i = 0; i < n_seq_; ++i) {
        const DeviceSampleParams& p = cur_stage_[i];
        if (p.flags & RAD_SP_MASK) {
            any_mask = true;
            if (p.mask_row >= 0) {
                mask_lo = std::min<int64_t>(mask_lo, p.mask_row);
                mask_hi = std::max<int64_t>(mask_hi, (int64_t)p.mask_row + 1);
            }
        }
        any_penalty |= (p.flags & RAD_SP_PENALTY) != 0;
        if (p.flags & RAD_SP_DRY) {
            any_dry = true;
            if (p.hist_len > 0) {
                brk_lo = std::min(brk_lo, i);
                brk_hi = std::max(brk_hi, i + 1);
            }
        }
        if (p.hist_len > 0) {
            hist_lo = std::min(hist_lo, i);
            hist_hi = std::max(hist_hi, i + 1);
        }
        if (p.flags & RAD_SP_GREEDY) any_greedy = true;
        else {
            any_chain = true;
            /* sample_temp leaves a row at temperature <= 0 or exactly 1 as it is */
            any_temp |= p.temp > 0.0f && p.temp != 1.0f;
            /* The cuts only remove candidates, and a top-1 row has one: a greedy row over a split
             * vocabulary or asking for logprobs, and every row of a drafter's greedy pass. Every
             * cut keeps that lone candidate, and top_p/typical_p outside (0, 1) are no-ops, so
             * skip those launches when no non-top-1 row enables them. */
            if (p.top_k != 1) {
                any_topp |= p.top_p > 0.0f && p.top_p < 1.0f;
                any_minp |= p.min_p > 0.0f;
                any_typ  |= p.typical_p > 0.0f && p.typical_p < 1.0f;
                any_xtc  |= (p.flags & RAD_SP_XTC) != 0;
            }
        }
    }

    /* A greedy-flagged row under a split vocabulary is a staging bug (the argmax would return a
     * shard column), so it is refused. */
    if (any_greedy && vocab_parallel()) {
        RAD_ERR("sampler: a greedy-flagged row reached a split vocabulary, where the argmax "
                "returns a column of this rank's shard rather than a token id");
        return RAD_E_STATE;
    }

    /* The ban runs only for a build_step build in which some row's staged history holds a whole
     * n-gram (any_ngram_; build_greedy clears it). A shorter one bans nothing, however the op is
     * implemented, so neither the op nor its planes are issued for it. The pair plane is not
     * scanned for a row with a positive n: a drafter's greedy build leaves it as the step staged
     * it (see build_greedy). */
    const bool any_ngram = any_ngram_;

    /* Async copies on the compute stream, only of what some row reads. The mask is 19 KiB per
     * constrained sequence at a 151K vocab, which keeps a host-side grammar affordable
     * (spec §13). */
    RAD_TRY(rad_memcpy_async(rad_buf_ptr(c, buf_params_), cur_stage_,
                             n_seq_ * (int64_t)sizeof(DeviceSampleParams), s));
    /* Late rows only for a build_step build; build_greedy clears any_late_. */
    const bool late = any_late_;
    if (late)
        RAD_TRY(rad_memcpy_async(rad_buf_ptr(c, buf_params_late_), late_stage_,
                                 n_seq_ * (int64_t)sizeof(DeviceSampleParams), s));
    auto upload_rows = [&](rad_buf buf, const void* src, int64_t row_bytes,
                           int64_t lo, int64_t hi) -> int {
        if (lo >= hi) return RAD_OK;
        char* dst = (char*)rad_buf_ptr(c, buf);
        if (!dst) return RAD_E_STATE;
        const int64_t off = lo * row_bytes;
        return rad_memcpy_async(dst + off, (const char*)src + off, (hi - lo) * row_bytes, s);
    };
    if (any_penalty || any_dry || any_ngram)
        RAD_TRY(upload_rows(buf_hist_, hist_stage_, cfg_.max_hist * (int64_t)sizeof(int32_t),
                            hist_lo, hist_hi));
    const bool pass_brk = any_dry && any_brk_;
    if (pass_brk)
        RAD_TRY(upload_rows(buf_brk_, brk_stage_, cfg_.max_hist, brk_lo, brk_hi));
    /* The ban's whitelist rides with the ban, and only a row that runs the ban reads it. */
    const bool pass_wl = any_ngram && any_ngram_wl_;
    if (any_ngram)
        RAD_TRY(rad_memcpy_async(rad_buf_ptr(c, buf_ngram_), ngram_stage_,
                                 n_seq_ * 2 * (int64_t)sizeof(int32_t), s));
    if (pass_wl)
        RAD_TRY(rad_memcpy_async(rad_buf_ptr(c, buf_ngram_wl_), ngram_wl_stage_,
                                 n_seq_ * mask_words_ * 4, s));
    if (any_mask)
        RAD_TRY(upload_rows(buf_mask_, mask_stage_, mask_words_ * (int64_t)sizeof(uint32_t),
                            mask_lo, mask_hi));
    if (any_couple_)
        RAD_TRY(rad_memcpy_async(rad_buf_ptr(c, buf_couple_), couple_stage_,
                                 n_seq_ * (int64_t)sizeof(RadMtpCoupleState), s));
    if (any_couple_ && trav_)
        RAD_TRY(rad_memcpy_async(rad_buf_ptr(c, buf_trav_), trav_stage_,
                                 n_seq_ * 2 * (int64_t)sizeof(int32_t), s));

    const RadOperand o_logits = opd_rows(logits, n_seq_);
    const RadOperand o_params = opd_rows(buf_params_, n_seq_);
    const RadOperand o_hist = opd_rows(buf_hist_, n_seq_);
    const RadOperand o_brk = opd_rows(buf_brk_, n_seq_);
    const RadOperand o_ngram = opd_rows(buf_ngram_, n_seq_);
    const RadOperand o_ngram_wl = opd_rows(buf_ngram_wl_, n_seq_);
    const RadOperand o_mask = opd_rows(buf_mask_, n_seq_);
    const RadOperand o_ci = opd_rows(buf_cand_i_, n_seq_);
    const RadOperand o_cv = opd_rows(buf_cand_v_, n_seq_);
    const RadOperand o_tok = opd_rows(out_tokens, n_seq_);

    auto issue = [&](rad_op op, std::initializer_list<RadOperand> ops) -> int {
        /* On the stack, not in a vector: this runs for every sampler stage of every step and a
         * heap allocation each was pure overhead beside the launch. Sixteen covers every call
         * below (the widest is five operands); a wider one is refused, never truncated --
         * operands are positional, so dropping one would be silent numerical garbage. */
        if (ops.size() > 16) return RAD_E_INVAL;
        RadOperand v[16];
        std::memcpy(v, ops.begin(), ops.size() * sizeof(RadOperand));
        return rad_issue(c, op, v, (int)ops.size(), n_seq_);
    };

    /* The logprobs summary reads the raw logits, before any stage writes them in place. Only for
     * a build_step build with logprobs rows: a draft pass must not overwrite the summary rank 0
     * is about to copy back. */
    const bool lp = lp_count_ > 0 && cur_stage_ == params_stage_ && op_logprobs_;
    const RadOperand o_lp = opd_rows(buf_lp_, n_seq_);
    if (lp) {
        RAD_TRY(issue(op_logprobs_, { o_logits, o_params, o_lp }));
        if (vocab_parallel())
            RAD_TRY(issue(op_lp_gather_, { o_lp, opd_rows(buf_lp_g_, n_seq_) }));
    }

    /* Penalties act on raw logits. DRY gets the breaker marks only when some row has breakers;
     * absent means no token is exempt. */
    if (any_penalty) RAD_TRY(issue(op_penalties_, { o_logits, o_params, o_hist }));
    if (any_dry)
        RAD_TRY(issue(op_dry_, { o_logits, o_params, o_hist, pass_brk ? o_brk : opd_none() }));

    /* The windowed no-repeat-ngram ban (Unlimited-OCR's SlidingWindowNoRepeatNgramProcessor),
     * after the penalties and before every cut: a banned logit is -infinity for the greedy argmax
     * below as well as for the chain, which is the reference processor's effect on the
     * distribution. Off (the default) the op is not issued at all, so a request without it
     * samples exactly as before. */
    /* The whitelist operand is passed only when some staged row carries exemptions; absent
     * means nothing is exempt, the reference's empty whitelist and the bit-identical default. */
    if (any_ngram)
        RAD_TRY(issue(op_ngram_ban_, { o_logits, o_params, o_hist, o_ngram,
                                       pass_wl ? o_ngram_wl : opd_none() }));

    /* Greedy rows take the argmax after penalties and the mask. In a mixed batch both the argmax
     * and the chain run over the whole batch: the argmax writes every row, then the candidate
     * stages skip RAD_SP_GREEDY rows so the pick overwrites only chain rows. One extra logits
     * pass (~148 MiB at batch 256) beats up to 256 launches, one per parameter set. Under vocab
     * parallelism no row is flagged greedy (see build_step). */
    if (any_greedy) {
        if (any_mask) RAD_TRY(issue(op_mask_, { o_logits, o_params, o_mask }));
        RAD_TRY(issue(op_argmax_, { o_logits, o_params, o_tok }));
    }

    if (!any_chain) return RAD_OK;

    /* Only where some row is scaled: a greedy request under a split vocabulary (temperature 0)
     * and a T=1 request are left untouched, avoiding a full-vocabulary pass when none needs it. */
    if (any_temp) RAD_TRY(issue(op_temp_, { o_logits, o_params }));
    if (any_mask && !any_greedy)
        RAD_TRY(issue(op_mask_, { o_logits, o_params, o_mask }));

    // Each rank contributes at most top_k live entries. Make the collective
    // choice from the same staged request metadata on every rank. Keep the
    // full planes for unrestricted top-k, extra filters and logprob readback.
    const bool compact = has_compact_traversal() && cur_stage_ == params_stage_ &&
        any_couple_ && any_chain && !any_greedy && !any_mask && !any_penalty && !any_dry &&
        !any_ngram && !any_minp && !any_typ && !any_xtc && !late && lp_count_ == 0 &&
        compact_traversal(cur_stage_, n_seq_, couple_build_.rows, couple_build_.seqs.size());
    if (compact) {
        const auto& f = short_;
        const auto ci = opd_rows(f.ids, n_seq_), cv = opd_rows(f.vals, n_seq_);
        const auto pairs = opd_rows(f.pairs, n_seq_), all = opd_rows(f.gathered, n_seq_);
        RAD_TRY(issue(op_topk_, { o_logits, o_params, ci, cv, pairs }));
        RAD_TRY(issue(f.gather, { pairs, all }));
        RAD_TRY(issue(f.merge, { all, o_params, ci, cv }));
        if (any_topp) RAD_TRY(issue(f.topp, { ci, cv, o_params }));
        RAD_TRY(issue(f.pick, { ci, cv, o_params, o_tok }));
        RAD_TRY(issue(f.verify, { ci, cv, o_params, opd_rows(buf_couple_, n_seq_), o_tok,
                                  opd_rows(buf_trav_, n_seq_) }));
        short_.issued = true;
        couple_issued_step_ = couple_build_.step;
        return RAD_OK;
    }

    /* Top-k reduces the vocabulary to the candidate set the rest works on; under tensor parallel
     * it is per shard and the sets are merged below (spec §9). Always issued when the chain runs:
     * top_k = 0 means the full candidate width, and the transient candidate planes hold stale
     * bytes otherwise. */
    if (vocab_parallel()) {
        /* The fifth operand is the pair plane (global ids), which is what is gathered.
         * cand_idx/cand_val come back local and the merge overwrites both. */
        const RadOperand o_p = opd_rows(buf_pairs_, n_seq_);
        const RadOperand o_g = opd_rows(buf_gather_, n_seq_);
        RAD_TRY(issue(op_topk_,      { o_logits, o_params, o_ci, o_cv, o_p }));
        RAD_TRY(issue(op_allgather_, { o_p, o_g }));
        RAD_TRY(issue(op_merge_,     { o_g, o_params, o_ci, o_cv }));
    } else {
        /* No pair plane; passed as absent because the schema has five operands. */
        RAD_TRY(issue(op_topk_, { o_logits, o_params, o_ci, o_cv, opd_none() }));
    }

    if (any_topp) RAD_TRY(issue(op_topp_,    { o_ci, o_cv, o_params }));
    if (any_minp) RAD_TRY(issue(op_minp_,    { o_ci, o_cv, o_params }));
    if (any_typ)  RAD_TRY(issue(op_typical_, { o_ci, o_cv, o_params }));
    if (any_xtc)  RAD_TRY(issue(op_xtc_,     { o_ci, o_cv, o_params }));
    if (late)
        RAD_TRY(issue(op_temp_late_, { o_cv, opd_rows(buf_params_late_, n_seq_) }));

    RAD_TRY(issue(op_pick_, { o_ci, o_cv, o_params, o_tok }));
    /* After the pick, over the same plane: a coupled row replaces the pick's token and an unbound
     * row keeps it. The issued step is recorded for the evidence line. */
    if (any_couple_) {
        if (trav_)
            RAD_TRY(issue(op_trav_, { o_ci, o_cv, o_params, opd_rows(buf_couple_, n_seq_), o_tok,
                                      opd_rows(buf_trav_, n_seq_) }));
        else
            RAD_TRY(issue(op_couple_, { o_ci, o_cv, o_params, opd_rows(buf_couple_, n_seq_), o_tok }));
        couple_issued_step_ = couple_build_.step;
    }

    /* Copy the logprobs rows to the host behind the pick, on rank 0 only (collect_step asks
     * it): the summary and the candidate planes, which logprobs_for reads when the summary lacks
     * the token. Only rows from the first to the last that asked. */
    if (lp && cfg_.rank == 0) {
        lp_lo_ = lp_rows_[0].row;
        lp_hi_ = lp_rows_[lp_count_ - 1].row + 1;
        const int64_t w = lp_width() * (vocab_parallel() ? cfg_.world_size : 1);
        const int64_t nc = cfg_.max_candidates, n = lp_hi_ - lp_lo_;
        const char* sp = (const char*)rad_buf_ptr(c, vocab_parallel() ? buf_lp_g_ : buf_lp_);
        const char* ci = (const char*)rad_buf_ptr(c, buf_cand_i_);
        const char* cv = (const char*)rad_buf_ptr(c, buf_cand_v_);
        if (!sp || !ci || !cv) return RAD_E_STATE;
        RAD_TRY(rad_memcpy_async(lp_host_ + lp_lo_ * w, sp + lp_lo_ * w * 4, n * w * 4, s));
        RAD_TRY(rad_memcpy_async(lp_ci_host_ + lp_lo_ * nc, ci + lp_lo_ * nc * 4, n * nc * 4, s));
        RAD_TRY(rad_memcpy_async(lp_cv_host_ + lp_lo_ * nc, cv + lp_lo_ * nc * 4, n * nc * 4, s));
    }
    return RAD_OK;
}

/* ================================================================== logprobs */

float Sampler::raw_logit(const LpRow& L, int32_t token, float v) const {
    const DeviceSampleParams& p = L.p;
    double y = (double)v * (double)L.temp;
    /* DRY's penalty depends only on the token and the window, so the host reference recomputes
     * it on a single candidate at 0, which comes back as minus the penalty. */
    if (p.flags & RAD_SP_DRY) {
        static const DryBreakers kNone;
        CandidateSet s;
        s.c.push_back(Candidate{ token, 0.0f, 0.0f });
        DryParams dp;
        dp.multiplier     = p.dry_multiplier;
        dp.base           = p.dry_base;
        dp.allowed_length = p.dry_allowed_length > 0 ? p.dry_allowed_length : 2;
        dp.penalty_last_n = p.dry_penalty_last_n < 0 ? -1 : p.dry_penalty_last_n;
        host_dry(s, L.hist.data(), (int64_t)L.hist.size(), (int64_t)L.hist.size(), dp,
                 L.dry ? *L.dry : kNone);
        y -= (double)s.c[0].logit;
    }
    /* Penalties inverted: presence and frequency added back, then repetition undone on the
     * logit's side of zero (it never changes sign). Window: the tail of the staged history,
     * penalty_last_n long when positive. */
    if (p.flags & RAD_SP_PENALTY) {
        int64_t n = (int64_t)L.hist.size(), o = 0;
        if (p.penalty_last_n > 0 && n > p.penalty_last_n) { o = n - p.penalty_last_n; n = p.penalty_last_n; }
        const int64_t count = (int64_t)simd::count_eq_i32(
            n > 0 ? L.hist.data() + o : L.hist.data(), (size_t)std::max<int64_t>(n, 0), token);
        if (count > 0) {
            y += (double)count * p.freq_penalty + p.pres_penalty;
            y = y > 0.0 ? y * p.rep_penalty : y / p.rep_penalty;
        }
    }
    return (float)y;
}

int merge_logprob_rows(const float* st, int W, int k, double* log_z, int32_t* ids, float* vals,
                       int cap) {
    const int64_t w = 2 + 2 * (int64_t)k;
    auto live = [&](int r) {
        const float m = st[r * w], z = st[r * w + 1];
        return std::isfinite(m) && std::isfinite(z) && z > 0.0f;
    };
    double mx = -INFINITY;
    for (int r = 0; r < W; ++r)
        if (live(r)) mx = std::max(mx, (double)st[r * w]);
    double sum = 0.0;
    for (int r = 0; r < W; ++r)
        if (live(r)) sum += (double)st[r * w + 1] * std::exp((double)st[r * w] - mx);
    *log_z = sum > 0.0 ? mx + std::log(sum) : NAN;

    /* Stack buffer covers up to eight ranks of 21 pairs (168); more falls back to the heap.
     * Runs once per emitted token on collect_step's path. */
    struct Pair { float v; int32_t id; };
    Pair buf[256];
    std::vector<Pair> heap;
    Pair* top = buf;
    if ((int64_t)W * k > (int64_t)(sizeof buf / sizeof buf[0])) {
        heap.resize((size_t)W * (size_t)k);
        top = heap.data();
    }
    int m = 0;
    for (int r = 0; r < W; ++r) {
        if (!live(r)) continue;
        for (int j = 0; j < k; ++j) {
            const int32_t id = (int32_t)st[r * w + 2 + 2 * j];
            const float   v  = st[r * w + 3 + 2 * j];
            if (id >= 0 && std::isfinite(v)) top[m++] = Pair{ v, id };
        }
    }
    std::sort(top, top + m, [](const Pair& a, const Pair& b) {
        return a.v > b.v || (a.v == b.v && a.id < b.id);
    });
    const int n = std::min(cap, m);
    for (int j = 0; j < n; ++j) {
        ids[j]  = top[j].id;
        vals[j] = top[j].v;
    }
    return n;
}

int Sampler::logprobs_for(int64_t row, int32_t token, TokenLogprobs* out) const {
    if (!out || !lp_host_ || row < lp_lo_ || row >= lp_hi_) return RAD_E_STATE;
    const LpRow* L = nullptr;
    for (size_t i = 0; i < lp_count_; ++i)
        if (lp_rows_[i].row == row) { L = &lp_rows_[i]; break; }
    if (!L) return RAD_E_STATE;

    /* Merge every rank's shard summary. */
    const int W = vocab_parallel() ? cfg_.world_size : 1;
    double log_z = 0.0;
    int32_t ids[kLpK * 8];
    float   vals[kLpK * 8];
    const int n = merge_logprob_rows(lp_host_ + row * W * lp_width(), W, kLpK, &log_z, ids, vals,
                                     (int)(sizeof ids / sizeof ids[0]));
    /* No finite logit (NaN from the model, or all -inf) means no distribution to report. */
    if (!std::isfinite(log_z)) {
        RAD_WARN("sampler: row %lld has no finite logit; its logprobs cannot be computed",
                 (long long)row);
        out->token = -1;
        return RAD_E_INVAL;
    }

    out->token = token;
    out->n_top = std::min(L->n_top, n);
    for (int j = 0; j < out->n_top; ++j) {
        out->top_id[j] = ids[j];
        out->top_lp[j] = (float)((double)vals[j] - log_z);
    }

    /* The token's raw logit: exact if among the largest, else recovered from the value the pick
     * drew it at. */
    double own = NAN;
    for (int j = 0; j < n && std::isnan(own); ++j)
        if (ids[j] == token) own = (double)vals[j];
    if (std::isnan(own)) {
        const int64_t nc = cfg_.max_candidates;
        const int32_t* ci = lp_ci_host_ + row * nc;
        const float*   cv = lp_cv_host_ + row * nc;
        for (int64_t c = 0; c < nc && std::isnan(own); ++c)
            if (ci[c] == token) own = (double)raw_logit(*L, token, cv[c]);
    }
    if (!std::isfinite(own)) {
        RAD_WARN("sampler: row %lld sampled token %d, which has no finite logit on the candidate "
                 "plane it was drawn from; its logprobs cannot be computed", (long long)row, token);
        out->token = -1;
        return RAD_E_INVAL;
    }
    out->logprob = (float)(own - log_z);
    return RAD_OK;
}

}  /* namespace rad */
