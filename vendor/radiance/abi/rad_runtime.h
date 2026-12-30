/* rad_runtime.h -- the run phase. Ordinary C++ with one rule: it may only issue handles obtained
 * during declare. There is no capture discipline: the device backend records a pass's dispatch
 * packets at the queue as they are issued and replays them (core/device/aql.cpp,
 * core/runtime/ctx.h), so the step function needs no graph-safe form. See spec.md §3.2.
 */
#ifndef RAD_RUNTIME_H
#define RAD_RUNTIME_H

#include "rad_builder.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct RadCtx RadCtx;

/* ================================================================== the step batch */
/* Built once per step by the core and shared by every layer and KV group; rebuilding it per group
 * and per layer would make a large share of a decode step host work with the device idle (spec §8).
 *
 * Every pointer is device memory unless the field name says _h. The host mirrors give the
 * scheduler and the run phase the bounds without a device read. */
enum { RAD_PHASE_PREFILL = 0, RAD_PHASE_DECODE = 1, RAD_PHASE_MIXED = 2 };

/* ================================================================== KV streaming */
/* A streamed KV group keeps its whole context in pinned host memory and a ring of blocks on the
 * card (docs/KV-STREAMING.md). The step batch points every group that streams at this view, which
 * is fixed from bring-up (so a recorded pass replays a resolve); a resident group's is null.
 *
 * The mirror is laid out like the pool, layer by layer: layer l's row for block b is at
 * `host + l * host_layer_stride + b * block_bytes`. `res`, `slot_block`, `slot_state` and `ctl`
 * are device memory, read and rewritten by every resolve launch. */
typedef struct RadKVStream {
    /* The mirror: pinned host memory a kernel reads over the link in place, every layer, zeroed at
     * bring-up. */
    uint8_t* host;
    /* Residency, one slice a layer: `res` is block -> ring slot or -1 (layer l at `res + l *
     * blocks`), `slot_block` is slot -> block or -1, `slot_state` is [slots, 2]: the epoch of a
     * slot's last use and its CLOCK reference bit. Per layer, because the resolve copies one
     * layer's bytes. */
    int32_t* res;
    int32_t* slot_block;
    int32_t* slot_state;
    /* The group's control block: epoch, clock hand, the last launch's miss count, the overflow
     * latch and cumulative counters (docs/OPS.md "kv_resolve"). */
    int32_t* ctl;
    /* Bytes one block of one layer occupies: the mirror's row pitch and the ring's slot pitch. */
    int64_t  block_bytes;
    /* Bytes between one layer's mirror and the next. */
    int64_t  host_layer_stride;
    /* The ring's depth in blocks; a selection names block ids over the whole context. */
    int64_t  slots;
    /* The whole mirror's bytes, every layer. */
    int64_t  host_bytes;
    /* Covered-mode decode (docs/KV-STREAMING.md §3.10): 1 when this step's selection can name
     * only blocks whose bytes sit at their identity slot -- every table id below `slots`, with
     * the ring's identity intact since the last hand-off that restamped it -- so the resolve
     * may be skipped and `sel`'s block ids are already the slots the attention reads. */
    int64_t  covered;
} RadKVStream;

typedef struct RadKVGroupBatch {
    rad_kvgroup group;
    int32_t*    slot_mapping;    /* [n_tok] flat slot index per token, device */
    int32_t*    block_table;     /* [n_seq, max_blocks] device */
    int64_t     block_table_pitch;
    int32_t*    seqused;         /* [n_seq] context length in this group, device */
    int32_t*    state_index;     /* [n_seq, state_index_pitch] state slots per sequence, device */
    /* State slots per sequence: 1 unless the group's kernel asked for scratch beside the state.
     * A linear kernel serving speculation cannot commit the state until acceptance is known, so it
     * keeps the committed state in column 0 and replay scratch in the later columns. The engine
     * zeroes all of them at admission and otherwise does not look inside. Zero means 1. */
    int64_t     state_index_pitch;
    int64_t     block_size;
    int64_t     max_blocks;
    /* Null unless this group streams (RadKVStream). */
    const RadKVStream* stream;
    /* ABI 35: host mirror of seqused, kept through this batch for exact sliced-launch bounds. */
    const int32_t* seqused_h;
} RadKVGroupBatch;

typedef struct RadBatch {
    int      phase;              /* RAD_PHASE_* -- the run phase uses it to index bucket tables */
    int      step;               /* monotonic, for the heat engine and for logs */

    int64_t  n_tok;              /* total tokens across all sequences in this step */
    int64_t  n_seq;

    const int32_t* token_ids;    /* [n_tok] device */
    const int32_t* positions;    /* [n_tok] device */
    const int32_t* cu_seqlens;   /* [n_seq+1] device: sequence boundaries within this step */
    const int32_t* seq_ids;      /* [n_seq] device: engine-side sequence identity */
    /* [n_tok] device: the runtime LoRA adapter each token's row runs with, as a slot of the
     * adapter pools the core declared (docs/OPS.md, lora_shrink / lora_expand). A row whose slot is
     * < 0 or >= the pools' slot count S is a base row, which an adapter op leaves untouched. Every
     * row of a sequence carries its request's slot, fixed when the request was admitted, so a step
     * that mixes adapters and the base needs nothing else.
     *
     * Null on a step with no adapter row, so always when the engine serves no adapters (no --lora
     * and no --max-loras). The core issues the adapter ops itself, only when this is set; a block
     * with an adapter epilogue of its own reads it too. Like every array above it sits at one
     * address per rank for the engine's life and is rewritten every step, so a recorded pass
     * replays it. */
    const int32_t* lora_slot;

    /* The tokens the sampler wants logits for: indices into this step's tokens, [n_out].
     *
     * A prefill chunk computes hidden states for every token, but the sampler wants only each
     * sequence's last. The plugin issues gather_rows over these and runs the lm_head only on the
     * result (docs/OPS.md, "Vocabulary edges"); over all n_tok rows at max_tok 8192 and a 248K
     * vocab the logits buffer would be 8 GiB instead of 63 MiB.
     *
     * n_out is 0 for a chunk that finishes no sequence (the middle of a long prefill): no logits
     * are produced and the lm_head is not run. */
    int64_t        n_out;
    const int32_t* out_ids;            /* [n_out] device */

    const int32_t* q_lens;       /* [n_seq] device: query length this step */
    const int32_t* ctx_lens;     /* [n_seq] device: context length before this step */
    int32_t        max_q_len;    /* host-side bounds -- these select kernel bands */
    int32_t        max_ctx_len;

    int              n_kv_groups;
    const RadKVGroupBatch* kv;   /* [n_kv_groups] */

    /* Speculative window (spec §10). n_spec == 0 for an ordinary decode step. */
    int            n_spec;             /* draft tokens per sequence this step */
    const int32_t* num_accepted;       /* [n_seq] device, from the previous verify */
    /* [n_tok] device; null for a linear chain. A tree verify (rad_drafter_tree): -2 marks an
     * ordinary causal row; any other entry is a node of its sequence's verify block and names its
     * parent by row within the sequence's rows (cu_seqlens), -1 for the block's first row, every
     * parent before its child. Inside its block such a row attends to itself and its ancestors
     * only (docs/OPS.md, attn_paged_tree). */
    const int32_t* spec_parent;

    /* The draft pass. 0 is an ordinary step that runs the trunk; non-zero runs only the draft
     * head, and the sign gives the kind:
     *
     *    r < 0   a history pass: one row per token, gathered from the trunk step's rows
     *            (out_ids). The head attends to its own K and V, which nothing else writes (a
     *            prefill fills only the trunk's layers); this fills them for the positions the
     *            step just committed. When `n_draft_out` is non-zero the pass is also draft round
     *            1 and ends in the lm_head over the rows `draft_out_ids` names.
     *    r > 1   draft round r, one-based. One row per sequence, reading the head's output from
     *            the round before and ending in the lm_head; it samples the r-th draft. There is
     *            no pass with r == 1: the history pass carries that round.
     *
     * Zero is the ordinary step so that a zeroed RadBatch runs the model, the same reason
     * `num_accepted` is one-based (docs/OPS.md).
     *
     * On any draft pass `token_ids` is already shifted (the head at index i reads the token at
     * i + 1) by the batch builder, so no kernel or plugin applies the shift. Every other field
     * keeps its usual meaning. */
    int32_t        draft_pass;

    /* Linear-state checkpointing (spec §7.3): tokens at which the scheduler wants a checkpoint
     * written, already aligned to the checkpoint interval by the chunk split. */
    int            n_checkpoints;
    const int32_t* checkpoint_tok;     /* [n_checkpoints] device: index into this step's tokens */
    const int32_t* checkpoint_slot;    /* [n_checkpoints] device: destination snapshot slot */

    /* The decode / prefill split within a mixed step.
     *
     * Sequences [0, n_seq_decode) carry decode rows and the rest prefill chunks; the scheduler
     * orders every step that way. A block that treats the two differently issues over each as a
     * contiguous sub-range of the per-sequence arrays (`cu_seqlens + n_seq_decode`,
     * `state_index + n_seq_decode * pitch`, ...) with the token operands left at their base. This
     * works because cu_seqlens holds absolute row offsets, so a kernel reading cu[n] and cu[n+1]
     * finds the right rows in either sub-array.
     *
     * Without the split a mixed step is prefill-shaped for every sequence, so its decode rows
     * cannot verify a draft and produce one token instead of several; under interactive load many
     * steps are mixed.
     *
     * n_seq_decode == n_seq on a pure decode step and 0 on a pure prefill, so a block that does
     * not care can ignore these fields, and one that does needs no phase test. */
    int64_t n_seq_decode;
    /* The decode rows are tokens [0, n_tok_decode) and the prefill chunks the rest. A per-token
     * op cannot derive this, since each decode row is 1 + its own draft count. */
    int64_t n_tok_decode;
    /* The longest query in each half. max_q_len over a mixed step is the prefill chunk's, and
     * banding the decode half with it would give eight rows a thousand-row GEMM's band.
     *
     * The decode value is read by the GDN blocks and the fp8 gated attention's per-band issue
     * (rad_block_attn_gated_q.h), which also bands its prefill half on the prefill value; the
     * GDN prefill ops band on the step's total tokens, taken from their operands. */
    int32_t max_q_len_decode;
    int32_t max_q_len_prefill;

    /* Draft round 1, carried by the history pass: [n_draft_out] device, indices into this pass's
     * rows, one per drafting sequence, in the order the later rounds' rows take.
     *
     * Round 1 continues from the last committed position with the token the trunk chose after it.
     * The history pass already has a row with exactly those inputs: it covers every position the
     * verify step could have committed and repeats the last committed one past it
     * (core/sched/advance.h, ADV_HIST). So each drafting sequence's last history row is its
     * round-1 row, saving a separate pass; the pass ends in the lm_head over those rows, and the
     * head's wide state there is what round 2 continues from.
     *
     * 0 on a history pass that drafts nothing, and on every other pass. */
    int64_t        n_draft_out;
    const int32_t* draft_out_ids;

    /* The prompt after this step: `n_ahead` more tokens of the last sequence, stored in
     * `token_ids` right after its n_tok (the next prefill chunk); 0 on every other step (decode,
     * draft pass, a prefill's last chunk).
     *
     * Nothing is computed on them. They let an op that fetches per-token data from a slow tier
     * start the next step's reads during this one: the PLE gather reads its rows from the
     * container file, tens of thousands of random reads per chunk (docs/OPS.md, ngram_ids'
     * `ahead_ids` and embed_lookup_q's `ahead`). */
    int64_t        n_ahead;

    /* ================================================ multimodal (spec §11) */

    /* The rotary position of every token, which differs from `positions`. `positions` is a
     * token's index in its sequence (the KV slot, the QSA block and other bookkeeping count in
     * it). Qwen-VL style M-RoPE gives each token three components (temporal, height, width): a
     * text token has all three equal, an image token has the image's start in the first and its
     * row and column offsets in the others, and text after an image continues from the image's
     * largest component, so from the first image on the rotary position runs behind the index.
     *
     * [3, n_tok] device, component-major: plane c is rope_pos + c * n_tok. Plane 0 alone is a
     * valid one-component position for every token whose components agree, i.e. every token when
     * `rope_mixed` is 0, so a kernel reading one position per token can use plane 0 then.
     *
     * Null when the program declares no encoder; `positions` is then the rotary position. */
    const int32_t* rope_pos;
    /* Host-side: non-zero when some token on this pass has differing components (an image or
     * video span is present); a block with a one-component fast path must take the
     * multi-component path. */
    int32_t        rope_mixed;

    /* Rows that take an encoder's output in place of a token embedding: row i of `mm_embd`
     * replaces the embedding of this pass's token `mm_rows[i]`. The placeholder ids a media span
     * holds in `token_ids` are still real ids (a hashed n-gram embedding reads them).
     *
     * Rank 0 holds the rows and every other rank zeros, matching a vocabulary-sharded embedding
     * lookup where non-owning ranks contribute zero to the following reduction. So a plugin
     * overwrites its lookup output with these rows before that reduction, whether it is an
     * all-reduce or folded into the first layer's norm.
     *
     * On a pass that shifts its tokens (a draft history pass) the rows are shifted with them. 0
     * rows on every pass without media. */
    int64_t        n_mm_rows;
    const int32_t* mm_rows;            /* [n_mm_rows] device: index into this pass's tokens */
    const void*    mm_embd;            /* [n_mm_rows, n_embd] bf16 device */

    /* The encoder pass. Non-zero `enc` runs a declared encoder (rad_declare_encoder) and nothing
     * else: no token rows, no KV, no logits. Its value is that encoder's `modalities`
     * (RAD_MM_AUDIO, or the image/video mask), selecting between two declared encoders. Input is a
     * list of patches already resized, normalised and cut by the processor; output is the
     * encoder's declared `out` buffer, one row per `merge` patches, read back after the pass.
     *
     * An audio pass's patches are feature frames with 1-D coordinates: plane 0 the frame's index
     * in its clip, plane 1 whether it takes part in the convolution (1) or is staging the encoder
     * reads as zero (0), plane 2 the clip's real frames and plane 3 its staged ones. The zero
     * frames pad a clip staged whole to whole output rows, or, for a clip staged a second at a
     * time (Qwen3-ASR), align each second to whole rows.
     *
     * Patches are grouped into segments (one per image, one per temporal group of a video), and
     * attention runs within a segment. `enc_coord` gives each patch's place in its segment, which
     * is all a learned position table or a 2-D rotary embedding needs. */
    int32_t        enc;
    int64_t        enc_n_patch;
    const void*    enc_pixels;         /* [enc_n_patch, patch_dim] bf16 device */
    /* [4, enc_n_patch] device, component-major like rope_pos: row, column, the segment's height
     * and its width, all in patches. Planes 0 and 1 together are a [2, enc_n_patch] position. */
    const int32_t* enc_coord;
    int64_t        enc_n_seg;
    const int32_t* enc_cu;             /* [enc_n_seg + 1] device: segment boundaries in patches */
    int32_t        enc_max_seg;        /* host: the longest segment, which bands the attention */

    /* ================================================ image generation */

    /* A generator pass (rad_declare_generator): RAD_GEN_PASS_*, with `gen_b` its payload. 0 on
     * every step of a program that declared no generator. */
    int32_t                   gen;
    const struct RadGenBatch* gen_b;

    /* ================================================ audio generation */

    /* An audio generator's pass (rad_declare_audio_generator; `gen` is one of its
     * RAD_GEN_PASS_*): its payload. Null on every other step. */
    const struct RadAudioGenBatch* agen_b;

    /* ================================================ video generation */

    /* A video generator's pass (rad_declare_video_generator; `gen` is one of its
     * RAD_GEN_PASS_*): its payload. Null on every other step. */
    const struct RadVideoGenBatch* vgen_b;

    /* ---- appended in ABI 26 (control vectors) */
    /* Host-side: nonzero when some row of this pass takes the loaded control vector (its
     * `projection_on_rows` entry is 1). A projection skips a zero row anyway, so a block issues
     * no projection op when this is 0 and the pass is the one a deployment without a vector
     * runs. */
    int32_t control_vector;

    /* ---- appended in ABI 26 (per-segment encoder grids) */
    /* host: [enc_n_seg] each segment's grid in patches, the same values enc_coord planes 2 and 3
     * carry. A plugin that has to pick a geometry before it issues ops (a tower with one set of
     * position tables per grid) reads them here; they live as long as the pass. */
    const int32_t* enc_seg_h;
    const int32_t* enc_seg_w;

    /* ================================================ scored steps */

    /* Non-zero when every row the sampler wants is a scored row (a /v1/systemone question: the raw
     * logits at a few candidate ids, the sampled token discarded) and the program declared where
     * the core finds the hidden rows and the head (rad_declare_scores). The plugin then skips its
     * lm_head and leaves `rad_declare_scores`' hidden buffer holding the gathered, final-normed
     * rows; the core computes the candidates' logits itself. Zero on every other step, and always
     * for a program that declared no scores. Appended; an older plugin never sees it set. */
    int32_t score_only;

    /* ---- appended in ABI 32 (a request's words for the plugin) */
    /* Integer words a request hands the plugin whole (Request::plugin_words), for a head that
     * needs more of a request than its tokens: clef's joint schema head reads the prompt's
     * question and option spans and the option tokens (abi/rad_clef.h). Sequence s's words are
     * `plugin_words[plugin_cu[s] .. plugin_cu[s+1])`; a sequence with none has an empty range.
     * The engine writes the sequence's first sampled logits row of this step into word 0 of its
     * range, so the head can put its result beside that row's logits; the words after it are the
     * request's own. Carried only on the trunk step that samples a prompt's first token, so a
     * head runs once a request, when every prompt row has been computed.
     *
     * `plugin_words_h` and `plugin_cu_h` are the same words on the host, for a plugin that reads
     * counts before it issues; they live as long as the pass. All null, with `n_plugin_words`
     * 0, on a step no sequence of which carries words, and on every step of a program that
     * declared none (rad_declare_plugin_words). */
    int64_t        n_plugin_words;
    const int32_t* plugin_words;       /* [n_plugin_words] device */
    const int32_t* plugin_cu;          /* [n_seq + 1] device */
    const int32_t* plugin_words_h;
    const int32_t* plugin_cu_h;

    /* ---- appended in ABI 33 (the shape generator) */
    /* A shape generator's pass (rad_declare_shape_generator; `gen` is one of its
     * RAD_GEN_PASS_S*): its payload. Null on every other step. */
    const struct RadShapeGenBatch* sgen_b;

    /* ---- appended in ABI 34: host-side max seqused per entry of kv[], for an architecture's
     * optional recorded-pass geometry key. Null when the batch has no host summary. */
    const int32_t* kv_used_max_h;
    /* ABI 35: host mirror of positions, for a one-sequence prefill op whose exact KV bound is the
     * position immediately after its first query piece. Valid through the batch's issue pass. */
    const int32_t* positions_h;
    /* ---- appended in ABI 35 (runs read both ways) */
    /* The runs of a trunk pass whose rows attend to each other both ways
     * (RadEncoderDecl::bidirectional): a picture's or a video frame's placeholders inside one
     * sequence's chunk. The pass attends them causally like every other row; the plugin attends a
     * run's rows again without the causal bound, over the keys before `bidi_used` (the position
     * after the run's last token, counted as the window group's seqused is: from the first
     * position of its table), in place of that result. The scheduler ends no chunk inside such
     * a run, so its keys are this pass's or, after a prefix hit, the cache's; a run longer than any
     * step is cut where its chunk ends, and that chunk's rows see the run up to the cut.
     *
     * host: n_bidi and, per run, its first row in this pass, its rows and the index of its sequence
     * in the per-sequence arrays; device: [n_bidi] the keys a run's rows see. 0 runs on every other
     * pass. */
    int64_t        n_bidi;
    const int32_t* bidi_row;           /* host */
    const int32_t* bidi_n;             /* host */
    const int32_t* bidi_seq;           /* host */
    const int32_t* bidi_used;          /* device */
    /* ---- appended in ABI 36 (a block drafter's anchor row) */
    /* A block drafter's query pass (draft_pass 1): [n_seq] device, for each drafting sequence the
     * row of its last committed position in the context pass just run, whose rows are the verify
     * step's in order. -1 for a row the card did not position. A drafter that conditions on the
     * context state at the anchor (LiLiCorr) gathers it there; the query rows themselves sit past
     * that position. Null on every other pass. */
    const int32_t* anchor_rows;
    /* ---- appended in ABI 43 (a checkpoint inside the step) */
    /* A step of one prefill sequence (n_seq 1, no decode rows) whose linear-state checkpoint lies
     * inside it rather than at its end: host, the rows before the checkpoint (its position less
     * the sequence's context), 0 on every other step. Set only for a plugin that asked
     * (RadArchProbe::ckpt_snap_ok). Such a plugin runs its recurrence over [0, ckpt_cut) and
     * [ckpt_cut, n_tok) as two pieces -- each what a chunk of those rows computes -- and calls
     * rad_ckpt_snap for each stateful layer between them, so the snapshot is the state a chunk
     * ending at the checkpoint leaves, without a step of its own for the rows past it.
     * `ckpt_cu` is [3] device: {0, ckpt_cut, n_tok}, a piece's cu_seqlens at +0 and +1; null when
     * ckpt_cut is 0. */
    int32_t        ckpt_cut;
    const int32_t* ckpt_cu;
    /* ---- appended in ABI 44 (image-span rows) ---- */
    /* [n_tok] i32 device: 1 for a token inside an image span (every row of the span -- the aligner
     * row, image_start, image_end and image_newline), 0 for text. The MoE gate selects experts by
     * `bias_vl` on those rows and by `bias` elsewhere. Null on a step with no image span, and the
     * gate then runs its unmasked select. Trailing, so ABI 43's checkpoint fields stay put. */
    const int32_t* vl_mask;
    /* ---- appended in ABI 46 (auxiliary encoder features) ----
     * Same rows/order/width as mm_embd, but real data on EVERY rank: a decoder
     * adds these after a completed residual reduction, not before embedding AR.
     * Count is zero without such an encoder; pointers are null without media rows. */
    int32_t        n_mm_aux;
    const void*    mm_aux[RAD_ENCODER_MAX_AUX];
    /* ---- appended in ABI 49 (the image filter) */
    /* An image filter's pass (rad_declare_image_filter; `gen` is RAD_GEN_PASS_FILTER): its
     * payload. Null on every other step. */
    const struct RadFilterBatch* filt_b;

    /* ---- appended in ABI 51 (a language model that cross-attends over the item) ----
     * The per-sequence bounds of mm_embd's rows, [n_seq + 1] device, for an encoder that declared
     * `cross` (RadEncoderDecl::cross): sequence s's clip rows are [mm_cu[s], mm_cu[s + 1]), staged
     * whole on every step the sequence runs, so a cross-attention reaches all of them at every
     * position and a sequence with no item has an empty range. On such a step mm_rows is null --
     * the rows replace no token -- and n_mm_rows is the total. Null otherwise. */
    const int32_t* mm_cu;
} RadBatch;

/* What a generator pass carries beside the step batch's own fields, which keep their meanings:
 *
 *   COND     one sequence. `token_ids`, `positions` and `rope_pos` are its conditioning prompt, the
 *            encoder's input (`enc_*`) is the prompt's reference pictures and `mm_rows` the prompt
 *            rows the encoder's output rows replace, as on any media step. What is here lays out
 *            the generator's sequence over those rows and writes it into the KV group.
 *   DENOISE  one entry per (image, conditioning): `cu_seqlens` bounds each entry's latent rows,
 *            and the KV group's `block_table` and `seqused` name its conditioning's sequence.
 *   DECODE   one image.
 *
 * Every pointer is device memory unless the name ends in _h. */
typedef struct RadGenBatch {
    /* ---- COND */
    int64_t        rows;          /* the generator's rows for this sequence */
    /* Where each row comes from: >= 0 the prompt row of that index (the conditioning network's
     * output there), < 0 the reference latent row -(1 + src). [rows] */
    const int32_t* src;
    /* Rotary positions, three components a row. On a COND pass they are laid out segment by
     * segment: segment s's [3, length] component-major block starts at element 3 * seg_h[s], so a
     * segment's positions are one dense operand. On a DENOISE pass, [3, n_tok] component-major,
     * the latent rows'. */
    const int32_t* rope;
    /* The sequence in segments: rows [seg_h[s], seg_h[s+1]), each a picture (`seg_bidi_h` 1, its
     * rows attend to each other both ways) or a run of text (0, causal). A segment is never split
     * and attends to every segment before it. `seg` is the same offsets on the device; `seg_cu`
     * is [n_seg, 2], segment s's own cu_seqlens {0, length}, and `seg_start` [n_seg] its first
     * row -- the keys before it, which is its `seqused` when it is run on its own. */
    int64_t        n_seg;
    const int32_t* seg;
    const int32_t* seg_h;
    const int32_t* seg_bidi_h;
    const int32_t* seg_cu;
    const int32_t* seg_start;
    /* [rows] the KV slot each row is stored at. */
    const int32_t* slot_mapping;
    /* Pixels for the decoder's encoder: `n_px` blocks of `px` [*, pixel_channels] bf16 in
     * [-1, 1], block b at pixel px_h[3b], px_h[3b+1] high and px_h[3b+2] wide. These are the
     * reference pictures in prompt order and, with `inpaint`, a last block holding the picture
     * being repainted at the output size, whose latents go to the lanes below. */
    int64_t        n_px;
    const void*    px;
    const int32_t* px_h;
    /* [n_px, 2] each block's own cu_seqlens over its latent tokens: {0, (h / scale) (w / scale)}.
     */
    const int32_t* px_cu;
    int32_t        inpaint;
    /* [image tokens] f32: 1 where the image is repainted, 0 where the picture is kept. */
    const float*   inp_mask;
    /* The lanes this conditioning's images run in, which take the repainted picture's latents. */
    int64_t        n_lane;
    const int32_t* lane_h;

    /* ---- DENOISE, one value per entry ([n_seq]); on a COND pass `sigma` is one 0, the time
     * the conditioning is modulated at */
    const float*   sigma;         /* where the entry's latent is */
    const float*   sigma_next;    /* where this step takes it */
    const float*   cfg;           /* guidance: v = neg + cfg * (pos - neg); 1 without a pair */
    /* The entry holding this image's negative conditioning, or -1 for none; -2 marks an entry
     * that is one, whose rows serve another entry's step and which does not move its lane. */
    const int32_t* pair;
    const int32_t* lane;          /* the plugin's lane the image's latent lives in */
    const int32_t* lane_dh;       /* ... the same, host */
    /* RAD_GEN_F_*. */
    const int32_t* flags;
    /* [n_seq, 2] the image's noise seed, low word first. */
    const uint32_t* seed;

    /* ---- DECODE */
    int32_t        dec_lane;
    int32_t        dec_height, dec_width;    /* pixels */
    int32_t        dec_preview;              /* the lane's preview latent, not its state */

    /* ---- the joint layout (RAD_GEN_LAYOUT_JOINT_STEP)
     * COND: `branch` is 0 for the prompt and 1 for the negative prompt, and `n_lane` / `lane_h` /
     * `lane` name every lane the conditioning's images run in; the plugin keeps the
     * conditioning's row r for lane l at its own row (2 l + branch) cond_rows + r. The prompt's
     * last `n_pad` tokens are the padding, and `valid_cu` is {0, the tokens before it}. `rope_f`
     * is the conditioning's positions, [4, rows] f32 component-major.
     * DENOISE: each entry's rows are its conditioning and then its image's latent tokens, so
     * `cu_seqlens` bounds both together. `src` [n_tok] names a row's source: >= 0 the plugin's
     * conditioning row (as above), < 0 the image row -(1 + k) of the compact image order, in
     * which `img_cu` [n_seq + 1] bounds each entry's image and `img_rows` [n_img] is each image
     * row's place in the pass. `mode_cu` [3 n_seq + 1] cuts each entry into its text (padding
     * included), its reference pictures and its image: entry e's text is rows [mode_cu[3e],
     * mode_cu[3e + 1]), its pictures [mode_cu[3e + 1], mode_cu[3e + 2]), its image up to
     * mode_cu[3e + 3]. `rope_f` is [4, n_tok]. Everything sigma, cfg, pair, lane, flags and seed
     * say is per entry as for JOINT_GRID, and the lane ops read `img_cu`. */
    int32_t        branch;
    int32_t        n_pad;
    const int32_t* valid_cu;
    int64_t        n_img;
    const int32_t* img_cu;
    const int32_t* img_rows;
    const int32_t* mode_cu;
    const float*   rope_f;
    /* DENOISE: the rows again in mode-major order -- every entry's text, then every entry's
     * pictures, then every entry's image (the compact image order) -- for a model whose early
     * blocks run each mode on its own. `mode_rows` [n_tok] is each one's place in the pass,
     * `mode_src` [n_tok] its source as `src` names it, and `mode_rope_f` holds the positions mode
     * by mode, mode m's a dense [4, n_m] block at 4 times its start;
     * `n_mode_h` [3] counts each mode's rows, so mode m starts at the sum of the counts before
     * it, and `mode_ccu` [3, n_seq + 1] bounds each entry's rows of each mode from that start
     * (mode m's cu_seqlens at mode_ccu + m (n_seq + 1), each beginning at 0). */
    const int32_t* mode_rows;
    const int32_t* mode_src;
    const int32_t* mode_ccu;
    const int64_t* n_mode_h;
    const float*   mode_rope_f;

    /* ---- appended in ABI 25 (Anima, SDXL) */
    /* COND, for a generator that reads its prompt through a second tokenizer
     * (RadGeneratorDecl::aux_tokens): the user's prompt as that tokenizer encodes it, `n_aux` ids
     * on the device, and `aux_cu` {0, n_aux} on the device. 0 and null otherwise. */
    int64_t        n_aux;
    const int32_t* aux_ids;
    const int32_t* aux_cu;
    /* ---- a discrete-time denoiser (RadGeneratorDecl::train_steps), DENOISE, one value per
     * entry: the schedule's sigma before `sigma` (0 on an image's first step), `sigma` on the
     * model's trained clock (the nearest of its timesteps, as ComfyUI conditions it), the
     * request's sampler (RAD_GEN_SAMPLER_*) and the image's step, from 0. */
    const float*   sigma_prev;
    const float*   timestep;
    const int32_t* sampler;
    const int32_t* step;
    /* DENOISE: [n_seq, 2] each entry's image height and width in pixels, f32 (a model
     * conditioned on its size); `entry_h` [n_seq, 4] the same entries on the host: the
     * conditioning's rows (JOINT_STEP), the height and width in pixels, and the branch (0 the
     * prompt, 1 the negative prompt), for a plugin whose ops take an image's geometry from their
     * operands and so issue each entry on its own. */
    const float*   size_px;
    const int32_t* entry_h;
    /* COND: the pass's token ids on the host ([n_tok]), for a plugin whose issue depends on
     * where a window's end-of-text marker sits. */
    const int32_t* tokens_h;
    /* ---- appended in ABI 26 (Krea 2's rebalance) */
    /* COND: the request's RAD_GEN_COND_* options, 0 for none and on every other pass. Only
     * options the plugin declares (RadGeneratorDecl::cond_opts) are set. */
    int32_t        cond_opts;
    /* ---- appended for Krea 2 reference attention */
    /* DENOISE: one natural-log bias a sequence on target queries to reference keys.
     * Finite biases are in [-16, 16]; zero leaves dense attention unchanged.
     * The driver uses negative infinity internally to isolate outfill reference queries. */
    const float*   ref_log_bias;
    /* DENOISE: three timesteps a sequence, one per text/reference/target span.
     * Registered outfill leaves the source reference at timestep zero. */
    const float*   mode_sigma;
    /* ---- appended for the flow sampler's er_sde (Anima)
     * DENOISE: the schedule's sigma two steps back (`sigma_prev` is one step back; 0 on an
     * image's first two steps), for er_sde's third-order correction (`sigma_prev` serves the
     * second). Appended last, so no field above moves; a plugin compiled against a header without
     * it is still refused at load, by the layout fingerprint rather than the version
     * (rad_abi_layout.h) -- the append is safe because the mismatch is detected, not because
     * nothing changed. */
    const float*   sigma_prev2;
} RadGenBatch;

/* A request's conditioning options on a COND pass (RadGenBatch::cond_opts). */
enum {
    RAD_GEN_COND_REBALANCE = 1,  /* the conditioning at the plugin's fixed rebalance gains (the
                                  * request field `rebalance`; Krea 2: its text taps) */
    RAD_GEN_COND_INPAINT = 2,    /* a masked edit: the COND pass encodes the picture being
                                  * repainted, and DENOISE carries RAD_GEN_F_INPAINT. A plugin
                                  * declares it in RadGeneratorDecl::cond_opts to take masks.
                                  * Additive; RAD_ABI_VERSION does not move. */
    /* a picture starts the image (the request field `strength`): with RAD_GEN_COND_INPAINT's
     * picture encoded, the first DENOISE carries RAD_GEN_F_INIT. A plugin declares it in
     * RadGeneratorDecl::cond_opts when its randn_lanes takes that latent. Additive. */
    RAD_GEN_COND_INIT = 4,
    /* which of the plugin's rebalance presets, beside RAD_GEN_COND_REBALANCE: 0 its default
     * gains, Krea 2: 1 balanced, 2 detail, 3 subtle (arch/krea2). A plugin declares these bits in
     * RadGeneratorDecl::cond_opts when it has presets. */
    RAD_GEN_COND_REBALANCE_PRESET = 0xff00,
    RAD_GEN_COND_REBALANCE_PRESET_SHIFT = 8
};

/* An entry's flags on a DENOISE pass. */
enum {
    RAD_GEN_F_FIRST   = 1,   /* the image's first step: its latent is the noise its seed draws */
    RAD_GEN_F_INPAINT = 2,   /* repaint: after the step, the kept region goes back to the picture,
                              * noised to sigma_next with the image's own noise */
    RAD_GEN_F_PREVIEW = 4,   /* write the step's clean-latent estimate to the lane's preview */
    RAD_GEN_F_INIT    = 32   /* with FIRST: the latent is the repainted picture's, noised to
                              * sigma with the image's own noise, not the noise alone */
};

/* What an audio generator's pass carries beside the step batch's own fields (rad_builder.h,
 * RadAudioGenDecl, describes the passes):
 *
 *   PROMPT   an ordinary causal prefill: `token_ids`, `positions`, `cu_seqlens` and the KV group's
 *            slot mapping, block table and seqused, two sequences a lane (2i conditional, 2i + 1
 *            unconditional). A chunk of a longer prompt is the same with positions that start
 *            past zero.
 *   FRAME    one row a sequence, two sequences a lane, ordered as PROMPT's: the frame's embedding
 *            is the plugin's (it samples the frame first), so `token_ids` are zero; `positions`,
 *            the slot mapping and seqused place the row after its sequence's earlier ones.
 *   WINDOW   one entry per (window, branch): `cu_seqlens` bounds each entry's rows, `win_lead`
 *            rows of the plugin's own (RadAudioGenDecl::win_lead) and then the window's latent
 *            rows; positions count from 0 in each entry.
 *   VOCODE   one window, no rows.
 *
 * Every pointer is device memory unless the name ends in _h. */
typedef struct RadAudioGenBatch {
    /* ---- PROMPT and FRAME: the lanes of the pass's requests, in entry order */
    int64_t         n_lane;
    const int32_t*  lane;          /* [n_lane] */
    const int32_t*  lane_h;
    /* PROMPT: 1 where this pass holds the end of the lane's prompt, so the last rows' hidden
     * states are the ones the first frame is sampled from. [n_lane] */
    const int32_t*  last;
    const int32_t*  last_h;
    /* FRAME: the frame each lane makes, from 0; frames before RadAudioGenDecl::first_frame only
     * move the model past the prompt. [n_lane] */
    const int32_t*  frame;
    const int32_t*  frame_h;
    /* PROMPT, FRAME and WINDOW: each lane's (WINDOW: each entry's) request seed, [n, 2] low word
     * first. */
    const uint32_t* seed;
    /* PROMPT and FRAME, one value per entry ([n_seq]): the entry's row in a state of two rows a
     * lane, 2 lane + branch, and the entry's last row in the pass (a prompt chunk's, or a frame's
     * one row). */
    const int32_t*  slot;
    const int32_t*  last_row;
    /* PROMPT: each entry's rows already in the KV before this pass ([n_seq]), the prefix a chunk's
     * rows attend to beside their own. */
    const int32_t*  prefix;

    /* ---- WINDOW, one value per entry ([n_seq]) */
    const float*    t;             /* where the entry's latent is, in [0, 1) */
    const float*    t_next;        /* where this step takes it */
    const float*    cfg;           /* v = u + cfg (c - u); 1 without a pair. FRAME: each lane's
                                    * guidance, [n_lane] */
    /* The entry holding this window's unconditional branch, or -1 for none; -2 marks an entry
     * that is one, whose rows serve another entry's step and which does not move its lane. */
    const int32_t*  pair;
    const int32_t*  win_lane;      /* the lane the window's request runs in */
    const int32_t*  win_lane_h;
    /* RAD_AGEN_F_*, device and host. */
    const int32_t*  flags;
    const int32_t*  flags_h;
    /* The window: its index in the request, its first frame and its frames, host and device. */
    const int32_t*  win_index;
    const int32_t*  win_index_h;
    const int32_t*  win_frame0;
    const int32_t*  win_frame0_h;
    const int32_t*  win_frames;
    const int32_t*  win_frames_h;
    /* The latent rows apart from the lead rows: [n_seq + 1] offsets over them, and for each the
     * row of the pass it is (`lat_rows` of them). */
    int64_t         lat_rows;
    const int32_t*  lat_cu;
    const int32_t*  lat_cu_h;
    const int32_t*  lat_src;

    /* ---- VOCODE */
    int32_t         voc_lane;
    int32_t         voc_window;
    int32_t         voc_latents;   /* the window's latents */
    int32_t         voc_left;      /* latents at its start not played */
    int32_t         voc_right;     /* latents at its end not played (a chunk's lookahead) */

    /* VOCODE with RadAudioGenDecl::voc_chunk: the lane's first frame the pass reads, counted
     * from the first kept frame. 64 bits so that it starts past the struct's ABI 18 end. */
    int64_t         voc_frame0;

    /* ---- appended in ABI 27 (a frame head at the previous row, references) */
    /* FRAME, one value per entry ([n_seq]): the row before the frame's own row -- the one whose
     * hidden state the frame is sampled from -- as its KV slot, its position, and the context
     * through it (position + 1). A model whose frame head attends at that row (Fish Audio
     * drama-3's codebook tower, layers bound to the language model's full-attention group) issues
     * those layers there, before the language model runs at the frame's own row. */
    const int32_t*  prev_slot;
    const int32_t*  prev_pos;
    const int32_t*  prev_used;

    /* PROMPT of a request with references (RadAudioGenDecl::tmpl_ref; n_ref 0 without): its
     * clips' samples end to end (`ref_samples` f32 on the device, then -- ABI 50 -- ref_hop zeros,
     * so a reader may run up to a hop past the last clip's end), the clips' bounds in samples
     * ([n_ref + 1], each a whole number of RadAudioGenDecl::ref_hop), and for every row of the
     * pass the frame of the clips it is or -1 for a token row ([n_tok]), frames counted over the
     * clips in order, frame f the samples [f ref_hop, (f + 1) ref_hop). A frame's row stages
     * token 0; the plugin embeds the frame there instead. */
    int64_t         n_ref;
    int64_t         ref_samples;
    const float*    ref_audio;
    const int32_t*  ref_cu;
    const int32_t*  ref_cu_h;
    const int32_t*  ref_frame;
    const int32_t*  ref_frame_h;
    /* ABI 40: PROMPT branch boundaries on the host, [n_seq + 1], including unequal
     * reference-direction branches. Same rows as RadBatch::cu_seqlens on device. */
    const int32_t*  prompt_cu_h;
    /* ABI 50: each clip's own samples, its padding not counted ([n_ref], host). */
    const int32_t*  ref_len_h;
} RadAudioGenBatch;

/* A window entry's flags on a WINDOW pass. FIRST is RAD_GEN_F_FIRST's bit and the others are clear
 * of RAD_GEN_F_*'s, so one flags array serves the image generator's sampler ops as well. */
enum {
    RAD_AGEN_F_FIRST = 1,    /* the window's first step: its latent is the noise its seed draws and
                              * its conditioning is built from the request's frames */
    RAD_AGEN_F_LAST  = 8,    /* the window's last step: after it the latent is final */
    RAD_AGEN_F_JOIN  = 16    /* the window has a predecessor whose end it overlaps */
};

/* What a video generator's pass carries beside the step batch's own fields (rad_builder.h,
 * RadVideoGenDecl, describes the passes). Every pass is one request's, in lane `lane`:
 *
 *   VCOND    `token_ids`, `positions` and `cu_seqlens` are the prompt, one sequence of `n_tok`
 *            rows, attended causally, nothing paged.
 *   VSTEP    `n_tok` rows: the packed sequence, n_text + audio_channels n_audio + the video's
 *            patches. No token ids.
 *   ADECODE  no rows of the pass's own.
 *   VDECODE  `dec_rows` rows of the decoder's own (rad_arch_video_positions, RAD_VPOS_DECODE).
 *   VUPSCALE no rows of the pass's own: the lane's video latent from `geom_from` to `geom`.
 *   VENCODE  no rows of the pass's own: a picture's or a video's frames in `enc_pixels`.
 *   AENCODE  no rows of the pass's own: a soundtrack's samples in `enc_samples`.
 *
 * Every pointer is device memory unless the name ends in _h. */

typedef struct RadVideoGenBatch {
    int32_t         lane;
    RadVideoGeom    geom;          /* the request's geometry */
    /* The geometry again for ops that read it from an operand, i32 [RAD_VGEOM_N] (below). */
    const int32_t*  geom_d;
    /* The same lane, i32 [1], and 1 on a request's first step (0 otherwise), i32 [1]. */
    const int32_t*  lane_d;
    const int32_t*  first_d;
    /* i32: the packed sequence's segment boundaries, {0, n_text, n_text + audio rows, n_tok} --
     * text, soundtrack, video -- or rad_arch_video_pack's for a request with references; and i32
     * [4] {0, video rows, 0, audio rows}, the bounds of the lane's two latents counted from each
     * one's first row. */
    const int32_t*  seg_cu;
    const int32_t*  lat_cu;

    /* ---- VCOND: every step the request takes, the video's timestep and the soundtrack's */
    int32_t         n_steps;
    const float*    t_video;       /* [n_steps] */
    const float*    t_audio;       /* [n_steps] */

    /* ---- VSTEP */
    int32_t         step;          /* from 0; the first draws the lane's noise */
    /* f32 [16]: the video's timestep, sigma and next sigma, then the soundtrack's; from [6] the
     * res_multistep scalars of the video, then of the soundtrack (`sampler`, below).
     * For UniPC, the timestep is Wan's unnormalised integer timestep as f32.
     * Eight flow_unipc_step coefficients start at RAD_VIDEO_UNIPC_COEFF_OFFSET. */
    const float*    sched;
    const float*    pos;           /* f32 [3, n_tok]: RAD_VPOS_STEP */
    /* u32 [2, 2]: the video's noise seed and the soundtrack's, low word first (VSTEP, VUPSCALE and
     * VDECODE passes; a decoder that denoises draws from it). */
    const uint32_t* seed;

    /* ---- VDECODE */
    int32_t         chunk;         /* from 0, of n_chunks */
    int32_t         n_chunks;
    int64_t         dec_rows;      /* RAD_VPOS_DECODE */
    int32_t         n_frames_out;  /* frames the pass writes to frames_out */

    /* ---- ADECODE */
    int64_t         n_samples;     /* samples a channel the pass writes to audio_out */

    /* ---- VUPSCALE (rad_builder.h, "Latent upscaling"). `geom` is the geometry the video latent
     * is enlarged to and `geom_from` the one it has; `geom_d` carries both (RAD_VGEOM_UP_*).
     * `sched` is the first full-size step's, whose sigmas (sched[1] the video's, sched[4] the
     * soundtrack's) the latents are re-noised to; `seed` is a step's. */
    RadVideoGeom    geom_from;
    const float*    upscale;       /* f32 [1]: the factor the network is told */

    /* ---- appended in ABI 24 */
    /* VCOND with a negative prompt: `n_neg` of the pass's tokens, after the prompt's. */
    int32_t         n_neg;
    /* The request's guidance, f32 [8] host: the video's scale, its spatio-temporal scale, its
     * modality scale and its rescale, then the soundtrack's four; a model's own defaults where
     * the request named none. */
    const float*    guidance_h;
    /* VCOND with a first frame (RadVideoGenDecl::image_cond): `image` [height, width, 3] bf16 in
     * [-1, 1], device; null without one. Every later pass carries `has_image` 1 for such a
     * request. */
    const uint16_t* image;
    int32_t         has_image;
    /* guidance_h on the device, f32 [8], for ops that read the terms. */
    const float*    guidance;
    /* VDECODE: the decoder the request named (RadVideoGenDecl::decoders), its index; 0 the
     * default. */
    int32_t         decoder;

    /* ---- appended in ABI 31 (rad_builder.h, "Reference conditioning") */
    /* The sampler a VSTEP advances the latents with: RAD_SAMPLER_EULER, the first-order step on
     * sched[0..5], or RAD_SAMPLER_RES_MULTISTEP, the second-order one on the clean estimate
     * (k-diffusion's res_multistep at eta 0), which keeps the previous step's estimate. Its scalars
     * are sched[6..10] for the video and sched[11..15] for the soundtrack: sigma, r = next sigma /
     * sigma, the weights hb1 and hb2 of this step's estimate and the previous one, and the order,
     * 1 where there is no previous estimate on the same grid. RAD_SAMPLER_UNIPC uses
     * the coefficients at RAD_VIDEO_UNIPC_COEFF_OFFSET and a three-plane history.
     * RAD_SAMPLER_LCM lands on the clean estimate (sched[2] and sched[5] are 0) and re-noises it
     * with step_seed's normals to sched[6] for the video and sched[11] for the soundtrack, 0 on
     * the last step. RAD_SAMPLER_ER_SDE is flow_sampler's er_sde: sched[6] and [7] the video's
     * sigmas one and two steps back (0 where there are none), [8] and [9] the soundtrack's, [10]
     * the guidance scale 1, and er_sde its integers. RAD_SAMPLER_DPMPP_2M never reaches a pass: its
     * step is RAD_SAMPLER_RES_MULTISTEP's. */
    int32_t         sampler;
    /* VENCODE: f32 [enc_frames, enc_height, enc_width, 3] RGB in 0..255, the frames padded to
     * whole clips by repeating the last (rad_arch_encode_geom's entry 23). AENCODE: f32
     * [enc_channels, enc_n_samples], each channel padded with zeros to the hop (entry 0). Both:
     * the pass's geometry as rad_arch_encode_geom gave it, i32 in pinned host memory also readable
     * by device kernels (mixed-site encoders share it), and the media's
     * kind (RAD_ENC_*, below) and its number within the kind from 1. */
    const float*    enc_pixels;
    int32_t         enc_frames, enc_height, enc_width;
    const float*    enc_samples;
    int64_t         enc_n_samples;
    int32_t         enc_channels;
    const int32_t*  enc_geom_d;
    int32_t         enc_kind, enc_slot;
    /* VCOND and VSTEP of a request with reference media or keyframes: their table, host i32, null
     * without. [0] the references, [1] the keyframes, then 6 words a reference {kind, slot, latent
     * height, latent width, latent frames, soundtrack latents} in presentation order and 3 a
     * keyframe {frame, latent frames, soundtrack latents}, then the prompt's vision pads: a count
     * and {first token, tokens} of each picture's run. A reference's kind is RAD_VREF_PICTURE,
     * _AUDIO or _VIDEO; its slot is its encode pass's. A keyframe with soundtrack latents is the
     * song guide (RAD_ENC_GUIDE), which has no picture: its latent frames are 0. */
    const int32_t*  ref_tab;
    /* VSTEP: i32, rad_arch_video_pack's `mod`: the boundaries of the modulation groups, then the
     * cell each reads; `seg_cu` then holds the segment boundaries. A request without references
     * stages `seg_cu`'s four and no cells. */
    const int32_t*  mod_cu;

    /* ---- appended in ABI 54: the stochastic samplers (rad_video_samplers) */
    /* VSTEP: u32 [2, 2], the step's own noise seeds, the video's then the soundtrack's, low word
     * first; and i32 [4] {pair -1, flags 0, flow_sampler's er_sde, the step from 0 on this size's
     * grid}, flow_sampler's operands. */
    const uint32_t* step_seed;
    const int32_t*  er_sde;

} RadVideoGenBatch;

/* A rolling-window video pass's continuation state (rad_video_long), beside its RadVideoGenBatch:
 * what rad_video_gen_cont answers. All zero on a single-window request's passes. */
typedef struct RadVideoGenCont {
    /* VCOND: nonzero to recompute only the per-step modulation tables, reusing the lane's prompt
     * rows from window 0. */
    int32_t         cond_tables_only;
    /* VSTEP: nonzero when this window is a continuation (window > 0), so keyframe 0 in ref_tab
     * reads from the lane's continuation buffers rather than the VAE encoder slots. */
    int32_t         cont_has_cond;
    /* VSTEP (step == 0 of window k+1): copy window k's clean tail latents out of b_vstate /
     * b_astate into the lane's continuation buffers before drawing fresh noise. */
    int32_t         cont_src_v;
    int32_t         cont_copy_v;
    int32_t         cont_src_a;
    int32_t         cont_copy_a;
    int32_t         cont_prev_audio;
    /* VSTEP (final step of window k >= 1): blend the lane's saved clean continuation tail from
     * window k-1 into the head of window k's newly denoised b_vstate / b_astate. cont_weights
     * holds [0]=0.0f, [1]=2.0f, then (w, 1-w) pairs for cont_blend_v video overlap frames and
     * cont_blend_a audio overlap segments. */
    int32_t         cont_blend_v;
    int32_t         cont_blend_a;
    int32_t         cont_blend_a_step;
    int32_t         cont_blend_a_total;
    const float*    cont_weights;
} RadVideoGenCont;

/* The current video generator pass's continuation state (RadVideoGenCont); NULL on every other
 * step. Additive export; RAD_ABI_VERSION does not move. */
const RadVideoGenCont* rad_video_gen_cont(RadCtx* c);

enum { RAD_SAMPLER_EULER = 0, RAD_SAMPLER_RES_MULTISTEP = 1, RAD_SAMPLER_UNIPC = 2,
       RAD_SAMPLER_LCM = 3, RAD_SAMPLER_DPMPP_2M = 4, RAD_SAMPLER_ER_SDE = 5,
       RAD_SAMPLER_COUNT = 6 };
enum { RAD_VIDEO_UNIPC_COEFF_OFFSET = 6 };

/* What a shape generator's pass carries beside the step batch's own fields (rad_builder.h,
 * RadShapeGenDecl, describes the passes). Every pass is one request's, in lane `lane`:
 *
 *   SCOND    `n_tok` is the picture's patches, `patches` [n_tok, 3 enc_patch^2] f32.
 *   SSTEP    `n_tok` is step_rows. The two branches' latents are entries 0 (the picture's) and 1
 *            (the unconditioned one) of the image generator's sampler ops (`randn_lanes`,
 *            `lane_gather`, `flow_euler`): `lat_cu` bounds them and the per-entry arrays are
 *            theirs, entry 0 guided against entry 1 (`pair` {1, -2}) at the request's scale.
 *   SLATENT  `n_tok` is latent_rows; nothing of the pass's own.
 *   SQUERY   `n_tok` is n_query, `query` [n_query, 3] f32: x, y, z a point, and `query_cu`
 *            {0, n_query}.
 *
 * `lanes` and `lat_cu` are staged on every pass; the latent's rows are lat_cu[0..1]. Every
 * pointer is device memory. */
typedef struct RadShapeGenBatch {
    int32_t         lane;

    /* ---- SCOND */
    const float*    patches;

    /* ---- SSTEP: the step (from 0) of the request's `n_steps` evaluations, then the two
     * entries' sampler operands, [2] each but `seed` [2, 2] (low word first) and `lat_cu` [3]. */
    int32_t         step, n_steps;
    const float*    sigma;
    const float*    sigma_next;
    const float*    cfg;
    const int32_t*  pair;
    const int32_t*  lanes;
    const int32_t*  flags;         /* RAD_GEN_F_FIRST on entry 0 of the first step */
    const uint32_t* seed;
    const int32_t*  lat_cu;

    /* ---- SQUERY */
    int64_t         n_query;
    const float*    query;
    const int32_t*  query_cu;
} RadShapeGenBatch;

/* An image filter's pass (abi/rad_builder.h, rad_declare_image_filter): one tile of a picture.
 *
 *   FILTER   `n_tok` is tile * tile, `pixels` [tile, tile * 3] f32 device: the tile's RGB values
 *            in [0, 1], row-major, its halo included (the picture's edge rows and columns repeated
 *            where the tile overhangs it), already resized up for a PRESCALED filter (the whole
 *            picture resized to the tile for RESIZE). The plugin writes the tile's result,
 *            [out, out * 3] f32 RGB (out = tile * scale, or tile when PRESCALED or RESIZE; a mask
 *            filter's [out, out], RadImageFilterDecl::output), into its declared `image_out`,
 *            which the core reads back and crops to the tile's centre or blends
 *            (RadImageFilterDecl::blend). */
typedef struct RadFilterBatch {
    const float* pixels;
    int32_t      tile;
    int32_t      scale;          /* the request's: one the declaration serves */
    int32_t      level;          /* the request's strength level, 0..levels-1; 0 with none */
    int32_t      reserved;
} RadFilterBatch;

/* RadVideoGenBatch::enc_kind: the media an encode pass carries, numbered from 1 within a kind. A
 * keyframe is 1 for the first frame and 2 for the last. Additive; RAD_ABI_VERSION does not move. */
enum {
    RAD_ENC_IMAGE = 1,      /* a reference picture; Vencode */
    RAD_ENC_VIDEO = 2,      /* a reference video; Vencode */
    RAD_ENC_VAUDIO = 3,     /* the soundtrack of reference video `enc_slot`; Aencode */
    RAD_ENC_AUDIO = 4,      /* a standalone soundtrack; Aencode */
    RAD_ENC_KEYFRAME = 5,   /* a first or last frame; Vencode */
    RAD_ENC_GUIDE = 6       /* a song guide: a keyframe's soundtrack with no picture; Aencode */
};

/* RadVideoGenBatch::ref_tab: a reference's kind. */
enum { RAD_VREF_PICTURE = 0, RAD_VREF_AUDIO = 1, RAD_VREF_VIDEO = 2 };

/* RadVideoGenBatch::geom_d. The request's latent geometry, then a VDECODE pass's chunk: the latent
 * frames it reads (from latent frame `chunk_lat0`), its latent grid again so that (frames, h, w,
 * first, last) is one run, and the same chunk in patches. */
enum {
    RAD_VGEOM_LAT_FRAMES = 0, RAD_VGEOM_LAT_H = 1, RAD_VGEOM_LAT_W = 2, RAD_VGEOM_N_TEXT = 3,
    RAD_VGEOM_N_AUDIO = 4, RAD_VGEOM_CHUNK_LAT0 = 5,
    RAD_VGEOM_CHUNK_FRAMES = 6, RAD_VGEOM_CHUNK_H = 7, RAD_VGEOM_CHUNK_W = 8,
    RAD_VGEOM_CHUNK_FIRST = 9, RAD_VGEOM_CHUNK_LAST = 10,
    RAD_VGEOM_PATCH_FRAMES = 11, RAD_VGEOM_PATCH_H = 12, RAD_VGEOM_PATCH_W = 13,
    /* A VUPSCALE pass's: (frames, h, w, H, W), the latent's grid before and after, of which the
     * first three are also the source volume; (frames, H, W) the target volume; then both in
     * patches, (frames, h / patch, w / patch) and (frames, H / patch, W / patch). */
    RAD_VGEOM_UP_SRC = 16, RAD_VGEOM_UP_DST = 21, RAD_VGEOM_UP_PSRC = 24, RAD_VGEOM_UP_PDST = 27,
    /* The soundtrack's latents as a volume of single latents, (n_audio, 1, 1); and the video's
     * rows cut at its first latent frame, {0, that frame's patches, every patch} (a first frame
     * a model conditions on at its own timestep). */
    RAD_VGEOM_AUDIO_VOL = 32, RAD_VGEOM_FIRST_CU = 35,
    RAD_VGEOM_N = 40
};

/* ================================================================== operands */
/* RAD_OPK_KV names a KV group's pool rather than a buffer: attention and kv_store take the cache
 * as an operand, and RadKVGroupBatch carries the slot mapping and block table but not the pool
 * base, which belongs to the block manager. handle is the rad_kvgroup and offset is the layer,
 * since a group's pool holds one cache per bound layer. */
/* RAD_OPK_WTAB names a run of consecutively declared weights. A routed MoE layer has no single
 * base to stride from: its experts are separate movement units (spec §4.2), and after placement
 * one may be in VRAM, the next streamed over the link and a third on disk. The core resolves each
 * handle like any weight (residency table, mover event, use note) and hands the kernel a device
 * array of pointers, one per expert, in declaration order. See RAD_WTAB below for the RadTensor
 * shape rule. */
enum { RAD_OPK_BUF = 0, RAD_OPK_WEIGHT = 1, RAD_OPK_RAW = 2, RAD_OPK_NONE = 3, RAD_OPK_KV = 4,
       RAD_OPK_WTAB = 5 };

typedef struct RadOperand {
    uint8_t  kind;
    uint32_t dtype;      /* RAD_OPK_RAW only: what the pointer points at (buffers and weights
                          * carry their dtype in the declaration). RAD_DT_INVALID means the
                          * kernel knows it from the schema position, which a specialised
                          * kernel does and libref does not. */
    uint32_t handle;     /* rad_buf or rad_weight */
    void*    raw;        /* RAD_OPK_RAW: a pointer the core did not allocate (a batch field) */
    int64_t  offset;     /* element offset into the buffer or weight */
    int64_t  rows;       /* 0 = the declared extent; >0 = only this many rows of dim 0 */
    int64_t  cols;       /* 0 = the declared extent; >0 = a column slice of that width, with the
                          * declared width kept as the stride. Lets q, k and v be views of one
                          * fused qkv buffer instead of three buffers and a copy. */
} RadOperand;

#define RAD_B(h)            ((RadOperand){ RAD_OPK_BUF,    RAD_DT_INVALID, (h), 0, 0, 0, 0 })
#define RAD_B_AT(h, o)      ((RadOperand){ RAD_OPK_BUF,    RAD_DT_INVALID, (h), 0, (o), 0, 0 })
#define RAD_B_N(h, o, n)    ((RadOperand){ RAD_OPK_BUF,    RAD_DT_INVALID, (h), 0, (o), (n), 0 })
/* A column slice: `w` columns starting at column `c`, keeping the buffer's declared width as the
 * stride. RAD_B_COL(qkv, 0, n_q) is the q view of a fused projection. */
#define RAD_B_COL(h, c, w)  ((RadOperand){ RAD_OPK_BUF,    RAD_DT_INVALID, (h), 0, (c), 0, (w) })
#define RAD_W(h)            ((RadOperand){ RAD_OPK_WEIGHT, RAD_DT_INVALID, (h), 0, 0, 0, 0 })
/* A weight table: the `n` weights declared at handles h, h+1, ... h+n-1, as a declaration loop
 * over experts produces (rad_decl_weight hands out consecutive indices).
 *
 * The kernel receives `RadTensor::data` as a device array of `n` `void*`, entry e pointing at
 * expert e's first byte. `shape[0]` is n and `stride[0]` is 0; the zero leading stride marks an
 * axis that must be indexed through the table, not by arithmetic. `dtype` and `shape[1..]` /
 * `stride[1..]` are one entry's; every weight in the run must agree on them, or the core refuses
 * the issue by name.
 *
 * The table is rebuilt only when a pointer changes, so a resident model pays one comparison per
 * expert per issue and no copy. */
#define RAD_WTAB(h, n)      ((RadOperand){ RAD_OPK_WTAB,   RAD_DT_INVALID, (h), 0, 0, (n), 0 })
#define RAD_KV(g, layer)    ((RadOperand){ RAD_OPK_KV,     RAD_DT_INVALID, (g), 0, (layer), 0, 0 })
#define RAD_P(ptr) \
    ((RadOperand){ RAD_OPK_RAW, RAD_DT_INVALID, 0, (void*)(ptr), 0, 0, 0 })
#define RAD_P_T(ptr, dt)    ((RadOperand){ RAD_OPK_RAW,    (dt), 0, (void*)(ptr), 0, 0, 0 })
/* A raw pointer to a dense 2-D array, [rows, cols], packed. On a raw operand `cols` is the second
 * extent, not a column slice (there is no declared width to slice). This is how a two-dimensional
 * batch field such as the block table, [n_seq, max_blocks], keeps its width. */
#define RAD_P_T2(ptr, dt, r, c) \
    ((RadOperand){ RAD_OPK_RAW, (dt), 0, (void*)(ptr), 0, (r), (c) })
#define RAD_NONE            ((RadOperand){ RAD_OPK_NONE,   RAD_DT_INVALID, 0, 0, 0, 0, 0 })

#if defined(__cplusplus) && __cplusplus >= 202002L
#define RAD_OPD(...)  (std::to_array<RadOperand>({ __VA_ARGS__ }).data()), \
                      (int)std::tuple_size_v<decltype(std::to_array<RadOperand>({ __VA_ARGS__ }))>
#else
#define RAD_OPD(...)  ((const RadOperand[]){ __VA_ARGS__ }), \
                      (int)(sizeof((const RadOperand[]){ __VA_ARGS__ }) / sizeof(RadOperand))
#endif

/* ================================================================== issue */
/* The core resolves each weight handle to a pointer, waits on the mover's event if the weight is
 * in flight, indexes the op's bucket table with `n`, and dispatches to the device or host
 * implementation for the current execution site.
 *
 * `n` is the value of the op's ranged parameter (at most one per op, so this is a single integer
 * on the hot path). RAD_N_BATCH means the batch's token count, which almost every op wants. An op
 * with no ranged parameter ignores it.
 *
 * Ops take handles, not pointers, so a weight's location is not fixed at declare; placement
 * depends on this (spec §3.2). */
#define RAD_N_BATCH ((int64_t)-1)

int rad_issue(RadCtx* c, rad_op op, const RadOperand* opd, int n_opd, int64_t n);

/* The second lane, for overlapping a collective (or an arm no shard divides) with compute.
 * `rad_lane` selects the stream later issues launch on (0 or 1); `rad_lane_join(c, from, to)`
 * orders `to` behind everything already issued on `from` without blocking the host. The runtime
 * joins lane 1 into lane 0 at the end of every step, so a missing join costs speed, not
 * correctness.
 *
 * Three rules (reasons at Ctx::lane1_ in core): every collective must use the same lane, since
 * the all-reduce numbers its scratch slots per launch and the ranks must agree; a kernel with a
 * device-wide arrival counter must key it on the stream (libr4d's split-K GEMM does), or it may
 * not run here; and every buffer the second lane touches must be named to rad_buf_concurrent,
 * because the planner packs transients from one linear order (live for the whole program, or across
 * the second lane's window where the architecture declares one, abi/rad_builder.h). */
int rad_lane(RadCtx* c, int lane);
int rad_lane_join(RadCtx* c, int from, int to);

/* Same, with the ranged value taken from the batch. */
#define RAD_ISSUE(c, op, ...) rad_issue((c), (op), RAD_OPD(__VA_ARGS__), RAD_N_BATCH)
#define RAD_ISSUE_N(c, op, n, ...) rad_issue((c), (op), RAD_OPD(__VA_ARGS__), (n))

/* Fail the step with a reason. An architecture block's step() returns void, so this is how it
 * refuses a batch shape it does not serve; the engine stops with `what` in the message. Returns
 * the status it set, so a helper can `return rad_step_fail(...)`. */
int rad_step_fail(RadCtx* c, const char* what);

/* A step with a checkpoint inside it (RadBatch::ckpt_cut): copy layer `layer`'s state of the
 * stateful KV group `group` -- the sequence's committed slot as the issue stands -- into the
 * engine's checkpoint stage, on the current lane's stream. Called between the two pieces of the
 * recurrence, once for every stateful group and layer the plugin holds. A no-op returning RAD_OK
 * on a step with no checkpoint inside it, so a caller need not test. */
int rad_ckpt_snap(RadCtx* c, rad_kvgroup group, int layer);

/* ================================================================== run-phase queries */
const RadBatch* rad_batch(RadCtx* c);
/* The position of model layer `layer` among `group`'s bound layers, or -1 when this rank has no
 * pool for it or the group does not hold the layer: the lookup a RAD_KV operand makes, and the
 * index of the layer's host mirror row. Bound layers need not be contiguous. */
int             rad_kv_layer_index(RadCtx* c, rad_kvgroup group, int layer);
/* Prefill staging of a streamed group (the ordering rule is in core/kvstream/stage.h).
 * rad_kv_stage_layer, before the layer's store: when the pass uses the one-layer stage view, make
 * the layer's mirror row whole in it (once a pass) and return 1, after which the caller reads
 * block ids directly and must not resolve; 0 when the group has no stage view.
 * rad_kv_stage_next, after every attention launch of the layer: start the next layer's copy. */
int             rad_kv_stage_layer(RadCtx* c, rad_kvgroup group, const RadKVGroupBatch* kvb,
                                   int layer);
int             rad_kv_stage_next(RadCtx* c, rad_kvgroup group, int layer);
int             rad_rank(RadCtx* c);
/* The instance's slot, rad_build_slot() of the declare that built it: what a plugin indexes its
 * per-instance state by. */
int             rad_slot(RadCtx* c);
int             rad_world_size(RadCtx* c);
/* Workgroups the current rank's card can run concurrently (HIP multiProcessorCount on RDNA;
 * 32 on the host backend or when the backend has no positive count). */
int             rad_ctx_wgp_count(RadCtx* c);
RadStream       rad_stream(RadCtx* c);

/* The domain this deployment's issue dispatches `op` to: RAD_DOMAIN_DEVICE or RAD_DOMAIN_HOST. */
int             rad_op_domain(RadCtx* c, rad_op op);

/* The routing result for a MoE layer, resolved on device against the current residency table.
 * Routing never blocks the compute stream: the histogram is copied back asynchronously and the
 * heat engine consumes it on the next step (spec §5.5). These are device-side buffers the plugin
 * issues its expert ops against, not host-visible expert ids. */
typedef struct RadRouting {
    const int32_t* expert_ids;    /* [n_tok, top_k] device */
    const float*   expert_w;      /* [n_tok, top_k] device */
    const int32_t* expert_count;  /* [n_expert] device: tokens routed to each */
    const int32_t* sorted_tok;    /* [n_tok * top_k] device: tokens grouped by expert */
    const int32_t* expert_offset; /* [n_expert+1] device */
    int64_t        top_k;
    int64_t        n_expert;
} RadRouting;

/* Record that this layer's routing lives in these buffers, so the heat engine can read the
 * histogram back and the mover can be told what was wanted. The plugin computed them with
 * ordinary declared ops; this is the handoff, not a computation. */
int rad_route_report(RadCtx* c, int layer, const RadRouting* r);

/* A core-owned device row of at least `n_expert` int32 where a layer's expert counts can be
 * written in place; the core copies it to the host once at the end of the pass. A router that
 * writes here and reports this pointer as `expert_count` hands the counts over for free; any other
 * pointer costs one copy dispatch per routed layer on the compute stream. Null when the core keeps
 * no histogram for `layer` or its row is narrower than `n_expert`; the router then writes its own
 * buffer and reports that. */
int32_t* rad_route_counts(RadCtx* c, int layer, int64_t n_expert);

/* Next-layer expert prefetch, at decode. At its router input a routed layer names the next routed
 * layer; the core applies that layer's router to this layer's input rows, picks the experts it is
 * likeliest to route that sit in the pinned host pool, and copies them to the card while the rest
 * of this layer runs. Just before the next layer's routed GEMMs it points their weight-table
 * entries at the copies that have landed, where the entries still name the pool slots copied from.
 * Results are unchanged: a copy holds its slot's bytes. Active only when placement keeps experts
 * in a pinned pool and the device backend can spare a DMA engine; a pass of more than 16 rows
 * makes no prediction. The three calls are no-ops otherwise.
 *
 * `parts` names, for each of the next layer's experts, the weights its unit is made of (at most
 * four, e.g. the gate-up matrix and its scales and the down matrix and its scales), as the routed
 * GEMMs read them through weight tables; 0 where an expert has fewer or none. An expert is
 * prefetched only where each of its weights is in one or two tables (two ops may read one run, e.g.
 * a fused and an unfused form of a projection; every entry naming the slot is redirected) and they
 * sit in one pool slot. The arrays must outlive the context; the core reads the routing counts only
 * to rank and count, never to choose an expert's bytes. `layer` is the next layer's index as
 * rad_route_report and rad_expert_prefetch_step name it; `router` is its router, [n_expert, n_embd]
 * bf16. */
typedef struct RadPrefetchNext {
    int               layer;
    rad_weight        router;
    int64_t           n_expert, top_k;
    int64_t           n_parts;
    const rad_weight* parts;      /* [n_expert * n_parts] */
    const int32_t*    count_at;   /* [n_expert]: where the expert's count is in the layer's routing
                                     counts (rad_route_counts), -1 for nowhere; null when each
                                     expert's count is at its own index */
    /* A sigmoid router (selection by sigmoid(logit) + score_bias, f32 [n_expert] or 0 for none)
     * instead of softmax; router_f32: `router` is f32 rather than bf16. */
    int32_t           sigmoid, router_f32;
    rad_weight        score_bias;
} RadPrefetchNext;

/* At this layer's router input: `h` rows [r0, r0 + rows) of n_embd bf16, read in place on another
 * stream -- the block must not overwrite them before this layer's routed GEMMs. */
int rad_expert_prefetch(RadCtx* c, const RadPrefetchNext* next, rad_buf h, int64_t r0, int64_t rows,
                        int64_t n_embd);
/* After this layer's routed down GEMM: the copies cross the link from here, overlapping the next
 * layer's attention rather than this layer's own streamed experts. */
int rad_expert_prefetch_mark(RadCtx* c);
/* Ahead of `layer`'s routed GEMMs, on every routed layer of every pass. */
int rad_expert_prefetch_step(RadCtx* c, int layer);

/* The CPU tail (core/runtime/cputail.h, RADIANCE_CPU_TAIL=1): at a decode pass of a routed layer
 * with int8 rotated experts, the experts the step reads from the pinned host pool are computed on
 * the CPU while the card computes the rest. rad_cpu_tail_post goes after the scatter and the
 * routed input's quantiser and before the grouped GEMMs; it returns 1 when it issued its kernel,
 * and then rad_cpu_tail_merge must follow the down GEMM. `parts` is [n_reg * 4] by place: gate_up
 * codes and scales, down codes and scales. `wq` are the two parity classes' widths on this rank,
 * `wmax` the widest. The arrays must outlive the call. */
typedef struct RadCpuTail {
    int32_t           layer;
    int32_t           pad;
    int64_t           r0, rows, top_k, n_reg, n_embd, a_group;
    int64_t           wq[2], wmax;
    const rad_weight* parts;
    rad_buf           sorted, eoff, aq, as;
    /* The expert format (RAD_CPU_TAIL_FMT_*). `format` and `inv` grew the struct: a plugin built
     * without them has another layout fingerprint (rad_abi_layout.h) and is refused. A caller that
     * leaves it zero (RadCpuTail d{}) describes the int8 rotated, gated-silu form above, as before;
     * every format passes the same four handles a place. The core serves a format only where it has a kernel
     * for it (core/runtime/cputail.cpp); any other stays on the card, and says why once. */
    int32_t           format;
    /* The sort's inverse (moe_scatter_inv's `inverse`, inv[sorted[i]] = i), when the layer's gather
     * reads it: the post rewrites it with `sorted`. 0 = the gather reads `sorted`. */
    rad_buf           inv;
} RadCpuTail;
enum {
    RAD_CPU_TAIL_FMT_INT8_GATED    = 0,   /* int8 rotated (fmt 10) both projections, gated silu */
    RAD_CPU_TAIL_FMT_TRELLIS_GATED = 1,   /* IQR-V4 trellis gate_up (fmt 11), w4nl64 codebook down (fmt 5) */
    RAD_CPU_TAIL_FMT_MXFP4_RELU2   = 2    /* MXFP4 (fmt 8) both projections, ungated relu^2 clamped at
                                             16, E4M3 activations under an E8M0 scale a 32 */
};
int rad_cpu_tail_on(RadCtx* c);
int rad_cpu_tail_post(RadCtx* c, const RadCpuTail* d);
int rad_cpu_tail_merge(RadCtx* c, rad_buf edn, int64_t n_embd);

/* A weight's pointer, for the rare plugin-private kernel invoked outside the op vocabulary. Waits
 * on the mover. The weight may move afterwards, so the pointer is valid only within one issue. */
void* rad_weight_ptr(RadCtx* c, rad_weight w);
void* rad_buf_ptr(RadCtx* c, rad_buf b);

#ifdef __cplusplus
}   /* extern "C" */
#endif
#endif /* RAD_RUNTIME_H */
