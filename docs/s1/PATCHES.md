# Patch list

Every change this fork carries on top of its base, numbered in the order I made them. The base is drluoto's
`strix-halo-flash-next` branch of llama.cpp (b10664, `e70802a01`), which already had Qwen3.8-Flash-Next (`qwen4exp`) support
from upstream PR #27742 and an MTP draft graph. Upstream back-ports are marked as such.

Status column:
- **deployed (vNN)**: in my builds from image vNN on (my production line), still in this tree.
- **v60**: in this tree since v60 (in production 2026-10-16 to 2026-10-17); "v60, on" / "v60, off" = the default of its knob.
- **v61**: in this tree since v61 (in production 2026-10-17 to 2026-10-19); "v61, on" = on by default.
- **v63**: in this tree since v63 (released 2026-10-21; in production 2026-10-21 06:32 to 22:12); "v63, on" / "v63, off" = the default of its knob.
- **v64**: in this tree since v64 (released 2026-10-21); "v64, on" = on by default.

The v77 baseline is fork revision `ba604efa9` (`p16f-tool-limits`), image `vahpetr/llama-cpp-s1-fork:v77`. The v78-qwen4 additions follow the v77 rows. The rows after 0265 (v65-v77, up to 0505) give the title, the patch file and the commit; the status column is the first
image that carried it. Their knobs are in docs/s1/KNOBS.md, section "Added after patch 0265".
- **lab image vNN, status unverified**: built into lab image vNN (v19-v30, before the v31 production build); I have not
  re-checked that each of these reached production unchanged.
- **in tree, off**: compiled in, off unless you set its knob (docs/s1/KNOBS.md).
- **diagnostic / tool / test / comment / doc**: no effect on serving.
- **not adopted**: measured and rejected; may or may not be in this tree, never on by default.
- **QSA line**: an intermediate step of the sparse-attention work; its final form is in later rows (0118-0161).

Numbers in the descriptions are from the gate of that change on my s1 box. The per-patch files with full descriptions, gate
records and upstream status live in my private repo; ask if you want one.

| # | what | status |
|---|---|---|
| 0001 | server: keep per-round speculative recurrent-state checkpoints on the device | deployed (inert with this model) |
| 0002 | rs-rollback for QWEN3NEXT / QWEN4EXP (native recurrent rollback) | not adopted: corrupts output |
| 0003 | recurrent on-device save: throw + host fallback instead of GGML_ABORT | deployed |
| 0004 | --kv-unified purge victim = idle slot with the fewest tokens, LRU tie-break | deployed |
| 0005 | save a purged slot to the RAM prompt cache before clearing it | deployed |
| 0006 | speculative replay after a checkpoint restore accepts committed tokens (fixes a hang on recurrent targets) | deployed (v3) |
| 0007 | qwen4exp: vocabulary-pruned MTP draft head via the d2t scatter | deployed (v4) |
| 0008 | count speculative round kinds (verify / replay / fold / plain) | deployed (v5) |
| 0009 | replay keeps the live sampler; committed tokens are not re-sampled | deployed (v5) |
| 0010 | fold the next draft into the replay batch after a partial acceptance | not adopted (+1.7 %) |
| 0011 v2 | qwen4exp conv-state rollback snapshot planes without temporaries | not adopted |
| 0012 | ggml-vulkan graph_optimize: storage hazards through views (upstream base() rule) | deployed (v6) |
| 0013 | Vulkan FA coopmat1: P*V in f32 under GGML_PREC_F32 (RDNA3 signed-zero determinism) | not adopted (no gain) |
| 0014 | per-decode recurrent rollback depth (llama_set_rs_rollback_depth) | deployed (v9) |
| 0015 | gated delta net writes its snapshot planes straight into the recurrent cache | deployed (v9) |
| 0016 | Vulkan MUL_MAT_ID row-id hoisting up to 512 experts (prefill +17 % at 8k) | deployed (v18) |
| 0017 | qwen4exp: no indexer KV cache when every QSA ratio is 0 (-2.4 GiB) | deployed (v18) |
| 0018 | qwen4exp: madvise(WILLNEED) prefetch of the PLE rows | deployed (v18) |
| 0019 | qwen4exp: drop a ggml_cont in build_hc_mix (-97 dispatches per decode graph) | deployed (v18) |
| 0020 | Vulkan FA coopmat1: dead-column flags from registers instead of an LDS re-scan | deployed (v18) |
| 0021 | test-backend-ops: TOPK_QSA / TOP_K at the deployed shapes | test |
| 0022 | qwen4exp: PLE get_rows as the first graph node (LLAMA_PLE_HOIST) | in tree, off (-3.5 % prefill) |
| 0023 | qwen4exp: LLAMA_PLE_DUMP row-id dump (observation only) | diagnostic |
| 0024 | Vulkan: seed flops_per_submit from the graph's own flops | lab image v20, status unverified |
| 0025 | Vulkan: graph_optimize window as GGML_VK_OPT_WINDOW (default 20) | lab image v20, status unverified |
| 0026 | Vulkan: async readback takes the UMA memcpy shortcut | in tree, gated off |
| 0027 | --kv-graph-span: cap the KV span of the worst-case reserve (GTT -5.1 GiB at 192k) | lab image v21, status unverified |
| 0028–0035 | review fixes for 0016-0027 (PLE prefetch alignment, UMA readback gate, knob parsing) | lab image v21, status unverified |
| 0036 | Vulkan: transposed CONCAT as copy + tiled copy_transpose (prefill +7.8 % at 8k) | lab image v21, status unverified |
| 0037 | qwen4exp MTP: eh_proj as one flat GEMM for >= 32 tokens (prefill +3.5 %) | lab image v21, status unverified |
| 0038 | Vulkan: flush deferred UMA host readbacks before the next compute | lab image v22, status unverified |
| 0039 | ggml-alloc: check reserve on the regrow path (segfault fix) | lab image v22, status unverified |
| 0040 | llama: indexer cache reserve honours --kv-graph-span | lab image v22, status unverified |
| 0041 | Vulkan: GGML_VK_OPT_WINDOW clamp, overflow-free bound | lab image v22, status unverified |
| 0042 | Vulkan: one ggml_vk_env_bool for boolean knobs | lab image v22, status unverified |
| 0043 | Vulkan: graph_optimize comment fix (bit-exactness claim) | lab image v22, status unverified |
| 0044 | Vulkan FA coopmat1: Br = 2 x MatBr query rows per workgroup | lab image v23, status unverified |
| 0045 | Vulkan FA coopmat1: Br=32 for prefill batches | lab image v23, status unverified |
| 0046 | test-backend-ops: FLASH_ATTN_EXT at the Flash-Next prefill shape | test |
| 0047 | Vulkan FA coopmat1: Br=32 only for n_rows >= 512 | not adopted |
| 0048 | Vulkan FA coopmat1: padded QK^T scratch stride (fewer LDS bank conflicts) | lab image v24, status unverified |
| 0049 | Vulkan FA coopmat1: GGML_VK_FA_CM1_BC knob | in tree, off |
| 0050 | qwen4exp: PLE gather as a graph input (no CPU node in the graph) | lab image v25, status unverified |
| 0051 | docs: why the input path already overlaps ubatches | doc |
| 0052 | qwen4exp: PLE row-length / index-size asserts | lab image v25, status unverified |
| 0053 | Vulkan: mul_mat_id tile chosen from rows per expert | lab image v25, status unverified |
| 0054 | Vulkan: count_experts once per ids tensor per graph | lab image v25, status unverified |
| 0055 | comment: safe ways to bound mul_mat_id's empty workgroups | comment |
| 0056 | server: adaptive draft length per slot (--spec-draft-n-max-adaptive) | in tree, off |
| 0057 | server: depth-aware cost model for the adaptive draft rule | in tree, off |
| 0058 | server: measured decode time calibrates the depth model | in tree, off |
| 0059 | sampling: build only the reachable candidate window (greedy / top-k first) | lab image v26, status unverified |
| 0060 | server: per-slot opt-in to the sampling fast path | lab image v26, status unverified |
| 0061 | Vulkan: fuse GDN decay ADD -> SOFTPLUS -> MUL (-72 dispatches per graph) | lab image v26, status unverified |
| 0062 | test-backend-ops: ADD_SOFTPLUS_MUL fusion cases | test |
| 0063 | Vulkan FA coopmat1: row_tiles = Br/MatBr generalisation | lab image v26, status unverified |
| 0064 | Vulkan FA coopmat1: (token, head) rows for the speculative verify batch | in tree, off (GGML_VK_FA_GQA_TOKENS=0 in my composes) |
| 0065 | Vulkan: fold verify tokens x GQA heads into Br=32 tiles | in tree, off |
| 0066 | test-backend-ops: token-folded verify FA cases | test |
| 0067 | comment: why (token, head) packing is dense | comment |
| 0068 | ggml-alloc: clear every alias before freeing on regrow (double-free fix) | lab image v27, status unverified |
| 0069 | Vulkan: flush pending host reads at event_record (multi-GPU, latent) | lab image v27, status unverified |
| 0070 | server: adaptive-draft acceptance update on every verified round | lab image v27, status unverified |
| 0071 | Vulkan FA: GQA_TOKENS moved to flags bit 128 | lab image v27, status unverified |
| 0072 | Vulkan FA: token-aligned packing (keeps the RDNA3 signed-zero containment) | lab image v27, status unverified |
| 0073 | Vulkan FA: split_k mirrored from the per-token geometry | lab image v27, status unverified |
| 0074 | test-backend-ops: folded-verify FA cases with a 64-row mask | test |
| 0075 | Vulkan: rows-per-workgroup knobs for dense mat-vec (GGML_VK_DMMV_RM_*) | in tree, defaults unchanged |
| 0076 | test-backend-ops: MUL_MAT_VEC at the production shapes | test |
| 0077 | speculative: MTP draft sampler on the candidate-window fast path | lab image v28, status unverified |
| 0078 | sampling: penalty-aware candidate window (FAST_TOPK_PEN) | lab image v28, status unverified |
| 0079 | ggml-cpu: get_rows in page order for large sources (bit-exact) | lab image v28, status unverified |
| 0080 | ggml-cpu: GGML_GET_ROWS_THREADS (multi-threaded gather) | in tree, off (neutral) |
| 0081 | ggml-cpu: GGML_GET_ROWS_STATS census | diagnostic |
| 0082 | Vulkan: count_experts also writes the per-expert tile prefix sum | lab image v28, status unverified |
| 0083 | Vulkan: flattened (expert, N-tile) grid for mul_mat_id | lab image v28, status unverified |
| 0084 | test-backend-ops: MUL_MAT_ID flattened-grid cases | test |
| 0085 | GGML_SCHED_PROFILE host-side scheduler timers | diagnostic |
| 0086 | test-backend-ops: legal single-expert router case | test |
| 0087 | --qsa-ratio N: force dense or a QSA ratio regardless of the GGUF | lab image v29, status unverified |
| 0088 | QSA: dense fall-through when the selection covers every key | lab image v29, status unverified |
| 0089 | QSA: tail-cell bias fix (the query's own key) | lab image v29, status unverified |
| 0090 | test-backend-ops: TOPK_QSA initializer overrun fix (ASan) | test |
| 0091 | Vulkan: GGML_VK_DISABLE_FUSION_PATTERNS / GGML_VK_FUSION_LIST | diagnostic |
| 0092 | Vulkan: GGML_VK_FUSION_COUNT per-graph fusion counts | diagnostic |
| 0093 | fused MoE router no longer vetoed by an allocation accident | lab image v30, status unverified |
| 0094 | ggml-alloc: KEEP_ALIVE flag on the MoE router logits (deterministic fusion) | deployed (v31) |
| 0095–0099 | Vulkan: top-k QSA fusion gate and overlap-veto fixes | QSA line |
| 0100–0103 | radix select: deterministic tie-break at the threshold | QSA line |
| 0104–0106 | Vulkan: presized QSA scratch (GGML_VK_QSA_SCRATCH_PRESIZE) | deployed later (QSA line) |
| 0107–0112 | GGML_OP_QSA_TOP_K: score + block map + mask -> top-k ids in one op | deployed later (QSA line) |
| 0113 | comment: node-diff pairing note | comment |
| 0114 | Vulkan: radix select scratch with the Vulkan memory model | QSA line |
| 0115–0117 | test-backend-ops: -inf mask and width == n_kv selection cases | test |
| 0118 | LLAMA_QSA_CHUNK: run a QSA layer in chunks of <= C queries | deployed later (QSA line) |
| 0119 | ggml_get_rows_type: type-preserving get_rows (q8_0 gather) | QSA line |
| 0120 | compute-buffer regrow hygiene knobs (LLAMA_RESERVE_RUNTIME_SHAPE and 4 more) | deployed later (QSA line) |
| 0121 | LLAMA_QSA_POOLED_CACHE: persistent pooled block keys | deployed later (QSA line) |
| 0122 | LLAMA_QSA_PATH / LLAMA_QSA_CHUNK_PAD knobs | in tree, off |
| 0123 | LLAMA_QSA_MIN_KV (dense below N) and LLAMA_QSA_GATHER_MAX_WINDOWS | deployed (v38+) |
| 0124 | GGML_OP_FLASH_ATTN_EXT with kv ids: indexed flash attention (CPU + Vulkan coopmat1) | deployed later via A4 (0155) |
| 0125 | GGML_OP_QSA_BIAS + LLAMA_QSA_COMPACT_BIAS (no bias plane) | deployed (v33) |
| 0126 | prompt checkpoints no longer copy the MTP draft KV | deployed (v33) |
| 0127 | server GTT admission: defer a prefill chunk while GTT would exceed a bar | in tree, on in my 1M/524k composes |
| 0128 | server restore log line per prompt task | deployed (v33) |
| 0129 | checkpoint eviction keeps the restored checkpoint | deployed (v33) |
| 0130 | GGML_OP_KQ_MASK + flash attention over cell/token metadata | deployed (v35) |
| 0131 | LLAMA_KQ_VIS=1: hybrid memory fills metadata only, no mask plane | deployed (v35) |
| 0132 | prefill chunking while another slot decodes | in tree, off |
| 0133 | LLAMA_RESERVE_RUNTIME_SHAPE only with --kv-unified | deployed (v34) |
| 0134 | kq_vis startup proof line at WARN | deployed (v34) |
| 0135 | LLAMA_KQ_VIS_PROF: kqvis-prof timing lines | diagnostic |
| 0136 | exact fast LLAMA_KQ_VIS metadata fill | deployed (v35) |
| 0137 | back-port of upstream #27952: int8 coopmat1 MMQ for RDNA3/RDNA4 | in tree, off in my composes |
| 0138 | PLE rows by direct reads (LLAMA_PLE_DIRECT) | not adopted |
| 0139 | MTP draft attention window | not adopted |
| 0140 | back-port of upstream #29227: int64 strides in ggml_permute (> 2 GiB views) | deployed (v36) |
| 0141 | back-port of upstream #29591: prealloc_y reuse record cleared correctly | deployed (v36) |
| 0142 | back-port of upstream #28333: MTP carrier zeroing (LLAMA_MTP_CARRIER_ZERO) | in tree, off |
| 0143 | back-port of upstream #29638: stop accepting draft tokens after an EOG | deployed (v36) |
| 0144 | back-port of upstream #29280: skip identical descriptor-set updates | deployed (v36) |
| 0145 | pattern port of upstream #28896: RMS_NORM+MUL fusion through a reshape | deployed (v36) |
| 0146 | LLAMA_ROPE_PRECISE: rope angles in double | not adopted |
| 0147 | MTP carrier restored on the per-round checkpoint fallback | deployed (v36) |
| 0148 | --spec-draft-n-max 0 crash fix | deployed (v36) |
| 0149 | diagnostic knobs for the int8 MMQ path | in tree, off |
| 0150 | tool llama-mtp-replay: teacher-forced replay with logit capture | tool |
| 0151 | LLAMA_QSA_WHOLE_BLOCKS: block-level QSA selection as in the HF reference | in tree, off |
| 0152 | tool llama-qsa-frozen + LLAMA_QSA_INDEXED_SORT | tool / off |
| 0153 | QSA top-k v2: distributed radix threshold select, byte-identical to v1 (+22.8 % decode) | deployed (v37) |
| 0154 | QSA pooled-key remap without the copy (bit-identical, -8.3 % ms/token) | deployed (v38) |
| 0155 | A4: indexed prefill + no KQ plane for QSA layers + 1M admission accounting | deployed (v39) |
| 0156 | int8 MMQ q16 mode | not adopted |
| 0157 | A4 merged onto the pool remap | deployed (v39) |
| 0158 | incremental QSA block census + store plan (LLAMA_QSA_CENSUS_INC) | deployed (v40) |
| 0159 | sparse MTP draft: the draft block runs QSA with its own indexer | superseded by 0182-0185 |
| 0160 | MTP pre_fc_norm_hidden as a joint RMSNorm (LLAMA_MTP_HNORM) | not adopted |
| 0161 | incremental QSA inputs (device-resident mirrors, LLAMA_QSA_INPUTS_INC) | deployed (v49) |
| 0162 | webui: agentic chat prompt stays a pure extension of the cached one | deployed (v41) |
| 0163 | disk tier of the prompt cache (--cache-disk*) | deployed (v42) |
| 0164 | deep recurrent checkpoints in the disk cache (branch / copy rewinds) | deployed (v43) |
| 0165 | block-deduplicated state streams in the disk cache | deployed (v44) |
| 0166 | save slots on exit; disk_cache_* in /metrics; GET /disk-cache | deployed (v45) |
| 0167 | webui: rebuild tool-result audio | deployed (v45) |
| 0168 | review fixes for 0162-0167 (sealed cache files, fingerprint, LoRA guard) | deployed (v45) |
| 0169 | webui: never send the system-message placeholder | deployed (v46) |
| 0170 | webui: confirm a system-message change with its re-read cost | deployed (v46) |
| 0171 | review fixes for 0170 | deployed (v46) |
| 0172 | webui: frozen per-conversation tool list | deployed (v47) |
| 0173 | disk cache fingerprint = loaded library content + server state-source hash | deployed (v47) |
| 0174 | slot-state correctness fixes, series A | deployed (v48) |
| 0175 | slot-state preservation fixes, series B | deployed (v48) |
| 0176 | /slots truthfulness fixes, series C | deployed (v48) |
| 0177 | webui: attachment storage + pre-encode fixes | deployed (v48) |
| 0178 | disk-cache compatibility step 1: state descriptor, namespaces, --cache-disk-adopt | deployed (v48) |
| 0179 | per-round speculative timing telemetry | deployed (v49) |
| 0180 | select-path memory: in-place ReLU, LLAMA_QSA_CHUNK 128 | deployed (v49) |
| 0181 | attention-free MTP draft catch-up on prefill (fill -29.6 %) | deployed (v49) |
| 0182 | sparse MTP draft (LLAMA_MTP_QSA), rebased | deployed (v50) |
| 0183 | sparse MTP draft on the attention-free catch-up (decode 524k -18.1 %) | deployed (v50) |
| 0184 | LLAMA_MTP_QSA_PHASE reference block phase + restore fix | deployed (v50), phase off |
| 0185 | target-only adoption + unified-pool safety for the disk cache | deployed (v50) |
| 0186 | disk cache compatibility key v2 (runtime measurement) | deployed (v51) |
| 0187 | compat key v2 review fixes + envelope v2 | deployed (v51) |
| 0188 | compat key v2 review fixes, draft_partial carry | deployed (v51) |
| 0189 | MTP draft KV type (-ctkd / -ctvd) | in tree, off |
| 0190 | --spec-draft-policy tput | in tree, off |
| 0191 | tput policy review refinements | in tree, off |
| 0192 | graph + allocation-plan cache (LLAMA_GRAPH_CACHE) | deployed (v52) |
| 0193 | graph-cache set_input audit + end-to-end test | deployed (v52) |
| 0194 | graph-cache CHECK oracles + failure hygiene | deployed (v52) |
| 0195 | graph-cache memory sizing + transition tests | deployed (v52) |
| 0196 | graph-cache CHECK=3 stale-input oracle | deployed (v52) |
| 0197 | multi-slot: MTP catch-up contiguity assertion | deployed (v53) |
| 0198 | multi-slot support envelope (LLAMA_QSA_HOMOGENEOUS) | deployed (v53) |
| 0199 | QSA partial-history dense fallback (LLAMA_QSA_HISTORY_DENSE) | deployed (v53), on |
| 0200 | homogeneous QSA routing classes + concurrent admission reserve | deployed (v53) |
| 0201 | multi-slot review round 3: routing guard, operation-start gate | deployed (v53) |
| 0202 | per-sequence state portable across the stream count (np1 <-> np2) | deployed (v53) |
| 0203 | disk cache: count adopt drops | deployed (v54) |
| 0204 | qsa_history_dense proof line at server INFO | deployed (v54) |
| 0205 | expert-occupancy telemetry for mul_mat_id (GGML_VK_EXPERT_OCCUPANCY) | deployed (v54), off |
| 0206 | webui: context-reserve auto-compaction | deployed (v54) |
| 0207 | webui: per-conversation context / compaction settings | deployed (v54) |
| 0208 | webui: compaction hardening (review fixes) | deployed (v54) |
| 0209 | webui: compaction rules shared with my agent harness (mid-turn continue, unfinished-reply guard) | deployed (v54) |
| 0210 | stop type at INFO in the slot release line | deployed (v54) |
| 0211 | disk cache: learned target-only descriptor per adopt source | deployed (v54) |
| 0212 | webui: compaction review fixes (round 1) | deployed (v54) |
| 0213 | webui: compaction review fixes (round 2) | deployed (v54) |
| 0214 | webui: timing chips, tool-call durations, turn line, context-bar speeds | deployed (v54) |
| 0215 | webui: strip the server-echoed prefill when joining a continuation | deployed (v55) |
| 0216 | webui: minimal permanent surface (context meter + popover, /compact, compaction hint, collapsed timing chips) | deployed (v55) |
| 0217 | webui: review fixes (whitespace-normalised echo detection + echoMismatch mark, popover pin per chat, tool chip in the block header) | deployed (v55) |
| 0218 | webui: the upstream context ring is the single context trigger (hover card, click / Enter pins; card = upstream usage details + the fork rows: prefill / decode t/s, MTP accepted / drafted, cache share, compute, reserve breakdown, compaction state + Cancel, Compact now, settings); top-right meter removed | deployed (v56) |
| 0219 | webui: review fixes (settings dialog state per conversation, dialog clicks keep the pinned card, popup cleared on ring teardown) | deployed (v56) |
| 0220 | webui: reasoning level picker in single-model mode ("+" menu -> Reasoning: Default / Off / Low / Medium / High / Max); native `reasoning_effort` low / medium / xhigh when the template supports it (High and Max differ by the thinking budget); sampling presets by thinking state (thinking T 1.0 / top_p 0.95 / top_k 20 / min_p 0 / presence 0; instruct 0.7 / 0.8 / 20 / 0 / 1.5), only for parameters the user left unset; a 400 naming the reasoning effort is retried once without it | deployed (v57) |
| 0221 | webui: review fixes (Default inherits the server's sampling, durable user overrides, per-turn template-option snapshot reused by continuations, narrow effort fallback) | deployed (v57) |
| 0222 | webui: the reasoning-effort fallback also accepts the server's HTTP 500 template refusal (llama-server answers the Jinja "Unexpected reasoning effort" exception with 500, not 400); a 400 or 500 matching the same narrow classifier is retried once without `reasoning_effort` and remembered per model; other errors unchanged | deployed (v58) |
| 0223 | webui: editable sampling presets by reasoning state (Settings -> Sampling & Penalties -> "Presets by reasoning state"): Thinking and Instruct presets (temperature / top_p / top_k / min_p / presence / repeat penalty; defaults = the model card, "Reset to model card"), "Active in this chat" line, collapsed per-level overrides for Low / Medium / High / Max (empty = inherit Thinking); precedence user Sampling values > level override > preset, Default sends nothing; the lightbulb title shows the preset source (card / custom / level override) | deployed (v58) |
| 0224 | webui: review fixes (presets follow Settings Save / Cancel, included in export / import, cleared by both reset paths; integer top_k; "Active in this chat" follows the picker's capability derivation; stricter reasoning-effort classifier; no NaN / blank sampling sent) | deployed (v58) |
| 0225 | webui: backend-sampling checkbox locked with the server's reason ("a speculative verify round needs 1+<n_max> outputs per sequence, more than the context allows" / "tensor split") only when `/props.backend_sampling_supported` is false; under speculative decoding it stays enabled with a cost note (bypasses the graph cache and the CPU fast path, not bit-exact at temperature > 0); an older server without the field keeps it enabled with a warning; the capability is enforced on the final request body after the custom JSON; reactive guard: the server's sampling-specific rejection (400 or SSE error event) unchecks the setting, toasts and is remembered per server; a locked setting is exported as false | deployed (v59) |
| 0226 | server: backend_sampling guard: at load the target context's per-sequence output limit is compared with one speculative verify round (1 + n_max); under tensor split or a limit below a verify round a request with `backend_sampling: true` gets a 400 `invalid_request_error` naming the reason before any slot is touched (was: 500 "Invalid input batch." and a cleared slot cache), and `--backend-sampling` is forced off (WRN `[bs-guard] --backend-sampling forced off: <reason>`; INF `[bs-guard] backend_sampling_supported=<0\|1> spec_type=<type> n_max=<N> outputs_per_seq=<M>` always); draft-mtp, ngram and other drafters are supported in normal configs; `/props` adds `backend_sampling_supported` and `speculative {type, n_max}`; test `tests/test-backend-sampling-guard` | deployed (v59) |
| 0227 | vulkan: hc_mix tail fusion - multi_add + trailing SCALE (qwen4exp hc stream mean, QSA pooled-key mean) and SCALE + SILU after w_down, one dispatch each; node order unchanged (B3) | v60, on (EXACT) |
| 0228 | vulkan + qwen4exp: the GDN conv reads its window from the conv state and x, no concat pass on prefill ubatches (B4) | v60, on (EXACT) |
| 0229 | QSA dump records for the EXACT oracle: `[qsa-ids]` sha256 of the ordered id stream + per-chunk records, `[qsa-score]` hashes, `[qsa-score-ties]`, `[graph-cache]` trace | v60, diagnostic, off |
| 0230 | vulkan: `GGML_VK_DISPATCH_LOG` - one line per matmul dispatch decision | v60, diagnostic, off |
| 0231 | vulkan: mul_mat_id B pre-cast to f16 once, shared by gate and up, f16-B shader twin (AMD coopmat1; q4_K / q5_0 / q8_0 / q6_K / iq3_s) (B1a); 780M: bit-identical on 90 production cases vs v59, speed within +-1 % there | v60, on (EXACT) |
| 0232 | vulkan: mul_mat_id BM 128 x BN 64 tile on AMD coopmat1 for m > 64, n > 64 (B1b); test-backend-ops MUL_MAT_ID vs CPU 890/890 | v60, on (EXACT) |
| 0233 | vulkan: dense coopmat1 tile plan for the hc shapes (BM 64 x BN 128, optional XL BM 128 x BN 256) (B2); 2.6x slower on gfx1151 for q4_K 320 x 10240, so off | v60, built, off by default, not in the gated configuration (op tests bit-identical) |
| 0234 | vulkan: BM 16 x BN 16 coopmat1 tile for dense matmul with m <= 16 (the hc inject, m = 4) (B4c); 780M q4_K m 4 x n 2048 x k 10240: 1 588 -> 1 278 us (-19.5 %) | v60, on (EXACT) |
| 0235 | qwen4exp + vulkan: the QSA indexer score as one op `GGML_OP_QSA_SCORE` (ReLU, ordered head sum and block bias in the coopmat1 store of the score GEMM) (A1) | v60, on (EXACT) |
| 0236 | vulkan: mat-vec at 2..8 columns unpacks A once per row instead of once per column (MMVQ q4_0 / q5_0 / q8_0 / q4_K, f32 x f32) (C1) | v60, on (EXACT) |
| 0237 | llama: device-resident KQ visibility mirror, updated with the changed cells only, for ubatches of <= 16 tokens (C2) | v60, on with `LLAMA_KQ_VIS=1` (EXACT) |
| 0238 | server: `LLAMA_SPEC_TRACE_IDS` - one `[spec-ids]` line per verify round (drafted / accepted ids, timings) (C3) | v60, diagnostic, off |
| 0239 | llama + server: a per-sequence state read restores the indexer cache's cell ext (M-RoPE x / y + token); before, a restored image conversation had x = y = 0 in the indexer. State carries an `IXY1` mark; unmarked (pre-v60) state is refused unless its stored tokens prove it text-only (`LLAMA_LEGACY_UNMARKED`). Changes the state format, so the disk-cache key changes. Text logits unchanged | v60 (defect fix) |
| 0240 | qwen4exp + vulkan: f16 mirror of the QSA pooled-key store, read by the score GEMM at 3+ rows (A2a); +779 MiB GTT at 1M | v60, on (EXACT) |
| 0241 | vulkan: QSA_SCORE planes of >= 2 N tiles run on `*_qsa_kr` twins whose workgroups are numbered key tile major, so the query tiles of a chunk read each pooled-key tile back to back (A2b); same per-tile program, same bits; s1 kernel test median 0.877x per call over 16 shapes | v61, on (EXACT) |
| 0242 | tests: test-cell-ext-restore uses a private temp dir per run; comments use neutral wording | v61, no code change |
| 0243 | vulkan: QSA top-k select (cell form, v2) without per-cell key rows: the key is computed from the score bits and the visibility with integer instructions; no key region in the scratch (A3); s1 select per QSA layer at 1M 7.616 -> 6.097 s | v61, on (EXACT) |
| 0244-0251 | v62: correctness and diagnostics (incl. `GGML_VK_BUF_LOG`, `--spec-draft-n-ubatch`, unset); numbers = v61 (its release gate record, not in this tree) | v62 |
| 0252 | server + common: `--spec-draft-sampling greedy\|probabilistic` (upstream #27694 port): at T > 0 the draft is sampled from a draft sampler at the request's temperature and seed and the target verifies by rejection sampling; stateful samplers keep sample-and-match (U7) | v63, off (greedy = byte-identical); probabilistic in the composes since v64 (T = 0 unchanged) |
| 0253 | vulkan: MUL_MAT_ID coopmat1 skips the B loads and the K loop of warps whose columns are not rows of the expert (upstream #25483 cherry-pick); test-only negative-control build option `GGML_VULKAN_MMID_SKIP_NEGCTL` + `test-mmid-skip` (U3) | v63, on (EXACT) |
| 0254 | vulkan: matmul_id shaders read the (expert, tile) list written by the expert-count prepass instead of a binary search; duplicate ids, hoisting in rounds of 512 experts (upstream #29998 port); `test_mul_mat_id_dup` (U3) | v63, on (EXACT) |
| 0255 | server: recurrent checkpoints at message boundaries are kept in the disk cache on top of the depth schedule (`--cache-disk-ckpt-semantic`, default 16) (SC1) | v63, on (EXACT) |
| 0256 | server: `cache_pin: {"tokens": N}` request field - a pinned checkpoint per conversation, never thinned (SC1) | v63, request field (EXACT without it) |
| 0257 | server: the slot's context checkpoints in the `/slots` save file (upstream #26004 cherry-pick + a fork appendix with the state descriptors and the disk-cache namespace identity) (U5) | v63 (EXACT) |
| 0258 | server + llama: the live MTP draft state in the `/slots` save file, streamed in 16 MiB pieces; a restore drafts warm; provenance bits keep a shifted or foreign state out of the disk cache (upstream #30574 port) (U5) | v63 (EXACT) |
| 0259 | server: checkpoints restored from a slot file never enter the disk cache's deep store or the conversation save, and never become a pin | v63 (EXACT) |
| 0262 | vulkan: MUL_MAT_ID coopmat1 l tile (the 0232 BM 128 x BN 64 tile; q4_K / q5_0 / q8_0 / q6_K / iq3_s) runs 8 warps of WM 64 x WN 16 with LDS pad 2 (a 72-B stride, RADV only; `GGML_VK_MMID_TILE_G2A_PAD`) instead of 4 warps of 64 x 32 with pad 4; a generic 14-element warptile carrier (name suffix, pinned subgroup size, B-load clamp) with per-device tile-reach checks; the shader's per-tile row count clamped to BN; 90 new MUL_MAT_ID test cases (duplicate ids, hot routes) (G2a); 780M n 2048 q4_K / q5_0 / q8_0 -17 / -15 / -12 %, s1 MUL_MAT_ID node -4.1 % at 32k | v64, on (EXACT) |
| 0263 | vulkan: coopmat1 flash-attention shared-memory layouts for dense prefill: the P.V staging aliased onto the softmax staging (`GGML_VK_FA_SFPV_ALIAS`) and the dead-column V staged per 16-row chunk (`GGML_VK_FA_V_CHUNK`); 31 -> 21 KiB of LDS at head size 256, 4 -> 6 workgroups per WGP; `tests/test-fa-prefill-exact` (FA1); 780M 8k / 32k / 64k -13 / -18 / -17 %, s1 FLASH_ATTN_EXT node -16.5 % at 32k | v64, on (EXACT) |
| 0265 | vulkan: dense coopmat1 GEMM tile table for the prefill shapes (q4_K / q6_K m >= 2048 k >= 2560 -> BM 64 x BN 128, q5_0 m >= 2048 k <= 640 -> BM 128 x BN 64; 2 warps, LDS pad 4, subgroup 64 pinned; `GGML_VK_DENSE_TILE_G1` with a sweep mode; a WARN proof line); `tools/perf/g1-sweep.sh` and the byte classifier `tools/perf/test-vk-gemm-class.cpp` (G1); 780M large q4_K shapes -31 ... -38 %, s1 G1-eligible MUL_MAT node -4.1 % at 32k (mixed per shape) | v64, on (EXACT) |
| 0266 | server: erase context checkpoints that cover tokens not shared with the new prompt (`0266-server-swa-checkpoint-invalidation.patch`, 71a3f520e) | v65 |
| 0267 | vulkan: place tensors at 256 B boundaries (`0267-vulkan-buffer-align-256.patch`, 81e8649a6) | v65 |
| 0268 | vulkan: synchronous `ggml_vk_buffer_read_2d` reads a host-visible UMA buffer directly only from a HOST_CACHED mapping or for <= 64 KiB (`0268-vulkan-uma-bulk-read-copy.patch`, dcd15c8b8) | v65 |
| 0269 | vulkan: flat GET_ROWS for narrow rows, `GGML_VK_GET_ROWS_FLAT=N` (`0269-vulkan-get-rows-flat.patch`, c2900d7cf) | v65 |
| 0270 | vulkan: single-pass QSA indexer top-k, `GGML_VK_QSA_TOPK_ONEPASS=1` (default off at this patch; 0275 turns it on for gfx1151) (`0270-vulkan-qsa-topk-onepass.patch`, 15d0b7c34) | not in an image |
| 0271 | vulkan: QSA top-k onepass s1 retune (`0271-vulkan-qsa-topk-onepass-s1-retune.patch`, b3c5edf16) | v66 |
| 0272 | vulkan: QSA top-k onepass backoff (`0272-vulkan-qsa-topk-onepass-backoff.patch`, f15b92249) | v66 |
| 0273 | vulkan: QSA top-k onepass counters, astra pkg5 review (`0273-vulkan-qsa-topk-onepass-counters-review.patch`, 41ffefa51) | v66 |
| 0274 | vulkan: the `uma_bulk_read` proof line names the async-readback overrides (`0274-vulkan-uma-bulk-read-proof-overrides.patch`, 0f296f7b4) | v66 |
| 0275 | vulkan: `GGML_VK_QSA_TOPK_ONEPASS` defaults ON on gfx1151 (Strix Halo), OFF elsewhere (`0275-vulkan-qsa-topk-onepass-default-gfx1151.patch`, a71e913ef) | v66, on gfx1151 |
| 0276 | vulkan: QSA top-k onepass filter skip is workgroup-uniform (`0276-vulkan-qsa-topk-onepass-uniform-skip.patch`, 8fe14cdf5) | v66 |
| 0277 | vulkan: coopmat1 FA P-fragment load hoisted out of the hsv_tile loop (`0277-vulkan-fa-cm1-p-fragment-hoist.patch`, 39fe91d3a) | v67 |
| 0278 | vulkan: coopmat1 FA Psh stored query-major (`0278-vulkan-fa-cm1-psh-query-major.patch`, a7bf93287) | v67 |
| 0279 | vulkan: CONCAT+SSM_CONV direct conv, sliding-window kernel (`0279-vulkan-concat-ssm-conv-sliding-window.patch`, 6438e1057) | v67 |
| 0285 | vulkan: QSA top-k nokeys only from `GGML_VK_QSA_TOPK_NOKEYS_MIN_ROWS` rows (default 9) (`0285-vulkan-qsa-topk-nokeys-min-rows.patch`, 7c5c4bbe7) | v67 |
| 0286 | vulkan: QSA top-k onepass counters per context (`0286-vulkan-qsa-topk-onepass-counters-per-context.patch`, 416d4d52c) | v67 |
| 0290 | qwen4exp: merge the projection pairs at load (`0290-qwen4exp-merge-projections-at-load.patch`, 2f138e460) | v67 |
| 0291 | ggml-cpu: scale bias branch steps the strided source by nb01 (`0291-cpu-scale-bias-strided-src0.patch`, 6af219b6c) | v67 |
| 0292 | vulkan: hc_combine matcher rejects misaligned bindings (`0292-vulkan-hc-combine-misaligned-fallback.patch`, 75debcccc) | v67 |
| 0293 | qwen4exp: no load-time merged matmul while a LoRA adapter is attached (`0293-qwen4exp-merge-lora-fallback.patch`, 1a6f0385a) | v67 |
| 0294 | qwen4exp: merged matmul only for a container in a Vulkan device buffer (`0294-qwen4exp-merge-vulkan-only.patch`, f63a66f5f) | v67 |
| 0295 | llama-arch: record that `ssm_beta_alpha` is upstream's name and [beta \| alpha] row layout (`0295-qwen4exp-ssm-beta-alpha-layout-comment.patch`, e103215ae) | v67 |
| 0296 | tests: test-qsa-topk-nokeys forces `GGML_VK_QSA_TOPK_NOKEYS_MIN_ROWS=1` in the on arm (`0296-tests-qsa-topk-nokeys-min-rows-on-arm.patch`, c0d719593) | v67 |
| 0297 | vulkan: `GGML_VK_QSA_TOPK_NOKEYS_MIN_ROWS` default 1 (`0297-vulkan-qsa-topk-nokeys-min-rows-default-1.patch`, 8fe14cdf5) | v67 |
| 0298 | vulkan: coopmat1 mul_mm manual-fragment build + gfx11 layout probe + coopMatLoad `_cml` twins, coopMatLoad default (`0298-vulkan-cm1-manual-frag-layout-probe-cml-twins.patch`, 87837cfe0) | v68 |
| 0299 | vulkan: mul_mm register-prefetch K loop, 8-wide q6_K/q3_K/q8_0/q5_0 loaders, q4_K/q5_K f32 scale cache (`0299-vulkan-mul-mm-register-prefetch-8wide-loaders-scale-cache.patch`, bb9aa2fa1) | v68 |
| 0300 | vulkan: MoE routing-weight epilogue on the MUL_MAT_ID GEMM path (`0300-vulkan-mmid-routing-scale-epilogue-gemm.patch`, 74afb11d2) | v68 |
| 0304 | vulkan: rms_norm_ext shader variant (`0304-vulkan-rms-norm-ext-shader-variant.patch`, 091cf925c) | v68 |
| 0305 | vulkan: fuse RMS_NORM+SCALE (GDN q/k l2 norm) and RMS_NORM+MUL+SIGMOID+MUL / RMS_NORM+MUL+MUL (GDN gated output norm) (`0305-vulkan-fuse-rms-norm-scale-and-gated-norm.patch`, 05b01c20e) | v68 |
| 0306 | vulkan: `GGML_VK_GRAPH_ORDER_LOG=1` (`0306-vulkan-graph-order-log.patch`, 4cb07f4b0) | v68 |
| 0307 | tests: test-backend-ops RMS_NORM_SCALE / RMS_NORM_MUL_SIGMOID_MUL / RMS_NORM_MUL_MUL (+ _EXACT) (`0307-tests-rms-norm-fuse-ext-exact.patch`, c3ce4c1a8) | v68 |
| 0308 | spec: `LLAMA_SPEC_DRAFT_STOP_EOG=1` ends the draft-mtp chain at a drafted EOG (halogen H3, default off) + post-EOG draft counter (always on) (`0308-spec-draft-stop-eog.patch`, 568ed963c) | v68 |
| 0309 | spec: `LLAMA_SPEC_DRAFT_P_CHAIN=x` gates the draft-mtp chain on the product of the head's top-1 probabilities (halogen H1, default off) (`0309-spec-draft-p-chain.patch`, 269a682dc) | v68 |
| 0310 | server: `LLAMA_SPEC_DRAFT_DEPTH_AUTO=d0` per-slot draft depth from the acceptance history (halogen H2, default off) (`0310-server-spec-draft-depth-auto.patch`, 543162bf7) | v68 |
| 0311 | spec/server: deeper U7 drafts with early stop (halogen H5a `N_MAX_GREEDY` / H5b `Q_STOP`, default off) (`0311-spec-draft-n-max-greedy-q-stop.patch`, 6088c2eae) | v68 |
| 0312 | docs: speculative.md - the draft-mtp draft-chain knobs + `draft_n_post_eog` (`0312-docs-speculative-draft-knobs.patch`, 7f6fb79de) | v68 |
| 0313 | qwen4exp: merged projection matmul only on devices with verified mat-vec M-invariance (`0313-qwen4exp-merge-radv-device-gate.patch`, 0d2407256) | v68 |
| 0314 | vulkan: QSA top-k nokeys CHECK word per context (`0314-vulkan-qsa-topk-nokeys-check-per-context.patch`, 9e64e717d) | v68 |
| 0315 | vulkan: cm1 mul_mm pipeline rename only when the name differs (`0315-vulkan-cm1-pipeline-rename-only-when-differs.patch`, 3b2de85a1) | v68 |
| 0316 | vulkan: MUL_MAT_ID + MUL GEMM fusion falls back to the unfused GEMM + MUL instead of asserting (`0316-vulkan-mmid-scale-epi-fallback-unfused.patch`, 9d238a6fc) | v68 |
| 0317 | vulkan: mul_mat_id aligned B loads skip the columns past the tile's rows (`0317-vulkan-mmid-aligned-b-loads-tile-rows.patch`, cf07de908) | v68 |
| 0318 | vulkan: mul_mm mul_mat_id pipelines take their 6-buffer count at the call sites (`0318-vulkan-mmid-mm-param-count-call-sites.patch`, d3d9bffea) | v68 |
| 0319 | vulkan: cm1_manual_frag verdict as one enum (`0319-vulkan-cm1-manual-frag-verdict-enum.patch`, 250ec3728) | v68 |
| 0320 | spec: `LLAMA_SPEC_DRAFT_Q_STOP` (H5b) stop made draw-independent = distribution-exact (`0320-spec-draft-q-stop-draw-independent.patch`, 2217dddc3) | v68 |
| 0321 | server: H2 auto depth judged against the effective n_max (after the H5a greedy cap) (`0321-server-depth-auto-effective-n-max.patch`, c72f3ba4e) | v68 |
| 0322 | server: H2 auto depth floored at min(`--spec-draft-n-min`, n_cfg) (`0322-server-depth-auto-floor-n-min.patch`, b702dffea) | v68 |
| 0323 | spec: `spec_env_prob` strict plain decimal DIGITS[.DIGITS], explicit 0 = off (`0323-spec-env-prob-strict-decimal.patch`, ca6c4b840) | not in an image |
| 0324 | server: fresh-tail counts (n_committed_in / n_fresh_draft / n_matched / n_fresh_acc) computed once (`0324-server-fresh-tail-hoist.patch`, a6dd97178) | v68 |
| 0325 | vulkan: `ggml_vk_can_fuse_rms_norm_mul2` evaluated once per RMS_NORM node (`0325-vulkan-rms-norm-mul2-once.patch`, dc70e392b) | v68 |
| 0326 | labels: H5a = `LLAMA_SPEC_DRAFT_N_MAX_GREEDY`, H5b = `LLAMA_SPEC_DRAFT_Q_STOP` (`0326-spec-label-h5a-h5b.patch`, ef54c1437) | v68 |
| 0327 | server: H5a `LLAMA_SPEC_DRAFT_N_MAX_GREEDY` clamped to [`--spec-draft-n-min`, `--spec-draft-n-max`] (`0327-server-spec-n-max-greedy-clamp-n-min.patch`, 6e717ac37) | v68 |
| 0328 | server: always-on `draft_n_eog_rejected` (`0328-server-draft-n-eog-rejected.patch`, 1fdbc12ac) | v68 |
| 0329 | server: `draft_n_eog_rejected` does not count a drafted EOG the target matched (`0329-server-draft-n-eog-rejected-matched-eog.patch`, f3cbd94cb) | v68 |
| 0330 | server: asynchronous + range-relative delta disk-cache save, save / load timings in /metrics (SC2, 0264 commit 1 re-based onto v68) (`0330-server-async-delta-save-v69.patch`, 666415db1) | v69 |
| 0331 | server: SC2 review r3-r14 + astra package fixes on v68 (`0331-server-async-delta-save-review-fixes-v69.patch`, c72e9622e) | v69 |
| 0333 | vulkan: the coopmat1 mul_mm manual-fragment build, its layout probe and `GGML_VK_CM1_MANUAL_FRAG` removed (R152: manual-frag = default within noise) (`0333-vulkan-cm1-manual-frag-removed-r152.patch`, d2ca058f4) | v69 (class A) |
| 0335 | T2 step 1 = host-phase diet of the speculative round, `LLAMA_SPEC_OVERLAP=1` (default 0 = v68) (`0335-t2-seq-rm-counted-host-split-v69.patch`, b7bbcecfd) | v69 |
| 0336 | vulkan: `GGML_VK_F32ACC_SCOPE=all\|trunk` (`0336-vulkan-f32acc-scope-trunk.patch`, f4c73e98f) | v69 |
| 0337 | speculative: H3 `LLAMA_SPEC_DRAFT_STOP_EOG=1` keeps an EOG-shortened sampled draft below `--spec-draft-n-min` with its full q (`0337-spec-h3-stop-eog-keeps-short-sampled-draft.patch`, e82176341) | v69 |
| 0338 | server: always-on `draft_n_short_discarded` / `draft_n_short_eog_discarded` (`0338-server-draft-n-short-discarded.patch`, 34e4f8703) | v69 |
| 0339 | tests: `test-spec-h3-exact` (`0339-tests-spec-h3-exact.patch`, 3ef1799ab) | v69 |
| 0340 | vulkan: `GGML_VK_F32ACC=1` = f32 accumulator for every cm1 matmul (`0340-vulkan-f32acc-knob.patch`, d4a4cbfc7) | v69 |
| 0341 | server: `LLAMA_SPEC_OVERLAP` in the disk-cache exact env list (`0341-server-cache-env-exact-spec-overlap.patch`, 70a7d1383) | v69 |
| 0342 | server: `--cache-disk-async 0` keeps the v68 block cut (`0342-server-sync-save-v68-block-cut.patch`, ee606dc24) | v69 |
| 0343 | speculative: the H3 EOG exemption from the n_min clear only while the effective cap >= n_min (`0343-spec-h3-eog-exempt-cap-ge-n-min.patch`, d5ca8ebe8) | v69 |
| 0344 | server: a failed finalizer-task enqueue at the end of an async save's copy fails the job and ends it on the server thread (`0344-server-async-finalize-enqueue-failure.patch`, 77f6504a9) | v69 |
| 0345 | vulkan: `GGML_VK_F32ACC` never active on a coopmat2 device (`0345-vulkan-f32acc-not-on-coopmat2.patch`, b69b69dcc) | v69 |
| 0346 | server/llama: incremental asynchronous disk-cache save `--cache-disk-incr` (env `LLAMA_ARG_CACHE_DISK_INCR`, default off, needs `--cache-disk-async`, outside the cache key); per-cell modification clock, `since` writer (`0346-server-incremental-disk-save-v69.patch`, d7add6cd3) | v69 |
| 0347 | vulkan: honest proof for `GGML_VK_F32ACC_SCOPE=trunk` (`0347-vulkan-f32acc-scope-trunk-exclusion-proof.patch`, ff67c7683) | v70 |
| 0348 | ggml: `ggml_gated_delta_net_set_replay(gdn, stash, ctl)` (`0348-ggml-gdn-commit-by-replay-op.patch`, bbdce3373) | v70 |
| 0349 | llama: qwen4exp GDN states committed by replay, `LLAMA_GDN_REPLAY=1` (default off) (`0349-llama-qwen4exp-gdn-replay-knob.patch`, 0ba03c05c) | v70 |
| 0350 | tests: `test-gdn-replay perf` (`0350-tests-gdn-replay-perf.patch`, eb53471f7) | v70 |
| 0351 | llama: GDN replay review fixes (`0351-llama-gdn-replay-review-fixes.patch`, b421dae25) | v70 |
| 0352 | server: `LLAMA_GDN_REPLAY` exact-listed in `CACHE_ENV_EXACT` (`0352-server-gdn-replay-exact-env.patch`, 0bea02508) | v70 |
| 0353 | llama: the ON_DEVICE state writer copies through the views of its own capture (`0353-llama-ondevice-writer-fresh-views.patch`, 9fde956fa) | not in an image |
| 0354 | llama: gdn replay `seq_cp` materialises a pending R / P rollback of its source (`0354-llama-gdn-replay-seqcp-normalise-rp.patch`, f6476128f) | not in an image |
| 0355 | llama: gdn replay snapshot admission (`0355-llama-gdn-replay-snapshot-admission.patch`, 7816ec820) | not in an image |
| 0356 | llama: gdn replay refused under `llama_memory_hybrid_iswa` (`0356-llama-gdn-replay-iswa-refuse-ondevice-test.patch`, 93f631343) | not in an image |
| 0357 | tests: test-gdn-replay (`0357-tests-gdn-replay-v70-1-fixes.patch`, cef01a839) | not in an image |
| 0360 | vulkan: QSA top-k v3 = block-weighted onepass of the nokeys cell form, knob `GGML_VK_QSA_TOPK_V3` (default off) (`0360-vulkan-qsa-topk-v3-block-weighted.patch`, 98041274c) | v70 |
| 0361 | vulkan: `GGML_VK_QSA_TOPK_V3` defaults ON on gfx1151, OFF elsewhere (`0361-vulkan-qsa-topk-v3-default-gfx1151.patch`, 3c6bc366f) | v70 |
| 0362 | tests: test-qsa-topk-onepass NEGCTL verdict (`0362-tests-qsa-topk-v3-negctl-eval.patch`, d009b09ad) | v70 |
| 0363 | vulkan: `GGML_VK_QSA_TOPK_V3_MIN_ROWS` (default 16) (`0363-vulkan-qsa-topk-v3-min-rows.patch`, 03599f20a) | v70 |
| 0364 | tests: test-qsa-topk-onepass partly-visible-block witness only for selections of >= 6 rows (`0364-tests-qsa-topk-v3-mixed-witness-rows.patch`, 6c410db5a) | not in an image |
| 0370 | server: SC3 test hooks + status (`0370-server-sc3fix-test-hooks-status-device-read.patch`, 5e9a083e5) | v70 |
| 0371 | llama: the K-shift marks every K row of every stream modified (`0371-llama-sc3-kshift-marks-every-row.patch`, 5cbc654bd) | v70 |
| 0372 | server: SC3 reuse claims after every allocation (`0372-server-sc3-reuse-claim-after-alloc.patch`, 39f569ad9) | v70 |
| 0373 | server: SC3 record build failure at a commit drops the record, the commit finishes (`0373-server-sc3-record-failure-finishes-commit.patch`, c680c3f31) | v70 |
| 0374 | server: a block dropped as damaged (`blob_drop_copy`) while a save in flight claims it fails that save at its commit (`0374-server-drop-of-claimed-block-fails-claimant.patch`, 6b27483ee) | v70 |
| 0375 | tests: sc3fix tests 1 / 4 setup (long parts so the divergence saves; held job = 3) (`0375-tests-sc3fix-test-setup.patch`, f38b2c852) | v70 |
| 0376 | tests: test 1 reads the slot context from /props (`0376-tests-sc3fix-test1-props-n-ctx.patch`, b5ef0bf03) | v70 |
| 0377 | tests: test 1 sends a token prompt cut to n_ctx − 200 (`0377-tests-sc3fix-test1-token-prompt.patch`, 47d474b98) | v70 |
| 0378 | tests: test 4 first gives slot 1 a token prefix of A + B1 sized from /tokenize, so its lookup does not wait for job 3 (`0378-tests-sc3fix-test4-slot1-prefix-no-wait.patch`, 09d3375f7) | v70 |
| 0379 | tests: test 4 holds job 4's first block write (`0379-tests-sc3fix-test4-hold-job4-write.patch`, 94c175d52) | v70 |
| 0380 | tests: sc3fix test 4 runs one save worker (threads=1); still failed, item 4 fix unproven by this test, SC3 stays default off (`0380-tests-sc3fix-test4-one-worker.patch`, 8fa366876) | v70 |
| 0381 | tests: sc3fix test 4 reaches the claim path (E1 saved first, slot 1 prefix loads once job 3 is in flight) + probe arm; after5 2 passed, negative control failed as required, item 4 proven (`0381-tests-sc3fix-test4-claim-path.patch`, e0c36d85d) | v70 |
| 0382 | qwen4exp: `build_qsa_chunked` writes each chunk into one [hd, n_tps, n_stream] output by SET_ROWS (`0382-qwen4exp-qsa-chunked-set-rows.patch`, 807e3b324) | v71 (class EXACT) |
| 0383 | qwen4exp: `build_qsa_pool` sums strided member views (`0383-qwen4exp-qsa-pool-strided-views.patch`, 20c9b7682) | v71 (class EXACT) |
| 0384 | qwen4exp: indexer q reshaped without ggml_cont (`0384-qwen4exp-indexer-q-no-cont.patch`, 794afea0c) | v71 (class EXACT) |
| 0385 | vulkan: `GGML_VK_QSA_BIAS_FOLD` (default on) (`0385-vulkan-qsa-bias-fold.patch`, 9d52b3427) | v71 (class EXACT) |
| 0386 | vulkan: `GGML_VULKAN_QSA_BIAS_FOLD_NEGCTL` build option (tests only) (`0386-vulkan-qsa-bias-fold-negctl.patch`, 49bc01e22) | v71 (class EXACT) |
| 0387 | qwen4exp: `build_qsa_select` keeps a folded QSA_BIAS node's tables alive (`0387-qwen4exp-qsa-select-bias-fold-keep-alive.patch`, 842c81333) | v71 (class EXACT) |
| 0388 | tests: QSA_SCORE_EXACT bias modes 3..5 (shared node, poisoned stale plane, identity rows) + `GGML_TEST_QSA_SCORE_HASH` (`0388-tests-qsa-score-exact-bias-modes.patch`, 70c26029c) | v71 (class tests) |
| 0389 | qsa: graph-side bias fold (`0389-qsa-graph-side-bias-fold.patch`, a42b5e4b4) | v71 (class EXACT) |
| 0390 | qwen4exp: build_qsa_chunked first chunk destination = ggml_pad node (A71 review Major); reverted by 0392 (+52..+80 MiB compute buffer) (`0390-qwen4exp-qsa-chunked-first-chunk-pad.patch`, b18dc4603) | v71 (class EXACT) |
| 0391 | pkg11 review fixes (`0391-pkg11-review-fixes.patch`, b71a47ee3) | v71 (class EXACT) |
| 0392 | Revert of 0390 (A71 compute-buffer table: the pad node costs more peak than the leaf) (`0392-revert-qwen4exp-qsa-chunked-first-chunk-pad.patch`, be1846fd5) | v71 (class EXACT) |
| 0393 | tests: test-qsa-topk-onepass partly-visible-block witness only for selections of >= 6 rows (`0393-tests-qsa-topk-v3-mixed-witness-rows-v71.patch`, afb498a20) | v71 (class tests) |
| 0394 | vulkan: QSA top-k v3 stage 2 step 1 (`0394-vulkan-qsa-topk-v3-summary-once.patch`, e5c847bf5) | v71 (class EXACT) |
| 0395 | vulkan: QSA top-k v3 stage 2 step 2 (`0395-vulkan-qsa-topk-v3-select-sort.patch`, f27c29546) | v71 (class EXACT) |
| 0396 | vulkan: `GGML_VK_QSA_TOPK_V3_MIN_ROWS` default 16 → 2 (`0396-vulkan-qsa-topk-v3-min-rows-2.patch`, 3a48e743f) | v71 (class EXACT) |
| 0397 | llama: the ON_DEVICE state writer copies through the views of its own capture (gdn replay snapshot use-after-free) (`0397-llama-ondevice-writer-fresh-views-v71.patch`, ae99b7f77) | v71 (class EXACT) |
| 0398 | llama: gdn replay `seq_cp` materialises a pending R / P rollback of its source before sharing the cell (`0398-llama-gdn-replay-seqcp-normalise-rp-v71.patch`, 9534ff294) | v71 (class EXACT) |
| 0399 | llama: gdn replay snapshot admission (`0399-llama-gdn-replay-snapshot-admission-v71.patch`, 75c90ed2f) | v71 (class EXACT) |
| 0400 | llama/tests: gdn replay refused under the hybrid iswa memory; repeated ON_DEVICE checkpoint test with allocator churn (`0400-llama-gdn-replay-iswa-refuse-ondevice-test-v71.patch`, e527f1591) | v71 (class EXACT) |
| 0401 | tests: test-gdn-replay - positions after the round trip, rollback → seq_cp oracle ignores sequence-id bytes, progress lines (`0401-tests-gdn-replay-v70-1-fixes-v71.patch`, d0b3d0375) | v71 (class tests) |
| 0402 | llama: `LLAMA_GDN_REPLAY` default ON on gfx1151 (`0402-llama-gdn-replay-default-gfx1151.patch`, 0a40e8a43) | v71, on gfx1151 (class EXACT) |
| 0403 | server: `GGML_VK_QSA_BIAS_FOLD(_MUTANT)` and `GGML_VK_QSA_TOPK_V3_MIN_ROWS` exact-listed in `CACHE_ENV_EXACT` (`0403-server-qsa-bias-fold-min-rows-exact-env.patch`, e3cad2ed3) | v71 (class EXACT) |
| 0404 | vulkan: only the table form of QSA_SCORE folds the bias (`0404-vulkan-qsa-bias-fold-table-form-only.patch`, dfc811f02) | v71 (class EXACT) |
| 0405 | ggml-cpu: out-of-range QSA query rows give -inf (`0405-ggml-cpu-qsa-out-of-range-rows-neginf.patch`, f5a878231) | v71 (class EXACT) |
| 0406 | tests/vulkan: QSA top-k v3 summary growth (`0406-tests-vulkan-qsa-topk-v3-summary-growth.patch`, 0fbc0d744) | v71 (class EXACT) |
| 0407 | llama/vulkan: gdn replay snapshot admission - per-heap free clamped at 0 (`0407-llama-vulkan-gdn-snapshot-admission-heap-clamp.patch`, 8bcde80da) | v71 (class EXACT) |
| 0408 | tests: test-qwen4exp-hc-merge-kproof - P3 K-proof of hc_down + hc_inject merged vs separate (real weights, bitwise) (`0408-tests-qwen4exp-hc-merge-kproof-p3.patch`, 34fa25dcd) | v72 (class tests) |
| 0409 | vulkan: ggml_vk_mul_mat_q_f16_plan + "ggml_backend_dev_mul_mat_plan" / "ggml_backend_dev_mul_mat_rows_merge_exact" (TAG_MM_PLAN) (`0409-vulkan-mul-mat-plan-query.patch`, 5fe2a92a4) | v72 (class EXACT) |
| 0410 | qwen4exp: P3a - hc_inject merged with hc_down above MERGE_MAX_N where the Vulkan plan says bit-identical (LLAMA_QWEN4EXP_MERGE_PLAN) (`0410-qwen4exp-p3a-hc-inject-merge-plan.patch`, 1fc73d6c6) | v72 (class EXACT) |
| 0411 | tests: test-qwen4exp-hc-merge-kproof - P3a plan query (MERGE / separate per n, PASS iff every MERGE n bit-equal), forced negctl, stronger mutant (`0411-tests-qwen4exp-hc-merge-kproof-p3a-plan.patch`, a0b011ab4) | v72 (class tests) |
| 0412 | vulkan: hc_tail_mix.comp - the qwen4exp hc_mix tail (SIGMOID_MUL + MULTI_ADD_SCALE) in one shader, negctl mutants 1..6 (`0412-vulkan-hc-tail-mix-shader.patch`, 2ea051f96) | v72 (class EXACT) |
| 0413 | vulkan: GGML_VK_HC_TAIL_FUSE (default on) - recognise and dispatch the hc_mix tail fusion (`0413-vulkan-hc-tail-fuse.patch`, 914eebec4) | v72 (class EXACT) |
| 0414 | tests: test-vk-hc-tail - hc_mixed bytes of the hc_mix tail over n x sublayer fixtures (old vs fused, mutants) (`0414-tests-vk-hc-tail.patch`, b4d1f66b1) | v72 (class tests) |
| 0415 | vulkan: rms_norm_hc_combine_f32 - the hc_combine expression as the RMS_NORM_MUL input load, same reduction lines (`0415-vulkan-rms-norm-hc-combine-shader.patch`, 0a32d6b40) | v72 (class EXACT) |
| 0416 | vulkan: hc_combine_rms fusion - HC_COMBINE + the next RMS_NORM_MUL (hc_norm) in one dispatch at any row count (`0416-vulkan-hc-combine-rms-fusion.patch`, 872b63aa5) | v72 (class EXACT) |
| 0417 | tests: HC_COMBINE_RMS_EXACT - hc_combine_rms against the v70 pair, bitwise, n 1/9/64/1020/2044/2048 x contiguous/strided inject (`0417-tests-hc-combine-rms-exact.patch`, a92dc8c36) | v72 (class tests) |
| 0418 | vulkan: hc_combine_rms - GGML_VK_FUSION_DIAG names the source an hc_norm overlap refused the fusion on (`0418-vulkan-hc-combine-rms-fusion-diag.patch`, 3da5075cf) | v72 (class EXACT) |
| 0419 | server: LLAMA_SPEC_OVERLAP=2 - T2 step 2 (O1): streamed partials of a speculative round sent in the next verify submit..sync window (`0419-server-spec-overlap-2-o1.patch`, c704b0325) | v72 (class EXACT) |
| 0420 | vulkan: GGML_VK_PREWARM_SHAPES (default on) - compile the matmul pipelines of the other decode widths and prefill tiles in the first graph calls (`0420-vulkan-prewarm-shapes.patch`, de35d2dab) | v72 (class EXACT) |
| 0421 | ggml: MUL_MAT_ROWS takes an F16 store (CPU: F16 gather + the F16 x F32 mul_mat) (`0421-ggml-mul-mat-rows-f16-store.patch`, 5cf68fb96) | v72 (class EXACT) |
| 0422 | vulkan: MUL_MAT_ROWS with an F16 store at mat-vec widths - mul_mat_vec_rows_f16_f32_f32, the row-id twin of the F16 x F32 mat-vec (`0422-vulkan-mul-mat-vec-rows-f16.patch`, 1136198ad) | v72 (class EXACT) |
| 0423 | tests: MUL_MAT_ROWS_EXACT / MUL_MAT_ROWS with an F16 store at the mat-vec widths (N 1 / 4 / 8, two streams, deployed-depth pools) (`0423-tests-mul-mat-rows-exact-f16.patch`, 8cbd3b7f0) | v72 (class tests) |
| 0424 | qwen4exp: LLAMA_QSA_IDX_F16_DECODE (default 0) - the mat-vec-width indexer score reads the f16 mirror (class B) (`0424-qwen4exp-qsa-idx-f16-decode-default-off.patch`, ab1afefe7) | v72 (class EXACT) |
| 0425 | vulkan: default-path proof lines hc_tail_fuse / add_rms_rows (WARN, once per device) (`0425-vulkan-hc-tail-fuse-add-rms-rows-proof-lines.patch`, 4c0116cb1) | v72 (class EXACT) |
| 0426 | server: CACHE_ENV_EXACT += GGML_VK_HC_TAIL_FUSE, GGML_VK_ADD_RMS_ROWS, LLAMA_QWEN4EXP_MERGE_PLAN (class A, not in the disk-cache key) (`0426-server-cache-env-exact-pkg12-knobs.patch`, 019f4de77) | v72 (class EXACT) |
| 0427 | vulkan: hc_combine_rms matcher runs the generic overlap veto for its 9-op chain, so an overlap falls back to HC_COMBINE (`0427-vulkan-hc-combine-rms-overlap-fallback-hc-combine.patch`, 6bd863a2a) | v72 (class EXACT) |
| 0428 | vulkan: prewarm_shapes hands the mul_mm selector the dispatch's B type (post-conversion f16 / bf16), not raw f32 (`0428-vulkan-prewarm-shapes-dispatch-b-type.patch`, a450e8c3d) | v72 (class EXACT) |
| 0429 | vulkan: hc_tail_mix fuses only where the old path's stream sum is a MULTI_ADD (device->multi_add + the multi_add pattern veto) (`0429-vulkan-hc-tail-fuse-requires-multi-add.patch`, 1fad15986) | v72 (class EXACT) |
| 0430 | qwen4exp: P3a merge-plan mode and the merge_exact proc pointer per device, not first-call function statics (`0430-qwen4exp-merge-plan-per-device.patch`, 0d3c6e70a) | v72 (class EXACT) |
| 0431 | qwen4exp: P3a per-n decision line at WARN for the first 8 distinct decisions, INFO after (`0431-qwen4exp-merge-plan-per-n-warn-cap.patch`, 7355dfb41) | v72 (class EXACT) |
| 0432 | server: LLAMA_SPEC_OVERLAP=2 - drop a cancelled slot's queued partials, reset spec_defer_send on unwind, send_us only for drafting slots (`0432-server-spec-overlap-2-cancel-unwind-send-us.patch`, aa25a9c4a) | v72 (class EXACT) |
| 0433 | cmake: LLAMA_QSA_IDX_F16_NEGCTL option (tests only) defines the stale-mirror mutant in libllama (`0433-cmake-llama-qsa-idx-f16-negctl.patch`, cfce87037) | v72 (class tests) |
| 0434 | vulkan: prewarm_shapes derives the MUL_MAT precision as the dispatch does (f32acc trunk) (`0434-vulkan-prewarm-shapes-f32acc-trunk-prec.patch`, c731bbd89) | v72 (class EXACT) |
| 0435 | server: LLAMA_QWEN4EXP_MERGE_PLAN enters the disk-cache key when GGML_VK_MM_MERGE_FORCE is on (`0435-server-cache-key-merge-plan-semantic-under-mm-merge-force.patch`, b22d00ee5) | v72 (class EXACT) |
| 0436 | qwen4exp: the LLAMA_QSA_IDX_F16_NEGCTL mutant skips the mirror write only with LLAMA_QSA_IDX_F16_DECODE on (`0436-qwen4exp-qsa-idx-f16-negctl-gated-on-knob.patch`, f068b9c2a) | v72 (class tests) |
| 0437 | vulkan: the hc_tail_fuse proof line prints the effective gate (flag && multi_add && no multi_add pattern veto) (`0437-vulkan-hc-tail-fuse-proof-line-effective-gate.patch`, 38fccaa22) | v72 (class EXACT) |
| 0438 | vulkan: hc_tail_mix also requires the old path's MULTI_ADD to cover the same num_adds ADDs (`0438-vulkan-hc-tail-fuse-requires-legacy-multi-add-match.patch`, 608af6ea8) | v72 (class EXACT) |
| 0439 | vulkan: coopmat1 int8 MMQ clamps the A prefetch to end_k and zeroes the A scale past end_k (upstream #30283) (`0439-vulkan-mmq-cm1-int8-a-prefetch-clamp-end-k.patch`, fa01c42da) | v73 (class Q) |
| 0440 | server: restore the spec checkpoint for drafts longer than n_rs_seq (upstream #31350) (`0440-server-spec-checkpoint-drafts-longer-than-n-rs-seq.patch`, 5cbb5f3ba) | v73 (class EXACT) |
| 0441 | tests: test-speculative-rejection-sampling - the draft's rejection sampling reproduces the target distribution (upstream #30213) (`0441-tests-speculative-rejection-draft-sampling.patch`, 06b5e170a) | v73 (class tests) |
| 0442 | llama/server: DRY sequence breakers capped (upstream #31035) (`0442-llama-dry-sequence-breaker-cap.patch`, 1d648be95) | v73 (class Q) |
| 0443 | gguf-py: np_roundf keeps the sign (upstream #31310) (`0443-gguf-py-np-roundf-sign.patch`, 3f3cd3853) | v73 (class S) |
| 0444 | vulkan: D3 shexp_tail - MUL(shexp, gate) + ADD(moe_out) in one dispatch at <= 32 rows, knob GGML_VK_DECODE_FUSE (`0444-vulkan-d3-shexp-tail.patch`, 805df0e1d) | v73 (class EXACT) |
| 0445 | vulkan: D3 shexp_glu_sig - the shared expert's GLU and its [1, T] gate SIGMOID in one dispatch (`0445-vulkan-d3-shexp-glu-sig.patch`, 65be40927) | v73 (class EXACT) |
| 0446 | vulkan: D3 gdn_qk_gate - the GDN q / k l2 norms and the decay pre-chain ADD + SOFTPLUS + MUL in one dispatch (`0446-vulkan-d3-gdn-qk-gate.patch`, f11ba1961) | v73 (class EXACT) |
| 0447 | vulkan: D3 review fixes - shexp_glu_sig refuses cross-node overlap and non-[1, T] sigmoids, gdn_qk_gate caps its range at 13 nodes (`0447-vulkan-d3-review-fixes.patch`, f94adda1c) | v73 (class EXACT) |
| 0448 | vulkan: D3 forward declaration of ggml_vk_tensors_overlap (compile fix) (`0448-vulkan-d3-overlap-forward-decl.patch`, 62fcae748) | v73 (class EXACT) |
| 0449 | server: CACHE_ENV_EXACT += GGML_VK_DECODE_FUSE (not in the disk-cache key) (`0449-server-cache-env-exact-decode-fuse.patch`, 67d0f7327) | v73 (class EXACT) |
| 0450 | vulkan: decode_fuse proof line once per device (on / off and single-fusion refusals) (`0450-vulkan-decode-fuse-proof-line.patch`, 9c9d9cb05) | v73 (class EXACT) |
| 0451 | tests: DECODE_FUSE_EXACT bitwise cases + build option GGML_VULKAN_DECODE_FUSE_MUTANT (tests only) (`0451-tests-decode-fuse-exact-mutant.patch`, 60076f3de) | v73 (class tests) |
| 0452 | vulkan: gdn_qk_gate refuses cross-branch dependencies inside its range (`0452-vulkan-gdn-qk-gate-refuses-cross-branch-dependencies.patch`, e60ea0661) | v73 (class EXACT) |
| 0453 | vulkan: gdn_qk_gate runs the generic overlap veto in its matcher, so the legacy fusions still apply on refusal (`0453-vulkan-gdn-qk-gate-overlap-preflight-legacy-fallback.patch`, 797db1503) | v73 (class EXACT) |
| 0454 | cmake: GGML_VULKAN_DECODE_FUSE_MUTANT forwarded to the shader generator + a stamp the D3 shaders depend on (`0454-cmake-decode-fuse-mutant-forward-and-stamp.patch`, 2cb1cd3ef) | v73 (class build) |
| 0455 | tests: DECODE_FUSE_EXACT fusion witness - exact per-case GGML_VK_FUSION_COUNT deltas (`0455-tests-decode-fuse-exact-fusion-witness.patch`, f7d85e664) | v73 (class tests) |
| 0456 | tests: DECODE_FUSE_EXACT case gdn_qk_gate_views (RESHAPE nodes between the norms and the gate, must fuse) (`0456-tests-decode-fuse-exact-views-case.patch`, 5f732f95b) | v73 (class tests) |
| 0457 | vulkan: gdn_qk_gate refuses view_src storage aliases between what it reads and writes, OP_NONE included (`0457-vulkan-gdn-qk-gate-refuses-view-src-storage-alias.patch`, b7d362d57) | v73 (class EXACT) |
| 0458 | tests: DECODE_FUSE_EXACT case gdn_qk_gate_aliasroot (must refuse) (`0458-tests-decode-fuse-exact-aliasroot-case.patch`, 7597206a9) | v73 (class tests) |
| 0469 | webui: the agentic bubble's Fork / Continue act on the flow's last message; rule 3 detects a mid-sentence cut (`0469-webui-agentic-fork-continue-targets.patch`, 59249622a) | v74 (class webui) |
| 0470 | webui: review r1 - echo-aware manual Continue join, rule 3 judges the last line, no Fork while the flow streams (`0470-webui-continuation-echo-join-rule3-review-fixes.patch`, f3fc8679f) | v74 (class webui) |
| 0471 | webui: review r2 - Continue / Fork retarget in the classifier and the fork store, one echo-aware join (`0471-webui-review-round2-fixes.patch`, ba617c534) | v74 (class webui) |
| 0472 | webui: review r3 - a completed stream ending inside the echo keeps the partial but is flagged (`0472-webui-astra-r2-fixes.patch`, 7508dfb64) | v74 (class webui) |
| 0473 | webui: Copy on an agentic bubble copies the flow's final answer (`0473-webui-agentic-copy-target.patch`, 2dac0029a) | v74 (class webui) |
| 0474 | webui: rule 3 drops the fence-fragment heuristic and its stoplist (last-line rule only) (`0474-webui-rule3-drop-fence-fragment-stoplist.patch`, e5f793eae) | v74 (class webui) |
| 0475 | chat: the qwen3 prefill continuation renders the reasoning/content boundary as generated (lstrip; a trailing newline kept, else trim + one) (`0475-chat-qwen3-continuation-reasoning-boundary-as-generated.patch`, efaf7e377) | v75 (class prompt rendering, by design) |
| 0476 | templates: `qwen3.8-flash-next-preserve-ws.jinja` and `qwen3.8-flash-next-gsq-preserve-ws.jinja` = the GGUF templates with the history reasoning boundary as 0475, served by `--chat-template-file` (`0476-templates-qwen38-flash-next-preserve-ws.patch`, 573775690) | v75 (class prompt rendering, by design) |
| 0477 | server: the disk cache saves a finished reply whose tail a pre-encode / next turn would overwrite (temporary rule); the stop line logs the EOG id (`0477-server-disk-cache-save-finished-reply-tail-eog-id.patch`, eb1b21a1d) | v75 (class EXACT) |
| 0478 | server: `--chat-template` / `--chat-template-file` and their env forms never reach the disk-cache fingerprint (`0478-server-disk-cache-fingerprint-chat-template-neutral.patch`, 3e7702978) | v75 (class EXACT) |
| 0479 | server: `--drift-guard off\|stop` (env `LLAMA_ARG_DRIFT_GUARD`, default off) + per-request `drift_guard` param, no behaviour yet (`0479-server-drift-guard-flag-per-request-param.patch`, 0182b059b) | v75 (class EXACT) |
| 0480 | server: drift guard - a duplicate think-close in the content phase ends the reply (`STOP_TYPE_THINK_REENTER`); MTP carry re-picked after the trim (`0480-server-drift-guard-think-reenter-stop.patch`, 91664b4a4) | v75, off (untriggered: sampled ids unchanged) |
| 0481 | server: `think_reenter` in every serializer (`finish_reason` stop, `stop_type` in native / OAI / Anthropic responses) (`0481-server-think-reenter-serializers.patch`, 51ea20fd1) | v75, off (untriggered: replies byte-identical) |
| 0482 | tests: drift guard (`test-drift-guard`), MTP carry after a trim (`test-mtp-carrier` case 5), server e2e `test_drift_guard.py` (`0482-tests-drift-guard.patch`, 844612c67) | v75 (class tests) |
| 0483 | server: `--drift-guard` / `LLAMA_ARG_DRIFT_GUARD` are disk-cache fingerprint neutral (`0483-server-disk-cache-fingerprint-drift-guard-neutral.patch`, 8600cc61a) | v75 (class EXACT) |
| 0484 | server README: limits of the reasoning-boundary rendering, the finished-reply save and the template fingerprint exemption (docs only) (`0484-server-readme-reasoning-boundary-save-limits.patch`, f4f390d65) | v75 (class docs) |
| 0485 | webui: drift guard - parse `stop_type` next to `finish_reason` and record both on the message (`0485-webui-drift-guard-stop-type-recorded.patch`, 04ab962e5) | v75 (class webui) |
| 0486 | webui: drift guard - one bounded content-phase continuation after a `think_reenter` stop (`0486-webui-drift-guard-content-phase-continuation.patch`, 4a55d9173) | v75 (class webui) |
| 0459 | ggml: fp16 / bf16 row conversions index with `int64_t` (an `int` overflowed past 2^31 elements); export-lora keeps BF16 tensors BF16 (upstream #31609) (`0459-ggml-fp16-bf16-row-int64-index-export-lora-bf16.patch`, 4e6bedeca) | v76 (upstream port; same values below 2^31) |
| 0460 | ggml: `ggml_roll` bounds asserts without signed overflow (upstream #30375) (`0460-ggml-roll-bounds-check-no-signed-overflow.patch`, 12641f0a7) | v76 (upstream port; asserts only) |
| 0461 | gguf: the writer writes host-buffer tensor data straight from `t->data`, no staging vector (upstream #31144) (`0461-gguf-writer-host-buffer-tensors-without-staging.patch`, a7f4d5f47) | v76 (upstream port; same file bytes) |
| 0462 | gguf-py: `SpecialVocab` validates every pair of a list-format `merges` (upstream #31631) (`0462-gguf-py-validate-every-tokenizer-merge-pair.patch`, 1cc637715) | v76 (upstream port; conversion only) |
| 0463 | tools: `llama-gguf-split --merge` refuses shards of a different split (upstream #31579) (`0463-gguf-split-reject-mismatched-shards.patch`, ed72ffc52) | v76 (upstream port; tool) |
| 0464 | cmake: test-backend-ops links Threads explicitly (upstream #31414) (`0464-cmake-tests-explicit-thread-linkage.patch`, 7904ff6db) | v76 (upstream port; build) |
| 0465 | vulkan: `supports_op` skips the buffer-size pre-check for non-compute ops (NONE / VIEW / RESHAPE / PERMUTE / TRANSPOSE) (upstream #31114) (`0465-vulkan-supports-op-skip-size-precheck-none-view.patch`, dfcabe1d2) | v76 (upstream port; placement unchanged) |
| 0466 | qwen4exp: the conv-state tail is written by `ggml_cpy` from the strided view, without an intermediate `ggml_cont` (upstream #31443) (`0466-qwen4exp-conv-tail-cpy-without-cont.patch`, c02053619) | v76 (upstream port; graphs with MTP on are identical) |
| 0467 | ggml: a view is bounded by the bytes its strides reach; strided views assert a dim-0-contiguous source (upstream #31584) (`0467-ggml-view-bounds-by-strides-dim0-contiguous.patch`, d75fd8702) | v76 (upstream port; asserts only) |
| 0468 | vulkan: NVFP4 `ue4m3_fp32_lut` 128 -> 256 entries (shared-memory out-of-bounds read) (upstream #31079) (`0468-vulkan-nvfp4-ue4m3-lut-256.patch`, e2f36b876) | v76 (upstream port; NVFP4 pipelines only) |
| 0487 | vulkan: a synchronous staged read larger than `GGML_VK_SYNC_READ_CHUNK_MIB` streams through a 2 x 32 MiB staging ring instead of growing the staging buffer to the whole read (about 545 MiB GTT kept after a 1M save before) (`0487-vulkan-sync-read-chunked-staging-ring.patch`, 88b81fc6f) | v76, on (class EXACT: same bytes) |
| 0488 | vulkan: sync-read staging ring - review round 1 (plan + test) (`0488-vulkan-sync-read-staging-ring-review-r1.patch`, 9dedceeb7) | v76 (class EXACT) |
| 0489 | server: byte-aligned prompt-cache splice core (`tools/server/server-cache-align.{h,cpp}`, not wired) (`0489-server-cache-align-splice-core.patch`, e47b38c52) | v76 (class server) |
| 0490 | tests: `tests/test-cache-align.cpp` - splice boundary rules and three logged non-canonical-BPE cases (`0490-tests-cache-align-splice-boundary-v75-incidents.patch`, 6e60cb42d) | v76 (class tests) |
| 0491 | server: `--cache-align-bytes on\|off` (env `LLAMA_ARG_CACHE_ALIGN_BYTES`) wires the splice into slot matching, the RAM / disk tiers and launch; fingerprint-neutral (`0491-server-cache-align-bytes-wire.patch`, 1265c9fce) | v76, off |
| 0492 | tests: cache-align coordinate rule + `tools/server/tests/cache-align-replay.py` (needs a model) (`0492-tests-cache-align-coordinate-rule-server-replay.patch`, 58c7de610) | v76 (class tests) |
| 0493 | server: cache-align review r1 - lazy local span check, request coordinates, O(1) matcher (`0493-server-cache-align-review-r1.patch`, f0edbbb36) | v76, off |
| 0494 | tests: cache-align review r1 + `tools/server/tests/cache-align-smoke.py` (needs a model) (`0494-tests-cache-align-review-r1.patch`, 8fb01eb6e) | v76 (class tests) |
| 0495 | server: `GGML_VK_SYNC_READ_CHUNK_MIB` is disk-cache EXACT - unset / 0 / 64 / any value give the same namespace key (`0495-server-disk-cache-vk-sync-read-chunk-exact.patch`, 65e3d8e7f) | v76 (class EXACT) |
| 0496 | server tools: `read_file` returns files up to 256 KiB whole (was 16 KiB); the description states the cap (`0496-server-tools-read-file-cap-256k.patch`, 4eafd6dc5) | v77 (class server tools) |
| 0497 | server tools: `exec_shell_command` timeout default / max 10 / 60 -> 60 / 600 s, output default / max 16 / 16 -> 64 / 256 KiB (`0497-server-tools-exec-shell-limits.patch`, 72d62899b) | v77 (class server tools) |
| 0498 | server tools: `edit_file` description - a failed edit writes nothing; re-read before retrying (description only) (`0498-server-tools-edit-file-description.patch`, 02fcacc2f) | v77 (class server tools) |
| 0499 | server tools: the limits as arguments `--tools-read-max`, `--tools-exec-timeout[-max]`, `--tools-exec-output[-max]`; startup refuses max < default (`0499-server-tools-limits-args.patch`, 24add1371) | v77 (class server tools) |
| 0500 | server tools: an exec timeout kills the whole process group (SIGTERM, SIGKILL after 1 s); leftovers of an exited command are killed so the reply returns at once (`0500-server-tools-exec-group-kill.patch`, bd409b0be) | v77 (class server tools) |
| 0501 | server tools: a timed-out exec reports exit code 124 and one `[exit due to timed out]` marker on every runtime (local, ssh, docker / podman) (`0501-server-tools-exec-timeout-marker.patch`, 6090ac0ba) | v77 (class server tools) |
| 0502 | chat: an empty final assistant message with `continue_final_message` renders a fresh assistant turn (a reply cut before its first token) (`0502-chat-empty-continuation-fresh-turn.patch`, edf8f159a) | v77 (class prompt rendering, one request shape) |
| 0503 | webui: Continue in a conversation with tools runs as the first turn of the agentic flow (a continuation ending in a tool call keeps the call) (`0503-webui-continue-agentic-flow.patch`, 767e24da2) | v77 (class webui) |
| 0504 | chat: the empty-continuation fresh turn applies to an assistant message only (review r1) (`0504-chat-empty-continuation-assistant-only.patch`, 8756d0b4c) | v77 (class prompt rendering) |
| 0505 | webui: resumed reply - literal emptiness, saved request settings, plain Continue semantics (review r1) (`0505-webui-resume-literal-empty-snapshot-echo.patch`, ba604efa9) | v77 (class webui) |
| 0509–0510 | Allow byte-aligned prefix matching with a vision projector and test continuation and cache reuse. Clear speculative state on a slot reset or full prompt recompute (through `eb659d2e1`). | v78-qwen4 |
| 0512 | Native Qwen4 tokenizer, model graph and GGUF conversion (`bda2a28cc`) | v78-qwen4 |
| 0513 | Clear the recurrent state at sequence start (`4f9a6738d`) | v78-qwen4 |
| 0514–0515 | Qwen4 chat template, reasoning efforts and video requests (`947fe129e`), named and allowed tool choices (`e17f89f85`) | v78-qwen4 |
| 0516–0517 | Optional device-resident MTP prefill rows (`221a283e3`), active-speculator qualification and device-row accounting (`b04dacd07`) | v78-qwen4 |
| 0518–0519 | Staged Vulkan flash attention with visibility masks (`a85568019`) and opt-in dispatch on supported dense gfx1151 prefill shapes (`ffb9df672`) | v78-qwen4, off by default |

**0227-0240 apply order** on v59 (`a1b6c324e`): 0227, 0228, 0229, 0230, 0231, 0232, **0234, 0233**, 0235, 0236, 0237, 0238,
0239, 0240 (0233 sits on 0234). Applied with a strict `git am` in that order they reproduce the v60 tree (`845c6fbcd`,
`prod-v11-stage8-pkg7`). The gate covered the whole package at once, not each patch alone: the EXACT class above is the
package's, plus each patch's own unit and op tests.

**0241-0243 apply order** on v60 (`845c6fbcd`): 0242, 0241, 0243. Applied with a strict `git am` in that order they reproduce the
v61 tree (`7a438f3ba`, `prod-v11-stage8-pkg8`). 0241 and 0242 touch disjoint files, so their order does not matter. The gate
covered the package as a whole, plus an off arm per lever.

**0252-0259 apply order** on v62 (`e4af0a6ca`): 0253, 0254, 0255, 0256, 0257, 0258, 0252, 0259 (the order of the package
commits); a strict `git am` of 0252 -> 0259 in number order gives the same tree (`5414224ae`, rev `8c1a468aa`,
`prod-v11-stage9-pkg2`). The full oracle gate covered the package as a whole (its release gate record, not in this tree), plus each
patch's own unit and server tests; `--spec-draft-sampling probabilistic` was not in the gated configuration.

**0262 / 0263 / 0265 apply order** on v63 (`8c1a468aa`): 0263, 0262, 0265. Applied with a strict `git am` in that order they
reproduce the v64 tree (`6f39b1652`, rev `c5b3462ed`, `prod-v11-stage9-pkg3`). The three were gated as one package on the short
tier of the oracle (its release gate record, not in this tree; the deep tripwire the night after re-ran the control arms), plus each
kernel's byte classifier against the v63 build and its op tests; 0252's probabilistic mode is on in the v64 composes but was
not part of the gated (greedy) configuration.

## v82

| Patch | Change | Class and checks |
|---|---|---|
| 0601 | `[TAG_SPARSE_IDLE_RECLAIM]` checks the interrupted single slot, prices a full cold replacement, unbinds eligible pages once and rechecks headroom. It also releases idle disk staging under pressure and reports [memory refusal details and counters](RELEASE-NOTES.md#v82). | SCHED and DIAG. `test-memory-admission`, `test-device-lost`, `test-cache-compat-key` and HTTP recovery with simulated pressure. |
| v82 image | `[TAG_V82_IMAGE]` keeps the separate DeepSeek engine and updates seven main server files. | Packaging only. Verified the measured payload, dynamic linking, 38 inherited files and five Compose configurations. |

## v81 packaging

The main engine is [the v80 snapshot](#v80-integrated-source). The
[public DeepSeek tree](https://github.com/vahpetr/llama.cpp-s1-fork/commit/e73911744248162d8e3eb85e1a0ec695f29cc34e)
builds independently. See [the recipe](../../deploy/image/README.md) and
[validation scope](RELEASE-NOTES.md#v81).

| Change | Class and checks |
|---|---|
| 0585–0590, 0593, 0595, 0597 | CPU and Vulkan references, diagnostics, shadow banks and test names. The dedicated RADV probes stay out of the server build. |
| 0598 | SCHED and DIAG. Fixed host banks with opt-in retention policies. The default remains 128. CPU policy, shadow, bank and cost tests. |
| 0599 | LOSSY. Opt-in low-bit KV for sparse Vulkan attention. Compared selected token IDs and top-16 log probabilities at nine steps. |
| 0600 | SCHED. Bound the single-sequence graph reservation. Lavapipe accepted 16 scheduler graphs and rejected both old 33-row shapes. |
| v81 image | Packaging only. The default engine retains its original layers. [Separate server and library directory](../../deploy/image/README.md). |

## v80 integrated source

The [runtime snapshot](https://github.com/vahpetr/llama.cpp-s1-fork/commit/9ee5586717d7d7e971a58291ebb73b4a75faaccf)
extends v79. See [settings](KNOBS.md#v80) and [release notes](RELEASE-NOTES.md#v80).

| # | Change | Status |
|---|---|---|
| 0557 | One-slot checkpoint retention policy | Experimental, off |
| 0558 | Measured cost policy for eligible disk-cache reads | Experimental, off |
| 0559 | Protected byte-BPE chat tokenization with trusted control boundaries | Native Qwen4 profile |
| 0560 | Compatible prefix checkpoint with a bounded host copy | Experimental, off |
| 0562 | Vulkan device-loss notification, terminal error and process exit | Server |
| 0563 | Sparse KV growth and live host-memory checks | Sparse 1M Flash-Next |
| 0564 | WebUI stream errors, per-turn limits, partial replies and transactional archives | Embedded UI |

The 0561 diagnostic variants are excluded from the runtime.

## v79 integrated source

The [runtime snapshot](https://github.com/vahpetr/llama.cpp-s1-fork/commit/a9384e453ea00bed1b35497f241acd645ccbacc4)
contains the following changes on top of `ffb9df672` in application order.
The numbers identify patch sets. Gaps are intentional. In particular, the experimental
0549 narrow MoE dispatch is excluded. See [validation scope](RELEASE-NOTES.md#validation-scope)
for the measured profiles and [settings](KNOBS.md#v79) for defaults.

| Patches | Change | Check or limitation |
|---|---|---|
| 0520–0524 | Muse text, vision and video support, DFlash device rows, structured input handling and separate SWA KV types | Architecture and media tests. The example selects host DFlash2. |
| 0531–0535 | DFlash2 adaptive width, sparse KV, short SWA append and Muse slot ring preservation | Single-slot trials. Short append stays off. |
| 0541 | Private markers for structured chat attachments with input-span tracking | Literal markers in user and tool text, image and malformed-count checks. |
| 0542 | Direct disk block reader | `test-cache-compat-key`, including split, short and corrupt reads. |
| 0537, 0543–0544 | Muse tool preparation, Flash-Next checkpoint hints and checkpoint buffer reuse | `test-cache-align`, including ownership and failed writes. |
| 0545–0547, 0551–0552 | Guarded trial, transactional tool delta, UI and cooperative Vulkan cancellation, capability reporting | Opt-in. `test-cache-align` and single-slot trials, subject to execution-order changes. |
| 0550, 0553–0554 | Client timing rule, capability negotiation and strict aligned prefix validation | UI tests, cancellation and changed-history checks. |
| 0548 | Overlap sparse allocation and disk checkpoint reads | `test-cache-compat-key` and paired cold restores. |
| 0555 | Conditional slot restore on the model thread | Contending restore, busy, truncated and count-mismatch cases. |
| 0556 | Internal memory append transaction and verified rollback | `test-cache-align` covers failure, cancellation, invalidation and one-shot adoption. |

The protocol and storage checks do not constitute an EXACT gate on every model or
prompt length. Speculative execution can change batching and is treated as a
COMPOSITION risk. Timing comparisons apply only to the measured configurations.

## v83 and v84

| No. | Change | Class and checks |
|---|---|---|
| 0602 | `[TAG_HY41_DFLY]` [separate branch](../../deploy/hy41/README.md), DFly2 and DFly2.1 greedy | COMPOSITION. CPU architecture tests and Vulkan retrieval with both quants. |
| 0603 | `[TAG_V84_RAD]` [gateway](../../tools/radiance-gateway/) | Opt-in HTTP routing and chat defaults. Seven Go tests. |
| 0604 | `[TAG_V84_RAD]` [long chat deadlines](../../deploy/image/gateway-long.patch) | SCHED. Ten Go tests including body and timeout checks. |
| 0605 | `[TAG_S1_DS41_RAD]` [external gfx1151 plug-in](../../deploy/radiance/port/gfx1151.patch) | COMPOSITION. CPU format and dispatch tests, synthetic GPU comparisons. |
| 0606 | `[TAG_S1_DS41_RAD]` [first-pass routing](../../deploy/radiance/port/first-pass.patch) | SCHED. Route guards and full-weight A/B/B/A with FFmpeg. |
| 0607 | `[TAG_HY41_RAD]` [Hy4.1 T2 gfx1151](../../deploy/radiance/hy41-gfx1151/README.md) | External Radiance plug-in, independent CPU and GPU probes. |
| 0608 | `[TAG_HY41_RAD]` [Hy4.1 packing](../../deploy/radiance/hy41-gfx1151/pack/README.md) | Experimental AVX2 weight packing, with a separate executable. |
| 0609 | `[TAG_S1_RAD_1M_R1]` [1M profile](../../deploy/image/gateway-long-r1.patch) | Gateway hash allowlist, unchanged deadlines, one new memory planning setting. |
| 0610 | [Qwen3.8 tail reuse](../../deploy/radiance/qwen38-tail/README.md) | Laboratory experiment only. Cold output hashes changed, so the image keeps the original engine. |
| v84 setup | `[TAG_S1_RAD_DEFAULT]` 1M Radiance default and explicit alternatives | Deployment only. Compose profiles and dry-run routing. |

## RAD1 text and GGML

| No. | Change | Class and checks |
|---|---|---|
| 0611 | `[TAG_RAD1_CATALOG]` [Standalone RAD1 v2 reader](../../tests/rad1-catalog.cpp) | DIAG. [Synthetic valid and corrupt files](../../tests/test-rad1.cpp), [independent catalog comparison](../../tests/rad1-reference.py) and offline `test-gguf`. No runtime changes. |
| 0612 | `[TAG_RAD1_CPU]` Selected RAD1 matrices in a [GGML CPU test graph](../../tests/rad1-graph.h) | DIAG. [Qwen3.8 Flash-Next](../../tests/test-rad1-qwen38.cpp) and [Mistral 5 Nano](../../tests/test-rad1-mistral5.cpp) synthetic fixtures, local-weight comparisons, selection checks and offline `test-gguf`. [Optional gfx1151 tests](KNOBS.md#optional-gfx1151-tests) validate native kernels and time them only with libhalo linked. Qwen gate/up uses direct accumulation for accuracy and biased accumulation as a control. No inference path changes. |
| 0614 | `[TAG_RAD1_BLOCKS]` [Short RAD1 text runs](KNOBS.md#rad1-cpu-block-probes) with lazy plane reads | DIAG. [Qwen3.8 Flash-Next](../../tests/test-rad1-flashnext.cpp) and [Mistral 5 Nano](../../tests/test-rad1-mistral5-blocks.cpp) GGML CPU graphs, optional weight caches, synthetic CTests, local greedy runs and pinned operator comparisons. No loader or server changes. |
| 0615 | `[TAG_RAD1_GPU]` [Optional gfx1151 block tests](KNOBS.md#rad1-hip-block-probes) | DIAG. Standalone [Flash-Next](../../tests/rad1-flashnext-hip.hip) and [Mistral 5 Nano](../../tests/rad1-mistral5-blocks-hip.hip) HIP graphs. CPU routing and cache fixtures, short CPU comparisons of block outputs, state, expert selection and logits, and repeat hashes. No changes to the runtime, GGUF or server defaults. |
| 0616 | `[TAG_RAD1_GPU_TUNE]` [HIP profiling and alternating prompts](KNOBS.md#rad1-hip-profiling-and-alternating-prompts) | DIAG. Flash-Next v3 uses ordered projections and parallel FP64 squares. Mistral v2 packs weights in place and routes with wave32. One-block checks, CPU replay on both prompts and comparisons of greedy IDs, logit hashes and routes cover short offline runs only. No server changes. |
| 0617 | `[TAG_RAD1_GPU_BATCH]` [Optional HIP prefill](KNOBS.md#rad1-hip-prefill) | DIAG. Flash-Next and Mistral 5 Nano batch selected prompt projections in 16-row WMMA tiles. Both matched CPU replay at 16 tokens and the single-row HIP state at two checkpoints for 16, 17, 32 and 64 tokens. Single-token defaults and server behavior stay unchanged. |
| 0618 | `[TAG_RAD1_TEXT]` [Plain UTF-8](KNOBS.md#rad1-plain-text) | DIAG. Flash-Next and Mistral 5 Nano read embedded BPE vocabularies. [CPU fixtures](../../tests/test-rad1-text.cpp) check Unicode, control handling, token IDs and streaming decode. Optional HIP `--prompt` plans match explicit IDs. GGUF, server and deployment defaults stay unchanged. |
| 0619 | `[TAG_RAD1_DIRECT]` [Opt-in RAD1 driver and server](KNOBS.md#rad1-direct-engine) | DIAG. [Radiance 2.14.0](../../vendor/radiance/IMPORT.md) in a separate process, with integer centering in the IQR short-run dot (0613). CPU preflight and paired gfx1151 prefix replay on Mistral 5 Nano and Qwen3.8 Flash-Next. The server target is build-only in this check. Disabled by default. No changes to GGML or the ordinary `llama-server`. |
| 0620 | `[TAG_RAD1_MODELS]` [Six opt-in text profiles](KNOBS.md#rad1-model-profiles) | DIAG. Separate [gfx1151 build](../../vendor/radiance-models/README.md), one-slot [YAML profiles](../../tools/rad1-direct/model-config.py) and isolated DeepSeek, Hy and `libr3d` plugins. CPU plans and plugin scans cover all six. Initial Mistral, Flash-Next and Muse comparisons matched IDs and cache counts across builds. DeepSeek 0606 and Hy AR passed short runs. Hy DFly failed at startup. No deployment changes. |
| 0621 | `[TAG_RAD1_TARGETS]` [Opt-in RAD1 profiles and graph checks](KNOBS.md#rad1-targeted-profiles) | DIAG. CPU plans and plugin scans for 17 existing settings and three variants. Flash-Next confidence preserved output IDs in 24 requests. Qwen4 placements matched each other but differed from upstream on one prompt. Corrected Hy T2 DFly matched 12 AR output IDs. Mistral tail replay diverged. No experimental Mistral plugin or deployment changes. |
| 0622 | `[TAG_RAD1_MX4]` [Mistral 5 Nano GGML projection](KNOBS.md#rad1-ggml-expert-projection) | DIAG. Canonical MXFP4 planes, [synthetic cases](../../tests/test-rad1-ggml.cpp) and two real matrices. CPU and gfx1151 HIP each matched all 38,912 output values bitwise against the 0614 scalar path across four direct and four scheduled graphs. No server or deployment changes. |
| 0623 | `[TAG_RAD1_EXPERT]` [Mistral 5 Nano GGML selected expert](KNOBS.md#rad1-ggml-selected-expert) | DIAG. Two MXFP4 projections and routed squared ReLU in one graph. [CPU and gfx1151 HIP checks](../../tests/test-rad1-ggml-expert.cpp) passed on all finite BF16 activation inputs. Each backend matched 327,680 intermediate and 30,720 final values bitwise against 0614 at B=1, 3 and 16. No additional GGML ABI or server changes. |
| 0624 | `[TAG_RAD1_ID_PROMPT]` [Numeric prompt handling](KNOBS.md#rad1-numeric-prompts) | DIAG. Opt-in 0621 driver rebuild handles flat integer arrays and skips unused prompt decoding. Paired CPU tests with the external 0623 session fixture checked requests, responses, errors and submitted IDs. Timings stop at scheduler entry. Existing builds and defaults stay unchanged. |
| 0625 | `[TAG_RAD1_M5_ALIGNED]` [Mistral aligned checkpoint](KNOBS.md#rad1-mistral-aligned-checkpoint) | DIAG. Isolated 0621 core and plugin with a 64-token GDP cut. Both kernel variants passed six offline plans each. External three-turn probes matched uncut primary logits but changed continuation IDs on two of three prompts. No server, default or deployment changes. |
| 0626 | `[TAG_S1_RAD_V85]` [v85 image and launchers](KNOBS.md#v85) | Package the isolated RAD1 text driver, server and GGML diagnostics alongside the v84-long-r1 gateway. Ten explicit text profiles, including the experimental Mistral pair. Fresh GGUF slot directories. [Build](../../deploy/image/README.md) and [checks](../../deploy/rad1/README.md). |
| 0627 | `[TAG_RAD1_BENCHMARKS]` [RAD1 performance on gfx1151](KNOBS.md#rad1-performance-measurements) | DOC. [Measurements](RAD1-BENCHMARKS.md) for short requests, disk-backed experts, Flash-Next at 256k–1M and Mistral tool calls. Checked the tables and chart against recorded runs. No runtime changes. |
| 0628 | `[TAG_RAD1_CHAT_HISTORY]` [Chat history boundary](KNOBS.md#rad1-chat-history) | DIAG. Opt-in rebuild of the direct server and driver. Identical IDs and history offsets on 72 rendered cases across six vocabularies, plus unsafe boundaries and error checks. [Paired CPU timings](RAD1-BENCHMARKS.md#chat-parsing-on-the-cpu) stop before scheduling. |
| 0629 | `[TAG_RAD1_LOADER]` [RAD1 v2 catalog API](KNOBS.md#rad1-catalog-api) | DIAG. Read-only catalog and bounded plane reads in libllama. Loader tests on six checkpoints and malformed fixtures. Independent reader matched 3,170,605 dump rows. Full RAD1 inference stays disabled. |
| 0630 | `[TAG_RAD1_VOCAB]` [RAD1 vocabulary only](KNOBS.md#rad1-vocabulary-only) | DIAG. Opt-in vocabulary loading through the model API. Matched the Radiance scalar tokenizer on all six vocabularies, 34,300 encodes, 137,200 decodes and the stored template bytes. No inference context. |
| 0631 | `[TAG_RAD1_M5_GATHER]` [Ten selected Mistral experts](KNOBS.md#rad1-ggml-selected-mistral-experts) | DIAG. CPU and gfx1151 HIP matched the scalar reference on all 12,288 results and intermediate projections and sums per backend at B=1 and 3, including reversed slot order. Fixed routes. [Hardware check](RAD1-BENCHMARKS.md#ten-mistral-experts-on-gfx1151). |
| 0632 | `[TAG_RAD1_M5_ROUTE]` [Mistral router and indexed MXFP4](KNOBS.md#rad1-ggml-mistral-router) | DIAG. Three token states from the original layer-5 shortcut, ten distinct experts per row and all intermediate projections. [CPU and gfx1151 HIP checks](RAD1-BENCHMARKS.md#per-token-mistral-routing) matched the scalar reference at B=1 and 3. |
| 0634 | `[TAG_RAD1_V86]` [Image and launchers](KNOBS.md#v86) | Package the explicit chat parser and GGML diagnostics. Standard text profiles retain the direct v85 launch path. [Build and verify](../../deploy/image/README.md#build-and-verify-v86). |
| 0635 | `[TAG_RAD1_VISION]` [v85 Vision](KNOBS.md#rad1-vision) | DIAG. Rebuild the Radiance media decoder separately and test PNG, JPEG and WebP. |
| 0636 | `[TAG_RAD1_RDNA]` [HIP RDNA](KNOBS.md#rad1-rdna) | DIAG. Separate RDNA 3.5 and RDNA 4 targets for RAD1. Check HIP objects and ABI. |
| 0639 | `[TAG_RAD1_KV_PREALLOC]` [Qwen4 KV preallocation](KNOBS.md#rad1-kv-preallocation) | SCHED, opt-in. The [CPU regression](../../tools/rad1-direct/test-kv-prealloc.cpp) checks allocation failures, rollback, output lengths and scheduler traces. No full-window model equivalence claim. |
| 0640 | `[TAG_WEBUI_BUDGET]` [Pending context check](KNOBS.md#web-ui-context-checks) | UI. Recheck a pending request after one summary and preserve unsent input. [Regression tests](../../tools/ui/tests/unit/context-reserve.test.ts) cover first input, refusal, attachments and successful retry. |
| 0641 | `[TAG_RAD1_V88]` [Image and launchers](KNOBS.md#v88) | PACKAGE. Keep the GGUF and text binaries. Enable media under six model names and bundle the static UI. [Build and verify](../../deploy/image/README.md#build-and-verify-v88). |
