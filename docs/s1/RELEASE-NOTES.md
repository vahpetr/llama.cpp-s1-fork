# Release notes

## v81

**A separate DeepSeek V4.1 server alongside the v80 engine**

The Linux amd64 tags `vahpetr/llama-cpp-s1-fork:v81` and `:v81k` use the
same image for the brain and hands profiles. All five public Compose files
keep launching `/app/llama-server`. The [v80 runtime and WebUI](#v80)
stay in place. The main server still reports `b11402-ffb9df672-s1-v80`.
Use a fresh [v81 slot directory](../../deploy/README.md#storage) for each profile
and retain your previous checkout and storage for [rollback](DEPLOY.md#5-rollback).

The alternate launcher `/opt/deepseek41/llama-server` selects a separate
headless engine. Its [source](https://github.com/vahpetr/llama.cpp-s1-fork/commit/e73911744248162d8e3eb85e1a0ec695f29cc34e)
and the measured build share tree `259215dbb53b985c3df5bc55e36cbcc92c9defc6`.
See [how to check the binaries and build from source](../../deploy/image/README.md).
The two servers need separate storage. Load one model at a time on a shared GPU.

### Pin the shared image

The `v81` and `v81k` tags share one Linux amd64 manifest.
Pin the digest for repeatable deployments.

```sh
docker pull vahpetr/llama-cpp-s1-fork@sha256:0a258f64918abab074c6055f6c3310c5a9340ce5af3f8aa1ce2e0e148e17ad08
```

Image config
`sha256:4ec809ca90c2b981be86111d7550771e6b11bad9a2aed62da1d6bf0cc13e192f`
retains the 15 uncompressed layer digests of v80 and adds one for
`/opt/deepseek41`. The image version label is `ffb9df672-s1-v81`.

### Main server checks

The same amd64 image passed three single-slot tests on a Radeon 8060S
with a configured capacity of 1,048,576 positions. Qwen3.8 used MTP with
a locally trimmed draft vocabulary, Qwen4 used no speculative model and
Muse Glimmer 1.5 used DFlash. The tests used isolated storage and local
requests, with the Qwen4 log level raised to show device placement.

Each model completed five chat requests with two simulated lookups.
Each restored a snapshot at 2,079 positions. The 64 output token IDs
and token trace matched the continuation from the live slot.
Restoring into an occupied slot returned HTTP 409. The deepest slot held
2,654 positions. These checks cover short text requests. They do not
measure full-context throughput, validate image inputs or qualify every
public deployment configuration.

The packaged DeepSeek launcher enumerated both software Vulkan and the
Radeon 8060S with RADV in separate checks. No DeepSeek weights were
loaded in the assembled image.

### DeepSeek validation scope

A short Vulkan test on the Radeon 8060S used the packaged DeepSeek binaries
before assembly. It ran one 128-token prefix with nine greedy output positions
at context 8,192. The rounding reference and packed path matched on every
returned top-16 ID and FP32 log probability. Compared with FP16, the selected
IDs matched at all nine positions, while the top-16 sets shared 125 of 144
entries. The [low-bit modes](KNOBS.md#v81) are experimental and disabled by
default. This test gives no assurance for other prefixes, model quality or
long-context performance.

## v80

**Vulkan memory checks, structured Qwen4 chat and WebUI recovery**

The brain and hands profiles use `vahpetr/llama-cpp-s1-fork:v80` and `:v80k`
respectively. Both target Linux amd64. Use fresh [private directories](../../deploy/README.md#storage)
for slots and disk cache. Keep v79 data and the earlier checkout for [rollback](DEPLOY.md#5-rollback).
Start one profile at a time and keep the HTTP API on a trusted network.

### Runtime and packaging

Pin the shared Linux amd64 manifest to fetch exactly the published platform image.
Use the full reference as `LLAMA_S1_IMAGE` in the matching Compose profile.

```sh
docker pull vahpetr/llama-cpp-s1-fork@sha256:b8731bf0157d091360be960160c9cf0cb6755575ff76beb43cd06b90aa0f5753
```

The manifest points to image config
`sha256:b171c0897795e8be3b341c8ae9d29afc9989ecc01486d247125411e4262de0d4`.
The config and all 15 uncompressed layer identities match the tested amd64 build.
Registry compression and local provenance can produce different manifest and index digests.

- The [engine commit](https://github.com/vahpetr/llama.cpp-s1-fork/commit/9ee5586717d7d7e971a58291ebb73b4a75faaccf)
  has tree `8971bcb424fc86ef92d717f71b2ee0df51d0530c`. This extends v79 on
  the same `ffb9df672` base. Public packaging and deployment files are separate.
  The distribution's Git history length is independent of the embedded
  `/props` build identifier `b11402-ffb9df672-s1-v80`.
- The release UI was built from `tools/ui` using Node 24.23.0,
  `LLAMA_BUILD_NUMBER=b11402-0564` and `Q38_UI_VERSION=q38-0564-v1`.
  The original 70-file tree before gzip has checksum
  `9b0ed2a2c04ec0ad8884365f18a95af2257d41cd9babe6a32e84034cf048dbf6`
  using `find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum`
  inside `dist`.
- The server, tokenizer, four runtime libraries and Vulkan plugin are packaged together.
  The Vulkan plugin has SHA-256 `9536d5df7d08011378b61c62a7dcc00da84766f9b74e60428f6abcc198fdfd62`.
  The [standalone Dockerfile target](../../deploy/README.md#the-image) builds its own CPU
  backends and UI from source and may have different revision metadata and dependencies.

### Memory and device errors

For 1M Flash-Next, sparse KV admission checks the actual prompt and an initial
continuation row when generation is requested. The maximum reply length remains a limit
on generation. It does not allocate the entire potential reply up front. The server
rechecks memory during processing, before physical growth and on restore.
The [example](../../deploy/README.md#sparse-kv-on-the-1m-flash-next-profile) reserves
8192 MiB of host headroom. It requires a working GPU counter, host memory, swap and PSI
readings. An optional checkpoint can be skipped under pressure. No check can guarantee a
later allocation or detect every driver failure.

The server can return HTTP 503 with a JSON `error` object of type `unavailable_error`.
After streaming starts, inspect each SSE data frame for `error`, even after HTTP 200.
An error ends the request. An interrupted connection may prevent the last frame from arriving.

| `error.reason` | `retryable` | Operator action |
|---|---|---|
| `memory_unavailable` | `true` | Check GPU use, host pressure and the prompt size. Retry only after resolving pressure and checking earlier tool effects. |
| `device_lost` | `false` | Stop sending traffic. A detected Vulkan loss in the standalone server marks it unavailable and triggers exit 70 after a one-second notification window. Confirm a restart, test health and run a short completion. |

Automatic restart depends on the supervisor, Docker restart policy and device availability.
The server skips normal shutdown saves on device loss. Neither the last checkpoint nor a
tool's external side effects are guaranteed to be recoverable. Inspect the last completed
operation before continuing. A real request that exceeds the context still needs a shorter
input. A successful health probe does not establish that a particular long prompt will fit.

### Chat and tools

- WebUI treats server errors as terminal for the current turn. A recoverable transport
  interruption can still use the existing stream resume path. After an error inspect any
  partial output and completed actions before continuing. Automatic retries can repeat
  tools with external effects.
- Agentic replies keep partial text associated with the assistant message that produced it.
  Later turns account for tool results and the remaining context budget.
  Archive export reads conversation metadata and messages in one database transaction.
  Import skips conversations that already exist. A message ID collision during insertion
  rolls back the transaction and leaves the original conversation intact.
  Keep an independent backup before importing an archive.
- Native Qwen4 now uses `--no-chat-input-special` and `LLAMA_CHAT_INPUT_BPE=1`.
  On supported vocabularies, ordinary byte-BPE spans can join between verified template
  controls. Ambiguous boundaries keep the existing protected segmentation. The default
  example uses 1048576 tokens, vision enabled and MTP off. Manually changed context,
  projector and MTP settings need separate testing. Raw completions bypass structured chat.
  Text can still influence a model. Check tool permissions and validate arguments separately.
- [Experimental prefix and cache policies](KNOBS.md#v80) remain off in all shipped
  profiles. Device diagnostics used during development are excluded.

### Validation scope

The 1M label describes configured capacity. The v80 acceptance run used **short synthetic
inputs** on the Radeon 8060S, one model at a time. Each local configuration passed five
OpenAI-compatible streaming checks, including a prefix change, plus an image test and a
conditional slot restore. The native Qwen4 run matched 13 tokenization references.

Each slot test started with 2048 prompt tokens and generated 32 tokens, leaving 2079
evaluated positions. With an occupied slot the restore returned 409 and left its state
intact. With an empty slot it read the complete snapshot. After another 512 prompt
positions, all 64 generated token IDs matched the live continuation on each model
(192 of 192 total). The saved and re-saved files also matched on all three.

The test host used a 65536-entry MTP draft vocabulary for Flash-Next. Public setup
downloads a full-vocabulary draft. The local run does not measure that draft, the 780M,
full-context recall or uninterrupted operation at 1M tokens. Device loss and memory
refusal were exercised separately with simulated faults. The WebUI checks used
synthetic streams and a disposable browser database.

## v79

The Docker Hub images `vahpetr/llama-cpp-s1-fork:v79` (brain) and
`vahpetr/llama-cpp-s1-fork:v79k` (hands) contain the same Linux amd64 runtime.
Pin the published manifest for repeatable pulls.

```sh
docker pull vahpetr/llama-cpp-s1-fork@sha256:124bf4bec37ca04e70742149d1a0eea9a9442e3d54fb132e90c6ba0fbf92ee85
```

Use that full reference as `LLAMA_S1_IMAGE` to run by digest. The image config digest is
`sha256:be475588e830eaff655f2871cf83f68220b243e6216c7cecb2c670a4eb2bbfbe`.
The manifest contains the same config and 15 uncompressed layer identities as the
tested amd64 platform. A local multi-manifest build with provenance has a different index ID.

- The [engine commit](https://github.com/vahpetr/llama.cpp-s1-fork/commit/a9384e453ea00bed1b35497f241acd645ccbacc4)
  has Git tree `8106690dff772b1ca1e1855d8d1a2f2e0139ff2b`, based on `ffb9df672`.
  `GET /props` reports `build_info` as `b11402-ffb9df672-s1-v79`. The CLI reports build
  `11402` and commit `ffb9df672-s1-v79`. The public branch adds deployment files and documentation. The branch commit count identifies the public distribution
  separately from the embedded build number.
- The UI was built from `tools/ui` with Node 24.23.0,
  `LLAMA_BUILD_NUMBER=b11402-0553` and `Q38_UI_VERSION=q38-0553-v1`.
  The [source build](../../deploy/README.md#the-image) and the scheduled GitHub Actions
  container builds use a different packaging recipe.
- The 1M Flash-Next profile enables sparse allocation of physical KV pages, direct disk block reads,
  checkpoint buffer reuse and overlap on eligible cold restores. Tool hints can checkpoint a live slot.
  The public examples leave speculative processing of tool output and early cancellation off.
- Native Qwen4 retains dense KV and optional MTP. Muse adds text, vision and DFlash2 support.
  Its example saves F16 sliding-window state and keeps short-window append disabled.
- With structured chat, literal media markers in text no longer count as attachments.
  The raw completion and audio transcription APIs are outside that change.
- Host port 8000 defaults to loopback. New private slot directories keep the earlier versions intact.
  Read [upgrade and rollback](DEPLOY.md#4-upgrading) before switching.

### Conditional slot restore

Check for `"slot_restore_if_empty":{"version":1}` in `GET /props` on an awake server
with slots and a slot-save path enabled. A trusted client that knows the model, session,
filename and positive logical token count from a matching save can send one request.
This example assumes `saved.bin` is the matching 143-token snapshot.

```http
POST /slots/0?action=restore_if_empty HTTP/1.1
Content-Type: application/json

{"filename":"saved.bin","expected_tokens":143}
```

The model thread checks the slot as it processes the operation. A busy or occupied slot returns
409 without being cleared. A malformed ID, bad count or invalid main payload returns 400.
Insufficient memory can return 503. Skip restore on an unsupported server. A prior
`GET /slots` cannot reserve a slot. Never retry a failed conditional restore with unconditional
`restore` or `erase`. A successful restore does not grant an ongoing lease.

On 200 require `restore_if_empty: true`, the same `id_slot` and `filename`, the expected
`n_restored`, a positive `n_read` no greater than the saved size, and a finite nonnegative
`timings.restore_ms`. For media, use the logical count from the save, which can differ from
the packed word count. On timeout or a malformed response the state is unknown.

### Validation scope

Ten CTest targets and the Muse architecture test passed. Isolated CPU tests checked
competing restores, a request during generation, count mismatch, truncation and image state.
In each of three two-request races only one restore succeeded. A busy slot retained its tokens.

Single-slot Vulkan trials used an allocated capacity of 1,048,576 on Qwen3.8, native Qwen4 and Muse.
They compared live and file-restored continuations at 8,255 and 32,831 saved tokens, with
512 new positions and 64 output tokens. Muse also ran three shorter pairs. The trials included
PNG input and ordinary streaming tool calls. A correct protocol exchange did not always
produce the requested answer. These checks establish neither 1M recall nor universal state equivalence.

The public Qwen3.8 setup downloads a full-vocabulary draft. The test used a pruned draft.
The portable examples use different host paths and bindings. All five Compose files were
checked with `docker compose config`. The 524k, optional Qwen4 MTP and five-slot 780M
configurations have no new hardware qualification for v79. Older performance tables retain
their original revisions.

## v78-qwen4 · s1 brain

Use `vahpetr/llama-cpp-s1-fork:v78-qwen4` for the Qwen3.8 Flash-Next 1M/524k profiles
or native Qwen4-35B-A3B at 1M. The engine revision is `ffb9df672388e9be8819e4bf5e66e5a95579550b`.
At the time of that release the stable brain ran v77 and the hands ran v77k.

| Engine revision | Changes carried into the brain image |
|---|---|
| `eb659d2e1` (v78-s) | Byte-aligned prefix reuse with a vision projector, cache-alignment tests, and a drafter-state reset when clearing a slot or recomputing the full prompt. |
| `b04dacd07` | Native Qwen4 conversion, tokenizer and graph support, recurrent-state initialization, embedded template and reasoning-effort handling, video requests, named and allowed tool selection, and MTP prefill fixes. |
| `ffb9df672` | Optional staged Vulkan flash attention for dense Flash-Next prefill on gfx1151. The measured Qwen3.8 configuration uses the existing dispatch. |

On s1, Qwen4 at `b04dacd07` retrieved both planted strings from one cold 1,044,065-token prompt.
In the 72k-input tool-call trial, MTP off took 54.96 s and the official Q4_0 head with KV-only catch-up
took 56.78 s. Warm prose decode was 45.05 and 47.90 tokens/s, respectively.
These runs used the native Qwen4 profile with a separate cache. The final `ffb9df672` Qwen3.8 run
restored a 7,102-token conversation on the 1M profile. [Deployment](DEPLOY.md) · [Weights](WEIGHTS.md#qwen4-35b-a3b)

## v77

Fork revision `ba604efa9` (`p16f-tool-limits` = v76 `65e3d8e7f` + ten commits, patches 0496–0505). Images
`vahpetr/llama-cpp-s1-fork:v77` (brain, `:latest`) and `:v77k` (hands), one image; the rollback is `:v75` / `:v75k` (v76 was
not published on Docker Hub; this release includes it). Released 2026-11-07. Server tools, chat rendering of one request shape
and the webui only: libggml* and libllama.so are byte-identical to v76, the disk-cache key is unchanged since v60, and no compose
changes. Hands deploy smoke on `:v77k`: 28.8 t/s on a short chat, first request after start.

- **Tool limits** (0496–0501, webui built-in tools, `--tools`): `read_file` returns files up to 256 KiB whole (was 16 KiB);
  `exec_shell_command` waits 60 s by default, up to 600 s on request (was 10 / 60 s), and returns up to 64 KiB by default,
  256 KiB on request (was 16 KiB). The limits are arguments: `--tools-read-max`, `--tools-exec-timeout[-max]`,
  `--tools-exec-output[-max]` (docs/s1/KNOBS.md). A timeout kills the whole process group and reports exit code 124 with one
  `[exit due to timed out]` marker on every runtime (local, ssh, docker / podman). The `edit_file` description says that a
  failed edit writes nothing.
- **Continue after a cut** (0502–0505): a reply cut before its first token left an empty assistant message; with
  `continue_final_message` the prompt then ended without the generation prompt and the model wrote the turn header into its
  reasoning. Such a message now renders a fresh assistant turn (`common/chat.cpp`, assistant messages only). In the webui,
  Continue in a conversation with tools runs as the first turn of the agentic flow, so a continuation that ends in a tool call
  keeps the call.

Release checks: shared-library identity against v76 on both boxes, same-key disk-cache check (13 of 13), brain smoke with a
tools and a vision request, hands smoke, and the full oracle on the live v77 image against the v59 reference: EXACT (it covers v76).

## v76 (included in v77)

Fork revision `65e3d8e7f` (`prod-v11-stage9-pkg16` = v75 `4a55d9173` + nineteen commits, patches 0459–0468 and 0487–0495).
Released 2026-11-06 on my boxes, not published as an image. Same disk-cache key as v75.

- **Upstream ports** (0459–0468): fp16 / bf16 row conversions with 64-bit indices (#31609), `ggml_roll` bounds (#30375), gguf
  writer without a staging copy (#31144), gguf-py merges check (#31631), gguf-split shard check (#31579), test thread linkage
  (#31414), `supports_op` without the size pre-check for view ops (#31114), qwen4exp conv tail without `ggml_cont` (#31443),
  view bounds by strides (#31584), NVFP4 LUT size (#31079). None changes a value on this model's path.
- **Chunked staging** (0487, 0488, 0495): a synchronous device read larger than `GGML_VK_SYNC_READ_CHUNK_MIB` (default 64)
  goes through a 2 x 32 MiB staging ring instead of growing the staging buffer to the whole read; a 1M slot save no longer
  leaves about 545 MiB of staging GTT allocated. Same bytes; `=0` restores the old path and keeps the disk-cache key.
- **Byte-aligned prompt cache, opt-in** (0489–0494): `--cache-align-bytes on` keeps the cached ids when a text prompt repeats a
  cached reply with another token segmentation of the same bytes, instead of re-processing from the first re-segmented token.
  Default `off`; the composes do not set it.
- **Image**: the runtime stage carries `openssh-client`, `git` and `ripgrep` so the webui tools can run over
  `--tools-runtime ssh:` (upstream flag) and use git / rg.

Exactness: on gfx1151 v76 passed the D-gate as EXACT against v75 with the same-key disk-cache check (13 of 13).

## v75

Fork revision `4a55d9173` (`prod-v11-stage9-pkg15` = v74 `e5f793eae` + twelve commits, patches 0475–0486). Images
`vahpetr/llama-cpp-s1-fork:v75` (brain) and `:v75k` (hands), one image; the rollback is `:v74` / `:v74k`. Released 2026-11-05
(the previous release, v74, was 2026-11-05 01:30). libggml* and libllama.so are byte-identical to v74, the disk-cache key is
unchanged, so every speed and accuracy number is v74's (measured on v73, [BENCHMARKS.md](BENCHMARKS.md)). Hands deploy smoke
on `:v75k`: 28.6 t/s on a short chat, first request after start.

- **Reasoning boundary as generated** (0475, 0476): the GGUF template renders a past reply's reasoning as trimmed text plus
  `\n</think>`; the model often generates `\n\n</think>`. The rendered history then differed from the cached tokens, and the
  next request re-prefilled from that point (about 35k tokens after a long reasoning reply). The prefill continuation in
  `common/chat.cpp` and two template files, `models/templates/qwen3.8-flash-next-preserve-ws.jinja` (brain) and
  `qwen3.8-flash-next-gsq-preserve-ws.jinja` (hands), keep a trailing newline as generated (lstrip; a reasoning that ends in
  `\n` is kept, any other is trimmed plus one `\n`). For trimmed or empty reasoning the output is byte-identical to the GGUF
  template. The composes mount `models/templates/` and pass `--chat-template-file`.
- **Finished-reply save** (0477): when the next request diverges inside a finished reply (EOS or stop word, at least 1024
  tokens lost), the disk cache now saves that reply's tail first. This is a temporary rule; it misses a divergence at the
  first generated token. The stop log line appends `eog_id=N` on EOS stops.
- **Fingerprint-neutral flags** (0478, 0483): `--chat-template`, `--chat-template-file` and `--drift-guard` (and their
  `LLAMA_ARG_*` forms) are not part of the disk-cache fingerprint; changing the template keeps the stored conversations.
- **Drift guard, opt-in** (0479–0483, webui 0485–0486): `--drift-guard stop` ends a reply when the model generates a second
  special `</think>` in the content phase. The token is not emitted; the response carries `finish_reason` `stop` and
  `stop_type` `think_reenter`; a speculative draft past the trigger is trimmed and the MTP carry is re-picked for the kept
  prefix. The webui records `stop_type` and offers one bounded content-phase continuation. Default `off`; the composes set
  `off`. Tests: `test-drift-guard`, `test-mtp-carrier` case 5, `test_drift_guard.py` (0482).
- **Server README** (0484): `tools/server/README.md` documents the limits of 0475–0478.

Release checks passed on s1 and the 780M: T = 0 identity against v74 on six prompts with MTP, a live guard trigger with a speculative
trim, the same-key disk-cache check, the brain smoke with the template mount, the hands smoke with the GSQ template.

## Engine (v73; v76 added the ports and the staging ring above, EXACT)

The engine came with v73 (`7597206a9`). Measurements: [BENCHMARKS.md](BENCHMARKS.md). Deploy, upgrade and rollback:
[DEPLOY.md](DEPLOY.md).

What v73 added (all code defaults, no compose change):

- **D3 decode fusions** (`GGML_VK_DECODE_FUSE`, default on): at ≤ 32 rows (tokens × sequences) the shared-expert tail
  (`shexp_tail`: MUL by the gate + ADD into the MoE output), the shared-expert GLU with sigmoid gate (`shexp_glu_sig`) and the
  GDN q/k norm + gate (`gdn_qk_gate`) each run as one dispatch. `=0` gives the v72 dispatches. Exact-listed in CACHE_ENV_EXACT,
  so it is not in the disk-cache key. Tests: `DECODE_FUSE_EXACT` bitwise cases, plus a mutant build option
  (`GGML_VULKAN_DECODE_FUSE_MUTANT`, tests only) whose cases must fail.
- **Upstream ports:** #30283 (int8 coopmat1 MMQ A-prefetch clamp; int8 MMQ stays off in the composes), #31350 (speculative
  checkpoint for drafts longer than `n_rs_seq`), #30213 (rejection-sampling test), #31035 (DRY sequence-breaker cap 64), #31310
  (gguf-py `np_roundf` sign).

The new path prints one startup line (`decode_fuse: on (GGML_VK_DECODE_FUSE, default on)`); [KNOBS.md](KNOBS.md) lists it.

Exactness: on gfx1151 v73 passed the D-gate as EXACT against the v72 reference at 262k and 1M, with every new knob off as a
second arm and a negative control that the gate caught; the oracle manifest; the AB64 greedy identity check; the same-key
disk-cache gate (13 of 13). `DECODE_FUSE_EXACT` passed 62 of 62 cases on gfx1151 and on the 780M (gfx1103); the #30283 int8
path is bitwise equal to v72. v77 shares the disk-cache key with v60–v76.

Known limitations: the 524k profile has no measurements on this engine. The full list is in [README.md](../../README.md#known-limitations).
